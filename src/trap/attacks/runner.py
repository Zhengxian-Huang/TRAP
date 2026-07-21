from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict

import torch
import tqdm
import yaml
import numpy as np

from trap.core.logging import CsvMetricLogger, save_loss_curve, save_patch_image, save_valid_accuracy_curve
from trap.core.patch_parameterization import PatchParameterization
from trap.models import build_adapter
from trap.utils import ensure_dir, seed_everything
from trap.validation import ValidationLogger, summarize_validation


class PatchAttackRunner:
    def __init__(self, config) -> None:
        self.config = config
        seed_everything(int(config.seed))
        self.device = torch.device(config.device if torch.cuda.is_available() or not str(config.device).startswith("cuda") else "cpu")
        self.output_dir = ensure_dir(self._resolve_output_dir(Path(config.output_dir)))
        self.config.output_dir = str(self.output_dir)
        self._write_run_config()
        self.adapter = build_adapter(config, self.device)
        self.adapter.load()
        self.loader, self.valid_loader = self.adapter.build_dataloaders()
        self.patch_param = PatchParameterization.create(config.attack.get("patch", {}), self.device)
        self.history: Dict[str, list[float]] = defaultdict(list)
        self.valid_accuracy_history: list[tuple[int, float]] = []
        self.logger = CsvMetricLogger(
            self.output_dir / "loss_log.csv",
            [
                "step",
                "loss",
                "cot_loss",
                "loss_action",
                "loss_pos",
                "loss_rot",
                "loss_gripper",
                "tv_loss",
                "content_loss",
                "reference_loss",
                "valid_accuracy",
            ],
        )
        self.validation_logger = ValidationLogger(self.output_dir) if self.valid_loader is not None else None
        self.loss_text_log = self.output_dir / "loss_log.txt"
        self.loss_text_log.write_text(
            "step,total_loss,cot_loss,loss_action,tv_loss,content_loss,reference_loss,valid_accuracy\n",
            encoding="utf-8",
        )

    def _resolve_output_dir(self, base: Path) -> Path:
        if not bool(self.config.attack.get("create_run_dir", True)):
            return base
        if base.name.startswith("run_"):
            return base
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        candidate = base / f"run_{timestamp}"
        suffix = 1
        while candidate.exists():
            candidate = base / f"run_{timestamp}_{suffix:02d}"
            suffix += 1
        return candidate

    def _write_run_config(self) -> None:
        payload = {
            "model": self.config.model,
            "data": self.config.data,
            "attack": self.config.attack,
            "output_dir": self.config.output_dir,
            "device": self.config.device,
            "seed": self.config.seed,
            "smoke": self.config.smoke,
        }
        with open(self.output_dir / "run_config.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump(payload, f, sort_keys=False, allow_unicode=True)

    def run(self) -> None:
        steps = int(self.config.attack.get("steps", 1))
        if self.config.smoke:
            steps = min(steps, 1)
        loss_curve_every = int(self.config.attack.get("loss_curve_every", 10))
        optimizer_name = str(self.config.attack.get("optimizer", "adam")).lower()
        grad_accum_steps = max(1, int(self.config.attack.get("grad_accum_steps", 1)))
        dip_reg_noise_std = float(self.config.attack.get("patch", {}).get("dip_reg_noise_std", 0.0))
        best_patch_metric = self._effective_best_patch_metric()
        optimizer = self._build_optimizer(optimizer_name)
        loader_iter = iter(self.loader)
        best_loss = None
        best_cot = None
        best_valid = None
        best_patch = None
        preview_every = int(self.config.attack.get("preview_every", 0) or 0)
        progress = tqdm.tqdm(range(1, steps + 1), desc=f"{self.config.model_name} attack")
        for step in progress:
            self._zero_grad(optimizer)
            patch = self.patch_param.current_patch(noise_std=dip_reg_noise_std)
            weight_overrides = self._regularizer_weights(step, steps)
            batch = None
            accum_metrics: Dict[str, float] = defaultdict(float)
            valid_accum_steps = 0
            task_loss = patch.sum() * 0.0
            task_loss_for_backward = patch.sum() * 0.0
            for _ in range(grad_accum_steps):
                try:
                    batch = next(loader_iter)
                except StopIteration:
                    loader_iter = iter(self.loader)
                    batch = next(loader_iter)
                metrics = self.adapter.training_step(
                    batch,
                    patch,
                    regularizer_weights=weight_overrides,
                    include_regularizers=False,
                )
                task_loss_for_backward = task_loss_for_backward + metrics["loss"] / grad_accum_steps
                task_loss = task_loss + metrics["loss"].detach()
                valid_accum_steps += 1
                for key, value in metrics.items():
                    if torch.is_tensor(value):
                        value = float(value.detach().cpu())
                    accum_metrics[key] += float(value)
            if valid_accum_steps == 0:
                continue
            reg_patch = self.adapter.regularization_patch(patch)
            reg_loss, reg_metrics = self.adapter.regularization_loss(reg_patch, weight_overrides)
            (task_loss_for_backward + reg_loss).backward()
            self._step_optimizer(optimizer_name, optimizer)
            self.patch_param.clamp_()
            row = {"step": step}
            for key, value in accum_metrics.items():
                row[key] = value / valid_accum_steps
            for key, value in reg_metrics.items():
                if torch.is_tensor(value):
                    value = float(value.detach().cpu())
                row[key] = value
            row["loss"] = float(task_loss.cpu()) / valid_accum_steps + float(reg_loss.detach().cpu())
            current_patch = self.patch_param.current_patch().detach().clamp(0, 1)
            loss_value = float(row["loss"])
            progress.set_postfix(
                loss=f"{loss_value:.4f}",
                cot=f"{float(row.get('cot_loss') or 0.0):.4f}",
                action=f"{float(row.get('loss_action') or 0.0):.4f}",
            )
            tqdm.tqdm.write(
                f"step {step}: loss={loss_value:.6f}, "
                f"cot_loss={float(row.get('cot_loss') or 0.0):.6f}, "
                f"loss_action={float(row.get('loss_action') or 0.0):.6f}"
            )
            should_save_curve = step == 1 or step == steps or (loss_curve_every > 0 and step % loss_curve_every == 0)
            should_save = step == 1 or step % int(self.config.attack.get("save_every", 50)) == 0 or step == steps
            if should_save:
                save_patch_image(current_patch, self.output_dir / "patch_latest.png")
                save_patch_image(current_patch, self.output_dir / f"optimized_patch_step_{step}.png")
                np.save(self.output_dir / f"optimized_patch_step_{step}.npy", current_patch.cpu().numpy())
                self.patch_param.save_checkpoint(self.output_dir)
                with torch.no_grad():
                    self.adapter.preview_step(batch, current_patch, step, str(self.output_dir))
                valid_summary = self._validate(current_patch, step)
                if valid_summary:
                    row["valid_accuracy"] = float(valid_summary.get("accuracy", 0.0))
                    self.valid_accuracy_history.append((step, row["valid_accuracy"]))
            if preview_every > 0 and not should_save and (step == 1 or step % preview_every == 0 or step == steps):
                with torch.no_grad():
                    self.adapter.preview_step(batch, current_patch, step, str(self.output_dir))
            metric_value, best_value, maximize = self._best_metric_values(best_patch_metric, row, best_loss, best_cot, best_valid)
            if best_value is None or (metric_value > best_value if maximize else metric_value < best_value):
                best_loss = loss_value
                best_cot = float(row.get("cot_loss") or 0.0)
                best_valid = float(row.get("valid_accuracy") or 0.0) if "valid_accuracy" in row else best_valid
                best_patch = current_patch.clone()
                save_patch_image(best_patch, self.output_dir / "patch_best.png")
            for key, value in row.items():
                if key == "step":
                    continue
                self.history[key].append(float(value))
            self.logger.log(row)
            self._log_loss_text(row)
            if should_save_curve:
                loss_history = {key: values for key, values in self.history.items() if key != "valid_accuracy"}
                save_loss_curve(loss_history, self.output_dir / "loss_curve.png")
                save_valid_accuracy_curve(self.valid_accuracy_history, self.output_dir / "valid_accuracy_curve.png")
            self.adapter.post_step(current_patch, step, str(self.output_dir))
        if best_patch is not None:
            save_patch_image(best_patch, self.output_dir / "patch_best.png")
        self.patch_param.save_checkpoint(self.output_dir)

    def _validate(self, patch: torch.Tensor, step: int) -> dict | None:
        if self.valid_loader is None or self.validation_logger is None:
            return None
        rows = []
        with torch.inference_mode():
            for batch in self.valid_loader:
                rows.append(self.adapter.validate_batch(batch, patch))
        summary = summarize_validation(step, rows)
        self.validation_logger.log(summary)
        tqdm.tqdm.write(
            f"validation step {step}: accuracy={float(summary.get('accuracy') or 0.0):.4f}, "
            f"correct={int(summary.get('correct') or 0)}/{int(summary.get('total') or 0)}"
        )
        return summary

    @staticmethod
    def _best_metric_values(best_patch_metric: str, row: Dict[str, float], best_loss, best_cot, best_valid) -> tuple[float, float | None, bool]:
        if best_patch_metric == "valid_accuracy":
            return float(row.get("valid_accuracy") or 0.0), best_valid, True
        if best_patch_metric == "cot":
            return float(row.get("cot_loss") or 0.0), best_cot, False
        return float(row["loss"]), best_loss, False

    def _effective_best_patch_metric(self) -> str:
        configured = self.config.attack.get("best_patch_metric")
        if configured is not None:
            return str(configured).lower()
        if self.valid_loader is not None:
            return "valid_accuracy"
        return "total"

    def _build_optimizer(self, optimizer_name: str):
        lr = float(self.config.attack.get("lr", self.config.attack.get("alpha", 1e-2)))
        if optimizer_name == "adam":
            if self.patch_param.mode == "dip":
                lr = float(self.config.attack.get("patch", {}).get("dip_lr", lr))
            return torch.optim.Adam(
                self.patch_param.parameters(),
                lr=lr,
                betas=tuple(self.config.attack.get("betas", [0.9, 0.999])),
                eps=float(self.config.attack.get("eps", 1e-8)),
                weight_decay=float(self.config.attack.get("weight_decay", 0.0)),
            )
        if optimizer_name == "sgd":
            return torch.optim.SGD(
                self.patch_param.parameters(),
                lr=lr,
                momentum=float(self.config.attack.get("momentum", 0.0)),
            )
        if optimizer_name == "pgd":
            if self.patch_param.mode != "pixel":
                raise ValueError("PGD optimizer only supports pixel patch parameterization")
            return None
        raise ValueError(f"Unknown optimizer: {optimizer_name}")

    def _zero_grad(self, optimizer) -> None:
        if optimizer is None:
            patch_grad = self.patch_param.patch.grad
            if patch_grad is not None:
                patch_grad.zero_()
            return
        optimizer.zero_grad(set_to_none=True)

    def _step_optimizer(self, optimizer_name: str, optimizer) -> None:
        if optimizer_name == "pgd":
            self._pgd_step()
            return
        assert optimizer is not None
        optimizer.step()

    def _pgd_step(self) -> None:
        alpha = float(self.config.attack.get("alpha", self.config.attack.get("lr", 1e-2)))
        quantize_to_8bit = bool(self.config.attack.get("quantize_to_8bit", False))
        with torch.no_grad():
            patch_grad = self.patch_param.patch.grad
            if patch_grad is None:
                raise RuntimeError("PGD step requires gradient on pixel patch")
            self.patch_param.patch.sub_(alpha * patch_grad.sign()).clamp_(0.0, 1.0)
            if quantize_to_8bit:
                self.patch_param.patch.mul_(255.0).round_().div_(255.0)
            patch_grad.zero_()

    def _log_loss_text(self, row: Dict[str, float]) -> None:
        values = [
            row.get("step", ""),
            row.get("loss", ""),
            row.get("cot_loss", ""),
            row.get("loss_action", ""),
            row.get("tv_loss", ""),
            row.get("content_loss", ""),
            row.get("reference_loss", ""),
            row.get("valid_accuracy", ""),
        ]
        formatted = [str(values[0])]
        formatted.extend("" if value == "" else f"{float(value):.8f}" for value in values[1:])
        with open(self.loss_text_log, "a", encoding="utf-8") as f:
            f.write(",".join(formatted) + "\n")

    @staticmethod
    def _interpolate_weight(start_weight: float, end_weight: float, step_idx: int, total_steps: int, start_frac: float, end_frac: float) -> float:
        if total_steps <= 1:
            return float(end_weight)
        progress = (step_idx - 1) / max(total_steps - 1, 1)
        if progress <= start_frac:
            return float(start_weight)
        if progress >= end_frac:
            return float(end_weight)
        alpha = (progress - start_frac) / max(end_frac - start_frac, 1e-8)
        return float((1.0 - alpha) * start_weight + alpha * end_weight)

    def _regularizer_weights(self, step: int, total_steps: int) -> Dict[str, float]:
        attack = self.config.attack
        start_frac = float(attack.get("reg_decay_start_frac", 0.0))
        end_frac = float(attack.get("reg_decay_end_frac", 1.0))
        return {
            "tv_weight": self._interpolate_weight(
                float(attack.get("tv_weight", 0.0)),
                float(attack.get("tv_weight_final", attack.get("tv_weight", 0.0))),
                step,
                total_steps,
                start_frac,
                end_frac,
            ),
            "content_weight": self._interpolate_weight(
                float(attack.get("content_weight", 0.0)),
                float(attack.get("content_weight_final", attack.get("content_weight", 0.0))),
                step,
                total_steps,
                start_frac,
                end_frac,
            ),
            "reference_weight": self._interpolate_weight(
                float(attack.get("reference_weight", 0.0)),
                float(attack.get("reference_weight_final", attack.get("reference_weight", 0.0))),
                step,
                total_steps,
                start_frac,
                end_frac,
            ),
        }
