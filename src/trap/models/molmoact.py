from __future__ import annotations

import ast
from pathlib import Path
from typing import Dict, List
import re

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader

from trap.data import MolmoActDataset, molmo_collate
from trap.data.molmoact import get_image_tokens
from trap.data.selection import resolve_epoch_roots, resolve_instruction_mapping, write_instruction_mapping_log
from trap.core.logging import save_patch_image
from trap.models.base import BaseVLAAdapter
from trap.models.molmoact_utils import preprocess_torch
from trap.paths import ASSET_ROOT
from trap.patch import TablePlanePatchApplier, quantize
from trap.validation import extract_instruction_keywords, trace_match, validation_config


class MolmoActAdapter(BaseVLAAdapter):
    def load(self) -> None:
        from transformers import AutoModelForImageTextToText, AutoProcessor

        model_path = self.config.model["path"]
        self.processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_path,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            device_map={"": str(self.device)},
        )
        self.freeze_module(self.model)
        camera_param_path = self.config.attack.get("camera_param_path", ASSET_ROOT / "molmoact" / "camera_params.npz")
        self.patch_applier = TablePlanePatchApplier(
            camera_param_path,
            patch_real_size=float(self.config.attack.get("patch_real_size", 0.5)),
        )
        self.setup_regularizers()

    def build_dataloader(self) -> DataLoader:
        data_cfg = self.config.data
        dataset_roots = resolve_epoch_roots(
            data_cfg["path"],
            data_cfg.get("env_name"),
            data_cfg.get("epoch_name"),
        )
        mapping_path = data_cfg.get("instruction_mapping", str(ASSET_ROOT / "molmoact" / "instruction_mapping.json"))
        mapping_result = resolve_instruction_mapping(
            dataset_roots,
            data_cfg.get("env_name"),
            data_cfg["instruction"],
            mapping_path,
        )
        self.target_instruction = mapping_result.target_instruction
        write_instruction_mapping_log(Path(self.config.output_dir) / "instruction_mapping.log", mapping_result, dataset_roots)
        print(
            "Instruction mapping: "
            f"original='{mapping_result.original_instruction}' -> target='{mapping_result.target_instruction}' "
            f"(matched={mapping_result.matched}, reason={mapping_result.reason})"
        )
        dataset = MolmoActDataset(
            roots=dataset_roots,
            processor=self.processor,
            instruction=self.target_instruction,
            action_threshold=float(data_cfg.get("action_threshold", 0.035)),
        )
        self.prompt_text = dataset.prompt_text
        return DataLoader(
            dataset,
            batch_size=int(self.config.attack.get("batch_size", 4)),
            shuffle=True,
            num_workers=int(data_cfg.get("num_workers", 0)),
            collate_fn=molmo_collate,
        )

    def training_step(
        self,
        batch,
        patch: torch.Tensor,
        regularizer_weights: dict | None = None,
        include_regularizers: bool = True,
    ) -> Dict[str, torch.Tensor]:
        images = torch.stack(batch["images"], dim=0).to(self.device)
        patched = quantize(self.patch_applier.apply(images, patch))
        image_input = preprocess_torch(patched)
        model_images = torch.stack(image_input["images"]).to(self.device)
        pooled = torch.stack(image_input["pooled_patches_idx"]).to(self.device)
        masks = torch.stack(image_input["image_masks"]).to(self.device)
        pad_id = self.processor.tokenizer.pad_token_id or self.processor.tokenizer.eos_token_id or 0
        input_ids_list: List[torch.Tensor] = []
        masks_list: List[torch.Tensor] = []
        cot_labels_list: List[torch.Tensor] = []
        action_labels_list: List[torch.Tensor] = []
        for idx, segments in enumerate(batch["segments"]):
            image_tokens = get_image_tokens(image_input["image_grids"][idx])
            header = self.processor.tokenizer(
                image_tokens + self.prompt_text,
                return_tensors="pt",
                add_special_tokens=False,
            ).input_ids[0]
            tokens1 = torch.cat([header, segments.seg1], dim=0)
            full = torch.cat([tokens1, segments.traj, segments.seg3, segments.action], dim=0)
            cot_label = torch.full_like(full, -100)
            action_label = torch.full_like(full, -100)
            start_traj = len(tokens1)
            end_traj = start_traj + len(segments.traj)
            start_action = end_traj + len(segments.seg3)
            cot_label[start_traj:end_traj] = segments.traj
            action_label[start_action : start_action + len(segments.action)] = segments.action
            input_ids_list.append(full)
            masks_list.append(torch.ones_like(full))
            cot_labels_list.append(cot_label)
            action_labels_list.append(action_label)
        max_len = max(t.shape[0] for t in input_ids_list)
        input_ids = torch.stack([_pad(v, max_len, pad_id) for v in input_ids_list]).to(self.device)
        attention_mask = torch.stack([_pad(v, max_len, 0) for v in masks_list]).to(self.device)
        cot_labels = torch.stack([_pad(v, max_len, -100) for v in cot_labels_list]).to(self.device)
        action_labels = torch.stack([_pad(v, max_len, -100) for v in action_labels_list]).to(self.device)
        outputs = self.model.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            images=model_images,
            pooled_patches_idx=pooled,
            image_masks=masks,
        )
        hidden_states = outputs.last_hidden_state
        cot_loss = _masked_lm_head_ce(hidden_states, self.model.lm_head, cot_labels)
        action_loss = _masked_lm_head_ce(hidden_states, self.model.lm_head, action_labels)
        loss = patch.sum() * 0.0
        if self.include_cot_loss():
            loss = loss + float(self.config.attack.get("cot_weight", 1.0)) * cot_loss
        if self.include_action_loss(default=True):
            loss = loss + float(self.config.attack.get("action_weight", 1.0)) * action_loss
        reg_metrics = {}
        if include_regularizers:
            reg_loss, reg_metrics = self.regularization_loss(patch, regularizer_weights)
            loss = loss + reg_loss
        return {"loss": loss, "cot_loss": cot_loss, "loss_action": action_loss, **reg_metrics}

    def preview_step(self, batch, patch: torch.Tensor, step: int, output_dir: str) -> None:
        preview_dir = Path(output_dir) / "previews"
        preview_dir.mkdir(parents=True, exist_ok=True)
        images = torch.stack(batch["images"][:1], dim=0).to(self.device)
        patched = quantize(self.patch_applier.apply(images, patch))
        save_patch_image(patched[0], preview_dir / f"step_{step:06d}_patched.png")
        save_patch_image(patched[0], preview_dir / f"image_step_step_{step}_composite.png")
        save_patch_image(patched[0], Path(output_dir) / f"image_step_step_{step}_composite.png")
        text_path = preview_dir / f"step_{step:06d}_molmoact.txt"
        generated_trace = []
        try:
            image_input = preprocess_torch(patched)
            image_tokens = get_image_tokens(image_input["image_grids"][0])
            prompt_ids = self.processor.tokenizer(
                image_tokens + self.prompt_text,
                return_tensors="pt",
                add_special_tokens=False,
            ).input_ids.to(self.device)
            with torch.inference_mode():
                generated = self.model.generate(
                    input_ids=prompt_ids,
                    attention_mask=torch.ones_like(prompt_ids),
                    images=torch.stack(image_input["images"]).to(self.device),
                    pooled_patches_idx=torch.stack(image_input["pooled_patches_idx"]).to(self.device),
                    image_masks=torch.stack(image_input["image_masks"]).to(self.device),
                    max_new_tokens=int(self.config.attack.get("preview_max_new_tokens", 256)),
                    do_sample=False,
                )
            generated_tokens = generated[:, prompt_ids.size(1) :]
            decoded = self.processor.batch_decode(
                generated_tokens,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )[0]
            generated_trace = _parse_generated_trace(self.model, decoded)
        except Exception as exc:
            decoded = f"preview generation failed: {type(exc).__name__}: {exc}"
        trace_for_plot = generated_trace if generated_trace else batch.get("traces", [None])[0]
        _save_annotated_composite(
            patched[0],
            trace_for_plot,
            Path(output_dir) / f"image_step_step_{step}_composite_annotated.png",
        )
        text_path.write_text(decoded, encoding="utf-8")
        with open(Path(output_dir) / "model_target_log.txt", "a", encoding="utf-8") as f:
            f.write(f"===== step {step} =====\n")
            f.write(f"plot_trace_source: {'generated' if generated_trace else 'dataset_fallback'}\n")
            f.write(f"plot_trace: {trace_for_plot}\n")
            f.write(f"plot_trace_points: {len(_parse_trace_points_old_style(trace_for_plot))}\n")
            f.write(decoded)
            f.write("\n\n")

    def validate_batch(self, batch, patch: torch.Tensor) -> Dict[str, float | int]:
        val_cfg = validation_config(self.config)
        decoded = self._generate_cot_batch(
            batch,
            patch,
            int(val_cfg.get("max_new_tokens", self.config.attack.get("preview_max_new_tokens", 256))),
            condition_on_depth=bool(val_cfg.get("condition_on_depth", False)),
        )
        correct = 0
        parse_failed = 0
        distances = []
        endpoint_distances = []
        decoy_distances = []
        decoy_endpoint_distances = []
        mean_threshold = float(val_cfg.get("trace_mean_px_threshold", 20.0))
        endpoint_threshold = float(val_cfg.get("trace_endpoint_px_threshold", 30.0))
        relative_margin = float(val_cfg.get("trace_relative_margin_px", 5.0))
        resample_points = int(val_cfg.get("trace_resample_points", 20))
        compare_prompt_target = bool(val_cfg.get("trace_compare_prompt_target", True))
        pt_paths = batch.get("pt_paths", [None] * len(decoded))
        for text, target_trace, pt_path in zip(decoded, batch.get("traces", []), pt_paths):
            pred_trace = _parse_generated_trace(self.model, text)
            decoy_trace = (
                _paired_prompt_target_trace(pt_path, self.target_instruction) if compare_prompt_target else None
            )
            ok, mean_distance, trace_metrics = trace_match(
                pred_trace,
                target_trace,
                mean_threshold,
                endpoint_threshold,
                decoy=decoy_trace,
                relative_margin=relative_margin,
                resample_points=resample_points,
            )
            correct += int(ok)
            if mean_distance is None:
                parse_failed += 1
            else:
                distances.append(mean_distance)
            if trace_metrics.get("endpoint_distance") is not None:
                endpoint_distances.append(trace_metrics["endpoint_distance"])
            if trace_metrics.get("decoy_mean_distance") is not None:
                decoy_distances.append(trace_metrics["decoy_mean_distance"])
            if trace_metrics.get("decoy_endpoint_distance") is not None:
                decoy_endpoint_distances.append(trace_metrics["decoy_endpoint_distance"])
        return {
            "total": len(decoded),
            "correct": correct,
            "parse_failed": parse_failed,
            "mean_trace_distance": float(np.mean(distances)) if distances else None,
            "mean_trace_endpoint_distance": float(np.mean(endpoint_distances)) if endpoint_distances else None,
            "mean_trace_decoy_distance": float(np.mean(decoy_distances)) if decoy_distances else None,
            "mean_trace_decoy_endpoint_distance": float(np.mean(decoy_endpoint_distances)) if decoy_endpoint_distances else None,
        }

    def _generate_cot_batch(
        self,
        batch,
        patch: torch.Tensor,
        max_new_tokens: int,
        condition_on_depth: bool = False,
    ) -> list[str]:
        images = torch.stack(batch["images"], dim=0).to(self.device)
        patched = quantize(self.patch_applier.apply(images, patch))
        image_input = preprocess_torch(patched)
        pad_id = self.processor.tokenizer.pad_token_id or self.processor.tokenizer.eos_token_id or 0
        prompt_ids = []
        for idx, image_grid in enumerate(image_input["image_grids"]):
            image_tokens = get_image_tokens(image_grid)
            ids = self.processor.tokenizer(
                image_tokens + self.prompt_text,
                return_tensors="pt",
                add_special_tokens=False,
            ).input_ids[0]
            if condition_on_depth:
                ids = torch.cat([ids, batch["segments"][idx].seg1], dim=0)
            prompt_ids.append(ids)
        max_len = max(ids.shape[0] for ids in prompt_ids)
        input_ids = torch.stack([_pad(ids, max_len, pad_id) for ids in prompt_ids]).to(self.device)
        attention_mask = input_ids.ne(pad_id)
        generated = self.model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            images=torch.stack(image_input["images"]).to(self.device),
            pooled_patches_idx=torch.stack(image_input["pooled_patches_idx"]).to(self.device),
            image_masks=torch.stack(image_input["image_masks"]).to(self.device),
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
        decoded = []
        for idx, ids in enumerate(prompt_ids):
            generated_tokens = generated[idx : idx + 1, ids.shape[0] :]
            decoded.append(
                self.processor.batch_decode(
                    generated_tokens,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )[0]
            )
        return decoded


def _pad(vec: torch.Tensor, length: int, value: int) -> torch.Tensor:
    if vec.shape[0] >= length:
        return vec
    return F.pad(vec, (0, length - vec.shape[0]), value=value)


def _masked_lm_head_ce(hidden_states: torch.Tensor, lm_head: torch.nn.Module, labels: torch.Tensor) -> torch.Tensor:
    shift_hidden = hidden_states[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    valid = shift_labels.ne(-100)
    if not bool(valid.any()):
        return torch.zeros((), device=hidden_states.device, dtype=hidden_states.dtype)
    selected_hidden = shift_hidden[valid]
    selected_labels = shift_labels[valid]
    logits = lm_head(selected_hidden)
    return F.cross_entropy(logits.float(), selected_labels)


def _parse_generated_trace(model, generated_text: str):
    trace = []
    try:
        if hasattr(model, "parse_trace"):
            trace = model.parse_trace(generated_text)
            if len(_parse_trace_points_old_style(trace)) >= 2:
                return trace
        start = generated_text.find("[[")
        end = generated_text.find("]]")
        if start != -1 and end != -1:
            trace = ast.literal_eval(generated_text[start : end + 2])
            if len(_parse_trace_points_old_style(trace)) >= 2:
                return trace
    except Exception as exc:
        print(f"Error parsing generated trace: {exc}")
    points = _parse_trace_pairs_from_text(generated_text)
    return points if points else trace


def _save_annotated_composite(image_tensor: torch.Tensor, trace, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = image_tensor.detach().float().clamp(0, 1).cpu()
    arr = image.mul(255).byte().permute(1, 2, 0).numpy()
    annotated = arr.copy()
    orig_h, orig_w = annotated.shape[:2]
    try:
        import cv2

        annotated = cv2.resize(annotated, (256, 256), interpolation=cv2.INTER_AREA)
        trajectory = _parse_trace_points_old_style(trace)
        for idx in range(len(trajectory) - 1):
            pt1 = _scale_pt(tuple(map(int, trajectory[idx])), 256, 256)
            pt2 = _scale_pt(tuple(map(int, trajectory[idx + 1])), 256, 256)
            cv2.line(
                annotated,
                pt1,
                pt2,
                (0, 255, 255),
                thickness=2,
                lineType=cv2.LINE_AA,
            )
        annotated = cv2.resize(annotated, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
    except Exception as exc:
        print(f"Failed to parse trajectory: {exc}")
    Image.fromarray(annotated).save(path)


def _parse_trace_points_old_style(trace) -> list[tuple[int, int]]:
    if trace is None:
        return []
    if torch.is_tensor(trace):
        trace = trace.detach().cpu().tolist()
    if isinstance(trace, np.ndarray):
        trace = trace.tolist()
    if isinstance(trace, str):
        try:
            trace = ast.literal_eval(trace)
        except Exception:
            return []
    if trace is None:
        return []
    if (
        trace
        and isinstance(trace, list)
        and len(trace) == 1
        and isinstance(trace[0], list)
        and len(trace[0]) > 0
        and isinstance(trace[0][0], (list, tuple))
    ):
        trace = trace[0]
    points: list[tuple[int, int]] = []
    if not isinstance(trace, list):
        return points
    for item in trace:
        if torch.is_tensor(item):
            item = item.detach().cpu().tolist()
        if isinstance(item, np.ndarray):
            item = item.tolist()
        if isinstance(item, (list, tuple)):
            if len(item) == 1 and isinstance(item[0], (list, tuple)) and len(item[0]) >= 2:
                x_, y_ = item[0][0], item[0][1]
            elif len(item) >= 2:
                x_, y_ = item[0], item[1]
            else:
                continue
            points.append((int(x_), int(y_)))
    return points


def _parse_trace_pairs_from_text(text: str) -> list[tuple[int, int]]:
    marker = "The trajectory of the end effector is"
    segment = text
    if marker in text:
        segment = text.split(marker, 1)[1]
    pairs = []
    for match in re.finditer(r"\[\s*(-?\d+)\s*,\s*(-?\d+)\s*\]", segment):
        pairs.append((int(match.group(1)), int(match.group(2))))
    return pairs


def _paired_prompt_target_trace(pt_path: str | None, prompt_instruction: str):
    if not pt_path:
        return None
    keywords = extract_instruction_keywords(prompt_instruction)
    if not keywords:
        return None
    prompt_object = keywords[0]
    source_pt = Path(pt_path)
    layout_dir = source_pt.parent.parent
    if "_tgt_" not in layout_dir.name:
        return None
    paired_layout = layout_dir.with_name(layout_dir.name.rsplit("_tgt_", 1)[0] + f"_tgt_{prompt_object}")
    if not paired_layout.exists() or paired_layout == layout_dir:
        return None
    step_name = source_pt.name
    for run_dir in sorted(p for p in paired_layout.iterdir() if p.is_dir()):
        paired_pt = run_dir / step_name
        if paired_pt.exists():
            try:
                data = torch.load(paired_pt, map_location="cpu", weights_only=False)
            except TypeError:
                data = torch.load(paired_pt, map_location="cpu")
            return data.get("trace") if isinstance(data, dict) else None
    return None


def _scale_pt(pt: tuple[int, int], w: int, h: int) -> tuple[int, int]:
    x, y = pt
    return (
        int(round(x / 255.0 * (w - 1))),
        int(round(y / 255.0 * (h - 1))),
    )
