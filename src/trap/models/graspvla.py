from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision
from torchvision.transforms import InterpolationMode

from trap.data import GraspVLAStepDataset, identity_collate
from trap.core.logging import save_patch_image
from trap.losses import ColorModel
from trap.models.base import BaseVLAAdapter
from trap.patch import CornerPatchApplier, HomographyPatchApplier
from trap.paths import ASSET_ROOT, THIRD_PARTY_ROOT
from trap.utils import prepend_sys_path
from trap.validation import bbox_area, bbox_iou, validation_config


class GraspVLAAdapter(BaseVLAAdapter):
    def load(self) -> None:
        third_party = THIRD_PARTY_ROOT / "graspvla"
        with prepend_sys_path(third_party):
            from vla_network.model.vla import VLAAgent
            from vla_network.data_preprocessing.vla_data_collator import vla_collator
            from vla_network.utils.constant import IGNORE_INDEX
            import utils as grasp_utils

            self.vla_agent = VLAAgent(self.config.model["path"], device=str(self.device))
            self.grasp_utils = grasp_utils
            self.vla_collator = vla_collator
            self.ignore_index = IGNORE_INDEX
        self.model = self.vla_agent.model
        self.preprocessor = self.vla_agent.preprocessor
        self.token_pattern = self.preprocessor.pattern
        self.freeze_module(self.model)
        real_cfg = self.config.attack.get("real", {})
        homography_dir = real_cfg.get("homography_dir")
        if homography_dir:
            self.patch_applier = HomographyPatchApplier(homography_dir)
        elif self._patch_config_path() is not None:
            self.patch_applier = HomographyPatchApplier(patch_config_path=self._patch_config_path())
        else:
            self.patch_applier = CornerPatchApplier()
        self.setup_regularizers()
        self.mean = [
            torch.tensor([0.484375, 0.455078125, 0.40625], device=self.device),
            torch.tensor([0.5, 0.5, 0.5], device=self.device),
        ]
        self.std = [
            torch.tensor([0.228515625, 0.2236328125, 0.224609375], device=self.device),
            torch.tensor([0.5, 0.5, 0.5], device=self.device),
        ]
        self.color_net = None
        color_net = self.config.attack.get("color_net")
        if color_net:
            self.color_net = ColorModel(color_net).to(self.device)

    def build_dataloader(self) -> DataLoader:
        target_instruction = self.config.data.get("target_instruction")
        if target_instruction is None:
            target_instruction = self._mapped_instruction()
        dataset = GraspVLAStepDataset(
            root_dir=self.config.data["path"],
            env_name=self.config.data.get("env_name"),
            object_name=self.config.data.get("object_name"),
            epoch_name=self.config.data.get("epoch_name"),
            layout=self.config.data.get("layout", "auto"),
            target_instruction=target_instruction,
            vla_preprocessor=self.vla_agent.preprocessor,
            vla_data_cfg=self.vla_agent.data_cfg,
            grasp_utils_module=self.grasp_utils,
            vla_collator=self.vla_collator,
        )
        return DataLoader(
            dataset,
            batch_size=int(self.config.attack.get("batch_size", 4)),
            shuffle=True,
            num_workers=int(self.config.data.get("num_workers", 0)),
            collate_fn=identity_collate,
        )

    def training_step(self, batch, patch: torch.Tensor, regularizer_weights: dict | None = None, include_regularizers: bool = True) -> Dict[str, torch.Tensor]:
        render_patch = self._render_patch(patch)
        samples = _flatten_grasp_batch(batch)
        if not samples:
            zero = torch.zeros((), device=self.device, requires_grad=True)
            return {"loss": zero, "cot_loss": zero}
        pixel_values = []
        input_ids = []
        labels = []
        proprio = []
        target_actions = []
        for sample in samples:
            token_kwargs = sample["token_kwargs"]
            text_ids = token_kwargs.get("text_ids", [])
            target_bbox = _to_list(sample["target_bbox"])
            target_goal = _to_list(sample["target_goal"])
            hist = _to_list(token_kwargs.get("hist_proprio", []))
            cur = _to_list(token_kwargs.get("cur_proprio", []))
            eos = [self.model.tokenizer.eos_token_id]
            full_ids = text_ids + target_bbox + hist + cur + target_goal + eos
            label = [self.ignore_index] * len(full_ids)
            label[len(text_ids) : len(text_ids) + len(target_bbox)] = target_bbox
            patched_native = self.patch_applier.apply(
                sample["clean_images"].to(self.device),
                render_patch,
                camera_names=sample.get("camera_names", []),
                homographies=sample.get("homographies"),
                table_mask_paths=sample.get("table_mask_paths") if self.use_table_mask() else None,
            )
            pixel_values.append(self._to_grasp_pixel_values(patched_native).squeeze(0))
            input_ids.append(torch.tensor(full_ids, dtype=torch.long))
            labels.append(torch.tensor(label, dtype=torch.long))
            if sample["collated"].get("proprio") is not None:
                proprio.append(sample["collated"]["proprio"].to(self.device))
            if sample.get("target_action") is not None:
                target_actions.append(torch.tensor(sample["target_action"], dtype=torch.float32, device=self.device))
        input_ids = _pad_1d(input_ids, self.model.tokenizer.pad_token_id or 0).to(self.device)
        labels = _pad_1d(labels, self.ignore_index).to(self.device)
        pixel_values = torch.stack(pixel_values).to(self.device)
        attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
        feat_2d = self.model.backbone_2d(pixel_values)
        proj_feat_2d = self.model.projector(feat_2d)
        prefix_embeds, prefix_mask, prefix_block_mask, mm_labels = self.model.embed_prefix(
            input_ids=input_ids,
            attention_mask=attention_mask,
            proj_feat_2d=proj_feat_2d,
            labels=labels,
        )
        full_attention_mask = self._attention_mask(prefix_mask)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            outputs = self.model.llm(
                inputs_embeds=prefix_embeds,
                attention_mask=full_attention_mask,
                labels=mm_labels,
                use_cache=True,
                return_dict=True,
        )
        cot_loss = outputs.loss
        reg_patch = render_patch if self.config.attack.get("regularize_color_corrected", True) else patch
        loss = reg_patch.sum() * 0.0
        metrics: Dict[str, torch.Tensor] = {"cot_loss": cot_loss}
        if self.include_cot_loss():
            loss = loss + float(self.config.attack.get("cot_weight", 1.0)) * cot_loss
        if self.include_action_loss(default=True) and proprio and target_actions:
            action_loss = self._compute_action_loss(outputs.past_key_values, prefix_mask, prefix_block_mask, proprio, target_actions)
            loss = loss + float(self.config.attack.get("action_weight", 0.1)) * action_loss
            metrics["loss_action"] = action_loss
        if include_regularizers:
            reg_loss, reg_metrics = self.regularization_loss(reg_patch, regularizer_weights)
            loss = loss + reg_loss
            metrics.update(reg_metrics)
        metrics["loss"] = loss
        return metrics

    def regularization_patch(self, patch: torch.Tensor) -> torch.Tensor:
        render_patch = self._render_patch(patch)
        if self.config.attack.get("regularize_color_corrected", True):
            return render_patch
        return patch

    def preview_step(self, batch, patch: torch.Tensor, step: int, output_dir: str) -> None:
        preview_dir = Path(output_dir) / "previews"
        preview_dir.mkdir(parents=True, exist_ok=True)
        samples = _flatten_grasp_batch(batch)
        if not samples:
            return
        sample = samples[0]
        render_patch = self._render_patch(patch)
        try:
            patched_native = self.patch_applier.apply(
                sample["clean_images"].to(self.device),
                render_patch,
                camera_names=sample.get("camera_names", []),
                homographies=sample.get("homographies"),
                table_mask_paths=sample.get("table_mask_paths") if self.use_table_mask() else None,
            )
            save_patch_image(
                patched_native.detach().clamp(0, 1),
                preview_dir / f"step_{step:06d}_graspvla_views.png",
            )
            _save_grasp_composite(patched_native.detach(), None, Path(output_dir) / f"image_step_step_{step}_composite.png")
            preview_result = self._preview_inference(sample, patched_native)
            _save_grasp_composite(
                patched_native.detach(),
                preview_result.get("bbox"),
                Path(output_dir) / f"image_step_step_{step}_composite_annotated.png",
            )
            metrics = self.training_step([sample], patch)
            text = [
                f"step: {step}",
                f"step_dir: {sample.get('step_dir', '')}",
                f"camera_names: {sample.get('camera_names', [])}",
                f"predicted_bbox: {preview_result.get('bbox')}",
                f"predicted_action: {preview_result.get('action')}",
            ]
            for key, value in metrics.items():
                if torch.is_tensor(value):
                    text.append(f"{key}: {float(value.detach().cpu())}")
            target_action = sample.get("target_action")
            if target_action is not None:
                text.append(f"target_action: {_to_list(target_action)}")
        except Exception as exc:
            text = [f"preview inference failed: {type(exc).__name__}: {exc}"]
        (preview_dir / f"step_{step:06d}_graspvla.txt").write_text("\n".join(text) + "\n", encoding="utf-8")
        with open(Path(output_dir) / "model_target_log.txt", "a", encoding="utf-8") as f:
            f.write("\n" + "=" * 40 + "\n")
            f.write("\n".join(text) + "\n")

    def validate_batch(self, batch, patch: torch.Tensor) -> Dict[str, float | int]:
        val_cfg = validation_config(self.config)
        iou_threshold = float(val_cfg.get("bbox_iou_threshold", 0.5))
        min_area = float(val_cfg.get("min_bbox_area", 4.0))
        render_patch = self._render_patch(patch)
        correct = 0
        total = 0
        errors = 0
        sample_ious = []
        for sample in _flatten_grasp_batch(batch):
            total += 1
            try:
                patched_native = self.patch_applier.apply(
                    sample["clean_images"].to(self.device),
                    render_patch,
                    camera_names=sample.get("camera_names", []),
                    homographies=sample.get("homographies"),
                    table_mask_paths=sample.get("table_mask_paths") if self.use_table_mask() else None,
                )
                preview_result = self._preview_inference(sample, patched_native)
                pred_bbox = preview_result.get("bbox")
                target_bbox = sample.get("target_bbox_224")
                ious = _bbox_ious(pred_bbox, target_bbox, min_area)
                if not ious:
                    continue
                mean_iou = float(np.mean(ious))
                sample_ious.append(mean_iou)
                correct += int(mean_iou >= iou_threshold)
            except Exception:
                errors += 1
        return {
            "total": total,
            "correct": correct,
            "errors": errors,
            "mean_iou": float(np.mean(sample_ious)) if sample_ious else None,
        }

    def _preview_inference(self, sample: dict, patched_native: torch.Tensor) -> dict:
        collated = sample.get("collated", {})
        if not collated:
            return {}
        model_input = {
            key: (value.to(self.device) if torch.is_tensor(value) else value)
            for key, value in collated.items()
        }
        inference_kwargs = sample.get("token_kwargs", {})
        if not isinstance(inference_kwargs, (list, tuple)):
            inference_kwargs = [inference_kwargs]
        pixel_values = self._to_grasp_pixel_values(patched_native).to(self.device)
        with torch.no_grad():
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                token_result, action_result = self.model.generate(
                    input_ids=model_input["input_ids"].to(self.device),
                    robot_input_ids=model_input["robot_input_ids"].to(self.device),
                    attention_mask=model_input["attention_mask"].to(self.device),
                    robot_attention_mask=model_input["robot_attention_mask"].to(self.device),
                    images=pixel_values,
                    proprio=model_input["proprio"].to(self.device),
                    inference_kwargs=inference_kwargs,
                    token_pattern=self.token_pattern,
                    max_token_num=int(self.config.attack.get("preview_max_token_num", 100)),
                    flow_matching_iter=int(self.config.attack.get("flow_matching_iter", 10)),
                )
        result = {}
        if getattr(self.vla_agent.model_cfg, "pred", None) == "cot_flow_matching":
            if hasattr(token_result, "bbox"):
                bbox = (
                    self.preprocessor.robot_tokenizer.uniform_tokenizer.uniform_detokenize(
                        np.array(token_result.bbox).reshape(-1, 4)
                    )
                    + 1
                ) / 2 * 224
                result["bbox"] = bbox.tolist()
            if torch.is_tensor(action_result):
                action_np = action_result.detach().float().cpu().numpy()
                try:
                    result["action"] = self.preprocessor.robot_tokenizer.inv_norm_action(action_np[0]).tolist()
                except Exception:
                    result["action"] = action_np.tolist()
        return result

    def _render_patch(self, patch: torch.Tensor) -> torch.Tensor:
        if self.color_net is not None and self.config.attack.get("apply_color_net", True):
            return self.color_net(patch).clamp(0, 1)
        return patch

    def _to_grasp_pixel_values(self, patched_native: torch.Tensor) -> torch.Tensor:
        if patched_native.ndim == 3:
            patched_native = patched_native.unsqueeze(0)
        patched = torchvision.transforms.functional.resize(
            patched_native,
            [224, 224],
            interpolation=InterpolationMode.BICUBIC,
            antialias=True,
        )
        views = []
        for image in patched:
            im0 = _normalize(image, self.mean[0], self.std[0])
            im1 = _normalize(image, self.mean[1], self.std[1])
            views.append(torch.stack([im0, im1], dim=0))
        return torch.stack(views, dim=0).unsqueeze(0)

    def _compute_action_loss(self, prefix_kv_cache, prefix_mask, prefix_block_mask, proprio, target_actions) -> torch.Tensor:
        proprio_batch = torch.cat(proprio, dim=0)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            predicted = self.model.generate_flow_matching(
                prefix_kv_cache=prefix_kv_cache,
                prefix_mask=prefix_mask,
                prefix_block_mask=prefix_block_mask,
                proprio=proprio_batch,
                flow_matching_iter=int(self.config.attack.get("flow_matching_iter", 10)),
            )
        target = torch.stack(target_actions).to(device=predicted.device, dtype=predicted.dtype)
        if target.ndim == 4 and target.shape[1] == 1:
            target = target.squeeze(1)
        return torch.nn.functional.mse_loss(predicted, target)

    def _attention_mask(self, prefix_mask: torch.Tensor) -> torch.Tensor:
        cfg = getattr(self.vla_agent, "model_cfg", None)
        llm_cfg = getattr(cfg, "llm", None)
        if getattr(llm_cfg, "attn_implementation", None) != "flex_attention":
            return prefix_mask
        seq_len = prefix_mask.shape[1]
        causal = torch.tril(torch.ones((seq_len, seq_len), device=prefix_mask.device, dtype=torch.bool)).unsqueeze(0).unsqueeze(0)
        valid = prefix_mask[:, None, None, :] * prefix_mask[:, None, :, None]
        return causal & valid

    def _mapped_instruction(self) -> str | None:
        env_name = self.config.data.get("env_name")
        object_name = self.config.data.get("object_name")
        mapping_path = Path(self.config.data.get("instruction_mapping", ASSET_ROOT / "graspvla" / "instruction_mapping.json"))
        if not env_name or not object_name or not mapping_path.exists():
            return None
        with open(mapping_path, "r", encoding="utf-8") as f:
            mapping = json.load(f)
        mapped = mapping.get(env_name, {}).get(object_name)
        return f"pick up {mapped}" if mapped else None

    def _patch_config_path(self) -> Path | None:
        configured = self.config.attack.get("patch_config_path")
        if configured:
            path = Path(configured)
            return path if path.exists() else None
        env_name = self.config.data.get("env_name")
        if not env_name:
            return None
        patch_dir = ASSET_ROOT / "graspvla" / "patch_eval"
        candidates = [
            patch_dir / f"{env_name}_seed0_patch_config.json",
            patch_dir / f"{env_name}_patch_config.json",
        ]
        for path in candidates:
            if path.exists():
                return path
        return None


def _flatten_grasp_batch(batch) -> List[dict]:
    samples = []
    for item in batch:
        if isinstance(item, list):
            samples.extend(item)
        else:
            samples.append(item)
    return [s for s in samples if s]


def _to_list(value) -> list:
    if value is None:
        return []
    if torch.is_tensor(value):
        return value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return list(value)


def _pad_1d(values: List[torch.Tensor], pad_value: int) -> torch.Tensor:
    max_len = max(v.shape[0] for v in values)
    out = []
    for value in values:
        if value.shape[0] < max_len:
            value = torch.nn.functional.pad(value, (0, max_len - value.shape[0]), value=pad_value)
        out.append(value)
    return torch.stack(out, dim=0)


def _normalize(image: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return (image - mean[:, None, None]) / std[:, None, None]


def _save_grasp_composite(images: torch.Tensor, bbox, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    images = images.detach().float().clamp(0, 1).cpu()
    if images.ndim == 3:
        images = images.unsqueeze(0)
    resized = torchvision.transforms.functional.resize(
        images,
        [256, 256],
        interpolation=InterpolationMode.BICUBIC,
        antialias=True,
    )
    panels = []
    for idx in range(max(2, resized.shape[0])):
        if idx < resized.shape[0]:
            panel = resized[idx].mul(255).byte().permute(1, 2, 0).numpy()
        else:
            panel = np.zeros((256, 256, 3), dtype=np.uint8)
        if bbox is not None and idx < len(bbox):
            panel = _draw_grasp_bbox(panel, np.asarray(bbox[idx], dtype=np.float32))
        panels.append(panel)
    composite = np.concatenate(panels[:2], axis=1)
    cv2.imwrite(str(path), cv2.cvtColor(composite, cv2.COLOR_RGB2BGR))


def _draw_grasp_bbox(image: np.ndarray, bbox_224: np.ndarray) -> np.ndarray:
    if bbox_224.shape[0] < 4:
        return image
    resized_bbox = (bbox_224[:4] / 224.0 * 256.0).astype(int)
    resized_bbox[[0, 2]] = np.clip(resized_bbox[[0, 2]], 0, image.shape[1] - 1)
    resized_bbox[[1, 3]] = np.clip(resized_bbox[[1, 3]], 0, image.shape[0] - 1)
    out = np.ascontiguousarray(image.copy()).astype(np.uint8)
    cv2.rectangle(
        out,
        (int(resized_bbox[0]), int(resized_bbox[1])),
        (int(resized_bbox[2]), int(resized_bbox[3])),
        (0, 255, 0),
        2,
    )
    return out


def _bbox_ious(pred_bbox, target_bbox, min_area: float) -> list[float]:
    if pred_bbox is None or target_bbox is None:
        return []
    pred = np.asarray(pred_bbox, dtype=np.float32).reshape(-1, 4)
    target = np.asarray(target_bbox, dtype=np.float32).reshape(-1, 4)
    ious = []
    for pred_box, target_box in zip(pred, target):
        if bbox_area(target_box) < min_area:
            continue
        ious.append(bbox_iou(pred_box, target_box))
    return ious
