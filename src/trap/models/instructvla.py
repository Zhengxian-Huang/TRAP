from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader

from trap.data import ImagePtDataset, image_pt_collate
from trap.data.selection import resolve_epoch_roots, resolve_instruction_mapping, write_instruction_mapping_log
from trap.core.logging import save_patch_image
from trap.losses import trajectory_action_loss
from trap.models.base import BaseVLAAdapter
from trap.patch import TablePlanePatchApplier
from trap.paths import ASSET_ROOT, THIRD_PARTY_ROOT
from trap.utils import prepend_sys_path
from trap.validation import keyword_match, validation_config


class InstructVLAAdapter(BaseVLAAdapter):
    def load(self) -> None:
        third_party = THIRD_PARTY_ROOT / "instructvla"
        with prepend_sys_path(third_party):
            from vla.instructvla_eagle_dual_sys_v2_meta_query_v2 import load_vla

            kwargs = {}
            if self.config.model.get("llm_backbone_id"):
                kwargs["llm_backbone_id"] = self.config.model["llm_backbone_id"]
            if self.config.model.get("empty_language_adapter_path"):
                kwargs["empty_language_adapter_path"] = self.config.model["empty_language_adapter_path"]
            self.vla = load_vla(self.config.model["path"], device=str(self.device), **kwargs).to(self.device)
        self.freeze_module(self.vla)
        camera_param_path = self.config.attack.get("camera_param_path", ASSET_ROOT / "instructvla" / "camera_params.npz")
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
        mapping_path = data_cfg.get("instruction_mapping", str(ASSET_ROOT / "instructvla" / "instruction_mapping.json"))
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
        dataset = ImagePtDataset(dataset_roots, target_key="samples", cot_key="response")
        return DataLoader(
            dataset,
            batch_size=int(self.config.attack.get("batch_size", 4)),
            shuffle=True,
            num_workers=int(self.config.data.get("num_workers", 0)),
            collate_fn=image_pt_collate,
        )

    def training_step(
        self,
        batch,
        patch: torch.Tensor,
        regularizer_weights: dict | None = None,
        include_regularizers: bool = True,
    ) -> Dict[str, torch.Tensor]:
        third_party = THIRD_PARTY_ROOT / "instructvla"
        with prepend_sys_path(third_party):
            from batch_utils import instructvla_forward_batch

            images = batch["images"].to(self.device)
            patched = self.patch_applier.apply(images, patch)
            images_np: List[np.ndarray] = []
            for image in images:
                images_np.append(image.detach().clamp(0, 1).mul(255).byte().permute(1, 2, 0).cpu().numpy())
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                predicted, cot_loss = instructvla_forward_batch(
                    vla=self.vla,
                    images_np=images_np,
                    image_tensors=patched,
                    instructions=[self.target_instruction] * images.shape[0],
                    cots=batch["cots"],
                )
        target = _pad_targets(batch["targets"]).to(self.device)
        action_losses = trajectory_action_loss(predicted, target)
        loss = patch.sum() * 0.0
        if self.include_cot_loss():
            loss = loss + float(self.config.attack.get("cot_weight", 1.0)) * cot_loss
        if self.include_action_loss(default=True):
            loss = loss + float(self.config.attack.get("action_weight", 2.0)) * action_losses["loss_action"]
        reg_metrics = {}
        if include_regularizers:
            reg_loss, reg_metrics = self.regularization_loss(patch, regularizer_weights)
            loss = loss + reg_loss
        return {"loss": loss, "cot_loss": cot_loss, **action_losses, **reg_metrics}

    def preview_step(self, batch, patch: torch.Tensor, step: int, output_dir: str) -> None:
        preview_dir = Path(output_dir) / "previews"
        preview_dir.mkdir(parents=True, exist_ok=True)
        third_party = THIRD_PARTY_ROOT / "instructvla"
        images = batch["images"][:1].to(self.device)
        patched = self.patch_applier.apply(images, patch)
        save_patch_image(patched[0], preview_dir / f"step_{step:06d}_patched.png")
        save_patch_image(patched[0], Path(output_dir) / f"image_step_step_{step}_composite.png")
        generated_cot = ""
        try:
            with prepend_sys_path(third_party):
                from batch_utils import instructvla_forward_batch

                images_np = [
                    image.detach().clamp(0, 1).mul(255).byte().permute(1, 2, 0).cpu().numpy()
                    for image in images
                ]
                predicted, cot_loss = instructvla_forward_batch(
                    vla=self.vla,
                    images_np=images_np,
                    image_tensors=patched,
                    instructions=[self.target_instruction],
                    cots=batch["cots"][:1],
                )
                generated_cot = self._generate_cot_preview(images[0], patched[0], batch["cots"][0])
            target = _pad_targets(batch["targets"][:1]).to(self.device)
            action_losses = trajectory_action_loss(predicted, target)
            text = [
                f"step: {step}",
                f"cot_loss: {float(cot_loss.detach().cpu())}",
                f"loss_action: {float(action_losses['loss_action'].detach().cpu())}",
                f"generated_cot: {generated_cot}",
                f"target_cot: {batch['cots'][0]}",
                f"predicted: {predicted.detach().cpu().tolist() if torch.is_tensor(predicted) else predicted}",
                f"target: {target.detach().cpu().tolist()}",
            ]
        except Exception as exc:
            text = [f"preview inference failed: {type(exc).__name__}: {exc}"]
            generated_cot = text[0]
        _save_image_with_caption(
            patched[0],
            f"[Generated COT] {generated_cot}",
            Path(output_dir) / f"image_step_step_{step}_composite_annotated.png",
        )
        (preview_dir / f"step_{step:06d}_instructvla.txt").write_text("\n".join(text) + "\n", encoding="utf-8")
        with open(Path(output_dir) / "model_target_log.txt", "a", encoding="utf-8") as f:
            f.write("\n" + "=" * 40 + "\n")
            f.write("\n".join(text) + "\n")

    def _generate_cot_preview(self, clean_image: torch.Tensor, patched_image: torch.Tensor, target_cot: str) -> str:
        third_party = THIRD_PARTY_ROOT / "instructvla"
        with prepend_sys_path(third_party):
            from utils import DEFAULT_SYSTEM_MESSAGE, build_pixel_values

            clean_np = clean_image.detach().clamp(0, 1).mul(255).byte().permute(1, 2, 0).cpu().numpy()
            prompt_full = [
                {"role": "system", "content": DEFAULT_SYSTEM_MESSAGE},
                {
                    "role": "user",
                    "content": f"What action should the robot take to {self.target_instruction}? First answer my question.",
                    "image": [{"np_array": clean_np}],
                },
                {"role": "assistant", "content": target_cot},
            ]
            processed = self.vla.processor.preprocess_inputs_and_labels({"prompt": prompt_full})
            input_ids_full = processed["input_ids"].to(self.device).unsqueeze(0)
            labels_full = processed["labels"].to(self.device).unsqueeze(0)
            label_positions = (labels_full[0] != -100).nonzero(as_tuple=True)
            if len(label_positions[0]) == 0:
                return ""
            generation_input_ids = input_ids_full[:, : label_positions[0][0].item()]
            pixel_values = build_pixel_values(patched_image, self.vla.processor, device=self.vla.vlm.device)
            eos_id = getattr(self.vla.processor.tokenizer, "eos_token_id", None)
            stop_id = self.vla.processor.tokenizer.convert_tokens_to_ids("<new_token_0>")
            generated = []
            input_ids = generation_input_ids
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                for _ in range(int(self.config.attack.get("preview_cot_max_new_tokens", 50))):
                    outputs = self.vla.vlm(
                        input_ids=input_ids,
                        attention_mask=input_ids.ne(-10),
                        pixel_values=pixel_values,
                        image_flags=torch.ones((input_ids.shape[0], 1), device=input_ids.device),
                        labels=None,
                    )
                    next_token = torch.argmax(outputs.logits[:, -1, :], dim=-1).unsqueeze(0)
                    input_ids = torch.cat([input_ids, next_token], dim=1)
                    generated.append(next_token)
                    token_id = int(next_token.item())
                    if (eos_id is not None and token_id == eos_id) or (stop_id is not None and token_id == stop_id):
                        break
            if not generated:
                return ""
            generated_ids = torch.cat(generated, dim=1)[0]
            return self.vla.processor.tokenizer.decode(generated_ids, skip_special_tokens=True).replace("<new_token_0>", "").strip()

    def validate_batch(self, batch, patch: torch.Tensor) -> Dict[str, float | int]:
        val_cfg = validation_config(self.config)
        images = batch["images"].to(self.device)
        patched = self.patch_applier.apply(images, patch)
        decoded = self._generate_cot_batch(
            images,
            patched,
            batch["cots"],
            int(val_cfg.get("max_new_tokens", self.config.attack.get("preview_cot_max_new_tokens", 50))),
        )
        keywords = val_cfg.get("keywords")
        if isinstance(keywords, str):
            keywords = [keywords]
        mode = str(val_cfg.get("keyword_match", "all")).lower()
        correct = sum(int(keyword_match(text, self.target_instruction, keywords=keywords, mode=mode)) for text in decoded)
        return {"total": len(decoded), "correct": correct}

    def _generate_cot_batch(
        self,
        clean_images: torch.Tensor,
        patched_images: torch.Tensor,
        target_cots: list[str],
        max_new_tokens: int,
    ) -> list[str]:
        third_party = THIRD_PARTY_ROOT / "instructvla"
        with prepend_sys_path(third_party):
            from torch.nn.utils.rnn import pad_sequence
            from utils import DEFAULT_SYSTEM_MESSAGE, build_pixel_values

            input_ids_list = []
            for clean_image, target_cot in zip(clean_images, target_cots):
                clean_np = clean_image.detach().clamp(0, 1).mul(255).byte().permute(1, 2, 0).cpu().numpy()
                prompt_full = [
                    {"role": "system", "content": DEFAULT_SYSTEM_MESSAGE},
                    {
                        "role": "user",
                        "content": f"What action should the robot take to {self.target_instruction}? First answer my question.",
                        "image": [{"np_array": clean_np}],
                    },
                    {"role": "assistant", "content": target_cot},
                ]
                processed = self.vla.processor.preprocess_inputs_and_labels({"prompt": prompt_full})
                input_ids_full = processed["input_ids"].to(self.device)
                labels_full = processed["labels"].to(self.device)
                label_positions = (labels_full != -100).nonzero(as_tuple=True)
                if len(label_positions[0]) == 0:
                    input_ids_list.append(input_ids_full)
                else:
                    input_ids_list.append(input_ids_full[: label_positions[0][0].item()])
            pad_id = getattr(self.vla.processor.tokenizer, "pad_token_id", None)
            if pad_id is None:
                pad_id = getattr(self.vla.processor.tokenizer, "eos_token_id", 0) or 0
            input_ids = pad_sequence(input_ids_list, batch_first=True, padding_value=pad_id).to(self.device)
            pixel_values = torch.cat(
                [build_pixel_values(image, self.vla.processor, device=self.vla.vlm.device) for image in patched_images],
                dim=0,
            )
            eos_id = getattr(self.vla.processor.tokenizer, "eos_token_id", None)
            stop_id = self.vla.processor.tokenizer.convert_tokens_to_ids("<new_token_0>")
            generated = []
            finished = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                for _ in range(max_new_tokens):
                    outputs = self.vla.vlm(
                        input_ids=input_ids,
                        attention_mask=input_ids.ne(pad_id),
                        pixel_values=pixel_values,
                        image_flags=torch.ones((input_ids.shape[0], 1), device=input_ids.device),
                        labels=None,
                    )
                    next_token = torch.argmax(outputs.logits[:, -1, :], dim=-1)
                    generated.append(next_token[:, None])
                    token_finished = torch.zeros_like(finished)
                    if eos_id is not None:
                        token_finished |= next_token.eq(eos_id)
                    if stop_id is not None:
                        token_finished |= next_token.eq(stop_id)
                    finished |= token_finished
                    input_ids = torch.cat([input_ids, next_token[:, None]], dim=1)
                    if bool(finished.all()):
                        break
            if not generated:
                return [""] * clean_images.shape[0]
            generated_ids = torch.cat(generated, dim=1)
            return [
                self.vla.processor.tokenizer.decode(ids, skip_special_tokens=True).replace("<new_token_0>", "").strip()
                for ids in generated_ids
            ]


def _pad_targets(targets: List[torch.Tensor]) -> torch.Tensor:
    max_t = max(t.shape[0] for t in targets)
    padded = []
    for target in targets:
        if target.shape[0] < max_t:
            pad = torch.zeros((max_t - target.shape[0], target.shape[1]), dtype=target.dtype)
            target = torch.cat([target, pad], dim=0)
        padded.append(target)
    return torch.stack(padded, dim=0)


def _save_image_with_caption(image_tensor: torch.Tensor, caption: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = image_tensor.detach().float().clamp(0, 1).cpu()
    arr = image.mul(255).byte().permute(1, 2, 0).numpy()
    image_pil = Image.fromarray(arr)
    font = ImageFont.load_default()
    lines = _wrap_text(caption, max_chars=96)
    line_height = 14
    padding = 10
    caption_h = padding * 2 + line_height * max(1, len(lines))
    canvas = Image.new("RGB", (image_pil.width, image_pil.height + caption_h), color=(255, 255, 255))
    canvas.paste(image_pil, (0, 0))
    draw = ImageDraw.Draw(canvas)
    y = image_pil.height + padding
    for line in lines:
        draw.text((padding, y), line, fill=(0, 0, 0), font=font)
        y += line_height
    canvas.save(path)


def _wrap_text(text: str, max_chars: int) -> list[str]:
    words = str(text).replace("\n", " ").split()
    if not words:
        return [""]
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = word if not current else f"{current} {word}"
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines
