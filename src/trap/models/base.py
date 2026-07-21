from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torchvision
from PIL import Image
from torch.utils.data import DataLoader

from trap.losses import ClipContentLoss, ReferenceLoss, TVLoss, VGGContentLoss
from trap.validation import split_dataloader


class BaseVLAAdapter(ABC):
    def __init__(self, config, device: torch.device | str) -> None:
        self.config = config
        self.device = torch.device(device)
        self.tv_loss = None
        self.content_loss = None
        self.reference_loss = None

    @abstractmethod
    def load(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def build_dataloader(self) -> DataLoader:
        raise NotImplementedError

    def build_dataloaders(self) -> tuple[DataLoader, DataLoader | None]:
        return split_dataloader(self.build_dataloader(), self.config)

    @abstractmethod
    def training_step(
        self,
        batch: Any,
        patch: torch.Tensor,
        regularizer_weights: Optional[Dict[str, float]] = None,
        include_regularizers: bool = True,
    ) -> Dict[str, torch.Tensor]:
        raise NotImplementedError

    def post_step(self, patch: torch.Tensor, step: int, output_dir: str) -> None:
        return None

    def preview_step(self, batch: Any, patch: torch.Tensor, step: int, output_dir: str) -> None:
        return None

    def validate_batch(self, batch: Any, patch: torch.Tensor) -> Dict[str, float | int]:
        return {"total": 0, "correct": 0}

    def regularization_patch(self, patch: torch.Tensor) -> torch.Tensor:
        return patch

    def setup_regularizers(self) -> None:
        attack = self.config.attack
        self.tv_loss = TVLoss()
        self.content_loss = None
        reference_patch = self._load_reference_patch(attack.get("reference_image"))
        content_loss_type = str(attack.get("content_loss_type", "clip")).lower()
        content_text = attack.get("content_text")
        if content_loss_type == "vgg" and attack.get("reference_image"):
            self.content_loss = VGGContentLoss(
                attack["reference_image"],
                self.device,
                extract_layer=int(attack.get("vgg_content_layer", 20)),
                vgg19_weights_path=attack.get("vgg19_weights_path"),
            )
        elif content_text:
            self.content_loss = ClipContentLoss(content_text, self.device)
        self.reference_loss = None
        if reference_patch is not None:
            self.reference_loss = ReferenceLoss(reference_patch)

    def _load_reference_patch(self, reference_image: Optional[str]) -> Optional[torch.Tensor]:
        if not reference_image:
            return None
        ref_path = Path(reference_image)
        if not ref_path.exists():
            return None
        ref = Image.open(ref_path).convert("RGB")
        patch_cfg = self.config.attack.get("patch", {})
        patch_size = patch_cfg.get("size")
        if patch_size and len(patch_size) >= 3:
            ref = ref.resize((int(patch_size[2]), int(patch_size[1])), Image.BILINEAR)
        return torchvision.transforms.ToTensor()(ref).to(self.device)

    def regularization_loss(
        self,
        patch: torch.Tensor,
        weights: Optional[Dict[str, float]] = None,
    ) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        attack = self.config.attack
        total = patch.sum() * 0.0
        metrics: Dict[str, torch.Tensor] = {}
        weights = weights or {}
        if self.tv_loss is not None:
            tv = self.tv_loss(patch)
            total = total + float(weights.get("tv_weight", attack.get("tv_weight", 0.0))) * tv
            metrics["tv_loss"] = tv
        if self.content_loss is not None:
            content = self.content_loss(patch)
            total = total + float(weights.get("content_weight", attack.get("content_weight", 0.0))) * content
            metrics["content_loss"] = content
        if self.reference_loss is not None:
            reference = self.reference_loss(patch)
            total = total + float(weights.get("reference_weight", attack.get("reference_weight", 0.0))) * reference
            metrics["reference_loss"] = reference
        return total, metrics

    def include_cot_loss(self) -> bool:
        return bool(self.config.attack.get("include_cot_loss", True))

    def include_action_loss(self, default: bool = True) -> bool:
        return bool(self.config.attack.get("include_action_loss", default))

    def use_table_mask(self) -> bool:
        attack = self.config.attack
        real_cfg = attack.get("real", {})
        return bool(attack.get("use_table_mask", real_cfg.get("use_table_mask", False)))

    @staticmethod
    def freeze_module(module: torch.nn.Module) -> None:
        module.eval()
        for param in module.parameters():
            param.requires_grad_(False)
