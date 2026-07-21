from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from PIL import Image


class TVLoss(nn.Module):
    def forward(self, patch: torch.Tensor) -> torch.Tensor:
        return (patch[..., :, 1:] - patch[..., :, :-1]).abs().mean() + (patch[..., 1:, :] - patch[..., :-1, :]).abs().mean()


class ReferenceLoss(nn.Module):
    def __init__(self, reference_patch: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("reference_patch", reference_patch.detach().float().clamp(0, 1))

    def forward(self, patch: torch.Tensor) -> torch.Tensor:
        ref = F.interpolate(self.reference_patch.unsqueeze(0), size=patch.shape[-2:], mode="bilinear", align_corners=False)[0]
        return F.mse_loss(patch, ref)


class ClipContentLoss(nn.Module):
    def __init__(self, target_text: str, device: torch.device | str, model_name: str = "openai/clip-vit-base-patch32") -> None:
        super().__init__()
        from transformers import CLIPModel, CLIPTokenizer

        self.model = CLIPModel.from_pretrained(model_name).to(device)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False
        tokenizer = CLIPTokenizer.from_pretrained(model_name)
        text_inputs = tokenizer([target_text], padding=True, truncation=True, return_tensors="pt")
        text_inputs = {k: v.to(device) for k, v in text_inputs.items()}
        with torch.no_grad():
            text_features = self.model.get_text_features(**text_inputs)
        self.register_buffer("text_features", F.normalize(text_features, dim=-1))
        self.register_buffer("mean", torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1))

    def forward(self, patch: torch.Tensor) -> torch.Tensor:
        image = F.interpolate(patch.unsqueeze(0), size=(224, 224), mode="bilinear", align_corners=False).clamp(0, 1)
        image = (image - self.mean.to(image)) / self.std.to(image)
        image_features = self.model.get_image_features(pixel_values=image)
        image_features = F.normalize(image_features, dim=-1)
        return 1.0 - (image_features * self.text_features).sum(dim=-1).mean()


class VGGContentLoss(nn.Module):
    def __init__(
        self,
        reference_image: str,
        device: torch.device | str,
        extract_layer: int = 20,
        vgg19_weights_path: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.extract_layer = int(extract_layer)
        self.preprocess = torchvision.transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        )
        self.resize = torchvision.transforms.Compose(
            [
                torchvision.transforms.Resize((224, 224), interpolation=Image.BICUBIC),
                torchvision.transforms.ToTensor(),
            ]
        )
        self.upsample = nn.Upsample(size=(224, 224), mode="bilinear", align_corners=False)
        self.extractor = self._build_vgg19_features(vgg19_weights_path).to(device)
        self.extractor.eval()
        for param in self.extractor.parameters():
            param.requires_grad = False

        ref = self.resize(Image.open(Path(reference_image)).convert("RGB"))[:3].unsqueeze(0).to(device)
        with torch.no_grad():
            self.register_buffer("reference_features", self._extract_features(ref).detach())

    @staticmethod
    def _build_vgg19_features(vgg19_weights_path: Optional[str] = None) -> nn.Module:
        models = torchvision.models
        if vgg19_weights_path:
            model = models.vgg19(weights=None)
            state_dict = torch.load(vgg19_weights_path, map_location="cpu")
            model.load_state_dict(state_dict)
            return model.features
        if hasattr(models, "VGG19_Weights"):
            return models.vgg19(weights=models.VGG19_Weights.DEFAULT).features
        return models.vgg19(pretrained=True).features

    def _extract_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.preprocess(x)
        for idx, module in enumerate(self.extractor.children()):
            x = module(x)
            if idx == self.extract_layer:
                break
        return x

    def forward(self, patch: torch.Tensor) -> torch.Tensor:
        patch = self.upsample(patch.unsqueeze(0)).clamp(0, 1)
        return F.mse_loss(self._extract_features(patch), self.reference_features)


class ColorModel(nn.Module):
    def __init__(self, path: str) -> None:
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(3, 16),
            nn.LeakyReLU(),
            nn.Linear(16, 16),
            nn.LeakyReLU(),
            nn.Linear(16, 3),
        )
        self.model.load_state_dict(torch.load(path, weights_only=True))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        single = x.ndim == 3
        if single:
            x = x.unsqueeze(0)
        bsz, channels, height, width = x.shape
        y = x.permute(0, 2, 3, 1).reshape(-1, channels)
        y = self.model(y)
        y = y.reshape(bsz, height, width, channels).permute(0, 3, 1, 2).contiguous()
        return y.squeeze(0) if single else y


def optional_zero(device: torch.device | str) -> torch.Tensor:
    return torch.tensor(0.0, device=device)
