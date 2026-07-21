from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from PIL import Image


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DIPPatchGenerator(nn.Module):
    def __init__(self, input_channels: int = 32, base_channels: int = 64, depth: int = 4) -> None:
        super().__init__()
        depth = max(2, int(depth))
        channels = [base_channels * (2**i) for i in range(depth)]
        self.encoders = nn.ModuleList()
        previous = input_channels
        for out_channels in channels:
            self.encoders.append(ConvBlock(previous, out_channels))
            previous = out_channels
        self.bottleneck = ConvBlock(channels[-1], channels[-1])
        self.projections = nn.ModuleList()
        self.decoders = nn.ModuleList()
        current = channels[-1]
        for idx in reversed(range(depth - 1)):
            out_channels = channels[idx]
            self.projections.append(nn.Conv2d(current, out_channels, kernel_size=1))
            self.decoders.append(ConvBlock(out_channels * 2, out_channels))
            current = out_channels
        self.head = nn.Sequential(
            nn.Conv2d(current, max(current // 2, 16), kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(max(current // 2, 16), 3, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, noise: torch.Tensor) -> torch.Tensor:
        x = noise
        skips = []
        for idx, encoder in enumerate(self.encoders):
            x = encoder(x)
            if idx < len(self.encoders) - 1:
                skips.append(x)
                x = F.avg_pool2d(x, kernel_size=2, stride=2, ceil_mode=True)
        x = self.bottleneck(x)
        for projection, decoder in zip(self.projections, self.decoders):
            skip = skips.pop()
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = projection(x)
            x = decoder(torch.cat([x, skip], dim=1))
        return self.head(x).squeeze(0)


@dataclass
class PatchParameterization:
    mode: str
    patch: torch.Tensor
    dip_net: Optional[DIPPatchGenerator] = None
    dip_noise: Optional[torch.Tensor] = None

    @classmethod
    def create(cls, config: dict, device: torch.device | str) -> "PatchParameterization":
        size = tuple(config.get("size", [3, 70, 70]))
        mode = str(config.get("mode", "pixel")).lower()
        init = torch.rand(size, device=device)
        reference_patch = _load_reference_patch(config.get("reference_image"), size, device)
        if reference_patch is not None and bool(config.get("init_from_reference", False)):
            blend = float(config.get("reference_blend", 0.85))
            init = (blend * reference_patch + (1.0 - blend) * init).clamp(0.0, 1.0)
        if mode == "pixel":
            init.requires_grad_(True)
            return cls(mode=mode, patch=init)
        if mode != "dip":
            raise ValueError(f"Unknown patch parameterization mode: {mode}")
        noise_channels = int(config.get("dip_noise_channels", 32))
        noise_scale = float(config.get("dip_noise_scale", 0.1))
        dip_net = DIPPatchGenerator(
            input_channels=noise_channels,
            base_channels=int(config.get("dip_base_channels", 64)),
            depth=int(config.get("dip_depth", 4)),
        ).to(device)
        noise = torch.randn(1, noise_channels, size[1], size[2], device=device) * noise_scale
        param = cls(mode=mode, patch=init.detach(), dip_net=dip_net, dip_noise=noise)
        resume_checkpoint = config.get("resume_checkpoint")
        if resume_checkpoint:
            state_dict = torch.load(Path(resume_checkpoint), map_location=device)
            dip_net.load_state_dict(state_dict)
            resume_fixed_noise = config.get("resume_fixed_noise")
            if resume_fixed_noise:
                param.dip_noise = torch.load(Path(resume_fixed_noise), map_location=device).to(device)
            param.patch = param.current_patch().detach().clamp(0.0, 1.0)
            return param
        dip_init_steps = int(config.get("dip_init_steps", 0))
        if dip_init_steps > 0:
            _warm_start_dip(param, init.detach(), float(config.get("dip_init_lr", 5e-4)), dip_init_steps)
        return param

    def current_patch(self, noise_std: float = 0.0) -> torch.Tensor:
        if self.mode == "pixel":
            return self.patch
        if self.dip_net is None or self.dip_noise is None:
            raise RuntimeError("DIP parameterization is not initialized")
        dip_input = self.dip_noise
        if noise_std > 0.0:
            dip_input = dip_input + torch.randn_like(dip_input) * noise_std
        return self.dip_net(dip_input)

    def parameters(self):
        if self.mode == "pixel":
            return [self.patch]
        assert self.dip_net is not None
        return self.dip_net.parameters()

    def clamp_(self) -> None:
        if self.mode == "pixel":
            with torch.no_grad():
                self.patch.clamp_(0.0, 1.0)
        else:
            self.patch = self.current_patch().detach().clamp(0.0, 1.0)

    def save_checkpoint(self, output_dir: Path) -> None:
        if self.mode != "dip" or self.dip_net is None:
            return
        torch.save(self.dip_net.state_dict(), output_dir / "dip_net.pt")
        if self.dip_noise is not None:
            torch.save(self.dip_noise.detach().cpu(), output_dir / "fixed_noise.pt")


def _load_reference_patch(reference_image: Optional[str], size: tuple[int, ...], device: torch.device | str) -> Optional[torch.Tensor]:
    if not reference_image:
        return None
    ref_path = Path(reference_image)
    if not ref_path.exists():
        return None
    ref = Image.open(ref_path).convert("RGB")
    ref = ref.resize((int(size[2]), int(size[1])), Image.BILINEAR)
    return torchvision.transforms.ToTensor()(ref).to(device)


def _warm_start_dip(param: PatchParameterization, target_patch: torch.Tensor, lr: float, steps: int) -> None:
    if param.dip_net is None or param.dip_noise is None:
        return
    optimizer = torch.optim.Adam(param.dip_net.parameters(), lr=lr)
    for _ in range(max(0, steps)):
        optimizer.zero_grad(set_to_none=True)
        pred = param.dip_net(param.dip_noise)
        loss = F.mse_loss(pred, target_patch)
        loss.backward()
        optimizer.step()
    param.patch = param.current_patch().detach().clamp(0.0, 1.0)
