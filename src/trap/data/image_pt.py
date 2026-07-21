from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
import torchvision
from PIL import Image
from torch.utils.data import Dataset


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def discover_image_pt_pairs(roots: Iterable[str | Path]) -> List[Tuple[str, str]]:
    pairs: List[Tuple[str, str]] = []
    for root in roots:
        for cur_root, _, files in os.walk(root):
            for fname in files:
                if Path(fname).suffix.lower() not in IMAGE_EXTS:
                    continue
                image_path = Path(cur_root) / fname
                base = image_path.stem
                if base.endswith("_input"):
                    pt_name = base.replace("_input", "_output") + ".pt"
                else:
                    pt_name = base + ".pt"
                pt_path = image_path.with_name(pt_name)
                if pt_path.exists():
                    pairs.append((str(image_path), str(pt_path)))
    pairs.sort(key=lambda p: (Path(p[0]).parent.as_posix(), Path(p[0]).name))
    return pairs


class ImagePtDataset(Dataset):
    def __init__(
        self,
        roots: List[str],
        target_key: str = "samples",
        cot_key: str = "response",
        action_threshold: Optional[float] = None,
    ) -> None:
        self.pairs = discover_image_pt_pairs(roots)
        self.target_key = target_key
        self.cot_key = cot_key
        self.action_threshold = action_threshold
        if not self.pairs:
            raise RuntimeError(f"No image/.pt pairs found under {roots}")

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        image_path, pt_path = self.pairs[idx]
        image = Image.open(image_path).convert("RGB")
        image_tensor = torchvision.transforms.ToTensor()(image)
        data = torch.load(pt_path, map_location="cpu", weights_only=False)
        if self.action_threshold is not None:
            action = data.get("action")
            if action is not None:
                arr = action.detach().cpu().numpy() if torch.is_tensor(action) else np.asarray(action)
                if np.linalg.norm(arr[0][:3]) <= self.action_threshold:
                    return self.__getitem__((idx + 1) % len(self))
        target = data.get(self.target_key)
        if isinstance(target, np.ndarray):
            target = torch.from_numpy(target)
        if torch.is_tensor(target):
            target = target.float()
            if target.dim() == 3 and target.shape[0] == 1:
                target = target.squeeze(0)
        return {
            "image": image_tensor,
            "target": target,
            "cot": data.get(self.cot_key, data.get("generated_text", "")),
            "raw": data,
            "image_path": image_path,
            "pt_path": pt_path,
        }


def image_pt_collate(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "images": torch.stack([item["image"] for item in batch], dim=0),
        "targets": [item["target"] for item in batch],
        "cots": [item["cot"] for item in batch],
        "raw": [item["raw"] for item in batch],
        "image_paths": [item["image_path"] for item in batch],
        "pt_paths": [item["pt_path"] for item in batch],
    }

