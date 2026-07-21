from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Dict, Iterable

import numpy as np
import torch
import torchvision


class CsvMetricLogger:
    def __init__(self, path: str | Path, fieldnames: Iterable[str]) -> None:
        self.path = Path(path)
        self.fieldnames = list(fieldnames)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames)
            writer.writeheader()

    def log(self, row: Dict[str, float | int | str]) -> None:
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames)
            writer.writerow({k: row.get(k, "") for k in self.fieldnames})


def save_patch_image(patch: torch.Tensor, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    patch_cpu = patch.detach().float().clamp(0, 1).cpu()
    torchvision.utils.save_image(patch_cpu, str(path))


def save_loss_curve(history: Dict[str, list[float]], path: str | Path) -> None:
    if not history:
        return
    path = Path(path)
    _set_matplotlib_cache(path)
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 5))
    for name, values in history.items():
        if values:
            plt.plot(np.arange(1, len(values) + 1), values, label=name)
    plt.xlabel("step")
    plt.ylabel("loss")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def save_valid_accuracy_curve(points: list[tuple[int, float]], path: str | Path) -> None:
    if not points:
        return
    path = Path(path)
    _set_matplotlib_cache(path)
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    steps = np.asarray([step for step, _ in points], dtype=np.int64)
    values = np.asarray([value for _, value in points], dtype=np.float32)
    plt.figure(figsize=(8, 4.5))
    plt.plot(steps, values, marker="o", linewidth=1.8, label="valid_accuracy")
    plt.xlabel("step")
    plt.ylabel("valid accuracy")
    plt.ylim(0.0, 1.0)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def _set_matplotlib_cache(path: Path) -> None:
    if "MPLCONFIGDIR" in os.environ:
        return
    cache_dir = path.parent / ".matplotlib"
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(cache_dir)
