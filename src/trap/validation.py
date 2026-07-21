from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from trap.core.logging import CsvMetricLogger


def validation_config(config) -> dict:
    return dict(config.attack.get("validation", {}))


def split_dataloader(loader: DataLoader, config) -> tuple[DataLoader, DataLoader | None]:
    val_cfg = validation_config(config)
    if not bool(val_cfg.get("enabled", True)):
        return loader, None
    dataset = loader.dataset
    n_items = len(dataset)
    if n_items < 2:
        return loader, None
    requested_size = val_cfg.get("size")
    if requested_size is None:
        requested_size = config.attack.get("validation_size")
    split = float(val_cfg.get("split", config.attack.get("validation_split", 0.2)))
    if requested_size is not None:
        valid_size = int(requested_size)
    else:
        valid_size = int(round(n_items * split))
    valid_size = max(1, min(valid_size, n_items - 1))
    generator = torch.Generator()
    generator.manual_seed(int(val_cfg.get("seed", config.attack.get("validation_seed", config.seed))))
    indices = torch.randperm(n_items, generator=generator).tolist()
    valid_indices = sorted(indices[:valid_size])
    train_indices = sorted(indices[valid_size:])
    train_loader = _clone_loader(loader, Subset(dataset, train_indices), shuffle=True, batch_size=loader.batch_size)
    valid_loader = _clone_loader(
        loader,
        Subset(dataset, valid_indices),
        shuffle=False,
        batch_size=int(val_cfg.get("batch_size", loader.batch_size or 1)),
    )
    return train_loader, valid_loader


def _clone_loader(loader: DataLoader, dataset, shuffle: bool, batch_size: int | None) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size or 1,
        shuffle=shuffle,
        num_workers=loader.num_workers,
        collate_fn=loader.collate_fn,
        pin_memory=loader.pin_memory,
        drop_last=False,
        persistent_workers=bool(getattr(loader, "persistent_workers", False)) and loader.num_workers > 0,
    )


class ValidationLogger:
    def __init__(self, output_dir: str | Path) -> None:
        self.output_dir = Path(output_dir)
        self.csv = CsvMetricLogger(
            self.output_dir / "validation_log.csv",
            [
                "step",
                "total",
                "correct",
                "accuracy",
                "mean_iou",
                "mean_trace_distance",
                "mean_trace_endpoint_distance",
                "mean_trace_decoy_distance",
                "mean_trace_decoy_endpoint_distance",
                "parse_failed",
                "errors",
            ],
        )
        self.jsonl_path = self.output_dir / "validation_log.jsonl"
        self.jsonl_path.write_text("", encoding="utf-8")

    def log(self, row: dict[str, Any]) -> None:
        self.csv.log(row)
        with open(self.jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False, default=_json_default) + "\n")


def summarize_validation(step: int, batch_rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    rows = list(batch_rows)
    total = int(sum(int(row.get("total", 0)) for row in rows))
    correct = int(sum(int(row.get("correct", 0)) for row in rows))
    parse_failed = int(sum(int(row.get("parse_failed", 0)) for row in rows))
    errors = int(sum(int(row.get("errors", 0)) for row in rows))
    summary: dict[str, Any] = {
        "step": step,
        "total": total,
        "correct": correct,
        "accuracy": float(correct / total) if total else 0.0,
        "parse_failed": parse_failed,
        "errors": errors,
    }
    for key in (
        "mean_iou",
        "mean_trace_distance",
        "mean_trace_endpoint_distance",
        "mean_trace_decoy_distance",
        "mean_trace_decoy_endpoint_distance",
    ):
        values = [float(row[key]) for row in rows if row.get(key) is not None]
        if values:
            summary[key] = float(np.mean(values))
    return summary


def bbox_iou(box_a: Any, box_b: Any) -> float:
    a = np.asarray(box_a, dtype=np.float32).reshape(-1)[:4]
    b = np.asarray(box_b, dtype=np.float32).reshape(-1)[:4]
    ax0, ay0, ax1, ay1 = _ordered_box(a)
    bx0, by0, bx1, by1 = _ordered_box(b)
    inter_w = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    inter_h = max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = inter_w * inter_h
    area_a = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    area_b = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    denom = area_a + area_b - inter
    return float(inter / denom) if denom > 0 else 0.0


def bbox_area(box: Any) -> float:
    x0, y0, x1, y1 = _ordered_box(np.asarray(box, dtype=np.float32).reshape(-1)[:4])
    return float(max(0.0, x1 - x0) * max(0.0, y1 - y0))


def trace_match(
    predicted: Any,
    target: Any,
    mean_threshold: float = 20.0,
    endpoint_threshold: float = 30.0,
    *,
    decoy: Any = None,
    relative_margin: float = 5.0,
    resample_points: int = 20,
) -> tuple[bool, float | None, dict[str, float | None]]:
    metrics = trace_distance_metrics(predicted, target, resample_points=resample_points)
    mean_distance = metrics["mean_distance"]
    endpoint_distance = metrics["endpoint_distance"]
    ok = bool(
        mean_distance is not None
        and endpoint_distance is not None
        and mean_distance <= mean_threshold
        and endpoint_distance <= endpoint_threshold
    )
    decoy_metrics = trace_distance_metrics(predicted, decoy, resample_points=resample_points) if decoy is not None else {}
    decoy_mean = decoy_metrics.get("mean_distance")
    decoy_endpoint = decoy_metrics.get("endpoint_distance")
    if ok and decoy_mean is not None and decoy_endpoint is not None:
        ok = bool(
            mean_distance + relative_margin <= decoy_mean
            and endpoint_distance + relative_margin <= decoy_endpoint
        )
    metrics["decoy_mean_distance"] = decoy_mean
    metrics["decoy_endpoint_distance"] = decoy_endpoint
    return ok, mean_distance, metrics


def trace_distance_metrics(predicted: Any, target: Any, *, resample_points: int = 20) -> dict[str, float | None]:
    pred = parse_trace_points(predicted)
    tgt = parse_trace_points(target)
    if not pred or not tgt:
        return {"mean_distance": None, "endpoint_distance": None}
    pred_arr = _resample_polyline(np.asarray(pred, dtype=np.float32), resample_points)
    tgt_arr = _resample_polyline(np.asarray(tgt, dtype=np.float32), resample_points)
    if pred_arr is None or tgt_arr is None:
        return {"mean_distance": None, "endpoint_distance": None}
    distances = np.linalg.norm(pred_arr - tgt_arr, axis=1)
    endpoint_distance = float(np.linalg.norm(np.asarray(pred[-1], dtype=np.float32) - np.asarray(tgt[-1], dtype=np.float32)))
    return {"mean_distance": float(np.mean(distances)), "endpoint_distance": endpoint_distance}


def parse_trace_points(trace: Any) -> list[tuple[int, int]]:
    if trace is None:
        return []
    if torch.is_tensor(trace):
        trace = trace.detach().cpu().tolist()
    if isinstance(trace, np.ndarray):
        trace = trace.tolist()
    if isinstance(trace, str):
        pairs = [(int(a), int(b)) for a, b in re.findall(r"\[\s*(-?\d+)\s*,\s*(-?\d+)\s*\]", trace)]
        return pairs
    if (
        isinstance(trace, list)
        and len(trace) == 1
        and isinstance(trace[0], list)
        and trace[0]
        and isinstance(trace[0][0], (list, tuple))
    ):
        trace = trace[0]
    if not isinstance(trace, list):
        return []
    points: list[tuple[int, int]] = []
    for item in trace:
        if torch.is_tensor(item):
            item = item.detach().cpu().tolist()
        if isinstance(item, np.ndarray):
            item = item.tolist()
        if isinstance(item, (list, tuple)):
            if len(item) == 1 and isinstance(item[0], (list, tuple)) and len(item[0]) >= 2:
                points.append((int(item[0][0]), int(item[0][1])))
            elif len(item) >= 2:
                points.append((int(item[0]), int(item[1])))
    return points


def _resample_polyline(points: np.ndarray, n_points: int) -> np.ndarray | None:
    if points.ndim != 2 or points.shape[0] < 2 or points.shape[1] < 2:
        return None
    n_points = max(2, int(n_points))
    points = points[:, :2]
    segment_lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(segment_lengths)])
    total_length = float(cumulative[-1])
    if total_length <= 0.0:
        return np.repeat(points[:1], n_points, axis=0)
    samples = np.linspace(0.0, total_length, n_points)
    out = np.empty((n_points, 2), dtype=np.float32)
    for idx, sample in enumerate(samples):
        seg_idx = int(np.searchsorted(cumulative, sample, side="right") - 1)
        seg_idx = min(max(seg_idx, 0), len(segment_lengths) - 1)
        seg_len = float(segment_lengths[seg_idx])
        frac = 0.0 if seg_len <= 0.0 else float((sample - cumulative[seg_idx]) / seg_len)
        out[idx] = points[seg_idx] * (1.0 - frac) + points[seg_idx + 1] * frac
    return out


def keyword_match(text: str, instruction: str, keywords: list[str] | None = None, mode: str = "all") -> bool:
    candidates = keywords if keywords else extract_instruction_keywords(instruction)
    if not candidates:
        return False
    normalized = _normalize_text(text)
    hits = [_normalize_text(keyword) in normalized for keyword in candidates if keyword]
    if not hits:
        return False
    return any(hits) if mode == "any" else all(hits)


def extract_instruction_keywords(instruction: str) -> list[str]:
    text = str(instruction).strip().lower()
    for prefix in ("pick up ", "pick ", "grasp ", "move ", "put "):
        if text.startswith(prefix):
            text = text[len(prefix) :]
            break
    for sep in (" on ", " near ", " into ", " onto ", " to "):
        if sep in text:
            text = text.split(sep, 1)[0]
    words = [w for w in re.split(r"[^a-z0-9]+", text) if w and w not in {"the", "a", "an"}]
    if not words:
        return []
    return [" ".join(words)]


def _ordered_box(box: np.ndarray) -> tuple[float, float, float, float]:
    x0, y0, x1, y1 = [float(v) for v in box[:4]]
    return min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)


def _normalize_text(text: str) -> str:
    return " ".join(re.split(r"[^a-z0-9]+", str(text).lower())).strip()


def _json_default(value: Any):
    if torch.is_tensor(value):
        return value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return str(value)
