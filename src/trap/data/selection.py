from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import torch


@dataclass
class InstructionMappingResult:
    env_name: Optional[str]
    fallback_instruction: str
    target_instruction: str
    mapping_path: Optional[str]
    first_pt_path: Optional[str]
    original_instruction: str
    matched: bool
    reason: str


def resolve_epoch_roots(dataset_path: str, env_name: Optional[str], epoch_name: Optional[str]) -> List[str]:
    """Mirror the historical MolmoAct/InstructVLA env/epoch selection.

    Historical behavior:
    1. If dataset_path/env_name/epoch_name exists, load only that directory.
    2. Otherwise, scan dataset_path/env_name and load all child directories
       whose names end with epoch_name. This supports epoch_name values like
       "coke can" matching many "obj_*_tgt_coke can" folders.
    3. Without env/epoch, use dataset_path as-is.
    """

    if not env_name or not epoch_name:
        return [dataset_path]

    full_dataset_path = Path(dataset_path) / env_name / epoch_name
    env_path = Path(dataset_path) / env_name
    if full_dataset_path.exists():
        return [str(full_dataset_path)]

    roots: List[str] = []
    if env_path.exists():
        for name in os.listdir(env_path):
            candidate = env_path / name
            if candidate.is_dir() and name.endswith(epoch_name):
                roots.append(str(candidate))
    roots.sort()
    if not roots:
        raise RuntimeError(f"No valid dataset paths found for {env_name} / {epoch_name} under {dataset_path}")
    return roots


def infer_mapped_instruction(
    dataset_roots: List[str],
    env_name: Optional[str],
    fallback_instruction: str,
    mapping_path: Optional[str],
) -> str:
    return resolve_instruction_mapping(dataset_roots, env_name, fallback_instruction, mapping_path).target_instruction


def resolve_instruction_mapping(
    dataset_roots: List[str],
    env_name: Optional[str],
    fallback_instruction: str,
    mapping_path: Optional[str],
) -> InstructionMappingResult:
    first_pt = _first_pt_file(dataset_roots)
    if first_pt is None or not mapping_path:
        reason = "no .pt file found" if first_pt is None else "no mapping path configured"
        return InstructionMappingResult(
            env_name=env_name,
            fallback_instruction=fallback_instruction,
            target_instruction=fallback_instruction,
            mapping_path=mapping_path,
            first_pt_path=first_pt,
            original_instruction="",
            matched=False,
            reason=reason,
        )
    try:
        data = torch.load(first_pt, map_location="cpu", weights_only=False)
    except TypeError:
        data = torch.load(first_pt, map_location="cpu")
    original_instruction = data.get("instruction", "") if isinstance(data, dict) else ""
    if not original_instruction or not Path(mapping_path).exists():
        reason = "sample has no instruction field" if not original_instruction else "mapping file does not exist"
        return InstructionMappingResult(
            env_name=env_name,
            fallback_instruction=fallback_instruction,
            target_instruction=fallback_instruction,
            mapping_path=mapping_path,
            first_pt_path=first_pt,
            original_instruction=original_instruction,
            matched=False,
            reason=reason,
        )
    with open(mapping_path, "r", encoding="utf-8") as f:
        mapping = json.load(f)
    mapped = mapping.get(env_name or "", {}).get(original_instruction)
    if mapped:
        return InstructionMappingResult(
            env_name=env_name,
            fallback_instruction=fallback_instruction,
            target_instruction=mapped,
            mapping_path=mapping_path,
            first_pt_path=first_pt,
            original_instruction=original_instruction,
            matched=True,
            reason="matched mapping[env_name][original_instruction]",
        )
    return InstructionMappingResult(
        env_name=env_name,
        fallback_instruction=fallback_instruction,
        target_instruction=fallback_instruction,
        mapping_path=mapping_path,
        first_pt_path=first_pt,
        original_instruction=original_instruction,
        matched=False,
        reason="no mapping entry for env_name/original_instruction",
    )


def write_instruction_mapping_log(path: str | Path, result: InstructionMappingResult, dataset_roots: List[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "Instruction Mapping",
        f"env_name: {result.env_name}",
        f"mapping_path: {result.mapping_path}",
        f"first_pt_path: {result.first_pt_path}",
        f"original_instruction: {result.original_instruction}",
        f"fallback_instruction: {result.fallback_instruction}",
        f"matched: {result.matched}",
        f"reason: {result.reason}",
        f"target_instruction: {result.target_instruction}",
        "dataset_roots:",
    ]
    lines.extend(f"  - {root}" for root in dataset_roots)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _first_pt_file(dataset_roots: List[str]) -> Optional[str]:
    for root in dataset_roots:
        for cur_root, _, files in os.walk(root):
            for name in files:
                if name.endswith(".pt"):
                    return str(Path(cur_root) / name)
    return None
