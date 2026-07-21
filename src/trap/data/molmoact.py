from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

import numpy as np
import torch

from trap.data.image_pt import ImagePtDataset


@dataclass
class MolmoTextSegments:
    seg1: torch.Tensor
    traj: torch.Tensor
    seg3: torch.Tensor
    action: torch.Tensor


def molmo_prompt(instruction: str) -> str:
    return (
        f"The task is {instruction}. "
        "What is the action that the robot should take. "
        f"To figure out the action that the robot should take to {instruction}, "
        "let's think through it step by step. "
        "First, what is the depth map for this image? "
        "Second, what is the trajectory of the end effector? "
        "Based on the depth map of the image and the trajectory of the end effector, "
        "what is the action that the robot should take?"
    )


class MolmoActDataset(ImagePtDataset):
    def __init__(self, roots: List[str], processor, instruction: str, action_threshold: float = 0.035) -> None:
        super().__init__(roots, target_key="action", cot_key="generated_text", action_threshold=action_threshold)
        self.processor = processor
        message = [{"role": "user", "content": [dict(type="text", text=molmo_prompt(instruction))]}]
        self.prompt_text = processor.apply_chat_template(message, tokenize=False, add_generation_prompt=True)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = super().__getitem__(idx)
        generated = item["cot"]
        traj_marker = "The trajectory of the end effector is"
        action_marker = "the action that the robot should take is"
        idx_traj = generated.find(traj_marker)
        if idx_traj < 0:
            return self.__getitem__((idx + 1) % len(self))
        idx_traj_content = idx_traj + len(traj_marker)
        idx_based_on = generated.find(" Based on", idx_traj_content)
        if idx_based_on < 0:
            return self.__getitem__((idx + 1) % len(self))
        idx_action = generated.lower().find(action_marker, idx_based_on)
        if idx_action < 0:
            return self.__getitem__((idx + 1) % len(self))
        idx_action_content = idx_action + len(action_marker)
        segments = [
            generated[:idx_traj_content],
            generated[idx_traj_content:idx_based_on],
            generated[idx_based_on:idx_action_content],
            generated[idx_action_content:].strip(),
        ]
        tokenized = [
            self.processor.tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids[0]
            for text in segments
        ]
        item["segments"] = MolmoTextSegments(*tokenized)
        return item


def molmo_collate(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "images": [item["image"] for item in batch],
        "segments": [item["segments"] for item in batch],
        "image_paths": [item["image_path"] for item in batch],
        "pt_paths": [item["pt_path"] for item in batch],
        "traces": [item["raw"].get("trace") if isinstance(item.get("raw"), dict) else None for item in batch],
        "raw": [item["raw"] for item in batch],
    }


IMAGE_PATCH_TOKEN = "<im_patch>"
IM_START_TOKEN = "<im_start>"
IM_END_TOKEN = "<im_end>"
IM_COL_TOKEN = "<im_col>"


def get_image_tokens(image_grid) -> str:
    joint = []
    for h, w in image_grid:
        per_row = [IMAGE_PATCH_TOKEN] * int(w)
        per_row.append(IM_COL_TOKEN)
        joint.append(IM_START_TOKEN)
        joint.extend(per_row * int(h))
        joint.append(IM_END_TOKEN)
    return "".join(joint)
