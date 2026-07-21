from __future__ import annotations

import glob
import os
import pickle
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torchvision
from torch.utils.data import Dataset


class GraspVLAStepDataset(Dataset):
    def __init__(
        self,
        root_dir: str,
        env_name: Optional[str] = None,
        object_name: Optional[str] = None,
        epoch_name: Optional[str] = None,
        layout: str = "auto",
        target_instruction: Optional[str] = None,
        vla_preprocessor=None,
        vla_data_cfg=None,
        grasp_utils_module=None,
        vla_collator=None,
    ) -> None:
        self.root_dir = root_dir
        self.target_instruction = target_instruction
        self.layout = layout
        self.vla_preprocessor = vla_preprocessor
        self.vla_data_cfg = vla_data_cfg
        self.grasp_utils = grasp_utils_module
        self.vla_collator = vla_collator
        self._cache: Dict[str, List[dict]] = {}
        self.step_dirs = self._discover(root_dir, env_name, object_name, epoch_name, layout)
        if not self.step_dirs:
            raise RuntimeError(f"No GraspVLA step folders found under {root_dir}")

    @staticmethod
    def _discover(
        root_dir: str,
        env_name: Optional[str],
        object_name: Optional[str],
        epoch_name: Optional[str],
        layout: str,
    ) -> List[str]:
        root = Path(root_dir)
        layout = (layout or "auto").lower()
        if env_name and object_name:
            obj = root / env_name / object_name
            patterns = [obj / epoch_name / "step_*"] if epoch_name else [obj / "*" / "step_*"]
        elif layout == "all":
            patterns = [
                root / "data_*" / "trial_*" / "vla_data" / "seed_*" / "step_*",
                root / "*" / "trial_*" / "vla_data" / "seed_*" / "step_*",
                root / "trial_*" / "vla_data" / "seed_*" / "step_*",
                root / "**" / "step_*",
            ]
        elif layout.startswith("layout"):
            layout_root = root / layout
            patterns = [
                layout_root / "data_*" / "trial_*" / "vla_data" / "seed_*" / "step_*",
                layout_root / "*" / "trial_*" / "vla_data" / "seed_*" / "step_*",
                layout_root / "trial_*" / "vla_data" / "seed_*" / "step_*",
                layout_root / "**" / "step_*",
            ]
        elif layout in {"real_object_layout", "object_layout"}:
            patterns = [
                root / "layout*" / "trial_*" / "vla_data" / "seed_*" / "step_*",
                root / "*" / "layout*" / "trial_*" / "vla_data" / "seed_*" / "step_*",
            ]
        elif layout in {"real_trial_seed", "real_data"}:
            patterns = [root / "trial_*" / "vla_data" / "seed_*" / "step_*"]
        elif layout in {"libero", "sim"}:
            patterns = [root / "*" / "*" / "*" / "step_*"]
        else:
            patterns = [root / "**" / "step_*"]
        dirs: List[str] = []
        for pattern in patterns:
            dirs.extend(str(p) for p in glob.glob(str(pattern), recursive=True) if os.path.isdir(p))
        valid = []
        for step_dir in sorted(set(dirs)):
            step_path = Path(step_dir)
            if (step_path / "input.pkl").exists() and (step_path / "output.pkl").exists():
                valid.append(str(step_path))
        return valid

    def __len__(self) -> int:
        return len(self.step_dirs)

    def __getitem__(self, idx: int) -> List[dict]:
        step_dir = self.step_dirs[idx]
        if step_dir not in self._cache:
            self._cache[step_dir] = self._preprocess_step_dir(step_dir)
        return self._cache[step_dir]

    def _preprocess_step_dir(self, step_dir: str) -> List[dict]:
        input_path = Path(step_dir) / "input.pkl"
        output_path = Path(step_dir) / "output.pkl"
        if not input_path.exists() or not output_path.exists():
            return []
        obs = pickle.load(open(input_path, "rb"))
        obs = self._normalize_obs_images(obs)
        if self.target_instruction:
            obs["text"] = self.target_instruction
        target_output = pickle.load(open(output_path, "rb"))
        target_bbox = self._target_bbox_tokens(target_output)
        target_bbox_224 = self._target_bbox_224(target_output)
        target_goal = target_output.get("raw_goal")
        if target_goal is None:
            target_goal = []
        target_action = target_output.get("raw_action", target_output.get("response_actions"))
        if target_bbox is None or self.grasp_utils is None:
            return []
        data_list = self.grasp_utils.preprocess_sample(obs)
        metadata = self._metadata_from_step_dir(Path(step_dir))
        homographies = self._load_optional_homographies(Path(step_dir))
        table_mask_paths = {
            "front_view": self._resolve_table_mask_path(Path(step_dir), "front_view"),
            "side_view": self._resolve_table_mask_path(Path(step_dir), "side_view"),
        }
        samples: List[dict] = []
        for item in data_list:
            item["target_bbox"] = target_bbox
            item["target_bbox_224"] = target_bbox_224
            item["target_goal"] = target_goal
            item["target_action"] = target_action
            item.update(metadata)
            raw = self.grasp_utils.preprocess_raw_vla_data(item)
            if self.vla_preprocessor is not None and self.vla_collator is not None:
                transformed = self.vla_preprocessor.transform(raw, inference=True)
                collated = self.vla_collator(self.vla_data_cfg, [transformed])
                token_kwargs = transformed.inference_kwargs[0]
            else:
                collated = {}
                token_kwargs = {}
            clean_tensors = []
            camera_names = []
            for camera_name, image_array in raw.images.items():
                clean_tensors.append(torchvision.transforms.ToTensor()(image_array[0]))
                camera_names.append(camera_name)
            clean_images = torch.stack(clean_tensors, dim=0) if clean_tensors else torch.empty(0, 3, 256, 256)
            samples.append(
                {
                    "step_id": Path(step_dir).name,
                    "step_dir": step_dir,
                    **metadata,
                    "raw": raw,
                    "token_kwargs": token_kwargs,
                    "collated": collated,
                    "clean_images": clean_images,
                    "camera_names": camera_names,
                    "target_bbox": target_bbox,
                    "target_bbox_224": target_bbox_224,
                    "target_goal": target_goal,
                    "target_action": target_action,
                    "homographies": homographies,
                    "table_mask_paths": table_mask_paths,
                }
            )
        return samples

    def _target_bbox_224(self, target_output: dict) -> Optional[np.ndarray]:
        bbox = target_output.get("bbox")
        if bbox is not None:
            bbox = np.asarray(bbox, dtype=np.float32)
            return bbox.reshape(-1, 4) if bbox.size else None
        raw_bbox = target_output.get("raw_bbox")
        if raw_bbox is None or self.vla_preprocessor is None:
            return None
        try:
            decoded = self.vla_preprocessor.robot_tokenizer.uniform_tokenizer.uniform_detokenize(
                np.asarray(raw_bbox).reshape(-1, 4)
            )
            return ((decoded + 1) / 2 * 224).astype(np.float32)
        except Exception:
            return None

    def _target_bbox_tokens(self, target_output: dict) -> Optional[np.ndarray]:
        raw_bbox = target_output.get("raw_bbox")
        if raw_bbox is not None:
            return np.asarray(raw_bbox)
        bbox = target_output.get("bbox")
        if bbox is None or self.vla_preprocessor is None:
            return None
        bbox = np.asarray(bbox, dtype=np.float32)
        if bbox.size == 0:
            return None
        bbox = bbox.reshape(-1, 4)
        normalized_bbox = bbox / 224.0 * 2.0 - 1.0
        return np.asarray(self.vla_preprocessor.robot_tokenizer.bbox(normalized_bbox))

    @staticmethod
    def _normalize_obs_images(obs: dict) -> dict:
        obs = dict(obs)
        for key in ("front_view_image", "side_view_image"):
            value = obs.get(key)
            if isinstance(value, np.ndarray):
                obs[key] = [value]
        return obs

    @staticmethod
    def _metadata_from_step_dir(step_dir: Path) -> Dict[str, Optional[str]]:
        metadata: Dict[str, Optional[str]] = {
            "env_name": None,
            "object_name": None,
            "episode_name": None,
            "data_name": None,
            "layout_name": None,
            "trial_name": None,
            "seed_name": None,
        }
        parts = list(step_dir.parts)
        for idx, part in enumerate(parts):
            if part.startswith("libero_") or part.startswith("playground_"):
                metadata["env_name"] = part
                if idx + 1 < len(parts):
                    metadata["object_name"] = parts[idx + 1]
                if idx + 2 < len(parts):
                    metadata["episode_name"] = parts[idx + 2]
            elif part.startswith("data_"):
                metadata["data_name"] = part
            elif part.startswith("layout"):
                metadata["layout_name"] = part
            elif part.startswith("trial_"):
                metadata["trial_name"] = part
            elif part.startswith("seed_"):
                metadata["seed_name"] = part
        return metadata

    @staticmethod
    def _load_optional_homographies(step_dir: Path) -> Dict[str, np.ndarray]:
        homographies: Dict[str, np.ndarray] = {}
        candidates = {
            "front_view": ["front_view_H_50.npy", "front_view_H.npy"],
            "side_view": ["side_view_H_50.npy", "side_view_H.npy"],
        }
        for camera_name, names in candidates.items():
            for name in names:
                path = step_dir / name
                if path.exists():
                    homographies[camera_name] = np.load(path)
                    break
        return homographies

    @staticmethod
    def _resolve_table_mask_path(step_dir: Path, camera_name: str) -> Optional[str]:
        mask_path = step_dir / f"{camera_name}_sam3_semantic_table" / "semantic_table_mask.png"
        return str(mask_path) if mask_path.exists() else None


def identity_collate(batch):
    return batch
