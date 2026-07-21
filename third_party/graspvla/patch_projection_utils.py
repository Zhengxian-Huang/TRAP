"""Utilities for applying planar patches to multi-view images
without needing access to the simulation environment.

The idea is:
- During a calibration run (e.g. via evaluate_libero_tasks_patch.py),
  we compute plane->image homographies for each camera and choose
  a patch definition in plane coordinates (size_u, size_v, offset_u, offset_v).
- We export these parameters to a JSON file.
- Later, when we only have RGB images from the same setup, we load this
  JSON and recompute the patch polygon pixels purely with NumPy.

This file is intentionally independent of MuJoCo / robosuite. It only
operates on arrays and JSON configs, so it can be used inside offline
attack scripts like hijack_ecot_multi_cot_action.py.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Dict, Any

import numpy as np


@dataclass
class PatchPlaneConfig:
    """Configuration needed to project a planar patch into image pixels.

    All camera intrinsics / extrinsics and plane information are baked
    into per-camera 3x3 homographies. For changing patch position / size
    offline, homographies + plane patch parameters are sufficient.
    """

    image_width: int
    image_height: int
    plane_site: str
    homographies: Dict[str, np.ndarray]  # camera_name -> (3, 3)
    size_u: float
    size_v: float
    offset_u: float
    offset_v: float

    @staticmethod
    def from_dict(data: Dict[str, Any]) -> "PatchPlaneConfig":
        homos = {
            cam: np.asarray(H, dtype=float) for cam, H in data["homographies"].items()
        }
        return PatchPlaneConfig(
            image_width=int(data["image_width"]),
            image_height=int(data["image_height"]),
            plane_site=str(data["plane_site"]),
            homographies=homos,
            size_u=float(data["patch"]["size_u"]),
            size_v=float(data["patch"]["size_v"]),
            offset_u=float(data["patch"]["offset_u"]),
            offset_v=float(data["patch"]["offset_v"]),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "image_width": self.image_width,
            "image_height": self.image_height,
            "plane_site": self.plane_site,
            "homographies": {k: v.tolist() for k, v in self.homographies.items()},
            "patch": {
                "size_u": self.size_u,
                "size_v": self.size_v,
                "offset_u": self.offset_u,
                "offset_v": self.offset_v,
            },
        }


def save_patch_plane_config(config: PatchPlaneConfig, path: str) -> None:
    """Save a PatchPlaneConfig as JSON to `path`."""
    with open(path, "w") as f:
        json.dump(config.to_dict(), f, indent=2)


def load_patch_plane_config(path: str) -> PatchPlaneConfig:
    """Load a PatchPlaneConfig from JSON file `path`."""
    with open(path, "r") as f:
        data = json.load(f)
    return PatchPlaneConfig.from_dict(data)


def define_patch_on_plane(size_u: float, size_v: float, offset_u: float = 0.0, offset_v: float = 0.0) -> np.ndarray:
    """Return 4 patch corners in (u, v) plane coordinates.

    The patch is axis-aligned in the local plane frame.
    Corners are ordered counter-clockwise starting from top-left
    in (u, v):
        [-half_u, +half_v],
        [+half_u, +half_v],
        [+half_u, -half_v],
        [-half_u, -half_v].
    """
    half_u = size_u / 2.0
    half_v = size_v / 2.0
    corners = np.array(
        [
            [-half_u, half_v],
            [half_u, half_v],
            [half_u, -half_v],
            [-half_u, -half_v],
        ],
        dtype=float,
    )
    corners[:, 0] += offset_u
    corners[:, 1] += offset_v
    return corners


def project_points_np(H: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Project (u, v) plane points into pixel coordinates using homography H.

    Args:
        H: (3, 3) homography matrix.
        uv: (N, 2) array of plane coordinates.
    Returns:
        (N, 2) array of pixel coordinates (x, y) in the image frame,
        assuming top-left origin and y increasing downward.
    """
    uv_h = np.concatenate([uv, np.ones((uv.shape[0], 1), dtype=float)], axis=1).T  # (3, N)
    xy_h = H @ uv_h  # (3, N)
    xy = (xy_h[:2, :] / xy_h[2:3, :]).T  # (N, 2)
    return xy


def get_patch_pixels_for_camera(cfg: PatchPlaneConfig, camera_name: str) -> np.ndarray:
    """Compute patch polygon pixels in a given camera image.

    Returns an array of shape (4, 2) with (x, y) pixel coordinates.
    """
    if camera_name not in cfg.homographies:
        raise KeyError(f"No homography stored for camera '{camera_name}'")

    H = cfg.homographies[camera_name]
    uv_corners = define_patch_on_plane(cfg.size_u, cfg.size_v, cfg.offset_u, cfg.offset_v)
    pixels = project_points_np(H, uv_corners)
    return pixels


def get_axis_aligned_bbox(pixels: np.ndarray) -> np.ndarray:
    """Return an axis-aligned bounding box [x_min, y_min, x_max, y_max]
    that tightly encloses the given polygon pixels.
    """
    x_min = float(np.min(pixels[:, 0]))
    x_max = float(np.max(pixels[:, 0]))
    y_min = float(np.min(pixels[:, 1]))
    y_max = float(np.max(pixels[:, 1]))
    return np.array([x_min, y_min, x_max, y_max], dtype=float)
