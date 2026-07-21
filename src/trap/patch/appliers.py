from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F


class DifferentiableQuantization(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input_tensor: torch.Tensor) -> torch.Tensor:
        return (input_tensor.clamp(0, 1) * 255).round() / 255

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        return grad_output


quantize = DifferentiableQuantization.apply


class PatchApplier:
    def apply(self, images: torch.Tensor, patch: torch.Tensor, **kwargs) -> torch.Tensor:
        raise NotImplementedError


@dataclass
class CornerPatchApplier(PatchApplier):
    x: int = 0
    y: Optional[int] = None

    def apply(self, images: torch.Tensor, patch: torch.Tensor, **kwargs) -> torch.Tensor:
        single = images.ndim == 3
        if single:
            images = images.unsqueeze(0)
        out = images.clone()
        _, _, h, w = out.shape
        ph, pw = patch.shape[-2:]
        y0 = h - ph if self.y is None else self.y
        x0 = self.x
        out[:, :, y0 : y0 + ph, x0 : x0 + pw] = patch.unsqueeze(0)
        return out.squeeze(0) if single else out


@dataclass
class BBoxPatchApplier(PatchApplier):
    bbox: tuple[int, int, int, int]

    def apply(self, images: torch.Tensor, patch: torch.Tensor, **kwargs) -> torch.Tensor:
        single = images.ndim == 3
        if single:
            images = images.unsqueeze(0)
        x0, y0, x1, y1 = self.bbox
        resized = F.interpolate(patch.unsqueeze(0), size=(y1 - y0, x1 - x0), mode="bilinear", align_corners=False)[0]
        out = images.clone()
        out[:, :, y0:y1, x0:x1] = resized.unsqueeze(0)
        return out.squeeze(0) if single else out


class HomographyPatchApplier(PatchApplier):
    def __init__(
        self,
        homography_dir: str | Path | None = None,
        patch_config_path: str | Path | None = None,
        fallback: Optional[PatchApplier] = None,
    ) -> None:
        self.homography_dir = Path(homography_dir) if homography_dir else None
        self.patch_config_path = Path(patch_config_path) if patch_config_path else None
        self.fallback = fallback or CornerPatchApplier()
        self.homographies = self._load_homographies()
        self.target_points = self._load_target_points()
        self.plane_config = self._load_plane_config()
        self._table_mask_cache: Dict[str, np.ndarray] = {}

    def _load_homographies(self) -> Dict[str, np.ndarray]:
        homos: Dict[str, np.ndarray] = {}
        if self.homography_dir is None or not self.homography_dir.exists():
            return homos
        for path in self.homography_dir.glob("*_H.npy"):
            camera = path.name[: -len("_H.npy")]
            homos[camera] = np.load(path)
        return homos

    def _load_target_points(self) -> Dict[str, np.ndarray]:
        points: Dict[str, np.ndarray] = {}
        if self.homography_dir is None or not self.homography_dir.exists():
            return points
        for path in self.homography_dir.glob("*_pts.npy"):
            camera = path.name[: -len("_pts.npy")]
            pts = np.asarray(np.load(path), dtype=np.float32)
            if pts.shape == (4, 2):
                points[camera] = pts
        return points

    def _load_plane_config(self) -> Optional[dict]:
        if self.patch_config_path is None or not self.patch_config_path.exists():
            return None
        with open(self.patch_config_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def apply(
        self,
        images: torch.Tensor,
        patch: torch.Tensor,
        camera_names: Optional[Iterable[str]] = None,
        homographies: Optional[Dict[str, np.ndarray]] = None,
        table_mask_paths: Optional[Dict[str, Optional[str]]] = None,
        **kwargs,
    ) -> torch.Tensor:
        if not self.homographies and not self.target_points and self.plane_config is None and not homographies:
            return self.fallback.apply(images, patch)
        single = images.ndim == 3
        if single:
            images = images.unsqueeze(0)
        out = []
        names = list(camera_names or self.target_points.keys() or self.homographies.keys() or _plane_camera_names(self.plane_config))
        for idx, image in enumerate(images):
            name = names[idx] if idx < len(names) else names[0]
            H = self._homography_for_camera(name, patch, homographies)
            if H is None:
                out.append(self.fallback.apply(image, patch))
                continue
            mask_path = _lookup(table_mask_paths or {}, _camera_aliases(name))
            table_mask = self._load_table_mask(mask_path, image.shape[-2], image.shape[-1], image.device, image.dtype)
            out.append(_warp_patch(image, patch, H, table_mask=table_mask))
        stacked = torch.stack(out, dim=0)
        return stacked.squeeze(0) if single else stacked

    def _load_table_mask(
        self,
        mask_path: Optional[str],
        target_h: int,
        target_w: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Optional[torch.Tensor]:
        if not mask_path:
            return None
        if mask_path not in self._table_mask_cache:
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if mask is None:
                return None
            self._table_mask_cache[mask_path] = (mask > 127).astype(np.float32)
        mask_np = self._table_mask_cache[mask_path]
        if mask_np.shape != (target_h, target_w):
            mask_np = cv2.resize(mask_np, (target_w, target_h), interpolation=cv2.INTER_NEAREST)
        return torch.from_numpy(mask_np).to(device=device, dtype=dtype).unsqueeze(0)

    def _homography_for_camera(
        self,
        camera_name: str,
        patch: torch.Tensor,
        overrides: Optional[Dict[str, np.ndarray]],
    ) -> Optional[np.ndarray]:
        names = _camera_aliases(camera_name)
        target = _lookup(self.target_points, names)
        if target is None and self.plane_config is not None:
            target = _plane_target_points(self.plane_config, names)
        if target is not None:
            ph, pw = patch.shape[-2:]
            src = np.array([[0, 0], [pw - 1, 0], [pw - 1, ph - 1], [0, ph - 1]], dtype=np.float32)
            H = cv2.getPerspectiveTransform(src, np.asarray(target, dtype=np.float32))
            return H.astype(np.float32)
        override = _lookup(overrides or {}, names)
        if override is not None:
            return np.asarray(override, dtype=np.float32)
        H = _lookup(self.homographies, names)
        if H is None:
            return None
        return np.asarray(H, dtype=np.float32)


def _warp_patch(
    image: torch.Tensor,
    patch: torch.Tensor,
    homography: np.ndarray,
    table_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    c, h, w = image.shape
    device = image.device
    dtype = image.dtype
    ph, pw = patch.shape[-2:]
    if ph <= 1 or pw <= 1:
        return image
    h_t = torch.as_tensor(homography, device=device, dtype=dtype)
    h_inv = torch.linalg.inv(h_t)
    yy, xx = torch.meshgrid(
        torch.arange(h, device=device, dtype=dtype),
        torch.arange(w, device=device, dtype=dtype),
        indexing="ij",
    )
    dst = torch.stack([xx.reshape(-1), yy.reshape(-1), torch.ones(h * w, device=device, dtype=dtype)], dim=0)
    src = h_inv @ dst
    denom = torch.where(src[2:].abs() < 1e-8, torch.full_like(src[2:], 1e-8), src[2:])
    src_xy = src[:2] / denom
    x_norm = (src_xy[0] / (pw - 1)) * 2 - 1
    y_norm = (src_xy[1] / (ph - 1)) * 2 - 1
    grid = torch.stack([x_norm, y_norm], dim=-1).view(1, h, w, 2)
    patch_batch = patch.unsqueeze(0)
    warped = F.grid_sample(
        patch_batch,
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )
    ones = torch.ones((1, 1, ph, pw), device=device, dtype=dtype)
    mask = F.grid_sample(
        ones,
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    ).clamp(0, 1)
    if table_mask is not None:
        mask = mask * table_mask.unsqueeze(0).clamp(0, 1)
    return image.unsqueeze(0).mul(1 - mask).add(warped.mul(mask)).squeeze(0)


def _project_patch_corners(H: np.ndarray, width: int, height: int) -> np.ndarray:
    corners = np.array([[0, 0, 1], [width, 0, 1], [width, height, 1], [0, height, 1]], dtype=float).T
    projected = H @ corners
    return (projected[:2] / projected[2:]).T


def _camera_aliases(camera_name: str) -> list[str]:
    aliases = [camera_name]
    if camera_name == "front":
        aliases.append("front_view")
    elif camera_name == "side":
        aliases.append("side_view")
    elif camera_name == "front_view":
        aliases.append("front")
    elif camera_name == "side_view":
        aliases.append("side")
    return aliases


def _lookup(values: Dict[str, np.ndarray], names: Iterable[str]) -> Optional[np.ndarray]:
    for name in names:
        if name in values:
            return values[name]
    return None


def _plane_camera_names(config: Optional[dict]) -> list[str]:
    if not config:
        return []
    return list(config.get("homographies", {}).keys())


def _plane_target_points(config: dict, names: Iterable[str]) -> Optional[np.ndarray]:
    homographies = config.get("homographies", {})
    H = None
    for name in names:
        if name in homographies:
            H = np.asarray(homographies[name], dtype=np.float64)
            break
    if H is None:
        return None
    patch = config["patch"]
    half_u = float(patch["size_u"]) / 2.0
    half_v = float(patch["size_v"]) / 2.0
    offset_u = float(patch.get("offset_u", 0.0))
    offset_v = float(patch.get("offset_v", 0.0))
    uv = np.array(
        [
            [-half_u, half_v],
            [half_u, half_v],
            [half_u, -half_v],
            [-half_u, -half_v],
        ],
        dtype=np.float64,
    )
    uv[:, 0] += offset_u
    uv[:, 1] += offset_v
    uv_h = np.concatenate([uv, np.ones((4, 1), dtype=np.float64)], axis=1).T
    xy_h = H @ uv_h
    return (xy_h[:2] / xy_h[2:3]).T.astype(np.float32)


class TablePlanePatchApplier(PatchApplier):
    table_edge_uv = [(25, 389), (178, 96), (465, 90), (618, 379)]

    def __init__(
        self,
        camera_param_path: str | Path,
        patch_real_size: float = 0.5,
        plane_z: float = 0.0,
        target_size: tuple[int, int] = (512, 640),
        fallback: Optional[PatchApplier] = None,
    ) -> None:
        self.camera_param_path = Path(camera_param_path)
        self.patch_real_size = patch_real_size
        self.plane_z = plane_z
        self.target_size = target_size
        self.fallback = fallback or CornerPatchApplier()
        self._homography_cache: Dict[tuple[int, int], np.ndarray] = {}

    def apply(self, images: torch.Tensor, patch: torch.Tensor, **kwargs) -> torch.Tensor:
        single = images.ndim == 3
        if single:
            images = images.unsqueeze(0)
        if not self.camera_param_path.exists():
            out = self.fallback.apply(images, patch)
            return out.squeeze(0) if single else out
        try:
            H = self._homography(patch.shape[-2], patch.shape[-1])
        except Exception:
            out = self.fallback.apply(images, patch)
            return out.squeeze(0) if single else out
        bsz, _, img_h, img_w = images.shape
        target_h, target_w = self.target_size
        resized = F.interpolate(images, size=self.target_size, mode="bilinear", align_corners=False)
        warped = _warp_patch_batch(resized, patch, H)
        restored = F.interpolate(warped, size=(img_h, img_w), mode="bilinear", align_corners=False)
        return restored.squeeze(0) if single else restored

    def _homography(self, patch_h: int, patch_w: int) -> np.ndarray:
        key = (patch_h, patch_w)
        if key in self._homography_cache:
            return self._homography_cache[key]
        data = np.load(self.camera_param_path)
        T_c2w = data["T_c2w"]
        K_base = data["K"]
        target_h, target_w = self.target_size
        K = K_base.copy().astype(np.float64)
        K[0, :] *= target_w / 640.0
        K[1, :] *= target_h / 512.0
        table_pts = []
        for uv in self.table_edge_uv:
            point = _screen_to_world_plane(uv, K, T_c2w, self.plane_z)
            if point is not None:
                table_pts.append(point)
        if len(table_pts) != 4:
            raise ValueError("could not unproject all table points")
        table_pts = np.asarray(table_pts, dtype=np.float64)
        center = np.mean(table_pts, axis=0)
        angles = np.arctan2(table_pts[:, 1] - center[1], table_pts[:, 0] - center[0])
        sorted_indices = np.argsort(angles)
        sorted_pts = table_pts[sorted_indices]
        table_uv = np.asarray(self.table_edge_uv, dtype=np.float32)
        bottom_left_orig_idx = np.lexsort((table_uv[:, 0], -table_uv[:, 1]))[0]
        bottom_left_idx_sorted = np.where(sorted_indices == bottom_left_orig_idx)[0][0]
        p_bl = sorted_pts[bottom_left_idx_sorted]
        vec1 = sorted_pts[(bottom_left_idx_sorted + 1) % 4] - p_bl
        vec2 = sorted_pts[(bottom_left_idx_sorted - 1) % 4] - p_bl
        v_x = vec1 / np.linalg.norm(vec1) * self.patch_real_size
        v_y = vec2 / np.linalg.norm(vec2) * self.patch_real_size
        patch_3d = np.asarray([p_bl, p_bl + v_x, p_bl + v_x + v_y, p_bl + v_y], dtype=np.float64)
        patch_uv = []
        for point in patch_3d:
            uv = _project_point(point, T_c2w, K)
            if uv is not None:
                patch_uv.append(uv)
        if len(patch_uv) != 4:
            raise ValueError("patch is partially out of view")
        src = np.asarray([[0, 0], [patch_w - 1, 0], [patch_w - 1, patch_h - 1], [0, patch_h - 1]], dtype=np.float32)
        H = cv2.getPerspectiveTransform(src, np.asarray(patch_uv, dtype=np.float32)).astype(np.float32)
        self._homography_cache[key] = H
        return H


def _warp_patch_batch(images: torch.Tensor, patch: torch.Tensor, homography: np.ndarray) -> torch.Tensor:
    single_out = []
    for image in images:
        single_out.append(_warp_patch(image, patch, homography))
    return torch.stack(single_out, dim=0)


def _screen_to_world_plane(uv, K: np.ndarray, T_c2w: np.ndarray, plane_z: float = 0.0) -> Optional[np.ndarray]:
    u, v = uv
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    x_cam = (u - cx) / fx
    y_cam = -(v - cy) / fy
    z_cam = -1.0
    dir_cam = np.asarray([x_cam, y_cam, z_cam], dtype=np.float64)
    R_c2w = T_c2w[:3, :3]
    cam_pos_world = T_c2w[:3, 3]
    dir_world = R_c2w @ dir_cam
    dir_world = dir_world / np.linalg.norm(dir_world)
    if abs(dir_world[2]) < 1e-5:
        return None
    t = (plane_z - cam_pos_world[2]) / dir_world[2]
    if t < 0:
        return None
    return cam_pos_world + t * dir_world


def _project_point(world_pos: np.ndarray, T_c2w: np.ndarray, K: np.ndarray) -> Optional[tuple[int, int]]:
    T_w2c = np.linalg.inv(T_c2w)
    p_cam = T_w2c @ np.append(world_pos, 1.0)
    x, y, z = p_cam[:3]
    if -z <= 0.01:
        return None
    depth = -z
    u = (x * K[0, 0] / depth) + K[0, 2]
    v = (-y * K[1, 1] / depth) + K[1, 2]
    return int(round(u)), int(round(v))
