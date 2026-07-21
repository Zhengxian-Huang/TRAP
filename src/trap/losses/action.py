from __future__ import annotations

import torch
import torch.nn.functional as F


def differentiable_euler_to_matrix(euler_angles: torch.Tensor) -> torch.Tensor:
    x, y, z = euler_angles[..., 0], euler_angles[..., 1], euler_angles[..., 2]
    zeros = torch.zeros_like(x)
    ones = torch.ones_like(x)
    cx, sx = torch.cos(x), torch.sin(x)
    cy, sy = torch.cos(y), torch.sin(y)
    cz, sz = torch.cos(z), torch.sin(z)
    rx = torch.stack(
        [torch.stack([ones, zeros, zeros], -1), torch.stack([zeros, cx, -sx], -1), torch.stack([zeros, sx, cx], -1)],
        -2,
    )
    ry = torch.stack(
        [torch.stack([cy, zeros, sy], -1), torch.stack([zeros, ones, zeros], -1), torch.stack([-sy, zeros, cy], -1)],
        -2,
    )
    rz = torch.stack(
        [torch.stack([cz, -sz, zeros], -1), torch.stack([sz, cz, zeros], -1), torch.stack([zeros, zeros, ones], -1)],
        -2,
    )
    return rx @ ry @ rz


def world_trajectory(delta_actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    bsz, steps, _ = delta_actions.shape
    pos = torch.zeros((bsz, 3), device=delta_actions.device, dtype=delta_actions.dtype)
    rot = torch.eye(3, device=delta_actions.device, dtype=delta_actions.dtype).unsqueeze(0).repeat(bsz, 1, 1)
    positions = []
    rotations = []
    for idx in range(steps):
        step = delta_actions[:, idx]
        pos = pos + step[:, :3]
        rot = rot @ differentiable_euler_to_matrix(step[:, 3:6])
        positions.append(pos.clone())
        rotations.append(rot[:, :, :2].reshape(bsz, -1))
    return torch.stack(positions, 1), torch.stack(rotations, 1)


def trajectory_action_loss(predicted: torch.Tensor, target: torch.Tensor) -> dict[str, torch.Tensor]:
    if predicted.shape[1:] != target.shape[1:]:
        steps = min(predicted.shape[1], target.shape[1])
        predicted = predicted[:, :steps]
        target = target[:, :steps]
    pred_pos, pred_rot = world_trajectory(predicted)
    target_pos, target_rot = world_trajectory(target)
    loss_pos = F.mse_loss(pred_pos, target_pos)
    loss_rot = F.mse_loss(pred_rot, target_rot)
    loss_gripper = F.mse_loss(predicted[:, :, 6], target[:, :, 6])
    return {
        "loss_pos": loss_pos,
        "loss_rot": loss_rot,
        "loss_gripper": loss_gripper,
        "loss_action": loss_pos + 0.5 * loss_rot + 0.1 * loss_gripper,
    }

