"""Policy observation terms. Layout and scaling match the trained checkpoint:

    ball_in_blade_plane  (4)  (u, w) / blade radius, (vu, vw) / 0.5 m/s
    joint_pos_scaled     (5)  (q - home) / 0.2 rad, joints _1.._5
    joint_vel_scaled     (5)  joint velocity * 0.1
    last_action_clipped  (5)  previous action, clipped to [-1, 1]
"""
from __future__ import annotations

import torch

from ..common.blade import ball_in_blade
from ..common.constants import ARM_JOINTS, BLADE_RADIUS, ROBOT

_JOINT_IDS: dict[int, torch.Tensor] = {}


def arm_joint_ids(env) -> torch.Tensor:
    key = id(env)
    if key not in _JOINT_IDS:
        ids, _ = env.scene[ROBOT].find_joints(ARM_JOINTS, preserve_order=True)
        _JOINT_IDS[key] = torch.tensor(ids, device=env.device, dtype=torch.long)
    return _JOINT_IDS[key]


def ball_in_blade_plane(env) -> torch.Tensor:
    rel, vel = ball_in_blade(env)
    return torch.cat([rel[:, :2] / BLADE_RADIUS, vel[:, :2] / 0.5], dim=-1)


def joint_pos_scaled(env) -> torch.Tensor:
    data = env.scene[ROBOT].data
    ids = arm_joint_ids(env)
    return (data.joint_pos[:, ids] - data.default_joint_pos[:, ids]) / 0.2


def joint_vel_scaled(env) -> torch.Tensor:
    return env.scene[ROBOT].data.joint_vel[:, arm_joint_ids(env)] * 0.1


def last_action_clipped(env) -> torch.Tensor:
    return torch.clamp(env.action_manager.action, -1.0, 1.0)
