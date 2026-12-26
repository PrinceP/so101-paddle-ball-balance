"""Reward terms (per control step; weights are set in env_cfg.py)."""
import torch

from ..custom.common.blade import ball_in_blade
from ..custom.common.constants import BALL, BLADE_RADIUS, ROBOT
from ..custom.observations.balance import arm_joint_ids


def ball_centered(env) -> torch.Tensor:
    """1 at the blade centre, falling linearly to 0 at the rim."""
    rel, _ = ball_in_blade(env)
    dist = torch.linalg.norm(rel[:, :2], dim=-1)
    return 1.0 - torch.clamp(dist / BLADE_RADIUS, max=1.0)


def ball_speed(env) -> torch.Tensor:
    return torch.linalg.norm(env.scene[BALL].data.root_link_lin_vel_w, dim=-1)


def action_rate(env) -> torch.Tensor:
    a = torch.clamp(env.action_manager.action, -1.0, 1.0)
    b = torch.clamp(env.action_manager.prev_action, -1.0, 1.0)
    return torch.sum((a - b) ** 2, dim=-1)


def away_from_home(env) -> torch.Tensor:
    data = env.scene[ROBOT].data
    ids = arm_joint_ids(env)
    return torch.sum(((data.joint_pos[:, ids] - data.default_joint_pos[:, ids]) / 0.349) ** 2, dim=-1)
