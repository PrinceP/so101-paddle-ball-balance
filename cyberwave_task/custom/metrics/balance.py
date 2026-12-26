"""Task metrics named by the task definition (task_spec). Each returns one value per env."""
import torch

from ..common.blade import ball_in_blade


def ball_offset(env, **_) -> torch.Tensor:
    """Distance (m) of the ball from the blade centre, measured in the blade plane."""
    rel, _vel = ball_in_blade(env)
    return torch.linalg.norm(rel[:, :2], dim=-1)


def ball_height(env, **_) -> torch.Tensor:
    """Height (m) of the ball centre above the blade centre plane (0.028 when resting on it)."""
    rel, _vel = ball_in_blade(env)
    return rel[:, 2]


def ball_speed(env, **_) -> torch.Tensor:
    """Ball speed (m/s) in the blade plane."""
    _rel, vel = ball_in_blade(env)
    return torch.linalg.norm(vel[:, :2], dim=-1)
