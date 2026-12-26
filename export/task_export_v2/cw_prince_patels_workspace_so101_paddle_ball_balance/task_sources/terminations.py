"""Episode termination: the ball left the blade."""
import torch

from ..custom.common.blade import ball_in_blade
from ..custom.common.constants import BALL_RADIUS, BLADE_RADIUS


def ball_off_paddle(env, below: float = -0.01, above: float = 0.08) -> torch.Tensor:
    rel, _ = ball_in_blade(env)
    dist = torch.linalg.norm(rel[:, :2], dim=-1)
    return (dist > BLADE_RADIUS - 0.5 * BALL_RADIUS) | (rel[:, 2] < below) | (rel[:, 2] > above)
