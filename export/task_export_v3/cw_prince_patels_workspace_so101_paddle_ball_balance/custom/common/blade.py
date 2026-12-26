"""Ball state in the paddle blade's own frame.

The blade is the cylinder geom `paddle_blade`; its local z axis is the blade
normal and x, y span the blade plane. The `paddle` *body* origin is at the
gripper, 0.215 m from the blade centre, so it must not be used as the reference.
"""
from __future__ import annotations

import torch
from mjlab.utils.lab_api.math import matrix_from_quat

from .constants import BALL, BLADE_GEOM, ROBOT

_BLADE_ID: dict[int, int] = {}


def _blade_id(env) -> int:
    key = id(env)
    if key not in _BLADE_ID:
        _BLADE_ID[key] = env.scene[ROBOT].find_geoms(BLADE_GEOM)[0][0]
    return _BLADE_ID[key]


def blade_frame(env):
    """Blade centre (N, 3) and rotation matrix (N, 3, 3) with columns u, w, n."""
    data = env.scene[ROBOT].data
    gid = _blade_id(env)
    return data.geom_pos_w[:, gid], matrix_from_quat(data.geom_quat_w[:, gid])


def ball_in_blade(env):
    """Returns (rel, vel): ball position relative to the blade centre and ball
    velocity, both expressed in the blade frame. rel[:, 2] is the height above
    the blade centre plane."""
    centre, rot = blade_frame(env)
    ball = env.scene[BALL].data
    rel = torch.einsum("nji,nj->ni", rot, ball.root_link_pos_w - centre)
    vel = torch.einsum("nji,nj->ni", rot, ball.root_link_lin_vel_w)
    return rel, vel
