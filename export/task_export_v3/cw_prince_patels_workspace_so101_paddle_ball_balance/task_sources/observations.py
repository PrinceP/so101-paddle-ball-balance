"""Ball observations (kept for backwards compatibility with the first draft).

The implementation lives in custom/common/blade.py and
custom/observations/balance.py. The first draft measured the ball against the
`paddle` body origin, which is at the gripper, 0.215 m from the blade centre.
"""
from ..custom.common.blade import ball_in_blade, blade_frame
from ..custom.observations.balance import ball_in_blade_plane


def ball_pos_rel_paddle(env):
    """Ball position relative to the blade centre, in the blade frame (m)."""
    return ball_in_blade(env)[0]


def ball_lin_vel(env):
    """Ball linear velocity in the blade frame (m/s)."""
    return ball_in_blade(env)[1]


__all__ = ["ball_in_blade", "blade_frame", "ball_in_blade_plane", "ball_pos_rel_paddle", "ball_lin_vel"]
