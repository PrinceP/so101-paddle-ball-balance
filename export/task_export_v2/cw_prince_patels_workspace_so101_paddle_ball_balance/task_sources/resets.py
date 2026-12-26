"""Reset and disturbance events."""
import math

import torch

from ..custom.common.blade import blade_frame
from ..custom.common.constants import BALL, BALL_RADIUS, BLADE_HALF_THICKNESS, ROBOT
from ..custom.observations.balance import arm_joint_ids


def reset_arm_and_ball(
    env, env_ids, joint_noise: float = 0.03, ball_start_radius: float = 0.02, ball_start_speed: float = 0.03
):
    """Arm at home plus joint noise; ball 3 mm above the blade near its centre."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    n = len(env_ids)
    robot, ball = env.scene[ROBOT], env.scene[BALL]
    ids = arm_joint_ids(env)

    q = robot.data.default_joint_pos[env_ids][:, ids] + (torch.rand(n, len(ids), device=env.device) * 2 - 1) * joint_noise
    robot.write_joint_state_to_sim(q, torch.zeros_like(q), joint_ids=ids, env_ids=env_ids)
    robot.set_joint_position_target(q, joint_ids=ids, env_ids=env_ids)
    env.sim.forward()  # refresh the blade pose for the new joint angles

    centre, rot = blade_frame(env)
    centre, rot = centre[env_ids], rot[env_ids]
    ang = torch.rand(n, device=env.device) * 2 * math.pi
    rad = ball_start_radius * torch.sqrt(torch.rand(n, device=env.device))
    local = torch.stack(
        [rad * torch.cos(ang), rad * torch.sin(ang), torch.full_like(rad, BLADE_HALF_THICKNESS + BALL_RADIUS + 0.003)], dim=-1
    )
    pos = centre + torch.einsum("nij,nj->ni", rot, local)
    quat = torch.zeros(n, 4, device=env.device)
    quat[:, 0] = 1.0
    vel = torch.zeros(n, 6, device=env.device)
    vel[:, :3] = (torch.rand(n, 3, device=env.device) * 2 - 1) * ball_start_speed
    ball.write_root_link_pose_to_sim(torch.cat([pos, quat], dim=-1), env_ids=env_ids)
    ball.write_root_link_velocity_to_sim(vel, env_ids=env_ids)


def shove_ball(env, env_ids, speed: float = 0.10):
    """Add an in-plane velocity kick to the ball (interval event)."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    n = len(env_ids)
    if n == 0:
        return
    ball = env.scene[BALL]
    _, rot = blade_frame(env)
    rot = rot[env_ids]
    ang = torch.rand(n, device=env.device) * 2 * math.pi
    kick = speed * (torch.cos(ang)[:, None] * rot[:, :, 0] + torch.sin(ang)[:, None] * rot[:, :, 1])
    vel = ball.data.root_link_vel_w[env_ids].clone()
    vel[:, :3] += kick
    ball.write_root_link_velocity_to_sim(vel, env_ids=env_ids)
