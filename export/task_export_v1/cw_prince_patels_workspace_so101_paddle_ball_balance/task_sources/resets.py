import torch
from task_sources.observations import _paddle_pos


def reset_ball_above_paddle(env, env_ids, height: float = 0.05, xy_noise: float = 0.02):
    """Place the ball just above the paddle centre with small XY noise and zero velocity."""
    ball = env.scene["ball"]
    paddle = _paddle_pos(env)[env_ids]
    n = len(env_ids)
    pos = paddle.clone()
    pos[:, :2] += (torch.rand(n, 2, device=env.device) * 2 - 1) * xy_noise
    pos[:, 2] += height
    quat = torch.zeros(n, 4, device=env.device)
    quat[:, 0] = 1.0
    ball.write_root_pose_to_sim(torch.cat([pos, quat], dim=-1), env_ids=env_ids)
    ball.write_root_velocity_to_sim(torch.zeros(n, 6, device=env.device), env_ids=env_ids)


RESET_TERMS = {
    "robot_joints": {"type": "reset_joints_by_offset", "position_range": (-0.05, 0.05), "velocity_range": (0.0, 0.0)},
    "ball": reset_ball_above_paddle,
}
