import torch
from task_sources.observations import ball_pos_rel_paddle, ball_lin_vel


def alive_bonus(env):
    return torch.ones(env.num_envs, device=env.device)


def ball_centered(env, std: float = 0.04):
    rel = ball_pos_rel_paddle(env)
    d = torch.linalg.norm(rel[:, :2], dim=-1)
    return torch.exp(-(d / std) ** 2)


def ball_calm(env):
    v = ball_lin_vel(env)
    return -torch.sum(v ** 2, dim=-1)


def action_rate(env):
    return -torch.sum((env.action_manager.action - env.action_manager.prev_action) ** 2, dim=-1)


def ball_dropped(env):
    from task_sources.terminations import ball_off_paddle
    return -ball_off_paddle(env).float()


REWARD_TERMS = {
    "alive": (alive_bonus, 1.0),
    "centered": (ball_centered, 2.0),
    "calm": (ball_calm, 0.05),
    "action_rate": (action_rate, 0.01),
    "dropped": (ball_dropped, 20.0),
}
