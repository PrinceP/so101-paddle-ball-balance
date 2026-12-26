import torch
from task_sources.observations import ball_pos_rel_paddle


def ball_off_paddle(env, below: float = -0.05, radial: float = 0.12):
    rel = ball_pos_rel_paddle(env)
    fell = rel[:, 2] < below
    away = torch.linalg.norm(rel[:, :2], dim=-1) > radial
    return fell | away


TERMINATION_TERMS = {
    "ball_off_paddle": ball_off_paddle,
    "time_out": "time_out",
}
