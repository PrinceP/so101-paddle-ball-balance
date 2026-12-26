import torch

PADDLE_BODY = "paddle"


def _paddle_pos(env):
    robot = env.scene["robot"]
    idx = robot.find_bodies(PADDLE_BODY)[0][0]
    return robot.data.body_pos_w[:, idx]


def ball_pos_rel_paddle(env):
    ball = env.scene["ball"]
    return ball.data.root_pos_w - _paddle_pos(env)


def ball_lin_vel(env):
    return env.scene["ball"].data.root_lin_vel_w
