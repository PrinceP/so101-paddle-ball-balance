"""Render the demo video: before/after in three captioned segments.

    uv run python scripts/make_demo.py runs/ppo_v1/final_agent.pt --out demo.mp4

1. The Cyberwave export as downloaded (actuators without gains): the arm sags.
2. Fixed servo model, no policy (arm holds its pose): the ball rolls off.
3. Trained PPO policy, with random shoves on the ball that get stronger.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).parent))
from evaluate import load_policy  # noqa: E402

from so101_balance import scene  # noqa: E402
from so101_balance.env import PaddleBalanceEnv  # noqa: E402

W, H, FPS = 1280, 720, 50


def font(size):
    for name in ("DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


F_TITLE, F_SUB = font(34), font(24)


def caption(frame, title, sub=""):
    img = Image.fromarray(frame)
    d = ImageDraw.Draw(img, "RGBA")
    d.rectangle([0, 0, W, 104], fill=(15, 18, 24, 215))
    d.text((32, 16), title, font=F_TITLE, fill=(255, 255, 255))
    if sub:
        d.text((32, 62), sub, font=F_SUB, fill=(255, 190, 90))
    return np.asarray(img)


def hold(writer, frame, seconds):
    for _ in range(int(seconds * FPS)):
        writer.append_data(frame)


def segment_raw_export(writer, seconds=4.0):
    env = PaddleBalanceEnv(render_mode="rgb_array", width=W, height=H)
    m, d = env.model, env.data
    # Put back what the export ships: <position> actuators with MuJoCo's default kp=1, no damping term.
    m.actuator_gainprm[:, 0] = 1.0
    m.actuator_biasprm[:, 1] = -1.0
    m.actuator_biasprm[:, 2] = 0.0
    m.dof_armature[:] = 0.0
    mujoco.mj_resetData(m, d)  # the export's own start state: zero pose, ball above the paddle
    mujoco.mj_forward(m, d)
    title = "1. Cyberwave scene as exported"
    for i in range(int(seconds * FPS)):
        mujoco.mj_step(m, d, env.frame_skip)
        writer.append_data(caption(env.render(), title, "Actuators have no gains (kp = 1): the arm cannot hold the paddle"))
    env.close()


def segment_no_policy(writer, kw, seed, max_seconds=6.0):
    env = PaddleBalanceEnv(render_mode="rgb_array", width=W, height=H, **kw)
    env.reset(seed=seed)
    title = "2. Servo model fixed, no policy"
    frame = None
    for i in range(int(max_seconds * FPS)):
        _, _, term, _, _ = env.step(np.zeros(5))
        frame = caption(env.render(), title, "The arm holds still; a small tilt and a nudge roll the ball off")
        writer.append_data(frame)
        if term:  # let the ball fall for a moment
            for _ in range(40):
                mujoco.mj_step(env.model, env.data, env.frame_skip)
                writer.append_data(caption(env.render(), title, "Ball dropped"))
            break
    env.close()


def segment_policy(writer, ckpt, kw, seed, seconds=24.0):
    kw = dict(kw, push_interval_s=0.0)  # shoves are scripted here so they can be captioned
    env = PaddleBalanceEnv(render_mode="rgb_array", width=W, height=H, **kw)
    env.max_steps = 10**9
    act = load_policy(ckpt, env)
    obs, _ = env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    title = "3. PPO policy trained locally in MuJoCo"
    sub, sub_until, dropped = "Balancing", 0, False
    schedule = {int(t * FPS): v for t, v in [(3, 0.10), (6, 0.10), (9, 0.15), (12, 0.15), (15, 0.20), (18, 0.20), (21, 0.25)]}
    for i in range(int(seconds * FPS)):
        if i in schedule:
            _, u, w, _ = env.blade_frame()
            th = rng.uniform(0, 2 * np.pi)
            v = env._ball_vadr
            env.data.qvel[v : v + 3] += schedule[i] * (np.cos(th) * u + np.sin(th) * w)
            sub, sub_until = f"Shove: {schedule[i]:.2f} m/s", i + 50
        elif i > sub_until:
            sub = "Balancing"
        obs, _, term, _, _ = env.step(act(obs))
        writer.append_data(caption(env.render(), title, sub))
        if term:
            dropped = True
            break
    env.close()
    return dropped


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--out", type=Path, default=Path("demo.mp4"))
    p.add_argument("--seed", type=int, default=7)
    a = p.parse_args()
    args_file = a.checkpoint.parent / "args.json"
    if not args_file.exists():
        args_file = a.checkpoint.parent.parent / "args.json"
    kw = json.loads(args_file.read_text())["env_kwargs"]

    with imageio.get_writer(a.out, fps=FPS, macro_block_size=1, quality=8) as w:
        segment_raw_export(w)
        segment_no_policy(w, kw, a.seed)
        dropped = segment_policy(w, a.checkpoint, kw, a.seed)
    print(f"video: {a.out} | policy segment dropped the ball: {dropped}")


if __name__ == "__main__":
    main()
