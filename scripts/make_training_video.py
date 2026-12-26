"""Training-progression video: the same episode, played by the policy at six stages of training.

    uv run python scripts/make_training_video.py --run runs/ppo_curve --final weights/ppo_v1/final_agent.pt \
        --out media/training_progress.mp4

Every checkpoint of the run is first evaluated on held-out episodes. Six stages are
then picked to spread from "drops the ball at once" to "balances for the whole
episode", and all six play the same start state and the same shoves side by side.
The strip at the bottom is the measured learning curve.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import imageio
import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).parent))
from evaluate import load_policy  # noqa: E402

from so101_balance.env import PaddleBalanceEnv  # noqa: E402

W, H, FPS = 1280, 720, 50
COLS, ROWS = 3, 2
TW, TH = W // COLS, 300          # tile size
STRIP = H - ROWS * TH            # learning-curve strip height
BG = (15, 18, 24)


def font(size, bold=True):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    for cand in (name, f"/usr/share/fonts/truetype/dejavu/{name}"):
        try:
            return ImageFont.truetype(cand, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


F_TILE, F_SMALL, F_BIG = font(20), font(15, bold=False), font(26)


def steps_label(steps):
    if steps == 0:
        return "untrained"
    return f"{steps / 1e6:.1f}M steps" if steps >= 1e6 else f"{steps / 1e3:.0f}k steps"


def evaluate(act, kw, episodes, seed):
    env = PaddleBalanceEnv(light=True, **kw)
    lengths, succ = [], []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        n = 0
        while True:
            obs, _, term, trunc, info = env.step(act(obs))
            n += 1
            if term or trunc:
                break
        lengths.append(n / 50)
        succ.append(info["is_success"])
    return float(np.mean(succ)), float(np.mean(lengths))


def untrained_policy():
    return lambda obs: np.zeros(5, np.float32)  # a fresh network outputs ~0: the arm holds still


def draw_curve(curve, picked, now_frac):
    """curve: list of (steps, success). Log-ish x axis is avoided: plain linear up to the run's end."""
    img = Image.new("RGB", (W, STRIP), BG)
    d = ImageDraw.Draw(img)
    x0, x1, y0, y1 = 200, W - 330, 18, STRIP - 30
    d.text((16, 10), "Success rate", font=F_SMALL, fill=(200, 205, 215))
    d.text((16, 30), "on held-out", font=F_SMALL, fill=(200, 205, 215))
    d.text((16, 50), "episodes", font=F_SMALL, fill=(200, 205, 215))
    for frac, lab in ((0, "0%"), (0.5, "50%"), (1, "100%")):
        y = y1 - frac * (y1 - y0)
        d.line([x0, y, x1, y], fill=(55, 62, 75), width=1)
        d.text((x0 - 44, y - 8), lab, font=F_SMALL, fill=(150, 156, 168))
    xmax = max(s for s, _ in curve)
    pts = [(x0 + s / xmax * (x1 - x0), y1 - v * (y1 - y0)) for s, v in curve]
    d.line(pts, fill=(255, 190, 90), width=3)
    for s in (0, xmax / 2, xmax):
        d.text((x0 + s / xmax * (x1 - x0) - 20, y1 + 6), steps_label(int(s)) if s else "0", font=F_SMALL, fill=(150, 156, 168))
    for s, v in picked:
        if s <= xmax:
            x, y = x0 + s / xmax * (x1 - x0), y1 - v * (y1 - y0)
            d.ellipse([x - 6, y - 6, x + 6, y + 6], fill=(255, 255, 255), outline=(255, 190, 90), width=2)
    d.text((x1 + 30, 18), "Training steps (PPO, MuJoCo)", font=F_SMALL, fill=(200, 205, 215))
    d.text((x1 + 30, 42), f"episode time {now_frac * 10:4.1f} s / 10 s", font=F_SMALL, fill=(255, 255, 255))
    d.text((x1 + 30, 66), "same start, same shoves", font=F_SMALL, fill=(150, 156, 168))
    return np.asarray(img)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, default=Path("runs/ppo_curve"))
    p.add_argument("--final", type=Path, default=Path("weights/ppo_v1/final_agent.pt"))
    p.add_argument("--out", type=Path, default=Path("media/training_progress.mp4"))
    p.add_argument("--eval-episodes", type=int, default=40)
    p.add_argument("--seed", type=int, default=31)
    a = p.parse_args()

    args = json.loads((a.run / "args.json").read_text())
    kw = args["env_kwargs"]
    n_envs = args["workers"] * args["envs_per_worker"]
    probe = PaddleBalanceEnv(light=True, **kw)

    # 1. evaluate every checkpoint of the run
    stages = [(0, untrained_policy())]
    for f in sorted((a.run / "checkpoints").glob("agent_*.pt"), key=lambda f: int(f.stem.split("_")[1])):
        stages.append((int(f.stem.split("_")[1]) * n_envs, load_policy(f, probe)))
    table = []
    for steps, act in stages:
        succ, secs = evaluate(act, kw, a.eval_episodes, seed=200_000)
        table.append((steps, succ, secs, act))
        print(f"{steps_label(steps):>12}: success {succ * 100:5.1f}% | mean time on paddle {secs:5.2f} s", flush=True)
    curve = [(s, v) for s, v, _, _ in table]

    # 2. pick five stages spread over mean time on paddle, plus the final long-run policy
    picked = [table[0]]
    for target in (2.5, 5.0, 7.5, 9.9):
        cand = min((t for t in table[1:] if t[0] > picked[-1][0]), key=lambda t: abs(t[2] - target), default=None)
        if cand is not None:
            picked.append(cand)
    f_succ, f_secs = evaluate(load_policy(a.final, probe), kw, a.eval_episodes, seed=200_000)
    final_steps = int(json.loads((a.final.parent / "args.json").read_text())["total_steps"])
    picked.append((final_steps, f_succ, f_secs, load_policy(a.final, probe)))
    picked = picked[:6]
    print("stages in the video:", [(steps_label(s), f"{v * 100:.0f}%") for s, v, _, _ in picked])

    # 3. render all stages on the same episode
    envs = [PaddleBalanceEnv(render_mode="rgb_array", width=TW, height=TH, **kw) for _ in picked]
    obs = [e.reset(seed=a.seed)[0] for e in envs]
    for e in envs:
        e._renderer = None
    alive = [True] * len(envs)
    drop_t = [None] * len(envs)
    last = [None] * len(envs)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(a.out, fps=FPS, macro_block_size=1, quality=8) as w:
        for t in range(envs[0].max_steps):
            canvas = np.zeros((H, W, 3), np.uint8)
            canvas[:] = BG
            for i, (e, (steps, succ, _, act)) in enumerate(zip(envs, picked)):
                if alive[i]:
                    obs[i], _, term, trunc, _ = e.step(act(obs[i]))
                    if term:
                        alive[i], drop_t[i] = False, (t + 1) / 50
                elif t - int(drop_t[i] * 50) < 40:  # let the ball fall for a moment
                    mujoco.mj_step(e.model, e.data, e.frame_skip)
                frame = e.render() if (alive[i] or t - int(drop_t[i] * 50) < 40) else last[i]
                last[i] = frame
                img = Image.fromarray(frame)
                d = ImageDraw.Draw(img, "RGBA")
                if not alive[i]:
                    d.rectangle([0, 0, TW, TH], fill=(120, 20, 20, 70))
                d.rectangle([0, 0, TW, 34], fill=(15, 18, 24, 215))
                d.text((10, 6), steps_label(steps), font=F_TILE, fill=(255, 255, 255))
                d.text((TW - 150, 9), f"success {succ * 100:.0f}%", font=F_SMALL, fill=(255, 190, 90))
                if not alive[i]:
                    d.text((10, TH - 34), f"dropped at {drop_t[i]:.1f} s", font=F_TILE, fill=(255, 120, 120))
                r, c = divmod(i, COLS)
                canvas[r * TH : (r + 1) * TH, c * TW : c * TW + TW] = np.asarray(img)[:, : TW]
            canvas[ROWS * TH :] = draw_curve(curve, [(s, v) for s, v, _, _ in picked], (t + 1) / envs[0].max_steps)
            w.append_data(canvas)
        for _ in range(FPS):  # hold the last frame for a second
            w.append_data(canvas)
    for e in envs:
        e.close()
    print("video:", a.out, "| drop times:", drop_t)


if __name__ == "__main__":
    main()
