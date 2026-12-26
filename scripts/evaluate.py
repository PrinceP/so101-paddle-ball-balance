"""Evaluate a trained checkpoint on held-out seeds and optionally record a video.

    uv run python scripts/evaluate.py runs/ppo_v1/final_agent.pt --episodes 100
    uv run python scripts/evaluate.py runs/ppo_v1/final_agent.pt --video demo.mp4 --video-episodes 2

The policy acts deterministically (mean action). Environment settings default to the
ones the checkpoint was trained with (runs/<name>/args.json); flags override them.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from so101_balance.env import PaddleBalanceEnv
from so101_balance.models import Policy


def load_policy(path: Path, env):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    policy = Policy(env.observation_space, env.action_space, "cpu")
    policy.load_state_dict(ckpt["policy"])
    policy.eval()

    @torch.no_grad()
    def act(obs):
        return policy.net(torch.as_tensor(obs).unsqueeze(0))[0].numpy()

    return act


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--seed", type=int, default=100_000, help="first eval seed (training uses seeds < 1000)")
    p.add_argument("--push-interval", type=float, default=None)
    p.add_argument("--push-speed", type=float, default=None)
    p.add_argument("--video", type=Path, default=None)
    p.add_argument("--video-episodes", type=int, default=2)
    a = p.parse_args()

    args_file = a.checkpoint.parent / "args.json"
    if not args_file.exists():
        args_file = a.checkpoint.parent.parent / "args.json"
    kw = json.loads(args_file.read_text())["env_kwargs"]
    if a.push_interval is not None:
        kw["push_interval_s"] = a.push_interval
    if a.push_speed is not None:
        kw["push_speed"] = a.push_speed
    print("env settings:", kw)

    env = PaddleBalanceEnv(light=True, **kw)
    act = load_policy(a.checkpoint, env)
    lengths, succ, dists = [], [], []
    for ep in range(a.episodes):
        obs, _ = env.reset(seed=a.seed + ep)
        n, d = 0, []
        while True:
            obs, _, term, trunc, info = env.step(act(obs))
            n += 1
            d.append(info["dist"])
            if term or trunc:
                break
        lengths.append(n)
        succ.append(info["is_success"])
        dists.append(np.mean(d))
    lengths = np.array(lengths)
    print(
        f"{a.episodes} held-out episodes: success {np.mean(succ) * 100:.1f}% "
        f"(ball still on the paddle and within {env.success_radius * 100:.0f} cm of centre after {env.max_steps / 50:.0f} s) | "
        f"dropped {np.mean(lengths < env.max_steps) * 100:.1f}% | mean time on paddle {lengths.mean() / 50:.2f} s | "
        f"mean distance from centre {np.mean(dists) * 100:.2f} cm"
    )

    if a.video:
        import imageio

        venv = PaddleBalanceEnv(render_mode="rgb_array", **kw)
        act = load_policy(a.checkpoint, venv)
        with imageio.get_writer(a.video, fps=50, macro_block_size=1) as w:
            for ep in range(a.video_episodes):
                obs, _ = venv.reset(seed=a.seed + 10_000 + ep)
                w.append_data(venv.render())
                while True:
                    obs, _, term, trunc, _ = venv.step(act(obs))
                    w.append_data(venv.render())
                    if term or trunc:
                        break
        venv.close()
        print("video:", a.video)


if __name__ == "__main__":
    main()
