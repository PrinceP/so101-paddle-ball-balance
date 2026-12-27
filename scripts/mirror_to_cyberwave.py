"""Replay the trained policy in local MuJoCo and mirror it onto the Cyberwave twins.

    uv run python scripts/mirror_to_cyberwave.py runs/ppo_v1/final_agent.pt --seconds 20

Uses the SDK's free "playground" mode: joint
targets drive the digital twin only, no hardware and no cloud MuJoCo instance.
(Do not switch the mode to "simulation"/"mujoco": that starts a billable instance.)

Reads CYBERWAVE_API_KEY and CYBERWAVE_API_BASE_URL from .env.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
from dotenv import load_dotenv

from so101_balance.env import PaddleBalanceEnv

ROOT = Path(__file__).resolve().parents[1]
ENVIRONMENT_UUID = "2aa2bbab-04e8-4582-9b04-57572b289f60"
ARM_TWIN_UUID = "a0f9c958-5f56-4ed9-ac75-a2e7d0bd2636"
BALL_TWIN_UUID = "e181ac5b-8475-4c7b-9789-918da1b56431"
JOINTS = ["_1", "_2", "_3", "_4", "_5", "_6"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--seconds", type=float, default=20.0)
    p.add_argument("--rate", type=float, default=10.0, help="twin updates per second")
    p.add_argument("--ball", action="store_true", help="also publish the ball twin's pose")
    p.add_argument("--restore-zero", action="store_true", help="send the twin back to the all-zero pose at the end")
    p.add_argument("--mode", default="playground", choices=["playground", "live"],
                   help="playground: free kinematic runtime; live: publish as teleoperation data (shown by the dashboard's Live view). Never starts a simulation.")
    p.add_argument("--dry-run", action="store_true", help="run the sim and print what would be sent")
    a = p.parse_args()

    sys.path.insert(0, str(Path(__file__).parent))
    from evaluate import load_policy

    args_file = a.checkpoint.parent / "args.json"
    kw = json.loads(args_file.read_text())["env_kwargs"]
    env = PaddleBalanceEnv(light=True, **kw)
    act = load_policy(a.checkpoint, env)

    arm = ball = None
    if not a.dry_run:
        from cw import clients

        cw, _ = clients()
        cw.affect(a.mode, environment_id=ENVIRONMENT_UUID)
        arm = cw.twin(twin_id=ARM_TWIN_UUID)
        ball = cw.twin(twin_id=BALL_TWIN_UUID) if a.ball else None

    every = max(int(round(50 / a.rate)), 1)
    obs, _ = env.reset(seed=0)
    for step in range(int(a.seconds * 50)):
        t0 = time.perf_counter()
        obs, _, term, trunc, _ = env.step(act(obs))
        if step % every == 0:
            q = env.current_joint_positions()
            joints = {name: float(v) for name, v in zip(JOINTS, q)}
            if a.dry_run:
                print(step, {k: round(v, 3) for k, v in joints.items()})
            else:
                arm.joints.set(joints)  # radians
                if ball is not None:
                    pos = env.data.xpos[env._ball_body]
                    ball.pose.set([float(pos[0]), float(pos[1]), float(pos[2]), 0.0, 0.0, 0.0])
        if term or trunc:
            obs, _ = env.reset()
        time.sleep(max(0.0, 0.02 - (time.perf_counter() - t0)))  # real time
    if arm is not None and a.restore_zero:
        arm.joints.set({name: 0.0 for name in JOINTS})
        time.sleep(1.0)
        print("arm twin returned to its zero pose")
    print("done")


if __name__ == "__main__":
    main()
