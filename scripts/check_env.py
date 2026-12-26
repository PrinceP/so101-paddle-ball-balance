"""Sanity checks to run before any training.

- Gymnasium API conformance.
- The arm holds its home pose under gravity with the fixed servo gains.
- Observations and rewards stay finite.
- Baselines: how long do a hold-still policy and a random policy keep the ball?
- Raw simulation speed.
"""
import time

import numpy as np
from gymnasium.utils.env_checker import check_env

from so101_balance import scene
from so101_balance.env import PaddleBalanceEnv

TRAIN_KW = dict(domain_rand=True, push_interval_s=2.5)


def rollout(env, policy, episodes, seed):
    lengths, succ, finite = [], [], True
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        n = 0
        while True:
            obs, r, term, trunc, info = env.step(policy(obs))
            finite &= bool(np.all(np.isfinite(obs)) and np.isfinite(r))
            n += 1
            if term or trunc:
                break
        lengths.append(n)
        succ.append(info["is_success"])
    return np.array(lengths), np.mean(succ), finite


def main():
    check_env(PaddleBalanceEnv(), skip_render_check=True)
    print("gymnasium check_env: OK")

    env = PaddleBalanceEnv(ball_start_radius=0, ball_start_speed=0)
    env.reset(seed=0)
    for _ in range(150):
        env.step(np.zeros(5))
    err = env.data.qpos[env._q_adr] - env._q_target
    tilt = np.degrees(np.arccos(np.clip(env.blade_frame()[3][2], -1, 1)))
    print(f"hold 3 s at home: max joint error {np.abs(err).max():.4f} rad, paddle tilt {tilt:.2f} deg")
    print(f"  actuator force {np.round(env.data.actuator_force, 2)} (limit +/-{scene.SERVO_FORCE})")

    env = PaddleBalanceEnv(light=True, **TRAIN_KW)
    rng = np.random.default_rng(0)
    for name, policy in [
        ("hold still (zero action)", lambda o: np.zeros(5, np.float32)),
        ("random actions", lambda o: rng.uniform(-1, 1, 5).astype(np.float32)),
    ]:
        lengths, succ, finite = rollout(env, policy, 50, seed=1000)
        print(f"{name}: mean {lengths.mean() / 50:.1f} s of {env.max_steps / 50:.0f} s, success {succ * 100:.0f}%, finite={finite}")

    env.reset(seed=0)
    t0, n = time.perf_counter(), 0
    while n < 5000:
        _, _, term, trunc, _ = env.step(np.zeros(5))
        n += 1
        if term or trunc:
            env.reset()
    print(f"speed: {n / (time.perf_counter() - t0):,.0f} control steps/s in one process (light model)")


if __name__ == "__main__":
    main()
