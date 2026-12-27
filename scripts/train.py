"""Train the balance controller with skrl PPO on parallel CPU MuJoCo envs.

    uv run python scripts/train.py --name ppo_v1
    uv run tensorboard --logdir runs

Writes runs/<name>/ (TensorBoard logs, checkpoints/best_agent.pt, final_agent.pt, args.json).
Hyperparameters follow the recipe of zecice/so101-pingpong-balance.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from skrl.agents.torch.base import ExperimentCfg
from skrl.agents.torch.ppo import PPO, PPO_CFG
from skrl.memories.torch import RandomMemory
from skrl.resources.preprocessors.torch import RunningStandardScaler
from skrl.trainers.torch.sequential import SequentialTrainer, SequentialTrainerCfg

from so101_balance.models import Policy, Value
from so101_balance.vec_env import SkrlVecEnv, VecPaddleEnv

RUNS = Path(__file__).resolve().parents[1] / "runs"


class Progress(SkrlVecEnv):
    """Prints one status line every `every` env steps."""

    def __init__(self, env, total, every=200_000):
        super().__init__(env)
        self._total, self._every, self._next, self._t0 = total, every, every, time.time()

    def step(self, actions):
        out = super().step(actions)
        n = self._env.total_steps
        if n >= self._next:
            self._next += self._every
            ep = out[4].get("episode", {})
            el = time.time() - self._t0
            print(
                f"{n / 1e6:5.2f}M/{self._total / 1e6:.1f}M steps | {n / el:6.0f} steps/s | eta {(self._total - n) / (n / el) / 60:4.1f} min | "
                + " ".join(f"{k} {float(v):.2f}" for k, v in ep.items()),
                flush=True,
            )
        return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="ppo_dev")
    p.add_argument("--total-steps", type=float, default=6e6, help="total env steps over all envs")
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--envs-per-worker", type=int, default=6)
    p.add_argument("--rollout", type=int, default=64, help="steps per env per update")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--mini-batches", type=int, default=4)
    p.add_argument("--torch-threads", type=int, default=4)
    p.add_argument("--reward-scale", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--checkpoint-every", type=float, default=None, help="env steps between checkpoints (default: 10 per run)")
    # environment
    p.add_argument("--no-domain-rand", action="store_true")
    p.add_argument("--servo-rand", action="store_true")
    p.add_argument("--max-latency", type=int, default=0)
    p.add_argument("--min-latency", type=int, default=0)
    p.add_argument("--start-joint-noise", type=float, default=0.03)
    p.add_argument("--action-scale", type=float, default=0.025, help="rad per control step at full action")
    p.add_argument("--action-rate-penalty", type=float, default=0.01)
    p.add_argument("--action-penalty", type=float, default=0.0, help="weight on the squared action, for a quiet arm")
    p.add_argument("--home", default="bent", choices=["bent", "zero"])
    p.add_argument("--act-hist", type=int, default=1)
    p.add_argument("--push-interval", type=float, default=2.5, help="seconds between ball shoves, 0 = none")
    p.add_argument("--push-speed", type=float, default=0.10)
    p.add_argument("--home-penalty", type=float, default=0.1)
    a = p.parse_args()

    torch.manual_seed(a.seed)
    torch.set_num_threads(a.torch_threads)
    env_kwargs = dict(
        domain_rand=not a.no_domain_rand, servo_rand=a.servo_rand, max_latency=a.max_latency, min_latency=a.min_latency, home=a.home, start_joint_noise=a.start_joint_noise, action_scale=a.action_scale, action_rate_penalty=a.action_rate_penalty, action_penalty=a.action_penalty, act_hist=a.act_hist,
        push_interval_s=a.push_interval, push_speed=a.push_speed, home_penalty=a.home_penalty,
    )
    run_dir = RUNS / a.name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "args.json").write_text(json.dumps({**vars(a), "env_kwargs": env_kwargs}, indent=1))

    vec = VecPaddleEnv(a.workers, a.envs_per_worker, seed=a.seed * 1000, **env_kwargs)
    total = int(a.total_steps)
    env = Progress(vec, total)
    n, dev = env.num_envs, env.device
    timesteps = total // n
    updates = max(timesteps // a.rollout, 1)

    models = {
        "policy": Policy(env.observation_space, env.action_space, dev),
        "value": Value(env.observation_space, env.action_space, dev),
    }
    cfg = PPO_CFG(
        rollouts=a.rollout,
        learning_epochs=a.epochs,
        mini_batches=a.mini_batches,
        discount_factor=0.99,
        gae_lambda=0.95,
        learning_rate=a.lr,
        learning_rate_scheduler=torch.optim.lr_scheduler.LinearLR,
        learning_rate_scheduler_kwargs={"start_factor": 1.0, "end_factor": 0.05, "total_iters": updates},
        value_preprocessor=RunningStandardScaler,
        value_preprocessor_kwargs={"size": 1, "device": dev},
        grad_norm_clip=0.5,
        ratio_clip=0.2,
        entropy_loss_scale=0.0,
        value_loss_scale=0.5,
        kl_threshold=0.03,
        time_limit_bootstrap=True,
        rewards_shaper=lambda r, *args, **kw: r * a.reward_scale,
        experiment=ExperimentCfg(
            directory=str(RUNS), experiment_name=a.name,
            write_interval=a.rollout * 4, checkpoint_interval=max(int(a.checkpoint_every) // n, 1) if a.checkpoint_every else max(timesteps // 10, a.rollout),
        ),
    )
    agent = PPO(
        models=models,
        memory=RandomMemory(memory_size=a.rollout, num_envs=n, device=dev),
        observation_space=env.observation_space,
        action_space=env.action_space,
        device=dev,
        cfg=cfg,
    )
    trainer = SequentialTrainer(
        env=env, agents=agent,
        cfg=SequentialTrainerCfg(timesteps=timesteps, headless=True, disable_progressbar=True, environment_info="episode"),
    )
    t0 = time.time()
    trainer.train()
    agent.save(str(run_dir / "final_agent.pt"))
    r = vec.recent
    print(
        f"done: {vec.total_steps / 1e6:.2f}M steps in {(time.time() - t0) / 60:.1f} min | last {len(r)} training episodes: "
        f"success {sum(e['success'] for e in r) / max(len(r), 1):.2f} | saved {run_dir / 'final_agent.pt'}"
    )


if __name__ == "__main__":
    main()
