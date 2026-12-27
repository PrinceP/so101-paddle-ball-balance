"""Managed-training adapter: PPO on this task's own mjlab environment.

The Cyberwave cloud node calls

    run_training(job=..., output_dir=..., on_progress=...)

This adapter is self-contained: it builds the env from env_cfg.make_env_cfg and
trains with a small PPO written in plain PyTorch, so it needs only mjlab and torch
on the node (not the cyberwave-rl runner, skrl or rlmodule).

It can also be run by hand from the folder that contains the task package:

    python -m <task_package>.training --total-steps 3e6 --num-envs 512 --out /tmp/run

Strategy `rl:ppo`; hyperparameters and their bounds are in training_options.json.
The checkpoint is a torch file: {"policy": {...}, "value": {...}, "meta": {...}},
two separate 2-layer tanh MLPs with a state-independent log-std, the same layout
as the locally trained `ppo_v1` checkpoint.

NOTE: the exact shapes of `job`, `on_progress` and the return value are not
publicly documented. The code accepts a dict or an object for `job`, tries the
common calling conventions for `on_progress`, and returns a dict that carries
the checkpoint path under several keys.
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn

STRATEGY = "rl:ppo"
PKG_DIR = Path(__file__).resolve().parent

DEFAULTS: dict[str, Any] = json.loads((PKG_DIR / "training_options.json").read_text())["strategies"][STRATEGY]["defaults"]


# --------------------------------------------------------------------------- helpers
def _task_module(name: str):
    """Import a sibling module whether this file was loaded as part of the task
    package or straight from its path."""
    if __package__:
        return importlib.import_module(f"{__package__}.{name}")
    parent = str(PKG_DIR.parent)
    if parent not in sys.path:
        sys.path.insert(0, parent)
    return importlib.import_module(f"{PKG_DIR.name}.{name}")


def _get(job: Any, key: str, default: Any = None) -> Any:
    if job is None:
        return default
    if isinstance(job, dict):
        value = job.get(key, default)
    else:
        value = getattr(job, key, default)
    return default if value is None else value


def _report(on_progress: Callable | None, sequence: int, phase: str, metrics: dict[str, Any], status: str = "running") -> None:
    """Report progress without ever letting a reporting problem stop training."""
    if on_progress is None:
        return
    clean = {k: (float(v) if isinstance(v, (int, float, np.floating)) and math.isfinite(float(v)) else None) for k, v in metrics.items()}
    payload = {"sequence": sequence, "phase": phase, "status": status, "metrics": clean}
    for call in (
        lambda: on_progress(**payload),
        lambda: on_progress(payload),
        lambda: on_progress(phase, clean),
    ):
        try:
            call()
            return
        except TypeError:
            continue
        except Exception as exc:  # noqa: BLE001
            print(f"[training] progress report failed: {type(exc).__name__}: {exc}", flush=True)
            return


def mlp(inp: int, out: int, hidden: tuple[int, ...] = (256, 256), out_gain: float = 1.0) -> nn.Sequential:
    mods, d = [], inp
    for h in hidden:
        lin = nn.Linear(d, h)
        nn.init.orthogonal_(lin.weight, math.sqrt(2))
        nn.init.zeros_(lin.bias)
        mods += [lin, nn.Tanh()]
        d = h
    last = nn.Linear(d, out)
    nn.init.orthogonal_(last.weight, out_gain)
    nn.init.zeros_(last.bias)
    return nn.Sequential(*mods, last)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: tuple[int, ...], init_std: float):
        super().__init__()
        self.actor = mlp(obs_dim, act_dim, hidden, out_gain=0.01)  # near-zero first actions
        self.critic = mlp(obs_dim, 1, hidden)
        self.log_std = nn.Parameter(torch.full((act_dim,), math.log(init_std)))

    def dist(self, obs):
        return torch.distributions.Normal(self.actor(obs), self.log_std.clamp(-5.0, 1.0).exp())

    def value(self, obs):
        return self.critic(obs).squeeze(-1)

    def checkpoint(self, meta: dict[str, Any]) -> dict[str, Any]:
        policy = {f"net.{k}": v.detach().cpu() for k, v in self.actor.state_dict().items()}
        policy["log_std"] = self.log_std.detach().cpu()
        value = {f"net.{k}": v.detach().cpu() for k, v in self.critic.state_dict().items()}
        return {"policy": policy, "value": value, "meta": meta}


def _policy_obs(obs) -> torch.Tensor:
    return (obs["policy"] if isinstance(obs, dict) else obs).float()


@torch.no_grad()
def evaluate(env, ac: ActorCritic, episodes: int) -> dict[str, float]:
    """Deterministic policy. An episode succeeds when it reaches the time limit
    without the ball leaving the blade."""
    n = env.num_envs
    obs = _policy_obs(env.reset()[0])
    done_eps, success, lengths = 0, 0, []
    length = torch.zeros(n, device=env.device)
    while done_eps < episodes:
        obs, _, term, trunc, _ = env.step(ac.actor(obs))
        obs = _policy_obs(obs)
        length += 1
        ended = term | trunc
        if ended.any():
            done_eps += int(ended.sum())
            success += int((trunc & ~term).sum())
            lengths += length[ended].tolist()
            length[ended] = 0
    return {
        "eval_episodes": float(done_eps),
        "eval_success_rate": success / max(done_eps, 1),
        "eval_mean_episode_s": float(np.mean(lengths)) * float(env.step_dt),
    }


# --------------------------------------------------------------------------- entry point
def run_training(job: Any = None, output_dir: str | Path | None = None, on_progress: Callable | None = None, **_: Any) -> dict[str, Any]:
    cfg = dict(DEFAULTS)
    cfg.update(_get(job, "strategy_config", {}) or {})
    seeds = list(_get(job, "train_seeds", []) or []) or [int(cfg["seed"])]
    seed = int(seeds[0])
    overrides = _get(job, "task_params_overrides", {}) or {}

    out = Path(output_dir or "training_output")
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    num_envs = int(cfg["num_envs"] if device != "cpu" else min(int(cfg["num_envs"]), int(cfg["num_envs_cpu"])))
    torch.manual_seed(seed)
    np.random.seed(seed)

    from mjlab.envs import ManagerBasedRlEnv

    params_mod = _task_module("params")
    env_cfg = _task_module("env_cfg").make_env_cfg(params=params_mod.load_params(overrides=overrides) if overrides else None, num_envs=num_envs)
    env_cfg.seed = seed
    env = ManagerBasedRlEnv(env_cfg, device=device)

    obs = _policy_obs(env.reset()[0])
    obs_dim, act_dim = obs.shape[1], env.action_manager.total_action_dim
    hidden = tuple(int(h) for h in cfg["hidden_sizes"])
    ac = ActorCritic(obs_dim, act_dim, hidden, float(cfg["init_std"])).to(device)
    opt = torch.optim.Adam(ac.parameters(), lr=float(cfg["learning_rate"]), eps=1e-5)

    T = int(cfg["rollout_steps"])
    total = int(cfg["total_steps"])
    iters = max(total // (T * num_envs), 1)
    gamma, lam, rscale = float(cfg["gamma"]), float(cfg["gae_lambda"]), float(cfg["reward_scale"])
    epochs, minibatches, clip = int(cfg["epochs"]), int(cfg["minibatches"]), float(cfg["clip"])
    target_kl = float(cfg["target_kl"])
    meta = {
        "strategy": STRATEGY, "config": cfg, "seed": seed, "observation_dim": obs_dim, "action_dim": act_dim,
        "hidden_sizes": list(hidden), "activation": "tanh", "control_dt": float(env.step_dt), "device": device, "num_envs": num_envs,
    }
    print(f"[training] {STRATEGY} | device {device} | {num_envs} envs x {T} steps x {iters} iterations = {iters * T * num_envs / 1e6:.2f}M steps", flush=True)
    _report(on_progress, 0, "setup", {"total_steps": iters * T * num_envs, "num_envs": num_envs})

    B_obs = torch.zeros(T, num_envs, obs_dim, device=device)
    B_act = torch.zeros(T, num_envs, act_dim, device=device)
    B_logp = torch.zeros(T, num_envs, device=device)
    B_val = torch.zeros(T, num_envs, device=device)
    B_rew = torch.zeros(T, num_envs, device=device)
    B_term = torch.zeros(T, num_envs, device=device)
    B_done = torch.zeros(T, num_envs, device=device)

    ep_len = torch.zeros(num_envs, device=device)
    ep_ret = torch.zeros(num_envs, device=device)
    recent: list[tuple[float, float, float]] = []  # (success, length_s, return)
    t0, steps, sequence, best = time.time(), 0, 0, -1.0
    ckpt_path = out / "checkpoint.pt"

    for it in range(1, iters + 1):
        for g in opt.param_groups:  # linear decay
            g["lr"] = float(cfg["learning_rate"]) * (1 - 0.95 * (it - 1) / iters)

        # 1. rollout
        with torch.no_grad():
            for t in range(T):
                d = ac.dist(obs)
                act = d.sample()
                B_obs[t], B_act[t], B_logp[t], B_val[t] = obs, act, d.log_prob(act).sum(-1), ac.value(obs)
                nobs, rew, term, trunc, _ = env.step(act)
                obs = _policy_obs(nobs)
                B_rew[t], B_term[t], B_done[t] = rew * rscale, term.float(), (term | trunc).float()
                ep_len += 1
                ep_ret += rew
                ended = term | trunc
                if ended.any():
                    ok = (trunc & ~term)[ended].float().tolist()
                    ln = (ep_len[ended] * float(env.step_dt)).tolist()
                    rt = ep_ret[ended].tolist()
                    recent += list(zip(ok, ln, rt))
                    recent = recent[-500:]
                    ep_len[ended] = 0
                    ep_ret[ended] = 0
            last_val = ac.value(obs)

            # 2. GAE. After a drop the next value is 0; at the time limit the next
            #    observation already belongs to the new episode, so it is cut too.
            adv = torch.zeros_like(B_rew)
            gae = torch.zeros(num_envs, device=device)
            for t in reversed(range(T)):
                v_next = last_val if t == T - 1 else B_val[t + 1]
                not_done = 1.0 - B_done[t]
                delta = B_rew[t] + gamma * v_next * not_done - B_val[t]
                gae = delta + gamma * lam * not_done * gae
                adv[t] = gae
            ret = adv + B_val
        steps += T * num_envs

        # 3. PPO update
        f_obs, f_act = B_obs.reshape(-1, obs_dim), B_act.reshape(-1, act_dim)
        f_logp, f_adv, f_ret = B_logp.reshape(-1), adv.reshape(-1), ret.reshape(-1)
        n = f_obs.shape[0]
        mb = n // minibatches
        kl_mean = 0.0
        for _epoch in range(epochs):
            perm = torch.randperm(n, device=device)
            kls = []
            for i in range(minibatches):
                idx = perm[i * mb : (i + 1) * mb]
                d = ac.dist(f_obs[idx])
                logp = d.log_prob(f_act[idx]).sum(-1)
                log_ratio = logp - f_logp[idx]
                ratio = log_ratio.exp()
                a = f_adv[idx]
                a = (a - a.mean()) / (a.std() + 1e-8)
                pg = -torch.min(ratio * a, ratio.clamp(1 - clip, 1 + clip) * a).mean()
                vf = 0.5 * (ac.value(f_obs[idx]) - f_ret[idx]).pow(2).mean()
                opt.zero_grad(set_to_none=True)
                (pg + 0.5 * vf).backward()
                nn.utils.clip_grad_norm_(ac.parameters(), 0.5)
                opt.step()
                kls.append(float(((ratio - 1) - log_ratio).mean()))
            kl_mean = float(np.mean(kls))
            if kl_mean > target_kl:
                break

        # 4. progress and checkpoints
        if it % max(iters // 40, 1) == 0 or it == iters:
            sequence += 1
            m = {
                "steps": steps, "iteration": it, "iterations": iters, "steps_per_second": steps / (time.time() - t0),
                "policy_std": float(ac.log_std.exp().mean()), "kl": kl_mean,
            }
            if recent:
                r = np.array(recent)
                m.update(train_success_rate=float(r[:, 0].mean()), train_mean_episode_s=float(r[:, 1].mean()), train_mean_return=float(r[:, 2].mean()))
                if len(recent) >= 100 and m["train_success_rate"] >= best:
                    best = m["train_success_rate"]
                    torch.save(ac.checkpoint({**meta, "steps": steps}), ckpt_path)
            print("[training] " + " | ".join(f"{k} {v:.4g}" for k, v in m.items()), flush=True)
            _report(on_progress, sequence, "training", m)

    if not ckpt_path.exists():
        torch.save(ac.checkpoint({**meta, "steps": steps}), ckpt_path)
    final_path = out / "final.pt"
    torch.save(ac.checkpoint({**meta, "steps": steps}), final_path)

    # 5. evaluation of the saved (best) checkpoint
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    ac.actor.load_state_dict({k[len("net."):]: v for k, v in state["policy"].items() if k.startswith("net.")})
    metrics = evaluate(env, ac, int(cfg["eval_episodes"]))
    metrics.update(steps=float(steps), train_seconds=time.time() - t0, train_success_rate=float(best))
    print("[training] evaluation: " + " | ".join(f"{k} {v:.4g}" for k, v in metrics.items()), flush=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    _report(on_progress, sequence + 1, "evaluation", metrics, status="completed")
    env.close()

    path = str(ckpt_path)
    return {
        "checkpoint_path": path, "checkpoint": path, "path": path, "file": path,
        "final_checkpoint_path": str(final_path),
        "metrics": metrics, "checkpoint_format": "torch-state-dict", "metadata": meta,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="training_output")
    p.add_argument("--seed", type=int, default=None)
    for key, value in DEFAULTS.items():
        if isinstance(value, (int, float)) and key != "seed":
            p.add_argument(f"--{key.replace('_', '-')}", type=float, default=None)
    a = p.parse_args()
    config = {}
    for key, value in DEFAULTS.items():
        v = getattr(a, key, None)
        if v is not None and key != "seed":
            config[key] = int(v) if isinstance(value, int) else float(v)
    job = {"strategy_key": STRATEGY, "strategy_config": config, "train_seeds": [a.seed] if a.seed is not None else []}
    result = run_training(job=job, output_dir=a.out, on_progress=None)
    print(json.dumps({k: v for k, v in result.items() if k in ("checkpoint_path", "metrics")}, indent=1))


if __name__ == "__main__":
    main()
