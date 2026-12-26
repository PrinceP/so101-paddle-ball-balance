"""Run the Cyberwave task package locally under mjlab and test the trained policy in it.

    .venv-mjlab/bin/python scripts/test_cyberwave_task.py <dir containing the task package> \
        [--checkpoint weights/ppo_v1/final_agent.pt] [--patch-specs]

--patch-specs replaces the package's ACTION_SPEC / OBSERVATION_SPEC in memory with
the custom-term specs in scripts/cyberwave_specs.py (for testing before the specs
are saved on the platform).
"""
from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

import torch

PKG = "cw_prince_patels_workspace_so101_paddle_ball_balance"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("tasks_dir", type=Path)
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--num-envs", type=int, default=64)
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--patch-specs", action="store_true")
    p.add_argument("--no-shove", action="store_true")
    a = p.parse_args()

    sys.path.insert(0, str(a.tasks_dir.resolve()))
    if a.patch_specs:
        sys.path.insert(0, str(Path(__file__).parent))
        import cyberwave_specs

        actions_mod = importlib.import_module(f"{PKG}.actions")
        obs_mod = importlib.import_module(f"{PKG}.observations")
        actions_mod.ACTION_SPEC = cyberwave_specs.ACTION_SPEC
        obs_mod.OBSERVATION_SPEC = cyberwave_specs.OBSERVATION_SPEC

    from mjlab.envs import ManagerBasedRlEnv

    env_cfg = importlib.import_module(f"{PKG}.env_cfg").make_env_cfg(num_envs=a.num_envs)
    if a.no_shove:
        env_cfg.events.pop("shove_ball")
    env = ManagerBasedRlEnv(env_cfg, device=a.device)
    obs, _ = env.reset()
    pol = obs["policy"] if isinstance(obs, dict) else obs
    print("obs shape", tuple(pol.shape), "| action dim", env.action_manager.total_action_dim, "| step dt", env.step_dt)

    def run(policy, label, steps=500):
        obs, _ = env.reset()
        alive = torch.ones(a.num_envs, dtype=torch.bool, device=env.device)
        first_len = torch.full((a.num_envs,), steps, device=env.device)
        finite = True
        for t in range(steps):
            o = obs["policy"] if isinstance(obs, dict) else obs
            finite &= bool(torch.isfinite(o).all())
            obs, rew, term, trunc, _ = env.step(policy(o))
            finite &= bool(torch.isfinite(rew).all())
            ended = term & alive
            first_len[ended] = t + 1
            alive &= ~term
            if t == steps - 2:
                survived = alive.clone()  # before the time-out reset at the last step
        print(
            f"{label}: first episode kept the ball {survived.float().mean() * 100:.1f}% of envs for {steps / 50:.0f} s | "
            f"mean time on paddle {first_len.float().mean() / 50:.2f} s | finite={finite}"
        )

    zero = lambda o: torch.zeros(a.num_envs, 5, device=env.device)
    run(zero, "hold still (zero action)")
    if a.checkpoint:
        from so101_balance.models import mlp

        ckpt = torch.load(a.checkpoint, map_location=env.device, weights_only=False)
        net = mlp(pol.shape[1], 5).to(env.device)
        net.load_state_dict({k[len("net."):]: v for k, v in ckpt["policy"].items() if k.startswith("net.")})
        net.eval()
        with torch.no_grad():
            run(lambda o: net(o.float()), f"policy {a.checkpoint}")
    env.close()


if __name__ == "__main__":
    main()
