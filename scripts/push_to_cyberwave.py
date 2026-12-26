"""Push the task code and specs in cyberwave_task/ to the Cyberwave RL task.

    uv run python scripts/push_to_cyberwave.py            # source files + specs + regenerate
    uv run python scripts/push_to_cyberwave.py --checkpoint weights/ppo_v1/final_agent.pt

Writes to the task named in scripts/cw.py. Reads CYBERWAVE_API_KEY from .env.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cyberwave_specs
from cw import ROOT, TASK, clients

SRC = ROOT / "cyberwave_task"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--checkpoint-name", default="ppo_v1")
    a = p.parse_args()
    _, rl = clients()

    for f in sorted(SRC.rglob("*")):
        if f.is_file() and f.suffix in (".py", ".md", ".json") and "__pycache__" not in f.parts:
            rel = f.relative_to(SRC).as_posix()
            rl.upsert_source_file(TASK, rel, f.read_text())
            print("uploaded", rel)

    rl.set_action_spec(TASK, cyberwave_specs.ACTION_SPEC)
    rl.set_observation_spec(TASK, cyberwave_specs.OBSERVATION_SPEC)
    rl._put(f"/api/v1/rl-tasks/{TASK}", json={"task_spec": cyberwave_specs.TASK_SPEC})
    print("specs saved")
    rl.regenerate_scene_cfg(TASK)
    t = rl._get(f"/api/v1/rl-tasks/{TASK}")
    print({k: t[k] for k in ("has_scene_cfg", "has_env_entrypoint", "has_rl_entrypoint", "source_file_count")})

    if a.checkpoint:
        c = rl.upload_checkpoint(
            TASK, a.checkpoint, name=a.checkpoint_name,
            description=(
                "skrl PPO, 15M steps, trained locally in plain MuJoCo on the exported scene. "
                "100% success on 200 held-out episodes; 64/64 envs for 10 s in this task under mjlab. "
                "Separate actor/critic 2x256 tanh MLPs (not the shared-trunk rl_cfg model)."
            ),
            metadata={"checkpoint_format": "skrl", "skrl_version": "2.1.2", "observation_dim": 19, "action_dim": 5},
        )
        print("checkpoint", c.get("uuid"), c.get("name"))


if __name__ == "__main__":
    main()
