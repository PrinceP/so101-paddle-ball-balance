"""Does a checkpoint's policy load into the model the Cyberwave task's rl_cfg.py declares?

    .venv-mjlab/bin/python scripts/check_checkpoint_fits_task.py export/task_export_v4 weights/ppo_v1/final_agent.pt

Builds the models with rlmodule from the exported rl_cfg.py (the cyberwave-rl runner
classes it imports are not public, so they are replaced by plain holders), loads the
checkpoint with strict key matching, and compares actions with the local policy class.
"""
import importlib, sys, types
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

tasks_dir, ckpt_path = Path(sys.argv[1]).resolve(), Path(sys.argv[2])


class Holder:
    def __init__(self, *a, **k):
        self.__dict__.update(k)


for name in ("runners", "runners.skrl", "runners.skrl.reinforcement_learning_cfg", "runners.skrl.skrl_cfg"):
    m = types.ModuleType(name)
    m.__getattr__ = lambda attr: Holder
    sys.modules[name] = m

sys.path.insert(0, str(tasks_dir))
pkg = next(p.name for p in tasks_dir.iterdir() if (p / "rl_cfg.py").exists())
model_cfg = importlib.import_module(f"{pkg}.rl_cfg").make_rl_cfg().model
print("task model config:", type(model_cfg).__name__)

from rlmodule.skrl.torch import build_model  # noqa: E402

obs_space = gym.spaces.Box(-np.inf, np.inf, (19,), np.float32)
act_space = gym.spaces.Box(-1, 1, (5,), np.float32)
models = {}
for role in ("policy", "value"):
    cfg = getattr(model_cfg, role)
    cfg.device = "cpu"
    cfg.network.input_states = obs_space
    if hasattr(cfg, "output_layer") and role == "policy":
        for attr in ("output_size", "action_space"):
            if hasattr(cfg.output_layer, attr):
                setattr(cfg.output_layer, attr, 5 if attr == "output_size" else act_space)
    models[role] = build_model(cfg)
ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
for role in ("policy", "value"):
    want = {k: tuple(v.shape) for k, v in models[role].state_dict().items()}
    have = {k: tuple(v.shape) for k, v in ckpt[role].items()}
    print(f"\n{role}: task model keys   {want}\n{role}: checkpoint keys   {have}\n{role}: identical keys and shapes: {want == have}")

# Convert: same tensors, renamed to the task model's parameter names.
RENAME = {"net.0.": "_net.mlp.0.0.", "net.2.": "_net.mlp.1.0.", "net.4.": "_output_layer._net.0.", "log_std": "_output_layer._log_std._log_parameter"}


def rename(sd):
    out = {}
    for k, v in sd.items():
        for old, new in RENAME.items():
            if k.startswith(old):
                out[new + k[len(old):]] = v
                break
    return out


if len(sys.argv) > 3:
    new = dict(ckpt)
    for role in ("policy", "value"):
        new[role] = rename(ckpt[role])
        models[role].load_state_dict(new[role], strict=True)   # raises if anything does not fit
    # same actions as the local policy network?
    local = torch.nn.Sequential(torch.nn.Linear(19, 256), torch.nn.Tanh(), torch.nn.Linear(256, 256), torch.nn.Tanh(), torch.nn.Linear(256, 5))
    local.load_state_dict({k[4:]: v for k, v in ckpt["policy"].items() if k.startswith("net.")})
    obs = torch.randn(4096, 19)
    with torch.no_grad():
        out = models["policy"].act({"states": obs}, role="policy")
        info = out[-1] if isinstance(out[-1], dict) else {}
        mean = info.get("mean_actions", info.get("mean"))
        if mean is None:
            raise SystemExit(f"cannot find the mean action in the model output: {[type(o) for o in out]} {list(info)}")
        diff = (mean - local(obs)).abs().max().item()
    print(f"\nconverted checkpoint loads strictly into the task model; max |mean action difference| on 4096 random observations: {diff:.2e}")
    torch.save(new, sys.argv[3])
    print("saved", sys.argv[3])
if len(sys.argv) > 4:
    print(models["policy"])
    print({k: (tuple(v.shape), float(v.abs().max())) for k, v in out[-1].items() if hasattr(v, "shape")}, [getattr(o, "shape", None) for o in out[:-1]])
    print("local", local(obs)[0], "\ntask ", mean[0])
