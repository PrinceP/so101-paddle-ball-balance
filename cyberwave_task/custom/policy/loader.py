"""Loads this task's policy checkpoints as a plain torch module: observation (N, 19) -> action mean (N, 5).

Accepts both layouts of the same weights:
  * `ppo_v1`           keys `net.0.*`, `net.2.*`, `net.4.*`
  * `ppo_v1_rlmodule`  keys `_net.mlp.0.0.*`, `_net.mlp.1.0.*`, `_output_layer._net.0.*`
The action term clips the output to [-1, 1]; there is no tanh on the mean.
"""
from __future__ import annotations

import torch
import torch.nn as nn

_LAYERS = (
    ("net.0.", "_net.mlp.0.0.", 0),
    ("net.2.", "_net.mlp.1.0.", 2),
    ("net.4.", "_output_layer._net.0.", 4),
)


def build_policy(obs_dim: int = 19, act_dim: int = 5, hidden: int = 256) -> nn.Sequential:
    return nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, act_dim))


def load_policy(checkpoint_path, device: str = "cpu", **_) -> nn.Module:
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    sd = ckpt["policy"] if isinstance(ckpt, dict) and "policy" in ckpt else ckpt
    state = {}
    for a, b, i in _LAYERS:
        prefix = a if f"{a}weight" in sd else b
        state[f"{i}.weight"], state[f"{i}.bias"] = sd[f"{prefix}weight"], sd[f"{prefix}bias"]
    policy = build_policy(state["0.weight"].shape[1], state["4.weight"].shape[0], state["0.weight"].shape[0])
    policy.load_state_dict(state, strict=True)
    return policy.to(device).eval()
