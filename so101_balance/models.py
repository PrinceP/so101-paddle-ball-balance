"""Actor and critic for skrl PPO: separate 2x256 tanh MLPs, state-independent log-std."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from skrl.models.torch import DeterministicMixin, GaussianMixin, Model


def mlp(inp: int, out: int, hidden: int = 256, layers: int = 2, out_gain: float = 1.0) -> nn.Sequential:
    mods, d = [], inp
    for _ in range(layers):
        lin = nn.Linear(d, hidden)
        nn.init.orthogonal_(lin.weight, np.sqrt(2)); nn.init.zeros_(lin.bias)
        mods += [lin, nn.Tanh()]
        d = hidden
    last = nn.Linear(d, out)
    nn.init.orthogonal_(last.weight, out_gain); nn.init.zeros_(last.bias)
    return nn.Sequential(*mods, last)


class Policy(GaussianMixin, Model):
    def __init__(self, observation_space, action_space, device, init_std: float = 0.5):
        Model.__init__(self, observation_space=observation_space, action_space=action_space, device=device)
        GaussianMixin.__init__(self, clip_actions=False, clip_log_std=True, min_log_std=-5.0, max_log_std=1.0)
        obs_dim, act_dim = observation_space.shape[0], action_space.shape[0]
        self.net = mlp(obs_dim, act_dim, out_gain=0.01)  # near-zero first actions
        self.log_std = nn.Parameter(torch.full((act_dim,), float(np.log(init_std))))

    def compute(self, inputs, role=""):
        return self.net(inputs["observations"]), {"log_std": self.log_std}


class Value(DeterministicMixin, Model):
    def __init__(self, observation_space, action_space, device):
        Model.__init__(self, observation_space=observation_space, action_space=action_space, device=device)
        DeterministicMixin.__init__(self)
        self.net = mlp(observation_space.shape[0], 1)

    def compute(self, inputs, role=""):
        return self.net(inputs["observations"]), {}
