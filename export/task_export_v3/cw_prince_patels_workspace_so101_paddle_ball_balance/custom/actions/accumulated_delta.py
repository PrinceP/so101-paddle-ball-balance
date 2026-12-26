"""Joint position-delta action that accumulates into a held target.

    target <- clip(target + clip(action, -1, 1) * scale, joint limits)

The target is anchored to the measured joint positions at the first step after
a reset. Unlike `target = q_now + delta`, a zero action holds the pose: the arm
does not creep downwards under gravity by the servo's steady-state error.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from mjlab.envs.mdp.actions.actions import BaseAction, BaseActionCfg
from mjlab.actuator.actuator import TransmissionType


@dataclass(kw_only=True)
class AccumulatedDeltaPositionActionCfg(BaseActionCfg):
    preserve_order: bool = True

    def __post_init__(self):
        self.transmission_type = TransmissionType.JOINT

    def build(self, env):
        return AccumulatedDeltaPositionAction(self, env)


class AccumulatedDeltaPositionAction(BaseAction):
    def __init__(self, cfg: AccumulatedDeltaPositionActionCfg, env):
        super().__init__(cfg=cfg, env=env)
        self._target = self._entity.data.default_joint_pos[:, self._target_ids].clone()
        self._needs_anchor = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        limits = self._entity.data.joint_pos_limits[:, self._target_ids]
        self._lo, self._hi = limits[..., 0], limits[..., 1]

    def process_actions(self, actions: torch.Tensor):
        self._raw_actions[:] = actions
        if self._needs_anchor.any():
            ids = self._needs_anchor.nonzero(as_tuple=False).squeeze(-1)
            self._target[ids] = self._entity.data.joint_pos[ids][:, self._target_ids]
            self._needs_anchor[ids] = False
        delta = torch.clamp(self._raw_actions, -1.0, 1.0) * self._scale
        self._target = torch.clamp(self._target + delta, self._lo, self._hi)
        self._processed_actions = self._target

    def apply_actions(self) -> None:
        self._entity.set_joint_position_target(self._target, joint_ids=self._target_ids)

    def reset(self, env_ids=None) -> None:
        super().reset(env_ids)
        if env_ids is None:
            env_ids = slice(None)
        self._needs_anchor[env_ids] = True
