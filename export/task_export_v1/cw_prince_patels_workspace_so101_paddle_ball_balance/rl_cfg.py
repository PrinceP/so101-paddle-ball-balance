"""Generated RL config.

Produced by Cyberwave export. Regenerated from the RL Config tab on
every export until you edit it; an edited copy is yours and ships
unchanged.
"""
from __future__ import annotations

from typing import Any

import torch.nn as nn

from rlmodule.skrl.torch import RLModelCfg, SharedRLModelCfg
from rlmodule.skrl.torch.network import MlpCfg
from rlmodule.skrl.torch.output_layer import (
    DeterministicLayerCfg,
    GaussianLayerCfg,
    ParameterLogStdCfg,
)
from runners.skrl.reinforcement_learning_cfg import ReinforcementLearningCfg
from runners.skrl.skrl_cfg import (
    AgentCfg,
    ExperimentCfg,
    MemoryCfg,
    TrainerCfg,
    PPOCfg,
)


def make_rl_cfg() -> ReinforcementLearningCfg:
    """Construct the RL config for this task."""
    experiment = ExperimentCfg(
        directory='',
        experiment_name='',
        write_interval=2000,
        checkpoint_interval=20000,
        store_separately=False,
        wandb=False,
    )

    model = SharedRLModelCfg(
        network=MlpCfg(
            hidden_units=[
                256,
                256,
            ],
            activation=nn.Tanh,
            layer_norm=False,
            layer_norm_position='pre',
        ),
        policy_output_layer=GaussianLayerCfg(
            log_std=ParameterLogStdCfg(
                min_log_std=-20.0,
                max_log_std=2.0,
                initial_log_std=-0.69,
            ),
        ),
        value_output_layer=DeterministicLayerCfg(),
    )

    algorithm = PPOCfg(
        clip_predicted_values=True,
        discount_factor=0.99,
        entropy_loss_scale=0.0,
        grad_norm_clip=0.5,
        kl_threshold=0.03,
        lambda_=0.95,
        learning_epochs=8,
        learning_rate=0.0003,
        mini_batches=4,
        ratio_clip=0.2,
        rollouts=64,
        value_clip=0.2,
        value_loss_scale=0.5,
        state_preprocessor=None,
        value_preprocessor=None,
        experiment=experiment,
    )

    memory = MemoryCfg()
    trainer = TrainerCfg(timesteps=200000)
    agent = AgentCfg(rl_algorithm=algorithm, memory=memory, trainer=trainer)

    return ReinforcementLearningCfg(
        seed=42,
        model=model,
        agent=agent,
    )


__all__ = ["make_rl_cfg"]
