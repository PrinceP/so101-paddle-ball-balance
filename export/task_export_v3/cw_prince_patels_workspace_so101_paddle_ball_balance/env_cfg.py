"""SO101 paddle ball balance: mjlab environment config.

Assembles the Cyberwave-generated scene, actions and observations and adds the
task: servo/contact fixes for the exported robot model, rewards, the ball-drop
termination, the reset and a periodic shove on the ball.

The observation/action contract matches the policy trained locally in plain
MuJoCo (github.com/PrinceP/so101-paddle-ball-balance).
"""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sim import SimulationCfg

from .actions import make_actions
from .custom.common.constants import DECIMATION, EPISODE_SECONDS, SIM_TIMESTEP
from .custom.common.scene_fix import mujoco_cfg_without_noslip, with_robot_fix, without_noslip
from .observations import make_observations
from .params import TaskParams, load_params
from .scene_cfg import make_mujoco_cfg, make_scene_cfg
from .task_sources import resets, rewards, terminations


def make_env_cfg(
    *, params: TaskParams | None = None, num_envs: int = 1
) -> ManagerBasedRlEnvCfg:
    P = params or load_params()

    return ManagerBasedRlEnvCfg(
        scene=without_noslip(with_robot_fix(make_scene_cfg(num_envs=num_envs, env_spacing=1.5))),
        actions=make_actions(params=P),
        observations=make_observations(params=P),
        commands={},
        rewards={
            "ball_centered": RewardTermCfg(func=rewards.ball_centered, weight=1.0),
            "ball_speed": RewardTermCfg(func=rewards.ball_speed, weight=-0.05),
            "action_rate": RewardTermCfg(func=rewards.action_rate, weight=-0.01),
            "away_from_home": RewardTermCfg(func=rewards.away_from_home, weight=-0.1),
            "dropped": RewardTermCfg(func=mdp.is_terminated, weight=-5.0),
        },
        terminations={
            "ball_off_paddle": TerminationTermCfg(func=terminations.ball_off_paddle),
            "nan": TerminationTermCfg(func=mdp.nan_detection),
            "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
        },
        events={
            "reset_arm_and_ball": EventTermCfg(func=resets.reset_arm_and_ball, mode="reset"),
            "shove_ball": EventTermCfg(
                func=resets.shove_ball, mode="interval", interval_range_s=(2.5, 2.5), params={"speed": 0.10}
            ),
        },
        # make_mujoco_cfg carries the environment's exported MuJoCo <option>.
        sim=SimulationCfg(mujoco=mujoco_cfg_without_noslip(make_mujoco_cfg(defaults={"timestep": SIM_TIMESTEP}))),
        decimation=DECIMATION,
        episode_length_s=EPISODE_SECONDS,
        scale_rewards_by_dt=False,
    )


__all__ = ["make_env_cfg"]
