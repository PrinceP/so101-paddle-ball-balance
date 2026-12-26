"""Cyberwave env entrypoint — STARTER (safe to edit).

Generated once as a runnable starting point. It assembles the
Cyberwave-generated scene + actions + observations into an mjlab
``ManagerBasedRlEnvCfg``. Extend it with rewards, terminations, commands,
and custom observation terms as your task needs.

Custom action / observation / command terms referenced by the task spec are
linked from this task's own code (``module`` is relative to this package;
conventionally ``custom/actions/``, ``custom/observations/`` and
``custom/commands/``) when ``make_actions()`` / ``make_observations()`` run
inside the factory below. Tweak a built term with
``make_actions(overrides={"<name>": {"<field>": value}})``.

Tunables live in the generated ``params.py``: the factory takes a
``TaskParams`` (``P``), the registry builds one per variant / play preset, and
the ``"params.<name>"`` references in the specs are filled from it. Read
``P.<name>`` here instead of hardcoding numbers.

Regenerating the scene/actions/observations updates the *generated*
modules this imports (``scene_cfg`` / ``actions`` / ``observations`` /
``params``); this file is yours and is never overwritten unless you ask for it.
"""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.sim import SimulationCfg

from .actions import make_actions
from .observations import make_observations
from .params import TaskParams, load_params
from .scene_cfg import make_mujoco_cfg, make_scene_cfg


def make_env_cfg(
    *, params: TaskParams | None = None, num_envs: int = 1
) -> ManagerBasedRlEnvCfg:
    """Build the mjlab env config from the Cyberwave-generated pieces.

    ``params`` is this task's ``TaskParams`` (see ``params.py``); the
    registry passes one per variant / play preset. Read tunables as
    ``P.<name>`` instead of hardcoding them.
    """

    P = params or load_params()

    return ManagerBasedRlEnvCfg(
        scene=make_scene_cfg(num_envs=num_envs),
        actions=make_actions(params=P),
        observations=make_observations(params=P),
        commands={},
        # make_mujoco_cfg carries the environment's exported MuJoCo <option>;
        # a MujocoCfg built by hand would reset it to mjlab defaults.
        sim=SimulationCfg(mujoco=make_mujoco_cfg(defaults={"timestep": 0.005})),
        decimation=4,
        episode_length_s=30.0,
    )


__all__ = ["make_env_cfg"]
