"""Cyberwave-generated registry shim for ``cw_prince_patels_workspace_so101_paddle_ball_balance``.

Registers ``cw_prince_patels_workspace_so101_paddle_ball_balance`` plus one ``cw_prince_patels_workspace_so101_paddle_ball_balance__<preset>`` task per variant
preset in ``params.py`` (``params.VARIANT_PRESETS``). The env factory is
registered rather than a prebuilt config, so the runtime can rebuild the
config for a preset or a run's parameter overrides:
``make_env_cfg(params=params.load_params(...))``. Play/eval add the
``play`` preset on top when the task defines one.

Replace this file with a hand-written registry if you need finer control —
Cyberwave will not regenerate it once you upload your own
``registry.py``.
"""

from __future__ import annotations

import inspect
import warnings
from typing import Any, Callable

from . import params
from .env_cfg import make_env_cfg
from .rl_cfg import make_rl_cfg

TASK_ID = "cw_prince_patels_workspace_so101_paddle_ball_balance"
PLAY_PRESET = "play"


def _accepts(func: Callable[..., Any], name: str, *, var_keyword: bool) -> bool:
    """Whether ``func`` takes a ``name`` keyword (or, if allowed, ``**kwargs``)."""

    try:
        parameters = inspect.signature(func).parameters
    except (TypeError, ValueError):
        return False
    param = parameters.get(name)
    if param is not None and param.kind is not inspect.Parameter.POSITIONAL_ONLY:
        return True
    return (
        var_keyword
        and any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values())
    )


def _variants() -> list[tuple[str, str | None]]:
    """``(task_id, base_preset)`` for the base task and every variant."""

    return [(TASK_ID, None)] + [
        (TASK_ID + "__" + preset, preset) for preset in params.VARIANT_PRESETS
    ]


def register_cw_prince_patels_workspace_so101_paddle_ball_balance_tasks(register: Callable[..., None]) -> None:
    """Register the ``cw_prince_patels_workspace_so101_paddle_ball_balance`` tasks using the provided ``register`` callable.

    The callable matches ``tasks.registry.register_cyberwave_task``: pass
    it from ``cyberwave-rl/tasks/registry.py`` to wire this plugin into
    the rest of the runnable repo.
    """

    if not _accepts(make_env_cfg, "params", var_keyword=True):
        # An env_cfg.py written before params.py existed: one task, built once.
        # Presets cannot reach a factory that takes no params, so a declared
        # variant would silently register nothing -- say so instead.
        if params.VARIANT_PRESETS:
            warnings.warn(
                "cw_prince_patels_workspace_so101_paddle_ball_balance: variant preset(s) "
                + ", ".join(params.VARIANT_PRESETS)
                + " declared in params.py, but make_env_cfg() in "
                "env_cfg.py takes no 'params' argument, so no "
                "'cw_prince_patels_workspace_so101_paddle_ball_balance__<preset>' task was registered. Regenerate "
                "env_cfg.py from the RL Task page, or add "
                "'*, params=None' to make_env_cfg() and read the "
                "tunables from it.",
                stacklevel=2,
            )
        register(
            task_id=TASK_ID,
            env_cfg=make_env_cfg(),
            play_env_cfg=make_env_cfg(),
            rl_cfg=make_rl_cfg(),
            runner_cls=None,
        )
        return

    if not _accepts(register, "env_cfg_factory", var_keyword=False):
        # A cyberwave-rl without factory registration: build every config now.
        for task_id, preset in _variants():
            register(
                task_id=task_id,
                env_cfg=make_env_cfg(params=params.load_params(preset)),
                play_env_cfg=make_env_cfg(
                    params=params.load_params([preset, PLAY_PRESET])
                ),
                rl_cfg=make_rl_cfg(),
                runner_cls=None,
            )
        return

    for task_id, preset in _variants():
        register(
            task_id=task_id,
            rl_cfg=make_rl_cfg(),
            runner_cls=None,
            env_cfg_factory=make_env_cfg,
            params_module=params,
            base_preset=preset,
            play_preset=PLAY_PRESET,
        )
