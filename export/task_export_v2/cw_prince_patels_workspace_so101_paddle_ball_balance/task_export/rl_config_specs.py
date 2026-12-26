"""Runtime adapter: turn ``RL_CONFIG_SPEC`` into a ``ReinforcementLearningCfg``.

This module is **execution-only**, mirroring :mod:`task_export.action_specs` and
:mod:`task_export.observation_specs`. Authoring (algorithm catalogue, network
preset library, hyperparameter ranges, UI tabs) lives in the Cyberwave
backend/frontend. The persisted ``RL_CONFIG_SPEC`` that the RL Config
tab exports is consumed here at runtime so a user-written ``rl_cfg.py``
does not have to hand-wire the PPO/SAC dataclass plumbing.

Exported task layout (see backend
``src.lib.rl_task_specs.validators.normalize_rl_config_spec``)::

    scene_bindings.RL_CONFIG_SPEC = {
        "schema_version": 1,
        "backend": "skrl",
        "algorithm": "ppo",
        "trainer": {"timesteps": 100000, "write_interval": "auto",
                    "checkpoint_interval": "auto"},
        "algorithm_config": {"learning_rate": 3e-4, "discount_factor": 0.99,
                             "rollouts": 16, "learning_epochs": 4,
                             "mini_batches": 2, "entropy_loss_scale": 0.01,
                             "value_loss_scale": 0.5, ...},
        "network": {"library": "rlmodule", "topology": "shared", ...},
        "experiment": {"name": "my-exp", "directory": "logs/my-exp"},
    }

Usage from a user-written ``rl_cfg.py`` inside the unpacked task is a
single relative import::

    from .task_export.rl_config_specs import make_rl_cfg_from_spec

    def make_rl_cfg(options=None, **overrides):
        bindings = _load_scene_bindings()
        return make_rl_cfg_from_spec(
            bindings.RL_CONFIG_SPEC,
            overrides={
                "experiment_directory": options.experiment_directory,
                "write_interval": options.write_interval,
                "checkpoint_interval": options.checkpoint_interval,
                "seed": options.seed,
                "ppo_overrides": options.ppo_overrides,
            },
        )

Only PPO is wired today (the demo's algorithm). SAC support is shaped
into the helper so it can be added in one place when the runtime SAC
config matures, without touching every demo's ``rl_cfg.py``.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from typing import Any

__all__ = [
    "RLConfigSpecError",
    "make_rl_cfg_from_spec",
]


class RLConfigSpecError(RuntimeError):
    """Raised when an ``RL_CONFIG_SPEC`` cannot be translated to skrl cfgs."""


# Fields the runtime adapter passes from the persisted ``algorithm_config``
# block straight to ``PPOCfg``; any other key is an error below. The
# Cyberwave backend validator and rl_cfg codegen read this literal (keep it
# a plain ``frozenset({...})`` of strings), so adding a field here is the one
# change that makes it authorable.
_PPO_PASSTHROUGH = frozenset(
    {
        "mixed_precision",
        "learning_rate",
        "discount_factor",
        "entropy_loss_scale",
        "value_loss_scale",
        "ratio_clip",
        "value_clip",
        "grad_norm_clip",
        "kl_threshold",
        "learning_rate_scheduler",
        "learning_rate_scheduler_kwargs",
        "rollouts",
        "learning_epochs",
        "mini_batches",
        "random_timesteps",
        "learning_starts",
        "lambda_",
        "clip_predicted_values",
    }
)


def _ensure_mapping(value: Any, *, field_name: str) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise RLConfigSpecError(
            f"{field_name} must be a mapping, got {type(value).__name__}"
        )
    return dict(value)


def _flat_input_size_from_layout(
    observation_layout: Mapping[str, Any] | None,
) -> int | None:
    if not isinstance(observation_layout, Mapping):
        return None
    policy_layout = observation_layout.get("policy")
    if not isinstance(policy_layout, Mapping):
        return None
    total_dim = policy_layout.get("total_dim")
    if isinstance(total_dim, int) and total_dim > 0:
        return total_dim
    return None


def _coerce_interval(value: Any, default: int) -> int:
    """Resolve a ``trainer.write_interval`` / ``checkpoint_interval`` value.

    The backend lets these stay as the sentinel ``"auto"`` so the
    editor never has to commit to a concrete number; at runtime we
    pick a sensible default for the user-written demo until the spec
    catches up. ``int`` values pass through unchanged.
    """

    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if value in (None, "auto"):
        return default
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise RLConfigSpecError(
            f"trainer interval value {value!r} is not an int or 'auto'"
        ) from exc


def make_rl_cfg_from_spec(
    rl_config_spec: Any,
    *,
    overrides: Mapping[str, Any] | None = None,
    fallback_spec: Mapping[str, Any] | None = None,
    observation_layout: Mapping[str, Any] | None = None,
) -> Any:
    """Build a :class:`ReinforcementLearningCfg` from a persisted spec.

    Parameters
    ----------
    rl_config_spec:
        ``bindings.RL_CONFIG_SPEC`` (or a compatible mapping). When the
        spec is empty / unset, ``fallback_spec`` is used instead.
    overrides:
        Optional runtime knobs that the user-written ``rl_cfg.py`` may
        still want to inject (typically experiment paths, write/checkpoint
        intervals, seed, and an algorithm-config patch). Known keys:

        * ``experiment_directory``: overrides ``experiment.directory``.
        * ``experiment_name``: overrides ``experiment.name``.
        * ``write_interval`` / ``checkpoint_interval``: overrides the
          matching ``trainer.*`` fields and the resolved
          ``ExperimentCfg`` values.
        * ``seed``: overrides ``ReinforcementLearningCfg.seed``.
        * ``algorithm_overrides`` / ``ppo_overrides``: dict merged on
          top of the spec's ``algorithm_config`` (the ``ppo_overrides``
          alias keeps backwards compatibility with older demo code).
    fallback_spec:
        Mapping used when ``rl_config_spec`` has no useful content.
        Same shape as ``RL_CONFIG_SPEC``.
    observation_layout:
        Optional ``OBSERVATION_LAYOUT`` mapping exported by Cyberwave on
        ``scene_bindings``. Required for ``network.architecture="graph"``
        whenever ``observation_input`` nodes reference observation terms
        by name and rely on the flat-tensor offsets recorded in the
        layout to slice the policy input.

    Returns
    -------
    ReinforcementLearningCfg
        A real cfg when :mod:`runners.skrl.skrl_cfg` /
        :mod:`runners.skrl.network_builder` / the rlmodule deps are
        importable; an error otherwise (callers that need a
        backend-only compile check should call this lazily and fall
        back to their own shim).
    """

    spec = _ensure_mapping(rl_config_spec, field_name="rl_config_spec")
    if not spec or not spec.get("algorithm"):
        spec = _ensure_mapping(fallback_spec, field_name="fallback_spec")
        if not spec:
            raise RLConfigSpecError(
                "rl_config_spec is empty and no fallback_spec was "
                "provided. Author the RL Config tab in the Cyberwave "
                "editor or pass `fallback_spec=` for older exports."
            )

    backend = spec.get("backend", "skrl")
    if backend != "skrl":
        raise RLConfigSpecError(
            f"rl_config_spec.backend='{backend}' is not supported (only 'skrl' is wired through this runtime adapter)."
        )
    algorithm = spec.get("algorithm")
    if algorithm not in ("ppo", "sac"):
        raise RLConfigSpecError(
            f"rl_config_spec.algorithm='{algorithm}' is not supported. Allowed: 'ppo', 'sac'."
        )

    trainer = _ensure_mapping(spec.get("trainer"), field_name="rl_config_spec.trainer")
    algorithm_config = _ensure_mapping(
        spec.get("algorithm_config"),
        field_name="rl_config_spec.algorithm_config",
    )
    network = spec.get("network") or {}
    experiment = _ensure_mapping(
        spec.get("experiment"), field_name="rl_config_spec.experiment"
    )

    overrides = dict(overrides or {})
    # Allow the historic ``ppo_overrides`` alias so demos that already
    # use it don't have to rename anything.
    extra_algo: dict[str, Any] = {}
    extra_algo.update(overrides.pop("algorithm_overrides", {}) or {})
    extra_algo.update(overrides.pop("ppo_overrides", {}) or {})
    algorithm_config = {**algorithm_config, **extra_algo}

    # The cyberwave-rl runners package owns network construction and
    # the agent / experiment / memory dataclasses. It is part of the
    # public ``cyberwave-rl`` install, so a plain top-level import
    # works whenever this exported task runs (cyberwave-rl is the
    # runtime that unpacks the ZIP under ``tasks/``). When the file is
    # imported on a host that does not have cyberwave-rl on the path
    # (for example, the Cyberwave backend's compile-validation
    # harness) we surface a clean ``RLConfigSpecError`` rather than a
    # bare ``ImportError`` so the failure mode is obvious.
    try:
        from runners.skrl.network_builder import (
            build_skrl_model_cfg,
        )
        from runners.skrl.reinforcement_learning_cfg import (
            ReinforcementLearningCfg,
        )
        from runners.skrl.skrl_cfg import (
            AgentCfg,
            ExperimentCfg,
            MemoryCfg,
            PPOCfg,
            SACCfg,
        )
    except ImportError as exc:
        raise RLConfigSpecError(
            "cyberwave-rl runners are required to materialise an "
            "RL_CONFIG_SPEC (runners.skrl.network_builder / "
            "reinforcement_learning_cfg / skrl_cfg). Install / unpack "
            "cyberwave-rl on the runtime PYTHONPATH before calling "
            "make_rl_cfg_from_spec."
        ) from exc

    timesteps = trainer.get("timesteps", 100_000)
    write_interval = _coerce_interval(
        overrides.pop("write_interval", trainer.get("write_interval", "auto")),
        default=max(timesteps // 100, 1),
    )
    checkpoint_interval = _coerce_interval(
        overrides.pop(
            "checkpoint_interval", trainer.get("checkpoint_interval", "auto")
        ),
        default=max(timesteps // 10, 1),
    )
    seed = overrides.pop("seed", trainer.get("seed", 42))

    experiment_directory = overrides.pop(
        "experiment_directory", experiment.get("directory", "")
    )
    experiment_name = overrides.pop("experiment_name", experiment.get("name", ""))

    if overrides:
        raise RLConfigSpecError(
            f"Unknown make_rl_cfg_from_spec overrides: {sorted(overrides)}"
        )

    layout_arg = dict(observation_layout) if observation_layout else None
    flat_input_size = _flat_input_size_from_layout(layout_arg)
    model_cfg = build_skrl_model_cfg(
        network,
        algorithm=algorithm,
        observation_layout=layout_arg,
        flat_input_size=flat_input_size,
    )

    experiment_cfg = ExperimentCfg(
        directory=experiment_directory,
        experiment_name=experiment_name,
        write_interval=write_interval,
        checkpoint_interval=checkpoint_interval,
        store_separately=False,
        wandb=False,
    )

    if algorithm == "ppo":
        # Optional observation + value normalization, opt-in via the single
        # ``split_observation_preprocessor_scaled_size`` (int) field (off unless
        # set, so historic exports are unchanged). Popped BEFORE the passthrough
        # check so it is not flagged as an unknown PPO field. When set to N it:
        #   * standardizes the leading N (proprio) observation dims with a
        #     running mean/std while passing the already-``[0, 1]`` depth-image
        #     tail through untouched (reuses the SAC
        #     ``SplitObservationRunningStandardScaler``; running a standard
        #     scaler over the pixels would wreck their spatial statistics and
        #     feed the CNN a non-stationary signal), and
        #   * standardizes the scalar value targets with a plain
        #     ``RunningStandardScaler`` — important when the per-step reward
        #     swings over a wide range, which an unnormalized critic learns
        #     poorly.
        # Obs and value normalization are coupled deliberately: for PPO you
        # almost always want both, and a single field keeps the spec surface
        # (and the backend validator) minimal.
        split_obs_scaled_size = algorithm_config.pop(
            "split_observation_preprocessor_scaled_size", None
        )

        algo_kwargs = {
            key: value
            for key, value in algorithm_config.items()
            if key in _PPO_PASSTHROUGH
        }
        unknown = set(algorithm_config) - _PPO_PASSTHROUGH
        if unknown:
            raise RLConfigSpecError(
                f"rl_config_spec.algorithm_config has unknown PPO fields: {sorted(unknown)}"
            )

        state_preprocessor: Any = None
        state_preprocessor_kwargs: dict[str, Any] = {}
        value_preprocessor: Any = None
        if split_obs_scaled_size is not None:
            from runners.skrl.preprocessors import (
                SplitObservationRunningStandardScaler,  # type: ignore[import-untyped]
            )
            from skrl.resources.preprocessors.torch import (  # type: ignore[import-untyped]
                RunningStandardScaler,
            )

            state_preprocessor = SplitObservationRunningStandardScaler
            state_preprocessor_kwargs = {"scaled_size": int(split_obs_scaled_size)}
            value_preprocessor = RunningStandardScaler

        rl_algorithm = PPOCfg(
            **algo_kwargs,
            state_preprocessor=state_preprocessor,
            state_preprocessor_kwargs=state_preprocessor_kwargs,
            value_preprocessor=value_preprocessor,
            experiment=experiment_cfg,
        )
        memory_cfg = MemoryCfg()
    else:  # sac
        # ``memory_size`` lives at the SAC algorithm-config level in the
        # persisted spec (the validator routes it through
        # ``_normalize_algorithm_config``) but maps to ``MemoryCfg`` at
        # runtime, so we pop it off the algorithm kwargs before
        # constructing the ``SACCfg`` dataclass.
        sac_memory_size = algorithm_config.pop("memory_size", None)
        # ``rewards_shaper_scale`` is a JSON-serialisable float that the
        # runtime turns into the SAC reward shaper callable the SDC
        # baseline uses: ``r * scale``. SAC trains best when rewards
        # land in roughly ``[-1, 1]``, so the SDC config ships
        # ``scale=0.05`` to keep the dense reach term (~-5 .. 0) from
        # saturating the critic.
        reward_scale = algorithm_config.pop("rewards_shaper_scale", None)
        rewards_shaper: Any = None
        if reward_scale is not None:
            scale_value = float(reward_scale)

            def _scale_rewards(reward: Any, _timestep: int, _timesteps: int) -> Any:
                return reward * scale_value

            rewards_shaper = _scale_rewards
        # ``split_observation_preprocessor_scaled_size`` enables the
        # SplitObservationRunningStandardScaler for the actor (policy obs):
        # normalises the first N proprio dims while passing the depth-image
        # tail through untouched (mirrors the DR3 ``_sac_agent_cfg``).
        split_obs_scaled_size = algorithm_config.pop(
            "split_observation_preprocessor_scaled_size", None
        )
        # ``split_state_preprocessor_scaled_size`` enables a separate
        # SplitObservationRunningStandardScaler for the Q-network (critic
        # state).  When absent, falls back to the same preprocessor as the
        # actor so symmetric SAC configs continue to work unchanged.
        split_state_scaled_size = algorithm_config.pop(
            "split_state_preprocessor_scaled_size", None
        )
        obs_preprocessor: Any = None
        obs_preprocessor_kwargs: dict[str, Any] = {}
        state_preprocessor: Any = None
        state_preprocessor_kwargs: dict[str, Any] = {}
        if split_obs_scaled_size is not None or split_state_scaled_size is not None:
            try:
                from runners.skrl.preprocessors import (
                    SplitObservationRunningStandardScaler,  # type: ignore[import-untyped]
                )

                if split_obs_scaled_size is not None:
                    obs_preprocessor = SplitObservationRunningStandardScaler
                    obs_preprocessor_kwargs = {
                        "scaled_size": int(split_obs_scaled_size)
                    }
                if split_state_scaled_size is not None:
                    state_preprocessor = SplitObservationRunningStandardScaler
                    state_preprocessor_kwargs = {
                        "scaled_size": int(split_state_scaled_size)
                    }
                else:
                    # Symmetric SAC: reuse the actor preprocessor for the critic state.
                    state_preprocessor = obs_preprocessor
                    state_preprocessor_kwargs = obs_preprocessor_kwargs
            except ImportError:
                pass
        # Consolidate per-component learning rates into the single
        # ``learning_rate`` field that ``SACCfg`` expects (scalar or
        # (actor, critic, entropy) tuple).  Mirrors ``rl_cfg_codegen.py``.
        actor_lr = algorithm_config.pop("actor_learning_rate", None)
        critic_lr = algorithm_config.pop("critic_learning_rate", None)
        entropy_lr = algorithm_config.pop("entropy_learning_rate", None)
        if any(x is not None for x in (actor_lr, critic_lr, entropy_lr)):
            a = float(actor_lr or critic_lr or entropy_lr or 1e-3)
            c = float(critic_lr or actor_lr or entropy_lr or 1e-3)
            e = float(entropy_lr or actor_lr or critic_lr or 1e-3)
            algorithm_config["learning_rate"] = (a, c, e) if not (a == c == e) else a

        # Declared fields, not ``hasattr``: a ``default_factory`` field such
        # as ``learning_rate_scheduler_kwargs`` leaves no class attribute.
        sac_fields = {f.name for f in dataclasses.fields(SACCfg)}
        sac_kwargs = {
            key: value for key, value in algorithm_config.items() if key in sac_fields
        }
        _dropped = set(algorithm_config) - sac_fields
        if _dropped:
            import warnings

            warnings.warn(
                f"make_rl_cfg_from_spec: dropping unknown SAC fields {sorted(_dropped)} "
                f"(not present on SACCfg)",
                stacklevel=2,
            )
        rl_algorithm = SACCfg(
            **sac_kwargs,
            observation_preprocessor=obs_preprocessor,
            observation_preprocessor_kwargs=obs_preprocessor_kwargs,
            state_preprocessor=state_preprocessor,
            state_preprocessor_kwargs=state_preprocessor_kwargs,
            experiment=experiment_cfg,
            rewards_shaper=rewards_shaper,
        )
        if isinstance(sac_memory_size, int) and sac_memory_size > 0:
            memory_cfg = MemoryCfg(memory_size=int(sac_memory_size))
        else:
            memory_cfg = MemoryCfg()

    return ReinforcementLearningCfg(
        seed=int(seed),
        model=model_cfg,
        agent=AgentCfg(rl_algorithm=rl_algorithm, memory=memory_cfg),
    )
