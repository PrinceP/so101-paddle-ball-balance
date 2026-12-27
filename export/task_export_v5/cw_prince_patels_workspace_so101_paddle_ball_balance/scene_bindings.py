"""Cyberwave-generated semantic bindings for 'SO101 Paddle Ball Balance'.

Source environment: 'Ping Pong Balance on SO101'.

Actions: 5 dims
    [0:5)  joint_delta  custom custom.actions.accumulated_delta:AccumulatedDeltaPositionActionCfg on 'robot'
Observations (OBSERVATION_LAYOUT):
    policy: 19 dims
        [0:4)    ball_in_blade_plane  custom custom.observations.balance:ball_in_blade_plane
        [4:9)    joint_pos_scaled     custom custom.observations.balance:joint_pos_scaled
        [9:14)   joint_vel_scaled     custom custom.observations.balance:joint_vel_scaled
        [14:19)  last_action_clipped  custom custom.observations.balance:last_action_clipped
Commands: none
Control rate: set in env_cfg.py
Parameters: none declared (params.py)

This module is regenerated on every export. **Do not hand-edit it.**
It exposes stable semantic identifiers (entity role, twin namespace
prefix, camera attach paths, contact sensor names, …) so user-written
training code can stay free of MJCF-specific naming rules.

The values are flat literals: dicts of strings / numbers / tuples and a
small ``body_pattern`` helper. No mjlab / mujoco / torch imports happen
here, so this module is safe to import from compile-validation,
tests, and SDK glue alike.
"""

from __future__ import annotations

import re as _re
from typing import Any

# ---------------------------------------------------------------------------
# Scene entities, indexed by the entity name in ``scene_cfg.py``
# ---------------------------------------------------------------------------

ENTITY_NAMES: tuple[str, ...] = (
    'robot',
    'ball',
)

ENTITY_KINDS: dict[str, str] = {
    'ball': 'rigid_object',
    'robot': 'articulation',
}

ENTITY_BASE_TYPES: dict[str, str] = {
    'ball': 'free',
    'robot': 'fixed',
}

# Authored initial pose (world frame). ``pos`` is ``(x, y, z)``,
# ``quat`` is ``(w, x, y, z)`` matching mjlab's convention.
INITIAL_POSITIONS: dict[str, list[float]] = {
    'ball': [0.0175447819, -0.4486829696, 0.3024156979],
    'robot': [0.0, 0.0, 0.0],
}

INITIAL_QUATERNIONS: dict[str, list[float]] = {
    'ball': [-0.090293496, 0.7100241985, -0.08810118, -0.6927848902],
    'robot': [1.0, 0.0, 0.0, 0.0],
}

# Authored joint home pose, keyed by mjlab-safe regex (matches both the
# bare name and the namespaced ``<twin_hex>__<name>`` MJCF form).
# Drop the dict straight into ``EntityCfg.InitialStateCfg.joint_pos``.
#
# NOTE: In mjlab, ``InitialStateCfg.joint_pos`` serves a dual purpose:
# 1. **Spawn pose** — the robot's initial qpos on env reset.
# 2. **Model zero** — the ``default_joint_pos`` reference for the
#    ``joint_pos_rel`` observation (obs = qpos - default_joint_pos).
# These two roles are intentionally coupled: the policy was trained with
# observations relative to this pose, so changing it without retraining
# breaks the observation contract.
INITIAL_JOINT_POSITIONS: dict[str, dict[str, float]] = {
    'robot': {
        '(?:a0f9c9585f564ed9ac75a2e7d0bd2636__)?_2$': -0.9,
        '(?:a0f9c9585f564ed9ac75a2e7d0bd2636__)?_3$': 1.3,
        '(?:a0f9c9585f564ed9ac75a2e7d0bd2636__)?_4$': -0.4,
    },
}

INITIAL_JOINT_VELOCITIES: dict[str, dict[str, float]] = {}

# Articulation actuator ``target_names_expr`` regexes. Pass these to
# ``SceneEntityCfg(joint_names=...)`` and action terms verbatim.
ACTUATOR_TARGET_REGEXES: dict[str, list[str]] = {
    'robot': ['.*___[1-6]$'],
}

# ---------------------------------------------------------------------------
# Per-entity MJCF metadata captured after the packager splits the merged
# ``mujoco_scene.xml`` into one file per scene entity. The bindings let
# user-written code reference roots / actuators / joints / freejoints by
# their authored entity name without parsing the MJCF at runtime.
# ---------------------------------------------------------------------------

ENTITY_ROOT_BODIES: dict[str, str] = {
    'ball': 'e181ac5b84754c7b9789918da1b56431__ball',
    'robot': 'a0f9c9585f564ed9ac75a2e7d0bd2636__base',
}

ENTITY_ACTUATOR_NAMES: dict[str, list[str]] = {
    'robot': [
        'a0f9c9585f564ed9ac75a2e7d0bd2636__motor1',
        'a0f9c9585f564ed9ac75a2e7d0bd2636__motor2',
        'a0f9c9585f564ed9ac75a2e7d0bd2636__motor3',
        'a0f9c9585f564ed9ac75a2e7d0bd2636__motor4',
        'a0f9c9585f564ed9ac75a2e7d0bd2636__motor5',
        'a0f9c9585f564ed9ac75a2e7d0bd2636__motor6',
    ],
}

ENTITY_JOINT_NAMES: dict[str, list[str]] = {
    'ball': ['ball__freejoint'],
    'robot': [
        'a0f9c9585f564ed9ac75a2e7d0bd2636___1',
        'a0f9c9585f564ed9ac75a2e7d0bd2636___2',
        'a0f9c9585f564ed9ac75a2e7d0bd2636___3',
        'a0f9c9585f564ed9ac75a2e7d0bd2636___4',
        'a0f9c9585f564ed9ac75a2e7d0bd2636___5',
        'a0f9c9585f564ed9ac75a2e7d0bd2636___6',
    ],
}

# Free-base entities carry a single ``<joint type='free'>`` with a stable
# semantic name (``<entity>__freejoint``); fixed-base entities are absent.
ENTITY_FREEJOINT_NAMES: dict[str, str] = {
    'ball': 'ball__freejoint',
}

# Joint name mapping: maps frontend schema joint names to namespaced
# MJCF joint names. Used by MujocoWarpAdapter to translate incoming
# teleop commands to the correct mjlab action indices.
JOINT_MAPPING: dict[str, str] = {
    '_1': 'a0f9c9585f564ed9ac75a2e7d0bd2636___1',
    '_2': 'a0f9c9585f564ed9ac75a2e7d0bd2636___2',
    '_3': 'a0f9c9585f564ed9ac75a2e7d0bd2636___3',
    '_4': 'a0f9c9585f564ed9ac75a2e7d0bd2636___4',
    '_5': 'a0f9c9585f564ed9ac75a2e7d0bd2636___5',
    '_6': 'a0f9c9585f564ed9ac75a2e7d0bd2636___6',
}

# ---------------------------------------------------------------------------
# Sensors, indexed by their scene-level name (matches the key inside
# ``SceneCfg.sensors`` and ``env.scene[<name>]``)
# ---------------------------------------------------------------------------

CAMERA_SENSOR_NAMES: tuple[str, ...] = ()

CAMERA_SENSORS: dict[str, dict[str, Any]] = {}

CONTACT_SENSOR_NAMES: tuple[str, ...] = ()

CONTACT_SENSORS: dict[str, dict[str, Any]] = {}

# ---------------------------------------------------------------------------
# Role-based aliases
# ---------------------------------------------------------------------------
#
# A small set of well-known role buckets so MDP code can reference
# ``ROBOT_ENTITY`` / ``OBJECT_ENTITY`` instead of the user-picked entity
# name. The buckets are inferred from ``(entity_kind, base_type)``:
#
# * articulation                → ``ROBOT_ENTITY*``
# * rigid_object + ``free``     → ``OBJECT_ENTITY*`` (manipulable)
# * rigid_object + ``fixed``    → ``SUPPORT_ENTITY*`` (static fixture)
#
# Tasks with multiple entities of one role keep the full tuple under
# ``*_ENTITIES``; the singular alias is ``None`` when ambiguous.

ARTICULATION_ENTITIES: tuple[str, ...] = ('robot',)
OBJECT_ENTITIES: tuple[str, ...] = ('ball',)
SUPPORT_ENTITIES: tuple[str, ...] = ()

ROBOT_ENTITY: str | None = 'robot'
OBJECT_ENTITY: str | None = 'ball'
SUPPORT_ENTITY: str | None = None


# ---------------------------------------------------------------------------
# Pattern helpers
# ---------------------------------------------------------------------------


def body_pattern(entity_name: str, body_suffix: str) -> str:
    """Return a regex matching ``<twin_hex>__<body_suffix>`` for ``entity_name``.

    Use this to build grasp-body / contact-body / debug-body selectors
    from semantic body names without hardcoding the twin hex prefix:
    ``body_pattern("robot", "openarm_left_hand")`` returns
    ``'(?:<twin_hex>__)?openarm_left_hand$'``, where ``<twin_hex>`` is
    ``TWIN_HEX_PREFIXES["robot"]`` (see "MJCF naming internals" below).

    Falls back to a permissive ``.*__<suffix>$`` pattern when the
    entity has no twin (legacy detached entities). Both forms anchor
    the suffix with ``$`` so e.g. ``openarm_left_joint1`` cannot match
    ``openarm_left_finger_joint1``.
    """

    suffix = _re.escape(body_suffix)
    hex_prefix = TWIN_HEX_PREFIXES.get(entity_name)
    if not hex_prefix:
        return f".*__{suffix}$"
    return f"(?:{_re.escape(hex_prefix)}__)?{suffix}$"


# ---------------------------------------------------------------------------
# Orchestration specs (Actions / Observations / RLCfg)
# ---------------------------------------------------------------------------
#
# These mirror the JSON shapes persisted on ``RLTask`` and produced by
# the dedicated editor tabs. ``ACTION_SPEC`` is a dict with
# ``schema_version`` + ``actions`` (list); ``OBSERVATION_SPEC`` carries
# ``schema_version`` + ``groups`` (one entry per observation group);
# ``RL_CONFIG_SPEC`` carries ``schema_version`` + skrl ``backend`` /
# ``algorithm`` / ``trainer`` / ``algorithm_config`` / ``network`` /
# ``experiment`` knobs. Empty dicts mean "not yet authored" so the
# user-written ``env_cfg.py`` / ``rl_cfg.py`` should ignore missing keys.
# A value written ``"params.<name>"`` is read from ``params.py``
# (``TaskParams``) when the adapters run; its comment shows the default.

ACTION_SPEC: dict[str, Any] = {
    'actions': [
        {
            'name': 'joint_delta',
            'type': 'custom',
            'entity': 'robot',
            'module': 'custom.actions.accumulated_delta',
            'symbol': 'AccumulatedDeltaPositionActionCfg',
            'kind': 'class',
            'scale': 0.025,
            'dim': 5,
            'offset': 'default',
            'target_names_expr': ['_1', '_2', '_3', '_4', '_5'],
        },
    ],
    'schema_version': 1,
}

OBSERVATION_SPEC: dict[str, Any] = {
    'groups': {
        'policy': {
            'concatenate_terms': True,
            'enable_corruption': False,
            'terms': [
                {
                    'name': 'ball_in_blade_plane',
                    'type': 'custom',
                    'module': 'custom.observations.balance',
                    'symbol': 'ball_in_blade_plane',
                    'kind': 'function',
                    'dim': 4,
                    'shape': [4],
                },
                {
                    'name': 'joint_pos_scaled',
                    'type': 'custom',
                    'module': 'custom.observations.balance',
                    'symbol': 'joint_pos_scaled',
                    'kind': 'function',
                    'dim': 5,
                    'shape': [5],
                },
                {
                    'name': 'joint_vel_scaled',
                    'type': 'custom',
                    'module': 'custom.observations.balance',
                    'symbol': 'joint_vel_scaled',
                    'kind': 'function',
                    'dim': 5,
                    'shape': [5],
                },
                {
                    'name': 'last_action_clipped',
                    'type': 'custom',
                    'module': 'custom.observations.balance',
                    'symbol': 'last_action_clipped',
                    'kind': 'function',
                    'dim': 5,
                    'shape': [5],
                },
            ],
        },
    },
    'schema_version': 1,
}

RL_CONFIG_SPEC: dict[str, Any] = {
    'algorithm': 'ppo',
    'algorithm_config': {
        'clip_predicted_values': True,
        'discount_factor': 0.99,
        'entropy_loss_scale': 0.0,
        'grad_norm_clip': 0.5,
        'kl_threshold': 0.03,
        'lambda_': 0.95,
        'learning_epochs': 8,
        'learning_rate': 0.0003,
        'mini_batches': 4,
        'ratio_clip': 0.2,
        'rollouts': 64,
        'value_clip': 0.2,
        'value_loss_scale': 0.5,
    },
    'backend': 'skrl',
    'experiment': {},
    'network': {
        'architecture': 'mlp',
        'blocks': {
            'policy': {
                'type': 'mlp',
                'layer_norm_position': 'pre',
                'layers': [
                    {'activation': 'Tanh', 'layer_norm': False, 'units': 256},
                    {'activation': 'Tanh', 'layer_norm': False, 'units': 256},
                ],
            },
            'value': {
                'type': 'mlp',
                'layer_norm_position': 'pre',
                'layers': [
                    {'activation': 'Tanh', 'layer_norm': False, 'units': 256},
                    {'activation': 'Tanh', 'layer_norm': False, 'units': 256},
                ],
            },
        },
        'library': 'rlmodule',
        'output': {'initial_log_std': -0.69, 'max_log_std': 2.0, 'min_log_std': -20.0},
        'topology': 'separated',
    },
    'schema_version': 1,
    'trainer': {'checkpoint_interval': 'auto', 'timesteps': 200000, 'write_interval': 'auto'},
}

# Optional command contracts, split by lifecycle (see ADR 0004). Empty
# ``{}`` means "no commands". ``TRAINING_COMMAND_SPEC`` drives mjlab's
# ``CommandManager`` via ``env_cfg.commands`` (sampled MDP command terms);
# ``INFERENCE_COMMAND_SPEC`` drives Cyberwave's ``InferenceCommandManager``
# in inference / live envs (externally driven command terms). Both keep the
# policy-facing command name + observation shape stable.
TRAINING_COMMAND_SPEC: dict[str, Any] = {}

INFERENCE_COMMAND_SPEC: dict[str, Any] = {}

ACTION_NAMES: tuple[str, ...] = ('joint_delta',)

# Bare joint names controlled by ACTION_SPEC, in policy output order. Kept
# separate from ENTITY_JOINT_NAMES because those are MJCF/namespaced.
CONTROLLED_JOINT_NAMES: tuple[str, ...] = (
    '_1',
    '_2',
    '_3',
    '_4',
    '_5',
)

# Backwards-compatible alias for older sim consumers.
JOINT_NAMES: tuple[str, ...] = CONTROLLED_JOINT_NAMES

OBSERVATION_GROUPS: tuple[str, ...] = ('policy',)

POLICY_OBSERVATION_NAMES: tuple[str, ...] = (
    'ball_in_blade_plane',
    'joint_pos_scaled',
    'joint_vel_scaled',
    'last_action_clipped',
)

# Per-group observation layout derived from ``OBSERVATION_SPEC``. Each
# group maps term name -> {type, modality, dim?, shape?, start?, end?}.
# ``total_dim`` is ``None`` when any term has unknown size; in that case
# the offsets are not contiguous and the graph builder must collect
# explicit dimensions from the user before training.
OBSERVATION_LAYOUT: dict[str, dict[str, Any]] = {
    'policy': {
        'term_order': [
            'ball_in_blade_plane',
            'joint_pos_scaled',
            'joint_vel_scaled',
            'last_action_clipped',
        ],
        'terms': {
            'ball_in_blade_plane': {
                'type': 'custom',
                'module': 'custom.observations.balance',
                'symbol': 'ball_in_blade_plane',
                'dim': 4,
                'end': 4,
                'modality': 'custom',
                'shape': [4],
                'start': 0,
            },
            'joint_pos_scaled': {
                'type': 'custom',
                'module': 'custom.observations.balance',
                'symbol': 'joint_pos_scaled',
                'dim': 5,
                'end': 9,
                'modality': 'custom',
                'shape': [5],
                'start': 4,
            },
            'joint_vel_scaled': {
                'type': 'custom',
                'module': 'custom.observations.balance',
                'symbol': 'joint_vel_scaled',
                'dim': 5,
                'end': 14,
                'modality': 'custom',
                'shape': [5],
                'start': 9,
            },
            'last_action_clipped': {
                'type': 'custom',
                'module': 'custom.observations.balance',
                'symbol': 'last_action_clipped',
                'dim': 5,
                'end': 19,
                'modality': 'custom',
                'shape': [5],
                'start': 14,
            },
        },
        'total_dim': 19,
    },
}

# ---------------------------------------------------------------------------
# MJCF naming internals
# ---------------------------------------------------------------------------
#
# The exported MJCF prefixes every body / joint / actuator of an entity with
# its twin's hex namespace (``<twin_hex>__<name>``). Prefer ``body_pattern``
# and the ``ENTITY_*`` tables above; these raw values are for tooling that
# must reconstruct the names itself.

TWIN_UUIDS: dict[str, str] = {
    'ball': 'e181ac5b-8475-4c7b-9789-918da1b56431',
    'robot': 'a0f9c958-5f56-4ed9-ac75-a2e7d0bd2636',
}

TWIN_HEX_PREFIXES: dict[str, str] = {
    'ball': 'e181ac5b84754c7b9789918da1b56431',
    'robot': 'a0f9c9585f564ed9ac75a2e7d0bd2636',
}


__all__ = [
    "ACTION_NAMES",
    "ACTION_SPEC",
    "ACTUATOR_TARGET_REGEXES",
    "ARTICULATION_ENTITIES",
    "CAMERA_SENSORS",
    "CAMERA_SENSOR_NAMES",
    "CONTACT_SENSORS",
    "CONTACT_SENSOR_NAMES",
    "CONTROLLED_JOINT_NAMES",
    "ENTITY_ACTUATOR_NAMES",
    "ENTITY_BASE_TYPES",
    "ENTITY_FREEJOINT_NAMES",
    "ENTITY_JOINT_NAMES",
    "ENTITY_KINDS",
    "ENTITY_NAMES",
    "ENTITY_ROOT_BODIES",
    "INFERENCE_COMMAND_SPEC",
    "INITIAL_JOINT_POSITIONS",
    "INITIAL_JOINT_VELOCITIES",
    "INITIAL_POSITIONS",
    "INITIAL_QUATERNIONS",
    "JOINT_NAMES",
    "JOINT_MAPPING",
    "OBJECT_ENTITIES",
    "OBJECT_ENTITY",
    "OBSERVATION_GROUPS",
    "OBSERVATION_LAYOUT",
    "OBSERVATION_SPEC",
    "POLICY_OBSERVATION_NAMES",
    "RL_CONFIG_SPEC",
    "ROBOT_ENTITY",
    "SUPPORT_ENTITIES",
    "SUPPORT_ENTITY",
    "TRAINING_COMMAND_SPEC",
    "TWIN_HEX_PREFIXES",
    "TWIN_UUIDS",
    "body_pattern",
]
