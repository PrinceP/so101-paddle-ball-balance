"""Runtime adapters bundled inside every Cyberwave RL task export ZIP.

These modules ship inside the unpacked task at
``<task_id>/task_export/`` (the Cyberwave backend's RL task packager
copies them in from
``cyberwave-backend/src/lib/cyberwave_rl_export/task_runtime_payload/_payload/``)
so the user-written ``env_cfg.py`` / ``rl_cfg.py`` can build mjlab /
skrl / rlmodule configuration objects from the persisted
``ACTION_SPEC`` / ``OBSERVATION_SPEC`` / ``RL_CONFIG_SPEC`` payloads on
``scene_bindings`` without any dependency on backend-internal code or
on the public ``cyberwave-rl`` package's internals.

Authoring (UI, validators, picker logic) lives in the Cyberwave
backend and frontend; this package is execution-only.

Each adapter is import-light on purpose so the file is safe to read
on machines where the heavy training stack is not installed.
"""

from .action_specs import (
    BLOCKING_ACTION_TYPES,
    ActionSpecError,
    make_action_cfgs,
    make_action_term_cfg,
)
from .command_specs import (
    CommandSpecError,
    make_command_cfgs,
    make_inference_command_cfgs,
)
from .observation_specs import (
    LINK_COMPONENT_PER_LINK_INDICES,
    ObservationLayoutError,
    ObservationSpecError,
    make_observation_groups,
    resolve_link_component_indices,
    resolve_term_slice,
    resolve_terms_slice_indices,
    select_terms_from_flat,
)
from .rl_config_specs import RLConfigSpecError, make_rl_cfg_from_spec
from .term_linker import TermLinkError, UnmatchedCustomTermWarning

__all__ = [
    "BLOCKING_ACTION_TYPES",
    "LINK_COMPONENT_PER_LINK_INDICES",
    "ActionSpecError",
    "CommandSpecError",
    "ObservationLayoutError",
    "ObservationSpecError",
    "RLConfigSpecError",
    "TermLinkError",
    "UnmatchedCustomTermWarning",
    "make_action_cfgs",
    "make_action_term_cfg",
    "make_command_cfgs",
    "make_inference_command_cfgs",
    "make_observation_groups",
    "make_rl_cfg_from_spec",
    "resolve_link_component_indices",
    "resolve_term_slice",
    "resolve_terms_slice_indices",
    "select_terms_from_flat",
]
