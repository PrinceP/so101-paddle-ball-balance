"""Runtime adapter: turn one ``ACTION_SPEC`` entry into an mjlab ``ActionTermCfg``.

This module is **execution-only**. Authoring (presets, validation,
joint pickers, orchestration hints, persistence) lives in the
Cyberwave backend and frontend; the persisted ``ACTION_SPEC`` payload
that the editor exports is consumed here at runtime so user-written
``env_cfg.py`` files do not have to hand-write the mjlab class
selection logic again.

Exported task layout::

    scene_bindings.ACTION_SPEC = {
        "schema_version": 1,
        "actions": [
            {
                "name": "joint_delta",
                "type": "position_delta",
                "entity": "robot",
                "target_names_expr": ["arm_joint_[0-9]+"],
                "scale": 0.04,
            },
            ...
        ],
    }

Usage from a user-written ``env_cfg.py`` inside the unpacked task is a
single relative import::

    from .task_export.action_specs import make_action_cfgs

    actions = make_action_cfgs(bindings.ACTION_SPEC)

If the export predates the Actions tab (or the spec is empty), pass a
fallback so the env still compiles::

    actions = make_action_cfgs(
        bindings.ACTION_SPEC,
        fallback_actions=[
            {
                "name": "joint_pos",
                "type": "position_delta",
                "entity": robot_entity,
                "target_names_expr": action_targets,
                "scale": 0.04,
            }
        ],
    )

Type mapping (the editor's preset → the mjlab class that runs it):

    * ``position_delta`` -> :class:`JointDeltaPositionActionCfg`
      (lives in :mod:`mdp.actions`; cyberwave-rl extension)
    * ``smoothed_position_delta`` -> :class:`SmoothedJointDeltaPositionActionCfg`
      (lives in :mod:`mdp.actions`; cyberwave-rl extension — same per-policy-step
      delta as ``position_delta`` but distributed linearly over ``decimation``
      physics steps for a smooth target rate)
    * ``position``       -> :class:`mjlab.envs.mdp.actions.JointPositionActionCfg`
    * ``velocity``       -> :class:`mjlab.envs.mdp.actions.JointVelocityActionCfg`
    * ``effort``         -> :class:`mjlab.envs.mdp.actions.JointEffortActionCfg`
    * ``smoothed_blocking_delta_position`` ->
      :class:`SmoothedBlockingDeltaPositionActionCfg` (cyberwave-rl
      ``mdp.actions``): smoothed delta on the ``N`` target joints plus ONE
      learnable stop dimension appended last (policy dim ``N + 1``); optional
      ``locked_actuator_names`` are held at their home pose and consume no
      dimension; ``mode`` is ``"hard"`` / ``"soft"``
    * ``reanchored_blocking_delta_position`` ->
      :class:`ReanchoredBlockingDeltaPositionActionCfg` (same fields and dims
      as the smoothed blocking term, target re-anchored to the measured pose)
    * ``rate_limited_position`` -> :class:`RateLimitedJointPositionActionCfg`
      (absolute ``[-1, 1]`` target slewed at ``scale`` rad per control step;
      policy dim ``N``)
    * ``custom``         -> user-owned ``ActionTermCfg`` linked from task code
      by ``module`` + ``symbol`` (see below)

The ``custom`` type is the escape hatch that mirrors the ``custom``
observation term. The persisted entry carries the standard action
fields (``entity`` / ``target_names_expr`` / ``scale`` /
``baseline_delta``) plus a ``module`` + ``symbol`` reference to
task-local code (conventionally ``custom/actions/<name>.py``). The adapter
links it through :mod:`.term_linker` when ``make_action_cfgs`` runs:
``module`` is imported relative to ``task_package`` and ``kind`` decides how
the symbol becomes a cfg (``class`` -> ``Symbol(entity_name=...,
actuator_names=..., scale=..., **kwargs)``; ``factory`` -> ``symbol(term)``;
``cfg`` -> a copied module-level cfg). Joint selectors are twin-namespaced
before the class / factory sees them, including any ``kwargs`` key ending in
``actuator_names`` / ``joint_names``.

``custom_terms={name_or_module.symbol: cfg_or_factory}`` is still accepted as
an explicit override that wins over linking, and ``overrides={name: {field:
value}}`` patches any built term (``dataclasses.replace`` semantics; an
unknown term name or field is an error).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from typing import Any

from .term_linker import (
    TermLinkError,
    apply_cfg_overrides,
    check_override_keys,
    check_unmatched_custom_terms,
    custom_term_keys,
    link_action_term,
    resolve_spec_params,
)

__all__ = [
    "BLOCKING_ACTION_TYPES",
    "ActionSpecError",
    "TermLinkError",
    "make_action_cfgs",
    "make_action_term_cfg",
]

# Action types whose runtime term appends ONE learnable stop dimension after
# the ``N`` target-joint dimensions (policy action dim ``N + 1``).
BLOCKING_ACTION_TYPES: frozenset[str] = frozenset(
    {"smoothed_blocking_delta_position", "reanchored_blocking_delta_position"}
)

# cyberwave-rl ``mdp.actions`` cfg class per built-in extension type.
_CYBERWAVE_ACTION_CFGS: dict[str, tuple[str, str]] = {
    "smoothed_blocking_delta_position": (
        "mdp.actions.smoothed_blocking_delta_position_action_cfg",
        "SmoothedBlockingDeltaPositionActionCfg",
    ),
    "reanchored_blocking_delta_position": (
        "mdp.actions.reanchored_blocking_delta_position_action_cfg",
        "ReanchoredBlockingDeltaPositionActionCfg",
    ),
    "rate_limited_position": (
        "mdp.actions.rate_limited_joint_position_action_cfg",
        "RateLimitedJointPositionActionCfg",
    ),
}


class ActionSpecError(RuntimeError):
    """Raised when an exported ``ACTION_SPEC`` entry cannot be mapped to mjlab."""


def _load_joint_delta_position_action_cfg() -> Any:
    """Load ``JointDeltaPositionActionCfg`` from the public cyberwave-rl tree.

    The cfg class is dependency-light; we just defer the import until
    we know the user actually selected ``position_delta`` so the rest
    of the adapter stays usable on hosts where ``cyberwave-rl`` is not
    installed (for example, the Cyberwave backend's compile-validation
    paths).
    """

    try:
        from mdp.actions.joint_delta_position_action_cfg import (  # type: ignore[import-not-found]
            JointDeltaPositionActionCfg,
        )
    except ImportError as exc:
        raise ActionSpecError(
            "JointDeltaPositionActionCfg is provided by the public "
            "cyberwave-rl package (mdp.actions.joint_delta_position_action_cfg). "
            "Install / unpack cyberwave-rl on the runtime PYTHONPATH "
            "before running the exported task."
        ) from exc
    return JointDeltaPositionActionCfg


def _load_smoothed_joint_delta_position_action_cfg() -> Any:
    """Load ``SmoothedJointDeltaPositionActionCfg`` from the public cyberwave-rl tree.

    Same deferred-import rationale as
    :func:`_load_joint_delta_position_action_cfg`. The smoothed variant
    authors the same per-policy-step joint delta but distributes it
    linearly across ``decimation`` physics steps (smooth target rate).
    """

    try:
        from mdp.actions.smoothed_joint_delta_position_action_cfg import (  # type: ignore[import-not-found]
            SmoothedJointDeltaPositionActionCfg,
        )
    except ImportError as exc:
        raise ActionSpecError(
            "SmoothedJointDeltaPositionActionCfg is provided by the public "
            "cyberwave-rl package (mdp.actions.smoothed_joint_delta_position_action_cfg). "
            "Install / unpack cyberwave-rl on the runtime PYTHONPATH "
            "before running the exported task."
        ) from exc
    return SmoothedJointDeltaPositionActionCfg


def _load_cyberwave_action_cfg(action_type: str) -> Any:
    """Load the cyberwave-rl cfg class for a built-in extension action type."""

    import importlib

    module_name, class_name = _CYBERWAVE_ACTION_CFGS[action_type]
    try:
        return getattr(importlib.import_module(module_name), class_name)
    except (ImportError, AttributeError) as exc:
        raise ActionSpecError(
            f"{class_name} is provided by the public cyberwave-rl package "
            f"({module_name}). Install / unpack cyberwave-rl on the runtime "
            "PYTHONPATH before running the exported task."
        ) from exc


def _coerce_actuator_names(value: Any, *, allow_empty: bool = False) -> tuple[str, ...]:
    # ``custom`` action terms define their own joint targeting inside the
    # user-owned ``ActionTermCfg`` class, so they may omit
    # ``target_names_expr`` entirely (``allow_empty=True`` returns ``()``).
    # Every built-in typed action still requires at least one joint.
    if value is None:
        if allow_empty:
            return ()
        raise ActionSpecError("action.target_names_expr is required")
    if isinstance(value, str):
        return (value,)
    if isinstance(value, list | tuple):
        out: list[str] = []
        for entry in value:
            if not isinstance(entry, str) or not entry.strip():
                raise ActionSpecError(
                    "action.target_names_expr entries must be non-empty strings"
                )
            out.append(entry.strip())
        if not out and not allow_empty:
            raise ActionSpecError(
                "action.target_names_expr must list at least one regex"
            )
        return tuple(out)
    raise ActionSpecError(
        f"action.target_names_expr must be a list of strings, got {type(value).__name__}"
    )


def _namespace_actuator_names(names: tuple[str, ...]) -> tuple[str, ...]:
    """Project bare joint names in ``target_names_expr`` to UUID-namespaced regex form.

    The Cyberwave editor stores action target names as bare joint names
    (e.g. ``openarm_left_joint1``) because the twin UUID is not known at
    authoring time.  At runtime however every actuator in the exported MJCF
    is prefixed with the twin's hex (``<twin_hex>__<joint>``), so mjlab's
    ``resolve_matching_names`` -- which calls ``re.fullmatch`` -- never
    matches a bare name.

    We rewrite each bare name to an anchored regex ``.*__<name>$`` so it
    matches the exported name regardless of the twin hex.  Names that
    already carry the ``__`` separator, a ``^`` anchor, or start with
    ``.*`` pass through untouched.
    """

    out: list[str] = []
    for name in names:
        if "__" in name or name.startswith("^") or name.startswith(".*"):
            out.append(name)
        else:
            out.append(f".*__{name}$")
    return tuple(out)


def _coerce_scalar_or_joint_map(
    value: Any,
    *,
    field_name: str,
    default: float = 0.0,
) -> float | dict[str, float]:
    """Coerce a spec value into ``float`` or ``dict[str, float]``.

    Used by ``scale``, ``offset`` (numeric branch), and
    ``baseline_delta`` so a single value applies uniformly to every
    selected joint while a mapping enables per-joint authoring. Bool
    is rejected because Python silently casts it to ``int``. ``None``
    falls back to ``default``.
    """

    if value is None:
        return float(default)
    if isinstance(value, bool):
        raise ActionSpecError(
            f"action.{field_name} must be a number or {{joint: number}} mapping"
        )
    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, dict):
        out: dict[str, float] = {}
        for key, sub in value.items():
            if not isinstance(key, str) or not key.strip():
                raise ActionSpecError(
                    f"action.{field_name} mapping keys must be non-empty joint names"
                )
            if isinstance(sub, bool) or not isinstance(sub, int | float):
                raise ActionSpecError(f"action.{field_name}['{key}'] must be a number")
            out[key.strip()] = float(sub)
        return out
    raise ActionSpecError(
        f"action.{field_name} must be a number or {{joint: number}} mapping"
    )


def _namespace_scale_keys(
    scale: float | dict[str, float],
) -> float | dict[str, float]:
    """Project bare joint-name keys into twin-namespaced regex form.

    The Cyberwave editor authors per-joint ``scale`` / ``offset`` /
    ``baseline_delta`` mappings as ``{joint_name: number}`` with bare
    joint names so the validator can sanity-check them against the
    action's ``target_names_expr`` (also bare names). At runtime
    however the Cyberwave-exported MJCF prefixes every actuator name
    with the bound twin's hex (``<twin_hex>__<joint>``) so mjlab's
    ``resolve_matching_names_values`` -- which calls ``re.fullmatch``
    on each key -- never matches a bare name.

    We rewrite each key into the anchored regex form
    ``.*__<joint>$`` so the same persisted mapping resolves against
    every Cyberwave-emitted actuator namespace without anyone having
    to know the twin hex at authoring time. Keys that already carry
    the ``__`` namespace separator (e.g. authors who hand-namespaced
    or rendered through this projector previously) pass through
    untouched; scalar values pass through untouched.
    """

    if not isinstance(scale, dict):
        return scale
    out: dict[str, float] = {}
    for key, value in scale.items():
        if "__" in key or key.startswith("^") or key.startswith(".*"):
            # Already a regex / namespace-aware pattern; trust the
            # author. Anchoring (``$``) is the author's responsibility
            # in this branch -- mjlab uses ``re.fullmatch`` so
            # unanchored regexes happen to behave the same.
            out[key] = value
        else:
            out[f".*__{key}$"] = value
    return out


def _offset_value(spec_offset: Any) -> float | dict[str, float]:
    """Translate the spec's ``offset`` field for absolute-position actions.

    Legacy symbolic values (``"default"``, ``"none"``, ``None``, ``"zero"``)
    all collapse to ``0.0`` — the runtime relies on
    ``use_default_offset`` for the home-pose attractor on ``position``
    / ``velocity`` terms when the user wants joint defaults as the
    reference. Numeric values and ``{joint: number}`` mappings are
    forwarded so the user can author per-joint biases.
    """

    if spec_offset is None or spec_offset in ("default", "none", "zero"):
        return 0.0
    return _coerce_scalar_or_joint_map(spec_offset, field_name="offset")


def _coerce_clip(value: Any) -> dict[str, tuple[float, float]] | None:
    """Project authored final-target bounds using the existing joint namespace."""
    if value is None:
        return None
    if not isinstance(value, dict) or not value:
        raise ActionSpecError(
            "action.clip must be a non-empty per-joint bounds mapping"
        )
    result: dict[str, tuple[float, float]] = {}
    for joint, bounds in value.items():
        if not isinstance(joint, str) or not joint.strip():
            raise ActionSpecError("action.clip keys must be joint names")
        if not isinstance(bounds, list | tuple) or len(bounds) != 2:
            raise ActionSpecError("action.clip bounds must contain [minimum, maximum]")
        if any(
            isinstance(v, bool)
            or not isinstance(v, int | float)
            or not math.isfinite(v)
            for v in bounds
        ):
            raise ActionSpecError("action.clip bounds must be finite numbers")
        low, high = (float(v) for v in bounds)
        if low >= high:
            raise ActionSpecError("action.clip minimum must be less than maximum")
        (name,) = _namespace_actuator_names((joint,))
        if name in result:
            raise ActionSpecError(f"action.clip repeats joint {joint!r}")
        result[name] = (low, high)
    return result


#: Cfg fields that set a built-in action term's policy width, so a
#: build-time ``overrides`` patch may not set them (``locked_actuator_names``
#: does not: locked joints take no action dim).
_LAYOUT_SIZED_ACTION_FIELDS = ("entity_name", "actuator_names")


def _namespace_joint_selector_kwargs(kwargs: Mapping[str, Any]) -> dict[str, Any]:
    """Twin-namespace kwargs that select joints (``*actuator_names`` / ``*joint_names``)."""

    out = dict(kwargs)
    for key, value in kwargs.items():
        if key.endswith(("actuator_names", "joint_names")) and value is not None:
            out[key] = _namespace_actuator_names(
                _coerce_actuator_names(value, allow_empty=True)
            )
    return out


def _namespace_override_patch(patch: Mapping[str, Any]) -> dict[str, Any]:
    """Apply the same bare-joint -> runtime-regex projection to an override."""

    out = _namespace_joint_selector_kwargs(patch)
    for key in ("scale", "offset", "baseline_delta"):
        if isinstance(out.get(key), dict):
            out[key] = _namespace_scale_keys(
                _coerce_scalar_or_joint_map(out[key], field_name=key)
            )
    if isinstance(out.get("params"), Mapping):
        out["params"] = _namespace_joint_selector_kwargs(out["params"])
    return out


def _blocking_fields(action: Mapping[str, Any], *, action_type: str) -> dict[str, Any]:
    """First-class fields of the blocking / rate-limited extension types."""

    fields: dict[str, Any] = {}
    if action_type in BLOCKING_ACTION_TYPES:
        locked = action.get("locked_actuator_names")
        if locked is not None:
            fields["locked_actuator_names"] = _namespace_actuator_names(
                _coerce_actuator_names(locked, allow_empty=True)
            )
        mode = action.get("mode")
        if mode is not None:
            if mode not in ("hard", "soft"):
                raise ActionSpecError("action.mode must be 'hard' or 'soft'")
            fields["mode"] = mode
    span = action.get("continuous_span_rad")
    if span is not None:
        if (
            isinstance(span, bool)
            or not isinstance(span, int | float)
            or not (math.isfinite(span) and span > 0)
        ):
            raise ActionSpecError(
                "action.continuous_span_rad must be a positive finite number"
            )
        fields["continuous_span_rad"] = float(span)
    return fields


def make_action_term_cfg(
    action: dict[str, Any],
    *,
    custom_terms: Mapping[str, Any] | None = None,
    task_package: str | None = None,
) -> Any:
    """Return an mjlab ``ActionTermCfg`` instance for one spec entry.

    Parameters
    ----------
    action:
        One entry from ``ACTION_SPEC["actions"]`` (already normalized
        by the backend). Required keys: ``type``, ``entity``,
        ``target_names_expr``. Optional: ``scale`` (number or
        ``{joint: number}``), ``offset`` (legacy symbolic, number, or
        ``{joint: number}``), ``use_default_offset``,
        ``baseline_delta`` (number or ``{joint: number}``, used by the
        delta types and ``custom``), and the blocking fields
        ``locked_actuator_names`` / ``mode`` / ``continuous_span_rad``.
    custom_terms:
        Explicit override for ``type="custom"`` entries -- a mapping from
        the term ``name`` (preferred) or ``module.symbol`` to either a
        pre-built ``ActionTermCfg`` or a factory
        ``Callable[[dict], ActionTermCfg]``. When the term is not in the
        mapping it is linked from task code instead.
    task_package:
        The package the task is imported as (``tasks.<task_id>``); a custom
        term's ``module`` is resolved relative to it. The generated
        ``actions.py`` passes its own ``__package__``.
    """

    if not isinstance(action, dict):
        raise ActionSpecError("action must be a dict")
    action_type = action.get("type")
    if not isinstance(action_type, str):
        raise ActionSpecError("action.type is required")
    entity = action.get("entity")
    if not isinstance(entity, str) or not entity.strip():
        raise ActionSpecError("action.entity is required")
    actuator_names = _namespace_actuator_names(
        _coerce_actuator_names(
            action.get("target_names_expr"), allow_empty=action_type == "custom"
        )
    )

    scale = _namespace_scale_keys(
        _coerce_scalar_or_joint_map(
            action.get("scale", 1.0), field_name="scale", default=1.0
        )
    )
    clip = _coerce_clip(action.get("clip"))
    if clip is not None and action_type not in {
        "position_delta",
        "position",
        "velocity",
        "effort",
    }:
        raise ActionSpecError(
            f"action.clip is not supported for '{action_type}' actions"
        )
    # Omit entirely for old specs, keeping their constructor contract unchanged.
    clip_kwargs = {"clip": clip} if clip is not None else {}

    def _baseline_delta() -> float | dict[str, float]:
        return _namespace_scale_keys(
            _coerce_scalar_or_joint_map(
                action.get("baseline_delta"),
                field_name="baseline_delta",
                default=0.0,
            )
        )

    if action_type == "custom":
        # Hand the class / factory a term dict whose joint selectors /
        # per-joint maps are already twin-namespaced so it builds the cfg
        # with runtime-correct actuator regexes without re-implementing the
        # projection.
        namespaced_action = dict(action)
        namespaced_action["target_names_expr"] = list(actuator_names)
        if "scale" in action:
            namespaced_action["scale"] = scale
        if action.get("baseline_delta") is not None:
            namespaced_action["baseline_delta"] = _baseline_delta()
        if isinstance(action.get("kwargs"), Mapping):
            namespaced_action["kwargs"] = _namespace_joint_selector_kwargs(
                action["kwargs"]
            )
        return _resolve_custom_action_term(
            namespaced_action, custom_terms=custom_terms, task_package=task_package
        )

    if action_type == "position_delta":
        JointDeltaPositionActionCfg = _load_joint_delta_position_action_cfg()
        return JointDeltaPositionActionCfg(
            entity_name=entity,
            actuator_names=actuator_names,
            scale=scale,
            baseline_delta=_baseline_delta(),
            **clip_kwargs,
        )
    if action_type == "smoothed_position_delta":
        SmoothedJointDeltaPositionActionCfg = (
            _load_smoothed_joint_delta_position_action_cfg()
        )
        return SmoothedJointDeltaPositionActionCfg(
            entity_name=entity,
            actuator_names=actuator_names,
            scale=scale,
            baseline_delta=_baseline_delta(),
        )
    if action_type in BLOCKING_ACTION_TYPES:
        cfg_cls = _load_cyberwave_action_cfg(action_type)
        return cfg_cls(
            entity_name=entity,
            actuator_names=actuator_names,
            scale=scale,
            baseline_delta=_baseline_delta(),
            **_blocking_fields(action, action_type=action_type),
        )
    if action_type == "rate_limited_position":
        if action.get("baseline_delta") is not None:
            raise ActionSpecError(
                "action.baseline_delta is not supported for 'rate_limited_position'"
            )
        cfg_cls = _load_cyberwave_action_cfg(action_type)
        return cfg_cls(
            entity_name=entity,
            actuator_names=actuator_names,
            scale=scale,
            **_blocking_fields(action, action_type=action_type),
        )
    if action_type == "position":
        # Runtime dependency, not installed on the API server.
        from mjlab.envs.mdp.actions import (  # type: ignore[import-not-found]
            JointPositionActionCfg,
        )

        return JointPositionActionCfg(
            entity_name=entity,
            actuator_names=actuator_names,
            scale=scale,
            offset=_namespace_scale_keys(_offset_value(action.get("offset"))),
            use_default_offset=bool(action.get("use_default_offset", False)),
            **clip_kwargs,
        )
    if action_type == "velocity":
        from mjlab.envs.mdp.actions import JointVelocityActionCfg

        return JointVelocityActionCfg(
            entity_name=entity,
            actuator_names=actuator_names,
            scale=scale,
            offset=_namespace_scale_keys(_offset_value(action.get("offset"))),
            **clip_kwargs,
        )
    if action_type == "effort":
        from mjlab.envs.mdp.actions import JointEffortActionCfg

        return JointEffortActionCfg(
            entity_name=entity,
            actuator_names=actuator_names,
            scale=scale,
            offset=_namespace_scale_keys(_offset_value(action.get("offset"))),
            **clip_kwargs,
        )
    raise ActionSpecError(
        f"action.type='{action_type}' is not supported. Allowed: position_delta, "
        "smoothed_position_delta, smoothed_blocking_delta_position, "
        "reanchored_blocking_delta_position, rate_limited_position, position, "
        "velocity, effort, custom."
    )


def _looks_like_action_term_cfg(value: Any) -> bool:
    """Heuristic: a constructed mjlab ``ActionTermCfg`` exposes ``entity_name``.

    Used to tell a pre-built cfg apart from a factory callable in the
    ``custom_terms`` registry -- a factory is ``callable`` but does not
    carry ``entity_name``; a class (``type``) is excluded so it is not
    mistaken for a built cfg.
    """

    return hasattr(value, "entity_name") and not isinstance(value, type)


def _prebuilt_action_code(value: Any) -> Any:
    return type(value) if _looks_like_action_term_cfg(value) else None


def _resolve_custom_action_term(
    action: Mapping[str, Any],
    *,
    custom_terms: Mapping[str, Any] | None,
    task_package: str | None = None,
) -> Any:
    """Resolve a ``type="custom"`` action entry.

    An explicit ``custom_terms`` entry keyed by ``name`` (preferred) or
    ``module.symbol`` wins: a pre-built ``ActionTermCfg`` is returned as-is,
    a factory ``Callable[[dict], ActionTermCfg]`` is called with the
    twin-namespaced term dict. Otherwise the term is linked from task code
    (``module`` relative to ``task_package``) by
    :func:`.term_linker.link_action_term`.
    """

    name = action.get("name")
    module = action.get("module")
    symbol = action.get("symbol")
    dotted = (
        f"{module}.{symbol}"
        if isinstance(module, str) and isinstance(symbol, str)
        else None
    )

    for key in (k for k in (name, dotted) if isinstance(k, str)):
        if custom_terms and key in custom_terms:
            registered = custom_terms[key]
            if callable(registered) and not _looks_like_action_term_cfg(registered):
                return registered(dict(action))
            return registered

    return link_action_term(action, task_package=task_package)


def _iter_action_entries(value: Any, *, field_name: str) -> list[dict[str, Any]]:
    """Coerce ``ACTION_SPEC`` (or a bare ``actions`` list) into a list of dicts.

    Accepts both the persisted top-level shape
    (``{"schema_version": 1, "actions": [...]}``) and a bare list of
    action dicts, so callers can pass either ``bindings.ACTION_SPEC``
    or ``bindings.ACTION_SPEC["actions"]`` without thinking about it.
    """

    if value is None:
        return []
    if isinstance(value, Mapping):
        entries = value.get("actions") or []
    elif isinstance(value, list | tuple):
        entries = list(value)
    else:
        raise ActionSpecError(
            f"{field_name} must be a mapping or list of action dicts, got {type(value).__name__}"
        )
    if not isinstance(entries, list | tuple):
        raise ActionSpecError(
            f"{field_name}.actions must be a list of action dicts, got {type(entries).__name__}"
        )
    out: list[dict[str, Any]] = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, Mapping):
            raise ActionSpecError(
                f"{field_name}.actions[{index}] must be a mapping, got {type(entry).__name__}"
            )
        out.append(dict(entry))
    return out


def make_action_cfgs(
    action_spec: Any,
    *,
    fallback_actions: Iterable[Mapping[str, Any]] | None = None,
    custom_terms: Mapping[str, Any] | None = None,
    overrides: Mapping[str, Mapping[str, Any]] | None = None,
    task_package: str | None = None,
    params: Any = None,
) -> dict[str, Any]:
    """Build ``{action_name: ActionTermCfg}`` from a persisted ``ACTION_SPEC``.

    This is the recommended way for a user-written ``env_cfg.py`` to
    consume the Actions tab output: it loops through the persisted
    entries, calls :func:`make_action_term_cfg` for each, and returns
    the dict mjlab's ``ManagerBasedRlEnvCfg.actions`` expects.

    Parameters
    ----------
    action_spec:
        Either the full top-level dict (``bindings.ACTION_SPEC``) or
        the bare list of action dicts.
    fallback_actions:
        Used when the spec carries no actions (older exports / unset
        Actions tab). Each entry must be a dict in the same shape as
        ``ACTION_SPEC["actions"][i]``.
    custom_terms:
        Explicit override for ``type="custom"`` entries -- a mapping from the
        term ``name`` (preferred) or ``module.symbol`` to either a pre-built
        ``ActionTermCfg`` or a factory ``Callable[[dict], ActionTermCfg]``.
        Wins over linking. A key naming no custom action is ignored (one
        registry may serve several task variants); when it looks meant for a
        term that was linked from code instead -- a pre-built cfg of the same
        class, or a near-miss of the term's key -- an
        :class:`UnmatchedCustomTermWarning` says so.
    overrides:
        ``{action_name: {field: value}}`` patched onto the built cfg
        (``dataclasses.replace`` semantics; bare joint names in
        ``*actuator_names`` / ``*joint_names`` values and per-joint
        ``scale`` / ``offset`` / ``baseline_delta`` keys are twin-namespaced).
        An unknown action name or field raises :class:`TermLinkError`.
        ``entity_name`` / ``actuator_names`` on a built-in (non-``custom``)
        action raise :class:`ActionSpecError`: they set its policy width,
        which the exported layout sizes from the spec.
    task_package:
        Package the task is imported as; custom ``module`` references are
        resolved relative to it. The generated ``actions.py`` passes
        ``__package__``.
    params:
        The task's ``TaskParams`` (``params.load_params()``), substituted for
        ``"params.<name>"`` markers in term ``kwargs`` and ``scale``. Only
        required when the spec holds markers; a marker without it raises
        :class:`TermLinkError` ("... call with params=P").

    Returns
    -------
    dict[str, ActionTermCfg]
        Mapping keyed by the action's ``name`` field.
    """

    action_spec = resolve_spec_params(
        action_spec, params, family="action", where="action_spec"
    )
    entries = _iter_action_entries(action_spec, field_name="action_spec")
    if not entries and fallback_actions is not None:
        fallback_actions = resolve_spec_params(
            list(fallback_actions), params, family="action", where="fallback_actions"
        )
        for entry in fallback_actions:
            if not isinstance(entry, Mapping):
                raise ActionSpecError("fallback_actions entries must be action dicts")
            entries.append(dict(entry))

    if not entries:
        raise ActionSpecError(
            "action_spec has no actions and no fallback_actions were "
            "provided. Author at least one action in the Cyberwave "
            "editor or pass `fallback_actions=` for older exports."
        )

    known_custom_keys = custom_term_keys(entries)
    out: dict[str, Any] = {}
    seen: set[str] = set()
    for index, entry in enumerate(entries):
        name = entry.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ActionSpecError(
                f"action_spec.actions[{index}].name must be a non-empty string"
            )
        if name in seen:
            raise ActionSpecError(
                f"action_spec.actions[{index}].name='{name}' is duplicated"
            )
        seen.add(name)
        breadcrumb = f"action_spec.actions[{index}] (name='{name}')"
        try:
            out[name] = make_action_term_cfg(
                dict(entry), custom_terms=custom_terms, task_package=task_package
            )
            check_unmatched_custom_terms(
                entry,
                out[name],
                custom_terms=custom_terms,
                known_keys=known_custom_keys,
                family="action",
                code_of=_prebuilt_action_code,
                breadcrumb=breadcrumb,
            )
        except TermLinkError as exc:
            exc.add_breadcrumb(breadcrumb)
            raise
        except ActionSpecError as exc:
            raise ActionSpecError(f"{breadcrumb}: {exc}") from exc

    patches = check_override_keys(overrides, list(out), family="action")
    types_by_name = {entry.get("name"): entry.get("type") for entry in entries}
    for name, patch in patches.items():
        width_keys = sorted(set(_LAYOUT_SIZED_ACTION_FIELDS) & set(patch))
        if width_keys and types_by_name.get(name) != "custom":
            # A built-in term's policy width is its ``actuator_names`` matched
            # on ``entity_name``, and the exported layout (``previous_action``
            # dims, the default adapter's action size) is sized from the
            # spec's ``entity`` / ``target_names_expr``. A ``custom`` term
            # owns its width (its spec ``dim``), so it is left alone.
            raise ActionSpecError(
                f"overrides[{name!r}] may not set {width_keys}; the exported "
                "layout sizes this action from the spec. Change the action's "
                "entity / target_names_expr on the Actions tab instead."
            )
        out[name] = apply_cfg_overrides(
            out[name],
            _namespace_override_patch(patch),
            family="action",
            term_name=name,
        )
    return out
