"""Runtime adapter: turn ``OBSERVATION_SPEC`` into mjlab ``ObservationGroupCfg``.

This module is **execution-only**, mirroring its sibling
:mod:`.action_specs`. Authoring (term catalogue, joint/body pickers,
validation rules) lives in the Cyberwave backend/frontend. The
persisted ``OBSERVATION_SPEC`` that the Observations tab exports is
consumed here at runtime so a user-written ``env_cfg.py`` does not have
to hand-roll the ``ObservationGroupCfg(terms={...})`` skeleton.

Exported task layout (see backend
``src.lib.rl_task_specs.validators.normalize_observation_spec``)::

    scene_bindings.OBSERVATION_SPEC = {
        "schema_version": 1,
        "groups": {
            "policy": {
                "concatenate_terms": True,
                "enable_corruption": False,
                "terms": [
                    {"name": "joint_pos", "type": "joint_position",
                     "entity": "robot", "target_names_expr": [".*"]},
                    {"name": "actions", "type": "previous_action"},
                    {"name": "wrist_depth", "type": "camera",
                     "sensor": "robot__wrist_cam", "data_type": "depth"},
                    {"name": "ee_to_cube", "type": "custom",
                     "module": "env_cfg", "symbol": "ee_to_cube"},
                ],
            },
            ...
        },
    }

The adapter does **not** know about ``mdp.joint_pos_rel`` /
``SceneEntityCfg(...)`` wiring (those are environment-specific); those are
injected by the caller through small resolvers (the generated
``observations.py`` passes the standard ones). ``custom`` terms are linked
from task code by :mod:`.term_linker`: ``module`` is imported relative to
``task_package`` (conventionally ``custom/observations/<name>.py``) and
``kind`` (``function`` / ``class`` / ``factory`` / ``cfg``) decides how the
symbol becomes an ``ObservationTermCfg``.

Per-term ``scale`` / ``clip`` / ``noise_std`` / ``history_length`` /
``flatten_history_dim`` from the spec are applied to every built term (only
where the resolver left the field unset). ``noise_std`` becomes a Gaussian
``NoiseCfg``, which mjlab only samples when the group has
``enable_corruption``.

Usage from a user-written ``env_cfg.py`` inside the unpacked task is the
generated ``observations.py``::

    from .observations import make_observations

    observations = make_observations(
        overrides={"ee_to_cube": {"params": {"asset_name": "robot"}}},
    )

``custom_terms={name_or_module.symbol: cfg_or_factory}`` is still accepted as
an explicit override that wins over linking.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Mapping, MutableMapping
from typing import Any

from .term_linker import (
    TermLinkError,
    UnmatchedCustomTermWarning,
    apply_cfg_overrides,
    check_override_keys,
    check_unmatched_custom_terms,
    custom_term_keys,
    link_observation_term,
    resolve_spec_params,
)

__all__ = [
    "LINK_COMPONENT_PER_LINK_INDICES",
    "ObservationLayoutError",
    "ObservationSpecError",
    "TermLinkError",
    "make_observation_groups",
    "resolve_link_component_indices",
    "resolve_term_slice",
    "resolve_terms_slice_indices",
    "select_terms_from_flat",
]


# Per-link channel layout produced by mjlab for each ``link_observation``
# source. Indices reference the columns mjlab returns for a single link
# row, before Cyberwave applies the user-selected ``components`` filter:
#
#   - ``source="pose"``  → ``(x, y, z, qw, qx, qy, qz)``   → 7 columns
#   - ``source="twist"`` → ``(vx, vy, vz, wx, wy, wz)``    → 6 columns
#
# ``quat`` packs the full ``(qw, qx, qy, qz)`` tuple so picking it
# contributes a contiguous 4-channel slice; the other components are
# scalar axes. Keeping the table here means user-written resolvers can
# call :func:`resolve_link_component_indices` to compute the
# ``index_select`` they need without re-deriving the layout.
LINK_COMPONENT_PER_LINK_INDICES: dict[str, dict[str, tuple[int, ...]]] = {
    "pose": {
        "x": (0,),
        "y": (1,),
        "z": (2,),
        "quat": (3, 4, 5, 6),
    },
    "twist": {
        "x": (0,),
        "y": (1,),
        "z": (2,),
        "rx": (3,),
        "ry": (4,),
        "rz": (5,),
    },
}


def resolve_link_component_indices(
    source: str,
    components: list[str] | tuple[str, ...] | None,
) -> tuple[int, ...]:
    """Return the per-link column indices that satisfy ``components``.

    Environment-specific link-term resolvers use this to slice the
    full ``(num_links, per_link_dim)`` tensor mjlab produces down to
    just the user-selected axes. Index order matches the order
    components appear in the spec, which the validator normalises to
    the canonical per-source order so downstream tensors are
    deterministic regardless of how the spec was authored.

    ``components=None`` (or an empty list) means "keep every axis" and
    returns the full per-link slice.
    """

    layout = LINK_COMPONENT_PER_LINK_INDICES.get(source)
    if layout is None:
        raise ObservationSpecError(
            f"resolve_link_component_indices: unknown source {source!r}. "
            f"Allowed: {sorted(LINK_COMPONENT_PER_LINK_INDICES)}"
        )
    if not components:
        out: list[int] = []
        for axis in layout.values():
            out.extend(axis)
        return tuple(out)
    out = []
    for component in components:
        axis = layout.get(component)
        if axis is None:
            raise ObservationSpecError(
                f"resolve_link_component_indices: component {component!r} is "
                f"not valid for source={source!r}. Allowed: {sorted(layout)}"
            )
        out.extend(axis)
    return tuple(out)


class ObservationSpecError(RuntimeError):
    """Raised when an exported ``OBSERVATION_SPEC`` cannot be mapped to mjlab."""


class ObservationLayoutError(RuntimeError):
    """Raised when an ``OBSERVATION_LAYOUT`` cannot resolve a requested term.

    The graph builder writes layout-aware ``observation_input`` nodes
    that reference observation terms by name. The runtime adapter calls
    :func:`resolve_term_slice` / :func:`resolve_terms_slice_indices` to
    map those references back to flat tensor slices; missing or
    unknown-size terms raise this error with a precise message.
    """


def _group_layout(
    layout: Mapping[str, Any] | None, group_name: str
) -> Mapping[str, Any]:
    if not isinstance(layout, Mapping):
        raise ObservationLayoutError(
            f"observation_layout must be a mapping; got {type(layout).__name__}"
        )
    group = layout.get(group_name)
    if not isinstance(group, Mapping):
        raise ObservationLayoutError(
            f"observation_layout has no group named '{group_name}'"
        )
    return group


def resolve_term_slice(
    layout: Mapping[str, Any] | None,
    *,
    group: str,
    term: str,
) -> tuple[int, int]:
    """Return the ``(start, end)`` slice of a flat observation tensor.

    Raises :class:`ObservationLayoutError` when the layout has no entry
    for the requested term or when the entry has unknown dimensions
    (in which case the graph builder must collect an explicit shape).
    """

    group_layout = _group_layout(layout, group)
    terms = group_layout.get("terms")
    if not isinstance(terms, Mapping):
        raise ObservationLayoutError(
            f"observation_layout['{group}'].terms must be a mapping"
        )
    entry = terms.get(term)
    if not isinstance(entry, Mapping):
        raise ObservationLayoutError(
            f"observation_layout['{group}'] has no term named '{term}'"
        )
    start = entry.get("start")
    end = entry.get("end")
    if not isinstance(start, int) or not isinstance(end, int):
        raise ObservationLayoutError(
            f"observation_layout['{group}'].terms['{term}'] has no resolved "
            "start/end offsets; the term either has unknown dimensions or "
            "non-contiguous predecessors. Supply an explicit dimension on "
            "the matching observation_input node, or reorder the terms so "
            "every earlier term has a known size."
        )
    return start, end


def resolve_terms_slice_indices(
    layout: Mapping[str, Any] | None,
    *,
    group: str,
    terms: list[str],
) -> list[int]:
    """Return the flat indices selected by ``terms`` in order.

    The runtime uses this to materialise an ``index_select`` that
    routes a contiguous subset of the observation tensor into a graph
    input node, preserving the term order the user authored.
    """

    out: list[int] = []
    for term in terms:
        start, end = resolve_term_slice(layout, group=group, term=term)
        out.extend(range(start, end))
    return out


def select_terms_from_flat(
    tensor: Any,
    layout: Mapping[str, Any] | None,
    *,
    group: str,
    terms: list[str],
    last_dim: int = -1,
) -> Any:
    """Slice ``tensor`` along ``last_dim`` to keep only ``terms``.

    Works for any tensor type that supports ``__getitem__`` with a
    list of indices on the final dim — including numpy arrays and
    torch tensors. We avoid an explicit ``torch`` import here so the
    helper stays usable from the Cyberwave backend's compile-validation
    paths where torch is not necessarily installed.
    """

    indices = resolve_terms_slice_indices(layout, group=group, terms=terms)
    if last_dim == -1:
        return tensor[..., indices]
    slicer: list[Any] = [slice(None)] * tensor.ndim
    slicer[last_dim] = indices
    return tensor[tuple(slicer)]


# Resolver signatures:
#   resolver(term_dict) -> ObservationTermCfg
# The term_dict is the already-normalized backend payload (see
# ``observation_spec.groups[group].terms[i]``). Resolvers must return
# an mjlab-shaped ObservationTermCfg-like object; the adapter never
# inspects the result beyond the ``scale``/``clip``/noise overlay below.
TermResolver = Callable[[Mapping[str, Any]], Any]


_STANDARD_TYPES = frozenset(
    {
        "joint_position",
        "joint_velocity",
        "joint_effort",
        "link_observation",
        "previous_action",
        "camera",
        "custom",
    }
)


def _coerce_groups(observation_spec: Any) -> dict[str, dict[str, Any]]:
    """Pull the ``groups`` mapping out of the spec, allowing several shapes."""

    if observation_spec is None:
        return {}
    if isinstance(observation_spec, Mapping):
        groups = observation_spec.get("groups") or {}
    else:
        raise ObservationSpecError(
            f"observation_spec must be a mapping with a 'groups' key, got {type(observation_spec).__name__}"
        )
    if not isinstance(groups, Mapping):
        raise ObservationSpecError(
            f"observation_spec.groups must be a mapping, got {type(groups).__name__}"
        )
    out: dict[str, dict[str, Any]] = {}
    for name, value in groups.items():
        if not isinstance(value, Mapping):
            raise ObservationSpecError(
                f"observation_spec.groups[{name!r}] must be a mapping"
            )
        out[str(name)] = dict(value)
    return out


#: Term cfg fields the exported ``OBSERVATION_LAYOUT`` is sized from, so a
#: build-time ``overrides`` patch may not set them.
_LAYOUT_SIZED_OBSERVATION_FIELDS = ("history_length", "flatten_history_dim")


def _apply_overlay(term_cfg: Any, term: Mapping[str, Any]) -> None:
    """Forward optional scale / clip / noise_std / history fields from the spec.

    Only fills attributes the resolver left unset (``None``) so a user
    resolver can still hard-code an override when it wants to. The exception
    is history: ``history_length`` and ``flatten_history_dim`` size the
    exported ``OBSERVATION_LAYOUT``, so when the spec declares a history, a
    cfg that sets a different ``history_length`` (or, at the same length, a
    different ``flatten_history_dim``; with no history of its own, a
    ``flatten_history_dim=False`` the spec does not imply) is refused. A cfg
    history the spec does not declare is left as the cfg set it.
    """

    scale = term.get("scale")
    if scale is not None and getattr(term_cfg, "scale", None) is None:
        with contextlib.suppress(TypeError, ValueError):
            term_cfg.scale = float(scale)

    clip = term.get("clip")
    if (
        clip is not None
        and isinstance(clip, list | tuple)
        and len(clip) == 2
        and getattr(term_cfg, "clip", None) is None
    ):
        with contextlib.suppress(TypeError, ValueError):
            term_cfg.clip = (float(clip[0]), float(clip[1]))

    # History: mjlab keeps the last ``history_length`` frames of the term
    # and (by default) flattens them into the feature dim, so the term's
    # width becomes ``history_length * dim`` -- the exported
    # ``OBSERVATION_LAYOUT`` accounts for that. The two fields travel as a
    # pair: a resolver that set its own ``history_length`` keeps its own
    # ``flatten_history_dim`` too (mjlab defaults it to True, so "unset" is
    # not detectable on the flag alone) -- but when the spec also declares a
    # history, both fields must agree with it.
    history_length = term.get("history_length")
    existing_history = getattr(term_cfg, "history_length", 0) or 0
    spec_history = (
        history_length
        if isinstance(history_length, int)
        and not isinstance(history_length, bool)
        and history_length > 0
        else 0
    )
    if spec_history and existing_history and existing_history != spec_history:
        # The cfg (a linked ``cfg`` / ``factory`` term, a ``custom_terms``
        # entry or a resolver) already sets a different history. Keeping
        # either value silently leaves the exported OBSERVATION_LAYOUT, sized
        # from the spec, disagreeing with the built term.
        raise ObservationSpecError(
            f"the term cfg sets history_length={existing_history!r} but the "
            f"spec declares history_length={spec_history}; the exported "
            f"OBSERVATION_LAYOUT sizes this term from the spec. Declare the "
            "history in the spec only and drop it from the cfg -- clearing it "
            "from the spec instead leaves the layout unstacked and mismatched."
        )
    # What the SPEC implies, which is what the exported OBSERVATION_LAYOUT was
    # sized with: flattened unless the spec says otherwise.
    spec_flatten = term.get("flatten_history_dim")
    wanted_flatten = spec_flatten if isinstance(spec_flatten, bool) else True
    existing_flatten = bool(getattr(term_cfg, "flatten_history_dim", True))
    # Equal lengths still disagree on width unless they agree on flattening.
    # With no cfg history the cfg's flag only matters once the spec's history
    # is written onto it, and only an explicit False is the cfg's own choice
    # (mjlab defaults it to True, so True is indistinguishable from unset):
    # keeping that False would build a 2-D term under a flat layout, and
    # overwriting it would silently drop the author's choice.
    if (
        spec_history
        and existing_flatten != wanted_flatten
        and (existing_history == spec_history or not existing_flatten)
    ):
        raise ObservationSpecError(
            f"the term cfg sets flatten_history_dim={existing_flatten!r} "
            f"but the spec implies flatten_history_dim={wanted_flatten!r}; "
            "the exported OBSERVATION_LAYOUT sizes this term from the spec. "
            "Declare the history (and flatten_history_dim) in the spec "
            "only and drop it from the cfg."
        )
    if spec_history and not existing_history:
        # Not best-effort like scale / clip: the exported OBSERVATION_LAYOUT
        # already sizes this term as ``history_length * dim``, so a dropped
        # assignment would be a silent width mismatch.
        try:
            term_cfg.history_length = spec_history
            if isinstance(spec_flatten, bool) and hasattr(
                term_cfg, "flatten_history_dim"
            ):
                term_cfg.flatten_history_dim = spec_flatten
        except (AttributeError, TypeError) as exc:
            raise ObservationSpecError(
                f"history_length={spec_history} cannot be set on "
                f"{type(term_cfg).__name__} ({exc}); the exported "
                "OBSERVATION_LAYOUT sizes this term as history_length * dim. "
                "Drop the history from the spec or return a mutable cfg."
            ) from exc

    # ``noise_std`` -> additive zero-mean Gaussian noise. mjlab only samples
    # it when the group has ``enable_corruption=True``.
    noise_std = term.get("noise_std")
    if (
        isinstance(noise_std, int | float)
        and not isinstance(noise_std, bool)
        and noise_std > 0
        and hasattr(term_cfg, "noise")
        and getattr(term_cfg, "noise", None) is None
    ):
        term_cfg.noise = _gaussian_noise_cfg(float(noise_std))


def _gaussian_noise_cfg(std: float) -> Any:
    try:
        from mjlab.utils.noise import (  # type: ignore[import-not-found]
            GaussianNoiseCfg,
        )
    except ImportError as exc:
        # Only reached once the term cfg has a ``noise`` field, i.e. mjlab
        # supplied the cfg class: a missing noise module is a broken runtime,
        # and dropping the setting would train on clean readings unnoticed.
        raise ObservationSpecError(
            f"noise_std is set but mjlab.utils.noise.GaussianNoiseCfg could not "
            f"be imported ({exc}); drop noise_std from the spec or fix the "
            "runtime image"
        ) from exc
    return GaussianNoiseCfg(mean=0.0, std=std)


def _resolve_custom_term(
    term: Mapping[str, Any],
    *,
    custom_terms: Mapping[str, Any] | None,
    task_package: str | None = None,
    term_cfg_cls: Any | None = None,
) -> Any:
    """Resolve a ``custom`` observation term.

    An explicit ``custom_terms`` entry keyed by ``name`` (preferred) or
    ``module.symbol`` wins: a pre-built ``ObservationTermCfg`` is used as-is,
    a factory callable is called with the raw term dict. Otherwise the term is
    linked from task code (``module`` relative to ``task_package``) by
    :func:`.term_linker.link_observation_term`.
    """

    name = term.get("name")
    module = term.get("module")
    symbol = term.get("symbol")
    dotted = (
        f"{module}.{symbol}"
        if isinstance(module, str) and isinstance(symbol, str)
        else None
    )

    for key in (k for k in (name, dotted) if isinstance(k, str)):
        if custom_terms and key in custom_terms:
            registered = custom_terms[key]
            if callable(registered) and not _looks_like_term_cfg(registered):
                return registered(term)
            return registered

    return link_observation_term(
        term, task_package=task_package, term_cfg_cls=term_cfg_cls
    )


def _looks_like_term_cfg(value: Any) -> bool:
    """Heuristic: a constructed mjlab ``ObservationTermCfg`` exposes ``func``."""

    return hasattr(value, "func") and not isinstance(value, type)


def _prebuilt_observation_code(value: Any) -> Any:
    return getattr(value, "func", None) if _looks_like_term_cfg(value) else None


def make_observation_groups(
    observation_spec: Any,
    *,
    joint_term_resolver: TermResolver,
    link_term_resolver: TermResolver | None = None,
    camera_term_resolver: TermResolver | None = None,
    previous_action_resolver: TermResolver | None = None,
    custom_terms: Mapping[str, Any] | None = None,
    fallback_groups: Mapping[str, Any] | None = None,
    group_cfg_cls: Any | None = None,
    required_groups: Mapping[str, str] | None = None,
    nan_policy: str = "error",
    nan_check_per_term: bool = True,
    task_package: str | None = None,
    overrides: Mapping[str, Mapping[str, Any]] | None = None,
    term_cfg_cls: Any | None = None,
    params: Any = None,
) -> dict[str, Any]:
    """Build ``{group_name: ObservationGroupCfg}`` from a persisted spec.

    Parameters
    ----------
    observation_spec:
        ``bindings.OBSERVATION_SPEC`` (or any compatible mapping). May
        be ``None`` / empty, in which case ``fallback_groups`` is used.
    joint_term_resolver:
        Required. Called for terms of type ``joint_position`` /
        ``joint_velocity`` / ``joint_effort``. Receives the normalized
        term dict (``{"name", "type", "entity", "target_names_expr",
        ...}``) and must return an mjlab ``ObservationTermCfg``.
    link_term_resolver:
        Called for ``link_observation`` terms. Optional; raising
        ``ObservationSpecError`` is preferred over silently dropping
        these terms.
    camera_term_resolver:
        Called for ``camera`` terms.
    previous_action_resolver:
        Called for ``previous_action`` terms. If not provided, the
        adapter raises a clear error so the user knows to wire
        ``mdp.last_action``.
    custom_terms:
        Explicit override: mapping from term name (or ``module.symbol``) to
        either a pre-built ``ObservationTermCfg`` or a factory
        ``Callable[[dict], ObservationTermCfg]``. Wins over linking. A key
        naming no custom term is ignored (one registry may serve several task
        variants); when it looks meant for a term that was linked from code
        instead -- a pre-built cfg with the same ``func``, or a near-miss of
        the term's key -- an :class:`UnmatchedCustomTermWarning` says so.
    fallback_groups:
        Used verbatim when ``observation_spec`` has no groups. Should
        already be ``{name: ObservationGroupCfg}`` -- the adapter does
        not wrap them.
    group_cfg_cls:
        Override for the mjlab ``ObservationGroupCfg`` class. The
        default lazy-imports
        ``mjlab.managers.observation_manager.ObservationGroupCfg`` so
        backend compile checks (which do not have mjlab installed) do
        not pay the import cost.
    required_groups:
        Optional ``{group_name: fallback_group_name}`` map applied
        after the spec is materialised. When the editor uses the
        shared-observation mode it only persists ``groups.policy``;
        passing ``required_groups={"critic": "policy"}`` reuses the
        policy group so the rlmodule heads consume the same tensor.
        The default is ``{"critic": "policy"}``; pass ``{}`` to
        disable aliasing entirely.
    task_package:
        Package the task is imported as; ``custom`` terms' ``module`` is
        resolved relative to it. The generated ``observations.py`` passes
        ``__package__``.
    overrides:
        ``{term_name: {field: value}}`` patched onto the built term cfg in
        every group that has it (``params`` is merged, other fields replaced).
        An unknown term name or field raises :class:`TermLinkError`.
        ``history_length`` / ``flatten_history_dim`` raise
        :class:`ObservationSpecError`: the exported ``OBSERVATION_LAYOUT``
        sizes the term from the spec, so declare them there.
    term_cfg_cls:
        Override for mjlab's ``ObservationTermCfg`` used when linking
        ``function`` / ``class`` custom terms (tests).
    params:
        The task's ``TaskParams`` (``params.load_params()``), substituted for
        ``"params.<name>"`` markers in term ``kwargs``. Only required when
        the spec holds markers; a marker without it raises
        :class:`TermLinkError` ("... call with params=P").
    """

    if joint_term_resolver is None:  # type: ignore[truthy-function]
        raise ObservationSpecError(
            "joint_term_resolver is required (joint terms need environment-specific SceneEntityCfg wiring)."
        )

    observation_spec = resolve_spec_params(
        observation_spec, params, family="observation", where="observation_spec"
    )
    groups = _coerce_groups(observation_spec)
    if not groups:
        if fallback_groups is None:
            raise ObservationSpecError(
                "observation_spec has no groups and no `fallback_groups` "
                "were provided. Author at least one group in the "
                "Cyberwave editor or pass `fallback_groups=` for older "
                "exports."
            )
        return dict(fallback_groups)

    if group_cfg_cls is None:
        from mjlab.managers.observation_manager import (
            ObservationGroupCfg,
        )

        group_cfg_cls = ObservationGroupCfg

    all_term_names = [
        str(term.get("name"))
        for payload in groups.values()
        for term in (payload.get("terms") or [])
        if isinstance(term, Mapping) and isinstance(term.get("name"), str)
    ]
    patches = check_override_keys(overrides, all_term_names, family="observation")
    known_custom_keys = custom_term_keys(
        term
        for payload in groups.values()
        for term in (payload.get("terms") or [])
        if isinstance(term, Mapping)
    )

    out: dict[str, Any] = {}
    for group_name, group_payload in groups.items():
        terms_raw = group_payload.get("terms") or []
        if not isinstance(terms_raw, list):
            raise ObservationSpecError(
                f"observation_spec.groups[{group_name!r}].terms must be a list"
            )
        built: MutableMapping[str, Any] = {}
        for index, term in enumerate(terms_raw):
            if not isinstance(term, Mapping):
                raise ObservationSpecError(
                    f"observation_spec.groups[{group_name!r}].terms[{index}] must be a mapping"
                )
            name = term.get("name")
            if not isinstance(name, str) or not name.strip():
                raise ObservationSpecError(
                    f"observation_spec.groups[{group_name!r}].terms[{index}].name must be a non-empty string"
                )
            term_type = term.get("type")
            term_dict = dict(term)

            if term_type not in _STANDARD_TYPES:
                raise ObservationSpecError(
                    f"observation_spec.groups[{group_name!r}].terms[{index}].type="
                    f"'{term_type}' is not supported. Allowed: "
                    f"{sorted(_STANDARD_TYPES)}."
                )

            breadcrumb = f"observation_spec.groups[{group_name!r}].terms[{index}] (name='{name}', type='{term_type}')"

            try:
                if term_type in ("joint_position", "joint_velocity", "joint_effort"):
                    cfg = joint_term_resolver(term_dict)
                elif term_type == "link_observation":
                    if link_term_resolver is None:
                        raise ObservationSpecError(
                            f"{breadcrumb} requires `link_term_resolver=`"
                        )
                    cfg = link_term_resolver(term_dict)
                elif term_type == "camera":
                    if camera_term_resolver is None:
                        raise ObservationSpecError(
                            f"{breadcrumb} requires `camera_term_resolver=`"
                        )
                    cfg = camera_term_resolver(term_dict)
                elif term_type == "previous_action":
                    if previous_action_resolver is None:
                        raise ObservationSpecError(
                            f"{breadcrumb} requires `previous_action_resolver=` "
                            "so the adapter can wire mdp.last_action."
                        )
                    cfg = previous_action_resolver(term_dict)
                else:
                    cfg = _resolve_custom_term(
                        term_dict,
                        custom_terms=custom_terms,
                        task_package=task_package,
                        term_cfg_cls=term_cfg_cls,
                    )
                    check_unmatched_custom_terms(
                        term_dict,
                        cfg,
                        custom_terms=custom_terms,
                        known_keys=known_custom_keys,
                        family="observation",
                        code_of=_prebuilt_observation_code,
                        breadcrumb=breadcrumb,
                    )
            except TermLinkError as exc:
                exc.add_breadcrumb(breadcrumb)
                raise
            except ObservationSpecError:
                raise
            except UnmatchedCustomTermWarning:
                # Escalated with ``simplefilter("error", ...)``, as its
                # docstring suggests; it already names the term, so it
                # propagates as-is, like on the action and command paths.
                raise
            except Exception as exc:
                raise ObservationSpecError(f"{breadcrumb}: {exc}") from exc

            if cfg is None:
                raise ObservationSpecError(
                    f"{breadcrumb} resolver returned None; expected an ObservationTermCfg-like object."
                )
            try:
                _apply_overlay(cfg, term_dict)
            except ObservationSpecError as exc:
                raise ObservationSpecError(f"{breadcrumb}: {exc}") from exc
            if name in patches:
                # The exported OBSERVATION_LAYOUT sizes this term's history
                # from the spec, so the two history fields are not patchable
                # at build time -- the same mismatch ``_apply_overlay``
                # refuses when a resolver or a linked cfg causes it.
                history_keys = sorted(
                    set(_LAYOUT_SIZED_OBSERVATION_FIELDS) & set(patches[name])
                )
                if history_keys:
                    raise ObservationSpecError(
                        f"{breadcrumb}: overrides may not set {history_keys}; "
                        "the exported OBSERVATION_LAYOUT sizes this term's "
                        "history from the spec. Declare history_length / "
                        "flatten_history_dim on the observation term instead."
                    )
                cfg = apply_cfg_overrides(
                    cfg, patches[name], family="observation", term_name=name
                )
            if name in built:
                raise ObservationSpecError(
                    f"observation_spec.groups[{group_name!r}].terms[{index}].name='{name}' is duplicated"
                )
            built[name] = cfg

        concatenate = bool(group_payload.get("concatenate_terms", True))
        enable_corruption = bool(group_payload.get("enable_corruption", False))
        out[group_name] = group_cfg_cls(
            terms=dict(built),
            concatenate_terms=concatenate,
            enable_corruption=enable_corruption,
            nan_policy=nan_policy,
            nan_check_per_term=nan_check_per_term,
        )

    # Apply shared-observation aliasing: when a consumer asks for a
    # group that wasn't authored (typical case: the editor uses shared
    # mode so only ``policy`` is persisted, but the runtime expects a
    # ``critic`` group too), reuse the fallback group. The dict-based
    # alias keeps the call sites unchanged from the asymmetric case.
    aliases = {"critic": "policy"} if required_groups is None else dict(required_groups)
    for target, source in aliases.items():
        if target in out:
            continue
        if source not in out:
            continue
        out[target] = out[source]
    return out
