"""Runtime adapter: turn ``TRAINING_COMMAND_SPEC`` / ``INFERENCE_COMMAND_SPEC``
into mjlab command cfgs.

This module is **execution-only**, mirroring :mod:`.action_specs` and
:mod:`.observation_specs`. Every command term is code-backed: a
``{"name", "type": "custom", "module", "symbol", "kind", "kwargs",
"resampling_time_range", "debug_vis"}`` entry whose ``module`` (relative to the
task package, conventionally ``custom/commands/<name>.py``) holds a
``CommandTermCfg`` class, a factory returning one, or a module-level cfg
instance. :mod:`.term_linker` resolves it when the env factory runs.

Usage from a user-written ``env_cfg.py`` inside the unpacked task::

    from .scene_bindings import INFERENCE_COMMAND_SPEC, TRAINING_COMMAND_SPEC
    from .task_export.command_specs import (
        make_command_cfgs,
        make_inference_command_cfgs,
    )

    def make_env_cfg(*, num_envs: int = 1):
        commands = make_command_cfgs(
            TRAINING_COMMAND_SPEC, task_package=__package__
        )
        inference_commands = make_inference_command_cfgs(
            INFERENCE_COMMAND_SPEC, task_package=__package__
        )
        ...

Linking is lazy, so the command class may live in ``env_cfg.py`` itself
(``module: "env_cfg"``) or import from it (``from ..env_cfg import ...``)
without a circular-import problem: by the time the factory runs, ``env_cfg`` is
fully imported.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .term_linker import (
    TermLinkError,
    apply_cfg_overrides,
    check_override_keys,
    check_unmatched_custom_terms,
    custom_term_keys,
    link_command_term,
    resolve_spec_params,
)

__all__ = [
    "CommandSpecError",
    "TermLinkError",
    "make_command_cfgs",
    "make_inference_command_cfgs",
]


class CommandSpecError(RuntimeError):
    """Raised when a persisted command spec cannot be mapped to mjlab."""


def _iter_command_entries(spec: Any, *, field_name: str) -> list[dict[str, Any]]:
    if spec is None:
        return []
    if isinstance(spec, Mapping):
        entries = spec.get("commands") or []
    elif isinstance(spec, list | tuple):
        entries = list(spec)
    else:
        raise CommandSpecError(
            f"{field_name} must be a mapping or list of command dicts, "
            f"got {type(spec).__name__}"
        )
    if not isinstance(entries, list | tuple):
        raise CommandSpecError(f"{field_name}.commands must be a list")
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, entry in enumerate(entries):
        if not isinstance(entry, Mapping):
            raise CommandSpecError(f"{field_name}.commands[{index}] must be a mapping")
        name = entry.get("name")
        if not isinstance(name, str) or not name.strip():
            raise CommandSpecError(
                f"{field_name}.commands[{index}].name must be a non-empty string"
            )
        if name in seen:
            raise CommandSpecError(
                f"{field_name}.commands[{index}].name={name!r} is duplicated"
            )
        seen.add(name)
        out.append(dict(entry))
    return out


def _prebuilt_command_code(value: Any) -> Any:
    # A factory is callable and a bare class is refused on use; anything else
    # registered is a built ``CommandTermCfg``.
    if value is None or callable(value) or isinstance(value, type):
        return None
    return type(value)


def _resolve_custom_command(
    term: Mapping[str, Any],
    *,
    custom_terms: Mapping[str, Any] | None,
    task_package: str | None,
) -> Any:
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
            if isinstance(registered, type):
                raise TermLinkError(
                    f"custom_terms[{key!r}] is the class {registered.__name__}; "
                    "pass a built CommandTermCfg instance or a factory "
                    "`f(term) -> cfg`",
                    family="command",
                    term_name=name if isinstance(name, str) else None,
                    module=module if isinstance(module, str) else None,
                    symbol=symbol if isinstance(symbol, str) else None,
                )
            if not callable(registered):
                return registered
            return registered(dict(term))
    return link_command_term(term, task_package=task_package)


def make_command_cfgs(
    command_spec: Any,
    *,
    task_package: str | None = None,
    overrides: Mapping[str, Mapping[str, Any]] | None = None,
    custom_terms: Mapping[str, Any] | None = None,
    field_name: str = "command_spec",
    params: Any = None,
) -> dict[str, Any]:
    """Build ``{command_name: CommandTermCfg}`` from a persisted command spec.

    Parameters
    ----------
    command_spec:
        ``scene_bindings.TRAINING_COMMAND_SPEC`` (or ``INFERENCE_COMMAND_SPEC``)
        or a bare list of command dicts. ``None`` / ``{}`` yields ``{}``.
    task_package:
        Package the task is imported as; ``module`` is resolved relative to it.
        Pass ``__package__`` from ``env_cfg.py``.
    overrides:
        ``{command_name: {field: value}}`` patched onto the built cfg
        (``dataclasses.replace`` semantics). An unknown command name or field
        raises :class:`TermLinkError`.
    custom_terms:
        Explicit override ``{name_or_module.symbol: cfg_or_factory}`` that wins
        over linking. A key naming no command is ignored; when it looks meant
        for a command that was linked from code instead -- a pre-built cfg of
        the same class, or a near-miss of the command's key -- an
        :class:`UnmatchedCustomTermWarning` says so.
    params:
        The task's ``TaskParams`` (``params.load_params()``), substituted for
        ``"params.<name>"`` markers in command ``kwargs``. Only required when
        the spec holds markers; a marker without it raises
        :class:`TermLinkError` ("... call with params=P").
    """

    command_spec = resolve_spec_params(
        command_spec, params, family="command", where=field_name
    )
    entries = _iter_command_entries(command_spec, field_name=field_name)
    known_custom_keys = custom_term_keys(entries)
    out: dict[str, Any] = {}
    for index, entry in enumerate(entries):
        name = str(entry["name"])
        breadcrumb = f"{field_name}.commands[{index}] (name={name!r})"
        term_type = entry.get("type", "custom")
        if term_type != "custom":
            raise CommandSpecError(
                f"{breadcrumb}: type={term_type!r} is not supported; only 'custom' "
                "(code-backed) command terms exist"
            )
        try:
            out[name] = _resolve_custom_command(
                entry, custom_terms=custom_terms, task_package=task_package
            )
            check_unmatched_custom_terms(
                entry,
                out[name],
                custom_terms=custom_terms,
                known_keys=known_custom_keys,
                family="command",
                code_of=_prebuilt_command_code,
                breadcrumb=breadcrumb,
            )
        except TermLinkError as exc:
            exc.add_breadcrumb(breadcrumb)
            raise
    patches = check_override_keys(overrides, list(out), family="command")
    for name, patch in patches.items():
        out[name] = apply_cfg_overrides(
            out[name], patch, family="command", term_name=name
        )
    return out


def make_inference_command_cfgs(
    inference_command_spec: Any,
    *,
    task_package: str | None = None,
    overrides: Mapping[str, Mapping[str, Any]] | None = None,
    custom_terms: Mapping[str, Any] | None = None,
    params: Any = None,
) -> dict[str, Any]:
    """Build Cyberwave's ``inference_commands`` dict from ``INFERENCE_COMMAND_SPEC``.

    Each inference term's inner ``CommandTermCfg`` is linked exactly like a
    training command (its ``kwargs`` select the EXTERNAL mode, e.g.
    ``target_source="external_target"``), then wrapped by cyberwave-rl's
    ``inference_cfgs_from_spec`` which layers the live ``payload_schema`` /
    ``source`` / ``initial`` contract from the spec on top. Returns ``{}`` when
    the spec has no commands (cyberwave-rl is then not imported at all).
    ``params`` resolves ``"params.<name>"`` markers as in
    :func:`make_command_cfgs`; the resolved spec feeds both steps.
    """

    inference_command_spec = resolve_spec_params(
        inference_command_spec,
        params,
        family="command",
        where="inference_command_spec",
    )
    inner = make_command_cfgs(
        inference_command_spec,
        task_package=task_package,
        overrides=overrides,
        custom_terms=custom_terms,
        field_name="inference_command_spec",
    )
    if not inner:
        return {}
    try:
        from managers.inference_commands import (  # type: ignore[import-not-found]
            inference_cfgs_from_spec,
        )
    except ImportError as exc:
        raise CommandSpecError(
            "inference commands need the public cyberwave-rl package "
            "(managers.inference_commands) on the runtime PYTHONPATH"
        ) from exc
    spec = (
        dict(inference_command_spec)
        if isinstance(inference_command_spec, Mapping)
        else {"commands": list(inference_command_spec or [])}
    )
    return inference_cfgs_from_spec(spec, command_cfgs=inner)
