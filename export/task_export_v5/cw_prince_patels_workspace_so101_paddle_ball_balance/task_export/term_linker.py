"""Runtime linker: resolve a spec term's ``module`` + ``symbol`` to task code.

This module is **execution-only** and ships inside every exported task at
``<task_id>/task_export/term_linker.py``. It is what makes a ``custom``
observation / action / command term in ``scene_bindings`` *run* without a
hand-written registry: the adapters (:mod:`.observation_specs`,
:mod:`.action_specs`, :mod:`.command_specs`) call into it when they meet a
code-backed term.

Resolution rule
---------------
A term ``{"module": "custom.observations.ee", "symbol": "ee_pose"}`` inside the
task package ``tasks.<task_id>`` resolves to::

    importlib.import_module("tasks.<task_id>.custom.observations.ee").ee_pose

i.e. ``module`` is **relative to the task package** (the folder holding
``env_cfg.py``). When no task-local module of that name exists the absolute
``module`` is tried as well, so a term may reference shared library code (for
example ``mdp.actions``). ``custom/`` is the canonical home for task code::

    custom/actions/*.py        -> ActionTermCfg classes / factories
    custom/observations/*.py   -> observation functions / term classes
    custom/commands/*.py       -> CommandTermCfg classes
    custom/common/*.py         -> helpers shared by the above

Linking is **lazy**: nothing is imported until ``make_actions()`` /
``make_observations()`` / ``make_command_cfgs()`` is called. Those run inside
the env factory (``make_env_cfg()``), by which time ``env_cfg`` itself is fully
imported, so a legacy ``module: "env_cfg"`` term that points back at the
calling module links fine.

Kinds (the spec's ``kind`` field)
---------------------------------
Observations (default ``function``):
    ``function`` -> ``ObservationTermCfg(func=symbol, params=kwargs)``
    ``class``    -> ``ObservationTermCfg(func=Symbol, params=kwargs)`` (mjlab
                    instantiates it with ``(cfg, env)`` and calls it per step)
    ``factory``  -> ``symbol(term_dict)`` returns the ``ObservationTermCfg``
    ``cfg``      -> a module-level ``ObservationTermCfg``; deep-copied and its
                    ``params`` updated with ``kwargs``
Actions (default ``class``):
    ``class``    -> ``Symbol(entity_name=..., actuator_names=..., scale=...,
                    [baseline_delta=...], **kwargs)``; an unknown field errors
    ``factory``  -> ``symbol(term_dict)`` returns the ``ActionTermCfg``
                    (``function`` is accepted as a legacy alias)
    ``cfg``      -> a module-level ``ActionTermCfg``; copied, spec fields and
                    ``kwargs`` applied on top
Commands (default ``class``):
    ``class``    -> ``Symbol(resampling_time_range=..., [debug_vis=...],
                    **kwargs)``; an unknown field errors
    ``factory``  -> ``symbol(term_dict)`` returns the ``CommandTermCfg``
    ``cfg``      -> a module-level ``CommandTermCfg``; copied, fields applied

Every failure raises :class:`TermLinkError`, which names the term, the file
it looked in, the underlying exception (chained as ``__cause__``) and a
did-you-mean suggestion when one is close.

Task params
-----------
Term ``kwargs`` (at any depth) and an action term's ``scale`` may hold
``"params.<name>"`` markers. :func:`resolve_spec_params` swaps them for
the values of the ``params`` argument (a ``TaskParams`` from ``params.py``)
before anything is linked, which is why every adapter entry point takes
``params=P``.
"""

from __future__ import annotations

import copy
import dataclasses
import difflib
import importlib
import inspect
import os
import sys
import warnings
from collections.abc import Callable, Iterable, Mapping
from types import ModuleType
from typing import Any

from .task_params import TaskParamsError, resolve_param_markers

__all__ = [
    "ACTION_KINDS",
    "COMMAND_KINDS",
    "OBSERVATION_KINDS",
    "TermLinkError",
    "UnmatchedCustomTermWarning",
    "apply_cfg_overrides",
    "check_override_keys",
    "check_unmatched_custom_terms",
    "custom_term_keys",
    "link_action_term",
    "link_command_term",
    "link_observation_term",
    "resolve_spec_params",
    "resolve_term_symbol",
]

OBSERVATION_KINDS: tuple[str, ...] = ("function", "class", "factory", "cfg")
ACTION_KINDS: tuple[str, ...] = ("class", "factory", "cfg", "function")
COMMAND_KINDS: tuple[str, ...] = ("class", "factory", "cfg")

# Directories never offered as did-you-mean module candidates.
_SKIP_DIRS = frozenset({"__pycache__", "task_export", "assets", "meshes", "logs"})


class UnmatchedCustomTermWarning(RuntimeWarning):
    """A ``custom_terms`` entry looks meant for a term that linked from code.

    Emitted by :func:`check_unmatched_custom_terms`. A warning, not an error:
    the entry may belong to another variant sharing the registry. Callers who
    want the old hard stop can escalate it with
    ``warnings.simplefilter("error", UnmatchedCustomTermWarning)``.
    """


class TermLinkError(RuntimeError):
    """A spec term's ``module`` / ``symbol`` could not be linked to task code.

    Attributes carry the structured context so tooling can render it:
    ``family`` (``"observation"`` / ``"action"`` / ``"command"``),
    ``term_name``, ``module``, ``symbol``, ``path`` (the file the linker
    looked in / expected) and ``suggestion`` (closest match, if any). The
    underlying exception, when there is one, is chained as ``__cause__``.
    """

    def __init__(
        self,
        message: str,
        *,
        family: str,
        term_name: str | None = None,
        module: str | None = None,
        symbol: str | None = None,
        path: str | None = None,
        suggestion: str | None = None,
    ) -> None:
        self.message = message
        self.family = family
        self.term_name = term_name
        self.module = module
        self.symbol = symbol
        self.path = path
        self.suggestion = suggestion
        self.breadcrumb: str | None = None
        super().__init__(self._render())

    def _render(self) -> str:
        head = (
            f"{self.family} term {self.term_name!r}" if self.term_name else self.family
        )
        if self.breadcrumb:
            head = f"{self.breadcrumb}: {head}"
        parts = [f"{head}: {self.message}"]
        if self.module is not None and self.symbol is not None:
            parts.append(f"reference: module={self.module!r} symbol={self.symbol!r}")
        if self.path:
            parts.append(f"file: {self.path}")
        if self.suggestion:
            parts.append(f"did you mean {self.suggestion!r}?")
        return "\n  ".join(parts)

    def add_breadcrumb(self, breadcrumb: str) -> TermLinkError:
        """Prefix the spec location (``action_spec.actions[0] ...``) in place."""

        if self.breadcrumb is None:
            self.breadcrumb = breadcrumb
            self.args = (self._render(),)
        return self

    def __str__(self) -> str:  # pragma: no cover - trivial
        return self._render()


def resolve_spec_params(spec: Any, params: Any, *, family: str, where: str) -> Any:
    """Return ``spec`` with every ``"params.<name>"`` marker substituted.

    ``params`` is the ``TaskParams`` built by ``params.py`` (``load_params()``),
    a ``ResolvedParams`` or a plain mapping. A spec without markers comes back
    unchanged (the same object), so a task that declares no params never has
    to pass any. A marker with ``params=None``, or naming an unknown param,
    raises :class:`TermLinkError` with the spec path in the message and the
    :class:`TaskParamsError` chained as ``__cause__``.
    """

    try:
        return resolve_param_markers(spec, params, where=where)
    except TaskParamsError as exc:
        raise TermLinkError(str(exc), family=family) from exc


# ---------------------------------------------------------------------------
# Module / symbol resolution
# ---------------------------------------------------------------------------


def _task_dir(task_package: str | None) -> str | None:
    if not task_package:
        return None
    pkg = sys.modules.get(task_package)
    if pkg is None:
        try:
            pkg = importlib.import_module(task_package)
        except Exception:  # diagnostics only
            return None
    paths = list(getattr(pkg, "__path__", None) or [])
    if paths:
        return str(paths[0])
    file = getattr(pkg, "__file__", None)
    return os.path.dirname(file) if file else None


def _expected_path(task_package: str | None, module: str) -> str:
    rel = module.replace(".", "/") + ".py"
    base = _task_dir(task_package)
    return os.path.join(base, rel) if base else rel


def _module_file(mod: ModuleType) -> str | None:
    file = getattr(mod, "__file__", None)
    return str(file) if file else None


def _task_module_names(task_package: str | None) -> list[str]:
    """Dotted names of every ``.py`` module under the task package dir."""

    base = _task_dir(task_package)
    if not base or not os.path.isdir(base):
        return []
    out: list[str] = []
    for root, dirs, files in os.walk(base):
        dirs[:] = sorted(
            d for d in dirs if d not in _SKIP_DIRS and not d.startswith(".")
        )
        rel_root = os.path.relpath(root, base)
        prefix = "" if rel_root == "." else rel_root.replace(os.sep, ".") + "."
        for name in sorted(files):
            if not name.endswith(".py"):
                continue
            stem = name[:-3]
            if stem == "__init__":
                if prefix:
                    out.append(prefix[:-1])
                continue
            out.append(prefix + stem)
    return out


def _closest(word: str, candidates: Iterable[str]) -> str | None:
    matches = difflib.get_close_matches(word, list(candidates), n=1, cutoff=0.6)
    return matches[0] if matches else None


def _import_term_module(
    module: str,
    *,
    task_package: str | None,
    family: str,
    term_name: str | None,
    symbol: str | None,
) -> ModuleType:
    candidates: list[str] = []
    if task_package:
        candidates.append(f"{task_package}.{module}")
    candidates.append(module)

    for qualified in candidates:
        try:
            return importlib.import_module(qualified)
        except ModuleNotFoundError as exc:
            missing = getattr(exc, "name", None) or ""
            # The target module itself (or one of its parent packages) does not
            # exist: try the next candidate. Anything else is a missing
            # *dependency* inside a module that does exist -> report that.
            if missing and (
                qualified == missing or qualified.startswith(missing + ".")
            ):
                continue
            raise TermLinkError(
                f"importing {qualified!r} failed: {exc}",
                family=family,
                term_name=term_name,
                module=module,
                symbol=symbol,
                path=_expected_path(task_package, module),
            ) from exc
        except TermLinkError:
            raise
        except Exception as exc:
            raise TermLinkError(
                f"importing {qualified!r} raised {type(exc).__name__}: {exc}",
                family=family,
                term_name=term_name,
                module=module,
                symbol=symbol,
                path=_expected_path(task_package, module),
            ) from exc

    where = f"{task_package}.{module}" if task_package else module
    raise TermLinkError(
        f"module {module!r} not found (tried {where!r}"
        + (f" and {module!r}" if task_package else "")
        + "). Upload it as a task source file, e.g. under custom/.",
        family=family,
        term_name=term_name,
        module=module,
        symbol=symbol,
        path=_expected_path(task_package, module),
        suggestion=_closest(module, _task_module_names(task_package)),
    )


def resolve_term_symbol(
    module: str,
    symbol: str,
    *,
    task_package: str | None,
    family: str,
    term_name: str | None = None,
) -> Any:
    """Import ``module`` (task-relative first) and return ``module.symbol``."""

    if not isinstance(module, str) or not module.strip():
        raise TermLinkError(
            "term has no `module`", family=family, term_name=term_name, symbol=symbol
        )
    if not isinstance(symbol, str) or not symbol.strip():
        raise TermLinkError(
            "term has no `symbol`", family=family, term_name=term_name, module=module
        )
    module = module.strip()
    symbol = symbol.strip()
    mod = _import_term_module(
        module,
        task_package=task_package,
        family=family,
        term_name=term_name,
        symbol=symbol,
    )
    try:
        return getattr(mod, symbol)
    except AttributeError as exc:
        spec = getattr(mod, "__spec__", None)
        if getattr(spec, "_initializing", False):
            message = (
                f"{mod.__name__!r} is still being imported (circular import) and "
                f"does not define {symbol!r} yet. Call make_actions() / "
                "make_observations() / make_command_cfgs() inside your env "
                "factory function rather than at module import time."
            )
        else:
            message = f"module {mod.__name__!r} has no attribute {symbol!r}"
        public = [n for n in dir(mod) if not n.startswith("_")]
        raise TermLinkError(
            message,
            family=family,
            term_name=term_name,
            module=module,
            symbol=symbol,
            path=_module_file(mod),
            suggestion=_closest(symbol, public),
        ) from exc
    except TermLinkError:
        raise
    except Exception as exc:  # a module ``__getattr__`` that blew up
        raise TermLinkError(
            f"resolving {symbol!r} raised {type(exc).__name__}: {exc}",
            family=family,
            term_name=term_name,
            module=module,
            symbol=symbol,
            path=_module_file(mod),
        ) from exc


# ---------------------------------------------------------------------------
# Signature / field introspection
# ---------------------------------------------------------------------------


def _init_fields(cls: type) -> tuple[set[str], set[str], bool] | None:
    """Return ``(accepted, required, accepts_any)`` for ``cls(**kwargs)``.

    Dataclasses report their ``init`` fields; other classes fall back to the
    ``__init__`` signature. ``None`` when nothing can be introspected.
    """

    if dataclasses.is_dataclass(cls):
        accepted: set[str] = set()
        required: set[str] = set()
        for f in dataclasses.fields(cls):
            if not f.init:
                continue
            accepted.add(f.name)
            if (
                f.default is dataclasses.MISSING
                and f.default_factory is dataclasses.MISSING  # type: ignore[misc]
            ):
                required.add(f.name)
        return accepted, required, False
    try:
        sig = inspect.signature(cls)
    except (TypeError, ValueError):
        return None
    return _signature_names(sig, skip=0)


def _signature_names(
    sig: inspect.Signature, *, skip: int
) -> tuple[set[str], set[str], bool]:
    accepted: set[str] = set()
    required: set[str] = set()
    accepts_any = False
    positional_skipped = 0
    for param in sig.parameters.values():
        if param.kind is inspect.Parameter.VAR_KEYWORD:
            accepts_any = True
            continue
        if param.kind is inspect.Parameter.VAR_POSITIONAL:
            continue
        if positional_skipped < skip and param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            positional_skipped += 1
            continue
        if param.kind is inspect.Parameter.POSITIONAL_ONLY:
            continue
        accepted.add(param.name)
        if param.default is inspect.Parameter.empty:
            required.add(param.name)
    return accepted, required, accepts_any


def _check_params(
    accepted: set[str],
    required: set[str],
    accepts_any: bool,
    provided: Iterable[str],
    *,
    what: str,
    family: str,
    term_name: str | None,
    module: str | None,
    symbol: str | None,
    path: str | None,
) -> None:
    provided = set(provided)
    if not accepts_any:
        unknown = sorted(provided - accepted)
        if unknown:
            raise TermLinkError(
                f"{what} does not accept {unknown}; accepted: {sorted(accepted)}",
                family=family,
                term_name=term_name,
                module=module,
                symbol=symbol,
                path=path,
                suggestion=_closest(unknown[0], accepted),
            )
    missing = sorted(required - provided)
    if missing:
        raise TermLinkError(
            f"{what} requires {missing} but the term's kwargs do not set them",
            family=family,
            term_name=term_name,
            module=module,
            symbol=symbol,
            path=path,
        )


def _source_path(obj: Any) -> str | None:
    try:
        return inspect.getsourcefile(
            obj if inspect.isclass(obj) or inspect.isroutine(obj) else type(obj)
        )
    except (TypeError, OSError):
        return None


def _kind_hint(obj: Any) -> str:
    if inspect.isclass(obj):
        return "a class"
    if inspect.isroutine(obj):
        return "a function"
    if callable(obj):
        return f"a callable {type(obj).__name__} instance"
    return f"a {type(obj).__name__} instance"


def _replace_fields(
    cfg: Any,
    fields: Mapping[str, Any],
    *,
    family: str,
    term_name: str | None,
    module: str | None = None,
    symbol: str | None = None,
    what: str = "override",
) -> Any:
    """``dataclasses.replace`` with a readable error (setattr for non-dataclasses)."""

    if not fields:
        return cfg
    if dataclasses.is_dataclass(cfg) and not isinstance(cfg, type):
        valid = {f.name for f in dataclasses.fields(cfg) if f.init}
        unknown = sorted(set(fields) - valid)
        if unknown:
            raise TermLinkError(
                f"{what} sets unknown field(s) {unknown} on "
                f"{type(cfg).__name__}; fields: {sorted(valid)}",
                family=family,
                term_name=term_name,
                module=module,
                symbol=symbol,
                path=_source_path(cfg),
                suggestion=_closest(unknown[0], valid),
            )
        try:
            return dataclasses.replace(cfg, **dict(fields))
        except (TypeError, ValueError) as exc:
            raise TermLinkError(
                f"{what} rejected by {type(cfg).__name__}: {exc}",
                family=family,
                term_name=term_name,
                module=module,
                symbol=symbol,
                path=_source_path(cfg),
            ) from exc
    for key, value in fields.items():
        if not hasattr(cfg, key):
            raise TermLinkError(
                f"{what} sets unknown attribute {key!r} on {type(cfg).__name__}",
                family=family,
                term_name=term_name,
                module=module,
                symbol=symbol,
                path=_source_path(cfg),
            )
        setattr(cfg, key, value)
    return cfg


# ---------------------------------------------------------------------------
# Overrides
# ---------------------------------------------------------------------------


def check_override_keys(
    overrides: Mapping[str, Any] | None,
    known_names: Iterable[str],
    *,
    family: str,
) -> dict[str, dict[str, Any]]:
    """Validate an ``overrides={term_name: {field: value}}`` mapping.

    A key that names no term in the spec is an error (with a did-you-mean),
    so a typo can never be silently ignored.
    """

    if overrides is None:
        return {}
    if not isinstance(overrides, Mapping):
        raise TermLinkError(
            f"overrides must be a mapping of term name -> fields, got {type(overrides).__name__}",
            family=family,
        )
    known = list(dict.fromkeys(known_names))
    out: dict[str, dict[str, Any]] = {}
    for key, patch in overrides.items():
        if key not in known:
            raise TermLinkError(
                f"overrides key {key!r} matches no {family} term in the spec; "
                f"terms: {known}",
                family=family,
                term_name=str(key),
                suggestion=_closest(str(key), known),
            )
        if not isinstance(patch, Mapping):
            raise TermLinkError(
                f"overrides[{key!r}] must be a mapping of field -> value, "
                f"got {type(patch).__name__}",
                family=family,
                term_name=str(key),
            )
        out[str(key)] = dict(patch)
    return out


# A factory entry is opaque (calling it would build a cfg for the wrong term),
# so a key typo is the only evidence it was meant for a term: keep that match
# tight enough that a registry holding related terms (``target_pos`` next to
# ``target_pos_polar``) is not mistaken for one.
_KEY_TYPO_CUTOFF = 0.85


def _custom_term_lookup_keys(term: Mapping[str, Any]) -> list[str]:
    keys: list[str] = []
    name, module, symbol = term.get("name"), term.get("module"), term.get("symbol")
    if isinstance(name, str):
        keys.append(name)
    if isinstance(module, str) and isinstance(symbol, str):
        keys.append(f"{module}.{symbol}")
    return keys


def custom_term_keys(terms: Iterable[Mapping[str, Any]]) -> list[str]:
    """Every ``custom_terms`` key that names a ``custom`` term in ``terms``.

    A key is a term ``name`` or its ``module.symbol``. ``type`` defaults to
    ``"custom"`` so a command entry, whose type is optional, is covered too.
    """

    keys: list[str] = []
    for term in terms:
        if term.get("type", "custom") == "custom":
            keys.extend(_custom_term_lookup_keys(term))
    return list(dict.fromkeys(keys))


def _same_code(a: Any, b: Any) -> bool:
    if a is b:
        return True
    # One task file can still load as two modules: ``env_cfg.py`` may build
    # its registry from an absolute ``from custom.observations.ee import ...``
    # (the task directory on ``sys.path``) while the linker imports
    # ``tasks.<task_id>.custom.observations.ee``. The same function / class
    # then exists twice, so compare where each is defined: one module path
    # must be a dotted suffix of the other, so ``pkg_a.actions_cfg.MyCfg`` and
    # ``pkg_b.actions_cfg.MyCfg`` stay distinct.
    qualname = getattr(a, "__qualname__", None)
    if not isinstance(qualname, str) or qualname != getattr(b, "__qualname__", None):
        return False
    module_a = str(getattr(a, "__module__", "") or "")
    module_b = str(getattr(b, "__module__", "") or "")
    if not module_a or not module_b:
        return False
    return (
        module_a == module_b
        or module_a.endswith("." + module_b)
        or module_b.endswith("." + module_a)
    )


def _near_miss(key: str, lookup_key: str) -> bool:
    """Whether ``key`` reads as a typo of ``lookup_key``.

    A dotted prefix both share is dropped first: it pads difflib's ratio
    without adding signal, so ``m.joint_vel_rel`` would otherwise score as a
    typo of ``m.joint_pos_rel`` once ``m`` is long enough.
    """

    key_parts, lookup_parts = key.split("."), lookup_key.split(".")
    shared = 0
    while (
        shared < min(len(key_parts), len(lookup_parts)) - 1
        and key_parts[shared] == lookup_parts[shared]
    ):
        shared += 1
    return bool(
        difflib.get_close_matches(
            ".".join(key_parts[shared:]),
            [".".join(lookup_parts[shared:])],
            n=1,
            cutoff=_KEY_TYPO_CUTOFF,
        )
    )


def check_unmatched_custom_terms(
    term: Mapping[str, Any],
    built: Any,
    *,
    custom_terms: Mapping[str, Any] | None,
    known_keys: Iterable[str],
    family: str,
    code_of: Callable[[Any], Any],
    breadcrumb: str | None = None,
) -> None:
    """Warn about a ``custom_terms`` entry that looks meant for ``term``.

    Call after ``term`` was built. When no registry key names it, the term is
    linked from task code, and a registry entry keyed for it under an old or
    mistyped name would otherwise be dropped without a word (along with any
    ``params`` it carries). A key that names no custom term in the spec
    (``known_keys``, from :func:`custom_term_keys`) gets an
    :class:`UnmatchedCustomTermWarning` when its entry is a pre-built cfg for
    the same code ``term`` was linked to, or, for a factory, when the key is a
    near-miss of the term's name / ``module.symbol``. It is not refused: one
    registry may serve several task variants that each use a subset of it,
    so the entry may be another variant's term that shares this code, and
    ``term`` itself already linked soundly.

    ``code_of`` maps a pre-built cfg to the code it runs (an observation's
    ``func``, an action / command cfg's class) and anything else to ``None``.
    ``breadcrumb`` names the spec entry in the message.
    """

    if not custom_terms or term.get("type", "custom") != "custom":
        return
    lookup_keys = _custom_term_lookup_keys(term)
    if any(key in custom_terms for key in lookup_keys):
        return
    known = set(known_keys)
    built_code = code_of(built)
    where = f"{breadcrumb}: " if breadcrumb else ""
    for key, registered in custom_terms.items():
        key_str = str(key)
        if key_str in known:
            continue
        registered_code = code_of(registered)
        if registered_code is not None:
            if built_code is None or not _same_code(registered_code, built_code):
                continue
            why = "is a pre-built cfg for the same code this term links to"
        elif any(_near_miss(key_str, lookup) for lookup in lookup_keys):
            why = "is a near-miss of this term's key"
        else:
            continue
        warnings.warn(
            f"{where}custom_terms key {key_str!r} {why}, but matches no custom "
            f"{family} term in the spec, so the term was linked from task code "
            f"and the registered entry is ignored. If it was meant for this "
            f"term, key it by the term name or 'module.symbol': {lookup_keys}",
            UnmatchedCustomTermWarning,
            stacklevel=3,
        )


def apply_cfg_overrides(
    cfg: Any,
    patch: Mapping[str, Any] | None,
    *,
    family: str,
    term_name: str | None,
) -> Any:
    """Apply one term's override patch to its built cfg.

    ``params`` is merged into the cfg's existing ``params`` dict (so one
    kwarg can be overridden without restating the rest); every other key
    replaces the cfg field of that name. Returns the (possibly new) cfg.
    """

    if not patch:
        return cfg
    fields = dict(patch)
    if "params" in fields:
        extra = fields["params"]
        if not isinstance(extra, Mapping):
            raise TermLinkError(
                "overrides.params must be a mapping",
                family=family,
                term_name=term_name,
            )
        fields["params"] = {**dict(getattr(cfg, "params", None) or {}), **dict(extra)}
    return _replace_fields(cfg, fields, family=family, term_name=term_name)


# ---------------------------------------------------------------------------
# Family-specific linking
# ---------------------------------------------------------------------------


def _looks_like_obs_cfg(value: Any) -> bool:
    return hasattr(value, "func") and not isinstance(value, type)


def _looks_like_action_cfg(value: Any) -> bool:
    return hasattr(value, "entity_name") and not isinstance(value, type)


def _looks_like_command_cfg(value: Any) -> bool:
    return (
        hasattr(value, "resampling_time_range") or hasattr(value, "build")
    ) and not isinstance(value, type)


def _term_ref(term: Mapping[str, Any]) -> tuple[str | None, str, str]:
    name = term.get("name")
    return (
        name if isinstance(name, str) else None,
        str(term.get("module") or ""),
        str(term.get("symbol") or ""),
    )


def _wrong_kind(
    obj: Any,
    kind: str,
    expected: str,
    *,
    family: str,
    term_name: str | None,
    module: str,
    symbol: str,
    suggestion: str | None,
) -> TermLinkError:
    return TermLinkError(
        f"kind={kind!r} expects {expected}, but {symbol!r} is {_kind_hint(obj)}",
        family=family,
        term_name=term_name,
        module=module,
        symbol=symbol,
        path=_source_path(obj),
        suggestion=suggestion,
    )


def _suggest_kind(obj: Any, family: str) -> str | None:
    if inspect.isclass(obj):
        return "kind: 'class'"
    if family == "observation" and _looks_like_obs_cfg(obj):
        return "kind: 'cfg'"
    if family == "action" and _looks_like_action_cfg(obj):
        return "kind: 'cfg'"
    if family == "command" and _looks_like_command_cfg(obj):
        return "kind: 'cfg'"
    if callable(obj):
        return "kind: 'function'" if family == "observation" else "kind: 'factory'"
    return None


def _check_kind(
    kind: Any,
    allowed: tuple[str, ...],
    *,
    family: str,
    term_name: str | None,
    module: str,
    symbol: str,
) -> str:
    if kind not in allowed:
        raise TermLinkError(
            f"kind={kind!r} is not supported; allowed: {list(allowed)}",
            family=family,
            term_name=term_name,
            module=module,
            symbol=symbol,
            suggestion=_closest(str(kind), allowed),
        )
    return str(kind)


def _call_factory(
    obj: Any,
    term: Mapping[str, Any],
    *,
    family: str,
    looks_like: Any,
    term_name: str | None,
    module: str,
    symbol: str,
) -> Any:
    if not callable(obj) or inspect.isclass(obj):
        raise _wrong_kind(
            obj,
            "factory",
            "a function returning a term cfg",
            family=family,
            term_name=term_name,
            module=module,
            symbol=symbol,
            suggestion=_suggest_kind(obj, family),
        )
    try:
        cfg = obj(dict(term))
    except TermLinkError:
        raise
    except Exception as exc:
        raise TermLinkError(
            f"factory {symbol!r} raised {type(exc).__name__}: {exc}",
            family=family,
            term_name=term_name,
            module=module,
            symbol=symbol,
            path=_source_path(obj),
        ) from exc
    if cfg is None or not looks_like(cfg):
        raise TermLinkError(
            f"factory {symbol!r} returned {_kind_hint(cfg)}, expected a {family} term cfg",
            family=family,
            term_name=term_name,
            module=module,
            symbol=symbol,
            path=_source_path(obj),
        )
    return cfg


def _load_observation_term_cfg_cls() -> Any:
    from mjlab.managers.observation_manager import (  # type: ignore[import-not-found]
        ObservationTermCfg,
    )

    return ObservationTermCfg


def link_observation_term(
    term: Mapping[str, Any],
    *,
    task_package: str | None,
    term_cfg_cls: Any | None = None,
) -> Any:
    """Build the ``ObservationTermCfg`` for one ``custom`` observation term."""

    family = "observation"
    term_name, module, symbol = _term_ref(term)
    kind = _check_kind(
        term.get("kind") or "function",
        OBSERVATION_KINDS,
        family=family,
        term_name=term_name,
        module=module,
        symbol=symbol,
    )
    kwargs = dict(term.get("kwargs") or {})
    obj = resolve_term_symbol(
        module, symbol, task_package=task_package, family=family, term_name=term_name
    )
    ref = {"family": family, "term_name": term_name, "module": module, "symbol": symbol}

    if kind == "factory":
        return _call_factory(obj, term, looks_like=_looks_like_obs_cfg, **ref)
    if kind == "cfg":
        if not _looks_like_obs_cfg(obj):
            raise _wrong_kind(
                obj,
                kind,
                "an ObservationTermCfg instance",
                suggestion=_suggest_kind(obj, family),
                **ref,
            )
        cfg = copy.deepcopy(obj)
        if kwargs:
            cfg = _replace_fields(
                cfg,
                {"params": {**dict(getattr(cfg, "params", None) or {}), **kwargs}},
                what="kwargs",
                **ref,
            )
        return cfg

    if kind == "function":
        if inspect.isclass(obj) or not callable(obj):
            raise _wrong_kind(
                obj,
                kind,
                "a function `f(env, **params)`",
                suggestion=_suggest_kind(obj, family),
                **ref,
            )
        try:
            names = _signature_names(inspect.signature(obj), skip=1)
        except (TypeError, ValueError):
            names = None
        what = f"observation function {symbol!r}"
    else:  # class
        if not inspect.isclass(obj):
            raise _wrong_kind(
                obj,
                kind,
                "a class instantiated with (cfg, env)",
                suggestion=_suggest_kind(obj, family),
                **ref,
            )
        try:
            names = _signature_names(inspect.signature(obj.__call__), skip=2)
        except (TypeError, ValueError):
            names = None
        what = f"{symbol}.__call__"
    if names is not None:
        _check_params(*names, kwargs, what=what, path=_source_path(obj), **ref)

    cls = term_cfg_cls if term_cfg_cls is not None else _load_observation_term_cfg_cls()
    return cls(func=obj, params=kwargs)


def link_action_term(
    term: Mapping[str, Any],
    *,
    task_package: str | None,
) -> Any:
    """Build the ``ActionTermCfg`` for one ``custom`` action term.

    ``term`` must already be twin-namespaced (``target_names_expr`` /
    ``scale`` / ``baseline_delta`` / joint-selector kwargs) by the caller.
    """

    family = "action"
    term_name, module, symbol = _term_ref(term)
    kind = _check_kind(
        term.get("kind") or "class",
        ACTION_KINDS,
        family=family,
        term_name=term_name,
        module=module,
        symbol=symbol,
    )
    if kind == "function":  # legacy alias
        kind = "factory"
    kwargs = dict(term.get("kwargs") or {})
    obj = resolve_term_symbol(
        module, symbol, task_package=task_package, family=family, term_name=term_name
    )
    ref = {"family": family, "term_name": term_name, "module": module, "symbol": symbol}

    if kind == "factory":
        return _call_factory(obj, term, looks_like=_looks_like_action_cfg, **ref)

    spec_fields: dict[str, Any] = {"entity_name": term.get("entity")}
    targets = list(term.get("target_names_expr") or [])
    if targets:
        spec_fields["actuator_names"] = tuple(targets)
    if "scale" in term:
        spec_fields["scale"] = term["scale"]
    if term.get("baseline_delta") is not None:
        spec_fields["baseline_delta"] = term["baseline_delta"]
    clash = sorted(set(spec_fields) & set(kwargs))
    if clash:
        raise TermLinkError(
            f"kwargs {clash} duplicate standard action fields; set them on the "
            "term itself (entity / target_names_expr / scale / baseline_delta)",
            **ref,
        )

    if kind == "cfg":
        if not _looks_like_action_cfg(obj):
            raise _wrong_kind(
                obj,
                kind,
                "an ActionTermCfg instance",
                suggestion=_suggest_kind(obj, family),
                **ref,
            )
        return _replace_fields(
            copy.deepcopy(obj), {**spec_fields, **kwargs}, what="term fields", **ref
        )

    if not inspect.isclass(obj):
        raise _wrong_kind(
            obj,
            kind,
            "an ActionTermCfg class",
            suggestion=_suggest_kind(obj, family),
            **ref,
        )
    names = _init_fields(obj)
    if names is not None:
        accepted, required, accepts_any = names
        if (
            "actuator_names" in required
            and "actuator_names" not in spec_fields
            and "actuator_names" not in kwargs
        ):
            # A ``custom`` action may leave ``target_names_expr`` empty (the
            # class owns its joint targeting), and the Actions tab has no joint
            # picker for one, so a class that requires ``actuator_names`` (as
            # mjlab's ``BaseActionCfg`` does) would otherwise stop at a bare
            # "requires ['actuator_names']" with no hint of where to set it.
            raise TermLinkError(
                f"{symbol} requires 'actuator_names' but this custom action "
                "declares no target joints, and the Actions tab has no joint "
                "picker for a custom action. Set the term's target_names_expr "
                "(SDK: make_action_term(..., target_names_expr=[...])) or give "
                "the class a regex default such as actuator_names=('.*',)",
                path=_source_path(obj),
                **ref,
            )
        if not accepts_any:
            spec_unknown = sorted(set(spec_fields) - accepted)
            if spec_unknown:
                raise TermLinkError(
                    f"{symbol} does not accept the spec field(s) {spec_unknown}",
                    path=_source_path(obj),
                    **ref,
                )
        _check_params(
            accepted,
            required,
            accepts_any,
            set(kwargs) | set(spec_fields),
            what=f"{symbol}(...)",
            path=_source_path(obj),
            **ref,
        )
    try:
        return obj(**spec_fields, **kwargs)
    except Exception as exc:
        raise TermLinkError(
            f"{symbol}(...) raised {type(exc).__name__}: {exc}",
            path=_source_path(obj),
            **ref,
        ) from exc


# Inference commands are externally driven and never resampled; a cfg that
# still requires ``resampling_time_range`` gets an effectively-infinite window.
_NEVER_RESAMPLE: tuple[float, float] = (1.0e9, 1.0e9)


def link_command_term(
    term: Mapping[str, Any],
    *,
    task_package: str | None,
) -> Any:
    """Build the ``CommandTermCfg`` for one ``custom`` command term."""

    family = "command"
    term_name, module, symbol = _term_ref(term)
    kind = _check_kind(
        term.get("kind") or "class",
        COMMAND_KINDS,
        family=family,
        term_name=term_name,
        module=module,
        symbol=symbol,
    )
    kwargs = dict(term.get("kwargs") or {})
    obj = resolve_term_symbol(
        module, symbol, task_package=task_package, family=family, term_name=term_name
    )
    ref = {"family": family, "term_name": term_name, "module": module, "symbol": symbol}

    if kind == "factory":
        return _call_factory(obj, term, looks_like=_looks_like_command_cfg, **ref)

    spec_fields: dict[str, Any] = {}
    rtr = term.get("resampling_time_range")
    if isinstance(rtr, list | tuple) and len(rtr) == 2:
        spec_fields["resampling_time_range"] = (float(rtr[0]), float(rtr[1]))
    if "debug_vis" in term:
        spec_fields["debug_vis"] = bool(term["debug_vis"])
    clash = sorted(set(spec_fields) & set(kwargs))
    if clash:
        raise TermLinkError(
            f"kwargs {clash} duplicate standard command fields; set them on the term itself",
            **ref,
        )

    if kind == "cfg":
        if not _looks_like_command_cfg(obj):
            raise _wrong_kind(
                obj,
                kind,
                "a CommandTermCfg instance",
                suggestion=_suggest_kind(obj, family),
                **ref,
            )
        return _replace_fields(
            copy.deepcopy(obj), {**spec_fields, **kwargs}, what="term fields", **ref
        )

    if not inspect.isclass(obj):
        raise _wrong_kind(
            obj,
            kind,
            "a CommandTermCfg class",
            suggestion=_suggest_kind(obj, family),
            **ref,
        )
    names = _init_fields(obj)
    if names is not None:
        accepted, required, accepts_any = names
        if (
            "resampling_time_range" in required
            and "resampling_time_range" not in spec_fields
            and "resampling_time_range" not in kwargs
        ):
            spec_fields["resampling_time_range"] = _NEVER_RESAMPLE
        _check_params(
            accepted,
            required,
            accepts_any,
            set(kwargs) | set(spec_fields),
            what=f"{symbol}(...)",
            path=_source_path(obj),
            **ref,
        )
    try:
        return obj(**spec_fields, **kwargs)
    except Exception as exc:
        raise TermLinkError(
            f"{symbol}(...) raised {type(exc).__name__}: {exc}",
            path=_source_path(obj),
            **ref,
        ) from exc
