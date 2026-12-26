"""Task parameters: named, typed tunables of an RL task, shared verbatim.

One stdlib-only module used in three places, so its rules cannot drift:

* Django validates ``RLTask.task_params`` and run overrides with it;
* the export packager copies it into every task ZIP as
  ``<task>/task_export/task_params.py`` (the generated ``params.py`` and the
  spec adapters import it from there);
* the training image copies it next to ``training_options.py`` so the
  credential-free container can reject bad overrides before importing task
  code.

Document shape (``schema_version`` 1)::

    {"schema_version": 1,
     "params": [{"name": "ring_radius_m", "type": "float", "value": 0.15,
                 "unit": "m", "min": 0.05, "max": 0.4, "group": "waypoints",
                 "description": "Ring radius over the object footprint"}],
     "presets": {"play": {"description": "...", "values": {...}},
                 "no_collision_term": {"variant": true, "values": {...}}}}

Resolution precedence, low to high: each param's ``value`` < presets in the
order given (the registry passes the variant preset, then ``play`` for
play/eval, then a named preset) < run overrides < explicit keyword values.

Spec kwargs reference a param with the string ``"params.<name>"``;
:func:`resolve_param_markers` substitutes the active set's value (train, or
train with ``play`` on top for play/eval) at env-build time.
"""

from __future__ import annotations

import copy
import dataclasses
import difflib
import json
import keyword
import math
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import Any

SCHEMA_VERSION = 1
MAX_PARAMS = 128
MAX_PRESETS = 16
MAX_BYTES = 65536
MAX_DESCRIPTION = 500
MAX_UNIT = 16
MAX_GROUP = 64
MAX_STR = 256
MAX_VECTOR = 16
MAX_CHOICES = 32

PARAM_PREFIX = "params."
PLAY_PRESET = "play"

PARAM_TYPES: tuple[str, ...] = (
    "float",
    "int",
    "bool",
    "str",
    "enum",
    "float_range",
    "int_range",
    "vector",
)
NUMERIC_TYPES = frozenset({"float", "int"})
_RANGE_TYPES = frozenset({"float_range", "int_range"})
_BOUNDED_TYPES = frozenset({"float", "int", "float_range", "int_range", "vector"})

_NAME = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
# Names the generated ``params.py`` module or ``TaskParams`` already uses,
# plus ``load_params(preset, overrides, **kwargs)``'s own keywords: a param
# with one of those names could never be passed through ``**kwargs``.
RESERVED_PARAM_NAMES = frozenset(
    {"defaults", "overrides", "preset", "presets", "specs", "replace"}
)
RESERVED_PRESET_NAMES = frozenset({"default"})

_PARAM_KEYS = frozenset(
    {
        "name",
        "type",
        "value",
        "unit",
        "min",
        "max",
        "choices",
        "nullable",
        "group",
        "description",
    }
)
_PRESET_KEYS = frozenset({"description", "variant", "values"})
_DOC_KEYS = frozenset({"schema_version", "params", "presets"})


class TaskParamsError(ValueError):
    """An invalid task-params document, override, preset or marker."""


@dataclasses.dataclass(frozen=True)
class ParamSpec:
    """One declared parameter. ``value`` is already type-checked."""

    name: str
    type: str
    value: Any
    unit: str | None = None
    min: float | None = None
    max: float | None = None
    choices: tuple[Any, ...] | None = None
    nullable: bool = False
    group: str | None = None
    description: str | None = None

    @property
    def numeric(self) -> bool:
        return self.type in NUMERIC_TYPES


@dataclasses.dataclass(frozen=True)
class ResolvedParams:
    """Resolved values plus where each one came from.

    ``sources[name]`` is ``"default"``, ``"preset:<name>"``, ``"override"`` or
    ``"kwarg"``.
    """

    values: dict[str, Any]
    sources: dict[str, str]
    presets: tuple[str, ...] = ()

    def as_report(self) -> dict[str, dict[str, Any]]:
        """JSON-able ``{name: {"value": ..., "source": ...}}``."""

        return {
            name: {"value": to_jsonable(value), "source": self.sources[name]}
            for name, value in self.values.items()
        }


def closest(word: str, candidates: Iterable[str]) -> str | None:
    matches = difflib.get_close_matches(word, list(candidates), n=1, cutoff=0.6)
    return matches[0] if matches else None


def _did_you_mean(word: str, candidates: Iterable[str]) -> str:
    match = closest(word, candidates)
    return f"; did you mean {match!r}?" if match else ""


def to_jsonable(value: Any) -> Any:
    """Tuples (ranges, vectors) become lists; everything else is unchanged."""

    if isinstance(value, tuple):
        return [to_jsonable(v) for v in value]
    return value


# ---------------------------------------------------------------------------
# Value checks
# ---------------------------------------------------------------------------


def _finite_number(value: Any, *, where: str, integer: bool) -> float | int:
    if isinstance(value, bool) or not isinstance(value, int | float):
        kind = "an integer" if integer else "a number"
        raise TaskParamsError(f"{where}: expected {kind}, got {value!r}")
    if integer:
        if not isinstance(value, int):
            # 1.0 is not silently an int: adapter constructors often reject it.
            raise TaskParamsError(f"{where}: expected an integer, got {value!r}")
        return value
    if not math.isfinite(value):
        raise TaskParamsError(f"{where}: expected a finite number, got {value!r}")
    # JSON has one number type; the browser sends 1 for 1.0.
    return float(value)


def _check_bounds(
    value: float, spec_min: float | None, spec_max: float | None, *, where: str
) -> None:
    if spec_min is not None and value < spec_min:
        raise TaskParamsError(f"{where}: {value!r} is below min {spec_min!r}")
    if spec_max is not None and value > spec_max:
        raise TaskParamsError(f"{where}: {value!r} is above max {spec_max!r}")


def _check_value(
    *,
    type_: str,
    value: Any,
    where: str,
    spec_min: float | None = None,
    spec_max: float | None = None,
    choices: Sequence[Any] | None = None,
    nullable: bool = False,
) -> Any:
    """Return ``value`` in its canonical in-memory form or raise."""

    if value is None:
        if nullable:
            return None
        raise TaskParamsError(f"{where}: null is not allowed (set nullable: true)")
    if type_ in NUMERIC_TYPES:
        number = _finite_number(value, where=where, integer=type_ == "int")
        _check_bounds(number, spec_min, spec_max, where=where)
        return number
    if type_ == "bool":
        if not isinstance(value, bool):
            raise TaskParamsError(f"{where}: expected true/false, got {value!r}")
        return value
    if type_ == "str":
        if not isinstance(value, str) or len(value) > MAX_STR:
            raise TaskParamsError(
                f"{where}: expected a string of at most {MAX_STR} characters"
            )
        return value
    if type_ == "enum":
        if value not in (choices or ()):
            raise TaskParamsError(
                f"{where}: {value!r} is not one of {list(choices or ())!r}"
            )
        return value
    if type_ in _RANGE_TYPES:
        if not isinstance(value, list | tuple) or len(value) != 2:
            raise TaskParamsError(f"{where}: expected [low, high], got {value!r}")
        integer = type_ == "int_range"
        low, high = (
            _finite_number(v, where=f"{where}[{i}]", integer=integer)
            for i, v in enumerate(value)
        )
        if low > high:
            raise TaskParamsError(f"{where}: low {low!r} is above high {high!r}")
        for i, v in enumerate((low, high)):
            _check_bounds(v, spec_min, spec_max, where=f"{where}[{i}]")
        return (low, high)
    if type_ == "vector":
        if not isinstance(value, list | tuple) or not 1 <= len(value) <= MAX_VECTOR:
            raise TaskParamsError(
                f"{where}: expected a list of 1..{MAX_VECTOR} numbers, got {value!r}"
            )
        out = tuple(
            _finite_number(v, where=f"{where}[{i}]", integer=False)
            for i, v in enumerate(value)
        )
        for i, v in enumerate(out):
            _check_bounds(v, spec_min, spec_max, where=f"{where}[{i}]")
        return out
    raise TaskParamsError(f"{where}: unknown type {type_!r}")


def check_value(spec: ParamSpec, value: Any, *, where: str | None = None) -> Any:
    """Type- and range-check one value against its declaration."""

    return _check_value(
        type_=spec.type,
        value=value,
        where=where or spec.name,
        spec_min=spec.min,
        spec_max=spec.max,
        choices=spec.choices,
        nullable=spec.nullable,
    )


# ---------------------------------------------------------------------------
# Document validation
# ---------------------------------------------------------------------------


def _optional_str(
    raw: Mapping[str, Any], key: str, limit: int, where: str
) -> str | None:
    value = raw.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or len(value) > limit:
        raise TaskParamsError(
            f"{where}.{key}: expected a string of at most {limit} characters"
        )
    return value


def _check_name(name: Any, *, where: str, reserved: frozenset[str]) -> str:
    if not isinstance(name, str) or not _NAME.match(name):
        raise TaskParamsError(
            f"{where}: name {name!r} must match {_NAME.pattern} (snake_case)"
        )
    if keyword.iskeyword(name) or name in reserved:
        raise TaskParamsError(f"{where}: name {name!r} is reserved")
    return name


def _reject_unknown(
    raw: Mapping[str, Any], allowed: frozenset[str], where: str
) -> None:
    for key in raw:
        if key not in allowed:
            raise TaskParamsError(
                f"{where}: unknown key {key!r}{_did_you_mean(str(key), allowed)}"
            )


def _parse_param(raw: Any, index: int) -> ParamSpec:
    where = f"params[{index}]"
    if not isinstance(raw, Mapping):
        raise TaskParamsError(f"{where}: expected an object")
    _reject_unknown(raw, _PARAM_KEYS, where)
    name = _check_name(raw.get("name"), where=where, reserved=RESERVED_PARAM_NAMES)
    where = f"params[{index}] ({name})"
    type_ = raw.get("type")
    if type_ not in PARAM_TYPES:
        raise TaskParamsError(
            f"{where}: type {type_!r} must be one of {list(PARAM_TYPES)}"
            f"{_did_you_mean(str(type_), PARAM_TYPES)}"
        )
    nullable = raw.get("nullable", False)
    if not isinstance(nullable, bool):
        raise TaskParamsError(f"{where}.nullable: expected true/false")

    spec_min = raw.get("min")
    spec_max = raw.get("max")
    if (spec_min is not None or spec_max is not None) and type_ not in _BOUNDED_TYPES:
        raise TaskParamsError(
            f"{where}: min/max only apply to numeric, range and vector types"
        )
    integer_bounds = type_ in {"int", "int_range"}
    if spec_min is not None:
        spec_min = _finite_number(
            spec_min, where=f"{where}.min", integer=integer_bounds
        )
    if spec_max is not None:
        spec_max = _finite_number(
            spec_max, where=f"{where}.max", integer=integer_bounds
        )
    if spec_min is not None and spec_max is not None and spec_min > spec_max:
        raise TaskParamsError(f"{where}: min {spec_min!r} is above max {spec_max!r}")

    choices: tuple[Any, ...] | None = None
    if type_ == "enum":
        raw_choices = raw.get("choices")
        if (
            not isinstance(raw_choices, list)
            or not 1 <= len(raw_choices) <= MAX_CHOICES
            or not all(
                isinstance(c, str) and 0 < len(c) <= MAX_STR for c in raw_choices
            )
            or len(set(raw_choices)) != len(raw_choices)
        ):
            raise TaskParamsError(
                f"{where}.choices: expected 1..{MAX_CHOICES} distinct non-empty strings"
            )
        choices = tuple(raw_choices)
    elif raw.get("choices") is not None:
        raise TaskParamsError(f"{where}: choices only apply to type 'enum'")

    if "value" not in raw:
        raise TaskParamsError(f"{where}: value is required")
    value = _check_value(
        type_=type_,
        value=raw["value"],
        where=f"{where}.value",
        spec_min=spec_min,
        spec_max=spec_max,
        choices=choices,
        nullable=nullable,
    )
    return ParamSpec(
        name=name,
        type=type_,
        value=value,
        unit=_optional_str(raw, "unit", MAX_UNIT, where),
        min=spec_min,
        max=spec_max,
        choices=choices,
        nullable=nullable,
        group=_optional_str(raw, "group", MAX_GROUP, where),
        description=_optional_str(raw, "description", MAX_DESCRIPTION, where),
    )


def _spec_to_json(spec: ParamSpec) -> dict[str, Any]:
    out: dict[str, Any] = {
        "name": spec.name,
        "type": spec.type,
        "value": to_jsonable(spec.value),
    }
    for key in ("unit", "min", "max", "group", "description"):
        value = getattr(spec, key)
        if value is not None:
            out[key] = value
    if spec.choices is not None:
        out["choices"] = list(spec.choices)
    if spec.nullable:
        out["nullable"] = True
    return out


def _parse_specs(document: Mapping[str, Any]) -> dict[str, ParamSpec]:
    raw_params = document.get("params", [])
    if not isinstance(raw_params, list):
        raise TaskParamsError("params: expected a list")
    if len(raw_params) > MAX_PARAMS:
        raise TaskParamsError(f"params: at most {MAX_PARAMS} parameters")
    specs: dict[str, ParamSpec] = {}
    for index, raw in enumerate(raw_params):
        spec = _parse_param(raw, index)
        if spec.name in specs:
            raise TaskParamsError(f"params[{index}]: duplicate name {spec.name!r}")
        specs[spec.name] = spec
    return specs


def _check_values_map(
    raw: Any, specs: Mapping[str, ParamSpec], *, where: str
) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise TaskParamsError(f"{where}: expected an object of param values")
    out: dict[str, Any] = {}
    for name, value in raw.items():
        spec = specs.get(name)
        if spec is None:
            raise TaskParamsError(
                f"{where}: unknown param {name!r}{_did_you_mean(str(name), specs)}"
            )
        out[name] = check_value(spec, value, where=f"{where}.{name}")
    return out


def _parse_presets(
    document: Mapping[str, Any], specs: Mapping[str, ParamSpec]
) -> dict[str, dict[str, Any]]:
    raw_presets = document.get("presets", {})
    if not isinstance(raw_presets, Mapping):
        raise TaskParamsError("presets: expected an object")
    if len(raw_presets) > MAX_PRESETS:
        raise TaskParamsError(f"presets: at most {MAX_PRESETS} presets")
    presets: dict[str, dict[str, Any]] = {}
    for name in sorted(raw_presets):
        where = f"presets.{name}"
        _check_name(name, where=where, reserved=RESERVED_PRESET_NAMES)
        raw = raw_presets[name]
        if not isinstance(raw, Mapping):
            raise TaskParamsError(f"{where}: expected an object")
        _reject_unknown(raw, _PRESET_KEYS, where)
        variant = raw.get("variant", False)
        if not isinstance(variant, bool):
            raise TaskParamsError(f"{where}.variant: expected true/false")
        if variant and name == PLAY_PRESET:
            raise TaskParamsError(f"{where}: the play preset cannot be a variant")
        preset: dict[str, Any] = {
            "values": _check_values_map(
                raw.get("values", {}), specs, where=f"{where}.values"
            )
        }
        description = _optional_str(raw, "description", MAX_DESCRIPTION, where)
        if description is not None:
            preset["description"] = description
        if variant:
            preset["variant"] = True
        presets[name] = preset
    return presets


def validate_task_params(raw: Any) -> dict[str, Any]:
    """Validate a task-params document and return its canonical JSON form.

    ``None`` and ``{}`` mean "no parameters" and normalize to ``{}``. Param
    order is kept (it is the order shown in the UI and in ``params.py``);
    presets are sorted by name.
    """

    if raw is None or raw == {}:
        return {}
    if not isinstance(raw, Mapping):
        raise TaskParamsError("task_params: expected an object")
    _reject_unknown(raw, _DOC_KEYS, "task_params")
    version = raw.get("schema_version", SCHEMA_VERSION)
    if version != SCHEMA_VERSION:
        raise TaskParamsError(
            f"task_params.schema_version: expected {SCHEMA_VERSION}, got {version!r}"
        )
    specs = _parse_specs(raw)
    presets = _parse_presets(raw, specs)
    out: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "params": [_spec_to_json(spec) for spec in specs.values()],
        "presets": {
            name: {
                **preset,
                "values": {k: to_jsonable(v) for k, v in preset["values"].items()},
            }
            for name, preset in presets.items()
        },
    }
    try:
        encoded = json.dumps(out, allow_nan=False, separators=(",", ":"))
    except (TypeError, ValueError) as exc:  # pragma: no cover - checked above
        raise TaskParamsError("task_params must contain finite JSON values") from exc
    if len(encoded.encode("utf-8")) > MAX_BYTES:
        raise TaskParamsError(f"task_params: at most {MAX_BYTES} bytes of JSON")
    return out


def param_specs(task_params: Mapping[str, Any] | None) -> dict[str, ParamSpec]:
    """``{name: ParamSpec}`` in declaration order."""

    if not task_params:
        return {}
    return _parse_specs(task_params)


def preset_values(task_params: Mapping[str, Any] | None) -> dict[str, dict[str, Any]]:
    """``{preset: {param: value}}`` with values in canonical in-memory form."""

    if not task_params:
        return {}
    specs = _parse_specs(task_params)
    return {
        name: preset["values"]
        for name, preset in _parse_presets(task_params, specs).items()
    }


def variant_presets(task_params: Mapping[str, Any] | None) -> tuple[str, ...]:
    """Presets that register their own ``<task_id>__<preset>`` task."""

    if not task_params:
        return ()
    presets = task_params.get("presets") or {}
    return tuple(name for name in sorted(presets) if presets[name].get("variant"))


# ---------------------------------------------------------------------------
# Overrides and resolution
# ---------------------------------------------------------------------------


def check_overrides(
    task_params: Mapping[str, Any] | None, overrides: Any
) -> dict[str, Any]:
    """Validate run overrides (``{param: value}``); return their JSON form.

    An unknown name is an error with a did-you-mean hint, so a typo can never
    silently train the defaults.
    """

    if overrides is None or overrides == {}:
        return {}
    specs = param_specs(task_params)
    if not specs:
        raise TaskParamsError(
            "task_params_overrides: this task declares no parameters to override"
        )
    checked = _check_values_map(overrides, specs, where="task_params_overrides")
    return {name: to_jsonable(value) for name, value in checked.items()}


def resolve_params(
    task_params: Mapping[str, Any] | None,
    *,
    presets: Sequence[str | None] = (),
    overrides: Mapping[str, Any] | None = None,
    kwargs: Mapping[str, Any] | None = None,
) -> ResolvedParams:
    """Resolve every declared param.

    ``presets`` apply in order; ``None`` entries are skipped. Requesting the
    ``play`` preset on a task that does not define one is a no-op, since
    play/eval ask for it unconditionally. Any other unknown preset raises.
    """

    specs = param_specs(task_params)
    all_presets = preset_values(task_params)
    values = {name: spec.value for name, spec in specs.items()}
    sources = dict.fromkeys(specs, "default")
    applied: list[str] = []
    for preset in presets:
        if preset is None:
            continue
        if preset not in all_presets:
            if preset == PLAY_PRESET:
                continue
            raise TaskParamsError(
                f"unknown preset {preset!r}{_did_you_mean(preset, all_presets)}"
                f" (defined: {sorted(all_presets)})"
            )
        for name, value in all_presets[preset].items():
            values[name] = value
            sources[name] = f"preset:{preset}"
        applied.append(preset)
    for layer, source in ((overrides, "override"), (kwargs, "kwarg")):
        if not layer:
            continue
        where = "task_params_overrides" if source == "override" else "load_params"
        if not specs:
            raise TaskParamsError(f"{where}: this task declares no parameters")
        for name, value in _check_values_map(layer, specs, where=where).items():
            values[name] = value
            sources[name] = source
    return ResolvedParams(values=values, sources=sources, presets=tuple(applied))


# ---------------------------------------------------------------------------
# ``"params.<name>"`` references
# ---------------------------------------------------------------------------


def is_param_marker(value: Any) -> bool:
    """True for a ``"params.<name>"`` reference string.

    Any string with the prefix counts, so a malformed ``"params.Foo"`` is
    reported by :func:`check_param_references` instead of passing through as
    a plain string kwarg.
    """
    return isinstance(value, str) and value.startswith(PARAM_PREFIX)


def param_marker_name(value: str) -> str:
    """The param name a ``"params.<name>"`` reference points at."""
    return value[len(PARAM_PREFIX) :]


def iter_param_markers(value: Any, path: str = "") -> Iterator[tuple[str, Any]]:
    """Yield ``(path, param_name)`` for every reference nested in ``value``.

    Paths use ``a.b[0].c`` notation relative to ``value``.
    """

    if is_param_marker(value):
        yield path, param_marker_name(value)
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            yield from iter_param_markers(item, f"{path}.{key}" if path else str(key))
    elif isinstance(value, list | tuple):
        for index, item in enumerate(value):
            yield from iter_param_markers(item, f"{path}[{index}]")


# The key of the retired ``{"$param": "<name>"}`` reference mapping.
_RETIRED_MARKER_KEY = "$param"


def _iter_retired_markers(value: Any, path: str = "") -> Iterator[tuple[str, Any]]:
    """Yield ``(path, mapping)`` for every mapping still using the ``$param`` key.

    That form was replaced by the ``"params.<name>"`` string and is no longer
    substituted, so a spec written to it would hand the term the raw mapping.
    """

    if isinstance(value, Mapping):
        if _RETIRED_MARKER_KEY in value:
            yield path, value
        for key, item in value.items():
            yield from _iter_retired_markers(
                item, f"{path}.{key}" if path else str(key)
            )
    elif isinstance(value, list | tuple):
        for index, item in enumerate(value):
            yield from _iter_retired_markers(item, f"{path}[{index}]")


# The only positions a reference may hold, as ``iter_param_markers`` renders
# them from the spec field down: inside a term's ``kwargs`` (at any depth, but
# never as the whole mapping: a reference resolves to a scalar or list, so one
# there would hand the term a non-mapping in place of its keyword arguments)
# or as an action term's ``scale``. The whole path is matched, not a
# ``kwargs`` / ``scale`` segment anywhere in it, so an observation group
# named ``kwargs`` or a free-form payload key named ``scale`` (an inference
# command's ``initial``) opens no position.
_MARKER_TERM_PATH = (
    r"(?:action_spec\.actions"
    r"|observation_spec\.groups\.[^.\[]+\.terms"
    r"|(?:training|inference)_command_spec\.commands)"
    r"\[\d+\]"
)
_MARKER_KWARGS_PATH = re.compile("^" + _MARKER_TERM_PATH + r"\.kwargs[.\[].")
_MARKER_SCALE_PATH = re.compile(r"^action_spec\.actions\[\d+\]\.scale$")


def _marker_location(path: str) -> str | None:
    """``"kwargs"``, ``"scale"`` or ``None`` (not allowed) for a reference path.

    References may appear inside a term's ``kwargs`` (at any depth, but not
    as the whole mapping) or as an action term's ``scale``. Everything else
    (term names, types, modules, RL config) is structure, not a tunable.
    """

    # A nested kwarg that happens to be called ``kwargs`` or ``scale`` is
    # still inside the mapping and resolves normally.
    if _MARKER_KWARGS_PATH.match(path):
        return "kwargs"
    if _MARKER_SCALE_PATH.match(path):
        return "scale"
    return None


def check_param_references(
    task_params: Mapping[str, Any] | None,
    specs: Mapping[str, Any],
) -> dict[str, list[str]]:
    """Check every ``"params.<name>"`` reference in ``specs`` (e.g. ``{"action_spec": {...}}``).

    Returns ``{param_name: [path, ...]}``. Raises :class:`TaskParamsError`
    listing every malformed or unknown name, misplaced reference, or
    non-numeric ``scale``.
    """

    declared = param_specs(task_params)
    used: dict[str, list[str]] = {}
    errors: list[str] = []
    for root, spec in specs.items():
        for path, retired in _iter_retired_markers(spec, root):
            name = retired[_RETIRED_MARKER_KEY]
            ref = PARAM_PREFIX + (name if isinstance(name, str) else "<name>")
            errors.append(
                f"{path}: the {{'$param': ...}} form is no longer a param"
                f" reference; write the string {ref!r} instead"
            )
        for path, name in iter_param_markers(spec, root):
            ref = PARAM_PREFIX + name
            if not _NAME.match(name):
                errors.append(f"{path}: {ref!r} must be 'params.<name>' naming a param")
                continue
            location = _marker_location(path)
            if location is None:
                errors.append(
                    f"{path}: {ref!r} is only allowed inside"
                    " term kwargs or as an action scale"
                )
                continue
            param = declared.get(name)
            if param is None:
                # Every ``params.`` string is a reference, so on a task with
                # no params this is most likely a plain string value.
                hint = (
                    _did_you_mean(name, declared)
                    if declared
                    else f" ({ref!r} reads as a task param reference, and this"
                    " task declares no params)"
                )
                errors.append(f"{path}: unknown param {name!r}{hint}")
                continue
            if location == "scale" and (not param.numeric or param.nullable):
                errors.append(
                    f"{path}: scale needs a non-null float/int param,"
                    f" {name!r} is {param.type}"
                )
                continue
            used.setdefault(name, []).append(path)
    if errors:
        raise TaskParamsError("; ".join(errors))
    return used


def contains_param_markers(value: Any) -> bool:
    return next(iter_param_markers(value), None) is not None


def resolve_param_markers(value: Any, params: Any, *, where: str = "spec") -> Any:
    """Return ``value`` with every reference replaced by its param's value.

    A ``value`` without references is returned itself, not a copy. Otherwise
    its dicts, lists and tuples are rebuilt and each substituted value is a
    deep copy, so mutating the result touches neither ``value`` nor
    ``params``; other leaves are shared.

    ``params`` is a ``TaskParams`` instance, a :class:`ResolvedParams`, or a
    plain mapping. A reference with ``params=None`` raises so a spec never
    silently builds with its references left in.
    """

    if not contains_param_markers(value):
        return value
    if params is None:
        first = next(iter_param_markers(value, where))
        raise TaskParamsError(
            f"{first[0]} references param {first[1]!r} but no params were passed;"
            " call with params=P (see params.py load_params())"
        )
    if isinstance(params, ResolvedParams):
        lookup: Mapping[str, Any] = params.values
    elif isinstance(params, Mapping):
        lookup = params
    elif dataclasses.is_dataclass(params):
        lookup = {f.name: getattr(params, f.name) for f in dataclasses.fields(params)}
    else:
        raise TaskParamsError(
            f"params must be a TaskParams or mapping, got {type(params).__name__}"
        )

    def _sub(item: Any, path: str) -> Any:
        if is_param_marker(item):
            name = param_marker_name(item)
            if name not in lookup:
                raise TaskParamsError(
                    f"{path}: unknown param {name!r}{_did_you_mean(str(name), lookup)}"
                )
            return copy.deepcopy(lookup[name])
        if isinstance(item, Mapping):
            return {k: _sub(v, f"{path}.{k}") for k, v in item.items()}
        if isinstance(item, list):
            return [_sub(v, f"{path}[{i}]") for i, v in enumerate(item)]
        if isinstance(item, tuple):
            return tuple(_sub(v, f"{path}[{i}]") for i, v in enumerate(item))
        return item

    return _sub(value, where)


__all__ = [
    "MAX_BYTES",
    "MAX_PARAMS",
    "MAX_PRESETS",
    "NUMERIC_TYPES",
    "PARAM_PREFIX",
    "PARAM_TYPES",
    "PLAY_PRESET",
    "SCHEMA_VERSION",
    "ParamSpec",
    "ResolvedParams",
    "TaskParamsError",
    "check_overrides",
    "check_param_references",
    "check_value",
    "closest",
    "contains_param_markers",
    "is_param_marker",
    "iter_param_markers",
    "param_marker_name",
    "param_specs",
    "preset_values",
    "resolve_param_markers",
    "resolve_params",
    "to_jsonable",
    "validate_task_params",
    "variant_presets",
]
