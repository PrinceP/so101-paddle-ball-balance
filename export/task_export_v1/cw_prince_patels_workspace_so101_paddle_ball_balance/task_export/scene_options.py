"""Apply the exported environment's MuJoCo ``<option>`` to an mjlab scene.

mjlab builds a scene by ``MjSpec.attach``-ing one spec per entity onto its own
root spec, and ``attach`` never carries an entity's ``<option>`` over. The
export therefore ships the environment option once, as ``MUJOCO_OPTION`` in the
generated ``scene_cfg.py``, and applies it in two places that together cover
every option field:

* :func:`apply_mujoco_option` writes it onto the root scene spec before compile
  (``SceneCfg.spec_fn``). This is what keeps fields ``MujocoCfg`` does not model
  (``o_margin``, ``wind``, ``noslip_tolerance``, ...).
* :func:`make_mujoco_cfg` turns it into the ``sim.mujoco`` config.
  ``MujocoCfg.apply`` unconditionally overwrites its typed fields (timestep,
  integrator, cone, solver, iterations, ...) after compile, so a config built
  any other way silently replaces the exported values with mjlab's defaults.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any
from xml.sax.saxutils import quoteattr

if TYPE_CHECKING:
    import mujoco  # type: ignore[import-untyped]

# MjOption fields that can differ between an authored ``<option>`` and a fresh
# MjSpec (same list mjlab checks when it warns about dropped entity options).
# Written for the MuJoCo in the cyberwave-rl image (whose MjOption has exactly
# these fields; tests/test_exported_sim_options.py pins that). An older MuJoCo
# lacks some of them (3.3.7, still allowed by cyberwave-rl's ``mujoco>=3.3.7``,
# has no ``sleep_tolerance``), so :func:`apply_mujoco_option` skips a field
# the running MuJoCo does not have.
_OPTION_FIELDS: tuple[str, ...] = (
    "ccd_iterations",
    "ccd_tolerance",
    "cone",
    "density",
    "disableactuator",
    "disableflags",
    "enableflags",
    "gravity",
    "impratio",
    "integrator",
    "iterations",
    "jacobian",
    "ls_iterations",
    "ls_tolerance",
    "magnetic",
    "noslip_iterations",
    "noslip_tolerance",
    "o_friction",
    "o_margin",
    "o_solimp",
    "o_solref",
    "sdf_initpoints",
    "sdf_iterations",
    "sleep_tolerance",
    "solver",
    "timestep",
    "tolerance",
    "viscosity",
    "wind",
)

# Typed ``MujocoCfg`` / ``CyberwaveMujocoCfg`` fields keyed by ``<option>``
# attribute; values are converters from the parsed MjOption field.
_INTEGRATORS = {
    0: "euler",
    3: "implicitfast",
}  # mjtIntegrator; mjlab has no RK4/implicit
_CONES = {0: "pyramidal", 1: "elliptic"}
_JACOBIANS = {0: "dense", 1: "sparse", 2: "auto"}
_SOLVERS = {0: "pgs", 1: "cg", 2: "newton"}


def _enum(table: Mapping[int, str], attr: str) -> Callable[[Any], str]:
    def convert(value: Any) -> str:
        try:
            return table[int(value)]
        except KeyError:
            raise ValueError(
                f"<option {attr}> value {int(value)} cannot be expressed as an "
                f"mjlab MujocoCfg.{attr} (supported: {sorted(table.values())}); "
                "author sim.mujoco explicitly for this task"
            ) from None

    return convert


_TYPED_FIELDS: dict[str, Any] = {
    "timestep": float,
    "integrator": _enum(_INTEGRATORS, "integrator"),
    "cone": _enum(_CONES, "cone"),
    "jacobian": _enum(_JACOBIANS, "jacobian"),
    "solver": _enum(_SOLVERS, "solver"),
    "iterations": int,
    "tolerance": float,
    "ls_iterations": int,
    "ls_tolerance": float,
    "ccd_iterations": int,
    "impratio": float,
    "gravity": lambda value: tuple(float(v) for v in value),
    # Cyberwave-only fields (``env.cyberwave_env_cfg.CyberwaveMujocoCfg``).
    "noslip_iterations": int,
    "density": float,
    "viscosity": float,
}


def _parse_option(option: Mapping[str, str]) -> mujoco.MjSpec:
    import mujoco  # type: ignore[import-untyped]

    attrs = " ".join(f"{key}={quoteattr(str(value))}" for key, value in option.items())
    return mujoco.MjSpec.from_string(f"<mujoco><option {attrs}/></mujoco>")


def _same(left: Any, right: Any) -> bool:
    import numpy as np

    return bool(np.array_equal(np.asarray(left), np.asarray(right)))


def apply_mujoco_option(scene_spec: mujoco.MjSpec, option: Mapping[str, str]) -> None:
    """Copy every authored ``<option>`` field onto the root scene spec.

    Only fields that differ from a fresh MjSpec are written, so an empty
    ``option`` (or one that restates MuJoCo defaults) leaves the spec as is.
    A field this MuJoCo's MjOption lacks is skipped: an ``<option>`` that set
    it would already have failed to parse above.
    """
    if not option:
        return
    import mujoco  # type: ignore[import-untyped]

    authored = _parse_option(option).option
    default = mujoco.MjSpec().option
    for name in _OPTION_FIELDS:
        if not hasattr(authored, name):
            continue
        value = getattr(authored, name)
        if _same(value, getattr(default, name)):
            continue
        current = getattr(scene_spec.option, name)
        if hasattr(current, "__setitem__"):
            current[:] = value
        else:
            setattr(scene_spec.option, name, value)


def unmodelled_option_fields(cfg_cls: type) -> set[str]:
    """``_OPTION_FIELDS`` names ``cfg_cls`` declares but ``_TYPED_FIELDS`` misses.

    :func:`apply_mujoco_option` writes these onto the spec before compile, and
    ``MujocoCfg.apply`` may then rewrite them with the config's class default,
    so an authored value would be silently lost. Empty for mjlab's
    ``MujocoCfg`` and ``CyberwaveMujocoCfg`` apart from ``disableflags`` /
    ``enableflags``, which are not ``<option>`` attributes.
    """
    declared = {f.name for f in dataclasses.fields(cfg_cls)}
    return declared & (set(_OPTION_FIELDS) - set(_TYPED_FIELDS))


def mujoco_cfg_kwargs(option: Mapping[str, str]) -> dict[str, Any]:
    """Return the typed ``MujocoCfg`` kwargs the authored ``option`` sets."""
    if not option:
        return {}
    authored = _parse_option(option).option
    return {
        key: convert(getattr(authored, key))
        for key, convert in _TYPED_FIELDS.items()
        if key in option
    }


def make_mujoco_cfg(
    option: Mapping[str, str],
    *,
    defaults: Mapping[str, Any] | None = None,
    **overrides: Any,
) -> Any:
    """Build ``sim.mujoco`` from the exported option.

    Precedence: ``overrides`` > exported ``option`` > ``defaults`` > the
    config class defaults. ``defaults`` is for values a task wants only when
    the environment did not author them (e.g. a starter's timestep).

    Uses ``CyberwaveMujocoCfg`` when the cyberwave-rl runtime is importable,
    since its ``apply`` also sets ``noslip_iterations``/``density``/``viscosity``
    (and would otherwise reset ``noslip_iterations`` to 0). With plain mjlab,
    exported values for fields it does not model are left to
    :func:`apply_mujoco_option`, which ``MujocoCfg.apply`` never touches.
    """
    cfg_cls: Any
    try:
        from env import cyberwave_env_cfg  # type: ignore[import-not-found]

        cfg_cls = cyberwave_env_cfg.CyberwaveMujocoCfg
    except (ImportError, AttributeError):
        # AttributeError: a cyberwave-rl runtime that predates the class.
        from mjlab import sim as mjlab_sim  # type: ignore[import-not-found]

        cfg_cls = mjlab_sim.MujocoCfg

    unmodelled = unmodelled_option_fields(cfg_cls) & set(option)
    if unmodelled:
        raise ValueError(
            f"{cfg_cls.__name__} declares {sorted(unmodelled)}, which the "
            "exported <option> authors but scene_options._TYPED_FIELDS does "
            "not forward, so its apply() would reset them to its defaults. "
            "Add them to _TYPED_FIELDS and re-export."
        )
    known = {f.name for f in dataclasses.fields(cfg_cls)}
    exported = {k: v for k, v in mujoco_cfg_kwargs(option).items() if k in known}
    return cfg_cls(**{**dict(defaults or {}), **exported, **overrides})


__all__ = [
    "apply_mujoco_option",
    "make_mujoco_cfg",
    "mujoco_cfg_kwargs",
    "unmodelled_option_fields",
]
