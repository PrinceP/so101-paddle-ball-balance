"""Re-add cross-entity MJCF contact filters to the composed mjlab scene.

Cyberwave splits the environment's merged ``mujoco_scene.xml`` into one
``models/<entity>.xml`` per scene entity. A ``<contact><exclude>`` or
``<contact><pair>`` whose two sides belong to different entities (or to an
entity and ``world``) fits in none of those files. The export lists these
entries in ``scene_cfg.py``, and ``SceneCfg.spec_fn`` calls
:func:`add_scene_contact_filters` after mjlab attached every entity under its
``<entity>/`` prefix. Physics contact filtering therefore survives the split
intact. The ``contacts`` key of ``cyberwave_export.json`` reports where every
source entry went.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import mujoco  # type: ignore[import-untyped]

# MJCF ``<pair>`` attributes that map 1:1 onto ``mujoco.MjsPair`` fields.
# Array attributes may be given partially, as in MJCF: the leading values
# are overwritten and the rest keep MuJoCo's defaults.
_PAIR_ARRAY_FIELDS = ("friction", "solref", "solreffriction", "solimp")
_PAIR_SCALAR_FIELDS = {"condim": int, "margin": float, "gap": float}


def add_scene_contact_filters(
    scene_spec: mujoco.MjSpec, filters: Iterable[Mapping[str, Any]]
) -> None:
    """Add each ``{"kind": "exclude"|"pair", ...}`` entry to ``scene_spec``.

    Reference names are already scene-level (``<entity>/<name>`` or
    ``world``). A name that does not resolve fails loudly at compile time
    (``body '...' not found in bodypair``), never silently.
    """

    for entry in filters:
        kind = entry.get("kind")
        if kind == "exclude":
            exclude = scene_spec.add_exclude(
                bodyname1=str(entry["body1"]), bodyname2=str(entry["body2"])
            )
            if entry.get("name"):
                exclude.name = str(entry["name"])
        elif kind == "pair":
            pair = scene_spec.add_pair(
                geomname1=str(entry["geom1"]), geomname2=str(entry["geom2"])
            )
            if entry.get("name"):
                pair.name = str(entry["name"])
            for key, cast in _PAIR_SCALAR_FIELDS.items():
                if key in entry:
                    setattr(pair, key, cast(entry[key]))
            for key in _PAIR_ARRAY_FIELDS:
                if key in entry:
                    values = [float(v) for v in str(entry[key]).split()]
                    getattr(pair, key)[: len(values)] = values
        else:
            raise ValueError(f"Unsupported scene contact filter kind: {kind!r}")
