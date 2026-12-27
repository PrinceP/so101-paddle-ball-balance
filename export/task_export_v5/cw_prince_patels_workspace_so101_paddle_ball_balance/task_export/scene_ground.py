"""Preserve the exported environment's ground when composing an mjlab scene."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import mujoco  # type: ignore[import-untyped]


def preserve_environment_ground(
    scene_spec: mujoco.MjSpec, model_path: str | Path
) -> None:
    """Copy resolved static-plane physics, not mjlab's default contact material.

    Runs once before compilation. The existing ``terrain`` alias and environment
    origins remain available; no episode state or control is changed. Compiling
    the source resolves inherited MJCF defaults and nested fixed-body transforms.
    """
    import mujoco
    import numpy as np

    source = mujoco.MjModel.from_xml_path(str(model_path))
    planes = [
        i
        for i in range(source.ngeom)
        if source.geom_type[i] == mujoco.mjtGeom.mjGEOM_PLANE
        and (source.geom_contype[i] or source.geom_conaffinity[i])
    ]
    target = scene_spec.geom("terrain")
    if not planes:
        # An airborne/groundless environment must not gain an invisible collider.
        target.contype = target.conaffinity = 0
        target.rgba[3] = 0
        return
    if len(planes) != 1 or source.body_weldid[source.geom_bodyid[planes[0]]] != 0:
        raise ValueError(
            "Generated terrain requires one static collision plane; "
            "author a scene configuration for multiple or moving planes"
        )
    plane = planes[0]
    data = mujoco.MjData(source)
    mujoco.mj_kinematics(source, data)
    target.pos[:] = data.geom_xpos[plane]
    quaternion = np.empty(4)
    mujoco.mju_mat2Quat(quaternion, data.geom_xmat[plane])
    target.quat[:] = quaternion
    for field in ("size", "friction", "solref", "solimp", "rgba"):
        getattr(target, field)[:] = getattr(source, "geom_" + field)[plane]
    for field in (
        "contype",
        "conaffinity",
        "condim",
        "priority",
        "solmix",
        "margin",
        "gap",
    ):
        setattr(target, field, getattr(source, "geom_" + field)[plane].item())
