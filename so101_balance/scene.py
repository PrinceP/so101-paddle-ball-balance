"""Load the Cyberwave MuJoCo export and apply the local fixes needed for training.

The exported file is never modified on disk; every fix is applied to the in-memory
spec so the changes are explicit and easy to port back to the platform.
"""
from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SCENE_XML = REPO_ROOT / "export" / "scene" / "unz" / "mujoco_scene.xml"

ROBOT = "a0f9c9585f564ed9ac75a2e7d0bd2636__"
BALL = "e181ac5b84754c7b9789918da1b56431__"

ARM_JOINTS = [f"{ROBOT}_{i}" for i in range(1, 6)]  # policy-controlled
JAW_JOINT = f"{ROBOT}_6"  # held at its home value, not in the action space
BLADE_GEOM = f"{ROBOT}paddle_blade"
BALL_GEOM = f"{BALL}ball_geom"
BALL_BODY = f"{BALL}ball"
BALL_JOINT = f"{BALL}spawn"
GROUND_GEOM = "cyberwave_ground_plane_collision"

# Servo model taken from the public SO-101 MJCF (TheRobotStudio/SO-ARM100,
# Simulation/SO101/so101_new_calib.xml, class "sts3215"). The Cyberwave export
# ships <position> actuators with no gains, i.e. MuJoCo's default kp=1, kv=0,
# which cannot hold the arm against gravity.
SERVO_KP = 998.22
SERVO_KV = 2.731
SERVO_ARMATURE = 0.028
SERVO_FORCE = 3.35

# Bent "ready" pose with the paddle face level (found with scripts/find_home.py).
# Order: joints _1.._5, then the jaw _6.
HOME_QPOS = np.array([0.0, -0.9, 1.3, -0.4, 0.0, 0.0])

BLADE_RADIUS = 0.08
BLADE_HALF_THICKNESS = 0.008
BALL_RADIUS = 0.02


def build_spec(xml_path: Path | str = SCENE_XML, light: bool = False) -> mujoco.MjSpec:
    """light=True also strips every visual geom, mesh and material. Physics is
    identical (all bodies carry explicit inertials); it only saves memory in the
    training workers, which never render."""
    spec = mujoco.MjSpec.from_file(str(xml_path))

    # 1. Realistic servo gains and rotor inertia.
    for act in spec.actuators:
        act.gainprm[0] = SERVO_KP
        act.biasprm[1] = -SERVO_KP
        act.biasprm[2] = -SERVO_KV
        act.forcerange = [-SERVO_FORCE, SERVO_FORCE]
    for joint in spec.joints:
        if joint.name.startswith(ROBOT):
            joint.armature = SERVO_ARMATURE

    # 2. Only the paddle blade, the ball and the ground take part in contact.
    #    The arm's collision geoms are multi-megabyte meshes that cannot reach
    #    the ball in this task and would only slow the simulation down.
    keep = {BLADE_GEOM, BALL_GEOM, GROUND_GEOM}
    for geom in list(spec.geoms):
        if geom.name in keep:
            continue
        if light or geom.group == 3:  # group 3 = the export's collision copies
            spec.delete(geom)
        else:
            geom.contype = 0
            geom.conaffinity = 0
    if light:
        for geom in spec.geoms:
            geom.material = ""
        for mesh in list(spec.meshes):
            spec.delete(mesh)
        for mat in list(spec.materials):
            spec.delete(mat)
    else:
        # 3. The export has no lights; add some so offscreen renders are legible.
        spec.visual.global_.offwidth = 1280
        spec.visual.global_.offheight = 720
        spec.visual.headlight.ambient = [0.45, 0.45, 0.45]
        spec.visual.headlight.diffuse = [0.6, 0.6, 0.6]
        spec.worldbody.add_light(pos=[0.3, -0.2, 1.5], dir=[-0.2, 0.0, -1.0], diffuse=[0.7, 0.7, 0.7])
        for mat in spec.materials:
            if mat.name == "cyberwave_ground_plane_material":
                mat.rgba = [0.75, 0.77, 0.8, 1.0]
    return spec


def load_model(xml_path: Path | str = SCENE_XML, light: bool = False) -> mujoco.MjModel:
    return build_spec(xml_path, light).compile()
