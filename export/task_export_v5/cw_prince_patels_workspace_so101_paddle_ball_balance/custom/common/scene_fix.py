"""Fixes applied to the exported robot model before mjlab compiles it.

The environment export ships <position> actuators without gains, so MuJoCo uses
kp=1 and the arm collapses under gravity. This sets a realistic servo model and
leaves only the paddle blade collidable (the arm's mesh colliders cannot reach
the ball and are expensive on the GPU backend).
"""
from __future__ import annotations

from .constants import SERVO_ARMATURE, SERVO_FORCE, SERVO_KP, SERVO_KV


def fix_robot_spec(spec):
    for act in spec.actuators:
        act.gainprm[0] = SERVO_KP
        act.biasprm[1] = -SERVO_KP
        act.biasprm[2] = -SERVO_KV
        act.forcerange = [-SERVO_FORCE, SERVO_FORCE]
    for joint in spec.joints:
        joint.armature = SERVO_ARMATURE
    for geom in spec.geoms:
        if not geom.name.endswith("paddle_blade"):
            geom.contype = 0
            geom.conaffinity = 0
    return spec


def with_robot_fix(scene_cfg, entity_name: str = "robot"):
    """Wrap the entity's spec_fn so every build gets the fixes."""
    entity = scene_cfg.entities[entity_name]
    original = entity.spec_fn

    def _spec_fn():
        return fix_robot_spec(original())

    entity.spec_fn = _spec_fn
    return scene_cfg


def without_noslip(scene_cfg):
    """Turn off the exported `noslip_iterations`. The GPU backend (MuJoCo Warp)
    does not implement the noslip solver, and the task does not need it."""
    original = scene_cfg.spec_fn

    def _spec_fn(spec):
        if original is not None:
            original(spec)
        spec.option.noslip_iterations = 0

    scene_cfg.spec_fn = _spec_fn
    return scene_cfg


def mujoco_cfg_without_noslip(cfg):
    if hasattr(cfg, "noslip_iterations"):
        cfg.noslip_iterations = 0
    return cfg
