"""Reusable observation-term resolvers for ``make_observation_groups``.

The sibling adapter :mod:`.observation_specs` is intentionally
environment-agnostic: it knows how to walk the persisted
``OBSERVATION_SPEC`` but it does not know how to wire a joint term to
``mdp.joint_pos_rel`` or a previous-action term to ``mdp.last_action``.
Without these helpers every user-written ``env_cfg.py`` would have to
provide those resolvers by hand, producing near-identical boilerplate
across exported tasks.

This module ships the common wiring as small factories:

* :func:`standard_joint_resolver` — maps the joint term types to mjlab
  ``mdp.joint_pos_rel`` / ``mdp.joint_vel_rel`` / ``mdp.joint_effort``.
* :func:`standard_previous_action_resolver` — maps ``previous_action``
  terms to ``mdp.last_action``.
* :func:`standard_link_observation_resolver` — maps
  ``link_observation`` terms to the bundled :func:`_link_pose_observation`
  / :func:`_link_twist_observation` terms (which read mjlab's public
  ``body_link_pose_w`` / ``body_link_vel_w`` accessors) with the per-link
  channel filter implied by ``components``. Keeping these term functions
  here rather than depending on ``mdp.link_*`` means the exported task is
  self-contained and does not require a patched mjlab build.
* :func:`standard_camera_resolver` — maps ``camera`` terms to
  ``mdp.observations.DepthCameraObservationCfg`` (depth) or
  ``mdp.observations.ColorCameraObservationCfg`` (rgb).

All helpers lazy-import mjlab inside the factory so the module stays
importable on hosts that do not ship the heavy training stack.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import Any

from .observation_specs import (
    ObservationSpecError,
    resolve_link_component_indices,
)

__all__ = [
    "standard_camera_resolver",
    "standard_joint_resolver",
    "standard_link_observation_resolver",
    "standard_previous_action_resolver",
]


def _coerce_target_names(
    term: Mapping[str, Any],
    *,
    default_targets: Iterable[str] | None,
) -> list[str]:
    """Pull ``target_names_expr`` off the term, falling back to defaults."""

    targets = term.get("target_names_expr")
    if isinstance(targets, list | tuple) and targets:
        out: list[str] = []
        for entry in targets:
            if not isinstance(entry, str) or not entry.strip():
                raise ObservationSpecError(
                    "observation term target_names_expr entries must be non-empty strings"
                )
            out.append(entry.strip())
        return out
    if default_targets is None:
        raise ObservationSpecError(
            "observation joint term has no target_names_expr and no `default_targets` were provided to the resolver"
        )
    return list(default_targets)


def standard_joint_resolver(
    *,
    default_targets: Iterable[str] | None = None,
    use_relative: bool = True,
) -> Callable[[Mapping[str, Any]], Any]:
    """Return a resolver for ``joint_position`` / ``joint_velocity`` / ``joint_effort``.

    Parameters
    ----------
    default_targets:
        Joint name patterns to use when a term doesn't specify
        ``target_names_expr`` (for older specs that relied on a
        whole-articulation default). When ``None``, missing targets
        raise :class:`ObservationSpecError`.
    use_relative:
        When ``True`` (the default), uses ``mdp.joint_pos_rel`` and
        ``mdp.joint_vel_rel`` so the observation is in joint-default
        relative coordinates (matching mjlab manipulation conventions).
        Set to ``False`` for absolute readings.
    """

    def _resolve(term: Mapping[str, Any]) -> Any:
        from mjlab.managers.observation_manager import (
            ObservationTermCfg,
        )
        from mjlab.managers.scene_entity_config import (
            SceneEntityCfg,
        )
        from mjlab.tasks.velocity import mdp

        entity = term.get("entity")
        if not isinstance(entity, str) or not entity.strip():
            raise ObservationSpecError(
                f"joint term requires `entity`; got {term.get('entity')!r}"
            )
        target_names = _coerce_target_names(term, default_targets=default_targets)
        asset_cfg = SceneEntityCfg(entity, joint_names=target_names)
        term_type = term.get("type")
        params: dict[str, Any] = {"asset_cfg": asset_cfg}
        if term_type == "joint_position":
            func = mdp.joint_pos_rel if use_relative else mdp.joint_pos
            if use_relative:
                # Continuous joints are wrapped into [-pi, pi] before the home
                # pose is subtracted, so a wound-up joint feeds a bounded angle
                # to the policy and training matches the deploy adapter (which
                # already wraps).
                params["wrap_continuous"] = True
        elif term_type == "joint_velocity":
            func = mdp.joint_vel_rel if use_relative else mdp.joint_vel
        elif term_type == "joint_effort":
            func = getattr(mdp, "joint_effort", None)
            if func is None:
                raise ObservationSpecError(
                    "joint_effort term is not supported by this mjlab build (mdp.joint_effort is missing)"
                )
        else:
            raise ObservationSpecError(
                f"standard_joint_resolver: unsupported type {term_type!r}"
            )
        return ObservationTermCfg(func=func, params=params)

    return _resolve


def standard_previous_action_resolver() -> Callable[[Mapping[str, Any]], Any]:
    """Return a resolver that wires ``previous_action`` to ``mdp.last_action``."""

    def _resolve(_term: Mapping[str, Any]) -> Any:
        from mjlab.managers.observation_manager import (
            ObservationTermCfg,
        )
        from mjlab.tasks.velocity import mdp

        return ObservationTermCfg(func=mdp.last_action)

    return _resolve


def _link_pose_observation(
    env: Any,
    asset_cfg: Any,
    components: tuple[int, ...] | None = None,
) -> Any:
    """World-frame pose of the bodies selected by ``asset_cfg.body_ids``.

    The full per-body row is ``(x, y, z, qw, qx, qy, qz)``. ``components``
    selects columns into that row (computed by
    :func:`resolve_link_component_indices`); ``None`` keeps all seven. The
    selected bodies are flattened so the term emits
    ``(num_envs, num_bodies * len(components))``. Reads only mjlab's public
    ``Entity.data.body_link_pose_w`` accessor, so no mjlab patch is needed.
    """

    asset = env.scene[asset_cfg.name]
    pose = asset.data.body_link_pose_w[:, asset_cfg.body_ids]
    if components is not None:
        pose = pose[..., list(components)]
    return pose.reshape(pose.shape[0], -1)


def _link_twist_observation(
    env: Any,
    asset_cfg: Any,
    components: tuple[int, ...] | None = None,
) -> Any:
    """World-frame spatial velocity of the bodies in ``asset_cfg.body_ids``.

    The full per-body row is ``(vx, vy, vz, wx, wy, wz)`` (linear then
    angular). ``components`` selects columns into that row; ``None`` keeps
    all six. Reads only mjlab's public ``Entity.data.body_link_vel_w``
    accessor, so no mjlab patch is needed.
    """

    asset = env.scene[asset_cfg.name]
    twist = asset.data.body_link_vel_w[:, asset_cfg.body_ids]
    if components is not None:
        twist = twist[..., list(components)]
    return twist.reshape(twist.shape[0], -1)


def standard_link_observation_resolver(
    *,
    body_pattern: Callable[[str, str], str] | None = None,
) -> Callable[[Mapping[str, Any]], Any]:
    """Return a resolver that wires ``link_observation`` to mjlab link poses/twists.

    Parameters
    ----------
    body_pattern:
        Optional helper that translates a semantic body name (e.g.
        ``ee_link``) to an mjlab body-name regex within the entity's
        merged scene namespace. When omitted, the link list is forwarded
        verbatim.
    """

    def _resolve(term: Mapping[str, Any]) -> Any:
        from mjlab.managers.observation_manager import (
            ObservationTermCfg,
        )
        from mjlab.managers.scene_entity_config import (
            SceneEntityCfg,
        )

        entity = term.get("entity")
        if not isinstance(entity, str) or not entity.strip():
            raise ObservationSpecError("link_observation term requires `entity`")
        links = term.get("links") or term.get("link_names") or []
        if not isinstance(links, list | tuple) or not links:
            raise ObservationSpecError(
                "link_observation term requires a non-empty `links` list"
            )
        body_names: list[str] = []
        for link in links:
            if not isinstance(link, str) or not link.strip():
                raise ObservationSpecError(
                    "link_observation.links entries must be non-empty strings"
                )
            body_names.append(body_pattern(entity, link) if body_pattern else link)
        source = term.get("source", "pose")
        components = term.get("components") or []
        per_link = resolve_link_component_indices(source, components)
        asset_cfg = SceneEntityCfg(entity, body_names=tuple(body_names))
        if source == "pose":
            func = _link_pose_observation
        elif source == "twist":
            func = _link_twist_observation
        else:
            raise ObservationSpecError(
                f"link_observation.source={source!r} is not supported"
            )
        return ObservationTermCfg(
            func=func,
            params={
                "asset_cfg": asset_cfg,
                "components": per_link,
            },
        )

    return _resolve


def standard_camera_resolver(
    *,
    camera_sensors: Mapping[str, Any] | None = None,
    depth_near_m: float | None = None,
    depth_far_m: float | None = None,
    default_height: int | None = None,
    default_width: int | None = None,
    flatten: bool = True,
    output_dtype: str = "float16",
) -> Callable[[Mapping[str, Any]], Any]:
    """Return a resolver for ``camera`` observation terms.

    Routes ``data_type='depth'`` terms to
    :class:`mdp.observations.DepthCameraObservationCfg` and
    ``data_type='rgb'`` terms to
    :class:`mdp.observations.ColorCameraObservationCfg`. An ``rgb`` term
    carrying ``grayscale=True`` is routed instead to
    :class:`mdp.observations.GrayscaleColorCameraObservationCfg`, which
    renders the same RGB camera but collapses the three channels to a
    single luminance channel (the camera/sensor is unchanged — grayscale is
    purely how the observation processes the color frame). All cfg classes
    live in the cyberwave-rl runtime and are lazy-imported inside the
    resolver so this module stays importable on hosts without the training
    stack.

    Parameters
    ----------
    camera_sensors:
        Mapping from sensor key to sensor metadata dict (same shape as
        ``scene_bindings.CAMERA_SENSORS``). Used to resolve the MJCF camera
        name, width/height, depth range (``min_depth`` / ``max_depth``) and
        vertical ``fovy`` of the bound camera. When ``None``, the resolver
        falls back to using the sensor key directly as the camera name and
        the ``default_height`` / ``default_width`` values.

        ``fovy`` is the exported MJCF camera's own value (the MJCF wins: it
        is what mjlab renders and what the online sim streams). It is passed
        to the cfg as a *check* -- the runtime asserts the compiled camera
        matches it -- and is never applied to the model.
    depth_near_m, depth_far_m:
        Near/far clip distances in metres for depth observations. The
        record's ``min_depth`` / ``max_depth`` (the twin's depth contract,
        which the online sim normalizes with) take precedence; an explicit
        value that contradicts the record raises instead of training on a
        different normalization than the plant streams. With neither, the
        generic ``0.0`` / ``1.0`` apply.
    default_height, default_width:
        Fallback pixel dimensions used when not present in ``camera_sensors``.
        When ``None`` (default), the cfg's built-in defaults (32x32) apply.
    flatten:
        Whether to return flattened tensors (default ``True``).
    output_dtype:
        Output dtype for both depth and color (``'float16'`` or
        ``'float32'``).
    """

    def _resolve(term: Mapping[str, Any]) -> Any:
        data_type = str(term.get("data_type") or "rgb")
        sensor_key = str(term.get("sensor") or "")

        record = (camera_sensors or {}).get(sensor_key, {})
        camera_name: str = record.get("camera_name") or sensor_key

        width = record.get("width") or default_width
        height = record.get("height") or default_height
        fovy = record.get("fovy")

        if data_type == "depth":
            from mdp.observations import DepthCameraObservationCfg

            kwargs: dict[str, Any] = {
                "camera_name": camera_name,
                "near_m": _depth_bound(
                    record, "min_depth", depth_near_m, 0.0, sensor_key
                ),
                "far_m": _depth_bound(
                    record, "max_depth", depth_far_m, 1.0, sensor_key
                ),
                "flatten": flatten,
                "output_dtype": output_dtype,
            }
            if width is not None:
                kwargs["width"] = int(width)
            if height is not None:
                kwargs["height"] = int(height)
            _add_expected_fovy(kwargs, DepthCameraObservationCfg, fovy)
            return DepthCameraObservationCfg(**kwargs)

        if data_type == "rgb":
            kwargs = {
                "camera_name": camera_name,
                "flatten": flatten,
                "output_dtype": output_dtype,
            }
            if width is not None:
                kwargs["width"] = int(width)
            if height is not None:
                kwargs["height"] = int(height)

            if term.get("grayscale"):
                from mdp.observations import GrayscaleColorCameraObservationCfg

                _add_expected_fovy(kwargs, GrayscaleColorCameraObservationCfg, fovy)
                return GrayscaleColorCameraObservationCfg(**kwargs)

            from mdp.observations import ColorCameraObservationCfg

            _add_expected_fovy(kwargs, ColorCameraObservationCfg, fovy)
            return ColorCameraObservationCfg(**kwargs)

        raise ObservationSpecError(
            f"standard_camera_resolver: unsupported data_type={data_type!r}. "
            "Supported values: 'depth', 'rgb'. Segmentation is not yet supported."
        )

    return _resolve


def _depth_bound(
    record: Mapping[str, Any],
    key: str,
    explicit: float | None,
    fallback: float,
    sensor_key: str,
) -> float:
    """Resolve one depth normalization bound; the sensor record wins."""

    value = record.get(key)
    if isinstance(value, int | float) and not isinstance(value, bool):
        if explicit is not None and abs(float(explicit) - float(value)) > 1e-6:
            raise ObservationSpecError(
                f"standard_camera_resolver: camera {sensor_key!r} has "
                f"{key}={float(value)} in CAMERA_SENSORS (the twin's depth "
                f"contract the online sim normalizes with) but the caller "
                f"passed {float(explicit)}. Change the RL sensor row, not the "
                "env override, so training and the plant agree."
            )
        return float(value)
    return float(explicit) if explicit is not None else fallback


def _add_expected_fovy(kwargs: dict[str, Any], cfg_cls: type, fovy: Any) -> None:
    """Forward the exported ``fovy`` when the runtime cfg can verify it.

    Older cyberwave-rl runtimes have no ``fovy`` field; skipping keeps a
    freshly exported bundle loadable there (without the check).
    """

    if not isinstance(fovy, int | float) or isinstance(fovy, bool):
        return
    import dataclasses

    if dataclasses.is_dataclass(cfg_cls) and any(
        f.name == "fovy" for f in dataclasses.fields(cfg_cls)
    ):
        kwargs["fovy"] = float(fovy)
