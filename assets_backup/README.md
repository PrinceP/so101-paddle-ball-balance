# Cyberwave asset and twin backups

Downloaded from the Cyberwave API on 2026-12-27, before and around the servo-gain change.

| Folder | Asset | Twin |
|---|---|---|
| `arm_paddle_so101/` | Table Tennis paddle with SO101 | arm twin in "Ping Pong Balance on SO101" |
| `table_tennis_ball/` | Table Tennis ball | ball twin |

- `asset.json`, `universal_schema.json`, `schemas.json`, `joints.json`: the asset as it was **before** the change.
- `twin_universal_schema_before.json`: the twin's schema **before** the change.

What was changed on Cyberwave (arm only; the ball was not changed):

- Arm twin `/actuators`: from `{"gains": {"kp": 50..150}, "force_range": [-10, 10]}` (the MuJoCo export ignored the nested gains,
  so the actuators had MuJoCo's default kp = 1 and the arm collapsed) to flat `kp = 998.22`, `kd = 2.731`,
  `max_torque = 3.35`, `force_range = [-3.35, 3.35]`. These are the values of the public SO-101 MJCF (class `sts3215`).
- Arm twin and arm asset: joint `armature = 0.028` on joints `_1` to `_6`.
- Arm asset `/actuators`: six position actuators with the same values (it had none), so new twins made from the asset get them.

To undo: `PATCH /api/v1/twins/{uuid}/universal-schema` with `{"op": "replace", "path": "/actuators", "value": <actuators from twin_universal_schema_before.json>}`.
- `asset_export_after_change.cbw`: Cyberwave's own export of the asset (URDF upload, thumbnail, schema), taken **after** the change.
