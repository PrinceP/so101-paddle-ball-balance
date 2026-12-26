"""Action and observation specs saved on the Cyberwave RL task (custom terms)."""

ARM = ["_1", "_2", "_3", "_4", "_5"]

ACTION_SPEC = {
    "schema_version": 1,
    "actions": [
        {
            "name": "joint_delta",
            "type": "custom",
            "entity": "robot",
            "target_names_expr": ARM,
            "scale": 0.025,
            "module": "custom.actions.accumulated_delta",
            "symbol": "AccumulatedDeltaPositionActionCfg",
            "kind": "class",
            "dim": 5,
        }
    ],
}


def _obs(name):
    return {"name": name, "type": "custom", "module": "custom.observations.balance", "symbol": name, "kind": "function"}


OBSERVATION_SPEC = {
    "schema_version": 1,
    "groups": {
        "policy": {
            "terms": [
                dict(_obs("ball_in_blade_plane"), shape=[4]),
                dict(_obs("joint_pos_scaled"), shape=[5]),
                dict(_obs("joint_vel_scaled"), shape=[5]),
                dict(_obs("last_action_clipped"), shape=[5]),
            ],
            "concatenate_terms": True,
            "enable_corruption": False,
        }
    },
}
