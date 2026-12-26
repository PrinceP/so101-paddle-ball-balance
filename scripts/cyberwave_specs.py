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

# Task definition the platform needs before it offers managed (cloud) training.
# The metrics are this task's own functions in custom/metrics/balance.py.
_METRIC = lambda name: {"name": name, "type": "custom", "implementation": {"module": "custom.metrics.balance", "symbol": name}}  # noqa: E731

TASK_SPEC = {
    "schema_version": 1,
    "objective": (
        "Keep a ping-pong ball balanced on the table-tennis paddle held by the SO-101 arm "
        "for a 10 second episode while the ball is shoved every 2.5 seconds."
    ),
    "roles": {"robot": {"entity": "robot"}, "ball": {"entity": "ball"}},
    "metrics": [
        _METRIC("ball_offset"),
        _METRIC("ball_height"),
        _METRIC("ball_speed"),
        {"name": "action_rate", "type": "action_rate"},
    ],
    "reward_terms": [
        {"name": "ball_centered", "metric": "ball_offset", "weight": -12.5, "transform": "identity"},
        {"name": "ball_speed", "metric": "ball_speed", "weight": -0.05, "transform": "identity"},
        {"name": "action_rate", "metric": "action_rate", "weight": -0.01, "transform": "identity"},
    ],
    # The ball stays within 6 cm of the blade centre for 8 s without a break.
    "success": {"all": [{"metric": "ball_offset", "op": "<", "value": 0.06}], "hold_steps": 400},
    # Same limits as terminations.ball_off_paddle.
    "failure": {
        "any": [
            {"metric": "ball_offset", "op": ">", "value": 0.07},
            {"metric": "ball_height", "op": "<", "value": -0.01},
            {"metric": "ball_height", "op": ">", "value": 0.08},
        ],
        "hold_steps": 1,
    },
    "termination": {"max_steps": 500, "terminate_on_success": False, "terminate_on_failure": True},
    "evaluation": {"episodes": 100, "seeds": list(range(100000, 100100)), "deterministic": True, "minimum_success_rate": 0.9},
}
