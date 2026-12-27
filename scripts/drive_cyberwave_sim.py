"""Drive the Cyberwave MuJoCo simulation with the locally trained policy.

    uv run python scripts/drive_cyberwave_sim.py weights/ppo_v2_robust/final_agent.pt --seconds 30

The policy runs on this PC. Each control step it reads the arm joints and the ball
position that the Cyberwave simulation streams over MQTT, builds the same observation
as so101_balance/env.py, and sends joint targets back through the SDK (the arm twin's
"Python SDK" controller).

  1. Start a Cyberwave MuJoCo simulation (a cloud instance that uses credits; it is
     stopped at the end unless --keep is given). An already running one is reused.
  2. Carry the ball from the environment's upright start pose to the trained home pose.
     Joints 2, 3, 4 move so that their sum stays zero, which keeps the paddle level.
  3. Hand over to the policy for --seconds.

A log of every control step is written to runs/cyberwave_sim/<time>.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import warnings
from pathlib import Path

import mujoco
import numpy as np

warnings.simplefilter("ignore")
sys.path.insert(0, str(Path(__file__).parent))
from cw import ARM_TWIN, BALL_TWIN, ENVIRONMENT, clients  # noqa: E402
from evaluate import load_policy  # noqa: E402

from so101_balance.env import ACTION_SCALE, PaddleBalanceEnv  # noqa: E402

JOINTS = ["_1", "_2", "_3", "_4", "_5", "_6"]
DT = 0.02


class Stream:
    """Latest arm joints and ball position from the simulation, thread-safe."""

    def __init__(self):
        self.lock = threading.Lock()
        self.q = self.qd = self.ball = None
        self.q_time = self.ball_simt = self.ball_wall = None
        self.ball_hist: list[tuple[float, np.ndarray]] = []
        self.n_joint = self.n_ball = 0

    def on_joints(self, *args, **_):
        m = args[-1]
        if not isinstance(m, dict) or "positions" not in m or m.get("source_type") != "sim":
            return
        p, v = m["positions"], m.get("velocities") or {}
        with self.lock:
            self.q = np.array([p.get(j, 0.0) for j in JOINTS])
            self.qd = np.array([v.get(j, 0.0) for j in JOINTS])
            self.q_time = time.time()
            self.n_joint += 1

    def on_ball(self, *args, **_):
        m = args[-1]
        if not isinstance(m, dict) or "position" not in m or m.get("source_type") != "sim":
            return
        p = m["position"]
        pos = np.array([p["x"], p["y"], p["z"]])
        simt = m.get("simulation_time_s")
        with self.lock:
            if simt is not None and (not self.ball_hist or simt > self.ball_hist[-1][0]):
                self.ball_hist.append((float(simt), pos))
                self.ball_hist = self.ball_hist[-6:]
            self.ball, self.ball_simt, self.ball_wall = pos, simt, time.time()
            self.n_ball += 1

    def snapshot(self):
        with self.lock:
            vel = np.zeros(3)
            if len(self.ball_hist) >= 3:  # slope over the last samples (sim time), a light low-pass
                t = np.array([h[0] for h in self.ball_hist[-4:]])
                x = np.stack([h[1] for h in self.ball_hist[-4:]])
                if t[-1] - t[0] > 1e-6:
                    vel = np.polyfit(t - t[0], x, 1)[0]
            return self.q.copy(), self.qd.copy(), self.ball.copy(), vel, self.q_time, self.ball_wall, self.ball_simt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--seconds", type=float, default=30.0, help="how long the policy drives the arm")
    p.add_argument("--carry-seconds", type=float, default=5.0, help="time to move from the upright pose to the home pose")
    p.add_argument("--sim-duration", type=float, default=240.0, help="lifetime requested for a newly started simulation")
    p.add_argument("--keep", action="store_true", help="leave the simulation running at the end")
    p.add_argument("--action-gain", type=float, default=1.0, help="scale on the policy's actions (1 = as trained)")
    a = p.parse_args()

    kw = json.loads((a.checkpoint.parent / "args.json").read_text())["env_kwargs"]
    env = PaddleBalanceEnv(light=True, **kw)   # used only for kinematics and constants
    act = load_policy(a.checkpoint, env)
    cw, _ = clients()
    sims = cw.environments.simulations
    sim = sims.get_active(ENVIRONMENT)
    if sim is None:
        sims.start(ENVIRONMENT, backend="mujoco", duration=a.sim_duration)
        print("started a Cyberwave MuJoCo simulation (uses credits; stopped at the end)", flush=True)
    else:
        print("reusing the running Cyberwave simulation", flush=True)
    try:
        run(a, cw, env, act)
    finally:
        if not a.keep:
            s = sims.get_active(ENVIRONMENT)
            if s is not None:
                s.stop()
                print("simulation stopped")


def run(a, cw, env, act):
    m, d = env.model, env.data
    home = np.append(env.home_q, env._jaw_home)
    R = env.blade_radius
    cw.affect("simulation", environment_id=ENVIRONMENT)   # before subscribing: it reconfigures the MQTT client
    arm = cw.twin(twin_id=ARM_TWIN)
    st = Stream()
    arm.subscribe_joints(st.on_joints)
    cw.mqtt.subscribe_twin_position(BALL_TWIN, st.on_ball)
    t_wait = time.time()
    while (st.q is None or st.ball is None) and time.time() - t_wait < 120:
        time.sleep(0.1)
    if st.q is None or st.ball is None:
        raise SystemExit(f"the simulation did not stream state within 120 s (joint messages {st.n_joint}, ball messages {st.n_ball})")
    print(f"streaming after {time.time() - t_wait:.1f} s", flush=True)

    def blade_state(q, ball, ball_vel):
        d.qpos[env._q_adr] = q[:5]
        d.qpos[env._jaw_qadr] = q[5]
        mujoco.mj_kinematics(m, d)
        c, u, w, n = env.blade_frame()
        rel = ball - c
        return float(rel @ u), float(rel @ w), float(rel @ n), float(ball_vel @ u), float(ball_vel @ w)

    log, hist = [], np.zeros((env.act_hist, 5))
    q0, *_ = st.snapshot()
    target = q0.copy()
    n_carry, n_policy = int(a.carry_seconds / DT), int(a.seconds / DT)
    t_start = time.perf_counter()
    dropped_at = None
    for step in range(n_carry + n_policy):
        tick = t_start + step * DT
        q, qd, ball, bvel, q_time, b_wall, simt = st.snapshot()
        u, w, h, vu, vw = blade_state(q, ball, bvel)
        phase = "carry" if step < n_carry else "policy"
        if phase == "carry":
            s = (step + 1) / n_carry
            s = 10 * s**3 - 15 * s**4 + 6 * s**5          # minimum-jerk profile
            target = q0 + s * (home - q0)
            action = np.zeros(5)
        else:
            obs = np.concatenate([[u / R, w / R, vu / 0.5, vw / 0.5], (q[:5] - env.home_q) / 0.2, qd[:5] * 0.1, hist.ravel()]).astype(np.float32)
            action = np.clip(act(obs), -1.0, 1.0)
            hist = np.roll(hist, 1, axis=0)
            hist[0] = action
            target[:5] = np.clip(target[:5] + a.action_gain * action * ACTION_SCALE, env._q_lo, env._q_hi)
            target[5] = env._jaw_home
        arm.joints.set({j: float(v) for j, v in zip(JOINTS, target)})
        now = time.time()
        dist = float(np.hypot(u, w))
        log.append({"t": round(step * DT, 3), "phase": phase, "u": u, "w": w, "h": h, "dist": dist, "q": q.tolist(), "target": target.tolist(),
                    "action": action.tolist(), "joint_age": now - q_time, "ball_age": now - b_wall, "simt": simt})
        if dropped_at is None and (dist > R or h < -0.02):
            dropped_at = step * DT
            print(f"ball left the paddle at t = {dropped_at:.2f} s ({phase})", flush=True)
            if phase == "policy" or step > 25:
                break
        if step % 50 == 0:
            print(f"t {step * DT:5.1f} s {phase:6s} | ball offset {dist * 100:5.1f} cm, height {h * 100:5.1f} cm | joint data age {1000 * (now - q_time):4.0f} ms", flush=True)
        time.sleep(max(0.0, tick + DT - time.perf_counter()))

    wall = time.perf_counter() - t_start
    pol = [r for r in log if r["phase"] == "policy"]
    summary = {
        "checkpoint": str(a.checkpoint), "dropped_at_s": dropped_at, "policy_seconds_on_paddle": len(pol) * DT,
        "mean_offset_cm_policy": float(np.mean([r["dist"] for r in pol]) * 100) if pol else None,
        "max_offset_cm_policy": float(np.max([r["dist"] for r in pol]) * 100) if pol else None,
        "loop_hz": len(log) / wall, "joint_msgs_hz": st.n_joint / wall, "ball_msgs_hz": st.n_ball / wall,
        "median_joint_age_ms": float(np.median([r["joint_age"] for r in log]) * 1000),
        "median_ball_age_ms": float(np.median([r["ball_age"] for r in log]) * 1000),
    }
    print(json.dumps(summary, indent=1))
    out = Path("runs/cyberwave_sim")
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"{time.strftime('%Y%m%d_%H%M%S')}.json"
    f.write_text(json.dumps({"summary": summary, "steps": log}))
    print("log:", f)


if __name__ == "__main__":
    main()
