"""Balance the ball inside the Cyberwave MuJoCo simulation with the locally trained policy.

    uv run python scripts/drive_cyberwave_sim.py weights/ppo_v4_upright/final_agent.pt --seconds 40
    uv run python scripts/drive_cyberwave_sim.py weights/ppo_v4_upright/final_agent.pt --fake      # local rehearsal, no Cyberwave

The link to the Cyberwave simulation is slow: a joint target sent from this PC shows
up in the simulation's state stream about 0.55 s later, and the ball position arrives
only 13-20 times a second. A policy that reacts to what it sees would always be half
a second late, so the policy does not act on the stream directly.

Instead a *shadow* simulation runs on this PC (the same MuJoCo scene, exported from
Cyberwave). The shadow runs ahead of the stream: its clock is the time at which a
command sent now takes effect in Cyberwave. Each control step

  1. the policy observes the shadow, acts, and the shadow steps;
  2. the same joint targets are sent to the Cyberwave arm twin through the SDK;
  3. every measurement that arrives from Cyberwave (arm joints, ball position) is
     compared with what the shadow had at that measurement's timestamp, and the
     difference is fed back into the shadow (a delayed-measurement observer).

So the loop is closed through Cyberwave's own physics: if the Cyberwave ball drifts,
the shadow ball is pulled to it and the policy corrects.

The Cyberwave simulation always starts with the arm upright and the ball on the
paddle, so the policy must be one trained for that pose (train.py --home zero).
A simulation is a cloud instance that uses credits; it is stopped at the end unless
--keep is given. Log: runs/cyberwave_sim/<time>.json.
"""
from __future__ import annotations

import argparse
import collections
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
from evaluate import load_policy  # noqa: E402

from so101_balance.env import PaddleBalanceEnv  # noqa: E402

JOINTS = ["_1", "_2", "_3", "_4", "_5", "_6"]
DT = 0.02


# ----------------------------------------------------------------------------- links
class CyberwaveLink:
    """Arm and ball twins of the running Cyberwave simulation."""

    def __init__(self, sim_duration: float, keep: bool):
        from cw import ARM_TWIN, BALL_TWIN, ENVIRONMENT, clients

        self.keep, self.env_id = keep, ENVIRONMENT
        self.cw, _ = clients()
        self.sims = self.cw.environments.simulations
        if self.sims.get_active(ENVIRONMENT) is None:
            self.sims.start(ENVIRONMENT, backend="mujoco", duration=sim_duration)
            print("started a Cyberwave MuJoCo simulation (uses credits; stopped at the end)", flush=True)
        else:
            print("reusing the running Cyberwave simulation", flush=True)
        self.cw.affect("simulation", environment_id=ENVIRONMENT)  # before subscribing: it reconfigures MQTT
        self.arm = self.cw.twin(twin_id=ARM_TWIN)
        self.lock = threading.Lock()
        self.inbox: list[tuple] = []
        self.arm.subscribe_joints(self._on_joints)
        self.cw.mqtt.subscribe_twin_position(BALL_TWIN, self._on_ball)

    def _on_joints(self, *args, **_):
        m = args[-1]
        if isinstance(m, dict) and "positions" in m and m.get("source_type") == "sim" and "timestamp" in m:
            p = m["positions"]
            with self.lock:
                self.inbox.append(("q", float(m["timestamp"]), np.array([p.get(j, 0.0) for j in JOINTS])))

    def _on_ball(self, *args, **_):
        m = args[-1]
        if isinstance(m, dict) and "position" in m and m.get("source_type") == "sim" and "timestamp" in m:
            p = m["position"]
            with self.lock:
                self.inbox.append(("b", float(m["timestamp"]), np.array([p["x"], p["y"], p["z"]])))

    def clock(self) -> float:
        return time.time()

    def sleep_until(self, t: float):
        time.sleep(max(0.0, t - time.time()))

    def poll(self) -> list[tuple]:
        with self.lock:
            out, self.inbox = self.inbox, []
        return out

    def send(self, target: np.ndarray):
        self.arm.joints.set({j: float(v) for j, v in zip(JOINTS, target)})

    def close(self):
        if not self.keep:
            s = self.sims.get_active(self.env_id)
            if s is not None:
                s.stop()
                print("simulation stopped", flush=True)


class FakeLink:
    """Local stand-in for Cyberwave: the exported scene, stepped in virtual time, behind a slow link."""

    def __init__(self, cmd_delay=0.27, obs_delay=0.28, jitter=0.02, joint_hz=30.0, ball_hz=14.0, seed=0, xml="export/scene_v2/mujoco_scene.xml"):
        self.m = mujoco.MjModel.from_xml_path(xml)
        self.d = mujoco.MjData(self.m)
        mujoco.mj_forward(self.m, self.d)
        m = self.m
        jid = {m.joint(i).name[-2:]: i for i in range(m.njnt) if m.joint(i).name[-3:-1] == "__"}
        self.jq = [m.jnt_qposadr[jid[j]] for j in JOINTS]
        bb = [i for i in range(m.nbody) if "ball" in m.body(i).name.lower()][-1]
        self.bq = m.jnt_qposadr[m.body_jntadr[bb]]
        self.rng = np.random.default_rng(seed)
        self.cmd_delay, self.obs_delay, self.jitter = cmd_delay, obs_delay, jitter
        self.joint_dt, self.ball_dt = 1 / joint_hz, 1 / ball_hz
        self.t = 0.0                       # virtual time of this PC; the "host" clock is t + skew
        self.skew = 1000.0
        self.sim_t = 0.0
        self.cmds: list[tuple[float, np.ndarray]] = []
        self.outbox: list[tuple[float, tuple]] = []
        self.next_joint = self.next_ball = 0.0

    def clock(self) -> float:
        return self.t

    def _advance(self, t: float):
        while self.sim_t + self.m.opt.timestep <= t:
            due = [c for c in self.cmds if c[0] <= self.sim_t]
            if due:
                self.d.ctrl[:6] = due[-1][1]
                self.cmds = [c for c in self.cmds if c[0] > self.sim_t]
            mujoco.mj_step(self.m, self.d)
            self.sim_t += self.m.opt.timestep
            arrive = self.sim_t + self.obs_delay + self.rng.uniform(0, self.jitter)
            if self.sim_t >= self.next_joint:
                self.next_joint += self.joint_dt
                self.outbox.append((arrive, ("q", self.sim_t + self.skew, self.d.qpos[self.jq].copy())))
            if self.sim_t >= self.next_ball:
                self.next_ball += self.ball_dt
                self.outbox.append((arrive, ("b", self.sim_t + self.skew, self.d.qpos[self.bq : self.bq + 3].copy())))
        self.t = t

    def sleep_until(self, t: float):
        if t > self.t:
            self._advance(t)

    def poll(self) -> list[tuple]:
        out = [msg for arrive, msg in self.outbox if arrive <= self.t]
        self.outbox = [(a, msg) for a, msg in self.outbox if a > self.t]
        return out

    def send(self, target: np.ndarray):
        self.cmds.append((self.t + self.cmd_delay + self.rng.uniform(0, self.jitter), np.array(target, float)))

    def close(self):
        pass


# ----------------------------------------------------------------------------- controller
def run(a, link, env, act) -> dict:
    m, d = env.model, env.data
    clock = link.clock

    # 1. first measurements
    q_meas = ball_meas = None
    t0 = clock()
    while (q_meas is None or ball_meas is None) and clock() - t0 < 150:
        link.sleep_until(clock() + 0.05)
        for kind, h, v in link.poll():
            if kind == "q":
                q_meas = v
            else:
                ball_meas = v
    if q_meas is None or ball_meas is None:
        raise SystemExit("the simulation did not stream joint and ball state within 150 s")
    print(f"streaming after {clock() - t0:.1f} s | joints {np.round(q_meas, 3)} | ball {np.round(ball_meas, 3)}", flush=True)

    lead_file = Path("runs/cyberwave_sim/lead_fake.json" if a.fake else "runs/cyberwave_sim/lead.json")
    lead = a.lead
    if lead is None and lead_file.exists() and not a.calibrate:
        lead = json.loads(lead_file.read_text())["lead"]
        print(f"using the stored link delay: a command takes effect at (send time {lead:+.3f} s)", flush=True)
    if lead is None:
        # 2. link delay: step the base yaw by a small angle (the paddle stays level) and time the response
        yaw = 0.04
        target = q_meas.copy()
        target[0] += yaw
        t_send = clock()
        link.send(target)
        samples = []                                   # (host time, measured yaw) for 0.9 s after the command
        while clock() - t_send < 2.0:
            link.sleep_until(clock() + 0.01)
            for kind, h, v in link.poll():
                if kind == "q":
                    q_meas = v
                    samples.append((h, v[0]))
                else:
                    ball_meas = v
        samples = np.array(samples)
        if len(samples) < 8 or np.ptp(samples[:, 1]) < 0.5 * yaw:
            raise SystemExit("the arm did not respond to the test command within 2 s")
        # The same step in the local model gives the yaw response; the time shift that best
        # lines it up with the measured samples is when the command took effect.
        mujoco.mj_resetData(m, d)
        d.qpos[env._q_adr] = target[:5] - np.array([yaw, 0, 0, 0, 0])
        d.ctrl[:5] = target[:5]
        d.ctrl[5] = env._jaw_home
        resp = []
        for _ in range(int(1.0 / m.opt.timestep)):
            mujoco.mj_step(m, d)
            resp.append(d.qpos[env._q_adr[0]])
        resp, rt = np.array(resp), (np.arange(len(resp)) + 1) * m.opt.timestep
        y0 = target[0] - yaw

        def misfit(shift):
            model = np.interp(samples[:, 0] - t_send - shift, rt, resp, left=y0, right=resp[-1])
            return float(np.mean((model - samples[:, 1]) ** 2))

        h_first = samples[np.argmax(samples[:, 1] - y0 > 0.1 * yaw), 0] - t_send
        shifts = h_first + np.arange(-0.25, 0.1, 0.002)
        lead = float(shifts[int(np.argmin([misfit(x) for x in shifts]))])
        print(f"a command takes effect at (send time {lead:+.3f} s) on the simulation's clock | fit error {np.sqrt(misfit(lead)) * 1000:.2f} mrad", flush=True)
        target[0] -= yaw
        link.send(target)
        t_settle = clock() + 1.5
        while clock() < t_settle:
            link.sleep_until(clock() + 0.05)
            for kind, h, v in link.poll():
                if kind == "q":
                    q_meas = v
                else:
                    ball_meas = v

        lead_file.parent.mkdir(parents=True, exist_ok=True)
        lead_file.write_text(json.dumps({"lead": lead}))
        if a.calibrate:
            print("calibration saved; run again without --calibrate (the ball does not survive the calibration wait)")
            return {}

    # 3. shadow simulation, started from the latest measurements
    mujoco.mj_resetData(m, d)
    d.qpos[env._q_adr] = q_meas[:5]
    d.qpos[env._jaw_qadr] = q_meas[5]
    bq, bv = env._ball_qadr, env._ball_vadr
    d.qpos[bq : bq + 3] = ball_meas
    d.qpos[bq + 3 : bq + 7] = [1, 0, 0, 0]
    env._q_target = q_meas[:5].copy()
    d.ctrl[:5] = q_meas[:5]
    d.ctrl[5] = env._jaw_home
    env._hist[:] = 0
    env._delay_buf = []
    env.action_delay = 0
    env._steps = 1
    env.push_every = 0
    mujoco.mj_forward(m, d)

    # History of the shadow, one entry per control step: host time, full physics state after
    # the step, and the joint targets held during the step. A measurement is always older than
    # the shadow's present, so it is applied by rewinding to its timestamp and replaying.
    spec = mujoco.mjtState.mjSTATE_PHYSICS
    nstate = mujoco.mj_stateSize(m, spec)
    H_hist: list[float] = []
    S_hist: list[np.ndarray] = []
    C_hist: list[np.ndarray] = []
    Q_hist: list[np.ndarray] = []                  # the shadow's arm joints, for tracking the link delay
    meas_q: collections.deque = collections.deque(maxlen=80)
    locked = False
    KEEP = 150

    def get_state():
        s_ = np.empty(nstate)
        mujoco.mj_getState(m, d, s_, spec)
        return s_

    raw, shadow = [], []                           # every message received; the shadow's prediction per step
    log, n_q, n_b = [], 0, 0
    last_ball_meas, dropped_at = ball_meas, None
    steps = int(a.seconds / DT)
    t_begin = clock()
    for step in range(steps):
        tick = t_begin + step * DT
        now = clock()
        # 3a. corrections from delayed measurements: rewind, correct, replay
        innov_b = None
        msgs = []
        # The link delay differs from one simulation instance to the next (0.34 s and 0.54 s
        # were both seen), so it is tracked: the time shift that best lines up the measured
        # arm joints of the last 1.2 s with the shadow's own joints corrects `lead`.
        if step % 5 == 0 and len(meas_q) >= (15 if locked else 25) and len(H_hist) > (30 if locked else 75):
            hh = np.array([e[0] for e in meas_q])
            qq = np.array([e[1] for e in meas_q])
            sel = hh > hh[-1] - (1.2 if locked else 2.0)
            hh, qq = hh[sel], qq[sel]
            Ha, Qa = np.array(H_hist), np.array(Q_hist)

            def cost(sh):
                t = hh + sh
                ok = (t > Ha[0]) & (t < Ha[-1])
                if ok.sum() < 10:
                    return np.inf
                pred = np.stack([np.interp(t[ok], Ha, Qa[:, j]) for j in range(5)], 1)
                return float(np.mean((pred - qq[ok]) ** 2))

            grid = np.arange(-0.3, 0.3001, 0.01)
            c = np.array([cost(x) for x in grid])
            fin = np.isfinite(c)
            if fin.sum() > 20 and np.ptp(qq, axis=0).max() > 0.008:
                k = int(np.argmin(np.where(fin, c, np.inf)))
                if c[k] < 0.5 * np.median(c[fin]):
                    fine = grid[k] + np.arange(-0.01, 0.0101, 0.002)
                    sh = float(fine[int(np.argmin([cost(x) for x in fine]))])
                    g = 1.0 if not locked else 0.3
                    lead -= g * sh
                    H_hist = [x - g * sh for x in H_hist]
                    if not locked:
                        print(f"link delay locked at t = {step * DT:.2f} s: a command takes effect {lead:+.3f} s after it is sent (simulation clock)", flush=True)
                    locked = True
        for kind, h, v in link.poll():
            raw.append([round(now - t_begin, 4), kind, h, v.tolist()])
            if kind == "b":
                last_ball_meas = v
            else:
                meas_q.append((h, v[:5]))
            if locked and H_hist[0] <= h <= H_hist[-1] + 0.05:
                msgs.append((int(np.argmin(np.abs(np.array(H_hist) - h))), kind, v))
        if msgs:
            msgs.sort(key=lambda e: e[0])
            i0 = msgs[0][0]
            mujoco.mj_setState(m, d, S_hist[i0], spec)
            for j in range(i0, len(H_hist)):
                if j > i0:
                    d.ctrl[:5] = C_hist[j][:5]
                    d.ctrl[5] = C_hist[j][5]
                    mujoco.mj_step(m, d, env.frame_skip)
                for jj, kind, v in msgs:
                    if jj != j:
                        continue
                    if kind == "b":
                        n_b += 1
                        err = v - d.qpos[bq : bq + 3]
                        innov_b = err
                        if np.linalg.norm(err) < 0.2:
                            d.qpos[bq : bq + 3] += a.kp_ball * err
                            d.qvel[bv : bv + 2] += a.kv_ball * err[:2]
                    else:
                        n_q += 1
                        d.qpos[env._q_adr] += a.k_joint * (v[:5] - d.qpos[env._q_adr])
                S_hist[j] = get_state()
                Q_hist[j] = d.qpos[env._q_adr].copy()
            mujoco.mj_forward(m, d)
        # 3b. policy on the shadow, same targets to Cyberwave
        obs = env._obs()
        action = np.clip(act(obs), -1.0, 1.0)
        env.step(action)
        env._steps = 1                                   # never let the env's own time limit or shoves in
        target = np.append(env._q_target, env._jaw_home)
        link.send(target)
        H_hist.append(now + lead + DT)
        Q_hist.append(d.qpos[env._q_adr].copy())
        shadow.append([now + lead + DT, np.append(d.qpos[env._q_adr], d.qpos[env._jaw_qadr]).tolist(), d.qpos[bq : bq + 3].tolist()])
        S_hist.append(get_state())
        C_hist.append(target.copy())
        if len(H_hist) > KEEP:
            del H_hist[0], S_hist[0], C_hist[0], Q_hist[0]

        u, w, *_ = env.ball_in_blade()
        log.append({"t": round(step * DT, 3), "shadow_offset": float(np.hypot(u, w)), "target": target.tolist(), "action": action.tolist(),
                    "ball_meas": last_ball_meas.tolist(), "lead": lead, "innov": None if innov_b is None else innov_b.tolist()})
        if dropped_at is None and last_ball_meas[2] < 0.12:
            dropped_at = step * DT
            print(f"the Cyberwave ball left the paddle at t = {dropped_at:.2f} s", flush=True)
            if not a.ignore_drop:
                break
        if step % 100 == 0:
            e = "-" if innov_b is None else f"{np.linalg.norm(innov_b) * 100:.2f} cm"
            print(f"t {step * DT:5.1f} s | shadow ball offset {np.hypot(u, w) * 100:4.1f} cm | Cyberwave ball height {last_ball_meas[2]:.3f} m | shadow-vs-Cyberwave ball error {e}", flush=True)
        link.sleep_until(tick + DT)

    wall = clock() - t_begin
    innov = np.array([np.linalg.norm(r["innov"]) for r in log if r["innov"] is not None])
    summary = {
        "checkpoint": str(a.checkpoint), "fake_link": bool(a.fake), "seconds_driven": round(len(log) * DT, 2),
        "cyberwave_ball_dropped_at_s": dropped_at,
        "cyberwave_ball_final_height_m": float(last_ball_meas[2]),
        "command_lead_s": lead, "link_delay_locked": locked,
        "mean_shadow_vs_cyberwave_ball_error_cm": float(innov.mean() * 100) if len(innov) else None,
        "max_shadow_vs_cyberwave_ball_error_cm": float(innov.max() * 100) if len(innov) else None,
        "mean_shadow_ball_offset_cm": float(np.mean([r["shadow_offset"] for r in log]) * 100),
        "loop_hz": len(log) / wall, "joint_msgs_hz": n_q / wall, "ball_msgs_hz": n_b / wall,
    }
    if locked:
        lead_file.write_text(json.dumps({"lead": lead}))
    print(json.dumps(summary, indent=1))
    out = Path("runs/cyberwave_sim")
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"{time.strftime('%Y%m%d_%H%M%S')}{'_fake' if a.fake else ''}.json"
    f.write_text(json.dumps({"summary": summary, "steps": log, "messages": raw, "shadow": shadow}))
    print("log:", f)
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--seconds", type=float, default=40.0, help="how long the policy drives the arm")
    p.add_argument("--sim-duration", type=float, default=240.0, help="lifetime requested for a newly started simulation")
    p.add_argument("--keep", action="store_true", help="leave the simulation running at the end")
    p.add_argument("--ignore-drop", action="store_true", help="keep driving after the ball has left the paddle")
    p.add_argument("--lead", type=float, default=None, help="seconds between sending a command and its effect on the simulation's clock (default: stored calibration)")
    p.add_argument("--calibrate", action="store_true", help="measure the link delay, store it and stop")
    p.add_argument("--fake", action="store_true", help="rehearse against a local stand-in for Cyberwave (no cloud, no credits)")
    p.add_argument("--fake-seed", type=int, default=0)
    p.add_argument("--fake-cmd-delay", type=float, default=0.27)
    p.add_argument("--fake-obs-delay", type=float, default=0.28)
    p.add_argument("--kp-ball", type=float, default=0.4, help="observer gain: ball position")
    p.add_argument("--kv-ball", type=float, default=2.0, help="observer gain: ball velocity (1/s)")
    p.add_argument("--k-joint", type=float, default=0.1, help="observer gain: joints")
    a = p.parse_args()

    kw = json.loads((a.checkpoint.parent / "args.json").read_text())["env_kwargs"]
    kw.update(domain_rand=False, servo_rand=False, push_interval_s=0.0)
    env = PaddleBalanceEnv(light=True, **kw)
    if np.abs(env.home_q).max() > 1e-6:
        raise SystemExit("this policy was not trained for the upright start pose (train.py --home zero)")
    act = load_policy(a.checkpoint, env)
    link = FakeLink(cmd_delay=a.fake_cmd_delay, obs_delay=a.fake_obs_delay, seed=a.fake_seed) if a.fake else CyberwaveLink(a.sim_duration, a.keep)
    try:
        run(a, link, env, act)
    finally:
        link.close()


if __name__ == "__main__":
    main()
