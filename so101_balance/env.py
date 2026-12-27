"""Gymnasium environment: SO101 keeps a table-tennis ball on its paddle.

Scene: the Cyberwave environment export, with the fixes in scene.py.

The task design (action form, observation layout and scaling, reward, latency and
servo randomization) follows zecice/so101-pingpong-balance (MIT), which transferred
to a real SO-101. The ball is measured against the centre of the blade in the
blade's own frame. Note that the task's original Cyberwave source files measure it
against the `paddle` body origin, which sits at the gripper, 0.215 m from the blade.

Observation (14 + 5 * act_hist):
    [0:4]   ball (u, w) / blade radius and (vu, vw) / 0.5 m/s, in the blade plane
    [4:9]   joint angles - home, / 0.2 rad
    [9:14]  joint velocities * 0.1
    [14:]   last act_hist actions, newest first
Action: 5 joint-angle deltas in [-1, 1] for joints _1.._5 (x ACTION_SCALE rad per
step, accumulated into the position target). The jaw _6 is held and not controlled.
"""
from __future__ import annotations

import os
import sys

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")  # headless GPU rendering

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from . import scene

CONTROL_HZ = 50
EPISODE_SECONDS = 10.0
ACTION_SCALE = 0.025  # rad per control step at |a| = 1  (1.25 rad/s)


class PaddleBalanceEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": CONTROL_HZ}

    def __init__(
        self,
        render_mode: str | None = None,
        domain_rand: bool = False,   # ball/blade friction, ball mass, control latency
        servo_rand: bool = False,    # softer, randomized servo gains and force limits
        max_latency: int = 0,        # control latency: min_latency..max_latency extra steps (needs domain_rand)
        min_latency: int = 0,
        start_joint_noise: float = 0.03,  # rad, uniform per joint at reset
        action_scale: float = ACTION_SCALE,  # rad per control step at |a| = 1
        action_rate_penalty: float = 0.01,   # weight on the squared change of the action
        action_penalty: float = 0.0,         # weight on the squared action (joint speed): keeps the arm quiet
        home: str = "bent",          # "bent": trained home pose; "zero": the Cyberwave environment's upright start pose
        act_hist: int = 1,           # past actions in the observation
        ball_start_radius: float = 0.02,
        ball_start_speed: float = 0.03,
        push_interval_s: float = 0.0,  # >0: shove the ball in the blade plane this often
        push_speed: float = 0.10,
        home_penalty: float = 0.1,
        success_radius: float = 0.06,
        light: bool = False,
        width: int = 640,
        height: int = 480,
    ):
        self.render_mode = render_mode
        self.domain_rand, self.servo_rand = domain_rand, servo_rand
        self.max_latency, self.act_hist = max_latency, act_hist
        self.min_latency = min(min_latency, max_latency)
        self.start_joint_noise = start_joint_noise
        self.ball_start_radius, self.ball_start_speed = ball_start_radius, ball_start_speed
        self.push_speed, self.home_penalty, self.success_radius = push_speed, home_penalty, success_radius

        self.model = scene.load_model(light=light)
        self.data = mujoco.MjData(self.model)
        m = self.model

        self.frame_skip = int(round(1.0 / (CONTROL_HZ * m.opt.timestep)))
        self.action_scale, self.action_rate_penalty = float(action_scale), float(action_rate_penalty)
        self.action_penalty = float(action_penalty)
        self.max_steps = int(EPISODE_SECONDS * CONTROL_HZ)
        self.push_every = int(push_interval_s * CONTROL_HZ) if push_interval_s > 0 else 0

        self._q_adr = np.array([m.joint(j).qposadr[0] for j in scene.ARM_JOINTS])
        self._v_adr = np.array([m.joint(j).dofadr[0] for j in scene.ARM_JOINTS])
        self._jaw_qadr = m.joint(scene.JAW_JOINT).qposadr[0]
        self._ball_qadr = m.joint(scene.BALL_JOINT).qposadr[0]
        self._ball_vadr = m.joint(scene.BALL_JOINT).dofadr[0]
        self._blade = m.geom(scene.BLADE_GEOM).id
        self._ball_geom = m.geom(scene.BALL_GEOM).id
        self._ball_body = m.body(scene.BALL_BODY).id
        jids = [m.joint(j).id for j in scene.ARM_JOINTS]
        self._q_lo, self._q_hi = m.jnt_range[jids, 0].copy(), m.jnt_range[jids, 1].copy()
        self.home_q = scene.HOME_QPOS[:5].copy() if home == "bent" else np.zeros(5)
        self._jaw_home = float(scene.HOME_QPOS[5])
        self.blade_radius = float(m.geom_size[self._blade][0])
        self.blade_half = float(m.geom_size[self._blade][1])
        self.ball_radius = float(m.geom_size[self._ball_geom][0])
        # Actuators are declared motor1..motor6 in joint order.
        self._nominal = dict(
            gain=m.actuator_gainprm[:5, 0].copy(), bias=m.actuator_biasprm[:5, :3].copy(),
            frc=m.actuator_forcerange[:5].copy(),
            ball_mass=float(m.body_mass[self._ball_body]), ball_inertia=m.body_inertia[self._ball_body].copy(),
            ball_fric=m.geom_friction[self._ball_geom].copy(), blade_fric=m.geom_friction[self._blade].copy(),
        )

        self.action_space = spaces.Box(-1.0, 1.0, (5,), np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (14 + 5 * act_hist,), np.float32)

        self._q_target = self.home_q.copy()
        self._prev_action = np.zeros(5)
        self._hist = np.zeros((act_hist, 5))
        self._delay_buf: list[np.ndarray] = []
        self.action_delay = 0
        self._steps = 0
        self._renderer = None
        self._width, self._height = width, height

    # ------------------------------------------------------------------ state
    def blade_frame(self):
        """Blade centre, in-plane axes u and w, and normal n (world frame)."""
        c = self.data.geom_xpos[self._blade]
        r = self.data.geom_xmat[self._blade].reshape(3, 3)
        return c, r[:, 0], r[:, 1], r[:, 2]

    def ball_in_blade(self):
        """Ball offset in the blade plane (u, w), height above the blade centre h, in-plane velocity, speed."""
        c, u, w, n = self.blade_frame()
        rel = self.data.xpos[self._ball_body] - c
        vel = self.data.qvel[self._ball_vadr : self._ball_vadr + 3]
        return float(rel @ u), float(rel @ w), float(rel @ n), float(vel @ u), float(vel @ w), float(np.linalg.norm(vel))

    def current_joint_positions(self) -> np.ndarray:
        """Joints _1.._6 in radians (for mirroring onto the Cyberwave twin)."""
        return np.append(self.data.qpos[self._q_adr], self.data.qpos[self._jaw_qadr])

    def _obs(self):
        u, w, _, vu, vw, _ = self.ball_in_blade()
        ball = np.array([u / self.blade_radius, w / self.blade_radius, vu / 0.5, vw / 0.5])
        q = (self.data.qpos[self._q_adr] - self.home_q) / 0.2
        qd = self.data.qvel[self._v_adr] * 0.1
        return np.concatenate([ball, q, qd, self._hist.ravel()]).astype(np.float32)

    def _randomize(self):
        m, n, r = self.model, self._nominal, self.np_random
        s = r.uniform(0.85, 1.2)
        m.body_mass[self._ball_body] = n["ball_mass"] * s
        m.body_inertia[self._ball_body] = n["ball_inertia"] * s
        m.geom_friction[self._ball_geom] = n["ball_fric"] * np.array([r.uniform(0.6, 1.4), 1, 1])
        m.geom_friction[self._blade] = n["blade_fric"] * np.array([r.uniform(0.6, 1.4), 1, 1])
        self.action_delay = int(r.integers(self.min_latency, self.max_latency + 1))
        if self.servo_rand:  # per joint: stiffness x0.03-1 (log-uniform), damping x0.3-1.5, force limit x0.6-1
            kp = n["gain"] * np.exp(r.uniform(np.log(0.03), 0.0, 5))
            kv = -n["bias"][:, 2] * r.uniform(0.3, 1.5, 5)
            m.actuator_gainprm[:5, 0] = kp
            m.actuator_biasprm[:5, 1] = -kp
            m.actuator_biasprm[:5, 2] = -kv
            m.actuator_forcerange[:5] = n["frc"] * r.uniform(0.6, 1.0, (5, 1))

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        r = self.np_random
        if self.domain_rand:
            self._randomize()
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)

        q0 = self.home_q + r.uniform(-self.start_joint_noise, self.start_joint_noise, 5)
        d.qpos[self._q_adr] = q0
        d.qpos[self._jaw_qadr] = self._jaw_home
        self._q_target = q0.copy()
        d.ctrl[:5] = q0
        d.ctrl[5] = self._jaw_home
        mujoco.mj_forward(m, d)

        # Ball near the blade centre, 3 mm above the surface.
        c, u, w, n = self.blade_frame()
        ang, rad = r.uniform(0, 2 * np.pi), self.ball_start_radius * np.sqrt(r.uniform())
        pos = c + n * (self.blade_half + self.ball_radius + 0.003) + u * rad * np.cos(ang) + w * rad * np.sin(ang)
        a, v = self._ball_qadr, self._ball_vadr
        d.qpos[a : a + 3] = pos
        d.qpos[a + 3 : a + 7] = [1, 0, 0, 0]
        d.qvel[v : v + 6] = 0
        d.qvel[v : v + 3] = r.uniform(-self.ball_start_speed, self.ball_start_speed, 3)
        mujoco.mj_forward(m, d)

        self._steps = 0
        self._prev_action = np.zeros(5)
        self._hist = np.zeros((self.act_hist, 5))
        self._delay_buf = [np.zeros(5)] * self.action_delay
        return self._obs(), {}

    def step(self, action):
        a = np.clip(np.asarray(action, np.float64).reshape(5), -1.0, 1.0)
        d = self.data
        self._delay_buf.append(a)
        applied = self._delay_buf.pop(0)
        self._q_target = np.clip(self._q_target + applied * self.action_scale, self._q_lo, self._q_hi)
        d.ctrl[:5] = self._q_target
        d.ctrl[5] = self._jaw_home

        if self.push_every and self._steps > 0 and self._steps % self.push_every == 0:
            _, u, w, _ = self.blade_frame()
            th = self.np_random.uniform(0, 2 * np.pi)
            v = self._ball_vadr
            d.qvel[v : v + 3] += self.push_speed * (np.cos(th) * u + np.sin(th) * w)

        mujoco.mj_step(self.model, d, self.frame_skip)
        self._steps += 1

        u, w, h, _, _, speed = self.ball_in_blade()
        dist = float(np.hypot(u, w))
        # Reward on the true ball state: near the centre, slow ball, smooth actions, arm near home.
        reward = (1.0 - min(dist / self.blade_radius, 1.0)) - 0.05 * speed - self.action_rate_penalty * float(np.sum((a - self._prev_action) ** 2)) - self.action_penalty * float(np.sum(a**2))
        if self.home_penalty:
            reward -= self.home_penalty * float(np.sum(((d.qpos[self._q_adr] - self.home_q) / 0.349) ** 2))
        self._prev_action = a
        self._hist = np.roll(self._hist, 1, axis=0)
        self._hist[0] = a

        fell = dist > self.blade_radius - 0.5 * self.ball_radius or h < -0.01 or h > 0.08
        bad = bool(d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number)
        terminated = bool(fell or bad)
        if terminated:
            reward -= 5.0
        truncated = (not terminated) and self._steps >= self.max_steps
        success = bool(truncated and dist < self.success_radius)
        info = {"dist": dist, "fell": bool(fell), "bad_qacc": bad, "is_success": success, "latency": self.action_delay}
        return self._obs(), float(reward), terminated, truncated, info

    # ------------------------------------------------------------------ render
    def render(self):
        if self.render_mode != "rgb_array":
            return None
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, self._height, self._width)
            self._cam = mujoco.MjvCamera()
            self._cam.lookat[:] = [0.02, -0.27, 0.15]
            self._cam.distance = 0.75
            self._cam.azimuth = 35
            self._cam.elevation = -25
        self._renderer.update_scene(self.data, self._cam)
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
