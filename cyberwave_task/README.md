# SO101 Paddle Ball Balance

An SO-101 arm holding a table-tennis paddle keeps a ping-pong ball on it.

- **Action (5):** joint-angle deltas for joints `_1`..`_5`, accumulated into held position
  targets (`custom/actions/accumulated_delta.py`), 0.025 rad per step, 50 Hz. The jaw `_6` is held.
- **Observation (19):** ball position and velocity in the blade plane, joint angles relative to
  home, joint velocities, previous action (`custom/observations/balance.py`).
- **Reward:** ball near the blade centre, slow ball, smooth actions, arm near home; -5 when dropped.
- **Episode:** 10 s; ends when the ball leaves the blade. The ball is shoved at 0.10 m/s every 2.5 s.
- **Scene fixes** (`custom/common/scene_fix.py`): the exported robot model has position actuators
  without gains (kp = 1), so the arm collapses under gravity. The task sets the servo model of the
  public SO-101 MJCF, keeps only the paddle blade collidable, and turns off the noslip solver
  (not implemented on the MuJoCo Warp backend).

The uploaded checkpoint `ppo_v1` was trained locally in plain MuJoCo with skrl PPO (15M steps) and
then run in this task under mjlab: it kept the ball for the full 10 s in 64 of 64 environments.
Its network is two separate 2x256 tanh MLPs (actor and critic), not the shared-trunk model that
`rl_cfg.py` describes, so load it with the code in the repository below.

Code, training scripts and demo video: https://github.com/PrinceP/so101-paddle-ball-balance
