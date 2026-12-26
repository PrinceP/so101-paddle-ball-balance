# SO101 paddle ball balance

An SO-101 arm holding a table-tennis paddle learns to keep a ping-pong ball on it.
The scene is a [Cyberwave](https://cyberwave.com) environment exported to MuJoCo; the
policy is trained locally with PPO ([skrl](https://skrl.readthedocs.io)) on parallel CPU sims.

Status: work in progress for the Cyberwave hackathon (Simulation Track).

## Quick start

```bash
uv sync
uv run python scripts/check_env.py                          # sanity checks, no training
uv run python scripts/train.py --name ppo_v1 --total-steps 15e6
uv run tensorboard --logdir runs
uv run python scripts/evaluate.py runs/ppo_v1/final_agent.pt --episodes 100 --video demo.mp4
```

## What is in here

| Path | |
|---|---|
| `export/scene/unz/` | The Cyberwave environment exported as a MuJoCo scene (untouched download) |
| `export/source/`, `export/api/` | The Cyberwave RL task's source files and API snapshot, as downloaded |
| `so101_balance/scene.py` | Loads the export and applies the local fixes below |
| `so101_balance/env.py` | Gymnasium environment (observations, actions, reward, randomization) |
| `so101_balance/vec_env.py` | Batched multi-process envs and the skrl adapter |
| `so101_balance/models.py` | Actor and critic networks |
| `scripts/` | `check_env.py`, `train.py`, `evaluate.py`, `find_home.py` |
| `SO101_REPAIR_HANDOFF.md` | Notes on the state of the Cyberwave RL task |

## Fixes applied to the exported scene (in memory, at load time)

- **Servo gains.** The export's position actuators carry no gains, so MuJoCo uses kp=1 and the arm
  collapses under gravity. `scene.py` sets the gains, damping term, rotor inertia and force limit of
  the public SO-101 model (TheRobotStudio/SO-ARM100, class `sts3215`).
- **Home pose.** A bent pose with the paddle level, instead of the fully stretched zero pose.
- **Contacts.** Only the paddle blade, the ball and the ground collide.
- **Blade frame.** The ball is measured against the centre of the blade. The task's original source
  files measure against the `paddle` body origin, which is at the gripper, 0.215 m from the blade.

## Task

- **Action:** 5 joint-angle deltas for joints `_1`..`_5`, accumulated into position targets, 50 Hz. The jaw `_6` is held.
- **Observation:** ball position and velocity in the blade plane, joint angles relative to home, joint velocities, previous action(s).
- **Reward:** ball near the centre, slow ball, smooth actions, arm near home; penalty when the ball is dropped.
- **Episode:** 10 s; ends early when the ball leaves the blade. Success = still on the paddle within 6 cm of the centre at 10 s.
- **Randomization:** ball mass, ball and blade friction, random shoves on the ball; optional control latency and soft servos.

## Credits

- Task design (action form, observation layout, reward, randomization, batched workers, PPO recipe) follows
  [zecice/so101-pingpong-balance](https://github.com/zecice/so101-pingpong-balance) (MIT).
- SO-101 model and servo parameters: [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) (Apache-2.0).
- Scene and assets exported from Cyberwave.
