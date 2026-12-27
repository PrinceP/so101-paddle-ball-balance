# SO101 paddle ball balance

An SO-101 arm holding a table-tennis paddle learns to keep a ping-pong ball on it.
The scene is a [Cyberwave](https://cyberwave.com) environment exported to MuJoCo; the
policy is trained locally with PPO ([skrl](https://skrl.readthedocs.io)) on parallel CPU sims.

Built for the Cyberwave hackathon (Simulation Track). Demo video: [`media/demo.mp4`](media/demo.mp4). Training progression: [`media/training_progress.mp4`](media/training_progress.mp4).

## End to end

**1. The scene is built on Cyberwave.** The environment "Ping Pong Balance on SO101" holds two digital twins: the SO-101 arm
with a table-tennis paddle, and the ball. This image is rendered by Cyberwave's own environment viewer
(`POST /api/v1/environments/{uuid}/preview`):

![Cyberwave environment preview](docs/screenshots/cyberwave_environment_preview.png)

**2. The scene is exported to MuJoCo and fixed.** The exported arm has position actuators without gains, so it collapses
under its own weight. The servo model of the public SO-101 MJCF is applied in memory at load time
(see [Fixes](#fixes-applied-to-the-exported-scene-in-memory-at-load-time)). The Cyberwave twin itself is not edited.

**3. The policy is trained locally.** PPO on 72 parallel CPU MuJoCo environments, 15M steps in about 25 minutes.
Six stages of training play the same episode; the curve is the success rate on held-out episodes
([video](media/training_progress.mp4)):

![Training progression](docs/screenshots/training_progress.png)

**4. The trained policy balances the ball** for the whole 10 s episode while the ball is shoved every 2.5 s
([demo video](media/demo.mp4)):

![Trained policy](docs/screenshots/demo_policy.png)

**5. The task goes back to Cyberwave.** `scripts/push_to_cyberwave.py` uploads the task code in `cyberwave_task/` to the RL task
"SO101 Paddle Ball Balance". State of the task on the platform, read from the API:

| Item | State |
|---|---|
| Source files | 38; scene, environment and RL entry points recognized |
| Actions, observations, RL config | Custom accumulated joint-delta action (5), 19 observations, PPO with separated policy/value 2x256 tanh MLPs |
| Task definition | Objective, metrics, rewards, success and failure checks, evaluation protocol (100 seeds, 90% required) |
| Managed training | `training.py` and `training_options.json` uploaded; the platform serves the `rl:ppo` options. No cloud job has been run. |
| Checkpoints | `ppo_v1` (as trained) and `ppo_v1_rlmodule` (same weights under the parameter names of the task's `rl_cfg.py` model) |
| Controller | Not published. The platform requires a finalized policy artifact manifest, which is backed by a platform evaluation. |

**6. The platform's own export runs the policy.** The task export downloaded from Cyberwave runs under
[mjlab](https://github.com/mujocolab/mjlab) (MuJoCo Warp, GPU) with the trained policy: the ball stays on the paddle
for the full 10 s in every environment (`scripts/test_cyberwave_task.py`). `scripts/check_checkpoint_fits_task.py` builds the
model that the task's `rl_cfg.py` declares, loads `ppo_v1_rlmodule` with strict key matching, and gets the same action means as `ppo_v1`.

Not done: the policy has not been run by a hosted Cyberwave controller or in a Cyberwave cloud simulation.

## Results

Policy `weights/ppo_v1` (skrl PPO, 15M steps, about 25 minutes on a laptop CPU), 200 held-out episodes per row:

| Disturbance | Success | Ball dropped |
|---|---|---|
| Shoves of 0.10 m/s every 2.5 s (as trained) | 100% | 0% |
| Shoves of 0.20 m/s | 100% | 0% |
| Shoves of 0.30 m/s | 23.5% | 76.5% |

Baselines on the same task: holding still keeps the ball 1.1 s on average, random actions 0.5 s.

The same checkpoint also runs in the Cyberwave RL task's own export under [mjlab](https://github.com/mujocolab/mjlab)
(MuJoCo Warp, GPU): the ball stayed on the paddle for the full 10 s in 256 of 256 environments
(`scripts/test_cyberwave_task.py`).

This policy assumes stiff servos and no control delay. `weights/ppo_v2_robust` (30M steps, 61 minutes,
`--servo-rand --max-latency 2 --act-hist 3`) was trained with soft, randomized servos and up to 2 steps of control
latency. 200 held-out episodes per row, all with randomized servos and latency:

| Disturbance | `ppo_v2_robust` success | `ppo_v1` success |
|---|---|---|
| Shoves of 0.10 m/s | 100% | 54% |
| Shoves of 0.20 m/s | 98% | not measured |
| Shoves of 0.30 m/s | 98.5% | not measured |

`ppo_v2_robust` uses a 29-value observation (3 past actions), so it does not load into the Cyberwave task as it stands,
which has the 19-value observation of `ppo_v1`.

## Quick start

```bash
uv sync
uv run python scripts/check_env.py                          # sanity checks, no training
uv run python scripts/train.py --name ppo_v1 --total-steps 15e6
uv run tensorboard --logdir runs
uv run python scripts/evaluate.py weights/ppo_v1/final_agent.pt --episodes 200
uv run python scripts/make_demo.py weights/ppo_v1/final_agent.pt --out media/demo.mp4
```

To run the Cyberwave task export under mjlab (separate environment, needs a CUDA GPU):

```bash
uv venv .venv-mjlab --python 3.12 && uv pip install --python .venv-mjlab/bin/python mjlab rlmodule && uv pip install --python .venv-mjlab/bin/python -e . --no-deps
.venv-mjlab/bin/python scripts/test_cyberwave_task.py export/task_export_v2 --checkpoint weights/ppo_v1/final_agent.pt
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
| `scripts/` | `check_env.py`, `train.py`, `evaluate.py`, `make_demo.py`, `find_home.py` |
| `cyberwave_task/` | The task code uploaded to the Cyberwave RL task (mjlab env config, custom action and observations, rewards, resets) |
| `cyberwave_task/training.py`, `training_options.json` | Cloud-training adapter: `run_training(job, output_dir, on_progress)`, a self-contained PyTorch PPO on the task's mjlab env, and its `rl:ppo` options |
| `scripts/make_training_video.py` | Renders the training-progression video from the checkpoints of a run |
| `scripts/check_checkpoint_fits_task.py` | Checks a checkpoint against the model in the task's `rl_cfg.py`, and converts it to that model's parameter names |
| `scripts/push_to_cyberwave.py` | Uploads `cyberwave_task/`, the specs and a checkpoint to the Cyberwave RL task |
| `scripts/test_cyberwave_task.py` | Runs the Cyberwave task export locally under mjlab with a checkpoint |
| `scripts/mirror_to_cyberwave.py` | Replays the policy and mirrors the arm onto the Cyberwave twin (playground mode) |
| `export/task_export_v2/` | The Cyberwave RL task export after the push |
| `SO101_REPAIR_HANDOFF.md` | Notes on the state of the Cyberwave RL task |

## Cloud training on Cyberwave

`cyberwave_task/training.py` is what the `cyberwave-rl-task` cloud node calls. Run locally (GPU, mjlab) from the folder that
holds the exported task package, the default recipe (8M steps, 512 envs) reached 100% success on 512 evaluation episodes:

```bash
python -m cw_prince_patels_workspace_so101_paddle_ball_balance.training --out /tmp/run
```

It has not been run on the Cyberwave cloud node yet. The shapes of `job`, `on_progress` and the return value are not
publicly documented, so the adapter accepts the likely variants.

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
