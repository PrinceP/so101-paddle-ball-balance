# SO101 paddle ball balance

An SO-101 arm holding a table-tennis paddle learns to keep a ping-pong ball on it.
The scene is a [Cyberwave](https://cyberwave.com) environment exported to MuJoCo; the
policy is trained locally with PPO ([skrl](https://skrl.readthedocs.io)) on parallel CPU sims.

Built for the Cyberwave hackathon (Simulation Track).

![The locally trained policy balancing the ball in the Cyberwave cloud simulation](docs/gifs/cyberwave_sim_balance.gif)

*The Cyberwave environment page in Simulate mode (3x speed). The arm twin is driven through the Cyberwave SDK by the locally trained policy.*

**Demo video: [`media/submission_V1_under3min.mp4`](media/submission_V1_under3min.mp4)** (2 min 53 s, with voice-over, explained on screen: the problem, the two Cyberwave assets, the environment, the simulation with no controller, the architecture, training, the slow link, and the policy in the Cyberwave simulation). The same video with no audio is [`media/submission.mp4`](media/submission.mp4) (2 min 56 s); its timed subtitles are in [`media/submission.srt`](media/submission.srt), and the narration script is in [`media/submission_narration.md`](media/submission_narration.md). The video shows the first 27 s of the 60 s Cyberwave run; the full clip is [`media/cyberwave_sim_balance.mp4`](media/cyberwave_sim_balance.mp4).

| Video | Preview |
|---|---|
| [Policy in the Cyberwave simulation](media/cyberwave_sim_balance.mp4), 58 s, real time | GIF above |
| [Cyberwave simulation with no controller](media/cyberwave_sim_no_controller.mp4), 7 s | [GIF](docs/gifs/cyberwave_sim_no_controller.gif) |
| [Training progression](media/training_progress.mp4), 11 s | [GIF](docs/gifs/training_progress.gif) |
| [Local demo](media/demo.mp4), 30 s | [GIF](docs/gifs/demo.gif) |
| [Demo video](media/submission_V1_under3min.mp4), 2 min 53 s, with voice-over | [GIF](docs/gifs/submission.gif) (6x speed) |

## Architecture

The assets and the environment are built on Cyberwave. The scene is exported and the policy is trained on a local PC.
The trained policy then runs the arm twin in the Cyberwave cloud simulation through the SDK.

```mermaid
%%{init: {"theme": "base", "flowchart": {"nodeSpacing": 40, "rankSpacing": 45, "curve": "basis"}, "themeVariables": {"fontFamily": "DejaVu Sans, Arial", "fontSize": "20px", "lineColor": "#3b4a63", "clusterBkg": "#f7f9fc", "clusterBorder": "#9fb3d1", "edgeLabelBackground": "#ffffff"}}}%%
flowchart LR
  subgraph S1["1. Build on Cyberwave"]
    A1["Assets<br/>SO-101 arm with paddle,<br/>table-tennis ball"]
    A2["Environment<br/>Ping Pong Balance on SO101<br/>two digital twins"]
    A3["RL task<br/>SO101 Paddle Ball Balance"]
  end
  subgraph S2["2. Train on a local PC"]
    B1["MuJoCo scene<br/>exported from Cyberwave,<br/>SO-101 servo model added"]
    B2["PPO training<br/>parallel CPU MuJoCo sims<br/>gives the policy weights"]
  end
  subgraph S3["3. Run in the Cyberwave cloud simulation"]
    C1["Bridge on the local PC<br/>policy acts on a local copy of the scene<br/>that runs ahead by the command delay"]
    C2["Cyberwave cloud MuJoCo simulation<br/>arm twin and ball twin,<br/>shown in Simulate mode"]
  end

  A1 --> A2
  A2 --> A3
  A2 -- "export scene" --> B1
  B1 --> B2
  B2 -. "task code, training adapter,<br/>checkpoints, servo gains" .-> A3
  B2 -- "policy" --> C1
  C1 -- "joint targets, 50 Hz<br/>Cyberwave SDK" --> C2
  C2 -- "joint and ball state<br/>about 0.5 s old" --> C1

  classDef cw fill:#e6f0ff,stroke:#2f6fde,color:#0b2a66,stroke-width:2px;
  classDef pc fill:#eaf7ee,stroke:#2e8b57,color:#0f3d24,stroke-width:2px;
  class A1,A2,A3,C2 cw;
  class B1,B2,C1 pc;
```

The same diagram as an image: [`docs/gifs/architecture.png`](docs/gifs/architecture.png), source [`docs/architecture.mmd`](docs/architecture.mmd).

## End to end

**1. The scene is built on Cyberwave.** The environment "Ping Pong Balance on SO101" holds two digital twins: the SO-101 arm
with a table-tennis paddle, and the ball. This image is rendered by Cyberwave's own environment viewer
(`POST /api/v1/environments/{uuid}/preview`):

![Cyberwave environment preview](docs/screenshots/cyberwave_environment_preview.png)

**2. The scene is exported to MuJoCo and fixed.** The exported arm has position actuators without gains, so it collapses
under its own weight. The servo model of the public SO-101 MJCF is applied in memory at load time
(see [Fixes](#fixes-applied-to-the-exported-scene-in-memory-at-load-time)). The same servo gains were later written to the Cyberwave arm twin and asset, so the arm also holds itself up in Cyberwave's own simulation (before and after are in `assets_backup/`).

**3. The policy is trained locally.** PPO on 72 parallel CPU MuJoCo environments, 15M steps in about 25 minutes.
Six stages of training play the same episode; the curve is the success rate on held-out episodes
([video](media/training_progress.mp4)):

![Training progression](docs/gifs/training_progress.gif)

**4. The trained policy balances the ball** for the whole 10 s episode while the ball is shoved every 2.5 s
([demo video](media/demo.mp4)):

![Trained policy](docs/gifs/demo.gif)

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

**7. The policy balances the ball in the Cyberwave cloud simulation.** `scripts/drive_cyberwave_sim.py` starts a Cyberwave MuJoCo
simulation of the environment and drives the arm twin through the SDK with a locally trained policy (`weights/ppo_v6_quiet`).
Recorded from the environment page in Simulate mode ([video](media/cyberwave_sim_balance.mp4)):

Without a controller the arm holds its pose but the ball rolls off within a few seconds (left, the camera is being zoomed
during the clip). With the policy it stays on (right, 3x speed):

| No controller | Policy through the SDK |
|---|---|
| ![No controller](docs/gifs/cyberwave_sim_no_controller.gif) | ![Policy](docs/gifs/cyberwave_sim_balance.gif) |

| Run | Result |
|---|---|
| 1 (60 s requested) | Ball on the paddle for the full 60 s; mean distance from its start point 3.5 cm, largest 9.7 cm |
| 2 (90 s requested) | Ball on the paddle for 60.9 s, then it rolled off |

The link between this PC and the simulation is slow and uneven, so the policy cannot simply react to the stream:

- A joint command takes 0.2 to 0.55 s to act (it differs between simulation instances), and the state stream comes back
  about 0.5 s old, with the ball position only 13 to 20 times a second.
- Commands arrive in bursts: the simulated arm can hold still for 0.15 s and then jump.
- The simulation always starts with the arm upright (all joints zero) and the ball on the paddle.

What makes it work:

- **A local copy of the scene runs ahead of Cyberwave** by the command delay. The policy acts on the copy, and the same joint
  targets go to the Cyberwave arm. Each joint and ball measurement from Cyberwave is compared with the copy's state at that
  measurement's timestamp, and the copy is corrected by rewinding to that time and replaying. The ball that is balanced is
  the one in Cyberwave's physics.
- **The command delay is measured during the run** from the time shift between the arm's measured motion and the copy's.
- **The policy is trained for the upright start pose and to keep the arm quiet** (`--home zero`, a quarter of the joint speed,
  a penalty on arm speed). Earlier, faster-moving policies dropped the ball within 2 to 7 s, because every command burst
  became a large paddle-tilt error.

`ppo_v6_quiet` scores 100% on 100 held-out local episodes. `scripts/drive_cyberwave_sim.py --fake` rehearses the whole loop
against a local stand-in for the link (no cloud, no credits).

Not done: the policy has not been run by a hosted Cyberwave controller. Hosted inference and platform evaluation requests stay
pending on this workspace; the Cyberwave team has been told.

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

To balance the ball in the Cyberwave cloud simulation (needs a Cyberwave account with this environment, and a `.env` file with
`CYBERWAVE_API_KEY` and `CYBERWAVE_API_BASE_URL`; a simulation uses credits and is stopped at the end):

```bash
uv run python scripts/drive_cyberwave_sim.py weights/ppo_v6_quiet/final_agent.pt --fake --seconds 60   # local rehearsal, no account needed
uv run python scripts/drive_cyberwave_sim.py weights/ppo_v6_quiet/final_agent.pt --seconds 60          # the real Cyberwave simulation
```

The policy for the Cyberwave simulation was trained with:

```bash
uv run python scripts/train.py --name ppo_v6_quiet --total-steps 8e6 --home zero --max-latency 2 --act-hist 3 \
  --start-joint-noise 0.01 --servo-rand --push-speed 0.05 --action-scale 0.006 --action-rate-penalty 0.1 --action-penalty 0.1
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
| `scripts/drive_cyberwave_sim.py` | Balances the ball in the Cyberwave cloud simulation with a local policy, through the SDK (`--fake` for a local rehearsal) |
| `scripts/make_submission_video.py` | Cuts `media/submission.mp4` and the GIFs in `docs/gifs/` from the clips in `media/` |
| `scripts/record_cyberwave_run.sh` | Records the Cyberwave page's 3D viewport (X11) while `drive_cyberwave_sim.py` runs |
| `weights/ppo_v6_quiet/` | Policy for the upright start pose with a quiet arm, used in the Cyberwave simulation (`ppo_v4_upright`, `ppo_v5_smooth`: earlier attempts) |
| `assets_backup/` | The two Cyberwave assets as downloaded, and the servo-gain change made to the arm twin and asset |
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

## License

The code, weights and media of this project are released under the [MIT License](LICENSE). The SO-101 model and servo
parameters come from TheRobotStudio/SO-ARM100 and stay under Apache-2.0.
