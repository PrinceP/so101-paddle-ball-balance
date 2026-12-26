# SO101 Paddle Ball Balance: Cyberwave export

Cyberwave regenerates this file on every export, so edits to it are lost.

When the export generates per-entity models, each model is compiled with its
bundled assets before the ZIP is returned. This catches invalid references and
missing assets; it does not validate policy training or task success. Run a CPU
smoke test and verify observations, actions, rewards and termination conditions
before starting training. Cross-entity sensor references are excluded from the
individual entity files; author scene-level sensing in the task configuration.
Put your own notes in `README.md`.

- Task id: `cw_prince_patels_workspace_so101_paddle_ball_balance`
- Task uuid: `361e489e-d538-467b-9382-e6a60bf7041c`
- Environment: Ping Pong Balance on SO101 (`2aa2bbab-04e8-4582-9b04-57572b289f60`)
- Runtime: `cyberwave-rl` on `cpu`, bundle
  `latest` (`cyberwave_export.json` -> `runtime`)
- Entrypoints: `env_cfg.py` (`make_env_cfg`), `rl_cfg.py`
  (`make_rl_cfg`), registry `registry.py`

## Who owns which file

Cyberwave owns these files and rewrites them on every export. Change the
RL Task page (Scene, Actions, Observations, Parameters, RL Config) instead
of the files:

- `CYBERWAVE.md`
- `README.md`
- `__init__.py`
- `actions.py`
- `cyberwave_export.json`
- `models/**`
- `observations.py`
- `params.py`
- `registry.py`
- `rl_cfg.py`
- `scene_bindings.py`
- `scene_cfg.py`
- `task_export/**`
- `task_sources/__init__.py`

Every other file is yours. Cyberwave ships it unchanged and never
regenerates it. `README.md`, `__init__.py`, `registry.py` and
`rl_cfg.py` are generated only when you have not supplied your own;
once you upload or edit one, your copy is what ships.

`cyberwave_export.json` -> `ownership` maps every file in this export to
`"user"` or `"cyberwave"`.

`scene_bindings.py` opens with a summary of the task (action and
observation dimensions, commands, control rate) and holds the authored
specs (`ACTION_SPEC`, `OBSERVATION_SPEC`, ...) as plain literals. The
strict `cyberwave_task_spec.py` is not part of the ZIP; the RL Task page
and `GET /api/v1/rl-tasks/361e489e-d538-467b-9382-e6a60bf7041c/task-spec.py` still serve it.

## Tune it with `params.py`

`params.py` is generated from the RL Task page's **Parameters** tab: a
frozen `TaskParams` dataclass with every tunable (default, unit, bounds),
the presets, and `load_params()`. A spec value written as
`"params.<name>"` in `scene_bindings.py` (annotated with a
`# = <default>` comment) is read from the same `TaskParams` when
`env_cfg.py` builds the env:

```python
from .params import load_params

P = load_params()                          # defaults
P = load_params("play")                    # a preset on top
P = load_params(overrides={"<name>": 0.2}) # per-run values
```

Unknown names raise `TaskParamsError` with a did-you-mean hint. Change the
defaults on the Parameters tab rather than in `params.py`.

## Run it locally with cyberwave-rl

1. Unzip into the `tasks/` folder of a `cyberwave-rl` checkout. The ZIP
   root is the `cw_prince_patels_workspace_so101_paddle_ball_balance/` package, and `tasks/` is gitignored:

   ```bash
   unzip cw_prince_patels_workspace_so101_paddle_ball_balance.zip -d cyberwave-rl/tasks/
   ```

2. First time only, build the image and create your personal run config
   (`make setup` copies `config/run_config_template.py` to
   `config/run_config.py`):

   ```bash
   cd cyberwave-rl && make build && make setup
   ```

3. Register exported tasks. `make run_cfg` only sees this task once
   `config/run_config.py` calls the loader, so uncomment these lines in it:

   ```python
   from tasks import discover_and_register_all

   discover_and_register_all()
   ```

   `tasks.exports.register_all_exported_tasks` is the same function. It
   imports every `tasks/<package>/registry.py` and calls its
   `register_<package>_tasks(register)` function. Only a registry at the
   package root (`registry.py`) is discovered. `python -m infer` and the
   local sim runner call the loader themselves.

4. Start the container, then train or play:

   ```bash
   make start
   # train (GPU, MJWarp)
   make run_cfg arg_overrides="--task=cw_prince_patels_workspace_so101_paddle_ball_balance --num_envs=1024"
   # CPU smoke run
   make run_cfg arg_overrides="--task=cw_prince_patels_workspace_so101_paddle_ball_balance --num_envs=2 --max_steps=10 --device=cpu --sim_backend=mujoco_wrapper"
   # play a checkpoint
   make run_cfg arg_overrides="--task=cw_prince_patels_workspace_so101_paddle_ball_balance --play=True --headless=False --num_envs=4 --checkpoint=<path/to/checkpoint.pt>"
   ```

   `make run_cfg_sync`, `make run_cfg_debug` and `make run_cfg_debug_wait`
   take the same `arg_overrides`. `make list_tasks` does not run the
   loader, so it does not list exported tasks.

5. Inspect the resolved config. `make describe` prints the timing, the
   task parameters with where each value came from, and every action,
   observation, reward, termination and event term. It and the
   `--task_preset` / `--task_params` flags below need a recent
   `cyberwave-rl` checkout; if `make help` does not list `describe`, pull
   first:

   ```bash
   make describe TASK=cw_prince_patels_workspace_so101_paddle_ball_balance
   # a preset plus overrides, built on CPU for action dims and observation slices
   make describe TASK=cw_prince_patels_workspace_so101_paddle_ball_balance arg_overrides="--task_preset=<name> --task_params='{\"<param>\": <value>}' --build"
   ```

   Training and play take the same flags:
   `--task_preset=<name> --task_params='<json>'`. Each run writes
   `task_params.json` and `resolved_env_cfg.{md,json}` to its run directory.

## Train on Cyberwave

Cloud training runs on the `cyberwave-rl-task` cloud node. Start a training
job from the RL Task page, or with
`POST /api/v1/rl-tasks/361e489e-d538-467b-9382-e6a60bf7041c/training-jobs`. The node downloads the
frozen task bundle, checks its sha256, extracts it as `tasks/cw_prince_patels_workspace_so101_paddle_ball_balance/`
and calls `run_training(job=..., output_dir=..., on_progress=...)` from the
bundle's `training.py`. It does not use `registry.py`, so a task without a
`training.py` cannot train on the cloud node.

## Import local edits back

Zip the `cw_prince_patels_workspace_so101_paddle_ball_balance/` folder and upload it with **Import task ZIP** on the RL
Task page, or `POST /api/v1/rl-tasks/361e489e-d538-467b-9382-e6a60bf7041c/import.zip`. Files that
`ownership` marks `"cyberwave"` are skipped. A generated fallback you edited
locally (its content no longer matches `generated_sha256`) is imported as
yours. `params.py` is always regenerated from the Parameters tab, so it is
never imported; if it no longer matches `reserved_sha256` the import warns
that your edits to it were discarded.
