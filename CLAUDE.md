# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Multi-agent RL research project: a drone fleet learns to explore tunnel maps cooperatively, using BenchMARL on a vectorised TorchRL environment. `README.md` has the full list of CLI options.

## Commands

Dependencies live in `.venv/` (no requirements file or lint config in the repo). Only `train.py`, `evaluate.py`, `analyze.py` and `play.py` live at the repo root; everything else is under the `src/` package and is imported as `src.<module>`. Scripts are run as modules from the repo root (`python -m train`, `python -m play`).

```bash
# tests (the env var avoids a crash from the ROS pytest plugins installed on this machine)
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest tests/test_tunnel_env.py::test_load_map

.venv/bin/python -m train                                  # CPU sampling defaults
.venv/bin/python -m train --sampling-device cuda --n-envs 512 --frames-per-batch 25600 --eval-interval 204800
.venv/bin/python -m evaluate runs/<experiment>   # small_maps/val + big_maps/val, writes runs/<experiment>/evaluation/
.venv/bin/python -m evaluate tremaux --n-agents 4                     # baseline from src/algo/, writes runs/Baseline_tremaux/evaluation/
.venv/bin/python -m evaluate runs/<experiment> --skip-video-gen  # tables and plots only
.venv/bin/python -m analyze policy_probe runs/<experiment>       # finer analyses, writes runs/<experiment>/analyses/
.venv/bin/python -m play tremaux --map small_maps/val/<map>.csv  # animate one episode
```

`train.py` refuses to start unless `--frames-per-batch` is a multiple of `--n-envs`, and `--eval-interval` / `--checkpoint-interval` are multiples of `--frames-per-batch`. Without `--checkpoint-interval`, the only checkpoint is written at the end of the run.

`envs/old_envs/` is referenced by 3 tests (`test_specs`, `test_envs_are_independent`, `test_rollout_auto_resets`), but is missing from the repo, so those tests fail with `FileNotFoundError`.

## Architecture

Keep the draws from `env.rng` in the same order when touching `src/simulation/`, so seeded rollouts stay reproducible.

### Map format and coordinates

- The first CSV line is `start_col,start_row,diameter`, while `TunnelMap.start` is `(row, col)`.
- `diameter` is read from the file, not computed. It sets the stall truncation limit, so it must be kept correct when a map is edited.
- `set_maps` pads all maps with walls up to the largest map plus `view_range` on each side, which keeps rays and moves in bounds. `TunnelEnv.positions` is in padded coordinates; use `agent_positions()` or `snapshot()` for map coordinates.

### Environment

All state is batched tensors of shape `(num_envs, ...)`, with per-agent data under the `"drone"` group. Keep new logic vectorised.

- **Actions and observations are egocentric**: each drone stores a `headings` entry (up/right/down/left), set to the direction of its last actual move and drawn at random on reset. Actions are `stay, forward, left, right, back` and the rays point forward, left, right, back relative to the heading. Tests fix headings with `face()` before checking moves or rays.
- **Actor observations are local and map-size independent**: 4 relative rays of `view_range` cells (`blocked`, `drone`), a shared-cell flag, and an optional one-hot ID. The actor deliberately never sees which cells were explored. This is why a policy can run on unseen maps of any size.
- **Communication** (`communication=True`): all channel state lives in `env.comm` (`Communication`, `None` when disabled), whose `Speaker` emits each drone's message from its last observation. `signal_routing` spreads it by BFS through the tunnel (own cell excluded) and, per relative direction, keeps only the nearest speakers by tunnel distance (ties are all kept and `received_signals` takes their max), and the last 4 observation entries hold the signal received per relative direction. The env also outputs `prev_observation` and `routing` so that each buffer row holds everything `SpeakerTrainer` (callback in `src/benchmarl_task.py`) needs, even with shuffled minibatches. The trainer recomputes the messages in the graph, reinjects them, and backpropagates `-Â·log π(a | õ)` through the frozen actor, then copies the weights into the collector and test envs. Never modify in place the tensors returned by the env (`routing`, `prev_observation`): clone them first.
- **Observation layout**: rays, then the 2 diagonal cells if `diagonal_view`, the shared-cell flag, the one-hot ID if `hot_vector`, and the 4 received signals last if `communication`. Old checkpoints have none of the options, so every new input must stay behind a flag.
- **Global state is MAPPO-only**: `train.py` sets `global_state` when `--algo mappo`, and the CNN critic gets a `(H, W, 3)` boolean image of walls, explored and drones. `state_shape` is fixed when specs are built, and after `set_maps` with other dimensions `_global_map` returns zeros. That is harmless at evaluation because the critic is not used.
- **Move resolution** (`_move_agents`) is simultaneous: head-on swaps are blocked, contested cells go to a random priority winner, and a loop over `n_agents` propagates blocked chains.
- **Episode end**: `terminated` means fully explored. `truncated` means `max_steps` reached, or no new cell found for `diameter` steps.
- **Action masks** only rule out moves into walls.

### BenchMARL integration

- `TunnelExperiment` subclasses `Experiment`. `_setup_task` swaps the test env to the eval maps with `fixed_maps=True`, so each env index plays a fixed map and `evaluation_episodes = len(eval_maps)` covers each map once. `_setup_algorithm` forces on-policy buffer storage to CPU to save GPU memory.
- `train.py` starts from BenchMARL's YAML configs and overrides them in `build_experiment`. It also monkeypatches `generate_exp_name` to get the `runs/<timestamp>_...` folder names.
- `evaluate.py` is only the CLI: the episodes run in `src/evaluation/evaluators.py`, the jobs in `src/evaluation/jobs.py`, and `src/evaluation/results.py` writes the outputs: `table/` (CSV and `summary.md`) and `visual/` (style, plots and videos). The evaluation does not go through BenchMARL's rollout: it builds its own `TunnelEnv` from the run's task config, disables the env's stall truncation, ends each episode itself when every reachable cell is explored or after `--patience` × diameter steps without discovery (curves are frozen after the end), and normalises coverage by the cells reachable from the start (`TunnelMap.n_reachable`, protocol of `doc/protocole.md`).
- The evaluation runs every (run, mode, map set, chunk of maps) job, then every video, in `src/utils/process_pool.py`'s `ProcessPool`; workers report steps through a shared counter. The pool starts one `forkserver` process per task (modules preloaded) and learns the memory of each task kind from the PSS of its processes (`/proc/<pid>/smaps_rollup`, sampled every 0.25 s, ×1.2 margin). A queued task starts only while the estimates of the running tasks plus its own fit `--memory-fraction` × `MemAvailable` at launch, and while the live `MemAvailable` still covers it; at most `--workers` run at once. `--device` defaults to `cuda`: the GPU only pays off with large batches, so on `cuda` each (run, mode, map set) is one chunk, while on `cpu` the chunks depend on `--workers`. Chunks and device change the random draws: compare evaluations only at the same `--device` and `--workers`. Every 16 steps, `run_episodes` removes the finished episodes from the batch (`TunnelEnv.keep`, which also rebuilds the specs), since a batch otherwise runs until its slowest episode ends; coverage stays on the device until then, and the video frames are buffered by `Recorder`. Workers return a `Clip` (cut and subsampled to `--video-max-frames`), rendered to H.264 MP4 by matplotlib's `FFMpegWriter`, which streams frames to the system `ffmpeg` (needs `libx264`). It has two evaluators sharing `run_episodes`: `PolicyEvaluator` (checkpoint, modes greedy and stochastic) and `AlgorithmEvaluator` (an `src/algo/` baseline, single mode `baseline`). Baselines subclass `src.algo.base.Algorithm` and implement `decide(td)` with batched tensors, and must list every per-env tensor they keep in `state`, since `run_episodes` drops finished episodes from the env and the algorithm (`keep`); `act` adds a random escape when a drone was blocked by another one, since head-on swaps are never resolved by the environment.
- `run_episodes` takes `Observer`s (`src/evaluation/observers.py`): `start` after reset, `step` after every env step (with the stepped td, `alive` and `active`), `flush` and `keep` every 16 steps when finished episodes are dropped. Row `i` of the batch is env `alive[i]`, i.e. episode `alive[i] // n_maps` of map `alive[i] % n_maps`; `active` is false for episodes that already ended but are not dropped yet, so an observer must mask with it. `Recorder` (video frames) and the progress counter are observers.
- `analyze.py` runs the analyses of `src/analyses/` (registry `ANALYSES`) on the same episodes as the evaluation, one process, one batch per (run, mode, map set). An `Analysis` creates one observer per batch (`observer(run, mode, maps)`) and writes `runs/<experiment>/analyses/<name>/` (`write`). An analysis with `needs_episodes = False` (`policy_probe`) plays no episode: `collect(run, evaluator)` runs once per run. `policy_probe` turns the scenes of `src/analyses/situations/constants.py` into matrices and passes them to `perception.observations` / `perception.action_masks` (`src/simulation/perception.py`), which `TunnelEnv._observations` / `_action_masks` also call with the env's own state. `evaluate.py` and `analyze.py` share their episode options through `src/evaluation/cli.py`.
- `src/evaluation/evaluators.py` aliases `multi_agent_RL.benchmarl_task` and `benchmarl_task` to `src.benchmarl_task` in `sys.modules`, so checkpoints pickled before the moves to the repo root and then to `src/` still load. Keep this alias, and note that renaming or moving `src/benchmarl_task.py` breaks checkpoint reloading.

## Git

- Never mention Claude or Claude Code in commits or PRs: no `Co-Authored-By` trailer, no "Generated with Claude Code" line.

## Research conventions

- Maps live in `envs/small_maps/` (all 15x15, training defaults) and `envs/big_maps/` (all 50x50), each split into `train/`, `val/` and `test/`, with the same families in both sets (test files have the same names). Keep every map of a set at the set's size. `train/` is for training, `val/` for tuning and evaluation during training. `test/` is for final evaluation only and must never be used to tune anything.
- The key metric is `coverage_at_episode_end` (`eval/coverage_at_episode_end` on the validation maps).
- `runs/` is gitignored. Runs of one experiment go in `runs/<experiment>/` (`train.py --experiment`), with the evaluation in `runs/<experiment>/evaluation/`.
