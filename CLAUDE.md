# CLAUDE.md

Multi-agent RL research project: a drone fleet learns to explore tunnel maps cooperatively, using BenchMARL on a vectorised TorchRL environment. `README.md` is the overview; the full list of CLI options is in `doc/train/README.md`, `doc/evaluation/README.md`, `doc/analysis/README.md` and `doc/play/README.md`. Keep them in sync when an option changes.

## Commands

Dependencies live in `.venv/`, pinned in `requirements.txt` (no lint config in the repo). Only `train.py`, `evaluate.py`, `analyze.py`, `synthesize.py` and `play.py` live at the repo root; everything else is under the `src/` package and is imported as `src.<module>`. Scripts are run as modules from the repo root (`python -m train`, `python -m play`).

```bash
# tests (the env var avoids a crash from the ROS pytest plugins installed on this machine)
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest tests/test_tunnel_env.py::test_load_map

.venv/bin/python -m train                                  # CPU sampling defaults
.venv/bin/python -m train --sampling-device cuda --n-envs 512 --frames-per-batch 25600 --eval-interval 204800
.venv/bin/python -m evaluate runs/<experiment>   # big_maps/test, writes runs/<experiment>/evaluation/
.venv/bin/python -m evaluate tremaux --n-agents 4                     # baseline from src/algo/, writes runs/Baselines/Baseline_tremaux/evaluation/
.venv/bin/python -m evaluate runs/<experiment> --video  # also renders the videos
.venv/bin/python -m analyze policy_probe runs/<experiment>       # finer analyses, writes runs/<experiment>/analyses/
.venv/bin/python -m synthesize --list                            # experiments of runs/ and the parameters that differ
.venv/bin/python -m synthesize research/resultats/<slug>              # cross-experiment synthesis from its synthesis.yaml
.venv/bin/python -m play tremaux --map big_maps/val/<map>.csv  # animate one episode
```

`train.py` refuses to start unless `--frames-per-batch` is a multiple of `--n-envs`, and `--eval-interval` / `--checkpoint-interval` are multiples of `--frames-per-batch`. With the default `--checkpoint-method best`, a checkpoint is saved at each evaluation that beats the best validation coverage and `checkpoints/best.txt` points to it; a final checkpoint is always written.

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

- `TunnelExperiment` subclasses `Experiment`. `_setup_task` swaps the test env to the eval maps with `fixed_maps=True`, so env index `i` plays map `i % len(eval_maps)` and `evaluation_episodes = len(eval_maps) * --eval-repeats` covers each map `--eval-repeats` times. The test env auto-resets envs whose episode ends before `max_steps`, so `_on_evaluation_end` reads the coverage at each env's first `done` (`first_episode_coverage`), never at the last step. The evaluation is stochastic by default (`--eval-mode`), and runs trained before 2026-12-13 logged a greedy `eval/coverage_at_episode_end` read at the last step. `_setup_algorithm` forces on-policy buffer storage to CPU to save GPU memory.
- `train.py` starts from BenchMARL's YAML configs and overrides them in `build_experiment`. It also monkeypatches `generate_exp_name` to get the `runs/<timestamp>_...` folder names.
- Evaluation (`evaluate.py`, `src/evaluation/`) and analyses (`analyze.py`, `src/analyses/`) are documented in `src/evaluation/CLAUDE.md` and `src/analyses/CLAUDE.md`. Evaluation and analyses play one job per (run, mode, map set) through the same process pool; the device changes the random draws, `--workers` does not: compare results only at the same `--device`.
- Every cross-experiment figure or number (ablations, comparisons, coverage against steps / T*) goes through `python -m synthesize` and `src/synthesis/`, following the `synthesis` skill: no one-off script.
- `src/evaluation/evaluators.py` aliases `multi_agent_RL.benchmarl_task` and `benchmarl_task` to `src.benchmarl_task` in `sys.modules`, so checkpoints pickled before the moves to the repo root and then to `src/` still load. Keep this alias, and note that renaming or moving `src/benchmarl_task.py` breaks checkpoint reloading.

## Git

- Never mention Claude or Claude Code in commits or PRs: no `Co-Authored-By` trailer, no "Generated with Claude Code" line.

## Research conventions

- Maps live in `envs/small_maps/` (all 15x15, used by every run trained before 2026-12-09, no longer used) and `envs/big_maps/` (all 50x50, training and evaluation defaults), each split into `train/`, `val/` and `test/`, with the same families in both sets (test files have the same names). Keep every map of a set at the set's size. `train/` is for training, `val/` for tuning and evaluation during training. `test/` is for final evaluation only and must never be used to tune anything.
- The key metric is `coverage_at_episode_end` (`eval/coverage_at_episode_end` on the validation maps).
- `runs/` is gitignored. Runs of one experiment go in one folder (`train.py --experiment`), with the evaluation in its `evaluation/` and the analyses in its `analyses/`. Experiments are grouped in subfolders (`runs/Baselines/`, `runs/Classiques/`, `runs/Communications/`): `train.py --experiment Classiques/<name>`. Syntheses find an experiment by its folder name at any depth (`src/synthesis/catalog.py`, `experiment_folders`), so experiment names must stay unique across `runs/`.
