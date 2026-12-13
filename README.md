# Multi-agent RL for tunnel exploration

Drones learn to explore unknown tunnel maps as a team. Each drone sees only a few cells around it and has no map and no memory. Training uses [BenchMARL](https://github.com/facebookresearch/BenchMARL) (MAPPO, IPPO, QMIX, VDN, IQL) on a vectorised TorchRL environment.

![Training maps](envs/big_maps/train_preview.png)

## Questions

1. Without memory or communication, does a learned policy explore better than a biased random walk?
2. Can one learned scalar message per drone compete with sharing a map?

Protocol, results and slides (in French): [research/README.md](research/README.md).

| Study | Question |
| --- | --- |
| [id_reward](research/resultats/id_reward/resultats.md) | effect of the drone ID and of the reward |
| [specialization](research/resultats/specialization/resultats.md) | do drones with an ID take different roles? |
| [communication](research/resultats/communication/resultats.md) | what does the message carry? |

## Environment

- **Actions**: `stay`, `forward`, `left`, `right`, `back`, relative to the drone's heading.
- **Observation**: 4 rays of `view_range` cells (wall, drone) and a shared-cell flag. Optional: one-hot ID, diagonal cells, received messages. The drone never sees which cells are explored, so a policy runs on maps of any size.
- **Reward**: new cells found by the team (or a mix of own and team finds), minus a step penalty.
- **Critic**: MAPPO only, a CNN over the global map, used during training only.
- **Episode end**: map fully explored, or no new cell for as many steps as the map's diameter.
- **Metric**: final coverage, the share of reachable cells explored.

## Maps

50×50 CSV grids in `envs/big_maps/`, by family (organic, grid city, braided maze, comb, bottleneck, ...):

| Split | Maps | Use |
| --- | --- | --- |
| `train/` | 72 | training |
| `val/` | 14 | checkpoint choice and tuning |
| `test/` | 15 | final evaluation only: the 7 train families + 8 unseen ones |

A file starts with `start_col,start_row,diameter`, then one row per line (`1` wall, `0` tunnel). The diameter is read, not computed: keep it right when editing a map. `catalog.csv` describes every map. `envs/small_maps/` (15×15) is only used by runs trained before 2026-12-09.

## Install

Python 3.12, `ffmpeg` for videos.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

Run every script as a module from the repo root.

```bash
python -m train --seed 0 1 2 3 4 --experiment MyExperiment   # keeps the best checkpoint on val
python -m evaluate runs/MyExperiment                         # test maps
python -m evaluate tremaux                                   # a baseline, same episodes
python -m analyze actions_by_situation policy_probe runs/MyExperiment
python -m synthesize research/resultats/<study>              # figures and tables of a study
python -m play runs/MyExperiment/<run> --mode stochastic     # watch one episode
```

On GPU, train with `--sampling-device cuda --n-envs 512 --frames-per-batch 25600 --eval-interval 204800`.

Guides: [train](doc/train/README.md), [evaluate](doc/evaluation/README.md), [analyze](doc/analysis/README.md), [play](doc/play/README.md). A synthesis is described by `research/resultats/<study>/synthesis.yaml` (format in `.claude/skills/synthesis/SKILL.md`); `python -m synthesize --list` shows the experiments and the parameters that differ.

## Layout

```
train.py evaluate.py analyze.py synthesize.py play.py
envs/        maps
src/         environment, BenchMARL task, baselines (algo/), evaluation/, analyses/, synthesis/
doc/         usage guides
research/    protocol, results, slides
runs/        trained runs and evaluations (not versioned)
tests/
```

## Tests

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest   # the variable is only needed with ROS installed
```
