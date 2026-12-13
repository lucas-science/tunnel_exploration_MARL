# Multi-agent RL for tunnel exploration

A fleet of drones learns to explore unknown tunnel networks cooperatively, with
[BenchMARL](https://github.com/facebookresearch/BenchMARL) (MAPPO, IPPO, QMIX, VDN, IQL)
on a vectorised TorchRL environment that simulates many episodes at once. Each drone only
sees a few cells around it, has no memory and no map: the project studies how far such
local, reactive policies can go, and what a small learned communication channel adds.

![Training maps](envs/big_maps/train_preview.png)

## Research questions

- **Q1.** Without memory or communication, can a learned multi-agent policy explore better than a biased random walk?
- **Q2.** Can a limited communication channel (one learned scalar signal per drone) compete with sharing a map?

The full protocol (conditions, metrics, hypotheses) is in [research/protocole.md](research/protocole.md).

## Results

The protocol, the results and the slides are indexed in [research/README.md](research/README.md) (in French).

Every reported figure and table is regenerated from the evaluated runs by `python -m synthesize`.
Each folder holds the write-up (`resultats.md`), the figures, the tables and the provenance of every number (`sources.md`).

| Study | Question |
| --- | --- |
| [research/resultats/id_reward](research/resultats/id_reward/resultats.md) | effect of the drone ID and of the reward on coverage |
| [research/resultats/specialization](research/resultats/specialization/resultats.md) | do drones with an ID learn different roles? |
| [research/resultats/communication](research/resultats/communication/resultats.md) | what does the learned message carry? |

## Environment

| Element | Definition |
| --- | --- |
| Actions | `stay`, `forward`, `left`, `right`, `back`, relative to the drone's heading (the direction of its last move) |
| Observation | 4 rays of `view_range` cells (forward, left, right, back): wall and drone per cell, plus a shared-cell flag. Optional: one-hot ID, diagonal cells, received signals. The actor never sees which cells are explored, so a policy runs on maps of any size |
| Reward | new cells discovered by the team (or a mix of own and team discoveries), minus a step penalty |
| Critic | MAPPO only: a CNN over the global map (walls, explored cells, drones), used during training only |
| Episode end | every reachable cell explored, or no new cell for a number of steps set by the map's diameter |
| Metric | final coverage: share of the cells reachable from the start that the team explored |

## Data

Maps are 50×50 CSV grids in `envs/big_maps/`, grouped by family (organic galleries, grid city, braided maze, comb, bottleneck, ...) and split once:

| Split | Maps | Usage |
| --- | --- | --- |
| `train/` | 72 | training |
| `val/` | 14 (2 per train family) | evaluation during training, choice of the checkpoint, hyperparameter and reward tuning |
| `test/` | 15 | final evaluation only, never used to tune anything: the 7 train families plus 8 unseen ones (spiral, binary tree, tiny dead end, ...) |

`envs/big_maps/catalog.csv` describes every map (size, reachable cells, dead ends, junctions, loops, diameter). `envs/small_maps/` holds 15×15 versions of the same families, only used by the runs trained before 2026-12-09.

A map file starts with `start_col,start_row,diameter`, then one row per line (`1` wall, `0` tunnel). The diameter (longest shortest path between two reachable cells) is read from the file, not computed: keep it correct when editing a map.

## Installation

Python 3.12, with the versions pinned in `requirements.txt`:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Videos need `ffmpeg` on the `PATH`.

## Quick start

Every script runs as a module from the repository root.

```bash
# 1. train 5 seeds of one condition (keeps the best checkpoint on val)
python -m train --sampling-device cuda --n-envs 512 --frames-per-batch 25600 --frames 5120000 \
    --eval-interval 204800 --early-stop-in-number-of-validation 8 \
    --seed 0 1 2 3 4 --experiment MyExperiment

# 2. evaluate it on the test maps, and a baseline on the same episodes
python -m evaluate runs/MyExperiment
python -m evaluate tremaux

# 3. look inside the policy
python -m analyze actions_by_situation policy_probe runs/MyExperiment

# 4. compare experiments (figures and tables for research/resultats)
python -m synthesize research/resultats/<study>

# 5. watch one episode
python -m play runs/MyExperiment/<run> --mode stochastic
```

## Documentation

| Step | Script | Guide |
| --- | --- | --- |
| Train a policy | `train.py` | [doc/train/README.md](doc/train/README.md) |
| Evaluate runs and baselines | `evaluate.py` | [doc/evaluation/README.md](doc/evaluation/README.md) |
| Analyse a policy's behaviour | `analyze.py` | [doc/analysis/README.md](doc/analysis/README.md) |
| Watch an episode | `play.py` | [doc/play/README.md](doc/play/README.md) |
| Compare experiments | `synthesize.py` | below |

### Cross-experiment syntheses

```bash
python -m synthesize --list                 # experiments of runs/, their differing parameters, seeds, evaluated or not
python -m synthesize research/resultats/<study>  # regenerates figures/, tables/ and sources.md
```

A synthesis is described by `research/resultats/<study>/synthesis.yaml`: the experiments (names or a filter on their parameters), the factors allowed to differ (checked), the baselines, map sets and modes, the figures (`bars`, `ablation`, `curves` of coverage against steps / T*) and the tables (`final_coverage`, `solved_rate`, `reached_90_rate`, `steps_to_90`, `coverage_at`, `coverage_auc`, or one metric per map family). Unknown keys are errors. `sources.md` lists the runs, parameters and files read. The format is detailed in `.claude/skills/synthesis/SKILL.md`.

## Repository structure

```
train.py, evaluate.py, analyze.py, synthesize.py, play.py   entry points
envs/                     maps (big_maps, small_maps), split into train / val / test
src/
  tunnel_map.py           CSV map loader
  tunnel_env.py           vectorised TorchRL environment
  simulation/             geometry, movement, perception, communication, rendering
  benchmarl_task.py       BenchMARL task, best checkpoint and early stop, speaker training
  algo/                   non-learned baselines (random, wall following, Trémaux, frontiers)
  evaluation/             episodes, parallel jobs, tables, plots, videos
  analyses/               finer analyses of a policy
  synthesis/              cross-experiment figures and tables
  utils/                  memory-aware process pool, run folder names
tests/                    unit tests
doc/                      usage guides (train, evaluation, analysis, play)
research/                 protocol, results, slides
runs/                     trained runs and evaluations (not versioned)
```

## Tests

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest
```

`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` is only needed if ROS is installed on the machine.
