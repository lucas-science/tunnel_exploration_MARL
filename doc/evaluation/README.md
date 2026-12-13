[← Main README](../../README.md) · [← Previous: Training](../train/README.md) · [Next: Analyses →](../analysis/README.md)

# Evaluation

`evaluate.py` plays the trained runs of an experiment, or a non-learned baseline, on a fixed set of maps and episodes, and writes tables, plots and optional videos.

## Usage

```bash
python -m evaluate runs/<experiment>                 # every run of the experiment, on big_maps/test
python -m evaluate runs/<experiment> --video         # also render the videos
python -m evaluate tremaux --n-agents 4              # a baseline, writes runs/Baseline_tremaux/evaluation/
python -m evaluate runs/<experiment> --maps big_maps/val --output evaluation_val
```

The target is an experiment folder (one run per training seed), a single run folder, or the name of a baseline algorithm.

Each run is evaluated from the checkpoint named in `checkpoints/best.txt` (written during training), otherwise from its last checkpoint. Evaluation never chooses a checkpoint.

## Protocol

- Each run is played in two modes: `greedy` (most likely action) and `stochastic` (sampled action). A baseline is played in a single mode, `baseline`.
- An episode ends when every reachable cell is explored, or when no new cell is found for `--patience` × the map diameter steps. `--max-steps` is only a safety cap.
- Coverage is measured on the cells reachable from the start.
- Every run and every baseline plays the same maps, episodes and seed, so they start from the same initial headings.
- A score is first averaged over the episodes of each map, then over the maps of a group (all maps, or one map family).

## Options

| Option | Default | |
| --- | --- | --- |
| `--maps` | `big_maps/test` | maps or folders, relative to `envs/` |
| `--episodes` | 30 | episodes per map and per run |
| `--patience` | 2 | an episode stops after `patience` × map diameter steps without discovering a cell |
| `--max-steps` | 10000 | safety cap on the episode length |
| `--seed` | 0 | the same seed for every run |
| `--output` | `evaluation` | results subfolder, e.g. `evaluation_val` for `--maps big_maps/val` |
| `--device` | `cuda` if available | device of the environment and the policy. On `cuda`, each (run, mode, map set) is a single batch; on `cpu`, it is split into chunks of maps |
| `--workers` | 8 on cpu, 3 on cuda | upper bound on the parallel processes; fewer run at once when the memory measured for each task does not fit the budget |
| `--memory-fraction` | 0.7 | share of the memory available at launch that the evaluation may use |
| `--message-ablation` | `none` | communication runs only, see [Message ablation](#message-ablation) |

Results only match between evaluations with the same `--device` and `--workers`, since the chunks change the random draws.

### Videos

| Option | Default | |
| --- | --- | --- |
| `--video` | off | render the videos, for the first run only. Without it, no video is written |
| `--video-maps` | `big_maps` | map sets that get videos (one per family and mode) |
| `--video-max-frames` | 500 | frames per video at most; longer episodes are evenly subsampled (trails and coverage curve stay complete) |
| `--fps` | 5 | frame rate |
| `--no-signal` | off | communication runs: do not draw the signal. Otherwise each drone's signal area is drawn in its colour, more opaque as its message is higher, with the message value next to the drone |

## Outputs

Results go to `runs/<experiment>/<output>/`, split by map set:

| File | Content |
| --- | --- |
| `summary.md` / `summary.csv` | per mode, over all maps then per map family: final coverage and share of episodes reaching 100 % |
| `coverage_over_time.csv` | mean coverage per step, per mode and group, with its 95 % CI |
| `coverage_per_map.csv` | mean coverage per step for each run, mode and map |
| `episodes.csv` | length, final coverage, solved flag and steps to 100 % (empty if never reached) of every episode |
| `plots/<set>/coverage.png` | mean coverage per step over all maps, mean ± std band over runs, log step axis |
| `plots/<set>/coverage_by_family.png` | the same curve, one panel per map family |
| `plots/<set>/final_coverage.png` | final coverage per map family and mode, ± std over runs |
| `animation/<set>/<family>/<map>_<mode>.mp4` | with `--video`: first episode of each family's first map, with drone trails, signals and coverage curve, cut 10 steps after the last discovery |

### Statistics

Tables show the mean ± standard deviation over runs (`summary.csv` also keeps the Student 95 % CI). With a single run (a baseline, or a folder holding one run) there is no spread over runs: tables show the mean [95 % CI over episodes] instead, each episode index giving one score averaged over the maps (`ci_over` column of `summary.csv`). The syntheses use this CI for the error bars of the baselines.

## Message ablation

For runs trained with `--communication`, the messages can be replaced at evaluation time to see what they carry:

```bash
python -m evaluate runs/<experiment> --message-ablation none shuffle constant zero
```

| Mode | Messages received |
| --- | --- |
| `none` | the real ones |
| `shuffle` | permuted at random across drones and episodes at each step: presence kept, content lost |
| `constant` | every drone sends the mean message of the step |
| `zero` | silence, the received signals are all 0 |

The signal received from a direction tells whether a drone is in that direction within `--communication-range` tunnel cells, and gives that drone's message. `none` − `shuffle` measures what the message content brings; `shuffle` − `zero` what the presence of a drone brings. Each mode other than `none` writes to `<output>_message_<mode>/`, read in a synthesis as `<experiment>@<mode>` (see `research/resultats/communication/`).

## Baselines

Any algorithm of `src/algo/` can be given instead of a folder. It plays the same maps, episodes, seed, collisions and coverage measure as the policies, and produces the same files.

| Option | Default | |
| --- | --- | --- |
| `--n-agents` / `--view-range` | 4 / 3 | environment of the algorithm |
| `--experiment` | `Baseline_<algo>` | output folder in `runs/` |

| Algorithm | Behaviour |
| --- | --- |
| `random` | uniform legal move, `stay` only when no move is possible (Q1 reference) |
| `random_forward` | goes forward whenever it can, otherwise left or right at random, and back only in a dead end |
| `left_hand` / `right_hand` | goes straight until it touches a wall, then keeps it on its left (right) |
| `tremaux` | Trémaux: marks each passage it takes, turns back when it reaches an already visited cell through a new passage, otherwise takes the least marked passage. Each drone keeps its own marks |
| `tremaux_shared` | the same with marks shared by the whole fleet |
| `frontier` | goes to the nearest known cell it has not visited, along known cells; each drone only knows what it has seen with its 4 rays (Q2 individual map baseline) |
| `frontier_shared` | the same with a map shared by the whole fleet (Q2 shared map baseline) |

A drone whose move was blocked by another drone takes a random legal move with probability 0.5, so that two drones facing each other in a corridor do not stay stuck.

To add an algorithm, subclass `src.algo.base.Algorithm`: `reset()` initialises its memory after the environment reset, `decide(td)` returns one action per drone (`(num_envs, n_agents)`, the same egocentric actions as the policies) and can read the environment through `self.env`. Then register it in `ALGORITHMS` in `src/algo/__init__.py`.

## Code

| Module | Content |
| --- | --- |
| `src/evaluation/evaluators.py` | episodes of a policy or a baseline |
| `src/evaluation/observers.py` | hooks called at every step |
| `src/evaluation/jobs.py` | parallel jobs, chunks of maps |
| `src/evaluation/cli.py` | options shared with `analyze.py` |
| `src/evaluation/results.py`, `table/` | statistics, CSV rows, `summary.md` / `summary.csv` |
| `src/evaluation/visual/` | figure style, plots, videos |

---

[← Main README](../../README.md) · [← Previous: Training](../train/README.md) · [Next: Analyses →](../analysis/README.md)
