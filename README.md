# Multi-agent RL for tunnel exploration

A fleet of drones learns to explore tunnel maps cooperatively with
[BenchMARL](https://github.com/facebookresearch/BenchMARL) (MAPPO, QMIX, ...).
The environment is a vectorised TorchRL env: it simulates many episodes at once.

## Maps

Two map sets, `envs/small_maps/` (every map 15×15, used by the first experiments) and `envs/big_maps/` (every map 50×50, used for training and evaluation by default), with the same families and the same splits:

| Folder | Maps (small / big) | Usage |
| --- | --- | --- |
| `<set>/train/` | 70 / 72 | training |
| `<set>/val/` | 14 / 14 (2 per train family) | evaluation during training, hyperparameter and reward tuning |
| `<set>/test/` | 15 / 15 | final evaluation only, never used to tune anything. The 7 train families plus 8 unseen ones (spiral, binary tree, tiny dead end, ...), one map each, with the same file names in both sets |
`<set>/catalog.csv` describes every map and its split.


## Train

```bash
python -m train --sampling-device cuda \
    --n-envs 512 --frames-per-batch 25600 --frames 5120000 \
    --eval-interval 204800 --checkpoint-interval 204800 \
    --seed 0 1 2 3 4 --experiment <experiment>
```

`--frames-per-batch` must be a multiple of `--n-envs`, and `--eval-interval` /
`--checkpoint-interval` multiples of `--frames-per-batch`. The script refuses to
start otherwise: a mismatch would make the collector round the batch size and the
run crash at the end, before the final checkpoint.

| Option | Default | |
| --- | --- | --- |
| `--algo` | `mappo` | `mappo`, `ippo`, `qmix`, `vdn`, `iql` |
| `--model` | `mlp` | `mlp`, or `gru` (memory, slower) |
| `--maps` | `big_maps/train` | maps or folders, relative to `envs/`, uniformly picked during training |
| `--eval-maps` | `big_maps/val` | maps or folders used by the evaluation; each map is played `--eval-repeats` times per evaluation. Empty (`--eval-maps`) to evaluate on the training maps |
| `--n-agents` / `--view-range` / `--max-steps` | 4 / 3 / 500 | environment. An episode is also truncated when the team discovers no new cell for as many steps as the map's diameter (the longest shortest path between two reachable cells), so a drone always has time to cross the map |
| `--reward-mode` / `--reward-alpha` | `grouped` / 0.5 | reward |
| `--hot-vector` | not set | flag, no value: add `--hot-vector` to enable. Appends the drone's one-hot ID to its observation, so drones can learn different roles (fixes the number of agents) |
| `--diagonal-view` | not set | flag: the drone also sees the 2 cells left and right of the end of its forward ray (`view_range` ahead, 1 aside), to spot a junction at the edge of its view. Hidden (seen as blocked) when the end of the forward ray is blocked. Adds 4 inputs |
| `--communication` | not set | flag: each drone has a speaker network that emits a message in [0, 1] at every step. It travels through the tunnel up to `--communication-range` cells and is read at the next step on 4 extra inputs (forward, left, right, back, relative to the heading). The speaker is trained by backpropagating the receivers' PPO loss through their frozen actor (`train/drone_loss_speaker`) |
| `--communication-range` / `--message-noise` / `--speaker-lr` | 6 / 0.1 / 3e-4 | signal range in tunnel cells, Gaussian noise added to the messages during collection only (keeps the receivers sensitive to the channel), learning rate of the speaker |
| `--frames` | 3 000 000 | training budget |
| `--n-envs` | 120 | episodes simulated in parallel. On CPU, ~120 is enough (more barely speeds up). On GPU (`--sampling-device cuda`), the MAPPO global map limits the batch size, which is held twice on the training device: on a 4 GB GPU, use 512 envs × 50 steps (about 3 GB reserved); 768 fits but is tight, 1024 runs out of memory. The replay buffer stays in RAM; run only one training at a time on the GPU |
| `--frames-per-batch` | 6000 | frames collected per iteration; keep it equal to `--n-envs` × 50 (at least 25 steps per env). `--eval-interval` and `--checkpoint-interval` must be multiples of it |
| `--sampling-device` | `cpu` | `cuda` runs the env and the collection on GPU; worth it from ~1024 envs |
| `--entropy-coef` | 0 | weight of the entropy bonus in the PPO loss (`--algo mappo` / `ippo` only); > 0 keeps the policy stochastic longer |
| `--eval-interval` | 120 000 | evaluate every N frames (logged as `eval/coverage_at_episode_end`, the coverage of each env's first episode); must be a multiple of `--frames-per-batch` |
| `--eval-mode` | `stochastic` | `stochastic` samples the actions from the policy, `greedy` takes the most likely one. Stochastic covers far more on `big_maps` (the greedy policy loops), so it is the one used to pick `best.txt` and stop early |
| `--eval-repeats` | 4 | episodes per validation map at each evaluation, to reduce the noise of the stochastic evaluation; the evaluation runs `len(eval maps)` × N envs |
| `--checkpoint-interval` | 0 | save every N frames (multiple of `--frames-per-batch`) |
| `--checkpoint-method` | `best` | `best`: at each evaluation that beats the best `eval/coverage_at_episode_end` so far, save a checkpoint and point `checkpoints/best.txt` to it. `last`: no `best.txt`, the last checkpoint is used |
| `--early-stop-window-length` | 5 | number of last validations averaged into `eval/coverage_moving_average` |
| `--early-stop-in-number-of-validation` | 0 | stop the run when the moving average has not increased for N validations (0: never stop early); 8 is a good value at `--eval-interval 204800` |
| `--seed` | 0 | one or more seeds; one run per seed, named `..._seed<N>` |
| `--experiment` | empty | subfolder of `runs/` to save the run in, e.g. `Experience1` |
| `--loggers` | `csv tensorboard` | also `wandb` (needs `pip install wandb` + `wandb login`) |

Results go to `runs/<run>/`: one CSV per metric (the key one is
`coverage_at_episode_end`) and `checkpoints/checkpoint_<frames>.pt`. Every checkpoint is kept.
Without `--checkpoint-interval`, the checkpoint is only written at the end of the run,
so an interrupted or crashed run loses its policy.

## Training curves

```bash
pip install tensorboard   # once
tensorboard --logdir runs # Open http://localhost:6006. 
```

## Evaluate an experiment

Put the runs of one experiment in the same folder, one training seed per run:

```bash
python -m evaluate runs/<Experience> --select-checkpoint --episodes 10   # once, after training
python -m evaluate runs/<Experience>
```

`--select-checkpoint` plays every checkpoint of every run on the `--maps` (never `test`), in both modes, and keeps the one with the best final coverage averaged over modes and map sets. It writes `checkpoints/selection.csv` (score of each checkpoint) and `checkpoints/best.txt`, which every later evaluation, analysis or `play` reloads. Without `best.txt`, the last checkpoint is used.

| Option | Default | |
| --- | --- | --- |
| `--maps` | `big_maps/val` | maps or folders, relative to `envs/`. Use `test` maps only for the final evaluation |
| `--episodes` | 30 | episodes per map and per run |
| `--patience` | 2 | an episode stops after `patience` × map diameter steps without discovering a cell |
| `--max-steps` | 10000 | safety cap on the episode length |
| `--seed` | 0 | the same seed for every run, so all runs start from the same initial headings |
| `--fps` | 5 | video frame rate |
| `--skip-video-gen` | off | skip the videos. Otherwise they are written for the first run only (seed 0) |
| `--video-maps` | `big_maps` | map sets that get videos (one per family and mode) |
| `--no-signal` | off | do not draw the signal in the videos. Otherwise, for runs trained with `--communication`, each drone's signal area is drawn in its colour, more opaque as its message is higher, with the message value next to the drone |
| `--video-max-frames` | 500 | frames per video at most. Longer episodes are evenly subsampled (trails and coverage curve stay complete) |
| `--device` | `cuda` if available | device of the environment and the policy. On `cuda`, each (run, mode, map set) is a single batch; on `cpu`, it is split into chunks of maps. Results only match between evaluations with the same device and `--workers` |
| `--workers` | 8 on cpu, 3 on cuda | upper bound on the parallel processes; fewer run at once when the memory measured for each task does not fit the budget. On `cpu`, each (run, mode, map set) is split into chunks of maps so that a single run or a baseline also uses every worker; the videos are rendered in the same pool |
| `--memory-fraction` | 0.7 | share of the memory available at launch that the evaluation may use. Tasks start only while their measured memory fits in it |
| `--select-checkpoint` | off | pick the best checkpoint of each run instead of evaluating (see above) |
| `--output` | `evaluation` | results subfolder, e.g. `evaluation_test` for `--maps big_maps/test` |
| `--message-ablation` | `none` | runs trained with `--communication` only: one or more of `none`, `shuffle` (messages permuted at random across drones and episodes at each step), `constant` (every drone sends the mean message of the step), `zero` (silence, the received signals are all 0). Each mode other than `none` writes to `<output>_message_<mode>` |

Each run is played in two modes, `greedy` (most likely action) and `stochastic`
(sampled action). An episode ends when every reachable cell is explored, or when no new cell is found for
`--patience` × the map diameter steps (`--max-steps` is only a safety cap). Coverage is
measured on the cells reachable from the start. Results go to
`runs/Experience1/evaluation/` (or `runs/<run>/evaluation/` when given a single run):

Results are split by map set (`small_maps`, `big_maps`: the first folder of the map path), since a policy can behave very differently on larger maps.

| Output files | Content |
| --- | --- |
| `summary.md` / `summary.csv` | an overview with the metrics of each map set side by side, then for each set, per mode, over all maps then per map family: final coverage, share of episodes reaching 100 % |
| `coverage_over_time.csv` | mean coverage per step per mode and group, with its 95 % CI |
| `coverage_per_map.csv` | mean coverage per step for each run, mode and map |
| `episodes.csv` | length, final coverage, solved flag and steps to 100 % (empty if never reached) of every episode |
| `plots/<set>/coverage.png` | mean coverage per step over all maps, mean ± std band over runs, log step axis |
| `plots/<set>/coverage_by_family.png` | the same curve, one panel per map family |
| `plots/<set>/final_coverage.png` | final coverage per map family and mode, bars with ± std over runs |
| `evaluation/animation/<set>/<family>/<map>_<mode>.mp4` | one per family and mode of the `--video-maps` sets (first episode of the family's first map): map, drone trails, signal of each drone (communication runs) and coverage curve, cut 10 steps after the last discovery |

Each run is first averaged per map, then over the maps of a group. Tables show the mean ± standard deviation over runs (`summary.csv` also keeps the Student 95 % CI).
With a single run (an experiment folder holding one run, or a run folder), the std and CI are left empty.

To check what the messages carry, compare the ablations on the same episodes:

```bash
python -m evaluate runs/<Experience> --skip-video-gen --message-ablation none shuffle constant zero
```

The signal received from a direction gives two things: whether a drone is in that direction within `--communication-range` tunnel cells, and that drone's message. `none` − `shuffle` measures what the message content brings. `shuffle` − `zero` measures what the presence of a drone brings. In a synthesis, `<Experience>@<mode>` reads `evaluation_message_<mode>/` (see `doc/resultats/communication/`).



## Evaluate a baseline algorithm

`evaluate.py` also takes the name of a non-learned algorithm from `src/algo/` instead of a folder:

```bash
python -m evaluate tremaux --n-agents 4   # writes runs/Baseline_tremaux/evaluation/
```

The algorithm plays the same maps, episodes, seed, collisions and coverage measure as the policies, in a single mode `baseline`, and produces the same files (videos in `evaluation/animation/`).
A drone whose move was blocked by another drone takes a random legal move with probability 0.5, so that two drones facing each other in a corridor do not stay stuck.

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



To add an algorithm, subclass `src.algo.base.Algorithm`: `reset()` initialises its memory after the environment reset, `decide(td)` returns one action per drone (`(num_envs, n_agents)`, same egocentric actions as the policies) and can read the environment through `self.env`. Then register it in `ALGORITHMS` in `algo/__init__.py`.

## Finer analyses

```bash
python -m analyze actions_by_situation runs/<experiment>               # big_maps/val
python -m analyze actions_by_situation tremaux --maps big_maps/val   # a baseline
python -m analyze policy_probe runs/<experiment>                # no episode, a few seconds
```

`analyze.py` plays the same episodes as `evaluate.py` (same options: `--maps`, `--episodes`, `--patience`, `--seed`, `--device`…) and runs one or more analyses on them, in a single pass. Each one writes to `runs/<experiment>/analyses/<name>/`.

| Analysis | Output |
| --- | --- |
| `actions_by_situation` | probability of each action per drone in each situation seen, relative to the drone's heading. A situation is the free distance forward, left, right and back, and the distance to the first drone seen in each direction (`src/analyses/situations/encoding.py`): `actions_by_situation.csv` (mean ± std over runs, per map set, mode, situation and drone, with the share of steps in that situation, its number of steps `count` and the drone's own `drone_count`), `actions_by_situation_<set>_<mode>.png` (the situations of `SITUATIONS`, no drone in view, with their number of steps `n`), `actions_by_situation_drones_<set>_<mode>.png` (those of `SITUATIONS_WITH_DRONES`) |
| `policy_probe` | no episode played: builds the observation of the drone `A` in each scene of `src/analyses/situations/constants.py` (grouped by type in `SITUATION_TYPES` and `DRONE_SITUATION_TYPES`), plus the left-right mirror of each asymmetric scene, added to the same type (`src/analyses/situations/families.py`), with the env's own perception (full 7x7 scenes, outside = wall; rays, diagonals if `diagonal_view`), gives it every ID, and reads the action probabilities of each run's network (masked softmax of the logits). Trained runs without communication only: `policy_probe.csv` (per run, scene and drone), `policy_probe_mean.csv` (mean ± std over runs), `specialization.csv` (mean total variation distance between drones of the same run, against the one between runs for the same drone, with the type of each scene), `specialization_by_family.csv` (that distance averaged over the scenes of each type for each run, then mean ± std over runs), `specialization_by_situation/{solo,drones}/<type>.png` (between-drone distance per scene of the type, mean ± std over runs, horizontal bars), and `action_by_situation/{solo,drones}/<type>.png` (action probabilities of each drone in each scene of the type, for the first run only) |

To add an analysis, subclass `src.analyses.base.Analysis` (`observer(run, mode, maps)` returns an `Observer` that sees every step, `write(out)` writes the results; with `needs_episodes = False`, `collect(run, evaluator)` is called once per run instead and no episode is played) and register it in `ANALYSES` in `src/analyses/__init__.py`.

## Cross-experiment syntheses

```bash
python -m synthesize --list                        # experiments of runs/, their differing parameters, seeds, evaluated or not
python -m synthesize doc/resultats/id_reward    # regenerates figures/, tables/ and sources.md
```

A synthesis compares several evaluated experiments. It is described by `doc/resultats/<slug>/synthesis.yaml`: experiments (a list of names, or a `select` filter on their parameters), the factors that may differ between them (`vary`, checked), baselines, map sets, modes, figures (`bars`, `ablation`, `curves` of coverage against steps / T*, with display options such as `ylim`, `size`, `labels`, `colors`) and tables (`final_coverage`, `solved_rate`, `reached_90_rate`, `steps_to_90`, `coverage_at`, `coverage_auc`, or one metric per map family). Unknown keys are errors. `sources.md` lists the runs, parameters and files read. The format is detailed in `.claude/skills/synthesis/SKILL.md`.

## Watch an episode

```bash
python -m play runs/<experiment>/<run> --mode stochastic --map big_maps/val/val_026_grid_city.csv
python -m play tremaux --n-agents 4 --save tremaux.mp4
```

Plays one episode of a run or a baseline and shows the same animation as the evaluation videos (`--save` writes an MP4 instead).

## Tests

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest
```

`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` is only needed if ROS is installed on the machine.

## Files

| File | Content |
| --- | --- |
| `src/tunnel_map.py` | Load a CSV map. First line: start column, start row, map diameter; then one row per line (`1` wall, `0` tunnel) |
| `src/tunnel_env.py` | Vectorised TorchRL environment |
| `src/simulation/` | Environment logic, one module per problem: geometry, movement, perception, communication, rendering |
| `src/benchmarl_task.py` | Plugs the environment into BenchMARL, and trains the speaker (`SpeakerTrainer`) |
| `train.py` | Training script |
| `evaluate.py` | Evaluate the runs of an experiment or a baseline algorithm, with videos |
| `src/algo/` | Non-learned baseline algorithms (random, wall following, Trémaux, frontiers) |
| `play.py` | Plays and animates one episode of a run or a baseline |
| `src/evaluation/` | Evaluation: episodes (`evaluators.py`), step observers (`observers.py`), shared CLI options (`cli.py`), parallel jobs (`jobs.py`), outputs (`results.py`) |
| `analyze.py`, `src/analyses/` | Finer analyses run on the evaluation episodes, one module per analysis |
| `synthesize.py`, `src/synthesis/` | Cross-experiment syntheses described by a YAML: experiment catalog, strict data loading, metrics, figures, tables and provenance |
| `src/evaluation/table/` | Statistics (`stats.py`), CSV rows (`rows.py`) and `summary.md` / `summary.csv` (`summary.py`) |
| `src/evaluation/visual/` | Figure style (`style.py`), plots (`plots.py`) and videos (`animation.py`) |
| `src/utils/` | Memory-aware process pool used by the evaluation (`process_pool.py`), run folder names (`run_name.py`) |
