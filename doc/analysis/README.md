[← Main README](../../README.md) · [← Previous: Evaluation](../evaluation/README.md) · [Next: Watch an episode →](../play/README.md)

# Analyses

`analyze.py` looks inside a trained policy, or a baseline: which action it takes in which situation, and whether the drones of a run behave differently.

## Usage

```bash
python -m analyze actions_by_situation runs/<experiment>     # plays episodes on big_maps/test
python -m analyze actions_by_situation tremaux               # a baseline
python -m analyze policy_probe runs/<experiment>             # no episode, a few seconds
python -m analyze actions_by_situation policy_probe runs/<experiment>   # several at once
python -m analyze ablation runs/<experiment>                 # communication runs: message ablation
```

`analyze.py` takes the same episode and parallelism options as `evaluate.py` (`--maps`, `--episodes`, `--patience`, `--max-steps`, `--seed`, `--device`, `--workers`, `--memory-fraction`, `--n-agents`, `--view-range`, `--experiment`, see the [evaluation guide](../evaluation/README.md#options)) and plays the episodes through the same parallel job pool, once for all the analyses requested. Each analysis writes to `runs/<experiment>/analyses/<name>/`.

## Analyses

### `actions_by_situation`

Plays episodes on `--maps` and counts, at every step, the action each drone takes in the situation it observes. A situation is the free distance forward, left, right and back, and the distance to the first drone seen in each direction, relative to the drone's heading (`src/analyses/situations/encoding.py`).

| File | Content |
| --- | --- |
| `actions_by_situation.csv` | probability of each action, mean ± std over runs, per map set, mode, situation and drone, with the share of steps in that situation, its number of steps `count` and the drone's own `drone_count` |
| `actions_by_situation_<set>_<mode>.png` | the situations of `SITUATIONS` (no drone in view), with their number of steps `n` |
| `actions_by_situation_drones_<set>_<mode>.png` | the situations of `SITUATIONS_WITH_DRONES` |

The constants of `src/analyses/situations/constants.py` only choose which situations are plotted; the frequencies come from the episodes.

### `policy_probe`

Plays no episode. Builds the observation of drone `A` in each hand-made scene of `src/analyses/situations/constants.py` (grouped by type in `SITUATION_TYPES` and `DRONE_SITUATION_TYPES`), plus the left-right mirror of each asymmetric scene (`src/analyses/situations/families.py`), with the environment's own perception (full 7×7 scenes, outside = wall). It gives the observation every drone ID and reads the action probabilities of each run's network (masked softmax of the logits). Trained runs without communication only.

| File | Content |
| --- | --- |
| `policy_probe.csv` | action probabilities per run, scene and drone |
| `policy_probe_mean.csv` | the same, mean ± std over runs |
| `specialization.csv` | mean total variation distance between the drones of a run, against the one between runs for the same drone, per scene |
| `specialization_by_family.csv` | that distance averaged over the scenes of each type for each run, then mean ± std over runs |
| `specialization_by_situation/{solo,drones}/<type>.png` | between-drone distance per scene of the type, mean ± std over runs |
| `action_by_situation/{solo,drones}/<type>.png` | action probabilities of each drone in each scene of the type, first run only |

### `ablation`

Runs trained with `--communication` only. Replays every run with its messages replaced, to see what they carry. The real messages (`none`) are always played in the same pass, so every variant plays exactly the same episodes (same maps, seed, device and workers).

```bash
python -m analyze ablation runs/<experiment> --ablations shuffle constant zero
```

| Variant | Messages received |
| --- | --- |
| `none` | the real ones |
| `shuffle` | permuted at random across drones and episodes at each step: presence kept, content lost |
| `constant` | every drone sends the mean message of the step |
| `zero` | silence, the received signals are all 0 |

The signal received from a direction tells whether a drone is in that direction within `--communication-range` tunnel cells, and gives that drone's message. Hence the effects:

| Effect | Difference | Measures |
| --- | --- | --- |
| `content` | `none` − `shuffle` | what the message content brings |
| `presence` | `shuffle` − `zero` | what knowing a drone is in range brings |
| `total` | `none` − `zero` | what the whole channel brings |

| Option | Default | |
| --- | --- | --- |
| `--ablations` | `shuffle constant zero` | variants played besides `none` |

| File | Content |
| --- | --- |
| `<variant>/` | the same files as an evaluation (`summary.csv`, `coverage_per_map.csv`, plots, ...) for each variant |
| `effects.csv` | each effect per map set, mode and group (all maps, then each family), **paired by run**: the difference is taken within each run, then mean ± std and Student 95 % CI over runs |

In a synthesis, `<experiment>@<variant>` reads `analyses/ablation/<variant>/` (see `research/resultats/communication/`). Compare the variants with `<experiment>@none`, not with the evaluation, which may have been played on other episodes. The `none` variant is the base pass of `analyze.py`, so `analyze actions_by_situation ablation` plays it once for both analyses.

## Adding an analysis

Subclass `src.analyses.base.Analysis` and register it in `ANALYSES` in `src/analyses/__init__.py`:

- `observer()` returns a factory (e.g. the `Observer` class) built in each worker; the observer sees every step of the base pass, and its `result()` is sent back to the main process;
- `passes()` asks for extra passes, `{name: prepare_env}`, where `prepare_env(env, seed)` alters the environment (as `ablation` does with the messages);
- `receive(pass_name, coverage_over_time, episode_lengths, observations, out)` gets each pass: the base pass (`BASE_PASS`) then the extra ones, with the observer results per (run, mode, map set);
- `write(out)` writes the results;
- with `needs_episodes = False`, `collect(run, evaluator)` is called once per run instead, and no episode is played.

---

[← Main README](../../README.md) · [← Previous: Evaluation](../evaluation/README.md) · [Next: Watch an episode →](../play/README.md)
