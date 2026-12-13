[← Main README](../../README.md) · [← Previous: Analyses](../analysis/README.md)

# Watch an episode

`play.py` plays one episode of a trained run or a baseline and shows the same animation as the evaluation videos: map, drone trails, signals (communication runs) and coverage curve.

## Usage

```bash
python -m play runs/<experiment>/<run> --mode stochastic --map big_maps/val/val_026_grid_city.csv
python -m play tremaux --n-agents 4 --save tremaux.mp4
```

The episode ends as in the evaluation (patience 2 × the map diameter). The policy is loaded from the checkpoint named in `checkpoints/best.txt`, otherwise from the last one.

## Options

| Option | Default | |
| --- | --- | --- |
| `target` | | a run folder, or a baseline name from `src/algo/` |
| `--map` | `big_maps/val/val_026_grid_city.csv` | map, relative to `envs/` |
| `--mode` | `greedy` | `greedy` or `stochastic`, for a policy |
| `--seed` | 0 | seed of the episode |
| `--n-agents` / `--view-range` | 4 / 3 | baseline only: environment of the algorithm |
| `--save` | | write an MP4 to this path instead of opening a window (needs `ffmpeg`) |

---

[← Main README](../../README.md) · [← Previous: Analyses](../analysis/README.md)
