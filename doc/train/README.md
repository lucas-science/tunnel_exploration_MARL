[← Main README](../../README.md) · [Next: Evaluation →](../evaluation/README.md)

# Training

`train.py` trains one policy per seed with BenchMARL on the training maps, evaluates it on the validation maps during training, and keeps the best checkpoint.

## Usage

```bash
python -m train --sampling-device cuda \
    --n-envs 512 --frames-per-batch 25600 --frames 5120000 \
    --eval-interval 204800 --early-stop-in-number-of-validation 8 \
    --seed 0 1 2 3 4 --experiment <experiment>
```

Put all the seeds of one condition in the same `--experiment`: evaluation and syntheses treat that folder as one experiment, one run per seed.

`--frames-per-batch` must be a multiple of `--n-envs`, and `--eval-interval` / `--checkpoint-interval` multiples of `--frames-per-batch`. The script refuses to start otherwise: a mismatch would make the collector round the batch size and the run crash at the end, before the final checkpoint.

## Options

### Algorithm and model

| Option | Default | |
| --- | --- | --- |
| `--algo` | `mappo` | `mappo`, `ippo`, `qmix`, `vdn`, `iql` |
| `--model` | `mlp` | `mlp`, or `gru` (memory, slower) |
| `--minibatch-size` / `--epochs` | 2000 / 15 | PPO minibatch size and number of passes over each batch |
| `--entropy-coef` | 0 | weight of the entropy bonus in the PPO loss (`mappo` / `ippo` only); > 0 keeps the policy stochastic longer |

### Environment

| Option | Default | |
| --- | --- | --- |
| `--maps` | `big_maps/train` | maps or folders, relative to `envs/`, uniformly picked during training |
| `--n-agents` / `--view-range` / `--max-steps` | 4 / 3 / 500 | number of drones, ray length, episode length. An episode is also truncated when the team discovers no new cell for as many steps as the map's diameter, so a drone always has time to cross the map |
| `--reward-mode` / `--reward-alpha` | `grouped` / 0.5 | `grouped`: every drone gets the number of cells discovered by the team. `mixed`: α × own new cells + (1 − α) × team new cells |
| `--step-penalty` | 0.01 | subtracted from the reward at every step |

### Observation

Every option below is a flag (no value) that adds inputs to the observation. It is saved with the run, so evaluation and analyses rebuild the same observation.

| Option | |
| --- | --- |
| `--hot-vector` | appends the drone's one-hot ID, so drones can learn different roles (fixes the number of agents) |
| `--diagonal-view` | the drone also sees the 2 cells left and right of the end of its forward ray (`view_range` ahead, 1 aside), to spot a junction at the edge of its view. Seen as blocked when the end of the forward ray is blocked. Adds 4 inputs |
| `--communication` | each drone has a speaker network that emits a message in [0, 1] at every step. It travels through the tunnel up to `--communication-range` cells and is read at the next step on 4 extra inputs (forward, left, right, back, relative to the heading). The speaker is trained by backpropagating the receivers' PPO loss through their frozen actor (`train/drone_loss_speaker`) |

| Option | Default | |
| --- | --- | --- |
| `--communication-range` | 6 | signal range in tunnel cells |
| `--message-noise` | 0.1 | Gaussian noise added to the messages during collection only, which keeps the receivers sensitive to the channel |
| `--speaker-lr` | 3e-4 | learning rate of the speaker |

### Validation, checkpoints and early stop

| Option | Default | |
| --- | --- | --- |
| `--eval-maps` | `big_maps/val` | maps or folders played at each validation. Empty (`--eval-maps`) to validate on the training maps |
| `--eval-interval` | 120 000 | validate every N frames, logged as `eval/coverage_at_episode_end` (coverage of each env's first episode) |
| `--eval-mode` | `stochastic` | `stochastic` samples the actions, `greedy` takes the most likely one. Stochastic covers far more on `big_maps` (the greedy policy loops), so it is the one used to pick the best checkpoint and to stop early |
| `--eval-repeats` | 4 | episodes per validation map at each validation, to reduce the noise of the stochastic evaluation |
| `--checkpoint-method` | `best` | `best`: at each validation that beats the best `eval/coverage_at_episode_end` so far, save a checkpoint and point `checkpoints/best.txt` to it. `last`: no `best.txt`, the last checkpoint is used |
| `--checkpoint-interval` | 0 | also save every N frames |
| `--early-stop-window-length` | 5 | number of last validations averaged into `eval/coverage_moving_average` |
| `--early-stop-in-number-of-validation` | 0 | stop when the moving average has not increased for N validations (0: never); 8 is a good value at `--eval-interval 204800` |

`best.txt` is the only place where a checkpoint is chosen: evaluation, analyses and `play` all read it.

### Budget and hardware

| Option | Default | |
| --- | --- | --- |
| `--frames` | 3 000 000 | training budget |
| `--n-envs` | 120 | episodes simulated in parallel |
| `--frames-per-batch` | 6000 | frames collected per iteration; keep it equal to `--n-envs` × 50 (at least 25 steps per env) |
| `--sampling-device` | `cpu` | device of the environment and the collection; `cuda` is worth it from ~1024 envs |
| `--device` | `cuda` if available | device of the training |

On CPU, ~120 envs are enough (more barely speeds up). On GPU, the MAPPO global map limits the batch size, which is held twice on the training device: on a 4 GB GPU, use 512 envs × 50 steps (about 3 GB reserved); 768 fits but is tight, 1024 runs out of memory. The replay buffer stays in RAM. Run only one training at a time on the GPU.

### Run management

| Option | Default | |
| --- | --- | --- |
| `--seed` | 0 | one or more seeds; one run per seed, named `..._seed<N>` |
| `--experiment` | empty | subfolder of `runs/` to save the runs in, e.g. `Classiques/<name>`. Syntheses find an experiment by its folder name at any depth, so keep names unique |
| `--loggers` | `csv tensorboard` | also `wandb` (needs `pip install wandb` + `wandb login`) |

## Outputs

Each run goes to `runs/<experiment>/<timestamp>_..._seed<N>/`:

- one CSV per logged metric, the key one being `eval/coverage_at_episode_end`;
- `checkpoints/checkpoint_<frames>.pt` (every checkpoint is kept) and `checkpoints/best.txt`. A final checkpoint is always written at the end of the run.

## Training curves

```bash
tensorboard --logdir runs   # then open http://localhost:6006
```

---

[← Main README](../../README.md) · [Next: Evaluation →](../evaluation/README.md)
