from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import benchmarl.experiment.experiment as benchmarl_experiment
import torch
from benchmarl.algorithms import (
    IppoConfig,
    IqlConfig,
    MappoConfig,
    QmixConfig,
    VdnConfig,
)
from benchmarl.experiment import ExperimentConfig
from benchmarl.models import CnnConfig, GruConfig, MlpConfig

from src.benchmarl_task import SpeakerTrainer, TunnelExperiment, TunnelTask
from src.tunnel_map import resolve_maps
from src.utils.run_name import run_name

ALGORITHMS = {
    "mappo": MappoConfig,
    "ippo": IppoConfig,
    "qmix": QmixConfig,
    "vdn": VdnConfig,
    "iql": IqlConfig,
}
MODELS = {"mlp": MlpConfig, "gru": GruConfig}

RUNS_DIR = Path(__file__).parent / "runs"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--maps", nargs="+", default=["big_maps/train"])
    parser.add_argument("--eval-maps", nargs="*", default=["big_maps/val"])
    parser.add_argument("--algo", default="mappo", choices=ALGORITHMS)
    parser.add_argument("--model", default="mlp", choices=MODELS)
    parser.add_argument("--n-agents", type=int, default=4)
    parser.add_argument("--view-range", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--step-penalty", type=float, default=0.01)
    parser.add_argument(
        "--reward-mode", default="grouped", choices=["grouped", "mixed"]
    )
    parser.add_argument("--reward-alpha", type=float, default=0.5)
    parser.add_argument("--hot-vector", action="store_true")
    parser.add_argument("--diagonal-view", action="store_true")
    parser.add_argument("--communication", action="store_true")
    parser.add_argument("--communication-range", type=int, default=6)
    parser.add_argument("--message-noise", type=float, default=0.1)
    parser.add_argument("--speaker-lr", type=float, default=3e-4)
    parser.add_argument("--frames", type=int, default=3_000_000)
    parser.add_argument("--frames-per-batch", type=int, default=6000)
    parser.add_argument("--n-envs", type=int, default=120)
    parser.add_argument("--minibatch-size", type=int, default=2000)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--entropy-coef", type=float, default=0.0)
    parser.add_argument("--eval-interval", type=int, default=120_000)
    parser.add_argument(
        "--eval-mode", default="stochastic", choices=["stochastic", "greedy"]
    )
    parser.add_argument("--eval-repeats", type=int, default=4)
    parser.add_argument("--checkpoint-interval", type=int, default=0)
    parser.add_argument("--checkpoint-method", default="best", choices=["best", "last"])
    parser.add_argument("--early-stop-window-length", type=int, default=5)
    parser.add_argument("--early-stop-in-number-of-validation", type=int, default=0)
    parser.add_argument("--seed", type=int, nargs="+", default=[0])
    parser.add_argument("--experiment", default="", help="sous-dossier de runs/")
    parser.add_argument("--loggers", nargs="*", default=["csv", "tensorboard"])
    parser.add_argument("--sampling-device", default="cpu")
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    if args.frames_per_batch % args.n_envs:
        parser.error(
            f"--frames-per-batch ({args.frames_per_batch}) must be a multiple of "
            f"--n-envs ({args.n_envs}), e.g. {args.n_envs * 50}"
        )
    if args.eval_repeats < 1:
        parser.error("--eval-repeats must be at least 1")
    if args.entropy_coef and args.algo not in ("mappo", "ippo"):
        parser.error("--entropy-coef only applies to --algo mappo or ippo")
    if args.early_stop_window_length < 1:
        parser.error("--early-stop-window-length must be at least 1")
    for name in ("eval_interval", "checkpoint_interval"):
        if getattr(args, name) % args.frames_per_batch:
            parser.error(
                f"--{name.replace('_', '-')} ({getattr(args, name)}) must be a "
                f"multiple of --frames-per-batch ({args.frames_per_batch})"
            )
    return args


def build_experiment(args: argparse.Namespace, seed: int) -> TunnelExperiment:
    eval_maps = resolve_maps(args.eval_maps)
    task = TunnelTask.TUNNEL.get_task(
        config={
            "maps": resolve_maps(args.maps),
            "eval_maps": eval_maps,
            "n_agents": args.n_agents,
            "view_range": args.view_range,
            "max_steps": args.max_steps,
            "step_penalty": args.step_penalty,
            "reward_mode": args.reward_mode,
            "reward_alpha": args.reward_alpha,
            "hot_vector": args.hot_vector,
            "global_state": args.algo == "mappo",
            "diagonal_view": args.diagonal_view,
            "communication": args.communication,
            "communication_range": args.communication_range,
            "message_noise": args.message_noise,
        }
    )

    config = ExperimentConfig.get_from_yaml()
    config.train_device = args.device
    config.sampling_device = args.sampling_device
    config.buffer_device = args.sampling_device
    print(args.device)
    config.max_n_frames = args.frames
    config.on_policy_collected_frames_per_batch = args.frames_per_batch
    config.off_policy_collected_frames_per_batch = args.frames_per_batch
    config.on_policy_n_envs_per_worker = args.n_envs
    config.off_policy_n_envs_per_worker = args.n_envs
    config.on_policy_minibatch_size = min(args.minibatch_size, args.frames_per_batch)
    config.on_policy_n_minibatch_iters = args.epochs
    config.evaluation_interval = args.eval_interval
    if eval_maps:
        config.evaluation_episodes = len(eval_maps) * args.eval_repeats
    config.evaluation_deterministic_actions = args.eval_mode == "greedy"
    config.render = False
    config.loggers = args.loggers
    config.checkpoint_interval = args.checkpoint_interval
    config.checkpoint_at_end = True
    config.checkpoint_method = args.checkpoint_method
    config.early_stop_window_length = args.early_stop_window_length
    config.early_stop_in_number_of_validation = args.early_stop_in_number_of_validation
    config.keep_checkpoints_num = None
    config.exclude_buffer_from_checkpoint = True
    save_folder = RUNS_DIR / args.experiment
    save_folder.mkdir(parents=True, exist_ok=True)
    config.save_folder = str(save_folder)

    algorithm_config = ALGORITHMS[args.algo].get_from_yaml()
    if hasattr(algorithm_config, "minibatch_advantage"):
        algorithm_config.minibatch_advantage = True
    if hasattr(algorithm_config, "entropy_coef"):
        algorithm_config.entropy_coef = args.entropy_coef

    critic_model_config = MlpConfig.get_from_yaml()
    if args.algo == "mappo":
        critic_model_config = CnnConfig.get_from_yaml()
        critic_model_config.cnn_strides = 2
        critic_model_config.mlp_num_cells = [256]

    return TunnelExperiment(
        task=task,
        algorithm_config=algorithm_config,
        model_config=MODELS[args.model].get_from_yaml(),
        critic_model_config=critic_model_config,
        seed=seed,
        config=config,
        callbacks=[SpeakerTrainer(args.speaker_lr)] if args.communication else None,
    )


def main() -> None:
    args = parse_args()
    for seed in args.seed:
        print(f"=== seed {seed} ===")
        benchmarl_experiment.generate_exp_name = (
            lambda prefix, tag, seed=seed: run_name(f"{prefix}_seed{seed}", tag)
        )
        build_experiment(args, seed).run()


if __name__ == "__main__":
    main()
