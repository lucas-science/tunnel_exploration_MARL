from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from src.algo import ALGORITHMS
from src.evaluation.visual.animation import Clip, animate, render_video
from src.evaluation.evaluators import AlgorithmEvaluator, PolicyEvaluator
from src.evaluation.observers import Recorder


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("target", help=f"dossier d'un run ou algorithme : {', '.join(ALGORITHMS)}")
    parser.add_argument("--map", default="small_maps/val/val_001_grid_city.csv")
    parser.add_argument("--mode", help="greedy ou stochastic pour une politique")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-agents", type=int, default=4)
    parser.add_argument("--view-range", type=int, default=3)
    parser.add_argument("--save", type=Path, help="écrit un .mp4 au lieu d'ouvrir une fenêtre")
    args = parser.parse_args()

    if args.target in ALGORITHMS:
        evaluator = AlgorithmEvaluator(args.target, args.n_agents, args.view_range)
    else:
        evaluator = PolicyEvaluator(Path(args.target))
    mode = args.mode or next(iter(evaluator.modes))

    recorder = Recorder([0])
    with evaluator:
        coverage, lengths = evaluator.run_episodes([args.map], 1, mode, 10000, 2.0, args.seed, [recorder])
    clip = Clip.cut(recorder.frames(lengths)[0], coverage[0, 0], max_frames=10**6)
    title = f"{args.target} — {args.map} ({mode})"

    if args.save:
        render_video(clip, title, args.save, fps=5)
        return
    plt.switch_backend("TkAgg")
    animation = animate(clip, title)
    plt.show()


if __name__ == "__main__":
    main()