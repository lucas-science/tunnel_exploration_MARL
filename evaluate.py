from __future__ import annotations

import argparse

from src.evaluation.cli import add_episode_args, add_parallel_args, default_workers, resolve_target
from src.evaluation.jobs import Settings, animated_maps, evaluate_runs, run_label
from src.evaluation.results import write_results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    add_episode_args(parser)
    add_parallel_args(parser)
    parser.add_argument("--fps", type=int, default=5)
    parser.add_argument("--video", action="store_true", help="génère les vidéos (premier run seulement)")
    parser.add_argument("--no-signal", action="store_true", help="ne pas dessiner le signal dans les vidéos")
    parser.add_argument("--video-maps", nargs="+", default=["big_maps"], help="jeux de cartes filmés")
    parser.add_argument("--video-max-frames", type=int, default=500,
                        help="images par vidéo au plus, les épisodes plus longs sont sous-échantillonnés")
    parser.add_argument("--output", default="evaluation", help="sous-dossier des résultats")
    args = parser.parse_args()
    args.workers = args.workers or default_workers(args.device)
    resolve_target(parser, args)
    return args


def main() -> None:
    args = parse_args()
    out = args.folder / args.output
    out.mkdir(parents=True, exist_ok=True)
    settings = Settings(args.maps, args.episodes, args.max_steps, args.patience, args.seed, args.fps,
                        args.n_agents, args.view_range, out, not args.no_signal,
                        args.video_max_frames, args.device)
    animated = animated_maps(args.maps, args.video_maps) if args.video else []
    coverage_over_time, episode_lengths, _ = evaluate_runs(settings, args.runs, args.workers, args.memory_fraction, animated)
    write_results(out, coverage_over_time, episode_lengths, [run_label(run) for run in args.runs], args.maps)
    print((out / "summary.md").read_text())
    print(f"Résultats : {out}")


if __name__ == "__main__":
    main()
