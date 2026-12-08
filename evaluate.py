from __future__ import annotations

import argparse
import os

from src.evaluation.cli import add_episode_args, resolve_target
from src.evaluation.jobs import Settings, animated_maps, merge_chunks, plan_jobs, run_jobs, run_label
from src.evaluation.results import write_results
from src.evaluation.selection import select_checkpoints


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    add_episode_args(parser)
    parser.add_argument("--fps", type=int, default=5)
    parser.add_argument("--skip-video-gen", action="store_true")
    parser.add_argument("--no-signal", action="store_true", help="ne pas dessiner le signal dans les vidéos")
    parser.add_argument("--video-maps", nargs="+", default=["small_maps"], help="jeux de cartes filmés")
    parser.add_argument("--video-max-frames", type=int, default=500,
                        help="images par vidéo au plus, les épisodes plus longs sont sous-échantillonnés")
    parser.add_argument("--workers", type=int,
                        help="plafond, réduit selon la mémoire disponible (défaut 8 sur cpu, 3 sur cuda)")
    parser.add_argument("--memory-fraction", type=float, default=0.7,
                        help="part de la mémoire disponible au lancement que l'évaluation peut utiliser")
    parser.add_argument("--select-checkpoint", action="store_true",
                        help="évalue tous les checkpoints de chaque run et écrit le meilleur dans checkpoints/best.txt")
    parser.add_argument("--output", default="evaluation", help="sous-dossier des résultats")
    args = parser.parse_args()
    if args.workers is None:
        args.workers = 3 if args.device.startswith("cuda") else min(8, os.cpu_count() or 1)
    resolve_target(parser, args)
    if args.select_checkpoint and any(run_label(run) == run for run in args.runs):
        parser.error("--select-checkpoint ne s'applique qu'aux runs entraînés")
    if args.select_checkpoint and any("/test/" in name for name in args.maps):
        parser.error("--select-checkpoint ne doit jamais utiliser les cartes de test")
    return args


def main() -> None:
    args = parse_args()
    out = args.folder / args.output
    settings = Settings(args.maps, args.episodes, args.max_steps, args.patience, args.seed, args.fps,
                        args.n_agents, args.view_range, out, not args.no_signal,
                        args.video_max_frames, args.device)
    split = not args.device.startswith("cuda")
    if args.select_checkpoint:
        select_checkpoints(settings, args.runs, args.workers, args.memory_fraction, split)
        return
    out.mkdir(parents=True, exist_ok=True)
    animated = [] if args.skip_video_gen else animated_maps(args.maps, args.video_maps)
    jobs = plan_jobs(args.runs, args.maps, animated, args.workers, split=split)
    workers = max(1, min(args.workers, len(jobs)))

    parts, episode_lengths = run_jobs(settings, jobs, workers, args.memory_fraction)
    coverage_over_time = merge_chunks(parts, len(args.maps), args.episodes)
    write_results(out, coverage_over_time, episode_lengths, [run_label(run) for run in args.runs], args.maps)

    print((out / "summary.md").read_text())
    print(f"Résultats : {out}")


if __name__ == "__main__":
    main()
