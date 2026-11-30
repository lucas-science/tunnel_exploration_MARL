from __future__ import annotations

import argparse
from pathlib import Path

import torch

from src.algo import ALGORITHMS
from src.tunnel_map import resolve_maps

RUNS_DIR = Path(__file__).parents[2] / "runs"


def add_episode_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("target", help=f"dossier d'expérience ou d'un run, ou algorithme : {', '.join(ALGORITHMS)}")
    parser.add_argument("--maps", nargs="+", default=["small_maps/val", "big_maps/val"])
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--max-steps", type=int, default=10000, help="plafond de sécurité")
    parser.add_argument("--patience", type=float, default=2.0,
                        help="fin d'épisode après patience × diamètre de la carte pas sans découverte")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--n-agents", type=int, default=4, help="algorithme uniquement")
    parser.add_argument("--view-range", type=int, default=3, help="algorithme uniquement")
    parser.add_argument("--experiment", help="algorithme uniquement : sous-dossier de runs/ (défaut Baseline_<algo>)")


def find_runs(folder: Path) -> list[Path]:
    if (folder / "checkpoints").is_dir():
        return [folder]
    return sorted(p for p in folder.iterdir() if (p / "checkpoints").is_dir())


def resolve_target(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    try:
        args.maps = resolve_maps([name.lstrip("/") for name in args.maps])
    except FileNotFoundError as error:
        parser.error(str(error))
    if args.target in ALGORITHMS:
        args.folder = RUNS_DIR / (args.experiment or f"Baseline_{args.target}")
        args.runs = [args.target]
        return
    args.folder = Path(args.target)
    if not args.folder.is_dir():
        parser.error(f"{args.target} n'est ni un dossier ni un algorithme ({', '.join(ALGORITHMS)})")
    args.runs = find_runs(args.folder)
    if not args.runs:
        parser.error(f"aucun run avec checkpoints/ dans {args.folder}")
