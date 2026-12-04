from __future__ import annotations

import argparse

from tqdm import tqdm

from src.analyses import ANALYSES
from src.evaluation.cli import add_episode_args, resolve_target
from src.evaluation.jobs import make_evaluator, run_label
from src.tunnel_map import map_set


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("analyses", nargs="+", choices=ANALYSES, metavar="analysis",
                        help=f"analyses à lancer : {', '.join(ANALYSES)}")
    add_episode_args(parser)
    for analysis in ANALYSES.values():
        analysis.add_args(parser)
    args = parser.parse_args()
    resolve_target(parser, args)
    return args


def play_episodes(evaluator, run: str, analyses: list, map_sets: dict[str, list[str]], args) -> None:
    for mode in evaluator.modes:
        for maps in map_sets.values():
            observers = [analysis.observer(run, mode, maps) for analysis in analyses]
            evaluator.run_episodes(maps, args.episodes, mode, args.max_steps, args.patience, args.seed, observers)


def main() -> None:
    args = parse_args()
    analyses = [ANALYSES[name](args) for name in dict.fromkeys(args.analyses)]
    probes = [analysis for analysis in analyses if not analysis.needs_episodes]
    observed = [analysis for analysis in analyses if analysis.needs_episodes]
    map_sets: dict[str, list[str]] = {}
    for name in args.maps:
        map_sets.setdefault(map_set(name), []).append(name)

    with tqdm(total=len(args.runs), unit="run") as progress:
        for run in args.runs:
            with make_evaluator(run, args.n_agents, args.view_range, args.device) as evaluator:
                for analysis in probes:
                    analysis.collect(run_label(run), evaluator)
                if observed:
                    play_episodes(evaluator, run_label(run), observed, map_sets, args)
            progress.update()

    for analysis in analyses:
        out = args.folder / "analyses" / analysis.name
        out.mkdir(parents=True, exist_ok=True)
        analysis.write(out)
        print(f"{analysis.name} : {out}")


if __name__ == "__main__":
    main()
