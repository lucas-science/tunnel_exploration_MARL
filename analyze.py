from __future__ import annotations

import argparse
from dataclasses import replace

from tqdm import tqdm

from src.analyses import ANALYSES
from src.analyses.base import BASE_PASS
from src.evaluation.cli import add_episode_args, add_parallel_args, default_workers, resolve_target
from src.evaluation.jobs import Settings, evaluate_runs, make_evaluator, run_label


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("analyses", nargs="+", choices=ANALYSES, metavar="analysis",
                        help=f"analyses à lancer : {', '.join(ANALYSES)}")
    add_episode_args(parser)
    add_parallel_args(parser)
    for analysis in ANALYSES.values():
        analysis.add_args(parser)
    args = parser.parse_args()
    args.workers = args.workers or default_workers(args.device)
    resolve_target(parser, args)
    return args


def play(analyses: list, outputs: dict, args: argparse.Namespace) -> None:
    observing = [(analysis, analysis.observer()) for analysis in analyses]
    observing = [(analysis, factory) for analysis, factory in observing if factory is not None]
    base = Settings(args.maps, args.episodes, args.max_steps, args.patience, args.seed, 0, args.n_agents,
                    args.view_range, args.folder, False, 0, args.device,
                    observers=tuple(factory for _, factory in observing))
    coverage_over_time, episode_lengths, observations = evaluate_runs(base, args.runs, args.workers, args.memory_fraction)
    position = {analysis.name: i for i, (analysis, _) in enumerate(observing)}
    for analysis in analyses:
        i = position.get(analysis.name)
        own = {key: observed[i] for key, observed in observations.items()} if i is not None else {}
        analysis.receive(BASE_PASS, coverage_over_time, episode_lengths, own, outputs[analysis.name])
    for analysis in analyses:
        for pass_name, prepare_env in analysis.passes().items():
            settings = replace(base, prepare_env=prepare_env, observers=())
            coverage_over_time, episode_lengths, _ = evaluate_runs(settings, args.runs, args.workers, args.memory_fraction)
            analysis.receive(pass_name, coverage_over_time, episode_lengths, {}, outputs[analysis.name])


def main() -> None:
    args = parse_args()
    analyses = [ANALYSES[name](args) for name in dict.fromkeys(args.analyses)]
    outputs = {analysis.name: args.folder / "analyses" / analysis.name for analysis in analyses}
    for out in outputs.values():
        out.mkdir(parents=True, exist_ok=True)

    playing = [analysis for analysis in analyses if analysis.needs_episodes]
    if playing:
        play(playing, outputs, args)

    probes = [analysis for analysis in analyses if not analysis.needs_episodes]
    if probes:
        for run in tqdm(args.runs, unit="run"):
            with make_evaluator(run, args.n_agents, args.view_range, args.device) as evaluator:
                for analysis in probes:
                    analysis.collect(run_label(run), evaluator)

    for analysis in analyses:
        analysis.write(outputs[analysis.name])
        print(f"{analysis.name} : {outputs[analysis.name]}")


if __name__ == "__main__":
    main()
