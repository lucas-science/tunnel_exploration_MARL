from __future__ import annotations

from pathlib import Path

from src.evaluation.table.rows import (CoverageOverTime, EpisodeLengths, coverage_over_time_rows, episode_rows,
                                       per_map_rows, split_by_set, write_csv)
from src.evaluation.table.summary import write_summary
from src.evaluation.visual.plots import write_plots


def write_results(
    out: Path, coverage_over_time: CoverageOverTime, episode_lengths: EpisodeLengths, runs: list[str], maps: list[str]
) -> None:
    episodes, per_map, curves = [], [], []
    for s, (set_coverage, set_lengths, set_maps) in split_by_set(coverage_over_time, episode_lengths, maps).items():
        episodes += [{"maps": s, **r} for r in episode_rows(set_coverage, set_lengths, set_maps)]
        per_map += [{"maps": s, **r} for r in per_map_rows(set_coverage, set_maps)]
        curves += [{"maps": s, **r} for r in coverage_over_time_rows(set_coverage, runs, set_maps)]
    write_csv(out / "episodes.csv", episodes)
    write_csv(out / "coverage_per_map.csv", per_map)
    write_csv(out / "coverage_over_time.csv", curves)
    write_summary(out, episodes)
    write_plots(out, episodes, per_map)
