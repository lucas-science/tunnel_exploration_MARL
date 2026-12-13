from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterator

import numpy as np

from src.evaluation.table.stats import map_groups, mean_ci, unique
from src.tunnel_map import map_family, map_set

CoverageOverTime = dict[tuple[str, str], np.ndarray]
EpisodeLengths = dict[tuple[str, str], np.ndarray]


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def of_set(rows: list[dict], map_set_name: str) -> list[dict]:
    return [r for r in rows if r["maps"] == map_set_name]


def map_sets(episodes: list[dict]) -> Iterator[tuple[str, list[dict], list[str], list[str], list[str]]]:
    for s in unique(r["maps"] for r in episodes):
        set_episodes = of_set(episodes, s)
        yield (s, set_episodes, *(unique(r[k] for r in set_episodes) for k in ("run", "map", "mode")))


def index_rows(rows: list[dict], column: str) -> dict[tuple[str, str, str], list[float]]:
    index: dict[tuple[str, str, str], list[float]] = {}
    for r in rows:
        index.setdefault((r["mode"], r["run"], r["map"]), []).append(float(r[column]))
    return index


def split_by_set(
    coverage_over_time: CoverageOverTime, episode_lengths: EpisodeLengths, maps: list[str]
) -> dict[str, tuple[CoverageOverTime, EpisodeLengths, list[str]]]:
    by_set = {}
    for s in unique(map_set(m) for m in maps):
        idx = [i for i, m in enumerate(maps) if map_set(m) == s]
        n_steps = max(int(lengths[idx].max()) for lengths in episode_lengths.values()) + 1
        by_set[s] = ({key: coverage[idx, :, :n_steps] for key, coverage in coverage_over_time.items()},
                     {key: lengths[idx] for key, lengths in episode_lengths.items()},
                     [maps[i] for i in idx])
    return by_set


def episode_rows(coverage_over_time: CoverageOverTime, episode_lengths: EpisodeLengths, maps: list[str]) -> list[dict]:
    rows = []
    for (run, mode), run_coverage in coverage_over_time.items():
        for m, name in enumerate(maps):
            for e, episode in enumerate(run_coverage[m]):
                full = np.flatnonzero(episode >= 1)
                rows.append({
                    "run": run, "mode": mode, "map": name, "family": map_family(name),
                    "episode": e, "length": episode_lengths[run, mode][m, e], "final_coverage": episode[-1],
                    "solved": int(len(full) > 0),
                    "steps_to_full": full[0] if len(full) else "",
                })
    return rows


def per_map_rows(coverage_over_time: CoverageOverTime, maps: list[str]) -> list[dict]:
    return [
        {"run": run, "mode": mode, "map": name, "family": map_family(name), "step": step, "coverage": value}
        for (run, mode), run_coverage in coverage_over_time.items()
        for m, name in enumerate(maps)
        for step, value in enumerate(run_coverage[m].mean(0))
    ]


def coverage_over_time_rows(coverage_over_time: CoverageOverTime, runs: list[str], maps: list[str]) -> list[dict]:
    rows = []
    for mode in unique(mode for _, mode in coverage_over_time):
        if len(runs) == 1:
            per_map = coverage_over_time[runs[0], mode].transpose(1, 0, 2)
        else:
            per_map = np.stack([coverage_over_time[run, mode] for run in runs]).mean(2)
        for group, idx in map_groups(maps).items():
            for step, (mean, _, low, high) in enumerate(zip(*mean_ci(per_map[:, idx].mean(1)))):
                rows.append({"mode": mode, "group": group, "step": step, "mean": mean, "ci_low": low, "ci_high": high})
    return rows
