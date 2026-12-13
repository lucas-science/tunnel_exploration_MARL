from __future__ import annotations

from pathlib import Path

import numpy as np

from src.evaluation.table.rows import index_rows, map_sets, of_set, write_csv
from src.evaluation.table.stats import map_groups, mean_ci, unique

METRICS = {"coverage": ("final_coverage", "Couverture finale"), "solved_rate": ("solved", "Épisodes à 100 %")}
NOTES = [
    "Valeurs : moyenne ± écart-type entre runs (un score par run : moyenne par carte, puis sur les cartes du groupe). "
    "Avec un seul run (baseline), moyenne [IC 95 % sur les épisodes] : un score par épisode, moyenne sur les cartes.",
    "Un épisode s'arrête quand toutes les cases atteignables sont explorées, ou quand plus aucune case "
    "n'est découverte pendant patience × diamètre de la carte pas.",
]


def map_scores(episodes: list[dict], runs: list[str], maps: list[str], mode: str) -> dict[str, np.ndarray]:
    """(répliques, cartes) : les runs, ou les épisodes d'un run unique."""
    scores = {}
    for key, (column, _) in METRICS.items():
        index = index_rows(episodes, column)
        if len(runs) == 1:
            scores[key] = np.array([index[mode, runs[0], name] for name in maps]).T
        else:
            scores[key] = np.array([[np.mean(index[mode, run, name]) for name in maps] for run in runs])
    return scores


def summary_rows(episodes: list[dict]) -> list[dict]:
    rows = []
    for s, set_episodes, runs, maps, modes in map_sets(episodes):
        for mode in modes:
            scores = map_scores(set_episodes, runs, maps, mode)
            for group, idx in map_groups(maps).items():
                row = {"maps": s, "mode": mode, "group": group, "n_runs": len(runs), "n_maps": len(idx),
                       "ci_over": "episodes" if len(runs) == 1 else "runs"}
                for key, per_map in scores.items():
                    mean, std, low, high = mean_ci(per_map[:, idx].mean(1))
                    if len(runs) == 1:
                        std = np.nan
                    row |= {f"{key}_mean": mean, f"{key}_std": std, f"{key}_ci_low": low, f"{key}_ci_high": high}
                rows.append(row)
    return rows


def metric_cells(row: dict) -> list[str]:
    cells = []
    for key in METRICS:
        mean, std = float(row[f"{key}_mean"]), float(row[f"{key}_std"])
        low, high = float(row[f"{key}_ci_low"]), float(row[f"{key}_ci_high"])
        if not np.isnan(std):
            cells.append(f"{mean:.1%} ± {std:.1%}")
        elif not np.isnan(low):
            cells.append(f"{mean:.1%} [{low:.1%}, {high:.1%}]")
        else:
            cells.append(f"{mean:.1%}")
    return cells


def table_lines(columns: list[str], rows: list[list]) -> list[str]:
    return ["| " + " | ".join(columns) + " |", "| --- |" + " --- |" * (len(columns) - 1),
            *("| " + " | ".join(map(str, cells)) + " |" for cells in rows)]


def overview_lines(rows: list[dict], sets: list[str]) -> list[str]:
    columns = ["Mode", *(f"{name} {s}" for s in sets for _, name in METRICS.values())]
    return table_lines(columns, [
        [mode, *(cell for s in sets for r in of_set(rows, s)
                 if r["mode"] == mode and r["group"] == "all" for cell in metric_cells(r))]
        for mode in unique(r["mode"] for r in rows)
    ])


def detail_lines(rows: list[dict]) -> list[str]:
    return table_lines(["Mode", "Groupe", "Runs", "Cartes", *(name for _, name in METRICS.values())],
                       [[r["mode"], r["group"], r["n_runs"], r["n_maps"], *metric_cells(r)] for r in rows])


def write_markdown(path: Path, rows: list[dict]) -> None:
    sets = unique(r["maps"] for r in rows)
    lines = ["## Vue d'ensemble", "", *overview_lines(rows, sets), ""] if len(sets) > 1 else []
    for s in sets:
        lines += [f"## {s}", "", *detail_lines(of_set(rows, s)), ""]
    for note in NOTES:
        lines += [note, ""]
    path.write_text("\n".join(lines))


def write_summary(out: Path, episodes: list[dict]) -> None:
    summary = summary_rows(episodes)
    write_csv(out / "summary.csv", summary)
    write_markdown(out / "summary.md", summary)
