from __future__ import annotations

import csv
from collections import defaultdict
from functools import cache
from pathlib import Path

import numpy as np

from src.synthesis.catalog import RUNS_DIR

READ: dict[Path, float] = {}


class DataError(Exception):
    pass


def evaluation_file(experiment: str, name: str) -> Path:
    path = RUNS_DIR / experiment / "evaluation" / name
    if not path.exists():
        raise DataError(f"{path.relative_to(RUNS_DIR.parent)} manque : lance python -m evaluate runs/{experiment}")
    READ[path] = path.stat().st_mtime
    return path


@cache
def summary(experiment: str) -> dict[tuple[str, str, str], dict]:
    with open(evaluation_file(experiment, "summary.csv")) as f:
        return {(row["maps"], row["mode"], row["group"]): row for row in csv.DictReader(f)}


@cache
def coverage_per_map(experiment: str) -> dict[tuple[str, str, str, str], tuple[np.ndarray, np.ndarray]]:
    """(maps, mode, run, map) -> (pas, couverture moyenne sur les épisodes)."""
    curves = defaultdict(dict)
    with open(evaluation_file(experiment, "coverage_per_map.csv")) as f:
        reader = csv.reader(f)
        header = next(reader)
        maps, run, mode, name, step, coverage = (header.index(k) for k in ("maps", "run", "mode", "map", "step", "coverage"))
        for row in reader:
            curves[row[maps], row[mode], row[run], row[name]][int(row[step])] = float(row[coverage])
    out = {}
    for key, points in curves.items():
        steps = np.array(sorted(points))
        out[key] = steps, np.array([points[s] for s in steps])
    return out


def modes(experiment: str) -> list[str]:
    return sorted({mode for _, mode, _ in summary(experiment)})


def map_sets(experiment: str) -> list[str]:
    return sorted({maps for maps, _, _ in summary(experiment)})


def families(experiment: str, maps: str) -> list[str]:
    return sorted({group for m, _, group in summary(experiment) if m == maps and group != "all"})
