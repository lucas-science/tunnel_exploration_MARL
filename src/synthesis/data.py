from __future__ import annotations

import csv
from collections import defaultdict
from functools import cache
from pathlib import Path

import numpy as np

from src.synthesis.catalog import ABLATION_SEPARATOR, RUNS_DIR, evaluation_folder, experiment_folder, runs_path

READ: dict[Path, float] = {}


class DataError(Exception):
    pass


def evaluation_file(experiment: str, name: str) -> Path:
    path = evaluation_folder(experiment) / name
    if not path.exists():
        ablation = experiment.partition(ABLATION_SEPARATOR)[2]
        target = runs_path(experiment_folder(experiment))
        command = f"analyze ablation {target}" if ablation else f"evaluate {target}"
        raise DataError(f"{path.relative_to(RUNS_DIR.parent)} manque : lance python -m {command}")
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


def analysis_file(experiment: str, analysis: str, name: str) -> Path:
    folder = experiment_folder(experiment)
    path = folder / "analyses" / analysis / name
    if not path.exists():
        raise DataError(f"{path.relative_to(RUNS_DIR.parent)} manque : lance python -m analyze {analysis} {runs_path(folder)}")
    READ[path] = path.stat().st_mtime
    return path


def numbers(row: dict) -> dict:
    out = {}
    for k, v in row.items():
        try:
            out[k] = float(v) if v not in ("", "nan") else np.nan
        except ValueError:
            out[k] = v
    return out


@cache
def specialization(experiment: str) -> dict[str, dict]:
    """scène -> between_drones, between_drones_std, between_seeds, family (policy_probe)."""
    with open(analysis_file(experiment, "policy_probe", "specialization.csv")) as f:
        return {row.pop("scene"): numbers(row) for row in csv.DictReader(f)}


@cache
def specialization_families(experiment: str) -> dict[str, dict]:
    """famille -> n_scenes, between_drones, between_drones_std (moyenne sur les scènes par run, puis sur les runs)."""
    with open(analysis_file(experiment, "policy_probe", "specialization_by_family.csv")) as f:
        return {row.pop("family"): numbers(row) for row in csv.DictReader(f)}
