from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from functools import cache

import numpy as np

from src.synthesis import data
from src.tunnel_map import TunnelMap

N_AGENTS = 4
TAU_STEP = 0.05
SUMMARY_METRICS = {
    "final_coverage": ("coverage", "Final coverage (%)", 100),
    "solved_rate": ("solved_rate", "Episodes at 100 % (%)", 100),
    "reached_90_rate": ("reached_90_rate", "Episodes at 90 % (%)", 100),
    "steps_to_90": ("steps_to_90", "Steps to 90 %", 1),
}
CURVE_METRICS = {
    "coverage_at": "Coverage at {k} T* (%)",
    "coverage_auc": "Mean coverage over [0, {k} T*] (%)",
}
METRICS = [*SUMMARY_METRICS, *CURVE_METRICS]


class MetricError(Exception):
    pass


@dataclass(frozen=True)
class Score:
    mean: float
    std: float
    n_runs: int
    ci_low: float = np.nan
    ci_high: float = np.nan


def parse_metric(entry: str | dict) -> tuple[str, float | None]:
    """'final_coverage' ou {coverage_at: 2}."""
    if isinstance(entry, dict):
        if len(entry) != 1:
            raise MetricError(f"métrique mal écrite : {entry}")
        (name, k), = entry.items()
    else:
        name, k = entry, None
    if name not in METRICS:
        raise MetricError(f"métrique inconnue {name!r}, possibles : {', '.join(METRICS)}")
    if (name in CURVE_METRICS) != (k is not None):
        raise MetricError(f"{name} : paramètre k {'requis' if name in CURVE_METRICS else 'inutile'}")
    return name, k


def metric_label(name: str, k: float | None = None) -> str:
    if name in SUMMARY_METRICS:
        return SUMMARY_METRICS[name][1]
    return CURVE_METRICS[name].format(k=f"{k:g}")


def metric_key(name: str, k: float | None = None) -> str:
    return name if k is None else f"{name}_{k:g}"


def number(row: dict, key: str) -> float:
    return float(row[key]) if row.get(key, "") not in ("", "nan") else np.nan


def score(experiment: str, maps: str, mode: str, name: str, k: float | None = None, group: str = "all") -> Score:
    if name in SUMMARY_METRICS:
        column, _, scale = SUMMARY_METRICS[name]
        row = data.summary(experiment).get((maps, mode, group))
        if row is None:
            raise data.DataError(f"{experiment} : pas de résultat {maps} / {mode} / {group} dans summary.csv")
        ci = [np.nan, np.nan]
        if row.get("ci_over") == "episodes":
            ci = [scale * number(row, f"{column}_ci_{side}") for side in ("low", "high")]
        return Score(scale * number(row, f"{column}_mean"), scale * number(row, f"{column}_std"), int(row["n_runs"]), *ci)
    if group != "all":
        raise MetricError(f"{name} : pas de valeur par famille")
    tau = tau_grid(k)
    curves = normalised_curves(experiment, k)[maps, mode]
    values = curves[:, -1] if name == "coverage_at" else np.trapezoid(curves, tau, axis=1) / k
    return Score(values.mean(), values.std(ddof=1) if len(values) > 1 else np.nan, len(values))


def ideal_time(tunnel_map: TunnelMap, n_agents: int = N_AGENTS) -> float:
    """T* = max(N / n_agents, D) : N cases atteignables, D distance du départ à la plus éloignée."""
    free = tunnel_map.walls == 0
    dist = {tunnel_map.start: 0}
    queue = deque([tunnel_map.start])
    while queue:
        r, c = queue.popleft()
        for cell in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            inside = 0 <= cell[0] < free.shape[0] and 0 <= cell[1] < free.shape[1]
            if inside and free[cell] and cell not in dist:
                dist[cell] = dist[r, c] + 1
                queue.append(cell)
    return max(len(dist) / n_agents, max(dist.values()))


@cache
def map_ideal_time(name: str) -> float:
    return ideal_time(TunnelMap.from_name(name))


def tau_grid(tau_max: float) -> np.ndarray:
    return np.linspace(0, tau_max, int(round(tau_max / TAU_STEP)) + 1)


@cache
def normalised_curves(experiment: str, tau_max: float) -> dict[tuple[str, str], np.ndarray]:
    """(maps, mode) -> couverture (%) en fonction de pas / T*, une ligne par run (moyenne sur les cartes).
    Après la fin d'un épisode, la couverture reste à sa dernière valeur."""
    tau = tau_grid(tau_max)
    per_run = defaultdict(lambda: defaultdict(list))
    for (maps, mode, run, name), (steps, coverage) in data.coverage_per_map(experiment).items():
        t_star = map_ideal_time(name)
        per_run[maps, mode][run].append(np.interp(tau * t_star, steps, coverage, right=coverage[-1]))
    return {key: 100 * np.array([np.mean(c, 0) for c in runs.values()]) for key, runs in per_run.items()}
