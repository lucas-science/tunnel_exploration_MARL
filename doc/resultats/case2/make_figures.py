from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from src.report import ERROR_KW, MODE_COLORS, MODE_LABELS, STYLE, save

RUNS = ROOT / "runs"
OUT = Path(__file__).resolve().parent / "figures"
RL = {
    "ExperienceBasicCommunication": "Comm",
    "ExperienceCommunicationDiagonal": "Comm + diag",
    "ExperienceMLPHotVectorMixte": "Best Q1",
}
BASELINES = {
    "Baseline_frontier": "Frontier",
    "Baseline_frontier_shared": "Frontier, shared",
}
MAP_SETS = {"small_maps": "Small maps", "big_maps": "Big maps"}
METRICS = {"coverage": ("Final coverage (%)", 100), "steps_to_90": ("Steps to 90 %", 1)}
RL_MODES = ["stochastic"]


def value(row: dict, key: str) -> float:
    return float(row[key]) if row[key] not in ("", "nan") else np.nan


def load() -> dict[tuple[str, str, str, str], tuple[float, float]]:
    scores = {}
    for exp in [*RL, *BASELINES]:
        path = RUNS / exp / "evaluation" / "summary.csv"
        if not path.exists():
            continue
        with open(path) as f:
            for r in csv.DictReader(f):
                if r["group"] == "all":
                    for metric, (_, scale) in METRICS.items():
                        scores[exp, metric, r["maps"], r["mode"]] = (
                            scale * value(r, f"{metric}_mean"), scale * value(r, f"{metric}_std"))
    return scores


def bar(ax: plt.Axes, x: float, score: tuple[float, float] | None, width: float, **kw) -> None:
    if score is None or np.isnan(score[0]):
        return
    mean, std = score
    ax.bar(x, mean, width, yerr=None if np.isnan(std) else std, error_kw=ERROR_KW, **kw)


def plot(scores: dict) -> None:
    width = 0.38
    labels = [*RL.values(), *BASELINES.values()]
    with plt.rc_context(STYLE):
        panels = [(metric, "big_maps") for metric in METRICS]
        fig, axes = plt.subplots(1, len(panels), figsize=(1.75 * len(panels), 2.5))
        for letter, ax, (metric, maps) in zip("abcd", axes, panels):
            mode_width = 2 * width / len(RL_MODES)
            for i, exp in enumerate(RL):
                for k, mode in enumerate(RL_MODES):
                    pos = i + (k - (len(RL_MODES) - 1) / 2) * mode_width
                    bar(ax, pos, scores.get((exp, metric, maps, mode)), mode_width, color=MODE_COLORS[mode])
            for i, exp in enumerate(BASELINES, start=len(RL)):
                bar(ax, i, scores.get((exp, metric, maps, "baseline")), 2 * width,
                    color=MODE_COLORS["baseline"])
            ax.axvline(len(RL) - 0.5, color="0.6", lw=0.8, ls=":")
            ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
            ax.set_xlim(-0.6, len(labels) - 0.4)
            if metric == "coverage":
                ax.set_ylim(0, 105)
            ax.grid(axis="x", visible=False)
            ax.set_title(MAP_SETS[maps])
            ax.set_ylabel(METRICS[metric][0])
            ax.text(-0.3, 1.04, letter, transform=ax.transAxes, fontsize=11, fontweight="bold")
        handles = [Patch(color=MODE_COLORS[m], label=MODE_LABELS[m]) for m in [*RL_MODES, "baseline"]]
        fig.legend(handles=handles, loc="upper center", ncol=len(handles), bbox_to_anchor=(0.5, 1.0),
                   handlelength=1.2)
        fig.tight_layout(rect=(0, 0, 1, 0.9))
        save(fig, OUT / "communication_comparison")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    plot(load())
