from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from src.evaluation.visual import ERROR_KW, MODE_COLORS, MODE_LABELS, STYLE, save
from src.tunnel_map import TunnelMap

RUNS = ROOT / "runs"
OUT = Path(__file__).resolve().parent / "figures"
RL = {
    "ExperienceClassiqueMLP": "MLP",
    "ExperienceMLPHotVector": "MLP + ID",
    "ExperienceClassiqueMLPMixte": "MLP, mixed",
    "ExperienceMLPHotVectorMixte": "MLP + ID, mixed",
}
BASELINES = {
    "Baseline_random": "Random",
    "Baseline_random_forward": "Random forward",
    "Baseline_left_hand": "Left wall",
}
MAP_SETS = {"small_maps": "small", "big_maps": "big"}
RL_MODES = ["greedy", "stochastic"]
N_AGENTS = 4
TAU = np.linspace(0, 8, 161)
CURVES = {
    ("ExperienceMLPHotVectorMixte", "stochastic"): ("MLP + ID, mixed (stoch.)", "#DD8452", "-"),
    ("ExperienceMLPHotVectorMixte", "greedy"): ("MLP + ID, mixed (greedy)", "#4C72B0", "-"),
    ("Baseline_random_forward", "baseline"): ("Random forward", "#55A868", "-"),
    ("Baseline_left_hand", "baseline"): ("Left wall", "#C44E52", "--"),
    ("Baseline_random", "baseline"): ("Random", "#8172B3", ":"),
}


def value(row: dict, key: str) -> float:
    return float(row[key]) if row[key] not in ("", "nan") else np.nan


def load() -> dict[tuple[str, str, str], tuple[float, float]]:
    scores = {}
    for exp in [*RL, *BASELINES]:
        with open(RUNS / exp / "evaluation" / "summary.csv") as f:
            for r in csv.DictReader(f):
                if r["group"] == "all":
                    scores[exp, r["maps"], r["mode"]] = (
                        100 * value(r, "coverage_mean"), 100 * value(r, "coverage_std"))
    return scores


def bar(ax: plt.Axes, x: float, value: tuple[float, float], width: float, **kw) -> None:
    mean, std = value
    if np.isnan(mean):
        return
    ax.bar(x, mean, width, yerr=None if np.isnan(std) else std, error_kw=ERROR_KW, **kw)


def mode_legend(fig: plt.Figure, extra: list[Patch] = ()) -> None:
    handles = [Patch(color=MODE_COLORS[m], label=MODE_LABELS[m]) for m in [*RL_MODES, "baseline"]]
    fig.legend(handles=[*handles, *extra], loc="upper center", ncol=len(handles) + len(extra),
               bbox_to_anchor=(0.5, 1.0), handlelength=1.2)


def plot_final_coverage(scores: dict) -> None:
    plot_bars(scores, "Final coverage (%)", "final_coverage", ylim=(0, 105))


def plot_bars(scores: dict, ylabel: str, name: str, ylim: tuple[float, float] | None = None,
              baselines: dict[str, str] = BASELINES) -> None:
    width = 0.38
    labels = [*RL.values(), *baselines.values()]
    x = np.arange(len(labels))
    for maps, suffix in MAP_SETS.items():
        with plt.rc_context(STYLE):
            fig, ax = plt.subplots(figsize=(3.6, 2.8))
            for i, exp in enumerate(RL):
                for k, mode in enumerate(RL_MODES):
                    bar(ax, i + (k - 0.5) * width, scores[exp, maps, mode], width, color=MODE_COLORS[mode])
            for i, exp in enumerate(baselines, start=len(RL)):
                bar(ax, i, scores[exp, maps, "baseline"], 2 * width, color=MODE_COLORS["baseline"])
            ax.axvline(len(RL) - 0.5, color="0.6", lw=0.8, ls=":")
            ax.set_xticks(x, labels, rotation=45, ha="right")
            ax.set_xlim(-0.6, len(labels) - 0.4)
            if ylim:
                ax.set_ylim(*ylim)
            ax.grid(axis="x", visible=False)
            ax.set_ylabel(ylabel)
            mode_legend(fig)
            fig.tight_layout(rect=(0, 0, 1, 0.9))
            save(fig, OUT / f"{name}_{suffix}")


def plot_ablation(scores: dict, maps: str = "big_maps") -> None:
    rewards = {"Grouped": ("ExperienceClassiqueMLP", "ExperienceMLPHotVector"),
               "Mixed": ("ExperienceClassiqueMLPMixte", "ExperienceMLPHotVectorMixte")}
    width = 0.2
    random_mean = scores["Baseline_random", maps, "baseline"][0]
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(3.4, 2.6))
        for i, (no_id, with_id) in enumerate(rewards.values()):
            for k, mode in enumerate(RL_MODES):
                for j, exp in enumerate((no_id, with_id)):
                    pos = i + (2 * k + j - 1.5) * width
                    bar(ax, pos, scores[exp, maps, mode], width * 0.92, color=MODE_COLORS[mode],
                        alpha=1.0 if j else 0.45, lw=0)
        ax.axhline(random_mean, color="0.35", lw=1, ls="--")
        ax.set_xticks(range(len(rewards)), [f"{r} reward" for r in rewards])
        ax.set_ylim(0, 105)
        ax.grid(axis="x", visible=False)
        ax.set_ylabel("Final coverage (%)")
        handles = [Patch(color=MODE_COLORS[m], alpha=a, lw=0, label=f"{MODE_LABELS[m]}{s}")
                   for m in RL_MODES for a, s in ((0.45, ""), (1.0, " + ID"))]
        handles.append(plt.Line2D([], [], color="0.35", lw=1, ls="--", label="Random"))
        fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0), handlelength=1.2)
        fig.tight_layout(rect=(0, 0, 1, 0.84))
        save(fig, OUT / "ablation_id_reward")


def load_normalised_curves(exp: str) -> dict[tuple[str, str], np.ndarray]:
    curves = defaultdict(dict)
    with open(RUNS / exp / "evaluation" / "coverage_per_map.csv") as f:
        for r in csv.DictReader(f):
            curves[r["maps"], r["mode"], r["run"], r["map"]][int(r["step"])] = float(r["coverage"])
    t_star = {name: TunnelMap.from_name(name).n_reachable / N_AGENTS for *_, name in curves}
    per_run = defaultdict(lambda: defaultdict(list))
    for (maps, mode, run, name), c in curves.items():
        steps = np.array(sorted(c))
        cov = np.array([c[s] for s in steps])
        per_run[maps, mode][run].append(np.interp(TAU * t_star[name], steps, cov, right=cov[-1]))
    return {k: 100 * np.array([np.mean(m, 0) for m in runs.values()]) for k, runs in per_run.items()}


def plot_normalised_coverage() -> None:
    data = {exp: load_normalised_curves(exp) for exp in {exp for exp, _ in CURVES}}
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.6), sharey=True)
        for ax, maps, letter in zip(axes, MAP_SETS, "ab"):
            for (exp, mode), (label, color, ls) in CURVES.items():
                c = data[exp][maps, mode]
                mean = c.mean(0)
                if len(c) > 1:
                    std = c.std(0, ddof=1)
                    ax.fill_between(TAU, mean - std, mean + std, color=color, alpha=0.2, lw=0)
                ax.plot(TAU, mean, color=color, ls=ls, lw=1.6, label=label if letter == "a" else None)
            ax.axvline(1, color="0.6", lw=0.8, ls=":")
            ax.set_xlim(TAU[0], TAU[-1])
            ax.set_ylim(0, 100)
            ax.set_xlabel(r"Steps / $T^*$")
            ax.text(-0.12, 1.04, letter, transform=ax.transAxes, fontsize=11, fontweight="bold")
        axes[0].set_ylabel("Coverage (%)")
        fig.legend(loc="upper center", ncol=len(CURVES), bbox_to_anchor=(0.5, 1.0), handlelength=1.8)
        fig.tight_layout(rect=(0, 0, 1, 0.88))
        save(fig, OUT / "coverage_normalised_time")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    data = load()
    plot_final_coverage(data)
    plot_ablation(data)
    plot_normalised_coverage()
