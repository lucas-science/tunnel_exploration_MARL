from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.evaluation.table.rows import index_rows, map_sets, of_set
from src.evaluation.table.stats import family_groups
from src.evaluation.table.summary import map_scores
from src.evaluation.visual.style import ERROR_KW, MODE_COLORS, STYLE, family_label, save, top_legend

ModeCoverageOverTime = dict[str, np.ndarray]
ModeScores = dict[str, dict[str, np.ndarray]]


def coverage_axis(ax: plt.Axes, n_steps: int) -> None:
    ax.set_xscale("log")
    ax.set_xlim(1, n_steps - 1)
    ax.set_ylim(0, 100)


def draw_coverage(ax: plt.Axes, coverage_over_time: ModeCoverageOverTime, idx: list[int]) -> None:
    for mode, per_map in coverage_over_time.items():
        per_run = per_map[:, idx].mean(1) * 100
        mean = per_run.mean(0)
        steps = np.arange(1, len(mean))
        if len(per_run) > 1:
            std = per_run.std(0, ddof=1)
            ax.fill_between(steps, (mean - std)[1:], (mean + std)[1:], color=MODE_COLORS[mode], alpha=0.2, lw=0)
        ax.plot(steps, mean[1:], color=MODE_COLORS[mode], lw=1.6)
    coverage_axis(ax, next(iter(coverage_over_time.values())).shape[-1])


def plot_coverage(path: Path, coverage_over_time: ModeCoverageOverTime, maps: list[str]) -> None:
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(3.4, 2.6))
        draw_coverage(ax, coverage_over_time, list(range(len(maps))))
        ax.set_xlabel("Environment steps")
        ax.set_ylabel("Coverage (%)")
        top_legend(fig, list(coverage_over_time))
        fig.tight_layout(rect=(0, 0, 1, 0.9))
        save(fig, path)


def plot_coverage_by_family(path: Path, coverage_over_time: ModeCoverageOverTime, maps: list[str]) -> None:
    groups = family_groups(maps)
    n_cols = min(4, len(groups))
    n_rows = -(-len(groups) // n_cols)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(1.75 * n_cols, 1.6 * n_rows + 0.35),
                                 sharex=True, sharey=True, squeeze=False)
        panels = list(axes.flat)[:len(groups)]
        for ax, (group, idx) in zip(panels, groups.items()):
            draw_coverage(ax, coverage_over_time, idx)
            ax.set_title(family_label(group))
        for ax in list(axes.flat)[len(groups):]:
            ax.set_visible(False)
        for ax in axes[:, 0]:
            ax.set_ylabel("Coverage (%)")
        for ax in panels[-n_cols:]:
            ax.xaxis.set_tick_params(labelbottom=True)
            ax.set_xlabel("Steps")
        top_legend(fig, list(coverage_over_time))
        fig.tight_layout(rect=(0, 0, 1, 1 - 0.3 / fig.get_figheight()))
        save(fig, path)


def plot_final_coverage(path: Path, scores: ModeScores, maps: list[str]) -> None:
    groups = family_groups(maps)
    modes = list(scores)
    x = np.arange(len(groups))
    width = 0.8 / len(modes)
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(3.6, 2.6))
        for k, mode in enumerate(modes):
            per_run = np.stack([scores[mode]["coverage"][:, idx].mean(1) * 100 for idx in groups.values()])
            std = per_run.std(1, ddof=1) if per_run.shape[1] > 1 else None
            ax.bar(x + (k - (len(modes) - 1) / 2) * width, per_run.mean(1), width, yerr=std,
                   color=MODE_COLORS[mode], error_kw=ERROR_KW)
        ax.set_xticks(x, [family_label(g) for g in groups], rotation=30, ha="right")
        ax.set_ylim(0, 105)
        ax.grid(axis="x", visible=False)
        ax.set_ylabel("Final coverage (%)")
        top_legend(fig, modes)
        fig.tight_layout(rect=(0, 0, 1, 0.9))
        save(fig, path)


def write_plots(out: Path, episodes: list[dict], per_map: list[dict]) -> None:
    for s, set_episodes, runs, maps, modes in map_sets(episodes):
        coverage = index_rows(of_set(per_map, s), "coverage")
        coverage_over_time = {mode: np.array([[coverage[mode, run, name] for name in maps] for run in runs])
                              for mode in modes}
        scores = {mode: map_scores(set_episodes, runs, maps, mode) for mode in modes}

        plots = out / "plots" / s
        plots.mkdir(parents=True, exist_ok=True)
        plot_coverage(plots / "coverage", coverage_over_time, maps)
        plot_coverage_by_family(plots / "coverage_by_family", coverage_over_time, maps)
        plot_final_coverage(plots / "final_coverage", scores, maps)
