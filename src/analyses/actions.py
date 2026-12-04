import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from src.analyses.base import Analysis
from src.analyses.situations.encoding import DRONE_SITUATIONS, WALL_SITUATIONS, observed_situations, situation_name
from src.evaluation.observers import Observer
from src.evaluation.table.rows import write_csv
from src.evaluation.visual import ERROR_KW, STYLE, save
from src.tunnel_env import ACTIONS, GROUP, TunnelEnv
from src.tunnel_map import map_set

DRONE_COLORS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860"]


class SituationObserver(Observer):
    def start(self, env: TunnelEnv, tunnel_maps, td) -> None:
        self.counts = torch.zeros(env.n_agents, *[env.view_range + 1] * 8, env.n_actions, device=env.device)
        self.drones = torch.arange(env.n_agents, device=env.device)

    def step(self, env, td, alive, active) -> None:
        situations = observed_situations(td[GROUP, "observation"][active], env.view_range)
        actions = td[GROUP, "action"][active]
        index = (self.drones.expand_as(actions), *situations.unbind(-1), actions)
        self.counts.index_put_(index, torch.ones_like(actions, dtype=self.counts.dtype), accumulate=True)


class ActionsBySituation(Analysis):
    name = "actions_by_situation"

    def __init__(self, args) -> None:
        super().__init__(args)
        self.seen = []

    def observer(self, run, mode, maps) -> Observer:
        spy = SituationObserver()
        self.seen.append((run, mode, maps, spy))
        return spy

    def write(self, out: Path) -> None:
        spies_by_group = {}
        for run, mode, maps, spy in self.seen:
            spies_by_group.setdefault((map_set(maps[0]), mode), []).append(spy)

        rows = []
        for (maps_name, mode), spies in spies_by_group.items():
            counts = np.stack([spy.counts.cpu().numpy() for spy in spies])
            shape = counts.shape[2:-1]
            counts = counts.reshape(*counts.shape[:2], -1, counts.shape[-1])
            totals = counts.sum((0, 1, 3))
            order = np.argsort(-totals)[: np.count_nonzero(totals)]
            counts, totals = counts[:, :, order], totals[order]
            situations = [tuple(int(x) for x in np.unravel_index(i, shape)) for i in order]
            with np.errstate(invalid="ignore"):
                probs = counts / counts.sum(-1, keepdims=True)

            for i, situation in enumerate(situations):
                name, share = situation_name(situation), totals[i] / totals.sum()
                rows += [{"maps": maps_name, "mode": mode, "situation": name, "share": share,
                          "count": int(totals[i]), "drone_count": int(counts[:, d, i].sum()), **row}
                         for d, row in enumerate(mean_count_rows(probs[:, :, i]))]

            index = {situation: i for i, situation in enumerate(situations)}
            for suffix, named in (("", WALL_SITUATIONS), ("_drones", DRONE_SITUATIONS)):
                shown = [index[situation] for situation in named if situation in index]
                plot_situations(out / f"actions_by_situation{suffix}_{maps_name}_{mode}",
                                [probs[:, :, i] for i in shown],
                                [f"{situation_name(situations[i])}\nn = {int(totals[i])}" for i in shown])
        write_csv(out / "actions_by_situation.csv", rows)


def mean_std(values: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(values, 0), np.nanstd(values, 0, ddof=1) if len(values) > 1 else None


def mean_count_rows(values: np.ndarray) -> list[dict]:
    mean, std = mean_std(values)
    return [{"drone": d, "n_runs": len(values),
             **{f"mean_{action}": mean[d, a] for a, action in enumerate(ACTIONS)},
             **{f"std_{action}": "" if std is None else std[d, a] for a, action in enumerate(ACTIONS)}}
            for d in range(values.shape[1])]


def draw_bars(ax: plt.Axes, values: np.ndarray) -> None:
    _, n_agents, n_actions = values.shape
    mean, std = mean_std(values)
    x = np.arange(n_actions)
    width = 0.8 / n_agents
    for d in range(n_agents):
        ax.bar(x + (d - (n_agents - 1) / 2) * width, mean[d], width, yerr=None if std is None else std[d],
               color=DRONE_COLORS[d % len(DRONE_COLORS)], error_kw=ERROR_KW, label=f"Drone {d}")
    ax.set_xticks(x, [action.capitalize() for action in ACTIONS])
    ax.set_ylim(bottom=0)
    ax.grid(axis="x", visible=False)


def drone_legend(fig: plt.Figure, ax: plt.Axes) -> None:
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), bbox_to_anchor=(0.5, 1.0),
               handlelength=1.0, columnspacing=1.0)


def plot_situations(path: Path, probs: list[np.ndarray], names: list[str]) -> None:
    n_cols = 3
    n_rows = -(-len(probs) // n_cols)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(6.9, 2.1 * n_rows), sharey=True, squeeze=False)
        for ax, values, name in zip(axes.flat, probs, names):
            draw_bars(ax, values)
            ax.set_title(name, fontsize=8)
            ax.set_ylim(0, 1)
            ax.tick_params(axis="x", labelrotation=45)
        for ax in axes.flat[len(probs):]:
            ax.axis("off")
        for ax in axes[:, 0]:
            ax.set_ylabel("Probability")
        drone_legend(fig, axes.flat[0])
        fig.tight_layout(rect=(0, 0, 1, 1 - 0.3 / (2.1 * n_rows)))
        save(fig, path)
