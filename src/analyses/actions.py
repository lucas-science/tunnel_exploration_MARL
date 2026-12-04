import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn.functional import one_hot

from src.analyses.base import Analysis
from src.analyses.situations import SITUATION_NAMES, distances_grid, free_distances, situation_name
from src.evaluation.observers import Observer
from src.evaluation.table.rows import write_csv
from src.evaluation.visual import ERROR_KW, STYLE, save
from src.tunnel_env import ACTIONS, GROUP, TunnelEnv
from src.tunnel_map import map_family, map_set

DRONE_COLORS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860"]


class ActionObserver(Observer):
    def start(self, env: TunnelEnv, tunnel_maps, td) -> None:
        self.n_maps = len(tunnel_maps)
        self.counts = torch.zeros((env.num_envs, env.n_agents, env.n_actions), device=env.device)

    def step(self, env, td, alive, active) -> None:
        actions = td[GROUP, "action"]
        self.counts[alive] += one_hot(actions, env.n_actions) * active[:, None, None]

class ActionsChosen(Analysis):
    """
    This analysis is used to determine which action was chosen by the user.
    """
    name = "actions_chosen"
    def __init__(self, args) -> None:
        super().__init__(args)
        self.seen = []
        
    def observer(self, run, mode, maps) -> Observer:
            spy = ActionObserver()
            self.seen.append((run, mode, maps, spy))
            return spy
    
    def write(self, out: Path):
        counts_by_group = {}
        for (run, mode, maps, spy) in self.seen:
            group = (map_set(maps[0]), mode)
            counts_by_group.setdefault(group, []).append(spy.counts.mean(dim=0).cpu().numpy())

        mean_rows = []
        for (maps_name, mode), counts in counts_by_group.items():
            values = np.stack(counts)
            mean_rows += [{"maps": maps_name, "mode": mode, **row} for row in mean_count_rows(values)]
            plot_bar(out / f"actions_{maps_name}_{mode}", values, ylabel="Mean count per episode")
        write_csv(out / "actions_mean.csv", mean_rows)


class SituationObserver(Observer):
    def start(self, env: TunnelEnv, tunnel_maps, td) -> None:
        self.view_range = env.view_range
        self.counts = torch.zeros(env.n_agents, *[env.view_range + 1] * 4, env.n_actions, device=env.device)
        self.drones = torch.arange(env.n_agents, device=env.device)

    def step(self, env, td, alive, active) -> None:
        distances = free_distances(td[GROUP, "observation"][active], env.view_range)
        actions = td[GROUP, "action"][active]
        index = (self.drones.expand_as(actions), *distances.unbind(-1), actions)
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

        rows, grids = [], []
        for (maps_name, mode), spies in spies_by_group.items():
            view_range = spies[0].view_range
            counts = np.stack([spy.counts.cpu().numpy() for spy in spies])
            situations = list(np.ndindex(counts.shape[2:-1]))
            counts = counts.reshape(*counts.shape[:2], len(situations), counts.shape[-1])
            totals = counts.sum((0, 1, 3))
            with np.errstate(invalid="ignore"):
                probs = counts / counts.sum(-1, keepdims=True)

            grids.append(f"## {maps_name} {mode}\n")
            for i in np.argsort(-totals)[: np.count_nonzero(totals)]:
                name, share = situation_name(situations[i]), totals[i] / totals.sum()
                rows += [{"maps": maps_name, "mode": mode, "situation": name, "share": share, **row}
                         for row in mean_count_rows(probs[:, :, i])]
                grid = "\n".join(distances_grid(situations[i], view_range))
                grids.append(f"{name} ({share:.1%})\n```\n{grid}\n```\n")
            index = {d: i for i, d in enumerate(situations)}
            named = [index[d] for d in SITUATION_NAMES if d in index and totals[index[d]] > 0]
            plot_situations(out / f"actions_by_situation_{maps_name}_{mode}",
                            [probs[:, :, i] for i in named], [situation_name(situations[i]) for i in named])
        write_csv(out / "actions_by_situation.csv", rows)
        (out / "situations.md").write_text("\n".join(grids))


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


def plot_bar(path: Path, values: np.ndarray, ylabel: str) -> None:
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(3.4, 2.6))
        draw_bars(ax, values)
        ax.set_ylabel(ylabel)
        drone_legend(fig, ax)
        fig.tight_layout(rect=(0, 0, 1, 0.9))
        save(fig, path)


def plot_situations(path: Path, probs: list[np.ndarray], names: list[str]) -> None:
    n_cols = 4
    n_rows = -(-len(probs) // n_cols)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(6.9, 1.9 * n_rows), sharey=True, squeeze=False)
        for ax, values, name in zip(axes.flat, probs, names):
            draw_bars(ax, values)
            ax.set_title(name)
            ax.set_ylim(0, 1)
            ax.tick_params(axis="x", labelrotation=45)
        for ax in axes.flat[len(probs):]:
            ax.axis("off")
        for ax in axes[:, 0]:
            ax.set_ylabel("Probability")
        drone_legend(fig, axes.flat[0])
        fig.tight_layout(rect=(0, 0, 1, 1 - 0.3 / (1.9 * n_rows)))
        save(fig, path)
