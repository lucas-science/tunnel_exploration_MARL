import warnings
from collections.abc import Callable
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from src.evaluation.visual import ERROR_KW, STYLE, save
from src.tunnel_env import ACTIONS

DRONE_COLORS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860"]
PAIRS_PER_ROW = 3


def mean_std(values: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(values, 0), np.nanstd(values, 0, ddof=1) if len(values) > 1 else None


def draw_scene(ax: plt.Axes, scene: tuple[str, ...]) -> None:
    """Murs en gris foncé, A en noir (triangle vers le haut, son orientation), autres drones en gris."""
    chars = np.array([row.split() for row in scene])
    ax.imshow(chars == "#", cmap=ListedColormap(["white", "0.3"]), vmin=0, vmax=1)
    for symbol, marker, color in (("A", "^", "black"), ("D", "o", "0.55")):
        rows, cols = np.nonzero(chars == symbol)
        ax.scatter(cols, rows, marker=marker, color=color, s=18, zorder=3)
    ax.set_xticks(np.arange(-0.5, chars.shape[1]), minor=True)
    ax.set_yticks(np.arange(-0.5, chars.shape[0]), minor=True)
    ax.grid(which="minor", color="0.8", linewidth=0.4)
    ax.grid(which="major", visible=False)
    ax.tick_params(which="both", length=0, labelbottom=False, labelleft=False)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.6)


def plot_scene_panels(path: Path, names: list[str], scenes: list[tuple[str, ...]],
                      draw: Callable[[plt.Axes, int], None], ylabel: str = "", xlabel: str = "",
                      row_height: float = 1.5) -> None:
    """Une paire par situation : le dessin de la scène à gauche, le graphique draw(ax, i) à droite."""
    n_rows = -(-len(names) // PAIRS_PER_ROW)
    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(6.9, row_height * n_rows + 0.4))
        grid = fig.add_gridspec(n_rows, 2 * PAIRS_PER_ROW, width_ratios=[1, 2.2] * PAIRS_PER_ROW)
        first = None
        for i, (name, scene) in enumerate(zip(names, scenes)):
            row, col = divmod(i, PAIRS_PER_ROW)
            draw_scene(fig.add_subplot(grid[row, 2 * col]), scene)
            ax = fig.add_subplot(grid[row, 2 * col + 1])
            draw(ax, i)
            ax.set_title(name, fontsize=7)
            ax.tick_params(labelsize=6)
            if col == 0 and ylabel:
                ax.set_ylabel(ylabel, fontsize=7)
            if xlabel and i + PAIRS_PER_ROW >= len(names):
                ax.set_xlabel(xlabel, fontsize=7)
            first = first or ax
        handles, labels = first.get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=len(labels), bbox_to_anchor=(0.5, 1.0),
                   handlelength=1.0, columnspacing=1.0)
        fig.tight_layout(rect=(0, 0, 1, 1 - 0.35 / (row_height * n_rows + 0.4)))
        save(fig, path)


def draw_bars(ax: plt.Axes, values: np.ndarray) -> None:
    """Probabilité de chaque action par drone, moyenne ± écart-type sur l'axe 0 (les runs)."""
    _, n_agents, n_actions = values.shape
    mean, std = mean_std(values)
    x = np.arange(n_actions)
    width = 0.8 / n_agents
    for d in range(n_agents):
        ax.bar(x + (d - (n_agents - 1) / 2) * width, mean[d], width, yerr=None if std is None else std[d],
               color=DRONE_COLORS[d % len(DRONE_COLORS)], error_kw=ERROR_KW, label=f"Drone {d}")
    ax.set_xticks(x, [action.capitalize() for action in ACTIONS], rotation=45)
    ax.set_ylim(0, 1)
    ax.grid(axis="x", visible=False)


def plot_situations(path: Path, probs: list[np.ndarray], names: list[str], scenes: list[tuple[str, ...]]) -> None:
    plot_scene_panels(path, names, scenes, lambda ax, i: draw_bars(ax, probs[i]), ylabel="Probability")


def plot_scene_hbars(path: Path, scenes: dict[str, tuple[str, ...]], series: list[dict], xlabel: str,
                     title: str = "") -> None:
    """Une ligne par scène, son dessin à gauche, une barre horizontale par série
    ({label, color, mean, std} avec mean et std d'une valeur par scène)."""
    names = list(scenes)
    n, k = len(names), len(series)
    height = 0.8 / k
    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(6.9, 0.45 * n + 0.9))
        grid = fig.add_gridspec(n, 3, width_ratios=[0.5, 0.055 * max(map(len, names)), 4.2], hspace=0, wspace=0.02)
        ax = fig.add_subplot(grid[:, 2])
        y = np.arange(n)
        for j, s in enumerate(series):
            std = s.get("std")
            ax.barh(y + (j - (k - 1) / 2) * height, s["mean"], height * 0.92, color=s["color"], lw=0, label=s["label"],
                    xerr=None if std is None else np.nan_to_num(std), error_kw=ERROR_KW)
        ax.set_yticks(y, names, fontsize=6)
        ax.set_ylim(n - 0.5, -0.5)
        ax.set_xlim(0, 1)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel(xlabel)
        for i, name in enumerate(names):
            draw_scene(fig.add_subplot(grid[i, 0]), scenes[name])
        top = 1 - 0.55 / (0.45 * n + 0.9)
        if title:
            fig.suptitle(title, fontsize=9, y=0.995)
        fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=k, handlelength=1.0,
                   bbox_to_anchor=(0.5, top + 0.4 / (0.45 * n + 0.9)))
        fig.subplots_adjust(left=0.01, right=0.98, bottom=0.6 / (0.45 * n + 0.9), top=top)
        save(fig, path)
