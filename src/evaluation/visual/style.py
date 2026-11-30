from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

MODE_COLORS = {"greedy": "#4C72B0", "stochastic": "#DD8452", "baseline": "#55A868"}
MODE_LABELS = {"greedy": "Greedy", "stochastic": "Stochastic", "baseline": "Baseline"}
FAMILY_LABELS = {"corner_start_deadend": "corner", "braided_maze": "braided", "grid_city": "grid"}
STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Nimbus Sans", "Liberation Sans", "DejaVu Sans"],
    "font.size": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.titlesize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "axes.linewidth": 0.8,
    "grid.color": "0.9",
    "grid.linewidth": 0.6,
    "legend.frameon": False,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.dpi": 300,
}
ERROR_KW = {"elinewidth": 1.0, "capsize": 3, "capthick": 1.0, "ecolor": "0.15"}


def family_label(group: str) -> str:
    return "All" if group == "all" else FAMILY_LABELS.get(group, group)


def top_legend(fig: plt.Figure, modes: list[str]) -> None:
    handles = [Line2D([], [], color=MODE_COLORS[m], lw=2, label=MODE_LABELS[m]) for m in modes]
    fig.legend(handles=handles, loc="upper center", ncol=len(modes), bbox_to_anchor=(0.5, 1.0))


def save(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path.with_suffix(".png"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
