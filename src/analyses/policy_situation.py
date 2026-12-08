from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from tensordict import TensorDict
from torchrl.envs.utils import ExplorationType, set_exploration_type

from src.analyses.actions import mean_count_rows
from src.analyses.plots import draw_scene, plot_situations
from src.analyses.base import Analysis
from src.analyses.situations.constants import SITUATIONS, SITUATIONS_WITH_DRONES
from src.analyses.situations.encoding import scene_matrices
from src.evaluation.evaluators import Evaluator, PolicyEvaluator
from src.evaluation.table.rows import write_csv
from src.evaluation.visual import ERROR_KW, STYLE, save
from src.simulation import perception
from src.tunnel_env import ACTIONS, GROUP

SCENES = {**SITUATIONS, **SITUATIONS_WITH_DRONES}
SPECIALIZED = 0.01
SCENES_PER_ROW = 3


class PolicyBySituation(Analysis):
    """Probabilités d'action du réseau dans chaque scène, pour chaque ID de drone, sans jouer d'épisode."""

    name = "policy_probe"
    needs_episodes = False

    def __init__(self, args) -> None:
        super().__init__(args)
        self.probs: dict[str, np.ndarray] = {}

    def collect(self, run: str, evaluator: Evaluator) -> None:
        if not isinstance(evaluator, PolicyEvaluator):
            raise ValueError("policy_probe : il faut un run entraîné, pas une baseline")
        if evaluator.config.get("communication", False):
            raise ValueError("policy_probe : les runs avec communication ne sont pas pris en charge")
        config, device = evaluator.config, evaluator.device
        walls, counts, positions = scene_matrices(list(SCENES.values()), config["view_range"], device)
        positions = positions[:, None].expand(-1, config["n_agents"], -1)
        headings = torch.zeros(positions.shape[:2], dtype=torch.long, device=device)
        observation = perception.observations(walls, positions, headings, counts, config["view_range"],
                                              config.get("diagonal_view", False), config.get("hot_vector", False))
        mask = perception.action_masks(walls, positions, headings)
        td = TensorDict({GROUP: {"observation": observation, "action_mask": mask}}, batch_size=[len(SCENES)])
        with torch.no_grad(), set_exploration_type(ExplorationType.DETERMINISTIC):
            logits = evaluator.experiment.policy(td)[GROUP, "logits"]
        self.probs[run] = logits.masked_fill(~mask, -torch.inf).softmax(-1).cpu().numpy()

    def write(self, out: Path) -> None:
        values = np.stack(list(self.probs.values()))
        names = list(SCENES)
        rows = [{"run": run, "scene": name, "drone": d, **{f"p_{action}": probs[s, d, a] for a, action in enumerate(ACTIONS)}}
                for run, probs in self.probs.items() for s, name in enumerate(names) for d in range(probs.shape[1])]
        write_csv(out / "policy_probe.csv", rows)
        write_csv(out / "policy_probe_mean.csv",
                  [{"scene": name, **row} for s, name in enumerate(names) for row in mean_count_rows(values[:, s])])
        specialization = specialization_rows(values, names)
        write_csv(out / "specialization.csv", specialization)
        plot_specialization(out / "specialization", specialization)
        for run, probs in self.probs.items():
            (out / run).mkdir(exist_ok=True)
            for suffix, scenes in (("", SITUATIONS), ("_drones", SITUATIONS_WITH_DRONES)):
                plot_situations(out / run / f"policy_probe{suffix}", [probs[None, names.index(name)] for name in scenes],
                                list(scenes), list(scenes.values()))


def mean_pairwise_distance(probs: np.ndarray) -> np.ndarray:
    """Distance en variation totale moyenne entre les distributions de l'axe -2, pour chaque élément des axes de tête."""
    gaps = 0.5 * np.abs(probs[..., :, None, :] - probs[..., None, :, :]).sum(-1)
    n = probs.shape[-2]
    return gaps.sum((-1, -2)) / (n * (n - 1))


def specialization_rows(values: np.ndarray, names: list[str]) -> list[dict]:
    """Écart entre drones d'une même seed, comparé à l'écart entre seeds pour un même drone."""
    between_drones = mean_pairwise_distance(values)
    rows = []
    for s, name in enumerate(names):
        row = {"scene": name, "between_drones": between_drones[:, s].mean(),
               "between_drones_std": between_drones[:, s].std(ddof=1) if len(values) > 1 else ""}
        if len(values) > 1:
            row["between_seeds"] = mean_pairwise_distance(values[:, s].transpose(1, 0, 2)).mean()
        rows.append(row)
    return rows


def plot_specialization(path: Path, rows: list[dict]) -> None:
    """Écart entre drones d'un même run (moyenne ± écart-type sur les runs) dans les scènes où il dépasse
    SPECIALIZED, triées : a sans autre drone, b avec. Les scènes numérotées sont dessinées à droite."""
    groups = [sorted((row for row in rows if row["scene"] in scenes and row["between_drones"] > SPECIALIZED),
                     key=lambda row: -row["between_drones"]) for scenes in (SITUATIONS, SITUATIONS_WITH_DRONES)]
    scene_rows = [max(2, -(-len(group) // SCENES_PER_ROW)) for group in groups]
    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(6.9, 0.95 * sum(scene_rows) + 0.4))
        outer = fig.add_gridspec(2, 1, height_ratios=scene_rows, hspace=0.35)
        for k, (letter, group) in enumerate(zip("ab", groups)):
            inner = outer[k].subgridspec(scene_rows[k], SCENES_PER_ROW + 1,
                                         width_ratios=[1.6 * SCENES_PER_ROW] + [1] * SCENES_PER_ROW, hspace=0.3)
            ax = fig.add_subplot(inner[:, 0])
            x = np.arange(len(group))
            ax.bar(x, [row["between_drones"] for row in group], 0.6, color="#4C72B0", error_kw=ERROR_KW,
                   yerr=[row["between_drones_std"] or 0 for row in group])
            ax.set_xticks(x, [str(i + 1) for i in x])
            ax.set_xlim(-0.6, max(len(group), 1) - 0.4)
            ax.set_ylim(0, 1)
            ax.grid(axis="x", visible=False)
            ax.set_xlabel("Situation")
            ax.set_ylabel("Total variation\nbetween drones")
            ax.text(-0.16, 1.04, letter, transform=ax.transAxes, fontsize=11, fontweight="bold")
            if not group:
                ax.text(0.5, 0.5, "No difference between drones", transform=ax.transAxes, ha="center", fontsize=8)
            for i, row in enumerate(group):
                r, c = divmod(i, SCENES_PER_ROW)
                scene_ax = fig.add_subplot(inner[r, c + 1])
                draw_scene(scene_ax, SCENES[row["scene"]])
                scene_ax.set_title(str(i + 1), fontsize=8)
        save(fig, path)
