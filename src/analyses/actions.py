from pathlib import Path

import numpy as np
import torch

from src.analyses.base import BASE_PASS, Analysis
from src.analyses.plots import mean_std, plot_situations
from src.analyses.situations.constants import SITUATIONS, SITUATIONS_WITH_DRONES
from src.analyses.situations.encoding import DRONE_SITUATIONS, WALL_SITUATIONS, observed_situations, situation_name
from src.evaluation.jobs import run_label
from src.evaluation.observers import Observer
from src.evaluation.table.rows import write_csv
from src.evaluation.table.stats import unique
from src.tunnel_env import ACTIONS, GROUP, TunnelEnv

SCENES = {**SITUATIONS, **SITUATIONS_WITH_DRONES}

class SituationObserver(Observer):
    def start(self, env: TunnelEnv, tunnel_maps, td) -> None:
        self.counts = torch.zeros(env.n_agents, *[env.view_range + 1] * 8, env.n_actions, device=env.device)
        self.drones = torch.arange(env.n_agents, device=env.device)

    def step(self, env, td, alive, active) -> None:
        situations = observed_situations(td[GROUP, "observation"][active], env.view_range)
        actions = td[GROUP, "action"][active]
        index = (self.drones.expand_as(actions), *situations.unbind(-1), actions)
        self.counts.index_put_(index, torch.ones_like(actions, dtype=self.counts.dtype), accumulate=True)

    def result(self) -> np.ndarray:
        return self.counts.cpu().numpy()


class ActionsBySituation(Analysis):
    name = "actions_by_situation"

    def observer(self) -> type[Observer]:
        return SituationObserver

    def receive(self, pass_name, coverage_over_time, episode_lengths, observations, out) -> None:
        if pass_name == BASE_PASS:
            self.counts = observations

    def write(self, out: Path) -> None:
        runs = [run_label(run) for run in self.args.runs]
        groups = unique((maps_name, mode) for _, mode, maps_name in self.counts)
        rows = []
        for maps_name, mode in groups:
            counts = np.stack([self.counts[run, mode, maps_name] for run in runs])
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
                                [f"{situation_name(situations[i])}\nn = {int(totals[i])}" for i in shown],
                                [SCENES[situation_name(situations[i])] for i in shown])
        write_csv(out / "actions_by_situation.csv", rows)


def mean_count_rows(values: np.ndarray) -> list[dict]:
    mean, std = mean_std(values)
    return [{"drone": d, "n_runs": len(values),
             **{f"mean_{action}": mean[d, a] for a, action in enumerate(ACTIONS)},
             **{f"std_{action}": "" if std is None else std[d, a] for a, action in enumerate(ACTIONS)}}
            for d in range(values.shape[1])]
