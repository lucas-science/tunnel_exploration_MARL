from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

import numpy as np

from src.analyses.base import BASE_PASS, Analysis
from src.evaluation.evaluators import PrepareEnv
from src.evaluation.jobs import run_label
from src.evaluation.results import write_results
from src.evaluation.table.rows import write_csv
from src.evaluation.table.stats import map_groups, mean_ci, unique
from src.simulation.communication import ABLATIONS
from src.synthesis.catalog import run_params
from src.tunnel_env import TunnelEnv
from src.tunnel_map import map_set

EFFECTS = {"content": ("none", "shuffle"), "presence": ("shuffle", "zero"), "total": ("none", "zero")}


def replace_messages(variant: str, env: TunnelEnv, seed: int) -> None:
    if env.comm is None:
        raise ValueError("ablation : run entraîné sans communication")
    env.comm.ablation = variant
    env.comm.ablation_rng.manual_seed(seed)


def paired_effects(scores: dict[str, dict[tuple[str, str], np.ndarray]], runs: list[str], maps: list[str]) -> list[dict]:
    """scores[variante][(run, mode)] : couverture finale par carte. Différence par run, puis moyenne sur les runs."""
    rows = []
    modes = unique(mode for _, mode in scores["none"])
    for s in unique(map_set(m) for m in maps):
        in_set = [i for i, m in enumerate(maps) if map_set(m) == s]
        for mode in modes:
            for group, idx in map_groups([maps[i] for i in in_set]).items():
                cells = [in_set[i] for i in idx]
                for effect, (a, b) in EFFECTS.items():
                    if a not in scores or b not in scores:
                        continue
                    diffs = np.array([scores[a][run, mode][cells].mean() - scores[b][run, mode][cells].mean()
                                      for run in runs])
                    mean, std, low, high = mean_ci(diffs, clip=False)
                    rows.append({"maps": s, "mode": mode, "group": group, "effect": effect, "minuend": a,
                                 "subtrahend": b, "n_runs": len(runs), "mean": mean, "std": std,
                                 "ci_low": low, "ci_high": high})
    return rows


class MessageAblation(Analysis):
    name = "ablation"

    @staticmethod
    def add_args(parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--ablations", nargs="+", choices=ABLATIONS[1:], default=list(ABLATIONS[1:]),
                            help="ablation : messages remplacés (shuffle : permutés, constant : moyenne du pas, "
                                 "zero : silence) ; les vrais messages (none) sont ceux de la passe de base")

    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__(args)
        silent = [run_label(run) for run in args.runs if isinstance(run, str) or not run_params(run).get("communication")]
        if silent:
            raise ValueError(f"ablation : runs entraînés avec --communication seulement ({', '.join(silent)})")
        self.runs = [run_label(run) for run in args.runs]
        self.scores: dict[str, dict[tuple[str, str], np.ndarray]] = {}

    def passes(self) -> dict[str, PrepareEnv]:
        return {variant: partial(replace_messages, variant) for variant in dict.fromkeys(self.args.ablations)}

    def receive(self, pass_name, coverage_over_time, episode_lengths, observations, out) -> None:
        variant = "none" if pass_name == BASE_PASS else pass_name
        folder = out / variant
        folder.mkdir(parents=True, exist_ok=True)
        write_results(folder, coverage_over_time, episode_lengths, self.runs, self.args.maps)
        self.scores[variant] = {key: curves[..., -1].mean(1) for key, curves in coverage_over_time.items()}

    def write(self, out: Path) -> None:
        rows = paired_effects(self.scores, self.runs, self.args.maps)
        if rows:
            write_csv(out / "effects.csv", rows)
