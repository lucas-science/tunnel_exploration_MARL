from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path

from src.tunnel_map import map_set

RUNS_DIR = Path(__file__).resolve().parents[2] / "runs"
BASELINE_PREFIX = "Baseline_"
ABLATION_SEPARATOR = "@"
TASK_DEFAULTS = {
    "hot_vector": False,
    "diagonal_view": False,
    "communication": False,
    "communication_range": 6,
    "message_noise": 0.1,
    "reward_mode": "grouped",
    "reward_alpha": 0.5,
}


class CatalogError(Exception):
    pass


@dataclass
class Experiment:
    name: str
    kind: str
    params: dict = field(default_factory=dict)
    runs: list[str] = field(default_factory=list)

    @property
    def folder(self) -> Path:
        return RUNS_DIR / self.name.partition(ABLATION_SEPARATOR)[0]

    @property
    def evaluated(self) -> bool:
        return (evaluation_folder(self.name) / "summary.csv").exists()


def evaluation_folder(name: str) -> Path:
    base, _, ablation = name.partition(ABLATION_SEPARATOR)
    return RUNS_DIR / base / (f"evaluation_message_{ablation}" if ablation else "evaluation")


def run_params(run: Path) -> dict:
    import src.evaluation.evaluators  # noqa: F401  alias des anciens modules pour le dépickling

    objects = []
    with open(run / "config.pkl", "rb") as f:
        while True:
            try:
                objects.append(pickle.load(f))
            except EOFError:
                break
    task = objects[0].config
    params = {**TASK_DEFAULTS, **{k: v for k, v in task.items() if k not in ("maps", "eval_maps")}}
    params["train_maps"] = "+".join(sorted({map_set(m) for m in task["maps"]}))
    for obj in objects[1:]:
        kind = type(obj).__name__
        if kind.endswith("Config") and kind not in ("ExperimentConfig", "CnnConfig"):
            if hasattr(obj, "num_cells"):
                params["model"] = f"{kind.removesuffix('Config').lower()} {list(obj.num_cells)}"
            else:
                params["algorithm"] = kind.removesuffix("Config").lower()
        elif kind == "ExperimentConfig":
            params["frames"] = obj.max_n_frames
    return params


def load_experiment(name: str) -> Experiment:
    base, _, ablation = name.partition(ABLATION_SEPARATOR)
    if ablation:
        experiment = load_experiment(base)
        if not experiment.params.get("communication"):
            raise CatalogError(f"{name} : {base} n'a pas de communication")
        return Experiment(name, experiment.kind, {**experiment.params, "message_ablation": ablation}, experiment.runs)
    folder = RUNS_DIR / name
    if not folder.is_dir():
        raise CatalogError(f"{name} n'existe pas dans runs/")
    if name.startswith(BASELINE_PREFIX):
        return Experiment(name, "baseline", {"algorithm": name.removeprefix(BASELINE_PREFIX)}, [name])
    runs = sorted(p for p in folder.iterdir() if (p / "config.pkl").exists())
    if not runs:
        raise CatalogError(f"{name} : aucun run avec checkpoints/")
    per_run = [run_params(run) for run in runs]
    differing = {k for p in per_run for k in p if any(q.get(k) != p.get(k) for q in per_run)}
    if differing:
        raise CatalogError(f"{name} : les seeds n'ont pas les mêmes paramètres ({', '.join(sorted(differing))})")
    return Experiment(name, "rl", per_run[0], [run.name for run in runs])


def catalog() -> list[Experiment]:
    names = sorted(p.name for p in RUNS_DIR.iterdir() if p.is_dir() and p.name != "logs")
    return [load_experiment(name) for name in names]


def select(experiments: list[Experiment], **params) -> list[Experiment]:
    return [e for e in experiments if e.kind == "rl" and all(e.params.get(k) == v for k, v in params.items())]


def check_vary(experiments: list[Experiment], factors: list[str]) -> None:
    """Les expériences ne doivent différer que par les facteurs donnés."""
    keys = {k for e in experiments for k in e.params} - set(factors)
    differing = sorted(k for k in keys if len({repr(e.params.get(k)) for e in experiments}) > 1)
    if differing:
        detail = "; ".join(f"{k} : " + ", ".join(f"{e.name}={e.params.get(k)}" for e in experiments) for k in differing)
        raise CatalogError(f"les expériences diffèrent aussi par {', '.join(differing)} ({detail})")


def differing_params(experiments: list[Experiment]) -> list[str]:
    rl = [e for e in experiments if e.kind == "rl"]
    keys = sorted({k for e in rl for k in e.params})
    return [k for k in keys if len({repr(e.params.get(k)) for e in rl}) > 1]
