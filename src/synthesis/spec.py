from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from src.synthesis.catalog import Experiment, catalog, check_vary, load_experiment, select
from src.synthesis.metrics import parse_metric

TOP_KEYS = {"question", "experiments", "baselines", "maps", "modes", "defaults", "figures", "tables"}
EXPERIMENT_KEYS = {"select", "names", "vary", "labels"}
COMMON_KEYS = {"name", "kind", "maps", "size", "xlim", "ylim", "xlabel", "ylabel", "legend", "labels", "colors"}
KIND_KEYS = {
    "bars": {"metric", "order", "reference", "width", "baselines"},
    "ablation": {"metric", "groups", "shade", "group_labels", "shade_labels", "reference", "width"},
    "curves": {"tau_max", "marker_at", "series", "panel_titles"},
    "specialization": {"order", "width", "by"},
}
LEGEND_KEYS = {"show", "ncol", "top"}
SERIES_KEYS = {"experiment", "mode", "label", "color", "linestyle"}
TABLE_KEYS = {"name", "metrics", "maps", "modes", "by", "kind", "threshold"}
MAP_SETS = ("small_maps", "big_maps")
MODES = ("greedy", "stochastic")


class SpecError(Exception):
    pass


@dataclass
class Spec:
    folder: Path
    question: str
    experiments: list[Experiment]
    baselines: list[Experiment]
    labels: dict[str, str]
    vary: list[str]
    maps: list[str]
    modes: list[str]
    figures: list[dict] = field(default_factory=list)
    tables: list[dict] = field(default_factory=list)

    @property
    def all(self) -> list[Experiment]:
        return [*self.experiments, *self.baselines]

    def experiment(self, name: str) -> Experiment:
        for e in self.all:
            if e.name == name:
                return e
        raise SpecError(f"{name} n'est ni dans experiments ni dans baselines")


def check_keys(where: str, given: dict, allowed: set[str]) -> None:
    unknown = set(given) - allowed
    if unknown:
        raise SpecError(f"{where} : clé(s) inconnue(s) {', '.join(sorted(unknown))}, "
                        f"possibles : {', '.join(sorted(allowed))}")


def named(entry: str | dict, where: str) -> tuple[str, str | None]:
    if isinstance(entry, str):
        return entry, None
    check_keys(where, entry, {"name", "label"})
    return entry["name"], entry.get("label")


def default_label(experiment: Experiment, vary: list[str]) -> str:
    if experiment.kind == "baseline" or not vary:
        return experiment.name
    return ", ".join(f"{k} = {experiment.params.get(k)}" for k in vary)


def load_experiments(raw) -> tuple[list[Experiment], dict[str, str], list[str]]:
    if isinstance(raw, list):
        raw = {"names": raw}
    if not isinstance(raw, dict):
        raise SpecError("experiments : une liste de noms, ou {select | names, vary, labels}")
    check_keys("experiments", raw, EXPERIMENT_KEYS)
    if ("select" in raw) == ("names" in raw):
        raise SpecError("experiments : donner select ou names (pas les deux)")
    labels = {}
    if "names" in raw:
        experiments = []
        for entry in raw["names"]:
            name, label = named(entry, "experiments.names")
            experiments.append(load_experiment(name))
            if label:
                labels[name] = label
    else:
        experiments = select(catalog(), **raw["select"])
        if not experiments:
            raise SpecError(f"aucune expérience ne correspond à {raw['select']}")
    vary = raw.get("vary", [])
    vary = [vary] if isinstance(vary, str) else list(vary)
    if vary:
        check_vary(experiments, vary)
        if "select" in raw:
            experiments.sort(key=lambda e: [str(e.params.get(k)) for k in vary])
    for value, label in (raw.get("labels") or {}).items():
        matches = [e for e in experiments if e.name == value or (len(vary) == 1 and str(e.params.get(vary[0])) == str(value))]
        if not matches:
            raise SpecError(f"experiments.labels : {value!r} ne correspond à aucune expérience")
        for e in matches:
            labels[e.name] = label
    return experiments, labels, vary


def check_figure(figure: dict, index: int) -> None:
    where = f"figures[{index}]"
    if "name" not in figure or "kind" not in figure:
        raise SpecError(f"{where} : name et kind sont obligatoires")
    kind = figure["kind"]
    if kind == "custom":
        if "function" not in figure:
            raise SpecError(f"{where} : une figure custom doit donner function")
        return
    if kind not in KIND_KEYS:
        raise SpecError(f"{where} : kind inconnu {kind!r}, possibles : {', '.join([*KIND_KEYS, 'custom'])}")
    check_keys(where, figure, COMMON_KEYS | KIND_KEYS[kind])
    check_keys(f"{where}.legend", figure.get("legend", {}), LEGEND_KEYS)
    for i, series in enumerate(figure.get("series", [])):
        check_keys(f"{where}.series[{i}]", series, SERIES_KEYS)
    if "metric" in KIND_KEYS[kind]:
        if "metric" not in figure:
            raise SpecError(f"{where} : metric est obligatoire pour {kind}")
        parse_metric(figure["metric"])
    if kind == "specialization" and figure.get("by", "scene") not in ("scene", "family"):
        raise SpecError(f"{where}.by : scene ou family")
    if kind == "ablation" and not {"groups", "shade"} <= set(figure):
        raise SpecError(f"{where} : une ablation donne groups et shade (paramètres des expériences)")


def with_defaults(figure: dict, defaults: dict) -> dict:
    kind = figure.get("kind")
    allowed = COMMON_KEYS | KIND_KEYS.get(kind, set())
    merged = {k: v for k, v in defaults.items() if k in allowed}
    for key, value in figure.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = {**merged[key], **value}
        else:
            merged[key] = value
    return merged


def load_spec(folder: Path) -> Spec:
    path = folder / "synthesis.yaml"
    if not path.exists():
        raise SpecError(f"{path} n'existe pas")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    check_keys("synthesis.yaml", raw, TOP_KEYS)
    if "experiments" not in raw:
        raise SpecError("synthesis.yaml : experiments est obligatoire")
    experiments, labels, vary = load_experiments(raw["experiments"])
    baselines = []
    for entry in raw.get("baselines", []):
        name, label = named(entry, "baselines")
        experiment = load_experiment(name)
        if experiment.kind != "baseline":
            raise SpecError(f"baselines : {name} n'est pas une baseline")
        baselines.append(experiment)
        if label:
            labels[name] = label
    for e in [*experiments, *baselines]:
        labels.setdefault(e.name, default_label(e, vary))
    maps = raw.get("maps", list(MAP_SETS))
    modes = raw.get("modes", list(MODES))
    for value, allowed, key in ((maps, MAP_SETS, "maps"), (modes, MODES, "modes")):
        if not set(value) <= set(allowed):
            raise SpecError(f"{key} : {value}, possibles : {', '.join(allowed)}")
    defaults = raw.get("defaults", {})
    check_keys("defaults", defaults, COMMON_KEYS | set().union(*KIND_KEYS.values()) - {"name", "kind"})
    figures = [with_defaults(f, defaults) for f in raw.get("figures", [])]
    for i, figure in enumerate(figures):
        check_figure(figure, i)
    tables = raw.get("tables", [])
    for i, table in enumerate(tables):
        check_keys(f"tables[{i}]", table, TABLE_KEYS)
        if table.get("kind", "metrics") not in ("metrics", "specialization"):
            raise SpecError(f"tables[{i}].kind : metrics ou specialization")
        if table.get("kind") == "specialization":
            if "name" not in table:
                raise SpecError(f"tables[{i}] : name est obligatoire")
            continue
        if "name" not in table or "metrics" not in table:
            raise SpecError(f"tables[{i}] : name et metrics sont obligatoires")
        for metric in table["metrics"]:
            parse_metric(metric)
        if table.get("by", "condition") not in ("condition", "family"):
            raise SpecError(f"tables[{i}].by : condition ou family")
        if table.get("by") == "family" and len(table["metrics"]) != 1:
            raise SpecError(f"tables[{i}] : une table par famille ne prend qu'une métrique")
    names = [f["name"] for f in figures] + [t["name"] for t in tables]
    if len(names) != len(set(names)):
        raise SpecError("deux figures ou tables ont le même name")
    return Spec(folder, raw.get("question", ""), experiments, baselines, labels, vary, maps, modes, figures, tables)
