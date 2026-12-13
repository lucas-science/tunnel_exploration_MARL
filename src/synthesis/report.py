from __future__ import annotations

import csv
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np

from src.analyses.situations.families import DRONE_SCENES, FAMILY_LABELS, SOLO_SCENES
from src.synthesis import data
from src.synthesis.catalog import RUNS_DIR, differing_params
from src.synthesis.metrics import metric_key, metric_label, parse_metric, score
from src.synthesis.spec import Spec

MAPS_LABELS = {"small_maps": "small", "big_maps": "big"}


def fmt(mean: float, std: float, name: str, ci: tuple[float, float] = (np.nan, np.nan)) -> str:
    digits = 0 if name == "steps_to_90" else 1
    if np.isnan(mean):
        return "—"
    if not np.isnan(std):
        return f"{mean:.{digits}f} ± {std:.{digits}f}"
    if not np.isnan(ci[0]):
        return f"{mean:.{digits}f} [{ci[0]:.{digits}f}, {ci[1]:.{digits}f}]"
    return f"{mean:.{digits}f}"


def markdown(header: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * len(header)) + " |",
            *("| " + " | ".join(row) + " |" for row in rows)]


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def table_rows(spec: Spec, table: dict) -> list[tuple]:
    modes = table.get("modes", spec.modes)
    return [(e, mode) for e in spec.experiments for mode in modes] + [(b, "baseline") for b in spec.baselines]


def write_family_table(spec: Spec, table: dict, out: Path) -> list[Path]:
    metric = parse_metric(table["metrics"][0])
    long_rows, lines = [], []
    for maps in table.get("maps", spec.maps):
        families = data.families(spec.all[0].name, maps)
        rows = []
        for e, mode in table_rows(spec, table):
            cells = [spec.labels[e.name], mode]
            for family in families:
                s = score(e.name, maps, mode, *metric, group=family)
                cells.append(fmt(s.mean, np.nan, metric[0]))
                long_rows.append({"experiment": e.name, "label": spec.labels[e.name], "maps": maps, "mode": mode,
                                  "family": family, "metric": metric_key(*metric), "mean": s.mean, "std": s.std,
                                  "n_runs": s.n_runs})
            rows.append(cells)
        lines += [f"### {MAPS_LABELS[maps]}", "", *markdown(["Condition", "Mode", *families], rows), ""]
    md, csv_path = out / f"{table['name']}.md", out / f"{table['name']}.csv"
    md.write_text(f"{metric_label(*metric)}, moyenne sur les seeds\n\n" + "\n".join(lines), encoding="utf-8")
    write_csv(csv_path, long_rows)
    return [md, csv_path]


def write_specialization_table(spec: Spec, table: dict, out: Path) -> list[Path]:
    """Écart entre drones (policy_probe) résumé sur les scènes, sans puis avec autre drone."""
    threshold = table.get("threshold", 0.01)
    long_rows, rows = [], []
    for e in spec.experiments:
        values = data.specialization(e.name)
        cells = [spec.labels[e.name], str(len(e.runs))]
        for group, scenes in (("solo", SOLO_SCENES), ("drones", DRONE_SCENES)):
            drones = np.array([values[s]["between_drones"] for s in scenes])
            summary = {"mean_between_drones": drones.mean(), "max_between_drones": drones.max(),
                       "scenes_above_threshold": int((drones > threshold).sum())}
            cells += [f"{summary['mean_between_drones']:.3f}", f"{summary['max_between_drones']:.3f}",
                      f"{summary['scenes_above_threshold']} / {len(scenes)}"]
            long_rows += [{"experiment": e.name, "label": spec.labels[e.name], "scenes": group, "metric": k, "value": v,
                           "n_runs": len(e.runs)} for k, v in summary.items()]
        rows.append(cells)
    columns = ["Sp moyenne", "Sp max", f"scènes > {threshold:g}"]
    header_all = ["Condition", "Seeds", *(f"{c} ({g})" for g in ("sans drone", "avec drones") for c in columns)]
    by_family = {e.name: data.specialization_families(e.name) for e in spec.experiments}
    sections = []
    for group, title in (("solo", "sans autre drone"), ("drones", "avec un autre drone")):
        families = list(dict.fromkeys(f for t in by_family.values() for f, row in t.items() if row["group"] == group))
        if not families:
            continue
        family_rows = []
        for e in spec.experiments:
            cells = [spec.labels[e.name]]
            for family in families:
                row = by_family[e.name].get(family)
                cells.append(f"{row['between_drones']:.3f} ± {row['between_drones_std']:.3f}" if row else "—")
                if row:
                    long_rows.append({"experiment": e.name, "label": spec.labels[e.name], "scenes": family,
                                      "metric": "mean_between_drones", "value": row["between_drones"],
                                      "n_runs": len(e.runs)})
            family_rows.append(cells)
        n_scenes = {f: int(next(t[f]["n_scenes"] for t in by_family.values() if f in t)) for f in families}
        header = ["Condition", *(f"{FAMILY_LABELS.get(f, f)} ({n_scenes[f]})".replace("\n", " ") for f in families)]
        sections.append(f"### Par type de scène {title} (nombre de scènes), moyenne ± écart-type sur les seeds\n\n"
                        + "\n".join(markdown(header, family_rows)) + "\n")
    md, csv_path = out / f"{table['name']}.md", out / f"{table['name']}.csv"
    md.write_text("Sp : variation totale moyenne entre les drones d'une seed, moyennée sur les seeds, puis sur les scènes\n\n"
                  + "\n".join(markdown(header_all, rows)) + "\n\n" + "\n".join(sections), encoding="utf-8")
    write_csv(csv_path, long_rows)
    return [md, csv_path]


def write_table(spec: Spec, table: dict, out: Path) -> list[Path]:
    if table.get("kind") == "specialization":
        return write_specialization_table(spec, table, out)
    if table.get("by") == "family":
        return write_family_table(spec, table, out)
    metrics = [parse_metric(m) for m in table["metrics"]]
    maps_list = table.get("maps", spec.maps)
    rows = table_rows(spec, table)
    long_rows, lines = [], []
    header = ["Condition", "Mode"] + [f"{metric_label(*m)}, {MAPS_LABELS[maps]}" for maps in maps_list for m in metrics]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("| " + " | ".join(["---"] * len(header)) + " |")
    for e, mode in rows:
        cells = [spec.labels[e.name], mode]
        for maps in maps_list:
            for m in metrics:
                s = score(e.name, maps, mode, *m)
                cells.append(fmt(s.mean, s.std, m[0], (s.ci_low, s.ci_high)))
                long_rows.append({"experiment": e.name, "label": spec.labels[e.name], "maps": maps, "mode": mode,
                                  "metric": metric_key(*m), "mean": s.mean, "std": s.std, "n_runs": s.n_runs,
                                  "episode_ci_low": s.ci_low, "episode_ci_high": s.ci_high})
        lines.append("| " + " | ".join(cells) + " |")
    md, csv_path = out / f"{table['name']}.md", out / f"{table['name']}.csv"
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_csv(csv_path, long_rows)
    return [md, csv_path]


def git_state() -> str:
    root = RUNS_DIR.parent
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "src"], cwd=root, capture_output=True, text=True).stdout.strip()
    except OSError:
        return "inconnu"
    return f"{commit}{' (src/ modifié, non commité)' if dirty else ''}"


def warnings(spec: Spec) -> list[str]:
    notes = []
    n_runs = {e.name: len(e.runs) for e in spec.experiments}
    if len(set(n_runs.values())) > 1:
        notes.append("nombre de seeds différent : " + ", ".join(f"{k} = {v}" for k, v in n_runs.items()))
    if spec.baselines:
        notes.append("baselines : un seul run, sans écart-type ; tables et barres donnent l'IC 95 % sur les épisodes")
    for e in spec.experiments:
        if not e.evaluated:
            notes.append(f"{e.name} n'est pas évaluée")
    return notes


def write_sources(spec: Spec, outputs: list[Path], command: str) -> Path:
    differing = differing_params(spec.experiments)
    common = {k: v for k, v in spec.experiments[0].params.items() if k not in differing} if spec.experiments else {}
    lines = [
        "# Sources",
        "",
        f"Généré par `{command}` le {datetime.now():%Y-%m-%d %H:%M}, commit {git_state()}. Ne pas éditer à la main.",
        "",
    ]
    if spec.question:
        lines += [f"Question : {spec.question}", ""]
    lines += ["## Expériences", "", "| Expérience | Libellé | Type | Runs | " + " | ".join(differing) + " |",
              "| --- | --- | --- | --- | " + " | ".join(["---"] * len(differing)) + " |"]
    for e in spec.all:
        values = [str(e.params.get(k, "")) for k in differing] if e.kind == "rl" else [""] * len(differing)
        lines.append(f"| {e.name} | {spec.labels[e.name]} | {e.kind} | {len(e.runs)} | " + " | ".join(values) + " |")
    if common:
        lines += ["", "Paramètres communs aux expériences RL : " + ", ".join(f"{k} = {v}" for k, v in common.items())]
    lines += ["", "## Fichiers lus", "", "| Fichier | Modifié le |", "| --- | --- |"]
    for path, mtime in sorted(data.READ.items()):
        lines.append(f"| {path.relative_to(RUNS_DIR.parent)} | {datetime.fromtimestamp(mtime):%Y-%m-%d %H:%M} |")
    lines += ["", "## Sorties", ""] + [f"- {p.relative_to(spec.folder)}" for p in outputs]
    notes = warnings(spec)
    if notes:
        lines += ["", "## Avertissements", ""] + [f"- {n}" for n in notes]
    path = spec.folder / "sources.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
