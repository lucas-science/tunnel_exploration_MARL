from __future__ import annotations

import csv
from pathlib import Path

from src.evaluation.evaluators import BEST_CHECKPOINT, PolicyEvaluator
from src.evaluation.jobs import Settings, merge_chunks, plan_jobs, run_jobs, run_label
from src.tunnel_map import map_set


def select_checkpoints(settings: Settings, runs: list[Path], workers: int, memory_fraction: float, split: bool) -> None:
    checkpoints = {run: PolicyEvaluator.checkpoints(run) for run in runs}
    jobs = plan_jobs([c for cs in checkpoints.values() for c in cs], settings.maps, [], workers, split)
    parts, _ = run_jobs(settings, jobs, max(1, min(workers, len(jobs))), memory_fraction)
    final = {key: curves[..., -1] for key, curves in merge_chunks(parts, len(settings.maps), settings.episodes).items()}
    sets = sorted({map_set(name) for name in settings.maps})
    in_set = {s: [m for m, name in enumerate(settings.maps) if map_set(name) == s] for s in sets}
    modes = list(PolicyEvaluator.modes)
    for run, run_checkpoints in checkpoints.items():
        rows = []
        for checkpoint in run_checkpoints:
            row = {"checkpoint": checkpoint.name, "frames": int(checkpoint.stem.split("_")[-1])}
            for mode in modes:
                for s in sets:
                    row[f"{mode}/{s}"] = final[(run_label(checkpoint), mode)][in_set[s]].mean()
            row["score"] = sum(row[f"{mode}/{s}"] for mode in modes for s in sets) / (len(modes) * len(sets))
            rows.append(row)
        best = max(rows, key=lambda r: r["score"])
        with open(run / "checkpoints" / "selection.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        (run / "checkpoints" / BEST_CHECKPOINT).write_text(best["checkpoint"] + "\n")
        print(f"{run.name} : {best['checkpoint']} (score {best['score']:.4f}, dernier {rows[-1]['score']:.4f})")
