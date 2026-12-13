import multiprocessing as mp
from pathlib import Path

import numpy as np

from src.evaluation.jobs import Settings, evaluate_job, init_worker, plan_jobs
from src.evaluation.observers import Observer

MAPS = ["big_maps/val/val_016_organic.csv", "small_maps/val/val_000_organic.csv", "small_maps/val/val_001_grid_city.csv"]


class StepCount(Observer):
    def start(self, env, tunnel_maps, td) -> None:
        self.steps = 0

    def step(self, env, td, alive, active) -> None:
        self.steps += int(active.sum())

    def result(self) -> int:
        return self.steps


def test_one_job_per_run_mode_and_map_set():
    jobs = plan_jobs(["random", "tremaux"], MAPS, animated=[])
    assert [(job.run, job.mode, job.maps) for job in jobs] == [
        ("random", "baseline", [0]), ("random", "baseline", [1, 2]),
        ("tremaux", "baseline", [0]), ("tremaux", "baseline", [1, 2]),
    ]


def test_job_returns_its_observers_results():
    init_worker(mp.Value("l", 0), 1)
    settings = Settings(MAPS, 2, 200, 2.0, 0, 0, 2, 3, Path("."), False, 0, observers=(StepCount,))
    job = plan_jobs(["random"], MAPS, animated=[])[1]
    coverage, lengths, clips, observed = evaluate_job(settings, job)
    assert coverage.shape[:2] == (2, 2) and not clips
    assert observed == [int(np.sum(lengths))]
