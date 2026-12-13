from __future__ import annotations

import multiprocessing as mp
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm import tqdm

from src.evaluation.visual.animation import Clip, render_video, video_path
from src.evaluation.evaluators import AlgorithmEvaluator, Evaluator, PolicyEvaluator, PrepareEnv
from src.evaluation.observers import Observer, Recorder
from src.utils.process_pool import ProcessPool
from src.tunnel_map import map_family, map_set

Key = tuple[str, str]
ObservationKey = tuple[str, str, str]
ObserverFactory = Callable[[], Observer]


@dataclass(frozen=True)
class Settings:
    maps: list[str]
    episodes: int
    max_steps: int
    patience: float
    seed: int
    fps: int
    n_agents: int
    view_range: int
    out: Path
    signal: bool
    video_max_frames: int
    device: str = "cpu"
    prepare_env: PrepareEnv | None = None
    observers: tuple[ObserverFactory, ...] = ()


@dataclass(frozen=True)
class Job:
    run: Path | str
    mode: str
    maps: list[int]
    animated: list[int]


_steps = None


def init_worker(steps, threads: int) -> None:
    global _steps
    _steps = steps
    torch.set_num_threads(threads)


class StepCounter(Observer):
    def step(self, *_) -> None:
        with _steps.get_lock():
            _steps.value += 1


def run_label(run: Path | str) -> str:
    if isinstance(run, str):
        return run
    return run.name


def make_evaluator(run: Path | str, n_agents: int, view_range: int, device: str,
                   prepare_env: PrepareEnv | None = None) -> Evaluator:
    evaluator = AlgorithmEvaluator(run, n_agents, view_range, device) if isinstance(run, str) else PolicyEvaluator(run, device)
    evaluator.prepare_env = prepare_env
    return evaluator


def modes_of(run: Path | str) -> list[str]:
    return list(AlgorithmEvaluator.modes if isinstance(run, str) else PolicyEvaluator.modes)


def evaluate_job(settings: Settings, job: Job) -> tuple[np.ndarray, np.ndarray, dict[int, Clip], list[Any]]:
    maps = [settings.maps[m] for m in job.maps]
    animated = [job.maps.index(m) for m in job.animated]
    recorder = Recorder(animated, settings.signal)
    observers = [factory() for factory in settings.observers]
    with make_evaluator(job.run, settings.n_agents, settings.view_range, settings.device,
                        settings.prepare_env) as evaluator:
        coverage_over_time, episode_lengths = evaluator.run_episodes(
            maps, settings.episodes, job.mode, settings.max_steps, settings.patience, settings.seed,
            [recorder, StepCounter(), *observers],
        )
    clips = {job.maps[m]: Clip.cut(f, coverage_over_time[m, 0], settings.video_max_frames)
             for m, f in recorder.frames(episode_lengths).items()}
    return coverage_over_time, episode_lengths, clips, [observer.result() for observer in observers]


def animated_maps(maps: list[str], sets: list[str]) -> list[int]:
    first: dict[tuple[str, str], int] = {}
    for m, name in enumerate(maps):
        if map_set(name) in sets:
            first.setdefault((map_set(name), map_family(name)), m)
    return sorted(first.values())


def plan_jobs(runs: list[Path | str], maps: list[str], animated: list[int]) -> list[Job]:
    """Un job par (run, mode, jeu de cartes), quel que soit le device."""
    by_set: dict[str, list[int]] = {}
    for m, name in enumerate(maps):
        by_set.setdefault(map_set(name), []).append(m)
    return [
        Job(run, mode, indices, [m for m in animated if m in indices] if run == runs[0] else [])
        for run in runs
        for mode in modes_of(run)
        for indices in by_set.values()
    ]


def run_jobs(
    settings: Settings, jobs: list[Job], workers: int, memory_fraction: float
) -> tuple[dict[Key, list[tuple[list[int], np.ndarray]]], dict[Key, np.ndarray], dict[ObservationKey, list[Any]]]:
    steps = mp.get_context("forkserver").Value("l", 0)
    threads = max(1, (os.cpu_count() or 1) // workers)
    parts: dict[Key, list[tuple[list[int], np.ndarray]]] = {}
    episode_lengths: dict[Key, np.ndarray] = {}
    observations: dict[ObservationKey, list[Any]] = {}
    evaluated = rendered = n_videos = 0
    with ProcessPool(workers, memory_fraction, init_worker, (steps, threads), preload=[__name__]) as pool, \
            tqdm(unit="step", dynamic_ncols=True) as progress:

        def refresh() -> None:
            progress.n = steps.value
            memory = ", ".join(f"{key} {value / 1e9:.2f} Go" for key, value in pool.estimates.items())
            progress.set_postfix_str(f"{evaluated}/{len(jobs)} évaluations, {rendered}/{n_videos} vidéos, "
                                     f"{len(pool.running)} process, {memory}", refresh=False)
            progress.refresh()

        for job in jobs:
            pool.submit(evaluate_job, settings, job)
        for task, result in pool.results(on_tick=refresh):
            if task.fn is render_video:
                rendered += 1
                continue
            evaluated += 1
            job = task.args[1]
            set_coverage, set_lengths, clips, observed = result
            name = run_label(job.run)
            key = (name, job.mode)
            parts.setdefault(key, []).append((job.maps, set_coverage))
            episode_lengths.setdefault(key, np.zeros((len(settings.maps), settings.episodes), int))[job.maps] = set_lengths
            observations[name, job.mode, map_set(settings.maps[job.maps[0]])] = observed
            for m, clip in clips.items():
                map_name = settings.maps[m]
                pool.submit(render_video, clip, f"{name} — {map_name} ({job.mode})",
                            video_path(settings.out / "animation", map_name, job.mode), settings.fps)
                n_videos += 1
    return parts, episode_lengths, observations


def evaluate_runs(
    settings: Settings, runs: list[Path | str], workers: int, memory_fraction: float, animated: list[int] = []
) -> tuple[dict[Key, np.ndarray], dict[Key, np.ndarray], dict[ObservationKey, list[Any]]]:
    """Joue tous les runs en parallèle. Renvoie la couverture et la longueur des épisodes par (run, mode),
    et le résultat de chaque observateur de settings.observers par (run, mode, jeu de cartes)."""
    jobs = plan_jobs(runs, settings.maps, animated)
    parts, episode_lengths, observations = run_jobs(settings, jobs, max(1, min(workers, len(jobs))), memory_fraction)
    return merge_map_sets(parts, len(settings.maps), settings.episodes), episode_lengths, observations


def merge_map_sets(parts: dict[Key, list[tuple[list[int], np.ndarray]]], n_maps: int, episodes: int) -> dict[Key, np.ndarray]:
    n_steps = max(part.shape[-1] for sets in parts.values() for _, part in sets)
    coverage_over_time = {}
    for key, sets in parts.items():
        coverage_over_time[key] = np.zeros((n_maps, episodes, n_steps))
        for maps, part in sets:
            coverage_over_time[key][maps] = np.pad(part, ((0, 0), (0, 0), (0, n_steps - part.shape[-1])), mode="edge")
    return coverage_over_time
