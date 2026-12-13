from __future__ import annotations

import multiprocessing as mp
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from src.evaluation.visual.animation import Clip, render_video, video_path
from src.evaluation.evaluators import AlgorithmEvaluator, Evaluator, PolicyEvaluator
from src.evaluation.observers import Observer, Recorder
from src.utils.process_pool import ProcessPool
from src.tunnel_map import map_family, map_set

Key = tuple[str, str]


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
    message_ablation: str = "none"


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
    return f"{run.parents[1].name}/{run.stem}" if run.suffix == ".pt" else run.name


def make_evaluator(run: Path | str, n_agents: int, view_range: int, device: str,
                   message_ablation: str = "none") -> Evaluator:
    if isinstance(run, str):
        return AlgorithmEvaluator(run, n_agents, view_range, device)
    return PolicyEvaluator(run, device, message_ablation)


def modes_of(run: Path | str) -> list[str]:
    return list(AlgorithmEvaluator.modes if isinstance(run, str) else PolicyEvaluator.modes)


def evaluate_job(settings: Settings, job: Job) -> tuple[np.ndarray, np.ndarray, dict[int, Clip]]:
    maps = [settings.maps[m] for m in job.maps]
    animated = [job.maps.index(m) for m in job.animated]
    recorder = Recorder(animated, settings.signal)
    with make_evaluator(job.run, settings.n_agents, settings.view_range, settings.device,
                        settings.message_ablation) as evaluator:
        coverage_over_time, episode_lengths = evaluator.run_episodes(
            maps, settings.episodes, job.mode, settings.max_steps, settings.patience, settings.seed,
            [recorder, StepCounter()],
        )
    clips = {job.maps[m]: Clip.cut(f, coverage_over_time[m, 0], settings.video_max_frames)
             for m, f in recorder.frames(episode_lengths).items()}
    return coverage_over_time, episode_lengths, clips


def animated_maps(maps: list[str], sets: list[str]) -> list[int]:
    first: dict[tuple[str, str], int] = {}
    for m, name in enumerate(maps):
        if map_set(name) in sets:
            first.setdefault((map_set(name), map_family(name)), m)
    return sorted(first.values())


def plan_jobs(runs: list[Path | str], maps: list[str], animated: list[int], workers: int, split: bool = True) -> list[Job]:
    pairs = [(run, mode) for run in runs for mode in modes_of(run)]
    by_set: dict[str, list[int]] = {}
    for m, name in enumerate(maps):
        by_set.setdefault(map_set(name), []).append(m)
    n_chunks = -(-2 * workers // (len(pairs) * len(by_set))) if split else 1
    chunks = [indices[k::n_chunks] for indices in by_set.values() for k in range(min(n_chunks, len(indices)))]
    return [
        Job(run, mode, chunk, [m for m in animated if m in chunk] if run == runs[0] else [])
        for run, mode in pairs
        for chunk in chunks
    ]


def run_jobs(
    settings: Settings, jobs: list[Job], workers: int, memory_fraction: float
) -> tuple[dict[Key, list[tuple[list[int], np.ndarray]]], dict[Key, np.ndarray]]:
    steps = mp.get_context("forkserver").Value("l", 0)
    threads = max(1, (os.cpu_count() or 1) // workers)
    parts: dict[Key, list[tuple[list[int], np.ndarray]]] = {}
    episode_lengths: dict[Key, np.ndarray] = {}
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
            chunk_coverage, chunk_lengths, clips = result
            name = run_label(job.run)
            key = (name, job.mode)
            parts.setdefault(key, []).append((job.maps, chunk_coverage))
            episode_lengths.setdefault(key, np.zeros((len(settings.maps), settings.episodes), int))[job.maps] = chunk_lengths
            for m, clip in clips.items():
                map_name = settings.maps[m]
                pool.submit(render_video, clip, f"{name} — {map_name} ({job.mode})",
                            video_path(settings.out / "animation", map_name, job.mode), settings.fps)
                n_videos += 1
    return parts, episode_lengths


def merge_chunks(parts: dict[Key, list[tuple[list[int], np.ndarray]]], n_maps: int, episodes: int) -> dict[Key, np.ndarray]:
    n_steps = max(chunk.shape[-1] for chunks in parts.values() for _, chunk in chunks)
    coverage_over_time = {}
    for key, chunks in parts.items():
        coverage_over_time[key] = np.zeros((n_maps, episodes, n_steps))
        for maps, chunk in chunks:
            coverage_over_time[key][maps] = np.pad(chunk, ((0, 0), (0, 0), (0, n_steps - chunk.shape[-1])), mode="edge")
    return coverage_over_time
