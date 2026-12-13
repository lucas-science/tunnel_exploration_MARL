from __future__ import annotations

import sys
import tempfile
import types
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import torch
from benchmarl.experiment import Experiment
from tensordict import TensorDictBase
from torchrl.envs.utils import ExplorationType, set_exploration_type, step_mdp

from src import benchmarl_task
from src.algo import ALGORITHMS
from src.evaluation.observers import Observer
from src.tunnel_env import GROUP, TunnelEnv
from src.tunnel_map import TunnelMap

sys.modules["multi_agent_RL"] = types.ModuleType("multi_agent_RL")
sys.modules["multi_agent_RL.benchmarl_task"] = benchmarl_task
sys.modules["benchmarl_task"] = benchmarl_task

Actor = Callable[[TensorDictBase], TensorDictBase]
BEST_CHECKPOINT = "best.txt"


class Evaluator:
    modes: dict[str, ExplorationType]
    config: dict
    device: str = "cpu"
    message_ablation: str = "none"

    def __enter__(self) -> Evaluator:
        return self

    def __exit__(self, *_) -> None:
        pass

    def actor(self, env: TunnelEnv, seed: int) -> Actor:
        raise NotImplementedError

    def keep(self, idx: torch.Tensor) -> None:
        pass

    def make_env(self, tunnel_maps: list[TunnelMap], episodes: int, max_steps: int) -> TunnelEnv:
        env = TunnelEnv(
            tunnel_maps,
            num_envs=len(tunnel_maps) * episodes,
            n_agents=self.config["n_agents"],
            view_range=self.config["view_range"],
            max_steps=max_steps,
            hot_vector=self.config.get("hot_vector", False),
            diagonal_view=self.config.get("diagonal_view", False),
            communication=self.config.get("communication", False),
            communication_range=self.config.get("communication_range", 6),
            device=self.device,
        )
        env.fixed_maps = True
        env.map_diameters.fill_(max_steps + 1)
        return env

    def run_episodes(
        self,
        maps: list[str],
        episodes: int,
        mode: str,
        max_steps: int,
        patience: float,
        seed: int,
        observers: Sequence[Observer] = (),
        check_every: int = 16,
    ) -> tuple[np.ndarray, np.ndarray]:
        tunnel_maps = [TunnelMap.from_name(name) for name in maps]
        env = self.make_env(tunnel_maps, episodes, max_steps)
        env.set_seed(seed)
        torch.manual_seed(seed)
        if self.message_ablation != "none":
            if env.comm is None:
                raise ValueError("--message-ablation demande un run entraîné avec communication")
            env.comm.ablation = self.message_ablation
            env.comm.ablation_rng.manual_seed(seed)
        device = env.device
        n = env.num_envs
        diameters = torch.tensor([m.diameter for m in tunnel_maps], dtype=torch.float)
        limit = (patience * diameters[torch.arange(n) % len(maps)]).to(device)

        coverage_over_time = torch.zeros(n, max_steps + 1, device=device)
        episode_lengths = torch.full((n,), max_steps, device=device)
        alive = torch.arange(n, device=device)
        active = torch.ones(n, dtype=torch.bool, device=device)
        stalled = torch.zeros(n, device=device)

        with torch.no_grad(), set_exploration_type(self.modes[mode]):
            td = env.reset()
            actor = self.actor(env, seed)
            previous = env.coverage()
            coverage_over_time[:, 0] = previous
            for observer in observers:
                observer.start(env, tunnel_maps, td)
            for t in range(1, max_steps + 1):
                stepped = env.step(actor(td))
                for observer in observers:
                    observer.step(env, stepped, alive, active)
                td = step_mdp(stepped)
                current = env.coverage()
                stalled = torch.where(current > previous, 0, stalled + 1)
                coverage_over_time[alive, t] = current
                ended = active & ((current >= 1) | (stalled >= limit))
                episode_lengths[alive] = torch.where(ended, t, episode_lengths[alive])
                active &= ~ended
                previous = current
                if t % check_every and t < max_steps:
                    continue
                for observer in observers:
                    observer.flush()
                keep = active.nonzero().squeeze(-1)
                if len(keep) == 0:
                    break
                if len(keep) < len(alive):
                    env.keep(keep)
                    self.keep(keep)
                    td = td[keep]
                    alive, active, stalled, previous, limit = (
                        x[keep] for x in (alive, active, stalled, previous, limit)
                    )
                    for observer in observers:
                        observer.keep(alive)

        episode_lengths = episode_lengths.long().cpu()
        steps = torch.arange(int(episode_lengths.max()) + 1)
        coverage_over_time = coverage_over_time.cpu().gather(1, torch.minimum(steps, episode_lengths[:, None]))
        return (
            coverage_over_time.view(episodes, len(maps), -1).transpose(0, 1).numpy(),
            episode_lengths.view(episodes, len(maps)).T.numpy(),
        )


class PolicyEvaluator(Evaluator):
    modes = {"greedy": ExplorationType.DETERMINISTIC, "stochastic": ExplorationType.RANDOM}

    def __init__(self, run_path: Path, device: str = "cpu", message_ablation: str = "none") -> None:
        self.device = device
        self.message_ablation = message_ablation
        checkpoint = run_path if run_path.suffix == ".pt" else self.checkpoint(run_path)
        self._tmp = tempfile.TemporaryDirectory()
        self.experiment = Experiment.reload_from_file(
            str(checkpoint),
            experiment_patch={
                "save_folder": self._tmp.name,
                "loggers": [],
                "create_json": False,
                "evaluation_episodes": 1,
                "train_device": device,
                "sampling_device": device,
                "buffer_device": "cpu",
                "restore_map_location": device,
            },
        )
        self.config = self.experiment.task.config

    def __exit__(self, *_) -> None:
        self._tmp.cleanup()

    @staticmethod
    def checkpoints(run: Path) -> list[Path]:
        checkpoints = sorted(run.glob("checkpoints/checkpoint_*.pt"), key=lambda p: int(p.stem.split("_")[-1]))
        if not checkpoints:
            raise FileNotFoundError(f"Aucun checkpoint dans {run / 'checkpoints'}")
        return checkpoints

    @classmethod
    def checkpoint(cls, run: Path) -> Path:
        best = run / "checkpoints" / BEST_CHECKPOINT
        if best.is_file():
            return run / "checkpoints" / best.read_text().strip()
        return cls.checkpoints(run)[-1]

    def make_env(self, tunnel_maps: list[TunnelMap], episodes: int, max_steps: int) -> TunnelEnv:
        env = super().make_env(tunnel_maps, episodes, max_steps)
        speaker = benchmarl_task.find_speaker(self.experiment)
        if speaker is not None:
            env.comm.speaker.load_state_dict(speaker.speaker.state_dict())
        return env

    def actor(self, env: TunnelEnv, seed: int) -> Actor:
        return self.experiment.policy


class AlgorithmEvaluator(Evaluator):
    modes = {"baseline": ExplorationType.DETERMINISTIC}

    def __init__(self, name: str, n_agents: int, view_range: int, device: str = "cpu") -> None:
        self.name = name
        self.device = device
        self.config = {"n_agents": n_agents, "view_range": view_range}

    def actor(self, env: TunnelEnv, seed: int) -> Actor:
        self.algorithm = ALGORITHMS[self.name](env, seed)
        self.algorithm.start()
        return lambda td: td.set((GROUP, "action"), self.algorithm.act(td))

    def keep(self, idx: torch.Tensor) -> None:
        self.algorithm.keep(idx)
