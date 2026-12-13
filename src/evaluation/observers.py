from __future__ import annotations

import numpy as np
import torch
from tensordict import TensorDictBase

from src.evaluation.visual.animation import Frame
from src.simulation.communication import signal_reach
from src.tunnel_env import TunnelEnv
from src.tunnel_map import TunnelMap


class Observer:
    """Suit les épisodes de run_episodes. L'env i du batch est l'épisode alive[i] // n_maps de la carte alive[i] % n_maps."""

    def start(self, env: TunnelEnv, tunnel_maps: list[TunnelMap], td: TensorDictBase) -> None:
        pass

    def step(self, env: TunnelEnv, td: TensorDictBase, alive: torch.Tensor, active: torch.Tensor) -> None:
        pass

    def flush(self) -> None:
        pass

    def keep(self, alive: torch.Tensor) -> None:
        pass

    def result(self):
        """Ce que l'observateur renvoie du worker au process principal, à la fin du job."""
        return None


class Recorder(Observer):
    def __init__(self, animated: list[int], show_signal: bool = True) -> None:
        self.animated = animated
        self.show_signal = show_signal
        self.slot = {m: m for m in animated}
        self.pending: list[tuple[torch.Tensor, ...]] = []
        self.stored: dict[int, list[Frame]] = {m: [] for m in animated}

    def start(self, env: TunnelEnv, tunnel_maps: list[TunnelMap], td: TensorDictBase) -> None:
        self.show_signal = self.show_signal and env.comm is not None
        self.pad = env.view_range
        self.shapes = {m: tunnel_maps[m % len(tunnel_maps)].shape for m in self.animated}
        self.walls = {m: env.walls[m][self.crop(m)].cpu().numpy() for m in self.animated}
        self.capture(env)

    def step(self, env: TunnelEnv, td: TensorDictBase, alive: torch.Tensor, active: torch.Tensor) -> None:
        self.capture(env)

    def crop(self, m: int) -> tuple[slice, slice]:
        h, w = self.shapes[m]
        return slice(self.pad, self.pad + h), slice(self.pad, self.pad + w)

    def capture(self, env: TunnelEnv) -> None:
        if not self.slot:
            return
        idx = torch.tensor(list(self.slot.values()), device=env.device)
        positions = env.positions[idx]
        frame = [env.explored[idx], positions - self.pad]
        if self.show_signal:
            frame += [env.comm.messages[idx], signal_reach(env.walls[idx], positions, env.directions, env.comm.range)]
        self.pending.append(tuple(frame))

    def flush(self) -> None:
        if not self.pending:
            return
        batches = [torch.stack(parts).cpu().numpy() for parts in zip(*self.pending)]
        self.pending = []
        for k, m in enumerate(self.slot):
            rows, cols = self.crop(m)
            for step in range(batches[0].shape[0]):
                signal = (batches[2][step, k], batches[3][step, k][:, rows, cols]) if self.show_signal else None
                self.stored[m].append((self.walls[m], batches[0][step, k][rows, cols], batches[1][step, k], signal))

    def keep(self, alive: torch.Tensor) -> None:
        position = {int(e): i for i, e in enumerate(alive.tolist())}
        self.slot = {m: position[m] for m in self.slot if m in position}

    def frames(self, episode_lengths: np.ndarray) -> dict[int, list[Frame]]:
        n_maps = len(episode_lengths)
        return {m: f[: int(episode_lengths[m % n_maps, m // n_maps]) + 1] for m, f in self.stored.items()}
