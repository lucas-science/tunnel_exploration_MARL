"""Passage entre scènes, observations et situations (distances libres puis distance au premier drone, par direction)."""

import numpy as np
import torch

from src.analyses.situations.constants import SITUATIONS, SITUATIONS_WITH_DRONES
from src.tunnel_env import CELL_FEATURES, VIEW_DIRECTIONS

STEPS = {"forward": (-1, 0), "left": (0, -1), "right": (0, 1), "back": (1, 0)}


def grid_situation(grid: tuple[str, ...]) -> tuple[int, ...]:
    """(distances libres forward, left, right, back, puis distance au premier drone dans chaque direction, 0 si aucun)."""
    cells = [row.split() for row in grid]
    center = len(cells) // 2
    free, drones = [], []
    for direction in VIEW_DIRECTIONS:
        dr, dc = STEPS[direction]
        ray = [cells[center + k * dr][center + k * dc] for k in range(1, center + 1)]
        free.append(next((k for k, cell in enumerate(ray) if cell not in ".D"), len(ray)))
        drones.append(next((k + 1 for k, cell in enumerate(ray) if cell == "D"), 0))
    return tuple(free + drones)


def scene_matrices(scenes: list[tuple[str, ...]], pad: int,
                   device: torch.device | str = "cpu") -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Murs (S, H, W), drones par case (S, H, W) et position de A (S, 2), avec une bordure de murs de largeur pad."""
    chars = np.pad(np.array([[row.split() for row in scene] for scene in scenes]),
                   ((0, 0), (pad, pad), (pad, pad)), constant_values="#")
    walls = torch.tensor(chars == "#", device=device)
    counts = torch.tensor(np.isin(chars, ["A", "D"]), dtype=torch.long, device=device)
    positions = torch.tensor(np.argwhere(chars == "A")[:, 1:], device=device)
    return walls, counts, positions


def observed_situations(observation: torch.Tensor, view_range: int) -> torch.Tensor:
    """(..., 8) : distances libres puis distance au premier drone visible, par direction (0 si aucun)."""
    n_features = len(CELL_FEATURES)
    rays = observation[..., : len(VIEW_DIRECTIONS) * view_range * n_features]
    blocked, drone = rays.unflatten(-1, (len(VIEW_DIRECTIONS), view_range, n_features)).unbind(-1)
    seen = drone == 1
    first_drone = (seen.int().argmax(-1) + 1) * seen.any(-1)
    return torch.cat([(blocked == 0).sum(-1), first_drone], -1)


WALL_SITUATIONS = {grid_situation(grid): name for name, grid in SITUATIONS.items()}
DRONE_SITUATIONS = {grid_situation(grid): name for name, grid in SITUATIONS_WITH_DRONES.items()}


def situation_name(situation: tuple[int, ...]) -> str:
    if situation in WALL_SITUATIONS:
        return WALL_SITUATIONS[situation]
    if situation in DRONE_SITUATIONS:
        return DRONE_SITUATIONS[situation]
    n = len(VIEW_DIRECTIONS)
    name = "_".join(f"{d[0]}{free}" for d, free in zip(VIEW_DIRECTIONS, situation[:n], strict=True))
    drones = "".join(f"{d[0]}{k}" for d, k in zip(VIEW_DIRECTIONS, situation[n:], strict=True) if k)
    return f"{name}_D{drones}" if drones else name
