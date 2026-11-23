from __future__ import annotations

import torch

HEADINGS = ("up", "right", "down", "left")
DIRECTIONS = torch.tensor([[-1, 0], [0, 1], [1, 0], [0, -1]])
ACTIONS = ("stay", "forward", "left", "right", "back")
TURNS = torch.tensor([0, 3, 1, 2])
VIEW_DIRECTIONS = ACTIONS[1:]
DIAGONALS = ("forward-left", "forward-right")
CELL_FEATURES = ("blocked", "drone")


def relative_steps(
    directions: torch.Tensor, turns: torch.Tensor, headings: torch.Tensor
) -> torch.Tensor:
    return directions[(headings[..., None] + turns) % 4]


def drone_counts(positions: torch.Tensor, height: int, width: int) -> torch.Tensor:
    n = positions.shape[0]
    rows, cols = positions[..., 0], positions[..., 1]
    counts = torch.zeros(n, height * width, dtype=torch.long, device=positions.device)
    counts.scatter_add_(1, rows * width + cols, torch.ones_like(rows))
    return counts.view(n, height, width)
