from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from src.simulation.geometry import CELL_FEATURES, DIAGONALS, DIRECTIONS, TURNS, VIEW_DIRECTIONS, relative_steps

if TYPE_CHECKING:
    from src.tunnel_env import TunnelEnv


def rays(
    walls: torch.Tensor,
    positions: torch.Tensor,
    steps: torch.Tensor,
    distances: torch.Tensor,
    counts: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    env = torch.arange(walls.shape[0], device=walls.device)[:, None, None, None]
    cells = positions[:, :, None, None, :] + steps[..., None, :] * distances[:, None]
    rows, cols = cells[..., 0], cells[..., 1]

    blocked = walls[env, rows, cols].to(torch.uint8).cummax(-1).values.bool()
    drones = (counts[env, rows, cols] > 0) & ~blocked
    seen = torch.stack([blocked, drones], dim=-1).flatten(2)
    return seen, cells[:, :, 0, -1], blocked[:, :, 0, -1]


def diagonal_cells(
    walls: torch.Tensor,
    ray_end: torch.Tensor,
    end_blocked: torch.Tensor,
    steps: torch.Tensor,
    counts: torch.Tensor,
) -> torch.Tensor:
    env = torch.arange(walls.shape[0], device=walls.device)[:, None, None]
    cells = ray_end[:, :, None] + steps[:, :, 1:3]
    rows, cols = cells[..., 0], cells[..., 1]
    blocked = walls[env, rows, cols] | end_blocked[..., None]
    drones = (counts[env, rows, cols] > 0) & ~blocked
    return torch.stack([blocked, drones], dim=-1).flatten(2)


def shares_cell(positions: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    env = torch.arange(positions.shape[0], device=positions.device)[:, None]
    return counts[env, positions[..., 0], positions[..., 1]] > 1


def headed_steps(headings: torch.Tensor) -> torch.Tensor:
    device = headings.device
    return relative_steps(DIRECTIONS.to(device), TURNS.to(device), headings)


def observations(
    walls: torch.Tensor,
    positions: torch.Tensor,
    headings: torch.Tensor,
    counts: torch.Tensor,
    view_range: int,
    diagonal_view: bool,
    hot_vector: bool,
) -> torch.Tensor:
    """Observations sans communication : walls (n, H, W), positions (n, a, 2), headings (n, a), counts (n, H, W)."""
    steps = headed_steps(headings)
    distances = torch.arange(1, view_range + 1, device=walls.device)
    seen, ray_end, end_blocked = rays(walls, positions, steps, distances, counts)
    parts = [seen]
    if diagonal_view:
        parts.append(diagonal_cells(walls, ray_end, end_blocked, steps, counts))
    parts.append(shares_cell(positions, counts).unsqueeze(-1))
    if hot_vector:
        n, a = positions.shape[:2]
        parts.append(torch.eye(a, device=walls.device).expand(n, -1, -1))
    return torch.cat([p.float() for p in parts], dim=-1)


def action_masks(
    walls: torch.Tensor, positions: torch.Tensor, headings: torch.Tensor
) -> torch.Tensor:
    steps = headed_steps(headings)
    env = torch.arange(walls.shape[0], device=walls.device)[:, None, None]
    targets = positions[:, :, None] + steps
    free = ~walls[env, targets[..., 0], targets[..., 1]]
    stay = torch.ones_like(free[..., :1])
    return torch.cat([stay, free], dim=-1)


def describe_observation(env: TunnelEnv, obs: torch.Tensor) -> str:
    seen = obs[: env.rays_size].view(
        len(VIEW_DIRECTIONS), env.view_range, len(CELL_FEATURES)
    )
    lines = []
    for direction, ray in zip(VIEW_DIRECTIONS, seen, strict=True):
        blocked, drone = ray.bool().unbind(-1)
        cells = [
            "#" if b else "D" if d else "." for b, d in zip(blocked, drone, strict=True)
        ]
        lines.append(f"{direction:>5}: {''.join(cells)}")
    start = env.rays_size
    if env.diagonal_view:
        diagonals = obs[start : start + env.diagonal_size].view(len(DIAGONALS), -1)
        for name, (blocked, drone) in zip(DIAGONALS, diagonals.bool(), strict=True):
            lines.append(f"{name}: {'#' if blocked else 'D' if drone else '.'}")
        start += env.diagonal_size
    lines.append(f"shares cell: {bool(obs[start])}")
    if env.hot_vector:
        ids = obs[start + 1 : start + 1 + env.n_agents]
        lines.append(f"agent id: {int(ids.argmax())}")
    if env.comm is not None:
        signals = obs[-len(VIEW_DIRECTIONS) :].tolist()
        heard = ", ".join(
            f"{d} {v:.2f}" for d, v in zip(VIEW_DIRECTIONS, signals, strict=True)
        )
        lines.append(f"signal: {heard}")
    return "\n".join(lines)
