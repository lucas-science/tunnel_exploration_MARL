from __future__ import annotations

import torch


def resolve_moves(
    walls: torch.Tensor,
    positions: torch.Tensor,
    headings: torch.Tensor,
    actions: torch.Tensor,
    directions: torch.Tensor,
    turns: torch.Tensor,
    rng: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    n, a = actions.shape
    env = torch.arange(n, device=positions.device)[:, None]
    wants_to_move = actions > 0
    direction = (headings + turns[(actions - 1).clamp(min=0)]) % 4
    step = torch.where(wants_to_move[..., None], directions[direction], 0)
    target = positions + step

    is_hiting_wall = walls[env, target[..., 0], target[..., 1]]
    can_move = wants_to_move & ~is_hiting_wall

    is_other_drone = ~torch.eye(a, dtype=torch.bool, device=positions.device)
    targets_cell_of = (target[:, :, None] == positions[:, None]).all(-1)
    targeted_by = targets_cell_of.transpose(1, 2)
    is_swapping = (targets_cell_of & targeted_by & is_other_drone).any(-1)
    can_move &= ~is_swapping

    priority = torch.rand(n, a, generator=rng).to(positions.device)
    other_has_priority = priority[:, None, :] > priority[:, :, None]

    for _ in range(a):
        final_cell = torch.where(can_move[..., None], target, positions)
        same_final_cell = (final_cell[:, :, None] == final_cell[:, None]).all(-1)
        other_wins = ~can_move[:, None, :] | other_has_priority
        is_cell_taken = (same_final_cell & is_other_drone & other_wins).any(-1)
        can_move &= ~is_cell_taken

    positions = torch.where(can_move[..., None], target, positions)
    headings = torch.where(can_move, direction, headings)
    return positions, headings
