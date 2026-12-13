from __future__ import annotations

import torch
from torch import nn

from src.simulation.geometry import VIEW_DIRECTIONS

ABLATIONS = ("none", "shuffle", "constant", "zero")


class Speaker(nn.Module):
    def __init__(self, obs_size: int, hidden: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_size, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
            nn.Sigmoid(),
        )

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        return self.net(observation).squeeze(-1)


def received_signals(routing: torch.Tensor, messages: torch.Tensor) -> torch.Tensor:
    return (routing * messages[..., None, :, None]).amax(-2)


def ablate(messages: torch.Tensor, ablation: str, rng: torch.Generator) -> torch.Tensor:
    if ablation == "shuffle":
        order = torch.randperm(messages.numel(), generator=rng).to(messages.device)
        return messages.flatten()[order].view_as(messages)
    if ablation == "constant":
        return messages.mean().expand_as(messages).clone()
    if ablation == "zero":
        return torch.zeros_like(messages)
    return messages


def _spread(reach: torch.Tensor, free: torch.Tensor, steps: int) -> torch.Tensor:
    for _ in range(steps):
        grown = reach.clone()
        grown[..., 1:, :] |= reach[..., :-1, :]
        grown[..., :-1, :] |= reach[..., 1:, :]
        grown[..., :, 1:] |= reach[..., :, :-1]
        grown[..., :, :-1] |= reach[..., :, 1:]
        reach = grown & free
    return reach


def _distances(reach: torch.Tensor, free: torch.Tensor, steps: int) -> torch.Tensor:
    distance = torch.where(reach, 1.0, torch.inf)
    for step in range(steps):
        grown = _spread(reach, free, 1)
        distance = torch.where(grown & ~reach, step + 2.0, distance)
        reach = grown
    return distance


def _own_cells(walls: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    n, a = positions.shape[:2]
    own_cell = torch.zeros(n, a, *walls.shape[1:], dtype=torch.bool, device=walls.device)
    env, agent = torch.arange(n, device=walls.device)[:, None], torch.arange(a, device=walls.device)
    own_cell[env, agent, positions[..., 0], positions[..., 1]] = True
    return own_cell


def signal_reach(
    walls: torch.Tensor, positions: torch.Tensor, directions: torch.Tensor, communication_range: int
) -> torch.Tensor:
    n, a = positions.shape[:2]
    device = walls.device
    env, agent = torch.arange(n, device=device)[:, None], torch.arange(a, device=device)
    free = ~walls[:, None] & ~_own_cells(walls, positions)
    neighbors = positions[:, :, None] + directions
    reach = torch.zeros(n, a, *walls.shape[1:], dtype=torch.bool, device=device)
    reach[env[..., None], agent[:, None], neighbors[..., 0], neighbors[..., 1]] = True
    return _spread(reach & free, free, communication_range - 1)


def signal_routing(
    walls: torch.Tensor,
    positions: torch.Tensor,
    headings: torch.Tensor,
    directions: torch.Tensor,
    turns: torch.Tensor,
    communication_range: int,
) -> torch.Tensor:
    n, a = headings.shape
    device = walls.device
    r = communication_range
    size = 2 * r + 1
    env = torch.arange(n, device=device)
    padded = torch.nn.functional.pad(walls, (r, r, r, r), value=True)
    window = torch.arange(size, device=device)
    rows = positions[..., 0, None, None] + window[:, None]
    cols = positions[..., 1, None, None] + window
    free = ~padded[env[:, None, None, None], rows, cols]
    free[:, :, r, r] = False
    free = free[:, :, None]

    neighbors = r + directions
    reach = torch.zeros(n, a, 4, size, size, dtype=torch.bool, device=device)
    reach[:, :, torch.arange(4, device=device), neighbors[:, 0], neighbors[:, 1]] = True
    distance = _distances(reach & free, free, r - 1)

    offset = positions[:, None] - positions[:, :, None] + r
    inside = ((offset >= 0) & (offset < size)).all(-1)
    offset = offset.clamp(0, size - 1)
    agent = torch.arange(a, device=device)
    absolute = distance[
        env[:, None, None], agent[:, None], :, offset[..., 0], offset[..., 1]
    ].masked_fill(~inside[..., None], torch.inf)
    relative = (headings[..., None] + turns) % 4
    distance = absolute.gather(-1, relative[:, :, None].expand(-1, -1, a, -1))
    nearest = distance == distance.amin(-2, keepdim=True)
    return (nearest & distance.isfinite()).float()


class Communication(nn.Module):
    def __init__(
        self, obs_size: int, communication_range: int, noise: float, device
    ) -> None:
        super().__init__()
        self.speaker = Speaker(obs_size).to(device)
        self.range = communication_range
        self.noise = noise
        self.ablation = "none"
        self.ablation_rng = torch.Generator()

    def allocate(self, n: int, a: int, obs_size: int, device) -> None:
        d = len(VIEW_DIRECTIONS)
        self.routing = torch.zeros(n, a, a, d, device=device)
        self.messages_received_by_drones = torch.zeros(n, a, d, device=device)
        self.messages = torch.zeros(n, a, device=device)
        self.last_observation = torch.zeros(n, a, obs_size, device=device)
        self.prev_observation = torch.zeros_like(self.last_observation)

    def keep(self, idx: torch.Tensor) -> None:
        for name in ("routing", "messages_received_by_drones", "messages", "last_observation", "prev_observation"):
            setattr(self, name, getattr(self, name)[idx])

    def clear(self, idx: torch.Tensor) -> None:
        self.routing = self.routing.clone()
        self.routing[idx] = 0
        received = self.messages_received_by_drones.clone()
        received[idx] = 0
        self.messages_received_by_drones = received
        self.messages = self.messages.clone()
        self.messages[idx] = 0

    def restart_from(self, idx: torch.Tensor, observations: torch.Tensor) -> None:
        self.prev_observation = self.prev_observation.clone()
        self.prev_observation[idx] = observations[idx]

    def emit(self, rng: torch.Generator) -> torch.Tensor:
        with torch.no_grad():
            messages = self.speaker(self.last_observation)
        if self.noise > 0:
            noise = torch.randn(messages.shape, generator=rng).to(messages.device)
            messages = (messages + self.noise * noise).clamp(0.0, 1.0)
        return ablate(messages, self.ablation, self.ablation_rng)

    def propagate(
        self,
        messages: torch.Tensor,
        walls: torch.Tensor,
        positions: torch.Tensor,
        headings: torch.Tensor,
        directions: torch.Tensor,
        turns: torch.Tensor,
    ) -> None:
        self.prev_observation = self.last_observation
        self.messages = messages
        self.routing = signal_routing(
            walls, positions, headings, directions, turns, self.range
        )
        self.messages_received_by_drones = received_signals(self.routing, messages)

    def outputs(self, observation: torch.Tensor) -> dict[str, torch.Tensor]:
        self.last_observation = observation
        return {"prev_observation": self.prev_observation, "routing": self.routing}
