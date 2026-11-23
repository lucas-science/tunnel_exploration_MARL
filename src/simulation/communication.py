from __future__ import annotations

import torch
from torch import nn

from src.simulation.geometry import VIEW_DIRECTIONS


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
    rows, cols = positions[..., 0], positions[..., 1]
    env, agent = torch.arange(n, device=device)[:, None], torch.arange(a, device=device)

    own_cell = torch.zeros(n, a, *walls.shape[1:], dtype=torch.bool, device=device)
    own_cell[env, agent, rows, cols] = True
    free = (~walls[:, None] & ~own_cell)[:, :, None]

    neighbors = positions[:, :, None] + directions
    reach = torch.zeros(n, a, 4, *walls.shape[1:], dtype=torch.bool, device=device)
    reach[
        env[..., None], agent[:, None], torch.arange(4, device=device),
        neighbors[..., 0], neighbors[..., 1],
    ] = True
    reach &= free
    for _ in range(communication_range - 1):
        grown = reach.clone()
        grown[..., 1:, :] |= reach[..., :-1, :]
        grown[..., :-1, :] |= reach[..., 1:, :]
        grown[..., :, 1:] |= reach[..., :, :-1]
        grown[..., :, :-1] |= reach[..., :, 1:]
        reach = grown & free

    absolute = reach[env[..., None], agent[:, None], :, rows[:, None], cols[:, None]]
    relative = (headings[..., None] + turns) % 4
    return absolute.gather(-1, relative[:, :, None].expand(-1, -1, a, -1)).float()


class Communication(nn.Module):
    def __init__(
        self, obs_size: int, communication_range: int, noise: float, device
    ) -> None:
        super().__init__()
        self.speaker = Speaker(obs_size).to(device)
        self.range = communication_range
        self.noise = noise

    def allocate(self, n: int, a: int, obs_size: int, device) -> None:
        d = len(VIEW_DIRECTIONS)
        self.routing = torch.zeros(n, a, a, d, device=device)
        self.messages_received_by_drones = torch.zeros(n, a, d, device=device)
        self.last_observation = torch.zeros(n, a, obs_size, device=device)
        self.prev_observation = torch.zeros_like(self.last_observation)

    def clear(self, idx: torch.Tensor) -> None:
        self.routing = self.routing.clone()
        self.routing[idx] = 0
        received = self.messages_received_by_drones.clone()
        received[idx] = 0
        self.messages_received_by_drones = received

    def restart_from(self, idx: torch.Tensor, observations: torch.Tensor) -> None:
        self.prev_observation = self.prev_observation.clone()
        self.prev_observation[idx] = observations[idx]

    def emit(self, rng: torch.Generator) -> torch.Tensor:
        with torch.no_grad():
            messages = self.speaker(self.last_observation)
        if self.noise > 0:
            noise = torch.randn(messages.shape, generator=rng).to(messages.device)
            messages = (messages + self.noise * noise).clamp(0.0, 1.0)
        return messages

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
        self.routing = signal_routing(
            walls, positions, headings, directions, turns, self.range
        )
        self.messages_received_by_drones = received_signals(self.routing, messages)

    def outputs(self, observation: torch.Tensor) -> dict[str, torch.Tensor]:
        self.last_observation = observation
        return {"prev_observation": self.prev_observation, "routing": self.routing}
