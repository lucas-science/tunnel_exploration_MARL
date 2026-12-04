from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
import numpy.typing as npt
import torch
from tensordict import TensorDict, TensorDictBase
from torchrl.data import Bounded, Categorical, Composite, TensorSpec, Unbounded
from torchrl.data.utils import DEVICE_TYPING
from torchrl.envs import EnvBase

from src.simulation import perception, rendering
from src.simulation.communication import Communication
from src.simulation.geometry import (
    ACTIONS,
    CELL_FEATURES,
    DIAGONALS,
    DIRECTIONS,
    HEADINGS,
    TURNS,
    VIEW_DIRECTIONS,
    drone_counts,
    relative_steps,
)
from src.simulation.movement import resolve_moves
from src.tunnel_map import TunnelMap

__all__ = [
    "ACTIONS",
    "CELL_FEATURES",
    "DIAGONALS",
    "DIRECTIONS",
    "GROUP",
    "HEADINGS",
    "TURNS",
    "VIEW_DIRECTIONS",
    "TunnelEnv",
]

GROUP = "drone"


class TunnelEnv(EnvBase):
    """Environnement vectorisé, n épisodes joués en parallèle, a drones par épisode.

    **Dimensions**

    - `num_envs` (n) : nombre d'épisodes en parallèle, diminue quand `keep` retire des épisodes
    - `n_agents` (a) : nombre de drones par épisode
    - `n_actions` : nombre d'actions possibles (`ACTIONS`)

    **État de chaque épisode** (H, W = taille de la plus grande carte, marge de murs comprise)

    - `positions` (n, a, 2) : (ligne, colonne) de chaque drone, marge comprise
    - `headings` (n, a) : cap de chaque drone, indice dans `HEADINGS`
    - `walls` (n, H, W) : True sur un mur
    - `explored` (n, H, W) : True sur une case déjà visitée
    - `map_ids` (n,) : indice de la carte jouée
    - `n_reachable` (n,) : nombre de cases atteignables depuis le départ
    - `n_steps` (n,) : nombre de pas joués
    - `steps_without_discovery` (n,) : nombre de pas depuis la dernière case découverte
    - `patience` (n,) : valeur de `steps_without_discovery` qui tronque l'épisode

    **Autres attributs**

    - `view_range` : portée des rayons, et largeur de la marge de murs
    - `max_steps` : nombre de pas maximal d'un épisode
    - `comm` : canal de communication, None s'il est désactivé
    """

    def __init__(
        self,
        maps: TunnelMap | Sequence[TunnelMap],
        num_envs: int = 1,
        n_agents: int = 4,
        view_range: int = 3,
        max_steps: int = 500,
        step_penalty: float = 0.01,
        reward_mode: Literal["grouped", "mixed"] = "grouped",
        reward_alpha: float = 0.5,
        seed: int | None = None,
        device: DEVICE_TYPING = "cpu",
        hot_vector: bool = False,
        global_state: bool = False,
        communication: bool = False,
        communication_range: int = 6,
        message_noise: float = 0.0,
        diagonal_view: bool = False,
    ) -> None:
        if view_range < 1:
            raise ValueError("view_range must be >= 1")
        super().__init__(batch_size=torch.Size([num_envs]), device=device)
        self.num_envs = num_envs
        self.n_agents = n_agents
        self.n_actions = len(ACTIONS)
        self.view_range = view_range
        self.max_steps = max_steps
        self.step_penalty = step_penalty
        self.reward_mode = reward_mode
        self.reward_alpha = reward_alpha
        self.agent_names = [i for i in range(n_agents)]
        self.hot_vector = hot_vector
        self.fixed_maps = False
        self.global_state = global_state
        self.diagonal_view = diagonal_view
        self.rays_size = len(VIEW_DIRECTIONS) * view_range * len(CELL_FEATURES)
        self.diagonal_size = len(DIAGONALS) * len(CELL_FEATURES) if diagonal_view else 0
        self.obs_size = (
            self.rays_size
            + self.diagonal_size
            + 1
            + (n_agents if hot_vector else 0)
            + (len(VIEW_DIRECTIONS) if communication else 0)
        )
        self.comm = (
            Communication(self.obs_size, communication_range, message_noise, device)
            if communication
            else None
        )

        self.set_maps(maps)
        self._make_specs()
        self.rng = torch.Generator()
        if seed is not None:
            self.set_seed(seed)

    def set_maps(self, maps: TunnelMap | Sequence[TunnelMap]) -> None:
        maps = [maps] if isinstance(maps, TunnelMap) else list(maps)
        pad = self.view_range
        height = max(m.shape[0] for m in maps) + 2 * pad
        width = max(m.shape[1] for m in maps) + 2 * pad

        walls = torch.ones(len(maps), height, width, dtype=torch.bool)
        for k, m in enumerate(maps):
            h, w = m.shape
            walls[k, pad : pad + h, pad : pad + w] = torch.from_numpy(m.walls == 1)

        self.map_shapes = [m.shape for m in maps]
        self.map_walls = walls.to(self.device)
        self.map_starts = torch.tensor(
            [[m.start[0] + pad, m.start[1] + pad] for m in maps], device=self.device
        )
        self.map_n_reachable = torch.tensor(
            [m.n_reachable for m in maps], device=self.device
        )
        self.map_diameters = torch.tensor(
            [m.diameter for m in maps], device=self.device
        )
        self._init_state()

    def _init_state(self) -> None:
        n, a, device = self.num_envs, self.n_agents, self.device
        _, height, width = self.map_walls.shape
        self.env_index = torch.arange(n, device=device)
        self.map_ids = torch.zeros(n, dtype=torch.long, device=device)
        self.walls = torch.ones(n, height, width, dtype=torch.bool, device=device)
        self.explored = torch.zeros_like(self.walls)
        self.n_reachable = torch.ones(n, dtype=torch.long, device=device)
        self.positions = torch.zeros(n, a, 2, dtype=torch.long, device=device)
        self.headings = torch.zeros(n, a, dtype=torch.long, device=device)
        self.n_steps = torch.zeros(n, dtype=torch.long, device=device)
        self.patience = torch.ones(n, dtype=torch.long, device=device)
        self.steps_without_discovery = torch.zeros_like(self.n_steps)
        self.directions = DIRECTIONS.to(device)
        self.turns = TURNS.to(device)
        self.distances = torch.arange(1, self.view_range + 1, device=device)
        self.agent_ids = torch.eye(a, dtype=torch.bool, device=device)
        if self.comm is not None:
            self.comm.allocate(n, a, self.obs_size, device)

    def keep(self, idx: torch.Tensor) -> None:
        for name in (
            "map_ids", "walls", "explored", "n_reachable", "positions", "headings",
            "n_steps", "patience", "steps_without_discovery",
        ):
            setattr(self, name, getattr(self, name)[idx])
        if self.comm is not None:
            self.comm.keep(idx)
        self.num_envs = len(idx)
        self.env_index = torch.arange(self.num_envs, device=self.device)
        locked = self.is_spec_locked
        self.set_spec_lock_(False)
        batch = torch.Size([self.num_envs])
        self.__dict__["_batch_size"] = batch
        self.__dict__["_output_spec"] = Composite(shape=batch, device=self.device)
        self.__dict__["_input_spec"] = Composite(shape=batch, device=self.device)
        self._make_specs()
        self.set_spec_lock_(locked)

    def _per_agent(self, key: str, spec: TensorSpec) -> Composite:
        n, a = self.num_envs, self.n_agents
        return Composite({GROUP: Composite({key: spec}, shape=(n, a))}, shape=(n,))

    def _make_specs(self) -> None:
        n, a, dev = self.num_envs, self.n_agents, self.device
        per_agent = torch.Size([n, a])
        self.observation_spec = self._per_agent(
            "observation",
            Bounded(0.0, 1.0, shape=per_agent + (self.obs_size,), device=dev),
        )
        self.observation_spec[GROUP]["info"] = Composite(
            {"coverage": Unbounded(shape=per_agent, device=dev)}, shape=per_agent
        )
        self.observation_spec[GROUP]["action_mask"] = Categorical(
            2, shape=per_agent + (self.n_actions,), dtype=torch.bool, device=dev
        )
        if self.comm is not None:
            obs_spec = self.observation_spec[GROUP, "observation"]
            self.observation_spec[GROUP]["prev_observation"] = obs_spec.clone()
            self.observation_spec[GROUP]["routing"] = Bounded(
                0.0, 1.0, shape=per_agent + (a, len(VIEW_DIRECTIONS)), device=dev
            )
        if self.global_state:
            self.state_shape = (*self.map_walls.shape[1:], 3)
            self.observation_spec["state"] = Categorical(
                2, shape=(n, *self.state_shape), dtype=torch.bool, device=dev
            )
        self.action_spec = self._per_agent(
            "action", Categorical(self.n_actions, shape=per_agent, device=dev)
        )
        self.reward_spec = self._per_agent(
            "reward", Unbounded(shape=per_agent + (1,), device=dev)
        )
        flag = Categorical(2, shape=torch.Size([n, 1]), dtype=torch.bool, device=dev)
        self.done_spec = Composite(
            {key: flag.clone() for key in ("done", "terminated", "truncated")},
            shape=(n,),
        )

    def _set_seed(self, seed: int | None) -> None:
        if seed is not None:
            self.rng.manual_seed(seed)

    def _reset(self, tensordict: TensorDictBase | None = None, **kwargs) -> TensorDict:
        if tensordict is not None and "_reset" in tensordict:
            to_reset = tensordict.get("_reset").view(-1)
        else:
            to_reset = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        idx = to_reset.nonzero().squeeze(-1)
        self._reset_envs(idx)
        if self.comm is not None:
            self.comm.restart_from(idx, self._observations())

        not_done = torch.zeros(self.num_envs, 1, dtype=torch.bool, device=self.device)
        out = self._observation_output()
        out.update({"done": not_done, "terminated": not_done, "truncated": not_done})
        return out

    def _reset_envs(self, idx: torch.Tensor) -> None:
        if not len(idx):
            return
        if self.fixed_maps:
            map_ids = idx % len(self.map_walls)
        else:
            map_ids = torch.randint(
                len(self.map_walls), (len(idx),), generator=self.rng
            ).to(self.device)
        starts = self.map_starts[map_ids]
        self.map_ids[idx] = map_ids
        self.walls[idx] = self.map_walls[map_ids]
        self.n_reachable[idx] = self.map_n_reachable[map_ids]
        self.positions[idx] = starts[:, None, :].expand(-1, self.n_agents, -1)
        self.headings[idx] = torch.randint(
            len(HEADINGS), (len(idx), self.n_agents), generator=self.rng
        ).to(self.device)
        self.explored[idx] = False
        self.explored[idx, starts[:, 0], starts[:, 1]] = True
        self.n_steps[idx] = 0
        self.patience[idx] = self.map_diameters[map_ids]
        self.steps_without_discovery[idx] = 0
        if self.comm is not None:
            self.comm.clear(idx)

    def _step(self, tensordict: TensorDictBase) -> TensorDict:
        actions = tensordict.get((GROUP, "action")).long()
        if self.comm is not None:
            messages = self.comm.emit(self.rng)
        new_cells = self._move_agents(actions)
        if self.comm is not None:
            self.comm.propagate(
                messages, self.walls, self.positions, self.headings,
                self.directions, self.turns,
            )
        rewards = self._rewards(new_cells)
        self.n_steps += 1
        discovered = new_cells.sum(-1) > 0
        self.steps_without_discovery = torch.where(
            discovered, 0, self.steps_without_discovery + 1
        )

        terminated = self.is_fully_explored().unsqueeze(-1)
        out_of_time = self.n_steps >= self.max_steps
        stalled = self.steps_without_discovery >= self.patience
        truncated = (out_of_time | stalled).unsqueeze(-1)
        out = self._observation_output()
        out.set((GROUP, "reward"), rewards.unsqueeze(-1))
        out.update(
            {
                "done": terminated | truncated,
                "terminated": terminated,
                "truncated": truncated,
            }
        )
        return out

    def _move_agents(self, actions: torch.Tensor) -> torch.Tensor:
        self.positions, self.headings = resolve_moves(
            self.walls, self.positions, self.headings, actions,
            self.directions, self.turns, self.rng,
        )
        env = self.env_index[:, None]
        rows, cols = self.positions[..., 0], self.positions[..., 1]
        new_cells = (~self.explored[env, rows, cols]).float()
        self.explored[env, rows, cols] = True
        return new_cells

    def _rewards(self, new_cells: torch.Tensor) -> torch.Tensor:
        team_new_cells = new_cells.sum(-1, keepdim=True)
        if self.reward_mode == "mixed":
            alpha = self.reward_alpha
            rewards = alpha * new_cells + (1 - alpha) * team_new_cells
        else:
            rewards = team_new_cells.expand(-1, self.n_agents)
        return rewards - self.step_penalty

    def is_fully_explored(self) -> torch.Tensor:
        unexplored_tunnels = ~self.walls & ~self.explored
        return ~unexplored_tunnels.flatten(1).any(-1)

    def coverage(self) -> torch.Tensor:
        explored_tunnels = (~self.walls & self.explored).flatten(1).sum(-1)
        return (explored_tunnels / self.n_reachable).clamp(max=1)

    def _drone_counts(self) -> torch.Tensor:
        return drone_counts(self.positions, *self.walls.shape[1:])

    def _relative_steps(self) -> torch.Tensor:
        return relative_steps(self.directions, self.turns, self.headings)

    def _observations(self) -> torch.Tensor:
        counts = self._drone_counts()
        steps = self._relative_steps()
        seen, ray_end, end_blocked = perception.rays(
            self.walls, self.positions, steps, self.distances, counts
        )
        parts = [seen]
        if self.diagonal_view:
            parts.append(
                perception.diagonal_cells(self.walls, ray_end, end_blocked, steps, counts)
            )
        parts.append(perception.shares_cell(self.positions, counts).unsqueeze(-1))
        if self.hot_vector:
            parts.append(self.agent_ids.expand(self.num_envs, -1, -1))
        parts = [p.float() for p in parts]
        if self.comm is not None:
            parts.append(self.comm.messages_received_by_drones)
        return torch.cat(parts, dim=-1)

    def _action_masks(self) -> torch.Tensor:
        return perception.action_masks(self.walls, self.positions, self._relative_steps())

    def _global_map(self) -> torch.Tensor:
        if self.walls.shape[1:] != self.state_shape[:2]:
            return torch.zeros(
                self.num_envs, *self.state_shape, dtype=torch.bool, device=self.device
            )
        return torch.stack([self.walls, self.explored, self._drone_counts() > 0], -1)

    def _observation_output(self) -> TensorDict:
        coverage = self.coverage().float()[:, None].expand(-1, self.n_agents)
        group = TensorDict(
            {
                "observation": self._observations(),
                "action_mask": self._action_masks(),
                "info": {"coverage": coverage},
            },
            batch_size=(self.num_envs, self.n_agents),
        )
        if self.comm is not None:
            group.update(self.comm.outputs(group["observation"]))
        out = TensorDict({GROUP: group}, batch_size=self.batch_size, device=self.device)
        if self.global_state:
            out["state"] = self._global_map()
        return out

    def agent_positions(self) -> torch.Tensor:
        return self.positions - self.view_range

    def snapshot(
        self, env_index: int = 0
    ) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_], npt.NDArray[np.int64]]:
        return rendering.snapshot(self, env_index)

    def signal_snapshot(
        self, env_index: int = 0
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.bool_]] | None:
        return rendering.signal_snapshot(self, env_index)

    def render(self, env_index: int = 0) -> str:
        return rendering.render(self, env_index)

    def describe_observation(self, obs: torch.Tensor) -> str:
        return perception.describe_observation(self, obs)
