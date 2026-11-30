from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from src.simulation.communication import signal_reach

if TYPE_CHECKING:
    from src.tunnel_env import TunnelEnv


def snapshot(
    env: TunnelEnv, env_index: int = 0
) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_], npt.NDArray[np.int64]]:
    pad = env.view_range
    h, w = env.map_shapes[int(env.map_ids[env_index])]
    walls = env.walls[env_index, pad : pad + h, pad : pad + w].cpu().numpy()
    explored = env.explored[env_index, pad : pad + h, pad : pad + w].cpu().numpy()
    positions = env.agent_positions()[env_index].cpu().numpy()
    return walls, explored, positions


def signal_snapshot(
    env: TunnelEnv, env_index: int = 0
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.bool_]] | None:
    if env.comm is None:
        return None
    pad = env.view_range
    h, w = env.map_shapes[int(env.map_ids[env_index])]
    i = slice(env_index, env_index + 1)
    reach = signal_reach(env.walls[i], env.positions[i], env.directions, env.comm.range)[0]
    messages = env.comm.messages[env_index].cpu().numpy()
    return messages, reach[:, pad : pad + h, pad : pad + w].cpu().numpy()


def render(env: TunnelEnv, env_index: int = 0) -> str:
    walls, explored, positions = snapshot(env, env_index)
    chars = np.where(walls, "#", np.where(explored, ".", " "))
    for i, (row, col) in enumerate(positions):
        chars[row, col] = "+" if str(chars[row, col]).isdigit() else str(i % 10)
    return "\n".join("".join(line) for line in chars)
