import numpy as np
import pytest
import torch

from src.analyses.situations.constants import SITUATIONS, SITUATIONS_WITH_DRONES
from src.analyses.situations.encoding import scene_matrices
from src.simulation import perception
from src.tunnel_env import GROUP, TunnelEnv
from src.tunnel_map import TunnelMap

SCENES = {**SITUATIONS, **SITUATIONS_WITH_DRONES}


@pytest.mark.parametrize("diagonal_view", [False, True])
@pytest.mark.parametrize("name", list(SCENES))
def test_scene_matrices_match_env(name, diagonal_view):
    scene = SCENES[name]
    chars = np.array([row.split() for row in scene])
    drones = [tuple(p) for p in np.argwhere(chars == "A")] + [tuple(p) for p in np.argwhere(chars == "D")]
    tunnel_map = TunnelMap(walls=(chars == "#").astype(np.int8), start=drones[0], diameter=1)
    env = TunnelEnv([tunnel_map], num_envs=1, n_agents=len(drones), view_range=3, diagonal_view=diagonal_view)
    env.reset()
    env.positions[0] = torch.tensor(drones) + env.view_range
    env.headings[:] = 0
    expected = env._observation_output()

    walls, counts, positions = scene_matrices([scene], env.view_range)
    positions = positions[:, None].expand(-1, env.n_agents, -1)
    headings = torch.zeros(positions.shape[:2], dtype=torch.long)
    observation = perception.observations(walls, positions, headings, counts, env.view_range, diagonal_view, False)
    assert torch.equal(observation[0, 0], expected[GROUP, "observation"][0, 0])
    assert torch.equal(perception.action_masks(walls, positions, headings)[0, 0], expected[GROUP, "action_mask"][0, 0])
