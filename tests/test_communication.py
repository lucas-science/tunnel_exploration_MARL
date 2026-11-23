from typing import cast

import pytest
import torch
from tensordict import TensorDict, TensorDictBase
from torch import nn
from torchrl.envs.utils import check_env_specs

from src.simulation.communication import signal_routing
from src.tunnel_env import GROUP, TunnelEnv
from src.tunnel_map import TunnelMap

FORWARD, LEFT, RIGHT, BACK = range(4)
UP, EAST, DOWN, WEST = range(4)

CORRIDOR_CSV = """\
1,1,7
1,1,1,1,1,1,1,1,1
1,0,0,0,0,0,0,0,1
1,1,1,1,1,1,1,1,1
"""

U_TURN_CSV = """\
1,1,8
1,1,1,1,1,1
1,0,0,0,0,1
1,1,1,1,0,1
1,0,0,0,0,1
1,1,1,1,1,1
"""


class ConstantSpeaker(nn.Module):
    def __init__(self, value: float) -> None:
        super().__init__()
        self.value = value

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        return torch.full(observation.shape[:-1], self.value)


def load(tmp_path, csv):
    path = tmp_path / "map.csv"
    path.write_text(csv, encoding="utf-8")
    return TunnelMap.from_csv(path)


def make_env(tunnel_map, communication_range=6, n_agents=2):
    env = TunnelEnv(
        tunnel_map, n_agents=n_agents, communication=True,
        communication_range=communication_range, seed=0,
    )
    env.reset()
    return env


def place(env, cells, headings):
    pad = env.view_range
    env.positions[0] = torch.tensor(cells) + pad
    env.headings[0] = torch.tensor(headings)


def routing_of(env):
    return signal_routing(
        env.walls, env.positions, env.headings, env.directions, env.turns,
        env.comm.range,
    )


def stay(env):
    td = TensorDict(
        {GROUP: {"action": torch.zeros(1, env.n_agents, dtype=torch.long)}},
        batch_size=env.batch_size,
    )
    return cast(TensorDictBase, env.step(td).get("next"))


def test_observation_has_four_signal_inputs(tmp_path):
    env = make_env(load(tmp_path, CORRIDOR_CSV))
    assert env.obs_size == env.rays_size + 1 + 4
    check_env_specs(env)


def test_signal_direction_is_relative_to_heading(tmp_path):
    env = make_env(load(tmp_path, CORRIDOR_CSV))
    place(env, [[1, 1], [1, 4]], [EAST, EAST])
    routing = routing_of(env)[0]
    assert routing[0, 1].tolist() == [1, 0, 0, 0]
    assert routing[1, 0].tolist() == [0, 0, 0, 1]

    env.headings[0, 0] = UP
    assert routing_of(env)[0, 0, 1].tolist() == [0, 0, 1, 0]


def test_signal_range(tmp_path):
    env = make_env(load(tmp_path, CORRIDOR_CSV), communication_range=3)
    place(env, [[1, 1], [1, 4]], [EAST, EAST])
    assert routing_of(env)[0, 0, 1].sum() == 1
    place(env, [[1, 1], [1, 5]], [EAST, EAST])
    assert routing_of(env)[0, 0, 1].sum() == 0


def test_signal_does_not_cross_walls(tmp_path):
    tunnel_map = load(tmp_path, U_TURN_CSV)
    place_args = ([[1, 1], [3, 1]], [EAST, EAST])

    short = make_env(tunnel_map, communication_range=4)
    place(short, *place_args)
    assert routing_of(short)[0, 0, 1].sum() == 0

    long = make_env(tunnel_map, communication_range=8)
    place(long, *place_args)
    assert routing_of(long)[0, 0, 1].tolist() == [1, 0, 0, 0]


def test_drone_does_not_hear_itself_or_colocated_drones(tmp_path):
    env = make_env(load(tmp_path, CORRIDOR_CSV))
    place(env, [[1, 3], [1, 3]], [EAST, WEST])
    assert routing_of(env)[0].sum() == 0


def test_message_is_received_after_one_step(tmp_path):
    env = make_env(load(tmp_path, CORRIDOR_CSV))
    env.comm.speaker = ConstantSpeaker(0.7)
    place(env, [[1, 1], [1, 4]], [EAST, EAST])
    out = stay(env)
    signals = out[GROUP, "observation"][0, :, -4:]
    assert signals[0].tolist() == pytest.approx([0.7, 0, 0, 0])
    assert signals[1].tolist() == pytest.approx([0, 0, 0, 0.7])


def test_prev_observation_is_previous_observation(tmp_path):
    env = make_env(load(tmp_path, CORRIDOR_CSV))
    rollout = env.rollout(20, break_when_any_done=False)
    assert torch.equal(
        rollout["next", GROUP, "prev_observation"], rollout[GROUP, "observation"]
    )


def test_reset_clears_signals(tmp_path):
    env = make_env(load(tmp_path, CORRIDOR_CSV))
    env.comm.speaker = ConstantSpeaker(0.7)
    place(env, [[1, 1], [1, 4]], [EAST, EAST])
    stay(env)
    out = env.reset()
    assert out[GROUP, "observation"][..., -4:].sum() == 0
    assert out[GROUP, "routing"].sum() == 0
