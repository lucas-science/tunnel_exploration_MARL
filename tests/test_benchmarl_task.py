import pytest
import torch
from tensordict import TensorDict

from src.benchmarl_task import first_episode_coverage
from src.tunnel_env import GROUP


def rollout(done_steps: list[int], coverage: list[float]) -> TensorDict:
    steps = len(coverage)
    done = torch.zeros(steps, 1, dtype=torch.bool)
    done[done_steps] = True
    cov = torch.tensor(coverage)[:, None].expand(steps, 4)
    return TensorDict(
        {"next": {"done": done, GROUP: {"info": {"coverage": cov}}}},
        batch_size=[steps],
    )


def test_first_episode_coverage_ignores_the_restarted_episode():
    r = rollout([2, 5], [0.2, 0.5, 0.9, 0.1, 0.2, 0.3])
    assert first_episode_coverage(r) == pytest.approx(0.9)


def test_first_episode_coverage_without_done_reads_the_last_step():
    assert first_episode_coverage(rollout([], [0.1, 0.4])) == pytest.approx(0.4)
