from __future__ import annotations

from functools import partial

from src.algo.base import Algorithm
from src.algo.frontier import Frontier
from src.algo.random_walk import ForwardRandomWalk, RandomWalk
from src.algo.tremaux import Tremaux
from src.algo.wall_follower import WallFollower

ALGORITHMS = {
    "random": RandomWalk,
    "random_forward": ForwardRandomWalk,
    "left_hand": partial(WallFollower, side="left"),
    "right_hand": partial(WallFollower, side="right"),
    "tremaux": Tremaux,
    "tremaux_shared": partial(Tremaux, shared=True),
    "frontier": Frontier,
    "frontier_shared": partial(Frontier, shared=True),
}

__all__ = ["ALGORITHMS", "Algorithm"]
