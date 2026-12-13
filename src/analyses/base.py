from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from src.evaluation.evaluators import Evaluator, PrepareEnv
from src.evaluation.jobs import ObservationKey, ObserverFactory

BASE_PASS = "base"


class Analysis:
    """Une analyse avec needs_episodes reçoit les épisodes joués par analyze.py : la passe de base, où tournent
    les observateurs de toutes les analyses, puis ses propres passes (passes()). Sans needs_episodes, collect est
    appelé une fois par run et aucun épisode n'est joué."""

    name: str
    needs_episodes = True

    @staticmethod
    def add_args(parser: argparse.ArgumentParser) -> None:
        pass

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args

    def observer(self) -> ObserverFactory | None:
        return None

    def passes(self) -> dict[str, PrepareEnv]:
        return {}

    def receive(self, pass_name: str, coverage_over_time: dict[tuple[str, str], np.ndarray],
                episode_lengths: dict[tuple[str, str], np.ndarray], observations: dict[ObservationKey, Any],
                out: Path) -> None:
        pass

    def collect(self, run: str, evaluator: Evaluator) -> None:
        raise NotImplementedError

    def write(self, out: Path) -> None:
        raise NotImplementedError
