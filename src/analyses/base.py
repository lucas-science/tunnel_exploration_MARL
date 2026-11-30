from __future__ import annotations

import argparse
from pathlib import Path

from src.evaluation.observers import Observer


class Analysis:
    name: str

    @staticmethod
    def add_args(parser: argparse.ArgumentParser) -> None:
        pass

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args

    def observer(self, run: str, mode: str, maps: list[str]) -> Observer:
        raise NotImplementedError

    def write(self, out: Path) -> None:
        raise NotImplementedError
