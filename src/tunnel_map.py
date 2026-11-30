from __future__ import annotations

import csv
import re
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

MAPS_DIR = Path(__file__).resolve().parent.parent / "envs"


def map_names() -> list[str]:
    paths = MAPS_DIR.rglob("*.csv")
    return sorted(
        str(p.relative_to(MAPS_DIR)) for p in paths if p.name != "catalog.csv"
    )


def map_family(name: str) -> str:
    return re.sub(r"^(?:[a-z]+_)?\d+_", "", Path(name).stem)


def map_set(name: str) -> str:
    parts = Path(name).parts
    return parts[0] if len(parts) > 2 else "maps"


def resolve_maps(names: list[str]) -> list[str]:
    resolved = []
    for name in names:
        path = MAPS_DIR / name
        if path.is_dir():
            resolved += sorted(str(p.relative_to(MAPS_DIR)) for p in path.glob("*.csv"))
        elif path.is_file():
            resolved.append(name)
        else:
            raise FileNotFoundError(f"{name} n'existe pas dans {MAPS_DIR}")
    return resolved


@dataclass(frozen=True)
class TunnelMap:
    walls: npt.NDArray[np.int8]
    start: tuple[int, int]
    diameter: int

    @classmethod
    def from_csv(cls, path: str | Path) -> TunnelMap:
        with open(path, newline="") as f:
            rows = list(csv.reader(f))
        start_col, start_row = int(rows[0][0]), int(rows[0][1])
        walls = np.array([[int(x) for x in row] for row in rows[1:]], dtype=np.int8)
        if walls[start_row, start_col] != 0:
            raise ValueError(f"Start cell {(start_col, start_row)} is a wall in {path}")
        diameter = int(rows[0][2])
        return cls(walls=walls, start=(start_row, start_col), diameter=diameter)

    @classmethod
    def from_name(cls, name: str) -> TunnelMap:
        return cls.from_csv(MAPS_DIR / name)

    @property
    def shape(self) -> tuple[int, int]:
        return self.walls.shape[0], self.walls.shape[1]

    @property
    def n_tunnels(self) -> int:
        return int((self.walls == 0).sum())

    @property
    def n_reachable(self) -> int:
        free = self.walls == 0
        seen = {self.start}
        queue = deque([self.start])
        while queue:
            r, c = queue.popleft()
            for cell in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                inside = 0 <= cell[0] < free.shape[0] and 0 <= cell[1] < free.shape[1]
                if inside and free[cell] and cell not in seen:
                    seen.add(cell)
                    queue.append(cell)
        return len(seen)
