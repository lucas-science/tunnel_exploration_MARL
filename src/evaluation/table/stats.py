from __future__ import annotations

import numpy as np

from src.tunnel_map import map_family

T_95 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
        2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086]


def unique(values) -> list:
    return list(dict.fromkeys(values))


def mean_ci(values: np.ndarray, clip: bool = True) -> tuple[np.ndarray, ...]:
    n = len(values)
    mean = values.mean(0)
    if n < 2:
        nan = np.full_like(mean, np.nan, dtype=float)
        return mean, nan, nan, nan
    std = values.std(0, ddof=1)
    half = (T_95[n - 2] if n - 2 < len(T_95) else 1.96) * std / np.sqrt(n)
    if not clip:
        return mean, std, mean - half, mean + half
    return mean, std, np.clip(mean - half, 0, 1), np.clip(mean + half, 0, 1)


def family_groups(maps: list[str]) -> dict[str, list[int]]:
    families = sorted({map_family(m) for m in maps})
    return {f: [i for i, m in enumerate(maps) if map_family(m) == f] for f in families}


def map_groups(maps: list[str]) -> dict[str, list[int]]:
    return {"all": list(range(len(maps)))} | family_groups(maps)
