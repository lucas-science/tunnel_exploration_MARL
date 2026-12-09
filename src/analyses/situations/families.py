from __future__ import annotations

from src.analyses.situations.constants import DRONE_SITUATION_TYPES, SITUATION_TYPES

Scene = tuple[str, ...]

FAMILY_LABELS = {
    "corridor": "Corridor",
    "dead_end": "Dead end",
    "turn": "Turn",
    "junction": "Junction",
    "corridor_ahead_near": "Corridor,\ndrone 1 ahead",
    "corridor_ahead_far": "Corridor,\ndrone 2-3 ahead",
    "corridor_behind": "Corridor,\ndrone behind",
    "turn_in_arm": "Turn,\ndrone in the turn",
    "turn_behind": "Turn,\ndrone behind",
    "dead_end_behind": "Dead end,\ndrone behind",
    "junction_in_branch": "Junction,\ndrone in a branch",
    "junction_behind": "Junction,\ndrone behind",
}
OTHER = "other"


def mirror(scene: Scene) -> Scene:
    return tuple(" ".join(row.split()[::-1]) for row in scene)


def mirror_name(name: str) -> str:
    swapped = name.replace("left", "@").replace("right", "left").replace("@", "right")
    return swapped if swapped != name else f"{name}_mirror"


def with_mirrors(scenes: dict[str, Scene]) -> dict[str, Scene]:
    """Chaque scène suivie de son symétrique gauche-droite, sauf si la scène est symétrique ou son image déjà là."""
    seen = set(scenes.values())
    out = {}
    for name, scene in scenes.items():
        out[name] = scene
        image = mirror(scene)
        if image not in seen:
            out[mirror_name(name)] = image
            seen.add(image)
    return out


SOLO_TYPES = {family: with_mirrors(scenes) for family, scenes in SITUATION_TYPES.items()}
DRONE_TYPES = {family: with_mirrors(scenes) for family, scenes in DRONE_SITUATION_TYPES.items()}
SOLO_SCENES = {name: scene for scenes in SOLO_TYPES.values() for name, scene in scenes.items()}
DRONE_SCENES = {name: scene for scenes in DRONE_TYPES.values() for name, scene in scenes.items()}
PROBE_SCENES = {**SOLO_SCENES, **DRONE_SCENES}
SOLO_FAMILIES = {family: list(scenes) for family, scenes in SOLO_TYPES.items()}
DRONE_FAMILIES = {family: list(scenes) for family, scenes in DRONE_TYPES.items()}
ALL_FAMILIES = {**SOLO_FAMILIES, **DRONE_FAMILIES}


def family_of(name: str) -> str:
    return next((family for family, names in ALL_FAMILIES.items() if name in names), OTHER)


def group_of(family: str) -> str:
    return "solo" if family in SOLO_FAMILIES else "drones"


def families(scenes: list[str]) -> dict[str, list[str]]:
    """Famille -> scènes présentes, dans l'ordre des types de constants.py, OTHER en dernier s'il sert."""
    out = {family: [s for s in names if s in scenes] for family, names in ALL_FAMILIES.items()}
    out[OTHER] = [s for s in scenes if family_of(s) == OTHER]
    return {family: names for family, names in out.items() if names}
