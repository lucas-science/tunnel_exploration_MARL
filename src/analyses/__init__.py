from src.analyses.base import Analysis

ANALYSES: dict[str, type[Analysis]] = {cls.name: cls for cls in ()}
