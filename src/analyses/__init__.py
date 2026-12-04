from src.analyses.base import Analysis
from src.analyses.actions import ActionsChosen, ActionsBySituation

ANALYSES: dict[str, type[Analysis]] = {cls.name: cls for cls in (ActionsChosen, ActionsBySituation)}