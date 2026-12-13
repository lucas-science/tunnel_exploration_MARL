from src.analyses.base import Analysis
from src.analyses.ablation import MessageAblation
from src.analyses.actions import ActionsBySituation
from src.analyses.policy_situation import PolicyBySituation

ANALYSES: dict[str, type[Analysis]] = {cls.name: cls for cls in (ActionsBySituation, PolicyBySituation, MessageAblation)}