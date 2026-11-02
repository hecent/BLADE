from .funsearch import funsearch
from .lhns import LHNS_Method
from .llamea import LLaMEA
from .mcts_ahd import MCTS_Method
from .modular_ea import ModularEA
from .random_search import RandomSearch

try:
    from .eoh import EoH
    from .reevo import ReEvo
except Exception:  # pragma: no cover - optional dependency
    ReEvo = None
    EoH = None


__all__ = [
    "LLaMEA",
    "ModularEA",
    "RandomSearch",
    "EoH",
    "funsearch",
    "ReEvo",
    "LHNS_Method",
    "MCTS_Method",
]
