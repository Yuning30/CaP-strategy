"""Tuner interface: minimize a scalar objective over a program's PARAMS."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Mapping

from capstrat.program.contract import ParamSpec

Objective = Callable[[dict[str, float]], float]


@dataclass
class TuneResult:
    method: str
    best_theta: dict[str, float]
    best_value: float
    n_evals: int
    #: One entry per evaluation, in order: {"theta": {...}, "value": float}.
    history: list[dict] = field(default_factory=list)


# Every tuner implements this signature:
#   tune_xxx(objective, params, budget, seed, x0=None) -> TuneResult
# - objective maps theta (dict) -> float to MINIMIZE (lower is better)
# - params: name -> ParamSpec, giving bounds; tuners must only propose theta within bounds
# - budget: maximum number of objective evaluations
# - x0: starting theta (defaults to each ParamSpec.init)
# - same seed => identical TuneResult
TunerFn = Callable[[Objective, Mapping[str, ParamSpec], int, int, "Mapping[str, float] | None"], TuneResult]
