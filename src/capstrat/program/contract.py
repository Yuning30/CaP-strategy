"""The strategy-program contract shared by hand-written and LLM-written programs.

A program file defines:

    PARAMS = {"bluff_freq": {"init": 0.2, "low": 0.0, "high": 1.0}, ...}

    def policy(obs, theta):
        # obs: SimpleNamespace from the game adapter (includes obs.legal_actions)
        # theta: dict param name -> float
        # returns {action_name: probability} or a single action name (deterministic)
        ...

Rules: every tunable number lives in PARAMS; the policy is memoryless (depends
only on obs and theta); it returns probabilities instead of sampling, so it may
not use randomness; the only allowed import is `math`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Callable, Mapping, Union

PolicyOutput = Union[str, Mapping[str, float]]
PolicyFn = Callable[[SimpleNamespace, dict[str, float]], PolicyOutput]


@dataclass(frozen=True)
class ParamSpec:
    name: str
    init: float
    low: float
    high: float

    def __post_init__(self) -> None:
        if not self.low <= self.init <= self.high:
            raise ValueError(f"param {self.name}: init {self.init} outside [{self.low}, {self.high}]")


@dataclass
class Program:
    name: str
    game: str  # GameAdapter.name
    source: str
    params: dict[str, ParamSpec]
    policy: PolicyFn
    metadata: dict = field(default_factory=dict)

    def init_theta(self) -> dict[str, float]:
        return {k: p.init for k, p in self.params.items()}

    def clip_theta(self, theta: Mapping[str, float]) -> dict[str, float]:
        return {k: min(max(float(theta[k]), p.low), p.high) for k, p in self.params.items()}
