"""Shared machinery for all tuners.

Each tuner searches the unit cube u ∈ [0,1]^d and lets `Search` handle the
bookkeeping every tuner must get right: mapping u to bounded θ, evaluating x0
first, the exact evaluation budget, history, and non-finite values.
"""

from __future__ import annotations

import math
from typing import Mapping

import numpy as np

from capstrat.program.contract import ParamSpec
from capstrat.tune.base import Objective, TuneResult


class Search:
    """Bookkeeping for one tuning run.

    Construction does not evaluate anything; call `start()` to evaluate x0.
    Params with low == high are fixed at that value and excluded from u.
    """

    def __init__(
        self,
        method: str,
        objective: Objective,
        params: Mapping[str, ParamSpec],
        budget: int,
        x0: Mapping[str, float] | None = None,
    ) -> None:
        if budget < 1:
            raise ValueError(f"budget must be >= 1, got {budget}")
        self.method = method
        self.objective = objective
        self.budget = int(budget)
        self.names = list(params)
        self.free = [k for k in self.names if params[k].high > params[k].low]
        self._low = np.array([params[k].low for k in self.free], dtype=float)
        self._high = np.array([params[k].high for k in self.free], dtype=float)
        self._specs = dict(params)

        given = dict(x0) if x0 is not None else {}
        missing = set(given) - set(self.names)
        if missing:
            raise ValueError(f"x0 has unknown params: {sorted(missing)}")
        # x0 is clipped into bounds so even a sloppy caller gets a feasible start.
        self.x0 = {
            k: min(max(float(given.get(k, p.init)), p.low), p.high) for k, p in params.items()
        }

        self.history: list[dict] = []
        self.best_theta: dict[str, float] | None = None
        self.best_value = math.inf

    @property
    def dim(self) -> int:
        return len(self.free)

    @property
    def remaining(self) -> int:
        return self.budget - len(self.history)

    @property
    def u0(self) -> np.ndarray:
        x = np.array([self.x0[k] for k in self.free], dtype=float)
        return (x - self._low) / (self._high - self._low)

    def theta_of(self, u: np.ndarray) -> dict[str, float]:
        u = np.clip(np.asarray(u, dtype=float), 0.0, 1.0)
        # Clip again after the affine map: low + 1.0 * (high - low) can round past high.
        x = np.clip(self._low + u * (self._high - self._low), self._low, self._high)
        theta = dict(self.x0)  # fixed params keep their (only possible) value
        theta.update(zip(self.free, map(float, x)))
        return theta

    def start(self) -> float:
        """Evaluate x0 exactly as given; always the first evaluation."""
        assert not self.history, "start() must be the first evaluation"
        return self._evaluate(dict(self.x0))

    def evaluate(self, u: np.ndarray) -> float:
        return self._evaluate(self.theta_of(u))

    def _evaluate(self, theta: dict[str, float]) -> float:
        if self.remaining <= 0:
            raise RuntimeError("evaluation budget exhausted")  # tuner bug: callers check `remaining`
        return self.record(theta, self.objective(dict(theta)))

    def record(self, theta: dict[str, float], value: float) -> float:
        """Record one completed evaluation in proposal order.

        Parallel tuners evaluate copies of theta in workers and call this only
        in the parent, so history order and tie-breaking do not depend on which
        worker finishes first.
        """
        if self.remaining <= 0:
            raise RuntimeError("evaluation budget exhausted")
        value = float(value)
        if not math.isfinite(value):
            value = math.inf  # nan breaks ranking; treat all failures as worst
        self.history.append({"theta": dict(theta), "value": value})
        # Strict < keeps x0 as the incumbent on ties, so best_value <= value(x0).
        if self.best_theta is None or value < self.best_value:
            self.best_theta, self.best_value = dict(theta), value
        return value

    def result(self) -> TuneResult:
        assert self.best_theta is not None
        return TuneResult(
            method=self.method,
            best_theta=dict(self.best_theta),
            best_value=self.best_value,
            n_evals=len(self.history),
            history=self.history,
        )


def finite_for_ranking(values: list[float]) -> list[float]:
    """Replace +inf by a finite value worse than every finite one.

    Rank-based optimizers only need the ordering, and some (pycma) choke on inf.
    """
    finite = [v for v in values if math.isfinite(v)]
    worst = (max(finite) + abs(max(finite)) + 1.0) if finite else 0.0
    return [v if math.isfinite(v) else worst for v in values]
