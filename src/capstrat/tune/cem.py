"""Diagonal-Gaussian cross-entropy method in the unit cube.

Plain CEM shrinks its variance geometrically and often freezes before reaching
the optimum; following Szita & Lőrincz (2006) we add a noise floor to the
variance. The floor decays linearly to zero as the budget is spent, so early
generations keep exploring while the last ones can still converge.
"""

from __future__ import annotations

from typing import Mapping

import numpy as np

from capstrat.program.contract import ParamSpec
from capstrat.tune.base import Objective, TuneResult
from capstrat.tune.common import Search


def tune_cem(
    objective: Objective,
    params: Mapping[str, ParamSpec],
    budget: int,
    seed: int,
    x0: Mapping[str, float] | None = None,
    popsize: int = 20,
    elite_frac: float = 0.2,
    smoothing: float = 0.7,
    sigma0: float = 0.3,
    noise0: float = 0.1,
) -> TuneResult:
    """`smoothing` is the weight on the new elite statistics; `sigma0` and
    `noise0` are standard deviations in u-space (the noise floor's std starts
    at `noise0` and reaches 0 when the budget is used up)."""
    search = Search("cem", objective, params, budget, x0)
    search.start()
    d = search.dim
    if d == 0:
        return search.result()

    rng = np.random.default_rng(seed)
    n_elite = max(1, int(round(elite_frac * popsize)))
    mean = search.u0
    std = np.full(d, sigma0)

    while search.remaining > 0:
        n = min(popsize, search.remaining)
        U = np.clip(mean + std * rng.standard_normal((n, d)), 0.0, 1.0)
        values = np.array([search.evaluate(u) for u in U])
        if n < popsize:
            break  # truncated final generation: its stats would not be used anyway

        # Stable sort keeps tie-breaking deterministic (step objectives tie a lot).
        elite = U[np.argsort(values, kind="stable")[:n_elite]]
        frac_left = search.remaining / search.budget
        mean = smoothing * elite.mean(axis=0) + (1 - smoothing) * mean
        var = smoothing * elite.var(axis=0) + (1 - smoothing) * std**2
        std = np.sqrt(var + (noise0 * frac_left) ** 2)

    return search.result()
