"""Uniform random search: the baseline every other tuner should beat."""

from __future__ import annotations

from typing import Mapping

import numpy as np

from capstrat.program.contract import ParamSpec
from capstrat.tune.base import Objective, TuneResult
from capstrat.tune.common import Search


def tune_random(
    objective: Objective,
    params: Mapping[str, ParamSpec],
    budget: int,
    seed: int,
    x0: Mapping[str, float] | None = None,
) -> TuneResult:
    search = Search("random", objective, params, budget, x0)
    search.start()
    rng = np.random.default_rng(seed)
    while search.dim and search.remaining > 0:
        search.evaluate(rng.random(search.dim))
    return search.result()
