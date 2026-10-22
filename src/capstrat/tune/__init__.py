"""Tuners that minimize a scalar objective over a program's PARAMS."""

from __future__ import annotations

from typing import Any, Mapping

from capstrat.program.contract import ParamSpec
from capstrat.tune.base import Objective, TuneResult, TunerFn
from capstrat.tune.cem import tune_cem
from capstrat.tune.cma_tuner import tune_cma
from capstrat.tune.random_search import tune_random

TUNERS: dict[str, TunerFn] = {"cma": tune_cma, "cem": tune_cem, "random": tune_random}


def get_tuner(name: str) -> TunerFn:
    try:
        return TUNERS[name]
    except KeyError:
        raise ValueError(f"unknown tuner {name!r}; choose from {sorted(TUNERS)}") from None


def run_tuner(
    name: str,
    objective: Objective,
    params: Mapping[str, ParamSpec],
    budget: int,
    seed: int,
    x0: Mapping[str, float] | None = None,
    **kwargs: Any,
) -> TuneResult:
    """Run tuner `name`; extra kwargs are tuner-specific options (e.g. sigma0)."""
    return get_tuner(name)(objective, params, budget, seed, x0, **kwargs)


__all__ = ["TUNERS", "TuneResult", "get_tuner", "run_tuner", "tune_cem", "tune_cma", "tune_random"]
