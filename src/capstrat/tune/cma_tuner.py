"""CMA-ES (pycma) with IPOP restarts, searching the unit cube.

Notes on pycma quirks handled here:
- pycma samples from numpy's *global* RNG (seeded at construction). We swap a
  private global state in around every pycma call so results depend only on
  `seed`, even if the objective itself draws from np.random, and the caller's
  global RNG is left untouched.
- pycma 4.x crashes on 1-D problems with bounds ("not yet initialized"), so a
  1-D search is run in 2-D with a dummy coordinate the objective never sees.
- pycma cannot be told a partial generation, so the last generation is cut to
  fit the budget, evaluated, and the run stops.
"""

from __future__ import annotations

import contextlib
import multiprocessing
import pickle
import warnings
from concurrent.futures import ProcessPoolExecutor
from numbers import Integral
from typing import Iterator, Mapping

import cma
import numpy as np

from capstrat.program.contract import ParamSpec
from capstrat.tune.base import Objective, TuneResult
from capstrat.tune.common import Search, finite_for_ranking


_WORKER_OBJECTIVE: Objective | None = None


def _init_objective(objective: Objective) -> None:
    global _WORKER_OBJECTIVE
    _WORKER_OBJECTIVE = objective


def _score_theta(theta: dict[str, float]) -> float:
    # Runs in each process's main thread, so loaded policies retain SIGALRM
    # protection. The objective is initialized once, not serialized per call.
    assert _WORKER_OBJECTIVE is not None
    return float(_WORKER_OBJECTIVE(theta))


class _PrivateGlobalRNG:
    """Holds an np.random global state that is active only inside `active()`."""

    def __init__(self, seed: int) -> None:
        outer = np.random.get_state()
        np.random.seed(seed)
        self._state = np.random.get_state()
        np.random.set_state(outer)

    @contextlib.contextmanager
    def active(self) -> Iterator[None]:
        outer = np.random.get_state()
        np.random.set_state(self._state)
        try:
            with warnings.catch_warnings():
                # e.g. "flat fitness" on step objectives; restarts handle it.
                warnings.simplefilter("ignore")
                yield
        finally:
            self._state = np.random.get_state()
            np.random.set_state(outer)


def tune_cma(
    objective: Objective,
    params: Mapping[str, ParamSpec],
    budget: int,
    seed: int,
    x0: Mapping[str, float] | None = None,
    sigma0: float = 0.3,
    popsize: int | None = None,
    restarts: bool = True,
    n_jobs: int = 1,
) -> TuneResult:
    """`popsize=None` uses pycma's default (4 + 3 ln d); each IPOP restart
    doubles it and starts from a uniformly random point.

    With `n_jobs > 1`, one persistent spawn process pool scores candidates.
    The objective must be picklable (e.g. a module-level callable), and the
    caller must use the normal multiprocessing main guard in scripts. For a
    deterministic objective, the full result is independent of worker count.
    x0 is always evaluated first in the parent; history is recorded there in
    proposal order. Pool size is capped at the initial population size, even
    if later IPOP restarts grow it. Avoid combining all-core outer and inner
    process pools.
    """
    if isinstance(n_jobs, bool) or not isinstance(n_jobs, Integral) or n_jobs < 1:
        raise ValueError("n_jobs must be a positive integer")
    n_jobs = int(n_jobs)
    search = Search("cma", objective, params, budget, x0)
    parallel = n_jobs > 1 and search.dim > 0 and search.budget > 1
    if parallel:
        try:
            pickle.dumps(objective)
        except Exception as error:
            raise TypeError(
                "parallel CMA-ES needs a picklable objective, such as a module-level "
                "function or callable; local functions and lambdas require n_jobs=1"
            ) from error
    search.start()
    d = search.dim
    if d == 0:
        return search.result()

    rng = np.random.default_rng(seed)
    # pycma treats seed 0 as "seed from the clock", so draw from [1, 2^31).
    private = _PrivateGlobalRNG(int(rng.integers(1, 2**31 - 1)))
    pad = d == 1  # see module docstring
    dim_es = 2 if pad else d

    def make_es(start: np.ndarray, pop: int | None) -> cma.CMAEvolutionStrategy:
        opts = {
            "bounds": [0.0, 1.0],
            "seed": int(rng.integers(1, 2**31 - 1)),
            "verbose": -9,
            "verb_log": 0,
            "verb_disp": 0,
            "verb_filenameprefix": "",
        }
        if pop is not None:
            opts["popsize"] = pop
        with private.active():
            return cma.CMAEvolutionStrategy(list(start), sigma0, opts)

    start = np.append(search.u0, 0.5) if pad else search.u0
    es = make_es(start, popsize)

    # Spawn avoids inheriting locks or timeout wrappers from the LLM threads
    # and from outer tuning pools. Workers lazily initialize their own caches.
    pool_context = (
        ProcessPoolExecutor(
            max_workers=min(n_jobs, es.popsize, search.remaining),
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_init_objective,
            initargs=(objective,),
        )
        if parallel else contextlib.nullcontext(None)
    )
    with pool_context as pool:
        while search.remaining > 0:
            with private.active():
                X = es.ask()
            X = X[: search.remaining]
            if pool is None:
                values = [search.evaluate(x[:d]) for x in X]
            else:
                thetas = [search.theta_of(x[:d]) for x in X]
                values = [search.record(theta, value) for theta, value in zip(thetas, pool.map(_score_theta, thetas))]
            if len(values) < es.popsize:
                break  # truncated final generation; telling pycma it is not allowed
            with private.active():
                es.tell(X, finite_for_ranking(values))
                stopped = bool(es.stop())
            if stopped:
                if not restarts:
                    break
                # IPOP: larger population from a fresh random point.
                es = make_es(rng.random(dim_es), 2 * es.popsize)

    return search.result()
