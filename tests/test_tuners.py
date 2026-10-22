import math

import numpy as np
import pytest

from capstrat.program.contract import ParamSpec
from capstrat.tune import get_tuner, run_tuner

TUNERS = ["cma", "cem", "random"]

OPT = {"a": 0.3, "b": -0.7, "c": 1.5}
PARAMS3 = {k: ParamSpec(k, 0.5, -1.0, 2.0) for k in OPT}


def sphere(theta):
    return sum((theta[k] - OPT[k]) ** 2 for k in OPT)


def assert_in_bounds(result, params):
    for entry in result.history:
        assert set(entry["theta"]) == set(params)
        for k, p in params.items():
            assert p.low <= entry["theta"][k] <= p.high


def test_get_tuner_unknown():
    with pytest.raises(ValueError):
        get_tuner("nope")


def test_cma_solves_shifted_sphere():
    r = run_tuner("cma", sphere, PARAMS3, budget=2000, seed=0)
    assert r.best_value < 1e-6
    assert r.n_evals <= 2000


@pytest.mark.parametrize("name", ["cem", "random"])
def test_improves_on_x0(name):
    r = run_tuner(name, sphere, PARAMS3, budget=300, seed=0)
    assert r.best_value < sphere({k: 0.5 for k in OPT})


@pytest.mark.parametrize("name", TUNERS)
@pytest.mark.parametrize("budget", [1, 7, 101])
def test_budget_x0_first_bounds(name, budget):
    x0 = {"a": -1.0, "b": 2.0, "c": 0.25}  # corners included on purpose
    r = run_tuner(name, sphere, PARAMS3, budget=budget, seed=3, x0=x0)
    assert r.n_evals == len(r.history) == budget
    assert r.history[0]["theta"] == x0
    assert r.best_value <= r.history[0]["value"]
    assert r.best_value == min(h["value"] for h in r.history)
    assert_in_bounds(r, PARAMS3)


@pytest.mark.parametrize("name", TUNERS)
def test_default_x0_is_init(name):
    r = run_tuner(name, sphere, PARAMS3, budget=5, seed=0)
    assert r.history[0]["theta"] == {k: 0.5 for k in OPT}


@pytest.mark.parametrize("name", TUNERS)
def test_deterministic_per_seed(name):
    r1 = run_tuner(name, sphere, PARAMS3, budget=150, seed=42)
    r2 = run_tuner(name, sphere, PARAMS3, budget=150, seed=42)
    r3 = run_tuner(name, sphere, PARAMS3, budget=150, seed=43)
    assert r1 == r2
    assert r1.history != r3.history


def test_cma_unaffected_by_global_rng_use():
    # The objective consuming np.random must not change pycma's samples.
    def noisy_rng_user(theta):
        np.random.random()
        return sphere(theta)

    r1 = run_tuner("cma", sphere, PARAMS3, budget=100, seed=5)
    r2 = run_tuner("cma", noisy_rng_user, PARAMS3, budget=100, seed=5)
    assert r1 == r2


@pytest.mark.parametrize("name", TUNERS)
def test_d0(name):
    calls = []

    def f(theta):
        calls.append(theta)
        return 1.0

    r = run_tuner(name, f, {}, budget=50, seed=0)
    assert r.n_evals == 1 and calls == [{}] and r.best_theta == {}

    fixed = {"x": ParamSpec("x", 0.4, 0.4, 0.4)}
    r = run_tuner(name, f, fixed, budget=50, seed=0)
    assert r.n_evals == 1 and r.best_theta == {"x": 0.4}


@pytest.mark.parametrize("name", TUNERS)
def test_d1(name):
    params = {"p": ParamSpec("p", 0.0, 0.0, 1.0)}
    r = run_tuner(name, lambda t: (t["p"] - 0.77) ** 2, params, budget=300, seed=1)
    assert r.n_evals == 300
    assert_in_bounds(r, params)
    assert abs(r.best_theta["p"] - 0.77) < 0.05


@pytest.mark.parametrize("name", TUNERS)
def test_fixed_params_held(name):
    params = dict(PARAMS3, fixed=ParamSpec("fixed", 3.0, 3.0, 3.0))
    r = run_tuner(name, sphere, params, budget=200, seed=0)
    assert all(h["theta"]["fixed"] == 3.0 for h in r.history)
    assert_in_bounds(r, params)
    assert r.best_value < sphere({k: 0.5 for k in OPT})


@pytest.mark.parametrize("name", TUNERS)
def test_step_objective(name):
    def step(theta):
        return float(math.floor(4 * theta["a"]) + math.floor(3 * theta["b"]))

    r = run_tuner(name, step, PARAMS3, budget=500, seed=0)
    assert r.n_evals == 500
    assert r.best_value <= step({k: 0.5 for k in OPT})


@pytest.mark.parametrize("name", TUNERS)
def test_nan_objective(name):
    r = run_tuner(name, lambda t: float("nan"), PARAMS3, budget=60, seed=0)
    assert r.n_evals == 60 and r.best_value == math.inf
    assert r.best_theta == r.history[0]["theta"]  # ties keep x0


@pytest.mark.parametrize("name", TUNERS)
def test_partially_nan_objective(name):
    def f(theta):
        return float("nan") if theta["a"] > 1.0 else sphere(theta)

    r = run_tuner(name, f, PARAMS3, budget=200, seed=0)
    assert math.isfinite(r.best_value)
    assert all(not math.isnan(h["value"]) for h in r.history)
