"""Phase 0 exit criteria (a)-(e) on the hand-written programs in programs/."""

import itertools
import time
from pathlib import Path

import numpy as np
import pytest

from capstrat.eval import evaluate
from capstrat.games import get_adapter
from capstrat.program import load_program
from capstrat.tune import run_tuner

PROGRAMS = Path(__file__).resolve().parent.parent / "programs"
PROGRAM_FILES = sorted(PROGRAMS.glob("*/*.py"))


def load(game, name):
    return load_program(PROGRAMS / game / f"{name}.py", game)


def tune(game, program, tuner="cma", budget=1000, seed=0):
    adapter = get_adapter(game)
    return run_tuner(
        tuner,
        lambda theta: evaluate(adapter, program, theta).exploitability,
        program.params,
        budget,
        seed,
        x0=program.init_theta(),
    )


def test_a_equilibrium_family_reaches_nash():
    prog = load("kuhn", "equilibrium_family")
    best = [tune("kuhn", prog, budget=2000, seed=s).best_value for s in range(5)]
    assert sum(b < 1e-3 for b in best) >= 4, best


def test_b_deterministic_threshold_never_exact():
    adapter = get_adapter("kuhn")
    prog = load("kuhn", "deterministic_threshold")
    names = list(prog.params)
    # Step 0.25 hits every integer, so all 4^3 distinct pure strategies are on the grid.
    axes = [np.linspace(prog.params[n].low, prog.params[n].high, 13) for n in names]
    values = []
    for point in itertools.product(*axes):
        res = evaluate(adapter, prog, dict(zip(names, map(float, point))))
        assert res.valid
        values.append(res.exploitability)
    grid_min = min(values)
    assert grid_min > 0  # pure strategies cannot express Kuhn's mixed equilibrium

    tuned = tune("kuhn", prog, budget=1000, seed=0).best_value
    assert tuned > 0
    assert tuned <= 1.05 * grid_min, (tuned, grid_min)


@pytest.mark.parametrize("tuner", ["cma", "cem", "random"])
def test_c_reproducible(tuner):
    prog = load("kuhn", "soft_threshold")
    r1 = tune("kuhn", prog, tuner, budget=300, seed=7)
    r2 = tune("kuhn", prog, tuner, budget=300, seed=7)
    assert r1.best_value == r2.best_value
    assert r1.best_theta == r2.best_theta
    assert r1.history == r2.history


@pytest.mark.slow
def test_d_leduc_speed():
    # The richest Leduc program: most params among the non-full programs.
    candidates = [load_program(f, "leduc") for f in sorted((PROGRAMS / "leduc").glob("*.py"))]
    prog = max((p for p in candidates if p.name != "full_behavioral"), key=lambda p: len(p.params))
    start = time.perf_counter()
    result = tune("leduc", prog, budget=1000, seed=0)
    elapsed = time.perf_counter() - start
    print(f"\nleduc {prog.name} ({len(prog.params)} params): 1000 cma evals in {elapsed:.1f}s")
    assert result.n_evals == 1000
    assert elapsed <= 600


@pytest.mark.parametrize("path", PROGRAM_FILES, ids=lambda p: f"{p.parent.name}/{p.stem}")
def test_e_programs_load_and_evaluate(path):
    game = path.parent.name
    prog = load_program(path, game)
    assert prog.params, "every Phase 0 program should have something to tune"
    res = evaluate(get_adapter(game), prog, prog.init_theta())
    assert res.valid, res.error
    assert res.n_repaired == 0  # programs should only ever emit legal actions
    assert np.isfinite(res.exploitability) and res.exploitability >= 0
