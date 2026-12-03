"""Tune one program file: the shared core of run_tune.py, run_e1.py and the outer loop.

Lives in the package (not in scripts/) so library code such as the outer loop
can tune revised programs exactly the way E1 does.
"""

from __future__ import annotations

import inspect
import time
from pathlib import Path

from capstrat.analysis.gaps import compute_gaps
from capstrat.eval import evaluate, uniform_exploitability
from capstrat.games import get_adapter
from capstrat.program import load_program
from capstrat.tune import get_tuner, run_tuner

ROOT = Path(__file__).resolve().parents[3]
PROGRAMS_DIR = ROOT / "programs"

#: Tuning treats θ whose outputs need repair at more than this fraction of
#: infostates as invalid (penalty value), so the tuner cannot exploit the
#: evaluator's repairs. Matches the audit's validity threshold.
DEFAULT_MAX_REPAIR_FRAC = 0.05


class ProgramObjective:
    """Picklable objective; each process loads its own program and game cache.

    Preserve the source snapshot rather than a filename that could change
    while workers start. Loaded programs contain dynamic policy functions and
    main-thread timeout state, so only the description crosses process bounds.
    """

    def __init__(self, game: str, source: str, max_repair_frac: float | None = DEFAULT_MAX_REPAIR_FRAC):
        self.game = game
        self.source = source
        self.max_repair_frac = max_repair_frac
        self._adapter = None
        self._program = None

    def __reduce__(self):
        return type(self), (self.game, self.source, self.max_repair_frac)

    def __call__(self, theta: dict[str, float]) -> float:
        if self._program is None:
            self._adapter = get_adapter(self.game)
            self._program = load_program(self.source, self.game)
        return evaluate(self._adapter, self._program, theta, max_repair_frac=self.max_repair_frac).exploitability


def resolve_program(game: str, program: str) -> Path:
    """Accept a path, or a bare name looked up in programs/<game>/."""
    path = Path(program)
    if path.is_file():
        return path
    candidate = PROGRAMS_DIR / game / (program if program.endswith(".py") else program + ".py")
    if candidate.is_file():
        return candidate
    raise FileNotFoundError(f"no program {program!r} (tried {path} and {candidate})")


def check_tuner_kwargs(tuner: str, kwargs: dict) -> None:
    # Fail loudly instead of letting e.g. --sigma0 be silently ignored by random search.
    accepted = set(inspect.signature(get_tuner(tuner)).parameters)
    bad = sorted(set(kwargs) - accepted)
    if bad:
        raise ValueError(f"tuner {tuner!r} does not accept {bad}")


def run_one(
    game: str,
    program: str,
    tuner: str,
    budget: int,
    seed: int,
    tuner_kwargs: dict | None = None,
    max_repair_frac: float | None = DEFAULT_MAX_REPAIR_FRAC,
) -> dict:
    """Tune one program; return a JSON-friendly summary plus the full history.

    `max_repair_frac` is passed to evaluate in the objective (None disables it).
    """
    tuner_kwargs = dict(tuner_kwargs or {})
    check_tuner_kwargs(tuner, tuner_kwargs)
    adapter = get_adapter(game)
    path = resolve_program(game, program)
    prog = load_program(path, game)
    uniform = uniform_exploitability(adapter)
    theta0 = prog.init_theta()

    objective = ProgramObjective(game, prog.source, max_repair_frac)
    # Reuse the already loaded objects in the parent; __reduce__ omits them
    # when the objective is sent to scoring workers.
    objective._adapter, objective._program = adapter, prog

    start = time.perf_counter()
    result = run_tuner(tuner, objective, prog.params, budget, seed, x0=theta0, **tuner_kwargs)
    wall = time.perf_counter() - start

    # Tuners evaluate x0 first, so history[0] is Expl(theta_init) at no extra cost.
    expl_init = result.history[0]["value"]
    gaps = compute_gaps(expl_init, result.best_value)
    # Without the limit, so the tuned θ's repair fraction is always measured.
    tuned = evaluate(adapter, prog, result.best_theta)
    return {
        "game": game,
        "program": prog.name,
        "program_path": str(path.resolve().relative_to(ROOT)) if path.resolve().is_relative_to(ROOT) else str(path),
        "tuner": tuner,
        "tuner_kwargs": tuner_kwargs,
        "budget": budget,
        "seed": seed,
        "n_params": len(prog.params),
        "uniform_exploitability": uniform,
        "expl_init": gaps.expl_init,
        "expl_init_normalized": gaps.expl_init / uniform,
        "expl_tuned": gaps.expl_tuned,
        "expl_tuned_normalized": gaps.expl_tuned / uniform,
        "parameter_gap": gaps.parameter_gap,
        "structure_gap": gaps.structure_gap,
        "parameter_gap_frac": gaps.parameter_gap_frac,
        "tuned_valid": tuned.valid,
        "tuned_n_repaired": tuned.n_repaired,
        "tuned_repair_frac": tuned.repair_frac,
        "max_repair_frac": max_repair_frac,
        "n_evals": result.n_evals,
        "wall_time_s": wall,
        "theta_init": theta0,
        "theta_star": result.best_theta,
        "history": result.history,
    }
