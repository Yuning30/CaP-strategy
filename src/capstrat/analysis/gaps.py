"""Decompose a program's exploitability into parameter and structure gaps.

parameter_gap: how much exploitability tuning θ removed (init -> tuned).
structure_gap: what is left after tuning, attributed to the program's
structure, since no θ within its PARAMS bounds did better (up to the tuner).
"""

from __future__ import annotations

from dataclasses import dataclass

# Tuners evaluate x0 first, so expl_tuned <= expl_init must hold exactly; the
# slack only absorbs float noise from recomputing exploitability separately.
_TOL = 1e-12


@dataclass(frozen=True)
class GapResult:
    expl_init: float
    expl_tuned: float
    parameter_gap: float
    structure_gap: float
    parameter_gap_frac: float


def compute_gaps(expl_init: float, expl_tuned: float) -> GapResult:
    expl_init, expl_tuned = float(expl_init), float(expl_tuned)
    if expl_tuned > expl_init + _TOL:
        raise ValueError(
            f"tuned exploitability {expl_tuned} exceeds initial {expl_init}; "
            "the tuner must evaluate x0 first, so this indicates a bug or a non-deterministic objective"
        )
    parameter_gap = expl_init - expl_tuned
    frac = parameter_gap / expl_init if expl_init != 0 else 0.0
    return GapResult(
        expl_init=expl_init,
        expl_tuned=expl_tuned,
        parameter_gap=parameter_gap,
        structure_gap=expl_tuned,
        parameter_gap_frac=frac,
    )
