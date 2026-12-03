"""CPU worker defaults shared by experiment entry points."""

from __future__ import annotations

import os
from numbers import Integral


def available_cpu_count() -> int:
    """Logical CPUs available to this process, respecting Linux affinity."""
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        return max(1, os.cpu_count() or 1)


def _positive_integer(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def default_workers(n_jobs: int = 1) -> int:
    """Leave one CPU free and share the remaining CPUs among nested tuners.

    n_jobs is the requested inner pool size. Using it rather than a particular
    program's population gives a conservative default across mixed programs.
    """
    n_jobs = _positive_integer(n_jobs, "n_jobs")
    return max(1, max(1, available_cpu_count() - 1) // n_jobs)


def resolve_workers(workers: int | None, n_jobs: int = 1) -> int:
    """Choose a default only when unspecified; retain explicit worker counts."""
    _positive_integer(n_jobs, "n_jobs")
    return default_workers(n_jobs) if workers is None else _positive_integer(workers, "workers")
