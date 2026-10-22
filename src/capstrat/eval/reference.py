"""CFR+ reference points: equilibrium distributions and exploitability after n iterations.

Both are deterministic functions of (game, iterations), so they are computed
once and cached on disk: the equilibrium slots as .npy, the reference
exploitabilities in one JSON file shared by all games.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pyspiel

from capstrat.eval.exploitability import _table
from capstrat.eval.leaks import _tree, slots_exploitability
from capstrat.games.base import GameAdapter

#: CFR+ iteration counts drawn as reference lines in experiment plots.
REFERENCE_ITERATIONS = (10, 30, 100)


def _slug(adapter: GameAdapter) -> str:
    return "".join(c if c.isalnum() else "_" for c in adapter.openspiel_name).strip("_")


def _solve(adapter: GameAdapter, iterations: list[int]) -> dict[int, np.ndarray]:
    """CFR+ average policy, as leak-report slot probabilities, after each count in `iterations`."""
    tree = _tree(adapter)
    table = _table(adapter)
    solver = pyspiel.CFRPlusSolver(table.game)
    out: dict[int, np.ndarray] = {}
    done = 0
    for n in sorted(set(iterations)):
        for _ in range(n - done):
            solver.evaluate_and_update_policy()
        done = n
        avg = solver.tabular_average_policy().policy_table()  # a copy per call, so fetch it once
        sigma = np.zeros(tree.n_slots)
        for i, info in enumerate(table.infostates):
            probs = dict(avg[info.key])
            dist = np.array([max(0.0, probs.get(a, 0.0)) for a in info.legal_ids])
            total = dist.sum()
            dist = dist / total if total > 0 else np.full(len(dist), 1.0 / len(dist))
            sigma[tree.offset[i] : tree.offset[i] + len(dist)] = dist
        out[n] = sigma
    return out


def cfr_plus_slots(adapter: GameAdapter, iterations: int, cache_dir: str | Path | None = None) -> np.ndarray:
    """CFR+ average policy after `iterations`, in the leak-report slot layout (cached)."""
    path = Path(cache_dir) / f"{_slug(adapter)}_cfrplus_{iterations}.npy" if cache_dir is not None else None
    if path is not None and path.exists():
        sigma = np.load(path)
        if sigma.shape == (_tree(adapter).n_slots,):
            return sigma
    sigma = _solve(adapter, [iterations])[iterations]
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, sigma)
    return sigma


def cfr_plus_reference(
    adapter: GameAdapter, iterations=REFERENCE_ITERATIONS, cache_path: str | Path | None = None
) -> dict[int, dict[str, float]]:
    """{iterations: {"raw": ..., "normalized": ...}} for CFR+ after each count (cached in one JSON file)."""
    key = adapter.openspiel_name
    cache: dict = {}
    if cache_path is not None and Path(cache_path).exists():
        try:
            cache = json.loads(Path(cache_path).read_text())
        except (OSError, json.JSONDecodeError):
            cache = {}
    have = cache.get(key, {})
    missing = [n for n in iterations if str(n) not in have]
    if missing:
        uniform = _table(adapter).uniform_exploitability
        for n, sigma in _solve(adapter, missing).items():
            raw = slots_exploitability(adapter, sigma)
            have[str(n)] = {"raw": raw, "normalized": raw / uniform}
        cache[key] = have
        if cache_path is not None:
            path = Path(cache_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
            with os.fdopen(fd, "w") as f:
                json.dump(cache, f, indent=1, sort_keys=True)
            os.replace(tmp, path)
    return {n: have[str(n)] for n in iterations}
