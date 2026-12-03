"""Does a bigger tuning budget move the Leduc plateaus?

Runs each program with many seeds at a large budget and reads the best-so-far
exploitability at intermediate checkpoints from the same run (a run's first k
evaluations are what a budget-k run would do, apart from the final truncated
generation). If medians keep dropping with budget, Phase 0's structure gaps were
inflated by the tuner; if they stay flat, the plateaus are structural.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_tune import ROOT, run_one  # noqa: E402
from capstrat.resources import resolve_workers

CHECKPOINTS = (1000, 2000, 5000)


def best_so_far(history: list[dict], k: int) -> float:
    return min(h["value"] for h in history[:k])


def job(args: tuple) -> dict:
    program, tuner, budget, seed = args
    s = run_one("leduc", program, tuner, budget, seed)
    return {
        "program": program,
        "tuner": tuner,
        "seed": seed,
        "uniform": s["uniform_exploitability"],
        "expl_init": s["expl_init"],
        "checkpoints": {k: best_so_far(s["history"], k) for k in CHECKPOINTS if k <= budget},
        "theta_star": s["theta_star"],
        "wall_time_s": s["wall_time_s"],
    }


def summarize(rows: list[dict]) -> str:
    lines = [
        "| program | tuner | seeds | " + " | ".join(f"median [min, max] @{k}" for k in CHECKPOINTS) + " |",
        "|---|---|---:|" + "---|" * len(CHECKPOINTS),
    ]
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault((r["program"], r["tuner"]), []).append(r)
    for (program, tuner), rs in sorted(groups.items()):
        cells = []
        for k in CHECKPOINTS:
            vals = [r["checkpoints"][k] for r in rs if k in r["checkpoints"]]
            cells.append(f"{statistics.median(vals):.4f} [{min(vals):.4f}, {max(vals):.4f}]" if vals else "-")
        lines.append(f"| {program} | {tuner} | {len(rs)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--programs", nargs="+", default=["equity_rich", "soft_threshold"])
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--cem-seeds", type=int, default=5)
    p.add_argument("--budget", type=int, default=max(CHECKPOINTS))
    p.add_argument("--workers", type=int, help="tuning processes (default: available CPUs minus one)")
    args = p.parse_args()
    args.workers = resolve_workers(args.workers)

    jobs = [(prog, "cma", args.budget, s) for prog in args.programs for s in range(args.seeds)]
    jobs += [(prog, "cem", args.budget, s) for prog in args.programs for s in range(args.cem_seeds)]
    with ProcessPoolExecutor(max_workers=min(args.workers, max(1, len(jobs)))) as pool:
        rows = list(pool.map(job, jobs))

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / "budget_check.json").write_text(json.dumps(rows, indent=1))
    table = summarize(rows)
    (out / "budget_check.md").write_text(table + "\n")
    print(table)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
