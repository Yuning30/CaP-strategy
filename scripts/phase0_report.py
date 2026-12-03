"""Phase 0 report: tune every hand-written program and compare tuners.

    uv run python scripts/phase0_report.py            # full: 5 seeds x 1000 evals
    uv run python scripts/phase0_report.py --quick    # smoke test

1. Every program in programs/kuhn and programs/leduc, tuned with cma.
2. cma vs cem vs random on each game's richest non-full program.
Writes results/phase0_report.md and results/phase0_report.json.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

from run_tune import PROGRAMS_DIR, git_commit, run_one

from capstrat.eval import uniform_exploitability
from capstrat.games import get_adapter
from capstrat.resources import resolve_workers

GAMES = ("kuhn", "leduc")
# "Richest" means most expressive structure, not most params: in Kuhn the
# equilibrium family is the only non-full program that can reach 0.
COMPARE_PROGRAM = {"kuhn": "equilibrium_family", "leduc": "equity_rich"}
COMPARE_TUNERS = ("cma", "cem", "random")


def _job(key: tuple) -> tuple:
    game, program, tuner, seed, budget = key
    s = run_one(game, program, tuner, budget, seed)
    s.pop("history")  # keep the JSON small; run_tune.py writes full histories
    return key, s


def fmt(x: float) -> str:
    return f"{x:.3e}" if abs(x) < 1e-3 and x != 0 else f"{x:.4f}"


def aggregate(runs: list[dict]) -> dict:
    best = [r["expl_tuned"] for r in runs]
    return {
        "n_params": runs[0]["n_params"],
        "expl_init": runs[0]["expl_init"],
        "median": statistics.median(best),
        "min": min(best),
        "max": max(best),
        "normalized_median": statistics.median(r["expl_tuned_normalized"] for r in runs),
        "param_gap_frac_median": statistics.median(r["parameter_gap_frac"] for r in runs),
        "wall_median_s": statistics.median(r["wall_time_s"] for r in runs),
        "wall_max_s": max(r["wall_time_s"] for r in runs),
        "seeds": [r["seed"] for r in runs],
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--quick", action="store_true", help="2 seeds, budget 100 (smoke test)")
    p.add_argument("--seeds", type=int, help="seeds per program (default 5, quick 2)")
    p.add_argument("--compare-seeds", type=int, help="seeds per tuner in the comparison (default 3, quick 2)")
    p.add_argument("--budget", type=int, help="evaluations per run (default 1000, quick 100)")
    p.add_argument("--workers", type=int, help="tuning processes (default: available CPUs minus one)")
    p.add_argument("--out", default="results/")
    args = p.parse_args(argv)
    args.workers = resolve_workers(args.workers)

    seeds = args.seeds or (2 if args.quick else 5)
    compare_seeds = args.compare_seeds or (2 if args.quick else 3)
    budget = args.budget or (100 if args.quick else 1000)

    programs = {g: sorted(f.stem for f in (PROGRAMS_DIR / g).glob("*.py")) for g in GAMES}
    main_keys = [(g, prog, "cma", s, budget) for g in GAMES for prog in programs[g] for s in range(seeds)]
    compare_keys = [
        (g, COMPARE_PROGRAM[g], t, s, budget) for g in GAMES for t in COMPARE_TUNERS for s in range(compare_seeds)
    ]
    # Runs are deterministic given the key, so shared cma runs are computed once.
    keys = list(dict.fromkeys(main_keys + compare_keys))

    print(f"{len(keys)} runs, budget {budget}, {args.workers} workers", flush=True)
    start = time.perf_counter()
    results: dict[tuple, dict] = {}
    with ProcessPoolExecutor(max_workers=min(args.workers, len(keys))) as pool:
        for key, s in pool.map(_job, keys):
            results[key] = s
            print(f"  {key[0]:6s} {key[1]:24s} {key[2]:6s} s{key[3]}  {fmt(s['expl_tuned'])}  {s['wall_time_s']:.1f}s", flush=True)
    total = time.perf_counter() - start

    table = {
        g: {prog: aggregate([results[(g, prog, "cma", s, budget)] for s in range(seeds)]) for prog in programs[g]}
        for g in GAMES
    }
    compare = {
        g: {t: aggregate([results[(g, COMPARE_PROGRAM[g], t, s, budget)] for s in range(compare_seeds)]) for t in COMPARE_TUNERS}
        for g in GAMES
    }
    uniform = {g: uniform_exploitability(get_adapter(g)) for g in GAMES}

    meta = {
        "date": datetime.now().isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "quick": args.quick,
        "budget": budget,
        "seeds": seeds,
        "compare_seeds": compare_seeds,
        "workers": args.workers,
        "total_wall_s": total,
        "uniform_exploitability": uniform,
        "compare_program": COMPARE_PROGRAM,
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {"meta": meta, "programs": table, "tuner_comparison": compare,
              "runs": [results[k] for k in keys]}
    (out / "phase0_report.json").write_text(json.dumps(report, indent=2) + "\n")
    (out / "phase0_report.md").write_text(render_md(meta, table, compare))
    print(f"wrote {out / 'phase0_report.md'} and {out / 'phase0_report.json'} in {total:.0f}s")
    return 0


def render_md(meta: dict, table: dict, compare: dict) -> str:
    lines = [
        "# Phase 0 report",
        "",
        f"Generated {meta['date']} (commit `{meta['git_commit']}`). "
        f"Budget {meta['budget']} evaluations per run; exploitability in chips (raw), "
        "normalized = raw / uniform-random exploitability "
        f"(kuhn {meta['uniform_exploitability']['kuhn']:.4f}, leduc {meta['uniform_exploitability']['leduc']:.4f}).",
        f"Runs used {meta['workers']} parallel workers, so wall times are upper bounds on single-process times.",
        "",
        f"## Programs (cma, {meta['seeds']} seeds)",
        "",
        "| game | program | #params | Expl(θ_init) | median Expl(θ*) [min, max] | normalized | param gap frac | median wall s |",
        "|---|---|---:|---:|---|---:|---:|---:|",
    ]
    for g, progs in table.items():
        for prog, a in progs.items():
            lines.append(
                f"| {g} | {prog} | {a['n_params']} | {fmt(a['expl_init'])} | "
                f"{fmt(a['median'])} [{fmt(a['min'])}, {fmt(a['max'])}] | {fmt(a['normalized_median'])} | "
                f"{a['param_gap_frac_median']:.3f} | {a['wall_median_s']:.1f} |"
            )
    lines += [
        "",
        f"## Tuner comparison ({meta['compare_seeds']} seeds)",
        "",
        "| game | program | tuner | median Expl(θ*) [min, max] | normalized | param gap frac | median wall s |",
        "|---|---|---|---|---:|---:|---:|",
    ]
    for g, tuners in compare.items():
        for t, a in tuners.items():
            lines.append(
                f"| {g} | {meta['compare_program'][g]} | {t} | {fmt(a['median'])} [{fmt(a['min'])}, {fmt(a['max'])}] | "
                f"{fmt(a['normalized_median'])} | {a['param_gap_frac_median']:.3f} | {a['wall_median_s']:.1f} |"
            )
    lp = meta["compare_program"]["leduc"]
    a = table["leduc"].get(lp)
    if a is not None:
        lines += [
            "",
            "## Leduc speed",
            "",
            f"cma, {meta['budget']} evaluations on `{lp}`: median {a['wall_median_s']:.1f}s, "
            f"max {a['wall_max_s']:.1f}s over {len(a['seeds'])} seeds (exit criterion: <= 600s).",
        ]
    lines += ["", f"Total report wall time: {meta['total_wall_s']:.0f}s.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    sys.exit(main())
