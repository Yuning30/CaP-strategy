"""Benchmark exact evaluation and deterministic parallel CMA on fixed programs.

    uv run python scripts/bench_eval.py
    uv run python scripts/bench_eval.py --games leduc --repeats 10 --budget 100 --jobs 1 4
    uv run python scripts/bench_eval.py --skip-tuning --profile results/task1/profiles

The first evaluate includes cold game/table setup. Warm timings exclude it and
exclude cProfile overhead. Tuning throughput includes process startup and each
worker's game cache initialization. Parallel histories must exactly match serial.
"""

from __future__ import annotations

import argparse
import cProfile
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import io
import json
import math
import os
from pathlib import Path
import platform
import pstats
import statistics
import subprocess
import sys
import time

# Set defaults before NumPy is imported by the research package. Explicit user
# thread settings take precedence and are included in the benchmark metadata.
BLAS_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
for _name in BLAS_ENV:
    os.environ.setdefault(_name, "1")

from run_tune import git_commit

from capstrat.eval import evaluate
from capstrat.games import GAMES, get_adapter
from capstrat.program import load_program
from capstrat.resources import available_cpu_count
from capstrat.tune.runner import DEFAULT_MAX_REPAIR_FRAC, ROOT, resolve_program, run_one


def positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def history_hash(history: list[dict]) -> str:
    """Digest all ordered proposals and values; excludes wall-clock metadata."""
    data = json.dumps(history, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def initial_population(program, popsize: int | None) -> int:
    dimension = sum(p.high > p.low for p in program.params.values())
    return popsize if popsize is not None else 4 + int(3 * math.log(max(2, dimension)))


def parse_jobs(labels: list[str], cpus: int) -> list[tuple[str, int]]:
    out: dict[int, list[str]] = {1: []}  # always establish the serial reference
    for label in labels:
        n_jobs = cpus if label == "all" else positive_int(label)
        out.setdefault(n_jobs, []).append(label)
    return [("/".join(names) if names else "1 (reference)", n_jobs) for n_jobs, names in out.items()]


def measure_evaluate(game: str, path: Path, repeats: int, warmup: int, profile_dir: Path | None) -> tuple[dict, object]:
    setup_start = time.perf_counter()
    adapter = get_adapter(game)
    program = load_program(path, game)
    theta = program.init_theta()
    setup_s = time.perf_counter() - setup_start

    def once():
        result = evaluate(adapter, program, theta, max_repair_frac=DEFAULT_MAX_REPAIR_FRAC)
        if not result.valid or not math.isfinite(result.exploitability):
            raise ValueError(f"invalid benchmark program for {game}: {result.error}")
        return result

    start = time.perf_counter()
    cold = once()
    cold_s = time.perf_counter() - start
    for _ in range(warmup):
        once()
    times_ms = []
    for _ in range(repeats):
        start = time.perf_counter()
        result = once()
        times_ms.append((time.perf_counter() - start) * 1000)
        if result.exploitability != cold.exploitability:
            raise ValueError(f"fixed-theta evaluation changed between repetitions for {game}")
    summary = {
        "program": str(path.resolve().relative_to(ROOT)) if path.resolve().is_relative_to(ROOT) else str(path.resolve()),
        "program_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "n_params": len(program.params),
        "load_program_adapter_s": setup_s,
        "cold_evaluate_s": cold_s,
        "warm_evaluate_ms_mean": statistics.mean(times_ms),
        "warm_evaluate_ms_median": statistics.median(times_ms),
        "warm_evaluate_ms_min": min(times_ms),
        "warm_evaluate_ms_max": max(times_ms),
        "repeats": repeats,
        "warmup": warmup,
        "exploitability": cold.exploitability,
        "normalized": cold.normalized,
        "n_infostates": cold.n_infostates,
        "repair_frac": cold.repair_frac,
    }
    if profile_dir is not None:
        profile_dir.mkdir(parents=True, exist_ok=True)
        profiler = cProfile.Profile()
        profiler.enable()
        for _ in range(repeats):
            once()
        profiler.disable()
        binary = profile_dir / f"{game}.pstats"
        profiler.dump_stats(str(binary))
        stream = io.StringIO()
        pstats.Stats(profiler, stream=stream).sort_stats("cumulative").print_stats(50)
        (profile_dir / f"{game}.txt").write_text(stream.getvalue())
        summary["profile"] = str(binary)
    return summary, program


def benchmark_tuning(game: str, path: Path, program, jobs: list[tuple[str, int]], budget: int, seed: int,
                     popsize: int | None) -> list[dict]:
    population = initial_population(program, popsize)
    reference_hash = None
    rows = []
    for label, n_jobs in jobs:
        kwargs = {"n_jobs": n_jobs}
        if popsize is not None:
            kwargs["popsize"] = popsize
        start = time.perf_counter()
        result = run_one(game, str(path), "cma", budget, seed, kwargs)
        elapsed = time.perf_counter() - start
        digest = history_hash(result["history"])
        if n_jobs == 1:
            reference_hash = digest
        if result["n_evals"] != budget:
            raise ValueError(f"{game} CMA used {result['n_evals']} evaluations, expected {budget}")
        row = {
            "job_request": label,
            "n_jobs": n_jobs,
            "effective_workers": min(n_jobs, population, max(1, budget - 1)),
            "initial_population": population,
            "budget": budget,
            "seed": seed,
            "wall_s": elapsed,
            "tuner_wall_s": result["wall_time_s"],
            "evaluations_per_second": result["n_evals"] / elapsed,
            "n_evals": result["n_evals"],
            "expl_tuned": result["expl_tuned"],
            "expl_tuned_normalized": result["expl_tuned_normalized"],
            "history_sha256": digest,
            "matches_serial_history": digest == reference_hash,
        }
        rows.append(row)
        print(f"  {game:12s} jobs={label:13s} pool={row['effective_workers']:3d} "
              f"{row['evaluations_per_second']:8.2f} eval/s  {elapsed:8.2f}s  "
              f"history={'identical' if row['matches_serial_history'] else 'MISMATCH'}", flush=True)
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--games", nargs="+", choices=GAMES, default=["leduc", "liars_dice", "goofspiel"])
    parser.add_argument("--program", default="soft_threshold", help="program name shared by all games, or a path")
    parser.add_argument("--repeats", type=positive_int, default=30, help="warm evaluate measurements per game")
    parser.add_argument("--warmup", type=positive_int, default=3, help="untimed calls after the first cold evaluate")
    parser.add_argument("--budget", type=positive_int, default=1000, help="exact CMA evaluation budget per job setting")
    parser.add_argument("--jobs", nargs="+", default=["1", "4", "16", "all"], help="positive process counts or 'all'")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--popsize", type=positive_int, help="override initial CMA population")
    parser.add_argument("--skip-tuning", action="store_true", help="measure evaluate only")
    parser.add_argument("--profile", "--profile-dir", dest="profile_dir", type=Path, help="directory for warm cProfile .pstats/.txt")
    parser.add_argument("--out", type=Path, default=Path("results/task1/bench_eval.json"), help="JSON result path")
    args = parser.parse_args(argv)
    cpus = available_cpu_count()
    try:
        jobs = parse_jobs(args.jobs, cpus)
    except (ValueError, argparse.ArgumentTypeError) as error:
        parser.error(f"invalid --jobs: {error}")
    status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True)
    metadata = {
        "date_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(),
        "working_tree_dirty": bool(status.stdout.strip()) if status.returncode == 0 else None,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "available_cpus": cpus,
        "packages": {name: importlib.metadata.version(name) for name in ("open_spiel", "numpy", "cma")},
        "blas_threads": {name: os.environ[name] for name in BLAS_ENV},
        "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in (
            Path(__file__).resolve(), ROOT / "src/capstrat/eval/exploitability.py",
            ROOT / "src/capstrat/tune/cma_tuner.py", ROOT / "src/capstrat/tune/runner.py",
        )},
        "tuning_time_scope": "includes process startup and worker cache initialization",
        "worker_cap": "min(requested n_jobs, initial population, budget-1); retained across restarts",
        "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    }
    report = {"meta": metadata, "games": {}, "all_histories_match_serial": None if args.skip_tuning else True}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for game in args.games:
        path = resolve_program(game, args.program)
        measurements, program = measure_evaluate(game, path, args.repeats, args.warmup, args.profile_dir)
        print(f"{game:12s} cold {measurements['cold_evaluate_s']:.3f}s; "
              f"warm mean {measurements['warm_evaluate_ms_mean']:.3f} ms/evaluate "
              f"(median {measurements['warm_evaluate_ms_median']:.3f})", flush=True)
        tuning = [] if args.skip_tuning else benchmark_tuning(game, path, program, jobs, args.budget, args.seed, args.popsize)
        report["games"][game] = {"evaluate": measurements, "tuning": tuning}
        if not args.skip_tuning:
            report["all_histories_match_serial"] &= all(row["matches_serial_history"] for row in tuning)
        # Preserve completed games if a later one fails or is interrupted.
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"wrote {args.out}", flush=True)
    return 1 if report["all_histories_match_serial"] is False else 0


if __name__ == "__main__":
    sys.exit(main())
