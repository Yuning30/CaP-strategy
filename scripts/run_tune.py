"""Tune one strategy program's PARAMS to minimize exact exploitability.

    uv run python scripts/run_tune.py --game kuhn --program equilibrium_family
    uv run python scripts/run_tune.py --config configs/kuhn_equilibrium_cma.yaml --seed 3

Writes results/<timestamp>_<game>_<program>_<tuner>_s<seed>/ with config.yaml,
history.jsonl, summary.json and convergence.png. `run_one` (capstrat.tune.runner)
is shared with phase0_report.py, run_e1.py and the outer loop, so they all
compute gaps the same way.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import yaml

from capstrat.games import GAMES
from capstrat.tune.runner import (  # noqa: F401  (re-exported for run_e1 and phase0_report)
    DEFAULT_MAX_REPAIR_FRAC,
    PROGRAMS_DIR,
    ROOT,
    check_tuner_kwargs,
    resolve_program,
    run_one,
)

DEFAULTS = {"tuner": "cma", "budget": 1000, "seed": 0, "out": "results/", "max_repair_frac": DEFAULT_MAX_REPAIR_FRAC}
# Tuner options exposed as flags; each is passed on only when set.
TUNER_OPTS = {"sigma0": float, "popsize": int, "elite_frac": float, "smoothing": float, "noise0": float, "n_jobs": int}


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True, timeout=10
        )
        return out.stdout.strip() or "uncommitted"
    except (OSError, subprocess.SubprocessError):
        return "uncommitted"  # no git, or a branch with no commits yet


def plot_convergence(history: list[dict], uniform: float, title: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Log axis: exploitability can hit exactly 0, so floor it for display only.
    floor = 1e-10
    values = [max(h["value"], floor) for h in history]
    best, cur = [], math.inf
    for v in values:
        cur = min(cur, v)
        best.append(cur)
    x = range(1, len(values) + 1)

    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=120)
    ax.scatter(x, values, s=6, color="#b9b8b2", linewidths=0, label="each evaluation", zorder=1)
    ax.plot(x, best, color="#2a78d6", linewidth=2, label="best so far", zorder=3)
    ax.axhline(uniform, color="#52514e", linewidth=1, linestyle="--", zorder=2)
    ax.annotate("uniform random", xy=(len(values), uniform), xytext=(-4, 4), textcoords="offset points",
                ha="right", va="bottom", fontsize=8, color="#52514e")
    ax.set_yscale("log")
    ax.set_xlabel("evaluation")
    ax.set_ylabel("exploitability (chips, log scale)")
    ax.set_title(title, fontsize=10, loc="left")
    ax.grid(True, which="major", axis="y", color="#e6e5e0", linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper right", bbox_to_anchor=(1.0, 0.92))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def write_run_dir(summary: dict, config: dict, out_root: Path) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = out_root / f"{stamp}_{summary['game']}_{summary['program']}_{summary['tuner']}_s{summary['seed']}"
    run_dir.mkdir(parents=True, exist_ok=False)

    (run_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    uniform = summary["uniform_exploitability"]
    best = math.inf
    with open(run_dir / "history.jsonl", "w") as f:
        for i, h in enumerate(summary["history"]):
            best = min(best, h["value"])
            row = {"eval": i, "value": h["value"], "normalized": h["value"] / uniform, "best_so_far": best, "theta": h["theta"]}
            f.write(json.dumps(row) + "\n")
    brief = {k: v for k, v in summary.items() if k != "history"}
    (run_dir / "summary.json").write_text(json.dumps(brief, indent=2) + "\n")
    title = f"{summary['game']} / {summary['program']} / {summary['tuner']} / seed {summary['seed']}"
    plot_convergence(summary["history"], uniform, title, run_dir / "convergence.png")
    return run_dir


def print_summary(s: dict) -> None:
    theta = ", ".join(f"{k}={v:.4g}" for k, v in s["theta_star"].items())
    print(f"{s['game']} / {s['program']} ({s['n_params']} params) / {s['tuner']} / seed {s['seed']}")
    print(f"  Expl(theta_init) : {s['expl_init']:.6g}  (normalized {s['expl_init_normalized']:.4g})")
    print(f"  Expl(theta*)     : {s['expl_tuned']:.6g}  (normalized {s['expl_tuned_normalized']:.4g})")
    print(f"  parameter gap    : {s['parameter_gap']:.6g}  ({100 * s['parameter_gap_frac']:.1f}% of init)")
    print(f"  structure gap    : {s['structure_gap']:.6g}")
    print(f"  n_evals {s['n_evals']}, wall time {s['wall_time_s']:.1f}s, tuned repair_frac {s['tuned_repair_frac']:.4f}")
    print(f"  theta* : {theta}")


def _repair_frac_arg(text: str) -> float | None:
    return None if text.lower() in ("none", "off") else float(text)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    # Two-pass parse: YAML values become defaults, so explicit flags still win.
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config")
    known, _ = pre.parse_known_args(argv)

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", help="YAML file whose keys mirror these flags")
    p.add_argument("--game", choices=GAMES)
    p.add_argument("--program", help="path, or name under programs/<game>/")
    p.add_argument("--tuner", choices=["cma", "cem", "random"])
    p.add_argument("--budget", type=int)
    p.add_argument("--seed", type=int)
    p.add_argument("--out", help="root directory for run folders")
    p.add_argument(
        "--max-repair-frac",
        type=_repair_frac_arg,
        help=f"penalize θ whose outputs need repair at more than this fraction of infostates "
        f"(default {DEFAULT_MAX_REPAIR_FRAC}; 'none' disables)",
    )
    for name, typ in TUNER_OPTS.items():
        p.add_argument("--" + name.replace("_", "-"), dest=name, type=typ, default=None,
                       help="parallel CMA candidate workers (default 1)" if name == "n_jobs" else None)
    p.set_defaults(**DEFAULTS)

    if known.config:
        cfg = yaml.safe_load(Path(known.config).read_text()) or {}
        valid = {a.dest for a in p._actions} - {"help", "config"}
        unknown = sorted(set(cfg) - valid)
        if unknown:
            p.error(f"unknown keys in {known.config}: {unknown}")
        p.set_defaults(**cfg)

    args = p.parse_args(argv)
    if not args.game or not args.program:
        p.error("--game and --program are required (on the command line or in --config)")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    tuner_kwargs = {k: getattr(args, k) for k in TUNER_OPTS if getattr(args, k) is not None}
    try:
        summary = run_one(
            args.game, args.program, args.tuner, args.budget, args.seed, tuner_kwargs, args.max_repair_frac
        )
    except (ValueError, FileNotFoundError) as e:  # bad flags or a program that fails to load
        print(f"error: {e}", file=sys.stderr)
        return 2

    config = {k: v for k, v in vars(args).items() if v is not None}
    config["program_path"] = summary["program_path"]
    config["git_commit"] = git_commit()
    run_dir = write_run_dir(summary, config, Path(args.out))
    print_summary(summary)
    print(f"  wrote {run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
