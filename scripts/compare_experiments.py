"""Compare source-verified paired starts, with deterministic bootstrap CIs.

    uv run python scripts/compare_experiments.py baseline/report.json variant/report.json \
        --baseline-arm full --variant-arm full --out results/comparisons/memory
    uv run python scripts/compare_experiments.py run/report.json run/report.json \
        --baseline-arm tune_score --variant-arm full --out results/comparisons/leaks

Use arm `e1` on both sides for round-zero/E1 comparisons. Artifact-root options
locate saved starting programs when a report directory has moved. Source files
are read and hashed; strategy code is never executed. Exit 2 means at least one
requested game has no valid pairs; partial exclusions remain visible in output.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from capstrat.analysis.paired import compare_reports, render_markdown


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("variant", type=Path)
    parser.add_argument("--baseline-arm", default="full")
    parser.add_argument("--variant-arm", default="full")
    parser.add_argument("--baseline-root", type=Path)
    parser.add_argument("--variant-root", type=Path)
    parser.add_argument("--games", nargs="+")
    parser.add_argument("--resamples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True, help="directory for comparison.json and comparison.md")
    args = parser.parse_args(argv)
    if args.resamples < 1 or args.seed < 0:
        parser.error("--resamples must be positive and --seed nonnegative")
    try:
        result = compare_reports(
            args.baseline, args.variant, baseline_arm=args.baseline_arm, variant_arm=args.variant_arm,
            baseline_root=args.baseline_root, variant_root=args.variant_root, games=args.games,
            resamples=args.resamples, seed=args.seed,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    (args.out / "comparison.md").write_text(render_markdown(result))
    print(f"wrote {args.out / 'comparison.md'} and comparison.json")
    for game, summary in result["games"].items():
        print(f"  {game}: {summary['n_pairs']}/{summary['n_candidates']} paired starts; {len(summary['excluded'])} excluded")
    return 0 if result["games"] and all(game["n_pairs"] for game in result["games"].values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
