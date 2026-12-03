"""Verify frozen design studies and compare their paired effects across models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from capstrat.analysis.model_robustness import compare_design_models, render_markdown


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, epilog="Current decisions require stable execution of the current repository code. Older results remain historical evidence and need a current-code rerun.")
    parser.add_argument("runs", nargs="+", type=Path, help="prepared model run directories containing manifest.json and terminal result.json")
    parser.add_argument("--out", type=Path, required=True, help="new report directory; existing directories are not overwritten")
    parser.add_argument("--no-interactions", action="store_true", help="omit exploratory pairwise model-effect interactions")
    args = parser.parse_args(argv)
    try:
        if args.out.exists():
            raise ValueError("output directory already exists")
        result = compare_design_models(args.runs, interactions=not args.no_interactions)
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as error:
        print(f"Comparison rejected: {error}")
        return 2
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "model_robustness.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    (args.out / "model_robustness.md").write_text(render_markdown(result))
    print(f"{result['label']}: {result['n_models']} model runs; report in {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
