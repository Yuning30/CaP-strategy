"""Paired experiment comparisons with starts, rather than tuning seeds, as units.

Reads unified experiment reports and legacy E1 reports. Pair identity is
game/start index plus an exact SHA256 check of the saved starting source.
Only literal PARAMS are inspected; analysis never executes strategy programs.
"""

from __future__ import annotations

import ast
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def bootstrap_median(values: list[float], *, resamples: int = 10_000, seed: int = 0) -> dict:
    """Percentile 95% bootstrap CI; one observation is one paired start.

    With fewer than two starts the CI is unavailable, rather than a misleading
    zero-width interval. The median itself remains available for one start.
    """
    if resamples < 1:
        raise ValueError("resamples must be positive")
    if any(_number(value) is None for value in values):
        raise ValueError("bootstrap values must be finite numbers")
    n = len(values)
    result = {"n": n, "median": float(np.median(values)) if n else None, "ci95": None}
    if n < 2:
        return result
    values_array = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    estimates = np.empty(resamples)
    # Bound temporary storage when comparing a larger collection of starts.
    batch_size = max(1, min(1024, 1_000_000 // n))
    for lo in range(0, resamples, batch_size):
        hi = min(lo + batch_size, resamples)
        indices = rng.integers(n, size=(hi - lo, n))
        estimates[lo:hi] = np.median(values_array[indices], axis=1)
    result["ci95"] = np.percentile(estimates, [2.5, 97.5]).tolist()
    return result


def _games(report: dict) -> dict:
    return report.get("e1", {}).get("games", report.get("games", {}))


def _protocol(report: dict, arm: str) -> dict:
    meta = report.get("meta", {})
    cfg = meta.get("config", {})
    seeds = cfg.get("seeds", meta.get("seeds"))
    # Current runners use range(seeds), not independently sampled seed IDs.
    seed_ids = list(range(seeds)) if isinstance(seeds, int) and not isinstance(seeds, bool) and seeds > 0 else None
    return {
        "budget": cfg.get("budget", meta.get("budget")),
        "seed_ids": seed_ids,
        "rounds": 0 if arm == "e1" else cfg.get("rounds"),
    }


def _source(path_text: str | None, report_path: Path, root: Path | None, game: str) -> dict:
    if not path_text:
        raise ValueError("missing start source path")
    recorded = Path(path_text)
    candidates = []
    if root is not None:
        # An explicit artifact root takes precedence over old absolute paths.
        # Recognize preserved directory suffixes and the unified report layout.
        parts = recorded.parts[1:] if recorded.is_absolute() else recorded.parts
        candidates.extend(root.joinpath(*parts[i:]) for i in range(max(1, len(parts) - 1)))
        candidates.extend([root / game / "starts" / recorded.name, root / recorded.name])
    else:
        candidates.extend([report_path.parent / game / "starts" / recorded.name])
        if recorded.is_absolute():
            candidates.append(recorded)
        else:
            candidates.extend(parent / recorded for parent in [report_path.parent, *report_path.parent.parents])
    existing = list(dict.fromkeys(path.resolve() for path in candidates if path.is_file()))
    if not existing:
        raise ValueError(f"start source unavailable: {path_text}; provide an artifact root if outputs moved")
    contents = {path: path.read_bytes() for path in existing}
    hashes = {hashlib.sha256(content).hexdigest() for content in contents.values()}
    if len(hashes) > 1:
        raise ValueError("ambiguous start source: resolved copies have different contents")
    path = existing[0]
    tree = ast.parse(contents[path].decode("utf-8"))
    declarations = [
        node.value for node in tree.body if isinstance(node, (ast.Assign, ast.AnnAssign))
        and any(isinstance(target, ast.Name) and target.id == "PARAMS"
                for target in (node.targets if isinstance(node, ast.Assign) else [node.target]))
    ]
    if len(declarations) != 1:
        raise ValueError("start source must contain one literal PARAMS assignment")
    params = ast.literal_eval(declarations[0])
    if not isinstance(params, dict):
        raise ValueError("start source PARAMS is not a mapping")
    theta = {name: spec["init"] for name, spec in params.items()}
    if any(_number(value) is None for value in theta.values()):
        raise ValueError("start source has a nonfinite or nonnumeric PARAMS init")
    return {"path": str(path), "sha256": next(iter(hashes)), "theta_init": theta}


def _complete_runs(runs: list[dict], protocol: dict, label: str) -> list[str]:
    issues = []
    seeds = [run.get("seed") for run in runs]
    if Counter(seeds) != Counter(protocol["seed_ids"] or []):
        issues.append(f"{label}: missing, duplicate or unexpected tuning seeds")
    for run in runs:
        if run.get("error"):
            issues.append(f"{label}: failed tuning seed {run.get('seed')}")
        elif run.get("budget") != protocol["budget"]:
            issues.append(f"{label}: per-seed budget differs from report config")
    return issues


def _sum_known(records: list[dict], key: str) -> float | None:
    values = [_number(record.get(key)) for record in records]
    return sum(values) if all(value is not None for value in values) else None


def _chain_metrics(chain: dict) -> dict:
    records = chain["records"]
    revisions = records[1:]
    late = [record for record in revisions if record.get("round", -1) >= 2]
    incumbent = _number(records[0].get("normalized"))
    regressions = []
    for record in revisions:
        value = _number(record.get("normalized")) if record.get("valid") else None
        if value is not None and incumbent is not None:
            if record.get("round", -1) >= 2:
                regressions.append(max(0.0, value - incumbent))
            if record.get("accepted"):
                incumbent = value
    tune_runs = [run for record in records for run in (record.get("tune_runs") or [])]
    elapsed = _number(chain.get("elapsed_seconds"))
    if elapsed is None:
        elapsed = _number(chain.get("wall_time_s"))
    metrics = {
        "acceptance_rate_ge2": sum(bool(record.get("accepted")) for record in late) / len(late) if late else None,
        "attempted_rounds_ge2": len(late),
        "accepted_rounds_ge2": sum(bool(record.get("accepted")) for record in late),
        "mean_regression_norm_ge2": float(np.mean(regressions)) if regressions else None,
        "max_regression_norm_ge2": max(regressions) if regressions else None,
        "valid_scored_rounds_ge2": len(regressions),
        "recorded_revision_cost_usd": _sum_known(revisions, "cost_usd"),
        "new_revision_cost_usd": _sum_known(revisions, "new_cost_usd"),
        "chain_wall_s": elapsed,
        "tuning_worker_seconds": _sum_known(tune_runs, "wall_time_s") if tune_runs else None,
    }
    return metrics


def _side(
    report: dict, report_path: Path, root: Path | None, game: str, index: int, arm: str, protocol: dict
) -> tuple[dict, list[str]]:
    rows = [row for row in _games(report).get(game, {}).get("programs", []) if row.get("sample_index") == index]
    result: dict = {"metrics": {}}
    issues = []
    if len(rows) != 1:
        return result, ["missing or duplicate starting-program row"]
    row = rows[0]
    if not row.get("valid"):
        issues.append("invalid starting program")
    try:
        identity = _source(row.get("code_path"), report_path, root, game)
        result["source"] = identity
        if row.get("theta_init") is not None and row["theta_init"] != identity["theta_init"]:
            issues.append("reported theta_init differs from source PARAMS init")
    except (OSError, ValueError, SyntaxError, KeyError, TypeError) as error:
        issues.append(f"source identity: {error}")
    if row.get("n_runs") != len(protocol["seed_ids"] or []):
        issues.append("round 0: incomplete tuning-run count")
    if row.get("n_failed_runs") != 0:
        issues.append("round 0: failed or unknown tuning-run count")

    if arm == "e1":
        result["final_normalized"] = _number(row.get("expl_star_best_norm"))
        result["initial_normalized"] = _number(row.get("expl_llm_norm"))
        result["seed_evidence"] = "configured range(seeds) plus complete run counts; E1 omits individual runs"
    else:
        chains = [chain for chain in report.get("chains", {}).get(game, {}).get(arm, []) if chain.get("start_index") == index]
        if len(chains) != 1:
            return result, issues + [f"missing or duplicate chain for arm {arm}"]
        chain = chains[0]
        records = chain.get("records", [])
        if not records or records[0].get("round") != 0:
            return result, issues + ["missing round-zero record"]
        try:
            chain_source = _source(chain.get("start_path") or records[0].get("code_path"), report_path, root, game)
            if result.get("source") and chain_source["sha256"] != result["source"]["sha256"]:
                issues.append("chain starting source differs from E1 starting source")
        except (OSError, ValueError, SyntaxError, KeyError, TypeError) as error:
            issues.append(f"chain source identity: {error}")
        # start_path still names the E1 input. The chain actually preserves
        # and evaluates a separate round_00.py; verify that artifact too.
        if records[0].get("code_path"):
            try:
                snapshot = _source(records[0]["code_path"], report_path, root, game)
                result["round_zero_snapshot"] = snapshot
                if result.get("source"):
                    if snapshot["theta_init"] != result["source"]["theta_init"]:
                        issues.append("round-zero snapshot PARAMS init differs from E1 starting source")
                    if snapshot["sha256"] != result["source"]["sha256"]:
                        issues.append("round-zero snapshot differs from E1 starting source")
            except (OSError, ValueError, SyntaxError, KeyError, TypeError) as error:
                issues.append(f"round-zero snapshot identity: {error}")
        if chain.get("rounds_planned") != protocol["rounds"]:
            issues.append("chain rounds_planned differs from report config")
        if chain.get("stopped") not in ("rounds", "patience"):
            issues.append(f"incomplete chain: stopped={chain.get('stopped')}")
        rounds = [record.get("round") for record in records]
        if rounds != list(range(len(records))):
            issues.append("missing, duplicate or unordered round records")
        if chain.get("stopped") == "rounds" and rounds[-1] != protocol["rounds"]:
            issues.append("chain stopped before its planned final round")
        if not records[0].get("valid"):
            issues.append("invalid round-zero record")
        tuning_expected = arm in ("full", "tune_score", "best_of_n", "population") or any(
            record.get("tune_runs") is not None for record in records
        )
        for record in records:
            runs = record.get("tune_runs")
            if runs is None and record.get("valid") and tuning_expected:
                issues.append(f"round {record.get('round')}: missing tuning records for a valid tuned program")
            if runs is not None:
                issues.extend(_complete_runs(runs, protocol, f"round {record.get('round')}"))
                if record.get("round") == 0 and result.get("source"):
                    if any(run.get("theta_init") != result["source"]["theta_init"] for run in runs if not run.get("error")):
                        issues.append("round 0: tuning theta_init differs from source PARAMS init")
        result["final_normalized"] = _number(records[-1].get("best_normalized"))
        result["initial_normalized"] = _number(records[0].get("normalized"))
        result["metrics"] = _chain_metrics(chain)
        result["stopped"] = chain.get("stopped")
        result["seed_evidence"] = "configured range(seeds), round-zero counts, and all present per-seed records"
    if result.get("final_normalized") is None or result.get("initial_normalized") is None:
        issues.append("missing or nonfinite exploitability")
    else:
        improvement = result["initial_normalized"] - result["final_normalized"]
        for metric, denominator, scale in (
            ("improvement_per_recorded_revision_dollar", "recorded_revision_cost_usd", 1),
            ("improvement_per_chain_hour", "chain_wall_s", 3600),
        ):
            cost = result["metrics"].get(denominator)
            result["metrics"][metric] = improvement * scale / cost if cost is not None and cost > 0 else None
    return result, issues


def _paired_stat(pairs: list[dict], key: str, resamples: int, seed: int) -> dict:
    def value(pair, side):
        return pair[side].get(key) if key == "final_normalized" else pair[side]["metrics"].get(key)

    complete = [pair for pair in pairs if _number(value(pair, "baseline")) is not None and _number(value(pair, "variant")) is not None]
    left = [value(pair, "baseline") for pair in complete]
    right = [value(pair, "variant") for pair in complete]
    stats = lambda values: bootstrap_median(values, resamples=resamples, seed=seed)
    return {
        "baseline": stats(left), "variant": stats(right),
        "variant_minus_baseline": stats([b - a for a, b in zip(left, right)]),
        "missing_start_indices": [pair["start_index"] for pair in pairs if pair not in complete],
    }


def compare_reports(
    baseline_path: str | Path, variant_path: str | Path, *, baseline_arm: str = "full", variant_arm: str = "full",
    baseline_root: str | Path | None = None, variant_root: str | Path | None = None,
    games: list[str] | None = None, resamples: int = 10_000, seed: int = 0,
) -> dict:
    """Compare source-verified starts; negative final differences favor variant.

    Protocol mismatches and exclusions are returned explicitly. No unmatched or
    invalid start contributes a fabricated value to the bootstrap distribution.
    """
    bootstrap_median([], resamples=resamples, seed=seed)  # validate options even with no pairs
    paths = [Path(baseline_path).resolve(), Path(variant_path).resolve()]
    reports = [json.loads(path.read_text()) for path in paths]
    arms = [baseline_arm, variant_arm]
    roots = [Path(root).resolve() if root else None for root in (baseline_root, variant_root)]
    protocols = [_protocol(report, arm) for report, arm in zip(reports, arms)]
    protocol_issues = []
    for side, protocol in zip(("baseline", "variant"), protocols):
        for key, minimum in (("budget", 1), ("rounds", 0)):
            value = protocol[key]
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < minimum):
                protocol_issues.append(f"{side}: invalid protocol {key}")
    for key in ("budget", "seed_ids", "rounds"):
        values = [protocol[key] for protocol in protocols]
        if any(value is None for value in values):
            protocol_issues.append(f"missing protocol {key}")
        elif values[0] != values[1]:
            protocol_issues.append(f"different protocol {key}: {values[0]} vs {values[1]}")
    chosen_games = sorted(set(games) if games is not None else set(_games(reports[0])) | set(_games(reports[1])))
    result = {
        "schema_version": 1,
        "difference": "variant minus baseline; negative final normalized exploitability favors variant",
        "pairing": "same game and start index, exact SHA256 source contents including PARAMS init",
        "bootstrap": {"unit": "starting program", "resamples": resamples, "seed": seed, "confidence": 0.95},
        "protocol": {"baseline": protocols[0], "variant": protocols[1], "issues": protocol_issues},
        "notes": [
            "Tuning seeds are combined by each runner's best-over-seeds metric; they are never independent bootstrap observations.",
            "Source hashes describe saved files at comparison time; old reports do not contain immutable historical source hashes.",
            "Incomplete/failed tuning records, source/protocol mismatches and spend-cap-truncated chains exclude a pair. Invalid generated revisions remain observed unsuccessful attempts.",
            "Acceptance uses all attempted rounds >=2. Regression is max(0, candidate - previously accepted incumbent), averaged over valid scored rounds >=2 within each start.",
            "Revision costs exclude generation and shared round-zero costs. Recorded costs include cached calls; new costs include uncached calls only. Zero costs have no per-dollar ratio.",
            "Tuning worker seconds are summed work, not wall-clock. Whole-report totals are not allocated to individual arms or starts.",
            "Measured chain wall time includes waits within run_outer and excludes any shared start precomputed outside it; older reports may lack this measurement.",
            "CIs are unavailable with fewer than two matched starts. No multiplicity correction is applied across exploratory comparisons.",
            "A CI containing zero does not establish equivalence; cost-based adoption needs a separately chosen equivalence margin.",
        ],
        "games": {},
    }
    for side, path, report, arm in zip(("baseline", "variant"), paths, reports, arms):
        meta = report.get("meta", {})
        result[side] = {
            "report": str(path), "arm": arm, "git_commit": meta.get("git_commit"), "client": meta.get("client"),
            "whole_report_wall_s": _number(meta.get("total_wall_s")),
            "whole_report_new_cost_usd": _number(meta.get("llm_cost_usd")),
        }
    for game in chosen_games:
        indices = {row["sample_index"] for report in reports for row in _games(report).get(game, {}).get("programs", [])}
        for report in reports:
            cfg = report.get("meta", {}).get("config", {})
            planned = cfg.get("n_starts", cfg.get("n_samples"))
            if isinstance(planned, int) and not isinstance(planned, bool) and planned > 0:
                indices.update(range(planned))
        indices = sorted(indices)
        pairs, excluded = [], []
        for index in indices:
            sides, issues = [], list(protocol_issues)
            for name, report, path, root, arm, protocol in zip(("baseline", "variant"), reports, paths, roots, arms, protocols):
                side, errors = _side(report, path, root, game, index, arm, protocol)
                sides.append(side)
                issues.extend(f"{name}: {error}" for error in errors)
            identities = [side.get("source") for side in sides]
            if all(identities):
                if identities[0]["theta_init"] != identities[1]["theta_init"]:
                    issues.append("different starting PARAMS init")
                if identities[0]["sha256"] != identities[1]["sha256"]:
                    issues.append("different starting source contents")
            if issues:
                excluded.append({"start_index": index, "issues": issues})
            else:
                pairs.append({"start_index": index, "baseline": sides[0], "variant": sides[1]})
        metric_keys = sorted({key for pair in pairs for side in ("baseline", "variant") for key in pair[side]["metrics"]})
        result["games"][game] = {
            "n_candidates": len(indices), "n_pairs": len(pairs), "excluded": excluded, "pairs": pairs,
            "final_normalized": _paired_stat(pairs, "final_normalized", resamples, seed),
            "metrics": {key: _paired_stat(pairs, key, resamples, seed) for key in metric_keys},
        }
    return result


def render_markdown(comparison: dict) -> str:
    def show(stat):
        if stat["median"] is None:
            return "unavailable (n=0)"
        interval = stat["ci95"]
        ci = f"[{interval[0]:.6g}, {interval[1]:.6g}]" if interval else "CI unavailable"
        return f"{stat['median']:.6g} {ci} (n={stat['n']})"

    lines = ["# Paired experiment comparison", "", comparison["difference"] + ".", "",
             f"Baseline: `{comparison['baseline']['report']}` / `{comparison['baseline']['arm']}`.",
             f"Variant: `{comparison['variant']['report']}` / `{comparison['variant']['arm']}`.", "",
             f"95% percentile bootstrap over starts; {comparison['bootstrap']['resamples']} resamples, seed {comparison['bootstrap']['seed']}.", ""]
    for game, data in comparison["games"].items():
        lines += [f"## {game}", "", f"Matched starts: {data['n_pairs']} / {data['n_candidates']}.", "",
                  "| Metric | Baseline median [95% CI] | Variant median [95% CI] | Paired difference median [95% CI] |",
                  "|---|---:|---:|---:|"]
        metrics = {"final_normalized": data["final_normalized"], **data["metrics"]}
        for key, stats in metrics.items():
            lines.append(f"| {key} | {show(stats['baseline'])} | {show(stats['variant'])} | {show(stats['variant_minus_baseline'])} |")
        lines.append("")
        for excluded in data["excluded"]:
            lines.append(f"- Excluded start {excluded['start_index']}: {'; '.join(excluded['issues'])}.")
        lines.append("")
    lines += ["## Whole-report totals", "", "| Report | New LLM cost (USD) | Wall-clock seconds |", "|---|---:|---:|"]
    for side in ("baseline", "variant"):
        data = comparison[side]
        lines.append(f"| {side} | {data['whole_report_new_cost_usd']} | {data['whole_report_wall_s']} |")
    lines += ["", "## Interpretation", "", *[f"- {note}" for note in comparison["notes"]], ""]
    if comparison["protocol"]["issues"]:
        lines += ["Protocol issues: " + "; ".join(comparison["protocol"]["issues"]) + ".", ""]
    return "\n".join(lines)
