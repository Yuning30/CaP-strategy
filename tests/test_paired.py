"""Statistical units and strict source/protocol verification for paired reports."""

from copy import deepcopy
import importlib.util
import json
from pathlib import Path

import pytest

from capstrat.analysis.paired import bootstrap_median, compare_reports, render_markdown


SOURCE = 'PARAMS = {"p": {"init": 0.5, "low": 0.0, "high": 1.0}}\ndef policy(obs, theta):\n    return obs.legal_actions[0]\n'


def write_report(root, finals=(0.2, 0.3, 0.8), *, arm="full", seeds=3, budget=30, rounds=2):
    root.mkdir(parents=True, exist_ok=True)
    programs, chains = [], []
    for index, final in enumerate(finals):
        path = root / f"distinct_filename_{root.name}_{index}.py"
        path.write_text(SOURCE + f"# start {index}\n")
        programs.append({
            "sample_index": index, "code_path": str(path), "valid": True,
            "n_runs": seeds, "n_failed_runs": 0, "theta_init": {"p": 0.5},
            "expl_llm_norm": 1.0, "expl_star_best_norm": 0.9,
        })
        runs = [{"seed": seed, "budget": budget, "theta_init": {"p": 0.5}, "wall_time_s": 0.2} for seed in range(seeds)]
        records = [{"round": 0, "code_path": str(path), "valid": True, "accepted": True, "normalized": 0.9, "best_normalized": 0.9, "tune_runs": deepcopy(runs)}]
        for r in range(1, rounds + 1):
            value = final if r == rounds else 0.85
            records.append({
                "round": r, "valid": True, "accepted": True, "normalized": value,
                "best_normalized": value, "tune_runs": deepcopy(runs),
                "cost_usd": 0.1, "new_cost_usd": 0.0,
            })
        chains.append({
            "game": "leduc", "arm": arm, "start_index": index, "start_path": str(path),
            "rounds_planned": rounds, "stopped": "rounds", "records": records,
        })
    report = {
        "meta": {"config": {"budget": budget, "seeds": seeds, "rounds": rounds}, "total_wall_s": 17.0, "llm_cost_usd": 0.3},
        "e1": {"games": {"leduc": {"programs": programs}}},
        "chains": {"leduc": {arm: chains}},
    }
    path = root / "report.json"
    path.write_text(json.dumps(report))
    return path, report


def save(path, report):
    path.write_text(json.dumps(report))


def compare(a, b, **kwargs):
    return compare_reports(a, b, resamples=2000, seed=19, **kwargs)


def reasons(result):
    return " ".join(issue for row in result["games"]["leduc"]["excluded"] for issue in row["issues"])


def test_bootstrap_is_deterministic_and_handles_small_samples():
    assert bootstrap_median([], resamples=20) == {"n": 0, "median": None, "ci95": None}
    assert bootstrap_median([2.0], resamples=20) == {"n": 1, "median": 2.0, "ci95": None}
    assert bootstrap_median([3.0] * 4, resamples=100, seed=5) == {"n": 4, "median": 3.0, "ci95": [3.0, 3.0]}
    assert bootstrap_median([1, 4, 7, 9], seed=5) == bootstrap_median([1, 4, 7, 9], seed=5)
    with pytest.raises(ValueError, match="finite"):
        bootstrap_median([float("nan")])


def test_pairs_different_filenames_by_index_and_full_source(tmp_path):
    a, _ = write_report(tmp_path / "baseline")
    b, _ = write_report(tmp_path / "variant", finals=(0.1, 0.3, 0.4))
    result = compare(a, b)
    game = result["games"]["leduc"]
    assert game["n_pairs"] == 3 and not game["excluded"]
    stats = game["final_normalized"]
    # Median of paired differences is -0.1, while difference of medians is 0.
    assert stats["variant_minus_baseline"]["median"] == pytest.approx(-0.1)
    assert stats["variant_minus_baseline"]["n"] == 3  # not three starts times three tuning seeds
    assert stats["variant_minus_baseline"]["ci95"] == pytest.approx([-0.4, 0.0])
    assert result == compare(a, b)
    assert "Paired difference median" in render_markdown(result)


@pytest.mark.parametrize("field,value", [("budget", 31), ("seeds", 2), ("rounds", 3)])
def test_protocol_mismatches_exclude_all_pairs(tmp_path, field, value):
    a, _ = write_report(tmp_path / "a")
    b, data = write_report(tmp_path / "b")
    data["meta"]["config"][field] = value
    save(b, data)
    result = compare(a, b)
    assert result["games"]["leduc"]["n_pairs"] == 0
    assert "different protocol" in reasons(result)


@pytest.mark.parametrize("replacement,reason", [
    (SOURCE.replace('"init": 0.5', '"init": 0.6'), "different starting PARAMS init"),
    (SOURCE.replace("obs.legal_actions[0]", "obs.legal_actions[-1]"), "different starting source contents"),
])
def test_source_changes_and_parameter_initializations_are_not_paired(tmp_path, replacement, reason):
    a, _ = write_report(tmp_path / "a")
    b, data = write_report(tmp_path / "b")
    Path(data["e1"]["games"]["leduc"]["programs"][0]["code_path"]).write_text(replacement + "# start 0\n")
    result = compare(a, b)
    assert result["games"]["leduc"]["n_pairs"] == 2
    assert reason in reasons(result)


def test_recorded_tuning_initialization_must_match_source(tmp_path):
    a, _ = write_report(tmp_path / "a")
    b, data = write_report(tmp_path / "b")
    data["chains"]["leduc"]["full"][0]["records"][0]["tune_runs"][1]["theta_init"]["p"] = 0.6
    save(b, data)
    result = compare(a, b)
    assert "tuning theta_init differs" in reasons(result)
    assert result["games"]["leduc"]["n_pairs"] == 2


@pytest.mark.parametrize("changed", ["logic", "init"])
def test_round_zero_snapshot_is_checked_even_when_start_path_matches(tmp_path, changed):
    a, _ = write_report(tmp_path / "a")
    b, data = write_report(tmp_path / "b")
    chain = data["chains"]["leduc"]["full"][0]
    source = Path(chain["start_path"]).read_text()
    source = source.replace("legal_actions[0]", "legal_actions[-1]") if changed == "logic" else source.replace('"init": 0.5', '"init": 0.6')
    snapshot = b.parent / "leduc" / "full" / "start_000" / "round_00.py"
    snapshot.parent.mkdir(parents=True)
    snapshot.write_text(source)
    chain["records"][0]["code_path"] = str(snapshot)
    save(b, data)
    result = compare(a, b)
    assert result["games"]["leduc"]["n_pairs"] == 2
    assert "round-zero snapshot differs" in reasons(result)
    if changed == "init":
        assert "round-zero snapshot PARAMS init differs" in reasons(result)


def test_annotated_params_supported_without_executing_source(tmp_path):
    a, data = write_report(tmp_path / "a")
    for row in data["e1"]["games"]["leduc"]["programs"]:
        path = Path(row["code_path"])
        path.write_text(path.read_text().replace("PARAMS =", "PARAMS: dict ="))
    result = compare(a, a)
    assert result["games"]["leduc"]["n_pairs"] == 3
    assert not result["games"]["leduc"]["excluded"]


def test_missing_invalid_starts_and_incomplete_seeds_are_explicit(tmp_path):
    a, _ = write_report(tmp_path / "a", finals=(0.1, 0.2, 0.3, 0.4))
    b, data = write_report(tmp_path / "b")
    data["e1"]["games"]["leduc"]["programs"][0]["valid"] = False
    data["chains"]["leduc"]["full"][1]["records"][2]["tune_runs"].pop()
    save(b, data)
    result = compare(a, b)
    game = result["games"]["leduc"]
    assert game["n_candidates"] == 4 and game["n_pairs"] == 1
    assert {row["start_index"] for row in game["excluded"]} == {0, 1, 3}
    assert "invalid starting program" in reasons(result)
    assert "unexpected tuning seeds" in reasons(result)
    assert "missing or duplicate starting-program row" in reasons(result)
    assert game["final_normalized"]["variant_minus_baseline"]["ci95"] is None


def test_missing_valid_revision_runs_and_missing_from_both_reports_are_excluded(tmp_path):
    a, data = write_report(tmp_path / "a")
    data["meta"]["config"]["n_starts"] = 4
    data["chains"]["leduc"]["full"][0]["records"][1]["tune_runs"] = None
    save(a, data)
    result = compare(a, a)
    game = result["games"]["leduc"]
    assert game["n_candidates"] == 4 and game["n_pairs"] == 2
    assert {row["start_index"] for row in game["excluded"]} == {0, 3}
    assert "missing tuning records" in reasons(result)


def test_missing_source_is_not_accepted_on_filename_alone(tmp_path):
    a, _ = write_report(tmp_path / "a")
    b, data = write_report(tmp_path / "b")
    Path(data["e1"]["games"]["leduc"]["programs"][0]["code_path"]).unlink()
    result = compare(a, b)
    assert "source unavailable" in reasons(result)
    assert result["games"]["leduc"]["n_pairs"] == 2


def test_relocated_artifact_root_overrides_unavailable_old_paths(tmp_path):
    a, _ = write_report(tmp_path / "a")
    b, data = write_report(tmp_path / "b")
    relocated = tmp_path / "relocated"
    relocated.mkdir()
    for row in data["e1"]["games"]["leduc"]["programs"]:
        source = Path(row["code_path"])
        source.rename(relocated / source.name)
    result = compare(a, b, variant_root=relocated)
    assert result["games"]["leduc"]["n_pairs"] == 3


def test_relocated_round_zero_snapshot_is_resolved_and_hashed(tmp_path):
    a, _ = write_report(tmp_path / "a")
    b, data = write_report(tmp_path / "b")
    relocated = tmp_path / "relocated"
    relocated.mkdir()
    chain = data["chains"]["leduc"]["full"][0]
    old_snapshot = b.parent / "leduc" / "full" / "start_000" / "round_00.py"
    new_snapshot = relocated / "leduc" / "full" / "start_000" / "round_00.py"
    new_snapshot.parent.mkdir(parents=True)
    new_snapshot.write_text(Path(chain["start_path"]).read_text())
    chain["records"][0]["code_path"] = str(old_snapshot)
    for row in data["e1"]["games"]["leduc"]["programs"]:
        path = Path(row["code_path"])
        path.rename(relocated / path.name)
    save(b, data)
    result = compare(a, b, variant_root=relocated)
    assert result["games"]["leduc"]["n_pairs"] == 3
    assert result["games"]["leduc"]["pairs"][0]["variant"]["round_zero_snapshot"]["path"] == str(new_snapshot)


def test_acceptance_and_regressions_are_summarized_within_start(tmp_path):
    a, data = write_report(tmp_path / "a", finals=(0.3,), rounds=4)
    chain = data["chains"]["leduc"]["full"][0]
    values = [0.9, 0.4, 0.7, None, 0.3]
    best = [0.9, 0.4, 0.4, 0.4, 0.3]
    for i, record in enumerate(chain["records"]):
        record.update(normalized=values[i], best_normalized=best[i], valid=i != 3, accepted=i in (0, 1, 4))
        if i == 3:
            record["tune_runs"] = None  # invalid generation is an observed algorithm outcome
    save(a, data)
    result = compare(a, a)
    side = result["games"]["leduc"]["pairs"][0]["baseline"]
    metrics = side["metrics"]
    assert metrics["acceptance_rate_ge2"] == pytest.approx(1 / 3)
    assert metrics["attempted_rounds_ge2"] == 3
    assert metrics["valid_scored_rounds_ge2"] == 2
    assert metrics["mean_regression_norm_ge2"] == pytest.approx(0.15)
    assert metrics["max_regression_norm_ge2"] == pytest.approx(0.3)
    assert metrics["chain_wall_s"] is None
    assert metrics["improvement_per_chain_hour"] is None
    assert metrics["tuning_worker_seconds"] == pytest.approx(2.4)
    assert result["baseline"]["whole_report_wall_s"] == 17

    chain["elapsed_seconds"] = 7200.0
    save(a, data)
    measured = compare(a, a)["games"]["leduc"]["pairs"][0]["baseline"]["metrics"]
    assert measured["chain_wall_s"] == 7200.0
    assert measured["improvement_per_chain_hour"] == pytest.approx(0.3)


def test_regression_uses_accepted_incumbent_after_annealing(tmp_path):
    a, data = write_report(tmp_path / "a", finals=(0.6,), rounds=3)
    records = data["chains"]["leduc"]["full"][0]["records"]
    for record, value in zip(records, [0.9, 0.4, 0.7, 0.6]):
        record.update(normalized=value, best_normalized=min(0.4, value), accepted=True)
    records[0]["best_normalized"] = 0.9
    save(a, data)
    metrics = compare(a, a)["games"]["leduc"]["pairs"][0]["baseline"]["metrics"]
    assert metrics["mean_regression_norm_ge2"] == pytest.approx(0.15)  # +0.3 then no regression from 0.7 to 0.6


def test_spend_capped_or_missing_rounds_are_not_silent_successes(tmp_path):
    a, _ = write_report(tmp_path / "a")
    b, data = write_report(tmp_path / "b")
    data["chains"]["leduc"]["full"][0]["stopped"] = "spend_cap"
    data["chains"]["leduc"]["full"][1]["records"].pop(1)
    save(b, data)
    result = compare(a, b)
    assert result["games"]["leduc"]["n_pairs"] == 1
    assert "incomplete chain" in reasons(result) and "unordered round records" in reasons(result)


def test_legacy_e1_support_labels_seed_evidence_limit(tmp_path):
    a, data = write_report(tmp_path / "a")
    data["games"] = data.pop("e1")["games"]
    data.pop("chains")
    save(a, data)
    result = compare(a, a, baseline_arm="e1", variant_arm="e1")
    game = result["games"]["leduc"]
    assert game["n_pairs"] == 3
    assert game["final_normalized"]["variant_minus_baseline"]["ci95"] == [0, 0]
    assert "omits individual runs" in game["pairs"][0]["baseline"]["seed_evidence"]


def test_cli_writes_reviewable_artifacts(tmp_path):
    path, _ = write_report(tmp_path / "a")
    script = Path(__file__).resolve().parents[1] / "scripts/compare_experiments.py"
    spec = importlib.util.spec_from_file_location("compare_experiments_test", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    output = tmp_path / "comparison"
    assert module.main([str(path), str(path), "--out", str(output), "--resamples", "100"]) == 0
    assert json.loads((output / "comparison.json").read_text())["games"]["leduc"]["n_pairs"] == 3
    assert "Whole-report totals" in (output / "comparison.md").read_text()
