"""Cross-model inference preserves paired starts and verifies frozen evidence."""

from copy import deepcopy
import json
from pathlib import Path
import shutil
import sys

import pytest
import yaml

from capstrat.analysis import model_robustness as analysis
from capstrat.analysis.paired import bootstrap_median, compare_reports
from capstrat.analysis.provenance import current_implementation

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def stable_current_checkout(monkeypatch):
    # Other agents may edit the shared checkout while these fixtures are built.
    # Each test describes one stable current implementation, with explicit
    # drift cases below; no copied implementation is needed or executed.
    current = current_implementation(ROOT)
    monkeypatch.setattr(analysis, "current_implementation", lambda root: deepcopy(current))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def read(path):
    return json.loads(path.read_text())


def finish_result(root, *, state="complete"):
    manifest = read(root / "manifest.json")
    a, b = root / "baseline/report.json", root / "variant/report.json"
    comparison = compare_reports(a, b, **manifest["comparison"], games=manifest["protocol"]["games"])
    save(root / "comparison/comparison.json", comparison)
    keep = all(value["final_normalized"]["variant_minus_baseline"]["ci95"][1] < 0 for value in comparison["games"].values())
    result = {"state": state, "manifest_sha256": analysis._hash(root / "manifest.json"),
                               "comparison_path": "comparison/comparison.json",
                               "comparison_sha256": analysis._hash(root / "comparison/comparison.json"),
                               "reports": {stage: {"path": f"{stage}/report.json", "sha256": analysis._hash(root / stage / "report.json")}
                                           for stage in ("baseline", "variant")},
                               "decision": {"verdict": "inconclusive" if state != "complete" else "keep" if keep else "not_adopted", "reason": "fixture"}}
    if (root / "execution.json").exists():
        result.update(execution_path="execution.json", execution_sha256=analysis._hash(root / "execution.json"))
    save(root / "result.json", result)


def make_run(root, label, effects=(-0.1, -0.2, -0.3), *, budget=20, panel_marker="same", implementation_marker="same", games=("leduc",)):
    root.mkdir()
    n_starts = len(effects)
    protocol = {"schema_version": 1, "name": "rejected_memory", "games": list(games),
                "common": {"n_starts": n_starts, "rounds": 2, "patience": 3, "budget": budget,
                           "seeds": 1, "tuner": "cma", "tuner_kwargs": {"n_jobs": 1}, "max_attempts": 3, "k_leaks": 8},
                "baseline": {"arms": ["full", "tune_score"], "revise_memory": 0, "edit_mode": "full"},
                "variant": {"arms": ["full"], "revise_memory": 3, "edit_mode": "full"},
                "comparison": {"baseline_arm": "full", "variant_arm": "full"}}
    profile = {"schema_version": 1, "label": label, "client": {"client": "fake", "responses": [f"response from {label}"], "max_cost_usd": 1.0},
               "generation": {"max_tokens": 16000, "max_tokens_revise": 16000},
               "execution": {"workers": 1, "llm_workers": 1}, "metadata": {"family": label, "parameters_b": 7}}
    identity = analysis.current_implementation(ROOT)
    environment = identity["environment"]
    panel = {}
    for game in games:
        panel[game] = []
        for index in range(n_starts):
            path = root / "panel" / game / f"sample_{index:03d}.py"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f'PARAMS = {{"p": {{"init": 0.5, "low": 0, "high": 1}}}}\n# {panel_marker} {game} {index}\ndef policy(obs, theta):\n    return obs.legal_actions[0]\n')
            panel[game].append({"start_index": index, "sha256": analysis._hash(path), "path": str(path.relative_to(root))})
    impl = identity["implementation_files"]
    if implementation_marker != "same":
        impl["programs/example.py"] = analysis._canonical(implementation_marker)
    for name, value in (("protocol.yaml", protocol), ("model.yaml", profile)):
        (root / name).write_text(yaml.safe_dump(value))
    for stage in ("baseline", "variant"):
        cfg = {**protocol["common"], **protocol[stage], "games": list(games), "client": profile["client"],
               **profile["generation"], **profile["execution"], "out": stage, "start_programs_dir": "panel"}
        config_path = root / "configs" / f"{stage}.yaml"
        config_path.parent.mkdir(exist_ok=True)
        config_path.write_text(yaml.safe_dump(cfg))
        rows_by_game, chains_by_game = {}, {}
        for game in games:
            rows, by_arm = [], {arm: [] for arm in cfg["arms"]}
            for row, effect in zip(panel[game], effects):
                source = root / row["path"]
                rows.append({"sample_index": row["start_index"], "code_path": str(source), "valid": True,
                             "n_runs": 1, "n_failed_runs": 0, "theta_init": {"p": 0.5}})
                runs = [{"seed": 0, "budget": budget, "theta_init": {"p": 0.5}}]
                for arm in cfg["arms"]:
                    snapshot = root / stage / game / arm / f"start_{row['start_index']:03d}" / "round_00.py"
                    snapshot.parent.mkdir(parents=True)
                    snapshot.write_bytes(source.read_bytes())
                    final = 0.6 + (effect if stage == "variant" else 0)
                    records = [{"round": number, "valid": True, "accepted": True, "normalized": value,
                                "best_normalized": value, "tune_runs": deepcopy(runs)} for number, value in enumerate((0.9, 0.8, final))]
                    records[0]["code_path"] = str(snapshot)
                    by_arm[arm].append({"game": game, "arm": arm, "start_index": row["start_index"], "start_path": str(source),
                                        "rounds_planned": 2, "stopped": "rounds", "records": records})
            rows_by_game[game] = {"programs": rows}
            chains_by_game[game] = by_arm
        save(root / stage / "report.json", {"meta": {"config": cfg}, "e1": {"games": rows_by_game}, "chains": chains_by_game})
    artifacts = {str(path.relative_to(root)): analysis._hash(path) for folder in ("panel", "configs")
                 for path in (root / folder).rglob("*") if path.is_file()}
    artifacts.update({name: analysis._hash(root / name) for name in ("protocol.yaml", "model.yaml")})
    manifest = {"schema_version": 1, "study": protocol["name"], "protocol": protocol, "protocol_id": analysis._canonical(protocol),
                "panel": panel, "panel_id": analysis._canonical({game: [{k: row[k] for k in ("start_index", "sha256")} for row in rows] for game, rows in panel.items()}),
                "implementation_id": analysis._canonical(impl), "implementation_files": impl,
                "environment": environment, "environment_id": analysis._canonical(environment),
                "model_profile": profile, "model_id": analysis._canonical(profile), "comparison": protocol["comparison"],
                "files": {"protocol": "protocol.yaml", "profile": "model.yaml", "baseline_config": "configs/baseline.yaml",
                          "variant_config": "configs/variant.yaml"}, "artifact_sha256": artifacts}
    save(root / "manifest.json", manifest)
    runtime_configs = {}
    for stage in ("baseline", "variant"):
        path = root / "runtime_configs" / f"{stage}.yaml"
        path.parent.mkdir(exist_ok=True)
        path.write_bytes((root / "configs" / f"{stage}.yaml").read_bytes())
        runtime_configs[stage] = {"path": str(path.relative_to(root)), "sha256": analysis._hash(path)}
    save(root / "execution.json", {"schema_version": 1, "implementation_files": impl, "implementation_id": analysis._canonical(impl),
                                   "environment": environment, "environment_id": analysis._canonical(environment),
                                   "prepared_implementation_id": manifest["implementation_id"], "prepared_environment_id": manifest["environment_id"],
                                   "code_changed_since_preparation": False, "configs": runtime_configs,
                                   "final_implementation_files": impl, "final_implementation_id": analysis._canonical(impl),
                                   "final_environment": environment, "final_environment_id": analysis._canonical(environment), "changed_during_run": False})
    finish_result(root)
    return root


def test_consistent_effects_and_interactions_use_common_starts(tmp_path):
    a = make_run(tmp_path / "a", "model-a", (-0.3, -0.2, -0.1))
    b = make_run(tmp_path / "b", "model-b", (-0.2, -0.1, -0.05))
    result = analysis.compare_design_models([a, b])
    assert result["label"] == "consistent_improvement" and result["n_models"] == 2
    assert all(model["decision"] == "keep" for model in result["models"])
    for model in result["models"]:
        assert model["games"]["leduc"]["paired_effect"]["n"] == 3  # never starts times models/seeds
    interaction = result["games"]["leduc"]["interactions"][0]
    assert interaction["effect"]["median"] == pytest.approx(bootstrap_median([-0.1, -0.1, -0.05])["median"])
    assert interaction["effect"]["n"] == 3 and interaction["effect"]["ci95"] == pytest.approx([-0.1, -0.05])
    assert "client.responses" in result["request_setting_differences"]
    assert "not a universal claim" in analysis.render_markdown(result)


def test_opposite_supported_effects_are_not_averaged_away(tmp_path):
    a = make_run(tmp_path / "a", "a", (-0.2,) * 3)
    b = make_run(tmp_path / "b", "b", (0.2,) * 3)
    result = analysis.compare_design_models([a, b])
    assert result["label"] == "opposing_effects"
    assert result["games"]["leduc"]["directional_disagreement"] is True
    assert [model["decision"] for model in result["models"]] == ["keep", "not_adopted"]
    assert result["games"]["leduc"]["interactions"][0]["effect"]["median"] == pytest.approx(-0.4)


def test_uncertain_or_one_model_cannot_establish_robustness(tmp_path):
    a = make_run(tmp_path / "a", "a")
    b = make_run(tmp_path / "b", "b", (-0.2, 0, 0.2))
    assert analysis.compare_design_models([a])["label"] == "insufficient_models"
    result = analysis.compare_design_models([a, b], interactions=False)
    assert result["label"] == "mixed_or_inconclusive"
    assert result["models"][1]["decision"] == "not_adopted"
    assert result["models"][1]["games"]["leduc"]["supported_direction"] == "uncertain"
    assert result["games"]["leduc"]["interactions"] == []


@pytest.mark.parametrize("state", ["failed", "inconclusive"])
def test_partial_terminal_result_remains_inconclusive(tmp_path, state):
    a = make_run(tmp_path / "a", "a")
    b = make_run(tmp_path / "b", "b")
    result = read(b / "result.json")
    result.update(state=state, comparison_path=None, comparison_sha256=None, decision={"verdict": "inconclusive"})
    result["reports"].pop("variant")
    save(b / "result.json", result)
    output = analysis.compare_design_models([a, b])
    assert output["label"] == "mixed_or_inconclusive"
    assert output["models"][1]["decision"] == "inconclusive"
    interaction = output["games"]["leduc"]["interactions"][0]
    assert interaction["available"] is False and interaction["effect"]["n"] == 0


@pytest.mark.parametrize("kwargs,reason", [({"budget": 21}, "protocol_id"), ({"panel_marker": "other"}, "panel_id")])
def test_mismatched_studies_are_rejected(tmp_path, kwargs, reason):
    a = make_run(tmp_path / "a", "a")
    b = make_run(tmp_path / "b", "b", **kwargs)
    with pytest.raises(ValueError, match=reason):
        analysis.compare_design_models([a, b])


def test_duplicate_profiles_do_not_count_as_different_models(tmp_path):
    a = make_run(tmp_path / "a", "same")
    b = make_run(tmp_path / "b", "same")
    with pytest.raises(ValueError, match="model_id must be distinct"):
        analysis.compare_design_models([a, b])


@pytest.mark.parametrize("artifact", ["manifest.json", "model.yaml", "runtime_configs/variant.yaml", "execution.json", "panel/leduc/sample_000.py", "variant/report.json", "comparison/comparison.json"])
def test_modified_input_and_output_hashes_are_rejected(tmp_path, artifact):
    run = make_run(tmp_path / "a", "a")
    path = run / artifact
    path.write_bytes(path.read_bytes() + b"\n ")
    with pytest.raises(ValueError, match="hash mismatch"):
        analysis.compare_design_models([run])


def test_changed_actual_round_zero_snapshot_is_detected_by_fresh_comparison(tmp_path):
    run = make_run(tmp_path / "a", "a")
    path = run / "variant/leduc/full/start_000/round_00.py"
    path.write_text(path.read_text().replace("legal_actions[0]", "legal_actions[-1]"))
    with pytest.raises(ValueError, match="source-verified reports"):
        analysis.compare_design_models([run])


def test_saved_ci_and_decision_are_recomputed_not_trusted(tmp_path):
    run = make_run(tmp_path / "a", "a")
    result = read(run / "result.json")
    result["decision"]["verdict"] = "not_adopted"
    save(run / "result.json", result)
    with pytest.raises(ValueError, match="decision contradicts"):
        analysis.compare_design_models([run])
    result["decision"]["verdict"] = "keep"
    comparison = read(run / "comparison/comparison.json")
    comparison["games"]["leduc"]["final_normalized"]["variant_minus_baseline"]["ci95"] = [-0.5, -0.4]
    save(run / "comparison/comparison.json", comparison)
    result["comparison_sha256"] = analysis._hash(run / "comparison/comparison.json")
    save(run / "result.json", result)
    with pytest.raises(ValueError, match="source-verified reports"):
        analysis.compare_design_models([run])


def test_relocation_preserves_frozen_source_identity(tmp_path):
    original = make_run(tmp_path / "original", "a")
    moved = tmp_path / "moved"
    shutil.move(original, moved)
    result = analysis.compare_design_models([moved])
    assert result["models"][0]["decision"] == "keep"


@pytest.mark.parametrize("dependency,version,robust", [("numpy", "2.4.0", False), ("python", None, False), ("openai", "other", True)])
def test_algorithm_dependency_drift_blocks_robust_claim_sdk_drift_is_visible(tmp_path, dependency, version, robust):
    a = make_run(tmp_path / "a", "a")
    b = make_run(tmp_path / "b", "b")
    execution = read(b / "execution.json")
    for prefix in ("", "final_"):
        execution[prefix + "environment"][dependency] = version
        execution[prefix + "environment_id"] = analysis._canonical(execution[prefix + "environment"])
    save(b / "execution.json", execution)
    result = read(b / "result.json")
    result["execution_sha256"] = analysis._hash(b / "execution.json")
    save(b / "result.json", result)
    output = analysis.compare_design_models([a, b])
    assert output["algorithm_environment_matches"] is robust
    assert output["label"] == ("consistent_improvement" if robust else "mixed_or_inconclusive")
    assert dependency in output["environment_differences"]
    assert output["games"]["leduc"]["interactions"][0]["available"] is robust
    assert all(model["historical_decision"] == "keep" for model in output["models"])
    assert output["models"][1]["decision"] == ("keep" if robust else "inconclusive")


def test_games_are_reported_separately_not_pooled(tmp_path):
    a = make_run(tmp_path / "a", "a", games=("leduc", "kuhn"))
    b = make_run(tmp_path / "b", "b", games=("leduc", "kuhn"))
    output = analysis.compare_design_models([a, b])
    assert set(output["games"]) == {"leduc", "kuhn"}
    for game in output["games"].values():
        assert game["interactions"][0]["effect"]["n"] == 3


def rehash_execution(run):
    result = read(run / "result.json")
    result["execution_sha256"] = analysis._hash(run / "execution.json")
    result["manifest_sha256"] = analysis._hash(run / "manifest.json")
    save(run / "result.json", result)


def test_historical_code_is_displayed_but_cannot_support_current_decisions(tmp_path):
    a = make_run(tmp_path / "a", "a")
    b = make_run(tmp_path / "b", "b", implementation_marker="older-code")
    assert not (a / "source").exists() and not (b / "source").exists()
    result = analysis.compare_design_models([a, b])
    assert result["label"] == "mixed_or_inconclusive" and result["implementation_mismatch"] is True
    model = result["models"][1]
    assert model["current_status"] == "outdated" and model["historical_decision"] == "keep"
    assert model["decision"] == "inconclusive" and model["games"]["leduc"]["paired_effect"]["n"] == 3
    assert result["games"]["leduc"]["interactions"][0]["available"] is False
    assert "current repository code" in " ".join(model["outdated_reasons"])


def test_current_execution_matters_even_when_preparation_fingerprint_is_old(tmp_path):
    run = make_run(tmp_path / "a", "a")
    manifest = read(run / "manifest.json")
    manifest["implementation_files"]["programs/old.py"] = analysis._canonical("old preparation")
    manifest["implementation_id"] = analysis._canonical(manifest["implementation_files"])
    save(run / "manifest.json", manifest)
    execution = read(run / "execution.json")
    execution.update(prepared_implementation_id=manifest["implementation_id"], code_changed_since_preparation=True)
    save(run / "execution.json", execution)
    rehash_execution(run)
    result = analysis.compare_design_models([run])
    assert result["models"][0]["current"] is True and result["models"][0]["decision"] == "keep"


@pytest.mark.parametrize("kind", ["code", "sdk"])
def test_pre_post_drift_marks_even_initially_current_run_outdated(tmp_path, kind):
    run = make_run(tmp_path / "a", "a")
    execution = read(run / "execution.json")
    if kind == "code":
        execution["final_implementation_files"]["programs/changed.py"] = analysis._canonical("changed")
        execution["final_implementation_id"] = analysis._canonical(execution["final_implementation_files"])
    else:
        execution["final_environment"]["openai"] = "changed-during-run"
        execution["final_environment_id"] = analysis._canonical(execution["final_environment"])
    execution["changed_during_run"] = True
    save(run / "execution.json", execution)
    result = read(run / "result.json")
    result.update(state="outdated", decision={"verdict": "inconclusive"})
    save(run / "result.json", result)
    rehash_execution(run)
    model = analysis.compare_design_models([run])["models"][0]
    assert model["current_status"] == "outdated" and model["decision"] == "inconclusive"
    assert model["historical_decision"] == "keep"


def test_legacy_missing_execution_fingerprint_is_outdated(tmp_path):
    run = make_run(tmp_path / "a", "a")
    result = read(run / "result.json")
    result.pop("execution_path")
    result.pop("execution_sha256")
    save(run / "result.json", result)
    model = analysis.compare_design_models([run])["models"][0]
    assert model["current_status"] == "outdated" and model["historical_decision"] == "keep"


def test_effective_identity_excludes_cosmetics_cost_and_execution_settings():
    base = {"label": "first", "client": {"client": "openai_compat", "model": "actual-model", "base_url": "https://example.test/v1",
                                            "api_key_env": "FIRST_KEY", "max_cost_usd": 1, "input_price_per_million": 1,
                                            "output_price_per_million": 2, "name": "display-name"},
            "generation": {"max_tokens": 1000, "max_tokens_revise": 2000}, "execution": {"workers": 1, "llm_workers": 1},
            "metadata": {"parameters_b": 7, "family": "declared-family", "model_revision": "pinned", "quantization": "FP8"}}
    changed = deepcopy(base)
    changed.update(label="second", execution={"workers": 127, "llm_workers": 8})
    changed["client"].update(api_key_env="OTHER_KEY", max_cost_usd=10, name="renamed", input_price_per_million=3, output_price_per_million=4)
    changed["metadata"].update(parameters_b=70, family="different label", server_evidence="elsewhere")
    assert analysis.effective_model_identity(base) == analysis.effective_model_identity(changed)
    for field in ("model_revision", "quantization"):
        meaningful = deepcopy(base)
        meaningful["metadata"][field] = "different"
        assert analysis.effective_model_identity(base) != analysis.effective_model_identity(meaningful)
    changed["client"]["extra_body"] = {"temperature": 0.7}
    assert analysis.effective_model_identity(base) != analysis.effective_model_identity(changed)


def test_distinct_profile_labels_do_not_bypass_effective_duplicate_gate(tmp_path):
    a = make_run(tmp_path / "a", "a")
    b = make_run(tmp_path / "b", "b")
    manifest = read(b / "manifest.json")
    profile = manifest["model_profile"]
    profile["client"]["responses"] = read(a / "manifest.json")["model_profile"]["client"]["responses"]
    profile["client"]["max_cost_usd"] = 9
    manifest["model_id"] = analysis._canonical(profile)
    (b / "model.yaml").write_text(yaml.safe_dump(profile))
    manifest["artifact_sha256"]["model.yaml"] = analysis._hash(b / "model.yaml")
    execution = read(b / "execution.json")
    for stage in ("baseline", "variant"):
        cfg = yaml.safe_load((b / "configs" / f"{stage}.yaml").read_text())
        cfg["client"] = profile["client"]
        for folder in ("configs", "runtime_configs"):
            (b / folder / f"{stage}.yaml").write_text(yaml.safe_dump(cfg))
        manifest["artifact_sha256"][f"configs/{stage}.yaml"] = analysis._hash(b / "configs" / f"{stage}.yaml")
        execution["configs"][stage]["sha256"] = analysis._hash(b / "runtime_configs" / f"{stage}.yaml")
        report = read(b / stage / "report.json")
        report["meta"]["config"] = cfg
        save(b / stage / "report.json", report)
    save(b / "manifest.json", manifest)
    save(b / "execution.json", execution)
    finish_result(b)
    with pytest.raises(ValueError, match="duplicate effective model/request"):
        analysis.compare_design_models([a, b])


def test_observed_aliases_verify_logs_and_keep_cached_calls_separate(tmp_path):
    run = make_run(tmp_path / "a", "a")
    log = run / "logs/baseline_calls.jsonl"
    log.parent.mkdir()
    rows = [{"model": "observed-v1", "provider": "provider-x", "cached": False},
            {"model": "historical-alias", "provider": None, "cached": True}]
    log.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    result = read(run / "result.json")
    result["call_logs"] = {"baseline": {"path": "logs/baseline_calls.jsonl", "sha256": analysis._hash(log)}}
    result["observed_models"] = {"baseline": [{**rows[1], "calls": 1}, {**rows[0], "calls": 1}]}
    save(run / "result.json", result)
    model = analysis.compare_design_models([run])["models"][0]
    assert model["observed_models"]["baseline"] == result["observed_models"]["baseline"]
    log.write_text(log.read_text() + json.dumps(rows[0]) + "\n")
    with pytest.raises(ValueError, match="hash mismatch"):
        analysis.compare_design_models([run])


def test_provenance_hashes_current_code_without_copying_it(tmp_path):
    for name in ("src/example.py", "scripts/run.py", "programs/example.py", *analysis.DEPENDENCY_FILES):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("original\n")
    before = set(tmp_path.rglob("*"))
    initial = current_implementation(tmp_path)
    assert set(tmp_path.rglob("*")) == before
    assert "programs/example.py" in initial["implementation_files"]
    (tmp_path / "programs/example.py").write_text("updated prompt example\n")
    assert current_implementation(tmp_path)["implementation_id"] != initial["implementation_id"]


def test_cli_rejects_before_writing_and_generates_standalone_reports(tmp_path, capsys):
    sys.path.insert(0, str(ROOT / "scripts"))
    import compare_design_models as cli
    a = make_run(tmp_path / "a", "a")
    b = make_run(tmp_path / "b", "b")
    out = tmp_path / "analysis"
    assert cli.main([str(a), str(b), "--out", str(out)]) == 0
    assert read(out / "model_robustness.json")["label"] == "consistent_improvement"
    assert (out / "model_robustness.md").is_file()
    assert cli.main([str(a), str(b), "--out", str(out)]) == 2
    invalid = tmp_path / "invalid"
    assert cli.main([str(a), str(a), "--out", str(invalid)]) == 2
    assert not invalid.exists()
    assert "Comparison rejected" in capsys.readouterr().out
