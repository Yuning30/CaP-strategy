"""Frozen study data, current-code execution, stale evidence, and shared spend."""

from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_design_comparison as design
from capstrat.llm import CachedClient, FakeClient
from capstrat.llm.base import LLMResponse, Message, SpendCapError


def dump(path, data):
    path.write_text(yaml.safe_dump(data, sort_keys=False))


@pytest.fixture
def inputs(tmp_path):
    protocol = {
        "schema_version": 1, "name": "offline_memory", "games": ["kuhn"],
        "common": {"n_starts": 2, "rounds": 2, "patience": 3, "budget": 20, "seeds": 1,
                   "tuner": "cma", "tuner_kwargs": {"n_jobs": 1}, "max_attempts": 1, "k_leaks": 2},
        "baseline": {"arms": ["full", "tune_score"], "revise_memory": 0, "edit_mode": "full"},
        "variant": {"arms": ["full"], "revise_memory": 3, "edit_mode": "full"},
        "comparison": {"baseline_arm": "full", "variant_arm": "full"},
    }
    code = (ROOT / "programs/kuhn/soft_threshold.py").read_text()
    profile = {
        "schema_version": 1, "label": "offline-model", "client": {"client": "fake", "name": "design-test",
            "responses": [f"```python\n{code}```"] * 30, "max_cost_usd": 1.0},
        "generation": {"max_tokens": 1000, "max_tokens_revise": 1000},
        "execution": {"workers": 1, "llm_workers": 1}, "metadata": {"family": "fake"},
    }
    starts = tmp_path / "starts"
    starts.mkdir()
    for index in range(2):
        (starts / f"sample_{index:03d}.py").write_text(code + f"\n# Frozen start {index}\n")
    pp, mp = tmp_path / "protocol.yaml", tmp_path / "model.yaml"
    dump(pp, protocol)
    dump(mp, profile)
    return pp, mp, starts, protocol, profile


def prepared(inputs, tmp_path):
    pp, mp, starts, _, _ = inputs
    out = tmp_path / "prepared"
    manifest = design.prepare(pp, mp, starts, out, cache_dir=tmp_path / "cache")
    return out, manifest


def test_prepare_is_network_and_credential_free_and_content_addressed(inputs, tmp_path, monkeypatch):
    pp, mp, starts, protocol, profile = inputs
    profile["client"] = {"client": "openai_compat", "model": "remote", "base_url": "https://example.invalid/v1",
                         "api_key_env": "ABSENT_DESIGN_TEST_KEY", "max_cost_usd": 2.0,
                         "input_price_per_million": 1.0, "output_price_per_million": 2.0}
    dump(mp, profile)
    monkeypatch.delenv("ABSENT_DESIGN_TEST_KEY", raising=False)
    monkeypatch.setattr(design, "make_client", lambda *a, **kw: pytest.fail("preparation built a client"))
    monkeypatch.setattr(design.subprocess, "run", lambda *a, **kw: pytest.fail("preparation launched a process"))
    out = tmp_path / "remote"
    assert design.main(["--protocol", str(pp), "--model-config", str(mp), "--starts-dir", str(starts),
                        "--out", str(out), "--cache-dir", str(tmp_path / "cache"), "--dry-run"]) == 0
    manifest = design.verify_bundle(out)
    assert manifest["protocol_id"] == design.digest(design.canonical(protocol))
    assert manifest["model_id"] == design.digest(design.canonical(profile))
    assert set(manifest["environment"]) == {"python", "numpy", "cma", "open_spiel", "scipy", "anthropic", "openai"}
    for name in ("pyproject.toml", "uv.lock", ".python-version"):
        assert name in manifest["implementation_files"]
        assert "source/" + name not in manifest["artifact_sha256"]
    assert any(name.startswith("programs/") for name in manifest["implementation_files"])
    assert not (out / "source").exists()
    for row in manifest["panel"]["kuhn"]:
        assert (out / row["path"]).read_bytes() == (starts / f"sample_{row['start_index']:03d}.py").read_bytes()
    preview = json.loads((out / "preview.json").read_text())
    assert preview["price_per_million"] == [1.0, 2.0]
    assert preview["stages"]["baseline"]["estimated_cost_usd"] > 0
    assert not (out / "status.json").exists() and not (tmp_path / "cache").exists()
    assert design.main(["--run", str(out)]) == 2  # paid launch refuses before credentials or child
    assert not (out / "status.json").exists()


@pytest.mark.parametrize("change,match", [
    ({"max_cost_usd": None}, "cap"), ({"max_cost_usd": float("inf")}, "cap"),
    ({"max_cost_usd": 0}, "cap"), ({"input_price_per_million": None}, "pair"),
    ({"input_price_per_million": -1}, "pair"), ({"api_key": "do-not-save"}, "credentials"),
])
def test_paid_profile_rejects_uncapped_unpriced_or_embedded_credentials(inputs, change, match):
    profile = deepcopy(inputs[-1])
    profile["client"] = {"client": "openai_compat", "model": "remote", "base_url": "https://example.invalid/v1",
                         "api_key_env": "ABSENT_KEY", "max_cost_usd": 2.0,
                         "input_price_per_million": 1.0, "output_price_per_million": 2.0, **change}
    with pytest.raises(ValueError, match=match):
        design.validate_profile(profile)


def test_scientific_protocol_cannot_smuggle_model_settings_or_multiple_changes(inputs):
    protocol, profile = deepcopy(inputs[-2]), inputs[-1]
    protocol["common"]["max_tokens_revise"] = 42
    with pytest.raises(ValueError, match="scientific"):
        design.stage_configs(protocol, profile)
    protocol = deepcopy(inputs[-2])
    protocol["variant"]["edit_mode"] = "targeted"
    with pytest.raises(ValueError, match="exactly one"):
        design.stage_configs(protocol, profile)


def test_changed_inputs_and_existing_output_are_refused(inputs, tmp_path):
    out, manifest = prepared(inputs, tmp_path)
    with pytest.raises(ValueError, match="already exists"):
        design.prepare(*inputs[:3], out)
    target = out / manifest["panel"]["kuhn"][0]["path"]
    target.write_text(target.read_text() + "# changed\n")
    with pytest.raises(ValueError, match="prepared input changed"):
        design.run_prepared(out)
    assert not (out / "status.json").exists()


def test_new_preparation_uses_current_code_without_copying_it(inputs, tmp_path, monkeypatch):
    out, first = prepared(inputs, tmp_path)
    pp, mp, starts, _, profile = inputs
    changed = deepcopy(profile)
    changed["label"] = "second-model"
    changed["generation"]["max_tokens_revise"] = 1200
    dump(mp, changed)
    second = tmp_path / "second"
    current = deepcopy(design.current_implementation(ROOT))
    current["implementation_files"]["src/capstrat/gen/revise.py"] = "0" * 64
    current["implementation_id"] = design.digest(design.canonical(current["implementation_files"]))
    monkeypatch.setattr(design, "current_implementation", lambda root: current)
    latest = design.prepare(pp, mp, starts, second, cache_dir=Path(first["cache_dir"]))
    for key in ("protocol_id", "panel_id"):
        assert latest[key] == first[key]
    assert latest["implementation_id"] != first["implementation_id"]
    assert latest["model_id"] != first["model_id"]
    assert latest["cache_dir"] == first["cache_dir"]
    assert not (out / "source").exists() and not (second / "source").exists()


def test_failed_child_launch_records_terminal_failure(inputs, tmp_path, monkeypatch):
    out, _ = prepared(inputs, tmp_path)

    def unavailable(*args, **kwargs):
        raise OSError("test child unavailable")

    monkeypatch.setattr(design.subprocess, "run", unavailable)
    assert design.run_prepared(out) == 1
    assert json.loads((out / "status.json").read_text())["state"] == "failed"
    result = json.loads((out / "result.json").read_text())
    assert result["decision"]["verdict"] == "inconclusive" and "could not launch" in result["decision"]["reason"]


def test_real_fake_comparison_executes_current_code_end_to_end(inputs, tmp_path, monkeypatch):
    # Only FakeClient is used, with real audit/tuning/outer loops and paired
    # analysis. Simulate preparation under old code, then execute current code.
    old = deepcopy(design.current_implementation(ROOT))
    old["implementation_files"]["src/capstrat/gen/revise.py"] = "0" * 64
    old["implementation_id"] = design.digest(design.canonical(old["implementation_files"]))
    with monkeypatch.context() as patch:
        patch.setattr(design, "current_implementation", lambda root: old)
        out, manifest = prepared(inputs, tmp_path)
    code = design.run_prepared(out)
    assert code == 0, (out / "execution.log").read_text()
    result = json.loads((out / "result.json").read_text())
    assert result["state"] == "complete" and result["decision"]["verdict"] in {"keep", "not_adopted"}
    assert result["manifest_sha256"] == design.digest((out / "manifest.json").read_bytes())
    execution = json.loads((out / result["execution_path"]).read_text())
    assert result["execution_sha256"] == design.digest((out / "execution.json").read_bytes())
    assert execution["implementation_id"] != manifest["implementation_id"]
    assert execution["implementation_id"] == execution["final_implementation_id"]
    assert execution["code_changed_since_preparation"] and not execution["changed_during_run"]
    assert design.run_status(out)["state"] == "current"
    assert set(result["reports"]) == {"baseline", "variant"}
    for stage, identity in result["reports"].items():
        path = out / identity["path"]
        assert design.digest(path.read_bytes()) == identity["sha256"]
        report = json.loads(path.read_text())
        cfg = yaml.safe_load((out / execution["configs"][stage]["path"]).read_text())
        assert report["meta"]["config"] == cfg
    comparison = json.loads((out / result["comparison_path"]).read_text())
    assert design.complete_pairs(comparison, manifest)
    variant_calls = [json.loads(line) for line in (out / "logs/variant_calls.jsonl").read_text().splitlines()]
    assert any(call["cached"] for call in variant_calls)  # first revisions share the exact baseline prompt
    for stage, identity in result["call_logs"].items():
        assert identity["sha256"] == design.digest((out / identity["path"]).read_bytes())
        assert all(row["model"] == "fake" and row["provider"] == "fake" for row in result["observed_models"][stage])
    assert any(row["cached"] for row in result["observed_models"]["variant"])
    assert result["spent_usd"] == 0 and result["max_cost_usd"] == 1.0
    with pytest.raises(ValueError, match="refusing re-execution"):
        design.run_prepared(out)


@pytest.mark.parametrize("drift", [False, True])
def test_shared_spend_and_midrun_code_change_detection(inputs, tmp_path, monkeypatch, drift):
    out, manifest = prepared(inputs, tmp_path)
    manifest["model_profile"]["client"] = {"client": "fake", "responses": [], "max_cost_usd": 1.0}
    monkeypatch.setattr(design, "verify_bundle", lambda path: manifest)
    design.write_json(out / "status.json", {"state": "launching", "token": "test", "launcher_pid": os.getppid()})
    current = design.current_implementation(ROOT)
    final = deepcopy(current)
    if drift:
        final["implementation_files"]["src/capstrat/gen/revise.py"] = "0" * 64
        final["implementation_id"] = design.digest(design.canonical(final["implementation_files"]))
    identities = [current, final]
    monkeypatch.setattr(design, "current_implementation", lambda root: identities.pop(0) if len(identities) > 1 else identities[0])

    class CostedFake(FakeClient):
        def generate(self, system, messages, *, max_tokens=16000):
            self.calls += 1
            return LLMResponse("unused", model="fake", provider="fake", cost_usd=0.6)

    inner = CostedFake([])
    shared = CachedClient(inner, tmp_path / "budget_cache", max_cost_usd=1.0)
    builds, stages = [], []

    def build(*args, **kwargs):
        builds.append(True)
        return shared

    def run(cfg, client, destination):
        stages.append((destination.name, client.spent_usd, id(client)))
        client.generate("system", [Message("user", destination.name)], sample_index=1)
        if destination.name == "variant":
            with pytest.raises(SpendCapError):
                client.generate("system", [Message("user", "third uncached call")], sample_index=2)
        design.write_json(destination / "report.json", {})

    monkeypatch.setattr(design, "make_client", build)
    monkeypatch.setattr(design.experiment, "run_experiment", run)
    monkeypatch.setattr(design, "compare_reports", lambda *args, **kwargs: {})
    monkeypatch.setattr(design, "save_comparison", lambda path, value: design.write_json(path, value))
    monkeypatch.setattr(design, "complete_pairs", lambda *args: True)
    monkeypatch.setattr(design, "decision", lambda *args: {"verdict": "not_adopted", "reason": "fixture"})
    assert design.execute(out, "test", False) == 0
    assert len(builds) == 1 and len({stage[2] for stage in stages}) == 1
    assert stages[1][1] == pytest.approx(0.6) and inner.calls == 2
    result = json.loads((out / "result.json").read_text())
    assert result["spent_usd"] == pytest.approx(1.2)  # one in-flight call can cross the cap
    assert result["state"] == ("outdated" if drift else "complete")
    assert design.run_status(out)["state"] == ("outdated" if drift else "current")
    if drift:
        assert result["decision"]["verdict"] == "inconclusive"


def test_latest_defaults_regenerate_runtime_config_and_record_transition(inputs, tmp_path, monkeypatch):
    out, manifest = prepared(inputs, tmp_path)
    prepared_cfg = design.read_mapping(out / "configs/baseline.yaml")
    monkeypatch.setitem(design.experiment.DEFAULTS, "max_repair_frac", 0.04)
    assert design.verify_bundle(out) == manifest  # old implicit defaults do not block current execution
    execution = design.execution_metadata(out, manifest)
    runtime = design.read_mapping(out / execution["configs"]["baseline"]["path"])
    assert runtime["max_repair_frac"] == 0.04
    assert execution["config_changes_since_preparation"]["baseline"]["max_repair_frac"] == {
        "prepared": prepared_cfg["max_repair_frac"], "executed": 0.04,
    }
    for key, value in inputs[-2]["common"].items():
        assert runtime[key] == value


def test_failed_execution_setup_has_no_unverified_execution_pointer(inputs, tmp_path, monkeypatch):
    out, _ = prepared(inputs, tmp_path)
    design.write_json(out / "status.json", {"state": "launching", "token": "test", "launcher_pid": os.getppid()})

    def fail(*args):
        raise ValueError("setup failed before execution evidence")

    monkeypatch.setattr(design, "execution_metadata", fail)
    assert design.execute(out, "test", False) == 1
    result = json.loads((out / "result.json").read_text())
    assert result["state"] == "failed" and result["execution_path"] is None and result["execution_sha256"] is None


@pytest.mark.parametrize("dependency,expected", [("openai", "current"), ("anthropic", "current"), ("numpy", "outdated")])
def test_currentness_distinguishes_algorithm_dependencies_from_sdk_confounds(inputs, tmp_path, monkeypatch, dependency, expected):
    out, manifest = prepared(inputs, tmp_path)
    before = design.current_implementation(ROOT)
    execution = {**before, **{"final_" + key: value for key, value in before.items()}, "changed_during_run": False}
    design.write_json(out / "execution.json", execution)
    design.write_json(out / "result.json", {"state": "complete", "execution_path": "execution.json",
                      "execution_sha256": design.digest((out / "execution.json").read_bytes())})
    after = deepcopy(before)
    after["environment"][dependency] += ".changed"
    after["environment_id"] = design.digest(design.canonical(after["environment"]))
    monkeypatch.setattr(design, "current_implementation", lambda root: after)
    status = design.run_status(out)
    assert status["state"] == expected and dependency in status["environment_differences"]


def test_legacy_evidence_is_outdated_not_reexecuted(inputs, tmp_path):
    out, manifest = prepared(inputs, tmp_path)
    design.write_json(out / "result.json", {"state": "complete", "decision": {"verdict": "keep"}})
    assert design.run_status(out)["state"] == "outdated"
    manifest.pop("execution_policy")
    design.write_json(out / "manifest.json", manifest)
    with pytest.raises(ValueError, match="outdated"):
        design.run_prepared(out)


def test_incomplete_baseline_blocks_variant(inputs, tmp_path, monkeypatch):
    # Break both frozen starts before preparation: real audit must fail and
    # the runner must stop before buying any variant completions.
    for path in inputs[2].glob("*.py"):
        path.write_text("PARAMS = {}\ndef policy(obs, theta):\n    return 'invalid-action'\n")
    out, _ = prepared(inputs, tmp_path)
    assert design.run_prepared(out) == 2, (out / "execution.log").read_text()
    result = json.loads((out / "result.json").read_text())
    assert result["state"] == "inconclusive" and result["decision"]["verdict"] == "inconclusive"
    assert set(result["reports"]) == {"baseline"} and result["comparison_path"] is None
    assert not (out / "variant").exists()


def test_shipped_protocols_keep_registered_scientific_budget(inputs):
    for name in ("memory", "targeted"):
        protocol = design.read_mapping(ROOT / "configs/designs" / f"{name}.yaml")
        common = protocol["common"]
        assert (common["n_starts"], common["rounds"], common["budget"], common["seeds"]) == (8, 5, 3000, 2)
        design.stage_configs(protocol, inputs[-1])
