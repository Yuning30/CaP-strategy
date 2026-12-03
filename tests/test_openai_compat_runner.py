"""Generic endpoint integration with the experiment CLI; no network calls."""

from pathlib import Path

import pytest
import yaml

from capstrat.llm import OpenAICompatClient, make_client


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import run_experiment

    def no_calls(*args, **kwargs):
        pytest.fail("cost previews and refused runs must not call the model")

    monkeypatch.setattr(OpenAICompatClient, "generate", no_calls)
    monkeypatch.setattr(run_experiment, "run_experiment", no_calls)
    return run_experiment


@pytest.mark.parametrize("base_url, options", [
    ("http://127.0.0.1:8000/v1", {}),
    ("http://gpu-lab:8000/v1", {"paid": False}),
])
def test_free_generic_endpoint_preview_is_zero(runner, tmp_path, base_url, options):
    cfg = {
        **runner.DEFAULTS,
        "client": {
            "client": "openai_compat", "model": "local-model", "base_url": base_url,
            "api_key_env": "VLLM_API_KEY", **options,
        },
        "games": ["kuhn"], "n_starts": 2, "rounds": 0,
        "cache_dir": str(tmp_path / "cache"), "log_path": str(tmp_path / "calls.jsonl"),
    }
    client = make_client(cfg["client"], cache_dir=cfg["cache_dir"])
    preview = runner.preview(cfg, client)
    assert preview["expected_calls"] == 2
    assert preview["expected_cost_usd"] == 0.0
    assert preview["worst_case_cost_usd"] == 0.0
    assert preview["ceiling_cost_usd"] == 0.0
    path = tmp_path / "local.yaml"
    path.write_text(yaml.safe_dump(cfg))
    assert runner.main(["--config", str(path), "--dry-run"]) == 0


def test_remote_generic_endpoint_refuses_without_yes(runner, tmp_path, capsys):
    cfg = {
        "client": {
            "client": "openai_compat", "model": "hosted-model", "base_url": "https://api.example.com/v1",
            "api_key_env": "HOSTED_TEST_API_KEY", "max_cost_usd": 0.5,
        },
        "games": ["kuhn"], "n_starts": 2, "rounds": 0,
        "cache_dir": str(tmp_path / "cache"), "log_path": str(tmp_path / "calls.jsonl"),
    }
    path = tmp_path / "remote.yaml"
    path.write_text(yaml.safe_dump(cfg))
    assert runner.main(["--config", str(path)]) == 2
    assert "rerun with --yes" in capsys.readouterr().err
    assert runner.main(["--config", str(path), "--dry-run"]) == 0
