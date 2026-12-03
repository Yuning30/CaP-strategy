"""Status uses completed artifacts without contacting models or CUDA."""

import json
from pathlib import Path
import sys
from urllib.error import URLError

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import roadmap_status


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def test_progress_uses_job_output_and_counts_only_complete_samples(tmp_path, monkeypatch):
    task = tmp_path / "results/task2"
    output = task / "actual-output"
    config = task / "e1.yaml"
    calls = task / "calls.jsonl"
    write_json(task / "job.json", {
        "state": "running", "pid": 123, "config": str(config),
        "command": ["python", "run_experiment.py", "--out", str(output)],
    })
    config.write_text(yaml.safe_dump({
        "out": str(task / "ignored-output"), "games": ["leduc", "goofspiel"],
        "n_starts": 20, "log_path": str(calls),
        "client": {"base_url": "http://127.0.0.1:8000/v1"},
    }))
    write_json(output / "leduc/starts/sample_000.json", {"valid": True})
    write_json(output / "leduc/starts/sample_001.json", {"valid": False})
    (output / "leduc/starts/sample_002.json").write_text('{"valid":')
    calls.write_text(
        json.dumps({"cached": True, "input_tokens": 10, "output_tokens": 20}) + "\n" +
        json.dumps({"cached": False, "input_tokens": 30, "output_tokens": 40, "error": "refused"}) +
        '\n{"cached":'
    )
    server = task / "local_server"
    server.mkdir()
    (server / "server.pid").write_text("456")
    (server / "gpu-memory.jsonl").write_text(json.dumps({
        "timestamp_utc": "2026-10-22T23:10:00+00:00", "engine_memory_mib": 35000,
        "gpu_memory_free_mib": 6000,
    }) + "\n" + json.dumps({
        "timestamp_utc": "2026-10-22T23:11:00+00:00", "engine_memory_mib": 36000,
        "gpu_memory_free_mib": 5000,
    }))
    write_json(tmp_path / "results/roadmap_status.json", {
        "tasks": {"4": {"state": "blocked", "depends_on": ["3"]}}
    })
    monkeypatch.setattr(roadmap_status, "pid_alive", lambda pid: pid == 123)
    monkeypatch.setattr(roadmap_status.urllib.request, "urlopen",
                        lambda *args, **kwargs: pytest.fail("unexpected network call"))
    status = roadmap_status.collect(task, root=tmp_path, check_health=False)
    observed = status["task2"]
    assert observed["out"] == str(output)
    assert observed["job"]["pid_alive"] is True
    assert observed["games"]["leduc"] == {
        "completed": 2, "valid": 1, "expected": 20, "unreadable_or_incomplete": 1,
    }
    assert observed["games"]["goofspiel"]["completed"] == 0
    assert observed["llm"]["cached"]["input_tokens"] == 10
    assert observed["llm"]["uncached"]["output_tokens"] == 40
    assert observed["llm"]["total"]["calls"] == 2
    assert observed["llm"]["unreadable_lines"] == 1
    assert observed["llm"]["uncached"]["errors"] == 1
    assert observed["server"]["pid_alive"] is False
    assert observed["server"]["memory"]["max_engine_memory_mib"] == 36000
    assert observed["server"]["memory"]["min_gpu_free_mib"] == 5000
    assert status["roadmap"]["tasks"]["4"]["depends_on"] == ["3"]
    assert "2/20 generation samples complete, 1 valid" in roadmap_status.render(status)
    json.dumps(status)  # The optional machine output remains serializable.


@pytest.mark.parametrize("state, expected", [("S", True), ("Z", False), ("X", False)])
def test_process_presence_excludes_zombies(tmp_path, state, expected):
    (tmp_path / "123").mkdir()
    (tmp_path / "123/stat").write_text(f"123 (a name with ) parentheses) {state} 1 2 3")
    assert roadmap_status.pid_alive(123, tmp_path) is expected
    assert roadmap_status.pid_alive(999, tmp_path) is False


def test_missing_artifacts_report_unknown_without_network(tmp_path, monkeypatch):
    monkeypatch.setattr(roadmap_status.urllib.request, "urlopen",
                        lambda *args, **kwargs: pytest.fail("unexpected network call"))
    status = roadmap_status.collect(tmp_path / "task2", root=tmp_path)
    assert status["task2"]["job"]["pid_alive"] is None
    assert status["task2"]["llm"]["total"]["calls"] == 0
    assert status["task2"]["server"]["health"]["state"] == "not checked"
    assert "roadmap" not in status
    assert "recorded state=unknown" in roadmap_status.render(status)


def test_health_uses_only_local_get_and_reports_failure(monkeypatch):
    requests = []

    def failed(url, *, timeout):
        requests.append((url, timeout))
        raise URLError("connection refused")

    monkeypatch.setattr(roadmap_status.urllib.request, "urlopen", failed)
    assert roadmap_status.health("http://127.0.0.1:8000/v1")["state"] == "unreachable"
    assert requests == [("http://127.0.0.1:8000/health", 2)]
    assert roadmap_status.health("https://provider.example/v1")["state"] == "not checked"
    assert len(requests) == 1
