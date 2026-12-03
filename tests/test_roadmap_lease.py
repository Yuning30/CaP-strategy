"""Lease cleanup must never signal a reused PID or an active E1 job."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import signal
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import roadmap_lease


@pytest.fixture
def lease(tmp_path, monkeypatch):
    records = {"server": {"pid": 111, "pgid": 111, "start_ticks": "1234", "cmdline_sha256": "server-hash"},
               "sampler": {"pid": 222, "pgid": 222, "start_ticks": "5678", "cmdline_sha256": "sampler-hash"}}
    path = tmp_path / "lease.json"
    path.write_text(json.dumps(records))
    (tmp_path / "job.json").write_text(json.dumps({"state": "complete"}))
    identities = {record["pid"]: deepcopy(record) for record in records.values()}
    monkeypatch.setattr(roadmap_lease, "task2_activity", lambda job: None)
    monkeypatch.setattr(roadmap_lease, "process_identity", lambda pid: identities.get(pid))
    signals = []
    monkeypatch.setattr(roadmap_lease.os, "killpg", lambda pid, sig: signals.append(("group", pid, sig)))
    monkeypatch.setattr(roadmap_lease.os, "kill", lambda pid, sig: signals.append(("pid", pid, sig)))
    return path, identities, signals


def test_cleanup_signals_only_verified_group_and_sampler(lease):
    path, _, signals = lease
    result = roadmap_lease.cleanup_lease(path, path.parent, grace_seconds=0)
    assert result["state"] == "signaled"
    assert signals == [("group", 111, signal.SIGTERM), ("pid", 222, signal.SIGTERM)]


@pytest.mark.parametrize("target,field", [(111, "start_ticks"), (111, "cmdline_sha256"),
                                         (111, "pgid"), (222, "start_ticks"), (222, "cmdline_sha256")])
def test_reused_or_mismatched_identity_prevents_every_signal(lease, target, field):
    path, identities, signals = lease
    identities[target][field] = "different"
    result = roadmap_lease.cleanup_lease(path, path.parent, grace_seconds=0)
    assert result["state"] == "skipped" and not signals
    assert "identity differs" in result["reason"]


def test_stop_during_e1_never_signals_server(lease):
    path, _, signals = lease
    (path.parent / "job.json").write_text(json.dumps({"state": "running"}))
    result = roadmap_lease.cleanup_lease(path, path.parent, grace_seconds=0)
    assert result["state"] == "skipped" and not signals
    assert "not terminal" in result["reason"]


def test_terminal_record_with_active_e1_is_not_enough(lease, monkeypatch):
    path, _, signals = lease
    monkeypatch.setattr(roadmap_lease, "task2_activity", lambda job: "Task 2 experiment remains active")
    result = roadmap_lease.cleanup_lease(path, path.parent, grace_seconds=0)
    assert result["state"] == "skipped" and not signals
    assert "remains active" in result["reason"]


def test_finite_exit_grace_allows_supervisor_to_finish(lease, monkeypatch):
    path, _, signals = lease
    checks = iter(["supervisor is finishing", None])
    monkeypatch.setattr(roadmap_lease, "task2_activity", lambda job: next(checks))
    sleeps = []
    monkeypatch.setattr(roadmap_lease.time, "sleep", sleeps.append)
    result = roadmap_lease.cleanup_lease(path, path.parent)
    assert result["state"] == "signaled" and sleeps and signals


def test_last_moment_identity_change_is_not_signaled(lease, monkeypatch):
    path, identities, signals = lease
    reads = 0

    def identity(pid):
        nonlocal reads
        reads += 1
        if reads == 3:  # First recheck, before the server group signal.
            return {**identities[pid], "start_ticks": "reused"}
        return identities[pid]

    monkeypatch.setattr(roadmap_lease, "process_identity", identity)
    result = roadmap_lease.cleanup_lease(path, path.parent, grace_seconds=0)
    assert result["state"] == "skipped" and not signals
    assert "changed before signaling" in result["reason"]


def test_process_identity_reads_start_ticks_and_raw_command_hash(tmp_path, monkeypatch):
    process = tmp_path / "123"
    process.mkdir()
    fields = ["S"] + ["0"] * 18 + ["98765"] + ["0"] * 4
    (process / "stat").write_text("123 (python worker) " + " ".join(fields))
    command = b"python\0vllm\0serve\0"
    (process / "cmdline").write_bytes(command)
    monkeypatch.setattr(roadmap_lease.os, "getpgid", lambda pid: 123)
    assert roadmap_lease.process_identity(123, tmp_path) == {
        "pid": 123, "pgid": 123, "start_ticks": "98765",
        "cmdline_sha256": hashlib.sha256(command).hexdigest(),
    }


def test_orphaned_e1_child_is_detected_without_live_supervisor(tmp_path):
    child = tmp_path / "456"
    child.mkdir()
    (child / "stat").write_text("456 (python) S 1 2 3")
    command = ["/python", "/snapshot/run_experiment.py", "--config", "/task2/e1.yaml", "--out", "/task2/e1"]
    (child / "cmdline").write_bytes(b"\0".join(value.encode() for value in command) + b"\0")
    job = {"pid": 123, "command": command}
    assert "PID 456 remains active" in roadmap_lease.task2_activity(job, tmp_path)
    (child / "cmdline").write_bytes(b"python\0unrelated.py\0")
    assert roadmap_lease.task2_activity(job, tmp_path) is None
