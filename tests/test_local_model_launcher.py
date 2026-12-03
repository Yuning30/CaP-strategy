"""The launcher must verify CUDA/NVML identity before sharing a GPU."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import serve_local_model


def test_checked_numeric_device_preserves_requested_gpu(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "7")
    observed = {}

    def probe(command, *, env, text):
        observed.update(command=command, env=env, text=text)
        return "abc-123\n"

    monkeypatch.setattr(serve_local_model.subprocess, "check_output", probe)
    env = serve_local_model.checked_cuda_env(Path("/server/python"), "2", "GPU-abc-123")
    assert env["CUDA_VISIBLE_DEVICES"] == "2"
    assert env["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
    assert observed["command"][0] == "/server/python"
    assert "get_device_properties(0).uuid" in observed["command"][2]
    assert observed["env"] == env


def test_checked_numeric_device_rejects_mismatched_order(monkeypatch):
    monkeypatch.setattr(
        serve_local_model.subprocess, "check_output", lambda *args, **kwargs: "other-gpu\n"
    )
    with pytest.raises(ValueError, match="CUDA/NVML GPU mapping mismatch.*refusing to launch"):
        serve_local_model.checked_cuda_env(Path("/server/python"), "2", "GPU-requested-gpu")
