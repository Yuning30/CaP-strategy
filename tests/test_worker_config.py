"""Legacy generation concurrency must not scale with new CPU defaults."""

import sys
from pathlib import Path

import pytest
import yaml

from capstrat import resources

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_e1


@pytest.mark.parametrize(
    "options, expected_cpu, expected_llm",
    [
        ({}, 127, 8),
        ({"workers": 2}, 2, 2),
        ({"llm_workers": 3}, 127, 3),
        ({"workers": 2, "llm_workers": 3}, 2, 3),
        ({"tuner_kwargs": {"n_jobs": 4}}, 31, 8),
    ],
)
def test_legacy_generation_concurrency(tmp_path, monkeypatch, options, expected_cpu, expected_llm):
    monkeypatch.setattr(resources, "available_cpu_count", lambda: 128)
    path = tmp_path / "experiment.yaml"
    path.write_text(yaml.safe_dump({"client": {"client": "fake"}, **options}))
    cfg = run_e1.load_config(path)
    assert cfg["workers"] == expected_cpu
    assert cfg["llm_workers"] == expected_llm
    # The library entry point resolves already loaded configs again; this must
    # retain the original generation limit even though workers is now concrete.
    assert run_e1._resolve_config(cfg)["llm_workers"] == expected_llm
