"""Experiment config validation for opt-in roadmap design comparisons."""

from pathlib import Path

import pytest
import yaml


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import run_experiment

    return run_experiment


@pytest.mark.parametrize("memory", [-1, True, 1.5, "3"])
def test_invalid_revision_memory_rejected_before_generation(runner, tmp_path, memory):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({"client": {"client": "fake"}, "arms": ["full"], "revise_memory": memory}))
    with pytest.raises(ValueError, match="non-negative integer"):
        runner.load_config(path)


@pytest.mark.parametrize("arm", ["best_of_n", "score_notune", "leaks_notune"])
def test_memory_requires_tuned_revision_arm(runner, tmp_path, arm):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({"client": {"client": "fake"}, "arms": [arm], "revise_memory": 3}))
    with pytest.raises(ValueError, match="tuned revision arms"):
        runner.load_config(path)


def test_default_memory_preserves_all_existing_arms(runner, tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({"client": {"client": "fake"}}))
    cfg = runner.load_config(path)
    assert cfg["revise_memory"] == 0
    assert cfg["edit_mode"] == "full"
    assert cfg["arms"] == list(runner.ARMS)


@pytest.mark.parametrize("mode", ["patch", "", True, None, ["targeted"]])
def test_unknown_edit_mode_rejected_before_generation(runner, tmp_path, mode):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({"client": {"client": "fake"}, "arms": ["full"], "edit_mode": mode}))
    with pytest.raises(ValueError, match="edit_mode must be"):
        runner.load_config(path)


@pytest.mark.parametrize("arm", ["best_of_n", "score_notune", "leaks_notune", "tune_score"])
def test_targeted_edits_require_tuned_leak_feedback(runner, tmp_path, arm):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({"client": {"client": "fake"}, "arms": ["full", arm], "edit_mode": "targeted"}))
    with pytest.raises(ValueError, match="only for the full arm"):
        runner.load_config(path)


def test_targeted_edits_can_combine_with_adopted_memory(runner, tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({"client": {"client": "fake"}, "arms": ["full"], "edit_mode": "targeted", "revise_memory": 3}))
    cfg = runner.load_config(path)
    assert cfg["edit_mode"] == "targeted" and cfg["revise_memory"] == 3
