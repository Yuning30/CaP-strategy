"""Targeted edits select one global leak without changing the default protocol."""

from dataclasses import replace
import hashlib
import json
from pathlib import Path

import pytest

from capstrat.eval.leaks import Leak, LeakReport
from capstrat.games import get_adapter
from capstrat.gen.revise import (
    REVISE_PROMPT_VERSION, build_revise_prompt, revise_sample_index, targeted_leak_text,
)
from capstrat.llm.base import LLMClient, LLMResponse
from capstrat.loop import Hooks, Tuned, run_outer
from capstrat.program import load_program

ROOT = Path(__file__).resolve().parents[1]


def source(marker):
    return f'PARAMS = {{}}\n\n# {marker}\ndef policy(obs, theta):\n    return obs.legal_actions[0]\n'


class ScriptedClient(LLMClient):
    name = "targeted-test"
    accepts_sample_index = True

    def __init__(self, codes):
        self.codes = iter(codes)
        self.calls = []

    def generate(self, system, messages, *, max_tokens=16000, sample_index=0):
        self.calls.append((system, list(messages), max_tokens, sample_index))
        return LLMResponse(text=f"```python\n{next(self.codes)}```", model="test", provider="fake", cost_usd=0.0)


def report():
    # Globally ranked: the seat-1 fix beats the seat-0 fix even though seat 0
    # loses more value against a fixed (rather than re-adapting) opponent.
    first = Leak(1, "TARGET_SEAT_ONE", {}, {"call": 0.4, "fold": 0.6}, "call",
                 {"call": 1.0, "fold": 0.0}, 0.3, 0.5, 0.6,
                 fix_gain=0.2, fix_policy={"call": 0.8, "fold": 0.2})
    second = replace(first, seat=0, situation="OTHER_SEAT_ZERO", fix_gain=0.1, value_lost=0.8)
    return LeakReport("kuhn", 0.5, 1.0, 0.5, (0.4, 0.6), [first, second], 2, 0, 0.0)


def hooks_for(scores, *, leak_hook=None):
    def tune(game, path, cfg):
        round_ = int(Path(path).stem.split("_")[-1])
        return Tuned({}, scores[round_])

    return Hooks(tune=tune, leaks=leak_hook or (lambda *args: report()))


@pytest.mark.parametrize("memory", [None, "PREVIOUS_REJECTION_CONTEXT"])
def test_full_mode_retains_original_prompt_and_version(memory):
    program = load_program(ROOT / "programs/kuhn/soft_threshold.py", "kuhn")
    args = (get_adapter("kuhn"), program.source, program.params, program.init_theta(), 0.1234)
    implicit = build_revise_prompt(*args, tuned=True, leak_text="LEAKS-HERE", memory_text=memory)
    explicit = build_revise_prompt(*args, tuned=True, leak_text="LEAKS-HERE", memory_text=memory, edit_mode="full")
    assert implicit == explicit
    if memory is None:
        assert hashlib.sha256("\0".join(implicit).encode()).hexdigest() == (
            "7dd520e205b4a4f872298097b3b98897007b5092508e02dde03f244bc0214fed"
        )
    assert REVISE_PROMPT_VERSION == "revise-v1"


def test_target_is_one_global_leak_and_preserves_scores_without_other_advice():
    original = report()
    text = targeted_leak_text(original)
    assert "1. player 1, TARGET_SEAT_ONE" in text
    assert "OTHER_SEAT_ZERO" not in text and "2. player" not in text
    assert "normalized: 1.0000" in text and "0.4000 per hand" in text and "0.6000 per hand" in text
    assert "reached 50.00%" in text and "lost 0.3000" in text and "gains 0.2000" in text
    assert "These are symptoms" not in text  # no broad structural-redesign advice
    assert len(original.leaks) == 2


def test_target_selection_preserves_canonical_exact_ties_and_filters_tiny_losses():
    original = report()
    tied = replace(original.leaks[0], seat=0)
    original.leaks = [original.leaks[0], tied]
    assert "1. player 1" in targeted_leak_text(original)
    original.leaks.reverse()
    assert "1. player 0" in targeted_leak_text(original)
    original.leaks[0] = replace(original.leaks[0], value_lost=1e-6)
    assert "1. player 1" in targeted_leak_text(original)


def test_outer_forwards_targeted_mode_and_composes_rejected_memory(tmp_path):
    start = tmp_path / "start.py"
    start.write_text(source("START"))
    client = ScriptedClient([source("FAILED_TARGET_FIX"), source("SECOND_FIX")])
    result = run_outer(
        client, "kuhn", start, "full", rounds=2, out_dir=tmp_path / "run",
        hooks=hooks_for({0: 0.5, 1: 0.7, 2: 0.4}), revise_memory=2, edit_mode="targeted",
        k_leaks=0,  # full-mode display count must not erase the targeted decision
    )
    assert [record.accepted for record in result.records] == [True, False, True]
    assert result.edit_mode == "targeted" and result.stopped == "rounds"
    assert result.records[2].memory_rounds == [1]
    for round_, (_, messages, _, index) in enumerate(client.calls, 1):
        user = messages[0].content
        assert "smallest structural change" in user and "ONLY the single target" in user
        assert "Preserve unrelated logic" in user and "complete revised program" in user
        assert "Do not return a patch" in user and "OTHER_SEAT_ZERO" not in user
        assert "TARGET_SEAT_ONE" in user and "an optimizer will retune all PARAMS" in user
        assert "Change its STRUCTURE and logic to fix the problems" not in user
        assert index == revise_sample_index(0, "full", round_)
    second = client.calls[1][1][0].content
    assert "Rejected round 1" in second and "FAILED_TARGET_FIX" in second
    assert "does not broaden the scope" in second
    saved = json.loads((tmp_path / "run/outer.json").read_text())
    assert saved["edit_mode"] == "targeted" and saved["records"][2]["memory_rounds"] == [1]


@pytest.mark.parametrize("failure", ["exception", "empty", "tiny_loss"])
@pytest.mark.parametrize("patience,expected_stop,expected_rounds", [(5, "rounds", 2), (1, "patience", 1)])
def test_missing_target_records_zero_call_failure_and_keeps_incumbent(
    tmp_path, failure, patience, expected_stop, expected_rounds,
):
    def unavailable(*args):
        if failure == "exception":
            raise RuntimeError("leak solver unavailable")
        value = report()
        value.leaks = [] if failure == "empty" else [replace(value.leaks[0], value_lost=1e-6)]
        return value

    start = tmp_path / "start.py"
    start.write_text(source("START"))
    client = ScriptedClient([])
    result = run_outer(
        client, "kuhn", start, "full", rounds=2, patience=patience, out_dir=tmp_path / "run",
        hooks=hooks_for({0: 0.5}, leak_hook=unavailable), edit_mode="targeted", revise_memory=2,
    )
    assert client.calls == [] and result.best_round == 0
    assert result.stopped == expected_stop and len(result.records) == expected_rounds + 1
    for round_, record in enumerate(result.records[1:], 1):
        assert not record.valid and not record.accepted and record.llm_calls == 0
        assert record.code_path is None and record.leak_text is None and record.memory_rounds == []
        assert record.best_normalized == result.records[0].normalized
        assert record.sample_index == revise_sample_index(0, "full", round_)
        assert "targeted revision skipped" in record.error
    saved = json.loads((tmp_path / "run/outer.json").read_text())
    assert saved["edit_mode"] == "targeted" and saved["stopped"] == expected_stop
    assert len(saved["records"]) == expected_rounds + 1 and saved["elapsed_seconds"] > 0


def test_full_mode_still_falls_back_to_score_when_leaks_fail(tmp_path):
    def unavailable(*args):
        raise RuntimeError("leak solver unavailable")

    start = tmp_path / "start.py"
    start.write_text(source("START"))
    client = ScriptedClient([source("REVISION")])
    result = run_outer(
        client, "kuhn", start, "full", rounds=1, out_dir=tmp_path / "run",
        hooks=hooks_for({0: 0.5, 1: 0.4}, leak_hook=unavailable),
    )
    assert len(client.calls) == 1 and result.records[1].accepted and result.edit_mode == "full"
    assert "smallest structural change" not in client.calls[0][1][0].content


def test_skipped_target_clears_shown_memory_but_retains_history_for_next_call(tmp_path):
    leak_calls = 0

    def intermittent(*args):
        nonlocal leak_calls
        leak_calls += 1
        if leak_calls == 2:
            raise RuntimeError("temporary leak failure")
        return report()

    start = tmp_path / "start.py"
    start.write_text(source("START"))
    client = ScriptedClient([source("REJECTED_FIX"), source("NEXT_FIX")])
    result = run_outer(
        client, "kuhn", start, "full", rounds=3, patience=5, out_dir=tmp_path / "run",
        hooks=hooks_for({0: 0.5, 1: 0.7, 3: 0.4}, leak_hook=intermittent),
        edit_mode="targeted", revise_memory=2,
    )
    assert len(client.calls) == 2 and not result.records[1].accepted
    skipped, resumed = result.records[2:]
    assert skipped.llm_calls == 0 and skipped.memory_text is None and skipped.memory_rounds == []
    assert resumed.accepted and resumed.memory_rounds == [1]
    assert resumed.memory_text in client.calls[1][1][0].content
    assert "REJECTED_FIX" in resumed.memory_text
    saved = json.loads((tmp_path / "run/outer.json").read_text())
    assert saved["records"][2]["memory_text"] is None and saved["records"][2]["memory_rounds"] == []
    assert saved["records"][3]["memory_rounds"] == [1]


def test_targeted_retries_are_contract_only_and_do_not_enforce_edit_size(tmp_path):
    start = tmp_path / "start.py"
    start.write_text(source("START"))
    rewritten = ('PARAMS = {}\n# Entirely rewritten but valid: instruction compliance is not an audit rule.\n'
                 'def policy(obs, theta):\n    weights = {}\n    for action in obs.legal_actions:\n'
                 '        weights[action] = 1\n    return weights\n')
    client = ScriptedClient(["PARAMS = {}\ndef policy(obs, theta):\n    return 'illegal-choice'\n", rewritten])
    result = run_outer(
        client, "kuhn", start, "full", rounds=1, out_dir=tmp_path / "run",
        hooks=hooks_for({0: 0.5, 1: 0.4}), edit_mode="targeted",
    )
    assert len(client.calls) == 2 and result.records[1].accepted
    retry = client.calls[1][1][-1].content.lower()
    assert "illegal-choice" in retry
    assert "target_seat_one" not in retry and "exploitability" not in retry
    assert "smallest structural change" not in retry
    assert Path(result.records[1].code_path).read_text() == rewritten


@pytest.mark.parametrize("mode", ["", "minimal", None, True, 2])
def test_unknown_modes_are_rejected_before_files_or_calls(tmp_path, mode):
    with pytest.raises(ValueError, match="edit_mode"):
        run_outer(ScriptedClient([]), "kuhn", tmp_path / "missing.py", "full", 1,
                  out_dir=tmp_path, edit_mode=mode)


@pytest.mark.parametrize("arm", ["tune_score", "leaks_notune", "score_notune", "best_of_n"])
def test_targeted_mode_requires_full_arm(tmp_path, arm):
    with pytest.raises(ValueError, match="only for the full arm"):
        run_outer(ScriptedClient([]), "kuhn", tmp_path / "missing.py", arm, 1,
                  out_dir=tmp_path, edit_mode="targeted")


@pytest.mark.parametrize("tuned,leak", [(False, "target"), (True, None), (True, "  ")])
def test_targeted_prompt_requires_tuned_nonempty_target(tuned, leak):
    program = load_program(source("START"), "kuhn")
    with pytest.raises(ValueError, match="require tuned feedback"):
        build_revise_prompt(get_adapter("kuhn"), program.source, program.params, {}, 0.5,
                            tuned=tuned, leak_text=leak, edit_mode="targeted")
