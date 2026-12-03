"""Failed-revision memory changes only explicitly enabled revision feedback."""

import hashlib
import json
import math
from pathlib import Path

import pytest

from capstrat.games import get_adapter
from capstrat.gen.rejection_memory import MAX_DIFF_CHARS, MAX_MEMORY_CHARS, RejectedRevision, render_memory, short_diff
from capstrat.gen.revise import REVISE_PROMPT_VERSION, build_revise_prompt
from capstrat.llm.base import LLMClient, LLMResponse
from capstrat.loop import Hooks, Tuned, run_outer
from capstrat.program import load_program

ROOT = Path(__file__).resolve().parents[1]


def source(marker):
    return f'PARAMS = {{}}\n\n# {marker}\ndef policy(obs, theta):\n    return obs.legal_actions[0]\n'


def fenced(code):
    return f"```python\n{code}```"


class ScriptedClient(LLMClient):
    name = "memory-test"
    accepts_sample_index = True

    def __init__(self, replies):
        self.replies = iter(replies)
        self.calls = []

    def generate(self, system, messages, *, max_tokens=16000, sample_index=0):
        self.calls.append((system, list(messages), max_tokens, sample_index))
        return LLMResponse(text=next(self.replies), model="test", provider="fake", cost_usd=0.0)


def scripted_tune(scores):
    def tune(game, path, cfg):
        round_ = int(Path(path).stem.split("_")[-1])
        score = scores[round_]
        if score is None:
            return Tuned({}, math.inf, error="deliberate tuner failure")
        return Tuned({}, score, expl_init=score, runs=[{"seed": 0, "expl_tuned": score}])

    return tune


@pytest.mark.parametrize("tuned, leak, expected", [
    (False, None, "84cbe19adfd28606a6e1c098c08004f5793bc918810aa8db0d11001062e7fad5"),
    (False, "LEAKS-HERE", "b9c18e3d2915da06ad247b1102f5d959ef8955fa8400e3ddc212f1f2ee3a8279"),
    (True, None, "7a0e9a2a8e0282b74c065b4de05884f569bad257000c14338976bdefcdfd1363"),
    (True, "LEAKS-HERE", "7dd520e205b4a4f872298097b3b98897007b5092508e02dde03f244bc0214fed"),
])
def test_disabled_memory_preserves_prechange_prompt_hashes(tuned, leak, expected):
    # Captured before implementation, including the complete system prompt.
    candidate = load_program(ROOT / "programs/kuhn/soft_threshold.py", "kuhn")
    args = (get_adapter("kuhn"), candidate.source, candidate.params, candidate.init_theta(), 0.1234)
    legacy = build_revise_prompt(*args, tuned=tuned, leak_text=leak)
    assert hashlib.sha256("\0".join(legacy).encode()).hexdigest() == expected
    assert build_revise_prompt(*args, tuned=tuned, leak_text=leak, memory_text=None) == legacy
    assert build_revise_prompt(*args, tuned=tuned, leak_text=leak, memory_text="") == legacy
    assert REVISE_PROMPT_VERSION == "revise-v1"


def test_memory_retains_only_recent_valid_tuned_rejections(tmp_path):
    start = tmp_path / "start.py"
    start.write_text(source("START"))
    codes = [source(f"CANDIDATE_{i}") for i in range(1, 9)]
    codes[2] = "INVALID_STRATEGY_DETAILS\n"  # round 3 fails the contract
    scores = {0: 1.0, 1: 1.2, 2: 0.8, 4: 1.1, 5: None, 6: 0.9, 7: 0.7, 8: 0.9}
    hooks = Hooks(tune=scripted_tune(scores))
    enabled_client = ScriptedClient([fenced(code) for code in codes])
    enabled = run_outer(
        enabled_client, "kuhn", start, "tune_score", rounds=8, patience=20,
        hooks=hooks, out_dir=tmp_path / "enabled", max_attempts=1, revise_memory=2,
    )
    assert [r.memory_rounds for r in enabled.records[1:]] == [[], [1], [1], [1], [1, 4], [1, 4], [4, 6], [4, 6]]
    assert [r.accepted for r in enabled.records] == [True, False, True, False, False, False, False, True, False]
    assert enabled.records[6].incumbent_round == 2
    assert enabled.records[6].incumbent_exploitability == 0.8
    assert enabled.records[6].delta_exploitability == pytest.approx(0.1)
    assert enabled.records[7].delta_exploitability == pytest.approx(-0.1)
    assert enabled.records[8].incumbent_round == 7
    for rec, (_, messages, _, _) in zip(enabled.records[1:], enabled_client.calls):
        if rec.memory_text:
            assert rec.memory_text in messages[0].content
            assert "INVALID_STRATEGY_DETAILS" not in rec.memory_text
            assert "CANDIDATE_5" not in rec.memory_text  # tuning failed
            assert "## Rejected round 2 " not in rec.memory_text  # accepted
            assert "## Rejected round 3 " not in rec.memory_text  # invalid
    memory7 = enabled.records[7].memory_text
    assert memory7.index("Rejected round 4") < memory7.index("Rejected round 6")
    assert "Rejected round 1 " not in memory7
    assert "Tuned exploitability: 1.1" in memory7 and "incumbent round 2" in memory7
    saved = json.loads((tmp_path / "enabled/outer.json").read_text())
    assert saved["revise_memory"] == 2 and saved["records"][7]["memory_rounds"] == [4, 6]
    assert saved["elapsed_seconds"] == enabled.elapsed_seconds
    assert math.isfinite(enabled.elapsed_seconds) and enabled.elapsed_seconds > 0

    # With the same candidates/scores, memory must not change selection or
    # stopping. Its only intervention is the strategy feedback in the prompt.
    zero_client = ScriptedClient([fenced(code) for code in codes])
    zero = run_outer(
        zero_client, "kuhn", start, "tune_score", rounds=8, patience=20,
        hooks=hooks, out_dir=tmp_path / "zero", max_attempts=1, revise_memory=0,
    )
    implicit_client = ScriptedClient([fenced(code) for code in codes])
    implicit = run_outer(
        implicit_client, "kuhn", start, "tune_score", rounds=8, patience=20,
        hooks=hooks, out_dir=tmp_path / "implicit", max_attempts=1,
    )
    assert zero_client.calls == implicit_client.calls
    assert enabled_client.calls[0] == zero_client.calls[0]  # no history yet; cached first revision can be shared
    for result in (zero, implicit):
        assert result.best_round == enabled.best_round and result.stopped == enabled.stopped
        assert [(r.valid, r.accepted, r.exploitability) for r in result.records] == [
            (r.valid, r.accepted, r.exploitability) for r in enabled.records
        ]
        assert all(r.memory_text is None and r.memory_rounds == [] for r in result.records)


def test_memory_does_not_add_quality_feedback_to_contract_retries(tmp_path):
    start = tmp_path / "start.py"
    start.write_text(source("START"))
    client = ScriptedClient([
        fenced(source("REJECTED_VALID")),
        fenced("PARAMS = {}\ndef policy(obs, theta):\n    return 'not-an-action'\n"),
        fenced(source("SECOND_VALID")),
    ])
    result = run_outer(
        client, "kuhn", start, "tune_score", rounds=2, out_dir=tmp_path / "run",
        hooks=Hooks(tune=scripted_tune({0: 1.0, 1: 1.2, 2: 1.1})), revise_memory=2,
    )
    assert result.records[2].memory_rounds == [1]
    initial = client.calls[1][1][0].content
    retry_messages = client.calls[2][1]
    assert retry_messages[0].content == initial
    assert "Rejected round 1" in initial
    retry_feedback = retry_messages[-1].content.lower()
    assert "not-an-action" in retry_feedback
    assert "exploitability" not in retry_feedback and "rejected round" not in retry_feedback


def test_memory_excludes_nonfinite_tuning_results(tmp_path):
    start = tmp_path / "start.py"
    start.write_text(source("START"))
    client = ScriptedClient([fenced(source("NONFINITE")), fenced(source("NEXT"))])
    result = run_outer(
        client, "kuhn", start, "tune_score", rounds=2, out_dir=tmp_path / "run",
        hooks=Hooks(tune=scripted_tune({0: 1.0, 1: math.inf, 2: 1.1})), revise_memory=2,
    )
    assert not result.records[1].accepted
    assert result.records[2].memory_rounds == [] and result.records[2].memory_text is None


def test_diffs_ignore_init_guesses_but_preserve_structure_and_bounds():
    before = 'PARAMS = {"a": {"init": 0.2, "low": 0, "high": 1}}\ndef policy(obs, theta):\n    return obs.legal_actions[0]\n'
    after = before.replace('"init": 0.2', '"init": 0.8')
    summary = short_diff(before, after)
    assert "No changes in the compared source" in summary
    assert "0.2" not in summary and "0.8" not in summary
    changed = after.replace('"high": 1', '"high": 2').replace("legal_actions[0]", "legal_actions[-1]")
    diff = short_diff(before, changed)
    assert "'high': 2" in diff and "legal_actions[-1]" in diff


def test_source_and_total_memory_are_bounded_with_newest_entries_preserved():
    before = source("BEFORE") + "# huge " + "x" * 100_000
    after = source("AFTER") + "# huge " + "y" * 100_000
    diff = short_diff(before, after)
    assert len(diff) <= MAX_DIFF_CHARS
    assert "source characters were compared" in diff
    assert "truncated" in diff or "omitted" in diff
    history = [RejectedRevision(i, 0, 0.5, 0.6, 0.7, diff * 100) for i in range(1, 21)]
    text, shown = render_memory(history)
    assert len(text) <= MAX_MEMORY_CHARS
    assert shown[-1] == 20 and shown == sorted(shown) and 1 not in shown
    assert "Older rejected revisions were omitted" in text
    assert len(history) == 20
    assert render_memory([]) == (None, [])


@pytest.mark.parametrize("arm", ["leaks_notune", "score_notune", "best_of_n"])
def test_memory_rejects_unsupported_arms(arm, tmp_path):
    with pytest.raises(ValueError, match="only for tuned revision arms"):
        run_outer(ScriptedClient([]), "kuhn", tmp_path / "missing.py", arm, 1, out_dir=tmp_path, revise_memory=1)


@pytest.mark.parametrize("value", [-1, True, 1.5, "2", None])
def test_memory_requires_nonnegative_integer(value, tmp_path):
    with pytest.raises(ValueError, match="non-negative integer"):
        run_outer(ScriptedClient([]), "kuhn", tmp_path / "missing.py", "full", 1, out_dir=tmp_path, revise_memory=value)
