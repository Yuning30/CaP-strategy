"""Phase 2: leak reports, revision prompts, the outer loop and the experiment runner (no network)."""

import json
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

from capstrat.eval import evaluate, uniform_exploitability
from capstrat.eval.leaks import _tree, leak_report, leak_report_from_slots, policy_slots, slots_exploitability
from capstrat.games import get_adapter
from capstrat.gen.prompts import PROGRAMS_DIR
from capstrat.gen.revise import ARM_IDS, REVISE_PROMPT_VERSION, build_revise_prompt, revise_sample_index, with_theta
from capstrat.llm import CachedClient
from capstrat.llm.base import LLMClient, LLMResponse
from capstrat.loop import ARMS, TuneConfig, run_outer
from capstrat.program import load_program

ROOT = Path(__file__).resolve().parent.parent
KUHN = PROGRAMS_DIR / "kuhn"
KUHN_SOFT = (KUHN / "soft_threshold.py").read_text()
KUHN_DET = (KUHN / "deterministic_threshold.py").read_text()
KUHN_EQ = (KUHN / "equilibrium_family.py").read_text()
KUHN_FULL = (KUHN / "full_behavioral.py").read_text()


def wrap(code: str) -> str:
    return f"Revised.\n\n```python\n{code}```\n"


class Stub(LLMClient):
    """Scripted replies by call order or by a function of (system, messages, kwargs)."""

    name = "stub:phase2"

    def __init__(self, replies=None, reply_fn=None, cost=None, accepts_sample_index=True):
        self.replies, self.reply_fn, self.cost = list(replies or []), reply_fn, cost
        self.calls = []
        self._lock = threading.Lock()
        self.accepts_sample_index = accepts_sample_index

    def cache_key_fields(self):
        return {}

    def generate(self, system, messages, *, max_tokens=16000, **kwargs):
        with self._lock:
            self.calls.append({"system": system, "messages": list(messages), "kwargs": kwargs})
            i = len(self.calls) - 1
        text = self.reply_fn(system, messages, kwargs) if self.reply_fn else self.replies[i]
        return LLMResponse(text=text, model="stub", provider="stub", input_tokens=10, output_tokens=5, cost_usd=self.cost)


# ---------------------------------------------------------------- leak report


@pytest.mark.parametrize("name", ["deterministic_threshold", "soft_threshold", "equilibrium_family", "full_behavioral"])
def test_leak_report_matches_evaluate_on_kuhn(name):
    adapter = get_adapter("kuhn")
    prog = load_program(KUHN / f"{name}.py", "kuhn")
    theta = prog.init_theta()
    rep = leak_report(adapter, prog, theta)
    res = evaluate(adapter, prog, theta)
    assert rep.exploitability == pytest.approx(res.exploitability, abs=1e-12)
    assert rep.normalized == pytest.approx(res.normalized, abs=1e-12)
    assert sum(rep.br_values) / 2 == pytest.approx(res.exploitability, abs=1e-12)
    assert rep.check_error < 1e-9  # our own best-response pass agrees with OpenSpiel's per seat


def test_kuhn_deterministic_top_leak():
    # Init θ only bets/calls with a K. As player 0 the exploiter bets every J
    # after our check (we fold the Q to it), so calling with the Q is the
    # biggest leak; fixing it alone halves what that seat loses.
    adapter = get_adapter("kuhn")
    prog = load_program(KUHN / "deterministic_threshold.py", "kuhn")
    rep = leak_report(adapter, prog, prog.init_theta())
    top = rep.leaks[0]
    assert (top.seat, top.obs["card"], top.obs["facing_bet"]) == (0, "Q", True)
    assert top.policy == {"fold": 1.0, "call": 0.0} and top.best_action == "call"
    assert top.value_lost == pytest.approx(0.5)
    assert top.action_values == pytest.approx({"fold": -1.0, "call": 2.0})
    assert top.fix_gain == pytest.approx(1 / 6)
    assert rep.br_values == pytest.approx((1 / 3, 1 / 6))
    text = rep.to_text(3)
    assert "player 0, {card: 'Q', position: 0, facing_bet: True" in text and "best: 'call'" in text


def test_leak_values_on_leduc_are_consistent():
    adapter = get_adapter("leduc")
    prog = load_program(PROGRAMS_DIR / "leduc" / "soft_threshold.py", "leduc")
    rep = leak_report(adapter, prog, prog.init_theta(), k=None)
    assert rep.exploitability == pytest.approx(evaluate(adapter, prog, prog.init_theta()).exploitability, abs=1e-12)
    assert rep.check_error < 1e-9 and rep.n_situations == len(rep.leaks) == 288
    for lk in rep.leaks:
        assert lk.value_lost >= -1e-12 and 0 <= lk.reach <= 1 + 1e-12
        if lk.fix_gain is not None:  # convexity: re-adapting can only shrink the gain
            assert lk.fix_gain <= lk.value_lost + 1e-9
    ranked = [lk.fix_gain for lk in rep.leaks[:8]]
    assert ranked == sorted(ranked, reverse=True) and ranked[0] > 0
    # Applying the top fix really lowers exploitability by fix_gain / 2 (one seat of two).
    top = rep.leaks[0]
    sigma, _ = policy_slots(adapter, prog, prog.init_theta())
    tree = _tree(adapter)
    for key in top.infostates:
        i = tree.key_index[key]
        info = tree.table.infostates[i]
        names = {a: n for n, a in info.name_to_id.items()}
        sigma[tree.offset[i] : tree.offset[i] + len(info.legal_ids)] = [top.fix_policy[names[a]] for a in info.legal_ids]
    assert rep.exploitability - slots_exploitability(adapter, sigma) == pytest.approx(top.fix_gain / 2, abs=1e-9)


def test_leak_report_of_an_equilibrium_has_no_leaks():
    from capstrat.eval.reference import cfr_plus_slots

    adapter = get_adapter("kuhn")
    rep = leak_report_from_slots(adapter, cfr_plus_slots(adapter, 2000))
    assert rep.exploitability < 1e-3 and rep.leaks[0].value_lost < 1e-2


# ---------------------------------------------------------------- revise prompt


def _prompt(arm: str, leak_text: str | None = "LEAKS-HERE"):
    adapter = get_adapter("kuhn")
    prog = load_program(KUHN_SOFT, "kuhn")
    theta = {k: (p.low + p.high) / 2 for k, p in prog.params.items()}
    feedback = leak_text if ARMS[arm].feedback == "leaks" else None
    return build_revise_prompt(adapter, KUHN_SOFT, prog.params, theta, 0.1234, tuned=ARMS[arm].tune, leak_text=feedback)


@pytest.mark.parametrize("arm", ["full", "tune_score", "leaks_notune", "score_notune"])
def test_revise_prompt_is_deterministic_and_arm_specific(arm):
    system, user = _prompt(arm)
    assert (system, user) == _prompt(arm)
    assert get_adapter("kuhn").rules_text.strip() in user and "```python" in system
    assert "Exploitability: 0.1234 per hand" in user and f"normalized: {0.1234 / uniform_exploitability(get_adapter('kuhn')):.4f}" in user
    assert ("LEAKS-HERE" in user) == (ARMS[arm].feedback == "leaks")
    assert ("best-responding opponent exploits it" in user) == (ARMS[arm].feedback == "leaks")
    if ARMS[arm].tune:
        assert "an optimizer will retune all PARAMS" in user and "already tuned" in user
    else:
        assert "used exactly as written" in user and "optimizer will retune" not in user
    assert "STRUCTURE" in user and REVISE_PROMPT_VERSION


def test_score_arms_never_include_leak_text():
    for arm in ("tune_score", "score_notune"):
        _, user = _prompt(arm, leak_text="SECRET LEAK")
        assert "SECRET LEAK" not in user and "reached" not in user


def test_prompt_shows_the_evaluated_theta_as_init():
    prog = load_program(KUHN_SOFT, "kuhn")
    theta = {k: p.low + 0.25 * (p.high - p.low) for k, p in prog.params.items()}
    revised = load_program(with_theta(KUHN_SOFT, prog.params, theta), "kuhn")
    assert revised.init_theta() == pytest.approx(theta, rel=1e-5)
    assert {k: (p.low, p.high) for k, p in revised.params.items()} == {k: (p.low, p.high) for k, p in prog.params.items()}
    _, user = _prompt("full")
    mid = {k: (p.low + p.high) / 2 for k, p in prog.params.items()}
    assert with_theta(KUHN_SOFT, prog.params, mid).strip() in user


def test_sample_indices_are_distinct_and_disjoint_from_e1():
    seen = {revise_sample_index(s, arm, r) for s in range(20) for arm in ARM_IDS for r in range(1, 30)}
    assert len(seen) == 20 * len(ARM_IDS) * 29 and min(seen) >= 1_000_000


# ---------------------------------------------------------------- outer loop


def _expl(code: str) -> float:
    prog = load_program(code, "kuhn")
    return evaluate(get_adapter("kuhn"), prog, prog.init_theta()).exploitability


def test_outer_acceptance_and_patience(tmp_path):
    # score_notune evaluates revisions at their init θ, so the outcome is exact:
    # full_behavioral (0.458) -> det (0.25, accept) -> full (worse) -> garbage
    # (invalid, after 3 contract attempts) -> patience 2 reached, stop.
    assert _expl(KUHN_DET) < _expl(KUHN_FULL)
    client = Stub([wrap(KUHN_DET), wrap(KUHN_FULL), "no code", "still none", "nope", wrap(KUHN_EQ)])
    start = tmp_path / "start.py"
    start.write_text(KUHN_FULL)
    res = run_outer(client, "kuhn", start, "score_notune", rounds=5, patience=2, out_dir=tmp_path / "run")
    assert [r.accepted for r in res.records] == [True, True, False, False]
    assert [r.valid for r in res.records] == [True, True, True, False]
    assert res.stopped == "patience" and res.best_round == 1 and len(client.calls) == 5
    assert res.curve() == pytest.approx([res.records[0].normalized] + [res.records[1].normalized] * 5)
    assert [r.llm_calls for r in res.records[1:]] == [1, 1, 3] and res.n_valid_revisions == 2
    # Round 2 revises the accepted program (det), not the start, and shows no leaks.
    user2 = client.calls[1]["messages"][0].content
    assert "Pure threshold strategy" in user2 and "exploits it" not in user2
    assert client.calls[1]["kwargs"]["sample_index"] == revise_sample_index(0, "score_notune", 2)
    saved = json.loads((tmp_path / "run" / "outer.json").read_text())
    assert saved["stopped"] == "patience" and len(saved["records"]) == 4
    assert (tmp_path / "run" / "round_01.py").read_text() == KUHN_DET


def test_outer_leaks_arm_sends_leak_report(tmp_path):
    client = Stub([wrap(KUHN_SOFT)])
    start = tmp_path / "start.py"
    start.write_text(KUHN_DET)
    res = run_outer(client, "kuhn", start, "leaks_notune", rounds=1, out_dir=tmp_path / "run")
    user = client.calls[0]["messages"][0].content
    assert "exploits it" in user and res.records[1].leak_text in user
    assert "player 0, {card: 'Q', position: 0, facing_bet: True" in res.records[1].leak_text


def test_outer_tuning_arm_tunes_revisions(tmp_path):
    client = Stub([wrap(KUHN_SOFT)])
    start = tmp_path / "start.py"
    start.write_text(KUHN_DET)
    res = run_outer(client, "kuhn", start, "tune_score", rounds=1, tune_cfg=TuneConfig(budget=40), out_dir=tmp_path / "r")
    r0, r1 = res.records
    assert r0.tune_runs and r1.tune_runs and r1.theta != load_program(KUHN_SOFT, "kuhn").init_theta()
    assert r1.exploitability <= _expl(KUHN_SOFT) + 1e-12  # tuning starts from the LLM's init θ
    assert "already tuned" in client.calls[0]["messages"][0].content


def test_best_of_n_call_accounting(tmp_path):
    # Every sample is worse than the start, yet best_of_n never stops early;
    # contract retries count as calls. Samples use the E1 prompt.
    replies = [wrap(KUHN_FULL), "garbage", wrap(KUHN_FULL), wrap(KUHN_FULL), wrap(KUHN_FULL)]
    client = Stub(replies)
    start = tmp_path / "start.py"
    start.write_text(KUHN_EQ)
    res = run_outer(
        client, "kuhn", start, "best_of_n", rounds=4, patience=1, tune_cfg=TuneConfig(budget=5), out_dir=tmp_path / "r"
    )
    assert res.stopped == "rounds" and res.n_revisions == 4 and res.llm_calls == 5
    assert [r.llm_calls for r in res.records[1:]] == [1, 2, 1, 1]
    assert not any(r.accepted for r in res.records[1:])
    assert [c["kwargs"]["sample_index"] for c in client.calls] == [
        revise_sample_index(0, "best_of_n", 1),
        revise_sample_index(0, "best_of_n", 2),
        revise_sample_index(0, "best_of_n", 2),
        revise_sample_index(0, "best_of_n", 3),
        revise_sample_index(0, "best_of_n", 4),
    ]
    assert "Write the complete strategy program" in client.calls[0]["messages"][0].content


def test_outer_stops_cleanly_at_spend_cap(tmp_path):
    inner = Stub(reply_fn=lambda s, m, k: wrap(KUHN_FULL), cost=1.0, accepts_sample_index=False)
    client = CachedClient(inner, tmp_path / "cache", max_cost_usd=1.5)
    start = tmp_path / "start.py"
    start.write_text(KUHN_DET)
    res = run_outer(client, "kuhn", start, "score_notune", rounds=5, patience=5, out_dir=tmp_path / "r")
    # Call 1 spends $1 (< cap), call 2 overshoots to $2, call 3 is refused.
    assert res.stopped == "spend_cap" and res.n_revisions == 2 and len(inner.calls) == 2
    assert json.loads((tmp_path / "r" / "outer.json").read_text())["stopped"] == "spend_cap"


# ---------------------------------------------------------------- runner


@pytest.fixture
def scripts():
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import run_e1
        import run_experiment

        yield run_e1, run_experiment
    finally:
        sys.path.remove(str(ROOT / "scripts"))


def _by_index(progs):
    return lambda system, messages, kw: wrap(progs[kw["sample_index"] % len(progs)])


def test_rounds_zero_matches_e1(tmp_path, scripts):
    run_e1, run_experiment = scripts
    cfg = {"games": ["kuhn"], "tuner": "cma", "budget": 30, "seeds": 2, "workers": 1, "cfr_cache": str(tmp_path / "ref.json")}
    progs = [KUHN_SOFT, KUHN_DET]
    e1 = run_e1.run_e1({**cfg, "n_samples": 2, "gen_dir": str(tmp_path / "gen")}, Stub(reply_fn=_by_index(progs)), tmp_path / "e1")
    provenance = {"model_id": "test/model", "model_revision": "abc123", "quantization": "none", "server_version": "test"}
    exp = run_experiment.run_experiment(
        {**cfg, "n_starts": 2, "rounds": 0, "llm_workers": 2, "provenance": provenance},
        Stub(reply_fn=_by_index(progs)), tmp_path / "exp"
    )
    keys = ("sample_index", "valid", "expl_llm_norm", "expl_star_best_norm", "expl_star_median_norm", "param_gap_frac", "theta_star")
    a = [{k: r.get(k) for k in keys} for r in e1["games"]["kuhn"]["programs"]]
    b = [{k: r.get(k) for k in keys} for r in exp["e1"]["games"]["kuhn"]["programs"]]
    assert a == b and a[0]["expl_star_best_norm"] is not None
    assert exp["outer"] == {} and (tmp_path / "exp" / "report.md").exists()
    assert "Round 0 (E1 gap table)" in (tmp_path / "exp" / "report.md").read_text()
    saved = json.loads((tmp_path / "exp" / "report.json").read_text())
    assert saved["meta"]["config"]["provenance"] == provenance
    assert '"model_revision": "abc123"' in (tmp_path / "exp" / "report.md").read_text()


def test_runner_with_rounds_writes_report_and_plot(tmp_path, scripts):
    _, run_experiment = scripts
    cfg = {
        "games": ["kuhn"], "n_starts": 2, "rounds": 2, "arms": ["score_notune", "best_of_n"], "budget": 20,
        "seeds": 1, "workers": 1, "llm_workers": 2, "cfr_cache": str(tmp_path / "ref.json"),
    }  # fmt: skip
    rep = run_experiment.run_experiment(cfg, Stub(reply_fn=_by_index([KUHN_SOFT, KUHN_DET, KUHN_EQ])), tmp_path)
    for arm in ("score_notune", "best_of_n"):
        st = rep["outer"]["kuhn"][arm]
        assert st["n_starts"] == 2 and len(st["per_round"]) == 3 and st["valid_revision_rate"] == 1.0
    assert (tmp_path / "kuhn_outer.png").exists()
    md = (tmp_path / "report.md").read_text()
    assert "| score_notune | 2 |" in md and "| best_of_n | 2 |" in md
    assert (tmp_path / "kuhn" / "best_of_n" / "start_001" / "outer.json").exists()


def test_runner_refuses_paid_client_without_yes(tmp_path, scripts, monkeypatch):
    _, run_experiment = scripts
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-used")
    cfg = tmp_path / "paid.yaml"
    cfg.write_text(
        "client: {client: anthropic, model: claude-haiku-5-5, max_cost_usd: 0.5}\n"
        f"games: [kuhn]\nn_starts: 2\nrounds: 1\ncache_dir: {tmp_path / 'cache'}\nlog_path: {tmp_path / 'log.jsonl'}\n"
    )

    def boom(*a, **k):
        raise AssertionError("must not run without --yes")

    monkeypatch.setattr(run_experiment, "run_experiment", boom)
    assert run_experiment.main(["--config", str(cfg)]) == 2
    assert run_experiment.main(["--config", str(cfg), "--dry-run"]) == 0


def test_cost_preview_counts_cached_starts(tmp_path, scripts):
    _, run_experiment = scripts
    inner = Stub(reply_fn=lambda s, m, k: wrap(KUHN_SOFT), accepts_sample_index=False)
    client = CachedClient(inner, tmp_path / "cache")
    cfg = {**run_experiment.DEFAULTS, "games": ["kuhn"], "n_starts": 3, "rounds": 2, "arms": ["full", "best_of_n"]}
    p = run_experiment.preview(cfg, client)
    assert p["generation_calls_first"] == 3 + 3 * 2 and p["revision_calls_first"] == 3 * 2
    assert p["worst_case_calls"] == 3 * p["expected_calls"]
    from capstrat.gen import generate_program

    generate_program(client, get_adapter("kuhn"), 0, tmp_path / "gen")  # caches start 0
    assert run_experiment.preview(cfg, client)["generation_calls_first"] == 2 + 3 * 2


def test_runner_spend_cap_still_writes_report(tmp_path, scripts):
    _, run_experiment = scripts
    inner = Stub(reply_fn=lambda s, m, k: wrap(KUHN_SOFT), cost=1.0, accepts_sample_index=False)
    client = CachedClient(inner, tmp_path / "cache", max_cost_usd=1.5)
    cfg = {
        "games": ["kuhn"], "n_starts": 1, "rounds": 3, "arms": ["score_notune"], "patience": 5, "budget": 10,
        "seeds": 1, "workers": 1, "llm_workers": 1, "cfr_cache": str(tmp_path / "ref.json"),
    }  # fmt: skip
    rep = run_experiment.run_experiment(cfg, client, tmp_path / "out")
    assert len(inner.calls) == 2
    assert rep["outer"]["kuhn"]["score_notune"]["stopped"] == {"spend_cap": 1}
    assert "spend cap reached" in (tmp_path / "out" / "report.md").read_text()
    assert np.isfinite(rep["meta"]["llm_cost_usd"]) and rep["meta"]["llm_cost_usd"] == pytest.approx(2.0)


def test_billed_llm_failure_is_counted_in_generation_cost(tmp_path):
    from capstrat.gen.generate import generate_program
    from capstrat.games import get_adapter
    from capstrat.llm import LLMClient, LLMError, LLMResponse

    class Failing(LLMClient):
        name = "failing"

        def generate(self, system, messages, *, max_tokens=16000):
            billed = LLMResponse(text="", model="m", provider="p", output_tokens=max_tokens, cost_usd=0.008)
            raise LLMError("response had no text (stop_reason=max_tokens)", billed)

    res = generate_program(Failing(), get_adapter("kuhn"), 0, tmp_path)
    assert not res.valid and "no text" in res.error
    assert res.cost_usd == pytest.approx(0.008)  # paid for, though nothing came back
