"""Contract audit: evaluator diagnostics, the repair penalty, static checks,
strategy-quality metrics and the feedback text.

tests/fixtures/qwen25_7b_leduc/ holds four Leduc programs that qwen2.5-coder:7b
wrote under prompt e1-v1. The old check (load + evaluate) called all four
valid although the evaluator silently repaired most of their outputs.
"""

import math
import sys
from pathlib import Path

import pytest

from capstrat.eval import PENALTY_NORMALIZED, diagnose, evaluate, uniform_exploitability
from capstrat.games import get_adapter
from capstrat.gen.audit import (
    VALID_MAX_REPAIR_FRAC,
    audit_program,
    contract_feedback,
    find_hidden_constants,
    find_unused_params,
)
from capstrat.program import load_program
from capstrat.program.contract import Program

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = Path(__file__).resolve().parent / "fixtures" / "qwen25_7b_leduc"
PROGRAMS = ROOT / "programs"

# Words that would leak strategy-quality signals into the LLM feedback.
FORBIDDEN_IN_FEEDBACK = ("private info", "ignores_private", "exploitab", "no effect", "no_effect", "equilibrium", "nash", "card-blind", "quality")


def make_program(game, fn, params=None):
    return Program(name="test", game=game, source="<generated>", params=params or {}, policy=fn)


def kuhn():
    return get_adapter("kuhn")


# Bets with probability bluff, but names its passive action "call" instead of
# "check": illegal at the 6 of 12 Kuhn infostates without a bet to face.
KUHN_CALL_FOR_CHECK = '''"""Bets K, otherwise calls."""

PARAMS = {"bluff": {"init": 0.3, "low": 0.0, "high": 1.0}}


def policy(obs, theta):
    if obs.facing_bet:
        return "call" if obs.card == "K" else "fold"
    return {"bet": theta["bluff"], "call": 1.0 - theta["bluff"]}
'''


# ---------------------------------------------------------------- diagnose


@pytest.mark.parametrize(
    "fn, kind",
    [
        (lambda obs, theta: None, "none_or_bad_type"),
        (lambda obs, theta: ["bet"], "none_or_bad_type"),
        (lambda obs, theta: {obs.legal_actions[0]: "lots"}, "none_or_bad_type"),
        (lambda obs, theta: "raise", "unknown_action"),
        (lambda obs, theta: {"all-in": 1.0, obs.legal_actions[0]: 0.5}, "unknown_action"),
        (lambda obs, theta: "fold" if not obs.facing_bet else "check", "illegal_action"),
        (lambda obs, theta: {obs.legal_actions[0]: -0.5, obs.legal_actions[1]: 1.0}, "negative_or_nonfinite"),
        (lambda obs, theta: {obs.legal_actions[0]: math.nan}, "negative_or_nonfinite"),
        (lambda obs, theta: {a: 0.0 for a in obs.legal_actions}, "all_zero"),
    ],
)
def test_diagnose_classifies_every_infostate(fn, kind):
    prog = make_program("kuhn", fn)
    d = diagnose(kuhn(), prog, {})
    assert d.n_infostates == 12 and d.counts() == {kind: 12} and d.repair_frac == 1.0
    res = evaluate(kuhn(), prog, {})
    assert res.n_repaired == d.n_repaired and res.repair_frac == d.repair_frac


def test_diagnose_reports_obs_output_and_legal_actions():
    prog = load_program(KUHN_CALL_FOR_CHECK, "kuhn")
    d = diagnose(kuhn(), prog, prog.init_theta())
    assert d.counts() == {"illegal_action": 6} and d.repair_frac == 0.5 and d.n_exceptions == 0
    first = d.issues[0]
    assert first.obs["card"] == "J" and first.obs["facing_bet"] is False
    assert first.returned == "{'bet': 0.3, 'call': 0.7}"
    assert first.names == ("call",) and first.legal_actions == ("check", "bet")
    assert len(d.distributions) == 12 and all(len(p) == 2 for p in d.distributions)


def test_clean_program_has_no_issues():
    prog = load_program(PROGRAMS / "kuhn" / "soft_threshold.py", "kuhn")
    d = diagnose(kuhn(), prog, prog.init_theta())
    assert d.issues == [] and d.repair_frac == 0.0


def test_diagnose_continues_past_exceptions():
    def fn(obs, theta):
        if obs.facing_bet:
            raise KeyError("boom")
        return "check"

    d = diagnose(kuhn(), make_program("kuhn", fn), {})
    assert d.n_exceptions == 6 and d.n_repaired == 0 and not d.stopped_early
    assert all("KeyError" in i.returned for i in d.issues)
    assert sum(p is None for p in d.distributions) == 6


def test_diagnose_stops_after_max_exceptions():
    def fn(obs, theta):
        raise ValueError("always")

    d = diagnose(kuhn(), make_program("kuhn", fn), {}, max_exceptions=3)
    assert d.n_exceptions == 3 and d.stopped_early and len(d.distributions) == 12


# ---------------------------------------------------------------- the repair penalty


def test_max_repair_frac_penalizes_heavy_repair():
    prog = load_program(KUHN_CALL_FOR_CHECK, "kuhn")
    theta = prog.init_theta()
    plain = evaluate(kuhn(), prog, theta)
    assert plain.valid and plain.repair_frac == 0.5
    assert evaluate(kuhn(), prog, theta, max_repair_frac=None).exploitability == plain.exploitability
    assert evaluate(kuhn(), prog, theta, max_repair_frac=0.5).exploitability == plain.exploitability  # not above

    capped = evaluate(kuhn(), prog, theta, max_repair_frac=0.05)
    assert not capped.valid and capped.error.startswith("repair_frac=0.5000")
    assert capped.normalized == PENALTY_NORMALIZED
    assert capped.exploitability == pytest.approx(PENALTY_NORMALIZED * uniform_exploitability(kuhn()))
    assert capped.n_repaired == 6  # exact even when penalized


def test_max_repair_frac_leaves_clean_programs_alone():
    prog = load_program(PROGRAMS / "leduc" / "equity_rich.py", "leduc")
    a = evaluate(get_adapter("leduc"), prog, prog.init_theta())
    b = evaluate(get_adapter("leduc"), prog, prog.init_theta(), max_repair_frac=0.0)
    assert b.valid and a.exploitability == b.exploitability


# ---------------------------------------------------------------- static checks


STATIC_SRC = '''"""Doc 0.5 in a docstring is text, not a number."""

import math

SCALE = 0.25
BIG = 1e9
PARAMS = {
    "a": {"init": 0.3, "low": 0.1, "high": 0.9},
    "b": {"init": 2.5, "low": 0.0, "high": 5.0},
    "c": {"init": 0.0, "low": -1.0, "high": 1.0},
    "unused": {"init": 0.7, "low": 0.0, "high": 1.0},
}


def helper(x, k=0.125):
    return max(0.0, min(1.0, x * 3.0 + 2 - k))


def policy(obs, theta):
    key = "b"
    p = helper(theta["a"] + theta[key] * -0.5)
    q = theta["c" if obs.facing_bet else "a"]
    return {"bet": p, "check": 1.0 - p + q * 0}
'''


def test_hidden_constants_found_everywhere_but_params():
    found = find_hidden_constants(STATIC_SRC)
    assert [(h.line, h.value) for h in found] == [(5, 0.25), (15, 0.125), (21, 0.5)]
    assert found[0].source == "SCALE = 0.25"
    assert found[2].source == 'p = helper(theta["a"] + theta[key] * -0.5)'


def test_unused_params_static_and_runtime():
    names = ["a", "b", "c", "unused"]
    assert find_unused_params(STATIC_SRC, names) == ["unused"]
    dynamic = 'PARAMS = {"t_r1": {"init": 1, "low": 0, "high": 2}, "t_r2": {"init": 1, "low": 0, "high": 2}}\n'
    dynamic += 'def policy(obs, theta):\n    return theta["t_r" + str(obs.round)]\n'
    assert find_unused_params(dynamic, ["t_r1", "t_r2"]) == ["t_r1", "t_r2"]
    assert find_unused_params(dynamic, ["t_r1", "t_r2"], read_keys={"t_r1"}) == ["t_r2"]


def test_audit_resolves_dynamic_param_keys():
    # kuhn/soft_threshold reads theta[situation + "_center"]: no literal names the keys.
    r = audit_program(kuhn(), PROGRAMS / "kuhn" / "soft_threshold.py")
    assert r.unused_params == [] and r.compliant


# ---------------------------------------------------------------- the audit


def test_audit_checks_random_theta_inside_bounds():
    # Legal at the init θ, illegal ("call" with nothing to call) once p > 0.5.
    src = KUHN_CALL_FOR_CHECK.replace(
        'return {"bet": theta["bluff"], "call": 1.0 - theta["bluff"]}',
        'return "call" if theta["bluff"] > 0.5 else {"bet": theta["bluff"], "check": 1.0 - theta["bluff"]}',
    )
    r = audit_program(kuhn(), src, n_random_theta=5, seed=0)
    assert r.repair_frac_init == 0.0 and r.repair_frac_max_random == 0.5
    assert len(r.checks) == 6 and not r.valid and r.needs_retry
    assert any(0.5 < c.theta["bluff"] <= 1.0 for c in r.checks[1:])
    fb = contract_feedback(r, kuhn())
    assert "not with your init PARAMS values" in fb and "theta = {'bluff':" in fb


def test_audit_load_error_is_invalid():
    r = audit_program(kuhn(), "import os\nPARAMS = {}\ndef policy(obs, theta):\n    return 'bet'\n")
    assert not r.loaded and not r.valid and not r.compliant and "import os" in r.load_error
    assert "rejected by the loader" in contract_feedback(r, kuhn())


def test_audit_exception_is_invalid():
    src = 'PARAMS = {}\ndef policy(obs, theta):\n    return {"bet": 1.0} if obs.card != "Q" else theta["missing"]\n'
    r = audit_program(kuhn(), src)
    assert r.has_exception and not r.valid
    fb = contract_feedback(r, kuhn())
    assert "your policy raised KeyError: 'missing'" in fb


def test_small_repairs_are_valid_but_need_a_retry():
    src = '''PARAMS = {}

def policy(obs, theta):
    if obs.round == 2 and obs.paired and obs.raises_this_round == 2 and obs.private_card == "K":
        return "raise"
    return "call" if obs.facing_bet else "check"
'''
    r = audit_program(get_adapter("leduc"), src)
    assert 0 < r.repair_frac_init <= VALID_MAX_REPAIR_FRAC
    assert r.valid and r.compliant and r.has_repair_issues and r.needs_retry
    assert "'raise' is not a legal action here" in contract_feedback(r, get_adapter("leduc"))


def test_ignores_private_info_and_no_effect_params():
    blind = 'PARAMS = {"p": {"init": 0.5, "low": 0.0, "high": 1.0}, "q": {"init": 0.5, "low": 0.0, "high": 1.0}}\n'
    blind += 'def policy(obs, theta):\n    w = theta["q"] * 0\n'
    blind += '    return {"call": theta["p"] + w, "fold": 1.0 - theta["p"]} if obs.facing_bet else "check"\n'
    r = audit_program(kuhn(), blind)
    assert r.ignores_private_info is True and r.no_effect_params == ["q"] and r.unused_params == []
    sighted = audit_program(kuhn(), PROGRAMS / "kuhn" / "deterministic_threshold.py")
    assert sighted.ignores_private_info is False and sighted.no_effect_params == []
    goof = audit_program(get_adapter("goofspiel"), PROGRAMS / "goofspiel" / "soft_threshold.py")
    assert goof.ignores_private_info is None  # no private fields declared for goofspiel


def test_summary_is_plain_data():
    r = audit_program(get_adapter("leduc"), FIXTURES / "sample_000.py")
    s = r.summary()
    assert s["valid"] and not s["compliant"] and s["n_hidden_constants"] == 8
    assert [t["label"] for t in s["thetas"]] == ["init"] + [f"random {i}" for i in range(1, 6)]


# ---------------------------------------------------------------- regression fixtures


@pytest.fixture(scope="module")
def fixture_audits():
    leduc = get_adapter("leduc")
    return {i: audit_program(leduc, FIXTURES / f"sample_{i:03d}.py") for i in range(4)}


def test_fixture_000_hidden_constants_unused_params_card_blind(fixture_audits):
    r = fixture_audits[0]
    assert r.valid and not r.compliant and not r.has_repair_issues
    assert {h.value for h in r.hidden_constants} == {0.5} and len(r.hidden_constants) == 8
    assert r.unused_params == ["round1_raise_prob", "round2_raise_prob"]
    assert r.ignores_private_info is True  # metric only


def test_fixture_001_illegal_actions(fixture_audits):
    r = fixture_audits[1]
    assert not r.valid and r.repair_frac_init == pytest.approx(416 / 936)
    issues = r.checks[0].diagnosis.issues
    assert {i.kind for i in issues} == {"illegal_action"}
    call_for_check = [i for i in issues if i.names == ("call",) and i.legal_actions == ("check", "raise")]
    raise_after_cap = [i for i in issues if i.names == ("raise",) and i.legal_actions == ("fold", "call")]
    assert (len(call_for_check), len(raise_after_cap)) == (312, 104)


def test_fixture_002_none_returns_and_unknown_names(fixture_audits):
    r = fixture_audits[2]
    assert not r.valid and r.repair_frac_init == pytest.approx(924 / 936)
    counts = r.checks[0].diagnosis.counts()
    assert counts == {"unknown_action": 900, "illegal_action": 12, "none_or_bad_type": 12}
    nones = [i for i in r.checks[0].diagnosis.issues if i.kind == "none_or_bad_type"]
    assert all(i.returned == "None" and i.obs["raises_this_round"] == 2 for i in nones)
    assert r.hidden_constants  # 0.2, 0.4, ... hard-coded everywhere


def test_fixture_003_string_actions_with_wrong_names(fixture_audits):
    r = fixture_audits[3]
    assert not r.valid and r.repair_frac_init == pytest.approx(400 / 936)
    names = {(i.returned, i.legal_actions) for i in r.checks[0].diagnosis.issues}
    assert ("'call'", ("check", "raise")) in names and ("'check'", ("fold", "call")) in names
    assert not r.hidden_constants and not r.unused_params


def test_fixture_feedback_is_concrete_and_contract_only(fixture_audits):
    leduc = get_adapter("leduc")
    fb1 = contract_feedback(fixture_audits[1], leduc)
    assert (
        "When obs = {round: 1, private_card: 'J', public_card: None, facing_bet: False, raises_this_round: 0, "
        "legal_actions: ['check', 'raise']} your policy returned {'raise': 0.5, 'call': 0.5}; 'call' is not a legal "
        "action here. Legal action names here: ['check', 'raise']."
    ) in fb1
    assert "'raise' is not a legal action here. Legal action names here: ['fold', 'call']." in fb1
    assert fb1.count("\n- When obs") == 5  # at most 5 examples per kind

    fb0 = contract_feedback(fixture_audits[0], leduc)
    assert "Line 19: `return {\"check\": 0.5, \"raise\": 0.5}` contains the number 0.5 outside PARAMS." in fb0
    assert "['round1_raise_prob', 'round2_raise_prob']" in fb0

    fb2 = contract_feedback(fixture_audits[2], leduc)
    assert "your policy returned None" in fb2 and "'all-in' is not an action name in this game" in fb2
    for fb in (fb0, fb1, fb2, contract_feedback(fixture_audits[3], leduc)):
        assert not any(w in fb.lower() for w in FORBIDDEN_IN_FEEDBACK), fb


# ---------------------------------------------------------------- hand-written programs

# Hand-written programs whose structural constants sit outside PARAMS:
# equity_rich counts a tie as half a win (0.5); the Liar's Dice programs use
# the opponent die's match probabilities (0.2, 0.4).
NON_COMPLIANT_HAND_WRITTEN = {"leduc/equity_rich", "liars_dice/deterministic_threshold", "liars_dice/soft_threshold"}


@pytest.mark.parametrize("path", sorted(PROGRAMS.glob("*/*.py")), ids=lambda p: f"{p.parent.name}/{p.stem}")
def test_hand_written_programs_audit_valid(path):
    r = audit_program(get_adapter(path.parent.name), path)
    assert r.valid and not r.has_repair_issues and r.unused_params == []
    assert r.compliant == (f"{path.parent.name}/{path.stem}" not in NON_COMPLIANT_HAND_WRITTEN)


# ---------------------------------------------------------------- tuning penalty


@pytest.fixture
def run_tune_mod():
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import run_tune

        yield run_tune
    finally:
        sys.path.remove(str(ROOT / "scripts"))


def test_run_tune_penalizes_repairs_and_records_them(tmp_path, run_tune_mod):
    # Raising bluff above 0.5 switches to an illegal name; the penalty keeps θ* legal.
    src = KUHN_CALL_FOR_CHECK.replace(
        'return {"bet": theta["bluff"], "call": 1.0 - theta["bluff"]}',
        'return "call" if theta["bluff"] > 0.5 else {"bet": theta["bluff"], "check": 1.0 - theta["bluff"]}',
    )
    path = tmp_path / "switch.py"
    path.write_text(src)
    s = run_tune_mod.run_one("kuhn", str(path), "random", 40, 0)
    assert s["max_repair_frac"] == 0.05 and s["tuned_repair_frac"] == 0.0 and s["tuned_valid"]
    assert run_tune_mod.parse_args(["--game", "kuhn", "--program", "x"]).max_repair_frac == 0.05
    assert run_tune_mod.parse_args(["--game", "kuhn", "--program", "x", "--max-repair-frac", "none"]).max_repair_frac is None
    assert run_tune_mod.parse_args(["--game", "kuhn", "--program", "x", "--max-repair-frac", "0.2"]).max_repair_frac == 0.2
