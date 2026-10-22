import json
import sys
import threading
from pathlib import Path

import pytest

import capstrat.gen.generate as gen_mod
from capstrat.eval import evaluate
from capstrat.games import get_adapter
from capstrat.gen import PROMPT_VERSION, build_prompt, extract_code, generate_many, generate_program
from capstrat.gen.prompts import PROGRAMS_DIR, SYSTEM_PROMPT
from capstrat.llm.base import LLMClient, LLMError, LLMResponse
from capstrat.program import load_program

ROOT = Path(__file__).resolve().parent.parent
KUHN_SOFT = (PROGRAMS_DIR / "kuhn" / "soft_threshold.py").read_text()
KUHN_DET = (PROGRAMS_DIR / "kuhn" / "deterministic_threshold.py").read_text()


def wrap(code: str) -> str:
    return f"Some reasoning first.\n\n```python\n{code}```\n"


class StubClient(LLMClient):
    """Replies from a list (by call order) or a function of (messages, kwargs)."""

    name = "stub:test-model"

    def __init__(self, replies=None, reply_fn=None, accepts_sample_index=False):
        self.replies = list(replies or [])
        self.reply_fn = reply_fn
        self.calls = []
        self._lock = threading.Lock()
        if accepts_sample_index:
            self.accepts_sample_index = True

    def generate(self, system, messages, *, max_tokens=16000, **kwargs):
        with self._lock:
            self.calls.append({"system": system, "messages": list(messages), "kwargs": kwargs})
            i = len(self.calls) - 1
        text = self.reply_fn(messages, kwargs) if self.reply_fn else self.replies[i]
        if isinstance(text, Exception):
            raise text
        return LLMResponse(text=text, model="stub-model-1", provider="stub", input_tokens=100, output_tokens=50, cost_usd=0.01)


# ---------------------------------------------------------------- extract_code


def test_extract_code_last_block_wins():
    text = "draft:\n```python\nx = 1\n```\nfinal:\n```python\nPARAMS = {}\n```\n"
    assert extract_code(text) == "PARAMS = {}\n"


@pytest.mark.parametrize(
    "text, expected",
    [
        ("```py\na = 1\n```", "a = 1\n"),
        ("```Python  \na = 1\n\n```", "a = 1\n"),
        ("```python\r\na = 1\r\n```", "a = 1\r\n"),
        ("```python\n\n\na = 1\n```  trailing words", "a = 1\n"),
    ],
)
def test_extract_code_variants(text, expected):
    assert extract_code(text) == expected


@pytest.mark.parametrize("text", ["", "no code here", "```\na = 1\n```", "```js\nx\n```", "```python\n\n```", "```python\na = 1"])
def test_extract_code_rejects(text):
    with pytest.raises(ValueError):
        extract_code(text)


# ---------------------------------------------------------------- prompts


@pytest.mark.parametrize("game", ["kuhn", "leduc"])
def test_prompt_is_deterministic_and_complete(game):
    adapter = get_adapter(game)
    a, b = build_prompt(adapter), build_prompt(get_adapter(game))
    assert a == b
    system, user = a
    assert system == SYSTEM_PROMPT and "```python" in system and "math" in system
    assert adapter.rules_text.strip() in user
    assert "Put every number you might want to tune in PARAMS with sensible bounds" in user
    assert "set each `init` to the value you believe is best" in user
    assert "BOTH seats" in user
    assert PROMPT_VERSION


@pytest.mark.parametrize("game", ["kuhn", "leduc", "liars_dice", "goofspiel"])
def test_rules_say_which_names_are_legal_when(game):
    adapter = get_adapter(game)
    assert "ACTIONS and when each name is legal" in adapter.rules_text
    assert "obs.legal_actions always lists exactly the legal names" in adapter.rules_text
    system, user = build_prompt(adapter)
    assert build_prompt(get_adapter(game)) == (system, user)
    assert "never returns None" in system and "in obs.legal_actions" in system and "read from theta" in system
    assert PROMPT_VERSION == "e1-v2"


def test_kuhn_prompt_never_shows_kuhn_programs():
    _, user = build_prompt(get_adapter("kuhn"))
    assert (PROGRAMS_DIR / "leduc" / "soft_threshold.py").read_text().strip() in user
    for name in ("equilibrium_family", "full_behavioral", "soft_threshold", "deterministic_threshold"):
        src = (PROGRAMS_DIR / "kuhn" / f"{name}.py").read_text()
        assert src.strip() not in user
    _, leduc_user = build_prompt(get_adapter("leduc"))
    assert KUHN_SOFT.strip() in leduc_user


def test_prompt_refuses_leaky_or_same_game_examples():
    with pytest.raises(ValueError):
        build_prompt(get_adapter("leduc"), PROGRAMS_DIR / "kuhn" / "equilibrium_family.py")
    with pytest.raises(ValueError):
        build_prompt(get_adapter("kuhn"), PROGRAMS_DIR / "kuhn" / "soft_threshold.py")


# ---------------------------------------------------------------- generate_program


def test_valid_first_response(tmp_path):
    client = StubClient([wrap(KUHN_SOFT)])
    adapter = get_adapter("kuhn")
    r = generate_program(client, adapter, 3, tmp_path)
    assert r.valid and r.error is None and r.attempts == 1
    assert (tmp_path / "sample_003.py").read_text() == KUHN_SOFT
    meta = json.loads((tmp_path / "sample_003.json").read_text())
    expected = evaluate(adapter, load_program(KUHN_SOFT, "kuhn"), load_program(KUHN_SOFT, "kuhn").init_theta())
    assert meta["expl_init_normalized"] == pytest.approx(expected.normalized)
    assert meta["n_params"] == 6 and meta["valid"] and meta["prompt_version"] == PROMPT_VERSION
    assert meta["game"] == "kuhn" and meta["client"] == "stub:test-model"
    assert meta["model"] == "stub-model-1" and meta["provider"] == "stub"
    assert meta["calls"][0]["input_tokens"] == 100 and meta["cost_usd"] == pytest.approx(0.01)


BAD_LOAD = "import os\nPARAMS = {}\ndef policy(obs, theta):\n    return 'bet'\n"
BAD_RUN = "PARAMS = {}\ndef policy(obs, theta):\n    return theta['missing']\n"


@pytest.mark.parametrize("bad, needle", [(BAD_LOAD, "import os"), (BAD_RUN, "KeyError")])
def test_invalid_then_valid(tmp_path, bad, needle):
    client = StubClient([wrap(bad), wrap(KUHN_SOFT)])
    r = generate_program(client, get_adapter("kuhn"), 0, tmp_path)
    assert r.valid and r.attempts == 2 and r.error is None
    assert r.cost_usd == pytest.approx(0.02) and len(r.calls) == 2
    retry = client.calls[1]["messages"]
    assert [m.role for m in retry] == ["user", "assistant", "user"]
    assert retry[1].content == wrap(bad)
    assert needle in retry[2].content and "```python" in retry[2].content
    assert (tmp_path / "sample_000.py").read_text() == KUHN_SOFT


def test_garbage_every_time_is_recorded_not_raised(tmp_path):
    client = StubClient(["I refuse.", "No.", "Still no code."])
    r = generate_program(client, get_adapter("kuhn"), 1, tmp_path)
    assert not r.valid and r.attempts == 3 and "no ```python" in r.error
    assert not (tmp_path / "sample_001.py").exists()
    meta = json.loads((tmp_path / "sample_001.json").read_text())
    assert meta["valid"] is False and meta["final_response"] == "Still no code."
    assert [a["has_code"] for a in meta["attempt_audits"]] == [False, False, False]


def test_llm_error_is_recorded(tmp_path):
    client = StubClient([LLMError("rate limited")])
    r = generate_program(client, get_adapter("kuhn"), 0, tmp_path)
    assert not r.valid and r.attempts == 0 and "rate limited" in r.error
    assert (tmp_path / "sample_000.json").exists()


@pytest.mark.parametrize("accepts", [False, True])
def test_sample_index_passthrough_only_when_supported(tmp_path, accepts):
    client = StubClient([wrap(BAD_RUN), wrap(KUHN_SOFT)], accepts_sample_index=accepts)
    generate_program(client, get_adapter("kuhn"), 7, tmp_path)
    expected = {"sample_index": 7} if accepts else {}
    assert [c["kwargs"] for c in client.calls] == [expected, expected]


def test_generate_many_checks_on_main_thread(tmp_path, monkeypatch):
    threads = []
    real = gen_mod.check_program

    def spy(code, adapter, *a, **k):
        threads.append(threading.current_thread())
        return real(code, adapter, *a, **k)

    monkeypatch.setattr(gen_mod, "check_program", spy)
    progs = [KUHN_SOFT, KUHN_DET, KUHN_SOFT]
    client = StubClient(reply_fn=lambda msgs, kw: wrap(progs[kw["sample_index"]]), accepts_sample_index=True)
    results = generate_many(client, "kuhn", 3, tmp_path, workers=3)
    assert [r.sample_index for r in results] == [0, 1, 2] and all(r.valid for r in results)
    assert threads and all(t is threading.main_thread() for t in threads)


def test_infinite_loop_times_out_instead_of_hanging(tmp_path):
    loop = "PARAMS = {}\ndef policy(obs, theta):\n    while True:\n        pass\n"
    client = StubClient(reply_fn=lambda msgs, kw: wrap(loop))
    [r] = generate_many(client, "kuhn", 1, tmp_path, workers=2, max_attempts=1)
    assert not r.valid and "time limit" in r.error


# ---------------------------------------------------------------- audit-driven retries

# Kuhn programs for the retry flow. CALL_FOR_CHECK names its passive action
# "call" with nothing to call (illegal at half the infostates, so invalid);
# HIDDEN is valid but hard-codes a probability; FIXED is clean.
CALL_FOR_CHECK = '''"""Bets K, otherwise calls."""

PARAMS = {"bluff": {"init": 0.3, "low": 0.0, "high": 1.0}}


def policy(obs, theta):
    if obs.facing_bet:
        return "call" if obs.card == "K" else "fold"
    return {"bet": theta["bluff"], "call": 1.0 - theta["bluff"]}
'''
HIDDEN = CALL_FOR_CHECK.replace('"call": 1.0 - theta["bluff"]', '"check": 0.75 - theta["bluff"] * 0')
FIXED = CALL_FOR_CHECK.replace('"call": 1.0 - theta["bluff"]', '"check": 1.0 - theta["bluff"]')


def test_illegal_action_gets_concrete_feedback_then_fixed(tmp_path):
    client = StubClient([wrap(CALL_FOR_CHECK), wrap(FIXED)])
    r = generate_program(client, get_adapter("kuhn"), 0, tmp_path)
    assert r.valid and r.compliant and r.attempts == 2 and r.final_attempt == 2
    retry = client.calls[1]["messages"]
    assert [m.role for m in retry] == ["user", "assistant", "user"]
    fb = retry[2].content
    assert (
        "When obs = {card: 'J', position: 0, facing_bet: False, legal_actions: ['check', 'bet']} your policy returned "
        "{'bet': 0.3, 'call': 0.7}; 'call' is not a legal action here. Legal action names here: ['check', 'bet']."
    ) in fb
    assert "```python" in fb
    for word in ("exploitab", "private info", "equilibrium", "no effect"):
        assert word not in fb.lower()
    assert (tmp_path / "sample_000.py").read_text() == FIXED
    meta = json.loads((tmp_path / "sample_000.json").read_text())
    first, second = meta["attempt_audits"]
    assert first["valid"] is False and first["issue_counts"]["illegal_action"] > 0 and first["retry_requested"]
    assert second["valid"] and second["compliant"] and not second["retry_requested"]
    assert meta["repair_frac_init"] == 0.0 and meta["n_hidden_constants"] == 0 and meta["unused_params"] == []
    assert meta["compliant"] and meta["final_attempt"] == 2
    for key in ("ignores_private_info", "no_effect_params", "repair_frac_max_random"):
        assert key in meta


def test_hidden_constant_retries_and_is_fixed_on_attempt_3(tmp_path):
    client = StubClient([wrap(CALL_FOR_CHECK), wrap(HIDDEN), wrap(FIXED)])
    r = generate_program(client, get_adapter("kuhn"), 0, tmp_path)
    assert r.valid and r.compliant and r.attempts == 3 and r.final_attempt == 3
    fb = client.calls[2]["messages"][-1].content
    assert "contains the number 0.75 outside PARAMS" in fb and "declared in PARAMS (with init/low/high)" in fb
    assert len(client.calls[2]["messages"]) == 5  # the whole conversation is kept


def test_best_attempt_is_last_valid_one(tmp_path):
    # Valid but non-compliant, then two invalid replies: keep attempt 1.
    client = StubClient([wrap(HIDDEN), wrap(CALL_FOR_CHECK), "no code at all"])
    r = generate_program(client, get_adapter("kuhn"), 4, tmp_path)
    assert r.attempts == 3 and r.final_attempt == 1
    assert r.valid and not r.compliant and r.error is None and r.n_hidden_constants == 1
    assert (tmp_path / "sample_004.py").read_text() == HIDDEN
    meta = json.loads((tmp_path / "sample_004.json").read_text())
    assert [a["valid"] for a in meta["attempt_audits"]] == [True, False, False]
    assert [a["retry_requested"] for a in meta["attempt_audits"]] == [True, True, False]


def test_no_valid_attempt_keeps_the_last(tmp_path):
    client = StubClient([wrap(CALL_FOR_CHECK), wrap(BAD_RUN)])
    r = generate_program(client, get_adapter("kuhn"), 0, tmp_path, max_attempts=2)
    assert not r.valid and r.final_attempt == 2 and "KeyError" in r.error
    assert (tmp_path / "sample_000.py").read_text() == BAD_RUN


def test_compliant_first_reply_is_not_retried(tmp_path):
    client = StubClient([wrap(KUHN_DET)])
    r = generate_program(client, get_adapter("kuhn"), 0, tmp_path)
    assert r.valid and r.compliant and r.attempts == 1 and len(client.calls) == 1


# ---------------------------------------------------------------- E1 aggregation


@pytest.fixture
def run_e1_mod():
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import run_e1

        yield run_e1
    finally:
        sys.path.remove(str(ROOT / "scripts"))


def test_e1_end_to_end_with_stub(tmp_path, run_e1_mod):
    progs = [KUHN_SOFT, KUHN_DET, "nothing useful"]
    client = StubClient(reply_fn=lambda msgs, kw: wrap(progs[kw["sample_index"]]) if kw["sample_index"] < 2 else "no", accepts_sample_index=True)
    cfg = {"games": ["kuhn"], "n_samples": 3, "budget": 30, "seeds": 2, "workers": 1, "gen_dir": str(tmp_path / "gen")}
    report = run_e1_mod.run_e1(cfg, client, tmp_path / "e1")
    k = report["games"]["kuhn"]
    assert (k["n"], k["n_valid"], k["n_tuned"]) == (3, 2, 2)
    assert k["param_gap_frac"]["n"] == 2 and 0.0 <= k["param_gap_frac"]["median"] <= 1.0
    assert k["gaps_compliant"]["n"] == 2 and k["gaps_compliant"]["param_gap_frac"] == k["param_gap_frac"]
    c = k["contract"]
    assert (c["n_valid"], c["n_compliant"], c["attempts_dist"]) == (2, 2, {1: 2, 3: 1})
    assert c["median_repair_frac_init"] == 0.0 and c["share_hidden_constants"] == 0.0
    # The invalid sample is counted, with a row, but never tuned.
    assert [r["valid"] for r in k["programs"]] == [True, True, False]
    assert k["programs"][2]["n_runs"] == 0 and "param_gap_frac" not in k["programs"][2]
    for row in k["programs"][:2]:
        assert row["n_runs"] == 2 and row["expl_star_best_norm"] <= row["expl_star_median_norm"] <= row["expl_llm_norm"] + 1e-12
        assert row["compliant"] and row["repair_frac_init"] == 0.0 and row["tuned_repair_frac"] == 0.0
    assert k["llm_cost_usd"] == pytest.approx(0.01 * (2 + 3))  # two valid at once, one failing three times
    assert report["decision"]["verdict"] == "INSUFFICIENT GAMES"
    md = (tmp_path / "e1" / "report.md").read_text()
    assert "| kuhn | 2/3 | 2/3 | 1:2, 3:1 |" in md and "INSUFFICIENT GAMES" in md
    assert "| kuhn | valid | 2/3 |" in md and "| kuhn | compliant | 2/3 |" in md
    assert "| 002 | no | no | 3 | n/a |" in md
    assert json.loads((tmp_path / "e1" / "report.json").read_text())["meta"]["prompt_version"] == PROMPT_VERSION


def test_go_no_go_rule(run_e1_mod):
    def game(median):
        return {"param_gap_frac": {"median": median}}

    rule = run_e1_mod.go_no_go
    assert rule({"kuhn": game(0.9), "leduc": game(0.9)})["verdict"] == "INSUFFICIENT GAMES"
    assert rule({"leduc": game(0.5), "liars_dice": game(0.3), "kuhn": game(0.0)})["verdict"] == "GO"
    assert rule({"leduc": game(0.5), "liars_dice": game(0.1)})["verdict"] == "NO-GO"
    assert rule({"leduc": game(0.5), "goofspiel": game(None)})["verdict"] == "INSUFFICIENT GAMES"


def test_e1_fake_config_smoke(tmp_path, run_e1_mod):
    # The real config path: configs/e1_fake.yaml through make_client, shrunk to stay fast.
    llm = pytest.importorskip("capstrat.llm")
    if not hasattr(llm, "make_client"):
        pytest.skip("capstrat.llm.make_client not available")
    cfg = run_e1_mod.load_config(ROOT / "configs" / "e1_fake.yaml")
    client = llm.make_client(cfg["client"], cache_dir=tmp_path / "cache")
    cfg.update(budget=10, seeds=1, workers=1, gen_dir=str(tmp_path / "gen"))
    report = run_e1_mod.run_e1(cfg, client, tmp_path / "e1")
    leduc = report["games"]["leduc"]
    assert (leduc["n"], leduc["n_valid"], leduc["n_tuned"]) == (2, 2, 2)
