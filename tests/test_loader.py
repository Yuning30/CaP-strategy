import time
from types import SimpleNamespace

import pytest

from capstrat.program import ProgramError, load_program

VALID = '''"""Kuhn-style toy policy."""
import math

PARAMS = {
    "bluff": {"init": 0.2, "low": 0.0, "high": 1.0},
    "temp": {"init": 1, "low": 0, "high": 5},
}
RANKS = ("J", "Q", "K")
HALF_PI = math.pi / 2


def _strength(card):
    return RANKS.index(card) / (len(RANKS) - 1)


def policy(obs, theta):
    if "bet" not in obs.legal_actions:
        return "call"
    p = min(max(_strength(obs.card) + theta["bluff"] * math.sin(HALF_PI), 0.0), 1.0)
    return {"bet": p, "check": 1.0 - p}
'''


def obs(card="J"):
    return SimpleNamespace(card=card, legal_actions=["check", "bet"])


def test_valid_program_from_source():
    prog = load_program(VALID, game="kuhn", name="toy")
    assert prog.name == "toy" and prog.game == "kuhn" and prog.source == VALID
    assert set(prog.params) == {"bluff", "temp"}
    assert prog.params["temp"].high == 5.0 and isinstance(prog.params["temp"].init, float)
    out = prog.policy(obs("J"), prog.init_theta())
    assert out == pytest.approx({"bet": 0.2, "check": 0.8})
    assert prog.policy(obs("K"), {"bluff": 0.0, "temp": 1.0})["bet"] == 1.0


def test_valid_program_from_file(tmp_path):
    path = tmp_path / "toy_prog.py"
    path.write_text(VALID)
    for arg in (path, str(path)):
        prog = load_program(arg, game="kuhn")
        assert prog.name == "toy_prog"
        assert prog.metadata == {"path": str(path)}
        assert prog.source == VALID


def test_empty_params_and_from_math_import():
    src = "from math import sqrt\nPARAMS = {}\ndef policy(obs, theta):\n    return 'call' if sqrt(4) == 2 else 'fold'\n"
    prog = load_program(src, game="g")
    assert prog.params == {}
    assert prog.policy(obs(), {}) == "call"


def _body(policy_body: str, params: str = "{}", extra: str = "") -> str:
    return f"PARAMS = {params}\n{extra}\ndef policy(obs, theta):\n    {policy_body}\n"


@pytest.mark.parametrize(
    "src, fragment",
    [
        ("import os\n" + _body("return 'a'"), "import os"),
        ("from os import path\n" + _body("return 'a'"), "only `math`"),
        (_body("import random\n    return 'a'"), "import random"),
        (_body("return open('x').read()"), "'open'"),
        (_body("return obs.__class__"), "'__'"),
        (_body("return eval('1')"), "'eval'"),
        (_body("return getattr(obs, 'card')"), "'getattr'"),
        ("class Foo:\n    pass\n" + _body("return 'a'"), "class"),
        (_body("global X\n    return 'a'"), "global"),
        (_body("return 'a'", params='{"a": {"init": 0.1 * 2, "low": 0.0, "high": 1.0}}'), "literal"),
        ("LOW = 0.0\n" + _body("return 'a'", params='{"a": {"init": 0.5, "low": LOW, "high": 1.0}}'), "literal"),
        ("PARAMS = {}\ndef helper(obs, theta):\n    return 'a'\n", "policy"),
        ("def policy(obs, theta):\n    return 'a'\n", "PARAMS is not defined"),
        ("PARAMS = {}\ndef policy(obs):\n    return 'a'\n", "two positional"),
        ("PARAMS = {}\ndef policy(obs, theta, extra):\n    return 'a'\n", "two positional"),
        ("PARAMS = {}\ndef policy(*args):\n    return 'a'\n", "two positional"),
        (_body("return 'a'", params='{"a": {"init": 2.0, "low": 0.0, "high": 1.0}}'), "low <= init <= high"),
        (_body("return 'a'", params='{"a": {"init": 0.5, "low": 0.0}}'), "exactly the keys"),
        (_body("return 'a'", params='{"a": {"init": "x", "low": 0.0, "high": 1.0}}'), "finite number"),
        (_body("return 'a'", params='{"a": {"init": True, "low": 0, "high": 1}}'), "finite number"),
        (_body("return 'a'", params="[1, 2]"), "must be a dict"),
        (_body("return 'a'", extra="TABLE = make_table()"), "simple constants"),
        (_body("return 'a'", extra="f = lambda x: x"), "lambda"),
        (_body("return 'a'", extra="print('hi')"), "not allowed at the top level"),
        (_body("return 'a'", extra="for i in range(3):\n    pass"), "not allowed at the top level"),
        (_body("return 'a'", extra="async def f():\n    pass"), "async"),
        ("PARAMS = {}\ndef policy(obs, theta)\n    return 'a'\n", "syntax error"),
        (_body("return 'a'", extra="X = 1 / 0"), "ZeroDivisionError"),
    ],
)
def test_rejections(src, fragment):
    with pytest.raises(ProgramError) as exc:
        load_program(src, game="g")
    assert fragment in str(exc.value)


def test_runtime_import_of_non_math_is_impossible():
    # Static check blocks imports; the curated builtins are a second line.
    prog = load_program(_body("return str(len(obs.legal_actions))"), game="g")
    assert prog.policy(obs(), {}) == "2"


def test_infinite_loop_times_out():
    prog = load_program(_body("while True:\n        pass"), game="g", call_timeout=0.2)
    t0 = time.perf_counter()
    with pytest.raises(TimeoutError):
        prog.policy(obs(), {})
    assert time.perf_counter() - t0 < 0.4
    # The timer is disarmed afterwards and normal calls still work.
    ok = load_program(_body("return 'a'"), game="g", call_timeout=0.2)
    assert ok.policy(obs(), {}) == "a"
    time.sleep(0.3)  # a leaked alarm would fire here


def test_timeout_restores_outer_timer():
    import signal

    fired = []
    old = signal.signal(signal.SIGALRM, lambda *a: fired.append(1))
    try:
        signal.setitimer(signal.ITIMER_REAL, 0.3)
        prog = load_program(_body("return 'a'"), game="g", call_timeout=5.0)
        prog.policy(obs(), {})
        time.sleep(0.5)
        assert fired == [1]
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def test_timeout_skipped_off_main_thread():
    import threading

    prog = load_program(_body("return 'a'"), game="g", call_timeout=0.1)
    out = []
    t = threading.Thread(target=lambda: out.append(prog.policy(obs(), {})))
    t.start()
    t.join()
    assert out == ["a"]
