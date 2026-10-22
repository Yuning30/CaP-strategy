import math

import numpy as np
import pytest
from open_spiel.python import policy as policy_lib
from open_spiel.python.algorithms import exploitability as ex

from capstrat.eval import (
    PENALTY_NORMALIZED,
    cfr_plus_policy,
    evaluate,
    tabular_to_program,
    uniform_exploitability,
    uniform_program,
)
from capstrat.eval.exploitability import _table
from capstrat.games import get_adapter
from capstrat.program.contract import ParamSpec, Program


def make_program(game, fn, params=None):
    return Program(name="test", game=game, source="<generated>", params=params or {}, policy=fn)


@pytest.mark.parametrize("name", ["kuhn", "leduc"])
def test_uniform_matches_openspiel(name):
    adapter = get_adapter(name)
    game = adapter.load()
    uniform = policy_lib.UniformRandomPolicy(game)
    expected = ex.exploitability(game, uniform)
    assert expected == pytest.approx(ex.nash_conv(game, uniform) / 2, abs=1e-12)

    res = evaluate(adapter, uniform_program(adapter), {})
    assert res.valid and res.error is None and res.n_repaired == 0
    assert res.n_infostates == len(policy_lib.TabularPolicy(game).state_lookup)
    assert res.exploitability == pytest.approx(expected, abs=1e-12)
    assert res.normalized == pytest.approx(1.0, abs=1e-12)
    assert uniform_exploitability(adapter) == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("name, iterations", [("kuhn", 500), ("leduc", 200)])
def test_cfr_plus_roundtrip(name, iterations):
    adapter = get_adapter(name)
    game = adapter.load()
    cfr = cfr_plus_policy(adapter, iterations)
    expected = ex.exploitability(game, cfr)
    assert expected < 0.01 * uniform_exploitability(adapter)  # a meaningful policy

    res = evaluate(adapter, tabular_to_program(adapter, cfr, "cfr+"), {})
    assert res.valid and res.n_repaired == 0
    assert res.exploitability == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize("name", ["kuhn", "leduc"])
def test_reused_best_response_matches_openspiel(name):
    # The evaluator reuses OpenSpiel best-response objects across calls; check
    # each new policy gives the same number as a fresh exploitability() call.
    adapter = get_adapter(name)
    game = adapter.load()
    table = _table(adapter)
    rng = np.random.default_rng(0)
    for _ in range(3):
        tab = policy_lib.TabularPolicy(game)
        w = rng.random(tab.action_probability_array.shape) ** 3 * tab.legal_actions_mask
        tab.action_probability_array[:] = w / w.sum(axis=1, keepdims=True)
        probs = {
            key: [(int(a), float(tab.action_probability_array[row, a])) for a in np.flatnonzero(tab.legal_actions_mask[row])]
            for key, row in tab.state_lookup.items()
        }
        assert table.exploitability(probs) == pytest.approx(ex.exploitability(game, tab), abs=1e-12)


def kuhn_eval(fn):
    return evaluate(get_adapter("kuhn"), make_program("kuhn", fn), {})


def uniform_value():
    return uniform_exploitability(get_adapter("kuhn"))


def always(name_open, name_facing):
    return lambda obs, theta: name_facing if obs.facing_bet else name_open


def test_single_name_is_one_hot():
    deterministic = kuhn_eval(always("bet", "call"))
    as_dict = kuhn_eval(lambda obs, theta: {("call" if obs.facing_bet else "bet"): 1.0})
    assert deterministic.valid and deterministic.n_repaired == 0
    assert deterministic.exploitability == pytest.approx(as_dict.exploitability, abs=1e-12)


def test_illegal_name_dropped_and_counted():
    # Every infostate gets one illegal name with positive probability.
    def fn(obs, theta):
        return {"check": 0.5, "bet": 0.5, "fold": 0.3} if not obs.facing_bet else {"fold": 0.5, "call": 0.5, "xyz": 1}

    res = kuhn_eval(fn)
    assert res.valid and res.n_repaired == res.n_infostates
    assert res.exploitability == pytest.approx(uniform_value(), abs=1e-12)


def test_zero_probability_illegal_name_is_not_a_repair():
    res = kuhn_eval(lambda obs, theta: {"fold": 0.0, "check": 1.0} if not obs.facing_bet else "call")
    assert res.valid and res.n_repaired == 0


def test_negative_probability_clipped():
    clipped = kuhn_eval(lambda obs, theta: {obs.legal_actions[0]: -0.5, obs.legal_actions[1]: 1.0})
    reference = kuhn_eval(lambda obs, theta: obs.legal_actions[1])
    assert clipped.valid and clipped.n_repaired == clipped.n_infostates
    assert clipped.exploitability == pytest.approx(reference.exploitability, abs=1e-12)


def test_all_zero_is_uniform():
    res = kuhn_eval(lambda obs, theta: {a: 0.0 for a in obs.legal_actions})
    assert res.valid and res.n_repaired == res.n_infostates
    assert res.exploitability == pytest.approx(uniform_value(), abs=1e-12)


def test_unnormalized_is_renormalized_without_repair():
    res = kuhn_eval(lambda obs, theta: {a: 7.0 for a in obs.legal_actions})
    assert res.valid and res.n_repaired == 0
    assert res.exploitability == pytest.approx(uniform_value(), abs=1e-12)


@pytest.mark.parametrize("bad", [None, 3, ["bet"], {"bet": "lots"}, {"bet": math.nan}, "raise"])
def test_malformed_output_is_repaired(bad):
    res = kuhn_eval(lambda obs, theta: bad)
    assert res.valid and res.n_repaired > 0 and math.isfinite(res.exploitability)


@pytest.mark.parametrize("exc", [ValueError("boom"), TimeoutError("too slow"), ZeroDivisionError()])
def test_raising_policy_is_penalized(exc):
    def fn(obs, theta):
        if obs.facing_bet:
            raise exc
        return "check"

    res = kuhn_eval(fn)
    assert not res.valid
    assert res.normalized == PENALTY_NORMALIZED
    assert res.exploitability == pytest.approx(PENALTY_NORMALIZED * uniform_value())
    assert type(exc).__name__ in res.error


def test_mutating_obs_or_theta_has_no_effect():
    adapter = get_adapter("leduc")
    before = evaluate(adapter, uniform_program(adapter), {})

    def vandal(obs, theta):
        legal = list(obs.legal_actions)
        obs.legal_actions.clear()
        obs.history[0].append("raise")
        theta["x"] = -1.0
        return {a: 1.0 for a in legal}

    params = {"x": ParamSpec("x", 0.0, -1.0, 1.0)}
    res = evaluate(adapter, make_program("leduc", vandal, params), {"x": 0.0})
    assert res.valid and res.exploitability == pytest.approx(before.exploitability, abs=1e-12)
    assert evaluate(adapter, uniform_program(adapter), {}).exploitability == before.exploitability


def test_theta_reaches_policy():
    params = {"bluff": ParamSpec("bluff", 0.0, 0.0, 1.0)}

    def fn(obs, theta):
        if obs.facing_bet:
            return "call" if obs.card != "J" else "fold"
        if obs.card == "K":
            return "bet"
        if obs.card == "J":
            return {"bet": theta["bluff"], "check": 1 - theta["bluff"]}
        return "check"

    prog = make_program("kuhn", fn, params)
    adapter = get_adapter("kuhn")
    values = [evaluate(adapter, prog, {"bluff": b}).exploitability for b in (0.0, 1 / 3, 1.0)]
    assert len(set(values)) == 3
