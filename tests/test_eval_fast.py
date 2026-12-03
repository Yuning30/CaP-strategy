"""Independent OpenSpiel checks for the optimized evaluator and its slot layout."""

from collections import Counter
from types import SimpleNamespace

import numpy as np
import pyspiel
import pytest
from open_spiel.python import policy as policy_lib
from open_spiel.python.algorithms import exploitability as ex

from capstrat.eval import PENALTY_NORMALIZED, diagnose, evaluate, freeze_obs, uniform_program
from capstrat.eval.exploitability import _GameTable, _table
from capstrat.eval.leaks import UnsupportedTreeError, _tree, policy_slots, slots_exploitability
from capstrat.games import get_adapter
from capstrat.games.base import GameAdapter
from capstrat.program.contract import Program

GAMES = ["kuhn", "leduc", "liars_dice", "goofspiel"]


def program(adapter, fn):
    return Program(name="fast-test", game=adapter.name, source="<generated>", params={}, policy=fn)


@pytest.mark.parametrize("name", GAMES)
def test_slot_best_responses_match_independent_openspiel(name):
    adapter = get_adapter(name)
    game = adapter.load()
    tree = _tree(adapter)
    rng = np.random.default_rng(31)
    for mode in ("uniform", "random", "sparse", "almost_pure"):
        tab = policy_lib.TabularPolicy(game)
        probs = {}
        sigma = np.empty(tree.n_slots)
        for i, info in enumerate(tree.table.infostates):
            n = len(info.legal_ids)
            if mode == "uniform":
                weights = np.ones(n)
            elif mode == "random":
                weights = rng.random(n) ** 3
            else:
                weights = np.full(n, 0.0 if mode == "sparse" else 1e-12)
                weights[rng.integers(n)] = 1.0
            dist = weights / weights.sum()
            row = tab.state_lookup[info.key]
            tab.action_probability_array[row, info.legal_ids] = dist
            sigma[tree.offset[i] : tree.offset[i] + n] = dist
            probs[info.key] = list(zip(info.legal_ids, dist.tolist()))
        expected = ex.exploitability(game, tab)
        assert slots_exploitability(adapter, sigma) == pytest.approx(expected, abs=1e-9, rel=0)
        for p in (0, 1):
            oracle = pyspiel.TabularBestResponse(game, 1 - p, probs)
            expected_seat = oracle.value(game.new_initial_state().history_str())
            assert -tree.seat_pass(sigma, p)[0][0] == pytest.approx(expected_seat, abs=1e-9, rel=0)


@pytest.mark.parametrize("name", GAMES)
def test_evaluate_calls_each_observation_once_and_matches_oracle(name):
    adapter = get_adapter(name)
    table = _table(adapter)
    rng = np.random.default_rng(17)
    lookup = {}
    tab = policy_lib.TabularPolicy(adapter.load())
    for info in table.infostates:
        key = freeze_obs(info.obs)
        if key not in lookup:
            weights = rng.random(len(info.name_to_id))
            lookup[key] = dict(zip(info.name_to_id, weights / weights.sum()))
        row = tab.state_lookup[info.key]
        for action_name, action_id in info.name_to_id.items():
            tab.action_probability_array[row, action_id] = lookup[key][action_name]
    seen = Counter()

    def fn(obs, theta):
        key = freeze_obs(obs)
        seen[key] += 1
        return lookup[key]

    candidate = program(adapter, fn)
    result = evaluate(adapter, candidate, {})
    assert result.valid and result.n_repaired == 0
    assert result.exploitability == pytest.approx(ex.exploitability(adapter.load(), tab), abs=1e-9, rel=0)
    assert seen == Counter({key: 1 for key in lookup})
    if name == "leduc":
        assert result.n_infostates == 936 and len(seen) == 288
    seen.clear()
    sigma, repairs = policy_slots(adapter, candidate, {})
    assert seen == Counter({key: 1 for key in lookup})
    assert repairs == 0
    assert slots_exploitability(adapter, sigma) == pytest.approx(result.exploitability, abs=1e-12, rel=0)


def test_repair_multiplicity_threshold_and_diagnose_order():
    adapter = get_adapter("leduc")
    table = _table(adapter)
    bad_keys = {freeze_obs(group.info.obs) for group in table.observation_groups[:20]}
    expected_order = [freeze_obs(info.obs) for info in table.infostates]
    expected_bad = [key for key in expected_order if key in bad_keys]
    seen = []

    def fn(obs, theta):
        key = freeze_obs(obs)
        seen.append(key)
        return None if key in bad_keys else obs.legal_actions[0]

    candidate = program(adapter, fn)
    result = evaluate(adapter, candidate, {})
    assert result.valid and result.n_repaired == len(expected_bad)
    assert result.n_repaired > len(bad_keys)
    assert evaluate(adapter, candidate, {}, max_repair_frac=(len(expected_bad) + 0.5) / 936).valid
    rejected = evaluate(adapter, candidate, {}, max_repair_frac=(len(expected_bad) - 0.5) / 936)
    assert not rejected.valid and rejected.normalized == PENALTY_NORMALIZED
    assert rejected.n_repaired == len(expected_bad)
    seen.clear()
    diagnosis = diagnose(adapter, candidate, {})
    assert seen == expected_order
    assert [freeze_obs(issue.obs) for issue in diagnosis.issues] == expected_bad
    assert diagnosis.n_repaired == result.n_repaired


def test_exception_counts_only_repairs_before_failing_infostate():
    adapter = get_adapter("leduc")
    table = _table(adapter)
    repaired_key = freeze_obs(table.observation_groups[0].info.obs)
    repaired_rows = [i for i, info in enumerate(table.infostates) if freeze_obs(info.obs) == repaired_key]
    failed_group = next(group for group in table.observation_groups[1:] if group.first_row < repaired_rows[-1])
    failed_key = freeze_obs(failed_group.info.obs)

    def fn(obs, theta):
        key = freeze_obs(obs)
        if key == repaired_key:
            return None
        if key == failed_key:
            raise ValueError("deliberate failure")
        return obs.legal_actions[0]

    result = evaluate(adapter, program(adapter, fn), {})
    expected_prefix = sum(row < failed_group.first_row for row in repaired_rows)
    assert expected_prefix < len(repaired_rows)
    assert not result.valid and result.n_repaired == expected_prefix
    assert result.normalized == PENALTY_NORMALIZED and "deliberate failure" in result.error


class RemappedKuhn(GameAdapter):
    name = "remapped_kuhn"
    openspiel_name = "kuhn_poker"
    rules_text = "test action-name alignment"

    def action_names(self, state):
        names = ["first", "second"]
        if state.history()[state.current_player()] % 2:
            names.reverse()
        return dict(zip(state.legal_actions(), names))

    def observe(self, state):
        return SimpleNamespace(
            position=state.current_player(), history=state.history()[2:], legal_actions=["first", "second"]
        )


def test_duplicate_observations_scatter_by_action_name():
    adapter = RemappedKuhn()
    table = _table(adapter)
    assert len(table.observation_groups) < len(table.infostates)
    tab = policy_lib.TabularPolicy(adapter.load())
    probabilities = {"first": 0.8, "second": 0.2}
    for key, row in tab.state_lookup.items():
        for action_id, name in adapter.action_names(tab.states[row]).items():
            tab.action_probability_array[row, action_id] = probabilities[name]
    result = evaluate(adapter, program(adapter, lambda obs, theta: probabilities), {})
    assert result.valid
    assert result.exploitability == pytest.approx(ex.exploitability(adapter.load(), tab), abs=1e-12, rel=0)


def test_unsupported_tree_uses_cached_openspiel_fallback(monkeypatch):
    from capstrat.eval import leaks

    adapter = get_adapter("kuhn")
    table = _GameTable(adapter)
    calls = []

    def unsupported(adapter):
        calls.append(adapter)
        raise UnsupportedTreeError("different depths")

    monkeypatch.setattr(leaks, "_tree", unsupported)
    sigma = np.concatenate([np.full(len(info.legal_ids), 1 / len(info.legal_ids)) for info in table.infostates])
    for _ in range(2):
        assert table.slots_exploitability(sigma) == pytest.approx(table.uniform_exploitability, abs=1e-12, rel=0)
    assert len(calls) == 1


def test_warm_evaluate_does_not_call_openspiel_oracle(monkeypatch):
    adapter = get_adapter("kuhn")
    candidate = uniform_program(adapter)
    assert evaluate(adapter, candidate, {}).valid

    def unexpected(*args):
        pytest.fail("warm evaluation must use the vectorized kernel")

    monkeypatch.setattr(_table(adapter), "exploitability", unexpected)
    assert evaluate(adapter, candidate, {}).normalized == pytest.approx(1.0, abs=1e-12, rel=0)
