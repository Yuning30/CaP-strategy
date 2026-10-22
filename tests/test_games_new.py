"""Liar's Dice and Goofspiel adapters: the Kuhn/Leduc checks, plus rule semantics."""

from collections import defaultdict
from pathlib import Path

import pytest
from open_spiel.python import policy as policy_lib
from open_spiel.python.algorithms import exploitability as ex

from capstrat.eval import cfr_plus_policy, evaluate, freeze_obs, tabular_to_program, uniform_exploitability, uniform_program
from capstrat.games import GoofspielAdapter, LiarsDiceAdapter, get_adapter
from capstrat.program import load_program

PROGRAMS = Path(__file__).resolve().parent.parent / "programs"
GAMES = ["liars_dice", "goofspiel"]


def decision_states(game):
    stack = [game.new_initial_state()]
    while stack:
        state = stack.pop()
        if state.is_terminal():
            continue
        if not state.is_chance_node():
            yield state
        stack.extend(state.child(a) for a in state.legal_actions())


def play(game, actions):
    state = game.new_initial_state()
    for a in actions:
        state.apply_action(a)
    return state


def test_registry():
    assert isinstance(get_adapter("liars_dice"), LiarsDiceAdapter)
    assert isinstance(get_adapter("goofspiel"), GoofspielAdapter)


# Both adapters' obs identify the infostate exactly (no merging).
@pytest.mark.parametrize("name, n_infostates", [("liars_dice", 5120), ("goofspiel", 2124)])
def test_obs_depends_only_on_infostate(name, n_infostates):
    adapter = get_adapter(name)
    groups = defaultdict(list)
    for state in decision_states(adapter.load()):
        groups[state.information_state_string()].append(state)
    assert len(groups) == n_infostates

    distinct_obs = set()
    for states in groups.values():
        obs0, names0 = adapter.observe(states[0]), adapter.action_names(states[0])
        assert obs0.legal_actions == list(names0.values())
        for s in states[1:]:
            assert adapter.observe(s) == obs0
            assert adapter.action_names(s) == names0
        distinct_obs.add(freeze_obs(obs0))
    assert len(distinct_obs) == n_infostates


@pytest.mark.parametrize("name", GAMES)
def test_rules_text_mentions_every_obs_field(name):
    adapter = get_adapter(name)
    obs = adapter.observe(next(decision_states(adapter.load())))
    for field in vars(obs):
        assert f"obs.{field}" in adapter.rules_text
    assert "policy(obs, theta)" in adapter.rules_text


@pytest.mark.parametrize("name", GAMES)
def test_uniform_matches_openspiel(name):
    adapter = get_adapter(name)
    game = adapter.load()
    expected = ex.exploitability(game, policy_lib.UniformRandomPolicy(game))
    res = evaluate(adapter, uniform_program(adapter), {})
    assert res.valid and res.error is None and res.n_repaired == 0
    assert res.n_infostates == len(policy_lib.TabularPolicy(game).state_lookup)
    assert res.exploitability == pytest.approx(expected, abs=1e-12)
    assert uniform_exploitability(adapter) == pytest.approx(expected, abs=1e-12)


# Iterations keep the file fast; 100 CFR+ iterations already reach ~1-2% of
# the uniform exploitability in both games.
@pytest.mark.parametrize("name, iterations", [("liars_dice", 100), ("goofspiel", 100)])
def test_cfr_plus_roundtrip(name, iterations):
    adapter = get_adapter(name)
    game = adapter.load()
    cfr = cfr_plus_policy(adapter, iterations)
    expected = ex.exploitability(game, cfr)
    assert expected < 0.02 * uniform_exploitability(adapter)

    res = evaluate(adapter, tabular_to_program(adapter, cfr, "cfr+"), {})
    assert res.valid and res.n_repaired == 0
    assert res.exploitability == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize("name", GAMES)
@pytest.mark.parametrize("program", ["deterministic_threshold", "soft_threshold"])
def test_hand_written_programs_evaluate(name, program):
    adapter = get_adapter(name)
    prog = load_program(PROGRAMS / name / f"{program}.py", name)
    res = evaluate(adapter, prog, prog.init_theta())
    assert res.valid and res.error is None and res.n_repaired == 0
    assert 0.0 <= res.exploitability <= 2.0  # payoffs are +-1


def test_liars_dice_encoding_and_wild_face():
    adapter = get_adapter("liars_dice")
    game = adapter.load()
    # Rolls are faces minus one: player 0 rolls 3, player 1 rolls 5 (wild).
    s = play(game, [2, 4])
    names = adapter.action_names(s)
    assert names[0] == "bid 1x1" and names[4] == "bid 1x5" and names[5] == "bid 2x1" and names[9] == "bid 2x5"
    assert "liar" not in names.values()
    obs = adapter.observe(s)
    assert (obs.my_die, obs.position, obs.bids, obs.current_bid, obs.can_call_liar) == (3, 0, [], None, False)

    s = play(game, [2, 4, 7])  # player 0 bids 2x3
    assert adapter.action_names(s) == {8: "bid 2x4", 9: "bid 2x5", 10: "liar"}
    obs = adapter.observe(s)
    assert (obs.my_die, obs.position, obs.bids, obs.current_bid, obs.can_call_liar) == (5, 1, [(2, 3)], (2, 3), True)
    # A 3 plus a wild 5 make two 3s: the bidder (player 0) wins the call.
    assert play(game, [2, 4, 7, 10]).returns() == [1.0, -1.0]
    # Only one die can show a 4 (the wild one): the caller (player 0) wins.
    assert play(game, [2, 4, 7, 8, 10]).returns() == [1.0, -1.0]
    # The top bid leaves only "liar".
    assert adapter.action_names(play(game, [2, 4, 9])) == {10: "liar"}


def test_goofspiel_rounds_and_hidden_cards():
    adapter = get_adapter("goofspiel")
    game = adapter.load()
    s = play(game, [])
    assert adapter.action_names(s) == {a: f"play {a + 1}" for a in range(5)}
    obs = adapter.observe(s)
    assert (obs.hand, obs.prize, obs.round, obs.remaining_prizes, obs.position) == ([1, 2, 3, 4, 5], 5, 1, [4, 3, 2, 1], 0)

    # Player 1 moves without seeing player 0's pending card.
    assert adapter.observe(play(game, [4])).hand == [1, 2, 3, 4, 5]
    assert adapter.observe(play(game, [4])) == adapter.observe(play(game, [0]))

    # Round 1: P0 plays 5, P1 plays 1 (P0 wins 5). Round 2: P0 2, P1 2 (tie).
    s = play(game, [4, 0, 1, 1])
    obs = adapter.observe(s)
    assert (obs.hand, obs.my_plays, obs.results, obs.my_points, obs.opp_points) == ([1, 3, 4], [5, 2], ["win", "tie"], 5, 0)
    assert (obs.prize, obs.round, obs.prize_history, obs.remaining_prizes) == (3, 3, [5, 4], [2, 1])
    obs1 = adapter.observe(play(game, [4, 0, 1, 1, 2]))
    assert (obs1.hand, obs1.my_plays, obs1.results, obs1.my_points, obs1.opp_points) == ([3, 4, 5], [1, 2], ["loss", "tie"], 0, 5)

    # The last round plays itself; win/loss payoff by total points.
    # Round 3: P0 3, P1 5 (P1 wins 3). Round 4: 4 vs 4 (tie). Round 5 plays
    # itself: P0's 1 vs P1's 3 (P1 wins 1). Points 5 to 4: P0 wins.
    s = play(game, [4, 0, 1, 1, 2, 4, 3, 3])
    assert s.is_terminal() and s.returns() == [1.0, -1.0]
