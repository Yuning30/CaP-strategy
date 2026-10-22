from collections import defaultdict

import pyspiel
import pytest

from capstrat.eval import freeze_obs
from capstrat.games import KuhnAdapter, LeducAdapter, get_adapter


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
    assert isinstance(get_adapter("kuhn"), KuhnAdapter)
    assert isinstance(get_adapter("leduc"), LeducAdapter)
    with pytest.raises(ValueError):
        get_adapter("chess")


@pytest.mark.parametrize("name, n_infostates, n_obs", [("kuhn", 12, 12), ("leduc", 936, 288)])
def test_obs_depends_only_on_infostate(name, n_infostates, n_obs):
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
    # Kuhn obs identify the infostate exactly; Leduc obs drop only the suits,
    # matching OpenSpiel's suit-isomorphic Leduc (288 infostates).
    assert len(distinct_obs) == n_obs


def test_leduc_suit_isomorphic_count():
    game = pyspiel.load_game("leduc_poker", {"suit_isomorphism": True})
    assert len({s.information_state_string() for s in decision_states(game)}) == 288


@pytest.mark.parametrize("name", ["kuhn", "leduc"])
def test_rules_text_mentions_every_obs_field(name):
    adapter = get_adapter(name)
    obs = adapter.observe(next(decision_states(adapter.load())))
    for field in vars(obs):
        assert f"obs.{field}" in adapter.rules_text
    assert "policy(obs, theta)" in adapter.rules_text


def test_kuhn_action_semantics():
    adapter = get_adapter("kuhn")
    game = adapter.load()
    # Deal J to player 0, K to player 1.
    s = play(game, [0, 2])
    assert adapter.action_names(s) == {0: "check", 1: "bet"}
    obs = adapter.observe(s)
    assert (obs.card, obs.card_rank, obs.position, obs.facing_bet) == ("J", 0, 0, False)

    s = play(game, [0, 2, 1])  # player 0 bets
    assert adapter.action_names(s) == {0: "fold", 1: "call"}
    obs = adapter.observe(s)
    assert (obs.card, obs.position, obs.history, obs.facing_bet) == ("K", 1, ["bet"], True)
    assert play(game, [0, 2, 1, 0]).returns() == [1.0, -1.0]  # "fold" gives up the pot
    assert play(game, [0, 2, 1, 1]).returns() == [-2.0, 2.0]  # "call" goes to showdown

    s = play(game, [0, 2, 0, 1])  # check, bet: player 0 faces a bet
    assert adapter.action_names(s) == {0: "fold", 1: "call"}
    assert adapter.observe(s).history == ["check", "bet"]
    assert play(game, [0, 2, 0, 0]).returns() == [-1.0, 1.0]  # check-check showdown


def test_leduc_card_encoding_and_betting():
    adapter = get_adapter("leduc")
    game = adapter.load()
    # Cards 0 and 1 are the two jacks: a showdown between them is a tie.
    assert play(game, [0, 1, 1, 1, 5, 1, 1]).returns() == [0.0, 0.0]
    # Pairing the public card beats a higher card.
    assert play(game, [0, 4, 1, 1, 1, 1, 1]).returns() == [1.0, -1.0]

    s = play(game, [4, 1])  # K vs J
    assert adapter.action_names(s) == {1: "check", 2: "raise"}
    obs = adapter.observe(s)
    assert (obs.private_card, obs.private_rank, obs.public_card, obs.public_rank) == ("K", 2, None, None)
    assert (obs.round, obs.paired, obs.position, obs.pot, obs.to_call) == (1, False, 0, 2, 0)

    s = play(game, [4, 1, 2])  # player 0 raises 2
    assert adapter.action_names(s) == {0: "fold", 1: "call", 2: "raise"}
    obs = adapter.observe(s)
    assert (obs.private_card, obs.position, obs.facing_bet, obs.pot, obs.to_call) == ("J", 1, True, 4, 2)

    s = play(game, [4, 1, 2, 2])  # re-raise: cap reached
    assert adapter.action_names(s) == {0: "fold", 1: "call"}
    assert (adapter.observe(s).raises_this_round, adapter.observe(s).to_call) == (2, 2)

    s = play(game, [4, 1, 2, 2, 1, 2])  # call, public Q; round 2 starts with player 0
    obs = adapter.observe(s)
    assert (obs.round, obs.position, obs.public_card, obs.public_rank, obs.paired) == (2, 0, "Q", 1, False)
    assert obs.history == [["raise", "raise", "call"], []]
    assert (obs.pot, obs.to_call, obs.raises_this_round) == (10, 0, 0)

    s = play(game, [4, 1, 2, 2, 1, 2, 1, 2])  # check, raise 4 in round 2
    obs = adapter.observe(s)
    assert obs.history == [["raise", "raise", "call"], ["check", "raise"]]
    assert (obs.position, obs.to_call, obs.pot, obs.facing_bet) == (0, 4, 14, True)
