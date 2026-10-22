"""Goofspiel adapter (OpenSpiel "goofspiel", imperfect information, turn-based)."""

from __future__ import annotations

from types import SimpleNamespace

import pyspiel

from capstrat.games.base import GameAdapter

# Five cards with a fixed descending prize order: 2,124 infostates and
# ~0.1 s per exact evaluation. A random prize order with five cards has
# 236k infostates (~20 s per evaluation), far over budget.
NUM_CARDS = 5
PRIZES = list(range(NUM_CARDS, 0, -1))  # prize of round 1, 2, ...

RULES_TEXT = f"""\
GAME: Goofspiel (2 players, zero-sum), {NUM_CARDS} cards, imperfect information.

Each player holds the cards 1..{NUM_CARDS}. There are {NUM_CARDS} rounds and
one prize card per round; the prizes come in the fixed order
{", ".join(map(str, PRIZES))} (so the prize of every round is known in
advance). In each round both players choose one card from their hand at the
same time; the higher card wins the prize, worth its face value in points.
If both cards are equal, nobody gets the prize. Played cards are discarded.

Imperfect information: after each round you learn only who won it (or that
it tied) and the updated points, NOT which card your opponent played.
The last round has no choice (one card left each), so it is played
automatically; you decide in rounds 1..{NUM_CARDS - 1}.

Payoffs (win/loss): after the last round, the player with more points gets
+1 and the other -1; equal points is a draw (0 each).

Turn order: the game is simultaneous, but it is evaluated in an equivalent
turn-based form where player 0 chooses first and player 1 chooses without
seeing player 0's choice. Position therefore gives no information advantage.

OBSERVATION (obs is a SimpleNamespace describing the player to move):
- obs.hand: list[int], the cards still in your hand, ascending.
- obs.prize: int, the prize card being played for this round.
- obs.round: int, the current round, 1..{NUM_CARDS - 1}.
- obs.prize_history: list[int], prizes of the completed rounds, in order.
- obs.remaining_prizes: list[int], prizes of the rounds after this one, in
  order (empty in the last decision round).
- obs.my_plays: list[int], the cards you played in completed rounds, in order.
- obs.results: list[str], the outcome of each completed round for you:
  "win", "loss" or "tie".
- obs.my_points: int, points you have won so far.
- obs.opp_points: int, points your opponent has won so far.
- obs.position: int, 0 or 1, which player you are (see Turn order).
- obs.legal_actions: list[str], e.g. ["play 1", "play 3", "play 4"], one
  per card in your hand, ascending.

ACTIONS and when each name is legal:
- "play C" plays card C, e.g. "play 3". It is legal only if C is still in
  your hand (C in obs.hand). Cards you have already played are NOT legal.
obs.legal_actions always lists exactly the legal names for the current
decision; any other name is illegal.

POLICY CONTRACT: policy(obs, theta) returns either a dict mapping legal action
names to probabilities, e.g. {{"play 5": 0.6, "play 1": 0.4}}, or a single
legal action name to play deterministically. Probabilities should be
non-negative and sum to 1; the policy must not sample randomly itself.
"""


class GoofspielAdapter(GameAdapter):
    name = "goofspiel"
    openspiel_name = f"goofspiel(imp_info=True,num_cards={NUM_CARDS},points_order=descending)"
    rules_text = RULES_TEXT
    # No private-information check: the only private information is my own
    # hand (equivalently my past plays), and it also fixes the legal actions,
    # so infostates that differ in it cannot be compared action by action.
    private_fields = ()
    feedback_fields = ("round", "prize", "hand", "my_points", "opp_points")

    def load(self) -> pyspiel.Game:
        # OpenSpiel's TabularPolicy and TabularBestResponse need a sequential
        # game; this wrapper keeps player 1 blind to player 0's pending card.
        return pyspiel.convert_to_turn_based(pyspiel.load_game(self.openspiel_name))

    def action_names(self, state: pyspiel.State) -> dict[int, str]:
        # Action id c plays card c + 1.
        return {a: f"play {a + 1}" for a in state.legal_actions()}

    def observe(self, state: pyspiel.State) -> SimpleNamespace:
        player = state.current_player()
        # With a fixed prize order there are no chance nodes, so the
        # turn-based history alternates player 0's and player 1's cards. Only
        # my own cards and each round's winner are exposed, both part of the
        # imp_info information state.
        history = [a + 1 for a in state.history()]
        rounds = list(zip(history[0::2], history[1::2]))
        done = len(rounds)
        mine = [r[player] for r in rounds]
        results, points = [], [0, 0]
        for (c0, c1), prize in zip(rounds, PRIZES):
            if c0 == c1:
                results.append("tie")
                continue
            winner = 0 if c0 > c1 else 1
            points[winner] += prize
            results.append("win" if winner == player else "loss")
        return SimpleNamespace(
            hand=[c for c in range(1, NUM_CARDS + 1) if c not in mine],
            prize=PRIZES[done],
            round=done + 1,
            prize_history=PRIZES[:done],
            remaining_prizes=PRIZES[done + 1 :],
            my_plays=mine,
            results=results,
            my_points=points[player],
            opp_points=points[1 - player],
            position=player,
            legal_actions=list(self.action_names(state).values()),
        )
