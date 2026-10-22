"""Kuhn poker adapter (OpenSpiel "kuhn_poker")."""

from __future__ import annotations

from types import SimpleNamespace

import pyspiel

from capstrat.games.base import GameAdapter

CARD_NAMES = ("J", "Q", "K")

# OpenSpiel uses 0 = "Pass" and 1 = "Bet" everywhere; what they mean depends
# on whether there is an outstanding bet.
_OPEN_NAMES = {0: "check", 1: "bet"}
_FACING_NAMES = {0: "fold", 1: "call"}

RULES_TEXT = """\
GAME: Kuhn poker (2 players, zero-sum).

Deck: three cards, J < Q < K. Each player antes 1 chip and is dealt one private
card; the third card is unused. Player 0 acts first. There is one betting
round with a single bet size of 1 chip:
- The first player may "check" or "bet".
- After a check, the second player may "check" (showdown for the antes) or
  "bet".
- Facing a bet, a player may "fold" (losing what they have put in) or "call"
  (match the bet, then showdown).
At showdown the higher card wins the pot. Payoffs are in chips (net winnings):
+-1 after check-check or a fold, +-2 after a called bet.

OBSERVATION (obs is a SimpleNamespace describing the player to move):
- obs.card: str, your private card, one of "J", "Q", "K".
- obs.card_rank: int, 0 for J, 1 for Q, 2 for K.
- obs.position: int, 0 if you act first in the hand, 1 if you act second.
- obs.history: list[str], all actions so far in order, e.g. ["check", "bet"].
- obs.facing_bet: bool, True if there is a bet you must call or fold to.
- obs.legal_actions: list[str], ["check", "bet"] when not facing a bet,
  otherwise ["fold", "call"].

ACTIONS and when each name is legal:
- Not facing a bet (obs.facing_bet is False): exactly "check" and "bet".
  "fold" and "call" are NOT legal here.
- Facing a bet (obs.facing_bet is True): exactly "fold" and "call".
  "check" and "bet" are NOT legal here.
obs.legal_actions always lists exactly the legal names for the current
decision; any other name is illegal.

POLICY CONTRACT: policy(obs, theta) returns either a dict mapping legal action
names to probabilities, e.g. {"bet": 0.3, "check": 0.7}, or a single legal
action name to play deterministically. Probabilities should be non-negative
and sum to 1; the policy must not sample randomly itself.
"""


def _facing_bet(history: list[int]) -> bool:
    # Before the hand ends, a trailing action 1 is always a bet: a call would
    # have ended the hand.
    return bool(history) and history[-1] == 1


class KuhnAdapter(GameAdapter):
    name = "kuhn"
    openspiel_name = "kuhn_poker"
    rules_text = RULES_TEXT
    private_fields = ("card", "card_rank")
    feedback_fields = ("card", "position", "facing_bet")

    def _betting(self, state: pyspiel.State) -> list[int]:
        return state.history()[2:]  # skip the two private deals

    def action_names(self, state: pyspiel.State) -> dict[int, str]:
        names = _FACING_NAMES if _facing_bet(self._betting(state)) else _OPEN_NAMES
        return {a: names[a] for a in state.legal_actions()}

    def observe(self, state: pyspiel.State) -> SimpleNamespace:
        player = state.current_player()
        card = state.history()[player]
        betting = self._betting(state)
        history = [
            (_FACING_NAMES if _facing_bet(betting[:i]) else _OPEN_NAMES)[a]
            for i, a in enumerate(betting)
        ]
        return SimpleNamespace(
            card=CARD_NAMES[card],
            card_rank=card,
            position=player,
            history=history,
            facing_bet=_facing_bet(betting),
            legal_actions=list(self.action_names(state).values()),
        )
