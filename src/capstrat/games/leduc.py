"""Leduc poker adapter (OpenSpiel "leduc_poker")."""

from __future__ import annotations

from types import SimpleNamespace

import pyspiel

from capstrat.games.base import GameAdapter

RANK_NAMES = ("J", "Q", "K")
NUM_SUITS = 2
# Fixed raise size per round (OpenSpiel's Leduc defaults).
RAISE_SIZE = {1: 2, 2: 4}
MAX_RAISES = 2

FOLD, CALL, RAISE = 0, 1, 2

RULES_TEXT = """\
GAME: Leduc poker (2 players, zero-sum).

Deck: six cards, two each of J < Q < K (suits never matter). Each player antes
1 chip and is dealt one private card. There are two betting rounds; player 0
acts first in both. After round 1 a public card is revealed.

Betting (limit): the raise size is 2 chips in round 1 and 4 chips in round 2,
with at most 2 raises per round. On your turn:
- "check" (nothing to call) or "call" (match the outstanding raise),
- "raise" (match any outstanding raise, then add the raise size; not allowed
  once 2 raises have been made this round),
- "fold" (only when facing a raise; you lose everything you have put in).
A round ends when a player checks or calls after the opponent has acted
(check-check, or a call of a raise). If nobody folds, there is a showdown after
round 2: a player whose private card pairs the public card wins; otherwise
the higher private card wins; equal ranks split the pot.

Payoffs are in chips (net winnings): you win or lose the opponent's / your own
total contribution, between 1 (ante only) and 13 chips.

OBSERVATION (obs is a SimpleNamespace describing the player to move):
- obs.private_card: str, your card's rank, "J", "Q" or "K".
- obs.private_rank: int, 0 for J, 1 for Q, 2 for K.
- obs.public_card: str or None, the public card's rank; None in round 1.
- obs.public_rank: int or None, 0/1/2; None in round 1.
- obs.round: int, 1 (before the public card) or 2 (after).
- obs.paired: bool, True if your card has the same rank as the public card.
- obs.position: int, 0 if you act first in each round, 1 if second.
- obs.history: list of two lists of str, the actions of round 1 and round 2 in
  order, e.g. [["raise", "call"], ["check"]]; the round-2 list is empty in
  round 1.
- obs.raises_this_round: int, raises made so far this round (0, 1 or 2).
- obs.facing_bet: bool, True if there is a raise you must call or fold to.
- obs.pot: int, total chips in the pot, including both antes.
- obs.to_call: int, chips you need to put in to call (0 if not facing a bet).
- obs.legal_actions: list[str], the subset of ["fold", "call" or "check",
  "raise"] that is legal now.

ACTIONS and when each name is legal:
- Not facing a raise (obs.facing_bet is False): exactly "check" and
  "raise". "call" and "fold" are NOT legal here: with nothing to call, the
  passive action is named "check".
- Facing a raise (obs.facing_bet is True): "fold", "call" and "raise"; but
  once 2 raises have been made this round (obs.raises_this_round == 2),
  only "fold" and "call". "check" is NOT legal when facing a raise.
obs.legal_actions always lists exactly the legal names for the current
decision; any other name is illegal.

POLICY CONTRACT: policy(obs, theta) returns either a dict mapping legal action
names to probabilities, e.g. {"raise": 0.6, "call": 0.4}, or a single legal
action name to play deterministically. Probabilities should be non-negative
and sum to 1; the policy must not sample randomly itself.
"""


def _round_names(actions: list[int]) -> list[str]:
    """Readable names for one round's actions (no bet is outstanding at round start)."""
    names, facing = [], False
    for a in actions:
        if a == FOLD:
            names.append("fold")
        elif a == CALL:
            names.append("call" if facing else "check")
            facing = False
        else:
            names.append("raise")
            facing = True
    return names


class LeducAdapter(GameAdapter):
    name = "leduc"
    openspiel_name = "leduc_poker"
    rules_text = RULES_TEXT
    # `paired` is derived from the private card, so it counts as private:
    # otherwise a program that reads only `paired` would look card-blind.
    private_fields = ("private_card", "private_rank", "paired")
    feedback_fields = ("round", "private_card", "public_card", "facing_bet", "raises_this_round")

    def action_names(self, state: pyspiel.State) -> dict[int, str]:
        money = state.money()
        facing = money[0] != money[1]
        names = {FOLD: "fold", CALL: "call" if facing else "check", RAISE: "raise"}
        return {a: names[a] for a in state.legal_actions()}

    def observe(self, state: pyspiel.State) -> SimpleNamespace:
        player = state.current_player()
        rnd = state.round()
        private_rank = state.private_card(player) // NUM_SUITS
        public = state.public_card()
        public_rank = public // NUM_SUITS if public >= 0 else None
        current = state.round1() if rnd == 1 else state.round2()
        money = state.money()
        to_call = int(abs(money[0] - money[1]))
        return SimpleNamespace(
            private_card=RANK_NAMES[private_rank],
            private_rank=private_rank,
            public_card=None if public_rank is None else RANK_NAMES[public_rank],
            public_rank=public_rank,
            round=rnd,
            paired=public_rank == private_rank,
            position=player,
            history=[_round_names(state.round1()), _round_names(state.round2())],
            raises_this_round=sum(a == RAISE for a in current),
            facing_bet=to_call > 0,
            pot=int(state.pot()),
            to_call=to_call,
            legal_actions=list(self.action_names(state).values()),
        )
