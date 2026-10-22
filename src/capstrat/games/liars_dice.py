"""Liar's Dice adapter (OpenSpiel "liars_dice", two players, one die each)."""

from __future__ import annotations

from types import SimpleNamespace

import pyspiel

from capstrat.games.base import GameAdapter

# Five-sided dice instead of the standard six: with six sides the game has
# 24,576 infostates and one exact evaluation takes ~0.8 s, over the 0.6 s
# budget; five sides gives 5,120 infostates and ~0.15 s.
DICE_SIDES = 5
NUM_DICE = 2  # one per player
# OpenSpiel's default "reset-face" rule ranks bids by (quantity, face): bid id
# b means quantity b // DICE_SIDES + 1 of face b % DICE_SIDES + 1, and the id
# just past the last bid is "Liar".
LIAR = NUM_DICE * DICE_SIDES

RULES_TEXT = f"""\
GAME: Liar's Dice (2 players, zero-sum), one {DICE_SIDES}-sided die each.

Setup: each player secretly rolls one die showing a face from 1 to
{DICE_SIDES}. Face {DICE_SIDES} is WILD: it counts as every face. (The dice
have {DICE_SIDES} sides rather than 6 to keep exact evaluation fast.)

Bidding: player 0 moves first, then players alternate. A bid "QxF" claims
that, among BOTH dice together, at least Q dice show face F (wild dice count).
Q is 1 or 2 and F is 1..{DICE_SIDES}. Each bid must be strictly higher than
the previous one, where bids are ordered first by quantity, then by face:
1x1 < 1x2 < ... < 1x{DICE_SIDES} < 2x1 < ... < 2x{DICE_SIDES}. Instead of
bidding higher, a player may call "liar" on the previous bid (not allowed on
the very first move). After 2x{DICE_SIDES} the only legal move is "liar".

Resolution: when "liar" is called, both dice are revealed and the dice
showing the bid face or the wild face {DICE_SIDES} are counted. If the count
is at least the bid quantity, the bidder wins; otherwise the caller wins.
Payoffs: the winner gets +1 and the loser -1 (no other outcomes).

OBSERVATION (obs is a SimpleNamespace describing the player to move):
- obs.my_die: int, your die's face, 1..{DICE_SIDES} ({DICE_SIDES} is wild).
- obs.position: int, 0 if you made the first bid of the game, 1 otherwise.
  Bids alternate, so bids[0], bids[2], ... are player 0's.
- obs.bids: list of (quantity, face) tuples, every bid so far in order, e.g.
  [(1, 3), (1, 4)] for "bid 1x3" then "bid 1x4"; empty before the first bid.
- obs.current_bid: (quantity, face) tuple, the bid you now face (the last
  one, made by your opponent), or None before the first bid.
- obs.can_call_liar: bool, True if "liar" is legal (any bid has been made).
- obs.legal_actions: list[str], every legal action name, bids in increasing
  order followed by "liar" when legal.

ACTIONS and when each name is legal:
- "bid QxF" (e.g. "bid 1x3": at least one die shows 3 or {DICE_SIDES}) is
  legal only if it is strictly higher than obs.current_bid; before the first
  bid every bid from "bid 1x1" to "bid 2x{DICE_SIDES}" is legal. Bids that are
  not higher than the current bid are NOT legal.
- "liar" is legal only when obs.can_call_liar is True (some bid has been
  made); it is NOT legal on the very first move.
- After "bid 2x{DICE_SIDES}" the only legal action is "liar".
obs.legal_actions always lists exactly the legal names for the current
decision; any other name is illegal.

POLICY CONTRACT: policy(obs, theta) returns either a dict mapping legal action
names to probabilities, e.g. {{"bid 1x4": 0.3, "liar": 0.7}}, or a single
legal action name to play deterministically. Probabilities should be
non-negative and sum to 1; the policy must not sample randomly itself.
"""


def unrank_bid(action: int) -> tuple[int, int]:
    """(quantity, face) for a bid action id under the reset-face rule."""
    return action // DICE_SIDES + 1, action % DICE_SIDES + 1


def action_name(action: int) -> str:
    if action == LIAR:
        return "liar"
    q, f = unrank_bid(action)
    return f"bid {q}x{f}"


class LiarsDiceAdapter(GameAdapter):
    name = "liars_dice"
    openspiel_name = f"liars_dice(numdice=1,dice_sides={DICE_SIDES})"
    rules_text = RULES_TEXT
    private_fields = ("my_die",)
    feedback_fields = ("my_die", "bids", "current_bid")

    def action_names(self, state: pyspiel.State) -> dict[int, str]:
        return {a: action_name(a) for a in state.legal_actions()}

    def observe(self, state: pyspiel.State) -> SimpleNamespace:
        player = state.current_player()
        history = state.history()
        # The first NUM_DICE actions are the rolls (player 0's, then player
        # 1's); a roll action r means face r + 1. Liar ends the game, so every
        # later action at a decision node is a bid.
        bids = [unrank_bid(a) for a in history[NUM_DICE:]]
        return SimpleNamespace(
            my_die=history[player] + 1,
            position=player,
            bids=bids,
            current_bid=bids[-1] if bids else None,
            can_call_liar=bool(bids),
            legal_actions=list(self.action_names(state).values()),
        )
