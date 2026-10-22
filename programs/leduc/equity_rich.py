"""Showdown-equity sigmoids per round with position, re-raise and pot-odds adjustments, bluffing and pair slow-play (15 params)."""

import math

# Equity = chance of beating a uniformly random opponent card (ties count
# half), computed from the cards the opponent could hold given obs. It folds
# card rank, pairing and the public card's blocking effect into one number
# in [0, 1], so every center below lives on that scale.
PARAMS = {
    "value_center_r1": {"init": 0.6, "low": -0.5, "high": 1.5},
    "call_center_r1": {"init": 0.3, "low": -0.5, "high": 1.5},
    "temp_r1": {"init": 0.3, "low": 0.01, "high": 1.0},
    "bluff_r1": {"init": 0.3, "low": 0.0, "high": 1.0},
    "value_center_r2": {"init": 0.6, "low": -0.5, "high": 1.5},
    "call_center_r2": {"init": 0.3, "low": -0.5, "high": 1.5},
    "temp_r2": {"init": 0.3, "low": 0.01, "high": 1.0},
    "bluff_r2": {"init": 0.3, "low": 0.0, "high": 1.0},
    # Second to act sees more information; shift its centers (both rounds).
    "pos1_shift": {"init": 0.0, "low": -0.5, "high": 0.5},
    # Raising again after a raise this round should need a stronger hand.
    "reraise_shift_r1": {"init": 0.0, "low": -0.5, "high": 1.0},
    "reraise_shift_r2": {"init": 0.0, "low": -0.5, "high": 1.0},
    # Call center moves with the price: shift = odds_coef * to_call / (pot + to_call).
    "odds_coef_r1": {"init": 0.0, "low": -1.0, "high": 2.0},
    "odds_coef_r2": {"init": 0.0, "low": -1.0, "high": 2.0},
    # With a sure winner (round-2 pair), check first to induce a bluff this often.
    "slowplay": {"init": 0.5, "low": 0.0, "high": 1.0},
    # Bluffs are concentrated on the weakest hands: bluff weight = (1 - equity) ** sharpness.
    "bluff_sharpness": {"init": 1.0, "low": 0.0, "high": 6.0},
}

RANKS = (0, 1, 2)


def sigmoid(z):
    z = max(-60.0, min(60.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def equity(obs):
    # Two cards of each rank; remove ours and the public card from the deck.
    left = {r: 2 for r in RANKS}
    left[obs.private_rank] -= 1
    if obs.public_rank is not None:
        left[obs.public_rank] -= 1
    total, score = 0, 0.0
    for r in RANKS:
        n = left[r]
        if n == 0:
            continue
        total += n
        if obs.public_rank is not None and obs.paired:
            score += n  # nobody else can pair, so a pair always wins
        elif obs.public_rank is not None and r == obs.public_rank:
            score += 0.0  # the opponent pairs the board
        elif r < obs.private_rank:
            score += n
        elif r == obs.private_rank:
            score += 0.5 * n
    return score / total


def mixed_action(obs, p_raise, p_call):
    """Distribution over legal actions only, so the evaluator never has to repair it."""
    if "raise" not in obs.legal_actions:
        p_raise = 0.0
    out = {"raise": p_raise} if "raise" in obs.legal_actions else {}
    if obs.facing_bet:
        out["call"] = (1.0 - p_raise) * p_call
        out["fold"] = (1.0 - p_raise) * (1.0 - p_call)
    else:
        out["check"] = 1.0 - p_raise
    return out


def policy(obs, theta):
    e = equity(obs)
    r = str(obs.round)
    t = theta["temp_r" + r]
    shift = theta["pos1_shift"] if obs.position == 1 else 0.0

    if obs.round == 2 and obs.paired and not obs.facing_bet and obs.position == 0:
        return mixed_action(obs, 1.0 - theta["slowplay"], 1.0)

    value_center = theta["value_center_r" + r] + shift
    if obs.raises_this_round > 0:
        value_center += theta["reraise_shift_r" + r]
    value = sigmoid((e - value_center) / t)
    bluff = theta["bluff_r" + r] * (1.0 - e) ** theta["bluff_sharpness"]
    p_raise = value + (1.0 - value) * bluff

    pot_odds = obs.to_call / (obs.pot + obs.to_call)
    call_center = theta["call_center_r" + r] + shift + theta["odds_coef_r" + r] * pot_odds
    p_call = sigmoid((e - call_center) / t)
    return mixed_action(obs, p_raise, p_call)
