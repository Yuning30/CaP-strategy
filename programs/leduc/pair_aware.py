"""Round 1 by card rank; in round 2 a pair gets its own raise rate and never folds, unpaired hands use rank thresholds and a bluff rate."""

import math

PARAMS = {
    # round 1: rank-based sigmoids plus a bluff-raise rate
    "raise_center_r1": {"init": 1.5, "low": -1.0, "high": 3.0},
    "call_center_r1": {"init": 0.5, "low": -1.0, "high": 3.0},
    "bluff_r1": {"init": 0.3, "low": 0.0, "high": 1.0},
    "temp_r1": {"init": 1.0, "low": 0.05, "high": 3.0},
    # round 2, paired: raise rate (the rest checks/calls, i.e. slow-plays)
    "pair_raise": {"init": 0.5, "low": 0.0, "high": 1.0},
    # round 2, unpaired
    "raise_center_r2": {"init": 1.5, "low": -1.0, "high": 3.0},
    "call_center_r2": {"init": 0.5, "low": -1.0, "high": 3.0},
    "bluff_r2": {"init": 0.3, "low": 0.0, "high": 1.0},
    "temp_r2": {"init": 1.0, "low": 0.05, "high": 3.0},
}


def sigmoid(z):
    z = max(-60.0, min(60.0, z))
    return 1.0 / (1.0 + math.exp(-z))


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
    if obs.round == 2 and obs.paired:
        # A pair is the best possible hand here, so folding is never right.
        return mixed_action(obs, theta["pair_raise"], 1.0)
    r = str(obs.round)
    t = theta["temp_r" + r]
    value = sigmoid((obs.private_rank - theta["raise_center_r" + r]) / t)
    p_raise = value + (1.0 - value) * theta["bluff_r" + r]
    p_call = sigmoid((obs.private_rank - theta["call_center_r" + r]) / t)
    return mixed_action(obs, p_raise, p_call)
