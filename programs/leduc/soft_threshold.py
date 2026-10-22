"""Mixed hand-strength thresholds: sigmoid raise/call probabilities per round plus a per-round bluff-raise frequency."""

import math

# Same strength as deterministic_threshold (rank, +3 for a round-2 pair). A
# hand raises for value with sigmoid((s - raise_center) / temp); otherwise it
# still raises as a bluff with probability bluff. Facing a raise, the
# non-raising mass is split into call/fold by a second sigmoid.
PARAMS = {
    "raise_center_r1": {"init": 1.5, "low": -1.0, "high": 4.0},
    "call_center_r1": {"init": 0.5, "low": -1.0, "high": 4.0},
    "bluff_r1": {"init": 0.3, "low": 0.0, "high": 1.0},
    "raise_center_r2": {"init": 2.5, "low": -1.0, "high": 7.0},
    "call_center_r2": {"init": 1.5, "low": -1.0, "high": 7.0},
    "bluff_r2": {"init": 0.3, "low": 0.0, "high": 1.0},
    "temp": {"init": 1.0, "low": 0.05, "high": 3.0},
}


def sigmoid(z):
    z = max(-60.0, min(60.0, z))  # keep math.exp in range at tiny temperatures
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
    s = obs.private_rank + (3 if obs.paired else 0)
    r = str(obs.round)
    t = theta["temp"]
    value = sigmoid((s - theta["raise_center_r" + r]) / t)
    p_raise = value + (1.0 - value) * theta["bluff_r" + r]
    p_call = sigmoid((s - theta["call_center_r" + r]) / t)
    return mixed_action(obs, p_raise, p_call)
