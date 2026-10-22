"""Smooth thresholds: P(bet or call) = sigmoid((card_rank - center) / temperature) per situation, so it can mix."""

import math

# Centers are on the card_rank scale; small temperatures approach a pure
# threshold, large ones approach a coin flip. Monotone in rank, so it cannot
# bluff with J while checking Q.
PARAMS = {
    "open_center": {"init": 1.0, "low": -1.0, "high": 3.0},
    "open_temp": {"init": 1.0, "low": 0.05, "high": 3.0},
    "call_center": {"init": 1.0, "low": -1.0, "high": 3.0},
    "call_temp": {"init": 1.0, "low": 0.05, "high": 3.0},
    "bet2_center": {"init": 1.0, "low": -1.0, "high": 3.0},
    "bet2_temp": {"init": 1.0, "low": 0.05, "high": 3.0},
}


def sigmoid(z):
    # Clamp so math.exp cannot overflow at tiny temperatures.
    z = max(-60.0, min(60.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def policy(obs, theta):
    if obs.facing_bet:
        situation, aggressive, passive = "call", "call", "fold"
    elif obs.position == 0:
        situation, aggressive, passive = "open", "bet", "check"
    else:
        situation, aggressive, passive = "bet2", "bet", "check"
    p = sigmoid((obs.card_rank - theta[situation + "_center"]) / theta[situation + "_temp"])
    return {aggressive: p, passive: 1.0 - p}
