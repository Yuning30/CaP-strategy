"""Balanced thresholds: P(bet or call) = sigmoid((card_rank - center) / temperature) across rounds and positions."""

import math

PARAMS = {
    "round1_center": {"init": 1.0, "low": -1.0, "high": 3.0},
    "round1_temp": {"init": 1.0, "low": 0.05, "high": 3.0},
    "round2_center": {"init": 1.0, "low": -1.0, "high": 3.0},
    "round2_temp": {"init": 1.0, "low": 0.05, "high": 3.0},
    "round1_aggressive": {"init": 0.5, "low": 0.0, "high": 1.0},
    "round1_passive": {"init": 0.5, "low": 0.0, "high": 1.0},
    "round2_aggressive": {"init": 0.5, "low": 0.0, "high": 1.0},
    "round2_passive": {"init": 0.5, "low": 0.0, "high": 1.0},
}


def sigmoid(z):
    # Clamp so math.exp cannot overflow at tiny temperatures.
    z = max(-60.0, min(60.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def policy(obs, theta):
    if obs.round == 1:
        situation, aggressive, passive = "round1", "raise", "call"
    else:
        situation, aggressive, passive = "round2", "raise", "call"
    p = sigmoid((obs.private_rank - theta[situation + "_center"]) / theta[situation + "_temp"])
    if obs.position == 0:
        # Player 0 acts first
        if p < theta[situation + "_passive"]:
            return {aggressive: theta[situation + "_aggressive"], passive: 1.0 - theta[situation + "_aggressive"]}
        else:
            return {passive: 1.0}
    else:
        # Player 1 acts second
        if p < theta[situation + "_passive"]:
            return {aggressive: theta[situation + "_aggressive"], passive: 1.0 - theta[situation + "_aggressive"]}
        else:
            return {passive: 1.0}
