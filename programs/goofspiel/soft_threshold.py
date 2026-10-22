"""Soft rank matching: a Gaussian-shaped preference over hand cards around a target rank set per round and shifted by the score lead."""

import math

# Cards are compared by their rank within my hand (0 = lowest, 1 = highest),
# since the absolute values shrink as cards are spent. The target rank is
# per-round (prizes descend, so early rounds are worth more), shifted by
# w_lead * tanh(lead / 3). P(card) is proportional to
# exp(-(rank - target)^2 / width).
PARAMS = {
    "target_r1": {"init": 0.8, "low": -0.5, "high": 1.5},
    "target_r2": {"init": 0.6, "low": -0.5, "high": 1.5},
    "target_late": {"init": 0.5, "low": -0.5, "high": 1.5},
    "w_lead": {"init": -0.2, "low": -1.5, "high": 1.5},
    "width": {"init": 0.3, "low": 0.01, "high": 3.0},
}


def policy(obs, theta):
    n = len(obs.hand)
    if n == 1:
        return "play %d" % obs.hand[0]
    if obs.round == 1:
        target = theta["target_r1"]
    elif obs.round == 2:
        target = theta["target_r2"]
    else:
        target = theta["target_late"]
    target += theta["w_lead"] * math.tanh((obs.my_points - obs.opp_points) / 3.0)
    logits = [-((i / (n - 1) - target) ** 2) / theta["width"] for i in range(n)]
    top = max(logits)
    weights = [math.exp(z - top) for z in logits]
    total = sum(weights)
    return {"play %d" % c: w / total for c, w in zip(obs.hand, weights)}
