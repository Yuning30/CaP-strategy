"""Softmax over bids and liar: scores mix a bid's truth probability, its height and an own-face bonus, so the policy can bluff."""

import math

WILD = 5  # face 5 counts as every face

# Each legal action gets a score; probabilities are softmax(score / temp).
# Bids: w_truth * P(bid true | my die) - w_height * height + own_face bonus.
# Liar: w_liar * P(current bid false | my die) + liar_bias.
PARAMS = {
    "w_truth": {"init": 2.0, "low": 0.0, "high": 6.0},
    "w_height": {"init": 1.0, "low": -2.0, "high": 4.0},
    "own_face": {"init": 0.5, "low": -2.0, "high": 2.0},
    "w_liar": {"init": 2.0, "low": 0.0, "high": 6.0},
    "liar_bias": {"init": 0.0, "low": -3.0, "high": 3.0},
    "temp": {"init": 1.0, "low": 0.05, "high": 3.0},
}


def truth_prob(bid, my_die):
    quantity, face = bid
    mine = 1 if my_die in (face, WILD) else 0
    need = quantity - mine
    if need <= 0:
        return 1.0
    if need >= 2:
        return 0.0
    return 0.2 if face == WILD else 0.4  # the opponent's die shows face or wild


def parse_bid(name):
    quantity, face = name[len("bid "):].split("x")
    return int(quantity), int(face)


def policy(obs, theta):
    scores = {}
    for name in obs.legal_actions:
        if name == "liar":
            p_false = 1.0 - truth_prob(obs.current_bid, obs.my_die)
            scores[name] = theta["w_liar"] * p_false + theta["liar_bias"]
            continue
        bid = parse_bid(name)
        height = ((bid[0] - 1) * WILD + bid[1] - 1) / (2 * WILD - 1)
        score = theta["w_truth"] * truth_prob(bid, obs.my_die) - theta["w_height"] * height
        if bid[1] == obs.my_die:
            score += theta["own_face"]
        scores[name] = score
    top = max(scores.values())
    # Subtract the max so math.exp stays in range at small temperatures.
    weights = {a: math.exp((s - top) / theta["temp"]) for a, s in scores.items()}
    total = sum(weights.values())
    return {a: w / total for a, w in weights.items()}
