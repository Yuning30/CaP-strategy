"""Pure truth-probability thresholds: call liar on implausible bids, otherwise make the best-scoring plausible bid (no mixing)."""

WILD = 5  # face 5 counts as every face

# A bid's truth probability is computed from my die alone: my die matches face
# f if it shows f or the wild face; the opponent's unseen die matches with
# probability 2/5 (f or wild), or 1/5 when f is the wild face itself.
PARAMS = {
    "call_below": {"init": 0.5, "low": 0.0, "high": 1.0},
    "height_cost": {"init": 0.5, "low": 0.0, "high": 2.0},
    "own_face_bonus": {"init": 0.2, "low": -1.0, "high": 1.0},
}


def truth_prob(bid, my_die):
    quantity, face = bid
    mine = 1 if my_die in (face, WILD) else 0
    need = quantity - mine
    if need <= 0:
        return 1.0
    if need >= 2:
        return 0.0
    return 0.2 if face == WILD else 0.4


def parse_bid(name):
    quantity, face = name[len("bid "):].split("x")
    return int(quantity), int(face)


def policy(obs, theta):
    if obs.can_call_liar and truth_prob(obs.current_bid, obs.my_die) < theta["call_below"]:
        return "liar"
    best, best_score = None, None
    for name in obs.legal_actions:
        if name == "liar":
            continue
        bid = parse_bid(name)
        # Height in [0, 1] over the bid ladder 1x1 .. 2x5: higher bids leave
        # the opponent less room and are riskier, so they cost something.
        height = ((bid[0] - 1) * WILD + bid[1] - 1) / (2 * WILD - 1)
        score = truth_prob(bid, obs.my_die) - theta["height_cost"] * height
        if bid[1] == obs.my_die:
            score += theta["own_face_bonus"]
        if best_score is None or score > best_score:
            best, best_score = name, score
    return best if best is not None else "liar"
