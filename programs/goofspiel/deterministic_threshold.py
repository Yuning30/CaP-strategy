"""Pure prize matching: dump the lowest card on small prizes, otherwise play the hand card closest to a target that tracks the prize and the score (no mixing)."""

# The target card is prize + offset, shifted by lead_shift when I am ahead
# (play lower, I can afford to concede) or behind (play higher).
PARAMS = {
    "dump_below": {"init": 1.5, "low": 0.0, "high": 5.0},
    "offset": {"init": 0.0, "low": -4.0, "high": 4.0},
    "lead_shift": {"init": 0.5, "low": -3.0, "high": 3.0},
}


def policy(obs, theta):
    if obs.prize < theta["dump_below"]:
        return "play %d" % obs.hand[0]
    lead = obs.my_points - obs.opp_points
    sign = (lead > 0) - (lead < 0)
    target = obs.prize + theta["offset"] - theta["lead_shift"] * sign
    # Closest card to the target; ties go to the lower card (hand is ascending).
    card = min(obs.hand, key=lambda c: abs(c - target))
    return "play %d" % card
