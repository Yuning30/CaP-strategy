"""Kuhn's Nash family: P1 bluffs J / value-bets K / calls Q with mixed rates; P2 bluffs J after a check and calls Q at a mixed rate."""

# The structure fixes everything game theory says is pure (Q never opens, K
# always calls, J always folds, P2 bets K and checks Q after a check), leaving
# the five mixing rates. Equilibria: bluff_j = a in [0, 1/3], value_k = 3a,
# call_q = a + 1/3, p2_bluff_j = 1/3, p2_call_q = 1/3. Init at 0.5 is off-equilibrium.
PARAMS = {
    "p1_bluff_j": {"init": 0.5, "low": 0.0, "high": 1.0},
    "p1_value_k": {"init": 0.5, "low": 0.0, "high": 1.0},
    "p1_call_q": {"init": 0.5, "low": 0.0, "high": 1.0},
    "p2_bluff_j": {"init": 0.5, "low": 0.0, "high": 1.0},
    "p2_call_q": {"init": 0.5, "low": 0.0, "high": 1.0},
}


def mix(aggressive, passive, p):
    return {aggressive: p, passive: 1.0 - p}


def policy(obs, theta):
    card = obs.card
    if obs.position == 0:
        if not obs.facing_bet:  # opening decision
            if card == "J":
                return mix("bet", "check", theta["p1_bluff_j"])
            if card == "K":
                return mix("bet", "check", theta["p1_value_k"])
            return "check"
        # checked, then faced a bet
        if card == "Q":
            return mix("call", "fold", theta["p1_call_q"])
        return "call" if card == "K" else "fold"

    if obs.facing_bet:
        if card == "Q":
            return mix("call", "fold", theta["p2_call_q"])
        return "call" if card == "K" else "fold"
    # opponent checked
    if card == "J":
        return mix("bet", "check", theta["p2_bluff_j"])
    return "bet" if card == "K" else "check"
