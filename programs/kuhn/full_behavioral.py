"""Full behavioral strategy: one aggression probability per (card, situation), 12 params; can express any Kuhn strategy."""

# Each param is P(bet) when not facing a bet, P(call) when facing one.
PARAMS = {
    "open_J": {"init": 0.5, "low": 0.0, "high": 1.0},
    "open_Q": {"init": 0.5, "low": 0.0, "high": 1.0},
    "open_K": {"init": 0.5, "low": 0.0, "high": 1.0},
    "p1_call_J": {"init": 0.5, "low": 0.0, "high": 1.0},  # first player, after check-bet
    "p1_call_Q": {"init": 0.5, "low": 0.0, "high": 1.0},
    "p1_call_K": {"init": 0.5, "low": 0.0, "high": 1.0},
    "p2_bet_J": {"init": 0.5, "low": 0.0, "high": 1.0},  # second player, after a check
    "p2_bet_Q": {"init": 0.5, "low": 0.0, "high": 1.0},
    "p2_bet_K": {"init": 0.5, "low": 0.0, "high": 1.0},
    "p2_call_J": {"init": 0.5, "low": 0.0, "high": 1.0},  # second player, facing a bet
    "p2_call_Q": {"init": 0.5, "low": 0.0, "high": 1.0},
    "p2_call_K": {"init": 0.5, "low": 0.0, "high": 1.0},
}


def policy(obs, theta):
    if obs.position == 0:
        situation = "p1_call" if obs.facing_bet else "open"
    else:
        situation = "p2_call" if obs.facing_bet else "p2_bet"
    p = theta[situation + "_" + obs.card]
    if obs.facing_bet:
        return {"call": p, "fold": 1.0 - p}
    return {"bet": p, "check": 1.0 - p}
