"""Pure threshold strategy: bet or call iff card_rank >= a per-situation threshold (no mixing)."""

# Thresholds live on the card_rank scale (J=0, Q=1, K=2); 3 means "never".
# Init 1.5 everywhere is the naive "only bet or call with a K".
PARAMS = {
    "open_threshold": {"init": 1.5, "low": 0.0, "high": 3.0},  # first to act: bet
    "call_threshold": {"init": 1.5, "low": 0.0, "high": 3.0},  # facing a bet: call
    "bet2_threshold": {"init": 1.5, "low": 0.0, "high": 3.0},  # second to act after a check: bet
}


def policy(obs, theta):
    rank = obs.card_rank
    if obs.facing_bet:
        return "call" if rank >= theta["call_threshold"] else "fold"
    key = "open_threshold" if obs.position == 0 else "bet2_threshold"
    return "bet" if rank >= theta[key] else "check"
