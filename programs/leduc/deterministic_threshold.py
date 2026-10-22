"""Pure hand-strength thresholds: raise / call iff strength >= a per-round threshold (no mixing)."""

# Strength is private_rank (J=0, Q=1, K=2), plus 3 in round 2 when the private
# card pairs the public card, so any pair outranks any unpaired card (0..5).
PARAMS = {
    "raise_r1": {"init": 1.5, "low": 0.0, "high": 3.0},
    "call_r1": {"init": 0.5, "low": 0.0, "high": 3.0},
    "raise_r2": {"init": 2.5, "low": 0.0, "high": 6.0},
    "call_r2": {"init": 1.5, "low": 0.0, "high": 6.0},
}


def strength(obs):
    return obs.private_rank + (3 if obs.paired else 0)


def policy(obs, theta):
    s = strength(obs)
    r = str(obs.round)
    if s >= theta["raise_r" + r]:
        # Strong: raise when allowed, otherwise just stay in.
        if "raise" in obs.legal_actions:
            return "raise"
        return "call" if obs.facing_bet else "check"
    if not obs.facing_bet:
        return "check"
    return "call" if s >= theta["call_r" + r] else "fold"
