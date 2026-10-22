"""MinMax strategy: Always plays actions that minimize the maximum possible loss."""

import math

PARAMS = {
    "open_cutoff": {"init": 0.5, "low": 0.0, "high": 1.0},  # Probability of all-in when facing an open
    "check_cutoff": {"init": 0.5, "low": 0.0, "high": 1.0},  # Probability of checking when behind
    "call_cutoff": {"init": 0.5, "low": 0.0, "high": 1.0},  # Probability of calling when behind
    "bet_cutoff": {"init": 0.5, "low": 0.0, "high": 1.0},   # Probability of betting when behind
}

def policy(obs, theta):
    p_open = theta["open_cutoff"]
    p_check = theta["check_cutoff"]
    p_call = theta["call_cutoff"]
    p_bet = theta["bet_cutoff"]

    if obs.round == 1:
        if obs.position == 0:  # Big blind
            if obs.raises_this_round == 0:
                if obs.public_rank is None:
                    if obs.private_rank == 0:  # J
                        return {"check": 0.4, "raise": 0.6}
                    elif obs.private_rank == 1:  # Q
                        return {"check": 0.5, "raise": 0.5}
                    elif obs.private_rank == 2:  # K
                        return {"check": 0.6, "raise": 0.4}
                return {"check": 0.5, "raise": 0.5}
            elif obs.raises_this_round == 1:
                if obs.public_rank is None:
                    if obs.private_rank == 0:  # J
                        return {"check": 0.2, "call": 0.8}
                    elif obs.private_rank == 1:  # Q
                        return {"check": 0.3, "call": 0.7}
                    elif obs.private_rank == 2:  # K
                        return {"check": 0.4, "call": 0.6}
                return {"check": 0.4, "call": 0.6}
        else:  # Small blind
            if obs.raises_this_round == 0:
                if obs.public_rank is None:
                    if obs.private_rank == 0:  # J
                        return {"check": 0.6, "raise": 0.4}
                    elif obs.private_rank == 1:  # Q
                        return {"check": 0.5, "raise": 0.5}
                    elif obs.private_rank == 2:  # K
                        return {"check": 0.4, "raise": 0.6}
                return {"check": 0.5, "raise": 0.5}
            elif obs.raises_this_round == 1:
                if obs.public_rank is None:
                    if obs.private_rank == 0:  # J
                        return {"check": 0.8, "call": 0.2}
                    elif obs.private_rank == 1:  # Q
                        return {"check": 0.7, "call": 0.3}
                    elif obs.private_rank == 2:  # K
                        return {"check": 0.6, "call": 0.4}
                return {"check": 0.6, "call": 0.4}
    else:  # Round 2
        return {"fold": 0.2, "all-in": 0.8} if obs.facing_bet else {"check": 0.5, "bet": 0.5}
