"""Nash Equilibrium Strategy for Leduc Poker"""

import math

# Parameters to control the strategy
PARAMS = {
    "round1_call_prob": {"init": 0.5, "low": 0.0, "high": 1.0},
    "round1_raise_prob": {"init": 0.5, "low": 0.0, "high": 1.0},
    "round2_call_prob": {"init": 0.5, "low": 0.0, "high": 1.0},
    "round2_raise_prob": {"init": 0.5, "low": 0.0, "high": 1.0},
}

def policy(obs, theta):
    if obs.round == 1:
        if obs.position == 0:  # Act first
            if obs.facing_bet:
                return {"call": theta["round1_call_prob"], "fold": 1.0 - theta["round1_call_prob"]}
            else:
                return {"check": 0.5, "raise": 0.5}
        else:  # Act second
            if obs.facing_bet:
                return {"call": theta["round1_call_prob"], "fold": 1.0 - theta["round1_call_prob"]}
            else:
                return {"check": 0.5, "raise": 0.5}
    else:  # Round 2
        if obs.position == 0:  # Act first
            if obs.facing_bet:
                return {"call": theta["round2_call_prob"], "fold": 1.0 - theta["round2_call_prob"]}
            else:
                return {"check": 0.5, "raise": 0.5}
        else:  # Act second
            if obs.facing_bet:
                return {"call": theta["round2_call_prob"], "fold": 1.0 - theta["round2_call_prob"]}
            else:
                return {"check": 0.5, "raise": 0.5}
