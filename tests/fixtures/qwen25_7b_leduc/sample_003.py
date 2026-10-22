"""Simple heuristics: Fixed thresholds for raises, calls and folds based on public and private information."""

PARAMS = {
    "early_call_threshold": {"init": 0.5, "low": 0.0, "high": 1.0},
    "early_fold_threshold": {"init": 0.55, "low": 0.0, "high": 1.0},
    "late_call_threshold": {"init": 0.6, "low": 0.0, "high": 1.0},
    "late_fold_threshold": {"init": 0.65, "low": 0.0, "high": 1.0},
}

def policy(obs, theta):
    if obs.round == 1:
        if obs.private_rank < theta["early_call_threshold"]:
            return "call"
        elif obs.private_rank < theta["early_fold_threshold"]:
            return "fold"
        else:
            return "check"
    else:
        if obs.paired or obs.private_rank >= theta["late_call_threshold"]:
            return "call"
        elif obs.private_rank >= theta["late_fold_threshold"]:
            return "fold"
        else:
            return "check"
