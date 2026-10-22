# CaP-strategy

Strategy *programs* for imperfect-information games declare tunable numbers θ
in `PARAMS`; an optimizer tunes θ to minimize **exact** exploitability
(computed with OpenSpiel). Two quantities matter:

- **parameter gap** = Expl(θ_init) − Expl(θ*): what tuning removed;
- **structure gap** = Expl(θ*): what the program's structure cannot remove.

Phase 0 uses hand-written programs for Kuhn and Leduc poker; later phases have
an LLM write them.

## Setup

```bash
uv sync
uv run pytest -q                 # all tests, including the slow Phase 0 exit checks
uv run pytest -q -m "not slow"   # skip the slow ones
```

## The program contract

A program is one Python file (full rules in `src/capstrat/program/contract.py`):

```python
"""One line on the idea."""

import math  # the only allowed import

PARAMS = {"bluff": {"init": 0.5, "low": 0.0, "high": 1.0}}

def policy(obs, theta):
    # obs: fields described in the game's rules_text (src/capstrat/games/*.py)
    # return {action_name: prob} over obs.legal_actions, or one action name
    return {"bet": theta["bluff"], "check": 1 - theta["bluff"]}
```

Every tunable number lives in `PARAMS`; the policy is memoryless and must not
sample randomly. `load_program(path, game)` validates a file and raises
`ProgramError` with a readable message when it breaks the rules.

The evaluator repairs malformed outputs (illegal names, `None`, ...) instead of
crashing; `capstrat.eval.diagnose` lists every repaired infostate and why.
`capstrat.gen.audit_program` checks a program against the contract at its init
θ and at random θ inside the bounds: it is *valid* if it never raises and
needs repair at ≤ 5% of infostates, and *compliant* if it is also free of
non-integer numbers outside `PARAMS` and of unused `PARAMS`. Generation feeds
only contract violations back to the LLM; strategy-quality signals
(ignoring private information, parameters with no effect) are recorded as
metrics. Tuning penalizes θ that need repair at more than 5% of infostates
(`--max-repair-frac`).

## Tuning one program

```bash
uv run python scripts/run_tune.py --game kuhn --program equilibrium_family
uv run python scripts/run_tune.py --game leduc --program equity_rich --tuner cem --budget 500 --seed 1
uv run python scripts/run_tune.py --config configs/kuhn_equilibrium_cma.yaml --seed 3
```

`--program` takes a name under `programs/<game>/` or a path. Tuners are `cma`
(default), `cem` and `random`; tuner options such as `--sigma0` and
`--popsize` are passed through. YAML config keys mirror the flags, and flags
on the command line win. Each run prints the gaps and writes
`results/<timestamp>_<game>_<program>_<tuner>_s<seed>/` with `config.yaml`,
`history.jsonl`, `summary.json` and `convergence.png`.

## Phase 0 report

```bash
uv run python scripts/phase0_report.py           # 5 seeds x 1000 evals per program, ~minutes
uv run python scripts/phase0_report.py --quick   # smoke test
```

Tunes every program with cma, compares cma / cem / random on each game's
richest non-full program, and writes `results/phase0_report.md` and `.json`.

## Layout

```
src/capstrat/
  games/      game adapters: readable obs + action names, rules_text for the LLM
  program/    the program contract and the validating loader
  eval/       exact exploitability (evaluate), CFR+ baseline, uniform baseline
  tune/       tuners (cma, cem, random) behind run_tuner
  analysis/   parameter / structure gap decomposition
programs/     hand-written Phase 0 programs (kuhn/, leduc/)
scripts/      run_tune.py (one run), phase0_report.py (all runs)
configs/      example run configs
tests/        unit tests and the Phase 0 exit criteria (test_phase0_exit.py)
results/      run outputs (git-ignored)
```
