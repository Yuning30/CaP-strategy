# CaP-strategy

Strategy *programs* for imperfect-information games declare tunable numbers θ
in `PARAMS`; an optimizer tunes θ to minimize **exact** exploitability
(on OpenSpiel game trees). Two quantities matter:

- **parameter gap** = Expl(θ_init) − Expl(θ*): what tuning removed;
- **structure gap** = Expl(θ*): what the program's structure cannot remove.

Phase 0 uses hand-written programs for Kuhn and Leduc poker; later phases have
an LLM write them.

See the [roadmap](docs/ROADMAP.md) for planned work and the
[distillation research note](docs/DISTILLATION_DIRECTION.md) for a proposed
extension that learns strategy programs from an equilibrium-policy oracle,
including related work and candidate comparisons.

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

CMA-ES can score a generation in parallel with `--n-jobs 4` (or
`tuner_kwargs: {n_jobs: 4}` in experiment configs). It defaults to one
process. For deterministic objectives, the seed gives the same ordered
history and result at every worker count. The process pool is capped by the
initial population size; larger worker requests do not create idle workers.
Custom parallel objectives must be picklable module-level callables, and
scripts need the usual `if __name__ == "__main__":` guard.

Experiment `workers` defaults to the available CPU count minus one, divided
by the requested inner `n_jobs` to avoid multiplying two full-machine pools.
Explicit `workers` settings are retained; actual pools also respect the number
of available jobs. For many programs and seeds, outer parallelism with
`n_jobs: 1` avoids repeated inner-pool startup.
The unified runner controls generation separately with `llm_workers` (default
4). Legacy `run_e1.py` defaults to 8 generation threads; an explicit `workers`
setting retains its former generation concurrency unless `llm_workers` overrides it.

Set `pipeline: true` to give each process one complete program trial: generate,
audit, then tune every seed. Earlier programs can tune while later replies are
pending. One pool uses at most `workers` processes; `llm_workers` limits API
requests across them, and all processes share one spending counter. This mode
requires `tuner_kwargs.n_jobs: 1` and a client constructed from configuration.
Audits retain their SIGALRM timeouts on each worker's main thread. The default
remains `false`; runs with saved starting programs use the existing tuning path.

```bash
uv run python scripts/run_tune.py --game leduc --program equity_rich --budget 3000 --n-jobs 4
uv run python scripts/bench_eval.py --budget 1000 --jobs 1 4 16 all
```

The benchmark reports warm evaluation latency, cold initialization separately,
and tuning throughput including worker startup. It verifies complete history
equality against serial tuning and saves JSON under `results/task1/`.
Evaluation uses a vectorized best response and one policy call per distinct
observation; independent OpenSpiel checks enforce agreement within `1e-9`.

## Phase 0 report

```bash
uv run python scripts/phase0_report.py           # 5 seeds x 1000 evals per program, ~minutes
uv run python scripts/phase0_report.py --quick   # smoke test
```

Tunes every program with cma, compares cma / cem / random on each game's
richest non-full program, and writes `results/phase0_report.md` and `.json`.

## Phase 2: the outer loop

After tuning, the remaining exploitability is structural. The outer loop asks
the LLM to revise the program's structure, re-tunes, and keeps a revision only
if it lowers exploitability:

```bash
uv run python scripts/run_experiment.py --config configs/exp_fake.yaml            # no network
uv run python scripts/run_experiment.py --config configs/exp_haiku_leduc.yaml --dry-run
uv run python scripts/run_experiment.py --config configs/exp_haiku_leduc.yaml --yes
uv run python scripts/check_leaks.py                                               # leak-report exit check
```

- `capstrat.eval.leaks.leak_report(adapter, program, theta)`: fixes the
  opponent to a best response in each seat and reports the decisions that
  lose the most, ranked by how much changing only that decision gains after
  the opponent re-adapts. `.to_text()` is what the LLM sees.
- `capstrat.gen.revise`: the revision prompt (rules, contract, the program
  with its evaluated θ as PARAMS init, its exploitability, the feedback) with
  the same contract-only retries as generation.
- `capstrat.loop.run_outer`: one arm for one start program. Arms: `full`
  (tune + leaks), `tune_score`, `leaks_notune`, `score_notune`, and
  `best_of_n` (independent E1 samples, no feedback).
- `scripts/run_experiment.py`: starts (generated or `start_programs_dir`),
  round 0 exactly as E1 (`rounds: 0` is E1), then every (start, arm) chain;
  writes `report.md`, `report.json` and a plot per game with CFR+ reference
  lines. It prints the worst-case uncached calls and cost before any LLM call
  and refuses a paid client without `--yes`; `max_cost_usd` caps spending and
  a capped run still writes its report.

For the failed-revision memory comparison, `revise_memory: 3` shows the last
three valid, tuned, rejected candidates to later revision prompts, with bounded
diffs and scores. It is supported for `full` and `tune_score`; the default `0`
preserves existing prompts and cache keys. Generation and contract retries
retain their existing feedback rules. The paired protocol is
`configs/designs/memory.yaml`; choose its model separately under `configs/models/`.

Compare saved runs using the same starting source and tuning protocol:

```bash
uv run python scripts/compare_experiments.py BASE/report.json VARIANT/report.json \
  --baseline-arm full --variant-arm full --out results/comparisons/memory
uv run python scripts/roadmap_status.py
```

The comparison reports deterministic 95% bootstrap intervals over paired starts,
with missing or inconsistent evidence explicitly excluded. It also reports
acceptance after round 1, regression size, cost, and measured chain wall time.
The status command reads the running study's job record, sample counts, model
calls and server health without changing the experiment.

Decision experiments can also be repeated across models using a shared protocol
and starting-program panel. See [Repeatable decision experiments](docs/DECISION_EXPERIMENTS.md)
for Qwen, Haiku and custom API endpoint profiles, current-code execution, and
cross-model effect comparisons. New runs always use current repository code;
outdated results are marked for rerun. A decision from one model remains
specific to that model until replicated.

### Local models

For the lab-server setup with vLLM, pinned model revisions, GPU memory allocation,
and the two-program E1 smoke run, see [Local models](docs/LOCAL_MODELS.md).
The generic client config uses `client: openai_compat` with `base_url`, `model`
and `api_key_env`. Loopback endpoints default to free; set `paid: false` for a
free remote lab server or `paid: true` for a local proxy to a paid service.
Generated smoke configs record the model revision, quantization, and actual
server version in `provenance`, which is retained in both experiment reports.

#### Ollama

Ollama runs every model with the server's context window, not the model's:
`OLLAMA_CONTEXT_LENGTH` (4096 by default in many versions), and it silently
drops the start of a prompt that does not fit. A revision prompt (rules,
program, leak report) is ~5-8K tokens and a program needs a few thousand more,
so start the server with a larger window:

```bash
OLLAMA_CONTEXT_LENGTH=32768 ollama serve      # 16384 is the practical minimum
```

The Ollama client checks the loaded model's window (`/api/ps`) and warns when
prompt + 4000 output tokens would not fit, or when a reply used the whole
window (a sign of truncation); `strict_context: true` in the client config
makes that an error instead.

## Layout

```
src/capstrat/
  games/      game adapters: readable obs + action names, rules_text for the LLM
  program/    the program contract and the validating loader
  eval/       exact exploitability (evaluate), leak reports, CFR+ references, uniform baseline
  tune/       tuners (cma, cem, random) behind run_tuner; runner.run_one tunes one file
  analysis/   parameter / structure gap decomposition
  gen/        LLM generation, contract audit, revision prompts
  loop/       the Phase 2 outer loop and its arms
programs/     hand-written Phase 0 programs (kuhn/, leduc/)
scripts/      run_tune.py (one run), phase0_report.py, run_e1.py, run_experiment.py, check_leaks.py
configs/      example run configs
tests/        unit tests and the Phase 0 exit criteria (test_phase0_exit.py)
results/      run outputs (git-ignored)
```
