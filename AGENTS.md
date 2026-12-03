# AGENTS.md

Guidance for coding agents (Claude Code, Codex and others) working in this repository.

## What this is

Research code: an LLM writes an interpretable strategy *program* for a two-player zero-sum imperfect-information game; CMA-ES tunes the program's numbers θ (declared in `PARAMS`) to minimize **exact** exploitability computed with OpenSpiel. Headline quantities: parameter gap = Expl(θ_LLM) − Expl(θ*), structure gap = Expl(θ*). Phase 2 adds an outer loop where the LLM revises program structure from best-response "leak" feedback. Exploitability is reported raw (game payoff units per hand) and normalized by the uniform-random policy's value.

**Work plan:** `docs/ROADMAP.md` lists the next tasks in order, each with a "Done when"; log experiment results in `docs/EXPERIMENTS.md`.

## Commands

```bash
uv sync                                   # Python 3.12 env (.python-version)
uv run pytest -q                          # full suite (includes slow Phase 0 exit checks, ~35 s)
uv run pytest -q -m "not slow"            # skip slow checks
uv run pytest -q tests/test_eval.py::test_name   # one test

uv run python scripts/run_tune.py --game leduc --program equity_rich --budget 3000 --seed 0
uv run python scripts/run_experiment.py --config configs/exp_fake.yaml           # offline, fake LLM
uv run python scripts/run_experiment.py --config configs/<cfg>.yaml --dry-run    # cost preview only
uv run python scripts/run_experiment.py --config configs/<cfg>.yaml --yes        # paid run
uv run python scripts/check_leaks.py      # Phase 2 leak-report sanity check
```

`run_experiment.py` with `rounds: 0` is experiment E1 (generate → audit → tune → gaps); `scripts/run_e1.py` is the older E1-only entry point and still works. There is no linter configured.

## Architecture (data flow)

1. **`games/`** — a `GameAdapter` turns an OpenSpiel state into a readable `obs` (SimpleNamespace incl. `legal_actions` as names) and maps names ↔ action ids. `rules_text` is what the LLM sees. Hard invariant (tested): `obs` depends only on the acting player's information state. Leduc's obs merges suits (936 OpenSpiel infostates → 288 distinct obs). Game configs are chosen so exact evaluation is fast: `liars_dice(numdice=1,dice_sides=5)`, `goofspiel(imp_info,num_cards=5,points_order=descending)` converted to turn-based in `load()`.
2. **`program/`** — the contract (`contract.py`): one file with a literal `PARAMS` dict (`init/low/high`) and `policy(obs, theta) -> {name: prob} | name`; memoryless, no randomness, only `import math`. `loader.py` does AST checks and wraps `policy` in a SIGALRM per-call timeout (a guard against accidents, not a sandbox).
3. **`eval/exploitability.py`** — `evaluate(adapter, program, theta)` caches per-game infostate layouts, calls the policy once per distinct observation, and shares the vectorized best-response kernel in `leaks.py`. Cached `pyspiel.TabularBestResponse` objects remain the independent oracle and fallback for unsupported tree layouts; tests require agreement within 1e-9. Evaluation repairs malformed outputs and returns a penalty (`PENALTY_NORMALIZED = 10`) when the program crashes or when `max_repair_frac` is exceeded. Repair counts remain weighted by infostates; `diagnose` visits every infostate in its original order. `leaks.py` builds the Phase 2 leak report; `reference.py` caches CFR+ reference values. See `scripts/bench_eval.py` and the experiment log for measured timing.
4. **`tune/`** — `run_tuner(name, objective, params, budget, seed, x0)`; tuners search in normalized [0,1]^d. Invariants the gap metric depends on: the **first evaluation is always x0** (so best ≤ Expl(θ_init)), the budget is exact, results are deterministic per seed. CMA supports `n_jobs` (default 1): a persistent spawn pool scores candidates, with results recorded in proposal order so deterministic objectives give identical histories across worker counts. Parallel objectives must be picklable; `runner.ProgramObjective` loads program source separately in each worker. pycma can't do 1-D bounded problems, so d=1 runs with a dummy coordinate. `runner.run_one` tunes one program file (used by scripts and process pools).
5. **`llm/`** — `make_client(cfg, cache_dir, log_path)` builds `AnthropicClient` / `OpenAICompatClient` (OpenRouter, Ollama) / `FakeClient`, wrapped in `CachedClient` (on-disk response cache + JSONL call log + `max_cost_usd` spend cap).
6. **`gen/`** — `generate.py` (prompt → code → `audit_program` → up to 3 attempts), `audit.py` (validity/compliance), `revise.py` (Phase 2 revision prompt). Generation and audit run LLM calls in threads but loader/evaluate calls on the main thread via `MainThreadExecutor`, because the SIGALRM timeout only works there.
   With `pipeline: true`, E1 instead uses one spawn pool: each process generates,
   audits and tunes one program on its own main thread. API concurrency and spend
   accounting are shared across the pool; seeds run sequentially (`n_jobs: 1`).
7. **`loop/outer.py`** — `run_outer` runs one arm from one start program: feedback → revise → audit → tune → accept only if strictly better, with patience. Arms: `full`, `tune_score`, `leaks_notune`, `score_notune`, `best_of_n`. All arms for a start share the same round-0 program (paired comparison).

## Rules that matter when changing code

- **Feedback to the LLM is contract-only during generation/retries** (illegal actions, None returns, numbers outside PARAMS, unused PARAMS). Never feed back exploitability or strategy hints there; strategy-quality signals (`ignores_private_info`, `no_effect_params`) are metrics only. Strategy feedback exists only in the outer-loop arms by design.
- **Validity**: a program is valid if it never raises and needs repair at ≤ 5% of infostates at init θ and at 5 random θ; *compliant* additionally means no non-integer literals outside PARAMS and no unused PARAMS.
- **Caching**: the cache key covers client settings, prompt text, `max_tokens` and `sample_index`. Bumping `PROMPT_VERSION` / `REVISE_PROMPT_VERSION` or changing `max_tokens` invalidates cached (paid) responses — do it deliberately. Outer-loop sample indices are `arm_id·10⁶ + start·10³ + round`, disjoint from E1's `0..n-1`.
- **Money**: paid clients refuse to run without `--yes`; always set `max_cost_usd`. Billed calls that fail (refusal, or thinking exhausting `max_tokens` with no text) carry their usage on `LLMError.response` and count toward the cap and logs. Default `max_tokens` is 16000 for generation and 32000 for revisions (16K let Haiku spend everything on thinking).
- **Claude API**: requests use adaptive thinking and an explicit `output_config.effort`; never send `temperature`/`top_p`/`top_k` (rejected with 400). Server-side refusal fallback (`fallbacks: "default"` + beta) is enabled except for Haiku.
- **Ollama** uses the *server's* context window (`OLLAMA_CONTEXT_LENGTH`, often 4096) and silently truncates prompts; start it with `OLLAMA_CONTEXT_LENGTH=32768` (16384 minimum) and keep `strict_context: true` in configs.
- **Tuning budget**: LLM programs have ~25–40 params; 1000 evals under-tunes them — use 3000–5000 and report the best over seeds.
- Run outputs, LLM caches and call logs live under `results/` (git-ignored).
- **Current code only:** run experiments with the current repository implementation; never copy or execute historical repository source. Preserve experiment inputs, results, code hashes and dependency versions. Mark evidence from older implementations **outdated — rerun needed** before using it for current decisions. Remove inactive generated source copies; retain a copy needed by a live process only until that process exits.
