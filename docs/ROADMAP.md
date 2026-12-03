# Roadmap

Work through the tasks **in order**; each ends with a checkable "Done when". Status as of
2026-10-22: Phases 0–2 are built (exact evaluator, tuners, LLM generation/audit, outer
loop with leak reports, `scripts/run_experiment.py`). See AGENTS.md for the architecture.

**Candidate research direction:** [equilibrium-policy distillation into strategy
programs](DISTILLATION_DIRECTION.md) records the teacher-oracle proposal, prior
work, and a possible first comparison protocol. Its scope and priority are
undecided; it is not a scheduled task and does not change the pause after E1.

Rules that apply to every task:
- **Money.** Paid runs need `--dry-run` first, then `--yes`, and always `max_cost_usd` in the
  config. Prefer Haiku or a local model; Opus only for small headline subsets.
- **Comparisons are paired.** Variants of the algorithm start from the same programs
  (`start_programs_dir`), use the same seeds, and report median + 95% CI over starts.
  Primary metric: final normalized exploitability; secondary: exploitability per dollar
  and per wall-clock hour.
- **One change at a time.** Each design option is a config flag or arm, defaulting to the
  current behaviour, so older configs still reproduce.
- Record every experiment in `docs/EXPERIMENTS.md` (date, commit, config, headline numbers,
  conclusion). Keep raw outputs in `results/` (git-ignored).
- **Use current code.** Save inputs and implementation hashes, not repository source
  copies. Mark results from older implementations outdated and rerun them with the
  latest validated code before using them for a current design decision. Use the
  shared runner in `docs/DECISION_EXPERIMENTS.md` for comparisons across models.

---

## Task 0 — Lab-server setup

1. Clone, `uv sync`, run `uv run pytest -q` (all tests must pass on Linux; fix anything
   macOS-specific, e.g. the SIGALRM per-call timeout, if it misbehaves).
2. API keys from the environment only (`ANTHROPIC_API_KEY`, `OPENROUTER_API_KEY`); never in
   the repo. Check with `python -c "import os; print(bool(os.environ.get('ANTHROPIC_API_KEY')))"`.
3. Add a generic OpenAI-compatible client kind to `capstrat.llm.make_client`:
   `{client: openai_compat, base_url: ..., model: ..., api_key_env: ...}` (the class
   `OpenAICompatClient` already supports `kind="openai_compat"`). Needed for vLLM.
   Skip the Ollama-only `/api/ps` context check for this kind; instead fail clearly when the
   server reports a context-length error.
4. Local model server on the GPU (vLLM preferred for batched throughput; Ollama is fine for
   a quick start, with `OLLAMA_CONTEXT_LENGTH` ≥ 32768). Smoke test with
   `configs/e1_*` pointed at it, 2 programs.
5. Choose local models for one A100 80 GB (candidates as of 2026-10; confirm memory and
   vLLM support on the actual GPU before committing to one):
   - **strong:** `gpt-oss-120b` (117B total / 5.1B active MoE, MXFP4; the model card says it
     fits "a single 80GB GPU (like NVIDIA H100 or AMD MI300X)" — the A100 lacks native
     MXFP4, so check that vLLM runs it within 80 GB); fallback **Qwen 3.6 35B** or
     **Qwen3-Coder 30B**;
   - **small:** a ~9B model, e.g. **Qwen 3.5 9B**;
   - extra families if needed: Gemma 4 (26B/31B), Devstral Small 2 (24B).
   Record the exact model id, quantization and server version in every result.

**Done when:** tests pass on the server; a 2-program E1 smoke run works with Haiku and
with the local model.

## Task 1 — Performance: use many cores

Goal: E1/E3 on Liar's Dice and Goofspiel (≈130–160 ms per evaluation today) in minutes,
not hours.

1. **Profile** `capstrat.eval.evaluate` on Leduc, Liar's Dice and Goofspiel (cProfile):
   split time between calling the program at every infostate, filling the policy table,
   and the best response.
2. **Faster evaluation** (keep results identical to OpenSpiel within 1e-9; add tests):
   - reuse the vectorized best response from `capstrat.eval.leaks` inside `evaluate`;
   - call the program once per distinct observation (Leduc: 936 infostates → 288 obs)
     and broadcast the result;
   - measure the per-call timeout wrapper's overhead; cheapen it if significant.
3. **Parallel CMA-ES generations:** `tune_cma(..., n_jobs=k)` scores each generation's
   candidates in a process pool. Same seed ⇒ same result regardless of `k`.
4. **Scale-out:** make `workers` default to the machine's core count (minus one); add a
   Slurm job-array script `scripts/slurm/tune_array.sh` (one (program, seed) per task,
   results merged afterwards) if the lab server uses Slurm.
5. Benchmark script `scripts/bench_eval.py` printing ms/evaluate per game and the
   throughput of a 1000-eval CMA-ES run with `n_jobs` = 1, 4, 16, all cores.

**Done when:** ≥ 3× faster `evaluate` on Liar's Dice and Goofspiel with identical values;
parallel tuning reproduces serial results; a benchmark table is in `docs/EXPERIMENTS.md`.

## Task 2 — Finish the E1 go/no-go

1. Run E1 with Haiku on Leduc, Liar's Dice and Goofspiel: 20 programs per game, budget
   3000, 5 seeds (expected well under $1; cap $1.50).
2. Small Sonnet subset (8 programs per game) if budget allows. **User-directed
   skip (2026-10-23): do not use Sonnet.** The attempted subset was stopped;
   partial outputs are not completed evidence. This restriction also applies to
   later optional Sonnet subsets in this roadmap unless the user changes it.
3. Apply the pre-registered rule: **go** if the median parameter gap is ≥ 30% of
   Expl(θ_LLM) in ≥ 2 of the 3 non-Kuhn games.

**Done when:** `report.md` shows the decision; the result is logged in `docs/EXPERIMENTS.md`.

**Completed 2026-10-23:** Haiku E1 **GO**; median relative parameter gaps
57.80% (Leduc), 25.32% (Liar's Dice), 35.57% (Goofspiel), with 59/60 valid
programs and 295 successful tuning runs. Final report:
`results/task2_claude/recovered_e1/report.md`; independent audit verified.
**Paused at the user's request after E1. Do not start the next experiment
until the user resumes.**

## Task 3 — Settle the open design choices (Leduc, Haiku)

Protocol for every comparison: the same 8 E1 starting programs, 5 rounds, budget 3000,
2–3 seeds, arms `full` (current method) vs the variant, plus `tune_score` as a reference.
Each costs about $1 with Haiku. Adopt a variant only if it improves the median final
exploitability with a CI that excludes zero, or matches it at clearly lower cost.

Run them in this order (cheapest and most likely to matter first):

1. **Memory of failed attempts.** The revision prompt also shows the last 2–3 rejected
   revisions (a short diff summary + their tuned exploitability). Flag: `revise_memory: k`.
   Watch: acceptance rate in rounds ≥ 2 (currently low) and regression size.
2. **Targeted edits.** Ask the LLM to fix only the top leak with a minimal change, instead
   of rewriting the program. Flag: `edit_mode: full | targeted`.
3. **Acceptance rule.** Strict improvement vs occasionally keeping a slightly worse program
   (annealing on exploitability). Flag: `accept: strict | anneal`.
4. **Observation features.** Add derived features (hand equity vs a uniform opponent hand,
   pot odds, rank percentile) to the Leduc obs. Watch: structure gap and code size.
5. **Program expressiveness.** Prompt guidance toward soft mixing (sigmoid/temperature) and
   a cap on the number of params. Watch: the reach-weighted mixing gap vs CFR+
   (see the mixing analysis: tuned programs mix at ~41–45% of reach, CFR+ at ~74%).

**Done when:** each option has a logged result and a keep/drop decision; `docs/ALGORITHM.md`
describes the frozen algorithm (v1) and the config that runs it.

## Task 4 — Core results with the frozen algorithm

1. **E1** on all three non-Kuhn games for Haiku, a local open-weight model, and a small
   Sonnet/Opus subset.
2. **E3** full ablation (tuning on/off × leak report vs score only, plus best-of-n)
   with ≥ 16 starts per game.
3. **E4** model strength: the small and strong local models chosen in Task 0.5 + Haiku
   (+ Opus subset). Serve local models with vLLM so `llm_workers` requests run concurrently.
4. **Convergence figure:** best-so-far exploitability per round, per method, with CFR+
   reference lines at 10/30/100 iterations.

**Candidate baseline:** PSRO (Policy-Space Response Oracles). Removed from the Task 3
design choices at the user's request; consider it as a baseline for the main comparisons.
Its inclusion and configuration are not yet decided.

**Done when:** figures and tables for a workshop paper exist, with CIs.

## Task 5 — Understanding (pick what the results make interesting)

- Where the structure gap comes from: mixing by round / private card vs CFR+.
- What the LLM changes in response to leaks; which leak types it fixes or fails to fix.
- Interpretability vs exploitability: program size/params vs exploitability, as a curve.
- Explanation faithfulness: the LLM states its strategy in words; check each claim exactly.

## Task 6 — Extensions

- **E5 transfer:** structure found in Leduc → Leduc with more ranks / higher raise caps
  (exact) → a larger `universal_poker` game (approximate exploitability, labelled as a
  lower bound). Compare: transferred + re-tuned, transferred as-is, direct generation in
  the target, CFR+ (abstracted where needed).
- Continuous games with known equilibria (first-price / all-pay auctions).
- Beyond two-player zero-sum (NashConv, correlated equilibria).
