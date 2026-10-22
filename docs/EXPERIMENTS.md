# Experiment log

Newest first. Exploitability is **normalized** (uniform random = 1) unless marked raw;
raw Leduc values are in antes per hand (normalized × 2.374). Raw outputs live in
`results/` on the machine that ran them (git-ignored, not in this repo).

Leduc reference points (CFR+, OpenSpiel, computed 2026-10-22):

| CFR+ iterations | Normalized | Raw |
|---|---|---|
| 10 | 0.257 | 0.610 |
| 30 | 0.034 | 0.082 |
| 100 | 0.0057 | 0.013 |
| 1000 | 0.0001 | 0.00025 |

Simple policies (raw): always call/check 1.467, always raise 2.367, fold to any raise 1.000.

---

## 2026-10-22 · Phase 2 outer loop, 8 starts × 5 rounds (Haiku 5.5, Leduc)

- Commit `dae037e`; config `configs/exp_haiku_leduc_r5.yaml`; prompts `e1-v2` / `revise-v1`.
- Starts: the 8 cached E1 Haiku programs; tuning CMA-ES 3000 evals × 2 seeds; patience off.
- Cost $1.16 (122 paid calls; cap $1.25). Output: `results/exp_haiku_leduc_r5/`.

Best normalized exploitability after 5 rounds:

| Start | Round 0 | full (leak report) | tune_score (score only) | best_of_n |
|---|---|---|---|---|
| s0 | 0.122 | 0.085 | 0.112 | 0.122 |
| s1 | 0.130 | 0.104 | 0.110 | 0.114 |
| s2 | 0.116 | 0.089 | 0.069 | 0.116 |
| s3 | 0.124 | 0.092 | 0.123 | 0.124 |
| s4 | 0.124 | 0.085 | 0.086 | 0.115 |
| s5 | 0.126 | 0.103 | 0.119 | 0.114 |
| s6 | 0.158 | 0.094 | 0.079 | 0.122 |
| s7 | 0.136 | 0.103 | 0.098 | 0.115 |
| **Median** | 0.125 | **0.093** | 0.104 | 0.115 |
| Cost | | $0.47 | $0.55 | $0.14 |

Median best-so-far per round (R0 → R5): full 0.125 0.101 0.097 0.097 0.097 0.093;
tune_score 0.125 0.114 0.111 0.104 0.104 0.104; best_of_n 0.125 0.122 0.116 0.116 0.116 0.115.
Acceptance per round: full 7/8 3/8 1/8 0/8 3/8; tune_score 6/8 1/8 2/8 4/8 3/8;
best_of_n 4/8 3/8 1/8 0/8 1/8.

**Conclusions.**
- Feedback beats resampling: full < best_of_n on 8/8 starts (sign test p < 0.01);
  tune_score < best_of_n on 7/8.
- Leak report vs score only is **not settled**: full wins 5/8 (not significant); lower
  median (0.093 vs 0.104), but tune_score found the best single program (0.069).
- Most gain is in round 1; later rounds rarely improve. Proposals oscillate widely
  (revisions up to 0.25–0.30) and late `full` rounds often re-propose the incumbent.
- Motivates: memory of failed attempts, targeted edits, population outer loop, more starts.

## 2026-10-22 · Phase 2 pilots (Haiku 5.5, Leduc, 2 starts × 2 rounds)

- **Pilot 1** (commit `6186467` + uncommitted Phase 2 code): 5 of 8 feedback revisions
  failed because Haiku spent all 16K `max_tokens` on thinking, and those billed calls were
  not counted (logged $0.050, true ≈ $0.093). Fixed in `2521c31`: billed failures count
  toward the cap/logs; revisions get 32K tokens.
- **Pilot 2** (fixed): all 12 revisions valid; cost $0.100. Medians: full 0.126 → 0.095,
  tune_score 0.112, best_of_n 0.118. Superseded by the 8-start run above.

## 2026-10-22 · Leak-report sanity check (`scripts/check_leaks.py`)

Replacing the policy at the top-reported leak with the CFR+ (1000 it.) action lowers
exploitability more than doing so at a random reached situation in **29/38 = 76%** of
cases (target ≥ 80%): hand-written 17/22, Haiku 12/16; 2 ties (Goofspiel deterministic).
Misses occur where the best fix against the current exploiter runs opposite to the
equilibrium action. Ranking by plain regret instead of fix gain scored only 50%.

## 2026-10-22 · How much do programs randomize? (E1 programs, Leduc)

"Mixed" = top action ≤ 95%; reach = weighted by self-play reach. Medians over programs.

| Policy | Mixed (states) | Mixed (reach-weighted) | Entropy (bits, reach-wtd) |
|---|---|---|---|
| Haiku as written / tuned | 80% / 51% | 89% / 43% | 0.59 / 0.35 |
| Sonnet as written / tuned | 98% / 45% | 99% / 41% | 0.62 / 0.36 |
| Opus as written / tuned | 77% / 53% | 90% / 45% | 0.72 / 0.41 |
| CFR+ (1000 it.) | 43% | 74% | 0.54 |

As written, LLM programs over-randomize; tuning makes them more decisive; tuned programs
mix less than equilibrium where play actually goes (41–45% vs 74% of reach). Leduc has
many equilibria, so this is descriptive.

## 2026-10-22 · E1 gap study, 5000-eval tuning (Leduc)

- Commit `6186467`; configs `configs/e1_{haiku,sonnet,opus}_b5000.yaml`; prompt `e1-v2`;
  CMA-ES 5000 evals × 3 seeds; θ* = best over seeds. Output: `results/e1_b5000/`.

| Model | Programs (valid) | Expl(θ_LLM) | Expl(θ*) | Parameter-gap fraction | Cost |
|---|---|---|---|---|---|
| Haiku 5.5 | 8 (8/8) | 0.289 | 0.125 | 56% | $0.034 |
| Sonnet 5.5 | 4 (4/4) | 0.274 | 0.118 | 57% | $0.197 |
| Opus 5.5 | 4 (4/4) | 0.345 | 0.095 | 73% | $0.486 |

Every program had a parameter-gap fraction between 45% and 77%. The strongest model wrote
the worst numbers but the best structure. Go/no-go: Leduc passes (threshold 30%), but only
one non-Kuhn game was run → "insufficient games" (needs Liar's Dice and Goofspiel).
Same Haiku programs at 1000 evals × 2 seeds: tuned 0.136, gap 52% (budget matters).

## 2026-10-22 · Local-model smoke test (qwen2.5-coder:7b via Ollama, Leduc)

4 programs. Before the validation fix, 3 of 4 "valid" programs were mostly repaired by the
evaluator (illegal action names, `None` returns, card-blind logic); after the fix, 2/4 valid.
**Not usable:** the Ollama server ran with a 4096-token context and silently truncated
prompts. Rerun with `OLLAMA_CONTEXT_LENGTH` ≥ 16384 (32768 recommended).

## 2026-10-22 · Tuning-budget check (Leduc, hand-written programs)

`scripts/budget_check.py`: CMA-ES 10 seeds / CEM 5 seeds × 5000 evals.

| Program | Median @1000 | @2000 | @5000 | Best seed |
|---|---|---|---|---|
| soft_threshold (7 params) | 0.396 | 0.396 | 0.396 | 0.389 |
| equity_rich (15 params) | 0.319 | 0.290 | 0.286 | 0.226 |

(Raw values.) Small programs plateau for structural reasons; ~15+ params need ≥ 3000 evals
→ default E1 budget raised to 3000.

## 2026-10-22 · Phase 0 exit criteria (commit `e473967`)

All passed: evaluator matches OpenSpiel to 1e-9; Kuhn equilibrium-family program tunes to
≈1e-13 and recovers the textbook equilibrium (α, 3α, α + 1/3, 1/3, 1/3); deterministic Kuhn
program floor 1/6 found exactly; Leduc 1000-eval run 14–19 s; reproducible per seed.

## API spend to date (Anthropic)

≈ $2.07 of $5: Haiku/Sonnet/Opus E1 $0.72, Phase 2 pilots ≈ $0.19, 8-start run $1.16.
