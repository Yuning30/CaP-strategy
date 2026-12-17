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

## 2026-12-03 UTC · 25-round Leduc refinement with Codex GPT-6.2 Sol

Extended the same eight starts with `--rounds 25 --patience 25`, using
GPT-6.2 Sol at low reasoning effort through Codex CLI and the same prompt
requiring explicit rules and prohibiting strategy tables and embedded solvers.
Each candidate used two CMA-ES seeds at 3,000 evaluations per seed. The run
reused 48 cached responses. All 47 previously valid start and revision records
reproduced their source, tuned parameters, score, and acceptance exactly.
The request that timed out in the five-round run succeeded on replay.

All eight chains reached round 25. All 200 revisions were valid and compliant,
37 were accepted, and six chains improved on their round-five strategies.
The run took 76 minutes, with 210 Codex calls (162 uncached, zero call errors)
and 416 tuning runs (1,248,000 evaluations). The implementation remained stable
at `4e36a01f0eaf67d3ffb46882f68d2461d2fa0e7bba477ee1db5312eaf2def7cd`
on base commit `fa9c6ad`. The full regression suite passed 529 tests.

| Round | Median exploitability before CMA-ES | Median candidate after CMA-ES | Median retained strategy | Median paired reduction from tuning |
|---|---|---|---|---|
| 0 | 0.332245 | 0.101256 | 0.101256 | 69.0% |
| 5 | 0.235130 | 0.072616 | 0.056874 | 65.6% |
| 10 | 0.144523 | 0.072664 | 0.055968 | 42.7% |
| 15 | 0.117980 | 0.069024 | 0.050989 | 32.5% |
| 20 | 0.102484 | 0.078262 | 0.050989 | 19.2% |
| 25 | 0.099156 | 0.072031 | 0.050989 | 11.4% |

The median retained score improved 10.3% after round five and stayed flat
from round 14 through 25. Against the same frozen 1,000-iteration CFR+ average
policy, the median seat-averaged payoff improved from −0.073838 chips per
hand for the tuned starts to −0.029420 for the finalists. Start 002, round 20,
had the lowest exploitability (0.043926 normalized, 0.104262 chips per hand)
and earned −0.013878 chips per hand against CFR+. Its explicit opponent-range
updates and betting rules span 366 lines and use 68 tunable parameters.

Published evidence includes the [per-round CMA-ES results](experiment-results/leduc-codex-25/cmaes_by_round.json),
the [refinement and tuning chart](experiment-results/leduc-codex-25/leduc_refinement_and_cmaes_by_round.png),
the [CFR+ matchups for all eight starts](experiment-results/leduc-codex-25/cfr_comparison.json),
and the [run provenance](experiment-results/leduc-codex-25/provenance.json).
The run used local Codex CLI and round-control changes on top of the recorded
base commit. The program paths in the CFR+ results refer to the lab run.
The [JUnit report](experiment-results/leduc-codex-25/pytest.xml) records a
full-suite rerun with the same implementation and dependency fingerprints.
All 529 tests passed, with one existing Python multiprocessing warning.

`results/codex_leduc_readable_pipeline/leduc_r25.cobtm0us/` contains the exact
config, prompt, execution manifest, runner report, programs, `cfr_comparison.json`,
`cmaes_by_round.json`, and `leduc_refinement_and_cmaes_by_round.png`.

## 2026-12-03 UTC · Multi-start Leduc pipeline with Codex GPT-6.2 Sol

Ran `scripts/run_experiment.py` with the `codex_cli` backend, ChatGPT login,
GPT-6.2 Sol at low reasoning effort, and the tested interpretability block
on both generation and revision prompts. The block requires readable rules
and prohibits lookup tables and embedded solvers. Configuration:
`configs/exp_codex_leduc_readable.yaml`; exact executed config and prompt saved
with the run. Base commit `fa9c6ad`, stable implementation
`e6bd680eaba9d477ac8dabfacb1fdbd5556c705236eddb218e778c1ea9bfa630`.

The Leduc `full` arm ran eight starts and five best-response-leak revision
rounds per start, with two 3,000-evaluation CMA-ES seeds per valid candidate.
All eight starts passed on their first attempt. Of 40 revision rounds, 39
were valid, 39 were compliant, and 17 were accepted. One fifth-round CLI
request timed out. All eight chains completed and improved on their tuned
starting policies. The run made 49 Codex calls and completed
94 tuning runs (282,000 evaluations)
in 19.0 minutes.

| Stage | Median normalized exploitability | Median payoff vs. fixed CFR+, chips per hand |
|---|---:|---:|
| Generated starts | 0.332245 | -0.101051 |
| After initial tuning | 0.101256 | -0.073838 |
| After outer loop | 0.056874 | -0.038204 |

Payoffs are exact expectations with seats weighted equally against the frozen
1,000-iteration OpenSpiel CFR+ average policy. The strongest finalist was
start 007, round 2,
with normalized exploitability 0.049565 and
-0.037261 chips per hand against CFR+.
It uses explicit rules for card removal, opponent ranges, and pot odds.
A scan of the saved sources found no large fixed strategy literals or
solver-like functions. The full regression suite passed 527 tests.

Artifacts: `results/codex_leduc_readable_pipeline/leduc.jgar7uu1/` contains the runner report, sources,
call logs, config, execution fingerprints, and `cfr_comparison.json`.

## 2026-12-03 UTC · Parameter tuning for the readable GPT-6.2 Sol Leduc program

The readable GPT-6.2 Sol source was held fixed while CMA-ES tuned its 24
parameters. This matches Haiku E1: seeds 0–4, 3,000 evaluations per seed,
`n_jobs: 1`, and a 0.05 repair threshold. All 15,000 evaluations completed
in 29.3 s across five processes on the lab host.
Current implementation `ebed503723916931fdbb2cd41803a1423a5e8fecdce9ca017d7527200fc55e8d`
and dependency versions matched the generation and Haiku E1 records.

| Program | Initial normalized exploitability | Best tuned | Median tuned | Initial vs. CFR+ | Tuned vs. CFR+ |
|---|---:|---:|---:|---:|---:|
| GPT-6.2 Sol readable sample | 0.26714260 | 0.08624658 | 0.08677244 | -0.12617182 | -0.06363463 |
| Haiku best of 20, sample 018 | 0.24136984 | 0.10209011 | 0.11350163 | -0.18035474 | -0.06430080 |

CFR+ payoff is net chips per hand averaged over both seats against the same
frozen 1,000-iteration average policy. The readable program reduced its
exploitability by 67.7%. All five seeds
beat the saved Haiku best on exploitability. Seed 3 did best, with
15.5% lower exploitability
than Haiku sample 018. Both tuned policies needed zero repairs and lost
about 0.064 chips per hand to the fixed CFR+ opponent.

Artifacts: `results/codex_cli_gpt62sol_leduc_readable.rew66b9y/tuning_e1.isb8b3y1/` contains the execution record, all
five full evaluation histories and `comparison.json`.

## 2026-12-03 UTC · GPT-6.2 Sol Leduc with an interpretability requirement

One Leduc sample with GPT-6.2 Sol at low reasoning effort, Codex CLI 0.173.0,
and base commit `fa9c6ad`. The `e1-v2` prompt gained an experimental requirement
for explicit, reusable rules with named parameters. It prohibited encoded or
per-decision strategy tables, embedded solver outputs, and equilibrium
solving to construct or play the policy. Game rules, file-format example, and
exploitability objective were unchanged. The CFR+ opponent was byte-identical
to the one used in the prior two samples, and the implementation and numerical
dependencies matched `ebed503723916931fdbb2cd41803a1423a5e8fecdce9ca017d7527200fc55e8d`.

The program passed the audit on attempt 1 with zero repairs across all six
parameter settings. Generation took 61.0 s, and evaluation plus audit took
1.03 s. It uses 24 named parameters and no strategy table.
The code estimates possible opponent ranks from both betting rounds, computes
showdown equity, and compares it with the cost of calling. Its raw
exploitability was 0.634093 chips per hand. Against the fixed CFR+ opponent,
it earned -0.208626 in seat 0 and -0.043718 in seat 1.

| Sample | Params | Normalized exploitability | vs. CFR+ chips per hand, seat mean |
|---|---:|---:|---:|
| Original prompt, first sample | 142 | 0.00000430 | +0.00005128 |
| Original prompt, second sample | 4 | 0.00042359 | +0.00005135 |
| Interpretability requirement | 24 | 0.26714260 | -0.12617182 |

All programs were scored at their generated parameter settings. The format
constraint yielded explicit rules in this sample, with higher exploitability
than the two table-based samples. This is a comparison of three individual
generations.

Artifacts: `results/codex_cli_gpt62sol_leduc_readable.rew66b9y/` contains the exact prompt, source,
audit, frozen opponent policy, and `comparison.json`.

## 2026-12-03 UTC · Second GPT-6.2 Sol Leduc sample

A fresh GPT-6.2 Sol request at low reasoning effort with Codex CLI 0.173.0,
base commit `fa9c6ad`, and stable implementation
`ebed503723916931fdbb2cd41803a1423a5e8fecdce9ca017d7527200fc55e8d`.
The `e1-v2` prompt and fixed 1,000-iteration CFR+ opponent were byte-identical
to the first run. Each GPT program was evaluated at its generated parameters.
Both passed the contract audit on attempt 1 with zero repairs. The second
program took 80.6 s to generate and 0.36 s for initial evaluation
and audit.

| Sample | Params | Raw exploitability | Normalized exploitability | vs. CFR+ seat 0 | vs. CFR+ seat 1 | Seat mean |
|---|---:|---:|---:|---:|---:|---:|
| First | 142 | 0.00001020 | 0.00000430 | -0.08555035 | +0.08565291 | +0.00005128 |
| Second | 4 | 0.00100544 | 0.00042359 | -0.08555015 | +0.08565284 | +0.00005135 |

The second program stores 288 decision entries as base-36 strings, with
four multipliers for raise and fold probabilities across the two betting
rounds. It is another table-based policy despite exposing fewer parameters.
The two samples had nearly identical seat-averaged payoffs against the frozen
reference and different exact exploitability against their tailored best
responses. These are two individual generations.

Artifacts: `results/codex_cli_gpt62sol_leduc.1i_ba7nk/` contains prompts,
generation logs, source, audit, frozen opponent policy and `comparison.json`.

## 2026-12-03 UTC · GPT-6.2 Sol Leduc generation and CFR+ matchup

One Leduc sample via Codex CLI 0.173.0, signed in with ChatGPT, using
`gpt-6.2-sol` at low reasoning effort. The `e1-v2` prompt was byte-identical to
that used in the previous GPT-6.1 Sol run. Base commit `fa9c6ad`, stable
implementation `ebed503723916931fdbb2cd41803a1423a5e8fecdce9ca017d7527200fc55e8d`.
Codex returned the program on attempt 1 in 182.6 s. It passed validation and
compliance at init and five sampled settings with zero repairs. The combined
initial evaluation and audit took 2.36 s. GPT programs use their generated
parameter values. Haiku sample 018 uses its saved best tuned parameters.

**Fixed opponent:** OpenSpiel's average CFR+ policy after 1,000 iterations,
with normalized exploitability 0.00010834. Matchup payoffs are exact expected
net chips per hand for the program, with both seats weighted equally.

| Program | Contract audit | Normalized exploitability | vs. CFR+ seat 0 | vs. CFR+ seat 1 | Seat mean |
|---|---|---:|---:|---:|---:|
| GPT-6.2 Sol original | valid and compliant | 0.00000430 | -0.08555035 | +0.08565291 | +0.00005128 |
| GPT-6.1 Sol original | 120 s audit timeout | 0.08843397 | -0.13944659 | +0.05117721 | -0.04413469 |
| GPT-6.1 Sol speed retry | valid and compliant | 0.58835608 | -0.17862928 | -0.00285670 | -0.09074299 |
| Haiku tuned sample 018 | valid and compliant | 0.10209011 | -0.17573079 | +0.04712918 | -0.06430080 |

GPT-6.2 Sol's raw exploitability was 0.00001020 chips per hand, also verified
by OpenSpiel's independent best-response calculation. Its 240-line policy
uses 142 tunable probabilities and looks up actions by cards and betting
history. The source describes its table as a CFR+ average strategy. The CLI
log records no solver tool calls that establish the origin of the table.
This is a one-sample result for a table representation. The earlier GPT-6.1
Sol samples were generated with CLI 0.168.0.

Artifacts: `results/codex_cli_gpt62sol_leduc.3iru2ni7/` holds the exact prompt,
generation logs, source, audit, frozen CFR+ policy and `cfr_comparison.json`.

## 2026-10-23 UTC · Haiku E1 complete: GO; pause requested before Task 3

**GO:** the median per-program relative parameter gap exceeds 30% in two of
three games (Leduc and Goofspiel), satisfying the registered Task 2 rule.
Model `claude-haiku-5-5`, adaptive thinking/high effort; 20 planned programs per
game, CMA-ES budget 3000, seeds 0–4, no structural revisions. Commit
`817ab1cc1bd775c2d1134115827698132fd1a92e` with validated worktree implementation
`ebed503723916931fdbb2cd41803a1423a5e8fecdce9ca017d7527200fc55e8d`.
Runtime configuration: `results/task2_claude/e1.yaml`; recovery configuration:
`results/task2_claude/recovery.yaml`.

| Game | Valid / planned | Median initial normalized exploitability | Median best tuned normalized exploitability | Median relative parameter gap |
|---|---:|---:|---:|---:|
| Leduc | 20 / 20 | 0.282793 | 0.124580 | **57.7999%** |
| Liar's Dice | 19 / 20 | 0.717118 | 0.505773 | **25.3247%** |
| Goofspiel | 20 / 20 | 1.058506 | 0.676105 | **35.5748%** |

Each program contributes its best result across five seeds. The last column
is the median of `(initial - best) / initial` over valid programs, not a ratio
of the table's aggregate medians. All 59 valid programs were compliant and
completed five successful tuning seeds: **295 runs / 885,000 evaluations**.
The one invalid Liar's Dice sample (006) exhausted its output allowance with
no text; it remains in the planned validity denominator and was not replaced.
Invalid samples have no invented tuning result or gap value.

Six unanswered Goofspiel HTTP 429 slots (010–015) were recovered with identical
prompts, indices and scientific settings, one API request at a time. All six
were valid and completed their five seeds. The original report is preserved;
the derived report replaces only those six rows, preserving all other 54 rows.
Original/recovery execution fingerprints and dependencies remained stable and
match current code. The original runner retained aggregate seed counts and
unique completion logs, not full per-seed numeric histories; recovery includes
all 30 actual seed summaries. No original histories were reconstructed.

New Haiku API spend was **$0.2182427** ($0.2056383 original + $0.0126044 recovery),
with 68 response records, 66 uncached. Including the earlier $0.0090607 smoke,
the Haiku total is $0.2273034. The separate, user-stopped Sonnet attempt is
excluded. Overlapping original/recovery stages took **1841.31 seconds
(30.69 minutes)** from first launch to final completion.

Final outputs: `results/task2_claude/recovered_e1/report.md` and `report.json`.
Raw outputs remain in `results/task2_claude/e1/` and `recovery/`.
Independent final audit: **VERIFIED**, with 874/874 consistency checks passing
in `results/task2_claude/e1_independent_review.json`. It recomputed the gaps and
decision without using the production decision helper and checked the merged
report against the original rows, recovery summaries, sources and execution
records. These are artifact consistency checks, separate from the earlier
525-test implementation suite.
Conclusion: black-box tuning substantially improves the generated programs;
the remaining tuned exploitability motivates testing structural revision.
The user requested a pause after E1. **Do not start Task 3 or another experiment
until the user resumes.** No Task 3 panel or prepared execution was created;
only a data-only Haiku profile and cost preview had been saved before the pause
request. Sonnet remains prohibited.

## 2026-10-23 UTC · Haiku full E1 started with independent program workers

The optional Sonnet subset started at 01:12:27 UTC, then was **stopped on the
user's explicit instruction not to use Sonnet**. Its verified process group is
inactive. Three completed calls recorded $0.134296; an interrupted request's
final billing is not known from the local log. No complete five-seed program
result was retained, and this partial run supports no scientific conclusion.
Raw partial outputs remain under `results/task2_claude/sonnet_e1/`, with stop
evidence in `results/task2_claude/sonnet_stop.json`. Do not resume Sonnet.
Haiku E1 and its Goofspiel recovery continued unaffected.

Interim update: all 20 Leduc programs are valid and all 100 scheduled tuning
seeds finished. The median per-program relative parameter gap is approximately
**57.8%**, calculated from exact initial values and four-decimal tuning logs.
The conservative rounding-only range is 57.780%–57.817%; this is not a sampling
confidence interval. Full-precision results await the terminal report. Evidence:
`results/task2_claude/leduc_interim_summary.json`.

Six Goofspiel requests (original indices 10–15) exhausted SDK retries on HTTP
429 without a model response (`attempts=0`, no code or billed response). Those
exact slots began a separate recovery run at **01:08:04 UTC**, with one API
request at a time and unchanged scientific settings. Its shared spend threshold
is $0.25; the six-slot preview estimated $0.0684 with all contract retries.
Recovery artifacts are in `results/task2_claude/recovery/`.
The raw run stays intact; a derived report will
combine its unchanged rows with the recovered slots. Liar's Dice sample 6 did
receive a billed no-text response at the token limit and remains a generation
failure. The final E1 decision is pending the other games and transport recovery.

Full E1 started at **00:51:21 UTC** using current repository implementation
`ebed503723916931fdbb2cd41803a1423a5e8fecdce9ca017d7527200fc55e8d`.
The protocol remains 20 starts each for Leduc, Liar's Dice and Goofspiel,
CMA-ES budget 3000, seeds 0–4, zero revision rounds. This is a running study,
not a go/no-go result.

At the user's request, `pipeline: true` uses one spawn pool with 60 program
workers. Each worker generates, audits and saves its final program, then tunes
its five seeds sequentially. A shared semaphore allows eight API calls at once;
the client also shares its spending counter. Audits retain SIGALRM protection on
each child's main thread. The generation prompts, retries, sample indices and
cache keys are unchanged. Early tuning results are already visible while other
programs are still being generated.

Validation: **525 tests passed in 163.00 s**, with the existing fork warning in
the older outer-loop test. A real-process test held one localhost API reply until
another program finished all tuning seeds, proving overlap. A separate test
matched every retained numeric result between serial and spawned execution.
The cached Haiku smoke also matched the original two programs' tuned parameters
and scores exactly in 24.91 s, with two cache hits and **$0 new API spend**.
Source and dependency hashes stayed stable during these checks. Evidence:
`results/task2_claude/validation/pytest_final.json` and
`results/task2_claude/smoke_pipeline_review.json`.

The user relaxed the penny-exact combined budget requirement. The full run uses
the ordinary **$1.50 accounted-spend threshold**; the earlier smoke's $0.0090607
is reported separately. The fresh preview found 58 uncached initial requests,
at most 174 with contract retries: about $0.22 without retries or $0.66 at the
usual token estimate with all retries. In-flight requests can cross the threshold.
The first new calls returned the verified Haiku model with known costs and no
request errors. Runtime config, logs, job state and implementation hashes are in
`results/task2_claude/`; the eventual report is `e1/report.json`.

## 2026-10-23 UTC · Haiku API smoke passed; generation/tuning overlap requested

The supplied account can access `claude-haiku-5-5`. The two-program Leduc
smoke completed in 65.16 s on implementation
`a0df40b87d94e60753688311d4aa7bc11cbb30241fb9624515637e6c798a7a00`,
with stable code/dependency hashes. Both programs were valid and compliant on
their first attempt and completed CMA-ES with 3000 evaluations, seed 0.
Normalized exploitability went from 0.31693 to 0.12608 and from 0.25593 to
0.12528. This two-program, one-game check cannot establish the E1 go/no-go.

Both paid responses returned the verified model ID and known prices. Their
combined cost was **$0.0090607**, leaving **$1.4909393** of the planned $1.50
smoke-plus-E1 threshold. Raw report, call log and execution hashes are under
`results/task2_claude/`; the smoke report is `smoke/report.json`.

The new Haiku programs contain 63 and 86 lines, compared with a median of
137 lines for the 20 saved Qwen Leduc programs. Haiku's reported output usage
was 6855 and 10088 tokens, including adaptive-thinking accounting; visible
replies contained only 3224 and 3731 characters. Separate thinking usage was
not retained. These are two fresh samples, not a recovery of the unavailable
historical Haiku outputs. Details:
`results/goal_audits/haiku_reply_diagnostics.json`.

Before full E1 launched, the user requested overlapping generation and tuning.
The batch runner had left tuning idle until all games finished generation.
The requested change submits each finalized, audited program for tuning while
later API requests continue. It will be checked offline and the smoke rerun
from the existing response cache on the new implementation before full E1.

## 2026-10-23 UTC · Qwen stopped; Claude E1 prepared

The user requested stopping Qwen experiments and switching to the Claude API.
The current-code E1 worker/supervisor and the recorded Qwen server/sampler were
stopped and verified inactive. Evidence:
`results/goal_audits/qwen_stop_for_claude.json`. The Qwen E1 study is
**user-stopped and incomplete**; partial outputs and caches are retained, with
no full-study go/no-go decision. No real-model memory, targeted, annealing or
population comparison has completed.

`configs/task2_haiku_e1.yaml` prepares Haiku E1 on Leduc, Liar's Dice and
Goofspiel: 20 starts per game, CMA-ES 3000 evaluations × seeds 0–4, no outer
rounds, eight API threads and 127 tuning workers. Run the existing two-program
Leduc smoke first with a $0.25 stage threshold. The **$1.50 combined threshold
includes smoke**: retain one `CachedClient` spend counter, or subtract actual
smoke spend from the subsequent CLI cap. Requests already in flight can
overshoot the threshold. Both stages share exact client/generation settings
and `results/llm_cache`; the first two Leduc request keys match.

Both credential-free CLI previews exited successfully with network access
blocked; no API or model call was made. Full E1 previews 60 initial requests,
at most 180 with contract retries. At the runner's 3K-input/7K-output assumption,
the estimate is $0.23 without retries or $0.68 with all retries. Preparation
evidence and the staged launch plan are in
`results/task2_claude/preparation/summary.json`.

Official documentation checked on 2026-10-23 UTC confirms `claude-haiku-5-5`
and adaptive thinking, with $0.10 input/$0.50 output per million tokens for
prompts at most 100K tokens; above that threshold the rates are $0.50/$2.50.
Sources: [model overview](https://platform.claude.com/docs/en/models/overview)
and [pricing](https://platform.claude.com/docs/en/about-claude/pricing).
The user has now provisioned credentials privately; the root agent verified
the key file is nonempty and mode 0600. **Launch remains pending authenticated
account model access and known cost accounting for the actual returned model
ID.** The existing client
uses an exact model-ID price lookup; an unknown response cost must stop the
launch sequence. Config preparation changes no prompt, parser or source code.

## 2026-10-22 · Population mixture feasibility probe (preparation for Task 3.4)

This is an exact numerical check of the proposed population representation,
not a population algorithm comparison or keep/drop decision. The E1
implementation, then running, was unchanged: fingerprint
`a0df40b87d94e60753688311d4aa7bc11cbb30241fb9624515637e6c798a7a00`.
Each game's existing `soft_threshold.py` supplies two components, with every
parameter at 20% and 80% of its declared interval. Player 0 chooses a component
at the root with weights `[0.35, 0.65]`; player 1 uses `[0.60, 0.40]`.

At each information state, the equivalent action probabilities weight each
component by its prior probability multiplied by its own-action reach to that
state, then normalize. The resulting expected payoff agrees with the weighted
matrix of component-pair payoffs. Averaging local action probabilities directly
does not preserve the root-sampled strategy:

| Game | Correct mixture payoff error | Naive action-average payoff error |
|---|---:|---:|
| Kuhn | 4.2e-17 | 0.0317703 |
| Leduc | 2.2e-16 | 0.3271359 |
| Liar's Dice | 0 | 0.0293360 |
| Goofspiel | 2.8e-17 | 0.0052467 |

Errors are absolute raw payoff differences for these fixed policies. On each
game the mixture exploitability also matched the independent OpenSpiel oracle
exactly; the two-player matrix-game LPs had zero measured primal/dual residual.
Equal observations yielded identical mixture actions in this probe. These
examples do not replace future tests of pure/off-path components, numerical
stability, abstraction invariance and population-loop accounting. Keep separate
row and column meta-strategy weights; a single shared weight vector is not
generally the saddle point. Evidence and exact inputs:
`results/goal_audits/population_feasibility.json`. No LLM calls or source copies.

## 2026-10-22 · Current-code policy; snapshot workflow retired

**All earlier entries below are historical evidence from older implementations;
they require current-code reruns before supporting a new design decision.** Their
measurements are retained, but they do not establish current-code performance or
model robustness. The original Task 2 E1 run is marked **outdated** and was
superseded by a current-code run, which was subsequently user-stopped and is
incomplete. Current status is recorded in `results/roadmap_status.json`.

At the user's direction, new comparisons always execute the current repository
code. Saved study inputs consist of the protocol, model profile, starting strategy
programs and configuration. Code hashes and dependency versions record what ran;
repository source copies are no longer created. The current-code workflow is
documented in `docs/DECISION_EXPERIMENTS.md`.

Removed all five repository copies: the Task 0 and Task 1 source archives,
`results/task1/baseline/source/`, `results/task2/source/`, and `results/task3/source/`.
Experiment outputs, generated strategy programs, caches, logs and source hash
manifests remain. The inventory and deletion hashes are recorded in
`results/goal_audits/source_cleanup.json`.

The old Task 3 continuation watcher was stopped before it launched a comparison.
Its snapshot execution script and redundant local configuration templates were
removed; its status and logs remain historical records. Task 3.1 waits for a
current-code E1 result and the registered eligibility checks.

Validation: **515 tests passed in 109.08 s**, with one existing Python fork
warning. An independent offline CLI study ran two distinct fake model profiles
on the same two Kuhn starts (two rounds, budget 20, one seed). Both runs were
complete and current with 2/2 paired starts; cross-model analysis returned
mixed/inconclusive, as expected for the fixture. The Haiku preview required no
credentials; execution without `--yes` and the unpriced generic endpoint were
refused before any API call. Evidence:
`results/design_runner_validation/20261022T235607Z/summary.json`.

After validation, the old E1 worker and its supervisor were stopped, and E1
restarted at **2026-10-23 00:00:06 UTC** using the current
`scripts/run_experiment.py`. Its implementation fingerprint is
`a0df40b87d94e60753688311d4aa7bc11cbb30241fb9624515637e6c798a7a00`.
The protocol and client settings are unchanged, and generation/audit/prompt/
contract/cache code hashes match the earlier run. Completed responses are reused
from the shared cache. That run and its model server were subsequently stopped
at the user's request, as recorded above. The restart preview found
35 uncached initial generation requests, at most 105 including retries, $0.00.
Current config, log and code/dependency evidence are under
`results/task2/current_code/`; stopped job state is `results/task2/job.json`.
The former job record is `results/task2/legacy_job.json`. Its partial outputs
remain in `results/task2/e1/`, labeled outdated. The incomplete current-code
Qwen run supplies no final go/no-go evidence; Claude E1 is now next.

## 2026-10-22 · Task 2 local E1 started; Task 3.1 protocol registered

**Status: stopped and superseded by the later, also user-stopped current-code run; no full-study result.** At that time the user requested starting
the remaining roadmap with a local Qwen preference. API credentials
were absent, so this was the local-model version of Task 2; it does not
substitute for a completed Haiku comparison.

- Base commit `817ab1c` plus validated Task 0/1 changes. Its former source copy
  has been removed; retained exact source hashes:
  `results/task2/source_manifest.json`. Runtime config:
  `results/task2/e1.yaml`. The original lab template is preserved at
  `results/task2/e1_config_lab_template.yaml`; the portable template is
  `configs/task2_qwen_e1.yaml`.
- `Qwen/Qwen3.5-27B-FP8`, revision
  `97f5941bf617e31c5e237364a8602ce3f03a551a`, vLLM 0.19.0, Marlin W8A16 on
  A100, context 32768, thinking off, two concurrent generation requests.
  GPU 0 was again the most empty device at launch. A vLLM numeric-device
  compatibility failure was fixed by verifying numeric CUDA selection
  against the physical UUID; that failed attempt sent no generation request.
  Exact serving evidence: `results/task2/local_server/`.
- **20 generation starts per game** for Leduc, Liar's Dice and Goofspiel,
  up to three contract-only attempts per start, generation limit 16000.
  Invalid starts stay in the denominator; there is no sampling until
  20 valid programs are obtained. Every valid start gets CMA-ES **3000
  evaluations × seeds 0–4**, retaining the best over those seeds.
  Outer tuning limit 127 workers, inner `n_jobs: 1`; no paid calls.
- The two earlier Leduc samples reuse the exact matching response cache;
  they are not discarded because one failed. Compatibility evidence:
  `results/task2/local_server/cache-compatibility.json`. Dry-run preview:
  58 uncached starting requests, at most 174 calls including retries, $0.00.
- Supervisor started at **2026-10-22 23:10:59 UTC**. Archived state:
  `results/task2/legacy_job.json`; console: `results/task2/e1.log`; original destination:
  `results/task2/e1/report.{md,json}`. Read-only status command:
  `uv run python scripts/roadmap_status.py`.
- Go/no-go remains the pre-registered median parameter-gap fraction ≥30%
  in at least two non-Kuhn games. Sample size and threshold are unchanged.

**Task 3.1, before observing the E1 result:** proceed only after a GO and
at least eight Leduc starts with complete, successful five-seed tuning.
Select the first eight eligible sample indices, never the eight best scores,
and save their exact source hashes and original indices. Use the same sources
in both runs, five rounds, budget 3000 and seeds 0–1; patience 6 allows all
five rounds. Baseline arms: `full`, `tune_score`; variant: `full` with
`revise_memory: 3`. The original local configuration templates were retired;
the replacement is `configs/designs/memory.yaml` together with
`configs/models/qwen27b_local.yaml`.
Both use `max_tokens_revise: 16000` deliberately: the default 32000 output
tokens plus a revision prompt cannot fit the current 32768-token server context.

The memory feature retains only valid, successfully tuned, rejected candidates,
with bounded structural diffs and measured scores. Defaults preserve old
prompts/cache keys; generation/retry feedback and strict acceptance are
unchanged. Comparison uses source-verified paired starts and a deterministic
10,000-resample percentile 95% bootstrap interval for the median paired
final-normalized difference (memory minus baseline). Automatic adoption
requires all eight pairs, no protocol exclusions, and the CI entirely below
zero. A CI containing zero is not evidence of equivalence; this protocol does
not automatically use the roadmap's alternative lower-cost adoption rule.
Acceptance from round 2, regression size, cost, and actual chain wall time
are secondary measurements. Later design comparisons, algorithm freezing,
headline results and extensions await the preceding empirical decisions.

Implementation validation: **418 tests passed in 82.69 s**, with the existing
Python 3.12 fork-from-multithreaded-process warning. After the final continuation
review added a baseline-completeness gate, **56 focused continuation, lease and
paired-analysis tests passed in 0.68 s**. An offline fake-client integration
(`results/task3/offline_smoke.yaml`, two starts, three rounds, budget 40,
one seed) produced **2/2 valid starts and 6/6 valid revisions**, eight fake
calls, $0.00, 4.77 s. Both chains rejected the repeated candidates and showed
memory `[1]` in round 2 and `[1, 2]` in round 3. This checks runner plumbing,
not strategy quality. Report: `results/task3/offline_smoke/fake/report.json`.

The former continuation used `scripts/continue_roadmap.py` and a Task 3 source
copy. Both are retired under the current-code policy above; hashes remain in
`results/task3/source_manifest.json`. It checked the baseline `full` and
`tune_score` chains for complete, source-matched evidence before launching the
variant. It writes `results/task3/memory/status.json` and `decision.json`, then
would stop after Task 3.1. Optional cleanup released only the recorded model-server
and sampler process identities, and only once E1 is inactive.
The detached watcher started at **2026-10-22 23:26:58 UTC** and was initially verified
alive in `waiting / task2`, without launching a Task 3 experiment. Launch
record: `results/task3/continuation_launch.json`; log:
`results/task3/continuation.log`. The frozen comparison CLI also matched both
offline-smoke starts with no exclusions (`results/task3/offline_comparison/`).
The watcher subsequently stopped without launching Task 3 or stopping the E1 server.

## 2026-10-22 · Task 1 exact evaluation and parallel CMA-ES

- Base commit `817ab1c` plus Task 0/1 working-tree changes. The former source
  archive was removed under the current-code policy; retained SHA-256 manifest:
  `results/task1/source_manifest.json`. Python 3.12.3, OpenSpiel 2.0.2,
  NumPy 2.5.4, cma 4.5.0; shared Linux server with 128 available logical CPUs.
  BLAS/OpenMP thread counts were set to 1. No Slurm is installed here.
- Fixed benchmark programs: `programs/<game>/soft_threshold.py` at their
  initial parameters, with the normal per-call timeout enabled. Baseline
  and optimized latencies are medians of 60 warm evaluations, excluding
  initialization and profiling. These are measurements on a shared server,
  not confidence intervals across repeated benchmark sessions.

| Game | Before (ms/eval) | After (ms/eval) | Speedup | New cold first evaluation (s) |
|---|---:|---:|---:|---:|
| Leduc | 42.800 | 5.705 | 7.50× | 0.178 |
| Liar's Dice | 273.172 | 78.163 | 3.49× | 1.266 |
| Goofspiel | 151.036 | 32.649 | 4.63× | 0.954 |

All three initial raw exploitability values matched the baseline exactly:
1.4048315112878242, 0.457709771931061, and 0.8203306908828581, respectively.
Independent tests compare vectorized values with fresh OpenSpiel best
responses on all four games, including random, sparse and nearly pure
policies, with an absolute tolerance of `1e-9`.

Baseline cProfile artifacts are in `results/task1/baseline/`; because native
best-response frames were missing from its output, explicit wall timers
also measured the stages (`stages.json`, 30 evaluations, instrumentation
included):

| Game | Policy + timeout (ms) | Observation copy + output conversion (ms) | Table fill + instrumentation (ms) | OpenSpiel best response (ms) |
|---|---:|---:|---:|---:|
| Leduc | 8.05 | 4.58 | 1.89 | 33.10 |
| Liar's Dice | 52.86 | 23.73 | 12.12 | 189.25 |
| Goofspiel | 20.44 | 12.04 | 4.79 | 129.53 |

The evaluator now shares the existing vectorized leak-report solver and
broadcasts one policy call per distinct observation (Leduc: 936 → 288;
the other two games have no duplicate observations). OpenSpiel remains the
independent oracle and fallback for unsupported tree layouts. Repairs are
still counted per infostate, and diagnosis retains its original visit order.
A direct policy microbenchmark measured roughly 6–7 μs of timeout overhead
per call; the existing SIGALRM wrapper was retained.

**1,000-evaluation CMA-ES throughput**, seed 0, default population, including
pool startup and each worker's cold game initialization. Cells show eval/s
and total seconds:

| Game | `n_jobs=1` | `n_jobs=4` | `n_jobs=16` | `n_jobs=128` (all available CPUs) |
|---|---:|---:|---:|---:|
| Leduc | 155.98 (6.41 s) | 212.52 (4.71 s) | 259.76 (3.85 s) | 247.21 (4.05 s) |
| Liar's Dice | 11.94 (83.75 s) | 32.30 (30.96 s) | 62.03 (16.12 s) | 69.48 (14.39 s) |
| Goofspiel | 27.72 (36.08 s) | 73.49 (13.61 s) | 102.83 (9.72 s) | 74.21 (13.47 s) |

The persistent spawn pool is capped at the initial population: nine workers
for these Leduc/Dice programs and eight for Goofspiel. Thus the 16/all requests
use the same effective pool sizes; their timing differences do not establish
a scaling trend. For larger experiment batches, outer workers distribute
independent programs/seeds across the remaining cores. Defaults respect CPU
affinity and divide by requested inner workers; explicit settings are retained.

Every parallel run used exactly 1,000 evaluations and had the **same complete
ordered history hash as serial**, including all proposed parameters and
objective values. `n_jobs` defaults to 1. Dedicated tests cover partial
generations, first evaluation at x0, fixed/one-dimensional searches,
restarts, ties, non-finite objectives, source loading in spawned workers,
and legacy generation concurrency.

Command: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 uv run python scripts/bench_eval.py --repeats 60 --budget 1000 --jobs 1 4 16 all --profile results/task1/profiles --out results/task1/bench_eval.json`.
Raw measurements and history hashes: `results/task1/bench_eval.json`;
console output: `results/task1/bench_eval.log`. Full-suite validation:
**331 tests passed in 83.38 s**, with the same existing Python 3.12
fork-from-multithreaded-process warning seen in the baseline. Transcript:
`results/task1/pytest-integrated.log`.
An offline nested-pool integration run (`results/task1/nested_smoke.yaml`)
used two outer workers, `n_jobs: 2`, two starts, one revision round, three
arms, budget 40 and one seed. **2/2 starts and 6/6 revisions were valid**;
eight fake calls, $0.00, 25.88 s. It completed tuning, revisions, report
and plot creation: `results/task1/nested_smoke/report.md`. This small run
checks process integration only.

Conclusion: the ≥3× evaluation target is met for both larger games, and
parallel tuning reproduces serial results. These are performance results;
the 1,000-evaluation benchmark is not evidence of strategy convergence.

## 2026-10-22 · Task 0 lab-server setup and local Qwen smoke

- Base commit `817ab1c` plus the Task 0 working-tree changes; Linux x86_64,
  Python 3.12.3, OpenSpiel 2.0.2. Environment evidence:
  `results/task0/environment.json`.
  The former source/config archive was removed under the current-code policy;
  SHA-256 file hashes remain in `results/task0/source_manifest.json`.
- `uv sync` succeeded. Baseline: **272 tests passed in 111.25 s**; one Python 3.12
  warning about forking from a multithreaded process. Baseline test collection
  preceded the concurrent client edits. The integrated suite then passed
  **295 tests in 93.39 s**, with the same warning.
  Transcript: `results/task0/pytest-baseline.log`.
  Integrated transcript: `results/task0/pytest-integrated.log`.
- Offline integration smoke: `configs/exp_fake.yaml` with isolated output/cache
  paths under `results/task0/`; 2 starts, 2 rounds, budget 60, 2 seeds, arms
  `full`, `tune_score`, `best_of_n`. **2/2 starts and 12/12 revisions valid**;
  14 uncached fake calls, $0.00, 27.71 s. Report:
  `results/task0/fake_smoke/report.md`; exact executed config:
  `results/task0/fake_smoke.yaml`. This verifies the pipeline only; its
  small tuning budget is not evidence of convergence.
- Added generic `openai_compat` factory support and explicit context-limit
  errors. New local-server setup records exact model revision, quantization,
  vLLM/package versions, command and GPU evidence in each generated smoke config.
- User selected **local Qwen 27B first**, sharing remaining memory on the GPU
  with the most free RAM. Served `Qwen/Qwen3.5-27B-FP8`, revision
  `97f5941bf617e31c5e237364a8602ce3f03a551a`, with vLLM 0.19.0,
  FP8 block-128 weights through Marlin W8A16 on A100, BF16 activations,
  context 32768, two concurrent sequences, thinking disabled. GPU 0 had
  51180 MiB free before launch; the 0.45 memory fraction was an allocation
  target, not a hard limit. Observed engine peak was **35622 MiB (34.79 GiB)**.
  Other workloads changed during the run: total GPU free memory ranged from
  5428 to 18320 MiB over 58 samples. Our server was stopped after the smoke;
  GPU free memory then rose to 53946 MiB. Evidence:
  `results/task0/local/{provenance,readiness,memory-summary}.json`; setup:
  `docs/LOCAL_MODELS.md`.
- Live local E1: `results/task0/local/smoke.yaml`, 2 Leduc starts, rounds 0,
  CMA-ES budget 3000, one seed (0), up to three contract-only generation
  attempts per start. **1/2 valid and compliant**, both used three attempts;
  six uncached LLM calls, **$0.00 API spend**, **530.12 s** end to end after
  server readiness (download/compilation excluded). The valid 14-parameter
  program improved normalized exploitability **0.342201 → 0.145535**,
  a **57.47%** parameter-gap fraction. Report:
  `results/task0/local/experiment/report.md` and `report.json`.
- The invalid program selected `check` when player 0 faced a bet: independent
  diagnosis reproduced **312/936 = 33.33%** repaired infostates, with no
  exceptions. OpenSpiel legal actions agree with the adapter; responses
  ended normally within the configured context. This is a generated-policy
  failure, and the sample was not manually repaired. Conclusion: the local
  serving and E1 pipeline work; two starts and one game are insufficient
  to estimate model quality or make the E1 go/no-go decision.
  The final value is worse than the recorded Haiku Leduc medians of about
  0.12–0.13. The 57.47% is improvement within this Qwen program, not an
  advantage over Haiku; the different starts, budgets and seed counts do
  not constitute a paired model comparison.
- Haiku was deferred at that stage, when API credentials were absent.
  `configs/task0_haiku_smoke.yaml` was prepared (2 Leduc starts,
  budget 3000, 1 seed, $0.25 cap). Its dry run succeeded; **no paid call ran**.

The local part of Task 0 is complete. Following the later user switch to
Claude, the original roadmap's Haiku smoke is next, pending the account/model
accounting checks recorded above. Task 1 is complete.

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
