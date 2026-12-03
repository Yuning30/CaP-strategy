# Repeatable decision experiments

Each design comparison has a scientific protocol and a separate model profile.
The protocol fixes the starting-program panel, tuning budget and seeds, revision
rounds, and the baseline/variant algorithm settings. Changing the profile runs
the same comparison with another model or endpoint.

The current Qwen study remains a model-specific experiment. Preparing this
workflow does not establish that its decisions generalize to Haiku or another
model, and it does not launch a paid run.

## Run the same comparison with another model

Use one saved panel for every model. For the current roadmap this is
`results/task3/memory/starts`, created only after E1 passes its prerequisites.
It contains the same eight selected programs for every comparison; the runner
copies and hashes their exact source bytes instead of asking each model for
new starting programs.

Prepare a Haiku run and inspect its cost preview:

```bash
uv run python scripts/run_design_comparison.py \
  --protocol configs/designs/memory.yaml \
  --model-config configs/models/haiku.yaml \
  --starts-dir results/task3/memory/starts \
  --out results/designs/memory/haiku --dry-run
```

Preparation needs no API credentials or model calls. After checking the saved
configuration and making `ANTHROPIC_API_KEY` available through the environment:

```bash
uv run python scripts/run_design_comparison.py \
  --run results/designs/memory/haiku --yes
```

For Qwen, use `configs/models/qwen27b_local.yaml` and a separate output directory.
The local model server must be running with the settings recorded in its profile.
Pass `--cache-dir results/llm_cache_vllm` during preparation to reuse the current
local response cache. Free runs do not need `--yes`.

For another API, copy `configs/models/openai_compatible.example.yaml` and set
its model ID, endpoint, API-key environment-variable name, and current input and
output token prices. The example is deliberately incomplete. Credentials belong
only in the environment. Paid generic endpoints need a finite positive spend cap and
explicit token prices so missing provider cost fields cannot silently count as
free calls. Both arms share one spend counter; calls already in flight can
overshoot its threshold. Cached responses retain their original recorded costs
and incur no new spend.

## What is fixed and what can differ

| Fixed across models in one comparison | Recorded separately for each model |
|---|---|
| Exact starting sources and their indices | Model ID, family and known size |
| Tuning seeds, budget and optimizer | Endpoint and serving revision |
| Number of rounds and stopping rule | Sampling and thinking settings |
| Baseline/variant flags and comparison arms | Output limits and request concurrency |
| Algorithm and prompt implementation | Token prices and measured usage |

Request settings are identical between a model's baseline and variant. Profiles
may use different output limits when required by their serving context: the
local Qwen profile uses 16000 revision output tokens, while the Haiku profile
retains the repository's 32000-token revision limit. These differences remain
visible in the results; they are part of the tested model configuration.

`configs/designs/memory.yaml` compares `revise_memory: 0` against `3`.
`configs/designs/targeted.yaml` compares full revisions against a minimal edit
to one globally ranked leak. The targeted protocol's upstream memory choice
must be fixed before comparing models. Use the same protocol file for all
profiles; changing it produces a different protocol identity.

Targeted mode is supported by the tuned `full` arm. If no target leak is
available, that round records an unsuccessful attempt with no model call. It
does not switch to an unrestricted rewrite. The default `edit_mode: full`
preserves the previous prompts and cache keys.

## Inspect reproducibility and model dependence

Each prepared directory contains `manifest.json`, the protocol and model profile,
starting strategy programs, and per-arm configs. These are experiment inputs;
the runner does not copy or execute historical repository source. Execution
always uses the current repository implementation, including when preparation
happened before a code change. It records the code hashes and dependency versions
used at execution, and records whether they changed during the run. Reports,
call logs and the comparison are saved beside a `result.json` record. Existing
completed runs are not overwritten.

Check which runs need to be repeated:

```bash
uv run python scripts/run_design_comparison.py --status results/designs/memory/haiku
```

Older implementation results remain historical measurements and are marked
**outdated — rerun needed**. Runs whose code changed during execution also need
to be repeated. Rerun affected model comparisons with the latest validated code
into new output directories before drawing current-code conclusions. An old
Qwen result and a new-code Haiku result do not isolate a model difference.

Pin model versions where available: API aliases can change, and fresh stochastic
model calls need not reproduce an old response. The response cache preserves
the exact completions already obtained.

Compare completed runs:

```bash
uv run python scripts/compare_design_models.py \
  results/designs/memory/qwen results/designs/memory/haiku \
  --out results/designs/memory/model_comparison
```

The analysis requires matching protocol and panel identities and verifies the
saved input, report, comparison and execution hashes. For each model it reports
the median paired difference in final normalized
exploitability (variant minus baseline), with a 95% bootstrap interval over
starting programs. Negative values favor the variant. Tuning seeds are combined
within each start; seeds and repeated models are not treated as additional
independent starts.

Current conclusions require stable execution of the same **current repository
code**, with Python and the numerical dependencies (`numpy`, `cma`, `open_spiel`,
`scipy`) matching the current environment. A preparation-time fingerprint may be
older if execution used current code. Historical effects remain visible, but an
outdated run's current decision is inconclusive and it cannot support current
cross-model conclusions or interactions. Any code or dependency change during
execution makes the run outdated. Service SDK version differences are reported
as configuration differences; SDK differences alone between otherwise stable
runs do not make the algorithm evidence outdated.

Distinct profile IDs alone are insufficient. The analysis rejects duplicate
effective model/request configurations: changing a label, spend cap, token
prices, credential environment-variable name or worker count does not create
another model condition. Actual model/request settings, generation limits and
declared revision/quantization settings determine the effective identity.
Requested settings and observed response model/provider aliases are reported
separately. Cached response aliases describe historical completions, not a
fresh verification of the current service.

Pairwise model interactions compare the two models' effects on each same start,
then bootstrap those paired differences. Consistent improvement requires complete
evidence for every planned start from at least two current model configurations
and improvement intervals below zero for every model and game. Games are
reported separately and never pooled. Opposing supported effects are flagged; other outcomes
remain mixed or inconclusive. An interval containing zero does not establish
equivalence, and a lower measured cost alone does not establish equal quality.

A common panel controls starting-program quality. If the panel came entirely
from Qwen, conclusions still concern those structures; a separately registered
panel drawn from multiple generators would test broader generalization. Haiku
versus Qwen tests cross-model robustness. To investigate size specifically, also
compare different sizes within the same family while holding serving and
request settings as comparable as possible. Neither comparison by itself proves
that parameter count caused a difference.
