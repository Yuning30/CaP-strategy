# Potential direction: distilling equilibrium policies into strategy programs

**Status: research proposal, not implemented or experimentally validated.** This
note preserves the discussion about a possible extension of CaP-strategy. Its
priority relative to the [roadmap](ROADMAP.md) is undecided. The existing pause
after E1 remains in force.

## Research question and motivation

Given query access to a strong strategy, can we extract a compact, readable
Python strategy program that preserves its mixed action probabilities and low
exploitability, using only the acting player's ordinary observations at play
time?

The proposed approach reuses the project's division of work: an LLM proposes and
revises program structure; CMA-ES fits the numerical parameters. Here a teacher
policy supplies supervision in addition to the exact game evaluator. This is a
different algorithm for an established policy-distillation problem; neither
equilibrium distillation nor interpretable strategy extraction is new by itself.
The contribution would need to be demonstrated through comparisons below.

The motivation is to separate **representability from discoverability**. For a
finite game, a sufficiently long program can enumerate a behavioral strategy
table to a chosen numerical precision, provided its observations distinguish the
information states that require different decisions. That does not establish
that a short program exists, that one generated structure can express it through
its `PARAMS`, or that the search will find it. Exact exploitability supplies an
accurate score, but not necessarily enough constructive guidance to discover
useful structure.

Teacher supervision could make that search easier. If distillation finds a
compact, low-exploitability program where direct search struggles under a
comparable budget, that would demonstrate a useful representation and the value
of teacher guidance in that setting. Failure would not prove that no such
program exists. Likewise, the current measured "structure gap" after finite
tuning can include unfinished parameter optimization; it is not a certified
lower bound for that structure.

## What the oracle and student mean

The target is a mixed-strategy Nash equilibrium, or a measured approximation to
one. In finite games with perfect recall, we can work with its behavioral
representation: an action distribution at each player's information state.
Write the teacher as `pi_T(a | I)`, with player identity included in `I`.

An information state contains the acting player's private information and
observable history. It does not expose the opponent's hidden cards or dice.
Querying a policy at each information state is different from observing the full
hidden state, and different from a **best-response oracle**, which returns a
strategy that exploits a supplied opponent policy.

Oracle access must be specified rather than assumed:

| Access | What it permits | Consequence |
| --- | --- | --- |
| Probability queries at arbitrary valid information states | Obtain the full legal-action distribution | Preferred first setting; permits exhaustive targets in small games |
| Sampled actions at requested information states | Estimate probabilities through repeated, resettable queries | Adds sampling error and query cost |
| Teacher trajectories only | Observe decisions along visited paths | Weaker coverage, especially under opponent deviations |

A finite CFR+ run gives an approximate teacher. Record its exact exploitability
and iteration count instead of calling it an exact equilibrium. Distilling a
particular teacher and finding any low-exploitability policy are different
objectives: another equilibrium may disagree with the teacher while remaining
strategically sound.

The student follows the existing contract:

```python
policy(obs, theta) -> {legal_action_name: probability}
```

It computes probabilities deterministically; the game-playing wrapper samples an
action. At deployment it should need only `obs`, learned parameters, and known
game rules/constants. There should be no teacher lookup or external solver query
per decision. Any feature computation from observations must be included in the
reported executable and runtime.

A decision tree is also a runnable program and can be implemented in Python.
Trees can return probability vectors, or combine probabilistic branches and
action leaves. Ordinary-observation deployment depends on their inputs, not on
whether the representation is a tree or general Python. A large lookup table is
also executable, so compactness and readability need separate measurements.

## Closest prior work and what it establishes

### Ganzfried and Yusuf: understandable poker strategies (2017)

Sam Ganzfried and Farzana Yusuf, **Computing Human-Understandable Strategies:
Deducing Fundamental Rules of Poker Strategy**, *Games* 8(4), 49.
[Final journal article](https://www.mdpi.com/2073-4336/8/4/49).

They solve many instances of a simplified, one-round poker game using linear
programming, then fit regression trees to the resulting equilibrium strategies.
Inputs describe the players' known hand-dealing distributions, with variants
also conditioning on the acting player's card. Outputs include full strategy
probability vectors, per-hand action distributions, and a scalar-action variant.
The final journal article evaluates exploitability as well as prediction error.

**No LLM is used.** The inputs are game parameters and permitted private
information, rather than solver-derived continuation values. Once the relevant
game distributions are supplied, prediction does not require a solver. The
setting learns a mapping across a family of games; our initial proposal would
compress a teacher within one fixed game. This is direct precedent for learning
understandable representations of mixed equilibrium strategies.

### Wang et al.: Mixed-Strategy Decision Trees (2026 preprint)

Han Wang et al., **Solver-Guided Reasoning for Mixed-Equilibrium Strategies**,
arXiv:2608.06741v1.
[Paper](https://arxiv.org/html/2608.06741v1), especially Sections 5–6 and Appendix L.

Their Mixed-Strategy Decision Tree (MDT) uses sparse probabilistic routers and
pure-action leaves. Multiplying branch probabilities along paths and summing
leaf mass by action gives a mixed policy. It distills solver distributions, then
supports contrastive rules supplied to downstream LLMs. The LLMs do not synthesize
the executable student policy in the manner proposed here.

Inputs include solver-derived hand/range summaries and continuation values.
Appendix L explicitly identifies that inference dependency: deployment from raw
observations would require an additional way to obtain those features. The tree
itself is executable. Their evaluations include exact exploitability in two
complete River endgames; their Liar's Dice evaluation uses fixed-opponent value
and fidelity. Thus neither this game context nor exact strategic evaluation is
an unoccupied research area.

The comparison to investigate is flexible program synthesis and ordinary-input
deployment against their restricted tree architecture and feature interface.
Ordinary inputs alone are not novel relative to the older poker work above.

### Verma et al.: program search guided by a neural oracle (2018)

Abhinav Verma et al., **Programmatically Interpretable Reinforcement Learning**,
ICML 2018.
[Paper and proceedings](https://proceedings.mlr.press/v80/verma18a.html).

PIRL's Neurally Directed Program Search (NDPS) searches a program language to
imitate a neural policy. It combines structural search with numerical parameter
fitting, including Bayesian optimization, and augments imitation data using
student executions. This is a close methodological predecessor to a teacher →
program structure → parameter optimization loop. Its demonstrations concern
control rather than mixed equilibrium compression. Replacing the numerical
optimizer with CMA-ES alone would be a limited distinction; the role of LLM
structure search and strategic evaluation needs evidence.

### Bastani et al.: VIPER policy extraction (2018)

Osbert Bastani, Yewen Pu, and Armando Solar-Lezama, **Verifiable Reinforcement
Learning via Policy Extraction**, NeurIPS 2018.
[Paper](https://papers.neurips.cc/paper_files/paper/2018/hash/e6d8545daa42d5ced125a4bf747b3688-Abstract.html).

VIPER extracts decision-tree policies from a neural teacher using interactive
imitation and value information to prioritize mistakes. It is relevant both as
a tree baseline and as precedent for weighting strategically consequential
errors. Its standard action-label extraction needs adaptation to preserve mixed
action distributions; an argmax-only tree would be a weak comparison for this
proposal.

### Baugh et al.: interpretable stochastic logic policies (2025)

Kexin Gu Baugh, Luke Dickens, and Alessandra Russo, **Neural DNF-MT: A
Neuro-symbolic Approach for Learning Interpretable and Editable Policies**,
AAMAS 2025.
[Paper](https://arxiv.org/abs/2501.03888).

This work learns interpretable policies through a differentiable neuro-symbolic
architecture, including distillation from neural policies and extraction into
logic programs. Its stochastic policies can be expressed in ProbLog. It is
precedent for interpretable stochastic program distillation, although its focus
is not compressing equilibrium strategies in imperfect-information games.

### Freihaut et al.: learning equilibria from expert queries (2025)

Till Freihaut et al., **Learning Equilibria from Data: Provably Efficient
Multi-Agent Imitation Learning**.
[Paper](https://arxiv.org/abs/2505.17610).

The paper studies equilibrium imitation in Markov games. It identifies the
importance of coverage under unilateral deviations: behavioral cloning from
expert trajectories can fail strategically. MAIL-BRO uses a best-response
oracle together with expert queries; MURMAIL avoids that oracle with a higher
expert-query requirement. This motivates evaluating off-trajectory behavior and
establishes precedent for best-response-guided teacher querying. Its guarantees
do not automatically transfer to LLM search over programs in our games.

These sources establish overlap, not an exhaustive novelty search. The working
position is **a candidate new algorithm and empirical comparison for an existing
problem**, with novelty still to be assessed.

## Proposed algorithm to investigate

1. **Prepare the teacher.** Solve a small game with CFR+, measure the teacher's
   exploitability, and cache legal-action distributions with information-state
   and observation mappings. Begin with full coverage so query selection is not
   confounded with program fitting.
2. **Propose a structure.** Give the LLM game rules, the program contract, and a
   bounded set of teacher examples. It writes a probability-valued program with
   tunable `PARAMS`.
3. **Fit its parameters.** Use CMA-ES on an imitation objective, for example
   `L(theta) = sum_I w(I) * sum_a abs(pi_P(a | obs(I), theta) - pi_T(a | I))`,
   with nonnegative weights summing to one. Record the weighting scheme. This
   requires no derivative of the program or game objective.
4. **Revise from disagreements.** Show the LLM observations, teacher
   probabilities, and student predictions at informative failures. Compare
   disagreement-only feedback with feedback that also includes existing
   best-response leak reports. Later, investigate querying states reached under
   opponent deviations when exhaustive coverage is too expensive.
5. **Measure and select.** Evaluate both teacher fidelity and exact
   exploitability after each fitted revision. Specify the acceptance rule before
   comparisons; the existing exploitability-only rule is not automatically the
   right rule for fidelity-driven extraction.

Possible variants include pure imitation, distillation followed by
exploitability tuning, and a combined objective. They answer different questions
and should be separate arms. An arbitrary loss weight or improvement threshold
should not be presented as theoretically justified.

Teacher supervision would require a distinct experiment family and explicit
distillation prompts. The current E1 generation/retry contract remains unchanged:
validation retries report contract violations only. Strategy supervision belongs
in the explicitly designed distillation stages, with separate prompt/cache
identities so old responses cannot silently substitute for new conditions.

## Candidate first comparison protocol

This is a proposed protocol to refine before implementation, not an instruction
to launch a run.

**Games and targets.** Start with Kuhn as a correctness check and Leduc as the
first substantive compression task. Extend to Liar's Dice and Goofspiel after
that. Save the teacher's full probability table, solver settings, game
configuration, and measured exploitability. Use the same teacher for all methods
in each comparison.

**Baselines and ablations.**

| Method | Question answered |
| --- | --- |
| Teacher table | Reference strategic quality, zero imitation error, and uncompressed size |
| Probability-output regression tree | What does a simple interpretable distiller achieve? |
| Sparse probabilistic tree, where feasible | Does flexible program structure improve on an MDT-style representation with the same available inputs? |
| Programmatic imitation with non-LLM structural search | What does LLM-guided structure search add to an NDPS-style approach? |
| Current program search using exact exploitability only | Does teacher guidance help discovery under comparable resource budgets? |
| LLM program distillation with/without CMA-ES, revisions, and leak feedback | Which proposed components account for improvement? |

Adapted baselines must be named as adaptations, not reproductions of the original
papers. Match allowed observations and report differences in supervision. A
baseline using teacher Q-values has stronger access than one receiving only
action probabilities. Compare quality-versus-size and quality-versus-cost curves;
equal tree depth and program line count are not equivalent capacities.

**Measurements.** Report exact raw and normalized exploitability, the teacher's
own exploitability, and the student's difference from it; mean and worst-case
probability error; validity/repair rate; program size, branch count and parameter
count; inference time; teacher queries, objective evaluations, LLM tokens/cost,
and wall-clock time. Source length is only a proxy for interpretability: inspect
whether programs express reusable rules or mostly encode a table. Fixed-opponent
win rate is supplementary evidence, not an equilibrium certificate.

Distinguish full-table compression from generalization. A full-coverage fit has
no unseen-information-state claim. A held-out test must keep identical
observations together, freeze splits before search, and keep test teacher
targets out of prompts, fitting, and checkpoint selection. If full-game
exploitability is used during search, disclose it as additional global
supervision. Report coverage beyond teacher self-play paths because an opponent
can exploit behavior in rare or unseen states.

Use paired initial programs where the ablation allows, common targets and splits,
multiple independent starts and tuning seeds, and uncertainty across independent
starts. Save convergence traces before choosing the proposal count; a handful of
rounds does not establish convergence. Repeat the principal comparison with
another permitted LLM to test dependence on the generator. Model choice, budgets,
round counts, and any decision threshold remain to be specified before runs.

## Implementation fit and unresolved checks

| Existing component | Reuse or required addition |
| --- | --- |
| [CFR+ reference helpers](../src/capstrat/eval/reference.py) | `cfr_plus_slots` already exposes average-policy probabilities; add a documented target dataset and observation mapping |
| [Program contract](../src/capstrat/program/contract.py) and [audit](../src/capstrat/gen/audit.py) | Reuse the executable policy interface and validity checks |
| [Tuner interface](../src/capstrat/tune/__init__.py) | Already accepts a scalar objective; add a separate imitation objective instead of changing E1's [ProgramObjective](../src/capstrat/tune/runner.py) |
| [Revision prompts](../src/capstrat/gen/revise.py) and [outer loop](../src/capstrat/loop/outer.py) | Add distinct teacher-feedback prompts and an explicit selection rule |
| [Exact evaluator](../src/capstrat/eval/exploitability.py) and [leaks](../src/capstrat/eval/leaks.py) | Reuse strategic evaluation and optional failure diagnostics |

One concrete representation check is necessary first: Leduc merges 936 OpenSpiel
information states into 288 distinct observations. Check whether the teacher
assigns the same action distribution to every information state sharing an
observation. If not, characterize the resulting fidelity floor and consider a
justified symmetry-consistent teacher. Do not silently average conflicting
targets and claim exact reproduction.

Other open decisions are whether the primary goal is fidelity or equilibrium
quality, what complexity limits define a useful program, how to weight states,
and whether teacher-free improvement follows distillation. Successful results
would show an advantageous quality/complexity/cost tradeoff against credible
baselines, with deployable inputs and transparent resource accounting.

Follow the repository's current-code policy: preserve teacher data, student
programs, configs, results, dependency versions, and implementation hashes; do
not retain executable repository snapshots. Mark old implementation evidence
**outdated — rerun needed** before using it for current decisions. Future results
belong in [EXPERIMENTS.md](EXPERIMENTS.md), with this note linked as the proposal.
