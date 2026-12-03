"""Ask an LLM to revise a strategy program's structure, given feedback on how it is exploited.

The prompt shows the rules, the program contract (the E1 system prompt), the
current program with its PARAMS block rewritten so each `init` is the θ the
program is evaluated at, its exploitability, and the arm's feedback: either a
leak report or nothing beyond the score. The reply goes through the same
contract check and contract-only retries as generation (gen/generate.py).

Prompts are pure functions of their inputs, so identical requests hit the
response cache; REVISE_PROMPT_VERSION is recorded with every revision. Each
(start, arm, round) gets its own CachedClient sample_index (see
revise_sample_index), so cached calls of different runs are never confused.
"""

from __future__ import annotations

import ast
from collections.abc import Mapping
from pathlib import Path
from typing import Callable

from capstrat.eval import uniform_exploitability
from capstrat.eval.leaks import LeakReport
from capstrat.games.base import GameAdapter
from capstrat.gen.generate import (
    DEFAULT_MAX_ATTEMPTS,
    CheckResult,
    GenResult,
    check_program,
    converse,
    finish_result,
)
from capstrat.gen.prompts import SYSTEM_PROMPT
from capstrat.llm.base import LLMClient
from capstrat.program.contract import ParamSpec

REVISE_PROMPT_VERSION = "revise-v1"

#: Arm ids used in sample indices; never renumber them, or cached calls would
#: be attributed to the wrong arm.
ARM_IDS = {"full": 1, "tune_score": 2, "leaks_notune": 3, "score_notune": 4, "best_of_n": 5}
_START_STRIDE = 1_000  # rounds per start
_ARM_STRIDE = 1_000_000  # starts per arm


def revise_sample_index(start: int, arm: str, round_: int) -> int:
    """CachedClient sample_index for one (start, arm, round); disjoint from E1's 0..n-1.

    best_of_n uses it for its independent E1-prompt samples too, so they never
    coincide with the start programs (E1 samples 0..n_starts-1).
    """
    if not 0 <= start < _ARM_STRIDE // _START_STRIDE or not 0 < round_ < _START_STRIDE:
        raise ValueError(f"start {start} or round {round_} out of range for the sample-index scheme")
    return ARM_IDS[arm] * _ARM_STRIDE + start * _START_STRIDE + round_


def _number(x: float) -> str:
    return repr(int(x)) if float(x).is_integer() and abs(x) < 1e15 else repr(float(x))


def _format_value(v: float, spec: ParamSpec) -> str:
    # Short but exact enough to reproduce the tuned policy; stay inside bounds
    # after rounding, or the loader would reject the program.
    text = f"{v:.6g}"
    if not spec.low <= float(text) <= spec.high:
        text = _number(min(max(v, spec.low), spec.high))
    return text if any(c in text for c in ".e") or "inf" in text else text + ".0"


def params_block(params: Mapping[str, ParamSpec], theta: Mapping[str, float]) -> str:
    """A PARAMS literal with each init set to theta (bounds unchanged)."""
    lines = ["PARAMS = {"]
    for name, spec in params.items():
        init = _format_value(float(theta.get(name, spec.init)), spec)
        lines.append(f'    {name!r}: {{"init": {init}, "low": {_number(spec.low)}, "high": {_number(spec.high)}}},')
    lines.append("}")
    return "\n".join(lines).replace("'", '"')


def with_theta(source: str, params: Mapping[str, ParamSpec], theta: Mapping[str, float]) -> str:
    """`source` with its PARAMS assignment replaced by params_block(params, theta).

    Comments inside the old PARAMS literal are lost; everything else is kept
    verbatim.
    """
    tree = ast.parse(source)
    node = next(
        n
        for n in tree.body
        if isinstance(n, (ast.Assign, ast.AnnAssign))
        and any(isinstance(t, ast.Name) and t.id == "PARAMS" for t in (n.targets if isinstance(n, ast.Assign) else [n.target]))
    )
    lines = source.splitlines(keepends=True)
    before = "".join(lines[: node.lineno - 1])
    after = "".join(lines[node.end_lineno :])
    return before + params_block(params, theta) + "\n" + after


_USER_TEMPLATE = """\
# Game rules

{rules}

# Objective

Your program should play as close to a Nash equilibrium as possible, i.e. \
minimize exploitability: the payoff a best-responding opponent, who knows your \
program and its parameter values, can win against it. The same program plays \
BOTH seats (player 0 and player 1), and exploitability is computed exactly \
over every information state of the game, averaged over the two seats.

# Current program

{theta_note}

```python
{code}
```

# Current performance

Exploitability: {expl:.4f} per hand (normalized: {norm:.4f}, where the \
uniform-random policy scores 1.0 and an exact equilibrium scores 0.0).
{feedback}
# Your task

Revise the program to reduce its exploitability. Change its STRUCTURE and \
logic to fix the problems: what each decision depends on, which situations \
are treated differently, and where the strategy mixes between actions. Keep \
every tunable number in PARAMS (with init/low/high) and read it from theta; \
you may add, remove or rename parameters. {tune_note}

Reply with the complete revised program in exactly one ```python block.
"""

_THETA_TUNED = (
    "The PARAMS init values below are the values the program is currently evaluated at: an optimizer has "
    "already tuned them within their bounds to minimize exploitability. What exploitability remains comes from "
    "the program's structure, not from its numbers."
)
_THETA_UNTUNED = "The PARAMS init values below are the values the program is currently evaluated at."
_TUNE_NOTE = (
    "After your revision an optimizer will retune all PARAMS values within their bounds, so concentrate on "
    "structure, set each init to a sensible starting point, and make sure the bounds comfortably contain the "
    "values that could be optimal."
)
_NOTUNE_NOTE = (
    "No optimizer will run: your PARAMS init values will be used exactly as written, so set each init to your "
    "best estimate."
)


_TARGETED_USER_TEMPLATE = _USER_TEMPLATE.partition("# Your task\n")[0] + """\
# Your task

Make the smallest structural change needed to address ONLY the single target \
decision above. Preserve unrelated logic, branches, helpers, comments, and \
parameters. Change parameter definitions or add a parameter only when needed \
for this targeted fix; keep every tunable number in PARAMS and read it from \
theta. Do not redesign other parts of the strategy. {tune_note}

If rejected-revision history is shown, use it to avoid repeating failed changes \
to this target; it does not broaden the scope of this edit.

Reply with the complete revised program in exactly one ```python block, \
including all unchanged code. Do not return a patch or an excerpt.
"""


def targeted_leak_text(report: LeakReport, min_value: float = 1e-6) -> str:
    """Render one target in the report's canonical global order, across seats.

    Reports rank by rounded fix gain, rounded lost value, reach and situation;
    exact ties retain their deterministic traversal order. Preserve that order
    rather than applying a second ranking rule here. The lost-value cutoff is
    the same as LeakReport.to_text. Empty feedback cannot support a targeted edit.
    """
    leak = next((leak for leak in report.leaks if leak.value_lost > min_value), None)
    if leak is None:
        raise ValueError("no target leak exceeds the lost-value cutoff")
    dist = ", ".join(f"{action}: {probability:.2f}" for action, probability in leak.policy.items())
    values = ", ".join(f"{action}: {value:+.3f}" for action, value in leak.action_values.items())
    lines = [
        f"Exploitability: {report.exploitability:.4f} per hand, averaged over the two seats "
        f"(normalized: {report.normalized:.4f} of the uniform-random policy's {report.uniform_exploitability:.4f}).",
        f"A best-responding opponent wins {report.br_values[0]:.4f} per hand when your program is player 0 "
        f"and {report.br_values[1]:.4f} per hand when it is player 1.",
        "",
        "Single target decision, selected from the global leak ranking across both seats. "
        "'reached' is its frequency when playing that seat; 'value if' is your payoff from there against "
        "the current best response; 'lost' is payoff given up per hand in that seat. "
        "A reported 'fix' gain includes the opponent re-adapting after only this decision changes.",
        f"1. player {leak.seat}, {leak.situation}; reached {100 * leak.reach:.2f}%; you play {{{dist}}}; "
        f"value if {{{values}}}; best: {leak.best_action!r}; lost {leak.value_lost:.4f}",
    ]
    if leak.fix_gain is not None and leak.fix_gain > min_value and leak.fix_policy is not None:
        fix = ", ".join(f"{action}: {probability:.2f}" for action, probability in leak.fix_policy.items())
        lines[-1] += f"; fix {{{fix}}} gains {leak.fix_gain:.4f}"
    return "\n".join(lines)


def build_revise_prompt(
    adapter: GameAdapter,
    source: str,
    params: Mapping[str, ParamSpec],
    theta: Mapping[str, float],
    exploitability: float,
    *,
    tuned: bool,
    leak_text: str | None = None,
    memory_text: str | None = None,
    edit_mode: str = "full",
) -> tuple[str, str]:
    """Return (system, user) for revising `source` evaluated at `theta`.

    `leak_text` (a LeakReport.to_text()) is included only when given; score-only
    arms pass None and see nothing beyond the exploitability number unless
    rejected-revision memory is explicitly enabled. Empty memory leaves the
    original prompt byte-for-byte unchanged, including its cache identity.
    Targeted mode requires tuned feedback for exactly one selected leak.
    """
    if edit_mode not in ("full", "targeted"):
        raise ValueError("edit_mode must be 'full' or 'targeted'")
    if edit_mode == "targeted" and (not tuned or not leak_text or not leak_text.strip()):
        raise ValueError("targeted edits require tuned feedback for one target leak")
    norm = exploitability / uniform_exploitability(adapter)
    feedback = ""
    if leak_text is not None:
        feedback = (
            "\n# How a best-responding opponent exploits it\n\n"
            "The opponent below plays the best response to your current program (at the PARAMS values shown).\n\n"
            f"{leak_text.strip()}\n"
        )
    if memory_text:
        feedback += memory_text
    template = _USER_TEMPLATE if edit_mode == "full" else _TARGETED_USER_TEMPLATE
    user = template.format(
        rules=adapter.rules_text.strip("\n"),
        theta_note=_THETA_TUNED if tuned else _THETA_UNTUNED,
        code=with_theta(source, params, theta).strip("\n"),
        expl=exploitability,
        norm=norm,
        feedback=feedback,
        tune_note=_TUNE_NOTE if tuned else _NOTUNE_NOTE,
    )
    return SYSTEM_PROMPT, user


def revise_program(
    client: LLMClient,
    adapter: GameAdapter,
    source: str,
    params: Mapping[str, ParamSpec],
    theta: Mapping[str, float],
    exploitability: float,
    *,
    tuned: bool,
    leak_text: str | None,
    sample_index: int,
    out_dir: str | Path,
    stem: str,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    check: Callable[[str], CheckResult] | None = None,
    max_tokens: int = 16000,
    memory_text: str | None = None,
    edit_mode: str = "full",
) -> GenResult:
    """Ask for a revision, check it (contract-only retries) and save out_dir/<stem>.{py,json}. Never raises."""
    check = check or (lambda code: check_program(code, adapter))
    system, user = build_revise_prompt(
        adapter, source, params, theta, exploitability, tuned=tuned, leak_text=leak_text,
        memory_text=memory_text, edit_mode=edit_mode,
    )
    res = GenResult(
        game=adapter.name,
        client=getattr(client, "name", type(client).__name__),
        sample_index=sample_index,
        prompt_version=REVISE_PROMPT_VERSION,
        valid=False,
        error=None,
        attempts=0,
    )
    conv = converse(client, system, user, sample_index, max_attempts, check, max_tokens)
    finish_result(res, conv, out_dir, stem)
    return res
