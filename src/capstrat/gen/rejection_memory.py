"""Bounded summaries of valid, tuned revisions rejected by the outer loop.

These are strategy feedback for later revision rounds. Contract retry feedback
is produced separately by generate.py and never receives these summaries.
"""

from __future__ import annotations

import ast
import difflib
import math
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import islice

MAX_SOURCE_CHARS = 24_000
MAX_DIFF_CHARS = 2_000
MAX_DIFF_LINES = 40
MAX_LINE_CHARS = 240
MAX_MEMORY_CHARS = 8_000


def _clip(text: str, limit: int, marker: str) -> str:
    return text if len(text) <= limit else text[: limit - len(marker)] + marker


def _comparison_source(source: str) -> tuple[str, bool, bool]:
    """Bound the comparison and omit init values when the prefix is parsable."""
    truncated = len(source) > MAX_SOURCE_CHARS
    source = source[:MAX_SOURCE_CHARS]
    try:
        tree = ast.parse(source)
        node = next(
            n for n in tree.body
            if isinstance(n, (ast.Assign, ast.AnnAssign))
            and any(isinstance(t, ast.Name) and t.id == "PARAMS"
                    for t in (n.targets if isinstance(n, ast.Assign) else [n.target]))
        )
        params = ast.literal_eval(node.value)
        # Compare structure and parameter names/bounds, not generated init
        # guesses: both scores shown in memory are measured after tuning.
        block = ["PARAMS = {"]
        block.extend(f"    {name!r}: {{'low': {spec['low']!r}, 'high': {spec['high']!r}}},"
                     for name, spec in params.items())
        block.append("}")
        lines = source.splitlines(keepends=True)
        source = "".join(lines[:node.lineno - 1]) + "\n".join(block) + "\n" + "".join(lines[node.end_lineno:])
        return source[:MAX_SOURCE_CHARS], truncated or len(source) > MAX_SOURCE_CHARS, True
    except (SyntaxError, ValueError, TypeError, KeyError, AttributeError, StopIteration):
        # A bounded prefix can end inside a function or literal. Comparing it
        # as text still gives useful evidence, with an explicit omission note.
        return source, truncated, False


def short_diff(before: str, after: str) -> str:
    """Deterministic bounded source diff, with every truncation made explicit."""
    before, cut_before, masked_before = _comparison_source(before)
    after, cut_after, masked_after = _comparison_source(after)
    notes = []
    if masked_before and masked_after:
        notes.append("PARAMS init values omitted; parameter names and bounds retained.")
    if cut_before or cut_after:
        notes.append(f"Only the first {MAX_SOURCE_CHARS} source characters were compared; later changes may be omitted.")
    diff = difflib.unified_diff(before.splitlines(), after.splitlines(), fromfile="incumbent", tofile="rejected", n=1, lineterm="")
    lines = list(islice(diff, MAX_DIFF_LINES + 1))
    if lines:
        notes.extend(_clip(line, MAX_LINE_CHARS, " [line truncated]") for line in lines[:MAX_DIFF_LINES])
        if len(lines) > MAX_DIFF_LINES:
            notes.append("[additional diff lines omitted]")
    else:
        notes.append("No changes in the compared source text.")
    return _clip("\n".join(notes), MAX_DIFF_CHARS, "\n[diff truncated]")


@dataclass(frozen=True)
class RejectedRevision:
    round: int
    incumbent_round: int
    incumbent_exploitability: float
    exploitability: float
    normalized: float
    diff_summary: str

    def __post_init__(self) -> None:
        if not all(math.isfinite(v) for v in (self.incumbent_exploitability, self.exploitability, self.normalized)):
            raise ValueError("rejected revision memory requires finite measured scores")


def render_memory(history: Sequence[RejectedRevision]) -> tuple[str | None, list[int]]:
    """Return the bounded prompt block and the rounds actually shown.

    Input is oldest to newest. If the total character budget is reached,
    preserve the newest complete entries and state that older ones were omitted.
    """
    if not history:
        return None, []
    header = (
        "\n# Rejected revisions from earlier rounds\n\n"
        "These candidates passed the validity audit and were evaluated after tuning, but did not improve "
        "their incumbent. Entries are oldest to newest; each diff is against the incumbent at that round, "
        "which may differ from the current program. Use these outcomes to avoid repeating unsuccessful changes.\n\n"
    )
    omitted_note = "Older rejected revisions were omitted to keep this memory within its context budget.\n\n"
    remaining = MAX_MEMORY_CHARS - len(header) - len(omitted_note)
    selected = []
    for item in reversed(history):
        diff = _clip(item.diff_summary, MAX_DIFF_CHARS, "\n[diff truncated]")
        text = (
            f"## Rejected round {item.round} (incumbent round {item.incumbent_round})\n\n"
            f"Tuned exploitability: {item.exploitability:.8g} per hand (normalized: {item.normalized:.8g}); "
            f"incumbent: {item.incumbent_exploitability:.8g}; "
            f"candidate minus incumbent: {item.exploitability - item.incumbent_exploitability:+.8g}.\n\n"
            f"```diff\n{diff}\n```\n\n"
        )
        if len(text) > remaining:
            break
        selected.append((item.round, text))
        remaining -= len(text)
    selected.reverse()
    note = omitted_note if len(selected) < len(history) else ""
    return header + note + "".join(text for _, text in selected), [round_ for round_, _ in selected]
