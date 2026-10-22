"""Contract audit of a strategy program, and the feedback it yields for the LLM.

The audit separates two things on purpose:

- CONTRACT checks decide validity and are fed back to the LLM: the policy
  must not raise, must return a distribution over obs.legal_actions (checked
  at the init θ and at random θ inside the bounds, since the tuner explores
  the whole box), must keep every non-integer number in PARAMS, and must use
  every PARAMS entry.
- STRATEGY-QUALITY signals (ignores_private_info, no_effect_params) are
  recorded as metrics only. They are never shown to the LLM, because E1
  measures the LLM's own strategic ability.
"""

from __future__ import annotations

import ast
import random
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from capstrat.eval import ISSUE_KINDS, Diagnosis, RepairIssue, diagnose, freeze_obs, infostate_observations
from capstrat.games.base import GameAdapter
from capstrat.program import Program, ProgramError, load_program

#: A program is valid only if its output needs repair at no more than this
#: fraction of infostates, at the init θ and at every audited random θ.
VALID_MAX_REPAIR_FRAC = 0.05

#: Non-integer literals tolerated outside PARAMS (integers always are).
ALLOWED_FLOATS = frozenset({0.0, 1.0})

# Two distributions closer than this everywhere count as the same output.
_SAME_TOL = 1e-12


@dataclass(frozen=True)
class HiddenConstant:
    line: int
    value: float | complex
    source: str  # the stripped source line


@dataclass
class ThetaCheck:
    """Dynamic contract check at one θ."""

    label: str  # "init" or "random 1", "random 2", ...
    theta: dict[str, float]
    diagnosis: Diagnosis = field(repr=False)

    @property
    def repair_frac(self) -> float:
        return self.diagnosis.repair_frac

    @property
    def n_exceptions(self) -> int:
        return self.diagnosis.n_exceptions


@dataclass
class AuditReport:
    game: str
    n_infostates: int = 0
    load_error: str | None = None
    program: Program | None = field(default=None, repr=False)
    checks: list[ThetaCheck] = field(default_factory=list)  # checks[0] is the init θ
    # contract (fed back)
    hidden_constants: list[HiddenConstant] = field(default_factory=list)
    unused_params: list[str] = field(default_factory=list)
    # strategy-quality metrics (never fed back); None when not computable
    ignores_private_info: bool | None = None
    no_effect_params: list[str] | None = None
    max_repair_frac: float = VALID_MAX_REPAIR_FRAC

    @property
    def loaded(self) -> bool:
        return self.program is not None

    @property
    def has_exception(self) -> bool:
        return any(c.n_exceptions for c in self.checks)

    @property
    def repair_frac_init(self) -> float | None:
        return self.checks[0].repair_frac if self.checks else None

    @property
    def repair_frac_max_random(self) -> float | None:
        rest = [c.repair_frac for c in self.checks[1:]]
        return max(rest) if rest else None

    @property
    def valid(self) -> bool:
        return (
            self.loaded
            and bool(self.checks)
            and not self.has_exception
            and all(c.repair_frac <= self.max_repair_frac for c in self.checks)
        )

    @property
    def has_repair_issues(self) -> bool:
        return any(c.diagnosis.issues for c in self.checks)

    @property
    def compliant(self) -> bool:
        return self.valid and not self.hidden_constants and not self.unused_params

    @property
    def needs_retry(self) -> bool:
        """Any contract violation at all, even repairs below the validity threshold."""
        return not self.compliant or self.has_repair_issues

    def issue_counts(self) -> dict[str, int]:
        """Infostates with each issue kind, summed over the audited θ."""
        out: dict[str, int] = {}
        for c in self.checks:
            for k, n in c.diagnosis.counts().items():
                out[k] = out.get(k, 0) + n
        return out

    def summary(self) -> dict:
        """JSON-friendly record of the audit (for sample metadata, not for the LLM)."""
        return {
            "valid": self.valid,
            "compliant": self.compliant,
            "load_error": self.load_error,
            "repair_frac_init": self.repair_frac_init,
            "repair_frac_max_random": self.repair_frac_max_random,
            "n_exceptions": sum(c.n_exceptions for c in self.checks),
            "issue_counts": self.issue_counts(),
            "n_hidden_constants": len(self.hidden_constants),
            "hidden_constants": [{"line": h.line, "value": str(h.value), "source": h.source} for h in self.hidden_constants],
            "unused_params": list(self.unused_params),
            "ignores_private_info": self.ignores_private_info,
            "no_effect_params": None if self.no_effect_params is None else list(self.no_effect_params),
            "thetas": [
                {"label": c.label, "repair_frac": c.repair_frac, "n_exceptions": c.n_exceptions, "issue_counts": c.diagnosis.counts()}
                for c in self.checks
            ],
        }


# ---------------------------------------------------------------- static checks


def _params_node(tree: ast.Module) -> ast.expr | None:
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "PARAMS" for t in stmt.targets):
            return stmt.value
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.target.id == "PARAMS":
            return stmt.value
    return None


def _outside_params(tree: ast.Module):
    """Every AST node of the module except those inside the PARAMS literal."""
    params = _params_node(tree)
    inside = {id(n) for n in ast.walk(params)} if params is not None else set()
    return (n for n in ast.walk(tree) if id(n) not in inside)


def find_hidden_constants(source: str) -> list[HiddenConstant]:
    """Non-integer numeric literals outside PARAMS, anywhere in the module.

    "Non-integer" is by value, so 3.0 counts as the integer 3 and is allowed,
    like 0.0 and 1.0; 0.5, 1e-3 or 2j are reported.
    """
    tree = ast.parse(source)
    lines = source.splitlines()
    found = []
    for node in _outside_params(tree):
        if not isinstance(node, ast.Constant) or isinstance(node.value, bool):
            continue
        v = node.value
        if isinstance(v, complex) or (isinstance(v, float) and not v.is_integer() and v not in ALLOWED_FLOATS):
            text = lines[node.lineno - 1].strip() if 0 < node.lineno <= len(lines) else ""
            found.append((node.lineno, node.col_offset, HiddenConstant(node.lineno, v, text)))
    return [h for _, _, h in sorted(found, key=lambda x: x[:2])]  # source order; ast.walk is breadth-first


def find_unused_params(source: str, param_names, read_keys=()) -> list[str]:
    """PARAMS keys never named as a string literal outside PARAMS (theta["x"] or
    anywhere as "x") and never read at run time.

    `read_keys` are the theta keys the policy was seen reading while it ran;
    they cover keys built dynamically, e.g. theta["temp_r" + str(obs.round)],
    which no static rule can resolve.
    """
    tree = ast.parse(source)
    literals = {n.value for n in _outside_params(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
    read = set(read_keys)
    return [k for k in param_names if k not in literals and k not in read]


# ---------------------------------------------------------------- dynamic checks


class _ReadTracker(dict):
    """A theta dict that records which keys the policy reads."""

    def __init__(self, data: Mapping[str, float], log: set[str]):
        super().__init__(data)
        self._log = log

    def __getitem__(self, key):
        self._log.add(key)
        return super().__getitem__(key)

    def get(self, key, default=None):
        self._log.add(key)
        return super().get(key, default)

    # Iterating hands out every key (and dict(theta) / {**theta} go through
    # keys()), so treat all of them as read.
    def __iter__(self):
        self._log.update(super().keys())
        return super().__iter__()

    def keys(self):
        self._log.update(super().keys())
        return super().keys()

    def values(self):
        self._log.update(super().keys())
        return super().values()

    def items(self):
        self._log.update(super().keys())
        return super().items()


def _named(dist: tuple[float, ...] | None, legal: list[str]) -> dict[str, float] | None:
    return None if dist is None else dict(zip(legal, dist))


def _same(a: tuple[float, ...] | None, b: tuple[float, ...] | None) -> bool:
    if a is None or b is None:
        return a is b
    return len(a) == len(b) and all(abs(x - y) <= _SAME_TOL for x, y in zip(a, b))


def _ignores_private_info(adapter: GameAdapter, init: Diagnosis) -> bool | None:
    """True if outputs at the init θ never differ between infostates that differ
    only in the adapter's private fields; None when the check does not apply."""
    if not adapter.private_fields or any(d is None for d in init.distributions):
        return None
    groups: dict[tuple, list[dict[str, float]]] = {}
    for obs, dist in zip(infostate_observations(adapter), init.distributions):
        public = {k: v for k, v in obs.items() if k not in adapter.private_fields}
        groups.setdefault(freeze_obs(public), []).append(_named(dist, obs["legal_actions"]))
    comparable = [g for g in groups.values() if len(g) > 1]
    if not comparable:
        return None
    for g in comparable:
        first = g[0]
        for other in g[1:]:
            if other.keys() != first.keys() or any(abs(other[a] - first[a]) > _SAME_TOL for a in first):
                return False
    return True


def _no_effect_params(adapter: GameAdapter, program: Program, init: Diagnosis) -> list[str] | None:
    """Params where moving that param alone to its low and to its high bound
    (others at init) changes no output at any infostate."""
    if any(d is None for d in init.distributions):
        return None
    base = program.init_theta()
    out = []
    for name, spec in program.params.items():
        effect = False
        for v in (spec.low, spec.high):
            if v == spec.init:
                continue
            d = diagnose(adapter, program, {**base, name: v})
            if d.n_exceptions or not all(_same(a, b) for a, b in zip(d.distributions, init.distributions)):
                effect = True
                break
        if not effect:
            out.append(name)
    return out


def random_thetas(program: Program, n: int, seed: int = 0) -> list[dict[str, float]]:
    """n θ drawn uniformly within the PARAMS bounds (deterministic in seed)."""
    rng = random.Random(seed)
    return [{k: rng.uniform(p.low, p.high) for k, p in program.params.items()} for _ in range(n)]


def audit_program(
    adapter: GameAdapter,
    program: Program | str | Path,
    n_random_theta: int = 5,
    seed: int = 0,
    max_repair_frac: float = VALID_MAX_REPAIR_FRAC,
) -> AuditReport:
    """Audit `program` (a Program, a path or source code) against the contract.

    Never raises on program errors: a program that fails to load gives a
    report with load_error set and valid False.
    """
    report = AuditReport(game=adapter.name, max_repair_frac=max_repair_frac)
    if not isinstance(program, Program):
        try:
            program = load_program(program, adapter.name)
        except ProgramError as e:
            report.load_error = str(e)
            return report
    report.program = program

    read: set[str] = set()

    def track(theta: Mapping[str, float]) -> _ReadTracker:
        return _ReadTracker(theta, read)

    thetas = [("init", program.init_theta())]
    thetas += [(f"random {i + 1}", t) for i, t in enumerate(random_thetas(program, n_random_theta, seed))]
    for label, theta in thetas:
        d = diagnose(adapter, program, theta, theta_factory=track)
        report.checks.append(ThetaCheck(label, theta, d))
        if d.stopped_early:  # a timeout or an exception storm: more θ would only cost time
            break
    report.n_infostates = report.checks[0].diagnosis.n_infostates

    report.hidden_constants = find_hidden_constants(program.source)
    report.unused_params = find_unused_params(program.source, list(program.params), read)

    init = report.checks[0].diagnosis
    report.ignores_private_info = _ignores_private_info(adapter, init)
    report.no_effect_params = _no_effect_params(adapter, program, init)
    return report


# ---------------------------------------------------------------- feedback


def _fmt_value(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.4g}"
    return repr(v)


def _compact_obs(adapter: GameAdapter, obs: Mapping[str, Any]) -> str:
    fields = adapter.feedback_fields if adapter.feedback_fields is not None else [k for k in obs if k != "legal_actions"]
    parts = [f"{k}: {obs[k]!r}" for k in fields if k in obs]
    parts.append(f"legal_actions: {list(obs['legal_actions'])!r}")
    return "{" + ", ".join(parts) + "}"


def _quote_names(names: tuple[str, ...]) -> str:
    q = [repr(n) for n in dict.fromkeys(names)]
    return q[0] if len(q) == 1 else ", ".join(q[:-1]) + " and " + q[-1]


def _example_text(adapter: GameAdapter, issue: RepairIssue, theta_note: str) -> str:
    when = f"When obs = {_compact_obs(adapter, issue.obs)}{theta_note}"
    legal = f"Legal action names here: {list(issue.legal_actions)!r}."
    plural = len(set(issue.names)) > 1
    if issue.kind == "exception":
        return f"{when} your policy raised {issue.returned}."
    if issue.kind == "illegal_action":
        what = "are not legal actions here" if plural else "is not a legal action here"
        return f"{when} your policy returned {issue.returned}; {_quote_names(issue.names)} {what}. {legal}"
    if issue.kind == "unknown_action":
        what = "are not action names in this game" if plural else "is not an action name in this game"
        return f"{when} your policy returned {issue.returned}; {_quote_names(issue.names)} {what}. {legal}"
    if issue.kind == "none_or_bad_type":
        if issue.names:
            why = f"the probability for {_quote_names(issue.names)} is not a number"
        else:
            why = "policy must always return a dict mapping legal action names to probabilities, or a single legal action name (a str)"
        return f"{when} your policy returned {issue.returned}; {why}. {legal}"
    if issue.kind == "negative_or_nonfinite":
        return (
            f"{when} your policy returned {issue.returned}; the probability for {_quote_names(issue.names)} is "
            f"negative or not finite. Probabilities must be finite and non-negative. {legal}"
        )
    # all_zero
    return f"{when} your policy returned {issue.returned}; no legal action has positive probability. {legal}"


_KIND_HEADINGS = {
    "exception": "The policy raised an exception",
    "none_or_bad_type": "The policy returned something that is not an action distribution",
    "unknown_action": "The policy used action names that do not exist in this game",
    "illegal_action": "The policy put probability on actions that are not legal in that situation",
    "negative_or_nonfinite": "The policy returned negative or non-finite probabilities",
    "all_zero": "The policy gave zero probability to every legal action",
}


def _pick_examples(items: list[tuple[RepairIssue, str]], k: int, adapter: GameAdapter) -> list[tuple[RepairIssue, str]]:
    """Up to k examples: first one per distinct kind of mistake (offending
    names and legal set), then more situations, never the same obs twice."""
    chosen: list[tuple[RepairIssue, str]] = []
    seen_sig: set = set()
    seen_obs: set[str] = set()
    for new_sig_only in (True, False):
        for issue, note in items:
            if len(chosen) >= k:
                return chosen
            ob = _compact_obs(adapter, issue.obs)
            detail = issue.returned[:40] if issue.kind in ("exception", "none_or_bad_type") else ""
            sig = (tuple(sorted(set(issue.names))), issue.legal_actions, detail)
            if ob in seen_obs or (new_sig_only and sig in seen_sig):
                continue
            chosen.append((issue, note))
            seen_sig.add(sig)
            seen_obs.add(ob)
    return chosen


def contract_feedback(report: AuditReport, adapter: GameAdapter, max_examples: int = 5) -> str | None:
    """Feedback on contract violations only, written for the LLM; None if there are none.

    By design this never mentions strategy-quality metrics or exploitability.
    """
    if not report.loaded:
        return f"The program was rejected by the loader: {report.load_error}"
    sections: list[str] = []
    n = report.n_infostates
    for kind in ISSUE_KINDS:
        items: list[tuple[RepairIssue, str]] = []
        n_init, n_other = 0, 0
        for c in report.checks:
            mine = [i for i in c.diagnosis.issues if i.kind == kind]
            if c.label == "init":
                n_init = len(mine)
                note = ""
            else:
                n_other = max(n_other, len(mine))
                theta = ", ".join(f"{k!r}: {_fmt_value(v)}" for k, v in c.theta.items())
                note = f" and theta = {{{theta}}}"
            items += [(i, note) for i in mine]
        if not items:
            continue
        if n_init:
            where = f"at {n_init} of {n} decisions with your init PARAMS values"
        else:
            where = (
                f"not with your init PARAMS values, but at up to {n_other} of {n} decisions with other values inside "
                "your PARAMS bounds (an optimizer will try any values inside the bounds)"
            )
        examples = _pick_examples(items, max_examples, adapter)
        lines = [f"{_KIND_HEADINGS[kind]} ({where}). Examples:"]
        lines += [f"- {_example_text(adapter, i, note)}" for i, note in examples]
        sections.append("\n".join(lines))

    if report.hidden_constants:
        by_line: dict[int, list[HiddenConstant]] = {}
        for h in report.hidden_constants:
            by_line.setdefault(h.line, []).append(h)
        lines = ["Numbers outside PARAMS:"]
        for line, hs in list(by_line.items())[:max_examples]:
            values = [repr(v) for v in dict.fromkeys(h.value for h in hs)]
            what = f"the number {values[0]}" if len(values) == 1 else f"the numbers {', '.join(values[:-1])} and {values[-1]}"
            lines.append(
                f"- Line {line}: `{hs[0].source}` contains {what} outside PARAMS. The contract requires every "
                "tunable number to be declared in PARAMS (with init/low/high) and read from theta."
            )
        rest = list(by_line)[max_examples:]
        if rest:
            lines.append(f"- The same problem also occurs on lines {', '.join(map(str, rest))}.")
        sections.append("\n".join(lines))
    if report.unused_params:
        sections.append(
            f"PARAMS entries that the policy never reads from theta: {report.unused_params!r}. "
            "Every PARAMS entry must be used by the policy; read it from theta or remove it from PARAMS."
        )
    if not sections:
        return None
    head = "Your program runs, but checking it against the program contract found these problems:"
    tail = (
        "obs.legal_actions always lists exactly the legal action names for the current decision. "
        "Please fix every problem above and reply with the corrected complete program in exactly one ```python block."
    )
    return "\n\n".join([head, *sections, tail])
