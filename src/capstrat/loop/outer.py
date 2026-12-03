"""The outer loop: revise a program's structure with LLM feedback, re-tune, keep improvements.

Each round computes feedback for the best program so far, asks the LLM for a
revision (gen/revise.py), checks it against the contract, evaluates it
(tuning first in tuning arms) and accepts it only if its exploitability is
strictly lower than the best so far. The loop stops after `rounds` rounds,
after `patience` rounds in a row without improvement, or when the LLM spend
cap is reached.

Arms (experiment E3 is the 2x2 of the first four, plus a baseline):

    full          tune + leak report
    tune_score    tune + exploitability number only
    leaks_notune  no tuning; leak report at the program's own init θ
    score_notune  no tuning + number only
    best_of_n     no feedback: `rounds` more independent programs from the E1
                  prompt, each tuned; keep the best (no early stopping: the
                  samples are independent, so stopping early has no rationale)

Every arm for a start begins from the same program, so comparisons are paired.

Execution is injected through `Hooks`: by default everything runs inline; the
experiment runner passes hooks that run program checks and leak reports on
the main thread (SIGALRM timeouts) and tuning in a process pool.
"""

from __future__ import annotations

import json
import math
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

from capstrat.eval import uniform_exploitability
from capstrat.eval.leaks import LeakReport, leak_report
from capstrat.games import get_adapter
from capstrat.games.base import GameAdapter
from capstrat.gen.generate import DEFAULT_MAX_ATTEMPTS, CheckResult, GenResult, check_program, generate_program
from capstrat.gen.revise import revise_program, revise_sample_index, targeted_leak_text
from capstrat.gen.rejection_memory import RejectedRevision, render_memory, short_diff
from capstrat.llm.base import LLMClient
from capstrat.program import load_program
from capstrat.tune.runner import DEFAULT_MAX_REPAIR_FRAC, run_one


@dataclass(frozen=True)
class ArmSpec:
    tune: bool
    feedback: str | None  # "leaks", "score", or None (best_of_n)


ARMS: dict[str, ArmSpec] = {
    "full": ArmSpec(tune=True, feedback="leaks"),
    "tune_score": ArmSpec(tune=True, feedback="score"),
    "leaks_notune": ArmSpec(tune=False, feedback="leaks"),
    "score_notune": ArmSpec(tune=False, feedback="score"),
    "best_of_n": ArmSpec(tune=True, feedback=None),
}

# Improvements smaller than this are float noise, not progress.
_TOL = 1e-12


@dataclass
class TuneConfig:
    tuner: str = "cma"
    budget: int = 1000
    seeds: int = 1
    tuner_kwargs: dict = field(default_factory=dict)
    max_repair_frac: float | None = DEFAULT_MAX_REPAIR_FRAC


@dataclass
class Tuned:
    """Best result over seeds of tuning one program."""

    theta: dict[str, float]
    exploitability: float
    expl_init: float | None = None
    runs: list[dict] = field(default_factory=list)  # run_one summaries without history
    error: str | None = None


def _tune_job(args: tuple) -> dict:
    # Module-level so a process pool can pickle it.
    game, path, tuner, budget, seed, kwargs_json, max_repair_frac = args
    try:
        s = run_one(game, path, tuner, budget, seed, json.loads(kwargs_json), max_repair_frac)
        s.pop("history")
        return s
    except Exception as e:  # one broken run must not sink the loop
        return {"seed": seed, "error": f"{type(e).__name__}: {e}"}


def tune_jobs(game: str, path: str, cfg: TuneConfig) -> list[tuple]:
    kwargs_json = json.dumps(cfg.tuner_kwargs or {}, sort_keys=True)
    return [(game, str(path), cfg.tuner, cfg.budget, seed, kwargs_json, cfg.max_repair_frac) for seed in range(cfg.seeds)]


def best_of_runs(runs: list[dict]) -> Tuned:
    ok = [r for r in runs if "error" not in r]
    if not ok:
        return Tuned({}, math.inf, None, runs, "; ".join(r["error"] for r in runs) or "no tuning runs")
    best = min(ok, key=lambda r: r["expl_tuned"])
    return Tuned(dict(best["theta_star"]), best["expl_tuned"], ok[0]["expl_init"], runs)


@dataclass
class Hooks:
    """How the loop checks, explains and tunes programs. Defaults run inline."""

    check: Callable[[str, GameAdapter], CheckResult] = check_program
    leaks: Callable[[GameAdapter, str, dict], LeakReport] = None  # type: ignore[assignment]
    tune: Callable[[str, str, TuneConfig], Tuned] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.leaks is None:
            self.leaks = _leaks_inline
        if self.tune is None:
            self.tune = _tune_inline


def _leaks_inline(adapter: GameAdapter, path: str, theta: dict) -> LeakReport:
    return leak_report(adapter, load_program(path, adapter.name), theta)


def _tune_inline(game: str, path: str, cfg: TuneConfig) -> Tuned:
    return best_of_runs([_tune_job(j) for j in tune_jobs(game, path, cfg)])


@dataclass
class RoundRecord:
    round: int
    code_path: str | None
    valid: bool
    accepted: bool
    theta: dict[str, float] | None = None
    exploitability: float | None = None
    normalized: float | None = None
    best_normalized: float | None = None  # best so far, after this round
    error: str | None = None
    feedback: str | None = None  # "leaks", "score" or None
    leak_text: str | None = None  # the leak report shown to the LLM this round
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0  # as recorded with each response, cached ones included
    new_cost_usd: float = 0.0  # spent in this run (uncached calls only)
    cached_calls: int = 0
    sample_index: int | None = None
    audit: dict | None = None  # contract audit summary of the kept reply
    tune_runs: list[dict] | None = None
    incumbent_round: int | None = None  # the program this candidate was compared against
    incumbent_exploitability: float | None = None
    delta_exploitability: float | None = None  # candidate minus incumbent; positive means regression
    memory_rounds: list[int] = field(default_factory=list)  # rejected rounds actually shown in the prompt
    memory_text: str | None = None  # bounded prompt block, never a full historical program


@dataclass
class OuterResult:
    game: str
    arm: str
    start_index: int
    start_path: str
    rounds_planned: int
    records: list[RoundRecord]  # records[0] is the start program (round 0)
    stopped: str  # "rounds", "patience", "spend_cap" or "start_invalid"
    best_round: int = 0
    revise_memory: int = 0
    elapsed_seconds: float | None = None  # wall time within run_outer; excludes any precomputed start
    edit_mode: str = "full"

    @property
    def best(self) -> RoundRecord:
        return self.records[self.best_round]

    def curve(self) -> list[float | None]:
        """Best-so-far normalized exploitability at rounds 0..rounds_planned (held after an early stop)."""
        out: list[float | None] = []
        last = None
        by_round = {r.round: r for r in self.records}
        for i in range(self.rounds_planned + 1):
            if i in by_round:
                last = by_round[i].best_normalized
            out.append(last)
        return out

    @property
    def llm_calls(self) -> int:
        return sum(r.llm_calls for r in self.records[1:])

    @property
    def cost_usd(self) -> float:
        return sum(r.cost_usd for r in self.records[1:])

    @property
    def new_cost_usd(self) -> float:
        return sum(r.new_cost_usd for r in self.records[1:])

    @property
    def n_revisions(self) -> int:
        return len(self.records) - 1

    @property
    def n_valid_revisions(self) -> int:
        return sum(r.valid for r in self.records[1:])

    def to_dict(self) -> dict:
        d = asdict(self)
        d.update(curve=self.curve(), llm_calls=self.llm_calls, cost_usd=self.cost_usd, new_cost_usd=self.new_cost_usd)
        return d


def _usage(rec: RoundRecord, gen: GenResult) -> None:
    rec.llm_calls = gen.attempts
    rec.input_tokens = sum(c["input_tokens"] or 0 for c in gen.calls)
    rec.output_tokens = sum(c["output_tokens"] or 0 for c in gen.calls)
    rec.cost_usd = gen.cost_usd
    rec.cached_calls = sum(bool(c.get("cached")) for c in gen.calls)
    rec.new_cost_usd = sum(c["cost_usd"] or 0.0 for c in gen.calls if not c.get("cached"))
    rec.sample_index = gen.sample_index
    rec.audit = gen.attempt_audits[gen.final_attempt - 1] if gen.final_attempt else None


def start_record(
    adapter: GameAdapter, start_path: str | Path, tuned_arm: bool, tune_cfg: TuneConfig, hooks: Hooks
) -> RoundRecord:
    """Round 0: the start program, tuned in tuning arms, at its init θ otherwise."""
    uniform = uniform_exploitability(adapter)
    path = str(start_path)
    checked = hooks.check(Path(path).read_text(), adapter)
    if not checked.valid:
        return RoundRecord(0, path, False, False, error=checked.error)
    if tuned_arm:
        t = hooks.tune(adapter.name, path, tune_cfg)
        if t.error:
            return RoundRecord(0, path, False, False, error=t.error)
        theta, expl, runs = t.theta, t.exploitability, t.runs
    else:
        theta, expl, runs = checked.program.init_theta(), checked.eval.exploitability, None
    return RoundRecord(
        0, path, True, True, theta, expl, expl / uniform, expl / uniform, audit=checked.audit.summary(), tune_runs=runs
    )


def run_outer(
    client: LLMClient,
    adapter: GameAdapter | str,
    start_program: str | Path,
    arm: str,
    rounds: int,
    patience: int = 3,
    tune_cfg: TuneConfig | None = None,
    *,
    out_dir: str | Path,
    start_index: int = 0,
    start: RoundRecord | None = None,
    hooks: Hooks | None = None,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    k_leaks: int = 8,
    max_tokens_generate: int = 16000,
    max_tokens_revise: int = 32000,
    revise_memory: int = 0,
    edit_mode: str = "full",
) -> OuterResult:
    """Run one arm of the outer loop from `start_program`; save everything under out_dir.

    `start` is a precomputed round-0 record (the runner tunes each start once
    and shares it between tuning arms); without it round 0 is computed here.
    `revise_memory` retains up to k valid, tuned, rejected candidates for later
    revision prompts. It applies only to full/tune_score; zero preserves the
    original prompts, cache keys, and strict acceptance rule.
    `edit_mode='targeted'` applies only to full and asks for a minimal edit to
    one globally ranked leak. A missing target records an unsuccessful round
    without an LLM call; patience and the incumbent selection rule still apply.
    """
    started_at = time.perf_counter()
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}; choose from {sorted(ARMS)}")
    adapter = get_adapter(adapter) if isinstance(adapter, str) else adapter
    spec = ARMS[arm]
    if isinstance(revise_memory, bool) or not isinstance(revise_memory, int) or revise_memory < 0:
        raise ValueError("revise_memory must be a non-negative integer")
    if revise_memory and (not spec.tune or spec.feedback is None):
        raise ValueError("revise_memory is supported only for tuned revision arms (full, tune_score)")
    if edit_mode not in ("full", "targeted"):
        raise ValueError("edit_mode must be 'full' or 'targeted'")
    if edit_mode == "targeted" and arm != "full":
        raise ValueError("targeted edits are supported only for the full arm")
    tune_cfg = tune_cfg or TuneConfig()
    hooks = hooks or Hooks()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    uniform = uniform_exploitability(adapter)

    # Keep a copy of the start next to the rounds, so the run dir is self-contained.
    start_copy = out / "round_00.py"
    if Path(start_program).resolve() != start_copy.resolve():
        shutil.copyfile(start_program, start_copy)
    rec0 = start or start_record(adapter, start_copy, spec.tune, tune_cfg, hooks)
    rec0 = RoundRecord(**{**asdict(rec0), "code_path": str(start_copy)})
    result = OuterResult(
        adapter.name, arm, start_index, str(start_program), rounds, [rec0], "rounds",
        revise_memory=revise_memory, edit_mode=edit_mode,
    )
    if not rec0.valid:
        result.stopped = "start_invalid"
        result.elapsed_seconds = time.perf_counter() - started_at
        _save(result, out)
        return result

    best = rec0
    stale = 0
    rejected: list[RejectedRevision] = []
    for r in range(1, rounds + 1):
        if spec.feedback is not None and stale >= patience:
            result.stopped = "patience"
            break
        stem = f"round_{r:02d}"
        sample_index = revise_sample_index(start_index, arm, r)
        rec = RoundRecord(
            r, None, False, False, feedback=spec.feedback,
            incumbent_round=best.round, incumbent_exploitability=best.exploitability,
        )

        def check(code: str) -> CheckResult:
            return hooks.check(code, adapter)

        if spec.feedback is None:
            gen = generate_program(
                client, adapter, sample_index, out, max_attempts, check=check, stem=stem, max_tokens=max_tokens_generate
            )
        else:
            best_prog = load_program(best.code_path, adapter.name)
            if revise_memory:
                rec.memory_text, rec.memory_rounds = render_memory(rejected)
            if spec.feedback == "leaks":
                try:
                    report = hooks.leaks(adapter, best.code_path, best.theta)
                    rec.leak_text = targeted_leak_text(report) if edit_mode == "targeted" else report.to_text(k_leaks)
                except Exception as e:  # full mode retains its existing score-only fallback
                    rec.error = f"leak report failed: {type(e).__name__}: {e}"
            if edit_mode == "targeted" and rec.leak_text is None:
                rec.error = f"targeted revision skipped: {rec.error or 'no target leak available'}"
                rec.sample_index = sample_index
                rec.memory_text, rec.memory_rounds = None, []  # no prompt was shown; retain internal history
                rec.best_normalized = best.normalized
                result.records.append(rec)
                stale += 1
                result.elapsed_seconds = time.perf_counter() - started_at
                _save(result, out)
                continue
            gen = revise_program(
                client,
                adapter,
                best_prog.source,
                best_prog.params,
                best.theta,
                best.exploitability,
                tuned=spec.tune,
                leak_text=rec.leak_text,
                sample_index=sample_index,
                out_dir=out,
                stem=stem,
                max_attempts=max_attempts,
                check=check,
                # Revisions think longer than first drafts; 16K let Haiku spend
                # every token on thinking and return no code.
                max_tokens=max_tokens_revise,
                memory_text=rec.memory_text,
                edit_mode=edit_mode,
            )
        _usage(rec, gen)
        rec.code_path = gen.code_path
        if gen.spend_cap_hit and gen.attempts == 0:
            # Nothing was asked this round; it does not count.
            result.stopped = "spend_cap"
            break
        if not gen.valid:
            rec.error = gen.error
        elif spec.tune:
            t = hooks.tune(adapter.name, gen.code_path, tune_cfg)
            rec.tune_runs = t.runs
            if t.error:
                rec.error = f"tuning failed: {t.error}"
            else:
                rec.valid, rec.theta, rec.exploitability = True, t.theta, t.exploitability
        else:
            prog = load_program(gen.code_path, adapter.name)
            rec.valid, rec.theta, rec.exploitability = True, prog.init_theta(), gen.expl_init
        if rec.valid:
            rec.normalized = rec.exploitability / uniform
            rec.delta_exploitability = rec.exploitability - best.exploitability
            rec.accepted = rec.exploitability < best.exploitability - _TOL
        if rec.accepted:
            best, stale = rec, 0
            result.best_round = r
        else:
            stale += 1
            if revise_memory and rec.valid and math.isfinite(rec.exploitability) and math.isfinite(best.exploitability):
                rejected.append(RejectedRevision(
                    round=r,
                    incumbent_round=best.round,
                    incumbent_exploitability=best.exploitability,
                    exploitability=rec.exploitability,
                    normalized=rec.normalized,
                    diff_summary=short_diff(best_prog.source, Path(gen.code_path).read_text()),
                ))
                rejected = rejected[-revise_memory:]
        rec.best_normalized = best.normalized
        result.records.append(rec)
        result.elapsed_seconds = time.perf_counter() - started_at
        _save(result, out)
        if gen.spend_cap_hit:
            result.stopped = "spend_cap"
            break
    result.elapsed_seconds = time.perf_counter() - started_at
    _save(result, out)
    return result


def _jsonable(x):
    if isinstance(x, float) and not math.isfinite(x):
        return str(x)
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    return x


def _save(result: OuterResult, out: Path) -> None:
    (out / "outer.json").write_text(json.dumps(_jsonable(result.to_dict()), indent=2) + "\n")
