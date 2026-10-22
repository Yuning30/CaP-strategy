"""Ask an LLM for strategy programs, validate them, and save them with metadata.

One sample = one conversation: prompt -> program -> load, evaluate at the
init θ and audit (gen/audit.py). Any contract violation (load error,
exception, illegal or malformed output at the init θ or a random θ, numbers
outside PARAMS, unused PARAMS) goes back to the LLM with concrete examples,
up to max_attempts calls in total. Strategy-quality metrics from the audit are
recorded but never fed back. The saved program is the last valid attempt, or
the last attempt if none is valid. Nothing here raises on LLM or program
errors; failures are recorded in the sample's JSON instead.

Threading: LLM calls are I/O bound, so `generate_many` runs conversations in a
thread pool, but every program check runs on the calling (main) thread. The
loader's per-call timeout uses SIGALRM, which Python only delivers to the main
thread; off the main thread policies would run untimed, and one infinite loop
in LLM code would hang a worker forever. Worker threads hand code to the main
thread through a queue and wait for the verdict.
"""

from __future__ import annotations

import json
import math
import queue
import re
import signal
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

from capstrat.eval import EvalResult, evaluate
from capstrat.games import get_adapter
from capstrat.games.base import GameAdapter
from capstrat.gen.audit import AuditReport, audit_program, contract_feedback
from capstrat.gen.prompts import PROMPT_VERSION, build_prompt, default_example_path
from capstrat.llm.base import LLMClient, LLMResponse, Message, SpendCapError
from capstrat.program import Program, ProgramError, load_program

#: Wall-clock limit for checking a program: one evaluation at its init θ plus
#: the audit (a few dozen passes over the infostates). Each policy call is
#: separately limited by the loader (1 s), but a program that takes 0.9 s per
#: call would still take ~15 min per pass over Leduc's infostates.
EVAL_DEADLINE_S = 120.0

DEFAULT_MAX_ATTEMPTS = 3

_FENCE = re.compile(r"```[ \t]*(?:python|py)[ \t]*\r?\n(.*?)```", re.DOTALL | re.IGNORECASE)


def slugify(name: str) -> str:
    """Filesystem-safe form of a client name, e.g. "openrouter:x/y-1.5" -> "openrouter-x-y-1.5"."""
    return re.sub(r"[^A-Za-z0-9._]+", "-", name).strip("-.") or "client"


def extract_code(text: str) -> str:
    """The last ```python fenced block in `text`; ValueError if there is none.

    The last block wins because models often sketch fragments while reasoning
    and then give the final program.
    """
    blocks = _FENCE.findall(text or "")
    if not blocks:
        raise ValueError("no ```python code block found in the reply")
    code = blocks[-1].strip("\n")
    if not code.strip():
        raise ValueError("the last ```python code block is empty")
    return code + "\n"


@dataclass
class CheckResult:
    program: Program | None
    eval: EvalResult | None
    error: str | None  # short reason the program is invalid; None when valid
    audit: AuditReport | None = None
    feedback: str | None = None  # contract violations for the LLM; None when there are none

    @property
    def valid(self) -> bool:
        return self.error is None

    @property
    def needs_retry(self) -> bool:
        return self.feedback is not None


class _EvalTimeout(BaseException):
    # BaseException so evaluate()'s own `except Exception` handlers cannot
    # turn the deadline into an ordinary invalid result.
    pass


@contextmanager
def _deadline(seconds: float):
    # Only the main thread can receive SIGALRM; elsewhere run without a limit.
    if threading.current_thread() is not threading.main_thread() or not seconds:
        yield
        return

    def on_alarm(signum, frame):
        raise _EvalTimeout()

    old = signal.signal(signal.SIGALRM, on_alarm)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def _invalid_reason(report: AuditReport) -> str:
    for c in report.checks:
        exc = next((i for i in c.diagnosis.issues if i.kind == "exception"), None)
        if exc is not None:
            return f"policy raised {exc.returned} at the {c.label} θ (obs={exc.obs})"
    worst = max(report.checks, key=lambda c: c.repair_frac)
    return (
        f"repair_frac={worst.repair_frac:.4f} at the {worst.label} θ exceeds {report.max_repair_frac} "
        f"(issues: {report.issue_counts()})"
    )


def check_program(code: str, adapter: GameAdapter, deadline_s: float = EVAL_DEADLINE_S) -> CheckResult:
    """Load `code`, evaluate it at its init θ and audit it. Never raises."""
    try:
        prog = load_program(code, adapter.name)
    except ProgramError as e:
        problem = f"the program was rejected by the loader: {e}"
        return CheckResult(None, None, problem, feedback=_retry_message(problem))
    except Exception as e:  # loader bugs or exotic failures; still the program's fault to the LLM
        problem = f"loading the program failed: {type(e).__name__}: {e}"
        return CheckResult(None, None, problem, feedback=_retry_message(problem))
    try:
        with _deadline(deadline_s):
            res = evaluate(adapter, prog, prog.init_theta())
            report = audit_program(adapter, prog)
    except _EvalTimeout:
        problem = f"evaluating every decision of the game took longer than {deadline_s:.0f}s; make policy calls much cheaper"
        return CheckResult(prog, None, problem, feedback=_retry_message(problem))
    except Exception as e:
        problem = f"evaluation failed: {type(e).__name__}: {e}"
        return CheckResult(prog, None, problem, feedback=_retry_message(problem))
    feedback = contract_feedback(report, adapter) if report.needs_retry else None
    error = None if report.valid else _invalid_reason(report)
    if error is None and not res.valid:  # e.g. OpenSpiel failed; the audit cannot see that
        error = f"evaluating the program at its init parameter values failed: {res.error}"
    return CheckResult(prog, res, error, report, feedback)


@dataclass
class GenResult:
    game: str
    client: str
    sample_index: int
    prompt_version: str
    valid: bool
    error: str | None
    attempts: int  # LLM calls made
    compliant: bool = False  # valid, no numbers outside PARAMS, no unused PARAMS
    final_attempt: int | None = None  # 1-based attempt whose program was kept
    model: str | None = None
    provider: str | None = None
    code_path: str | None = None
    meta_path: str | None = None
    n_params: int | None = None
    expl_init: float | None = None
    expl_init_normalized: float | None = None
    n_repaired: int | None = None
    # audit of the kept program (strategy-quality fields are metrics only)
    repair_frac_init: float | None = None
    repair_frac_max_random: float | None = None
    n_hidden_constants: int | None = None
    unused_params: list[str] | None = None
    ignores_private_info: bool | None = None
    no_effect_params: list[str] | None = None
    attempt_audits: list[dict] = field(default_factory=list)  # one per LLM reply, in order
    cost_usd: float = 0.0  # sum over calls with a known cost
    cost_known: bool = True  # False if some call did not report a cost
    calls: list[dict] = field(default_factory=list)
    final_response: str | None = None  # kept only when no code could be extracted
    spend_cap_hit: bool = False  # the client's spend cap stopped this conversation

    def to_dict(self) -> dict:
        return asdict(self)


def _call_record(resp: LLMResponse) -> dict:
    return {
        "model": resp.model,
        "provider": resp.provider,
        "input_tokens": resp.input_tokens,
        "output_tokens": resp.output_tokens,
        "cost_usd": resp.cost_usd,
        "stop_reason": resp.stop_reason,
        "cached": resp.cached,
    }


def _retry_message(problem: str) -> str:
    # For problems found before the audit can run (no code, load errors, timeouts).
    return (
        f"Your program could not be used: {problem}\n\n"
        "Please fix this and reply with the corrected complete program in exactly one ```python block."
    )


def _attempt_record(index: int, code: str | None, checked: CheckResult | None, problem: str | None) -> dict:
    rec = {"attempt": index, "has_code": code is not None, "valid": bool(checked and checked.valid), "error": problem}
    if checked is not None and checked.audit is not None:
        rec.update(checked.audit.summary())
    rec["retry_requested"] = None  # filled in once we know whether another call followed
    return rec


@dataclass
class Conversation:
    """One prompt plus up to max_attempts - 1 contract-only retries."""

    calls: list[dict] = field(default_factory=list)
    tries: list[tuple[str | None, CheckResult | None, str | None]] = field(default_factory=list)  # (code, check, problem)
    audits: list[dict] = field(default_factory=list)
    text: str = ""  # the last reply
    llm_error: str | None = None
    spend_cap_hit: bool = False
    model: str | None = None
    provider: str | None = None


def converse(
    client: LLMClient,
    system: str,
    user: str,
    sample_index: int,
    max_attempts: int,
    check: Callable[[str], CheckResult],
    max_tokens: int = 16000,
) -> Conversation:
    """Ask, check the reply, and feed contract violations back until valid. Never raises.

    Only contract violations are fed back: strategy quality is never
    mentioned, so retries cannot leak evaluation results to the LLM.
    """
    conv = Conversation()
    messages = [Message("user", user)]
    # Only the caching client distinguishes samples of the same prompt.
    kwargs = {"sample_index": sample_index} if getattr(client, "accepts_sample_index", False) else {}
    for attempt in range(max_attempts):
        try:
            resp = client.generate(system, messages, max_tokens=max_tokens, **kwargs)
        except SpendCapError as e:
            conv.llm_error, conv.spend_cap_hit = f"llm error: {type(e).__name__}: {e}", True
            break
        except Exception as e:  # LLMError after the client's own retries, or a client bug
            conv.llm_error = f"llm error: {type(e).__name__}: {e}"
            billed = getattr(e, "response", None)
            if billed is not None:  # e.g. thinking used up max_tokens: no text, but paid for
                conv.calls.append(_call_record(billed))
            break
        conv.calls.append(_call_record(resp))
        conv.model, conv.provider = resp.model, resp.provider
        conv.text = text = resp.text or ""
        try:
            code = extract_code(text)
        except ValueError as e:
            code, checked, problem, feedback = None, None, str(e), _retry_message(str(e))
        else:
            checked = check(code)
            problem, feedback = checked.error, checked.feedback
        conv.tries.append((code, checked, problem))
        conv.audits.append(_attempt_record(attempt + 1, code, checked, problem))
        retry = feedback is not None and attempt + 1 < max_attempts
        conv.audits[-1]["retry_requested"] = retry
        if feedback is None:
            break
        if retry:
            messages = messages + [Message("assistant", text), Message("user", feedback)]
    return conv


def finish_result(res: GenResult, conv: Conversation, out_dir: str | Path, stem: str) -> CheckResult | None:
    """Fill `res` from a finished conversation, save out_dir/<stem>.{py,json}; return the kept check.

    The kept program is the last valid attempt, or the last attempt if none is valid.
    """
    res.attempts = len(conv.calls)
    res.calls = conv.calls
    res.attempt_audits = conv.audits
    res.model, res.provider = conv.model, conv.provider
    res.spend_cap_hit = conv.spend_cap_hit
    tries = conv.tries
    final = next((i for i in reversed(range(len(tries))) if tries[i][1] is not None and tries[i][1].valid), None)
    if final is None and tries:
        final = len(tries) - 1
    code, checked, problem = tries[final] if final is not None else (None, None, None)
    res.final_attempt = None if final is None else final + 1
    res.valid = checked is not None and checked.valid
    res.error = None if res.valid else (problem or conv.llm_error)

    if checked is not None and checked.program is not None:
        res.n_params = len(checked.program.params)
    if checked is not None and checked.eval is not None:
        res.expl_init = checked.eval.exploitability
        res.expl_init_normalized = checked.eval.normalized
        res.n_repaired = checked.eval.n_repaired
    if checked is not None and checked.audit is not None:
        a = checked.audit
        res.compliant = a.compliant
        res.repair_frac_init, res.repair_frac_max_random = a.repair_frac_init, a.repair_frac_max_random
        res.n_hidden_constants, res.unused_params = len(a.hidden_constants), list(a.unused_params)
        res.ignores_private_info, res.no_effect_params = a.ignores_private_info, a.no_effect_params
    known = [c["cost_usd"] for c in res.calls if c["cost_usd"] is not None]
    res.cost_usd = float(sum(known))
    res.cost_known = len(known) == len(res.calls)
    if code is None and conv.text:
        res.final_response = conv.text

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if code is not None:
        (out / f"{stem}.py").write_text(code)
        res.code_path = str((out / f"{stem}.py").resolve())
    else:
        (out / f"{stem}.py").unlink(missing_ok=True)  # never leave an older run's program behind
    res.meta_path = str((out / f"{stem}.json").resolve())
    (out / f"{stem}.json").write_text(json.dumps(_jsonable(res.to_dict()), indent=2) + "\n")
    return checked


def generate_program(
    client: LLMClient,
    adapter: GameAdapter,
    sample_index: int,
    out_dir: str | Path,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    *,
    check: Callable[[str], CheckResult] | None = None,
    max_tokens: int = 16000,
    example_program_path: str | Path | None = None,
    stem: str | None = None,
) -> GenResult:
    """Generate, check and save one program as out_dir/sample_{i:03d}.{py,json}. Never raises.

    `check` validates code (default: check_program in this thread); generate_many
    passes one that defers to the main thread. `stem` overrides the file name.
    """
    check = check or (lambda code: check_program(code, adapter))
    system, user = build_prompt(adapter, example_program_path or default_example_path(adapter.name))
    res = GenResult(
        game=adapter.name,
        client=getattr(client, "name", type(client).__name__),
        sample_index=sample_index,
        prompt_version=PROMPT_VERSION,
        valid=False,
        error=None,
        attempts=0,
    )
    conv = converse(client, system, user, sample_index, max_attempts, check, max_tokens)
    finish_result(res, conv, out_dir, stem or f"sample_{sample_index:03d}")
    return res


def _jsonable(x):
    # inf/nan are not valid JSON; the penalty and failure paths can produce them.
    if isinstance(x, float) and not math.isfinite(x):
        return str(x)
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_jsonable(v) for v in x]
    return x


class MainThreadExecutor:
    """Run callables on the main thread on behalf of worker threads.

    Program checks and leak reports execute LLM-written policies, whose
    per-call timeout uses SIGALRM and so only works on the main thread.
    Workers call `run(fn, ...)`, which blocks until the main thread, inside
    `serve_until`, has executed it. Called on the main thread, `run` simply
    calls fn.
    """

    def __init__(self) -> None:
        self._requests: queue.Queue[tuple[Callable, tuple, dict, Future]] = queue.Queue()

    def run(self, fn: Callable, *args, **kwargs):
        if threading.current_thread() is threading.main_thread():
            return fn(*args, **kwargs)
        fut: Future = Future()
        self._requests.put((fn, args, kwargs, fut))
        return fut.result()

    def serve_until(self, futures: list[Future]) -> None:
        # A worker only finishes after its requests are answered, so once every
        # future is done no request can still be waiting in the queue.
        while not all(f.done() for f in futures):
            try:
                fn, args, kwargs, fut = self._requests.get(timeout=0.05)
            except queue.Empty:
                continue
            try:
                fut.set_result(fn(*args, **kwargs))
            except BaseException as e:  # never leave a worker blocked
                fut.set_exception(e)
                if not isinstance(e, Exception):
                    raise


def generate_many(
    client: LLMClient,
    game: str,
    n: int,
    out_dir: str | Path,
    workers: int = 4,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    max_tokens: int = 16000,
) -> list[GenResult]:
    """Generate samples 0..n-1 for `game`; LLM calls in threads, checks on this thread."""
    adapter = get_adapter(game)
    main = MainThreadExecutor()

    def check_on_main(code: str) -> CheckResult:
        # Looked up at call time so tests can patch check_program.
        return main.run(lambda: check_program(code, adapter))

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = [
            pool.submit(
                generate_program, client, adapter, i, out_dir, max_attempts, check=check_on_main, max_tokens=max_tokens
            )
            for i in range(n)
        ]
        main.serve_until(futures)
    return [f.result() for f in futures]
