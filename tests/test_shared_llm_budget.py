"""Exercise shared accounting with real spawned processes and controlled gates."""

import json
import multiprocessing
from contextlib import contextmanager

import pytest

from capstrat.llm.base import LLMClient, LLMError, LLMResponse, Message
from capstrat.llm.cache import CachedClient, SharedSpendBudget


MESSAGES = [Message("user", "A fixed request")]


class CountingClient(LLMClient):
    name = "shared-budget-test"

    def __init__(self, stats, *, mode="success", cost=0.25, entered=None, release=None, tag=0):
        self.stats, self.mode, self.cost = stats, mode, cost
        self.entered, self.release, self.tag = entered, release, tag

    def generate(self, system, messages, *, max_tokens=16000):
        with self.stats["lock"]:
            self.stats["calls"].value += 1
            self.stats["active"].value += 1
            self.stats["peak"].value = max(self.stats["peak"].value, self.stats["active"].value)
        try:
            if self.entered is not None:
                self.entered.put(self.tag)
            if self.release is not None and not self.release.wait(30):
                raise RuntimeError("test release gate timed out")
            response = LLMResponse("answer", "test-model", "test-provider", cost_usd=self.cost)
            if self.mode == "billed_error":
                raise LLMError("billed refusal", response=response)
            if self.mode == "accounting_error":
                response.cost_usd = None
                response.raw = {"accounting_error": "missing usage", "cost_basis": "unknown"}
                raise LLMError("accounting error", response=response)
            if self.mode == "unexpected_error":
                raise RuntimeError("unbilled failure")
            return response
        finally:
            with self.stats["lock"]:
                self.stats["active"].value -= 1


class ObservedLimiter:
    """Expose attempts before acquire, avoiding sleeps in waiter assertions."""

    def __init__(self, semaphore, attempted):
        self.semaphore, self.attempted = semaphore, attempted

    def __enter__(self):
        self.attempted.put(True)
        self.semaphore.acquire()
        return self

    def __exit__(self, *exc):
        self.semaphore.release()


def _worker(cache_dir, log_path, budget, limiter, stats, result_queue, index, options):
    inner = CountingClient(stats, tag=index, **options)
    # The shared cap is authoritative even if child construction used another cap.
    client = CachedClient(inner, cache_dir, log_path, max_cost_usd=999)
    client.bind_shared_execution(budget, limiter)
    try:
        response = client.generate("system", MESSAGES, sample_index=index)
        outcome = {"status": "ok", "cached": response.cached}
    except Exception as error:
        outcome = {"status": type(error).__name__, "message": str(error)}
    result_queue.put({"index": index, "spent_usd": client.spent_usd, **outcome})


def _setup(tmp_path, *, spent=0.0, cap=None, concurrency=1):
    ctx = multiprocessing.get_context("spawn")
    stats = {name: ctx.Value("i", 0, lock=False) for name in ["calls", "active", "peak"]}
    stats["lock"] = ctx.Lock()
    parent = CachedClient(CountingClient(stats), tmp_path / "cache", tmp_path / "calls.jsonl", cap)
    parent.spent_usd = spent
    budget = SharedSpendBudget.create(ctx, spent_usd=parent.spent_usd, max_cost_usd=parent.max_cost_usd)
    limiter = ctx.BoundedSemaphore(concurrency)
    parent.bind_shared_execution(budget, limiter)
    return ctx, stats, parent, budget, limiter


@contextmanager
def _children(ctx, parent, budget, limiter, stats, jobs):
    results = ctx.Queue()
    children = [
        ctx.Process(
            target=_worker,
            args=(parent.cache_dir, parent.log_path, budget, limiter, stats, results, index, options),
        )
        for index, options in jobs
    ]
    try:
        for child in children:
            child.start()
        yield results
        for child in children:
            child.join(timeout=30)
            assert child.exitcode == 0
    finally:
        for child in children:
            if child.is_alive():
                child.terminate()
            child.join(timeout=5)
        results.close()
        results.join_thread()


def _one(ctx, parent, budget, limiter, stats, index, **options):
    with _children(ctx, parent, budget, limiter, stats, [(index, options)]) as results:
        return results.get(timeout=30)


def test_spawned_success_and_billed_failure_share_cap_and_preserve_stage_spend(tmp_path):
    ctx, stats, parent, budget, limiter = _setup(tmp_path, spent=0.2, cap=1)
    assert _one(ctx, parent, budget, limiter, stats, 0, cost=0.4)["status"] == "ok"
    assert parent.spent_usd == pytest.approx(0.6)
    assert _one(ctx, parent, budget, limiter, stats, 1, cost=0.5, mode="billed_error")["status"] == "LLMError"
    assert parent.spent_usd == pytest.approx(1.1)
    assert _one(ctx, parent, budget, limiter, stats, 2)["status"] == "SpendCapError"
    assert stats["calls"].value == 2
    # A later stage raises the shared threshold, retaining the previous spend.
    parent.max_cost_usd = 2
    result = _one(ctx, parent, budget, limiter, stats, 3, cost=0.3)
    assert result["spent_usd"] == pytest.approx(1.4)
    assert parent.spent_usd == pytest.approx(1.4)
    rows = [json.loads(line) for line in parent.log_path.read_text().splitlines()]
    assert len(rows) == 3 and sum("error" in row for row in rows) == 1
    assert not parent._path(parent.cache_key("system", MESSAGES, 16000, 1)).exists()


def test_waiting_call_checks_cap_after_acquiring_api_slot(tmp_path):
    ctx, stats, parent, budget, limiter = _setup(tmp_path, cap=1)
    attempted = ctx.Queue()
    observed = ObservedLimiter(limiter, attempted)
    limiter.acquire()
    try:
        with _children(ctx, parent, budget, observed, stats, [(0, {})]) as results:
            assert attempted.get(timeout=30)
            parent.spent_usd = 1
            limiter.release()
            result = results.get(timeout=30)
            assert result["status"] == "SpendCapError"
    finally:
        attempted.close()
        attempted.join_thread()
    assert stats["calls"].value == 0
    assert parent.spent_usd == 1


def test_cache_hit_needs_no_slot_or_remaining_budget(tmp_path):
    ctx, stats, parent, budget, limiter = _setup(tmp_path, cap=1)
    assert not parent.generate("system", MESSAGES, sample_index=7).cached
    parent.max_cost_usd = 0
    with budget.lock:
        budget.accounting_failed.value = True
    limiter.acquire()
    try:
        result = _one(ctx, parent, budget, limiter, stats, 7)
    finally:
        limiter.release()
    assert result["status"] == "ok" and result["cached"] is True
    assert parent.spent_usd == 0.25 and stats["calls"].value == 1


def test_spawned_requests_obey_api_concurrency_limit_and_keep_complete_log(tmp_path):
    ctx, stats, parent, budget, limiter = _setup(tmp_path, concurrency=2)
    entered, attempted, release = ctx.Queue(), ctx.Queue(), ctx.Event()
    jobs = [(i, {"entered": entered, "release": release}) for i in range(4)]
    try:
        with _children(ctx, parent, budget, ObservedLimiter(limiter, attempted), stats, jobs) as results:
            # All four callers attempt acquire; only two can reach the API.
            for _ in range(4):
                assert attempted.get(timeout=30)
            first_two = {entered.get(timeout=30), entered.get(timeout=30)}
            assert len(first_two) == 2
            with stats["lock"]:
                assert stats["active"].value == stats["calls"].value == 2
            release.set()
            outcomes = [results.get(timeout=30) for _ in jobs]
            assert all(row["status"] == "ok" for row in outcomes)
    finally:
        release.set()
        for q in [entered, attempted]:
            q.close()
            q.join_thread()
    assert stats["calls"].value == 4 and stats["peak"].value == 2
    assert parent.spent_usd == 1
    rows = [json.loads(line) for line in parent.log_path.read_text().splitlines()]
    assert len(rows) == len({row["key"] for row in rows}) == 4


def test_accounting_failure_blocks_other_workers_without_relogging_usage(tmp_path):
    ctx, stats, parent, budget, limiter = _setup(tmp_path, cap=1)
    assert _one(ctx, parent, budget, limiter, stats, 0, mode="accounting_error")["status"] == "LLMError"
    result = _one(ctx, parent, budget, limiter, stats, 1)
    assert result["status"] == "SpendCapError" and "accounting unavailable" in result["message"]
    assert stats["calls"].value == 1 and parent.spent_usd == 0
    rows = [json.loads(line) for line in parent.log_path.read_text().splitlines()]
    assert len(rows) == 1 and rows[0]["cost_usd"] is None and "error" in rows[0]


def test_unexpected_failure_releases_slot_without_charging(tmp_path):
    ctx, stats, parent, budget, limiter = _setup(tmp_path, cap=1)
    assert _one(ctx, parent, budget, limiter, stats, 0, mode="unexpected_error")["status"] == "RuntimeError"
    assert parent.spent_usd == 0
    assert limiter.acquire(block=False)
    limiter.release()
    assert _one(ctx, parent, budget, limiter, stats, 1)["status"] == "ok"
    assert parent.spent_usd == 0.25
