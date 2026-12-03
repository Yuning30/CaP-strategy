"""Explicit compatible-endpoint prices, entirely with mocked completions."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from capstrat.llm import CachedClient, LLMError, Message, OpenAICompatClient, SpendCapError, make_client


MESSAGES = [Message("user", "Write a strategy.")]
RATES = {"input_price_per_million": 2.0, "output_price_per_million": 8.0}
ABSENT = object()


def _completion(*, text="def policy(obs, theta): ...", incoming=1000, outgoing=500, cost=ABSENT):
    usage = SimpleNamespace(prompt_tokens=incoming, completion_tokens=outgoing)
    if cost is not ABSENT:
        usage.cost = cost
    return SimpleNamespace(
        id="priced-response", model="test-model", usage=usage,
        choices=[SimpleNamespace(message=SimpleNamespace(content=text), finish_reason="stop")],
    )


class MockCompletions:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.response


def _client(response=None, **overrides):
    calls = MockCompletions(response if response is not None else _completion())
    sdk = SimpleNamespace(chat=SimpleNamespace(completions=calls))
    return OpenAICompatClient(
        "test-model", "https://api.example.invalid/v1", "UNUSED_TEST_KEY",
        client=sdk, **{**RATES, **overrides},
    ), calls


@pytest.mark.parametrize("rates", [
    {"input_price_per_million": None},
    {"output_price_per_million": None},
    {"input_price_per_million": -1},
    {"input_price_per_million": float("inf")},
    {"output_price_per_million": float("nan")},
    {"output_price_per_million": True},
    {"input_price_per_million": "2.0"},
])
def test_invalid_rates_refused_before_any_request(rates):
    with pytest.raises(ValueError, match="price_per_million"):
        _client(**rates)


def test_token_cost_records_basis_and_does_not_change_request():
    client, calls = _client()
    response = client.generate("system", MESSAGES, max_tokens=16000)
    assert response.cost_usd == pytest.approx(0.006)
    assert response.raw == {
        "id": "priced-response", "cost_basis": "configured_token_prices",
        "configured_prices_per_million": {"input": 2.0, "output": 8.0},
    }
    assert calls.calls == [{
        "model": "test-model", "messages": [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "Write a strategy."},
        ], "max_tokens": 16000,
    }]


@pytest.mark.parametrize("reported", [0.0, 0.012])
def test_reported_cost_overrides_configured_prices(reported):
    client, _ = _client(_completion(cost=reported))
    response = client.generate("system", MESSAGES)
    assert response.cost_usd == reported
    assert response.raw["cost_basis"] == "provider_reported"


def test_explicit_zero_prices_and_free_endpoints_remain_zero_cost():
    client, _ = _client(input_price_per_million=0, output_price_per_million=0)
    assert client.generate("system", MESSAGES).cost_usd == 0
    free, _ = _client(_completion(incoming=None, outgoing=None))
    free.is_paid = False
    response = free.generate("system", MESSAGES)
    assert response.cost_usd == 0
    assert response.raw["cost_basis"] == "free_endpoint"


def test_absent_prices_preserve_legacy_unknown_paid_accounting():
    client, _ = _client(input_price_per_million=None, output_price_per_million=None)
    response = client.generate("system", MESSAGES)
    assert response.cost_usd is None
    assert response.raw == {"id": "priced-response"}


@pytest.mark.parametrize("response", [
    _completion(incoming=None),
    _completion(outgoing=-1),
    _completion(incoming=True),
    _completion(outgoing=1.5),
    _completion(cost=float("nan")),
    _completion(cost=float("inf")),
    _completion(cost=-0.1),
    _completion(cost=True),
])
def test_unknown_accounting_logs_once_then_blocks_without_repeating_usage(tmp_path, response):
    client, calls = _client(response)
    log = tmp_path / "calls.jsonl"
    cached = CachedClient(client, tmp_path / "cache", log, max_cost_usd=0.01)
    with pytest.raises(LLMError, match="accounting error") as first:
        cached.generate("system", MESSAGES)
    assert first.value.response.cost_usd is None
    assert first.value.response.raw["cost_basis"] == "unknown"
    assert first.value.response.raw["accounting_error"]
    with pytest.raises(SpendCapError, match="accounting unavailable") as second:
        cached.generate("system", MESSAGES, sample_index=1)
    assert second.value.response is None
    assert len(calls.calls) == 1
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(rows) == 1
    assert rows[0]["cost_usd"] is None
    assert "accounting error" in rows[0]["error"]
    assert not list((tmp_path / "cache").glob("*.json"))


def test_missing_usage_stops_instead_of_defaulting_to_zero():
    response = _completion()
    response.usage = None
    client, _ = _client(response)
    with pytest.raises(LLMError, match="missing or invalid") as error:
        client.generate("system", MESSAGES)
    assert error.value.response.cost_usd is None


def test_nonfinite_calculated_cost_stops():
    client, _ = _client(input_price_per_million=1e308)
    with pytest.raises(LLMError, match="non-finite cost"):
        client.generate("system", MESSAGES)


@pytest.mark.parametrize("failure", ["empty", "no_choices", "provider_error"])
def test_billed_failures_retain_configured_cost_and_consume_cap(tmp_path, failure):
    response = _completion(text="" if failure == "empty" else "code")
    if failure == "no_choices":
        response.choices = []
    if failure == "provider_error":
        response.error = {"message": "upstream failure"}
    client, calls = _client(response)
    cached = CachedClient(client, tmp_path / "cache", max_cost_usd=0.005)
    with pytest.raises(LLMError) as error:
        cached.generate("system", MESSAGES)
    assert error.value.response.cost_usd == pytest.approx(0.006)
    assert cached.spent_usd == pytest.approx(0.006)
    with pytest.raises(SpendCapError):
        cached.generate("system", MESSAGES, sample_index=1)
    assert len(calls.calls) == 1


def test_rate_changes_preserve_generation_cache_and_historical_cost(tmp_path):
    old, old_calls = _client()
    cached = CachedClient(old, tmp_path / "cache", max_cost_usd=1)
    original = cached.generate("system", MESSAGES)
    current, current_calls = _client(input_price_per_million=20, output_price_per_million=80)
    rerun = CachedClient(current, tmp_path / "cache", max_cost_usd=1)
    assert old.cache_key_fields() == current.cache_key_fields()
    response = rerun.generate("system", MESSAGES)
    assert response.cached
    assert response.cost_usd == original.cost_usd
    assert response.raw == original.raw
    assert rerun.spent_usd == 0
    assert len(old_calls.calls) == 1
    assert current_calls.calls == []
    # Even an accounting-blocked instance can serve an already paid cache hit.
    current._accounting_failure = "missing usage in a different call"
    assert rerun.generate("system", MESSAGES).cached


def test_factory_accepts_rates_without_credentials_or_network(tmp_path):
    wrapped = make_client({
        "client": "openai_compat", "model": "test-model", "base_url": "https://api.example.invalid/v1",
        "api_key_env": "UNUSED_TEST_KEY", "paid": True, "max_cost_usd": 1, **RATES,
    }, cache_dir=tmp_path)
    assert wrapped.inner.input_price_per_million == 2
    assert wrapped.inner.output_price_per_million == 8
    assert wrapped.inner.is_paid


def test_shipped_profiles_keep_existing_model_request_settings(tmp_path):
    root = Path(__file__).resolve().parents[1]
    local = yaml.safe_load((root / "configs/models/qwen27b_local.yaml").read_text())
    task2 = yaml.safe_load((root / "configs/task2_qwen_e1.yaml").read_text())
    assert local["client"] == task2["client"]
    haiku = yaml.safe_load((root / "configs/models/haiku.yaml").read_text())
    existing = yaml.safe_load((root / "configs/task0_haiku_smoke.yaml").read_text())
    for key in ("client", "model", "effort"):
        assert haiku["client"][key] == existing["client"][key]
    assert haiku["generation"] == {"max_tokens": 16000, "max_tokens_revise": 32000}
    for profile in (local, haiku):
        assert profile["schema_version"] == 1
        make_client(profile["client"], cache_dir=tmp_path / profile["label"])
