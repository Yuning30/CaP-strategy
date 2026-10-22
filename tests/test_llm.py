"""LLM client tests. No network: SDK clients are replaced by fakes or by
httpx2 MockTransports that capture the outgoing request."""

from __future__ import annotations

import json
from types import SimpleNamespace

import anthropic
import httpx2
import openai
import pytest

from capstrat.llm import (
    AnthropicClient,
    CachedClient,
    FakeClient,
    LLMClient,
    LLMError,
    LLMResponse,
    Message,
    OpenAICompatClient,
    make_client,
)
from capstrat.llm.anthropic_client import FALLBACK_BETA, cost_usd

MSGS = [Message("user", "Write a Kuhn poker policy.")]


@pytest.fixture(autouse=True)
def _no_real_keys(monkeypatch):
    # Guard against a stray real key ever being picked up by a test.
    for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "OPENROUTER_API_KEY", "OLLAMA_API_KEY"):
        monkeypatch.delenv(var, raising=False)


# --------------------------------------------------------------------------- Anthropic


def _block(type_, **kw):
    return SimpleNamespace(type=type_, **kw)


def _final_message(content, stop_reason="end_turn", model="claude-opus-5-5", stop_details=None, in_tok=1000, out_tok=500):
    usage = SimpleNamespace(input_tokens=in_tok, output_tokens=out_tok, iterations=None)
    return SimpleNamespace(
        id="msg_1", model=model, content=content, stop_reason=stop_reason, stop_details=stop_details, usage=usage
    )


class _FakeStream:
    def __init__(self, final):
        self.final = final

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get_final_message(self):
        return self.final


class _FakeMessagesAPI:
    def __init__(self, final=None, error=None):
        self.final, self.error, self.calls = final, error, []

    def stream(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return _FakeStream(self.final)


class FakeAnthropicSDK:
    def __init__(self, final=None, error=None):
        self.messages = _FakeMessagesAPI(final, error)
        self.beta = SimpleNamespace(messages=_FakeMessagesAPI(final, error))


def _ok_final():
    return _final_message([_block("thinking", thinking="hmm"), _block("text", text="def policy"), _block("text", text="(obs, theta): ...")])


def test_anthropic_request_shape_with_fallbacks():
    sdk = FakeAnthropicSDK(_ok_final())
    client = AnthropicClient(client=sdk)
    resp = client.generate("sys", MSGS)

    assert sdk.messages.calls == []  # fallbacks need the beta surface
    (kw,) = sdk.beta.messages.calls
    assert kw["model"] == "claude-opus-5-5"
    assert kw["thinking"] == {"type": "adaptive"}
    assert kw["output_config"] == {"effort": "high"}
    assert kw["fallbacks"] == "default"
    assert kw["betas"] == [FALLBACK_BETA] == ["server-side-fallback-2026-07-01"]
    assert kw["max_tokens"] == 16000
    assert kw["system"] == "sys"
    assert kw["messages"] == [{"role": "user", "content": "Write a Kuhn poker policy."}]
    for banned in ("temperature", "top_p", "top_k"):
        assert banned not in kw

    assert resp.text == "def policy(obs, theta): ..."  # thinking block skipped
    assert resp.provider == "anthropic" and resp.model == "claude-opus-5-5"
    assert (resp.input_tokens, resp.output_tokens) == (1000, 500)
    assert resp.cost_usd == pytest.approx(1000 * 4 / 1e6 + 500 * 20 / 1e6)
    assert resp.stop_reason == "end_turn"
    assert client.name == "anthropic:claude-opus-5-5"


def test_anthropic_fallbacks_disabled_and_model_unmodified():
    sdk = FakeAnthropicSDK(_ok_final())
    client = AnthropicClient("claude-sonnet-5-5", effort="low", fallbacks=False, client=sdk)
    client.generate("sys", MSGS, max_tokens=2000)
    assert sdk.beta.messages.calls == []
    (kw,) = sdk.messages.calls
    assert kw["model"] == "claude-sonnet-5-5"
    assert kw["output_config"] == {"effort": "low"}
    assert kw["max_tokens"] == 2000
    assert "fallbacks" not in kw and "betas" not in kw


def test_anthropic_haiku_gets_no_server_fallback():
    sdk = FakeAnthropicSDK(_ok_final())
    AnthropicClient("claude-haiku-5-5", client=sdk).generate("sys", MSGS)
    (kw,) = sdk.messages.calls
    assert "fallbacks" not in kw and kw["model"] == "claude-haiku-5-5"


def test_anthropic_refusal_raises_with_category():
    final = _final_message([], stop_reason="refusal", stop_details=SimpleNamespace(category="cyber"))
    with pytest.raises(LLMError, match="refus.*cyber"):
        AnthropicClient(client=FakeAnthropicSDK(final)).generate("sys", MSGS)


def test_anthropic_refusal_without_details_and_empty_text():
    with pytest.raises(LLMError, match="category=None"):
        AnthropicClient(client=FakeAnthropicSDK(_final_message([], stop_reason="refusal"))).generate("s", MSGS)
    only_thinking = _final_message([_block("thinking", thinking="...")], stop_reason="max_tokens")
    with pytest.raises(LLMError, match="no text"):
        AnthropicClient(client=FakeAnthropicSDK(only_thinking)).generate("s", MSGS)


def test_anthropic_cost_table():
    assert cost_usd("claude-opus-5-5", 1_000_000, 1_000_000) == pytest.approx(24.0)
    assert cost_usd("claude-sonnet-5-5", 2_000_000, 500_000) == pytest.approx(4.0 + 5.0)
    assert cost_usd("claude-haiku-5-5", 1_000_000, 1_000_000) == pytest.approx(0.60)
    assert cost_usd("claude-opus-4-8", 10, 10) is None


def test_anthropic_sdk_errors_become_llm_errors():
    req = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    err = anthropic.RateLimitError("slow down", response=httpx2.Response(429, request=req), body=None)
    with pytest.raises(LLMError, match="rate limited"):
        AnthropicClient(client=FakeAnthropicSDK(error=err)).generate("s", MSGS)
    conn = anthropic.APIConnectionError(request=req)
    with pytest.raises(LLMError, match="connection"):
        AnthropicClient(client=FakeAnthropicSDK(error=conn)).generate("s", MSGS)


def _sse(events):
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode()


def test_anthropic_wire_request_through_real_sdk():
    """Drive the real SDK against a mock transport to check what goes on the wire."""
    seen = {}
    events = [
        {"type": "message_start", "message": {"id": "msg_1", "type": "message", "role": "assistant",
         "model": "claude-opus-5-5", "content": [], "stop_reason": None, "stop_sequence": None,
         "usage": {"input_tokens": 12, "output_tokens": 1}}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": "", "signature": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "plan"}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "sig"}},
        {"type": "content_block_stop", "index": 0},
        {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "PARAMS = {}"}},
        {"type": "content_block_stop", "index": 1},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None}, "usage": {"output_tokens": 40}},
        {"type": "message_stop"},
    ]

    def handler(request):
        seen["headers"] = dict(request.headers)
        seen["body"] = json.loads(request.content)
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=_sse(events))

    sdk = anthropic.Anthropic(
        api_key="test-key", max_retries=0, http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler))
    )
    resp = AnthropicClient(client=sdk).generate("sys", MSGS)

    body = seen["body"]
    assert body["model"] == "claude-opus-5-5"
    assert body["thinking"] == {"type": "adaptive"}
    assert body["output_config"] == {"effort": "high"}
    assert body["fallbacks"] == "default"
    assert body["stream"] is True
    assert not {"temperature", "top_p", "top_k"} & body.keys()
    assert FALLBACK_BETA in seen["headers"]["anthropic-beta"]
    assert resp.text == "PARAMS = {}"
    assert (resp.input_tokens, resp.output_tokens) == (12, 40)


# --------------------------------------------------------------------------- OpenAI-compatible


class _FakeCompletions:
    def __init__(self, completion=None, error=None):
        self.completion, self.error, self.calls = completion, error, []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.completion


def _fake_openai(completion=None, error=None):
    return SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions(completion, error)))


def _completion(content="hello", extra=None, usage_extra=None, model="qwen/qwen3-coder"):
    from openai.types.chat import ChatCompletion

    data = {
        "id": "gen-1", "object": "chat.completion", "created": 1, "model": model,
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content}}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120, **(usage_extra or {})},
        **(extra or {}),
    }
    return ChatCompletion.model_validate(data)


def test_openrouter_preset_and_pinning_payload():
    c = OpenAICompatClient.openrouter("qwen/qwen3-coder", provider_order=["deepinfra", "together"])
    assert c.base_url == "https://openrouter.ai/api/v1"
    assert c.api_key_env == "OPENROUTER_API_KEY"
    assert c.name == "openrouter:qwen/qwen3-coder"

    c._client = fake = _fake_openai(_completion())
    c.generate("sys", MSGS, max_tokens=500)
    (kw,) = fake.chat.completions.calls
    assert kw["model"] == "qwen/qwen3-coder"
    assert kw["max_tokens"] == 500
    assert kw["messages"][0] == {"role": "system", "content": "sys"}
    assert kw["messages"][1] == {"role": "user", "content": "Write a Kuhn poker policy."}
    assert kw["extra_body"]["provider"] == {"order": ["deepinfra", "together"], "allow_fallbacks": False}
    assert "temperature" not in kw and "temperature" not in kw["extra_body"]


def test_openrouter_no_pinning_and_temperature_passthrough():
    c = OpenAICompatClient.openrouter("m", extra_body={"temperature": 0.3}, client=_fake_openai(_completion()))
    c.generate("sys", MSGS)
    (kw,) = c._client.chat.completions.calls
    assert kw["extra_body"] == {"temperature": 0.3}

    plain = OpenAICompatClient.openrouter("m", client=_fake_openai(_completion()))
    plain.generate("sys", MSGS)
    assert "extra_body" not in plain._client.chat.completions.calls[0]


def test_openrouter_cost_and_provider_extraction():
    meta = {"endpoints": {"total": 2, "available": [
        {"provider": "Together", "model": "m", "selected": False},
        {"provider": "DeepInfra", "model": "m", "selected": True}]}}
    comp = _completion(extra={"openrouter_metadata": meta}, usage_extra={"cost": 0.0012})
    r = OpenAICompatClient.openrouter("m", client=_fake_openai(comp)).generate("s", MSGS)
    assert r.provider == "DeepInfra"
    assert r.cost_usd == pytest.approx(0.0012)
    assert (r.input_tokens, r.output_tokens, r.stop_reason) == (100, 20, "stop")
    assert r.model == "qwen/qwen3-coder"

    top = _completion(extra={"provider": "Fireworks"})
    assert OpenAICompatClient.openrouter("m", client=_fake_openai(top)).generate("s", MSGS).provider == "Fireworks"


def test_openrouter_fallbacks_when_fields_absent():
    r = OpenAICompatClient.openrouter("m", client=_fake_openai(_completion())).generate("s", MSGS)
    assert r.provider == "openrouter" and r.cost_usd is None


def test_ollama_preset():
    c = OpenAICompatClient.ollama("qwen2.5-coder:7b")
    assert c.base_url == "http://localhost:11434/v1"
    assert c.name == "ollama:qwen2.5-coder:7b"
    sdk = c._sdk()  # builds with a dummy key; no request is made
    assert str(sdk.base_url).rstrip("/") == "http://localhost:11434/v1"
    c._fetch_ps = lambda: None  # no network: the context guard sees no loaded model
    c._client = _fake_openai(_completion(extra={"provider": "ignored"}))
    r = c.generate("s", MSGS)
    assert r.provider == "ollama" and r.cost_usd is None
    assert "extra_body" not in c._client.chat.completions.calls[0]


def _ps(ctx):
    return {"models": [{"name": "qwen2.5-coder:7b", "model": "qwen2.5-coder:7b", "context_length": ctx}]}


def test_ollama_context_guard_warns_before_truncation():
    c = OpenAICompatClient.ollama("qwen2.5-coder:7b")
    c._fetch_ps = lambda: _ps(4096)
    c._client = _fake_openai(_completion())
    big = [Message("user", "x" * 30_000)]  # ~10K tokens at 3 chars/token
    with pytest.warns(RuntimeWarning, match="OLLAMA_CONTEXT_LENGTH"):
        c.generate("s", big)
    assert c.server_context_length() == 4096


def test_ollama_context_guard_strict_fails_and_large_window_passes(recwarn):
    strict = OpenAICompatClient.ollama("qwen2.5-coder:7b", strict_context=True)
    strict._fetch_ps = lambda: _ps(4096)
    strict._client = _fake_openai(_completion())
    with pytest.raises(LLMError, match="context window"):
        strict.generate("s", [Message("user", "x" * 30_000)])
    assert strict._client.chat.completions.calls == []  # nothing was sent
    ok = OpenAICompatClient.ollama("qwen2.5-coder:7b")
    ok._fetch_ps = lambda: _ps(32768)
    ok._client = _fake_openai(_completion())
    ok.generate("s", [Message("user", "x" * 30_000)])
    assert not [w for w in recwarn if issubclass(w.category, RuntimeWarning)]


def test_openrouter_missing_key_raises_on_use():
    c = OpenAICompatClient.openrouter("m")
    with pytest.raises(LLMError, match="OPENROUTER_API_KEY"):
        c.generate("s", MSGS)


def test_openai_compat_empty_content_and_api_errors():
    with pytest.raises(LLMError, match="empty content"):
        OpenAICompatClient.openrouter("m", client=_fake_openai(_completion(content=""))).generate("s", MSGS)
    req = httpx2.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    err = openai.APIStatusError("boom", response=httpx2.Response(502, request=req), body=None)
    with pytest.raises(LLMError, match="502"):
        OpenAICompatClient.openrouter("m", client=_fake_openai(error=err)).generate("s", MSGS)


def test_openrouter_wire_request_through_real_sdk(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["headers"] = dict(request.headers)
        seen["body"] = json.loads(request.content)
        payload = _completion(usage_extra={"cost": 0.5}, extra={"provider": "Together"}).model_dump()
        return httpx2.Response(200, json=payload)

    real_openai = openai.OpenAI

    def openai_with_mock_transport(**kwargs):
        # Let the client build its own SDK object, but route it to the mock.
        return real_openai(
            **kwargs, max_retries=0, http_client=openai.DefaultHttpxClient(transport=httpx2.MockTransport(handler))
        )

    monkeypatch.setattr(openai, "OpenAI", openai_with_mock_transport)
    c = OpenAICompatClient.openrouter("qwen/qwen3-coder", provider_order=["together"])
    r = c.generate("sys", MSGS)
    assert seen["headers"]["authorization"] == "Bearer test-key"
    assert seen["url"] == "https://openrouter.ai/api/v1/chat/completions"
    assert seen["body"]["provider"] == {"order": ["together"], "allow_fallbacks": False}
    assert "temperature" not in seen["body"]
    assert seen["headers"]["x-openrouter-metadata"] == "enabled"
    assert (r.provider, r.cost_usd) == ("Together", 0.5)


# --------------------------------------------------------------------------- Fake


def test_fake_client_list_and_exhaustion():
    f = FakeClient(["a", "b"])
    assert [f.generate("s", MSGS).text for _ in range(2)] == ["a", "b"]
    assert f.calls == 2
    r = FakeClient(["x"]).generate("s", MSGS)
    assert (r.provider, r.model) == ("fake", "fake")
    with pytest.raises(LLMError, match="exhausted"):
        f.generate("s", MSGS)


def test_fake_client_callable():
    f = FakeClient(lambda system, messages: f"{system}|{messages[-1].content}")
    assert f.generate("S", [Message("user", "u")]).text == "S|u"
    assert f.calls == 1


# --------------------------------------------------------------------------- Cache


def test_cached_client_miss_then_hit(tmp_path):
    inner = FakeClient(["first", "second", "third"])
    log = tmp_path / "logs" / "calls.jsonl"
    c = CachedClient(inner, tmp_path / "cache", log)
    assert c.name == "fake" and CachedClient.accepts_sample_index

    r1 = c.generate("sys", MSGS)
    r2 = c.generate("sys", MSGS)
    assert inner.calls == 1
    assert (r1.text, r1.cached) == ("first", False)
    assert (r2.text, r2.cached) == ("first", True)

    lines = [json.loads(line) for line in log.read_text().splitlines()]
    assert [line["cached"] for line in lines] == [False, True]
    assert lines[0]["key"] == lines[1]["key"]
    assert set(lines[0]) == {"timestamp", "client", "model", "provider", "input_tokens", "output_tokens",
                             "cost_usd", "cached", "stop_reason", "key"}
    assert "Kuhn" not in log.read_text()  # no prompt text in the log


def test_cached_client_sample_index_and_settings_change_key(tmp_path):
    inner = FakeClient(["a", "b", "c"])
    c = CachedClient(inner, tmp_path)
    assert c.generate("sys", MSGS, sample_index=0).text == "a"
    assert c.generate("sys", MSGS, sample_index=1).text == "b"
    assert c.generate("sys", MSGS, sample_index=1).text == "b"
    assert c.generate("sys", MSGS, max_tokens=10).text == "c"
    assert inner.calls == 3
    k0 = c.cache_key("sys", MSGS, 16000, 0)
    assert k0 != c.cache_key("sys", MSGS, 16000, 1)

    hi = CachedClient(AnthropicClient(effort="high", client=FakeAnthropicSDK()), tmp_path)
    lo = CachedClient(AnthropicClient(effort="low", client=FakeAnthropicSDK()), tmp_path)
    assert hi.cache_key("s", MSGS, 100, 0) != lo.cache_key("s", MSGS, 100, 0)
    a = CachedClient(OpenAICompatClient.openrouter("m", provider_order=["x"]), tmp_path)
    b = CachedClient(OpenAICompatClient.openrouter("m", provider_order=["y"]), tmp_path)
    assert a.cache_key("s", MSGS, 100, 0) != b.cache_key("s", MSGS, 100, 0)


def test_cached_client_roundtrips_metadata(tmp_path):
    sdk = FakeAnthropicSDK(_ok_final())
    c = CachedClient(AnthropicClient(client=sdk), tmp_path)
    miss = c.generate("s", MSGS)
    hit = c.generate("s", MSGS)
    assert len(sdk.beta.messages.calls) == 1
    assert isinstance(hit, LLMResponse) and hit.cached
    assert (hit.text, hit.model, hit.cost_usd, hit.input_tokens) == (miss.text, miss.model, miss.cost_usd, miss.input_tokens)


# --------------------------------------------------------------------------- make_client


def test_make_client_kinds(tmp_path):
    a = make_client({"client": "anthropic", "model": "claude-opus-5-5", "effort": "high"})
    assert isinstance(a, AnthropicClient) and a.name == "anthropic:claude-opus-5-5" and a.effort == "high"

    o = make_client({"client": "openrouter", "model": "qwen/qwen3-coder", "provider_order": ["deepinfra"]})
    assert isinstance(o, OpenAICompatClient) and o.name == "openrouter:qwen/qwen3-coder"
    assert o.provider_order == ["deepinfra"]

    ol = make_client({"client": "ollama", "model": "qwen2.5-coder:7b"})
    assert ol.name == "ollama:qwen2.5-coder:7b" and ol.base_url == "http://localhost:11434/v1"

    f = make_client({"client": "fake", "responses": ["x"]})
    assert isinstance(f, FakeClient) and f.name == "fake"

    cached = make_client({"client": "fake", "responses": ["y"]}, cache_dir=tmp_path / "c", log_path=tmp_path / "l.jsonl")
    assert isinstance(cached, CachedClient) and cached.name == "fake"
    assert cached.generate("s", MSGS, sample_index=3).text == "y"
    assert (tmp_path / "l.jsonl").exists()

    with pytest.raises(ValueError):
        make_client({"client": "nope"})


class _PricedClient(LLMClient):
    name = "priced"

    def __init__(self, cost):
        self.cost, self.calls = cost, 0

    def generate(self, system, messages, *, max_tokens=16000):
        self.calls += 1
        return LLMResponse(text=f"r{self.calls}", model="m", provider="p", cost_usd=self.cost)


def test_cached_client_spend_cap_blocks_paid_calls_but_not_cache_hits(tmp_path):
    inner = _PricedClient(cost=0.4)
    client = CachedClient(inner, tmp_path, max_cost_usd=1.0)
    msgs = [Message("user", "hi")]
    for i in range(3):  # 0.4 + 0.4 + 0.4: the third call starts below the cap and overshoots it
        client.generate("s", msgs, sample_index=i)
    with pytest.raises(LLMError, match="spend cap"):
        client.generate("s", msgs, sample_index=3)
    assert inner.calls == 3
    assert client.generate("s", msgs, sample_index=0).cached  # cached responses stay free
    assert client.spent_usd == pytest.approx(1.2)


def test_make_client_passes_spend_cap(tmp_path):
    client = make_client({"client": "fake", "responses": ["x"], "max_cost_usd": 0.5}, cache_dir=tmp_path)
    assert client.max_cost_usd == 0.5
    with pytest.raises(ValueError, match="cache_dir"):
        make_client({"client": "fake", "responses": ["x"], "max_cost_usd": 0.5})


# ------------------------------------------------- billed failures count toward spend


def test_anthropic_no_text_error_carries_billed_usage():
    # Haiku spent all of max_tokens thinking: no text, but 16K output tokens billed.
    final = _final_message(
        [_block("thinking", thinking="...")], stop_reason="max_tokens", model="claude-haiku-5-5", in_tok=6000, out_tok=16000
    )
    with pytest.raises(LLMError, match="no text") as info:
        AnthropicClient("claude-haiku-5-5", client=FakeAnthropicSDK(final)).generate("s", MSGS)
    billed = info.value.response
    assert billed is not None and billed.output_tokens == 16000
    assert billed.cost_usd == pytest.approx((6000 * 0.10 + 16000 * 0.50) / 1e6)


class _FailingPricedClient(LLMClient):
    name = "failing"

    def __init__(self, cost):
        self.cost, self.calls = cost, 0

    def generate(self, system, messages, *, max_tokens=16000):
        self.calls += 1
        billed = LLMResponse(text="", model="m", provider="p", output_tokens=max_tokens, cost_usd=self.cost)
        raise LLMError("response had no text (stop_reason=max_tokens)", billed)


def test_cached_client_counts_logs_and_never_caches_billed_failures(tmp_path):
    inner = _FailingPricedClient(cost=0.6)
    log = tmp_path / "calls.jsonl"
    client = CachedClient(inner, tmp_path / "cache", log, max_cost_usd=1.0)
    for _ in range(2):  # not cached, so the same prompt is retried (and billed) again
        with pytest.raises(LLMError, match="no text"):
            client.generate("s", MSGS)
    assert inner.calls == 2 and client.spent_usd == pytest.approx(1.2)
    lines = [json.loads(l) for l in log.read_text().splitlines()]
    assert [l["cost_usd"] for l in lines] == [0.6, 0.6] and all("no text" in l["error"] for l in lines)
    with pytest.raises(LLMError, match="spend cap"):  # failures alone exhausted the cap
        client.generate("s", MSGS)
    assert inner.calls == 2
