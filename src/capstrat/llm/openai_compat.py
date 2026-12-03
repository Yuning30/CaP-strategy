"""OpenAI-compatible chat endpoints: OpenRouter, Ollama, and generic servers (vLLM).

OpenRouter specifics (https://openrouter.ai/docs/features/provider-routing,
https://openrouter.ai/docs/use-cases/usage-accounting,
https://openrouter.ai/docs/api-reference/chat-completion):
- provider pinning: body field `provider = {"order": [...], "allow_fallbacks": false}`;
- cost: `usage.cost` (USD) is returned on every response; the old
  `usage: {include: true}` request flag is deprecated and has no effect;
- serving provider: `openrouter_metadata.endpoints.available[selected].provider`
  (and `.attempts[].provider`), opt-in via the `X-OpenRouter-Metadata: enabled`
  header. Some responses also carry an undocumented top-level `provider`.
"""

from __future__ import annotations

import json
import math
import os
import urllib.request
import warnings
from typing import Any

import openai

from capstrat.llm.base import LLMClient, LLMError, LLMResponse, Message, SpendCapError

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_KEY_ENV = "OPENROUTER_API_KEY"
OLLAMA_BASE_URL = "http://localhost:11434/v1"
OLLAMA_KEY_ENV = "OLLAMA_API_KEY"  # Ollama ignores the key; a dummy is used if unset
#: Output room a strategy program needs (tokens); the context guard checks that
#: the prompt leaves at least this much of the server's context window.
OLLAMA_MIN_OUTPUT_TOKENS = 4_000
_CHARS_PER_TOKEN = 3.0  # conservative (code and rules text run ~3.5-4 chars/token)


class OpenAICompatClient(LLMClient):
    def __init__(
        self,
        model: str,
        base_url: str,
        api_key_env: str,
        provider_order: list[str] | None = None,
        extra_body: dict | None = None,
        name: str | None = None,
        *,
        kind: str = "openai_compat",
        default_api_key: str | None = None,
        client: Any | None = None,
        strict_context: bool = False,
        input_price_per_million: float | None = None,
        output_price_per_million: float | None = None,
    ):
        if (input_price_per_million is None) != (output_price_per_million is None):
            raise ValueError("input_price_per_million and output_price_per_million must be configured together")
        self.input_price_per_million = _price(input_price_per_million, "input_price_per_million")
        self.output_price_per_million = _price(output_price_per_million, "output_price_per_million")
        self._accounting_failure: str | None = None
        self.model = model
        # Ollama only: fail (instead of warn) when the server's context window
        # cannot hold the prompt plus a program (see _check_context).
        self.strict_context = strict_context
        self._context_length: int | None = None
        self._warned: set[str] = set()
        self.base_url = base_url
        self.api_key_env = api_key_env
        self.provider_order = list(provider_order) if provider_order else None
        # Free-form passthrough, e.g. {"temperature": 0.2}; we send no sampling
        # params by default so the provider's own defaults apply.
        self.extra_body = dict(extra_body) if extra_body else None
        self.kind = kind  # "openrouter", "ollama" or generic; also the fallback provider label
        # make_client refines this for generic endpoints using the URL and paid
        # override. Direct construction defaults to paid unless it is Ollama.
        self.is_paid = kind != "ollama"
        self.name = name or f"{kind}:{model}"
        self._default_api_key = default_api_key
        self._client = client  # built lazily so a missing key only fails on use

    @classmethod
    def openrouter(
        cls,
        model: str,
        provider_order: list[str] | None = None,
        extra_body: dict | None = None,
        name: str | None = None,
        **kwargs: Any,
    ) -> OpenAICompatClient:
        return cls(
            model,
            OPENROUTER_BASE_URL,
            OPENROUTER_KEY_ENV,
            provider_order=provider_order,
            extra_body=extra_body,
            name=name or f"openrouter:{model}",
            kind="openrouter",
            **kwargs,
        )

    @classmethod
    def ollama(
        cls,
        model: str,
        base_url: str = OLLAMA_BASE_URL,
        extra_body: dict | None = None,
        name: str | None = None,
        **kwargs: Any,
    ) -> OpenAICompatClient:
        return cls(
            model,
            base_url,
            OLLAMA_KEY_ENV,
            extra_body=extra_body,
            name=name or f"ollama:{model}",
            kind="ollama",
            default_api_key="ollama",
            **kwargs,
        )

    @property
    def is_openrouter(self) -> bool:
        return self.kind == "openrouter"

    def cache_key_fields(self) -> dict:
        # Prices affect accounting, not the requested completion. Cached replies
        # keep their historical cost and cost basis; changing rates never rebills
        # or reprices them.
        return {
            "model": self.model,
            "base_url": self.base_url,
            "provider_order": self.provider_order,
            "extra_body": self.extra_body,
        }

    def _sdk(self) -> Any:
        if self._client is None:
            api_key = os.environ.get(self.api_key_env) or self._default_api_key
            if not api_key:
                raise LLMError(f"{self.name}: environment variable {self.api_key_env} is not set")
            headers = {"X-OpenRouter-Metadata": "enabled"} if self.is_openrouter else None
            self._client = openai.OpenAI(api_key=api_key, base_url=self.base_url, default_headers=headers)
        return self._client

    def request_body_extras(self) -> dict:
        body: dict[str, Any] = {}
        if self.provider_order:
            # Pin to exactly these providers, in order, with no silent rerouting.
            body["provider"] = {"order": list(self.provider_order), "allow_fallbacks": False}
        if self.extra_body:
            body.update(self.extra_body)
        return body

    def request_kwargs(self, system: str, messages: list[Message], max_tokens: int) -> dict:
        chat = [{"role": "system", "content": system}] if system else []
        chat += [{"role": m.role, "content": m.content} for m in messages]
        kwargs: dict[str, Any] = {"model": self.model, "messages": chat, "max_tokens": max_tokens}
        extras = self.request_body_extras()
        if extras:
            kwargs["extra_body"] = extras
        return kwargs

    # ---------------------------------------------------------------- Ollama context guard
    #
    # Ollama serves every model with the server's context window
    # (OLLAMA_CONTEXT_LENGTH, 4096 by default in many versions) regardless of
    # what the model supports, and silently drops the start of prompts that do
    # not fit. A truncated revision prompt loses the rules and the program, so
    # the client checks the loaded model's window via /api/ps.

    def _fetch_ps(self) -> dict | None:
        root = self.base_url.rstrip("/").removesuffix("/v1")
        try:
            with urllib.request.urlopen(f"{root}/api/ps", timeout=5) as r:
                return json.loads(r.read().decode())
        except Exception:  # the guard must never break generation
            return None

    def server_context_length(self) -> int | None:
        """Context window the Ollama server runs this model with, if it is loaded (cached once known)."""
        if self.kind != "ollama":
            return None
        if self._context_length is None:
            ps = self._fetch_ps() or {}
            for m in ps.get("models", []):
                if self.model in (m.get("name"), m.get("model")) and m.get("context_length"):
                    self._context_length = int(m["context_length"])
        return self._context_length

    def _context_problem(self, message: str) -> None:
        if self.strict_context:
            raise LLMError(f"{self.name}: {message}")
        if message not in self._warned:
            self._warned.add(message)
            warnings.warn(f"{self.name}: {message}", RuntimeWarning, stacklevel=3)

    def _check_context(self, system: str, messages: list[Message], used_tokens: int | None = None) -> None:
        ctx = self.server_context_length()
        if ctx is None:
            return
        hint = "restart the server with a larger OLLAMA_CONTEXT_LENGTH (e.g. 32768)"
        if used_tokens is not None:
            if used_tokens >= ctx - 16:
                self._context_problem(
                    f"prompt + reply used {used_tokens} tokens, the server's whole context window ({ctx}); "
                    f"the prompt was probably truncated; {hint}"
                )
            return
        chars = len(system) + sum(len(m.content) for m in messages)
        need = int(chars / _CHARS_PER_TOKEN) + OLLAMA_MIN_OUTPUT_TOKENS
        if need > ctx:
            self._context_problem(
                f"the prompt (~{int(chars / _CHARS_PER_TOKEN)} tokens) plus {OLLAMA_MIN_OUTPUT_TOKENS} tokens for the "
                f"program exceeds the server's context window ({ctx}); Ollama would silently truncate it; {hint}"
            )

    def generate(self, system: str, messages: list[Message], *, max_tokens: int = 16000) -> LLMResponse:
        if self._accounting_failure is not None:
            # No response on this exception: the first unaccountable response was
            # already logged, and repeating it would count its usage twice.
            raise SpendCapError(
                f"{self.name}: accounting unavailable after an earlier response: "
                f"{self._accounting_failure}; no further uncached calls on this client"
            )
        kwargs = self.request_kwargs(system, messages, max_tokens)
        if self.kind == "ollama":
            self._check_context(system, messages)
        try:
            completion = self._sdk().chat.completions.create(**kwargs)
        except openai.AuthenticationError as e:
            raise LLMError(f"{self.name}: authentication failed (401)") from e
        except openai.NotFoundError as e:
            raise LLMError(f"{self.name}: model or endpoint not found (404): {e.message}") from e
        except openai.RateLimitError as e:
            raise LLMError(f"{self.name}: rate limited (429) after SDK retries") from e
        except openai.APIStatusError as e:
            if self.kind == "openai_compat" and _is_context_length_error(e):
                raise LLMError(
                    f"{self.name}: context length exceeded at {self.base_url} ({e.status_code}): {e.message}; "
                    "reduce the prompt or max_tokens, or increase the server's context limit "
                    "if the model supports it (vLLM: --max-model-len)"
                ) from e
            if isinstance(e, openai.BadRequestError):
                raise LLMError(f"{self.name}: bad request (400): {e.message}") from e
            raise LLMError(f"{self.name}: API error ({e.status_code}) after SDK retries: {e.message}") from e
        except openai.APITimeoutError as e:
            raise LLMError(f"{self.name}: request timed out after SDK retries") from e
        except openai.APIConnectionError as e:
            raise LLMError(f"{self.name}: connection error at {self.base_url} after SDK retries") from e
        except openai.OpenAIError as e:
            raise LLMError(f"{self.name}: {e.__class__.__name__}: {e}") from e
        response = self._to_response(completion)
        if self.kind == "ollama":  # the model is loaded now, so the window is known
            self._check_context(system, messages, response.input_tokens + response.output_tokens)
        return response

    def _to_response(self, completion: Any) -> LLMResponse:
        priced = self.input_price_per_million is not None
        # OpenRouter can report upstream failures inside a 200 body.
        error = _extra(completion, "error")
        if error and not priced:
            raise LLMError(f"{self.name}: provider error: {error}")
        choices = getattr(completion, "choices", None) or []
        if not choices and not priced:
            raise LLMError(f"{self.name}: response had no choices")
        choice = choices[0] if choices else None
        message = getattr(choice, "message", None)
        text = (message.content if message is not None else None) or ""
        usage = getattr(completion, "usage", None)
        raw = {"id": getattr(completion, "id", None)}
        accounting_error = None
        if priced:
            cost, basis, accounting_error = self._priced_cost(usage)
            raw.update(
                cost_basis=basis,
                configured_prices_per_million={
                    "input": self.input_price_per_million,
                    "output": self.output_price_per_million,
                },
            )
            if accounting_error:
                raw["accounting_error"] = accounting_error
            input_tokens = _token_count(_extra(usage, "prompt_tokens")) or 0
            output_tokens = _token_count(_extra(usage, "completion_tokens")) or 0
        else:
            # Preserve the historical behavior unless prices were opted into.
            cost = _extra(usage, "cost") if usage is not None else None
            if cost is None and self.kind == "openai_compat" and not self.is_paid:
                cost = 0.0  # a known free server; remote prices remain unknown
            input_tokens = (usage.prompt_tokens or 0) if usage is not None else 0
            output_tokens = (usage.completion_tokens or 0) if usage is not None else 0
        response = LLMResponse(
            text=text,
            model=getattr(completion, "model", None) or self.model,
            provider=self._serving_provider(completion) or self.kind,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=float(cost) if cost is not None else None,
            stop_reason=getattr(choice, "finish_reason", None),
            raw=raw,
        )
        if accounting_error:
            self._accounting_failure = accounting_error
            raise LLMError(f"{self.name}: accounting error: {accounting_error}", response)
        if error:
            raise LLMError(f"{self.name}: provider error: {error}", response)
        if not choices:
            raise LLMError(f"{self.name}: response had no choices", response)
        if not text.strip():  # billed anyway (e.g. reasoning used up max_tokens)
            raise LLMError(f"{self.name}: empty content (finish_reason={choice.finish_reason})", response)
        return response

    def _priced_cost(self, usage: Any) -> tuple[float | None, str, str | None]:
        """Account from provider cost first, or explicit rates and observed usage.

        A flat token estimate does not model discounts, cache tiers or extra fees.
        Providers' reported costs take precedence. Unknown cost stops subsequent
        uncached calls instead of silently making a configured cap ineffective.
        """
        reported = _extra(usage, "cost")
        if reported is not None:
            try:
                return _price(reported, "usage.cost"), "provider_reported", None
            except ValueError:
                return None, "unknown", "usage.cost must be finite and nonnegative"
        if not self.is_paid:
            return 0.0, "free_endpoint", None
        incoming = _token_count(_extra(usage, "prompt_tokens"))
        outgoing = _token_count(_extra(usage, "completion_tokens"))
        if incoming is None or outgoing is None:
            return None, "unknown", "missing or invalid prompt_tokens/completion_tokens for configured token prices"
        try:
            cost = (incoming * self.input_price_per_million + outgoing * self.output_price_per_million) / 1e6
            if math.isfinite(cost):
                return cost, "configured_token_prices", None
        except OverflowError:
            pass
        return None, "unknown", "configured token prices and reported usage produced a non-finite cost"

    def _serving_provider(self, completion: Any) -> str | None:
        if not self.is_openrouter:
            return None
        top = _extra(completion, "provider")
        if isinstance(top, str) and top:
            return top
        meta = _extra(completion, "openrouter_metadata")
        if not isinstance(meta, dict):
            return None
        available = (meta.get("endpoints") or {}).get("available") or []
        for endpoint in available:
            if isinstance(endpoint, dict) and endpoint.get("selected") and endpoint.get("provider"):
                return endpoint["provider"]
        # The last attempt is the one that produced the response.
        attempts = meta.get("attempts") or []
        if attempts and isinstance(attempts[-1], dict) and attempts[-1].get("provider"):
            return attempts[-1]["provider"]
        return None


def _price(value: Any, field: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            value = float(value)
            if math.isfinite(value) and value >= 0:
                return value
        except OverflowError:
            pass
    raise ValueError(f"{field} must be a finite nonnegative number")


def _token_count(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _is_context_length_error(error: openai.APIStatusError) -> bool:
    # Providers use different status codes and may put a machine-readable code
    # only in the body. Keep unrelated validation errors on the normal path.
    detail = f"{error.message} {error.body}".lower().replace("_", " ").replace("-", " ")
    return any(phrase in detail for phrase in (
        "context length", "context window", "max model len", "maximum model length",
        "maximum sequence length", "prompt too long", "input too long",
    ))


def _extra(obj: Any, key: str) -> Any:
    """Read a non-standard field the OpenAI SDK kept in pydantic's model_extra."""
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj.get(key)
    value = getattr(obj, key, None)
    if value is None:
        value = (getattr(obj, "model_extra", None) or {}).get(key)
    return value
