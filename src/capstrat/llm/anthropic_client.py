"""Claude via the official Anthropic SDK.

Request shape follows the current Claude API guidance: adaptive thinking, an
explicit effort level, no sampling parameters (temperature/top_p/top_k now
return 400), streaming with the final-message helper, and server-side refusal
fallback where the model supports it.
"""

from __future__ import annotations

from typing import Any

import anthropic

from capstrat.llm.base import LLMClient, LLMError, LLMResponse, Message

DEFAULT_MODEL = "claude-opus-5-5"

# The scalar `fallbacks: "default"` form needs exactly this beta header; the
# older array form uses a different header and the two 400 if mixed.
FALLBACK_BETA = "server-side-fallback-2026-07-01"

# Haiku has no server-side fallback: "default" is a no-op and a list 400s, so
# we leave the parameter off entirely for it.
_NO_SERVER_FALLBACK_PREFIXES = ("claude-haiku-",)

# USD per 1M tokens (input, output).
PRICES_PER_MTOK: dict[str, tuple[float, float]] = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}


def price_for(model: str) -> tuple[float, float] | None:
    return PRICES_PER_MTOK.get(model)


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float | None:
    price = price_for(model)
    if price is None:
        return None
    return (input_tokens * price[0] + output_tokens * price[1]) / 1_000_000


def supports_server_fallback(model: str) -> bool:
    return not model.startswith(_NO_SERVER_FALLBACK_PREFIXES)


class AnthropicClient(LLMClient):
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        effort: str = "high",
        fallbacks: bool = True,
        max_retries: int | None = None,
        client: Any | None = None,
    ):
        self.model = model  # sent verbatim; never add date suffixes
        self.effort = effort
        self.fallbacks = fallbacks
        self.name = f"anthropic:{model}"
        if client is None:
            # Zero-arg construction lets the SDK resolve credentials itself
            # (ANTHROPIC_API_KEY, ANTHROPIC_AUTH_TOKEN, or an `ant auth` profile).
            client = anthropic.Anthropic() if max_retries is None else anthropic.Anthropic(max_retries=max_retries)
        self._client = client

    @property
    def use_fallbacks(self) -> bool:
        return self.fallbacks and supports_server_fallback(self.model)

    def cache_key_fields(self) -> dict:
        return {"model": self.model, "effort": self.effort, "fallbacks": self.use_fallbacks}

    def request_kwargs(self, system: str, messages: list[Message], max_tokens: int) -> dict:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "system": system,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": self.effort},
        }
        if self.use_fallbacks:
            kwargs["betas"] = [FALLBACK_BETA]
            kwargs["fallbacks"] = "default"
        return kwargs

    def generate(self, system: str, messages: list[Message], *, max_tokens: int = 16000) -> LLMResponse:
        kwargs = self.request_kwargs(system, messages, max_tokens)
        # `fallbacks` is only accepted on the beta surface.
        messages_api = self._client.beta.messages if self.use_fallbacks else self._client.messages
        try:
            with messages_api.stream(**kwargs) as stream:
                final = stream.get_final_message()
        except anthropic.CredentialsError as e:
            raise LLMError(f"{self.name}: no Anthropic credentials found ({e.__class__.__name__})") from e
        except anthropic.AuthenticationError as e:
            raise LLMError(f"{self.name}: authentication failed (401)") from e
        except anthropic.PermissionDeniedError as e:
            raise LLMError(f"{self.name}: permission denied (403): {e.message}") from e
        except anthropic.NotFoundError as e:
            raise LLMError(f"{self.name}: model or endpoint not found (404): {e.message}") from e
        except anthropic.BadRequestError as e:
            raise LLMError(f"{self.name}: bad request (400): {e.message}") from e
        except anthropic.RateLimitError as e:
            raise LLMError(f"{self.name}: rate limited (429) after SDK retries") from e
        except anthropic.APIStatusError as e:
            raise LLMError(f"{self.name}: API error ({e.status_code}) after SDK retries: {e.message}") from e
        except anthropic.APITimeoutError as e:
            raise LLMError(f"{self.name}: request timed out after SDK retries") from e
        except anthropic.APIConnectionError as e:
            raise LLMError(f"{self.name}: connection error after SDK retries") from e
        except anthropic.AnthropicError as e:
            raise LLMError(f"{self.name}: {e.__class__.__name__}: {e}") from e
        return self._to_response(final)

    def _to_response(self, final: Any) -> LLMResponse:
        usage = final.usage
        input_tokens = usage.input_tokens or 0
        output_tokens = usage.output_tokens or 0
        # With fallbacks, a different model may have served the request; the
        # top-level model names the one that produced this message.
        iterations = getattr(usage, "iterations", None) or []
        fallback_ran = any(getattr(it, "type", None) == "fallback_message" for it in iterations)
        # Thinking (and fallback marker) blocks are skipped; only text counts.
        text = "".join(block.text for block in final.content if block.type == "text")
        response = LLMResponse(
            text=text,
            model=final.model,
            provider="anthropic",
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=cost_usd(final.model, input_tokens, output_tokens),
            stop_reason=final.stop_reason,
            raw={"id": getattr(final, "id", None), "fallback_ran": fallback_ran},
        )

        # Failures below were still billed (e.g. all of max_tokens spent on
        # thinking), so the response rides along on the error for cost tracking.
        # A classifier decline is an HTTP 200, so stop_reason must be checked
        # before trusting content (which is empty or partial on a refusal).
        if final.stop_reason == "refusal":
            details = getattr(final, "stop_details", None)
            category = getattr(details, "category", None) if details is not None else None
            raise LLMError(
                f"{self.name}: model refused the request (stop_reason=refusal, category={category})", response
            )
        if not text.strip():
            raise LLMError(f"{self.name}: response had no text (stop_reason={final.stop_reason})", response)
        return response
