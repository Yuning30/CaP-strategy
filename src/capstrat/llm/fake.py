"""Scripted client for tests: no network, deterministic output."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from capstrat.llm.base import LLMClient, LLMError, LLMResponse, Message

Responder = Callable[[str, list[Message]], str]


class FakeClient(LLMClient):
    def __init__(self, responses: Sequence[str] | Responder, name: str = "fake"):
        self.name = name
        self._responder = responses if callable(responses) else None
        self._responses = None if callable(responses) else list(responses)
        self.calls = 0
        self.requests: list[tuple[str, list[Message], int]] = []  # for assertions in tests

    def cache_key_fields(self) -> dict:
        return {}

    def generate(self, system: str, messages: list[Message], *, max_tokens: int = 16000) -> LLMResponse:
        if self._responder is not None:
            text = self._responder(system, messages)
        else:
            if self.calls >= len(self._responses):
                raise LLMError(f"{self.name}: scripted responses exhausted after {self.calls} calls")
            text = self._responses[self.calls]
        self.calls += 1
        self.requests.append((system, list(messages), max_tokens))
        return LLMResponse(text=text, model="fake", provider="fake", stop_reason="end_turn")
