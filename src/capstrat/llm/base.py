"""LLM client interface.

Experiments only need "messages in, text out", plus enough metadata to make
every result traceable (model, serving provider, tokens, cost). Keeping the
interface this small lets Claude, OpenRouter and local Ollama models be
swapped by config.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class Message:
    role: str  # "user" or "assistant"; the system prompt is passed separately
    content: str


@dataclass
class LLMResponse:
    text: str
    model: str  # model id reported by the server, not just the one requested
    provider: str  # "anthropic", the OpenRouter upstream provider, "ollama", "fake", ...
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = None  # None when unknown
    stop_reason: str | None = None
    cached: bool = False  # served from the local response cache
    raw: dict = field(default_factory=dict)  # provider-specific extras worth logging


class LLMClient(ABC):
    #: Stable id used in file paths and logs, e.g. "anthropic:claude-opus-5-5".
    name: str

    @abstractmethod
    def generate(self, system: str, messages: list[Message], *, max_tokens: int = 16000) -> LLMResponse:
        """One completion. Raises LLMError on failure after the client's own retries."""


class LLMError(RuntimeError):
    pass
