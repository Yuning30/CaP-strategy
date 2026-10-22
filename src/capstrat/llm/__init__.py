"""Model-agnostic LLM clients, selected by config via make_client."""

from __future__ import annotations

from pathlib import Path

from capstrat.llm.anthropic_client import AnthropicClient
from capstrat.llm.base import LLMClient, LLMError, LLMResponse, Message, SpendCapError
from capstrat.llm.cache import CachedClient
from capstrat.llm.fake import FakeClient
from capstrat.llm.openai_compat import OpenAICompatClient

__all__ = [
    "AnthropicClient",
    "CachedClient",
    "FakeClient",
    "LLMClient",
    "LLMError",
    "LLMResponse",
    "Message",
    "OpenAICompatClient",
    "SpendCapError",
    "client_kind_is_paid",
    "make_client",
]


#: Client kinds that cost money per call; experiment runners refuse to start
#: these without explicit confirmation.
PAID_CLIENTS = frozenset({"anthropic", "openrouter"})


def client_kind_is_paid(cfg: dict) -> bool:
    return cfg.get("client") in PAID_CLIENTS


def make_client(cfg: dict, cache_dir: Path | str | None = None, log_path: Path | str | None = None) -> LLMClient:
    """Build a client from a config dict, wrapped in CachedClient when cache_dir is given.

    cfg["client"] is one of "anthropic", "openrouter", "ollama", "fake"; the
    remaining keys are that client's options (see the examples in the tests).
    """
    cfg = dict(cfg)
    kind = cfg.pop("client", None)
    max_cost_usd = cfg.pop("max_cost_usd", None)  # spend cap, enforced by CachedClient
    if kind == "anthropic":
        client: LLMClient = AnthropicClient(**cfg)
    elif kind == "openrouter":
        client = OpenAICompatClient.openrouter(**cfg)
    elif kind == "ollama":
        client = OpenAICompatClient.ollama(**cfg)
    elif kind == "fake":
        client = FakeClient(**cfg)
    else:
        raise ValueError(f"unknown LLM client {kind!r}; expected anthropic, openrouter, ollama or fake")
    if cache_dir is not None:
        client = CachedClient(
            client, Path(cache_dir), Path(log_path) if log_path is not None else None, max_cost_usd=max_cost_usd
        )
    elif max_cost_usd is not None:
        raise ValueError("max_cost_usd needs cache_dir: the spend cap is enforced by CachedClient")
    return client
