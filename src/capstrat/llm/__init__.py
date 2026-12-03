"""Model-agnostic LLM clients, selected by config via make_client."""

from __future__ import annotations

from ipaddress import ip_address
import json
from pathlib import Path
from urllib.parse import urlsplit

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


def _factory_config(cfg: dict) -> dict | None:
    """Keep only serializable, credential-free settings for spawned workers."""
    def has_secret(value):
        if isinstance(value, dict):
            return any(str(key).lower() in {"api_key", "default_api_key", "auth_token", "authorization", "password", "access_token"}
                       or has_secret(item) for key, item in value.items())
        return isinstance(value, (list, tuple)) and any(has_secret(item) for item in value)

    try:
        endpoint = urlsplit(cfg.get("base_url", ""))
    except (TypeError, ValueError):
        return None
    if has_secret(cfg) or endpoint.username or endpoint.password or endpoint.query:
        return None
    try:
        return json.loads(json.dumps(cfg, allow_nan=False))
    except (TypeError, ValueError):
        return None  # callable fake responders and injected SDK objects are not reconstructible


def client_kind_is_paid(cfg: dict) -> bool:
    """Require spending confirmation for generic endpoints unless known free.

    A generic HTTP(S) loopback server defaults to free; remote endpoints default
    to paid. Set ``paid: false`` for a free remote lab server, or ``paid: true``
    for a local proxy to a paid service. Existing presets keep their semantics.
    """
    if cfg.get("client") == "openai_compat":
        if "paid" in cfg:
            if not isinstance(cfg["paid"], bool):
                raise ValueError("openai_compat paid must be a boolean")
            return cfg["paid"]
        try:
            url = urlsplit(cfg.get("base_url", ""))
            if url.scheme not in {"http", "https"} or not url.hostname:
                return True
            if url.hostname == "localhost":
                return False
            return not ip_address(url.hostname).is_loopback
        except ValueError:
            return True  # hostname or malformed URL: never assume it is free
    return cfg.get("client") in PAID_CLIENTS


def make_client(cfg: dict, cache_dir: Path | str | None = None, log_path: Path | str | None = None) -> LLMClient:
    """Build a client from a config dict, wrapped in CachedClient when cache_dir is given.

    cfg["client"] is one of "anthropic", "openrouter", "ollama", "openai_compat",
    "fake"; the remaining keys are that client's options (see the tests).
    Generic endpoints require model, base_url and api_key_env; optional ``paid``
    controls runner confirmation and does not affect requests or cache keys.
    Generic endpoints can report ``usage.cost`` or use explicitly configured
    ``input_price_per_million`` / ``output_price_per_million`` with observed
    token usage. Without either, costs remain unknown. The reusable design
    runner requires explicit prices for paid generic endpoints.
    """
    factory_config = _factory_config(cfg)
    cfg = dict(cfg)
    kind = cfg.pop("client", None)
    max_cost_usd = cfg.pop("max_cost_usd", None)  # spend cap, enforced by CachedClient
    if kind == "anthropic":
        client: LLMClient = AnthropicClient(**cfg)
    elif kind == "openrouter":
        client = OpenAICompatClient.openrouter(**cfg)
    elif kind == "ollama":
        client = OpenAICompatClient.ollama(**cfg)
    elif kind == "openai_compat":
        is_paid = client_kind_is_paid({"client": kind, **cfg})
        cfg.pop("paid", None)
        client = OpenAICompatClient(**cfg)
        client.is_paid = is_paid
    elif kind == "fake":
        client = FakeClient(**cfg)
    else:
        raise ValueError(f"unknown LLM client {kind!r}; expected anthropic, openrouter, ollama, openai_compat or fake")
    if cache_dir is not None:
        client = CachedClient(
            client, Path(cache_dir), Path(log_path) if log_path is not None else None, max_cost_usd=max_cost_usd
        )
        client.factory_config = factory_config
    elif max_cost_usd is not None:
        raise ValueError("max_cost_usd needs cache_dir: the spend cap is enforced by CachedClient")
    return client
