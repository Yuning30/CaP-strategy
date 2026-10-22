"""On-disk response cache and call log around any LLMClient.

Re-running an experiment should not re-buy completions, and every call must be
traceable afterwards. The cache key covers everything that changes what the
model is asked (prompt, settings) plus `sample_index`, so k independent samples
of the same prompt are k distinct cache entries.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path

from capstrat.llm.base import LLMClient, LLMError, LLMResponse, Message, SpendCapError


def _message_dict(m: Message | dict) -> dict:
    if isinstance(m, dict):
        return {"role": m["role"], "content": m["content"]}
    return {"role": m.role, "content": m.content}


class CachedClient(LLMClient):
    accepts_sample_index = True

    def __init__(
        self,
        inner: LLMClient,
        cache_dir: Path,
        log_path: Path | None = None,
        max_cost_usd: float | None = None,
    ):
        self.inner = inner
        self.name = inner.name
        self.cache_dir = Path(cache_dir)
        self.log_path = Path(log_path) if log_path is not None else None
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        # Hard spend cap for this client instance. Only uncached calls cost
        # money; calls already in flight on other threads can overshoot it by
        # at most their own cost.
        self.max_cost_usd = max_cost_usd
        self.spent_usd = 0.0
        self._spend_lock = threading.Lock()

    def cache_key(self, system: str, messages: list[Message], max_tokens: int, sample_index: int) -> str:
        fields_fn = getattr(self.inner, "cache_key_fields", None)
        payload = {
            "client": self.inner.name,
            "settings": fields_fn() if callable(fields_fn) else {},
            "system": system,
            "messages": [_message_dict(m) for m in messages],
            "max_tokens": max_tokens,
            "sample_index": sample_index,
        }
        blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def is_cached(self, system: str, messages: list[Message], max_tokens: int, sample_index: int) -> bool:
        """Whether this exact request would be served from the cache (used for cost previews)."""
        return self._path(self.cache_key(system, messages, max_tokens, sample_index)).exists()

    def _path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.json"

    def generate(
        self, system: str, messages: list[Message], *, max_tokens: int = 16000, sample_index: int = 0
    ) -> LLMResponse:
        key = self.cache_key(system, messages, max_tokens, sample_index)
        path = self._path(key)
        response = self._load(path)
        if response is None:
            with self._spend_lock:
                if self.max_cost_usd is not None and self.spent_usd >= self.max_cost_usd:
                    raise SpendCapError(
                        f"spend cap reached: ${self.spent_usd:.4f} of ${self.max_cost_usd:.2f}; no further paid calls"
                    )
            try:
                response = self.inner.generate(system, messages, max_tokens=max_tokens)
            except LLMError as e:
                # A failed call can still be billed; count it and log it, but
                # never cache it, so a rerun asks again.
                if e.response is not None:
                    with self._spend_lock:
                        self.spent_usd += e.response.cost_usd or 0.0
                    self._log(e.response, key, error=str(e))
                raise
            with self._spend_lock:
                self.spent_usd += response.cost_usd or 0.0
            self._store(path, response)
        self._log(response, key)
        return response

    def _load(self, path: Path) -> LLMResponse | None:
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            return None  # a corrupt entry is treated as a miss and overwritten
        data["cached"] = True
        return LLMResponse(**data)

    def _store(self, path: Path, response: LLMResponse) -> None:
        data = dataclasses.asdict(response)
        data["cached"] = False
        # Write-then-rename so a concurrent reader never sees a partial file.
        fd, tmp = tempfile.mkstemp(dir=self.cache_dir, suffix=".tmp")
        try:
            with os.fdopen(fd, "w") as f:
                json.dump(data, f, indent=1, default=str)
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    def _log(self, response: LLMResponse, key: str, error: str | None = None) -> None:
        if self.log_path is None:
            return
        # Metadata only: never prompt or response text, never credentials.
        line = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "client": self.name,
            "model": response.model,
            "provider": response.provider,
            "input_tokens": response.input_tokens,
            "output_tokens": response.output_tokens,
            "cost_usd": response.cost_usd,
            "cached": response.cached,
            "stop_reason": response.stop_reason,
            "key": key,
        }
        if error is not None:
            line["error"] = error
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a") as f:
            f.write(json.dumps(line) + "\n")
