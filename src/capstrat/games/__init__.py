"""Game adapters, looked up by short name."""

from __future__ import annotations

from capstrat.games.base import GameAdapter
from capstrat.games.kuhn import KuhnAdapter
from capstrat.games.leduc import LeducAdapter

_ADAPTERS: dict[str, type[GameAdapter]] = {
    KuhnAdapter.name: KuhnAdapter,
    LeducAdapter.name: LeducAdapter,
}


def get_adapter(name: str) -> GameAdapter:
    try:
        return _ADAPTERS[name]()
    except KeyError:
        raise ValueError(f"unknown game {name!r}; known: {sorted(_ADAPTERS)}") from None


__all__ = ["GameAdapter", "KuhnAdapter", "LeducAdapter", "get_adapter"]
