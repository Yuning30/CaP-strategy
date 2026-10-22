"""Game adapters, looked up by short name."""

from __future__ import annotations

from capstrat.games.base import GameAdapter
from capstrat.games.goofspiel import GoofspielAdapter
from capstrat.games.kuhn import KuhnAdapter
from capstrat.games.leduc import LeducAdapter
from capstrat.games.liars_dice import LiarsDiceAdapter

_ADAPTERS: dict[str, type[GameAdapter]] = {
    KuhnAdapter.name: KuhnAdapter,
    LeducAdapter.name: LeducAdapter,
    LiarsDiceAdapter.name: LiarsDiceAdapter,
    GoofspielAdapter.name: GoofspielAdapter,
}

GAMES: tuple[str, ...] = tuple(_ADAPTERS)


def get_adapter(name: str) -> GameAdapter:
    try:
        return _ADAPTERS[name]()
    except KeyError:
        raise ValueError(f"unknown game {name!r}; known: {sorted(_ADAPTERS)}") from None


__all__ = [
    "GAMES",
    "GameAdapter",
    "GoofspielAdapter",
    "KuhnAdapter",
    "LeducAdapter",
    "LiarsDiceAdapter",
    "get_adapter",
]
