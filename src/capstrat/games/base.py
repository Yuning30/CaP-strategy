"""Game adapter interface.

An adapter turns an OpenSpiel state into a readable observation for strategy
programs and maps readable action names back to OpenSpiel action ids. Programs
never see raw OpenSpiel strings, so the same program contract works for every
game and the rules text can be handed to an LLM verbatim.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from types import SimpleNamespace
from typing import Any

import pyspiel


class GameAdapter(ABC):
    #: Short id used in configs and file paths, e.g. "kuhn".
    name: str
    #: OpenSpiel game string passed to pyspiel.load_game, e.g. "kuhn_poker".
    openspiel_name: str
    #: Rules, observation fields and action names, written for an LLM.
    rules_text: str
    #: Obs fields that carry the player's private information. The audit
    #: groups infostates that agree on every other field to test whether a
    #: program ignores its private information; () skips that check.
    private_fields: tuple[str, ...] = ()
    #: Obs fields shown (with legal_actions) when contract-violation feedback
    #: describes a decision to the LLM; enough to recognize the situation.
    #: None shows every field.
    feedback_fields: tuple[str, ...] | None = None

    def load(self) -> pyspiel.Game:
        return pyspiel.load_game(self.openspiel_name)

    @abstractmethod
    def observe(self, state: pyspiel.State) -> SimpleNamespace:
        """Readable view of `state` for the player to move.

        Must depend only on that player's information state, so two states in
        the same information set yield equal observations. Always includes
        `legal_actions`: the list of legal action names.
        """

    @abstractmethod
    def action_names(self, state: pyspiel.State) -> dict[int, str]:
        """Map each legal OpenSpiel action id at `state` to its readable name."""

    def describe_obs(self, obs: SimpleNamespace) -> dict[str, Any]:
        return dict(vars(obs))
