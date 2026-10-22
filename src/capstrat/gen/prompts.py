"""Prompts that ask an LLM to write a strategy program for one game.

Prompts are pure functions of their inputs (no timestamps, no dict-order
surprises), so identical requests hit the LLM response cache. Bump
PROMPT_VERSION whenever the wording changes; it is recorded with every sample.
"""

from __future__ import annotations

from pathlib import Path

from capstrat.games.base import GameAdapter

PROMPT_VERSION = "e1-v2"

PROGRAMS_DIR = Path(__file__).resolve().parents[3] / "programs"

# These Kuhn programs encode (a family containing) the equilibrium, so showing
# them would leak the answer instead of illustrating the format.
FORBIDDEN_EXAMPLES = frozenset({"equilibrium_family", "full_behavioral"})

SYSTEM_PROMPT = """\
You are an expert game theorist. You write interpretable strategy programs for \
two-player zero-sum imperfect-information games: short, readable Python whose \
structure reflects how the game should be played.

PROGRAM CONTRACT. A program is one Python file containing:
- PARAMS: a module-level literal dict mapping each parameter name to \
{"init": number, "low": number, "high": number} with low <= init <= high. Use \
plain numbers only (no variables, calls or arithmetic inside PARAMS). Every \
tunable number of the strategy lives here; an optimizer may later adjust the \
values within the bounds.
- def policy(obs, theta): called once per decision. obs is a SimpleNamespace \
describing the decision, with the fields listed in the game rules (always \
including obs.legal_actions). theta is a dict mapping every PARAMS name to its \
current float value. Return either a dict mapping legal action names to \
probabilities (non-negative, summing to 1), or a single legal action name to \
play it deterministically.

RULES.
- The only allowed import is `import math` (or `from math import ...`).
- No randomness: never sample an action yourself. To mix between actions, \
return their probabilities.
- The policy is memoryless: it may depend only on obs and theta. No global \
state, no `global`/`nonlocal`, no classes, no decorators, and do not mutate \
module-level data.
- The module may contain only a docstring, imports of math, PARAMS, simple \
constant assignments (literals and arithmetic), and function definitions; \
helper functions are welcome.
- Only basic builtins are available (abs, min, max, sum, len, range, \
enumerate, zip, sorted, round, float, int, bool, str, dict, list, tuple, set, \
isinstance, any, all, pow, map, filter). No I/O, eval/exec, getattr, or names \
starting with "__".
- Each policy call must be fast (well under a second).

SELF-CHECK before you answer (contract requirements only):
- Every action name your policy can return, as a dict key with positive \
probability or as a single name, is in obs.legal_actions for that decision. \
Check each branch of your code against the game rules, which say exactly \
which names are legal in which situations.
- policy always returns a dict or an action name on every path; it never \
returns None (for example by falling off the end of an if/elif chain).
- Every tunable number is declared in PARAMS and read from theta; outside \
PARAMS the program writes no numbers other than integers (0.0 and 1.0 are \
fine too). Every PARAMS entry is actually used.

OUTPUT FORMAT. Reply with exactly one ```python fenced code block containing \
the whole program, starting with a one-line module docstring that summarizes \
the strategy. You may reason briefly before the code block; write nothing \
after it.
"""

_USER_TEMPLATE = """\
# Game rules

{rules}

# Objective

Write a strategy program for this game that plays as close to a Nash \
equilibrium as possible, i.e. that minimizes exploitability: the payoff a \
best-responding opponent, who knows your program and its parameter values, \
can win against it. The same program plays BOTH seats (player 0 and player \
1), and exploitability is computed exactly over every information state of \
the game, averaged over the two seats.

Put every number you might want to tune in PARAMS with sensible bounds, and \
set each `init` to the value you believe is best. Your init values are \
evaluated as given, so they should be your best estimate, not neutral \
placeholders; the bounds should comfortably contain the values you think \
could be optimal.

# Example of the file format (a different game)

The program below was written for a different game ({example_game}). It is \
shown only to illustrate the file format and the contract; its observation \
fields, actions and strategy do not apply to this game.

```python
{example}
```

# Your task

Write the complete strategy program for the game described above.
"""


def default_example_path(game: str) -> Path:
    """The format example for `game`: always a program from a different game."""
    other = "leduc" if game == "kuhn" else "kuhn"
    return PROGRAMS_DIR / other / "soft_threshold.py"


def build_prompt(adapter: GameAdapter, example_program_path: str | Path | None = None) -> tuple[str, str]:
    """Return (system, user) prompts for writing a program for `adapter`'s game."""
    path = Path(example_program_path) if example_program_path is not None else default_example_path(adapter.name)
    example_game = path.parent.name
    if path.stem in FORBIDDEN_EXAMPLES:
        raise ValueError(f"{path.name} encodes the equilibrium and must not be shown to the LLM")
    if example_game == adapter.name:
        raise ValueError(f"the example program must come from a different game than {adapter.name!r}")
    example = path.read_text().strip("\n")
    user = _USER_TEMPLATE.format(rules=adapter.rules_text.strip("\n"), example_game=example_game, example=example)
    return SYSTEM_PROMPT, user
