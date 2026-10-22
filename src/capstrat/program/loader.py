"""Load and validate strategy-program files (see contract.py for the format).

Validation happens in two stages: a static pass over the AST, then execution
of the module with a curated set of builtins. Every violation raises
ProgramError with a message meant to be read by the LLM that wrote the code,
so it can repair the program.

NOTE: this is a guard against accidents (stray imports, file access, state
smuggled through globals, runaway loops), NOT a security sandbox. Restricted
`exec` in CPython can be escaped by a determined adversary; only load programs
you would be willing to run unrestricted.
"""

from __future__ import annotations

import ast
import builtins
import math
import signal
import threading
import time
from pathlib import Path
from typing import Any

from capstrat.program.contract import ParamSpec, PolicyFn, Program


class ProgramError(ValueError):
    """A strategy program violates the contract."""


FORBIDDEN_NAMES = frozenset(
    {
        "open", "exec", "eval", "compile", "__import__", "globals", "locals", "vars",
        "getattr", "setattr", "delattr", "input", "breakpoint", "help", "memoryview",
        "type", "object", "super", "classmethod", "staticmethod", "property",
    }
)  # fmt: skip

_ALLOWED_BUILTIN_NAMES = (
    "abs", "min", "max", "sum", "len", "range", "enumerate", "zip", "sorted", "reversed",
    "round", "float", "int", "bool", "str", "dict", "list", "tuple", "set", "isinstance",
    "any", "all", "pow", "map", "filter", "ValueError", "KeyError", "ZeroDivisionError",
    "Exception",
)  # fmt: skip


def _math_only_import(name, globals=None, locals=None, fromlist=(), level=0):
    # `import math` executes via builtins.__import__, so the curated builtins
    # need one; the static check has already rejected every other import.
    if name == "math" and level == 0:
        return math
    raise ImportError(f"only `math` may be imported, not {name!r}")


_SAFE_BUILTINS: dict[str, Any] = {n: getattr(builtins, n) for n in _ALLOWED_BUILTIN_NAMES}
_SAFE_BUILTINS["__import__"] = _math_only_import

# Node types allowed on the right-hand side of a top-level constant assignment:
# literals, containers, arithmetic, and references to math / earlier constants.
_CONST_EXPR_NODES = (
    ast.Constant, ast.Tuple, ast.List, ast.Set, ast.Dict, ast.UnaryOp, ast.BinOp,
    ast.Name, ast.Attribute, ast.Load, ast.unaryop, ast.operator,
)  # fmt: skip


def load_program(
    path_or_source: str | Path,
    game: str,
    name: str | None = None,
    call_timeout: float = 1.0,
) -> Program:
    """Validate and load a strategy program from a file path or a source string.

    `call_timeout` (seconds) bounds every policy call; each call raises
    TimeoutError when exceeded. Pass 0 or None to disable the timer.
    """
    source, path = _read_source(path_or_source)
    filename = str(path) if path is not None else "<program>"

    try:
        tree = ast.parse(source, filename=filename)
    except SyntaxError as e:
        raise ProgramError(f"syntax error at line {e.lineno}: {e.msg}") from None

    _check_nodes(tree)
    params_node = _check_top_level(tree)
    params = _parse_params(params_node)
    _check_policy_signature(tree)

    env: dict[str, Any] = {"__builtins__": dict(_SAFE_BUILTINS), "__name__": "capstrat_program", "math": math}
    try:
        exec(compile(tree, filename, "exec"), env)
    except Exception as e:
        raise ProgramError(f"error while executing the module top level: {type(e).__name__}: {e}") from None

    policy = env.get("policy")
    if not callable(policy):
        raise ProgramError("`policy` must be a function")

    if call_timeout:
        policy = _with_timeout(policy, float(call_timeout))

    if name is None:
        name = path.stem if path is not None else "program"
    metadata = {"path": str(path)} if path is not None else {}
    return Program(name=name, game=game, source=source, params=params, policy=policy, metadata=metadata)


def _read_source(path_or_source: str | Path) -> tuple[str, Path | None]:
    if isinstance(path_or_source, Path):
        path = path_or_source
    elif "\n" not in path_or_source and (path_or_source.endswith(".py") or Path(path_or_source).is_file()):
        path = Path(path_or_source)
    else:
        return path_or_source, None
    try:
        return path.read_text(), path
    except OSError as e:
        raise ProgramError(f"cannot read program file {path}: {e}") from None


def _where(node: ast.AST) -> str:
    return f"line {getattr(node, 'lineno', '?')}"


def _check_nodes(tree: ast.Module) -> None:
    """Whole-tree checks: imports, forbidden names, dunders, banned constructs."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name != "math":
                    raise ProgramError(f"{_where(node)}: `import {alias.name}` is not allowed; only `math` may be imported")
        elif isinstance(node, ast.ImportFrom):
            if node.module != "math" or node.level:
                raise ProgramError(f"{_where(node)}: `from {node.module or '.'} import ...` is not allowed; only `math` may be imported")
        elif isinstance(node, ast.ClassDef):
            raise ProgramError(f"{_where(node)}: class definitions are not allowed; use functions and dicts")
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            kw = "global" if isinstance(node, ast.Global) else "nonlocal"
            raise ProgramError(f"{_where(node)}: `{kw}` is not allowed; the policy must be memoryless")
        elif isinstance(node, (ast.AsyncFunctionDef, ast.Await, ast.AsyncFor, ast.AsyncWith)):
            raise ProgramError(f"{_where(node)}: async code is not allowed")

        for ident in _identifiers(node):
            if ident.startswith("__"):
                raise ProgramError(f"{_where(node)}: names and attributes starting with '__' are not allowed (found {ident!r})")
            if ident in FORBIDDEN_NAMES:
                raise ProgramError(f"{_where(node)}: use of {ident!r} is not allowed")


def _identifiers(node: ast.AST) -> list[str]:
    if isinstance(node, ast.Name):
        return [node.id]
    if isinstance(node, ast.Attribute):
        return [node.attr]
    if isinstance(node, ast.FunctionDef):
        return [node.name]
    if isinstance(node, ast.arg):
        return [node.arg]
    if isinstance(node, ast.keyword):
        return [node.arg] if node.arg else []
    if isinstance(node, ast.alias):
        return [n for n in (node.name, node.asname) if n]
    return []


def _check_top_level(tree: ast.Module) -> ast.expr:
    """Check the allowed top-level statements; return the PARAMS value node."""
    params_node: ast.expr | None = None
    seen_funcs: set[str] = set()
    for i, stmt in enumerate(tree.body):
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
            if i == 0:
                continue  # module docstring
            raise ProgramError(f"{_where(stmt)}: stray expression at top level; only the first statement may be a docstring")
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            continue  # already restricted to math
        if isinstance(stmt, ast.FunctionDef):
            if stmt.decorator_list:
                raise ProgramError(f"{_where(stmt)}: decorators are not allowed (on function {stmt.name!r})")
            if stmt.name in seen_funcs:
                raise ProgramError(f"{_where(stmt)}: function {stmt.name!r} is defined twice")
            seen_funcs.add(stmt.name)
            continue
        if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
            targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
            names = [n for t in targets for n in _target_names(t)]
            if stmt.value is None:
                raise ProgramError(f"{_where(stmt)}: annotated names must be assigned a value")
            if "PARAMS" in names:
                if names != ["PARAMS"]:
                    raise ProgramError(f"{_where(stmt)}: PARAMS must be assigned on its own, as `PARAMS = {{...}}`")
                if params_node is not None:
                    raise ProgramError(f"{_where(stmt)}: PARAMS is assigned more than once")
                params_node = stmt.value
                continue
            for sub in ast.walk(stmt.value):
                if isinstance(sub, ast.Lambda):
                    raise ProgramError(f"{_where(stmt)}: lambdas are not allowed at the top level; use `def`")
                if not isinstance(sub, _CONST_EXPR_NODES):
                    raise ProgramError(
                        f"{_where(stmt)}: top-level assignments must be simple constants "
                        f"(literals, arithmetic, math.*); found {type(sub).__name__}. "
                        "Put computation inside a function."
                    )
            continue
        raise ProgramError(
            f"{_where(stmt)}: {type(stmt).__name__} statement not allowed at the top level; the module may contain only "
            "a docstring, `import math`, PARAMS, simple constant assignments, and function definitions"
        )
    if params_node is None:
        raise ProgramError("PARAMS is not defined; add `PARAMS = {}` if the program has no tunable numbers")
    if "policy" not in seen_funcs:
        raise ProgramError("no `policy(obs, theta)` function is defined")
    return params_node


def _target_names(target: ast.expr) -> list[str]:
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, (ast.Tuple, ast.List)):
        return [n for elt in target.elts for n in _target_names(elt)]
    raise ProgramError(f"{_where(target)}: top-level assignments may only bind plain names")


def _parse_params(node: ast.expr) -> dict[str, ParamSpec]:
    try:
        raw = ast.literal_eval(node)
    except ValueError:
        raise ProgramError(
            f"{_where(node)}: PARAMS must be a literal dict of numbers (no variables, calls or arithmetic)"
        ) from None
    if not isinstance(raw, dict):
        raise ProgramError(f"{_where(node)}: PARAMS must be a dict, got {type(raw).__name__}")

    params: dict[str, ParamSpec] = {}
    for key, spec in raw.items():
        if not isinstance(key, str) or not key:
            raise ProgramError(f"PARAMS keys must be non-empty strings, got {key!r}")
        if not isinstance(spec, dict) or set(spec) != {"init", "low", "high"}:
            raise ProgramError(f'PARAMS[{key!r}] must be a dict with exactly the keys "init", "low", "high"; got {spec!r}')
        vals = {}
        for field in ("init", "low", "high"):
            v = spec[field]
            # bool is an int subclass; True as a bound is almost certainly a mistake
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                raise ProgramError(f"PARAMS[{key!r}][{field!r}] must be a finite number, got {v!r}")
            vals[field] = float(v)
        if not vals["low"] <= vals["init"] <= vals["high"]:
            raise ProgramError(
                f"PARAMS[{key!r}]: need low <= init <= high, got low={vals['low']}, init={vals['init']}, high={vals['high']}"
            )
        params[key] = ParamSpec(name=key, **vals)
    return params


def _check_policy_signature(tree: ast.Module) -> None:
    fn = next(s for s in tree.body if isinstance(s, ast.FunctionDef) and s.name == "policy")
    a = fn.args
    n_pos = len(a.posonlyargs) + len(a.args)
    if n_pos != 2 or a.vararg or a.kwarg or a.kwonlyargs:
        raise ProgramError(f"{_where(fn)}: `policy` must take exactly two positional parameters: `def policy(obs, theta):`")


class _PolicyTimeout(TimeoutError):
    pass


def _with_timeout(fn: PolicyFn, timeout: float) -> PolicyFn:
    """Wrap `fn` so each call raises TimeoutError after `timeout` seconds.

    Uses SIGALRM via setitimer, which only works in the main thread; elsewhere
    the call runs untimed rather than crashing. Any enclosing handler/timer
    is restored afterwards, so nested timeouts (e.g. an evaluation-level
    alarm) keep working. Pure-Python loops are interrupted; a single
    long-running C call (e.g. a huge `sum(range(...))`) is not.
    """
    main_ident = threading.main_thread().ident
    message = f"policy call exceeded the {timeout}s time limit (infinite loop or very slow code?)"

    def on_alarm(signum, frame):
        raise _PolicyTimeout(message)

    # Bind hot-path callables locally: this wrapper runs ~10^5-10^6 times.
    get_ident, sig_signal, setitimer = threading.get_ident, signal.signal, signal.setitimer
    SIGALRM, ITIMER_REAL = signal.SIGALRM, signal.ITIMER_REAL

    def policy(obs, theta):
        if get_ident() != main_ident:
            return fn(obs, theta)
        old_handler = sig_signal(SIGALRM, on_alarm)
        old_delay, old_interval = setitimer(ITIMER_REAL, timeout)
        start = time.perf_counter() if old_delay else 0.0
        try:
            return fn(obs, theta)
        finally:
            setitimer(ITIMER_REAL, 0)
            sig_signal(SIGALRM, old_handler)
            if old_delay:
                # Re-arm the enclosing timer with whatever it had left; if it
                # would already have fired, fire it almost immediately.
                remaining = max(old_delay - (time.perf_counter() - start), 1e-6)
                setitimer(ITIMER_REAL, remaining, old_interval)

    policy.__wrapped__ = fn  # type: ignore[attr-defined]
    return policy
