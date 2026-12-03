"""Current repository implementation fingerprints; never copies or runs code."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform


def canonical_id(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def current_implementation(root: Path) -> dict:
    """Identify current algorithm/prompt code and installed dependencies.

    Include few-shot programs and dependency specifications. Model profiles,
    protocol data, docs and tests do not change the algorithm fingerprint.
    """
    root = root.resolve()
    files = {}
    paths = [path for folder in ("src", "scripts", "programs") for path in (root / folder).rglob("*.py")]
    paths.extend(root / name for name in ("pyproject.toml", "uv.lock", ".python-version"))
    for path in sorted(paths):
        if not path.resolve().is_relative_to(root):
            raise ValueError(f"implementation symlink leaves repository: {path}")
        files[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    environment = {"python": platform.python_version(), **{
        name: importlib.metadata.version(name) for name in ("numpy", "cma", "open_spiel", "scipy", "anthropic", "openai")
    }}
    return {"implementation_files": files, "implementation_id": canonical_id(files),
            "environment": environment, "environment_id": canonical_id(environment)}
