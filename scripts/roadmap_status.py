"""Read-only progress for Task 2 and optional recorded roadmap dependencies.

    uv run python scripts/roadmap_status.py
    uv run python scripts/roadmap_status.py --json --no-health-check

Reads artifacts and /proc, and optionally GETs the local server's /health.
Never generates model output, queries CUDA, or controls processes.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import ipaddress
import json
from pathlib import Path
import urllib.error
import urllib.parse
import urllib.request

import yaml

ROOT = Path(__file__).resolve().parents[1]


def pid_alive(pid: int | None, proc_root: Path = Path("/proc")) -> bool | None:
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return None
    if not proc_root.exists():
        return None
    try:
        # The command name may itself contain spaces or parentheses.
        state = (proc_root / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()[0]
        return state not in {"Z", "X"}
    except FileNotFoundError:
        return False
    except (OSError, IndexError):
        return None


def _mapping(path: Path, errors: list[str], *, yaml_file: bool = False) -> dict:
    try:
        text = path.read_text()
        value = yaml.safe_load(text) if yaml_file else json.loads(text)
        if not isinstance(value, dict):
            raise ValueError("expected a mapping")
        return value
    except FileNotFoundError:
        return {}
    except (OSError, ValueError, yaml.YAMLError) as exc:
        errors.append(f"{path}: {exc}")
        return {}


def _records(path: Path) -> tuple[list[dict], int]:
    rows, unreadable = [], 0
    try:
        with path.open() as stream:
            for line in stream:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise ValueError("expected an object")
                    rows.append(row)
                except ValueError:
                    unreadable += 1  # May be the writer's unfinished final line.
    except FileNotFoundError:
        pass
    except OSError:
        unreadable += 1
    return rows, unreadable


def _path(value: str | None, default: Path, root: Path) -> Path:
    path = Path(value) if value else default
    return path if path.is_absolute() else root / path


def _pid_file(path: Path) -> int | None:
    try:
        return int(path.read_text().strip())
    except (OSError, ValueError):
        return None


def health(base_url: str | None, *, enabled: bool = True) -> dict:
    if not enabled:
        return {"state": "not checked"}
    parsed = urllib.parse.urlsplit(base_url or "")
    host = parsed.hostname or ""
    try:
        local = host == "localhost" or ipaddress.ip_address(host).is_loopback
    except ValueError:
        local = False
    if parsed.scheme not in {"http", "https"} or not local:
        return {"state": "not checked", "reason": "no local server URL"}
    # Only the loopback service's health endpoint is contacted, never generation.
    url = urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, "/health", "", ""))
    try:
        with urllib.request.urlopen(url, timeout=2) as response:
            return {"state": "healthy" if response.status == 200 else "unhealthy",
                    "http_status": response.status, "url": url}
    except (OSError, urllib.error.URLError) as exc:
        return {"state": "unreachable", "url": url, "error": str(exc)}


def _usage(rows: list[dict]) -> dict:
    def total(field: str) -> int:
        return sum(v for row in rows if isinstance(v := row.get(field), int) and not isinstance(v, bool))
    return {"calls": len(rows), "input_tokens": total("input_tokens"),
            "output_tokens": total("output_tokens"), "errors": sum("error" in row for row in rows)}


def collect(task_dir: Path, *, root: Path = ROOT, roadmap_path: Path | None = None,
            check_health: bool = True) -> dict:
    now = datetime.now(timezone.utc)
    errors: list[str] = []
    task_dir = task_dir.resolve()
    job = _mapping(task_dir / "job.json", errors)
    cfg_path = _path(job.get("config"), task_dir / "e1.yaml", root)
    cfg = _mapping(cfg_path, errors, yaml_file=True)
    out = _path(cfg.get("out"), task_dir / "e1", root)
    command = job.get("command") or []
    if "--out" in command and command.index("--out") + 1 < len(command):
        out = _path(command[command.index("--out") + 1], out, root)
    games = cfg.get("games") or sorted(p.name for p in out.glob("*") if (p / "starts").is_dir())
    progress = {}
    for game in games:
        records, incomplete = [], 0
        for path in sorted((out / game / "starts").glob("sample_*.json")):
            sample = _mapping(path, errors)
            if isinstance(sample.get("valid"), bool):
                records.append(sample)
            else:
                incomplete += 1
        progress[game] = {"completed": len(records), "expected": cfg.get("n_starts"),
                         "valid": sum(s["valid"] for s in records),
                         "unreadable_or_incomplete": incomplete}

    log_path = _path(cfg.get("log_path"), task_dir / "e1_calls.jsonl", root)
    calls, bad_lines = _records(log_path)
    usage = {"path": str(log_path), "total": _usage(calls), "unreadable_lines": bad_lines}
    for label, value in (("cached", True), ("uncached", False)):
        usage[label] = _usage([row for row in calls if row.get("cached") is value])
    usage["unknown_cache_status"] = sum(not isinstance(row.get("cached"), bool) for row in calls)

    server_dir = task_dir / "local_server"
    server_pid = _pid_file(server_dir / "server.pid")
    memory, bad_samples = _records(server_dir / "gpu-memory.jsonl")
    memory_summary = {"path": str(server_dir / "gpu-memory.jsonl"), "samples": len(memory),
                      "unreadable_lines": bad_samples, "last": memory[-1] if memory else None,
                      "note": "Observed samples, not an exact memory peak."}
    if memory:
        for field, operation, label in (("engine_memory_mib", max, "max_engine_memory_mib"),
                                        ("gpu_memory_free_mib", min, "min_gpu_free_mib")):
            values = [row[field] for row in memory if isinstance(row.get(field), (int, float))]
            memory_summary[label] = operation(values) if values else None
        try:
            observed = datetime.fromisoformat(memory[-1]["timestamp_utc"])
            memory_summary["last_sample_age_seconds"] = round((now - observed).total_seconds(), 1)
        except (KeyError, TypeError, ValueError):
            memory_summary["last_sample_age_seconds"] = None
    task = {
        "job": {**job, "pid_alive": pid_alive(job.get("pid")), "config": str(cfg_path)},
        "out": str(out), "report_exists": (out / "report.json").exists(),
        "games": progress, "llm": usage,
        "server": {"pid": server_pid, "pid_alive": pid_alive(server_pid),
                   "health": health((cfg.get("client") or {}).get("base_url"), enabled=check_health),
                   "memory": memory_summary},
    }
    result = {"observed_at_utc": now.isoformat(), "task2": task, "artifact_errors": errors}
    roadmap_path = roadmap_path or root / "results/roadmap_status.json"
    if roadmap_path.exists():
        result["roadmap"] = _mapping(roadmap_path, errors)
        result["roadmap_path"] = str(roadmap_path)
    return result


def render(status: dict) -> str:
    task = status["task2"]
    job = task["job"]
    lines = [f"Task 2: recorded state={job.get('state', 'unknown')}; "
             f"PID={job.get('pid')}; alive={job['pid_alive']}"]
    for game, counts in task["games"].items():
        lines.append(f"  {game}: {counts['completed']}/{counts['expected']} generation samples complete, "
                     f"{counts['valid']} valid; incomplete metadata={counts['unreadable_or_incomplete']}")
    lines.append(f"  Final report: {'present' if task['report_exists'] else 'not written'} ({task['out']})")
    for kind in ("cached", "uncached"):
        usage = task["llm"][kind]
        lines.append(f"  LLM {kind}: {usage['calls']} calls, {usage['input_tokens']} input / "
                     f"{usage['output_tokens']} output tokens, {usage['errors']} errors")
    lines.append(f"  Call log unreadable lines: {task['llm']['unreadable_lines']}")
    server = task["server"]
    lines.append(f"  Local server: {server['health']['state']}; PID={server['pid']}; alive={server['pid_alive']}")
    memory = server["memory"]
    if memory["last"]:
        last = memory["last"]
        lines.append(f"  GPU sample: engine={last.get('engine_memory_mib')} MiB, "
                     f"free={last.get('gpu_memory_free_mib')} MiB; "
                     f"age={memory['last_sample_age_seconds']}s; "
                     f"observed maximum engine={memory['max_engine_memory_mib']} MiB")
    else:
        lines.append("  GPU samples: none recorded")
    if "roadmap" in status:
        lines.append("Recorded roadmap dependencies:")
        tasks = status["roadmap"].get("tasks", status["roadmap"])
        if isinstance(tasks, dict):
            lines.extend(f"  {name}: {json.dumps(value, ensure_ascii=False)}" for name, value in tasks.items())
        else:
            lines.append(f"  {json.dumps(tasks, ensure_ascii=False)}")
    lines.extend(f"  Artifact read error: {error}" for error in status["artifact_errors"])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-dir", type=Path, default=ROOT / "results/task2")
    parser.add_argument("--roadmap-status", type=Path, default=ROOT / "results/roadmap_status.json")
    parser.add_argument("--json", action="store_true", help="print machine-readable JSON")
    parser.add_argument("--no-health-check", action="store_true", help="read files and /proc only")
    args = parser.parse_args()
    status = collect(args.task_dir, roadmap_path=args.roadmap_status, check_health=not args.no_health_check)
    print(json.dumps(status, indent=2) if args.json else render(status))


if __name__ == "__main__":
    main()
