"""Release only the recorded local server lease after Task 2 is inactive."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import signal
import time

from roadmap_status import pid_alive

TERMINAL = {"complete", "failed", "stopped", "cancelled"}


def process_identity(pid: int, proc_root: Path = Path("/proc")) -> dict | None:
    """Read PID identity twice around cmdline/PGID to detect a concurrent exit."""
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        raise ValueError("lease PID must be a positive integer")
    directory = proc_root / str(pid)
    try:
        before = (directory / "stat").read_text().rsplit(")", 1)[1].split()
        if before[0] in {"Z", "X"}:
            return None
        command = (directory / "cmdline").read_bytes()
        pgid = os.getpgid(pid)
        after = (directory / "stat").read_text().rsplit(")", 1)[1].split()
    except (FileNotFoundError, ProcessLookupError):
        return None
    if before[19] != after[19] or after[0] in {"Z", "X"}:
        raise ValueError("process changed while its identity was being read")
    return {"pid": pid, "start_ticks": before[19], "pgid": pgid,
            "cmdline_sha256": hashlib.sha256(command).hexdigest()}


def task2_activity(job: dict, proc_root: Path = Path("/proc")) -> str | None:
    """Return an activity/uncertainty reason; None means E1 is inactive."""
    alive = pid_alive(job.get("pid"), proc_root)
    if alive is not False:
        return "Task 2 supervisor is alive or its liveness cannot be verified"
    command = job.get("command") or []
    if len(command) < 2 or "--config" not in command or command.index("--config") + 1 >= len(command):
        return "Task 2 command is unavailable; cannot verify experiment exit"
    script, config = command[1], command[command.index("--config") + 1]
    for directory in proc_root.iterdir():
        if not directory.name.isdigit():
            continue
        try:
            # The experiment is launched by this user. Do not inspect other
            # users' process arguments or treat their processes as our lease.
            if directory.stat().st_uid != os.getuid():
                continue
            if pid_alive(int(directory.name), proc_root) is False:
                continue
            arguments = [os.fsdecode(arg) for arg in (directory / "cmdline").read_bytes().split(b"\0") if arg]
        except FileNotFoundError:
            continue
        except OSError:
            return "could not verify one of this user's processes while checking Task 2 exit"
        if script in arguments and "--config" in arguments:
            at = arguments.index("--config") + 1
            if at < len(arguments) and arguments[at] == config:
                return f"Task 2 experiment PID {directory.name} remains active"
    return None


def cleanup_lease(lease_path: Path, task2_dir: Path, *, grace_seconds: float = 3) -> dict:
    """SIGTERM exact recorded identities only; uncertainty causes a safe skip."""
    result = {"lease": str(lease_path), "state": "skipped", "signals": []}
    try:
        job = json.loads((task2_dir / "job.json").read_text())
        if job.get("state") not in TERMINAL:
            result["reason"] = "Task 2 is not terminal; the server is still leased to E1"
            return result
        deadline = time.monotonic() + grace_seconds
        while reason := task2_activity(job):
            if time.monotonic() >= deadline:
                result["reason"] = reason
                return result
            time.sleep(min(0.2, max(0, deadline - time.monotonic())))
        lease = json.loads(lease_path.read_text())
        records = {name: lease[name] for name in ("server", "sampler")}
        if records["server"]["pid"] == records["sampler"]["pid"]:
            raise ValueError("server and sampler lease PIDs must differ")
        if records["server"]["pgid"] != records["server"]["pid"]:
            raise ValueError("server lease does not identify its own process group")
        # Verify every live identity before sending the first signal. Missing
        # processes have already exited; mismatches may indicate PID reuse.
        current = {}
        for name, record in records.items():
            expected = {key: record[key] for key in ("pid", "start_ticks", "cmdline_sha256", "pgid")}
            current[name] = process_identity(record["pid"])
            if current[name] is not None and current[name] != expected:
                raise ValueError(f"{name} process identity differs from lease; possible PID reuse")
        for name, record in records.items():
            if current[name] is None:
                continue
            # Recheck immediately before signaling, including the server PGID.
            if process_identity(record["pid"]) != current[name]:
                raise ValueError(f"{name} process changed before signaling")
            try:
                if name == "server":
                    os.killpg(record["pgid"], signal.SIGTERM)
                else:
                    os.kill(record["pid"], signal.SIGTERM)
                result["signals"].append({"target": name, "pid": record["pid"], "signal": "SIGTERM"})
            except ProcessLookupError:
                pass
        result.update(state="signaled" if result["signals"] else "already_exited",
                      reason="verified recorded identities; no SIGKILL or unrelated process control")
    except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
        result["reason"] = str(error)
        if result["signals"]:
            result["state"] = "partially_signaled"
    return result
