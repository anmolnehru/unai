"""Best-effort, evidence-linked snapshots of work around a transcript."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


_SECRET_FLAG = re.compile(
    r"(?i)(--(?:api[-_]?key|access[-_]?token|refresh[-_]?token|auth(?:orization)?|"
    r"token|password|passwd|secret|client[-_]?secret|private[-_]?key)(?:=|\s+))([^\s]+)"
)
_SECRET_ASSIGNMENT = re.compile(
    r"(?i)(\b(?:api[-_]?key|access[-_]?token|refresh[-_]?token|password|passwd|"
    r"token|secret|client[-_]?secret|authorization)\s*[=:]\s*)([^\s,;]+)"
)
_AUTHORIZATION_HEADER = re.compile(r"(?i)(\bauthorization\s*:\s*)(?:Bearer\s+)?[^\s,;]+")
_BEARER = re.compile(r"(?i)(\bbearer\s+)[A-Za-z0-9._~+/=-]+")
_URI_CREDENTIALS = re.compile(r"(://[^:/\s]+:)[^@/\s]+(@)")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def redact_command(command: str) -> str:
    """Redact common credential arguments without retaining process environments."""
    value = _SECRET_FLAG.sub(r"\1[REDACTED]", command)
    value = _AUTHORIZATION_HEADER.sub(r"\1[REDACTED]", value)
    value = _SECRET_ASSIGNMENT.sub(r"\1[REDACTED]", value)
    value = _BEARER.sub(r"\1[REDACTED]", value)
    return _URI_CREDENTIALS.sub(r"\1[REDACTED]\2", value)


def _process_cwd(pid: int) -> str | None:
    proc_link = Path(f"/proc/{pid}/cwd")
    try:
        return os.readlink(proc_link)
    except OSError:
        pass
    try:
        result = subprocess.run(
            ["lsof", "-a", "-p", str(pid), "-d", "cwd", "-Fn"],
            text=True, capture_output=True, check=True, timeout=3,
        )
        return next((line[1:] for line in result.stdout.splitlines() if line.startswith("n")), None)
    except (OSError, subprocess.SubprocessError):
        return None


def describe_process(pid: int) -> dict[str, Any]:
    """Capture a process descriptor only; this does not copy its memory or restart it."""
    if pid <= 0:
        raise ValueError("Process IDs must be positive integers")
    try:
        result = subprocess.run(
            ["ps", "-ww", "-p", str(pid), "-o", "pid=,ppid=,stat=,lstart=,args="],
            text=True, capture_output=True, check=True, timeout=3,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError(f"Cannot inspect process {pid}: {exc}") from exc
    columns = result.stdout.strip().split(None, 8)
    if len(columns) < 9:
        raise ValueError(f"Process {pid} is not running or its descriptor could not be read")
    actual_pid, parent_pid, state = columns[:3]
    started_at = " ".join(columns[3:8])
    executable = columns[8].split(None, 1)[0]
    # Retaining a redacted argv is useful for diagnosis, but environment
    # variables and process memory are never read.
    raw_command = columns[8]
    return {
        "pid": int(actual_pid),
        "parent_pid": int(parent_pid),
        "state": state,
        "started_at": started_at,
        "executable": executable,
        "command": redact_command(raw_command),
        "cwd": _process_cwd(pid),
        "captured_at": _now(),
        "resume_strategy": "manual_relaunch",
        "limitations": ["Descriptor only; process memory, file descriptors, environment and in-flight requests are not captured."],
    }


def _event_text(event: dict[str, Any]) -> str:
    return "\n".join(
        str(part.get("text", "")) for part in event.get("parts", [])
        if isinstance(part, dict) and part.get("type") == "text"
    ).strip()


def _excerpt(value: str, limit: int = 1200) -> str:
    compact = " ".join(value.split())
    return compact if len(compact) <= limit else compact[: limit - 1].rstrip() + "…"


def build_continuation(
    events: list[dict[str, Any]],
    *,
    current_task: str | None = None,
    next_step: str | None = None,
    processes: list[dict[str, Any]] | None = None,
    agent_snapshots: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Derive a conservative continuation record with links to the source events."""
    user_events = [event for event in events if event.get("kind") == "message" and event.get("role") == "user"]
    assistant_events = [event for event in events if event.get("kind") == "message" and event.get("role") == "assistant"]
    latest_user = user_events[-1] if user_events else None
    latest_assistant = assistant_events[-1] if assistant_events else None
    latest_user_text = _event_text(latest_user) if latest_user else ""

    calls: dict[str, dict[str, Any]] = {}
    completed: set[str] = set()
    for event in events:
        if event.get("kind") == "tool_call":
            calls[str(event.get("call_id") or event.get("ordinal"))] = event
        elif event.get("kind") == "tool_result":
            completed.add(str(event.get("call_id") or ""))
    pending = [
        {"call_id": call_id, "name": event.get("name"), "source_ordinal": event.get("ordinal")}
        for call_id, event in calls.items()
        if call_id not in completed
    ]

    if current_task is not None:
        task = {"text": _excerpt(current_task), "source": "user_override", "evidence": []}
    elif latest_user_text:
        task = {
            "text": _excerpt(latest_user_text), "source": "latest_user_message",
            "evidence": [{"ordinal": latest_user.get("ordinal"), "role": "user"}],
        }
    else:
        task = {"text": None, "source": "unknown", "evidence": []}

    if next_step is not None:
        step = {"text": _excerpt(next_step), "status": "user_supplied", "evidence": []}
    elif pending:
        step = {
            "text": "Resolve the pending tool call(s), then continue the current request.",
            "status": "blocked_on_tool", "evidence": [
                {"ordinal": item["source_ordinal"], "call_id": item["call_id"]} for item in pending
            ],
        }
    elif latest_user and (
        not latest_assistant
        or int(latest_assistant.get("ordinal", 0)) < int(latest_user.get("ordinal", 0))
    ):
        step = {
            "text": "Continue the latest user request.", "status": "actionable",
            "evidence": [{"ordinal": latest_user.get("ordinal"), "role": "user"}],
        }
    elif latest_assistant:
        step = {
            "text": "Await the user's next instruction.", "status": "waiting_for_user",
            "evidence": [{"ordinal": latest_assistant.get("ordinal"), "role": "assistant"}],
        }
    else:
        step = {"text": None, "status": "unknown", "evidence": []}

    latest_update = None
    if latest_assistant:
        assistant_text = _event_text(latest_assistant)
        if assistant_text:
            latest_update = {
                "text": _excerpt(assistant_text),
                "evidence": [{"ordinal": latest_assistant.get("ordinal"), "role": "assistant"}],
            }

    return {
        "schema": "unai.active-context/v1",
        "captured_at": _now(),
        "summary_method": "deterministic_event_rules",
        "current_task": task,
        "next_step": step,
        "latest_assistant_update": latest_update,
        "pending_tool_calls": pending,
        "processes": processes or [],
        "agent_snapshots": agent_snapshots or [],
        "limitations": [
            "Task and next step are grounded in recorded events or explicit user overrides; no language-model guess was used.",
            "Process descriptors and agent snapshots do not restore external process memory or in-flight requests.",
        ],
    }


def read_agent_snapshot(path: Path) -> tuple[dict[str, Any], bytes]:
    raw = path.expanduser().read_bytes()
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Agent snapshot {path} must contain JSON: {exc.msg}") from exc
    if not isinstance(parsed, (dict, list)):
        raise ValueError(f"Agent snapshot {path} must contain a JSON object or array")
    digest = hashlib.sha256(raw).hexdigest()
    return {
        "file": f"runtime/agent-snapshots/{digest}.json",
        "sha256": digest,
        "source_name": path.name,
    }, raw
