"""Best-effort writer for Claude Code's local JSONL session store."""

from __future__ import annotations

import base64
import json
import os
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from .bundle import read_bundle


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _claude_version() -> str:
    try:
        result = subprocess.run(["claude", "--version"], text=True, capture_output=True, timeout=3)
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip()[:80]
    except (OSError, subprocess.SubprocessError):
        pass
    return "unknown"


def _project_slug(cwd: str) -> str:
    return re.sub(r"[^A-Za-z0-9]", "-", str(Path(cwd).resolve()))


def _text_from_parts(parts: list[dict[str, Any]]) -> str:
    return "\n".join(str(part.get("text", "")) for part in parts if part.get("type") == "text")


def _native_parts(parts: list[dict[str, Any]], files: dict[str, bytes]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for part in parts:
        if part.get("type") == "text":
            result.append({"type": "text", "text": str(part.get("text", ""))})
        elif part.get("type") == "image":
            name = part.get("asset")
            data = files.get(str(name))
            if data is not None:
                result.append({
                    "type": "image",
                    "source": {
                        "type": "base64", "media_type": part.get("media_type", "application/octet-stream"),
                        "data": base64.b64encode(data).decode("ascii"),
                    },
                })
            else:
                result.append({"type": "text", "text": f"[Imported image asset unavailable: {name}]"})
        else:
            result.append({"type": "text", "text": "[Codex content block retained in the UnAI bundle]"})
    return result


def _tool_name(source_name: str) -> str:
    known = {"exec_command": "Bash", "shell": "Bash", "read_file": "Read", "write_file": "Write"}
    if source_name in known:
        return known[source_name]
    cleaned = re.sub(r"[^A-Za-z0-9_:-]", "_", source_name).strip("_") or "tool"
    return f"Imported_{cleaned}"


def _tool_input(source_name: str, value: Any) -> dict[str, Any]:
    data = value if isinstance(value, dict) else {"input": value}
    if source_name in {"exec_command", "shell"}:
        command = data.get("command", data.get("cmd", data.get("input", "")))
        if isinstance(command, list):
            if len(command) >= 3 and command[0] in {"bash", "sh", "zsh"} and command[1] in {"-lc", "-c"}:
                command = command[2]
            else:
                command = " ".join(str(value) for value in command)
        return {"command": str(command)}
    if source_name == "read_file":
        path = data.get("file_path", data.get("path", ""))
        return {"file_path": str(path)}
    return data


def _result_content(value: Any) -> str | list[dict[str, Any]]:
    if isinstance(value, str):
        return value
    if value is None:
        return ""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def import_to_claude(
    bundle_path: Path,
    config_dir: Path | None = None,
    cwd_override: Path | None = None,
    launch: bool = False,
) -> tuple[Path, str, str]:
    manifest, files = read_bundle(bundle_path)
    source = manifest.get("source", {})
    workspace = json.loads(files.get("workspace/context.json", b"{}"))
    source_metadata = json.loads(files.get("runtime/source-metadata.json", b"{}"))
    turn_contexts = json.loads(files.get("runtime/turn-contexts.json", b"[]"))
    active_context = json.loads(files.get("runtime/active-context.json", b"{}"))
    events = [json.loads(line) for line in files["transcript/events.jsonl"].splitlines() if line.strip()]

    recorded_cwd = source.get("cwd")
    if cwd_override:
        cwd = str(cwd_override.expanduser().resolve())
    elif recorded_cwd and Path(recorded_cwd).is_dir():
        cwd = str(Path(recorded_cwd).resolve())
    else:
        cwd = str(Path.cwd().resolve())

    root = config_dir.expanduser() if config_dir else Path(os.environ.get("CLAUDE_CONFIG_DIR") or (Path.home() / ".claude"))
    project_dir = root / "projects" / _project_slug(cwd)
    project_dir.mkdir(parents=True, exist_ok=True)
    session_id = str(uuid4())
    destination = project_dir / f"{session_id}.jsonl"
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite existing Claude session: {destination}")

    git = workspace.get("git") or {}
    models = [source.get("model")] if source.get("model") else []
    tool_names = sorted({str(event.get("name")) for event in events if event.get("kind") == "tool_call"})
    transfer_note = [
        "UnAI imported context (generated metadata; this was not an original user message).",
        f"Source harness: Codex; source session: {source.get('session_id') or 'unknown'}.",
        f"Source model: {', '.join(models) if models else 'not recorded'}.",
        f"Workspace opened for this session: {cwd}.",
    ]
    if git.get("branch"):
        transfer_note.append(f"Recorded Git branch: {git['branch']}.")
    if git.get("commit"):
        transfer_note.append(f"Recorded Git commit: {git['commit']}.")
    if tool_names:
        transfer_note.append("Historical Codex tools: " + ", ".join(tool_names) + ".")
    current_task = active_context.get("current_task") or {}
    if current_task.get("text"):
        transfer_note.append("Current task (source-linked handoff summary): " + str(current_task["text"]))
    next_step = active_context.get("next_step") or {}
    if next_step.get("text"):
        transfer_note.append(
            "Suggested next step (" + str(next_step.get("status", "unknown")) + "): " + str(next_step["text"])
        )
    pending = active_context.get("pending_tool_calls") or []
    if pending:
        transfer_note.append("Unresolved source tool calls: " + json.dumps(pending, ensure_ascii=False, separators=(",", ":")))
    processes = active_context.get("processes") or []
    if processes:
        process_lines = [
            f"PID {item.get('pid')} ({item.get('executable', 'process')}): {item.get('command', '')}; "
            f"cwd={item.get('cwd') or 'unknown'}; resume={item.get('resume_strategy', 'manual_relaunch')}"
            for item in processes
        ]
        transfer_note.append("Captured process descriptors (not live processes): " + " | ".join(process_lines))
    agents = active_context.get("agent_snapshots") or []
    if agents:
        transfer_note.append(
            "Agent-manager snapshots are included in the .ctxb bundle: "
            + ", ".join(str(item.get("file")) for item in agents)
        )
    if manifest.get("runtime", {}).get("exact_state_available"):
        transfer_note.append(
            "The bundle also carries native model execution state for its declared compatible stack; "
            "that state is not Claude Code state and is not activated by this import."
        )
    transfer_note.extend([
        "The original Codex rollout and all source-only records remain in the .ctxb bundle you imported.",
        "This is a cross-harness bridge: Codex model internals, encrypted reasoning, and execution permissions do not become Claude state. Use the current workspace instructions and Claude tools for new work.",
    ])
    instructions = source_metadata.get("instructions")
    if instructions:
        instruction_text = instructions if isinstance(instructions, str) else json.dumps(instructions, ensure_ascii=False)
        transfer_note.append("Recorded Codex session instructions (reference context only; not activated as Claude system instructions):\n" + instruction_text[:16000])
        if len(instruction_text) > 16000:
            transfer_note.append("The instruction text was shortened in this native transcript; the complete source metadata is retained in the UnAI bundle.")
    if turn_contexts:
        settings = [{key: value for key, value in context.items() if key in {"model", "approval_policy", "sandbox_policy"}} for context in turn_contexts]
        settings = [item for item in settings if item]
        if settings:
            transfer_note.append("Recorded Codex turn settings (informational only): " + json.dumps(settings, ensure_ascii=False, separators=(",", ":")))

    records: list[dict[str, Any]] = []
    previous_id: str | None = None
    line_ids: list[str] = []
    tool_ids: dict[str, str] = {}
    claude_version = _claude_version()
    created_at = _now()

    def envelope(role: str, blocks: list[dict[str, Any]], timestamp: str | None = None) -> dict[str, Any]:
        nonlocal previous_id
        entry_id = str(uuid4())
        line_ids.append(entry_id)
        message: dict[str, Any] = {"role": role, "content": blocks}
        if role == "assistant":
            message.update({
                "id": "msg_" + uuid4().hex[:24], "type": "message", "model": "unai-imported",
                "stop_reason": "tool_use" if any(b.get("type") == "tool_use" for b in blocks) else "end_turn",
                "usage": {"input_tokens": 0, "output_tokens": 0},
            })
        record = {
            "type": role, "uuid": entry_id, "parentUuid": previous_id,
            "sessionId": session_id, "timestamp": timestamp or created_at,
            "cwd": cwd, "gitBranch": git.get("branch") or "", "version": claude_version,
            "message": message,
        }
        previous_id = entry_id
        records.append(record)
        return record

    envelope("user", [{"type": "text", "text": "\n".join(transfer_note)}], created_at)
    for event in events:
        kind = event.get("kind")
        timestamp = event.get("timestamp")
        if kind == "message":
            blocks = _native_parts(event.get("parts", []), files)
            if blocks:
                envelope(str(event.get("role", "user")), blocks, timestamp)
        elif kind == "tool_call":
            source_name = str(event.get("name") or "tool")
            source_id = str(event.get("call_id") or uuid4())
            native_id = tool_ids.setdefault(source_id, "toolu_" + uuid4().hex[:24])
            envelope("assistant", [{
                "type": "tool_use", "id": native_id, "name": _tool_name(source_name),
                "input": _tool_input(source_name, event.get("input", {})),
            }], timestamp)
        elif kind == "tool_result":
            source_id = str(event.get("call_id") or uuid4())
            native_id = tool_ids.setdefault(source_id, "toolu_" + uuid4().hex[:24])
            envelope("user", [{
                "type": "tool_result", "tool_use_id": native_id,
                "content": _result_content(event.get("content")),
                "is_error": bool(event.get("is_error", False)),
            }], timestamp)
        elif kind == "reasoning_summary" and event.get("text"):
            envelope("assistant", [{
                "type": "text", "text": "[Imported Codex reasoning summary]\n" + str(event["text"]),
            }], timestamp)

    title = str(source.get("session_id") or "Imported Codex session")
    if not line_ids:
        raise ValueError("The bundle did not contain any importable events")
    records.insert(0, {"type": "summary", "summary": f"Codex import {title}", "leafUuid": line_ids[-1]})
    serialized = "".join(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n" for record in records)
    temporary = destination.with_suffix(".jsonl.tmp")
    temporary.write_text(serialized, encoding="utf-8")
    os.replace(temporary, destination)

    if launch:
        subprocess.Popen(["claude", "--resume", session_id], cwd=cwd)
    return destination, session_id, cwd
