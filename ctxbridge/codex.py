"""Codex rollout discovery and loss-aware normalization."""

from __future__ import annotations

import base64
import hashlib
import json
import mimetypes
import os
import re
from pathlib import Path
from typing import Any


def read_records(path: Path) -> tuple[bytes, list[dict[str, Any]]]:
    raw = path.read_bytes()
    records: list[dict[str, Any]] = []
    for number, line in enumerate(raw.splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in rollout line {number}: {exc.msg}") from exc
        if not isinstance(record, dict):
            raise ValueError(f"Rollout line {number} is not a JSON object")
        records.append(record)
    if not records:
        raise ValueError("The Codex rollout is empty")
    return raw, records


def session_metadata(records: list[dict[str, Any]]) -> dict[str, Any]:
    for record in records:
        if record.get("type") == "session_meta" and isinstance(record.get("payload"), dict):
            return dict(record["payload"])
    raise ValueError("No Codex session_meta record was found in the rollout")


def _json_value(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return {"raw": value}
    return value


def _image_asset(block: dict[str, Any], assets: dict[str, bytes]) -> dict[str, Any] | None:
    source = block.get("image_url") or block.get("url") or block.get("data")
    if isinstance(source, dict):
        source = source.get("url") or source.get("data")
    if not isinstance(source, str) or not source.startswith("data:") or "," not in source:
        return None
    header, encoded = source.split(",", 1)
    mime = header[5:].split(";", 1)[0] or "application/octet-stream"
    try:
        content = base64.b64decode(encoded, validate=True)
    except (ValueError, base64.binascii.Error):
        return None
    digest = hashlib.sha256(content).hexdigest()
    extension = mimetypes.guess_extension(mime) or ".bin"
    name = f"artifacts/{digest}{extension}"
    assets[name] = content
    return {"type": "image", "asset": name, "media_type": mime, "sha256": digest}


def _parts(content: Any, assets: dict[str, bytes]) -> list[dict[str, Any]]:
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    if not isinstance(content, list):
        if content is None:
            return []
        return [{"type": "opaque", "value": content}]
    result: list[dict[str, Any]] = []
    for block in content:
        if isinstance(block, str):
            result.append({"type": "text", "text": block})
            continue
        if not isinstance(block, dict):
            result.append({"type": "opaque", "value": block})
            continue
        kind = block.get("type", "opaque")
        if kind in {"input_text", "output_text", "text"}:
            result.append({"type": "text", "text": str(block.get("text", ""))})
        elif kind in {"input_image", "image"}:
            image = _image_asset(block, assets)
            result.append(image or {"type": "opaque", "value": block})
        else:
            result.append({"type": "opaque", "value": block})
    return result


def normalize_records(
    records: list[dict[str, Any]], assets: dict[str, bytes]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build common events while retaining source line ordinals for every record."""
    canonical_results: set[str] = set()
    for record in records:
        if record.get("type") != "event_msg":
            continue
        payload = record.get("payload") or {}
        event_type = payload.get("type") or payload.get("event")
        if event_type in {"exec_command_end", "web_search_end", "custom_tool_call_end"}:
            call_id = payload.get("call_id") or payload.get("id")
            if call_id:
                canonical_results.add(str(call_id))

    events: list[dict[str, Any]] = []
    turn_contexts: list[dict[str, Any]] = []
    for ordinal, record in enumerate(records, 1):
        record_type = record.get("type", "unknown")
        payload = record.get("payload") or {}
        if not isinstance(payload, dict):
            payload = {"value": payload}
        timestamp = record.get("timestamp")
        base = {"ordinal": ordinal, "timestamp": timestamp, "source_type": record_type}

        if record_type == "session_meta":
            continue
        if record_type == "turn_context":
            turn_contexts.append(dict(payload))
            events.append({**base, "kind": "runtime_context", "context": payload})
            continue
        if record_type == "response_item":
            kind = payload.get("type")
            if kind == "message":
                role = payload.get("role")
                if role in {"user", "assistant"}:
                    events.append({**base, "kind": "message", "role": role, "parts": _parts(payload.get("content"), assets)})
                else:
                    events.append({**base, "kind": "opaque_record", "record_type": "response_item/message", "role": role})
            elif kind == "reasoning":
                summary = payload.get("summary") or []
                text = "\n".join(
                    str(item.get("text", "")) for item in summary
                    if isinstance(item, dict) and item.get("type") == "summary_text"
                )
                if text:
                    events.append({**base, "kind": "reasoning_summary", "text": text})
                else:
                    events.append({**base, "kind": "opaque_record", "record_type": "response_item/reasoning"})
            elif kind in {"function_call", "custom_tool_call", "web_search_call"}:
                args = payload.get("arguments", payload.get("input", payload.get("action", {})))
                tool_input = _json_value(args)
                if not isinstance(tool_input, dict):
                    tool_input = {"input": tool_input}
                events.append({
                    **base, "kind": "tool_call", "call_id": str(payload.get("call_id") or payload.get("id") or f"codex-call-{ordinal}"),
                    "name": str(payload.get("name") or kind), "input": tool_input,
                })
            elif kind == "function_call_output":
                call_id = str(payload.get("call_id") or "")
                if call_id and call_id in canonical_results:
                    continue
                events.append({
                    **base, "kind": "tool_result", "call_id": call_id or f"codex-call-{ordinal}",
                    "content": payload.get("output", payload.get("content", "")),
                    "is_error": bool(payload.get("is_error", False)),
                })
            else:
                events.append({**base, "kind": "opaque_record", "record_type": f"response_item/{kind}"})
            continue

        if record_type == "event_msg":
            kind = payload.get("type") or payload.get("event")
            if kind in {"exec_command_end", "web_search_end", "custom_tool_call_end"}:
                call_id = str(payload.get("call_id") or payload.get("id") or f"codex-call-{ordinal}")
                output = payload.get("aggregated_output", payload.get("output", payload.get("results", "")))
                events.append({
                    **base, "kind": "tool_result", "call_id": call_id,
                    "content": output, "is_error": bool(payload.get("exit_code", 0)),
                    "exit_code": payload.get("exit_code"),
                })
            else:
                events.append({**base, "kind": "opaque_record", "record_type": f"event_msg/{kind}"})
            continue

        events.append({**base, "kind": "opaque_record", "record_type": str(record_type)})
    return events, turn_contexts


def discover_sessions() -> list[tuple[Path, dict[str, Any]]]:
    codex_home = Path(os.environ.get("CODEX_HOME") or (Path.home() / ".codex"))
    roots = [codex_home / "sessions", codex_home / "archived_sessions"]
    found: list[tuple[Path, dict[str, Any]]] = []
    seen: set[Path] = set()
    for root in roots:
        if not root.is_dir():
            continue
        for path in root.rglob("rollout-*.jsonl"):
            try:
                resolved = path.resolve()
                if resolved in seen:
                    continue
                seen.add(resolved)
                meta: dict[str, Any] | None = None
                with path.open("r", encoding="utf-8") as stream:
                    for line in stream:
                        try:
                            record = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if not isinstance(record, dict):
                            continue
                        if record.get("type") == "session_meta" and isinstance(record.get("payload"), dict):
                            meta = dict(record["payload"])
                        elif record.get("type") == "turn_context" and meta is not None:
                            context = record.get("payload") or {}
                            if isinstance(context, dict) and context.get("model"):
                                meta.setdefault("model", context["model"])
                        elif record.get("type") in {"response_item", "event_msg"}:
                            break
                if meta is not None and meta.get("id"):
                    found.append((path, meta))
            except (OSError, ValueError):
                continue
    found.sort(key=lambda item: str(item[1].get("timestamp", "")), reverse=True)
    return found


def resolve_session(value: str) -> Path:
    candidate = Path(value).expanduser()
    if candidate.is_file():
        return candidate.resolve()
    matches = []
    for path, meta in discover_sessions():
        session_id = str(meta.get("id", ""))
        if session_id == value or (len(value) >= 6 and session_id.startswith(value)):
            matches.append(path)
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError(f"Session prefix {value!r} is ambiguous; pass a longer prefix")
    raise ValueError(f"No Codex rollout found for {value!r}; pass a file path or run `unai sessions`")
