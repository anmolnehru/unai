"""Capture and bridge local Ollama chat sessions through UnAI bundles."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from uuid import uuid4

from .bundle import create_event_bundle, read_bundle


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def api_json(base_url: str, route: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    url = base_url.rstrip("/") + route
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST" if data is not None else "GET",
    )
    try:
        with urlopen(request, timeout=600) as response:
            return json.loads(response.read())
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"Ollama API {route} returned HTTP {exc.code}: {detail}") from exc
    except URLError as exc:
        raise RuntimeError(f"Cannot reach Ollama at {base_url}: {exc.reason}") from exc


def model_info(base_url: str, model: str) -> dict[str, Any]:
    listing = api_json(base_url, "/api/tags")
    for item in listing.get("models", []):
        if item.get("name") == model or item.get("model") == model:
            details = item.get("details") or {}
            return {
                key: item[key]
                for key in ("name", "model", "digest", "size", "modified_at")
                if item.get(key) is not None
            } | {
                "details": {
                    key: details[key]
                    for key in (
                        "format", "family", "families", "parameter_size",
                        "quantization_level", "context_length", "embedding_length",
                    )
                    if key in details
                }
            }
    raise RuntimeError(f"Model {model!r} is not installed. Pull it first with `ollama pull {model}`.")


def chat(base_url: str, model: str, messages: list[dict[str, Any]]) -> str:
    result = api_json(base_url, "/api/chat", {
        "model": model,
        "messages": messages,
        "stream": False,
    })
    return str(result.get("message", {}).get("content", ""))


def _read_user_message(input_fn: Callable[[str], str], output_fn: Callable[[str], None]) -> str:
    content = input_fn("You> ")
    if content.strip() != '"""':
        return content
    output_fn('Paste a multi-line message; enter """ on its own line to send it.')
    lines = []
    while True:
        line = input_fn("...> ")
        if line.strip() == '"""':
            return "\n".join(lines)
        lines.append(line)


def _text(event: dict[str, Any]) -> str:
    return "\n".join(
        str(part.get("text", ""))
        for part in event.get("parts", [])
        if part.get("type") == "text"
    )


def write_session_bundle(
    *,
    destination: Path,
    session_id: str,
    model: str,
    source_dir: Path,
    base_url: str,
    messages: list[dict[str, Any]],
    model_details: dict[str, Any],
    started_at: str,
    parent_bundle_id: str | None = None,
    capture_method: str = "unai-run-api-chat",
    api_exchanges: list[dict[str, Any]] | None = None,
    runtime_details: dict[str, Any] | None = None,
    turn_contexts: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    events = [
        {
            "ordinal": ordinal,
            "timestamp": message.get("timestamp", _now()),
            "source_type": "ollama.chat",
            "kind": "message",
            "role": message["role"],
            "parts": [{"type": "text", "text": str(message.get("content", ""))}],
        }
        for ordinal, message in enumerate(messages, start=1)
    ]
    source_record = {
        "schema": "unai.ollama-session/v1",
        "session_id": session_id,
        "model": model,
        "cwd": str(source_dir),
        "ollama_url": base_url,
        "started_at": started_at,
        "updated_at": _now(),
        "messages": messages,
    }
    if api_exchanges is not None:
        source_record["api_exchanges"] = api_exchanges
    destination.parent.mkdir(parents=True, exist_ok=True)
    local_store = destination.parent.parent
    local_ignore = local_store / ".gitignore"
    if not local_ignore.exists():
        local_ignore.write_text("*\n!.gitignore\n", encoding="utf-8")
    source = {
        "harness": "ollama-chat",
        "session_id": session_id,
        "model": model,
        "runtime": "ollama",
        "started_at": started_at,
        "cwd": str(source_dir),
    }
    if parent_bundle_id:
        source["parent_bundle_id"] = parent_bundle_id
    return create_event_bundle(
        destination=destination,
        source=source,
        events=events,
        source_records=(json.dumps(source_record, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
        source_record_file="source/ollama-chat.json",
        runtime_metadata={
            "runtime": "ollama",
            "ollama_url": base_url,
            "model_info": model_details,
            "capture_method": capture_method,
            "imported_from_bundle_id": parent_bundle_id,
        } | (runtime_details or {}),
        turn_contexts=turn_contexts,
        workspace={"cwd": str(source_dir), "git": None},
        fidelity_note=(
            "Ollama conversation messages are preserved and replayed as a bridge. "
            "Ollama's live KV cache and hidden runtime state are not transferred."
        ),
    )


def run_recorded_chat(
    model: str,
    source_dir: Path,
    base_url: str = "http://127.0.0.1:11434",
    system_prompt: str | None = None,
    *,
    input_fn: Callable[[str], str] | None = None,
    output_fn: Callable[[str], None] = print,
) -> Path | None:
    """Run an Ollama chat and checkpoint every user/assistant turn to .ctxb."""
    if input_fn is None:
        input_fn = input
    source_dir = source_dir.expanduser().resolve()
    if not source_dir.is_dir():
        raise ValueError(f"Source directory does not exist: {source_dir}")

    details = model_info(base_url, model)
    session_id = str(uuid4())
    started_at = _now()
    bundle_path = source_dir / ".unai" / "sessions" / f"{session_id}.ctxb"
    messages: list[dict[str, Any]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt, "timestamp": _now()})

    output_fn(f"UnAI is recording {model} to {bundle_path}")
    output_fn('Enter /bye or /exit to finish. Use """ on a line by itself for a multi-line message.')
    while True:
        try:
            content = _read_user_message(input_fn, output_fn)
        except EOFError:
            break
        except KeyboardInterrupt:
            output_fn("\nFinishing this session.")
            break
        content = content.strip()
        if content.casefold() in {"/bye", "/exit", "/quit"}:
            break
        if not content:
            continue

        messages.append({"role": "user", "content": content, "timestamp": _now()})
        answer = chat(base_url, model, [
            {"role": item["role"], "content": item["content"]}
            for item in messages
        ])
        messages.append({"role": "assistant", "content": answer, "timestamp": _now()})
        write_session_bundle(
            destination=bundle_path,
            session_id=session_id,
            model=model,
            source_dir=source_dir,
            base_url=base_url,
            messages=messages,
            model_details=details,
            started_at=started_at,
        )
        output_fn(f"{model}> {answer}")
        output_fn(f"Saved session bundle: {bundle_path}")

    if not messages:
        output_fn("No messages were recorded.")
        return None
    output_fn(f"Session bundle ready: {bundle_path}")
    return bundle_path


def find_latest_session(source_dir: Path, source_model: str) -> tuple[Path, dict[str, Any], dict[str, bytes]]:
    source_dir = source_dir.expanduser().resolve()
    sessions_dir = source_dir / ".unai" / "sessions"
    matches: list[tuple[int, Path, dict[str, Any], dict[str, bytes]]] = []
    if sessions_dir.is_dir():
        for path in sessions_dir.glob("*.ctxb"):
            try:
                manifest, files = read_bundle(path)
            except ValueError:
                continue
            source = manifest.get("source", {})
            if source.get("harness") == "ollama-chat" and source.get("model") == source_model:
                matches.append((path.stat().st_mtime_ns, path, manifest, files))
    if not matches:
        raise ValueError(
            f"No UnAI-captured session for {source_model!r} under {source_dir}. "
            "Start a normal `ollama run` after installing the UnAI capture shim, "
            f"or use `unai run {source_model} --dir {source_dir}`."
        )
    _, path, manifest, files = max(matches, key=lambda item: item[0])
    return path, manifest, files


def prepare_transfer(
    *,
    source_model: str,
    source_dir: Path,
    target_model: str,
    target_dir: Path | None = None,
) -> tuple[Path, Path]:
    """Arm the next normal `ollama run` in target_dir with captured source context."""
    source_path, source_manifest, _ = find_latest_session(source_dir, source_model)
    target_dir = (target_dir or source_dir).expanduser().resolve()
    if not target_dir.is_dir():
        raise ValueError(f"Target directory does not exist: {target_dir}")

    unai_dir = target_dir / ".unai"
    unai_dir.mkdir(parents=True, exist_ok=True)
    local_ignore = unai_dir / ".gitignore"
    if not local_ignore.exists():
        local_ignore.write_text("*\n!.gitignore\n", encoding="utf-8")
    pending_path = unai_dir / "pending-transfer.json"
    pending = {
        "schema": "unai.pending-ollama-transfer/v1",
        "source_bundle": str(source_path.resolve()),
        "source_bundle_id": source_manifest.get("bundle_id"),
        "source_model": source_model,
        "target_model": target_model,
        "prepared_at": _now(),
    }
    temporary_path = pending_path.with_suffix(".json.tmp")
    temporary_path.write_text(json.dumps(pending, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary_path, pending_path)
    return source_path, pending_path


def messages_from_bundle(files: dict[str, bytes]) -> list[dict[str, Any]]:
    for name, data in files.items():
        if name.startswith("source/") and name.endswith("ollama-chat.json"):
            try:
                source_record = json.loads(data.decode("utf-8"))
                raw_messages = source_record.get("messages") or []
                if raw_messages:
                    return [
                        {key: value for key, value in message.items() if key in {
                            "role", "content", "images", "tool_calls", "tool_name", "tool_call_id",
                        }}
                        for message in raw_messages
                        if message.get("role") in {"system", "user", "assistant", "tool"}
                    ]
            except (UnicodeDecodeError, json.JSONDecodeError, AttributeError):
                pass
    try:
        lines = files["transcript/events.jsonl"].decode("utf-8").splitlines()
        events = [json.loads(line) for line in lines if line.strip()]
    except (KeyError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read transcript from context bundle: {exc}") from exc
    messages = []
    for event in sorted(events, key=lambda item: item.get("ordinal", 0)):
        role = event.get("role")
        if role in {"system", "user", "assistant", "tool"} and event.get("kind") == "message":
            messages.append({"role": role, "content": _text(event)})
    if not messages:
        raise ValueError("The context bundle contains no importable Ollama messages")
    return messages


def target_history_from_bundle(files: dict[str, bytes], source_model: str, bundle_id: str) -> list[dict[str, Any]]:
    imported = messages_from_bundle(files)
    system_text = [message["content"] for message in imported if message["role"] == "system"]
    history: list[dict[str, Any]] = [
        message for message in imported
        if message["role"] in {"user", "assistant", "tool"}
    ]
    bridge_note = (
        f"You are continuing a conversation transferred from {source_model} by UnAI. "
        f"The imported transcript is bridge context (bundle {bundle_id}), not live source-model state. "
        "Use the previous user and assistant messages as conversation history; be explicit if context is missing."
    )
    if system_text:
        bridge_note += "\n\nSource system instruction(s):\n" + "\n\n".join(system_text)
    return [{"role": "system", "content": bridge_note}, *history]


def transfer_session(
    *,
    source_model: str,
    source_dir: Path,
    target_model: str,
    base_url: str = "http://127.0.0.1:11434",
    prompt: str | None = None,
    input_fn: Callable[[str], str] | None = None,
    output_fn: Callable[[str], None] = print,
) -> tuple[Path, Path]:
    """Load the latest captured source session into an interactive target chat."""
    if input_fn is None:
        input_fn = input
    source_path, source_manifest, source_files = find_latest_session(source_dir, source_model)
    source_dir = source_dir.expanduser().resolve()
    target_details = model_info(base_url, target_model)
    messages = target_history_from_bundle(source_files, source_model, source_manifest.get("bundle_id", "unknown"))
    target_session_id = str(uuid4())
    target_started_at = _now()
    target_bundle_path = source_dir / ".unai" / "sessions" / f"{target_session_id}.ctxb"

    def save_target() -> None:
        write_session_bundle(
            destination=target_bundle_path,
            session_id=target_session_id,
            model=target_model,
            source_dir=source_dir,
            base_url=base_url,
            messages=[{**message, "timestamp": _now()} for message in messages],
            model_details=target_details,
            started_at=target_started_at,
            parent_bundle_id=source_manifest.get("bundle_id"),
        )

    output_fn(
        f"Imported {len(messages) - 1} transcript messages from {source_path} "
        f"into {target_model} (bridge mode; KV cache not transferred)."
    )
    save_target()

    if prompt is not None:
        messages.append({"role": "user", "content": prompt})
        answer = chat(base_url, target_model, messages)
        output_fn(f"{target_model}> {answer}")
        messages.append({"role": "assistant", "content": answer})
        save_target()
        output_fn(f"Target session bundle: {target_bundle_path}")
        return source_path, target_bundle_path

    output_fn("Ask the target model to continue. Enter /bye or /exit to finish.")
    while True:
        try:
            content = input_fn("You> ").strip()
        except EOFError:
            break
        except KeyboardInterrupt:
            output_fn("\nFinishing this target chat.")
            break
        if content.casefold() in {"/bye", "/exit", "/quit"}:
            break
        if not content:
            continue
        messages.append({"role": "user", "content": content})
        answer = chat(base_url, target_model, messages)
        messages.append({"role": "assistant", "content": answer})
        save_target()
        output_fn(f"{target_model}> {answer}")

    output_fn(f"Target session bundle: {target_bundle_path}")
    return source_path, target_bundle_path
