"""The portable .ctxb bundle writer and integrity-checked reader."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any
from uuid import uuid4

from . import __version__
from .active_context import build_continuation, describe_process, read_agent_snapshot
from .codex import normalize_records, read_records, session_metadata

FORMAT = "unai.context-bundle"
FORMAT_VERSION = "0.1.0"
EXACT_STACK_FIELDS = (
    "architecture", "checkpoint_sha256", "tokenizer_sha256",
    "chat_template_sha256", "runtime", "runtime_version", "hardware_fingerprint",
    "compute_device", "compute_backend",
)
REHYDRATION_IGNORED_FIELDS = {"hardware_fingerprint", "compute_device", "compute_backend"}


def exact_state_mismatches(exact_state: dict[str, Any], target_stack: dict[str, Any]) -> list[str]:
    """Return the fingerprint fields that prevent a verified same-stack restore."""
    source_stack = exact_state.get("model_stack") or {}
    mismatches = []
    for field in EXACT_STACK_FIELDS:
        source_value = source_stack.get(field)
        target_value = target_stack.get(field)
        if not source_value or not target_value:
            mismatches.append(f"{field}: missing")
        elif source_value != target_value:
            mismatches.append(field)
    return mismatches


def rehydration_mismatches(exact_state: dict[str, Any], target_stack: dict[str, Any]) -> list[str]:
    """Check cache-layout compatibility while allowing fresh target-device allocations."""
    source_stack = exact_state.get("model_stack") or {}
    mismatches = []
    for field in EXACT_STACK_FIELDS:
        if field in REHYDRATION_IGNORED_FIELDS:
            continue
        source_value = source_stack.get(field)
        target_value = target_stack.get(field)
        if not source_value or not target_value:
            mismatches.append(f"{field}: missing")
        elif source_value != target_value:
            mismatches.append(field)
    return mismatches


def _validate_exact_state(exact_state: dict[str, Any], content: dict[str, bytes]) -> None:
    stack = exact_state.get("model_stack")
    execution = exact_state.get("execution_state")
    if not isinstance(stack, dict) or any(not stack.get(field) for field in EXACT_STACK_FIELDS):
        raise ValueError("Exact state requires complete model-stack fingerprints")
    for field in ("checkpoint_sha256", "tokenizer_sha256", "chat_template_sha256", "hardware_fingerprint"):
        if not re.fullmatch(r"[0-9a-f]{64}", str(stack.get(field, ""))):
            raise ValueError(f"Exact state requires a valid SHA-256 fingerprint for {field}")
    if not isinstance(execution, dict):
        raise ValueError("Exact state requires execution_state metadata")
    cache_file = execution.get("kv_cache")
    if not isinstance(cache_file, str) or cache_file not in content:
        raise ValueError("Exact state KV-cache file is missing from the bundle")
    safe_cache_path = PurePosixPath(cache_file)
    if safe_cache_path.is_absolute() or ".." in safe_cache_path.parts or "\\" in cache_file:
        raise ValueError("Exact state KV-cache path is unsafe")
    if not isinstance(execution.get("prompt_token_count"), int) or execution["prompt_token_count"] < 0:
        raise ValueError("Exact state requires a non-negative prompt_token_count")
    if not isinstance(execution.get("transcript_event_ordinal"), int) or execution["transcript_event_ordinal"] < 0:
        raise ValueError("Exact state requires a transcript_event_ordinal checkpoint")
    sampler = execution.get("sampler")
    if not isinstance(sampler, dict) or "rng_state" not in execution:
        raise ValueError("Exact state requires sampler configuration and an explicit rng_state field")
    if execution["rng_state"] is not None and execution["rng_state"] not in content:
        raise ValueError("Exact state RNG-state file is missing from the bundle")
    if execution["rng_state"] is None and not (
        sampler.get("deterministic") is True
        or sampler.get("temperature", sampler.get("temp")) == 0
    ):
        raise ValueError("Exact state without RNG bytes must declare deterministic decoding")


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def _jsonl_bytes(values: list[Any]) -> bytes:
    return "".join(json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n" for value in values).encode("utf-8")


def _git_context(cwd: str | None, include_diff: bool) -> tuple[dict[str, Any], bytes | None]:
    context: dict[str, Any] = {"cwd": cwd, "git": None}
    if not cwd or not Path(cwd).is_dir():
        return context, None

    def git(*args: str) -> str | None:
        try:
            result = subprocess.run(
                ["git", *args], cwd=cwd, text=True, capture_output=True, check=True, timeout=5
            )
            return result.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None

    root = git("rev-parse", "--show-toplevel")
    if not root:
        return context, None
    status = git("status", "--porcelain=v1", "--untracked-files=all") or ""
    context["git"] = {
        "root": root,
        "branch": git("branch", "--show-current"),
        "commit": git("rev-parse", "HEAD"),
        "status_porcelain": status.splitlines(),
    }
    diff = None
    if include_diff:
        try:
            result = subprocess.run(
                ["git", "diff", "--binary", "HEAD"], cwd=cwd,
                capture_output=True, check=True, timeout=15,
            )
            diff = result.stdout
        except (OSError, subprocess.SubprocessError):
            diff = b""
    return context, diff


def _write_bundle(destination: Path, content: dict[str, bytes], manifest: dict[str, Any]) -> dict[str, Any]:
    destination = destination.expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    try:
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            archive.writestr("manifest.json", _json_bytes(manifest))
            for name, data in sorted(content.items()):
                archive.writestr(name, data)
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    return manifest


def create_event_bundle(
    destination: Path,
    source: dict[str, Any],
    events: list[dict[str, Any]],
    source_records: bytes,
    source_record_file: str,
    runtime_metadata: dict[str, Any] | None = None,
    turn_contexts: list[dict[str, Any]] | None = None,
    workspace: dict[str, Any] | None = None,
    extra_files: dict[str, bytes] | None = None,
    active_context: dict[str, Any] | None = None,
    exact_state: dict[str, Any] | None = None,
    fidelity_note: str = "Cross-runtime bridge; source records are retained byte-for-byte.",
) -> dict[str, Any]:
    """Write a bundle from canonical events and any harness's native source records."""
    source_path = PurePosixPath(source_record_file)
    if (
        not source_record_file.startswith("source/") or source_path.is_absolute()
        or ".." in source_path.parts or "\\" in source_record_file or len(source_path.parts) < 2
    ):
        raise ValueError("Source record path must be a safe path under source/")
    content: dict[str, bytes] = {
        "transcript/events.jsonl": _jsonl_bytes(events),
        source_record_file: source_records,
        "workspace/context.json": _json_bytes(workspace or {"cwd": source.get("cwd"), "git": None}),
        "runtime/source-metadata.json": _json_bytes(runtime_metadata or {}),
        "runtime/turn-contexts.json": _json_bytes(turn_contexts or []),
    }
    for name, data in (extra_files or {}).items():
        safe_name = PurePosixPath(name)
        if safe_name.is_absolute() or ".." in safe_name.parts or "\\" in name:
            raise ValueError(f"Unsafe bundle payload path: {name}")
        if name == "manifest.json" or name in content:
            raise ValueError(f"Duplicate bundle payload path: {name}")
        content[name] = data

    if active_context is None:
        active_context = build_continuation(events)
    if "runtime/active-context.json" in content:
        raise ValueError("runtime/active-context.json is reserved for the active context snapshot")
    content["runtime/active-context.json"] = _json_bytes(active_context)

    if exact_state is not None:
        if "runtime/model-state.json" in content:
            raise ValueError("runtime/model-state.json is reserved for exact model-state metadata")
        _validate_exact_state(exact_state, content)
        checkpoint = exact_state["execution_state"]["transcript_event_ordinal"]
        if checkpoint > len(events):
            raise ValueError("Exact state checkpoint points beyond the packaged transcript")
        content["runtime/model-state.json"] = _json_bytes(exact_state)

    source_info = dict(source)
    source_info.setdefault("record_file", source_record_file)
    manifest = {
        "format": FORMAT,
        "format_version": FORMAT_VERSION,
        "bundle_id": str(uuid4()),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
        "producer": {"name": "unai", "version": __version__},
        "fidelity": {
            "mode": "exact" if exact_state is not None else "bridge",
            "source_log": "lossless", "exact_model_state": exact_state is not None,
            "note": fidelity_note,
        },
        "source": source_info,
        "workspace": {
            "context_file": "workspace/context.json",
            "diff_included": "workspace/tracked-diff.patch" in content,
        },
        "runtime": {
            "source_metadata_file": "runtime/source-metadata.json",
            "turn_contexts_file": "runtime/turn-contexts.json",
            "active_context_file": "runtime/active-context.json",
            "model_state_file": "runtime/model-state.json" if exact_state is not None else None,
            "exact_state_available": exact_state is not None,
        },
        "transcript": {"events_file": "transcript/events.jsonl", "event_count": len(events)},
        "artifacts": [name for name in sorted(content) if name.startswith("artifacts/")],
        "files": {
            name: {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}
            for name, data in sorted(content.items())
        },
    }
    return _write_bundle(destination, content, manifest)


def create_bundle(
    source: Path,
    destination: Path,
    include_diff: bool = False,
    process_ids: list[int] | None = None,
    agent_snapshot_paths: list[Path] | None = None,
    current_task: str | None = None,
    next_step: str | None = None,
) -> dict[str, Any]:
    raw, records = read_records(source)
    meta = session_metadata(records)
    assets: dict[str, bytes] = {}
    events, turn_contexts = normalize_records(records, assets)
    cwd = str(meta.get("cwd")) if meta.get("cwd") else None
    workspace, diff = _git_context(cwd, include_diff)
    source_model = meta.get("model") or next((context.get("model") for context in turn_contexts if context.get("model")), None)
    source_info = {
        "harness": "codex", "session_id": meta.get("id"), "started_at": meta.get("timestamp"),
        "cwd": cwd, "cli_version": meta.get("cli_version"), "model": source_model,
        "git": meta.get("git"), "record_count": len(records),
    }
    extra_files = dict(assets)
    if include_diff and diff is not None:
        extra_files["workspace/tracked-diff.patch"] = diff
    processes = [describe_process(pid) for pid in (process_ids or [])]
    agent_refs = []
    for path in agent_snapshot_paths or []:
        reference, raw = read_agent_snapshot(path)
        existing = extra_files.get(reference["file"])
        if existing is not None and existing != raw:
            raise ValueError("Agent snapshot hash collision")
        extra_files[reference["file"]] = raw
        agent_refs.append(reference)
    active_context = build_continuation(
        events, current_task=current_task, next_step=next_step,
        processes=processes, agent_snapshots=agent_refs,
    )
    return create_event_bundle(
        destination=destination, source=source_info, events=events,
        source_records=raw, source_record_file="source/codex-rollout.jsonl",
        runtime_metadata=meta, turn_contexts=turn_contexts, workspace=workspace,
        extra_files=extra_files, active_context=active_context,
        fidelity_note="Codex-to-target is a cross-harness bridge; the original rollout is retained byte-for-byte.",
    )


def read_bundle(path: Path) -> tuple[dict[str, Any], dict[str, bytes]]:
    try:
        with zipfile.ZipFile(path, "r") as archive:
            names = archive.namelist()
            if len(names) != len(set(names)):
                raise ValueError("Bundle contains duplicate paths")
            for name in names:
                item = PurePosixPath(name)
                if item.is_absolute() or ".." in item.parts or "\\" in name:
                    raise ValueError(f"Unsafe path in bundle: {name}")
            manifest = json.loads(archive.read("manifest.json"))
            if manifest.get("format") != FORMAT:
                raise ValueError("This is not an UnAI context bundle")
            if manifest.get("format_version", "0").split(".")[0] != FORMAT_VERSION.split(".")[0]:
                raise ValueError(f"Unsupported bundle version: {manifest.get('format_version')}")
            content: dict[str, bytes] = {}
            for name, details in manifest.get("files", {}).items():
                data = archive.read(name)
                digest = hashlib.sha256(data).hexdigest()
                if digest != details.get("sha256") or len(data) != details.get("size"):
                    raise ValueError(f"Bundle integrity check failed for {name}")
                content[name] = data
            required = {"transcript/events.jsonl", "workspace/context.json"}
            source_file = (manifest.get("source") or {}).get("record_file")
            if source_file:
                required.add(source_file)
            missing = required.difference(content)
            if missing:
                raise ValueError("Bundle is missing required files: " + ", ".join(sorted(missing)))
            if manifest.get("runtime", {}).get("exact_state_available"):
                state_file = manifest.get("runtime", {}).get("model_state_file")
                if state_file not in content:
                    raise ValueError("Bundle declares exact model state but its metadata is missing")
                state = json.loads(content[state_file])
                _validate_exact_state(state, content)
                if state["execution_state"]["transcript_event_ordinal"] > len(
                    [line for line in content["transcript/events.jsonl"].splitlines() if line.strip()]
                ):
                    raise ValueError("Exact state checkpoint points beyond the packaged transcript")
                if manifest.get("fidelity", {}).get("mode") != "exact":
                    raise ValueError("Bundle exact-state metadata conflicts with its fidelity mode")
            return manifest, content
    except (OSError, zipfile.BadZipFile, KeyError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read context bundle: {exc}") from exc
