"""The portable .ctxb bundle writer and integrity-checked reader."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any
from uuid import uuid4

from . import __version__
from .codex import normalize_records, read_records, session_metadata

FORMAT = "unai.context-bundle"
FORMAT_VERSION = "0.1.0"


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

    source_info = dict(source)
    source_info.setdefault("record_file", source_record_file)
    manifest = {
        "format": FORMAT,
        "format_version": FORMAT_VERSION,
        "bundle_id": str(uuid4()),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
        "producer": {"name": "unai", "version": __version__},
        "fidelity": {"mode": "bridge", "source_log": "lossless", "exact_model_state": False, "note": fidelity_note},
        "source": source_info,
        "workspace": {
            "context_file": "workspace/context.json",
            "diff_included": "workspace/tracked-diff.patch" in content,
        },
        "runtime": {
            "source_metadata_file": "runtime/source-metadata.json",
            "turn_contexts_file": "runtime/turn-contexts.json",
            "exact_state_available": False,
        },
        "transcript": {"events_file": "transcript/events.jsonl", "event_count": len(events)},
        "artifacts": [name for name in sorted(content) if name.startswith("artifacts/")],
        "files": {
            name: {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}
            for name, data in sorted(content.items())
        },
    }
    return _write_bundle(destination, content, manifest)


def create_bundle(source: Path, destination: Path, include_diff: bool = False) -> dict[str, Any]:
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
    return create_event_bundle(
        destination=destination, source=source_info, events=events,
        source_records=raw, source_record_file="source/codex-rollout.jsonl",
        runtime_metadata=meta, turn_contexts=turn_contexts, workspace=workspace,
        extra_files=extra_files,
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
            return manifest, content
    except (OSError, zipfile.BadZipFile, KeyError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read context bundle: {exc}") from exc
