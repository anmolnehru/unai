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


def create_bundle(source: Path, destination: Path, include_diff: bool = False) -> dict[str, Any]:
    raw, records = read_records(source)
    meta = session_metadata(records)
    assets: dict[str, bytes] = {}
    events, turn_contexts = normalize_records(records, assets)
    cwd = str(meta.get("cwd")) if meta.get("cwd") else None
    workspace, diff = _git_context(cwd, include_diff)

    content: dict[str, bytes] = {
        "transcript/events.jsonl": _jsonl_bytes(events),
        "source/codex-rollout.jsonl": raw,
        "workspace/context.json": _json_bytes(workspace),
        "runtime/source-metadata.json": _json_bytes(meta),
        "runtime/turn-contexts.json": _json_bytes(turn_contexts),
    }
    content.update(assets)
    if include_diff and diff is not None:
        content["workspace/tracked-diff.patch"] = diff

    manifest = {
        "format": FORMAT,
        "format_version": FORMAT_VERSION,
        "bundle_id": str(uuid4()),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
        "producer": {"name": "unai", "version": __version__},
        "fidelity": {
            "mode": "bridge",
            "source_log": "lossless",
            "exact_model_state": False,
            "note": "Codex-to-Claude Code is a cross-harness bridge; the original rollout is retained byte-for-byte.",
        },
        "source": {
            "harness": "codex",
            "session_id": meta.get("id"),
            "started_at": meta.get("timestamp"),
            "cwd": cwd,
            "cli_version": meta.get("cli_version"),
            "model": meta.get("model") or next((c.get("model") for c in turn_contexts if c.get("model")), None),
            "git": meta.get("git"),
            "record_count": len(records),
        },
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
        "artifacts": [name for name in sorted(assets)],
        "files": {
            name: {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}
            for name, data in sorted(content.items())
        },
    }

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
            required = {"source/codex-rollout.jsonl", "transcript/events.jsonl", "workspace/context.json"}
            missing = required.difference(content)
            if missing:
                raise ValueError("Bundle is missing required files: " + ", ".join(sorted(missing)))
            return manifest, content
    except (OSError, zipfile.BadZipFile, KeyError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read context bundle: {exc}") from exc
