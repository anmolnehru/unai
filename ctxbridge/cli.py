"""User-facing command line interface."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .bundle import create_bundle, read_bundle
from .claude_code import import_to_claude
from .codex import discover_sessions, read_records, resolve_session, session_metadata


def _format_session(path: Path, meta: dict[str, Any]) -> str:
    session_id = str(meta.get("id", "unknown"))
    started = str(meta.get("timestamp", "unknown"))
    cwd = str(meta.get("cwd", ""))
    model = str(meta.get("model", ""))
    return f"{session_id[:12]:12}  {started:25}  {model:20}  {cwd}\n    {path}"


def cmd_sessions(_: argparse.Namespace) -> int:
    sessions = discover_sessions()
    if not sessions:
        print("No local Codex sessions found under CODEX_HOME/sessions.")
        return 0
    print("SESSION ID    START                     MODEL                 WORKSPACE")
    for path, meta in sessions:
        print(_format_session(path, meta))
    return 0


def cmd_capture(args: argparse.Namespace) -> int:
    source = resolve_session(args.session)
    _, records = read_records(source)
    meta = session_metadata(records)
    destination = Path(args.out).expanduser() if args.out else Path(f"{meta.get('id', source.stem)}.ctxb")
    manifest = create_bundle(
        source, destination, include_diff=args.include_diff,
        process_ids=args.process or [], agent_snapshot_paths=args.agent_snapshot or [],
        current_task=args.current_task, next_step=args.next_step,
    )
    print(f"Created {destination.resolve()}")
    print(f"Session: {manifest['source'].get('session_id')}  |  Events: {manifest['transcript']['event_count']}  |  Fidelity: bridge")
    if args.include_diff:
        print("Included the tracked Git diff. Untracked and ignored file contents were not copied.")
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    manifest, _ = read_bundle(Path(args.bundle).expanduser())
    print(json.dumps({
        "bundle_id": manifest.get("bundle_id"),
        "format_version": manifest.get("format_version"),
        "fidelity": manifest.get("fidelity"),
        "source": manifest.get("source"),
        "transcript": manifest.get("transcript"),
        "workspace": manifest.get("workspace"),
        "artifacts": manifest.get("artifacts", []),
        "active_context_file": manifest.get("runtime", {}).get("active_context_file"),
        "model_state_file": manifest.get("runtime", {}).get("model_state_file"),
        "exact_state_available": manifest.get("runtime", {}).get("exact_state_available", False),
    }, indent=2, ensure_ascii=False))
    return 0


def cmd_import(args: argparse.Namespace) -> int:
    config_dir = Path(args.config_dir).expanduser() if args.config_dir else None
    cwd_override = Path(args.cwd).expanduser() if args.cwd else None
    path, session_id, cwd = import_to_claude(
        Path(args.bundle).expanduser(), config_dir=config_dir, cwd_override=cwd_override, launch=args.launch,
    )
    print(f"Imported Claude Code session: {session_id}")
    print(f"Workspace: {cwd}")
    print(f"Native session file: {path}")
    print("Resume with: claude --resume " + session_id)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="unai", description="Portable session context across AI harnesses and model stacks")
    parser.add_argument("--version", action="version", version=f"unai {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    sessions = sub.add_parser("sessions", help="List local Codex sessions using their metadata")
    sessions.set_defaults(func=cmd_sessions)

    capture = sub.add_parser("capture", help="Package a Codex session as a portable .ctxb bundle")
    capture.add_argument("session", help="Codex session ID/prefix or rollout JSONL path")
    capture.add_argument("-o", "--out", help="Output .ctxb path (defaults to <session-id>.ctxb)")
    capture.add_argument("--include-diff", action="store_true", help="Include the tracked Git diff from the session workspace")
    capture.add_argument("--current-task", help="Override the deterministic current-task summary")
    capture.add_argument("--next-step", help="Provide an explicit next-step handoff")
    capture.add_argument("--process", type=int, action="append", help="Capture a running process descriptor by PID (repeatable; no memory or environment is copied)")
    capture.add_argument("--agent-snapshot", type=Path, action="append", help="Include an agent manager's JSON snapshot (repeatable, explicit opt-in)")
    capture.set_defaults(func=cmd_capture)

    inspect = sub.add_parser("inspect", help="Show bundle metadata and verify its contents")
    inspect.add_argument("bundle")
    inspect.set_defaults(func=cmd_inspect)

    importer = sub.add_parser("import", help="Write a new native Claude Code session from a bundle")
    importer.add_argument("bundle")
    importer.add_argument("--config-dir", help="Claude config directory (defaults to CLAUDE_CONFIG_DIR or ~/.claude)")
    importer.add_argument("--cwd", help="Workspace directory for the imported session")
    importer.add_argument("--launch", action="store_true", help="Launch Claude Code on the imported session")
    importer.set_defaults(func=cmd_import)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        raise SystemExit(args.func(args))
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        print(f"unai: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc


if __name__ == "__main__":
    main()
