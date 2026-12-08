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
from .ollama import prepare_transfer, run_recorded_chat, transfer_session
from .ollama_proxy import install_capture_shim, uninstall_capture_shim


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


def cmd_run(args: argparse.Namespace) -> int:
    bundle_path = run_recorded_chat(
        args.model,
        Path(args.dir).expanduser(),
        base_url=args.ollama_url,
        system_prompt=args.system,
    )
    if bundle_path is None:
        return 1
    print(f"Captured Ollama session: {bundle_path.resolve()}")
    return 0


def cmd_transfer(args: argparse.Namespace) -> int:
    if args.prepare:
        if args.prompt is not None:
            raise ValueError("--prompt cannot be combined with --prepare")
        source_dir = Path(args.source_dir).expanduser()
        target_dir = Path(args.target_dir).expanduser() if args.target_dir else source_dir
        source_path, pending_path = prepare_transfer(
            source_model=args.source_model,
            source_dir=source_dir,
            target_model=args.target_model,
            target_dir=target_dir,
        )
        print(f"Prepared {source_path.resolve()} for {args.target_model}.")
        print(f"Transfer is armed in: {pending_path.resolve()}")
        print(f"Run this from {target_dir.resolve()}: ollama run {args.target_model}")
        print("UnAI will attach the source conversation to each target chat turn and capture the new session.")
        return 0

    source_path, target_path = transfer_session(
        source_model=args.source_model,
        source_dir=Path(args.source_dir).expanduser(),
        target_model=args.target_model,
        base_url=args.ollama_url,
        prompt=args.prompt,
    )
    print(f"Source bundle: {source_path.resolve()}")
    print(f"Target session bundle: {target_path.resolve()}")
    return 0


def cmd_install_ollama_capture(_: argparse.Namespace) -> int:
    shim_path, rc_paths = install_capture_shim()
    print(f"Installed transparent Ollama capture shim: {shim_path}")
    print(f"Installed UnAI command: {shim_path.with_name('unai')}")
    print("Added it to PATH in: " + ", ".join(str(path) for path in rc_paths))
    print("Reload your shell once (on macOS Terminal, usually `source ~/.zshrc`).")
    print("After that, use `ollama run <model>` normally; UnAI captures chat turns in the current directory.")
    return 0


def cmd_uninstall_ollama_capture(_: argparse.Namespace) -> int:
    shim_path, rc_paths = uninstall_capture_shim()
    print(f"Removed the UnAI Ollama shim if it was installed: {shim_path}")
    if rc_paths:
        print("Removed the UnAI PATH entry from: " + ", ".join(str(path) for path in rc_paths))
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

    ollama_run = sub.add_parser(
        "run",
        help="Run and capture an interactive Ollama chat in the current project directory",
    )
    ollama_run.add_argument("model", help="Installed Ollama model tag, such as qwen2.5:0.5b")
    ollama_run.add_argument("--dir", default=".", help="Project directory to associate with this session (default: current directory)")
    ollama_run.add_argument("--ollama-url", default="http://127.0.0.1:11434", help="Ollama API base URL")
    ollama_run.add_argument("--system", help="Optional system instruction to include in the captured transcript")
    ollama_run.set_defaults(func=cmd_run)

    transfer = sub.add_parser(
        "transfer",
        help="Load the latest UnAI-captured Ollama conversation into a target Ollama model",
    )
    transfer.add_argument("--source-model", required=True, help="Source Ollama model tag whose session was captured")
    transfer.add_argument("--source-dir", default=".", help="Directory containing the captured source session (default: current directory)")
    transfer.add_argument("--target-model", required=True, help="Installed target Ollama model tag")
    transfer.add_argument("--target-dir", help="Directory where the next normal `ollama run` will load the context (default: source directory)")
    transfer.add_argument("--ollama-url", default="http://127.0.0.1:11434", help="Ollama API base URL")
    transfer.add_argument("--prompt", help="Ask one question and exit; omit to open an interactive transferred chat")
    transfer.add_argument("--prepare", action="store_true", help="Arm context for the next normal `ollama run <target-model>` instead of launching a target chat")
    transfer.set_defaults(func=cmd_transfer)

    install_capture = sub.add_parser(
        "install-ollama-capture",
        help="Make normal `ollama run` calls capture transcripts automatically",
    )
    install_capture.set_defaults(func=cmd_install_ollama_capture)

    uninstall_capture = sub.add_parser(
        "uninstall-ollama-capture",
        help="Remove the transparent Ollama capture shim and its PATH entry",
    )
    uninstall_capture.set_defaults(func=cmd_uninstall_ollama_capture)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        raise SystemExit(args.func(args))
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        print(f"unai: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc


if __name__ == "__main__":
    main()
