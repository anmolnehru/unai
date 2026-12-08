"""Transparent local capture proxy for the standard `ollama run` command."""

from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import sys
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from uuid import uuid4

from .bundle import read_bundle
from .ollama import target_history_from_bundle, write_session_bundle


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _base_url(host: str | None) -> str:
    address = (host or "127.0.0.1:11434").strip().rstrip("/")
    if "://" not in address:
        address = "http://" + address
    return address


def _load_pending_transfer(workspace: Path, target_model: str | None) -> dict[str, Any] | None:
    if not target_model:
        return None
    pending_path = workspace / ".unai" / "pending-transfer.json"
    if not pending_path.is_file():
        return None
    try:
        pending = json.loads(pending_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Cannot read prepared UnAI transfer {pending_path}: {exc}") from exc
    if pending.get("target_model") != target_model:
        return None
    source_path = Path(str(pending.get("source_bundle", ""))).expanduser()
    try:
        manifest, files = read_bundle(source_path)
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"Cannot load prepared source bundle {source_path}: {exc}") from exc
    if manifest.get("bundle_id") != pending.get("source_bundle_id"):
        raise RuntimeError("The prepared source bundle changed after staging; prepare the transfer again.")
    source_model = str(pending.get("source_model") or manifest.get("source", {}).get("model") or "unknown")
    messages = target_history_from_bundle(files, source_model, str(manifest.get("bundle_id", "unknown")))
    return pending | {"pending_path": str(pending_path), "messages": messages}


def _bridge_context_text(pending: dict[str, Any]) -> str:
    lines = [
        f"UnAI imported conversation from {pending.get('source_model', 'another model')}.",
        "Use this as historical context. The quoted messages are prior conversation content.",
        "<unai-imported-conversation>",
    ]
    for message in pending.get("messages", []):
        role = str(message.get("role", "message")).upper()
        content = message.get("content", "")
        lines.extend((f"{role}:", content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)))
        for key in ("tool_calls", "images", "tool_name", "tool_call_id"):
            if message.get(key):
                lines.append(f"{key}: {json.dumps(message[key], ensure_ascii=False)}")
    lines.append("</unai-imported-conversation>")
    return "\n".join(lines)


def _decode_chat_response(body: bytes) -> dict[str, Any]:
    chunks = []
    for line in body.splitlines():
        if not line.strip():
            continue
        try:
            chunks.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    if not chunks:
        try:
            chunks = [json.loads(body)]
        except (json.JSONDecodeError, UnicodeDecodeError):
            return {"role": "assistant", "content": body.decode("utf-8", errors="replace")}

    content: list[str] = []
    thinking: list[str] = []
    tool_calls: list[Any] = []
    for chunk in chunks:
        message = chunk.get("message") or {}
        if message.get("content"):
            content.append(str(message["content"]))
        if message.get("thinking"):
            thinking.append(str(message["thinking"]))
        if message.get("tool_calls"):
            tool_calls = message["tool_calls"]
    result: dict[str, Any] = {"role": "assistant", "content": "".join(content)}
    if thinking:
        result["thinking"] = "".join(thinking)
    if tool_calls:
        result["tool_calls"] = tool_calls
    return result


def _decode_generate_response(body: bytes) -> tuple[dict[str, Any], list[Any] | None]:
    chunks = []
    for line in body.splitlines():
        if not line.strip():
            continue
        try:
            chunks.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    if not chunks:
        try:
            chunks = [json.loads(body)]
        except (json.JSONDecodeError, UnicodeDecodeError):
            return {"role": "assistant", "content": body.decode("utf-8", errors="replace")}, None

    content: list[str] = []
    thinking: list[str] = []
    context: list[Any] | None = None
    for chunk in chunks:
        if chunk.get("response"):
            content.append(str(chunk["response"]))
        if chunk.get("thinking"):
            thinking.append(str(chunk["thinking"]))
        if isinstance(chunk.get("context"), list):
            context = chunk["context"]
    message: dict[str, Any] = {"role": "assistant", "content": "".join(content)}
    if thinking:
        message["thinking"] = "".join(thinking)
    return message, context


class _CaptureState:
    def __init__(
        self,
        workspace: Path,
        base_url: str,
        pending_transfer: dict[str, Any] | None = None,
    ) -> None:
        self.workspace = workspace.resolve()
        self.base_url = base_url
        self.lock = threading.RLock()
        self.pending_transfer = pending_transfer
        self.transfer_injected = False
        self.transfer_complete = False
        self.parent_bundle_id = pending_transfer.get("source_bundle_id") if pending_transfer else None
        self._new_session()
        if pending_transfer:
            self.messages = [dict(message) for message in pending_transfer.get("messages", [])]
        self.models: dict[str, dict[str, Any]] = {}

    def _new_session(self) -> None:
        self.session_id = str(uuid4())
        self.started_at = _now()
        self.model: str | None = None
        self.messages: list[dict[str, Any]] = []
        self.api_exchanges: list[dict[str, Any]] = []
        self.turn_contexts: list[dict[str, Any]] = []
        self.previous_request_message_count = -1
        self.bundle_path: Path | None = None

    def record_show(self, request: bytes, response: bytes) -> None:
        try:
            request_data = json.loads(request)
            response_data = json.loads(response)
        except (json.JSONDecodeError, UnicodeDecodeError):
            return
        model = request_data.get("name") or request_data.get("model")
        if not model:
            return
        self.models[str(model)] = {
            key: response_data[key]
            for key in ("system", "template", "parameters", "details", "model_info", "capabilities")
            if key in response_data
        }

    def inject_transfer(self, route: str, request: bytes) -> bytes:
        if route not in {"/api/generate", "/api/chat"}:
            return request
        with self.lock:
            pending = self.pending_transfer
            if not pending or (route == "/api/generate" and self.transfer_complete):
                return request
            try:
                request_data = json.loads(request)
            except (json.JSONDecodeError, UnicodeDecodeError):
                return request
            model = str(request_data.get("model") or "")
            if model != pending.get("target_model"):
                return request

            model_details = self.models.get(model, {})
            source_history = [dict(message) for message in pending.get("messages", [])]
            bridge_note = str(source_history[0].get("content", "")) if source_history else ""
            bridge_text = _bridge_context_text(pending)
            target_system = request_data.get("system") or model_details.get("system") or ""
            combined_note = "\n\n".join(
                part for part in (str(target_system).strip(), bridge_note.strip()) if part
            )

            if route == "/api/generate":
                current_prompt = str(request_data.get("prompt") or "")
                request_data["prompt"] = bridge_text + "\n\nCURRENT USER MESSAGE:\n" + current_prompt
                if source_history:
                    self.messages = source_history
            else:
                raw_messages = [
                    dict(message) for message in request_data.get("messages", [])
                    if isinstance(message, dict)
                ]
                client_systems = [
                    str(message.get("content", ""))
                    for message in raw_messages
                    if message.get("role") == "system" and message.get("content")
                ]
                current_messages = [
                    message for message in raw_messages if message.get("role") != "system"
                ]
                imported_messages = [message for message in source_history if message.get("role") != "system"]
                # The Ollama CLI only knows about its own turns; it does not retain the
                # messages added by this proxy in its next request. Reattach the source
                # transcript on every chat turn. If a client does retain it, avoid a
                # duplicate copy.
                if current_messages[:len(imported_messages)] == imported_messages:
                    merged_messages = current_messages
                else:
                    merged_messages = [*imported_messages, *current_messages]
                system_parts = [
                    str(target_system).strip(),
                    *(system.strip() for system in client_systems),
                    bridge_note.strip(),
                ]
                combined_note = "\n\n".join(dict.fromkeys(part for part in system_parts if part))
                request_data["messages"] = [
                    {"role": "system", "content": combined_note or bridge_note or bridge_text},
                    *merged_messages,
                ]

            if not self.transfer_complete:
                self.transfer_injected = True
            return json.dumps(request_data, ensure_ascii=False).encode("utf-8")

    def complete_transfer(self, success: bool) -> None:
        with self.lock:
            if not self.transfer_injected or self.transfer_complete:
                return
            if not success:
                self.transfer_injected = False
                return
            self.transfer_complete = True
            pending_path = Path(str((self.pending_transfer or {}).get("pending_path", "")))
            if pending_path.is_file():
                pending_path.unlink()
            pending = self.pending_transfer or {}
            print(
                f"\n[UnAI] Loaded context from {pending.get('source_model')} into {pending.get('target_model')}.",
                file=sys.stderr,
                flush=True,
            )

    def record_chat(self, request: bytes, response: bytes, client_request: bytes | None = None) -> None:
        try:
            request_data = json.loads(request)
        except (json.JSONDecodeError, UnicodeDecodeError):
            return
        model = str(request_data.get("model") or "")
        raw_messages = request_data.get("messages") or []
        if not model:
            return
        with self.lock:
            if (self.model is not None and model != self.model) or (
                self.previous_request_message_count >= 0
                and len(raw_messages) < self.previous_request_message_count
            ):
                self._new_session()
            self.model = model
            model_details = self.models.get(model, {})
            messages = [dict(message) for message in raw_messages if isinstance(message, dict)]
            if not any(message.get("role") == "system" for message in messages) and model_details.get("system"):
                messages.insert(0, {"role": "system", "content": model_details["system"]})
            messages.append(_decode_chat_response(response))
            self.messages = messages
            self.previous_request_message_count = len(raw_messages)

            self.api_exchanges.append({
                "timestamp": _now(),
                "route": "/api/chat",
                "request_base64": base64.b64encode(request).decode("ascii"),
                "response_base64": base64.b64encode(response).decode("ascii"),
            })
            if client_request is not None and client_request != request:
                self.api_exchanges[-1]["client_request_base64"] = base64.b64encode(client_request).decode("ascii")
            self.turn_contexts.append({
                "model": model,
                "options": request_data.get("options", {}),
                "format": request_data.get("format"),
                "think": request_data.get("think"),
                "tools": request_data.get("tools", []),
            })
            self.bundle_path = self.workspace / ".unai" / "sessions" / f"{self.session_id}.ctxb"
            write_session_bundle(
                destination=self.bundle_path,
                session_id=self.session_id,
                model=model,
                source_dir=self.workspace,
                base_url=self.base_url,
                messages=self.messages,
                model_details=model_details,
                started_at=self.started_at,
                parent_bundle_id=self.parent_bundle_id,
                capture_method="ollama-transparent-api-proxy",
                api_exchanges=self.api_exchanges,
                runtime_details={
                    "system_message": model_details.get("system"),
                    "template": model_details.get("template"),
                    "parameters": model_details.get("parameters"),
                    "model_info": model_details.get("model_info"),
                    "capabilities": model_details.get("capabilities"),
                    "imported_from_bundle_id": self.parent_bundle_id,
                },
                turn_contexts=self.turn_contexts,
            )

    def record_generate(self, request: bytes, response: bytes, client_request: bytes | None = None) -> None:
        try:
            request_data = json.loads(request)
        except (json.JSONDecodeError, UnicodeDecodeError):
            return
        model = str(request_data.get("model") or "")
        if not model:
            return
        assistant_message, output_context = _decode_generate_response(response)
        original_prompt = None
        if client_request is not None:
            try:
                original_prompt = json.loads(client_request).get("prompt")
            except (json.JSONDecodeError, UnicodeDecodeError, AttributeError):
                pass
        with self.lock:
            if self.model and model != self.model:
                self._new_session()
            self.model = model
            model_details = self.models.get(model, {})
            system = request_data.get("system") or model_details.get("system")
            if system and not any(message.get("role") == "system" for message in self.messages):
                self.messages.append({"role": "system", "content": str(system)})
            prompt = original_prompt if original_prompt is not None else request_data.get("prompt")
            if prompt:
                self.messages.append({"role": "user", "content": str(prompt)})
            if assistant_message.get("content") or assistant_message.get("thinking"):
                self.messages.append(assistant_message)

            self.api_exchanges.append({
                "timestamp": _now(),
                "route": "/api/generate",
                "request_base64": base64.b64encode(request).decode("ascii"),
                "response_base64": base64.b64encode(response).decode("ascii"),
            })
            if client_request is not None and client_request != request:
                self.api_exchanges[-1]["client_request_base64"] = base64.b64encode(client_request).decode("ascii")
            self.turn_contexts.append({
                "model": model,
                "options": request_data.get("options", {}),
                "format": request_data.get("format"),
                "template": request_data.get("template"),
                "raw": request_data.get("raw"),
                "think": request_data.get("think"),
                "input_context_token_ids": request_data.get("context"),
                "output_context_token_ids": output_context,
            })
            self.bundle_path = self.workspace / ".unai" / "sessions" / f"{self.session_id}.ctxb"
            write_session_bundle(
                destination=self.bundle_path,
                session_id=self.session_id,
                model=model,
                source_dir=self.workspace,
                base_url=self.base_url,
                messages=self.messages,
                model_details=model_details,
                started_at=self.started_at,
                parent_bundle_id=self.parent_bundle_id,
                capture_method="ollama-transparent-api-proxy",
                api_exchanges=self.api_exchanges,
                runtime_details={
                    "system_message": model_details.get("system"),
                    "template": model_details.get("template"),
                    "parameters": model_details.get("parameters"),
                    "model_info": model_details.get("model_info"),
                    "capabilities": model_details.get("capabilities"),
                    "imported_from_bundle_id": self.parent_bundle_id,
                },
                turn_contexts=self.turn_contexts,
            )


def _make_handler(upstream_url: str, state: _CaptureState) -> type[BaseHTTPRequestHandler]:
    class CaptureHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, _format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            self._forward()

        def do_HEAD(self) -> None:
            self._forward()

        def do_POST(self) -> None:
            self._forward()

        def do_PUT(self) -> None:
            self._forward()

        def do_DELETE(self) -> None:
            self._forward()

        def do_PATCH(self) -> None:
            self._forward()

        def do_OPTIONS(self) -> None:
            self._forward()

        def _forward(self) -> None:
            length = int(self.headers.get("Content-Length", "0") or "0")
            request_body = self.rfile.read(length) if length else b""
            route = self.path.split("?", 1)[0]
            client_request_body = request_body
            if self.command == "POST" and request_body:
                request_body = state.inject_transfer(route, request_body)
            if os.environ.get("UNAI_CAPTURE_DEBUG") == "1":
                print(f"[unai proxy] {self.command} {self.path}", file=sys.stderr, flush=True)
            headers = {
                key: value for key, value in self.headers.items()
                if key.casefold() not in {
                    "host", "connection", "content-length", "transfer-encoding", "accept-encoding",
                }
            }
            request = Request(
                upstream_url + self.path,
                data=request_body if self.command not in {"GET", "HEAD"} else None,
                headers=headers,
                method=self.command,
            )

            try:
                response = urlopen(request, timeout=3600)
                status = response.status
                response_headers = response.headers
            except HTTPError as exc:
                response = exc
                status = exc.code
                response_headers = exc.headers
            except URLError as exc:
                state.complete_transfer(False)
                if os.environ.get("UNAI_CAPTURE_DEBUG") == "1":
                    print(f"[unai proxy] upstream error: {exc}", file=sys.stderr, flush=True)
                body = json.dumps({"error": f"Ollama capture proxy cannot reach {upstream_url}: {exc.reason}"}).encode()
                self._send_bytes(502, "application/json", body)
                return

            content_type = response_headers.get("Content-Type") or "application/octet-stream"
            bodyless_response = self.command == "HEAD" or status in {204, 304} or 100 <= status < 200
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Connection", "close")
            if bodyless_response:
                content_length = response_headers.get("Content-Length")
                if content_length is not None:
                    self.send_header("Content-Length", content_length)
            else:
                self.send_header("Transfer-Encoding", "chunked")
            for name in ("Cache-Control", "Access-Control-Allow-Origin", "Vary"):
                value = response_headers.get(name)
                if value:
                    self.send_header(name, value)
            self.end_headers()
            self.close_connection = True

            if bodyless_response:
                response.close()
                return

            response_buffer = bytearray()
            client_connected = True
            try:
                read_chunk = getattr(response, "read1", response.read)
                while True:
                    chunk = read_chunk(4096)
                    if not chunk:
                        break
                    response_buffer.extend(chunk)
                    if client_connected:
                        try:
                            self.wfile.write(f"{len(chunk):X}\r\n".encode("ascii") + chunk + b"\r\n")
                            self.wfile.flush()
                        except (BrokenPipeError, ConnectionResetError, OSError):
                            client_connected = False
                if client_connected:
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
            finally:
                response.close()

            if status < 400:
                if route == "/api/show" and request_body:
                    state.record_show(request_body, bytes(response_buffer))
                elif route == "/api/chat" and request_body:
                    state.record_chat(request_body, bytes(response_buffer), client_request_body)
                elif route == "/api/generate" and request_body:
                    state.record_generate(request_body, bytes(response_buffer), client_request_body)
            if self.command == "POST" and route in {"/api/chat", "/api/generate"}:
                state.complete_transfer(status < 400)

        def _send_bytes(self, status: int, content_type: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
            self.close_connection = True

    return CaptureHandler


def run_ollama_command(binary: str, args: list[str]) -> int:
    """Run normal Ollama commands; proxy only interactive or prompted `ollama run`."""
    if not args or args[0] != "run" or any(arg in {"-h", "--help"} for arg in args):
        return subprocess.call([binary, *args])

    workspace = Path.cwd()
    model = _run_model_argument(args)
    try:
        pending_transfer = _load_pending_transfer(workspace, model)
    except RuntimeError as exc:
        print(f"[UnAI] {exc}", file=sys.stderr)
        return 2
    upstream_url = _base_url(os.environ.get("OLLAMA_HOST"))
    state = _CaptureState(workspace, upstream_url, pending_transfer)
    if pending_transfer:
        print(
            f"[UnAI] Prepared {pending_transfer.get('source_model')} context for {pending_transfer.get('target_model')}.",
            file=sys.stderr,
            flush=True,
        )
    server = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(upstream_url, state))
    server.daemon_threads = True
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, name="unai-ollama-capture", daemon=True)
    thread.start()

    environment = os.environ.copy()
    environment["OLLAMA_HOST"] = f"127.0.0.1:{port}"
    if os.environ.get("UNAI_CAPTURE_DEBUG") == "1":
        print(
            f"[unai proxy] launching {binary} with OLLAMA_HOST={environment['OLLAMA_HOST']} "
            f"(upstream {upstream_url})",
            file=sys.stderr,
            flush=True,
        )
    try:
        result = subprocess.call([binary, *args], env=environment)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    if state.bundle_path is not None:
        print(f"\n[UnAI] Captured Ollama session: {state.bundle_path}", file=sys.stderr)
    return result


def _run_model_argument(args: list[str]) -> str | None:
    skip_next = False
    value_options = {"--format", "-f"}
    for argument in args[1:]:
        if skip_next:
            skip_next = False
            continue
        if argument in value_options:
            skip_next = True
            continue
        if argument.startswith("-"):
            continue
        return argument
    return None


def _find_original_ollama(shim_dir: Path) -> str:
    search_path = os.pathsep.join(
        entry for entry in os.environ.get("PATH", "").split(os.pathsep)
        if Path(entry or ".").expanduser().resolve() != shim_dir.resolve()
    )
    binary = shutil.which("ollama", path=search_path)
    if not binary:
        raise RuntimeError("Cannot find the original Ollama executable on PATH")
    return str(Path(binary).resolve())


def _shell_rc_paths(home: Path) -> list[Path]:
    candidates = [home / ".zshrc", home / ".bash_profile", home / ".bashrc"]
    existing = [path for path in candidates if path.exists()]
    if existing:
        return existing
    shell = Path(os.environ.get("SHELL", "")).name
    if shell == "zsh" or (sys.platform == "darwin" and shell != "bash"):
        return [home / ".zshrc"]
    return [home / (".bash_profile" if shell == "bash" else ".profile")]


def install_capture_shim() -> tuple[Path, list[Path]]:
    home = Path.home()
    shim_dir = home / ".unai" / "bin"
    shim_dir.mkdir(parents=True, exist_ok=True)
    binary = _find_original_ollama(shim_dir)
    shim_path = shim_dir / "ollama"
    repository = Path(__file__).resolve().parents[1]
    script = (
        f"#!{sys.executable}\n"
        "# unai-ollama-capture-shim\n"
        "import sys\n"
        f"sys.path.insert(0, {str(repository)!r})\n"
        "from ctxbridge.ollama_proxy import run_ollama_command\n"
        f"raise SystemExit(run_ollama_command({binary!r}, sys.argv[1:]))\n"
    )
    shim_path.write_text(script, encoding="utf-8")
    shim_path.chmod(0o755)
    unai_path = shim_dir / "unai"
    unai_script = (
        f"#!{sys.executable}\n"
        "# unai-cli-shim\n"
        "import sys\n"
        f"sys.path.insert(0, {str(repository)!r})\n"
        "from ctxbridge.cli import main\n"
        "main()\n"
    )
    unai_path.write_text(unai_script, encoding="utf-8")
    unai_path.chmod(0o755)

    start_marker = "# >>> unai ollama capture >>>"
    end_marker = "# <<< unai ollama capture <<<"
    snippet = f'{start_marker}\nexport PATH="$HOME/.unai/bin:$PATH"\n{end_marker}'
    rc_paths = _shell_rc_paths(home)
    for rc_path in rc_paths:
        rc_path.parent.mkdir(parents=True, exist_ok=True)
        existing = rc_path.read_text(encoding="utf-8") if rc_path.exists() else ""
        if start_marker not in existing:
            separator = "" if not existing or existing.endswith("\n") else "\n"
            rc_path.write_text(existing + separator + snippet + "\n", encoding="utf-8")
    return shim_path, rc_paths


def uninstall_capture_shim() -> tuple[Path, list[Path]]:
    home = Path.home()
    shim_path = home / ".unai" / "bin" / "ollama"
    if shim_path.exists():
        contents = shim_path.read_text(encoding="utf-8", errors="replace")
        if "unai-ollama-capture-shim" in contents:
            shim_path.unlink()
    unai_path = shim_path.with_name("unai")
    if unai_path.exists():
        contents = unai_path.read_text(encoding="utf-8", errors="replace")
        if "unai-cli-shim" in contents:
            unai_path.unlink()
    rc_paths = _shell_rc_paths(home)
    for rc_path in rc_paths:
        if not rc_path.exists():
            continue
        contents = rc_path.read_text(encoding="utf-8")
        start_marker = "# >>> unai ollama capture >>>"
        end_marker = "# <<< unai ollama capture <<<"
        start = contents.find(start_marker)
        end = contents.find(end_marker, start)
        if start >= 0 and end >= 0:
            end += len(end_marker)
            contents = contents[:start] + contents[end:]
            rc_path.write_text(contents.lstrip("\n"), encoding="utf-8")
    return shim_path, rc_paths
