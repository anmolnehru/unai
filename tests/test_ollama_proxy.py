from __future__ import annotations

import base64
import http.client
import io
import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from contextlib import redirect_stderr
from urllib.request import Request, urlopen

from ctxbridge.bundle import read_bundle
from ctxbridge.ollama import messages_from_bundle
from ctxbridge.ollama_proxy import _CaptureState, _decode_chat_response, _make_handler


class OllamaProxyCaptureTests(unittest.TestCase):
    def test_streamed_chat_response_is_joined(self) -> None:
        body = (
            b'{"message":{"role":"assistant","content":"Hello"},"done":false}\n'
            b'{"message":{"role":"assistant","content":" there"},"done":true}\n'
        )
        self.assertEqual(_decode_chat_response(body), {"role": "assistant", "content": "Hello there"})

    def test_proxy_capture_stores_messages_and_lossless_api_exchange(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            state = _CaptureState(Path(temporary), "http://127.0.0.1:11434")
            show_request = json.dumps({"name": "qwen2.5:0.5b"}).encode()
            show_response = json.dumps({
                "system": "Use the conversation as the source of truth.",
                "template": "{{ .Prompt }}",
                "details": {"family": "qwen2"},
            }).encode()
            state.record_show(show_request, show_response)

            chat_request = json.dumps({
                "model": "qwen2.5:0.5b",
                "messages": [{"role": "user", "content": "Remember token MAPLE-204."}],
                "options": {"temperature": 0},
                "stream": True,
            }).encode()
            chat_response = (
                b'{"message":{"role":"assistant","content":"READY"},"done":false}\n'
                b'{"message":{"role":"assistant","content":""},"done":true}\n'
            )
            state.record_chat(chat_request, chat_response)

            self.assertIsNotNone(state.bundle_path)
            manifest, files = read_bundle(state.bundle_path)
            messages = messages_from_bundle(files)
            source_record = json.loads(files["source/ollama-chat.json"])
            runtime = json.loads(files["runtime/source-metadata.json"])

            self.assertEqual(manifest["source"]["cwd"], str(Path(temporary).resolve()))
            self.assertEqual([message["role"] for message in messages], ["system", "user", "assistant"])
            self.assertEqual(messages[0]["content"], "Use the conversation as the source of truth.")
            self.assertEqual(messages[-1]["content"], "READY")
            self.assertEqual(runtime["capture_method"], "ollama-transparent-api-proxy")
            self.assertEqual(runtime["template"], "{{ .Prompt }}")
            self.assertEqual(base64.b64decode(source_record["api_exchanges"][0]["request_base64"]), chat_request)
            self.assertEqual(base64.b64decode(source_record["api_exchanges"][0]["response_base64"]), chat_response)
            self.assertTrue((Path(temporary) / ".unai" / ".gitignore").exists())

    def test_generate_capture_builds_turns_and_preserves_token_context(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            state = _CaptureState(Path(temporary), "http://127.0.0.1:11434")
            state.record_show(
                json.dumps({"name": "qwen2.5:0.5b"}).encode(),
                json.dumps({"system": "Answer from the conversation."}).encode(),
            )
            request_body = json.dumps({
                "model": "qwen2.5:0.5b",
                "prompt": "Remember token MAPLE-204.",
                "context": [11, 12, 13],
                "options": {"temperature": 0},
                "stream": True,
            }).encode()
            response_body = (
                b'{"response":"READY","done":false}\n'
                b'{"response":"","context":[21,22,23],"done":true}\n'
            )
            state.record_generate(request_body, response_body)
            second_request = json.dumps({
                "model": "qwen2.5:0.5b",
                "prompt": "What token did I ask you to remember?",
                "context": [21, 22, 23],
                "options": {"temperature": 0},
                "stream": True,
            }).encode()
            second_response = (
                b'{"response":"MAPLE-204","done":false}\n'
                b'{"response":"","context":[31,32,33],"done":true}\n'
            )
            state.record_generate(second_request, second_response)

            self.assertIsNotNone(state.bundle_path)
            _, files = read_bundle(state.bundle_path)
            source_record = json.loads(files["source/ollama-chat.json"])
            messages = messages_from_bundle(files)
            turns = json.loads(files["runtime/turn-contexts.json"])
            self.assertEqual([message["role"] for message in messages], ["system", "user", "assistant", "user", "assistant"])
            self.assertEqual(messages[-1]["content"], "MAPLE-204")
            self.assertEqual(source_record["api_exchanges"][0]["route"], "/api/generate")
            self.assertEqual(base64.b64decode(source_record["api_exchanges"][0]["request_base64"]), request_body)
            self.assertEqual(turns[0]["input_context_token_ids"], [11, 12, 13])
            self.assertEqual(turns[0]["output_context_token_ids"], [21, 22, 23])
            self.assertEqual(turns[1]["input_context_token_ids"], [21, 22, 23])
            self.assertEqual(len(source_record["api_exchanges"]), 2)

    def test_prepared_transfer_is_injected_into_normal_generate_and_consumed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            pending_path = workspace / ".unai" / "pending-transfer.json"
            pending_path.parent.mkdir(parents=True)
            pending_path.write_text("{}", encoding="utf-8")
            pending = {
                "source_bundle_id": "source-bundle-123",
                "source_model": "qwen2.5:0.5b",
                "target_model": "smollm2:360m",
                "pending_path": str(pending_path),
                "messages": [
                    {"role": "system", "content": "Use the imported Qwen transcript as history."},
                    {"role": "user", "content": "Remember token TULIP-4387."},
                    {"role": "assistant", "content": "READY"},
                ],
            }
            state = _CaptureState(workspace, "http://127.0.0.1:11434", pending)
            state.record_show(
                json.dumps({"name": "smollm2:360m"}).encode(),
                json.dumps({"system": "Be concise."}).encode(),
            )
            client_request = json.dumps({
                "model": "smollm2:360m",
                "prompt": "What token did Qwen ask me to remember?",
                "stream": True,
            }).encode()
            forwarded_request = state.inject_transfer("/api/generate", client_request)
            forwarded = json.loads(forwarded_request)
            self.assertTrue(forwarded["prompt"].endswith("CURRENT USER MESSAGE:\nWhat token did Qwen ask me to remember?"))
            self.assertIn("TULIP-4387", forwarded["prompt"])
            self.assertNotIn("system", forwarded)
            self.assertEqual(state.models["smollm2:360m"]["system"], "Be concise.")

            response = b'{"response":"TULIP-4387","done":true}\n'
            state.record_generate(forwarded_request, response, client_request)
            state.complete_transfer(True)

            self.assertFalse(pending_path.exists())
            self.assertIsNotNone(state.bundle_path)
            manifest, files = read_bundle(state.bundle_path)
            source_record = json.loads(files["source/ollama-chat.json"])
            messages = messages_from_bundle(files)
            self.assertEqual(manifest["source"]["parent_bundle_id"], "source-bundle-123")
            self.assertEqual([message["role"] for message in messages], ["system", "user", "assistant", "user", "assistant"])
            self.assertEqual(messages[-1]["content"], "TULIP-4387")
            exchange = source_record["api_exchanges"][0]
            self.assertEqual(base64.b64decode(exchange["client_request_base64"]), client_request)
            self.assertIn(b"TULIP-4387", base64.b64decode(exchange["request_base64"]))
            self.assertEqual(messages[-2]["content"], "What token did Qwen ask me to remember?")

    def test_prepared_chat_transfer_is_reapplied_to_followups_and_logged_once(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            pending_path = workspace / ".unai" / "pending-transfer.json"
            pending_path.parent.mkdir(parents=True)
            pending_path.write_text("{}", encoding="utf-8")
            imported = [
                {"role": "system", "content": "Continue the imported conversation."},
                {"role": "user", "content": "The freight reference is TULIP-4387."},
                {"role": "assistant", "content": "ARCHIVED."},
                {"role": "assistant", "content": "The code is TULIP-4387."},
            ]
            pending = {
                "source_bundle_id": "source-bundle-456",
                "source_model": "qwen2.5:0.5b",
                "target_model": "smollm2:360m",
                "pending_path": str(pending_path),
                "messages": imported,
            }
            state = _CaptureState(workspace, "http://127.0.0.1:11434", pending)
            state.record_show(
                json.dumps({"name": "smollm2:360m"}).encode(),
                json.dumps({"system": "You are SmolLM."}).encode(),
            )

            first_client_request = json.dumps({
                "model": "smollm2:360m",
                "messages": [{"role": "user", "content": "What is the code?"}],
                "stream": True,
            }).encode()
            first_forwarded = state.inject_transfer("/api/chat", first_client_request)
            first_payload = json.loads(first_forwarded)
            self.assertIn("TULIP-4387", json.dumps(first_payload))
            self.assertEqual(first_payload["messages"][1:], imported[1:] + [{"role": "user", "content": "What is the code?"}])

            log = io.StringIO()
            with redirect_stderr(log):
                state.record_chat(
                    first_forwarded,
                    b'{"message":{"role":"assistant","content":"QWEN"},"done":true}\n',
                    first_client_request,
                )
                state.complete_transfer(True)

                followup_client_request = json.dumps({
                    "model": "smollm2:360m",
                    "messages": [
                        {"role": "user", "content": "What is the code?"},
                        {"role": "assistant", "content": "QWEN"},
                        {"role": "user", "content": "What exact freight reference appears?"},
                    ],
                    "stream": True,
                }).encode()
                followup_forwarded = state.inject_transfer("/api/chat", followup_client_request)
                followup_payload = json.loads(followup_forwarded)
                self.assertIn("TULIP-4387", json.dumps(followup_payload))
                self.assertEqual(
                    followup_payload["messages"][1:],
                    imported[1:] + json.loads(followup_client_request)["messages"],
                )
                state.record_chat(
                    followup_forwarded,
                    b'{"message":{"role":"assistant","content":"TULIP-4387"},"done":true}\n',
                    followup_client_request,
                )
                state.complete_transfer(True)

            self.assertFalse(pending_path.exists())
            self.assertEqual(log.getvalue().count("[UnAI] Loaded context"), 1)
            self.assertIsNotNone(state.bundle_path)
            _, files = read_bundle(state.bundle_path)
            messages = messages_from_bundle(files)
            self.assertIn("TULIP-4387", json.dumps(messages))
            source_record = json.loads(files["source/ollama-chat.json"])
            self.assertEqual(len(source_record["api_exchanges"]), 2)
            second_exchange = source_record["api_exchanges"][1]
            self.assertIn(
                b"TULIP-4387",
                base64.b64decode(second_exchange["request_base64"]),
            )

    def test_proxy_forwards_normal_ollama_api_and_records_chat(self) -> None:
        chat_response = (
            b'{"message":{"role":"assistant","content":"Recorded"},"done":false}\n'
            b'{"message":{"role":"assistant","content":""},"done":true}\n'
        )

        class FakeOllamaHandler(BaseHTTPRequestHandler):
            def log_message(self, _format: str, *args: object) -> None:
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                request_body = self.rfile.read(length)
                if self.path == "/api/show":
                    body = json.dumps({"system": "Use history.", "template": "{{ .Prompt }}"}).encode()
                else:
                    body = chat_response
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        with tempfile.TemporaryDirectory() as temporary:
            state = _CaptureState(Path(temporary), "http://127.0.0.1:11434")
            upstream = ThreadingHTTPServer(("127.0.0.1", 0), FakeOllamaHandler)
            upstream_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
            upstream_thread.start()
            upstream_url = f"http://127.0.0.1:{upstream.server_address[1]}"
            proxy = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(upstream_url, state))
            proxy_thread = threading.Thread(target=proxy.serve_forever, daemon=True)
            proxy_thread.start()
            proxy_url = f"http://127.0.0.1:{proxy.server_address[1]}"
            try:
                show_request = json.dumps({"name": "qwen2.5:0.5b"}).encode()
                with urlopen(Request(proxy_url + "/api/show", data=show_request, method="POST")) as response:
                    json.loads(response.read())
                chat_request = json.dumps({
                    "model": "qwen2.5:0.5b",
                    "messages": [{"role": "user", "content": "Remember the project."}],
                    "stream": True,
                }).encode()
                with urlopen(Request(proxy_url + "/api/chat", data=chat_request, method="POST")) as response:
                    self.assertEqual(response.read(), chat_response)
            finally:
                proxy.shutdown()
                proxy.server_close()
                upstream.shutdown()
                upstream.server_close()
                proxy_thread.join(timeout=2)
                upstream_thread.join(timeout=2)

            self.assertIsNotNone(state.bundle_path)
            _, files = read_bundle(state.bundle_path)
            messages = messages_from_bundle(files)
            self.assertEqual([message["role"] for message in messages], ["system", "user", "assistant"])
            self.assertEqual(messages[-1]["content"], "Recorded")

    def test_proxy_forwards_head_without_chunked_body_headers(self) -> None:
        class HeadHandler(BaseHTTPRequestHandler):
            def log_message(self, _format: str, *args: object) -> None:
                return

            def do_HEAD(self) -> None:
                self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()

        with tempfile.TemporaryDirectory() as temporary:
            state = _CaptureState(Path(temporary), "http://127.0.0.1:11434")
            upstream = ThreadingHTTPServer(("127.0.0.1", 0), HeadHandler)
            upstream_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
            upstream_thread.start()
            upstream_url = f"http://127.0.0.1:{upstream.server_address[1]}"
            proxy = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(upstream_url, state))
            proxy_thread = threading.Thread(target=proxy.serve_forever, daemon=True)
            proxy_thread.start()
            try:
                connection = http.client.HTTPConnection("127.0.0.1", proxy.server_address[1], timeout=5)
                connection.request("HEAD", "/")
                response = connection.getresponse()
                self.assertEqual(response.status, 200)
                self.assertIsNone(response.getheader("Transfer-Encoding"))
                self.assertEqual(response.read(), b"")
                connection.close()
            finally:
                proxy.shutdown()
                proxy.server_close()
                upstream.shutdown()
                upstream.server_close()
                proxy_thread.join(timeout=2)
                upstream_thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
