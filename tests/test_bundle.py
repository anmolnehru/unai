from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from ctxbridge.bundle import create_bundle, create_event_bundle, read_bundle
from ctxbridge.claude_code import import_to_claude


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "examples" / "codex-rollout.jsonl"


class ContextBundleTests(unittest.TestCase):
    def test_codex_capture_keeps_source_and_pairs_tool_history(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            bundle_path = Path(temporary) / "session.ctxb"
            manifest = create_bundle(FIXTURE, bundle_path)
            loaded, files = read_bundle(bundle_path)
            events = [json.loads(line) for line in files["transcript/events.jsonl"].splitlines()]

            self.assertEqual(files["source/codex-rollout.jsonl"], FIXTURE.read_bytes())
            self.assertEqual(loaded["fidelity"]["mode"], "bridge")
            self.assertEqual(manifest["source"]["model"], "gpt-6.2-sol")
            calls = [event for event in events if event["kind"] == "tool_call"]
            results = [event for event in events if event["kind"] == "tool_result"]
            self.assertEqual(len(calls), 1)
            self.assertEqual(len(results), 1)
            self.assertEqual(calls[0]["call_id"], results[0]["call_id"])
            self.assertNotIn("mirror omitted in the common stream", json.dumps(results))

    def test_bundle_integrity_rejects_mutated_payload(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            bundle_path = Path(temporary) / "session.ctxb"
            create_bundle(FIXTURE, bundle_path)
            mutated = Path(temporary) / "mutated.ctxb"
            with zipfile.ZipFile(bundle_path) as original:
                entries = {name: original.read(name) for name in original.namelist()}
            entries["transcript/events.jsonl"] += b"{}\n"
            with zipfile.ZipFile(mutated, "w", compression=zipfile.ZIP_DEFLATED) as output:
                for name, data in entries.items():
                    output.writestr(name, data)

            with self.assertRaisesRegex(ValueError, "integrity check failed"):
                read_bundle(mutated)

    def test_claude_import_has_linked_native_tool_records(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            bundle_path = root / "session.ctxb"
            config_dir = root / "claude-config"
            cwd = root / "project"
            cwd.mkdir()
            create_bundle(FIXTURE, bundle_path)

            with patch("ctxbridge.claude_code._claude_version", return_value="test-version"):
                native_path, session_id, _ = import_to_claude(bundle_path, config_dir=config_dir, cwd_override=cwd)

            records = [json.loads(line) for line in native_path.read_text().splitlines()]
            self.assertEqual(records[0]["type"], "summary")
            self.assertEqual(records[0]["leafUuid"], records[-1]["uuid"])
            self.assertEqual(records[1]["sessionId"], session_id)
            tool_use = next(
                block for record in records for block in record.get("message", {}).get("content", [])
                if block.get("type") == "tool_use"
            )
            tool_result = next(
                block for record in records for block in record.get("message", {}).get("content", [])
                if block.get("type") == "tool_result"
            )
            self.assertEqual(tool_use["id"], tool_result["tool_use_id"])
            self.assertEqual(tool_use["name"], "Bash")
            self.assertEqual(tool_use["input"]["command"], "cat package.json")
            self.assertTrue(str(native_path).startswith(str(config_dir)))

    def test_generic_event_bundle_supports_non_codex_sources(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            bundle_path = Path(temporary) / "ollama.ctxb"
            raw = b'{"messages":[]}\n'
            event = {"ordinal": 1, "kind": "message", "role": "user", "parts": [{"type": "text", "text": "hello"}]}
            manifest = create_event_bundle(
                bundle_path,
                source={"harness": "ollama", "session_id": "local-1", "model": "tiny-model"},
                events=[event],
                source_records=raw,
                source_record_file="source/ollama-chat.json",
            )
            loaded, files = read_bundle(bundle_path)
            self.assertEqual(loaded["source"]["harness"], "ollama")
            self.assertEqual(files["source/ollama-chat.json"], raw)
            self.assertEqual(json.loads(files["transcript/events.jsonl"]), event)
            self.assertEqual(manifest["files"]["source/ollama-chat.json"]["sha256"], hashlib.sha256(raw).hexdigest())

    def test_generic_bundle_rejects_source_path_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError, "safe path"):
                create_event_bundle(
                    Path(temporary) / "bad.ctxb",
                    source={"harness": "example"},
                    events=[],
                    source_records=b"{}",
                    source_record_file="source/../../outside.json",
                )


if __name__ == "__main__":
    unittest.main()
