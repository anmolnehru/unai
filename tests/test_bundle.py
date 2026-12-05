from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from ctxbridge.active_context import build_continuation, describe_process, redact_command
from ctxbridge.bundle import (
    create_bundle, create_event_bundle, exact_state_mismatches, read_bundle, rehydration_mismatches,
)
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
            transfer_note = records[1]["message"]["content"][0]["text"]
            self.assertIn("Current task (source-linked handoff summary):", transfer_note)
            self.assertIn("Suggested next step", transfer_note)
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

    def test_bundle_contains_source_linked_current_task_and_next_step(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            bundle_path = Path(temporary) / "session.ctxb"
            create_bundle(FIXTURE, bundle_path)
            _, files = read_bundle(bundle_path)
            handoff = json.loads(files["runtime/active-context.json"])

            self.assertEqual(handoff["summary_method"], "deterministic_event_rules")
            self.assertTrue(handoff["current_task"]["text"])
            self.assertEqual(handoff["current_task"]["source"], "latest_user_message")
            self.assertTrue(handoff["current_task"]["evidence"])
            self.assertEqual(handoff["next_step"]["status"], "waiting_for_user")

    def test_continuation_marks_unresolved_tool_calls(self) -> None:
        events = [
            {"ordinal": 1, "kind": "message", "role": "user", "parts": [{"type": "text", "text": "Run the build."}]},
            {"ordinal": 2, "kind": "tool_call", "call_id": "call-1", "name": "exec_command"},
        ]
        handoff = build_continuation(events)
        self.assertEqual(handoff["next_step"]["status"], "blocked_on_tool")
        self.assertEqual(handoff["pending_tool_calls"][0]["call_id"], "call-1")
        self.assertEqual(handoff["next_step"]["evidence"][0]["ordinal"], 2)

    def test_process_descriptor_redacts_common_secrets_and_disclaims_resume(self) -> None:
        self.assertEqual(
            redact_command("worker --api-key=abc123 password=hunter2 Authorization: Bearer xyz"),
            "worker --api-key=[REDACTED] password=[REDACTED] Authorization: [REDACTED]",
        )
        ps_output = "123 1 S Mon Dec 1 12:00:00 2026 python3 python3 worker.py --token secret\n"
        with patch("ctxbridge.active_context.subprocess.run") as run, patch(
            "ctxbridge.active_context._process_cwd", return_value="/tmp/project"
        ):
            run.return_value.stdout = ps_output
            descriptor = describe_process(123)

        self.assertEqual(descriptor["pid"], 123)
        self.assertEqual(descriptor["cwd"], "/tmp/project")
        self.assertIn("[REDACTED]", descriptor["command"])
        self.assertEqual(descriptor["resume_strategy"], "manual_relaunch")
        run.assert_called_once()

    def test_exact_state_is_only_marked_when_serialized_cache_and_fingerprints_exist(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            bundle_path = Path(temporary) / "exact.ctxb"
            stack = {
                "architecture": "qwen2", "checkpoint_sha256": "a" * 64, "tokenizer_sha256": "b" * 64,
                "chat_template_sha256": "c" * 64, "runtime": "mlx-lm", "runtime_version": "test",
                "hardware_fingerprint": "d" * 64, "compute_device": "gpu", "compute_backend": "applegpu",
            }
            state = {
                "schema": "unai.model-state/mlx-lm/v1", "model_stack": stack,
                "execution_state": {
                    "kv_cache": "runtime/model-state/cache.safetensors", "prompt_token_count": 8,
                    "transcript_event_ordinal": 2, "sampler": {"temperature": 0}, "rng_state": None,
                },
            }
            manifest = create_event_bundle(
                bundle_path, {"harness": "mlx-lm", "model": "small"}, [{"ordinal": 1}, {"ordinal": 2}], b"{}\n", "source/session.json",
                extra_files={"runtime/model-state/cache.safetensors": b"cache state"}, exact_state=state,
            )
            loaded, files = read_bundle(bundle_path)

            self.assertEqual(manifest["fidelity"]["mode"], "exact")
            self.assertTrue(loaded["runtime"]["exact_state_available"])
            self.assertEqual(files["runtime/model-state/cache.safetensors"], b"cache state")
            self.assertEqual(exact_state_mismatches(state, stack), [])
            changed_stack = dict(stack, runtime_version="different")
            self.assertEqual(exact_state_mismatches(state, changed_stack), ["runtime_version"])
            cpu_stack = dict(stack, compute_device="cpu", compute_backend="arm64", hardware_fingerprint="e" * 64)
            self.assertEqual(
                exact_state_mismatches(state, cpu_stack),
                ["hardware_fingerprint", "compute_device", "compute_backend"],
            )
            self.assertEqual(rehydration_mismatches(state, cpu_stack), [])
            changed_model_stack = dict(cpu_stack, tokenizer_sha256="f" * 64)
            self.assertEqual(rehydration_mismatches(state, changed_model_stack), ["tokenizer_sha256"])

            stochastic_state = json.loads(json.dumps(state))
            stochastic_state["execution_state"]["sampler"] = {"temperature": 0.2}
            with self.assertRaisesRegex(ValueError, "declare deterministic decoding"):
                create_event_bundle(
                    Path(temporary) / "invalid-exact.ctxb", {"harness": "mlx-lm", "model": "small"},
                    [{"ordinal": 1}, {"ordinal": 2}], b"{}\n", "source/session.json",
                    extra_files={"runtime/model-state/cache.safetensors": b"cache state"}, exact_state=stochastic_state,
                )

    def test_capture_includes_explicit_agent_snapshot_by_value(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            snapshot_path = root / "agent-state.json"
            snapshot_bytes = b'{"agent_id":"worker-1","status":"paused","task":"index source"}\n'
            snapshot_path.write_bytes(snapshot_bytes)
            bundle_path = root / "session.ctxb"
            create_bundle(
                FIXTURE, bundle_path, agent_snapshot_paths=[snapshot_path],
                current_task="Review the indexed source", next_step="Resume worker-1 after approval",
            )
            _, files = read_bundle(bundle_path)
            active = json.loads(files["runtime/active-context.json"])
            reference = active["agent_snapshots"][0]

            self.assertEqual(files[reference["file"]], snapshot_bytes)
            self.assertEqual(reference["source_name"], "agent-state.json")
            self.assertEqual(active["current_task"]["source"], "user_override")
            self.assertEqual(active["next_step"]["status"], "user_supplied")


if __name__ == "__main__":
    unittest.main()
