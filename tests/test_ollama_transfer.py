from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ctxbridge.bundle import read_bundle
from ctxbridge.ollama import (
    find_latest_session,
    messages_from_bundle,
    prepare_transfer,
    run_recorded_chat,
    transfer_session,
    write_session_bundle,
)


class OllamaTransferTests(unittest.TestCase):
    def test_recorded_chat_saves_user_and_assistant_turns_in_ctxb(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            prompts = iter([
                '"""',
                'Remember the project token "MAPLE-204".',
                "Reply with READY.",
                '"""',
                "/bye",
            ])
            output: list[str] = []
            with patch("ctxbridge.ollama.model_info", return_value={"name": "qwen2.5:0.5b"}), patch(
                "ctxbridge.ollama.chat", return_value="READY"
            ):
                bundle_path = run_recorded_chat(
                    "qwen2.5:0.5b",
                    Path(temporary),
                    input_fn=lambda _: next(prompts),
                    output_fn=output.append,
                )

            self.assertIsNotNone(bundle_path)
            manifest, files = read_bundle(bundle_path)
            source = json.loads(files["source/ollama-chat.json"])
            messages = messages_from_bundle(files)
            self.assertEqual(manifest["source"]["harness"], "ollama-chat")
            self.assertEqual(source["cwd"], str(Path(temporary).resolve()))
            self.assertEqual([message["role"] for message in messages], ["user", "assistant"])
            self.assertEqual(
                messages[0]["content"],
                'Remember the project token "MAPLE-204".\nReply with READY.',
            )
            self.assertEqual(messages[1]["content"], "READY")
            self.assertIn("Session bundle ready:", output[-1])

    def test_transfer_replays_transcript_to_target_and_saves_target_session(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            project = Path(temporary)
            source_bundle = project / ".unai" / "sessions" / "source.ctxb"
            write_session_bundle(
                destination=source_bundle,
                session_id="source-session",
                model="qwen2.5:0.5b",
                source_dir=project,
                base_url="http://127.0.0.1:11434",
                messages=[
                    {"role": "system", "content": "Use the transcript as truth."},
                    {"role": "user", "content": 'Remember the project token "MAPLE-204".'},
                    {"role": "assistant", "content": "READY"},
                ],
                model_details={"name": "qwen2.5:0.5b"},
                started_at="2026-12-01T12:00:00Z",
            )
            captured_call: list[dict] = []

            def fake_chat(_url: str, _model: str, messages: list[dict[str, str]]) -> str:
                captured_call.extend(messages)
                return "MAPLE-204"

            output: list[str] = []
            with patch("ctxbridge.ollama.model_info", return_value={"name": "smollm2:360m"}), patch(
                "ctxbridge.ollama.chat", side_effect=fake_chat
            ):
                found, target_bundle = transfer_session(
                    source_model="qwen2.5:0.5b",
                    source_dir=project,
                    target_model="smollm2:360m",
                    prompt="What was the exact project token?",
                    output_fn=output.append,
                )

            self.assertEqual(found.resolve(), source_bundle.resolve())
            self.assertIsNotNone(target_bundle)
            self.assertEqual(captured_call[1]["content"], 'Remember the project token "MAPLE-204".')
            self.assertEqual(captured_call[-1]["content"], "What was the exact project token?")
            self.assertIn("MAPLE-204", output[-2])
            target_manifest, target_files = read_bundle(target_bundle)
            self.assertEqual(target_manifest["source"]["model"], "smollm2:360m")
            self.assertEqual(target_manifest["source"]["parent_bundle_id"], read_bundle(source_bundle)[0]["bundle_id"])
            self.assertEqual(messages_from_bundle(target_files)[-1]["content"], "MAPLE-204")

    def test_transfer_reports_plain_ollama_session_is_not_captured(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError, "Start a normal `ollama run`"):
                find_latest_session(Path(temporary), "qwen2.5:0.5b")

    def test_prepare_transfer_arms_target_directory(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source_dir = root / "source"
            target_dir = root / "target"
            source_dir.mkdir()
            target_dir.mkdir()
            source_bundle = source_dir / ".unai" / "sessions" / "source.ctxb"
            write_session_bundle(
                destination=source_bundle,
                session_id="source-session",
                model="qwen2.5:0.5b",
                source_dir=source_dir,
                base_url="http://127.0.0.1:11434",
                messages=[
                    {"role": "user", "content": "Remember token TULIP-4387."},
                    {"role": "assistant", "content": "READY"},
                ],
                model_details={"name": "qwen2.5:0.5b"},
                started_at="2026-12-01T12:00:00Z",
            )

            found, pending_path = prepare_transfer(
                source_model="qwen2.5:0.5b",
                source_dir=source_dir,
                target_model="smollm2:360m",
                target_dir=target_dir,
            )

            pending = json.loads(pending_path.read_text(encoding="utf-8"))
            self.assertEqual(found.resolve(), source_bundle.resolve())
            self.assertEqual(pending["source_bundle_id"], read_bundle(source_bundle)[0]["bundle_id"])
            self.assertEqual(pending["target_model"], "smollm2:360m")
            self.assertEqual(pending_path.parent, (target_dir / ".unai").resolve())


if __name__ == "__main__":
    unittest.main()
