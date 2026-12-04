#!/usr/bin/env python3
"""Transfer a synthetic project fact between two local Ollama models via .ctxb."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ctxbridge.bundle import create_event_bundle, read_bundle  # noqa: E402


def api_json(base_url: str, route: str, payload: dict | None = None) -> dict:
    url = base_url.rstrip("/") + route
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST" if data else "GET")
    with urlopen(request, timeout=600) as response:
        return json.loads(response.read())


def model_info(base_url: str, model: str) -> dict:
    listing = api_json(base_url, "/api/tags")
    for item in listing.get("models", []):
        if item.get("name") == model or item.get("model") == model:
            details = item.get("details") or {}
            stable_details = {
                key: details[key] for key in (
                    "format", "family", "families", "parameter_size", "quantization_level",
                    "context_length", "embedding_length",
                ) if key in details
            }
            return {
                key: item[key] for key in ("name", "model", "digest", "size") if item.get(key) is not None
            } | {"details": stable_details}
    raise RuntimeError(f"Model {model!r} is not installed. Pull it with `ollama pull {model}` first.")


def chat(base_url: str, model: str, messages: list[dict], seed: int) -> tuple[str, dict]:
    result = api_json(base_url, "/api/chat", {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {"temperature": 0, "seed": seed, "num_predict": 120},
    })
    return str(result.get("message", {}).get("content", "")), {
        key: result.get(key) for key in ("total_duration", "load_duration", "prompt_eval_count", "eval_count")
        if result.get(key) is not None
    }


def text_from_event(event: dict) -> str:
    return "\n".join(str(part.get("text", "")) for part in event.get("parts", []) if part.get("type") == "text")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-model", default="qwen2.5:0.5b")
    parser.add_argument("--target-model", default="smollm2:360m")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--report", type=Path, default=ROOT / "poc/results/two-model-transfer.json")
    parser.add_argument("--bundle-out", type=Path, help="Keep the generated context bundle at this path")
    args = parser.parse_args()

    try:
        source_info = model_info(args.ollama_url, args.source_model)
        target_info = model_info(args.ollama_url, args.target_model)
        system_prompt = "You are helping with a software project. Use the conversation history as the source of truth."
        seed_prompt = (
            'We are migrating a project. Remember these exact values: '
            'project token is "FENNEC-7314" and event store is "Paper Harbor". '
            'Reply with only the word READY.'
        )
        source_messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": seed_prompt},
        ]
        source_answer, source_metrics = chat(args.ollama_url, args.source_model, source_messages, args.seed)

        timestamp = datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
        events = [
            {"ordinal": 1, "timestamp": timestamp, "source_type": "ollama.chat", "kind": "message", "role": "user", "parts": [{"type": "text", "text": seed_prompt}]},
            {"ordinal": 2, "timestamp": timestamp, "source_type": "ollama.chat", "kind": "message", "role": "assistant", "parts": [{"type": "text", "text": source_answer}]},
        ]
        raw_source = json.dumps({"model": args.source_model, "messages": source_messages, "assistant": source_answer}, ensure_ascii=False, indent=2).encode("utf-8") + b"\n"
        source_digest = hashlib.sha256(raw_source).hexdigest()
        temporary_bundle = args.bundle_out or args.report.with_suffix(".ctxb")
        create_event_bundle(
            destination=temporary_bundle,
            source={
                "harness": "ollama-chat", "session_id": "poc-" + uuid4().hex,
                "model": args.source_model, "runtime": "ollama", "started_at": timestamp,
            },
            events=events,
            source_records=raw_source,
            source_record_file="source/ollama-chat.json",
            runtime_metadata={"system_prompt": system_prompt, "source_model_info": source_info},
            turn_contexts=[{"temperature": 0, "seed": args.seed}],
            fidelity_note="Open-model handoff bridge; original chat request and response are retained byte-for-byte.",
        )

        manifest, bundle_files = read_bundle(temporary_bundle)
        bundle_bytes = temporary_bundle.read_bytes()
        bundle_digest = hashlib.sha256(bundle_bytes).hexdigest()
        restored_events = [json.loads(line) for line in bundle_files["transcript/events.jsonl"].splitlines()]
        restored_runtime = json.loads(bundle_files["runtime/source-metadata.json"])
        imported_messages = [{"role": "system", "content": restored_runtime["system_prompt"]}]
        imported_messages.extend({"role": event["role"], "content": text_from_event(event)} for event in restored_events if event.get("kind") == "message")
        recall_question = "From the imported conversation, return the exact project token and event store. Answer as JSON with keys project_token and event_store."
        contextual_answer, target_metrics = chat(args.ollama_url, args.target_model, imported_messages + [{"role": "user", "content": recall_question}], args.seed)
        baseline_answer, baseline_metrics = chat(
            args.ollama_url, args.target_model,
            [{"role": "system", "content": system_prompt}, {"role": "user", "content": recall_question}],
            args.seed,
        )

        lower = contextual_answer.casefold()
        baseline_lower = baseline_answer.casefold()
        recovered = "fennec-7314" in lower and "paper harbor" in lower
        baseline_did_not_know = "fennec-7314" not in baseline_lower and "paper harbor" not in baseline_lower
        checks = {
            "bundle_reopened_and_checksums_valid": True,
            "source_log_sha256_matches": hashlib.sha256(bundle_files["source/ollama-chat.json"]).hexdigest() == source_digest,
            "two_transcript_turns_restored": len([event for event in restored_events if event.get("kind") == "message"]) == 2,
            "target_recovered_both_values_from_imported_context": recovered,
            "target_baseline_did_not_contain_either_value": baseline_did_not_know,
        }
        report = {
            "schema": "unai.two-model-poc/v1",
            "run_at": timestamp,
            "runtime": {"name": "Ollama local API", "base_url": args.ollama_url},
            "transfer_mode": manifest["fidelity"]["mode"],
            "bundle_id": manifest["bundle_id"],
            "bundle": {
                "sha256": bundle_digest,
                "size_bytes": len(bundle_bytes),
                "event_count": manifest["transcript"]["event_count"],
                "source_log_sha256": hashlib.sha256(bundle_files["source/ollama-chat.json"]).hexdigest(),
            },
            "models": {"source": source_info, "target": target_info},
            "transferred_events": [{"role": event["role"], "text": text_from_event(event)} for event in restored_events if event.get("kind") == "message"],
            "source_response": source_answer,
            "target_response_with_bundle": contextual_answer,
            "target_response_without_bundle": baseline_answer,
            "metrics_ns": {"source": source_metrics, "target_with_context": target_metrics, "target_without_context": baseline_metrics},
            "checks": checks,
            "passed": all(checks.values()),
        }
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if not args.bundle_out:
            temporary_bundle.unlink(missing_ok=True)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["passed"] else 1
    except (OSError, URLError, TimeoutError, RuntimeError, ValueError, KeyError) as exc:
        print(f"POC failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
