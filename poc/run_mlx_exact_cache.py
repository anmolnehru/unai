#!/usr/bin/env python3
"""Prove exact same-stack continuation after a packaged MLX-LM KV-cache restore."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import URLError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ctxbridge.bundle import create_event_bundle, exact_state_mismatches, read_bundle  # noqa: E402


DEFAULT_MODEL = "mlx-community/Qwen2.5-0.5B-Instruct-4bit"
SAMPLER = {"temperature": 0.0, "max_tokens": 24}


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def tree_fingerprint(paths: list[Path], root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths, key=lambda item: item.relative_to(root).as_posix()):
        relative = path.relative_to(root).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(4, "big"))
        digest.update(relative)
        digest.update(bytes.fromhex(file_digest(path)))
    return digest.hexdigest()


def select_device(mx: object, device_name: str) -> dict[str, str]:
    device_type = mx.DeviceType.gpu if device_name == "gpu" else mx.DeviceType.cpu
    device = mx.Device(device_type)
    if not mx.is_available(device):
        raise RuntimeError(f"MLX {device_name} device is unavailable on this machine")
    mx.set_default_device(device)
    info = mx.device_info(device)
    return {
        "compute_device": device_name,
        "compute_backend": str(info.get("architecture") or info.get("device_name") or device_name),
    }


def stack_fingerprints(
    model_id: str, tokenizer: object, snapshot: Path, device_metadata: dict[str, str],
) -> tuple[dict, dict]:
    files = [path for path in snapshot.rglob("*") if path.is_file()]
    weights = [path for path in files if path.suffix in {".safetensors", ".npz", ".gguf"}]
    tokenizer_files = [
        path for path in files
        if path.name in {
            "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
            "added_tokens.json", "vocab.json", "merges.txt", "config.json",
        } or path.suffix in {".model", ".tiktoken"}
    ]
    if not weights or not tokenizer_files:
        raise RuntimeError(f"Could not fingerprint the downloaded model files in {snapshot}")
    config = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))
    template = getattr(tokenizer, "chat_template", None)
    template_json = json.dumps(template, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    try:
        hardware_model = subprocess.run(
            ["sysctl", "-n", "hw.model"], text=True, capture_output=True, check=True, timeout=3,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        hardware_model = platform.processor() or "unknown"
    hardware = {
        "system": platform.system(), "release": platform.release(), "machine": platform.machine(),
        "hardware_model": hardware_model,
    }
    return {
        "architecture": str(config.get("model_type") or "unknown"),
        "model_id": model_id,
        "revision": snapshot.name,
        "checkpoint_sha256": tree_fingerprint(weights, snapshot),
        "tokenizer_sha256": tree_fingerprint(tokenizer_files, snapshot),
        "chat_template_sha256": hashlib.sha256(template_json.encode("utf-8")).hexdigest(),
        "hardware_fingerprint": hashlib.sha256(
            json.dumps(hardware, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
        **device_metadata,
    }, config


def render_user_turn(tokenizer: object, text: str) -> str:
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": text}],
        tokenize=False,
        add_generation_prompt=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--source-device", choices=("cpu", "gpu"), default="gpu")
    parser.add_argument("--bundle-out", type=Path, default=ROOT / "poc/results/mlx-exact-resume.ctxb")
    parser.add_argument("--report", type=Path, default=ROOT / "poc/results/mlx-kv-cache-restore.json")
    args = parser.parse_args()

    try:
        from huggingface_hub import snapshot_download
        import mlx.core as mx
        from mlx_lm import generate, load
        from mlx_lm.models.cache import load_prompt_cache, make_prompt_cache, save_prompt_cache
        from mlx_lm.sample_utils import make_sampler
        import mlx_lm
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        print("MLX-LM is optional. Install it with: python -m pip install '.[mlx]'", file=sys.stderr)
        print(str(exc), file=sys.stderr)
        return 2

    started = datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
    seed_prompt = "The exact project handoff token is FENNEC-7314. Reply only with READY."
    followup_prompt = "What is the exact project handoff token from the previous turn? Reply with just the token."
    try:
        device_metadata = select_device(mx, args.source_device)
        snapshot = Path(snapshot_download(args.model))
        model, tokenizer, model_config = load(args.model, revision=snapshot.name, return_config=True)
        stack, model_config_file = stack_fingerprints(args.model, tokenizer, snapshot, device_metadata)
        mlx_version = importlib.metadata.version("mlx")
        transformers_version = importlib.metadata.version("transformers")
        tokenizers_version = importlib.metadata.version("tokenizers")
        system_config = {
            "runtime": "mlx-lm",
            "runtime_version": (
                f"mlx-lm/{importlib.metadata.version('mlx-lm')};mlx/{mlx_version};"
                f"transformers/{transformers_version};tokenizers/{tokenizers_version};"
                f"python/{platform.python_version()}"
            ),
            "mlx_version": mlx_version,
            "transformers_version": transformers_version,
            "tokenizers_version": tokenizers_version,
            "python_version": platform.python_version(),
        }
        cache = make_prompt_cache(model)
        generation_options = {"sampler": make_sampler(temp=0.0), "max_tokens": SAMPLER["max_tokens"]}
        first_response = generate(
            model, tokenizer, render_user_turn(tokenizer, seed_prompt),
            verbose=False, prompt_cache=cache, **generation_options,
        )
        prompt_token_count = int(getattr(cache[0], "offset", 0)) if cache else 0

        timestamp = datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
        events = [
            {"ordinal": 1, "timestamp": timestamp, "source_type": "mlx_lm.chat", "kind": "message", "role": "user", "parts": [{"type": "text", "text": seed_prompt}]},
            {"ordinal": 2, "timestamp": timestamp, "source_type": "mlx_lm.chat", "kind": "message", "role": "assistant", "parts": [{"type": "text", "text": first_response}]},
        ]
        source_record = json.dumps({
            "model": args.model, "messages": [{"role": "user", "content": seed_prompt}],
            "assistant": first_response,
        }, ensure_ascii=False, indent=2).encode("utf-8") + b"\n"

        with tempfile.TemporaryDirectory(prefix="unai-mlx-cache-") as temporary:
            temporary_path = Path(temporary)
            cache_path = temporary_path / "prompt-cache.safetensors"
            save_prompt_cache(str(cache_path), cache, metadata=stack | system_config)
            cache_bytes = cache_path.read_bytes()
            state_file = "runtime/model-state/mlx-prompt-cache.safetensors"
            exact_state = {
                "schema": "unai.model-state/mlx-lm/v1",
                "model_stack": stack | system_config,
                "execution_state": {
                    "kv_cache": state_file,
                    "prompt_token_count": prompt_token_count,
                    "transcript_event_ordinal": 2,
                    "sampler": SAMPLER,
                    "rng_state": None,
                    "resume_point": "after_completed_assistant_turn",
                    "source_device": device_metadata,
                },
                "serialization": "MLX-LM safetensors prompt cache",
            }
            bundle_path = args.bundle_out.expanduser()
            if not bundle_path.is_absolute():
                bundle_path = ROOT / bundle_path
            bundle_path = bundle_path.resolve()
            bundle_path.parent.mkdir(parents=True, exist_ok=True)
            create_event_bundle(
                destination=bundle_path,
                source={
                    "harness": "mlx-lm", "session_id": "poc-" + hashlib.sha256(source_record).hexdigest()[:16],
                    "model": args.model, "runtime": "mlx-lm", "started_at": started,
                },
                events=events,
                source_records=source_record,
                source_record_file="source/mlx-lm-session.json",
                runtime_metadata={"model_config": model_config, "mlx_lm_config": model_config_file},
                turn_contexts=[SAMPLER],
                extra_files={state_file: cache_bytes},
                exact_state=exact_state,
                fidelity_note="Same-stack exact continuation profile: the source turn's native MLX-LM KV cache, model fingerprints, template and greedy sampler are packaged together.",
            )

            manifest, contents = read_bundle(bundle_path)
            restored_state = json.loads(contents["runtime/model-state.json"])
            compatibility_mismatches = exact_state_mismatches(restored_state, stack | system_config)
            if compatibility_mismatches:
                raise RuntimeError("Exact-state fingerprint mismatch: " + ", ".join(compatibility_mismatches))
            restored_cache_path = temporary_path / "restored-prompt-cache.safetensors"
            restored_cache_path.write_bytes(contents[state_file])
            restored_cache = load_prompt_cache(str(restored_cache_path))

            # The live cache is the uninterrupted control; the second cache has
            # been serialized, zipped, integrity-checked, extracted and restored.
            control_answer = generate(
                model, tokenizer, render_user_turn(tokenizer, followup_prompt),
                verbose=False, prompt_cache=cache, **generation_options,
            )
            restored_answer = generate(
                model, tokenizer, render_user_turn(tokenizer, followup_prompt),
                verbose=False, prompt_cache=restored_cache, **generation_options,
            )

        checks = {
            "bundle_reports_exact_state": manifest["fidelity"]["mode"] == "exact" and manifest["runtime"]["exact_state_available"],
            "bundle_integrity_verified": True,
            "cache_file_in_bundle": state_file in contents,
            "target_fingerprints_match": not compatibility_mismatches,
            "restored_answer_matches_uninterrupted_answer": restored_answer == control_answer,
            "restored_model_recalled_session_fact": "FENNEC-7314" in restored_answer,
        }
        report = {
            "schema": "unai.mlx-kv-cache-poc/v1",
            "run_at": timestamp,
            "transfer_mode": manifest["fidelity"]["mode"],
            "model_stack": stack | system_config,
            "model_config": {key: model_config[key] for key in ("model_type", "hidden_size", "num_hidden_layers") if key in model_config},
            "bundle": {
                "path": str(bundle_path.relative_to(ROOT)) if bundle_path.is_relative_to(ROOT) else bundle_path.name,
                "sha256": hashlib.sha256(bundle_path.read_bytes()).hexdigest(),
                "size_bytes": bundle_path.stat().st_size,
                "kv_cache_sha256": hashlib.sha256(contents[state_file]).hexdigest(),
                "kv_cache_size_bytes": len(contents[state_file]),
            },
            "target_fingerprint_mismatches": compatibility_mismatches,
            "resume_checkpoint": {
                "transcript_event_ordinal": 2,
                "prompt_token_count": prompt_token_count,
                "resume_point": "after_completed_assistant_turn",
                "sampler": SAMPLER,
                "seeded_fact": "FENNEC-7314",
            },
            "source_device": device_metadata,
            "first_response": first_response,
            "uninterrupted_followup_response": control_answer,
            "restored_followup_response": restored_answer,
            "checks": checks,
            "passed": all(checks.values()),
            "limitations": [
                "Exactness applies only to the matching MLX-LM stack and checkpoint fingerprints recorded in the bundle.",
                "This proof uses deterministic greedy decoding, so rng_state is explicitly null.",
                "The KV cache covers model prefix state; the transcript and sampler metadata are packaged beside it.",
                "It does not restore an OS process, harness permissions, open sockets, pending network calls or background-agent process memory.",
            ],
        }
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["passed"] else 1
    except (OSError, RuntimeError, ValueError, KeyError, URLError) as exc:
        print(f"MLX-LM cache proof failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
