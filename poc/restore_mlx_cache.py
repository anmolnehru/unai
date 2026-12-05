#!/usr/bin/env python3
"""Restore an MLX-LM cache bundle onto a selected CPU or GPU in a fresh process."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import URLError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ctxbridge.bundle import exact_state_mismatches, read_bundle, rehydration_mismatches  # noqa: E402
from run_mlx_exact_cache import render_user_turn, select_device, stack_fingerprints  # noqa: E402


DEFAULT_QUESTION = "What is the exact project handoff token from the previous turn? Reply with just the token."
EXPECTED_FACT = "FENNEC-7314"


def runtime_fingerprints() -> dict[str, str]:
    mlx_version = importlib.metadata.version("mlx")
    transformers_version = importlib.metadata.version("transformers")
    tokenizers_version = importlib.metadata.version("tokenizers")
    return {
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True, help="Exact-state .ctxb created by run_mlx_exact_cache.py")
    parser.add_argument("--device", choices=("cpu", "gpu"), default="gpu", help="Device to allocate the restored model and cache on")
    parser.add_argument("--question", default=DEFAULT_QUESTION, help="New user turn to send after restoring the cache")
    parser.add_argument("--report", type=Path, help="Optional JSON report path")
    args = parser.parse_args()

    try:
        from huggingface_hub import snapshot_download
        import mlx.core as mx
        from mlx_lm import generate, load
        from mlx_lm.models.cache import load_prompt_cache
        from mlx_lm.sample_utils import make_sampler
    except ImportError as exc:  # pragma: no cover - optional runtime
        print("MLX-LM is optional. Install it with: python -m pip install '.[mlx]'", file=sys.stderr)
        print(str(exc), file=sys.stderr)
        return 2

    try:
        bundle_path = args.bundle.expanduser().resolve()
        manifest, files = read_bundle(bundle_path)
        state = json.loads(files[manifest["runtime"]["model_state_file"]])
        source_stack = state["model_stack"]
        execution = state["execution_state"]
        model_id = str(source_stack["model_id"])
        revision = str(source_stack["revision"])

        device_metadata = select_device(mx, args.device)
        snapshot = Path(snapshot_download(model_id, revision=revision))
        if snapshot.name != revision:
            raise RuntimeError(f"Resolved model revision {snapshot.name} does not match bundle revision {revision}")
        model, tokenizer, model_config = load(model_id, revision=revision, return_config=True)
        target_stack, _ = stack_fingerprints(model_id, tokenizer, snapshot, device_metadata)
        target_stack.update(runtime_fingerprints())

        exact_mismatches = exact_state_mismatches(state, target_stack)
        portable_mismatches = rehydration_mismatches(state, target_stack)
        if portable_mismatches:
            raise RuntimeError("This bundle is incompatible with the selected target runtime: " + ", ".join(portable_mismatches))
        restore_mode = "exact" if not exact_mismatches else "rehydrated"

        cache_file = str(execution["kv_cache"])
        with tempfile.TemporaryDirectory(prefix="unai-mlx-restore-") as temporary:
            cache_path = Path(temporary) / "prompt-cache.safetensors"
            cache_path.write_bytes(files[cache_file])
            cache = load_prompt_cache(str(cache_path))
            sampler = execution["sampler"]
            response = generate(
                model, tokenizer, render_user_turn(tokenizer, args.question),
                verbose=False,
                prompt_cache=cache,
                sampler=make_sampler(temp=float(sampler.get("temperature", sampler.get("temp", 0.0)))),
                max_tokens=int(sampler.get("max_tokens", 64)),
            )

        checks = {
            "bundle_integrity_verified": True,
            "source_cache_present": cache_file in files,
            "model_runtime_and_cache_schema_compatible": not portable_mismatches,
            "target_device_selected": device_metadata["compute_device"] == args.device,
            "restored_model_recalled_seeded_fact": EXPECTED_FACT in response,
            "exact_label_requires_all_target_fingerprints": (
                (restore_mode == "exact" and not exact_mismatches)
                or (restore_mode == "rehydrated" and bool(exact_mismatches))
            ),
        }
        report = {
            "schema": "unai.mlx-device-rehydration/v1",
            "run_at": datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
            "bundle": {
                "path": str(bundle_path.relative_to(ROOT)) if bundle_path.is_relative_to(ROOT) else bundle_path.name,
                "bundle_id": manifest["bundle_id"],
                "source_fidelity": manifest["fidelity"]["mode"],
            },
            "model_stack": {
                "model_id": model_id,
                "revision": revision,
                "architecture": target_stack["architecture"],
                "checkpoint_sha256": target_stack["checkpoint_sha256"],
                "tokenizer_sha256": target_stack["tokenizer_sha256"],
                "chat_template_sha256": target_stack["chat_template_sha256"],
                "runtime": target_stack["runtime"],
                "runtime_version": target_stack["runtime_version"],
            },
            "source_device": execution.get("source_device") or {
                "compute_device": source_stack.get("compute_device"),
                "compute_backend": source_stack.get("compute_backend"),
                "hardware_fingerprint": source_stack.get("hardware_fingerprint"),
            },
            "target_device": device_metadata,
            "restore_mode": restore_mode,
            "exact_fingerprint_mismatches": exact_mismatches,
            "rehydration_mismatches": portable_mismatches,
            "response": response,
            "checks": checks,
            "passed": all(checks.values()),
            "limits": [
                "Rehydration allocates new MLX arrays on the selected device from the cache tensor values in the bundle; it does not dump or map raw GPU addresses.",
                "The model weights are loaded again from the pinned model revision; they are fingerprinted but are not embedded in this context bundle.",
                "Exact next-token equivalence is claimed only when the full runtime, hardware and compute-device fingerprints match. Rehydrated mode checks semantic continuation, not bitwise identity across devices.",
            ],
            "model_config": {key: model_config[key] for key in ("model_type", "hidden_size", "num_hidden_layers") if key in model_config},
        }
        report_path = args.report.expanduser() if args.report else bundle_path.with_name(bundle_path.stem + "-restore-report.json")
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["passed"] else 1
    except (OSError, RuntimeError, ValueError, KeyError, URLError) as exc:
        print(f"MLX-LM bundle restore failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
