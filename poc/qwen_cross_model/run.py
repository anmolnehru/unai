#!/usr/bin/env python3
"""Recall experiment: trained Qwen2.5 base KV -> trained Instruct weights.

See README.md in this directory for the protocol and explicit normalization rules.
This does not train a translator or modify checkpoint files.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import platform
import secrets
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from poc.qwen_cross_model.cache import (
    MeasuredModel, _forward, _prefill, _tokens, compatibility_mismatches,
    export_cache, import_cache, load_stack, model_signature,
)

MODELS = {
    "source": {"model_id": "mlx-community/Qwen2.5-0.5B-4bit",
               "revision": "8b4323d7cf06a376179d6eb5358ed1c66902529a"},
    "target": {"model_id": "mlx-community/Qwen2.5-0.5B-Instruct-4bit",
               "revision": "a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3"},
}
SYSTEM = "You are a helpful assistant. Use the conversation history as the source of truth."
QUESTION = "What is the exact project handoff token from the previous turn? Reply with just the token."


def normalized_config(config: dict) -> tuple[dict, dict]:
    """Remove only known non-computational differences for this specific pair."""
    if config.get("model_type") != "qwen2" or config.get("use_sliding_window") is not False:
        raise ValueError("Normalization is restricted to Qwen2 with sliding-window attention disabled")
    if config.get("use_mrope", False) is not False:
        raise ValueError("Cannot normalize an active multimodal RoPE configuration")
    normalized = copy.deepcopy(config)
    changes = {}
    for key in ("eos_token_id", "max_window_layers", "use_mrope"):
        changes[key] = {"original": normalized.pop(key, None), "comparison": "omitted"}
    return normalized, changes


def generate_condition(model, tokenizer, messages, max_tokens=48):
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache
    measured = MeasuredModel(model)
    prompt = _tokens(tokenizer, messages, True)
    cache = make_prompt_cache(model)
    logits = _prefill(measured, prompt, cache)
    result = []
    for _ in range(max_tokens):
        token = int(mx.argmax(logits, axis=-1).item())
        if token in tokenizer.eos_token_ids:
            break
        result.append(token)
        if len(result) < max_tokens:
            logits = _forward(measured, [token], cache)
    return {"response": tokenizer.decode(result), "generated_token_ids": result,
            "prompt_tokens": len(prompt), "forward_calls": measured.calls}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "results/trained")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--download", action="store_true", help="Download the pinned checkpoints into model-dir")
    args = parser.parse_args()
    if not 1 <= args.trials <= 20:
        parser.error("trials must be between 1 and 20")
    out = args.out_dir.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.download:
        from huggingface_hub import snapshot_download
        for role, item in MODELS.items():
            snapshot_download(item["model_id"], revision=item["revision"],
                              local_dir=args.model_dir / role,
                              allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"], max_workers=2)
    import mlx.core as mx
    source, st, sc = load_stack(str(args.model_dir / "source"))
    target, tt, tc = load_stack(str(args.model_dir / "target"))
    original_source_template = st.chat_template
    original_target_template = tt.chat_template
    source_original_stops = sorted(st.eos_token_ids)
    target_original_stops = sorted(tt.eos_token_ids)
    raw_source = model_signature(source, st, sc)
    raw_target = model_signature(target, tt, tc)
    # Make formatting an explicit experimental constant, not a model difference.
    st.chat_template = tt.chat_template
    # The base model's native EOS is endoftext; also stop at ChatML turn end.
    st.add_eos_token("<|im_end|>")
    sn, source_changes = normalized_config(sc)
    tn, target_changes = normalized_config(tc)
    source_signature = model_signature(source, st, sn)
    target_signature = model_signature(target, tt, tn)
    mismatches = compatibility_mismatches(source_signature, target_signature)
    if mismatches:
        raise ValueError("Remaining incompatibilities after documented normalization: " + ", ".join(mismatches))
    if source_signature["checkpoint_sha256"] == target_signature["checkpoint_sha256"]:
        raise ValueError("Experiment requires different trained checkpoint weights")
    report = {
        "schema": "unai.trained-qwen-kv-recall/v1",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "models": MODELS, "hardware": {"system": platform.system(), "machine": platform.machine(),
                                         "mlx_default_device": str(mx.default_device())},
        "normalization": {
            "original_compatibility_mismatches": compatibility_mismatches(raw_source, raw_target),
            "source_config": source_changes, "target_config": target_changes,
            "source_config_original": sc, "target_config_original": tc,
            "effective_source_config": sn, "effective_target_config": tn,
            "source_template_original": original_source_template,
            "target_template_original": original_target_template,
            "shared_template": tt.chat_template,
            "source_original_stop_ids": source_original_stops,
            "source_effective_stop_ids": sorted(st.eos_token_ids),
            "target_original_stop_ids": target_original_stops,
            "target_effective_stop_ids": sorted(tt.eos_token_ids),
            "checkpoint_files_modified": False,
        },
        "source_signature": source_signature, "target_signature": target_signature,
        "question": QUESTION, "decoding": {"strategy": "greedy", "max_tokens": 48},
        "trials": [],
        "limitations": [f"{args.trials} short synthetic recall trials are not a benchmark of general semantic equivalence.",
                        "The two trained checkpoints share model ancestry; this is not a Qwen-to-Llama test.",
                        "The export helper recomputes the source cache from the recorded source conversation.",
                        "No learned cache translation is used; weights and model files are unchanged."],
    }
    # Persist metadata early so a failed run remains understandable.
    report_path = out / "report.json"
    def save():
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    save()
    for index in range(args.trials):
        fact = "KESTREL-" + secrets.token_hex(4).upper()
        messages = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": f"The exact project handoff token is {fact}. Reply only with READY."}]
        source_reply = generate_condition(source, st, messages, max_tokens=24)
        messages.append({"role": "assistant", "content": source_reply["response"]})
        trial_dir = out / f"trial-{index + 1}"
        trial_dir.mkdir(exist_ok=True)
        (trial_dir / "messages.json").write_text(json.dumps(messages, indent=2) + "\n")
        bundle = trial_dir / "source-cache.ctxb"
        exported = export_cache(source, st, sn, messages, bundle, model_id=MODELS["source"]["model_id"])
        transfer = import_cache(target, tt, tn, bundle, QUESTION, model_id=MODELS["target"]["model_id"],
                                allow_different_weights=True, max_tokens=48, verify=True)
        same = import_cache(source, st, sn, bundle, QUESTION, max_tokens=48, verify=True)
        full_messages = messages + [{"role": "user", "content": QUESTION}]
        native = generate_condition(target, tt, full_messages)
        no_context = generate_condition(target, tt, [{"role": "system", "content": SYSTEM},
                                                     {"role": "user", "content": QUESTION}])
        source_native = generate_condition(source, st, full_messages)
        prefix_tokens = _tokens(st, messages, False)
        assert prefix_tokens == _tokens(tt, messages, False)
        for name, condition in (("transfer", transfer), ("same-checkpoint", same),
                                ("target-full-context", native), ("target-no-context", no_context),
                                ("source-full-context", source_native)):
            condition["recalls_fact"] = fact.casefold() in condition["response"].casefold()
            (trial_dir / f"{name}.json").write_text(json.dumps(condition, indent=2, ensure_ascii=False) + "\n")
        trial = {
            "trial": index + 1, "fact": fact, "messages": messages,
            "bundle_sha256": hashlib.sha256(bundle.read_bytes()).hexdigest(),
            "export": exported, "prefix_token_ids": prefix_tokens,
            "target_only_suffix_processed": transfer["target_forward_calls"][0]["input_tokens"] == transfer["suffix_tokens"],
            "restored_nonempty_cache": all(offset == len(prefix_tokens) for offset in transfer["target_forward_calls"][0]["cache_offsets_before"]),
            "responses": {"cross_model_cache": transfer["response"], "same_checkpoint_cache": same["response"],
                          "target_full_context": native["response"], "target_no_context": no_context["response"],
                          "source_full_context": source_native["response"]},
            "recall": {"cross_model_cache": transfer["recalls_fact"], "same_checkpoint_cache": same["recalls_fact"],
                       "target_full_context": native["recalls_fact"], "target_no_context": no_context["recalls_fact"],
                       "source_full_context": source_native["recalls_fact"]},
            "same_checkpoint_logits": same["controls"]["target_native_full_context"],
            "cross_model_logits": transfer["controls"]["target_native_full_context"],
            "same_checkpoint_generated_tokens_match_native": same["generated_token_ids"] == source_native["generated_token_ids"],
        }
        report["trials"].append(trial)
        save()
        print(json.dumps({"trial": index + 1, "fact": fact, "responses": trial["responses"], "recall": trial["recall"]}), flush=True)
    report["summary"] = {key: sum(trial["recall"][key] for trial in report["trials"])
                         for key in report["trials"][0]["recall"]}
    report["trial_count"] = args.trials
    report["completed_at"] = datetime.now(timezone.utc).isoformat()
    save()
    print(json.dumps({"summary": report["summary"], "trials": args.trials, "report": str(report_path)}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
