"""Experimental direct KV transfer between shape-compatible MLX checkpoints.

This copies tensors, not their meaning. Different weights are permitted only with
explicit opt-in; no learned representation translation or exactness is claimed.
MLX is optional and imported only by operations which actually use it.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import re
import tempfile
from pathlib import Path
from typing import Any

from ctxbridge.bundle import create_event_bundle, read_bundle

DESCRIPTOR = "runtime/experimental-mlx-cache.json"
CACHE_FILE = "runtime/model-state/experimental-mlx-cache.safetensors"
SCHEMA = "unai.experimental-mlx-cache/v1"
SUPPORTED_ARCHITECTURES = {"qwen2", "llama"}


def _digest(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def _mlx():
    try:
        import mlx.core as mx
        from mlx_lm.models.cache import load_prompt_cache, make_prompt_cache, save_prompt_cache
        from mlx.utils import tree_flatten
    except ImportError as exc:
        raise ValueError("Install MLX support with: python -m pip install -r poc/qwen_cross_model/requirements.txt") from exc
    return mx, load_prompt_cache, make_prompt_cache, save_prompt_cache, tree_flatten


def load_stack(model_id: str, revision: str | None = None):
    _mlx()
    from mlx_lm import load
    return load(model_id, revision=revision, return_config=True)


def validate_messages(messages: Any) -> list[dict[str, str]]:
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a nonempty JSON array")
    for message in messages:
        if (not isinstance(message, dict) or set(message) != {"role", "content"}
                or message["role"] not in {"system", "user", "assistant"}
                or not isinstance(message["content"], str)):
            raise ValueError("Only text messages with exactly role and content are supported")
    return messages


def _tokens(tokenizer: Any, messages: list[dict[str, str]], generation: bool) -> list[int]:
    return list(tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=generation))


def model_signature(model: Any, tokenizer: Any, config: dict) -> dict:
    mx, _, _, _, flatten = _mlx()
    architecture = config.get("model_type")
    if architecture not in SUPPORTED_ARCHITECTURES:
        raise ValueError("Experimental cache transfer currently supports dense qwen2 and llama models only")
    # Fail closed on architecture options, while ignoring identity and weight
    # serialization metadata. Equal tensor shapes alone miss RoPE differences.
    ignored = {"_name_or_path", "architectures", "transformers_version", "torch_dtype", "dtype",
               "quantization", "quantization_config", "auto_map", "tokenizer_class", "_commit_hash"}
    layout = {key: value for key, value in config.items() if key not in ignored}
    parameters = sorted(flatten(model.parameters()))
    if not parameters:
        raise ValueError("The model has no parameters")
    shapes = [[name, list(array.shape), str(array.dtype)] for name, array in parameters]
    weights = hashlib.sha256()
    for name, array in parameters:
        mx.eval(array)
        weights.update(json.dumps([name, list(array.shape), str(array.dtype)]).encode())
        # memoryview avoids a NumPy dependency and handles bfloat16 via raw bytes.
        weights.update(memoryview(array.view(mx.uint8)).tobytes())
    backend = getattr(tokenizer, "backend_tokenizer", None)
    tokenizer_state = json.loads(backend.to_str()) if backend is not None else tokenizer.get_vocab()
    return {
        "architecture": architecture,
        "config": layout,
        "parameter_shapes": shapes,
        "stored_parameter_elements": sum(array.size for _, array in parameters),
        "checkpoint_sha256": weights.hexdigest(),
        "tokenizer_sha256": _digest(tokenizer_state),
        "chat_template_sha256": _digest(tokenizer.chat_template),
        "runtime": "mlx-lm",
        "mlx_lm_version": importlib.metadata.version("mlx-lm"),
        "mlx_version": importlib.metadata.version("mlx"),
    }


def compatibility_mismatches(source: dict, target: dict) -> list[str]:
    fields = ("architecture", "config", "parameter_shapes", "stored_parameter_elements",
              "tokenizer_sha256", "chat_template_sha256", "runtime", "mlx_lm_version", "mlx_version")
    return [key for key in fields if key not in source or key not in target or source[key] != target[key]]


def cache_layout(cache: list, signature: dict, expected_tokens: int) -> list[dict]:
    config = signature["config"]
    layers = config.get("num_hidden_layers")
    heads = config.get("num_key_value_heads", config.get("num_attention_heads"))
    query_heads = config.get("num_attention_heads")
    hidden = config.get("hidden_size")
    if not all(isinstance(value, int) and value > 0 for value in (layers, heads, query_heads, hidden)):
        raise ValueError("Missing model layer/head dimensions")
    dimension = config.get("head_dim") or hidden // query_heads
    if len(cache) != layers:
        raise ValueError("Cache layer count does not match model")
    result = []
    for index, layer in enumerate(cache):
        if type(layer).__name__ != "KVCache":
            raise ValueError("Only ordinary, unquantized, non-rotating MLX KVCache layers are supported")
        keys, values = layer.keys_and_values()
        expected_shape = [1, heads, expected_tokens, dimension]
        if (layer.offset != expected_tokens or list(keys.shape) != expected_shape
                or list(values.shape) != expected_shape or keys.dtype != values.dtype):
            raise ValueError(f"Cache layer {index} has incompatible shape, dtype or token offset")
        result.append({"class": "KVCache", "key_shape": list(keys.shape),
                       "value_shape": list(values.shape), "dtype": str(keys.dtype), "offset": layer.offset})
    return result


class MeasuredModel:
    """Records actual forward input lengths and pre-forward cache offsets."""
    def __init__(self, model: Any):
        self.model = model
        self.calls: list[dict] = []

    def __call__(self, tokens, cache=None):
        # Record call metadata, not a claim about attention or answer correctness.
        self.calls.append({"input_tokens": int(tokens.shape[-1]),
                           "cache_offsets_before": [int(c.offset) for c in cache] if cache else []})
        return self.model(tokens, cache=cache)


def _forward(model, tokens: list[int], cache: list):
    mx, *_ = _mlx()
    # MLX reads the supplied cache and appends this call's per-layer K/V vectors.
    logits = model(mx.array([tokens]), cache=cache)
    mx.eval(logits)
    return logits[:, -1, :].astype(mx.float32)


def _prefill(model, tokens: list[int], cache: list):
    """Bound intermediate activation/logit memory for long text prefixes."""
    for start in range(0, len(tokens), 512):
        logits = _forward(model, tokens[start:start + 512], cache)
    return logits


def export_cache(model, tokenizer, config: dict, messages: list[dict[str, str]],
                 destination: Path, *, model_id: str = "loaded-model") -> dict:
    """Prefill recorded text with the source model, then export real cache bytes."""
    messages = validate_messages(messages)
    mx, _, make_cache, save_cache, _ = _mlx()
    signature = model_signature(model, tokenizer, config)
    prefix = _tokens(tokenizer, messages, False)
    if not prefix:
        raise ValueError("The rendered prefix is empty")
    cache = make_cache(model)
    measured = MeasuredModel(model)
    # Bound activation memory while producing the exact same prefix cache.
    _prefill(measured, prefix, cache)
    return _save_cache_bundle(tokenizer, messages, destination, model_id, signature,
                              prefix, cache, measured.calls, "recomputed_from_messages")


def _save_cache_bundle(tokenizer, messages, destination, model_id, signature,
                       prefix, cache, calls, origin):
    """Serialize an already populated cache; this function never calls a model."""
    mx, _, _, save_cache, _ = _mlx()
    # Force lazy cache computations to finish before reading the tensor bytes.
    mx.eval([layer.state for layer in cache])
    layout = cache_layout(cache, signature, len(prefix))
    with tempfile.TemporaryDirectory(prefix="unai-export-") as directory:
        path = Path(directory) / "cache.safetensors"
        # Serialize the supplied cache object, rather than allocating/re-prefilling it.
        save_cache(str(path), cache)
        raw_cache = path.read_bytes()
    descriptor = {"schema": SCHEMA, "model_id": model_id, "signature": signature,
                  "cache_file": CACHE_FILE, "cache_sha256": hashlib.sha256(raw_cache).hexdigest(),
                  "prefix_token_ids": prefix, "messages": messages, "layers": layout,
                  "fidelity": "experimental_cross_model", "exact_continuation": False,
                  "source_forward_calls": calls, "cache_origin": origin}
    events = [{"ordinal": index, "kind": "message", "role": item["role"],
               "parts": [{"type": "text", "text": item["content"]}]}
              for index, item in enumerate(messages, 1)]
    create_event_bundle(
        destination, source={"harness": "mlx-lm", "model": model_id}, events=events,
        source_records=json.dumps(messages, ensure_ascii=False).encode(),
        source_record_file="source/mlx-messages.json",
        extra_files={DESCRIPTOR: json.dumps(descriptor, ensure_ascii=False).encode(), CACHE_FILE: raw_cache},
        fidelity_note="Experimental direct KV tensor transfer; shape compatibility does not establish semantic compatibility.",
    )
    return {"bundle": str(destination.resolve()), "model": model_id, "prefix_tokens": len(prefix),
            "cache_bytes": len(raw_cache), "checkpoint_sha256": signature["checkpoint_sha256"],
            "cache_origin": origin, "fidelity": "bridge", "exact_continuation": False}


def generate_and_export_cache(model, tokenizer, config: dict, messages: list[dict[str, str]],
                              destination: Path, *, model_id: str = "loaded-model",
                              max_tokens: int = 24):
    """Generate a source reply and export that same live cache without prefix replay.

    Complete only the unprocessed tail (last reply token, if needed, and chat
    turn-closing tokens). Refuse templates/tokenizations that would require
    changing already processed tokens; never fall back to recomputing history.
    """
    messages = validate_messages(messages)
    if messages[-1]["role"] != "user":
        raise ValueError("Live source generation must end with a user message")
    if max_tokens < 1:
        raise ValueError("max_tokens must be positive")
    mx, _, make_cache, _, _ = _mlx()
    signature = model_signature(model, tokenizer, config)
    prompt = _tokens(tokenizer, messages, True)
    if not prompt:
        raise ValueError("The rendered prompt is empty")
    # This one cache is retained through prompt processing, generation and export.
    cache = make_cache(model)
    measured = MeasuredModel(model)
    logits = _prefill(measured, prompt, cache)
    processed = list(prompt)
    generated = []
    eos = set(getattr(tokenizer, "eos_token_ids", []) or [])
    if getattr(tokenizer, "eos_token_id", None) is not None:
        eos.add(tokenizer.eos_token_id)
    finish_reason = "length"
    for _ in range(max_tokens):
        token = int(mx.argmax(logits, axis=-1).item())
        if token in eos:
            finish_reason = "eos"
            break
        generated.append(token)
        if len(generated) < max_tokens:
            # Advance the existing cache with each generated reply token.
            logits = _forward(measured, [token], cache)
            processed.append(token)
    response = tokenizer.decode(generated)
    completed = messages + [{"role": "assistant", "content": response}]
    prefix = _tokens(tokenizer, completed, False)
    # Stored token IDs must describe the live cache exactly at the turn boundary.
    if prefix[:len(processed)] != processed:
        raise ValueError("Cannot export live cache: completed chat changes already processed tokens")
    # A length-limited generation may not have forwarded its final reply token;
    # EOS stopping also leaves the template's end-of-turn/newline tokens pending.
    tail = prefix[len(processed):]
    context_limit = config.get("max_position_embeddings")
    if context_limit is not None and len(prefix) > context_limit:
        raise ValueError("Completed source turn exceeds the model context limit")
    if tail:
        _prefill(measured, tail, cache)
    generation = {"response": response, "generated_token_ids": generated,
                  "prompt_tokens": len(prompt), "forward_calls": measured.calls,
                  "finish_reason": finish_reason, "cache_completion_token_ids": tail,
                  "source_prefix_replayed": False}
    exported = _save_cache_bundle(tokenizer, completed, destination, model_id, signature,
                                  prefix, cache, measured.calls, "live_generation")
    return generation, exported


def read_cache_bundle(path: Path):
    manifest, files = read_bundle(path.expanduser())
    if DESCRIPTOR not in files:
        raise ValueError("No experimental MLX cache found; first run the Qwen cross-model experiment exporter")
    descriptor = json.loads(files[DESCRIPTOR])
    if (not isinstance(descriptor, dict) or descriptor.get("schema") != SCHEMA
            or descriptor.get("cache_file") != CACHE_FILE):
        raise ValueError("Unsupported experimental cache descriptor")
    if (not isinstance(descriptor.get("signature"), dict)
            or not isinstance(descriptor.get("layers"), list)):
        raise ValueError("Missing cache signature or layer layout")
    if not re.fullmatch(r"[0-9a-f]{64}", str(descriptor["signature"].get("checkpoint_sha256", ""))):
        raise ValueError("Missing source checkpoint fingerprint")
    raw = files.get(CACHE_FILE)
    if raw is None or hashlib.sha256(raw).hexdigest() != descriptor.get("cache_sha256"):
        raise ValueError("Missing or corrupt experimental cache")
    validate_messages(descriptor.get("messages"))
    prefix = descriptor.get("prefix_token_ids")
    if not isinstance(prefix, list) or not prefix or any(type(token) is not int or token < 0 for token in prefix):
        raise ValueError("Invalid prefix token IDs")
    return manifest, descriptor, raw


def import_cache(model, tokenizer, config: dict, bundle: Path, question: str, *,
                 model_id: str = "loaded-model", allow_different_weights: bool = False,
                 max_tokens: int = 64, verify: bool = False) -> dict:
    """Run target with imported prefix KV; optional controls never replace that path."""
    if max_tokens < 1:
        raise ValueError("max_tokens must be positive")
    mx, load_cache, make_cache, _, _ = _mlx()
    manifest, descriptor, raw_cache = read_cache_bundle(bundle)
    target = model_signature(model, tokenizer, config)
    source = descriptor["signature"]
    mismatches = compatibility_mismatches(source, target)
    if mismatches:
        raise ValueError("Incompatible cache/model: " + ", ".join(mismatches))
    different_weights = source["checkpoint_sha256"] != target["checkpoint_sha256"]
    if different_weights and not allow_different_weights:
        raise ValueError("Checkpoint weights differ. Pass allow_different_weights=True for experimental direct transfer; quality is not guaranteed.")
    prefix = descriptor["prefix_token_ids"]
    if _tokens(tokenizer, descriptor["messages"], False) != prefix:
        raise ValueError("Recorded prefix does not match target tokenization")
    full = _tokens(tokenizer, descriptor["messages"] + [{"role": "user", "content": question}], True)
    if full[:len(prefix)] != prefix or len(full) <= len(prefix):
        raise ValueError("Target chat template does not preserve the cached prefix")
    suffix = full[len(prefix):]
    with tempfile.TemporaryDirectory(prefix="unai-import-") as directory:
        path = Path(directory) / "cache.safetensors"
        path.write_bytes(raw_cache)
        cache = load_cache(str(path))
    layout = cache_layout(cache, target, len(prefix))
    if layout != descriptor.get("layers"):
        raise ValueError("Restored cache layout differs from exported descriptor")
    measured = MeasuredModel(model)
    logits = _prefill(measured, suffix, cache)
    first_logits = logits
    generated = []
    eos = set(getattr(tokenizer, "eos_token_ids", []) or [])
    if getattr(tokenizer, "eos_token_id", None) is not None:
        eos.add(tokenizer.eos_token_id)
    for _ in range(max_tokens):
        token = int(mx.argmax(logits, axis=-1).item())
        if token in eos:
            break
        generated.append(token)
        if len(generated) < max_tokens:
            logits = _forward(measured, [token], cache)
    report = {
        "schema": "unai.experimental-mlx-transfer-report/v1", "bundle_id": manifest["bundle_id"],
        "source_model": descriptor["model_id"], "target_model": model_id,
        "source_checkpoint_sha256": source["checkpoint_sha256"],
        "target_checkpoint_sha256": target["checkpoint_sha256"],
        "different_weights": different_weights, "compatibility_mismatches": mismatches,
        "mode": "experimental_cross_model" if different_weights else "same_checkpoint_cache_reuse",
        "exact_continuation": False, "prefix_tokens": len(prefix), "suffix_tokens": len(suffix),
        "restored_cache_layers": layout, "target_forward_calls": measured.calls,
        "prefix_replayed_in_transfer": False, "generated_token_ids": generated,
        "response": tokenizer.decode(generated),
        "limitations": ["Direct tensor reuse is not learned KV translation; matching shapes do not guarantee useful responses.",
                        "Forward traces establish cache injection and prefix processing avoided, not semantic equivalence."],
    }
    if verify:
        native_model = MeasuredModel(model)
        native = _prefill(native_model, full, make_cache(model))
        empty_model = MeasuredModel(model)
        empty = _prefill(empty_model, suffix, make_cache(model))
        def comparison(other):
            delta = mx.abs(first_logits - other)
            return {"argmax_matches": bool((mx.argmax(first_logits) == mx.argmax(other)).item()),
                    "max_absolute_logit_difference": float(mx.max(delta).item()),
                    "mean_absolute_logit_difference": float(mx.mean(delta).item())}
        report["controls"] = {
            "target_native_full_context": comparison(native), "empty_cache_suffix_only": comparison(empty),
            "native_forward_calls": native_model.calls, "empty_forward_calls": empty_model.calls,
            "semantic_equivalence_proven": False,
        }
    return report
