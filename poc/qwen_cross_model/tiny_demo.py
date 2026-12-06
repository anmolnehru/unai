#!/usr/bin/env python3
"""Offline numerical proof using two tiny untrained Qwen2 models, not a quality benchmark."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from poc.qwen_cross_model.cache import export_cache, import_cache, load_stack


def create_tiny_checkpoints(directory: Path) -> None:
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_lm.models.qwen2 import Model, ModelArgs
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders
    from transformers import PreTrainedTokenizerFast

    # Shared byte-level tokenizer and template; independent random model weights.
    vocabulary = {character: index for index, character in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    vocabulary["<eos>"] = len(vocabulary)
    backend = Tokenizer(models.BPE(vocab=vocabulary, merges=[]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<eos>")
    tokenizer.chat_template = (
        "{% for m in messages %}{{ m['role'] + ': ' + m['content'] + '\\n' }}{% endfor %}"
        "{% if add_generation_prompt %}{{ 'assistant: ' }}{% endif %}"
    )
    config = {
        "model_type": "qwen2", "hidden_size": 32, "num_hidden_layers": 2,
        "intermediate_size": 64, "num_attention_heads": 4,
        "num_key_value_heads": 2, "vocab_size": len(vocabulary), "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0, "tie_word_embeddings": True,
        "eos_token_id": vocabulary["<eos>"],
    }
    for name, seed in (("source", 41), ("target", 42)):
        path = directory / name
        path.mkdir(parents=True, exist_ok=True)
        mx.random.seed(seed)
        model = Model(ModelArgs.from_dict(config))
        mx.eval(model.parameters())
        mx.save_safetensors(str(path / "model.safetensors"), dict(tree_flatten(model.parameters())))
        (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
        tokenizer.save_pretrained(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True, help="Directory for tiny checkpoints, bundle and report")
    args = parser.parse_args()
    directory = args.out_dir.expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    create_tiny_checkpoints(directory)
    messages = [{"role": "user", "content": "Remember FENNEC-7314."},
                {"role": "assistant", "content": "READY"}]
    (directory / "messages.json").write_text(json.dumps(messages), encoding="utf-8")
    source, tokenizer, config = load_stack(str(directory / "source"))
    bundle = directory / "tiny-cache.ctxb"
    export_cache(source, tokenizer, config, messages, bundle, model_id="tiny-random-source")
    target, target_tokenizer, target_config = load_stack(str(directory / "target"))
    report = import_cache(target, target_tokenizer, target_config, bundle, "Which token?",
                          model_id="tiny-random-target", allow_different_weights=True,
                          max_tokens=4, verify=True)
    report["experiment"] = "Two independently initialized, untrained, same-shape Qwen2 models; no semantic quality claim."
    # Same-checkpoint positive control distinguishes serialization errors from
    # cross-weight representation differences.
    same = import_cache(source, tokenizer, config, bundle, "Which token?", max_tokens=1, verify=True)
    report["same_checkpoint_control"] = same["controls"]["target_native_full_context"]
    report["checks"] = {
        "different_weights": report["different_weights"],
        "prefix_not_replayed": report["target_forward_calls"][0]["input_tokens"] == report["suffix_tokens"],
        "nonempty_cache_injected": all(offset == report["prefix_tokens"] for offset in report["target_forward_calls"][0]["cache_offsets_before"]),
        "same_checkpoint_matches_native_logits": report["same_checkpoint_control"]["max_absolute_logit_difference"] < 1e-4,
        "cross_model_not_labeled_exact": report["exact_continuation"] is False,
    }
    report["passed"] = all(report["checks"].values())
    serialized = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    (directory / "report.json").write_text(serialized, encoding="utf-8")
    print(serialized, end="")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
