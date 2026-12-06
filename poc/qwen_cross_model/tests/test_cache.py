"""Real tensor integration tests; optional MLX tests use tiny untrained models."""
from __future__ import annotations

import copy
import importlib.util
import tempfile
import unittest
from pathlib import Path

from ctxbridge.bundle import read_bundle
from poc.qwen_cross_model.cache import (
    compatibility_mismatches, export_cache, import_cache, validate_messages,
)


class CacheContractTests(unittest.TestCase):
    def test_missing_and_different_layout_fields_rejected(self):
        self.assertIn("config", compatibility_mismatches({}, {}))
        self.assertIn("tokenizer_sha256", compatibility_mismatches(
            {"tokenizer_sha256": "a"}, {"tokenizer_sha256": "b"}))

    def test_text_only_contract(self):
        with self.assertRaises(ValueError):
            validate_messages([{"role": "user", "content": [{"type": "image"}]}])
        with self.assertRaises(ValueError):
            validate_messages([{"role": "user", "content": "hello", "tool_calls": []}])



class ByteTokenizer:
    """Deterministic byte vocabulary for numerical tests, not a trained tokenizer."""
    chat_template = "byte-role-content-v1"
    eos_token_id = 0

    def get_vocab(self):
        return {chr(i): i for i in range(256)}

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False):
        text = "".join(f"{m['role']}: {m['content']}\n" for m in messages)
        if add_generation_prompt:
            text += "assistant: "
        return list(text.encode()) if tokenize else text

    def decode(self, tokens):
        return bytes(tokens).decode("utf-8", errors="replace")


@unittest.skipUnless(importlib.util.find_spec("mlx"), "optional MLX runtime not installed")
class MLXCacheTransferTests(unittest.TestCase):
    def setUp(self):
        import mlx.core as mx
        from mlx_lm.models.qwen2 import Model, ModelArgs
        self.mx = mx
        self.config = {
            "model_type": "qwen2", "hidden_size": 32, "num_hidden_layers": 2,
            "intermediate_size": 64, "num_attention_heads": 4,
            "num_key_value_heads": 2, "vocab_size": 256, "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0, "tie_word_embeddings": True,
        }
        mx.random.seed(41)
        self.source = Model(ModelArgs.from_dict(self.config))
        mx.eval(self.source.parameters())
        mx.random.seed(42)
        self.target = Model(ModelArgs.from_dict(self.config))
        mx.eval(self.target.parameters())
        self.tokenizer = ByteTokenizer()
        self.messages = [{"role": "user", "content": "Remember FENNEC-7314."},
                         {"role": "assistant", "content": "READY"}]
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.bundle = Path(self.temporary.name) / "test.ctxb"
        export_cache(self.source, self.tokenizer, self.config, self.messages,
                     self.bundle, model_id="tiny-source")

    def test_real_cache_transfer_to_different_weights_skips_prefix(self):
        report = import_cache(self.target, self.tokenizer, self.config, self.bundle,
                              "Which token?", model_id="tiny-target", allow_different_weights=True,
                              max_tokens=3, verify=True)
        self.assertTrue(report["different_weights"])
        self.assertEqual(report["mode"], "experimental_cross_model")
        self.assertFalse(report["exact_continuation"])
        self.assertNotEqual(report["source_checkpoint_sha256"], report["target_checkpoint_sha256"])
        prefix = report["prefix_tokens"]
        suffix = report["suffix_tokens"]
        self.assertEqual(report["target_forward_calls"][0],
                         {"input_tokens": suffix, "cache_offsets_before": [prefix, prefix]})
        self.assertEqual(report["controls"]["native_forward_calls"][0]["input_tokens"], prefix + suffix)
        self.assertEqual(report["controls"]["empty_forward_calls"][0]["cache_offsets_before"], [0, 0])
        self.assertGreater(report["controls"]["target_native_full_context"]["max_absolute_logit_difference"], 0)
        manifest, _ = read_bundle(self.bundle)
        self.assertEqual(manifest["fidelity"]["mode"], "bridge")
        self.assertFalse(manifest["runtime"]["exact_state_available"])

    def test_same_checkpoint_matches_native_logits(self):
        report = import_cache(self.source, self.tokenizer, self.config, self.bundle,
                              "Which token?", max_tokens=1, verify=True)
        self.assertFalse(report["different_weights"])
        self.assertLess(report["controls"]["target_native_full_context"]["max_absolute_logit_difference"], 1e-4)
        self.assertGreater(report["controls"]["empty_cache_suffix_only"]["max_absolute_logit_difference"], 0)

    def test_different_weights_require_explicit_opt_in(self):
        with self.assertRaisesRegex(ValueError, "weights differ"):
            import_cache(self.target, self.tokenizer, self.config, self.bundle, "Next")

    def test_different_rope_configuration_rejected_even_with_opt_in(self):
        config = dict(self.config, rope_theta=1000000.0)
        with self.assertRaisesRegex(ValueError, "config"):
            import_cache(self.target, self.tokenizer, config, self.bundle, "Next",
                         allow_different_weights=True)

    def test_different_dimensions_rejected_even_with_opt_in(self):
        config = dict(self.config, num_key_value_heads=1)
        with self.assertRaisesRegex(ValueError, "config"):
            import_cache(self.target, self.tokenizer, config, self.bundle, "Next",
                         allow_different_weights=True)

    def test_same_config_with_different_parameter_shapes_rejected(self):
        from mlx_lm.models.qwen2 import Model, ModelArgs
        model = Model(ModelArgs.from_dict(dict(self.config, hidden_size=64)))
        with self.assertRaisesRegex(ValueError, "parameter_shapes"):
            import_cache(model, self.tokenizer, self.config, self.bundle, "Next",
                         allow_different_weights=True)

    def test_prefix_mutating_template_rejected(self):
        class MutatingTokenizer(ByteTokenizer):
            def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False):
                tokens = super().apply_chat_template(messages, tokenize, add_generation_prompt)
                return [1] + tokens if add_generation_prompt else tokens
        with self.assertRaisesRegex(ValueError, "preserve the cached prefix"):
            import_cache(self.target, MutatingTokenizer(), self.config, self.bundle, "Next",
                         allow_different_weights=True)

    def test_nonpositive_generation_limit_rejected(self):
        with self.assertRaisesRegex(ValueError, "positive"):
            import_cache(self.target, self.tokenizer, self.config, self.bundle, "Next", max_tokens=0)

    def test_long_prefix_and_suffix_are_processed_in_chunks(self):
        messages = [{"role": "user", "content": "x" * 600}]
        export_cache(self.source, self.tokenizer, self.config, messages, self.bundle)
        report = import_cache(self.target, self.tokenizer, self.config, self.bundle,
                              "y" * 600, allow_different_weights=True, max_tokens=1, verify=True)
        calls = report["target_forward_calls"]
        self.assertGreater(len(calls), 1)
        self.assertEqual(sum(call["input_tokens"] for call in calls), report["suffix_tokens"])
        self.assertEqual(calls[0]["cache_offsets_before"], [report["prefix_tokens"]] * 2)
        self.assertTrue(all(call["input_tokens"] <= 512 for call in calls))

    def test_quantized_model_weights_with_ordinary_cache(self):
        import mlx.nn as nn
        nn.quantize(self.source, group_size=32, bits=4)
        nn.quantize(self.target, group_size=32, bits=4)
        export_cache(self.source, self.tokenizer, self.config, self.messages, self.bundle)
        report = import_cache(self.target, self.tokenizer, self.config, self.bundle,
                              "Next", allow_different_weights=True, max_tokens=1)
        self.assertTrue(report["different_weights"])
        self.assertTrue(all(layer["class"] == "KVCache" for layer in report["restored_cache_layers"]))

    def test_bfloat16_parameter_fingerprints(self):
        from poc.qwen_cross_model.cache import model_signature
        self.source.set_dtype(self.mx.bfloat16)
        signature = model_signature(self.source, self.tokenizer, self.config)
        self.assertEqual(len(signature["checkpoint_sha256"]), 64)

    def test_wrong_cache_offset_rejected(self):
        from poc.qwen_cross_model.cache import cache_layout, model_signature
        from mlx_lm.models.cache import make_prompt_cache
        cache = make_prompt_cache(self.source)
        self.source(self.mx.array([[1, 2]]), cache=cache)
        with self.assertRaisesRegex(ValueError, "offset"):
            cache_layout(cache, model_signature(self.source, self.tokenizer, self.config), 3)

    def test_tokenizer_and_template_mismatch_rejected(self):
        tokenizer = copy.copy(self.tokenizer)
        tokenizer.chat_template = "different"
        with self.assertRaisesRegex(ValueError, "chat_template"):
            import_cache(self.target, tokenizer, self.config, self.bundle, "Next",
                         allow_different_weights=True)


if __name__ == "__main__":
    unittest.main()
