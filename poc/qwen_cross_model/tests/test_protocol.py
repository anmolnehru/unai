"""Keep the trained experiment's compatibility exception narrow."""
import copy
import unittest

from poc.qwen_cross_model.run import normalized_config


class TrainedQwenProtocolTests(unittest.TestCase):
    def test_only_documented_inactive_fields_are_omitted(self):
        original = {"model_type": "qwen2", "use_sliding_window": False,
                    "max_window_layers": 24, "use_mrope": False, "eos_token_id": 151643,
                    "rope_theta": 1000000.0, "num_key_value_heads": 2,
                    "quantization": {"bits": 4, "group_size": 64}}
        before = copy.deepcopy(original)
        normalized, changes = normalized_config(original)
        self.assertEqual(original, before)
        self.assertEqual(set(changes), {"eos_token_id", "max_window_layers", "use_mrope"})
        self.assertEqual(normalized, {key: value for key, value in original.items() if key not in changes})
        normalized["quantization"]["bits"] = 8
        self.assertEqual(original["quantization"]["bits"], 4)

    def test_active_sliding_window_is_rejected(self):
        with self.assertRaises(ValueError):
            normalized_config({"model_type": "qwen2", "use_sliding_window": True})

    def test_active_multimodal_rope_is_rejected(self):
        with self.assertRaises(ValueError):
            normalized_config({"model_type": "qwen2", "use_sliding_window": False, "use_mrope": True})

    def test_other_architectures_are_rejected(self):
        with self.assertRaises(ValueError):
            normalized_config({"model_type": "llama", "use_sliding_window": False})
