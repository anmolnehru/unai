"""CPU checks for cache-axis alignment, mapping orientation and state preservation."""
import unittest
import numpy as np
from poc.qwen_general_to_coder.translator.runtime import generation_budget, transform_cache


class Cache:
    def __init__(self, k, v):
        self.k, self.v, self.offset = k, v, k.shape[2]

    def keys_and_values(self):
        return self.k, self.v

    @property
    def state(self):
        return self.k, self.v, self.offset

    @state.setter
    def state(self, state):
        self.k, self.v, self.offset = state


class RuntimeTests(unittest.TestCase):
    def test_demo_budget_reserves_cached_prefix_and_followup_positions(self):
        signature = {'config': {'max_position_embeddings': 32768}}
        self.assertEqual(generation_budget(signature, 74 + 14, None), 32680)
        self.assertEqual(generation_budget(signature, 74 + 14, 64), 64)
        for used in (32768, 32769):
            with self.assertRaises(ValueError):
                generation_budget(signature, used, None)

    def test_independent_layer_kind_head_maps_and_offsets(self):
        rng = np.random.default_rng(42)
        original = [tuple(rng.normal(size=(1, 2, 7, 4)).astype(np.float32) for _ in range(2)) for _ in range(3)]
        caches = [Cache(*arrays) for arrays in original]
        weights = rng.normal(size=(3, 2, 2, 4, 4)).astype(np.float32)
        bias = rng.normal(size=(3, 2, 2, 4)).astype(np.float32)
        transform_cache(caches, weights, bias, np)
        for layer, cache in enumerate(caches):
            self.assertEqual(cache.offset, 7)
            for kind, actual in enumerate(cache.keys_and_values()):
                for head in range(2):
                    expected = original[layer][kind][0, head] @ weights[layer, kind, head] + bias[layer, kind, head]
                    np.testing.assert_allclose(actual[0, head], expected, atol=1e-6)

    def test_identity_map_preserves_cache_exactly(self):
        rng = np.random.default_rng(3)
        arrays = [rng.normal(size=(1, 2, 8, 4)).astype(np.float16) for _ in range(2)]
        cache = Cache(*arrays)
        weights = np.broadcast_to(np.eye(4, dtype=np.float32), (1, 2, 2, 4, 4))
        transform_cache([cache], weights, np.zeros((1, 2, 2, 4), dtype=np.float32), np)
        for actual, expected in zip(cache.keys_and_values(), arrays):
            np.testing.assert_array_equal(actual, expected)
            self.assertEqual(actual.dtype, expected.dtype)

    def test_rejects_cache_head_mismatch(self):
        cache = Cache(np.ones((1, 3, 8, 4)), np.ones((1, 3, 8, 4)))
        with self.assertRaises(ValueError):
            transform_cache([cache], np.ones((1, 2, 2, 4, 4)), np.ones((1, 2, 2, 4)), np)


if __name__ == '__main__':
    unittest.main()
