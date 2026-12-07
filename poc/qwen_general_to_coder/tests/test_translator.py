"""CPU checks for ridge fitting, independent loss calculation, and data split."""
import unittest
import numpy as np
from poc.qwen_general_to_coder.translator.data import corpus, digest
from poc.qwen_general_to_coder.translator.regression import fit, metrics


def moments(x, y):
    return {'count': x.shape[1], 'sx': x.sum(axis=1), 'sy': y.sum(axis=1),
            'xx': x.swapaxes(-1, -2) @ x, 'xy': x.swapaxes(-1, -2) @ y,
            'yy': (y * y).sum(axis=(1, 2))}


class TranslatorTests(unittest.TestCase):
    def test_recovers_known_affine_mapping(self):
        rng = np.random.default_rng(93)
        x = rng.normal(size=(3, 200, 5))
        w = rng.normal(size=(3, 5, 5))
        b = rng.normal(size=(3, 5))
        y = x @ w + b[:, None, :]
        actual_w, actual_b = fit(moments(x, y), 1e-10)
        np.testing.assert_allclose(actual_w, w, atol=1e-8)
        np.testing.assert_allclose(actual_b, b, atol=1e-8)

    def test_moment_loss_matches_explicit_residual(self):
        rng = np.random.default_rng(71)
        x, y = rng.normal(size=(2, 40, 4)), rng.normal(size=(2, 40, 4))
        w, b = rng.normal(size=(2, 4, 4)), rng.normal(size=(2, 4))
        stats = moments(x, y)
        expected = ((x @ w + b[:, None, :] - y)**2).mean(axis=(1, 2))
        np.testing.assert_allclose(metrics(stats, w, b)['per_map_mse'], expected)
        self.assertAlmostEqual(metrics(stats)['mse'], float(((x - y)**2).mean()))

    def test_reloaded_float32_weights_use_float64_loss_arithmetic(self):
        rng = np.random.default_rng(19)
        x = rng.normal(size=(2, 200, 4)) + 1000
        w = rng.normal(size=(2, 4, 4)).astype(np.float32)
        b = (rng.normal(size=(2, 4)) * 1000).astype(np.float32)
        y = x @ w.astype(np.float64) + b[:, None, :].astype(np.float64) + rng.normal(size=x.shape)
        expected = ((x @ w.astype(np.float64) + b[:, None, :].astype(np.float64) - y)**2).mean()
        self.assertAlmostEqual(metrics(moments(x, y), w, b)['mse'], float(expected), places=6)

    def test_regularization_stabilizes_rank_deficient_features(self):
        x = np.ones((2, 20, 4))
        y = np.ones_like(x) * 3
        w, b = fit(moments(x, y), 1e-3)
        self.assertTrue(np.isfinite(w).all())
        self.assertLess(metrics(moments(x, y), w, b)['mse'], 1e-10)

    def test_data_is_deterministic_and_disjoint(self):
        train, validation = corpus('train', 20), corpus('validation', 10)
        self.assertEqual(digest(train), digest(corpus('train', 20)))
        self.assertNotEqual(digest(train), digest(corpus('train', 20, 12)))
        self.assertFalse({x['messages'][1]['content'] for x in train} & {x['messages'][1]['content'] for x in validation})
        for example in train + validation:
            self.assertEqual([x['role'] for x in example['messages']], ['system', 'user'])
            self.assertNotIn('question', example)


if __name__ == '__main__':
    unittest.main()
