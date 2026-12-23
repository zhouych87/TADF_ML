"""Regression tests for numerically stable simplex ensemble weights."""
import unittest
import numpy as np

from optimize import simplex_weights


class EnsembleTests(unittest.TestCase):
    def test_noiseless_boundary_optimum(self):
        rng = np.random.default_rng(42)
        first = rng.normal(size=100)
        second = rng.normal(size=100)
        third = rng.normal(size=100)
        y = 0.2 * first + 0.8 * second
        weights, mse = simplex_weights(y, [first, second, third])
        np.testing.assert_allclose(weights, [0.2, 0.8, 0.0], atol=1e-8)
        self.assertAlmostEqual(mse, 0.0, places=12)
        self.assertAlmostEqual(weights.sum(), 1.0)
        self.assertTrue((weights >= 0).all())

    def test_collinear_and_ill_conditioned_predictions(self):
        rng = np.random.default_rng(19)
        base = rng.normal(size=200)
        y = base + rng.normal(scale=0.01, size=200)
        predictions = [base, 2 * base, base * (1 + 1e-10)]
        weights, mse = simplex_weights(y, predictions)
        self.assertTrue(np.isfinite(weights).all())
        self.assertAlmostEqual(weights.sum(), 1.0)
        self.assertTrue((weights >= 0).all())
        self.assertLessEqual(mse, min(np.mean((y - prediction) ** 2) for prediction in predictions) + 1e-12)
        random_weights = rng.dirichlet(np.ones(3), size=1000)
        random_min = min(np.mean((y - np.column_stack(predictions) @ w) ** 2) for w in random_weights)
        self.assertLessEqual(mse, random_min + 1e-10)


if __name__ == '__main__':
    unittest.main(verbosity=2)
