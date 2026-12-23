"""Small deterministic tests for the optimization framework."""
import unittest
import numpy as np
from sklearn.base import clone
from sklearn.model_selection import ParameterSampler
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from data_registry import load_target
from model_zoo import AdaptiveSelector, ConfigurableRegressor, model_configurations, make_pipeline, search_space


class OptimizationTests(unittest.TestCase):
    def test_input_deduplication(self):
        emission, _, emission_duplicates = load_target('emission')
        gap, _, gap_duplicates = load_target('gap')
        self.assertEqual(len(emission), 5)
        self.assertEqual(len(gap), 4)
        self.assertEqual(len(emission_duplicates), 1)
        self.assertEqual(len(gap_duplicates), 2)

    def test_selector_recomputes_from_training_target(self):
        rng = np.random.default_rng(42)
        X = rng.normal(size=(50, 10))
        slices = {'block': (0, 10)}
        first = AdaptiveSelector(slices, ('block',), k=1, corr_threshold=1.0)
        second = clone(first)
        first.fit(X, 3 * X[:, 0] + rng.normal(scale=0.01, size=50))
        second.fit(X, 3 * X[:, 9] + rng.normal(scale=0.01, size=50))
        self.assertNotEqual(first.selected_[0], second.selected_[0])
        self.assertEqual(first.transform(X).shape, (50, 1))

    def test_tree_selector_handles_large_descriptors(self):
        rng = np.random.default_rng(19)
        X = rng.normal(size=(40, 6))
        X[:, 4] *= 1e12
        y = X[:, 4] / 1e12 + rng.normal(scale=0.01, size=40)
        selector = AdaptiveSelector({'block': (0, 6)}, ('block',), method='extra_trees', k=3)
        selector.fit(X, y)
        self.assertTrue(np.isfinite(selector.transform(X)).all())
        self.assertEqual(len(selector.selected_), 3)

    def test_every_model_configuration(self):
        rng = np.random.default_rng(7)
        X = rng.normal(size=(35, 8))
        y = np.sin(X[:, 0]) + 0.2 * X[:, 1]
        for config in model_configurations():
            with self.subTest(algorithm=config['algorithm'], config=config['params']):
                pipeline = Pipeline([
                    ('select', AdaptiveSelector({'block': (0, 8)}, ('block',), k=5)),
                    ('scale', StandardScaler()),
                    ('model', ConfigurableRegressor(config, random_state=42)),
                ])
                pipeline.fit(X[:30], y[:30])
                prediction = pipeline.predict(X[30:])
                self.assertEqual(prediction.shape, (5,))
                self.assertTrue(np.isfinite(prediction).all())

    def test_random_search_space_is_valid(self):
        matrices, _, _ = load_target('emission')
        space = search_space(matrices)
        for params in ParameterSampler(space, n_iter=12, random_state=42):
            pipeline = make_pipeline({'unused': (0, 1)}, 42)
            pipeline.set_params(**params)
            self.assertTrue(params['select__blocks'])
            self.assertGreater(params['select__k'], 0)
            self.assertIn('algorithm', params['model__config'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
