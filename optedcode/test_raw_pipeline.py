"""Unit tests for dynamic OPT3D selection and molecule-grouped partitions."""
import unittest
import numpy as np
from sklearn.base import clone
from sklearn.model_selection import ParameterSampler

from raw_model_data import (RawFeatureSpace, RawAdaptiveSelector, raw_search_space,
                            make_raw_pipeline, NSC_VALUES)
from generate_opt3d import SL_VALUES, MAX_NSC
from optimize_raw_opt3d import grouped_splits


def synthetic_space(seed=19, n=30):
    rng = np.random.default_rng(seed)
    space = RawFeatureSpace.__new__(RawFeatureSpace)
    space.static = {'RDKit': rng.normal(size=(n, 8))}
    space.static_names = {'RDKit': [f'RDKit:x{i}' for i in range(8)]}
    space.molecule_indices = np.arange(n)
    space.opt3d = rng.normal(size=(n, len(SL_VALUES), 8 * MAX_NSC))
    space.y = rng.normal(size=n)
    space.groups = np.asarray([f'molecule_{i // 2}' for i in range(n)])
    return space


class RawPipelineTests(unittest.TestCase):
    def test_dynamic_opt3d_selection_and_names(self):
        space = synthetic_space()
        selector = RawAdaptiveSelector(space, blocks=('RDKit', 'OPT3D'), sl=0.1, nsc=20,
                                       k=10, corr_threshold=1.0)
        train = np.arange(24)
        test = np.arange(24, 30)
        transformed = selector.fit(train, space.y[:24]).transform(test)
        self.assertEqual(transformed.shape, (6, 10))
        self.assertEqual(len(selector.selected_features_), 10)
        self.assertTrue(all(name.startswith(('RDKit:', 'OPT3D_sl0.1_nsc20:'))
                            for name in selector.selected_features_))

    def test_selector_uses_training_target(self):
        space = synthetic_space()
        first = RawAdaptiveSelector(space, blocks=('RDKit',), k=1, corr_threshold=1.0)
        second = clone(first)
        first.fit(np.arange(25), space.static['RDKit'][:25, 0])
        second.fit(np.arange(25), space.static['RDKit'][:25, 7])
        self.assertNotEqual(first.selected_local_[0], second.selected_local_[0])

    def test_sampled_search_configurations(self):
        candidates = raw_search_space(n_iter=60, seed=42)
        self.assertEqual(len(candidates), 60)
        sampled = list(ParameterSampler(candidates, n_iter=60, random_state=42))
        self.assertEqual(sum('OPT3D' in params['select__blocks'] for params in sampled), 30)
        for params in sampled:
            if 'OPT3D' in params['select__blocks']:
                self.assertIn(params['select__sl'], SL_VALUES)
                self.assertIn(params['select__nsc'], NSC_VALUES)
            else:
                self.assertIsNone(params['select__sl'])
                self.assertIsNone(params['select__nsc'])

    def test_replicates_never_cross_grouped_folds(self):
        space = synthetic_space(n=30)
        splits, identities = grouped_splits(space, repeats=2)
        self.assertEqual(len(splits), 10)
        for train, test in splits:
            self.assertFalse(set(space.groups[train]) & set(space.groups[test]))
            self.assertFalse(set(train) & set(test))


if __name__ == '__main__':
    unittest.main(verbosity=2)
