"""Independently validate optimized predictions, partitions, metrics and blends."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import RepeatedKFold
from data_registry import ROOT, load_target, combine_blocks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--result-dir', default='optedcode/results/optimized')
    args = parser.parse_args()
    result_dir = Path(args.result_dir)
    if not result_dir.is_absolute():
        result_dir = ROOT / result_dir
    manifest = json.loads((result_dir / 'run_manifest.json').read_text(encoding='utf-8'))
    assert manifest['completed'], 'Run is incomplete.'
    metrics = pd.read_csv(result_dir / 'outer_metrics.csv')
    predictions = pd.read_csv(result_dir / 'outer_predictions.csv')
    partitions = pd.read_csv(result_dir / 'outer_test_partitions.csv')
    candidates = pd.read_csv(result_dir / 'inner_candidate_scores.csv')
    components = pd.read_csv(result_dir / 'component_outer_predictions.csv')
    configurations = [json.loads(line) for line in (result_dir / 'selected_configurations.jsonl').read_text(encoding='utf-8').splitlines()]
    assert len(configurations) == len(metrics)

    report = {'status': 'passed', 'partial_evaluation': manifest['partial_evaluation'], 'targets': {}}
    for target in manifest['targets']:
        matrices, y, _ = load_target(target)
        X, feature_names, block_slices = combine_blocks(matrices, [matrix.name for matrix in matrices])
        for matrix in matrices:
            digest = hashlib.sha256((ROOT / matrix.source).read_bytes()).hexdigest()
            assert digest == manifest['matrix_hashes'][target][matrix.name]
        target_metrics = metrics[metrics.target == target]
        target_predictions = predictions[predictions.target == target]
        target_partitions = partitions[partitions.target == target].sort_values('split')
        expected_splits = list(RepeatedKFold(
            n_splits=manifest['outer']['folds'], n_repeats=manifest['outer']['repeats'],
            random_state=manifest['seed'],
        ).split(X, y))
        if manifest['max_outer_splits_per_target'] is not None:
            expected_splits = expected_splits[:manifest['max_outer_splits_per_target']]
        assert len(target_metrics) == len(expected_splits)
        assert len(target_partitions) == len(expected_splits)
        assert len(target_metrics) * manifest['inner']['random_configurations'] == len(candidates[candidates.target == target])

        for split_id, (train, test) in enumerate(expected_splits):
            partition = target_partitions[target_partitions.split == split_id].iloc[0]
            saved_test = np.asarray(list(map(int, partition.test_indices.split(','))), dtype=int)
            assert np.array_equal(saved_test, test)
            assert not set(train) & set(saved_test)
            fold_predictions = target_predictions[target_predictions.split == split_id].sort_values('row_index')
            assert np.array_equal(fold_predictions.row_index.to_numpy(), test)
            np.testing.assert_array_equal(fold_predictions.observed.to_numpy(), y[test])
            row = target_metrics[target_metrics.split == split_id].iloc[0]
            assert row.n_train == len(train) and row.n_test == len(test)
            recalculated = [
                r2_score(y[test], fold_predictions.predicted),
                mean_absolute_error(y[test], fold_predictions.predicted),
                mean_squared_error(y[test], fold_predictions.predicted) ** 0.5,
            ]
            np.testing.assert_allclose([row.r2, row.mae, row.rmse], recalculated, rtol=1e-10, atol=1e-10)

            fold_components = components[(components.target == target) & (components.split == split_id)]
            weights = fold_components.groupby('component').weight.first().sort_index()
            np.testing.assert_allclose(weights.sum(), 1.0, atol=1e-8)
            assert (weights >= -1e-10).all()
            combined = np.zeros(len(test))
            for component_id, weight in weights.items():
                part = fold_components[fold_components.component == component_id].sort_values('row_index')
                assert np.array_equal(part.row_index.to_numpy(), test)
                np.testing.assert_array_equal(part.observed.to_numpy(), y[test])
                combined += weight * part.predicted.to_numpy()
            np.testing.assert_allclose(combined, fold_predictions.predicted.to_numpy(), rtol=1e-8, atol=1e-10)

        for configuration in [item for item in configurations if item['target'] == target]:
            for component in configuration['components']:
                indices = component['selected_indices']
                assert len(indices) == len(component['selected_features'])
                assert [feature_names[index] for index in indices] == component['selected_features']
                allowed = set()
                for block in component['blocks']:
                    allowed.update(range(block_slices[block][0], block_slices[block][1]))
                assert set(indices) <= allowed
                assert component['params']['model__config']['algorithm'] == component['algorithm']
        report['targets'][target] = {
            'outer_folds': len(target_metrics), 'predictions': len(target_predictions),
            'candidate_rows': len(candidates[candidates.target == target]),
            'component_prediction_rows': len(components[components.target == target]),
            'source_hashes_match': True, 'metrics_recalculated': True,
            'partitions_recalculated': True, 'ensemble_predictions_recalculated': True,
            'selected_features_belong_to_selected_blocks': True,
        }
    report['boundary'] = 'This validates numerical integrity, not upstream curation, molecular grouping or external generalization.'
    (result_dir / 'validation_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
