"""Independent refit validation for coarse or fine wlem ExtraTrees grid runs."""
from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
import pandas as pd

from data_registry import ROOT
from optimize import metrics
from optimize_random10 import GENERATED, random_train_test_splits
from raw_model_data import RawFeatureSpace, make_raw_pipeline


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--result-dir', required=True)
    args = parser.parse_args()
    result_dir = Path(args.result_dir)
    if not result_dir.is_absolute():
        result_dir = ROOT / result_dir
    manifest = json.loads((result_dir / 'run_manifest.json').read_text(encoding='utf-8'))
    assert manifest['completed']
    for name, expected in manifest['code_hashes'].items():
        assert sha256(ROOT / 'optedcode' / name) == expected, name
    assert sha256(ROOT / 'data' / 'wlem_clean.csv') == manifest['generation_manifest']['source_hashes']['data/wlem_clean.csv']
    outer = pd.read_csv(result_dir / 'outer_metrics.csv')
    predictions = pd.read_csv(result_dir / 'outer_predictions.csv')
    candidates = pd.read_csv(result_dir / 'inner_candidate_scores.csv')
    partitions = pd.read_csv(result_dir / 'outer_test_partitions.csv')
    configurations = [json.loads(line) for line in
                      (result_dir / 'selected_configurations.jsonl').read_text(encoding='utf-8').splitlines()]
    space = RawFeatureSpace('emission', generated_dir=GENERATED)
    rows = np.arange(len(space.y))
    splits = random_train_test_splits(space)
    if manifest['max_splits'] is not None:
        splits = splits[:manifest['max_splits']]
    assert len(outer) == len(configurations) == len(partitions) == len(splits)
    expected_candidates = manifest['inner']['candidates_per_split']
    if isinstance(expected_candidates, int):
        assert len(candidates) == len(splits) * expected_candidates
    else:
        assert len(candidates) == sum(expected_candidates[str(split_id)] for split_id in range(len(splits)))

    for split_id, (train, test) in enumerate(splits):
        configuration = configurations[split_id]
        assert configuration['split'] == split_id
        split_candidates = candidates[candidates.split == split_id]
        if isinstance(expected_candidates, dict):
            assert len(split_candidates) == expected_candidates[str(split_id)]
        best_candidate = split_candidates[split_candidates.candidate == configuration['best_candidate']].iloc[0]
        assert json.loads(best_candidate.params_json) == configuration['best_params']
        assert best_candidate.rank_mse == 1
        assert not set(space.groups[train]) & set(space.groups[test])
        pipeline = make_raw_pipeline(space, configuration['model_seed']).set_params(**configuration['best_params'])
        pipeline.fit(rows[train], space.y[train])
        assert pipeline.named_steps['select'].selected_features_ == configuration['selected_descriptors']
        assert len(configuration['selected_descriptors']) <= configuration['best_params']['select__k']
        assert set(configuration['selected_descriptors']) <= set(space.feature_names(('RDKit',)))
        train_prediction = pipeline.predict(rows[train])
        test_prediction = pipeline.predict(rows[test])
        saved = predictions[predictions.split == split_id].sort_values('row_index')
        np.testing.assert_array_equal(saved.row_index.to_numpy(), test)
        np.testing.assert_allclose(saved.predicted.to_numpy(), test_prediction, rtol=1e-9, atol=1e-10)
        np.testing.assert_allclose(saved.observed.to_numpy(), space.y[test], rtol=0, atol=1e-12)
        partition = partitions[partitions.split == split_id].iloc[0]
        np.testing.assert_array_equal(np.asarray(list(map(int, partition.train_indices.split(',')))), train)
        np.testing.assert_array_equal(np.asarray(list(map(int, partition.test_indices.split(',')))), test)
        row = outer[outer.split == split_id].iloc[0]
        train_metric = metrics(space.y[train], train_prediction)
        test_metric = metrics(space.y[test], test_prediction)
        np.testing.assert_allclose([row.train_R2, row.train_MAE, row.train_RMSE],
                                   [train_metric['r2'], train_metric['mae'], train_metric['rmse']],
                                   rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose([row.test_R2, row.test_MAE, row.test_RMSE],
                                   [test_metric['r2'], test_metric['mae'], test_metric['rmse']],
                                   rtol=1e-10, atol=1e-10)
        print(f'Validated {manifest["stage"]} split {split_id + 1}/{len(splits)}', flush=True)
    report = {
        'status': 'passed', 'stage': manifest['stage'], 'partial_evaluation': manifest['partial_evaluation'],
        'code_and_source_hashes_match': True, 'splits': len(splits),
        'candidate_rows': len(candidates), 'outer_predictions': len(predictions),
        'best_candidate_and_training_fold_feature_selection_recalculated': True,
        'all_best_models_refit_and_train_test_metrics_reproduced': True,
        'boundary': manifest['boundary'],
    }
    (result_dir / 'validation_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
