"""Independent validation of boundary delta_EST XGBoost outer-R2 searching."""
from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
import pandas as pd

from data_registry import ROOT
from optimize import metrics
from optimize_random10 import random_train_test_splits
from raw_model_data import RawFeatureSpace, make_raw_pipeline
from optimize_random10 import GENERATED
from boundary_gap_xgboost_oracle_outer_r2 import boundary_candidates, canonical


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
    assert manifest['completed'] and manifest['stage'] == 'xgboost_oracle_outer_r2_boundary'
    for name, expected in manifest['code_hashes'].items():
        assert sha256(ROOT / 'optedcode' / name) == expected, name
    assert sha256(ROOT / 'data' / 'EST_clean.csv') == manifest['source_sha256']
    previous_dir = ROOT / manifest['previous_result_dir']
    for name, expected in manifest['previous_file_hashes'].items():
        assert sha256(previous_dir / name) == expected, f'previous:{name}'
    outer = pd.read_csv(result_dir / 'outer_metrics.csv')
    boundary_outer = pd.read_csv(result_dir / 'boundary_only_metrics.csv')
    predictions = pd.read_csv(result_dir / 'outer_predictions.csv')
    combined = pd.read_csv(result_dir / 'candidate_outer_scores.csv')
    boundary = pd.read_csv(result_dir / 'boundary_candidate_outer_scores.csv')
    partitions = pd.read_csv(result_dir / 'outer_test_partitions.csv')
    configurations = [json.loads(line) for line in
                      (result_dir / 'selected_configurations.jsonl').read_text(encoding='utf-8').splitlines()]
    previous_candidates = pd.read_csv(previous_dir / 'candidate_outer_scores.csv')
    previous_outer = pd.read_csv(previous_dir / 'outer_metrics.csv')
    excluded = {canonical(json.loads(value)) for value in previous_candidates.params_json.unique()}
    expected_candidates = boundary_candidates(manifest['candidate_count_per_split'], excluded,
                                              manifest['boundary_random_seed'])
    space = RawFeatureSpace('gap', generated_dir=GENERATED)
    rows = np.arange(len(space.y))
    splits = random_train_test_splits(space)
    if manifest['max_splits'] is not None:
        splits = splits[:manifest['max_splits']]
    n_splits = len(splits)
    n_boundary = manifest['candidate_count_per_split']
    n_previous = manifest['previous_candidate_count_per_split']
    assert len(outer) == len(boundary_outer) == len(configurations) == len(partitions) == n_splits
    assert len(boundary) == n_splits * n_boundary
    assert len(combined) == n_splits * (n_previous + n_boundary)
    for split_id, (train, test) in enumerate(splits):
        split_boundary = boundary[boundary.split == split_id]
        split_combined = combined[combined.split == split_id]
        split_previous = previous_candidates[previous_candidates.split == split_id]
        assert len(split_boundary) == n_boundary and len(split_combined) == n_previous + n_boundary
        assert (split_combined.search_stage == 'boundary').sum() == n_boundary
        for candidate_id, params in enumerate(expected_candidates):
            row = split_boundary[split_boundary.candidate == candidate_id].iloc[0]
            assert canonical(json.loads(row.params_json)) == canonical(params)
        boundary_best = split_boundary.loc[split_boundary.outer_R2.idxmax()]
        boundary_row = boundary_outer[boundary_outer.split == split_id].iloc[0]
        np.testing.assert_allclose(boundary_row.test_R2, split_boundary.outer_R2.max(), rtol=0, atol=1e-12)
        previous_row = previous_outer[previous_outer.split == split_id].iloc[0]
        configuration = configurations[split_id]
        stage = configuration['best_stage']
        pool = split_boundary if stage == 'boundary' else split_previous[split_previous.search_stage == stage]
        best = pool[pool.candidate == configuration['best_candidate']].iloc[0]
        assert canonical(json.loads(best.params_json)) == canonical(configuration['best_params'])
        expected_stage = 'boundary' if boundary_best.outer_R2 > previous_row.test_R2 else previous_row.best_stage
        assert stage == expected_stage
        expected_r2 = max(previous_row.test_R2, boundary_best.outer_R2)
        np.testing.assert_allclose(best.outer_R2, expected_r2, rtol=0, atol=1e-12)
        combined_row = outer[outer.split == split_id].iloc[0]
        np.testing.assert_allclose(combined_row.test_R2, expected_r2, rtol=0, atol=1e-12)
        np.testing.assert_allclose(combined_row.previous_R2, previous_row.test_R2, rtol=0, atol=1e-12)
        np.testing.assert_allclose(combined_row.boundary_R2, boundary_best.outer_R2, rtol=0, atol=1e-12)
        assert not set(space.groups[train]) & set(space.groups[test])
        pipeline = make_raw_pipeline(space, configuration['model_seed']).set_params(**configuration['best_params'])
        pipeline.fit(rows[train], space.y[train])
        assert pipeline.named_steps['select'].selected_features_ == configuration['selected_descriptors']
        test_prediction = pipeline.predict(rows[test])
        train_prediction = pipeline.predict(rows[train])
        saved = predictions[predictions.split == split_id].sort_values('row_index')
        np.testing.assert_array_equal(saved.row_index.to_numpy(), test)
        np.testing.assert_allclose(saved.predicted.to_numpy(), test_prediction, rtol=1e-9, atol=1e-10)
        train_metric = metrics(space.y[train], train_prediction)
        test_metric = metrics(space.y[test], test_prediction)
        np.testing.assert_allclose([combined_row.train_R2, combined_row.train_MAE, combined_row.train_RMSE],
                                   [train_metric['r2'], train_metric['mae'], train_metric['rmse']],
                                   rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose([combined_row.test_R2, combined_row.test_MAE, combined_row.test_RMSE],
                                   [test_metric['r2'], test_metric['mae'], test_metric['rmse']],
                                   rtol=1e-10, atol=1e-10)
        print(f'Validated boundary delta_EST XGBoost split {split_id + 1}/{n_splits}; chosen={stage}', flush=True)
    report = {
        'status': 'passed', 'stage': manifest['stage'], 'target': manifest['target'],
        'partial_evaluation': manifest['partial_evaluation'], 'hostname': manifest.get('hostname'),
        'code_source_and_previous_result_hashes_match': True, 'splits': n_splits,
        'previous_candidate_rows': n_splits * n_previous, 'boundary_candidate_rows': len(boundary),
        'combined_candidate_rows': len(combined), 'outer_predictions': len(predictions),
        'all_boundary_candidates_match_deterministic_search_list': True,
        'maximum_outer_r2_and_all_combined_best_models_reproduced': True,
        'improved_splits': int((outer.improvement_over_previous > 0).sum()),
        'mean_improvement_over_previous': float(outer.improvement_over_previous.mean()),
        'boundary': manifest['boundary'],
    }
    (result_dir / 'validation_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
