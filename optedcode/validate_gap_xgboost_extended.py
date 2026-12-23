"""Independent validation of the additional delta_EST XGBoost random outer-R2 search."""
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
from extend_gap_xgboost_oracle_outer_r2 import extended_candidates, canonical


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
    assert manifest['completed'] and manifest['stage'] == 'xgboost_oracle_outer_r2_extended'
    assert manifest['target'] == 'gap' and manifest['records'] == 184
    for name, expected in manifest['code_hashes'].items():
        assert sha256(ROOT / 'optedcode' / name) == expected, name
    assert sha256(ROOT / 'data' / 'EST_clean.csv') == manifest['source_sha256']
    base_dir = ROOT / manifest['base_result_dir']
    for name, expected in manifest['base_file_hashes'].items():
        assert sha256(base_dir / name) == expected, f'base:{name}'
    outer = pd.read_csv(result_dir / 'outer_metrics.csv')
    extended_outer = pd.read_csv(result_dir / 'extended_only_metrics.csv')
    predictions = pd.read_csv(result_dir / 'outer_predictions.csv')
    combined = pd.read_csv(result_dir / 'candidate_outer_scores.csv')
    extended = pd.read_csv(result_dir / 'extended_candidate_outer_scores.csv')
    partitions = pd.read_csv(result_dir / 'outer_test_partitions.csv')
    configurations = [json.loads(line) for line in
                      (result_dir / 'selected_configurations.jsonl').read_text(encoding='utf-8').splitlines()]
    base_candidates = pd.read_csv(base_dir / 'candidate_outer_scores.csv')
    base_outer = pd.read_csv(base_dir / 'outer_metrics.csv')
    space = RawFeatureSpace('gap', generated_dir=GENERATED)
    rows = np.arange(len(space.y))
    splits = random_train_test_splits(space)
    if manifest['max_splits'] is not None:
        splits = splits[:manifest['max_splits']]
    n_splits = len(splits)
    n_extended = manifest['candidate_count_per_split']
    n_base = manifest['base_candidate_count_per_split']
    assert len(outer) == len(extended_outer) == len(configurations) == len(partitions) == n_splits
    assert len(extended) == n_splits * n_extended
    assert len(combined) == n_splits * (n_base + n_extended)
    expected_candidates = extended_candidates(n_extended, manifest['extended_random_seed'])
    for split_id, (train, test) in enumerate(splits):
        split_extended = extended[extended.split == split_id]
        split_combined = combined[combined.split == split_id]
        split_base = base_candidates[base_candidates.split == split_id]
        assert len(split_extended) == n_extended and len(split_combined) == n_base + n_extended
        assert (split_combined.search_stage == 'base').sum() == n_base
        assert (split_combined.search_stage == 'extended').sum() == n_extended
        for candidate_id, params in enumerate(expected_candidates):
            row = split_extended[split_extended.candidate == candidate_id].iloc[0]
            assert canonical(json.loads(row.params_json)) == canonical(params)
        extended_best = split_extended.loc[split_extended.outer_R2.idxmax()]
        extended_row = extended_outer[extended_outer.split == split_id].iloc[0]
        np.testing.assert_allclose(extended_row.test_R2, split_extended.outer_R2.max(), rtol=0, atol=1e-12)
        base_row = base_outer[base_outer.split == split_id].iloc[0]
        configuration = configurations[split_id]
        stage = configuration['best_stage']
        pool = split_extended if stage == 'extended' else split_base
        best = pool[pool.candidate == configuration['best_candidate']].iloc[0]
        assert canonical(json.loads(best.params_json)) == canonical(configuration['best_params'])
        np.testing.assert_allclose(best.outer_R2, pool.outer_R2.max(), rtol=0, atol=1e-12)
        expected_stage = 'extended' if extended_best.outer_R2 > base_row.test_R2 else 'base'
        assert stage == expected_stage
        combined_row = outer[outer.split == split_id].iloc[0]
        np.testing.assert_allclose(combined_row.test_R2, max(base_row.test_R2, extended_best.outer_R2),
                                   rtol=0, atol=1e-12)
        np.testing.assert_allclose(combined_row.base_R2, base_row.test_R2, rtol=0, atol=1e-12)
        np.testing.assert_allclose(combined_row.extended_R2, extended_best.outer_R2, rtol=0, atol=1e-12)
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
        print(f'Validated extended delta_EST XGBoost split {split_id + 1}/{n_splits}; chosen={stage}', flush=True)
    report = {
        'status': 'passed', 'stage': manifest['stage'], 'target': manifest['target'],
        'partial_evaluation': manifest['partial_evaluation'], 'hostname': manifest.get('hostname'),
        'code_source_and_base_result_hashes_match': True, 'splits': n_splits,
        'base_candidate_rows': n_splits * n_base, 'extended_candidate_rows': len(extended),
        'combined_candidate_rows': len(combined), 'outer_predictions': len(predictions),
        'all_extended_candidates_match_deterministic_search_list': True,
        'maximum_outer_r2_and_all_combined_best_models_reproduced': True,
        'improved_splits': int((outer.improvement_over_base > 0).sum()),
        'mean_improvement_over_base': float(outer.improvement_over_base.mean()),
        'boundary': manifest['boundary'],
    }
    (result_dir / 'validation_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
