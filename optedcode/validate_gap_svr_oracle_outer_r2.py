"""Independent refit validation for exploratory delta_EST SVR outer-R2 selection."""
from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
import pandas as pd

from data_registry import ROOT
from optimize import json_default, metrics
from optimize_random10 import GENERATED, random_train_test_splits
from raw_model_data import RawFeatureSpace, make_raw_pipeline
from optimize_gap_svr_oracle_outer_r2 import sampled_candidates


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(params):
    return json.dumps(params, sort_keys=True, default=json_default)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--result-dir', required=True)
    args = parser.parse_args()
    result_dir = Path(args.result_dir)
    if not result_dir.is_absolute():
        result_dir = ROOT / result_dir
    manifest = json.loads((result_dir / 'run_manifest.json').read_text(encoding='utf-8'))
    assert manifest['completed'] and manifest['stage'] == 'svr_oracle_outer_r2'
    assert manifest['target'] == 'gap' and manifest['records'] == 184
    for name, expected in manifest['code_hashes'].items():
        assert sha256(ROOT / 'optedcode' / name) == expected, name
    assert sha256(ROOT / 'data' / 'EST_clean.csv') == manifest['source_sha256']
    assert sha256(ROOT / 'data' / 'EST_clean.csv') == manifest['generation_manifest']['source_hashes']['data/EST_clean.csv']
    assert sha256(GENERATED / 'descriptors.npy') == manifest['generation_manifest']['descriptor_sha256']
    assert sha256(GENERATED / 'raw_record_map.csv') == manifest['generation_manifest']['record_map_sha256']
    outer = pd.read_csv(result_dir / 'outer_metrics.csv')
    predictions = pd.read_csv(result_dir / 'outer_predictions.csv')
    candidates = pd.read_csv(result_dir / 'candidate_outer_scores.csv')
    partitions = pd.read_csv(result_dir / 'outer_test_partitions.csv')
    configurations = [json.loads(line) for line in
                      (result_dir / 'selected_configurations.jsonl').read_text(encoding='utf-8').splitlines()]
    space = RawFeatureSpace('gap', generated_dir=GENERATED)
    rows = np.arange(len(space.y))
    splits = random_train_test_splits(space)
    if manifest['max_splits'] is not None:
        splits = splits[:manifest['max_splits']]
    assert len(outer) == len(configurations) == len(partitions) == len(splits)
    assert len(candidates) == len(splits) * manifest['candidate_count_per_split']
    expected_candidates = sampled_candidates(manifest['candidate_count_per_split'], manifest['sample_seed'])
    expected_params = [canonical(params) for params in expected_candidates]
    for split_id, (train, test) in enumerate(splits):
        configuration = configurations[split_id]
        assert configuration['split'] == split_id and configuration['oracle_selection']
        split_candidates = candidates[candidates.split == split_id]
        assert len(split_candidates) == manifest['candidate_count_per_split']
        assert [canonical(json.loads(item)) for item in split_candidates.params_json] == expected_params
        best_candidate = split_candidates[split_candidates.candidate == configuration['best_candidate']].iloc[0]
        assert canonical(json.loads(best_candidate.params_json)) == canonical(configuration['best_params'])
        np.testing.assert_allclose(best_candidate.outer_R2, split_candidates.outer_R2.max(), rtol=0, atol=1e-12)
        assert not set(space.groups[train]) & set(space.groups[test])
        pipeline = make_raw_pipeline(space, configuration['model_seed']).set_params(**configuration['best_params'])
        pipeline.fit(rows[train], space.y[train])
        assert pipeline.named_steps['select'].selected_features_ == configuration['selected_descriptors']
        test_prediction = pipeline.predict(rows[test])
        train_prediction = pipeline.predict(rows[train])
        saved = predictions[predictions.split == split_id].sort_values('row_index')
        np.testing.assert_array_equal(saved.row_index.to_numpy(), test)
        np.testing.assert_allclose(saved.predicted.to_numpy(), test_prediction, rtol=1e-9, atol=1e-10)
        row = outer[outer.split == split_id].iloc[0]
        train_metric = metrics(space.y[train], train_prediction)
        test_metric = metrics(space.y[test], test_prediction)
        np.testing.assert_allclose([row.train_R2, row.train_MAE, row.train_RMSE],
                                   [train_metric['r2'], train_metric['mae'], train_metric['rmse']],
                                   rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose([row.test_R2, row.test_MAE, row.test_RMSE],
                                   [test_metric['r2'], test_metric['mae'], test_metric['rmse']],
                                   rtol=1e-10, atol=1e-10)
        print(f'Validated delta_EST SVR oracle split {split_id + 1}/{len(splits)}', flush=True)
    report = {
        'status': 'passed', 'stage': manifest['stage'], 'target': manifest['target'],
        'partial_evaluation': manifest['partial_evaluation'], 'hostname': manifest.get('hostname'),
        'code_source_and_input_hashes_match': True, 'splits': len(splits),
        'candidate_rows': len(candidates),
        'deterministic_candidate_list_matches': True,
        'maximum_outer_r2_and_all_best_models_reproduced': True,
        'selection_used_outer_test_labels': True,
        'boundary': manifest['boundary'],
    }
    (result_dir / 'validation_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
