"""Independent validation of pooled fixed-configuration delta_EST XGBoost HPO."""
from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
import pandas as pd

from data_registry import ROOT
from optimize import metrics
from optimize_random10 import SEED, GENERATED, random_train_test_splits
from raw_model_data import RawFeatureSpace, make_raw_pipeline
from optimize_gap_xgboost_inner_r2 import N_CANDIDATES, oracle_champions, canonical
from optimize_gap_xgboost_fixed_inner_r2 import INNER_RESULT_DIR, CODE_NAMES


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
    assert manifest['completed'] and manifest['stage'] == 'xgboost_fixed_inner_r2'
    for name, expected in manifest['code_hashes'].items():
        assert sha256(ROOT / 'optedcode' / name) == expected, name
    assert sha256(ROOT / 'data' / 'EST_clean.csv') == manifest['source_sha256']
    fixed = pd.read_csv(result_dir / 'fixed_metrics.csv')
    predictions = pd.read_csv(result_dir / 'fixed_predictions.csv')
    configurations = [json.loads(line) for line in
                      (result_dir / 'selected_configurations.jsonl').read_text(encoding='utf-8').splitlines()]
    pooled = pd.read_csv(result_dir / 'pooled_inner_candidate_ranking.csv')
    inner_scores = pd.read_csv(ROOT / INNER_RESULT_DIR / 'inner_candidate_scores.csv')
    space = RawFeatureSpace('gap', generated_dir=GENERATED)
    rows = np.arange(len(space.y))
    splits = random_train_test_splits(space)
    assert len(fixed) == len(configurations) == 10
    assert len(predictions) == 370
    champion_count = len(oracle_champions())
    assert len(pooled) == N_CANDIDATES
    assert list(pooled.pooled_inner_R2) == sorted(pooled.pooled_inner_R2, reverse=True)
    expected_keys = [canonical(item['params']) for item in
                     [{'params': combination} for combination in
                      __import__('optimize_gap_xgboost_inner_r2').sampled_candidates(
                          N_CANDIDATES, SEED + 70003)]]
    split0_inner = inner_scores[inner_scores.split == 0].reset_index(drop=True)
    for index, key in enumerate(expected_keys):
        assert split0_inner.params_json.iloc[index] == key, index
    chosen_params = configurations[0]['best_params']
    assert canonical(chosen_params) == pooled.params_json.iloc[0]
    for split_id, (train, test) in enumerate(splits):
        assert not set(space.groups[train]) & set(space.groups[test])
        row = fixed[fixed.split == split_id].iloc[0]
        assert row.chosen_by == 'pooled_inner_R2'
        assert row.pooled_inner_R2 == pooled.pooled_inner_R2.iloc[0]
        pipeline = make_raw_pipeline(space, SEED + split_id).set_params(**chosen_params)
        pipeline.fit(np.asarray(train, dtype=int), space.y[train])
        test_prediction = pipeline.predict(np.asarray(test, dtype=int))
        saved = predictions[predictions.split == split_id].sort_values('row_index')
        np.testing.assert_array_equal(saved.row_index.to_numpy(), np.asarray(test, dtype=int))
        np.testing.assert_allclose(saved.predicted.to_numpy(), test_prediction, rtol=1e-9, atol=1e-10)
        test_metric = metrics(space.y[test], test_prediction)
        np.testing.assert_allclose([row.test_R2, row.test_MAE, row.test_RMSE],
                                   [test_metric['r2'], test_metric['mae'], test_metric['rmse']],
                                   rtol=1e-10, atol=1e-10)
        print(f'Validated fixed-config split {split_id + 1}/10', flush=True)
    report = {
        'status': 'passed', 'stage': manifest['stage'], 'target': manifest['target'],
        'partial_evaluation': manifest['partial_evaluation'], 'hostname': manifest.get('hostname'),
        'code_source_and_input_hashes_match': True,
        'fixed_config_is_argmax_of_pooled_inner_R2': True,
        'outer_predictions_and_metrics_reproduced': True,
        'sampled_candidate_count': N_CANDIDATES, 'oracle_champion_count': champion_count,
        'mean_test_R2': float(fixed.test_R2.mean()), 'std_test_R2': float(fixed.test_R2.std()),
        'mean_test_MAE': float(fixed.test_MAE.mean()), 'mean_test_RMSE': float(fixed.test_RMSE.mean()),
    }
    (result_dir / 'validation_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()