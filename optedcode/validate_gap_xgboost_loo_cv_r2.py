"""Independent refit validation for standard LOO-CV XGBoost selection on delta_EST."""
from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
import pandas as pd

from data_registry import ROOT
from optimize import json_default, metrics
from optimize_random10 import GENERATED
from raw_model_data import RawFeatureSpace, make_raw_pipeline
from optimize_gap_xgboost_inner_r2 import sampled_candidates, canonical
from optimize_gap_xgboost_loo_val_r2 import fixed_params, SEED
from optimize_gap_xgboost_loo_cv_r2 import loo_metrics_limited, FIXED_CANDIDATE_ID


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
    assert manifest['completed'] and manifest['stage'] == 'xgboost_loo_cv_r2'
    assert manifest['target'] == 'gap' and manifest['records'] == 184
    for name, expected in manifest['code_hashes'].items():
        assert sha256(ROOT / 'optedcode' / name) == expected, name
    assert sha256(ROOT / 'data' / 'EST_clean.csv') == manifest['source_sha256']
    assert sha256(ROOT / 'data' / 'EST_clean.csv') == manifest['generation_manifest']['source_hashes']['data/EST_clean.csv']
    assert sha256(GENERATED / 'descriptors.npy') == manifest['generation_manifest']['descriptor_sha256']
    assert sha256(GENERATED / 'raw_record_map.csv') == manifest['generation_manifest']['record_map_sha256']
    scores = pd.read_csv(result_dir / 'candidate_loo_scores.csv')
    winner = json.loads((result_dir / 'selected_configuration.json').read_text(encoding='utf-8'))
    predictions = pd.read_csv(result_dir / 'loo_predictions.csv')
    space = RawFeatureSpace('gap', generated_dir=GENERATED)
    rows = np.arange(len(space.y))
    eval_rows = rows[:manifest['loo_samples']]
    expected_candidates = sampled_candidates(manifest['candidate_count'], SEED + 70003)
    expected_params = [canonical(p) for p in expected_candidates]
    assert len(scores) == manifest['candidate_count'] + 1
    sampled = scores[scores.candidate != FIXED_CANDIDATE_ID].sort_values('candidate')
    assert [canonical(json.loads(item)) for item in sampled.params_json] == expected_params
    fixed_row = scores[scores.candidate == FIXED_CANDIDATE_ID].iloc[0]
    assert canonical(json.loads(fixed_row.params_json)) == canonical(fixed_params())
    for candidate_id in [0, manifest['candidate_count'] // 2, manifest['candidate_count'] - 1]:
        params = expected_candidates[candidate_id]
        metric, _ = loo_metrics_limited(space, eval_rows, params, rows)
        row = scores[scores.candidate == candidate_id].iloc[0]
        np.testing.assert_allclose([row.loo_R2, row.loo_MAE, row.loo_RMSE],
                                   [metric['r2'], metric['mae'], metric['rmse']],
                                   rtol=1e-10, atol=1e-10)
        print(f'Spot-checked candidate {candidate_id}', flush=True)
    best_row = sampled.loc[sampled.loo_R2.idxmax()]
    assert int(best_row.candidate) == winner['candidate']
    metric, pred = loo_metrics_limited(space, eval_rows, winner['best_params'], rows)
    np.testing.assert_allclose([winner['loo_R2'], winner['loo_MAE'], winner['loo_RMSE']],
                               [metric['r2'], metric['mae'], metric['rmse']], rtol=1e-10, atol=1e-10)
    saved = predictions.sort_values('sample')
    np.testing.assert_array_equal(saved['sample'].to_numpy(), eval_rows)
    np.testing.assert_allclose(saved['loo_cv_selected_predicted'].to_numpy(), pred, rtol=1e-9, atol=1e-10)
    report = {
        'status': 'passed', 'stage': manifest['stage'], 'target': manifest['target'],
        'partial_evaluation': manifest['partial_evaluation'], 'hostname': manifest.get('hostname'),
        'code_source_and_input_hashes_match': True,
        'candidate_rows': len(scores), 'loo_samples': int(manifest['loo_samples']),
        'deterministic_candidate_list_matches': True,
        'full_loo_sweeps_spot_checked': [0, manifest['candidate_count'] // 2, manifest['candidate_count'] - 1],
        'chosen_candidate_is_argmax_loo_R2': True,
        'winner_predictions_and_metrics_reproduced': True,
        'selection_used_loo_cv_labels': True,
        'boundary': manifest['boundary'],
    }
    (result_dir / 'validation_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
