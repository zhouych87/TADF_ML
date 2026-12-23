"""Independent validation of LOO val-R2 XGBoost HPO on delta_EST."""
from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import ShuffleSplit

from data_registry import ROOT
from optimize import metrics
from optimize_random10 import SEED, GENERATED, random_train_test_splits
from raw_model_data import RawFeatureSpace, make_raw_pipeline
from optimize_gap_xgboost_inner_r2 import N_CANDIDATES, sampled_candidates, canonical
from optimize_gap_xgboost_loo_val_r2 import VAL_SIZE, fixed_params, CODE_NAMES

SPOT_CHECK_SAMPLES = [0, 92, 183]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def loo_split(rows_len, sample_index):
    others = np.asarray([index for index in range(rows_len) if index != sample_index], dtype=int)
    splitter = ShuffleSplit(n_splits=1, test_size=VAL_SIZE, random_state=SEED + sample_index)
    train_ids, val_ids = next(iter(splitter.split(others)))
    return others[train_ids], others[val_ids]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--result-dir', required=True)
    args = parser.parse_args()
    result_dir = Path(args.result_dir)
    if not result_dir.is_absolute():
        result_dir = ROOT / result_dir
    manifest = json.loads((result_dir / 'run_manifest.json').read_text(encoding='utf-8'))
    assert manifest['completed'] and manifest['stage'] == 'xgboost_loo_val_r2'
    for name, expected in manifest['code_hashes'].items():
        assert sha256(ROOT / 'optedcode' / name) == expected, name
    assert sha256(ROOT / 'data' / 'EST_clean.csv') == manifest['source_sha256']
    predictions = pd.read_csv(result_dir / 'loo_predictions.csv')
    candidate_scores = pd.read_csv(result_dir / 'loo_candidate_scores.csv')
    splits = pd.read_csv(result_dir / 'loo_val_splits.csv')
    space = RawFeatureSpace('gap', generated_dir=GENERATED)
    rows = np.arange(len(space.y))
    expected_candidates = sampled_candidates(N_CANDIDATES, SEED + 70003)
    expected_keys = [canonical(params) for params in expected_candidates]
    assert len(expected_keys) == len(set(expected_keys))
    assert len(predictions) == 184 == len(splits)
    assert len(candidate_scores) == N_CANDIDATES * 184
    assert list(predictions['sample']) == list(range(184))
    fixed = fixed_params()
    np.testing.assert_allclose(predictions.observed.to_numpy(), space.y, rtol=1e-12)
    assert list(predictions.canonical_smiles) == list(space.groups)
    for sample_index in range(184):
        split_row = splits[splits['sample'] == sample_index].iloc[0]
        train_rows = np.fromstring(split_row.train_indices, dtype=int, sep=',')
        val_rows = np.fromstring(split_row.val_indices, dtype=int, sep=',')
        assert len(train_rows) == 183 - VAL_SIZE and len(val_rows) == VAL_SIZE
        assert sample_index not in set(train_rows) | set(val_rows)
        assert set(train_rows) | set(val_rows) == set(range(184)) - {sample_index}
        sample_scores = candidate_scores[candidate_scores['sample'] == sample_index]
        assert len(sample_scores) == N_CANDIDATES
        assert list(sample_scores.candidate) == list(range(N_CANDIDATES))
        best = sample_scores.loc[sample_scores.val_R2.idxmax()]
        assert int(predictions.loc[predictions['sample'] == sample_index, 'chosen_candidate'].iloc[0]) \
            == int(best.candidate)
    split0 = candidate_scores[candidate_scores['sample'] == 0].reset_index(drop=True)
    for index, key in enumerate(expected_keys):
        assert split0.params_json.iloc[index] == key, index
    for sample_index in range(184):
        split_row = splits[splits['sample'] == sample_index].iloc[0]
        train_rows = np.fromstring(split_row.train_indices, dtype=int, sep=',')
        val_rows = np.fromstring(split_row.val_indices, dtype=int, sep=',')
        pool = np.concatenate([train_rows, val_rows])
        target = np.concatenate([space.y[train_rows], space.y[val_rows]])
        chosen_id = int(predictions.loc[predictions['sample'] == sample_index, 'chosen_candidate'].iloc[0])
        pipeline = make_raw_pipeline(space, SEED + sample_index).set_params(**expected_candidates[chosen_id])
        pipeline.fit(pool, target)
        prediction = pipeline.predict(np.asarray([sample_index]))
        np.testing.assert_allclose(prediction[0],
                                   predictions.loc[predictions['sample'] == sample_index,
                                                   'loo_hpo_predicted'].iloc[0],
                                   rtol=1e-9, atol=1e-10)
        fixed_pipeline = make_raw_pipeline(space, SEED + sample_index).set_params(**fixed)
        fixed_pipeline.fit(pool, target)
        fixed_prediction = fixed_pipeline.predict(np.asarray([sample_index]))
        np.testing.assert_allclose(fixed_prediction[0],
                                   predictions.loc[predictions['sample'] == sample_index,
                                                   'fixed_predicted'].iloc[0],
                                   rtol=1e-9, atol=1e-10)
        if sample_index in SPOT_CHECK_SAMPLES:
            for candidate_id, params in enumerate(expected_candidates):
                val_pipeline = make_raw_pipeline(space, SEED + sample_index).set_params(**params)
                val_pipeline.fit(train_rows, space.y[train_rows])
                val_prediction = val_pipeline.predict(val_rows)
                val_metric = metrics(space.y[val_rows], val_prediction)
                row = candidate_scores[(candidate_scores['sample'] == sample_index) &
                                       (candidate_scores.candidate == candidate_id)].iloc[0]
                np.testing.assert_allclose(
                    [row.val_R2, row.val_MAE, row.val_RMSE],
                    [val_metric['r2'], val_metric['mae'], val_metric['rmse']],
                    rtol=1e-10, atol=1e-10)
        print(f'Validated LOO sample {sample_index + 1}/184', flush=True)
    loo_error = predictions.observed - predictions.loo_hpo_predicted
    fixed_error = predictions.observed - predictions.fixed_predicted

    def stats(error):
        ss_res = float(np.sum(error ** 2))
        ss_tot = float(np.sum((predictions.observed - predictions.observed.mean()) ** 2))
        return {'R2': 1 - ss_res / ss_tot, 'MAE': float(np.abs(error).mean()),
                'RMSE': float(np.sqrt(ss_res / len(error)))}
    report = {
        'status': 'passed', 'stage': manifest['stage'], 'target': manifest['target'],
        'partial_evaluation': manifest['partial_evaluation'], 'hostname': manifest.get('hostname'),
        'code_source_and_input_hashes_match': True, 'samples': 184,
        'deterministic_candidate_list_matches': True,
        'val_splits_are_disjoint_and_complete': True,
        'chosen_candidate_is_argmax_val_R2': True,
        'all_winner_and_fixed_predictions_reproduced': True,
        'full_candidate_sweeps_spot_checked': SPOT_CHECK_SAMPLES,
        'loo_hpo_global': stats(loo_error), 'fixed_global': stats(fixed_error),
    }
    (result_dir / 'validation_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()