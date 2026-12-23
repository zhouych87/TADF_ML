"""Independent validation of inner-CV R2 delta_EST XGBoost HPO."""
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
from optimize_gap_xgboost_inner_r2 import (
    N_CANDIDATES, INNER_N_SPLITS, SELECT_VALUES, TREE_VALUES,
    sampled_candidates, oracle_champions, canonical,
)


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
    assert manifest['completed'] and manifest['stage'] == 'xgboost_inner_r2'
    for name, expected in manifest['code_hashes'].items():
        assert sha256(ROOT / 'optedcode' / name) == expected, name
    assert sha256(ROOT / 'data' / 'EST_clean.csv') == manifest['source_sha256']
    outer = pd.read_csv(result_dir / 'outer_metrics.csv')
    predictions = pd.read_csv(result_dir / 'outer_predictions.csv')
    candidates = pd.read_csv(result_dir / 'inner_candidate_scores.csv')
    partitions = pd.read_csv(result_dir / 'outer_test_partitions.csv')
    configurations = [json.loads(line) for line in
                      (result_dir / 'selected_configurations.jsonl').read_text(encoding='utf-8').splitlines()]
    space = RawFeatureSpace('gap', generated_dir=GENERATED)
    rows = np.arange(len(space.y))
    splits = random_train_test_splits(space)
    n_selected = manifest['total_candidate_count']
    assert len(candidates) == n_selected * 10
    assert len(configurations) == 10 == len(outer)
    expected_candidates = [{'params': combination, 'search_stage': 'sampled'}
                           for combination in sampled_candidates(N_CANDIDATES, SEED + 70003)]
    champions = oracle_champions()
    expected_candidates.extend([{'params': champion['params'], 'search_stage': 'oracle_champion',
                                 'champion_stage': champion['search_stage'],
                                 'champion_candidate': champion['candidate'],
                                 'oracle_mean_R2': champion['oracle_mean_R2']} for champion in champions])
    assert len(expected_candidates) == n_selected
    expected_keys = [canonical(item['params']) for item in expected_candidates]
    split0 = candidates[candidates.split == 0].reset_index(drop=True)
    for index, key in enumerate(expected_keys):
        assert split0.params_json.iloc[index] == key, index
    sampled_keys = expected_keys[:N_CANDIDATES]
    assert len(set(sampled_keys)) == len(sampled_keys)
    champion_keys = expected_keys[N_CANDIDATES:]
    assert sorted(champion_keys) == sorted(split0.params_json.iloc[N_CANDIDATES:].tolist())
    n_champions = len(champions)
    for split_id, (train, test) in enumerate(splits):
        assert not set(space.groups[train]) & set(space.groups[test])
        split_candidates = candidates[candidates.split == split_id].reset_index(drop=True)
        assert len(split_candidates) == n_selected
        best_index = int(np.argmax(split_candidates.inner_mean_R2.to_numpy()))
        split_row = outer[outer.split == split_id].iloc[0]
        assert split_row.chosen_index == best_index, (split_id, split_row.chosen_index, best_index)
        assert split_row.chosen_by == 'inner_R2'
        champion_mask = split_candidates.search_stage == 'oracle_champion'
        best_is_champion = bool(champion_mask.iloc[best_index])
        champion_rank = int(np.where(champion_mask)[0][0]) if best_is_champion else None
        pipeline = make_raw_pipeline(space, SEED + split_id).set_params(
            **expected_candidates[best_index]['params'])
        pipeline.fit(np.asarray(train, dtype=int), space.y[train])
        test_prediction = pipeline.predict(np.asarray(test, dtype=int))
        saved = predictions[predictions.split == split_id].sort_values('row_index')
        np.testing.assert_array_equal(saved.row_index.to_numpy(), np.asarray(test, dtype=int))
        np.testing.assert_allclose(saved.predicted.to_numpy(), test_prediction, rtol=1e-9, atol=1e-10)
        test_metric = metrics(space.y[test], test_prediction)
        np.testing.assert_allclose([split_row.test_R2, split_row.test_MAE, split_row.test_RMSE],
                                   [test_metric['r2'], test_metric['mae'], test_metric['rmse']],
                                   rtol=1e-10, atol=1e-10)
        train_prediction = pipeline.predict(np.asarray(train, dtype=int))
        train_metric = metrics(space.y[train], train_prediction)
        print(f'Validated inner R2 split {split_id + 1}/10; chosen index {best_index + 1}/{n_selected}',
              flush=True)
    chosen_stages = []
    for split_id, (train, test) in enumerate(splits):
        best_row = candidates[(candidates.split == split_id)].nlargest(1, 'inner_mean_R2').iloc[0]
        chosen_stages.append(best_row.search_stage)
    report = {
        'status': 'passed', 'stage': manifest['stage'], 'target': manifest['target'],
        'partial_evaluation': manifest['partial_evaluation'], 'hostname': manifest.get('hostname'),
        'code_source_and_input_hashes_match': True, 'splits': 10,
        'candidate_count_total': n_selected,
        'sampled_candidate_count': N_CANDIDATES, 'oracle_champion_count': n_champions,
        'inner_candidate_rows': len(candidates),
        'deterministic_candidate_list_matches': True,
        'chosen_indices_match_argmax_inner_R2': True,
        'outer_predictions_and_metrics_reproduced': True,
        'splits_chosen_from_sampled_pool': chosen_stages.count('sampled'),
        'splits_chosen_from_oracle_champions': chosen_stages.count('oracle_champion'),
    }
    (result_dir / 'validation_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()