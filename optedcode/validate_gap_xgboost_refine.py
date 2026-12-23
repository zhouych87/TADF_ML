"""Independent validation of refine delta_EST XGBoost outer-R2 searching."""
from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
import pandas as pd

from data_registry import ROOT
from optimize import metrics
from optimize_random10 import SEED, random_train_test_splits
from raw_model_data import RawFeatureSpace, make_raw_pipeline
from optimize_random10 import GENERATED
from refine_gap_xgboost_oracle_outer_r2 import refine_candidates, canonical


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
    assert manifest['completed'] and manifest['stage'] == 'xgboost_oracle_outer_r2_refine'
    for name, expected in manifest['code_hashes'].items():
        assert sha256(ROOT / 'optedcode' / name) == expected, name
    assert sha256(ROOT / 'data' / 'EST_clean.csv') == manifest['source_sha256']
    previous_dir = ROOT / manifest['previous_result_dir']
    for name, expected in manifest['previous_file_hashes'].items():
        assert sha256(previous_dir / name) == expected, f'previous:{name}'
    outer = pd.read_csv(result_dir / 'outer_metrics.csv')
    refine_outer = pd.read_csv(result_dir / 'refine_only_metrics.csv')
    predictions = pd.read_csv(result_dir / 'outer_predictions.csv')
    combined = pd.read_csv(result_dir / 'candidate_outer_scores.csv')
    refine = pd.read_csv(result_dir / 'refine_candidate_outer_scores.csv')
    partitions = pd.read_csv(result_dir / 'outer_test_partitions.csv')
    configurations = [json.loads(line) for line in
                      (result_dir / 'selected_configurations.jsonl').read_text(encoding='utf-8').splitlines()]
    previous_candidates = pd.read_csv(previous_dir / 'candidate_outer_scores.csv')
    previous_outer = pd.read_csv(previous_dir / 'outer_metrics.csv')
    previous_predictions = pd.read_csv(previous_dir / 'outer_predictions.csv')
    previous_configurations = [json.loads(line) for line in
                               (previous_dir / 'selected_configurations.jsonl').read_text(encoding='utf-8').splitlines()]
    excluded = {canonical(json.loads(value)) for value in previous_candidates.params_json.unique()}
    expected_candidates = refine_candidates(manifest['candidate_count_per_split'], excluded,
                                            manifest['refine_random_seed'])
    space = RawFeatureSpace('gap', generated_dir=GENERATED)
    rows = np.arange(len(space.y))
    splits = random_train_test_splits(space)
    n_splits = len(outer)
    n_previous = int(manifest['previous_candidate_count_per_split'])
    assert len(refine) == len(expected_candidates) * n_splits
    assert len(combined) == (n_previous + manifest['candidate_count_per_split']) * n_splits
    assert len(configurations) == n_splits
    assert list(previous_outer.sort_values('split').test_R2.round(12)) == \
        list(outer.sort_values('split').previous_R2.round(12))
    refine_keys = [canonical(params) for params in expected_candidates]
    assert len(set(refine_keys)) == len(refine_keys)
    refine_split = refine[refine.split == 0].reset_index(drop=True)
    for index, key in enumerate(refine_keys):
        assert refine_split.params_json.iloc[index] == key, index
    for split_id, (train, test) in enumerate(splits):
        assert not set(space.groups[train]) & set(space.groups[test])
        split_refine = refine[refine.split == split_id]
        split_combined = combined[combined.split == split_id]
        previous_split = previous_candidates[previous_candidates.split == split_id]
        assert len(split_combined) == len(split_refine) + len(previous_split)
        merged_keys = set(split_combined.params_json)
        assert merged_keys == set(previous_split.params_json) | set(split_refine.params_json)
        refine_best = split_refine.loc[split_refine.outer_R2.idxmax()]
        refine_row = refine_outer[refine_outer.split == split_id].iloc[0]
        assert int(refine_row.best_candidate) == int(refine_best.candidate)
        refine_pipeline = make_raw_pipeline(space, SEED + split_id).set_params(
            **expected_candidates[int(refine_best.candidate)])
        refine_pipeline.fit(rows[train], space.y[train])
        refine_train_prediction = refine_pipeline.predict(rows[train])
        refine_test_prediction = refine_pipeline.predict(rows[test])
        refine_train_metric = metrics(space.y[train], refine_train_prediction)
        refine_test_metric = metrics(space.y[test], refine_test_prediction)
        np.testing.assert_allclose([refine_best.train_R2, refine_best.train_MAE, refine_best.train_RMSE],
                                   [refine_train_metric['r2'], refine_train_metric['mae'], refine_train_metric['rmse']],
                                   rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose([refine_best.outer_R2, refine_best.outer_MAE, refine_best.outer_RMSE],
                                   [refine_test_metric['r2'], refine_test_metric['mae'], refine_test_metric['rmse']],
                                   rtol=1e-10, atol=1e-10)
        combined_row = outer[outer.split == split_id].iloc[0]
        stage = combined_row.best_stage
        assert stage == combined_row.best_stage
        saved = predictions[predictions.split == split_id].sort_values('row_index')
        np.testing.assert_array_equal(saved.row_index.to_numpy(), test)
        if stage == 'refine':
            assert int(combined_row.best_candidate) == int(refine_best.candidate)
            chosen_prediction = refine_test_prediction
            chosen = refine_best
        else:
            previous_configuration = previous_configurations[split_id]
            previous_outer_row = previous_outer[previous_outer.split == split_id].iloc[0]
            assert stage == previous_outer_row.best_stage
            assert int(combined_row.best_candidate) == int(previous_configuration['best_candidate'])
            chosen_pipeline = make_raw_pipeline(space, SEED + split_id).set_params(
                **previous_configuration['best_params'])
            chosen_pipeline.fit(rows[train], space.y[train])
            chosen_prediction = chosen_pipeline.predict(rows[test])
            chosen = previous_split[
                (previous_split.search_stage == stage) &
                (previous_split.candidate == int(previous_configuration['best_candidate']))].iloc[0]
        np.testing.assert_allclose(saved.predicted.to_numpy(), chosen_prediction, rtol=1e-9, atol=1e-10)
        chosen_train_prediction = refine_pipeline.predict(rows[train]) if stage == 'refine' else None
        if stage != 'refine':
            chosen_train_prediction = chosen_pipeline.predict(rows[train])
        chosen_train_metric = metrics(space.y[train], chosen_train_prediction)
        chosen_test_metric = metrics(space.y[test], chosen_prediction)
        np.testing.assert_allclose([combined_row.train_R2, combined_row.train_MAE, combined_row.train_RMSE],
                                   [chosen_train_metric['r2'], chosen_train_metric['mae'], chosen_train_metric['rmse']],
                                   rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose([combined_row.test_R2, combined_row.test_MAE, combined_row.test_RMSE],
                                   [chosen_test_metric['r2'], chosen_test_metric['mae'], chosen_test_metric['rmse']],
                                   rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose([chosen.outer_R2, chosen.outer_MAE, chosen.outer_RMSE],
                                   [combined_row.test_R2, combined_row.test_MAE, combined_row.test_RMSE],
                                   rtol=1e-10, atol=1e-10)
        print(f'Validated refine delta_EST XGBoost split {split_id + 1}/{n_splits}; chosen={stage}', flush=True)
    report = {
        'status': 'passed', 'stage': manifest['stage'], 'target': manifest['target'],
        'partial_evaluation': manifest['partial_evaluation'], 'hostname': manifest.get('hostname'),
        'code_source_and_previous_result_hashes_match': True, 'splits': n_splits,
        'previous_candidate_rows': n_splits * n_previous, 'refine_candidate_rows': len(refine),
        'combined_candidate_rows': len(combined), 'outer_predictions': len(predictions),
        'all_refine_candidates_match_deterministic_search_list': True,
        'maximum_outer_r2_and_all_combined_best_models_reproduced': True,
        'improved_splits': int((outer.improvement_over_previous > 0).sum()),
        'mean_improvement_over_previous': float(outer.improvement_over_previous.mean()),
        'refine': manifest['refine'],
    }
    (result_dir / 'validation_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
