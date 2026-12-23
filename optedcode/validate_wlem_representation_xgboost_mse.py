"""Independent validation of λem OPT3D/MGFP XGBoost MSE HPO outputs."""
from pathlib import Path
import argparse
import hashlib
import json
import os

# Match the thread limits used by the optimizer so numerical ties in feature
# selection are resolved identically during independent refits.
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('NUMEXPR_NUM_THREADS', '1')

import numpy as np
import pandas as pd

from data_registry import ROOT
from optimize import metrics
from optimize_random10 import GENERATED, random_train_test_splits, SEED
from raw_model_data import RawFeatureSpace, make_raw_pipeline
from optimize_wlem_representation_xgboost_mse import (
    N_CANDIDATES, TARGET_SPECS, canonical, sampled_candidates,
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
    target = manifest['target']
    spec = TARGET_SPECS[target]
    expected_stage = f"{target}_{manifest['representation_key']}_xgboost_{manifest['selection']}"
    assert manifest['completed'] and manifest['stage'] == expected_stage
    assert manifest['records'] == spec['records']
    assert not manifest['partial_evaluation']
    for name, expected in manifest['code_hashes'].items():
        assert sha256(ROOT / 'optedcode' / name) == expected, name
    assert sha256(ROOT / 'data' / spec['source_file']) == manifest['source_sha256']
    assert sha256(ROOT / 'data' / spec['source_file']) == manifest['generation_manifest']['source_hashes'][f"data/{spec['source_file']}"]
    assert sha256(GENERATED / 'descriptors.npy') == manifest['generation_manifest']['descriptor_sha256']
    assert sha256(GENERATED / 'raw_record_map.csv') == manifest['generation_manifest']['record_map_sha256']

    outer = pd.read_csv(result_dir / 'outer_metrics.csv')
    predictions = pd.read_csv(result_dir / 'outer_predictions.csv')
    candidate_file = ('inner_candidate_scores.csv' if manifest['selection'] == 'inner_mse'
                      else 'candidate_outer_scores.csv')
    candidates = pd.read_csv(result_dir / candidate_file)
    partitions = pd.read_csv(result_dir / 'outer_test_partitions.csv')
    configurations = [json.loads(line) for line in
                      (result_dir / 'selected_configurations.jsonl').read_text(encoding='utf-8').splitlines()]
    space = RawFeatureSpace(target, generated_dir=GENERATED)
    splits = random_train_test_splits(space)
    expected_candidates = sampled_candidates(manifest['representation_key'], N_CANDIDATES)
    expected_keys = [canonical(params) for params in expected_candidates]

    assert len(splits) == len(outer) == len(configurations) == len(partitions) == 10
    assert len(candidates) == 10 * N_CANDIDATES
    assert manifest['candidate_count_per_split'] == N_CANDIDATES
    for split_id in range(10):
        split_candidates = candidates[candidates.split == split_id].sort_values('candidate')
        assert split_candidates.params_json.tolist() == expected_keys

    objective_column = 'inner_mean_MSE' if manifest['selection'] == 'inner_mse' else 'outer_MSE'
    for split_id, (train, test) in enumerate(splits):
        assert not set(space.groups[train]) & set(space.groups[test])
        configuration = configurations[split_id]
        assert configuration['split'] == split_id
        assert configuration['chosen_by'] == manifest['selection']
        split_candidates = candidates[candidates.split == split_id]
        chosen_index = int(split_candidates[objective_column].idxmin())
        chosen_candidate = int(candidates.loc[chosen_index, 'candidate'])
        assert configuration['chosen_index'] == chosen_candidate
        row = outer[outer.split == split_id].iloc[0]
        assert row.chosen_index == chosen_candidate and row.chosen_by == manifest['selection']
        assert canonical(configuration['best_params']) == expected_keys[chosen_candidate]

        pipeline = make_raw_pipeline(space, configuration['model_seed']).set_params(
            **configuration['best_params'])
        pipeline.fit(np.asarray(train, dtype=int), space.y[train])
        assert pipeline.named_steps['select'].selected_features_ == configuration['selected_descriptors']
        prediction = pipeline.predict(np.asarray(test, dtype=int))
        saved = predictions[predictions.split == split_id].sort_values('row_index')
        np.testing.assert_array_equal(saved.row_index.to_numpy(), np.asarray(test, dtype=int))
        np.testing.assert_allclose(saved.predicted.to_numpy(), prediction, rtol=1e-9, atol=1e-10)
        test_metric = metrics(space.y[test], prediction)
        np.testing.assert_allclose([row.test_R2, row.test_MAE, row.test_RMSE],
                                   [test_metric['r2'], test_metric['mae'], test_metric['rmse']],
                                   rtol=1e-10, atol=1e-10)
        candidate_row = candidates[(candidates.split == split_id) &
                                   (candidates.candidate == chosen_candidate)].iloc[0]
        np.testing.assert_allclose(candidate_row.outer_MSE, row.test_MSE, rtol=1e-10, atol=1e-10)
        print(f"Validated {expected_stage} split {split_id + 1}/10; chosen {chosen_candidate + 1}/{N_CANDIDATES}",
              flush=True)

    report = {
        'status': 'passed', 'stage': expected_stage, 'target': target,
        'partial_evaluation': False, 'hostname': manifest.get('hostname'),
        'code_source_and_input_hashes_match': True,
        'splits': 10, 'candidate_rows': len(candidates),
        'candidate_count_per_split': N_CANDIDATES,
        'deterministic_candidate_list_matches': True,
        'selection': manifest['selection'],
        'minimum_selection_objective_and_best_models_reproduced': True,
        'outer_predictions_and_metrics_reproduced': True,
        'oracle_selection': manifest['oracle_selection'],
        'boundary': manifest['boundary'],
    }
    (result_dir / 'validation_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
