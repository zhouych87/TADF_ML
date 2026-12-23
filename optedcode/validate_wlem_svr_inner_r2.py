"""Independently validate SVR maximum-inner-R2 selection and outer predictions."""
from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import cross_validate, GroupKFold

from data_registry import ROOT
from optimize import metrics
from optimize_random10 import GENERATED, random_train_test_splits
from raw_model_data import RawFeatureSpace, make_raw_pipeline


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(params):
    return json.dumps(params, sort_keys=True)


def validate(result_dir):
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
    assert len(candidates) == outer.candidate_count.sum()
    for split_id, (train, test) in enumerate(splits):
        configuration = configurations[split_id]
        split_candidates = candidates[candidates.split == split_id]
        assert len(split_candidates) == outer.iloc[split_id].candidate_count
        best = split_candidates[split_candidates.candidate == configuration['best_candidate']].iloc[0]
        assert canonical(json.loads(best.params_json)) == canonical(configuration['best_params'])
        np.testing.assert_allclose(best.inner_r2, split_candidates.inner_r2.max(), rtol=0, atol=1e-12)
        assert not set(space.groups[train]) & set(space.groups[test])
        inner = list(GroupKFold(n_splits=3, shuffle=True, random_state=configuration['model_seed'] + 100)
                     .split(train, space.y[train], space.groups[train]))
        cv = cross_validate(make_raw_pipeline(space, configuration['model_seed']).set_params(**configuration['best_params']),
                            rows[train], space.y[train], cv=inner,
                            scoring={'r2': 'r2', 'mse': 'neg_mean_squared_error', 'mae': 'neg_mean_absolute_error'})
        np.testing.assert_allclose(
            [best.inner_r2, best.inner_mse, best.inner_mae],
            [cv['test_r2'].mean(), -cv['test_mse'].mean(), -cv['test_mae'].mean()], rtol=1e-10, atol=1e-10)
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
                                   [train_metric['r2'], train_metric['mae'], train_metric['rmse']], rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose([row.test_R2, row.test_MAE, row.test_RMSE],
                                   [test_metric['r2'], test_metric['mae'], test_metric['rmse']], rtol=1e-10, atol=1e-10)
        print(f'Validated SVR inner-R2 split {split_id + 1}/{len(splits)}', flush=True)
    report = {'status': 'passed', 'stage': manifest['stage'], 'partial_evaluation': manifest['partial_evaluation'],
              'code_and_source_hashes_match': True, 'splits': len(splits), 'candidate_rows': len(candidates),
              'outer_predictions': len(predictions),
              'maximum_inner_r2_selected_candidate_cv_and_all_best_models_reproduced': True,
              'boundary': manifest['boundary']}
    (result_dir / 'validation_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))
    print(outer[['test_R2', 'test_MAE', 'test_RMSE']].agg(['mean', 'std']).to_string())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--result-dir', default='optedcode/results/wlem_svr_inner_r2')
    args = parser.parse_args()
    result = Path(args.result_dir)
    if not result.is_absolute():
        result = ROOT / result
    validate(result)
