"""Independent validation of maximum-inner-R2 wlem candidate selection."""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

from data_registry import ROOT
from optimize import metrics
from optimize_random10 import GENERATED, random_train_test_splits
from raw_model_data import RawFeatureSpace, make_raw_pipeline

RESULT = ROOT / 'optedcode' / 'results' / 'wlem_extratrees_inner_r2'


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(params):
    return json.dumps(params, sort_keys=True)


manifest = json.loads((RESULT / 'run_manifest.json').read_text(encoding='utf-8'))
assert manifest['completed']
for name, expected in manifest['code_hashes'].items():
    assert sha256(ROOT / 'optedcode' / name) == expected, name
assert sha256(ROOT / 'data' / 'wlem_clean.csv') == manifest['generation_manifest']['source_hashes']['data/wlem_clean.csv']
outer = pd.read_csv(RESULT / 'outer_metrics.csv')
predictions = pd.read_csv(RESULT / 'outer_predictions.csv')
candidates = pd.read_csv(RESULT / 'candidate_inner_r2_union.csv')
partitions = pd.read_csv(RESULT / 'outer_test_partitions.csv')
configurations = [json.loads(line) for line in
                  (RESULT / 'selected_configurations.jsonl').read_text(encoding='utf-8').splitlines()]
space = RawFeatureSpace('emission', generated_dir=GENERATED)
rows = np.arange(len(space.y))
splits = random_train_test_splits(space)
assert len(outer) == len(configurations) == len(partitions) == len(splits) == 10
assert len(candidates) == sum(manifest['candidate_counts'][str(i)] for i in range(10))
for split_id, (train, test) in enumerate(splits):
    configuration = configurations[split_id]
    split_candidates = candidates[candidates.split == split_id]
    assert len(split_candidates) == manifest['candidate_counts'][str(split_id)]
    selected = split_candidates[split_candidates.selected]
    assert len(selected) == 1
    best = selected.iloc[0]
    assert best.candidate == configuration['best_candidate']
    assert canonical(json.loads(best.params_json)) == canonical(configuration['best_params'])
    np.testing.assert_allclose(best.inner_R2, split_candidates.inner_R2.max(), rtol=0, atol=1e-12)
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
                               [train_metric['r2'], train_metric['mae'], train_metric['rmse']], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose([row.test_R2, row.test_MAE, row.test_RMSE],
                               [test_metric['r2'], test_metric['mae'], test_metric['rmse']], rtol=1e-10, atol=1e-10)
    print(f'Validated inner-R2 split {split_id + 1}/10', flush=True)
report = {'status': 'passed', 'stage': manifest['stage'], 'splits': 10,
          'candidate_rows': len(candidates), 'outer_predictions': len(predictions),
          'maximum_inner_r2_and_all_best_models_reproduced': True, 'boundary': manifest['boundary']}
(RESULT / 'validation_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
print(json.dumps(report, indent=2))
print(outer[['test_R2', 'test_MAE', 'test_RMSE']].agg(['mean', 'std']).to_string())
