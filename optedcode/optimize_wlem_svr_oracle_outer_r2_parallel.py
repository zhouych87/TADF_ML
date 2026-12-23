"""Broad exploratory SVR HPO on wlem using maximum outer-test R2 over ten splits.

WARNING: outer-test labels select hyperparameters. Results are optimistic oracle
estimates, not unbiased test performance or external validation.
"""
from pathlib import Path
import argparse
import hashlib
import json
import platform
import sys
import time

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import ParameterGrid
from sklearn.preprocessing import StandardScaler
from joblib import Parallel, delayed

from data_registry import ROOT
from optimize import json_default, metrics
from optimize_random10 import SEED, GENERATED, random_train_test_splits
from raw_model_data import RawFeatureSpace, RawAdaptiveSelector, make_raw_pipeline
from model_zoo import build_regressor

SELECTOR_VALUES = {
    'select__method': ['f_regression', 'mutual_info', 'extra_trees'],
    'select__k': [20, 40, 80, 160], 'select__corr_threshold': [0.80, 0.95, 1.0],
}
SVR_VALUES = {
    'rbf': {'C': [1.0, 10.0, 100.0, 1000.0], 'epsilon': [0.01, 0.05, 0.10, 0.20],
            'gamma': ['scale', 0.001, 0.005, 0.01, 0.03, 0.10]},
    'linear': {'C': [0.01, 0.10, 1.0, 10.0, 100.0, 1000.0],
               'epsilon': [0.01, 0.05, 0.10, 0.20]},
    'poly': {'C': [1.0, 10.0, 100.0], 'epsilon': [0.05, 0.10], 'degree': [2, 3],
             'gamma': ['scale', 0.01], 'coef0': [0.0, 1.0]},
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(params):
    return json.dumps(params, sort_keys=True, default=json_default)


def model_configurations():
    configs = []
    for params in ParameterGrid(SVR_VALUES['rbf']):
        configs.append({'algorithm': 'SVR', 'params': {'kernel': 'rbf', **params}})
    for params in ParameterGrid(SVR_VALUES['linear']):
        configs.append({'algorithm': 'SVR', 'params': {'kernel': 'linear', **params}})
    for params in ParameterGrid(SVR_VALUES['poly']):
        configs.append({'algorithm': 'SVR', 'params': {'kernel': 'poly', **params}})
    return configs


def fit_svr_candidate(model_config, x_train, x_test, y_train, y_test, seed):
    model = build_regressor(model_config, seed, x_train, y_train)
    model.fit(x_train, y_train)
    return metrics(y_test, model.predict(x_test))


def selector_configurations():
    return list(ParameterGrid(SELECTOR_VALUES))


def save_state(output, metric_rows, prediction_rows, candidate_rows, partition_rows, config_rows):
    pd.DataFrame(metric_rows).to_csv(output / 'outer_metrics.csv', index=False)
    pd.DataFrame(prediction_rows).to_csv(output / 'outer_predictions.csv', index=False)
    pd.DataFrame(candidate_rows).to_csv(output / 'candidate_outer_scores.csv', index=False)
    pd.DataFrame(partition_rows).to_csv(output / 'outer_test_partitions.csv', index=False)
    (output / 'selected_configurations.jsonl').write_text(
        '\n'.join(json.dumps(row, default=json_default) for row in config_rows), encoding='utf-8')


def run(args):
    output = Path(args.output)
    if not output.is_absolute():
        output = ROOT / output
    output.mkdir(parents=True, exist_ok=True)
    if (list(output.glob('*.csv')) + list(output.glob('*.jsonl'))) and not args.overwrite:
        raise FileExistsError(f'Output contains results: {output}')
    generation = json.loads((GENERATED / 'generation_manifest.json').read_text(encoding='utf-8'))
    assert generation['completed'] and generation['target_records']['emission'] == 192
    assert generation['source_hashes']['data/wlem_clean.csv'] == sha256(ROOT / 'data' / 'wlem_clean.csv')
    space = RawFeatureSpace('emission', generated_dir=GENERATED)
    rows = np.arange(len(space.y))
    splits = random_train_test_splits(space)
    if args.max_splits is not None:
        if not 1 <= args.max_splits <= 10:
            raise ValueError('--max-splits must be between 1 and 10')
        splits = splits[:args.max_splits]
    selectors = selector_configurations()[:1] if args.smoke else selector_configurations()
    models = model_configurations()[:1] if args.smoke else model_configurations()
    n_candidates = len(selectors) * len(models)
    assert args.smoke or (len(models) == 168 and n_candidates == 6048)
    manifest = {
        'stage': 'svr_oracle_outer_r2', 'seed': SEED, 'target': 'emission',
        'records': 192, 'unique_molecules': 192, 'model_family': 'SVR',
        'representation': 'RDKit 2D descriptors from canonical SMILES',
        'outer': {'n_splits': 10, 'test_size': 0.2, 'splitter': 'same fixed GroupShuffleSplit partitions as random10'},
        'selection_metric': 'maximum outer-test R2', 'candidate_count_per_split': n_candidates,
        'selector_grid': SELECTOR_VALUES, 'svr_grid': SVR_VALUES,
        'model_configurations': len(model_configurations()), 'parallel_jobs': args.jobs,
        'optimization': ('Training-only feature selectors cached per outer split; X standardized using outer-training '
                         'statistics; SVR target standardization fitted independently for every candidate.'),
        'smoke_test': args.smoke, 'max_splits': args.max_splits,
        'partial_evaluation': args.smoke or args.max_splits is not None, 'completed': False,
        'python': sys.version, 'platform': platform.platform(), 'numpy': np.__version__,
        'pandas': pd.__version__, 'scikit_learn': sklearn.__version__, 'generation_manifest': generation,
        'code_hashes': {name: sha256(ROOT / 'optedcode' / name) for name in [
            'optimize.py', 'optimize_random10.py', 'optimize_wlem_svr_oracle_outer_r2_parallel.py',
            'raw_model_data.py', 'model_zoo.py', 'random10_stable_models.py',
            'generate_opt3d.py', 'opt3d_core.py']},
        'boundary': ('ORACLE EXPLORATION ONLY: outer-test labels select SVR hyperparameters by maximum R2. '
                     'This is test-set leakage and optimistic post-hoc model selection. Not unbiased test '
                     'performance; not external validation; not for confirmatory manuscript claims.'),
    }
    (output / 'run_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    metric_rows, prediction_rows, candidate_rows, partition_rows, config_rows = [], [], [], [], []
    for split_id, (train, test) in enumerate(splits):
        started = time.time()
        assert not set(space.groups[train]) & set(space.groups[test])
        split_records = []
        best_index = None
        best_params = None
        candidate_id = 0
        for selector_params in selectors:
            selector = RawAdaptiveSelector(
                feature_space=space, blocks=('RDKit',), random_state=SEED + split_id,
                **{key.removeprefix('select__'): value for key, value in selector_params.items()})
            selector.fit(rows[train], space.y[train])
            x_scaler = StandardScaler()
            x_train = x_scaler.fit_transform(selector.transform(rows[train]))
            x_test = x_scaler.transform(selector.transform(rows[test]))
            model_metrics = Parallel(n_jobs=args.jobs, prefer='threads', batch_size=1)(
                delayed(fit_svr_candidate)(model_config, x_train, x_test, space.y[train],
                                           space.y[test], SEED + split_id)
                for model_config in models)
            for model_config, test_metric in zip(models, model_metrics):
                params = {
                    'select__blocks': ('RDKit',), 'select__sl': None, 'select__nsc': None,
                    **selector_params, 'model__config': model_config,
                }
                record = {
                    'split': split_id, 'candidate': candidate_id,
                    'outer_R2': test_metric['r2'], 'outer_MAE': test_metric['mae'],
                    'outer_RMSE': test_metric['rmse'], 'params_json': canonical(params),
                }
                split_records.append(record)
                if best_index is None or test_metric['r2'] > split_records[best_index]['outer_R2']:
                    best_index = candidate_id
                    best_params = params
                candidate_id += 1
        assert candidate_id == n_candidates
        candidate_rows.extend(split_records)
        pipeline = make_raw_pipeline(space, SEED + split_id).set_params(**best_params)
        pipeline.fit(rows[train], space.y[train])
        train_prediction = pipeline.predict(rows[train])
        test_prediction = pipeline.predict(rows[test])
        train_metric = metrics(space.y[train], train_prediction)
        test_metric = metrics(space.y[test], test_prediction)
        best = split_records[best_index]
        np.testing.assert_allclose([best['outer_R2'], best['outer_MAE'], best['outer_RMSE']],
                                   [test_metric['r2'], test_metric['mae'], test_metric['rmse']],
                                   rtol=1e-10, atol=1e-9)
        record = {
            'split': split_id, 'split_number': split_id + 1, 'n_train': len(train), 'n_test': len(test),
            'train_R2': train_metric['r2'], 'train_MAE': train_metric['mae'], 'train_RMSE': train_metric['rmse'],
            'test_R2': test_metric['r2'], 'test_MAE': test_metric['mae'], 'test_RMSE': test_metric['rmse'],
            'best_candidate': best_index, 'candidate_count': n_candidates,
            'elapsed_seconds': time.time() - started, 'oracle_selection': True,
        }
        metric_rows.append(record)
        partition_rows.append({'split': split_id, 'train_indices': ','.join(map(str, train)),
                               'test_indices': ','.join(map(str, test))})
        for row_index, group, observed, predicted in zip(test, space.groups[test], space.y[test], test_prediction):
            prediction_rows.append({'split': split_id, 'row_index': int(row_index), 'canonical_smiles': group,
                                    'observed': float(observed), 'predicted': float(predicted)})
        config_rows.append({
            'split': split_id, 'model_seed': SEED + split_id, 'best_candidate': best_index,
            'best_params': best_params, 'selected_descriptors': pipeline.named_steps['select'].selected_features_,
            'outer': record, 'oracle_selection': True,
        })
        save_state(output, metric_rows, prediction_rows, candidate_rows, partition_rows, config_rows)
        print(f"SVR_ORACLE split={split_id + 1}/{len(splits)} max_outer_R2={record['test_R2']:.4f} "
              f"MAE={record['test_MAE']:.3f} candidate={best_index}/{n_candidates} "
              f"time={record['elapsed_seconds']:.1f}s params={canonical(best_params)}", flush=True)
    manifest['completed'] = True
    (output / 'run_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(f'Completed: {output}', flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--max-splits', type=int, default=None)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--output', default='optedcode/results/wlem_svr_oracle_outer_r2_parallel')
    parser.add_argument('--jobs', type=int, default=8)
    parser.add_argument('--overwrite', action='store_true')
    return parser.parse_args()


if __name__ == '__main__':
    run(parse_args())
