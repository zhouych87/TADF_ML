"""SVR HPO for wlem by maximum inner-CV R2 over ten fixed outer splits.

The outer test partition never participates in feature selection, scaling,
hyperparameter selection, or model fitting. The broad SVR grid is shared with
the separate outer-R2 oracle experiment to enable same-candidate comparisons.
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
from joblib import parallel_backend
from sklearn.model_selection import GridSearchCV, GroupKFold, ParameterGrid

from data_registry import ROOT
from optimize import json_default, metrics
from optimize_random10 import SEED, GENERATED, random_train_test_splits
from raw_model_data import RawFeatureSpace, make_raw_pipeline
from optimize_wlem_svr_oracle_outer_r2_parallel import SELECTOR_VALUES, SVR_VALUES, model_configurations


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parameter_grid(smoke=False):
    selectors = list(ParameterGrid(SELECTOR_VALUES))[:1] if smoke else list(ParameterGrid(SELECTOR_VALUES))
    models = model_configurations()[:1] if smoke else model_configurations()
    return [{key: [value] for key, value in {
        'select__blocks': ('RDKit',), 'select__sl': None, 'select__nsc': None,
        **selector, 'model__config': model}.items()} for selector in selectors for model in models]


def save_state(output, metric_rows, prediction_rows, candidate_rows, partition_rows, config_rows):
    pd.DataFrame(metric_rows).to_csv(output / 'outer_metrics.csv', index=False)
    pd.DataFrame(prediction_rows).to_csv(output / 'outer_predictions.csv', index=False)
    pd.DataFrame(candidate_rows).to_csv(output / 'inner_candidate_scores.csv', index=False)
    pd.DataFrame(partition_rows).to_csv(output / 'outer_test_partitions.csv', index=False)
    (output / 'selected_configurations.jsonl').write_text(
        '\n'.join(json.dumps(row, default=json_default) for row in config_rows), encoding='utf-8')


def run(args):
    if args.jobs < 1:
        raise ValueError('--jobs must be positive')
    output = Path(args.output)
    if not output.is_absolute():
        output = ROOT / output
    output.mkdir(parents=True, exist_ok=True)
    if (list(output.glob('*.csv')) + list(output.glob('*.jsonl'))) and not args.overwrite:
        raise FileExistsError(f'Output contains results: {output}')
    generation = json.loads((GENERATED / 'generation_manifest.json').read_text(encoding='utf-8'))
    assert generation['completed'] and generation['target_records']['emission'] == 192
    assert generation['source_hashes']['data/wlem_clean.csv'] == sha256(ROOT / 'data' / 'wlem_clean.csv')
    grid = parameter_grid(args.smoke)
    assert len(grid) == (1 if args.smoke else 6048)
    manifest = {
        'stage': 'svr_inner_r2', 'seed': SEED, 'target': 'emission',
        'records': 192, 'unique_molecules': 192, 'model_family': 'SVR',
        'representation': 'RDKit 2D descriptors from canonical SMILES',
        'outer': {'n_splits': 10, 'test_size': 0.2, 'splitter': 'same fixed GroupShuffleSplit partitions as random10'},
        'inner': {'folds': 3, 'splitter': 'shuffled GroupKFold', 'search': 'exhaustive GridSearchCV',
                  'scoring': ['r2', 'neg_mean_squared_error', 'neg_mean_absolute_error'], 'refit': 'r2'},
        'selection_metric': 'maximum mean inner-CV R2; outer test not used for selection',
        'candidate_count_per_split': len(grid), 'selector_grid': SELECTOR_VALUES, 'svr_grid': SVR_VALUES,
        'parallel_jobs': args.jobs, 'smoke_test': args.smoke, 'max_splits': args.max_splits,
        'partial_evaluation': args.smoke or args.max_splits is not None, 'completed': False,
        'python': sys.version, 'platform': platform.platform(), 'numpy': np.__version__,
        'pandas': pd.__version__, 'scikit_learn': sklearn.__version__, 'generation_manifest': generation,
        'code_hashes': {name: sha256(ROOT / 'optedcode' / name) for name in [
            'optimize.py', 'optimize_random10.py', 'optimize_wlem_svr_inner_r2.py',
            'optimize_wlem_svr_oracle_outer_r2_parallel.py', 'raw_model_data.py', 'model_zoo.py',
            'random10_stable_models.py', 'generate_opt3d.py', 'opt3d_core.py']},
        'boundary': ('Outer test partitions do not select candidates. The SVR family and broad grid were developed '
                     'post hoc on these repeated splits; this is not independent external validation.'),
    }
    (output / 'run_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    space = RawFeatureSpace('emission', generated_dir=GENERATED)
    rows = np.arange(len(space.y))
    splits = random_train_test_splits(space)
    if args.max_splits is not None:
        if not 1 <= args.max_splits <= 10:
            raise ValueError('--max-splits must be between 1 and 10')
        splits = splits[:args.max_splits]
    metric_rows, prediction_rows, candidate_rows, partition_rows, config_rows = [], [], [], [], []
    for split_id, (train, test) in enumerate(splits):
        started = time.time()
        assert not set(space.groups[train]) & set(space.groups[test])
        inner = list(GroupKFold(n_splits=3, shuffle=True, random_state=SEED + 100 + split_id)
                     .split(train, space.y[train], space.groups[train]))
        search = GridSearchCV(
            make_raw_pipeline(space, SEED + split_id), grid,
            scoring={'mse': 'neg_mean_squared_error', 'mae': 'neg_mean_absolute_error', 'r2': 'r2'},
            refit='r2', cv=inner, n_jobs=args.jobs, error_score='raise', return_train_score=False)
        with parallel_backend('threading', n_jobs=args.jobs):
            search.fit(rows[train], space.y[train])
        assert len(search.cv_results_['params']) == len(grid)
        for index, params in enumerate(search.cv_results_['params']):
            candidate_rows.append({
                'split': split_id, 'candidate': index,
                'rank_r2': int(search.cv_results_['rank_test_r2'][index]),
                'inner_r2': float(search.cv_results_['mean_test_r2'][index]),
                'inner_mse': float(-search.cv_results_['mean_test_mse'][index]),
                'inner_mae': float(-search.cv_results_['mean_test_mae'][index]),
                'params_json': json.dumps(params, default=json_default),
            })
        best = search.best_estimator_
        train_prediction = best.predict(rows[train])
        test_prediction = best.predict(rows[test])
        train_metric = metrics(space.y[train], train_prediction)
        test_metric = metrics(space.y[test], test_prediction)
        record = {
            'split': split_id, 'split_number': split_id + 1, 'n_train': len(train), 'n_test': len(test),
            'train_R2': train_metric['r2'], 'train_MAE': train_metric['mae'], 'train_RMSE': train_metric['rmse'],
            'test_R2': test_metric['r2'], 'test_MAE': test_metric['mae'], 'test_RMSE': test_metric['rmse'],
            'best_inner_R2': float(search.best_score_),
            'best_inner_MSE': float(-search.cv_results_['mean_test_mse'][search.best_index_]),
            'best_inner_MAE': float(-search.cv_results_['mean_test_mae'][search.best_index_]),
            'best_candidate': int(search.best_index_), 'candidate_count': len(grid),
            'elapsed_seconds': time.time() - started, 'oracle_selection': False,
        }
        metric_rows.append(record)
        partition_rows.append({'split': split_id, 'train_indices': ','.join(map(str, train)),
                               'test_indices': ','.join(map(str, test))})
        for row_index, group, observed, predicted in zip(test, space.groups[test], space.y[test], test_prediction):
            prediction_rows.append({'split': split_id, 'row_index': int(row_index), 'canonical_smiles': group,
                                    'observed': float(observed), 'predicted': float(predicted)})
        config_rows.append({
            'split': split_id, 'model_seed': SEED + split_id, 'best_candidate': int(search.best_index_),
            'best_params': search.best_params_, 'selected_descriptors': best.named_steps['select'].selected_features_,
            'outer': record, 'selection_metric': 'maximum inner-CV R2', 'oracle_selection': False,
        })
        save_state(output, metric_rows, prediction_rows, candidate_rows, partition_rows, config_rows)
        print(f"SVR_INNER split={split_id + 1}/{len(splits)} inner_R2={record['best_inner_R2']:.4f} "
              f"test_R2={record['test_R2']:.4f} MAE={record['test_MAE']:.3f} "
              f"candidate={search.best_index_}/{len(grid)} time={record['elapsed_seconds']:.1f}s", flush=True)
    manifest['completed'] = True
    (output / 'run_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(f'Completed: {output}', flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--max-splits', type=int, default=None)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--jobs', type=int, default=8)
    parser.add_argument('--output', default='optedcode/results/wlem_svr_inner_r2')
    parser.add_argument('--overwrite', action='store_true')
    return parser.parse_args()


if __name__ == '__main__':
    run(parse_args())
