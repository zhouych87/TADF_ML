"""Post-hoc focused nested optimization of RDKit + ExtraTrees for wlem.

The model family was selected after inspecting earlier outer results. All model
hyperparameters and descriptor selection are nevertheless chosen using only
inner training folds. Outer test R2 values are reported for every fixed split,
never used for tuning and never cherry-picked.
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
from sklearn.model_selection import GroupKFold, ParameterSampler, RandomizedSearchCV

from data_registry import ROOT
from optimize import json_default, metrics
from optimize_random10 import SEED, GENERATED, random_train_test_splits
from raw_model_data import RawFeatureSpace, make_raw_pipeline

MODEL_CONFIGS = [
    {'algorithm': 'ExtraTrees', 'params': {
        'n_estimators': n_estimators, 'max_features': max_features,
        'min_samples_leaf': min_samples_leaf, 'max_depth': max_depth,
        'min_samples_split': min_samples_split}}
    for n_estimators in [300, 500]
    for max_features in [0.3, 0.5, 0.7, 1.0, 'sqrt']
    for min_samples_leaf in [1, 2, 3, 4, 6, 8]
    for max_depth in [None, 8, 16, 24]
    for min_samples_split in [2, 5, 10]
]
ANCHOR = {
    'select__blocks': ('RDKit',), 'select__sl': None, 'select__nsc': None,
    'select__method': 'f_regression', 'select__k': 80, 'select__corr_threshold': 0.95,
    'model__config': {'algorithm': 'ExtraTrees', 'params': {
        'n_estimators': 300, 'max_features': 0.7, 'min_samples_leaf': 2,
        'max_depth': None, 'min_samples_split': 2}},
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def focused_search_space(n_iter, seed):
    space = {
        'select__blocks': [('RDKit',)], 'select__sl': [None], 'select__nsc': [None],
        'select__method': ['f_regression', 'mutual_info', 'extra_trees'],
        'select__k': [20, 40, 60, 80, 100, 120, 160, 200],
        'select__corr_threshold': [0.80, 0.90, 0.95, 1.0],
        'model__config': MODEL_CONFIGS,
    }
    sampled = [ANCHOR] + list(ParameterSampler(space, n_iter=n_iter - 1, random_state=seed))
    return [{key: [value] for key, value in params.items()} for params in sampled]


def save_state(output, metric_rows, prediction_rows, candidate_rows, partition_rows, config_rows):
    pd.DataFrame(metric_rows).to_csv(output / 'outer_metrics.csv', index=False)
    pd.DataFrame(prediction_rows).to_csv(output / 'outer_predictions.csv', index=False)
    pd.DataFrame(candidate_rows).to_csv(output / 'inner_candidate_scores.csv', index=False)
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
    assert generation['descriptor_sha256'] == sha256(GENERATED / 'descriptors.npy')
    assert generation['record_map_sha256'] == sha256(GENERATED / 'raw_record_map.csv')
    assert generation['source_hashes']['data/wlem_clean.csv'] == sha256(ROOT / 'data' / 'wlem_clean.csv')

    manifest = {
        'seed': SEED, 'target': 'emission', 'records': 192, 'unique_molecules': 192,
        'model_family': 'ExtraTrees', 'representation': 'RDKit 2D descriptors from canonical SMILES',
        'outer': {'n_splits': 10, 'test_size': 0.2, 'splitter': 'same fixed GroupShuffleSplit partitions as random10'},
        'inner': {'folds': 3, 'splitter': 'shuffled GroupKFold', 'random_configurations': args.n_iter,
                  'selection_metric': 'mean squared error', 'return_train_score': False},
        'search_space': {
            'feature_selection_method': ['f_regression', 'mutual_info', 'extra_trees'],
            'k': [20, 40, 60, 80, 100, 120, 160, 200],
            'correlation_threshold': [0.80, 0.90, 0.95, 1.0],
            'extra_trees_configurations': len(MODEL_CONFIGS),
            'n_estimators': [300, 500], 'max_features': [0.3, 0.5, 0.7, 1.0, 'sqrt'],
            'min_samples_leaf': [1, 2, 3, 4, 6, 8], 'max_depth': [None, 8, 16, 24],
            'min_samples_split': [2, 5, 10],
        },
        'anchor': 'Previous fixed RDKit/f_regression/k80/corr0.95 ExtraTrees configuration.',
        'max_splits': args.max_splits, 'partial_evaluation': args.max_splits is not None,
        'completed': False, 'python': sys.version, 'platform': platform.platform(),
        'numpy': np.__version__, 'pandas': pd.__version__, 'scikit_learn': sklearn.__version__,
        'generation_manifest': generation,
        'code_hashes': {name: sha256(ROOT / 'optedcode' / name) for name in [
            'optimize.py', 'optimize_random10.py', 'optimize_wlem_extratrees_focused.py',
            'raw_model_data.py', 'model_zoo.py', 'random10_stable_models.py',
            'generate_opt3d.py', 'opt3d_core.py']},
        'boundary': ('Post-hoc model-family focusing after earlier outer-test inspection; same 192 molecules and '
                     'same ten outer partitions. Inner-only tuning does not remove this meta-selection bias. '
                     'No independent external or scaffold-separated validation is claimed.'),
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
        search = RandomizedSearchCV(
            make_raw_pipeline(space, SEED + split_id), focused_search_space(args.n_iter, SEED + 3000 + split_id),
            n_iter=args.n_iter,
            scoring={'mse': 'neg_mean_squared_error', 'mae': 'neg_mean_absolute_error', 'r2': 'r2'},
            refit='mse', cv=inner, random_state=SEED + 3000 + split_id,
            n_jobs=1, error_score='raise', return_train_score=False,
        )
        search.fit(rows[train], space.y[train])
        for index, params in enumerate(search.cv_results_['params']):
            candidate_rows.append({
                'split': split_id, 'candidate': index,
                'rank_mse': int(search.cv_results_['rank_test_mse'][index]),
                'inner_mse': float(-search.cv_results_['mean_test_mse'][index]),
                'inner_mae': float(-search.cv_results_['mean_test_mae'][index]),
                'inner_r2': float(search.cv_results_['mean_test_r2'][index]),
                'params_json': json.dumps(params, default=json_default),
            })
        best = search.best_estimator_
        train_prediction = best.predict(rows[train])
        test_prediction = best.predict(rows[test])
        record = {
            'split': split_id, 'split_number': split_id + 1,
            'n_train': len(train), 'n_test': len(test),
            'train_R2': metrics(space.y[train], train_prediction)['r2'],
            'train_MAE': metrics(space.y[train], train_prediction)['mae'],
            'train_RMSE': metrics(space.y[train], train_prediction)['rmse'],
            'test_R2': metrics(space.y[test], test_prediction)['r2'],
            'test_MAE': metrics(space.y[test], test_prediction)['mae'],
            'test_RMSE': metrics(space.y[test], test_prediction)['rmse'],
            'best_inner_mse': float(-search.best_score_),
            'best_candidate': int(search.best_index_), 'elapsed_seconds': time.time() - started,
        }
        metric_rows.append(record)
        partition_rows.append({'split': split_id, 'train_indices': ','.join(map(str, train)),
                               'test_indices': ','.join(map(str, test))})
        for row_index, group, observed, predicted in zip(test, space.groups[test], space.y[test], test_prediction):
            prediction_rows.append({'split': split_id, 'row_index': int(row_index), 'canonical_smiles': group,
                                    'observed': float(observed), 'predicted': float(predicted)})
        config_rows.append({
            'split': split_id, 'model_seed': SEED + split_id, 'random_search_seed': SEED + 3000 + split_id,
            'best_candidate': int(search.best_index_), 'best_params': search.best_params_,
            'selected_descriptors': best.named_steps['select'].selected_features_,
            'outer': record,
        })
        save_state(output, metric_rows, prediction_rows, candidate_rows, partition_rows, config_rows)
        print(f"split={split_id + 1}/10 test_R2={record['test_R2']:.4f} "
              f"test_MAE={record['test_MAE']:.3f} candidate={search.best_index_} "
              f"time={record['elapsed_seconds']:.1f}s params={json.dumps(search.best_params_, default=json_default)}",
              flush=True)
    manifest['completed'] = True
    (output / 'run_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(f'Completed: {output}', flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--n-iter', type=int, default=80)
    parser.add_argument('--max-splits', type=int, default=None)
    parser.add_argument('--output', default='optedcode/results/wlem_extratrees_focused')
    parser.add_argument('--overwrite', action='store_true')
    return parser.parse_args()


if __name__ == '__main__':
    run(parse_args())
