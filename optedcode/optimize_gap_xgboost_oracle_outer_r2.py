"""Exploratory XGBoost HPO on delta_EST using maximum outer-test R2 over ten splits.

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
import xgboost
from sklearn.model_selection import ParameterGrid

from data_registry import ROOT
from optimize import json_default, metrics
from optimize_random10 import SEED, GENERATED, random_train_test_splits
from raw_model_data import RawFeatureSpace, make_raw_pipeline

XGB_VALUES = {
    'select__method': ['f_regression', 'mutual_info', 'extra_trees'],
    'select__k': [40, 80, 160], 'select__corr_threshold': [0.80, 0.95, 1.0],
    'n_estimators': [300], 'learning_rate': [0.03, 0.10], 'max_depth': [2, 3, 4],
    'min_child_weight': [1, 3, 6], 'subsample': [0.8], 'colsample_bytree': [0.8],
    'reg_lambda': [5.0], 'reg_alpha': [0.0],
}
MODEL_CONFIGS = [
    {'algorithm': 'XGBoost', 'params': {
        'n_estimators': 300, 'learning_rate': rate, 'max_depth': depth,
        'min_child_weight': child, 'subsample': 0.8, 'colsample_bytree': 0.8,
        'reg_lambda': 5.0, 'reg_alpha': 0.0}}
    for rate in XGB_VALUES['learning_rate'] for depth in XGB_VALUES['max_depth']
    for child in XGB_VALUES['min_child_weight']
]
CODE_NAMES = [
    'optimize.py', 'optimize_random10.py', 'optimize_gap_xgboost_oracle_outer_r2.py',
    'raw_model_data.py', 'model_zoo.py', 'random10_stable_models.py',
    'generate_opt3d.py', 'opt3d_core.py',
]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(params):
    return json.dumps(params, sort_keys=True, default=json_default)


def candidates(smoke=False):
    if smoke:
        grid = {'select__blocks': [('RDKit',)], 'select__sl': [None], 'select__nsc': [None],
                'select__method': ['f_regression'], 'select__k': [80],
                'select__corr_threshold': [0.95], 'model__config': [MODEL_CONFIGS[4]]}
    else:
        grid = {'select__blocks': [('RDKit',)], 'select__sl': [None], 'select__nsc': [None],
                'select__method': XGB_VALUES['select__method'], 'select__k': XGB_VALUES['select__k'],
                'select__corr_threshold': XGB_VALUES['select__corr_threshold'], 'model__config': MODEL_CONFIGS}
    return list(ParameterGrid(grid))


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
    assert generation['completed'] and generation['target_records']['gap'] == 184
    assert generation['source_hashes']['data/EST_clean.csv'] == sha256(ROOT / 'data' / 'EST_clean.csv')
    assert generation['descriptor_sha256'] == sha256(GENERATED / 'descriptors.npy')
    assert generation['record_map_sha256'] == sha256(GENERATED / 'raw_record_map.csv')
    space = RawFeatureSpace('gap', generated_dir=GENERATED)
    rows = np.arange(len(space.y))
    assert len(rows) == len(set(space.groups)) == 184
    splits = random_train_test_splits(space)
    if args.max_splits is not None:
        if not 1 <= args.max_splits <= 10:
            raise ValueError('--max-splits must be between 1 and 10')
        splits = splits[:args.max_splits]
    candidate_list = candidates(args.smoke)
    n_candidates = len(candidate_list)
    assert args.smoke or n_candidates == 486
    manifest = {
        'stage': 'xgboost_oracle_outer_r2', 'seed': SEED, 'target': 'gap',
        'records': 184, 'unique_molecules': 184, 'model_family': 'XGBoost',
        'representation': 'RDKit 2D descriptors from canonical SMILES',
        'source_file': 'data/EST_clean.csv', 'source_sha256': sha256(ROOT / 'data' / 'EST_clean.csv'),
        'outer': {'n_splits': 10, 'test_size': 0.2,
                  'splitter': 'same fixed GroupShuffleSplit partitions as random10'},
        'selection_metric': 'maximum outer-test R2', 'candidate_count_per_split': n_candidates,
        'search': 'exhaustive outer-test exploratory grid', 'grid': XGB_VALUES,
        'smoke_test': args.smoke, 'max_splits': args.max_splits,
        'partial_evaluation': args.smoke or args.max_splits is not None, 'completed': False,
        'python': sys.version, 'platform': platform.platform(), 'hostname': platform.node(),
        'numpy': np.__version__, 'pandas': pd.__version__, 'scikit_learn': sklearn.__version__,
        'xgboost': xgboost.__version__, 'generation_manifest': generation,
        'code_hashes': {name: sha256(ROOT / 'optedcode' / name) for name in CODE_NAMES},
        'boundary': ('ORACLE EXPLORATION ONLY: outer-test labels select XGBoost hyperparameters by maximum R2. '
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
        best_pipeline = best_test_prediction = None
        for candidate_id, params in enumerate(candidate_list):
            pipeline = make_raw_pipeline(space, SEED + split_id).set_params(**params)
            pipeline.fit(rows[train], space.y[train])
            train_prediction = pipeline.predict(rows[train])
            test_prediction = pipeline.predict(rows[test])
            train_metric = metrics(space.y[train], train_prediction)
            test_metric = metrics(space.y[test], test_prediction)
            record = {
                'split': split_id, 'candidate': candidate_id,
                'train_R2': train_metric['r2'], 'train_MAE': train_metric['mae'],
                'train_RMSE': train_metric['rmse'], 'outer_R2': test_metric['r2'],
                'outer_MAE': test_metric['mae'], 'outer_RMSE': test_metric['rmse'],
                'params_json': canonical(params),
            }
            split_records.append(record)
            if best_index is None or test_metric['r2'] > split_records[best_index]['outer_R2']:
                best_index = candidate_id
                best_pipeline = pipeline
                best_test_prediction = test_prediction
        best = split_records[best_index]
        candidate_rows.extend(split_records)
        record = {
            'split': split_id, 'split_number': split_id + 1, 'n_train': len(train), 'n_test': len(test),
            'train_R2': best['train_R2'], 'train_MAE': best['train_MAE'], 'train_RMSE': best['train_RMSE'],
            'test_R2': best['outer_R2'], 'test_MAE': best['outer_MAE'], 'test_RMSE': best['outer_RMSE'],
            'best_candidate': best_index, 'candidate_count': n_candidates,
            'elapsed_seconds': time.time() - started, 'oracle_selection': True,
        }
        metric_rows.append(record)
        partition_rows.append({'split': split_id, 'train_indices': ','.join(map(str, train)),
                               'test_indices': ','.join(map(str, test))})
        for row_index, group, observed, predicted in zip(test, space.groups[test], space.y[test], best_test_prediction):
            prediction_rows.append({'split': split_id, 'row_index': int(row_index), 'canonical_smiles': group,
                                    'observed': float(observed), 'predicted': float(predicted)})
        config_rows.append({
            'split': split_id, 'model_seed': SEED + split_id, 'best_candidate': best_index,
            'best_params': candidate_list[best_index],
            'selected_descriptors': best_pipeline.named_steps['select'].selected_features_,
            'outer': record, 'oracle_selection': True,
        })
        save_state(output, metric_rows, prediction_rows, candidate_rows, partition_rows, config_rows)
        print(f"GAP_XGB_ORACLE split={split_id + 1}/{len(splits)} max_outer_R2={record['test_R2']:.6f} "
              f"MAE={record['test_MAE']:.6f} candidate={best_index}/{n_candidates} "
              f"time={record['elapsed_seconds']:.1f}s", flush=True)
    manifest['completed'] = True
    (output / 'run_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(f'Completed: {output}', flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--max-splits', type=int, default=None)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--output', default='optedcode/results/gap_xgboost_oracle_outer_r2')
    parser.add_argument('--overwrite', action='store_true')
    return parser.parse_args()


if __name__ == '__main__':
    run(parse_args())
