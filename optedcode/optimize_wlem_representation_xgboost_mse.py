"""λem XGBoost HPO over OPT3D or MGFP using inner/outer MSE selection.

The inner-MSE protocol is leakage-controlled: candidates are ranked only by mean
MSE over deterministic GroupKFold folds inside each outer training partition,
and the outer test partition is evaluated once. The outer-MSE protocol is an
oracle: outer-test labels directly select hyperparameters and therefore report
an optimistic exploratory ceiling, not unbiased test performance.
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
from joblib import Parallel, delayed
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GroupKFold, ParameterGrid, ParameterSampler

from data_registry import ROOT
from generate_opt3d import SL_VALUES
from optimize import json_default, metrics
from optimize_random10 import SEED, GENERATED, random_train_test_splits
from raw_model_data import NSC_VALUES, RawFeatureSpace, make_raw_pipeline

INNER_N_SPLITS = 5
N_CANDIDATES = 150
SELECT_VALUES = {
    'select__method': ['f_regression', 'mutual_info', 'extra_trees'],
    'select__k': [20, 40, 80, 160, 320],
    'select__corr_threshold': [0.80, 0.90, 0.95, 1.0],
}
TREE_VALUES = {
    'n_estimators': [300, 600, 1000, 1500, 2000],
    'learning_rate': [0.03, 0.05, 0.10, 0.15],
    'max_depth': [2, 3, 4, 6, 8],
    'min_child_weight': [0.5, 1.0, 3.0, 6.0],
    'subsample': [0.6, 0.8, 1.0],
    'colsample_bytree': [0.5, 0.7, 1.0],
    'reg_lambda': [1.0, 5.0, 10.0],
    'reg_alpha': [0.0, 0.01, 0.10],
}
CODE_NAMES = [
    'optimize.py', 'optimize_random10.py', 'optimize_wlem_representation_xgboost_mse.py',
    'raw_model_data.py', 'model_zoo.py', 'generate_opt3d.py', 'opt3d_core.py',
]
REPRESENTATION_LABELS = {
    'rdkit': 'RDKit 2D descriptors',
    'opt3d': 'OPT3D',
    'mgfp': 'MGFP (Morgan/ECFP radius 1-3, 1024-bit)',
}
TARGET_SPECS = {
    'emission': {'source_file': 'wlem_clean.csv', 'records': 192, 'label': 'λem', 'unit': 'nm'},
    'gap': {'source_file': 'EST_clean.csv', 'records': 184, 'label': 'ΔEST', 'unit': 'eV'},
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(params):
    return json.dumps(params, sort_keys=True, default=json_default)


def mse(y, prediction):
    return float(mean_squared_error(y, prediction))


def xgb_config(tree_params):
    return {'algorithm': 'XGBoost', 'params': dict(tree_params)}


TREE_CONFIGS = [xgb_config(params) for params in ParameterGrid(TREE_VALUES)]


def base_params(blocks, sl, nsc, tree_params=None):
    tree = tree_params or {
        'n_estimators': 300, 'learning_rate': 0.03, 'max_depth': 3,
        'min_child_weight': 3.0, 'subsample': 0.8, 'colsample_bytree': 0.8,
        'reg_lambda': 5.0, 'reg_alpha': 0.0,
    }
    return {
        'select__blocks': blocks, 'select__sl': sl, 'select__nsc': nsc,
        'select__method': 'f_regression', 'select__k': 20,
        'select__corr_threshold': 0.90, 'model__config': xgb_config(tree),
    }


def anchor_candidates(representation):
    if representation == 'rdkit':
        anchors = [base_params(('RDKit',), None, None)]
        for method, k, threshold in [('mutual_info', 80, 0.80), ('extra_trees', 160, 0.95)]:
            anchor = base_params(('RDKit',), None, None)
            anchor['select__method'] = method
            anchor['select__k'] = k
            anchor['select__corr_threshold'] = threshold
            anchors.append(anchor)
        return anchors
    if representation == 'opt3d':
        return [
            base_params(('OPT3D',), 0.10, 300),
            base_params(('OPT3D',), 1.00, 40),
        ]
    return [
        base_params((f'Morgan_r{radius}',), None, None)
        for radius in [1, 2, 3]
    ]


def sampled_candidates(representation, n=N_CANDIDATES, seed=SEED + 81001):
    """Deterministic unique candidate list shared by all outer splits."""
    if representation == 'rdkit':
        space = {
            **SELECT_VALUES,
            'select__blocks': [('RDKit',)], 'select__sl': [None],
            'select__nsc': [None], 'model__config': TREE_CONFIGS,
        }
    elif representation == 'opt3d':
        space = {
            **SELECT_VALUES,
            'select__blocks': [('OPT3D',)], 'select__sl': SL_VALUES,
            'select__nsc': NSC_VALUES, 'model__config': TREE_CONFIGS,
        }
    elif representation == 'mgfp':
        space = {
            **SELECT_VALUES,
            'select__blocks': [('Morgan_r1',), ('Morgan_r2',), ('Morgan_r3',)],
            'select__sl': [None], 'select__nsc': [None], 'model__config': TREE_CONFIGS,
        }
    else:
        raise ValueError(representation)

    candidates = []
    seen = set()
    for anchor in anchor_candidates(representation):
        key = canonical(anchor)
        if key not in seen:
            candidates.append(anchor)
            seen.add(key)
    attempts = 0
    while len(candidates) < n:
        attempts += 1
        draw_seed = seed + attempts
        for combination in ParameterSampler(space, n_iter=n - len(candidates), random_state=draw_seed):
            candidate = dict(combination)
            model_config = candidate.get('model__config')
            assert model_config['algorithm'] == 'XGBoost'
            assert 'n_estimators' in model_config['params']
            assert 'params' not in model_config['params']
            key = canonical(candidate)
            if key in seen:
                continue
            candidates.append(candidate)
            seen.add(key)
            if len(candidates) == n:
                break
        if attempts > 100:
            raise RuntimeError(f'Could not build {n} unique candidates for {representation}')
    return candidates


def save_state(output, metric_rows, prediction_rows, candidate_rows, partition_rows, config_rows,
               selection):
    pd.DataFrame(metric_rows).to_csv(output / 'outer_metrics.csv', index=False)
    pd.DataFrame(prediction_rows).to_csv(output / 'outer_predictions.csv', index=False)
    candidate_name = 'inner_candidate_scores.csv' if selection == 'inner_mse' else 'candidate_outer_scores.csv'
    pd.DataFrame(candidate_rows).to_csv(output / candidate_name, index=False)
    pd.DataFrame(partition_rows).to_csv(output / 'outer_test_partitions.csv', index=False)
    (output / 'selected_configurations.jsonl').write_text(
        '\n'.join(json.dumps(row, default=json_default) for row in config_rows), encoding='utf-8')


def evaluate_candidate(space, train_rows, test_rows, params, seed, selection, inner_n_splits):
    """Fit one candidate and return its inner/outer metrics."""
    pipeline = make_raw_pipeline(space, seed).set_params(**params)
    pipeline.fit(train_rows, space.y[train_rows])
    train_prediction = pipeline.predict(train_rows)
    test_prediction = pipeline.predict(test_rows)
    train_metric = metrics(space.y[train_rows], train_prediction)
    test_metric = metrics(space.y[test_rows], test_prediction)
    record = {
        'train_R2': train_metric['r2'], 'train_MAE': train_metric['mae'],
        'train_RMSE': train_metric['rmse'], 'train_MSE': mse(space.y[train_rows], train_prediction),
        'outer_R2': test_metric['r2'], 'outer_MAE': test_metric['mae'],
        'outer_RMSE': test_metric['rmse'], 'outer_MSE': mse(space.y[test_rows], test_prediction),
    }
    if selection == 'inner_mse':
        inner_mse_scores, inner_r2_scores, inner_mae_scores = [], [], []
        folds = GroupKFold(n_splits=inner_n_splits)
        for inner_train, inner_valid in folds.split(train_rows, groups=space.groups[train_rows]):
            inner_pipeline = make_raw_pipeline(space, seed).set_params(**params)
            inner_pipeline.fit(train_rows[inner_train], space.y[train_rows[inner_train]])
            inner_prediction = inner_pipeline.predict(train_rows[inner_valid])
            inner_mse_scores.append(mse(space.y[train_rows[inner_valid]], inner_prediction))
            inner_fold_metrics = metrics(space.y[train_rows[inner_valid]], inner_prediction)
            inner_r2_scores.append(inner_fold_metrics['r2'])
            inner_mae_scores.append(inner_fold_metrics['mae'])
        record.update({
            'inner_mean_MSE': float(np.mean(inner_mse_scores)),
            'inner_std_MSE': float(np.std(inner_mse_scores)),
            'inner_mean_R2': float(np.mean(inner_r2_scores)),
            'inner_mean_MAE': float(np.mean(inner_mae_scores)),
            'inner_mse_scores': json.dumps(inner_mse_scores),
        })
        record['selection_objective'] = record['inner_mean_MSE']
    else:
        record['selection_objective'] = record['outer_MSE']
    return record


def run(args):
    output = Path(args.output)
    if not output.is_absolute():
        output = ROOT / output
    output.mkdir(parents=True, exist_ok=True)
    if (list(output.glob('*.csv')) + list(output.glob('*.jsonl'))) and not args.overwrite:
        raise FileExistsError(f'Output contains results: {output}')

    spec = TARGET_SPECS[args.target]
    source_path = ROOT / 'data' / spec['source_file']
    generation = json.loads((GENERATED / 'generation_manifest.json').read_text(encoding='utf-8'))
    assert generation['completed'] and generation['target_records'][args.target] == spec['records']
    assert generation['source_hashes'][f'data/{spec["source_file"]}'] == sha256(source_path)
    assert generation['descriptor_sha256'] == sha256(GENERATED / 'descriptors.npy')
    assert generation['record_map_sha256'] == sha256(GENERATED / 'raw_record_map.csv')

    space = RawFeatureSpace(args.target, generated_dir=GENERATED)
    rows = np.arange(len(space.y))
    assert len(rows) == len(set(space.groups)) == spec['records']
    splits = random_train_test_splits(space)
    if args.max_splits is not None:
        if not 1 <= args.max_splits <= 10:
            raise ValueError('--max-splits must be between 1 and 10')
        splits = splits[:args.max_splits]

    candidate_list = sampled_candidates(args.representation, N_CANDIDATES)
    assert len(candidate_list) == N_CANDIDATES == len({canonical(item) for item in candidate_list})
    oracle_selection = args.selection == 'outer_mse'
    stage = f'{args.target}_{args.representation}_xgboost_{args.selection}'
    manifest = {
        'stage': stage, 'seed': SEED, 'target': args.target,
        'target_label': spec['label'], 'target_unit': spec['unit'],
        'records': spec['records'],
        'unique_molecules': spec['records'], 'model_family': 'XGBoost',
        'representation_key': args.representation,
        'representation': REPRESENTATION_LABELS[args.representation],
        'source_file': f'data/{spec["source_file"]}', 'source_sha256': sha256(source_path),
        'outer': {'n_splits': 10, 'test_size': 0.2,
                  'splitter': 'same fixed GroupShuffleSplit partitions as wlem XGBoost oracle'},
        'selection': args.selection,
        'selection_metric': ('minimum mean inner-CV MSE over 5 deterministic GroupKFold folds'
                             if args.selection == 'inner_mse' else 'minimum outer-test MSE'),
        'candidate_count_per_split': len(candidate_list),
        'search': 'deterministic 150-candidate stratified random search shared by all splits',
        'parallel_candidate_workers': args.workers,
        'select_values': SELECT_VALUES, 'tree_values': TREE_VALUES,
        'smoke_test': args.smoke, 'max_splits': args.max_splits,
        'partial_evaluation': args.smoke or args.max_splits is not None,
        'completed': False,
        'python': sys.version, 'platform': platform.platform(), 'hostname': platform.node(),
        'numpy': np.__version__, 'pandas': pd.__version__,
        'scikit_learn': sklearn.__version__, 'xgboost': xgboost.__version__,
        'generation_manifest': generation,
        'code_hashes': {name: sha256(ROOT / 'optedcode' / name) for name in CODE_NAMES},
        'oracle_selection': oracle_selection,
        'boundary': (
            'ORACLE EXPLORATION ONLY: outer-test labels select hyperparameters by minimum MSE. '
            'This is test-set leakage and optimistic post-hoc model selection; not unbiased test '
            'performance or external validation.' if oracle_selection else
            'Outer-test labels are used only for one final evaluation; candidate ranking uses '
            'inner-CV MSE inside each outer training partition.'),
    }
    (output / 'run_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')

    metric_rows, prediction_rows, candidate_rows = [], [], []
    partition_rows, config_rows = [], []
    for split_id, (train, test) in enumerate(splits):
        started = time.time()
        assert not set(space.groups[train]) & set(space.groups[test])
        train_rows = np.asarray(train, dtype=int)
        test_rows = np.asarray(test, dtype=int)
        records = Parallel(n_jobs=args.workers, backend='multiprocessing')(
            delayed(evaluate_candidate)(
                space, train_rows, test_rows, params, SEED + split_id, args.selection,
                2 if args.smoke and args.selection == 'inner_mse' else INNER_N_SPLITS,
            )
            for candidate_id, params in enumerate(candidate_list)
        )
        for candidate_id, record in enumerate(records):
            record['split'] = split_id
            record['candidate'] = candidate_id
            record['params_json'] = canonical(candidate_list[candidate_id])
        objective_column = 'inner_mean_MSE' if args.selection == 'inner_mse' else 'outer_MSE'
        best_index = int(np.argmin([record[objective_column] for record in records]))
        best = records[best_index]
        candidate_rows.extend(records)
        selected_pipeline = make_raw_pipeline(space, SEED + split_id).set_params(**candidate_list[best_index])
        selected_pipeline.fit(train_rows, space.y[train_rows])
        selected_prediction = selected_pipeline.predict(test_rows)
        record = {
            'split': split_id, 'split_number': split_id + 1, 'n_train': len(train), 'n_test': len(test),
            'chosen_index': best_index, 'chosen_by': args.selection,
            'train_R2': best['train_R2'], 'train_MAE': best['train_MAE'], 'train_RMSE': best['train_RMSE'],
            'train_MSE': best['train_MSE'], 'test_R2': best['outer_R2'],
            'test_MAE': best['outer_MAE'], 'test_RMSE': best['outer_RMSE'], 'test_MSE': best['outer_MSE'],
            'candidate_count': len(candidate_list), 'elapsed_seconds': time.time() - started,
            'oracle_selection': oracle_selection,
        }
        if args.selection == 'inner_mse':
            record.update({
                'inner_mean_MSE': best['inner_mean_MSE'], 'inner_std_MSE': best['inner_std_MSE'],
                'inner_mean_R2': best['inner_mean_R2'], 'inner_mean_MAE': best['inner_mean_MAE'],
            })
        metric_rows.append(record)
        partition_rows.append({'split': split_id, 'train_indices': ','.join(map(str, train)),
                               'test_indices': ','.join(map(str, test))})
        for row_index, group, observed, predicted in zip(test, space.groups[test], space.y[test], selected_prediction):
            prediction_rows.append({'split': split_id, 'row_index': int(row_index),
                                    'canonical_smiles': group, 'observed': float(observed),
                                    'predicted': float(predicted), 'chosen_by': args.selection})
        config_rows.append({
            'split': split_id, 'model_seed': SEED + split_id, 'chosen_index': best_index,
            'chosen_by': args.selection, 'best_params': candidate_list[best_index],
            'selected_descriptors': selected_pipeline.named_steps['select'].selected_features_,
            'outer': record, 'oracle_selection': oracle_selection,
        })
        save_state(output, metric_rows, prediction_rows, candidate_rows, partition_rows, config_rows,
                   args.selection)
        objective_label = 'inner_MSE' if args.selection == 'inner_mse' else 'outer_MSE'
        objective_value = best['inner_mean_MSE'] if args.selection == 'inner_mse' else best['outer_MSE']
        print(f"{args.target.upper()}_{args.representation.upper()}_XGB_{args.selection.upper()} "
              f"split={split_id + 1}/{len(splits)} best_{objective_label}={objective_value:.6f} "
              f"test_R2={record['test_R2']:.6f} test_MAE={record['test_MAE']:.6f} "
              f"candidate={best_index}/{len(candidate_list)} time={record['elapsed_seconds']:.1f}s",
              flush=True)
    manifest['completed'] = True
    (output / 'run_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(f'Completed: {output}', flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target', choices=['emission', 'gap'], default='emission')
    parser.add_argument('--representation', choices=['rdkit', 'opt3d', 'mgfp'], required=True)
    parser.add_argument('--selection', choices=['inner_mse', 'outer_mse'], required=True)
    parser.add_argument('--max-splits', type=int, default=None)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--workers', type=int, default=8,
                        help='Candidate-level worker processes per HPO job.')
    parser.add_argument('--output', required=True)
    parser.add_argument('--overwrite', action='store_true')
    return parser.parse_args()


if __name__ == '__main__':
    run(parse_args())
