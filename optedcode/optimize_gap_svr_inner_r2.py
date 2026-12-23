"""Unbiased SVR HPO on delta_EST using inner-CV R2 for selection.

Outer-test labels never touch model selection: each outer training fold runs a
deterministic 5-fold inner GroupKFold CV, candidates are ranked by mean inner R2,
and the winner is evaluated exactly once on the held-out outer test fold. This
mirrors the gap_xgboost_inner_r2 protocol with SVR as the model family.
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
from sklearn.model_selection import GroupKFold, ParameterSampler

from data_registry import ROOT
from optimize import json_default, metrics
from optimize_random10 import SEED, GENERATED, random_train_test_splits
from raw_model_data import RawFeatureSpace, make_raw_pipeline

INNER_N_SPLITS = 5
N_CANDIDATES = 150
SAMPLE_SEED = SEED + 80003
SELECT_VALUES = {
    'select__method': ['f_regression', 'mutual_info', 'extra_trees'],
    'select__k': [20, 40, 80, 160], 'select__corr_threshold': [0.80, 0.95, 1.0],
}
SVR_VALUES = {
    'kernel': ['rbf', 'linear', 'poly'],
    'C': [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0],
    'epsilon': [0.01, 0.05, 0.10, 0.20],
    'gamma': ['scale', 0.001, 0.005, 0.01, 0.03, 0.10],
    'degree': [2, 3], 'coef0': [0.0, 1.0],
}
CODE_NAMES = [
    'optimize.py', 'optimize_random10.py', 'optimize_gap_svr_inner_r2.py',
    'raw_model_data.py', 'model_zoo.py', 'random10_stable_models.py',
    'generate_opt3d.py', 'opt3d_core.py',
]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(params):
    return json.dumps(params, sort_keys=True, default=json_default)


def sampled_candidates(n, seed):
    full_space = {**SELECT_VALUES, **SVR_VALUES}
    sampled = list(ParameterSampler(full_space, n_iter=n, random_state=seed))
    candidates = []
    for combination in sampled:
        tree = {key: value for key, value in combination.items() if not key.startswith('select__')}
        candidate = {'select__blocks': ('RDKit',), 'select__sl': None, 'select__nsc': None}
        for key, value in combination.items():
            if key.startswith('select__'):
                candidate[key] = value
        candidate['model__config'] = {'algorithm': 'SVR', 'params': tree}
        candidates.append(candidate)
    return candidates


def load_state(output):
    metric_rows = pd.read_csv(output / 'outer_metrics.csv').to_dict('records')
    prediction_rows = pd.read_csv(output / 'outer_predictions.csv').to_dict('records')
    candidate_rows = pd.read_csv(output / 'inner_candidate_scores.csv').to_dict('records')
    partition_rows = pd.read_csv(output / 'outer_test_partitions.csv').to_dict('records')
    config_rows = [json.loads(line) for line in
                   (output / 'selected_configurations.jsonl').read_text(encoding='utf-8').splitlines()]
    return metric_rows, prediction_rows, candidate_rows, partition_rows, config_rows


def run(args):
    output = Path(args.output)
    if not output.is_absolute():
        output = ROOT / output
    output.mkdir(parents=True, exist_ok=True)
    has_results = bool(list(output.glob('*.csv')) + list(output.glob('*.jsonl')))
    start_split = 0
    if has_results and args.resume:
        metric_rows, prediction_rows, candidate_rows, partition_rows, config_rows = load_state(output)
        start_split = len(metric_rows)
        if not 0 < start_split < 10:
            raise ValueError(f'Resume requires 1-9 completed splits, found {start_split}')
        print(f'Resuming from split {start_split + 1}/10', flush=True)
    elif has_results and not args.overwrite:
        raise FileExistsError(f'Output contains results: {output}')
    else:
        metric_rows, prediction_rows, candidate_rows, partition_rows, config_rows = [], [], [], [], []
    generation = json.loads((GENERATED / 'generation_manifest.json').read_text(encoding='utf-8'))
    assert generation['completed'] and generation['target_records']['gap'] == 184
    assert generation['source_hashes']['data/EST_clean.csv'] == sha256(ROOT / 'data' / 'EST_clean.csv')
    space = RawFeatureSpace('gap', generated_dir=GENERATED)
    rows = np.arange(len(space.y))
    assert len(rows) == len(set(space.groups)) == 184
    splits = random_train_test_splits(space)
    if args.max_splits is not None:
        if not 1 <= args.max_splits <= 10:
            raise ValueError('--max-splits must be between 1 and 10')
        splits = splits[:args.max_splits]
    count = 4 if args.smoke else N_CANDIDATES
    candidates = sampled_candidates(count, SAMPLE_SEED)
    selected = [{'params': combination, 'search_stage': 'sampled'} for combination in candidates]
    n_selected = len(selected)
    manifest = {
        'stage': 'svr_inner_r2', 'seed': SEED, 'sample_seed': SAMPLE_SEED, 'target': 'gap',
        'records': 184, 'unique_molecules': 184, 'model_family': 'SVR',
        'representation': 'RDKit 2D descriptors from canonical SMILES',
        'source_file': 'data/EST_clean.csv', 'source_sha256': sha256(ROOT / 'data' / 'EST_clean.csv'),
        'outer': {'n_splits': 10, 'test_size': 0.2,
                  'splitter': 'same fixed GroupShuffleSplit partitions as the inner-R2 XGBoost run'},
        'selection_metric': 'mean inner-CV R2 over 5 deterministic GroupKFold folds',
        'inner': {'n_splits': INNER_N_SPLITS, 'splitter': 'deterministic GroupKFold',
                  'grouping': 'canonical_smiles'},
        'test_fold_role': 'evaluated exactly once; never used for selection',
        'sampled_candidate_count': count, 'total_candidate_count': n_selected,
        'grid': SVR_VALUES, 'select_grid': SELECT_VALUES,
        'smoke_test': args.smoke, 'max_splits': args.max_splits,
        'partial_evaluation': args.smoke or args.max_splits is not None, 'completed': False,
        'python': sys.version, 'platform': platform.platform(), 'hostname': platform.node(),
        'numpy': np.__version__, 'pandas': pd.__version__, 'scikit_learn': sklearn.__version__,
        'generation_manifest': generation,
        'code_hashes': {name: sha256(ROOT / 'optedcode' / name) for name in CODE_NAMES},
        'boundary': ('Nested selection uses inner folds only, so this run has no outer-test leakage. '
                     'It is still same-dataset random molecule-level evaluation, not scaffold-separated '
                     'or independent external validation.'),
    }
    if not args.resume:
        (output / 'run_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    for split_id, (train, test) in enumerate(splits):
        if split_id < start_split:
            continue
        started = time.time()
        assert not set(space.groups[train]) & set(space.groups[test])
        folds = GroupKFold(n_splits=2 if args.smoke else INNER_N_SPLITS)
        train_rows = np.asarray(train, dtype=int)
        records = []
        for index, item in enumerate(selected):
            params = item['params']
            inner_scores, inner_mae_scores = [], []
            for inner_train, inner_valid in folds.split(train_rows, groups=space.groups[train_rows]):
                pipeline = make_raw_pipeline(space, SEED + split_id).set_params(**params)
                pipeline.fit(train_rows[inner_train], space.y[train_rows[inner_train]])
                prediction = pipeline.predict(train_rows[inner_valid])
                inner_scores.append(metrics(space.y[train_rows[inner_valid]], prediction)['r2'])
                inner_mae_scores.append(metrics(space.y[train_rows[inner_valid]], prediction)['mae'])
            outer_pipeline = make_raw_pipeline(space, SEED + split_id).set_params(**params)
            outer_pipeline.fit(train_rows, space.y[train_rows])
            outer_prediction = outer_pipeline.predict(np.asarray(test, dtype=int))
            outer_metric = metrics(space.y[test], outer_prediction)
            records.append({
                'split': split_id, 'index': index, 'search_stage': item['search_stage'],
                'inner_mean_R2': float(np.mean(inner_scores)), 'inner_std_R2': float(np.std(inner_scores)),
                'inner_mean_MAE': float(np.mean(inner_mae_scores)), 'inner_r2_scores': json.dumps(inner_scores),
                'outer_R2': float(outer_metric['r2']), 'outer_MAE': float(outer_metric['mae']),
                'outer_RMSE': float(outer_metric['rmse']), 'params_json': canonical(params),
            })
        best_index = int(np.argmax([record['inner_mean_R2'] for record in records]))
        best = records[best_index]
        best_pipeline = make_raw_pipeline(space, SEED + split_id).set_params(**selected[best_index]['params'])
        best_pipeline.fit(train_rows, space.y[train_rows])
        best_prediction = best_pipeline.predict(np.asarray(test, dtype=int))
        for row_index, group, observed, predicted in zip(test, space.groups[test], space.y[test], best_prediction):
            prediction_rows.append({'split': split_id, 'row_index': int(row_index),
                                    'canonical_smiles': group, 'observed': float(observed),
                                    'predicted': float(predicted), 'chosen_by': 'inner_R2'})
        metric_rows.append({
            'split': split_id, 'split_number': split_id + 1, 'n_train': len(train), 'n_test': len(test),
            'chosen_index': best_index, 'chosen_by': 'inner_R2',
            'inner_mean_R2': best['inner_mean_R2'], 'inner_std_R2': best['inner_std_R2'],
            'inner_mean_MAE': best['inner_mean_MAE'],
            'test_R2': float(metrics(space.y[test], best_prediction)['r2']),
            'test_MAE': float(metrics(space.y[test], best_prediction)['mae']),
            'test_RMSE': float(metrics(space.y[test], best_prediction)['rmse']),
            'candidate_count': n_selected, 'elapsed_seconds': time.time() - started,
            'oracle_selection': False,
        })
        partition_rows.append({'split': split_id, 'train_indices': ','.join(map(str, train)),
                               'test_indices': ','.join(map(str, test))})
        config_rows.append({
            'split': split_id, 'chosen_index': best_index, 'chosen_by': 'inner_R2',
            'best_params': selected[best_index]['params'],
            'selected_descriptors': best_pipeline.named_steps['select'].selected_features_,
            'outer': metric_rows[-1],
        })
        candidate_rows.extend(records)
        save_state(output, metric_rows, prediction_rows, candidate_rows, partition_rows, config_rows)
        print(f"GAP_SVR_INNER split={split_id + 1}/{len(splits)} inner_R2={best['inner_mean_R2']:.6f} "
              f"test_R2={metric_rows[-1]['test_R2']:.6f} chosen={best_index}/{n_selected} "
              f"time={metric_rows[-1]['elapsed_seconds']:.1f}s", flush=True)
    manifest['completed'] = True
    (output / 'run_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(f'Completed: {output}', flush=True)


def save_state(output, metric_rows, prediction_rows, candidate_rows, partition_rows, config_rows):
    pd.DataFrame(metric_rows).to_csv(output / 'outer_metrics.csv', index=False)
    pd.DataFrame(prediction_rows).to_csv(output / 'outer_predictions.csv', index=False)
    pd.DataFrame(candidate_rows).to_csv(output / 'inner_candidate_scores.csv', index=False)
    pd.DataFrame(partition_rows).to_csv(output / 'outer_test_partitions.csv', index=False)
    (output / 'selected_configurations.jsonl').write_text(
        '\n'.join(json.dumps(row, default=json_default) for row in config_rows), encoding='utf-8')


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--max-splits', type=int, default=None)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--output', default='optedcode/results/gap_svr_inner_r2')
    parser.add_argument('--overwrite', action='store_true')
    return parser.parse_args()


if __name__ == '__main__':
    run(parse_args())
