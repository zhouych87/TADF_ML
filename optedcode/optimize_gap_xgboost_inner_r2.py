"""Unbiased XGBoost HPO on delta_EST using inner-CV R2 for selection.

Outer-test labels never touch model selection: each outer training fold runs a
deterministic inner GroupKFold CV, candidates are ranked by mean inner R2, and the
winner is evaluated once on the held-out outer test fold. Oracle champions from
the six prior outer-R2 rounds are re-scored under the inner protocol as a
leakage diagnostic.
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
from sklearn.model_selection import GroupKFold, ParameterSampler

from data_registry import ROOT
from optimize import json_default, metrics
from optimize_random10 import SEED, GENERATED, random_train_test_splits
from raw_model_data import RawFeatureSpace, make_raw_pipeline

INNER_N_SPLITS = 5
N_CANDIDATES = 150
SELECT_VALUES = {
    'select__method': ['f_regression', 'mutual_info', 'extra_trees'],
    'select__k': [20, 40, 80, 160], 'select__corr_threshold': [0.80, 0.95, 1.0],
}
TREE_VALUES = {
    'n_estimators': [300, 600, 1000, 1500, 2000],
    'learning_rate': [0.03, 0.10, 0.15], 'max_depth': [3, 5, 7, 9],
    'min_child_weight': [0.5, 1.0, 3.0, 6.0], 'subsample': [0.6, 0.8],
    'colsample_bytree': [0.6, 0.8, 1.0], 'reg_lambda': [1.0, 5.0, 10.0], 'reg_alpha': [0.0, 0.01],
}
ORACLE_RESULT_DIRS = [
    'gap_xgboost_oracle_outer_r2', 'gap_xgboost_oracle_outer_r2_targeted',
    'gap_xgboost_oracle_outer_r2_extended', 'gap_xgboost_oracle_outer_r2_boundary',
    'gap_xgboost_oracle_outer_r2_refine', 'gap_xgboost_oracle_outer_r2_confirm',
]
ORACLE_CHAMPIONS = 2
CODE_NAMES = [
    'optimize.py', 'optimize_random10.py', 'optimize_gap_xgboost_inner_r2.py',
    'raw_model_data.py', 'model_zoo.py', 'random10_stable_models.py',
    'generate_opt3d.py', 'opt3d_core.py',
]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(params):
    return json.dumps(params, sort_keys=True, default=json_default)


def sampled_candidates(n, seed):
    full_space = {
        'select__method': SELECT_VALUES['select__method'],
        'select__k': SELECT_VALUES['select__k'],
        'select__corr_threshold': SELECT_VALUES['select__corr_threshold'],
        **TREE_VALUES,
    }
    sampled = list(ParameterSampler(full_space, n_iter=n, random_state=seed))
    candidates = []
    for combination in sampled:
        tree = {key: value for key, value in combination.items() if not key.startswith('select__')}
        candidate = {'select__blocks': ('RDKit',), 'select__sl': None, 'select__nsc': None}
        for key, value in combination.items():
            if key.startswith('select__'):
                candidate[key] = value
        candidate['model__config'] = {'algorithm': 'XGBoost', 'params': tree}
        candidates.append(candidate)
    return candidates


def oracle_champions():
    champions = []
    for stage in ORACLE_RESULT_DIRS:
        result_dir = ROOT / 'optedcode' / 'results' / stage
        ranking_path = result_dir / 'fixed_candidate_ranking.csv'
        if ranking_path.exists():
            ranking = pd.read_csv(ranking_path)
        else:
            evaluations = pd.read_csv(result_dir / 'candidate_outer_scores.csv')
            ranking = evaluations.groupby('candidate', as_index=False).agg(
                mean_R2=('outer_R2', 'mean'), params_json=('params_json', 'first'))
            ranking = ranking.sort_values('mean_R2', ascending=False).reset_index(drop=True)
        for row in ranking.head(ORACLE_CHAMPIONS).itertuples():
            champions.append({
                'search_stage': 'oracle_base' if stage == 'gap_xgboost_oracle_outer_r2' else stage,
                'candidate': int(row.candidate), 'oracle_mean_R2': float(row.mean_R2),
                'params': json.loads(row.params_json),
            })
    return champions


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
    space = RawFeatureSpace('gap', generated_dir=GENERATED)
    rows = np.arange(len(space.y))
    assert len(rows) == len(set(space.groups)) == 184
    splits = random_train_test_splits(space)
    if args.max_splits is not None:
        if not 1 <= args.max_splits <= 10:
            raise ValueError('--max-splits must be between 1 and 10')
        splits = splits[:args.max_splits]
    count = 4 if args.smoke else N_CANDIDATES
    candidates = sampled_candidates(count, SEED + 70003)
    champions = oracle_champions() if not args.smoke else []
    selected = [{'params': combination, 'search_stage': 'sampled'} for combination in candidates]
    selected.extend([{'params': champion['params'], 'search_stage': 'oracle_champion',
                     'champion_stage': champion['search_stage'],
                     'champion_candidate': champion['candidate'],
                     'oracle_mean_R2': champion['oracle_mean_R2']} for champion in champions])
    n_selected = len(selected)
    manifest = {
        'stage': 'xgboost_inner_r2', 'seed': SEED, 'target': 'gap', 'records': 184,
        'unique_molecules': 184, 'model_family': 'XGBoost',
        'representation': 'RDKit 2D descriptors from canonical SMILES',
        'source_file': 'data/EST_clean.csv', 'source_sha256': sha256(ROOT / 'data' / 'EST_clean.csv'),
        'outer': {'n_splits': 10, 'test_size': 0.2,
                  'splitter': 'same fixed GroupShuffleSplit partitions as all six oracle rounds'},
        'selection_metric': 'mean inner-CV R2 over 5 deterministic GroupKFold folds',
        'inner': {'n_splits': INNER_N_SPLITS,
                  'splitter': 'deterministic GroupKFold', 'grouping': 'canonical_smiles'},
        'test_fold_role': 'evaluated exactly once; never used for selection',
        'sampled_candidate_count': count, 'champion_count': len(champions),
        'total_candidate_count': n_selected, 'grid': TREE_VALUES,
        'smoke_test': args.smoke, 'max_splits': args.max_splits,
        'partial_evaluation': args.smoke or args.max_splits is not None, 'completed': False,
        'python': sys.version, 'platform': platform.platform(), 'hostname': platform.node(),
        'numpy': np.__version__, 'pandas': pd.__version__, 'scikit_learn': sklearn.__version__,
        'xgboost': xgboost.__version__, 'generation_manifest': generation,
        'code_hashes': {name: sha256(ROOT / 'optedcode' / name) for name in CODE_NAMES},
        'leakage_diagnostic': ('Six oracle rounds selected on outer-test R2 (0.6195 combined). '
                               'Their champions are re-scored here under inner-CV selection so the '
                               'optimism gap can be measured.'),
    }
    (output / 'run_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    metric_rows, prediction_rows, candidate_rows, partition_rows, config_rows = [], [], [], [], []
    for split_id, (train, test) in enumerate(splits):
        started = time.time()
        assert not set(space.groups[train]) & set(space.groups[test])
        folds = GroupKFold(n_splits=2 if args.smoke else INNER_N_SPLITS)
        train_rows = np.asarray(train, dtype=int)
        records = []
        for index, item in enumerate(selected):
            params = item['params']
            inner_scores = []
            inner_mae_scores = []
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
                'split': split_id, 'index': index,
                'search_stage': item['search_stage'],
                'champion_stage': item.get('champion_stage'),
                'champion_candidate': item.get('champion_candidate'),
                'oracle_mean_R2': item.get('oracle_mean_R2'),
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
        print(f"GAP_XGB_INNER split={split_id + 1}/{len(splits)} inner_R2={best['inner_mean_R2']:.6f} "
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
    parser.add_argument('--output', default='optedcode/results/gap_xgboost_inner_r2')
    parser.add_argument('--overwrite', action='store_true')
    return parser.parse_args()


if __name__ == '__main__':
    run(parse_args())