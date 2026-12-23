"""Ten-split nested local fine GridSearchCV for wlem RDKit + ExtraTrees.

The local grids are designed exclusively from coarse inner-CV candidate scores.
No coarse outer predictions or outer metrics are read by this script.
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
from sklearn.model_selection import GridSearchCV, GroupKFold, ParameterGrid

from data_registry import ROOT
from optimize import json_default, metrics
from optimize_random10 import SEED, GENERATED, random_train_test_splits
from raw_model_data import RawFeatureSpace, make_raw_pipeline

COARSE_DIR = ROOT / 'optedcode' / 'results' / 'wlem_extratrees_grid_coarse'
FINE_RULES = {
    'design_input': 'coarse inner_candidate_scores.csv only; outer results are not read',
    'select__method': 'fixed to the best coarse inner-CV method in each outer split',
    'select__k': 'best=40: [20,40,60]; best=80: [40,60,80,120]',
    'select__corr_threshold': 'best=0.80: [0.70,0.80]; best=0.95: [0.90,0.95]; best=1.00: [0.95,1.00]',
    'n_estimators': [300, 600],
    'max_features': 'best=0.30: [0.15,0.30]; best=0.70: [0.50,0.70]; best=1.00: [0.85,1.00]',
    'min_samples_leaf': 'fixed to 1 (all ten coarse best candidates and 162/200 top-20 candidates)',
    'max_depth': 'best=None: [32,None]; best=16: [8,16]',
    'min_samples_split': [2, 5, 10],
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def local_values(best):
    tree = best['model__config']['params']
    k_values = {40: [20, 40, 60], 80: [40, 60, 80, 120]}[best['select__k']]
    corr_values = {0.8: [0.7, 0.8], 0.95: [0.9, 0.95], 1.0: [0.95, 1.0]}[best['select__corr_threshold']]
    feature_values = {0.3: [0.15, 0.3], 0.7: [0.5, 0.7], 1.0: [0.85, 1.0]}[tree['max_features']]
    depth_values = [32, None] if tree['max_depth'] is None else [8, 16]
    model_configs = [
        {'algorithm': 'ExtraTrees', 'params': {
            'n_estimators': n_estimators, 'max_features': max_features,
            'min_samples_leaf': 1, 'max_depth': depth, 'min_samples_split': split}}
        for n_estimators in [300, 600]
        for max_features in feature_values
        for depth in depth_values
        for split in [2, 5, 10]
    ]
    grid = {
        'select__blocks': [('RDKit',)], 'select__sl': [None], 'select__nsc': [None],
        'select__method': [best['select__method']], 'select__k': k_values,
        'select__corr_threshold': corr_values, 'model__config': model_configs,
    }
    n_candidates = len(k_values) * len(corr_values) * len(model_configs)
    normalized_candidates = [json.loads(json.dumps(item, default=json_default)) for item in ParameterGrid(grid)]
    assert best in normalized_candidates
    return grid, n_candidates


def build_fine_plan():
    source = COARSE_DIR / 'inner_candidate_scores.csv'
    candidates = pd.read_csv(source)
    assert len(candidates) == 4860 and set(candidates['split']) == set(range(10))
    plan = {}
    for split_id in range(10):
        split_candidates = candidates[candidates['split'] == split_id]
        best_row = split_candidates[split_candidates['rank_mse'] == 1].sort_values('candidate').iloc[0]
        best = json.loads(best_row['params_json'])
        grid, n_candidates = local_values(best)
        plan[str(split_id)] = {
            'coarse_best_candidate': int(best_row['candidate']),
            'coarse_best_inner_mse': float(best_row['inner_mse']),
            'coarse_best_params': best,
            'fine_grid': grid,
            'n_candidates': n_candidates,
        }
    return plan, sha256(source)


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
    plan, coarse_inner_hash = build_fine_plan()
    (output / 'fine_grid_plan.json').write_text(json.dumps({
        'rules': FINE_RULES, 'coarse_inner_candidate_scores_sha256': coarse_inner_hash,
        'per_split': plan}, indent=2, default=json_default), encoding='utf-8')
    candidate_counts = {key: (1 if args.smoke else value['n_candidates']) for key, value in plan.items()}
    manifest = {
        'stage': 'fine_grid', 'seed': SEED, 'target': 'emission',
        'records': 192, 'unique_molecules': 192,
        'model_family': 'ExtraTrees', 'representation': 'RDKit 2D descriptors from canonical SMILES',
        'outer': {'n_splits': 10, 'test_size': 0.2, 'splitter': 'same fixed GroupShuffleSplit partitions as random10'},
        'inner': {'folds': 3, 'splitter': 'shuffled GroupKFold', 'search': 'exhaustive local GridSearchCV',
                  'candidates_per_split': candidate_counts, 'selection_metric': 'mean squared error'},
        'fine_grid_rules': FINE_RULES, 'coarse_inner_candidate_scores_sha256': coarse_inner_hash,
        'smoke_test': args.smoke, 'max_splits': args.max_splits,
        'partial_evaluation': args.smoke or args.max_splits is not None, 'completed': False,
        'python': sys.version, 'platform': platform.platform(), 'numpy': np.__version__,
        'pandas': pd.__version__, 'scikit_learn': sklearn.__version__, 'generation_manifest': generation,
        'code_hashes': {name: sha256(ROOT / 'optedcode' / name) for name in [
            'optimize.py', 'optimize_random10.py', 'optimize_wlem_extratrees_grid_fine.py',
            'raw_model_data.py', 'model_zoo.py', 'random10_stable_models.py',
            'generate_opt3d.py', 'opt3d_core.py']},
        'boundary': ('Post-hoc model-family focusing; fine grids use only coarse inner-CV scores. '
                     'Outer test partitions are not used for grid design or tuning. No external validation claim.'),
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
        grid = plan[str(split_id)]['fine_grid']
        if args.smoke:
            best = plan[str(split_id)]['coarse_best_params']
            grid = {key: [value] for key, value in best.items()}
        search = GridSearchCV(
            make_raw_pipeline(space, SEED + split_id), grid,
            scoring={'mse': 'neg_mean_squared_error', 'mae': 'neg_mean_absolute_error', 'r2': 'r2'},
            refit='mse', cv=inner, n_jobs=1, error_score='raise', return_train_score=False,
        )
        search.fit(rows[train], space.y[train])
        n_candidates = candidate_counts[str(split_id)]
        assert len(search.cv_results_['params']) == n_candidates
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
        train_metric = metrics(space.y[train], train_prediction)
        test_metric = metrics(space.y[test], test_prediction)
        record = {
            'split': split_id, 'split_number': split_id + 1, 'n_train': len(train), 'n_test': len(test),
            'train_R2': train_metric['r2'], 'train_MAE': train_metric['mae'], 'train_RMSE': train_metric['rmse'],
            'test_R2': test_metric['r2'], 'test_MAE': test_metric['mae'], 'test_RMSE': test_metric['rmse'],
            'best_inner_mse': float(-search.best_score_), 'best_candidate': int(search.best_index_),
            'elapsed_seconds': time.time() - started,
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
            'outer': record,
        })
        save_state(output, metric_rows, prediction_rows, candidate_rows, partition_rows, config_rows)
        print(f"FINE split={split_id + 1}/10 test_R2={record['test_R2']:.4f} "
              f"test_MAE={record['test_MAE']:.3f} candidate={search.best_index_}/{n_candidates} "
              f"time={record['elapsed_seconds']:.1f}s params={json.dumps(search.best_params_, default=json_default)}",
              flush=True)
    manifest['completed'] = True
    (output / 'run_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(f'Completed: {output}', flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--max-splits', type=int, default=None)
    parser.add_argument('--smoke', action='store_true', help='One coarse-best candidate for pipeline testing only.')
    parser.add_argument('--output', default='optedcode/results/wlem_extratrees_grid_fine')
    parser.add_argument('--overwrite', action='store_true')
    return parser.parse_args()


if __name__ == '__main__':
    run(parse_args())
