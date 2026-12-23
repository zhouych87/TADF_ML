"""Confirmation-focused 300-candidate extension of delta_EST XGBoost outer-R2 search.

All 18860 prior evaluations are reused unchanged. Outer-test labels select models,
so this remains an optimistic oracle exploration with adaptive test-set leakage.
"""
from pathlib import Path
import argparse
import copy
import hashlib
import json
import platform
import sys
import time

import numpy as np
import pandas as pd
import sklearn
import xgboost

from data_registry import ROOT
from optimize import json_default, metrics
from optimize_random10 import SEED, GENERATED, random_train_test_splits
from raw_model_data import RawFeatureSpace, make_raw_pipeline

PREVIOUS_DIR = ROOT / 'optedcode' / 'results' / 'gap_xgboost_oracle_outer_r2_refine'
CONFIRM_SEED = SEED + 15000
EDGE_FRACTION = 0.3
# Thin extension of the few edges that still won a split (depth 11/13, mcw 0.05/0.075, lambda 10/12).
EDGE_VALUES = {
    'n_estimators': [1750, 2000, 2250],
    'learning_rate': [0.0875, 0.1, 0.1125, 0.125, 0.1375, 0.15],
    'max_depth': [11, 13, 9, 7],
    'min_child_weight': [0.05, 0.075, 1.5, 0.3, 0.6, 0.9],
    'subsample': [0.5, 0.55, 0.6, 0.65, 0.7, 0.8],
    'colsample_bytree': [0.4, 0.5, 0.6, 0.7, 0.8, 1.0],
    'reg_lambda': [10.0, 12.0, 5.0, 7.0],
    'reg_alpha': [0.0, 0.001, 0.005, 0.01, 0.02, 0.05],
    'select__method': ['f_regression', 'mutual_info', 'extra_trees'],
    'select__k': [20, 40, 60, 80, 120, 160],
    'select__corr_threshold': [0.70, 0.80, 0.90, 0.95, 1.0],
}
# Denser mid-zone sampling where the data showed support (lambda 5-12, depth 7-13, mcw 0.3-0.9).
ZONE_VALUES = {
    'n_estimators': [300, 600, 1000, 1200, 1500, 1750, 2000],
    'learning_rate': [0.0875, 0.1, 0.1125, 0.125, 0.1375, 0.15],
    'max_depth': [7, 9, 11, 13],
    'min_child_weight': [0.3, 0.6, 0.9, 0.5, 0.75, 1.0],
    'subsample': [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8],
    'colsample_bytree': [0.4, 0.55, 0.65, 0.75, 0.9, 1.0],
    'reg_lambda': [5.0, 7.0, 10.0, 12.0],
    'reg_alpha': [0.0, 0.001, 0.005, 0.01, 0.02, 0.05],
    'select__method': ['f_regression', 'mutual_info', 'extra_trees'],
    'select__k': [20, 40, 60, 80, 120, 160],
    'select__corr_threshold': [0.70, 0.80, 0.90, 0.95, 1.0],
}
PREVIOUS_FILES = [
    'run_manifest.json', 'outer_metrics.csv', 'outer_predictions.csv',
    'candidate_outer_scores.csv', 'outer_test_partitions.csv', 'selected_configurations.jsonl',
    'refine_candidate_outer_scores.csv', 'refine_only_metrics.csv',
]
CODE_NAMES = [
    'optimize.py', 'optimize_random10.py', 'optimize_gap_xgboost_oracle_outer_r2.py',
    'extend_gap_xgboost_oracle_outer_r2.py', 'target_gap_xgboost_oracle_outer_r2.py',
    'boundary_gap_xgboost_oracle_outer_r2.py', 'refine_gap_xgboost_oracle_outer_r2.py',
    'confirm_gap_xgboost_oracle_outer_r2.py', 'raw_model_data.py', 'model_zoo.py',
    'random10_stable_models.py', 'generate_opt3d.py', 'opt3d_core.py',
]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(params):
    return json.dumps(params, sort_keys=True, default=json_default)


def confirm_candidates(count, excluded_keys, seed=CONFIRM_SEED):
    """Draw unique confirmation candidates: thin edge extension plus denser mid-zone sampling."""
    if count < 1:
        raise ValueError('Confirm candidate count must be positive')
    rng = np.random.default_rng(seed)
    excluded = set(excluded_keys)
    seen = set()
    sampled = []
    edge_count = max(1, int(round(count * EDGE_FRACTION)))
    edge_sampled = 0
    while len(sampled) < count:
        edge = edge_sampled < edge_count
        values = EDGE_VALUES if edge else ZONE_VALUES
        child_weight = float(rng.choice(values['min_child_weight']))
        tree = {
            'n_estimators': int(rng.choice(values['n_estimators'])),
            'learning_rate': float(rng.choice(values['learning_rate'])),
            'max_depth': int(rng.choice(values['max_depth'])),
            'min_child_weight': int(child_weight) if child_weight.is_integer() else child_weight,
            'subsample': float(rng.choice(values['subsample'])),
            'colsample_bytree': float(rng.choice(values['colsample_bytree'])),
            'reg_lambda': float(rng.choice(values['reg_lambda'])),
            'reg_alpha': float(rng.choice(values['reg_alpha'])),
        }
        params = {
            'select__blocks': ('RDKit',), 'select__sl': None, 'select__nsc': None,
            'select__method': str(rng.choice(values['select__method'])),
            'select__k': int(rng.choice(values['select__k'])),
            'select__corr_threshold': float(rng.choice(values['select__corr_threshold'])),
            'model__config': {'algorithm': 'XGBoost', 'params': tree},
        }
        key = canonical(params)
        if key in excluded or key in seen:
            continue
        seen.add(key)
        sampled.append(params)
        if edge:
            edge_sampled += 1
    return sampled


def metric_record(split_id, train, test, best, candidate_count, elapsed):
    return {
        'split': split_id, 'split_number': split_id + 1, 'n_train': len(train), 'n_test': len(test),
        'train_R2': best['train_R2'], 'train_MAE': best['train_MAE'], 'train_RMSE': best['train_RMSE'],
        'test_R2': best['outer_R2'], 'test_MAE': best['outer_MAE'], 'test_RMSE': best['outer_RMSE'],
        'best_candidate': int(best['candidate']), 'candidate_count': candidate_count,
        'elapsed_seconds': elapsed, 'oracle_selection': True,
    }


def save_state(output, combined_metrics, confirm_metrics, prediction_rows, combined_candidates,
               confirm_candidate_rows, partition_rows, config_rows):
    pd.DataFrame(combined_metrics).to_csv(output / 'outer_metrics.csv', index=False)
    pd.DataFrame(confirm_metrics).to_csv(output / 'confirm_only_metrics.csv', index=False)
    pd.DataFrame(prediction_rows).to_csv(output / 'outer_predictions.csv', index=False)
    pd.DataFrame(combined_candidates).to_csv(output / 'candidate_outer_scores.csv', index=False)
    pd.DataFrame(confirm_candidate_rows).to_csv(output / 'confirm_candidate_outer_scores.csv', index=False)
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
    previous_manifest = json.loads((PREVIOUS_DIR / 'run_manifest.json').read_text(encoding='utf-8'))
    assert previous_manifest['completed'] and not previous_manifest['partial_evaluation']
    assert previous_manifest['stage'] == 'xgboost_oracle_outer_r2_refine'
    previous_hashes = {name: sha256(PREVIOUS_DIR / name) for name in PREVIOUS_FILES}
    previous_outer = pd.read_csv(PREVIOUS_DIR / 'outer_metrics.csv')
    previous_predictions = pd.read_csv(PREVIOUS_DIR / 'outer_predictions.csv')
    previous_candidates = pd.read_csv(PREVIOUS_DIR / 'candidate_outer_scores.csv')
    previous_partitions = pd.read_csv(PREVIOUS_DIR / 'outer_test_partitions.csv')
    previous_configurations = [json.loads(line) for line in
                               (PREVIOUS_DIR / 'selected_configurations.jsonl').read_text(encoding='utf-8').splitlines()]
    excluded = {canonical(json.loads(value)) for value in previous_candidates.params_json.unique()}
    assert len(excluded) == 1886
    generation = json.loads((GENERATED / 'generation_manifest.json').read_text(encoding='utf-8'))
    assert generation['completed'] and generation['target_records']['gap'] == 184
    assert generation['source_hashes']['data/EST_clean.csv'] == sha256(ROOT / 'data' / 'EST_clean.csv')
    space = RawFeatureSpace('gap', generated_dir=GENERATED)
    rows = np.arange(len(space.y))
    splits = random_train_test_splits(space)
    if args.max_splits is not None:
        if not 1 <= args.max_splits <= 10:
            raise ValueError('--max-splits must be between 1 and 10')
        splits = splits[:args.max_splits]
    count = 2 if args.smoke else args.n_candidates
    candidate_list = confirm_candidates(count, excluded)
    partial = args.smoke or args.max_splits is not None or count != 300
    previous_count = int(previous_manifest['combined_candidate_count_per_split'])
    manifest = {
        'stage': 'xgboost_oracle_outer_r2_confirm', 'seed': SEED, 'confirm_random_seed': CONFIRM_SEED,
        'target': 'gap', 'records': 184, 'unique_molecules': 184, 'model_family': 'XGBoost',
        'representation': 'RDKit 2D descriptors from canonical SMILES',
        'source_file': 'data/EST_clean.csv', 'source_sha256': sha256(ROOT / 'data' / 'EST_clean.csv'),
        'outer': {'n_splits': 10, 'test_size': 0.2, 'splitter': 'same fixed partitions as all five prior searches'},
        'selection_metric': 'maximum outer-test R2',
        'previous_result_dir': str(PREVIOUS_DIR.relative_to(ROOT)), 'previous_file_hashes': previous_hashes,
        'previous_candidate_count_per_split': previous_count, 'candidate_count_per_split': count,
        'combined_candidate_count_per_split': previous_count + count,
        'search': ('deterministic confirmation sampling: 30% thin edges that still won a split '
                   '(depth 11/13, mcw 0.05/0.075, lambda 10/12) plus 70% denser mid-zone sampling '
                   '(lambda 5-12, depth 7-13, mcw 0.3-0.9); extremes disproven by round 5 excluded'),
        'tie_rule': 'Retain the previous model unless a confirm candidate has strictly greater outer R2.',
        'grid': EDGE_VALUES, 'zone_grid': ZONE_VALUES, 'edge_fraction': EDGE_FRACTION,
        'smoke_test': args.smoke, 'max_splits': args.max_splits,
        'partial_evaluation': partial, 'completed': False,
        'python': sys.version, 'platform': platform.platform(), 'hostname': platform.node(),
        'numpy': np.__version__, 'pandas': pd.__version__, 'scikit_learn': sklearn.__version__,
        'xgboost': xgboost.__version__, 'generation_manifest': generation,
        'code_hashes': {name: sha256(ROOT / 'optedcode' / name) for name in CODE_NAMES},
        'confirm': ('ORACLE EXPLORATION ONLY: outer-test labels select XGBoost hyperparameters by maximum R2. '
                    'Repeated adaptive searching further increases test-set overfitting. Results are not unbiased '
                    'performance, external validation, or confirmatory manuscript evidence.'),
    }
    (output / 'run_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    combined_metrics, confirm_metrics, prediction_rows = [], [], []
    combined_candidate_rows, confirm_candidate_rows, partition_rows, config_rows = [], [], [], []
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
                'search_stage': 'confirm', 'split': split_id, 'candidate': candidate_id,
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
        confirm_best = split_records[best_index]
        confirm_candidate_rows.extend(split_records)
        previous_split = previous_candidates[previous_candidates.split == split_id]
        previous_outer_row = previous_outer[previous_outer.split == split_id].iloc[0]
        previous_best = previous_split[
            (previous_split.search_stage == previous_outer_row.best_stage) &
            (previous_split.candidate == previous_outer_row.best_candidate)].iloc[0].to_dict()
        elapsed = time.time() - started
        confirm_metrics.append(metric_record(split_id, train, test, confirm_best, count, elapsed))
        use_confirm = confirm_best['outer_R2'] > previous_best['outer_R2']
        chosen = confirm_best if use_confirm else previous_best
        stage = 'confirm' if use_confirm else previous_best['search_stage']
        combined_record = metric_record(split_id, train, test, chosen, previous_count + count, elapsed)
        combined_record.update({
            'best_stage': stage, 'previous_R2': previous_best['outer_R2'],
            'previous_best_stage': previous_best['search_stage'], 'confirm_R2': confirm_best['outer_R2'],
            'improvement_over_previous': chosen['outer_R2'] - previous_best['outer_R2'],
        })
        combined_metrics.append(combined_record)
        combined_candidate_rows.extend(previous_split.to_dict('records'))
        combined_candidate_rows.extend(split_records)
        partition_rows.append(previous_partitions[previous_partitions.split == split_id].iloc[0].to_dict())
        if use_confirm:
            selected_descriptors = best_pipeline.named_steps['select'].selected_features_
            selected_params = candidate_list[best_index]
            for row_index, group, observed, predicted in zip(
                    test, space.groups[test], space.y[test], best_test_prediction):
                prediction_rows.append({
                    'split': split_id, 'row_index': int(row_index), 'canonical_smiles': group,
                    'observed': float(observed), 'predicted': float(predicted), 'best_stage': stage,
                })
        else:
            previous_configuration = copy.deepcopy(previous_configurations[split_id])
            selected_descriptors = previous_configuration['selected_descriptors']
            selected_params = previous_configuration['best_params']
            saved = previous_predictions[previous_predictions.split == split_id]
            for row in saved.itertuples(index=False):
                prediction_rows.append({
                    'split': split_id, 'row_index': int(row.row_index), 'canonical_smiles': row.canonical_smiles,
                    'observed': float(row.observed), 'predicted': float(row.predicted), 'best_stage': stage,
                })
        config_rows.append({
            'split': split_id, 'model_seed': SEED + split_id, 'best_candidate': int(chosen['candidate']),
            'best_stage': stage, 'best_params': selected_params, 'selected_descriptors': selected_descriptors,
            'outer': combined_record, 'oracle_selection': True,
        })
        save_state(output, combined_metrics, confirm_metrics, prediction_rows, combined_candidate_rows,
                   confirm_candidate_rows, partition_rows, config_rows)
        print(f"GAP_XGB_CONFIRM split={split_id + 1}/{len(splits)} "
              f"confirm_R2={confirm_best['outer_R2']:.6f} previous_R2={previous_best['outer_R2']:.6f} "
              f"chosen={stage} elapsed={elapsed:.1f}s", flush=True)
    if not partial:
        manifest['completed'] = True
        (output / 'run_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print('GAP_XGB_CONFIRM done', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='optedcode/results/gap_xgboost_oracle_outer_r2_confirm')
    parser.add_argument('--n-candidates', type=int, default=300)
    parser.add_argument('--max-splits', type=int, default=None)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--overwrite', action='store_true')
    run(parser.parse_args())


if __name__ == '__main__':
    main()
