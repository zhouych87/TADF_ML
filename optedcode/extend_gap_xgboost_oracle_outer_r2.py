"""Add 500 random candidates per split to the delta_EST XGBoost outer-R2 oracle search.

The original 486-candidate results are reused unchanged. Outer-test labels select
hyperparameters, so both original and extended results are optimistic oracle
explorations with test-set leakage, not unbiased performance estimates.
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
from optimize_gap_xgboost_oracle_outer_r2 import candidates as base_candidates

BASE_DIR = ROOT / 'optedcode' / 'results' / 'gap_xgboost_oracle_outer_r2'
EXTENDED_SEED = SEED + 5000
EXPANDED_VALUES = {
    'select__method': ['f_regression', 'mutual_info', 'extra_trees'],
    'select__k': [10, 20, 40, 80, 160],
    'select__corr_threshold': [0.70, 0.80, 0.90, 0.95, 1.0],
    'n_estimators': [300, 600, 1000],
    'learning_rate': [0.01, 0.03, 0.05, 0.10, 0.15],
    'max_depth': [2, 3, 4, 5, 6],
    'min_child_weight': [1, 2, 3, 6, 10],
    'subsample': [0.6, 0.8, 1.0],
    'colsample_bytree': [0.6, 0.8, 1.0],
    'reg_lambda': [1.0, 5.0, 10.0, 20.0],
    'reg_alpha': [0.0, 0.01, 0.1, 1.0],
}
BASE_FILES = [
    'run_manifest.json', 'outer_metrics.csv', 'outer_predictions.csv',
    'candidate_outer_scores.csv', 'outer_test_partitions.csv', 'selected_configurations.jsonl',
]
CODE_NAMES = [
    'optimize.py', 'optimize_random10.py', 'optimize_gap_xgboost_oracle_outer_r2.py',
    'extend_gap_xgboost_oracle_outer_r2.py', 'raw_model_data.py', 'model_zoo.py',
    'random10_stable_models.py', 'generate_opt3d.py', 'opt3d_core.py',
]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(params):
    return json.dumps(params, sort_keys=True, default=json_default)


def extended_candidates(count, seed=EXTENDED_SEED):
    """Sample unique configurations and exclude every original-grid candidate."""
    if count < 1:
        raise ValueError('Extended candidate count must be positive')
    rng = np.random.default_rng(seed)
    excluded = {canonical(params) for params in base_candidates(False)}
    seen = set()
    sampled = []
    while len(sampled) < count:
        tree = {
            'n_estimators': int(rng.choice(EXPANDED_VALUES['n_estimators'])),
            'learning_rate': float(rng.choice(EXPANDED_VALUES['learning_rate'])),
            'max_depth': int(rng.choice(EXPANDED_VALUES['max_depth'])),
            'min_child_weight': int(rng.choice(EXPANDED_VALUES['min_child_weight'])),
            'subsample': float(rng.choice(EXPANDED_VALUES['subsample'])),
            'colsample_bytree': float(rng.choice(EXPANDED_VALUES['colsample_bytree'])),
            'reg_lambda': float(rng.choice(EXPANDED_VALUES['reg_lambda'])),
            'reg_alpha': float(rng.choice(EXPANDED_VALUES['reg_alpha'])),
        }
        params = {
            'select__blocks': ('RDKit',), 'select__sl': None, 'select__nsc': None,
            'select__method': str(rng.choice(EXPANDED_VALUES['select__method'])),
            'select__k': int(rng.choice(EXPANDED_VALUES['select__k'])),
            'select__corr_threshold': float(rng.choice(EXPANDED_VALUES['select__corr_threshold'])),
            'model__config': {'algorithm': 'XGBoost', 'params': tree},
        }
        key = canonical(params)
        if key in excluded or key in seen:
            continue
        seen.add(key)
        sampled.append(params)
    return sampled


def metric_record(split_id, train, test, best, candidate_count, elapsed):
    return {
        'split': split_id, 'split_number': split_id + 1, 'n_train': len(train), 'n_test': len(test),
        'train_R2': best['train_R2'], 'train_MAE': best['train_MAE'], 'train_RMSE': best['train_RMSE'],
        'test_R2': best['outer_R2'], 'test_MAE': best['outer_MAE'], 'test_RMSE': best['outer_RMSE'],
        'best_candidate': int(best['candidate']), 'candidate_count': candidate_count,
        'elapsed_seconds': elapsed, 'oracle_selection': True,
    }


def save_state(output, combined_metrics, extended_metrics, prediction_rows, combined_candidates,
               extended_candidates_rows, partition_rows, config_rows):
    pd.DataFrame(combined_metrics).to_csv(output / 'outer_metrics.csv', index=False)
    pd.DataFrame(extended_metrics).to_csv(output / 'extended_only_metrics.csv', index=False)
    pd.DataFrame(prediction_rows).to_csv(output / 'outer_predictions.csv', index=False)
    pd.DataFrame(combined_candidates).to_csv(output / 'candidate_outer_scores.csv', index=False)
    pd.DataFrame(extended_candidates_rows).to_csv(output / 'extended_candidate_outer_scores.csv', index=False)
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
    base_manifest = json.loads((BASE_DIR / 'run_manifest.json').read_text(encoding='utf-8'))
    assert base_manifest['completed'] and not base_manifest['partial_evaluation']
    assert base_manifest['target'] == 'gap' and base_manifest['candidate_count_per_split'] == 486
    base_hashes = {name: sha256(BASE_DIR / name) for name in BASE_FILES}
    base_outer = pd.read_csv(BASE_DIR / 'outer_metrics.csv')
    base_predictions = pd.read_csv(BASE_DIR / 'outer_predictions.csv')
    base_candidate_frame = pd.read_csv(BASE_DIR / 'candidate_outer_scores.csv')
    base_candidate_frame.insert(0, 'search_stage', 'base')
    base_partitions = pd.read_csv(BASE_DIR / 'outer_test_partitions.csv')
    base_configurations = [json.loads(line) for line in
                           (BASE_DIR / 'selected_configurations.jsonl').read_text(encoding='utf-8').splitlines()]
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
    candidate_list = extended_candidates(count)
    partial = args.smoke or args.max_splits is not None or count != 500
    manifest = {
        'stage': 'xgboost_oracle_outer_r2_extended', 'seed': SEED, 'extended_random_seed': EXTENDED_SEED,
        'target': 'gap', 'records': 184, 'unique_molecules': 184, 'model_family': 'XGBoost',
        'representation': 'RDKit 2D descriptors from canonical SMILES',
        'source_file': 'data/EST_clean.csv', 'source_sha256': sha256(ROOT / 'data' / 'EST_clean.csv'),
        'outer': {'n_splits': 10, 'test_size': 0.2,
                  'splitter': 'same fixed GroupShuffleSplit partitions as the original 486-candidate search'},
        'selection_metric': 'maximum outer-test R2',
        'base_result_dir': str(BASE_DIR.relative_to(ROOT)), 'base_file_hashes': base_hashes,
        'base_candidate_count_per_split': 486, 'candidate_count_per_split': count,
        'combined_candidate_count_per_split': 486 + count,
        'search': 'deterministic random sampling of additional unique candidates; original results reused',
        'tie_rule': 'Retain the base model unless an extended candidate has strictly greater outer R2.',
        'grid': EXPANDED_VALUES, 'smoke_test': args.smoke, 'max_splits': args.max_splits,
        'partial_evaluation': partial, 'completed': False,
        'python': sys.version, 'platform': platform.platform(), 'hostname': platform.node(),
        'numpy': np.__version__, 'pandas': pd.__version__, 'scikit_learn': sklearn.__version__,
        'xgboost': xgboost.__version__, 'generation_manifest': generation,
        'code_hashes': {name: sha256(ROOT / 'optedcode' / name) for name in CODE_NAMES},
        'boundary': ('ORACLE EXPLORATION ONLY: outer-test labels select XGBoost hyperparameters by maximum R2. '
                     'Additional searching increases adaptive test-set overfitting. Results are not unbiased test '
                     'performance, external validation, or confirmatory manuscript evidence.'),
    }
    (output / 'run_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    combined_metrics, extended_metrics, prediction_rows = [], [], []
    combined_candidate_rows, extended_candidate_rows, partition_rows, config_rows = [], [], [], []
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
                'search_stage': 'extended', 'split': split_id, 'candidate': candidate_id,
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
        extended_best = split_records[best_index]
        extended_candidate_rows.extend(split_records)
        base_split = base_candidate_frame[base_candidate_frame.split == split_id]
        base_outer_row = base_outer[base_outer.split == split_id].iloc[0]
        base_best = base_split[base_split.candidate == base_outer_row.best_candidate].iloc[0].to_dict()
        elapsed = time.time() - started
        extended_record = metric_record(split_id, train, test, extended_best, count, elapsed)
        extended_metrics.append(extended_record)
        use_extended = extended_best['outer_R2'] > base_best['outer_R2']
        chosen = extended_best if use_extended else base_best
        stage = 'extended' if use_extended else 'base'
        combined_record = metric_record(split_id, train, test, chosen, 486 + count, elapsed)
        combined_record.update({
            'best_stage': stage, 'base_R2': base_best['outer_R2'],
            'extended_R2': extended_best['outer_R2'],
            'improvement_over_base': chosen['outer_R2'] - base_best['outer_R2'],
        })
        combined_metrics.append(combined_record)
        combined_candidate_rows.extend(base_split.to_dict('records'))
        combined_candidate_rows.extend(split_records)
        partition_rows.append(base_partitions[base_partitions.split == split_id].iloc[0].to_dict())
        if use_extended:
            selected_descriptors = best_pipeline.named_steps['select'].selected_features_
            selected_params = candidate_list[best_index]
            for row_index, group, observed, predicted in zip(
                    test, space.groups[test], space.y[test], best_test_prediction):
                prediction_rows.append({
                    'split': split_id, 'row_index': int(row_index), 'canonical_smiles': group,
                    'observed': float(observed), 'predicted': float(predicted), 'best_stage': stage,
                })
        else:
            base_configuration = copy.deepcopy(base_configurations[split_id])
            selected_descriptors = base_configuration['selected_descriptors']
            selected_params = base_configuration['best_params']
            saved = base_predictions[base_predictions.split == split_id]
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
        save_state(output, combined_metrics, extended_metrics, prediction_rows, combined_candidate_rows,
                   extended_candidate_rows, partition_rows, config_rows)
        print(f"GAP_XGB_EXTENDED split={split_id + 1}/{len(splits)} "
              f"extended_R2={extended_best['outer_R2']:.6f} base_R2={base_best['outer_R2']:.6f} "
              f"chosen={stage} improvement={combined_record['improvement_over_base']:+.6f} "
              f"candidate={best_index}/{count} time={elapsed:.1f}s", flush=True)
    manifest['completed'] = True
    (output / 'run_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(f'Completed: {output}', flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--n-candidates', type=int, default=500)
    parser.add_argument('--max-splits', type=int, default=None)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--output', default='optedcode/results/gap_xgboost_oracle_outer_r2_extended')
    parser.add_argument('--overwrite', action='store_true')
    return parser.parse_args()


if __name__ == '__main__':
    run(parse_args())
