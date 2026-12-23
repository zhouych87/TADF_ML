"""Exploratory oracle HPO: select wlem candidates by maximum outer-test R2.

WARNING: outer test labels participate in model selection. Results are optimistically
biased and must not be reported as unbiased test or external-validation performance.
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

from data_registry import ROOT
from optimize import json_default, metrics
from optimize_random10 import SEED, GENERATED, random_train_test_splits
from optimize_wlem_extratrees_grid_coarse import parameter_grid
from raw_model_data import RawFeatureSpace, make_raw_pipeline

COARSE_DIR = ROOT / 'optedcode' / 'results' / 'wlem_extratrees_grid_coarse'
FINE_DIR = ROOT / 'optedcode' / 'results' / 'wlem_extratrees_grid_fine'


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(params):
    return json.dumps(params, sort_keys=True, default=json_default)


def candidates_for_split(split_id, smoke=False):
    coarse = list(ParameterGrid(parameter_grid(False)))
    fine_plan = json.loads((FINE_DIR / 'fine_grid_plan.json').read_text(encoding='utf-8'))
    fine = list(ParameterGrid(fine_plan['per_split'][str(split_id)]['fine_grid']))
    if smoke:
        coarse = coarse[:1]
        fine = []
    unique = {}
    for stage, candidates in [('coarse', coarse), ('fine', fine)]:
        for params in candidates:
            key = canonical(params)
            if key not in unique:
                unique[key] = {'params': params, 'stages': [stage]}
            elif stage not in unique[key]['stages']:
                unique[key]['stages'].append(stage)
    return list(unique.values())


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
    candidate_counts = {str(i): len(candidates_for_split(i, args.smoke)) for i in range(len(splits))}
    manifest = {
        'stage': 'oracle_outer_r2', 'seed': SEED, 'target': 'emission',
        'records': 192, 'unique_molecules': 192, 'model_family': 'ExtraTrees',
        'representation': 'RDKit 2D descriptors from canonical SMILES',
        'outer': {'n_splits': 10, 'test_size': 0.2, 'splitter': 'same fixed GroupShuffleSplit partitions as random10'},
        'selection_metric': 'maximum outer-test R2', 'candidate_counts': candidate_counts,
        'grid_sources': 'union of coarse and per-split local fine grids; duplicates removed within split',
        'grid_source_hashes': {
            'coarse_inner_candidate_scores.csv': sha256(COARSE_DIR / 'inner_candidate_scores.csv'),
            'fine_grid_plan.json': sha256(FINE_DIR / 'fine_grid_plan.json')},
        'smoke_test': args.smoke, 'max_splits': args.max_splits,
        'partial_evaluation': args.smoke or args.max_splits is not None, 'completed': False,
        'python': sys.version, 'platform': platform.platform(), 'numpy': np.__version__,
        'pandas': pd.__version__, 'scikit_learn': sklearn.__version__, 'generation_manifest': generation,
        'code_hashes': {name: sha256(ROOT / 'optedcode' / name) for name in [
            'optimize.py', 'optimize_random10.py', 'optimize_wlem_extratrees_oracle_outer_r2.py',
            'optimize_wlem_extratrees_grid_coarse.py', 'raw_model_data.py', 'model_zoo.py',
            'random10_stable_models.py', 'generate_opt3d.py', 'opt3d_core.py']},
        'boundary': ('ORACLE EXPLORATION ONLY: outer-test labels select the candidate by maximum R2. '
                     'This is test-set leakage and optimistic post-hoc model selection. '
                     'Not unbiased test performance; not external validation; not for confirmatory manuscript claims.'),
    }
    (output / 'run_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    metric_rows, prediction_rows, candidate_rows, partition_rows, config_rows = [], [], [], [], []
    for split_id, (train, test) in enumerate(splits):
        started = time.time()
        assert not set(space.groups[train]) & set(space.groups[test])
        split_candidates = candidates_for_split(split_id, args.smoke)
        assert len(split_candidates) == candidate_counts[str(split_id)]
        split_records = []
        best_index = None
        best_pipeline = best_test_prediction = None
        for candidate_id, item in enumerate(split_candidates):
            pipeline = make_raw_pipeline(space, SEED + split_id).set_params(**item['params'])
            pipeline.fit(rows[train], space.y[train])
            train_prediction = pipeline.predict(rows[train])
            test_prediction = pipeline.predict(rows[test])
            train_metric = metrics(space.y[train], train_prediction)
            test_metric = metrics(space.y[test], test_prediction)
            record = {
                'split': split_id, 'candidate': candidate_id, 'stages': '|'.join(item['stages']),
                'train_R2': train_metric['r2'], 'train_MAE': train_metric['mae'],
                'train_RMSE': train_metric['rmse'], 'outer_R2': test_metric['r2'],
                'outer_MAE': test_metric['mae'], 'outer_RMSE': test_metric['rmse'],
                'params_json': canonical(item['params']),
            }
            split_records.append(record)
            if best_index is None or test_metric['r2'] > split_records[best_index]['outer_R2']:
                best_index = candidate_id
                best_pipeline = pipeline
                best_test_prediction = test_prediction
        best_record = split_records[best_index]
        train_metric = {'r2': best_record['train_R2'], 'mae': best_record['train_MAE'], 'rmse': best_record['train_RMSE']}
        test_metric = {'r2': best_record['outer_R2'], 'mae': best_record['outer_MAE'], 'rmse': best_record['outer_RMSE']}
        test_prediction = best_test_prediction
        candidate_rows.extend(split_records)
        record = {
            'split': split_id, 'split_number': split_id + 1, 'n_train': len(train), 'n_test': len(test),
            'train_R2': train_metric['r2'], 'train_MAE': train_metric['mae'], 'train_RMSE': train_metric['rmse'],
            'test_R2': test_metric['r2'], 'test_MAE': test_metric['mae'], 'test_RMSE': test_metric['rmse'],
            'best_candidate': best_index, 'candidate_count': len(split_records),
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
            'best_params': split_candidates[best_index]['params'],
            'selected_descriptors': best_pipeline.named_steps['select'].selected_features_,
            'outer': record, 'oracle_selection': True,
        })
        save_state(output, metric_rows, prediction_rows, candidate_rows, partition_rows, config_rows)
        print(f"ORACLE split={split_id + 1}/{len(splits)} max_outer_R2={record['test_R2']:.4f} "
              f"MAE={record['test_MAE']:.3f} candidate={best_index}/{len(split_records)} "
              f"time={record['elapsed_seconds']:.1f}s", flush=True)
    manifest['completed'] = True
    (output / 'run_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(f'Completed: {output}', flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--max-splits', type=int, default=None)
    parser.add_argument('--smoke', action='store_true', help='One candidate in one split for pipeline testing.')
    parser.add_argument('--output', default='optedcode/results/wlem_extratrees_oracle_outer_r2')
    parser.add_argument('--overwrite', action='store_true')
    return parser.parse_args()


if __name__ == '__main__':
    run(parse_args())
