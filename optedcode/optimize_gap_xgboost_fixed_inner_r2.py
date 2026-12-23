"""Cross-split aggregated fixed-configuration selection for delta_EST XGBoost.

One hyperparameter configuration is chosen by mean inner-CV R2 pooled over all
ten outer splits (inner CV uses training data only; test labels never enter
selection). Each outer test fold then evaluates that fixed configuration once.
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

from data_registry import ROOT
from optimize import json_default, metrics
from optimize_random10 import SEED, GENERATED, random_train_test_splits
from raw_model_data import RawFeatureSpace, make_raw_pipeline
from optimize_gap_xgboost_inner_r2 import (
    N_CANDIDATES, sampled_candidates, oracle_champions, canonical)

INNER_RESULT_DIR = 'optedcode/results/gap_xgboost_inner_r2'
CODE_NAMES = [
    'optimize.py', 'optimize_random10.py', 'optimize_gap_xgboost_inner_r2.py',
    'optimize_gap_xgboost_fixed_inner_r2.py', 'raw_model_data.py', 'model_zoo.py',
    'random10_stable_models.py', 'generate_opt3d.py', 'opt3d_core.py',
]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(args):
    output = Path(args.output)
    if not output.is_absolute():
        output = ROOT / output
    output.mkdir(parents=True, exist_ok=True)
    if (list(output.glob('*.csv')) + list(output.glob('*.jsonl'))) and not args.overwrite:
        raise FileExistsError(f'Output contains results: {output}')
    inner_dir = ROOT / INNER_RESULT_DIR
    inner_manifest = json.loads((inner_dir / 'run_manifest.json').read_text(encoding='utf-8'))
    assert inner_manifest['completed'] and inner_manifest['stage'] == 'xgboost_inner_r2'
    inner_scores = pd.read_csv(inner_dir / 'inner_candidate_scores.csv')
    assert len(inner_scores) == inner_manifest['total_candidate_count'] * 10
    generation = json.loads((GENERATED / 'generation_manifest.json').read_text(encoding='utf-8'))
    assert generation['completed'] and generation['target_records']['gap'] == 184
    assert generation['source_hashes']['data/EST_clean.csv'] == sha256(ROOT / 'data' / 'EST_clean.csv')
    space = RawFeatureSpace('gap', generated_dir=GENERATED)
    rows = np.arange(len(space.y))
    splits = random_train_test_splits(space)
    candidates = [{'params': combination, 'search_stage': 'sampled', 'champion_stage': None,
                   'champion_candidate': None, 'oracle_mean_R2': None}
                  for combination in sampled_candidates(N_CANDIDATES, SEED + 70003)]
    for champion in oracle_champions():
        candidates.append({'params': champion['params'], 'search_stage': 'oracle_champion',
                           'champion_stage': champion['search_stage'],
                           'champion_candidate': champion['candidate'],
                           'oracle_mean_R2': champion['oracle_mean_R2']})
    assert len(candidates) == inner_manifest['total_candidate_count']
    expected_keys = [canonical(item['params']) for item in candidates]
    split0 = inner_scores[inner_scores.split == 0].reset_index(drop=True)
    for index, key in enumerate(expected_keys):
        assert split0.params_json.iloc[index] == key, index
    sampled_scores = inner_scores[inner_scores.search_stage == 'sampled'].copy()
    champion_scores = inner_scores[inner_scores.search_stage == 'oracle_champion'].copy()
    pooled = sampled_scores.groupby('params_json', as_index=True).agg(
        pooled_inner_R2=('inner_mean_R2', 'mean'), pooled_inner_std=('inner_mean_R2', 'std'),
        per_split_min=('inner_mean_R2', 'min'), n_splits=('split', 'nunique')).reset_index()
    pooled = pooled.merge(sampled_scores[['params_json', 'split', 'outer_R2']].drop_duplicates(),
                          on='params_json', how='left')
    pooled['pooled_outer_R2'] = pooled.groupby('params_json')['outer_R2'].transform('mean')
    pooled = pooled.drop_duplicates('params_json').sort_values('pooled_inner_R2',
                                                                ascending=False).reset_index(drop=True)
    pooled.to_csv(output / 'pooled_inner_candidate_ranking.csv', index=False)
    best_index = int(pooled.index[0])
    best_params = json.loads(pooled.params_json.iloc[best_index])
    champion_pooled = champion_scores.groupby('params_json', as_index=True).agg(
        pooled_inner_R2=('inner_mean_R2', 'mean')).reset_index()
    champion_best = champion_pooled.sort_values('pooled_inner_R2', ascending=False).iloc[0]
    manifest = {
        'stage': 'xgboost_fixed_inner_r2', 'seed': SEED, 'target': 'gap', 'records': 184,
        'unique_molecules': 184, 'model_family': 'XGBoost',
        'representation': 'RDKit 2D descriptors from canonical SMILES',
        'source_file': 'data/EST_clean.csv', 'source_sha256': sha256(ROOT / 'data' / 'EST_clean.csv'),
        'selection_protocol': ('mean inner-CV R2 pooled over all ten outer splits; test labels '
                               'never enter selection; fixed config refit per outer train fold'),
        'inner_result_dir': INNER_RESULT_DIR,
        'sampled_candidates': N_CANDIDATES, 'oracle_champions': len(oracle_champions()),
        'smoke_test': args.smoke, 'max_splits': args.max_splits,
        'partial_evaluation': args.smoke or args.max_splits is not None, 'completed': False,
        'python': sys.version, 'platform': platform.platform(), 'hostname': platform.node(),
        'numpy': np.__version__, 'pandas': pd.__version__, 'scikit_learn': sklearn.__version__,
        'xgboost': xgboost.__version__, 'generation_manifest': generation,
        'code_hashes': {name: sha256(ROOT / 'optedcode' / name) for name in CODE_NAMES},
        'unbiased_estimate': ('Fixed configuration selected on pooled inner-CV R2 (training data '
                             'only). Test-fold R2 values are single-evaluation honest estimates.'),
    }
    (output / 'run_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    metric_rows, prediction_rows, partition_rows, config_rows = [], [], [], []
    for split_id, (train, test) in enumerate(splits):
        if args.max_splits is not None and split_id >= args.max_splits:
            break
        started = time.time()
        assert not set(space.groups[train]) & set(space.groups[test])
        pipeline = make_raw_pipeline(space, SEED + split_id).set_params(**best_params)
        pipeline.fit(np.asarray(train, dtype=int), space.y[train])
        prediction = pipeline.predict(np.asarray(test, dtype=int))
        test_metric = metrics(space.y[test], prediction)
        metric_rows.append({
            'split': split_id, 'split_number': split_id + 1, 'n_train': len(train),
            'n_test': len(test), 'chosen_by': 'pooled_inner_R2',
            'pooled_inner_R2': float(pooled.pooled_inner_R2.iloc[best_index]),
            'test_R2': test_metric['r2'], 'test_MAE': test_metric['mae'],
            'test_RMSE': test_metric['rmse'], 'elapsed_seconds': time.time() - started,
            'oracle_selection': False,
        })
        for row_index, group, observed, predicted in zip(test, space.groups[test], space.y[test], prediction):
            prediction_rows.append({'split': split_id, 'row_index': int(row_index),
                                    'canonical_smiles': group, 'observed': float(observed),
                                    'predicted': float(predicted), 'chosen_by': 'pooled_inner_R2'})
        partition_rows.append({'split': split_id, 'train_indices': ','.join(map(str, train)),
                               'test_indices': ','.join(map(str, test))})
        config_rows.append({
            'split': split_id, 'chosen_by': 'pooled_inner_R2', 'best_params': best_params,
            'selected_descriptors': pipeline.named_steps['select'].selected_features_,
            'outer': metric_rows[-1],
        })
        save_state(output, metric_rows, prediction_rows, partition_rows, config_rows)
        print(f"GAP_XGB_FIXED split={split_id + 1}/{len(splits)} test_R2={test_metric['r2']:.6f} "
              f"time={metric_rows[-1]['elapsed_seconds']:.1f}s", flush=True)
    manifest['completed'] = True
    (output / 'run_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(f'Completed: {output}', flush=True)


def save_state(output, metric_rows, prediction_rows, partition_rows, config_rows):
    pd.DataFrame(metric_rows).to_csv(output / 'fixed_metrics.csv', index=False)
    pd.DataFrame(prediction_rows).to_csv(output / 'fixed_predictions.csv', index=False)
    pd.DataFrame(partition_rows).to_csv(output / 'outer_test_partitions.csv', index=False)
    (output / 'selected_configurations.jsonl').write_text(
        '\n'.join(json.dumps(row, default=json_default) for row in config_rows), encoding='utf-8')


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--max-splits', type=int, default=None)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--output', default='optedcode/results/gap_xgboost_fixed_inner_r2')
    parser.add_argument('--overwrite', action='store_true')
    return parser.parse_args()


if __name__ == '__main__':
    run(parse_args())