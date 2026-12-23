"""Frozen second-round nested CV for delta_EST with fresh outer splits.

Model development was informed by post-hoc diagnostics of the first run. All
hyperparameters and ensemble weights remain inner-training-only. Fresh random
repeats reduce fold-specific reuse but are not independent external validation.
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
from sklearn.base import clone
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, RandomizedSearchCV, cross_val_predict

from data_registry import ROOT
from optimize import json_default, metrics, diverse_top_candidates, simplex_weights, save_state
from targeted_gap_data import TargetedFeatureSpace, make_targeted_pipeline, targeted_search_space, NEW_BLOCKS
from raw_model_data import NSC_VALUES
from generate_opt3d import SL_VALUES

SEED = 20261205
GENERATED = ROOT / 'optedcode' / 'generated' / 'opt3d_curated'


def fresh_splits(space, repeats):
    rows = np.arange(len(space.y))
    splits, identities = [], []
    for repeat in range(repeats):
        splitter = GroupKFold(n_splits=5, shuffle=True, random_state=SEED + repeat)
        for fold, (train, test) in enumerate(splitter.split(rows, space.y, space.groups), 1):
            splits.append((train, test))
            identities.append({'repeat': repeat + 1, 'fold': fold})
    return splits, identities


def run(args):
    output = Path(args.output)
    if not output.is_absolute():
        output = ROOT / output
    output.mkdir(parents=True, exist_ok=True)
    if (list(output.glob('*.csv')) + list(output.glob('*.jsonl'))) and not args.overwrite:
        raise FileExistsError(f'Output contains results: {output}')
    generation = json.loads((GENERATED / 'generation_manifest.json').read_text(encoding='utf-8'))
    assert generation['completed'] and generation['target_records']['gap'] == 184
    assert generation['descriptor_sha256'] == hashlib.sha256((GENERATED / 'descriptors.npy').read_bytes()).hexdigest()
    assert generation['record_map_sha256'] == hashlib.sha256((GENERATED / 'raw_record_map.csv').read_bytes()).hexdigest()

    metric_rows, prediction_rows, config_rows = [], [], []
    candidate_rows, partition_rows, component_rows, inner_oof_rows = [], [], [], []
    manifest = {
        'seed': SEED, 'target': 'gap', 'dataset': 'data/EST_clean.csv; 184 unique canonical molecules',
        'generated_dir': str(GENERATED.relative_to(ROOT)),
        'development_basis': ('Frozen after first-run residual diagnostics: regularized models, additional 2D '
                              'representations and an inner-OOF training-mean shrinkage component.'),
        'outer': {'folds': 5, 'repeats': args.outer_repeats, 'grouping': 'canonical_smiles',
                  'splitter': 'fresh shuffled GroupKFold seeds', 'fresh_relative_to_first_run': True},
        'inner': {'folds': 3, 'grouping': 'canonical_smiles', 'random_configurations': args.n_iter,
                  'candidate_design': 'equal static/OPT3D budgets; regularized and robust models; fixed anchors',
                  'selection_metric': 'mean squared error'},
        'new_representations': NEW_BLOCKS,
        'ensemble': {'max_distinct_data_driven_algorithms': args.ensemble_top,
                     'training_mean_component_always_available': True,
                     'minimum_inner_mse_improvement': args.min_ensemble_improvement,
                     'weights': 'nonnegative simplex fitted to inner OOF only',
                     'baseline_oof': 'each inner validation row receives its own inner-training-fold mean'},
        'sl_values': SL_VALUES, 'nsc_values': NSC_VALUES,
        'max_outer_splits': args.max_outer_splits,
        'partial_evaluation': args.max_outer_splits is not None, 'completed': False,
        'python': sys.version, 'platform': platform.platform(), 'numpy': np.__version__,
        'pandas': pd.__version__, 'scikit_learn': sklearn.__version__, 'xgboost': xgboost.__version__,
        'generation_manifest': generation,
        'code_hashes': {name: hashlib.sha256((ROOT / 'optedcode' / name).read_bytes()).hexdigest()
                        for name in ['optimize.py', 'optimize_gap_targeted.py', 'targeted_gap_data.py',
                                     'raw_model_data.py', 'model_zoo.py', 'opt3d_core.py', 'generate_opt3d.py',
                                     'generate_curated_opt3d.py', 'complete_curated_fallback.py',
                                     'repair_smiles.py', 'deduplicate_by_molecule.py']},
        'boundary': ('Fresh repeated nested CV after post-hoc development on the same 184 molecules; '
                     'not independent external or scaffold-separated validation.'),
    }
    (output / 'run_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')

    space = TargetedFeatureSpace('gap', generated_dir=GENERATED)
    rows = np.arange(len(space.y))
    assert len(rows) == len(set(space.groups)) == 184
    splits, identities = fresh_splits(space, args.outer_repeats)
    if args.max_outer_splits is not None:
        splits = splits[:args.max_outer_splits]
        identities = identities[:args.max_outer_splits]
    manifest['data'] = {'records': len(rows), 'unique_molecules': len(set(space.groups)),
                        'source_rows': space.records.source_row.astype(int).tolist(),
                        'static_blocks': {name: matrix.shape[1] for name, matrix in space.static.items()}}
    (output / 'run_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')

    for split_id, ((train, test), identity) in enumerate(zip(splits, identities)):
        started = time.time()
        assert not set(space.groups[train]) & set(space.groups[test])
        inner = list(GroupKFold(n_splits=3, shuffle=True, random_state=SEED + 100 + split_id)
                     .split(train, space.y[train], space.groups[train]))
        search = RandomizedSearchCV(
            make_targeted_pipeline(space, SEED + split_id),
            targeted_search_space(n_iter=args.n_iter, seed=SEED + 1000 + split_id),
            n_iter=args.n_iter,
            scoring={'mse': 'neg_mean_squared_error', 'mae': 'neg_mean_absolute_error', 'r2': 'r2'},
            refit='mse', cv=inner, random_state=SEED + 1000 + split_id,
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

        selected = diverse_top_candidates(search, args.ensemble_top)
        components, oof_predictions = [], []
        for component_id, (candidate_index, params) in enumerate(selected):
            pipeline = clone(search.estimator).set_params(**params)
            oof = cross_val_predict(pipeline, rows[train], space.y[train], cv=inner, n_jobs=1)
            pipeline.fit(rows[train], space.y[train])
            components.append({
                'component': component_id, 'candidate_index': candidate_index,
                'params': params, 'algorithm': params['model__config']['algorithm'],
                'blocks': list(params['select__blocks']), 'sl': params['select__sl'], 'nsc': params['select__nsc'],
                'pipeline': pipeline, 'selected_features': pipeline.named_steps['select'].selected_features_,
                'test_prediction': pipeline.predict(rows[test]), 'train_prediction': pipeline.predict(rows[train]),
            })
            oof_predictions.append(oof)

        baseline_oof = np.empty(len(train), dtype=float)
        for inner_train, inner_valid in inner:
            baseline_oof[inner_valid] = float(space.y[train[inner_train]].mean())
        train_mean = float(space.y[train].mean())
        components.append({
            'component': len(components), 'candidate_index': -1, 'params': {}, 'algorithm': 'TrainMean',
            'blocks': [], 'sl': None, 'nsc': None, 'selected_features': [],
            'test_prediction': np.full(len(test), train_mean),
            'train_prediction': np.full(len(train), train_mean),
        })
        oof_predictions.append(baseline_oof)
        weights, blended_inner_mse = simplex_weights(space.y[train], oof_predictions)
        single_inner_mse = [float(np.mean((space.y[train] - prediction) ** 2)) for prediction in oof_predictions]
        best_single = int(np.argmin(single_inner_mse))
        if blended_inner_mse > single_inner_mse[best_single] * (1.0 - args.min_ensemble_improvement):
            weights = np.zeros(len(components))
            weights[best_single] = 1.0
            blended_inner_mse = single_inner_mse[best_single]
        prediction = np.column_stack([component['test_prediction'] for component in components]) @ weights
        train_prediction = np.column_stack([component['train_prediction'] for component in components]) @ weights
        record = {
            'split': split_id, **identity, 'n_train': len(train), 'n_test': len(test),
            'train_r2': float(r2_score(space.y[train], train_prediction)),
            'ensemble_used': bool(np.count_nonzero(weights > 1e-8) > 1),
            'train_mean_weight': float(weights[-1]), 'n_components': len(components),
            'inner_mse': blended_inner_mse, 'elapsed_seconds': time.time() - started,
            **metrics(space.y[test], prediction),
        }
        metric_rows.append(record)
        partition_rows.append({
            'split': split_id, **identity, 'test_indices': ','.join(map(str, test)),
            'source_rows': ','.join(map(str, space.records.source_row.to_numpy()[test])),
        })
        for row_index, source_row, group, observed, predicted in zip(
                test, space.records.source_row.to_numpy()[test], space.groups[test], space.y[test], prediction):
            prediction_rows.append({'split': split_id, 'row_index': int(row_index), 'source_row': int(source_row),
                                    'canonical_smiles': group, 'observed': float(observed), 'predicted': float(predicted)})
        for component, weight, single_mse in zip(components, weights, single_inner_mse):
            component_id = component['component']
            for row_index, observed, predicted in zip(test, space.y[test], component['test_prediction']):
                component_rows.append({'split': split_id, 'component': component_id,
                                       'algorithm': component['algorithm'], 'weight': float(weight),
                                       'row_index': int(row_index), 'observed': float(observed),
                                       'predicted': float(predicted)})
            oof = oof_predictions[component_id]
            for row_index, observed, predicted in zip(train, space.y[train], oof):
                inner_oof_rows.append({'split': split_id, 'component': component_id,
                                       'algorithm': component['algorithm'], 'row_index': int(row_index),
                                       'observed': float(observed), 'predicted': float(predicted)})
        config_rows.append({
            'outer': record, 'split': split_id,
            'random_search_seed': SEED + 1000 + split_id, 'model_seed': SEED + split_id,
            'best_random_search_mse': float(-search.best_score_),
            'components': [{key: value for key, value in component.items()
                            if key not in {'pipeline', 'test_prediction', 'train_prediction'}}
                           | {'weight': float(weight), 'single_inner_oof_mse': single_mse}
                           for component, weight, single_mse in zip(components, weights, single_inner_mse)],
            'blended_inner_oof_mse': blended_inner_mse,
        })
        save_state(output, metric_rows, prediction_rows, config_rows,
                   candidate_rows, partition_rows, component_rows)
        pd.DataFrame(inner_oof_rows).to_csv(output / 'ensemble_inner_oof.csv', index=False)
        chosen = [f"{component['algorithm']}({weight:.2f})"
                  for component, weight in zip(components, weights) if weight > 1e-8]
        print(f"gap split={split_id} R2={record['r2']:.4f} MAE={record['mae']:.5g} "
              f"mean_weight={record['train_mean_weight']:.3f} time={record['elapsed_seconds']:.1f}s "
              f"selected={' + '.join(chosen)}", flush=True)

    manifest['completed'] = True
    (output / 'run_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(f'Completed. Results: {output}', flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--n-iter', type=int, default=80)
    parser.add_argument('--outer-repeats', type=int, default=3)
    parser.add_argument('--ensemble-top', type=int, choices=[1, 2, 3], default=3)
    parser.add_argument('--min-ensemble-improvement', type=float, default=0.005)
    parser.add_argument('--max-outer-splits', type=int, default=None)
    parser.add_argument('--output', default='optedcode/results/gap_targeted_optimized')
    parser.add_argument('--overwrite', action='store_true')
    return parser.parse_args()


if __name__ == '__main__':
    run(parse_args())
