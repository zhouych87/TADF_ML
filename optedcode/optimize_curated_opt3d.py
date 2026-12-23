"""Nested optimization for repaired, regenerated and molecule-deduplicated data."""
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
from optimize import SEED, json_default, metrics, diverse_top_candidates, simplex_weights, save_state
from optimize_raw_opt3d import grouped_splits
from raw_model_data import RawFeatureSpace, make_raw_pipeline, raw_search_space, NSC_VALUES
from generate_opt3d import SL_VALUES

GENERATED = ROOT / 'optedcode' / 'generated' / 'opt3d_curated'


def run(args):
    output = Path(args.output)
    if not output.is_absolute():
        output = ROOT / output
    output.mkdir(parents=True, exist_ok=True)
    generated_outputs = list(output.glob('*.csv')) + list(output.glob('*.jsonl'))
    if generated_outputs and not args.overwrite:
        raise FileExistsError(f'Output contains results; use a new directory or --overwrite: {output}')
    generation = json.loads((GENERATED / 'generation_manifest.json').read_text(encoding='utf-8'))
    assert generation['completed']
    assert generation['regenerated_repaired_molecules'] == 15
    assert generation['target_records'] == {'emission': 192, 'gap': 184}
    assert generation['descriptor_sha256'] == hashlib.sha256((GENERATED / 'descriptors.npy').read_bytes()).hexdigest()
    assert generation['record_map_sha256'] == hashlib.sha256((GENERATED / 'raw_record_map.csv').read_bytes()).hexdigest()

    metric_rows, prediction_rows, config_rows = [], [], []
    candidate_rows, partition_rows, component_rows = [], [], []
    manifest = {
        'seed': SEED,
        'dataset': ('repaired SMILES; all 15 repaired molecules freshly regenerated; '
                    'one row per canonical molecule; minimum emission and maximum gap targets'),
        'generated_dir': str(GENERATED.relative_to(ROOT)),
        'outer': {'folds': 5, 'repeats': args.outer_repeats, 'grouping': 'canonical_smiles',
                  'splitter': 'shuffled GroupKFold; one unique molecule per row'},
        'inner': {'folds': 3, 'grouping': 'canonical_smiles', 'random_configurations': args.n_iter,
                  'candidate_design': 'equal static/OPT3D budgets plus predeclared original-protocol anchors',
                  'selection_metric': 'mean squared error'},
        'ensemble': {'max_distinct_algorithms': args.ensemble_top,
                     'minimum_inner_mse_improvement': args.min_ensemble_improvement,
                     'weights': 'nonnegative, sum to one, fitted to grouped inner OOF predictions',
                     'solver': 'exact finite-support enumeration of the simplex-constrained quadratic'},
        'targets': args.targets, 'sl_values': SL_VALUES, 'nsc_values': NSC_VALUES,
        'max_outer_splits_per_target': args.max_outer_splits,
        'partial_evaluation': args.max_outer_splits is not None, 'completed': False,
        'python': sys.version, 'platform': platform.platform(), 'numpy': np.__version__,
        'pandas': pd.__version__, 'scikit_learn': sklearn.__version__, 'xgboost': xgboost.__version__,
        'generation_manifest': generation,
        'code_hashes': {name: hashlib.sha256((ROOT / 'optedcode' / name).read_bytes()).hexdigest()
                        for name in ['optimize.py', 'optimize_raw_opt3d.py', 'optimize_curated_opt3d.py',
                                     'raw_model_data.py', 'model_zoo.py', 'opt3d_core.py', 'generate_opt3d.py',
                                     'generate_curated_opt3d.py', 'complete_curated_fallback.py',
                                     'repair_smiles.py', 'deduplicate_by_molecule.py']},
        'boundary': ('Molecule-grouped random CV on unique canonical molecules is not scaffold-separated '
                     'or independent external validation; no fold may be cherry-picked.'),
    }
    (output / 'run_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')

    for target in args.targets:
        space = RawFeatureSpace(target, generated_dir=GENERATED)
        rows = np.arange(len(space.y))
        splits, identities = grouped_splits(space, args.outer_repeats)
        if args.max_outer_splits is not None:
            splits = splits[:args.max_outer_splits]
            identities = identities[:args.max_outer_splits]
        assert len(space.y) == len(set(space.groups))
        assert len(space.y) == generation['target_records'][target]
        manifest.setdefault('data', {})[target] = {
            'records': len(rows), 'unique_molecules': len(set(space.groups)),
            'excluded_curated_records': int((pd.read_csv(GENERATED / 'raw_record_map.csv')
                                             .query('target == @target').generation_success == False).sum()),
            'raw_indices': space.records.raw_index.astype(int).tolist(),
            'source_rows': space.records.source_row.astype(int).tolist(),
            'rdkit_features': space.static['RDKit'].shape[1],
        }
        (output / 'run_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')

        for split_id, ((train, test), identity) in enumerate(zip(splits, identities)):
            started = time.time()
            assert not set(space.groups[train]) & set(space.groups[test])
            inner = list(GroupKFold(n_splits=3, shuffle=True, random_state=SEED + 100 + split_id)
                         .split(train, space.y[train], space.groups[train]))
            search = RandomizedSearchCV(
                make_raw_pipeline(space, SEED + split_id),
                raw_search_space(n_iter=args.n_iter, seed=SEED + 1000 + split_id), n_iter=args.n_iter,
                scoring={'mse': 'neg_mean_squared_error', 'mae': 'neg_mean_absolute_error', 'r2': 'r2'},
                refit='mse', cv=inner, random_state=SEED + 1000 + split_id,
                n_jobs=1, error_score='raise', return_train_score=False,
            )
            search.fit(rows[train], space.y[train])
            for index, params in enumerate(search.cv_results_['params']):
                candidate_rows.append({
                    'target': target, 'split': split_id, 'candidate': index,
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
                    'blocks': list(params['select__blocks']),
                    'sl': params['select__sl'], 'nsc': params['select__nsc'],
                    'pipeline': pipeline,
                    'selected_features': pipeline.named_steps['select'].selected_features_,
                    'test_prediction': pipeline.predict(rows[test]),
                    'train_prediction': pipeline.predict(rows[train]),
                })
                oof_predictions.append(oof)
            weights, blended_inner_mse = simplex_weights(space.y[train], oof_predictions)
            single_inner_mse = [float(np.mean((space.y[train] - prediction) ** 2)) for prediction in oof_predictions]
            best_single = int(np.argmin(single_inner_mse))
            if blended_inner_mse > single_inner_mse[best_single] * (1.0 - args.min_ensemble_improvement):
                weights = np.zeros(len(components))
                weights[best_single] = 1.0
                blended_inner_mse = single_inner_mse[best_single]
            prediction = np.column_stack([c['test_prediction'] for c in components]) @ weights
            train_prediction = np.column_stack([c['train_prediction'] for c in components]) @ weights
            record = {
                'target': target, 'split': split_id, **identity,
                'n_train': len(train), 'n_test': len(test),
                'n_train_molecules': len(set(space.groups[train])),
                'n_test_molecules': len(set(space.groups[test])),
                'train_r2': float(r2_score(space.y[train], train_prediction)),
                'ensemble_used': bool(np.count_nonzero(weights > 1e-8) > 1),
                'n_components': len(components), 'inner_mse': blended_inner_mse,
                'elapsed_seconds': time.time() - started, **metrics(space.y[test], prediction),
            }
            metric_rows.append(record)
            partition_rows.append({
                'target': target, 'split': split_id, **identity,
                'test_indices': ','.join(map(str, test)),
                'raw_indices': ','.join(map(str, space.records.raw_index.to_numpy()[test])),
                'source_rows': ','.join(map(str, space.records.source_row.to_numpy()[test])),
            })
            for row_index, raw_index, source_row, group, observed, predicted in zip(
                    test, space.records.raw_index.to_numpy()[test], space.records.source_row.to_numpy()[test],
                    space.groups[test], space.y[test], prediction):
                prediction_rows.append({'target': target, 'split': split_id, 'row_index': int(row_index),
                                        'raw_index': int(raw_index), 'source_row': int(source_row),
                                        'canonical_smiles': group,
                                        'observed': float(observed), 'predicted': float(predicted)})
            for component, weight, single_mse in zip(components, weights, single_inner_mse):
                for row_index, observed, predicted in zip(test, space.y[test], component['test_prediction']):
                    component_rows.append({'target': target, 'split': split_id,
                                           'component': component['component'], 'algorithm': component['algorithm'],
                                           'weight': float(weight), 'row_index': int(row_index),
                                           'observed': float(observed), 'predicted': float(predicted)})
            config_rows.append({
                'outer': record, 'target': target, 'split': split_id,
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
            chosen = [f"{c['algorithm']}({weight:.2f};{','.join(c['blocks'])};"
                      f"sl={c['sl']};nsc={c['nsc']};k={c['params']['select__k']})"
                      for c, weight in zip(components, weights) if weight > 1e-8]
            print(f"{target} split={split_id} R2={record['r2']:.4f} MAE={record['mae']:.5g} "
                  f"time={record['elapsed_seconds']:.1f}s selected={' + '.join(chosen)}", flush=True)

    manifest['completed'] = True
    (output / 'run_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(f'Completed. Results: {output}', flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--targets', nargs='+', choices=['emission', 'gap'], default=['emission', 'gap'])
    parser.add_argument('--n-iter', type=int, default=60)
    parser.add_argument('--outer-repeats', type=int, default=3)
    parser.add_argument('--ensemble-top', type=int, choices=[1, 2, 3], default=3)
    parser.add_argument('--min-ensemble-improvement', type=float, default=0.005)
    parser.add_argument('--max-outer-splits', type=int, default=None)
    parser.add_argument('--output', default='optedcode/results/curated_opt3d_optimized')
    parser.add_argument('--overwrite', action='store_true')
    return parser.parse_args()


if __name__ == '__main__':
    run(parse_args())
