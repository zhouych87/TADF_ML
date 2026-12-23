"""Optimize both targets with 10 fixed random 80/20 train-test splits.

All representation, OPT3D, feature, model and ensemble choices are made inside
each outer training partition. The 20% test partition is used only once for
final evaluation. Repeated test membership across splits is expected and is not
independent external validation.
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
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, RandomizedSearchCV, cross_val_predict

from data_registry import ROOT
from optimize import json_default, metrics, diverse_top_candidates, simplex_weights, save_state
from raw_model_data import RawFeatureSpace, make_raw_pipeline, raw_search_space, NSC_VALUES
from targeted_gap_data import TargetedFeatureSpace, targeted_search_space, NEW_BLOCKS
from random10_stable_models import make_stable_targeted_pipeline, HUBER_MAX_ITER
from generate_opt3d import SL_VALUES

SEED = 20261206
GENERATED = ROOT / 'optedcode' / 'generated' / 'opt3d_curated'
N_SPLITS = 10
TEST_SIZE = 0.20
TARGET_SPECS = {
    'emission': {'file': 'wlem_clean.csv', 'smiles': 'Chromophore', 'value': 'em', 'unit': 'nm'},
    'gap': {'file': 'EST_clean.csv', 'smiles': 'SMILES', 'value': 'Est', 'unit': 'eV'},
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_feature_space(target):
    if target == 'emission':
        return RawFeatureSpace(target, generated_dir=GENERATED)
    if target == 'gap':
        return TargetedFeatureSpace(target, generated_dir=GENERATED)
    raise ValueError(target)


def random_train_test_splits(space, n_splits=N_SPLITS, test_size=TEST_SIZE, seed=SEED):
    """Fixed molecule-grouped random splits; unique input rows make groups equivalent to rows."""
    rows = np.arange(len(space.y))
    splitter = GroupShuffleSplit(n_splits=n_splits, test_size=test_size, random_state=seed)
    return [(np.sort(train), np.sort(test))
            for train, test in splitter.split(rows, space.y, space.groups)]


def parse_indices(value):
    return np.asarray(list(map(int, str(value).split(','))), dtype=int)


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
    assert generation['descriptor_sha256'] == sha256(GENERATED / 'descriptors.npy')
    assert generation['record_map_sha256'] == sha256(GENERATED / 'raw_record_map.csv')
    for target in args.targets:
        spec = TARGET_SPECS[target]
        source = ROOT / 'data' / spec['file']
        assert generation['source_hashes'][f'data/{spec["file"]}'] == sha256(source)

    iteration_counts = {'emission': args.emission_iter, 'gap': args.gap_iter}
    metric_rows, prediction_rows, config_rows = [], [], []
    candidate_rows, partition_rows, component_rows, inner_oof_rows = [], [], [], []
    code_names = [
        'optimize.py', 'optimize_random10.py', 'random10_stable_models.py', 'raw_model_data.py', 'targeted_gap_data.py',
        'model_zoo.py', 'opt3d_core.py', 'generate_opt3d.py', 'generate_curated_opt3d.py',
        'complete_curated_fallback.py', 'repair_smiles.py', 'deduplicate_by_molecule.py',
    ]
    manifest = {
        'seed': SEED,
        'targets': args.targets,
        'dataset': 'Unique canonical molecules; minimum emission and maximum gap within duplicate groups.',
        'generated_dir': str(GENERATED.relative_to(ROOT)),
        'outer': {
            'n_splits': N_SPLITS, 'test_size': TEST_SIZE, 'train_size': 1.0 - TEST_SIZE,
            'splitter': 'GroupShuffleSplit', 'grouping': 'canonical_smiles', 'random_state': SEED,
            'split_selection': 'All fixed splits evaluated; no best-split selection.',
            'test_overlap': 'Allowed across random splits; repeated predictions are not independent.',
        },
        'inner': {
            'folds': 3, 'grouping': 'canonical_smiles', 'splitter': 'shuffled GroupKFold',
            'random_configurations': iteration_counts,
            'candidate_design': {
                'emission': 'Equal static/OPT3D budgets plus fixed original-protocol anchors.',
                'gap': 'Equal static/OPT3D budgets; regularized/robust models, extra 2D blocks and TrainMean.',
            },
            'selection_metric': 'mean squared error',
        },
        'ensemble': {
            'max_distinct_data_driven_algorithms': args.ensemble_top,
            'minimum_inner_mse_improvement': args.min_ensemble_improvement,
            'weights': 'Nonnegative simplex fitted to inner OOF predictions only.',
            'training_mean_component': 'Gap only; inner-fold training means for OOF and outer-training mean for test.',
        },
        'target_search': {
            'emission': 'RawFeatureSpace + original model zoo',
            'gap': ('TargetedFeatureSpace + regularized/robust second-round model zoo; '
                    'PLS components capped by training-matrix rank and Huber max_iter increased for numerical stability.'),
        },
        'new_gap_representations': NEW_BLOCKS,
        'numerical_stability': {'pls_components': 'Minimum of requested, feature count, sample count - 1 and training-matrix rank.',
                                'huber_max_iter': HUBER_MAX_ITER,
                                'reason': 'Rank-deficient PLS candidate failed; no outer-test-driven model selection.'},
        'sl_values': SL_VALUES, 'nsc_values': NSC_VALUES,
        'max_splits_per_target': args.max_splits,
        'partial_evaluation': args.max_splits is not None,
        'completed': False,
        'python': sys.version, 'platform': platform.platform(),
        'numpy': np.__version__, 'pandas': pd.__version__,
        'scikit_learn': sklearn.__version__, 'xgboost': xgboost.__version__,
        'generation_manifest': generation,
        'code_hashes': {name: sha256(ROOT / 'optedcode' / name) for name in code_names},
        'boundary': ('Random molecule-level 80/20 evaluation after model development on the same datasets; '
                     'not scaffold-separated or independent external validation.'),
    }
    (output / 'run_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')

    for target in args.targets:
        started_target = time.time()
        space = make_feature_space(target)
        rows = np.arange(len(space.y))
        assert len(rows) == len(set(space.groups)) == generation['target_records'][target]
        splits = random_train_test_splits(space)
        if args.max_splits is not None:
            if args.max_splits < 1 or args.max_splits > N_SPLITS:
                raise ValueError('--max-splits must be between 1 and 10')
            splits = splits[:args.max_splits]
        spec = TARGET_SPECS[target]
        curated = pd.read_csv(ROOT / 'data' / spec['file'])
        assert len(curated) == len(space.y)
        manifest.setdefault('data', {})[target] = {
            'records': len(rows), 'unique_molecules': len(set(space.groups)),
            'source_file': f'data/{spec["file"]}', 'source_sha256': sha256(ROOT / 'data' / spec['file']),
            'raw_indices': space.records.raw_index.astype(int).tolist(),
            'source_rows': space.records.source_row.astype(int).tolist(),
            'static_blocks': {name: matrix.shape[1] for name, matrix in space.static.items()},
            'expected_train_test_counts': sorted(set(
                (len(train), len(test)) for train, test in random_train_test_splits(space))),
        }
        (output / 'run_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
        n_iter = iteration_counts[target]

        for split_id, (train, test) in enumerate(splits):
            started = time.time()
            assert not set(train) & set(test)
            assert not set(space.groups[train]) & set(space.groups[test])
            inner = list(GroupKFold(n_splits=3, shuffle=True, random_state=SEED + 100 + split_id)
                         .split(train, space.y[train], space.groups[train]))
            if target == 'emission':
                estimator = make_raw_pipeline(space, SEED + split_id)
                distributions = raw_search_space(n_iter=n_iter, seed=SEED + 1000 + split_id)
            else:
                estimator = make_stable_targeted_pipeline(space, SEED + split_id)
                distributions = targeted_search_space(n_iter=n_iter, seed=SEED + 1000 + split_id)
            search = RandomizedSearchCV(
                estimator, distributions, n_iter=n_iter,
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
                    'blocks': list(params['select__blocks']), 'sl': params['select__sl'],
                    'nsc': params['select__nsc'], 'pipeline': pipeline,
                    'selected_features': pipeline.named_steps['select'].selected_features_,
                    'test_prediction': pipeline.predict(rows[test]),
                    'train_prediction': pipeline.predict(rows[train]),
                })
                oof_predictions.append(oof)

            if target == 'gap':
                baseline_oof = np.empty(len(train), dtype=float)
                for inner_train, inner_valid in inner:
                    baseline_oof[inner_valid] = float(space.y[train[inner_train]].mean())
                train_mean = float(space.y[train].mean())
                components.append({
                    'component': len(components), 'candidate_index': -1, 'params': {},
                    'algorithm': 'TrainMean', 'blocks': [], 'sl': None, 'nsc': None,
                    'selected_features': [], 'test_prediction': np.full(len(test), train_mean),
                    'train_prediction': np.full(len(train), train_mean),
                })
                oof_predictions.append(baseline_oof)

            weights, blended_inner_mse = simplex_weights(space.y[train], oof_predictions)
            single_inner_mse = [float(np.mean((space.y[train] - prediction) ** 2))
                                for prediction in oof_predictions]
            best_single = int(np.argmin(single_inner_mse))
            if blended_inner_mse > single_inner_mse[best_single] * (1.0 - args.min_ensemble_improvement):
                weights = np.zeros(len(components))
                weights[best_single] = 1.0
                blended_inner_mse = single_inner_mse[best_single]
            prediction = np.column_stack([component['test_prediction'] for component in components]) @ weights
            train_prediction = np.column_stack([component['train_prediction'] for component in components]) @ weights
            record = {
                'target': target, 'split': split_id, 'split_number': split_id + 1,
                'n_train': len(train), 'n_test': len(test),
                'n_train_molecules': len(set(space.groups[train])),
                'n_test_molecules': len(set(space.groups[test])),
                'train_r2': float(r2_score(space.y[train], train_prediction)),
                'ensemble_used': bool(np.count_nonzero(weights > 1e-8) > 1),
                'n_components': len(components), 'inner_mse': blended_inner_mse,
                'elapsed_seconds': time.time() - started, **metrics(space.y[test], prediction),
            }
            if target == 'gap':
                record['train_mean_weight'] = float(weights[-1])
            metric_rows.append(record)
            partition_rows.append({
                'target': target, 'split': split_id, 'split_number': split_id + 1,
                'train_indices': ','.join(map(str, train)), 'test_indices': ','.join(map(str, test)),
                'raw_indices': ','.join(map(str, space.records.raw_index.to_numpy()[test])),
                'source_rows': ','.join(map(str, space.records.source_row.to_numpy()[test])),
            })
            for row_index, raw_index, source_row, group, observed, predicted in zip(
                    test, space.records.raw_index.to_numpy()[test], space.records.source_row.to_numpy()[test],
                    space.groups[test], space.y[test], prediction):
                prediction_rows.append({
                    'target': target, 'split': split_id, 'split_number': split_id + 1,
                    'row_index': int(row_index), 'raw_index': int(raw_index), 'source_row': int(source_row),
                    'canonical_smiles': group, 'observed': float(observed), 'predicted': float(predicted),
                })
            for component, weight, single_mse in zip(components, weights, single_inner_mse):
                component_id = component['component']
                for row_index, observed, predicted in zip(test, space.y[test], component['test_prediction']):
                    component_rows.append({
                        'target': target, 'split': split_id, 'component': component_id,
                        'algorithm': component['algorithm'], 'weight': float(weight),
                        'row_index': int(row_index), 'observed': float(observed), 'predicted': float(predicted),
                    })
                oof = oof_predictions[component_id]
                for row_index, observed, predicted in zip(train, space.y[train], oof):
                    inner_oof_rows.append({
                        'target': target, 'split': split_id, 'component': component_id,
                        'algorithm': component['algorithm'], 'row_index': int(row_index),
                        'observed': float(observed), 'predicted': float(predicted),
                    })
            config_rows.append({
                'outer': record, 'target': target, 'split': split_id,
                'random_search_seed': SEED + 1000 + split_id, 'model_seed': SEED + split_id,
                'best_random_search_mse': float(-search.best_score_),
                'components': [
                    {key: value for key, value in component.items()
                     if key not in {'pipeline', 'test_prediction', 'train_prediction'}}
                    | {'weight': float(weight), 'single_inner_oof_mse': single_mse}
                    for component, weight, single_mse in zip(components, weights, single_inner_mse)
                ],
                'blended_inner_oof_mse': blended_inner_mse,
            })
            save_state(output, metric_rows, prediction_rows, config_rows,
                       candidate_rows, partition_rows, component_rows)
            pd.DataFrame(inner_oof_rows).to_csv(output / 'ensemble_inner_oof.csv', index=False)
            chosen = [
                f"{component['algorithm']}({weight:.2f};{','.join(component['blocks'])};"
                f"sl={component['sl']};nsc={component['nsc']};k={component['params'].get('select__k')})"
                for component, weight in zip(components, weights) if weight > 1e-8
            ]
            print(f"{target} split={split_id + 1}/10 train={len(train)} test={len(test)} "
                  f"R2={record['r2']:.4f} MAE={record['mae']:.5g} time={record['elapsed_seconds']:.1f}s "
                  f"selected={' + '.join(chosen)}", flush=True)
        print(f'{target} completed in {time.time() - started_target:.1f}s', flush=True)

    manifest['completed'] = True
    (output / 'run_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(f'Completed. Results: {output}', flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--targets', nargs='+', choices=['emission', 'gap'], default=['emission', 'gap'])
    parser.add_argument('--emission-iter', type=int, default=60)
    parser.add_argument('--gap-iter', type=int, default=80)
    parser.add_argument('--ensemble-top', type=int, choices=[1, 2, 3], default=3)
    parser.add_argument('--min-ensemble-improvement', type=float, default=0.005)
    parser.add_argument('--max-splits', type=int, default=None, help='Diagnostic partial runs only.')
    parser.add_argument('--output', default='optedcode/results/random10_optimized')
    parser.add_argument('--overwrite', action='store_true')
    return parser.parse_args()


if __name__ == '__main__':
    run(parse_args())
