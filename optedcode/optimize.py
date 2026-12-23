"""Nested optimization of representation, descriptors, algorithms and blending.

The outer test fold is never used for representation selection, feature selection,
hyperparameter search, ensemble-weight estimation or early stopping. Candidate
matrices are precomputed and retain the upstream-selection limitations documented
in README.md.
"""
from pathlib import Path
import argparse
import json
import platform
import sys
import time
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.base import clone
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import RepeatedKFold, KFold, RandomizedSearchCV, cross_val_predict

from data_registry import ROOT, load_target, combine_blocks
from model_zoo import make_pipeline, search_space

SEED = 20261204


def json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, tuple):
        return list(value)
    raise TypeError(type(value))


def metrics(y, prediction):
    return {
        'r2': float(r2_score(y, prediction)),
        'mae': float(mean_absolute_error(y, prediction)),
        'rmse': float(np.sqrt(mean_squared_error(y, prediction))),
    }


def diverse_top_candidates(search, count):
    ranked = np.argsort(search.cv_results_['rank_test_mse'], kind='stable')
    selected = []
    algorithms = set()
    for index in ranked:
        params = search.cv_results_['params'][index]
        algorithm = params['model__config']['algorithm']
        if algorithm in algorithms:
            continue
        selected.append((int(index), params))
        algorithms.add(algorithm)
        if len(selected) == count:
            break
    return selected


def simplex_weights(y, predictions):
    """Global nonnegative least-squares blend on the simplex using inner OOF only.

    There are at most three components, so enumerate every possible nonzero
    support and solve its equality-constrained quadratic analytically. This
    avoids SLSQP line-search failures on collinear or ill-conditioned predictions.
    """
    matrix = np.column_stack(predictions)
    count = matrix.shape[1]
    if count == 1:
        return np.ones(1), float(np.mean((y - matrix[:, 0]) ** 2))
    best_weights = None
    best_mse = float('inf')
    for mask in range(1, 1 << count):
        support = [index for index in range(count) if mask & (1 << index)]
        design = matrix[:, support]
        gram = design.T @ design
        cross = design.T @ y
        kkt = np.block([[gram, np.ones((len(support), 1))],
                        [np.ones((1, len(support))), np.zeros((1, 1))]])
        rhs = np.concatenate([cross, [1.0]])
        solution = np.linalg.lstsq(kkt, rhs, rcond=None)[0][:-1]
        if not np.isfinite(solution).all() or solution.min() < -1e-9:
            continue
        weights = np.zeros(count)
        weights[support] = np.clip(solution, 0, 1)
        weights /= weights.sum()
        mse = float(np.mean((y - matrix @ weights) ** 2))
        if mse < best_mse:
            best_weights, best_mse = weights, mse
    if best_weights is None:
        single_mse = [float(np.mean((y - matrix[:, index]) ** 2)) for index in range(count)]
        best = int(np.argmin(single_mse))
        best_weights = np.zeros(count)
        best_weights[best] = 1.0
        best_mse = single_mse[best]
    return best_weights, best_mse


def save_state(output, metric_rows, prediction_rows, config_rows, candidate_rows, partition_rows, component_rows):
    pd.DataFrame(metric_rows).to_csv(output / 'outer_metrics.csv', index=False)
    pd.DataFrame(prediction_rows).to_csv(output / 'outer_predictions.csv', index=False)
    (output / 'selected_configurations.jsonl').write_text(
        '\n'.join(json.dumps(row, default=json_default) for row in config_rows), encoding='utf-8')
    pd.DataFrame(candidate_rows).to_csv(output / 'inner_candidate_scores.csv', index=False)
    pd.DataFrame(partition_rows).to_csv(output / 'outer_test_partitions.csv', index=False)
    pd.DataFrame(component_rows).to_csv(output / 'component_outer_predictions.csv', index=False)


def run(args):
    output = Path(args.output)
    if not output.is_absolute():
        output = ROOT / output
    output.mkdir(parents=True, exist_ok=True)
    generated = list(output.glob('*.csv')) + list(output.glob('*.jsonl'))
    if generated and not args.overwrite:
        raise FileExistsError(f'Output contains results; use a new directory or --overwrite: {output}')

    metric_rows, prediction_rows, config_rows = [], [], []
    candidate_rows, partition_rows, component_rows = [], [], []
    manifest = {
        'seed': SEED,
        'outer': {'folds': 5, 'repeats': args.outer_repeats},
        'inner': {'folds': 3, 'shuffle': True, 'random_configurations': args.n_iter,
                  'selection_metric': 'mean squared error'},
        'ensemble': {'max_distinct_algorithms': args.ensemble_top,
                     'minimum_inner_mse_improvement': args.min_ensemble_improvement,
                     'weights': 'nonnegative, sum to one, fitted to inner OOF predictions'},
        'targets': args.targets,
        'max_outer_splits_per_target': args.max_outer_splits,
        'partial_evaluation': args.max_outer_splits is not None,
        'completed': False,
        'python': sys.version,
        'platform': platform.platform(),
        'numpy': np.__version__, 'pandas': pd.__version__,
        'scikit_learn': sklearn.__version__, 'xgboost': xgboost.__version__,
        'boundary': 'Conditional on supplied precomputed/pre-cleaned matrices; no structure-grouped or external validation.',
    }
    (output / 'run_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')

    for target in args.targets:
        matrices, y, duplicates = load_target(target)
        X, feature_names, block_slices = combine_blocks(matrices, [matrix.name for matrix in matrices])
        manifest.setdefault('matrix_hashes', {})[target] = {matrix.name: matrix.sha256 for matrix in matrices}
        manifest.setdefault('exact_duplicates_excluded', {})[target] = duplicates
        manifest.setdefault('candidate_blocks', {})[target] = {
            matrix.name: {'family': matrix.family, 'features': matrix.X.shape[1], **matrix.metadata}
            for matrix in matrices
        }
        (output / 'run_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
        outer = RepeatedKFold(n_splits=5, n_repeats=args.outer_repeats, random_state=SEED)
        splits = list(outer.split(X, y))
        if args.max_outer_splits is not None:
            splits = splits[:args.max_outer_splits]
        for split_id, (train, test) in enumerate(splits):
            started = time.time()
            assert not set(train) & set(test)
            inner = KFold(3, shuffle=True, random_state=SEED + split_id)
            search = RandomizedSearchCV(
                make_pipeline(block_slices, SEED + split_id), search_space(matrices),
                n_iter=args.n_iter,
                scoring={'mse': 'neg_mean_squared_error', 'mae': 'neg_mean_absolute_error', 'r2': 'r2'},
                refit='mse', cv=inner, random_state=SEED + 1000 + split_id,
                n_jobs=1, error_score='raise', return_train_score=False,
            )
            search.fit(X[train], y[train])
            for index, params in enumerate(search.cv_results_['params']):
                candidate_rows.append({
                    'target': target, 'split': split_id,
                    'candidate': index, 'rank_mse': int(search.cv_results_['rank_test_mse'][index]),
                    'inner_mse': float(-search.cv_results_['mean_test_mse'][index]),
                    'inner_mae': float(-search.cv_results_['mean_test_mae'][index]),
                    'inner_r2': float(search.cv_results_['mean_test_r2'][index]),
                    'params_json': json.dumps(params, default=json_default),
                })

            selected = diverse_top_candidates(search, args.ensemble_top)
            components = []
            oof_predictions = []
            for component_id, (candidate_index, params) in enumerate(selected):
                pipeline = clone(search.estimator).set_params(**params)
                oof = cross_val_predict(pipeline, X[train], y[train], cv=inner, n_jobs=1)
                pipeline.fit(X[train], y[train])
                selected_indices = pipeline.named_steps['select'].selected_
                components.append({
                    'component': component_id,
                    'candidate_index': candidate_index,
                    'params': params,
                    'algorithm': params['model__config']['algorithm'],
                    'blocks': list(params['select__blocks']),
                    'pipeline': pipeline,
                    'selected_indices': selected_indices.tolist(),
                    'selected_features': [feature_names[index] for index in selected_indices],
                    'test_prediction': pipeline.predict(X[test]),
                    'train_prediction': pipeline.predict(X[train]),
                })
                oof_predictions.append(oof)

            weights, blended_inner_mse = simplex_weights(y[train], oof_predictions)
            single_inner_mse = [float(np.mean((y[train] - prediction) ** 2)) for prediction in oof_predictions]
            best_single = int(np.argmin(single_inner_mse))
            if blended_inner_mse > single_inner_mse[best_single] * (1.0 - args.min_ensemble_improvement):
                weights = np.zeros(len(components))
                weights[best_single] = 1.0
                blended_inner_mse = single_inner_mse[best_single]
            test_matrix = np.column_stack([component['test_prediction'] for component in components])
            train_matrix = np.column_stack([component['train_prediction'] for component in components])
            prediction = test_matrix @ weights
            train_prediction = train_matrix @ weights
            record = {
                'target': target, 'split': split_id, 'repeat': split_id // 5 + 1,
                'fold': split_id % 5 + 1, 'n_train': len(train), 'n_test': len(test),
                'train_r2': float(r2_score(y[train], train_prediction)),
                'ensemble_used': bool(np.count_nonzero(weights > 1e-8) > 1),
                'n_components': len(components), 'inner_mse': blended_inner_mse,
                'elapsed_seconds': time.time() - started,
                **metrics(y[test], prediction),
            }
            metric_rows.append(record)
            partition_rows.append({
                'target': target, 'split': split_id, 'repeat': split_id // 5 + 1,
                'fold': split_id % 5 + 1, 'test_indices': ','.join(map(str, test)),
            })
            for row_index, observed, predicted in zip(test, y[test], prediction):
                prediction_rows.append({
                    'target': target, 'split': split_id, 'row_index': int(row_index),
                    'observed': float(observed), 'predicted': float(predicted),
                })
            for component, weight, single_mse in zip(components, weights, single_inner_mse):
                for row_index, observed, predicted in zip(test, y[test], component['test_prediction']):
                    component_rows.append({
                        'target': target, 'split': split_id, 'component': component['component'],
                        'algorithm': component['algorithm'], 'weight': float(weight),
                        'row_index': int(row_index), 'observed': float(observed),
                        'predicted': float(predicted),
                    })
            config_rows.append({
                'outer': record,
                'target': target, 'split': split_id,
                'random_search_seed': SEED + 1000 + split_id,
                'model_seed': SEED + split_id,
                'best_random_search_mse': float(-search.best_score_),
                'components': [
                    {key: value for key, value in component.items()
                     if key not in {'pipeline', 'test_prediction', 'train_prediction'}}
                    | {'weight': float(weight), 'single_inner_oof_mse': single_mse}
                    for component, weight, single_mse in zip(components, weights, single_inner_mse)
                ],
                'blended_inner_oof_mse': blended_inner_mse,
                'duplicates_excluded': duplicates,
            })
            save_state(output, metric_rows, prediction_rows, config_rows, candidate_rows, partition_rows, component_rows)
            chosen = [
                f"{component['algorithm']}({weight:.2f};{','.join(component['blocks'])};k={component['params']['select__k']})"
                for component, weight in zip(components, weights) if weight > 1e-8
            ]
            print(f"{target} split={split_id} R2={record['r2']:.4f} MAE={record['mae']:.5g} "
                  f"time={record['elapsed_seconds']:.1f}s selected={' + '.join(chosen)}", flush=True)

    manifest['completed'] = True
    (output / 'run_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(f'Completed. Results: {output}', flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--targets', nargs='+', choices=['emission', 'gap'], default=['emission', 'gap'])
    parser.add_argument('--n-iter', type=int, default=40, help='Random configurations per outer training fold.')
    parser.add_argument('--outer-repeats', type=int, default=3)
    parser.add_argument('--ensemble-top', type=int, choices=[1, 2, 3], default=3)
    parser.add_argument('--min-ensemble-improvement', type=float, default=0.005)
    parser.add_argument('--max-outer-splits', type=int, default=None, help='Diagnostic smoke tests only.')
    parser.add_argument('--output', default='optedcode/results/optimized')
    parser.add_argument('--overwrite', action='store_true')
    return parser.parse_args()


if __name__ == '__main__':
    run(parse_args())
