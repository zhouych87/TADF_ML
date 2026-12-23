"""Reproduce random10 numerical failures using training partitions only."""
import json
import warnings

import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.cross_decomposition import PLSRegression
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import HuberRegressor
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from data_registry import ROOT
from optimize_random10 import SEED, make_feature_space, random_train_test_splits
from targeted_gap_data import make_targeted_pipeline, targeted_search_space
from random10_stable_models import make_stable_targeted_pipeline

RESULT = ROOT / 'optedcode' / 'results' / 'random10_optimized'


def flat_params(candidate):
    return {key: value[0] for key, value in candidate.items()}


def transformed_features(pipeline, rows, y):
    selector = pipeline.named_steps['select']
    scaler = pipeline.named_steps['scale']
    selected = selector.fit_transform(rows, y)
    return scaler.fit_transform(selected)


def main():
    space = make_feature_space('gap')
    splits = random_train_test_splits(space)
    split_id = 3
    train, _ = splits[split_id]
    inner = list(GroupKFold(n_splits=3, shuffle=True, random_state=SEED + 100 + split_id)
                 .split(train, space.y[train], space.groups[train]))
    candidates = targeted_search_space(80, SEED + 1000 + split_id)
    print('PLS diagnostics for outer split', split_id + 1)
    for candidate_id, candidate in enumerate(candidates):
        params = flat_params(candidate)
        if params['model__config']['algorithm'] != 'PLS':
            continue
        for fold, (inner_train, _) in enumerate(inner, 1):
            fit_rows = train[inner_train]
            y = space.y[fit_rows]
            pipeline = make_targeted_pipeline(space, SEED + split_id).set_params(**params)
            X = transformed_features(pipeline, fit_rows, y)
            rank = int(np.linalg.matrix_rank(X))
            requested = params['model__config']['params']['n_components']
            safe_components = min(requested, X.shape[1], len(y) - 1, rank)
            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always')
                    model = TransformedTargetRegressor(
                        regressor=PLSRegression(scale=False, n_components=min(requested, X.shape[1], len(y) - 1)),
                        transformer=StandardScaler())
                    model.fit(X, y)
                    prediction = model.predict(X)
                if not np.isfinite(prediction).all():
                    raise ValueError('Nonfinite PLS prediction')
                print(f'candidate={candidate_id} fold={fold} requested={requested} rank={rank}: original finite; '
                      f'warnings={len(caught)}')
            except Exception as exc:
                print(f'candidate={candidate_id} fold={fold} requested={requested} rank={rank}: '
                      f'ORIGINAL FAILED: {type(exc).__name__}: {exc}')
            safe = TransformedTargetRegressor(
                regressor=PLSRegression(scale=False, n_components=safe_components), transformer=StandardScaler())
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                safe.fit(X, y)
                prediction = safe.predict(X)
            print(f'  rank-capped components={safe_components}: finite={np.isfinite(prediction).all()}; '
                  f'warnings={[str(item.message) for item in caught]}')

    failed_rows = train[inner[1][0]]
    stable = make_stable_targeted_pipeline(space, SEED + split_id).set_params(**flat_params(candidates[10]))
    stable.fit(failed_rows, space.y[failed_rows])
    stable_model = stable.named_steps['model']
    stable_prediction = stable.predict(failed_rows)
    print(f"Integrated stable pipeline on original failure: requested={stable_model.requested_n_components_}, "
          f"fitted={stable_model.fitted_n_components_}, rank={stable_model.training_matrix_rank_}, "
          f"finite={np.isfinite(stable_prediction).all()}")

    configurations = [json.loads(line) for line in
                      (RESULT / 'selected_configurations.jsonl').read_text(encoding='utf-8').splitlines()]
    print('\nHuber convergence diagnostics')
    for split_id in [0, 1]:
        train, _ = splits[split_id]
        configuration = next(item for item in configurations if item['target'] == 'gap' and item['split'] == split_id)
        for component in configuration['components']:
            if component['algorithm'] != 'Huber':
                continue
            params = component['params']
            inner = list(GroupKFold(n_splits=3, shuffle=True, random_state=SEED + 100 + split_id)
                         .split(train, space.y[train], space.groups[train]))
            fit_scopes = [('outer', train)] + [(f'inner_{fold}', train[inner_train])
                                               for fold, (inner_train, _) in enumerate(inner, 1)]
            for scope, fit_rows in fit_scopes:
                for max_iter in [3000, 20000]:
                    pipeline = make_targeted_pipeline(space, configuration['model_seed']).set_params(**params)
                    X = transformed_features(pipeline, fit_rows, space.y[fit_rows])
                    model_params = dict(params['model__config']['params'])
                    model = TransformedTargetRegressor(
                        regressor=HuberRegressor(max_iter=max_iter, **model_params), transformer=StandardScaler())
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter('always')
                        model.fit(X, space.y[fit_rows])
                    convergence = [str(item.message) for item in caught
                                   if issubclass(item.category, ConvergenceWarning)]
                    print(f"split={split_id + 1} scope={scope} max_iter={max_iter} "
                          f"n_iter={model.regressor_.n_iter_} convergence_warnings={len(convergence)}")


if __name__ == '__main__':
    main()
