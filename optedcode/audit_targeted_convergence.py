"""Refit nonzero targeted components and audit Huber convergence."""
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import GroupKFold

from data_registry import ROOT
from optimize_gap_targeted import fresh_splits, SEED, GENERATED
from targeted_gap_data import TargetedFeatureSpace, make_targeted_pipeline

RESULT = ROOT / 'optedcode' / 'results' / 'gap_targeted_optimized'


def fit_status(pipeline, X, y):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        pipeline.fit(X, y)
    convergence_warnings = [str(item.message) for item in caught
                            if issubclass(item.category, ConvergenceWarning)]
    estimator = pipeline.named_steps['model'].estimator_
    regressor = getattr(estimator, 'regressor_', estimator)
    n_iter = getattr(regressor, 'n_iter_', None)
    max_iter = getattr(regressor, 'max_iter', None)
    return convergence_warnings, n_iter, max_iter


def main():
    manifest = json.loads((RESULT / 'run_manifest.json').read_text(encoding='utf-8'))
    space = TargetedFeatureSpace('gap', generated_dir=GENERATED)
    splits, _ = fresh_splits(space, manifest['outer']['repeats'])
    configurations = [json.loads(line) for line in
                      (RESULT / 'selected_configurations.jsonl').read_text(encoding='utf-8').splitlines()]
    saved_components = pd.read_csv(RESULT / 'component_outer_predictions.csv')
    rows = np.arange(len(space.y))
    audit = []
    for split_id, (train, test) in enumerate(splits):
        configuration = next(item for item in configurations if item['split'] == split_id)
        inner = list(GroupKFold(n_splits=3, shuffle=True, random_state=SEED + 100 + split_id)
                     .split(train, space.y[train], space.groups[train]))
        for component in configuration['components']:
            if component['weight'] <= 1e-8 or component['algorithm'] == 'TrainMean':
                continue
            pipeline = make_targeted_pipeline(space, configuration['model_seed']).set_params(**component['params'])
            warning_messages, n_iter, max_iter = fit_status(pipeline, rows[train], space.y[train])
            prediction = pipeline.predict(rows[test])
            saved = saved_components[(saved_components.split == split_id) &
                                     (saved_components.component == component['component'])].sort_values('row_index')
            np.testing.assert_allclose(prediction, saved.predicted.to_numpy(), rtol=1e-9, atol=1e-10)
            audit.append({'split': split_id, 'component': component['component'],
                          'algorithm': component['algorithm'], 'weight': component['weight'], 'fit_scope': 'outer_train',
                          'convergence_warning_count': len(warning_messages), 'n_iter': n_iter, 'max_iter': max_iter,
                          'warning': ' | '.join(warning_messages), 'outer_prediction_reproduced': True})
            if component['algorithm'] == 'Huber':
                for fold, (inner_train, _) in enumerate(inner, 1):
                    inner_pipeline = clone(pipeline)
                    messages, inner_n_iter, inner_max_iter = fit_status(
                        inner_pipeline, rows[train[inner_train]], space.y[train[inner_train]])
                    audit.append({'split': split_id, 'component': component['component'],
                                  'algorithm': component['algorithm'], 'weight': component['weight'],
                                  'fit_scope': f'inner_train_{fold}', 'convergence_warning_count': len(messages),
                                  'n_iter': inner_n_iter, 'max_iter': inner_max_iter,
                                  'warning': ' | '.join(messages), 'outer_prediction_reproduced': None})
        print(f'Convergence audit split {split_id} complete', flush=True)
    frame = pd.DataFrame(audit)
    frame.to_csv(RESULT / 'nonzero_component_convergence_audit.csv', index=False)
    selected_huber = frame[(frame.algorithm == 'Huber') & (frame.weight > 1e-8)]
    report = {
        'status': 'passed' if selected_huber.convergence_warning_count.sum() == 0 else 'warning',
        'nonzero_components_refit': int((frame.fit_scope == 'outer_train').sum()),
        'all_nonzero_outer_predictions_reproduced': bool(frame.loc[frame.fit_scope == 'outer_train',
                                                                   'outer_prediction_reproduced'].all()),
        'selected_huber_fits': len(selected_huber),
        'selected_huber_convergence_warnings': int(selected_huber.convergence_warning_count.sum()),
        'all_convergence_warnings': int(frame.convergence_warning_count.sum()),
        'note': 'Warnings from unselected search candidates do not affect final predictions; this audit covers every nonzero component and selected Huber inner fits.',
    }
    (RESULT / 'convergence_audit.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))
    if selected_huber.convergence_warning_count.sum():
        print(selected_huber[selected_huber.convergence_warning_count > 0].to_string(index=False))


if __name__ == '__main__':
    main()
