"""Independently validate random10 partitions, predictions and training-only selection."""
from pathlib import Path
import argparse
import hashlib
import json
import warnings

import numpy as np
import pandas as pd
from rdkit import Chem
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold

from data_registry import ROOT
from optimize import simplex_weights
from optimize_random10 import (
    SEED, GENERATED, N_SPLITS, TEST_SIZE, TARGET_SPECS,
    make_feature_space, random_train_test_splits,
)
from raw_model_data import RawAdaptiveSelector, make_raw_pipeline
from random10_stable_models import make_stable_targeted_pipeline


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(smiles):
    mol = Chem.MolFromSmiles(str(smiles).strip())
    if mol is None:
        raise ValueError(smiles)
    return Chem.MolToSmiles(mol, isomericSmiles=True)


def indices(value):
    return np.asarray(list(map(int, str(value).split(','))), dtype=int)


def fit_status(pipeline, X, y):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        pipeline.fit(X, y)
    messages = [str(item.message) for item in caught if issubclass(item.category, ConvergenceWarning)]
    estimator = pipeline.named_steps['model'].estimator_
    regressor = getattr(estimator, 'regressor_', estimator)
    return messages, getattr(regressor, 'n_iter_', None), getattr(regressor, 'max_iter', None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--result-dir', default='optedcode/results/random10_optimized')
    parser.add_argument('--skip-refit', action='store_true', help='Skip final nonzero-component refits (not recommended).')
    args = parser.parse_args()
    result_dir = Path(args.result_dir)
    if not result_dir.is_absolute():
        result_dir = ROOT / result_dir
    manifest = json.loads((result_dir / 'run_manifest.json').read_text(encoding='utf-8'))
    assert manifest['completed'], 'Run is incomplete.'
    for name, expected in manifest['code_hashes'].items():
        assert sha256(ROOT / 'optedcode' / name) == expected, f'Code changed: {name}'
    generation = manifest['generation_manifest']
    assert sha256(GENERATED / 'descriptors.npy') == generation['descriptor_sha256']
    assert sha256(GENERATED / 'raw_record_map.csv') == generation['record_map_sha256']
    for relative, expected in generation['source_hashes'].items():
        assert sha256(ROOT / relative) == expected, f'Source changed: {relative}'
    if manifest.get('combined_run'):
        for target, lineage in manifest['lineage'].items():
            source_dir = ROOT / lineage['source_dir']
            for name, expected in lineage['source_files'].items():
                assert sha256(source_dir / name) == expected, f'Lineage source changed: {target}/{name}'

    metrics_frame = pd.read_csv(result_dir / 'outer_metrics.csv')
    predictions = pd.read_csv(result_dir / 'outer_predictions.csv')
    partitions = pd.read_csv(result_dir / 'outer_test_partitions.csv')
    candidates = pd.read_csv(result_dir / 'inner_candidate_scores.csv')
    components = pd.read_csv(result_dir / 'component_outer_predictions.csv')
    inner_oof = pd.read_csv(result_dir / 'ensemble_inner_oof.csv')
    configurations = [json.loads(line) for line in
                      (result_dir / 'selected_configurations.jsonl').read_text(encoding='utf-8').splitlines()]
    assert len(configurations) == len(metrics_frame)
    report = {
        'status': 'passed', 'partial_evaluation': manifest['partial_evaluation'],
        'protocol': '10 random molecule-grouped 80/20 train-test splits',
        'code_hashes_match': True, 'source_hashes_match': True,
        'descriptor_hash_match': True, 'record_map_hash_match': True,
        'lineage_source_hashes_match': bool(manifest.get('combined_run')),
        'final_nonzero_components_refit': not args.skip_refit, 'targets': {},
    }
    convergence_rows = []

    for target in manifest['targets']:
        space = make_feature_space(target)
        spec = TARGET_SPECS[target]
        curated = pd.read_csv(ROOT / 'data' / spec['file'])
        assert sha256(ROOT / 'data' / spec['file']) == manifest['data'][target]['source_sha256']
        assert len(curated) == len(space.y)
        np.testing.assert_array_equal(space.groups, curated[spec['smiles']].map(canonical).to_numpy())
        np.testing.assert_allclose(space.y, curated[spec['value']].to_numpy(), rtol=0, atol=1e-12)
        assert len(set(space.groups)) == len(space.y)
        expected_splits = random_train_test_splits(space, N_SPLITS, TEST_SIZE, manifest['seed'])
        if manifest['max_splits_per_target'] is not None:
            expected_splits = expected_splits[:manifest['max_splits_per_target']]
        target_metrics = metrics_frame[metrics_frame.target == target].sort_values('split')
        target_predictions = predictions[predictions.target == target]
        target_partitions = partitions[partitions.target == target].sort_values('split')
        target_candidates = candidates[candidates.target == target]
        target_components = components[components.target == target]
        target_oof = inner_oof[inner_oof.target == target]
        n_iter = manifest['inner']['random_configurations'][target]
        assert len(target_metrics) == len(target_partitions) == len(expected_splits)
        assert len(target_candidates) == len(expected_splits) * n_iter
        assert len(target_predictions) == sum(len(test) for _, test in expected_splits)

        for split_id, (train, test) in enumerate(expected_splits):
            assert not set(train) & set(test)
            assert not set(space.groups[train]) & set(space.groups[test])
            assert len(train) + len(test) == len(space.y)
            np.testing.assert_allclose(len(test) / len(space.y), TEST_SIZE, atol=1.0 / len(space.y))
            partition = target_partitions[target_partitions.split == split_id].iloc[0]
            np.testing.assert_array_equal(indices(partition.train_indices), train)
            np.testing.assert_array_equal(indices(partition.test_indices), test)
            np.testing.assert_array_equal(indices(partition.raw_indices), space.records.raw_index.to_numpy()[test])
            np.testing.assert_array_equal(indices(partition.source_rows), space.records.source_row.to_numpy()[test])
            fold_predictions = target_predictions[target_predictions.split == split_id].sort_values('row_index')
            np.testing.assert_array_equal(fold_predictions.row_index.to_numpy(), test)
            np.testing.assert_array_equal(fold_predictions.raw_index.to_numpy(), space.records.raw_index.to_numpy()[test])
            np.testing.assert_array_equal(fold_predictions.source_row.to_numpy(), space.records.source_row.to_numpy()[test])
            np.testing.assert_array_equal(fold_predictions.canonical_smiles.to_numpy(), space.groups[test])
            np.testing.assert_allclose(fold_predictions.observed.to_numpy(), space.y[test], rtol=0, atol=1e-12)
            row = target_metrics[target_metrics.split == split_id].iloc[0]
            recalculated = [
                r2_score(space.y[test], fold_predictions.predicted),
                mean_absolute_error(space.y[test], fold_predictions.predicted),
                mean_squared_error(space.y[test], fold_predictions.predicted) ** 0.5,
            ]
            np.testing.assert_allclose([row.r2, row.mae, row.rmse], recalculated, rtol=1e-10, atol=1e-10)
            assert row.n_train == len(train) and row.n_test == len(test)
            assert row.n_train_molecules == len(set(space.groups[train]))
            assert row.n_test_molecules == len(set(space.groups[test]))
            assert row.split_number == split_id + 1

            fold_components = target_components[target_components.split == split_id]
            component_weights = fold_components.groupby('component').weight.first().sort_index()
            np.testing.assert_allclose(component_weights.sum(), 1.0, atol=1e-8)
            assert (component_weights >= -1e-10).all()
            assert len(component_weights) == row.n_components
            combined = np.zeros(len(test))
            for component_id, weight in component_weights.items():
                part = fold_components[fold_components.component == component_id].sort_values('row_index')
                np.testing.assert_array_equal(part.row_index.to_numpy(), test)
                np.testing.assert_allclose(part.observed.to_numpy(), space.y[test], rtol=0, atol=1e-12)
                combined += weight * part.predicted.to_numpy()
            np.testing.assert_allclose(combined, fold_predictions.predicted.to_numpy(), rtol=1e-8, atol=1e-10)

            configuration = next(item for item in configurations
                                 if item['target'] == target and item['split'] == split_id)
            config_components = sorted(configuration['components'], key=lambda item: item['component'])
            config_weights = np.asarray([item['weight'] for item in config_components])
            np.testing.assert_allclose(config_weights, component_weights.to_numpy(), rtol=1e-10, atol=1e-10)
            inner = list(GroupKFold(n_splits=3, shuffle=True, random_state=manifest['seed'] + 100 + split_id)
                         .split(train, space.y[train], space.groups[train]))
            oof_matrix = []
            for component in config_components:
                component_id = component['component']
                part = target_oof[(target_oof.split == split_id) &
                                  (target_oof.component == component_id)].sort_values('row_index')
                np.testing.assert_array_equal(part.row_index.to_numpy(), train)
                np.testing.assert_allclose(part.observed.to_numpy(), space.y[train], rtol=0, atol=1e-12)
                oof = part.predicted.to_numpy()
                oof_matrix.append(oof)
                if component['algorithm'] == 'TrainMean':
                    assert target == 'gap'
                    expected_baseline = np.empty(len(train))
                    for inner_train, inner_valid in inner:
                        expected_baseline[inner_valid] = space.y[train[inner_train]].mean()
                    np.testing.assert_allclose(oof, expected_baseline, rtol=1e-12, atol=1e-12)
                    outer_baseline = fold_components[fold_components.component == component_id].sort_values('row_index')
                    np.testing.assert_allclose(outer_baseline.predicted.to_numpy(), space.y[train].mean(),
                                               rtol=1e-12, atol=1e-12)
                    continue
                params = component['params']
                assert params['model__config']['algorithm'] == component['algorithm']
                allowed = space.feature_names(params['select__blocks'], params['select__sl'], params['select__nsc'])
                assert set(component['selected_features']) <= set(allowed)
                selector = RawAdaptiveSelector(
                    space, blocks=tuple(params['select__blocks']), sl=params['select__sl'], nsc=params['select__nsc'],
                    method=params['select__method'], k=params['select__k'],
                    corr_threshold=params['select__corr_threshold'], random_state=configuration['model_seed'])
                selector.fit(train, space.y[train])
                assert selector.selected_features_ == component['selected_features']
            weights, blended = simplex_weights(space.y[train], oof_matrix)
            single = [float(np.mean((space.y[train] - oof) ** 2)) for oof in oof_matrix]
            best = int(np.argmin(single))
            if blended > single[best] * (1.0 - manifest['ensemble']['minimum_inner_mse_improvement']):
                weights = np.zeros(len(config_components))
                weights[best] = 1.0
                blended = single[best]
            np.testing.assert_allclose(weights, config_weights, rtol=1e-9, atol=1e-9)
            np.testing.assert_allclose(blended, configuration['blended_inner_oof_mse'], rtol=1e-9, atol=1e-12)
            for component, value in zip(config_components, single):
                np.testing.assert_allclose(component['single_inner_oof_mse'], value, rtol=1e-9, atol=1e-12)

            if not args.skip_refit:
                for component in config_components:
                    if component['weight'] <= 1e-8 or component['algorithm'] == 'TrainMean':
                        continue
                    if target == 'emission':
                        pipeline = make_raw_pipeline(space, configuration['model_seed'])
                    else:
                        pipeline = make_stable_targeted_pipeline(space, configuration['model_seed'])
                    pipeline.set_params(**component['params'])
                    messages, n_iterations, max_iterations = fit_status(pipeline, train, space.y[train])
                    if component['algorithm'] == 'PLS':
                        fitted_model = pipeline.named_steps['model']
                        assert fitted_model.fitted_n_components_ <= fitted_model.training_matrix_rank_
                        assert fitted_model.fitted_n_components_ <= fitted_model.requested_n_components_
                    prediction = pipeline.predict(test)
                    saved = fold_components[fold_components.component == component['component']].sort_values('row_index')
                    np.testing.assert_allclose(prediction, saved.predicted.to_numpy(), rtol=1e-9, atol=1e-10)
                    convergence_rows.append({
                        'target': target, 'split': split_id, 'component': component['component'],
                        'algorithm': component['algorithm'], 'weight': component['weight'],
                        'fit_scope': 'outer_train', 'convergence_warning_count': len(messages),
                        'n_iter': n_iterations, 'max_iter': max_iterations,
                        'warning': ' | '.join(messages), 'outer_prediction_reproduced': True,
                    })
                    if component['algorithm'] == 'Huber':
                        for fold, (inner_train, _) in enumerate(inner, 1):
                            inner_pipeline = clone(pipeline)
                            messages, n_iterations, max_iterations = fit_status(
                                inner_pipeline, train[inner_train], space.y[train[inner_train]])
                            convergence_rows.append({
                                'target': target, 'split': split_id, 'component': component['component'],
                                'algorithm': component['algorithm'], 'weight': component['weight'],
                                'fit_scope': f'inner_train_{fold}', 'convergence_warning_count': len(messages),
                                'n_iter': n_iterations, 'max_iter': max_iterations,
                                'warning': ' | '.join(messages), 'outer_prediction_reproduced': None,
                            })
            print(f'Validated {target} split {split_id + 1}/{len(expected_splits)}', flush=True)

        report['targets'][target] = {
            'records': len(space.y), 'unique_molecules': len(set(space.groups)),
            'random_splits': len(target_metrics), 'predictions': len(target_predictions),
            'candidate_rows': len(target_candidates),
            'train_test_counts': target_metrics[['n_train', 'n_test']].drop_duplicates().values.tolist(),
            'curated_target_and_canonical_order_recalculated': True,
            'random_partitions_and_group_isolation_recalculated': True,
            'metrics_and_ensemble_predictions_recalculated': True,
            'inner_oof_simplex_weights_recalculated': True,
            'training_fold_feature_selection_recalculated': True,
        }

    convergence_columns = ['target', 'split', 'component', 'algorithm', 'weight', 'fit_scope',
                           'convergence_warning_count', 'n_iter', 'max_iter', 'warning',
                           'outer_prediction_reproduced']
    convergence = pd.DataFrame(convergence_rows, columns=convergence_columns)
    convergence.to_csv(result_dir / 'nonzero_component_convergence_audit.csv', index=False)
    if not args.skip_refit:
        outer_fits = convergence[convergence.fit_scope == 'outer_train']
        selected_huber = convergence[(convergence.algorithm == 'Huber') & (convergence.weight > 1e-8)]
        report['nonzero_components_refit'] = int(len(outer_fits))
        report['all_nonzero_outer_predictions_reproduced'] = bool(outer_fits.outer_prediction_reproduced.all())
        report['nonzero_component_convergence_warnings'] = int(outer_fits.convergence_warning_count.sum())
        report['selected_huber_fits'] = int(len(selected_huber))
        report['selected_huber_convergence_warnings'] = int(selected_huber.convergence_warning_count.sum())
        report['nonzero_pls_rank_cap_checked'] = True
        if report['nonzero_component_convergence_warnings'] or report['selected_huber_convergence_warnings']:
            report['status'] = 'warning'
    report['boundary'] = ('Integrity, reproducibility and training-only selection checks; not independent external '
                          'or scaffold-separated validation. Test molecules may recur across random splits.')
    (result_dir / 'validation_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
