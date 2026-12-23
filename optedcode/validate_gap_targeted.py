"""Independent validation of frozen second-round delta_EST optimization."""
from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
import pandas as pd
from rdkit import Chem
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold

from data_registry import ROOT
from optimize import simplex_weights
from optimize_gap_targeted import fresh_splits, SEED, GENERATED
from raw_model_data import RawAdaptiveSelector
from targeted_gap_data import TargetedFeatureSpace


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(smiles):
    return Chem.MolToSmiles(Chem.MolFromSmiles(str(smiles).strip()), isomericSmiles=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--result-dir', default='optedcode/results/gap_targeted_optimized')
    args = parser.parse_args()
    result_dir = Path(args.result_dir)
    if not result_dir.is_absolute():
        result_dir = ROOT / result_dir
    manifest = json.loads((result_dir / 'run_manifest.json').read_text(encoding='utf-8'))
    assert manifest['completed']
    for name, expected in manifest['code_hashes'].items():
        assert sha256(ROOT / 'optedcode' / name) == expected, f'Code changed: {name}'
    generation = manifest['generation_manifest']
    assert sha256(GENERATED / 'descriptors.npy') == generation['descriptor_sha256']
    assert sha256(GENERATED / 'raw_record_map.csv') == generation['record_map_sha256']
    for relative, expected in generation['source_hashes'].items():
        assert sha256(ROOT / relative) == expected, f'Source changed: {relative}'

    metrics = pd.read_csv(result_dir / 'outer_metrics.csv')
    predictions = pd.read_csv(result_dir / 'outer_predictions.csv')
    partitions = pd.read_csv(result_dir / 'outer_test_partitions.csv')
    candidates = pd.read_csv(result_dir / 'inner_candidate_scores.csv')
    components = pd.read_csv(result_dir / 'component_outer_predictions.csv')
    inner_oof = pd.read_csv(result_dir / 'ensemble_inner_oof.csv')
    configurations = [json.loads(line) for line in
                      (result_dir / 'selected_configurations.jsonl').read_text(encoding='utf-8').splitlines()]
    assert len(configurations) == len(metrics)
    space = TargetedFeatureSpace('gap', generated_dir=GENERATED)
    curated = pd.read_csv(ROOT / 'data' / 'EST_clean.csv')
    assert len(curated) == len(space.y) == 184
    np.testing.assert_array_equal(space.groups, curated.SMILES.map(canonical).to_numpy())
    np.testing.assert_allclose(space.y, curated.Est.to_numpy(), rtol=0, atol=1e-12)
    expected_splits, identities = fresh_splits(space, manifest['outer']['repeats'])
    if manifest['max_outer_splits'] is not None:
        expected_splits = expected_splits[:manifest['max_outer_splits']]
    assert len(metrics) == len(partitions) == len(expected_splits)
    assert len(candidates) == len(expected_splits) * manifest['inner']['random_configurations']
    assert len(predictions) == sum(len(test) for _, test in expected_splits)

    for split_id, ((train, test), identity) in enumerate(zip(expected_splits, identities)):
        assert not set(space.groups[train]) & set(space.groups[test])
        partition = partitions[partitions.split == split_id].iloc[0]
        assert partition['repeat'] == identity['repeat'] and partition['fold'] == identity['fold']
        saved_test = np.asarray(list(map(int, partition.test_indices.split(','))), dtype=int)
        saved_source = np.asarray(list(map(int, partition.source_rows.split(','))), dtype=int)
        np.testing.assert_array_equal(saved_test, test)
        np.testing.assert_array_equal(saved_source, space.records.source_row.to_numpy()[test])
        fold_predictions = predictions[predictions.split == split_id].sort_values('row_index')
        np.testing.assert_array_equal(fold_predictions.row_index.to_numpy(), test)
        np.testing.assert_array_equal(fold_predictions.source_row.to_numpy(), saved_source)
        np.testing.assert_array_equal(fold_predictions.canonical_smiles.to_numpy(), space.groups[test])
        np.testing.assert_array_equal(fold_predictions.observed.to_numpy(), space.y[test])
        row = metrics[metrics.split == split_id].iloc[0]
        recalculated = [r2_score(space.y[test], fold_predictions.predicted),
                        mean_absolute_error(space.y[test], fold_predictions.predicted),
                        mean_squared_error(space.y[test], fold_predictions.predicted) ** 0.5]
        np.testing.assert_allclose([row.r2, row.mae, row.rmse], recalculated, rtol=1e-10, atol=1e-10)
        assert row.n_train == len(train) and row.n_test == len(test)

        fold_components = components[components.split == split_id]
        component_weights = fold_components.groupby('component').weight.first().sort_index()
        np.testing.assert_allclose(component_weights.sum(), 1.0, atol=1e-8)
        assert (component_weights >= -1e-10).all()
        combined = np.zeros(len(test))
        for component_id, weight in component_weights.items():
            part = fold_components[fold_components.component == component_id].sort_values('row_index')
            np.testing.assert_array_equal(part.row_index.to_numpy(), test)
            np.testing.assert_array_equal(part.observed.to_numpy(), space.y[test])
            combined += weight * part.predicted.to_numpy()
        np.testing.assert_allclose(combined, fold_predictions.predicted.to_numpy(), rtol=1e-8, atol=1e-10)

        configuration = next(item for item in configurations if item['split'] == split_id)
        config_components = sorted(configuration['components'], key=lambda item: item['component'])
        config_weights = np.asarray([item['weight'] for item in config_components])
        np.testing.assert_allclose(config_weights, component_weights.to_numpy(), rtol=1e-10, atol=1e-10)
        inner = list(GroupKFold(n_splits=3, shuffle=True, random_state=SEED + 100 + split_id)
                     .split(train, space.y[train], space.groups[train]))
        oof_matrix = []
        for component in config_components:
            component_id = component['component']
            part = inner_oof[(inner_oof.split == split_id) &
                             (inner_oof.component == component_id)].sort_values('row_index')
            np.testing.assert_array_equal(part.row_index.to_numpy(), train)
            np.testing.assert_array_equal(part.observed.to_numpy(), space.y[train])
            oof = part.predicted.to_numpy()
            oof_matrix.append(oof)
            if component['algorithm'] == 'TrainMean':
                expected_baseline = np.empty(len(train))
                for inner_train, inner_valid in inner:
                    expected_baseline[inner_valid] = space.y[train[inner_train]].mean()
                np.testing.assert_allclose(oof, expected_baseline, rtol=1e-12, atol=1e-12)
                outer_baseline = fold_components[fold_components.component == component_id].sort_values('row_index')
                np.testing.assert_allclose(outer_baseline.predicted.to_numpy(), space.y[train].mean(),
                                           rtol=1e-12, atol=1e-12)
                continue
            params = component['params']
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

    report = {
        'status': 'passed', 'partial_evaluation': manifest['partial_evaluation'],
        'code_hashes_match': True, 'source_hashes_match': True, 'descriptor_hash_match': True,
        'record_map_hash_match': True, 'records': len(space.y), 'unique_molecules': len(set(space.groups)),
        'outer_folds': len(metrics), 'outer_predictions': len(predictions), 'candidate_rows': len(candidates),
        'curated_target_and_canonical_order_recalculated': True,
        'fresh_grouped_partitions_recalculated': True, 'metrics_recalculated': True,
        'outer_ensemble_predictions_recalculated': True,
        'inner_oof_baseline_and_simplex_weights_recalculated': True,
        'training_fold_feature_selection_recalculated': True,
        'boundary': ('Integrity and fresh-split confirmation only; model development used diagnostics from '
                     'the same 184 molecules and no external validation is claimed.'),
    }
    (result_dir / 'validation_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
