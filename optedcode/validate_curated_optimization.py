"""Independently validate curated-data grouped OPT3D optimization outputs."""
from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
import pandas as pd
from rdkit import Chem
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

from data_registry import ROOT
from optimize_raw_opt3d import grouped_splits
from raw_model_data import RawFeatureSpace, RawAdaptiveSelector

GENERATED = ROOT / 'optedcode' / 'generated' / 'opt3d_curated'
DATA = ROOT / 'data'
SPECS = {
    'emission': ('wlem_clean.csv', 'Chromophore', 'em'),
    'gap': ('EST_clean.csv', 'SMILES', 'Est'),
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(smiles):
    return Chem.MolToSmiles(Chem.MolFromSmiles(str(smiles).strip()), isomericSmiles=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--result-dir', default='optedcode/results/curated_opt3d_optimized')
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
    assert generation['regenerated_repaired_molecules'] == 15
    regen = pd.read_csv(GENERATED / 'repaired_regeneration_audit.csv')
    assert len(regen) == 15 and regen.canonical_smiles.is_unique

    metrics_frame = pd.read_csv(result_dir / 'outer_metrics.csv')
    predictions = pd.read_csv(result_dir / 'outer_predictions.csv')
    partitions = pd.read_csv(result_dir / 'outer_test_partitions.csv')
    candidates = pd.read_csv(result_dir / 'inner_candidate_scores.csv')
    components = pd.read_csv(result_dir / 'component_outer_predictions.csv')
    configurations = [json.loads(line) for line in
                      (result_dir / 'selected_configurations.jsonl').read_text(encoding='utf-8').splitlines()]
    assert len(configurations) == len(metrics_frame)
    report = {'status': 'passed', 'partial_evaluation': manifest['partial_evaluation'],
              'code_hashes_match': True, 'descriptor_hash_match': True,
              'record_map_hash_match': True, 'source_hashes_match': True,
              'all_15_repaired_molecules_regenerated': True, 'targets': {}}

    for target in manifest['targets']:
        space = RawFeatureSpace(target, generated_dir=GENERATED)
        file, smiles_column, target_column = SPECS[target]
        curated = pd.read_csv(DATA / file)
        assert len(curated) == len(space.y)
        np.testing.assert_array_equal(space.groups, curated[smiles_column].map(canonical).to_numpy())
        np.testing.assert_allclose(space.y, curated[target_column].to_numpy(), rtol=0, atol=1e-12)
        assert len(set(space.groups)) == len(space.y)
        expected_splits, identities = grouped_splits(space, manifest['outer']['repeats'])
        if manifest['max_outer_splits_per_target'] is not None:
            expected_splits = expected_splits[:manifest['max_outer_splits_per_target']]
        target_metrics = metrics_frame[metrics_frame.target == target]
        target_predictions = predictions[predictions.target == target]
        target_partitions = partitions[partitions.target == target]
        target_candidates = candidates[candidates.target == target]
        assert len(target_metrics) == len(expected_splits)
        assert len(target_partitions) == len(expected_splits)
        assert len(target_candidates) == len(expected_splits) * manifest['inner']['random_configurations']
        assert len(target_predictions) == sum(len(test) for _, test in expected_splits)

        for split_id, ((train, test), identity) in enumerate(zip(expected_splits, identities)):
            assert not set(space.groups[train]) & set(space.groups[test])
            partition = target_partitions[target_partitions.split == split_id].iloc[0]
            assert partition['repeat'] == identity['repeat'] and partition['fold'] == identity['fold']
            saved_test = np.asarray(list(map(int, partition.test_indices.split(','))), dtype=int)
            saved_raw = np.asarray(list(map(int, partition.raw_indices.split(','))), dtype=int)
            saved_source = np.asarray(list(map(int, partition.source_rows.split(','))), dtype=int)
            np.testing.assert_array_equal(saved_test, test)
            np.testing.assert_array_equal(saved_raw, space.records.raw_index.to_numpy()[test])
            np.testing.assert_array_equal(saved_source, space.records.source_row.to_numpy()[test])
            fold_predictions = target_predictions[target_predictions.split == split_id].sort_values('row_index')
            np.testing.assert_array_equal(fold_predictions.row_index.to_numpy(), test)
            np.testing.assert_array_equal(fold_predictions.raw_index.to_numpy(), saved_raw)
            np.testing.assert_array_equal(fold_predictions.source_row.to_numpy(), saved_source)
            np.testing.assert_array_equal(fold_predictions.canonical_smiles.to_numpy(), space.groups[test])
            np.testing.assert_array_equal(fold_predictions.observed.to_numpy(), space.y[test])
            row = target_metrics[target_metrics.split == split_id].iloc[0]
            recalculated = [r2_score(space.y[test], fold_predictions.predicted),
                            mean_absolute_error(space.y[test], fold_predictions.predicted),
                            mean_squared_error(space.y[test], fold_predictions.predicted) ** 0.5]
            np.testing.assert_allclose([row.r2, row.mae, row.rmse], recalculated, rtol=1e-10, atol=1e-10)
            assert row.n_train == len(train) and row.n_test == len(test)
            assert row.n_train_molecules == len(set(space.groups[train]))
            assert row.n_test_molecules == len(set(space.groups[test]))

            fold_components = components[(components.target == target) & (components.split == split_id)]
            weights = fold_components.groupby('component').weight.first().sort_index()
            np.testing.assert_allclose(weights.sum(), 1.0, atol=1e-8)
            assert (weights >= -1e-10).all()
            combined = np.zeros(len(test))
            for component_id, weight in weights.items():
                part = fold_components[fold_components.component == component_id].sort_values('row_index')
                np.testing.assert_array_equal(part.row_index.to_numpy(), test)
                np.testing.assert_array_equal(part.observed.to_numpy(), space.y[test])
                combined += weight * part.predicted.to_numpy()
            np.testing.assert_allclose(combined, fold_predictions.predicted.to_numpy(), rtol=1e-8, atol=1e-10)

            configuration = next(item for item in configurations if item['target'] == target and item['split'] == split_id)
            for component in configuration['components']:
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
        report['targets'][target] = {
            'records': len(space.y), 'unique_molecules': len(set(space.groups)),
            'outer_folds': len(target_metrics), 'predictions': len(target_predictions),
            'candidate_rows': len(target_candidates),
            'curated_target_and_canonical_order_recalculated': True,
            'grouped_partitions_recalculated': True, 'metrics_recalculated': True,
            'ensemble_predictions_recalculated': True,
            'training_fold_feature_selection_recalculated': True,
        }
    report['boundary'] = 'Numerical, provenance and grouping integrity only; no scaffold-separated or external validation claim.'
    (result_dir / 'validation_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
