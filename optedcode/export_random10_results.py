"""Export random10 parameters, descriptor metadata and metrics to result.csv.

No descriptor values or individual descriptor names are exported. Descriptor
information is limited to type, generation method, feature-selection settings,
and OPT3D sL/nsc parameters.
"""
from pathlib import Path
import argparse
import json
import math

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from data_registry import ROOT
from optimize import metrics

TARGET_ORDER = {'emission': 0, 'gap': 1}
UNITS = {'emission': 'nm', 'gap': 'eV'}
DESCRIPTOR_GENERATION = {
    'RDKit': 'RDKit2D',
    'Morgan_r1': 'Morgan(r=1,1024bit)',
    'Morgan_r2': 'Morgan(r=2,1024bit)',
    'Morgan_r3': 'Morgan(r=3,1024bit)',
    'OPT3D': 'ETKDGv3+MMFF94s/UFF+OPT3D(8ch)',
    'MACCS': 'MACCS(167bit)',
    'RDKitPath': 'RDKitPath(maxPath=7,1024bit)',
    'AtomPair': 'AtomPair(1024bit)',
    'Torsion': 'TopologicalTorsion(1024bit)',
    'Composition': 'ElementCounts+Composition+Topology',
}


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


def dump(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def mse(y, prediction):
    return float(np.mean((np.asarray(y) - np.asarray(prediction)) ** 2))


def oof_metrics(y, prediction):
    result = metrics(y, prediction)
    return {'inner_oof_mse': mse(y, prediction), 'inner_oof_rmse': result['rmse'],
            'inner_oof_mae': result['mae'], 'inner_oof_r2': result['r2']}


def inner_cv_means(y, train, inner, oof_by_row):
    fold_metrics = []
    for _, valid in inner:
        rows = train[valid]
        prediction = np.asarray([oof_by_row[int(row)] for row in rows])
        observed = y[rows]
        fold_metrics.append({'mse': mse(observed, prediction), **metrics(observed, prediction)})
    return {
        'inner_cv_mean_mse': float(np.mean([item['mse'] for item in fold_metrics])),
        'inner_cv_mean_rmse': float(np.mean([item['rmse'] for item in fold_metrics])),
        'inner_cv_mean_mae': float(np.mean([item['mae'] for item in fold_metrics])),
        'inner_cv_mean_r2': float(np.mean([item['r2'] for item in fold_metrics])),
    }


def representation_type(blocks):
    if 'OPT3D' in blocks:
        return 'OPT3D+static' if len(blocks) > 1 else 'OPT3D'
    return 'static' if len(blocks) == 1 else 'static_combined'


def opt3d_setting(sl, nsc):
    return f'sL={float(sl):g},nsc={int(nsc)}'


def base_row(target, split_id, record_type, outer_row, configuration):
    return {
        'record_id': '', 'record_type': record_type, 'target': target, 'target_unit': UNITS[target],
        'split': split_id, 'split_number': split_id + 1, 'candidate': np.nan, 'component': np.nan,
        'rank_mse': np.nan, 'n_train': int(outer_row.n_train), 'n_test': int(outer_row.n_test),
        'representation_type': '', 'descriptor_types': '', 'descriptor_generation': '',
        'opt3d_protocol': '', 'opt3d_channels': np.nan, 'sl': np.nan, 'nsc': np.nan, 'opt3d_settings': '',
        'feature_selection_method': '', 'requested_k': np.nan, 'correlation_threshold': np.nan,
        'model_algorithm': '', 'model_params_json': '{}', 'full_params_json': '{}',
        'ensemble_components_json': '[]', 'selected_for_ensemble': False, 'ensemble_weight': np.nan,
        'ensemble_component_count': np.nan, 'nonzero_ensemble_component_count': np.nan,
        'inner_cv_mean_mse': np.nan, 'inner_cv_mean_rmse': np.nan,
        'inner_cv_mean_mae': np.nan, 'inner_cv_mean_r2': np.nan,
        'inner_oof_mse': np.nan, 'inner_oof_rmse': np.nan, 'inner_oof_mae': np.nan, 'inner_oof_r2': np.nan,
        'outer_r2': np.nan, 'outer_mae': np.nan, 'outer_rmse': np.nan,
        'random_search_seed': configuration['random_search_seed'], 'model_seed': configuration['model_seed'],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--result-dir', default='optedcode/results/random10_final')
    parser.add_argument('--output', default=None, help='Defaults to <result-dir>/result.csv')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    result_dir = Path(args.result_dir)
    if not result_dir.is_absolute():
        result_dir = ROOT / result_dir
    output = Path(args.output) if args.output else result_dir / 'result.csv'
    if not output.is_absolute():
        output = ROOT / output
    if output.exists() and not args.overwrite:
        raise FileExistsError(f'Refusing to overwrite existing file: {output}')

    manifest = json.loads((result_dir / 'run_manifest.json').read_text(encoding='utf-8'))
    assert manifest['completed'] and not manifest['partial_evaluation']
    validation = json.loads((result_dir / 'validation_report.json').read_text(encoding='utf-8'))
    assert validation['status'] == 'passed' and not validation['partial_evaluation']
    candidates = pd.read_csv(result_dir / 'inner_candidate_scores.csv')
    outer = pd.read_csv(result_dir / 'outer_metrics.csv')
    partitions = pd.read_csv(result_dir / 'outer_test_partitions.csv')
    component_predictions = pd.read_csv(result_dir / 'component_outer_predictions.csv')
    inner_oof = pd.read_csv(result_dir / 'ensemble_inner_oof.csv')
    configurations = read_jsonl(result_dir / 'selected_configurations.jsonl')
    assert len(candidates) == 1400 and len(configurations) == len(outer) == 20
    record_map = pd.read_csv(ROOT / manifest['generated_dir'] / 'raw_record_map.csv')
    protocol = manifest['generation_manifest']['protocol']
    target_data = {}
    for target in ['emission', 'gap']:
        records = record_map[(record_map.target == target) & record_map.generation_success].reset_index(drop=True)
        target_data[target] = {'y': records.target_value.to_numpy(dtype=float),
                               'groups': records.canonical_smiles.astype(str).to_numpy()}

    rows_out = []
    for target in ['emission', 'gap']:
        y = target_data[target]['y']
        groups = target_data[target]['groups']
        for split_id in range(10):
            configuration = next(item for item in configurations
                                 if item['target'] == target and item['split'] == split_id)
            outer_row = outer[(outer.target == target) & (outer.split == split_id)].iloc[0]
            partition = partitions[(partitions.target == target) & (partitions.split == split_id)].iloc[0]
            train = np.asarray(list(map(int, partition.train_indices.split(','))), dtype=int)
            test = np.asarray(list(map(int, partition.test_indices.split(','))), dtype=int)
            inner = list(GroupKFold(n_splits=3, shuffle=True, random_state=manifest['seed'] + 100 + split_id)
                         .split(train, y[train], groups[train]))
            config_components = sorted(configuration['components'], key=lambda item: item['component'])
            selected_by_candidate = {item['candidate_index']: item for item in config_components
                                     if item['candidate_index'] >= 0}
            split_candidates = candidates[(candidates.target == target) &
                                          (candidates.split == split_id)].sort_values('candidate')
            expected_count = manifest['inner']['random_configurations'][target]
            assert len(split_candidates) == expected_count
            split_oof = inner_oof[(inner_oof.target == target) & (inner_oof.split == split_id)]
            split_components = component_predictions[(component_predictions.target == target) &
                                                     (component_predictions.split == split_id)]
            oof_predictions = {}
            component_outer_metrics = {}
            for component in config_components:
                component_id = component['component']
                part = split_oof[split_oof.component == component_id].sort_values('row_index')
                np.testing.assert_array_equal(part.row_index.to_numpy(), train)
                oof_predictions[component_id] = part.predicted.to_numpy()
                component_part = split_components[split_components.component == component_id].sort_values('row_index')
                np.testing.assert_array_equal(component_part.row_index.to_numpy(), test)
                component_outer_metrics[component_id] = metrics(component_part.observed, component_part.predicted)

            for candidate_row in split_candidates.itertuples():
                params = json.loads(candidate_row.params_json)
                candidate_id = int(candidate_row.candidate)
                selected_component = selected_by_candidate.get(candidate_id)
                blocks = list(params['select__blocks'])
                model_config = params['model__config']
                sl, nsc = params['select__sl'], params['select__nsc']
                row = base_row(target, split_id, 'candidate', outer_row, configuration)
                row.update({
                    'record_id': f'{target}_split{split_id + 1:02d}_candidate{candidate_id:03d}',
                    'candidate': candidate_id,
                    'component': selected_component['component'] if selected_component is not None else np.nan,
                    'rank_mse': int(candidate_row.rank_mse),
                    'representation_type': representation_type(blocks),
                    'descriptor_types': '+'.join(blocks),
                    'descriptor_generation': '；'.join(DESCRIPTOR_GENERATION[block] for block in blocks),
                    'opt3d_protocol': protocol if 'OPT3D' in blocks else '',
                    'opt3d_channels': 8 if 'OPT3D' in blocks else np.nan,
                    'sl': sl if sl is not None else np.nan, 'nsc': nsc if nsc is not None else np.nan,
                    'opt3d_settings': opt3d_setting(sl, nsc) if 'OPT3D' in blocks else '',
                    'feature_selection_method': params['select__method'],
                    'requested_k': params['select__k'],
                    'correlation_threshold': params['select__corr_threshold'],
                    'model_algorithm': model_config['algorithm'],
                    'model_params_json': dump(model_config.get('params', {})),
                    'full_params_json': dump(params),
                    'selected_for_ensemble': selected_component is not None,
                    'ensemble_weight': selected_component['weight'] if selected_component is not None else np.nan,
                    'inner_cv_mean_mse': float(candidate_row.inner_mse),
                    'inner_cv_mean_rmse': math.sqrt(float(candidate_row.inner_mse)),
                    'inner_cv_mean_mae': float(candidate_row.inner_mae),
                    'inner_cv_mean_r2': float(candidate_row.inner_r2),
                })
                if selected_component is not None:
                    component_id = selected_component['component']
                    row.update(oof_metrics(y[train], oof_predictions[component_id]))
                    component_metric = component_outer_metrics[component_id]
                    row.update({'outer_r2': component_metric['r2'], 'outer_mae': component_metric['mae'],
                                'outer_rmse': component_metric['rmse']})
                    np.testing.assert_allclose(row['inner_oof_mse'], selected_component['single_inner_oof_mse'],
                                               rtol=1e-9, atol=1e-12)
                rows_out.append(row)

            if target == 'gap':
                baseline = next(item for item in config_components if item['algorithm'] == 'TrainMean')
                component_id = baseline['component']
                baseline_oof = oof_predictions[component_id]
                baseline_by_row = {int(row): float(prediction) for row, prediction in zip(train, baseline_oof)}
                row = base_row(target, split_id, 'train_mean_baseline', outer_row, configuration)
                row.update({
                    'record_id': f'{target}_split{split_id + 1:02d}_train_mean_baseline',
                    'candidate': -1, 'component': component_id, 'representation_type': 'not_applicable',
                    'descriptor_types': 'not_applicable', 'descriptor_generation': 'N/A',
                    'feature_selection_method': 'not_applicable', 'model_algorithm': 'TrainMean',
                    'selected_for_ensemble': True, 'ensemble_weight': baseline['weight'],
                    **inner_cv_means(y, train, inner, baseline_by_row), **oof_metrics(y[train], baseline_oof),
                })
                component_metric = component_outer_metrics[component_id]
                row.update({'outer_r2': component_metric['r2'], 'outer_mae': component_metric['mae'],
                            'outer_rmse': component_metric['rmse']})
                rows_out.append(row)

            weights = np.asarray([component['weight'] for component in config_components])
            blended_oof = np.column_stack([oof_predictions[component['component']]
                                           for component in config_components]) @ weights
            blended_by_row = {int(row): float(prediction) for row, prediction in zip(train, blended_oof)}
            component_summary = [{
                'component': component['component'], 'candidate': component['candidate_index'],
                'algorithm': component['algorithm'], 'weight': component['weight'],
                'descriptor_types': component['blocks'], 'sl': component['sl'], 'nsc': component['nsc'],
                'model_params': component['params'].get('model__config', {}).get('params', {}),
            } for component in config_components]
            nonzero_components = [component for component in config_components if component['weight'] > 1e-8]
            ensemble_blocks = list(dict.fromkeys(
                block for component in nonzero_components for block in component['blocks']))
            ensemble_settings = list(dict.fromkeys(
                opt3d_setting(component['sl'], component['nsc']) for component in nonzero_components
                if component['sl'] is not None))
            row = base_row(target, split_id, 'final_ensemble', outer_row, configuration)
            row.update({
                'record_id': f'{target}_split{split_id + 1:02d}_final_ensemble',
                'representation_type': 'ensemble', 'descriptor_types': '+'.join(ensemble_blocks),
                'descriptor_generation': '；'.join(DESCRIPTOR_GENERATION[block] for block in ensemble_blocks),
                'opt3d_protocol': protocol if 'OPT3D' in ensemble_blocks else '',
                'opt3d_channels': 8 if 'OPT3D' in ensemble_blocks else np.nan,
                'opt3d_settings': ';'.join(ensemble_settings),
                'feature_selection_method': 'component_specific',
                'model_algorithm': 'Ensemble', 'model_params_json': dump(component_summary),
                'full_params_json': dump({'components': component_summary}),
                'ensemble_components_json': dump(component_summary), 'selected_for_ensemble': True,
                'ensemble_weight': 1.0, 'ensemble_component_count': len(config_components),
                'nonzero_ensemble_component_count': len(nonzero_components),
                **inner_cv_means(y, train, inner, blended_by_row), **oof_metrics(y[train], blended_oof),
                'outer_r2': float(outer_row.r2), 'outer_mae': float(outer_row.mae), 'outer_rmse': float(outer_row.rmse),
            })
            np.testing.assert_allclose(row['inner_oof_mse'], configuration['blended_inner_oof_mse'],
                                       rtol=1e-9, atol=1e-12)
            rows_out.append(row)
            print(f'Exported {target} split {split_id + 1}/10', flush=True)

    result = pd.DataFrame(rows_out)
    result['_target_order'] = result.target.map(TARGET_ORDER)
    result['_record_order'] = result.record_type.map({'candidate': 0, 'train_mean_baseline': 1, 'final_ensemble': 2})
    result = result.sort_values(['_target_order', 'split', '_record_order', 'candidate'],
                                na_position='last').drop(columns=['_target_order', '_record_order'])
    assert len(result) == 1430 and result.record_id.is_unique
    assert result.record_type.value_counts().to_dict() == {
        'candidate': 1400, 'final_ensemble': 20, 'train_mean_baseline': 10}
    result.to_csv(output, index=False, encoding='utf-8-sig', lineterminator='\n')
    print(f'Wrote {len(result)} rows and {len(result.columns)} columns to {output}', flush=True)


if __name__ == '__main__':
    main()
