"""Validate result.csv parameters, descriptor metadata and saved metrics."""
from pathlib import Path
import argparse
import json
import math

import numpy as np
import pandas as pd

from data_registry import ROOT
from optimize import metrics
from export_random10_results import DESCRIPTOR_GENERATION, representation_type, opt3d_setting


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


def close(actual, expected):
    np.testing.assert_allclose(float(actual), float(expected), rtol=1e-10, atol=1e-12)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--result-dir', default='optedcode/results/random10_final')
    args = parser.parse_args()
    result_dir = Path(args.result_dir)
    if not result_dir.is_absolute():
        result_dir = ROOT / result_dir
    result = pd.read_csv(result_dir / 'result.csv', encoding='utf-8-sig', keep_default_na=False)
    candidates = pd.read_csv(result_dir / 'inner_candidate_scores.csv')
    outer = pd.read_csv(result_dir / 'outer_metrics.csv')
    component_predictions = pd.read_csv(result_dir / 'component_outer_predictions.csv')
    configurations = jsonl(result_dir / 'selected_configurations.jsonl')
    assert len(result) == 1430 and result.record_id.is_unique
    assert result.record_type.value_counts().to_dict() == {
        'candidate': 1400, 'final_ensemble': 20, 'train_mean_baseline': 10}
    assert not any('selected_descriptor' in column or 'descriptor_value' in column for column in result.columns)
    exported_candidates = result[result.record_type == 'candidate'].copy()
    numeric = ['candidate', 'rank_mse', 'sl', 'nsc', 'opt3d_channels', 'requested_k',
               'correlation_threshold', 'ensemble_weight', 'outer_r2', 'outer_mae', 'outer_rmse']
    for column in numeric:
        exported_candidates[column] = pd.to_numeric(exported_candidates[column], errors='coerce')
    merged = exported_candidates.merge(candidates, on=['target', 'split', 'candidate'],
                                       suffixes=('_export', '_source'), validate='one_to_one')
    assert len(merged) == 1400

    for row in merged.itertuples():
        params = json.loads(row.full_params_json)
        assert params == json.loads(row.params_json)
        assert row.rank_mse_export == row.rank_mse_source
        close(row.inner_cv_mean_mse, row.inner_mse)
        close(row.inner_cv_mean_mae, row.inner_mae)
        close(row.inner_cv_mean_r2, row.inner_r2)
        close(row.inner_cv_mean_rmse, math.sqrt(row.inner_mse))
        assert row.model_algorithm == params['model__config']['algorithm']
        assert json.loads(row.model_params_json) == params['model__config'].get('params', {})
        blocks = list(params['select__blocks'])
        assert row.descriptor_types == '+'.join(blocks)
        assert row.representation_type == representation_type(blocks)
        assert row.descriptor_generation == '；'.join(DESCRIPTOR_GENERATION[block] for block in blocks)
        assert row.feature_selection_method == params['select__method']
        assert row.requested_k == params['select__k']
        close(row.correlation_threshold, params['select__corr_threshold'])
        if params['select__sl'] is None:
            assert pd.isna(row.sl) and pd.isna(row.nsc) and row.opt3d_settings == ''
        else:
            close(row.sl, params['select__sl'])
            close(row.nsc, params['select__nsc'])
            assert row.opt3d_settings == opt3d_setting(params['select__sl'], params['select__nsc'])
            assert row.opt3d_channels == 8 and row.opt3d_protocol

    for configuration in configurations:
        target, split_id = configuration['target'], configuration['split']
        split_rows = result[(result.target == target) & (result.split == split_id)].copy()
        for component in configuration['components']:
            candidate_id = component['candidate_index']
            if candidate_id >= 0:
                row = split_rows[(split_rows.record_type == 'candidate') &
                                 (pd.to_numeric(split_rows.candidate, errors='coerce') == candidate_id)].iloc[0]
            else:
                assert component['algorithm'] == 'TrainMean'
                row = split_rows[split_rows.record_type == 'train_mean_baseline'].iloc[0]
            assert str(row.selected_for_ensemble) == 'True'
            close(row.ensemble_weight, component['weight'])
            part = component_predictions[(component_predictions.target == target) &
                                         (component_predictions.split == split_id) &
                                         (component_predictions.component == component['component'])]
            expected = metrics(part.observed, part.predicted)
            close(row.outer_r2, expected['r2'])
            close(row.outer_mae, expected['mae'])
            close(row.outer_rmse, expected['rmse'])

        ensemble = split_rows[split_rows.record_type == 'final_ensemble'].iloc[0]
        expected_outer = outer[(outer.target == target) & (outer.split == split_id)].iloc[0]
        close(ensemble.outer_r2, expected_outer.r2)
        close(ensemble.outer_mae, expected_outer.mae)
        close(ensemble.outer_rmse, expected_outer.rmse)
        close(ensemble.inner_oof_mse, configuration['blended_inner_oof_mse'])
        component_summary = json.loads(ensemble.ensemble_components_json)
        assert len(component_summary) == int(float(ensemble.ensemble_component_count))
        close(sum(item['weight'] for item in component_summary), 1.0)
        nonzero = [component for component in configuration['components'] if component['weight'] > 1e-8]
        settings = list(dict.fromkeys(opt3d_setting(component['sl'], component['nsc'])
                                      for component in nonzero if component['sl'] is not None))
        assert ensemble.opt3d_settings == ';'.join(settings)

    unselected = exported_candidates[exported_candidates.selected_for_ensemble.astype(str) == 'False']
    assert unselected[['outer_r2', 'outer_mae', 'outer_rmse', 'ensemble_weight']].isna().all().all()
    print(json.dumps({
        'status': 'passed', 'rows': len(result), 'columns': len(result.columns),
        'candidate_rows': 1400, 'baseline_rows': 10, 'final_ensemble_rows': 20,
        'descriptor_values_or_names_exported': False,
        'descriptor_types_generation_and_opt3d_settings_checked': True,
        'candidate_parameters_and_inner_metrics_checked': True,
        'selected_component_and_ensemble_outer_metrics_recalculated': True,
        'file_size_bytes': (result_dir / 'result.csv').stat().st_size,
    }, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
