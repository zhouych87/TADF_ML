"""Split random10 results into minimal wlem and delta_EST CSV files."""
from pathlib import Path
import argparse
import json
import re

import numpy as np
import pandas as pd

from data_registry import ROOT

COLUMNS = [
    'record_type', 'descriptor_types', 'descriptor_generation', 'sl', 'nsc',
    'feature_selection_method', 'k', 'corr_threshold', 'model', 'model_params', 'ensemble_weight',
    'train_CV_R2', 'train_CV_MAE', 'train_CV_RMSE', 'test_R2', 'test_MAE', 'test_RMSE',
]


def compact_params(value, record_type):
    if record_type != 'candidate' or not value:
        return ''
    return json.dumps(json.loads(value), ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def ensemble_model(value):
    components = json.loads(value) if value else []
    return ' + '.join(f"{item['algorithm']}({float(item['weight']):.3f})" for item in components)


def ensemble_sl_nsc(value):
    if value is None or pd.isna(value) or not str(value).strip():
        return '', ''
    pairs = re.findall(r'sL=([^,;]+),nsc=([^;]+)', str(value))
    sl = ';'.join(dict.fromkeys(pair[0] for pair in pairs))
    nsc = ';'.join(dict.fromkeys(pair[1] for pair in pairs))
    return sl, nsc


def simplify(frame):
    rows = []
    for source in frame.itertuples():
        record_type = {'candidate': 'candidate', 'train_mean_baseline': 'baseline',
                       'final_ensemble': 'ensemble'}[source.record_type]
        sl, nsc = source.sl, source.nsc
        if record_type == 'ensemble':
            sl, nsc = ensemble_sl_nsc(source.opt3d_settings)
        model = source.model_algorithm
        if record_type == 'ensemble':
            model = 'Ensemble: ' + ensemble_model(source.ensemble_components_json)
        descriptor_types = source.descriptor_types
        if record_type == 'baseline':
            descriptor_types = 'N/A'
        rows.append({
            'record_type': record_type,
            'descriptor_types': descriptor_types,
            'descriptor_generation': source.descriptor_generation,
            'sl': sl, 'nsc': nsc,
            'feature_selection_method': source.feature_selection_method,
            'k': source.requested_k, 'corr_threshold': source.correlation_threshold,
            'model': model, 'model_params': compact_params(source.model_params_json, record_type),
            'ensemble_weight': source.ensemble_weight,
            'train_CV_R2': source.inner_cv_mean_r2,
            'train_CV_MAE': source.inner_cv_mean_mae,
            'train_CV_RMSE': np.sqrt(float(source.inner_cv_mean_mse)),
            'test_R2': source.outer_r2, 'test_MAE': source.outer_mae, 'test_RMSE': source.outer_rmse,
        })
    return pd.DataFrame(rows, columns=COLUMNS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--result-dir', default='optedcode/results/random10_final')
    args = parser.parse_args()
    result_dir = Path(args.result_dir)
    if not result_dir.is_absolute():
        result_dir = ROOT / result_dir
    source = pd.read_csv(result_dir / 'result.csv')
    outputs = {'emission': 'wlem_result.csv', 'gap': 'D_EST_result.csv'}
    for target, filename in outputs.items():
        simplified = simplify(source[source.target == target])
        output = result_dir / filename
        simplified.to_csv(output, index=False, encoding='utf-8-sig', lineterminator='\n')
        print(f'{filename}: {len(simplified)} rows, {len(simplified.columns)} columns, '
              f'{output.stat().st_size} bytes')


if __name__ == '__main__':
    main()
