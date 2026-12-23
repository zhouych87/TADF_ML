"""Select wlem candidates by maximum inner-CV R2 from existing coarse/fine grids."""
from pathlib import Path
import hashlib
import json
import platform
import sys

import numpy as np
import pandas as pd
import sklearn

from data_registry import ROOT
from optimize import json_default, metrics
from optimize_random10 import SEED, GENERATED, random_train_test_splits
from raw_model_data import RawFeatureSpace, make_raw_pipeline

RESULTS = ROOT / 'optedcode' / 'results'
COARSE = RESULTS / 'wlem_extratrees_grid_coarse'
FINE = RESULTS / 'wlem_extratrees_grid_fine'
OUTPUT = RESULTS / 'wlem_extratrees_inner_r2'


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(params):
    return json.dumps(params, sort_keys=True, default=json_default)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if list(OUTPUT.glob('*.csv')) + list(OUTPUT.glob('*.jsonl')):
        raise FileExistsError(f'Output contains results: {OUTPUT}')
    generation = json.loads((GENERATED / 'generation_manifest.json').read_text(encoding='utf-8'))
    assert generation['completed'] and generation['target_records']['emission'] == 192
    assert generation['source_hashes']['data/wlem_clean.csv'] == sha256(ROOT / 'data' / 'wlem_clean.csv')
    frames = []
    for source, directory in [('coarse', COARSE), ('fine', FINE)]:
        frame = pd.read_csv(directory / 'inner_candidate_scores.csv')
        frame['source'] = source
        frame['source_candidate'] = frame['candidate']
        frames.append(frame)
    candidates = pd.concat(frames, ignore_index=True)
    candidates['canonical_params'] = candidates['params_json'].map(lambda value: canonical(json.loads(value)))
    candidate_rows = []
    space = RawFeatureSpace('emission', generated_dir=GENERATED)
    rows = np.arange(len(space.y))
    splits = random_train_test_splits(space)
    metric_rows, prediction_rows, partition_rows, config_rows = [], [], [], []
    for split_id, (train, test) in enumerate(splits):
        split_candidates = candidates[candidates.split == split_id].copy()
        unique = {}
        for _, row in split_candidates.iterrows():
            key = row['canonical_params']
            if key in unique:
                previous = unique[key]
                np.testing.assert_allclose(
                    [previous['inner_mse'], previous['inner_mae'], previous['inner_r2']],
                    [row['inner_mse'], row['inner_mae'], row['inner_r2']], rtol=1e-10, atol=1e-9)
                previous['source'] = previous['source'] + '|' + row['source']
                continue
            unique[key] = row.to_dict()
        deduplicated = list(unique.values())
        best_index = max(range(len(deduplicated)), key=lambda i: (
            deduplicated[i]['inner_r2'], -deduplicated[i]['inner_mse'],
            deduplicated[i]['source'] == 'coarse', -deduplicated[i]['source_candidate']))
        best = deduplicated[best_index]
        for index, item in enumerate(deduplicated):
            candidate_rows.append({
                'split': split_id, 'candidate': index, 'stages': item['source'],
                'inner_R2': item['inner_r2'], 'inner_MSE': item['inner_mse'], 'inner_MAE': item['inner_mae'],
                'selected': index == best_index, 'params_json': item['canonical_params'],
            })
        params = json.loads(best['canonical_params'])
        pipeline = make_raw_pipeline(space, SEED + split_id).set_params(**params)
        pipeline.fit(rows[train], space.y[train])
        train_prediction = pipeline.predict(rows[train])
        test_prediction = pipeline.predict(rows[test])
        train_metric = metrics(space.y[train], train_prediction)
        test_metric = metrics(space.y[test], test_prediction)
        record = {
            'split': split_id, 'split_number': split_id + 1, 'n_train': len(train), 'n_test': len(test),
            'train_R2': train_metric['r2'], 'train_MAE': train_metric['mae'], 'train_RMSE': train_metric['rmse'],
            'test_R2': test_metric['r2'], 'test_MAE': test_metric['mae'], 'test_RMSE': test_metric['rmse'],
            'best_inner_R2': best['inner_r2'], 'best_inner_MSE': best['inner_mse'],
            'best_inner_MAE': best['inner_mae'], 'best_candidate': best_index,
            'candidate_count': len(deduplicated),
        }
        metric_rows.append(record)
        partition_rows.append({'split': split_id, 'train_indices': ','.join(map(str, train)),
                               'test_indices': ','.join(map(str, test))})
        for row_index, group, observed, predicted in zip(test, space.groups[test], space.y[test], test_prediction):
            prediction_rows.append({'split': split_id, 'row_index': int(row_index), 'canonical_smiles': group,
                                    'observed': float(observed), 'predicted': float(predicted)})
        config_rows.append({
            'split': split_id, 'model_seed': SEED + split_id, 'best_candidate': best_index,
            'best_params': params, 'selected_descriptors': pipeline.named_steps['select'].selected_features_,
            'outer': record, 'selection_metric': 'maximum inner-CV R2',
        })
        print(f"INNER_R2 split={split_id + 1}/10 inner_R2={best['inner_r2']:.4f} "
              f"test_R2={record['test_R2']:.4f} candidate={best_index}/{len(deduplicated)}", flush=True)
    pd.DataFrame(candidate_rows).to_csv(OUTPUT / 'candidate_inner_r2_union.csv', index=False)
    pd.DataFrame(metric_rows).to_csv(OUTPUT / 'outer_metrics.csv', index=False)
    pd.DataFrame(prediction_rows).to_csv(OUTPUT / 'outer_predictions.csv', index=False)
    pd.DataFrame(partition_rows).to_csv(OUTPUT / 'outer_test_partitions.csv', index=False)
    (OUTPUT / 'selected_configurations.jsonl').write_text(
        '\n'.join(json.dumps(row, default=json_default) for row in config_rows), encoding='utf-8')
    manifest = {
        'stage': 'inner_r2_selection', 'seed': SEED, 'target': 'emission', 'completed': True,
        'records': 192, 'unique_molecules': 192, 'model_family': 'ExtraTrees',
        'selection_metric': 'maximum inner-CV R2; existing 3-fold GroupKFold scores; outer test not used for selection',
        'candidate_counts': {str(row['split']): int(row['candidate_count']) for row in metric_rows},
        'source_hashes': {'coarse_inner_candidate_scores.csv': sha256(COARSE / 'inner_candidate_scores.csv'),
                          'fine_inner_candidate_scores.csv': sha256(FINE / 'inner_candidate_scores.csv')},
        'max_splits': None, 'partial_evaluation': False, 'generation_manifest': generation,
        'python': sys.version, 'platform': platform.platform(), 'numpy': np.__version__,
        'pandas': pd.__version__, 'scikit_learn': sklearn.__version__,
        'code_hashes': {name: sha256(ROOT / 'optedcode' / name) for name in [
            'optimize.py', 'optimize_random10.py', 'select_wlem_inner_r2_from_grids.py',
            'raw_model_data.py', 'model_zoo.py', 'random10_stable_models.py',
            'generate_opt3d.py', 'opt3d_core.py']},
        'boundary': ('Outer test partitions do not select candidates. Model-family focusing and grid development '
                     'were post hoc on repeated splits; this is not independent external validation.'),
    }
    (OUTPUT / 'run_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(f'Completed: {OUTPUT}', flush=True)


if __name__ == '__main__':
    main()
