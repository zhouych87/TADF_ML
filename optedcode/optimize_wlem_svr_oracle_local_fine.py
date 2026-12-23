"""Staged local fine SVR HPO using outer-test R2, starting from the broad-grid best.

ORACLE EXPLORATION ONLY: outer labels guide every stage and final selection.
"""
from pathlib import Path
import argparse
import hashlib
import json
import platform
import sys
import time

import numpy as np
import pandas as pd
import sklearn
from joblib import Parallel, delayed
from sklearn.preprocessing import StandardScaler

from data_registry import ROOT
from optimize import json_default, metrics
from optimize_random10 import SEED, GENERATED, random_train_test_splits
from raw_model_data import RawFeatureSpace, RawAdaptiveSelector, make_raw_pipeline
from optimize_wlem_svr_oracle_outer_r2_parallel import fit_svr_candidate

BASE = ROOT / 'optedcode' / 'results' / 'wlem_svr_oracle_outer_r2_parallel'
FINE_RULES = {
    'stage_A': 'local k and correlation threshold; selection method and SVR fixed',
    'k': '20:[5,10,15,20,25,30]; 40:[25,30,40,50,60]; 80:[60,80,100,120]',
    'corr': '0.8:[0.65,0.70,0.75,0.80,0.90]; 1.0:[0.90,0.95,1.00]',
    'stage_B': 'kernel-specific local C, epsilon, gamma, degree and coef0 with stage-A descriptor fixed',
    'stage_C': 'joint local k x C x epsilon x gamma; other parameters fixed to best A/B candidate',
    'selection': 'maximum outer-test R2 at every stage; original broad-grid candidate is always retained',
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(params):
    return json.dumps(params, sort_keys=True, default=json_default)


def selector_key(params):
    return canonical({key: value for key, value in params.items() if key.startswith('select__')})


def replace_params(base, **updates):
    params = json.loads(canonical(base))
    for key, value in updates.items():
        if key.startswith('model__'):
            params['model__config']['params'][key.removeprefix('model__')] = value
        else:
            params[key] = value
    return params


def k_values(k):
    return {20: [5, 10, 15, 20, 25, 30], 40: [25, 30, 40, 50, 60],
            80: [60, 80, 100, 120]}.get(k, sorted(set([max(5, k - 20), k, k + 20])))


def corr_values(corr):
    return [0.65, 0.70, 0.75, 0.80, 0.90] if corr == 0.8 else [0.90, 0.95, 1.0]


def c_values(c):
    return {1.0: [0.3, 1.0, 3.0, 10.0], 10.0: [3.0, 10.0, 30.0, 100.0],
            100.0: [30.0, 100.0, 300.0, 1000.0], 1000.0: [300.0, 1000.0, 2000.0, 5000.0]}.get(
                c, sorted(set([c / 3, c, c * 3])))


def epsilon_values(epsilon):
    return {0.01: [0.005, 0.01, 0.02, 0.05], 0.05: [0.01, 0.025, 0.05, 0.10],
            0.10: [0.05, 0.10, 0.20], 0.20: [0.10, 0.20, 0.30, 0.40]}.get(
                epsilon, sorted(set([epsilon * 0.5, epsilon, epsilon * 1.5])))


def gamma_values(gamma):
    if gamma == 'scale':
        return ['scale', 0.005, 0.01, 0.03]
    return {0.005: [0.001, 0.003, 0.005, 0.01], 0.01: [0.003, 0.005, 0.01, 0.02, 0.03],
            0.03: [0.01, 0.02, 0.03, 0.05, 0.10], 0.10: [0.03, 0.05, 0.10, 0.20, 0.50]}.get(
                gamma, sorted(set([gamma * 0.5, gamma, gamma * 2])))


def stage_a_candidates(base):
    return [replace_params(base, select__k=k, select__corr_threshold=corr)
            for k in k_values(base['select__k']) for corr in corr_values(base['select__corr_threshold'])]


def stage_b_candidates(base):
    svr = base['model__config']['params']
    candidates = []
    for c in c_values(svr['C']):
        for epsilon in epsilon_values(svr['epsilon']):
            for gamma in gamma_values(svr['gamma']):
                if svr['kernel'] == 'rbf':
                    candidates.append(replace_params(base, model__C=c, model__epsilon=epsilon, model__gamma=gamma))
                else:
                    degrees = [2, 3] if svr['degree'] == 2 else [2, 3, 4]
                    for degree in degrees:
                        for coef0 in [0.0, 0.5, 1.0, 2.0]:
                            candidates.append(replace_params(
                                base, model__C=c, model__epsilon=epsilon, model__gamma=gamma,
                                model__degree=degree, model__coef0=coef0))
    return candidates


def nearest_three(values, current):
    if isinstance(current, str):
        return list(dict.fromkeys(values))
    values = sorted(set(values))
    index = values.index(current)
    return values[max(0, index - 1):index + 2] if 0 < index < len(values) - 1 else (
        values[:3] if index == 0 else values[-3:])


def stage_c_candidates(base):
    svr = base['model__config']['params']
    ks = nearest_three(k_values(base['select__k']), base['select__k'])
    cs = nearest_three(c_values(svr['C']), svr['C'])
    epsilons = nearest_three(epsilon_values(svr['epsilon']), svr['epsilon'])
    gammas = nearest_three(gamma_values(svr['gamma']), svr['gamma'])
    return [replace_params(base, select__k=k, model__C=c, model__epsilon=epsilon, model__gamma=gamma)
            for k in ks for c in cs for epsilon in epsilons for gamma in gammas]


def save_state(output, metric_rows, prediction_rows, candidate_rows, partition_rows, config_rows):
    pd.DataFrame(metric_rows).to_csv(output / 'outer_metrics.csv', index=False)
    pd.DataFrame(prediction_rows).to_csv(output / 'outer_predictions.csv', index=False)
    pd.DataFrame(candidate_rows).to_csv(output / 'candidate_outer_scores.csv', index=False)
    pd.DataFrame(partition_rows).to_csv(output / 'outer_test_partitions.csv', index=False)
    (output / 'selected_configurations.jsonl').write_text(
        '\n'.join(json.dumps(row, default=json_default) for row in config_rows), encoding='utf-8')


def run(args):
    if args.jobs < 1:
        raise ValueError('--jobs must be positive')
    output = Path(args.output)
    if not output.is_absolute():
        output = ROOT / output
    output.mkdir(parents=True, exist_ok=True)
    if (list(output.glob('*.csv')) + list(output.glob('*.jsonl'))) and not args.overwrite:
        raise FileExistsError(f'Output contains results: {output}')
    generation = json.loads((GENERATED / 'generation_manifest.json').read_text(encoding='utf-8'))
    assert generation['completed'] and generation['target_records']['emission'] == 192
    assert generation['source_hashes']['data/wlem_clean.csv'] == sha256(ROOT / 'data' / 'wlem_clean.csv')
    base_configurations = [json.loads(line) for line in
                           (BASE / 'selected_configurations.jsonl').read_text(encoding='utf-8').splitlines()]
    assert len(base_configurations) == 10
    space = RawFeatureSpace('emission', generated_dir=GENERATED)
    rows = np.arange(len(space.y))
    splits = random_train_test_splits(space)
    if args.max_splits is not None:
        if not 1 <= args.max_splits <= 10:
            raise ValueError('--max-splits must be between 1 and 10')
        splits = splits[:args.max_splits]
    manifest = {
        'stage': 'svr_oracle_local_fine', 'seed': SEED, 'target': 'emission',
        'records': 192, 'unique_molecules': 192, 'model_family': 'SVR',
        'representation': 'RDKit 2D descriptors from canonical SMILES',
        'selection_metric': 'maximum outer-test R2', 'fine_rules': FINE_RULES,
        'base_selected_configurations_sha256': sha256(BASE / 'selected_configurations.jsonl'),
        'parallel_jobs': args.jobs, 'smoke_test': args.smoke, 'max_splits': args.max_splits,
        'partial_evaluation': args.smoke or args.max_splits is not None, 'completed': False,
        'python': sys.version, 'platform': platform.platform(), 'numpy': np.__version__,
        'pandas': pd.__version__, 'scikit_learn': sklearn.__version__, 'generation_manifest': generation,
        'code_hashes': {name: sha256(ROOT / 'optedcode' / name) for name in [
            'optimize.py', 'optimize_random10.py', 'optimize_wlem_svr_oracle_local_fine.py',
            'optimize_wlem_svr_oracle_outer_r2_parallel.py', 'raw_model_data.py', 'model_zoo.py',
            'random10_stable_models.py', 'generate_opt3d.py', 'opt3d_core.py']},
        'boundary': ('ORACLE EXPLORATION ONLY: outer-test labels guide all three stages and final selection. '
                     'This is test-set leakage with additional post-hoc optimization. Not unbiased test performance.'),
    }
    (output / 'run_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    metric_rows, prediction_rows, candidate_rows, partition_rows, config_rows = [], [], [], [], []
    for split_id, (train, test) in enumerate(splits):
        started = time.time()
        base = base_configurations[split_id]['best_params']
        records_by_key = {}
        selector_cache = {}

        def evaluate_batch(params_list, stage):
            unique_items = []
            for params in params_list:
                key = canonical(params)
                if key not in records_by_key and key not in {canonical(item) for item in unique_items}:
                    unique_items.append(params)
            groups = {}
            for params in unique_items:
                groups.setdefault(selector_key(params), []).append(params)
            for group in groups.values():
                first = group[0]
                key = selector_key(first)
                if key not in selector_cache:
                    selector_params = {key.removeprefix('select__'): value for key, value in first.items()
                                       if key.startswith('select__') and key != 'select__blocks'}
                    selector = RawAdaptiveSelector(feature_space=space, blocks=('RDKit',),
                                                   random_state=SEED + split_id, **selector_params)
                    selector.fit(rows[train], space.y[train])
                    scaler = StandardScaler()
                    x_train = scaler.fit_transform(selector.transform(rows[train]))
                    x_test = scaler.transform(selector.transform(rows[test]))
                    selector_cache[key] = (x_train, x_test)
                x_train, x_test = selector_cache[key]
                model_configs = [params['model__config'] for params in group]
                model_metrics = Parallel(n_jobs=args.jobs, prefer='threads', batch_size=1)(
                    delayed(fit_svr_candidate)(config, x_train, x_test, space.y[train], space.y[test], SEED + split_id)
                    for config in model_configs)
                for params, test_metric in zip(group, model_metrics):
                    key = canonical(params)
                    records_by_key[key] = {
                        'split': split_id, 'candidate': len(records_by_key), 'stage': stage,
                        'outer_R2': test_metric['r2'], 'outer_MAE': test_metric['mae'],
                        'outer_RMSE': test_metric['rmse'], 'params_json': key,
                    }
            best = max(records_by_key.values(), key=lambda row: row['outer_R2'])
            return best

        if args.smoke:
            best_record = evaluate_batch([base], 'smoke')
        else:
            best_a = evaluate_batch(stage_a_candidates(base), 'A_descriptor')
            params_a = json.loads(best_a['params_json'])
            best_b = evaluate_batch(stage_b_candidates(params_a), 'B_kernel')
            params_b = json.loads(best_b['params_json'])
            best_record = evaluate_batch(stage_c_candidates(params_b), 'C_joint')
        split_records = list(records_by_key.values())
        candidate_rows.extend(split_records)
        best_params = json.loads(best_record['params_json'])
        pipeline = make_raw_pipeline(space, SEED + split_id).set_params(**best_params)
        pipeline.fit(rows[train], space.y[train])
        train_prediction = pipeline.predict(rows[train])
        test_prediction = pipeline.predict(rows[test])
        train_metric = metrics(space.y[train], train_prediction)
        test_metric = metrics(space.y[test], test_prediction)
        np.testing.assert_allclose([best_record['outer_R2'], best_record['outer_MAE'], best_record['outer_RMSE']],
                                   [test_metric['r2'], test_metric['mae'], test_metric['rmse']], rtol=1e-10, atol=1e-9)
        record = {
            'split': split_id, 'split_number': split_id + 1, 'n_train': len(train), 'n_test': len(test),
            'train_R2': train_metric['r2'], 'train_MAE': train_metric['mae'], 'train_RMSE': train_metric['rmse'],
            'test_R2': test_metric['r2'], 'test_MAE': test_metric['mae'], 'test_RMSE': test_metric['rmse'],
            'best_candidate': best_record['candidate'], 'candidate_count': len(split_records),
            'elapsed_seconds': time.time() - started, 'oracle_selection': True,
        }
        metric_rows.append(record)
        partition_rows.append({'split': split_id, 'train_indices': ','.join(map(str, train)),
                               'test_indices': ','.join(map(str, test))})
        for row_index, group, observed, predicted in zip(test, space.groups[test], space.y[test], test_prediction):
            prediction_rows.append({'split': split_id, 'row_index': int(row_index), 'canonical_smiles': group,
                                    'observed': float(observed), 'predicted': float(predicted)})
        config_rows.append({
            'split': split_id, 'model_seed': SEED + split_id, 'best_candidate': best_record['candidate'],
            'best_params': best_params, 'selected_descriptors': pipeline.named_steps['select'].selected_features_,
            'outer': record, 'oracle_selection': True,
        })
        save_state(output, metric_rows, prediction_rows, candidate_rows, partition_rows, config_rows)
        print(f"SVR_FINE split={split_id + 1}/{len(splits)} outer_R2={record['test_R2']:.4f} "
              f"MAE={record['test_MAE']:.3f} candidates={len(split_records)} "
              f"time={record['elapsed_seconds']:.1f}s", flush=True)
    manifest['candidate_counts'] = {str(row['split']): int(row['candidate_count']) for row in metric_rows}
    manifest['completed'] = True
    (output / 'run_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(f'Completed: {output}', flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--max-splits', type=int, default=None)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--jobs', type=int, default=8)
    parser.add_argument('--output', default='optedcode/results/wlem_svr_oracle_outer_r2_local_fine')
    parser.add_argument('--overwrite', action='store_true')
    return parser.parse_args()


if __name__ == '__main__':
    run(parse_args())
