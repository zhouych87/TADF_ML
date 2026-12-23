"""Fully nested LOOCV with training-only 3-fold GroupKFold inner-MSE HPO (Tables S6/S7).

Portable version of the node18 script archived at
`optedcode/results/wlem_extratrees_loo_inner_mse_hpo/run_loo_inner_mse.py` and
`optedcode/results/gap_xgboost_loo_inner_mse_hpo/run_loo_inner_mse.py`.
Outer loop: leave-one-molecule-out (192 emission or 184 gap folds).
Inner loop on the N-1 training molecules ONLY: 3-fold GroupKFold grouped by
canonical molecule, mean inner MSE over 8 predeclared RDKit candidates.
"""
import os
for _var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_var] = '1'

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import json
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'optedcode'))

G_SPACE = None
G_CANDIDATES = None


def et_candidates():
    specs = [
        ('f_regression', 20, 1.0, 0.3, 10), ('f_regression', 40, 1.0, 0.5, 12),
        ('f_regression', 80, 1.0, 0.7, None), ('extra_trees', 20, 0.9, 0.3, 12),
        ('extra_trees', 40, 0.9, 0.5, 16), ('extra_trees', 80, 0.9, 0.7, None),
        ('f_regression', 40, 0.8, 0.4, 8), ('extra_trees', 40, 1.0, 0.6, 20),
    ]
    result = []
    for method, k, corr, mf, depth in specs:
        result.append({
            'select__blocks': ('RDKit',), 'select__sl': None, 'select__nsc': None,
            'select__method': method, 'select__k': k, 'select__corr_threshold': corr,
            'model__config': {'algorithm': 'ExtraTrees', 'params': {
                'n_estimators': 200, 'max_features': mf, 'max_depth': depth,
                'min_samples_leaf': 1, 'min_samples_split': 2}},
        })
    assert len(result) == 8
    return result


def xgb_candidates():
    specs = [
        ('f_regression', 20, 0.95, 200, 0.05, 3), ('f_regression', 40, 0.95, 300, 0.05, 4),
        ('f_regression', 80, 0.95, 200, 0.10, 3), ('mutual_info', 20, 0.9, 300, 0.05, 3),
        ('mutual_info', 40, 0.9, 400, 0.05, 4), ('mutual_info', 80, 0.9, 200, 0.10, 2),
        ('f_regression', 40, 0.8, 400, 0.03, 5), ('mutual_info', 60, 1.0, 300, 0.08, 4),
    ]
    result = []
    for method, k, corr, n_est, lr, depth in specs:
        result.append({
            'select__blocks': ('RDKit',), 'select__sl': None, 'select__nsc': None,
            'select__method': method, 'select__k': k, 'select__corr_threshold': corr,
            'model__config': {'algorithm': 'XGBoost', 'params': {
                'n_estimators': n_est, 'learning_rate': lr, 'max_depth': depth, 'min_child_weight': 1.0,
                'subsample': 0.8, 'colsample_bytree': 0.8, 'reg_lambda': 5.0, 'reg_alpha': 0.0}},
        })
    assert len(result) == 8
    return result


def one_outer(i):
    started = time.time()
    space = G_SPACE
    candidates = G_CANDIDATES
    rows = np.arange(len(space.y), dtype=int)
    outer_train = rows[rows != i]
    fold_scores = np.zeros(len(candidates), dtype=float)
    inner_splits = list(GroupKFold(n_splits=3).split(outer_train, space.y[outer_train], groups=space.groups[outer_train]))
    for c_idx, params in enumerate(candidates):
        fold_mse = []
        for it, iv in inner_splits:
            tr_rows = outer_train[it]
            va_rows = outer_train[iv]
            pipe = make_raw_pipeline(space, SEED + i * 100 + c_idx).set_params(**params)
            pipe.fit(tr_rows, space.y[tr_rows])
            pred = pipe.predict(va_rows)
            fold_mse.append(mean_squared_error(space.y[va_rows], pred))
        fold_scores[c_idx] = float(np.mean(fold_mse))
    best_idx = int(np.argmin(fold_scores))
    best_params = candidates[best_idx]
    pipe = make_raw_pipeline(space, SEED + i).set_params(**best_params)
    pipe.fit(outer_train, space.y[outer_train])
    pred = float(pipe.predict(np.asarray([i]))[0])
    return {
        'sample': int(i), 'canonical_smiles': space.groups[i], 'observed': float(space.y[i]),
        'predicted': pred, 'best_candidate': best_idx, 'inner_mean_MSE': float(fold_scores[best_idx]),
        'selected_params_json': json.dumps(best_params), 'elapsed_seconds': time.time() - started,
    }


def _init_worker(target, candidates):
    global G_SPACE, G_CANDIDATES, make_raw_pipeline, SEED
    from raw_model_data import RawFeatureSpace, make_raw_pipeline as _mrp
    from optimize_random10 import GENERATED, SEED as _SEED
    make_raw_pipeline = _mrp
    SEED = _SEED
    G_SPACE = RawFeatureSpace(target, generated_dir=GENERATED)
    G_CANDIDATES = candidates


def run_target(target, algorithm, candidates, out_dir, max_workers):
    from raw_model_data import RawFeatureSpace
    from optimize_random10 import GENERATED
    from optimize import metrics
    started_all = time.time()
    space = RawFeatureSpace(target, generated_dir=GENERATED)
    n = len(space.y)
    target_name = 'emission' if target == 'emission' else 'gap'

    records = []
    with ProcessPoolExecutor(max_workers=max_workers, initializer=_init_worker, initargs=(target, candidates)) as executor:
        futures = {executor.submit(one_outer, i): i for i in range(n)}
        for done, future in enumerate(as_completed(futures), 1):
            records.append(future.result())
            if done % 20 == 0 or done == n:
                print(target_name, 'completed outer folds', done, '/', n, 'elapsed', round(time.time() - started_all, 1), flush=True)
                pd.DataFrame(sorted(records, key=lambda r: r['sample'])).to_csv(out_dir / f'{target_name}_predictions_partial.csv', index=False)
    records = sorted(records, key=lambda r: r['sample'])
    pred = np.array([r['predicted'] for r in records])
    obs = np.array([r['observed'] for r in records])
    summary = metrics(obs, pred)
    summary.update({
        'target': target_name, 'model_family': algorithm, 'n_samples': n,
        'n_outer_LOO_folds': n, 'inner_CV': '3-fold GroupKFold by canonical molecule',
        'selection_metric': 'minimum mean inner MSE',
        'candidate_count_per_outer_fold': len(candidates),
        'total_candidate_fits_including_refit': n * (len(candidates) * 3 + 1),
        'mean_selected_inner_MSE': float(np.mean([r['inner_mean_MSE'] for r in records])),
        'elapsed_seconds': time.time() - started_all,
        'leakage_control': 'For each outer LOO fold, feature selection, scaling and HPO use only the remaining molecules; the held-out molecule is never used to select or fit.',
    })
    pd.DataFrame(records).to_csv(out_dir / f'{target_name}_loo_inner_mse_predictions.csv', index=False)
    pd.DataFrame([summary]).to_csv(out_dir / f'{target_name}_loo_inner_mse_summary.csv', index=False)
    (out_dir / f'{target_name}_loo_inner_mse_candidates.json').write_text(json.dumps(candidates, indent=2), encoding='utf-8')
    (out_dir / f'{target_name}_loo_inner_mse_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print('FINAL', json.dumps(summary, indent=2), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'reproduced_outputs' / 'loo_inner_mse')
    args = parser.parse_args()
    OUT = args.output_dir.resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    all_summary = [
        run_target('emission', 'ExtraTrees', et_candidates(), OUT, args.workers),
        run_target('gap', 'XGBoost', xgb_candidates(), OUT, args.workers),
    ]
    (OUT / 'all_summary.json').write_text(json.dumps(all_summary, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
