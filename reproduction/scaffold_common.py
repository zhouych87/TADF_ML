"""Shared candidate pools and worker routines for the 8-candidate MSE protocols.

Identical to the pools used in the nested LOOCV (Tables S6/S7 and Table S15) and in
the 10-split scaffold-separated / matched random 80:20 inner-MSE validation.
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'

import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'optedcode'))

G_SPACE = None
G_CANDS = None
G_GROUPS = None


def et_candidates():
    specs = [
        ('f_regression', 20, 1.0, 0.3, 10), ('f_regression', 40, 1.0, 0.5, 12),
        ('f_regression', 80, 1.0, 0.7, None), ('extra_trees', 20, 0.9, 0.3, 12),
        ('extra_trees', 40, 0.9, 0.5, 16), ('extra_trees', 80, 0.9, 0.7, None),
        ('f_regression', 40, 0.8, 0.4, 8), ('extra_trees', 40, 1.0, 0.6, 20),
    ]
    return [{
        'select__blocks': ('RDKit',), 'select__sl': None, 'select__nsc': None,
        'select__method': method, 'select__k': k, 'select__corr_threshold': corr,
        'model__config': {'algorithm': 'ExtraTrees', 'params': {
            'n_estimators': 200, 'max_features': mf, 'max_depth': depth,
            'min_samples_leaf': 1, 'min_samples_split': 2}},
    } for method, k, corr, mf, depth in specs]


def xgb_candidates():
    specs = [
        ('f_regression', 20, 0.95, 200, 0.05, 3), ('f_regression', 40, 0.95, 300, 0.05, 4),
        ('f_regression', 80, 0.95, 200, 0.10, 3), ('mutual_info', 20, 0.9, 300, 0.05, 3),
        ('mutual_info', 40, 0.9, 400, 0.05, 4), ('mutual_info', 80, 0.9, 200, 0.10, 2),
        ('f_regression', 40, 0.8, 400, 0.03, 5), ('mutual_info', 60, 1.0, 300, 0.08, 4),
    ]
    return [{
        'select__blocks': ('RDKit',), 'select__sl': None, 'select__nsc': None,
        'select__method': method, 'select__k': k, 'select__corr_threshold': corr,
        'model__config': {'algorithm': 'XGBoost', 'params': {
            'n_estimators': n_est, 'learning_rate': lr, 'max_depth': depth, 'min_child_weight': 1.0,
            'subsample': 0.8, 'colsample_bytree': 0.8, 'reg_lambda': 5.0, 'reg_alpha': 0.0}},
    } for method, k, corr, n_est, lr, depth in specs]


def init_worker(target, candidates, groups):
    global G_SPACE, G_CANDS, G_GROUPS
    from raw_model_data import RawFeatureSpace
    from optimize_random10 import GENERATED
    G_SPACE = RawFeatureSpace(target, generated_dir=GENERATED)
    G_CANDS = candidates
    G_GROUPS = np.array(groups)


def one_split(task):
    from raw_model_data import make_raw_pipeline
    from optimize_random10 import SEED
    sp, tr, te = task
    t0 = time.time()
    tr, te = np.asarray(tr), np.asarray(te)
    y = G_SPACE.y
    inner_splits = list(GroupKFold(n_splits=3).split(tr, y[tr], groups=G_GROUPS[tr]))
    scores = []
    for c_idx, params in enumerate(G_CANDS):
        mses = []
        for it, iv in inner_splits:
            tr_r, va_r = tr[it], tr[iv]
            pipe = make_raw_pipeline(G_SPACE, SEED + sp * 100 + c_idx).set_params(**params)
            pipe.fit(tr_r, y[tr_r])
            pred = pipe.predict(va_r)
            mses.append(float(np.mean((y[va_r] - pred) ** 2)))
        scores.append(float(np.mean(mses)))
    best = int(np.argmin(scores))
    pipe = make_raw_pipeline(G_SPACE, SEED + sp).set_params(**G_CANDS[best])
    pipe.fit(tr, y[tr])
    ptr = pipe.predict(tr)
    pte = pipe.predict(te)
    rec = {
        'split': sp, 'n_train': int(len(tr)), 'n_test': int(len(te)),
        'n_train_scaffolds': int(len(set(G_GROUPS[tr]))), 'n_test_scaffolds': int(len(set(G_GROUPS[te]))),
        'best_candidate': best, 'inner_mean_MSE': scores[best],
        'train_R2': r2_score(y[tr], ptr), 'test_R2': r2_score(y[te], pte),
        'test_MAE': mean_absolute_error(y[te], pte), 'test_RMSE': mean_squared_error(y[te], pte) ** 0.5,
        'selected_params_json': json.dumps(G_CANDS[best], default=list),
        'elapsed_s': time.time() - t0,
    }
    return rec, tr.tolist(), te.tolist(), pte.tolist()
