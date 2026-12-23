"""Matched random 80:20 splits using the exact same 8-candidate inner-MSE protocol.

Provides the random-split counterpart for the scaffold-separated R2.4 analysis
(same 8 candidates, same 10 random GroupShuffleSplit splits seed 20261206 as the
main benchmark, inner 3-fold GroupKFold by canonical molecule).
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'reproduction'))
from scaffold_common import et_candidates, xgb_candidates, init_worker, one_split  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'reproduced_outputs' / 'random8_matched')
    args = parser.parse_args()
    OUT = args.output_dir.resolve()
    OUT.mkdir(parents=True, exist_ok=True)

    from raw_model_data import RawFeatureSpace
    from optimize_random10 import GENERATED, random_train_test_splits
    summary_all = {}
    alphas = [0.1, 1.0, 10.0, 100.0, 1000.0]
    for target, label, cands in [('emission', 'RDKit-ExtraTrees', et_candidates()), ('gap', 'RDKit-XGBoost', xgb_candidates())]:
        space = RawFeatureSpace(target, generated_dir=GENERATED)
        groups = np.array(space.groups)
        splits = [(sp, tr, te) for sp, (tr, te) in enumerate(random_train_test_splits(space))]
        results = []
        with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker, initargs=(target, cands, groups.tolist())) as ex:
            futs = {ex.submit(one_split, s): s[0] for s in splits}
            for fut in as_completed(futs):
                results.append(fut.result())
        results.sort(key=lambda r: r[0]['split'])
        df = pd.DataFrame([r[0] for r in results])
        R = space.static['RDKit']
        y = space.y
        d_r2, d_mae, d_rmse, r_r2, r_mae, r_rmse = [], [], [], [], [], []
        pred_rows = []
        for rec, tr_l, te_l, pte_l in results:
            tr, te = np.array(tr_l), np.array(te_l)
            p_d = np.full(len(te), y[tr].mean())
            d_r2.append(r2_score(y[te], p_d)); d_mae.append(mean_absolute_error(y[te], p_d)); d_rmse.append(mean_squared_error(y[te], p_d) ** 0.5)
            best_a, best_mse = None, np.inf
            inner = GroupKFold(n_splits=3)
            for a in alphas:
                mses = []
                for itr, iva in inner.split(R[tr], y[tr], groups=groups[tr]):
                    sc = StandardScaler().fit(R[tr][itr])
                    reg = Ridge(alpha=a).fit(sc.transform(R[tr][itr]), y[tr][itr])
                    mses.append(float(np.mean((y[tr][iva] - reg.predict(sc.transform(R[tr][iva]))) ** 2)))
                if np.mean(mses) < best_mse:
                    best_mse, best_a = np.mean(mses), a
            sc = StandardScaler().fit(R[tr])
            reg = Ridge(alpha=best_a).fit(sc.transform(R[tr]), y[tr])
            pr = reg.predict(sc.transform(R[te]))
            r_r2.append(r2_score(y[te], pr)); r_mae.append(mean_absolute_error(y[te], pr)); r_rmse.append(mean_squared_error(y[te], pr) ** 0.5)
            for i, p1, p2, p3 in zip(te, p_d, pr, pte_l):
                pred_rows.append({'split': rec['split'], 'row_index': int(i), 'canonical_smiles': space.groups[i],
                                  'observed': float(y[i]), 'model_pred': float(p3), 'dummy_pred': float(p1), 'ridge_pred': float(p2)})
        df['dummy_R2'] = d_r2; df['dummy_MAE'] = d_mae; df['dummy_RMSE'] = d_rmse
        df['ridge_R2'] = r_r2; df['ridge_MAE'] = r_mae; df['ridge_RMSE'] = r_rmse
        df.to_csv(OUT / f'{label}_random8_outer_metrics.csv', index=False)
        pd.DataFrame(pred_rows).to_csv(OUT / f'{label}_random8_predictions.csv', index=False)
        prdf = pd.DataFrame(pred_rows)
        r2_chk = [r2_score(g.observed, g.model_pred) for _, g in prdf.groupby('split')]
        assert abs(np.mean(r2_chk) - df.test_R2.mean()) < 1e-10
        summ = {
            'model': label, 'n_samples': len(y), 'protocol': '10 molecule-grouped random 80/20 splits (GroupShuffleSplit seed 20261206); inner 3-fold GroupKFold MSE over same 8 candidates; refit on outer-train',
            'R2_mean': float(df.test_R2.mean()), 'R2_sd': float(df.test_R2.std(ddof=1)),
            'MAE_mean': float(df.test_MAE.mean()), 'MAE_sd': float(df.test_MAE.std(ddof=1)),
            'RMSE_mean': float(df.test_RMSE.mean()), 'RMSE_sd': float(df.test_RMSE.std(ddof=1)),
            'train_R2_mean': float(df.train_R2.mean()), 'repeated_split_pooled_R2': float(r2_score(prdf.observed, prdf.model_pred)),
            'dummy_R2_mean': float(np.mean(d_r2)), 'dummy_R2_sd': float(np.std(d_r2, ddof=1)), 'dummy_MAE_mean': float(np.mean(d_mae)), 'dummy_RMSE_mean': float(np.mean(d_rmse)),
            'ridge_R2_mean': float(np.mean(r_r2)), 'ridge_R2_sd': float(np.std(r_r2, ddof=1)), 'ridge_MAE_mean': float(np.mean(r_mae)), 'ridge_RMSE_mean': float(np.mean(r_rmse)),
            'per_split_R2': df.test_R2.tolist(), 'per_split_MAE': df.test_MAE.tolist(), 'per_split_RMSE': df.test_RMSE.tolist(),
            'per_split_dummy_R2': d_r2, 'per_split_ridge_R2': r_r2,
            'per_split_dummy_MAE': d_mae, 'per_split_ridge_MAE': r_mae,
            'per_split_dummy_RMSE': d_rmse, 'per_split_ridge_RMSE': r_rmse,
        }
        (OUT / f'{label}_summary.json').write_text(json.dumps(summ, indent=2), encoding='utf-8')
        summary_all[label] = summ
        print(label, {k: round(v, 4) for k, v in summ.items() if isinstance(v, float)}, flush=True)
    (OUT / 'all_random8_summary.json').write_text(json.dumps(summary_all, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
