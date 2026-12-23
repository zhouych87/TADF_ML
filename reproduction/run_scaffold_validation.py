"""Scaffold-separated 80:20 outer validation with training-only inner-MSE HPO (R2.4).

10 GroupShuffleSplit splits over Bemis-Murcko scaffold groups (acyclic molecules
each form their own canonical-SMILES group), seed 20261206, test_size = 0.2.
Inner selection: 3-fold GroupKFold by scaffold on the outer-training molecules,
minimizing mean inner MSE over 8 predeclared RDKit candidates; then refit on all
outer-training molecules. Training-mean Dummy and inner-CV RidgeCV baselines use
the exact same outer splits.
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
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'reproduction'))
from scaffold_common import et_candidates, xgb_candidates, init_worker, one_split  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'reproduced_outputs' / 'scaffold_validation')
    args = parser.parse_args()
    OUT = args.output_dir.resolve()
    OUT.mkdir(parents=True, exist_ok=True)

    from raw_model_data import RawFeatureSpace
    from optimize_random10 import GENERATED
    summary_all = {}
    alphas = [0.1, 1.0, 10.0, 100.0, 1000.0]
    for target, label, cands in [('emission', 'RDKit-ExtraTrees', et_candidates()), ('gap', 'RDKit-XGBoost', xgb_candidates())]:
        space = RawFeatureSpace(target, generated_dir=GENERATED)
        groups = []
        for smi in space.groups:
            sc = MurckoScaffold.MurckoScaffoldSmiles(mol=Chem.MolFromSmiles(str(smi)))
            groups.append(sc if sc else f'ACYCLIC::{smi}')
        groups = np.array(groups)
        n_unique_groups = len(set(groups))
        gss = GroupShuffleSplit(n_splits=10, test_size=0.2, random_state=20261206)
        all_rows = np.arange(len(space.y))
        splits = [(sp, tr, te) for sp, (tr, te) in enumerate(gss.split(all_rows, space.y, groups=groups))]
        results = []
        with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker, initargs=(target, cands, groups.tolist())) as ex:
            futs = {ex.submit(one_split, s): s[0] for s in splits}
            for fut in as_completed(futs):
                results.append(fut.result())
        results.sort(key=lambda r: r[0]['split'])
        rows = [r[0] for r in results]
        df = pd.DataFrame(rows)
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
                pred_rows.append({'split': rec['split'], 'row_index': int(i), 'canonical_smiles': space.groups[i], 'scaffold_group': groups[i],
                                  'observed': float(y[i]), 'model_pred': float(p3), 'dummy_pred': float(p1), 'ridge_pred': float(p2)})
        df['dummy_R2'] = d_r2; df['dummy_MAE'] = d_mae; df['dummy_RMSE'] = d_rmse
        df['ridge_R2'] = r_r2; df['ridge_MAE'] = r_mae; df['ridge_RMSE'] = r_rmse
        df.to_csv(OUT / f'{label}_scaffold_outer_metrics.csv', index=False)
        pd.DataFrame(pred_rows).to_csv(OUT / f'{label}_scaffold_predictions.csv', index=False)
        summ = {
            'model': label, 'n_samples': len(y), 'unique_scaffold_groups': int(n_unique_groups),
            'protocol': '10 GroupShuffleSplit 80/20 splits by Bemis-Murcko scaffold (acyclics unique by canonical SMILES), seed 20261206; inner 3-fold GroupKFold by scaffold on training only, mean inner MSE over 8 predeclared candidates; refit on outer-train',
            'model_test_R2_mean': float(df.test_R2.mean()), 'model_test_R2_sd': float(df.test_R2.std(ddof=1)),
            'model_test_MAE_mean': float(df.test_MAE.mean()), 'model_test_MAE_sd': float(df.test_MAE.std(ddof=1)),
            'model_test_RMSE_mean': float(df.test_RMSE.mean()), 'model_test_RMSE_sd': float(df.test_RMSE.std(ddof=1)),
            'model_train_R2_mean': float(df.train_R2.mean()),
            'dummy_R2_mean': float(np.mean(d_r2)), 'dummy_R2_sd': float(np.std(d_r2, ddof=1)),
            'dummy_MAE_mean': float(np.mean(d_mae)), 'dummy_RMSE_mean': float(np.mean(d_rmse)),
            'ridge_R2_mean': float(np.mean(r_r2)), 'ridge_R2_sd': float(np.std(r_r2, ddof=1)),
            'ridge_MAE_mean': float(np.mean(r_mae)), 'ridge_RMSE_mean': float(np.mean(r_rmse)),
            'mean_test_scaffolds': float(df.n_test_scaffolds.mean()),
        }
        (OUT / f'{label}_summary.json').write_text(json.dumps(summ, indent=2), encoding='utf-8')
        summary_all[label] = summ
        print(json.dumps(summ, indent=2), flush=True)
    (OUT / 'all_scaffold_summary.json').write_text(json.dumps(summary_all, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
