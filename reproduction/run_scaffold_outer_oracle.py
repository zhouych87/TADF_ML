"""Post-hoc OUTER-test MSE Oracle HPO on the exact 10 scaffold-separated splits.

IMPORTANT INTERPRETATION NOTE:
The Oracle selects the candidate minimizing outer-test MSE on the held-out test
molecules. It therefore USES outer-test labels for model selection and yields a
post-hoc optimistic ceiling, NOT an unbiased estimate of generalization to new
scaffolds. It is reported side-by-side with the unbiased inner-MSE HPO result to
quantify selection optimism and candidate-pool sensitivity (SI Tables S17/S18).

Pools (default `all`):
  8same : RDKit-ET-8same and RDKit-XGB-8same (same 8 candidates as inner-MSE run;
          exact pool-matched inner vs outer pairing).
  large : RDKit-ET-486 (486-candidate coarse grid) and RDKit-XGB-150 (150-candidate
          XGBoost pool restricted to RDKit block, as in Figure 3).

Reads the archived inner-MSE reference from `benchmark_outputs/scaffold_validation/`
unless `--inner-dir` is supplied (e.g. pointing to `reproduced_outputs/scaffold_validation`).
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import GroupShuffleSplit, ParameterGrid
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog('rdApp.*')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'optedcode'))
sys.path.insert(0, str(ROOT / 'reproduction'))

G_SPACE = None


def init_worker(target):
    global G_SPACE
    from raw_model_data import RawFeatureSpace
    from optimize_random10 import GENERATED
    G_SPACE = RawFeatureSpace(target, generated_dir=GENERATED)


def eval_chunk(task):
    from raw_model_data import make_raw_pipeline
    from optimize_random10 import SEED
    target, pool_name, sp, chunk_items, tr, te = task
    tr = np.asarray(tr, dtype=int)
    te = np.asarray(te, dtype=int)
    y = G_SPACE.y
    out = []
    for ci, params in chunk_items:
        seed = SEED + sp * 100000 + ci
        pipe = make_raw_pipeline(G_SPACE, seed).set_params(**params)
        pipe.fit(tr, y[tr])
        ptr = pipe.predict(tr)
        pte = pipe.predict(te)
        mse = float(mean_squared_error(y[te], pte))
        out.append({
            'target': target, 'pool': pool_name, 'split': sp, 'candidate_index': int(ci),
            'train_R2': float(r2_score(y[tr], ptr)), 'outer_test_MSE': mse,
            'outer_test_R2': float(r2_score(y[te], pte)), 'outer_test_MAE': float(mean_absolute_error(y[te], pte)),
            'outer_test_RMSE': float(mse ** 0.5),
            'params_json': json.dumps(params, sort_keys=True, default=str),
        })
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--pools', choices=['all', '8same', 'large'], default='all')
    parser.add_argument('--workers', type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument('--chunk-size', type=int, default=12)
    parser.add_argument('--inner-dir', type=Path, default=ROOT / 'benchmark_outputs' / 'scaffold_validation')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'reproduced_outputs' / 'scaffold_oracle_vs_inner')
    parser.add_argument('--force', action='store_true', help='Recompute pools even if output metrics CSV exists.')
    args = parser.parse_args()
    OUT = args.output_dir.resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    prev_dir = args.inner_dir.resolve()

    from raw_model_data import RawFeatureSpace, make_raw_pipeline
    from optimize_random10 import GENERATED, SEED
    from scaffold_common import et_candidates, xgb_candidates
    from optimize_wlem_extratrees_grid_coarse import parameter_grid
    from optimize_wlem_representation_xgboost_mse import sampled_candidates

    summary_path = OUT / 'all_summary.json'
    all_summaries = json.loads(summary_path.read_text(encoding='utf-8')) if summary_path.exists() else {}

    pools = []
    if args.pools in ('all', '8same'):
        pools.extend([
            ('emission', 'RDKit-ET-8same', et_candidates(), True),
            ('gap', 'RDKit-XGB-8same', xgb_candidates(), True),
        ])
    if args.pools in ('all', 'large'):
        et_486 = [dict(d) for d in ParameterGrid(parameter_grid(False))]
        xgb_150 = [dict(c, select__blocks=('RDKit',)) for c in sampled_candidates('rdkit', n=150)]
        pools.extend([
            ('emission', 'RDKit-ET-486', et_486, False),
            ('gap', 'RDKit-XGB-150', xgb_150, False),
        ])

    for target, pool_name, cands, has_inner in pools:
        metrics_csv = OUT / f'{pool_name}_outer_oracle_metrics.csv'
        if metrics_csv.exists() and pool_name in all_summaries and not args.force:
            print(f'Skipping {pool_name} (already present; use --force to recompute)', flush=True)
            continue
        t0 = time.time()
        space = RawFeatureSpace(target, generated_dir=GENERATED)
        groups = []
        for smi in space.groups:
            sc = MurckoScaffold.MurckoScaffoldSmiles(mol=Chem.MolFromSmiles(str(smi)))
            groups.append(sc if sc else f'ACYCLIC::{smi}')
        groups = np.array(groups)
        all_rows = np.arange(len(space.y))
        gss = GroupShuffleSplit(n_splits=10, test_size=0.2, random_state=20261206)
        splits = [(sp, tr, te) for sp, (tr, te) in enumerate(gss.split(all_rows, space.y, groups=groups))]
        prev_label = 'RDKit-ExtraTrees' if target == 'emission' else 'RDKit-XGBoost'
        prev_df = pd.read_csv(prev_dir / f'{prev_label}_scaffold_outer_metrics.csv').sort_values('split').reset_index(drop=True)
        prev_preds = pd.read_csv(prev_dir / f'{prev_label}_scaffold_predictions.csv')
        prev_pred_by_sp = {int(sp): g.set_index('row_index') for sp, g in prev_preds.groupby('split')}

        tasks = []
        for sp, tr, te in splits:
            assert len(tr) == int(prev_df.loc[sp, 'n_train']) and len(te) == int(prev_df.loc[sp, 'n_test'])
            items = list(enumerate(cands))
            for s in range(0, len(items), args.chunk_size):
                tasks.append((target, pool_name, sp, items[s:s + args.chunk_size], tr, te))

        cand_rows = []
        with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker, initargs=(target,)) as ex:
            for fut in as_completed([ex.submit(eval_chunk, t) for t in tasks]):
                cand_rows.extend(fut.result())
        cdf = pd.DataFrame(cand_rows).sort_values(['split', 'candidate_index']).reset_index(drop=True)
        cdf.to_csv(OUT / f'{pool_name}_outer_candidate_scores.csv', index=False)

        pred_records = []
        winners = {}
        for sp, tr, te in splits:
            sub = cdf[cdf.split == sp]
            best = sub.sort_values(['outer_test_MSE', 'outer_test_MAE', 'candidate_index']).iloc[0]
            ci = int(best['candidate_index'])
            params = json.loads(best['params_json'])
            params['select__blocks'] = tuple(params['select__blocks'])
            pipe = make_raw_pipeline(space, SEED + sp * 100000 + ci).set_params(**params)
            pipe.fit(tr, space.y[tr])
            pte = pipe.predict(te)
            assert abs(mean_squared_error(space.y[te], pte) - float(best['outer_test_MSE'])) < 1e-8
            winners[sp] = {
                'split': sp, 'n_train': int(len(tr)), 'n_test': int(len(te)),
                'chosen_candidate_index': ci,
                'test_R2': float(r2_score(space.y[te], pte)),
                'test_MAE': float(mean_absolute_error(space.y[te], pte)),
                'test_RMSE': float(mean_squared_error(space.y[te], pte) ** 0.5),
                'train_R2': float(r2_score(space.y[tr], pipe.predict(tr))),
                'best_outer_MSE': float(best['outer_test_MSE']),
            }
            prev_p = prev_pred_by_sp[sp]
            for i, p_out in zip(te, pte):
                i = int(i)
                pred_records.append({
                    'split': sp, 'row_index': i, 'observed': float(space.y[i]),
                    'outer_oracle_pred': float(p_out),
                    'inner_selected_pred': float(prev_p.loc[i, 'model_pred']),
                    'dummy_pred': float(prev_p.loc[i, 'dummy_pred']),
                    'ridge_pred': float(prev_p.loc[i, 'ridge_pred']),
                })
        odf = pd.DataFrame([winners[sp] for sp in sorted(winners)])
        odf.to_csv(metrics_csv, index=False)
        pd.DataFrame(pred_records).to_csv(OUT / f'{pool_name}_predictions.csv', index=False)

        summ = {
            'target': target, 'pool': pool_name, 'n_candidates': len(cands),
            'outer_oracle_protocol': 'Selected by minimum outer-test MSE on the held-out scaffold-disjoint test set (post-hoc Oracle; optimistic ceiling, uses outer-test labels for selection).',
            'outer_R2_mean': float(odf.test_R2.mean()), 'outer_R2_sd': float(odf.test_R2.std(ddof=1)),
            'outer_MAE_mean': float(odf.test_MAE.mean()), 'outer_MAE_sd': float(odf.test_MAE.std(ddof=1)),
            'outer_RMSE_mean': float(odf.test_RMSE.mean()), 'outer_RMSE_sd': float(odf.test_RMSE.std(ddof=1)),
            'outer_train_R2_mean': float(odf.train_R2.mean()),
            'outer_per_split_R2': odf.test_R2.tolist(),
            'elapsed_s': time.time() - t0,
        }
        ir2 = prev_df.test_R2.to_numpy(float)
        imae = prev_df.test_MAE.to_numpy(float)
        irmse = prev_df.test_RMSE.to_numpy(float)
        if has_inner:
            summ.update({
                'inner_R2_mean': float(ir2.mean()), 'inner_R2_sd': float(ir2.std(ddof=1)),
                'inner_MAE_mean': float(imae.mean()), 'inner_MAE_sd': float(imae.std(ddof=1)),
                'inner_RMSE_mean': float(irmse.mean()), 'inner_RMSE_sd': float(irmse.std(ddof=1)),
                'inner_train_R2_mean': float(prev_df.train_R2.mean()),
            })
        else:
            summ.update({
                'reference_8cand_inner_R2_mean': float(ir2.mean()),
                'reference_8cand_inner_R2_sd': float(ir2.std(ddof=1)),
                'reference_8cand_inner_MAE_mean': float(imae.mean()),
                'reference_8cand_inner_RMSE_mean': float(irmse.mean()),
            })
        d = odf.test_R2.to_numpy() - ir2
        tc = float(stats.t.ppf(0.975, 9))
        summ['paired_outerR2_minus_8cand_innerR2'] = float(d.mean())
        summ['paired_outerR2_minus_8cand_innerR2_ci95'] = [float(d.mean() - tc * d.std(ddof=1) / np.sqrt(10)),
                                                            float(d.mean() + tc * d.std(ddof=1) / np.sqrt(10))]
        summ['paired_p'] = float(stats.ttest_rel(odf.test_R2.to_numpy(), ir2).pvalue)
        all_summaries[pool_name] = summ
        summary_path.write_text(json.dumps(all_summaries, indent=2), encoding='utf-8')
        print(f'DONE {pool_name} ({time.time() - t0:.1f}s): outer Oracle R2 = {summ["outer_R2_mean"]:.4f} +/- {summ["outer_R2_sd"]:.4f}', flush=True)
    print('ALL_ORACLE_DONE', flush=True)


if __name__ == '__main__':
    main()
