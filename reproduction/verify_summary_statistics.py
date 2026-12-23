"""Recompute and cross-check the summary statistics reported in the manuscript, SI and response letter.

All inputs are read from archived package files (`optedcode/results/`,
`benchmark_outputs/`, `data/`, `newdataandcode/`). No model training is required;
this script verifies fold-level metrics, paired confidence intervals, scaffold
validation statistics (both training-only inner-MSE and post-hoc outer-MSE Oracle),
SHAP stability statistics, and the key SHA-256 hashes.

Writes `reproduced_outputs/verification/verified_stats.json` and exits non-zero on
any integrity or metric-consistency assertion failure.
"""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / 'benchmark_outputs'


def paired(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    d = a - b
    n = len(d)
    mean, sd = float(np.mean(d)), float(np.std(d, ddof=1))
    se = sd / np.sqrt(n)
    tcrit = float(stats.t.ppf(0.975, n - 1))
    tstat, p = stats.ttest_rel(a, b)
    return {'mean_diff': mean, 'sd_diff': sd, 'ci95_low': float(mean - tcrit * se), 'ci95_high': float(mean + tcrit * se),
            't': float(tstat), 'p': float(p)}


def welch(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    tstat, p = stats.ttest_ind(a, b, equal_var=False)
    n1, n2 = len(a), len(b)
    m = float(np.mean(a) - np.mean(b))
    se2 = np.var(a, ddof=1) / n1 + np.var(b, ddof=1) / n2
    dfw = se2 ** 2 / ((np.var(a, ddof=1) / n1) ** 2 / (n1 - 1) + (np.var(b, ddof=1) / n2) ** 2 / (n2 - 1))
    tcrit = float(stats.t.ppf(0.975, dfw))
    return {'mean_diff': m, 'ci95_low': float(m - tcrit * np.sqrt(se2)), 'ci95_high': float(m + tcrit * np.sqrt(se2)),
            't': float(tstat), 'welch_df': float(dfw), 'p': float(p)}


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'reproduced_outputs' / 'verification')
    args = parser.parse_args()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    V = {}

    # 1. Key SHA-256 integrity checks.
    fsha = json.loads((BENCH / 'file_sha256.json').read_text(encoding='utf-8'))
    for rel, expected in fsha.items():
        actual = sha256_file(ROOT / rel)
        assert actual == expected, f'SHA-256 mismatch for {rel}: {actual} != {expected}'
    V['sha256_checks'] = {'n_files_checked': len(fsha), 'all_match': True}

    # 2. Main 10-split performance archives (inner CV vs Oracle).
    paths = {
        'wlem_rdkit_xgb_inner': 'optedcode/results/wlem_rdkit_xgboost_inner_mse/outer_metrics.csv',
        'wlem_mgfp_xgb_inner': 'optedcode/results/wlem_mgfp_xgboost_inner_mse/outer_metrics.csv',
        'wlem_opt3d_xgb_inner': 'optedcode/results/wlem_opt3d_xgboost_inner_mse/outer_metrics.csv',
        'wlem_et_coarse': 'optedcode/results/wlem_extratrees_grid_coarse/outer_metrics.csv',
        'wlem_svr_inner_r2': 'optedcode/results/wlem_svr_inner_r2/outer_metrics.csv',
        'wlem_rdkit_xgb_oracle': 'optedcode/results/wlem_rdkit_xgboost_outer_mse/outer_metrics.csv',
        'wlem_mgfp_xgb_oracle': 'optedcode/results/wlem_mgfp_xgboost_outer_mse/outer_metrics.csv',
        'wlem_opt3d_xgb_oracle': 'optedcode/results/wlem_opt3d_xgboost_outer_mse/outer_metrics.csv',
        'gap_rdkit_xgb_inner': 'optedcode/results/gap_rdkit_xgboost_inner_mse/outer_metrics.csv',
        'gap_mgfp_xgb_inner': 'optedcode/results/gap_mgfp_xgboost_inner_mse/outer_metrics.csv',
        'gap_opt3d_xgb_inner': 'optedcode/results/gap_opt3d_xgboost_inner_mse/outer_metrics.csv',
        'gap_xgb_fixed': 'optedcode/results/gap_xgboost_fixed_inner_r2/fixed_metrics.csv',
        'gap_xgb_inner_r2': 'optedcode/results/gap_xgboost_inner_r2/outer_metrics.csv',
        'gap_svr_inner_r2': 'optedcode/results/gap_svr_inner_r2/outer_metrics.csv',
        'gap_rdkit_xgb_oracle150': 'optedcode/results/gap_rdkit_xgboost_outer_mse/outer_metrics.csv',
        'gap_xgb_oracle6': 'optedcode/results/gap_xgboost_oracle_outer_r2_confirm/outer_metrics.csv',
    }
    perf = {}
    for k, rel in paths.items():
        df = pd.read_csv(ROOT / rel).sort_values('split')
        rc = 'test_R2' if 'test_R2' in df.columns else ('R2' if 'R2' in df.columns else 'r2')
        mc = 'test_MAE' if 'test_MAE' in df.columns else ('MAE' if 'MAE' in df.columns else 'mae')
        rm = 'test_RMSE' if 'test_RMSE' in df.columns else ('RMSE' if 'RMSE' in df.columns else 'rmse')
        r2, mae, rmse = df[rc].to_numpy(float), df[mc].to_numpy(float), df[rm].to_numpy(float)
        tr2 = df['train_R2'].to_numpy(float) if 'train_R2' in df.columns else None
        perf[k] = {'n_splits': len(df), 'R2_mean': float(r2.mean()), 'R2_sd': float(r2.std(ddof=1)),
                   'MAE_mean': float(mae.mean()), 'MAE_sd': float(mae.std(ddof=1)),
                   'RMSE_mean': float(rmse.mean()), 'RMSE_sd': float(rmse.std(ddof=1)),
                   'train_R2_mean': float(tr2.mean()) if tr2 is not None else None,
                   'per_split_R2': r2.tolist(), 'per_split_MAE': mae.tolist(), 'per_split_RMSE': rmse.tolist()}
    V['performance'] = perf
    V['paired_model_tests'] = {
        'wlem_rdkit_vs_morgan_xgb_inner_r2': paired(perf['wlem_rdkit_xgb_inner']['per_split_R2'], perf['wlem_mgfp_xgb_inner']['per_split_R2']),
        'wlem_rdkit_vs_opt3d_xgb_inner_r2': paired(perf['wlem_rdkit_xgb_inner']['per_split_R2'], perf['wlem_opt3d_xgb_inner']['per_split_R2']),
        'wlem_et_vs_rdkit_xgb_inner_r2': paired(perf['wlem_et_coarse']['per_split_R2'], perf['wlem_rdkit_xgb_inner']['per_split_R2']),
        'wlem_et_vs_morgan_xgb_inner_r2': paired(perf['wlem_et_coarse']['per_split_R2'], perf['wlem_mgfp_xgb_inner']['per_split_R2']),
        'wlem_rdkit_vs_morgan_xgb_inner_MAE': paired(perf['wlem_rdkit_xgb_inner']['per_split_MAE'], perf['wlem_mgfp_xgb_inner']['per_split_MAE']),
        'gap_rdkit_vs_morgan_xgb_inner_r2': paired(perf['gap_rdkit_xgb_inner']['per_split_R2'], perf['gap_mgfp_xgb_inner']['per_split_R2']),
        'gap_rdkit_vs_opt3d_xgb_inner_r2': paired(perf['gap_rdkit_xgb_inner']['per_split_R2'], perf['gap_opt3d_xgb_inner']['per_split_R2']),
        'gap_xgb_fixed_vs_xgb_inner_r2_R2': paired(perf['gap_xgb_fixed']['per_split_R2'], perf['gap_xgb_inner_r2']['per_split_R2']),
        'gap_xgb_fixed_vs_svr_inner_r2_R2': paired(perf['gap_xgb_fixed']['per_split_R2'], perf['gap_svr_inner_r2']['per_split_R2']),
    }

    # 3. Fully nested LOOCV inner-MSE summaries.
    loo = {}
    for name, rel in [('emission_ExtraTrees', 'optedcode/results/wlem_extratrees_loo_inner_mse_hpo/emission_loo_inner_mse_summary.json'),
                      ('gap_XGBoost', 'optedcode/results/gap_xgboost_loo_inner_mse_hpo/gap_loo_inner_mse_summary.json')]:
        s = json.loads((ROOT / rel).read_text(encoding='utf-8'))
        pdf_rel = rel.replace('_summary.json', '_predictions.csv')
        pdf = pd.read_csv(ROOT / pdf_rel)
        assert len(pdf) == s['n_samples']
        assert abs(r2_score(pdf.observed, pdf.predicted) - s['r2']) < 1e-10
        loo[name] = s
    V['nested_loocv_inner_mse'] = loo

    # 4. Scaffold-separated and matched random 8-candidate inner-MSE benchmarks.
    sc_dir, ra_dir = BENCH / 'scaffold_validation', BENCH / 'random8_matched'
    sc_summ = json.loads((sc_dir / 'all_scaffold_summary.json').read_text(encoding='utf-8'))
    ra_summ = json.loads((ra_dir / 'all_random8_summary.json').read_text(encoding='utf-8'))
    comp = {}
    for label in ['RDKit-ExtraTrees', 'RDKit-XGBoost']:
        sdf = pd.read_csv(sc_dir / f'{label}_scaffold_outer_metrics.csv').sort_values('split')
        rdf = pd.read_csv(ra_dir / f'{label}_random8_outer_metrics.csv').sort_values('split')
        for kind, d in [('scaffold', sdf), ('random', rdf)]:
            folder = 'scaffold_validation' if kind == 'scaffold' else 'random8_matched'
            tag = 'scaffold' if kind == 'scaffold' else 'random8'
            pdf = pd.read_csv(BENCH / folder / f'{label}_{tag}_predictions.csv')
            for col, met in [('model_pred', 'test'), ('dummy_pred', 'dummy'), ('ridge_pred', 'ridge')]:
                r2s = [r2_score(g.observed, g[col]) for _, g in pdf.groupby('split')]
                mas = [mean_absolute_error(g.observed, g[col]) for _, g in pdf.groupby('split')]
                assert abs(np.mean(r2s) - d[f'{met}_R2'].mean()) < 1e-9
                assert abs(np.mean(mas) - d[f'{met}_MAE'].mean()) < 1e-9
        comp[label] = {
            'scaffold_summary': {k: v for k, v in sc_summ[label].items() if k != 'protocol'},
            'random8_summary': {k: v for k, v in ra_summ[label].items() if k != 'protocol'},
            'model_vs_dummy_scaffold_R2': paired(sdf.test_R2, sdf.dummy_R2),
            'model_vs_ridge_scaffold_R2': paired(sdf.test_R2, sdf.ridge_R2),
            'model_vs_dummy_random_R2': paired(rdf.test_R2, rdf.dummy_R2),
            'model_vs_ridge_random_R2': paired(rdf.test_R2, rdf.ridge_R2),
            'scaffold_vs_random_R2_welch': welch(sdf.test_R2, rdf.test_R2),
            'scaffold_vs_random_MAE_welch': welch(sdf.test_MAE, rdf.test_MAE),
        }
    V['scaffold_comparison_inner_mse'] = comp

    # 5. Post-hoc outer-MSE Oracle scaffold benchmark (if archived).
    oc_dir = BENCH / 'scaffold_oracle_vs_inner'
    if (oc_dir / 'all_summary.json').exists():
        oc = json.loads((oc_dir / 'all_summary.json').read_text(encoding='utf-8'))
        oc_checks = {}
        for pool, s in oc.items():
            odf = pd.read_csv(oc_dir / f'{pool}_outer_oracle_metrics.csv').sort_values('split')
            pdf = pd.read_csv(oc_dir / f'{pool}_predictions.csv')
            r2s = [r2_score(g.observed, g.outer_oracle_pred) for _, g in pdf.groupby('split')]
            assert abs(float(np.mean(r2s)) - s['outer_R2_mean']) < 1e-9
            assert abs(odf.test_R2.mean() - s['outer_R2_mean']) < 1e-9
            if pool in ('RDKit-ET-8same', 'RDKit-XGB-8same'):
                label = 'RDKit-ExtraTrees' if s['target'] == 'emission' else 'RDKit-XGBoost'
                sdf = pd.read_csv(sc_dir / f'{label}_scaffold_outer_metrics.csv').sort_values('split')
                pr = paired(odf.test_R2.to_numpy(), sdf.test_R2.to_numpy())
                assert abs(pr['mean_diff'] - s['paired_outerR2_minus_8cand_innerR2']) < 1e-10
                oc_checks[pool] = {'outer_oracle_vs_inner_paired_R2': pr}
        V['scaffold_outer_oracle_checks'] = oc_checks

    # 6. SHAP rank stability on held-out samples.
    shap_stab = {}
    for key, fn in [('wlem', 'shap_lambda_best_per_split_importance.csv'), ('gap', 'shap_gap_best_per_split_importance.csv')]:
        sdf = pd.read_csv(BENCH / 'shap' / fn)
        sets = []
        all_feats = sorted(sdf['feature'].unique())
        vecs = []
        for sp, g in sdf.groupby('split'):
            g2 = g.sort_values('mean_abs_shap', ascending=False)
            sets.append(set(g2.head(10)['feature']))
            m = dict(zip(g['feature'], g['mean_abs_shap']))
            vecs.append([m.get(f, 0.0) for f in all_feats])
        jacs, rhos = [], []
        for i in range(len(sets)):
            for j in range(i + 1, len(sets)):
                jacs.append(len(sets[i] & sets[j]) / len(sets[i] | sets[j]))
                rhos.append(stats.spearmanr(vecs[i], vecs[j]).statistic)
        shap_stab[key] = {'jaccard_mean': float(np.mean(jacs)), 'jaccard_min': float(np.min(jacs)),
                          'jaccard_max': float(np.max(jacs)), 'spearman_mean_incl_zeros': float(np.mean(rhos))}
    V['shap_stability'] = shap_stab

    (out / 'verified_stats.json').write_text(json.dumps(V, indent=2, default=str), encoding='utf-8')
    print('ALL VERIFICATION CHECKS PASSED')
    print(f"Wrote {out / 'verified_stats.json'}")
    print('Nested LOOCV inner-MSE R2: emission ET =', round(loo['emission_ExtraTrees']['r2'], 4),
          '| gap XGB =', round(loo['gap_XGBoost']['r2'], 4))
    for label, c in comp.items():
        print(f"{label} inner-MSE: scaffold R2 = {c['scaffold_summary']['model_test_R2_mean']:.4f}, "
              f"matched random R2 = {c['random8_summary']['R2_mean']:.4f}")


if __name__ == '__main__':
    main()
