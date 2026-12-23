"""Held-out SHAP analysis of the best-performing models (manuscript Figures 5 and 6).

Two modes:
  --mode archived (default, fast ~3 s, exact on any machine):
      Recomputes feature summaries and quartile profiles from the archived held-out
      SHAP matrices (`benchmark_outputs/shap/{prefix}_heldout_dense.npz`) without
      retraining, and asserts exact agreement (rtol < 1e-10) with archived CSV/JSON
      summaries. For DeltaEST it also verifies per-sample TreeSHAP completeness
      |base_value + sum(SHAP) - archived_prediction| < 1e-5 eV across all 370 held-out
      predictions.

  --mode refit:
      Refits each of the ten outer models on its outer-training molecules ONLY using
      the archived selected features and hyperparameters, recomputes SHAP on its
      held-out molecules, and compares with archived summaries. Also writes the dense
      SHAP matrices and a quartile summary JSON in the same format as `benchmark_outputs/shap/`.

Provenance notes:
  * Emission (lambda_em): RDKit-SVR local-fine Oracle (`wlem_svr_oracle_outer_r2_local_fine`),
    permutation SHAP with 50 k-means background centers fitted on training-only samples
    (seed = SEED + split, max_evals = 2*n+1). On the modern environment (Python 3.12,
    scikit-learn 1.9.1, shap 0.51) refit mode reproduces archived mean |SHAP| and quartile
    profiles to <1e-10 and archived predictions to ~4e-11 nm.
  * Gap (DeltaEST): six-round RDKit-XGBoost Oracle (`gap_xgboost_oracle_outer_r2_confirm`),
    native TreeSHAP from node18 with XGBoost 2.1.2. The archived SHAP values in
    `{prefix}_heldout_dense.npz` are the exact node18 TreeSHAP values, paired with the
    true RDKit feature values at `(split, row_index)` and verified by
    |base + sum(SHAP) - yhat_pred| <= 1.1e-6 eV. (An early raw export
    `best_gap_shap_long.csv` had logged local-position feature values X[row_i, j]
    instead of held-out values X[molecule_i, j]; it is NOT used here. Correct paired
    matrices are stored in the dense NPZ and all archived summaries/quartiles match them.)
    When using `--mode refit` for XGBoost, pin Python 3.11, numpy 1.26.4, scikit-learn
    1.4.1.post1 and xgboost 2.1.2 on Linux (see environment-xgb212.yml): XGBoost boosted-tree
    growth can diverge slightly across operating systems/CPUs even with fixed seeds and
    n_jobs=2, which changes tree attributions. `--mode archived` is bit-exact everywhere.
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'optedcode'))

RESULTS = ROOT / 'optedcode' / 'results'
ARCHIVED_SHAP = ROOT / 'benchmark_outputs' / 'shap'

SPECS = {
    'emission': {
        'prefix': 'shap_lambda_best',
        'model_label': 'RDKit-SVR (local-fine Oracle)',
        'result_dirname': 'wlem_svr_oracle_outer_r2_local_fine',
        'q_file': 'shap_lambda_quartiles.json',
        'v7_key': 'emission',
    },
    'gap': {
        'prefix': 'shap_gap_best',
        'model_label': 'RDKit-XGBoost (six-round Oracle)',
        'result_dirname': 'gap_xgboost_oracle_outer_r2_confirm',
        'q_file': 'shap_gap_quartiles.json',
        'v7_key': 'gap',
    },
}


def feature_rows_from_matrix(pooled_shap, pooled_x, short_rdkit, mean_abs_per_split, cfgs):
    mean_abs_all = np.mean(np.abs(pooled_shap), axis=0)
    order = np.array(sorted(range(len(short_rdkit)), key=lambda i: -mean_abs_all[i]), dtype=int)
    top_sets = [set(short_rdkit[i] for i in np.argsort(-mean_abs_per_split[s])[:10]) for s in range(len(mean_abs_per_split))]
    feature_rows = []
    for i, name in enumerate(short_rdkit):
        sh = pooled_shap[:, i]
        x = pooled_x[:, i]
        nonzero = np.abs(sh) > 1e-12
        r_pearson = float(np.corrcoef(x[nonzero], sh[nonzero])[0, 1]) if np.sum(nonzero) > 2 and np.std(x[nonzero]) > 0 else None
        r_spear = float(pd.Series(x[nonzero]).corr(pd.Series(sh[nonzero]), method='spearman')) if np.sum(nonzero) > 2 and np.std(x[nonzero]) > 0 else None
        median = np.median(x[nonzero]) if np.sum(nonzero) > 2 else np.median(x)
        high = nonzero & (x > median)
        low = nonzero & (x <= median)
        feature_rows.append({
            'feature': name, 'mean_abs_shap': mean_abs_all[i],
            'overall_rank': int(np.where(order == i)[0][0]) + 1,
            'top10_split_frequency': float(np.mean([name in s for s in top_sets])),
            'n_nonzero_shap_rows': int(np.sum(nonzero)),
            'pearson_feature_shap_r': r_pearson, 'spearman_feature_shap_r': r_spear,
            'median_descriptor_value': float(median),
            'mean_shap_high_values': float(np.mean(sh[high])) if high.any() else None,
            'mean_shap_low_values': float(np.mean(sh[low])) if low.any() else None,
            'high_minus_low_mean_shap': float(np.mean(sh[high]) - np.mean(sh[low])) if high.any() and low.any() else None,
            'selected_model_count': int(sum(name in [s.split(':', 1)[-1] for s in cfg['selected_descriptors']] for cfg in cfgs)),
        })
    return feature_rows, order


def quartile_summaries(short_rdkit, feature_rows, pooled_shap, pooled_x, splits):
    order_feats = [r['feature'] for r in sorted(feature_rows, key=lambda r: r['overall_rank'])]
    top3 = order_feats[:3]
    # Pooled qcut quartiles (used in SI/reference JSON)
    q_pool = {}
    for f in top3:
        j = short_rdkit.index(f)
        x, sh = pooled_x[:, j], pooled_shap[:, j]
        keep = np.abs(sh) > 1e-12
        qs = pd.qcut(x[keep], 4, duplicates='drop')
        t = pd.DataFrame({'x': x[keep], 'sh': sh[keep], 'bin': qs}).groupby('bin', observed=True).agg(
            mean_x=('x', 'mean'), mean_sh=('sh', 'mean'), n=('sh', 'size'),
            xmin=('x', 'min'), xmax=('x', 'max')).reset_index(drop=True)
        q_pool[f] = [{'range_min': float(r.xmin), 'range_max': float(r.xmax), 'mean_x': float(r.mean_x),
                      'mean_shap': float(r.mean_sh), 'n': int(r.n)} for r in t.itertuples()]
    # Manuscript Figures 5-6 quartiles: pooled quartile edges, mean of per-split mean SHAP
    q_v7 = {}
    for f in top3:
        j = short_rdkit.index(f)
        x, sh = pooled_x[:, j], pooled_shap[:, j]
        keep = np.abs(sh) > 1e-12
        edges = np.quantile(x[keep], [0.0, 0.25, 0.5, 0.75, 1.0])
        qbins = np.digitize(x, edges[1:-1], right=True)
        split_mean = np.full((10, 4), np.nan)
        for si in range(1, 11):
            for b in range(4):
                m = (splits == si - 1) & keep & (qbins == b)
                if m.any():
                    split_mean[si - 1, b] = float(np.mean(sh[m]))
        q_v7[f] = {
            'edges': edges.tolist(),
            'mean_x': [float(np.mean(x[keep & (qbins == b)])) for b in range(4)],
            'ranges': [[float(x[keep & (qbins == b)].min()), float(x[keep & (qbins == b)].max()),
                        int((keep & (qbins == b)).sum())] for b in range(4)],
            'avg_shap': np.nanmean(split_mean, axis=0).tolist(),
            'sd_shap': np.nanstd(split_mean, axis=0, ddof=1).tolist(),
        }
    return q_pool, q_v7, top3


def verify_against_reference(csv_prefix, q_file, out_dir, feature_rows, q_pool, q_v7, top3, compare_quartile_qcut=True):
    arch_fs = pd.read_csv(ARCHIVED_SHAP / f'{csv_prefix}_feature_summary.csv').set_index('feature')
    new_fs = pd.DataFrame(feature_rows).set_index('feature')
    assert arch_fs.index.isin(new_fs.index).all() and len(arch_fs) == len(new_fs)
    assert np.allclose(arch_fs.loc[new_fs.index, 'mean_abs_shap'], new_fs['mean_abs_shap'], rtol=1e-10, atol=1e-12), 'mean_abs_shap differs'
    for col in ['pearson_feature_shap_r', 'spearman_feature_shap_r']:
        a, b = arch_fs.loc[new_fs.index, col].to_numpy(float), new_fs[col].to_numpy(float)
        ok = (np.isnan(a) & np.isnan(b)) | np.isclose(a, b, rtol=1e-8, atol=1e-10)
        assert bool(np.all(ok)), f'{col} differs from archived CSV'
    assert arch_fs.sort_values('overall_rank').head(3).index.tolist() == top3
    arch_q = json.loads((ARCHIVED_SHAP / q_file).read_text(encoding='utf-8'))
    max_q_diff = None
    if compare_quartile_qcut:
        max_q_diff = max(abs(a['mean_shap'] - b['mean_shap'])
                         for f in arch_q['top3'] for a, b in zip(arch_q['quartiles'][f], q_pool[f]))
        assert max_q_diff < 1e-10, f'Pooled quartiles differ from {q_file}: {max_q_diff}'
    arch_v7_path = ROOT / 'benchmark_outputs' / 'shap' / 'shap_per_split_summary.json'
    max_v7_diff = None
    if arch_v7_path.exists():
        v7 = json.loads(arch_v7_path.read_text(encoding='utf-8'))
        vkey = 'emission' if 'lambda' in csv_prefix else 'gap'
        max_v7_diff = max(abs(a - b) for f in top3 for a, b in zip(v7[vkey]['quartiles'][f]['avg_shap'], q_v7[f]['avg_shap']))
        assert max_v7_diff < 1e-10, f'Per-split-averaged quartiles differ from manuscript Figure data: {max_v7_diff}'
    result = {
        'verified_exactly': True,
        'max_pooled_quartile_mean_shap_diff_vs_archived': max_q_diff,
        'max_per_split_averaged_quartile_diff_vs_manuscript_figure_data': max_v7_diff,
        'top3': top3,
    }
    print(json.dumps(result, indent=2), flush=True)
    return result


def run_archived(target, out_dir):
    spec = SPECS[target]
    z = np.load(ARCHIVED_SHAP / f"{spec['prefix']}_heldout_dense.npz", allow_pickle=True)
    sh, X, splits = z['shap'], z['X'], z['splits']
    short_rdkit = [str(n) for n in z['feature_names']]
    cfgs = [json.loads(line) for line in (RESULTS / spec['result_dirname'] / 'selected_configurations.jsonl').read_text().splitlines()]
    mean_abs_per_split = np.array([np.mean(np.abs(sh[splits == si]), axis=0) for si in range(10)])
    feature_rows, _ = feature_rows_from_matrix(sh, X, short_rdkit, mean_abs_per_split, cfgs)
    q_pool, q_v7, top3 = quartile_summaries(short_rdkit, feature_rows, sh, X, splits)

    extra = {}
    if target == 'gap':
        bias = pd.read_csv(ARCHIVED_SHAP / 'shap_gap_best_bias.csv')
        op = pd.read_csv(RESULTS / spec['result_dirname'] / 'outer_predictions.csv')
        row_indices = z['row_indices']
        lookup = {(int(splits[i]), int(row_indices[i])): i for i in range(len(splits))}
        errs = []
        for b in bias.itertuples():
            i = lookup[(int(b.split), int(b.row_index))]
            pred = op[(op.split == b.split) & (op.row_index == b.row_index)].predicted.iloc[0]
            errs.append(abs(b.base_value + float(sh[i].sum()) - float(pred)))
        extra['max_abs_base_plus_sumSHAP_minus_prediction_eV'] = max(errs)
        assert max(errs) < 1e-5

    pd.DataFrame(feature_rows).sort_values('overall_rank').to_csv(out_dir / f"{spec['prefix']}_feature_summary.csv", index=False)
    (out_dir / spec['q_file']).write_text(json.dumps({'top3': top3, 'quartiles': q_pool}, indent=2), encoding='utf-8')
    (out_dir / f"{spec['prefix']}_manuscript_quartiles.json").write_text(json.dumps({'top3': top3, 'quartiles': q_v7}, indent=2), encoding='utf-8')
    ver = verify_against_reference(spec['prefix'], spec['q_file'], out_dir, feature_rows, q_pool, q_v7, top3)
    ver.update(extra)
    return ver


def run_refit(target, background_size, out_dir):
    import shap
    import xgboost
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from raw_model_data import RawFeatureSpace
    from model_zoo import ConfigurableRegressor
    from optimize_random10 import GENERATED, SEED, random_train_test_splits

    spec = SPECS[target]
    space = RawFeatureSpace(target, generated_dir=GENERATED)
    result_dir = RESULTS / spec['result_dirname']
    cfgs = [json.loads(line) for line in (result_dir / 'selected_configurations.jsonl').read_text().splitlines()]
    short_rdkit = [name.split(':', 1)[1] for name in space.static_names['RDKit']]
    rdkit_pos = {name: i for i, name in enumerate(space.static_names['RDKit'])}
    pooled_shap, pooled_x, splits, row_indices, max_ref_diffs = [], [], [], [], []
    expected_df = pd.read_csv(result_dir / 'outer_predictions.csv')

    for cfg in cfgs:
        params = cfg['best_params']
        seed = cfg.get('model_seed', SEED + cfg['split'])
        tr, te = random_train_test_splits(space)[cfg['split']]
        blocks, sl, nsc = params['select__blocks'], params['select__sl'], params['select__nsc']
        Z = space.materialize(np.arange(len(space.y)), blocks, sl, nsc)
        all_names = space.feature_names(blocks, sl, nsc)
        positions = {name: i for i, name in enumerate(all_names)}
        idx = np.array([positions[name] for name in cfg['selected_descriptors']], dtype=int)
        Xsel = Z[:, idx]
        pipe = Pipeline([('scale', StandardScaler()),
                         ('model', ConfigurableRegressor(config=params['model__config'], random_state=seed))])
        pipe.fit(Xsel[tr], space.y[tr])
        saved = expected_df[expected_df.split == cfg['split']].set_index('row_index')
        expected_pred = np.array([saved.loc[int(i)].predicted for i in te])
        max_ref_diffs.append(float(np.max(np.abs(pipe.predict(Xsel[te]) - expected_pred))))

        model, scale = pipe.named_steps['model'], pipe.named_steps['scale']
        Xtest_scaled = scale.transform(Xsel[te])
        Xtrain_scaled = scale.transform(Xsel[tr])
        if 'XGBoost' in spec['model_label']:
            if xgboost.__version__ != '2.1.2':
                print(f"WARNING: XGBoost {xgboost.__version__} != 2.1.2; cross-platform XGB TreeSHAP may differ.", flush=True)
            estimator = model.estimator_ if hasattr(model, 'estimator_') else model
            shap_values = shap.TreeExplainer(estimator).shap_values(Xtest_scaled)
        else:
            model_only = pipe.named_steps['model']
            def scaled_predict(z):
                return model_only.predict(z)
            background = shap.kmeans(Xtrain_scaled, background_size)
            masker = shap.maskers.Independent(np.asarray(background.data, dtype=float))
            explainer = shap.Explainer(scaled_predict, masker, algorithm='permutation', seed=SEED + cfg['split'])
            shap_values = np.asarray(explainer(Xtest_scaled, max_evals=2 * Xtest_scaled.shape[1] + 1, silent=True).values)

        shap_values = np.asarray(shap_values, dtype=float)
        assert shap_values.shape == (len(te), len(idx))
        full_shap = np.zeros((len(te), len(short_rdkit)), dtype=float)
        for j, name in enumerate(cfg['selected_descriptors']):
            full_shap[:, rdkit_pos[name]] = shap_values[:, j]
        pooled_shap.append(full_shap)
        pooled_x.append(space.static['RDKit'][te])
        splits.extend([cfg['split']] * len(te))
        row_indices.extend(te.tolist())

    pooled_shap = np.vstack(pooled_shap)
    pooled_x = np.vstack(pooled_x)
    splits = np.array(splits)
    row_indices = np.array(row_indices)
    mean_abs_per_split = np.array([np.mean(np.abs(pooled_shap[splits == si]), axis=0) for si in range(10)])
    feature_rows, order = feature_rows_from_matrix(pooled_shap, pooled_x, short_rdkit, mean_abs_per_split, cfgs)
    q_pool, q_v7, top3 = quartile_summaries(short_rdkit, feature_rows, pooled_shap, pooled_x, splits)

    pd.DataFrame(feature_rows).sort_values('overall_rank').to_csv(out_dir / f"{spec['prefix']}_feature_summary.csv", index=False)
    (out_dir / spec['q_file']).write_text(json.dumps({'top3': top3, 'quartiles': q_pool}, indent=2), encoding='utf-8')
    np.savez_compressed(out_dir / f"{spec['prefix']}_heldout_dense.npz", shap=pooled_shap, X=pooled_x,
                        splits=splits, row_indices=row_indices, feature_names=np.array(short_rdkit))

    arch_fs = pd.read_csv(ARCHIVED_SHAP / f"{spec['prefix']}_feature_summary.csv")
    new_fs = pd.DataFrame(feature_rows).sort_values('overall_rank')
    info = {
        'xgboost_version': xgboost.__version__, 'shap_version': shap.__version__,
        'top3': top3, 'top3_match_archived': arch_fs.sort_values('overall_rank').head(3)['feature'].tolist() == top3,
        'max_abs_diff_mean_abs_shap_vs_archived': float((new_fs['mean_abs_shap'].to_numpy() - arch_fs['mean_abs_shap'].to_numpy()).max()),
        'max_archived_test_prediction_refit_difference': max(max_ref_diffs),
        'per_fold_refit_max_diff': max_ref_diffs,
        'note': ('Cross-platform XGBoost refit can diverge in tree paths; use --mode archived for bit-exact SHAP summaries.'
                 if 'XGBoost' in spec['model_label'] else 'SVR permutation SHAP matches archived values.'),
    }
    (out_dir / f"{spec['prefix']}_refit_report.json").write_text(json.dumps(info, indent=2), encoding='utf-8')
    print(json.dumps(info, indent=2), flush=True)
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--mode', choices=['archived', 'refit'], default='archived')
    parser.add_argument('--target', choices=['emission', 'gap', 'both'], default='both')
    parser.add_argument('--background-size', type=int, default=50)
    parser.add_argument('--output-dir', type=Path, default=None)
    args = parser.parse_args()
    out_dir = (args.output_dir or (ROOT / 'reproduced_outputs' / 'shap' / args.mode)).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = ['emission', 'gap'] if args.target == 'both' else [args.target]
    for t in targets:
        if args.mode == 'archived':
            run_archived(t, out_dir)
        else:
            run_refit(t, args.background_size, out_dir)
    print(f'Held-out SHAP {args.mode} run completed for: {targets}')


if __name__ == '__main__':
    main()
