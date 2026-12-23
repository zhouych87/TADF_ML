"""Re-render manuscript Figures 2–6 from archived benchmark and SHAP data.

Reads only files inside this package:
  - optedcode/results/*/outer_metrics.csv, outer_predictions.csv
  - benchmark_outputs/shap/remote_train_predictions/*.train_predictions.csv
  - benchmark_outputs/shap/shap_per_split_plot_data.npz, shap_per_split_summary.json

Figure 1 (workflow diagram) is a vector schematic embedded in the manuscript; its
rendered PNG is provided in manuscript_figures/Figure_1.png.

Output: reproduced_outputs/figures/figure2.png ... figure6.png (or --output-dir).
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.metrics import r2_score, mean_absolute_error

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'optedcode' / 'results'
SHAP_DIR = ROOT / 'benchmark_outputs' / 'shap'

LAM = r"$\lambda_{\mathrm{em}}$"
DEST = r"$\Delta E_{\mathrm{ST}}$"


def panel_tag(ax, tag):
    ax.text(0.0, 1.015, tag, transform=ax.transAxes, ha='left', va='bottom',
            fontsize=12, fontweight='bold', color='black')


def build_parity(target, prefix, out_png):
    unit = 'nm' if target == 'emission' else 'eV'
    tlabel = LAM if target == 'emission' else DEST
    runs = []
    for selection, sel_label in [('inner_mse', 'inner-MSE HPO'), ('outer_mse', 'outer-MSE HPO')]:
        for rep, rep_label in [('opt3d', 'OPT3D'), ('mgfp', 'Morgan FP'), ('rdkit', 'RDKit')]:
            run_name = f'{prefix}_{rep}_xgboost_{selection}'
            d = RESULTS / run_name
            m = pd.read_csv(d / 'outer_metrics.csv').sort_values('split')
            pred = pd.read_csv(d / 'outer_predictions.csv')
            train = pd.read_csv(SHAP_DIR / 'remote_train_predictions' / f'{run_name}.train_predictions.csv')
            tr_grp = train.groupby('row_index').agg(observed=('observed', 'mean'), predicted=('predicted_train', 'mean'))
            runs.append({'model': f'{rep_label}–XGBoost', 'sel_label': sel_label, 'm': m, 'pred': pred,
                         'tr_obs': tr_grp.observed.to_numpy(), 'tr_pred': tr_grp.predicted.to_numpy()})
    all_y_min = min(r['pred'].observed.min() for r in runs)
    all_y_max = max(r['pred'].observed.max() for r in runs)

    fig, axes = plt.subplots(2, 3, figsize=(12.6, 8.9), dpi=300)
    letters = ['(a)', '(b)', '(c)', '(d)', '(e)', '(f)']
    for ax, r, tag in zip(axes.ravel(), runs, letters):
        m, pred = r['m'], r['pred']
        tr2, te2 = m.test_R2.mean(), m.test_R2.std()
        te_mae, te_mae_sd = m.test_MAE.mean(), m.test_MAE.std()
        lo = min(all_y_min, r['tr_pred'].min(), pred.predicted.min()) - (8 if target == 'emission' else 0.03)
        hi = max(all_y_max, r['tr_pred'].max(), pred.predicted.max()) + (8 if target == 'emission' else 0.03)
        ax.scatter(r['tr_obs'], r['tr_pred'], s=14, marker='^', c='#78a9c4', alpha=0.22, edgecolors='none')
        ax.scatter(pred.observed, pred.predicted, s=18, marker='o', c='#ed9b26', alpha=0.48, edgecolors='none')
        ax.plot([lo, hi], [lo, hi], color='black', lw=1.0)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect('equal', adjustable='box')
        ax.grid(True, alpha=0.16, lw=0.5)
        mae_lbl = f'MAE={te_mae:.1f}±{te_mae_sd:.1f} nm' if target == 'emission' else f'MAE={te_mae:.4f}±{te_mae_sd:.4f} eV'
        handles = [
            Line2D([0], [0], marker='^', color='none', markerfacecolor='#78a9c4', markeredgecolor='none', markersize=5.5, label='Train mean'),
            Line2D([0], [0], marker='o', color='none', markerfacecolor='#ed9b26', markeredgecolor='none', markersize=5.5,
                   label=f'Test: $R^{{2}}$={tr2:.3f}±{te2:.3f}\n{mae_lbl}'),
            Line2D([0], [0], color='black', lw=1.1, label='Ideal line'),
        ]
        ax.legend(handles=handles, loc='upper left', fontsize=7.0, title=f"{r['model']}\n{r['sel_label']}", title_fontsize=8.0,
                  frameon=True, framealpha=0.93, edgecolor='0.8', handlelength=1.1, borderpad=0.35, labelspacing=0.28)
        ax.set_xlabel(f'Experimental {tlabel} ({unit})', fontsize=10)
        ax.set_ylabel(f'Predicted {tlabel} ({unit})', fontsize=10)
        ax.tick_params(labelsize=8.5)
        panel_tag(ax, tag)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.965, bottom=0.075, wspace=0.22, hspace=0.27)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    print('wrote', out_png)


def build_figure4(out_png):
    cases = [
        {'target': 'emission', 'tlabel': LAM, 'unit': 'nm', 'best_dir': 'wlem_svr_oracle_outer_r2_local_fine'},
        {'target': 'gap', 'tlabel': DEST, 'unit': 'eV', 'best_dir': 'gap_xgboost_oracle_outer_r2_confirm'},
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 8.6), dpi=300)
    letters = [['a', 'b'], ['c', 'd']]
    for target_idx, case in enumerate(cases):
        d = RESULTS / case['best_dir']
        metrics_df = pd.read_csv(d / 'outer_metrics.csv').sort_values('split')
        pred_df = pd.read_csv(d / 'outer_predictions.csv')
        best_row = metrics_df.loc[metrics_df.test_R2.idxmax()]
        split = int(best_row.split)
        split_df = pred_df[pred_df.split == split].sort_values('row_index')
        mean_df = pred_df.groupby('row_index', as_index=False).agg(observed=('observed', 'mean'), predicted=('predicted', 'mean'))
        mean_r2_mean = metrics_df.test_R2.mean()
        mean_mae = metrics_df.test_MAE.mean()
        r2_of_mean = r2_score(mean_df.observed, mean_df.predicted)
        for row_idx, is_mean in [(0, False), (1, True)]:
            ax = axes[row_idx, target_idx]
            data = mean_df if is_mean else split_df
            obs, pred = data.observed.to_numpy(), data.predicted.to_numpy()
            unit = case['unit']
            lo, hi = min(obs.min(), pred.min()), max(obs.max(), pred.max())
            pad = (hi - lo) * 0.06 or 1.0
            lo, hi = lo - pad, hi + pad
            ax.scatter(obs, pred, s=26, color='#e69f00', alpha=0.75, edgecolors='white', linewidths=0.25, label='Predictions')
            ax.plot([lo, hi], [lo, hi], color='black', lw=1.1, label='Ideal line')
            ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
            ax.set_aspect('equal', adjustable='box')
            ax.grid(True, alpha=0.18, lw=0.5)
            ax.set_xlabel(f"Experimental {case['tlabel']} ({unit})", fontsize=10.5)
            ax.set_ylabel(f"Predicted {case['tlabel']} ({unit})", fontsize=10.5)
            ax.tick_params(labelsize=9)
            if not is_mean:
                txt = f'$R^{{2}}$ = {r2_score(obs, pred):.4f}\nMAE = {mean_absolute_error(obs, pred):.2f} {unit}' if unit == 'nm' else f'$R^{{2}}$ = {r2_score(obs, pred):.4f}\nMAE = {mean_absolute_error(obs, pred):.4f} {unit}'
                y_leg = 0.84
            else:
                mae_str = f'{mean_mae:.2f} nm' if unit == 'nm' else f'{mean_mae:.4f} eV'
                txt = f'Mean $R^{{2}}$ = {mean_r2_mean:.4f}\nMean MAE = {mae_str}\n$R^{{2}}$ of mean = {r2_of_mean:.4f}'
                y_leg = 0.77
            ax.text(0.03, 0.98, txt, transform=ax.transAxes, fontsize=8.6, va='top', ha='left', linespacing=1.3,
                    bbox=dict(boxstyle='round,pad=0.32', facecolor='white', alpha=0.93, edgecolor='0.75'))
            ax.legend(loc='upper left', bbox_to_anchor=(0.01, y_leg), fontsize=8.0, frameon=False,
                      handlelength=1.2, borderpad=0.0, labelspacing=0.25)
            panel_tag(ax, f"({letters[row_idx][target_idx]})")
    fig.subplots_adjust(left=0.09, right=0.985, top=0.955, bottom=0.08, wspace=0.22, hspace=0.22)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    print('wrote', out_png)


def wrap_label(s):
    return s.replace('NumAromaticHeterocycles', 'NumAromatic-\nHeterocycles').replace('NumAromaticCarbocycles', 'NumAromatic-\nCarbocycles')


def build_shap_figure(target, out_png):
    data = np.load(SHAP_DIR / 'shap_per_split_plot_data.npz', allow_pickle=True)
    summary = json.loads((SHAP_DIR / 'shap_per_split_summary.json').read_text(encoding='utf-8'))
    key = 'emission' if target == 'emission' else 'gap'
    unit = 'nm' if target == 'emission' else 'eV'
    names = list(data['names_e' if key == 'emission' else 'names_g'])
    X = data['X_e' if key == 'emission' else 'X_g']
    S = data['S_e' if key == 'emission' else 'S_g']
    top15 = summary[key]['top15']
    top3 = summary[key]['top3']

    fig, axes = plt.subplots(2, 2, figsize=(11.4, 8.6), dpi=300)
    ax = axes[0, 0]
    vals = [r['mean_abs_shap'] for r in top15][::-1]
    labels = [wrap_label(r['feature']) for r in top15][::-1]
    colors = ['#b85c38' if l in top3 else '#356f86' for l in [r['feature'] for r in top15][::-1]]
    ax.barh(np.arange(15), vals, color=colors, alpha=0.88, height=0.72)
    ax.set_yticks(np.arange(15), labels, fontsize=8.2)
    ax.set_xlabel(f'Mean |SHAP| across 10 splits ({unit})', fontsize=10)
    ax.grid(axis='x', alpha=0.16)
    ax.tick_params(axis='x', labelsize=8.5)
    panel_tag(ax, '(a)')

    tags = ['(b)', '(c)', '(d)']
    positions = [(0, 1), (1, 0), (1, 1)]
    for (r_i, c_i), feature, tag in zip(positions, top3, tags):
        ax = axes[r_i, c_i]
        j = names.index(feature)
        x, sh = X[:, j], S[:, j]
        keep = np.abs(sh) > 1e-12
        xk, sk = x[keep], sh[keep]
        qs = summary[key]['quartiles'][feature]
        ax.scatter(xk, sk, s=13, alpha=0.30, color='#3b6e8c', edgecolors='none', label='Held-out SHAP')
        ax.plot(np.array(qs['mean_x']), np.array(qs['avg_shap']), color='#c3542d', marker='o', lw=2.2, markersize=5.5,
                label='Quartile mean (10-split avg.)')
        ax.axhline(0, color='black', lw=0.8, alpha=0.55)
        p1, p99 = np.percentile(sk, [2.0, 95.0])
        y_lo = min(p1, float(np.min(qs['avg_shap'])))
        y_hi = max(p99, float(np.max(qs['avg_shap'])))
        ypad = (y_hi - y_lo) * 0.14 if y_hi > y_lo else abs(y_hi) * 0.2 + 1e-4
        ax.set_ylim(y_lo - ypad, y_hi + ypad)
        ax.set_xlabel(f'{feature} (Å$^{{2}}$)' if feature in ('TPSA', 'PEOE_VSA3') else feature, fontsize=10)
        ax.set_ylabel(f'SHAP ({unit})', fontsize=10)
        ax.tick_params(labelsize=8.5)
        ax.grid(True, alpha=0.15)
        if tag == '(b)':
            ax.legend(loc='best', fontsize=7.5, frameon=True, framealpha=0.92, edgecolor='0.8')
        panel_tag(ax, tag)
    fig.subplots_adjust(left=0.15, right=0.985, top=0.955, bottom=0.085, wspace=0.28, hspace=0.28)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    print('wrote', out_png)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'reproduced_outputs' / 'figures')
    args = parser.parse_args()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    build_parity('emission', 'wlem', out / 'figure2.png')
    build_parity('gap', 'gap', out / 'figure3.png')
    build_figure4(out / 'figure4.png')
    build_shap_figure('emission', out / 'figure5.png')
    build_shap_figure('gap', out / 'figure6.png')


if __name__ == '__main__':
    main()
