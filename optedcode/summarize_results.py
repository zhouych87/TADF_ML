"""Summarize nested optimization and compare identical outer folds with baseline."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from scipy.stats import t
from data_registry import ROOT, REGISTRY


def describe(values):
    values = np.asarray(values, dtype=float)
    half = float(t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else np.nan
    return float(values.mean()), float(values.std(ddof=1)) if len(values) > 1 else np.nan, half


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--result-dir', default='optedcode/results/optimized')
    args = parser.parse_args()
    result_dir = Path(args.result_dir)
    if not result_dir.is_absolute():
        result_dir = ROOT / result_dir
    manifest = json.loads((result_dir / 'run_manifest.json').read_text(encoding='utf-8'))
    metrics = pd.read_csv(result_dir / 'outer_metrics.csv')
    configurations = [json.loads(line) for line in (result_dir / 'selected_configurations.jsonl').read_text(encoding='utf-8').splitlines()]

    summaries = []
    component_rows = []
    for target, group in metrics.groupby('target'):
        row = {'target': target, 'outer_folds': len(group), 'ensemble_fold_fraction': group.ensemble_used.mean(),
               'elapsed_seconds': group.elapsed_seconds.sum()}
        for metric in ['r2', 'mae', 'rmse']:
            mean, sd, half = describe(group[metric])
            row[metric + '_mean'], row[metric + '_sd'], row[metric + '_ci95_halfwidth'] = mean, sd, half
        summaries.append(row)
    for configuration in configurations:
        for component in configuration['components']:
            if component['weight'] <= 1e-8:
                continue
            params = component['params']
            component_rows.append({
                'target': configuration['target'], 'split': configuration['split'],
                'algorithm': component['algorithm'], 'blocks': '+'.join(component['blocks']),
                'method': params['select__method'], 'k': params['select__k'],
                'corr_threshold': params['select__corr_threshold'],
                'weight': component['weight'], 'selected_feature_count': len(component['selected_features']),
            })
    components = pd.DataFrame(component_rows)
    components.to_csv(result_dir / 'selected_components.csv', index=False)
    summary = pd.DataFrame(summaries)
    summary.to_csv(result_dir / 'optimization_summary.csv', index=False)

    reference = pd.read_csv(ROOT / 'revision_analysis' / 'outer_fold_metrics.csv')
    reference_specs = {'emission': ('RDKit', 'XGBoost'), 'gap': ('Morgan', 'XGBoost')}
    paired_rows = []
    for target, (representation, model) in reference_specs.items():
        optimized = metrics[metrics.target == target]
        if optimized.empty:
            continue
        baseline = reference[(reference.target == target) & (reference.representation == representation) & (reference.model == model)]
        merged = optimized.merge(baseline, on=['target', 'split'], suffixes=('_optimized', '_reference'), validate='one_to_one')
        for _, row in merged.iterrows():
            paired_rows.append({
                'target': target, 'split': row.split,
                'optimized_r2': row.r2_optimized, 'reference_r2': row.r2_reference,
                'delta_r2_optimized_minus_reference': row.r2_optimized - row.r2_reference,
                'optimized_mae': row.mae_optimized, 'reference_mae': row.mae_reference,
                'mae_improvement_reference_minus_optimized': row.mae_reference - row.mae_optimized,
                'optimized_rmse': row.rmse_optimized, 'reference_rmse': row.rmse_reference,
                'rmse_improvement_reference_minus_optimized': row.rmse_reference - row.rmse_optimized,
            })
    paired = pd.DataFrame(paired_rows)
    paired.to_csv(result_dir / 'paired_outer_comparison.csv', index=False)
    paired_summaries = []
    for target, group in paired.groupby('target'):
        row = {'target': target, 'paired_folds': len(group)}
        for column in ['delta_r2_optimized_minus_reference', 'mae_improvement_reference_minus_optimized', 'rmse_improvement_reference_minus_optimized']:
            mean, sd, half = describe(group[column])
            row[column + '_mean'] = mean
            row[column + '_sd'] = sd
            row[column + '_ci95_halfwidth'] = half
        reference_mae = reference[(reference.target == target) & (reference.representation == reference_specs[target][0]) & (reference.model == reference_specs[target][1])].mae.mean()
        row['reference_mae_mean'] = reference_mae
        row['relative_mae_improvement_fraction'] = row['mae_improvement_reference_minus_optimized_mean'] / reference_mae
        paired_summaries.append(row)
    paired_summary = pd.DataFrame(paired_summaries)
    paired_summary.to_csv(result_dir / 'paired_summary.csv', index=False)

    units = {'emission': 'nm', 'gap': 'eV'}
    digits = {'emission': 3, 'gap': 4}
    lines = [
        '# Nested optimization report', '',
        'This report is generated from saved outer-test predictions. It is not a claim of external validation.', '',
        f"Protocol: {manifest['outer']['folds']} outer folds × {manifest['outer']['repeats']} repeats; "
        f"{manifest['inner']['folds']}-fold inner CV; {manifest['inner']['random_configurations']} random configurations per outer fold.", '',
        f"Partial diagnostic evaluation: {manifest['partial_evaluation']}.", '',
        '| Target | Outer folds | R² mean ± SD | MAE mean ± SD | RMSE mean ± SD | Ensemble folds |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for _, row in summary.iterrows():
        target = row.target
        d = digits[target]
        lines.append(f"| {target} | {int(row.outer_folds)} | {row.r2_mean:.3f} ± {row.r2_sd:.3f} | "
                     f"{row.mae_mean:.{d}f} ± {row.mae_sd:.{d}f} {units[target]} | "
                     f"{row.rmse_mean:.{d}f} ± {row.rmse_sd:.{d}f} {units[target]} | {row.ensemble_fold_fraction:.1%} |")
    lines += ['', '## Paired comparison with the revised reference', '',
              'Positive ΔR² and positive MAE/RMSE improvement favor optimization. The reference is RDKit–XGBoost for emission and Morgan–XGBoost for ΔEST. These are matched-fold diagnostics, not independent significance tests.', '',
              '| Target | ΔR² mean ± SD | MAE improvement | Relative MAE improvement |',
              '|---|---:|---:|---:|']
    for _, row in paired_summary.iterrows():
        d = digits[row.target]
        lines.append(f"| {row.target} | {row.delta_r2_optimized_minus_reference_mean:.3f} ± {row.delta_r2_optimized_minus_reference_sd:.3f} | "
                     f"{row.mae_improvement_reference_minus_optimized_mean:.{d}f} {units[row.target]} | "
                     f"{row.relative_mae_improvement_fraction:.1%} |")
    lines += ['', '## Training-fold selections', '']
    for target in manifest['targets']:
        subset = components[components.target == target]
        if subset.empty:
            continue
        algorithms = subset.groupby('algorithm').size().sort_values(ascending=False)
        blocks = subset.groupby('blocks').size().sort_values(ascending=False)
        opt3d_folds = subset[subset.blocks.str.contains('OPT3D')].split.nunique()
        lines.append(f"- {target}: algorithms {algorithms.to_dict()}; representation selections {blocks.to_dict()}; "
                     f"OPT3D occurred in {opt3d_folds} outer folds.")
    lines += ['', '## OPT3D search boundary', '',
              'Only these existing matrices were eligible: emission sL/nsc = 0.1/300 and 1.0/40; ΔEST sL/nsc = 0.02/380 and 0.1/60. No new descriptor matrices can be generated without source coordinates and the original OPT3D generator.', '',
              '## Interpretation limits', '',
              '- The original 0.83/0.80 headline values used a different, leaky/best-split protocol and are not valid optimization targets.',
              '- Nested selection prevents new outer-test leakage in this run, but cannot undo upstream data cleaning or representation-grid selection already performed on the full datasets.',
              '- Random row folds do not establish molecule-, replicate- or scaffold-separated generalization.',
              '- Improvement, if present, remains conditional until confirmed with restored structures and independent external data.', '']
    (result_dir / 'optimization_report.md').write_text('\n'.join(lines), encoding='utf-8')
    print(summary.to_string(index=False))
    print(paired_summary.to_string(index=False))
    print(f'Report: {result_dir / "optimization_report.md"}')


if __name__ == '__main__':
    main()
