"""Summarize same-split wlem model comparisons without selecting by test score."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

from data_registry import ROOT

RESULTS = ROOT / 'optedcode' / 'results'
OUTPUT = RESULTS / 'wlem_extratrees_grid_fine'


def load_metrics():
    frames = []
    original = pd.read_csv(RESULTS / 'random10_final' / 'outer_metrics.csv')
    original = original[original['target'] == 'emission'].copy()
    original = original.rename(columns={'r2': 'test_R2', 'mae': 'test_MAE', 'rmse': 'test_RMSE',
                                        'train_r2': 'train_R2'})
    original['method'] = 'Original nested ensemble'
    frames.append(original)

    fixed = pd.read_csv(RESULTS / 'random10_final' / 'fixed_extratrees_wlem_10splits.csv')
    fixed['split'] = fixed['split'] - 1
    fixed['method'] = 'Fixed ExtraTrees'
    frames.append(fixed)

    for method, directory in [
        ('Random-focused ExtraTrees', 'wlem_extratrees_focused'),
        ('Coarse-grid ExtraTrees', 'wlem_extratrees_grid_coarse'),
        ('Fine-grid ExtraTrees', 'wlem_extratrees_grid_fine'),
    ]:
        frame = pd.read_csv(RESULTS / directory / 'outer_metrics.csv')
        frame['method'] = method
        frames.append(frame)
    columns = ['method', 'split', 'train_R2', 'test_R2', 'test_MAE', 'test_RMSE']
    combined = pd.concat([frame.reindex(columns=columns) for frame in frames], ignore_index=True)
    assert len(combined) == 50
    assert not combined.groupby(['method', 'split']).size().ne(1).any()
    return combined.sort_values(['method', 'split'])


def main():
    combined = load_metrics()
    combined.to_csv(OUTPUT / 'same_split_metrics_all_models.csv', index=False)
    summary = combined.groupby('method', sort=False)[['test_R2', 'test_MAE', 'test_RMSE']].agg(['mean', 'std'])
    summary.columns = ['_'.join(column) for column in summary.columns]
    summary = summary.reset_index()
    summary.to_csv(OUTPUT / 'model_comparison_summary.csv', index=False)

    wide = combined.pivot(index='split', columns='method', values='test_R2')
    fine = wide['Fine-grid ExtraTrees']
    comparisons = {}
    for method in ['Original nested ensemble', 'Fixed ExtraTrees', 'Random-focused ExtraTrees', 'Coarse-grid ExtraTrees']:
        delta = fine - wide[method]
        comparisons[method] = {
            'fine_better': int((delta > 1e-12).sum()),
            'equal': int(delta.abs().le(1e-12).sum()),
            'fine_worse': int((delta < -1e-12).sum()),
            'mean_delta_R2': float(delta.mean()),
        }

    selected_rows = []
    configurations = [json.loads(line) for line in
                      (OUTPUT / 'selected_configurations.jsonl').read_text(encoding='utf-8').splitlines()]
    for configuration in configurations:
        params = configuration['best_params']
        tree = params['model__config']['params']
        outer = configuration['outer']
        selected_rows.append({
            'split': configuration['split'] + 1,
            'descriptor': 'RDKit2D', 'selection_method': params['select__method'],
            'k': params['select__k'], 'corr_threshold': params['select__corr_threshold'],
            'n_selected': len(configuration['selected_descriptors']),
            'n_estimators': tree['n_estimators'], 'max_features': tree['max_features'],
            'min_samples_leaf': tree['min_samples_leaf'], 'max_depth': tree['max_depth'],
            'min_samples_split': tree['min_samples_split'],
            'test_R2': outer['test_R2'], 'test_MAE': outer['test_MAE'], 'test_RMSE': outer['test_RMSE'],
        })
    pd.DataFrame(selected_rows).to_csv(OUTPUT / 'fine_selected_parameters.csv', index=False)

    order = ['Original nested ensemble', 'Fixed ExtraTrees', 'Random-focused ExtraTrees',
             'Coarse-grid ExtraTrees', 'Fine-grid ExtraTrees']
    indexed = summary.set_index('method')
    lines = [
        '# wlem ExtraTrees 格点优化报告', '',
        '## 相同 10 个外层划分的测试表现', '',
        '数值为均值 ± 样本标准差；MAE 和 RMSE 单位为 nm。', '',
        '| 方法 | Test R² | Test MAE | Test RMSE |',
        '|---|---:|---:|---:|',
    ]
    for method in order:
        row = indexed.loc[method]
        lines.append(f"| {method} | {row.test_R2_mean:.6f} ± {row.test_R2_std:.6f} | "
                     f"{row.test_MAE_mean:.3f} ± {row.test_MAE_std:.3f} | "
                     f"{row.test_RMSE_mean:.3f} ± {row.test_RMSE_std:.3f} |")
    lines.extend(['', '## 细格点相对各方法的逐划分 R² 对照', ''])
    for method, comparison in comparisons.items():
        lines.append(f"- 对比 {method}：改善 {comparison['fine_better']} 次，相同 {comparison['equal']} 次，"
                     f"下降 {comparison['fine_worse']} 次；平均 ΔR² = {comparison['mean_delta_R2']:+.6f}。")
    best_method = max(order, key=lambda method: indexed.loc[method, 'test_R2_mean'])
    lines.extend(['', '## 结论', '',
                  f"按 10 次测试 R² 平均值，当前最高的是 **{best_method}**，不是细格点模型。"
                  '细格点仅改善部分划分，不能据最高单次测试 R² 宣称整体优化成功。', '',
                  '所有 ExtraTrees 聚焦与格点搜索均在查看此前结果后开展，且重复使用相同外层划分；'
                  '这些结果属于事后模型优化比较，不是独立外部验证。', '',
                  '完整逐次指标见 `same_split_metrics_all_models.csv`，汇总见 `model_comparison_summary.csv`，'
                  '细格点参数见 `fine_selected_parameters.csv`。'])
    (OUTPUT / 'optimization_report.md').write_text('\n'.join(lines), encoding='utf-8')
    print(indexed.loc[order].to_string())
    print(json.dumps(comparisons, indent=2))
    print(f'Best mean test R2: {best_method}')


if __name__ == '__main__':
    main()
