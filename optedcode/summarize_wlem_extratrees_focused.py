"""Summarize focused wlem ExtraTrees test metrics without split selection."""
from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd

from data_registry import ROOT
from summarize_results import describe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--result-dir', default='optedcode/results/wlem_extratrees_focused')
    args = parser.parse_args()
    result_dir = Path(args.result_dir)
    if not result_dir.is_absolute():
        result_dir = ROOT / result_dir
    manifest = json.loads((result_dir / 'run_manifest.json').read_text(encoding='utf-8'))
    assert manifest['completed'] and not manifest['partial_evaluation']
    validation = json.loads((result_dir / 'validation_report.json').read_text(encoding='utf-8'))
    assert validation['status'] == 'passed' and not validation['partial_evaluation']
    outer = pd.read_csv(result_dir / 'outer_metrics.csv').sort_values('split')
    configurations = [json.loads(line) for line in
                      (result_dir / 'selected_configurations.jsonl').read_text(encoding='utf-8').splitlines()]
    fixed = pd.read_csv(ROOT / 'optedcode' / 'results' / 'random10_final' / 'fixed_extratrees_wlem_10splits.csv')
    original = pd.read_csv(ROOT / 'optedcode' / 'results' / 'random10_final' / 'outer_metrics.csv')
    original = original[original.target == 'emission'].sort_values('split')

    summary = {'splits': len(outer), 'records': manifest['records'], 'elapsed_seconds': outer.elapsed_seconds.sum()}
    for prefix in ['train', 'test']:
        for metric in ['R2', 'MAE', 'RMSE']:
            column = f'{prefix}_{metric}'
            mean, sd, half = describe(outer[column])
            summary[f'{column}_mean'], summary[f'{column}_sd'], summary[f'{column}_ci95_halfwidth'] = mean, sd, half
    summary_frame = pd.DataFrame([summary])
    summary_frame.to_csv(result_dir / 'optimization_summary.csv', index=False)

    parameter_rows = []
    for configuration in configurations:
        params = configuration['best_params']
        model = params['model__config']['params']
        parameter_rows.append({
            'split': configuration['split'] + 1,
            'best_candidate': configuration['best_candidate'],
            'feature_selection_method': params['select__method'], 'k': params['select__k'],
            'corr_threshold': params['select__corr_threshold'],
            'selected_descriptor_count': len(configuration['selected_descriptors']),
            **{key: value for key, value in model.items()},
        })
    parameters = pd.DataFrame(parameter_rows)
    parameters.to_csv(result_dir / 'selected_parameters.csv', index=False)

    comparison = pd.DataFrame({
        'split': outer.split + 1,
        'original_nested_ensemble_R2': original.r2.to_numpy(),
        'fixed_extratrees_R2': fixed.test_R2.to_numpy(),
        'focused_extratrees_R2': outer.test_R2.to_numpy(),
        'focused_minus_fixed_R2': outer.test_R2.to_numpy() - fixed.test_R2.to_numpy(),
        'focused_test_MAE': outer.test_MAE.to_numpy(),
        'focused_test_RMSE': outer.test_RMSE.to_numpy(),
    })
    comparison.to_csv(result_dir / 'split_comparison.csv', index=False)
    run_comparison = []
    for run, values in [
        ('original_nested_ensemble', original.r2.to_numpy()),
        ('fixed_extratrees', fixed.test_R2.to_numpy()),
        ('focused_extratrees', outer.test_R2.to_numpy()),
    ]:
        mean, sd, half = describe(values)
        run_comparison.append({'run': run, 'test_R2_mean': mean, 'test_R2_sd': sd, 'test_R2_ci95_halfwidth': half})
    run_comparison = pd.DataFrame(run_comparison)
    run_comparison.to_csv(result_dir / 'run_comparison.csv', index=False)

    lines = ['# wlem：RDKit＋ExtraTrees 聚焦嵌套优化', '',
             '每个外层训练集内评估 80 个候选；描述符筛选与 ExtraTrees 参数均只由内层 3 折结果确定。'
             '全部 10 个外层测试集均纳入报告，不选择最高 test R²。', '',
             '## 优化后结果', '',
             '| 指标 | Train 均值 ± SD | Test 均值 ± SD |',
             '|---|---:|---:|']
    for metric, unit in [('R2', ''), ('MAE', ' nm'), ('RMSE', ' nm')]:
        lines.append(f"| {metric} | {summary[f'train_{metric}_mean']:.4f} ± {summary[f'train_{metric}_sd']:.4f}{unit} | "
                     f"{summary[f'test_{metric}_mean']:.4f} ± {summary[f'test_{metric}_sd']:.4f}{unit} |")
    lines += ['', '## 每次划分的 test 结果', '',
              '| Split | 原嵌套集成 R² | 固定 ExtraTrees R² | 聚焦优化 R² | 优化－固定 | MAE（nm） | RMSE（nm） |',
              '|---:|---:|---:|---:|---:|---:|---:|']
    for row in comparison.itertuples():
        lines.append(f'| {row.split} | {row.original_nested_ensemble_R2:.4f} | {row.fixed_extratrees_R2:.4f} | '
                     f'{row.focused_extratrees_R2:.4f} | {row.focused_minus_fixed_R2:+.4f} | '
                     f'{row.focused_test_MAE:.3f} | {row.focused_test_RMSE:.3f} |')
    lines += ['', '## 每次入选参数', '',
              '| Split | 筛选方法 | k | 相关性阈值 | 树数 | max_features | min_samples_leaf | max_depth | min_samples_split |',
              '|---:|---|---:|---:|---:|---:|---:|---:|---:|']
    for row in parameters.itertuples():
        lines.append(f'| {row.split} | {row.feature_selection_method} | {row.k} | {row.corr_threshold} | '
                     f'{row.n_estimators} | {row.max_features} | {row.min_samples_leaf} | {row.max_depth} | '
                     f'{row.min_samples_split} |')
    lines += ['', '## 解释边界', '',
              '- 模型家族是在查看此前外层结果后选定的，因此即使所有调参都限于训练集，仍存在事后模型家族选择偏差。',
              '- 这些结果与此前固定模型使用相同十个测试划分，适合描述性比较，但不是独立外部验证。',
              '- 论文若采用该聚焦模型，应报告 10 次均值、SD 和逐次结果，不能只报道最高一次 test R²。', '']
    (result_dir / 'optimization_report.md').write_text('\n'.join(lines), encoding='utf-8')
    print(summary_frame.to_string(index=False))
    print(run_comparison.to_string(index=False))
    print(comparison.to_string(index=False))


if __name__ == '__main__':
    main()
