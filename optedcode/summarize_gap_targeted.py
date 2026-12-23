"""Summarize the frozen second-round delta_EST run without fold selection."""
from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from data_registry import ROOT
from summarize_results import describe


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--result-dir', default='optedcode/results/gap_targeted_optimized')
    args = parser.parse_args()
    result_dir = Path(args.result_dir)
    if not result_dir.is_absolute():
        result_dir = ROOT / result_dir
    manifest = json.loads((result_dir / 'run_manifest.json').read_text(encoding='utf-8'))
    assert manifest['completed']
    metrics = pd.read_csv(result_dir / 'outer_metrics.csv')
    predictions = pd.read_csv(result_dir / 'outer_predictions.csv')
    components_saved = pd.read_csv(result_dir / 'component_outer_predictions.csv')
    configurations = [json.loads(line) for line in
                      (result_dir / 'selected_configurations.jsonl').read_text(encoding='utf-8').splitlines()]
    row = {'outer_folds': len(metrics), 'records': manifest['data']['records'],
           'unique_molecules': manifest['data']['unique_molecules'],
           'ensemble_fold_fraction': metrics.ensemble_used.mean(),
           'train_mean_nonzero_fold_fraction': (metrics.train_mean_weight > 1e-8).mean(),
           'train_mean_weight_mean': metrics.train_mean_weight.mean(),
           'elapsed_seconds': metrics.elapsed_seconds.sum()}
    for metric in ['r2', 'mae', 'rmse']:
        mean, sd, half = describe(metrics[metric])
        row[f'{metric}_mean'], row[f'{metric}_sd'], row[f'{metric}_ci95_halfwidth'] = mean, sd, half
    summary = pd.DataFrame([row])
    summary.to_csv(result_dir / 'optimization_summary.csv', index=False)

    component_rows = []
    for configuration in configurations:
        for component in configuration['components']:
            if component['weight'] <= 1e-8:
                continue
            params = component['params']
            component_rows.append({
                'split': configuration['split'], 'algorithm': component['algorithm'],
                'blocks': '+'.join(component['blocks']), 'sl': component['sl'], 'nsc': component['nsc'],
                'weight': component['weight'], 'method': params.get('select__method'),
                'k': params.get('select__k'), 'corr_threshold': params.get('select__corr_threshold'),
                'selected_feature_count': len(component['selected_features']),
            })
    selected = pd.DataFrame(component_rows)
    selected.to_csv(result_dir / 'selected_components.csv', index=False)

    baseline_rows = []
    for split_id, group in predictions.groupby('split'):
        baseline = components_saved[(components_saved.split == split_id) &
                                    (components_saved.algorithm == 'TrainMean')].sort_values('row_index')
        group = group.sort_values('row_index')
        np.testing.assert_array_equal(baseline.row_index.to_numpy(), group.row_index.to_numpy())
        baseline_rows.append({'split': split_id,
                              'dummy_r2': r2_score(group.observed, baseline.predicted),
                              'dummy_mae': mean_absolute_error(group.observed, baseline.predicted),
                              'dummy_rmse': mean_squared_error(group.observed, baseline.predicted) ** 0.5})
    baseline = pd.DataFrame(baseline_rows)
    comparison = pd.DataFrame([
        {'run': 'first_curated', **{f'{metric}_mean': value for metric, value in
                                    pd.read_csv(ROOT / 'optedcode' / 'results' / 'curated_opt3d_optimized' /
                                                'outer_metrics.csv').query('target == "gap"')[['r2', 'mae', 'rmse']].mean().items()}},
        {'run': 'second_targeted_fresh_splits', 'r2_mean': metrics.r2.mean(),
         'mae_mean': metrics.mae.mean(), 'rmse_mean': metrics.rmse.mean()},
        {'run': 'second_train_mean_baseline', 'r2_mean': baseline.dummy_r2.mean(),
         'mae_mean': baseline.dummy_mae.mean(), 'rmse_mean': baseline.dummy_rmse.mean()},
    ])
    comparison.to_csv(result_dir / 'run_comparison.csv', index=False)
    convergence_path = result_dir / 'convergence_audit.json'
    convergence = json.loads(convergence_path.read_text(encoding='utf-8')) if convergence_path.is_file() else None

    lines = ['# ΔEST 第二轮定向优化报告', '',
             '第二轮设计在查看第一轮残差后冻结；本报告使用新的随机重复划分，但仍是同一批 184 个分子，不是独立外部验证。', '',
             f"内层每折评估 {manifest['inner']['random_configurations']} 个候选；所有模型、特征、sL／nsc 和集成权重均由训练折内部决定。", '',
             '## 总体结果', '',
             '| 运行 | R² 均值 | MAE 均值（eV） | RMSE 均值（eV） |',
             '|---|---:|---:|---:|']
    for item in comparison.itertuples():
        lines.append(f'| {item.run} | {item.r2_mean:.4f} | {item.mae_mean:.4f} | {item.rmse_mean:.4f} |')
    lines += ['',
              f"第二轮 R² 为 {metrics.r2.mean():.4f} ± {metrics.r2.std(ddof=1):.4f}，"
              f"MAE 为 {metrics.mae.mean():.4f} ± {metrics.mae.std(ddof=1):.4f} eV。",
              f"训练均值组件在 {(metrics.train_mean_weight > 1e-8).sum()}/{len(metrics)} 折具有非零权重，"
              f"平均权重 {metrics.train_mean_weight.mean():.3f}。"]
    if convergence is not None:
        lines += [f"已重新拟合 {convergence['nonzero_components_refit']} 个非零权重组件并复现其外折预测；"
                  f"最终 Huber 组件及内层拟合的收敛警告数为 {convergence['selected_huber_convergence_warnings']}。"]
    lines += ['', '## 各折结果', '',
              '| 划分 | 重复 | 折 | R² | MAE（eV） | 基线 MAE（eV） | 训练均值权重 |',
              '|---:|---:|---:|---:|---:|---:|---:|']
    for metric in metrics.itertuples():
        dummy = baseline[baseline.split == metric.split].iloc[0]
        lines.append(f'| {metric.split} | {metric.repeat} | {metric.fold} | {metric.r2:.4f} | '
                     f'{metric.mae:.4f} | {dummy.dummy_mae:.4f} | {metric.train_mean_weight:.3f} |')
    lines += ['', '## 非零权重组件', '']
    if selected.empty:
        lines.append('无非零权重组件。')
    else:
        algorithms = selected.groupby('algorithm').size().sort_values(ascending=False).to_dict()
        blocks = selected[selected.algorithm != 'TrainMean'].groupby('blocks').size().sort_values(ascending=False).to_dict()
        lines.append(f'- 模型频次：{algorithms}。')
        lines.append(f'- 表示组合频次：{blocks}。')
    lines += ['', '## 解释边界', '',
              '- 第二轮搜索方向由第一轮外折残差诊断启发，因此新随机划分只能减少原折位复用，不能等同独立外部确认。',
              '- 没有删除极端目标或高残差分子，也没有根据第二轮外折结果挑选最佳折。',
              '- 力场构象和二维指纹仅是分子表示；ΔEST 的可预测性仍受数据规模、化学覆盖和实验目标一致性限制。', '']
    (result_dir / 'optimization_report.md').write_text('\n'.join(lines), encoding='utf-8')
    print(summary.to_string(index=False))
    print(comparison.to_string(index=False))
    print(f'Report: {result_dir / "optimization_report.md"}')


if __name__ == '__main__':
    main()
