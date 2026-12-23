"""Summarize all random10 splits without selecting a favorable partition."""
from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from data_registry import ROOT
from optimize import metrics as calculate_metrics
from optimize_random10 import TARGET_SPECS, make_feature_space
from summarize_results import describe


def summary_row(target, run, protocol, frame):
    row = {'target': target, 'run': run, 'protocol': protocol, 'outer_partitions': len(frame)}
    for metric in ['r2', 'mae', 'rmse']:
        mean, sd, half = describe(frame[metric])
        row[f'{metric}_mean'], row[f'{metric}_sd'], row[f'{metric}_ci95_halfwidth'] = mean, sd, half
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--result-dir', default='optedcode/results/random10_optimized')
    args = parser.parse_args()
    result_dir = Path(args.result_dir)
    if not result_dir.is_absolute():
        result_dir = ROOT / result_dir
    manifest = json.loads((result_dir / 'run_manifest.json').read_text(encoding='utf-8'))
    assert manifest['completed']
    validation_path = result_dir / 'validation_report.json'
    validation = json.loads(validation_path.read_text(encoding='utf-8')) if validation_path.is_file() else None
    if validation is not None:
        assert validation['status'] in {'passed', 'warning'}
    outer = pd.read_csv(result_dir / 'outer_metrics.csv')
    predictions = pd.read_csv(result_dir / 'outer_predictions.csv')
    partitions = pd.read_csv(result_dir / 'outer_test_partitions.csv')
    configurations = [json.loads(line) for line in
                      (result_dir / 'selected_configurations.jsonl').read_text(encoding='utf-8').splitlines()]
    units = {'emission': 'nm', 'gap': 'eV'}
    labels = {'emission': 'λem', 'gap': 'ΔEST'}
    digits = {'emission': 3, 'gap': 4}

    summary_rows, baseline_rows, comparison_rows, component_rows = [], [], [], []
    for target in manifest['targets']:
        group = outer[outer.target == target].sort_values('split')
        row = summary_row(target, 'random10_optimized', '10 random 80/20 splits', group)
        row.update({
            'records': manifest['data'][target]['records'],
            'unique_molecules': manifest['data'][target]['unique_molecules'],
            'ensemble_split_fraction': group.ensemble_used.mean(),
            'elapsed_seconds': group.elapsed_seconds.sum(),
            'r2_median': group.r2.median(), 'r2_min': group.r2.min(), 'r2_max': group.r2.max(),
            'train_mean_weight_mean': group.train_mean_weight.mean() if 'train_mean_weight' in group else np.nan,
        })
        summary_rows.append(row)
        comparison_rows.append(row)
        space = make_feature_space(target)
        target_partitions = partitions[partitions.target == target]
        target_predictions = predictions[predictions.target == target]
        for split_id, test_group in target_predictions.groupby('split'):
            partition = target_partitions[target_partitions.split == split_id].iloc[0]
            train = np.asarray(list(map(int, partition.train_indices.split(','))), dtype=int)
            test_group = test_group.sort_values('row_index')
            baseline_prediction = np.full(len(test_group), space.y[train].mean())
            baseline_rows.append({
                'target': target, 'split': split_id, 'n_train': len(train), 'n_test': len(test_group),
                **calculate_metrics(test_group.observed.to_numpy(), baseline_prediction),
            })
        baseline = pd.DataFrame([item for item in baseline_rows if item['target'] == target])
        comparison_rows.append(summary_row(target, 'random10_train_mean_baseline', 'Same 10 random 80/20 splits', baseline))

        previous_path = ROOT / 'optedcode' / 'results' / 'curated_opt3d_optimized' / 'outer_metrics.csv'
        if previous_path.is_file():
            previous = pd.read_csv(previous_path)
            previous = previous[previous.target == target]
            comparison_rows.append(summary_row(target, 'previous_curated', '5-fold CV × 3 repeats', previous))
        if target == 'gap':
            targeted_path = ROOT / 'optedcode' / 'results' / 'gap_targeted_optimized' / 'outer_metrics.csv'
            if targeted_path.is_file():
                previous = pd.read_csv(targeted_path)
                comparison_rows.append(summary_row(target, 'previous_gap_targeted', 'Fresh 5-fold CV × 3 repeats', previous))

    summary = pd.DataFrame(summary_rows)
    baseline_frame = pd.DataFrame(baseline_rows)
    comparison = pd.DataFrame(comparison_rows)
    summary.to_csv(result_dir / 'optimization_summary.csv', index=False)
    baseline_frame.to_csv(result_dir / 'train_mean_baseline_metrics.csv', index=False)
    comparison.to_csv(result_dir / 'evaluation_comparison.csv', index=False)

    for configuration in configurations:
        for component in configuration['components']:
            if component['weight'] <= 1e-8:
                continue
            params = component['params']
            component_rows.append({
                'target': configuration['target'], 'split': configuration['split'],
                'algorithm': component['algorithm'], 'blocks': '+'.join(component['blocks']),
                'sl': component['sl'], 'nsc': component['nsc'], 'weight': component['weight'],
                'method': params.get('select__method'), 'k': params.get('select__k'),
                'corr_threshold': params.get('select__corr_threshold'),
                'selected_feature_count': len(component['selected_features']),
            })
    selected = pd.DataFrame(component_rows)
    selected.to_csv(result_dir / 'selected_components.csv', index=False)
    algorithm_frequency = (selected.groupby(['target', 'algorithm'])
                           .agg(nonzero_components=('weight', 'size'), splits=('split', 'nunique'),
                                mean_weight=('weight', 'mean'), total_weight=('weight', 'sum'))
                           .reset_index().sort_values(['target', 'nonzero_components'], ascending=[True, False]))
    algorithm_frequency.to_csv(result_dir / 'algorithm_frequency.csv', index=False)
    representations = selected[selected.algorithm != 'TrainMean']
    representation_frequency = (representations.groupby(['target', 'blocks'])
                                .agg(nonzero_components=('weight', 'size'), splits=('split', 'nunique'),
                                     mean_weight=('weight', 'mean')).reset_index()
                                .sort_values(['target', 'nonzero_components'], ascending=[True, False]))
    representation_frequency.to_csv(result_dir / 'representation_frequency.csv', index=False)
    opt = selected[selected.sl.notna()]
    opt_settings = (opt.groupby(['target', 'sl', 'nsc'])
                    .agg(nonzero_components=('weight', 'size'), splits=('split', 'nunique'),
                         mean_weight=('weight', 'mean')).reset_index()
                    .sort_values(['target', 'nonzero_components'], ascending=[True, False]))
    opt_settings.to_csv(result_dir / 'opt3d_selected_settings.csv', index=False)

    membership = (predictions.groupby(['target', 'row_index', 'canonical_smiles'])
                  .agg(test_appearances=('split', 'nunique'), splits=('split', lambda x: ','.join(map(str, sorted(set(x))))))
                  .reset_index())
    membership.to_csv(result_dir / 'test_membership_counts.csv', index=False)
    membership_summary = (membership.groupby('target').test_appearances
                          .agg(unique_test_molecules='size', mean_appearances='mean', max_appearances='max')
                          .reset_index())
    membership_summary.to_csv(result_dir / 'test_membership_summary.csv', index=False)

    lines = ['# 10 次随机 80/20 训练－测试划分优化报告', '',
             '本报告汇总全部预先生成的随机划分，不挑选最佳一次。模型、描述符、OPT3D sL／nsc 和集成权重均只在外层训练集内部优化。', '',
             '此前主结果采用外层 5 折 × 3 重复；本结果采用 10 次随机 80/20 划分，二者不是同一评估协议。', '',
             f"内层为 3 折分组交叉验证；λem 每次搜索 {manifest['inner']['random_configurations'].get('emission', '—')} 个候选，"
             f"ΔEST 每次搜索 {manifest['inner']['random_configurations'].get('gap', '—')} 个候选。", '',
             '## 主要结果', '',
             '| 目标 | 唯一分子 | 每次训练／测试 | 随机划分 | R² 均值 ± SD | MAE 均值 ± SD | RMSE 均值 ± SD |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for _, row in summary.iterrows():
        target = row.target
        d = digits[target]
        counts = manifest['data'][target]['expected_train_test_counts'][0]
        lines.append(f"| {labels[target]} | {int(row.records)} | {counts[0]}／{counts[1]} | {int(row.outer_partitions)} | "
                     f"{row.r2_mean:.4f} ± {row.r2_sd:.4f} | {row.mae_mean:.{d}f} ± {row.mae_sd:.{d}f} {units[target]} | "
                     f"{row.rmse_mean:.{d}f} ± {row.rmse_sd:.{d}f} {units[target]} |")
    if manifest.get('combined_run'):
        lines += ['', 'λem 的 10 次结果来自首次运行中已完整完成的部分；ΔEST 因无关的 PLS 数值失败而使用稳定实现全部重算。两部分来源文件哈希均在最终验证中复核。']
    if manifest.get('numerical_stability'):
        lines.append(f"数值稳定设置：PLS 成分数不超过训练矩阵秩；Huber 最大迭代次数为 {manifest['numerical_stability']['huber_max_iter']}。该修复由训练折数值失败触发，与外层测试表现无关。")
    if validation is not None:
        lines += ['', f"独立验证状态：**{validation['status']}**。划分、样本顺序、分子隔离、外折指标、集成预测、内层 OOF 权重及训练折特征筛选均已复核。"]
        if validation.get('final_nonzero_components_refit'):
            lines.append(f"重新拟合 {validation.get('nonzero_components_refit', 0)} 个非零权重组件并复现外折预测；"
                         f"这些最终拟合的收敛警告数为 {validation.get('nonzero_component_convergence_warnings', 0)}，"
                         f"入选 Huber 组件及其内层拟合的收敛警告数为 {validation.get('selected_huber_convergence_warnings', 0)}。")

    lines += ['', '## 各次随机划分', '',
              '| 目标 | 次数 | 训练／测试 | R² | MAE | RMSE | 集成 |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for row in outer.sort_values(['target', 'split']).itertuples():
        d = digits[row.target]
        lines.append(f'| {labels[row.target]} | {row.split_number} | {row.n_train}／{row.n_test} | '
                     f'{row.r2:.4f} | {row.mae:.{d}f} {units[row.target]} | {row.rmse:.{d}f} {units[row.target]} | '
                     f'{"是" if row.ensemble_used else "否"} |')

    lines += ['', '## 与此前 5-CV 结果的描述性对照', '',
              '| 目标 | 运行 | 协议 | 划分／折数 | R² 均值 ± SD | MAE 均值 | RMSE 均值 |',
              '|---|---|---|---:|---:|---:|---:|']
    for row in comparison.itertuples():
        d = digits[row.target]
        lines.append(f'| {labels[row.target]} | {row.run} | {row.protocol} | {row.outer_partitions} | '
                     f'{row.r2_mean:.4f} ± {row.r2_sd:.4f} | {row.mae_mean:.{d}f} {units[row.target]} | '
                     f'{row.rmse_mean:.{d}f} {units[row.target]} |')
    lines += ['', '这些差值不是配对消融：随机种子、测试成员和评估协议均不同，不能把指标变化直接解释为模型提升或退化。']

    lines += ['', '## 实际入选的模型与表示', '']
    for target in manifest['targets']:
        algorithms = algorithm_frequency[algorithm_frequency.target == target]
        lines.append(f"- {labels[target]} 模型频次：" + '；'.join(
            f'{item.algorithm} {item.nonzero_components} 个非零组件／{item.splits} 次划分'
            for item in algorithms.itertuples()) + '。')
        opt_subset = opt_settings[opt_settings.target == target]
        if not opt_subset.empty:
            lines.append(f"- {labels[target]} 非零 OPT3D 组件的 (sL, nsc)：" + '；'.join(
                f'({item.sl:g}, {int(item.nsc)}) × {item.nonzero_components}'
                for item in opt_subset.itertuples()) + '。')

    lines += ['', '## 测试集重复与解释边界', '']
    for row in membership_summary.itertuples():
        lines.append(f'- {labels[row.target]}：10 次测试集合计覆盖 {row.unique_test_molecules} 个不同分子，'
                     f'每个出现分子平均进入测试集 {row.mean_appearances:.2f} 次，最多 {row.max_appearances} 次。')
    lines += [
        '- 随机 80/20 划分的测试集可以重叠，逐次指标和预测并非相互独立；SD 描述划分间波动，不是外部验证置信区间。',
        '- 当前仍是同一批分子上的模型开发与评估，不是骨架分离或独立外部验证。',
        '- 未根据任何一次外层测试表现调整搜索空间，也未删除极端目标或高残差分子。',
        '- 力场构象是计算表示；预测能力仍受样本规模、化学覆盖和目标值一致性限制。', '',
    ]
    (result_dir / 'optimization_report.md').write_text('\n'.join(lines), encoding='utf-8')
    print(summary.to_string(index=False))
    print(comparison.to_string(index=False))
    print(f'Report: {result_dir / "optimization_report.md"}')


if __name__ == '__main__':
    main()
