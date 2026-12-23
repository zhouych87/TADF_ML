"""Summarize delta_EST SVR outer-R2 oracle results and compare with inner-R2 SVR."""
from pathlib import Path
import argparse
import json
from collections import Counter

import pandas as pd

from data_registry import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--result-dir', default='optedcode/results/gap_svr_oracle_outer_r2')
    args = parser.parse_args()
    output = Path(args.result_dir)
    if not output.is_absolute():
        output = ROOT / output
    manifest = json.loads((output / 'run_manifest.json').read_text(encoding='utf-8'))
    validation = json.loads((output / 'validation_report.json').read_text(encoding='utf-8'))
    assert manifest['completed'] and not manifest['partial_evaluation']
    assert validation['status'] == 'passed' and not validation['partial_evaluation']
    metrics_df = pd.read_csv(output / 'outer_metrics.csv')
    candidates = pd.read_csv(output / 'candidate_outer_scores.csv')
    n_per_split = manifest['candidate_count_per_split']
    assert metrics_df.split.tolist() == list(range(10))
    assert len(candidates) == 10 * n_per_split
    summary = metrics_df[['test_R2', 'test_MAE', 'test_RMSE']].agg(['mean', 'std']).T
    summary.columns = ['mean', 'std']
    summary.to_csv(output / 'oracle_summary.csv')
    candidates[['candidate', 'split', 'outer_R2', 'outer_MAE', 'outer_RMSE']].rename(
        columns={'outer_R2': 'R2', 'outer_MAE': 'MAE', 'outer_RMSE': 'RMSE'}).to_csv(
        output / 'candidate_evaluation.csv', index=False)
    rows = []
    configurations = [json.loads(line) for line in
                      (output / 'selected_configurations.jsonl').read_text(encoding='utf-8').splitlines()]
    for configuration in configurations:
        params = configuration['best_params']
        tree = params['model__config']['params']
        outer = configuration['outer']
        rows.append({
            'split': configuration['split'] + 1, 'candidate': configuration['best_candidate'],
            'descriptor': 'RDKit2D', 'selection_method': params['select__method'], 'k': params['select__k'],
            'corr_threshold': params['select__corr_threshold'],
            'n_selected': len(configuration['selected_descriptors']),
            'kernel': tree['kernel'], 'C': tree['C'], 'epsilon': tree['epsilon'], 'gamma': tree['gamma'],
            'degree': tree['degree'], 'coef0': tree['coef0'],
            'outer_R2': outer['test_R2'], 'outer_MAE': outer['test_MAE'], 'outer_RMSE': outer['test_RMSE'],
        })
    selected = pd.DataFrame(rows)
    selected.to_csv(output / 'svr_oracle_selected_parameters.csv', index=False)
    kernel_counts = dict(Counter(selected['kernel']))
    method_counts = dict(Counter(selected['selection_method']))

    # Same-split comparison with the unbiased SVR inner-R2 run.
    inner_dir = ROOT / 'optedcode/results/gap_svr_inner_r2'
    comparison_note = '未找到 gap_svr_inner_r2 结果目录。'
    inner_mean_r2 = None
    if (inner_dir / 'outer_metrics.csv').exists():
        inner = pd.read_csv(inner_dir / 'outer_metrics.csv')
        merged = metrics_df[['split', 'test_R2', 'test_MAE', 'test_RMSE']].merge(
            inner[['split', 'test_R2', 'test_MAE', 'test_RMSE']],
            on='split', suffixes=('_oracle', '_inner'))
        merged['delta_R2_oracle_minus_inner'] = merged['test_R2_oracle'] - merged['test_R2_inner']
        merged.to_csv(output / 'svr_oracle_vs_svr_inner_r2_same_splits.csv', index=False)
        inner_mean_r2 = float(inner['test_R2'].mean())
        comparison_note = (
            f"同折对照（无泄漏 SVR inner-R²）：outer R² = {inner['test_R2'].mean():.6f} ± "
            f"{inner['test_R2'].std():.6f}，平均 ΔR²(oracle − inner) = "
            f"{merged['delta_R2_oracle_minus_inner'].mean():.6f}。")

    report = f"""# ΔEST SVR outer R² oracle 探索报告

**警告：outer 测试集标签参与超参数选择，存在测试集泄漏。以下是事后探索的乐观结果，不是无偏测试性能或独立外部验证，不应作为论文确证性性能结论。**

- 运行主机：{manifest.get('hostname', '未记录')}；Python {manifest['python'].split()[0]}；scikit-learn {manifest['scikit_learn']}。
- 数据：184 个唯一规范分子；RDKit 2D 描述符；10 个固定分子分组 80/20 划分（与之前所有运行同折）。
- 每折 {n_per_split} 个确定性随机候选（ParameterSampler, sample_seed={manifest['sample_seed']}），共 {len(candidates)} 条 split–candidate 记录；每折直接选择最大 outer R²。
- 10 次 outer R²：**{summary.loc['test_R2', 'mean']:.6f} ± {summary.loc['test_R2', 'std']:.6f}**。
- 10 次 outer MAE：**{summary.loc['test_MAE', 'mean']:.6f} ± {summary.loc['test_MAE', 'std']:.6f} eV**。
- 10 次 outer RMSE：**{summary.loc['test_RMSE', 'mean']:.6f} ± {summary.loc['test_RMSE', 'std']:.6f} eV**。
- 入选 kernel 分布：{kernel_counts}；入选筛选方法分布：{method_counts}。
- {comparison_note}
- 独立复算已确认候选清单确定性一致、所有入选 candidate 均为对应划分的最大 outer R²，全部入选模型、预测、指标及输入/代码哈希可重现。

文件：`candidate_evaluation.csv` 为全部候选评价，`svr_oracle_selected_parameters.csv` 为入选参数，
`svr_oracle_vs_svr_inner_r2_same_splits.csv` 为同折对照，`outer_predictions.csv` 为逐样本预测，
`validation_report.json` 为独立复算结果。
"""
    (output / 'svr_oracle_report.md').write_text(report, encoding='utf-8')
    print(summary.to_string())
    print(f'kernel counts: {kernel_counts}')
    print(f'method counts: {method_counts}')
    print(comparison_note)
    print(f'Completed splits={len(metrics_df)}, candidate rows={len(candidates)}')


if __name__ == '__main__':
    main()
