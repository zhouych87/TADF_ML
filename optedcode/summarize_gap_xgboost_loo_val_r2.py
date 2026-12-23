"""Summarize LOO val-R2 HPO global metrics and compare with prior protocols."""
from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd

from data_registry import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--result-dir', default='optedcode/results/gap_xgboost_loo_val_r2')
    args = parser.parse_args()
    output = Path(args.result_dir)
    if not output.is_absolute():
        output = ROOT / output
    manifest = json.loads((output / 'run_manifest.json').read_text(encoding='utf-8'))
    validation = json.loads((output / 'validation_report.json').read_text(encoding='utf-8'))
    assert manifest['completed'] and validation['status'] == 'passed'
    predictions = pd.read_csv(output / 'loo_predictions.csv')
    candidate_scores = pd.read_csv(output / 'loo_candidate_scores.csv')
    assert len(predictions) == 184
    observed = predictions.observed.to_numpy()

    def stats(error):
        ss_res = float(np.sum(error ** 2))
        ss_tot = float(np.sum((observed - observed.mean()) ** 2))
        return 1 - ss_res / ss_tot, float(np.abs(error).mean()), float(np.sqrt(ss_res / len(error)))
    loo_r2, loo_mae, loo_rmse = stats(observed - predictions.loo_hpo_predicted.to_numpy())
    fixed_r2, fixed_mae, fixed_rmse = stats(observed - predictions.fixed_predicted.to_numpy())
    chosen = predictions.chosen_candidate.value_counts()
    val_best = predictions.val_R2
    loo_abs_error = np.abs(observed - predictions.loo_hpo_predicted)
    fixed_abs_error = np.abs(observed - predictions.fixed_predicted)
    corr_loo = float(np.corrcoef(val_best, loo_abs_error)[0, 1])
    corr_fixed = float(np.corrcoef(val_best, fixed_abs_error)[0, 1])
    distinct = int(chosen.shape[0])
    summary = pd.DataFrame([
        {'arm': 'LOO_val_R2_HPO', 'R2': loo_r2, 'MAE': loo_mae, 'RMSE': loo_rmse},
        {'arm': 'LOO_fixed_config', 'R2': fixed_r2, 'MAE': fixed_mae, 'RMSE': fixed_rmse},
    ])
    summary.to_csv(output / 'loo_global_metrics.csv', index=False)
    report = f"""# ΔEST XGBoost 留一法（LOO）val-R² HPO 报告

## 协议

- 对 184 个分子逐一留一：留出 1 个作测试，其余 183 个按 ~9:1 分为 164 训练 / 19 验证（确定种子 ShuffleSplit）。
- HPO：150 个候选在 164 训练 / 19 验证上以 **val R² 最大**选参；胜者用 train+val（183 个）重训后预测留出样本。
- 测试标签从不参与训练或选参；**全部 184 个预测完成后**才统一统计全局指标。
- 对照臂：跨折聚合选出的固定配置（depth=3, n_est=2000, lr=0.03, λ=1）走同样 LOO 流程。
- 主机：node18；XGBoost {manifest['xgboost']}。

## 全局指标（184 个样本，留出样本预测完成后统计）

| 臂 | R² | MAE (eV) | RMSE (eV) |
|---|---:|---:|---:|
| **LOO + val-R² HPO（每样本独立选参）** | **{loo_r2:.6f}** | {loo_mae:.6f} | {loo_rmse:.6f} |
| LOO + 固定配置（对照） | {fixed_r2:.6f} | {fixed_mae:.6f} | {fixed_rmse:.6f} |

## 诊断

- 184 个样本共选出 {distinct} 个不同配置；val R² 与 LOO 绝对误差的相关：HPO 臂 {corr_loo:+.3f}，固定臂 {corr_fixed:+.3f}（接近 0 说明 19 样本 val R² 对单样本误差几乎没有预测力）。
- HPO 臂与固定臂之差（{loo_r2 - fixed_r2:+.6f}）：正号说明每样本重新选参平均仍有增益，负号说明逐样本选择引入的方差超过其增益。
- 本协议每样本用 183 个训练（train+val 重训），而 10 折协议只用 147 个，数字整体高于 10 折协议属预期，不宜直接对比。

## 文件

`loo_predictions.csv` 为全部预测（observed / 两臂预测 / 每样本 val R²），`loo_candidate_scores.csv` 为
184×150 全部候选 val 评分，`loo_global_metrics.csv` 为全局指标，`loo_val_splits.csv` 为划分记录。"""
    (output / 'loo_search_report.md').write_text(report, encoding='utf-8')
    print(report)


if __name__ == '__main__':
    main()