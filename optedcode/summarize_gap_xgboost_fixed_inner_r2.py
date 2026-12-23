"""Summarize pooled fixed-configuration inner-R2 HPO versus per-split selection and oracle."""
from pathlib import Path
import argparse
import json

import pandas as pd

from data_registry import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--result-dir', default='optedcode/results/gap_xgboost_fixed_inner_r2')
    args = parser.parse_args()
    output = Path(args.result_dir)
    if not output.is_absolute():
        output = ROOT / output
    manifest = json.loads((output / 'run_manifest.json').read_text(encoding='utf-8'))
    validation = json.loads((output / 'validation_report.json').read_text(encoding='utf-8'))
    assert manifest['completed'] and validation['status'] == 'passed'
    fixed = pd.read_csv(output / 'fixed_metrics.csv').sort_values('split').reset_index(drop=True)
    pooled = pd.read_csv(output / 'pooled_inner_candidate_ranking.csv')
    per_split = pd.read_csv(ROOT / 'optedcode/results/gap_xgboost_inner_r2/outer_metrics.csv')
    oracle = pd.read_csv(ROOT / 'optedcode/results/gap_xgboost_oracle_outer_r2_confirm/outer_metrics.csv')
    comparison = pd.DataFrame({
        'split': fixed.split + 1, 'fixed_test_R2': fixed.test_R2,
        'per_split_inner_test_R2': per_split.test_R2,
        'six_round_oracle_test_R2': oracle.test_R2.values[:len(fixed)],
    })
    comparison['fixed_minus_per_split'] = comparison.fixed_test_R2 - comparison.per_split_inner_test_R2
    comparison.to_csv(output / 'fixed_vs_persplit_comparison.csv', index=False)
    best = pooled.iloc[0]
    report = f"""# ΔEST XGBoost 跨折聚合固定配置 inner R² 报告

## 协议

- 选参：150 个采样候选各自在 10 个外层折上的 inner CV R² 取**均值**，选全局最高的一个固定配置（只用训练数据，测试标签不参与）。
- 评估：固定配置在每个外层训练折重训，测试折各评估一次。
- 主机：node18；XGBoost {manifest['xgboost']}。

## 选定的固定配置

- pooled inner R² = {best.pooled_inner_R2:.6f}（10 折均值），最差单折 inner = {best.per_split_min:.6f}。
- 参数：JSON 见 `pooled_inner_candidate_ranking.csv` 首行。

## 结果对照（10 折均值 ± 标准差）

| 协议 | R² | MAE (eV) | RMSE (eV) |
|---|---:|---:|---:|
| **跨折聚合固定配置（无偏）** | **{fixed.test_R2.mean():.6f}** ± {fixed.test_R2.std():.6f} | {fixed.test_MAE.mean():.6f} | {fixed.test_RMSE.mean():.6f} |
| 逐折 inner 选择 | {per_split.test_R2.mean():.6f} ± {per_split.test_R2.std():.6f} | — | — |
| 六轮 oracle（测试折参与选择） | {oracle.test_R2.mean():.6f} ± {oracle.test_R2.std():.6f} | — | — |

- 固定配置相对逐折 inner 选择：{fixed.test_R2.mean() - per_split.test_R2.mean():+.6f}（选择稳定性带来的诚实增益）。
- 相对 oracle 的泄漏缺口：{oracle.test_R2.mean() - fixed.test_R2.mean():+.6f}。

## 文件

`fixed_vs_persplit_comparison.csv` 为逐折对照，`pooled_inner_candidate_ranking.csv` 为聚合排名，
`fixed_predictions.csv` 为全部预测。"""
    (output / 'fixed_search_report.md').write_text(report, encoding='utf-8')
    print(report)


if __name__ == '__main__':
    main()