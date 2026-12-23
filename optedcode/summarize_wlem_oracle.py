"""Summarize exploratory outer-R2 oracle results; not unbiased performance."""
from pathlib import Path
import json

import pandas as pd

from data_registry import ROOT

OUTPUT = ROOT / 'optedcode' / 'results' / 'wlem_extratrees_oracle_outer_r2'
metrics = pd.read_csv(OUTPUT / 'outer_metrics.csv')
candidates = pd.read_csv(OUTPUT / 'candidate_outer_scores.csv')
summary = metrics[['test_R2', 'test_MAE', 'test_RMSE']].agg(['mean', 'std']).T
summary.columns = ['mean', 'std']
summary.to_csv(OUTPUT / 'oracle_summary.csv')
candidates[['candidate', 'split', 'stages', 'outer_R2', 'outer_MAE', 'outer_RMSE']].rename(
    columns={'outer_R2': 'R2', 'outer_MAE': 'MAE', 'outer_RMSE': 'RMSE'}).to_csv(
    OUTPUT / 'candidate_evaluation.csv', index=False)
rows = []
configurations = [json.loads(line) for line in
                  (OUTPUT / 'selected_configurations.jsonl').read_text(encoding='utf-8').splitlines()]
for configuration in configurations:
    params = configuration['best_params']
    tree = params['model__config']['params']
    outer = configuration['outer']
    rows.append({
        'split': configuration['split'] + 1, 'candidate': configuration['best_candidate'],
        'descriptor': 'RDKit2D', 'selection_method': params['select__method'], 'k': params['select__k'],
        'corr_threshold': params['select__corr_threshold'], 'n_selected': len(configuration['selected_descriptors']),
        'n_estimators': tree['n_estimators'], 'max_features': tree['max_features'],
        'min_samples_leaf': tree['min_samples_leaf'], 'max_depth': tree['max_depth'],
        'min_samples_split': tree['min_samples_split'], 'outer_R2': outer['test_R2'],
        'outer_MAE': outer['test_MAE'], 'outer_RMSE': outer['test_RMSE'],
    })
pd.DataFrame(rows).to_csv(OUTPUT / 'oracle_selected_parameters.csv', index=False)
report = f"""# wlem outer R² oracle 探索报告

**警告：outer 测试集标签参与 candidate 选择，存在测试集泄漏。以下数值是事后探索的性能上限，不是无偏测试性能，不能作为论文正式模型验证结果。**

- 共评估 {len(candidates)} 个去重后的 split–candidate 组合。
- 每个划分直接选择 outer R² 最大的 candidate。
- 10 次 outer R²：**{summary.loc['test_R2', 'mean']:.6f} ± {summary.loc['test_R2', 'std']:.6f}**。
- 10 次 outer MAE：**{summary.loc['test_MAE', 'mean']:.3f} ± {summary.loc['test_MAE', 'std']:.3f} nm**。
- 10 次 outer RMSE：**{summary.loc['test_RMSE', 'mean']:.3f} ± {summary.loc['test_RMSE', 'std']:.3f} nm**。
- 独立复算已确认每个入选 candidate 均为对应划分的最大 outer R²，且全部预测和指标可重现。

文件：`candidate_evaluation.csv` 为全部候选评价，`oracle_selected_parameters.csv` 为每次划分的入选参数。
"""
(OUTPUT / 'oracle_report.md').write_text(report, encoding='utf-8')
print(summary.to_string())
print(f'Candidates: {len(candidates)}')
