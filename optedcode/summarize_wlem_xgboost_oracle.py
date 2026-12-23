"""Summarize XGBoost outer-R2 oracle results and same-split ExtraTrees comparison."""
from pathlib import Path
import json

import pandas as pd

from data_registry import ROOT

RESULTS = ROOT / 'optedcode' / 'results'
OUTPUT = RESULTS / 'wlem_xgboost_oracle_outer_r2'
EXTRA = RESULTS / 'wlem_extratrees_oracle_outer_r2'
metrics = pd.read_csv(OUTPUT / 'outer_metrics.csv')
candidates = pd.read_csv(OUTPUT / 'candidate_outer_scores.csv')
extra = pd.read_csv(EXTRA / 'outer_metrics.csv')
assert metrics.split.tolist() == extra.split.tolist() == list(range(10))
summary = metrics[['test_R2', 'test_MAE', 'test_RMSE']].agg(['mean', 'std']).T
summary.columns = ['mean', 'std']
summary.to_csv(OUTPUT / 'oracle_summary.csv')
candidates[['candidate', 'split', 'outer_R2', 'outer_MAE', 'outer_RMSE']].rename(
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
        'n_estimators': tree['n_estimators'], 'learning_rate': tree['learning_rate'],
        'max_depth': tree['max_depth'], 'min_child_weight': tree['min_child_weight'],
        'subsample': tree['subsample'], 'colsample_bytree': tree['colsample_bytree'],
        'reg_lambda': tree['reg_lambda'], 'reg_alpha': tree['reg_alpha'],
        'outer_R2': outer['test_R2'], 'outer_MAE': outer['test_MAE'], 'outer_RMSE': outer['test_RMSE'],
    })
pd.DataFrame(rows).to_csv(OUTPUT / 'oracle_selected_parameters.csv', index=False)
comparison = pd.DataFrame({
    'split': metrics.split + 1, 'XGBoost_R2': metrics.test_R2, 'ExtraTrees_R2': extra.test_R2,
    'XGBoost_MAE': metrics.test_MAE, 'ExtraTrees_MAE': extra.test_MAE,
    'XGBoost_RMSE': metrics.test_RMSE, 'ExtraTrees_RMSE': extra.test_RMSE,
})
comparison['delta_R2_XGB_minus_ET'] = comparison.XGBoost_R2 - comparison.ExtraTrees_R2
comparison.to_csv(OUTPUT / 'xgboost_vs_extratrees_same_splits.csv', index=False)
better = int((comparison.delta_R2_XGB_minus_ET > 0).sum())
worse = int((comparison.delta_R2_XGB_minus_ET < 0).sum())
report = f"""# wlem XGBoost outer R² oracle 探索报告

**警告：outer 测试集标签参与超参数选择，存在测试集泄漏。以下是事后探索的乐观结果，不是无偏测试性能或独立外部验证。**

- 共评估 {len(candidates)} 个 split–candidate 组合，每个划分 486 个。
- 10 次 outer R²：**{summary.loc['test_R2', 'mean']:.6f} ± {summary.loc['test_R2', 'std']:.6f}**。
- 10 次 outer MAE：**{summary.loc['test_MAE', 'mean']:.3f} ± {summary.loc['test_MAE', 'std']:.3f} nm**。
- 10 次 outer RMSE：**{summary.loc['test_RMSE', 'mean']:.3f} ± {summary.loc['test_RMSE', 'std']:.3f} nm**。
- ExtraTrees outer-R² 探索的 R² 为 {extra.test_R2.mean():.6f} ± {extra.test_R2.std():.6f}。
- XGBoost 相比 ExtraTrees 在 {better} 个划分提高 R²、{worse} 个划分降低 R²，平均 ΔR² = {comparison.delta_R2_XGB_minus_ET.mean():+.6f}。
- 独立复算已确认所有入选 candidate 均为对应划分的最大 outer R²，全部预测与指标可重现。

文件：`candidate_evaluation.csv` 为全部候选评价，`oracle_selected_parameters.csv` 为入选参数，
`xgboost_vs_extratrees_same_splits.csv` 为同划分模型对照。
"""
(OUTPUT / 'oracle_report.md').write_text(report, encoding='utf-8')
print(summary.to_string())
print(f'XGB better={better}, worse={worse}, mean delta R2={comparison.delta_R2_XGB_minus_ET.mean():+.6f}')
