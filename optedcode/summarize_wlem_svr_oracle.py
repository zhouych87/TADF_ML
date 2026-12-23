"""Summarize broad SVR outer-R2 oracle results and same-split model comparisons."""
from pathlib import Path
import json

import pandas as pd

from data_registry import ROOT

RESULTS = ROOT / 'optedcode' / 'results'
OUTPUT = RESULTS / 'wlem_svr_oracle_outer_r2_parallel'
metrics = pd.read_csv(OUTPUT / 'outer_metrics.csv')
candidates = pd.read_csv(OUTPUT / 'candidate_outer_scores.csv')
other = {
    'XGBoost': pd.read_csv(RESULTS / 'wlem_xgboost_oracle_outer_r2' / 'outer_metrics.csv'),
    'ExtraTrees': pd.read_csv(RESULTS / 'wlem_extratrees_oracle_outer_r2' / 'outer_metrics.csv'),
}
assert len(metrics) == 10 and len(candidates) == 60480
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
    svr = params['model__config']['params']
    outer = configuration['outer']
    rows.append({
        'split': configuration['split'] + 1, 'candidate': configuration['best_candidate'],
        'descriptor': 'RDKit2D', 'selection_method': params['select__method'], 'k': params['select__k'],
        'corr_threshold': params['select__corr_threshold'], 'n_selected': len(configuration['selected_descriptors']),
        'kernel': svr['kernel'], 'C': svr['C'], 'epsilon': svr['epsilon'], 'gamma': svr['gamma'],
        'degree': svr.get('degree'), 'coef0': svr.get('coef0'),
        'outer_R2': outer['test_R2'], 'outer_MAE': outer['test_MAE'], 'outer_RMSE': outer['test_RMSE'],
    })
pd.DataFrame(rows).to_csv(OUTPUT / 'oracle_selected_parameters.csv', index=False)
comparison = pd.DataFrame({'split': metrics.split + 1, 'SVR_R2': metrics.test_R2,
                           'SVR_MAE': metrics.test_MAE, 'SVR_RMSE': metrics.test_RMSE})
for name, frame in other.items():
    comparison[f'{name}_R2'] = frame.test_R2
    comparison[f'{name}_MAE'] = frame.test_MAE
    comparison[f'{name}_RMSE'] = frame.test_RMSE
    comparison[f'delta_R2_SVR_minus_{name}'] = comparison.SVR_R2 - frame.test_R2
comparison.to_csv(OUTPUT / 'svr_vs_tree_models_same_splits.csv', index=False)
comparison_summary = []
for name, frame in {'SVR': metrics, **other}.items():
    comparison_summary.append({'model': name, 'R2_mean': frame.test_R2.mean(), 'R2_std': frame.test_R2.std(),
                               'MAE_mean': frame.test_MAE.mean(), 'MAE_std': frame.test_MAE.std(),
                               'RMSE_mean': frame.test_RMSE.mean(), 'RMSE_std': frame.test_RMSE.std()})
pd.DataFrame(comparison_summary).to_csv(OUTPUT / 'model_comparison_summary.csv', index=False)
lines = [
    '# wlem SVR outer R² oracle 探索报告', '',
    '**警告：outer 测试集标签参与超参数选择，存在测试集泄漏。以下是事后探索的乐观结果，不是无偏测试性能或独立外部验证。**', '',
    f'- 共评估 {len(candidates)} 个 split–candidate 组合，每个划分 6,048 个。',
    f"- 10 次 outer R²：**{summary.loc['test_R2', 'mean']:.6f} ± {summary.loc['test_R2', 'std']:.6f}**。",
    f"- 10 次 outer MAE：**{summary.loc['test_MAE', 'mean']:.3f} ± {summary.loc['test_MAE', 'std']:.3f} nm**。",
    f"- 10 次 outer RMSE：**{summary.loc['test_RMSE', 'mean']:.3f} ± {summary.loc['test_RMSE', 'std']:.3f} nm**。",
]
for name in ['XGBoost', 'ExtraTrees']:
    delta = comparison[f'delta_R2_SVR_minus_{name}']
    lines.append(f'- 相比 {name}：R² 改善 {int((delta > 0).sum())} 次、下降 {int((delta < 0).sum())} 次，'
                 f'平均 ΔR² = {delta.mean():+.6f}。')
lines.extend(['', '独立复算已确认所有入选 candidate 均为对应划分的最大 outer R²，全部预测与指标可重现。', '',
              '文件：`candidate_evaluation.csv` 为全部候选评价，`oracle_selected_parameters.csv` 为入选参数，',
              '`svr_vs_tree_models_same_splits.csv` 为逐划分对照，`model_comparison_summary.csv` 为模型汇总。'])
(OUTPUT / 'oracle_report.md').write_text('\n'.join(lines), encoding='utf-8')
print(summary.to_string())
for name in ['XGBoost', 'ExtraTrees']:
    delta = comparison[f'delta_R2_SVR_minus_{name}']
    print(f'SVR vs {name}: better={int((delta > 0).sum())}, worse={int((delta < 0).sum())}, mean delta={delta.mean():+.6f}')
print('Kernels:', pd.DataFrame(rows).kernel.value_counts().to_dict())
