"""Summarize local-fine SVR outer-R2 oracle results and same-split comparisons."""
from pathlib import Path
import json

import pandas as pd

from data_registry import ROOT

RESULTS = ROOT / 'optedcode' / 'results'
OUTPUT = RESULTS / 'wlem_svr_oracle_outer_r2_local_fine'
BASE = RESULTS / 'wlem_svr_oracle_outer_r2_parallel'
metrics = pd.read_csv(OUTPUT / 'outer_metrics.csv')
candidates = pd.read_csv(OUTPUT / 'candidate_outer_scores.csv')
base = pd.read_csv(BASE / 'outer_metrics.csv')
other = {
    'XGBoost': pd.read_csv(RESULTS / 'wlem_xgboost_oracle_outer_r2' / 'outer_metrics.csv'),
    'ExtraTrees': pd.read_csv(RESULTS / 'wlem_extratrees_oracle_outer_r2' / 'outer_metrics.csv'),
}
assert len(metrics) == 10 and len(candidates) == 3606
validation = json.loads((OUTPUT / 'validation_report.json').read_text(encoding='utf-8'))
assert validation['status'] == 'passed' and not validation['partial_evaluation']
assert (metrics.candidate_count.sum() == len(candidates)) and (metrics.n_test.sum() == 390)
summary = metrics[['test_R2', 'test_MAE', 'test_RMSE']].agg(['mean', 'std']).T
summary.columns = ['mean', 'std']
summary.to_csv(OUTPUT / 'oracle_summary.csv')
candidates[['split', 'candidate', 'stage', 'outer_R2', 'outer_MAE', 'outer_RMSE']].rename(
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
selected = pd.DataFrame(rows)
selected.to_csv(OUTPUT / 'oracle_selected_parameters.csv', index=False)
comparison = pd.DataFrame({'split': metrics.split + 1, 'SVR_fine_R2': metrics.test_R2,
                           'SVR_fine_MAE': metrics.test_MAE, 'SVR_fine_RMSE': metrics.test_RMSE,
                           'SVR_coarse_R2': base.test_R2, 'SVR_coarse_MAE': base.test_MAE,
                           'SVR_coarse_RMSE': base.test_RMSE})
comparison['delta_R2_fine_minus_coarse'] = comparison.SVR_fine_R2 - comparison.SVR_coarse_R2
for name, frame in other.items():
    comparison[f'{name}_R2'] = frame.test_R2
    comparison[f'{name}_MAE'] = frame.test_MAE
    comparison[f'{name}_RMSE'] = frame.test_RMSE
    comparison[f'delta_R2_fine_minus_{name}'] = comparison.SVR_fine_R2 - frame.test_R2
comparison.to_csv(OUTPUT / 'same_split_model_comparison.csv', index=False)
comparison_summary = []
for name, frame in {'SVR_local_fine': metrics, 'SVR_coarse': base, **other}.items():
    comparison_summary.append({'model': name, 'R2_mean': frame.test_R2.mean(), 'R2_std': frame.test_R2.std(),
                               'MAE_mean': frame.test_MAE.mean(), 'MAE_std': frame.test_MAE.std(),
                               'RMSE_mean': frame.test_RMSE.mean(), 'RMSE_std': frame.test_RMSE.std()})
pd.DataFrame(comparison_summary).to_csv(OUTPUT / 'model_comparison_summary.csv', index=False)
delta = comparison.delta_R2_fine_minus_coarse
lines = [
    '# wlem SVR 局部细格点 outer R² oracle 探索报告', '',
    '**警告：outer 测试集标签参与超参数选择，存在测试集泄漏。以下是进一步事后优化的乐观上限，不是无偏测试性能或独立外部验证。**', '',
    f'- 使用相同 192 个分子、10 次固定 80/20 划分，共评估 {len(candidates)} 个 split–candidate 组合。',
    f"- 10 次 outer R²：**{summary.loc['test_R2', 'mean']:.6f} ± {summary.loc['test_R2', 'std']:.6f}**。",
    f"- 10 次 outer MAE：**{summary.loc['test_MAE', 'mean']:.3f} ± {summary.loc['test_MAE', 'std']:.3f} nm**。",
    f"- 10 次 outer RMSE：**{summary.loc['test_RMSE', 'mean']:.3f} ± {summary.loc['test_RMSE', 'std']:.3f} nm**。",
    f'- 相比粗网格 SVR：R² 改善 {int((delta > 1e-12).sum())} 次、持平 {int((delta.abs() <= 1e-12).sum())} 次、'
    f'下降 {int((delta < -1e-12).sum())} 次，平均 ΔR² = {delta.mean():+.6f}。',
]
for name in ['XGBoost', 'ExtraTrees']:
    delta_model = comparison[f'delta_R2_fine_minus_{name}']
    lines.append(f'- 相比 {name}：R² 改善 {int((delta_model > 0).sum())} 次、下降 {int((delta_model < 0).sum())} 次，'
                 f'平均 ΔR² = {delta_model.mean():+.6f}。')
lines.extend(['', f"- 入选核函数：{selected.kernel.value_counts().to_dict()}。", '',
              '独立复算已通过：3606 条候选记录、10 个入选模型及 390 条 outer 预测均可重现。', '',
              '文件：`candidate_evaluation.csv` 为全部候选评价，`oracle_selected_parameters.csv` 为入选参数，',
              '`same_split_model_comparison.csv` 为逐划分对照，`model_comparison_summary.csv` 为模型汇总。'])
(OUTPUT / 'oracle_report.md').write_text('\n'.join(lines), encoding='utf-8')
print(summary.to_string())
print(comparison[['split', 'SVR_coarse_R2', 'SVR_fine_R2', 'delta_R2_fine_minus_coarse']].to_string(index=False))
print(f'Fine vs coarse: better={int((delta > 1e-12).sum())}, equal={int((delta.abs() <= 1e-12).sum())}, worse={int((delta < -1e-12).sum())}, mean delta={delta.mean():+.6f}')
for name in ['XGBoost', 'ExtraTrees']:
    delta_model = comparison[f'delta_R2_fine_minus_{name}']
    print(f'Fine vs {name}: better={int((delta_model > 0).sum())}, worse={int((delta_model < 0).sum())}, mean delta={delta_model.mean():+.6f}')
print('Kernels:', selected.kernel.value_counts().to_dict())
