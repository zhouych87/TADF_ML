"""Summarize SVR maximum-inner-CV-R2 HPO and same-split comparisons."""
import json
import pandas as pd

from data_registry import ROOT

RESULTS = ROOT / 'optedcode' / 'results'
OUTPUT = RESULTS / 'wlem_svr_inner_r2'
metrics = pd.read_csv(OUTPUT / 'outer_metrics.csv')
candidates = pd.read_csv(OUTPUT / 'inner_candidate_scores.csv')
coarse = pd.read_csv(RESULTS / 'wlem_svr_oracle_outer_r2_parallel' / 'outer_metrics.csv')
fine = pd.read_csv(RESULTS / 'wlem_svr_oracle_outer_r2_local_fine' / 'outer_metrics.csv')
assert len(metrics) == 10 and len(candidates) == 60480
validation = json.loads((OUTPUT / 'validation_report.json').read_text(encoding='utf-8'))
assert validation['status'] == 'passed' and not validation['partial_evaluation']
summary = metrics[['best_inner_R2', 'test_R2', 'test_MAE', 'test_RMSE']].agg(['mean', 'std']).T
summary.columns = ['mean', 'std']
summary.to_csv(OUTPUT / 'inner_hpo_summary.csv')
candidates[['split', 'candidate', 'rank_r2', 'inner_r2', 'inner_mse', 'inner_mae']].rename(
    columns={'inner_r2': 'inner_R2', 'inner_mse': 'inner_MSE', 'inner_mae': 'inner_MAE'}).to_csv(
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
        'inner_R2': outer['best_inner_R2'], 'inner_MSE': outer['best_inner_MSE'], 'inner_MAE': outer['best_inner_MAE'],
        'outer_R2': outer['test_R2'], 'outer_MAE': outer['test_MAE'], 'outer_RMSE': outer['test_RMSE'],
    })
selected = pd.DataFrame(rows)
selected.to_csv(OUTPUT / 'inner_selected_parameters.csv', index=False)
comparison = pd.DataFrame({
    'split': metrics.split + 1, 'inner_R2': metrics.best_inner_R2,
    'SVR_inner_selected_outer_R2': metrics.test_R2, 'SVR_inner_selected_outer_MAE': metrics.test_MAE,
    'SVR_inner_selected_outer_RMSE': metrics.test_RMSE,
    'SVR_outer_selected_coarse_R2': coarse.test_R2, 'SVR_outer_selected_fine_R2': fine.test_R2,
})
comparison['delta_R2_inner_minus_outer_coarse'] = comparison.SVR_inner_selected_outer_R2 - coarse.test_R2
comparison['delta_R2_inner_minus_outer_fine'] = comparison.SVR_inner_selected_outer_R2 - fine.test_R2
comparison.to_csv(OUTPUT / 'inner_vs_outer_selection_same_splits.csv', index=False)
model_summary = []
for name, frame in {'SVR_inner_R2_selection': metrics, 'SVR_outer_R2_coarse': coarse, 'SVR_outer_R2_local_fine': fine}.items():
    model_summary.append({'selection': name, 'R2_mean': frame.test_R2.mean(), 'R2_std': frame.test_R2.std(),
                          'MAE_mean': frame.test_MAE.mean(), 'MAE_std': frame.test_MAE.std(),
                          'RMSE_mean': frame.test_RMSE.mean(), 'RMSE_std': frame.test_RMSE.std()})
pd.DataFrame(model_summary).to_csv(OUTPUT / 'selection_method_comparison_summary.csv', index=False)
lines = [
    '# wlem SVR＋inner R² HPO 报告', '',
    '- 使用相同 192 个分子及固定 10 次 80/20 划分。',
    '- 每次仅以训练集内 3 折分组交叉验证的平均 R² 选择超参数；outer 测试集不参与选参。',
    f'- 每个划分 6,048 个候选，共 {len(candidates)} 个 split–candidate 组合。',
    f"- 入选候选的 inner R²：**{summary.loc['best_inner_R2', 'mean']:.6f} ± {summary.loc['best_inner_R2', 'std']:.6f}**。",
    f"- 10 次 outer R²：**{summary.loc['test_R2', 'mean']:.6f} ± {summary.loc['test_R2', 'std']:.6f}**。",
    f"- 10 次 outer MAE：**{summary.loc['test_MAE', 'mean']:.3f} ± {summary.loc['test_MAE', 'std']:.3f} nm**。",
    f"- 10 次 outer RMSE：**{summary.loc['test_RMSE', 'mean']:.3f} ± {summary.loc['test_RMSE', 'std']:.3f} nm**。",
]
for name, column in [('outer R² 粗网格', 'delta_R2_inner_minus_outer_coarse'),
                     ('outer R² 局部细调', 'delta_R2_inner_minus_outer_fine')]:
    delta = comparison[column]
    lines.append(f'- 相比 {name}：outer R² 提高 {int((delta > 0).sum())} 次、下降 {int((delta < 0).sum())} 次，'
                 f'平均 ΔR² = {delta.mean():+.6f}。')
lines.extend(['', f"- 入选核函数：{selected.kernel.value_counts().to_dict()}。", '',
              '独立复算已通过：所有入选候选均为对应划分的最大 inner R²，其 3 折指标、最终模型及 390 条 outer 预测均可重现。',
              '- 注意：SVR 模型家族及宽网格是事后确定并在这组重复划分上开发的，因此仍不属于独立外部验证。', '',
              '文件：`candidate_evaluation.csv` 为全部候选评价，`inner_selected_parameters.csv` 为入选参数，',
              '`inner_vs_outer_selection_same_splits.csv` 为逐划分对照，`selection_method_comparison_summary.csv` 为汇总。'])
(OUTPUT / 'inner_hpo_report.md').write_text('\n'.join(lines), encoding='utf-8')
print(summary.to_string())
print(comparison.to_string(index=False))
print('Kernels:', selected.kernel.value_counts().to_dict())
