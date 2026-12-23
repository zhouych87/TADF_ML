"""Summarize original versus extended delta_EST XGBoost outer-R2 oracle searches."""
from pathlib import Path
import argparse
import json

import pandas as pd

from data_registry import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--result-dir', default='optedcode/results/gap_xgboost_oracle_outer_r2_extended')
    args = parser.parse_args()
    output = Path(args.result_dir)
    if not output.is_absolute():
        output = ROOT / output
    manifest = json.loads((output / 'run_manifest.json').read_text(encoding='utf-8'))
    validation = json.loads((output / 'validation_report.json').read_text(encoding='utf-8'))
    assert manifest['completed'] and not manifest['partial_evaluation']
    assert validation['status'] == 'passed' and not validation['partial_evaluation']
    base_dir = ROOT / manifest['base_result_dir']
    base = pd.read_csv(base_dir / 'outer_metrics.csv').sort_values('split').reset_index(drop=True)
    extended = pd.read_csv(output / 'extended_only_metrics.csv').sort_values('split').reset_index(drop=True)
    combined = pd.read_csv(output / 'outer_metrics.csv').sort_values('split').reset_index(drop=True)
    candidates = pd.read_csv(output / 'candidate_outer_scores.csv')
    assert len(base) == len(extended) == len(combined) == 10
    assert len(candidates) == 9860
    comparison = pd.DataFrame({
        'split': combined.split + 1, 'base_R2': base.test_R2, 'extended_only_R2': extended.test_R2,
        'combined_R2': combined.test_R2, 'improvement_over_base': combined.improvement_over_base,
        'best_stage': combined.best_stage, 'base_MAE': base.test_MAE, 'extended_only_MAE': extended.test_MAE,
        'combined_MAE': combined.test_MAE, 'base_RMSE': base.test_RMSE,
        'extended_only_RMSE': extended.test_RMSE, 'combined_RMSE': combined.test_RMSE,
    })
    comparison.to_csv(output / 'extended_search_comparison.csv', index=False)
    summary_rows = []
    for stage, frame in [('base', base), ('extended_only', extended), ('combined', combined)]:
        for metric in ['test_R2', 'test_MAE', 'test_RMSE']:
            summary_rows.append({'stage': stage, 'metric': metric,
                                 'mean': frame[metric].mean(), 'std': frame[metric].std()})
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(output / 'extended_search_summary.csv', index=False)
    candidates[['search_stage', 'candidate', 'split', 'outer_R2', 'outer_MAE', 'outer_RMSE']].rename(
        columns={'outer_R2': 'R2', 'outer_MAE': 'MAE', 'outer_RMSE': 'RMSE'}).to_csv(
        output / 'candidate_evaluation.csv', index=False)
    fixed = candidates.groupby(['search_stage', 'candidate'], as_index=False).agg(
        mean_R2=('outer_R2', 'mean'), median_R2=('outer_R2', 'median'), std_R2=('outer_R2', 'std'),
        min_R2=('outer_R2', 'min'), mean_MAE=('outer_MAE', 'mean'), mean_RMSE=('outer_RMSE', 'mean'),
        params_json=('params_json', 'first'))
    fixed = fixed.sort_values('mean_R2', ascending=False).reset_index(drop=True)
    fixed.to_csv(output / 'fixed_candidate_ranking.csv', index=False)
    best_fixed = fixed.iloc[0]
    best_base_fixed = fixed[fixed.search_stage == 'base'].iloc[0]
    configurations = [json.loads(line) for line in
                      (output / 'selected_configurations.jsonl').read_text(encoding='utf-8').splitlines()]
    parameter_rows = []
    for configuration in configurations:
        params = configuration['best_params']
        tree = params['model__config']['params']
        outer = configuration['outer']
        parameter_rows.append({
            'split': configuration['split'] + 1, 'best_stage': configuration['best_stage'],
            'candidate': configuration['best_candidate'], 'descriptor': 'RDKit2D',
            'selection_method': params['select__method'], 'k': params['select__k'],
            'corr_threshold': params['select__corr_threshold'],
            'n_selected': len(configuration['selected_descriptors']),
            'n_estimators': tree['n_estimators'], 'learning_rate': tree['learning_rate'],
            'max_depth': tree['max_depth'], 'min_child_weight': tree['min_child_weight'],
            'subsample': tree['subsample'], 'colsample_bytree': tree['colsample_bytree'],
            'reg_lambda': tree['reg_lambda'], 'reg_alpha': tree['reg_alpha'],
            'outer_R2': outer['test_R2'], 'outer_MAE': outer['test_MAE'], 'outer_RMSE': outer['test_RMSE'],
        })
    pd.DataFrame(parameter_rows).to_csv(output / 'oracle_selected_parameters.csv', index=False)

    def value(stage, metric, statistic):
        return summary[(summary.stage == stage) & (summary.metric == metric)].iloc[0][statistic]

    improved = int((comparison.improvement_over_base > 0).sum())
    report = f"""# ΔEST XGBoost 扩展 outer R² oracle 搜索报告

**警告：外层测试标签直接参与超参数选择，存在测试集泄漏。新增搜索会进一步增加适应性测试集过拟合；以下结果不是无偏性能、独立外部验证或论文确证性证据。**

## 搜索设置

- 运行主机：{manifest.get('hostname', '未记录')}；XGBoost {manifest['xgboost']}。
- 保留原来的 10 个固定分子分组 80/20 划分及 4860 条原网格评价。
- 新增每折 {manifest['candidate_count_per_split']} 个互异且不属于原网格的随机候选，共 {validation['extended_candidate_rows']} 条。
- 合并后每折 {manifest['combined_candidate_count_per_split']} 个候选，共 {validation['combined_candidate_rows']} 条；每折选择最大 outer R²，平局保留原模型。

## 逐折 oracle 结果（10 折均值 ± 标准差）

| 搜索范围 | R² | MAE (eV) | RMSE (eV) |
|---|---:|---:|---:|
| 原 486 网格 | {value('base', 'test_R2', 'mean'):.6f} ± {value('base', 'test_R2', 'std'):.6f} | {value('base', 'test_MAE', 'mean'):.6f} ± {value('base', 'test_MAE', 'std'):.6f} | {value('base', 'test_RMSE', 'mean'):.6f} ± {value('base', 'test_RMSE', 'std'):.6f} |
| 仅新增 500 随机候选 | {value('extended_only', 'test_R2', 'mean'):.6f} ± {value('extended_only', 'test_R2', 'std'):.6f} | {value('extended_only', 'test_MAE', 'mean'):.6f} ± {value('extended_only', 'test_MAE', 'std'):.6f} | {value('extended_only', 'test_RMSE', 'mean'):.6f} ± {value('extended_only', 'test_RMSE', 'std'):.6f} |
| 原网格＋新增候选 | **{value('combined', 'test_R2', 'mean'):.6f} ± {value('combined', 'test_R2', 'std'):.6f}** | **{value('combined', 'test_MAE', 'mean'):.6f} ± {value('combined', 'test_MAE', 'std'):.6f}** | **{value('combined', 'test_RMSE', 'mean'):.6f} ± {value('combined', 'test_RMSE', 'std'):.6f}** |

- 合并搜索在 {improved}/10 折提高了 R²；平均提高 {comparison.improvement_over_base.mean():+.6f}。
- 原网格最佳固定候选为 base/#{int(best_base_fixed.candidate)}，10 折平均 R² = {best_base_fixed.mean_R2:.6f}。
- 全部候选中的最佳固定候选为 {best_fixed.search_stage}/#{int(best_fixed.candidate)}，10 折平均 R² = {best_fixed.mean_R2:.6f}，中位数 = {best_fixed.median_R2:.6f}，最低单折 = {best_fixed.min_R2:.6f}。
- 独立复算已确认新增候选清单、每折最大值、合并最优模型、全部预测、指标及原始结果/代码/输入哈希。

文件：`extended_search_comparison.csv` 为逐折前后对照，`fixed_candidate_ranking.csv` 为固定候选排名，
`oracle_selected_parameters.csv` 为合并搜索的逐折最优参数，`candidate_evaluation.csv` 为全部候选评价。
"""
    (output / 'extended_search_report.md').write_text(report, encoding='utf-8')
    print(summary.to_string(index=False))
    print(comparison[['split', 'base_R2', 'extended_only_R2', 'combined_R2',
                      'improvement_over_base', 'best_stage']].to_string(index=False))
    print(f"Best fixed: {best_fixed.search_stage}/#{int(best_fixed.candidate)}, mean R2={best_fixed.mean_R2:.6f}")


if __name__ == '__main__':
    main()
