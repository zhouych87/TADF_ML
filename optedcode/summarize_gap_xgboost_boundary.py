"""Summarize boundary versus prior delta_EST XGBoost outer-R2 oracle searches."""
from pathlib import Path
import argparse
import json

import pandas as pd

from data_registry import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--result-dir', default='optedcode/results/gap_xgboost_oracle_outer_r2_boundary')
    args = parser.parse_args()
    output = Path(args.result_dir)
    if not output.is_absolute():
        output = ROOT / output
    manifest = json.loads((output / 'run_manifest.json').read_text(encoding='utf-8'))
    validation = json.loads((output / 'validation_report.json').read_text(encoding='utf-8'))
    assert manifest['completed'] and not manifest['partial_evaluation']
    assert validation['status'] == 'passed' and not validation['partial_evaluation']
    previous_dir = ROOT / manifest['previous_result_dir']
    previous = pd.read_csv(previous_dir / 'outer_metrics.csv').sort_values('split').reset_index(drop=True)
    boundary = pd.read_csv(output / 'boundary_only_metrics.csv').sort_values('split').reset_index(drop=True)
    combined = pd.read_csv(output / 'outer_metrics.csv').sort_values('split').reset_index(drop=True)
    candidates = pd.read_csv(output / 'candidate_outer_scores.csv')
    assert len(previous) == len(boundary) == len(combined) == 10
    assert len(candidates) == 15860
    comparison = pd.DataFrame({
        'split': combined.split + 1, 'previous_R2': previous.test_R2, 'boundary_only_R2': boundary.test_R2,
        'combined_R2': combined.test_R2, 'improvement_over_previous': combined.improvement_over_previous,
        'previous_best_stage': combined.previous_best_stage, 'best_stage': combined.best_stage,
        'previous_MAE': previous.test_MAE, 'boundary_only_MAE': boundary.test_MAE,
        'combined_MAE': combined.test_MAE, 'previous_RMSE': previous.test_RMSE,
        'boundary_only_RMSE': boundary.test_RMSE, 'combined_RMSE': combined.test_RMSE,
    })
    comparison.to_csv(output / 'boundary_search_comparison.csv', index=False)
    summary_rows = []
    for stage, frame in [('previous_combined', previous), ('boundary_only', boundary), ('final_combined', combined)]:
        for metric in ['test_R2', 'test_MAE', 'test_RMSE']:
            summary_rows.append({'stage': stage, 'metric': metric,
                                 'mean': frame[metric].mean(), 'std': frame[metric].std()})
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(output / 'boundary_search_summary.csv', index=False)
    candidates[['search_stage', 'candidate', 'split', 'outer_R2', 'outer_MAE', 'outer_RMSE']].rename(
        columns={'outer_R2': 'R2', 'outer_MAE': 'MAE', 'outer_RMSE': 'RMSE'}).to_csv(
        output / 'candidate_evaluation.csv', index=False)
    fixed = candidates.groupby(['search_stage', 'candidate'], as_index=False).agg(
        mean_R2=('outer_R2', 'mean'), median_R2=('outer_R2', 'median'), std_R2=('outer_R2', 'std'),
        min_R2=('outer_R2', 'min'), mean_MAE=('outer_MAE', 'mean'), mean_RMSE=('outer_RMSE', 'mean'),
        params_json=('params_json', 'first')).sort_values('mean_R2', ascending=False).reset_index(drop=True)
    fixed.to_csv(output / 'fixed_candidate_ranking.csv', index=False)
    best_fixed = fixed.iloc[0]
    best_previous_fixed = fixed[fixed.search_stage != 'boundary'].iloc[0]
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

    improved = int((comparison.improvement_over_previous > 0).sum())
    report = f"""# ΔEST XGBoost 边界定向 outer R² oracle 搜索报告

**警告：外层测试标签直接参与超参数选择。连续四轮在同一批外层折上搜索会不断增加适应性测试集过拟合；结果不是无偏性能、独立外部验证或论文确证性证据。**

## 搜索设置

- 运行主机：{manifest.get('hostname', '未记录')}；XGBoost {manifest['xgboost']}。
- 复用前三轮 {validation['previous_candidate_rows']} 条评价，划分保持不变。
- 新增每折 {manifest['candidate_count_per_split']} 个边界定向候选，共 {validation['boundary_candidate_rows']} 条；全部与此前候选不同。
- 累计每折 {manifest['combined_candidate_count_per_split']} 个候选，共 {validation['combined_candidate_rows']} 条；平局保留此前模型。

## 逐折 oracle 结果（10 折均值 ± 标准差）

| 搜索范围 | R² | MAE (eV) | RMSE (eV) |
|---|---:|---:|---:|
| 前三轮合并 | {value('previous_combined', 'test_R2', 'mean'):.6f} ± {value('previous_combined', 'test_R2', 'std'):.6f} | {value('previous_combined', 'test_MAE', 'mean'):.6f} ± {value('previous_combined', 'test_MAE', 'std'):.6f} | {value('previous_combined', 'test_RMSE', 'mean'):.6f} ± {value('previous_combined', 'test_RMSE', 'std'):.6f} |
| 仅边界定向候选 | {value('boundary_only', 'test_R2', 'mean'):.6f} ± {value('boundary_only', 'test_R2', 'std'):.6f} | {value('boundary_only', 'test_MAE', 'mean'):.6f} ± {value('boundary_only', 'test_MAE', 'std'):.6f} | {value('boundary_only', 'test_RMSE', 'mean'):.6f} ± {value('boundary_only', 'test_RMSE', 'std'):.6f} |
| 四轮累计 | **{value('final_combined', 'test_R2', 'mean'):.6f} ± {value('final_combined', 'test_R2', 'std'):.6f}** | **{value('final_combined', 'test_MAE', 'mean'):.6f} ± {value('final_combined', 'test_MAE', 'std'):.6f}** | **{value('final_combined', 'test_RMSE', 'mean'):.6f} ± {value('final_combined', 'test_RMSE', 'std'):.6f}** |

- 边界定向搜索在 {improved}/10 折进一步提高了 R²；相对前三轮平均提高 {comparison.improvement_over_previous.mean():+.6f}。
- 前三轮最佳固定候选为 {best_previous_fixed.search_stage}/#{int(best_previous_fixed.candidate)}，平均 R² = {best_previous_fixed.mean_R2:.6f}。
- 四轮最佳固定候选为 {best_fixed.search_stage}/#{int(best_fixed.candidate)}，平均 R² = {best_fixed.mean_R2:.6f}，中位数 = {best_fixed.median_R2:.6f}，最低单折 = {best_fixed.min_R2:.6f}。
- 独立复算已确认边界候选清单、每折最大值、累计最优模型、预测、指标及前三轮结果/代码/输入哈希。

文件：`boundary_search_comparison.csv` 为逐折对照，`fixed_candidate_ranking.csv` 为固定候选排名，
`oracle_selected_parameters.csv` 为累计搜索的逐折最优参数，`candidate_evaluation.csv` 为全部候选评价。
"""
    (output / 'boundary_search_report.md').write_text(report, encoding='utf-8')
    print(summary.to_string(index=False))
    print(comparison[['split', 'previous_R2', 'boundary_only_R2', 'combined_R2',
                      'improvement_over_previous', 'best_stage']].to_string(index=False))
    print(f"Best fixed: {best_fixed.search_stage}/#{int(best_fixed.candidate)}, mean R2={best_fixed.mean_R2:.6f}")


if __name__ == '__main__':
    main()
