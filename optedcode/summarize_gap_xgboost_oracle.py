"""Summarize delta_EST XGBoost outer-R2 oracle results."""
from pathlib import Path
import argparse
import json

import pandas as pd

from data_registry import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--result-dir', default='optedcode/results/gap_xgboost_oracle_outer_r2')
    args = parser.parse_args()
    output = Path(args.result_dir)
    if not output.is_absolute():
        output = ROOT / output
    manifest = json.loads((output / 'run_manifest.json').read_text(encoding='utf-8'))
    validation = json.loads((output / 'validation_report.json').read_text(encoding='utf-8'))
    assert manifest['completed'] and not manifest['partial_evaluation']
    assert validation['status'] == 'passed' and not validation['partial_evaluation']
    metrics = pd.read_csv(output / 'outer_metrics.csv')
    candidates = pd.read_csv(output / 'candidate_outer_scores.csv')
    assert metrics.split.tolist() == list(range(10))
    assert len(candidates) == 4860
    summary = metrics[['test_R2', 'test_MAE', 'test_RMSE']].agg(['mean', 'std']).T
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
            'n_estimators': tree['n_estimators'], 'learning_rate': tree['learning_rate'],
            'max_depth': tree['max_depth'], 'min_child_weight': tree['min_child_weight'],
            'subsample': tree['subsample'], 'colsample_bytree': tree['colsample_bytree'],
            'reg_lambda': tree['reg_lambda'], 'reg_alpha': tree['reg_alpha'],
            'outer_R2': outer['test_R2'], 'outer_MAE': outer['test_MAE'], 'outer_RMSE': outer['test_RMSE'],
        })
    pd.DataFrame(rows).to_csv(output / 'oracle_selected_parameters.csv', index=False)
    report = f"""# ΔEST XGBoost outer R² oracle 探索报告

**警告：outer 测试集标签参与超参数选择，存在测试集泄漏。以下是事后探索的乐观结果，不是无偏测试性能或独立外部验证，不应作为论文确证性性能结论。**

- 运行主机：{manifest.get('hostname', '未记录')}；Python {manifest['python'].split()[0]}；XGBoost {manifest['xgboost']}。
- 数据：184 个唯一规范分子；RDKit 2D 描述符；10 个固定分子分组 80/20 划分。
- 共评估 {len(candidates)} 个 split–candidate 组合，每个划分 486 个；每折直接选择最大 outer R²。
- 10 次 outer R²：**{summary.loc['test_R2', 'mean']:.6f} ± {summary.loc['test_R2', 'std']:.6f}**。
- 10 次 outer MAE：**{summary.loc['test_MAE', 'mean']:.6f} ± {summary.loc['test_MAE', 'std']:.6f} eV**。
- 10 次 outer RMSE：**{summary.loc['test_RMSE', 'mean']:.6f} ± {summary.loc['test_RMSE', 'std']:.6f} eV**。
- 独立复算已确认所有入选 candidate 均为对应划分的最大 outer R²，全部入选模型、预测、指标及输入/代码哈希可重现。

文件：`candidate_evaluation.csv` 为全部候选评价，`oracle_selected_parameters.csv` 为入选参数，
`outer_predictions.csv` 为逐样本预测，`validation_report.json` 为独立复算结果。
"""
    (output / 'oracle_report.md').write_text(report, encoding='utf-8')
    print(summary.to_string())
    print(f'Completed splits={len(metrics)}, candidate rows={len(candidates)}')


if __name__ == '__main__':
    main()
