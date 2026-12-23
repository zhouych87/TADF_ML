"""Summarize λem/ΔEST descriptor XGBoost inner/outer-MSE HPO results."""
from pathlib import Path
import argparse
import json

import pandas as pd

from data_registry import ROOT
from optimize_wlem_representation_xgboost_mse import TARGET_SPECS


def mean_std(frame, column):
    return float(frame[column].mean()), float(frame[column].std())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--result-dir', required=True)
    args = parser.parse_args()
    output = Path(args.result_dir)
    if not output.is_absolute():
        output = ROOT / output
    manifest = json.loads((output / 'run_manifest.json').read_text(encoding='utf-8'))
    validation = json.loads((output / 'validation_report.json').read_text(encoding='utf-8'))
    assert manifest['completed'] and not manifest['partial_evaluation']
    assert validation['status'] == 'passed' and not validation['partial_evaluation']

    metrics_frame = pd.read_csv(output / 'outer_metrics.csv').sort_values('split').reset_index(drop=True)
    assert len(metrics_frame) == 10 and metrics_frame.split.tolist() == list(range(10))
    candidate_file = ('inner_candidate_scores.csv' if manifest['selection'] == 'inner_mse'
                      else 'candidate_outer_scores.csv')
    candidates = pd.read_csv(output / candidate_file)
    assert len(candidates) == 10 * manifest['candidate_count_per_split']

    summary_rows = []
    for column, label in [('test_R2', 'outer_R2'), ('test_MAE', 'outer_MAE'),
                          ('test_RMSE', 'outer_RMSE'), ('test_MSE', 'outer_MSE'),
                          ('train_MSE', 'train_MSE')]:
        mean, std = mean_std(metrics_frame, column)
        summary_rows.append({'metric': label, 'mean': mean, 'std': std})
    if manifest['selection'] == 'inner_mse':
        mean, std = mean_std(metrics_frame, 'inner_mean_MSE')
        summary_rows.append({'metric': 'selected_inner_MSE', 'mean': mean, 'std': std})
        mean, std = mean_std(metrics_frame, 'inner_mean_R2')
        summary_rows.append({'metric': 'selected_inner_R2', 'mean': mean, 'std': std})
    else:
        mean, std = mean_std(metrics_frame, 'test_MSE')
        summary_rows.append({'metric': 'selected_outer_MSE_oracle', 'mean': mean, 'std': std})
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(output / 'search_summary.csv', index=False)

    ranking = candidates.groupby('candidate', as_index=False).agg(
        mean_selection_MSE=(('inner_mean_MSE' if manifest['selection'] == 'inner_mse' else 'outer_MSE'), 'mean'),
        mean_outer_R2=('outer_R2', 'mean'), mean_outer_MAE=('outer_MAE', 'mean'),
        mean_outer_RMSE=('outer_RMSE', 'mean'))
    ranking = ranking.sort_values('mean_selection_MSE').reset_index(drop=True)
    ranking.to_csv(output / 'candidate_search_ranking.csv', index=False)

    configurations = [json.loads(line) for line in
                      (output / 'selected_configurations.jsonl').read_text(encoding='utf-8').splitlines()]
    rows = []
    for configuration in configurations:
        params = configuration['best_params']
        tree = params['model__config']['params']
        blocks = params['select__blocks']
        outer = configuration['outer']
        row = {
            'split': configuration['split'] + 1,
            'candidate': configuration['chosen_index'],
            'selection': configuration['chosen_by'],
            'blocks': '|'.join(blocks),
            'morgan_radius': blocks[0].replace('Morgan_r', '') if blocks[0].startswith('Morgan_r') else '',
            'opt3d_sl': params['select__sl'],
            'opt3d_nsc': params['select__nsc'],
            'selection_method': params['select__method'], 'k': params['select__k'],
            'corr_threshold': params['select__corr_threshold'],
            'n_selected': len(configuration['selected_descriptors']),
            'n_estimators': tree['n_estimators'], 'learning_rate': tree['learning_rate'],
            'max_depth': tree['max_depth'], 'min_child_weight': tree['min_child_weight'],
            'subsample': tree['subsample'], 'colsample_bytree': tree['colsample_bytree'],
            'reg_lambda': tree['reg_lambda'], 'reg_alpha': tree['reg_alpha'],
            'inner_mean_MSE': outer.get('inner_mean_MSE'), 'inner_std_MSE': outer.get('inner_std_MSE'),
            'test_R2': outer['test_R2'], 'test_MAE': outer['test_MAE'],
            'test_RMSE': outer['test_RMSE'], 'test_MSE': outer['test_MSE'],
        }
        rows.append(row)
    pd.DataFrame(rows).to_csv(output / 'selected_parameters.csv', index=False)

    def value(name):
        return float(summary[summary.metric == name].iloc[0]['mean'])

    def value_std(name):
        return float(summary[summary.metric == name].iloc[0]['std'])

    protocol = ('inner-CV MSE（无外层测试泄漏）' if manifest['selection'] == 'inner_mse'
                else 'outer-test MSE（oracle，存在测试标签泄漏）')
    warning = '' if manifest['selection'] == 'inner_mse' else (
        '\n**警告：outer MSE 直接用于选参，存在测试集泄漏；以下性能是乐观的事后探索上限，'
        '不是无偏测试性能或独立外部验证。**\n')
    objective_name = 'selected_inner_MSE' if manifest['selection'] == 'inner_mse' else 'selected_outer_MSE_oracle'
    spec = TARGET_SPECS[manifest['target']]
    unit = spec['unit']
    unit_sq = f'{unit}²'
    report = f"""# {spec['label']} {manifest['representation']} + XGBoost {protocol} HPO 报告

{warning}
## 协议

- 目标：{spec['label']}（{manifest['target']}），{manifest['records']} 个唯一规范分子，单位 {unit}。
- 外层：沿用 10 个固定分子分组 80/20 划分；每个候选配置在同一划分上比较。
- 候选：每个外层划分 {manifest['candidate_count_per_split']} 个确定性随机候选，全部候选共享同一候选清单。
- 特征选择：f_regression / mutual_info / extra_trees，均在训练折内重新拟合。
- 模型：XGBoost（reg:squarederror）。
- 主机：{manifest.get('hostname', '未记录')}；XGBoost {manifest['xgboost']}。

## 结果（10 个外层划分均值 ± 样本标准差）

| 指标 | 均值 | 标准差 |
|---|---:|---:|
| outer R² | {value('outer_R2'):.6f} | {value_std('outer_R2'):.6f} |
| outer MAE ({unit}) | {value('outer_MAE'):.6f} | {value_std('outer_MAE'):.6f} |
| outer RMSE ({unit}) | {value('outer_RMSE'):.6f} | {value_std('outer_RMSE'):.6f} |
| outer MSE ({unit_sq}) | {value('outer_MSE'):.6f} | {value_std('outer_MSE'):.6f} |
| 选定目标 MSE ({unit_sq}) | {value(objective_name):.6f} | {value_std(objective_name):.6f} |

- 共评价 {len(candidates)} 条 split–candidate 记录。
- 独立验证：入选候选、预测和指标均已复算通过；输入与代码哈希一致。

## 文件

- `selected_parameters.csv`：每折入选参数与表示设置。
- `search_summary.csv`：汇总指标。
- `candidate_search_ranking.csv`：按跨折平均选择 MSE 排名的候选。
- `outer_predictions.csv`：入选模型逐样本预测。
- `validation_report.json`：独立复算结果。
"""
    (output / 'search_report.md').write_text(report, encoding='utf-8')
    print(report)


if __name__ == '__main__':
    main()
