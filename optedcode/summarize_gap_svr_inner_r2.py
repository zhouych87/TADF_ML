"""Summarize inner-CV R2 SVR HPO on delta_EST with same-split XGBoost comparison."""
from pathlib import Path
import argparse
import json

import pandas as pd

from data_registry import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--result-dir', default='optedcode/results/gap_svr_inner_r2')
    args = parser.parse_args()
    output = Path(args.result_dir)
    if not output.is_absolute():
        output = ROOT / output
    manifest = json.loads((output / 'run_manifest.json').read_text(encoding='utf-8'))
    validation = json.loads((output / 'validation_report.json').read_text(encoding='utf-8'))
    assert manifest['completed'] and not manifest['partial_evaluation']
    assert validation['status'] == 'passed' and not validation['partial_evaluation']
    metrics_frame = pd.read_csv(output / 'outer_metrics.csv').sort_values('split').reset_index(drop=True)
    candidates = pd.read_csv(output / 'inner_candidate_scores.csv')
    configurations = [json.loads(line) for line in
                      (output / 'selected_configurations.jsonl').read_text(encoding='utf-8').splitlines()]
    assert len(metrics_frame) == 10 and len(candidates) == 10 * manifest['total_candidate_count']

    summary = metrics_frame[['test_R2', 'test_MAE', 'test_RMSE', 'inner_mean_R2']].agg(['mean', 'std']).T
    summary.columns = ['mean', 'std']
    summary.to_csv(output / 'svr_summary.csv')

    parameter_rows = []
    for configuration in configurations:
        params = configuration['best_params']
        model = params['model__config']['params']
        row = {
            'split': configuration['split'] + 1, 'chosen_index': configuration['chosen_index'],
            'selection_method': params['select__method'], 'k': params['select__k'],
            'corr_threshold': params['select__corr_threshold'],
            'n_selected': len(configuration['selected_descriptors']),
            'kernel': model['kernel'], 'C': model['C'], 'epsilon': model['epsilon'],
        }
        for key in ['gamma', 'degree', 'coef0']:
            row[key] = model.get(key)
        row.update({'outer_R2': configuration['outer']['test_R2'],
                    'outer_MAE': configuration['outer']['test_MAE'],
                    'outer_RMSE': configuration['outer']['test_RMSE'],
                    'inner_mean_R2': configuration['outer']['inner_mean_R2']})
        parameter_rows.append(row)
    parameters = pd.DataFrame(parameter_rows)
    parameters.to_csv(output / 'svr_selected_parameters.csv', index=False)

    comparison = pd.DataFrame({'split': metrics_frame.split + 1, 'SVR_R2': metrics_frame.test_R2,
                               'SVR_MAE': metrics_frame.test_MAE, 'SVR_RMSE': metrics_frame.test_RMSE,
                               'SVR_inner_R2': metrics_frame.inner_mean_R2})
    xgb_dir = ROOT / 'optedcode' / 'results' / 'gap_xgboost_inner_r2'
    xgb_note = '未找到同协议 XGBoost inner-R2 结果，未生成同折对照。'
    if (xgb_dir / 'outer_metrics.csv').is_file():
        xgb = pd.read_csv(xgb_dir / 'outer_metrics.csv').sort_values('split').reset_index(drop=True)
        comparison['XGB_inner_R2_R2'] = xgb.test_R2
        comparison['XGB_inner_R2_MAE'] = xgb.test_MAE
        comparison['delta_R2_SVR_minus_XGB'] = comparison.SVR_R2 - xgb.test_R2
        comparison.to_csv(output / 'svr_vs_xgb_inner_r2_same_splits.csv', index=False)
        xgb_note = (f"同协议 XGBoost inner-R2 对照：R² = {xgb.test_R2.mean():.6f} ± {xgb.test_R2.std():.6f}，"
                    f"平均 ΔR²(SVR−XGB) = {comparison.delta_R2_SVR_minus_XGB.mean():+.6f}。")
    comparison.to_csv(output / 'svr_outer_comparison.csv', index=False)

    kernel_counts = parameters.kernel.value_counts().to_dict()
    method_counts = parameters.selection_method.value_counts().to_dict()
    report = f"""# ΔEST SVR inner-R² 嵌套调参报告

## 流程

- 184 个唯一规范分子，RDKit 2D 描述符；外层 10 个固定分子分组 80/20 划分（与 inner-R² XGBoost 运行同折）。
- 每个外层训练折内做 5 折确定性 GroupKFold；候选按**内层平均 R²** 排名，获胜者只在最终外层测试折上评估一次。
- 每折 {manifest['total_candidate_count']} 个确定性随机候选（SVR 的 kernel/C/epsilon/gamma/degree/coef0 + 筛选方法/k/相关性阈值）。
- 外层测试标签不进入任何选择环节；运行主机 {manifest.get('hostname', '未记录')}。

## 结果（10 折均值 ± 标准差）

- outer R²：**{summary.loc['test_R2', 'mean']:.6f} ± {summary.loc['test_R2', 'std']:.6f}**
- outer MAE：**{summary.loc['test_MAE', 'mean']:.6f} ± {summary.loc['test_MAE', 'std']:.6f} eV**
- outer RMSE：**{summary.loc['test_RMSE', 'mean']:.6f} ± {summary.loc['test_RMSE', 'std']:.6f} eV**
- 入选候选的内层平均 R²：{summary.loc['inner_mean_R2', 'mean']:.6f} ± {summary.loc['inner_mean_R2', 'std']:.6f}

## 入选参数分布

- kernel：{kernel_counts}
- 筛选方法：{method_counts}
- 逐折参数见 `svr_selected_parameters.csv`。

## 同折对照

{xgb_note}

## 解释边界

该流程消除了本轮调参对 outer 测试折的泄漏，但仍是同一数据集上的随机分子级评估，不是骨架分离或独立外部验证。
"""
    (output / 'svr_report.md').write_text(report, encoding='utf-8')
    print(summary.to_string())
    print(f"kernel counts: {kernel_counts}")
    print(f"method counts: {method_counts}")
    print(xgb_note)


if __name__ == '__main__':
    main()
