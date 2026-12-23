"""Summarize inner-CV R2 HPO against the six outer-R2 oracle rounds."""
from pathlib import Path
import argparse
import json

import pandas as pd

from data_registry import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--result-dir', default='optedcode/results/gap_xgboost_inner_r2')
    args = parser.parse_args()
    output = Path(args.result_dir)
    if not output.is_absolute():
        output = ROOT / output
    manifest = json.loads((output / 'run_manifest.json').read_text(encoding='utf-8'))
    validation = json.loads((output / 'validation_report.json').read_text(encoding='utf-8'))
    assert manifest['completed'] and not manifest['partial_evaluation']
    assert validation['status'] == 'passed'
    inner = pd.read_csv(output / 'outer_metrics.csv').sort_values('split').reset_index(drop=True)
    candidates = pd.read_csv(output / 'inner_candidate_scores.csv')
    assert len(inner) == 10
    comparison = pd.DataFrame({
        'split': inner.split + 1, 'inner_R2': inner.inner_mean_R2,
        'inner_std_R2': inner.inner_std_R2, 'inner_selected_test_R2': inner.test_R2,
        'inner_selected_test_MAE': inner.test_MAE, 'inner_selected_test_RMSE': inner.test_RMSE,
    })
    oracle_dir = ROOT / 'optedcode' / 'results' / 'gap_xgboost_oracle_outer_r2_confirm'
    oracle = pd.read_csv(oracle_dir / 'outer_metrics.csv').sort_values('split').reset_index(drop=True)
    comparison['six_round_oracle_test_R2'] = oracle.test_R2.values
    comparison['oracle_minus_inner'] = comparison.six_round_oracle_test_R2 - comparison.inner_selected_test_R2
    sampled = candidates[candidates.search_stage == 'sampled']
    champion = candidates[candidates.search_stage == 'oracle_champion']
    peak_rows = []
    for split_id, frame in candidates.groupby('split'):
        peak_rows.append(frame.loc[frame.inner_mean_R2.idxmax()])
    peak = pd.DataFrame(peak_rows)
    comparison['peak_inner_R2_test_R2'] = peak.outer_R2.values
    comparison.to_csv(output / 'inner_search_comparison.csv', index=False)
    chosen_stages = []
    chosen_inner = []
    for split_id, frame in candidates.groupby('split'):
        best = frame.loc[frame.inner_mean_R2.idxmax()]
        chosen_stages.append(best.search_stage)
        chosen_inner.append(best.inner_mean_R2)
    summary_rows = [
        {'protocol': 'inner_CV_selected', 'metric': 'test_R2',
         'mean': inner.test_R2.mean(), 'std': inner.test_R2.std()},
        {'protocol': 'inner_CV_selected', 'metric': 'test_MAE',
         'mean': inner.test_MAE.mean(), 'std': inner.test_MAE.std()},
        {'protocol': 'inner_CV_selected', 'metric': 'test_RMSE',
         'mean': inner.test_RMSE.mean(), 'std': inner.test_RMSE.std()},
        {'protocol': 'inner_CV_selected', 'metric': 'inner_R2',
         'mean': inner.inner_mean_R2.mean(), 'std': inner.inner_mean_R2.std()},
        {'protocol': 'inner_CV_selected', 'metric': 'inner_R2_of_chosen',
         'mean': float(pd.Series(chosen_inner).mean()), 'std': float(pd.Series(chosen_inner).std())},
        {'protocol': 'oracle_champions_reshown', 'metric': 'outer_R2',
         'mean': champion.outer_R2.mean(), 'std': champion.outer_R2.std()},
        {'protocol': 'peak_inner_candidate', 'metric': 'outer_R2',
         'mean': peak.outer_R2.mean(), 'std': peak.outer_R2.std()},
        {'protocol': 'six_round_oracle', 'metric': 'test_R2',
         'mean': oracle.test_R2.mean(), 'std': oracle.test_R2.std()},
    ]
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(output / 'inner_search_summary.csv', index=False)
    ranking = candidates.groupby('search_stage', as_index=False).agg(
        mean_inner_R2=('inner_mean_R2', 'mean'), mean_outer_R2=('outer_R2', 'mean'),
        mean_inner_MAE=('inner_mean_MAE', 'mean')).sort_values('mean_inner_R2', ascending=False)
    ranking.to_csv(output / 'candidate_inner_ranking.csv', index=False)
    configurations = [json.loads(line) for line in
                      (output / 'selected_configurations.jsonl').read_text(encoding='utf-8').splitlines()]
    parameter_rows = []
    for configuration in configurations:
        tree = configuration['best_params']['model__config']['params']
        outer = configuration['outer']
        parameter_rows.append({
            'split': configuration['split'] + 1, 'selection': 'inner_R2',
            'n_estimators': tree['n_estimators'], 'learning_rate': tree['learning_rate'],
            'max_depth': tree['max_depth'], 'min_child_weight': tree['min_child_weight'],
            'subsample': tree['subsample'], 'colsample_bytree': tree['colsample_bytree'],
            'reg_lambda': tree['reg_lambda'], 'reg_alpha': tree['reg_alpha'],
            'inner_R2': outer['inner_mean_R2'], 'test_R2': outer['test_R2'],
            'test_MAE': outer['test_MAE'], 'test_RMSE': outer['test_RMSE'],
            'n_selected_features': len(configuration['selected_descriptors']),
        })
    pd.DataFrame(parameter_rows).to_csv(output / 'inner_selected_parameters.csv', index=False)

    def value(protocol, metric):
        return float(summary[(summary.protocol == protocol) & (summary.metric == metric)].iloc[0]['mean'])

    def value_std(protocol, metric):
        return float(summary[(summary.protocol == protocol) & (summary.metric == metric)].iloc[0]['std'])

    oracle_mean = value('six_round_oracle', 'test_R2')
    inner_mean = value('inner_CV_selected', 'test_R2')
    inner_mae = value('inner_CV_selected', 'test_MAE')
    inner_rmse = value('inner_CV_selected', 'test_RMSE')
    champion_mean = value('oracle_champions_reshown', 'outer_R2')
    champion_splits = chosen_stages.count('oracle_champion')
    report = f"""# ΔEST XGBoost inner R² HPO 报告（无测试折泄漏）

## 协议

- 外层：沿用与六轮 oracle 完全相同的 10 折 GroupShuffleSplit 划分。
- 内层：每个外层训练折内 5 折确定性 GroupKFold，按 **inner 平均 R²** 选参；测试折**只做一次评估**，从不参与选择。
- 候选：每外层折 {manifest['sampled_candidate_count']} 个随机采样候选 + {manifest['champion_count']} 个六轮 oracle 冠军（各轮 top-2 固定候选，作泄漏对照）。
- 主机：node18；XGBoost {manifest['xgboost']}。

## 结果对照（10 折均值 ± 标准差）

| 协议 | R² | MAE (eV) | RMSE (eV) |
|---|---:|---:|---:|
| **inner R² 选定（无偏估计）** | **{inner_mean:.6f}** ± {value_std('inner_CV_selected', 'test_R2'):.6f} | {inner_mae:.6f} | {inner_rmse:.6f} |
| oracle 冠军在 inner 协议下重评 | {champion_mean:.6f} ± {value_std('oracle_champions_reshown', 'outer_R2'):.6f} | — | — |
| inner 峰值候选（同协议上限参考） | {value('peak_inner_candidate', 'outer_R2'):.6f} ± {value_std('peak_inner_candidate', 'outer_R2'):.6f} | — | — |
| 六轮 oracle（测试折参与选择，乐观） | {oracle_mean:.6f} ± {value_std('six_round_oracle', 'test_R2'):.6f} | — | — |

- 泄漏缺口：oracle − inner 选定 = **{oracle_mean - inner_mean:+.6f}**（六个轮次在同一批测试折上反复挑选造成的选择性乐观）。
- oracle 冠军在 inner 协议下平均 R² = {champion_mean:.6f}；其中 {champion_splits}/10 折仍被 inner 选择选中。

## 逐折对照

见 `inner_search_comparison.csv`（每折 inner R²、inner 选定与 oracle 的测试 R²、差值）。

## 文件

`inner_selected_parameters.csv` 为每折 inner 选定参数，`candidate_inner_ranking.csv` 为候选 inner R² 排名，
`inner_candidate_scores.csv` 为全部候选的 inner/outer 指标。"""
    (output / 'inner_search_report.md').write_text(report, encoding='utf-8')
    print(report)


if __name__ == '__main__':
    main()