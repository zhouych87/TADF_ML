"""Summarize standard LOO-CV XGBoost selection on delta_EST and compare protocols."""
from pathlib import Path
import argparse
import json

import pandas as pd

from data_registry import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--result-dir', default='optedcode/results/gap_xgboost_loo_cv_r2')
    args = parser.parse_args()
    output = Path(args.result_dir)
    if not output.is_absolute():
        output = ROOT / output
    manifest = json.loads((output / 'run_manifest.json').read_text(encoding='utf-8'))
    validation = json.loads((output / 'validation_report.json').read_text(encoding='utf-8'))
    assert manifest['completed'] and not manifest['partial_evaluation']
    assert validation['status'] == 'passed'
    scores = pd.read_csv(output / 'candidate_loo_scores.csv')
    winner = json.loads((output / 'selected_configuration.json').read_text(encoding='utf-8'))
    summary = pd.DataFrame({
        'metric': ['loo_R2', 'loo_MAE', 'loo_RMSE'],
        'loo_cv_selected': [winner['loo_R2'], winner['loo_MAE'], winner['loo_RMSE']],
        'fixed_config_loo': [float(scores[scores.candidate == -1].iloc[0][c])
                             for c in ['loo_R2', 'loo_MAE', 'loo_RMSE']],
    }).set_index('metric')
    summary.to_csv(output / 'loo_cv_summary.csv')
    selected = winner['best_params']
    tree = selected['model__config']['params']
    rows = [{
        'candidate': winner['candidate'], 'selection_method': selected['select__method'],
        'k': selected['select__k'], 'corr_threshold': selected['select__corr_threshold'],
        'n_estimators': tree['n_estimators'], 'learning_rate': tree['learning_rate'],
        'max_depth': tree['max_depth'], 'min_child_weight': tree['min_child_weight'],
        'subsample': tree['subsample'], 'colsample_bytree': tree['colsample_bytree'],
        'reg_lambda': tree['reg_lambda'], 'reg_alpha': tree['reg_alpha'],
        'loo_R2': winner['loo_R2'], 'loo_MAE': winner['loo_MAE'], 'loo_RMSE': winner['loo_RMSE'],
    }]
    pd.DataFrame(rows).to_csv(output / 'loo_cv_selected_parameters.csv', index=False)
    report = f"""# ΔEST XGBoost 标准 LOO-CV 选参报告（选择偏差警告）

**警告：本流程用 LOO-CV R² 同时做选参和报告，属教科书式但带赢家诅咒的选择偏差，结果是乐观值，不是无偏性能估计。**

- 运行主机：{manifest.get('hostname', '未记录')}；Python {manifest['python'].split()[0]}；XGBoost {manifest['xgboost']}。
- 候选池：与 gap_xgboost_loo_val_r2 完全相同的 150 个采样候选，外加固定配置对照臂。
- 每个候选做 184 次留一拟合（183 训练 / 1 预测），汇总全局 LOO R² 排名，取最大者。
- 选中候选（#{winner['candidate']}）LOO R²：**{winner['loo_R2']:.6f}**，MAE {winner['loo_MAE']:.6f} eV，RMSE {winner['loo_RMSE']:.6f} eV。
- 固定配置对照臂 LOO R²：**{float(scores[scores.candidate == -1].iloc[0].loo_R2):.6f}**。
- 独立复算：候选清单确定性一致，3 个候选全量留一复算吻合，入选为 argmax，胜出模型预测与指标可重现。

## 协议间对照（同一 184 分子数据集）

| 协议 | R² | 说明 |
|---|---:|---|
| 10 折 inner-R² 嵌套（无偏） | 0.342045 | 选参不见测试折 |
| LOO + 逐样本 val-R² HPO（你的方式） | 0.359514 | 留出样本不参与选参 |
| LOO + 固定配置 | 0.440415 | 无选参噪声 |
| **标准 LOO-CV 选参（本次）** | **{winner['loo_R2']:.6f}** | 选参与报告同一估计量，乐观 |

文件：`candidate_loo_scores.csv` 为全部 151 个候选的 LOO 评分，`loo_predictions.csv`
为选中候选的 184 个留出预测，`loo_cv_selected_parameters.csv` 为入选参数。
"""
    (output / 'loo_cv_report.md').write_text(report, encoding='utf-8')
    print(summary.to_string())
    print(f"winner candidate {winner['candidate']} loo_R2={winner['loo_R2']:.6f}")


if __name__ == '__main__':
    main()
