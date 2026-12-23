"""Summarize repaired, regenerated, molecule-deduplicated OPT3D optimization."""
from pathlib import Path
import argparse
import json

import pandas as pd

from data_registry import ROOT
from summarize_results import describe


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--result-dir', default='optedcode/results/curated_opt3d_optimized')
    args = parser.parse_args()
    result_dir = Path(args.result_dir)
    if not result_dir.is_absolute():
        result_dir = ROOT / result_dir
    manifest = json.loads((result_dir / 'run_manifest.json').read_text(encoding='utf-8'))
    assert manifest['completed']
    metrics = pd.read_csv(result_dir / 'outer_metrics.csv')
    configurations = [json.loads(line) for line in
                      (result_dir / 'selected_configurations.jsonl').read_text(encoding='utf-8').splitlines()]
    summary_rows, component_rows = [], []
    for target, group in metrics.groupby('target'):
        row = {'target': target, 'outer_folds': len(group),
               'records': manifest['data'][target]['records'],
               'unique_molecules': manifest['data'][target]['unique_molecules'],
               'ensemble_fold_fraction': group.ensemble_used.mean(),
               'elapsed_seconds': group.elapsed_seconds.sum()}
        for metric in ['r2', 'mae', 'rmse']:
            mean, sd, half = describe(group[metric])
            row[f'{metric}_mean'], row[f'{metric}_sd'], row[f'{metric}_ci95_halfwidth'] = mean, sd, half
        summary_rows.append(row)
    for configuration in configurations:
        for component in configuration['components']:
            if component['weight'] <= 1e-8:
                continue
            params = component['params']
            component_rows.append({
                'target': configuration['target'], 'split': configuration['split'],
                'algorithm': component['algorithm'], 'blocks': '+'.join(component['blocks']),
                'sl': component['sl'], 'nsc': component['nsc'], 'weight': component['weight'],
                'method': params['select__method'], 'k': params['select__k'],
                'corr_threshold': params['select__corr_threshold'],
                'selected_feature_count': len(component['selected_features']),
            })
    components = pd.DataFrame(component_rows)
    components.to_csv(result_dir / 'selected_components.csv', index=False)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(result_dir / 'optimization_summary.csv', index=False)

    units = {'emission': 'nm', 'gap': 'eV'}
    labels = {'emission': 'λem', 'gap': 'ΔEST'}
    digits = {'emission': 3, 'gap': 4}
    lines = ['# 修复、三维重算与分子级去重后的 OPT3D 优化报告', '',
             '主结果为唯一规范分子的 5 折 × 3 重复交叉验证；每个外层测试折只用于最终评价，不用于挑选参数。', '',
             f"内层为 3 折；每个外层训练折评估 {manifest['inner']['random_configurations']} 个预声明候选。"
             f"部分试跑：{manifest['partial_evaluation']}。", '',
             '| 目标 | 唯一分子记录 | 外层折 | R² 均值 ± SD | MAE 均值 ± SD | RMSE 均值 ± SD | 集成折比例 |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for _, row in summary.iterrows():
        d = digits[row.target]
        lines.append(f"| {labels[row.target]} | {row.records} | {int(row.outer_folds)} | "
                     f"{row.r2_mean:.3f} ± {row.r2_sd:.3f} | {row.mae_mean:.{d}f} ± {row.mae_sd:.{d}f} {units[row.target]} | "
                     f"{row.rmse_mean:.{d}f} ± {row.rmse_sd:.{d}f} {units[row.target]} | {row.ensemble_fold_fraction:.1%} |")
    generation = manifest['generation_manifest']
    lines += ['', '## 数据与三维结构', '',
              '- λem：原始 212 行，合并 20 个重复额外行后为 192 个唯一分子；13 个同值重复组保留首行，7 个冲突组保留最小值；建模文件为 `data/wlem_clean.csv`。',
              '- ΔEST：修复后的 205 行，合并 21 个重复额外行后为 184 个唯一分子；每个重复组保留最大值；建模文件为 `data/EST_clean.csv`。',
              f"- 15 条无效 SMILES 修复所涉及的 {generation['regenerated_repaired_molecules']} 个分子全部重新生成三维结构并计算完整 sL／nsc OPT3D 网格。",
              f"- 两个目标合计涉及 {generation['unique_input_molecules']} 个不同分子，三维生成成功 {generation['successful_molecules']} 个；"
              f"其中未受修复影响而复用原缓存 {generation['reused_unaffected_molecules']} 个。",
              '- 原始数据、原三维缓存和原优化结果目录均未覆盖。', '',
              '## 训练折内的模型与 OPT3D 选择', '']
    for target in manifest['targets']:
        subset = components[components.target == target]
        if subset.empty:
            continue
        algorithms = subset.groupby('algorithm').size().sort_values(ascending=False).to_dict()
        opt = subset[subset.sl.notna()]
        settings = opt.groupby(['sl', 'nsc']).size().sort_values(ascending=False).to_dict() if not opt.empty else {}
        lines.append(f'- {labels[target]}：模型频次 {algorithms}；非零权重 OPT3D 组件的 (sL, nsc) 频次 {settings}。')

    old_path = ROOT / 'optedcode' / 'results' / 'raw_opt3d_optimized' / 'optimization_summary.csv'
    if old_path.is_file():
        old = pd.read_csv(old_path).set_index('target')
        lines += ['', '## 与此前结果的描述性对照', '',
                  '| 目标 | 此前记录／唯一分子 | 此前 R² ± SD | 当前记录／唯一分子 | 当前 R² ± SD |',
                  '|---|---:|---:|---:|---:|']
        for _, row in summary.iterrows():
            previous = old.loc[row.target]
            lines.append(f"| {labels[row.target]} | {int(previous.records)}／{int(previous.unique_molecules)} | "
                         f"{previous.r2_mean:.3f} ± {previous.r2_sd:.3f} | {row.records}／{row.unique_molecules} | "
                         f"{row.r2_mean:.3f} ± {row.r2_sd:.3f} |")
        lines += ['', '这些数值不是单因素消融：样本行数、重复目标处理和 15 个分子的三维描述符均发生变化，不能把差值单独归因于某一个因素。']
    lines += ['', '## 解释边界', '',
              '- 力场最低能量构象是计算表示，不是实验几何；不同构象和力场可能改变 OPT3D。',
              '- sL／nsc、特征、模型与集成权重均只由外层训练折的内层结果选择；未根据外层表现挑选最佳折。',
              '- 唯一分子随机折仍不是骨架分离或独立外部验证，不能据此声称对全新骨架具有同等泛化能力。', '']
    (result_dir / 'optimization_report.md').write_text('\n'.join(lines), encoding='utf-8')
    print(summary.to_string(index=False))
    print(f'Report: {result_dir / "optimization_report.md"}')


if __name__ == '__main__':
    main()
