"""Summarize grouped raw-SMILES OPT3D optimization without cherry-picking folds."""
from pathlib import Path
import argparse
import json
import pandas as pd

from data_registry import ROOT
from summarize_results import describe


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--result-dir', default='optedcode/results/raw_opt3d_optimized')
    args = parser.parse_args()
    result_dir = Path(args.result_dir)
    if not result_dir.is_absolute():
        result_dir = ROOT / result_dir
    manifest = json.loads((result_dir / 'run_manifest.json').read_text(encoding='utf-8'))
    metrics = pd.read_csv(result_dir / 'outer_metrics.csv')
    configurations = [json.loads(line) for line in (result_dir / 'selected_configurations.jsonl').read_text(encoding='utf-8').splitlines()]
    summary_rows, component_rows = [], []
    for target, group in metrics.groupby('target'):
        row = {'target': target, 'outer_folds': len(group), 'records': manifest['data'][target]['records'],
               'unique_molecules': manifest['data'][target]['unique_molecules'],
               'ensemble_fold_fraction': group.ensemble_used.mean(), 'elapsed_seconds': group.elapsed_seconds.sum()}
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

    raw_audit = json.loads((ROOT / 'optedcode' / 'results' / 'raw_data_audit' / 'raw_data_audit.json').read_text(encoding='utf-8'))
    units = {'emission': 'nm', 'gap': 'eV'}
    labels = {'emission': 'λem', 'gap': 'ΔEST'}
    digits = {'emission': 3, 'gap': 4}
    lines = ['# 原始 SMILES／OPT3D 分组优化报告', '',
             '本报告由保存的外层留出预测生成。主结果是规范分子分组的 5 折 × 3 重复交叉验证，不是独立外部验证。', '',
             f"内层为 3 折分组交叉验证；每个外层训练折评估 {manifest['inner']['random_configurations']} 个预声明候选（静态／OPT3D 各半，含固定参考配置）。"
             f"部分试跑：{manifest['partial_evaluation']}。", '',
             '| 目标 | 记录数／唯一分子 | 外层折 | R² 均值 ± SD | MAE 均值 ± SD | RMSE 均值 ± SD | 集成折比例 |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for _, row in summary.iterrows():
        d = digits[row.target]
        lines.append(f"| {labels[row.target]} | {row.records}／{row.unique_molecules} | {int(row.outer_folds)} | "
                     f"{row.r2_mean:.3f} ± {row.r2_sd:.3f} | {row.mae_mean:.{d}f} ± {row.mae_sd:.{d}f} {units[row.target]} | "
                     f"{row.rmse_mean:.{d}f} ± {row.rmse_sd:.{d}f} {units[row.target]} | {row.ensemble_fold_fraction:.1%} |")
    lines += ['', '## 数据与三维结构审计', '']
    for target in manifest['targets']:
        audit = raw_audit['targets'][target]
        data = manifest['data'][target]
        lines.append(f"- {labels[target]}：原始 {audit['rows']} 行；无效 SMILES {audit['invalid_smiles']} 行；"
                     f"有效记录中重复分子额外行 {audit['canonical_duplicate_rows']} 行；"
                     f"进入模型 {data['records']} 行／{data['unique_molecules']} 个唯一分子。")
    generation = manifest['generation_manifest']
    lines.append(f"- 三维生成：{generation['successful_molecules']}/{generation['unique_input_molecules']} 个唯一分子成功；"
                 f"最低能量构象中未在设定迭代上限内收敛 {generation['nonconverged_selected_conformers']} 个。"
                 '结构均由 RDKit ETKDGv3 生成，并经 MMFF94s（或 UFF 回退）优化；'
                 f"其中 {generation.get('runtime_fallback_molecules', 0)} 个复杂分子因完整计算超时使用明确标记的单构象方案。")
    lines += ['', '## 训练折内的模型与 OPT3D 选择', '']
    for target in manifest['targets']:
        subset = components[components.target == target]
        if subset.empty:
            continue
        algorithms = subset.groupby('algorithm').size().sort_values(ascending=False).to_dict()
        opt = subset[subset.sl.notna()]
        settings = opt.groupby(['sl', 'nsc']).size().sort_values(ascending=False).to_dict() if not opt.empty else {}
        lines.append(f'- {labels[target]}：模型频次 {algorithms}；非零权重 OPT3D 组件的 (sL, nsc) 频次 {settings}。')
    lines += ['', '## 解释边界', '',
              '- 无效 SMILES 被排除；同一规范分子的重复测量保留，但绝不跨训练／测试折。重复测量不等同于独立分子。',
              '- sL／nsc、特征、模型和集成权重均只由外层训练数据的内层结果选择；不能根据外层结果挑选最佳折或最佳参数。',
              '- 力场最低能量构象只是计算表示，不是实验几何；不同构象和力场可能改变 OPT3D。',
              '- 分子分组随机折仍不能证明对全新骨架或外部实验体系的泛化；旧清洗子集上的数值不是本结果的同折对照。', '']
    (result_dir / 'optimization_report.md').write_text('\n'.join(lines), encoding='utf-8')
    print(summary.to_string(index=False))
    print(f'Report: {result_dir / "optimization_report.md"}')


if __name__ == '__main__':
    main()
