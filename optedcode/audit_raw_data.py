"""Audit raw SMILES/target tables without modifying the supplied source files."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

from data_registry import ROOT, load_target

DATASETS = {
    'emission': {'file': 'em.csv', 'smiles': 'Chromophore', 'target': 'em'},
    'gap': {'file': 'Est.csv', 'smiles': 'SMILES', 'target': 'Est'},
}


def audit_target(target):
    spec = DATASETS[target]
    path = ROOT / 'newdataandcode' / spec['file']
    raw = pd.read_csv(path)
    assert list(raw.columns) == [spec['smiles'], spec['target']], (path, raw.columns.tolist())
    records = []
    RDLogger.DisableLog('rdApp.error')
    for index, row in raw.iterrows():
        original = row[spec['smiles']]
        smiles = '' if pd.isna(original) else str(original).strip()
        mol = Chem.MolFromSmiles(smiles) if smiles else None
        value = pd.to_numeric(pd.Series([row[spec['target']]]), errors='coerce').iloc[0]
        records.append({
            'source_row': index + 2,
            'raw_index': index,
            'input_smiles': original,
            'trimmed_smiles': smiles,
            'outer_whitespace_removed': smiles != original,
            'valid_smiles': mol is not None,
            'canonical_smiles': Chem.MolToSmiles(mol, isomericSmiles=True) if mol is not None else '',
            'target_value': float(value) if pd.notna(value) else np.nan,
            'finite_target': bool(pd.notna(value) and np.isfinite(value)),
        })
    RDLogger.EnableLog('rdApp.error')
    frame = pd.DataFrame(records)
    valid = frame[frame.valid_smiles & frame.finite_target].copy()
    duplicate_groups = valid.groupby('canonical_smiles', sort=False)
    duplicated = duplicate_groups.size()
    conflicting = duplicate_groups.target_value.nunique().gt(1)

    # Check whether each existing cleaned target vector is an ordered subsequence
    # of the raw valid-target sequence. This is diagnostic only: equal target values
    # do not establish molecular identity and no mapping is used without verification.
    _, cleaned_y, _ = load_target(target)
    raw_y = valid.target_value.to_numpy(dtype=float)
    matched_indices = []
    cursor = 0
    for value in cleaned_y:
        candidates = np.flatnonzero(np.isclose(raw_y[cursor:], value, rtol=0, atol=1e-12)) + cursor
        if not len(candidates):
            break
        chosen = int(candidates[0])
        matched_indices.append(int(valid.iloc[chosen].raw_index))
        cursor = chosen + 1
    subsequence = len(matched_indices) == len(cleaned_y)

    summary = {
        'source': str(path.relative_to(ROOT)),
        'source_sha256': __import__('hashlib').sha256(path.read_bytes()).hexdigest(),
        'rows': len(frame),
        'columns': list(raw.columns),
        'valid_smiles': int(frame.valid_smiles.sum()),
        'invalid_smiles': int((~frame.valid_smiles).sum()),
        'outer_whitespace_removed': int(frame.outer_whitespace_removed.sum()),
        'finite_targets': int(frame.finite_target.sum()),
        'valid_smiles_and_finite_targets': len(valid),
        'unique_canonical_smiles': int(valid.canonical_smiles.nunique()),
        'canonical_duplicate_rows': int(len(valid) - valid.canonical_smiles.nunique()),
        'canonical_duplicate_groups': int((duplicated > 1).sum()),
        'canonical_groups_with_conflicting_targets': int(conflicting.sum()),
        'existing_cleaned_rows': len(cleaned_y),
        'existing_target_is_ordered_subsequence_of_raw_valid': subsequence,
        'greedy_subsequence_raw_indices': matched_indices if subsequence else [],
        'target_min': float(valid.target_value.min()),
        'target_max': float(valid.target_value.max()),
        'invalid_rows': frame.loc[~frame.valid_smiles, ['source_row', 'raw_index', 'input_smiles']].to_dict('records'),
        'conflicting_groups': [
            {
                'canonical_smiles': smiles,
                'raw_indices': group.raw_index.astype(int).tolist(),
                'source_rows': group.source_row.astype(int).tolist(),
                'targets': group.target_value.astype(float).tolist(),
            }
            for smiles, group in duplicate_groups if smiles in set(conflicting[conflicting].index)
        ],
        'boundary': 'Canonical SMILES identifies molecular graphs, not conformers, literature provenance or measurement equivalence.',
    }
    return frame, summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='optedcode/results/raw_data_audit')
    args = parser.parse_args()
    output = Path(args.output)
    if not output.is_absolute():
        output = ROOT / output
    output.mkdir(parents=True, exist_ok=True)
    report = {'status': 'completed', 'targets': {}}
    for target in DATASETS:
        frame, summary = audit_target(target)
        frame.to_csv(output / f'{target}_raw_audit.csv', index=False)
        report['targets'][target] = summary
        print(target, json.dumps({key: value for key, value in summary.items()
                                  if key not in {'invalid_rows', 'conflicting_groups', 'greedy_subsequence_raw_indices'}},
                                 ensure_ascii=False, indent=2))
    (output / 'raw_data_audit.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    lines = ['# 原始 SMILES 与目标值审计', '',
             '原始 CSV 未被修改。SMILES 仅去除字符串两端的 Unicode 空白后解析；无效字符串不做化学猜测式修复。', '']
    labels = {'emission': 'λem', 'gap': 'ΔEST'}
    for target, summary in report['targets'].items():
        lines += [f"## {labels[target]}", '',
                  f"- 原始 {summary['rows']} 行；有效 SMILES {summary['valid_smiles']} 行；无效 {summary['invalid_smiles']} 行。",
                  f"- 有效且目标有限的不同规范分子 {summary['unique_canonical_smiles']} 个；重复组 {summary['canonical_duplicate_groups']} 组；重复额外行 {summary['canonical_duplicate_rows']} 行。",
                  f"- 同一规范分子对应不同目标值的重复组 {summary['canonical_groups_with_conflicting_targets']} 组。",
                  f"- 目标范围：{summary['target_min']}–{summary['target_max']}。", '']
        if summary['invalid_rows']:
            lines += ['无效 SMILES 的原始位置：', '', '| CSV 行号 | 原始零基索引 | 输入 |', '|---:|---:|---|']
            for row in summary['invalid_rows']:
                value = str(row['input_smiles']).replace('|', '\\|')
                lines.append(f"| {row['source_row']} | {row['raw_index']} | `{value}` |")
            lines.append('')
        if summary['conflicting_groups']:
            lines.append('冲突目标组：')
            for group in summary['conflicting_groups']:
                lines.append(f"- CSV 行 {group['source_rows']}，目标 {group['targets']}，规范 SMILES `{group['canonical_smiles']}`。")
            lines.append('')
    lines += ['## 后续处理原则', '',
              '- 无效 SMILES 不进入三维生成或建模；所有排除均可按原始行号追溯。',
              '- 有效重复测量保留，不擅自平均不同实验值；同一规范分子的记录在内层和外层划分中始终同组。',
              '- 规范 SMILES 只确认分子图一致，不证明文献来源、实验条件或测量等价。', '']
    (output / 'raw_data_audit.md').write_text('\n'.join(lines), encoding='utf-8')
    print(f'Audit: {output / "raw_data_audit.json"}')


if __name__ == '__main__':
    main()
