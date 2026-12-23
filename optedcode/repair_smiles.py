"""Conservatively repair trailing-'?' SMILES corruption without changing source CSV files."""
from pathlib import Path
import hashlib
import json
import re
import pandas as pd
import rdkit
from rdkit import Chem, RDLogger

from data_registry import ROOT

SOURCE = ROOT / 'newdataandcode' / 'Est.csv'
EMISSION = ROOT / 'newdataandcode' / 'em.csv'
OUTPUT = ROOT / 'optedcode' / 'curated'


def molecule(smiles):
    return Chem.MolFromSmiles(smiles) if smiles else None


def canonical(smiles):
    mol = molecule(smiles)
    return Chem.MolToSmiles(mol, isomericSmiles=True) if mol is not None else ''


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    source = pd.read_csv(SOURCE, dtype=str, keep_default_na=False)
    emission = pd.read_csv(EMISSION, dtype=str, keep_default_na=False)
    assert list(source.columns) == ['SMILES', 'Est']
    assert list(emission.columns) == ['Chromophore', 'em']
    RDLogger.DisableLog('rdApp.error')

    em_by_canonical = {}
    em_by_exact = {}
    for index, row in emission.iterrows():
        trimmed = row.Chromophore.strip()
        can = canonical(trimmed)
        if can:
            em_by_canonical.setdefault(can, []).append(index + 2)
            em_by_exact.setdefault(trimmed, []).append(index + 2)

    existing_est_canonical = {}
    for index, raw in source.SMILES.items():
        trimmed = raw.strip()
        can = canonical(trimmed)
        if can:
            existing_est_canonical.setdefault(can, []).append(index + 2)

    repaired_values = []
    audit_rows = []
    for index, row in source.iterrows():
        original = row.SMILES
        trimmed = original.strip()
        before = molecule(trimmed)
        action = 'unchanged_valid'
        repaired = original
        removed = 0
        if before is None:
            candidate = re.sub(r'\?+$', '', trimmed)
            removed = len(trimmed) - len(candidate)
            after = molecule(candidate) if removed else None
            if after is not None:
                repaired = candidate
                before = after
                action = 'removed_trailing_question_marks'
        valid_after = before is not None
        can = Chem.MolToSmiles(before, isomericSmiles=True) if valid_after else ''
        em_rows = em_by_canonical.get(can, []) if can else []
        em_exact_rows = em_by_exact.get(repaired.strip(), []) if valid_after else []
        est_rows = existing_est_canonical.get(can, []) if can else []
        if action == 'unchanged_valid':
            evidence = 'already_valid'
        elif em_exact_rows:
            evidence = 'exact_repaired_string_match_in_emission_table'
        elif em_rows:
            evidence = 'canonical_structure_match_in_emission_table'
        elif est_rows:
            evidence = 'canonical_structure_match_in_existing_gap_rows'
        else:
            evidence = 'RDKit_syntax_repair_only'
        repaired_values.append(repaired)
        audit_rows.append({
            'source_row': index + 2, 'raw_index': index, 'target_value': row.Est,
            'original_smiles': original, 'repaired_smiles': repaired, 'action': action,
            'question_marks_removed': removed, 'valid_after': valid_after,
            'canonical_smiles': can, 'emission_canonical_source_rows': ';'.join(map(str, em_rows)),
            'emission_exact_source_rows': ';'.join(map(str, em_exact_rows)),
            'existing_gap_canonical_source_rows': ';'.join(map(str, est_rows)),
            'evidence': evidence,
        })
    RDLogger.EnableLog('rdApp.error')

    repaired = source.copy()
    repaired['SMILES'] = repaired_values
    repaired_path = OUTPUT / 'Est_repaired.csv'
    repaired.to_csv(repaired_path, index=False)
    audit = pd.DataFrame(audit_rows)
    audit.to_csv(OUTPUT / 'SMILES_repair_audit.csv', index=False)

    changed = audit[audit.action != 'unchanged_valid']
    unresolved = audit[~audit.valid_after]
    unchanged_rows = audit[audit.action == 'unchanged_valid']
    assert len(changed) == 15, f'Unexpected repair count: {len(changed)}'
    assert unresolved.empty, f'Unresolved rows: {unresolved.source_row.tolist()}'
    assert all(repaired.loc[row.raw_index, 'SMILES'] == source.loc[row.raw_index, 'SMILES']
               for row in unchanged_rows.itertuples())
    pd.testing.assert_series_equal(repaired['Est'], source['Est'], check_names=False)
    assert all(re.sub(r'\?+$', '', row.original_smiles.strip()) == row.repaired_smiles
               for row in changed.itertuples())

    valid = audit[audit.valid_after]
    groups = valid.groupby('canonical_smiles', sort=False)
    sizes = groups.size()
    conflicts = groups.target_value.nunique().gt(1)
    repaired_gap_comparisons = []
    for row in changed.itertuples():
        if row.existing_gap_canonical_source_rows:
            existing_rows = [int(value) for value in row.existing_gap_canonical_source_rows.split(';') if value]
            existing_targets = [source.iloc[source_row - 2].Est for source_row in existing_rows]
            repaired_gap_comparisons.append({
                'source_row': int(row.source_row), 'existing_source_rows': existing_rows,
                'repaired_target': row.target_value, 'existing_targets': existing_targets,
                'target_conflict': any(str(value) != str(row.target_value) for value in existing_targets),
            })
    summary = {
        'status': 'passed', 'rdkit': rdkit.__version__,
        'source': str(SOURCE.relative_to(ROOT)),
        'source_sha256': hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        'repaired_file': str(repaired_path.relative_to(ROOT)),
        'repaired_sha256': hashlib.sha256(repaired_path.read_bytes()).hexdigest(),
        'rows': len(audit), 'unchanged_valid_rows': len(unchanged_rows),
        'repaired_rows': len(changed), 'unresolved_rows': len(unresolved),
        'all_rows_valid_after': bool(audit.valid_after.all()),
        'removed_single_question_mark_rows': changed.loc[changed.question_marks_removed == 1, 'source_row'].tolist(),
        'removed_double_question_mark_rows': changed.loc[changed.question_marks_removed == 2, 'source_row'].tolist(),
        'cross_dataset_canonical_matches': int((changed.emission_canonical_source_rows != '').sum()),
        'rdkit_only_repair_rows': changed.loc[changed.evidence == 'RDKit_syntax_repair_only', 'source_row'].tolist(),
        'unique_canonical_molecules_after': int(valid.canonical_smiles.nunique()),
        'duplicate_groups_after': int((sizes > 1).sum()),
        'duplicate_extra_rows_after': int(len(valid) - valid.canonical_smiles.nunique()),
        'conflicting_target_groups_after': int(conflicts.sum()),
        'repaired_existing_gap_comparisons': repaired_gap_comparisons,
        'target_values_unchanged': True, 'unchanged_valid_smiles_unchanged': True,
        'repair_rule': 'Only trailing question marks were removed; no atoms, bonds, charges or ring notation were edited.',
        'boundary': 'RDKit parsing validates chemical graph syntax, not compound identity, literature provenance or experimental assignment.',
    }
    (OUTPUT / 'SMILES_repair_report.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')

    lines = ['# 无效 SMILES 保守修复报告', '',
             f"原始表共 {len(audit)} 行；15 行仅因尾随 `?` 无法解析。删除这些尾随符号后，205／205 行均通过 RDKit 解析。"
             '未修改原子、键、电荷、立体化学或任何目标值，原始 CSV 保持不变。', '',
             '| 原 CSV 行 | 删除末尾 ? 数 | 发射表相同规范分子行 | 已有能隙表相同规范分子行 | 证据 |',
             '|---:|---:|---|---|---|']
    for row in changed.itertuples():
        lines.append(f"| {row.source_row} | {row.question_marks_removed} | {row.emission_canonical_source_rows or '—'} | "
                     f"{row.existing_gap_canonical_source_rows or '—'} | {row.evidence} |")
    lines += ['', f"修复后共有 {summary['unique_canonical_molecules_after']} 个不同规范分子，"
              f"重复组 {summary['duplicate_groups_after']} 组，冲突目标组 {summary['conflicting_target_groups_after']} 组。", '']
    for comparison in repaired_gap_comparisons:
        lines.append(f"- 修复行 {comparison['source_row']} 与原能隙表行 {comparison['existing_source_rows']} 为同一规范分子；"
                     f"目标分别为 {comparison['repaired_target']} 与 {comparison['existing_targets']}。"
                     f"目标是否不同：{comparison['target_conflict']}。这些记录不按独立分子处理，也不擅自平均。")
    lines += ['',
              '逐条原始／修复 SMILES 和规范化结构见 `SMILES_repair_audit.csv`。'
              '没有发射表参照的两行仅表示语法修复成功，不代表已独立确认化合物身份。', '']
    (OUTPUT / 'SMILES_repair_report.md').write_text('\n'.join(lines), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
