"""Collapse repeated canonical molecules using declared target-extreme rules.

Rules (2026-12-05):
- emission: keep the minimum finite lambda_em for each canonical molecule;
- gap: repair only trailing '?' corruption first, then keep the maximum finite
  delta_EST for each canonical molecule.

The earliest source row is retained when the selected extreme value is tied.
No source CSV is overwritten. All removals remain traceable in the row audit.
"""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from rdkit import Chem

from data_registry import ROOT

OUTPUT = ROOT / 'optedcode' / 'curated'
DATA = ROOT / 'data'
GENERATED = ROOT / 'optedcode' / 'generated' / 'opt3d' / 'molecules.csv'
SPECS = {
    'emission': {
        'path': ROOT / 'newdataandcode' / 'em.csv',
        'smiles': 'Chromophore', 'target': 'em', 'rule': 'min',
        'label': 'lambda_em (nm)', 'output': 'em_unique_min.csv', 'delivery': 'wlem_clean.csv',
    },
    'gap': {
        'path': OUTPUT / 'Est_repaired.csv',
        'smiles': 'SMILES', 'target': 'Est', 'rule': 'max',
        'label': 'delta_EST (eV)', 'output': 'Est_unique_max.csv', 'delivery': 'EST_clean.csv',
    },
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(smiles):
    mol = Chem.MolFromSmiles(str(smiles).strip())
    if mol is None:
        raise ValueError(f'Invalid SMILES after declared preprocessing: {smiles}')
    return Chem.MolToSmiles(mol, isomericSmiles=True)


def structure_lookup():
    frame = pd.read_csv(GENERATED)
    success = frame.success.astype(str).str.lower().eq('true')
    return {
        row.canonical_smiles: (True, int(row.molecule_index))
        for row in frame[success].itertuples()
    }


def curate(name, spec, structures):
    raw = pd.read_csv(spec['path'], dtype=str, keep_default_na=False)
    assert list(raw.columns) == [spec['smiles'], spec['target']]
    rows = []
    for index, row in raw.iterrows():
        processed = row[spec['smiles']].strip()
        value = pd.to_numeric(pd.Series([row[spec['target']]]), errors='coerce').iloc[0]
        if pd.isna(value) or not np.isfinite(value):
            raise ValueError(f'Nonfinite target at {name} CSV row {index + 2}')
        rows.append({
            'source_row': index + 2,
            'raw_index': index,
            'original_smiles': row[spec['smiles']],
            'processed_smiles': processed,
            'canonical_smiles': canonical(processed),
            'target_literal': row[spec['target']],
            'target_value': float(value),
        })
    frame = pd.DataFrame(rows)
    group_info = {}
    curated_rows = []
    conflict_groups = []
    for can, group in frame.groupby('canonical_smiles', sort=False):
        values = group.target_value.astype(float)
        extreme = float(values.min() if spec['rule'] == 'min' else values.max())
        candidates = group[group.target_value.eq(extreme)].sort_values('source_row')
        selected = candidates.iloc[0]
        info = {
            'canonical_smiles': can,
            'group_size': int(len(group)),
            'group_min': float(values.min()),
            'group_max': float(values.max()),
            'target_conflict': bool(group.target_value.nunique() > 1),
            'selected_source_row': int(selected.source_row),
            'selected_target': extreme,
        }
        group_info[can] = info
        available, molecule_index = structures.get(can, (False, -1))
        curated_rows.append({
            'canonical_smiles': can,
            'selected_smiles': selected.processed_smiles,
            'selected_target': extreme,
            'selected_target_literal': selected.target_literal,
            'selected_source_row': int(selected.source_row),
            'structure_available': available,
            'molecule_index': molecule_index,
            **info,
        })
        if info['target_conflict']:
            conflict_groups.append({
                'canonical_smiles': can,
                'source_rows': group.source_row.astype(int).tolist(),
                'targets': values.tolist(),
                'selected_source_row': int(selected.source_row),
                'selected_target': extreme,
                'removed_source_rows': [int(value) for value in group.source_row
                                        if int(value) != int(selected.source_row)],
            })

    audit_rows = []
    for row in frame.itertuples():
        info = group_info[row.canonical_smiles]
        selected = int(row.source_row) == info['selected_source_row']
        if selected and info['group_size'] == 1:
            status = 'kept_single'
        elif selected and info['target_conflict']:
            status = f"kept_{spec['rule']}_conflict_representative"
        elif selected:
            status = 'kept_same_target_representative'
        elif info['target_conflict']:
            status = f"removed_by_{spec['rule']}_rule"
        else:
            status = 'removed_same_target_duplicate'
        available, molecule_index = structures.get(row.canonical_smiles, (False, -1))
        audit_rows.append({
            'target': name,
            **{key: getattr(row, key) for key in [
                'source_row', 'raw_index', 'original_smiles', 'processed_smiles',
                'canonical_smiles', 'target_value']},
            **info,
            'selection_status': status,
            'structure_available': available,
            'molecule_index': molecule_index,
        })

    curated = pd.DataFrame(curated_rows)
    output = pd.DataFrame({
        spec['smiles']: curated.selected_smiles,
        spec['target']: curated.selected_target_literal,
    })
    output.to_csv(OUTPUT / spec['output'], index=False)
    DATA.mkdir(parents=True, exist_ok=True)
    output.to_csv(DATA / spec['delivery'], index=False)
    audit = pd.DataFrame(audit_rows)
    sizes = curated.group_size
    conflicts = curated.target_conflict
    summary = {
        'source': str(spec['path'].relative_to(ROOT)),
        'source_sha256': sha256(spec['path']),
        'rule': f"one row per canonical SMILES; keep {spec['rule']} {spec['label']}; earliest source row on ties",
        'input_rows': len(frame),
        'valid_smiles_and_finite_targets': len(frame),
        'unique_canonical_molecules': len(curated),
        'duplicate_groups': int(sizes.gt(1).sum()),
        'duplicate_extra_rows': int(len(frame) - len(curated)),
        'same_target_duplicate_groups': int((sizes.gt(1) & ~conflicts).sum()),
        'conflicting_target_groups': int(conflicts.sum()),
        'duplicate_group_size_distribution': {str(int(key)): int(value) for key, value in
                                               sizes[sizes.gt(1)].value_counts().sort_index().items()},
        'curated_rows': len(output),
        'curated_file': str((OUTPUT / spec['output']).relative_to(ROOT)),
        'curated_sha256': sha256(OUTPUT / spec['output']),
        'delivery_file': str((DATA / spec['delivery']).relative_to(ROOT)),
        'delivery_sha256': sha256(DATA / spec['delivery']),
        'existing_3d_ready_molecules': int(curated.structure_available.sum()),
        'existing_3d_pending_molecules': int((~curated.structure_available).sum()),
        'existing_3d_pending_canonical_smiles': curated.loc[~curated.structure_available,
                                                            'canonical_smiles'].tolist(),
        'conflict_resolutions': conflict_groups,
    }
    return output, audit, curated, summary


def style_sheet(ws, widths=None):
    ws.sheet_view.showGridLines = False
    ws.freeze_panes = 'A2'
    if ws.max_row >= 1:
        for cell in ws[1]:
            cell.font = Font(bold=True, color='FFFFFF')
            cell.fill = PatternFill('solid', fgColor='1F4E78')
            cell.alignment = Alignment(vertical='center')
        ws.auto_filter.ref = ws.dimensions
        ws.row_dimensions[1].height = 24
    for index in range(1, ws.max_column + 1):
        header = str(ws.cell(1, index).value or '')
        width = (widths or {}).get(header, 18)
        ws.column_dimensions[get_column_letter(index)].width = width


def add_workbook(all_raw, all_curated, summaries, path):
    wb = Workbook()
    summary_ws = wb.active
    summary_ws.title = 'Summary'
    summary_ws.append(['Metric', 'lambda_em', 'delta_EST'])
    ranges = {}
    for target, sheet_prefix in [('emission', 'em'), ('gap', 'gap')]:
        raw = all_raw[target]
        curated = all_curated[target]
        raw_ws = wb.create_sheet(f'{sheet_prefix}_raw')
        raw_headers = ['source_row', 'raw_index', 'original_smiles', 'processed_smiles',
                       'canonical_smiles', 'target_value', 'group_size', 'group_min',
                       'group_max', 'target_conflict', 'selected_source_row',
                       'selection_status', 'structure_available', 'molecule_index']
        raw_ws.append(raw_headers)
        raw_end = len(raw) + 1
        for excel_row, row in enumerate(raw.itertuples(), 2):
            raw_ws.append([
                int(row.source_row), int(row.raw_index), row.original_smiles,
                row.processed_smiles, row.canonical_smiles, float(row.target_value),
                f'=COUNTIF($E$2:$E${raw_end},E{excel_row})',
                f'=MINIFS($F$2:$F${raw_end},$E$2:$E${raw_end},E{excel_row})',
                f'=MAXIFS($F$2:$F${raw_end},$E$2:$E${raw_end},E{excel_row})',
                f'=H{excel_row}<>I{excel_row}',
                f'=MINIFS($A$2:$A${raw_end},$E$2:$E${raw_end},E{excel_row},'
                f'$F$2:$F${raw_end},{("H" if SPECS[target]["rule"] == "min" else "I")}{excel_row})',
                f'=IF(A{excel_row}=K{excel_row},IF(G{excel_row}=1,"kept_single",'
                f'"kept_representative"),IF(H{excel_row}=I{excel_row},'
                f'"removed_same_target_duplicate","removed_by_extreme_rule"))',
                bool(row.structure_available), int(row.molecule_index),
            ])
        style_sheet(raw_ws, {'original_smiles': 55, 'processed_smiles': 55,
                             'canonical_smiles': 55, 'selection_status': 32})
        raw_ws.freeze_panes = 'F2'

        unique_ws = wb.create_sheet(f'{sheet_prefix}_unique')
        unique_headers = ['canonical_smiles', 'selected_smiles', 'selected_target',
                          'selected_source_row', 'group_size', 'group_min', 'group_max',
                          'target_conflict', 'structure_available', 'molecule_index']
        unique_ws.append(unique_headers)
        unique_end = len(curated) + 1
        for excel_row, row in enumerate(curated.itertuples(), 2):
            aggregation = 'MINIFS' if SPECS[target]['rule'] == 'min' else 'MAXIFS'
            unique_ws.append([
                row.canonical_smiles, row.selected_smiles,
                f'={aggregation}({sheet_prefix}_raw!$F$2:$F${raw_end},'
                f'{sheet_prefix}_raw!$E$2:$E${raw_end},A{excel_row})',
                f'=MINIFS({sheet_prefix}_raw!$A$2:$A${raw_end},'
                f'{sheet_prefix}_raw!$E$2:$E${raw_end},A{excel_row},'
                f'{sheet_prefix}_raw!$F$2:$F${raw_end},C{excel_row})',
                f'=COUNTIF({sheet_prefix}_raw!$E$2:$E${raw_end},A{excel_row})',
                f'=MINIFS({sheet_prefix}_raw!$F$2:$F${raw_end},'
                f'{sheet_prefix}_raw!$E$2:$E${raw_end},A{excel_row})',
                f'=MAXIFS({sheet_prefix}_raw!$F$2:$F${raw_end},'
                f'{sheet_prefix}_raw!$E$2:$E${raw_end},A{excel_row})',
                f'=F{excel_row}<>G{excel_row}',
                bool(row.structure_available), int(row.molecule_index),
            ])
        style_sheet(unique_ws, {'canonical_smiles': 55, 'selected_smiles': 55})
        unique_ws.freeze_panes = 'C2'
        ranges[target] = {'raw_end': raw_end, 'unique_end': unique_end, 'prefix': sheet_prefix}

    metrics = [
        ('Input rows', 'COUNTA({p}_raw!$A$2:$A${r})'),
        ('Valid rows with finite targets', 'COUNT({p}_raw!$F$2:$F${r})'),
        ('Unique canonical molecules', 'COUNTA({p}_unique!$A$2:$A${u})'),
        ('Duplicate groups', 'COUNTIF({p}_unique!$E$2:$E${u},">1")'),
        ('Duplicate extra rows', 'B5-B6'),
        ('Same-target duplicate groups', 'COUNTIFS({p}_unique!$E$2:$E${u},">1",{p}_unique!$H$2:$H${u},FALSE)'),
        ('Conflicting-target groups', 'COUNTIF({p}_unique!$H$2:$H${u},TRUE)'),
        ('Final curated rows', 'COUNTA({p}_unique!$B$2:$B${u})'),
        ('Existing 3D-ready molecules', 'COUNTIF({p}_unique!$I$2:$I${u},TRUE)'),
        ('Existing 3D-pending molecules', 'B11-B12'),
        ('Removed duplicate rows', 'B4-B11'),
    ]
    for row_number, (label, template) in enumerate(metrics, 4):
        summary_ws.cell(row_number, 1, label)
        for column, target in [(2, 'emission'), (3, 'gap')]:
            info = ranges[target]
            if row_number == 8:  # duplicate extra rows = valid rows - unique rows
                formula = f'={get_column_letter(column)}5-{get_column_letter(column)}6'
            elif row_number == 13:  # pending = curated - ready
                formula = f'={get_column_letter(column)}11-{get_column_letter(column)}12'
            elif row_number == 14:  # removed = input - curated
                formula = f'={get_column_letter(column)}4-{get_column_letter(column)}11'
            else:
                formula = '=' + template.format(p=info['prefix'], r=info['raw_end'], u=info['unique_end'])
            summary_ws.cell(row_number, column, formula)
    summary_ws['A16'] = 'Selection rule'
    summary_ws['B16'] = 'Minimum lambda_em per canonical molecule'
    summary_ws['C16'] = 'Maximum delta_EST per canonical molecule'
    summary_ws['A17'] = 'Tie handling'
    summary_ws['B17'] = 'Earliest original CSV row'
    summary_ws['C17'] = 'Earliest repaired-source CSV row'
    summary_ws['A19'] = 'Definition'
    summary_ws['B19'] = ('Duplicate extra rows = valid rows - unique canonical molecules. '
                         'Conflicting groups are collapsed to one representative, not deleted entirely.')
    summary_ws.merge_cells('B19:C19')
    summary_ws['B19'].alignment = Alignment(wrap_text=True, vertical='top')
    summary_ws.row_dimensions[19].height = 42
    style_sheet(summary_ws, {'Metric': 36, 'lambda_em': 44, 'delta_EST': 44})
    summary_ws.freeze_panes = 'B4'
    wb.calculation.fullCalcOnLoad = True
    wb.calculation.forceFullCalc = True
    wb.calculation.calcMode = 'auto'
    wb.save(path)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    structures = structure_lookup()
    outputs, audits, curated, summaries = {}, {}, {}, {}
    for name, spec in SPECS.items():
        output, audit, groups, summary = curate(name, spec, structures)
        outputs[name], audits[name], curated[name], summaries[name] = output, audit, groups, summary
        assert len(output) == summary['unique_canonical_molecules']
        assert output[spec['smiles']].map(canonical).is_unique
        numeric = pd.to_numeric(output[spec['target']])
        for row in groups.itertuples():
            selected = output.iloc[row.Index]
            assert canonical(selected[spec['smiles']]) == row.canonical_smiles
            assert float(numeric.iloc[row.Index]) == row.selected_target
            expected = row.group_min if spec['rule'] == 'min' else row.group_max
            assert row.selected_target == expected
    combined_audit = pd.concat(audits.values(), ignore_index=True)
    combined_audit.to_csv(OUTPUT / 'deduplication_audit.csv', index=False)
    report = {
        'status': 'passed',
        'source_files_unchanged': True,
        'targets': summaries,
        'notes': [
            'A duplicate group is one canonical SMILES with more than one valid finite-target row.',
            'Duplicate extra rows count rows removed by collapsing each group to one representative.',
            'Conflicting groups are not discarded wholesale; the declared extreme value is retained.',
            'Existing 3D readiness refers to the previously generated OPT3D structure/descriptors; no new 3D calculation was run.',
            'Previous model metrics and result directories were not overwritten.',
        ],
    }
    (OUTPUT / 'deduplication_summary.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    add_workbook(audits, curated, summaries, OUTPUT / 'molecular_deduplication_summary.xlsx')
    print(json.dumps({
        'status': report['status'],
        'emission': {key: value for key, value in summaries['emission'].items()
                     if key not in {'conflict_resolutions', 'existing_3d_pending_canonical_smiles'}},
        'gap': {key: value for key, value in summaries['gap'].items()
                if key not in {'conflict_resolutions', 'existing_3d_pending_canonical_smiles'}},
        'gap_existing_3d_pending_canonical_smiles': summaries['gap']['existing_3d_pending_canonical_smiles'],
    }, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
