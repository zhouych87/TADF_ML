"""Audit raw em.csv / Est.csv curation, duplicate consolidation and archived hashes.

Reproduces the 212 -> 192 (emission, minimum per canonical molecule) and
205 -> 184 (DeltaEST, maximum per canonical molecule) consolidation, verifies
0 mismatches against data/wlem_clean.csv and data/EST_clean.csv, checks source
SHA-256 hashes from generation_manifest.json, and (if present) verifies the
byte-exact SHA-256 of descriptors.npy.

Outputs are written to `reproduced_outputs/curation/` (or --output-dir).
"""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog('rdApp.*')
ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'reproduced_outputs' / 'curation')
    args = parser.parse_args()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((ROOT / 'optedcode/generated/opt3d_curated/generation_manifest.json').read_text(encoding='utf-8'))
    hash_checks = {}
    for rel, expected in manifest['source_hashes'].items():
        p = ROOT / rel
        ok = p.exists() and sha256_file(p) == expected
        hash_checks[rel] = {'present': p.exists(), 'sha256_match': ok, 'expected': expected,
                            'observed': sha256_file(p) if p.exists() else None}
    gdir = ROOT / 'optedcode/generated/opt3d_curated'
    hash_checks['opt3d_curated/structures.sdf'] = {
        'present': (gdir / 'structures.sdf').exists(),
        'sha256_match': sha256_file(gdir / 'structures.sdf') == manifest['structures_sha256'],
    }
    hash_checks['opt3d_curated/raw_record_map.csv'] = {
        'present': (gdir / 'raw_record_map.csv').exists(),
        'sha256_match': sha256_file(gdir / 'raw_record_map.csv') == manifest['record_map_sha256'],
    }
    desc_present = (gdir / 'descriptors.npy').exists()
    hash_checks['opt3d_curated/descriptors.npy'] = {
        'present': desc_present,
        'sha256_match': sha256_file(gdir / 'descriptors.npy') == manifest['descriptor_sha256'] if desc_present else None,
        'note': 'Not present (normal for GitHub package before regeneration)' if not desc_present else None,
    }

    audit, dup_tables = {}, {}
    for key, fn, clean_fn, agg in [('wlem', 'em.csv', 'wlem_clean.csv', min), ('gap', 'Est.csv', 'EST_clean.csv', max)]:
        raw = pd.read_csv(ROOT / 'newdataandcode' / fn)
        smi_col, val_col = raw.columns[0], raw.columns[1]
        rows, n_parse_fail, n_trailing_q_fixed = [], 0, 0
        for i, r in raw.iterrows():
            s = str(r[smi_col]).strip()
            v = r[val_col]
            m = Chem.MolFromSmiles(s)
            if m is None and s.endswith('?'):
                s2 = s.rstrip('?')
                m = Chem.MolFromSmiles(s2)
                if m is not None:
                    s = s2
                    n_trailing_q_fixed += 1
            if m is None:
                n_parse_fail += 1
                continue
            rows.append((i + 2, s, Chem.MolToSmiles(m), float(v)))
        df = pd.DataFrame(rows, columns=['csv_line', 'smiles_used', 'canonical_smiles', 'value'])
        clean = pd.read_csv(ROOT / 'data' / clean_fn)
        ccols = clean.columns.tolist()
        clean_map = {Chem.MolToSmiles(Chem.MolFromSmiles(str(cr[ccols[0]]))): float(cr[ccols[1]]) for _, cr in clean.iterrows()}
        groups = df.groupby('canonical_smiles')
        n_dup_groups = n_extra_rows = mismatch_clean = n_groups_diff_val = 0
        max_spread = 0.0
        diff_spreads, dup_detail = [], []
        for can, g in groups:
            vals = g['value'].tolist()
            av = agg(vals)
            if abs(av - clean_map.get(can, np.nan)) > 1e-9:
                mismatch_clean += 1
            if len(g) > 1:
                n_dup_groups += 1
                n_extra_rows += len(g) - 1
                spread = max(vals) - min(vals)
                max_spread = max(max_spread, spread)
                if spread > 1e-9:
                    n_groups_diff_val += 1
                    diff_spreads.append(spread)
                dup_detail.append({
                    'canonical_smiles': can, 'n_records': len(g),
                    'csv_lines': '; '.join(str(x) for x in g['csv_line']),
                    'values': '; '.join(f'{x:.6g}' for x in vals),
                    'min': min(vals), 'max': max(vals), 'spread': spread, 'consolidated_value': av,
                })
        neg = sorted(set(round(v, 4) for v in df['value'].tolist() if v < 0)) if key == 'gap' else []
        sc_groups = []
        for can in sorted(df['canonical_smiles'].unique()):
            sc = MurckoScaffold.MurckoScaffoldSmiles(mol=Chem.MolFromSmiles(can))
            sc_groups.append(sc if sc else f'ACYCLIC::{can}')
        cnt = Counter(sc_groups)
        min39 = None
        if key == 'gap':
            m39 = df[df['value'] < -0.389]['canonical_smiles'].iloc[0]
            min39 = {'canonical_smiles': m39, 'value': float(df[df['canonical_smiles'] == m39]['value'].iloc[0]),
                     'heavy_atoms': Chem.MolFromSmiles(m39).GetNumHeavyAtoms()}
        audit[key] = {
            'raw_rows': int(len(raw)), 'unrecoverable_parse_failures': n_parse_fail,
            'trailing_q_repaired': n_trailing_q_fixed, 'unique_molecules': int(groups.ngroups),
            'duplicate_groups': n_dup_groups, 'extra_duplicate_rows_merged': n_extra_rows,
            'dup_groups_with_different_values': n_groups_diff_val, 'max_spread': float(max_spread),
            'mean_spread_diff_groups': float(np.mean(diff_spreads)) if diff_spreads else 0.0,
            'clean_matrix_rows': int(len(clean)), 'mismatches_vs_clean_csv': mismatch_clean,
            'target_min': float(df['value'].min()), 'target_max': float(df['value'].max()),
            'negative_values': neg, 'min_value_molecule': min39,
            'murcko_groups': len(cnt), 'max_murcko_group_size': int(max(cnt.values())),
        }
        dup_tables[key] = pd.DataFrame(dup_detail).sort_values('spread', ascending=False)

    # Hard integrity assertions for the curated datasets.
    assert audit['wlem']['unique_molecules'] == 192 and audit['wlem']['clean_matrix_rows'] == 192
    assert audit['gap']['unique_molecules'] == 184 and audit['gap']['clean_matrix_rows'] == 184
    assert audit['wlem']['mismatches_vs_clean_csv'] == 0 and audit['gap']['mismatches_vs_clean_csv'] == 0
    for rel, rec in hash_checks.items():
        if rec.get('sha256_match') is False:
            raise AssertionError(f'SHA-256 mismatch for {rel}')

    dup_tables['wlem'].to_csv(out / 'wlem_duplicate_groups.csv', index=False)
    dup_tables['gap'].to_csv(out / 'gap_duplicate_groups.csv', index=False)
    (out / 'curation_audit.json').write_text(json.dumps({'cleaning_audit': audit, 'hash_checks': hash_checks}, indent=2), encoding='utf-8')
    print(json.dumps({'cleaning_audit': audit, 'all_present_hashes_match': True}, indent=2))


if __name__ == '__main__':
    main()
