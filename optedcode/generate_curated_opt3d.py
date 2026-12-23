"""Build curated-molecule OPT3D data and regenerate every repaired molecule.

All 15 trailing-'?' repairs receive a fresh ETKDGv3/force-field calculation,
including molecules that happened to have an older cache. Unaffected molecules
reuse the previously validated cache. The original generated directory and all
source CSV files remain untouched.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import hashlib
import json
import time

import numpy as np
import pandas as pd
import rdkit
from rdkit import Chem

from data_registry import ROOT
from generate_opt3d import SL_VALUES, MAX_NSC, cache_path
from opt3d_core import PROTOCOL, SOURCE_LIB, descriptors_for_molecule, generate_optimized_conformer

FALLBACK_PROTOCOL = 'ETKDGv3-single-conf-MMFF94s-UFF-max500-curated-fallback-v1'
OLD = ROOT / 'optedcode' / 'generated' / 'opt3d'
CURATED = ROOT / 'optedcode' / 'curated'
DATA = ROOT / 'data'
SPECS = {
    'emission': {'file': 'wlem_clean.csv', 'smiles': 'Chromophore', 'target': 'em'},
    'gap': {'file': 'EST_clean.csv', 'smiles': 'SMILES', 'target': 'Est'},
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(smiles):
    mol = Chem.MolFromSmiles(str(smiles).strip())
    if mol is None:
        raise ValueError(f'Invalid curated SMILES: {smiles}')
    return Chem.MolToSmiles(mol, isomericSmiles=True)


def load_cache(cache_dir, can):
    saved = np.load(cache_path(cache_dir, can, 10), allow_pickle=False)
    result = {
        'canonical_smiles': can,
        'mol_block': str(saved['mol_block']),
        'metadata': json.loads(str(saved['metadata'])),
        'descriptors': np.asarray(saved['descriptors'], dtype=float),
        'error': '',
    }
    if result['descriptors'].shape != (len(SL_VALUES), 8 * MAX_NSC):
        raise ValueError(f'Invalid cached descriptor shape for {can}')
    if not np.isfinite(result['descriptors']).all():
        raise ValueError(f'Nonfinite cached descriptors for {can}')
    return result


def repaired_worker(can):
    """Always calculate afresh; use an explicit single-conformer fallback on failure."""
    try:
        mol, metadata = generate_optimized_conformer(can, num_conformers=10)
        metadata.update({'curated_regeneration': True, 'runtime_fallback': False})
    except Exception as full_error:
        try:
            mol, metadata = generate_optimized_conformer(can, num_conformers=1, max_iterations=500)
            metadata.update({
                'protocol': FALLBACK_PROTOCOL, 'full_protocol_requested': PROTOCOL,
                'fallback': True, 'runtime_fallback': True,
                'fallback_reason': f'Full 10-conformer calculation failed: {type(full_error).__name__}: {full_error}',
                'num_conformers_requested': 1, 'curated_regeneration': True,
            })
        except Exception as fallback_error:
            return {'canonical_smiles': can, 'mol_block': '', 'metadata': {}, 'descriptors': None,
                    'error': f'{type(fallback_error).__name__}: {fallback_error}'}
    try:
        descriptors = descriptors_for_molecule(mol, SL_VALUES, MAX_NSC)
        if descriptors.shape != (len(SL_VALUES), 8 * MAX_NSC) or not np.isfinite(descriptors).all():
            raise ValueError('Invalid regenerated OPT3D array')
        return {'canonical_smiles': can, 'mol_block': Chem.MolToMolBlock(mol),
                'metadata': metadata, 'descriptors': descriptors, 'error': ''}
    except Exception as exc:
        return {'canonical_smiles': can, 'mol_block': '', 'metadata': {}, 'descriptors': None,
                'error': f'{type(exc).__name__}: {exc}'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--output', default='optedcode/generated/opt3d_curated')
    args = parser.parse_args()
    output = Path(args.output)
    if not output.is_absolute():
        output = ROOT / output
    if output.resolve() == OLD.resolve():
        raise ValueError('Refusing to overwrite the original generated directory')
    cache_dir = output / 'cache'
    cache_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()

    repair = pd.read_csv(CURATED / 'SMILES_repair_audit.csv')
    changed = repair[repair.action == 'removed_trailing_question_marks'].copy()
    assert len(changed) == 15 and changed.canonical_smiles.is_unique
    repaired = list(changed.canonical_smiles)
    repaired_set = set(repaired)

    selected_audit = pd.read_csv(CURATED / 'deduplication_audit.csv')
    selected_audit = selected_audit[selected_audit.selection_status.str.startswith('kept')]
    canonical_order = []
    selected_records = []
    curated_hashes = {}
    for target, spec in SPECS.items():
        path = DATA / spec['file']
        curated_hashes[str(path.relative_to(ROOT))] = sha256(path)
        frame = pd.read_csv(path)
        assert list(frame.columns) == [spec['smiles'], spec['target']]
        for index, row in frame.iterrows():
            can = canonical(row[spec['smiles']])
            matches = selected_audit[(selected_audit.target == target) &
                                     (selected_audit.canonical_smiles == can)]
            assert len(matches) == 1, (target, can, len(matches))
            source = matches.iloc[0]
            assert float(source.selected_target) == float(row[spec['target']])
            selected_records.append({
                'target': target, 'curated_index': index,
                'raw_index': int(source.raw_index), 'source_row': int(source.source_row),
                'canonical_smiles': can, 'target_value': float(row[spec['target']]),
                'repaired_source_row': bool(int(source.source_row) in set(changed.source_row)),
            })
            if can not in canonical_order:
                canonical_order.append(can)
    assert len(selected_records) == 376
    counts = pd.DataFrame(selected_records).groupby('target').size().to_dict()
    assert counts == {'emission': 192, 'gap': 184}
    assert len(canonical_order) == 203

    results = {}
    pending = []
    origin = {}
    old_manifest = json.loads((OLD / 'generation_manifest.json').read_text(encoding='utf-8'))
    assert old_manifest['completed'] and old_manifest['successful_molecules'] == 201
    for can in canonical_order:
        new_cache = cache_path(cache_dir, can, 10)
        old_cache = cache_path(OLD / 'cache', can, 10)
        if can in repaired_set:
            origin[can] = 'regenerated_repaired'
            if new_cache.is_file():
                results[can] = load_cache(cache_dir, can)
                if not results[can]['metadata'].get('curated_regeneration', False):
                    raise ValueError(f'Curated cache lacks regeneration provenance: {can}')
            else:
                pending.append(can)
        elif old_cache.is_file():
            results[can] = load_cache(OLD / 'cache', can)
            origin[can] = 'reused_unaffected_old_cache'
        elif new_cache.is_file():
            results[can] = load_cache(cache_dir, can)
            origin[can] = 'reused_curated_cache'
        else:
            # This branch is only for an unexpected non-repaired missing molecule.
            # All 15 repaired molecules already enter the mandatory fresh queue above.
            pending.append(can)
            origin[can] = 'generated_missing'
    assert len([can for can in canonical_order if can in repaired_set]) == 15
    print(f'Curated union: {len(canonical_order)}; reused: {len(results)}; '
          f'fresh queue: {len(pending)}; repaired requiring fresh descriptors: {len(repaired)}', flush=True)

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(repaired_worker, can): can for can in pending}
        for completed, future in enumerate(as_completed(futures), 1):
            can = futures[future]
            result = future.result()
            if result['error']:
                raise RuntimeError(f'3D generation failed for {can}: {result["error"]}')
            results[can] = result
            np.savez(cache_path(cache_dir, can, 10),
                     descriptors=result['descriptors'], mol_block=np.str_(result['mol_block']),
                     metadata=np.str_(json.dumps(result['metadata'], sort_keys=True)))
            print(f'Fresh {completed}/{len(pending)}: {can[:80]} '
                  f'protocol={result["metadata"].get("protocol")}', flush=True)
    assert set(results) == set(canonical_order)

    molecule_rows = []
    descriptor_blocks = []
    writer = Chem.SDWriter(str(output / 'structures.sdf'))
    for can in canonical_order:
        result = results[can]
        mol = Chem.MolFromMolBlock(result['mol_block'], removeHs=False)
        if mol is None or mol.GetNumConformers() != 1:
            raise ValueError(f'Invalid portable 3D structure: {can}')
        # Match the exact coordinates written to the portable SDF.
        saved_descriptors = descriptors_for_molecule(mol, SL_VALUES, MAX_NSC)
        if not np.isfinite(saved_descriptors).all():
            raise ValueError(f'Nonfinite SDF-round-trip descriptors: {can}')
        descriptor_blocks.append(saved_descriptors)
        metadata = result['metadata']
        for key, value in metadata.items():
            mol.SetProp(str(key), str(value))
        mol.SetProp('CanonicalSMILES', can)
        mol.SetProp('CuratedGenerationOrigin', origin[can])
        writer.write(mol)
        molecule_rows.append({
            'canonical_smiles': can, 'success': True,
            'molecule_index': len(descriptor_blocks) - 1,
            'generation_origin': origin[can],
            'repaired_molecule_regenerated': can in repaired_set,
            **metadata,
        })
    writer.close()
    descriptor_array = np.stack(descriptor_blocks).astype(np.float64)
    np.save(output / 'descriptors.npy', descriptor_array)
    molecules = pd.DataFrame(molecule_rows)
    molecules.to_csv(output / 'molecules.csv', index=False)

    index_lookup = molecules.set_index('canonical_smiles').molecule_index.to_dict()
    record_map = []
    for row in selected_records:
        record_map.append({
            **row, 'generation_success': True,
            'molecule_index': int(index_lookup[row['canonical_smiles']]),
        })
    record_map = pd.DataFrame(record_map)
    record_map.to_csv(output / 'raw_record_map.csv', index=False)
    for target in SPECS:
        part = record_map[record_map.target == target]
        assert part.canonical_smiles.is_unique
        assert part.molecule_index.is_unique
    regen = molecules[molecules.repaired_molecule_regenerated].copy()
    source_lookup = changed.groupby('canonical_smiles').source_row.apply(list).to_dict()
    regen['repaired_source_rows'] = regen.canonical_smiles.map(source_lookup)
    regen[['canonical_smiles', 'repaired_source_rows', 'molecule_index', 'generation_origin',
           'protocol', 'force_field', 'energy', 'converged', 'n_conformers_generated']].to_csv(
        output / 'repaired_regeneration_audit.csv', index=False)
    assert len(regen) == 15

    source_files = {
        'newdataandcode/em.csv': ROOT / 'newdataandcode' / 'em.csv',
        'newdataandcode/Est.csv': ROOT / 'newdataandcode' / 'Est.csv',
        'optedcode/curated/Est_repaired.csv': CURATED / 'Est_repaired.csv',
        'data/wlem_clean.csv': DATA / 'wlem_clean.csv',
        'data/EST_clean.csv': DATA / 'EST_clean.csv',
        'newdataandcode/lib_no_c.py': SOURCE_LIB,
    }
    manifest = {
        'completed': True,
        'dataset': 'one row per canonical molecule; emission minimum and repaired-gap maximum targets',
        'rdkit': rdkit.__version__, 'protocol': PROTOCOL,
        'sl_values': SL_VALUES, 'max_nsc': MAX_NSC, 'channels': 8,
        'unique_input_molecules': len(canonical_order),
        'successful_molecules': len(descriptor_blocks), 'failed_molecules': 0,
        'target_records': counts,
        'repaired_source_rows': changed.source_row.astype(int).tolist(),
        'regenerated_repaired_molecules': len(regen),
        'regenerated_repaired_canonical_smiles': repaired,
        'new_molecules_relative_to_old_union': len([can for can in canonical_order
                                                    if not cache_path(OLD / 'cache', can, 10).is_file()]),
        'reused_unaffected_molecules': int((molecules.generation_origin == 'reused_unaffected_old_cache').sum()),
        'protocol_counts': {str(key): int(value) for key, value in molecules.protocol.value_counts().items()},
        'runtime_fallback_molecules': int(molecules.get('runtime_fallback', False).astype(str).eq('True').sum()),
        'nonconverged_selected_conformers': int((molecules.converged == False).sum()),
        'descriptor_shape': list(descriptor_array.shape),
        'descriptor_dtype': str(descriptor_array.dtype),
        'descriptor_sha256': sha256(output / 'descriptors.npy'),
        'structures_sha256': sha256(output / 'structures.sdf'),
        'record_map_sha256': sha256(output / 'raw_record_map.csv'),
        'source_hashes': {key: sha256(path) for key, path in source_files.items()},
        'old_generation_descriptor_sha256': old_manifest['descriptor_sha256'],
        'selection_rule': ('All 15 repaired molecules freshly regenerated with ETKDGv3 and MMFF94s/UFF; '
                           'unaffected molecules reuse old cache. Full protocol selects the lowest force-field '
                           'energy among 10 conformers; explicit single-conformer fallback is recorded.'),
        'elapsed_seconds': time.time() - started,
        'boundary': 'Force-field coordinates are computational representations, not experimental geometries.',
    }
    (output / 'generation_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == '__main__':
    main()
