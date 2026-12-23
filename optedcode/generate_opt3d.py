"""Generate optimized RDKit 3D structures and a predeclared OPT3D grid."""
from pathlib import Path
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import time
import numpy as np
import pandas as pd
import rdkit
from rdkit import Chem

from data_registry import ROOT
from opt3d_core import PROTOCOL, SOURCE_LIB, descriptors_for_molecule, generate_optimized_conformer

SL_VALUES = [0.02, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.30, 0.50, 0.70, 0.85, 1.00]
MAX_NSC = 500


def cache_path(cache_dir, canonical, num_conformers):
    identity = json.dumps({'smiles': canonical, 'protocol': PROTOCOL, 'sl': SL_VALUES,
                           'max_nsc': MAX_NSC, 'num_conformers': num_conformers}, sort_keys=True)
    return cache_dir / (hashlib.sha256(identity.encode('utf-8')).hexdigest() + '.npz')


def worker(canonical, num_conformers):
    try:
        mol, metadata = generate_optimized_conformer(canonical, num_conformers=num_conformers)
        descriptors = descriptors_for_molecule(mol, SL_VALUES, MAX_NSC)
        if descriptors.shape != (len(SL_VALUES), 8 * MAX_NSC) or not np.isfinite(descriptors).all():
            raise RuntimeError('Invalid generated OPT3D array.')
        return {'canonical_smiles': canonical, 'mol_block': Chem.MolToMolBlock(mol),
                'metadata': metadata, 'descriptors': descriptors, 'error': ''}
    except Exception as exc:
        return {'canonical_smiles': canonical, 'mol_block': '', 'metadata': {},
                'descriptors': None, 'error': f'{type(exc).__name__}: {exc}'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--num-conformers', type=int, default=10)
    parser.add_argument('--output', default='optedcode/generated/opt3d')
    parser.add_argument('--finalize-only', action='store_true',
                        help='Assemble existing cache and record missing entries as failures; do not start new calculations.')
    args = parser.parse_args()
    output = Path(args.output)
    if not output.is_absolute():
        output = ROOT / output
    cache_dir = output / 'cache'
    cache_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()

    audit_dir = ROOT / 'optedcode' / 'results' / 'raw_data_audit'
    audit_frames = []
    canonical_order = []
    for target in ['emission', 'gap']:
        frame = pd.read_csv(audit_dir / f'{target}_raw_audit.csv')
        valid = frame[frame.valid_smiles & frame.finite_target].copy()
        audit_frames.append(valid.assign(target=target))
        for canonical in valid.canonical_smiles:
            if canonical not in canonical_order:
                canonical_order.append(canonical)
    all_valid = pd.concat(audit_frames, ignore_index=True)
    pending = []
    results = {}
    for canonical in canonical_order:
        path = cache_path(cache_dir, canonical, args.num_conformers)
        if path.is_file():
            try:
                saved = np.load(path, allow_pickle=False)
                results[canonical] = {
                    'canonical_smiles': canonical, 'mol_block': str(saved['mol_block']),
                    'metadata': json.loads(str(saved['metadata'])), 'descriptors': saved['descriptors'], 'error': ''}
                if results[canonical]['descriptors'].shape != (len(SL_VALUES), 8 * MAX_NSC):
                    raise ValueError('Incomplete descriptor cache')
            except (ValueError, KeyError, OSError, EOFError) as exc:
                print(f'Ignoring unreadable cache for {canonical}: {exc}', flush=True)
                results.pop(canonical, None)
                pending.append(canonical)
        else:
            pending.append(canonical)
    print(f'Unique molecules: {len(canonical_order)}; cached: {len(results)}; pending: {len(pending)}', flush=True)
    if args.finalize_only:
        for canonical in pending:
            results[canonical] = {'canonical_smiles': canonical, 'mol_block': '', 'metadata': {},
                                  'descriptors': None,
                                  'error': 'No successful cached structure after documented generation/fallback attempts.'}
        pending = []

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(worker, canonical, args.num_conformers): canonical for canonical in pending}
        for completed, future in enumerate(as_completed(futures), 1):
            canonical = futures[future]
            result = future.result()
            results[canonical] = result
            if result['error']:
                error_path = cache_path(cache_dir, canonical, args.num_conformers).with_suffix('.error.json')
                error_path.write_text(json.dumps(result['error']), encoding='utf-8')
            else:
                np.savez(cache_path(cache_dir, canonical, args.num_conformers),
                         descriptors=result['descriptors'], mol_block=np.str_(result['mol_block']),
                         metadata=np.str_(json.dumps(result['metadata'], sort_keys=True)))
            if completed % 10 == 0 or completed == len(pending) or result['error']:
                print(f'Completed {completed}/{len(pending)} new molecules; latest status: {result["error"] or "OK"}', flush=True)

    molecules = []
    descriptor_blocks = []
    record_map = []
    writer = Chem.SDWriter(str(output / 'structures.sdf'))
    for canonical in canonical_order:
        result = results[canonical]
        metadata = result['metadata']
        success = not result['error']
        molecule_index = len(descriptor_blocks) if success else -1
        molecules.append({'canonical_smiles': canonical, 'success': success,
                          'molecule_index': molecule_index, 'error': result['error'], **metadata})
        if success:
            mol = Chem.MolFromMolBlock(result['mol_block'], removeHs=False)
            # Use exactly the coordinates stored in the portable structure file.
            # This removes small discrepancies caused by standard SDF coordinate rounding.
            saved_coordinates_descriptors = descriptors_for_molecule(mol, SL_VALUES, MAX_NSC)
            if not np.isfinite(saved_coordinates_descriptors).all():
                raise ValueError(f'Nonfinite descriptors after SDF coordinate round-trip: {canonical}')
            descriptor_blocks.append(saved_coordinates_descriptors)
            for key, value in metadata.items():
                mol.SetProp(str(key), str(value))
            writer.write(mol)
    writer.close()
    if not descriptor_blocks:
        raise RuntimeError('No molecules were generated successfully.')
    descriptor_array = np.stack(descriptor_blocks).astype(np.float64)
    np.save(output / 'descriptors.npy', descriptor_array)
    molecule_table = pd.DataFrame(molecules)
    molecule_table.to_csv(output / 'molecules.csv', index=False)

    success_lookup = {row.canonical_smiles: row for row in molecule_table.itertuples()}
    for row in all_valid.itertuples():
        generated = success_lookup[row.canonical_smiles]
        record_map.append({'target': row.target, 'raw_index': int(row.raw_index),
                           'source_row': int(row.source_row), 'canonical_smiles': row.canonical_smiles,
                           'target_value': float(row.target_value), 'generation_success': bool(generated.success),
                           'molecule_index': int(generated.molecule_index)})
    pd.DataFrame(record_map).to_csv(output / 'raw_record_map.csv', index=False)
    manifest = {
        'completed': True, 'protocol': PROTOCOL,
        'protocol_counts': {str(key): int(value) for key, value in molecule_table.protocol.value_counts().items()},
        'runtime_fallback_molecules': int((molecule_table.get('fallback', False) == True).sum()), 'rdkit': rdkit.__version__,
        'sl_values': SL_VALUES, 'max_nsc': MAX_NSC, 'channels': 8,
        'num_conformers_requested': args.num_conformers,
        'unique_input_molecules': len(canonical_order), 'successful_molecules': len(descriptor_blocks),
        'failed_molecules': int((~molecule_table.success).sum()),
        'nonconverged_selected_conformers': int((molecule_table.success & (molecule_table.converged == False)).sum()),
        'source_hashes': {
            'em': hashlib.sha256((ROOT / 'newdataandcode' / 'em.csv').read_bytes()).hexdigest(),
            'Est': hashlib.sha256((ROOT / 'newdataandcode' / 'Est.csv').read_bytes()).hexdigest(),
            'lib_no_c': hashlib.sha256(SOURCE_LIB.read_bytes()).hexdigest(),
        },
        'descriptor_shape': list(descriptor_array.shape),
        'descriptor_dtype': str(descriptor_array.dtype),
        'descriptor_sha256': hashlib.sha256((output / 'descriptors.npy').read_bytes()).hexdigest(),
        'structures_sha256': hashlib.sha256((output / 'structures.sdf').read_bytes()).hexdigest(),
        'elapsed_seconds': time.time() - started,
        'selection_rule': 'Full protocol: lowest force-field energy among 10 generated conformers. Explicit runtime fallback: one conformer, maximum 500 optimization iterations. No target values used.',
        'boundary': 'A single force-field conformer is a computational representation, not an experimentally observed geometry.',
    }
    (output / 'generation_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == '__main__':
    main()
