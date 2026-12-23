"""Independent integrity checks for generated structures, descriptors and raw-row maps."""
import hashlib
import json
import numpy as np
import pandas as pd
from rdkit import Chem

from data_registry import ROOT
from opt3d_core import descriptors_for_molecule
from generate_opt3d import SL_VALUES, MAX_NSC


def main():
    output = ROOT / 'optedcode' / 'generated' / 'opt3d'
    manifest = json.loads((output / 'generation_manifest.json').read_text(encoding='utf-8'))
    assert manifest['completed']
    descriptors = np.load(output / 'descriptors.npy', mmap_mode='r')
    assert descriptors.shape == tuple(manifest['descriptor_shape'])
    assert np.isfinite(descriptors).all()
    assert hashlib.sha256((output / 'descriptors.npy').read_bytes()).hexdigest() == manifest['descriptor_sha256']
    assert hashlib.sha256((output / 'structures.sdf').read_bytes()).hexdigest() == manifest['structures_sha256']
    molecules = pd.read_csv(output / 'molecules.csv')
    assert len(molecules) == manifest['unique_input_molecules'] == 201
    assert molecules.success.all()
    np.testing.assert_array_equal(molecules.molecule_index.to_numpy(), np.arange(len(molecules)))

    supplier = Chem.SDMolSupplier(str(output / 'structures.sdf'), removeHs=False)
    structures = list(supplier)
    assert len(structures) == len(molecules) and all(mol is not None for mol in structures)
    sample_indices = sorted({0, len(structures) // 2, len(structures) - 1,
                             int(molecules.index[molecules.get('fallback', False) == True][0])})
    for index, (mol, row) in enumerate(zip(structures, molecules.itertuples())):
        assert mol.GetNumConformers() == 1
        positions = mol.GetConformer().GetPositions()
        assert positions.shape == (mol.GetNumAtoms(), 3) and np.isfinite(positions).all()
        assert mol.GetProp('canonical_smiles') == row.canonical_smiles
        assert np.isfinite(float(mol.GetProp('energy')))
        if index in sample_indices:
            recalculated = descriptors_for_molecule(mol, SL_VALUES, MAX_NSC)
            np.testing.assert_allclose(np.asarray(descriptors[index]), recalculated, rtol=1e-11, atol=1e-10)

    record_map = pd.read_csv(output / 'raw_record_map.csv')
    assert record_map.generation_success.all()
    expected = {'emission': 212, 'gap': 190}
    for target, count in expected.items():
        target_map = record_map[record_map.target == target]
        audit = pd.read_csv(ROOT / 'optedcode' / 'results' / 'raw_data_audit' / f'{target}_raw_audit.csv')
        valid = audit[audit.valid_smiles & audit.finite_target]
        assert len(target_map) == len(valid) == count
        np.testing.assert_array_equal(target_map.raw_index.to_numpy(), valid.raw_index.to_numpy())
        np.testing.assert_array_equal(target_map.target_value.to_numpy(), valid.target_value.to_numpy())
        np.testing.assert_array_equal(target_map.canonical_smiles.to_numpy(), valid.canonical_smiles.to_numpy())

    report = {
        'status': 'passed', 'molecules': len(molecules), 'structures': len(structures),
        'descriptor_shape': list(descriptors.shape), 'finite_descriptors': True,
        'finite_3d_coordinates': True, 'source_hashes_match': True,
        'descriptors_recalculated_from_sdf_indices': sample_indices,
        'raw_record_maps_match': expected,
        'runtime_fallback_molecules': manifest['runtime_fallback_molecules'],
        'nonconverged_selected_conformers': manifest['nonconverged_selected_conformers'],
        'boundary': 'Integrity checks do not establish that force-field geometries are experimental conformers.',
    }
    (output / 'validation_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
