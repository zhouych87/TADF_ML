"""Independent integrity checks for curated 3D regeneration and record maps."""
import hashlib
import json

import numpy as np
import pandas as pd
from rdkit import Chem

from data_registry import ROOT
from opt3d_core import descriptors_for_molecule
from generate_opt3d import SL_VALUES, MAX_NSC

OUTPUT = ROOT / 'optedcode' / 'generated' / 'opt3d_curated'
OLD = ROOT / 'optedcode' / 'generated' / 'opt3d'
CURATED = ROOT / 'optedcode' / 'curated'
DATA = ROOT / 'data'
SPECS = {
    'emission': ('wlem_clean.csv', 'Chromophore', 'em', 192),
    'gap': ('EST_clean.csv', 'SMILES', 'Est', 184),
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical(smiles):
    return Chem.MolToSmiles(Chem.MolFromSmiles(str(smiles).strip()), isomericSmiles=True)


def main():
    manifest = json.loads((OUTPUT / 'generation_manifest.json').read_text(encoding='utf-8'))
    assert manifest['completed']
    old_manifest = json.loads((OLD / 'generation_manifest.json').read_text(encoding='utf-8'))
    assert sha256(OLD / 'descriptors.npy') == old_manifest['descriptor_sha256']
    descriptors = np.load(OUTPUT / 'descriptors.npy', mmap_mode='r')
    assert descriptors.shape == (203, len(SL_VALUES), 8 * MAX_NSC)
    assert descriptors.shape == tuple(manifest['descriptor_shape'])
    assert np.isfinite(descriptors).all()
    assert sha256(OUTPUT / 'descriptors.npy') == manifest['descriptor_sha256']
    assert sha256(OUTPUT / 'structures.sdf') == manifest['structures_sha256']
    assert sha256(OUTPUT / 'raw_record_map.csv') == manifest['record_map_sha256']
    for relative, expected in manifest['source_hashes'].items():
        assert sha256(ROOT / relative) == expected

    molecules = pd.read_csv(OUTPUT / 'molecules.csv')
    assert len(molecules) == 203 and molecules.success.all()
    assert molecules.canonical_smiles.is_unique
    np.testing.assert_array_equal(molecules.molecule_index.to_numpy(), np.arange(203))
    repair = pd.read_csv(CURATED / 'SMILES_repair_audit.csv')
    changed = repair[repair.action == 'removed_trailing_question_marks']
    repaired = set(changed.canonical_smiles)
    assert len(changed) == len(repaired) == 15
    regenerated = set(molecules.loc[molecules.generation_origin == 'regenerated_repaired',
                                    'canonical_smiles'])
    assert regenerated == repaired
    assert molecules.repaired_molecule_regenerated.sum() == 15
    regen_audit = pd.read_csv(OUTPUT / 'repaired_regeneration_audit.csv')
    assert len(regen_audit) == 15 and set(regen_audit.canonical_smiles) == repaired

    structures = list(Chem.SDMolSupplier(str(OUTPUT / 'structures.sdf'), removeHs=False))
    assert len(structures) == 203 and all(mol is not None for mol in structures)
    recalculated_indices = []
    for index, (mol, row) in enumerate(zip(structures, molecules.itertuples())):
        assert mol.GetNumConformers() == 1
        positions = mol.GetConformer().GetPositions()
        assert positions.shape == (mol.GetNumAtoms(), 3) and np.isfinite(positions).all()
        assert mol.GetProp('CanonicalSMILES') == row.canonical_smiles
        assert mol.GetProp('CuratedGenerationOrigin') == row.generation_origin
        assert np.isfinite(float(mol.GetProp('energy')))
        if row.canonical_smiles in repaired:
            recalculated = descriptors_for_molecule(mol, SL_VALUES, MAX_NSC)
            np.testing.assert_allclose(np.asarray(descriptors[index]), recalculated, rtol=1e-11, atol=1e-10)
            recalculated_indices.append(index)
    assert len(recalculated_indices) == 15

    record_map = pd.read_csv(OUTPUT / 'raw_record_map.csv')
    assert record_map.generation_success.all()
    for target, (file, smiles_column, target_column, count) in SPECS.items():
        target_map = record_map[record_map.target == target].reset_index(drop=True)
        curated = pd.read_csv(DATA / file)
        assert len(target_map) == len(curated) == count
        assert target_map.canonical_smiles.is_unique
        np.testing.assert_array_equal(target_map.curated_index.to_numpy(), np.arange(count))
        np.testing.assert_array_equal(target_map.canonical_smiles.to_numpy(),
                                      curated[smiles_column].map(canonical).to_numpy())
        np.testing.assert_allclose(target_map.target_value.to_numpy(), curated[target_column].to_numpy(),
                                   rtol=0, atol=1e-12)
        source_values = target_map.canonical_smiles.map(molecules.set_index('canonical_smiles').molecule_index)
        np.testing.assert_array_equal(target_map.molecule_index.to_numpy(), source_values.to_numpy())

    report = {
        'status': 'passed', 'molecules': len(molecules), 'structures': len(structures),
        'descriptor_shape': list(descriptors.shape), 'finite_descriptors': True,
        'finite_3d_coordinates': True, 'source_hashes_match': True,
        'old_descriptor_directory_unchanged': True,
        'all_15_repaired_molecules_regenerated': True,
        'regenerated_descriptors_recalculated_from_sdf_indices': recalculated_indices,
        'record_maps_match': {target: count for target, (*_, count) in SPECS.items()},
        'unique_target_rows': True,
        'boundary': 'Integrity checks do not establish that force-field geometries are experimental conformers.',
    }
    (OUTPUT / 'validation_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
