"""Numerical and structural tests for the regenerated OPT3D workflow."""
import unittest
import numpy as np
from rdkit import Chem

from opt3d_core import (prepare_weights, opt3d_from_distance_matrix, opt3d_direct,
                        generate_optimized_conformer, descriptors_for_molecule)
from generate_opt3d import SL_VALUES, MAX_NSC


class Opt3DTests(unittest.TestCase):
    def test_vectorized_descriptor_matches_literal_formula(self):
        mol = Chem.AddHs(Chem.MolFromSmiles('CCO'))
        self.assertIsNotNone(mol)
        # An arbitrary fixed, finite geometry avoids invoking a second conformer
        # generator in the formula test; the structural test below checks embedding.
        from rdkit.Chem import AllChem
        self.assertEqual(AllChem.EmbedMolecule(mol, randomSeed=42), 0)
        distances = Chem.rdmolops.Get3DDistanceMatrix(mol)
        weights = prepare_weights(mol)
        for sl in [0.02, 0.1, 0.7]:
            fast = opt3d_from_distance_matrix(distances, weights, sl, 12)
            direct = opt3d_direct(distances, weights, sl, 12)
            np.testing.assert_allclose(fast, direct, rtol=1e-12, atol=1e-12)

    def test_rdkit_force_field_structure_and_grid(self):
        mol, metadata = generate_optimized_conformer('CCO', num_conformers=3, max_iterations=500)
        self.assertEqual(mol.GetNumConformers(), 1)
        self.assertEqual(mol.GetConformer().GetPositions().shape[1], 3)
        self.assertTrue(np.isfinite(mol.GetConformer().GetPositions()).all())
        self.assertIn(metadata['force_field'], {'MMFF94s', 'UFF'})
        descriptors = descriptors_for_molecule(mol, [0.02, 0.1], 12)
        self.assertEqual(descriptors.shape, (2, 96))
        self.assertTrue(np.isfinite(descriptors).all())
        pair_count = mol.GetNumAtoms() * (mol.GetNumAtoms() - 1) // 2
        np.testing.assert_allclose(descriptors[:, 0], pair_count)

    def test_grid_contains_supplied_program_values(self):
        self.assertEqual(len(SL_VALUES), 12)
        self.assertTrue({0.02, 0.03, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 0.85, 1.0} <= set(SL_VALUES))
        self.assertEqual(MAX_NSC, 500)


if __name__ == '__main__':
    unittest.main(verbosity=2)
