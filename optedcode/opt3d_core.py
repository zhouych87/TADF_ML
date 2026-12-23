"""Pure RDKit conformer generation and vectorized OPT3D/3D-MoRSE descriptors.

The atomic weight tables and ISTAT definition come from the supplied
newdataandcode/lib_no_c.py. No OpenBabel, PySCF or MPI dependency is needed.
"""
from pathlib import Path
import ast
import hashlib
import math
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

ROOT = Path(__file__).resolve().parents[1]
SOURCE_LIB = ROOT / 'newdataandcode' / 'lib_no_c.py'
WEIGHT_NAMES = ['unweighted', 'mass', 'vdw', 'polarizability',
                'electronegativity', 'ionization', 'istat', 'covalent_radius']
TABLE_NAMES = ['mw', 'vdW', 'pol', 'neg', 'ionpol', 'rcov']
PROTOCOL = 'ETKDGv3-10conf-MMFF94s-UFF-fallback-v1'


def supplied_weight_tables():
    """Read literal arrays without executing the dependency-heavy source module."""
    tree = ast.parse(SOURCE_LIB.read_text(encoding='utf-8'))
    values = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in TABLE_NAMES:
                values[name] = np.asarray(ast.literal_eval(node.value), dtype=float)
    if set(values) != set(TABLE_NAMES):
        raise ValueError('Could not recover all supplied OPT3D weight tables.')
    return values


def principal_quantum_number(atomic_number):
    if atomic_number <= 2:
        return 1
    if atomic_number <= 10:
        return 2
    if atomic_number <= 18:
        return 3
    if atomic_number <= 36:
        return 4
    if atomic_number <= 54:
        return 5
    if atomic_number <= 86:
        return 6
    return 7


def prepare_weights(mol):
    """Reproduce the eight weight channels used by the supplied OPT3D code."""
    tables = supplied_weight_tables()
    atoms = list(mol.GetAtoms())
    count = len(atoms)
    istat = np.ones(count, dtype=float)
    periodic = Chem.GetPeriodicTable()
    for index, atom in enumerate(atoms):
        atomic_number = atom.GetAtomicNum()
        degree = atom.GetDegree()
        if degree > 0 and atomic_number > 1:
            hydrogens = atom.GetTotalNumHs(includeNeighbors=True)
            valence = periodic.GetNOuterElecs(atomic_number)
            dv = valence - hydrogens
            quantum = principal_quantum_number(atomic_number)
            heavy_degree = degree - hydrogens
            if heavy_degree > 0:
                istat[index] = round(1000 * (4.0 / (quantum * quantum) * dv + 1.0) / heavy_degree) / 1000
    numbers = [atom.GetAtomicNum() for atom in atoms]
    channels = [np.ones(count, dtype=float)]
    channels += [np.asarray([tables[name][number - 1] for number in numbers], dtype=float)
                 for name in ['mw', 'vdW', 'pol', 'neg', 'ionpol']]
    channels += [istat, np.asarray([tables['rcov'][number - 1] for number in numbers], dtype=float)]
    weights = np.vstack(channels)
    if weights.shape != (8, count) or not np.isfinite(weights).all():
        raise ValueError('Invalid OPT3D atomic weights.')
    return weights


def opt3d_from_distance_matrix(distance_matrix, weights, sl, nsc, chunk_size=64):
    """Vectorized equivalent of lib_no_c.cal3dcore for one scaling parameter."""
    distance_matrix = np.asarray(distance_matrix, dtype=float)
    weights = np.asarray(weights, dtype=float)
    count = distance_matrix.shape[0]
    row, column = np.triu_indices(count, 1)
    pair_weights = weights[:, row] * weights[:, column]
    output = np.zeros((8, nsc), dtype=float)
    for start in range(0, nsc, chunk_size):
        s = np.arange(start, min(start + chunk_size, nsc), dtype=float)
        theta = s[:, None] * (float(sl) * distance_matrix[row, column])[None, :]
        members = np.ones_like(theta)
        nonzero = theta != 0
        np.sin(theta, out=members, where=nonzero)
        np.divide(members, theta, out=members, where=nonzero)
        members[~nonzero] = 1.0
        output[:, start:start + len(s)] = pair_weights @ members.T
    return output.reshape(-1)


def opt3d_direct(distance_matrix, weights, sl, nsc):
    """Independent literal-loop implementation used only for numerical tests."""
    count = distance_matrix.shape[0]
    result = np.zeros((8, nsc), dtype=float)
    for left in range(count - 1):
        for right in range(left + 1, count):
            distance = float(sl) * distance_matrix[left, right]
            for s in range(nsc):
                member = 1.0 if s == 0 else math.sin(s * distance) / (s * distance)
                for channel in range(8):
                    result[channel, s] += weights[channel, left] * weights[channel, right] * member
    return result.reshape(-1)


def stable_seed(canonical_smiles):
    return int.from_bytes(hashlib.sha256(canonical_smiles.encode('utf-8')).digest()[:4], 'little') & 0x7fffffff


def generate_optimized_conformer(smiles, num_conformers=10, max_iterations=2000):
    """Embed with ETKDGv3, optimize all conformers and return the lowest-energy one."""
    canonical = Chem.MolToSmiles(Chem.MolFromSmiles(smiles), isomericSmiles=True)
    mol = Chem.AddHs(Chem.MolFromSmiles(canonical))
    seed = stable_seed(canonical)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.numThreads = 1
    params.pruneRmsThresh = 0.35
    params.enforceChirality = True
    params.useSmallRingTorsions = True
    params.useMacrocycleTorsions = True
    conformer_ids = list(AllChem.EmbedMultipleConfs(mol, numConfs=num_conformers, params=params))
    if not conformer_ids:
        params.useRandomCoords = True
        conformer_ids = list(AllChem.EmbedMultipleConfs(mol, numConfs=num_conformers, params=params))
    if not conformer_ids:
        raise RuntimeError('RDKit ETKDGv3 did not generate a conformer.')

    properties = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant='MMFF94s')
    if properties is not None:
        force_field = 'MMFF94s'
        optimization = AllChem.MMFFOptimizeMoleculeConfs(
            mol, numThreads=1, maxIters=max_iterations, mmffVariant='MMFF94s')
    else:
        if not AllChem.UFFHasAllMoleculeParams(mol):
            raise RuntimeError('Neither MMFF94s nor UFF parameters are available.')
        force_field = 'UFF'
        optimization = AllChem.UFFOptimizeMoleculeConfs(mol, numThreads=1, maxIters=max_iterations)
    if len(optimization) != len(conformer_ids) or not all(np.isfinite(item[1]) for item in optimization):
        raise RuntimeError('Force-field optimization returned invalid energies.')
    best_position = min(range(len(optimization)), key=lambda index: optimization[index][1])
    best_id = conformer_ids[best_position]
    best_status, best_energy = optimization[best_position]
    selected = Chem.Mol(mol)
    selected.RemoveAllConformers()
    selected.AddConformer(Chem.Conformer(mol.GetConformer(best_id)), assignId=True)
    selected.SetProp('CanonicalSMILES', canonical)
    selected.SetProp('ConformerProtocol', PROTOCOL)
    selected.SetProp('ForceField', force_field)
    selected.SetProp('ForceFieldEnergy', f'{float(best_energy):.12f}')
    selected.SetProp('OptimizationConverged', str(bool(best_status == 0)))
    positions = selected.GetConformer().GetPositions()
    if not np.isfinite(positions).all() or positions.shape[1] != 3:
        raise RuntimeError('Optimized coordinates are not finite 3D coordinates.')
    metadata = {
        'canonical_smiles': canonical,
        'seed': seed,
        'force_field': force_field,
        'energy': float(best_energy),
        'converged': bool(best_status == 0),
        'n_conformers_generated': len(conformer_ids),
        'n_atoms_with_hydrogens': selected.GetNumAtoms(),
        'protocol': PROTOCOL,
    }
    return selected, metadata


def descriptors_for_molecule(mol, sl_values, max_nsc=500):
    if mol.GetNumConformers() != 1:
        raise ValueError('Expected exactly one selected optimized conformer.')
    weights = prepare_weights(mol)
    distances = Chem.rdmolops.Get3DDistanceMatrix(mol)
    return np.stack([opt3d_from_distance_matrix(distances, weights, sl, max_nsc) for sl in sl_values])
