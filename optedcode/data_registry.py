"""Input registry for leakage-controlled TADF model optimization.

Only matrices actually present in the supplied archive are listed. Alternative
RDKit/Morgan files are audited and deduplicated automatically. OPT3D sL/nsc can
only be compared where a precomputed matrix exists; this module does not invent
coordinates or descriptor-generation settings.
"""
from pathlib import Path
from dataclasses import dataclass
import hashlib
import pickle
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

REGISTRY = {
    'emission': [
        dict(name='RDKit_rf_order', family='RDKit', path='data/datafigs/fig2e/em_rdkit_cleaned_processed_sorted.pkl'),
        dict(name='RDKit_xgb_order', family='RDKit', path='data/datafigs/fig2f/em_rdkit_cleaned_processed_sorted.pkl'),
        dict(name='Morgan_r2', family='Morgan', radius=2, path='data/datafigs/fig2c/em_512m2_cleaned_sorted.csv'),
        dict(name='Morgan_r3', family='Morgan', radius=3, path='data/datafigs/fig2d/em_512m3_cleaned_sorted.pkl'),
        dict(name='OPT3D_sl0.1_nsc300', family='OPT3D', sl=0.1, nsc=300, path='data/datafigs/fig2a/opt3d_sl0.1_nsc300_sorted.pkl'),
        dict(name='OPT3D_sl1.0_nsc40', family='OPT3D', sl=1.0, nsc=40, path='data/datafigs/fig2b/opt3d_sl1.0_nsc40_xgb_sorted.pkl'),
    ],
    'gap': [
        dict(name='RDKit_rf_order', family='RDKit', path='data/fig3e/Est_rdkit_cleaned_sorted.pkl'),
        dict(name='RDKit_xgb_order', family='RDKit', path='data/fig3f/Est_rdkit_cleaned_sorted.pkl'),
        dict(name='Morgan_r1_rf_order', family='Morgan', radius=1, path='data/fig3c/Est_1024m1_cleaned_sorted.pkl'),
        dict(name='Morgan_r1_xgb_order', family='Morgan', radius=1, path='data/fig3d/Est_1024m1_cleaned_sorted.pkl'),
        dict(name='OPT3D_sl0.02_nsc380', family='OPT3D', sl=0.02, nsc=380, path='data/fig3a/opt3d_sl0.02_nsc380_rf_sorted.pkl'),
        dict(name='OPT3D_sl0.1_nsc60', family='OPT3D', sl=0.1, nsc=60, path='data/fig3b/opt3d_sl0.1_nsc60_xgb_sorted.pkl'),
    ],
}


@dataclass
class Matrix:
    name: str
    family: str
    X: np.ndarray
    y: np.ndarray
    feature_names: list
    source: str
    sha256: str
    metadata: dict


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_matrix(spec):
    path = ROOT / spec['path']
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.suffix == '.csv':
        obj = pd.read_csv(path)
    else:
        with path.open('rb') as stream:
            obj = pickle.load(stream)
    if isinstance(obj, dict):
        X, y, names = obj['X'], obj['y'], obj['feature_names']
    elif isinstance(obj, pd.DataFrame):
        X, y, names = obj.iloc[:, :-1].to_numpy(), obj.iloc[:, -1].to_numpy(), obj.columns[:-1].tolist()
    else:
        raise TypeError(f'Unsupported matrix object in {path}: {type(obj)}')
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    names = [str(name) for name in names]
    if X.ndim != 2 or len(y) != len(X) or X.shape[1] != len(names):
        raise ValueError(f'Invalid matrix dimensions in {path}')
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError(f'Nonfinite values require documented source-level cleaning: {path}')
    metadata = {key: value for key, value in spec.items() if key not in {'name', 'family', 'path'}}
    return Matrix(spec['name'], spec['family'], X, y, names, spec['path'], file_hash(path), metadata)


def matrix_signature(matrix):
    """Hash values after feature-name sorting; tolerate column reordering."""
    order = np.argsort(np.asarray(matrix.feature_names), kind='stable')
    digest = hashlib.sha256()
    for name in np.asarray(matrix.feature_names)[order]:
        digest.update(name.encode('utf-8') + b'\0')
    digest.update(np.ascontiguousarray(matrix.X[:, order], dtype=np.float64).tobytes())
    return digest.hexdigest()


def load_target(target):
    """Load all distinct candidates; assert identical target order across files."""
    matrices = [read_matrix(spec) for spec in REGISTRY[target]]
    reference_y = matrices[0].y
    for matrix in matrices[1:]:
        if not np.array_equal(matrix.y, reference_y):
            raise ValueError(f'Target values or row order differ: {matrix.name}')
    unique = []
    duplicates = []
    signatures = {}
    for matrix in matrices:
        signature = matrix_signature(matrix)
        if signature in signatures:
            duplicates.append({'kept': signatures[signature], 'duplicate': matrix.name, 'source': matrix.source})
        else:
            signatures[signature] = matrix.name
            unique.append(matrix)
    return unique, reference_y, duplicates


def combine_blocks(matrices, names):
    """Concatenate selected blocks without using their original importance order."""
    selected = [matrix for matrix in matrices if matrix.name in names]
    if len(selected) != len(names) or set(selected[i].name for i in range(len(selected))) != set(names):
        raise KeyError(f'Unknown matrix block: {names}')
    arrays = []
    features = []
    slices = {}
    start = 0
    for matrix in selected:
        arrays.append(matrix.X)
        features.extend(f'{matrix.name}[{i}]:{name}' for i, name in enumerate(matrix.feature_names))
        stop = start + matrix.X.shape[1]
        slices[matrix.name] = (start, stop)
        start = stop
    return np.concatenate(arrays, axis=1), features, slices
