"""Frozen second-round representations and regularized models for delta_EST."""
import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import HuberRegressor
from sklearn.model_selection import ParameterSampler
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from model_zoo import build_regressor
from raw_model_data import RawFeatureSpace, RawAdaptiveSelector, NSC_VALUES
from generate_opt3d import SL_VALUES, MAX_NSC

NEW_BLOCKS = ['MACCS', 'RDKitPath', 'AtomPair', 'Torsion', 'Composition']
STATIC_BLOCKS = ['RDKit', 'Morgan_r1', 'Morgan_r2', 'Morgan_r3'] + NEW_BLOCKS


def bit_array(fp, size):
    array = np.zeros(size, dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(fp, array)
    return array


def composition(mol):
    elements = ['B', 'C', 'N', 'O', 'F', 'P', 'S', 'Cl', 'Br', 'I', 'Si', 'Se']
    counts = [sum(atom.GetSymbol() == element for atom in mol.GetAtoms()) for element in elements]
    heavy = mol.GetNumHeavyAtoms()
    aromatic = sum(atom.GetIsAromatic() for atom in mol.GetAtoms())
    fragments = Chem.GetMolFrags(mol)
    largest = max((len(fragment) for fragment in fragments), default=0)
    values = counts + [
        heavy, aromatic, aromatic / heavy if heavy else 0.0,
        mol.GetNumBonds(), len(Chem.GetSSSR(mol)),
        sum(atom.GetFormalCharge() for atom in mol.GetAtoms()),
        len(fragments), largest / heavy if heavy else 0.0,
        sum(atom.GetHybridization().name == 'SP2' for atom in mol.GetAtoms()),
        sum(atom.GetTotalNumHs(includeNeighbors=True) for atom in mol.GetAtoms()),
    ]
    return np.asarray(values, dtype=float)


COMPOSITION_NAMES = [f'count_{element}' for element in ['B', 'C', 'N', 'O', 'F', 'P', 'S', 'Cl', 'Br', 'I', 'Si', 'Se']] + [
    'heavy_atoms', 'aromatic_atoms', 'aromatic_fraction', 'bond_count', 'ring_count',
    'formal_charge', 'fragment_count', 'largest_fragment_fraction', 'sp2_atoms', 'total_attached_hydrogens']


class TargetedFeatureSpace(RawFeatureSpace):
    """Add target-independent 2D representations to the existing RDKit/OPT3D space."""
    def _build_static_features(self):
        super()._build_static_features()
        unique = list(dict.fromkeys(self.groups))
        generators = {
            'AtomPair': rdFingerprintGenerator.GetAtomPairGenerator(fpSize=1024),
            'Torsion': rdFingerprintGenerator.GetTopologicalTorsionGenerator(fpSize=1024),
        }
        values = {name: {} for name in NEW_BLOCKS}
        for can in unique:
            mol = Chem.MolFromSmiles(can)
            if mol is None:
                raise ValueError(can)
            values['MACCS'][can] = bit_array(MACCSkeys.GenMACCSKeys(mol), 167)
            values['RDKitPath'][can] = bit_array(Chem.RDKFingerprint(mol, maxPath=7, fpSize=1024), 1024)
            for name in ['AtomPair', 'Torsion']:
                values[name][can] = bit_array(generators[name].GetFingerprint(mol), 1024)
            values['Composition'][can] = composition(mol)
        for name in NEW_BLOCKS:
            self.static[name] = np.stack([values[name][group] for group in self.groups]).astype(float)
        self.static_names['MACCS'] = [f'MACCS:bit{index}' for index in range(167)]
        for name in ['RDKitPath', 'AtomPair', 'Torsion']:
            self.static_names[name] = [f'{name}:bit{index}' for index in range(1024)]
        self.static_names['Composition'] = [f'Composition:{name}' for name in COMPOSITION_NAMES]

    def materialize(self, row_indices, blocks, sl=None, nsc=None):
        rows = np.asarray(row_indices, dtype=int).ravel()
        arrays = []
        for block in blocks:
            if block == 'OPT3D':
                if sl not in SL_VALUES or int(nsc) not in NSC_VALUES:
                    raise ValueError(f'Invalid OPT3D configuration: sl={sl}, nsc={nsc}')
                sl_index = SL_VALUES.index(float(sl))
                selected = np.asarray(self.opt3d[self.molecule_indices[rows], sl_index], dtype=float)
                selected = selected.reshape(len(rows), 8, MAX_NSC)[:, :, :int(nsc)]
                arrays.append(selected.reshape(len(rows), 8 * int(nsc)))
            elif block in self.static:
                arrays.append(self.static[block][rows])
            else:
                raise KeyError(block)
        return np.concatenate(arrays, axis=1)


class TargetedConfigurableRegressor(BaseEstimator, RegressorMixin):
    def __init__(self, config, random_state=20261205):
        self.config = config
        self.random_state = random_state

    def fit(self, X, y):
        algorithm = self.config['algorithm']
        params = dict(self.config.get('params', {}))
        if algorithm in {'DummyMean', 'DummyMedian'}:
            self.estimator_ = DummyRegressor(strategy='mean' if algorithm == 'DummyMean' else 'median')
        elif algorithm == 'Huber':
            model = HuberRegressor(max_iter=3000, **params)
            self.estimator_ = TransformedTargetRegressor(regressor=model, transformer=StandardScaler())
        else:
            self.estimator_ = build_regressor(self.config, self.random_state, X, y)
        self.estimator_.fit(X, y)
        return self

    def predict(self, X):
        return np.asarray(self.estimator_.predict(X), dtype=float).ravel()


def targeted_model_configurations():
    """Frozen before fresh outer repeats: regularization, robust losses and baselines."""
    from model_zoo import model_configurations
    keep = {'SVR', 'Ridge', 'ElasticNet', 'KernelRidge', 'KNN', 'PLS', 'GradientBoosting'}
    configurations = [config for config in model_configurations(seed=20261205)
                      if config['algorithm'] in keep]
    configurations += [
        {'algorithm': 'RF', 'params': dict(n_estimators=400, max_features=0.5,
                                           min_samples_leaf=leaf, max_depth=depth)}
        for leaf, depth in [(3, None), (5, 10), (8, 6)]
    ]
    configurations += [
        {'algorithm': 'ExtraTrees', 'params': dict(n_estimators=400, max_features=0.5,
                                                   min_samples_leaf=leaf, max_depth=depth)}
        for leaf, depth in [(3, None), (5, 10), (8, 6)]
    ]
    configurations += [
        {'algorithm': 'XGBoost', 'params': dict(n_estimators=300, learning_rate=0.03,
                                                max_depth=depth, min_child_weight=child,
                                                subsample=0.8, colsample_bytree=0.8,
                                                reg_lambda=regularization, reg_alpha=0.1)}
        for depth, child, regularization in [(1, 5, 15.0), (2, 5, 15.0), (2, 10, 30.0), (1, 10, 30.0)]
    ]
    configurations += [
        {'algorithm': 'Huber', 'params': params}
        for params in [dict(epsilon=1.1, alpha=0.001), dict(epsilon=1.35, alpha=0.01),
                       dict(epsilon=1.5, alpha=0.1), dict(epsilon=2.0, alpha=0.1)]
    ]
    configurations += [{'algorithm': 'DummyMean', 'params': {}},
                       {'algorithm': 'DummyMedian', 'params': {}}]
    return configurations


def targeted_search_space(n_iter=80, seed=20261205):
    common = {
        'select__method': ['f_regression', 'mutual_info', 'extra_trees'],
        'select__k': [3, 5, 10, 20, 40, 80],
        'select__corr_threshold': [0.80, 0.90, 0.95, 1.0],
        'model__config': targeted_model_configurations(),
    }
    static_choices = [(name,) for name in STATIC_BLOCKS]
    static_choices += [('RDKit', name) for name in STATIC_BLOCKS[1:]]
    static_choices += [('Morgan_r2', name) for name in NEW_BLOCKS]
    opt_choices = [('OPT3D',), ('RDKit', 'OPT3D'), ('Morgan_r2', 'OPT3D')]
    opt_choices += [(name, 'OPT3D') for name in NEW_BLOCKS]
    opt_choices += [('RDKit', name, 'OPT3D') for name in ['Morgan_r2', 'MACCS', 'AtomPair', 'Composition']]
    static_space = {**common, 'select__blocks': static_choices, 'select__sl': [None], 'select__nsc': [None]}
    opt_space = {**common, 'select__blocks': opt_choices, 'select__sl': SL_VALUES, 'select__nsc': NSC_VALUES}

    def candidate(blocks, sl, nsc, algorithm, params, k=20, method='f_regression'):
        return {'select__blocks': blocks, 'select__sl': sl, 'select__nsc': nsc,
                'select__method': method, 'select__k': k, 'select__corr_threshold': 0.90,
                'model__config': {'algorithm': algorithm, 'params': params}}

    static_anchors = [
        candidate(('RDKit',), None, None, 'Ridge', {'alpha': 100.0}, k=20),
        candidate(('Morgan_r2',), None, None, 'KernelRidge', {'alpha': 1.0, 'kernel': 'rbf', 'gamma': 'scale'}, k=40),
        candidate(('MACCS',), None, None, 'ExtraTrees', dict(n_estimators=400, max_features=0.5,
                                                             min_samples_leaf=5, max_depth=10), k=40),
        candidate(('AtomPair',), None, None, 'SVR', {'C': 10.0, 'epsilon': 0.05, 'gamma': 'scale'}, k=40),
        candidate(('RDKitPath',), None, None, 'KernelRidge', {'alpha': 1.0, 'kernel': 'rbf', 'gamma': 'scale'}, k=40),
        candidate(('Composition',), None, None, 'Ridge', {'alpha': 100.0}, k=10),
        candidate(('RDKit',), None, None, 'DummyMean', {}, k=5),
    ]
    opt_anchors = [
        candidate(('RDKit', 'OPT3D'), sl, nsc, 'XGBoost',
                  dict(n_estimators=300, learning_rate=0.03, max_depth=2, min_child_weight=5,
                       subsample=0.8, colsample_bytree=0.8, reg_lambda=15.0, reg_alpha=0.1), k=20)
        for sl, nsc in [(0.02, 380), (0.05, 100), (0.10, 60), (0.15, 380), (0.30, 40), (0.50, 500), (1.00, 40)]
    ]
    n_static = n_iter // 2
    n_opt = n_iter - n_static
    sampled = []
    for space, anchors, count, offset in [(static_space, static_anchors, n_static, 0),
                                          (opt_space, opt_anchors, n_opt, 1)]:
        selected = anchors[:count]
        if count > len(selected):
            selected += list(ParameterSampler(space, n_iter=count - len(selected), random_state=seed + offset))
        sampled.extend(selected)
    return [{key: [value] for key, value in params.items()} for params in sampled]


def make_targeted_pipeline(feature_space, seed):
    return Pipeline([
        ('select', RawAdaptiveSelector(feature_space=feature_space, random_state=seed)),
        ('scale', StandardScaler()),
        ('model', TargetedConfigurableRegressor(config={'algorithm': 'Ridge', 'params': {'alpha': 100.0}},
                                                random_state=seed)),
    ])
