"""Raw-SMILES modeling data and training-fold-only dynamic OPT3D selection."""
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import f_regression, mutual_info_regression
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import ParameterSampler
import warnings

from data_registry import ROOT
from model_zoo import ConfigurableRegressor, model_configurations
from generate_opt3d import SL_VALUES, MAX_NSC

NSC_VALUES = [20, 40, 60, 100, 200, 300, 380, 500]
STATIC_BLOCKS = ['RDKit', 'Morgan_r1', 'Morgan_r2', 'Morgan_r3']


def rdkit_descriptors(mol):
    values = []
    for name, function in Descriptors._descList:
        try:
            values.append(float(function(mol)))
        except Exception as exc:
            raise ValueError(f'RDKit descriptor {name} failed for {Chem.MolToSmiles(mol)}') from exc
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all():
        bad = [Descriptors._descList[index][0] for index in np.flatnonzero(~np.isfinite(values))]
        raise ValueError(f'Nonfinite RDKit descriptors: {bad}')
    return values


class RawFeatureSpace:
    """Lazily materialize static descriptors and one OPT3D sl/nsc configuration."""
    def __init__(self, target, generated_dir=None):
        self.target = target
        self.generated_dir = Path(generated_dir) if generated_dir else ROOT / 'optedcode' / 'generated' / 'opt3d'
        if not self.generated_dir.is_absolute():
            self.generated_dir = ROOT / self.generated_dir
        records = pd.read_csv(self.generated_dir / 'raw_record_map.csv')
        self.records = records[(records.target == target) & records.generation_success].reset_index(drop=True)
        if self.records.empty:
            raise ValueError(f'No successfully generated records for {target}')
        self.y = self.records.target_value.to_numpy(dtype=float)
        self.groups = self.records.canonical_smiles.astype(str).to_numpy()
        self.molecule_indices = self.records.molecule_index.to_numpy(dtype=int)
        self.opt3d = np.load(self.generated_dir / 'descriptors.npy', mmap_mode='r')
        if self.opt3d.ndim != 3 or self.opt3d.shape[1:] != (len(SL_VALUES), 8 * MAX_NSC):
            raise ValueError(f'Unexpected OPT3D array shape: {self.opt3d.shape}')
        self.static = {}
        self.static_names = {}
        self._build_static_features()

    def _build_static_features(self):
        unique = dict.fromkeys(self.groups)
        rdkit_values = {}
        morgan_values = {radius: {} for radius in [1, 2, 3]}
        generators = {radius: rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=1024)
                      for radius in [1, 2, 3]}
        for canonical in unique:
            mol = Chem.MolFromSmiles(canonical)
            if mol is None:
                raise ValueError(f'Invalid canonical SMILES: {canonical}')
            rdkit_values[canonical] = rdkit_descriptors(mol)
            for radius, generator in generators.items():
                fingerprint = generator.GetFingerprint(mol)
                array = np.zeros(1024, dtype=np.uint8)
                DataStructs.ConvertToNumpyArray(fingerprint, array)
                morgan_values[radius][canonical] = array
        self.static['RDKit'] = np.stack([rdkit_values[group] for group in self.groups]).astype(float)
        self.static_names['RDKit'] = [f'RDKit:{name}' for name, _ in Descriptors._descList]
        for radius in [1, 2, 3]:
            name = f'Morgan_r{radius}'
            self.static[name] = np.stack([morgan_values[radius][group] for group in self.groups]).astype(float)
            self.static_names[name] = [f'{name}:bit{index}' for index in range(1024)]

    def materialize(self, row_indices, blocks, sl=None, nsc=None):
        rows = np.asarray(row_indices, dtype=int).ravel()
        arrays = []
        for block in blocks:
            if block == 'OPT3D':
                if sl not in SL_VALUES or int(nsc) not in NSC_VALUES:
                    raise ValueError(f'Invalid OPT3D configuration: sl={sl}, nsc={nsc}')
                sl_index = SL_VALUES.index(float(sl))
                nsc = int(nsc)
                selected = np.asarray(self.opt3d[self.molecule_indices[rows], sl_index], dtype=float)
                selected = selected.reshape(len(rows), 8, MAX_NSC)[:, :, :nsc].reshape(len(rows), 8 * nsc)
                arrays.append(selected)
            elif block in STATIC_BLOCKS:
                arrays.append(self.static[block][rows])
            else:
                raise KeyError(block)
        return np.concatenate(arrays, axis=1)

    def feature_names(self, blocks, sl=None, nsc=None):
        names = []
        for block in blocks:
            if block == 'OPT3D':
                channels = ['unweighted', 'mass', 'vdw', 'polarizability',
                            'electronegativity', 'ionization', 'istat', 'covalent_radius']
                names.extend(f'OPT3D_sl{sl}_nsc{nsc}:{channel}:s{s}'
                             for channel in channels for s in range(int(nsc)))
            else:
                names.extend(self.static_names[block])
        return names


class RawAdaptiveSelector(BaseEstimator, TransformerMixin):
    """Select representations, OPT3D settings and features within each fit."""
    def __init__(self, feature_space, blocks=('RDKit',), sl=None, nsc=None,
                 method='f_regression', k=20, corr_threshold=0.90, random_state=20261204):
        self.feature_space = feature_space
        self.blocks = blocks
        self.sl = sl
        self.nsc = nsc
        self.method = method
        self.k = k
        self.corr_threshold = corr_threshold
        self.random_state = random_state

    def fit(self, X, y):
        Z = self.feature_space.materialize(X, self.blocks, self.sl, self.nsc)
        names = self.feature_space.feature_names(self.blocks, self.sl, self.nsc)
        y = np.asarray(y, dtype=float)
        nonconstant = np.flatnonzero(np.nanvar(Z, axis=0) > 1e-14)
        if not len(nonconstant):
            raise ValueError('All selected representation columns are constant.')
        Z = Z[:, nonconstant]
        center = Z.mean(axis=0)
        scale = Z.std(axis=0)
        scale[scale <= 1e-14] = 1.0
        Z = (Z - center) / scale
        if self.method == 'f_regression':
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                scores = np.nan_to_num(f_regression(Z, y)[0], nan=-np.inf, posinf=np.finfo(float).max)
        elif self.method == 'mutual_info':
            scores = mutual_info_regression(Z, y, random_state=self.random_state)
        elif self.method == 'extra_trees':
            selector = ExtraTreesRegressor(n_estimators=160, min_samples_leaf=2, max_features=0.7,
                                           random_state=self.random_state, n_jobs=2)
            selector.fit(Z, y)
            scores = selector.feature_importances_
        else:
            raise ValueError(self.method)
        scores = np.nan_to_num(scores, nan=-np.inf)
        order = np.argsort(-scores, kind='stable')
        k = min(max(int(self.k), 1), len(order))
        candidates = order[:min(len(order), 3 * k)]
        if self.corr_threshold >= 1.0:
            keep = candidates[:k].tolist()
        else:
            keep = []
            for feature in candidates:
                if not keep:
                    keep.append(int(feature))
                    continue
                centered = Z[:, feature] - Z[:, feature].mean()
                denominator = np.sqrt(np.dot(centered, centered))
                retain = True
                for retained in keep:
                    other = Z[:, retained] - Z[:, retained].mean()
                    den = denominator * np.sqrt(np.dot(other, other))
                    if den > 0 and abs(np.dot(centered, other) / den) > self.corr_threshold:
                        retain = False
                        break
                if retain:
                    keep.append(int(feature))
                if len(keep) >= k:
                    break
        self.selected_local_ = nonconstant[np.asarray(keep, dtype=int)]
        self.selected_features_ = [names[index] for index in self.selected_local_]
        return self

    def transform(self, X):
        Z = self.feature_space.materialize(X, self.blocks, self.sl, self.nsc)
        return Z[:, self.selected_local_]


def raw_search_space(n_iter=60, seed=20261204):
    """Return explicit, equally budgeted static/OPT3D candidates plus old anchors.

    A list of two large distributions would sample in proportion to grid size and
    almost completely starve the static baselines. Single-valued dictionaries make
    every predeclared candidate equally likely; n_iter == len(returned list) then
    evaluates all of them while retaining RandomizedSearchCV diagnostics.
    """
    common = {
        'select__method': ['f_regression', 'mutual_info', 'extra_trees'],
        'select__k': [5, 10, 20, 40, 80, 120],
        'select__corr_threshold': [0.80, 0.90, 0.95, 1.0],
        'model__config': model_configurations(),
    }
    static_choices = [('RDKit',)] + [(name,) for name in STATIC_BLOCKS[1:]]
    static_choices += [('RDKit', name) for name in STATIC_BLOCKS[1:]]
    opt_choices = [('OPT3D',), ('RDKit', 'OPT3D')]
    opt_choices += [(name, 'OPT3D') for name in STATIC_BLOCKS[1:]]
    opt_choices += [('RDKit', name, 'OPT3D') for name in STATIC_BLOCKS[1:]]
    static_space = {**common, 'select__blocks': static_choices, 'select__sl': [None], 'select__nsc': [None]}
    opt_space = {**common, 'select__blocks': opt_choices, 'select__sl': SL_VALUES, 'select__nsc': NSC_VALUES}
    xgb = next(config for config in model_configurations() if config['algorithm'] == 'XGBoost')

    def candidate(blocks, sl, nsc):
        return {'select__blocks': blocks, 'select__sl': sl, 'select__nsc': nsc,
                'select__method': 'f_regression', 'select__k': 20,
                'select__corr_threshold': 0.90, 'model__config': xgb}

    static_anchors = [candidate(blocks, None, None) for blocks in static_choices[:4]]
    opt_anchors = [candidate(('OPT3D',), sl, nsc) for sl, nsc in
                   [(0.10, 300), (1.00, 40), (0.02, 380), (0.10, 60)]]
    n_static = n_iter // 2
    n_opt = n_iter - n_static
    sampled = []
    for space, anchors, count, offset in [
            (static_space, static_anchors, n_static, 0), (opt_space, opt_anchors, n_opt, 1)]:
        selected = anchors[:count]
        if count > len(selected):
            selected += list(ParameterSampler(space, n_iter=count - len(selected),
                                              random_state=seed + offset))
        sampled.extend(selected)
    return [{key: [value] for key, value in params.items()} for params in sampled]


def make_raw_pipeline(feature_space, seed):
    return Pipeline([
        ('select', RawAdaptiveSelector(feature_space=feature_space, random_state=seed)),
        ('scale', StandardScaler()),
        ('model', ConfigurableRegressor(config={'algorithm': 'Ridge', 'params': {'alpha': 10.0}}, random_state=seed)),
    ])
