"""Training-fold-only representation/feature selection and regression models."""
import warnings
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin, RegressorMixin
from sklearn.feature_selection import f_regression, mutual_info_regression
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.svm import SVR
from sklearn.kernel_ridge import KernelRidge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.cross_decomposition import PLSRegression
from sklearn.compose import TransformedTargetRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import ParameterSampler
from xgboost import XGBRegressor


class AdaptiveSelector(BaseEstimator, TransformerMixin):
    """Select representation blocks and features using training data only.

    Original importance ordering in source files is never used. Model-based and
    mutual-information selection are recomputed independently in every fit.
    """
    def __init__(self, block_slices, blocks, method='f_regression', k=20,
                 corr_threshold=0.90, random_state=20261204):
        self.block_slices = block_slices
        self.blocks = blocks
        self.method = method
        self.k = k
        self.corr_threshold = corr_threshold
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        block_indices = np.concatenate([
            np.arange(self.block_slices[name][0], self.block_slices[name][1], dtype=int)
            for name in self.blocks
        ])
        Z = X[:, block_indices]
        nonconstant = np.flatnonzero(np.nanvar(Z, axis=0) > 1e-14)
        if not len(nonconstant):
            raise ValueError('All selected representation columns are constant.')
        Z = Z[:, nonconstant]
        # Training-fold scaling prevents float32 overflow in tree-based selectors
        # for large descriptors such as Ipc. Correlation, univariate association
        # and tree split ordering are preserved without consulting outer-test X.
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
            selector = ExtraTreesRegressor(
                n_estimators=160, min_samples_leaf=2, max_features=0.7,
                random_state=self.random_state, n_jobs=2,
            )
            selector.fit(Z, y)
            scores = selector.feature_importances_
        else:
            raise ValueError(self.method)
        scores = np.nan_to_num(scores, nan=-np.inf)
        order = np.argsort(-scores, kind='stable')
        k = min(max(int(self.k), 1), len(order))
        pool_size = min(len(order), max(3 * k, k))
        candidates = order[:pool_size]
        if self.corr_threshold >= 1.0:
            keep = candidates[:k].tolist()
        else:
            keep = []
            for feature in candidates:
                if not keep:
                    keep.append(feature)
                else:
                    z = Z[:, feature] - Z[:, feature].mean()
                    denominator = np.sqrt(np.dot(z, z))
                    keep_all = True
                    for retained in keep:
                        other = Z[:, retained] - Z[:, retained].mean()
                        den = denominator * np.sqrt(np.dot(other, other))
                        if den > 0 and abs(np.dot(z, other) / den) > self.corr_threshold:
                            keep_all = False
                            break
                    if keep_all:
                        keep.append(feature)
                if len(keep) >= k:
                    break
        self.selected_ = block_indices[nonconstant[np.asarray(keep, dtype=int)]]
        self.n_input_blocks_ = len(self.blocks)
        return self

    def transform(self, X):
        return np.asarray(X, dtype=float)[:, self.selected_]


class ConfigurableRegressor(BaseEstimator, RegressorMixin):
    """A cloneable estimator whose complete model configuration is one parameter."""
    def __init__(self, config, random_state=20261204):
        self.config = config
        self.random_state = random_state

    def fit(self, X, y):
        self.estimator_ = build_regressor(self.config, self.random_state, X, y)
        self.estimator_.fit(X, y)
        return self

    def predict(self, X):
        return np.asarray(self.estimator_.predict(X), dtype=float).ravel()


def build_regressor(config, seed, X, y):
    algorithm = config['algorithm']
    params = dict(config.get('params', {}))
    if algorithm == 'RF':
        model = RandomForestRegressor(random_state=seed, n_jobs=2, **params)
    elif algorithm == 'ExtraTrees':
        model = ExtraTreesRegressor(random_state=seed, n_jobs=2, **params)
    elif algorithm == 'XGBoost':
        model = XGBRegressor(
            objective='reg:squarederror', random_state=seed, n_jobs=2,
            verbosity=0, **params,
        )
    elif algorithm == 'GradientBoosting':
        model = GradientBoostingRegressor(random_state=seed, **params)
    elif algorithm == 'Ridge':
        model = Ridge(**params)
    elif algorithm == 'ElasticNet':
        model = ElasticNet(max_iter=20000, random_state=seed, **params)
    elif algorithm == 'SVR':
        model = SVR(**params)
    elif algorithm == 'KernelRidge':
        # KernelRidge has no built-in gamma='scale'; compute the standard
        # scikit-style scale from training-fold X only.
        if params.get('gamma') == 'scale':
            variance = float(np.var(X))
            params['gamma'] = 1.0 / (X.shape[1] * variance) if variance > 0 else 1.0 / X.shape[1]
        model = KernelRidge(**params)
    elif algorithm == 'KNN':
        params['n_neighbors'] = min(params['n_neighbors'], len(y))
        model = KNeighborsRegressor(**params)
    elif algorithm == 'PLS':
        params['n_components'] = min(params['n_components'], X.shape[1], len(y) - 1)
        model = PLSRegression(scale=False, **params)
    else:
        raise ValueError(algorithm)
    if algorithm in {'Ridge', 'ElasticNet', 'SVR', 'KernelRidge', 'KNN', 'PLS'}:
        model = TransformedTargetRegressor(regressor=model, transformer=StandardScaler())
    return model


def _configurations(algorithm, default, grid, samples, seed):
    configurations = [{'algorithm': algorithm, 'params': default}]
    if grid and samples:
        configurations.extend(
            {'algorithm': algorithm, 'params': params}
            for params in ParameterSampler(grid, n_iter=samples, random_state=seed)
        )
    return configurations


def model_configurations(seed=20261204):
    """Fixed, predeclared model search space; no outer result changes this list."""
    configurations = []
    configurations += _configurations('RF',
        dict(n_estimators=300, max_features=0.7, min_samples_leaf=2, max_depth=None),
        dict(n_estimators=[200, 400], max_features=[0.3, 0.6, 1.0],
             min_samples_leaf=[1, 2, 4], max_depth=[None, 6, 12]), 4, seed + 1)
    configurations += _configurations('ExtraTrees',
        dict(n_estimators=300, max_features=0.7, min_samples_leaf=2, max_depth=None),
        dict(n_estimators=[200, 400], max_features=[0.3, 0.6, 1.0],
             min_samples_leaf=[1, 2, 4], max_depth=[None, 6, 12]), 4, seed + 2)
    configurations += _configurations('XGBoost',
        dict(n_estimators=300, learning_rate=0.03, max_depth=3, min_child_weight=3,
             subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0, reg_alpha=0.0),
        dict(n_estimators=[150, 300, 500], learning_rate=[0.02, 0.05, 0.1],
             max_depth=[2, 3, 4], min_child_weight=[1, 3, 6], subsample=[0.7, 0.9],
             colsample_bytree=[0.6, 0.8, 1.0], reg_lambda=[1.0, 5.0, 15.0],
             reg_alpha=[0.0, 0.1, 1.0]), 6, seed + 3)
    configurations += _configurations('GradientBoosting',
        dict(n_estimators=200, learning_rate=0.03, max_depth=2, min_samples_leaf=3,
             subsample=0.8, loss='huber'),
        dict(n_estimators=[100, 200, 400], learning_rate=[0.02, 0.05, 0.1],
             max_depth=[1, 2, 3], min_samples_leaf=[2, 4, 7], subsample=[0.7, 1.0],
             loss=['squared_error', 'huber']), 4, seed + 4)
    configurations += _configurations('SVR',
        dict(C=10.0, epsilon=0.05, gamma='scale'),
        dict(C=[1.0, 10.0, 100.0], epsilon=[0.01, 0.05, 0.1, 0.2],
             gamma=['scale', 0.005, 0.01, 0.03, 0.1]), 5, seed + 5)
    configurations += _configurations('Ridge', dict(alpha=10.0),
        dict(alpha=[0.1, 1.0, 10.0, 100.0, 1000.0]), 4, seed + 6)
    configurations += _configurations('ElasticNet',
        dict(alpha=0.01, l1_ratio=0.5),
        dict(alpha=[0.001, 0.01, 0.1, 1.0], l1_ratio=[0.1, 0.5, 0.9]), 4, seed + 7)
    configurations += _configurations('KernelRidge',
        dict(alpha=0.1, kernel='rbf', gamma='scale'),
        dict(alpha=[0.01, 0.1, 1.0, 10.0], kernel=['rbf'],
             gamma=['scale', 0.005, 0.01, 0.03, 0.1]), 5, seed + 8)
    configurations += _configurations('KNN',
        dict(n_neighbors=7, weights='distance', p=2),
        dict(n_neighbors=[3, 5, 10, 15], weights=['uniform', 'distance'], p=[1, 2]), 4, seed + 9)
    configurations += [
        {'algorithm': 'PLS', 'params': {'n_components': components}}
        for components in [2, 3, 5, 8, 12]
    ]
    return configurations


def block_choices(matrices):
    """Predeclared single- and multi-representation candidates."""
    names = [matrix.name for matrix in matrices]
    by_family = {}
    for matrix in matrices:
        by_family.setdefault(matrix.family, []).append(matrix.name)
    choices = [(name,) for name in names]
    rdkit = by_family['RDKit'][0]
    morgan = by_family['Morgan']
    opt3d = by_family['OPT3D']
    for morgan_name in morgan:
        choices.append((rdkit, morgan_name))
        for opt_name in opt3d:
            choices.extend([(morgan_name, opt_name), (rdkit, morgan_name, opt_name)])
    for opt_name in opt3d:
        choices.append((rdkit, opt_name))
    # Stable deduplication.
    return list(dict.fromkeys(choices))


def make_pipeline(block_slices, seed):
    return Pipeline([
        ('select', AdaptiveSelector(block_slices=block_slices, blocks=(), random_state=seed)),
        ('scale', StandardScaler()),
        ('model', ConfigurableRegressor(config={'algorithm': 'Ridge', 'params': {'alpha': 10.0}}, random_state=seed)),
    ])


def search_space(matrices):
    return {
        'select__blocks': block_choices(matrices),
        'select__method': ['f_regression', 'mutual_info', 'extra_trees'],
        'select__k': [5, 10, 20, 40, 80, 120],
        'select__corr_threshold': [0.80, 0.90, 0.95, 1.0],
        'model__config': model_configurations(),
    }
