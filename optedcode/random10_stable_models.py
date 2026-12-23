"""Random10-only numerical stabilization; leaves prior frozen model code unchanged."""
import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import HuberRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from model_zoo import build_regressor
from raw_model_data import RawAdaptiveSelector
from targeted_gap_data import TargetedConfigurableRegressor

HUBER_MAX_ITER = 20000


class StableTargetedConfigurableRegressor(TargetedConfigurableRegressor):
    """Cap PLS by training-matrix rank and allow difficult Huber fits to finish."""

    def fit(self, X, y):
        algorithm = self.config['algorithm']
        if algorithm == 'PLS':
            X = np.asarray(X, dtype=float)
            params = dict(self.config.get('params', {}))
            self.requested_n_components_ = int(params['n_components'])
            self.training_matrix_rank_ = int(np.linalg.matrix_rank(X))
            self.fitted_n_components_ = min(
                self.requested_n_components_, X.shape[1], len(y) - 1, self.training_matrix_rank_)
            if self.fitted_n_components_ < 1:
                raise ValueError('PLS requires a training feature matrix of rank at least one.')
            params['n_components'] = self.fitted_n_components_
            config = {'algorithm': 'PLS', 'params': params}
            self.estimator_ = build_regressor(config, self.random_state, X, y)
            self.estimator_.fit(X, y)
        elif algorithm == 'Huber':
            params = dict(self.config.get('params', {}))
            model = HuberRegressor(max_iter=HUBER_MAX_ITER, **params)
            self.estimator_ = TransformedTargetRegressor(regressor=model, transformer=StandardScaler())
            self.estimator_.fit(X, y)
        else:
            return super().fit(X, y)
        if not np.isfinite(self.predict(X)).all():
            raise FloatingPointError(f'{algorithm} produced nonfinite training predictions after stabilization.')
        return self


def make_stable_targeted_pipeline(feature_space, seed):
    return Pipeline([
        ('select', RawAdaptiveSelector(feature_space=feature_space, random_state=seed)),
        ('scale', StandardScaler()),
        ('model', StableTargetedConfigurableRegressor(
            config={'algorithm': 'Ridge', 'params': {'alpha': 100.0}}, random_state=seed)),
    ])
