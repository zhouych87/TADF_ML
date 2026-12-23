"""Post-hoc evaluation of one fixed wlem ExtraTrees configuration on all splits."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

from data_registry import ROOT
from optimize import metrics
from optimize_random10 import SEED, GENERATED, random_train_test_splits
from raw_model_data import RawFeatureSpace, make_raw_pipeline

RESULT = ROOT / 'optedcode' / 'results' / 'random10_final'
PARAMS = {
    'select__blocks': ('RDKit',), 'select__sl': None, 'select__nsc': None,
    'select__method': 'f_regression', 'select__k': 80, 'select__corr_threshold': 0.95,
    'model__config': {'algorithm': 'ExtraTrees', 'params': {
        'n_estimators': 300, 'max_features': 0.7, 'min_samples_leaf': 2, 'max_depth': None}},
}


def main():
    space = RawFeatureSpace('emission', generated_dir=GENERATED)
    rows = np.arange(len(space.y))
    saved_components = pd.read_csv(RESULT / 'component_outer_predictions.csv')
    output_rows = []
    for split_id, (train, test) in enumerate(random_train_test_splits(space)):
        pipeline = make_raw_pipeline(space, SEED + split_id).set_params(**PARAMS)
        pipeline.fit(rows[train], space.y[train])
        train_prediction = pipeline.predict(rows[train])
        test_prediction = pipeline.predict(rows[test])
        if split_id == 7:
            saved = saved_components[(saved_components.target == 'emission') &
                                     (saved_components.split == 7) &
                                     (saved_components.component == 1)].sort_values('row_index')
            np.testing.assert_array_equal(saved.row_index.to_numpy(), test)
            np.testing.assert_allclose(saved.predicted.to_numpy(), test_prediction, rtol=1e-9, atol=1e-10)
        output_rows.append({
            'split': split_id + 1,
            'selected_descriptor_count': len(pipeline.named_steps['select'].selected_features_),
            'train_R2': r2_score(space.y[train], train_prediction),
            **{f'train_{key.upper()}': value for key, value in
               metrics(space.y[train], train_prediction).items() if key in {'mae', 'rmse'}},
            **{f'test_{key.upper()}': value for key, value in metrics(space.y[test], test_prediction).items()},
        })
    frame = pd.DataFrame(output_rows)
    frame.to_csv(RESULT / 'fixed_extratrees_wlem_10splits.csv', index=False)
    print(frame.to_string(index=False))
    print('\nMean ± SD across 10 splits:')
    for column in ['train_R2', 'train_MAE', 'train_RMSE', 'test_R2', 'test_MAE', 'test_RMSE']:
        print(f'{column}: {frame[column].mean():.6f} ± {frame[column].std(ddof=1):.6f}')
    print('\nExact reproduction of original split 8 component: passed')


if __name__ == '__main__':
    main()
