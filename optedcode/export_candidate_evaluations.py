"""Export compact inner-CV evaluation tables for coarse and fine grid candidates."""
from pathlib import Path

import pandas as pd

from data_registry import ROOT

DIRECTORIES = [
    ROOT / 'optedcode' / 'results' / 'wlem_extratrees_grid_coarse',
    ROOT / 'optedcode' / 'results' / 'wlem_extratrees_grid_fine',
]

for directory in DIRECTORIES:
    source = directory / 'inner_candidate_scores.csv'
    data = pd.read_csv(source)
    evaluation = data[['candidate', 'split', 'inner_mse', 'inner_mae', 'inner_r2']].rename(
        columns={'inner_mse': 'MSE', 'inner_mae': 'MAE', 'inner_r2': 'R2'})
    output = directory / 'candidate_evaluation.csv'
    evaluation.to_csv(output, index=False)
    assert len(evaluation) == len(data)
    assert evaluation[['MSE', 'MAE', 'R2']].notna().all().all()
    print(f'{output}: {len(evaluation)} rows')
