"""Leave-one-out XGBoost HPO on delta_EST: per-sample val-R2 selection.

For each of the 184 samples: hold it out as the test case, split the other 183
into ~9:1 train/val (deterministic seeded ShuffleSplit), select hyperparameters by
maximum val R2 over the candidate pool, refit the winner on train+val, and predict
the held-out sample. Test labels never enter training or selection. Global
metrics are computed only after all 184 predictions exist. The pooled fixed
configuration is evaluated in parallel as a selection-noise comparison arm.
"""
from pathlib import Path
import argparse
import hashlib
import json
import platform
import sys
import time

import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.model_selection import ShuffleSplit

from data_registry import ROOT
from optimize import json_default, metrics
from optimize_random10 import SEED, GENERATED
from raw_model_data import RawFeatureSpace, make_raw_pipeline
from optimize_gap_xgboost_inner_r2 import N_CANDIDATES, sampled_candidates, canonical

VAL_SIZE = 19  # ~9:1 of 183: train 164 + val 19
INNER_RESULT_DIR = 'optedcode/results/gap_xgboost_inner_r2'
FIXED_RESULT_DIR = 'optedcode/results/gap_xgboost_fixed_inner_r2'
CODE_NAMES = [
    'optimize.py', 'optimize_random10.py', 'optimize_gap_xgboost_inner_r2.py',
    'optimize_gap_xgboost_loo_val_r2.py', 'optimize_gap_xgboost_fixed_inner_r2.py',
    'raw_model_data.py', 'model_zoo.py', 'random10_stable_models.py',
    'generate_opt3d.py', 'opt3d_core.py',
]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fixed_params():
    pooled = pd.read_csv(ROOT / FIXED_RESULT_DIR / 'pooled_inner_candidate_ranking.csv')
    return json.loads(pooled.params_json.iloc[0])


def run(args):
    output = Path(args.output)
    if not output.is_absolute():
        output = ROOT / output
    output.mkdir(parents=True, exist_ok=True)
    if (list(output.glob('*.csv')) + list(output.glob('*.jsonl'))) and not args.overwrite:
        raise FileExistsError(f'Output contains results: {output}')
    generation = json.loads((GENERATED / 'generation_manifest.json').read_text(encoding='utf-8'))
    assert generation['completed'] and generation['target_records']['gap'] == 184
    assert generation['source_hashes']['data/EST_clean.csv'] == sha256(ROOT / 'data' / 'EST_clean.csv')
    space = RawFeatureSpace('gap', generated_dir=GENERATED)
    rows = np.arange(len(space.y))
    assert len(rows) == len(set(space.groups)) == 184
    candidates = sampled_candidates(N_CANDIDATES, SEED + 70003)
    fixed = fixed_params()
    manifest = {
        'stage': 'xgboost_loo_val_r2', 'seed': SEED, 'target': 'gap', 'records': 184,
        'unique_molecules': 184, 'model_family': 'XGBoost',
        'representation': 'RDKit 2D descriptors from canonical SMILES',
        'source_file': 'data/EST_clean.csv', 'source_sha256': sha256(ROOT / 'data' / 'EST_clean.csv'),
        'protocol': ('LOO: for each sample, hold it out as test; remaining 183 split ~9:1 '
                     '(164 train / 19 val, seeded ShuffleSplit); hyperparameters selected by '
                     'maximum val R2; winner refit on train+val to predict the held-out sample; '
                     'global metrics computed only after all 184 predictions.'),
        'val_split': {'test_size': VAL_SIZE, 'train_size': 183 - VAL_SIZE,
                      'splitter': 'ShuffleSplit(n_splits=1, test_size=19, '
                                 'random_state=SEED+sample_index)'},
        'test_fold_role': 'held-out sample never used for training or selection',
        'candidate_count': N_CANDIDATES, 'fixed_comparison_arm': True,
        'smoke_test': args.smoke, 'max_samples': args.max_samples,
        'partial_evaluation': args.smoke or args.max_samples is not None, 'completed': False,
        'python': sys.version, 'platform': platform.platform(), 'hostname': platform.node(),
        'numpy': np.__version__, 'pandas': pd.__version__, 'scikit_learn': sklearn.__version__,
        'xgboost': xgboost.__version__, 'generation_manifest': generation,
        'code_hashes': {name: sha256(ROOT / 'optedcode' / name) for name in CODE_NAMES},
        'unbiased_estimate': ('HPO selects on val folds only; the held-out sample is predicted '
                              'once by a model refit on train+val after selection.'),
    }
    (output / 'run_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    prediction_rows, candidate_rows, split_rows = [], [], []
    max_sample = args.max_samples if args.max_samples is not None else 184
    for sample_index in range(max_sample):
        started = time.time()
        test_index = sample_index
        others = np.asarray([index for index in rows if index != test_index], dtype=int)
        splitter = ShuffleSplit(n_splits=1, test_size=VAL_SIZE, random_state=SEED + sample_index)
        train_ids, val_ids = next(iter(splitter.split(others)))
        train_rows, val_rows = others[train_ids], others[val_ids]
        assert not np.isin(train_rows, [test_index]).any() and not np.isin(val_rows, [test_index]).any()
        y_train, y_val = space.y[train_rows], space.y[val_rows]
        records = []
        for candidate_id, params in enumerate(candidates):
            pipeline = make_raw_pipeline(space, SEED + sample_index).set_params(**params)
            pipeline.fit(train_rows, y_train)
            val_prediction = pipeline.predict(val_rows)
            val_metric = metrics(y_val, val_prediction)
            records.append({
                'sample': sample_index, 'candidate': candidate_id,
                'val_R2': val_metric['r2'], 'val_MAE': val_metric['mae'],
                'val_RMSE': val_metric['rmse'], 'params_json': canonical(params),
            })
        best_id = int(np.argmax([record['val_R2'] for record in records]))
        best_params = candidates[best_id]
        chosen = make_raw_pipeline(space, SEED + sample_index).set_params(**best_params)
        chosen.fit(np.concatenate([train_rows, val_rows]),
                   np.concatenate([y_train, y_val]))
        test_prediction = chosen.predict(np.asarray([test_index]))
        fixed_pipeline = make_raw_pipeline(space, SEED + sample_index).set_params(**fixed)
        fixed_pipeline.fit(np.concatenate([train_rows, val_rows]),
                           np.concatenate([y_train, y_val]))
        fixed_prediction = fixed_pipeline.predict(np.asarray([test_index]))
        prediction_rows.append({
            'sample': sample_index, 'canonical_smiles': space.groups[test_index],
            'observed': float(space.y[test_index]),
            'loo_hpo_predicted': float(test_prediction[0]),
            'fixed_predicted': float(fixed_prediction[0]),
            'chosen_candidate': best_id, 'val_R2': records[best_id]['val_R2'],
        })
        candidate_rows.extend(records)
        split_rows.append({'sample': sample_index, 'test_index': int(test_index),
                           'train_indices': ','.join(map(str, train_rows)),
                           'val_indices': ','.join(map(str, val_rows))})
        save_state(output, prediction_rows, candidate_rows, split_rows)
        print(f"GAP_XGB_LOO sample={sample_index + 1}/{max_sample} "
              f"val_R2={records[best_id]['val_R2']:.4f} "
              f"observed={space.y[test_index]:.4f} "
              f"loo_hpo_pred={test_prediction[0]:.4f} "
              f"fixed_pred={fixed_prediction[0]:.4f} "
              f"time={time.time() - started:.1f}s", flush=True)
    manifest['completed'] = True
    (output / 'run_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(f'Completed: {output}', flush=True)


def save_state(output, prediction_rows, candidate_rows, split_rows):
    pd.DataFrame(prediction_rows).to_csv(output / 'loo_predictions.csv', index=False)
    pd.DataFrame(candidate_rows).to_csv(output / 'loo_candidate_scores.csv', index=False)
    pd.DataFrame(split_rows).to_csv(output / 'loo_val_splits.csv', index=False)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--max-samples', type=int, default=None)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--output', default='optedcode/results/gap_xgboost_loo_val_r2')
    parser.add_argument('--overwrite', action='store_true')
    return parser.parse_args()


if __name__ == '__main__':
    run(parse_args())