"""Standard LOO-CV XGBoost HPO on delta_EST: select by leave-one-out CV R2.

For each candidate: fit 184 leave-one-out models (train on 183, predict the held-out
sample), pool the 184 predictions into a global LOO R2. Candidates are ranked by this
LOO-CV R2 and the argmax is reported.

WARNING: the LOO-CV estimate is used BOTH for hyperparameter selection and as the
reported performance. This is the classic textbook workflow but carries selection
bias (winner's-curse optimism), comparable in spirit to the outer-R2 oracle runs.
It is not an unbiased performance estimate.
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

from data_registry import ROOT
from optimize import json_default, metrics
from optimize_random10 import SEED, GENERATED
from raw_model_data import RawFeatureSpace, make_raw_pipeline
from optimize_gap_xgboost_inner_r2 import N_CANDIDATES, sampled_candidates, canonical
from optimize_gap_xgboost_loo_val_r2 import fixed_params

FIXED_CANDIDATE_ID = -1
CODE_NAMES = [
    'optimize.py', 'optimize_random10.py', 'optimize_gap_xgboost_inner_r2.py',
    'optimize_gap_xgboost_loo_val_r2.py', 'optimize_gap_xgboost_loo_cv_r2.py',
    'optimize_gap_xgboost_fixed_inner_r2.py',
    'raw_model_data.py', 'model_zoo.py', 'random10_stable_models.py',
    'generate_opt3d.py', 'opt3d_core.py',
]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(args):
    output = Path(args.output)
    if not output.is_absolute():
        output = ROOT / output
    output.mkdir(parents=True, exist_ok=True)
    has_results = (output / 'candidate_loo_scores.csv').exists()
    start_candidate = 0
    scores = []
    if has_results and args.resume:
        scores = pd.read_csv(output / 'candidate_loo_scores.csv').to_dict('records')
        start_candidate = len(scores)
        print(f'Resuming from candidate {start_candidate}', flush=True)
    elif has_results and not args.overwrite:
        raise FileExistsError(f'Output contains results: {output}')
    generation = json.loads((GENERATED / 'generation_manifest.json').read_text(encoding='utf-8'))
    assert generation['completed'] and generation['target_records']['gap'] == 184
    assert generation['source_hashes']['data/EST_clean.csv'] == sha256(ROOT / 'data' / 'EST_clean.csv')
    space = RawFeatureSpace('gap', generated_dir=GENERATED)
    rows = np.arange(len(space.y))
    assert len(rows) == len(set(space.groups)) == 184
    n_cand = 3 if args.smoke else N_CANDIDATES
    max_samples = 20 if args.smoke else (args.max_samples if args.max_samples is not None else len(rows))
    candidates = sampled_candidates(n_cand, SEED + 70003)
    fixed = fixed_params()
    manifest = {
        'stage': 'xgboost_loo_cv_r2', 'seed': SEED, 'target': 'gap', 'records': 184,
        'unique_molecules': 184, 'model_family': 'XGBoost',
        'representation': 'RDKit 2D descriptors from canonical SMILES',
        'source_file': 'data/EST_clean.csv', 'source_sha256': sha256(ROOT / 'data' / 'EST_clean.csv'),
        'protocol': ('Standard LOO-CV HPO: each candidate is evaluated by 184 leave-one-out '
                     'fits (train on 183, predict the held-out sample); candidates are ranked by '
                     'the pooled global LOO R2 and the argmax is reported.'),
        'candidate_pool': 'same 150 sampled candidates as gap_xgboost_loo_val_r2 (seed SEED+70003)',
        'fixed_comparison_arm': True,
        'selection_metric': 'global LOO-CV R2 (selection and reporting on the same estimates)',
        'candidate_count': n_cand, 'loo_samples': int(max_samples),
        'smoke_test': args.smoke, 'partial_evaluation': args.smoke or args.max_samples is not None,
        'completed': False,
        'python': sys.version, 'platform': platform.platform(), 'hostname': platform.node(),
        'numpy': np.__version__, 'pandas': pd.__version__, 'scikit_learn': sklearn.__version__,
        'xgboost': xgboost.__version__, 'generation_manifest': generation,
        'code_hashes': {name: sha256(ROOT / 'optedcode' / name) for name in CODE_NAMES},
        'boundary': ('SELECTION-BIASED EXPLORATION: the LOO-CV R2 used to rank candidates is the '
                     'same estimate reported as performance. The argmax LOO R2 is optimistically '
                     'biased (winner’s curse across 150 candidates). Not an unbiased test metric; '
                     'compare against the nested/val-based estimates for calibration.'),
    }
    if not args.resume:
        (output / 'run_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    eval_rows = rows[:max_samples] if args.smoke else rows
    eval_list = [(candidate_id, candidates[candidate_id]) for candidate_id in range(len(candidates))]
    eval_list.append((FIXED_CANDIDATE_ID, fixed))
    for row_index in range(start_candidate, len(eval_list)):
        candidate_id, params = eval_list[row_index]
        started = time.time()
        metric, predictions = loo_metrics_limited(space, eval_rows, params, rows)
        scores.append({
            'candidate': candidate_id,
            'loo_R2': metric['r2'], 'loo_MAE': metric['mae'], 'loo_RMSE': metric['rmse'],
            'n_samples': len(eval_rows), 'params_json': canonical(params),
            'elapsed_seconds': time.time() - started,
        })
        pd.DataFrame(scores).to_csv(output / 'candidate_loo_scores.csv', index=False)
        print(f"GAP_XGB_LOO_CV candidate={row_index + 1}/{len(eval_list)} "
              f"loo_R2={metric['r2']:.6f} time={scores[-1]['elapsed_seconds']:.1f}s", flush=True)
    scores_df = pd.DataFrame(scores)
    best_row = scores_df[scores_df.candidate != FIXED_CANDIDATE_ID].loc[
        scores_df[scores_df.candidate != FIXED_CANDIDATE_ID].loo_R2.idxmax()]
    best_id = int(best_row.candidate)
    best_metric, best_predictions = loo_metrics_limited(space, eval_rows, candidates[best_id], rows)
    prediction_rows = [{
        'sample': int(sample_index), 'canonical_smiles': space.groups[sample_index],
        'observed': float(space.y[sample_index]),
        'loo_cv_selected_predicted': float(best_predictions[i]),
    } for i, sample_index in enumerate(eval_rows)]
    pd.DataFrame(prediction_rows).to_csv(output / 'loo_predictions.csv', index=False)
    winner = {
        'candidate': best_id, 'best_params': candidates[best_id],
        'loo_R2': best_metric['r2'], 'loo_MAE': best_metric['mae'], 'loo_RMSE': best_metric['rmse'],
        'fixed_candidate_loo_R2': float(
            scores_df[scores_df.candidate == FIXED_CANDIDATE_ID].iloc[0].loo_R2),
        'oracle_selection': True,
    }
    (output / 'selected_configuration.json').write_text(
        json.dumps(winner, indent=2, default=json_default), encoding='utf-8')
    manifest['completed'] = True
    (output / 'run_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(f"Selected candidate {best_id} LOO R2={best_metric['r2']:.6f}", flush=True)
    print(f'Completed: {output}', flush=True)


def loo_metrics_limited(space, eval_rows, params, all_rows):
    predictions = {}
    for sample_index in eval_rows:
        others = np.asarray([index for index in all_rows if index != sample_index], dtype=int)
        pipeline = make_raw_pipeline(space, SEED + int(sample_index)).set_params(**params)
        pipeline.fit(others, space.y[others])
        predictions[int(sample_index)] = pipeline.predict(np.asarray([sample_index]))[0]
    idx = np.asarray(sorted(predictions), dtype=int)
    pred = np.asarray([predictions[int(i)] for i in idx])
    return metrics(space.y[idx], pred), pred


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--max-samples', type=int, default=None)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--output', default='optedcode/results/gap_xgboost_loo_cv_r2')
    parser.add_argument('--overwrite', action='store_true')
    return parser.parse_args()


if __name__ == '__main__':
    run(parse_args())
