"""Post-hoc diagnostics for curated delta_EST outer predictions.

These diagnostics explain an already completed run. They must not be used to
select a configuration and then call the same outer folds an untouched estimate.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from data_registry import ROOT
from raw_model_data import RawFeatureSpace
from optimize_raw_opt3d import grouped_splits

RESULT = ROOT / 'optedcode' / 'results' / 'curated_opt3d_optimized'
OUTPUT = ROOT / 'optedcode' / 'results' / 'gap_diagnostics'
GENERATED = ROOT / 'optedcode' / 'generated' / 'opt3d_curated'


def regression_metrics(y, prediction):
    return {'r2': float(r2_score(y, prediction)),
            'mae': float(mean_absolute_error(y, prediction)),
            'rmse': float(mean_squared_error(y, prediction) ** 0.5)}


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((RESULT / 'run_manifest.json').read_text(encoding='utf-8'))
    space = RawFeatureSpace('gap', generated_dir=GENERATED)
    splits, identities = grouped_splits(space, manifest['outer']['repeats'])
    predictions = pd.read_csv(RESULT / 'outer_predictions.csv').query('target == "gap"').copy()
    saved_metrics = pd.read_csv(RESULT / 'outer_metrics.csv').query('target == "gap"').copy()
    bits = np.asarray(space.static['Morgan_r2'] > 0, dtype=np.float64)
    bit_counts = bits.sum(axis=1)
    rows = []
    fold_rows = []
    for split_id, ((train, test), identity) in enumerate(zip(splits, identities)):
        part = predictions[predictions.split == split_id].sort_values('row_index')
        np.testing.assert_array_equal(part.row_index.to_numpy(), test)
        observed = space.y[test]
        predicted = part.predicted.to_numpy()
        train_mean = float(space.y[train].mean())
        dummy = np.full(len(test), train_mean)
        intersection = bits[test] @ bits[train].T
        union = bit_counts[test, None] + bit_counts[train][None, :] - intersection
        similarity = np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)
        nearest_local = similarity.argmax(axis=1)
        maximum_similarity = similarity[np.arange(len(test)), nearest_local]
        nearest_train = train[nearest_local]
        model_metric = regression_metrics(observed, predicted)
        dummy_metric = regression_metrics(observed, dummy)
        saved = saved_metrics[saved_metrics.split == split_id].iloc[0]
        np.testing.assert_allclose([saved.r2, saved.mae, saved.rmse],
                                   [model_metric['r2'], model_metric['mae'], model_metric['rmse']])
        fold_rows.append({
            'split': split_id, **identity, 'n_test': len(test),
            'test_target_mean': float(observed.mean()), 'test_target_sd': float(observed.std(ddof=1)),
            'test_target_min': float(observed.min()), 'test_target_max': float(observed.max()),
            'train_target_mean': train_mean,
            'model_r2': model_metric['r2'], 'model_mae': model_metric['mae'], 'model_rmse': model_metric['rmse'],
            'dummy_r2': dummy_metric['r2'], 'dummy_mae': dummy_metric['mae'], 'dummy_rmse': dummy_metric['rmse'],
            'model_mae_better_than_dummy': model_metric['mae'] < dummy_metric['mae'],
            'train_r2': float(saved.train_r2), 'inner_mse': float(saved.inner_mse),
            'mean_max_train_tanimoto': float(maximum_similarity.mean()),
            'minimum_max_train_tanimoto': float(maximum_similarity.min()),
        })
        for position, row_index in enumerate(test):
            rows.append({
                'split': split_id, **identity, 'row_index': int(row_index),
                'source_row': int(space.records.source_row.iloc[row_index]),
                'canonical_smiles': space.groups[row_index],
                'observed': float(observed[position]), 'predicted': float(predicted[position]),
                'residual': float(observed[position] - predicted[position]),
                'absolute_error': float(abs(observed[position] - predicted[position])),
                'squared_error': float((observed[position] - predicted[position]) ** 2),
                'dummy_prediction': train_mean,
                'dummy_absolute_error': float(abs(observed[position] - train_mean)),
                'max_train_tanimoto': float(maximum_similarity[position]),
                'nearest_train_row_index': int(nearest_train[position]),
                'nearest_train_canonical_smiles': space.groups[nearest_train[position]],
                'nearest_train_target': float(space.y[nearest_train[position]]),
            })
    frame = pd.DataFrame(rows)
    folds = pd.DataFrame(fold_rows)
    frame.to_csv(OUTPUT / 'gap_outer_residual_diagnostics.csv', index=False)
    folds.to_csv(OUTPUT / 'gap_fold_baselines.csv', index=False)

    molecule = frame.groupby(['row_index', 'source_row', 'canonical_smiles'], sort=False).agg(
        observed=('observed', 'first'), mean_predicted=('predicted', 'mean'),
        mean_absolute_error=('absolute_error', 'mean'), max_absolute_error=('absolute_error', 'max'),
        mean_squared_error=('squared_error', 'mean'), mean_max_train_tanimoto=('max_train_tanimoto', 'mean'),
        appearances=('split', 'size')).reset_index()
    molecule = molecule.sort_values('mean_absolute_error', ascending=False).reset_index(drop=True)
    molecule.to_csv(OUTPUT / 'gap_molecule_error_ranking.csv', index=False)

    try:
        frame['similarity_quartile'] = pd.qcut(frame.max_train_tanimoto, 4,
                                               labels=['Q1_lowest', 'Q2', 'Q3', 'Q4_highest'], duplicates='drop')
    except ValueError:
        frame['similarity_quartile'] = 'all'
    similarity = frame.groupby('similarity_quartile', observed=True).apply(
        lambda group: pd.Series({'predictions': len(group), 'mae': mean_absolute_error(group.observed, group.predicted),
                                 'rmse': mean_squared_error(group.observed, group.predicted) ** 0.5,
                                 'dummy_mae': mean_absolute_error(group.observed, group.dummy_prediction),
                                 'mean_similarity': group.max_train_tanimoto.mean()}),
        include_groups=False).reset_index()
    similarity.to_csv(OUTPUT / 'gap_similarity_strata.csv', index=False)

    total_sse = frame.squared_error.sum()
    ranked = frame.sort_values('squared_error', ascending=False)
    top_5pct_n = max(1, int(np.ceil(len(frame) * 0.05)))
    rho, pvalue = spearmanr(frame.max_train_tanimoto, frame.absolute_error)
    summary = {
        'status': 'completed', 'records': len(space.y), 'outer_predictions': len(frame),
        'target_min': float(space.y.min()), 'target_max': float(space.y.max()),
        'target_mean': float(space.y.mean()), 'target_sd': float(space.y.std(ddof=1)),
        'negative_target_molecules': int((space.y < 0).sum()),
        'target_above_0.3_molecules': int((space.y > 0.3).sum()),
        'mean_fold_r2': float(folds.model_r2.mean()),
        'mean_fold_dummy_r2': float(folds.dummy_r2.mean()),
        'mean_fold_mae': float(folds.model_mae.mean()),
        'mean_fold_dummy_mae': float(folds.dummy_mae.mean()),
        'folds_model_mae_better_than_dummy': int(folds.model_mae_better_than_dummy.sum()),
        'median_train_r2': float(folds.train_r2.median()),
        'worst_fold_r2': float(folds.model_r2.min()),
        'best_fold_r2': float(folds.model_r2.max()),
        'similarity_absolute_error_spearman': float(rho),
        'similarity_absolute_error_spearman_pvalue': float(pvalue),
        'top_5pct_prediction_sse_fraction': float(ranked.head(top_5pct_n).squared_error.sum() / total_sse),
        'top_10_molecule_mean_sse_fraction': float(molecule.head(10).mean_squared_error.sum() /
                                                    molecule.mean_squared_error.sum()),
        'interpretation_boundary': ('Post-hoc diagnostics explain the old run. New model development requires '
                                    'fresh outer repeats; identical folds are no longer untouched for confirmation.'),
    }
    (OUTPUT / 'gap_diagnostics_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')

    lines = ['# ΔEST 外折残差与基线诊断', '',
             '本报告用于解释已完成结果，不把同一批外折上的事后调参称为独立确认。', '',
             f"- ΔEST 范围 {summary['target_min']:.4g}–{summary['target_max']:.4g} eV，"
             f"均值 {summary['target_mean']:.4g}，SD {summary['target_sd']:.4g}；"
             f"负值 {summary['negative_target_molecules']} 个，大于 0.3 eV {summary['target_above_0.3_molecules']} 个。",
             f"- 模型外折 MAE {summary['mean_fold_mae']:.4f} eV，训练均值基线 {summary['mean_fold_dummy_mae']:.4f} eV；"
             f"模型在 {summary['folds_model_mae_better_than_dummy']}/15 折的 MAE 优于基线。",
             f"- 模型外折 R² 均值 {summary['mean_fold_r2']:.4f}，基线 {summary['mean_fold_dummy_r2']:.4f}；"
             f"最差／最好折为 {summary['worst_fold_r2']:.4f}／{summary['best_fold_r2']:.4f}。",
             f"- 训练折 R² 中位数 {summary['median_train_r2']:.4f}，与低外折表现共同提示过拟合。",
             f"- 最大训练相似度与绝对误差的 Spearman ρ = {summary['similarity_absolute_error_spearman']:.4f}"
             f"（p = {summary['similarity_absolute_error_spearman_pvalue']:.4g}）。",
             f"- 绝对误差最大的 5% 预测贡献总平方误差的 {summary['top_5pct_prediction_sse_fraction']:.1%}。", '',
             '## 各外折模型与训练均值基线', '',
             '| 划分 | 测试目标 SD | 模型 R² | 基线 R² | 模型 MAE | 基线 MAE | 平均最大相似度 |',
             '|---:|---:|---:|---:|---:|---:|---:|']
    for row in folds.itertuples():
        lines.append(f'| {row.split} | {row.test_target_sd:.4f} | {row.model_r2:.4f} | {row.dummy_r2:.4f} | '
                     f'{row.model_mae:.4f} | {row.dummy_mae:.4f} | {row.mean_max_train_tanimoto:.3f} |')
    lines += ['', '## 相似度分层', '',
              '| 分层 | 预测数 | 平均相似度 | 模型 MAE | 基线 MAE |',
              '|---|---:|---:|---:|---:|']
    for row in similarity.itertuples():
        lines.append(f'| {row.similarity_quartile} | {row.predictions} | {row.mean_similarity:.3f} | '
                     f'{row.mae:.4f} | {row.dummy_mae:.4f} |')
    lines += ['', '## 平均误差最大的分子', '',
              '| 源 CSV 行 | 目标值 | 平均预测 | 平均绝对误差 | 平均最大训练相似度 |',
              '|---:|---:|---:|---:|---:|']
    for row in molecule.head(15).itertuples():
        lines.append(f'| {row.source_row} | {row.observed:.4g} | {row.mean_predicted:.4g} | '
                     f'{row.mean_absolute_error:.4f} | {row.mean_max_train_tanimoto:.3f} |')
    lines += ['', '完整规范 SMILES、最近训练分子和各次预测见配套 CSV。', '']
    (OUTPUT / 'gap_diagnostics_report.md').write_text('\n'.join(lines), encoding='utf-8')
    print(json.dumps(summary, indent=2))
    print(similarity.to_string(index=False))


if __name__ == '__main__':
    main()
