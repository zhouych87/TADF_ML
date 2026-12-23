# Nested optimization report

This report is generated from saved outer-test predictions. It is not a claim of external validation.

Protocol: 5 outer folds × 3 repeats; 3-fold inner CV; 40 random configurations per outer fold.

Partial diagnostic evaluation: False.

| Target | Outer folds | R² mean ± SD | MAE mean ± SD | RMSE mean ± SD | Ensemble folds |
|---|---:|---:|---:|---:|---:|
| emission | 15 | 0.675 ± 0.064 | 23.836 ± 3.259 nm | 34.713 ± 4.105 nm | 100.0% |
| gap | 15 | 0.040 ± 0.247 | 0.0924 ± 0.0125 eV | 0.1393 ± 0.0343 eV | 93.3% |

## Paired comparison with the revised reference

Positive ΔR² and positive MAE/RMSE improvement favor optimization. The reference is RDKit–XGBoost for emission and Morgan–XGBoost for ΔEST. These are matched-fold diagnostics, not independent significance tests.

| Target | ΔR² mean ± SD | MAE improvement | Relative MAE improvement |
|---|---:|---:|---:|
| emission | -0.010 ± 0.058 | -0.341 nm | -1.5% |
| gap | -0.097 ± 0.238 | -0.0060 eV | -7.0% |

## Training-fold selections

- emission: algorithms {'XGBoost': 11, 'ExtraTrees': 8, 'SVR': 5, 'KNN': 5, 'ElasticNet': 3, 'GradientBoosting': 3, 'Ridge': 2, 'PLS': 2, 'RF': 2, 'KernelRidge': 1}; representation selections {'RDKit_rf_order+Morgan_r2': 10, 'RDKit_rf_order+OPT3D_sl1.0_nsc40': 9, 'RDKit_rf_order': 9, 'RDKit_rf_order+Morgan_r3': 4, 'RDKit_rf_order+Morgan_r3+OPT3D_sl0.1_nsc300': 3, 'RDKit_rf_order+Morgan_r2+OPT3D_sl1.0_nsc40': 3, 'RDKit_rf_order+Morgan_r3+OPT3D_sl1.0_nsc40': 2, 'Morgan_r2': 1, 'RDKit_rf_order+Morgan_r2+OPT3D_sl0.1_nsc300': 1}; OPT3D occurred in 11 outer folds.
- gap: algorithms {'ExtraTrees': 8, 'KernelRidge': 7, 'XGBoost': 6, 'KNN': 6, 'RF': 6, 'SVR': 3, 'PLS': 2, 'ElasticNet': 1, 'Ridge': 1}; representation selections {'Morgan_r1_rf_order': 11, 'RDKit_rf_order+Morgan_r1_rf_order': 9, 'Morgan_r1_rf_order+OPT3D_sl0.02_nsc380': 5, 'RDKit_rf_order+Morgan_r1_rf_order+OPT3D_sl0.1_nsc60': 5, 'Morgan_r1_rf_order+OPT3D_sl0.1_nsc60': 4, 'OPT3D_sl0.1_nsc60': 1, 'OPT3D_sl0.02_nsc380': 1, 'RDKit_rf_order': 1, 'RDKit_rf_order+Morgan_r1_rf_order+OPT3D_sl0.02_nsc380': 1, 'RDKit_rf_order+OPT3D_sl0.02_nsc380': 1, 'RDKit_rf_order+OPT3D_sl0.1_nsc60': 1}; OPT3D occurred in 13 outer folds.

## OPT3D search boundary

Only these existing matrices were eligible: emission sL/nsc = 0.1/300 and 1.0/40; ΔEST sL/nsc = 0.02/380 and 0.1/60. No new descriptor matrices can be generated without source coordinates and the original OPT3D generator.

## Interpretation limits

- The original 0.83/0.80 headline values used a different, leaky/best-split protocol and are not valid optimization targets.
- Nested selection prevents new outer-test leakage in this run, but cannot undo upstream data cleaning or representation-grid selection already performed on the full datasets.
- Random row folds do not establish molecule-, replicate- or scaffold-separated generalization.
- Improvement, if present, remains conditional until confirmed with restored structures and independent external data.
