# TADF Machine Learning Benchmark — Reproducibility Archive

Companion code and data archive for the revised manuscript:

> **A Systematic Machine Learning Framework for Predicting Key Properties of Energy Materials: A Case Study on High-Efficiency TADF Emitters**
> Jiakai Fu, Jianfang Wu*, Yecheng Zhou*
> Submitted to *Physical Chemistry Chemical Physics* (PCCP). Project repository: <https://github.com/zhouych87/TADF_ML>

This archive accompanies the revised manuscript (`v10`), revised Supporting Information (`SI_v9`) and the response-to-reviewers letter (`response.docx`). It contains the curated datasets, raw literature inputs, 3D geometries and OPT3D descriptors, the **unmodified** original modelling scripts, archived benchmark results, held-out SHAP matrices, manuscript figures, and portable scripts (`reproduction/`) that regenerate every new analysis introduced during revision.

---

## 1. GitHub archive vs. Zenodo archive

Two archives are provided with **identical relative directory layout and identical portable scripts**:

| Item | GitHub archive (lightweight code repository) | Zenodo archive (self-contained full deposit) |
|---|---|---|
| All 109 original `optedcode/*.py` scripts (byte-identical) | Yes | Yes |
| Raw inputs (`newdataandcode/`) and curated `data/wlem_clean.csv`, `data/EST_clean.csv` | Yes | Yes |
| `optedcode/curated/` (SMILES repair / dedup audit files) | Yes | Yes |
| `opt3d_curated` metadata, `raw_record_map.csv`, `molecules.csv` and `structures.sdf` (203 3D conformers) | Yes | Yes |
| Precomputed OPT3D `opt3d_curated/descriptors.npy` (77,952,128 bytes, SHA-256 `22c9e9dd49aa660ed6e21b8e7f6ddd244b4069241cc10e80fb987c6a39ff6208`) | **Not bundled** — rebuild in ~1 min from `structures.sdf` or download from Zenodo (see §2) | **Included** (verified byte-exact) |
| Non-smoke `optedcode/results/` benchmark archives | Included; very large candidate-score CSVs (>5 MB) omitted to keep the git repository compact (metrics, predictions, selected configs and manifests all included) | **All files included** (full candidate-level audit tables) |
| Legacy `data/datafigs` and `data/fig3*`–`fig5/` matrices used by `data_registry.py` | Omitted (not used by any revised manuscript table/figure) | Included |
| `benchmark_outputs/` (supporting workbook, SHAP matrices, scaffold/random/oracle tables, file hashes) | Yes | Yes |
| `manuscript_figures/Figure_1.png` … `Figure_6.png` | Yes | Yes |
| `reproduction/` portable scripts and `MANIFEST_SHA256.json` | Yes | Yes |

> **Note on `descriptors.npy`:** `RawFeatureSpace` memory-maps `descriptors.npy` at initialization even when only RDKit or Morgan features are materialized. Therefore, in the GitHub repository you must run the descriptor step in §2.1 **once** before running model-fitting scripts. Scripts for cleaning audit, summary-statistics verification, archived-SHAP verification and figure plotting (`plot_benchmark_figures.py` for Figures 2–4 and 5–6 from archived plot arrays) work without retraining models.

---

## 2. Quick start

### 2.1 Set up the Python environment and OPT3D descriptors

Recommended Python: **3.11** (matches the archived XGBoost environment) or **3.12** (matches the SVR and scaffold-validation environment).

```bash
# Option A — modern general environment (pip)
pip install -r requirements.txt

# Option B — exact node18 XGBoost benchmark environment (conda/mamba)
conda env create -f environment-xgb212.yml
conda activate tadf-xgb212
```

Now provide `optedcode/generated/opt3d_curated/descriptors.npy`:

- **If you have the Zenodo archive** (or downloaded the standalone `descriptors.npy` from Zenodo): simply leave it in place, or copy it byte-exact and verify SHA-256 with:
  ```bash
  python reproduction/regenerate_opt3d_from_sdf.py --source-npy /path/to/descriptors.npy
  ```
- **GitHub users without downloading the large file** — recompute deterministically from the archived SDF conformers (`structures.sdf`, SHA-256 verified against `generation_manifest.json`):
  ```bash
  python reproduction/regenerate_opt3d_from_sdf.py --workers 4
  ```
  This reads the exact 203 selected force-field conformers from `structures.sdf` (no conformer re-embedding needed) and computes the 12 scaling parameters × 8 channels × 500 components. It writes `descriptors_local_regeneration_info.json` alongside the `.npy`. Across BLAS builds, matrix-multiply summation order can cause float64 differences of ~10⁻¹¹ (relative ~10⁻¹⁵), so the file SHA-256 of a freshly recomputed array can differ from the manifest while values agree to machine precision. All models and all RDKit/Morgan results are unaffected. Pass `--source-npy` for a byte-exact SHA-256 match with `generation_manifest.json`.

### 2.2 One-command integrity and summary verification (no training needed, ~10 s total)

```bash
python reproduction/curate_datasets.py
python reproduction/verify_summary_statistics.py
python reproduction/compute_heldout_shap.py --mode archived --target both
python reproduction/plot_benchmark_figures.py
```

- `curate_datasets.py` reproduces the 212 → 192 (`min`) and 205 → 184 (`max`) canonical-molecule consolidation from `newdataandcode/em.csv` and `Est.csv`, asserts **0 mismatches** against `data/wlem_clean.csv` and `data/EST_clean.csv`, and checks source SHA-256 hashes recorded in `generation_manifest.json`.
- `verify_summary_statistics.py` checks all eight key SHA-256 checksums (`benchmark_outputs/file_sha256.json`), recomputes ten-split means/SDs, paired t-test confidence intervals, nested LOOCV metrics, scaffold and matched-random comparisons (both inner-MSE and outer-MSE Oracle), and SHAP Jaccard stability statistics. It prints `ALL VERIFICATION CHECKS PASSED` on success.
- `compute_heldout_shap.py --mode archived` recomputes feature summaries, pooled quartiles and manuscript per-split-averaged quartiles from the archived dense SHAP matrices (`shap_lambda_best_heldout_dense.npz`, `shap_gap_best_heldout_dense.npz`) and asserts exact agreement (<10⁻¹⁰) with archived CSVs/JSONs and the manuscript Figure 5/6 data. For ΔEST it also checks `|base_value + sum(SHAP) − archived_prediction| < 10⁻⁵ eV` across all 370 held-out predictions.
- `plot_benchmark_figures.py` writes `reproduced_outputs/figures/figure2.png` … `figure6.png` using the exact manuscript layout.

All generated outputs go into `reproduced_outputs/` (or an explicit `--output-dir`), which is git-ignored. Scripts never modify the archived inputs.

---

## 3. Evaluation protocols and interpretation rules (important)

The revision separates four distinct protocols. **Do not mix numbers across protocols without labelling them:**

1. **Training-only inner-CV HPO (unbiased):** Outer loop = ten molecule-grouped `GroupShuffleSplit` 80/20 partitions (`random_state = 20261206`, groups = canonical SMILES). On each outer-training set, candidates are selected by inner cross-validation (inner-MSE HPO = minimum mean inner MSE; inner-R² HPO = maximum mean inner R²) with feature selection and scaling refitted inside each inner fold. The outer-test molecules never influence fitting or selection. Ten-split values are reported as arithmetic mean ± sample SD (`ddof = 1`).
2. **Fully nested LOOCV with inner-MSE HPO (unbiased, global metrics):** Outer loop = leave-one-canonical-molecule-out (192 folds for λem, 184 folds for ΔEST). Inside each N−1 training set, 3-fold `GroupKFold` grouped by canonical molecule selects by mean inner MSE over 8 predeclared RDKit candidates; then refit on all N−1 molecules. Metrics (`q2`/R², MAE, RMSE) are global pooled values over all N held-out predictions (no split SD). Archived summaries: emission ExtraTrees `q2` (LOO R²) = 0.7638, MAE = 21.309 nm; gap XGBoost LOO R² = 0.4193, MAE = 0.07562 eV.
3. **Post-hoc Oracle HPO (optimistic upper bound — USES outer-test labels):** Selects by minimum outer-test MSE or maximum outer-test R² on the held-out molecules. **Never report Oracle values as unbiased generalization performance.** They quantify performance ceilings of a representation/learner family under repeated test-informed selection.
4. **Scaffold-separated outer validation (Response 2.4, SI Tables S14, S17, S18):** Ten `GroupShuffleSplit` 80/20 splits (`random_state = 20261206`) grouped by Bemis–Murcko scaffold (acyclic molecules each given their own `ACYCLIC::<canonical_smiles>` group → 162 groups for 192 λem molecules, 157 groups for 184 ΔEST molecules; zero scaffold overlap asserted between train and test). Inner-MSE HPO uses 3-fold `GroupKFold` **by scaffold** on outer-training molecules. Post-hoc outer-MSE Oracle on the identical splits is reported **side-by-side** as a test-informed ceiling (same-pool 8 candidates: R² = 0.6524 vs. inner 0.5994 for λem and 0.4323 vs. inner 0.2931 for ΔEST; larger pools: 0.6691 for 486-candidate ET and 0.5376 for 150-candidate XGB).

---

## 4. Software environments and exact-reproduction notes

| Workflow | Python | numpy / pandas | scikit-learn | xgboost / rdkit | Recorded in |
|---|---|---|---|---|---|
| node18 XGBoost benchmarks & LOOCV, native TreeSHAP export | 3.11.8 (Linux) | 1.26.4 / 2.3.3 | 1.4.1.post1 | xgboost **2.1.2** | `run_manifest.json` in each result dir |
| Local refined SVR Oracle & inner-R² SVR | 3.12.16 (Windows) | 2.5.5 / 3.1.2 | 1.9.1 | RDKit 2026.09.3 | `run_manifest.json` |
| Scaffold inner-MSE, matched random8, scaffold outer-MSE Oracle | 3.12.16 | 2.5.5 / 3.1.2 | 1.9.1 | xgboost 3.2.0 / rdkit 2026.09.3 | scripts in `reproduction/` |

Notes:
- RDKit 217 descriptors and Morgan 1024-bit blocks are computed directly from canonical SMILES by `raw_model_data.py` (`rdkit_descriptors` iterates `Descriptors._descList` in fixed order). Use RDKit 2026.09.3 (`requirements.txt`) to match curated descriptor values exactly.
- Inside `model_zoo.py` (unchanged), tree models and XGBoost use fixed `n_jobs = 2` and the run seed. ExtraTrees and SVR refits reproduce archived test predictions to machine precision (~10⁻¹¹). **XGBoost cross-platform caveat:** refitting XGBoost 2.1.2 on a different OS/CPU (Windows vs. Linux/OpenMP runtime) can alter floating-point reduction order during histogram construction and lead to diverging tree splits after hundreds of boosting rounds even with identical seed and `n_jobs = 2`. For this reason we archive the exact node18 TreeSHAP values and provide `--mode archived` for bit-exact verification anywhere, and `--mode refit` for full end-to-end retraining with explicit reporting of refit-prediction differences. To reproduce the archived node18 TreeSHAP via refitting, run `--mode refit --target gap` on Linux with `environment-xgb212.yml`.

---

## 5. Directory layout

```
.
├── README.md, LICENSE, requirements.txt, environment-xgb212.yml, .gitignore
├── MANIFEST_SHA256.json                # per-file byte size and SHA-256 for every archived file (excluding itself)
├── newdataandcode/                     # raw literature CSVs em.csv, Est.csv and original weight tables lib_no_c.py (+ original scripts)
├── data/                               # wlem_clean.csv, EST_clean.csv (+ legacy matrices in Zenodo)
├── optedcode/
│   ├── *.py                            # 109 original modelling/validation modules (byte-identical to runs)
│   ├── curated/                        # SMILES repair & deduplication audit CSVs/reports (Est_repaired.csv etc.)
│   ├── generated/opt3d_curated/        # structures.sdf, molecules.csv, raw_record_map.csv, generation_manifest.json,
│   │                                   # validation_report.json, repaired_regeneration_audit.csv [, descriptors.npy in Zenodo]
│   └── results/                        # archived non-smoke benchmark result directories (outer_metrics, outer_predictions,
│                                       # selected_configurations.jsonl, run_manifest.json, candidate tables, LOO scripts/summaries)
├── benchmark_outputs/
│   ├── response_supporting_tables.xlsx # all response Tables O, R1–R15 plus per-split/per-molecule supplementary sheets
│   ├── verified_stats.json, file_sha256.json
│   ├── wlem_duplicate_groups.csv, gap_duplicate_groups.csv, ... baseline CSVs and audit JSONs
│   ├── shap/                           # verified dense SHAP matrices (.npz), feature summaries, per-split importance,
│   │                                   # quartile JSONs, manuscript plot arrays (.npz/.json), TreeSHAP base values,
│   │                                   # and remote_train_predictions/ used in Figures 2–3
│   ├── scaffold_validation/            # inner-MSE scaffold outer metrics, predictions, summaries
│   ├── random8_matched/                # protocol-identical molecule-grouped random 80/20 8-candidate validation
│   └── scaffold_oracle_vs_inner/       # post-hoc outer-MSE Oracle on the same scaffold splits (4 candidate pools)
├── manuscript_figures/                 # Figure_1.png ... Figure_6.png (exact images embedded in revised manuscript v10)
└── reproduction/                       # portable scripts (see §7); no absolute machine paths
```

---

## 6. Mapping manuscript / SI results to archive files

### 6.1 Main-text figures

| Figure | Content | Source / how to reproduce |
|---|---|---|
| Figure 1 | Workflow diagram with “transform only” and “predict only” labels | `manuscript_figures/Figure_1.png` |
| Figure 2 | λem XGBoost parity plots (OPT3D, Morgan, RDKit; inner-MSE vs outer-MSE HPO, 2×3) | `optedcode/results/wlem_{opt3d,mgfp,rdkit}_xgboost_{inner,outer}_mse/` + `benchmark_outputs/shap/remote_train_predictions/` → `reproduction/plot_benchmark_figures.py` |
| Figure 3 | ΔEST XGBoost parity plots (same layout for ΔEST) | `optedcode/results/gap_{opt3d,mgfp,rdkit}_xgboost_{inner,outer}_mse/` + remote train predictions → `plot_benchmark_figures.py` |
| Figure 4 | Best-model single best split vs molecule-averaged predictions (local-fine SVR λem, six-round XGB ΔEST) | `optedcode/results/wlem_svr_oracle_outer_r2_local_fine/` and `gap_xgboost_oracle_outer_r2_confirm/` → `plot_benchmark_figures.py` |
| Figure 5 | Held-out SHAP for λem RDKit–SVR local-fine Oracle (NumHAcceptors, TPSA, PEOE_VSA3) | `benchmark_outputs/shap/shap_per_split_plot_data.npz`, `shap_per_split_summary.json`, `shap_lambda_best_heldout_dense.npz` → `plot_benchmark_figures.py` or `compute_heldout_shap.py` |
| Figure 6 | Held-out native TreeSHAP for ΔEST RDKit–XGBoost six-round Oracle (BCUT2D_CHGLO, BCUT2D_MWLOW, TPSA; verified feature-value pairing) | Same as Figure 5 (`shap_gap_best_heldout_dense.npz`, `shap_gap_best_bias.csv`) → `plot_benchmark_figures.py` or `compute_heldout_shap.py` |

Legacy exploratory survey heatmaps/plots (SI Figures S1–S6, legacy outer-test R² surveys not used for selection or claims in §3.2–4) are computed from the historical workflows under `data/datafigs` and legacy result exports (legacy matrices included in the Zenodo archive).

### 6.2 Main SI tables and SI sections

- **Table S1 (λem performance)** and **Table S2 (ΔEST performance)** on the ten common 80/20 splits and LOOCV: computed from `outer_metrics.csv` / `fixed_metrics.csv` of the result directories listed in Table R7 (SI Table S10) and the LOOCV directories `optedcode/results/wlem_extratrees_loo_inner_mse_hpo/` and `gap_xgboost_loo_inner_mse_hpo/`. Every row's exact values, selection protocol and search budget are also tabulated in `response_supporting_tables.xlsx` (sheet `TableR7_RevisedSummary`).
- **Table S3** (best post-hoc Oracle configurations and training-side comparators): selected configurations in `wlem_svr_oracle_outer_r2_local_fine/selected_configurations.jsonl`, `gap_xgboost_oracle_outer_r2_confirm/selected_configurations.jsonl`, `wlem_extratrees_grid_coarse/selected_configurations.jsonl` and `gap_xgboost_fixed_inner_r2/`.
- **SI Sections S1–S8:**
  - **S1 Evaluation provenance and interpretation** — protocol definitions and pointers to Section S8.
  - **S2 Selected hyperparameters of the best λem Oracle model (RDKit–SVR local refinement)** — `optedcode/results/wlem_svr_oracle_outer_r2_local_fine/selected_configurations.jsonl` (and `selected_parameters.csv`).
  - **S3 Selected hyperparameters of the best ΔEST Oracle model (RDKit–XGBoost after six rounds)** — `optedcode/results/gap_xgboost_oracle_outer_r2_confirm/selected_configurations.jsonl` (plus preceding rounds `gap_xgboost_oracle_outer_r2*`, all preserved).
  - **S4 Training-only fixed ΔEST configuration and LOOCV-selected configuration** — `optedcode/results/gap_xgboost_fixed_inner_r2/` and `optedcode/results/wlem_extratrees_loo_inner_mse_hpo/` (`*_candidates.json`, `*_predictions.csv`).
  - **S5 Reproducibility files and independent recalculation** — `optedcode/results/*/run_manifest.json` (`code_hashes`, `source_sha256`, library versions, seeds), `benchmark_outputs/file_sha256.json`, `benchmark_outputs/verified_stats.json`, and remote verification outputs in `benchmark_outputs/shap/remote_train_predictions/verification.json`.
  - **S6 Nested leave-one-out cross-validation with per-fold HPO** — `optedcode/results/wlem_extratrees_loo_inner_mse_hpo/` (`emission_loo_inner_mse_summary.json`, `emission_loo_inner_mse_predictions.csv`, `run_loo_inner_mse.py`) and `optedcode/results/gap_xgboost_loo_inner_mse_hpo/` (`gap_loo_inner_mse_*`). Re-run portably with `reproduction/run_nested_loocv_inner_mse.py`.
  - **S7 Best single-split and mean-model results in Figure 4, and best-model SHAP summary** — `outer_metrics.csv` / `outer_predictions.csv` of the two best Oracle dirs; `benchmark_outputs/shap/` and SI note on TreeSHAP additivity and verified pairing.
  - **S8 Additional benchmark tables (Tables S4–S18)** — exact one-to-one mapping in §6.3.

### 6.3 Section S8 Tables S4–S18 ↔ Response Tables R1–R15

| SI Table | Response Table | Content | Primary source files in this archive |
|---|---|---|---|
| S4 | R1 | Exact feature dimensions and parameterization | `optedcode/raw_model_data.py`, `model_zoo.py`, manuscript §2.3 |
| S5 | R2 | Inner-CV screening statistics across 10 ML families (+ Huber) | `optedcode/results/random10_final/inner_candidate_scores.csv` (and `optedcode/random10_stable_models.py`) |
| S6 | R3 | Primary nested LOOCV results vs 10-split 80/20 benchmarks | `optedcode/results/wlem_extratrees_loo_inner_mse_hpo/*summary.json`, `gap_xgboost_loo_inner_mse_hpo/*summary.json` |
| S7 | R4 | Per-split selected ExtraTrees configs (training-only inner-MSE coarse grid) | `optedcode/results/wlem_extratrees_grid_coarse/selected_configurations.jsonl` |
| S8 | R5 | Decision-by-decision provenance (original vs revised workflow) | `optedcode/results/*/run_manifest.json`, `optedcode/results/raw_data_audit/`, manuscript §2.2 |
| S9 | R6 | Legacy Table S1 R²/RMSE implied-SD consistency analysis | `benchmark_outputs/legacy_implied_sd.json` |
| S10 | R7 | Protocol-labelled revised performance summary (10-split mean ± SD and pooled) | `outer_metrics.csv` / `fixed_metrics.csv` of all main-text protocols (listed in `reproduction/verify_summary_statistics.py`) |
| S11 | R8 | Cleaning and deduplication audit (212→192, 205→184) | `reproduction/curate_datasets.py`, `benchmark_outputs/wlem_duplicate_groups.csv`, `gap_duplicate_groups.csv`, `optedcode/curated/` |
| S12 | R9 | Simple baselines (Dummy, RidgeCV) vs ML models on random 80/20 splits | `benchmark_outputs/random8_matched/`, `benchmark_outputs/*dummy*baseline.csv`, `*ridgecv*baseline.csv` |
| S13 | R10 | Paired ΔR² across the ten common splits with 95% CI and p | Recomputed by `reproduction/verify_summary_statistics.py` from `optedcode/results/*/outer_metrics.csv` |
| S14 | R11 | Scaffold-separated vs matched random 80/20 (8-candidate inner-MSE HPO, baselines) | `benchmark_outputs/scaffold_validation/` and `benchmark_outputs/random8_matched/` → re-run with `run_scaffold_validation.py` and `run_random8_matched.py` |
| S15 | R12 | Full 64-character SHA-256 checksums of curated inputs and selected result archives | `benchmark_outputs/file_sha256.json` (plus per-file package checksums in `MANIFEST_SHA256.json`) |
| S16 | R13 | Held-out SHAP stability summary for top three descriptors | `benchmark_outputs/shap/shap_lambda_best_per_split_importance.csv`, `shap_gap_best_per_split_importance.csv` |
| S17 | R14 | Same-pool (8 candidates) inner-MSE vs outer-MSE Oracle on the same 10 scaffold splits (paired Δ, 95% CI, p) | `benchmark_outputs/scaffold_oracle_vs_inner/RDKit-{ET,XGB}-8same_*.csv` → re-run with `run_scaffold_outer_oracle.py --pools 8same` |
| S18 | R15 | Larger-pool outer-MSE Oracle ceilings (ET 486 pool, XGB 150 pool) vs inner reference | `benchmark_outputs/scaffold_oracle_vs_inner/RDKit-{ET-486,XGB-150}_*.csv` → re-run with `run_scaffold_outer_oracle.py --pools large` |

---

## 7. Portable scripts in `reproduction/`

All scripts resolve the package root relative to their own location (`Path(__file__).resolve().parents[1]`), contain no `/home/` or drive-letter paths, and accept `--output-dir` and (where applicable) `--workers` options.

| Script | Purpose | Approx. runtime (8 CPU cores) |
|---|---|---|
| `regenerate_opt3d_from_sdf.py` | Build `descriptors.npy` from `structures.sdf` (or install byte-exact copy via `--source-npy`) | ~1 min (`--workers 4`); instant with `--source-npy` |
| `curate_datasets.py` | Reproduce cleaning/duplicate audit and verify source file hashes | ~10 s |
| `verify_summary_statistics.py` | Verify SHA-256s, fold metrics, paired CIs, LOO metrics, scaffold/oracle comparisons, SHAP stability | ~5 s |
| `compute_heldout_shap.py` | `--mode archived` (default; exact summary/quartile check from dense SHAP matrices) or `--mode refit` (refit models and compute permutation SHAP / TreeSHAP) | ~3 s archived; ~30 s refit SVR; ~15 s refit XGB |
| `plot_benchmark_figures.py` | Re-render Figures 2–6 from archived predictions/metrics and SHAP plot arrays | ~10 s |
| `run_nested_loocv_inner_mse.py` | Fully nested LOOCV with 3-fold GroupKFold inner-MSE HPO (8 candidates per fold) | ~5–12 min (depends on CPU count) |
| `scaffold_common.py` | Shared 8-candidate pools and inner-MSE worker used by scaffold/random scripts | module |
| `run_scaffold_validation.py` | 10 scaffold-disjoint 80/20 splits, inner GroupKFold-by-scaffold MSE HPO + Dummy/RidgeCV | ~2–5 min |
| `run_random8_matched.py` | Protocol-identical 8-candidate inner-MSE HPO on the 10 molecule-grouped random splits | ~2–4 min |
| `run_scaffold_outer_oracle.py` | Post-hoc outer-MSE Oracle on the identical 10 scaffold splits (`--pools all` or `8same` or `large`); resumable per-pool checkpoints | 8same: ~1 min; large: ~15–25 min |

Re-running a script with default settings writes to `reproduced_outputs/<analysis>/` and does **not** overwrite `benchmark_outputs/`. To compare your freshly reproduced results against the archived numbers (for example to check a new machine/BLAS environment), run them into a temporary folder and diff CSVs against the corresponding `benchmark_outputs/` folder (allowing small floating-point/seed tolerances where XGBoost tree growth diverges across platforms, as explained in §4).

---

## 8. Data curation summary

- **Emission wavelength λem (`wlem`):** 212 raw rows in `newdataandcode/em.csv` → 0 unrecoverable SMILES failures → 192 unique canonical molecules. 20 duplicate groups (20 extra rows merged; 7 groups with differing literature values, max spread 45 nm, mean spread among discordant groups 19.43 nm) consolidated by **minimum λem**. Range 371–693 nm.
- **Singlet–triplet gap ΔEST (`gap`):** 205 raw rows in `newdataandcode/Est.csv` → 15 strings with trailing `?` repaired by removing `?` only (no atom/bond change) → 0 parse failures → 184 unique canonical molecules. 21 duplicate groups (21 extra rows merged; 9 groups with differing values, max spread 0.147 eV) consolidated by **maximum ΔEST**. Range −0.39 to +0.82 eV; **all five negative values retained** (−0.39, −0.35, −0.11, −0.08, −0.03 eV). The minimum (−0.39 eV, 39 heavy atoms) belongs to canonical SMILES `O=c1c2ccccc2c(=O)c2c1ccc1nc3c4cccc5c6cccc7c8cccc(c3nc12)c8n(c67)c54` (record-level literature metadata such as solvent/host and measurement condition were not retained in the inherited CSVs; this limitation is explicitly stated in revised §2.2.1 and Response 2.3).

---

## 9. Note on SHAP provenance and corrected ΔEST dependence pairing

In the archived native TreeSHAP output for ΔEST, all SHAP values, base values and held-out molecule indices were verified by the additivity identity `base_value + Σ_j SHAP_j = predicted` to within `1.1 × 10⁻⁶` eV for all 370 held-out predictions. During the final release audit we found that an early intermediate long-format CSV had logged `feature_value` at local test-array positions `0…36` (`X[row_i, j]`) rather than the held-out molecule rows (`X[molecule_i, j]`). That column affected only the early ΔEST dependence/quartile summaries, not importance magnitudes, rankings, selection counts or Jaccard stability.

The files in `benchmark_outputs/shap/` are all computed from **correctly paired** `(X_true, SHAP)` values:
- `shap_lambda_best_heldout_dense.npz` and `shap_gap_best_heldout_dense.npz`: arrays `shap` (pooled held-out samples × 217), `X` (matching held-out RDKit descriptor values), `splits` (0–9), `row_indices` (dataset row index in `RawFeatureSpace`), and `feature_names` (217 short RDKit names). Unselected descriptors have SHAP = 0.
- `shap_lambda_best_feature_summary.csv` / `shap_gap_best_feature_summary.csv`: per-descriptor mean |SHAP| (averaged over all 370/390 pooled held-out rows with zeros for unselected models), ranks, correlations and directional fields.
- `shap_per_split_summary.json` and `shap_per_split_plot_data.npz`: exact arrays used to draw manuscript Figures 5 and 6 (quartile boundaries from pooled nonzero SHAP values, per-split bin mean SHAP averaged over the 10 outer models).

`compute_heldout_shap.py --mode archived` verifies consistency of all of these to `<10⁻¹⁰` in seconds.

---

## 10. License and data citation

Source code is released under the **MIT License** (see `LICENSE`); copyright Jiakai Fu, Jianfang Wu, Yecheng Zhou (2026). The experimental photophysical measurements in `em.csv` and `Est.csv` were compiled from the published literature surveyed in this manuscript; please cite the original experimental studies as well as this manuscript when reusing the data. Force-field 3D conformers and OPT3D descriptors are computational representations generated with RDKit (ETKDGv3, MMFF94s with UFF fallback), not experimental geometries.

---

## 11. 中文快速使用说明（给作者上传用）

- **上传到 GitHub（仓库 `zhouych87/TADF_ML`）：** 解压 GitHub 压缩包，把解压出来的所有文件（`README.md`、`LICENSE`、`optedcode/`、`reproduction/` 等）放到仓库根目录（与仓库原有同名文件合并替换前先确认备份）。`.gitignore` 已忽略 `reproduced_outputs/`。如果上传时不想把 78 MB 的 `descriptors.npy` 放进 git，保持 GitHub 包原样即可（包内本就不含该大文件）。
- **上传到 Zenodo（获得 DOI 存档）：** 登录 <https://zenodo.org/> → New upload → 上传 Zenodo 完整压缩包（或在仓库页面关联 GitHub 自动发布 Release 触发 Zenodo 归档）。建议 License 选 **MIT**，Upload type 选 **Software**，把论文标题填入 Title，并把本文的 GitHub 地址填入 Related identifiers。Zenodo 包是自包含的，解压后无需重算 3D 构象即可直接运行。
- **拿到 Zenodo DOI 之后：** 将 DOI 回填到论文 Data availability、§2.9、回复信 R2.5 以及 GitHub README 顶部。
- **验证压缩包完整性：** 解压任意一个包后，运行 `python reproduction/verify_summary_statistics.py` 和 `python reproduction/curate_datasets.py` 即可在十几秒内确认核心数据、哈希与所有统计表数值完全吻合；`MANIFEST_SHA256.json` 列出了包内每个文件的 SHA-256。
