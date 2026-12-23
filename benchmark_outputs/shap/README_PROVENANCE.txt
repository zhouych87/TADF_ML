All summary, quartile and dense-matrix SHAP files here use verified pairings between each held-out TreeSHAP/permutation-SHAP attribution and the RDKit descriptor value of the SAME held-out molecule.
For DeltaEST, base values (shap_gap_best_bias.csv) and SHAP vectors were verified against archived outer_predictions.csv via base_value + sum(SHAP) = predicted to within 1.1e-6 eV on all 370 held-out samples.
remote_train_predictions/ contains node18-verified training-set predictions and verification.json used in Figures 2-3.
Run `python reproduction/compute_heldout_shap.py --mode archived` to verify the SHAP summaries bit-for-bit.
