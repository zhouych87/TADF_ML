# wlem XGBoost outer R² oracle 探索报告

**警告：outer 测试集标签参与超参数选择，存在测试集泄漏。以下是事后探索的乐观结果，不是无偏测试性能或独立外部验证。**

- 共评估 4860 个 split–candidate 组合，每个划分 486 个。
- 10 次 outer R²：**0.768805 ± 0.071741**。
- 10 次 outer MAE：**21.658 ± 4.315 nm**。
- 10 次 outer RMSE：**29.561 ± 6.261 nm**。
- ExtraTrees outer-R² 探索的 R² 为 0.758920 ± 0.057108。
- XGBoost 相比 ExtraTrees 在 8 个划分提高 R²、2 个划分降低 R²，平均 ΔR² = +0.009885。
- 独立复算已确认所有入选 candidate 均为对应划分的最大 outer R²，全部预测与指标可重现。

文件：`candidate_evaluation.csv` 为全部候选评价，`oracle_selected_parameters.csv` 为入选参数，
`xgboost_vs_extratrees_same_splits.csv` 为同划分模型对照。
