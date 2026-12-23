# wlem SVR outer R² oracle 探索报告

**警告：outer 测试集标签参与超参数选择，存在测试集泄漏。以下是事后探索的乐观结果，不是无偏测试性能或独立外部验证。**

- 共评估 60480 个 split–candidate 组合，每个划分 6,048 个。
- 10 次 outer R²：**0.804616 ± 0.044021**。
- 10 次 outer MAE：**20.880 ± 2.572 nm**。
- 10 次 outer RMSE：**27.169 ± 3.798 nm**。
- 相比 XGBoost：R² 改善 9 次、下降 1 次，平均 ΔR² = +0.035812。
- 相比 ExtraTrees：R² 改善 9 次、下降 1 次，平均 ΔR² = +0.045697。

独立复算已确认所有入选 candidate 均为对应划分的最大 outer R²，全部预测与指标可重现。

文件：`candidate_evaluation.csv` 为全部候选评价，`oracle_selected_parameters.csv` 为入选参数，
`svr_vs_tree_models_same_splits.csv` 为逐划分对照，`model_comparison_summary.csv` 为模型汇总。