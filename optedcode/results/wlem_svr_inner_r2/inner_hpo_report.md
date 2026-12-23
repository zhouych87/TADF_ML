# wlem SVR＋inner R² HPO 报告

- 使用相同 192 个分子及固定 10 次 80/20 划分。
- 每次仅以训练集内 3 折分组交叉验证的平均 R² 选择超参数；outer 测试集不参与选参。
- 每个划分 6,048 个候选，共 60480 个 split–candidate 组合。
- 入选候选的 inner R²：**0.678305 ± 0.038515**。
- 10 次 outer R²：**0.666550 ± 0.100537**。
- 10 次 outer MAE：**25.628 ± 3.881 nm**。
- 10 次 outer RMSE：**35.428 ± 6.402 nm**。
- 相比 outer R² 粗网格：outer R² 提高 0 次、下降 9 次，平均 ΔR² = -0.138066。
- 相比 outer R² 局部细调：outer R² 提高 0 次、下降 10 次，平均 ΔR² = -0.156935。

- 入选核函数：{'rbf': 9, 'poly': 1}。

独立复算已通过：所有入选候选均为对应划分的最大 inner R²，其 3 折指标、最终模型及 390 条 outer 预测均可重现。
- 注意：SVR 模型家族及宽网格是事后确定并在这组重复划分上开发的，因此仍不属于独立外部验证。

文件：`candidate_evaluation.csv` 为全部候选评价，`inner_selected_parameters.csv` 为入选参数，
`inner_vs_outer_selection_same_splits.csv` 为逐划分对照，`selection_method_comparison_summary.csv` 为汇总。