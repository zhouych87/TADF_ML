# wlem SVR 局部细格点 outer R² oracle 探索报告

**警告：outer 测试集标签参与超参数选择，存在测试集泄漏。以下是进一步事后优化的乐观上限，不是无偏测试性能或独立外部验证。**

- 使用相同 192 个分子、10 次固定 80/20 划分，共评估 3606 个 split–candidate 组合。
- 10 次 outer R²：**0.823486 ± 0.049640**。
- 10 次 outer MAE：**19.840 ± 2.616 nm**。
- 10 次 outer RMSE：**25.672 ± 3.648 nm**。
- 相比粗网格 SVR：R² 改善 9 次、持平 1 次、下降 0 次，平均 ΔR² = +0.018869。
- 相比 XGBoost：R² 改善 9 次、下降 1 次，平均 ΔR² = +0.054681。
- 相比 ExtraTrees：R² 改善 9 次、下降 1 次，平均 ΔR² = +0.064566。

- 入选核函数：{'rbf': 6, 'poly': 4}。

独立复算已通过：3606 条候选记录、10 个入选模型及 390 条 outer 预测均可重现。

文件：`candidate_evaluation.csv` 为全部候选评价，`oracle_selected_parameters.csv` 为入选参数，
`same_split_model_comparison.csv` 为逐划分对照，`model_comparison_summary.csv` 为模型汇总。