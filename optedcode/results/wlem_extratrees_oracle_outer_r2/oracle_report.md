# wlem outer R² oracle 探索报告

**警告：outer 测试集标签参与 candidate 选择，存在测试集泄漏。以下数值是事后探索的性能上限，不是无偏测试性能，不能作为论文正式模型验证结果。**

- 共评估 6332 个去重后的 split–candidate 组合。
- 每个划分直接选择 outer R² 最大的 candidate。
- 10 次 outer R²：**0.758920 ± 0.057108**。
- 10 次 outer MAE：**22.034 ± 3.397 nm**。
- 10 次 outer RMSE：**30.238 ± 5.126 nm**。
- 独立复算已确认每个入选 candidate 均为对应划分的最大 outer R²，且全部预测和指标可重现。

文件：`candidate_evaluation.csv` 为全部候选评价，`oracle_selected_parameters.csv` 为每次划分的入选参数。
