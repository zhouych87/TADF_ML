# ΔEST XGBoost outer R² oracle 探索报告

**警告：outer 测试集标签参与超参数选择，存在测试集泄漏。以下是事后探索的乐观结果，不是无偏测试性能或独立外部验证，不应作为论文确证性性能结论。**

- 运行主机：node18；Python 3.11.8；XGBoost 2.1.2。
- 数据：184 个唯一规范分子；RDKit 2D 描述符；10 个固定分子分组 80/20 划分。
- 共评估 4860 个 split–candidate 组合，每个划分 486 个；每折直接选择最大 outer R²。
- 10 次 outer R²：**0.569205 ± 0.216609**。
- 10 次 outer MAE：**0.065905 ± 0.012845 eV**。
- 10 次 outer RMSE：**0.088313 ± 0.020284 eV**。
- 独立复算已确认所有入选 candidate 均为对应划分的最大 outer R²，全部入选模型、预测、指标及输入/代码哈希可重现。

文件：`candidate_evaluation.csv` 为全部候选评价，`oracle_selected_parameters.csv` 为入选参数，
`outer_predictions.csv` 为逐样本预测，`validation_report.json` 为独立复算结果。
