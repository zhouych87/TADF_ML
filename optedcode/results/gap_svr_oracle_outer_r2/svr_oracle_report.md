# ΔEST SVR outer R² oracle 探索报告

**警告：outer 测试集标签参与超参数选择，存在测试集泄漏。以下是事后探索的乐观结果，不是无偏测试性能或独立外部验证，不应作为论文确证性性能结论。**

- 运行主机：node18；Python 3.11.8；scikit-learn 1.4.1.post1。
- 数据：184 个唯一规范分子；RDKit 2D 描述符；10 个固定分子分组 80/20 划分（与之前所有运行同折）。
- 每折 500 个确定性随机候选（ParameterSampler, sample_seed=20351209），共 5000 条 split–candidate 记录；每折直接选择最大 outer R²。
- 10 次 outer R²：**0.496257 ± 0.185421**。
- 10 次 outer MAE：**0.070326 ± 0.015684 eV**。
- 10 次 outer RMSE：**0.097919 ± 0.022933 eV**。
- 入选 kernel 分布：{'poly': 4, 'rbf': 6}；入选筛选方法分布：{'mutual_info': 6, 'f_regression': 1, 'extra_trees': 3}。
- 同折对照（无泄漏 SVR inner-R²）：outer R² = 0.166702 ± 0.233716，平均 ΔR²(oracle − inner) = 0.329555。
- 独立复算已确认候选清单确定性一致、所有入选 candidate 均为对应划分的最大 outer R²，全部入选模型、预测、指标及输入/代码哈希可重现。

文件：`candidate_evaluation.csv` 为全部候选评价，`svr_oracle_selected_parameters.csv` 为入选参数，
`svr_oracle_vs_svr_inner_r2_same_splits.csv` 为同折对照，`outer_predictions.csv` 为逐样本预测，
`validation_report.json` 为独立复算结果。
