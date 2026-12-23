# λem RDKit 2D descriptors + XGBoost outer-test MSE（oracle，存在测试标签泄漏） HPO 报告


**警告：outer MSE 直接用于选参，存在测试集泄漏；以下性能是乐观的事后探索上限，不是无偏测试性能或独立外部验证。**

## 协议

- 目标：λem（emission），192 个唯一规范分子，单位 nm。
- 外层：沿用 10 个固定分子分组 80/20 划分；每个候选配置在同一划分上比较。
- 候选：每个外层划分 150 个确定性随机候选，全部候选共享同一候选清单。
- 特征选择：f_regression / mutual_info / extra_trees，均在训练折内重新拟合。
- 模型：XGBoost（reg:squarederror）。
- 主机：node18；XGBoost 2.1.2。

## 结果（10 个外层划分均值 ± 样本标准差）

| 指标 | 均值 | 标准差 |
|---|---:|---:|
| outer R² | 0.780868 | 0.059472 |
| outer MAE (nm) | 21.203475 | 3.581659 |
| outer RMSE (nm) | 28.818210 | 5.296271 |
| outer MSE (nm²) | 855.734679 | 290.248683 |
| 选定目标 MSE (nm²) | 855.734679 | 290.248683 |

- 共评价 1500 条 split–candidate 记录。
- 独立验证：入选候选、预测和指标均已复算通过；输入与代码哈希一致。

## 文件

- `selected_parameters.csv`：每折入选参数与表示设置。
- `search_summary.csv`：汇总指标。
- `candidate_search_ranking.csv`：按跨折平均选择 MSE 排名的候选。
- `outer_predictions.csv`：入选模型逐样本预测。
- `validation_report.json`：独立复算结果。
