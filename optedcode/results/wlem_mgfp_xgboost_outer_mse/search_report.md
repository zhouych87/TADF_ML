# λem MGFP (Morgan/ECFP radius 1-3, 1024-bit) + XGBoost outer-test MSE（oracle，存在测试标签泄漏） HPO 报告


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
| outer R² | 0.759099 | 0.063461 |
| outer MAE (nm) | 22.430013 | 4.368013 |
| outer RMSE (nm) | 30.201152 | 5.789656 |
| outer MSE (nm²) | 942.277710 | 329.950735 |
| 选定目标 MSE (nm²) | 942.277710 | 329.950735 |

- 共评价 1500 条 split–candidate 记录。
- 独立验证：入选候选、预测和指标均已复算通过；输入与代码哈希一致。

## 文件

- `selected_parameters.csv`：每折入选参数与表示设置。
- `search_summary.csv`：汇总指标。
- `candidate_search_ranking.csv`：按跨折平均选择 MSE 排名的候选。
- `outer_predictions.csv`：入选模型逐样本预测。
- `validation_report.json`：独立复算结果。
