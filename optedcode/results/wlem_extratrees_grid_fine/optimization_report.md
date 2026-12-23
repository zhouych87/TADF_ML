# wlem ExtraTrees 格点优化报告

## 相同 10 个外层划分的测试表现

数值为均值 ± 样本标准差；MAE 和 RMSE 单位为 nm。

| 方法 | Test R² | Test MAE | Test RMSE |
|---|---:|---:|---:|
| Original nested ensemble | 0.690453 ± 0.084895 | 24.642 ± 4.304 | 34.210 ± 6.314 |
| Fixed ExtraTrees | 0.724251 ± 0.070825 | 23.376 ± 4.398 | 32.347 ± 5.897 |
| Random-focused ExtraTrees | 0.699484 ± 0.075103 | 24.211 ± 4.393 | 33.782 ± 6.294 |
| Coarse-grid ExtraTrees | 0.715027 ± 0.080550 | 23.503 ± 4.351 | 32.796 ± 6.397 |
| Fine-grid ExtraTrees | 0.709587 ± 0.085255 | 23.623 ± 4.417 | 33.059 ± 6.496 |

## 细格点相对各方法的逐划分 R² 对照

- 对比 Original nested ensemble：改善 8 次，相同 0 次，下降 2 次；平均 ΔR² = +0.019133。
- 对比 Fixed ExtraTrees：改善 5 次，相同 0 次，下降 5 次；平均 ΔR² = -0.014664。
- 对比 Random-focused ExtraTrees：改善 7 次，相同 0 次，下降 3 次；平均 ΔR² = +0.010102。
- 对比 Coarse-grid ExtraTrees：改善 2 次，相同 4 次，下降 4 次；平均 ΔR² = -0.005440。

## 结论

按 10 次测试 R² 平均值，当前最高的是 **Fixed ExtraTrees**，不是细格点模型。细格点仅改善部分划分，不能据最高单次测试 R² 宣称整体优化成功。

所有 ExtraTrees 聚焦与格点搜索均在查看此前结果后开展，且重复使用相同外层划分；这些结果属于事后模型优化比较，不是独立外部验证。

完整逐次指标见 `same_split_metrics_all_models.csv`，汇总见 `model_comparison_summary.csv`，细格点参数见 `fine_selected_parameters.csv`。