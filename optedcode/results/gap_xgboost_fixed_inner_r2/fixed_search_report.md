# ΔEST XGBoost 跨折聚合固定配置 inner R² 报告

## 协议

- 选参：150 个采样候选各自在 10 个外层折上的 inner CV R² 取**均值**，选全局最高的一个固定配置（只用训练数据，测试标签不参与）。
- 评估：固定配置在每个外层训练折重训，测试折各评估一次。
- 主机：node18；XGBoost 2.1.2。

## 选定的固定配置

- pooled inner R² = 0.244745（10 折均值），最差单折 inner = 0.109411。
- 参数：JSON 见 `pooled_inner_candidate_ranking.csv` 首行。

## 结果对照（10 折均值 ± 标准差）

| 协议 | R² | MAE (eV) | RMSE (eV) |
|---|---:|---:|---:|
| **跨折聚合固定配置（无偏）** | **0.439487** ± 0.262090 | 0.074234 | 0.101211 |
| 逐折 inner 选择 | 0.342045 ± 0.264895 | — | — |
| 六轮 oracle（测试折参与选择） | 0.619494 ± 0.195931 | — | — |

- 固定配置相对逐折 inner 选择：+0.097441（选择稳定性带来的诚实增益）。
- 相对 oracle 的泄漏缺口：+0.180007。

## 文件

`fixed_vs_persplit_comparison.csv` 为逐折对照，`pooled_inner_candidate_ranking.csv` 为聚合排名，
`fixed_predictions.csv` 为全部预测。