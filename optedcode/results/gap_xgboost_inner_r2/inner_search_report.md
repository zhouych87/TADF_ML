# ΔEST XGBoost inner R² HPO 报告（无测试折泄漏）

## 协议

- 外层：沿用与六轮 oracle 完全相同的 10 折 GroupShuffleSplit 划分。
- 内层：每个外层训练折内 5 折确定性 GroupKFold，按 **inner 平均 R²** 选参；测试折**只做一次评估**，从不参与选择。
- 候选：每外层折 150 个随机采样候选 + 12 个六轮 oracle 冠军（各轮 top-2 固定候选，作泄漏对照）。
- 主机：node18；XGBoost 2.1.2。

## 结果对照（10 折均值 ± 标准差）

| 协议 | R² | MAE (eV) | RMSE (eV) |
|---|---:|---:|---:|
| **inner R² 选定（无偏估计）** | **0.342045** ± 0.264895 | 0.078956 | 0.110549 |
| oracle 冠军在 inner 协议下重评 | 0.481774 ± 0.229191 | — | — |
| inner 峰值候选（同协议上限参考） | 0.342045 ± 0.264895 | — | — |
| 六轮 oracle（测试折参与选择，乐观） | 0.619494 ± 0.195931 | — | — |

- 泄漏缺口：oracle − inner 选定 = **+0.277448**（六个轮次在同一批测试折上反复挑选造成的选择性乐观）。
- oracle 冠军在 inner 协议下平均 R² = 0.481774；其中 0/10 折仍被 inner 选择选中。

## 逐折对照

见 `inner_search_comparison.csv`（每折 inner R²、inner 选定与 oracle 的测试 R²、差值）。

## 文件

`inner_selected_parameters.csv` 为每折 inner 选定参数，`candidate_inner_ranking.csv` 为候选 inner R² 排名，
`inner_candidate_scores.csv` 为全部候选的 inner/outer 指标。