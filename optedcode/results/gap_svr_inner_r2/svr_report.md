# ΔEST SVR inner-R² 嵌套调参报告

## 流程

- 184 个唯一规范分子，RDKit 2D 描述符；外层 10 个固定分子分组 80/20 划分（与 inner-R² XGBoost 运行同折）。
- 每个外层训练折内做 5 折确定性 GroupKFold；候选按**内层平均 R²** 排名，获胜者只在最终外层测试折上评估一次。
- 每折 150 个确定性随机候选（SVR 的 kernel/C/epsilon/gamma/degree/coef0 + 筛选方法/k/相关性阈值）。
- 外层测试标签不进入任何选择环节；运行主机 node18。

## 结果（10 折均值 ± 标准差）

- outer R²：**0.166702 ± 0.233716**
- outer MAE：**0.087313 ± 0.017010 eV**
- outer RMSE：**0.127586 ± 0.029567 eV**
- 入选候选的内层平均 R²：0.162758 ± 0.101070

## 入选参数分布

- kernel：{'rbf': 8, 'poly': 2}
- 筛选方法：{'extra_trees': 7, 'f_regression': 2, 'mutual_info': 1}
- 逐折参数见 `svr_selected_parameters.csv`。

## 同折对照

同协议 XGBoost inner-R2 对照：R² = 0.342045 ± 0.264895，平均 ΔR²(SVR−XGB) = -0.175344。

## 解释边界

该流程消除了本轮调参对 outer 测试折的泄漏，但仍是同一数据集上的随机分子级评估，不是骨架分离或独立外部验证。
