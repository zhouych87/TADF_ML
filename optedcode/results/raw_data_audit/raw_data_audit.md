# 原始 SMILES 与目标值审计

原始 CSV 未被修改。SMILES 仅去除字符串两端的 Unicode 空白后解析；无效字符串不做化学猜测式修复。

## λem

- 原始 212 行；有效 SMILES 212 行；无效 0 行。
- 有效且目标有限的不同规范分子 192 个；重复组 20 组；重复额外行 20 行。
- 同一规范分子对应不同目标值的重复组 7 组。
- 目标范围：371.0–693.0。

冲突目标组：
- CSV 行 [4, 32]，目标 [541.0, 586.0]，规范 SMILES `O=C(c1ccc(N2c3ccccc3Oc3ccccc32)cc1)c1cccc(C(=O)c2ccc(N3c4ccccc4Oc4ccccc43)cc2)c1`。
- CSV 行 [12, 184]，目标 [472.0, 476.0]，规范 SMILES `c1ccc(-c2nc(-c3ccccc3)nc(-c3ccc(N4c5ccccc5C(c5ccccc5)(c5ccccc5)c5ccccc54)cc3)n2)cc1`。
- CSV 行 [49, 89]，目标 [608.0, 612.0]，规范 SMILES `N#Cc1cc(N2c3ccccc3Oc3ccccc32)c(N2c3ccccc3Oc3ccccc32)cc1C#N`。
- CSV 行 [50, 90]，目标 [628.0, 605.0]，规范 SMILES `N#Cc1cc(N2c3ccccc3Sc3ccccc32)c(N2c3ccccc3Sc3ccccc32)cc1C#N`。
- CSV 行 [51, 88]，目标 [594.0, 557.0]，规范 SMILES `CC1(C)c2ccccc2N(c2cc(C#N)c(C#N)cc2N2c3ccccc3C(C)(C)c3ccccc32)c2ccccc21`。
- CSV 行 [52, 86]，目标 [610.0, 595.0]，规范 SMILES `c1ccc2c(c1)Oc1ccccc1N2c1ccc2c(ccc3nc4ccc5cc(N6c7ccccc7Oc7ccccc76)ccc5c4nc32)c1`。
- CSV 行 [53, 87]，目标 [600.0, 592.0]，规范 SMILES `COc1ccc(N(c2ccc(OC)cc2)c2ccc3c(ccc4nc5ccc6cc(N(c7ccc(OC)cc7)c7ccc(OC)cc7)ccc6c5nc43)c2)cc1`。

## ΔEST

- 原始 205 行；有效 SMILES 190 行；无效 15 行。
- 有效且目标有限的不同规范分子 171 个；重复组 19 组；重复额外行 19 行。
- 同一规范分子对应不同目标值的重复组 7 组。
- 目标范围：-0.39–0.82。

无效 SMILES 的原始位置：

| CSV 行号 | 原始零基索引 | 输入 |
|---:|---:|---|
| 2 | 0 | `B12C3=C(C=CC(=C3)C(C)(C)C)N(C4=C1C(=CC=C4)N(C5=C2C=C(C=C5)C(C)(C)C)C6=CC=C(C=C6)C(C)(C)C)C7=CC=C(C=C7)C(C)(C)C??` |
| 55 | 53 | `CC1(C2=CC=CC=C2N(C3=CC=CC=C31)C4=CC=C(C=C4)S(=O)(=O)C5=CC=C(C=C5)N6C7=CC=CC=C7C(C8=CC=CC=C86)(C)C)C?` |
| 56 | 54 | `CC1(C2=CC=CC=C2N(C3=CC=CC=C31)C4=CC=C(C=C4)C5=NC(=NC(=N5)C6=CC=CC=C6)C7=CC=CC=C7)C??` |
| 57 | 55 | `CC(C)(C)C1=CC2=C(C=C1)N(C3=C2C=C(C=C3)C(C)(C)C)C4=C(C(=C(C(=C4C#N)N5C6=C(C=C(C=C6)C(C)(C)C)C7=C5C=CC(=C7)C(C)(C)C)N8C9=C(C=C(C=C9)C(C)(C)C)C1=C8C=CC(=C1)C(C)(C)C)N1C2=C(C=C(C=C2)C(C)(C)C)C2=C1C=CC(=C2)C(C)(C)C)C#N??` |
| 58 | 56 | `B12C3=CC=CC=C3N(C4=C1C(=CC=C4)N(C5=CC=CC=C25)C6=CC=CC=C6)C7=CC=CC=C7??` |
| 59 | 57 | `B12C3=C(C=C(C=C3)C4=CC=CC=C4)N(C5=CC=CC(=C51)N(C6=C2C=CC(=C6)N(C7=CC=CC=C7)C8=CC=CC=C8)C9=CC=CC=C9)C1=CC=CC(=C1)C1=CC=CC=C1??` |
| 60 | 58 | `B1(C2=CC(=CC3=C2N(C4=C1C=C(C=C4)C)C5=C(B3C6=C(C=CC=C6C)C)C=C(C=C5)C)C)C7=C(C=CC=C7C)C??` |
| 61 | 59 | `B1(C2=CC(=CC3=C2N(C4=C1C=C(C=C4)C)C5=C(B3C6=C(C=C(C=C6C(C)C)C(C)C)C(C)C)C=C(C=C5)C)C)C7=C(C=C(C=C7C(C)C)C(C)C)C(C)C??` |
| 62 | 60 | `B12C3=CC=CC=C3N(C4=C1C(=CC(=C4)N(C5=CC=CC=C5)C6=CC=CC=C6)N(C7=CC8=C(B9C1=CC=CC=C1N(C1=C9C(=CC(=C1)N(C1=CC=CC=C1)C1=CC=CC=C1)N8C1=CC=CC=C1)C1=CC=CC=C1)C=C27)C1=CC=CC=C1)C1=CC=CC=C1??` |
| 71 | 69 | `C1=CC=C2C(=C1)C3=CC=CC=C3N2C4=CC(=C(C(=C4N5C6=CC=CC=C6C7=CC=CC=C75)C#N)N8C9=CC=CC=C9C1=CC=CC=C18)N1C2=CC=CC=C2C2=CC=CC=C21??` |
| 72 | 70 | `CC(C)(C)C1=CC2=C(C=C1)N(C3=C2C=C(C=C3)C(C)(C)C)C4=CC(=C(C(=C4N5C6=C(C=C(C=C6)C(C)(C)C)C7=C5C=CC(=C7)C(C)(C)C)C#N)N8C9=C(C=C(C=C9)C(C)(C)C)C1=C8C=CC(=C1)C(C)(C)C)N1C2=C(C=C(C=C2)C(C)(C)C)C2=C1C=CC(=C2)C(C)(C)C??` |
| 73 | 71 | `C1=CC=C2C(=C1)C3=CC=CC=C3N2C4=C(C(=C(C(=C4N5C6=CC=CC=C6C7=CC=CC=C75)N8C9=CC=CC=C9C1=CC=CC=C18)N1C2=CC=CC=C2C2=CC=CC=C21)N1C2=CC=CC=C2C2=CC=CC=C21)C#N??` |
| 74 | 72 | `CC(C)(C)C1=CC2=C(C=C1)N(C3=C2C=C(C=C3)C(C)(C)C)C4=C(C(=C(C(=C4N5C6=C(C=C(C=C6)C(C)(C)C)C7=C5C=CC(=C7)C(C)(C)C)N8C9=C(C=C(C=C9)C(C)(C)C)C1=C8C=CC(=C1)C(C)(C)C)N1C2=C(C=C(C=C2)C(C)(C)C)C2=C1C=CC(=C2)C(C)(C)C)N1C2=C(C=C(C=C2)C(C)(C)C)C2=C1C=CC(=C2)C(C)(C)C)C#N??` |
| 75 | 73 | `C1=CC=C(C=C1)C2=C(C(=NC(=C2C#N)N3C4=CC=CC=C4C5=CC=CC=C53)N6C7=CC=CC=C7C8=CC=CC=C86)C#N??` |
| 76 | 74 | `C1=CC=C(C=C1)N2C3=CC=CC=C3C4(C5=CC=CC=C52)C6=C(C=CC(=C6)C#N)C7=C4C=C(C=C7)C#N??` |

冲突目标组：
- CSV 行 [14, 177]，目标 [0.28, 0.133]，规范 SMILES `c1ccc(-c2nc(-c3ccccc3)nc(-c3ccc(N4c5ccccc5C(c5ccccc5)(c5ccccc5)c5ccccc54)cc3)n2)cc1`。
- CSV 行 [17, 28]，目标 [0.09, 0.0939]，规范 SMILES `O=S(=O)(c1ccc(N2c3ccccc3N(c3ccccc3)c3ccccc32)cc1)c1ccc(N2c3ccccc3N(c3ccccc3)c3ccccc32)cc1`。
- CSV 行 [44, 90]，目标 [0.1633, 0.16]，规范 SMILES `N#Cc1cc(N2c3ccccc3Oc3ccccc32)c(N2c3ccccc3Oc3ccccc32)cc1C#N`。
- CSV 行 [45, 91]，目标 [0.0633, 0.06]，规范 SMILES `N#Cc1cc(N2c3ccccc3Sc3ccccc32)c(N2c3ccccc3Sc3ccccc32)cc1C#N`。
- CSV 行 [46, 89]，目标 [0.2733, 0.27]，规范 SMILES `CC1(C)c2ccccc2N(c2cc(C#N)c(C#N)cc2N2c3ccccc3C(C)(C)c3ccccc32)c2ccccc21`。
- CSV 行 [47, 87]，目标 [0.0235, 0.02]，规范 SMILES `c1ccc2c(c1)Oc1ccccc1N2c1ccc2c(ccc3nc4ccc5cc(N6c7ccccc7Oc7ccccc76)ccc5c4nc32)c1`。
- CSV 行 [48, 88]，目标 [0.1935, 0.19]，规范 SMILES `COc1ccc(N(c2ccc(OC)cc2)c2ccc3c(ccc4nc5ccc6cc(N(c7ccc(OC)cc7)c7ccc(OC)cc7)ccc6c5nc43)c2)cc1`。

## 后续处理原则

- 无效 SMILES 不进入三维生成或建模；所有排除均可按原始行号追溯。
- 有效重复测量保留，不擅自平均不同实验值；同一规范分子的记录在内层和外层划分中始终同组。
- 规范 SMILES 只确认分子图一致，不证明文献来源、实验条件或测量等价。
