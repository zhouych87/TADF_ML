# 无效 SMILES 保守修复报告

原始表共 205 行；15 行仅因尾随 `?` 无法解析。删除这些尾随符号后，205／205 行均通过 RDKit 解析。未修改原子、键、电荷、立体化学或任何目标值，原始 CSV 保持不变。

| 原 CSV 行 | 删除末尾 ? 数 | 发射表相同规范分子行 | 已有能隙表相同规范分子行 | 证据 |
|---:|---:|---|---|---|
| 2 | 2 | 7 | — | exact_repaired_string_match_in_emission_table |
| 55 | 1 | 18 | 20 | canonical_structure_match_in_emission_table |
| 56 | 2 | 185 | 178 | exact_repaired_string_match_in_emission_table |
| 57 | 2 | — | — | RDKit_syntax_repair_only |
| 58 | 2 | 59 | — | exact_repaired_string_match_in_emission_table |
| 59 | 2 | 60 | — | exact_repaired_string_match_in_emission_table |
| 60 | 2 | 61 | — | exact_repaired_string_match_in_emission_table |
| 61 | 2 | 62 | — | exact_repaired_string_match_in_emission_table |
| 62 | 2 | 63 | — | exact_repaired_string_match_in_emission_table |
| 71 | 2 | 72 | — | exact_repaired_string_match_in_emission_table |
| 72 | 2 | 73 | — | exact_repaired_string_match_in_emission_table |
| 73 | 2 | 74 | — | exact_repaired_string_match_in_emission_table |
| 74 | 2 | 75 | — | exact_repaired_string_match_in_emission_table |
| 75 | 2 | 76 | — | exact_repaired_string_match_in_emission_table |
| 76 | 2 | — | — | RDKit_syntax_repair_only |

修复后共有 184 个不同规范分子，重复组 21 组，冲突目标组 9 组。

- 修复行 55 与原能隙表行 [20] 为同一规范分子；目标分别为 0.08 与 ['0.09']。目标是否不同：True。这些记录不按独立分子处理，也不擅自平均。
- 修复行 56 与原能隙表行 [178] 为同一规范分子；目标分别为 0.046 与 ['0.062']。目标是否不同：True。这些记录不按独立分子处理，也不擅自平均。

逐条原始／修复 SMILES 和规范化结构见 `SMILES_repair_audit.csv`。没有发射表参照的两行仅表示语法修复成功，不代表已独立确认化合物身份。
