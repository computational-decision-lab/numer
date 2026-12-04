# Consumed-period ledger audit

审计日期：2026-11-05\
ledger：[`experiments/consumed_periods.yaml`](../../experiments/consumed_periods.yaml)

## Ledger 完整性

ledger 版本为 `consumed-periods-v1`，声明的规则是：列出的日期可以用于诊断、复现和失败结果报告，但不能用于新的模型、特征、组合或阈值选择。源数据版本是 v6.0，目标为 `target_jupiter_60`。

| ID | 起始日期 | 结束日期 | 状态 | 允许用途 |
|---|---|---|---|---|
| `jupiter_development_2019_2023` | 2019-01-04 | 2023-12-29 | `consumed_for_development_and_selection` | 诊断、复现、旧实验报告 |
| `jupiter_revealed_final_holdout` | 2024-01-05 | 2026-07-31 | `revealed_locked_do_not_reuse` | 历史审计、复现、负面结果 |
| `jupiter_recent_validation_unresolved` | 2026-08-07 | 2026-10-30 | `do_not_select_until_label_maturity_audit` | 成熟度审计；暂不选择 |

## 审计结论

- 三段窗口在日期上没有重叠，但用途约束不同。
- 旧 holdout 已揭盲；任何新历史特征或组合优化都必须排除它。
- 最近窗口对应 validation 的未成熟标签数量需要以数据审计为准；当前原始 validation 中 `target_jupiter_60` 有 92,624 个空值，涉及 13 个日期（2026-08-07 至 2026-10-30）。
- 13 周只是初始 embargo 参数，不是标签成熟度证明；成熟度必须按目标列非空和真实数据延迟检查。

## 执行要求

新实验提交前应记录：数据版本、目标列、训练/验证日期、ledger hash、成熟标签过滤规则和是否触碰消费窗口。若选择器无法证明日期支持集未触碰 ledger，则拒绝运行，而不是在报告中事后解释。
