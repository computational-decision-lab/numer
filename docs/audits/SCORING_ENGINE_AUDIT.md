# Scoring engine audit

审计日期：2026-11-05\
实现：[`competition/scoring.py`](../../competition/scoring.py)

## 已实现的能力

当前评分模块提供：

- 在显式 prediction/benchmark/target 支持集上逐日期计算 Numerai CORR。
- 计算相对于命名 benchmark 的 BMC contribution。
- 计算 prediction 与 benchmark 的 Spearman 相似度诊断。
- 汇总均值、标准差、Sharpe、最大回撤、覆盖率和最近 200 个日期。
- 对逐日期差值进行移动块 bootstrap。
- 严格拒绝重复 key、缺失 benchmark、日期错位、非有限值和未成熟目标。

## 明确的边界

| 指标 | 本地状态 | 解释 |
|---|---|---|
| CORR | 可复现 | 目标列和实现必须匹配当前合同 |
| BMC/NBMC proxy | 可复现（若 benchmark 齐全） | 只代表相对命名 benchmark 的离线贡献 |
| NCORR | 未实现官方适配器 | 需要当前轮次 neutralizer 和配置 |
| NMMC | 不可从本地 benchmark 推出 | 需要对应时期官方 Meta Model；不得用 BMC/NBMC 冒充 |
| Neutral Churn | 未实现官方 post-neutralization 版本 | 需要对应 neutralizer、前一轮预测和有效规则 |
| payout | 不硬编码 | 由当前 `roundScoreConfigs` 决定 |

## 当前 API 约束

最新只读快照的轮次 1392 仍使用 `target_ender_60`、`correlation_60` 和 `meta_model_contribution_60`。本地 v6 合同使用 `target_jupiter_60`，所以不能把两套分数拼在一个报告中。v6 切换后应新增版本化 score adapter，保存 round number、配置 hash、neutralizer hash 和 Meta Model 来源。

## 验收条件

评分引擎达到生产研究门槛前，必须有：

1. 官方当前轮次的目标、neutralizer 和评分配置。
2. 对同一轮官方示例或 resolved score 的逐日期复算对照。
3. 明确区分 NCORR、NMMC、NBMC proxy 和普通 CORR。
4. 成熟目标过滤、覆盖率和 key 唯一性检查。
5. 任何 churn penalty 只在确认 Classic 规则后实现，不能把其他比赛或公告示例公式直接移植。

在这些输入可用前，评分模块的状态是 `partial`，不是生产就绪。
