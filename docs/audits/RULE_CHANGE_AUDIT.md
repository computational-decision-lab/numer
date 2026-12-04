# Rule and data-cutover audit

审计日期：2026-11-06（本地文件和公开 API 只读核验）\
最新快照：[`release_status_20261106.json`](../../storage/architecture/release_status_20261106.json)；前一份对照快照：[`release_status_20261105_latest.json`](../../storage/architecture/release_status_20261105_latest.json)

## 结论

截至 2026-11-06 00:17:45 CST 的只读快照，v6/Jupiter 仍是**研究合同**，不是已经确认的线上合同。公开 API 返回的当前轮次为 **1392**，目标仍为 `target_ender_60`；收益评分仍是 `correlation_60`（倍数 3）和 `meta_model_contribution_60`（倍数 15）。v6 release gate 为 false，原因包括尚未观测到切换后的新轮次、当轮目标不匹配 `target_jupiter_60`，以及本次未认证查询没有新鲜返回 v6 上传版本和运行时列表。

这不否定本地 v6 数据的完整性，只说明两件事必须分开记录：

1. 本地研究数据合同是 `v6.0 + target_jupiter_60`。
2. 真实参赛合同由当前轮次 API 决定，在切换后必须重新读取。

## 证据矩阵

| 检查 | 观察结果 | 证据 | 决策影响 |
|---|---|---|---|
| 当前轮次 | 1392 | `release_status_20261105_latest.json` | 不能把 v6 研究结果称为当前轮成绩 |
| 当前目标 | `target_ender_60` | 同上 | Ender 与 Jupiter 管道继续隔离 |
| 当前 payout | 3×`correlation_60` + 15×`meta_model_contribution_60` | 同上 | 不把历史倍数硬编码到 v6 研究目标 |
| v6 研究目标 | `target_jupiter_60` | `config/tournament_contracts/unity_v6_research_20261105.yaml` | v6 数据只用于迁移和研究 |
| v6 release gate | false | `gates` 字段 | 不上传、不提交、不押注 |
| v6 数据版本/运行时 | 本次未认证查询未新鲜核验 | `runtime_confirmation=requires_authenticated_read_only_query` | 需用户授权的认证只读查询或官方新轮次信息 |

## 当前合同与规则的边界

- `features.json`、train/validation 和本地 benchmark 证明了本地 v6 快照存在；它们不能证明当前轮次已经采用 v6。
- `target` 的别名不能替代显式目标列。研究固定使用 `target_jupiter_60`，旧轮次的 `target_ender_60` 不作为替代标签。
- 本地 `competition/scoring.py` 可以计算 CORR 和 BMC proxy，但没有官方 Meta Model 输入，不能据此声称 NMMC。
- Neutral Churn、NCORR、NMMC 和 payout 公式必须以实际有效轮次的官方配置为准；不得把公告示例公式永久写死。
- 本次审计没有上传模型、提交预测、押注、读取钱包或修改账户。

## 切换后的 release gate

在任何生产动作前，必须重新记录：

1. 新轮次已在切换日期后开放。
2. 当前轮次目标和 v6 数据版本明确匹配。
3. `roundScoreConfigs` 的 payout、窗口、数据延迟和 lag。
4. 官方 neutralizer、Meta Model 和可用上传运行时。
5. 模型的特征顺序、预测文件和 Python 运行时 golden test。

以上条件未全部满足时，项目状态保持 `research_ready_but_not_production_ready`。
