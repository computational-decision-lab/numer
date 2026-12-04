# SEC PIT pipeline audit

审计日期：2026-11-05\
实现：`example-scripts/signals/sec_fundamental/`

## 当前能力

已有 SEC 管道包含本地采集、公司/股票映射、财报证据、PIT 特征计算、manifest 和测试。原始记录保留 CIK、accession、acceptance/first-seen 时间、source URI、文件 hash 和特征版本；PIT 规则要求 `available_at < prediction_date`。SEC 测试集最近一次记录为 **54 passed**。

已有研究 cohort 主要来自 Signals 和小规模 US 股票集合，包含收入、毛利润、现金流/DEI 等基本面证据。它可以支持数据工程复盘和特征提取验证，但不能直接证明 Classic Unity 全股票池的增量价值。

## 未通过的关键门槛

- 尚未完成 `numerai_ticker → 历史 ticker/FIGI → CIK` 的 Classic 全覆盖审计。
- 尚未证明退市、并购、换代码、非美国公司和证券级别变化都能在目标日期正确映射。
- Signals cohort 的离线结果不能称为 Classic 的 NCORR/NMMC 结果。
- hosted Model Upload 不应依赖互联网下载 SEC；需要 SEC 的模型必须走外部服务器 hybrid 通道，并单独使用模型 ID 和成绩记录。
- 财报文本抽取可以由 LLM 做结构化标注，但预测权重仍需传统模型和 OOF 验证，不能把 LLM 直接输出当成 Alpha。

## 下一步验证

1. 对 Unity v6 validation 的完整 ticker/date 集合生成覆盖矩阵，记录缺失原因。
2. 对 Revenue、Gross Profit、Cash Flow、Accrual Quality、Event 五组特征分别建立 PIT 快照和 lineage。
3. 只在成熟标签和未消费开发窗口上生成 OOF，先报告覆盖率、单特征/特征族 CORR 与 BMC proxy。
4. 证明对 Unity Core 有稳定的增量后，再考虑 hybrid 组合；否则保留为研究工厂，不进入生产。

## 生产分界

Unity Core 可以在没有外部网络的 hosted runtime 中独立验证。Unity+SEC 需要自己的数据更新、失败恢复、预测 hash 和人工批准的 API 提交通道。两者不可共用一个隐含的部署假设。
