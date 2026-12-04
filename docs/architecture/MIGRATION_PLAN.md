# Migration Plan：从现有研究到 Adaptive Alpha System

## Gate 0 — Tournament contract

`config/tournament_contracts/unity_v6_research_20261105.yaml` 是当前研究合同；其 `effective_status` 仍是 `unverified_for_live_cutover`。在正式 v6 轮次出现前，不训练发布候选、不把历史 payout 写入目标函数。`config/tournament_contract.yaml` 保留为兼容入口。

## Gate 1 — Data governance

完成 v6 文件 hash、schema、目标成熟度、benchmark/neutralizer 覆盖检查。保留原始数据并写 manifest。对 2026-08-07 以后目标执行成熟度过滤，不能把最新未成熟标签当作负值或完整测试。

## Gate 2 — Unity historical features

先用 medium feature set 和未锁定开发窗口运行四类严格历史变换：52 周自身排名、13/52 周均值差、距 52 周高点周数、特征陈旧周数。每个输出保留版本、源 hash、窗口和缺失策略；通过合成测试后再进行规模测试。

## Gate 3 — Core baseline

在相同 `(date, ticker)` 支持上比较 official benchmark、Ridge、LightGBM、MLP。只用成熟目标和允许的开发区间；报告 NCORR/NMMC unavailable 时必须明确标注，不以 BMC 替代。

## Gate 4 — OOF and incremental alpha

各 base model 生成真正 OOF 预测，写入统一 Parquet store；先做 100/0、90/10、80/20、70/30 固定组合，再考虑 Ridge stacking。元模型只读 OOF，旧 holdout 不参与权重选择。

## Gate 5 — SEC satellite

Revenue、Gross Profit、Cash Flow、Earnings Quality、Events 分组分别验证；Classic key coverage、PIT lineage 和增量贡献通过后才能进入 hybrid 候选。Signals 结果只能作为研究先验。

## Gate 6 — Production

Unity Core 与 Unity+SEC 使用独立模型 ID 和记录。Core 走 hosted upload；SEC hybrid 在外部服务器生成并只使用明确授权的 API 提交。先 dry-run、golden prediction 和无押注纸面记录，任何上传/提交/押注都保持手动批准。
