# Unity v6 多模型基准报告

状态：**公平多模型基准已完成；尚未达到生产验收**\
生成日期：2026-11-06\
目标：`target_jupiter_60`\
数据版本：本地 Unity v6.0 研究快照

## 结论

现有证据足以建立新的研究基线，但不足以选择生产模型或宣称线上竞争优势。
在相同的 medium scale OOF 支持上，`scale_winner` LightGBM 优于 `scale_ridge`；它的总体 BMC proxy 为正，但第一个时间折的 BMC proxy 为负，说明增量贡献并不稳定。小规模相同支持上的 Torch MLP 是神经候选中最强的平均 CORR/BMC proxy，但它和树模型没有在同一股票支持上比较。2026-11-07 已补充与树模型相同支持的 TabM 对照：它的差异足够大，但配对增量区间跨零，仍不能用于 Alpha 选择。

本报告中的 `BMC` 是相对于本地 `lgbm_jupiter_60` benchmark 的离线代理。它不是官方 `NMMC`。当前本地没有匹配的官方 NCORR、NMMC、neutralizer 和有效轮次评分配置，因此这些指标标记为 unavailable，而不是用 BMC 代替。

## 数据和验证合同

| 项目 | 约束 |
|---|---|
| 目标 | 显式使用 `target_jupiter_60` |
| 特征 | 数值 Unity 特征；`feature_country` 排除在数值模型之外 |
| 验证 | expanding walk-forward；验证前保留 13 个 era embargo |
| 时间折 | fold 0：era 836–939；fold 1：era 940–1096 |
| 研究窗口 | 2019–2023 开发窗口；已列入 consumed ledger |
| 目标成熟度 | 日期级审计确认完整标签截至 2026-07-31；2026-08-07 至 2026-10-30 截面未完整，未用于选择 |
| 锁定留出 | 2024-01-05–2026-07-31 已揭盲，禁止重新选择模型、特征或权重 |
| 评分 | CORR/BMC proxy、每 era 统计、Sharpe、回撤；NCORR/NMMC/Neutral Churn 尚未本地复现 |

不同表格之间的行数和股票支持不完全相同。因此只能在明确相同 support 的行内比较；不能把小规模 TabM 或神经结果与 medium scale 树结果直接排名。

## 基准结果

| 模型 | 特征支持 | OOF 行数 | eras | CORR mean | BMC proxy mean | BMC proxy last 200 | 与 benchmark 的平均相似度 | 解释 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 官方 `lgbm_jupiter_60` | medium scale support | 534,528 | 261 | 0.039187 | 0.000000 | 0.000000 | 1.000000 | 参考预测；BMC 对自身按定义为 0 |
| LightGBM `scale_winner` | medium / 350 features | 534,528 | 261 | 0.016898 | 0.001823 | 0.003532 | 0.380339 | 树基准；fold 0 BMC 为 -0.003192，fold 1 为 0.005145 |
| Ridge `scale_ridge` | medium / 350 features | 534,528 | 261 | 0.011394 | 0.000380 | 0.001601 | 0.288779 | 线性控制；增量更弱 |
| Torch MLP `r1_cpu1_mlp` | small / 100 features | 267,264 | 261 | 0.010154 | 0.004009 | 0.003537 | 0.151967 | 小支持上的神经候选；不能直接与 scale 结果比较 |
| Torch ResNet `r1_cpu1_resnet` | small / 100 features | 267,264 | 261 | 0.006115 | 0.002824 | 0.004022 | 0.104166 | 近期 BMC 较好，但总体 CORR 较低 |
| TabM full support | medium / 350 numeric features | 534,528 | 261 | 0.012153 | 0.002873 | 0.003906 | 0.244241 | 4 heads、2 folds、2 epochs；配对 BMC 区间跨零 |
| TabM-style smoke（历史记录） | small / 100 features | 30,720 | 30 | 0.008859 | 0.002193 | 0.002193 | 0.097436 | 仅验证实现 |

官方 benchmark 的 medium-support CORR 是在 `scale_winner` 的精确 OOF 行上重新对齐计算的；小规模旧表中的 benchmark CORR 为 0.037057。两个数字的 support 不同，不能混用。

## 稳定性和独立贡献诊断

### LightGBM scale winner

- 总体 261 个 OOF era 的 BMC proxy 均值为 `0.001823`，最近 200 个 era 为 `0.003532`。
- fold 0（era 836–939）BMC proxy 为 `-0.003192`，fold 1（era 940–1096）为 `0.005145`。正贡献主要来自后一个折，不能称为跨时期稳定。
- 与 benchmark 的平均相似度约 `0.3803`；正 BMC proxy 说明它并非简单复制 benchmark，但不证明有官方 Meta Model 增量贡献。
- 下一步应在冻结的相同 support 上评估历史特征变换和小规模预注册 blend，而不是继续扩大树的参数搜索。

### Ridge control

Ridge 在相同 medium support 上的 CORR、总体 BMC proxy 和最近 200-era BMC proxy 都低于 `scale_winner`。它保留为线性控制组，用于判断非线性和特征变换是否带来增量，而不是生产候选。

### 神经模型和 TabM

在 small support 上，MLP 的总体 CORR/BMC proxy 高于已记录的 ResNet、linear、cross 和 gated 变体。ResNet 的 recent BMC proxy 较高，但该差异来自已消费开发期，不能作为生产选择依据。

TabM full-support rerun 在与 raw LightGBM/Ridge 完全相同的 OOF 支持上完成。它相对 raw LightGBM 的配对 BMC proxy 增量为 `+0.001050`，13-era block bootstrap 95% 区间为 `[-0.004141, 0.005750]`，区间跨零；因此保留为 Challenger 研究实现，不进入生产。

## 评分边界

本地结果没有计算以下官方量：

- NCORR：缺少当前轮次匹配的官方 neutralizer 输入。
- NMMC：缺少对应时期的官方 Meta Model 和可复现的评分适配器。
- Neutral Churn：缺少当前 Classic 轮次确认的中性化预测序列和 payout 配置。

因此本报告不会把 BMC、NBMC 或 benchmark correlation 写成 NMMC，也不会写入固定的 payout 权重。当前轮次的 target、评分配置、上传版本和 runtime 仍以经过认证的只读 round contract 为准。

## 决策

1. 保留 LightGBM、Ridge、MLP 和 TabM-style 实现作为可复现基准；停止无目的的 ResNet/Transformer 架构搜索。
2. 不从这些已消费开发结果选择历史特征权重、ensemble 权重或阈值。
3. 优先完成历史特征工厂的 schema、因果审计、列块产物和 OOF 接口；Alpha ablation 等待未消费且目标成熟的窗口。
4. 在相同 `(date, numerai_ticker)` support 上生成真正 cross-fitted 的历史特征 OOF，再用统一评分适配器比较 NCORR、NMMC 和 churn。
5. 在 v6 active round 和 hosted runtime 得到确认前，不上传、提交或押注。

## 可复现来源

- 树模型：`example-scripts/numerai/agents/experiments/jupiter_competition_trees_20261104/summary.csv`
- 树模型独立 audit：`example-scripts/numerai/agents/experiments/jupiter_competition_trees_20261104/audit/`
- 神经模型：`example-scripts/numerai/agents/experiments/jupiter_nn_cpu_20261104/results/`
- TabM full support：`experiments/unity_tabm_full_support/output/results/tabm_full_support.json`
- TabM 同支持报告：`storage/experiments/multi_horizon_alpha_v1_20261107/TABM_FULL_SUPPORT_COMPARISON.md`
- 评分实现：`competition/scoring.py`
- 当前研究 contract：`config/tournament_contracts/unity_v6_research_20261105.yaml`
- 目标成熟度与 consumed ledger：`experiments/consumed_periods.yaml`
- 日期级成熟度审计：`docs/audits/TARGET_MATURITY_AUDIT_20261106.md`

## 验收状态

本报告交付的是**可审计的历史基准**，不是生产发布批准。要进入生产，还必须通过：v6 当前轮次重查、目标成熟度 gate、官方 NCORR/NMMC 适配器、neutral churn 诊断、hosted Python 3.13 golden prediction 和独立的 live scorecard。
