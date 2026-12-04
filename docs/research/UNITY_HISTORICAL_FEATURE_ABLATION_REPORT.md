# Unity Historical Feature Ablation Report

状态：**已完成已消费开发期的诊断性消融；独立确认与生产准入仍被阻断**。

## 确认性验证阻断

本地已下载的成熟 Unity Jupiter 开发期为 2019–2023，已经用于旧研究和模型选择；2024-01-05 至 2026-07-31 的揭盲留出已列为锁定不可复用。日期级成熟度审计确认 validation 中完整的 `target_jupiter_60` 截面截至 2026-07-31；2026-08-07 至 2026-10-30 的目标截面不完整。因此，当前没有同时满足“未消费、标签成熟、目标对齐”的新窗口，可以合法地用来决定四种历史变换的 Alpha 权重。

因此，本报告把两个结论分开：可以用已消费区间复现和诊断既有假设，但不能把这些结果用于新的特征选择、权重选择或生产晋级。

## 已完成的历史诊断矩阵

2026-11-06 已运行 LightGBM 主实验及 Ridge 线性对照。所有候选共用 `target_jupiter_60`、相同 OOF 横截面、两个 expanding 时间折、13-era embargo、每折 150,000 行训练上限、采样种子 `20261104`，并以公开 `lgbm_jupiter_60` 计算离线 BMC proxy。LightGBM A 复用同支持集的 `scale_winner`；Ridge A–F 均通过统一训练管线实际拟合。

| 模型 | 变体 | CORR | BMC proxy | 最近 200 eras BMC | 配对 BMC 增量 | Holm 调整 p |
|---|---|---:|---:|---:|---:|---:|
| LightGBM | A 原始基线 | 0.01690 | 0.00182 | 0.00353 | 0 | — |
| LightGBM | B 历史排名 | 0.01571 | 0.00180 | 0.00193 | -0.00002 | 1.000 |
| LightGBM | C 13/52 周均值差 | 0.01314 | -0.00002 | 0.00059 | -0.00185 | 1.000 |
| LightGBM | D 距高点周数 | 0.01472 | 0.00063 | 0.00213 | -0.00119 | 1.000 |
| LightGBM | E 信号陈旧度 | **0.01724** | 0.00303 | **0.00310** | +0.00120 | 1.000 |
| LightGBM | F 全部变换 | 0.01497 | **0.00357** | 0.00212 | +0.00175 | 1.000 |
| Ridge | A 原始基线 | 0.01139 | 0.00038 | 0.00160 | 0 | — |
| Ridge | B 历史排名 | 0.01206 | 0.00093 | 0.00181 | +0.00055 | 1.000 |
| Ridge | C 13/52 周均值差 | 0.01182 | 0.00089 | 0.00203 | +0.00051 | 1.000 |
| Ridge | D 距高点周数 | 0.01135 | 0.00040 | 0.00158 | +0.00002 | 1.000 |
| Ridge | E 信号陈旧度 | 0.01317 | 0.00183 | 0.00231 | +0.00145 | 0.231 |
| Ridge | F 全部变换 | **0.01350** | **0.00237** | **0.00280** | +0.00199 | 0.329 |

每个模型与变体均覆盖 534,528 个 OOF 预测行和 261 eras，且逐一通过 prepared dataset 的完整 sampled-era `(id, era)` 支持核验。配对区块区间、每折结果、原始 bootstrap p 值、文件哈希及完整配置见[实验报告](../../storage/experiments/unity_historical_alpha_v1_20261106/UNITY_HISTORICAL_ALPHA_V1.md)。

LightGBM E 在两个折的增量分别为 `+0.00406` 与 `-0.00069`；F 分别为 `+0.00728` 与 `-0.00192`，存在折间反转。Ridge E/F 的两折增量均为正，但对全部十个非基线对比进行 Holm 校正后，最小调整 p 值为 `0.231`。这些是已消费数据上的诊断，不构成独立样本外证明。

上述 BMC 是相对单一公开 benchmark 的离线 proxy，不是官方 NMMC；CORR 也不是官方 NCORR。没有新的线上提交或生产模型变更。

## 已完成的工程级消融准备

| 项目 | 状态 | 证据 |
|---|---|---|
| 变换合同冻结 | 完成 | `config/features/unity_historical_features.yaml` |
| 单特征到四变换映射 | 完成 | `competition/historical_feature_factory.py` |
| reference/accelerator 一致性 | 完成 | `competition/tests/test_historical_feature_factory.py` |
| 分块输出 | 完成 | `write_temporal_feature_chunks`（完整行面板日期/特征 tiles）和 sidecar manifests |
| 完整行面板时间分块输出 | 完成 16/350 medium 特征 | 6,052,934 行、22 tiles、168 MiB；逐块 `(ticker,date)` 覆盖通过；其余 334 特征未运行 |
| 因果检查 | 完成 | `HISTORICAL_FEATURE_LEAKAGE_AUDIT.md` |
| OOF schema | 完成 | `competition/oof_store.py` |
| 未消费成熟验证窗口 | 不可用 | `experiments/consumed_periods.yaml`; date-level cutoff report: `docs/audits/TARGET_MATURITY_AUDIT_20261106.md` |
| NCORR/NMMC 官方输入 | 不可用 | `storage/architecture/release_status_20261106_latest.json` |

## 未来消融设计

在新的成熟窗口可用后，按以下顺序运行，所有选择仅使用训练期之外的 OOF 预测：

| 实验 | 输入 | 目的 |
|---|---|---|
| H0 | Unity base only | 同 support 的核心基线 |
| H1 | `hist_rank_52w` | 测试自身历史相对位置 |
| H2 | `mean_delta_13_52w` | 测试短长期变化 |
| H3 | `weeks_since_high_52w` | 测试距自身高点的时间 |
| H4 | `staleness_w` | 测试信号新鲜度 |
| H5 | H1–H4 全部 | 测试联合信息和冗余 |

每个实验必须使用相同日期、ticker support、训练折、embargo 和模型预算。输出必须记录：

- 每 era NCORR 和 CORR。
- 官方 NMMC；若不可用则明确写 `unavailable`。
- NBMC/BMC proxy（只能作为离线诊断）。
- Neutral Churn（匹配的官方 neutralizer 可用后）。
- 覆盖率、缺失率、每折结果、drawdown。
- 移动 block bootstrap 的配对差异区间。
- 输入数据 hash、feature schema hash、模型版本和实验 ID。

## 选择规则

禁止按单个总体均值直接选择。候选至少需要：

1. 在多个不重叠时间块保持正的增量贡献。
2. 不依赖已揭盲 holdout。
3. 目标标签全部成熟。
4. 在预先声明的权重/阈值网格中通过稳定性检查。
5. 在独立的新确认窗口复现。

## 当前交付结论

`UNITY_HISTORICAL_ALPHA_V1` 当前交付为**历史诊断完成、确认性验证阻断**：

- 工厂代码、schema、manifest、因果审计和性能证据已交付。
- LightGBM 与 Ridge 历史消融已经运行并保存；独立前瞻增量、特征权重和生产候选尚未验收。
- 不应将历史变换输出上传、提交或用于押注。

# UNITY_HISTORICAL_ALPHA_V1

状态：`engineering_ready_predictive_selection_blocked`

这是 Unity 历史特征候选版本的交付索引。它包含四种严格因果的自身历史变换、分块 Parquet 输出、版本 manifest、reference/accelerator 回归测试和泄漏审计。

预测 Alpha 仍未验收，因为当前所有成熟开发窗口已被 consumed ledger 标记，近期 60D 标签未完整，官方 NCORR/NMMC/Neutral Churn 输入也尚未在本地可复现。

交付清单：

- 工厂：[UNITY_HISTORICAL_FEATURE_FACTORY.md](UNITY_HISTORICAL_FEATURE_FACTORY.md)
- 字典：[UNITY_HISTORICAL_FEATURE_DICTIONARY.md](UNITY_HISTORICAL_FEATURE_DICTIONARY.md)
- 泄漏审计：[HISTORICAL_FEATURE_LEAKAGE_AUDIT.md](HISTORICAL_FEATURE_LEAKAGE_AUDIT.md)
- 消融报告：[UNITY_HISTORICAL_FEATURE_ABLATION_REPORT.md](UNITY_HISTORICAL_FEATURE_ABLATION_REPORT.md)
- 实现：`competition/historical_feature_factory.py`
- 合同：`config/features/unity_historical_features.yaml`

验收状态：可进入后续 OOF/评分适配开发；不可进入模型选择、上传、提交或押注。
