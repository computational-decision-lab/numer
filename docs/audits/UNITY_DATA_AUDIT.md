# Unity v6 data audit

审计日期：2026-11-05\
manifest：[`DATASET_MANIFEST_20261105.json`](../../storage/architecture/DATASET_MANIFEST_20261105.json)

## 本地快照

| 文件 | 行数 | 列数 | 日期范围 | 关键状态 |
|---|---:|---:|---|---|
| `train.parquet` | 4,329,443 | 1,068 | 2003-01-03 → 2018-12-28 | `target_jupiter_60` 存在且无空值 |
| `validation.parquet` | 2,732,021 | 1,068 | 2019-01-04 → 2026-10-30 | 92,624 个目标空值，最新 13 个日期未成熟 |
| `train_benchmark_models.parquet` | 3,732,585 | 3 | 2006-01-06 → 2018-12-28 | `lgbm_jupiter_60` 存在，覆盖需按 key 对齐 |
| `validation_benchmark_models.parquet` | 2,732,021 | 3 | 2019-01-04 → 2026-10-30 | `lgbm_jupiter_60` 存在 |

`features.json` 的 canonical 文件为 `storage/datasets/v6.0/features.json`，SHA-256 已写入 manifest。feature sets 为 `small=101`、`medium=351`、`all=1040`、`signals=23`；目标清单显式包含 `target_jupiter_60`。

## Schema 和时点规则

- 主键是 `(numerai_ticker, date)`；数据同时保留 `composite_figi` 和 `data_type`。
- `feature_country` 是字符串，数值模型和历史数值变换排除它。medium 数值特征数为 350。
- 历史特征工厂默认使用当前观测和同一 ticker 的较早观测；短历史在 `min_periods=52` 前保留空值。
- 60 business day 标签的成熟度由目标列非空和日期级审计决定，不能把空值填为 0。
- train/validation 和 benchmark 的对齐必须逐 key 校验，不能只比较行数。

## 缺失的线上输入

本地没有 `live.parquet`、`live_benchmark_models.parquet`、`validation_neutralizer.parquet` 或 `live_neutralizer.parquet`。因此当前只能做离线研究和工程 smoke，不能完成官方 NCORR/NMMC/Neutral Churn 的完整复算，也不能证明上传 artifact 可运行。

## 结论

本地 v6 研究数据合同完整到可以开始 P1/P2，但尚未达到生产发布条件。下一步是用 medium 数值特征做分块性能基准和因果一致性检查；完成后再冻结 OOF，仍不得打开 consumed holdout。
