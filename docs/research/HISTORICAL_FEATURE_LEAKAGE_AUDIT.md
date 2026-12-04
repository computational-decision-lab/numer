# Historical Feature Leakage Audit

审计对象：`competition/historical_feature_factory.py`\
合同：`config/features/unity_historical_features.yaml`\
结论：**当前实现通过工程级因果检查；窗口已按 UTC 日历周处理缺失周；完整预测实验仍需成熟度和 consumed-period gate。**

## 检查项

| 检查 | 方法 | 结果 |
|---|---|---|
| 主键唯一 | 输入拒绝重复 `(numerai_ticker, date)` | 通过 |
| 时间排序 | 每个 ticker 内稳定升序排序 | 通过 |
| 未来行影响 | 在历史末尾追加大幅变化，比较追加前的输出 | 通过 |
| 跨证券污染 | 每个 ticker 单独滚动；不跨 ticker 借值 | 通过 |
| 当前值边界 | 变换只访问当前及 UTC trailing 日历周 | 通过 |
| 短历史 | 日历跨度或有限观测不足时保留缺失 | 通过 |
| 缺失值 | 数值滚动统计忽略缺失；staleness 缺失时重置 | 通过 |
| 加速器一致性 | 完整 0–4 分箱输入与 reference 逐值比较 | 通过 |
| 时间块一致性 | 按日期切块、含预热区间、staleness 状态跨块传递；逐块比较源/输出 key | 合成测试通过；完整 16 特征面板覆盖验证通过 |
| 目标隔离 | 工厂不读取 target 或 benchmark 列 | 通过代码检查 |
| 标签成熟度 | 由本工厂之外的 OOF/评分 gate 负责 | 尚未作为本模块推断 |
| 研究窗口隔离 | 由 `experiments/consumed_periods.yaml` 和 OOF store 负责 | 必须在预测写入时执行 |

## 因果规则

对任意 ticker 和日期 `t`，输出只能依赖：

```text
{(ticker, date_s, f_s) | date_s <= t}
```

其中 `f_s` 是当前基础特征的已观测值。实现不会使用：

- 未来日期的基础特征。
- 同日其他 ticker 的值。
- 目标值或 benchmark 预测。
- 未来补齐的缺失值。

## 风险边界

### `date` 的可用性

因果实现假设 Unity 行在其 `date` 上已经可用。官方 live/train 数据的发布时间和数据延迟仍由 tournament contract 管理；若官方字段需要严格的 `< prediction_date` 解释，必须在数据加载层先完成可用性校验。

### 周窗口与缺失周

实现使用 UTC 日期选择 `N-1` 个前置日历周，并在窗口内执行有限观测数门槛。若数据频率不是每周一个全局日期截面，必须先通过数据契约确认窗口语义；缺失周不会被当作重复观测或隐式向前填充。

### 分箱和归一化

`binned_numba` 只保证在完整整数 0–4 输入上与 reference 一致。它不推断官方 per-date normalization 或 binning 语义。官方字段规则变化时，必须冻结新 contract 并重新跑 reference/accelerator 对照。

### 目标成熟度和研究选择

即使特征本身没有未来信息，也不能用未成熟目标或已消费窗口选择特征、模型或权重。当前 ledger 已将 2019–2023 开发期和 2024-01-05 至 2026-07-31 揭盲留出列为 consumed；日期级审计已确认 2026-08-07 至 2026-10-30 的标签截面不完整，不能用于选择。

## 证据

- `competition/tests/test_historical_feature_factory.py`
- `storage/architecture/unity_history_smoke.parquet.manifest.json`
- `storage/architecture/unity_history_medium_benchmark_20261106.json`
- `storage/architecture/unity_history_medium_benchmark_v3_20261106.json`
- `storage/architecture/unity_history_temporal_coverage_v1_20261106.json`
- `experiments/consumed_periods.yaml`
- `competition/oof_store.py`

## 发布前必须补充

1. 对每个新 live/validation snapshot 运行主键、日期、覆盖率和成熟度检查。
2. 将历史特征 OOF 写入带有 `target_name`、`dataset_version`、输入 hash 和 schema hash 的 OOF store。
3. 在写入前执行 consumed-period rejection；禁止通过改名或重采样绕过该 gate。
4. 用官方 neutralizer 和评分配置（可用时）重新计算 NCORR/NMMC/Neutral Churn。
