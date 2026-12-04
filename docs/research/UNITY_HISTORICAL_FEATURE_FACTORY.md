# Unity Historical Feature Factory

版本：`unity-history-features-v2`\
状态：**工程实现完成；预测价值待验收**

## 目的

该工厂把 Unity 基础特征转换为每只证券自身历史中的状态变量。它只使用同一 `numerai_ticker` 当前行和更早行，不使用横截面未来值，也不使用目标列。工厂输出候选特征，不代表这些特征已经产生 Alpha。

## 输入合同

| 字段 | 要求 |
|---|---|
| 数据版本 | `v6.0` |
| 主键 | `(numerai_ticker, date)`，必须唯一 |
| 排序 | 每只证券按 `date` 升序；稳定排序 |
| 基础特征 | `config/features/unity_historical_features.yaml` 中声明的 `medium` 集合，排除 `feature_country` |
| 目标 | `target_jupiter_60` 仅用于成熟度和评分，不进入变换 |
| 缺失 | 保留缺失；不从未来填充 |

当前 medium 合同声明 351 个 Unity 特征，其中 350 个数值特征，生成 1,400 个候选列。完整输出按特征块和日期块双重分块，避免一次性加载完整行表或所有衍生列。

## 四种变换

对每个基础特征 `f` 生成：

```text
f__hist_rank_52w
f__mean_delta_13_52w
f__weeks_since_high_52w
f__staleness_w
```

窗口按 UTC 日期选择周窗口：当前周及此前 `N-1` 个日历周。窗口内仍要求达到 `min_periods` 个有限观测；股票缺失周不会把 52 周窗口扩展为多年。当前 Unity 快照为每周一个全局日期截面，因此这些窗口与官方周窗口一致。

### `hist_rank_52w`

当前值在同一证券当前周及此前 51 个日历周窗口中的经验 CDF。当前观测包含在窗口中；并列值使用中位秩。日历跨度或有限观测数不足时默认输出缺失。

### `mean_delta_13_52w`

当前周及此前 12 个日历周窗口均值减当前周及此前 51 个日历周窗口均值。短窗口允许按合同使用可用的最小观测数，但长窗口仍要求默认的 52 个有限观测。

### `weeks_since_high_52w`

当前值距当前周及此前 51 个日历周窗口中的最高值经过的完整周数。当前值为窗口最高值时为 0；并列最高值使用最近一次最高值。日历跨度或有限观测数不足时输出缺失。

### `staleness_w`

当前有限值距该证券上一次有限值变化的完整周数。首次有限值为 0；缺失或中间缺少周时重置状态，下一条有限值重新从 0 开始。

## 后端和输出

- `reference`：pandas 参考实现，优先用于可读性、回归测试和非完整分箱输入。
- `binned_numba`：仅接受完整、整数、范围为 0–4 的 Unity 分箱列；使用滚动计数、和与单调队列加速。
- `auto`：满足完整 0–4 分箱条件时尝试加速，否则使用参考实现。
- `write_feature_chunks`：仅按特征块写入 Parquet；行表仍整体载入，适用于小型数据。
- `write_temporal_feature_chunks`：按特征块和日期块处理，自动读取 51 周预热区间；staleness 状态跨输出日期块传递。日期切片会从输入历史起点重放状态，只写请求范围。

每个时间块 manifest 记录源文件 hash、实际输入窗口 hash、输出 hash、行数、日期范围、schema hash、窗口和缺失策略。默认拒绝覆盖已有输出。

## 当前证据

- 合成数据因果和缺失语义测试通过。
- reference 与 `binned_numba` 在相同分箱输入上结果一致。
- v6 validation smoke：800 行、3 个基础特征、12 个衍生列。
- 旧 bounded benchmark 使用每日期 1,024 行抽样文件（1,108,992 行），16 个基础特征、64 个衍生列，耗时 6.251 秒；它只代表抽样工程性能，不代表完整面板容量或预测效果。
- 一次性加载完整 6,052,934 行 medium 面板的尝试因进程峰值约 7.25 GiB 被系统以退出码 137 终止；这确认需要行级时间分块。
- 完整面板时间分块 benchmark 已在 `storage/architecture/unity_history_temporal_tiles_v1_20261106/` 完成：16/350 medium 特征、6,052,934 行、1,096 日期，52 日期/块，共 22 块；667.4 秒、9,069 行/秒、峰值 RSS 1.877 GiB，输出 168 MiB。
- 22 个 tile 的 `(numerai_ticker, date)` 与源面板逐块完全匹配，无重复键；覆盖报告在 `storage/architecture/unity_history_temporal_coverage_v1_20261106.json`。输入、tile 和汇总 manifest 均有 SHA-256。
- 该结果证明 16 特征的完整行面板可在当前内存预算下运行；剩余 334 个 medium 特征未导出，预测价值未测试。
- 工程性能证据不等于预测 Alpha 证据；预测消融仍受成熟标签和 consumed-period gate 阻断。

证据文件：

- `config/features/unity_historical_features.yaml`
- `competition/historical_feature_factory.py`
- `storage/architecture/unity_history_medium_benchmark_20261106.json`（抽样快照）
- `storage/architecture/unity_history_medium_benchmark_v3_20261106.json`
- `storage/architecture/unity_history_medium_benchmark_v3_20261106.md`
- `storage/architecture/unity_history_temporal_coverage_v1_20261106.json`
- `storage/architecture/unity_history_smoke.parquet.manifest.json`
- `docs/audits/TARGET_MATURITY_AUDIT_20261106.md`

## 运行示例

```bash
PYTHONPATH=. example-scripts/.venv/bin/python \
  competition/historical_feature_factory.py \
  --input storage/datasets/v6.0/prepared/medium_development.parquet \
  --temporal-chunks-dir storage/datasets/v6.0/processed/history_medium_temporal \
  --features storage/datasets/v6.0/features.json \
  --feature-set medium \
  --chunk-size 16 \
  --dates-per-chunk 52 \
  --backend auto
```

研究运行必须把输入快照、contract hash、输出 manifest 和特征版本写入实验记录。生产运行还需要验证 live snapshot 的字段顺序、数据覆盖和官方 v6 运行时。

## 验收边界

工厂只有在以下条件全部满足后，才能进入 Alpha 选择：

1. 需要使用的 medium/all 特征块输出通过内存和逐块 key 一致性检查。
2. 四种变换分别生成冻结的 cross-fitted OOF 预测。
3. OOF 日期不重叠 consumed ledger，且目标已经成熟。
4. 在相同股票支持上计算 NCORR、官方可用的 NMMC 或明确标记 unavailable 的代理指标。
5. 结果跨多个未消费时间块稳定，并通过独立确认期。
