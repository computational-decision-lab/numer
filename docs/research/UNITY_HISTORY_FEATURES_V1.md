# UNITY_HISTORY_FEATURES_V1

状态：**因果实现和完整行面板的 16 特征时间分块工程验证通过；其余 medium 特征及预测价值未验收**。本模块只生成候选特征，不宣称 Alpha。

## 已实现

`competition/historical_feature_factory.py` 对每个 `numerai_ticker` 和指定 Unity 基础特征按日期排序，生成四个严格使用当前及过去观测的变换：

1. `__hist_rank_52w`：当前值在当前周及此前 51 个日历周中的经验 CDF；并列取中位秩。
2. `__mean_delta_13_52w`：当前周及此前 12 周的均值减当前周及此前 51 周的均值。
3. `__weeks_since_high_52w`：距离 trailing 52 个日历周窗口中的最近历史高点。
4. `__staleness_w`：距连续观测中的最近变化经过的日历周数；缺失或周间隔超过一周后状态重置。

输出保留原始列、源文件 hash、窗口、缺失策略和版本 manifest。重复 `(numerai_ticker, date)` 会直接失败，输出文件默认禁止覆盖。

为了避免 medium 数据上的 Python 逐 ticker 循环成为瓶颈，工厂现在提供两个后端：

- `reference`：pandas 参考实现，用于可读性和回归对照。
- `binned_numba`：仅对完整、整数、0–4 Unity 分箱列启用的可选加速实现；其他输入回退或拒绝，不改变缺失语义。

`write_feature_chunks` 只按列分块，仍会读取整个行表。完整面板使用 `write_temporal_feature_chunks`，同时按特征和日期分块，带 51 周预热并跨块传递 staleness 状态；日期子集会从数据起点重放状态。

## 验证证据

- 历史特征测试：12 passed。
- 未来行不改变此前输出的因果测试：通过。
- 真实 v6 validation smoke：10 个 ticker、800 行、3 个基础特征，生成 12 个衍生特征；输出与输入 hash 已写入 `storage/architecture/unity_history_smoke.parquet.manifest.json`。
- 旧 medium bounded benchmark 使用每日期 1,024 行抽样文件：1,108,992 行、16 个 medium 特征、64 个衍生列，`binned_numba` 用时 6.25 秒（约 177,402 行/秒）。这是抽样工程指标。
- 完整数据为 6,052,934 行、1,096 日期、17,495 ticker；一次性加载尝试因约 7.25 GiB 峰值 RSS 被系统以退出码 137 终止。
- 完整面板 16 特征时间分块 benchmark：6,052,934 行、1,096 日期、17,495 ticker，52 日期/块，共 22 块；667.4 秒，9,069 行/秒，峰值 RSS 1.877 GiB，输出 168 MiB。详情见 `storage/architecture/unity_history_medium_benchmark_v3_20261106.md`。
- 逐块 key coverage 验证通过：输入和输出均为 6,052,934 个唯一 `(numerai_ticker, date)`，键集合相同，逐日期计数相同；详情见 `storage/architecture/unity_history_temporal_coverage_v1_20261106.json`。
- smoke 输入/输出仅用于工程验证，不进入模型选择，不使用旧 locked holdout。

## 尚未通过的门槛

- 完整 350 个 medium 特征的持久化导出尚未运行。当前可用存储约 136 GB；容量是否满足应基于新时间块压缩输出实测，旧的未压缩估算不能作为实际产物大小。
- 当前完整行验证只覆盖合同中前 16 个 medium 数值特征；其余 334 个特征的导出速度和总体存储量仍未实测。
- 需要在未消费、目标已成熟的窗口评估每个变换的 NCORR、NBMC proxy 和完整 OOF 增量。
- 日期级成熟度审计已确认完整 `target_jupiter_60` 标签截至 2026-07-31；后续 2026-08-07 至 2026-10-30 截面不完整。旧 holdout overlap 和官方 NCORR/NMMC/Neutral Churn 输入仍需按当前 round contract 处理。

## 下一步

接下来在空间充足的数据卷完成 medium 全量分块导出，检查各块 schema/hash/行数；预测性 ablation 仍要等未消费且目标成熟的窗口。任何组合权重不得从旧揭盲留出集选择。
