# Unity Historical Feature Dictionary

版本：`unity-history-features-v2`\
适用目标：`target_jupiter_60`\
主键：`numerai_ticker + date`

## 命名规则

每个基础列名为 `f` 时，衍生列使用 `f__<transform>`。双下划线用于避免与 Unity 官方字段混淆，也使得衍生列可以由后缀解析回特征族。

## 字段字典

| 后缀 | 类型 | 默认窗口 | 当前行 | 语义 | 缺失规则 |
|---|---|---:|---|---|---|
| `__hist_rank_52w` | float64 | 52 calendar weeks | 包含 | 当前值在自身 trailing 52 周窗口中的经验 CDF；并列中位秩 | 日历跨度或有限观测数不足时缺失 |
| `__mean_delta_13_52w` | float64 | 13 / 52 calendar weeks | 包含 | 短均值减长均值 | 长窗口不足时缺失；短窗口按合同最小要求计算 |
| `__weeks_since_high_52w` | float64 | 52 calendar weeks | 包含 | 距最近 trailing high 的完整周数 | 长窗口不足或当前值缺失时缺失 |
| `__staleness_w` | float64 | calendar weeks | 包含 | 距上次有限值变化的完整周数 | 缺失行及缺失后的状态重启行按实现规则处理 |

## 示例

若某证券的当前 52 周窗口中，当前值是最近高点，且最近一次连续观测值变化发生在 3 周以前：

```text
f__hist_rank_52w       = 当前值的 trailing empirical CDF
f__weeks_since_high_52w = 0
f__staleness_w          = 3
```

如果当前值缺失：

```text
f__hist_rank_52w       = null（当前值不可计算）
f__mean_delta_13_52w   = 按窗口有效值规则计算或 null
f__weeks_since_high_52w = null
f__staleness_w         = null，并重置连续值状态
```

## 可用性和追溯字段

这些衍生列本身不替代输入 provenance。每个输出分块 manifest 必须同时保留：

- 输入路径和 SHA-256。
- 输出路径和 SHA-256。
- 数据集版本和特征 contract 版本。
- 派生特征 schema hash。
- `(numerai_ticker, date)` 主键定义。
- 窗口、UTC 日期边界、`min_periods`、后端和缺失策略。
- 实验 ID、模型版本和 OOF fold（在进入预测存储时）。

## 不属于该字典的字段

- `feature_country`：类别字段，不进入当前数值变换。
- `target_jupiter_60`：标签，不是输入特征。
- `lgbm_jupiter_60`：benchmark 预测，不是历史变换输入。
- SEC 字段和市场状态字段：由其他 Feature Factory 维护，不能复用本命名空间。

## 版本兼容

新增变换、改变窗口、改变缺失语义或改变输入特征集合时，必须递增 feature contract/version，不能覆盖旧 manifest。模型和 OOF store 必须记录 feature schema hash，避免将不同字典下的预测静默合并。
