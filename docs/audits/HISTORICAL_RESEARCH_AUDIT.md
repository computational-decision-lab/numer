# Historical research and leakage audit

审计日期：2026-11-05\
范围：旧 Jupiter/Unity 研究产物、时间切分、目标成熟度和可重复性；不重新选择模型。

## 已盘点的研究资产

| 资产 | 当前定位 | 允许用途 |
|---|---|---|
| `jupiter_competition_trees_20261104` | medium Jupiter 树模型多轮实验 | 研究复盘、方法迁移、失败结果记录 |
| `jupiter_nn_cpu_20261104` | Jupiter 神经网络候选和架构比较 | 研究复盘；不因旧分数直接生产 |
| `storage/datasets/v6.0/prepared/manifest.json` | medium 数据准备和旧实验边界 | 数据血缘和重复性 |
| `experiments/consumed_periods.yaml` | 已看过日期的不可重用 ledger | 选择门禁 |
| `competition/historical_feature_factory.py` | 新的因果历史变换参考/加速实现 | P1 工程验证；尚无 Alpha 结论 |

旧模型代码和原始实验输出保持不变。新的历史特征实验必须使用独立版本、独立 OOF 文件和 ledger 检查，不能覆盖原始 artifact。

## 已消费的时间窗口

- 2019-01-04 至 2023-12-29：用于开发和选择，已消费。
- 2024-01-05 至 2026-07-31：旧 Jupiter final holdout 已揭盲，锁定为不可用于新特征、模型、权重或阈值选择。
- 2026-08-07 至 2026-10-30：validation 中存在未成熟的 60D 标签，完成成熟度审计前不用于选择。

这些日期即使在同一 v6 数据快照中重新读取，也不会恢复独立性。特征工程改变、模型架构改变或重新命名实验都不能使已经观察过的目标变成新的最终测试集。

## 当前验证控制

已经存在的控制：

- 按 `date`/ticker 的时间顺序处理，而不是随机切分股票。
- contract 记录 60 business day horizon 和初始 13 周 embargo。
- OOF store 使用 `(date, numerai_ticker, model_version)` 作为可追溯键。
- consumed-period ledger 明确禁止在锁定窗口上选择。
- 历史特征工厂的合成测试验证未来行不会改变此前输出。

尚未完成的控制：

- 生产规模 OOF 尚未由新的 Unity v6 候选填充。
- 官方 NMMC 所需的 Meta Model 和 neutralizer 尚未在本地对齐。
- 需要把成熟标签过滤和 consumed-period gate 接到正式模型选择入口，而不是只写在报告里。

## 研究决策

P1 只进行工程和性能验证，不用旧 holdout 选择窗口、特征族、权重或阈值。medium 历史特征性能基准应先使用未锁定的 bounded fixture；只有在新的时间合同和成熟度门禁通过后，才生成冻结 OOF 并报告 NCORR/BMC proxy。BMC/NBMC 仍只能作为离线诊断，不能写成 NMMC。
