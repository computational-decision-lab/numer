# Final implementation roadmap

这份路线图把当前架构收敛为一个模块化单体，并把每一步的可验收产物和阻断条件写清楚。它不是 Top 1% 承诺；只有真实线上记录才能回答排名问题。

## 已完成 / 当前状态

| Gate | 状态 | 证据 |
|---|---|---|
| P0 架构审计 | 完成但结论为研究就绪、生产未就绪 | `storage/architecture/architecture_audit_20261106.json` |
| v6 数据治理 | 完成文件级 manifest | `storage/architecture/DATASET_MANIFEST_20261105.json` |
| 目标/窗口 ledger | 完成 | `experiments/consumed_periods.yaml` |
| 历史特征参考工厂 | 完成 | `competition/historical_feature_factory.py` |
| 历史特征加速后端 | 完成工程实现 | `backend=binned_numba`；16/350 medium temporal benchmark 和 coverage report 已通过 |
| OOF 存储 | 部分完成 | `competition/oof_store.py`；尚无新生产规模 OOF |
| 官方评分适配器 | 阻断 | NMMC/neutralizer 输入不可用 |
| 线上提交与监控 | 未实现/未授权 | 不自动上传、提交或押注 |

## P1：Unity 历史特征工厂

1. 固定 `config/features/unity_historical_features.yaml` 的 medium 数值特征、52/13 窗口和缺失策略。
2. 用 `backend=reference` 与 `backend=binned_numba` 做合成数据逐值对照。
3. 旧 1,108,992 行 benchmark 是每日期 1,024 行的抽样 fixture；完整面板 benchmark 必须使用 temporal tiles，并记录运行时间、峰值 RSS、行覆盖和输出 hash。
4. 完整输出使用 `write_temporal_feature_chunks` 同时限制日期行数和特征列数；旧 `write_feature_chunks` 只按列分块，仍会整体加载行表。
5. 冻结 schema 后，才在未消费开发窗口生成四类变换的 OOF 预测。

验收：因果测试通过、加速器与参考路径逐值一致、分块 manifest 可重放、无未来填充、没有使用 locked holdout。

## P2：基准模型与时间验证

- official benchmark、Ridge、LightGBM、TabM/MLP 使用同一 `(date, ticker)` 支持集。
- 只在成熟目标和允许窗口上做 expanding walk-forward + embargo。
- 每个模型保存 OOF 预测和配置 hash；NCORR/NMMC 不可用时明确标记 unavailable。
- 先比较核心 Unity 特征和历史变换，暂不把 SEC、复杂 MoE、Transformer 混入同一个实验。

## P3–P5：Alpha 质量、SEC 和 OOF 集成

1. 对单个变换/特征族做增量和冗余分析。
2. SEC PIT 做 Classic 覆盖和五组特征的独立验证。
3. 先固定权重消融，再使用只读 OOF 的 Ridge stacker；元模型不能看训练内预测。
4. 只在独立时间段稳定改善 NCORR/BMC proxy 且不恶化 churn 时保留候选。

## P6–P7：评分和生产

- v6 新轮次出现后重新生成 round contract，读取准确的 score config、neutralizer、Meta Model 和 runtime。
- Unity Core 先走 hosted golden runtime；外部特征走 hybrid dry-run，两个模型 ID 分开。
- 生产前必须通过 deterministic golden prediction、缺失/乱序输入、资源与超时测试。
- 先影子运行和无押注记录，累计足够的完整 60D 评分后再讨论资金配置。

## 当前下一步

P1 的 16 特征完整行面板工程验证已完成。下一步先把 temporal manifest 纳入 P0 release audit，评估其余 medium 特征是否值得导出，再在未消费、成熟标签窗口可用后生成 OOF；任何 `upload`、`submit`、`stake` 或账户配置动作仍需用户明确批准。

## PIT Store continuation

The unified point-in-time feature-store contract is now implemented at
`competition/pit_feature_store.py` and documented in
`docs/research/PIT_FEATURE_STORE.md`.  It is intentionally a governance and
storage layer, not an assertion that the current Signals SEC cohort covers the
Classic universe.  A real snapshot remains ineligible until the SEC mapping
and coverage audit passes.
