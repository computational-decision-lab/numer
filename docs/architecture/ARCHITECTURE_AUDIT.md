# Numerai Adaptive Alpha System：架构审计

审计日期：2026-11-06。审计只读取本地代码、配置和已下载数据，没有上传、提交、押注、修改账户或使用临时邮箱/IP 规避频率限制。

机器可读结果见 [`storage/architecture/architecture_audit_20261106.json`](../../storage/architecture/architecture_audit_20261106.json)，渲染结果见 [`docs/architecture/ARCHITECTURE_AUDIT_20261106.md`](./ARCHITECTURE_AUDIT_20261106.md)。

## 结论

当前系统是“研究就绪、生产未就绪”。Unity v6 数据、数据治理 manifest、SEC PIT 工厂、Unity 历史特征工厂、OOF 存储、时间验证代码、BMC 诊断和可移植推理已经存在；生产发布仍缺少官方 NMMC/NCORR 与 Neutral Churn 的有效输入和复现、完整 Classic PIT 覆盖、Python 3.13 hosted golden run 以及线上 scorecard。

| 模块 | 状态 | 可复用资产 | 关键缺口 |
|---|---|---|---|
| Unity v6 数据契约 | 部分 | `features.json`、train/validation、benchmark、`config/tournament_contracts/` | live/neutralizer 尚未在本地验收；切换后必须重新查 API |
| SEC PIT Feature Factory | 部分 | `sec_fundamental/collect.py`、`pipeline.py`、`pit_features.py` | 当前验证 cohort 小且偏 Signals；Classic 全宇宙覆盖未证明 |
| Unity 历史特征工厂 | 部分 | `competition/historical_feature_factory.py`、`config/features/unity_historical_features.yaml`、完整行面板 16 特征 temporal benchmark 和 coverage report | 6,052,934 行的 16 特征工程运行已通过；其余 medium/all 特征导出和预测增量未证明 |
| 数据治理与 manifest | 部分 | `competition/data_governance.py`、dataset manifest | 仍需 row-level key 唯一性和标签成熟度审计 |
| 时间验证/泄漏控制 | 部分 | modeling pipeline、prepared manifest、树实验、consumed ledger | 尚未接入统一 OOF store 的运行时 gate |
| OOF Prediction Store | 部分 | `competition/oof_store.py`、OOF schema/manifest | 尚未由完整模型运行填充生产规模 OOF |
| 官方评分 | 部分 | `competition/scoring.py`、release gate | 当前只有 CORR/BMC proxy/bootstrap；官方 NMMC/NCORR/Neutral Churn 输入未齐 |
| 组合 | 部分 | `select_ensemble.py`、portable rank blend | 尚无只用 OOF 的 meta learner 和增量贡献 gate |
| Hosted 部署 | 部分 | `portable_predict.py`、`package_model.py` | 未在固定 Python 3.13 容器对最终 v6 候选完成 golden run |
| Hybrid 提交 | 缺失 | 合同已定义双通道边界 | 未获授权实现上传/提交客户端 |
| Live 监控 | 缺失 | `release_status.py` 只读检查 | 尚无持久化 round scorecard |

## 保护边界

- 旧 Jupiter final holdout 已列入 [`experiments/consumed_periods.yaml`](../../experiments/consumed_periods.yaml)，只能用于审计、复现和负结果报告。
- BMC/NBMC 只作为离线诊断，不能写成官方 NMMC。
- payout、neutralizer、active target 和运行时以当前 round API 为准，不把历史倍数写死。
- 未实现自动上传、提交、押注，也不创建临时邮箱或轮换 IP。

## 下一步

1. v6 cutover 后重新运行 `python3 competition/release_status.py`，保存新的 round contract snapshot。
2. 使用 [`competition/historical_feature_factory.py`](../../competition/historical_feature_factory.py) 和 [`config/features/unity_historical_features.yaml`](../../config/features/unity_historical_features.yaml) 生成 Unity 自身历史变换；大型面板必须用 temporal tiles，不触碰 locked holdout。
3. 用 `write_temporal_feature_chunks` 控制 medium/all 的日期和特征块内存，并保留每块的 hash manifest；`write_feature_chunks` 仅适用于小型行表。
4. 建立以 `(date, numerai_ticker, model_id, model_version)` 为键的 OOF Prediction Store。
5. 官方 neutralizer/score 输入可用后，再补齐 NMMC、NCORR 和 post-neutralization churn adapter。
6. 先验证 Unity Core hosted channel，再以独立模型验证 SEC hybrid channel。

审计附件：[`docs/audits/`](../audits/) 下的规则、数据、历史窗口、评分、SEC 和最终路线图审计。

## 2026-11-07 continuation

The P0 data-governance gap now has an explicit implementation boundary in
`competition/pit_feature_store.py`.  It validates `(numerai_ticker, date)` keys,
strict `available_at < prediction_timestamp_or_date_midnight`, feature-level
lineage, source/calculation hashes and knowledge cutoffs, then writes an
overwrite-protected feature snapshot, lineage sidecar and manifest.  Synthetic
tests cover future-information rejection, duplicate keys, missing lineage and
immutable writes.

This closes the storage-contract implementation gap, not the data-coverage
gap.  The store remains `partial` until a historical ticker/CIK mapping,
delisting handling and Classic-wide SEC coverage produce a real audited
snapshot.  `selection_eligible` defaults to `false`.
