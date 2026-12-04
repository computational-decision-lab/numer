# Unity v6 Quant Research & Production Architecture Audit

审计时间（UTC）：`2026-11-05T19:11:45.543044+00:00`\
范围：本地代码和已下载数据的只读检查；未上传、提交、押注、改账户或访问外部服务。

## 结论

当前结论：**research_ready_but_not_production_ready**。组件状态统计：`{'partial': 9, 'missing': 2}`。
研究基础已经具备：Unity v6 数据、SEC PIT 特征工厂、时间验证代码、BMC 代理评分和可移植模型打包均存在。生产发布仍被官方 NMMC/Neutral Churn、完整 Classic PIT 覆盖、Python 3.13 golden run 和线上监控阻断。

## 单一数据契约

- 目标：`target_jupiter_60`；benchmark：`lgbm_jupiter_60`。
- 特征清单：`storage/datasets/v6.0/features.json`；目标存在：`True`；feature sets：`{'small': 101, 'medium': 351, 'all': 1040, 'signals': 23}`。
- train：4329443 行、1068 列；validation：2732021 行、1068 列。
- benchmark 文件：train `True`，validation `True`。
- payout、neutralizer、live 文件不在本地契约中硬编码为事实；发布前必须从当前轮次 API 重新读取。

## 组件状态

| 模块 | 状态 | 当前证据 | 主要缺口 |
|---|---|---|---|
| Unity v6 data contract | **partial** | `storage/datasets/v6.0/features.json`; `storage/datasets/v6.0/train.parquet`; `storage/datasets/v6.0/validation.parquet`; `config/tournament_contract.yaml` | Live and neutralizer files are not present in the local research volume; active-round API confirmation is still required. |
| PIT feature factory | **partial** | `example-scripts/signals/sec_fundamental/pit_features.py`; `example-scripts/signals/sec_fundamental/collect.py`; `example-scripts/signals/sec_fundamental/pipeline.py` | The implementation is provenance-aware but the current validated cohort is small and originated in Signals; full Classic-universe evidence is not complete. |
| Unity historical feature factory | **partial** | `competition/historical_feature_factory.py`; `storage/architecture/unity_history_smoke.parquet`; `config/features/unity_historical_features.yaml`; `storage/architecture/unity_history_medium_benchmark_v3_20261106.json`; `storage/architecture/unity_history_temporal_coverage_v1_20261106.json` | The 16-feature temporal run covers all 6,052,934 rows with verified keys; the remaining medium features and predictive value have not been established. |
| Data governance and immutable manifests | **partial** | `competition/data_governance.py`; `competition/target_maturity.py`; `storage/architecture/DATASET_MANIFEST_20261105.json` | Schema, hash, file-level and date-level target maturity diagnostics are implemented; row-level uniqueness and active-contract approval remain separate gates. |
| Chronological OOF and leakage controls | **partial** | `example-scripts/numerai/agents/code/modeling/utils/pipeline.py`; `storage/datasets/v6.0/prepared/manifest.json`; `example-scripts/numerai/agents/experiments/jupiter_competition_trees_20261104` | Walk-forward, embargo and consumed-window controls exist; the OOF store now requires an explicit target-maturity cutoff for evaluation data and verifies its manifest/hash when merging. |
| OOF prediction store | **partial** | `competition/oof_store.py`; `competition/oof_quality.py`; `competition/alpha_quality.py`; `docs/research/OOF_PREDICTION_STORE.md`; `docs/research/OOF_QUALITY_AND_DIVERSITY_REPORT.md` | Validated snapshots are protected from overwrite by default; consumed-period rejection, explicit target-maturity gates, a support/contract diversity audit and read-only Alpha Quality diagnostics exist. No full model run has populated a production-scale OOF store. |
| Official scoring engine | **partial** | `competition/scoring.py`; `competition/release_status.py` | CORR/BMC proxy and block bootstrap are implemented; official NCORR, NMMC and post-neutralization Neutral Churn are not reproduced locally. |
| Alpha combination and OOF meta ensemble | **partial** | `competition/select_ensemble.py`; `competition/portable_predict.py` | Component selection and portable rank blending exist; OOF quality/diversity and read-only Alpha Quality diagnostics exist, while an OOF-only meta learner and incremental NMMC gate are absent. |
| Portable hosted deployment | **partial** | `competition/portable_predict.py`; `competition/package_model.py` | Bundle and packaging checks exist, but no final v6 candidate has passed a Python 3.13 hosted-container run. |
| Hybrid external submission channel | **missing** | `config/tournament_contract.yaml` | No authorized API submission client is implemented; this is intentionally unconfigured while research is unproven. |
| Live monitoring and scorecard | **missing** | `competition/release_status.py` | Read-only release checks exist, but no persistent round-level prediction/status/score monitor is present. |

## 实施顺序

1. v6 切换后重新运行 `python3 competition/release_status.py`，把当前轮次 API 结果写入新的 contract snapshot。
2. 将 walk-forward 验证器接入 `(date, numerai_ticker)` OOF store，传递成熟度 cutoff、consumed-period gate 和数据/特征 hash。
3. 扩展 SEC PIT 到 Classic 覆盖审计；每个特征族单独验证 NCORR/NMMC，不能把 Signals 小样本结果直接上线。
4. 在官方 neutralizer/score 配置可用后补齐 NMMC、NCORR 和 post-neutralization churn adapter。
5. 先验证 Unity Core hosted channel，再以独立模型验证 SEC hybrid channel；两者保持不同模型 ID 和成绩记录。
6. 线上无押注纸面提交和 scorecard 累积到足够的完整 60D 评分后，再讨论任何风险配置。

## 发布阻断条件

- Active v6 round, target, payout and neutralizer must be re-queried after the cutover.
- Official NMMC and post-neutralization Neutral Churn are not locally reproducible yet.
- SEC Classic-universe PIT coverage and incremental contribution are unproven.
- No Python 3.13 hosted-container golden prediction has passed for a final candidate.
- No live submission or scorecard exists; rank and Top 1% probability remain unavailable.

## 不执行的动作

- 不使用临时邮箱、多个 IP 或其他方式规避 SEC/Numerai 频率限制。
- 不自动上传、提交、押注或修改账户。
- 不把 BMC/NBMC 代理指标写成官方 NMMC。
