# UNITY_HISTORICAL_ALPHA_V1

状态：`historical_diagnostics_complete_confirmatory_selection_blocked`

这是 Unity 历史特征候选版本的交付索引。它包含四种严格因果的自身历史变换、按 UTC 日历周的窗口、分块 Parquet 输出、版本/schema hash manifest、reference/accelerator 回归测试和泄漏审计。

已运行六组 LightGBM 与六组 Ridge 历史特征诊断，完整 OOF 预测、配置、统计结果和哈希保存在 `storage/experiments/unity_historical_alpha_v1_20261106/`。预测 Alpha 尚未验收：这些结果来自 consumed 2019–2023 开发期；日期级审计确认完整 Jupiter-60 标签截至 2026-07-31，之后的 validation 截面不完整；官方 NCORR/NMMC/Neutral Churn 也缺少本地可复现输入。

交付清单：

- 工厂：[UNITY_HISTORICAL_FEATURE_FACTORY.md](UNITY_HISTORICAL_FEATURE_FACTORY.md)
- 字典：[UNITY_HISTORICAL_FEATURE_DICTIONARY.md](UNITY_HISTORICAL_FEATURE_DICTIONARY.md)
- 泄漏审计：[HISTORICAL_FEATURE_LEAKAGE_AUDIT.md](HISTORICAL_FEATURE_LEAKAGE_AUDIT.md)
- 消融报告：[UNITY_HISTORICAL_FEATURE_ABLATION_REPORT.md](UNITY_HISTORICAL_FEATURE_ABLATION_REPORT.md)
- 日期级标签成熟度：[TARGET_MATURITY_AUDIT_20261106.md](../audits/TARGET_MATURITY_AUDIT_20261106.md)
- 实现：`competition/historical_feature_factory.py`
- 合同：`config/features/unity_historical_features.yaml`
- OOF 成熟度门：`competition/oof_store.py`

验收状态：可进入 OOF/评分适配开发；不可进入 Alpha 选择、上传、提交或押注。
