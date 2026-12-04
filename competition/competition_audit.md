# Numerai Classic 比赛规则与部署审计

本报告供当前 Jupiter 研究和后续参赛方案使用。它记录官方文档、认证只读 API 和本地环境检查得到的事实；未执行模型创建、上传、提交、押注、账户修改或软件安装。

轮次与账户 API 快照核验时间：**2026-11-03 16:44:55 UTC / 2026-11-04 00:44:55 中国标准时间（UTC+8）**。补充只读数据版本检查截至 **2026-11-03 16:53:59 UTC / 2026-11-04 00:53:59 中国标准时间**。官方文档与固定版本运行环境文件在同次会话读取。下述账户和轮次信息是快照，发布时必须重查。

## 1. 最影响决策的结论

1. **研究应以 v6 为主线。** v6.0 数据已经开放，v5–v5.3 公共训练和验证下载于 2026-10-16 退休。v6 提交和托管模型上传从 **2026-11-06 开始的轮次**开放，v5–v5.3 live 数据和托管支持同日结束。[1][2][6]
2. **目前训练目标与当前比赛收益目标不同。** v6 数据的 `target` 是 `target_jupiter_60` 的别名；当前 Classic 1390 轮的 API `target` 则明确为 `target_ender_60`。官方强调每轮配置决定评分，数据别名不决定、也不追溯修改轮次评分。[1][3]
3. **Jupiter 单 benchmark BMC 不能冒充实盘收益评分。** 当前轮收益分量为 `3 × CORR60 + 15 × MMC60`，实时 BMC 仅供参考。必须在 v6 首轮开放后重新读取评分配置，再确认优化目标。[3][4][5]
4. **今天能完成研究和发布准备，不能提前发布 v6。** 不得为赶当前轮次，把 v6 模型、v6 ticker 或 v6 特征绑定到 v5 数据版本。首个 v6-only 轮次的确切开放、截止、评分目标与可用运行环境仍需届时查询。[1][2][6]
5. **托管 pickle 必须重新打包。** 本地研究使用 Python 3.10，而官方默认托管环境现为 Python 3.13；LightGBM 和 Torch 版本也不同。不能直接把当前研究对象整体 cloudpickle 后上传。

## 2. 当前轮次、时间与提交频率

以下来自官方 MCP `graphql_query`，查询 `rounds(tournament:8, limit:1)` 及其 `roundScoreConfigs`：

| 字段 | UTC | 中国标准时间（UTC+8） |
|---|---|---|
| 当前轮次 | Classic / tournament 8 / round 1390 | 同左 |
| 开放 `openTime` | 2026-11-03 13:24:22 | 2026-11-03 21:24:22 |
| 预测截止 `closeTime` | **2026-11-04 12:00:00** | **2026-11-04 20:00:00** |
| 押注截止 `closeStakingTime` | 2026-11-03 14:36:12 | 2026-11-03 22:36:12，核验时已过 |
| 最终结算 `resolveTime` | 2027-01-29 16:00:00 | 2027-01-30 00:00:00 |

1390 轮的明确目标为 `target_ender_60`，`v3Staking=true`。收益配置为：

| 显示名 | API 评分名 | 用于收益 | 默认倍数 | 收益窗口 / lag / 数据延迟 |
|---|---|---|---|---|
| `corr60` | `correlation_60` | 是 | 3 | 60 / 2 / 2 个工作日 |
| `mmc60` | `meta_model_contribution_60` | 是 | 15 | 60 / 2 / 2 个工作日 |
| `bmc` | `benchmark_model_contribution_60` | 否 | 0 | 60 / 2 / 2 个工作日 |

一般每周二至周六有新轮次。文档标准时间为周二至周五 12:00 UTC 开、13:00 UTC 截止；周六 12:00 UTC 开、周日 14:00 UTC 截止。北京时间分别通常是工作日 20:00–21:00、周六 20:00 至周日 22:00。官方只保证不早于规定时间开放或截止，且至少保留一小时窗口；**实际 API 优先**。1390 轮的 `closeTime` 就不能由标准表格推算。[2]

每轮应提交一次通过验证的实时预测，并监控是否成功；窗口内可以更新，最后一次有效选中提交参与评分。迟交可以获得评分，但不能用于该轮押注、也不进入 Meta Model。文档同时描述了下一轮排队/上一轮延迟预测映射机制；正式自动化应读取服务器选中提交状态，不能仅凭一次上传 HTTP 成功认定已准时参赛。[2]

## 3. v6 数据与目标迁移

官方数据 API 已列出 `v6.0/train.parquet`、`validation.parquet`、`live.parquet`，以及相应 benchmark、neutralizer 和示例预测文件。v5–v5.3 目前只保留 live 和 metadata 类文件。

v6 的主要差异：

- 数据键为 **`date` 与 `numerai_ticker`**，不再依赖 v5 的 `era` 和旧匿名 ID。
- 1,017 个新的数值特征使用 0–4 分箱；缺失的特征日期使用中间箱 2。
- 22 个恢复的原 Signals 数值特征保留原始数值，允许缺失；不能假设所有数值特征都属于 0–4。
- `feature_country` 是文本。数值模型必须排除；如果明确建模类别，则必须保存训练词表、顺序及未知类别策略。
- `target` 是 `target_jupiter_60` 的别名，覆盖未来 60 个工作日。研究配置应固定显式列名，不依赖可能变化的别名。
- 最近验证日期的目标可能尚未成熟，应按所选目标 `dropna`；不能把空目标视作 0 或评估成功。
- 抽样日期上的 embargo 必须按原始日期和真实目标成熟时间定义，不能因每隔若干日期抽样而缩短隔离窗口。[1]

本地已下载的官方 `v6.0/features.json` 目标清单包含 Jupiter、Eleven 等目标，**没有 `target_ender_60`**。因此，现有 v6 公共目标不能直接复算当前 Ender-60 轮次评分。首个 v6 轮次尚未被本报告 API 快照观测到，不能预先断言它的最终收益目标或倍数。[1]

研究实现还有一个需要验证的具体条件：当前 `torch_tabular_regressor._array()` 对所有数值列使用 `isfinite & value>=0` 后填 2，再按 `(value-2)/2` 缩放。若特征集只含已确认的分箱列，这与预期相符；若包含保留原值的 Signals 特征，合法负数可能被错误覆盖。**先按特征类型验证预处理，必要时修复并重训，再冻结导出契约。** 打包阶段不能悄悄改变模型训练时实际使用的变换。

## 4. 研究代理、排名和真实比赛收益

| 指标 | 对比对象 | 能支持的判断 | 局限 |
|---|---|---|---|
| 当前研究 Jupiter CORR | `target_jupiter_60` | 对 Jupiter 的时序泛化能力 | 尚不等于当前 Ender-60 比赛 CORR |
| 当前研究单模型 BMC | `lgbm_jupiter_60` benchmark | 相对这一基准是否存在增量 | 依赖目标、基准、覆盖区间和实现 |
| 实时 BMC | 当时的押注加权 Benchmark Models | 对官方基准组合的独特贡献 | 当前不用于收益；不同于单模型验证 BMC |
| 实时 MMC60 | 当时的实际 Meta Model | 对比赛 Meta Model 的增量贡献 | 不可仅用公开单模型 benchmark 精确复现 |
| 当前 `SEASON` / 收益原始加权分 | `3 × CORR60 + 15 × MMC60` | 当前规则下的综合表现 | 实际收益还受该轮 clip、押注金额及结算规则影响 |

Numerai CORR 使用保留并列值的排名、正态化和 1.5 次幂变换；不能直接替换为普通 Pearson 或 Spearman。MMC/BMC 先对对应组合中和，再与居中的目标计算贡献。[4][5]

当前仓库旧文档默认的 `v53_lgbm_ender20` BMC 不适合直接作为本次 v6 发布目标。当前研究已改用 Jupiter 和对应 benchmark，但报告和筛选表必须保留明确的目标、数据版本、benchmark 名称及匹配覆盖日期。

更合理的执行顺序是：先确保时序留出 CORR、BMC、稳定性与基准覆盖正确；再在不参与调参的最终留出区间比较组合；最后以实际 v6 轮次配置及在线观测校准。保留失败实验和完整配置，避免反复查看同一留出集而产生选择偏差。只在组合的独立验证支持时增加权重或模型数量。

模型榜 reputation 使用过去一年的平均最终评分；历史成绩永久保存，重新训练、重新上传或停用不清除历史。账户榜按模型押注权重聚合。不能以一次短期离线最优分或一轮高分证明“赢得比赛”。[3]

## 5. 账户准备程度

只记录开展工作必需的最小信息：

- 认证有效，具备预测/模型上传所需的 API 能力。
- 已接受服务条款。
- 当前存在 **1 个 Classic 模型**；API 返回该比赛模型容量上限为 250。
- 该模型 `computePickleUpload=null`，尚未绑定托管预测文件。
- 查询时最新排名、reputation 和收益汇总为空，最近 3 轮模型表现查询无记录。

这些事实不能证明全部历史永远为空，也不能证明账户中没有资金；本报告未为研究需要而读取账户余额、钱包地址或其他个人资料。API 权限允许某项操作不等于用户已授权押注金额。

## 6. LightGBM + Torch 的具体可移植打包方案

已阅读本地 `numerai-model-upload` 技能。它要求先查询官方运行环境、使用匹配 Python 创建最终 pickle、保存完整预处理与特征顺序，并消除 `agents.*` 等仓库导入。技能中的 Python 3.12 示例是静态示例，**本次实时 API 的 Python 3.13 默认值优先**。

### 6.1 已核验的版本差异

| 组件 | 本地研究 `.venv` | 官方固定版本 `e782c7d` 的 Python 3.13 requirements |
|---|---|---|
| Python | 3.10.12 | 3.13，具体 patch 以容器实际输出为准 |
| NumPy | 2.2.6 | 2.2.6 |
| pandas | 2.3.3 | 2.3.3 |
| cloudpickle | 3.1.2 | 3.1.2 |
| LightGBM | **4.7.0** | **4.5.0** |
| Torch | **2.5.1+cpu** | **2.10.0** |
| SciPy | 1.15.3 | 1.17.1 |

官方 API 的默认镜像为 **`ghcr.io/numerai/numerai_predict_py_3_13:e782c7d`**。另提供 e782c7d 的 Python 3.11、3.12；Python 3.10 镜像标注为 `(v5)`，不能据此假定它支持 v6。[6][9]

本地有 Docker、Podman 和 uv；没有发现 Python 3.13 或 pyenv 可执行文件。Docker 可以响应本地镜像检查，但上述固定版本镜像**尚未缓存**。本报告没有拉取镜像、安装解释器或依赖，所以“环境存在”与“完成容器验证”必须保持区分。

### 6.2 推荐主方案：权重与结构跨版本，pickle 在 3.13 重建

1. **在现有训练环境导出纯数据 bundle，而非研究对象 pickle。** 保存 manifest JSON、特征列表与顺序、训练目标、数据版本、训练时间边界、预处理参数、模型结构、类别词表及 unknown 编码、组合权重、排名方式、文件 SHA-256；保存固定样本与原始预测作为 golden fixtures。
2. **LightGBM 导出原生模型文本。** 从训练 wrapper 的实际 Booster 调用 `model_to_string()` 或 `save_model()`，保存树模型文本与有效迭代数。最终函数只通过官方环境的 `lightgbm.Booster(model_str=...)` 重建，避免携带 Python 3.10 的 sklearn/wrapper 对象。**4.7 导出向 4.5 读取不能未经验证就保证兼容**；若加载失败或 golden 预测差异超标，应在官方支持版本中重训并重新评估，不能删除未知字段强行降级模型。
3. **Torch 导出 CPU `float32` NumPy 权重和结构 metadata。** 使用 `.detach().cpu().numpy()`，保存 NPZ，读取时 `allow_pickle=False`。保存每层 weight、bias、LayerNorm eps、结构宽度/深度等；不带优化器、训练 loader、CUDA 状态或仓库类。
4. **优先用 NumPy 实现当前小网络的推理。** 当前候选仅需 Linear、ReLU、LayerNorm、残差、SiLU/sigmoid 门控和 cross 操作，适合自包含前向传播。必须保持 Linear 的 `x @ W.T + b`、LayerNorm 总体方差及实际 eps、float32 计算和 eval 模式；Dropout 在推理时关闭。纯 NumPy 方案避开 Torch 2.5→2.10 序列化差异，也减少启动开销。
5. **备选为在 Python 3.13 / Torch 2.10 重建结构后加载普通权重。** 如 NumPy 重实现不便或不通过等价验证，可用 bundle 权重重建自包含结构，`eval()`、CPU、`inference_mode()`、单线程、批量推理。官方 requirements 确实包含 Torch 2.10，但这仍不能代替验证；禁止最终函数导入仓库类。
6. **在固定官方 3.13 容器中创建最终 cloudpickle。** `predict(live_features, live_benchmark_models)` 所需函数、参数、LGB 文本和 NumPy 数组都按值封装。反序列化和预测都不得依赖仓库路径、外部文件、环境里的密钥或互联网。若使用 benchmark，先校验列名并按输入索引重排；当前不使用时可忽略第二参数。
7. **冻结组合规则。** 若研究中采用“每个组件先排名再加权，最后再次排名”，导出严格复现该流程；不能擅自改成原始输出相加。返回单列 `prediction` DataFrame，索引和输入逐行一致，值有限且处于 `[0,1]`。

不必仅因训练在 Python 3.10 就重跑全部研究；可移植文本和数组允许先验证推理迁移。**最终 pickle 的生成与验证必须发生在选定的受支持 Python/依赖环境中**，若迁移改变预测或模型选择结论，则必须重训或重新评估。

### 6.3 必须通过的验证

- 在原环境与导出 bundle 间比较每个模型的原始预测；在 3.13 环境再次比较。记录误差和预测排序一致性；例如以 `atol=1e-5, rtol=1e-4` 为初始数值检查，并单独检查名次变化及最终指标，不把“相关性很高”当作逐行一致。
- 使用真实列类型和未知类别、缺失数值、缺失列、乱序列、乱序索引、空输入、常量输出等样例。缺失必需列应清晰失败；不能静默用错误特征继续提交。
- 在与训练代码隔离的目录重新加载 pickle，确认没有 `agents.*` 或本机文件导入。
- 在官方固定镜像中运行一次完整 live 规模预测并记录墙钟时间、峰值内存；1 CPU、4 GB RAM、10 分钟限制内留出余量。Torch/BLAS/LightGBM 均使用单线程，分批推理避免整批中间张量占满内存。[6]
- 官方容器 README 的测试方式可固定到本次镜像：

```bash
docker run -i --rm -v "$PWD:$PWD" \
  ghcr.io/numerai/numerai_predict_py_3_13:e782c7d \
  --debug --model "$PWD/model.pkl"
```

此命令仅作为后续执行方案，本次审计没有运行它。官方 `--debug` 的数据/认证行为应先检查，使用当前可用 v6 数据并避免在日志中输出凭据或签名 URL。[9]

已实现的准备工作：`competition/portable_predict.py` 提供五种现有网络结构的纯 NumPy 导出/推理、LightGBM 原生文本与 Ridge 系数导出，以及按日期排名的组合函数。Ridge 支持附加训练时拟合的 median `impute_values`；StandardScaler 可以折叠为原始空间的有效系数与截距，不能重新拟合在线统计。

`save_bundle(components, weights, directory, metadata=None)` 保存递归 JSON 描述和 `arrays.npz`，拒绝函数、任意对象和 object 数组；`load_bundle(directory)` 先检查 SHA-256，再以 `allow_pickle=False` 读取，返回 `components/weights/metadata`。该阶段不会创建 pickle，metadata 可保留选择记录和训练数据路径。

`competition/package_model.py` 接受 `--bundle --output --test-features --expected-predictions`，强制 Python 3.13，注册推理模块按值打包，再用同一解释器的 `python -I` 从 `/tmp` 启动干净进程；禁止仓库导入，比较输入索引、预期预测、有限性和 `[0,1]` 范围，并记录运行时版本、误差容限、耗时及峰值内存。验证通过才保留最终模型，结果写入输出目录的 `packaging_report.json`。当前尚未运行实际最终候选的打包命令。

`competition/tests/test_portable_predict.py` 用实际拟合模型验证上述一致性、未知类别/缺失值、元数据隔离、日期和索引顺序、确定性并列排名、缺列失败、安全 bundle 往返/完整性，以及 median+StandardScaler+Ridge 的端到端预测一致性；还验证 Python 3.10 打包被拒绝、开放日期和目标门槛。**14 项通过，最后一次运行 12.84 秒**，测试线程数上限为 2。测试仅在现有 Python 3.10 研究环境执行，**尚不证明 Python 3.13 或 LightGBM 4.5 迁移通过**，也没有创建最终 pickle。

## 7. 发布前后的明确门槛

### 11 月 6 日前可以完成

- v6 数据 schema、目标成熟度、特征类型和 benchmark 覆盖核验。
- 小样本筛选、扩大样本后的独立时序留出、模型互补性评估与完整实验报告。
- 冻结候选配置、部署特征契约、组合权重和 portable bundle，保存 golden predictions、hash 与训练范围。
- 准备官方 Python 环境并完成本地推理迁移、资源预算和容器验证；若环境未准备完，应如实标记为待验证。
- 完成提交监控、状态检查、失败通知和恢复方案的代码及本地验证；涉及定时器或配置修改应先检查原状。

### 11 月 6 日及之后才允许的 v6 发布

1. API 重新核验当前轮次 `target`、`roundScoreConfigs`、`openTime/closeTime` 和押注截止；确认该轮已接受 v6。
2. 查询 `upload_model(operation="list_data_versions")`，确认明确提供 **`v6.0`**；不可拿 v5 数据版本代替。补充只读查询已确认：响应为 `computePickleDataVersions`，包含 `id/name/version/type/default/experimental`；`v6.0` 和 `v6.0 (no diagnostics)` 目前已经列出，其 `version` 字段是字符串 **`6.0`**，默认仍是 v5.3。**列出数据版本不等于提前开放参赛，仍须同时满足 11 月 6 日的正式开放条件。**[6]
3. 重新查询运行环境，确认最终 pickle 所选 Python 与镜像仍被支持；使用已经通过独立验证的固定 artifact。
4. 选择现有模型或新模型，核验 webhook/托管模式不冲突，完成上传、官方验证和绑定；本报告未执行这些操作。
5. 观察真实状态从 Pending → Running → Validating → Success，并确认选中提交对应正确轮次。之后每轮监控缺失、无效、超时、异常分布和失败日志。
6. 保留模型版本、提交轮次、输入 schema、预测摘要与状态记录。不要在上线后根据一天的未最终评分反复改权重。

首次数据开放不等于托管开放。**截至本报告核验时，v6 正式发布的时间条件尚未满足；不能声称已经完成 v6 自动参赛或在线验证。**

补充自动核验：`competition/release_status.py` 默认通过 `NumerAPI.raw_query` 公开只读查询轮次；如果进程已导出 `NUMERAI_MCP_AUTH`，则只在内存解析凭据并补充认证只读运行环境/托管数据版本查询，不读取账户资料、不执行变更。若未认证，后两项明确标记为未新鲜核验。**2026-11-03 17:03:15 UTC / 2026-11-04 01:03:15 中国标准时间** 的认证运行成功，再次确认 round 1390 / `target_ender_60` / 默认 Python 3.13 e782c7d / v6 已列出，并正确返回 `ready_for_release_checks=false`，原因是尚未到开放日期、尚无开放后的新轮次、目标还不是预期 Jupiter。公开模式也已成功验证。运行环境和托管数据版本 GraphQL 字段需要认证，不能把公开查询的空结果解释为它们不存在。

## 8. 赛季资格与最终“赢”的条件

Numerai 是持续进行的比赛，同时有按自然年计算的 Grandmasters 赛季。赛季冠军为第一名，Master 为前 10，Expert 为前 100。资格需要 **20 个不同轮次**的合格提交；V3 轮次要求账户准时提交模型的**当轮合计风险押注至少 0.1 NMR**，不是钱包中持有 0.1 NMR，也不是同一轮重复提交 20 次。[7]

没有提交或没有押注的轮次，在赛季平均中按零处理。新参赛者在年末加入时，必须把全年分母及结算时间计入预期；不能从 20 次提交推导出当年有把握拿冠军。60 日评分需约三个月最终成熟，短期看不到完整的在线验证。[3][7]

可以先免费提交并取得与押注模型同样的预测评分，形成真实样本外记录；未押注模型不进入押注加权 Meta Model，也不满足押注赛季资格。[8] 后续若追求头衔或收益，应在独立验证和在线记录支持后，另行确定用户愿意承担的 NMR 总预算、每轮金额与损失边界。**模型质量不能保证排名，增加押注金额也不能代替提高预测。**

## 9. 依据与可复核查询

官方来源，检索日期均为 **2026-11-04 中国标准时间 / 2026-11-03 UTC**：

1. [Data：v6 特征、目标、退休及开放日期](https://docs.numer.ai/numerai-tournament/data)
2. [Submissions：轮次、时间、提交和自动化](https://docs.numer.ai/numerai-tournament/submissions)
3. [Scoring：评分、排名、diagnostics 与永久历史](https://docs.numer.ai/numerai-tournament/scoring)
4. [Meta Model Contribution：MMC、实时与诊断 BMC 区别](https://docs.numer.ai/numerai-tournament/scoring/meta-model-contribution-mmc)
5. [Definitions：评分定义与当前 SEASON 公式](https://docs.numer.ai/numerai-tournament/scoring/definitions)
6. [Model Uploads：v6 发布门槛、签名、资源和依赖限制](https://docs.numer.ai/numerai-tournament/submissions/model-uploads)
7. [Grandmasters & Seasons：年度资格、最低风险押注与头衔](https://docs.numer.ai/numerai-tournament/scoring/grandmasters-and-seasons)
8. [FAQ：可免费参赛、押注与历史规则](https://docs.numer.ai/numerai-tournament/faq)
9. [Numerai Predict 固定 e782c7d / Python 3.13 requirements](https://raw.githubusercontent.com/numerai/numerai-predict/e782c7d/py3.13/requirements.txt)，[Dockerfile](https://raw.githubusercontent.com/numerai/numerai-predict/e782c7d/py3.13/Dockerfile)，[官方仓库 README](https://github.com/numerai/numerai-predict)
10. [官方 MCP endpoint](https://api-tournament.numer.ai/mcp)，认证只读调用：`get_current_round`、`list_datasets`、`check_api_credentials`、`get_model_profile`、`get_model_performance` 和 `graphql_query`。
11. 模型上传的环境匹配与自包含导出原则记录在仓库的上传技能文档和 `competition/package_model.py` 中；实时 API 与 v6 官方文档优先于过时静态示例。

最小轮次/运行环境查询，不含账户敏感标识：

```graphql
query {
  rounds(tournament: 8, limit: 1) {
    number target openTime closeTime closeStakingTime resolveTime
    roundScoreConfigs {
      name displayName isPayout defaultMultiplier
      totalScoreDays returnsLagDays dataDelayDays
    }
  }
  computePickleDockerImages { name image default }
}
```

官方文档还链接了 `numerai/v6_example_model.ipynb`，但此次读取 `https://raw.githubusercontent.com/numerai/example-scripts/master/numerai/v6_example_model.ipynb` 返回 404。因此本报告未把该 notebook 当作已获取或已经运行的证据。文档仍有历史指标和旧版示例，遇到冲突应采用当轮 API 配置、明确的数据版本和固定镜像要求。
