# Numerai Classic Alpha 研究

这个项目供量化研究员比较股票横截面预测信号，也供维护者复现候选模型并核对真实轮次的执行记录。研究问题是，用预测时点可见的数据预测 Numerai Classic 的 Jupiter-60 目标，哪些信号能在公开基准之外提供可复现的增量？60 个交易日的目标存在结算延迟，模型验证因此分为历史逐期回放和保存真实轮次预测、待标签成熟后再评分两个阶段。

## 快速开始

在仓库根目录执行以下命令。研究环境使用 Linux 和 Python 3.10，LightGBM 的 Linux wheel 需要系统提供 OpenMP 运行库（例如 Ubuntu 的 `libgomp1`）。Hosted 模型打包另用 Python 3.13。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install 'numpy>=1.26,<2.3' 'pandas>=2.2,<3' scipy pyarrow \
  scikit-learn 'lightgbm>=4.5,<5' 'numerai-tools==0.4.3' numerapi \
  cloudpickle PyYAML lxml numba pytest matplotlib fsspec requests psutil
```

下面两步创建一个多周期研究登记表，再检查实验计划。命令使用新的临时目录，输出可阅读的 Markdown 和机器可读的 JSON。成功时第二条命令输出 `"valid": true`，表示计划通过校验。

```bash
run_dir=$(mktemp -d)
python -m competition.alpha_discovery multidimensional-plan \
  --experiment-id local-demo --output "$run_dir/registry.json"
python -m competition.alpha_discovery_engine plan \
  --registry "$run_dir/registry.json" --experiment-id local-demo \
  --output "$run_dir/plan.json"
```

用合成数据检查特征因果性、OOF（样本外预测）记录、回放评分和影子预测。以下测试可在没有研究归档的检出中运行。

```bash
python -m pytest -q competition/tests/test_historical_feature_factory.py \
  competition/tests/test_oof_store.py competition/tests/test_unified_replay_audit.py \
  competition/tests/test_shadow_runner.py::test_shadow_snapshot_loader_checks_content_and_expected_provenance \
  competition/tests/test_shadow_runner.py::test_shadow_snapshot_loader_rejects_modified_prediction_file
```

## 从数据到预测

```mermaid
flowchart TD
    U["Unity v6 特征、目标、公开 benchmark"] --> D["数据合约与标签成熟度审计"]
    S["SEC 申报、历史标识与公开时间"] --> P["PIT 映射与覆盖审计"]
    D --> F["按证券和日期生成历史特征"]
    F --> V["时间顺序训练与验证"]
    P -. 候选特征组 .-> V
    V --> O["各折的 OOF 预测与数据版本"]
    D --> E["按同一组股票和日期评分"]
    O --> E
    E --> R["逐期贡献、配对区块自助法、研究决策"]
    R -. 经验证的候选 .-> H["真实轮次影子预测与快照"]
    H -. 通过准入并获批准 .-> B["模型打包与独立推理校验"]
    B -. Hosted Model Upload .-> N["Numerai Classic"]
    N --> C["只读成绩单与结算状态"]
```

系统由可独立调用的 Python 模块组成。Pandas 和 NumPy 负责横截面与时间序列运算，PyArrow 分批读写 Parquet；JSON 清单记录特征、模型、预测及其 SHA-256。研究快照存放在文件系统，运行快速示例无需数据库服务。

| 模块及状态 | 代码中的职责 | 入口或说明 |
| --- | --- | --- |
| 数据合约 · 已实现 | 用 `numerai_ticker`、`date` 对齐原始面板，检查特征集合、有效标签覆盖和已使用的时间段 | [数据合约](config/tournament_contract.yaml) · [标签成熟度](competition/target_maturity.py) · [已使用期间](experiments/consumed_periods.yaml) |
| 历史特征 · 已实现，预测价值待验证 | 按证券计算自身历史排名、13/52 周均值差、距高点时间和陈旧度。多周期实验支持 4、13、26、52、104 周，长窗口受有效历史覆盖约束 | [历史特征工厂](competition/historical_feature_factory.py) · [多周期配置](config/alpha_discovery/unity_multi_horizon_v1.yaml) |
| 训练 · 已实现，神经网络为实验候选 | LightGBM 作为树模型基线，Ridge 提供线性对照，PyTorch 表格网络及 TabM 风格模型可选。扩展窗口按时间切折，折间隔离和采样由各实验配置决定 | [模型工厂](example-scripts/numerai/agents/code/modeling/utils/model_factory.py) · [交叉验证](example-scripts/numerai/agents/code/modeling/utils/numerai_cv.py) |
| OOF 与评分 · 离线已实现，官方结算依赖赛事 | 保存带版本、折和来源的预测，在相同 `(id, date, era)` 上逐期评分。配对区块自助法保留相邻时期的相关性 | [OOF 存储](docs/research/OOF_PREDICTION_STORE.md) · [回放评分](competition/unified_replay_audit.py) · [中性化评分](competition/neutralized_scoring.py) |
| SEC 基本面 · 部分实现 | 分别审计历史 ticker/CIK 映射、申报接受时间、财务数据版本和覆盖率。完整股票池仍缺逐时点验证的映射和增量证据 | [SEC 数据审计](docs/audits/SEC_PIPELINE_AUDIT.md) · [PIT 特征合约](docs/research/PIT_FEATURE_STORE.md) |
| 影子推理、打包和监控 · 已实现 | 对齐 Champion 和 Challenger 的股票和日期，保存预测及清单。在独立进程核对标准预测，从官方 API 读取提交和结算记录 | [影子推理](competition/run_prospective_shadow.py) · [打包](competition/package_model.py) · [只读成绩单](competition/live_scorecard.py) |

## 使用自己的数据

完整研究使用 Numerai 发布的 Unity v6.0 文件。训练和验证各有对应的 benchmark Parquet，特征清单为 `features.json`。中性化诊断还需要同日期、同股票且能精确对齐的 neutralizer。官方原始数据、预测、模型权重和账户快照由运行者单独管理。比赛目标、开放时间和评分配置以对应轮次的官方合约为准。[版本化研究合约](config/tournament_contracts/unity_v6_research_20261105.yaml)

```text
.
├── competition/                          研究、评分、影子推理与打包的 CLI
│   └── tests/                            主测试套件
├── config/                               数据合约、特征和实验登记配置
├── experiments/                          已使用期间清单与模型配置实例
├── example-scripts/
│   ├── numerai/agents/                   训练入口、模型工厂、评估和测试
│   └── signals/sec_fundamental/          SEC 客户端、PIT 特征与验证
└── docs/                                 设计说明、研究记录和运维文档
```

完整运行另需 `storage/datasets/v6.0/` 的数据，以及相应实验的 `local_research/` 和 `research-runs/` 归档。下载的原始输入、准备后的面板和 OOF/轮次预测具有不同的生命周期。带标签的 OOF 写入要求显式提供成熟截止日。其主键是 `(date, numerai_ticker, model_id, model_version)`，每条记录还带验证折、实验编号、数据快照哈希和特征模式哈希。[OOF 写入合约](competition/oof_store.py)

已有数据的环境可先运行只读合约审计。输出中的文件存在性、日期范围和缺失项可用来定位输入问题。

```bash
python -m competition.data_governance --root "$PWD" \
  --output "$run_dir/data-audit.json" --markdown "$run_dir/data-audit.md"
```

完整准备器 `competition.build_full_data` 要求解析后的数据路径位于 `/data-hk` 下，下载准备阶段检查至少 10 GiB 可用空间。历史训练配置还引用了原研究机的绝对路径。迁移训练时，先复制配置，再设置自己的数据、benchmark、输出目录和日期区间。训练入口从 `example-scripts/numerai/` 运行，可用以下命令查看参数。[准备器](competition/build_full_data.py) · [训练配置实例](experiments/unity_tabm_smoke/config.json)

```bash
(cd example-scripts/numerai && python -m agents.code.modeling --help)
```

根测试套件由 `python -m pytest -q` 启动，收集范围为 `competition/tests/`。完整执行需要真实特征清单、训练面板和历史审计产物。在纯源码检出中，有横截面模块会在测试收集阶段读取 `storage/datasets/v6.0/features.json`。首次验证可使用快速开始中的四个测试文件。神经网络用例还需要 CPU PyTorch。[测试配置](pytest.ini) · [CPU 实验依赖](example-scripts/numerai/agents/experiments/jupiter_nn_cpu_20261104/requirements-cpu.txt)

## 已有证据

2026-11-23 统一回放重新对齐了 2019–2023 年的 261 个周度 era，共 534,528 条记录，每期 2,048 条。下表先逐期评分，再取均值。BMC proxy 衡量相对于公开 `lgbm_jupiter_60` benchmark 的贡献；官方 NMMC 需要 Numerai Meta Model 和对应轮次的官方结果。

| 相同样本上的回放 | CORR | BMC proxy | 最近 200 期 BMC proxy |
| --- | ---: | ---: | ---: |
| 公开 benchmark | 0.039187 | 0.000000 | 0.000000 |
| 完整历史 K512 | 0.028776 | 0.007867 | 0.010899 |
| Weekly 2048 | 0.028488 | 0.004022 | 0.006437 |
| 同支持 residual 候选 | 0.019342 | 0.008198 | 0.010170 |

完整历史 K512 相对 weekly 的配对 BMC 差为 **+0.003845**，13 期区块自助法的 95% 区间为 **[+0.001279, +0.006816]**，两折方向一致。扩大到 1,723,491 条完整横截面记录后，差值为 +0.003809。K512 与 residual 的差值区间跨零。这个已使用的开发期支持继续比较训练配方；前瞻增量、已结算 NMMC 和 Top 1% 排名仍需各自的线上证据。[回放实现](competition/unified_replay_audit.py) · [已使用期间审计](docs/audits/CONSUMED_PERIODS_AUDIT.md)

**输入校验的已知缺口**　回放的 `validate_support` 将 `id` 和 `date` 转成字符串后再判空。在两行合成数据中，分别将其中一行的 `id` 或 `date` 置为 `None`，两种输入都能通过该检查。11 月 23 日登记的六个输入 Parquet 中，已有标识、日期和 era 列的所有行组均报告零个 null。接入新的预测文件时仍应在类型转换前核验原始键。[校验实现](competition/unified_replay_audit.py)

## 影子运行与发布

1. 为新轮次取得带日期的合约与 live 文件。运行 `competition.run_prospective_shadow` 时显式传入本轮输入、特征清单、自己的 Champion 标识和 Challenger bundle。输出包括预测 Parquet、清单及覆盖率比较。
2. 通过模型准入检查后，使用 `competition.package_model` 在 **Python 3.13** 中打包。它启动隔离解释器，读取标准输入与期望预测，检查索引、数值范围、逐行误差、时间与内存。只使用受信的模型包。
3. 已上传且通过 Numerai 验证的模型，可由 `competition.activate_model_upload` 检查轮次、运行时、模型槽位及激活条件；实际激活是独立的显式操作。只读成绩单使用运行环境中的 `NUMERAI_MCP_AUTH`，以及调用者提供的 `--model-name` 和本地 `--output`。[激活逻辑](competition/activate_model_upload.py) · [准入要求](docs/operations/PRODUCTION_PROMOTION_GATE.md)

第 1404 轮的历史影子快照覆盖 7,075 只证券。提交被选中、模型包通过技术验证、收到临时数值和官方结算是不同事件。该轮归档缺少将已选提交绑定到特定本地模型哈希的证据。下一次比较首先要保留这种关联，再在标签成熟后检验完整历史候选的前瞻增量。

## 运行、诊断和恢复

| 场景 | 可观察的证据和处理方式 |
| --- | --- |
| 再次运行数据准备 | 准备器在临时目录构建面板，再重命名为最终目录。重跑时逐项检查来源清单、参数、行数和 SHA-256。验证失败会保留现场，使用新目录重新准备即可。[数据准备器](competition/build_full_data.py) |
| SEC 限流或短时断线 | 客户端要求 `SEC_USER_AGENT` 含应用名称和可联系邮箱。默认请求超时 30 秒，网络错误、HTTP 429 和 5xx 有限次重试，支持 `Retry-After`。落盘缓存使用同目录临时文件和原子替换。[SEC 客户端](example-scripts/signals/sec_fundamental/sec_client.py) |
| 检查推理成本 | 2026-11-19 的 weekly K512 打包报告记录了本地隔离进程在 Python 3.13.18、LightGBM 4.7.0 下处理 4,096 行样本。预测用时 **3.37 秒**，进程内核验用时 **4.32 秒**，峰值 RSS **224.6 MiB**，最大绝对误差 **0**。这是一次本地核验。打包器会在报告中记录各次运行的资源使用和通过状态。[打包器](competition/package_model.py) |
| 影子运行中断 | 预测和 JSON 清单分开写入。重用前核对两者是否齐全，并校验股票支持、轮次、版本和哈希。对不完整目录，使用新的输出目录重跑。成绩单区分临时分数和已结算分数。[快照校验](competition/shadow_challenger.py) · [成绩单](competition/live_scorecard.py) |
| 账户操作 | 离线研究无需凭据。只读成绩单和激活命令从运行环境读取认证信息。门限模块检查目标、版本、运行时、已分配状态和 webhook 冲突，只有显式激活命令可请求远端变更。成绩单可能含账户信息，应存放于受控目录。[激活门限](competition/model_upload_gate.py) |

本项目以一次性 Python CLI 为运行单位。主要诊断接口是进程退出码、JSON 清单、逐期分数和标准输出。历史设计中的 Hybrid 外部提交仍是规划项。根目录缺少端到端 CI、统一环境锁、定时服务、自动告警及经演练的备份恢复流程。数据和模型包由运行者另行备份，Git 仅保存源码无法重建全部历史实验证据。

## 后续工作

- **近期**　先补齐回放原始键的空值检查。让核心测试在干净检出中使用合成元数据，将依赖研究归档的集成测试单列，统一可移植的数据路径和依赖版本。
- **中期**　逐轮绑定模型包、预测哈希及被选中的提交，标签成熟后在共同股票支持上验证前瞻增量。
- **长期**　补齐历史证券映射和 SEC 覆盖审计。经多期独立证据支持的特征组，再进入组合与生产准入评估。

进一步阅读可从架构盘点、数据治理和实验登记进入。贡献新实验时，应同时记录输入版本、训练截止日、验证折、证券覆盖和配对结果。[架构盘点](docs/architecture/COMPONENT_INVENTORY.md) · [数据治理](docs/data/DATA_GOVERNANCE.md) · [研究登记](docs/research/ALPHA_DISCOVERY_ENGINE.md)

项目使用了 Numerai `example-scripts` 的代码及本地扩展。上游代码保留 Numerai 的 MIT 版权声明，第一方研究代码在项目根目录尚无单独的许可证声明。[上游项目](https://github.com/numerai/example-scripts) · [上游许可证](example-scripts/LICENSE.txt)
