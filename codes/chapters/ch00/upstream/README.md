# 上游参考实现与四层许可隔离说明（Layer 2）

🌐 **简体中文** ｜ [English](README_EN.md)

**[← 返回教学代码索引](../../README.md)** · **[拉取与核验脚本 fetch_upstreams.py](fetch_upstreams.py)** · **[上游锁表 SOURCES.lock.json](../SOURCES.lock.json)** · **[第三方许可 THIRD_PARTY.md](../THIRD_PARTY.md)** · **[算法覆盖表 COVERAGE.md](../COVERAGE.md)** · **[8 篇 Layer-2 源码手册](../research/README.md)**

本目录是全书 **Layer-2 上游开源参考仓库**的本地按需隔离工作区，配合上级目录中的 [`SOURCES.lock.json`](../SOURCES.lock.json)（278 个上游项目索引）与 [`THIRD_PARTY.md`](../THIRD_PARTY.md) 共同维护“零 GPU 教材核”与“第三方重型实现”的清晰边界。

使用 `.venv/bin/python scripts/review_evidence.py --upstream C1-20` 可离线查看固定版本、读过的源码位置和复现状态。完整命令和记录方式见[证据登记说明](../../../../docs/evidence-review.md)。查询不会拉取源码或改变许可选择。

## 两层架构边界：Layer-1 教学核 vs Layer-2 上游参考仓

本仓库严格分离两类代码资产，确保初学者零门槛复现，同时方便研究者与工程师深入一手开源源码：

- **Layer 1（本仓库零 GPU 纯 NumPy 教学核）**：由 [`codes/kernels/`](../../../kernels/README.md)（40 套模块化 v3 独立核 `g01`–`g40` + 6 套极速扩展题包 164 题）、[`codes/chapters/`](../../README.md)（23 套零修改向后兼容物理包 / 58 个 `core/*.py` 模块）、[`codes/omni_mini/`](../../../omni_mini/README.md)（6 站端到端流水线 `s01`–`s06`）、[`codes/toys/`](../../../toys/README.md)（18 套 `<120` 行微玩具）与 [`workshops/`](../../../../workshops/README.md)（5 营 28 项冒烟测试）构成，配套 420 道现役 CLI 题（另有 82 项归档兼容规格与 16 道 `CAP-01`–`CAP-16` 系统大题）、162 段随仓 WAV（含 18 套 112 段章节对照 WAV）、120 段真实基准 Opus 与 99 份分图数值报告。全部代码在主 `.venv`（核心仅依赖 `numpy>=1.26`，Python `>=3.10`）中离线运行，不依赖 PyTorch、CUDA、外部权重或商业 API 密钥。
- **Layer 2（上游参考仓、单卡配方与 GPU 复现手册）**：由 [`SOURCES.lock.json`](../SOURCES.lock.json) 登记 **278 个上游项目**（`schema_version: 2.1`，`verified_date: 2026-12-25`，含 267 个 GitHub + 11 个 Hugging Face 仓库），278 仓全部锁定实测 40 位提交摘要且 0 仓 `unverified_upstream`，并配合 [`fetch_upstreams.py`](fetch_upstreams.py)、[`codes/recipes/`](../../../recipes/README.md)（10 套单卡 A800 与实机配方）及 8 篇 [Layer-2 源码与 GPU 复现手册](../research/README.md) 记录真实入口路径、张量轴序对照与隔离环境复现配方。

本地按需检出的第三方仓库默认存放在本目录下的 `_downloads/` 中。该路径已列入仓库根目录 [`.gitignore`](../../../../.gitignore)，不会随本教材 Git 提交发布；其中的上游 `README`、源码与脚本均保留原项目许可证，不属于本仓库的 [MIT](../../../../LICENSE) 或 [CC BY-NC-SA 4.0](../../../../LICENSE-DOCS) 授权范围。

## 278 个上游仓库的五级许可分层与九大领域

在语音与全模态生态中，仅看 GitHub 根目录 `LICENSE` 文件容易遗漏权重、语料与依赖传染条款。[`SOURCES.lock.json`](../SOURCES.lock.json) 分列代码和权重许可，语料与依赖共用 `data_or_dep_notes` 备注。可访问性核对日期只反映链接状态。使用前请按具体版本逐层核对原条款，缺失或待核的部分保留为未知。下表的五个许可层级用于初筛。

| 许可层级 | 适用范围与典型条款 | 仓数 | 本仓代表项目示例 | 隔离与商用核验要点 |
|---|---|---:|---|---|
| **Tier 1 · Permissive（宽松商用）** | 代码与权重均为 MIT / Apache-2.0 / BSD-2/3-Clause 或 CC-BY-4.0（含合规门控商用权重） | 206 | `descript-audio-codec`、`moshi`、`MOSS-Audio-Tokenizer`、`NeuCodec`、`Qwen3-Omni`、`CosyVoice 3`、`Qwen3-TTS`、`LLaDA`、`mdlm`、`bd3lms`、`Granite 5.0 TurboCTC`、`NVIDIA/NeMo`（Sortformer v2/v2.1）、`pyannote-audio`、`smart-turn`、`silero-vad`、`AudioSeal`、`ms-swift` | 保留原始署名与 NOTICE；HF 门控鉴权不等同于非商用，上线前核对具体权重卡 |
| **Tier 2 · Weak-Copyleft & Split-Copyleft（弱著佐权与拆分传染）** | 核心库宽松，但配套可选配方、标注或系统二进制触发 GPL/LGPL/SA 条款 | 4 | `Zyphra/Zonos`（`espeak-ng` GPLv3 隔离）、`X-LANCE/SLAM-LLM`（可选 GPL-3.0 子配方）、`facebookresearch/SimulEval`（CC-BY-SA-4.0）、`mulab-mir/muchomusic`（MIT + CC-BY-SA-4.0） | 私有 SaaS 仅依赖宽松核心并按进程或容器边界隔离著佐权组件 |
| **Tier 2b · Strong-Copyleft（强著佐权独立隔离）** | 仓库主干或根协议含 GPL-3.0 / AGPL-3.0 强传染条款，默认拒绝自动拉取 | 2 | `Plachtaa/seed-vc`（`C9-08`，GPL-3.0 变声）、`unslothai/unsloth`（`C4-07`，根 `COPYING` / Studio 为 AGPL-3.0） | 默认 `fetch_enabled: false`；须显式传入 `--allow-copyleft` 检出，闭源商业产品需独立进程隔离或另选替代方案 |
| **Tier 3 · Non-Commercial-Research & Restricted（非商用科研与附加门槛）** | 权重 CC-BY-NC、训练语料 NC 遗传、框架锁死、地域禁令、营收/DAU 门槛或无根 LICENSE | 66 | `F5-TTS`/`Spark-TTS`/`X-Codec 2.0`/`LLaSE-G1`（Emilia NC 遗传）、`EnCodec`/`AudioCraft`、`Voxtral-4B-TTS`、`Baichuan-Omni-1.5`、`HunyuanVideo-Foley`、`DIFFA`、`dynamic-superb`（无根 LICENSE）、`livekit/turn-detector`、`TEN-framework`、`LTX-2/2.5`、`sam-audio`、`SongGeneration` | 默认拒绝拉取，须传 `--allow-non-commercial` 确认四层限制；商用前换洁净权重或另签商业授权 |
| **Tier 4 · Closed-API-Metadata-Only（闭源 API 仅元数据登记）** | 商业闭源接口无公开源码树，不进行 Git 克隆或权重拉取 | 0 | `gpt-live-1.2`、`gpt-realtime-2.1`、`gemini-live-1/duplex-1`、`gemini-4-live`、`Nova 2.5 Sonic`、`Grok Voice 3.0`、`Voxtral 3.1` 与已停服 `Hume AI` | 仅以日期戳元数据与定价基准归档于 [`reports/snapshots/2026-12.json`](../../../../reports/snapshots/2026-12.json) 及 [`ecosystem/`](../../../../ecosystem/README.md) |

全表 **278 个锁表仓库**（267 GitHub + 11 Hugging Face）均为 `status: indexed_verified` 与 `fetch_status: pinned`（0 仓 `unverified_upstream`，统计截止 `2026-12-25`），按九大技术领域分布如下；完整 29 类高风险许可陷阱（`L01`–`L29`）与规范迁移地址见 [手册 06](../research/06_benchmarks_errata_and_licenses.md)：

| 分类 | 领域范围 | 锁定仓库数 |
|---|---|---:|
| **Cat 1** | 音频编码器、神经编解码器与 Tokenizer | 32 |
| **Cat 2** | 开源全模态与端到端 S2S 模型 | 49 |
| **Cat 3** | ASR、TTS、音乐、音效与音视频生成模型 | 68 |
| **Cat 4** | 训练、微调与强化学习框架 | 18 |
| **Cat 5** | 推理 Serving 与端侧部署运行时 | 18 |
| **Cat 6** | Voice Agent、全双工、VAD 与轮次检测 | 23 |
| **Cat 7** | 评测框架、基准与指标工具 | 35 |
| **Cat 8** | 安全、水印、溯源与驱动数字人 | 17 |
| **Cat 9** | 语音增强、音频编辑、变声、临床与生物声学 | 18 |
| **合计** | **全书 9 大领域权威索引（100% 实测锁定，2026-12-25）** | **278** |

## 离线优先策略、LFS 禁用与大文件稀疏排除规范

为保护本地磁盘、带宽与跨平台 CI 稳定性，本目录遵循四项工程边界：

1. **离线优先与零外部依赖**：所有 Layer-1 练习、独立核、单元测试、双语站点构建与便携 CI 均完全离线运行，不要求本地存在 `_downloads/` 缓存，也不会在默认测试中联网拉取仓库。
2. **强制禁用 Git LFS 展开**：本地按需检出第三方源码时，始终导出环境变量 `GIT_LFS_SKIP_SMUDGE=1`，并省略子模块递归拉取（`--no-recurse-submodules`），同时清理外层仓库 Git 环境变量，防止误改本教材工作区。
3. **稀疏排除巨型权重与语料二进制**：按需读码由 [`fetch_upstreams.py`](fetch_upstreams.py) 自动写入 **42 条稀疏排除规则**，仅检出源码、配置、构建定义及 `LICENSE`/`NOTICE` 文本，跳过 `*.safetensors`、`*.bin`、`*.pt`、`*.pth`、`*.ckpt`、`*.onnx`、`*.gguf` 等权重文件、媒体（`*.wav`、`*.flac`、`*.mp3`、`*.mp4`）、动态库（`*.so`、`*.dylib`、`*.dll`）与大归档（`*.tar.*`、`*.zip`、`*.parquet`、`*.arrow`、`*.h5`、`*.npz`）。稀疏排除属于工程防护措施，不替代逐仓许可核验。
4. **独立虚拟环境隔离**：检出上游源码不会向主 `.venv` 安装 PyTorch、CUDA、Rust 或 C++ 依赖，也不代表上游项目已编译、执行或复现论文指标；如需运行重型配方，请按 [`codes/recipes/`](../../../recipes/README.md) 与 [Layer-2 手册](../research/README.md) 在仓外独立环境中操作。

## 只读核验与按需稀疏拉取工作流（`fetch_upstreams.py`）

本目录提供纯标准库实现的锁表核验与按需稀疏拉取脚本 [`fetch_upstreams.py`](fetch_upstreams.py)，复用 [`../io_contracts.py`](../io_contracts.py) 的严格 JSON 解析、父链路径预检与原子化报告写入契约。

脚本默认仅允许拉取已锁定提交的 `permissive` 与 `weak_copyleft` 仓库（共 **210** 项：`permissive` 206 + `weak_copyleft` 4）；默认拒绝 **68** 项隔离仓库，包含 `strong_copyleft`（2 项，须显式传入 `--allow-copyleft`）与 `non_commercial_research`（66 项，须显式传入 `--allow-non-commercial`），且始终拒绝拉取 `closed_api_metadata_only` 与 `unverified_upstream` 条目。

全部 278 条锁表记录均已通过实时 `git ls-remote` 或官方 API 核验，锁定 40 位提交摘要与真实根目录入口。关键规范入口包括：`C2-14` 锁定 `mistralai/mistral-common`，`C3-26` 锁定官方 Hugging Face Space `tencent/SongGeneration`，`C2-21` 与 `C6-02` 均已锁定实测 40 位提交摘要。

```bash
# 1. 离线列出 278 个锁表条目的领域、许可层级、提交摘要与仓库地址
.venv/bin/python codes/chapters/ch00/upstream/fetch_upstreams.py --list

# 2. 只读核验锁表完整性并检查本地已检出工作树，向标准输出生成结构化 JSON 报告
.venv/bin/python codes/chapters/ch00/upstream/fetch_upstreams.py --verify --report

# 3. 零写入演练宽松许可仓库的完整 blobless + 42 条稀疏排除 + 固定提交检出命令
.venv/bin/python codes/chapters/ch00/upstream/fetch_upstreams.py --dry-run --tier permissive
.venv/bin/python codes/chapters/ch00/upstream/fetch_upstreams.py --dry-run --ids C1-01,C1-02

# 4. 强著佐权（GPL-3.0/AGPL-3.0）与非商用科研仓库须显式确认对应标志才允许演练或拉取
.venv/bin/python codes/chapters/ch00/upstream/fetch_upstreams.py --dry-run --ids C9-08 --allow-copyleft
.venv/bin/python codes/chapters/ch00/upstream/fetch_upstreams.py --dry-run --ids C1-03 --allow-non-commercial

# 5. 按需拉取单个宽松许可参考仓到 _downloads/，并做离线回验
.venv/bin/python codes/chapters/ch00/upstream/fetch_upstreams.py --ids C1-02
.venv/bin/python codes/chapters/ch00/upstream/fetch_upstreams.py --verify --ids C1-02

# 6. 全仓离线发布门禁（含 6 大 Wave-0 守卫与中英双门禁）
.venv/bin/python scripts/quality_check.py --pdf-mode release-manifest
.venv/bin/python scripts/quality_check_en.py --pdf-mode release-manifest
.venv/bin/python scripts/run_portable_ci.py --profile ci-headless
```

如需将核验报告持久化至仓库外文件，可向 `--report` 传入显式目标路径（如 `--verify --report /tmp/upstream-verify.json`）；如需将工作树隔离到仓库外目录，可同时向拉取与 `--verify` 命令传入 `--destination`。

- 完整工具链重建与门禁入口见 [`scripts/README.md`](../../../../scripts/README.md)。
- 算法覆盖状态与明确排除范围见 [`../COVERAGE.md`](../COVERAGE.md)。
- 随仓打包第三方组件许可见 [`../THIRD_PARTY.md`](../THIRD_PARTY.md)，仓库级第三方声明（含离线 MathJax/SRE、真实真人语音切片与一手论文原图）见根目录 [`THIRD_PARTY.md`](../../../../THIRD_PARTY.md)。
