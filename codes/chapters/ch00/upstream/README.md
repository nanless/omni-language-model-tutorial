# 上游参考实现与四层许可隔离说明（Layer 2）

🌐 **简体中文** ｜ [English](README_EN.md)

**[← 返回教学代码索引](../../README.md)** · **[拉取与核验脚本 fetch_upstreams.py](fetch_upstreams.py)** · **[上游锁表 SOURCES.lock.json](../SOURCES.lock.json)** · **[第三方许可 THIRD_PARTY.md](../THIRD_PARTY.md)** · **[算法覆盖表 COVERAGE.md](../COVERAGE.md)** · **[7 篇 Layer-2 源码手册](../research/README.md)**

本目录是全书 **Layer-2 上游开源参考仓库**的本地按需隔离工作区，配合上级目录中的 [`SOURCES.lock.json`](../SOURCES.lock.json)（141 个已核验仓库索引）与 [`THIRD_PARTY.md`](../THIRD_PARTY.md) 共同维护“零 GPU 教材核”与“第三方重型实现”的清晰边界。

## 两层架构边界：Layer-1 教学核 vs Layer-2 上游参考仓

本仓库严格分离两类代码资产，确保初学者零门槛复现，同时方便研究者与工程师深入一手开源源码：

- **Layer 1（本仓库零 GPU 纯 NumPy 教学核）**：位于 [`codes/chapters/`](../../README.md) 下的 35 个纯 NumPy 模块、331 道编号练习、15 套共 102 段确定性 WAV 与 88 份分图数值报告。全部代码在主 `.venv`（仅 6 个轻量包）中离线运行，不依赖 PyTorch、CUDA、外部权重或商业 API 密钥。
- **Layer 2（上游参考仓与 GPU 复现手册）**：由 [`SOURCES.lock.json`](../SOURCES.lock.json) 登记 141 个上游项目（`schema_version: 2.0`，提交核验于 `2026-12-08`），其中 138 仓已锁定实测 40 位提交摘要、3 仓诚实标为 `unverified_upstream`，并配合 [`fetch_upstreams.py`](fetch_upstreams.py) 与 7 篇 [Layer-2 源码与 GPU 复现手册](../research/README.md) 记录真实入口路径、张量轴序对照与隔离环境复现配方。

本地按需检出的第三方仓库默认存放在本目录下的 `_downloads/` 中。该路径已列入仓库根目录 [`.gitignore`](../../../../.gitignore)，不会随本教材 Git 提交发布；其中的上游 `README`、源码与脚本均保留原项目许可证，不属于本仓库的 [MIT](../../../../LICENSE) 或 [CC BY-NC-SA 4.0](../../../../LICENSE-DOCS) 授权范围。

## 141 个上游仓库的四级许可分层与八大领域

在语音与全模态生态中，仅看 GitHub 根目录 `LICENSE` 文件容易遗漏权重与数据传染条款。本仓库在 [`SOURCES.lock.json`](../SOURCES.lock.json) 中按**四层合规维度**（代码许可 × 权重许可 × 上游数据遗传条款 × 内嵌第三方依赖）逐条记录，并将上游项目按使用风险划分为四个许可层级：

| 许可层级 | 适用范围与典型条款 | 本仓代表项目示例 | 隔离与商用核验要点 |
|---|---|---|---|
| **Tier 1 · Permissive（宽松商用）** | 代码与权重均为 MIT / Apache-2.0 / BSD-2/3-Clause 或 CC-BY-4.0 | `descriptinc/descript-audio-codec`、`kyutai-labs/moshi`、`Qwen3-Omni-30B-A3B`、`CosyVoice 3`、`Qwen3-TTS`、`pipecat-ai/smart-turn`、`snakers4/silero-vad`、`AudioSeal`、`ms-swift`、`verl-omni` | 保留原始署名与 NOTICE；上线前核对具体模型卡版本 |
| **Tier 2 · Weak-Copyleft & Split-Copyleft（弱著佐权与拆分传染）** | 核心库宽松，但配套 UI、可选配方或系统二进制触发 GPL/AGPL 条款 | `unslothai/unsloth`（核心 Apache-2.0 / Studio AGPL-3.0）、`Zyphra/Zonos`（`espeak-ng` GPLv3 隔离）、`X-LANCE/SLAM-LLM`（可选 GPL-3.0 子配方）、`dynamic-superb`（多许可混合） | 私有 SaaS 仅依赖宽松核心并按进程或容器边界隔离著佐权组件 |
| **Tier 3 · Non-Commercial-Research & Gated（非商用科研、门控与附加限制）** | 权重 CC-BY-NC、训练语料 NC 遗传、框架锁死、竞业/营收门槛或无根 LICENSE | `F5-TTS`/`Spark-TTS`/`X-Codec 2.0`（Emilia NC 遗传）、`EnCodec`/`AudioCraft`、`Qwen2.5-Omni-3B`、`Voxtral-4B-TTS`、`livekit/turn-detector`、`TEN-framework`、`LTX-2`、`sam-audio`、`pyannote-audio`、`asvspoof5` | 仅作学术阅读与评测对照；商业部署前须换洁净权重或另签商业授权 |
| **Tier 4 · Closed-API-Metadata-Only（闭源 API 仅元数据登记）** | 商业闭源接口无公开源码树，不进行 Git 克隆或权重拉取 | `gpt-live-1.1`、`gpt-realtime-2.1`、`gemini-4-live`、`gemini-3.8-live`、`AWS Nova 2 Sonic` 及已停服 `Hume AI` 记录 | 仅以日期戳元数据与定价基准归档于 [`reports/snapshots/2026-12.json`](../../../../reports/snapshots/2026-12.json) |

141 个已核验仓库（`status: indexed_verified`）按八大技术领域分布如下，完整 14 类高风险许可陷阱与规范迁移地址见 [手册 06](../research/06_benchmarks_errata_and_licenses.md)：

| 分类 | 领域范围 | 锁定仓库数 |
|---|---|---:|
| **Cat 1** | 音频编码器、神经编解码器与 Tokenizer | 15 |
| **Cat 2** | 开源全模态与端到端 S2S 模型 | 25 |
| **Cat 3** | ASR、TTS、音乐、音效与音视频生成模型 | 29 |
| **Cat 4** | 训练、微调与强化学习框架 | 16 |
| **Cat 5** | 推理 Serving 与端侧部署运行时 | 15 |
| **Cat 6** | Voice Agent、全双工、VAD 与轮次检测 | 13 |
| **Cat 7** | 评测框架、基准与指标工具 | 17 |
| **Cat 8** | 安全、水印、溯源与驱动数字人 | 11 |
| **合计** | **全书 8 大领域权威索引** | **141** |

## 离线优先策略、LFS 禁用与大文件稀疏排除规范

为保护本地磁盘、带宽与跨平台 CI 稳定性，本目录遵循四项工程边界：

1. **离线优先与零外部依赖**：所有 Layer-1 练习、单元测试、双语站点构建与便携 CI 均完全离线运行，不要求本地存在 `_downloads/` 缓存，也不会在默认测试中联网拉取仓库。
2. **强制禁用 Git LFS 展开**：本地按需检出第三方源码时，始终导出环境变量 `GIT_LFS_SKIP_SMUDGE=1`，并省略子模块递归拉取（`--no-recurse-submodules`），同时清理外层仓库 Git 环境变量，防止误改本教材工作区。
3. **稀疏排除巨型权重与语料二进制**：按需读码由 [`fetch_upstreams.py`](fetch_upstreams.py) 自动写入 **42 条稀疏排除规则**，仅检出源码、配置、构建定义及 `LICENSE`/`NOTICE` 文本，跳过权重（如 `*.safetensors`、`*.pt`、`*.ckpt`、`*.onnx`、`*.gguf`）、媒体（如 `*.wav`、`*.flac`、`*.mp3`、`*.mp4`）、动态库（`*.so`、`*.dylib`、`*.dll`）与大归档（`*.tar.*`、`*.zip`、`*.parquet`、`*.arrow`、`*.h5`、`*.npz`）。源码内仍可能存在内嵌常量或非标准后缀文件，因此稀疏排除属于工程防护措施，不替代逐仓许可核验。
4. **独立虚拟环境隔离**：检出上游源码不会向主 `.venv` 安装 PyTorch、CUDA、Rust 或 C++ 依赖，也不代表上游项目已编译、执行或复现论文指标；如需运行重型配方，请按 [Layer-2 手册](../research/README.md) 在仓外独立环境中操作。

## 只读核验与按需稀疏拉取工作流（`fetch_upstreams.py`）

本目录提供标准库实现的锁表核验与按需稀疏拉取脚本 [`fetch_upstreams.py`](fetch_upstreams.py)，复用 [`../io_contracts.py`](../io_contracts.py) 的严格 JSON 解析、父链路径预检与原子化报告写入契约。

脚本默认仅允许拉取已锁定提交的 `permissive` 与 `weak_copyleft` 仓库（共 110 项），默认拒绝 `non_commercial_research` 仓库（须显式传入 `--allow-non-commercial` 确认四层非商用条款），且始终拒绝拉取 `closed_api_metadata_only` 与 `unverified_upstream` 条目。

在 141 条锁表记录中，138 仓已通过实时 `git ls-remote` 或官方 API 核验并锁定 40 位提交摘要及真实根目录入口，另有 3 仓未编造摘要而诚实标为 `unverified_upstream`：`C3-26`（`tencent-ailab/SongGeneration`，上游 GitHub 返回 HTTP 404）与 `C2-21`、`C6-02`（Hugging Face Hub 在核验环境中 TLS 握手失败）。

```bash
# 1. 离线列出 141 个锁表条目的领域、许可层级、提交摘要与仓库地址
.venv/bin/python codes/chapters/ch00/upstream/fetch_upstreams.py --list

# 2. 只读核验锁表完整性并检查本地已检出工作树，向标准输出生成结构化 JSON 报告
.venv/bin/python codes/chapters/ch00/upstream/fetch_upstreams.py --verify --report

# 3. 零写入演练宽松许可仓库的完整 blobless + 42 条稀疏排除 + 固定提交检出命令
.venv/bin/python codes/chapters/ch00/upstream/fetch_upstreams.py --dry-run --tier permissive
.venv/bin/python codes/chapters/ch00/upstream/fetch_upstreams.py --dry-run --ids C1-01,C1-02

# 4. 按需拉取单个宽松许可参考仓到 _downloads/，并做离线回验
.venv/bin/python codes/chapters/ch00/upstream/fetch_upstreams.py --ids C1-02
.venv/bin/python codes/chapters/ch00/upstream/fetch_upstreams.py --verify --ids C1-02

# 5. 全仓离线发布门禁（同步校验锁表、正文、插图、站点与 PDF）
.venv/bin/python scripts/quality_check.py
.venv/bin/python scripts/run_portable_ci.py
```

如需将核验报告持久化至仓库外文件，可向 `--report` 传入显式目标路径（如 `--verify --report /tmp/upstream-verify.json`）；如需将工作树隔离到仓库外目录，可同时向拉取与 `--verify` 命令传入 `--destination`。

- 完整工具链重建与门禁入口见 [`scripts/README.md`](../../../../scripts/README.md)。
- 算法覆盖状态与明确排除范围见 [`../COVERAGE.md`](../COVERAGE.md)。
- 随仓打包第三方组件与真实短音频锚点许可见 [`../THIRD_PARTY.md`](../THIRD_PARTY.md)。
