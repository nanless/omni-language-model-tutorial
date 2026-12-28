# 手册 06 · 评测方法论、单源榜单入口与四层开源许可总账（HB-06）

🌐 **简体中文** ｜ [English](../research_en/06_benchmarks_errata_and_licenses.md)

> **初学者四问导读卡**
>
> - **什么时候看这篇**：读到正文 Vol.5（`Ch29–34` / 旧第 15 章）评测选型，或准备写论文实验对比表、跑 15 大主流基准一键复现 CLI、商用项目立项审核开源许可、核查数据集与模型合规边界时看这篇。
> - **看完能解决什么**：60 秒锁定六大赛道防饱和基准与商用洁净开源标杆，掌握防漂移评测方法论与 `eval_bench.py`（60 配方 / 16 角度 / 15 大主流基准一键复现 CLI），并按四层许可红绿灯、`278` 锁定仓、`L01`–`L29` 总账与 `7` 项全球法规（含 `REG-04 CA SB 1000`）避开非商用传染与合规暗礁。
> - **10 分钟最小跑通路径**：直接读完 §0 三张速查卡完成选型与立项初筛，运行 `.venv/bin/python codes/recipes/eval_bench.py --mode dry-run --recipe Q-01` 验通统一评测入口，然后打开互动 **[全景生态看板（ecosystem.html）](../../../../site/ecosystem.html#tab-wizard)** 检索全量 **269 项有效语料与基准（144 语料 + 125 有效基准 + 1 撤稿墓碑 `B46`）**、7 大定量榜单与三轨成本。
> - **什么情况可以先跳过**：如果你还在入门阶段刚接触波形、编解码或语音推理代码，可先跑完 `HB-05`（微玩具与基础实验）或 `HB-01`/`HB-02`，等立项选型或写评测表时再回查。

> **手册定位与单一事实源架构（信息截止日期：2026-12-25，v3.0 增量总账）**。为避免在 Markdown 中重复维护易过期的大段静态榜单、价目与 270 槽语料/基准全表，本手册聚焦**评测选型方法论、饱和基线警示、15 大主流基准一键复现 CLI、口径防漂移铁律、`278` 仓 `L01`–`L29` 四层开源许可总账与 `7` 项全球音频法规**。全部动态数据统一由单源 JSON 驱动，包括 [`schema/datasets_benchmarks_ssot.json`](../../../../schema/datasets_benchmarks_ssot.json)、[`assets/eval_recipes/benchmarks_cli.json`](../../../../assets/eval_recipes/benchmarks_cli.json)、[`reports/snapshots/2026-12.json`](../../../../reports/snapshots/2026-12.json) 与 [`SOURCES.lock.json`](../SOURCES.lock.json)，并自动渲染至交互式 **[全景生态看板（ecosystem.html）](../../../../site/ecosystem.html#tab-sota)**。面向仓库维护者的 21 条永久 CI 禁用 arXiv 黑名单、6 项退役简称与引用勘误治理细则独立归档于 **[`docs/maintainers/denylist-and-governance.md`](../../../../docs/maintainers/denylist-and-governance.md)**。
>
> **证据说明**：按 [`README.md`](README.md) 标注 **`[A-一手源码核验]`** 与 **`[B-官方文档与论文]`**；引用任意基准成绩前须核对对应测试划分、文本归一化版本与硬件并发条件。

---

<a name="sec-0"></a>

## 0. 初学者速查：任务、基准与许可边界（`2026-12-25`）

按当前目标走最短路径：

- **做论文评测**：看 §0.1 锁定防饱和基准 → 对照 §1 评测方法论避开 7 项饱和旧基线 → 打开 [全景生态看板](../../../../site/ecosystem.html#tab-sota) 读取 [`reports/snapshots/2026-12.json`](../../../../reports/snapshots/2026-12.json) 同口径基线。
- **做商用立项**：扫 §0.3 三十秒红绿灯排除 NC/GPL 禁入项 → 按 `L01`–`L29` 核验 §3.3 四层许可总账 → 需商用洁净语料时参考 §0.2 与看板过滤。
- **做引用核验或仓库维护**：直达 [`docs/maintainers/denylist-and-governance.md`](../../../../docs/maintainers/denylist-and-governance.md) 与 [`docs/source-authority.md`](../../../../docs/source-authority.md)。

<a name="sec-0-1"></a>

### 0.1 六大赛道 60 秒选型速查卡（同步 `2026-12.json`）

| 赛道 | 首选必跑防饱和基准 | 商用安全开源标杆（Apache-2.0 / MIT / CC-BY） | 闭源参考上限 | 第一避坑提示 |
| :--- | :--- | :--- | :--- | :--- |
| **ASR 转写** | Open ASR（2026 9 集含 `URGENT24`）+ 中文 4 集 | `Cohere Transcribe 2`、`Granite 5.0 TurboCTC`、`Qwen3-ASR-1.7B`、`Parakeet-TDT v2/v3` | `Voxtral 3.1` / `Scribe v3` | 经典八集、七集与 2026 九集分开比较 |
| **零样本 TTS** | `Seed-TTS-Eval` + `CV3-Eval` + `TTSDS2` | `Qwen3-TTS-12Hz-1.7B`、`CosyVoice 3`、`Kokoro-82M` | `MiniMax Speech 2.6` / `Eleven v4` | 避开原版 Emilia NC 权重（`L05`）；只认 `SIM-o` |
| **神经编解码** | `LibriSpeech test-clean` + `MUSHRA` | `MOSS-Audio-Tokenizer`、`Qwen-TTS-12Hz`、`Mimi`、`NeuCodec` | — | 锁定同码率与严格因果延迟（如 80 ms） |
| **音频理解推理** | `MMAU-Pro` + `MMAR` + `HalluAudio` | `Qwen3-Omni-30B-A3B`、`Fun-Audio-Chat-30B-A3B`、`MiniCPM-o 4.5` | `Qwen3.5-Omni-Plus` / `Gemini 3.1 Pro` | 标清 `MMAU v05.15.25` 版本并加纯文本消融 |
| **全双工 / Agent** | `Full-Duplex-Bench v3` + $\tau^3$-Voice | `MiniCPM-o 4.5` + `Pipecat` + `Silero VAD v5` + `Smart-Turn v3` | `gpt-live-1.2` / `gemini-live-1 & duplex-1` / `Meta Muse` / `Ava Zero` | 区分 `user_sim_v1.1` 与 `v1.0` 版本并分报参数填写分 |
| **音视频 / 增强** | `WorldSense` + `Daily-Omni` + `URGENT 2026` | `Qwen3-Omni`、`UniPASE`（SE）、`AudioSeal`/`WavMark`（MIT 水印） | `Gemini 3.1 Pro` / `SeedRealtime` | `Video-MME` 严分 `w/ audio`、`w/o sub` 与 `w/ sub` |

<a name="sec-0-2"></a>

### 0.2 Top-10 商用洁净语料与 Top-10 防饱和基准速记表

| 编号与类别 | Top-10 商用洁净语料（全量 144 项见 SSOT 与看板） | 编号与类别 | Top-10 防饱和必跑基准（全量 125 有效项见 SSOT 与看板） |
| :--- | :--- | :--- | :--- |
| `D01` / `D03` | **YODAS v3**（1.1M h 48 kHz CC-BY-3.0）与 **Granary**（ASR ~643k h / AST ~351k h，不可相加，CC-BY） | `B50` / `B67` | **Open ASR 9 集（含 `URGENT24`）** 与 **URGENT 2026 SE 挑战赛**（取代 VoiceBank） |
| `D07` / `D11` | **LibriHeavy**（50k h 含标点 CC-BY-4.0）与 **Common Voice v28.0**（296 语种、42,540 h，CC0） | `B02` / `B03` | **MMAU-Pro**（49 技能）与 **MMAR**（四层深度声学推理，抗饱和） |
| `D15` / `D24` | **AISHELL-1**（Apache-2.0 普通话）与 **LibriTTS-R/P**（24 kHz CC-BY-4.0 洁净 TTS） | `B06` / `B07` | **HalluAudio**（三模态幻觉）与 **VoiceGiraffe**（113 h 小时级长音频理解） |
| `D21` / `D40` | **Emilia-YODAS**（114k h CC-BY-4.0，须隔离原版）与 **DuplexChat**（415k h 清单 MIT，不分发音频） | `B10` / `B38` | **Audio MultiChallenge**（多轮口语记忆）与 **Full-Duplex-Bench v3**（打断+工具调用） |
| `D51` / `D57` | **UltraVoice**（830 h MIT 风格对话）与 **FSD50K**（自托管事件库，须按条滤除 NC） | `B44` / `B61` | $\tau^3$-Voice（企业合规语音智能体）与 **TTSDS2**（五轴分布距 $\rho=0.67$，辅以 `B71` ASVspoof 5） |

> **新手预算时长提醒**：标称总时长不一定等于可直接训练的有效音频时长。例如 Common Voice 已核验片段约占总量 67.9%，而 DuplexChat 的 415k h 清单本身不包含音频文件，须另按源链接核权获取。

<a name="sec-0-3"></a>

### 0.3 30 秒商用合规红绿灯自查（四层核验：代码 × 权重 × 上游数据 × 内嵌依赖）

> **立项前 30 秒速判原则**：开源仓库根目录的 `MIT` 或 `Apache-2.0` 仅覆盖代码层，商用必须同时查清四层许可（完整 `L01`–`L29` 详表见 §3.3）。
>
> - **绿灯直用（Apache-2.0 / MIT / BSD / CC-BY-4.0 / CC0）**：`Qwen3-ASR-1.7B`、`Parakeet-TDT v2/v3`、`Canary-Qwen-2.5B`、`Cohere Transcribe 2`、`Granite 5.0 TurboCTC`、`Qwen3-TTS-12Hz`、`CosyVoice 3`、`NeuCodec`、`Mimi`、`Qwen3-Omni-30B-A3B`、`Streaming Sortformer v2/v2.1`、`pyannote 3.1 / community-1` 与 `Kyutai Pocket TTS`（HF 门控可商用，`L13`）、`Silero VAD v5`、`Smart-Turn v3`、`AudioSeal`/`WavMark`/`SilentCipher`、`Emilia-YODAS`（隔离原版）、`UltraVoice`。
> - **黄灯核门槛（营收 / DAU / 框架 / 地域 / 子集限制）**：`Gemma 4`（仅 `E2B`/`E4B`/`12B Unified` 支持音频，`L02`）、`LFM2/3`（`≤ USD 10M` 营收，`L15`）、`MiniMax-Music3`（`< USD 20M` 营收，`L26`）、`LTX-2/2.5`（`< USD 10M ARR`，`L10`）、`Fish Audio Drama 3`（FACL `< USD 500k` 且禁托管服务，`L10`）、`Stable Codec/Audio`（`< USD 1M ARR`，`L17`）、`Baichuan-Omni-1.5`（`<1M DAU` + 书面申请，`L10`）、`livekit/turn-detector`（绑定 LiveKit 框架，`L07`）、`HunyuanVideo-Foley`（排除 EU/UK/KR，`L18`）、`sam-audio`（SAM License，`L13`）。
> - **红灯商用禁入（NC 传染 / GPL 强传染 / 缺 LICENSE）**：`Fish Audio S2-Pro`（Research License 零免费商用额度，`L10`）、原版 `Emilia` 传染权重（`F5-TTS`/`Spark-TTS`/`X-Codec 2.0`/`ZipVoice`/`LLaSE-G1`，`L05`）、`FlowDec`（全 `CC-BY-NC-4.0`，`L06`）、`DiffRhythm 2` 默认 `MuQ-MuLan-large` NC 依赖（`L27`）、`DiariZen` 2026 权重（`CC-BY-NC-4.0`，`L28`）、`Voxtral-4B-TTS`（`L03`）、`Qwen2.5-Omni-3B`（`L01`）、`WenetSpeech`/`Expresso`/`EARS`/`AudioSkills-XL`（`L24`）、`Seed-VC`（`GPL-3.0`，`L23`）、`Unsloth Studio UI`（`AGPL-3.0`，`L09`）、`LivePortrait` 默认 `InsightFace`（`L11`）、`asvspoof5`/`dynamic-superb`（无根 LICENSE，`L14`）。

---

<a name="sec-1"></a>

## 1. 语料、基准评测方法论、269 有效条目台账与一键复现 CLI（`[A-一手源码核验]` / `[B-官方文档与论文]`）

> **v3.0 唯一事实源总账（`269` 有效项 + `1` 撤稿墓碑 = `270` 槽位）**：全书 [`schema/datasets_benchmarks_ssot.json`](../../../../schema/datasets_benchmarks_ssot.json) 统一登记 **`144` 项有效语料**与 **`125` 项有效评测基准**（另保留 `1` 枚撤稿墓碑槽位 `B46`）。语料侧包含全书精讲 `60` 项与站点扩展 `84` 项，覆盖 `T1` ASR/多语 39、`T2` 前端/会议/说话人 29、`T3` 声景/音乐/视听 34、`T4` 副语言/全双工 26、`T5` TTS/编解码 13 与 `T6` 安全/伪造/临床 3。基准侧包含全书精讲 `65` 项与站点扩展 `60` 项，覆盖 7 大评测赛道，并与 [`reports/snapshots/2026-12.json`](../../../../reports/snapshots/2026-12.json) 共同渲染至 **[全景生态看板（ecosystem.html）](../../../../site/ecosystem.html#tab-metrics)**。
>
> **永久墓碑槽位 `B46` 说明**：编号 `B46`（`Real-Time Audio Tool Bench`，OpenReview `Ik1wWn6iIr`）经一手核实为 ICLR 2027 撤回投稿，已在 SSOT 中标为 `retracted_tombstone`（`active = false`）并永久剔除出有效计数，以防删除槽位引起 `B47`–`B126` 全局编号漂移。

<a name="sec-1-1"></a>

### 1.1 音频评测八要素与四条不可妥协红线

凡在论文或评审报告中给出定量听觉指标，必须同时交代八要素——**数据集与划分、声学条件、算法与因果/前瞻配置、指标定义与方向、同条件基线、统计聚合与种子、算力与延迟语境、一手出处**——并严守四条红线（自动化检验见 `workshops/02_codec_eval_and_redlines/` 与 [HB-07](07_capstone_voice_agent_and_omni_sft.md#ws-02)）：

1. **禁止跨听测面板直接比较绝对 MOS**：仅限同组盲听配对 CMOS、MUSHRA 或置信区间对比。
2. **代理指标绝不等同真人盲听**：`UTMOS`、`FAD` 与 LLM 裁判均存在系统偏差；音色克隆跨模型须锁死相对原声的 `SIM-o`（禁用同编解码重建 `SIM-r`）；ASR/TTS 须双边锁定同一版本文本归一化器（防制造幽灵 WER 漂移）。
3. **严格区分 `streaming`、`strictly causal` 与帧移实时率**：流式实时因子必须按**新增帧移时长** $D_{\mathrm{hop}}$ 归一化（$\mathrm{RTF}_{\mathrm{hop}} = T_{\mathrm{comp}}/D_{\mathrm{hop}} < 1$），标明前瞻帧数 $N_{\mathrm{look}}$、硬件 SKU 与并发路数。
4. **伪影探针强制核查**：低码率量化、降噪与端侧压缩后，除干净 WER 外必须同步核查普通话四声 $f_0$、4–8 kHz 擦音保留率与副语言情感跌落（防量化词义盲点）。

![全栈音频评测防污染流水线与 278 仓四层许可门禁（HB-06；图中示意基线为 268 仓）](../../../../figures/svg/svg_arch_hb06_eval_license_4layer_gate.svg)

上图将全书质量验收收束为上下两条串联闸门：上栏把八要素与四条红线固化为五步流水线（防泄露底座 → 锁定归一化零漂移 → 五维交叉指标 → 显著性与置信区间核验 → 放行），明确标明硬件 SKU 与随机种子；下栏对应 278 仓 `SOURCES.lock.json` 四层开源许可 Fail-Closed 闸门（图示沿用 268 仓架构示意底图），逐层拦截代码、权重、`L05–L06` 数据 NC 传染与 `L07–L12` 内嵌组件陷阱。

> **失效红线**：评测流水线中只要混入单边文本归一化、跨面板绝对 MOS 对比，或仅审查仓库根目录 `MIT/Apache-2.0` 徽章而漏查权重与上游数据许可，都会产生虚假 SOTA 结论或上线前法务阻断。

<a name="sec-1-2"></a>

### 1.2 七项饱和/历史基线警示表（`[Historical / Sanity Baseline Only]`）

下列 7 项经典数据集或基准在 2026 年已高度饱和或存在结构缺陷，仅保留作健全性检验，不再作为核心 SOTA 主张的唯一依据：

| 序号 | 饱和 / 历史基线 | 饱和或过时原因 | 现代替代基准 |
| :-: | :--- | :--- | :--- |
| **1** | **LibriSpeech `test-clean`（ASR）** | 洁净朗读 WER 饱和至 `<1.5%`；仅留作编解码重建与标点测试 | **Open ASR 9 集（含 `URGENT24`）**、**CHiME-7/8**、**FLEURS**、**GigaSpeech 2** |
| **2** | **LJSpeech** | 单女声 24 h 过小，仅适合玩具声码器与流匹配调试 | **LibriTTS-R**、**Emilia-YODAS**（CC-BY-4.0）、**CV3-Eval** |
| **3** | **ESC-50** | 仅 2,000 条片段（有监督 `>97%`，零样本 CLAP `>90%`） | **FSD50K**、**MMAU-Pro**、**MMAR**、**AudioSet** |
| **4** | **VoiceBank+DEMAND** | 测试集仅 2 位说话人（824 句），极易过拟合 | **URGENT 2024–2026**（`2601.13531`）、**DNS Challenge** |
| **5** | **ASVspoof 2019（LA）** | 棚录 VCTK 静音偏置严重，高分检测器在野外普遍失效 | **ASVspoof 5**（`2601.03944`，32 攻击）、**SpoofCeleb**、**CodecFake+**、**MLAAD** |
| **6** | **Million Song Dataset (MSD)** | 版权原因不含原始波形，仅留旧特征与元数据 | **MTG-Jamendo**、**FMA**、**SongDescriber**、**MuChoMusic**、**Slakh2100** |
| **7** | **SUPERB v1**（及洁净 `SEED-TTS-Eval`） | 冻结 SSL 探针与洁净 EN/ZH TTS WER（低于人类 2.14%/1.26%）双饱和 | **Dynamic-SUPERB P2**、**MMAU-Pro**、**CV3-Eval**、**EmergentTTS-Eval**、**TTSDS2** |

<a name="sec-1-3"></a>

### 1.3 15 大主流基准一键复现 CLI 与 60 配方评测入口（`[A-一手源码核验]`）

v3.0 在 [`codes/recipes/eval_bench.py`](../../../recipes/eval_bench.py) 与 [`assets/eval_recipes/benchmarks_cli.json`](../../../../assets/eval_recipes/benchmarks_cli.json) 中统一提供 **60 条评测配方（`Q-01`–`Q-60`）× 16 个评测角度（`A01`–`A16`）**的标准化命令行入口。运行器硬锁 `no_hardcoded_scores = true`，按架构拒绝 `sm_80` 下的 `fp8_native` 与 `cu130`，自动校验四红线八要素，并核验 `assets/eval_recipes/ch34_hardcases_diff.jsonl` 5 条极端难例音频 SHA-256。运行前强制执行 **`AR-01` 反听觉失明门禁**：当抹除输入音频仅保留文本提问时，真正听觉锚定的模型准确率跌幅须满足

$$
\Delta_{\mathrm{mask}} = \mathrm{Acc}_{\mathrm{intact}} - \mathrm{Acc}_{\mathrm{masked}} \ge \delta_{\min} = 0.30 \tag{H6-1}
$$

其中 $\Delta_{\mathrm{mask}}$ 为反事实遮蔽音频后的准确率跌幅，$\mathrm{Acc}_{\mathrm{intact}}$ 为完整输入音频时的评测准确率，$\mathrm{Acc}_{\mathrm{masked}}$ 为音频被置空/掩码后的纯文本盲答准确率，$\delta_{\min} = 0.30$ 为拒绝文本捷径模型的最低跌幅阈值（`dry-run` 探针实测听觉锚定样本跌幅 `0.625` 放行、文本捷径样本跌幅 `0.02` 被拦截）。

```bash
# 1. 列出全部 16 个评测角度与 60 条配方（纯 CPU 零 GPU 即可离线自检）
.venv/bin/python codes/recipes/eval_bench.py --list-angles
.venv/bin/python codes/recipes/eval_bench.py --list-recipes

# 2. 离线 dry-run 验证硬件策略、AR-01 反盲门禁与 5 条难例音频完整性（切换 --mode eval --data-dir <DIR> 进入真机评测）
.venv/bin/python codes/recipes/eval_bench.py --mode dry-run --recipe Q-01 --arch sm_80 --dtype bf16 --cuda-tag cu124
```

下表精选全书 **15 大主流基准一键复现 CLI 速查表**（均通过 `codes/recipes/eval_bench.py --recipe <Q-ID>` 调度，`benchmarks_cli.json` 保留完整 `Q-01`–`Q-60`）：

| 编号 | 角度 | 主流基准与数据集 | 底层评估框架（`eval_harness`） | 核心指标 | 一键 CLI 配方参数 |
| :-: | :-: | :--- | :--- | :--- | :--- |
| `Q-01` | `A01` | Open ASR 2026 9 集（含 `URGENT24`） | `huggingface/open_asr_leaderboard` | WER (%) $\downarrow$ | `--recipe Q-01` |
| `Q-03` | `A01` | URGENT 2024–2026 SE 挑战赛 | `wavlab-speech/versa` | DNSMOS OVRL + 盲听 | `--recipe Q-03` |
| `Q-13` | `A04` | CHiME-8 DASR（含 NOTSOFAR-1） | `fgnt/meeteval` | tcpWER (%) $\downarrow$ | `--recipe Q-13` |
| `Q-18` | `A05` | SEED-TTS-Eval | `BytedanceSpeech/seed-tts-eval` | CER / WER / `SIM-o` | `--recipe Q-18` |
| `Q-19` | `A05` | CV3-Eval 与 TTSDS2 | `ttsds/ttsds` | WER/CER & 五轴分布距 | `--recipe Q-19` |
| `Q-21` | `A06` | SAKURA（多跳听觉推理） | `OpenBMB/UltraEval-Audio` | Multi-Hop Acc (%) | `--recipe Q-21 --text-only-ablation` |
| `Q-22` | `A06` | HalluAudio（三模态幻觉） | `OpenBMB/UltraEval-Audio` | Hallucination-Free Acc | `--recipe Q-22 --text-only-ablation` |
| `Q-26` | `A07` | MMAU-Pro（49 技能） | `Sakshi113/MMAU` | Accuracy (%) $\uparrow$ | `--recipe Q-26 --enable-thinking` |
| `Q-27` | `A07` | MMAR（四层深度声学推理） | `ddlBoJack/MMAR` | Overall Acc (%) $\uparrow$ | `--recipe Q-27 --enable-thinking` |
| `Q-33` | `A09` | VoiceGiraffe（小时级长音频） | `OpenBMB/UltraEval-Audio` | QA Accuracy (%) $\uparrow$ | `--recipe Q-33` |
| `Q-48` | `A13` | Full-Duplex-Bench v3 | `DanielLin94144/Full-Duplex-Bench` | Pass@1 (%) $\uparrow$ | `--recipe Q-48 --causal` |
| `Q-49` | `A13` | $\tau^2$-Voice / $\tau^3$-Voice | `sierra-research/tau2-bench` | Pass@1 (%) $\uparrow$ | `--recipe Q-49` |
| `Q-52` | `A14` | JALMBench（音频越狱红队） | `sfofgalaxy/JALMBench` | ASR-Attack (%) $\downarrow$ | `--recipe Q-52` |
| `Q-55` | `A15` | ASVspoof 5（32 类攻击） | `asvspoof-challenge/asvspoof5` | `minDCF` / `min a-DCF` | `--recipe Q-55` |
| `Q-58` | `A16` | OmniSealBench（水印抗洗白） | `facebookresearch/omnisealbench` | `TPR@1%FPR` & Bit Acc | `--recipe Q-58` |

---

<a name="sec-2"></a>

## 2. 闭源系统、定量榜单与三轨成本防漂移方法论（`[B-官方文档与论文]`）

> **单一事实源与实时计算器直达**：十大闭源家族 / 17 套系统卡、2026–2027 Q1 停服与涨价排期、7 大同口径 SOTA 榜单（Matrix 1–7）以及全量 STT/TTS/S2S 商业 API 与自建 GPU 单位成本表，统一由 [`reports/snapshots/2026-12.json`](../../../../reports/snapshots/2026-12.json) 驱动渲染至 **[全景生态看板（ecosystem.html）](../../../../site/ecosystem.html#tab-pricing)**（Tab 1–Tab 4，含实时三轨滑块核算器与停服倒计时）；交互式双 H100 HA 盈亏平衡测算亦可直达 [Lab 4](../../../../assets/readme/lab/lab04_duplex_latency_bargein.html)。

阅读或横向比对榜单、闭源系统与成本快照时，必须执行以下**五条防漂移铁律**：

1. **区分同系列跨代与跨划分基准**：Open ASR 经典 8 集、7 集与 2026 9 集（含 `URGENT24`）不得混排；`MMAU` 原始 `test-mini` 与修订 `v05.15.25` 同一模型可差 5–6 pp；`Video-MME` 严分 `w/ audio`、`w/o sub` 与 `w/ sub`；`CosyVoice 3` 须分开 0.5B 与 1.5B 口径。
2. **区分 $\tau^3$-Voice 模拟器版本与弃用模型边界**：按 `user_sim_v1.1` 与 `v1.0` 分层对比；已弃用旧版 `grok-voice-think-fast-1.0` 的历史分不得移花接木给现役 `Grok Voice 3.0`；商业新基线 `gemini-live-1 / duplex-1`、`gpt-live-1.2` 与历史版本分开归档。
3. **核验负证据与能力边界**：截至 `2026-12-25`，开源 **Meta Llama 4** 权重不含原生音频编码器（且无 Llama 5 原生音频）；**Apple AFM（`2507.13575`）** 仅涵盖文本与视觉（语音研究见独立论文 `SpeLangy`/`SALAD`）；**Gemma 4** 仅 `E2B`/`E4B`/`12B Unified` 支持原生音频。
4. **防停服与涨价踩雷**：架构评审前在 [全景生态看板](../../../../site/ecosystem.html#tab-pricing) Tab 4 核对各厂商最新退市排期、旧版接口停服与调价公告，并为闭源实时接口预留开源自托管回退路径。
5. **同口径三轨成本核算**：统一按标准 5 分钟 10 轮负载、前缀缓存命中率（防 $O(K^2)$ 失效放大 `3.5×–5.9×`）与自建双 H100 HA 固定成本（主口径 `dual_h100_ha_floor` 盈亏平衡约 **34.7 万～111.9 万分钟/月**；无冗余下界 `h_ha_0` 约 **27.8 万～107.1 万分钟/月**）决策自建或买 API。

<a name="sec-2-1"></a>

### 2.1 七大定量榜单矩阵导航（映射至 `reports/snapshots/2026-12.json` 与 `ecosystem.html`）

| 榜单矩阵 | `2026-12.json` 键位与看板位置 | 核心指标与优劣方向 | 同口径对比必查项 |
| :--- | :--- | :--- | :--- |
| **Matrix 1 · 开源 ASR 前沿** | Tab 2 · ASR 矩阵（经典 8 集 vs 2026 9 集） | WER / CER $\downarrow$、`RTFx` $\uparrow$ | 区分经典 8 集、7 集与含 `URGENT24` 的 2026 9 集；锁死同一文本归一化器与硬件批次大小 |
| **Matrix 2 · 零样本 TTS** | Tab 2 · `Seed-TTS-Eval` / `CV3-Eval` | WER / CER $\downarrow$、`SIM-o` $\uparrow$、TTFA $\downarrow$ | 跨模型一律锁死相对原声 `SIM-o`；分离 CosyVoice 3 的 0.5B 与 1.5B 口径 |
| **Matrix 3 · 神经编解码** | Tab 2 · `LibriSpeech test-clean` | PESQ-WB / STOI / UTMOS / SIM $\uparrow$、dWER $\downarrow$ | 锁死同帧率、同码率与严格因果延迟（如 80 ms）；CMU-Arctic 结果不与 LibriSpeech 混排 |
| **Matrix 4 · 音频理解与推理** | Tab 2 · `MMAU` / `MMAR` / `MMAU-Pro` | 准确率 $\uparrow$、长音频回忆率 $\uparrow$ | 标明 `MMAU v05.15.25` 版本并核对纯文本消融，防范视觉/文本捷径 |
| **Matrix 5 · 全双工与 Agent** | Tab 2 · `Full-Duplex-Bench v3` / $\tau^3$-Voice | TOR / BC / Pass@1 / 工具参数填写 $\uparrow$ | 按 `user_sim_v1.1` 与 `v1.0` 分层对比；单工具选择与参数填写分开报告 |
| **Matrix 6 · 音视频全模态** | Tab 2 · `WorldSense` / `Daily-Omni` / `Video-MME` | 跨模态准确率 $\uparrow$ | `Video-MME` 严分 `w/ audio`、`w/o sub` 与 `w/ sub`，检查是否排除纯看画面可猜题 |
| **Matrix 7 · 音乐、V2A 与分离** | Tab 2 · `VGGSound` / `MusicCaps` / `URGENT` | $\mathrm{FAD}_\infty$ $\downarrow$、CLAP / SI-SDRi $\uparrow$、DeSync $\downarrow$ | 代理指标不替代真人盲听与端到端音画偏移核验；小样本 FAD 须报无偏外推 |

<a name="sec-2-2"></a>

### 2.2 商业 API 与自建 GPU 三轨选型决策速查（2026-12 口径）

| 选型轨道 | 典型架构与代表栈 | 适用月通话量与业务特征 | 成本与运维关注焦点 |
| :--- | :--- | :--- | :--- |
| **轨道 A · 经济级 WebRTC 级联** | 流式 STT + 轻量 LLM + 低延迟 TTS（或欧盟 `Voxtral 3.1` 栈） | `< 30 万 min/mo`，重工具调用可控性与审计追踪 | TTS 占成本主力（约 40%–65%），高打断场景须计入预合成浪费并启用代际围栏 |
| **轨道 B · 原生实时全双工 API** | `gemini-live-1 / duplex-1`、`gpt-live-1.2`、`Meta Muse`、`Nova 2.5 Sonic` | 强调 `< 400 ms` 自然打断、视频/屏享或低运维冷启动 | 优先检查前缀缓存与按秒线性计费，防范无缓存 $O(K^2)$ 账单飙升并持续跟踪即将退市接口 |
| **轨道 C · 自建解耦 `vLLM-Omni` FP8** | Thinker-FP8 + KV-FP8 + FP16 声码器（双 H100 HA 保底） | 持续跨越 `34.7 万～111.9 万 min/mo` 盈亏点或数据不出域 | 声码器末层锁 FP16 防量化蜂鸣，持续监控帧移 $\mathrm{RTF}_{\mathrm{hop}} < 0.70$ 与副语言盲测 |

<a name="sec-2-3"></a>

### 2.3 全书扩展模型与长尾系统对照索引表（88 项单源检索目录）

正文各章按需引用的长尾模型、框架与专题基准（未全部纳入 278 仓 `SOURCES.lock.json` 主表，但由正文指向生态总库与本手册查证）统一汇总于下表，并由 `scripts/site_data_bundle.py` 自动编译进 **[全景生态看板（ecosystem.html）](../../../../site/ecosystem.html#tab-repos)** 扩展索引供检索（不改动 278 锁定开源仓计数）。未在原文献披露公开 arXiv 编号或开放权重的条目仅标明核验出处与许可边界，不作推测。

| 编号 | 名称 | 归属章节 | 定位与类别 | 核验来源 / arXiv | 许可与合规边界 | 简要说明 |
| :-: | :--- | :---: | :--- | :--- | :--- | :--- |
| **EXT-01** | `AudioLM` | `Ch01` | 离散音频语言模型 | `arXiv:2209.03143` (Google) | 闭源研究论文（无官方开源权重） | 语义-声学两级离散音频语言建模奠基工作 |
| **EXT-02** | `AudioPaLM` | `Ch01 / Ch11` | 语音-文本融合大模型 | `arXiv:2306.12925` (Google) | 闭源研究论文（无官方开源权重） | 统一词表融合语音与文本理解、翻译及生成 |
| **EXT-03** | `XLS-R` | `Ch02` | 跨语种自监督编码器 | `arXiv:2111.09296` (Meta) | 开源研究权重（MIT 代码；核查模型卡） | 覆盖 128 种语言的大规模 wav2vec 2.0 跨语种编码器 |
| **EXT-04** | `Data2Vec 2.0` | `Ch02` | 多模态自监督编码器 | Meta `fairseq` 论文与源码 | MIT 代码与公开权重（核查模型卡） | 跨视觉、语音与文本统一的教师-学生自监督预训练 |
| **EXT-05** | `mHuBERT-147` | `Ch02` | 147 语种紧凑编码器 | 多语种 HuBERT 系列（见 Ch02） | 开源学术模型（商用须核查模型卡） | 面向 147 种语言的紧凑离散语音单元预训练编码器 |
| **EXT-06** | `XEUS` | `Ch02` | 超多语种语音编码器 | ESPnet / CMU 多语 SSL（见 Ch02） | Apache-2.0 生态（核查权重卡与语料） | 面向数千语种的跨语言去噪自监督语音编码器 |
| **EXT-07** | `Single-Codec` | `Ch01 / Ch03` | 单码本超低码率编解码器 | 论文研究原型（305 bps，见 Ch01） | 学术研究参考（商用须核查开源状态） | 23.44 Hz 单码本 13-bit 极限低码率语音离散化方案 |
| **EXT-08** | `SemantiCodec` | `Ch03` | 语义-声学双流编解码器 | 学术研究编解码器（见 Ch03） | 学术研究参考（核查上游仓库许可） | 融合语义聚类与声学细节的通用音频低码率编解码器 |
| **EXT-09** | `TiCodec` | `Ch03 / Ch09` | 时不变-时变解耦编解码器 | 学术研究编解码器（40 tok/s，见 Ch09） | 学术研究参考（核查上游仓库许可） | 分离说话人时不变属性与帧级时变声学码本的编解码器 |
| **EXT-10** | `FunCodec` | `Ch03` | 开源神经音频编解码工具箱 | 通义 FunCodec 工具箱（见 Ch03） | 开源工具箱（逐项核查代码与各权重许可） | 支持频域与时域多类神经音频编解码训练与推理 |
| **EXT-11** | `Voxtral Codec` | `Ch03` | 语义 VQ + 声学 FSQ 编解码器 | `arXiv:2603.25551` (Mistral) | 同系模态分裂（`L03`：识别 Apache-2.0 / 4B-TTS NC） | 12.5 Hz 下以语义 VQ 与声学 FSQ 双支路降低码本坍缩 |
| **EXT-12** | `NanoCodec` | `Ch03` | 低帧率 FSQ 语音编解码器 | `arXiv:2508.05835` (NVIDIA) | NeMo 生态（商用须核查对应权重卡） | 面向超高速语音大模型推理的有限标量量化编解码器 |
| **EXT-13** | `ToneUnit` | `Ch03` | 声调语言离散声学单元 | `arXiv:2406.08989` | 学术研究参考（核查上游代码与数据） | 面向普通话等声调语言保护基频与四声的有界 FSQ 单元 |
| **EXT-14** | `SpeechLLM-XL` | `Ch04` | 因果分块流式 LLM-ASR | `arXiv:2410.03752` | 学术研究论文（商用须核查权重与语料） | 基于因果音频分块与跨块 KV 缓存的流式大语言模型转写 |
| **EXT-15** | `NIM4-ASR` | `Ch04` | 实时可定制 LLM-ASR | `arXiv:2604.18105` | 论文与企业部署参考（核查官方发布许可） | 兼顾低延迟流式转写、噪声鲁棒性与热词定制的 LLM-ASR |
| **EXT-16** | `Calm-Whisper` | `Ch04` | Whisper 静音幻觉抑制 | `arXiv:2505.12969` | 学术研究方法（可适配 MIT Whisper 推理） | 定位并抑制非语音段触发复读幻觉的异常交叉注意力头 |
| **EXT-17** | `Careless Whisper` | `Ch04` | 静音幻觉危害实证研究 | `arXiv:2402.08021` | 学术评测分析论文（研究参考） | 系统量化 Whisper 在静音与低能量段编造内容的风险 |
| **EXT-18** | `DF-ASR` | `Ch04` | 语义感知后 ASR 逆文本规整 | `arXiv:2609.02901` | 学术研究方法（后处理管线参考） | 区分必转数字与禁转成语的语义感知逆文本规整框架 |
| **EXT-19** | `Hy-SimulMT-30B-A3B` | `Ch04` | 稀疏 MoE 同声传译模型 | `Tencent-Hunyuan/Hy-SimulMT` (`C3-63`) | Apache-2.0 代码（权重须核查 HF 模型卡） | 30B 总参 / 3B 激活稀疏 MoE 实时语音同声传译架构 |
| **EXT-20** | `Seed-LiveInterpret 2.0` | `Ch04` | 端到端全双工同声传译 | `arXiv:2507.17527` (ByteDance Seed) | 闭源研究技术报告（无开放权重） | 端到端低延迟语音到语音同声传译与音色保持系统 |
| **EXT-21** | `Fish S2-Pro` | `Ch05 / Ch15` | 零样本高表现力 TTS | `arXiv:2603.08823` (`C3-10`) | 红灯禁商（Fish Audio Research License，见 `L10`） | 多语零样本语音合成旗舰，零免费商用额度须独立授权 |
| **EXT-22** | `FluentEditor2` | `Ch05 / Ch17` | 文本驱动语音局部编辑 | `arXiv:2410.03719` | 学术研究模型（商用须核查代码与语料） | 建模多尺度声学与韵律一致性的自然语音局部改词系统 |
| **EXT-23** | `PolyNorm` | `Ch05` | 少样本 LLM TTS 文本规整 | `arXiv:2511.03080` | 学术研究方法（核查上游代码许可） | 处理歧义符号、分数与多语读法的少样本神经文本前端 |
| **EXT-24** | `Music-Flamingo` | `Ch07 / Ch08` | 原始音频长曲音乐理解 | `arXiv:2511.10289` | 研究/非商权重（同系列见 `L12`，核查权重卡） | 面向全曲结构、和声质感与情感推理的原始音频音乐大模型 |
| **EXT-25** | `Qwen3-Omni-Captioner` | `Ch07` | 低幻觉音频字幕教师模型 | `arXiv:2509.17765` (`C2-02`) | 绿灯商用（Apache-2.0，属 Qwen3-Omni 系列） | 开源 30B-A3B 细粒度通用音频描述与数据蒸馏核心教师 |
| **EXT-26** | `AudioLDM 2` | `Ch08` | 2D U-Net 潜扩散音频生成 | `arXiv:2308.05734` | 学术基线（核查代码与 AudioSet 等数据条款） | 基于统一声学语言表征与潜扩散的通用音效与音乐生成 |
| **EXT-27** | `OmniForcing` | `Ch08` | 实时联合音视频生成 | `arXiv:2603.11647` | 学术研究论文（商用须核查开源权重与数据） | 通过前缀空槽注意力汇点抑制无关帧串扰的实时 AV 生成 |
| **EXT-28** | `FlexDuo` | `Ch09` | 外挂式全双工控制框架 | `arXiv:2502.13472` | 学术研究框架（核查上游仓库与基座许可） | 以滑窗状态与上下文管理器为半双工模型加装 Idle 过滤 |
| **EXT-29** | `SyncLLM` | `Ch01 / Ch09` | 墙钟同步块全双工模型 | `arXiv:2409.15594` | 学术研究论文（注意勿误引禁用黑名单号） | 以 160–240 ms 墙钟同步块与客户端前瞻抗网络抖动 |
| **EXT-30** | `SALMONN-omni` | `Ch09` | 免码本连续块流全双工 | `arXiv:2505.17060`（前序 `2411.18138`） | 学术研究模型（核查基座与语料条款） | 绕开离散码本注入，以连续流与动态思考态统一听说打断 |
| **EXT-31** | `OmniFlatten` | `Ch09` | 展平单序列全双工 GPT | `arXiv:2410.17799` | 学术研究论文（核查基座 Qwen2 与数据条款） | 将用户语音与助手文音微块展平交错进标准单序列 GPT |
| **EXT-32** | `LSLM` | `Ch09` | 双通道融合全双工原型 | 全双工语音语言模型论文（见 Ch09） | 学术研究原型（商用须核查开源状态） | 系统对比听-说双通道早、中、晚三类融合的早期全双工原型 |
| **EXT-33** | `TEN Framework` | `Ch10` | 多模态实时编排有向图 | `TEN-framework` / `TEN-VAD`（见 `L08`） | 黄/红灯预警（Apache-2.0 含非 OSI 附加限制，`L08`） | 支持 C++/Go 跨语言实时语音图编排与低延迟 TEN VAD |
| **EXT-34** | `Mem0` | `Ch10` | Agent 持久化长期记忆层 | 开源 Agent 记忆框架（见 Ch10） | Apache-2.0（存储个人声纹仍受 BIPA/GDPR 约束） | 为多轮语音与文本 Agent 提供用户画像与异步记忆检索 |
| **EXT-35** | `Zep` | `Ch10` | 时态知识图谱记忆架构 | `arXiv:2501.13956` (Zep / Graphiti) | 开源核心 Apache-2.0（云服务与企业版另计） | 用时态知识图谱追踪跨会话事实演化并支持预热检索 |
| **EXT-36** | `Letta` | `Ch10` | 分层调页虚拟上下文框架 | `arXiv:2310.08560` (MemGPT / Letta) | Apache-2.0（企业云托管另计条款） | 借操作系统式内存分层管理超长对话记忆与外部状态 |
| **EXT-37** | `VoiceAgentRAG` | `Ch10` | 实时语音智能体低延迟 RAG | `arXiv:2603.02206` | 学术研究方法（工程参考） | 针对实时语音关键路径压缩检索等待延迟的增量 RAG 架构 |
| **EXT-38** | `SpeechRAG` | `Ch10` | 免转写语音直检 RAG | `arXiv:2412.16500` | 学术研究方法（工程参考） | 绕开级联 ASR 错误传播的端到端语音检索增强方法 |
| **EXT-39** | `WavRAG` | `Ch10` | 音频原生集成 RAG 对话 | `arXiv:2502.14727` | 学术研究方法（工程参考） | 将原始音频检索与口语对话语言模型联合建模的 RAG 框架 |
| **EXT-40** | `BS-RoFormer` | `Ch11` | 频带切分人声源分离 | `arXiv:2309.02612` | MIT 代码（核查预训练权重音乐数据边界） | 语料清洗流水线用于剥离播客配乐、挽救高噪人声的主力模型 |
| **EXT-41** | `FlowTTS-GRPO` | `Ch05 / Ch13` | 流匹配 TTS 在线 GRPO 对齐 | `arXiv:2606.23190` | 学术研究方法（组合合规基座与奖励模型） | 将确定性 ODE 转为等价 SDE 注入探索的多目标在线 RL |
| **EXT-42** | `DiffusionNFT` | `Ch05 / Ch13` | 前向过程扩散强化学习 | `arXiv:2509.16117` | 学术研究方法（核查配套基座许可） | 直接在前向速度目标上以正负奖励加权优化扩散/流匹配模型 |
| **EXT-43** | `DuplexPO` | `Ch09 / Ch13` | 全双工对话偏好优化 | `arXiv:2607.07148` | 学术研究方法（核查基座与偏好集许可） | 面向自然打断、回馈词与抢话退让边界的全双工偏好对齐 |
| **EXT-44** | `VoxServe` | `Ch14` | 语音大模型流式服务引擎 | `arXiv:2602.00269` (`vox-serve/vox-serve`) | 开源推理引擎（核查上游仓库根 LICENSE） | 针对语音多阶段解耦与 GPU 空间切分设计的流式 Serving 系统 |
| **EXT-45** | `SPAR-K` | `Ch14` | 周期交替早退推理加速 | `arXiv:2603.09215` | 学术研究算法（推理优化参考） | 通过周期浅层早退与定期全深 KV 复位压缩口语模型延迟 |
| **EXT-46** | `IntMeanFlow` | `Ch14` | 积分均速少步流蒸馏 | `arXiv:2510.07979` | 学术研究方法（核查配套基座与代码许可） | 以积分平均速度替代昂贵 JVP 反传的少步语音流匹配蒸馏 |
| **EXT-47** | `AudioGuard` | `Ch16` | 音频安全双层护栏框架 | `arXiv:2604.08867` | 学术研究与安全评测参考（替代已退役缩写） | 配套 AudioSafetyBench，拦截声文组合伤害与跨模态越狱 |
| **EXT-48** | `CADV` | `Ch16` | 源分离抗环境指令注入 | `arXiv:2607.28165` | 学术研究防御方法（落地须实测延迟与许可） | 在前置声学阶段分离前景说话人与背景扬声器隐藏注入指令 |
| **EXT-49** | `Redwing` | `Ch16` | 离散 token 图谱水印 | `arXiv:2609.33774` | 学术研究水印算法（建议叠加 C2PA 2.5） | 在语音大模型离散词表层基于替换图聚类的第三代抗洗白水印 |
| **EXT-50** | `PeakNetFP` | `Ch16` | 抗变速被动神经音频指纹 | `arXiv:2506.21086` | 学术研究指纹方法（核查上游代码许可） | 基于对数三峰不变量抵抗 0.75×/1.35× 变速检索的被动指纹 |
| **EXT-51** | `Latent-Mark` | `Ch16` | 抗神经 Codec 潜空间水印 | `arXiv:2603.05310` | 学术研究水印算法（核查实现与专利边界） | 将水印嵌入低频感知潜流形以抵御未见 RVQ 重编码洗白 |
| **EXT-52** | `VoicePrivacy` | `Ch16` | 语音匿名化国际评测基准 | `arXiv:2005.01387` / `2601.11846` | 学术挑战赛协议（含 2024/2026 评测规范） | 定义无知与自适应知情攻击者协议的声纹隐私评测体系 |
| **EXT-53** | `DIFFA-2` | `Ch01 / Ch13 / Ch17` | 离散扩散通用音频大模型 | `arXiv:2601.23161` | 学术研究模型（沿用 VRPO，核查权重卡） | 基于掩码离散扩散实现全句并行解蔽与音频理解的实用框架 |
| **EXT-54** | `LLaDA-TTS` | `Ch17` | 掩码离散扩散 TTS 与编辑 | `arXiv:2603.26364` | 学术研究模型（核查权重与训练语料许可） | 统一零样本语音合成与冻结双侧语境原位填空的扩散模型 |
| **EXT-55** | `OmniVoice` | `Ch17` | 全语种扩散语言模型 TTS | `arXiv:2604.00688` | 学术研究模型（核查权重与多语语料许可） | 单阶段扩散语言模型架构的广语种零样本语音合成系统 |
| **EXT-56** | `Omni-Diffusion` | `Ch17` | 全模态统一掩码离散扩散 | `arXiv:2603.06577` | 学术研究模型（核查上游仓库许可） | 融合文本、视觉与音频理解生成的全模态掩码离散扩散架构 |
| **EXT-57** | `AudioCALM` | `Ch17` | 通用音频连续自回归模型 | `arXiv:2606.23080` | 学术研究框架（注意与纯文本 CALM 区分） | 在连续潜空间做自回归建模并配一步流映射头的音频架构 |
| **EXT-58** | `FlowEdit` | `Ch17` | 流匹配终身发音适配编辑 | `arXiv:2606.20518` | 学术研究方法（核查基座与上游许可） | 面向流匹配语音合成持续纠错发音的关联记忆参数编辑 |
| **EXT-59** | `MELLE` | `Ch01 / Ch17` | 连续梅尔谱自回归 TTS | `arXiv:2407.08551` | 学术研究论文（商用须核查实现与语料） | 绕开离散码本，以变分高斯似然与频谱通量抑制帧拷贝崩塌 |
| **EXT-60** | `MeanFlowSE` | `Ch18` | 单步（1-NFE）流匹配增强 | `arXiv:2509.23299` | 学术研究模型（核查代码与增强语料许可） | 利用 MeanFlow 平均速度场实现单步前向生成式语音增强 |
| **EXT-61** | `Miipher-2` | `Ch18` | 百万小时离线语音修复 | `arXiv:2505.04457` (Google) | 闭源研究论文（冻结 USM + 并行适配器） | 面向百万小时语料离线去噪修复的高吞吐语音恢复架构 |
| **EXT-62** | `Spatial AuT` | `Ch06 / Ch18` | FOA 全景声空间音频编码器 | `arXiv:2609.25611` (Qwen3.8-Omni-Flash) | 商业/研究架构披露（商用须核查对应发布权重） | 读取一阶全景声 FOA 保留声源方向相位的独立空间编码支路 |
| **EXT-63** | `Spatial-AST` | `Ch18` | 空间音频事件定位编码器 | `arXiv:2402.01591` | 学术研究模型（核查上游代码与空间语料） | 联合分类三维声景事件并回归声源方位角的空间编码器 |
| **EXT-64** | `ELSA` | `Ch18` | 空间音频-文本对比表征 | `arXiv:2409.11369` | 学术研究模型（核查上游仓库与数据条款） | 将多通道空间声学特征与含方位语义文本对齐的对比编码器 |
| **EXT-65** | `Sci-Phi` | `Ch18` | 空间音频自然语言描述模型 | `arXiv:2510.05542` | 学术研究模型（核查基座与训练数据条款） | 面向三维空间声景理解与方位语义描述的大语言模型 |
| **EXT-66** | `Spatial-Omni` | `Ch18` | FOA 全模态空间音频集成 | `arXiv:2606.10738` | 学术研究模型（核查上游仓库与基座许可） | 以保相双流注入方式在多模态大模型中集成 FOA 空间理解 |
| **EXT-67** | `SAIL` | `Ch18` | 解耦声学空间音频大模型 | `arXiv:2609.34347` | 学术研究模型（核查上游仓库与数据许可） | 通过解耦语义与空间声学表征提升三维声源定位与问答能力 |
| **EXT-68** | `HLR-LLM` | `Ch18` | 空间与听觉推理语言模型 | 空间音频大模型谱系（见 Ch18） | 学术研究参考（商用须核查开源状态） | 聚焦声源空间定位与复杂场景听觉推理的音频大语言模型 |
| **EXT-69** | `Semantic Hearing` | `Ch18` | 指令式双耳目标声源提取 | `arXiv:2311.00320` | 学术研究模型（核查上游仓库与语料许可） | 用自然语言实时选择保留声源并共享双耳实数掩码保声像 |
| **EXT-70** | `TaoAvatar` | `Ch19` | AR 实时全身语音驱动数字人 | `arXiv:2503.17032` | 学术研究系统（商用须另获授权） | 端侧 11.1 ms 级延迟、可直落 EBU R37 绿带的全身驱动数字人 |
| **EXT-71** | `AvatarForcing` | `Ch19` | 局部滑窗单步流式数字人 | `arXiv:2603.14331`（同主题 `2601.00664`） | 学术研究系统（核查视频基座与检测器许可） | 基于局部未来滑窗与单步蒸馏的实时双向对话驱动数字人 |
| **EXT-72** | `Wan2.2-S2V` | `Ch19` | 影视级语音驱动视频 DiT | `arXiv:2508.18621` | 开源视频模型体系（核查权重与人脸组件许可） | 直接驱动 2D 视频扩散主干生成发丝、躯干手势的 S2V 模型 |
| **EXT-73** | `UITron-Speech` | `Ch19` | 端到端语音驱动 GUI 智能体 | `arXiv:2506.11127` | 学术研究模型（核查基座与截图数据条款） | 联合原始语音指令与屏幕截图端到端输出界面点击动作 |
| **EXT-74** | `GR00T N1` | `Ch19` | 人形机器人开放 VLA 底座 | `arXiv:2503.14734` (NVIDIA) | NVIDIA 开放模型许可（商用逐条审阅条款） | 面向通用人形机器人操作控制的双系统视觉-语言-动作底座 |
| **EXT-75** | `VITA-E` | `Ch19` | 视听讲并行具身交互大模型 | `arXiv:2510.21817` | 学术研究模型（核查上游仓库与数据许可） | 支持边看边听边说与动作并行调度的具身交互多模态框架 |
| **EXT-76** | `Audio-VLA` | `Ch19` | 接触声感知机器人 VLA 框架 | `arXiv:2511.09958` | 学术研究框架（硬件安全场景须实机验收） | 将遮挡接触声觉信号融入视觉-语言-动作策略的具身框架 |
| **EXT-77** | `ListenVLA` | `Ch19` | 音频条件化机器人操作策略 | `arXiv:2610.16313` | 学术研究框架（核查上游仓库与安全门禁） | 以环境声与语音条件触发精细机器人操作技能的 VLA 模型 |
| **EXT-78** | `SocialVLA` | `Ch19` | 人类反应感知故障检测网关 | `arXiv:2610.02360` | 学术研究框架（核查上游仓库与安全门禁） | 利用人类惊呼与社交声学反应实时发现机器人执行故障 |
| **EXT-79** | `VoiceGuard` | `Ch19` | 轮椅辅助音频急停 LLM-VLA | `arXiv:2611.19984` | 学术研究系统（助残/医疗须走独立安全认证） | 面向轮椅辅助机械臂提供毫秒级语音急停与防阻塞保护的 VLA |
| **EXT-80** | `DolphinGemma` | `Ch20` | 海洋声学海豚哨声分析模型 | Google 海洋声学研究项目（见 Ch20） | 研究辅助模型（基于 Gemma 生态；非自然语言互译） | 400M 海洋声学序列分析模型，用于协助研究斑点海豚哨声 |
| **EXT-81** | `animal2vec` | `Ch20` | 动物声学稀有事件 SSL 编码器 | `arXiv:2406.01253` | 开源学术模型（核查生物声学语料条款） | 面向野外稀疏动物发声事件的原始音频自监督 Transformer |
| **EXT-82** | `BirdMAE` | `Ch20` | 鸟类生物声学掩码自编码器 | `arXiv:2504.12880` | 开源学术模型（核查代码与 BirdSet 条款） | 在 BirdSet 大规模鸟鸣语料上预训练的频谱掩码自编码器 |
| **EXT-83** | `BirdSet` | `Ch11 / Ch20` | 大规模鸟类生物声学语料基准 | `arXiv:2403.10380` | 特种生物声学语料（须与通用商用主池隔离） | 涵盖多地区野外鸟鸣分类与泛化评测的标准化开源基准库 |
| **EXT-84** | `AVEX` | `Ch20` | 动物发声表征编码评测基准 | `arXiv:2508.11845` | 开源学术研究基准（核查上游仓库许可） | 系统对比多类生物声学自监督与监督编码器的表征基准 |
| **EXT-85** | `DCASE NA-BEATs` | `Ch20` | 工业异常声检测适配编码器 | DCASE Task 2 谱系（`2406.07250` / `2606.01578`） | 学术竞赛与基准方法（核查预训练权重许可） | 结合目标域适配策略用于机器异响无监督异常检测的 BEATs 路线 |
| **EXT-86** | `FD-LLM` | `Ch20` | 旋转机械故障诊断大模型 | `arXiv:2412.01218` | 学术研究模型（工业部署须目标域校准验证） | 将振动与声学信号映射至大语言模型空间的机械故障诊断架构 |
| **EXT-87** | `AeroGPT` | `Ch20` | 航空发动机轴承故障诊断模型 | `arXiv:2506.16225` | 学术研究模型（安全关键工业须专网验收） | 借助大规模音频基座迁移识别航空发动机轴承早期故障特征 |
| **EXT-88** | `Project Euphonia` | `Ch20` | 非典型语音无障碍个性化识别 | `arXiv:2409.09190` (Google) | 无障碍研究项目（非典型语料具严格伦理门控） | 面向构音障碍与口吃人群的个性化无障碍语音识别研究体系 |

---

<a name="sec-3"></a>

## 3. 开源仓库四层许可审计与二十九类高危陷阱（`L01`–`L29`，`[A-一手源码核验]` / `[B-官方文档与论文]`）

仅凭 GitHub 根目录 `LICENSE` 徽章判断商用合规性极易埋下法务风险。本仓库 [`SOURCES.lock.json`](../SOURCES.lock.json) 配套稀疏拉取工具 [`upstream/fetch_upstreams.py`](../upstream/fetch_upstreams.py)，对全书登记的上游仓库统一执行**四层审计**：**① 代码许可 × ② 权重许可 × ③ 上游训练数据遗传条款 × ④ 内嵌第三方依赖许可**。

<a name="sec-3-1"></a>

### 3.1 `SOURCES.lock.json` 五级许可拉取策略（278 锁定仓库）

[`SOURCES.lock.json`](../SOURCES.lock.json)（`schema_version: 2.1`，`verified_date: 2026-12-25`）跨 Cat 1–Cat 9 锁定 **278 个上游仓库**，100% 锁定实时核验的 40 位提交 SHA，零 `404` 或未核验项。锁表涵盖 `DualCodec`、`Voxtral-Mini-4B-Realtime-2602`、`DAPO`、`Dr. GRPO`、`AudioSAE`、`JALMBench`、`tau2-bench`、`SACRED-Bench`、`SARSteer` 与 `GTCRN` 等代表性前沿仓库，全量筛选见 [全景生态看板](../../../../site/ecosystem.html#tab-license) 与 [`THIRD_PARTY.md`](../THIRD_PARTY.md)。

拉取工具执行五级门禁：默认允许稀疏检出 **210 仓**（`permissive` 206 + `weak_copyleft` 4），显式隔离 **68 仓**——含 **`strong_copyleft` 2 仓**（`Plachtaa/seed-vc` GPL-3.0 与 `unslothai/unsloth` AGPL-3.0 Studio/CLI，须 `--allow-copyleft`）与 **`non_commercial_research` 66 仓**（须 `--allow-non-commercial`），另设 `closed_api_metadata_only` 档位。

须区分“源码只读检出”与“商业生产部署”：`Amphion` 与 `LivePortrait` 源码为 MIT，但商用其配套 `Emilia` 权重（`L05`）或默认 `InsightFace` 检测器（`L11`）仍会触发非商用传染。

<a name="sec-3-2"></a>

### 3.2 三项重大“误判非商用”纠偏（商用洁净确认）

1. **`NVIDIA Streaming Sortformer v2 / v2.1` 与 `Canary-Qwen-2.5B`**：`v2` 与 `Canary-Qwen-2.5B` 为 **`CC-BY-4.0`**，`v2.1` 为 **`NVIDIA Open Model License`**，均允许商用（仅早期离线 `Sortformer v1` 与 `Canary v1` 为 `CC-BY-NC-4.0`）。
2. **`pyannote/speaker-diarization-3.1` 与 `community-1`**：`3.1` 为 **`MIT`**，`community-1` 为 **`CC-BY-4.0`**。HF 门控鉴权属于合规追踪，**不等同于非商用限制**。
3. **`Emilia-YODAS`（`2501.15907`，114k+ h）**：采用 **`CC-BY-4.0`**；只要在管线中彻底隔离原版非商用 `Emilia` 分片，即可作商业洁净 TTS 底座。

<a name="sec-3-3"></a>

### 3.3 二十九类高危四层开源许可陷阱总账（`L01`–`L29`）

| 编号 | 涉及项目 / 仓库 | 代码许可 | 隐藏的权重 / 数据 / 依赖 / 地域陷阱 | 商用生产合规建议 |
| :-: | :--- | :--- | :--- | :--- |
| **L01** | `QwenLM/Qwen2.5-Omni` | Apache-2.0 | **同仓尺寸分裂**：`7B` Apache-2.0，`3B` 为 Qwen Research License（非商用） | 商用选 `7B` 或全系 Apache-2.0 的 `Qwen3-Omni-30B-A3B` |
| **L02** | `google-deepmind/gemma` | Apache-2.0 | **代际与模态边界**：`Gemma 3n` 受自定义 AUP；`Gemma 4` 转 Apache-2.0，但仅 `E2B`/`E4B`/`12B Unified` 支持原生音频 | 端侧商用选 Gemma 4 音频支持子集，避开纯图文档位 |
| **L03** | `Mistral Voxtral` | Apache-2.0 | **同系模态分裂**：`Realtime` 等识别为 Apache-2.0，`Voxtral-4B-TTS` 因 EARS/CML-TTS 落入 `CC-BY-NC-4.0` | 识别用 `mistral-common` + `vLLM`；合成另签授权或换 `Qwen3-TTS`/`CosyVoice 3` |
| **L04** | `NVIDIA/NeMo`（纠偏可商用） | Apache-2.0 | **代际分裂**：`Parakeet v2/v3`、`Canary v2`、`Canary-Qwen-2.5B`、`Sortformer v2/v2.1` 均可商用；仅旧版 v1 为 NC | 商用直接选用 v2/v2.1 洁净 checkpoint |
| **L05** | `F5-TTS` / `Spark-TTS` / `X-Codec 2.0` / `ZipVoice` / `LLaSE-G1` | MIT / Apache-2.0 | **语料与组件 NC 传染**：预训练权重继承原版 `Emilia` `CC-BY-NC-4.0`；`LLaSE-G1` 依赖 `X-Codec 2.0` 非商用权重 | 改用全 Apache-2.0 洁净 `NeuCodec`、`CosyVoice 3`、`Qwen3-TTS` 或 `VoxCPM2` |
| **L06** | `EnCodec` / `AudioCraft` / `MMAudio` / `FlowDec` / `Seamless` | MIT / CC-BY-NC-4.0 | **代码权重分裂与全仓 NC**：前几者 MIT 代码配 NC 权重；`FlowDec` 代码与权重整体为 `CC-BY-NC-4.0` | 仅作学术基线；水印商用可选全 MIT 的 `AudioSeal`/`WavMark`/`SilentCipher` |
| **L07** | `livekit/turn-detector` | Apache-2.0 | **框架绑定**：LiveKit Model License 禁止脱离 LiveKit Agents 独立调用 | 在 Pipecat 或自研栈中改用纯 BSD-2-Clause `pipecat-ai/smart-turn` v3 |
| **L08** | `TEN-framework` / `TEN-VAD` | Apache-2.0 + 限制 | **非 OSI 附加条款**：限制终端设备部署及与声网竞争 | 须经法务评估；通用 VAD 首选纯 MIT `silero-vad` |
| **L09** | `unslothai/unsloth` | Apache-2.0 / AGPL-3.0 | **核心与界面分裂**：核心库 Apache-2.0，Studio UI/CLI 为 AGPL-3.0 | 私有 SaaS 仅依赖核心 Python 包，隔离 Studio UI |
| **L10** | `LTX-2/2.5` / `Fish Speech` / `IndexTTS` / `Baichuan-Omni-1.5` | Apache-2.0 / 自定义 | **许可分层与门槛**：`Fish S2-Pro` 为 Research License（零免费商用）；`Drama 3` FACL `< USD 500k` 且禁托管；`LTX-2/2.5` `< USD 10M ARR`；`Baichuan-Omni-1.5` `<1M DAU` 需书面申请 | `S2-Pro` 不直接商用；其余核对合并营收/DAU 与托管禁令，超线先签商用授权 |
| **L11** | `LivePortrait` / `Ditto` | MIT / Apache-2.0 | **内嵌非商用依赖**：默认集成的 `InsightFace` 检测器权重仅限非商用 | 上线前替换为商业洁净检测器（如 Apache-2.0 MediaPipe） |
| **L12** | `Audio Flamingo` / `Freeze-Omni` / `LLaMA-Omni` / `SongGeneration` / `NemotronLabs VoiceChat` | MIT / Apache-2.0 / 自定义 | **研究权重与 OpenMDW 区分**：前四者限非商用；`NemotronLabs VoiceChat 11B` 用 `OpenMDW v1.1`（区别于 NVIDIA Open Model License） | 研究权重仅作对照；商用逐条审阅 NVIDIA Open Model 与 OpenMDW v1.1 条款 |
| **L13** | `pyannote` / `sam-audio` / `pocket-tts`（门控核验） | MIT / SAM License | **区分门控可商用与自定义 AUP**：`pyannote 3.1`（MIT）、`community-1`（CC-BY-4.0）与 `Kyutai Pocket TTS`（代码 MIT、权重门控 `CC-BY-4.0`）允许商用；`sam-audio` 受 SAM License 约束 | 托管 `HF_TOKEN` 并保留署名即可商用 `pyannote` 与 `Pocket TTS`；`sam-audio` 须法务审签 |
| **L14** | `asvspoof5` / `dynamic-superb` | 无根目录 LICENSE | 缺失根 LICENSE 默认保留全部版权；底层语料混杂多种条款 | 仅限内部学术评测，不打包进商业发行物 |
| **L15** | `Liquid AI LFM2 / 2.5 / 3-Audio` | 自定义 | `LFM Open License v1.0` 仅限年营收 `≤ USD 10M` 免费商用 | 超营收线须签商业许可 |
| **L16** | `Boson AI Higgs Audio v2 / v3` | 自定义 / Llama 3 | 权重受 Non-Commercial / Community 条款及 Llama 3 双重约束 | 商业调用或私有部署须另获 Boson AI 授权 |
| **L17** | `Stability AI Stable Codec / Audio` | MIT / Community | 代码 MIT，权重受 Stability Community License 约束（免费上限 `< USD 1M ARR`） | 低于百万美元须先登记，超线采购商业授权 |
| **L18** | `Tencent HunyuanVideo-Foley` | 混元社区协议 | **地域禁令**：明确排除欧盟（EU）、英国（UK）与韩国（KR），且设 100M MAU 上限 | 面向欧英韩用户的产品不可使用其权重 |
| **L19** | `ThinkSound` / `TangoFlux` / `AudioX` | Apache-2.0 / 研究 | **复合传染**：内嵌 Stable Audio VAE 并训练于含 BBC SFX 非商用分片的 WavCaps | 仅作学术对照，商用须换洁净 VAE 与语料重训 |
| **L20** | `SongBloom` | 协议中途切换 | 发布后由 Apache-2.0 切换为 `MIT-NC` | 锁表固定提交哈希并复核当前上游 `LICENSE` |
| **L21** | `nyrahealth/CrisperWhisper`（v1 / v2.0） | MIT / 自定义 | 推理代码 MIT，标准权重受 Nyra Health Non-Commercial 约束 | 仅限学术研究，商用须签 Nyra Health Pro 授权 |
| **L22** | `Supertonic-3` / `KittenTTS v2` / `NeuTTS` / `Pocket-TTS` | MIT / Apache-2.0 | **端侧轻量化分化**：`Supertonic` Open RAIL-M；`KittenTTS v2` Stellon Community；`NeuTTS` 仅 `Air` Apache-2.0；`Pocket-TTS` 门控 `CC-BY-4.0` | 逐一核验权重卡；低风险可选 `NeuTTS Air`、`Kokoro-82M` 或合规门控 `Pocket-TTS` |
| **L23** | `Plachtaa/seed-vc` | `GPL-3.0` | **强传染 Copyleft**：链接或分发触发整包 GPL-3.0 开源义务 | 闭源商业软件不直接内嵌；锁表归入 `strong_copyleft` 拒绝层 |
| **L24** | `XTTS-v2` / `VoiceCraft` / `AudioSkills-XL` / 分片传染 | CPML / OneWay NC | `XTTS-v2`/`VoiceCraft` 为 CPML 非商用；`AudioSkills-XL` 为 OneWay NC；未拆分 `Emilia`/`People's Speech` SA/带噪 `LibriMix`（WHAM! NC）引发分片传染 | 数据管线编译许可清单，入库自动拦截 CPML/NC/SA 分片 |
| **L25** | `HeAR` / `BirdNET 3.0+` / `NatureLM-audio` / `Audio2Face-3D` | 临床 / 保护 / 自定义 | `HeAR` 门控 HAI-DEF；`BirdNET 3.0+` Apache-2.0+AUP（2.4 为 NC-SA）；`NatureLM-audio` NC-SA+Llama-3.1；`Audio2Face-3D` 含情绪条款 | 医疗须走监管审批；生物声学升级 BirdNET 3.0+；遵守情绪与溯源法规 |
| **L26** | `MiniMax-Music3` | MiniMax Community | 开源权重免费商用限定年营收 `< USD 20M` | 达或超 2,000 万美元年营收须另签商业授权 |
| **L27** | `DiffRhythm 2` | Apache-2.0 + NC 依赖 | 主代码与主干 Apache-2.0，默认风格分支依赖非商用 `MuQ-MuLan-large` | 商用前必须替换或剥离 `MuQ-MuLan-large` 编码器 |
| **L28** | `DiariZen`（2026 权重） | MIT / Apache-2.0 / NC | 代码宽松，但 2026 预训练权重因上游数据/主干条款采用 `CC-BY-NC-4.0` | 商业日志优先选 `Streaming Sortformer v2/v2.1` 或 `pyannote 3.1 / community-1` |
| **L29** | `美欧音频 AI 溯源与生物特征法规` | 法定合规 | 加州 **SB 1000**（2026-09-30）废除 SB 942 的 100 万 MAU 门槛；伊利诺伊 **BIPA SB 2979** 按人单次计罚；**EU AI Act Art. 50** 指引（2026-07-20）+ **C2PA 2.5** + **FCC TCPA** 10 工作日撤回规则 | 面向美欧用户的合成与声纹服务同步落地机器可读水印/C2PA 溯源、同意留痕与 10 工作日退订闭环 |

<a name="sec-3-4"></a>

### 3.4 全球音频 AI 合规与标识法规排期速查（7 项法规，含 `REG-04 CA SB 1000`，承接 `V4 Ch28` / 旧第 16 章 §16.5.3）

下表汇总正文 `V4 Ch28`（旧第 16 章）引用的跨法域 **7 项**音频 AI 合规与溯源排期基线（截至 `2026-12-25`，含加州 `CA SB 1000` 废除 SB 942 `1M` MAU 豁免）。全表与 `codes/chapters/ch17/core/privacy_fingerprint.py`、`G37` 及交互工具 `Sim-13` 严格同口径，并由 `scripts/site_data_bundle.py` 自动同步至 **[全景生态看板（ecosystem.html）#tab-license](../../../../site/ecosystem.html#tab-license)** 底部法规排期面板。本表为工程合规速查而非正式法律意见，未颁布法案一律标明当前立法进程，不编造未核实条文号。

| 编号 | 法域 | 法规与关键条款 | 状态与生效时间 | 核心音频 AI 义务与适用边界 | 工程落地动作 |
| :-: | :--- | :--- | :--- | :--- | :--- |
| **REG-01** | 欧盟（EU） | `EU AI Act`（Regulation (EU) 2024/1689, Art. 5 & Art. 50） | **已生效**（Art. 5：`2025-02-02`；Art. 50 指南：`2026-07-20`；Art. 50 生效：`2026-08-02`；遗留宽限期止：`2026-12-02`） | Art. 5 禁止职场与教育场景情绪识别；Art. 50(1) 要求交互式语音 Agent 披露 AI 身份；Art. 50(2) 要求合成音频具备机器可读溯源标识 | 职场与教育链路默认关闭副语言情感推断；对话首句披露 AI 身份；同步嵌入 C2PA 2.5 元数据与抗重编码水印 |
| **REG-02** | 中国（CN） | `中国 GB 45438-2025`（人工智能生成合成内容标识办法配套强制国标） | **已生效**（`2025-09-01` 正式实施） | 覆盖人工智能生成合成语音与音视频内容，要求显式提示与隐式文件元数据标识双层并行，并防范传播转码恶意剥离 | 输出端落齐显式语音/界面提示与符合 GB 45438-2025 规范的隐式元数据；压测下游转码与 CDN 保留元数据 |
| **REG-03** | 美国联邦（US Federal） | `FCC TCPA`（AI 语音外呼裁定与撤回规则） | **已生效**（AI 语音裁定：`2024-02-08`；10 工作日撤回规则：`2025-04-11`） | 认定 AI 合成语音外呼适用 TCPA 人工或预录语音规则，须获事前明确同意（法定赔偿每通 `USD 500–1,500`），并允许任意合理方式撤回 | 外呼前逐通校验事前明确同意留痕；建立任意合理方式退订与 10 工作日内停呼闭环并留存审计日志 |
| **REG-04** | 美国加州（US California） | `加州 CA SB 1000`（修订 SB 942 / AB 853）与 `AB 2602` | **已签署/已生效**（AB 2602：`2025-01-01`；SB 942/AB 853：`2026-08-02`；SB 1000 于 `2026-09-30` 签署废除 `1M` MAU 门槛） | SB 1000 取消原 SB 942 的 `1M` MAU 豁免，面向加州用户的生成式音频提供方须提供免费公开检测工具并嵌入隐式溯源披露；AB 2602 限制演艺合同中未明确授权的数字声音复制条款 | 全规模服务提供免费公开核验入口（如对接 `SynthID.com` 同类公开检测）并嵌入隐式溯源；签约克隆人声须限定明确授权范围 |
| **REG-05** | 美国伊利诺伊州（US Illinois） | `伊利诺伊 BIPA`（740 ILCS 14 §15，经 `SB 2979` 修订） | **已生效**（原法 `2008` 生效；SB 2979 修订 `2024-08-02` 生效） | 声纹属受保护生物特征标识符，采集或留存前须书面告知保存销毁周期并获书面释放；SB 2979 明确同方式重复采集按受侵害人单次计赔 | 仅在必要业务存储声纹并落齐书面释放与定期销毁策略；否则在入云前执行端侧 McAdams 或神经解耦声纹匿名化 |
| **REG-06** | 美国田纳西州（US Tennessee） | `田纳西 ELVIS Act`（Ensuring Likeness Voice and Image Security Act） | **已生效**（`2024-07-01` 生效） | 将声音与 AI 声音复刻明确纳入州公开权保护，追责未经授权的商业声音使用及专用于未授权声音克隆的工具分发 | 商业零样本音色克隆强制核验权利人授权与音色白名单，禁止开放无鉴权的任意第三方声纹克隆 |
| **REG-07** | 美国联邦（US Federal） | `美国联邦 NO FAKES Act`（S.4591 / H.R.8915 立法进程） | **立法审议中（未颁布成法）**（`2026-06-18` 获参议院司法委员会通过，截至 `2026-12-25` 仍待国会全院程序） | 拟建立联邦层面的数字声音与肖像复制权及类 DMCA 通知—下架机制；当前仅作立法预警，不按已生效成文法执行阻断 | 提前预留声音权利核验、克隆黑名单与快速通知—下架工单接口，持续跟踪美国国会最终表决进展 |

![实时音频安全纵深护栏与神经声纹匿名化双闭环（HB-06 / Ch16）](../../../../figures/svg/svg_arch_hb06_safety_guardrails_privacy.svg)

配合跨法域合规排期，上图拆解上线前必须落地的两道工程防线：上栏呈现四级实时纵深安全护栏——`CADV` 前置声源分离净化环境注入、`AudioGuard` 执行声文逻辑 OR 拦截、`SARSteer` 施加推理期激活转向、以及克隆白名单核验，任意一关越界即直连 Fail-Closed 静音/拒答总线；下栏对比传统 `McAdams` LPC 极点幂弯曲 $\phi'$（零额外模型开销，保留声带激励）与现代 `VoicePrivacy` 内容/音色/韵律三路神经解耦重合成（针对知情重识别攻击具备更高匿名 EER）。

> **失效红线**：若只对转写后文本部署安全分类器而省略 `CADV` / `AudioGuard` 声学护栏，或面对知情攻击者仅采用固定单一 `McAdams` 系数匿名化，跨模态隐藏指令注入与自适应声纹还原均可绕过防线。

---

<a name="sec-4"></a>

## 4. 引用核验与维护者治理入口

全书活跃题录由 [`scripts/verify_arxiv_ids.py`](../../../../scripts/verify_arxiv_ids.py) 与白名单 [`schema/arxiv_verified_allowlist.json`](../../../../schema/arxiv_verified_allowlist.json)（897 条核验白名单条目，承接 [`reports/reference_titles.json`](../../../../reports/reference_titles.json) 831 篇核心题录）实施自动化守卫。引用前先对照原文版本号与具体图表，避免从二手转述抄录 arXiv 编号。

> **维护者专项治理总账**：面向仓库维护者与 CI 门禁的 **21 项清单永久禁用 arXiv 编号黑名单（含 3 项 R8 增量拦截共 24 项）、6 项退役/虚构基准缩写、高易错论文正解表、技术规格消歧真值表与 18 组上游规范仓库迁移路径**收录于独立维护者文档 **[`docs/maintainers/denylist-and-governance.md`](../../../../docs/maintainers/denylist-and-governance.md)**，由 `scripts/verify_arxiv_ids.py --check`、`scripts/audit_fact_preservation.py` 与 `scripts/style_lint.py` 自动守卫零泄漏。

---

## 延伸与关联导航

- 互动全量榜单、**269 有效语料基准（144 语料 + 125 有效基准 + `B46` 墓碑）**检索、`278` 锁定仓与三轨成本计算器：**[全景生态看板（ecosystem.html）](../../../../site/ecosystem.html#tab-sota)**（由 [`schema/datasets_benchmarks_ssot.json`](../../../../schema/datasets_benchmarks_ssot.json)、[`reports/snapshots/2026-12.json`](../../../../reports/snapshots/2026-12.json) 与 [`SOURCES.lock.json`](../SOURCES.lock.json) 单源自动渲染）。
- 15 大主流基准一键复现与 60 配方 CLI：[`codes/recipes/eval_bench.py`](../../../recipes/eval_bench.py) 与 [`assets/eval_recipes/benchmarks_cli.json`](../../../../assets/eval_recipes/benchmarks_cli.json)。
- 评测数学原理、四红线、语料体系与安全法规：正文 `V5 Ch29–34`（[`29_corpora-asr-dialects-speaker.md`](../../../../chapters/29_corpora-asr-dialects-speaker.md)～[`34_benchmarks-tracks-6-7-hardcases.md`](../../../../chapters/34_benchmarks-tracks-6-7-hardcases.md)）、`V4 Ch27–28`（[`27_audio-llm-safety-guardrails.md`](../../../../chapters/27_audio-llm-safety-guardrails.md)、[`28_forgery-localization-watermarks.md`](../../../../chapters/28_forgery-localization-watermarks.md)）及兼容第 15–16 章 [`15_evaluation-benchmarks-selection.md`](../../../../chapters/15_evaluation-benchmarks-selection.md)（配图 [`fig128`](../../../../figures/fig128_concept_four_eval_redlines.png)、[`fig129`](../../../../figures/fig129_concept_selection_decision_tree.png)、[`fig160`](../../../../figures/fig160_ch14_bt_elo_ci_fad_inf.png)）、[`16_safety-watermarking-privacy.md`](../../../../chapters/16_safety-watermarking-privacy.md)。
- 配套基准口径、权威真值与维护者治理：[`docs/benchmark-sources.md`](../../../../docs/benchmark-sources.md)、[`docs/source-authority.md`](../../../../docs/source-authority.md)、[`docs/evidence-review.md`](../../../../docs/evidence-review.md) 与 [`docs/maintainers/denylist-and-governance.md`](../../../../docs/maintainers/denylist-and-governance.md)。
