# 维护者治理总账：CI 禁用 arXiv 编号黑名单、退役缩写、勘误正解与仓库迁移

> **面向仓库维护者与 CI 审校人员（信息截止日期：2026-12-25）**。本文件与 [`HB-06`](../../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md) 按角色分工维护：本文件专供维护者执行引用防幻觉审计、黑名单同步与上游仓库规范路径核对；面向普通读者的选型方法论与 `L01`–`L29` 四层商用许可总账位于 `HB-06` 与交互式 [全景生态看板](../../site/ecosystem.html)（英文版见 [English Ecosystem Board](../../site_en/ecosystem.html)，[English summary](#english)）。

---

## 1. 永久 CI 禁用门禁清单（24 个禁用 arXiv 编号与 6 个退役/虚构缩写）

`scripts/verify_arxiv_ids.py`（Guard `N-01`）对全仓 Markdown 正文与表格中的全部 **24 项禁用 arXiv 编号（21 项清单黑名单 + 3 项历史误引永久黑名单）** 及 **6 项退役/虚构缩写** 实施全局零容忍阻断；`scripts/quality_check.py`、`scripts/quality_check_en.py` 与 `scripts/style_lint.py` 同步对清单中的 21 项禁用 arXiv 编号与 6 项退役缩写执行静态拦截；`scripts/audit_fact_preservation.py` 专责检查清单中的 21 项禁用 arXiv 编号与信息截止日期（上述脚本均忽略围栏代码块 `mask_fenced_code`）。其中 21 项清单黑名单与 6 项退役缩写保存在 [`scripts/book_manifest.json`](../../scripts/book_manifest.json)（`denylisted_arxiv_ids` 与 `retired_acronyms`），3 项历史误引永久黑名单由 [`scripts/verify_arxiv_ids.py`](../../scripts/verify_arxiv_ids.py)（Guard `N-01`）与 [`schema/arxiv_verified_allowlist.json`](../../schema/arxiv_verified_allowlist.json) 永久封锁。

以下围栏 JSON 完整记录全部 **24 项永久禁用 arXiv 编号**（21 项清单黑名单 + 3 项历史误引永久黑名单，含实际论文与权威替换）及 **6 项退役/虚构基准缩写**，供维护者同步核验，不得在任何非围栏正文或表格中引用：

```json
{
  "policy": "PERMANENT_CI_DENYLIST_NEVER_CITE",
  "verified_date": "2026-12-25",
  "denylisted_arxiv_ids_21": [
    {"id": "1906.06735", "actual": "math.AP random waveguides (Garnier)", "use_instead": "MTG-Jamendo: Bogdanov et al., ICML 2019 ML4MD / Zenodo (no arXiv)"},
    {"id": "1909.06249", "actual": "cs.CL KB relations (Parekh et al.)", "use_instead": "EEND: arXiv:1909.05952 / SA-EEND: arXiv:1909.06247"},
    {"id": "1911.01262", "actual": "quant-ph superconducting circuits", "use_instead": "pyannote.audio: arXiv:1911.01255"},
    {"id": "2111.09348", "actual": "eess.IV learned image compression", "use_instead": "The People's Speech: arXiv:2111.09344"},
    {"id": "2309.06824", "actual": "cs.CV ultrasound SAM segmentation", "use_instead": "SELM: arXiv:2312.09747"},
    {"id": "2309.10185", "actual": "cs.NI Beyond-5G QoS orchestration", "use_instead": "Dynamic-SUPERB v1: arXiv:2309.09510"},
    {"id": "2310.17577", "actual": "cs.CV low-light image diffusion", "use_instead": "YODAS v1: arXiv:2406.00899"},
    {"id": "2401.16247", "actual": "cs.CL MT red teaming (Ropers et al.)", "use_instead": "BLASER 2.0: ACL Anthology 2024.findings-emnlp.943 (no arXiv)"},
    {"id": "2404.09839", "actual": "hep-ph LHC open-charm hadrons", "use_instead": "SafeSpeech: arXiv:2504.09839"},
    {"id": "2406.14606", "actual": "hep-th tropical geometry (Salvatori)", "use_instead": "UniPASE: arXiv:2604.14606"},
    {"id": "2409.15258", "actual": "math.CO rainbow saturation numbers", "use_instead": "SyncLLM: arXiv:2409.15594"},
    {"id": "2410.18558", "actual": "cs.CL Infinity-MM VLM data", "use_instead": "XLS-R + SLS: Zhang, Wen, & Hu, ACM MM 2024 / OpenReview acJMIXJg2u"},
    {"id": "2502.03613", "actual": "math.NT supersingular isogeny graph", "use_instead": "Hibiki: arXiv:2502.03382 / Hibiki-Zero: arXiv:2602.11072"},
    {"id": "2502.17515", "actual": "cs.LG user-level private RLHF", "use_instead": "Step-Audio v1: arXiv:2502.11946"},
    {"id": "2503.01799", "actual": "cs.CR PhishVQC phishing URLs", "use_instead": "FlowDec: arXiv:2503.01485"},
    {"id": "2505.11581", "actual": "cs.CV Fractured Entangled Representation", "use_instead": "NVIDIA Granary: arXiv:2505.13404"},
    {"id": "2509.04499", "actual": "cs.CL DeepTRACE citation audit", "use_instead": "Delete fabricated ASR calibration ID"},
    {"id": "2601.11659", "actual": "ADMIN-REMOVED Llama 4 Herd (incorrect authorship)", "use_instead": "Meta official blog & model card (2025-04, no arXiv)"},
    {"id": "2606.13477", "actual": "cs.LG SupraBench supramolecular chemistry", "use_instead": "ParaPairAudioBench: arXiv:2606.24648"},
    {"id": "2609.11919", "actual": "math.LO Borel graph partitions", "use_instead": "Audible World Models: arXiv:2609.38444"},
    {"id": "2610.07823", "actual": "cs.LG TTNet table tennis smart racket", "use_instead": "X2Streaming-ASR: arXiv:2609.08672"}
  ],
  "historical_misattributed_arxiv_ids_3": [
    {"id": "1510.01564", "actual": "nlin.CD Multiple resonance and anti-resonance in coupled Duffing oscillators (Jothimurugan et al.)", "use_instead": "Blocked permanently by verify_arxiv_ids.py; verify target audio/speech paper in schema/arxiv_verified_allowlist.json (e.g., MUSAN is arXiv:1510.08484)"},
    {"id": "2208.13171", "actual": "quant-ph / cond-mat.mtrl-sci Magnetic detection under high pressures using designed silicon vacancy centers in silicon carbide (Wang et al.)", "use_instead": "Blocked permanently by verify_arxiv_ids.py; verify intended audio/speech paper in schema/arxiv_verified_allowlist.json"},
    {"id": "2602.16686", "actual": "cs.NI Fast-MCS: A Scalable Open-Source Tool to Find Minimal Cut Sets (Janardhanan et al.)", "use_instead": "Blocked permanently by verify_arxiv_ids.py; verify intended audio/speech paper in schema/arxiv_verified_allowlist.json"}
  ],
  "retired_or_phantom_acronyms_6": [
    {"name": "AudioSafe", "use_instead": "AudioSafetyBench/AudioGuard (2604.08867), SACRED-Bench (2511.10222), JALMBench (2505.17568), AudioTrust (2505.16211)"},
    {"name": "SafetyBench-Audio", "use_instead": "AudioSafetyBench/AudioGuard (2604.08867), AJailBench (2505.15406), Omni-SafetyBench (2508.07173)"},
    {"name": "LongAudioBench", "use_instead": "BLAB (2505.03054), AudioMarathon (2510.07293), VoiceGiraffe (2605.27976)"},
    {"name": "ComplexBench-Audio", "use_instead": "IFEval-Audio (2505.16774), Speech-IFEval (2505.19037)"},
    {"name": "AudioToolBench", "use_instead": "VoiceAgentBench (2510.07978), Full-Duplex-Bench v3 (2604.04847), tau-Voice (2603.13686), Audio2Tool (2604.22821), Real-Time Audio Tool Bench"},
    {"name": "FLEURS-ST", "use_instead": "CoVoST 2 (2007.10310), CVSS (2201.03713), FLEURS (2205.12446) / FLEURS-R (2408.06227)"}
  ]
}
```

### 维护者 CI 巡检命令

```bash
# Guard N-01 主守卫：全仓 239 份文档 arXiv 白名单（898 项）+ 24 项黑名单（21 manifest + 3 历史误引永久黑名单）+ 6 项退役缩写校验
.venv/bin/python scripts/verify_arxiv_ids.py --check

# 全仓禁用 arXiv 零泄漏 + 截止日期一致性检查
.venv/bin/python scripts/audit_fact_preservation.py --mode check

# 中英文风、禁用编号与退役缩写硬门禁
.venv/bin/python scripts/style_lint.py --strict
.venv/bin/python scripts/style_lint.py --strict --en
```

---

## 2. 高易错论文编号与权威正解表

| 研究对象 | 权威核验编号 / 规范名称 | 常见混淆与防错要点 |
| :--- | :--- | :--- |
| **The People's Speech** | **`arXiv:2111.09344`**（Galvez 等，NeurIPS 2021 D&B） | 末两位为 `44`；许可为 `CC-BY-4.0 / CC-BY-SA-4.0` 而非 CC0 |
| **ParaPairAudioBench** | **`arXiv:2606.24648`**（Jeon 等，NAVER Cloud） | 末五位为 `24648`，勿与同月超分子化学基准混淆 |
| **CoVoST 2** | **`arXiv:2007.10310`**（Wang, Wu, & Pino） | 真实编号 `2007.10310`；同作者 `2010.05171` 实为 fairseq S2T |
| **Dynamic-SUPERB v1 / P2** | v1 **`arXiv:2309.09510`**；Phase-2 **`arXiv:2411.05361`** | v1 末五位 `09510`，勿与 Beyond-5G 通信预印本混淆 |
| **VoxConverse** | **`arXiv:2007.01216`**（Chung 等，Oxford） | 真实编号 `2007.01216`；`2005.08072` 属 UCSD 团队 |
| **MTG-Jamendo** | **Bogdanov 等，ICML 2019 ML4MD / Zenodo** | 无 arXiv 编号，勿引同月物理波导数学论文 |
| **NonSpeech7k vs SynParaSpeech** | `NonSpeech7k`：DOI `10.1049/sil2.12233`；`SynParaSpeech`：`arXiv:2509.14946` | 二者独立，勿将 `2509.14946` 移花接木至 `NonSpeech7k` |
| **NVIDIA Granary** | **`arXiv:2505.13404`**（Koluguri 等，25 欧语） | 末五位 `13404` |
| **DiariZen** | **`arXiv:2409.09408`**（Han, Landini 等，BUT） | 原始论文 `2409.09408`；`2604.21507` 仅为第三方综述 |
| **EEND / SA-EEND** | **`arXiv:1909.05952`** / **`1909.06247`**（Fujita 等） | 勿与同月知识库关系分类论文混淆 |
| **pyannote.audio** | **`arXiv:1911.01255`**（Bredin 等） | 末五位 `01255` |
| **FlowDec** | **`arXiv:2503.01485`**（Welker, Le, Chen 等） | 末五位 `01485` |
| **SafeSpeech** | **`arXiv:2504.09839`**（Zhang 等，USENIX Security 2025） | 年份 `2504`，勿错抄前两位 |
| **Vevo** | **`arXiv:2502.07243`**（Zhang 等，ICLR 2025） | `2501.15442` 实为 Amphion v0.2 工具箱总览 |
| **BLASER 2.0** | **ACL Anthology `2024.findings-emnlp.943`** | 无 arXiv 编号 |
| **Audible World Models** | **`arXiv:2609.38444`**（Chen 等，GT & Dolby） | 末五位 `38444` |
| **X2Streaming-ASR** | **`arXiv:2609.08672`**（Lin 等） | 归档 `2609` |
| **XLS-R + SLS** | **Zhang, Wen, & Hu，ACM MM 2024 / OpenReview `acJMIXJg2u`** | 无 arXiv 编号 |
| **Meta Llama 4 Herd** | **Meta 官方博客与模型卡（2025-04）** | 无有效 arXiv（流传编号已被管理员撤除） |
| **SyncLLM / Hibiki / Step-Audio / SELM / YODAS / UniPASE** | `2409.15594` / `2502.03382`（续 `2602.11072`）/ `2502.11946` / `2312.09747` / `2406.00899`（v3 `2609.29448`）/ `2604.14606` | 六组首批 CI 门禁高混淆编号；抄录须核对年月与末三位 |
| **音频安全、长音频与工具基准族** | `AudioSafetyBench`（`2604.08867`）、`SACRED-Bench`（`2511.10222`）、`JALMBench`（`2505.17568`）、`AJailBench`（`2505.15406`）、`Omni-SafetyBench`（`2508.07173`）、`AudioTrust`（`2505.16211`）；`BLAB`（`2505.03054`）、`AudioMarathon`（`2510.07293`）、`VoiceGiraffe`（`2605.27976`）；`IFEval-Audio`（`2505.16774`）、`Speech-IFEval`（`2505.19037`）、`VoiceAgentBench`（`2510.07978`）、`FDB v3`（`2604.04847`）、`τ-Voice`（`2603.13686`）、`Audio2Tool`（`2604.22821`） | 禁用 6 项退役缩写；显式区分 `OpenAudio-S1`（TTS）、`OpenAudioBench`（2,701 例评测集）与 `OpenAQA-5M`（`2305.10790` 训练集） |

---

## 3. 关键技术规格、作者归属与同名文献消歧真值表

| 序号 | 模型 / 文献 | 权威核验真值（全书唯一口径） |
| :-: | :--- | :--- |
| 1 | **`NeuCodec`（`2509.09550`）** | 8 维 FSQ `[4,4,4,4,4,4,4,4]`（$4^8=65{,}536$，50 Hz / 800 bps），非 6 维网格 |
| 2 | **`Mimi` 帧率与三档码率** | `encoder_transformer` 运行于 25 Hz，250 帧滑窗 = `10.0 s`（非 20 s）；6/8/16 码本对应 `0.83 / 1.10 / 2.20 kbps` |
| 3 | **`EnCodec` 步幅与因果性** | 编码器步幅顺序 `(2, 4, 5, 8)`；24 kHz 单声道因果，48 kHz 立体声非因果 |
| 4 | **`Gemma 4` 音频边界（`2607.02770`）** | 仅 `E2B`、`E4B` 与 `12B Unified` 支持原生音频；`26B-A4B` 与 `31B` 仅视觉+文本 |
| 5 | **`VoiceGiraffe` vs `Audio MultiChallenge`** | `VoiceGiraffe`（`2605.27976`）为小时级长音频理解（113.1 h / 1,500 QA）；多轮对话记忆归 `Audio MultiChallenge`（`2512.14865`） |
| 6 | **`Step-Audio-R1.1` vs `R1.5`（`2604.25719`）** | `R1.1` 为双脑流式；`R1.5` 为 32B 纯文本输出（`AQTA`）闭源权重，聚焦 Audio RLHF |
| 7 | **`Qwen3.5-Omni` vs `Qwen3-Omni`** | `Qwen3.5-Omni`（`2604.15804`）为闭源 API；开源 Apache-2.0 `30B-A3B` 权重为 `Qwen3-Omni`（`2509.17765`） |
| 8 | **`Apple AFM`（`2507.13575`）边界** | 仅披露文本+视觉架构；语音研究见独立论文 `SpeLangy`（`2510.20860`）与 `SALAD`（`2510.13632`） |
| 9 | **`ASVspoof 5` 精确统计** | 含 `32` 种攻击算法与 `53` 支参赛队伍（`2408.08739` / `2601.03944`） |
| 10 | **同名与谱系消歧** | `CodecFake` 三篇分立（CASIA `2405.04880` / `2406.08112` 与 Wu 等 `2406.07237`）；VRPO 源头为 `LLaDA 1.5`（`2505.19223`），`DIFFA-2`（`2601.23161`）系沿用；`CHiME-8 DASR` 总览为 `2407.16447`；`Avatar Forcing` 分 `2601.00664` 与 `2603.14331`；`SALMONN-omni` 引 `2505.17060` |
| 11 | **一作与题名核验** | `2409.10358` 一作 H. Wu & S. Braun；DCASE Task 2（`2406.07250`/`2506.10097`/`2606.01578`）一作 T. Nishida；`2502.03930`（DiTAR）一作 D. Jia；`2601.20094`（T-Mimi）一作 H. Wu；`DiagLLM` 见 DOI `10.1007/s11432-024-4333-7` |
| 12 | **`MiMo-Audio` / `SING` / `SimPOTrans`** | `MiMo-Audio`（`2512.23808`）建模前 8 层并 4× 压缩至 6.25 Hz；`SING`（`2504.08907`）为单麦微结构；`SimPOTrans`（`2610.35042`）为同传 RL 框架 |

---

## 4. 已核验的 18 组上游规范仓库迁移路径

| 常见旧简称 / 迁移前路径 | 核验规范权威地址（写入 `SOURCES.lock.json`） | 迁移说明 |
| :--- | :--- | :--- |
| `mistralai/mistral-inference` | `https://github.com/mistralai/mistral-common`（配 `vLLM`） | 旧推理仓弃用，Voxtral 实时部署迁至 `mistral-common` |
| `facebookresearch/fairseq` | `https://github.com/facebookresearch/fairseq2` | 旧版归档，现代音频基建迁至 `fairseq2` |
| `Tencent/Freeze-Omni` | `https://github.com/VITA-MLLM/Freeze-Omni` | 官方托管于 `VITA-MLLM` |
| `NVIDIA/AudioFlamingo` | `https://github.com/NVIDIA/audio-flamingo` | 规范全小写连字符 |
| `ntu-spml/Full-Duplex-Bench` | `https://github.com/DanielLin94144/Full-Duplex-Bench` | 代码在一作仓库，数据集在 HF `ntu-spml` |
| `VoiceBench` | `https://github.com/MatthewCYM/VoiceBench` | 官方评测代码仓 |
| `VoxServe` | `https://github.com/vox-serve/vox-serve` | 官方组织与仓库名 |
| `volcengine/verl` | `https://github.com/verl-project/verl` & `verl-project/verl-omni` | 已迁至 `verl-project` |
| `THUDM/GLM-4-Voice` | `https://github.com/zai-org/GLM-4-Voice` | 组织迁至 `zai-org` |
| `livekit/turn-detector` | `https://huggingface.co/livekit/turn-detector` | 权重托管于 HF，插件内置于 `livekit/agents` |
| `OpenBMB/MiniCPM-o` | `OpenBMB/MiniCPM-V`、`OpenBMB/MiniCPM-o`、`OpenBMB/MiniCPM-o-Demo` | 三仓并列锁定，权重 `openbmb/MiniCPM-o-4_5` |
| `HKUSTAudio/xcodec2` | `https://github.com/zhenye234/X-Codec-2.0`（HF `HKUSTAudio/xcodec2`） | 源码与 HF Hub 分立 |
| `OpenBMB/llama.cpp-omni` | `https://github.com/OpenBMB/llama.cpp-omni`（上游 `tc-mb/llama.cpp-omni`） | 官方组织镜像同步 |
| `Aria-K-Y/BigCodec` | `https://github.com/Aria-K-Alethia/BigCodec` | 核验规范账号名 |
| `microsoft/Phi-4-multimodal` | `https://huggingface.co/microsoft/Phi-4-multimodal-instruct` | 原生发布于 HF Hub |
| `MMAR` / `EmoBox` | `https://github.com/ddlBoJack/MMAR` / `https://github.com/emo-box/EmoBox` | 一手锁定（Apache-2.0 / MIT） |
| `MiniXC/TTSDS` | `https://github.com/ttsds/ttsds` | 已迁至 `ttsds` 组织 |
| `chenju2k/wavmark` | `https://github.com/wavmark/wavmark` | 已迁至 `wavmark` 组织 |

---

## English

> **Maintainer Governance Summary (cutoff `2026-12-25`)**. This ledger complements [`HB-06`](../../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md) by separating CI reference hygiene from reader-facing model selection and the `L01`–`L29` four-layer license registry published on the interactive [English Ecosystem Board](../../site_en/ecosystem.html) (Chinese edition: [Chinese Ecosystem Board](../../site/ecosystem.html)).

1. **Permanent CI denylist (24 arXiv IDs [21 manifest + 3 historical misattributions] & 6 retired acronyms)**: The 21 manifest denylisted IDs and 6 retired acronyms live in [`scripts/book_manifest.json`](../../scripts/book_manifest.json) (`denylisted_arxiv_ids` and `retired_acronyms`), while the 3 permanently blocked historical misattributions are enforced by `scripts/verify_arxiv_ids.py`; all 24 IDs and 6 acronyms are mirrored exclusively inside the fenced JSON block in Section 1 above. `scripts/verify_arxiv_ids.py` enforces zero occurrences of all 24 IDs and 6 acronyms outside fenced code blocks across the scanned Markdown corpus, `scripts/quality_check.py`, `scripts/quality_check_en.py`, and `scripts/style_lint.py` enforce the 21 manifest IDs and 6 retired acronyms, and `scripts/audit_fact_preservation.py` enforces the 21 manifest IDs alongside cutoff dates.
2. **High-confusion citation & specification disambiguation**: Sections 2 and 3 record canonical primary identifiers (for example, `arXiv:2111.09344` for The People's Speech, `arXiv:2606.24648` for ParaPairAudioBench, `arXiv:2007.10310` for CoVoST 2, `arXiv:2309.09510` for Dynamic-SUPERB v1, and `arXiv:2505.13404` for NVIDIA Granary) alongside book-wide single-source technical facts (`NeuCodec` 8-D FSQ, `Mimi` 25 Hz / 10.0 s window, `EnCodec` `(2, 4, 5, 8)` strides, `Gemma 4` native-audio model boundary, and `Qwen3-Omni` vs. `Qwen3.5-Omni` licensing).
3. **18 verified canonical upstream migrations**: Section 4 tracks moved or renamed upstream repositories written into `codes/chapters/ch00/SOURCES.lock.json` (such as `mistral-common`, `fairseq2`, `VITA-MLLM/Freeze-Omni`, `NVIDIA/audio-flamingo`, `verl-project/verl`, `zai-org/GLM-4-Voice`, `ttsds/ttsds`, and `wavmark/wavmark`).
4. **Routine maintainer checks**: Run `.venv/bin/python scripts/verify_arxiv_ids.py --check` (Guard `N-01`: 239 scanned files / 898 allowlist entries / 24 denylisted arXiv IDs [21 manifest + 3 historical misattributions] + 6 retired acronyms), `.venv/bin/python scripts/audit_fact_preservation.py --mode check`, `.venv/bin/python scripts/style_lint.py --strict`, and `.venv/bin/python scripts/style_lint.py --strict --en` before every release or citation batch edit.
