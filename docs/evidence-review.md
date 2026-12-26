<a id="top"></a>

# 怎样核对上游版本和引用依据

[English](#english) · [回到课程站导读](../chapters/00_overview.md)

在仓库根目录执行以下命令。它们只读本地文件，无需下载模型或安装上游项目。

```bash
.venv/bin/python scripts/review_evidence.py --check
.venv/bin/python scripts/review_evidence.py --upstream C1-20
.venv/bin/python scripts/review_evidence.py --list-upstreams
.venv/bin/python scripts/review_evidence.py --reference 2510.07978
.venv/bin/python scripts/review_evidence.py --reference 2510.07978v1
.venv/bin/python scripts/review_evidence.py --claim E15-08   # 现行题号别名，对应台账主键 E14-08（--claim E14-08 等价）
.venv/bin/python scripts/review_evidence.py --list-claims
.venv/bin/python scripts/review_evidence.py --coverage
.venv/bin/python scripts/review_evidence.py --claim card-calibration
.venv/bin/python scripts/review_evidence.py --claim rt-cap
```

<a id="dec-2026"></a>

## 2026-12-15 新增研究导读 · New readings

`2026-12-15` 基线新增 22 篇 2026 年 12 月的论文和技术报告，以及一篇解释直通梯度方差的早期论文。点击章号进入教材，点击研究名称查阅指定版本的原文。论文与技术报告的结果均保留各自的实验条件。比较模型时，先明确哪一个变量发生了变化。

The `2026-12-15` baseline added 22 December 2026 papers and reports plus an earlier paper on straight-through gradient variance. Use the chapter links to find the discussion and the study links to open the cited revisions. Identify what changed between experiments before comparing their results.

| 章节 / Chapter | 原文 / Source | 阅读时核对 | Question to check |
|---|---|---|---|
| [1 中](../chapters/01_problem-definition.md#sec-1-1-2) · [EN](../chapters_en/01_problem-definition.md#sec-1-1-2) | [DuplexWorld-Omni](https://arxiv.org/html/2612.14354v1) | 环境在回复时改变，助手能否根据新线索继续完成任务？ | Does the agent act on scene changes that occur while it speaks? |
| [2 中](../chapters/02_acoustic-frontends-ssl.md#sec-2-4-1) · [EN](../chapters_en/02_acoustic-frontends-ssl.md#sec-2-4-1) | [Mid-Layer Speech Alignment](https://arxiv.org/html/2612.14970v1) | 固定映射和数据，向冻结主干的哪一层注入语音？ | Which layer should receive speech features if the data and mapping stay fixed? |
| [3 中](../chapters/03_neural-codecs-tokenizers.md#sec-3-3-3) · [EN](../chapters_en/03_neural-codecs-tokenizers.md#sec-3-3-3) | [Writability](https://arxiv.org/html/2612.14317v1) | 同一表示重建得准，生成器就一定容易学吗？ | Does faithful reconstruction imply an easy learning target? |
| [4 中](../chapters/04_asr-translation-speaker.md#sec-4-1-5) · [EN](../chapters_en/04_asr-translation-speaker.md#sec-4-1-5) | [Cohere Transcribe 2.0](https://arxiv.org/html/2612.19230v1) | 边界时间网格变细，实际误差也一定变小吗？ | How does timestamp resolution differ from measured error? |
| [5 中](../chapters/05_tts-speech-generation.md#sec-5-1-4) · [EN](../chapters_en/05_tts-speech-generation.md#sec-5-1-4) | [AFTER](https://arxiv.org/html/2612.21839v1) | 合成器读到哪一个词，和用户已经听到哪个词有何区别？ | How does synthesis progress differ from the client playback cursor? |
| [6 中](../chapters/06_multistream-omni-architectures.md#sec-6-5-1) · [EN](../chapters_en/06_multistream-omni-architectures.md#sec-6-5-1) | [Sophon-Realtime v2](https://arxiv.org/html/2612.12517v1) | 首声出现时，哪些内容已经有足够证据说出口？ | Which claims can the system support when it starts speaking? |
| [7 中](../chapters/07_audio-understanding-reasoning.md#sec-7-4-5) · [EN](../chapters_en/07_audio-understanding-reasoning.md#sec-7-4-5) | [Not All Audio Counts](https://arxiv.org/html/2612.13543v1) | 移除音频以后，适配带来的增益还剩多少？ | How much of an adaptation gain survives audio ablation? |
| [8 中](../chapters/08_music-sfx-av-generation.md#sec-8-3-2) · [EN](../chapters_en/08_music-sfx-av-generation.md#sec-8-3-2) | [StemCue](https://arxiv.org/html/2612.17710v1) | 剪辑师如何分别限制对白、音乐和音效的起止？ | How can an editor control individual audio stems over time? |
| [8 中](../chapters/08_music-sfx-av-generation.md#sec-8-4-2) · [EN](../chapters_en/08_music-sfx-av-generation.md#sec-8-4-2) | [Language-queried separation](https://arxiv.org/html/2612.22063v1) | 分离质量与提示相关性需要哪些独立听测？ | How can listeners score separation quality and prompt relevance separately? |
| [9 中](../chapters/09_full-duplex-dialogue.md#sec-9-2-2) · [EN](../chapters_en/09_full-duplex-dialogue.md#sec-9-2-2) | [Fish Audio ATD](https://arxiv.org/html/2612.21921v1) | 怎样分别测量轮次预测、可撤回起草和真正发声？ | How do we time turn prediction, revocable drafting and audible output separately? |
| [9 中](../chapters/09_full-duplex-dialogue.md#sec-9-3-5) · [EN](../chapters_en/09_full-duplex-dialogue.md#sec-9-3-5) | [X-Live](https://arxiv.org/html/2612.14829v1) | 说话与工具请求并发时，何时才能确认结果？ | When can a speaking agent confirm a concurrent action? |
| [11 中](../chapters/11_data-engineering-and-multimodal-pretraining.md#sec-11-4-2) · [EN](../chapters_en/11_data-engineering-and-multimodal-pretraining.md#sec-11-4-2) | [Qwen-Audio-3.1-Captioner](https://arxiv.org/html/2612.14740v1) | 事件从前一个窗口开始，当前窗口的时间坐标怎么写？ | How should a captioner time an event that began in a previous window? |
| [13 中](../chapters/13_audio-reinforcement-learning.md#sec-13-2-1) · [EN](../chapters_en/13_audio-reinforcement-learning.md#sec-13-2-1) | [WaveRL](https://arxiv.org/html/2612.18324v1) | 师生词表不同时，如何通过波形评分？ | Can a teacher score speech from a different tokenizer? |
| [13 中](../chapters/13_audio-reinforcement-learning.md#sec-13-2-3) · [EN](../chapters_en/13_audio-reinforcement-learning.md#sec-13-2-3) | [Binary gradient estimators](https://arxiv.org/pdf/2110.03549v2#page=7) | 低温时出现大梯度的概率怎样影响方差？ | How does the frequency of large gradients affect low-temperature variance? |
| [15 中](../chapters/15_evaluation-benchmarks-selection.md#sec-15-2-2) · [EN](../chapters_en/15_evaluation-benchmarks-selection.md#sec-15-2-2) | [VoiceJudge](https://arxiv.org/html/2612.18832v1) | 跨系统表现好的裁判能挑出同一系统的最佳候选吗？ | Can a cross-system judge rank takes from just one system? |
| [15 中](../chapters/15_evaluation-benchmarks-selection.md#sec-15-3-3) · [EN](../chapters_en/15_evaluation-benchmarks-selection.md#sec-15-3-3) | [S2ST-VoiceEval](https://arxiv.org/html/2612.14337v2) | 换一种参照语言，音色相似度排序是否反转？ | Can changing the reference language reverse a speaker ranking? |
| [15 中](../chapters/15_evaluation-benchmarks-selection.md#sec-15-4) · [EN](../chapters_en/15_evaluation-benchmarks-selection.md#sec-15-4) | [Cekura Bench](https://arxiv.org/html/2612.12131v1) | 让干扰跟随对话节点，怎样检查每次写入的工具参数？ | How can we align interruptions and check the exact tool arguments on each call? |
| [16 中](../chapters/16_safety-watermarking-privacy.md#sec-16-2-4) · [EN](../chapters_en/16_safety-watermarking-privacy.md#sec-16-2-4) | [Tracing Shortcut Cues](https://arxiv.org/html/2612.15342v1) | 模型依赖的是原始语料，还是训练时裁剪出来的线索？ | Does the detector rely on cues introduced by preprocessing? |
| [16 中](../chapters/16_safety-watermarking-privacy.md#sec-16-2-4) · [EN](../chapters_en/16_safety-watermarking-privacy.md#sec-16-2-4) | [SRDF](https://arxiv.org/html/2612.17016v1) | 语音内容真实，声道间的空间关系也真实吗？ | Can genuine speech contain reconstructed spatial cues? |
| [17 中](../chapters/17_continuous-and-diffusion-audio-lm.md#sec-17-2-1) · [EN](../chapters_en/17_continuous-and-diffusion-audio-lm.md#sec-17-2-1) | [Hojo-TTS-Light V2](https://arxiv.org/html/2612.20795v1) | 连续潜帧预测和停止判断怎样分工？ | How does the model separate frame prediction from stopping? |
| [18 中](../chapters/18_spatial-array-enhancement-bridge.md#sec-18-3-3) · [EN](../chapters_en/18_spatial-array-enhancement-bridge.md#sec-18-3-3) | [MovingListenerBench](https://arxiv.org/html/2612.19604v1) | 声源和听者分别移动时，模型能区分两者吗？ | Can a model distinguish listener motion from source motion? |
| [19 中](../chapters/19_embodied-av-avatars-gui-agents.md#sec-19-5-1) · [EN](../chapters_en/19_embodied-av-avatars-gui-agents.md#sec-19-5-1) | [ELLSA-Bench](https://arxiv.org/html/2612.11226v1) | 哪些动作时序错误不会出现在最终文字记录中？ | Which errors in action timing are invisible in a final transcript? |
| [20 中](../chapters/20_clinical-neuro-and-scientific-acoustics.md#sec-20-2) · [EN](../chapters_en/20_clinical-neuro-and-scientific-acoustics.md#sec-20-2) | [EEG vowel detection](https://arxiv.org/html/2612.21590v1) | 耳语条件下的元音检测能证明什么？ | What can vowel detection during whispered speech establish? |

**上游版本。** 2026-12-15 逐项查询了 244 个 GitHub 仓库与 7 个 Hugging Face 项目的固定提交。全部 251 个提交可解析，其中 54 项与查询时的默认分支版本不同。复现教材先按锁表取版本，再单独评估升级影响。查询提交不涉及运行上游代码、复测模型或重新审定许可证。

**Pinned revisions.** On 2026-12-15 all 244 GitHub and 7 Hugging Face pins resolved. In 54 cases the default revision differed. Reproduce the pinned revision first, then evaluate upgrades separately. The metadata check did not run upstream software, reproduce scores or reassess licenses.

<a id="dec-2026-25"></a>

## 2026-12-25 增量前沿核查导读

本小节单独登记 `2026-12-15` 至 `2026-12-25` 窗口内新增核查的商业 API、开源权重、4 篇压哨预印本，以及上游锁表从 `251` 仓增补至 **`268` 仓（新增 `17` 仓）**的登记记录，作为 `2026-12-25` 版次的增量核源入口；上方 251 个仓库的 `2026-12-15` 全量固定提交核验记录保持原样，不将增量抽检外推为全仓重新在线核验。

| 类别与发布日 | 对象与核验出处 | 对应章节 / 手册 | 核查要点与口径边界 |
|---|---|---|---|
| **商业全双工 API**（`2026-12-16`） | **Google `gemini-live-1` & `gemini-live-duplex-1`**（Live Interactions `v1beta`） | 第 6、9、10、15、19 章；[HB-02](../codes/chapters/ch00/research/02_asr_tts_and_omni_models.md) | 区分 `gemini-live-1`（95% 隐式上下文缓存、WebRTC/WS）与 `gemini-live-duplex-1`（按秒双表计费：音频 `$0.09/min`、音视频 `$0.105/min`、待机 `$0.02/min` + 后台思考 token） |
| **商业 S2S API**（`2026-12-17`） | **Meta `Muse Realtime Voice`**（`muse-realtime-voice-1.0`） | 第 6、10 章；[HB-02](../codes/chapters/ch00/research/02_asr_tts_and_omni_models.md) | Meta 语音主力线由 Llama 切换至 Muse（截至 `2026-12-25` 无 Llama 5 音频）；前台原生 S2S + 异步后台任务委派，定价 `$0.02/min` |
| **商业音视频全双工**（`2026-12-18`） | **OpenAI `gpt-live-1.2`** | 第 6、10、19 章；[HB-02](../codes/chapters/ch00/research/02_asr_tts_and_omni_models.md) | 新增原生全双工实时视频与屏幕共享（纯音频 `$0.05/min`、音视频 `$0.07/min`、待机 `$0.02/min`）；`Quip` 仅限消费端无 API |
| **多模型语音族**（`2026-12-21`） | **Mistral `Voxtral 3.1`**（四模型） | 第 4、5、10 章；[HB-02](../codes/chapters/ch00/research/02_asr_tts_and_omni_models.md) | 替代 10 月 Voxtral 3：`Mini Transcribe 3.1` / `Small 3.1` / `Realtime 3.1`（`<500 ms` + EOT）/ `Mini TTS 3.1`（`$13/1M` 字符） |
| **开源全模态 MoE**（`2026-12-22`） | **Zyphra `ZONOS3-Small`**（+ `ZONOS3-Mini`） | 第 5、6 章；[HB-02](../codes/chapters/ch00/research/02_asr_tts_and_omni_models.md) | Apache-2.0，`61B` 总参 / `3.9B` 激活（Gated DeltaNet + Global Attention + `44.1 kHz` ZAC 1），单模型统一 TTS/ASR/Omni/工具调用 |
| **音乐与超轻量端侧**（`2026-12-15`） | **Google `Lyria 4`** / **Gradium `Phonon`** / **Anthropic Claude Voice** | 第 5、6、8、10、14 章 | `Lyria 4` 接替同日硬停服的 `lyria-realtime-exp`；`Phonon` 4.5M+2.7M 总下载低至 `11.5 MB`；Anthropic 公共 Messages API 截至 `2026-12-25` 仍无原生音频入/出端点 |
| **压哨预印本**（`2026-12-21..24`） | `arXiv:2612.38500` (*Imagining*)、`2612.38649` (*Search-ASR*)、`2612.37240` (*dots.scribe*)、`2612.34177` (*FlowVQ*) | 第 3、4、9 章 | 分别聚焦纯文本训练流式全模态交互、RL 自主搜索长尾实体降 WER、交错十进制时间戳 SA-ASR 与单码本+CFM `0.5 kbps` Codec；具体数字以各原表为准 |

**上游锁表增补（`251 → 268` 仓，+17 仓，锁定日 `2026-12-25`）。** [`SOURCES.lock.json`](../codes/chapters/ch00/SOURCES.lock.json) 在 `2026-12-15` 基线 251 仓之上新增 17 个锁定上游（13 个 `permissive` + 4 个 `non_commercial_research`，均含实测 40 位提交 SHA）：`C2-48 Zyphra/ZONOS3-Small`、`C2-49 OpenBMB/MiniCPM-o`、`C3-59 meituan-longcat/LongCat-AudioDiT2`、`C3-60 OpenMOSS/MOVA`、`C3-61 OpenMOSS/MOSS-TTS`、`C3-62 FireRedTeam/FireRedTTS3`、`C3-63 Tencent-Hunyuan/Hy-SimulMT`、`C3-64 inclusionAI/Ming-3.0-tts`、`C3-65 PalabraAI/redimnet2`、`C3-66 huggingface.co/gradium/phonon-4.5m-en-9voices`、`C3-67 huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B`、`C3-68 nari-labs/dia2`、`C5-17 NVIDIA/TensorRT-Edge-LLM`、`C5-18 google-ai-edge/LiteRT-LM`、`C6-22 FireRedTeam/FireRedVAD`、`C6-23 TEN-framework/ten-turn-detection`、`C8-17 facebookresearch/omnisealbench`。新增 17 仓均经 `2026-12-25` 锁定校验，与 `reports/upstream_readings.json` 中 251 基线仓的 29 仓选段核读分列记录。

## 从论文到具体命题

`scripts/stage_pages.py` 打包时加入的“查找原始依据”入口支持输入 `2510.07978`、`B46`、`WorldSense` 或 `rt-cap`。用空格组合多个检索词。离线检索不请求外部网站，打开论文或项目链接需要联网。

原有命题记录涉及 29 个 arXiv 基础编号。[补充核读表](../reports/paper_readings.tsv)为其余 802 个编号各选一处中英文语境，列出原文版本、段落位置、可支持的命题和适用边界。摘要只能支持其实际披露的内容。查找指定版本时，其他版本的摘记不会自动并入。

`verdict_at_review` 表示核读时的判定。`supported` 限于所列命题，`limited` 表示仅有部分支持，`contradicted` 表示与核读时的稿件冲突，`bibliography` 仅记录书目主题。`passage` 标明这段教材相对 `c4af676` 有无改动。改动标志无法证明同一文献在全书的每处引用均正确。一段也可能引用多篇论文，改动未必针对某个特定编号。

核对评测条件时，另读[语料和基准登记](../reports/catalog_readings.tsv)和[评测矩阵说明](benchmark-sources.md)。`review_benchmark_cells.py --catalog D11` 查阅数据集，`--catalog B46` 查阅基准。用 `--tsv reviewed.tsv` 导出分列保留历史值与核读值的完整矩阵。

## 从固定版本到复现实验

[锁表](../codes/chapters/ch00/SOURCES.lock.json)给出九类项目的固定提交、锁定日期、入口、代码和权重许可说明。`--list-upstreams` 按锁表逐仓补入[阅读与实验记录](../reports/upstream_readings.json)。例如 C1-20 的张量轴序可追到该提交的两个函数。`recorded_on` 是整理日期。没有单独取得 Git 文件标识时，`blob_sha` 保持为空，仍可按提交、路径和行号复查。

| 字段 | 可以据此判断的范围 |
| --- | --- |
| `source_review` | `pin_only` 仅有固定版本。`selected_passages` 只读了所列片段，可能只涉及许可文件。 |
| `reproduction` | 缺少实验记录时为 `not_run`。`installed`、`ran` 与 `metrics_compared` 分别表示安装、运行和对照指标。 |
| `data`、`dependencies` | 分别记复现数据和依赖，未评估时保留 `unassessed`。锁表的混合备注不自动填入这两栏。 |

有复现实验时，在 `experiments` 下以锁表 ID 登记 `commit_sha`、`stage`、`date`、`environment`、`command`、`weights`、`data`、`dependencies`、`evidence` 与 `limitations`。对照指标另附 `protocol`、`reference`、`observed`、`tolerance` 和 `agreement`。比较结果允许 `yes`、`no` 或 `inconclusive`。换提交后应重新阅读或复跑才可沿用结论。

离线检查具体选择范围时使用[上游脚本](../codes/chapters/ch00/upstream/fetch_upstreams.py)。第一条检查锁表与已有检出，第二条打印默认计划，第三条在未明确接受相应许可条件时应拒绝并返回非零。查阅 C9-08 的公开许可文件不会授予下载权限。

```bash
.venv/bin/python codes/chapters/ch00/upstream/fetch_upstreams.py --verify
.venv/bin/python codes/chapters/ch00/upstream/fetch_upstreams.py --dry-run
.venv/bin/python codes/chapters/ch00/upstream/fetch_upstreams.py --dry-run --project C9-08
```

## 从编号到可核对的结论

以现行第 15 章习题 E15-08（对应命题台账主键 `E14-08`，`--claim E15-08` 与 `--claim E14-08` 均可直接查询）为例，[VoiceAgentBench 第 3.2.2 节和表 3](https://arxiv.org/html/2510.07978v1)分列了三类任务。Qwen2.5-Omni 7B 的填参分数依次为 1.25%、0% 和 0.29%，取算术均值得到约 0.51%。单工具选择率 99.75% 只覆盖第一类。要估计选对工具之后的填参成功率，还需要同批查询的联合结果。

[题名索引](../reports/reference_titles.json)来自先前逐项读取的 arXiv 条目。程序按[全书清单](../scripts/book_manifest.json)重新定位双方主文与手册中的编号，从二级标题识别正文、延伸阅读和 HB-06 勘误区，同一行的相同拼写只记一次。禁用编号留在勘误区，不进入可用题录。查基础编号返回全部版本，带后缀时仅返回相应版本的命题和出现位置。其他拼写另列在 `other_spellings`，其中可能包含未注明版本的链接。

[命题记录](../reports/claim_readings.json)按具体断言登记，允许引用无编号的标准、模型卡和数据页。`source_read` 表示本次回看原始出处的指定部分，`prior_reading` 沿用先前阅读笔记，`pending` 缺少支持该命题的充分材料。未列的断言一律待核。新增命题应保留定位、条件、检索用的中英同一行关键词和原文版本。带版本的编号必须与出处链接一致。

`--check` 检查本地表格、锁定提交、题名集合、版本和双语定位。它不访问远端，不复算论文实验，也不判断命题是否从原文推出。价格、许可和临床用途需要在采用前重新核对相应版本、时间与适用范围。

### 哪些地方还要查

`--coverage` 按基础编号列出实际拼写、出现语境、语种和已登记的命题 ID。查到某篇论文时，先看 `claim_ids`，再用 `--claim` 阅读具体断言和边界。即使一篇论文已有核对记录，其他段落引用同一篇时也应单独审查。`--check` 要求中英文都能找到每个基础编号，允许不同语种的重复次数不同。

`other_locations` 另列可检出的外部链接、标准编号及延伸阅读中无 arXiv 编号的数字列表行。它排除围栏代码、本地地址和部分示例域名。一行可能有多个来源，或者只是一条安装链接，多类线索也能重叠。`line_claim_ids` 只表示该行已有命题记录。无链接、无编号的自然语言引述仍需人工阅读。

### 三个容易误读的例子

| 命题 | 能核对的结论 | 容易越过的边界 |
| --- | --- | --- |
| `gap-panel` | [论文第 2 页](https://aclanthology.org/2025.acl-long.428.pdf#page=2)说明用户在说话后比较文字回答。 | 不能据此估计语音音质与通话满意度的相关性。 |
| `card-calibration` | [Card 等的结果](https://www.nejm.org/doi/10.1056/NEJMoa2314132)分别描述首日 50 词、次日追加训练后的 125,000 词和后续交流速度。 | 把三者合并会让读者误以为半小时校准已产生最终表现。 |
| `rt-hit`、`rt-miss`、`rt-cap` | [型号价目](https://developers.openai.com/api/docs/models/gpt-realtime-2.1)给出每百万 token 的价格。第 10 章在固定用量下分别估算命中和失效时的通话费用。 | 历史上界 0.110 和 0.470 美元/分钟缺少逐轮用量，保留为 `pending`。图 52(b) 仅画出可复算的两个 Realtime 点。 |

另看第 15 章矩阵 5。按 [Full-Duplex-Bench v3 第 4 节、表 2 和表 6](https://arxiv.org/html/2604.04847v1)，脚注中的 `gpt-realtime-1.5` 与 `gemini-3.1-flash-live-preview` 分别对应 GPT-Realtime 与 Gemini Live 3.1。后者的任务完成时间 4.25 秒需与接话率 78% 同读。HB-06 中 4-live 的 0.39 秒、79.6% 和 gpt-live-1 的 81.7% 来自其他记录，不能从这篇文章推断。

[四份 τ³-Voice 提交](https://github.com/sierra-research/tau2-bench/tree/d92229001ad574251e4696545abcae1e74c3edaf/web/leaderboard/public/submissions)用另一种方法核对。先看 `methodology.user_simulator`，再对零售、航空和电信的三个 `pass_1` 百分数做等权平均，最后才保留一位小数。v1.1 的 `tau-ava` 和 `tau-phonic` 与 v1.0 的 `tau-gpt` 和 `tau-livekit` 分开。LiveKit 这条使用 Nova-3、GPT-4.1 和 Aura。第 15 章单独列出的 FDB-v3 级联使用 Whisper、GPT-4o 和 TTS。上述数据文件只作为榜单出处，未将其纳入源码复现清单。

`tau-repeat` 与 `tau-macro` 对应[原始 τ-bench](https://arxiv.org/html/2406.12045v1)。固定单个任务，独立重跑四次全部成功的概率为单次概率的四次方。若两个任务的单次成功概率为 0 和 1，逐任务乘方再平均得到 1/2，先平均再乘方只有 1/16。另见[语音论文](https://arxiv.org/html/2603.13686v1)的 pass@1。场景 `selection-s1` 与 `selection-s2` 标为 `exercise_assumption`，仅记录练习输入，不能拿去给实际系统排名。

**MMAU 的检查点限定**。第 7 章与 HB-06 对应[固定榜单数据](https://github.com/Sakshi113/mmau_homepage/blob/6406a071c037a37213bf445fd8cc7b0aace9cda5/leaderboard_data_v15_parsed.json#L651-L673)。在 7B 的 MiMo-Audio 行，Test-mini 的 Sound 和 Avg 分别为 81.68% 与 74.70%。该条没有写明 Instruct 后缀，不能仅由榜单确认正文所用完整检查点名称。[作者报告表 8](https://arxiv.org/html/2512.23808v1)另列 MiMo-Audio-7B-Instruct 的 82.58 与 74.90，不应将两行合并。类似地，[Daily-Omni 榜单](https://lliar-liar.github.io/Daily-Omni/)在 Qwen3.5-Omni-Plus 脚注中限定了有效回答分母。

### 如何复核改过的句子

每条记录的 `same_line` 应在两语正文各命中一行。勘误、代码和参考书目不能替代正文。对表格中的指标和对应数字，设 `ordered` 为真可检出列序变化。固定仓库的链接还要核对提交、已读文件、行段和已有的 Git 文件标识。

第二版记录格式用 `text_sha256` 绑定两种语言的原句。对命中行本身按 UTF-8 求 SHA-256，排除换行符，保留空格和标点。上下段插入文字不会改变该行摘要。若方向、措辞、数字或出处变化，先查原文版本和上下文，必要时修改命题与边界，再更新对应语言的摘要。摘要相同只能说明句子未变。命题已被删除、评级变更或段落之间的逻辑关系改变时，仍须人工确认。

`reading_sha256` 再把原句摘要与命题、出处、版本、阅读状态和适用条件绑定。维护者复核后可用 [`reading_digest(row)`](../scripts/review_evidence.py) 计算该条记录的新摘要。它能提示误换论文、误改版本或误升评级。能同时改动记录与摘要的人也能生成新的匹配值，故此检查不能替代独立复核或来源认证。

## English

[简体中文](#top) · [Course Home](../chapters_en/00_overview.md)

<a id="dec-2026-25-en"></a>

### 2026-12-25 Incremental Frontier Readings & Repository Additions

This subsection records commercial APIs, open weights, four late-December preprints, and the upstream lockfile expansion from `251` to **`268` pinned repositories (`+17` additions)** verified during the `2026-12-15` to `2026-12-25` window. The full `2026-12-15` commit-resolution audit of the 251 baseline repositories remains unchanged above; incremental additions are logged separately rather than extrapolated as a full re-crawl.

| Category & Release Date | System / Primary Source | Chapters / Handbook | Verification Scope & Boundary |
|---|---|---|---|
| **Commercial Full-Duplex API** (`2026-12-16`) | **Google `gemini-live-1` & `gemini-live-duplex-1`** (Live Interactions `v1beta`) | Ch. 6, 9, 10, 15, 19; [HB-02](../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md) | Separate `gemini-live-1` (95% implicit context caching, WebRTC/WS) from `gemini-live-duplex-1` (per-second dual-rate billing: audio `$0.09/min`, AV `$0.105/min`, idle `$0.02/min` + background thinking tokens) |
| **Commercial S2S API** (`2026-12-17`) | **Meta `Muse Realtime Voice`** (`muse-realtime-voice-1.0`) | Ch. 6, 10; [HB-02](../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md) | Meta shifts its primary voice line from Llama to Muse (no Llama 5 audio as of `2026-12-25`); native foreground S2S + async background delegation at `$0.02/min` |
| **Commercial AV Full-Duplex** (`2026-12-18`) | **OpenAI `gpt-live-1.2`** | Ch. 6, 10, 19; [HB-02](../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md) | Adds native full-duplex live video and screen sharing (audio-only `$0.05/min`, AV `$0.07/min`, idle `$0.02/min`); `Quip` remains consumer-only without an API |
| **Multi-Model Speech Family** (`2026-12-21`) | **Mistral `Voxtral 3.1`** (4 models) | Ch. 4, 5, 10; [HB-02](../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md) | Supersedes October Voxtral 3: `Mini Transcribe 3.1` / `Small 3.1` / `Realtime 3.1` (`<500 ms` + EOT) / `Mini TTS 3.1` (`$13/1M` chars) |
| **Open Omni MoE** (`2026-12-22`) | **Zyphra `ZONOS3-Small`** (+ `ZONOS3-Mini`) | Ch. 5, 6; [HB-02](../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md) | Apache-2.0, `61B` total / `3.9B` active (Gated DeltaNet + Global Attention + `44.1 kHz` ZAC 1), unifying TTS/ASR/Omni/tool calling |
| **Music & Ultra-Light Edge** (`2026-12-15`) | **Google `Lyria 4`** / **Gradium `Phonon`** / **Anthropic Claude Voice** | Ch. 5, 6, 8, 10, 14 | `Lyria 4` replaces `lyria-realtime-exp` retired on the same day; `Phonon` 4.5M+2.7M totals as low as `11.5 MB`; Anthropic public Messages API still exposes no native audio I/O endpoint as of `2026-12-25` |
| **Late-December Preprints** (`2026-12-21..24`) | `arXiv:2612.38500` (*Imagining*), `2612.38649` (*Search-ASR*), `2612.37240` (*dots.scribe*), `2612.34177` (*FlowVQ*) | Ch. 3, 4, 9 | Text-only trained streaming omni interaction, RL search-augmented long-tail ASR, interleaved decimal-timestamp SA-ASR, and single-codebook + CFM `0.5 kbps` codec; verify exact numbers in primary tables |

**Upstream lockfile expansion (`251 → 268` repos, `+17` pinned on `2026-12-25`).** [`SOURCES.lock.json`](../codes/chapters/ch00/SOURCES.lock.json) adds 17 SHA-pinned upstream repositories (13 `permissive` + 4 `non_commercial_research`) on top of the `2026-12-15` 251-repo baseline: `C2-48 Zyphra/ZONOS3-Small`, `C2-49 OpenBMB/MiniCPM-o`, `C3-59 meituan-longcat/LongCat-AudioDiT2`, `C3-60 OpenMOSS/MOVA`, `C3-61 OpenMOSS/MOSS-TTS`, `C3-62 FireRedTeam/FireRedTTS3`, `C3-63 Tencent-Hunyuan/Hy-SimulMT`, `C3-64 inclusionAI/Ming-3.0-tts`, `C3-65 PalabraAI/redimnet2`, `C3-66 huggingface.co/gradium/phonon-4.5m-en-9voices`, `C3-67 huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B`, `C3-68 nari-labs/dia2`, `C5-17 NVIDIA/TensorRT-Edge-LLM`, `C5-18 google-ai-edge/LiteRT-LM`, `C6-22 FireRedTeam/FireRedVAD`, `C6-23 TEN-framework/ten-turn-detection`, and `C8-17 facebookresearch/omnisealbench`. These 17 additions are tracked separately from the 29-repo selected-passage readings logged against the 251 baseline entries in `reports/upstream_readings.json`.

Use **Source finder** in the offline course packaged by `scripts/stage_pages.py` to search by model, ID, paper revision or exercise. Combine terms with spaces. Only the source links require a network connection. The [additional readings](../reports/paper_readings.tsv) cover one bilingual passage for each of the 802 IDs outside the 29 arXiv papers represented in the claim ledger. The evidence and scope notes are in Chinese. Search results also include the paper title and source location.

Read `verdict_at_review` against the passage at review time. A record can support a narrow assertion, limit it, contradict the earlier text, or describe a bibliography entry only. The `passage` flag describes a textual change since `c4af676`. Check the source before extending any conclusion to other passages. For benchmark conditions, see the [catalog](../reports/catalog_readings.tsv) and [matrix guide](benchmark-sources.md#english).

Run the commands at the top from the repository root. Queries and checks are offline. The upstream list joins every lock entry with [reading notes and experiment records](../reports/upstream_readings.json). A passage may cover only the license header. A missing experiment means `not_run`, with data and dependencies assessed separately. An installation or a successful run cannot establish metric agreement. Use the fetcher's `--verify` to inspect local pins and `--dry-run` to preview selection. The C9-08 example above must fail without the required opt-in.

The [title index](../reports/reference_titles.json) supports discovery. Search a base arXiv ID for all versions or a suffixed ID for that specific revision. Other spellings are listed separately. The [claim ledger](../reports/claim_readings.json) distinguishes a passage read during this review (`source_read`), an earlier reading (`prior_reading`), and insufficient evidence (`pending`). Unlisted assertions remain unassessed. Follow `--claim E15-08` (alias for primary ledger key `E14-08`; both `--claim E15-08` and `--claim E14-08` resolve directly) to [Table 3](https://arxiv.org/html/2510.07978v1) to compare the three parameter-filling scores with the single-task selection score. Their denominators differ.

The checker validates local records and bilingual text locations. It cannot confirm external content, clinical suitability, license compliance, pricing or experiment results.

### Reading the coverage report

`--coverage` lists spellings, contexts, languages and claim IDs for each base identifier. Read each claim and its scope separately. One verified passage cannot validate every use of the same paper. The checker requires each indexed base ID to appear in both languages.

`other_locations` flags external links, selected standard identifiers and numbered reading-list lines without an arXiv ID. Categories overlap. A line may contain several works or just an installation link. The scan skips fenced code and selected local or example hosts. It misses some unlinked prose references.

For example, the [interaction study](https://aclanthology.org/2025.acl-long.428.pdf#page=2) asked participants to compare written answers. [Card et al.](https://www.nejm.org/doi/10.1056/NEJMoa2314132) reported separate stages of calibration, vocabulary expansion and later conversation. The [model pricing page](https://developers.openai.com/api/docs/models/gpt-realtime-2.1) supplies token prices. Figure 52(b) plots the two reproducible Realtime scenarios. The historical upper estimates of USD 0.110 and 0.470 per minute remain pending for lack of per-turn usage records.

In [Full-Duplex-Bench v3](https://arxiv.org/html/2604.04847v1), Section 4 identifies `gpt-realtime-1.5` and `gemini-3.1-flash-live-preview`. Read the latter's 4.25-second task completion time alongside its 78% turn-take rate in Tables 2 and 6. Values in HB-06 for 4-live and gpt-live-1 come from other records.

In the [τ³-Voice submissions](https://github.com/sierra-research/tau2-bench/tree/d92229001ad574251e4696545abcae1e74c3edaf/web/leaderboard/public/submissions), first hold the user simulator constant. Ava Zero and phonic-1.1 used v1.1, while gpt-live-1 and LiveKit used v1.0 for these rows. Average the three domain percentages before rounding. The LiveKit and FDB-v3 cascades use different components. The [original τ-bench definition](https://arxiv.org/html/2406.12045v1) averages all-success probabilities across tasks after exponentiation. The S1 and S2 selection exercises carry the separate status `exercise_assumption`, with no product validation implied.

The [pinned MMAU leaderboard](https://github.com/Sakshi113/mmau_homepage/blob/6406a071c037a37213bf445fd8cc7b0aace9cda5/leaderboard_data_v15_parsed.json#L651-L673) names MiMo-Audio (7B). It gives 81.68% for Sound and 74.70% overall on Test-mini. It does not specify the Instruct suffix used in the chapter. [Table 8 of the model report](https://arxiv.org/html/2512.23808v1) separately lists 82.58 and 74.90 for MiMo-Audio-7B-Instruct. Do not merge these entries.

Each claim must match one body line per language. The optional `ordered` flag also checks term order. For source code, compare the pinned repository, file, lines and available blob ID. Schema 2 records SHA-256 over each matching UTF-8 line, excluding its line ending. A changed hash calls for rereading the primary passage before updating the claim, its scope and the affected language's hash. A matching hash confirms only that the line itself is unchanged.

`reading_sha256` binds the two text hashes to the claim, source, revision, status and scope. After reviewing an edit, use `reading_digest(row)` to compute the updated record hash. Someone changing both the record and its hash can still create a match. The check detects unintended changes and cannot authenticate a source.
