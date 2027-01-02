# 九卷四轨学习路线与四站自测练习

🌐 **简体中文** ｜ [English](learning-path-en.md)

[回到导读](../chapters/00_overview.md#sec-3) · [运行自测脚本](../scripts/learning_path.py)

> **链接说明**：本页章节链接直接指向仓库源路径 `../chapters/*.md`，便于在 GitHub 与本地编辑器中直接打开；构建静态课程站与 GitHub Pages 网页版时，站点构建器（`scripts/stage_pages.py`）会自动将其映射为对应的 `.html` 页面。

学习语音与全模态大模型不需要按页码通读全部九卷。先用 10 分钟跑完下方四站互动自测，校准“采样 → 帧长 → 打断回滚 → 语气意图”四项直觉；再按你的起点与目标，从**双人群分流**与**四条学习轨道**中选定最短路径推进。

---

## 一、四站互动自测 · 每次只改一个条件

一通查单电话中，助手听完了音频，工具也查到了结果。现在能把结论念给用户吗？先逐站预测，再用返回值说明你还缺哪条证据。最后把同样的判断方法用到野外鸟鸣上。

### 开始运行

在仓库或完整解压的课程包根目录操作。脚本只需要 Python 3.10 或更高版本（推荐 3.12+）和 NumPy。若环境尚未就绪，先按[快速上手](../chapters/00b_first-listening-lab.md)配好轻量虚拟环境。Windows PowerShell 将下方 `.venv/bin/python` 换成 `.venv\Scripts\python.exe`。

```bash
.venv/bin/python --version
.venv/bin/python scripts/learning_path.py --quiz
.venv/bin/python scripts/learning_path.py --quiz --variant
```

输入 A、B 或 C 后按回车。第二轮每站改一个条件。答错时在命令末尾加 `--station 2` 可单独重做第二站（编号可选 1～4）。去掉 `--quiz` 可直接核对结果。脚本纯内存模拟，不访问订单、不录音、不播放，也不保存答案。

建议为两轮各记三列，分别是**运行前的预测、运行后能确认的事实、仍需补测的量**。做完再对照下方解析。

### 站 1 · 合成元音，什么时候收齐第一组？

先练习把采样点换算成毫秒。运行前哨原型脚本，再对照[首响预算](../chapters/01_problem-definition.md#sec-1-4-2)。

```bash
.venv/bin/python -m codes.chapters.ch00.first_omni_lab
.venv/bin/python -m codes.chapters.ch00.first_omni_lab --pool 8
```

默认两帧一组，步进为 20 ms。第一窗长 25 ms，第二窗晚 10 ms 开始，故须收满 35 ms。八帧一组时，步进 80 ms，首组跨度 95 ms。第二轮四帧一组，分别为 40 ms 和 55 ms。以上均未计入排队、计算或传输。若要回答首包何时到达，必须记录同一时钟基准上的起点与收包时刻。

**若看到 63 组**，再查码本大小。四帧一组的前哨模块与 `quickstart_demo` 都可得到 63 组，前者默认每级 8 个码字，后者为 4 个。不能仅凭帧数判断运行的是哪个程序。

### 站 2 · 打断查单，迟到的结果怎么办？

先体验 [Lab 4](../assets/readme/lab/lab04_duplex_latency_bargein.html) 并阅读[轮次预测与语义打断](../chapters/35_full-duplex-16step-asrc-aec3.md#sec-35-4)，再区分[播放回滚与 6 队列 epoch 冲刷](../chapters/43_voice-agents-pda-speechrag-tco.md#sec-43-3)与[任务代际围栏 `E21-04`](../exercises/ex21_voice-agents-frameworks-edge-cases.md#e21-04)。若试听音频，请先调低音量。卷三按 `Ch18 → Ch21` 顺读即可，随后在卷四[第 26 章 §26.4.1 `DuplexPO`](../chapters/28_audio-online-rl-grounding-mgrd-selfsup.md#sec-28-4-1)衔接在线强化学习对齐。

两块音频在 300 ms 和 500 ms 结束，停止播放时走到 350 ms。按整块回执只保留第一块。第二块已播的 50 ms 不能凭这份回执判断是否被听懂。两轮的播放结果相同，差别在用户请求。

- 将 42 号改成 99 号，主任务从第 1 代进入第 2 代。即使 42 号查询成功，其结果也已过期。
- 仅在旁路询问配送规则，主任务仍是第 1 代，可以接收 42 号结果。接收后能否出声，还要看当前谁持有话轮。

**若停播后又报旧单**，同时查播放器残留与回包代际。`E21-04` 用航班改签演示同一规则，本站在内存里改用订单并让旧结果晚于新结果送达。

### 站 3 · 逐字听对，意图就一定对吗？

复习[反讽例题 `E11-01`](../exercises/ex11_paralinguistics-emotion-asa.md#e11-01)与[副语言和反讽线索](../chapters/17_paralinguistics-emotion-sarcasm-asg.md#sec-17-2)。字面正负各半，反讽独立翻转意图，转写无误。只看文本时，比较照字面猜和反着猜的命中率。

反讽占 25% 时照字面猜，对 75%。占 50% 时两种都只对 50%，互信息为 0 bit。占 75% 时反着猜能对 75%，互信息回到约 0.1887 bit。第一种与第三种准确率相同，采用的判断规则却完全相反。

**若实测超过这里的上限**，核查反讽和字面是否独立、训练集与测试集是否共享可识别的说话人。该上限只适用于题设分布。

### 站 4 · 换到野外录音，峰值能证明什么？

先读[采样与奈奎斯特混叠](../chapters/02_audio-io-physics-classical-features.md#sec-2-1-1)，并结合[野外生物声学延伸专题](extensions/clinical-neuro-scientific-acoustics.md)查看 6.2 kHz 鸟鸣在 8 kHz 下折叠到 1.8 kHz 的案例。这里用 1 秒整数频率余弦模拟鸟鸣单音，直接采样且不加抗混叠滤波，脚本将频谱峰与折叠公式直接对照。

6412 Hz 在 8 kHz 和 16 kHz 采样下分别得到 1588 Hz 和 6412 Hz。改成 9600 Hz 后两次都折叠，分别得到 1600 Hz 和 6400 Hz。若原录音已被低通滤波，高频峰会消失；给 8 kHz 文件升采样也无法恢复丢失的高频成分。

**如果换了录音设备和地点，识别率同时提高**，不能直接把提升归因于带宽。应从同一批高采样率原录音派生两个版本，统一滤波规则，固定物种划分、识别器与评分口径，逐条做配对比较。

### 带走一条判断

如果用户说“真快啊”，随后改了订单号，怎样检验助手的答复？应分别核对收包时间、播放进度、工具代际和语气依据。对其中一项的测量不能替代其他三项。

---

## 二、双人群分流与四轨学习路线（Vol.0–Vol.8）

全书按知识半衰期组织为 **9 卷（`Vol.0`–`Vol.8`）共 44 篇主文档**，配套 **38 册独立习题册**（[`exercises/README.md`](../exercises/README.md)）、**16 道系统设计大题**（[`exercises/capstones.md`](../exercises/capstones.md)）、**8 册源码手册**（`HB-00`–`HB-07`）、**5 营零 GPU 实战营**（[`workshops/README.md`](../workshops/README.md)）与不入印刷的 **Layer-4 活体生态看板**（[`ecosystem/README.md`](../ecosystem/README.md)）。

### 双人群起手分流

- **人群一 · 零基础与跨领域学习者**（本科生、产品/架构转入音频或首次接触信号处理）：务必按顺序用 4 小时通读 **Vol.0 全部 4 篇轻章**（[`00_overview`](../chapters/00_overview.md) → [`00a`](../chapters/00b_first-listening-lab.md) → [`00b`](../chapters/00a_acoustics-intuition.md) → [`00c`](../chapters/00c_roadmap-and-tracks.md)），边读边听随仓母源与微玩具，再进入轨道 A 或轨道 B。首遍放心跳过标有 `[★★]` 的进阶节与附录 C 高阶证明。
- **人群二 · 文本 LLM 算法与实时语音系统工程师**（已熟悉 Transformer、KV Cache 或传统语音工程）：用 45 分钟速览 [`00_overview`](../chapters/00_overview.md) 三档延迟账、[`00a`](../chapters/00b_first-listening-lab.md) 五档显存账与 [`00c`](../chapters/00c_roadmap-and-tracks.md) 序列悬崖，跳过 `00b` 基础读写，直接按业务目标切入轨道 B、轨道 C 或轨道 D。

### 四条核心学习轨道

| 轨道 | 适用人群与目标 | 核心必读路径与配套资产 | 首遍可跳过 | 建议周期与验收 |
|---|---|---|---|---|
| **轨道 A · 零基础 14 天入门主线（`Omni-Mini`）** | 零基础学习者、产品与技术全景速览 | **Vol.0**（[`00`](../chapters/00_overview.md)–[`00c`](../chapters/00c_roadmap-and-tracks.md)）→ **Vol.1**（[`Ch01`](../chapters/01_problem-definition.md)–[`Ch03`](../chapters/03_front-end-enhancement-aec.md)、[`Ch06`](../chapters/10_streaming-asr-core-algorithms.md)）→ **Vol.2**（[`Ch10`](../chapters/09_general-audio-sed-clap.md)–[`Ch13`](../chapters/22_omni-thinker-flagships-continuous-zero-forget.md)）→ **Vol.3**（[`Ch17`](../chapters/06_discrete-quantization-neural-codecs-part1.md)–[`Ch18`](../chapters/35_full-duplex-16step-asrc-aec3.md)）→ **Vol.5**（[`Ch31`](../chapters/49_eval-first-principles-metrics-derivations.md)）＋ [18 套微玩具](../codes/toys/README.md) | **Vol.4**、**Vol.6**、`[★★]` 进阶节与[附录 C](../chapters/66_appendix-proofs-derivation.md) | `14 天`；对照[导读 14 天课表](../chapters/00_overview.md#sec-1)跑通 `doctor` 与核心微玩具 |
| **轨道 B · 实时语音助手与低延迟服务实战轨** | 后端、RTC、语音智能体与推理部署工程师 | **Vol.0**（[`00a`](../chapters/00b_first-listening-lab.md)、[`00c`](../chapters/00c_roadmap-and-tracks.md)）→ **Vol.1**（[`Ch02`](../chapters/02_audio-io-physics-classical-features.md)–[`Ch03`](../chapters/03_front-end-enhancement-aec.md)、[`Ch06`](../chapters/10_streaming-asr-core-algorithms.md)–[`Ch09`](../chapters/14_speaker-verification-diarization-mtasr.md)）→ **Vol.2**（[`Ch12`](../chapters/18_omni-backbone-multicodebook-tmrope.md)）→ **Vol.3**（[`Ch17`](../chapters/06_discrete-quantization-neural-codecs-part1.md)–[`Ch22`](../chapters/41_streaming-serving-epd-cache-specdecode.md)）→ [附录 B](../chapters/65_appendix-triage-playbook.md#sec-65-3) ＋ [`CAP-07`](../exercises/capstones.md#cap-07)–[`CAP-10`](../exercises/capstones.md#cap-10) ＋ [`HB-04`](../codes/chapters/ch00/research/04_serving_edge_and_voice_agents.md) ＋ 营 1/4 | **Vol.4** 预训练细节、**Vol.6** 选修与离散扩散证明 | `2～3 周`；跑通亚 `400 ms` 语音智能体回滚、量化探针与线上值班排障 |
| **轨道 C · 数据清洗、微调对齐与评测选型轨** | 算法应用负责人、后训练与评测选型工程师 | **Vol.0**（[`00a`](../chapters/00b_first-listening-lab.md)、[`00c`](../chapters/00c_roadmap-and-tracks.md)）→ **Vol.1**（[`Ch01`](../chapters/01_problem-definition.md)、[`Ch04`](../chapters/05_neural-bridge-continuous-encoders.md)–[`Ch05`](../chapters/08_ssl-jepa-sylber-unified-encoders.md)、[`Ch08`](../chapters/12_forced-alignment-hotwords-post-asr.md)）→ **Vol.4**（[`Ch23`](../chapters/20_data-pipelines-scaling-omni-pretraining.md)–[`Ch28`](../chapters/33_deepfake-tfl-anonymization-watermarks.md)）→ **Vol.5**（[`Ch29`](../chapters/44_corpora-multilingual-asr-translation.md)–[`Ch34`](../chapters/55_benchmarks-tracks-9-12-gen-safety-hardcases.md)）→ [`CAP-11`](../exercises/capstones.md#cap-11)–[`CAP-14`](../exercises/capstones.md#cap-14) ＋ [`HB-03`](../codes/chapters/ch00/research/03_training_sft_and_rl_recipes.md) / [`HB-06`](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md) ＋ 营 2/3/5 ＋ [活体生态](../ecosystem/README.md) | `00b` 音频读写基础、**Vol.6** 选修与[附录 C](../chapters/66_appendix-proofs-derivation.md) | `2～3 周`；交付数据清洗管线、防遗忘微调配置、四红线评审与 TCO 选型表 |
| **轨道 D · 全栈算法研究与高阶选修深研轨** | 研究生、语音与全模态算法研究员 | **Vol.1**–**Vol.5** 全线深读（重点攻读 [`Ch11`](../chapters/17_paralinguistics-emotion-sarcasm-asg.md)–[`Ch16`](../chapters/31_mechanistic-interp-audiosae-sarsteer.md)、[`Ch23`](../chapters/20_data-pipelines-scaling-omni-pretraining.md)–[`Ch28`](../chapters/33_deepfake-tfl-anonymization-watermarks.md)、[`Ch29`](../chapters/44_corpora-multilingual-asr-translation.md)–[`Ch34`](../chapters/55_benchmarks-tracks-9-12-gen-safety-hardcases.md)）→ **Vol.6**（[`Ch35`](../chapters/56_elective-ar-hybrid-codec-tts.md)–[`Ch37`](../chapters/61_elective-spatial-arrays-gense-hrtf-foa.md)）→ **Vol.7**（[附录 A](../chapters/64_appendix-symbols-math.md)、[附录 C](../chapters/66_appendix-proofs-derivation.md) 与 [38 册题解](../exercises/README.md)）→ **Vol.8**（`HB-00`–`HB-07` 与 5 营） | `00a` 基础配环境步骤；**Vol.6** 三章选修可按方向单选 | `6～12 周`；贯通定理证明、40 个纯 NumPy 内核与 A800 复现闭环 |

---

## 三、九卷全景与配套资产速查（44 章 · 38 题册 · 16 CAP · 8 手册 · 5 营）

| 分卷与层级 | 涵盖主题 | 直达权威源文件链接 |
|---|---|---|
| **Vol.0 · 导引卷（4 篇）** | 适用人群与路线、硬件显存账、声音读写与语谱图、音频入模型接口与 20 问 | [导读](../chapters/00_overview.md) · [`00a`](../chapters/00b_first-listening-lab.md) · [`00b`](../chapters/00a_acoustics-intuition.md) · [`00c`](../chapters/00c_roadmap-and-tracks.md) |
| **Vol.1 · 感知与识别卷（9 章）** | 问题定义、音频封装与时钟漂移、降噪/AEC/唤醒/VAD、连续编码器、自监督、流式与旗舰 ASR、对齐同传、多说话人 | [`Ch01`](../chapters/01_problem-definition.md) · [`Ch02`](../chapters/02_audio-io-physics-classical-features.md) · [`Ch03`](../chapters/03_front-end-enhancement-aec.md) · [`Ch04`](../chapters/05_neural-bridge-continuous-encoders.md) · [`Ch05`](../chapters/08_ssl-jepa-sylber-unified-encoders.md) · [`Ch06`](../chapters/10_streaming-asr-core-algorithms.md) · [`Ch07`](../chapters/11_flagship-asr-architectures.md) · [`Ch08`](../chapters/12_forced-alignment-hotwords-post-asr.md) · [`Ch09`](../chapters/14_speaker-verification-diarization-mtasr.md) |
| **Vol.2 · 理解与全模态主干卷（7 章）** | 通用声景与音乐理解、副语言情感反讽、TMRoPE/DeltaNet 主干机制、旗舰理解主干上下篇、声学推理、AudioSAE 可解释性 | [`Ch10`](../chapters/09_general-audio-sed-clap.md) · [`Ch11`](../chapters/17_paralinguistics-emotion-sarcasm-asg.md) · [`Ch12`](../chapters/18_omni-backbone-multicodebook-tmrope.md) · [`Ch13`](../chapters/22_omni-thinker-flagships-continuous-zero-forget.md) · [`Ch14`](../chapters/25_omni-thinker-flagships-edge-selection.md) · [`Ch15`](../chapters/26_acoustic-reasoning-tools-long-memory.md) · [`Ch16`](../chapters/31_mechanistic-interp-audiosae-sarsteer.md) |
| **Vol.3 · 语音输出、双工与服务卷（6 章）** | 可插拔语音输出编解码、全双工 16 步与 AEC3/sVAD、并行/TDM/连续双工、旁路/SSM 前沿、Voice Agent、流式服务与量化回滚 | [`Ch17`](../chapters/06_discrete-quantization-neural-codecs-part1.md) · [`Ch18`](../chapters/35_full-duplex-16step-asrc-aec3.md) · [`Ch19`](../chapters/37_full-duplex-parallel-dualstream-moshi.md) · [`Ch20`](../chapters/39_full-duplex-bypass-dualres-ssm.md) · [`Ch21`](../chapters/43_voice-agents-pda-speechrag-tco.md) · [`Ch22`](../chapters/41_streaming-serving-epd-cache-specdecode.md) |
| **Vol.4 · 预训练、微调、RL 与安全卷（6 章）** | 大规模音频数据管线与预训练、多模态 SFT 与离线偏好、在线 RL 优化器与四大战场、音频安全护栏、局部鉴伪与水印 | [`Ch23`](../chapters/20_data-pipelines-scaling-omni-pretraining.md) · [`Ch24`](../chapters/21_multimodal-sft-antiforget-offline-pref.md) · [`Ch25`](../chapters/27_audio-online-rl-optimizers-engines.md) · [`Ch26`](../chapters/28_audio-online-rl-grounding-mgrd-selfsup.md) · [`Ch27`](../chapters/32_audio-llm-safety-attacks-guardrails.md) · [`Ch28`](../chapters/33_deepfake-tfl-anonymization-watermarks.md) |
| **Vol.5 · 语料、基准与难例卷（6 章）** | ASR/方言/说话人语料、理解与标注语料、评测原则与反捷径红线、七大赛道基准与多模型难例剖析 | [`Ch29`](../chapters/44_corpora-multilingual-asr-translation.md) · [`Ch30`](../chapters/47_corpora-tts-paralinguistics-fullduplex.md) · [`Ch31`](../chapters/49_eval-first-principles-metrics-derivations.md) · [`Ch32`](../chapters/51_benchmarks-tracks-1-2-asr-meeting-speaker.md) · [`Ch33`](../chapters/53_benchmarks-tracks-5-6-reasoning-long-omni.md) · [`Ch34`](../chapters/55_benchmarks-tracks-9-12-gen-safety-hardcases.md) |
| **Vol.6 · 选修扩展卷（3 章）** | 现代声学生成与离散扩散、宽带音乐音效与开放指令分离、空间阵列前端与具身音视频急停 | [`Ch35`](../chapters/56_elective-ar-hybrid-codec-tts.md) · [`Ch36`](../chapters/59_elective-broadband-sfx-longform-music.md) · [`Ch37`](../chapters/61_elective-spatial-arrays-gense-hrtf-foa.md) |
| **Vol.7 · 题解与附录卷（3 附录 + 38 题册 + 16 CAP）** | 137 符号与 11 旗舰轴序（附录 A）、8 类崩盘速查与 30 问审稿清单（附录 B）、高阶定理证明（附录 C）、分章独立题解与系统设计大题 | [附录 A](../chapters/64_appendix-symbols-math.md) · [附录 B](../chapters/65_appendix-triage-playbook.md) · [附录 C](../chapters/66_appendix-proofs-derivation.md) · [38 册题解总览](../exercises/README.md) · [16 道 CAP 大题](../exercises/capstones.md) |
| **Vol.8 · 源码手册与实战营卷（8 手册 + 5 营）** | `HB-00`–`HB-07` 源码与复现配方；营 1–4 基础实战与营 5（Thinker RL 与安全防线）零 GPU 工程代码库 | [HB-00](../codes/chapters/ch00/research/README.md) · [HB-01](../codes/chapters/ch00/research/01_codecs_and_tokenizers.md) · [HB-02](../codes/chapters/ch00/research/02_asr_tts_and_omni_models.md) · [HB-03](../codes/chapters/ch00/research/03_training_sft_and_rl_recipes.md) · [HB-04](../codes/chapters/ch00/research/04_serving_edge_and_voice_agents.md) · [HB-05](../codes/chapters/ch00/research/05_exercises_audio_and_labs.md) · [HB-06](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md) · [HB-07](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md) · [5 营总览](../workshops/README.md) · [营 5 说明](../workshops/05_thinker_rl_and_safety/README.md) |
| **Layer-4 · 活体生态与延伸专题** | 商业定价与自建 TCO、季度选型红绿灯、API 退市日历与临床/脑机/生物工业声学延伸 | [生态总览](../ecosystem/README.md) · [定价与 TCO](../ecosystem/pricing-and-tco.md) · [季度选型](../ecosystem/quarterly-selection.md) · [退市日历](../ecosystem/sunset-calendar.md) · [延伸专题](extensions/README.md) |

---

## 四、零 GPU 四步动手闭环

完成四站判断练习并选定轨道后，可按以下四步在普通 CPU 笔记本上完成从听辨到代码验证的闭环：

1. **环境体检与微玩具听辨**：运行 `.venv/bin/python scripts/omni_lab.py doctor` 完成 10 秒体检，再按章试跑 18 套单文件可听微玩具（[`codes/toys/README.md`](../codes/toys/README.md)，命令 `.venv/bin/python scripts/omni_lab.py toy 01..18`），亲耳分辨混叠、四声塌缩、反讽盲区与量化擦音畸变。
2. **独立题解、交互工具与学生填空校验**：结合 38 册独立题解（[`exercises/README.md`](../exercises/README.md)）与 16 道系统设计大题（[`exercises/capstones.md`](../exercises/capstones.md)），在 `codes/chapters/ch*/student/` 补全待填函数并运行 `.venv/bin/python scripts/omni_lab.py check` 核验；同时使用离线浏览器实验室（[Lab 1](../assets/readme/lab/lab01_mel_rvq_codec.html)、[Lab 4](../assets/readme/lab/lab04_duplex_latency_bargein.html) 与全部微仿真器）直观改参。
3. **参数化同增益试听与真声基准对照**：18 套音频生成器全部支持 `--guide --lang {zh,en}`；对支持自定义参数的章节可导出共享增益的 A/B 对照 WAV、`MANIFEST.json` 与离线播放器到 `/tmp/omni_custom_audio/<ch>`，直接听清采样率、码率、信噪比、丢包与混响的物理代价；同时可对照 [`assets/audio/real_bench/`](../assets/audio/real_bench/MANIFEST_REAL.json) 下的 **120 段真实基准 Opus**（20 共享增益组）核验真实场景声学边界。
4. **5 营实战与综合项目落地**：运行 `.venv/bin/python scripts/omni_lab.py workshop smoke` 验通 5 营冒烟测试（含[`workshops/05_thinker_rl_and_safety/README.md`](../workshops/05_thinker_rl_and_safety/README.md)），随后转入 [HB-07 综合实战手册](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md)按 `Stage A–D` 路线图与六维量规推进落地。
