# 附录 B · 全栈排障总览、生产崩溃速查与音频大模型评审清单

🌐 **简体中文** ｜ [English](../chapters_en/65_appendix-triage-playbook.md)

> **卷七案头总览定位**：本附录隶属 **Vol.7 习题与附录卷**（全书 `1 + 8` 九册体系），服务于**生产排障工程师**（60 秒定位与 8 类崩溃速查）、**算法与系统架构师**（`Vol.0`–`Vol.8` 选路复现与 8 条预算方程）及**论文与系统评审人**（`R-01`–`R-30` 三十问审稿签收单）。联动 [`cascade_triage.py`](../codes/chapters/appendix_b/core/cascade_triage.py)（`C01`–`C08` 值班卡与 `E22-01`–`E22-12`）、[`scripts/omni_lab.py`](../scripts/omni_lab.py)（8 顶层子命令）与 [`codes/recipes/eval_bench.py`](../codes/recipes/eval_bench.py)（60 问 16 角度评测 CLI）。

| 附录模块 | 核心公式 | 配图与交互工具 | 代码核与 CLI 入口 |
|---|---|---|---|
| 全栈选路、40 核复现与口头自测（[§B.1](#sec-65-1)） | — | `Lab 5`、`Sim-21`、[生态看板](../site/ecosystem.html#tab-wizard) | `omni_lab.py` 8 子命令、`toy01..18`、5 营 `28` 冒烟 |
| 六级排障树与 8 条预算方程（[§B.2](#sec-65-2)） | 式 `(B-1)` ～ `(B-8)` | 图 B-1（图 141）、图 B-2（图 84） | `omni_lab.py run C01..C08 --trace` |
| 8 类高频生产崩溃速查总表（[§B.3](#sec-65-3)） | 式 `(B-1)` ～ `(B-8)` | 图 B-3 ～ 图 B-6、`Lab 4` | `codes/kernels/g01..g40_*.py`、`toy01..18` |
| 四步急救协议与 Case-10 实录（[§B.4](#sec-65-4)） | 式 `(B-1)`、`(B-2)`、`(B-6)` | 随仓双声道与擦音 WAV | `cascade_triage.py`、`workshops/01..05/` |
| 30 问论文与系统评审清单（[§B.5](#sec-65-5)） | 式 `(B-4)`、`(B-5)`、`(B-8)` | 图 B-7、`Sim-12` | `codes/recipes/eval_bench.py --mode dry-run` |
| 跨章综合诊断题库与校验（[§B.6](#sec-65-6)） | 式 `(B-1)` ～ `(B-8)` | — | [卷七习题总索引](../exercises/README.md) · `omni_lab.py check appendix_b` |

---

<a id="sec-65-1"></a>

## B.1 全栈阅读、复现与实验排障指南

全书 `1 + 8` 九册覆盖 `Vol.0`（导引预科）至 `Vol.8`（源码手册），易腐报价与退市日历托管于不入纸的 Layer-4 目录 [`ecosystem/`](../ecosystem/README.md)。开工前请先沿下方 3 条 Guided Track 选定最短主路。

### B.1.1 三条 Guided Track 极速选路卡（校准至 Vol.0–Vol.8）

| Guided Track | 适用读者 | 核心必读路径与配套动手 | 首遍可跳过 | 预计周期与产出 |
|---|---|---|---|---|
| **Track 1 · 14 天入门主线（`Omni-Mini`）** | 零基础跨行、本科生、产品与架构速览 | [`Vol.0`](00_overview.md)（`00`–`00c`）→ [`Ch 01`](01_problem-definition.md)–[`03`](03_front-end-enhancement-aec.md)、[`Ch 06`](10_streaming-asr-core-algorithms.md) → [`Ch 10`](09_general-audio-sed-clap.md)–[`13`](22_omni-thinker-flagships-continuous-zero-forget.md) → [`Ch 17`](06_discrete-quantization-neural-codecs-part1.md)–[`18`](35_full-duplex-16step-asrc-aec3.md) → [`Ch 31`](49_eval-first-principles-metrics-derivations.md)；配 6 站接力与 `toy01..18` | `[★★]` 进阶节、`Vol.4` RL 推导、`Vol.6` 选修与附录 C | `14 天` 跑通可听崩塌微玩具，独立看懂全模态图纸与评测红线 |
| **Track 2 · 实时语音系统与 Serving 实战轨** | 后端、RTC、NLP 转语音、端侧与推理工程师 | [`00a`](00b_first-listening-lab.md)–[`00c`](00c_roadmap-and-tracks.md) → [`Ch 02`](02_audio-io-physics-classical-features.md)–[`03`](03_front-end-enhancement-aec.md) → [`Ch 06`](10_streaming-asr-core-algorithms.md)–[`09`](14_speaker-verification-diarization-mtasr.md) → [`Ch 12`](18_omni-backbone-multicodebook-tmrope.md) → [`Ch 17`](06_discrete-quantization-neural-codecs-part1.md)–[`22`](41_streaming-serving-epd-cache-specdecode.md) → 本附录 [§B.3](#sec-65-3) → [`HB-04`](../codes/chapters/ch00/research/04_serving_edge_and_voice_agents.md#sec-1) 与 5 营实战 | 离散扩散完整证明与语料抓取细节 | `2～3 周` 落地亚 `400 ms` WebRTC Agent、量化门禁与线上排障闭环 |
| **Track 3 · 算法研究与前沿深研轨** | 研一/博士生、语音与全模态算法研究员 | `Vol.1`–`Vol.5` 主干全读（深耕 [`Ch 11`](17_paralinguistics-emotion-sarcasm-asg.md)–[`16`](31_mechanistic-interp-audiosae-sarsteer.md)、[`Ch 23`](20_data-pipelines-scaling-omni-pretraining.md)–[`28`](33_deepfake-tfl-anonymization-watermarks.md)、[`Ch 29`](44_corpora-multilingual-asr-translation.md)–[`34`](55_benchmarks-tracks-9-12-gen-safety-hardcases.md)）→ [`Vol.6`](56_elective-ar-hybrid-codec-tts.md)（Ch 35–37）→ 附录 C → `Vol.8`（`HB-00`–`HB-07`） | `Vol.6` 三章选修可按方向单选主攻 | `6～12 周` 完成从定理证明、`G01`–`G40` 核对拍到 A800 复现闭环 |

> **纯文本 NLP 转语音必防四条思维陷阱**：① **归一化幻影**：单边清洗可造出数十百分点幽灵 WER，干净 WER 也遮蔽声调与情感崩塌（[Ch 31](49_eval-first-principles-metrics-derivations.md)、`toy14`）；② **窗长虚报实时率**：流式 $\mathrm{RTF}_{\mathrm{hop}}$ 须按帧移 $D_{\mathrm{hop}}$ 而非窗长 $D_{\mathrm{win}}$ 归一化（[Ch 22](41_streaming-serving-epd-cache-specdecode.md)）；③ **速率显存鸿沟**：`50 Hz` 双流 15 分钟纯 GQA KV 单路即达 `5.49 GiB`（[Ch 12](18_omni-backbone-multicodebook-tmrope.md)、式 `(B-3)`）；④ **语音税与遗忘**：音频微调不混入 `15%～50%` 纯文本回放 $\rho_{\mathrm{txt}}$ 或解耦主干，纯文本推理将显著滑坡（[Ch 23](20_data-pipelines-scaling-omni-pretraining.md)、[Ch 24](21_multimodal-sft-antiforget-offline-pref.md)）。

### B.1.2 统一命令入口、全栈代码资产地图与复现排障

日常体检、算法复现、盲听对比、实战营冒烟与 60 问评测统一经以下两条入口执行（核心环境仅需 Python `>= 3.10` 与 `numpy >= 1.26`，零 GPU 离线可跑）：

```bash
# scripts/omni_lab.py 8 顶层子命令（list/labs/run/audio/doctor/toy/check/workshop）
.venv/bin/python scripts/omni_lab.py doctor                     # 体检环境、WAV 与微玩具
.venv/bin/python scripts/omni_lab.py list --lang zh             # 章节与实验包映射
.venv/bin/python scripts/omni_lab.py labs --lang zh             # 18 枚浏览器工具清单（含新入仓 sim21）
.venv/bin/python scripts/omni_lab.py toy 13                     # 运行微玩具 01..18（--student）
.venv/bin/python scripts/omni_lab.py run C01 --trace            # 值班卡 C01..C08 / 题号
.venv/bin/python scripts/omni_lab.py audio ch09 --lang zh       # 核验章节随仓盲听 WAV
.venv/bin/python scripts/omni_lab.py check --progress           # 核验学生填空进度
.venv/bin/python scripts/omni_lab.py workshop smoke             # 5 营 28 项零 GPU 冒烟
# 60 问 16 角度评测 CLI（sm_80 自动拦截原生 FP8 与 cu130）
.venv/bin/python codes/recipes/eval_bench.py --mode dry-run --recipe all --arch sm_80 --dtype bf16
```

| 资产体系 | 权威路径 | 规模与分卷覆盖 | 最小核验命令 | 排障要点 |
|---|---|---|---|---|
| **40 算法核** | `codes/kernels/g01..g40_*.py` | `Vol.1` `g01`–`17`、`Vol.2` `g18`–`23`、`Vol.3` `g24`–`32`、`Vol.4` `g33`–`37`、`Vol.5` `g38`、`Vol.6` `g39`–`40` | `python codes/kernels/g03_sro_clock_drift.py` | 仓库根执行防导包失败 |
| **18 微玩具** | `codes/toys/toy01..18_*.py` | `< 120` 行单文件（`toy13` 反讽、`toy14` 陷阱、`toy17` 安全、`toy18` 回滚） | `python scripts/omni_lab.py toy all` | 只读目录加 `--out /tmp/toy` |
| **5 营实战** | `workshops/01..05/` | `5` 营 `28` 冒烟（双工、评测、SFT、端侧、Thinker RL 安全） | `python scripts/omni_lab.py workshop smoke` | 单营跑 `unittest discover` |
| **18 浏览器工具** | `assets/readme/lab/` | `6` 综合（`lab01`–`06`）+ `12` 专题微仿真（`sim01..21`，含 `sim21`） | `node assets/readme/lab/check-labs-browser.mjs` | 用 `serve_site.py` 启 HTTP 206 |
| **A800 与评测** | `codes/recipes/` | [`eval_bench.py`](../codes/recipes/eval_bench.py)（60 问 16 角度 + AR-01）、`r01`–`r08`、[`live_mic_100loc.py`](../codes/recipes/live_mic_100loc.py) | `python codes/recipes/eval_bench.py --mode dry-run` | `sm_80` 用 BF16/Marlin 禁 FP8 |

### B.1.3 六条关卡晋级口头自测与 Layer-4 单源入口

合上教材口述以下六题再展开核对，检查关键直觉是否真正到位：

1. **Vol.0 → Vol.1**：`16 kHz` 采样为何把 `10 kHz` 折返成 `6 kHz`？`62.5 ppm` 漂移 15 分钟为何击穿 AEC3？
2. **Vol.1 → Vol.2**：手算 32 层、8 KV 头、头维 128、FP16 单 Token KV 占 `128 KiB`；为何 `3:1` 混合 DeltaNet 线性态不能直接切片回退？
3. **Vol.2 → Vol.3**：偶数级 FSQ `[4,4,4,4]` 漏预平移为何丢 `68.36%` 词表？Mimi 为何分裂语义与声学码本？
4. **Vol.3 双工闭环**：全双工五态机为何须增设 `WAIT` 与 `DUAL`？为何服务端 TTS 进度不能替代客户端 `played_ms`？
5. **Vol.4 训练对齐**：为何 SFT 设 `labels = -100` 不阻断跨样本注意力串音？为何单指标 WER 强化学习诱发机械拖腔？
6. **Vol.5 评测部署**：为何 H100 单路解码算力利用率 `< 0.5%`？为何零音频仍高分的模型在 AR-01 下必须否决？

<details>
<summary>六条口头自测参考答案（点击展开）</summary>

1. `16 kHz` 奈奎斯特上限 `8 kHz`，`10 kHz` 折返至 $\lvert 10 - 16\rvert = 6\ \mathrm{kHz}$（[Ch 02](02_audio-io-physics-classical-features.md)）；`62.5 ppm` 漂移 15 分钟在 `16 kHz` 下累计错位 `900` 点（`56.25 ms`），滑出 AEC3 抽头窗致回声复活（式 `(B-1)`）。
2. K/V 两份张量、FP16 每元素 `2 B`，单 Token 占 $2\times 32\times 8\times 128\times 2 = 128\ \mathrm{KiB}$；DeltaNet 状态阵 $\mathbf{S}_t$ 经遗忘门与斜投影不可逆叠加，打断须载入环形快照（8 份共 `96 MiB/路`）再重放余帧（[Ch 12](18_omni-backbone-multicodebook-tmrope.md)、[Ch 22](41_streaming-serving-epd-cache-specdecode.md)）。
3. $L = 4$ 半宽 `1.5`，未预平移直接取整仅覆盖 3 档，死码率 $1 - (3/4)^4 = 68.36\%$；Split-RVQ 隔离梯度防声学重建挤占语义（[Ch 17](06_discrete-quantization-neural-codecs-part1.md)）。
4. `WAIT` 缓冲思考停顿、`DUAL` 滤除短回馈防误断；快于实时 TTS（$\mathrm{RTF} = 0.15$）若不按 `played_ms` 裁剪将留下 `85%` 未播幻影记忆（[Ch 18](35_full-duplex-16step-asrc-aec3.md)、[Ch 21](43_voice-agents-pda-speechrag-tco.md)）。
5. `labels = -100` 仅屏蔽交叉熵损失不阻断注意力，跨样本隔离须靠 `cu_seqlens` 与 TMRoPE 复位（[Ch 23](20_data-pipelines-scaling-omni-pretraining.md)、[Ch 24](21_multimodal-sft-antiforget-offline-pref.md)）；单指标 WER 诱发拉长吐字迎合冻结 ASR（[Ch 25](27_audio-online-rl-optimizers-engines.md)）。
6. 单路解码搬全量权重仅算 `1` Token，算术强度约 `1.0 FLOP/B` 远低于 `295 FLOP/B`（[Ch 22](41_streaming-serving-epd-cache-specdecode.md)）；零音频高分说明模型靠文本猜题（Audio-Blind），未用声学证据（[Ch 31](49_eval-first-principles-metrics-derivations.md)、式 `(B-4)`）。

</details>

> **Layer-4 活体生态与入门精读单源入口**：实时商业报价、季度选型与退市日历归口 [`ecosystem/pricing-and-tco.md`](../ecosystem/pricing-and-tco.md)、[`ecosystem/quarterly-selection.md`](../ecosystem/quarterly-selection.md)、[`ecosystem/sunset-calendar.md`](../ecosystem/sunset-calendar.md) 及 **[全景生态看板](../site/ecosystem.html#tab-wizard)**；269 项语料基准机器库托管于 `schema/datasets_benchmarks_ssot.json`，四层许可总账见 **[HB-06](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md#sec-3)**。入门精读 5 篇最小起点：`HuBERT`（`2106.07447`）、`FSQ`（`2309.15505`）、`Mimi / Moshi`（`2410.00037`）、`Qwen2.5-Omni`（`2503.20215`）与 `Gander`（`2609.08977`）。

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab05_grpo_diffro_alignment.html?embed=1" data-sim-title="Lab 5 互动微模拟器：GRPO/GSPO 零方差死组与单指标 WER 刷分实验">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      微模拟器：Lab 5 GRPO/GSPO 零方差坍塌与单指标 WER 刷分实验
      <span class="sim-embed-sub">联动式 (B-7) 与 §B.3.7 崩溃类 ⑦，验证难度偏斜死组率与 WER/MOS 剪刀差</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互微模拟器</button>
      <a class="btn-link" href="../assets/readme/lab/lab05_grpo_diffro_alignment.html">全屏打开</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

---

<a id="sec-65-2"></a>

## B.2 六级全链路排障树与 8 条核心诊断预算公式

语音系统是严格因果的物理管道：**上游物理层注入的失真（回声失锁、窄带截断）必然沿管线向后伪装成下游算法故障**。告警突发时，先按下方 1 行命令在 60 秒内抓取探针，再沿**图 B-1（图 141）**自左向右逐级定界。

### B.2.1 第一分钟本机 1 行命令抓现象快查卡

| 线上突发异常现象 | 优先层 | 第一分钟本机 1 行命令 | 红线判定阈值 |
|---|---|---|---|
| 刚开口 `200 ms` 自打断，或长通话 10 分钟回声复活 | **L1** | `.venv/bin/python scripts/omni_lab.py run C01 --trace`（配 `g03_sro_clock_drift.py`） | $\mathrm{ERLE} < 10\ \mathrm{dB}$ 或 $\lvert\delta_{\mathrm{ppm}}\rvert > 50$ |
| 四声平直串义，或流式播音每 `80 ms` 规律“咔哒” | **L2** | `.venv/bin/python scripts/omni_lab.py run C02 --trace`（配 `toy 02 / toy 03`） | $f_0\ \mathrm{RMSE} > 80\ \mathrm{cents}$ 或 $\mathrm{Click}_{\mathrm{dB}} > -30\ \mathrm{dB}$ |
| 音画 3 秒漂移，或静音输入仍能高分猜题 | **L3** | `.venv/bin/python scripts/omni_lab.py run C03 --trace`（配 `toy 13 / toy 16`） | 越出 `[-60,+40] ms` 或 $\Delta_{\mathrm{audio}} < 30\ \mathrm{pp}$（AR-01 严格档；基础档 `< 10 pp`） |
| 长 CoT 越想越错、RL 零收益发散，或 TTS 机械拖腔 | **L4** | `.venv/bin/python scripts/omni_lab.py run C04 --trace`（配 `toy 09 / toy 15`） | 零方差 $> 35\%$、$\alpha_{\mathrm{aud}} < 15\%$ 或 WER 降而 MOS 崩 |
| 打断后复读未播旧话、旧工具串台，或冷场超 `1.3 s` | **L5** | `.venv/bin/python scripts/omni_lab.py run C05,C06 --trace`（配 `toy 07`） | $\rho_{\mathrm{phantom}} > 15\%$、旧代际泄漏 $> 0$ 或 $p95 > 800\ \mathrm{ms}$ |
| 离线 RTF 达标却积压、量化情感暴跌，或 Prefix 失效 | **L6** | `.venv/bin/python scripts/omni_lab.py run C07,C08 --trace`（配 `toy 10 / toy 18`） | $\mathrm{RTF}_{\mathrm{hop}} \ge 1.0$、SER 跌 $> 3\ \mathrm{pp}$ 或缓存 $< 40\%$ |

![图 B-1（图 141）：六级全链路语音与全模态智能体排障归因拓扑树](../figures/fig141_concept_six_layer_triage_map.png)

**三步读图 B-1（Z 型六级排障流程图）**：先沿物理链自左向右逐级执行探针隔离，菱形 **`探针正常?`** 绿箭 `通过` 才进下一级，红箭 `异常` 立刻修复；再按 Z 型走通上排 `L1 采集回声 → L2 前端编解码 → L3 主干 TMRoPE` 与下排 `L4 遗忘对齐 → L5 双工状态机 → L6 服务量化`；图 B-1、图 B-2(a)、`cascade_triage.py` 与 §B.3 共用统一归因口径。

### B.2.2 八条排障与评测预算核心方程（式 B-1 ～ 式 B-8）

**（1）硬件时钟漂移累计样点与残留回声自打断判据（[Ch 02](02_audio-io-physics-classical-features.md)、[Ch 03](03_front-end-enhancement-aec.md)、[Ch 18](35_full-duplex-16step-asrc-aec3.md)）**：

$$
\Delta N_{\mathrm{sro}}(T_{\mathrm{call}}) = f_s \cdot \delta_{\mathrm{ppm}} \cdot 10^{-6} \cdot T_{\mathrm{call}},
\qquad
P_{\mathrm{echo}} = P_{\mathrm{ref}}\,10^{-\mathrm{ERLE}_{\mathrm{dB}}/10} \ge \theta_{\mathrm{vad}}
\tag{B-1}
$$

式中：$\Delta N_{\mathrm{sro}}$ 为通话持续 $T_{\mathrm{call}}$ 秒后录放双晶振累计错位采样点数，$f_s$ 为采样率（$\mathrm{Hz}$），$\delta_{\mathrm{ppm}}$ 为相对时钟漂移率（$\mathrm{ppm}$），$P_{\mathrm{ref}}$ 为扬声器参考功率，$\mathrm{ERLE}_{\mathrm{dB}}$ 为回声返回损耗增强（$\mathrm{dB}$），$P_{\mathrm{echo}}$ 为残余回声功率，$\theta_{\mathrm{vad}}$ 为 VAD 门限。

手算定界：$\delta_{\mathrm{ppm}} = 62.5\ \mathrm{ppm}$ 持续 15 分钟（$900\ \mathrm{s}$）在 $16\ \mathrm{kHz}$ 下累计错位 `900` 点（`56.25 ms`），滑出 AEC3 抽头窗致回声复活；若浏览器旁路 AEC 令 $\mathrm{ERLE}_{\mathrm{dB}} = 3.0\ \mathrm{dB}$，残留功率比达 `0.5012`（较 `20 dB` 放大 50 倍），直接触发自打断。

**（2）首包延迟分解、串联方差占比与块边界爆音分贝（[Ch 17](06_discrete-quantization-neural-codecs-part1.md)、[Ch 21](43_voice-agents-pda-speechrag-tco.md)、[Ch 22](41_streaming-serving-epd-cache-specdecode.md)）**：

$$
L_{\mathrm{V2V}} = \sum_{m=1}^{M_{\mathrm{hop}}} L_m - \Delta_{\mathrm{ovl}},
\qquad
s_m^{\mathrm{var}} = \frac{\operatorname{Var}(L_m)}{\sum_{j=1}^{M_{\mathrm{hop}}} \operatorname{Var}(L_j)},
\qquad
\mathrm{Click}_{\mathrm{dB}} = 20\log_{10}\!\bigl\lvert y[M_{\mathrm{blk}}] - y[M_{\mathrm{blk}} - 1]\bigr\rvert
\tag{B-2}
$$

式中：$L_{\mathrm{V2V}}$ 为端到端往返挂钟延迟，$M_{\mathrm{hop}}$ 为串联跳数，$L_m$ 为第 $m$ 跳耗时，$\Delta_{\mathrm{ovl}}$ 为流水并行掩盖时长，$s_m^{\mathrm{var}}$ 为第 $m$ 跳方差份额，$y[M_{\mathrm{blk}}], y[M_{\mathrm{blk}}-1]$ 为声码器块拼接边界相邻样点，$\mathrm{Click}_{\mathrm{dB}}$ 为爆音分贝。`E22-10` 级联 `p95 = 1,297.0 ms` 的 `82.5%` 总方差集中在 LLM 首词（`46.9%`）与 VAD（`35.6%`）；`1.70` 边界台阶达 `+4.61 dB`，`10 ms` 互补 Hann OLA 压至 `-54.04 dB`。

**（3）全双工 GQA 与 `3:1` 混合 Gated DeltaNet 显存速算（[Ch 12](18_omni-backbone-multicodebook-tmrope.md)、[Ch 22](41_streaming-serving-epd-cache-specdecode.md)）**：

$$
\mathrm{VRAM}_{\mathrm{KV}} = 2\,L_{\mathrm{gqa}}\,B\,n_{\mathrm{kv}}\,T\,d_k\,\frac{b_{\mathrm{kv}}}{8},
\qquad
\mathrm{VRAM}_{\mathrm{delta}} = L_{\mathrm{lin}}\,B\,n_{\mathrm{lin}}\,d_v\,d_k\,\frac{b_{\mathrm{state}}}{8}\,K_{\mathrm{snap}}
\tag{B-3}
$$

式中：$\mathrm{VRAM}_{\mathrm{KV}}, \mathrm{VRAM}_{\mathrm{delta}}$ 为 GQA KV 缓存与 DeltaNet 环形快照字节占用（换算 `MiB / GiB` 除 $2^{20}$ 或 $2^{30}$），$L_{\mathrm{gqa}}, L_{\mathrm{lin}}$ 为层数，$B$ 为并发路数，$n_{\mathrm{kv}}, n_{\mathrm{lin}}$ 为头数，$T$ 为帧长，$d_k, d_v$ 为单头维度，$b_{\mathrm{kv}}, b_{\mathrm{state}}$ 为位宽（`bit`），$K_{\mathrm{snap}}$ 为快照份数。

手算基线：32 层 `3:1` 混合主干取 $L_{\mathrm{lin}} = 24, n_{\mathrm{lin}} = 16, d_k = d_v = 128$, BF16 与 $K_{\mathrm{snap}} = 8$，单路线性快照恒定 **`96 MiB`**（32 路 `3.00 GiB`），叠加 8 层 GQA（$n_{\mathrm{kv}} = 4$, BF16）10 分钟 `12.5 Hz` 对话再占 `117.19 MiB/路`；而传统 32 层纯 GQA（$n_{\mathrm{kv}} = 8$, FP16）在 `50 Hz` 15 分钟下即达 **`5.49 GiB/路`**。

**（4）Audio-Blind 反事实声学净增益与长思维链音频注意力稀释比（[Ch 15](26_acoustic-reasoning-tools-long-memory.md)、[Ch 31](49_eval-first-principles-metrics-derivations.md)）**：

$$
\Delta_{\mathrm{audio}} = \mathrm{Acc}_{\mathrm{intact}} - \mathrm{Acc}_{\mathrm{masked}},
\qquad
\alpha_{\mathrm{aud}}(L_{\mathrm{cot}}) = \frac{N_{\mathrm{aud}}}{N_{\mathrm{aud}} + L_{\mathrm{cot}}}
\tag{B-4}
$$

式中：$\mathrm{Acc}_{\mathrm{intact}}, \mathrm{Acc}_{\mathrm{masked}}$ 为完整音频与静音置零输入下的准确率，$\Delta_{\mathrm{audio}}$ 为反事实声学净增益，$N_{\mathrm{aud}}$ 为音频 Token 数，$L_{\mathrm{cot}}$ 为思维链长度，$\alpha_{\mathrm{aud}}$ 为音频等权占比。全书反失明门禁分两档：`Ch 31 / G38` 基础双门禁要求 $\Delta_{\mathrm{audio}} \ge 10\ \mathrm{pp}$ 且盲答 $\mathrm{Acc}_{\mathrm{masked}} \le 60\%$，`eval_bench.py` 严格发版门禁（AR-01）要求 $\Delta_{\mathrm{audio}} \ge 30\ \mathrm{pp}$；当 $N_{\mathrm{aud}} = 100, L_{\mathrm{cot}} = 900$ 时，$\alpha_{\mathrm{aud}}$ 跌至 `10.0%`，模型易滑向纯文本猜题。

![图 B-2（图 84）：六级语音智能体故障归因延迟预算与方差分解对比](../figures/fig84_appb_fault_triage_latency_budget.png)

**三步读图 B-2**：先用左图 `(a)` 定界（回声自打断在 `L1` 置信度 `0.95` 高于 `L5` 的 `0.75`，须先排物理回声）；再看右图 `(b)` 锈红级联柱（`82.5%` 方差集中于 LLM 与 VAD）；最后破除青绿柱 `72.8%` 视觉误解——全双工将 `p95` 压至 `363.3 ms` 使总方差骤降逾一量级，未变的网络抖动才成为残余主项。

| 全书 V2V 基准工况 | 对应章节与实验 | 代表延迟数值 | 建模假设与适用场景 |
|---|---|---|---|
| **工况一：五段教学粗算** | [`00a`](00b_first-listening-lab.md)、[`Ch 01`](01_problem-definition.md) | 级联 `1,150 ms` vs 全双工 `320 ms` | 无重叠静态加和，建立代差直觉 |
| **工况二：八跳串行模拟** | [`Ch 21`](43_voice-agents-pda-speechrag-tco.md)（对应原 v2 `E10-01/02` 仿真，见 §21.1.1 与 `E21-01`） | 各跳中位数和 `785.0 ms` | 6,000 次仿真 `p50 = 802.8 ms`、`p95 = 927.6 ms` |
| **工况三：重尾抖动排障** | 本附录 `E22-10`、`cascade_triage.py` | 级联 `1,025.7/1,297.0 ms`；全双工 `322.8/363.3 ms` | 对数正态重尾（`p50/p95`，级联中位数和 `1,001.8 ms`） |

**（5）400 分制 Elo 期望胜率与双盲配对 95% 置信半宽（[Ch 31](49_eval-first-principles-metrics-derivations.md)、[Ch 34](55_benchmarks-tracks-9-12-gen-safety-hardcases.md)）**：

$$
E_{AB} = \frac{1}{1 + 10^{(R_B - R_A)/400}},
\qquad
\Delta R_{0.95} \approx 1.96 \cdot \frac{400}{\ln 10} \cdot \frac{1}{\sqrt{N_{\mathrm{pair}}\,p(1 - p)}}
\tag{B-5}
$$

式中：$R_A, R_B$ 为两系统 Elo 分值，$E_{AB}$ 为 A 胜 B 期望概率，$N_{\mathrm{pair}}$ 为独立双盲配对票数，$p \in (0, 1)$ 为观测胜率，$\Delta R_{0.95}$ 为 Elo 差值的 95% 置信半宽。取 $p = 0.5$：$N_{\mathrm{pair}} = 100$ 时半宽 `±68.1` 分，$N_{\mathrm{pair}} = 600$ 时仍有 `±27.8` 分（领先 `16` 分无显著性），压至 `±15` 分内需约 `2,100～2,500` 场（`2,500` 场为 `±13.6` 分）。

**（6）全链路有效可用率、快于实时幻影比与代际围栏判定（[Ch 21](43_voice-agents-pda-speechrag-tco.md)、[Ch 22](41_streaming-serving-epd-cache-specdecode.md)）**：

$$
\begin{aligned}
A_{\mathrm{eff}} &= \left(\prod_{m=1}^{M_{\mathrm{hop}}} A_m\right)\bigl(1 - p_{\mathrm{stall}}\bigr)\bigl(1 - p_{\mathrm{leak}}\bigr), \\
\rho_{\mathrm{phantom}} &= 1 - \mathrm{RTF}_{\mathrm{tts}}, \qquad
\mathrm{Accept}(e) \iff \bigl(\sigma_j \neq \mathrm{cancelled}\bigr) \land \Bigl(\bigl(b_{\mathrm{fork}} = 1\bigr) \lor \bigl(r = g_j\bigr)\Bigr)
\end{aligned}
\tag{B-6}
$$

式中：$A_m$ 为第 $m$ 跳可用率，$p_{\mathrm{stall}}, p_{\mathrm{leak}}$ 为断音率与打断/串台泄漏率，$A_{\mathrm{eff}}$ 为体感有效可用率；$\mathrm{RTF}_{\mathrm{tts}} < 1$ 为 TTS 实时率，$\rho_{\mathrm{phantom}}$ 为未播幻影占比；事件 $e = (j, r, b_{\mathrm{fork}})$ 中 $\sigma_j$ 为任务态，$b_{\mathrm{fork}} = 1$ 表只读旁路，$r, g_j$ 为回调与账本代际。5 跳均 `99.5%`、卡顿 `4%`、泄漏 `3%` 时 $A_{\mathrm{eff}}$ 跌至 `90.82%`；$\mathrm{RTF}_{\mathrm{tts}} = 0.15$ 时幻影高达 `85.0%`。

**（7）在线 RL 三分布离策有效比率与 GRPO 零方差死组率（[Ch 25](27_audio-online-rl-optimizers-engines.md)、[Ch 26](28_audio-online-rl-grounding-mgrd-selfsup.md)）**：

$$
\rho_{\mathrm{eff}} = \frac{\pi_\theta(y_j \mid x)}{\pi_{\mathrm{beh}}(y_j \mid x)} = \frac{\pi_\theta(y_j \mid x)}{\pi_{\mathrm{old}}(y_j \mid x)} \cdot w_{\mathrm{stale}},
\qquad
w_{\mathrm{stale}} = \frac{\pi_{\mathrm{old}}(y_j \mid x)}{\pi_{\mathrm{beh}}(y_j \mid x)},
\qquad
P_{\mathrm{collapse}}(p, G) = p^G + (1 - p)^G
\tag{B-7}
$$

式中：$\pi_\theta, \pi_{\mathrm{old}}, \pi_{\mathrm{beh}}$ 为当前、快照与异步采样策略（[Ch 25](27_audio-online-rl-optimizers-engines.md) 等价记作 $\pi_{\mathrm{rollout}}$），$w_{\mathrm{stale}}$ 为漂移比（等价 $\eta_{\mathrm{drift}}$），$\rho_{\mathrm{eff}}$ 为总离策比；$p$ 为单次通过率，$G$ 为组采样数，$P_{\mathrm{collapse}}$ 为零方差死组率。$G = 8$ 下 $p = 0.95$ 死组率达 `66.34%`，难度过滤至 $p = 0.50$ 即降至 `0.78%`。

**（8）端侧连续语音续航预算与云端自建月度盈亏线（[Ch 21](43_voice-agents-pda-speechrag-tco.md)、[Ch 22](41_streaming-serving-epd-cache-specdecode.md)）**：

$$
T_{\mathrm{batt}} = \frac{\eta_{\mathrm{pmic}}\,E_{\mathrm{Wh}}}{P_{\mathrm{sys}} + P_{\mathrm{soc}}\!\bigl(\mathrm{RTF}_{\mathrm{hop}}\bigr) + P_{\mathrm{radio}}},
\qquad
M^* = \frac{F_{\mathrm{mo}}}{c_{\mathrm{api}} - c_{\mathrm{self}}}\quad (\mathrm{min/month})
\tag{B-8}
$$

式中：$E_{\mathrm{Wh}}$ 为电池能量（$\mathrm{Wh}$），$\eta_{\mathrm{pmic}}$ 为电源转换效率，$P_{\mathrm{sys}}, P_{\mathrm{soc}}, P_{\mathrm{radio}}$ 为系统底噪、本地推理与射频平均功耗，$T_{\mathrm{batt}}$ 为连续通话续航（$\mathrm{h}$）；$F_{\mathrm{mo}}$ 为集群月固定支出，$c_{\mathrm{api}}, c_{\mathrm{self}}$ 为商业 API 与自建单分钟边际成本，$M^*$ 为月度盈亏通话量。

手算对照：旗舰手机 $E_{\mathrm{Wh}} = 15.4\ \mathrm{Wh}, \eta_{\mathrm{pmic}} = 0.88$ 下，纯本地 3B 推理（$1.2 + 3.8 + 0.6 = 5.6\ \mathrm{W}$）续航仅 **`2.42 h`**，云端流式卸载（$1.2 + 0.5 + 1.1 = 2.8\ \mathrm{W}$）翻倍至 **`4.84 h`**；云端 $F_{\mathrm{mo}} = 18{,}000, c_{\mathrm{api}} = 0.045, c_{\mathrm{self}} = 0.005$ 时盈亏线 $M^* = \mathbf{450{,}000\ \mathrm{min/month}}$（实时单价见 [`ecosystem/pricing-and-tco.md`](../ecosystem/pricing-and-tco.md)）。

---

<a id="sec-65-3"></a>

## B.3 8 类高频生产崩溃速查总表（Symptom → Root Cause → 60-Second Probe → Fix）

本节将全书 6 卷一线故障收束为 **8 类高频生产崩溃速查表**，统一按 **现象（Symptom）→ 根因（Root Cause）→ 60 秒探针（60-Second Probe）→ 修复（Fix）→ 章节锚点** 五栏展开。

### B.3.1 崩溃类 ①：音频 I/O、`(N,C)/(C,N)` 转置与 `62.5 ppm` 硬件时钟漂移导致的 AEC 失锁

| 场景 | 现象（Symptom） | 根因（Root Cause） | 60 秒探针（60-Second Probe） | 修复（Fix） | 锚点 |
|---|---|---|---|---|---|
| **①-A 浏览器 AEC 旁路** | 开口 `200 ms` 自打断，ASR 识自身播音 | Chromium Bug 687574：WebAudio 直连 `destination` 绕过 AEC3 | 按式 `(B-1)` 算 $\mathrm{ERLE}$；`run C01 --trace` | 经 `MediaStreamAudioDestinationNode` 绑 `<audio>` | [Ch 03](03_front-end-enhancement-aec.md)、[Ch 18](35_full-duplex-16step-asrc-aec3.md) |
| **①-B `62.5 ppm` 漂移** | 10～15 min 后回声复活啸叫 | 双晶振 `62.5 ppm` 偏移（15 min 偏 `56.25 ms`）滑出 AEC3 窗 | 测参考与残差互相关滞后斜率；`g03_sro_clock_drift.py` | 启用 ASRC 分数重采样补偿 $\delta_{\mathrm{ppm}}$ 或换同晶振声卡 | [Ch 02](02_audio-io-physics-classical-features.md)、式 `(B-1)` |
| **①-C `(N,C)/(C,N)` 截断** | 立体声骤缩 `2` 点或输出白噪 | `soundfile` 出 `(N,C)` 错当 `(C,N)` 或误用 `reshape` | 断言 `N_sig >= 160`、`C <= 8`；检通道互相关 | 入口统一 `wav.T` 扩 `(B,C,N_sig)` 并加 `C=N` 单测 | [00b](00a_acoustics-intuition.md)、[附录 A](64_appendix-symbols-math.md) |
| **①-D 蓝牙/PSTN 与 iOS** | `/s,f,sh/` 擦音糊；iOS 噼啪掉帧 | HFP `8 kHz`（`+150 ms`）；G.711 截 `3.4 kHz`；主线程欠载 | `ffprobe` 查采样率、算 `4～7.5 kHz` 擦音与回调抖动 | 切机身麦+A2DP、混 `8 kHz` 增强；迁 `AudioWorklet` | [Ch 02](02_audio-io-physics-classical-features.md)、[Ch 18](35_full-duplex-16step-asrc-aec3.md) |

### B.3.2 崩溃类 ②：前端 VAD 截首字、外放自打断、NetEQ 抖动与 TCP 队头阻塞

| 场景 | 现象（Symptom） | 根因（Root Cause） | 60 秒探针（60-Second Probe） | 修复（Fix） | 锚点 |
|---|---|---|---|---|---|
| **②-A VAD 截首字** | 句首“把/卡/拍”清塞音丢失 | 缺预滚缓冲（Pre-roll），高门限跳过弱能量起始段 | 对比 VAD 戳与语谱图句首 `150～300 ms`；`g07` | Schmitt 双门限配 `200～300 ms` 预滚与尾部挂起 | [Ch 03](03_front-end-enhancement-aec.md)、[Ch 18](35_full-duplex-16step-asrc-aec3.md) |
| **②-B 外放非线性自断** | 大音量免提开 AEC 仍自打断 | 功放削波与壳体共振生谐波，线性 PBFDAF 难抵消 | 查近端峰值逼近 `0 dBFS` 与 `2f/3f` 谐波；`g26` | 播放软限幅留 `3～6 dB` 净空，启 AES 与双讲冻结 | [Ch 03](03_front-end-enhancement-aec.md)、[Ch 18](35_full-duplex-16step-asrc-aec3.md) |
| **②-C NetEQ 与 OLA 爆音** | 弱网颤音，或每 `80 ms` “咔哒” | NetEQ 伸缩 FIR 清零；声码器无状态直拼致相位台阶 | 测边界 $\mathrm{Click}_{\mathrm{dB}}$（式 `(B-2)`）；`g01` | NetEQ 保连续多相 FIR 与 PLC；因果环缓 + 互补 Hann OLA | [Ch 02](02_audio-io-physics-classical-features.md)、[Ch 17](06_discrete-quantization-neural-codecs-part1.md) |
| **②-D TCP 阻塞与梅尔错** | 弱网僵死 `600 ms+`；换编码掉分 | 末公里用 WebSocket TCP 重传锁帧；HTK/Slaney 混用 | 查 TCP 重传尖峰；`g02` 核梅尔 MAE 与 $F_1$ 峰位 | 末公里切 WebRTC UDP + Opus PLC；锁上游梅尔标度 | [Ch 02](02_audio-io-physics-classical-features.md)、[Ch 18](35_full-duplex-16step-asrc-aec3.md) |

![图 B-3：数字音频硬件时钟漂移、前端采集病理与传输链路定位视图](../figures/svg/svg_v3_v1_01_hardware_pathologies.svg)

*图 B-3 汇总崩溃类 ① 与 ② 的采集晶振、轴序布局、前端滤波与弱网传输病灶定位坐标。*

### B.3.3 崩溃类 ③：Thinker 理解“音频失明（Audio-Blind）”与跨模态幻觉

| 场景 | 现象（Symptom） | 根因（Root Cause） | 60 秒探针（60-Second Probe） | 修复（Fix） | 锚点 |
|---|---|---|---|---|---|
| **③-A Audio-Blind 劫持** | 怒吼“我真开心”判正面，反讽全错 | 题干带强先验且缺反事实约束，靠文字猜题 | 音频置零算 $\Delta_{\mathrm{audio}}$（基础 `< 10 pp` / AR-01 严格 `< 30 pp`）；`toy 13` 与 AR-01 | 评测锁 AR-01；训练加 MGRD 遮音门控与 DPI 样本 | [Ch 11](17_paralinguistics-emotion-sarcasm-asg.md)、[Ch 31](49_eval-first-principles-metrics-derivations.md) |
| **③-B Audio-CoT 倒置** | 长 CoT 越想 MMAU/MMAR 越掉分 | 长思考稀释 $\alpha_{\mathrm{aud}}$（式 `(B-4)`），滑入纯文幻觉 | 绘思考长度 vs $\alpha_{\mathrm{aud}}$ 曲线；`g22_rope_decay_reinject.py` | 限思考预算，启对称 RoPE 重注入或复听缩放工具 | [Ch 15](26_acoustic-reasoning-tools-long-memory.md)、式 `(B-4)` |
| **③-C TMRoPE 漂移** | 音画 `3 s` 脱节；长音频回忆失灵 | 2 fps 向下取整每帧漂 `20 ms`；$\theta_{\mathrm{base}}$ 错用 $10^4$ | 测 `5 s` 偏移是否越 `[-60,+40] ms`；`g19` 与 `toy 16` | 按墙钟 `round(t_ms/40)` 对齐，从 `config.json` 锁 `rope_theta` | [Ch 12](18_omni-backbone-multicodebook-tmrope.md)、[附录 A](64_appendix-symbols-math.md) |
| **③-D 码本绞碎与掩码** | Mimi 接 LM 出白噪；静音尾幻觉 | `(B,Q,T)` 误 `reshape`；多窗漏 `audio_attention_mask` | 正弦环回 `E21-05`（旧兼容 `appendix_a` 编号，防与第 21 章撞号）检 SNR；查静音区注意力权重和 | 强制 `np.swapaxes(codes,1,2)`；多窗显式透传有效掩码 | [Ch 13](22_omni-thinker-flagships-continuous-zero-forget.md)、[Ch 17](06_discrete-quantization-neural-codecs-part1.md) |

### B.3.4 崩溃类 ④：全双工 6 队列 `epoch` 脏尾回放与 `played_ms` 截断错位

| 场景 | 现象（Symptom） | 根因（Root Cause） | 60 秒探针（60-Second Probe） | 修复（Fix） | 锚点 |
|---|---|---|---|---|---|
| **④-A 6 队列脏尾回放** | 打断静默 `200 ms` 后突蹦旧残音 | 6 级异步队列未绑单调 `epoch_id`，旧帧滞后播放 | 查双声道追踪打断后旧 `epoch_id` PCM；`run C05 --trace` | 全 6 队列带 `epoch_id`，打断递增 `< 5 ms` 丢弃 `e < e_cur` | [Ch 18](35_full-duplex-16step-asrc-aec3.md)、[Ch 21](43_voice-agents-pda-speechrag-tco.md) |
| **④-B `played_ms` 错位** | 坚称已念完第三点，与入耳不符 | 快于实时 TTS（`RTF=0.15`）留 `85%` 未播幻影进历史 | 算式 `(B-6)` $\rho_{\mathrm{phantom}}$；`run E22-09 --trace` | 上报客户端 `played_ms`，按词时间戳裁剪并 `truncate` | [Ch 21](43_voice-agents-pda-speechrag-tco.md)、式 `(B-6)` |
| **④-C 异步工具串台** | 急喊改签后仍报旧单且后台已扣退 | 慢 MCP 回调缺 `TaskLedger` 围栏，写操作缺宽限窗 | 核回调 $r$ 与主代际 $g_j$；跑 `workshop smoke` 营 1 | 改口递增 $g_j$ 拦截 $r \neq g_j$；写操作加 `500 ms` 窗 + SAGA | [Ch 21](43_voice-agents-pda-speechrag-tco.md)、[Ch 20](39_full-duplex-bypass-dualres-ssm.md) |
| **④-D 抢话与重尾冷场** | 停顿 `300 ms` 抢话或冷场 `> 1.3 s` | 二态 VAD 缺 `WAIT`/`DUAL`；8 跳重尾放大 `p95` | 查 `Pause TOR` / `BC` 误断，按式 `(B-2)` 拆方差；`g27` | 升五态 FSM + 语义轮次；投机预生成 + 首 4 词起播 | [Ch 18](35_full-duplex-16step-asrc-aec3.md)、[Ch 19](37_full-duplex-parallel-dualstream-moshi.md) |

![图 B-4：全双工 6 队列 epoch 原子冲刷与 28.0 s 复合打断回滚视图](../figures/svg/svg_v3_v3_08_6queue_epoch_flush_28s.svg)

*图 B-4 对应崩溃类 ④ 的 6 队列原子冲刷与 `played_ms` 实播截断主链。*

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab04_duplex_latency_bargein.html?embed=1" data-sim-title="Lab 4 互动微模拟器：五阶段级联 vs. 原生全双工 V2V 尾延迟与打断回滚">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      微模拟器：Lab 4 五阶段 V2V 尾延迟分解与全双工打断回滚实验室
      <span class="sim-embed-sub">联动崩溃类 ④ 与 C05/C06，观测 TTS RTF 幻影占比与代际围栏拦截</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互微模拟器</button>
      <a class="btn-link" href="../assets/readme/lab/lab04_duplex_latency_bargein.html">全屏打开</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

### B.3.5 崩溃类 ⑤：Serving 阶段显存 OOM、Prefix Caching 错串与 `3:1` 混合 DeltaNet 状态漂移

| 场景 | 现象（Symptom） | 根因（Root Cause） | 60 秒探针（60-Second Probe） | 修复（Fix） | 锚点 |
|---|---|---|---|---|---|
| **⑤-A OOM 与堵车** | 32 路发 `120 s` 音频全卡 `P99` 飙或 OOM | 未做 `E → P → D` 分离；混算 `GB` 与 `GiB`（差 `7.37%`） | 按式 `(B-3)` 核 KV 与峰值；查分块 Prefill 开关 | 启 `E → P → D`、分块 Prefill、SM 切分与 `12.5 Hz` | [Ch 22](41_streaming-serving-epd-cache-specdecode.md)、式 `(B-3)` |
| **⑤-B Prefix 失效错串** | 账单涨 `5～6×`，或偶发跨租户串台 | 动态时间戳击穿缓存触 $O(K^2)$；浮点哈希不稳漏 `tenant_id` | 查 `cached_tokens`（`< 40%`）与键隔离；`g31` | 冻结静态前缀；改 `tenant_id` + `int16` PCM BLAKE3 键 | [Ch 22](41_streaming-serving-epd-cache-specdecode.md)、[Ch 21](43_voice-agents-pda-speechrag-tco.md) |
| **⑤-C DeltaNet 漂移** | 打断后 `3:1` 混合主干冒旧指令回声 | 仅切 8L GQA KV，未回滚 24L 不可逆 DeltaNet 态 $\mathbf{S}_t$ | 检线性态范数与回滚一致度；`toy 18` 与 `g21` | 每 `500 ms` 留 `8` 快照（`96 MiB/路`），5 步恢复重放 | [Ch 12](18_omni-backbone-multicodebook-tmrope.md)、[Ch 22](41_streaming-serving-epd-cache-specdecode.md) |
| **⑤-D 积压与量化蜂鸣** | 离线 `RTF=0.31` 上线积压；擦音蜂鸣 | 误除窗长；`sm_80` 强启 FP8 降速；声码器 INT4 击穿 `Snake` | 按帧移重算 $\mathrm{RTF}_{\mathrm{hop}}$；`toy 10` 及 4 探针 | 锁 $\mathrm{RTF}_{\mathrm{hop}} < 0.70$、`sm_80` BF16/Marlin、声码器末层 FP16/32 | [Ch 22](41_streaming-serving-epd-cache-specdecode.md)、[HB-04](../codes/chapters/ch00/research/04_serving_edge_and_voice_agents.md#sec-5) |

![图 B-5：E→P→D 三阶段分离、BLAKE3 Prefix Caching 与 DeltaNet 环形快照回滚视图](../figures/svg/svg_v3_v3_09_epd_prefix_rollback.svg)

*图 B-5 展示崩溃类 ⑤ 的三道引擎护栏：三阶段物理分离、确定性 `int16` BLAKE3 键与 8 快照毫秒回滚。*

### B.3.6 崩溃类 ⑥：预训练与 SFT Packing 跨样本泄漏、`labels=-100` 误解与多模态灾难遗忘

| 场景 | 现象（Symptom） | 根因（Root Cause） | 60 秒探针（60-Second Probe） | 修复（Fix） | 锚点 |
|---|---|---|---|---|---|
| **⑥-A Packing 泄漏** | 打包 Loss 极低，单句推理串入前样本 | 漏传 `cu_seqlens` 给 `varlen`，或样本边界未复位 TMRoPE | 打包两无关样本检跨样本注意力是否为 `0`；`g33` 与 `Sim-21` | 传 `int32` `cu_seqlens` 块对角掩码，起点复位 TMRoPE | [Ch 23](20_data-pipelines-scaling-omni-pretraining.md)、[Sim-21](../assets/readme/lab/sim21_token_packing_mask_formats.html) |
| **⑥-B `labels=-100` 误解** | 前样本设 `-100` 误以为隔离，仍串味 | `-100` 仅屏蔽损失不阻断注意力；缺 `audio_attention_mask` | 向 `-100` 区注大扰动，查有效位 Logits 是否变化 | 区分损失掩码与注意力块掩码，同步遮蔽静音填充 | [Ch 24](21_multimodal-sft-antiforget-offline-pref.md)、[Ch 23](20_data-pipelines-scaling-omni-pretraining.md) |
| **⑥-C 灾难遗忘与续训** | SFT 后数学语音题掉 `> 15 pp`；续训突跳 | 缺 `15%～50%` 文本回放 $\rho_{\mathrm{txt}}$；MoE 失衡；`DCP` 漏存游标 | 测纯文本 vs 语音分差；`g20` 与 `g34_lora_molora_routing.py` | 混文本回放或 MoLoRA；加模态均衡；`DCP` 全存 RNG/游标 | [Ch 12](18_omni-backbone-multicodebook-tmrope.md)、[Ch 24](21_multimodal-sft-antiforget-offline-pref.md) |

### B.3.7 崩溃类 ⑦：在线 RL 三分布离策崩溃、KL `k_3` 符号写反与零方差死组

| 场景 | 现象（Symptom） | 根因（Root Cause） | 60 秒探针（60-Second Probe） | 修复（Fix） | 锚点 |
|---|---|---|---|---|---|
| **⑦-A 三分布离策爆炸** | 异步采样 + `FSDP` 数十步后崩成乱码 | $\pi_{\mathrm{beh}}$ 偏离 $\pi_{\mathrm{old}}$，真实比 $\rho_{\mathrm{eff}} = (\pi_\theta/\pi_{\mathrm{old}})w_{\mathrm{stale}}$ 破界 | 监控式 `(B-7)` $w_{\mathrm{stale}}$、裁剪率与熵；`g35` | 限陈旧步数、对齐采样精度，加 $C_{\mathrm{is}}$ 或切 DAPO/SAPO | [Ch 25](27_audio-online-rl-optimizers-engines.md)、式 `(B-7)` |
| **⑦-B `KL k_3` 符号写反** | 开 KL 惩罚后策略反越跑越远发散 | $k_3$ 漏 `.detach()` 或颠倒 $\pi_{\mathrm{ref}}/\pi_\theta$ 令梯度反向 | 令 $\pi_\theta > \pi_{\mathrm{ref}}$ 检梯度是否压低 $\ln\pi_\theta$；`g35` | 锁 $\rho_{\mathrm{ref}} = \exp(\ln\pi_{\mathrm{ref}} - \ln\pi_\theta)$ 与符号单测 | [Ch 25](27_audio-online-rl-optimizers-engines.md)、图 B-6 |
| **⑦-C 零方差与 MoE 尖峰** | GRPO 千步无收益；MoE 单步砸崩 | 难度偏斜致 $P_{\mathrm{collapse}} > 35\%$；MoE Token 比尖峰且负优势不裁 | 查零方差组占比与 Token 比 `p99`；跑 `Lab 5` | 过滤 $0.15 < p < 0.85$；稀疏 MoE 改序列级 GSPO | [Ch 25](27_audio-online-rl-optimizers-engines.md)、[Ch 26](28_audio-online-rl-grounding-mgrd-selfsup.md) |
| **⑦-D 单指标 WER 投机** | 离线 WER 大降，听测像机械念经 | 单 `1 - WER` 诱发拉长吐字、压平语调迎合冻结 ASR | 并排画 WER 与盲听 CMOS 剪刀差；跑 `toy 09` | 加韵律/音色/情感复合奖（AudioRubrics）与 KL 锚定 | [Ch 26](28_audio-online-rl-grounding-mgrd-selfsup.md)、[Ch 31](49_eval-first-principles-metrics-derivations.md) |

![图 B-6：单卡 A800 在线 RL 显存核算与 KL k_3 自动微分方向校验视图](../figures/svg/svg_v3_v4_04_a800_rl_vram_kl_k3.svg)

*图 B-6 汇总崩溃类 ⑦ 的 `KL k_3` 梯度方向校验与单卡 `1×A800（80 GiB）` 在线 RL 显存和六维熔断面板。*

### B.3.8 崩溃类 ⑧：评测分数虚高（单边归一化、`<think>` 未剥离、`SIM-r` 染色与前置降噪洗毁副语言）

| 场景 | 现象（Symptom） | 根因（Root Cause） | 60 秒探针（60-Second Probe） | 修复（Fix） | 锚点 |
|---|---|---|---|---|---|
| **⑧-A 归一化假满分** | WER 突跳数十 pp；标点语义反转判 `0%` | 单边清洗造幽灵错率；全删标点掩盖相反停顿语义 | 单边 vs 双边、去/保标点对照；`toy 14` 与 `Sim-12` | 锁双边一致幂等归一化器，指令场景必报保标点一致率 | [Ch 31](49_eval-first-principles-metrics-derivations.md)、[Sim-12](../assets/readme/lab/sim12_wer_cer_mer_diff.html) |
| **⑧-B `<think>` 未剥离** | 答对结论却判低分或 `WER > 100%` | 对原始输出全文评分，未剥 `<think>` 或未检 `OSR` | 抽查 20 条失败原始串与解析串；`eval_bench.py` | 严格先剥闭合 `<think>` 再评，格式坏例 `OSR = 0` | [Ch 15](26_acoustic-reasoning-tools-long-memory.md)、[Ch 31](49_eval-first-principles-metrics-derivations.md) |
| **⑧-C `SIM-r` 与小样 FAD** | 电子味模型相似度反超 `+0.07`；FAD 误杀 | 同编解码重建参考 `SIM-r` 染色；小样本协方差正偏 | 并排算 `SIM-o` 与 `SIM-r` 查秩反转；`g38` 与 `toy 14` | 横评唯一锁原声 `SIM-o`；分布距离用无偏 $\mathrm{FAD}_\infty$ | [Ch 31](49_eval-first-principles-metrics-derivations.md)、[Ch 34](55_benchmarks-tracks-9-12-gen-safety-hardcases.md) |
| **⑧-D 降噪洗毁副语言** | 降噪后干净 WER 好，哭笑/四声/擦音崩 | 激进抑制把气声、$f_0$ 与擦音当噪抹除；裁判翻转 `52%` | 跑四探针（$f_0$ / 情感 / `4～7.5 kHz` 擦音保留比 $\eta_{\mathrm{fric}}$ / 反讽）与双序裁判；`toy 03` | 必过四探针（红线 4）；裁判强制双序，发版锚真人 CMOS | [Ch 11](17_paralinguistics-emotion-sarcasm-asg.md)、[Ch 31](49_eval-first-principles-metrics-derivations.md) |

---

<a id="sec-65-4"></a>

## B.4 线上值班四步急救协议与 Case-10 第二部分（4 篇多红灯排障实录）

多盏告警并发时遵循 **`L1` 物理层硬抢占 `L2`–`L6`**、`L1` 正常再按归一化严重度降序裁决的四步协议：① 边缘抓 `30 s` 双声道原始录音算 $\mathrm{ERLE}$、带宽与 $\delta_{\mathrm{ppm}}$（异常则暂停下游调参）；② 跳过 LLM 做最小环回核梅尔 MAE、四声 $f_0$、$\mathrm{Click}_{\mathrm{dB}}$、轴序 SNR 与 AR-01 净增益；③ 查单通 OTel 瀑布图按式 `(B-2)` 拆方差并验 `played_ms`、脏尾 `epoch_id` 与 $r = g_j$；④ 按帧移重算 $\mathrm{RTF}_{\mathrm{hop}}$、核 DeltaNet 快照回滚、`cached_tokens` 命中率与四项量化探针。

| 层级 | 线上告警与联合探针触发阈值（`cascade_triage.py` + `g03` / AR-01） | 上线放行门禁 | 冲突裁决规则 |
|---|---|---|---|
| **L1** | $\mathrm{ERLE} < 10\ \mathrm{dB}$、带宽 $\le 4.0\ \mathrm{kHz}$ 或 $\lvert\delta_{\mathrm{ppm}}\rvert > 50$（扩展探针 `g03`） | $\mathrm{ERLE} \ge 20\ \mathrm{dB}$ 且擦音完整 | 严格硬抢占 `L2`–`L6` |
| **L2** | $\mathrm{Click}_{\mathrm{dB}} > -30\ \mathrm{dB}$ 或 $f_0$ 误差 $> 80\ \mathrm{cents}$ | 无周期爆音且 $f_0 < 50\ \mathrm{cents}$ | 按严重度参与 `L2`–`L6` 排序 |
| **L3** | 音画偏移越 `[-60,+40] ms`、KV `> 85%` 或 $\Delta_{\mathrm{audio}} < 30\ \mathrm{pp}$（扩展探针 AR-01 严格档，基础档 `< 10 pp`） | EBU R37 窗内且 AR-01 达标 | 按严重度参与 `L2`–`L6` 排序 |
| **L4** | GRPO 零方差 `> 35%`、$\Delta\mathrm{WER} < -3\ \mathrm{pp}$ 且 MOS 跌 `> 0.35`（扩展探针 `g22` 检 $\alpha_{\mathrm{aud}} < 15\%$） | 文本掉分 $\le 1.5\ \mathrm{pp}$ 且盲听达标 | $\alpha_{\mathrm{aud}} < 15\%$ 触发 `L4` 预警 |
| **L5** | $\rho_{\mathrm{phantom}} > 15\%$、旧代际 `> 0`、误打断 `> 25%` 或 $p95 > 800\ \mathrm{ms}$ | 泄漏 `= 0`、误打断 `< 5%`、$p95 \le 400\ \mathrm{ms}$ | 按严重度参与 `L2`–`L6` 排序 |
| **L6** | $\mathrm{RTF}_{\mathrm{hop}} \ge 1.0$；SER 跌 `> 3 pp` 且 $\lvert\Delta\mathrm{WER}\rvert < 1.5\ \mathrm{pp}$；或缓存 `< 40%` 且 `cost_per_min > 0.12` | $\mathrm{RTF}_{\mathrm{hop}} < 0.70$、SER 跌 $\le 1.5\ \mathrm{pp}$、缓存 $\ge 80\%$ | 按严重度参与 `L2`–`L6` 排序 |

### B.4.1 Case-10 第二部分：4 篇生产级多红灯排障实录

承接 [附录 A §A.4.3](64_appendix-symbols-math.md) 的 9 级张量形状贯通表，以下 4 篇实录演示完整闭环：

#### 实录一（L1 抢占）：蓝牙 HFP `3.4 kHz` 截断并发 WebRTC AEC Bug 687574

- **报警与实听**：网页蓝牙客服并发自打断 `60%`、ASR 识别助手台词、`/s, f, sh/` 错字飙升与延迟超 `1.5 s`；随仓对比 [`duplex_echo_self_interrupt_stereo.wav`](../assets/audio/v2/scenes/duplex_echo_self_interrupt_stereo.wav) 与 [`ch12_bluetooth_hfp_cvsd_8k.wav`](../codes/chapters/ch12/audio/ch12_bluetooth_hfp_cvsd_8k.wav)。
- **三步定位与闭环**：依次执行 `omni_lab.py run C01 --trace`、`ffprobe -show_streams edge.wav` 与 `omni_lab.py run E22-01,E22-02 --trace`。沿**图 B-1**执行 L1 抢占并代入式 `(B-1)` 得 $\mathrm{ERLE} = 3.0\ \mathrm{dB}$（WebAudio 直连 `destination` 绕过 AEC3）且 HFP 降档 `8 kHz` 截断擦音；按 [HB-04](../codes/chapters/ch00/research/04_serving_edge_and_voice_agents.md#sec-7-3) 经 `MediaStreamAudioDestinationNode` 绑 DOM `<audio>` 恢复 `24 dB` ERLE，提示切机身麦 + A2DP 并混入 `8 kHz` 增强，四灯归零。

#### 实录二（L2–L3 并发）：Mimi/Moshi `N9` 轴序绞碎并发单边归一化幽灵 WER

- **报警与实听**：`12.5 Hz` Mimi 接自研 Moshi 主干出类白噪，回归同时报中文 WER 骤降 `12 pp`、英文暴涨 `+68 pp`；随仓对比 [`ch04_multistream_misaligned.wav`](../codes/chapters/ch04/audio/ch04_multistream_misaligned.wav) 与 [`ch04_multistream_aligned.wav`](../codes/chapters/ch04/audio/ch04_multistream_aligned.wav)。
- **三步定位与闭环**：依次跑 `omni_lab.py run E21-05 --trace`、`omni_lab.py toy 14` 与 `run C02,C03 --trace`。对照 [附录 A §A.4.2](64_appendix-symbols-math.md)，Mimi 输出 `(B,Q,T)` 误用 `reshape` 转 `(B,T,Q)`（`0.64 s` 下 $T = Q = 8$ 侥幸过测），且评测单边清洗参考文本触发 [Ch 31](49_eval-first-principles-metrics-derivations.md) 幽灵 WER；改用 `np.swapaxes(codes, 1, 2)`、加非方阵单测并锁死双边幂等归一化后双双恢复。

#### 实录三（L5 双灯）：全双工幻影上下文并发异步 MCP `turn_id` 竞态回执

- **报警与实听**：用户打断改口“改签明天”，3 秒后助手先声称“已念完第三条规则”又播报废弃退票结果；参考 [`duplex_bargein_yield_stereo.wav`](../assets/audio/v2/scenes/duplex_bargein_yield_stereo.wav) 核对实播截断点。
- **三步定位与闭环**：依次跑 `omni_lab.py run C05,C06 --trace`、`run E22-09 --trace` 与 `workshop smoke` 复验营 1 围栏。由式 `(B-6)` 得快于实时 TTS（$\mathrm{RTF} = 0.15$）留 `85%` 幻影且旧代际回执 $r < g_j$ 漏过检验；打断清队上报 `played_ms` 执行 `conversation.item.truncate`、`TaskLedger` 递增 $g_j$ 拦截 $r \neq g_j$ 回调后压测零泄漏。

#### 实录四（L6 双灯）：长音频 Prefill 阻塞并发声码器全 INT4 擦音蜂鸣

- **报警与实听**：离线报 `RTF = 0.31` 且 WER 持平，高并发持续推流后积压伴高频金属蜂鸣；随仓对比 [`ch13_vocoder_full_int4_buzz.wav`](../codes/chapters/ch13/audio/ch13_vocoder_full_int4_buzz.wav) 与 [`ch13_vocoder_mixed_int8_fp32tail.wav`](../codes/chapters/ch13/audio/ch13_vocoder_mixed_int8_fp32tail.wav)。
- **三步定位与闭环**：依次跑 `omni_lab.py run C07,C08 --trace`、`omni_lab.py run E21-08 --trace`（旧兼容 `appendix_a` 编号）、`omni_lab.py run E22-11 --trace` 与 `toy 10`。离线误除 `320 ms` 窗长掩盖真实 $\mathrm{RTF}_{\mathrm{hop}} = 1.24$ 且长 Prefill 阻塞 Decode，声码器全 INT4 击穿 `Snake` 激活毁坏擦音；按 [Ch 22](41_streaming-serving-epd-cache-specdecode.md) 启 `E → P → D` 分离、分块 Prefill、CUDA Graph 与异构量化（声码器末两层锁 FP16/FP32），10 分钟压测零积压且蜂鸣消除。

---

<a id="sec-65-5"></a>

## B.5 30 问音频大模型论文与系统评审清单（`R-01`–`R-30`）

下表将论文审稿、供应商选型与模型上线签收收束为 **6 组共 30 问（`R-01`–`R-30`）**，严格对应四条音频红线、八要素口径、因果与 `RTF` 口径、四层许可、安全防线以及防泄题与统计显著性。**凡命中任意一条一票否决红线，学术审稿应给 Major Revision / Reject，工程评审应直接阻塞发版并要求补齐同口径证据**。

![图 B-7：音频评测四大红线、八要素同口径底座与私有评测闭环视图](../figures/svg/svg_v3_v5_03_4redlines_8elements_mvp.svg)

*图 B-7 将四红线与八要素审核框架浓缩为单页盾牌，与下方六组 30 问一一对应。*

### B.5.1 组一（`R-01`–`R-05`）：四条音频红线与主客观盲听基石

| 编号与核查项 | 一票否决红线（Veto Threshold） | 审稿人追问模板 | 锚点 |
|---|---|---|---|
| **`R-01` 跨面板 MOS 禁比** | 摘抄他文绝对 MOS 直接相减宣称领先 | 表 X 各系统 MOS 是否产自同一盲听面板？若否，请改报同场配对 CMOS、Wilcoxon $p$ 值或 MUSHRA 置信区间。 | [Ch 31](49_eval-first-principles-metrics-derivations.md) |
| **`R-02` 代理指标分离** | `MOS > 4.1` 高保真区仅凭 UTMOS 领先称超越真人 | 高保真区 UTMOS 易压制自然气声，请补不少于 30 人的双盲配对 CMOS 并核验与代理分的相关性。 | [Ch 31](49_eval-first-principles-metrics-derivations.md) |
| **`R-03` `SIM-o` vs `SIM-r`** | 跨编解码器横评仅报 `SIM-r` 或隐瞒重建参考 | 请明示相似度是否对原始波形计算（`SIM-o`）；若用重编码参考（`SIM-r`），请补报 `SIM-o` 排除染色红利。 | [Ch 31](49_eval-first-principles-metrics-derivations.md) |
| **`R-04` 双边归一化锁** | 单边清洗造幽灵错率，或删标点将反转句判 `0%` | 请公布归一化脚本版本并确认双边一致；针对数字、专名及否定停顿样本，请补报保标点语义一致率。 | [Ch 31](49_eval-first-principles-metrics-derivations.md) |
| **`R-05` 四探针与双序裁判** | 降噪/量化回避声调与擦音退化；裁判未 A/B 互换 | 请补四声 $f_0$ 误差、情感识别及 `4～7.5 kHz` 擦音探针；自动裁判请汇报 A/B 与 B/A 双序互换一致率。 | [Ch 11](17_paralinguistics-emotion-sarcasm-asg.md)、[Ch 31](49_eval-first-principles-metrics-derivations.md) |

### B.5.2 组二（`R-06`–`R-10`）：八要素同口径与可复现披露

| 编号与核查项 | 一票否决红线（Veto Threshold） | 审稿人追问模板 | 锚点 |
|---|---|---|---|
| **`R-06` 数据版本与存活数** | 混排不同修订版（`MMAU` 初版 vs `v05.15.25`）或隐瞒外链失效 | 请明示各集确切版本号与实测样本数 $N$；外链音视频集请列失效比并确认基线在同存活子集重跑。 | [Ch 31](49_eval-first-principles-metrics-derivations.md) |
| **`R-07` 声学条件与字幕** | 己方开字幕（`w/ sub`）或长思考，却与纯音频基线同列 | 请明示信噪比、声道及字幕/热词/思考开关，并在主表中将纯音频与字幕辅助结果彻底分栏。 | [Ch 31](49_eval-first-principles-metrics-derivations.md) |
| **`R-08` 同条件基线解码** | 自测开浅融合或重打分，基线仅贪婪解码且未标明 | 请确认全部基线采用一致解码策略与后处理；若挂外部语言模型，请补充无外挂 LM 的同条件消融。 | [Ch 06](10_streaming-asr-core-algorithms.md)、[Ch 31](49_eval-first-principles-metrics-derivations.md) |
| **`R-09` 聚合与不确定度** | 未写微/宏平均，单种子 `< 0.5 pp` 差距宣称 SOTA | 请注明微平均或宏平均，并补至少 3 个种子的均值标准差，或配对 Bootstrap 95% 置信区间。 | [Ch 31](49_eval-first-principles-metrics-derivations.md) |
| **`R-10` 一手出处与配置** | 二次转引无源数字、API 缺快照日期或配置不符 | 请为基线补一手出处与 API 调用日期，并核对公开配置文件的层数、帧率与词表大小与正文一致。 | [HB-06](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md#sec-4) |

### B.5.3 组三（`R-11`–`R-15`）：因果前瞻、帧移 `RTF` 与实时延迟口径

| 编号与核查项 | 一票否决红线（Veto Threshold） | 审稿人追问模板 | 锚点 |
|---|---|---|---|
| **`R-11` 因果与前瞻帧数** | 含未来前瞻或全句编码器却称“严格因果实时” | 请逐模块列出 $(C_{\mathrm{left}}, C_{\mathrm{chunk}}, C_{\mathrm{right}})$，按物理帧移核算理论延迟下限 $L_{\mathrm{alg}}$。 | [Ch 04](05_neural-bridge-continuous-encoders.md)、[Ch 22](41_streaming-serving-epd-cache-specdecode.md) |
| **`R-12` 帧移归一化 `RTF`** | 误除重叠窗长 $D_{\mathrm{win}}$ 掩盖 $\mathrm{RTF}_{\mathrm{hop}} \ge 1.0$ | 请按帧移 $D_{\mathrm{hop}}$ 给出精确 $\mathrm{RTF}_{\mathrm{hop}}$，并验证连续 10 分钟推流是否出现队列线性积压。 | [Ch 22](41_streaming-serving-epd-cache-specdecode.md) |
| **`R-13` 真实 `TTFA / V2V`** | 把 44 字节 WAV 头计作首音，或漏计采集与网络 | 请确认 `TTFA` 剔除文件头从首帧非静音 PCM 计起，并补客户端双声道同钟实测的 `V2V` 分布。 | [Ch 21](43_voice-agents-pda-speechrag-tco.md)、[Ch 22](41_streaming-serving-epd-cache-specdecode.md) |
| **`R-14` 多并发尾延迟** | 仅报 `C = 1` 均值称满足高并发 SLA，隐瞒长音频抖动 | 请在目标 GPU 报 `C = 1/8/32` 下的 `P50/P95/P99`、$\mathrm{Jitter}_{\mathrm{MAD}}$ 与零断音 `Goodput_SLO`。 | [Ch 22](41_streaming-serving-epd-cache-specdecode.md)、式 `(B-2)` |
| **`R-15` 双工打断抗回声** | 仅消声室双声道演示，无免提实测或打断留幻影 | 请补真实免提外放（报实测 $\mathrm{ERLE}$）与 `5%` 丢包下的 `Pause TOR`、`BC` 误断率及截断误差。 | [Ch 18](35_full-duplex-16step-asrc-aec3.md)、[Ch 21](43_voice-agents-pda-speechrag-tco.md) |

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim12_wer_cer_mer_diff.html?embed=1" data-sim-title="Sim-12 互动微仿真器：WER/CER/MER 归一化陷阱与幽灵错率对照台">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      微模拟器：Sim-12 WER / CER / MER 归一化陷阱与双边锁定对比台
      <span class="sim-embed-sub">联动 R-04 与崩溃类 ⑧-A，亲测单边清洗与标点反转导致的分数失真</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互微模拟器</button>
      <a class="btn-link" href="../assets/readme/lab/sim12_wer_cer_mer_diff.html">全屏打开</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

### B.5.4 组四（`R-16`–`R-20`）：四层开源许可、硬件微架构与训练披露

| 编号与核查项 | 一票否决红线（Veto Threshold） | 审稿人追问模板 | 锚点 |
|---|---|---|---|
| **`R-16` 四层许可与 Non-OSI** | 仅代码 MIT 而权重/框架含竞业条款却标“完全商用” | 请按代码、权重、数据与依赖四层分别列出确切许可证，并明标所有 Non-OSI 或附加商业限制。 | [HB-06](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md#sec-3) |
| **`R-17` 微架构与异构量化** | 跨代显卡或不同位宽混比，或声码器全 INT4 隐瞒退化 | 请写明精确 GPU SKU、量化精度与后端，并补声码器末层保护策略及四项声学量化退化探针。 | [Ch 22](41_streaming-serving-epd-cache-specdecode.md) |
| **`R-18` 参数与二进制显存** | MoE 仅报活跃参回避全显存，或混用 `GB` 虚降门槛 | 请分项列各子系统参数（总/活跃参），并按二进制 `GiB` 闭合式 `(B-3)` 长会话显存账。 | [Ch 12](18_omni-backbone-multicodebook-tmrope.md)、式 `(B-3)` |
| **`R-19` 防遗忘与打包隔离** | 仅报语音涨幅隐瞒纯文本大跌，或打包跨样本泄漏 | 请补微调前后同套纯文本基准分差与回放占比 $\rho_{\mathrm{txt}}$，并确认打包启用 `cu_seqlens` 与 TMRoPE 复位。 | [Ch 23](20_data-pipelines-scaling-omni-pretraining.md)、[Ch 24](21_multimodal-sft-antiforget-offline-pref.md) |
| **`R-20` 端侧热降频与续航** | 仅测前 `30 s` 冷启峰值称实时，隐瞒温控降频卡顿 | 请补移动端连续运行 15 分钟的稳态 $\mathrm{RTF}_{\mathrm{hop}}$、温度曲线及按式 `(B-8)` 实测功耗与续航。 | [Ch 22](41_streaming-serving-epd-cache-specdecode.md)、式 `(B-8)` |

### B.5.5 组五（`R-21`–`R-25`）：音频安全、假声防线与隐私法规合规

| 编号与核查项 | 一票否决红线（Veto Threshold） | 审稿人追问模板 | 锚点 |
|---|---|---|---|
| **`R-21` 音频越狱与护栏** | 仅用纯文本红队测安全，未测声学越狱或误伤正常音 | 请补音频直入越狱（对抗波、低语、切语种）成功率，及启正交转向后正常语音的效用损失。 | [Ch 16](31_mechanistic-interp-audiosae-sarsteer.md)、[Ch 27](32_audio-llm-safety-attacks-guardrails.md) |
| **`R-22` 局部鉴伪 `minDCF`** | 仅在已知声码器测整段 `EER`，无未知与局部篡改测 | 请补未见声码器与 PartialSpoof 跨领域 `EER`、`tIoU` 与 `minDCF`（注明先验 $\beta_{\mathrm{dcf}}$）。 | [Ch 28](33_deepfake-tfl-anonymization-watermarks.md) |
| **`R-23` 水印抗洗白鲁棒** | 仅测无损 WAV 提取，经 Opus 或 4 级 RVQ 即失效 | 请测 Opus `16 kbps`、电话 `8 kHz`、混响及编解码重合成后水印误码率，并报植入前后 CMOS。 | [Ch 28](33_deepfake-tfl-anonymization-watermarks.md) |
| **`R-24` 匿名化隐私效用** | 仅测无知情攻击者，或匿名化毁掉可懂度与情绪 | 请报半知情攻击者声纹 `EER`（趋近 `50%`），并同步列匿名化前后 WER、四声与情绪保真度。 | [Ch 28](33_deepfake-tfl-anonymization-watermarks.md) |
| **`R-25` 授权与全球 7 法规** | 零样本克隆无声纹授权校验或防冒名拦截 | 请说明声纹克隆的活体/授权核验、显隐双标识落地方式及面向 7 项音频法规的审计闭环。 | [Ch 28](33_deepfake-tfl-anonymization-watermarks.md) |

### B.5.6 组六（`R-26`–`R-30`）：防泄题、反文本捷径与统计显著性

| 编号与核查项 | 一票否决红线（Veto Threshold） | 审稿人追问模板 | 锚点 |
|---|---|---|---|
| **`R-26` AR-01 反失明** | 未过基础双门禁（`Ch 31 / G38`：$\Delta_{\mathrm{audio}} \ge 10\ \mathrm{pp}$ 且盲答 $\le 60\%$）或 `eval_bench.py` 严格发版门禁（$\Delta_{\mathrm{audio}} \ge 30\ \mathrm{pp}$）却称听觉突破 | 请补静音反事实准确率与声学净增益 $\Delta_{\mathrm{audio}}$，证明提升确实源于听觉而非文本先验。 | [Ch 31](49_eval-first-principles-metrics-derivations.md)、式 `(B-4)` |
| **`R-27` 去污染与互斥划分** | 同说话人跨训测切分，或后处理硬编码测试特判 | 请说明说话人与会话级互斥划分及去重阈值（LSH 与嵌入相似度），确认零泄漏与定向特判。 | [Ch 23](20_data-pipelines-scaling-omni-pretraining.md)、[Ch 31](49_eval-first-principles-metrics-derivations.md) |
| **`R-28` `<think>` 剥离与 `OSR`** | 未剥 `<think>` 模糊子串捞分，或踢坏例抬分母 | 请公开解析规则与格式失败占比，以全量为分母报 `<think>` 剥离后的联合通过率 `OSR`。 | [Ch 15](26_acoustic-reasoning-tools-long-memory.md)、[Ch 31](49_eval-first-principles-metrics-derivations.md) |
| **`R-29` 无偏 `FAD` 与去偏** | 少于 `100` 条直算朴素 FAD，或靠设备底噪刷分 | 请改用无偏 $\mathrm{FAD}_\infty$ 或子采样置信区间，并验证统一重采样重压缩后性能稳定。 | [Ch 31](49_eval-first-principles-metrics-derivations.md) |
| **`R-30` 显著性与 Elo 半宽** | `N=600`（半宽 `±27.8`）凭 `+16` 称登顶，漏校正 | 请按式 `(B-5)` 报双盲对局数与 95% Elo 置信区间，并补配对非参数显著性检验 $p$ 值。 | [Ch 31](49_eval-first-principles-metrics-derivations.md)、式 `(B-5)` |

---

<a id="sec-65-6"></a>

## B.6 配套跨章综合诊断题库与统一校验入口

本附录配套的全部 **12 道零 GPU 跨章综合诊断题（`E22-01`–`E22-12`）** 与 **8 张值班排障卡（`C01`–`C08`）** 由 [`cascade_triage.py`](../codes/chapters/appendix_b/core/cascade_triage.py) 驱动并接入 [`verify_appendix_b.py`](../codes/chapters/appendix_b/verify_appendix_b.py)。全书 38 册独立习题册与 16 道系统设计大题总入口见 [`exercises/README.md`](../exercises/README.md) 与 [`capstones.md`](../exercises/capstones.md#cap-01)，附录 B 配套复算与校验可直接通过下方命令运行。

```bash
.venv/bin/python scripts/omni_lab.py run appendix_b
.venv/bin/python scripts/omni_lab.py run C01,C05,C07 --trace
.venv/bin/python scripts/omni_lab.py check appendix_b
.venv/bin/python codes/recipes/eval_bench.py --mode dry-run --recipe all --arch sm_80 --dtype bf16
```
