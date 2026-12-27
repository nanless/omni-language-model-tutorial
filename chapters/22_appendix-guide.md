# 附录 B · 选路卡与六级全链路排障树

🌐 **简体中文** ｜ [English](../chapters_en/22_appendix-guide.md)

本附录是一张放在案头的**选路与排障口袋卡**：开工前用 1 分钟沿 §22.1 的 3 条 Guided Track 挑出最短学习路线，线上告警爆发后用 1 分钟沿 §22.3 的六级全链路排障树锁定问题究竟出在声学采集、编解码、主干、对齐、状态机还是推理服务；领域编年史、顶会榜单与文献生态已统一迁入交互式 [全景生态看板（ecosystem.html）](../site/ecosystem.html#tab-wizard)（§22.2）。

> **零 GPU 排障引擎与解耦 CLI 入口**：本附录六级归因规则与 12 道跨章诊断题由纯 NumPy 核 [`cascade_triage.py`](../codes/chapters/appendix_b/core/cascade_triage.py) 实现，已通过 [`verify_appendix_b.py`](../codes/chapters/appendix_b/verify_appendix_b.py) 解耦为 **12 道正文诊断题（`--exercise E22-01..E22-12`）** 与 **8 张值班排障卡（`--triage-card C01..C08`）**，并全部接入统一命令行入口 [`scripts/omni_lab.py`](../scripts/omni_lab.py)。

### 本章要点快速索引（要点 → 公式 / 配图 / 实验）

| 本章要点 | 对应公式 | 对应配图 / 实验室 | 对应实验 / 练习 |
|---|---|---|---|
| 三条 Guided Track 选路卡、`omni-lab` 命令与晋级自测（[§22.1](#sec-22-1)） | — | Lab 5 | `omni_lab.py doctor / toy / check` |
| 全景生态、会议基准与文献迁移入口（[§22.2](#sec-22-2)） | — | [全景生态看板](../site/ecosystem.html#tab-sota) | [HB-06](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md#sec-0) |
| 第一分钟快查卡与六级排障树（症状→根因→探针→修复，[§22.3](#sec-22-3)） | 式 (22-1) ～ 式 (22-8) | 图 141、图 84、Lab 4 | `--triage-card C01..C08` |
| 12 道跨章诊断题独立习题册入口（[§22.4](#sec-22-4)） | 式 (22-1) ～ 式 (22-8) | 图 84 | [`E22-01`](../exercises/ex22_appendix-guide.md#e22-01) ～ [`E22-12`](../exercises/ex22_appendix-guide.md#e22-12) |

---

<a name="sec-22-1"></a>

## 22.1 三条 Guided Track 极速选路卡与统一命令入口

全书 26 篇主文档的逐周细表维护于 [全书导读](00_overview.md) 第 3 节与 [`docs/learning-path.md`](../docs/learning-path.md)。下表按读者目标浓缩为 **3 条 Guided Track 选路卡**，帮你在 1 分钟内确定必读章节与可跳过模块：

| Guided Track | 适用读者 | 核心必读路径与配套动手 | 首遍可跳过 | 预计周期与产出 |
|---|---|---|---|---|
| **Track 1 · 14 天入门主线（`Omni-Mini`）** | 零基础跨行、本科生、产品/架构速览 | [导读](00_overview.md#omni-mini-14d) → [00a 前哨](00a_quickstart.md) → [Ch 0–3](00_math-foundations.md)（信号与编解码）→ [Ch 6](06_multistream-omni-architectures.md)（多流主干）→ [Ch 9](09_full-duplex-dialogue.md)（全双工）→ [Ch 15](15_evaluation-benchmarks-selection.md)（评测红线）；每天配 1 个 `omni-lab toy` 微玩具 | 全部 `[★★]` 进阶节、折叠证明卡、Ch 17–20 与附录 C | `14 天` 跑通 14 套可听崩塌实验，独立读懂全模态系统图纸 |
| **Track 2 · 工程与 Voice Agent 实战轨** | 后端/全栈、实时音视频、纯文本 NLP 转语音、嵌入式工程师 | `00a` → 补 [Ch 0](00_math-foundations.md) 声学段（混叠/dB/STFT）→ [Ch 1](01_problem-definition.md) → [Ch 3](03_neural-codecs-tokenizers.md)（OLA/码率）→ [Ch 9–10](09_full-duplex-dialogue.md)（双工/AEC/成本）→ [Ch 14](14_streaming-serving-edge.md)（Serving/量化）→ 本附录 [§22.3](#sec-22-3) 排障树 → [`workshops/01..04/`](../workshops/README.md) 与 [HB-07](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md#ws-01) | 离散扩散与 RL 完整数学证明；大规模语料抓取细节 | `1～3 周` 落地亚 400 ms WebRTC Voice Agent、异构量化与线上值班排障 |
| **Track 3 · 算法研究与前沿深研轨** | 研一/博士生、语音与全模态算法研究员 | 全书主线 [Ch 0–16](00_math-foundations.md)（含 [Ch 11–13](11_data-engineering-and-multimodal-pretraining.md) 数据、SFT 与音频 RL）→ 前沿专题 [Ch 17–20](17_continuous-and-diffusion-audio-lm.md)（离散扩散、空间阵列、具身、临床科学声学）→ [附录 C](23_appendix-advanced-math.md) 关卡 3 证明库 → [HB-01～HB-06](../codes/chapters/ch00/research/README.md) | 首遍可按研究方向在 Ch 17–20 任选主攻专题 | `6～12 周` 完成从理论证明到多卡 `ms-swift` / `verl-omni` 复现闭环 |

> **纯文本 NLP 转语音必防四条思维陷阱**：① **归一化幻影**：不同 ASR 文本归一化脚本可造出大幅幽灵 WER 波动，且干净 WER 遮蔽声调与情感崩塌（见 `E21-15` 与 Ch 15）；② **窗长虚报实时率**：流式 $\mathrm{RTF}$ 必须按新增帧移 $D_{\mathrm{hop}}$ 而非重叠窗长 $D_{\mathrm{win}}$ 归一化（见 `E21-08`）；③ **音频速率鸿沟**：`50 Hz` 对话 15 分钟单路 KV 即达 `5.49 GiB`（见 `E22-06`）；④ **语音税与遗忘**：音频微调不混入 `15%～50%` 纯文本回放或解耦主干，纯文本推理会明显滑坡（见 Ch 11–12）。

<a name="sec-22-1-1"></a>

### 22.1.1 统一语义命令入口 `scripts/omni_lab.py`

无论底层兼容代码包编号如何映射，日常学习、听觉对比、学生填空与排障统一通过 `scripts/omni_lab.py`（装包后简称 `omni-lab`）直达：

```bash
.venv/bin/python scripts/omni_lab.py doctor               # 10 秒体检 Python/NumPy、母源 WAV 与 14 套微玩具
.venv/bin/python scripts/omni_lab.py toy 02               # 运行单文件可听崩塌微玩具（01..14，支持 --in WAV / --student）
.venv/bin/python scripts/omni_lab.py check --progress     # 核验学生 TODO 填空进度（或 check E22-09 / ch14）
.venv/bin/python scripts/omni_lab.py workshop smoke       # 零 GPU 运行 workshops/01..04 全部 20 项冒烟测试
.venv/bin/python scripts/omni_lab.py run C01 --trace      # 直跑值班排障卡 C01..C08（或 run E22-09 --trace）
.venv/bin/python scripts/omni_lab.py audio ch09 --lang zh # 查看指定章节盲听导览（labs 列出 17 枚浏览器工具：6 综合 + 11 微仿真器）
```

<a name="sec-22-1-2"></a>

### 22.1.2 六条关卡晋级口头自测

进入下一阶段前，合上教材口述以下六题再展开核对：

1. **关卡 1A→1B**：16 kHz 采样为何把 10 kHz 折返为 6 kHz？`float16` softmax 为何须减最大值？
2. **关卡 1B→2a**：手算 32 层、8 KV 头、头维 128、FP16 单 token KV 占 `128 KiB`；纯文本 3D TMRoPE 为何退化为 1D RoPE？
3. **关卡 2a→2b**：偶数级 FSQ `[4,4,4,4]` 漏预平移为何丢 `68.36%` 词表？Mimi 为何分裂语义与声学码本？
4. **关卡 2b→主线**：区分 3 帧 CTC 折叠 `a ∅ a` 与 `a a`，并手算 OT-CFM 在 $w_{\mathrm{cfg}}=1$ 与 $2$ 的外推落点。
5. **Part II→Part III**：单指标 WER 为何诱发机械拖腔？全双工五态机为何须增设 `WAIT` 与 `DUAL`？
6. **Part III→实战**：为何 H100 单路解码算力利用率 `< 0.5%`？为何 6-bit 量化令翻译持平却使情感大跌？

<details>
<summary>六条口头自测参考答案（点击展开）</summary>

1. 16 kHz 奈奎斯特上限 8 kHz，10 kHz 折返至 $|10-16|=6\ \mathrm{kHz}$；`float16` 上限 $65{,}504$（$\ln 65504\approx 11.09$），减最大值防上溢（`E21-01`）。
2. K/V 两份张量、FP16 每元素 2 B，单 token 占 $2\times 32\times 8\times 128\times 2 = 128\ \mathrm{KiB}$；纯文本 $(t,t,t)$ 同步递增，退化为 1D RoPE。
3. $L=4$ 半宽 $1.5$，直接取整仅覆盖 3 档，死码率 $1-(3/4)^4=68.36\%$（`E21-04`）；Split-RVQ 隔离梯度，防声学重建挤占语义。
4. CTC 先去重再删 $\varnothing$，故 `a ∅ a` 得 `"aa"`、`a a` 得 `"a"`（`E21-11`）；$w_{\mathrm{cfg}}=2$ 沿条件差向量额外外推一倍。
5. 单指标 WER 诱发古德哈特捷径压平韵律（`E22-08`）；`WAIT` 缓冲思考停顿、`DUAL` 滤除短回馈防误抢话。
6. 单路解码搬全量权重仅算 1 token，算术强度 $<1\ \mathrm{FLOP/B}\ll 295\ \mathrm{FLOP/B}$；低比特噪声破坏高频韵律微差，制造词义盲点（红线 4）。

</details>

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab05_grpo_diffro_alignment.html?embed=1" data-sim-title="Lab 5 互动微模拟器：GRPO/GSPO 路由方差、DiffRO 温度与 WER 韵律对齐">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      微模拟器：Lab 5 GRPO/GSPO 零方差坍塌与单指标 WER 刷分实验
      <span class="sim-embed-sub">直观体验第 13 章与排障卡 C04 中的题库难度偏斜坍塌率与单指标 reward hacking 剪刀差</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互微模拟器</button>
      <a class="btn-link" href="../assets/readme/lab/lab05_grpo_diffro_alignment.html">全屏打开</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

---

<a name="sec-22-2"></a>

## 22.2 领域全景生态、基准与精读文献单源入口

> **单源迁移说明**：原静态的 2020–2026 技术演进编年史、顶会期刊表、评测生态表与 37 篇长文献清单已统一迁移至由 [`reports/snapshots/2026-12.json`](../reports/snapshots/2026-12.json) 与 [`SOURCES.lock.json`](../codes/chapters/ch00/SOURCES.lock.json) 自动渲染的互动页面，避免随版本演进在附录中产生陈旧副本：
>
> - **交互式模型、基准、许可与三轨成本筛选**：直达 **[全景生态看板（ecosystem.html）](../site/ecosystem.html#tab-wizard)**；
> - **商用许可红绿灯与 `L01`–`L29` 四层审计总账**：直达 **[手册 06（HB-06）](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md#sec-3-3)** 与 [第 15 章 §15.5](15_evaluation-benchmarks-selection.md#sec-15-5)；
> - **入门精读 5 篇最小起点**：`HuBERT`（`2106.07447`）、`FSQ`（`2309.15505`）、`Mimi/Moshi`（`2410.00037`）、`Qwen2.5-Omni`（`2503.20215`）与 `Gander`（`2609.08977`）；其余 831 篇全书活跃题录归档于 [`reports/reference_titles.json`](../reports/reference_titles.json)。

---

<a name="sec-22-3"></a>

## 22.3 六级全链路语音与全模态系统排障树（Symptom → Root Cause → Probe → Fix）

语音系统是严格的因果物理管道：**上游第一层（回声参考断连、蓝牙窄带截断）注入的物理失真，必然沿管线向后伪装成“VAD 误打断”“ASR 漏字”“情感掉分”或“大模型答非所问”**。线上告警爆发时，先按下方快查卡在 60 秒内抓取原始探针数据，再沿**图 141** 自左向右逐级定界。

#### 第一分钟本机 1 行命令抓现象快查卡

| 线上突发异常现象 | 优先层 | 第一分钟本机 1 行命令（直接复现探针与阈值口径） | 红线判定阈值 |
|---|---|---|---|
| 刚开口 200 ms 自打断，或蓝牙/电话擦音全糊 | **L1** | `.venv/bin/python scripts/omni_lab.py run C01 --trace`（网关录音另用 `ffprobe -show_streams call.wav` 查采样率） | $\mathrm{ERLE}<10\ \mathrm{dB}$ 或有效带宽 $\le 4\ \mathrm{kHz}$ |
| 汉语四声平直串义，或流式播放规律“咔哒”爆音 | **L2** | `.venv/bin/python scripts/omni_lab.py run C02 --trace`（配合 `omni_lab.py toy 02` / `toy 03` 盲听） | $f_0\ \mathrm{RMSE}>80\ \mathrm{cents}$ 或 $\mathrm{Click}_{\mathrm{dB}}>-30\ \mathrm{dB}$ |
| 音视频对话 3 秒后口型漂移，或长通话 15 分钟错乱 | **L3** | `.venv/bin/python scripts/omni_lab.py run C03 --trace` | 偏移越出 EBU R37 `[-60,+40] ms` 或 RoPE 滞后错位 |
| 长 CoT 越想越错、GRPO 零收益，或 TTS 机械念经 | **L4** | `.venv/bin/python scripts/omni_lab.py run C04 --trace` | 零方差 $>35\%$、$\alpha_{\mathrm{aud}}<15\%$ 或 WER 降而 MOS 崩 |
| 打断后复读未播旧话、旧工具串台或冷场超 1.3 s | **L5** | `.venv/bin/python scripts/omni_lab.py run C05,C06 --trace` | $\rho_{\mathrm{phantom}}>15\%$、旧代际泄漏 $>0$ 或 $p95>800\ \mathrm{ms}$ |
| 离线 RTF 达标却积压、量化情感暴跌或账单翻 5 倍 | **L6** | `.venv/bin/python scripts/omni_lab.py run C07,C08 --trace` | $\mathrm{RTF}_{\mathrm{hop}}\ge 1.0$、SER 跌 $>3\ \mathrm{pp}$ 或缓存命中 $<40\%$ |

![图141 六级全链路语音与全模态智能体排障归因拓扑树](../figures/fig141_concept_six_layer_triage_map.png)

**三步读图 141（Z 型六级排障流程图）**：先沿物理信号链自左向右逐级执行探针隔离，每级底部菱形 **`探针正常?`** 走绿箭 `通过` 才进下一级，走红箭 `异常` 立刻靶向修复；再按 Z 型走通上排 `L1 采集与回声 → L2 前端与编解码 → L3 主干与 TMRoPE` 与下排 `L4 遗忘与 RL 对齐 → L5 全双工与状态机 → L6 服务与量化`；图 141、图 84(a)、[`cascade_triage.py`](../codes/chapters/appendix_b/core/cascade_triage.py) 与 §22.3.2 详表共享完全一致的 `L1–L6` 层级命名。

<a name="sec-22-3-1"></a>

### 22.3.1 排障归因核心定量判据方程（同步 Ch 18/19 符号口径）

以下八条判据构成自动化值班引擎 [`cascade_triage.py`](../codes/chapters/appendix_b/core/cascade_triage.py) 的数学门槛：

**（1）Layer 1 回声自激判据与高频擦音截断比**（同步 Ch 10 §10.3.3 与 Ch 18 §18.1）：

$$P_{\mathrm{echo}} = P_{\mathrm{ref}}\,10^{-\mathrm{ERLE}_{\mathrm{dB}}/10} \ge \theta_{\mathrm{vad}}, \qquad \eta_{\mathrm{fric}}(f_c) = \frac{\sum_{f_k \in [f_1, f_2],\, f_k \le f_c} |X[k]|^2}{\sum_{f_k \in [f_1, f_2]} |X[k]|^2} \tag{22-1}$$

式中：$P_{\mathrm{ref}}$ 为扬声器参考功率，$\mathrm{ERLE}_{\mathrm{dB}}$ 为回声损耗增强，$\theta_{\mathrm{vad}}$ 为 VAD 门限，$[f_1,f_2]=[4.0,7.5]\ \mathrm{kHz}$ 为清擦音频带，$f_c$ 为链路截止频率，$|X[k]|^2$ 为频点功率谱（AEC 旁路 `3 dB` 时 $P_{\mathrm{echo}}=0.5012$ 超门限 `10×` 触发自打断；PSTN $f_c=3.4\ \mathrm{kHz}$ 令 $\eta_{\mathrm{fric}}=0$）。

**（2）Layer 2 声调基频音分误差与流式块边界爆音分贝**：

$$\mathrm{RMSE}_{\mathrm{cents}} = \sqrt{\frac{1}{N}\sum_{t=1}^{N}\left(1200\log_2\frac{\hat{f}_0[t]}{f_0[t]}\right)^2}, \qquad \mathrm{Click}_{\mathrm{dB}} = 20\log_{10}\!\big\lvert y[M] - y[M-1]\big\rvert \tag{22-2}$$

式中：$f_0[t],\hat{f}_0[t]$ 为第 $t$ 帧真实与重构基频（$\mathrm{Hz}$），$N$ 为有效浊音帧数，$y[M],y[M-1]$ 为块拼接交界相邻采样（相位反转台阶 `1.70` 达 `+4.61 dB`，10 ms 互补 Hann OLA 压至 `-54.04 dB`）。

**（3）Layer 3 3D TMRoPE 整数截断漂移与全书音画同步口径**（同步 Ch 8 式 `8-7` 与 Ch 19 式 `19-4`）：

$$\Delta t_{\mathrm{skew}}(k) = \big\lvert k\cdot 500 - k\cdot \lfloor 500 / 40 \rfloor \cdot 40 \big\rvert = 20\,k\ \mathrm{ms} \tag{22-3}$$

式中：$k\in\mathbb{Z}_{\ge 0}$ 为 2 fps 视频帧序，$40\ \mathrm{ms}$ 为 3D TMRoPE 物理时钟格宽（5 s 第 9 帧累计漂移 `180 ms`，为 EBU R37 窗宽 `60 ms` 的 3 倍）。全书统一采用音频提前量口径 $\Delta_{\mathrm{AV}}=\Delta_{\mathrm{sync}}=t_{\mathrm{vid}}-t_{\mathrm{aud}}$（ITU-R BT.1359 `[-125,+45] ms`、EBU R37 `[-60,+40] ms`），互相关滞后 $\tau_{\mathrm{lag}}=-\Delta_{\mathrm{AV}}$。

**（4）Layer 4 GRPO 零方差坍塌率与声学思维链注意力稀释**：

$$P_{\mathrm{collapse}}(p, G) = p^G + (1 - p)^G, \qquad \alpha_{\mathrm{aud}}(L_{\mathrm{cot}}) = \frac{N_{\mathrm{aud}}}{N_{\mathrm{aud}} + L_{\mathrm{cot}}} \tag{22-4}$$

式中：$p$ 为单次采样通过率，$G$ 为组采样数，$N_{\mathrm{aud}}$ 为音频 token 数，$L_{\mathrm{cot}}$ 为思维链长度，$\alpha_{\mathrm{aud}}$ 为等权基准占比（$G=8,p=0.95$ 坍塌率达 `66.34%`；$N_{\mathrm{aud}}=100,L_{\mathrm{cot}}=900$ 时 $\alpha_{\mathrm{aud}}$ 跌至 `10.00%`）。

**（5）Layer 5 快于实时合成幻影占比与代际围栏判定**：

$$\begin{aligned}
\rho_{\mathrm{phantom}} &= \frac{t_{\mathrm{barge}} / \mathrm{RTF}_{\mathrm{tts}} - t_{\mathrm{barge}}}{t_{\mathrm{barge}} / \mathrm{RTF}_{\mathrm{tts}}} = 1 - \mathrm{RTF}_{\mathrm{tts}}, \\
\mathrm{Accept}(e) &\iff \bigl(\sigma_j \neq \mathrm{cancelled}\bigr) \land \Bigl(\bigl(b_{\mathrm{fork}} = 1\bigr) \lor \bigl(r = g_j\bigr)\Bigr)
\end{aligned} \tag{22-5}$$

式中：$\mathrm{RTF}_{\mathrm{tts}}<1$ 为流式 TTS 实时率，$t_{\mathrm{barge}}$ 为打断时刻；事件 $e=(j,r,b_{\mathrm{fork}})$ 中 $\sigma_j$ 为任务状态，$b_{\mathrm{fork}}=1$ 表只读旁路，$r,g_j$ 为回调与账本代际（$\mathrm{RTF}_{\mathrm{tts}}=0.15$ 时未播幻影高达 `85%`）。

**（6）Layer 5 串联多阶段 V2V 方差分解**（独立串行总时延 $L_{\mathrm{V2V}}=\sum_{m=1}^{M_{\mathrm{hop}}} L_m$ 须先相加再取分位数）：

$$\operatorname{Var}(L_{\mathrm{V2V}}) = \sum_{m=1}^{M_{\mathrm{hop}}}\operatorname{Var}(L_m), \qquad s_m^{\mathrm{var}} = \frac{\operatorname{Var}(L_m)}{\operatorname{Var}(L_{\mathrm{V2V}})} \tag{22-6}$$

式中：$L_m$ 为第 $m$ 阶段随机耗时，$M_{\mathrm{hop}}$ 为串联跳数（级联取 `5`），$s_m^{\mathrm{var}}$ 为第 $m$ 阶段方差占比（`E22-10` 级联 $p95=1{,}297.0\ \mathrm{ms}$ 中 LLM 占 `46.9%`、VAD 占 `35.6%`，合计 `82.5%`）。

**（7）Layer 6 多轮前缀缓存失效的 $O(K^2)$ 二次方计费律**：

$$\begin{aligned}
C_{\mathrm{miss}} &= \frac{K(K+1)}{2}\,\Delta N\, p_{\mathrm{in}} + K\, N_{\mathrm{out}}\, p_{\mathrm{out}}, \\
C_{\mathrm{hit}} &= K\,\Delta N\, p_{\mathrm{in}} + \frac{K(K-1)}{2}\,\Delta N\, p_{\mathrm{cache}} + K\, N_{\mathrm{out}}\, p_{\mathrm{out}}
\end{aligned} \tag{22-7}$$

式中：$K$ 为对话轮数，$\Delta N,N_{\mathrm{out}}$ 为每轮新增输入与输出 token 数，$p_{\mathrm{in}},p_{\mathrm{cache}},p_{\mathrm{out}}$ 为新输入、缓存命中与输出单价（20 轮缓存失效可令单分钟成本放大 `5.89×`）。

**（8）Layer 6 商业 API 与自建 GPU 集群月度盈亏平衡通话量**：

$$M^* = \frac{F_{\mathrm{mo}}}{c_{\mathrm{api}} - c_{\mathrm{self}}}\quad (\mathrm{min/month}) \tag{22-8}$$

式中：$F_{\mathrm{mo}}$ 为月固定集群折旧与人力支出，$c_{\mathrm{api}},c_{\mathrm{self}}$ 为商业 API 与自建单分钟边际成本（例：$18{,}000/(0.045-0.005)=450{,}000\ \mathrm{min/month}$）。

![图84 六级语音智能体故障归因延迟预算与方差分解对比](../figures/fig84_appb_fault_triage_latency_budget.png)

**三步读图 84**：先用左图 `(a)` 六级热力图定界（“自我打断回声”在 `L1` 置信度 `0.95` 高于 `L5` 的 `0.75`，须先排上游回声再调状态机）；再看右图 `(b)` 锈红级联柱（`82.5%` 总方差集中在 LLM 首字与静音 VAD）；最后破除青绿柱 `72.8%` 视觉误解——全双工将 $p95$ 压至 `363.3 ms` 后总方差收缩逾一个数量级，绝对值不变的网络抖动才显露为残余主项。

| 全书 V2V 基准工况 | 对应章节与实验 | 代表延迟数值 | 建模假设与工程适用场景 |
|---|---|---|---|
| **工况一：五段教学粗算** | [入门前哨](00a_quickstart.md)、[第 1 章](01_problem-definition.md) | 级联 `1,150 ms` vs. 全双工 `320 ms` | 无阶段重叠静态加和，建立代差直觉 |
| **工况二：八跳串行模拟** | [第 10 章](10_voice-agent-engineering.md) `E10-01/02` | 各段中位数和 `785.0 ms` | 6,000 次仿真端到端 `p50=802.8 ms`、`p95=927.6 ms` |
| **工况三：重尾抖动排障** | 本附录 `E22-10`、`cascade_triage.py` | 级联 `p50/p95 = 1025.7/1297.0 ms`；全双工 `322.8/363.3 ms` | 对数正态重尾（级联各段中位数和 `1001.8 ms`） |

<a name="sec-22-3-2"></a>

### 22.3.2 六级全链路语音与全模态排障总表（24 类高频线上故障）

#### Layer 1：声学环境、客户端采集、回声消除与传输带宽

| 线上可观测现象 | 真实根因 | 最小成本定位探针 | 工程修复动作 |
|---|---|---|---|
| 浏览器端开口 200 ms 即频繁自我打断 | Chromium Bug 687574：WebAudio 直连 `destination` 绕过浏览器 AEC | 双声道算 $\mathrm{ERLE}_{\mathrm{dB}}$（正常 `> 20 dB`，旁路 `< 5 dB`） | 经 `MediaStreamAudioDestinationNode` 绑定至 DOM `<audio>` 恢复 AEC |
| 戴蓝牙耳机后识别骤降，/s, f, sh/ 擦音消失 | 双向麦触发蓝牙 HFP/SCO，降至 8 kHz CVSD 或 16 kHz mSBC 并增 150 ms 延迟 | 查 `AudioTrackSettings` 采样率与 3.4 kHz 以上能量 | 提示切机身麦 + A2DP，或针对 8 kHz 窄带微调 |
| PSTN 电话接入后数字、人名与情绪显著变差 | G.711 带限 $300\sim 3400\ \mathrm{Hz}$，擦音与泛音全截断 | 算 4～7.5 kHz 保留比 $\eta_{\mathrm{fric}}$（PSTN 为 `0.0`） | 混入 8 kHz 电话带通与 $\mu$-law 增强；启用热词与确认回合 |
| iOS Safari 主线程卡顿致噼啪掉帧 | 沿用主线程 `ScriptProcessorNode` 或未启 `voiceChat` | 测采集回调抖动（`> 30 ms`）与欠载计数 | 迁至 `AudioWorklet` + 无锁环形缓冲；iOS 启 `AVAudioSession` 通话模式 |

#### Layer 2：听觉前端、神经编解码器与流式声码器

| 线上可观测现象 | 真实根因 | 最小成本定位探针 | 工程修复动作 |
|---|---|---|---|
| 换预训练编码器后干净识别与分类集体暴跌 | HTK 与 Slaney 标度混用，或静音下限 $\varepsilon$ 过小拉偏 CMVN | 跑 `E21-02/03` 比对特征 MAE 与低频 $F_1$ 峰位 | 按上游权重锁死梅尔标度、面积归一化与 `max(E, 1e-5)` 钳位 |
| 普通话清晰但声调平直、四声串义 | 超低码率单码本语义 Tokenizer 抹平基频 $f_0$ 轨迹 | 用四声探针测 $\mathrm{RMSE}_{\mathrm{cents}}$（坍塌 `> 200 cents`） | 增加声学 RVQ 深度、改用 Split-RVQ 或显式声调条件（Ch 3 §3.3.4） |
| 流式播放每 80 ms 出现规律“咔哒”爆音 | 声码器无状态分块推理后直接拼接波形，边界相位突变 | 检块边界一阶差分 $\mathrm{Click}_{\mathrm{dB}}$（无缓存可达 `> 0 dB`） | 因果卷积维护跨块环形状态缓存，并加 10～20 ms 互补 Hann 窗 OLA |
| 编解码器训练音质停滞、带高频金属杂音 | VQ 死码率 `> 60%`、偶数 FSQ 漏预平移，或转置核宽非步幅整数倍 | 查活跃码本率（`E21-04`）与高频周期尖峰 | 启用 EMA 死码重置 / 预平移 FSQ；上采样核宽设为步幅整数倍 |

#### Layer 3：全模态语言模型主干、多流调度、KV 缓存与 TMRoPE

| 线上可观测现象 | 真实根因 | 最小成本定位探针 | 工程修复动作 |
|---|---|---|---|
| 音视频对话超 3 秒口型与画面描述越走越偏 | 3D TMRoPE 时钟向下取整累积漂移（2 fps 截断 12 格而非 12.5 格） | 校验 5 s+ 流偏移 $\Delta t_{\mathrm{skew}}$ 是否越出 `[-60,+40] ms` | 按共享挂钟精确 `round(t_ms / 40)` 并端到端校验时间戳 |
| 长通话 10～15 分钟响应骤慢、错乱或 OOM | 50 Hz 双流 KV 膨胀（15 min 超 `5 GiB`），或滑窗淘汰漏做后缀 RoPE 平移 | 核 KV 字节占用与淘汰前后滞后点积不变性（`E22-06`） | 选 12.5 Hz 帧率 + FP8 KV；滑窗淘汰同步执行后缀 RoPE 平移 |
| 拼接 Mimi 与自定义多流 LM 后输出白噪 | `(B, Q, T)` 与 `(B, T, Q)` 错用 `reshape` 绞碎，或延迟偏移未对齐 | 单帧正弦码本环回（`E21-05`）查解码 SNR | 全局强制 `np.swapaxes(codes, 1, 2)` 并断言码本与步长维 |
| 端侧加载 32k 长音频后长程回忆失灵 | RoPE 基数沿用旧默认 $10^4$ 而非 $10^6$，或 GQA 错用 `tile` | 跑 `E21-13` 长滞后点积与 `E21-14` GQA 单测 | 从配置文件锁死 `rope_theta`，改用 `repeat` 展开键值头 |

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab04_duplex_latency_bargein.html?embed=1" data-sim-title="Lab 4 互动微模拟器：五阶段级联 vs. 原生全双工 V2V 尾延迟与打断回滚">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      微模拟器：Lab 4 五阶段 V2V 尾延迟分解与全双工打断回滚实验室
      <span class="sim-embed-sub">联动排障卡 C05/C06，实时对比级联与全双工 p95 分布、调整 TTS RTF 观察幻影上下文占比与代际围栏拦截</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互微模拟器</button>
      <a class="btn-link" href="../assets/readme/lab/lab04_duplex_latency_bargein.html">全屏打开</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

#### Layer 4：预训练遗忘、音频对齐、强化学习与幻觉病理

| 线上可观测现象 | 真实根因 | 最小成本定位探针 | 工程修复动作 |
|---|---|---|---|
| 听写准确但语音问同等难度数学题掉分严重 | 持续预训练缺纯文本回放致遗忘与“语音税”错位 | 同题对比纯文本 vs. 语音准确率落差 | 混入 `~50%` 纯文本回放、MoLoRA 冻结文本路径或 Thinker–Talker 解耦 |
| 开启长思维链后思考越长 MMAU/MMAR 掉分 | Audio-CoT 倒置扩展：陷入纯文本推理，音频注意力被稀释 | 测不同 CoT 长度下 $\alpha_{\mathrm{aud}}$ 与因果修补效应（Ch 7） | 限制思考预算，采用模态锚定推理蒸馏（MGRD）筛选真声学链 |
| 在线音频 GRPO 数千步无收益，稀疏 MoE 发散 | 难度极端偏斜致二元零方差坍塌，或 MoE 路由抖动撑爆比率 | 监控零方差组比例、token 比率尖峰与裁剪比例 | 过滤保留 $0.15 < p < 0.85$ 与连续奖励；MoE 改用序列级 GSPO |
| TTS RL 后离线 WER 大降，但听测像机械念经 | 单一 WER reward hacking：放慢吐字、压平语调迎合冻结 ASR | 并排绘 WER 与盲听 MOS / 情感剪刀差（`E22-08`） | 加入韵律、说话人与情感复合奖励，收紧相对 $\pi_{\mathrm{ref}}$ 的 KL 锚定 |

#### Layer 5：全双工状态机、打断回滚、异步工具与实时传输

| 线上可观测现象 | 真实根因 | 最小成本定位探针 | 工程修复动作 |
|---|---|---|---|
| 停顿 300 ms 就被抢话；或附和“嗯、好”令助手戛然而止 | 纯能量二态 VAD 缺 `WAIT` 缓冲态与 `DUAL` 回馈观察态 | 统计 `Pause TOR` 与 `BC False Interruption Rate` | 升级五态全双工 FSM + 语义 EOT（`Smart-Turn`）与连续 $K_{\mathrm{int}}\ge 2$ 帧门控 |
| 打断后模型坚称已念完第三点，与用户听到不符 | 快于实时 TTS（`RTF=0.15`）留下 `85%` 未播幻影文本在上下文 | 比对服务端历史与客户端实播结束戳，算 $\rho_{\mathrm{phantom}}$ | 打断瞬间按客户端实播毫秒执行 `conversation.item.truncate` 并清播队 |
| 改口“周三直飞”后 3 秒，助手突报废弃的周二旧方案 | 异步慢速工具回调缺代际围栏，迟到响应污染对话流 | 核对回调代际号与当前任务最新修改代际 | 引入 `TaskLedger` 代际围栏：改口递增 $g_j\leftarrow g_j+1$，静默拦截 $r\ne g_j$ |
| 单项指标都很快，但每聊几句就冷场超 1.3 秒 | 五阶段串联右偏长尾放大 $p95/p99$，且丢包未启 PLC 致重试 | 双声道 OTel 追踪，按式 `(22-6)` 拆解五阶段方差份额 | 直击方差前二（LLM 断句与 VAD 等待），改语义 EOT 或原生全双工 |

#### Layer 6：流式 Serving、异构量化、端侧部署与成本经济学

| 线上可观测现象 | 真实根因 | 最小成本定位探针 | 工程修复动作 |
|---|---|---|---|
| 离线 `RTF=0.31`，接持续流却不断累积超时 | 误除重叠窗长而非帧移（`E21-08`），或单路解码卡死 HBM 带宽墙 | 按帧移重算 $\mathrm{RTF}_{\mathrm{hop}}$，查 HBM 利用率与 CUDA Graph | Thinker–Talker 解耦、SM 空间切分、CUDA Graph、FP8 与 12.5 Hz 编解码 |
| 量化至 6/4-bit 后翻译持平但情感大跌、带金属杂音 | 触犯异构量化铁律：LLM 词义盲点（6-bit `-3.71 pp`），声码器 INT4 悬崖 | 跑情感与 4～7 kHz 擦音探针（红线 4），核海森敏感度 | LLM 用 FP8/INT8、编码器保 FP16/W4A8、声码器末两层锁 FP16/FP32 |
| 长通话商业 Realtime API 账单贵出 5～6 倍 | 每轮动态插时间戳或变化工具表，击穿前缀缓存触发 $O(K^2)$ 计费 | 审计 `cached_tokens` 命中率与每轮输入增长曲线 | 冻结静态系统提示前缀、动态状态移队尾、启窗口压缩或算盈亏点 |
| 自建多台 H100 集群半年后核算反而更贵 | 忽略固定集群折旧与全职 MLOps 人力，月通话量低于 $M^*$ | 按式 `(22-8)` 算盈亏平衡：典型 `34.7万～111.9万 min/mo`（`h_ha_0` 下界 `27.8万～107.1万`） | 低中流量用缓存友好的商业 API；跨越 $M^*$ 后迁移至解耦 `vLLM-Omni / VoxServe` |

<a name="sec-22-3-3"></a>

### 22.3.3 线上值班四步急救协议与上游优先裁决门槛

面对同时弹出的多条关联红灯，遵循**`L1` 物理层硬抢占 `L2–L6`**、`L1` 正常时 `L2–L6` 按归一化严重度降序裁决的四步协议：

1. **锁 L1**：边缘网关抓 30 s 双声道原始录音算 $\mathrm{ERLE}_{\mathrm{dB}}$ 与截止频率；凡 $\mathrm{ERLE}<10\ \mathrm{dB}$ 或带宽 $\le 4\ \mathrm{kHz}$，暂停下游调参先修物理链路。
2. **锁 L2–L3**：跳过 LLM 做最小环回探针，核查梅尔 MAE、四声 $\mathrm{RMSE}_{\mathrm{cents}}$、$\mathrm{Click}_{\mathrm{dB}}$、轴序 SNR 与 RoPE 平移误差。
3. **锁 L4–L5**：查单通 OTel 瀑布图按式 `(22-6)` 拆方差，核对客户端实播截断位点（$\rho_{\mathrm{phantom}}$）与工具代际 $r=g_j$。
4. **锁 L6**：按新增帧移重算 $\mathrm{RTF}_{\mathrm{hop}}$ 与 $C_{\max}$；量化前强制跑情感与擦音探针；按 `cached_tokens` 拦截 $O(K^2)$ 失效。

| 层级 | `cascade_triage.py` 线上告警触发阈值 | 上线放行门禁 | 冲突裁决与探针口径 |
|---|---|---|---|
| **L1** | $\mathrm{ERLE} < 10\ \mathrm{dB}$ 或有效带宽 $\le 4.0\ \mathrm{kHz}$ | $\mathrm{ERLE} \ge 20\ \mathrm{dB}$ 且擦音完整 | 严格硬抢占 `L2–L6` |
| **L2** | $\mathrm{Click}_{\mathrm{dB}} > -30\ \mathrm{dB}$ 或 $f_0$ 误差 $> 80\ \mathrm{cents}$ | 无周期爆音且 $f_0 < 50\ \mathrm{cents}$ | 按严重度参与 `L2–L6` 排序；`> 200` 属重度坍塌 |
| **L3** | 音画偏移越出 `[-60, +40] ms`；KV `> 0.85` 或 RoPE 错位 | EBU R37 窗内且长程滞后误差近零 | 按严重度参与 `L2–L6` 排序 |
| **L4** | GRPO 零方差 `> 0.35`；$\Delta\mathrm{WER} < -3\ \mathrm{pp}$ 且 MOS 跌 `> 0.35` | 文本掉分 $\le 1.5\ \mathrm{pp}$ 且盲听达标 | 音频 CoT $\alpha_{\mathrm{aud}} < 0.05$ 作离线 `L4` 探针 |
| **L5** | 幻影比 `> 0.15` 或旧工具 `> 0`；误打断 `> 25%`；$p95 > 800\ \mathrm{ms}$ | 泄漏 `= 0`；误打断 `< 5%`；$p95 \le 400\ \mathrm{ms}$ | 按严重度参与 `L2–L6` 排序 |
| **L6** | $\mathrm{RTF}_{\mathrm{hop}} \ge 1.0$；SER 跌 `> 3 pp` 且 $\lvert \Delta\mathrm{WER}\rvert < 1.5$；缓存 `< 40%` 且 `> 0.12 USD/min` | $\mathrm{RTF}_{\mathrm{hop}} < 0.70$；SER 跌 $\le 1.5\ \mathrm{pp}$；缓存 $\ge 80\%$ | 按严重度参与 `L2–L6` 排序 |

#### Case-10 第二部分：4 篇生产级多红灯排障实录

承接 [附录 A §21.2.3（9 级张量形状贯通表）](21_appendix-symbols-math.md#sec-21-2-3)，以下 4 篇实录覆盖 `L1`、`L2–L3`、`L5` 与 `L6` 多红灯并发故障，均按**报警红灯 → 三步定位命令 → 根因方程与架构图 → 修复闭环**展开。

##### 实录一（L1 抢占）：蓝牙 HFP 3.4 kHz 截断 + WebRTC AEC Bug 687574

- **报警红灯**：网页蓝牙客服并发四灯——自打断 `60%`、ASR 识别助手台词、清擦音 `/s, f, sh/` 错字飙升、延迟超 `1.5 s`。
- **实听样本**：[`duplex_echo_self_interrupt_stereo.wav`](../assets/audio/v2/scenes/duplex_echo_self_interrupt_stereo.wav)（AEC 旁路双声道自打断回环）与 [`ch12_bluetooth_hfp_cvsd_8k.wav`](../codes/chapters/ch12/audio/ch12_bluetooth_hfp_cvsd_8k.wav)（蓝牙 HFP `8 kHz` 擦音截断对照）。
- **三步定位命令**：① `omni_lab.py run C01 --trace`（L1 基线归因）；② `ffprobe -v error -show_entries stream=sample_rate,channels edge.wav`（查边缘真实采样率）；③ `omni_lab.py run E22-01,E22-02 --trace`（测 $\mathrm{ERLE}_{\mathrm{dB}}$ 与擦音保留比 $\eta_{\mathrm{fric}}$）。
- **根因方程与图指针**：沿**图 141** 执行 L1 抢占（联动**图 84(a)** 与 Ch 10 §10.3.3），代入式 `(22-1)` 测得 $\mathrm{ERLE} = 3\ \mathrm{dB} < 10\ \mathrm{dB}$——WebAudio 直连 `audioContext.destination` 触发 Chromium Bug 687574 绕过 AEC3 参考，残余回声超 VAD 门限 `10×`；同时蓝牙双向麦降档 HFP `8 kHz`（$f_c = 3.4\ \mathrm{kHz}$）令 $\eta_{\mathrm{fric}} = 0$ 并增 `150 ms` 延迟。
- **修复闭环**：按 [HB-04 §7.3](../codes/chapters/ch00/research/04_serving_edge_and_voice_agents.md#sec-7-3) 经 `MediaStreamAudioDestinationNode` 绑至 DOM `<audio>` 恢复 AEC3（ERLE 升至 `24 dB`）；检出 HFP 后切机身麦 + A2DP 并混入 `8 kHz` 增强，四灯归零。

##### 实录二（L2–L3）：Mimi/Moshi `N9` 轴序错位 + 单边文本归一化幽灵 WER

- **报警红灯**：`12.5 Hz` Mimi 接自研 Moshi 主干后再生语音突现类白噪；回归却同报中文 WER 骤降 `12 pp`、英文暴涨 `+68 pp`。
- **实听样本**：[`ch04_multistream_misaligned.wav`](../codes/chapters/ch04/audio/ch04_multistream_misaligned.wav) vs [`ch04_multistream_aligned.wav`](../codes/chapters/ch04/audio/ch04_multistream_aligned.wav)（多流码本错位重影与对齐基准）。
- **三步定位命令**：① `omni_lab.py run E21-05 --trace`（$T=Q$ 正弦码本环回查 `reshape` 绞碎）；② `omni_lab.py run E21-15 --trace`（单边 vs. 双边归一化核幽灵 WER）；③ `omni_lab.py run C02,C03 --trace`（核 L2/L3 并对照 [HB-01 §2.3](../codes/chapters/ch00/research/01_codecs_and_tokenizers.md#sec-2-3)）。
- **根因方程与图指针**：对照 [附录 A §21.2.3](21_appendix-symbols-math.md#sec-21-2-3) 第 5→6 级红灯 `N9` 与**图 140**，Mimi 输出 `(B, Q, T)` 而 LM 消费 `(B, T, Q)`；胶水层误用 `reshape` 换轴，在 `0.64 s`（$T=Q=8$）下同为 `(1, 8, 8)` 侥幸通过，上线后绞碎语义与声学码本；评测仅清洗参考侧触发 Ch 15 §15.3.1 幽灵 WER。
- **修复闭环**：桥接层强制 `np.swapaxes(codes, 1, 2)` 并将 $T=Q$ 方形单测纳入 CI；评测锁死双边一致幂等归一化器并报双口径 WER，波形 SNR 与指标恢复一致。

##### 实录三（L5）：全双工幻影上下文 + 异步 MCP `turn_id` 竞态回执

- **报警红灯**：用户打断并改口“查周三直飞”，3 秒后助手先声称“已念完第三条规则”，又播报废弃“周二中转航班”（并发 L5 双灯）。
- **实听样本**：[`duplex_bargein_yield_stereo.wav`](../assets/audio/v2/scenes/duplex_bargein_yield_stereo.wav)（立体声真实插话退让与实播截断位点参考）。
- **三步定位命令**：① `omni_lab.py run C05,C06 --trace`（L5 幻影与代际排障）；② `omni_lab.py run E22-09 --trace`（算 $\rho_{\mathrm{phantom}}$）；③ `omni_lab.py workshop smoke`（复验 [HB-07 营 1](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md#ws-01) `GenerationFence` 与回滚控制器）。
- **根因方程与图指针**：沿**图 141** 锁 L5（联动 **Lab 4** 与 [HB-04 §4.2](../codes/chapters/ch00/research/04_serving_edge_and_voice_agents.md#sec-4-2)），由式 `(22-5)` 得快于实时 TTS（`RTF=0.15`）制造 $\rho_{\mathrm{phantom}} = 85\%$ 未播幻影；异步 MCP 迟到回执未检 $\mathrm{Accept}(e)$，旧 `turn_id`（$r < g_j$）绕过取消态注入主对话流。
- **修复闭环**：打断瞬间客户端清播队并上报实播毫秒戳，服务端执行 `conversation.item.truncate`；`TaskLedger` 改口递增 $g_j \leftarrow g_j + 1$ 拦截 $r \neq g_j$ 回执，5 轮压测泄漏双归零。

##### 实录四（L6）：长音频 Prefill 队头阻塞 + 声码器全 INT4 擦音蜂鸣

- **报警红灯**：离线报 `RTF = 0.31` 且 WER 持平，高并发持续推流后滞后线性积压，用户投诉情感发干伴高频金属擦音蜂鸣。
- **实听样本**：[`ch13_vocoder_full_int4_buzz.wav`](../codes/chapters/ch13/audio/ch13_vocoder_full_int4_buzz.wav) vs [`ch13_vocoder_mixed_int8_fp32tail.wav`](../codes/chapters/ch13/audio/ch13_vocoder_mixed_int8_fp32tail.wav)（声码器全 INT4 金属蜂鸣与混合精度保护对照）。
- **三步定位命令**：① `omni_lab.py run C07,C08 --trace`（L6 并发与量化归因）；② `omni_lab.py run E21-08,E22-11 --trace`（帧移重算 $\mathrm{RTF}_{\mathrm{hop}}$ 并检声码器 INT4 悬崖）；③ `omni_lab.py toy 08`（配合 **Lab 6** 与 [HB-04 §5.2](../codes/chapters/ch00/research/04_serving_edge_and_voice_agents.md#sec-5-2) 试听核验）。
- **根因方程与图指针**：沿**图 141** 锁 L6，按 [附录 A 式 `(21-5)`](21_appendix-symbols-math.md#sec-21-2-2) 误除 `320 ms` 窗长掩盖了真实 $\mathrm{RTF}_{\mathrm{hop}} = 1.24 > 1.0$，且长音频 Prefill 阻塞短步 Decode 抬高 $c_s^2$，触发 [附录 C 式 `(23-47)`](23_appendix-advanced-math.md#sec-23-5) Kingman 重载尾延迟；声码器全 INT4 违背 [附录 C 式 `(23-59)`](23_appendix-advanced-math.md#sec-23-6) 海森 KKT 律，诱发 `4～7 kHz` 擦音蜂鸣。
- **修复闭环**：按 [HB-04 §5.1](../codes/chapters/ch00/research/04_serving_edge_and_voice_agents.md#sec-5-1) 启 Thinker–Talker 分离、分块 Prefill 与 CUDA Graph 将 $\mathrm{RTF}_{\mathrm{hop}}$ 压至 `< 0.70`；异构量化锁 LLM FP8/W4A16、编码器 INT8、声码器末两层 FP16/FP32，10 分钟压测零积压且蜂鸣消除。

---

<a name="sec-22-4"></a>

## 22.4 配套跨章综合诊断题库（独立习题册）

> 为保持主干正文聚焦核心原理、避免题干下方直接剧透解答，本章全部 **12 道零 GPU 分阶练习（E22-01 ～ E22-12）**收录于《卷三》配套习题册。
>
- **打开本章完整习题与分步解析**：[附录 B · 学习路线、领域地图、六级排障树与综合实战 · 配套习题册（12 题）](../exercises/ex22_appendix-guide.md)
- **按题号一键校验学生填空**：`.venv/bin/python scripts/omni_lab.py check E22-01` 或 `check appendix_b`
