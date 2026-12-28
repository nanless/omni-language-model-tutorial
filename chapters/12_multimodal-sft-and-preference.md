# 第 12 章 · 多模态指令微调、反遗忘防线与离线偏好优化

🌐 **简体中文** ｜ [English](../chapters_en/12_multimodal-sft-and-preference.md)

> **预计阅读耗时**：首遍主干 **30 分钟**（顺读五大反遗忘防线、多流 SFT 掩码与纯整数 DPO/SimPO/KTO 心算）；二遍深潜 **45 分钟**（展开折叠推导并演练 `Sim-09` 与工作坊 `03_omni_sft_data_and_lora`）。
>
> **LLM 工程师快速差分通道**：如果你已做过纯文本指令微调、LoRA 与 DPO/KTO 对齐，本章只需抓住 **4 处音频独有增量**：
>
> - **增量 1（§12.1）**：音频 SFT 会触发严重的“语音税”与文本智商回退（VERA 实测同一类竞赛数学任务打字 `74.8%`、念出来仅 `6.1%`），选型必须在 **MoLoRA 零掉分、自生成 KL 蒸馏、约 `50%` 文本回放** 与 **Thinker–Talker 解耦** 之间按需取舍；
> - **增量 2（§12.2）**：多流 SFT 必须给用户话筒置 `0`、给助手 `<PAD>` 静音折半 `0.5`，并把第 1 层语义码本提权至 **`10 : 1`**（否则 7 层高熵声学残差会吞没 `88%` 音频梯度）；
> - **增量 3（§12.3.1–§12.3.2）**：音频天然存在长短悬殊的语速差异，未归一化总对数似然的 **DPO 会把自然换气的好长句反向翻号打成负分**，长短跨度大时必须切换 **SimPO** 按长度均分校正；
> - **增量 4（§12.3.3）**：线上客服与 TTS 最多的是孤立破音点踩日志而非成对胜负音频，**KTO** 直接把前景理论损失厌恶（负例 `1.33×` 重罚）用于非配对修复。

> **开篇小剧场：走出预训练后的两盆冷水**
>
> - **同一类竞赛数学任务**：打字输入时模型以 **`74.8%`** 的准确率稳稳答对；换成语音念出来，同一颗大脑的准确率却暴跌至 **`6.1%`**（VERA 实测“语音税”）。
> - **同一条格式指令**：你开口说“用 15 个字以内、按 JSON 槽位回复今天天气”，它却滔滔不绝唠叨 80 个字，还把右花括号忘得一干二净。
> - **病根不在听不见，而在后训练没守住底盘**：如何既把听觉与口语交互练出来，又不把原文本智力冲垮，正是本章的核心命题。

走下[第 11 章](11_data-engineering-and-multimodal-pretraining.md)预训练流水线的音频基座，离可用语音助手还隔着第一道后训练关卡——**SFT 灾难性遗忘与离线偏好失配**。本章按“守住原文本智力（§12.1）→ 无泄漏多流打包（§12.2）→ 离线偏好对齐（§12.3）→ 选型与实战（§12.4）”推进，配套 10 道零 GPU 练习（统一归口 [`chapter10_experiments.py`](../codes/chapters/ch10/chapter10_experiments.py)）与端到端微调工作坊 [`workshops/03_omni_sft_data_and_lora/`](../workshops/README.md)。

### 本章核心导航

| 本章要点 | 核心公式 | 配图 / 交互 | 练习与实战 |
|---|---|---|---|
| 语音税诊断、五大反遗忘防线与 `50%` 文本回放（[§12.1](#sec-12-1)） | 式 (12-1)（折叠：(12-2)～(12-5)） | 图 12-SVG-1、[Sim-09](../assets/readme/lab/sim09_data_mix_replay.html) | `E12-01` ～ `E12-03` |
| 合成口语对话、多流掩码与 `varlen` 打包（[§12.2](#sec-12-2)） | 式 (12-7) ～ (12-8) | 图 166（衔接图 148） | `E12-04` ～ `E12-07` |
| 离线偏好：DPO 翻号陷阱、SimPO 校正与 KTO（[§12.3](#sec-12-3)） | 式 (12-9) ～ (12-12) | 图 12-SVG-2、图 157 | `E12-08` ～ `E12-10` |
| 离线微调框架速查与可运行工作坊（[§12.4](#sec-12-4)） | — | [生态看板](../site/ecosystem.html#tab-sota) | [`workshops/03_omni_sft_data_and_lora/`](../workshops/README.md) |

---

<a name="sec-12-1"></a>

## 12.1 多模态指令微调、遵循评估与反遗忘防线

<a name="sec-12-1-1"></a>

### 12.1.1 承接预训练课程与多模态指令遵循诊断

[第 11 章 §11.5（含图 122）](11_data-engineering-and-multimodal-pretraining.md#sec-11-5)已经给出五阶段训练课程中的阶段 1～3 预训练蓝图。进入阶段 4 多模态指令微调（SFT）后，评测基准揭示了一个普遍现象：在 ASR 与音频选择题上拿高分的模型，一旦面对带字数上限、JSON 槽位或人设切换的口语复杂指令，遵循率往往大幅下滑。

业界据此建立了两条排查与对齐主线：

- **配对音文遵循标尺**：**IFEval-Audio**（`2505.16774`）与 **Speech-IFEval**（`2505.19037`）把同一条指令分别用文字与语音输入，直观量出格式与长度遵循率的退化幅度。
- **低冲突跨模态对齐**：**SALAD**（`2510.13632`）与 **DeSTA2.5-Audio**（`2507.02768`）借助冻结文本基座自蒸馏减少外部风格冲突，端侧 **MiniCPM-o 4.5**（`2604.27393`）则在 `1 Hz` 视听时分模板上联合微调听看说三流交互。

<a name="sec-12-1-2"></a>

### 12.1.2 “语音税”与灾难性遗忘的五大工程防线

> **LoRA 低秩适配 101 垫脚石**：全参微调要更新庞大权重矩阵 $W$，显存吃紧且易冲垮语言旧能力。LoRA（低秩适配）冻结原矩阵 $W$，只在旁路挂两个瘦长低秩小矩阵 $A\cdot B$ 学习增量，立省 `90%+` 训练显存；按模态各挂独立分支，即为下文纯文本零掉分的 **MoLoRA**。

![图 12-ARCH-1：多模态防遗忘 SFT 标签掩码、MoLoRA 隔离与 DPO/SimPO/KTO 偏好对齐闭环](../figures/svg/svg_arch_ch12_sft_dpo_simpo_stack.svg)

**图 12-ARCH-1 鸟瞰导读**：左半呈现多轮视听语料经 `labels = -100` 标签掩码、语义:残差 `10:1` 权重、MoLoRA 隔离与 `50%` 文本回放守住语言智商；右半承接阶段 4 SFT 基座，按数据形态分叉进入 **DPO**（等长成对）、**SimPO**（变长免参考首选）与 **KTO**（线上孤立 `±1` 点踩日志修复）三条离线偏好对齐轨道。

把听觉能力注入文本大语言模型时，会同时遭遇三类耦合退化：**语音税（Voice Tax）**（VERA `2509.26542` 实测数学准确率由 `74.8%` 跌至 `6.1%`；另见 VoiceBench `2410.17196`）、**灾难性遗忘**（全参音频梯度冲刷原有知识与安全边界）与**任务过拟合**（长训短转写压制长篇推理涌现）。工程实践沉淀出五道互补防线，分别卡在参数隔离、缩放正则、目标分布、数据配比与模块拓扑五个层面：

1. **防线 1 · 冻结骨干加模态专属适配器（MoLoRA）**：把文本主干 `100%` 锁定，仅在音频通路激活独立低秩矩阵 $\mathrm{LoRA}_A$ 与投影器；纯文本请求绕过音频支路，从代数结构上保证纯文本分布漂移精确为零（代表：**Phi-4-Multimodal** `2503.01743`、**Freeze-Omni** `2411.00774`）。
2. **防线 2 · SALMONN 激活微调（Activation Tuning）**：LoRA 等效权重 $\mathbf{W}' = \mathbf{W} + \frac{\alpha}{r}\mathbf{B}\mathbf{A}$ 就像播音员原声 $\mathbf{W}$ 外挂了一枚音量旋钮 $\alpha/r$ 的音频小喇叭。短转写过拟合只是旋钮开太大盖住了原声：推理期把 $\alpha/r$ 临时拧回约 `2.0` 即可重现跨模态涌现，再自生成少量长回答微调约 `12` 步即可解除抑制（**SALMONN** `2310.13289`）。
3. **防线 3 · 自生成跨模态上下文蒸馏**：外部人工答案与基座原生语言习惯存在风格冲突。把音频对应转写送进冻结文本基座生成教师软分布，再用前向 KL 拉齐音频学生分布，仅约 `3,500 h` 通用语料便能以极低算力反超早期全参模型（**DiVA** `2410.02678`、**DeSTA2.5-Audio** `2507.02768`）。
4. **防线 4 · 约 `50%` 纯文本回放**：需要全参解冻换取深层声学推理时，每批梯度须维持半数左右纯文本样本充当反向锚绳（**Moshi** `2410.00037`、**MiMo-Audio** `2512.23808`、**GLM-4-Voice** `2412.02612`）。
5. **防线 5 · Thinker–Talker 解耦与稀疏 MoE**：把语义思考留在 Thinker，把高频声学码本预测隔离进独立 Talker，阻断声学残差梯度反向冲刷核心语言权重（**Qwen2.5/3-Omni** `2503.20215` / `2509.17765`）。

防线 3（自生成跨模态上下文蒸馏）的逐 token 前向 KL 损失目标写作：

$$
\mathcal{L}_{\mathrm{distill}}(\theta)
= \frac{1}{L}\sum_{i=1}^{L} D_{\mathrm{KL}}\!\left(p_{\mathrm{ref}}\!\left(\cdot \mid \mathbf{X}_t, y_{<i}\right) \,\Big\|\, p_\theta\!\left(\cdot \mid \mathbf{X}_a, y_{<i}\right)\right)
\tag{12-1}
$$

其中 $\mathbf{X}_a, \mathbf{X}_t$ 分别是音频特征与同句转写文本嵌入，$y_{<i}$ 是回复前缀，$L$ 为回复长度，$p_{\mathrm{ref}}$ 是冻结文本教师的下一词分布，$p_\theta$ 是可训练音频学生分布。

> **15 秒手算看懂为何软概率不伤智力**：假设天气回复只有 3 个候选词 `["晴", "阴", "雨"]`，冻结教师给 `[0.7, 0.2, 0.1]`，音频学生给 `[0.5, 0.3, 0.2]`。逐词求前向 KL 得 $0.7\ln(0.7/0.5) + 0.2\ln(0.2/0.3) + 0.1\ln(0.1/0.2) \approx \mathbf{0.085\ nats}$。硬标签会粗暴把 `"晴"` 推向 `1.0`、把合理次选 `"阴/雨"` 压成 `0`，直接改写原主干语感；前向 KL 只逼着耳朵对齐原大脑的整条软分布，文本主干纹丝不动。

下表汇总五道防线在 `E12-03` 8 维线性探针上的同场对照与工程选型定位：

| 防线与方案（`E12-03` 同场实测，基线文本 `100%`） | 文本准确率 | 音频准确率 | 工程选型定位 |
|---|---:|---:|---|
| 朴素全参微调（无防线） | `67.5%` | `79.4%` | 语音税最重，不建议裸训 |
| **防线 1 · MoLoRA 冻结文本主干** | **`100.0%`** | `73.8%` | 纯文本零退化硬红线场景首选 |
| **防线 2 · SALMONN 12 步激活微调** | `76.9%` | `74.4%` | 专治短转写过拟合导致的涌现休眠 |
| **防线 3 · 自生成 KL 蒸馏（式 `12-1`）** | **`100.0%`** | **`84.4%`** | 兼顾零文本掉分与高音频精度 |
| **防线 4 · `50%` 纯文本回放** | `84.4%` | `68.1%` | 需要全参解冻换深层听觉推理时的底线配比 |
| **防线 5 · Thinker–Talker 解耦** | 隔离零回冲 | 高发声质量 | 端到端语音生成大模型的架构标配 |

<a name="sec-12-1-3"></a>

### 12.1.3 拔河直觉与工业实测：为什么全参续训要留约 `50%` 纯文本回放

进入阶段 4 全参解冻微调时，模型权重每天都在经历一场**持续的拔河**：
- **向左拽的绳子（音频新任务，占比 $1 - \rho$）**：每一批语音指令都在把共享注意力与前馈参数往声学特征和口语风格方向拉；只要训练步数拉长，哪怕每步只偏一点点，原本的数学逻辑与格式遵循也会被越拉越远。
- **向右拉的绳子（纯文本回放，占比 $\rho$）**：混在同一批里的纯文本指令不断把共享参数往原语言低谷回拉；而且在原语言基座已经很熟的流域里，**恢复速度通常快于遗忘速度**，因此并不需要 `90%` 的文本回放就能稳住大部分底盘。

这就解释了为什么工业界几套全参语音大模型的回放比例不约而同收敛到 **`50%` 左右**——低回放（如 `5%`）在短短 100 步内看似波澜不惊，拉长到 1,000 步就会遭遇断崖掉分；回放拉到 `50%～55%` 时，既接住了绝大部分纯文本推理能力，又给音频留出了充足的吞吐配额：

| 工业系统 / 实测对照 | 文本 vs 音频配比（$\rho$） | 架构定位与防遗忘结果 |
|---|---|---|
| **Moshi**（`arXiv:2410.00037`） | **`50%`** 纯文本 + `50%` 音频 | 阶段 1 全参语音续训守住 Helium 7B 对话推理底盘 |
| **MiMo-Audio**（`arXiv:2512.23808`） | **`52%`** 纯文本（`2.6T` 文本 / `2.4T` 音频） | 亿小时音频续训兼得音频 ICL 涌现与文本稳态 |
| **`E12-02` 零回放反例（1,000 步）** | `0%` 纯文本（纯音频） | 文本准确率从 `78.0%` 暴跌至 `34.4%`（净掉 `43.7 pp`） |
| **`E12-02` 帕累托膝点（1,000 步）** | **`50%～55%`** 纯文本 | 文本稳在 `64.5%～66.3%`、音频达 `76.1%～78.2%`，双模态调和均值见顶 **`70.9%`** |

实务判断记住两条底线：如果业务要求纯文本基准**绝对零掉分**，不要靠全参拔河硬扛，直接选防线 1（MoLoRA）或防线 3（自生成 KL 蒸馏）；如果必须全参解冻，则把文本回放锁定在 `45%～55%` 区间，并在相同优化步数下分别审计数学、格式遵循与音频三套验证集。

<details data-pdf-mode="open-compact"><summary>选读：多域温度缩放与一阶线性遗忘-恢复教学模型（供 E12-01 与 E12-02 核验）</summary>

**（1）多域温度缩放复核（衔接第 11 章 §11.5.3，供 `E12-01`）**：对 $D$ 个语料域规模 $\{N_d\}_{d=1}^{D} > 0$ 与混合温度 $T_{\mathrm{mix}} > 0$：

$$
p_d(T_{\mathrm{mix}})
= \frac{N_d^{1/T_{\mathrm{mix}}}}{\sum_{d'=1}^{D} N_{d'}^{1/T_{\mathrm{mix}}}}
= \frac{\exp\!\left(\frac{1}{T_{\mathrm{mix}}}(\ln N_d - \ln N_{\max})\right)}{\sum_{d'=1}^{D}\exp\!\left(\frac{1}{T_{\mathrm{mix}}}(\ln N_{d'} - \ln N_{\max})\right)}
\tag{12-2}
$$

$$
\kappa_d(T_{\mathrm{mix}}) = \frac{p_d(T_{\mathrm{mix}})}{N_d / \sum_{d'=1}^{D} N_{d'}}, \qquad
H(p) = -\sum_{d=1}^{D} p_d(T_{\mathrm{mix}})\ln p_d(T_{\mathrm{mix}})
\tag{12-3}
$$

**（2）一阶线性遗忘-恢复教学 ODE（供 `E12-02` 复算）**：若把文本保留率 $r_{\mathrm{txt}}(s) \in [r_{\min}, 1]$ 的拔河过程理想化为一阶线性弛豫（遗忘率 $\gamma_f$、恢复率 $\gamma_r$、总弛豫率 $\lambda_{\mathrm{tot}} = \gamma_f(1 - \rho) + \gamma_r\rho$）：

$$
\frac{d r_{\mathrm{txt}}}{ds} = -\gamma_f (1 - \rho)\left(r_{\mathrm{txt}} - r_{\min}\right) + \gamma_r \rho \left(1 - r_{\mathrm{txt}}\right)
\tag{12-4}
$$

令偏差 $u(s) = r_{\mathrm{txt}}(s) - r_{\mathrm{txt}}^{\infty}(\rho)$ 可得指数衰减闭式解与音频习得曲线：

$$
\begin{aligned}
r_{\mathrm{txt}}^{\infty}(\rho) &= \frac{\gamma_r \rho + \gamma_f (1 - \rho) r_{\min}}{\gamma_f (1 - \rho) + \gamma_r \rho}, \qquad
r_{\mathrm{txt}}(S) = r_{\mathrm{txt}}^{\infty}(\rho) + \left(1 - r_{\mathrm{txt}}^{\infty}(\rho)\right) e^{-\lambda_{\mathrm{tot}} S}, \\
\mathrm{Acc}_{\mathrm{txt}}(\rho, S) &= \mathrm{Acc}_{\mathrm{base}}\, r_{\mathrm{txt}}(S), \qquad
\mathrm{Acc}_{\mathrm{aud}}(\rho, S) = \mathrm{Acc}_{\mathrm{ceil}}\left(1 - e^{-\gamma_a (1 - \rho) S}\right)
\end{aligned}
\tag{12-5}
$$

只要恢复快于遗忘（$\eta_r = \gamma_r / \gamma_f > 1$），稳态解 $r_{\mathrm{txt}}^{\infty}(\rho)$ 二阶导恒负、呈严格凹曲线，因此双模态调和均值自然在 `0.45～0.60` 间拱出平滑高原。注意此教学模型仅用于刻画趋势，真实掉分还取决于学习率与参数隔离策略。

</details>

![图 12-SVG-1：文本回放遗忘动力学帕累托膝点与五大防遗忘防线作用位置示意](../figures/svg/svg_ch12_replay_ode_knee.svg)

*图 12-SVG-1 导读*：① 左栏展示纯文本回放占比 $\rho$ 与双模态表现的对抗曲线——文本保留率在低 $\rho$ 段陡升后趋平，调和均值在 $\rho^* \approx 0.55$ 形成帕累托膝点；② `5%` 低回放在短步数内不易察觉，拉长步数就会断崖掉分；③ 右栏归纳五道防线在网络中的落点，方便按“零掉分 vs 全参深度推理”快速拍板。

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim09_data_mix_replay.html?embed=1" data-sim-title="Sim-09 真核实验室：多域温度配比与文本回放防遗忘帕累托膝点">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      微模拟器：Sim-09 真核实验室——多域温度混合、文本回放膝点与 DPO/SimPO 对照
      <span class="sim-embed-sub">按需加载 · 实时拖动混合温度 T_mix、文本回放比 ρ_txt 与训练步数 S，切换冻结骨干开关，并在 Tab 3 演练长语音 DPO 翻号 vs SimPO 长度校正</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互微模拟器</button>
      <a class="btn-link" href="../assets/readme/lab/sim09_data_mix_replay.html">全屏打开</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

> **Sim-09 互动体验**：先切 Tab 2 点击 **`反例 B：零文本回放`**，观察文本保留率在 1,000 步内掉至 `34.4%`；把 $\rho_{\mathrm{txt}}$ 拖到 **`0.55`** 看到调和均值见顶 **`70.9%`**；再勾选 **`冻结骨干`** 确认掉分瞬间归零。学完 §12.3 后切 Tab 3 体验长语音 DPO 翻号与 SimPO 扶正（[全屏打开 Sim-09](../assets/readme/lab/sim09_data_mix_replay.html)）。

---

<a name="sec-12-2"></a>

## 12.2 合成口语对话、多流掩码与无填充序列打包

<a name="sec-12-2-1"></a>

### 12.2.1 野生语料质量门禁衔接与多轮语音 SFT 掩码格式

六阶段野生清洗漏斗、声学去重与四层许可门禁已在[第 11 章 §11.2–§11.4（含图 54）](11_data-engineering-and-multimodal-pretraining.md#sec-11-3)完整展开。进入阶段 4 微调前，只需按每批入库切片复核时长留存率与纯度，严守 DNSMOS 门限拐点（`3.0`）并抽听拒集防误删轻声与方言（公式与 `E12-04/05` 核验见下方折叠卡片）。

实际送入 `ms-swift` / `LLaMA-Factory` 的一条真实多轮语音 SFT JSONL 及其 `labels = -100` 掩码对照如下（只有助手回复位参与交叉熵反传，系统提示与用户输入音频帧一律置 `-100` 屏蔽）：

```json
{"messages": [
  {"role": "system",    "content": "你是简洁的语音天气助手，回复不超过20字。"},
  {"role": "user",      "audio": "turn1_user.wav", "content": "<|audio|>明天上海下雨吗？"},
  {"role": "assistant", "content": "明天上海多云转晴，记得带件薄外套。"},
  {"role": "user",      "audio": "turn2_user.wav", "content": "<|audio|>那需要带伞吗？"},
  {"role": "assistant", "content": "降水概率低于一成，不用带伞。"}
]}
```

```text
# 系统提示与第 1 轮（系统提示与用户输入均屏蔽，仅助手回复计入损失）
token : [system 提示] [user 第1轮 <|audio|>] [assistant 第1轮回复]
label : [-100,...]    [-100, ..., -100]      [tok_1, ..., <eos>]
loss  : 屏蔽 (0)      屏蔽 (不拟合用户声噪)   计入交叉熵 (weight=1)

# 第 2 轮续接（同样仅对助手回复计算交叉熵）
token : [user 第2轮 <|audio|> 帧] [assistant 第2轮回复]
label : [-100, ..., -100]         [tok_k, ..., <eos>]
loss  : 屏蔽 (不拟合用户声噪)      计入交叉熵 (weight=1)
```

<details data-pdf-mode="open-compact"><summary>扩展复核：SFT 入库质量门禁指标（供 E12-04 与 E12-05 核验）</summary>

记清洗前原始片段集合为 $\mathcal{S}_0$，第 $k$ 级清洗闸门（$k = 1, \dots, 6$）留存集合为 $\mathcal{S}_k \subseteq \mathcal{S}_{k-1}$，片段时长为 $d_i > 0$，干净指示量为 $c_i \in \{0, 1\}$：

$$
\eta_k = \frac{\sum_{i \in \mathcal{S}_k} d_i}{\sum_{i \in \mathcal{S}_0} d_i}, \qquad
\mathrm{Prec}_k = \frac{1}{|\mathcal{S}_k|}\sum_{i \in \mathcal{S}_k} c_i, \qquad
\mathrm{Contam}_k = 1 - \mathrm{Prec}_k
\tag{12-6}
$$

在 `E12-04/05` 的 4,000 条模拟记录（`15.2 h`）上，六关后留存 `36.2%` 时长、纯度 `98.6%`；门限推至 `3.5 / 4.0` 会使时长留存骤跌至 `21.7%` 与 `4.2%`。

</details>

<a name="sec-12-2-2"></a>

### 12.2.2 合成口语对话引擎与多流标签损失掩码

真实世界极难直接采集大规模“助手多轮口语问答 + 中途打断 + 声学思维链”双轨录音，当前 SFT 语料普遍靠四步合成流水线构造：① **口语化改写**（去掉 Markdown 表格与代码块，注入停顿与回馈词，如 **VoiceAssistant-400K** `2408.16725`、**InstructS2S-200K** `2409.06666`）；② **多音色渲染或纯 token 捷径**（用户轮次用多样音色，助手锁定统一人设音色；**GLM-4-Voice** 直接从文本生成离散语音 token 跳过声码器）；③ **双轨全双工混音**（在统一时钟上叠加用户与助手声道、插话截断与房间混响 RIR）；④ **思维链与编辑偏好构造**（如 **Audio-Reasoner** `2503.02318` 与 **Step-Audio-EditX** `2511.03601`）。

当双流、多码本数据进入自回归主干算交叉熵时，**损失掩码与码本加权**直接决定梯度会不会被静音和声学残差淹没。先抓住一行骨架：

> **三块骨架**：`总损失 = -(1 / 总有效权重) × 逐帧累加 [ ① 助手文本块 + 音频开关 × ( ② 第 1 层语义块 + ③ 第 2..Q 层声学残差块 ) ]`

三条铁律缺一不可：① **用户话筒流 $U_t$ 掩码恒置 `0`**（那是外部条件输入，算损失只会白耗容量拟合用户背景噪声）；② **助手 `<PAD>` 静音帧折半给 `0.5`**（给 `0` 模型学不会闭嘴停顿而疯狂抢话，给 `1` 大量静音又会稀释实词梯度，Moshi 实证折半 `0.5` 最稳）；③ **第 1 层语义码本与残差码本按 `10 : 1` 加权**。

记多流自回归策略条件概率为 $\pi_\theta$，序列长 $T$，顶部波浪号 `~` 表示沿码本层级施加时间延迟后的音频 token 流（见第 6 章延迟模式）：

$$
\begin{aligned}
\mathcal{L}_{\mathrm{ms}}(\theta)
&= -\frac{1}{Z_w}\sum_{t=1}^{T}\Biggl[
\alpha_{\mathrm{txt}}\, m_t^{\mathrm{txt}}\ln \pi_\theta\!\left(W_t \mid \mathcal{H}_{<t}\right) \\
&\qquad + \mathbb{I}_{\mathrm{aud}}\Biggl(
\alpha_{\mathrm{sem}}\ln \pi_\theta\!\left(\tilde{V}_{t,1}\mid \mathcal{H}_{<t}, W_t\right)
+ \sum_{q=2}^{Q}\alpha_{\mathrm{aco}}\ln \pi_\theta\!\left(\tilde{V}_{t,q}\mid \mathcal{H}_{<t}, W_t, \tilde{V}_{t,<q}\right)
\Biggr)\Biggr], \\
Z_w &= \sum_{t=1}^{T}\alpha_{\mathrm{txt}}\, m_t^{\mathrm{txt}} + \mathbb{I}_{\mathrm{aud}}\, T\!\left(\alpha_{\mathrm{sem}} + (Q - 1)\alpha_{\mathrm{aco}}\right)
\end{aligned}
\tag{12-7}
$$

其中 $\mathcal{H}_{<t}$ 为因果多流历史，$W_t$ 为助手文本词，$m_t^{\mathrm{txt}} \in \{0, 0.5, 1\}$ 为文本静音掩码，$\tilde{V}_{t,1}$ 与 $\tilde{V}_{t,2..Q}$ 分别为第 1 层语义与后续 $Q-1$ 层残差码本，$\mathbb{I}_{\mathrm{aud}} \in \{0, 1\}$ 为阶段音频总开关（如 MiMo-Audio 阶段 1 关、阶段 2 开），权重常取 $\alpha_{\mathrm{txt}} : \alpha_{\mathrm{sem}} : \alpha_{\mathrm{aco}} = 1 : 10 : 1$，$Z_w$ 为联合有效权重分母。

> **15 秒整数心算（为何第 1 层语义必须 `10 : 1` 提权）**：假设 8 层码本中，第 1 层语义已经学得不错（交叉熵 `3`），其余 7 层高熵声学细节还停在 `5`。
>
> - **8 层等权平均**：音频总损为 $(3 + 7 \times 5) / 8 = 38 / 8 = \mathbf{4.75}$，**`88%`（7/8）的梯度话语权全被声学残差霸占**，模型忙着雕琢高频杂音却开始漏词！
> - **改按 `10 : 1` 提权**：第 1 层独享 $10 / (10 + 7) \approx \mathbf{59\%}$ 权重，音频总损立降至 $(10 \times 3 + 7 \times 5) / 17 = 65 / 17 \approx \mathbf{3.82}$，把逾半数梯度交回掌管词义与韵律骨架的语义层（`E12-06` 实测一致）。

![图166 多流 SFT 损失权重矩阵（式 12-7）与抑制语音税的五大反遗忘防线全局示意](../figures/fig166_concept_multistream_sft_mask_antiforget.png)

**三问读懂图 166**：① 上半区 `(a)` 用户话筒行全标灰为 `0.0`，防白耗容量拟合环境噪；② 音频流内第 1 层语义行权重远高于残差层，保住词义可懂度；③ 下半区 `(b)` 直观对照五道防线——求纯文本零掉分选 MoLoRA 或自蒸馏，求全参深层听觉推理则用 `50%` 文本回放配 Thinker–Talker 解耦。

<a name="sec-12-2-3"></a>

### 12.2.3 变长打包 `varlen` 块对角注意力与算力节约

进入阶段 4 变长口语对话微调，同一批次常混着 2 秒短回应与 40 秒长独白。常规补零批就像**派 4 辆 100 座大巴分别去拉 `[10, 12, 15, 100]` 位乘客**，3 辆大巴几乎空跑；而 FlashAttention `varlen` 打包把乘客紧致坐进同一列车厢，再用隐形隔板（`cu_seqlens` 块对角掩码 + 分段重置 RoPE）隔开不同对话，既满座又不串座。

每条时长 $d_i$ 秒的音频在帧率 $f_r$ 下对应长度 $L_i = \lceil d_i f_r \rceil$，补零浪费率与无填充打包的二次自注意力加速比如下：

$$
W_{\mathrm{pad}} = 1 - \frac{\sum_{i=1}^{B} L_i}{B \cdot L_{\max}}, \qquad
\mathrm{Speedup}_{\mathrm{attn}} = \frac{\sum_{b} B_b L_{\max, b}^{2}}{\sum_{i} L_i^{2}}
\tag{12-8}
$$

其中 $B$ 为固定批次样本数、$L_{\max}$ 为批内最长序列，$B_b, L_{\max, b}$ 为第 $b$ 批的样本数与最长长度。

**15 秒心算与 `E12-07` 实测**：`[10, 12, 15, 100]` 有效共 `137` token，补齐到 400 token 浪费 **`66%`**，注意力计算量从约 `10,469` 暴涨至 `40,000`（虚耗 **`3.8×`**）。在 `E12-07` 的 512 条 `1–45 s` 重尾对话上，固定补零浪费 `68.5%`，Lhotse 8 桶分桶降至 `20.2%`（加速 `3.9×`），**FlashAttention `varlen` 压到仅 `0.9%`（加速 `6.5×`）**且跨样本泄漏为 `0`。切记打包必须传入 `cu_seqlens` 并分段重置位置编码，否则前一段无关录音的音色与底噪会直接串味到当前对话。

---

<a name="sec-12-3"></a>

## 12.3 离线偏好对齐：DPO 翻号陷阱、SimPO 校正与 KTO

经过阶段 4 监督微调后，自回归语音模型仍受困于**暴露偏差（Exposure Bias）**：训练时每步都喂真值前缀，推理时只要某一帧声学 token 采样偏了一点，误差就会滚雪球变成漏词、复读或干瘪平调。离线偏好优化无需部署昂贵的在线采样与实时裁判，就能直接从静态偏好日志里把发声分布推向清晰自然。

<a name="sec-12-3-1"></a>

### 12.3.1 DPO 核心直觉、闭式目标与 15 秒整数长语音翻号陷阱

**直接偏好优化（DPO，Rafailov et al., `arXiv:2305.18290`）** 把成对离线偏好 $(x, y_w, y_l)$（$y_w \succ y_l$ 表示同一提示 $x$ 下胜出语音优于落败语音）直接变成了简洁的二分类交叉熵，彻底省掉了独立奖励模型（RM）。

**核心直觉：为什么 $\pi_{\mathrm{ref}}\exp(r/\beta)$ 一减就能扔掉裁判模型？**

**第一步：最优策略长什么样？** 在“追高分 $r(x,y)$”与“别离老模型 $\pi_{\mathrm{ref}}$ 太远（KL 惩罚 $\beta_{\mathrm{DPO}}$）”之间找平衡，数学上唯一的全局最优解就是吉布斯重加权：

$$
\pi^*(y \mid x) = \frac{1}{Z(x)}\,\pi_{\mathrm{ref}}(y \mid x)\,\exp\!\left(\frac{r(x, y)}{\beta_{\mathrm{DPO}}}\right)
$$

其中 $\pi_{\mathrm{ref}}(y \mid x)$ 为参考模型概率、$r(x, y)$ 为裁判隐式分、$\beta_{\mathrm{DPO}}$ 为 KL 温控系数、$Z(x)$ 为全词表配分归一化总和。用大白话讲透非常直白：最优策略 $\pi^*(y \mid x)$ 就是**拿老模型概率当底子，高分乘大倍率、低分乘小倍率，最后除以 $Z(x)$ 重新归一加回 `1`。**

**第二步：反过来算分，为什么 $Z(x)$ 刚好约掉？** 两边取对数反解出裁判分数，得到 $r(x,y) = \beta_{\mathrm{DPO}}\ln\frac{\pi^*(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)} + \beta_{\mathrm{DPO}}\ln Z(x)$。全词表总和 $Z(x)$ 原本根本算不出来，但 DPO **只比同一题 $x$ 下胜句减败句的分数差**——两句的 $\beta_{\mathrm{DPO}}\ln Z(x)$ 一模一样，**一减刚好精确约掉**！于是新旧模型的对数概率比自己就充当了“隐式裁判”。

由此写下 DPO 的隐式奖励边距 $\Delta_{\mathrm{DPO}}$ 与损失函数：

$$
\begin{aligned}
\Delta_{\mathrm{DPO}}(\theta; x, y_w, y_l)
&= \beta_{\mathrm{DPO}} \ln\frac{\pi_\theta(y_w \mid x)}{\pi_{\mathrm{ref}}(y_w \mid x)}
 - \beta_{\mathrm{DPO}} \ln\frac{\pi_\theta(y_l \mid x)}{\pi_{\mathrm{ref}}(y_l \mid x)}, \\
\mathcal{L}_{\mathrm{DPO}}(\theta)
&= -\mathbb{E}_{(x, y_w, y_l)\sim\mathcal{D}}\!\left[\ln \sigma\!\left(\Delta_{\mathrm{DPO}}(\theta; x, y_w, y_l)\right)\right]
\end{aligned}
\tag{12-9}
$$

其中 $\pi_\theta, \pi_{\mathrm{ref}}$ 为当前策略与冻结参考策略的序列联合概率，$\beta_{\mathrm{DPO}} > 0$（典型 `0.1～0.5`）控制紧贴参考的力度，$\sigma(u) = 1/(1+e^{-u})$ 为 Sigmoid 函数。对策略对数似然求导得自适应梯度：

$$
\frac{\partial \mathcal{L}_{\mathrm{DPO}}}{\partial \ln\pi_\theta(y_w \mid x)} = -\beta_{\mathrm{DPO}}\,\sigma(-\Delta_{\mathrm{DPO}}), \qquad
\frac{\partial \mathcal{L}_{\mathrm{DPO}}}{\partial \ln\pi_\theta(y_l \mid x)} = +\beta_{\mathrm{DPO}}\,\sigma(-\Delta_{\mathrm{DPO}})
\tag{12-10}
$$

其中梯度倍率 $\sigma(-\Delta_{\mathrm{DPO}})$ 随排序误差自适应缩放：一旦把胜败排反（$\Delta_{\mathrm{DPO}} < 0$），推力直逼满额 `1` 猛踩纠错；排对并拉开安全距后自动滑向 `0` 收手。

**音频领域的致命坑：DPO 长语音时长翻号陷阱！** 训练中常出现胜败两句的每步对数偏移**同时为负**（称为“似然位移”，优化器压制败句时顺带拉低相似词面的胜句概率）。因为整句对数似然等于把每步对数似然累加，一旦好语音因自然换气而比急促败句更长，便会发生排序翻号（例如 5 步好语音每步 `-1` 累加得 `-5`，反落后于 2 步差语音每步 `-2` 累加得 `-4`，边距 `-1 < 0`，在 25 Hz 语音里 30 秒比 15 秒多 `375` 步，迫使模型沦为快进播报机）。

![图 12-SVG-2 音频 DPO 长度偏置翻号与 SimPO 均值归一化对比](../figures/svg/svg_ch12_dpo_vs_simpo.svg)

**三步读懂图 12-SVG-2**：① 左栏 DPO 对 `25 Hz` 30 秒好语音（`750` token）与 15 秒差语音（`375` token）直接累加整句对数似然，长度翻倍直接把更优长语音拉成深度负边距；② 右栏 SimPO 各自除以长度回到逐 token 均值标尺（`-1.10` 对 `-1.35`，乘 $\beta_{\mathrm{SimPO}} = 2.0$ 后为 `-2.20` 对 `-2.70`），扣除安全线 $\gamma = 0.3$ 后边距稳稳扶正至 **`+0.20`**；③ 当业务语音时长跨度超 `1.5×` 或单卡显存吃紧时，优先改用 SimPO。

<details data-pdf-mode="open-compact"><summary>扩展阅读：音频 DPO 变体谱系与似然位移 NLL 锚定防护</summary>

1. **音频 DPO 常见变体**：**SpeechAlign**（`2404.05600`，真人 vs 合成迭代对齐）、**Tango 2**（`2404.09956`，音效扩散 DPO）、**Emo-DPO**（`2409.10157`，情感强弱控制）、**FPO / INTP**（`2502.02950` / `2505.04113`，词级/难例修错）、**ARDM-DPO**（`2509.18928`）以及 **OpenOmni / Step-Audio-AQAA / UltraVoice**（`2501.04561` / `2506.08967` / `2510.22588`）。
2. **似然位移防护**：因为式 `(12-9)` 只看胜败之差，可能同时压低两者绝对概率，工程上常对胜出句追加轻量 NLL 锚定项 $-\lambda_{\mathrm{NLL}}\frac{1}{|y_w|}\ln\pi_\theta(y_w\mid x)$（完整变分推导见[附录 C §23.1](23_appendix-advanced-math.md#sec-23-1)）。

</details>

<a name="sec-12-3-2"></a>

### 12.3.2 SimPO 长度均值归一化校正、实听 Case-04 与术语辨析

怎么根治 DPO 的长度翻号？解法极其朴素：**既然长短不一不能比总分，那就各自除以步数，改比“每步平均分”！** **简单偏好优化（SimPO，Meng et al., `arXiv:2405.14734`）** 用按长度归一化的平均对数似然当隐式奖励，再减去显式正安全间隔 $\gamma > 0$——彻底免疫长度翻号，还省掉占一半显存的冻结参考模型 $\pi_{\mathrm{ref}}$：

$$
\mathcal{L}_{\mathrm{SimPO}}(\theta)
= -\mathbb{E}_{(x, y_w, y_l)\sim\mathcal{D}}\!\left[
\ln\sigma\!\left(
\frac{\beta_{\mathrm{SimPO}}}{|y_w|}\ln\pi_\theta(y_w \mid x)
- \frac{\beta_{\mathrm{SimPO}}}{|y_l|}\ln\pi_\theta(y_l \mid x)
- \gamma
\right)
\right]
\tag{12-11}
$$

其中 $\lvert y_w \rvert, \lvert y_l \rvert$ 为胜败语音各自的 token 长度，$\beta_{\mathrm{SimPO}}$（典型 `2.0～2.5`）缩放斜率，$\gamma > 0$（典型 `0.3～1.0`）确保好语音至少比差语音高出一条明确的安全间隔，防止仅靠微弱噪声过线就提前停训。

#### Case-04：真实长短语音听辨与纯口算整数走查（DPO 翻号 `-10` → SimPO 扶正 `+0.3`）

戴上耳机先听下面 5 段实存对照 WAV（试听前请调低音量），直观感受**同一句台词因情绪缓急导致的 `2.4×` 时长反差**，以及自然换气与机械压平的质感落差：

| 试听对照音频（`16 kHz`） | 时长 | 角色定位与偏好对齐观察点 |
|---|---:|---|
| [emo_same_text_sad.wav](../assets/audio/v2/scenes/emo_same_text_sad.wav) | **`4.99 s`** | **长缓胜句对照**：同台词低缓悲伤表达，自然停顿拉长，帧数约为短急版的 `2.4×` |
| [emo_same_text_angry.wav](../assets/audio/v2/scenes/emo_same_text_angry.wav) | **`2.09 s`** | **短急败句对照**：同台词急促硬冲，帧数不到长缓版一半，单帧音质与自然度更弱 |
| [emo_same_text_neutral.wav](../assets/audio/v2/scenes/emo_same_text_neutral.wav) | `3.24 s` | **中性锚定对照**：标准语速基线，用于上线前变速对照分布验收 |
| [ch10_prosody_kl_guarded_natural.wav](../codes/chapters/ch10/audio/ch10_prosody_kl_guarded_natural.wav) | `2.20 s` | **自然流畅胜例**：保留完整语调起伏（$f_0$ 标准差 `54.7 Hz`） |
| [ch10_wer_reward_hacking_robotic.wav](../codes/chapters/ch10/audio/ch10_wer_reward_hacking_robotic.wav) | `3.20 s` | **机械顿读败例**：硬切停顿、平调发僵（$f_0$ 标准差跌至 `16.9 Hz`） |

> **15 秒纯口算整数走查（`40` 帧长缓胜句 vs `20` 帧短急败句）**：取近似 `2:1` 时长比的胜败对——自然长缓胜句 $y_w$ 占 **`40` 帧**、单帧对数似然为 **`-1.0`**；急促短败句 $y_l$ 占 **`20` 帧**、单帧对数似然仅 **`-1.5`**（逐帧明显更差）：
>
> - **DPO 整句累加翻号**（设参考比基准对齐、$\beta = 1$）：胜句总分 $40 \times (-1.0) = \mathbf{-40}$，败句总分 $20 \times (-1.5) = \mathbf{-30}$，净边距 $\Delta_{\mathrm{DPO}} = (-40) - (-30) = \mathbf{-10 < 0}$——DPO 反手重罚自然长缓语音、奖励急促短句！
> - **SimPO 除帧数一步扶正**（取 $\beta_{\mathrm{SimPO}} = 1$、安全间隔 $\gamma = 0.2$）：胜句均分 $-40 / 40 = \mathbf{-1.0}$，败句均分 $-30 / 20 = \mathbf{-1.5}$，均分差 $(-1.0) - (-1.5) = +0.5$，再减安全间隔 `0.2` 得净边距 **`+0.3 > 0`**，长短翻号瞬间归正（`E12-09` 在 `160 vs 80` 与 `320 vs 160` 实测长度缩放完全不变）。

需要注意两点边界：① SimPO 移除了 $\pi_{\mathrm{ref}}$ 的 KL 锚定，步数过长或学习率偏大时更容易语调漂移，生产须配较小学习率与早停；② **术语辨析**：本节 **SimPO**（`2405.14734`）是离线偏好算法，而同传论文 `arXiv:2610.35042` 初版虽曾叫 `SimPOTrans`，现已更名为 **SimEvolve**，两者毫无关联。

<a name="sec-12-3-3"></a>

### 12.3.3 KTO 非配对前景理论偏好与损失厌恶

线上语音客服与 TTS 日志里，最容易拿到的是海量**孤立二元反馈**（用户给一条破音点踩，或给一条自然回答点赞），很难凑齐同一句话的胜负双版本。**卡尼曼-特沃斯基优化（KTO，Ethayarajh et al., `arXiv:2402.01306`）** 借前景理论的**损失厌恶**——听众对一次刺耳破音的反感远大于对一次正常发音的愉悦——直接用孤立单条标签 $(x, y, s \in \{+1, -1\})$ 完成对齐：

$$
\mathcal{L}_{\mathrm{KTO}}(\theta)
= \mathbb{E}_{(x, y, s)}\!\left[
\mathbb{I}[s=+1]\,\lambda_D\!\left(1 - \sigma\!\left(\beta_{\mathrm{KTO}}(r_{\mathrm{KL}} - z_0)\right)\right)
+ \mathbb{I}[s=-1]\,\lambda_U\!\left(1 - \sigma\!\left(\beta_{\mathrm{KTO}}(z_0 - r_{\mathrm{KL}})\right)\right)
\right]
\tag{12-12}
$$

其中 $r_{\mathrm{KL}} = \ln\frac{\pi_\theta(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}$ 为单条对数似然比，$z_0 = \max(0, \operatorname{sg}(\mathbb{E}[r_{\mathrm{KL}}]))$ 为带停梯度（`sg`）的同批平均及格线，$\beta_{\mathrm{KTO}} \in [0.1, 0.5]$ 为温控系数，$\lambda_D = 1.0$、$\lambda_U = 1.33$ 为正例增益与负例厌恶权重。

**三句人话吃透 KTO**：① **$z_0$ 当及格线**（必须停梯度，否则优化器会虚抬 $z_0$ 偷懒）；② **括号反减统一方向**（正例求 $r_{\mathrm{KL}} - z_0$ 越大越好，负例求 $z_0 - r_{\mathrm{KL}}$ 越大越好，即把坏样本概率压得越低越好）；③ **有界抗噪 + `1.33×` 重罚破音**（损失封顶在 $[0, \lambda]$，极端误标日志梯度自动滑向 `0`，同时对点踩负例施加多出三分之一的厌恶惩罚）。

在 `E12-10`（$\beta_{\mathrm{KTO}}=0.2, z_0=0.25$）中，获赞正例单条损失 `0.46`，点踩破音挂 `1.33` 权重达 `0.58`。生产落地须把正负有效权重比 $\frac{\lambda_D n_D}{\lambda_U n_U}$ 锁在 **`[1, 4/3]`** 安全带内防单边塌缩。在音频扩展方面，token 级 **TKTO**（`2510.05799`）在日语歧义发音实验中将 CER 相对压低 `54%`；针对主观评分方差与多目标平衡的代表工作还包括 **UNO**（`2406.00654`）、**RIO**（`2407.02243`）与 **MPO**（`2509.00685`）。

![图157 DPO 音频时长缩放导致隐式奖励边界翻号陷阱对比 SimPO 长度不变边界与 KTO 损失厌恶曲线](../figures/fig157_ch10_dpo_duration_bias_simpo_kto.png)

**三步读懂图 157**：① 左栏 `(a)` 展示同一对好坏语音随“胜/败长度比”拉大时的边距走势——DPO 曲线在长度比刚超 `1.23×` 就跌穿零线翻号，拖得越长罚得越惨；② 绿色 SimPO 曲线全程拉成水平直线，稳稳钉在 `+0.20` 彻底免疫时长差；③ 右栏 `(b)` 直观呈现前景理论的非对称性——同等偏离下，红色负例曲线（$\lambda_U = 1.33$）始终高于蓝色正例曲线（$\lambda_D = 1.0$），对破音错读施加更严厉的抑制。

#### 一页横向选型速查：`DPO / SimPO / KTO`

| 算法 | 数据形态 | 是否需 $\pi_{\mathrm{ref}}$ | 长度偏置与关键红线 | 最适音频落地场景 |
|---|---|---|---|---|
| **DPO**（式 `12-9`） | 成对胜负 $(x, y_w, y_l)$ | 需要（显存翻倍） | 时长差超 `1.25×` 易翻号；须配等长采样或胜者 NLL 锚定 | 时长相近的韵律稳态微调、情感强弱排序 |
| **SimPO**（式 `12-11`） | 成对胜负 $(x, y_w, y_l)$ | **免 $\pi_{\mathrm{ref}}$**（省半显存） | **零长度偏置**；无 KL 锚定，须控学习率早停 | 长短悬殊口语对话、显存吃紧的多模态离线对齐 |
| **KTO**（式 `12-12`） | 孤立单条 $(x, y, \pm 1)$ | 需要 | 抗误标强；须对 $z_0$ 停梯度并锁 $\frac{\lambda_D n_D}{\lambda_U n_U}\in[1, 4/3]$ | 线上客服/TTS 零散点赞点踩日志的破音修复 |

<a id="omni-mini-8a"></a>

> **Omni-Mini 零 GPU 贯通站 8a / 9（Day 12 · 文本回放膝点与 DPO 梯度）**
> 承接[站 7](10_voice-agent-engineering.md#omni-mini-7)，运行 `.venv/bin/python -m codes.chapters.ch10.chapter10_experiments --exercise E12-02` 与 `--exercise E12-08` 复现回放膝点与 DPO 边距；动手填空在 `codes/chapters/ch10/student/stubs.py` 完成 `todo_e10_02_text_replay_pareto` 与 `todo_e10_08_dpo_margin_and_grad` 并用 `--mode student --check-student` 验收，随后前往[第 13 章 · 站 8b](13_audio-reinforcement-learning.md#omni-mini-8b)。

---

<a name="sec-12-4"></a>

## 12.4 失效边界、微调框架速查与动手实战

<a name="sec-12-4-1"></a>

### 12.4.1 本章核心机制的五条可证伪失效边界总账

1. **全参回放不足**：相同更新步数下须分别对比数学、格式遵循与音频三套验证集；全参 SFT 低回放（`< 10%`）在长步数下极易触发严重语言遗忘。
2. **多流码本等权**：8 层 RVQ 音频若不给第 1 层语义码本提权（如 `10 : 1`），高熵残差会吞噬近九成梯度导致漏词吞字。
3. **打包漏传 `cu_seqlens`**：未配块对角掩码与分段位置重置直接拼接多条对话，会引发跨话语音色与底噪串味。
4. **DPO 时长分布失衡**：未控长度比直接跑 DPO 会把自然长句翻号压成快进播报腔，上线前必用同内容不同语速对照集核验停顿分布。
5. **KTO 权重失衡或未停梯度**：批次有效正负权重比偏离 `[1, 4/3]` 或漏加 `sg(z_0)`，训练会出现单边塌缩与发声失真。

<a name="sec-12-4-2"></a>

### 12.4.2 离线微调框架速查与可运行工作坊

工程框架版本号与支持模型矩阵动态更新于[全景生态看板](../site/ecosystem.html#tab-repos)，端到端数据清洗、文本回放与轻量 LoRA 实战请直接打开随仓工作坊 **[`workshops/03_omni_sft_data_and_lora/`](../workshops/README.md)**（内含可运行脚本 `curate_audio_pipeline.py`、`tiny_projector_replay.py` 与 `run_sft_workflow.py`），多卡 YAML 配方见 [HB-03 §2](../codes/chapters/ch00/research/03_training_sft_and_rl_recipes.md#sec-2) 与 [HB-07 营 3](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md#ws-03)：

| 离线训练框架 | 核心定位 | 适用起点 |
|---|---|---|
| **`ms-swift`** | 原生覆盖 Qwen2.5/3-Omni、MiniCPM-o 等全模态 SFT / DPO / SimPO / KTO | 多卡全模态对齐最快落地 |
| **`LLaMA-Factory`** | 统一 YAML 与 WebUI 入口，覆盖 LoRA / QLoRA / DPO / SimPO / KTO | 中小算力科研复现与单卡快速消融 |
| **`TRL`** | Hugging Face 轻量 Trainer 族，便于魔改自定义损失掩码 | 自定义多流掩码与偏好变体实验 |
| **`Lhotse` + `SLAM-LLM`** | 百万小时 Shar 分片、动态分桶与模块化语音适配器套件 | 数据预处理层与轻量化音频编码器消融 |

**随仓实战工作坊导航（[`workshops/03_omni_sft_data_and_lora/`](../workshops/README.md)）**：该目录把第 11～12 章的数据质检、文本回放与轻量 LoRA 串联成零 GPU 可运行闭环，直接按以下三步跑通：

| 脚本路径（`workshops/03_omni_sft_data_and_lora/src/`） | 核心工程动作 | 对应本章知识点与验收信号 |
|---|---|---|
| `curate_audio_pipeline.py` | 执行削波/重叠/DNSMOS 质量门禁与四层许可审查 | 对应第 11 章 §11.2–§11.3 与本章 §12.2.1，确认拒集无误杀与零非商混入 |
| `tiny_projector_replay.py` | 对比 `0%` 零回放与 `50%` 纯文本回放的跨模态投影器/LoRA 训练 | 对应 §12.1.2–§12.1.3，直观验证文本保留率与音频精度的拔河权衡 |
| `run_sft_workflow.py` | 一键串联清洗、分片打包、回放训练与离线指标验收 | 对应 §12.2–§12.4，上线前输出同内容不同语速对照集的停顿与时长检查报告 |

**DPO / SimPO 上线前最小听测与分布核查清单**：

- **同内容变速对照**：准备 20 句同文本的“自然语速 + 合理换气”与“急促快读”对照音频，检查对齐后模型给自然长句的平均对数似然与抽样时长分布，确认未出现语速异常加快或吃字吞停顿；
- **胜者绝对似然监控**：跑 DPO 时监控胜出句 $\ln\pi_\theta(y_w\mid x)$ 的趋势，若胜败同步大幅下滑，立刻加大胜者 NLL 锚定权重或调小学习率；
- **纯文本回归抽检**：每一轮偏好或 SFT 检查点都跑一次纯文本数学与格式遵循回归集，确认语音税与灾难性遗忘被锁在业务红线内。

### 配套动手微玩具与独立习题册（E12-01 ～ E12-10，共 10 题）

> 为保持主干正文聚焦核心原理、避免题干下方直接剧透解答，本章全部 **10 道零 GPU 分阶练习（E12-01 ～ E12-10）**收录于《卷三》配套习题册。
>
> - **端到端可运行工作坊**：进入 [`workshops/03_omni_sft_data_and_lora/`](../workshops/README.md) 跑通数据质检、投影器对齐与 `50%` 文本回放全流程；也可运行 `.venv/bin/python scripts/omni_lab.py toy 08` 体验分布保持微玩具。
> - **打开本章完整习题与分步解析**：[第 12 章 · 多模态指令微调、反遗忘防线与离线偏好优化 · 配套习题册（10 题）](../exercises/ex12_multimodal-sft-and-preference.md)
> - **按题号一键校验学生填空**：`.venv/bin/python scripts/omni_lab.py check E12-02` 或 `check ch12`

> **三句接力棒（带进第 13 章）**
> 1. **本章已交付**：五道反遗忘防线、语义优先的多流 SFT 掩码、零串味 `varlen` 打包，以及免疫长语音翻号的 SimPO/KTO 离线偏好对齐。
> 2. **带去下一章的资产**：一颗能听懂复杂格式指令、不丢文本智商、且在离线偏好对上发音稳健的音频 SFT 策略起点 $\pi_{\mathrm{ref}}$。
> 3. **第 13 章要解的悬念**：静态离线日志永远有天花板——如果我们要直接把不可微的词错率 WER、说话人相似度或全双工打断时机拿来在线强化，为什么跑了一晚 WER 压到 `3%` 的模型，一戴耳机却成了“机场念经机器人”？

## 原始资料与延伸阅读

1. **多模态 SFT、指令遵循与防遗忘**：Żelasko et al. (2021), *Lhotse* ([arXiv:2110.12561](https://arxiv.org/abs/2110.12561)); Tang et al. (2023), *SALMONN* ([arXiv:2310.13289](https://arxiv.org/abs/2310.13289)); He et al. (2024), *Emilia* ([arXiv:2407.05361](https://arxiv.org/abs/2407.05361)); Xie & Wu (2024), *VoiceAssistant-400K* ([arXiv:2408.16725](https://arxiv.org/abs/2408.16725)); Fang et al. (2024), *InstructS2S-200K* ([arXiv:2409.06666](https://arxiv.org/abs/2409.06666)); Défossez et al. (2024), *Moshi* ([arXiv:2410.00037](https://arxiv.org/abs/2410.00037)); Held et al. (2024), *DiVA* ([arXiv:2410.02678](https://arxiv.org/abs/2410.02678)); Chen et al. (2024), *VoiceBench* ([arXiv:2410.17196](https://arxiv.org/abs/2410.17196))。
2. **全模态防遗忘基座与指令标尺**：Wang et al. (2024), *Freeze-Omni* ([arXiv:2411.00774](https://arxiv.org/abs/2411.00774)); Zeng et al. (2024), *GLM-4-Voice* ([arXiv:2412.02612](https://arxiv.org/abs/2412.02612)); Abouelenin et al. (2025), *Phi-4-Multimodal* ([arXiv:2503.01743](https://arxiv.org/abs/2503.01743)); Xu et al. (2025), *Qwen2.5/3-Omni* ([arXiv:2503.20215](https://arxiv.org/abs/2503.20215), [arXiv:2509.17765](https://arxiv.org/abs/2509.17765)); Xie et al. (2025), *Audio-Reasoner* ([arXiv:2503.02318](https://arxiv.org/abs/2503.02318)); Gao et al. (2025), *IFEval-Audio* ([arXiv:2505.16774](https://arxiv.org/abs/2505.16774)); Lu et al. (2025), *Speech-IFEval* & *DeSTA2.5-Audio* ([arXiv:2505.19037](https://arxiv.org/abs/2505.19037), [arXiv:2507.02768](https://arxiv.org/abs/2507.02768)); Lin et al. (2025), *VERA* ([arXiv:2509.26542](https://arxiv.org/abs/2509.26542)); Cuervo et al. (2025), *SALAD* ([arXiv:2510.13632](https://arxiv.org/abs/2510.13632)); MiMo-Audio Team (2025), *MiMo-Audio* ([arXiv:2512.23808](https://arxiv.org/abs/2512.23808)); Cui et al. (2026), *MiniCPM-o 4.5* ([arXiv:2604.27393](https://arxiv.org/abs/2604.27393))。
3. **离线偏好优化（DPO / SimPO / KTO）基础与音频扩展**：Rafailov et al. (2023), *DPO* ([arXiv:2305.18290](https://arxiv.org/abs/2305.18290)); Ethayarajh et al. (2024), *KTO* ([arXiv:2402.01306](https://arxiv.org/abs/2402.01306)); Cideron et al. (2024), *MusicRL* ([arXiv:2402.04229](https://arxiv.org/abs/2402.04229)); Zhang et al. (2024), *SpeechAlign* ([arXiv:2404.05600](https://arxiv.org/abs/2404.05600)); Majumder et al. (2024), *Tango 2* ([arXiv:2404.09956](https://arxiv.org/abs/2404.09956)); Meng et al. (2024), *SimPO* ([arXiv:2405.14734](https://arxiv.org/abs/2405.14734)); Chen et al. (2024), *UNO* ([arXiv:2406.00654](https://arxiv.org/abs/2406.00654)); Anastassiou et al. (2024), *Seed-TTS* ([arXiv:2406.02430](https://arxiv.org/abs/2406.02430))。
4. **2024–2026 细粒度音频偏好对齐**：Hu et al. (2024), *RIO* ([arXiv:2407.02243](https://arxiv.org/abs/2407.02243)); Gao et al. (2024), *Emo-DPO* ([arXiv:2409.10157](https://arxiv.org/abs/2409.10157)); Luo et al. (2025), *OpenOmni* ([arXiv:2501.04561](https://arxiv.org/abs/2501.04561)); *FPO* ([arXiv:2502.02950](https://arxiv.org/abs/2502.02950)); *INTP* ([arXiv:2505.04113](https://arxiv.org/abs/2505.04113)); Huang et al. (2025), *Step-Audio-AQAA* ([arXiv:2506.08967](https://arxiv.org/abs/2506.08967)); Xia et al. (2025), *MPO* ([arXiv:2509.00685](https://arxiv.org/abs/2509.00685)); *ARDM-DPO* ([arXiv:2509.18928](https://arxiv.org/abs/2509.18928)); Kotoge et al. (2025), *TKTO* ([arXiv:2510.05799](https://arxiv.org/abs/2510.05799)); Tu et al. (2025), *UltraVoice* ([arXiv:2510.22588](https://arxiv.org/abs/2510.22588)); *Step-Audio-EditX* ([arXiv:2511.03601](https://arxiv.org/abs/2511.03601)); Tan et al. (2026), *SimEvolve*（原名 `SimPOTrans`，[arXiv:2610.35042](https://arxiv.org/abs/2610.35042)）。
