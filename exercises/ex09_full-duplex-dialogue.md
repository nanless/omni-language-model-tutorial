# 配套习题册 · 第 9 章 · 全双工对话、轮次预测与自然打断

🌐 **简体中文** ｜ [English](../exercises_en/ex09_full-duplex-dialogue.md)

> 本分册为 [第 9 章 · 全双工对话、轮次预测与自然打断](../chapters/09_full-duplex-dialogue.md) 的独立配套习题册，收录本章全部 **18** 道零 GPU 练习与分层解析（`E09-01`–`E09-18`），归入《卷三：习题解析、微玩具与速查手册》，与主干正文分册编排便于对照查验。
>
> - **返回主干正文**：[第 9 章 · 全双工对话、轮次预测与自然打断](../chapters/09_full-duplex-dialogue.md)
> - **一键核验填空**：`.venv/bin/python scripts/omni_lab.py check ch09`
> - **运行全章实验核**：`.venv/bin/python scripts/omni_lab.py run ch09 --list`

---

### 9.5.3 18 道零 GPU 练习（E09-01 ～ E09-18）

全章 18 道练习由纯 NumPy 零 GPU 脚本实现（核文件 [`duplex_state_machine.py`](../codes/chapters/ch11/core/duplex_state_machine.py) 与 [`vad_eot_hangover.py`](../codes/chapters/ch11/core/vad_eot_hangover.py)），在仓库根目录推荐优先使用 `omni_lab.py` 按现行题号单题追踪运行（`0.5 s` 内可一次性验真全部数值与 10 段立体声试听）：

```bash
# 主推：按现行题号单题运行并打印分步追踪（自动映射至 ch11 代码包）
.venv/bin/python scripts/omni_lab.py run E09-05 --trace
# 全章 18 题一键汇总与 10 段立体声试听校验
.venv/bin/python scripts/omni_lab.py run ch09
.venv/bin/python -m codes.chapters.ch11.chapter11_experiments
.venv/bin/python -m codes.chapters.ch11.examples.generate_ch11_audio --check
```

正文直接列出 **5 道核心必做题**（涵盖尾挂延迟税、投机预生成、五态状态机、AEC 救场与幻影上下文回滚，其中 `E09-04`、`E09-07`、`E09-08` 题干已内嵌自包含物理算式，无需先翻第 10 章）；其余 **13 道拓展与进阶练习**折叠在文末抽屉中按需演练：

| 四阶学习路线 | 题号分布 | 训练重点 |
|---|---|---|
| **第一阶 · 热身直觉** | `E09-02`、`E09-04`（正文）；`E09-01`、`E09-09`（拓展） | 200 ms TRP 节拍、VAD 尾挂税、投机预生成与 L0～L2 延迟地板 |
| **第二阶 · 核心门控** | `E09-05`、`E09-08`（正文）；`E09-03`、`E09-06`（拓展） | 五态 FSM、幻影上下文截断、自适应 EOT 与重叠分流 |
| **第三阶 · 架构仿真** | `E09-07`（正文）；`E09-10`、`E09-13`～`E09-16`（拓展） | NLMS AEC（`~30 dB` 级 ERLE）、Moshi、TDM、SyncLLM 与 FDB 前沿 |
| **第四阶 ★ · 前沿合规** | `E09-11`、`E09-12`、`E09-17`、`E09-18`（拓展） | KV 钉住与 `440 Hz` 哨兵、CTMC 矩阵指数、VAP 256 态与四层许可 |

<a id="e09-02"></a>

#### E09-02：`[核心 · 纸笔+零 GPU]` 声学 VAD 施密特迟滞与尾挂延迟税的刚性权衡

一条 $61$ 帧（帧移 $H_{\mathrm{ms}} = 20\ \mathrm{ms}$）语音概率序列依次包含：有效语音、$80\ \mathrm{ms}$（4 帧）塞音闭阻微断、续音、$240\ \mathrm{ms}$（12 帧）句中犹豫停顿、末尾语音与 $300\ \mathrm{ms}$ 最终静音。运行 `.venv/bin/python scripts/omni_lab.py run E09-02 --trace`（高门限 `0.65`、低门限 `0.35`、起音 `2` 帧），在 $N_{\mathrm{hang}} \in \{1, 5, 13\}$ 下统计触发端点数，并按式 (9-6) 计算尾挂延迟税。

> **做前直觉预判**：要跨过 `12` 帧犹豫停顿，尾挂帧数必须严格多加 `1` 帧（`13` 帧），对应每句尾端固定多付超 `250 ms` 冷场税。

<details>
<summary>提示 / 关键一步 / 最终答案</summary>

- **提示**：尾挂窗须**严格大于**间隙帧数才不会倒数归零误切（塞音占 4 帧，犹豫占 12 帧）。
- **最终答案**：① $N_{\mathrm{hang}} = 1 \implies \Delta_{\mathrm{hang}} = \mathbf{20.0\ \mathrm{ms}}$，误切为 **`3`** 段；② $N_{\mathrm{hang}} = 5 \implies \mathbf{100.0\ \mathrm{ms}}$，跨过塞音但仍在犹豫处切为 **`2`** 段；③ $N_{\mathrm{hang}} = 13 \implies \mathbf{260.0\ \mathrm{ms}}$，收敛为 **`1`** 个完整端点，代价是每句尾端必多等 `260.0 ms`（常见误区是取 $N_{\mathrm{hang}}=12$，第 12 帧恰扣至 `0` 触发误切）。

</details>

<a id="e09-04"></a>

#### E09-04：`[核心 · 纸笔手算]` 投机预生成（`EagerEndOfTurn`）延迟收益与算力账本

某流式端点检测器在最终确认前 $\Delta_{\mathrm{eager}} = 180.0\ \mathrm{ms}$ 提前启动 LLM 投机预生成，已知 LLM 首 token 延迟 $T_{\mathrm{TTFT}} = 200.0\ \mathrm{ms}$；若用户续说须作废的投机预算为 $N_{\mathrm{spec}} = 12$ token（常规单轮回复 $N_{\mathrm{turn}} = 60$ token）。依据以下两条自包含物理算式（服务端完整分析另见第 10 章 §10.2.3）：

- 期望延迟节省：$\mathbb{E}[\Delta T_{\mathrm{save}}] = p_{\mathrm{hit}}\min\!\big(\Delta_{\mathrm{eager}},\, T_{\mathrm{TTFT}}\big)$；
- 期望额外算力浪费占比：$W_{\mathrm{spec}} = (1 - p_{\mathrm{hit}})\cdot (N_{\mathrm{spec}} / N_{\mathrm{turn}})$。

分别核算命中率 $p_{\mathrm{hit}} = 0.78$ 与 $p_{\mathrm{hit}} = 0.50$ 时的期望延迟节省与算力浪费占比（运行 `.venv/bin/python scripts/omni_lab.py run E09-04 --trace`）。

> **做前直觉预判**：高命中率（`78%`）时能省掉超 `140 ms` 首字延迟，而作废的短预生成仅占全轮 `20%`，整体额外算力浪费应压在 `5%` 以内。

<details>
<summary>提示 / 关键一步 / 最终答案</summary>

- **关键一步**：单次命中可隐藏上限 $\min(180.0, 200.0) = 180.0\ \mathrm{ms}$；单次误判作废占比 $12/60 = 20.0\%$。
- **最终答案**：$p_{\mathrm{hit}} = 0.78$ 时节省 **`140.4 ms`**（超 `140 ms` 体感提速）、浪费 **`4.4%`**（不足 `5%` 额外算力）；$p_{\mathrm{hit}} = 0.50$ 时节省 **`90.0 ms`**、浪费 **`10.0%`**。常见误区是在 $\Delta_{\mathrm{eager}} > T_{\mathrm{TTFT}}$ 时忘了取 $\min$ 而虚报节省。

</details>

<a id="e09-05"></a>

#### E09-05：`[核心 · 纸笔+零 GPU]` Lu 等人五态全双工 FSM 对比朴素二态 VAD 轨迹

在 `22` 拍（$t = 0\dots 21$，`80 ms`/帧）对话轨迹上运行 `.venv/bin/python scripts/omni_lab.py run E09-05 --trace`，依次安排：`320 ms` 犹豫停顿（$p_{\mathrm{eot}} = 0.20$）、完整句交权（$p_{\mathrm{eot}} = 0.88$）、播报期 `240 ms` 轻声回馈（$p^{\mathrm{int}} = 0.18$）及连续强打断（$p^{\mathrm{int}} = 0.85$，确认门限 $K_{\mathrm{int}} = 2$）。对比式 (9-3)～(9-4) 五态机与朴素二态 VAD 的出错次数。

> **做前直觉预判**：五态机靠 `WAIT` 与 `DUAL` 缓冲应做到犹豫 `0` 误抢、回馈不断流，而强插须连满 `2` 帧才在 $t=20$ 触发清队列退让。

<details>
<summary>提示 / 关键一步 / 最终答案</summary>

- **最终答案**：五态机完整覆盖 `IDLE / LISTEN / WAIT / SPEAK / DUAL`，在犹豫期达成 **`0` 次误抢**（$c^{\mathrm{wait}}=4 < 8$），在回馈期完成 **`1` 次回馈穿越续说**（$c^{\mathrm{ov}}=3 \le 6,\ c^{\mathrm{int}}=0$），在 $t=20$（$c^{\mathrm{int}}=2$）触发 **`1` 次退让回滚**；朴素二态 VAD 出现 **`2` 帧犹豫误抢**与 **`1` 次回馈骤停**。把 `bargein_confirm_frames` 降为 `1` 虽快 `80 ms`，但偶发单帧杂音易误断。

</details>

<a id="e09-07"></a>

#### E09-07：`[核心 · 零 GPU 仿真]` 扬声器回声自打断环路与 NLMS AEC 救场

在 `16 kHz`、`1.60 s` 多径房间模型（种子 `907`，直达延迟 `18` 样点、增益 `0.42` + 两条反射；远端播报 `[0.05, 1.55] s`，近端用户 `1.05 s` 真打断）上运行 `simulate_echo_self_interruption`，串联带双讲检测（DTD）冻结的 `48` 抽头 NLMS 消除器（$\mu_{\mathrm{step}} = 0.60,\ \varepsilon = 10^{-4}$）。依据以下两条自包含物理算式（客户端冷启动分析另见第 10 章 §10.3.3）：

- 残差与 NLMS 权更新：$e[n] = d[n] - \mathbf{w}^\top[n]\mathbf{x}[n]$，$\mathbf{w}[n+1] = \mathbf{w}[n] + \frac{\mu_{\mathrm{step}}}{\|\mathbf{x}[n]\|_2^2 + \varepsilon} e[n]\mathbf{x}[n]$（双讲触发时冻结 $\mathbf{w}$）；
- 纯回声窗抵消深度：$\mathrm{ERLE} = 10\log_{10}\!\big(\mathbb{E}[d^2[n]] / \mathbb{E}[e^2[n]]\big)$；
- 符号对应：$d[n]$ 为麦克风近端采样，$\mathbf{x}[n]\in\mathbb{R}^L$ 为扬声器远端参考向量（$L=48$ 抽头），$\mathbf{w}[n]\in\mathbb{R}^L$ 为自适应滤波权向量，$e[n]$ 为抵消后残差信号。

对比开启 AEC 前后在纯回声段 `[0.35, 1.00] s` 的虚假自打断帧数、ERLE 及真打断段检出帧数（帧移 `20 ms`，VAD 门限 `0.60`，运行 `.venv/bin/python scripts/omni_lab.py run E09-07 --trace`）。

> **做前直觉预判**：无 AEC 时远端播音漏入麦克风必然把整段纯回声窗几乎全判成自打断；开启 DTD-NLMS AEC 后虚假自打断应清零且真插话不受伤。

<details>
<summary>提示 / 关键一步 / 最终答案</summary>

- **提示**：纯回声段需迅速收敛压平漏声；`1.05 s` 用户真开口时 DTD 必须立刻冻结权重，防止把人声当误差抵消。
- **最终答案**：无 AEC 时纯回声段触发 **`32` 帧虚假自打断**；开启 DTD-NLMS AEC 后纯回声段取得 **`27.76 dB` ERLE**，虚假自打断清零至 **`0` 帧**，并在 `[1.09, 1.42] s` 完整保留 **`15` 帧**真打断检出。

</details>

<a id="e09-08"></a>

#### E09-08：`[核心 · 纸笔手算]` 快于实时合成的幻影上下文陷阱与实播截断回滚

流式 TTS 以 $\mathrm{RTF} = 0.15$ 合成一条含 `18` 个英文词、总时长 $T_{\mathrm{audio}} = 8{,}000.0\ \mathrm{ms}$ 的播报；前 `5` 词截止于 `1,980 ms`，第 `6` 词中点位于 `2,090 ms`。用户在 $t_{\mathrm{barge}} = 2{,}000.0\ \mathrm{ms}$ 打断，清缓冲耗时 $t_{\mathrm{flush}} = 80.0\ \mathrm{ms}$。依据以下两条自包含物理算式（客户端截断协议另见[第 10 章 §10.3.2](../chapters/10_voice-agent-engineering.md#sec-10-3-2)）：

- 合成墙壁耗时与实播截断时刻：$T_{\mathrm{wall}} = T_{\mathrm{audio}} \cdot \mathrm{RTF}$，$t_{\mathrm{end}} = t_{\mathrm{barge}} + t_{\mathrm{flush}}$；
- 词中点已听判据：词起止 $[t_m^{\mathrm{start}}, t_m^{\mathrm{end}}]$ 满足 $\frac{1}{2}(t_m^{\mathrm{start}} + t_m^{\mathrm{end}}) \le t_{\mathrm{end}}$ 记为已听保留，否则作为幻影词裁除。

计算合成墙壁耗时、截断时刻 $t_{\mathrm{end}}$、已听词数、裁除幻影词数与防污染比例（运行 `.venv/bin/python scripts/omni_lab.py run E09-08 --trace`）。

> **做前直觉预判**：`RTF = 0.15` 让 8 秒音频在 `1.2 s` 就全算完，而用户在 `2 s` 打断时其实只听了不到三分之一，未回滚的历史污染应高达七成左右。

<details>
<summary>提示 / 关键一步 / 最终答案</summary>

- **最终答案**：合成墙壁耗时 $T_{\mathrm{wall}} = 8{,}000.0 \times 0.15 = \mathbf{1{,}200.0\ \mathrm{ms}}$（比打断早 `800 ms` 即算完入队）；实播截断时刻 $t_{\mathrm{end}} = 2{,}000.0 + 80.0 = \mathbf{2{,}080.0\ \mathrm{ms}}$；前 **`5` 词**保留，自第 `6` 词（`2,090 > 2,080 ms`）起 **`13` 词**为未听幻影词，截断回滚共防止 $13/18 = \mathbf{72.22\%}$ 历史污染。

</details>

<details>
<summary>拓展练习（13 题）：TRP、EOT、重叠、架构与前沿（E09-01/03/06/09–18）</summary>

<a id="e09-01"></a>

#### E09-01：`[热身 · 纸笔+零 GPU]` 人类 TRP 轮次间隔分布与 Levinson 认知悖论

在 $N = 2{,}000$ 轮模拟间隔（种子 `901`，`25 ms` 分箱）上运行 `simulate_human_trp_gap_stats`，统计众数、中位数、负偏移重叠占比与 $[0, 400]\ \mathrm{ms}$ 占比；按式 (9-1)～(9-2) 求 $T_{\mathrm{plan}}=600.0\ \mathrm{ms},\ T_{\mathrm{init}}=0,\ \Delta_{\mathrm{TRP}}=200.0\ \mathrm{ms}$ 时的提前量。

- **参考答案**：众数 **`212.5 ms`**、中位数 **`190.5 ms`**、`0～400 ms` 占 **`77.0%`**（`0.7700`）、负偏移占 **`12.95%`**（`0.1295`）；前瞻提前量 $T_{\mathrm{lead}} = 600.0 - 200.0 = \mathbf{400.0\ \mathrm{ms}}$（占规划总耗时 **`66.67%`**；若规划升至 `800 ms` 则升至 `75%`）。

<a id="e09-03"></a>

#### E09-03：`[核心 · 纸笔+零 GPU]` 固定声学静音计时对比语义/韵律自适应 EOT

按式 (9-7) 取 $\tau_{\min}=180\ \mathrm{ms},\ \tau_{\max}=1{,}200\ \mathrm{ms},\ \gamma=1.5,\ p_{\mathrm{eot}}=0.65 p_{\mathrm{sem}}+0.35 p_{\mathrm{pros}}$：手算完整问句（`0.90, 0.85`，静音 `320 ms`）与句中犹豫（`0.15, 0.20`，静音 `420 ms`）的超时与触发；在 $N=400$ 样本（种子 `903`，`evaluate_vad_vs_eot_roc`）对比固定 `400 ms` 计时与自适应 EOT。

- **参考答案**：完整问句 $p_{\mathrm{eot}}=0.8825 \implies \tau_{\mathrm{end}}=\mathbf{221.08\ \mathrm{ms}}$（`320 >= 221.08` 触发接话）；句中犹豫 $p_{\mathrm{eot}}=0.1675 \implies \tau_{\mathrm{end}}=\mathbf{954.78\ \mathrm{ms}}$（`420 < 954.78` 继续等）。`400` 样本上固定计时 `AUC = 0.5895`、误截断 **`59.5%`**；自适应 EOT 达 **`AUC = 0.9918`**、误截断 **`3.0%`**，全部 `200` 个完整句平均配置窗 **`269.69 ms`**（实触发 `182` 条均 **`261.19 ms`**）。

<a id="e09-06"></a>

#### E09-06：`[核心 · 纸笔手算]` 系统播报期四类重叠声学事件的联合判别

依式 (9-5)（阈值 `0.55`，前置门控 $\eta_{\mathrm{harm}} < 0.35 \to 0.05$、$\mathrm{SNR} < 3.0\ \mathrm{dB} \to 0.15$）判别四例：① 轻声回馈（`280 ms, 7.0, 0.92, 14.0 dB, 0.80`）；② 强力打断（`520 ms, 18.0, 0.05, 16.0 dB, 0.82`）；③ 远场旁白（`900 ms, 1.2 dB, 0.72`）；④ 咳嗽噪声（`190 ms, 22.0, 15.0 dB, 0.18`）。

- **参考答案**：① **`0.0801`**（回馈词，保持双工续说）；② **`0.8554`**（真打断，退让并回滚）；③ **`0.15`**（SNR 拦截，旁白忽略）；④ **`0.05`**（谐波度拦截，瞬态噪声忽略）。

<a id="e09-09"></a>

#### E09-09：`[热身 · 纸笔手算]` L0 ～ L2 全双工架构的端到端延迟地板账本

求和对比：① 典型 L0（`20+35+180+140+180+60+120+50`）；② 投机 L0（`20+25+90+60+95+30+65+40`）；③ L1 边车（`80+120+110+60`）；④ L2 Moshi（`12.5 Hz`, $\Delta_a=1$, 加 `40.0 ms` 开销）。求各延迟及 L0 与 L2 预算比。

- **参考答案**：典型 L0 **`785.0 ms`**、投机 L0 **`425.0 ms`**、L1 **`370.0 ms`**、L2 Moshi 理论 **`160.0 ms`** / 预算 **`200.0 ms`**；预算加速比 $785.0 / 200.0 = \mathbf{3.925\times}$。

<a id="e09-10"></a>

#### E09-10：`[实验 · 纸笔+零 GPU]` Moshi 12.5 Hz 双流偏移延迟与链式分解

在 Moshi（`12.5 Hz`、每路 `8` 码本、`2,048` 词表）按式 (9-11)～(9-14) 核算 $\Delta_a\in\{1,2\}$ 理论延迟、单路码率、总流数，并运行 `moshi_rq_step_probabilities`（种子 `910`）检验链式残差。

- **参考答案**：$\Delta_a=1 \Rightarrow \mathbf{160.0\ \mathrm{ms}}$、$\Delta_a=2 \Rightarrow \mathbf{240.0\ \mathrm{ms}}$；单路码率 **`1,100 bps`**（`1.1 kbps`），并发总流 **`17`** 路；文本对数概率 `-5.86064941` 加 8 码本和 `-21.88616320` 得 `-27.74681261`，联合残差精确 **`0.0`**。

<a id="e09-11"></a>

#### E09-11：`[挑战 ★ · 零 GPU]` PersonaPlex 永久 KV 钉住对比 FIFO 滑窗淘汰

在 $W=64,\ S_p=16,\ d_h=32$（种子 `911`，`personaplex_kv_pinning_attention`）下，按 §9.3.3 的 PersonaPlex KV 钉住与滑窗 FIFO 注意力机制对比 $t\in\{24, 63, 80, 239\}$ 的提示注意力质量与人设余弦。

- **参考答案**：窗内 $t=24, 63$ 相同（注意力 `0.718616 / 0.302610`，余弦 `0.978935 / 0.870378`）；越窗 $t=80, 239$ 时 FIFO 注意力归 **`0.0`**、余弦跌至 **`-0.121553` / `0.014141`**，KV 钉住保持 **`0.323659` / `0.271385`**，余弦维持 **`0.865233` / `0.877110`**（第 `64` 步剩 15 槽、第 `79` 步全逐出；若钉住 56 槽则对话仅余 8 槽）。

<a id="e09-12"></a>

#### E09-12：`[挑战 ★ · 零 GPU]` PersonaPlex 440 Hz 纯正弦用户哨兵频谱分离度

在 `16 kHz`、`0.32 s` 下运行 `personaplex_440hz_sentinel_separation`（种子 `912`），按 §9.3.3 的 `440 Hz` 预填哨兵定义计算 `440 Hz` 纯正弦、高斯底噪（$\sigma=0.003$）与 `130 Hz` 谐波语音的窄带能量集中度 $C_{440}$、谱平坦度 $\mathrm{SF}$ 与教学门控抢话概率（$z=1.8-4\min(r/0.15,1)-5.2C_{440}$）。

- **参考答案**：`440 Hz` 哨兵 $C_{440}=\mathbf{0.999999},\ \mathrm{SF}=\mathbf{0.000000}$、概率 **`0.000611`**；底噪 $C_{440}=0.003730,\ \mathrm{SF}=0.574560$、概率 **`0.845765`**；谐波语音 $C_{440}=0.000272,\ \mathrm{SF}=0.033996$。注意幅度与频谱同时变化，不能全归因于频率。

<a id="e09-13"></a>

#### E09-13：`[核心 · 纸笔手算]` MiniCPM-o 4.5 Omni-Flow 1 Hz 主动 TDM 账本

按式 (9-19) 设每 `1.0 s` 感知包 `64+10+2=76` token，后接 `1` 门控；`SPEAK` 另加 `5` 文本 token 并异步产出 `25` FSQ token。求 `[LISTEN, LISTEN, SPEAK, SPEAK, LISTEN, SPEAK]` 6 秒总 KV、FSQ 及 `50%` 占空比每分钟增速。

- **参考答案**：`LISTEN` 片 `77`、`SPEAK` 片 `82` KV token；6 秒共 **`477` KV token** 与 **`75` FSQ token**；`50%` 占空比均值 `79.5 tok/s`，折合 **`4,770.0` token/min**。

<a id="e09-14"></a>

#### E09-14：`[核心 · 纸笔手算]` SyncLLM 同步分块前瞻与广域网 RTT 吸收界

设 $T_c=200.0\ \mathrm{ms},\ T_{\mathrm{infer}}=45.0\ \mathrm{ms}$，按式 (9-20) 核算 $L_a\in\{1, 2\}$ 的 $\mathrm{RTT}_{\max}$ 及 `420 ms` 跨洋网欠载时长。

- **参考答案**：$L_a=1 \implies \mathrm{RTT}_{\max}=\mathbf{310.0\ \mathrm{ms}}$，`420 ms` 欠载 **`55.0 ms`**；$L_a=2 \implies \mathrm{RTT}_{\max}=\mathbf{710.0\ \mathrm{ms}}$，`420 ms` 欠载 **`0.0 ms`**。

<a id="e09-15"></a>

#### E09-15：`[核心 · 纸笔+零 GPU]` Freeze-Omni L1 零梯度侧头与 VoiceChat 并行工具减冷场

运行 `freeze_omni_l1_gate` 核验三态标签与主干梯度范数；按式 (9-21) 取 $T_{\mathrm{tool}}=1{,}400.0\ \mathrm{ms},\ T_{\mathrm{TTFP}}=180.0\ \mathrm{ms},\ T_{\mathrm{hold}}=1{,}100.0\ \mathrm{ms}$ 对比串行与并行垫话冷场。

- **参考答案**：Freeze-Omni 正确输出 `CONTINUE_LISTEN / START_SPEAK / STOP_SPEAK_BARGEIN`，主干梯度范数严格 **`0.0`**；串行冷场 **`1,580.0 ms`**，并行冷场 **`480.0 ms`**，净减 `1,100.0 ms`（削减 **`69.62%`**）。

<a id="e09-16"></a>

#### E09-16：`[核心 · 纸笔+零 GPU]` Full-Duplex-Bench 指标核算与帕累托前沿审计

本题分两步演练全双工评测：① 对 10 轮玩具记录运行 `compute_fdb_metrics`，条件为停顿抢话 `2/10`、回馈抢话 `1/10`、模型与真人回馈直方图 $P=(0.10,0.35,0.35,0.15,0.05)$ 与 $Q=(0.12,0.38,0.30,0.14,0.06)$、平滑 `9/10 @ 0.2022 s`、打断 `10/10 @ 0.37 s`、v1.5 续说 `9/10`；② 按图 49 五组数据（PersonaPlex 取实验版 `0.584, 0.070 s`）提取 `(Pause TOR, 平滑延迟)` 帕累托前沿。

- **参考答案**：① `Pause TOR = 0.20`、`BC TOR = 0.10`、`BC JSD = 0.0029`（同分布精确 `0.0`）、`Smooth TOR = 0.90`（`0.2022 s`）、`Interrupt TOR = 1.00`（`0.3700 s`）、续说率 `90.0%`；② 非支配前沿为 **`PersonaPlex-7B`** 与 **`NemotronLabs-VoiceChat-11B`**（若换发布版 `0.358, 0.170 s` 仍构成前沿但延迟退至 `170 ms`）。

<a id="e09-17"></a>

#### E09-17：`[挑战 ★ · 纸笔+零 GPU]` 四态 CTMC 轮次风险率演化

按 §9.4 四态连续时间马尔可夫链（CTMC）轮次风险模型（期望驻留时间 $1/\lambda_i$、首跳竞争风险 $q_{ij}/\lambda_i$ 与转移方程 $\dot{\mathbf{p}}=\mathbf{p}\mathbf{Q}$），设离开率 `4.5, 2.0, 2.2, 5.0 s^-1`（互静转系统 `3.0`、重叠转用户 `2.8`），从 $\mathbf{p}(0)=(1,0,0,0)$ 手算驻留与竞争风险，并运行 `ctmc_turn_hazard_evolution` 核验 $t\in\{0.10, 0.20, 0.50, 2.00\}\ \mathrm{s}$。

- **参考答案**：驻留 **`0.222222 / 0.500000 / 0.454545 / 0.200000 s`**；首跳竞争风险：系统接话 **`0.666667`**、打断获胜 **`0.560000`**（`100 ms` 内首跳系统 `0.241581` vs 时点占用 `0.218172`）。演化分布：`0.10 s` `[0.660697, 0.110862, 0.218172, 0.010270]`、`0.20 s` `[0.472378, 0.171111, 0.327806, 0.028706]`、`0.50 s` `[0.273903, 0.241990, 0.414568, 0.069540]`、`2.00 s` `[0.229548, 0.290836, 0.393325, 0.086290]`；概率守恒误差为零（机器精度级），ODE 残差 `1.45e-9`。

<a id="e09-18"></a>

#### E09-18：`[挑战 ★ · 零 GPU+合规]` VAP 256 态投影守恒与全双工商用许可筛查

① 运行 `vap_projection_probabilities`（按 §9.4 的 VAP 256 态联合概率投影，对 logits $1.1 S_{\mathrm{sys}} - 1.2 S_{\mathrm{usr}}$ 与镜像经 Softmax 归一化并汇总 Shift/Hold 概率）；② 从 6 项组件（Silero-VAD、TEN-VAD、LiveKit-Turn-Detector、Smart-Turn-v3、PersonaPlex-7B、MiniCPM-o-4.5）筛出无竞业且无平台锁死的可商用组合。

- **参考答案**：① 总和严格 **`1.000000`**；TRP 场景 $P_{\mathrm{shift}}=\mathbf{0.907412}$、$P_{\mathrm{hold}}=0.057039$（平局 `0.035549`），句中保持镜像翻转；② 剔除带非 OSI 竞业条款的 `TEN-VAD` 与绑定平台的 `LiveKit-Turn-Detector`，合规 4 项为 **`Silero-VAD`**、**`Smart-Turn-v3`**、**`PersonaPlex-7B`** 与 **`MiniCPM-o-4.5`**（另见 §9.5.2 许可表中的 `FireRedVAD` 及需审慎核查的 `OpenMDW v1.1` / `FACL` 边界）。

</details>

> **本章如果只记住 3 件事 & 下一章阅读导航**
>
> 1. **200 ms 接话靠边听边预演**：大脑规划需 `600 ms`，须提前 `400～450 ms` 并发构思；纯声学静音会陷入 `250 ms` 空可行域裂谷，须引入语义/韵律 EOT。
> 2. **五态机 + 三计数器解两难**：`WAIT` 缓冲犹豫、`DUAL` 穿越附和，连续意图与重叠封顶双保险裁决强插。
> 3. **按场景选双工时钟并守住 AEC 与实播回滚**：亚 `200 ms` 电话级选 Moshi / PersonaPlex-7B，`<12 GiB` 端侧看听选 MiniCPM-o 4.5，外放必过 AEC、打断必做实播截断或自监听。
>
> **下一章阅读导航**：进入 **[第 10 章：端到端 Voice Agent 系统工程与成本经济学](../chapters/10_voice-agent-engineering.md)**，落地 WebRTC/SIP 传输、AEC3、实播回滚与三轨账本（RL 打断校准见[第 13 章 §13.3.1](../chapters/13_audio-reinforcement-learning.md#sec-13-3-1)）。

---

## 系统设计 Capstone（CAP-09）

<a id="cap-09"></a>

#### CAP-09 `[T5 · 系统设计大题]`：`200 ms` 级全双工外放通话端到端架构选型与打断/回声闭环设计

> **回溯主章核心原理**：结合 [第 9 章 §9.2（声学 VAD、自适应 EOT 与前端防线）](../chapters/09_full-duplex-dialogue.md#sec-9-2) 与 [§9.3（旗舰全双工神经网络架构）](../chapters/09_full-duplex-dialogue.md#sec-9-3) 完成架构权衡与指标核算。

**业务场景与硬约束**：你需要为一款支持“手机外放免提 + 实时查改机票订单”的商业语音助手设计全双工通话架构，核心验收场景锚定仓内三段立体声实录（回声 [`duplex_echo_self_interrupt_stereo.wav`](../assets/audio/v2/scenes/duplex_echo_self_interrupt_stereo.wav)、回馈 [`duplex_backchannel_hold_stereo.wav`](../assets/audio/v2/scenes/duplex_backchannel_hold_stereo.wav)、强插 [`duplex_bargein_yield_stereo.wav`](../assets/audio/v2/scenes/duplex_bargein_yield_stereo.wav)）。业务提出五条硬红线：① 外放漏声 `-8 dB / +45 ms` 下纯回声段 `0` 次自打断；② 句中犹豫与口吃用户长达 `1.5 s` 的静默阻塞误截率 `< 5%`，同时正常轮次交接延迟力争逼近 `200 ms` 级；③ 弱网 `RTT = 320 ms` 与后台查单耗时 `T_tool = 1,400 ms` 下无长冷场断音；④ 同时给出**云端纯语音电话档**与 **`16 GiB` 端侧视听档**两套选型；⑤ 全栈组件须通过**四层商用许可洁净筛查**（详见 [HB-06 §3.3](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md#sec-3-3) 与 [生态看板 · 许可矩阵](../site/ecosystem.html#tab-license)）。

**请依次完成以下四项系统设计任务**：

1. **端到端系统框图与三线闭环**：画出从 `16/24 kHz` 麦克风到扬声器的完整框图，显式区分主数据实线（标清帧率 `Hz` 与张量形状）、红色急停线（`Cancel/Flush` / 子片 `<|interrupt|>` / 实播回滚）与绿色控制参考线（硬件 `AEC Ref`、`Self-Listening` 实播回注、KV Pinning 或 `AdaptDuplex` 偏置），并给出双档主干选型依据（对比 `Moshi / PersonaPlex-7B`、`Freeze-Omni`、`MiniCPM-o 4.5`、`SyncLLM`、`VoiceChat`）。
2. **延迟、KV 与弱网定量账本**：
   - 按式 `(9-14)`、`(9-19)`、`(9-20)`、`(9-21)` 分别核算：① `12.5 Hz` 双流 $\Delta_a=1$ 算法延迟地板；② `MiniCPM-o 4.5` 在 `50%` 发声占空比下每分钟主干 KV 增量；③ `SyncLLM` 在 $T_c=200\ \mathrm{ms},\ T_{\mathrm{infer}}=45\ \mathrm{ms}$ 下扛住 `RTT = 320 ms` 所需的最小前瞻块数 $L_a$；④ 并行垫话（$T_{\mathrm{TTFP}}=180\ \mathrm{ms},\ T_{\mathrm{hold}}=1{,}100\ \mathrm{ms}$）相对串行查单的冷场削减幅度。
3. **两项故障注入推演**：
   - **故障 A（外放漏声 + 未回滚幻影上下文）**：前端误把普通降噪（DeepFilterNet）当成 AEC 放在扬声器外放链路上，且后台以 `RTF = 0.15` 预合成 `8.0 s` 播报、用户在 `2.0 s` 强插打断（`t_flush = 80 ms`）时未做实播截断或自监听。请定量推演回声自打断与历史上下文污染比例（参考 `E09-07`、`E09-08`），并给出硬件边界 AEC + 实播回滚 / `Self-Listening` 闭合方案。
   - **故障 B（长通话人设逐出 + 并行查单改口幻觉）**：双流滑窗容量 $W = 2{,}048$、前缀提示 $S_p = 300$ 槽未启用 KV Pinning，通话超过 `164 s`；同时在双分支并行查单期间，后台已在查“明天航班”，用户在垫话中突然改口“等等，改周三！”。请说明两处故障如何同时爆发，并给出 `KV Pinning + 外存事实 + 后台回执参数核对` 三重防护。
4. **四层商用许可红绿灯清单**：从 `Silero VAD / FireRedVAD / TEN VAD / Smart-Turn v3 / LiveKit Turn Detector / Fish ATD / MiniCPM-o 4.5 / PersonaPlex-7B / VoiceChat (11B)` 中裁定可直接商用与须法务核准/避让的组件，并简述各自条款理由。

<details>
<summary>100 分自评 Rubric 与参考架构要点</summary>

| 评分维度 | 满分 | 核心得分细则（逐项自查） |
|---|---:|---|
| **1. 端到端闭环架构与双档选型** | **25 分** | ① 框图完整闭合 `AEC3/NLMS(+DTLN-aec)` → 施密特 VAD → 双路 EOT/VAP + 口吃 `2 s` 自适应挂起 → 五态 FSM / 原生双工主干 → 红色 `Cancel/Flush` 与绿色 `AEC Ref / Self-Listening` 回环（15 分）；② 明确给出双档选型：云端纯语音极速档选 `PersonaPlex-7B-v1`（`170 ms`、语义 `4.29`、KV Pinning）或配并行工具轨；`16 GiB` 端侧视听档选 `MiniCPM-o 4.5`（9B `Apache-2.0`、`1 Hz` 76-tok TDM + 子片急停快路径，源码见 [HB-04 §2](../codes/chapters/ch00/research/04_serving_edge_and_voice_agents.md#sec-2)）（10 分）。 |
| **2. 四项定量账本无错算** | **25 分** | ① Moshi $\Delta_a=1$ 地板 `(1+1)/12.5 = 160 ms`（6 分）；② MiniCPM-o 4.5 `50%` 占空比均值 `79.5 tok/s` = **`4,770 tok/min`**（6 分）；③ `L_a=1` 仅扛 `310 ms < 320 ms`，须取 **`L_a = 2`**（上限 `710 ms`，代价打断多滞后 `200 ms`）（7 分）；④ 串行冷场 `1,580 ms` 压至 **`480 ms`**（削减 `69.6%`）（6 分）。 |
| **3. 故障注入 A / B 精准闭环** | **30 分** | ① **故障 A**（15 分）：明确普通降噪不吃扬声器参考路不能替代硬件边界 AEC（须加 DTD-NLMS/AEC3 达 `>25 dB` ERLE 令纯回声误触发归零）；精准算出 `t_end = 2,080 ms`，不回滚会残留逾 `72.2%` 未听幻影上下文，须客户端词级回滚或 `Self-Listening` 实播回注；② **故障 B**（15 分）：指出 FIFO 滑窗超容后将前 $S_p$ 槽彻底逐出令人设注意力归 `0`，须开启永久 KV Pinning（且外存订单号等超窗事实）；指出并行工具轨与主音频轨互不见新 token，改口时必须按请求代际校验后台回执参数，避免直接播报旧日期结果。 |
| **4. 四层商用许可与 3.2 s 五刻度对齐** | **20 分** | ① 商用洁净首选：`Silero VAD (MIT)`、`FireRedVAD (Apache-2.0)`、`Smart-Turn v3 (BSD-2-Clause)`、`MiniCPM-o 4.5 (Apache-2.0)`、`PersonaPlex-7B (MIT + NVIDIA Open + Mimi CC-BY-4.0 署名)`（12 分）；② 准确标出风险项：`TEN VAD`（非 OSI 竞业/端侧限制）、`LiveKit Turn Detector`（平台绑定）、`Fish ATD`（FACL 营收 `<$500k` 禁托管）、`VoiceChat`（OpenMDW v1.1 商用须法务复核）（8 分）。 |

</details>

---
