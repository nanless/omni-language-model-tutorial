# 独立纯题解 · 第 18 章 · 全双工实时交互基础：进麦到回耳 16 步主链、WebRTC/AEC3 与轮次预测

🌐 **简体中文** ｜ [English](../exercises_en/ex18_full-duplex-16step-webrtc-svad.md)

> 本册为 [第 18 章 · 全双工实时交互基础：进麦到回耳 16 步主链、WebRTC/AEC3 与轮次预测](../chapters/18_full-duplex-16step-webrtc-svad.md) 独立纯题解，收录全部 **12** 道零 GPU 练习（`E18-01`～`E18-12`），与章尾 [`q-e18-01`](../chapters/18_full-duplex-16step-webrtc-svad.md#q-e18-01)～[`q-e18-08`](../chapters/18_full-duplex-16step-webrtc-svad.md#q-e18-08) 自检题配套。配套核：[`chapter11_experiments.py`](../codes/chapters/ch11/chapter11_experiments.py)、[`verify_appendix_b.py`](../codes/chapters/appendix_b/verify_appendix_b.py)、[`g26_pbfdaf_aec_dtd.py`](../codes/kernels/g26_pbfdaf_aec_dtd.py)、[`g27_vap_turn_projection.py`](../codes/kernels/g27_vap_turn_projection.py)。

| 题号 | 难度与题型 | CLI 复现 ID | 正文思考题 | 核心考点 |
|---|---|---|---|---|
| [`E18-01`](#e18-01) | T1 · 手算+仿真 | `E09-01` | [`q-e18-02`](../chapters/18_full-duplex-16step-webrtc-svad.md#q-e18-02) | 200 ms TRP 分布与认知提前量 |
| [`E18-02`](#e18-02) | T1 · 手算+仿真 | `E09-02` | [`q-e18-06`](../chapters/18_full-duplex-16step-webrtc-svad.md#q-e18-06) | VAD 施密特迟滞与尾挂税（含填空） |
| [`E18-03`](#e18-03) | T2 · 推导+仿真 | `E09-03` | [`q-e18-06`](../chapters/18_full-duplex-16step-webrtc-svad.md#q-e18-06) | 固定静音计时 vs 自适应 EOT |
| [`E18-04`](#e18-04) | T1 · 纸笔手算 | `E09-04` | — | 投机预生成省时与作废算力账 |
| [`E18-05`](#e18-05) | T2 · 轨迹仿真 | `E09-05` | [`q-e18-08`](../chapters/18_full-duplex-16step-webrtc-svad.md#q-e18-08) | 五态 FSM vs 二态 VAD（含填空） |
| [`E18-06`](#e18-06) | T2 · 纸笔手算 | `E09-06` | [`q-e18-08`](../chapters/18_full-duplex-16step-webrtc-svad.md#q-e18-08) | 四类播报期重叠事件联合判别（含填空） |
| [`E18-07`](#e18-07) | T3 · 仿真 | `E09-07` | [`q-e18-01`](../chapters/18_full-duplex-16step-webrtc-svad.md#q-e18-01) | 扬声器回声自打断与 NLMS AEC 救场 |
| [`E18-08`](#e18-08) | T4 · 仿真+合规 | `E09-18` | [`q-e18-07`](../chapters/18_full-duplex-16step-webrtc-svad.md#q-e18-07) | VAP 256 态守恒与商用许可筛查 |
| [`E18-09`](#e18-09) | T2 · 排障卡 | `C05`（等价 `E22-09`） | [`q-e18-01`](../chapters/18_full-duplex-16step-webrtc-svad.md#q-e18-01) | 排障卡 C05 幻影回滚与代际围栏 |
| [`E18-10`](#e18-10) | T3 · v3 内核 | `V3-E18-10` | [`q-e18-03`](../chapters/18_full-duplex-16step-webrtc-svad.md#q-e18-03)、[`q-e18-04`](../chapters/18_full-duplex-16step-webrtc-svad.md#q-e18-04) | `G26` PBFDAF Overlap-Save 与 Geigel DTD |
| [`E18-11`](#e18-11) | T3 · v3 内核 | `V3-E18-11` | [`q-e18-07`](../chapters/18_full-duplex-16step-webrtc-svad.md#q-e18-07) | `G27` VAP 256 态投影与净换轮边际 |
| [`E18-12`](#e18-12) | T4 · v3 预算 | `V3-E18-12` | [`q-e18-05`](../chapters/18_full-duplex-16step-webrtc-svad.md#q-e18-05) | WebRTC UDP vs TCP 600 ms HoL 阻塞 |

---

<a id="e18-01"></a>

### E18-01 · 人类 TRP 轮次间隔分布与认知提前量

**题型与难度**：`[T1 热身 · 手算与仿真]` ｜ **CLI 复现**：`python3 scripts/omni_lab.py run E09-01 --trace`（对应 `§18.2.1`、[`q-e18-02`](../chapters/18_full-duplex-16step-webrtc-svad.md#q-e18-02)）。

在 $N = 2{,}000$ 轮对话间隔样本（种子 `901`, `25 ms` 分箱）上统计众数、中位数、`0～400 ms` 占比与负偏移重叠占比；再对 $T_{\mathrm{plan}} = 600.0\ \mathrm{ms}, T_{\mathrm{init}} = 0, \Delta_{\mathrm{TRP}} = 200.0\ \mathrm{ms}$ 核算认知起跑提前量：

$$
T_{\mathrm{lead}} = T_{\mathrm{plan}} + T_{\mathrm{init}} - \Delta_{\mathrm{TRP}} \tag{S18-1}
$$

式中 $T_{\mathrm{lead}}$ 为对方收尾前须提前规划的时长，$T_{\mathrm{plan}}$ 为语言组织耗时，$T_{\mathrm{init}}$ 为起音耗时，$\Delta_{\mathrm{TRP}}$ 为观测接话间隙。

<details><summary>展开详解与实测数值验算</summary>

实跑统计：众数 `212.5 ms`、中位数 `190.5 ms`、`0～400 ms` 占 `77.0%`、负偏移重叠占 `12.95%`。代入式 `(S18-1)` 算得 $T_{\mathrm{lead}} = 400.0\ \mathrm{ms}$（占规划耗时 `66.67%`；同理 [`q-e18-02`](../chapters/18_full-duplex-16step-webrtc-svad.md#q-e18-02) 中 `520 ms` 规划需提前 `320 ms`）。

**易错点**：把 `200 ms` 接话间隙误当大脑总思考耗时，忽略了后台并行的 `400 ms` 预演。

</details>

<a id="e18-02"></a>

### E18-02 · 声学 VAD 施密特迟滞与尾挂延迟税的刚性权衡

**题型与难度**：`[T1 热身 · 手算与仿真]` ｜ **CLI 复现**：`python3 scripts/omni_lab.py run E09-02 --trace` ｜ **填空自检**：`python3 scripts/omni_lab.py check E09-02`（对应 `§18.4.1`、[`q-e18-06`](../chapters/18_full-duplex-16step-webrtc-svad.md#q-e18-06)）。

一条 `61` 帧（$H_{\mathrm{ms}} = 20\ \mathrm{ms}$）语音概率序列含 `80 ms`（4 帧）塞音微断与 `240 ms`（12 帧）句中犹豫。施密特滞回取高门限 `0.65`、低门限 `0.35`、起音 `2` 帧，核算 $N_{\mathrm{hang}} \in \{1, 5, 13\}$ 下的端点数与尾挂延迟税。

<details><summary>展开详解与实测数值验算</summary>

跨过 $K$ 帧停顿须满足 $N_{\mathrm{hang}} \ge K + 1$。实跑核验：$N_{\mathrm{hang}} = 1$（税 `20.0 ms`）误切为 `3` 段；$N_{\mathrm{hang}} = 5$（税 `100.0 ms`）跨过塞音但仍切为 `2` 段；$N_{\mathrm{hang}} = 13$（税 `260.0 ms`）收敛为 `1` 段，但每句结尾固定多等 `260.0 ms`（同理 [`q-e18-06`](../chapters/18_full-duplex-16step-webrtc-svad.md#q-e18-06) 中 `16 ms` 帧移跨 `320 ms` 须取 `21` 帧）。

**易错点**：把尾挂帧数设为等于停顿帧数（如 `12`），计数器在第 `12` 帧恰好归零仍会误切。

</details>

<a id="e18-03"></a>

### E18-03 · 固定声学静音计时对比语义与韵律自适应 EOT

**题型与难度**：`[T2 推导 · 手算与仿真]` ｜ **CLI 复现**：`python3 scripts/omni_lab.py run E09-03 --trace`（对应 `§18.4.3`、[`q-e18-06`](../chapters/18_full-duplex-16step-webrtc-svad.md#q-e18-06)）。

取 $\tau_{\min} = 180\ \mathrm{ms}, \tau_{\max} = 1{,}200\ \mathrm{ms}, \gamma = 1.5, p_{\mathrm{eot}} = 0.65 p_{\mathrm{sem}} + 0.35 p_{\mathrm{pros}}$，按式 `(S18-2)` 核算完整问句（`0.90, 0.85`，静音 `320 ms`）与犹豫（`0.15, 0.20`，静音 `420 ms`）的等待窗，并在 `400` 样本上对比固定 `400 ms` 计时与自适应 EOT：

$$
\tau_{\mathrm{end}}(p_{\mathrm{eot}}) = \tau_{\min} + (\tau_{\max} - \tau_{\min})\,(1 - p_{\mathrm{eot}})^{\gamma} \tag{S18-2}
$$

式中 $\tau_{\mathrm{end}}$ 为动态静音等待窗，$p_{\mathrm{eot}} \in [0, 1]$ 为语义/韵律联合完句概率，$\gamma$ 控制曲率。

<details><summary>展开详解与实测数值验算</summary>

完整问句 $p_{\mathrm{eot}} = 0.8825 \Rightarrow \tau_{\mathrm{end}} = 221.08\ \mathrm{ms}$（`320 >= 221.08` 触发）；犹豫 $p_{\mathrm{eot}} = 0.1675 \Rightarrow \tau_{\mathrm{end}} = 954.78\ \mathrm{ms}$（`420 < 954.78` 继续等）。400 样本实跑：固定计时 `AUC = 0.5895`、误截断 `59.5%`；自适应 EOT 达 `AUC = 0.9918`（`+0.4023`）、误截断 `3.0%`，200 正例均窗 `269.69 ms`（实触发 182 条均 `261.19 ms`）。

**易错点**：只看平均静音窗而忽视误截断率，会掩盖固定阈值在犹豫场景的糟糕体感。

</details>

<a id="e18-04"></a>

### E18-04 · Deepgram Flux 投机预生成收益与取消算力账本

**题型与难度**：`[T1 热身 · 纸笔手算]` ｜ **CLI 复现**：`python3 scripts/omni_lab.py run E09-04 --trace`（对应 `§18.4.3`）。

在提前量 $\Delta_{\mathrm{eager}} = 180.0\ \mathrm{ms}$、$T_{\mathrm{TTFT}} = 200.0\ \mathrm{ms}$、作废预算 $N_{\mathrm{spec}} = 12$ token、常规回复 $N_{\mathrm{turn}} = 60$ token 下，按 $\mathbb{E}[\Delta T_{\mathrm{save}}] = p_{\mathrm{hit}}\min(\Delta_{\mathrm{eager}}, T_{\mathrm{TTFT}})$ 与 $W_{\mathrm{spec}} = (1 - p_{\mathrm{hit}})(N_{\mathrm{spec}}/N_{\mathrm{turn}})$ 核算 $p_{\mathrm{hit}} = 0.78$ 与 $0.50$ 的净省时与算力浪费。

<details><summary>展开详解与实测数值验算</summary>

单次可隐藏上限为 $\min(180.0, 200.0) = 180.0\ \mathrm{ms}$，单次作废占比 $12/60 = 20.0\%$。实跑核验：$p_{\mathrm{hit}} = 0.78$ 时省 `140.4 ms`、浪费 `4.4%`；$p_{\mathrm{hit}} = 0.50$ 时省 `90.0 ms`、浪费 `10.0%`。

**易错点**：提前量超过 `TTFT` 时忘取 $\min$ 会虚报延迟节省；投机期不可触发外部写工具。

</details>

<a id="e18-05"></a>

### E18-05 · Lu 等人五态全双工 FSM 对比朴素二态 VAD 轨迹

**题型与难度**：`[T2 推导 · 轨迹仿真]` ｜ **CLI 复现**：`python3 scripts/omni_lab.py run E09-05 --trace` ｜ **填空自检**：`python3 scripts/omni_lab.py check E09-05`（对应 `§18.4.3`）。

在 `22` 拍（`80 ms`/帧）轨迹上依次编排 `320 ms` 犹豫（$p_{\mathrm{eot}} = 0.20$）、完整句（$0.88$）、播报期 `240 ms` 轻声附和（$p^{\mathrm{int}} = 0.18$）及连续强插（$0.85$，确认门限 $K_{\mathrm{int}} = 2$），对比五态 FSM 与二态 VAD 表现。

<details><summary>展开详解与实测数值验算</summary>

实跑确认：五态机覆盖 `IDLE/LISTEN/WAIT/SPEAK/DUAL`，犹豫期 `0` 误抢、附和期 `1` 次穿越续说、强插段 `1` 次退让回滚；二态 VAD 出现 `2` 帧犹豫误抢与 `1` 次附和骤停。

**易错点**：将强插确认帧数 $K_{\mathrm{int}}$ 降为 `1` 虽省 `80 ms`，却容易被单帧杂音误触发停播。

</details>

<a id="e18-06"></a>

### E18-06 · 系统播报期四类重叠声学事件的联合判别

**题型与难度**：`[T2 推导 · 纸笔手算]` ｜ **CLI 复现**：`python3 scripts/omni_lab.py run E09-06 --trace` ｜ **填空自检**：`python3 scripts/omni_lab.py check E09-06`（对应 `§18.4.3`、[`q-e18-08`](../chapters/18_full-duplex-16step-webrtc-svad.md#q-e18-08)）。

打断门限 `0.55`，硬门控 $\eta_{\mathrm{harm}} < 0.35 \to 0.05$、$\mathrm{SNR} < 3.0\ \mathrm{dB} \to 0.15$。判别四例：① 轻声附和（`280 ms, 7.0, 0.92, 14.0 dB, 0.80`）；② 强力打断（`520 ms, 18.0, 0.05, 16.0 dB, 0.82`）；③ 远场旁白（`900 ms, 1.2 dB, 0.72`）；④ 咳嗽（`190 ms, 22.0, 15.0 dB, 0.18`）。

<details><summary>展开详解与实测数值验算</summary>

实跑裁决：① `0.0801`（`backchannel / CONTINUE_DUAL`）；② `0.8554`（`barge_in / YIELD_AND_ROLLBACK`）；③ `0.15`（SNR 拦截，`side_talk / IGNORE`）；④ `0.05`（谐波度拦截，`ambient_noise / IGNORE`）。

**易错点**：只靠能量门限判打断无法区分高能咳嗽、近场附和与真实强插。

</details>

<a id="e18-07"></a>

### E18-07 · 扬声器回声自打断环路与 NLMS AEC 救场

**题型与难度**：`[T3 实验 · 零 GPU 仿真]` ｜ **CLI 复现**：`python3 scripts/omni_lab.py run E09-07 --trace`（对应 `§18.1.1`、`§18.2.3`、[`q-e18-01`](../chapters/18_full-duplex-16step-webrtc-svad.md#q-e18-01)）。

在 `16 kHz`、`1.60 s` 多径房间模型（直达延迟 `18` 点、增益 `0.42`，用户 `1.05 s` 真打断）上串联 48 抽头 DTD-NLMS AEC（$\mu = 0.60, \varepsilon = 10^{-4}$），对比开启 AEC 前后纯回声段 `[0.35, 1.00] s` 的误打断帧数、ERLE 与真打断检出数：

$$
\mathrm{ERLE} = 10\log_{10}\!\left(\frac{\mathbb{E}[d^2[n]]}{\mathbb{E}[e^2[n]]}\right) \tag{S18-3}
$$

式中 $d[n]$ 为纯回声段拾音信号，$e[n] = d[n] - \mathbf{w}^\top[n]\mathbf{x}[n]$ 为抵消后残差。

<details><summary>展开详解与实测数值验算</summary>

无 AEC 时纯回声窗触发 `32` 帧虚假自打断；开启 DTD-NLMS 后取得 `27.76 dB` ERLE，虚假自打断清零至 `0` 帧，同时在真打断段保留 `15` 帧有效检出。

**易错点**：单通道降噪模型无远端参考信号 $\mathbf{x}[n]$，不能替代双输入硬件或软件 AEC。

</details>

<a id="e18-08"></a>

### E18-08 · VAP 256 态投影边际守恒与全双工商用许可合规筛查

**题型与难度**：`[T4 进阶 · 仿真与合规]` ｜ **CLI 复现**：`python3 scripts/omni_lab.py run E09-18 --trace`（对应 `§18.4.2`）。

核验 VAP 256 态按 $1.1 S_{\mathrm{sys}} - 1.2 S_{\mathrm{usr}}$ 及镜像 Softmax 的总概率守恒与 $P_{\mathrm{shift}}/P_{\mathrm{hold}}$；并从 `6` 项组件中筛出无竞业且无平台绑定的商用洁净组合。

<details><summary>展开详解与实测数值验算</summary>

实跑总概率守恒精确 `1.0`，TRP 态 $P_{\mathrm{shift}} = 0.907412, P_{\mathrm{hold}} = 0.057039$（句中保持镜像翻转）。许可筛查剔除带非 OSI 竞业条款的 `TEN-VAD` 与平台绑定 `LiveKit-Turn-Detector`，合规 4 项为 `Silero-VAD`、`Smart-Turn-v3`、`PersonaPlex-7B` 与 `MiniCPM-o-4.5`。

**易错点**：只看代码仓顶层徽章就上线，漏审附加条款与底层编解码依赖的四层许可。

</details>

<a id="e18-09"></a>

### E18-09 · 排障卡 C05（L5 双工状态机）：超实时合成幻影回滚与代际围栏

**题型与难度**：`[T2 推导 · 排障卡]` ｜ **CLI 复现**：`python3 scripts/omni_lab.py run C05 --trace`（等价 `run E22-09 --trace`；对应 `§18.1.3`、[`q-e18-01`](../chapters/18_full-duplex-16step-webrtc-svad.md#q-e18-01)）。底层注册表物理 spec 对应 `appendix_b` 的 `E22-05`，请勿直接执行 `omni_lab.py run E22-05`，该命令会路由至旧版习题注册表的 L3 卡片。

流式 TTS 以 $\mathrm{RTF} = 0.15$ 合成，用户在 `0.90 s` 打断，核算后台生成时长与未播幻影占比；随后主目标升代至 $g = 2$，按 $(b_{\mathrm{fork}} = 1)\lor(r = g)$ 裁决旧主回调（$r = 1$）、只读旁路 `"Baggage 23 kg"` 与新主回调 `"Wednesday nonstop"`（$r = 2$）。

<details><summary>展开详解与实测数值验算</summary>

播至 `0.90 s` 时后台已生成 $0.90 / 0.15 = 6.00\ \mathrm{s}$，未播幻影占比 $1 - 0.15 = 85.0\%$。代际围栏拦截 `1` 条过时主包（$r = 1$），合法放行 `"Baggage 23 kg"` 与 `"Wednesday nonstop"`。排障卡 `C05` 归因码为 `L5_DUPLEX_ROLLBACK_TRANSPORT / BARGEIN_ROLLBACK_OR_STALE_TOOL_RACE`。

**易错点**：用户改口时一刀切取消所有在飞请求，把无副作用的只读旁路也误拦截。

</details>

<a id="e18-10"></a>

### E18-10 · WebRTC AEC3 PBFDAF Overlap-Save 与 Geigel DTD 双讲锁权

**题型与难度**：`[T3 实验 · v3 内核核验]` ｜ **CLI 复现**：`python3 scripts/omni_lab.py run V3-E18-10 --trace`（`g26_pbfdaf_aec_dtd.py`；对应 `§18.2.2`、[`q-e18-03`](../chapters/18_full-duplex-16step-webrtc-svad.md#q-e18-03)/[`q-e18-04`](../chapters/18_full-duplex-16step-webrtc-svad.md#q-e18-04)）。

核验 `2B` 点 Overlap-Save 线性卷积精度及双讲期开启与关闭 Geigel DTD 的 ERLE 差距：

$$
\mathbf{y}_m = \Big[\mathrm{IFFT}_{2B}\!\big(\mathrm{FFT}_{2B}([\mathbf{x}_{m-1}; \mathbf{x}_m]) \odot \mathbf{H}\big)\Big]_{B:2B}, \qquad |d[n]| > \tau_{\mathrm{dtd}} \max_{0 \le k < L} |x[n-k]| \tag{S18-4}
$$

式中 $B$ 为块长，$\mathbf{H}$ 为补零频域滤波器，右侧不等式成立时 Geigel DTD 判定双讲并锁死步长。

<details><summary>展开详解与实测数值验算</summary>

`2B` Overlap-Save 截取后 $B$ 点消除圆周卷绕，与时域线性卷积最大误差仅 `7.49 × 10^-16`（`< 10^-12`）。单讲收敛 ERLE `32.1878 dB`；进入双讲后，开启 DTD 保持 `36.5471 dB`，关闭 DTD 权值发散暴跌至 `-25.9917 dB`，DTD 防发散净收益 `+62.5388 dB`。

**易错点**：调大自适应步长换取快收敛却未配 DTD 锁权，双讲瞬间就会把滤波器权值冲散。

</details>

<a id="e18-11"></a>

### E18-11 · VAP 256 态未来 2 s 活度投影与净换轮概率边际化

**题型与难度**：`[T3 实验 · v3 内核核验]` ｜ **CLI 复现**：`python3 scripts/omni_lab.py run V3-E18-11 --trace`（`g27_vap_turn_projection.py`；对应 `§18.4.2`、[`q-e18-07`](../chapters/18_full-duplex-16step-webrtc-svad.md#q-e18-07)）。

运行 `g27` 核验 4 态心算锚点与 256 态附和 vs 真实换轮两场景的净换轮边际概率：

$$
p_{\mathrm{shift}} = \frac{\sum_{s \in \mathcal{S}_{\mathrm{shift}}} P(s)}{\sum_{s \in \mathcal{S}_{\mathrm{shift}}} P(s) + \sum_{s \in \mathcal{S}_{\mathrm{hold}}} P(s)} \tag{S18-5}
$$

式中 $P(s)$ 为 256 态联合概率，$\mathcal{S}_{\mathrm{shift}}, \mathcal{S}_{\mathrm{hold}}$ 为换轮与保持互斥状态子集。

<details><summary>展开详解与实测数值验算</summary>

实跑断言：4 态锚点 `toy_p_shift = 0.875`（`0.70/0.80`）、`toy_p_hold = 0.125`；256 态下近窗附和的 `p_shift = 0.005955`（稳健保流），真实换轮跃升至 `0.991728`（逾 `166×` 分离，`shift_exceeds_backchannel = True`）。

**易错点**：边际化分母漏除互静与平局态，会在长静音段拉低正常换轮触发灵敏度。

</details>

<a id="e18-12"></a>

### E18-12 · WebRTC UDP vs TCP 600 ms 队头阻塞长尾延迟与抖动缓冲预算

**题型与难度**：`[T4 进阶 · v3 传输预算]` ｜ **CLI 复现**：`python3 scripts/omni_lab.py run V3-E18-12 --trace`（`vol3_v3_exercises.py`；对应 `§18.3.1`、[`q-e18-05`](../chapters/18_full-duplex-16step-webrtc-svad.md#q-e18-05)）。

在 `20.0 ms` 打包、`RTT = 120.0 ms`、`200.0 ms` 传输红线下，对比 TCP 丢包重传（`RTO = 480.0 ms`）的队头阻塞停顿与 WebRTC UDP 配 `40.0 ms` 抖动缓冲的单向端到端延迟。

<details><summary>展开详解与实测数值验算</summary>

TCP 单包丢失触发有序重传阻塞，队头停顿达 $120.0 + 480.0 = 600.0\ \mathrm{ms}$，突破 `200.0 ms` 红线三倍（`tcp_violates_200ms_sla = True`）；WebRTC UDP 跳过丢包交由 Opus PLC 修补，单向延迟 $0.5 \times 120.0 + 20.0 + 40.0 = 120.0\ \mathrm{ms} \le 200.0\ \mathrm{ms}$ 达标。

**易错点**：企业防火墙封禁 UDP 时 WebRTC 会静默回落至 `TURN over TCP`，须上线监控传输协议防暗中退化。

</details>
