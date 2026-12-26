# 配套习题册 · 附录 B · 学习路线、领域地图、六级排障树与综合实战

🌐 **简体中文** ｜ [English](../exercises_en/ex22_appendix-guide.md)

> 本文档为 [附录 B · 学习路线、领域地图、六级排障树与综合实战](../chapters/22_appendix-guide.md) 的独立配套习题与零 GPU 分层解析（共 **12** 道题：E22-01 ～ E22-12）。在 2.0 三卷结构中，全部章末练习已与主干正文物理分离，正文聚焦原理与直觉，本册统一归入《卷三：习题解析、微玩具与速查手册》。
>
> - **返回主干正文**：[附录 B · 学习路线、领域地图、六级排障树与综合实战](../chapters/22_appendix-guide.md)
> - **一键核验填空**：`.venv/bin/python scripts/omni_lab.py check appendix_b`
> - **运行全章实验核**：`.venv/bin/python scripts/omni_lab.py run appendix_b --list`

---

## 22.4 十二道跨章综合工程诊断题与毕业实战蓝图（E22-01～E22-12）

本节提供 12 道横跨全书第 0～20 章的综合工程诊断题（每级 2 题，覆盖 L1–L6），全部由 [`verify_appendix_b.py`](../codes/chapters/appendix_b/verify_appendix_b.py) 确定性核验并接入统一语义入口 [`scripts/omni_lab.py`](../scripts/omni_lab.py)：

- **按单题复现 12 道正文诊断题**：运行 `.venv/bin/python scripts/omni_lab.py run E22-01 --trace`，等价于直调 `.venv/bin/python -m codes.chapters.appendix_b.verify_appendix_b --exercise E22-01 --trace`，与 `E22-01..E22-12` 严格 1:1 解耦；
- **按值班排障卡联测 8 张复合卡**：运行 `.venv/bin/python scripts/omni_lab.py run C01 --trace`，等价于 `--triage-card C01 --trace`；8 张卡映射为 `C01→01/02`、`C02→03/04`、`C03→05/06`、`C04→07/08`、`C05→09`、`C06→10`、`C07→11`、`C08→12` 与 12 案排障总验；
- **清单索引说明**：直接运行 `omni_lab.py run appendix_b --list` 显示向后兼容的 8 卡索引（末尾附 8 卡→12 题映射），查看纯 `C01..C08` 清单可加 `--triage-card --list`。

| 练习阶梯 | 正文题号（`--exercise` 1:1） | 值班排障卡（`--triage-card`） | 核心排查主题与跨章串联 |
|---|---|---|---|
| **[T1 热身] 热身直觉** | [E22-01](#e22-01)、[E22-02](#e22-02)、[E22-08](#e22-08) | `C01`（`01/02`）、`C04`（`08`） | AEC 残余回声功率、蓝牙/PSTN 擦音墙、TTS 单指标剪刀差 |
| **[T2 推导] 手算推导** | [E22-04](#e22-04)、[E22-05](#e22-05)、[E22-07](#e22-07)、[E22-09](#e22-09)、[E22-12](#e22-12) | `C02`（`04`）、`C03`（`05`）、`C04`（`07`）、`C05`（`09`）、`C08`（`12`） | 互补 Hann OLA、TMRoPE 漂移、GRPO 坍塌与 CoT、幻影围栏、$O(K^2)$ 账单 |
| **[T3 实验] 代码实验** | [E22-03](#e22-03)、[E22-06](#e22-06)、[E22-10](#e22-10) | `C02`（`03`）、`C03`（`06`）、`C06`（`10`） | 声调音分 RMSE、15 min 滑窗 KV/RoPE 平移、五阶段尾延迟方差分解 |
| **[T4 系统] 系统设计** | [E22-11](#e22-11) | `C07`（`11`） | H100 带宽并发上限与三子系统异构混合精度分配 |

<a name="sec-22-4-1"></a>

### 22.4.1 Layer 1～Layer 3 跨章诊断题（E22-01～E22-06）

<a id="e22-01"></a>

#### E22-01：`[T1 热身]` Layer 1 · 客户端 AEC 旁路自我打断与上游优先归因

**题目**：下行播音参考功率 $P_{\mathrm{ref}} = 1.0$（$0\ \mathrm{dB}$），上行 VAD 门限 $\theta_{\mathrm{vad}} = 0.05$（$-13\ \mathrm{dB}$）。按式 `(22-1)` 比较健康 AEC（$\mathrm{ERLE}=24\ \mathrm{dB}$）与浏览器旁路（$\mathrm{ERLE}=3\ \mathrm{dB}$）的残余回声功率 $P_{\mathrm{echo}}$；若监控同时报 $60\%$ 回馈误打断率，归因引擎应锁定哪一层？

<details>
<summary>提示</summary>

- **解题要点**：功率衰减按 $10^{-\mathrm{ERLE}/10}$ 计算，每减 10 dB 缩 10 倍，3 dB 仅缩一半。
- **常见误区**：见 $60\%$ 误打断直奔 L5 调阈值——按图 84(a) 与 L1 硬抢占原则，须先修物理回声。

</details>

<details>
<summary>关键一步</summary>

健康 AEC：$P_{\mathrm{echo}} = 10^{-2.4} \approx 0.003981 < 0.05$（不触发 VAD）；AEC 旁路：$P_{\mathrm{echo}} = 10^{-0.3} \approx 0.501187 > 0.05$（超门限逾 10 倍持续自激）。

</details>

<details>
<summary>最终答案</summary>

上游物理硬抢占将根因锁定为 `L1_ACOUSTIC_CLIENT / AEC_REFERENCE_BYPASS`。运行 `omni_lab.py run E22-01 --trace` 或 `run C01 --trace` 验证。

</details>

<a id="e22-02"></a>

#### E22-02：`[T1 热身]` Layer 1 · 蓝牙 HFP 与 PSTN 3.4 kHz 擦音能量墙

**题目**：构造含 $400 / 1{,}200\ \mathrm{Hz}$ 元音峰与 $5{,}200 / 6{,}400\ \mathrm{Hz}$ 清擦音峰的 $24\ \mathrm{kHz}$ 测试语音，按式 `(22-1)` 计算 $4.0\sim 7.5\ \mathrm{kHz}$ 擦音带在 WebRTC（$24\ \mathrm{kHz}$）、mSBC（$16\ \mathrm{kHz}$）与 HFP/PSTN G.711（$3.4\ \mathrm{kHz}$）三种链路下的保留比 $\eta_{\mathrm{fric}}$。

<details>
<summary>提示</summary>

- **解题要点**：比较擦音带 $[4.0, 7.5]\ \mathrm{kHz}$ 与三种链路有效截止频率（12 / 7.0 / 3.4 kHz）。
- **常见误区**：把 8 kHz 采样率误当有效带宽 8 kHz——G.711 带通上限仅 3.4 kHz。

</details>

<details>
<summary>关键一步</summary>

| 音频传输链路 | 有效带宽上限 | $4.0\sim 7.5\ \mathrm{kHz}$ 擦音保留比 | 听感与 ASR 后果 |
|---|---|---|---|
| WebRTC 全宽带（$24\ \mathrm{kHz}$） | $12.0\ \mathrm{kHz}$ | $100.00\%$ | 清擦音完整无损 |
| 蓝牙 mSBC（$16\ \mathrm{kHz}$） | $7.0\sim 8.0\ \mathrm{kHz}$ | $99.94\%$ | 高频擦音几乎全保留 |
| 蓝牙 HFP / PSTN（$8\ \mathrm{kHz}$） | $3.4\ \mathrm{kHz}$ | $0.00\%$ | `/s, f, sh/` 彻底抹零 |

</details>

<details>
<summary>最终答案</summary>

$3.4\ \mathrm{kHz}$ 截断严格低于 $4.0\ \mathrm{kHz}$ 下界，令清擦音能量精确归零，引擎归因为 `L1_ACOUSTIC_CLIENT / HFP_OR_PSTN_NARROWBAND`。

</details>

<a id="e22-03"></a>

#### E22-03：`[T3 实验]` Layer 2 · 超低码率单码本声调基频坍塌诊断

**题目**：取 $u=n/19$（$n=0,\ldots,19$），普通话阴平（55）、阳平（35）、上声（214）、去声（51）四条 $f_0$ 轨迹（Hz）依次为 $220$、$150+85u$、$165-65\sin(\pi u)+15u$、$250-120u$（80 点均值 $\bar f_0\approx 183.9446\ \mathrm{Hz}$）。1 码本重构为 $0.85\bar f_0 + 0.15 f_0$。按式 `(22-2)` 对比 1 码本与 Split-RVQ 的 $\mathrm{RMSE}_{\mathrm{cents}}$、倍数与四声自匹配数（单题运行 `--exercise E22-03` 或 `omni_lab.py run E22-03 --trace`；联测 L2 值班卡用 `--triage-card C02`）。

<details>
<summary>提示</summary>

- **解题要点**：回顾[第 3 章 `E03-20`](ex03_neural-codecs-tokenizers.md#e03-20)。每半音 100 音分、每八度 1,200 音分；整体移调轮廓仍在，拉平曲线则丢走向信息。
- **常见误区**：只看英语 WER/UTMOS，漏检汉语四声混淆。

</details>

<details>
<summary>关键一步</summary>

| 编解码架构 | 基频音分误差 $\mathrm{RMSE}_{\mathrm{cents}}$ | 相对误差倍数 | 四声模板自匹配 |
|---|---|---|---|
| 1 码本纯语义瓶颈 | $357.96\ \mathrm{cents}$ | $16.80\times$ | $2 / 4$（严重混淆） |
| Split-RVQ 声学保真 | $21.31\ \mathrm{cents}$ | $1.00\times$ | $4 / 4$（精准辨识） |

</details>

<details>
<summary>最终答案</summary>

单码本误差 $357.96\ \mathrm{cents}$（约 3.6 个半音）致两声匹配错位，是 Split-RVQ（$21.31\ \mathrm{cents}$）的 $16.80\times$，触发 `L2_FRONTEND_CODEC_VOCODER / CODEC_TONAL_F0_COLLAPSE`（注：模板自匹配不等同人耳主观阈值）。

</details>

<a id="e22-04"></a>

#### E22-04：`[T2 推导]` Layer 2 · 流式声码器块边界爆音与互补 Hann OLA 消噪

**题目**：$24\ \mathrm{kHz}$ 流式声码器每块 $80\ \mathrm{ms}$（$1{,}920$ 采样）无状态拼接，交界处发生 $180^\circ$ 相位翻转（$+0.85 \to -0.85$）。按式 `(22-2)` 计算硬拼接跳变与 $\mathrm{Click}_{\mathrm{dB}}$，并对比施加 $10\ \mathrm{ms}$（$240$ 采样）互补 Hann 窗（$w_{\mathrm{in}}[n]=\sin^2(\frac{\pi n}{2L_{\mathrm{ola}}}),\ w_{\mathrm{out}}+w_{\mathrm{in}}\equiv 1$）后的最大步长、缩减倍数与超额台阶电平。

<details>
<summary>提示</summary>

- **解题要点**：直接跳变为 $1.70$，幅值分贝用 $20\log_{10}(1.70)$；互补 Hann 窗把一次突变平摊到 240 步。
- **常见误区**：幅值差误套 $10\log_{10}$ 算出错误的 $+2.30\ \mathrm{dB}$。

</details>

<details>
<summary>关键一步</summary>

硬拼接台阶 $|\Delta y_{\mathrm{naive}}| = 1.7000 \implies \mathrm{Click}_{\mathrm{dB}} = 20\log_{10}(1.70) \approx +4.61\ \mathrm{dB}$。

</details>

<details>
<summary>最终答案</summary>

施加 10 ms 互补 Hann OLA 后，过渡带最大相邻差降至 $0.04697$（缩减 $36.19\times$），相对连续正弦基线超额步长低至 $-54.04\ \mathrm{dB}$。引擎告警 `L2_FRONTEND_CODEC_VOCODER / VOCODER_CHUNK_BOUNDARY_CLICK`。

</details>

<a id="e22-05"></a>

#### E22-05：`[T2 推导]` Layer 3 · 多流延迟模式与 3D TMRoPE 音画时钟漂移预算

**题目**：（1）在 $f_r = 12.5\ \mathrm{Hz}$（$80\ \mathrm{ms}$/步）、$Q = 8$、$4.0\ \mathrm{s}$（50 帧）下，对比 MusicGen 阶梯延迟（$\Delta_q=q-1$）与 Moshi 单步延迟的附加延迟与总步数。（2）在 $40\ \mathrm{ms}$ 网格与 $2\ \mathrm{FPS}$ 视频（10 帧覆盖 5 s）上，按式 `(22-3)` 对比向下取整（12 格/帧）与四舍五入的最大漂移，对照 EBU R37（60 ms）归因。

<details>
<summary>提示</summary>

- **解题要点**：阶梯模式末层滞后 $Q-1=7$ 步；向下取整每帧单向亏 0.5 格（20 ms），9 个间隔线性累积 180 ms。
- **常见误区**：把每帧 20 ms 截断误差当成互不累积的小噪声。

</details>

<details>
<summary>关键一步</summary>

（1）MusicGen 附加延迟 $7\times 80 = 560.0\ \mathrm{ms}$（总 57 步）；Moshi 缩至 $80.0\ \mathrm{ms}$。（2）由式 `(22-3)` 得第 9 步累积漂移 $\Delta t_{\mathrm{skew}}(9) = 20 \times 9 = 180.0\ \mathrm{ms} > 60\ \mathrm{ms}$。

</details>

<details>
<summary>最终答案</summary>

向下取整 5 s 内击穿 EBU R37 窗口 3 倍；改按墙钟毫秒精确四舍五入后最大偏差锁死在半格 $20.0\ \mathrm{ms}$。引擎归因为 `L3_BACKBONE_KV_TMROPE / TMROPE_MULTICLOCK_DRIFT`。

</details>

<a id="e22-06"></a>

#### E22-06：`[T3 实验]` Layer 3 · 长对话双流 KV 显存核算与滑窗 RoPE 后缀平移

**题目**：7B GQA 主干（$L_{\mathrm{lyr}}=32,\ n_{\mathrm{kv}}=8,\ d_k=128$，FP16，单 token `128 KiB`）。（1）核算 $15\ \mathrm{min}$（$900\ \mathrm{s}$）在 $50\ \mathrm{Hz}$ 与 $12.5\ \mathrm{Hz}$ 下的 KV 显存（$\mathrm{GiB}$）。（2）$\theta_{\mathrm{base}}=10^6$、原键 3,600、查询 3,999（滞后 399），丢弃 500 个旧 token 后对比执行 `-500` 后缀 RoPE 平移与遗漏平移的点积误差。

<details>
<summary>提示</summary>

- **解题要点**：用 $1024^2\ \mathrm{KiB/GiB}$ 换算二进制显存；滑窗删 500 键后须同步左移 `-500` 保持相对滞后 399 不变。
- **常见误区**：误用 $10^6$ 换算 `GiB`，或删 KV 后忘调 `seq_add(-500)`。

</details>

<details>
<summary>关键一步</summary>

$$
\mathrm{KV}_{50\ \mathrm{Hz}} = \frac{900 \times 50 \times 128}{1024^2} \approx 5.4932\ \mathrm{GiB}, \qquad \mathrm{KV}_{12.5\ \mathrm{Hz}} = \frac{5.4932}{4} \approx 1.3733\ \mathrm{GiB}.
$$

</details>

<details>
<summary>最终答案</summary>

12.5 Hz 将长对话 KV 压低 $4\times$。滑窗淘汰后同步执行 `-500` 后缀平移（键移至 3,100、查移至 3,499），点积保持不变（误差为机器精度级）；漏平移则畸变高达 $1.9429$，触发 `L3_BACKBONE_KV_TMROPE / KV_PRESSURE_OR_ROPE_SHIFT_BUG`。

</details>

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab02_delay_pattern_tmrope.html?embed=1" data-sim-title="Lab 2 互动微模拟器：多流延迟模式与 3D TMRoPE 音画时钟漂移诊断">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      微模拟器：Lab 2 排障卡 C03 联动——多流延迟模式与 3D TMRoPE 时钟漂移复现
      <span class="sim-embed-sub">对照 E22-05 与 E22-06，切换 MusicGen/Moshi 延迟偏移，观察 40 ms 物理网格整数截断如何击穿 EBU R37 口型窗</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互微模拟器</button>
      <a class="btn-link" href="../assets/readme/lab/lab02_delay_pattern_tmrope.html">全屏打开</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

<a name="sec-22-4-2"></a>

### 22.4.2 Layer 4～Layer 6 跨章诊断题（E22-07～E22-12）

<a id="e22-07"></a>

#### E22-07：`[T2 推导]` ★ Layer 4 · Audio-CoT 注意力稀释与 GRPO 零方差坍塌联合诊断

**题目**：（1）GRPO 组大小 $G=8$，按式 `(22-4)` 算均衡题（$p=0.50$）与偏斜题（$p=0.95$）的零方差坍塌率。（2）输入音频 $N_{\mathrm{aud}}=100$，按式 `(22-4)` 对比短链（$L_{\mathrm{cot}}=40$）与长链（$L_{\mathrm{cot}}=900$）下的音频注意力占比 $\alpha_{\mathrm{aud}}$ 及归因码。

<details>
<summary>提示</summary>

- **解题要点**：组内零方差当且仅当全对（$p^G$）或全错（$(1-p)^G$）；等权占比为 $N_{\mathrm{aud}}/(N_{\mathrm{aud}}+L_{\mathrm{cot}})$。
- **常见误区**：漏加全错项 $(1-p)^G$，在 $p=0.50$ 时少算一半。

</details>

<details>
<summary>关键一步</summary>

$P_{\mathrm{collapse}}(0.50, 8) = 2\times 0.5^8 \approx 0.78\%$；$P_{\mathrm{collapse}}(0.95, 8) = 0.95^8 + 0.05^8 \approx 66.34\%$。

</details>

<details>
<summary>最终答案</summary>

题库偏斜令近三分之二采样组优势归零；音频注意力从短链 $100/140 \approx 71.43\%$ 跌至长链 $100/1000 = 10.00\%$，触发 `L4_ALIGNMENT_RL_HALLUCINATION / GRPO_ZERO_VARIANCE_COLLAPSE`。

</details>

<a id="e22-08"></a>

#### E22-08：`[T1 热身]` ★ Layer 4 · TTS 单指标 reward hacking 与红线 2 复合告警

**题目**：某 TTS 强化学习实验仅以冻结 ASR 离线 WER 作单一奖励：WER 由 $17.73\%$ 降至 $2.87\%$，真人盲听韵律 MOS 却由 $4.15$ 跌至 $3.27$。计算两项差值并说明触发红线 2 告警的机理与根治手段。

<details>
<summary>提示</summary>

- **解题要点**：分别做减法观察代理分暴涨、盲听暴跌的反向剪刀差。
- **常见误区**：仅凭离线 WER 看板自动发版，把呆板念经模型当 SOTA 上线。

</details>

<details>
<summary>关键一步</summary>

$\Delta\mathrm{WER} = 2.87\% - 17.73\% = -14.86\ \mathrm{pp}$，但盲听 MOS 同时跌落 $\Delta\mathrm{MOS} = 0.88$ 分。

</details>

<details>
<summary>最终答案</summary>

满足 $\Delta\mathrm{WER} < -3.0\ \mathrm{pp}$ 且韵律跌幅 $> 0.35$，立即触发红线 2 告警 `L4_ALIGNMENT_RL_HALLUCINATION / REWARD_HACKING_PROSODY_COLLAPSE`。根治须接入多维韵律/情感复合奖励、收紧 KL 锚定并做盲听把关。

</details>

<a id="e22-09"></a>

#### E22-09：`[T2 推导]` ★ Layer 5 · 幻影上下文回滚与 `TaskLedger` 代际围栏

**题目**：（1）流式 TTS 以 $\mathrm{RTF}_{\mathrm{tts}}=0.15$ 预生成，用户在第 $t_{\mathrm{barge}}=0.90\ \mathrm{s}$ 打断，按式 `(22-5)` 算后台生成总时长与幻影占比 $\rho_{\mathrm{phantom}}$。（2）主目标改口令代际推进至 $g=2$，先后抵达旧主任务（$r=1$）、只读旁路 `"Baggage 23 kg"`（$b_{\mathrm{fork}}=1$）与新主任务 `"Wednesday nonstop"`（$r=2$），按式 `(22-5)` 判放行结果。

<details>
<summary>提示</summary>

- **解题要点**：播完 $0.90\ \mathrm{s}$ 时后台已生成 $0.90 / 0.15 = 6.0\ \mathrm{s}$；代际围栏按 $(b_{\mathrm{fork}}=1) \lor (r=g_j)$ 放行。
- **常见误区**：把只读旁路也随主目标改口误拦截。

</details>

<details>
<summary>关键一步</summary>

后台吐出 $6.00\ \mathrm{s}$ 而用户仅听 $0.90\ \mathrm{s}$，未播幻影占比 $\rho_{\mathrm{phantom}} = 1 - 0.15 = 85.00\%$（后 $5.10\ \mathrm{s}$ 必须按实播位点截断）。

</details>

<details>
<summary>最终答案</summary>

代际围栏拦截 $1$ 条过时主回调（$r=1$），放行合法旁路 `"Baggage 23 kg"` 与新代际 `"Wednesday nonstop"`。引擎归因为 `L5_DUPLEX_ROLLBACK_TRANSPORT / BARGEIN_ROLLBACK_OR_STALE_TOOL_RACE`。

</details>

<a id="e22-10"></a>

#### E22-10：`[T3 实验]` ★ Layer 5 · 五阶段级联 vs. 原生全双工 V2V 尾延迟蒙特卡洛归因

**题目**：$N=4{,}000$ 次固定种子对数正态仿真，五阶段中位数与对数标准差为 VAD（`380 ms, 0.22`）、ASR（`160 ms, 0.25`）、LLM（`260 ms, 0.35`）、TTS（`140 ms, 0.25`）、网络（`60 ms, 0.30`）。比较级联与原生全双工的 $p50/p95/p99$、按式 `(22-6)` 拆解的方差占比及 $p95$ 加速比。

<details>
<summary>提示</summary>

- **解题要点**：独立相加时方差可加、分位数不可加；对照图 84(b) 识别头号方差源。
- **常见误区**：见全双工网络方差占 72.8% 误以为网络更差——实为总方差骤降所致。

</details>

<details>
<summary>关键一步</summary>

| 语音交互架构 | 阶段 $p50$ 之和 | 端到端 $p50$ | 端到端 $p95$ | 端到端 $p99$ |
|---|---|---|---|---|
| 五阶段级联管线 | $1{,}001.8\ \mathrm{ms}$ | $1{,}025.7\ \mathrm{ms}$ | $1{,}297.0\ \mathrm{ms}$ | $1{,}445.3\ \mathrm{ms}$ |
| 原生全双工 S2S | — | $322.8\ \mathrm{ms}$ | $363.3\ \mathrm{ms}$ | $383.3\ \mathrm{ms}$ |

</details>

<details>
<summary>最终答案</summary>

级联方差占比：LLM `46.9%`（`46.88%`）、VAD `35.6%`（`35.63%`）、ASR `8.3%`（`8.35%`）、TTS `6.3%`（`6.27%`）、网络 `1.9%`（`1.85%`，五项和 `98.98%`，余差源于有限样本协方差），前两项占逾 `82.5%`。全双工将 $p95$ 压缩 $3.57\times$ 稳居 `400 ms` 以内，引擎归因为 `L5_DUPLEX_ROLLBACK_TRANSPORT / V2V_TAIL_LATENCY_AMPLIFICATION`。

</details>

<a id="e22-11"></a>

#### E22-11：`[T4 系统]` ★ Layer 6 · H100 带宽并发上限与三子系统异构混合精度分配

**题目**：（1）单卡 H100（$B_{\mathrm{HBM}}=3.35\ \mathrm{TB/s}$，利用率 `75%`）以 $f_r=12.5\ \mathrm{Hz}$ 服务 `8,192` token 对话，比较 7B FP16（权重 `14 GB`、KV `1.0 GiB`）与 30B-A3B MoE FP8（单请求激活 `3.3 GB`、KV `0.5 GiB`）的并发上限 $C_{\max}$。（2）三子系统海森敏感度 $\mathbf{h}=[1,20,2000]$，扰动按 $\sum h_l 4^{-b_l}$ 估算，比较均匀 4-bit 与异构 `[4,8,16]` 的总扰动降幅。

<details>
<summary>提示</summary>

- **解题要点**：单步 `80 ms` 预算 `201.0 GB`；注意将 `GiB` 换算为十进制 `GB` 保持同口径。
- **常见误区**：忽略大批量均匀路由会激活全部 `30 GB` MoE 权重。

</details>

<details>
<summary>关键一步</summary>

7B FP16：$C_{\max}=\lfloor (201.0-14.0)/1.07374 \rfloor = 174$ 路；3.3B 激活 MoE FP8：$C_{\max}=\lfloor (201.0-3.3)/0.53687 \rfloor = 368$ 路（大批量全专家激活约 `318` 路）。

</details>

<details>
<summary>最终答案</summary>

$\mathcal{D}_{\mathrm{unif}} = 2021/256 \approx 7.894531$，$\mathcal{D}_{\mathrm{hetero}} = 1\cdot 4^{-4}+20\cdot 4^{-8}+2000\cdot 4^{-16} \approx 0.004212$，异构量化将失真压降 $1{,}874.3\times$（防 `QUANT_LEXICAL_BLINDSPOT_OR_VOCODER_CLIFF`）。

</details>

<a id="e22-12"></a>

#### E22-12：`[T2 推导]` ★ Layer 6 · 前缀缓存失效 $O(K^2)$ 账单爆炸与自建 GPU 盈亏平衡点

**题目**：（1）$K=20$ 轮、总长 `10 min` 通话每轮新增 $\Delta N=750$ 音频输入与 $N_{\mathrm{out}}=300$ 输出，单价（每百万 token）新输入 `32`、缓存 `0.40`、输出 `64` 美元。按式 `(22-7)` 算命中与失效的分钟成本及倍数。（2）商业均价 `0.045`、自建边际 `0.005` 美元/分钟，月固定支出 `18,000` 美元，按式 `(22-8)` 求 $M^*$。

<details>
<summary>提示</summary>

- **解题要点**：20 轮总重放 $20\times 21/2 = 210$ 份（20 份新、190 份历史前缀），总额除以 $10^6$ 再除以 `10 min`。
- **常见误区**：系统提示里塞动态时间戳，看似只多 5 token 却击穿全部 190 份前缀缓存。

</details>

<details>
<summary>关键一步</summary>

缓存命中：`0.0921` 美元/分钟；缓存击穿：`0.5424` 美元/分钟，暴涨 `5.89×`（触发 `QUADRATIC_PREFIX_CACHE_MISS_BILL_SHOCK`）。

</details>

<details>
<summary>最终答案</summary>

由式 `(22-8)` 得自建盈亏平衡点 $M^* = 18{,}000 / (0.045 - 0.005) = 450{,}000.0\ \mathrm{min/month}$。此外，`verify_appendix_b.py` 在本题同步校验六级排障引擎 12 个标准故障快照，层级准确率与层级-故障码联合准确率均为 `12/12`（100%）。

</details>

下表汇总 12 道综合诊断题的定量核验锚点（全部章号与现行 26 篇目录一致）：

| 题号 | 归属层级 | 跨章范围 | 核心定量核验结果 | 归因故障码 |
|---|---|---|---|---|
| `E22-01` | Layer 1 | Ch 10, Ch 18 | 残余回声 `0.0040` vs. `0.5012`（越门限自打断） | `AEC_REFERENCE_BYPASS` |
| `E22-02` | Layer 1 | Ch 4, 7, 10 | 擦音保留比：WebRTC `100%` / mSBC `99.94%` / HFP `0%` | `HFP_OR_PSTN_NARROWBAND` |
| `E22-03` | Layer 2 | Ch 3 §3.3.4 | 四声 $f_0$ 误差：`357.96` vs. `21.31 cents`（`16.8×`） | `CODEC_TONAL_F0_COLLAPSE` |
| `E22-04` | Layer 2 | Ch 3, Ch 14 | 边界跳变 `1.70` → OLA `0.047`（降幅 `36.19×`） | `VOCODER_CHUNK_BOUNDARY_CLICK` |
| `E22-05` | Layer 3 | Ch 6, Ch 19 | TMRoPE 截断 5 s 漂移 `180 ms` vs. 四舍五入 `20 ms` | `TMROPE_MULTICLOCK_DRIFT` |
| `E22-06` | Layer 3 | Ch 6, Ch 14 | 15 min KV `5.49` vs. `1.37 GiB`；RoPE 平移误差归零（机器精度级） | `KV_PRESSURE_OR_ROPE_SHIFT_BUG` |
| `E22-07` | Layer 4 | Ch 7, Ch 13 | GRPO $p=0.95$ 坍塌 `66.34%`；长 CoT 音频注意力跌至 `10%` | `GRPO_ZERO_VARIANCE_COLLAPSE` |
| `E22-08` | Layer 4 | Ch 5, 13, 15 | WER 降 `14.86 pp` 但 MOS 崩 `-0.88`（红线 2 告警） | `REWARD_HACKING_PROSODY_COLLAPSE` |
| `E22-09` | Layer 5 | Ch 9, Ch 10 | 幻影 token 占比 `85.0%`；代际围栏拦截 `1` 条过时回调 | `BARGEIN_ROLLBACK_OR_STALE_TOOL_RACE` |
| `E22-10` | Layer 5 | Ch 9, Ch 10 | 级联 `p95=1297 ms`（LLM `46.9%` + VAD `35.6%`）vs. 全双工 `363 ms` | `V2V_TAIL_LATENCY_AMPLIFICATION` |
| `E22-11` | Layer 6 | Ch 3, Ch 14 | H100 并发 `174` → `368 路`；异构量化失真降 `1874.3×` | `QUANT_LEXICAL_BLINDSPOT_OR_VOCODER_CLIFF` |
| `E22-12` | Layer 6 | Ch 10, Ch 14 | 缓存失效致账单涨 `5.89×`；自建盈亏点 `45 万 min/mo` | `QUADRATIC_PREFIX_CACHE_MISS_BILL_SHOCK` |

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab06_quantization_vram_spatial.html?embed=1" data-sim-title="Lab 6 互动微模拟器：三子系统异构量化声码器试听与显存并发计算器">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      微模拟器：Lab 6 H100 并发天花板与三子系统异构量化验证
      <span class="sim-embed-sub">联动排障卡 C07 与实战主线二，实时验证 7B FP16 vs. MoE FP8 并发路数与声码器末层精度护栏</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互微模拟器</button>
      <a class="btn-link" href="../assets/readme/lab/lab06_quantization_vram_spatial.html">全屏打开</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

<a name="sec-22-4-3"></a>

### 22.4.3 Layer-1 端到端综合实战架构蓝图与四红线验收量表（直连 `HB-07`）

本节提供硬件门槛、双主线 Layer-1 工程规格书、30 分钟冷启动清单与统一**四红线 Pass/Fail 验收量表**，完整 GPU 启动命令直连 **[HB-07 端到端综合实战](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md)**：

| 实战硬件档位 | 适用主线 | 硬件与预算要求 | 预计工时（M1→M4） |
|---|---|---|---|
| **Tier 0 · 零 GPU 干跑** | 主线一干跑 + 全部 M1 基线 | 任意 CPU 笔记本，费用 `$0` | 2～4 小时 |
| **Tier 1 · 云端 API 全链路** | 主线一完整 WebRTC Voice Agent | CPU 笔记本 + 约 `$5` Realtime API 额度 | 1～2 天 |
| **Tier 2 · 单卡 GPU 微调** | 主线二 LoRA SFT + 量化部署 | 单卡 RTX 4090（24 GiB）或 A100（80 GiB） | 2～4 天 |

> **前 30 分钟冷启动 Checklist**：
>
> 1. 运行 `.venv/bin/python scripts/omni_lab.py run appendix_b`（或 `run C08 --trace`），确认 12 案排障快照全部命中；
> 2. 打开 **[HB-07](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md)** 跑通 Workshop 1 的 Tier 0 零费用本地干跑（验证 `GenerationFence` 与 `PhantomRollbackController`）；
> 3. 按硬件二选一：配置麦克风与 API Key 拉起主线一 WebRTC 通话，或备齐 24 GiB 单卡启动主线二 10 条样本过拟合自检。

#### 实战主线一：亚 400 ms WebRTC 全双工语音智能体（直连 `HB-07 Workshop 1`）

浏览器端用 `AudioWorklet` 采集 PCM，下行经 `MediaStreamAudioDestinationNode` 绑定至 DOM `<audio>` 激活 AEC3；经 WebRTC SFU 接入 `Pipecat` 或 `LiveKit`，并行 `Silero VAD v5` 与 7.6 MiB ONNX `Smart-Turn v3`；慢速工具下沉至异步 **Remote MCP**（350 ms 过渡音 + 3.0 s 心跳 + `Gander` `GenerationFence` 代际围栏）；真实打断时回报已播毫秒戳执行 `conversation.item.truncate` 并清空播放队列。

| 分段链路与取证项 | 工程基线组件与核心防雷机制 | 硬性验收目标（Pass 门禁） | 定位探针与对应章节 |
|---|---|---|---|
| **边缘双声道 V2V 延迟** | WebRTC Opus + 静态前缀缓存 + 流式首包 | $p50 \le 320\ \mathrm{ms}$、**$p95 \le 400\ \mathrm{ms}$**、$p99 \le 550\ \mathrm{ms}$ | 双声道边缘波形打点（Ch 10） |
| **打断停播与回馈穿越** | 五态 FSM + `Smart-Turn v3` + 连续帧门控 | 打断停播 **$\le 250\ \mathrm{ms}$**；短回馈误打断 **$< 5\%$** | 注入 10 次“嗯/对”与 10 次插话（Ch 9） |
| **回声与幻影上下文** | DOM `<audio>` 恢复 AEC3 + 已播毫秒截断 | 单讲 **$\mathrm{ERLE} \ge 20\ \mathrm{dB}$**；幻影泄漏 **$= 0$** | 互相关 ERLE + 历史比对（`E22-01/09`） |
| **异步 MCP 与缓存经济** | `TaskLedger` 代际围栏 $g_j$ + 冻结静态前缀 | 5 次改口旧回调泄漏 **$= 0$**；缓存命中 **$\ge 80\%$** | 并发超时回调 + `cached_tokens` 审计（`E22-12`） |

#### 实战主线二：双语清洗 → `ms-swift` 全模态 LoRA SFT → 四红线审计 → 异构量化部署（直连 `HB-07 Workshop 2`）

1. **数据工程与合规门禁（Ch 11）**：构建 500 条中英双语对话；执行 SNR / DNSMOS 质检、声学 shingle MinHash 去重（清除 Jaccard $\ge 0.80$）及四层许可门禁，拦截 `NC` 与 `GPL-3.0` 污染样本。
2. **`ms-swift` 全模态 LoRA SFT（Ch 12–13）**：基于商用合规基座 `Qwen2.5-Omni-7B`（Apache-2.0，LoRA $r=16$，BF16）或 `Qwen3-ASR-1.7B`，按 **$\rho_{\mathrm{txt}}\approx 0.50$** 混回纯文本防遗忘；启用 DeepSpeed ZeRO-3 时显式设 `ENABLE_AUDIO_OUTPUT=0` 防 Talker 挂起。
3. **四红线与声调上线前审计（Ch 15、Ch 3 §3.3.4、Ch 4 §4.2.5）**：在隔离集与四声探针上联合验收双语 MER、文本退化上限、四声 $f_0$ 精度、配对 CMOS 盲听与原声参考 `SIM-o`。
4. **异构量化与双端 Serving（Ch 14）**：云端用 `vLLM-Omni / SGLang-Omni` 启 FP8 与 Thinker–Talker 解耦；端侧用 `llama.cpp-omni / sherpa-onnx` 降级运行，锁死声码器末两层为 FP16/FP32，并在 10 分钟连续流压测中核验 $\mathrm{RTF}_{\mathrm{hop}}$ 与情感不掉分。

> **可选专项分支（编解码与安全水印审计台）**：可将主线二微调替换为跨至少 3 款开源 Codec（Mimi、Qwen-TTS-12Hz、FSQ 系列）的声调 $f_0$、FOA 空间保真与神经重编码水印存活全维度审计（第 3、15、16、18 章与 `HB-01`/`HB-06`），适用同一验收量表。

#### 统一四红线 Pass/Fail 综合实战验收量表

| 评审维度（锚定红线） | 必测定量指标 | Pass 放行阈值 | Hard Fail 驳回红线 | 最低成本核验探针 |
|---|---|---|---|---|
| **红线 1 · 盲听与声调** | 配对 CMOS 95% 置信下界；四声 $f_0$ RMSE | CMOS 下界 **$\ge -0.10$**；$f_0$ **$< 50\ \mathrm{cents}$** | 仅报 UTMOS 或跨面板拼 MOS；四声漂移 $>100\ \mathrm{cents}$ | 响度对齐盲听 + 四声探针（`E22-03`） |
| **红线 2 · 识别与克隆** | 双语 MER；文本退化；`SIM-o` | MER 改善；文本掉分 **$\le 1.5\ \mathrm{pp}$**；**$\mathrm{SIM\text{-}o} \ge 0.70$** | 混用 `SIM-r` 或未锁单版本文本归一化脚本 | 单版本正规化器 + 原声嵌入（`E21-15`） |
| **红线 3 · 流式延迟** | 帧移 $\mathrm{RTF}_{\mathrm{hop}}$；边缘 $p95\ L_{\mathrm{V2V}}$ | **$\mathrm{RTF}_{\mathrm{hop}} < 0.70$**；Agent **$p95 \le 400\ \mathrm{ms}$** | 除窗长虚报 RTF；仅报均值回避 $p95/p99$ | 10 min 流式压测 + 双声道录音（`E21-08/E22-10`） |
| **红线 4 · 量化与副语言** | 量化 SER 漂移；4～7 kHz 擦音与爆音 | SER 降幅 **$\le 1.5\ \mathrm{pp}$**；无周期咔哒爆音 | 只测干净 WER/chrF 忽略情感掉分，或声码器全 INT4 | 情感探针 + 擦音谱与边界差分（`E22-04/11`） |
| **合规底线（`L01–L29`）** | 五级许可 SBOM；内生水印检出 | **0 个 `NC`/`GPL-3.0`** 污染；重编码水印可检出 | 混入非商用权重/语料/检测器，或缺失水印钩子 | `SOURCES.lock.json` 与 `HB-06` + 重编码检测 |

**四级里程碑交付阶梯**：**M1（零 GPU 基线）**跑通单章核与 `omni_lab.py run appendix_b` 提交架构预算书；**M2（单路原型）**按 `HB-07` 拉起真实推理或微调链路；**M3（反例压测）**注入至少 3 项反例压力（噪声+短回馈、蓝牙 8 kHz、10 min 滑窗淘汰或均匀 4-bit）量化防护收益；**M4（上线评审）**逐项签署上方验收量表、许可表与盈亏平衡测算（式 `(22-7)`～`(22-8)`）。

```bash
.venv/bin/python scripts/omni_lab.py run appendix_b
.venv/bin/python -m codes.chapters.appendix_b.verify_appendix_b --exercise E22-09 --trace
.venv/bin/python -m codes.chapters.appendix_b.verify_appendix_b --triage-card C01 --trace
```
