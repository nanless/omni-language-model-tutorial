# 配套习题册 · 第 19 章 · 扩展专题 Ⅲ：实时音视频交互、驱动数字人、Voice-to-GUI 与具身 Audio-VLA

🌐 **简体中文** ｜ [English](../exercises_en/ex19_embodied-av-avatars-gui-agents.md)

> 本分册为 [第 19 章 · 扩展专题 Ⅲ：实时音视频交互、驱动数字人、Voice-to-GUI 与具身 Audio-VLA](../chapters/19_embodied-av-avatars-gui-agents.md) 的独立配套习题册，收录本章全部 **12** 道零 GPU 练习与分层解析（`E19-01`–`E19-12`），归入《卷三：习题解析、微玩具与速查手册》，与主干正文分册编排便于对照查验。
>
> - **返回主干正文**：[第 19 章 · 扩展专题 Ⅲ：实时音视频交互、驱动数字人、Voice-to-GUI 与具身 Audio-VLA](../chapters/19_embodied-av-avatars-gui-agents.md)
> - **一键核验填空**：`.venv/bin/python scripts/omni_lab.py check ch19`
> - **运行全章实验核**：`.venv/bin/python scripts/omni_lab.py run ch19 --list`

---

### 19.6.2 12 道零 GPU 练习（正文 5 道核心题 + 7 道折叠拓展题）

全部 12 道练习均配纯 NumPy 零 GPU 实现（历史目录 `codes/chapters/ch18/`：入口 [`chapter18_experiments.py`](../codes/chapters/ch18/chapter18_experiments.py)，核心 [`multiclock_avatar_vla.py`](../codes/chapters/ch18/core/multiclock_avatar_vla.py)，音频 [`generate_ch18_audio.py`](../codes/chapters/ch18/examples/generate_ch18_audio.py)）。日常单题精练**推荐优先使用统一语义入口 `omni_lab.py` 并加 `--trace` 观察逐步中间量**，也可一键核验全量 12 题与 4 段 WAV（`< 0.25 s`）：

```bash
# 推荐单题带过程追踪运行（将 E19-01 替换为 E19-01～E19-12 任意题号）
.venv/bin/python scripts/omni_lab.py run E19-01 --trace
# 全量 12 题回归与 4 段试听 WAV 校验
.venv/bin/python -m codes.chapters.ch18.chapter18_experiments
.venv/bin/python -m codes.chapters.ch18.examples.generate_ch18_audio --check
```

| 练习阶梯 | 推荐题号与跳转 | 核心训练目标 |
|---|---|---|
| **第一阶 · 热身直觉与边界** | [E19-01](#e19-01)、[E19-07](#e19-07)、[E19-12](#e19-12) | 唇音窗口、看屏成本账本与眼镜功耗红线（§19.1、§19.4、§19.5） |
| **第二阶 · 核心运动学与误差手算** | [E19-03](#e19-03)、[E19-04](#e19-04)、[E19-10](#e19-10) | 晶振漂移、双锚点稳态方差与急停安全包络（§19.1、§19.2、§19.5） |
| **第三阶 · 零 GPU 仿真与状态机** | [E19-02](#e19-02)、[E19-05](#e19-05)、[E19-08](#e19-08) | SyncNet 亚帧恢复、打断阻尼与 GUI 回滚门控（§19.2、§19.4） |
| **第四阶 · ★ 音视频融合与具身声学** | [E19-06](#e19-06)、[E19-09](#e19-09)、[E19-11](#e19-11) | 三人 ASD、同口型极限、接触峰度与副语言急停（§19.3、§19.5） |

#### 正文 5 道核心必做题（`E19-01 / E19-02 / E19-04 / E19-07 / E19-10`）

<a id="e19-01"></a>

#### E19-01：`[热身 · 纸笔]` ITU-R BT.1359 不对称窗口与 Avatar Worker PTS 复用

（1）遵循式 `(19-4)` 三级窗口（严格 $[-60, +40]\ \mathrm{ms}$、可察觉 $[-125, +45]\ \mathrm{ms}$、可接受 $[-185, +90]\ \mathrm{ms}$），判定探针 $\Delta_{\mathrm{sync}} \in \{-150, -120, -60, 0, +40, +60\}\ \mathrm{ms}$ 各自落区。

（2）设 $t_{\mathrm{aud}}^{(0)} = 140\ \mathrm{ms}$、$\tau_{\mathrm{ren}} = 130\ \mathrm{ms}$、$f_v = 25\ \mathrm{FPS}$、前瞻 $L_{\mathrm{la}} = 3$ 帧、网络抖动 $\tau_{\mathrm{net}} = 15\ \mathrm{ms}$，运行 `.venv/bin/python scripts/omni_lab.py run E19-01 --trace` 按式 `(19-3)` 求未复用声超前量、最优持音时长 $\tau_{\mathrm{hold}}^*$、复用后残差上界与 $\mathrm{TTFA}_{\mathrm{AV}}$。

> **直觉预判**：同为 `60 ms` 偏移，声音晚到（`-60 ms`）稳在特写绿带，声音早到（`+60 ms`）却会直接冲出 `+45 ms` 因果红线；持音缓冲量必然等于 3 帧前瞻加渲染耗时之和。

<details><summary>提示</summary>

先按 $T_v = 1000 / f_v$ 算出单帧毫秒数，再对照式 `(19-3)` 把“视觉前瞻 + 渲染”合算成音频侧需要憋住的持音时长 $\tau_{\mathrm{hold}}^*$。

</details>

<details><summary>关键一步</summary>

`25 FPS` 单帧 $T_v = 40.0\ \mathrm{ms}$，3 帧前瞻 `120.0 ms` 加上 `130.0 ms` 渲染得到 $\tau_{\mathrm{hold}}^* = 250.0\ \mathrm{ms}$；锁相后残差受半帧格约束 $T_v / 2 = 20.0\ \mathrm{ms}$。

</details>

<details><summary>最终答案</summary>

1. 分区判定：$-60, 0, +40\ \mathrm{ms}$ 落入严格不可察觉区；$-120\ \mathrm{ms}$ 落入特写可察觉但通用达标区；$-150\ \mathrm{ms}$ 为可接受滞后区；$+60\ \mathrm{ms}$ 越过 $+45\ \mathrm{ms}$ 红线落入可接受超前区。
2. 复用核算：单帧 $T_v = 40.0\ \mathrm{ms}$，3 帧前瞻 $120.0\ \mathrm{ms}$，故 $\tau_{\mathrm{hold}}^* = 120.0 + 130.0 = \mathbf{250.0\ \mathrm{ms}}$。直发 TTS 会产生 `+250.0 ms` 声超前；持音复用后残差压进 $|\Delta_{\mathrm{sync}}| \le T_v/2 = \mathbf{20.0\ \mathrm{ms}}$，端到端首包时延 $\mathrm{TTFA}_{\mathrm{AV}} = 140.0 + 250.0 + 15.0 = \mathbf{405.0\ \mathrm{ms}}$。

</details>

<a id="e19-02"></a>

#### E19-02：`[实验 · 零 GPU]` SyncNet 口型误差指标、偏移恢复与评测盲点

（1）在 `4.8 s / 25 FPS`、16 维单位嵌入上（`seed = 1702`、搜索半径 $S = 10$），运行 `.venv/bin/python scripts/omni_lab.py run E19-02 --trace` 按式 `(19-5)`～`(19-7)` 对比零偏移对齐、音频滞后 3 帧加噪与随机嘴型的 $s^*$、$\hat{\Delta}_{\mathrm{sync}}$、`LSE-D` 与 `LSE-C`。

（2）若谷底三点为 $d(+2)=0.72, d(+3)=0.30, d(+4)=0.70$，手算 $\delta^*$ 与 $\hat{\Delta}_{\mathrm{sync}}$，并说明单看高 `LSE-C` 的盲点。

> **直觉预判**：即便音轨整条慢了 3 帧（`-120 ms`），只要两把尺子滑过去还能扣合，`LSE-C` 依然会超过 `1.0`；只有把最优帧移 $s^*$ 折回提前量并核对是否落窗，才能拆穿恒定滞后。

<details><summary>提示</summary>

代入三点抛物线插值式 `(19-7)` 时注意分子是“左减右” $d(s^*-1) - d(s^*+1)$，且正帧移 $s^* > 0$ 折回 BT.1359 提前量时前有负号。

</details>

<details><summary>关键一步</summary>

$\delta^* = (0.72 - 0.70)/[2(0.72 - 0.60 + 0.70)] = 0.02 / 1.64 \approx +0.0122$ 帧，再乘以 `-40 ms/帧` 得 $\hat{\Delta}_{\mathrm{sync}}$。

</details>

<details><summary>最终答案</summary>

1. 脚本实测：零偏移得 $s^*=0,\ \hat{\Delta}_{\mathrm{sync}}=0.00\ \mathrm{ms},\ \mathrm{LSE\text{-}D}=\mathbf{0.0},\ \mathrm{LSE\text{-}C}=\mathbf{1.4062}$；滞后 3 帧加噪锁定 $s^*=+3,\ \hat{\Delta}_{\mathrm{sync}}=\mathbf{-119.83\ \mathrm{ms}}$（误差 `0.17 ms`）、$\mathrm{LSE\text{-}D}=\mathbf{0.2977},\ \mathrm{LSE\text{-}C}=\mathbf{1.1015}$；随机嘴型 $\mathrm{LSE\text{-}D}=\mathbf{1.3664},\ \mathrm{LSE\text{-}C}=\mathbf{0.0313}$。
2. 手算亚帧：$\delta^* \approx +0.0122$ 帧，恢复 $\hat{\Delta}_{\mathrm{sync}} = -(3 + 0.0122)\times 40 \approx \mathbf{-120.49\ \mathrm{ms}}$。工况 B 早已超特写窗 `60 ms` 但 `LSE-C` 仍达 `1.1015`，故门禁须双联检查 `LSE-C` 与偏移落窗。

</details>

<a id="e19-04"></a>

#### E19-04：`[核心 · 推导]` 长时自回归随机游走漂移 vs. 双锚点平稳收敛

在 `25 FPS` 流式生成中连续推演 `60 s`（$t = 1{,}500$ 帧、$D = 8$、$\sigma = 0.025$）：（1）按式 `(19-8)` 推导开环自回归末帧理论均方根误差 $\mathrm{RMSE}_{\mathrm{AR}}(1500)$；

（2）按式 `(19-10)` 推导拉回强度 $\alpha = 0.18$ 时的平稳渐近误差 $\mathrm{RMSE}_{\mathrm{DA}}(\infty)$ 与理论压缩倍率，并运行 `.venv/bin/python scripts/omni_lab.py run E19-04 --trace`（64 次蒙特卡洛，`seed = 1704`）对照。

> **直觉预判**：开环 1,500 帧按 $\sqrt{1500}\approx 38.7$ 倍把单步噪声放大到接近 `1.0`；绑上 $\alpha=0.18$ 的双锚点橡皮筋后，稳态误差应被压回与单步噪声同量级（约 `0.04`），压缩逾 20 倍。

<details><summary>提示</summary>

独立随机步长方差线性相加得 $\sigma\sqrt{t}$；双锚点收缩后方差为公比 $r=(1-\alpha)^2$ 的等比级数求和。

</details>

<details><summary>关键一步</summary>

展开分母 $1 - (1-\alpha)^2 = 2\alpha - \alpha^2 = 2(0.18) - 0.18^2 = 0.3276$，开根号后除到 $\sigma = 0.025$ 之下。

</details>

<details><summary>最终答案</summary>

1. 开环自回归：$\mathrm{RMSE}_{\mathrm{AR}}(1500) = 0.025\sqrt{1500} \approx \mathbf{0.9682}$，脚本 64 次仿真实测末帧 RMS 为 **`1.0049`**。
2. 双锚点时间强制：$1-\alpha = 0.82$ 且 $0.82^{3000}\approx 0$，渐近稳态 $\mathrm{RMSE}_{\mathrm{DA}}(\infty) = 0.025/\sqrt{2\times 0.18 - 0.18^2} = 0.025/\sqrt{0.3276} \approx \mathbf{0.0437}$（理论压缩 `22.17×`）；仿真实测 **`0.0446`**，压低 **`22.51×`**。切忌把分母 $2\alpha - \alpha^2$ 错写成 $1-\alpha^2$。

</details>

<a id="e19-07"></a>

#### E19-07：`[热身 · 纸笔]` 实时看屏自适应抽帧 token 账本与 2026-12-25 费率校准

某桌面助手运行 $T = 3{,}600\ \mathrm{s}$（1 小时），每帧 $N_{\mathrm{tok}} = 258$ 视觉 token，按脚本教学单价 `1.00 USD / 1M` token 计费，活跃占比 $\rho_{\mathrm{act}} = 25\%$，活跃 `1.0 FPS`、空闲 `0.3 FPS`。

（1）运行 `.venv/bin/python scripts/omni_lab.py run E19-07 --trace` 按式 `(19-15)` 核算有效帧率、1 小时视觉 token 与费用，对比固定 `1.0 FPS`、`5.0 FPS` 与纯空闲（$\rho_{\mathrm{act}} = 0\%$）；

（2）对照 **2026-12-25** 现行商用接口（`gemini-live-1` 1 FPS 视频约 `0.015 USD/min`、`gpt-live-1.2` 全双工 AV `0.07 USD/min` / 待机 `0.02 USD/min`），校准按 token 计费与按会话分钟计费两类成本优化的差异。

> **直觉预判**：把 75% 空闲时间降到 `0.3 FPS` 后，有效帧率应被砍掉一半以上；但按分钟计费的平台只降帧率省不了钱，必须靠待机状态切换才能降费。

<details><summary>提示</summary>

先按式 `(19-15)` 算加权有效帧率 $f_{\mathrm{eff}} = \rho_{\mathrm{act}}f_{\mathrm{act}} + (1-\rho_{\mathrm{act}})f_{\mathrm{idle}}$，再乘总秒数 `3,600` 与单帧 `258` token。

</details>

<details><summary>关键一步</summary>

$f_{\mathrm{eff}} = 0.25\times 1.0 + 0.75\times 0.3 = 0.475\ \mathrm{FPS}$，相对固定 `1.0 FPS` 节约比例为 $1 - 0.475/1.0 = 52.50\%$。

</details>

<details><summary>最终答案</summary>

1. 脚本精确核算：有效帧率 $f_{\mathrm{eff}} = \mathbf{0.475\ \mathrm{FPS}}$，1 小时总视觉 token $N_{\mathrm{vis}} = 3600\times 0.475\times 258 = \mathbf{441{,}180}$，教学费用 **`0.4412 USD`**；较固定 `1.0 FPS`（`928,800` token、`0.9288 USD`）省 **`52.50%`**，较固定 `5.0 FPS`（`4,644,000` token、`4.6440 USD`）省 **`90.50%`**；纯空闲（`0.300 FPS`）消耗 `278,640` token（`0.2786 USD`），较 `1 / 5 FPS` 分别省 **`70.0% / 94.0%`**。
2. 2026-12-25 费率校准：教学口径 `1.00 USD / 1M` 视觉 token 对应固定 1 FPS 约 `0.9288 USD/h`，与 `gemini-live-1`（`0.015 USD/min` = `0.90 USD/h`）处于同一量级，降低 FPS 可直接省钱；但在 `gpt-live-1.2`（`0.07 USD/min` 音视频、`0.02 USD/min` 待机）等按会话秒计费平台上，单纯降 FPS 不会线性降费，必须借端侧事件门控把静默期切入待机档才能省下 `0.05 USD/min` 差额。

</details>

<a id="e19-10"></a>

#### E19-10：`[核心 · 推导]` `VoiceGuard` 本地急停运动学包络 vs. 动作块延迟墙

在教学假设下，机械臂以初速 $v_0 = 0.35\ \mathrm{m/s}$ 接近用户，安全净空 $d_{\mathrm{clear}} = 15\ \mathrm{cm}$，最大制动减速度 $a_{\mathrm{brake}} = 2.5\ \mathrm{m/s^2}$，本地硬件旁路开销合计 $65\ \mathrm{ms}$（采帧 `20` + 检测 `35` + 总线 `10`）。

运行 `.venv/bin/python scripts/omni_lab.py run E19-10 --trace` 按式 `(19-19)`～`(19-20)` 对比以下三种架构的总制动距离 $d_{\mathrm{stop}}$、安全余量与最高安全速度 $v_{\max}$：（a）本地急停旁路（`65 ms`）；（b）叠加云端 `320 ms` + 平均半块 `500 ms`（`885 ms`）；（c）叠加云端 `320 ms` + 满块 `1,000 ms`（`1,385 ms`）。

> **直觉预判**：纯刹车减速才滑行不到 `3 cm`，真正要命的是等云端和动作块的那一秒多——光反应段就会白白往前冲出几十厘米，远远撞穿 `15 cm` 安全红线。

<details><summary>提示</summary>

先算与延迟无关的纯匀减速距离 $d_{\mathrm{decel}} = v_0^2 / (2a_{\mathrm{brake}})$，再把三档总反应时间换算成秒乘以 $v_0$ 叠加。

</details>

<details><summary>关键一步</summary>

公共匀减速段 $d_{\mathrm{decel}} = 0.35^2/(2\times 2.5) = 0.0245\ \mathrm{m} = 2.45\ \mathrm{cm}$，满块反应滑行 $0.35\times 1.385 = 48.475\ \mathrm{cm}$。

</details>

<details><summary>最终答案</summary>

1. 公共匀减速段 $d_{\mathrm{decel}} = \mathbf{2.45\ \mathrm{cm}}$，公共常数 $2d_{\mathrm{clear}}/a_{\mathrm{brake}} = 0.12$。
2. 三方案对比：（a）本地 `65.0 ms`：反应滑行 `2.275 cm`，总计 $d_{\mathrm{stop}} = \mathbf{4.725\ \mathrm{cm}}$（脚本银行家舍入 `4.72 cm`，余量 `10.275 cm`），$v_{\max} = \mathbf{0.719\ \mathrm{m/s}}$；（b）云端+半块 `885.0 ms`：反应滑行 `30.975 cm`，总计 **`33.425 cm`**（脚本 `33.42 cm`，违例冲出 `18.425 cm`），$v_{\max} = \mathbf{0.163\ \mathrm{m/s}}$；（c）云端+满块 `1,385.0 ms`：反应滑行 `48.475 cm`，总计 **`50.925 cm`**（脚本 `50.92 cm`，违例冲出 `35.925 cm`），$v_{\max} = \mathbf{0.107\ \mathrm{m/s}}$。

</details>

<details><summary>拓展练习（7 题）：多时钟、打断、ASD、GUI、接触声学与眼镜功耗</summary>

> 含 7 道拓展题：E19-03 / E19-05 / E19-06 / E19-08 / E19-09 / E19-11 / E19-12。

<a id="e19-03"></a>

#### E19-03：`[核心 · 推导]` 异构多时钟漂移与 25 Hz 至 90 Hz 重采样权衡

某数字人运行 `16 kHz` 音频主时钟、`25 Hz` 口型时钟（相对频偏 `+100 ppm`）与 `90 Hz` 3DGS 渲染时钟：（1）手算时钟比、`60 min` 累计漂移及 `25 Hz` ZOH 的均值、真实 RMS 与去均值抖动标准差；（2）运行 `E19-03` 对 `2.0 s` 的 `2.5 Hz` 张口包络做 `25→90 Hz` 重采样，对比因果 ZOH、因果 FOH 与 1 帧前瞻线性插值的 RMSE 与最大帧间跳变。

<details><summary>参考解答</summary>

1. 时钟比 $90/25 = \mathbf{3.6}$；`60 min` 漂移 $\delta_{\mathrm{drift}} = 10^{-3}\times 3600\times 100 = \mathbf{360.0\ \mathrm{ms}}$（特写下界 `6×`）；`25 Hz`（$T_k=40.0\ \mathrm{ms}$）均匀相位 ZOH 均值 **`20.0 ms`**、真实 RMS $T_k/\sqrt{3}\approx\mathbf{23.094\ \mathrm{ms}}$、抖动标准差 $T_k/\sqrt{12}\approx\mathbf{11.547\ \mathrm{ms}}$（离散 18 拍网格为 `18.889 / 11.529 / 22.129 ms`）。
2. 重采样实测：ZOH（`0 ms` 前瞻）RMSE **`0.12470`**、最大跳变 **`0.3090`**；FOH（`0 ms` 前瞻）RMSE **`0.06468`**；1 帧前瞻线性（`40.0 ms` 前瞻）RMSE **`0.01253`**、最大跳变 **`0.0858`**。

</details>

<a id="e19-05"></a>

#### E19-05：`[实验 · 零 GPU]` 全双工打断三策略运动学对比与双轨倾听相关性

在 `25 FPS`、长 `3.2 s` 的四维表情轨迹中，第 30 帧收到打断且队列尚余 8 帧：（1）手算排空队列的无声空嚼时长，按式 `(19-11)` 与脚本对比硬截断、排空与 `120 ms`（3 帧）升余弦阻尼的峰值速度与加速度；（2）对比 `10 s` 倾听片段中 `200 ms` 因果韵律点头与 `3 s` 静态循环的峰值互相关。

<details><summary>参考解答</summary>

1. 排空 8 帧产生 $8\times 40 = \mathbf{320.0\ \mathrm{ms}}$ 无声空嚼；硬截断无空嚼但峰值速度 **`0.5713`**、峰值加速度 **`0.5718`**；`120 ms` 升余弦阻尼压低峰值速度 `1.91×` 至 **`0.2987`**、峰值加速度 `3.74×` 至 **`0.1527`**。
2. 因果双轨倾听点头互相关达 **`0.4803`**，3 s 静态循环仅 **`-0.0153`**。

</details>

<a id="e19-06"></a>

#### E19-06：`[挑战 ★ · 推导]` 三人脸主动说话人检测（ASD）与 AV-ASR 同口型天花板

（1）三人同框 $p_{\mathrm{vad}}=0.92$、音唇相关 $c=(0.08, 0.78, 0.14)$、$T_{\mathrm{temp}}=0.18$，按式 `(19-12)` 求纯音频与融合后验及信息增益 $\Delta H_{\mathrm{ASD}}$（单位 `bit`）。（2）在式 `(19-13)`～`(19-14)` 取 $p_{a0}=0.03, p_{\mathrm{vis}}=0.36, \gamma_0=-2\ \mathrm{dB}, \beta_{\mathrm{snr}}=0.30$，手算 `-5 dB` 与 `-15 dB` 下的词错率及 `20%` 目标错率处的等效 SNR 增益。

<details><summary>参考解答</summary>

1. 纯音频均分 `0.3067`、熵 `1.5850 bit`；融合空间权重 $w=(0.0195, 0.9533, 0.0272)$，2 号人脸后验 **`0.8770`**，融合熵 `0.3182 bit`，信息增益 $\Delta H_{\mathrm{ASD}} = \mathbf{1.2668\ \mathrm{bit}}$。
2. `-5 dB` 时 $p_{\mathrm{exc}}(-5) \approx 0.7109$，纯音频 WER **`71.96%`**、AV-ASR **`26.46%`**；`-15 dB` 时 $p_{\mathrm{exc}}(-15)\approx 0.9802$，纯音频 `98.08%`、AV-ASR **`35.35%`**（逼近 `36%` 同口型上限）；`e* = 0.20` 处 $\Delta\mathrm{SNR}_{\mathrm{eff}} = \ln(0.80/0.16)/0.30 = \ln 5 / 0.30 \approx \mathbf{5.36\ \mathrm{dB}}$。

</details>

<a id="e19-08"></a>

#### E19-08：`[实验 · 零 GPU]` Voice-to-GUI 混合定位、打断回滚与不可逆确认门控

四步发票流依次为：步 1 打开仪表盘（DOM，可逆，`0.45 s`）、步 2 筛选 Q3（DOM，可逆，`0.35 s`）、步 3 画布导出（像素，可逆，`1.40 s`）、步 4 提交电汇（DOM，不可逆，`0.40 s`）。推演并核验：（a）未授权；（b）已授权完整运行；（c）已授权且 `t = 1.10 s` 语音打断。

<details><summary>参考解答</summary>

四步累计完成时刻 `0.45 / 0.80 / 2.20 / 2.60 s`：（a）未授权停在 `AWAITING_VOICE_CONFIRMATION`（耗时 `2.20 s`，拦截步 4）；（b）完整运行耗时 **`2.60 s`**（DOM `1.20 s`，单步像素占 **`1.40 s` / `53.8%`**）；（c）`t = 1.10 s` 打断进入 `INTERRUPTED_AND_ROLLED_BACK`，取消 `[步 3, 步 4]` 并逆序生成补偿计划 `[步 2, 步 1]`。

</details>

<a id="e19-09"></a>

#### E19-09：`[挑战 ★ · 实验]` Audio-VLA 接触声学高频隔离与撞击/打滑峰度鉴别

在 `16 kHz / 2.56 s` 合成接触信号（`seed = 1709`，`85/170/255 Hz` 伺服嗡鸣，`0.80 s` 卡扣、`1.55–2.00 s` 打滑）上，按 §19.5.2 的高频隔离接触检测口径（高通截止 `f_c = 2 kHz`、前缀 $\mathcal{B}$ 中位绝对偏差 `1.4826 × MAD` 异常分 $z[\ell] \ge 5.5$ 与活跃段原始四阶峰度 $\kappa_{\mathrm{raw}}$）取 `10 ms` 窗、`5 ms` 帧移运行 `E19-09`：（1）报告低频抑嗡 dB 与两起事件的离线起点、活跃时长及原始峰度 $\kappa_{\mathrm{raw}}$；（2）解释为何用前缀 $\mathcal{B}$ 的中位数加 `1.4826 × MAD` 替代全局均值/标准差，以及 $\kappa_{\mathrm{raw}}$ 与超额峰度 $\kappa_{\mathrm{ex}}$ 的区别。

<details><summary>参考解答</summary>

1. 基线段抑嗡 **`37.48 dB`**；检出事件 1 瞬态卡扣（离线起点 `0.795 s`，误差 `5.0 ms`，活跃 `10.0 ms`，$\kappa_{\mathrm{raw}}=\mathbf{10.37}$）与事件 2 持续打滑（起点 `1.550 s`，活跃 `445.0 ms`，$\kappa_{\mathrm{raw}}=\mathbf{3.71}$）。
2. 前缀 $\mathcal{B}$ 上的中位数与 `1.4826 × MAD` 具 `50%` 崩溃点，避免 `445 ms` 打滑（占总长 `17.4%`）抬高全局阈值掩盖自身；原始峰度 $\kappa_{\mathrm{raw}}$ 高斯值为 `3.0`，比第 20 章超额峰度 $\kappa_{\mathrm{ex}} = \kappa_{\mathrm{raw}} - 3$ 高出常数 `3`。

</details>

<a id="e19-11"></a>

#### E19-11：`[挑战 ★ · 推导]` `SocialVLA` 副语言惊呼与视觉退缩多模态提前干预

在 `25 FPS`（每帧 `40 ms`）网关中，设 $\pi_0 = 0.05$、$\theta_{\mathrm{hold}} = 3.5$，未激活通道停在先验 `0.05`。第 5 帧 $p_g=0.42$，第 6 帧 $p_g=0.68, p_v=0.35$；口头停机第 13 帧 $p_s=0.48$，第 14 帧 $p_s=0.88$。按式 `(19-21)` 求两条路径触发时刻与 `0.35 m/s` 臂速下避免的滑行距离。

<details><summary>参考解答</summary>

基线先验对数几率 $\ln(0.05/0.95) \approx -2.9444$。多模态路径第 5 帧（`200 ms`）$\mathrm{LLR} = \ln(0.42/0.58) - \ln(0.05/0.95) \approx 2.6217 < 3.5$；第 6 帧（**`240.0 ms`**）$\mathrm{LLR} = 3.6982 + 2.3254 = \mathbf{6.0236} \ge 3.5$ 即刻触发。纯口头第 13 帧 `2.8644 < 3.5`，第 14 帧（**`560.0 ms`**）`4.9369 >= 3.5` 触发。多模态抢出 **`320.0 ms`**，少滑行 $0.35\times 0.320 = \mathbf{11.20\ \mathrm{cm}}$。

</details>

<a id="e19-12"></a>

#### E19-12：`[热身 · 纸笔]` 智能眼镜 770 mWh 端云协同功耗与温控续航核算

智能眼镜内置 `200 mAh / 3.85 V` 电池，镜腿温控上限 `800 mW`，$P_{\mathrm{base}}=160\ \mathrm{mW}$、$P_{\mathrm{edge}}=45\ \mathrm{mW}$、$P_{\mathrm{cloud}}=1{,}450\ \mathrm{mW}$。按 §19.5.4 的端云门控平均功耗关系 $P_{\mathrm{avg}} = P_{\mathrm{base}} + P_{\mathrm{edge}} + d_{\mathrm{cloud}}P_{\mathrm{cloud}}$ 与电池容量 $E_{\mathrm{batt}} = 200 \times 3.85\ \mathrm{mWh}$，对比全时云推流（$d_{\mathrm{cloud}}=100\%$）与端云门控（$d_{\mathrm{cloud}}=8\%$）的平均功耗、温控合规性与连续续航及提升倍率。

<details><summary>参考解答</summary>

电池总能量 $E_{\mathrm{bat}} = 200\times 3.85 = \mathbf{770.0\ \mathrm{mWh}}$。全时推流 $P_{\mathrm{avg}} = 160 + 45 + 1450 = \mathbf{1{,}655.0\ \mathrm{mW}}$（超 `800 mW` 违例），续航 $60\times 770/1655 \approx \mathbf{27.9\ \mathrm{min}}$；端云 `8%` 门控 $P_{\mathrm{avg}} = 205 + 116 = \mathbf{321.0\ \mathrm{mW}}$（余量 `479 mW`），续航 $60\times 770/321 \approx \mathbf{143.9\ \mathrm{min}}$，续航拉长 **`5.16×`**。

</details>

</details>

---

<a id="cap-19"></a>

## 系统设计 Capstone（CAP-19）

> **回溯主章核心原理**：结合 [第 19 章 §19.2（实时音频驱动数字人与双工阻尼）](../chapters/19_embodied-av-avatars-gui-agents.md#sec-19-2) 与 [§19.5（具身安全急停旁路）](../chapters/19_embodied-av-avatars-gui-agents.md#sec-19-5) 完成架构权衡与指标核算。

### 场景与系统目标（承接 Case-09）

为一间高噪车间服务台设计一套**双轨具身视听交互系统**：前端面对车间机械噪声与多说话人干扰，交互侧须驱动 `90 Hz` 实时数字人面孔提供语音问答，执行侧则连接一台以 $v_0 = 1.0\ \mathrm{m/s}$ 巡航、最大制动减速度 $a_{\mathrm{brake}} = 2.0\ \mathrm{m/s^2}$ 的协作机械臂（人机安全净空红线 $d_{\mathrm{clear}} = 40.0\ \mathrm{cm}$）。请交付一份可落地的端到端架构设计文档，满足以下四项硬约束：

1. **4 麦物理前端契约**：采用同源时钟 `4` 麦均匀线阵（间距 `4 cm`），按“原始相干 PCM $\to$ AEC $\to$ WPE $\to$ MVDR 零陷波束”顺序输出，严守先阵列、后神经编码边界（说明为何不能先单麦独立压缩再上云波束形成）。
2. **`90 Hz` 数字人口型同步与锁相门禁**：以 `24 kHz` 硬件音频主时钟派生全链路共享呈现时间戳（PTS），按全仓统一符号 $\Delta_{\mathrm{AV}} = t_{\mathrm{vid}} - t_{\mathrm{aud}}$ 严守 **ITU-R BT.1359 安全窗 `[-125, +45] ms`** 与 **EBU R37 特写严格窗 `[-60, +40] ms`**；说明 `3DGS / Blendshape 90 Hz`（渲染 `< 45 ms`）与 `2D` 像素视频扩散（`> 350 ms`）在持音缓冲与首包延迟上的取舍，并给出打断瞬间 `120 ms` 升余弦阻尼收口参数。
3. **ISO 13850 硬件急停旁路与双轨时钟隔离**：遵照机械安全急停原则（ISO 13850：急停回路独立于慢速可编程规划与云端网络，触发后硬中断直达伺服抱闸并锁定至人工复位），设计 `< 50 ms` 本地硬件急停旁路（含 `> 2 kHz` 接触声高频监测与惊呼/退缩多模态预警），核验 `35 ms` 触发延迟下的总制动位移与安全余量。
4. **双项强制故障推演**（须逐项给出定量核算与架构级修复）：
   - **故障推演 A（口型同步失锁与 `LSE-C` 评测盲点）**：上线后某版本将音视频拆至独立节点转码且未启用 PTS 持音锁相，线上日志显示 SyncNet `LSE-C = 1.10`（看似良好），但抽检发现声音整体滞后画面 `120 ms`（$\Delta_{\mathrm{AV}} = -120\ \mathrm{ms}$）。请判定其相对 BT.1359 与 EBU R37 两道窗口的合规状态，拆解为何不能单靠 `LSE-C` 放行，并设计双联门禁与修复方案。
   - **故障推演 B（云端急停路由叠动作块阻塞酿成撞击）**：某次发版将“停！”口令识别迁回云端且等待当前 `0.5 s` 动作块播完，导致总触发延迟升至 `730 ms`。在 $v_0 = 1.0\ \mathrm{m/s}$、$a_{\mathrm{brake}} = 2.0\ \mathrm{m/s^2}$、$d_{\mathrm{clear}} = 40.0\ \mathrm{cm}$ 下，计算发生撞击的精确时刻与最终越线距离，并给出符合 ISO 13850 的端侧隔离与降级保护方案。

<details><summary>100 分评审量规（CAP-19 Rubric）与参考要点</summary>

| 评审维度 | 分值 | 满分核心判据（定量与工程要点） |
|---|---:|---|
| **1. 4 麦物理前端与多时钟锁相** | **25 分** | 明确同源时钟相干 PCM 域先做 AEC $\to$ WPE $\to$ MVDR 再进神经编码；引用相位破坏律（`60°` 独立抖动跌 `14.7 dB` SINR）；以 `24 kHz` 音频主时钟作唯一 PTS 原点并配 PLL/ASRC 补偿 `100 ppm` 晶振漂移（1 小时 `360 ms`）。 |
| **2. 90 Hz 口型同步与双窗口门禁** | **25 分** | 准确使用 $\Delta_{\mathrm{AV}} = t_{\mathrm{vid}} - t_{\mathrm{aud}}$ 且符号不写反；区分 **ITU-R BT.1359 `[-125, +45] ms`** 与 **EBU R37 `[-60, +40] ms`**；论证 `90 Hz` 3DGS/Blendshape（`< 45 ms`）较 2D 扩散（`> 350 ms`）在首包与持音上的决定性优势；补齐打断 `120 ms`（$K=3$）升余弦阻尼。 |
| **3. ISO 13850 本地硬件急停与安全隔离** | **30 分** | 独立铺设绕开云端 LLM 与 `0.5～2.0 s` 动作块的本地硬件急停旁路；算清 $d_{\mathrm{decel}} = 1.0^2 / (2\times 2.0) = \mathbf{25.0\ \mathrm{cm}}$，加上 `35 ms` 反应滑行 `3.5 cm` 得总制动 **`28.5 cm`**（稳留 **`11.5 cm`** 净空）；叠加 `> 2 kHz` 接触声与多模态惊呼/退缩预警，并注明实体机须按 ISO/TS 15066 与 ISO 13850 做硬线安全认证。 |
| **4. 两项故障推演定量分析与修复** | **20 分** | **推演 A（10 分）**：指明 $\Delta_{\mathrm{AV}} = -120\ \mathrm{ms}$ 虽贴近 BT.1359 `-125 ms` 边线，但已越出 EBU R37 `-60 ms` 特写窗 `60 ms`；指出 `LSE-C` 仅度量谷底尖锐度而掩盖恒定滞后，门禁须联合卡死 $\lvert\hat{\Delta}_{\mathrm{AV}}\rvert$ 落窗与零偏移距离 $d(0)$，并通过共享 PTS 持音锁相修复。<br>**推演 B（10 分）**：算清 `730 ms` 反应阶段匀速滑行 **`73.0 cm`**，早在 **`t = 400 ms`** 即撞穿 `40.0 cm` 红线（最终 `1,230 ms` 停在 **`98.0 cm`**，越线 **`58.0 cm`**）；修复须将急停下沉至本地硬件硬中断旁路，在心跳丢失或云端超时时自动限速或安全抱闸。 |

</details>

---

> **本章如果只记住 3 件事 & 下一章阅读导航**
>
> 1. **跨时钟系统必须以音频主时钟作唯一 PTS 原点**：数字人用持音缓冲把唇音残差压进 `[-60, +40] ms` 特写红线，用双锚点时间强制锁死分钟级漂移，并用 `120 ms` 升余弦阻尼化解打断抽搐与空嚼；
> 2. **看屏与 GUI 代理靠节流降本、靠确认闸门兜安全**：自适应抽帧（`1.0/0.3 FPS`）加丢旧保新控制视觉账单，生产编排坚持 DOM/a11y 优先、在途可逆回滚与高危写操作语音硬确认；
> 3. **具身机器人安全回路绝不交给云端或动作块**：超过 `2 kHz` 的高频接触声能补足视觉遮挡盲区，而生命安全急停必须走 `< 100 ms` 本地硬件旁路（叠加惊呼/退缩多模态预警），防止 1 秒动作块酿成物理撞击。
>
> **下一章阅读导航**：走完物理空间的数字人与具身交互后，进入全书最后一篇正文前沿专题 **[第 20 章 · 临床病理、神经脑机语音与生物工业声学](../chapters/20_clinical-neuro-and-scientific-acoustics.md)**，看看当语音基础模型跳出“流利健康成人空气可听语音”假设时，会面对哪些跨学科物理定律。
