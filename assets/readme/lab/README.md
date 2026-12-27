# 免安装离线浏览器互动实验室与微模拟器（`assets/readme/lab/`）

🌐 **简体中文** ｜ [English](README_EN.md)

本目录包含全书全部 **17 枚**免安装、离线可运行、支持中英一键切换、浅/暗双主题以及 `?embed=1&tab=<name>` 单概念聚焦嵌入的交互式浏览器工具：**6 个综合实验室（`Lab 1`–`Lab 6`）+ 11 枚章节微模拟器（`Sim-01`–`Sim-19`）**。全部工具均在浏览器本地完成确定性数学计算与 Canvas/SVG 绘图，不依赖后端服务器、GPU 或外部 CDN；含合成音频、实时 WebAudio 发声或随仓真实人声听诊条（Audio Pack v2）的工具均默认静音、禁用自动播放（静态 WAV 统一 `controls preload="none"`），并附带固定导出增益与音量安全提示。各工具在独立打开与 `?embed=1` 嵌入态下均保留引导提示（嵌入态自动收紧页眉并保留精简引导），并支持通过 `?tab=...` 直达聚焦子面板。

> **建议体验顺序**：初次接触全模态音频的读者可先体验 **Lab 1**、**Lab 4** 与 **Sim-01**（★ 入门基础，各约 3 分钟），再按阅读进度进入各章专项微模拟器（**Sim-02 / 04 / 09 / 12 / 13 / 14 / 16 / 17 / 18 / 19**）与 **Lab 2 / Lab 3**（★★ 架构与生成），最后深入 **Lab 5 / Lab 6**（★★★ 对齐与部署）。

## 一、6 个综合互动实验室（`lab01`–`lab06`）

| 实验室 | 难度 / 耗时 | 在线体验 (GitHub Pages) | 本地离线 (`.html`) | 关联章节 | 核心实验、聚焦页签与一键反例 | 状态 |
|---|---|---|---|---|---|---|
| **Lab 1** | ★ 入门 · 3 分钟 | [▶ 在线打开](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab01_mel_rvq_codec.html) | [`lab01_mel_rvq_codec.html`](lab01_mel_rvq_codec.html) | 入门前哨、第 2、3、20 章 | 真实 RVQ / FSQ 码本深度（$Q=1\sim 8$）码率失真听辨与残差频谱；接入 Audio Pack v2 真实咖啡馆/密集擦音对照听诊条；反例：普通话四声轮廓在 $Q=1$ 极低码率下被拉平为阶梯 | 已发布 |
| **Lab 2** | ★★ 进阶 · 4 分钟 | [▶ 在线打开](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab02_delay_pattern_tmrope.html) | [`lab02_delay_pattern_tmrope.html`](lab02_delay_pattern_tmrope.html) | 第 6 章 | 六种多流自回归与音视频同步排布（Flatten / Parallel / MusicGen Delay / Moshi RQ-Depth / Qwen2.5 40 ms & Qwen3 80 ms 3D TMRoPE）；反例：10 分钟 75 Hz × 8 码本展平引发 KV Cache 与步数暴涨 | 已发布 |
| **Lab 3** | ★★ 进阶 · 4 分钟 | [▶ 在线打开](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab03_flow_matching_ode.html) | [`lab03_flow_matching_ode.html`](lab03_flow_matching_ode.html) | 第 5、8 章 | OT-CFM 直线流、弯曲扩散 VP-SDE 与 2 步 MeanFlow 蒸馏 ODE 求解及共振峰音频合成；接入 Audio Pack v2 同句四情真实人声听诊条；反例 A：$w_{\mathrm{cfg}}=8.0$ 过冲金属削波；反例 B：2 步朴素 Euler 弯曲扩散坍缩 | 已发布 |
| **Lab 4** | ★ 入门 · 3 分钟 | [▶ 在线打开](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab04_duplex_latency_bargein.html) | [`lab04_duplex_latency_bargein.html`](lab04_duplex_latency_bargein.html) | 入门前哨、第 9、10 章 | 级联管线（1150 ms）与原生全双工（320 ms）五态机、延迟瀑布、三轨实时计费与打断回滚追踪；接入 Audio Pack v2 立体声回馈词/抢话/回声自打断听诊条；反例：咖啡馆噪声叠加用户“嗯/对”回馈词误打断 | 已发布 |
| **Lab 5** | ★★★ 深潜 · 5 分钟 | [▶ 在线打开](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab05_grpo_diffro_alignment.html) | [`lab05_grpo_diffro_alignment.html`](lab05_grpo_diffro_alignment.html) | 第 13 章、附录 C（§23.1） | **Tab 1** 对照合成语音、代理 WER 与模拟自然度并接入 Audio Pack v2 中英文同句真诚 vs 反讽听诊条；**Tab 2** 观察 GRPO 同分组；**Tab 3** 比较 GSPO 与 GRPO 路由波动；**Tab 4** 调节 DiffRO 温度对比软采样与直通估计（支持 `?tab=wer\|grpo\|gspo\|diffro`） | 已发布 |
| **Lab 6** | ★★★ 深潜 · 5 分钟 | [▶ 在线打开](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab06_quantization_vram_spatial.html) | [`lab06_quantization_vram_spatial.html`](lab06_quantization_vram_spatial.html) | 第 14、18 章、附录 C（§23.6） | **6A** 估算 H100 并发、调节激活峰度并对照 T-Mimi 表 2（50k 步混合精度 / 全 INT8 / 全 INT4 的 PESQ-WB 分别为 2.99 / 2.74 / 2.32），附带合成脉冲嗡鸣音频试听；**6B** 拖动方位罗盘实时触发 WebAudio StereoPanner / ITD-ILD 双耳方位移动与单声道坍缩（支持 `?tab=6a\|6b`） | 已发布 |

## 二、11 枚章节微模拟器（`sim01`–`sim19`）

| 微模拟器 | 难度 / 耗时 | 在线体验 (GitHub Pages) | 本地离线 (`.html`) | 关联章节 | 核心数学核与交互反例 | 状态 |
|---|---|---|---|---|---|---|
| **Sim-01** | ★ 入门 · 3 分钟 | [▶ 在线打开](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/sim01_math_sampling_stft_rope.html) | [`sim01_math_sampling_stft_rope.html`](sim01_math_sampling_stft_rope.html) | 第 0 章（数学基石） | 真实 Radix-2 FFT 采样混叠与均匀量化（附 WebAudio 原始高频 vs 混叠怪音试听）、周期 Hann 窗 STFT 时频权衡、RoPE 复平面旋转矩阵（支持 `?tab=all\|a\|b\|c`） | 已发布 |
| **Sim-02** | ★★ 进阶 · 3 分钟 | [▶ 在线打开](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/sim02_frontend_mel_rf.html) | [`sim02_frontend_mel_rf.html`](sim02_frontend_mel_rf.html) | 第 2 章 | HTK 单位峰与 Slaney 单位面积梅尔滤波器组对比及白噪声高频倾斜效应；接入 Audio Pack v2 中英文密集擦音与咖啡馆噪声听诊条；多层因果/居中/空洞 Conv1D 精确感受野（支持 `?tab=mel\|rf`） | 已发布 |
| **Sim-04** | ★★ 进阶 · 4 分钟 | [▶ 在线打开](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/sim04_ctc_rnnt_lattice.html) | [`sim04_ctc_rnnt_lattice.html`](sim04_ctc_rnnt_lattice.html) | 第 4 章 | 对数域 CTC 前向-后向精确 DP（空白 $\varepsilon$ 分隔重复字母）与二维 $(t, u)$ RNN-T / TDT 跨帧跳步格点规划；反例：极速说话 $U > T$ 下 CTC 归零而 RNN-T 可行（支持 `?tab=ctc\|rnnt`） | 已发布 |
| **Sim-09** | ★★ 进阶 · 4 分钟 | [▶ 在线打开](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/sim09_data_mix_replay.html) | [`sim09_data_mix_replay.html`](sim09_data_mix_replay.html) | 第 11、12 章 | 温度缩放五域混合 $p_i \propto D_i^{1/T_{\mathrm{mix}}}$ 与香农有效熵、闭式文本回放防遗忘 ODE（式 12-4–12-5）与 §11.5.3 教学漂移上界、长语音 DPO 长度偏置翻号与 SimPO 对照（支持 `?tab=mix\|replay\|dpo`） | 已发布 |
| **Sim-12** | ★ 入门 · 3 分钟 | [▶ 在线打开](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/sim12_wer_cer_mer_diff.html) | [`sim12_wer_cer_mer_diff.html`](sim12_wer_cer_mer_diff.html) | 第 15 章 | 6 枚独立文本归一化开关与精确 Wagner-Fischer Levenshtein DP 逐词对齐，实时拆解 WER / CER / 中英混说 MER；反例：单边归一化制造幽灵错误 | 已发布 |
| **Sim-13** | ★★ 进阶 · 4 分钟 | [▶ 在线打开](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/sim13_watermark_privacy.html) | [`sim13_watermark_privacy.html`](sim13_watermark_privacy.html) | 第 16 章 | 三代音频水印精确二项检验 $p$ 值与香农容量（式 16-12）及 Deepfake-Eval-2024 野外压测、McAdams 共振峰极角弯曲、2026-12-25 合规决策表；接入 Audio Pack v2 干净 vs +5 dB 噪声母源听诊条（支持 `?tab=wm\|mc\|law`） | 已发布 |
| **Sim-14** | ★★★ 深潜 · 4 分钟 | [▶ 在线打开](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/sim14_masked_diffusion_lm.html) | [`sim14_masked_diffusion_lm.html`](sim14_masked_diffusion_lm.html) | 第 17 章 | 吸收态掩码离散扩散（MDLM）并行解蔽与 $1/\tau$ 考分恒等拉平（2.7726 nats）、$\sigma$-VAE 单路 1 kbps 严带 $[0.1414, 0.25]$ 与高维带宽检核（支持 `?tab=mdlm\|sigma`） | 已发布 |
| **Sim-16** | ★★ 进阶 · 4 分钟 | [▶ 在线打开](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/sim16_av_lipsync_estop.html) | [`sim16_av_lipsync_estop.html`](sim16_av_lipsync_estop.html) | 第 19 章 | ITU-R BT.1359-1 / EBU R37 非对称音画同步容忍窗（含默认静音的手动闪光节拍演示）、具身机器人语音急停阻尼净空与 25→90 Hz 重采样抖动；接入 Audio Pack v2 120 BPM 真实陶鼓（0 ms / +120 ms）与工业轴承噪声急停口令听诊条（支持 `?tab=sync\|estop`） | 已发布 |
| **Sim-17** | ★★ 进阶 · 4 分钟 | [▶ 在线打开](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/sim17_audio_reasoning_sarcasm.html) | [`sim17_audio_reasoning_sarcasm.html`](sim17_audio_reasoning_sarcasm.html) | 第 7 章 | 音频反讽推理与韵律—语义冲突判别：交互调节语速/时长、基频轮廓与声学线索权重，对比纯文本字面解读与声学副语言推理的判别差异及失效反例 | 已发布 |
| **Sim-18** | ★★ 进阶 · 4 分钟 | [▶ 在线打开](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/sim18_duplex_timeline_microscope.html) | [`sim18_duplex_timeline_microscope.html`](sim18_duplex_timeline_microscope.html) | 第 9 章 | 全双工 5 类代表架构（级联半双工、双流并行、时分复用 TDM、双系统异步与帧级融合）毫秒级时间轴显微镜，交互对比说话重叠、回馈词保持与打断响应时序 | 已发布 |
| **Sim-19** | ★★★ 深潜 · 4 分钟 | [▶ 在线打开](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/sim19_serving_rl_step_sandbox.html) | [`sim19_serving_rl_step_sandbox.html`](sim19_serving_rl_step_sandbox.html) | 第 13、14 章 | 200 ms 流式 Serving 延迟预算分解与 GRPO 单步策略更新联调沙盒：交互调节首包/步进耗时、并发批次与组相对优势参数，观察尾延迟超限与训练步进稳定性边界 | 已发布 |

## 三、核心共享资源与离线同目录依赖

全部 17 枚交互工具均通过相对路径加载同目录下的两份零外部依赖共享文件：

| 共享文件 | 职责 | 离线部署要求 |
|---|---|---|
| [`lab_core.css`](lab_core.css) | 浅/暗双主题配色、高对比度控件与响应式栅格样式表 | 须与任意 `.html` 保持在同一目录下 |
| [`lab_core.js`](lab_core.js) | 中英双语切换、浅/暗主题状态、固定增益 PCM16 WAV 编码与通用交互原语 | 须与任意 `.html` 保持在同一目录下 |

> **离线打开方式**：直接在本地文件系统双击任意 `.html` 文件，或从 [`site/index.html`](../../../site/index.html) 导航入口点击打开即可交互运行。**如需将单个或多个工具单独拷贝至其他目录离线演示，必须连同同目录下的 `lab_core.css` 与 `lab_core.js` 一并复制**（若需使用 Audio Pack v2 真实人声听诊条，还须保留到 `assets/audio/v2/` 的相对路径），否则样式、主题、双语控件或音频听诊条将无法加载。使用含音频试听功能的工具前请先调低设备音量，Lab 6 Tab 6B 推荐佩戴耳机体验双耳立体声方位变化。

## 离线交互复验

仓库根目录提供两套离线校验脚本：

1. **确定性数学核与双语 VM 校验（全部 17 枚工具 + 6 实验室数学/WAV 不变量）**：执行 `node assets/readme/lab/export-labs.mjs --check`，检查全部 17 枚工具的离线策略、17 工具切换器与 `?lang=en` 零汉字泄漏，并对 6 个综合实验室核对数学不变量、共用固定导出增益、WAV 编码与模拟页面事件。
2. **真实无头浏览器集成校验（全部 17 枚工具：6 个实验室 + 11 枚微模拟器）**：需 Node.js 22 或更高版本以及 Chrome 或 Chromium；如浏览器安装在自定义位置，可通过环境变量 `CHROME_BIN` 指定可执行文件：

```bash
node assets/readme/lab/check-labs-browser.mjs
```

脚本在临时用户目录启动静音无头浏览器，禁用页面网络后逐一打开本地全部 17 枚 `.html` 文件，在 390 和 1366 像素宽度下分别从中英文入口重放页签切换、参数调整、反例触发、复位与语言往返，并核对无 JS 报错、无非有限数值（`NaN`/`Infinity`）、无横向溢出及有效内联图标。画布与 SVG 检查排除空白输出，图形语义、实机触控与有声试听需另行核对。

## 验证范围与记录

逐次记录日期、输入、设备与声路、采样率、时钟、预热、网络、事件数和故障数。[HB-07 §2.4](../../../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md) 提供合成计时记录示例。

| 验证类别 | 证据与当前范围 |
|---|---|
| 模拟 | 仅覆盖合成信号与离线浏览器交互检查（全部 17 枚工具）。记录所选模式和反例。 |
| 实机回放 | 此处未验证。用目标扬声器和耳机回放，另记回声与打断。 |
| 真人会话 | 此处未验证。先取得同意，仅保留必要数据，明确删除期限与责任人。另报配对结果及不确定性。 |
| 辅助技术 | 此处未验证。记录系统、浏览器及读屏工具，检查键盘焦点、标签、状态更新与移动触控。 |
