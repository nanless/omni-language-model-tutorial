# 免安装离线浏览器互动实验室与微模拟器（`assets/readme/lab/`）

🌐 **简体中文** ｜ [English](README_EN.md)

本目录包含全书全部 **18 枚**免安装、离线可运行的浏览器 HTML 文件：**14 枚活跃交互工具（6 个综合实验室 `Lab 1`～`Lab 6` + 8 枚章节微模拟器 `Sim-01 / 04 / 09 / 12 / 13 / 16 / 17 / 21`）+ 4 枚融合重定向壳（`Sim-02 / 14 / 18 / 19`）**。全部活跃工具支持中英一键切换、浅/暗双主题以及 `?embed=1&tab=<name>` 单概念聚焦嵌入，均在浏览器本地完成确定性数学计算与 Canvas/SVG 绘图，不依赖后端服务器、GPU 或外部 CDN；含合成音频、实时 WebAudio 发声或随仓真实人声听诊条（Audio Pack v2）的工具均默认静音、禁用自动播放（静态 WAV 统一 `controls preload="none"`），并附带固定导出增益与音量安全提示。各工具在独立打开与 `?embed=1` 嵌入态下均保留引导提示（嵌入态自动收紧页眉并保留精简引导），并支持通过 `?tab=...` 直达聚焦子面板。

> **建议体验顺序**：初次接触全模态音频的读者可先体验 **Lab 1**、**Lab 4** 与 **Sim-01**（★ 入门基础，各约 3 分钟），再按阅读进度进入各章专项微模拟器（**Sim-04 / 09 / 12 / 13 / 16 / 17 / 21**）与 **Lab 2 / Lab 3**（★★ 架构、数据打包与生成），最后深入 **Lab 5 / Lab 6**（★★★ 对齐与部署）。

## 一、6 个综合互动实验室（`lab01`～`lab06`）

| 实验室 | 难度 / 耗时 | 在线体验 (GitHub Pages) | 本地离线 (`.html`) | 关联章节（v3.0） | 核心实验、聚焦页签与一键反例 | 状态 |
|---|---|---|---|---|---|---|
| **Lab 1** | ★ 入门 · 3 分钟 | [▶ 在线打开](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab01_mel_rvq_codec.html) | [`lab01_mel_rvq_codec.html`](lab01_mel_rvq_codec.html) | `Ch 00b / Ch 02 / Ch 17` | 真实 RVQ / FSQ 码本深度（$Q=1\sim 8$）码率失真听辨与残差频谱；接入 Audio Pack v2 真实咖啡馆/密集擦音对照听诊条；反例：普通话四声轮廓在 $Q=1$ 极低码率下被拉平为阶梯 | 已发布 |
| **Lab 2** | ★★ 进阶 · 4 分钟 | [▶ 在线打开](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab02_delay_pattern_tmrope.html) | [`lab02_delay_pattern_tmrope.html`](lab02_delay_pattern_tmrope.html) | `Ch 12` | 六种多流自回归与音视频同步排布（Flatten / Parallel / MusicGen Delay / Moshi RQ-Depth / Qwen2.5 40 ms & Qwen3 80 ms 3D TMRoPE）；反例：10 分钟 75 Hz × 8 码本展平引发 KV Cache 与步数暴涨 | 已发布 |
| **Lab 3** | ★★ 进阶 · 4 分钟 | [▶ 在线打开](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab03_flow_matching_ode.html) | [`lab03_flow_matching_ode.html`](lab03_flow_matching_ode.html) | `Ch 35` | OT-CFM 直线流、弯曲扩散 VP-SDE 与 2 步 MeanFlow 蒸馏 ODE 求解，并融合原 `Sim-14` 的吸收态掩码扩散（MDLM）并行解蔽（$1/\tau$ 考分拉平）与 $\sigma$-VAE 1 kbps 严带检核；接入 Audio Pack v2 同句四情真实人声听诊条；反例 A：$w_{\mathrm{cfg}}=8.0$ 过冲金属削波；反例 B：2 步朴素 Euler 弯曲扩散坍缩（支持 `?tab=flow\|mdlm\|sigma`） | 已发布 |
| **Lab 4** | ★ 入门 · 3 分钟 | [▶ 在线打开](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab04_duplex_latency_bargein.html) | [`lab04_duplex_latency_bargein.html`](lab04_duplex_latency_bargein.html) | `Ch 18 / Ch 19 / Ch 21` | 级联管线（1150 ms）与原生全双工（320 ms）五态机、延迟瀑布、三轨实时计费与打断回滚追踪，并融合原 `Sim-18` 的全双工 5 类架构毫秒级时间轴显微镜；接入 Audio Pack v2 立体声回馈词/抢话/回声自打断听诊条；反例：咖啡馆噪声叠加用户“嗯/对”回馈词误打断（支持 `?tab=v2v\|microscope`） | 已发布 |
| **Lab 5** | ★★★ 深潜 · 5 分钟 | [▶ 在线打开](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab05_grpo_diffro_alignment.html) | [`lab05_grpo_diffro_alignment.html`](lab05_grpo_diffro_alignment.html) | `Ch 25 / Ch 26`、附录 C（`§C.1`） | **Tab 1** 对照合成语音、代理 WER 与模拟自然度并接入 Audio Pack v2 中英文同句真诚 vs 反讽听诊条；**Tab 2** 观察 GRPO 同分组与复合裁判（承接原 `Sim-19` RL 入口）；**Tab 3** 比较 GSPO 与 GRPO 路由波动；**Tab 4** 调节 DiffRO 温度对比软采样与直通估计（支持 `?tab=wer\|grpo\|gspo\|diffro`） | 已发布 |
| **Lab 6** | ★★★ 深潜 · 5 分钟 | [▶ 在线打开](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab06_quantization_vram_spatial.html) | [`lab06_quantization_vram_spatial.html`](lab06_quantization_vram_spatial.html) | `Ch 22 / Ch 37`、附录 C（`§C.6`） | **6A** 估算 H100 并发与流式延迟预算（承接原 `Sim-19` 默认服务入口）、调节激活峰度并对照 T-Mimi 表 2（50k 步混合精度 / 全 INT8 / 全 INT4 的 PESQ-WB 分别为 2.99 / 2.74 / 2.32），附带合成脉冲嗡鸣音频试听；**6B** 拖动方位罗盘实时触发 WebAudio StereoPanner / ITD-ILD 双耳方位移动与单声道坍缩（支持 `?tab=6a\|6b`） | 已发布 |

## 二、8 枚活跃章节微模拟器（`sim01 / 04 / 09 / 12 / 13 / 16 / 17 / 21`）

| 微模拟器 | 难度 / 耗时 | 在线体验 (GitHub Pages) | 本地离线 (`.html`) | 关联章节（v3.0） | 核心数学核、聚焦页签与交互反例 | 状态 |
|---|---|---|---|---|---|---|
| **Sim-01** | ★ 入门 · 3 分钟 | [▶ 在线打开](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/sim01_math_sampling_stft_rope.html) | [`sim01_math_sampling_stft_rope.html`](sim01_math_sampling_stft_rope.html) | `Vol.0 / Ch 02` | 真实 Radix-2 FFT 采样混叠与均匀量化（附 WebAudio 原始高频 vs 混叠怪音试听）、周期 Hann 窗 STFT 时频权衡、RoPE 复平面旋转矩阵，并融合原 `Sim-02` 的 HTK/Slaney 梅尔滤波器与多层因果/空洞 Conv1D 精确感受野（支持 `?tab=all\|a\|b\|c\|mel_rf`） | 已发布 |
| **Sim-04** | ★★ 进阶 · 4 分钟 | [▶ 在线打开](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/sim04_ctc_rnnt_lattice.html) | [`sim04_ctc_rnnt_lattice.html`](sim04_ctc_rnnt_lattice.html) | `Ch 06` | 对数域 CTC 前向-后向精确 DP（空白 $\varepsilon$ 分隔重复字母）与二维 $(t, u)$ RNN-T / TDT 跨帧跳步格点规划；反例：极速说话 $U > T$ 下 CTC 归零而 RNN-T 可行（支持 `?tab=ctc\|rnnt`） | 已发布 |
| **Sim-09** | ★★ 进阶 · 4 分钟 | [▶ 在线打开](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/sim09_data_mix_replay.html) | [`sim09_data_mix_replay.html`](sim09_data_mix_replay.html) | `Ch 23 / Ch 24` | 温度缩放五域混合 $p_i \propto D_i^{1/T_{\mathrm{mix}}}$（式 `23-8`）与香农有效熵、闭式纯文本回放防遗忘 ODE 与双模态调和均值（式 `23-9`～`23-10`）、长语音 DPO 长度偏置翻号与 SimPO 均值归一化对照（式 `24-8`～`24-11`；支持 `?tab=mix\|replay\|dpo`） | 已发布 |
| **Sim-12** | ★ 入门 · 3 分钟 | [▶ 在线打开](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/sim12_wer_cer_mer_diff.html) | [`sim12_wer_cer_mer_diff.html`](sim12_wer_cer_mer_diff.html) | `Ch 31` | 6 枚独立文本归一化开关与精确 Wagner-Fischer Levenshtein DP 逐词对齐，实时拆解 WER / CER / 中英混说 MER；反例：单边归一化制造幽灵错误 | 已发布 |
| **Sim-13** | ★★ 进阶 · 4 分钟 | [▶ 在线打开](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/sim13_watermark_privacy.html) | [`sim13_watermark_privacy.html`](sim13_watermark_privacy.html) | `Ch 28` | 三代音频水印精确二项检验 $p$ 值（式 `28-10`）与香农容量（式 `28-12`）及 Deepfake-Eval-2024 野外压测、McAdams 共振峰极角弯曲（式 `28-8`～`28-9`）、`2026-12-25` 合规决策表；接入 Audio Pack v2 干净 vs `+5 dB` 噪声母源听诊条（支持 `?tab=wm\|mc\|law`） | 已发布 |
| **Sim-16** | ★★ 进阶 · 4 分钟 | [▶ 在线打开](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/sim16_av_lipsync_estop.html) | [`sim16_av_lipsync_estop.html`](sim16_av_lipsync_estop.html) | `Ch 37` | ITU-R BT.1359-1 / EBU R37 非对称音画同步容忍窗（含默认静音的手动闪光节拍演示）、具身机器人语音急停阻尼净空与 25→90 Hz 重采样抖动；接入 Audio Pack v2 120 BPM 真实陶鼓（`0 ms / +120 ms`）与工业轴承噪声急停口令听诊条（支持 `?tab=sync\|estop`） | 已发布 |
| **Sim-17** | ★★ 进阶 · 4 分钟 | [▶ 在线打开](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/sim17_audio_reasoning_sarcasm.html) | [`sim17_audio_reasoning_sarcasm.html`](sim17_audio_reasoning_sarcasm.html) | `Ch 11 / Ch 15 / Ch 16` | 音频反讽推理、Audio-CoT 与 SARSteer 正交转向仿真：交互调节语速/时长、基频轮廓与声学线索权重，对比纯文本字面解读与声学副语言推理的判别差异及失效反例 | 已发布 |
| **Sim-21** | ★★ 进阶 · 4 分钟 | [▶ 在线打开](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/sim21_token_packing_mask_formats.html) | [`sim21_token_packing_mask_formats.html`](sim21_token_packing_mask_formats.html) | `Ch 23 / Ch 24 / Ch 30` | 四合一训练打包与数据格式工作台：**Tab 1** Varlen Packing 4D 块对角因果 Mask 与 TMRoPE 跨样本隔离；**Tab 2** `labels = -100` 只掩 Loss 不挡前向注意力对比；**Tab 3** Chat Template `audio_token_id` 与 `masked_scatter` 占位对齐；**Tab 4** 音频封装、采样率、帧率 KV 账本与 21 类工业标注标本对照（支持 `?tab=packing\|labels\|template\|formats`） | 已发布 |

## 三、4 枚融合重定向壳兼容表（`sim02 / 14 / 18 / 19`）

为保持历史书签、外链与 v2.0 章节链接单跳兼容（1-hop redirect），以下 4 枚原独立微模拟器已并入对应活跃工具并保留 `< 1.5 KiB` 轻量重定向壳，跳转时自动透传 `lang`、`embed`、`theme` 参数（规则单源定义于 [`scripts/book_manifest.json`](../../../scripts/book_manifest.json) 的 `v3_architecture.retired_lab_redirects`）：

| 重定向壳文件 | 原微模拟器 | 关联章节（v3.0） | 默认跳转目标 | 指定 `?tab=` 路由映射 | 透传参数 |
|---|---|---|---|---|---|
| [`sim02_frontend_mel_rf.html`](sim02_frontend_mel_rf.html) | Sim-02（梅尔滤波器与感受野） | `Ch 02 / Ch 04` | [`sim01_math_sampling_stft_rope.html?tab=mel_rf`](sim01_math_sampling_stft_rope.html?tab=mel_rf) | `rf` / `conv` / `receptive` → `sim01_math_sampling_stft_rope.html?tab=rf` | `lang`, `embed`, `theme` |
| [`sim14_masked_diffusion_lm.html`](sim14_masked_diffusion_lm.html) | Sim-14（MDLM 与 $\sigma$-VAE） | `Ch 35` | [`lab03_flow_matching_ode.html?tab=mdlm`](lab03_flow_matching_ode.html?tab=mdlm) | `sigma` / `vae` / `continuous` → `lab03_flow_matching_ode.html?tab=sigma` | `lang`, `embed`, `theme` |
| [`sim18_duplex_timeline_microscope.html`](sim18_duplex_timeline_microscope.html) | Sim-18（全双工 5 架构时间轴） | `Ch 18 / Ch 19` | [`lab04_duplex_latency_bargein.html?tab=microscope`](lab04_duplex_latency_bargein.html?tab=microscope) | 统一跳转至默认目标 `?tab=microscope` | `lang`, `embed`, `theme` |
| [`sim19_serving_rl_step_sandbox.html`](sim19_serving_rl_step_sandbox.html) | Sim-19（流式延迟与 GRPO 沙盒） | `Ch 22 / Ch 25` | [`lab06_quantization_vram_spatial.html?tab=serving`](lab06_quantization_vram_spatial.html?tab=serving) | 双目标分流：`grpo` / `rl` / `judge` / `ch13` → `lab05_grpo_diffro_alignment.html?tab=grpo` | `lang`, `embed`, `theme` |

## 四、核心共享资源与离线同目录依赖

全部 14 枚活跃交互工具均通过相对路径加载同目录下的两份零外部依赖共享文件：

| 共享文件 | 职责 | 离线部署要求 |
|---|---|---|
| [`lab_core.css`](lab_core.css) | 浅/暗双主题配色、高对比度控件与响应式栅格样式表 | 须与任意 `.html` 保持在同一目录下 |
| [`lab_core.js`](lab_core.js) | 中英双语切换、浅/暗主题状态、14 工具切换器、`postMessage` 音频互斥、固定增益 PCM16 WAV 编码与通用交互原语 | 须与任意 `.html` 保持在同一目录下 |

> **离线打开方式**：直接在本地文件系统双击任意 `.html` 文件，或从 [`site/index.html`](../../../site/index.html) 导航入口点击打开即可交互运行。**如需将单个或多个工具单独拷贝至其他目录离线演示，必须连同同目录下的 `lab_core.css` 与 `lab_core.js` 一并复制**（若需使用 Audio Pack v2 真实人声听诊条，还须保留到 `assets/audio/v2/` 的相对路径），否则样式、主题、双语控件或音频听诊条将无法加载。使用含音频试听功能的工具前请先调低设备音量，Lab 6 Tab 6B 推荐佩戴耳机体验双耳立体声方位变化。

## 五、离线交互复验

仓库根目录提供两套离线校验脚本：

1. **确定性数学核与双语 VM 校验（14 枚活跃工具 + 4 枚重定向壳）**：执行 `node assets/readme/lab/export-labs.mjs --check`，检查全部 14 枚活跃工具的离线策略、14 工具切换器、`postMessage` 音频互斥与 `?lang=en` 零汉字泄漏，对 6 个综合实验室核对数学不变量、共用固定导出增益、WAV 编码与模拟页面事件，并验证 4 枚 1-hop 重定向壳的目标与参数透传。
2. **真实无头浏览器集成校验（14 枚活跃工具 + 4 枚重定向壳，总计 `91 runs / 617 states`）**：需 Node.js 22 或更高版本以及 Chrome 或 Chromium；如浏览器安装在自定义位置，可通过环境变量 `CHROME_BIN` 指定可执行文件：

```bash
node assets/readme/lab/check-labs-browser.mjs
```

脚本在临时用户目录启动静音无头浏览器，禁用页面网络后逐一打开本地 14 枚活跃 `.html` 文件与 4 枚重定向壳，在 390 和 1366 像素宽度下分别从中英文入口重放页签切换、参数调整、反例触发、复位、语言往返及 1-hop 重定向验证，共执行 `91` 次静音离线运行并核验 `617` 个界面状态，确保零 JS 报错、零非有限数值（`NaN`/`Infinity`）、零横向溢出及有效内联图标。画布与 SVG 检查排除空白输出，图形语义、实机触控与有声试听需另行核对。

## 六、验证范围与记录

逐次记录日期、输入、设备与声路、采样率、时钟、预热、网络、事件数和故障数。[HB-07 §2.4（营 4：流式压测、端侧回退、水印与急停安全门禁）](../../../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md#sec-2-4) 提供营 4 分块流式 `RTF_hop` / `TTFA` 计时压测与并发显存核算示例（`streaming_rtf_bench.py` 与 `run_edge_gate.py --mode cpu-offline | onnx-edge | vllm-probe`）。

| 验证类别 | 证据与当前范围 |
|---|---|
| 模拟 | 仅覆盖合成信号与离线浏览器交互检查（14 枚活跃工具 + 4 枚重定向壳，`91 runs / 617 states`）。记录所选模式和反例。 |
| 实机回放 | 此处未验证。用目标扬声器和耳机回放，另记回声与打断。 |
| 真人会话 | 此处未验证。先取得同意，仅保留必要数据，明确删除期限与责任人。另报配对结果及不确定性。 |
| 辅助技术 | 此处未验证。记录系统、浏览器及读屏工具，检查键盘焦点、标签、状态更新与移动触控。 |
