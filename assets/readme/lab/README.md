# 免安装离线浏览器互动实验室（`assets/readme/lab/`）

🌐 **简体中文** ｜ [English](README_EN.md)

本目录包含全书全部 **6 个**单文件、免安装、离线可运行、支持中英一键切换的交互式浏览器实验室。六个实验室均在前端计算并用 Canvas 绘图，其中五个还提供本地 16 kHz PCM/WebAudio 音频合成，不依赖后端服务器或 GPU，严格禁用自动播放（所有对照音频共享统一固定导出增益并附安全音量提示），并配备顶部 **“新手 3 步探索指南（① 点这里 → ② 拖这里 → ③ 推广到大模型）”** 卡片、关键指标通俗白话释义与一键触发的“关键反例”开关。

> **建议体验顺序**：初次接触全模态音频的读者推荐先玩 **Lab 1** 和 **Lab 4**（★ 入门必做，各约 3 分钟），再体验 **Lab 2 / Lab 3**（★★ 架构进阶），最后深入 **Lab 5 / Lab 6**（★★★ 对齐与部署深潜，均已按主题拆分为聚焦页签）。

| 实验室 | 难度 / 耗时 | 文件名 | 关联章节 | 核心实验、聚焦页签与一键关键反例 | 状态 |
|---|---|---|---|---|---|
| **Lab 1** | ★ 入门 · 3 分钟 | [`lab01_mel_rvq_codec.html`](lab01_mel_rvq_codec.html) | 入门前哨、第 2、3、19 章 | Mel 谱与 RVQ 码本深度（$Q=1\sim 8$）码率失真听辨；反例：普通话四声轮廓在 $Q=1$ 极低码率下被拉平为阶梯 | 已发布 |
| **Lab 2** | ★★ 进阶 · 4 分钟 | [`lab02_delay_pattern_tmrope.html`](lab02_delay_pattern_tmrope.html) | 第 4 章 | 六种多流自回归与音视频同步排布：Flatten / Parallel / MusicGen Delay / Moshi RQ-Depth / Qwen2.5 40 ms & Qwen3 80 ms 3D TMRoPE；反例：10 分钟 75 Hz × 8 码本展平引发 KV Cache 与步数爆炸 | 已发布 |
| **Lab 3** | ★★ 进阶 · 4 分钟 | [`lab03_flow_matching_ode.html`](lab03_flow_matching_ode.html) | 第 6、8 章 | OT-CFM 直线流、弯曲扩散 VP-SDE 与 2 步 MeanFlow 蒸馏 ODE 求解与共振峰音频合成；反例 A：$w_{\mathrm{cfg}}=8.0$ 过冲金属削波；反例 B：2 步朴素 Euler 弯曲扩散坍缩 | 已发布 |
| **Lab 4** | ★ 入门 · 3 分钟 | [`lab04_duplex_latency_bargein.html`](lab04_duplex_latency_bargein.html) | 入门前哨、第 11、12 章 | 级联管线（1150 ms）vs 原生全双工（320 ms）五态机、延迟瀑布与打断回滚追踪；反例：咖啡馆噪声叠加用户“嗯/对”回馈词误打断 | 已发布 |
| **Lab 5** | ★★★ 深潜 · 5 分钟 | [`lab05_grpo_diffro_alignment.html`](lab05_grpo_diffro_alignment.html) | 第 10 章、附录 C（§22.1） | **4 聚焦页签 + 3 步引导卡**：**Tab 1（默认）** WER Reward Hacking A/B 试听（对比自然表现力与 142 Hz 机器人平调，含 DuplexPO 手术掩码 $W_i$ 扩展）；**Tab 2** GRPO 零方差坍塌 U 形墙 $p^G+(1-p)^G$；**Tab 3** GSPO vs GRPO 稀疏 MoE 独立路由翻转稳定性（独立对数比均值的理论标准差按 $1/\sqrt{L}$ 缩放）；**Tab 4** DiffRO 非线性 MTR 纯软 vs 直通（ST）Gumbel-Softmax 方差–偏差权衡。一键反例 A/B 自动切至对应页签 | 已发布 |
| **Lab 6** | ★★★ 深潜 · 5 分钟 | [`lab06_quantization_vram_spatial.html`](lab06_quantization_vram_spatial.html) | 第 13、15 章、附录 C（§22.6） | **6A / 6B 双页签 + 3 步引导卡**：**Tab 6A（默认）** 三子系统异构量化与 H100 二进制 `GiB` 并发计算器（凸显“声码器全 INT4 仅增 +0 路并发却令 PESQ 3.16→2.32 断崖暴跌”与 LLM 词义盲点），内置交互式**重尾激活峰度 $\kappa$ 滑块**实时演示 4-bit SQNR 崩塌（对齐图 87）；**Tab 6B** 可拖拽 2D 方位角罗盘、4 通道 AmbiX FOA 有功声强 DOA 与双耳立体声渲染。点击**反例 A / 反例 B** 自动切换至 6A / 6B 面板 | 已发布 |

> **离线打开方式**：直接在本地文件系统双击任意 `.html` 文件，或从 [`site/index.html`](../../../site/index.html) 导航入口点击打开即可交互运行。含音频试听的实验室（Lab 1、3、4、5、6）请先调低设备音量，Lab 6 Tab 6B 推荐佩戴耳机体验双耳立体声方位变化。

## 离线交互复验

从仓库根目录执行 `node assets/readme/lab/export-labs.mjs --check`，检查模型数值、共用增益和模拟页面事件。另有真实浏览器测试，需 Node.js 22 或更高版本以及 Chrome 或 Chromium。如浏览器安装在自定义位置，可通过环境变量 `CHROME_BIN` 指定可执行文件。

```bash
node assets/readme/lab/check-labs-browser.mjs
```

脚本在临时用户目录启动静音无头浏览器，禁用页面网络后打开本地文件。在 390 和 1366 像素宽度下分别从中英文入口重放参数切换、反例、重置与语言往返。输出列出每页经过的状态。画布检查只排除空白和单色，图形含义、实际触摸与有声试听需另行核对。

## 验证范围与记录

逐次记录日期、输入、设备与声路、采样率、时钟、预热、网络、事件数和故障数。[HB-07 §2.4](../../../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md) 提供合成计时记录示例。

| 验证类别 | 证据与当前范围 |
|---|---|
| 模拟 | 仅覆盖合成信号与交互检查。记录所选模式和反例。 |
| 实机回放 | 此处未验证。用目标扬声器和耳机回放，另记回声与打断。 |
| 真人会话 | 此处未验证。先取得同意，仅保留必要数据，明确删除期限与责任人。另报配对结果及不确定性。 |
| 辅助技术 | 此处未验证。记录系统、浏览器及读屏工具，检查键盘焦点、标签、状态更新与移动触控。 |
