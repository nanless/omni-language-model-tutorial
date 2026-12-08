# 免安装离线浏览器互动实验室（`assets/readme/lab/`）

🌐 **简体中文** ｜ [English](README_EN.md)

本目录包含全书全部 **6 个**单文件、免安装、离线可运行、支持中英一键切换的交互式浏览器实验室。所有实验室均采用确定性前端数学计算、Canvas 实时绘图与本地 16 kHz PCM/WebAudio 音频合成，不依赖后端服务器或 GPU，严格禁用自动播放（所有对照音频共享统一固定导出增益并附安全音量提示），且内置一键触发的“关键反例”开关。

| 实验室 | 文件名 | 关联章节 | 核心实验与一键关键反例 | 状态 |
|---|---|---|---|---|
| **Lab 1** | [`lab01_mel_rvq_codec.html`](lab01_mel_rvq_codec.html) | 入门前哨、第 2、3、18 章 | Mel 谱与 RVQ 码本深度（$Q=1\sim 8$）码率失真听辨；反例：普通话四声轮廓在 $Q=1$ 极低码率下被拉平为阶梯 | 已发布 |
| **Lab 2** | [`lab02_delay_pattern_tmrope.html`](lab02_delay_pattern_tmrope.html) | 第 4 章 | 五种多流自回归与音视频同步排布：Flatten / Parallel / MusicGen Delay / Moshi RQ-Depth / Qwen3 3D TMRoPE；反例：10 分钟 75 Hz × 8 码本展平引发 KV Cache 与步数爆炸 | 已发布 |
| **Lab 3** | [`lab03_flow_matching_ode.html`](lab03_flow_matching_ode.html) | 第 6、8、12 章 | OT-CFM 直线流、弯曲扩散 VP-SDE 与 2 步 MeanFlow 蒸馏 ODE 求解与共振峰音频合成；反例 A：$w_{\mathrm{cfg}}=8.0$ 过冲金属削波；反例 B：2 步朴素 Euler 弯曲扩散坍缩 | 已发布 |
| **Lab 4** | [`lab04_duplex_latency_bargein.html`](lab04_duplex_latency_bargein.html) | 入门前哨、第 9、10 章 | 级联管线（1150 ms）vs 原生全双工（320 ms）五态机、延迟瀑布与打断回滚追踪；反例：咖啡馆噪声叠加用户“嗯/对”回馈词误打断 | 已发布 |
| **Lab 5** | [`lab05_grpo_diffro_alignment.html`](lab05_grpo_diffro_alignment.html) | 第 11 章、附录 C（§21.1） | GRPO 组相对优势与零方差坍塌律 $p^G+(1-p)^G$、GSPO 序列级 MoE 方差压缩、DiffRO 直通 Gumbel-Softmax 温度 $T_g$ 偏差–方差权衡、DuplexPO FCDR 临界窗口解耦与 WER–韵律帕累托语音试听；反例 A：全相同奖励组 $\hat{A}_j \equiv 0$ 零方差坍塌；反例 B：单指标 WER 过优化 reward hacking（可试听机器人平调） | 已发布 |
| **Lab 6** | [`lab06_quantization_vram_spatial.html`](lab06_quantization_vram_spatial.html) | 第 12、14 章 | 面板 A：三子系统异构量化与 H100 二进制 `GiB` 显存/并发计算器，涵盖 7B / 30B-A3B、LLM 词义盲点 `arXiv:2609.26823`、`T-Mimi` PESQ `3.21 → 3.16 vs 2.32`；面板 B：可拖拽 2D 方位角罗盘、AmbiX FOA $(W_{\mathrm{FOA}}, Y, Z, X)$ 有功声强 DOA 与双耳立体声渲染；反例 A：声码器全 INT4 高频金属蜂鸣与 PESQ 断崖；反例 B：立体声/FOA 单声道混缩导致有功声强归零与声像坍缩正中 | 已发布 |

> **离线打开方式**：直接在本地文件系统双击任意 `.html` 文件，或从 [`site/index.html`](../../../site/index.html) 导航入口点击打开即可交互运行。含音频试听的实验室（Lab 1、3、4、5、6）请先调低设备音量，Lab 6 面板 B 推荐佩戴耳机体验双耳立体声方位变化。
