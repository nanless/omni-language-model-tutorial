# 独立配套习题册（《卷三》题库与解析）

🌐 **简体中文** ｜ [English](../exercises_en/README.md)

本目录收纳第 0～20 章与附录 A/B 的全部 **332 道**零 GPU 分阶 CLI 实操练习（另 6 道高阶证明验算题保留在 [附录 C](../chapters/23_appendix-advanced-math.md)，全书 CLI 自动校验题库合计 **338 道**）。

> **两套题库口径说明（互不混淆）**：在上述 **338 道**可经 `scripts/omni_lab.py check` 自动化验算的 CLI 练习之外，全书 12 个核心系统章（第 3、4、5、6、7、9、10、11、13、14、15、19 章）还各自配设了 1 道独立 **`CAP-XX`（`[T5]` 系统设计大题 + 100 分 Rubric）**，用于端到端架构评审、权衡论证与方案答辩演练，与 338 道 CLI 实操题分开计数。

| 序号 | 配套习题册 | 题号区间 | 题数 |
|---:|---|---|---:|
| 1 | [配套习题册 · 第 0 章 · 声音信号、信息论与序列注意力按需基石](ex00_math-foundations.md) | `E00-01 ～ E00-08` | 8 |
| 2 | [配套习题册 · 第 1 章 · 从波形到全模态智能：速率失配、级联瓶颈与六大范式](ex01_problem-definition.md) | `E01-01 ～ E01-12` | 12 |
| 3 | [配套习题册 · 第 2 章 · 听觉前端、自监督编码器与跨模态投影](ex02_acoustic-frontends-ssl.md) | `E02-01 ～ E02-16` | 16 |
| 4 | [配套习题册 · 第 3 章 · 神经音频编解码器、离散 Tokenizer 与流式声码器](ex03_neural-codecs-tokenizers.md) | `E03-01 ～ E03-20` | 20 |
| 5 | [配套习题册 · 第 4 章 · 语音识别、后处理文本层、同声传译与说话人智能](ex04_asr-translation-speaker.md) | `E04-01 ～ E04-20` | 20 |
| 6 | [配套习题册 · 第 5 章 · 语音合成、零样本克隆、流匹配与对话式发声](ex05_tts-speech-generation.md) | `E05-01 ～ E05-18` | 18 |
| 7 | [配套习题册 · 第 6 章 · 多流自回归与统一全模态主干架构](ex06_multistream-omni-architectures.md) | `E06-01 ～ E06-18` | 18 |
| 8 | [配套习题册 · 第 7 章 · 通用音频理解、情感副语言、声学推理与机理可解释性](ex07_audio-understanding-reasoning.md) | `E07-01 ～ E07-16` | 16 |
| 9 | [配套习题册 · 第 8 章 · 音乐、音效、原生音视频生成与指令分离](ex08_music-sfx-av-generation.md) | `E08-01 ～ E08-16` | 16 |
| 10 | [配套习题册 · 第 9 章 · 全双工对话、轮次预测与自然打断](ex09_full-duplex-dialogue.md) | `E09-01 ～ E09-18` | 18 |
| 11 | [配套习题册 · 第 10 章 · 端到端 Voice Agent 系统工程与成本经济学](ex10_voice-agent-engineering.md) | `E10-01 ～ E10-18` | 18 |
| 12 | [配套习题册 · 第 11 章 · 音频数据工程、数据集治理与多模态预训练](ex11_data-engineering-and-multimodal-pretraining.md) | `E11-01 ～ E11-08` | 8 |
| 13 | [配套习题册 · 第 12 章 · 多模态指令微调、反遗忘防线与离线偏好优化](ex12_multimodal-sft-and-preference.md) | `E12-01 ～ E12-10` | 10 |
| 14 | [配套习题册 · 第 13 章 · 在线音频强化学习、流匹配策略优化与全双工对齐](ex13_audio-reinforcement-learning.md) | `E13-01 ～ E13-08` | 8 |
| 15 | [配套习题册 · 第 14 章 · 流式推理引擎、少步蒸馏、异构量化与端侧部署](ex14_streaming-serving-edge.md) | `E14-01 ～ E14-18` | 18 |
| 16 | [配套习题册 · 第 15 章 · 数据集、定量榜单、评测红线与系统选型验收](ex15_evaluation-benchmarks-selection.md) | `E15-01 ～ E15-16` | 16 |
| 17 | [配套习题册 · 第 16 章 · 音频安全越狱、局部伪造定位、神经水印与合规治理](ex16_safety-watermarking-privacy.md) | `E16-01 ～ E16-14` | 14 |
| 18 | [配套习题册 · 第 17 章 · 扩展专题 Ⅰ：无 Tokenizer 连续潜空间与离散扩散音频语言模型](ex17_continuous-and-diffusion-audio-lm.md) | `E17-01 ～ E17-14` | 14 |
| 19 | [配套习题册 · 第 18 章 · 扩展专题 Ⅱ：空间音频、麦克风阵列前端衔接与生成式语音增强](ex18_spatial-array-enhancement-bridge.md) | `E18-01 ～ E18-14` | 14 |
| 20 | [配套习题册 · 第 19 章 · 扩展专题 Ⅲ：实时音视频交互、驱动数字人、Voice-to-GUI 与具身 Audio-VLA](ex19_embodied-av-avatars-gui-agents.md) | `E19-01 ～ E19-12` | 12 |
| 21 | [配套习题册 · 第 20 章 · 扩展专题 Ⅳ（跨学科选修）：无障碍临床病理、神经脑机语音与生物工业声学](ex20_clinical-neuro-and-scientific-acoustics.md) | `E20-01 ～ E20-11` | 11 |
| 22 | [配套习题册 · 附录 A · 全局符号基准、张量轴序桥接、术语速查与数值陷阱](ex21_appendix-symbols-math.md) | `E21-01 ～ E21-15` | 15 |
| 23 | [配套习题册 · 附录 B · 学习路线、领域地图、六级排障树与综合实战](ex22_appendix-guide.md) | `E22-01 ～ E22-12` | 12 |
