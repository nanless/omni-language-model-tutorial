# 全模态、语音与音频语言模型及 Voice Agent · 从底层原理到工程实践

🌐 **简体中文** ｜ [English](README_EN.md)

一套面向初学者、算法研究者与实时语音系统工程师的开源系统教材、零 GPU 可运行实验台与交互式课程站点，承袭《麦克风阵列信号处理》教材体例编写。初次接触音频与全模态大模型时，可以先在浏览器里亲耳听低码率量化如何改变元音和声调、感受级联与全双工之间的 1 秒延迟鸿沟，再用 **15 分钟入门前哨** 跑通纯 NumPy 端到端实验。

**[🌐 在线中文课程站](https://nanless.github.io/omni-language-model-tutorial/site/)** · **[🌐 English Online Site](https://nanless.github.io/omni-language-model-tutorial/site_en/)** · **[🚀 15 分钟零 GPU 上手](chapters/00a_quickstart.md)** · **[全书 24 篇导读目录](chapters/00_overview.md)** · **[▶ 6 个免安装交互实验室](assets/readme/lab/README.md)** · **[中文合订本 PDF](dist/omni-lm-tutorial.pdf)** · **[English PDF](dist/omni-lm-tutorial-en.pdf)**

**中英双语完整版已交付：2 × 24 篇主文档（导读 + 入门前哨 + 第 0～18 章 + 附录 A/B/C）· 2 × 7 篇 Layer-2 源码与 GPU 复现手册 · 35 个零 GPU 纯 NumPy 内核 · 331 道可运行练习 · 2 × 143 张确定性中英双语插图 · 102 段确定性试听 WAV（及 16 段 CC0/CC-BY 真实锚点规范）· 6 个免安装双语交互实验室 · 中英双语静态课程站与标签化 A4 PDF · 141 个上游开源仓四层许可锁表**。

代码采用 [MIT 许可证](LICENSE)，原创正文、研究手册与教学插图采用 [CC BY-NC-SA 4.0 许可证](LICENSE-DOCS)。

---

## 3 行命令本地跑通（无需 GPU）

在包含 `requirements.txt` 的仓库根目录打开终端（需 Python 3.12+，推荐 3.13）：

```bash
python3 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m codes.chapters.ch00.quickstart_demo
.venv/bin/python -m unittest discover -s tests -v
```

第二行会合成 16 kHz 元音共振峰信号、计算 100 Hz 对数梅尔谱、演示 25 Hz 多级残差向量量化（$Q=1\sim 4$）的码率与重建信噪比权衡，并对比级联（1150 ms）与全双工（320 ms）的语音到语音延迟。第三行测试全部打印 `OK` 即表示入门与构建自检通过。

---

## 从一维波形到实时全双工智能体：六大核心问题一览

原始麦克风波形每秒包含 16,000～48,000 个采样点，而人类口语语义速率仅约 3～5 个文本词元每秒。现代音频、语音与全模态语言模型的核心任务，就是在跨越三个数量级的速率鸿沟的同时，保住词义、音色、情感副语言、多模态时空同步与亚秒级交互节拍。

| 核心环节 | 解决什么实际问题 | 关键原理与代表路线 | 对应章节 |
|---|---|---|---|
| **声学表征与神经编解码** | 怎样把高采样率连续波形压缩为 LLM 可建模且可还原的低帧率序列？ | STFT/Mel、HuBERT/WavLM/AuT 自监督编码、VQ/RVQ/Split-RVQ/FSQ、Mimi/Qwen-TTS-12Hz 与因果声码器 | 第 2～3 章 |
| **多流与全模态主干架构** | 文本、语音、通用音频与视频帧率各异，如何在一个模型中时空对齐并同步输出？ | Delay Pattern、RQ-Transformer、Thinker–Talker 解耦、3D TMRoPE、Qwen3/3.5-Omni 与 MiMo-Audio | 第 4 章 |
| **核心听觉与发声任务** | 如何统一覆盖识别、合成、翻译、情感、声学推理、音乐/音效与通用提示分离？ | LLM-ASR/RNN-T/Hibiki、AR+OT-CFM TTS、Audio CoT 与倒置扩展、音频机理可解释性、LTX-2 与 SAM Audio | 第 5～8 章 |
| **全双工对话与 Voice Agent** | 如何在“边听边说”中分辨回馈词与真实打断，并把端到端延迟压到 300 ms 左右？ | L0–L3 全双工、Moshi/PersonaPlex/MiniCPM-o 4.5、Smart-Turn EOT、WebRTC/Gander、打断回滚与 `$/min` 经济学 | 第 9～10 章 |
| **训练、RL 与流式端侧部署** | 怎样防止“语音税”遗忘、用强化学习突破声学瓶颈并把模型塞进边缘设备？ | Emilia 数据管线、DPO/GRPO/GSPO/DiffRO/DuplexPO、vLLM-Omni/VoxServe、少步蒸馏与三子系统异构量化 | 第 11～12 章 |
| **客观评测、安全与跨学科前沿** | 怎样避免评测陷阱与裁判偏差，并衔接阵列前端、连续/扩散模型、水印与垂直声学？ | 四条评测红线、六大同口径 SOTA 矩阵、麦克风阵列衔接、CALM/DIFFA-2、AudioSeal/局部伪造定位与声调/临床/生物声学 | 第 13～18 章 |

---

## 本书的四个教学设计亮点

- **15 分钟零 GPU 上手 + 四关卡渐进阶梯**：先在免安装浏览器实验室里听见 RVQ 失真与 1 秒延迟墙，再按第 0 章**关卡 1A（采样与概率）→ 关卡 1B（时频、卷积与注意力/TMRoPE）→ 关卡 2（VQ/RVQ/FSQ、CTC、延迟模式与 OT-CFM）**严格线性通关，把 RL 证明、离散扩散 ELBO、FOA 空间声学与排队论等**关卡 3**工具独立归档于附录 C 按需查阅。
- **不跳步五步推导 + 35 个零 GPU 纯 NumPy 内核**：所有核心公式均先给物理/信息论直觉与极小手算例，再零跳步展开并由不依赖 GPU 的纯 NumPy 教学核交叉核验；重型 GPU 配方、真实仓源码行号与 141 个开源项目许可锁表清晰隔离于 **7 篇 Layer-2 源码研究手册**。
- **专讲“什么时候会失效”的 6 个互动实验室与 102 段确定性音频**：用受控机制音频和一键反例开关直观复现普通话低码率声调坍塌、咖啡馆回馈词误打断、GRPO 零方差坍塌、声码器 INT4 高频电流声与立体声下混空间坍缩。
- **四条评测红线与可复现工程门禁**：承袭姊妹书的静态课程站、离线 MathJax 3.2.2 SVG 标签化 A4 PDF、三平台 CI、文风审计与错误 arXiv ID 零容忍黑名单。

---

## 仓库资源地图

- **全书导读与 24 篇规划地图**：[`chapters/00_overview.md`](chapters/00_overview.md)
- **15 分钟零 GPU 入门前哨**：[`chapters/00a_quickstart.md`](chapters/00a_quickstart.md)
- **全书单一清单 SSOT**：[`scripts/book_manifest.json`](scripts/book_manifest.json)
- **上游 141 仓库锁表与四层许可矩阵**：[`codes/chapters/ch00/SOURCES.lock.json`](codes/chapters/ch00/SOURCES.lock.json)
- **日期戳定量榜单与商业定价快照**：[`reports/snapshots/2026-12.json`](reports/snapshots/2026-12.json)
- **6 个免安装交互实验室总索引**：[`assets/readme/lab/README.md`](assets/readme/lab/README.md)
- **算法覆盖矩阵与第三方许可**：[`codes/chapters/ch00/COVERAGE.md`](codes/chapters/ch00/COVERAGE.md) · [`codes/chapters/ch00/THIRD_PARTY.md`](codes/chapters/ch00/THIRD_PARTY.md)
- **Layer-2 源码与 GPU 复现手册索引**：[`codes/chapters/ch00/research/README.md`](codes/chapters/ch00/research/README.md)
- **长期协作与质量规范**：[`AGENTS.md`](AGENTS.md)
