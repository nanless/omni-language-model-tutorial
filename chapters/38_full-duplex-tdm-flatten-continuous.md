# 第 38 章 · 原生全双工架构（二）：一维标准主干与连续/中层融合双工（MiniCPM-o、OmniFlatten、SyncLLM、SALMONN-omni、LSLM、Mini-Omni2）

🌐 **简体中文** ｜ [English](../chapters_en/38_full-duplex-tdm-flatten-continuous.md)

> **本章定位**：本章隶属**卷五 · 流式发声、全双工专卷、Serving 与 Voice Agent**，公式编号命名空间锁定为 `38-k`（与全书其余章、附录、习题册及源码研究手册严格互斥）。本章由原单章专题细化拆出，与主继承章 [第 37 章 · 原生全双工架构（一）：并行双流与模块化延迟流（dGSLM、Moshi、Kyutai DSM、PersonaPlex 与 MoshiVis）](37_full-duplex-parallel-dualstream-moshi.md) 共同覆盖本赛道从核心原理推导到工程落地边界的完整知识链。前序衔接：[第 37 章 · 原生全双工架构（一）：并行双流与模块化延迟流（dGSLM、Moshi、Kyutai DSM、PersonaPlex 与 MoshiVis）](37_full-duplex-parallel-dualstream-moshi.md)；后续延伸：[第 39 章 · 原生全双工架构（三）：冻结旁路、双分辨率压缩与常数显存 SSM（Freeze-Omni、VITA-1.5、FlexDuo、Fun-Audio-Chat、DuplexMamba/DeltaNet）](39_full-duplex-bypass-dualres-ssm.md)。

<a name="sec-38-1"></a>

## 38.1 问题边界与核心直觉

本节界定本专题在全模态与语音语言模型系统中的输入输出契约、核心物理或信息论直觉以及前置依赖条件，帮助读者先建立清晰的问题图像，再进入细粒度模块拆解。学习前建议先通读前序章节中的基础记号与全局符号基准（附录 A），以确保对采样率、帧移、张量轴序与延迟口径保持一致理解。

<a name="sec-38-1-1"></a>

### 38.1.1 核心任务定义与系统位置

在真实实时语音与全模态系统中，单一模块的设计抉择往往同时受到声学物理特性、计算延迟预算与下游表征对齐目标的三重约束。本小节围绕核心输入信号形态、输出目标与上下游接口边界展开梳理，明确本章与其他章节的单一事实归口分工，避免跨卷重复推导或口径偏移。

<a name="sec-38-2"></a>

## 38.2 关键机制与数学建模框架

本节将围绕核心算法机理展开逐行数学推导、退化极限检验与可复现数值算例设计，重点剖析关键超参数对信息保留度、计算复杂度与流式因果前瞻窗的定量影响。所有公式将严格遵守附录 A 规定的九条全局符号基准，并在推导后给出可直接对照的纯 NumPy 零 GPU 验证入口。

<a name="sec-38-2-1"></a>

### 38.2.1 数学模型与退化极限检验

围绕本章核心算子与目标函数，先给出最小维度的手算玩具算例，再展开完整的矩阵或概率推导，并在零噪声、无限带宽或单步前瞻等边界条件下进行退化极限自检。通过对比不同架构路线在速率压缩、表征保真度与显存占用之间的权衡，为后续工程选型提供量化依据。

<a name="sec-38-3"></a>

## 38.3 工程实现契约、算例核验与失效边界

本节聚焦线上部署与评测实践中的关键工程契约，涵盖延迟与内存预算核算、典型失效模式诊断以及跨硬件平台的吞吐边界。评测对比均严格遵守全书四条音频评测红线与八要素性能口径，并将配套代码核、微玩具与源码研究手册入口统一汇入本节结尾的衔接清单。

<a name="sec-38-3-1"></a>

### 38.3.1 工程选型清单与跨卷衔接锚点

本章由原单章专题细化拆出，与主继承章 [第 37 章 · 原生全双工架构（一）：并行双流与模块化延迟流（dGSLM、Moshi、Kyutai DSM、PersonaPlex 与 MoshiVis）](37_full-duplex-parallel-dualstream-moshi.md) 共同覆盖本赛道从核心原理推导到工程落地边界的完整知识链。前序衔接：[第 37 章 · 原生全双工架构（一）：并行双流与模块化延迟流（dGSLM、Moshi、Kyutai DSM、PersonaPlex 与 MoshiVis）](37_full-duplex-parallel-dualstream-moshi.md)；后续延伸：[第 39 章 · 原生全双工架构（三）：冻结旁路、双分辨率压缩与常数显存 SSM（Freeze-Omni、VITA-1.5、FlexDuo、Fun-Audio-Chat、DuplexMamba/DeltaNet）](39_full-duplex-bypass-dualres-ssm.md)。读者可结合独立习题册与源码研究手册中的实测脚本，对照本专题的核心指标与失效边界完成端到端复现验证。
