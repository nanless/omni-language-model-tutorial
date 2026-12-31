# 实战营 4：流式压测、端侧回退、水印与急停安全门禁

🌐 **简体中文** ｜ [English](README_EN.md)

本目录面向模型上线前的生产容量核算、端侧部署预检与音视频物理安全门禁。默认在纯 CPU 下读取随仓真实语音与工业噪声 WAV 完成 6 类压测与安全审计，并提供端侧 ONNX 回退栈检查与云端 `vLLM` Prometheus 指标探活模式。

## 本营目标

- 实测真实语音流式分块计算的帧移实时率 $\mathrm{RTF}_{\mathrm{hop}}$ 与 `TTFA` 分位数，并按二进制 GiB 核算 24 GiB 单卡在 BF16 与 Thinker-FP8 + KV-FP8（声码器末层保 FP16）下的并发容量。
- 对比 4–7 kHz 高带扩频水印与 400–2800 Hz 潜空间子带 QIM 水印经 4-stage RVQ 重编码洗白后的误码率（BER）存活差异。
- 在真实双说话人拼接音频上验证 PartialSpoof 高频底噪断层定位，并用纯 NumPy Levinson-Durbin LPC 实现 McAdams 系数 $\alpha$ 匿名化与可懂度权衡扫描。
- 校验 ITU-R BT.1359 / EBU R37 口型同步窗口、Qwen2.5/3-Omni 音视频时钟网格，以及工厂语音急停信噪比、制动净空裕度与 ISO 13850 硬件急停互锁。

## 模块数据流

```text
  随仓真实语音 & 工业噪声 WAV (workshops/conftest.py 自动解析)
         │
         ├──▶ [streaming_rtf_bench.py] ──▶ RTF_hop / TTFA 分位数 & 24 GiB BF16/FP8 并发账本
         ├──▶ [watermark_stress.py]    ──▶ 高带扩频 vs 潜空间 QIM 水印经 4-stage RVQ 洗白 BER
         ├──▶ [spoof_and_privacy.py]   ──▶ PartialSpoof 拼接区间定位 & McAdams 匿名化曲线
         └──▶ [av_estop_guard.py]      ──▶ ITU-R BT.1359 口型门禁 & 车间语音急停制动净空审计
                                                      │
                                                      ▼
                                              [run_edge_gate.py] ──▶ 综合门禁报告 (overall_passed)
                                              (可选 onnx-edge / vllm-probe 生产探活)
```

## 文件清单与职责

| 文件 | 职责说明 |
| :--- | :--- |
| [`__init__.py`](__init__.py) | 实战营 4 包初始化入口 |
| [`src/__init__.py`](src/__init__.py) | 源码子包初始化入口 |
| [`src/streaming_rtf_bench.py`](src/streaming_rtf_bench.py) | 真实 WAV 流式帧移 $\mathrm{RTF}_{\mathrm{hop}}$、`TTFA` 分位数实测与二进制 GiB BF16/FP8 显存账本 |
| [`src/watermark_stress.py`](src/watermark_stress.py) | 高带扩频水印 vs 潜空间子带 QIM 水印在 4-stage RVQ 重编码洗白下的抗洗白压测 |
| [`src/spoof_and_privacy.py`](src/spoof_and_privacy.py) | 双说话人 PartialSpoof 拼接区间定位与 Levinson-Durbin LPC McAdams 匿名化权衡扫描 |
| [`src/av_estop_guard.py`](src/av_estop_guard.py) | ITU-R BT.1359 / EBU R37 口型同步门禁、模型时钟网格与工厂语音急停制动净空/ISO 13850 校验 |
| [`src/run_edge_gate.py`](src/run_edge_gate.py) | 命令行入口，支持 `--mode cpu-offline`、`onnx-edge` 与 `vllm-probe` 三档运行 |
| [`tests/__init__.py`](tests/__init__.py) | 测试子包初始化入口 |
| [`tests/test_ws04_smoke.py`](tests/test_ws04_smoke.py) | 6 项冒烟测试，覆盖 Audio Pack v2 解析、流式压测、水印洗白、伪造定位与匿名化、口型/急停安全及 CLI |

## 快速运行与单测验收

在仓库根目录执行（仅需仓库 `.venv`，耗时约 1–2 秒）：

```bash
# 1. 零 GPU 离线运行全部流式容量、水印、隐私与物理安全门禁自检（退出码 0）
.venv/bin/python workshops/04_streaming_edge_and_safety/src/run_edge_gate.py --mode cpu-offline

# 2. 运行本营全部 6 项单元测试
.venv/bin/python -m unittest discover -s workshops/04_streaming_edge_and_safety/tests -v
```

部署阶段可将 `--mode` 切换为 `onnx-edge` 检查端侧 `onnxruntime` / `sherpa-onnx` 环境，或切换为 `vllm-probe`（配合 `--metrics-url`）巡检云端服务的 TTFA 与 KV 缓存占用。

## 配套阅读与延伸链接

- 实战营总览：[`workshops/README.md`](../README.md)
- 手册 07 营 4 详解：[HB-07 · 营 4：流式压测、端侧回退、水印与急停安全门禁](../../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md#ws-04)
- 关联工程手册：[HB-04 · 在线服务、端侧部署与语音 Agent](../../codes/chapters/ch00/research/04_serving_edge_and_voice_agents.md)
- 对应正文章节：[第 22 章 · 全模态流式推理服务、异构量化门禁与毫秒级回滚](../../chapters/22_streaming-serving-quant-rollback.md)、[第 27 章 · 全模态音频安全攻击面、纵深护栏与安全评测](../../chapters/27_audio-llm-safety-guardrails.md)、[第 28 章 · 局部深度伪造定位、主动音频水印、声纹匿名化与全球法规合规](../../chapters/28_forgery-localization-watermarks.md)、[第 37 章 · 选修专题：空间阵列前端接口、实时数字人与具身安全急停](../../chapters/37_elective-spatial-arrays-avatars-embodied.md)
