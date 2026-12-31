# 实战营 1：亚 400 ms 全双工 Voice Agent 与异步 MCP

🌐 **简体中文** ｜ [English](README_EN.md)

本目录是全双工实时语音代理实战营的可运行代码库，默认在纯 CPU 环境下读取随仓真实 WAV 音频完成端到端自检，无需 GPU 或云端 API Key；同时保留 `local-open` 与 `cloud-pipecat` 预检模式，用于向本地开源或云端实时通话管线迁移。

## 本营目标

- 验证双处理器解耦拓扑：上游拦截用户打断与过期垫话，下游聚合 LLM 流式分片并绑定唯一 `item_id` 与词级时间戳。
- 验证按词级时间戳截断未播幻影上下文，并以 `event_id` 幂等去重防止重试信号重复递增代际号（`GenerationFence`）。
- 验证异步本地回环 MCP 查单服务：慢调用期间自动播报垫话，被打断后旧调用返回 `superseded`，新轮次正常返回 `ok`。
- 验证双声道单时钟取证门禁：实测 V2V 延迟、打断停播延迟、回馈误停率、前缀缓存命中率、300–400 ms 灰区落盘与 $\mathrm{ERLE} \ge 20\ \mathrm{dB}$ 阻断机制。

## 模块数据流

```text
  真实 WAV (Ch0 用户上行 / Ch1 助手下行) ──▶ stereo_forensics.py (16 kHz 单时钟取证 / ERLE & 灰区门禁)

  InterruptionFrame / 垫话帧                    LLMTextFrame 分片
            │                                          │
            ▼                                          ▼
  [BargeInFenceProcessor] ──▶ [StreamingLLMStub] ──▶ [AssistantTurnAssembler] ──▶ [PlaybackSinkProcessor]
     (上游：去重/代际围栏)          │                    (下游：聚合/绑定 item_id)        (TTS 播报终端)
            │                      ▼                              │
            ├──────────▶ [NonBlockingMCPBridge]                   ▼
            │            (回环 JSON-RPC 查单夹具)       [PhantomRollbackController]
            └────────────────── 同步截断 ──────────────▶ (词级时间戳幻影回滚 + LLMContext)
```

## 文件清单与职责

| 文件 | 职责说明 |
| :--- | :--- |
| [`__init__.py`](__init__.py) | 实战营 1 包初始化入口 |
| [`src/__init__.py`](src/__init__.py) | 源码子包初始化入口 |
| [`src/rollback.py`](src/rollback.py) | 词级时间戳（`WordTiming`）幻影上下文裁剪、`event_id` 幂等去重与 `GenerationFence` 代际管理 |
| [`src/mcp_server_fixture.py`](src/mcp_server_fixture.py) | 本地回环（`127.0.0.1`）零依赖 JSON-RPC 2.0 查单夹具与可选 `FastMCP` 工厂 |
| [`src/duplex_pipeline.py`](src/duplex_pipeline.py) | 上游 `BargeInFenceProcessor` + 下游 `AssistantTurnAssembler` 双处理器全双工管线与异步 MCP 桥接 |
| [`src/stereo_forensics.py`](src/stereo_forensics.py) | 基于随仓真实 WAV 的 16 kHz 双声道单时钟取证、300–400 ms 灰区事件落盘与 ERLE < 20 dB 阻断 |
| [`src/run_agent.py`](src/run_agent.py) | 命令行入口，支持 `--mode cpu-offline`、`local-open` 与 `cloud-pipecat` 三档运行 |
| [`tests/__init__.py`](tests/__init__.py) | 测试子包初始化入口 |
| [`tests/test_ws01_smoke.py`](tests/test_ws01_smoke.py) | 6 项冒烟测试，覆盖词级回滚、回环 MCP、双处理器管线、双声道取证、CLI 与 Audio Pack v2 解析 |

## 快速运行与单测验收

在仓库根目录执行（仅需仓库 `.venv`，耗时约 1–2 秒）：

```bash
# 1. 零 GPU 离线运行完整双工管线与双声道取证自检（退出码 0，JSON 中 overall_passed 为 true）
.venv/bin/python workshops/01_voice_agent_duplex/src/run_agent.py --mode cpu-offline

# 2. 运行本营全部 6 项单元测试
.venv/bin/python -m unittest discover -s workshops/01_voice_agent_duplex/tests -v
```

离线自检会自动通过 [`../conftest.py`](../conftest.py) 解析随仓真实语音资产；如需查看云端 Pipecat 依赖与环境变量就绪状态，可将 `--mode` 切换为 `local-open` 或 `cloud-pipecat`。

## 配套阅读与延伸链接

- 实战营总览：[`workshops/README.md`](../README.md)
- 手册 07 营 1 详解：[HB-07 · 营 1：亚 400 ms 全双工 Voice Agent 与异步 MCP](../../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md#ws-01)
- 关联工程手册：[HB-04 · 在线服务、端侧部署与语音 Agent](../../codes/chapters/ch00/research/04_serving_edge_and_voice_agents.md)
- 对应正文章节：[第 18 章 · 全双工实时交互基础](../../chapters/18_full-duplex-16step-webrtc-svad.md)、[第 19 章 · 全双工对话架构（上）：并行双流、时分复用与无编解码连续双流](../../chapters/19_full-duplex-parallel-tdm-continuous.md)、[第 21 章 · 实时语音智能体架构、生产边界与系统选型](../../chapters/21_voice-agents-frameworks-edge-cases.md)
