# Layer-4 2026-12 API 生命周期、退市日历与迁移替代路线

🌐 **简体中文** ｜ [English](sunset-calendar_EN.md)

> **Layer-4 生态文档声明**：数据快照截止 `2026-12-25` · 仅在线与仓库发布，不编入印刷 PDF · 对应 [`reports/snapshots/2026-12.json`](../reports/snapshots/2026-12.json) 的 `api_lifecycle_notices` 字段登记的 `27` 条 API 生命周期公告，下表按生效/涨价/停服窗口拆分为 `28` 行呈现。

## 紧急行动摘要（90 天窗口红警）

截至 `2026-12-25`，未来 `90` 天内有 **6 个关键停服与涨价节点**直接影响线上语音业务 `[2026-12-25 快照]`。其中最紧迫的是 `2027-01-01` 的 Google `gemini-3.8-flash-tts` 系列单价翻倍（促销期止于 `2026-12-31`），以及 `2027-01-06` 启动、延续至 `2027-02-26` 的 OpenAI 四波音频与主模型集中退市浪潮。

与此同时，过去数月已有多个知名音频服务永久停服（包括 OpenAI `Sora 2 / Pro`、Hume AI `EVI / Octave TTS` 与 Google `lyria-realtime-exp`），再次证明生产语音系统需要把供应商退市与协议变更当作常态运维事件处理。仍在调用以下任一旧端点的团队，建议立即冻结新需求开发并启动替代端点灰度切换。

## 即将下线通知与价格上调窗口（2026-12-31 至 2027-02-26）

下表汇总所有已公布明确截止日期的退市通告与价格翻倍窗口，按时间先后排列，便于研发排期对齐 `[2026-12-25 快照]`。

| 生效日期 | 供应商 | 受影响 API / 模型 | 变更性质 | 官方推荐替代端点 | 迁移与预算核查重点 |
| --- | --- | --- | --- | --- | --- |
| **`2027-01-01`** | Google DeepMind | `gemini-3.8-flash-tts`、`gemini-3.8-flash-lite-tts` | 促销结束、单价翻倍（`2×`） | 继续使用并重算预算，或评估 `Voxtral Mini TTS 3.1` / 自建 `Qwen3-TTS` | 促销价止于 `2026-12-31`；音频输出 token 单价由 `$9→$18`（Flash）与 `$6→$12`（Flash-Lite）每百万 token |
| **`2027-01-06`** | OpenAI | `tts-1`、`tts-1-hd`、`gpt-4o-mini-tts` | 计划下线（Q1 退市第一波，2026-10-01 公告） | `gpt-realtime-2.1-mini` | 旧 TTS 接口下线通知；若业务只需单向离线合成，可同步评估级联 TTS 供应商或开源自建 |
| **`2027-01-14`** | OpenAI | `gpt-4o`、`gpt-4.1` | 计划下线（Q1 退市第二波） | `GPT-5` / `GPT-6` 系列 | 级联语音栈中承接对话规划与工具调用的主干模型须同步回归 JSON Schema 与延迟 |
| **`2027-01-20`** | OpenAI | `gpt-realtime (legacy)`、`gpt-audio (legacy)` | 计划下线（Q1 退市第三波） | `gpt-realtime-2.1` 或 `gpt-live-1.2` | 迁往 `gpt-live-1.2` 时计费从 Token 制变为按秒前端加独立后端 LLM，需重写成本告警 |
| **`2027-01-30`** | Google DeepMind | `gemini-3.1-flash-tts-preview` | 计划下线（停服日已延期） | `gemini-3.8-flash-tts` | 停服日已延至 `2027-01-30`（不要误判为已停服），迁移后须同步按 `2027` 新费率核算 |
| **`2027-02-26`** | OpenAI | `whisper-1`、`gpt-4o-transcribe`、`gpt-4o-mini-transcribe` | 计划下线（Q1 退市第四波 STT） | `gpt-transcribe`、`gpt-live-transcribe` | 批量转写迁往 `gpt-transcribe`（`$0.0045/min`），低延迟流式迁往 `gpt-live-transcribe`（`$0.017/min`） |

## 已停服、已废弃与已归档历史记录（截至 2026-12-25）

下列端点已完成永久停服、自动路由废弃、消费端默认切换或开源归档停止维护 `[2026-12-25 快照]`。历史榜单中若仍出现对应型号名称，仅作时间切片回溯参考，不得列入新立项候选。

| 生效日期 | 供应商 | 端点或产品名称 | 当前状态 | 推荐替代与历史边界说明 |
| --- | --- | --- | --- | --- |
| `2025-10-20` | Google DeepMind | `gemini-2.5-flash-preview-native-audio-dialog` | 已停服 | 早期预览音频对话端点，现役由 `gemini-live-1` / `gemini-4-live` 承接 |
| `2026-08-01` | Resemble AI | `Chatterbox`（开源研究归档） | 历史归档停止维护 | MIT 协议已退役研究仓库，架构演进为 `Chatterbox-Flash` |
| `2026-09-24` | OpenAI | `Sora 2`、`Sora 2 Pro` | 永久停服 | 无直接 API 替代，已从全部现役旗舰矩阵移除 |
| `2026-10-14` | xAI | `grok-voice-think-fast-1.0` | 已退役废弃 | 替代为 `Grok Voice 3.0`；历史 `Tau3-Voice 67.3%` 仅归属此旧模型，不可套给 `3.0` |
| `2026-11-13` | Hume AI | `EVI`、`Octave TTS` | 永久停服 | 于 `12:01 a.m. EST` 正式关停，作为商业语音供应商单点风险警示案例保留 |
| `2026-12-01` | Google DeepMind | `gemini-2.5-flash` | 已退役并自动路由 | 线上请求已自动路由至 `gemini-3.5-flash-lite`，建议显式升级调用 ID 防静默行为漂移 |
| `2026-12-11` | OpenAI | `ChatGPT Voice`（消费端产品） | 默认体验切换 | 消费端默认切至 `GPT-Live`，旧版 Advanced/Standard Voice 停选；与开发者 API 周期分离 |
| `2026-12-15` | Google DeepMind | `lyria-realtime-exp` | 永久停服 | 随 `lyria-4` 发布当日关停，音乐协同创作全面迁至 `lyria-4` |

## 现役主力推荐端点总览（2026-12 GA 基线）

完成旧端点清退后，各主流供应商截至 `2026-12-25` 处于现役状态的核心音频与全模态端点汇总如下，同时标出易被忽略的能力边界与协议差异 `[2026-12-25 快照]`。

| 供应商 | 现役端点 / 型号 | 发布日期 | 核心能力、计费要点与协议边界 |
| --- | --- | --- | --- |
| **OpenAI** | `gpt-live-1.2` | `2026-12-18` | 原生全双工音频（`$0.05/min`）与音视频/屏幕共享（`$0.07/min`），待机 `$0.02/min`，后端 LLM 另计；消费端 `Quip` 无开发者 API |
| **OpenAI** | `gpt-live-1.1` | `2026-11-19` | 解耦全双工语音前端（`$0.05/min` 活跃、`$0.02/min` 待机）+ 独立后端 LLM（缓存全栈约 `$0.058/min`）；音视频场景由 `1.2` 接棒 |
| **Google DeepMind** | `gemini-live-1` | `2026-12-16` | Live Interactions v1beta（WebRTC/WS）生产默认主力，支持 `95%` 隐式上下文缓存、`70+` 语种、`2,000+` 音色与 `1 FPS` 视频（`$0.015/min`） |
| **Google DeepMind** | `gemini-live-duplex-1` | `2026-12-16` | 原生全双工音视频对等模型，纯音频 `$0.09/min`、音视频 `$0.105/min`、待机 `$0.02/min`，另计后台思考 token |
| **Google DeepMind** | `gemini-transcribe-live-1`、`gemini-transcribe-1` | `2026-12-10` | 专用流式与批量转写接口，与通用对话 Live 模型解耦 |
| **Google DeepMind** | `lyria-4` | `2026-12-15` | `48 kHz` 立体声、`45 s～5 min` 完整歌曲协同创作，`$0.10/首`，支持结构大纲、局部重绘与单轨替换 |
| **Google DeepMind** | `gemini-4-live`、`gemini-4-live-translate` | `2026-12-02` | 对话与同传为两个独立模型；`gemini-4-live` 首音 `0.39 s`、`128K` 输入 / `64K` 输出、4 档思考强度与主动视频 |
| **Google DeepMind** | `gemini-3.8-live` 系列与 `3.8-flash-tts` 系列 | `2026-09-15` | 见下文协议破坏性变更说明；TTS 促销于 `2026-12-31` 结束、`2027-01-01` 翻倍涨价 |
| **Meta** | `muse-realtime-voice-1.0` | `2026-12-17` | 旗舰音频线转向 Muse，WebSocket 接入 `$0.02/min`，支持前台原生语音对话与后台异步任务委派 |
| **Meta** | `Llama 4 Scout`、`Llama 4 Maverick` | 现役开源权重 | **不含原生音频输入编码器**，需通过外部 ASR 级联，不可误作原生音频多模态主干 |
| **Mistral AI** | `Voxtral 3.1 Stack` | `2026-12-21` | 取代 10 月 Voxtral 3；含批量/实时转写（`< 500 ms` 内置 EOT）、Mini TTS 3.1（`39` 语种、`~90 ms` 首音）与 EU 托管 SDK |
| **xAI** | `Grok Voice 3.0` | 现役 GA | `$0.08/min` + `$0.004/条` 文本注入；兼容 OpenAI Realtime WebSocket，提供零数据留存（ZDR）、DTMF 电话与远程 MCP |
| **Amazon Bedrock** | `Nova 2.5 Sonic` | `2026-10-05` | 单价与 Nova 2 Sonic 持平（`$3/$12` 每百万音频 token），上下文扩至 `256K`、支持 `7` 语种、异步非阻塞工具与可调停顿灵敏度 |
| **ElevenLabs** | `Eleven Realtime v1`、`Eleven v4 / Turbo`、`Scribe v3` | 现役 GA | 覆盖 `90` 语种，提供低延迟对话语音 API、高速/标准 TTS 及含实时医疗场景的 `Scribe v3` 转写 |

## 协议破坏性变更与五步安全迁移清单

跨代切换实时语音 API 时，最常引发线上事故的不是模型音色变化，而是**工具调用同步协议与计费结构的隐性改变**。以 Google `gemini-3.8-live` 与 `gemini-4-live` 为例，标准模式（或 `MINIMAL` 思考档）同时支持 `BLOCKING` 与 `NON_BLOCKING` 工具调用以及三档响应调度（`INTERRUPT / WHEN_IDLE / SILENT`）；但一旦开启扩展思考模式（`gemini-3.8-live-extended-thinking` 或 `gemini-4-live` 的 `LOW / MEDIUM / HIGH` 档），接口只接受 `NON_BLOCKING` 工具，传入 `BLOCKING` 会直接报错，同时响应调度失效、需改由 `server_content.interaction_status`（`IN_PROGRESS` 与 `IDLE`）追踪状态，且旧参数 `enable_affective_dialog` 已移除、`proactive_audio` 改为常开 `[2026-12-25 快照]`。

为确保在 `2027-01` 至 `2027-02` 集中下线前平稳完成切换，建议工程团队按以下五步推进迁移：

1. **全仓扫描硬编码模型名与旧 SDK 参数**：盘点业务代码、配置中心与离线批处理脚本中的所有旧模型 ID（包括 `tts-1*`、`gpt-4o*`、`whisper-1`、`gpt-realtime` 旧名与 `gemini-3.1-flash-tts-preview`），区分实时对话、批量转写与单向 TTS 三类调用面。
2. **先跑协议兼容与工具调用回归**：重点验证非阻塞工具回调、打断清除队列、长静音心跳保活以及返回字段 schema；涉及 Gemini 扩展思考模式时，先在测试环境确认已清除 `BLOCKING` 与 `enable_affective_dialog`。
3. **执行双声道影子流量与首音延迟对照**：抽取不少于 `200` 通脱敏历史真实录音，在旧端点与目标端点上并行回放，对照首音延迟（TTFA）、打断恢复耗时、专名识别率与工具参数填充率，确认无静默退化。
4. **同步重写账单监控与限流阈值**：由按 token 切往按秒计费（如 `gpt-live-1.2`）或遭遇翻倍调价（如 `gemini-3.8-flash-tts`）后，须在网关层同步更新单会话预算上限、待机超时断流策略与日账单异常告警。
5. **保留双供应商降级开关并完成下线验收**：参考 `Hume AI` 与 `Sora 2` 停服教训，核心语音入口应通过 `LiveKit` 或自研适配层保留至少一条备用供应商或开源自建降级链路，切换完成后归档验证报告并清理废弃密钥。

## 关联导航

- 2026-12 实时 API 挂牌价与自建 GPU 盈亏平衡：[`pricing-and-tco.md`](pricing-and-tco.md)
- 七大赛道模型选型与 278 仓四层商用合规清单：[`quarterly-selection.md`](quarterly-selection.md)
- 原始生命周期 JSON 证据快照：[`reports/snapshots/2026-12.json`](../reports/snapshots/2026-12.json)
- 返回 Layer-4 生态总览：[`README.md`](README.md)
