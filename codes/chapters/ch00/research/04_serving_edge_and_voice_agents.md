# 手册 04 · 流式 Serving、端侧引擎与 Voice Agent 源码剖析（HB-04）

🌐 **简体中文** ｜ [English](../research_en/04_serving_edge_and_voice_agents.md)

> **初学者四问导读卡**
>
> - **什么时候看这篇**：学完正文卷三 [第 17～22 章](../../../../chapters/06_discrete-quantization-neural-codecs-part1.md) 的流式发声、全双工交互、Voice Agent 与 Serving 原理（及卷六 [第 37 章](../../../../chapters/61_elective-spatial-arrays-gense-hrtf-foa.md) 空间具身交互）后，准备部署本地流式语音服务、做端侧编译或排查打断/回声故障时看这篇。
> - **看完能解决什么**：先在单卡或笔记本上跑通 OpenAI 兼容流式音频接口并测出真实端到端延迟，再看懂 `MiniCPM-o 4.5`、`llama.cpp-omni` 与 `Gander` 的全双工核心源码。
> - **10 分钟最小跑通路径**：按 §1.1 依显卡架构选对应 `vllm serve` 命令启动服务（纯 CPU 笔记本改跑 §6 `mlx_audio.server`），再用 20 行客户端测通 `ch00_pcm_16bit.wav` 转写。
> - **什么情况可以先跳过**：如果你只需跑离线模型推理或微调，可先跳过 §3 的 C++ `llama.cpp-omni` 剖析与 §7 的 WebRTC 编排蓝图，需要上线实时语音再回查。

> **手册定位**（信息截止日期：2026-12-25；v3.0 卷八增订）：本手册对应正文卷三 [第 17 章](../../../../chapters/06_discrete-quantization-neural-codecs-part1.md)（可插拔流式发声与编解码器）、[第 18 章](../../../../chapters/35_full-duplex-16step-asrc-aec3.md)（全双工 16 步链路与语义 VAD）、[第 19 章](../../../../chapters/37_full-duplex-parallel-dualstream-moshi.md)（并行/TDM/连续流全双工）、[第 20 章](../../../../chapters/39_full-duplex-bypass-dualres-ssm.md)（旁路解耦与 SSM 双工前沿）、[第 21 章](../../../../chapters/43_voice-agents-pda-speechrag-tco.md)（Voice Agent 工程与 QA）、[第 22 章](../../../../chapters/41_streaming-serving-epd-cache-specdecode.md)（`E→P→D` Serving、异构量化门禁与毫秒级回滚）及卷六 [第 37 章](../../../../chapters/61_elective-spatial-arrays-gense-hrtf-foa.md)（空间阵列与具身交互），按**“20 行 Hello-World + 参数红线 → 核心源码解剖（`MiniCPM-o 4.5`、`llama.cpp-omni`、`Gander`）→ 云端 `E→P→D` Serving / Prefix Caching / 4 项量化探针 → 6 条端侧导出链 → Voice Agent 蓝图 → 单卡 `1×A800` 实存脚本（`r04/r05/r06/r08` + `live_mic_100loc`）”**完整展开。
>
> **证据徽章**：本页按 [`README.md`](README.md) 约定标注 **`[A-一手源码核验]`**、**`[B-官方文档与论文]`** 与 **`[C-隔离环境复现配方]`**；全部端侧运行时谱系与四层许可统一归口交互式 [全景生态看板（ecosystem.html）](../../../../site/ecosystem.html#tab-ops) 与 [`SOURCES.lock.json`](../SOURCES.lock.json)。从零构建亚 400 ms WebRTC + MCP 生产智能体详见 [手册 07 · 营 1](07_capstone_voice_agent_and_omni_sft.md#ws-01)。

---

<a name="sec-1"></a>

## 1. 20 行可运行 Hello-World、环境隔离与关键参数红线

在深入阅读数万行全双工 C++/Python 源码之前，先用一个 20 行客户端脚本亲手跑通本地音频 Serving 接口，并测出真实端到端延迟。

<a name="sec-1-1"></a>

### 1.1 20 行最小可运行 Hello-World `[Tier 1 单卡 GPU]`

先在终端 1 启动本地兼容 OpenAI 协议的音频服务。单卡 GPU 可直接用 `vllm serve`，并**按显卡架构分流精度**：`Ada / Hopper`（RTX 4090 / L4 / H100，`sm_89+`）启用 `--quantization fp8`；`Ampere`（A800 / A100 / RTX 3090，`sm_80/86`）改用 `--dtype bfloat16`（或 W4A16/W8A16 Marlin 量化权重，不要强启原生 FP8）。若在 `[Tier 0 CPU / Apple Silicon]` 笔记本上，可改跑 §6 的 `mlx_audio.server --port 8090` 或 `whisper.cpp` 服务：

```bash
# 终端 1A（Ada / Hopper，sm_89+，如 RTX 4090 / L4 / H100）：启用原生 FP8（显存 < 10 GiB）
CUDA_VISIBLE_DEVICES=0 vllm serve mistralai/Voxtral-Mini-4B-Realtime-2602 \
  --quantization fp8 --max-model-len 4096 --port 8090 --tokenizer-mode mistral

# 终端 1B（Ampere，sm_80/86，如 A800 / A100 / RTX 3090）：改用 BF16（或 W4A16/W8A16 Marlin，勿强启原生 FP8）
CUDA_VISIBLE_DEVICES=0 vllm serve mistralai/Voxtral-Mini-4B-Realtime-2602 \
  --dtype bfloat16 --max-model-len 4096 --port 8090 --tokenizer-mode mistral
```

随后在终端 2 运行下方 20 行客户端脚本 `hello_audio_serving.py`，将本仓库自带的 [`codes/chapters/ch00/audio/ch00_pcm_16bit.wav`](../audio/ch00_pcm_16bit.wav) 发送至本地服务并量测首包与总响应耗时：

```python
import pathlib, time
import requests

AUDIO_PATH = pathlib.Path("codes/chapters/ch00/audio/ch00_pcm_16bit.wav")
URL = "http://127.0.0.1:8090/v1/audio/transcriptions"

t0 = time.perf_counter()
with AUDIO_PATH.open("rb") as f:
    resp = requests.post(
        URL,
        files={"file": (AUDIO_PATH.name, f, "audio/wav")},
        data={"model": "mistralai/Voxtral-Mini-4B-Realtime-2602", "response_format": "json"},
        timeout=30,
    )
resp.raise_for_status()
elapsed_ms = (time.perf_counter() - t0) * 1000.0
payload = resp.json()
print(f"[Serving Hello-World] HTTP={resp.status_code} | E2E={elapsed_ms:.1f} ms | text={payload.get('text', '')!r}")
```

预期终端输出格式如下（服务预热后单条 2.0 s 音频的本地局域网响应通常落在 80～250 ms）：

```text
[Serving Hello-World] HTTP=200 | E2E=142.6 ms | text='就在天空中也显出...'
```

> **预期转写对照说明**：`ch00_pcm_16bit.wav`（`2.0 s`，16 kHz）截取自仓库真实中文普通话女声母源 [`assets/audio/real_voice/downloaded/zh_female_clean.wav`](../../../../assets/audio/real_voice/downloaded/zh_female_clean.wav)（`3.76 s`，完整句为“就在天空中也显出将到新年的气象来。”）的 `0.10 s～2.10 s` 前半段，因此返回 `text` 应为该句的前半段中文（末尾受 `2.0 s` 截断影响可能略有差异）。若想核对完整整句转写，可直接将脚本中的 `AUDIO_PATH` 换为完整母源 `assets/audio/real_voice/downloaded/zh_female_clean.wav`。

<a name="sec-1-2"></a>

### 1.2 隔离环境约定（`[C-隔离环境复现配方]`）

仓库根目录的 `.venv` 仅锁定 6 个零 GPU 基础包。复现本手册的 PyTorch/CUDA 云端服务、C++ 端侧编译、Apple Silicon MLX 或 LiveKit/Pipecat/MCP 实时语音智能体时，请按运行时类别拆分独立环境：

```bash
# 环境 A：云端多阶段 Omni Serving（vLLM / vLLM-Omni / SGLang-Omni）
uv venv ~/venvs/omni-serving-cuda --python 3.11
source ~/venvs/omni-serving-cuda/bin/activate
uv pip install "vllm==0.34.0" "vllm-omni==0.34.0" "soxr" "librosa" "soundfile" "optimum-quanto" "requests"

# 环境 B：实时 WebRTC Voice Agent + MCP（LiveKit / Pipecat + Smart-Turn v3 + MCP SDK）
uv venv ~/venvs/omni-voice-agent --python 3.11
source ~/venvs/omni-voice-agent/bin/activate
uv pip install "livekit-agents[openai]==1.9.3" "livekit-plugins-openai==1.9.3" \
               "pipecat-ai[daily,silero,local-smart-turn,deepgram,openai,cartesia]==1.18.0" \
               "mcp" "pytest" "pytest-asyncio" "python-dotenv"
```

<a name="sec-1-3"></a>

### 1.3 关键参数红线表：为什么设它与设错的故障后果

下表提炼 Serving、端侧全双工与实时 Voice Agent 中最容易引发线上故障的 7 条红线参数：

| 参数 / 开关 | 为什么要设它 | 设错会触发什么故障 |
| :--- | :--- | :--- |
| **`--max-model-len`** | 约束单请求提示与输出的总长度。先预留音频、图像展开后的 token 与生成预算 | 超过缓存容量时引擎可能无法启动。还须检查每阶段的显存配额、并发与实际 KV 占用 |
| **`exclude=["layers.10*", "layers.11*", "output_proj"]`** | 遵循 `T-Mimi` 异构量化守则，将声码器末两层与波形输出头锁在 FP32 | 全层 INT4/INT8 量化直抵波形线性头，重建语音出现刺耳金属底噪与嘶嘶电流声（试听第 22 章反例 WAV） |
| **`llama_memory_seq_add(..., -n_discard)`** | `llama.cpp-omni` 驱逐滑窗旧 KV 后，把存活后缀的 RoPE 位置统一左移 | 漏调该行会在 KV 位置编码中留下空洞，长通话约 40 秒后位置错位导致模型突然输出乱码 |
| **`VADParams(stop_secs=0.2)` 配 `Smart-Turn v3`** | 在 Pipecat 中让 Silero VAD 快速切出短静音候选，再交由语义模型判定轮次结束 | 若沿用传统 0.8 s VAD 拖尾，会在语义等待之前平白叠加 600 ms 无效静音延迟（施密特滞回空可行域见 [`fig159`](../../../../figures/fig159_ch11_vad_schmitt_empty_feasible.png)） |
| **`listen_prob_scale` / `force_listen_count`** | 调节 `MiniCPM-o 4.5` 在 1 Hz 切片首步采样 <code>&lt;&#124;listen&#124;&gt;</code> 与 <code>&lt;&#124;speak&#124;&gt;</code> 的保守度 | 设得过低会导致模型频繁误抢话打断用户；设得过高则会让用户说完后陷入漫长冷场 |
| **`audioEl.muted = false`（Chromium Bug 687574）** | 将 WebAudio 输出经 `MediaStreamDestination` 桥接至隐藏 `<audio>` 以激活 AEC3 参考 | 设 `muted=true` 或直连 `audioCtx.destination` 会切断回声消除参考支路，触发剧烈啸叫与自打断 |
| **`generation_id` 代际围栏（`Gander`）** | 每次用户打断改向立即递增任务代际号，拦截旧后台任务的迟到回调 | 缺失围栏会导致旧工具调用在话题切换后异步返回，向用户播报早已过期的错误结果 |

<a name="sec-1-4"></a>

### 1.4 闭源商业实时全模态 API 黑盒契约与开源自托管对照

![闭源商业实时全模态 API 黑盒契约与开源级联对照](../../../../figures/svg/svg_arch_hb04_closed_omni_contracts.svg)

上线实时语音产品时，闭源 API 与自托管开源栈的核心边界体现在协议契约与控制权：OpenAI `gpt-realtime / gpt-live-1.2` 将低延迟口语前台与慢工具/深推理后台解耦并暴露会话事件帧；Google `gemini-live-1 / gemini-live-duplex-1` 通过 `v1beta` 协议承接原生双向音视频流；二者均为黑盒推理，而下栏白盒自托管栈则提供可审计的权重、可控客户端回声前端与零云端锁定，但需自担 GPU 编排与尾延迟 SLA。

> **失效红线**：重度依赖闭源实时 API 时，若未冻结静态系统提示词触发前缀缓存、或未在网关层预留自托管回退通道，长通话将遭遇 $O(K^2)$ 计费放大并在旧版接口退市窗口触发服务中断（最新退市排期见 [全景生态看板](../../../../site/ecosystem.html#tab-pricing)）。

---

<a name="sec-2"></a>

## 2. `MiniCPM-o 4.5`：1 Hz TDM 控制词表与全双工主循环源码剖析（`[A-一手源码核验]`）

本节逐行核验 OpenBMB 合并上游代码仓 [`OpenBMB/MiniCPM-V`](https://github.com/OpenBMB/MiniCPM-V)（`C2-03`，Apache-2.0，整合 `MiniCPM-o` 基础源码）、独立仓 [`OpenBMB/MiniCPM-o`](https://github.com/OpenBMB/MiniCPM-o)（`C2-49`，并列锁定）与官方三层演示服务仓 [`OpenBMB/MiniCPM-o-Demo`](https://github.com/OpenBMB/MiniCPM-o-Demo)（`C6-19`）。`MiniCPM-o 4.5`（9B）整合四大子模块：视觉侧为 27 层 `SigLIP2`（隐藏维 1152，补丁 14，NaViT 最多 9 切片与 64 查询 Resampler），听觉侧为 `Whisper-medium`（80 维梅尔，池化步幅 5，1.0 s 分片），语言主干为 `Qwen3-8B`，发声侧为 20 层 768 维 TTS 语言模型与 CosyVoice2-0.5B Token2Wav。

<a name="sec-2-1"></a>

### 2.1 `added_tokens.json` 1 Hz TDM 控制 token 全表（`[A-一手源码核验]`）

先用三句话看懂每 1 秒切片如何决定“继续听”还是“开口说”：第一，模型把连续音视频按每秒切成一个带 `<unit>...</unit>` 边界的单元，并在单元前半段送入这一秒听到的麦克风语音与画面特征；第二，单元进入解码首步时，模型并不直接吐正文，而是先预测一个控制 token——选 <code>&lt;&#124;listen&#124;&gt;</code> 就立刻闭环静默并等下一秒，选 <code>&lt;&#124;speak&#124;&gt;</code> 才展开可发声文本并触发 TTS 支路；第三，若发声中途遇到用户插话信号 <code>&lt;&#124;interrupt&#124;&gt;</code>，模型随即停止吐字并在单元末尾按滑窗裁剪旧历史，从而不依赖外置硬编码状态机就完成全双工切换。

核验 `MiniCPMO45/added_tokens.json` 可见，上述全双工与副语言原语均直接扩展在 Qwen3 词表尾部，完整精确编号收于下方供源码对照查阅：

<details><summary>展开查看：MiniCPM-o 4.5 完整 1 Hz TDM 控制 token ID 对照表（added_tokens.json）</summary>

| 功能分组 | 核验控制 token 与精确 Token ID | 在 1 Hz 全双工循环中的作用 |
| :--- | :--- | :--- |
| **时间切片单元边界** | `<unit>` (`151683`)、`</unit>` (`151684`) | 界定每个 1 秒同步音视频-对话切片的起止，兼作滑窗 KV 淘汰的原子粒度 |
| **思维链边界** | `<think>` (`151667`)、`</think>` (`151668`) | 区分内部推理片段与可发声文本，避免把思考过程送入 TTS 支路 |
| **音频与说话人定界** | <code>&lt;&#124;audio_start&#124;&gt;</code> (`151697`)、<code>&lt;&#124;audio&#124;&gt;</code> (`151698`)、<code>&lt;&#124;audio_end&#124;&gt;</code> (`151699`)<br><code>&lt;&#124;spk_bos&#124;&gt;</code> (`151700`)、<code>&lt;&#124;spk&#124;&gt;</code> (`151701`)、<code>&lt;&#124;spk_eos&#124;&gt;</code> (`151702`) | 标定连续 Whisper 投影特征与参考音色提示的插入位置 |
| **TTS 支路定界** | <code>&lt;&#124;tts_bos&#124;&gt;</code> (`151703`)、<code>&lt;&#124;tts_eos&#124;&gt;</code> (`151704`)、<code>&lt;&#124;tts_pad&#124;&gt;</code> (`151722`) | 触发与对齐隐藏态到 25 Hz 语音离散码本的流式投影 |
| **全双工轮次原语** | <code>&lt;&#124;listen&#124;&gt;</code> (`151705`)、<code>&lt;&#124;speak&#124;&gt;</code> (`151706`)、<code>&lt;&#124;interrupt&#124;&gt;</code> (`151707`)<br><code>&lt;&#124;vad_start&#124;&gt;</code> (`151708`)、<code>&lt;&#124;vad_end&#124;&gt;</code> (`151709`) | 每秒切片起始首步决策：继续静默聆听、开口说话或响应用户打断 |
| **轮次与分块标记** | <code>&lt;&#124;turn_bos&#124;&gt;</code> (`151716`)、<code>&lt;&#124;turn_eos&#124;&gt;</code> (`151717`)、<code>&lt;&#124;chunk_eos&#124;&gt;</code> (`151718`)<br><code>&lt;&#124;chunk_bos&#124;&gt;</code> (`151719`)、<code>&lt;&#124;chunk_tts_bos&#124;&gt;</code> (`151720`)、<code>&lt;&#124;chunk_tts_eos&#124;&gt;</code> (`151721`) | 对齐多块流式文本生成与逐块 TTS 声学合成时钟 |
| **韵律与音色控制** | <code>&lt;&#124;emotion_{start,end}&#124;&gt;</code> (`151710`/`151711`)、<code>&lt;&#124;speed_{start,end}&#124;&gt;</code> (`151712`/`151713`)<br><code>&lt;&#124;pitch_{start,end}&#124;&gt;</code> (`151714`/`151715`)、<code>&lt;&#124;timbre_7&#124;&gt;</code>～<code>&lt;&#124;timbre_31&#124;&gt;</code> (`151723`～`151747`) | 控制情感、语速、基频轮廓与离散音色锚点 |

</details>

<a name="sec-2-2"></a>

### 2.2 流式音频编码、1 秒全双工循环与热切换源码解剖（`[A-一手源码核验]`）

逐行审读 `MiniCPMO45/modeling_minicpmo.py`（4,944 行）、`modeling_minicpmo_unified.py` 与 `utils.py`（2,222 行），先通过一秒时间轴走查图看清单个 1 Hz 全双工单元的运转节奏：

1. **输入与编码（`<unit>` 起点）**：接收 1 秒麦克风音频与 1 帧视频，经流式 Whisper KV 编码与 `AvgPool1d(5)` 下采样后送入 `duplex_prefill()`。
2. **首步决策**：对首步 logits 施加 `listen_prob_scale` 缩放，再采样 `<|listen|>` 或 `<|speak|>`。
3. **静默分支（`<|listen|>`）**：直接追加 `</unit>`，保持静默并等待下一秒切片。
4. **发声分支（`<|speak|>`）**：最多生成 20 个文本 token（通过 `forbidden_tokens` 屏蔽 Markdown 符号），将隐态直传 20 层 TTS LM 产出 `25 + 1 = 26` 个语音码，经 Token2Wav 合成 24 kHz 波形，最后追加 `</unit>` 并调用 `enforce_window()` 与 `_realign_rotary_suffix()`。

下面 25 行精简控制流还原了 `modeling_minicpmo.py`（L533–L649、L1477、L3014–L3268）与 `modeling_minicpmo_unified.py`（L1623、L1725）的真实执行骨架：

```python
# 源码解剖：MiniCPMO45/modeling_minicpmo.py (L533-L649, L1477, L3014-L3268) & utils.py
def run_one_second_duplex_unit(model, audio_1s, video_frame, kv_cache, cfg):
    # 1) 流式 Whisper 编码：维护持久化 audio_past_key_values，裁除前后缀卷积重叠帧
    #    随后经 MultiModalProjector + nn.AvgPool1d(5, stride=5) 压至低帧率表征
    audio_emb = model.encode_streaming_audio(audio_1s, trim_overlap=True)
    vis_emb = model.encode_video_frame(video_frame) if video_frame is not None else None

    # 2) duplex_prefill：注入 <unit> + 音视频嵌入，推进主干 Qwen3-8B KV 缓存
    logits, kv_cache = model.duplex_prefill(audio_emb, vis_emb, kv_cache)

    # 3) 控制首步采样：用 listen_prob_scale 与 force_listen_count 控制抢话保守度
    action = model.sample_duplex_action(
        logits, listen_prob_scale=cfg.listen_prob_scale, force_listen=cfg.force_listen_count
    )
    if action == "<|listen|>":
        kv_cache = model.append_unit_end(kv_cache)       # 保持静默，不触发 TTS 支路
        return None, kv_cache

    # 4) duplex_generate：最多生成 20 个发声文本 token，并用 forbidden_tokens 封禁 Markdown 符号
    #    _validate_sampling_probs 同步拦截 NaN/负概率；隐态直传 20L TTS LM 产出 26 语音码
    text_toks, hidden_states, kv_cache = model.duplex_generate(
        kv_cache, max_new_speak_tokens_per_chunk=20, forbidden_tokens=cfg.forbidden_tokens
    )
    wav_24k = model.token2wav_stream(model.tts_lm_from_hidden(hidden_states))  # 25+1 语音码 -> 24 kHz

    # 5) 滑窗 KV 裁剪 + RoPE 后缀重对齐，防止多轮通话上下文溢出
    kv_cache = model.enforce_window(kv_cache)
    kv_cache = model._realign_rotary_suffix(kv_cache)    # L1477：重对齐旋转位置编码
    return wav_24k, kv_cache
```

在单卡部署形态上，`modeling_minicpmo_unified.py` 中的统一入口 `MiniCPMO` 组合 `DuplexCapability`，在单张 GPU（约 21.5 GiB 显存；A100 编译后约 `0.5 s/unit`）上支持单工对话、半双工、全模态全双工与纯音频全双工的 **< 0.1 ms 热切换**。`HalfDuplexView` 另通过 `save_speculative_snapshot`（L1623）与 `restore_speculative_snapshot`（L1725）实现投机 KV 快照与回滚，高效处理半双工误触发打断。

<a name="sec-2-3"></a>

### 2.3 Gateway / Worker / Backend 三层生产服务拓扑（`[A-一手源码核验]`）

[`OpenBMB/MiniCPM-o-Demo`](https://github.com/OpenBMB/MiniCPM-o-Demo) 将高并发会话路由与重型 GPU 计算彻底分层：

1. **客户端接入**：浏览器通过 WebRTC / WebSocket 接入无状态 FastAPI/WSS 路由器 `gateway.py`（1,574 行）。
2. **网关调度与状态服务**：由 `worker_pool.py` 维护 LRU KV-Cache 会话亲和调度；FIFO 等待队列上限设为 `1000` 并配 EMA 等待时间预估；同步提供 `ref_audio_registry` 参考音色登记与 `session_recording` 会话录制。
3. **工作节点与双后端**：网关将请求下发至 `worker.py` 与 `runtime/{session,events,protocol}.py`，并支持两条推理后端——**路径 A** 为 `py_backend/server.py`（`UnifiedProcessor` + `SileroVAD`），**路径 B** 为 C++ `llama-omni-server`（零 Python GIL 端侧与高密度后端）。

![MiniCPM-o 4.5 生产级 Gateway / Worker / Backend 部署拓扑](../../../../figures/svg/svg_arch_hb04_minicpmo45_gateway_worker_deploy.svg)

对照上图三层隔离结构：无状态 `:8000` `Gateway` 仅承接 WebRTC/WSS 接入、排队与会话路由，支持滚动重启不中断存量算力池；`Worker` 层封装 1 Hz TDM 会话状态机与 `< 0.1 ms` 单工/半双工/全双工模式热切；底层 `Backend` 在单卡约 `21.5 GiB` 显存内可按部署密度无缝切换 Python `UnifiedProcessor` 或纯 C++ `llama-omni-server`。

> **失效红线**：若网关层缺失基于 `session_id` 的 LRU 亲和路由导致同一会话漂移到空闲 Worker，全双工 KV 缓存会被迫重建，引发数秒级首包停顿与历史上下文断裂。

---

<a name="sec-3"></a>

## 3. `llama.cpp-omni`：15k 行 C++ 端侧全模态运行时剖析（`[A-一手源码核验]`）

本地 `llama.cpp-omni/tools/omni/`（锁定提交 `OpenBMB/llama.cpp-omni @ a64932ec61`，`C5-09`）将完整的 MiniCPM-o 4.5 实时音视频全双工链路重写为约 15,000 行无 Python 依赖的 C++/ggml 引擎，可在配备 16 GiB+ 统一内存的 Apple Silicon 笔记本或单张 RTX 4090 上达成亚秒级端到端交互。

<a name="sec-3-1"></a>

### 3.1 五路 GGUF 权重切分与纯 C++ Token2Wav 管线（`[A-一手源码核验]`）

核验 `tools/omni/convert/run_convert.sh`，模型转换脚本先通过 `surgery.py` 把原始 Hugging Face 权重拆解为 `vpm/`、`apm/`、`llm/`、`tts/` 四组子目录，随后生成 5 个独立 GGUF 文件，使不同子网络可以独立选择量化精度或卸载至不同硬件加速器：

| GGUF 编号与模块 | 转换脚本与核心源码 | 张量架构与推荐精度 | 运行期职责与细节 |
| :-: | :--- | :--- | :--- |
| **#1 VPM（视觉）** | `convert_vpm.py --minicpmv_version 100045`<br>`vision.h` / `vision.cpp`（87.7 KB） | SigLIP2 ViT + Resampler<br>FP16（支持 CoreML ANE 卸载） | 处理全局缩略图与局部高分切片，输出 64×4096 视觉嵌入 |
| **#2 APM（听觉）** | `convert_apm.py`<br>`audition.h` / `audition.cpp`（88.4 KB） | Whisper-medium + 梅尔滤波器 + 投影器<br>FP16 / Q8_0 | 16 kHz 输入，`n_fft=400, hop=160`，维护流式 Whisper KV 缓存（`audition_whisper_init_kv_cache`） |
| **#3 LLM（主干）** | `convert_hf_to_gguf.py` + `llama-quantize` | Qwen3-8B<br>F16 / **Q8_0** / **Q4_K_M** | 承担多模态理解、全双工决策与语义隐态输出，是显存压缩主战场 |
| **#4 TTS（声学 LM）** | `convert_hf_to_gguf.py --outtype f16` | 20 层 768 维 TTS LM<br>F16（`emb_code` 与 `head_code` 为 6562×768） | 自回归预测 25 Hz 离散声学码本，并带 RAS 重复循环检测 |
| **#5 Projector** | `convert_projector.py` → `projector.gguf` | 2 层 ggml MLP（`4096 → 768 → 768`，ReLU） | 在 `omni.cpp` 中通过 `projector_forward` 将 LLM 隐态映射至 TTS 嵌入空间 |
| **+ Token2Wav** | `tools/omni/token2wav/token2wav-impl.{h,cpp}`<br>头文件 2,322 行（`@ a64932ec61`）：`init_from_prompt_cache_gguf` / `feed_window` | 纯 C++/ggml CosyVoice2 因果 CFM DiT + UpsampleConformerV2 + HiFT | 快路径 `init_from_prompt_cache_gguf()` + `feed_window()`：采用 **28 token 滑窗**（**25 主 token + 3 前瞻**，首窗用 3 个静音码 `4218` 初始化，步长 25）；另提供 `pyt2w/token2wav_service.py` 独立 GPU 管道回退（约占 3.3 GiB 显存） |

<a name="sec-3-2"></a>

### 3.2 三线程异步队列、双水位滑窗 KV 与 RoPE 平移源码解剖（`[A-一手源码核验]`）

为避免声码器合成或视觉编码阻塞主干语言模型推理，`tools/omni/omni.h`（L73–L105 `@ a64932ec61`：`LLMThreadInfo` 等三结构体）构建了三条显式解耦的异步工作线程与同步原语：

- **`llm_thread`（`LLMThreadInfo`）**：消费由音视频编码器产出的 `omni_embeds*` 队列（含二维 `vision_embed` 与 `audio_embed`），在 `llama_mtx` 互斥锁保护下推进 Prefill 与 Decode，同时把文本增量写入 `text_queue`（配 `std::mutex text_mtx` 与条件变量），并通过原子标志 `break_event`、`ended_with_listen` 与 `llm_generation_done` 响应即时打断。
- **`tts_thread`（`TTSThreadInfo`）**：异步接收 LLM 隐态，经 `projector.gguf` 投射后自回归生成语音码本，同时维护 `tts_all_generated_tokens` 做 RAS 重复抑制，并按每满 **25 个 token** 向声码器队列刷新一块 `tts_token_buffer`。
- **`t2w_thread`（`T2WThreadInfo`）**：逐块取出携带 `is_chunk_end`、`is_final` 与 `round_idx` 标记的 `T2WOut*` 数据包，调用因果流匹配与 HiFT 声码器渲染 24 kHz 音频流。

在长时连续通话下，`omni.cpp` 通过**高水位 4,000 token / 低水位 3,500 token 双阈值迟滞滑窗**（避免每新增 1 个单元就频繁搬移内存）与 **RoPE 位置左移**防止上下文溢出。先看驱逐前后的 KV 槽位变化图：

1. **驱逐前（突破高水位 4,000 token）**：KV 序列依次由 `[0 .. n_keep - 1]` 永不删除的系统提示、`[n_keep .. del_end - 1]` 最旧的 500 个历史 token 与 `[del_end .. 4000]` 近期上下文三段组成。
2. **删除与空洞风险**：`llama_memory_seq_rm()` 清除中间 500 个旧历史槽位；若不执行位置平移，近期上下文与系统提示之间将残留 500 槽 RoPE 空洞。
3. **驱逐后（压回低水位 3,500 token）**：调用 `llama_memory_seq_add(-500)` 将近期上下文连续左移至 `[n_keep .. 3500]`，紧贴 `[0 .. n_keep - 1]` 系统提示。

下面精简对照 `omni.cpp` 中 `llama_memory_seq_rm` / `llama_memory_seq_add` 与全双工迟滞滑窗 `sliding_window_enforce @ a64932ec61` (L3525–L3806) 的核心 C++ 逻辑：

```cpp
// 源码解剖：llama.cpp-omni/tools/omni/omni.cpp — sliding_window_enforce @ a64932ec61 (L3525-L3806)
void kv_cache_slide_window_anatomy(llama_memory_t mem, int n_keep, int &n_past, int n_discard) {
    const int delete_end_pos = n_keep + n_discard;

    // 1) 精准删除系统提示之后的旧历史区间 [n_keep, delete_end_pos)
    llama_memory_seq_rm(mem, /*seq_id=*/0, n_keep, delete_end_pos);

    // 2) 关键步骤：将存活后缀 [delete_end_pos, n_past) 的 RoPE 位置统一左移 -n_discard！
    //    若漏掉此调用，后续注意力查询与旧键的相对距离会出现断裂，通话约 40 秒后突然胡言乱语
    llama_memory_seq_add(mem, /*seq_id=*/0, delete_end_pos, n_past, -n_discard);

    // 3) 同步回退逻辑光标（全双工迟滞模式中按最早非系统 UnitEntry 整块驱逐并累加 position_offset）
    n_past -= n_discard;
}
```

> **架构与单元边界限制**：`llama_memory_seq_rm` 配合 `llama_memory_seq_add(-n_discard)` 仅适用于纯 RoPE 注意力主干（如 Qwen3-8B），在包含线性注意力或 SSM 递推状态的混合架构（如 Qwen3.5-Omni 的 3:1 Gated DeltaNet）上无法直接局部平移。此外，驱逐区间必须严格对齐完整的 `<unit>...</unit>` 边界，以免截断跨模态起止符导致状态机错位。

![llama.cpp-omni 端侧零 Python 16 GiB 部署与滑窗 KV 解剖](../../../../figures/svg/svg_arch_hb04_llamacpp_omni_gguf_threads.svg)

上图三栏汇总了 `llama.cpp-omni` 在 16 GiB 统一内存内跑通全双工的三项源码工程支柱：顶栏将模型拆为五路异构 GGUF（总运存约 10～12 GiB，其中 `#1 VPM` 卸载 CoreML/ANE、`#3 LLM` 压至 `Q4_K_M ~4.9 GiB`、`#5 Token2Wav` 保持 28-tok 滑窗）；中栏以三线程无锁环形队列隔离 `llama_mtx`、每 25 token 刷新声码器，使稳态吞吐仅受最慢单级约束；底栏展示 4,000 / 3,500 双水位迟滞驱逐与 `n_discard = 500` RoPE 后缀左移内存布局。

> **失效红线**：若把 `#2 APM` 或 `#5 Token2Wav` 一并激进量化至 4-bit，或在滑窗驱逐后漏掉 `llama_memory_seq_add(-n_discard)`，分别会导致高频语音清晰度断崖跌落以及长通话约 40 秒后的位置错位乱码。

<a name="sec-3-3"></a>

### 3.3 CoreML / ANE 视觉卸载与本地编译配方（`[A-一手源码核验]` / `[C-隔离环境复现配方]`）

核验 `tools/omni/CMakeLists.txt` 与 `tools/omni/coreml/omni_coreml.mm`，在 macOS 编译时传入 `-DENABLE_COREML=ON` 会自动链接 `Foundation`、`CoreML` 与 `Accelerate`（启用 `-fobjc-arc`），将 FP16 视觉模型 `.mlmodelc`（`coreml_minicpmo45_vit_all_f16`）直接卸载至 Apple Neural Engine 执行。

该 CoreML 模块接收 `pixel_values [1, 3, 14, 14336]`、`position_ids [1, 1024]` 与 `pos_embed_2d [1024, 1, 4096]`，输出 `[1, 64, 4096]` 视觉特征；启动期由 `omni_warmup_ane` 预热 NPU，避免与运行在 Metal GPU 上的 LLM/TTS 争抢计算管线。

```bash
# 隔离环境编译并运行 llama.cpp-omni（macOS Apple Silicon + CoreML ANE 示例）
git clone https://github.com/OpenBMB/llama.cpp-omni.git ~/src/llama.cpp-omni
cd ~/src/llama.cpp-omni
cmake -B build -DCMAKE_BUILD_TYPE=Release -DENABLE_COREML=ON
cmake --build build --target llama-omni-cli --target llama-omni-server --target llama-omni-test-duplex -j

# 启动带零样本音色提示的本地全双工流式 CLI
./build/bin/llama-omni-cli \
  -m /path/to/MiniCPM-o-4_5-gguf/MiniCPM-o-4_5-Q4_K_M.gguf \
  --ref-audio /path/to/voice_prompt.wav
```

---

<a name="sec-4"></a>

## 4. `Gander` 源码与 2026 神经全双工 / 投机聆听配方（`[A-一手源码核验]` / `[B-官方文档与论文]`）

常规端到端语音模型若直接承担复杂代码检索、网页操作或多步外部 API 编排，长耗时工具调用会卡死实时听觉循环；反之，纯级联架构又缺乏原生看听打断直觉。公开仓库 [`Omni-Interaction-Gander/Omni-Interaction-Agent`](https://github.com/Omni-Interaction-Gander/Omni-Interaction-Agent)（Apache-2.0，`arXiv:2609.08977`）给出了开源社区最清晰的 **Cerebellum–Cerebrum（小脑-大脑）双系统分离式**参考实现，由 `minicpm_ft/mcpmft/`（流式小脑）与 `gander_runtime/gander_runtime/`（26 模块编排运行时）组成。

<a name="sec-4-1"></a>

### 4.1 1 秒因果小脑与解耦 Thinker–Talker（`[A-一手源码核验]`）

以下按[发布版 README](https://github.com/Omni-Interaction-Gander/Omni-Interaction-Agent/blob/847ad12f7c6d4d0f1768fcd5b89a9628576d5f24/README.md#L88-L106) 说明基于 `MiniCPM-o 4.5` 的 `minicpm_ft/mcpmft/` 如何处理每秒输入。[论文 §3.2.1 和 §3.3.2](https://arxiv.org/html/2609.08977v3) 与第 20/21 章教学核只用三种控制值，工具调用由专用标记包裹，每段文本长度 $N_t$ 可变且可为零。发布版按以下约定处理。

1. **每 1 秒因果输入**：拼入 1 秒视频帧、1 秒音频块与可选活跃任务上下文。
2. **控制原语先行**：先输出控制 token（`listen`、`speak`、`interrupt` 或 `tool`）。
3. **条件载荷生成**。`speak` 单元将 8 个文本 token 与 50 个 S3 语音 token 对齐。`tool` 单元传递结构化任务操作。

- **控制先行解码**。核对发布版轨迹时，把 `tool` 计入控制值。复算第 21 章练习时，只统计 `listen`、`speak`、`interrupt`，另记工具调用。
- **两阶段训练与解耦部署（`detached_talker.py`、`freeze.py`、`s3_target.py`）**。第一阶段仅训练 LLM 与音频投影器，交互控制损失的权重为 **1.5**。第二阶段冻结 Thinker，用对齐的 S3 目标训练 TTS 投影器与解码器。发布版部署模板用 GPU 0 跑 Thinker，GPU 1 跑解耦的 Talker，GPU 2 跑受管 `faster-whisper-large-v3` ASR。
- **无外置记忆模型的任务板上下文（`context_slate`）**：小脑保留最多 **128 个历史单元**与 **1,500 个前序上下文 token**（训练过滤上限 16,384 token 且不截断），默认运行在 `context_slate` 模式，将当前活跃后台任务摘要直接维护在实时上下文板中，无需额外调用外部记忆 LM。

<a name="sec-4-2"></a>

### 4.2 三原语前脑契约、`TaskLedger` 代际围栏源码解剖与 Stdio MCP（`[A-一手源码核验]`）

`gander_runtime/gander_runtime/` 中最核心的并发安全原语是 **`supervision.py` 的执行代际围栏（Execution-Generation Fencing）**。下面 24 行精简解剖展示了它如何根除“双工竞态脏播报”：

```python
# 源码解剖：gander_runtime/supervision.py (TaskLedger Execution-Generation Fencing)
from dataclasses import dataclass


@dataclass
class ActiveTask:
    task_id: str
    generation: int = 1
    status: str = "running"


class TaskLedgerAnatomy:
    def __init__(self) -> None:
        self.tasks: dict[str, ActiveTask] = {}

    def task_start(self, task_id: str) -> int:
        self.tasks[task_id] = ActiveTask(task_id=task_id, generation=1)
        return 1  # 签发第 1 代执行令牌并异步派发后台大脑

    def task_send_main_redirect(self, task_id: str) -> int:
        # 用户中途打断改向：立即递增代际号，旧代际尚未返回的异步结果自此自动失效
        self.tasks[task_id].generation += 1
        return self.tasks[task_id].generation

    def try_deliver_worker_event(self, task_id: str, event_gen: int, spoken_text: str) -> str | None:
        # 投递前核验代际围栏：迟到的旧代际事件被静默丢弃，绝不污染当前口语播报
        if event_gen != self.tasks[task_id].generation:
            return None  # STALE_EVENT_DROPPED
        return spoken_text
```

上例只检查主路代际。投递前还须核对任务键和终态。以第 21 章教学账本 `GanderTaskLedger` 为例，派发任务时记下代际 `event_gen`。改向后用 `request_permission(tid, prompt, run_generation=event_gen)` 申请审批，缺少代际或沿用旧代际都会被拒绝。回复时把返回的请求标识传给 `task_resolve` 的 `request_id` 参数。

26 个 Python 模块的职责分工汇总如下：

| 源码模块 | 核验规模与核心类/函数 | 解决的 Voice Agent 核心痛点 |
| :--- | :--- | :--- |
| `lean_realtime.py`<br>`lean_control.py` | 极简三原语前脑接口：<br>`task_start`、`task_send`、`task_resolve` | 小脑只需发出三类结构化动作：`task_start` 发起新后台任务；`task_send` 支持 `mode=main`（中途改向主执行流）或 `mode=fork`（只读旁路追问）；`task_resolve` 用于取消任务或审批高风险权限，由确定性解析器绑定至 `ActiveTask` 任务板 |
| `supervision.py`<br>`gateway.py` | `TaskLedger`（2,117 行）<br>运行时网关（4,932 行）<br>`InteractionBroker` | 将对象严格分层为 `Projects / Tasks / Runs / Worker Events / Deliveries`。通过执行代际围栏拦截用户打断改向后迟到的旧代际异步回调，根除双工竞态脏播报 |
| `coordination.py`<br>`codex_coordinator.py` | 策略协调层（1,491 行 + 1,065 行） | 可选启用协调器模式，通过 `NotifyPolicy`、`AskPolicy`、`AuthorityPolicy`、`DeliveryPolicy` 四套策略控制何时主动口头播报进度、何时请求用户澄清授权 |
| `asr_process.py`<br>`media_timeline.py`<br>`screen.py` | `AudioCaptureTimeline`<br>`LatestScreenFrameBuffer`<br>`ScreenFrameRateGate` | **双轨可信绑定**：小脑直接听原始波形感知停顿与打断，受管 `faster-whisper-large-v3` 则为后台大脑生成高准确度可信文本指令，并将摄像头/屏幕最新帧按统一时间戳对齐到对应语音轮次 |
| `providers/codex.py`<br>`worker_tool_router.py`<br>`worker_tools_mcp.py` | 可插拔后台大脑 + 无依赖 Stdio MCP 工具服务 | 后台大脑（如 `codex app-server --stdio`）通过鉴权路由反向调用 3 个与厂商解耦的拉取式工具：`context_fetch`（按需拉取历史轮次/工件/视频帧）、`memory_search`（检索跨会话记忆）与 `share`（将已核验的阶段性里程碑推送回实时口语播报） |

`Gander` 在 **Full-Duplex-Bench v2/v3**（`arXiv:2510.07838` / `arXiv:2604.04847`）、Daily-Omni 与 WorldSense 上的完整对比成绩统一托管于正文第 20/21 章与 [手册 06](06_benchmarks_errata_and_licenses.md#sec-2-1)，此处给出推荐的 3 卡隔离启动拓扑：

![Gander 双脑协同、TaskLedger 代际围栏与 Stdio MCP 源码拓扑](../../../../figures/svg/svg_arch_hb04_gander_taskledger_mcp_arch.svg)

上图完整勾勒了 `Gander` 的非阻塞双脑数据流：16 kHz 音频与 1 FPS 画面一路进 `lean_realtime.py` 维持 1 Hz 因果口语小脑，另一路经 `asr_process.py` 转成高可信文本送入 `codex app-server` 后台大脑；2,117 行 `TaskLedger` 在两者之间立起执行代际校验门（`event_gen == active.gen_id ?`），任何后台结果与 `worker_tools_mcp.py` 无依赖 Stdio MCP 工具回调都必须通过代际核验后才能经 `task_resolve` 或 `share` 汇入口语播报。

> **失效红线**：若后台大脑直接旁路 `TaskLedger` 代际校验门向 TTS 推送异步文本，或未在 `task_resolve` 权限审批时核对 `request_id` 与当前代际，用户在改向打断后仍会听见过期任务插播或误批准旧代际高风险操作。

```bash
# 隔离环境骨架：Gander 3 卡隔离部署（GPU 0 Thinker / GPU 1 解耦 Talker / GPU 2 ASR）
git clone https://github.com/Omni-Interaction-Gander/Omni-Interaction-Agent.git ~/src/gander
CUDA_VISIBLE_DEVICES=0 python -m gander_runtime.thinker_worker --port 9001 &
CUDA_VISIBLE_DEVICES=1 python -m gander_runtime.talker_worker  --port 9002 &
CUDA_VISIBLE_DEVICES=2 python -m gander_runtime.asr_process    --model faster-whisper-large-v3 --port 9003 &
python -m gander_runtime.gateway --thinker 127.0.0.1:9001 --talker 127.0.0.1:9002 --asr 127.0.0.1:9003
```

<a name="sec-4-3"></a>

### 4.3 2026 神经全双工、投机聆听与神经声学前端配方（`[B-官方文档与论文]`）

除 1 Hz 分片架构外，2025–2026 神经全双工与声学前端在视觉耦合、非阻塞动作通道、播放锚定与零训练加速四个维度实现关键突破（理论公式见正文第 19～20 章与第 22 章）：

| 机制 / 模型与出处 | 开源仓库 / 许可边界 | 核心架构与实测指标 | 工程落地要点 |
| :--- | :--- | :--- | :--- |
| **MoshiVis**<br>`arXiv:2503.15633` | [`kyutai-labs/moshi`](https://github.com/kyutai-labs/moshi) 生态（代码 MIT/Apache；权重 CC-BY-4.0） | 通过轻量门控跨注意力适配器把 PaliGemma 视觉编码器接入 Moshi | 不破坏原生 80 ms 双工时钟，实现实时看图语音对话 |
| **DuplexSLA**<br>`arXiv:2605.20755` | 论文方案（基于 7B `Step-Audio-2-mini`） | 共享 **160 ms 分块时钟**统一三通道：用户音频 + 助手音频 + 限速文本动作通道（$\le 10$ tok/块） | `DuplexSLA-Bench` 工具调用 **85.56% @ 0.64 s**（较级联 2.77 s 快 4.3×），回馈词 **98.33%** |
| **AdaptDuplex**<br>`arXiv:2609.29217` | 论文方案（扩展 `Qwen3-Omni`） | 将听/说/回馈/非阻塞推理外显为决策 token，支持**免训练运行期 Logit Bias 偏置调度** | FDB-v1 打断接管率 **0.985 @ 0.131 s**；HumDial-FDBench 达 **69.6～72.9** |
| **Self-Listening**<br>`arXiv:2609.05592` | `LoopSpeech` 生态（基于 `Qwen2.5-Omni-7B`） | 将模型**实际已播放**的波形回灌输入侧，以神经方式对齐播放时间轴 | 消除异步“幻影上下文”锚定差，`AnchorSpeech` 从 **7.8% 跃升至 73.0%** |
| **Speculative Listening**<br>`arXiv:2611.06982` | 论文方案（CUHK-SZ / Amphion） | 利用“静默假设”（**95.3%** 分块输出不被新音频改变，88% 分歧发生在首 token）在聆听空窗预草拟 + 跨块次优候选池无损校验 | 零重训实现发声块 **2.6×～2.8×**、工具块最高 **23.4×** 加速，解码延迟 **-73%**（74～241 ms） |
| **DTLN-aec** & **DeepFilterNet 3**<br>`2010.14337` / `2305.08227` | [`breizhn/DTLN-aec`](https://github.com/breizhn/DTLN-aec)（**MIT**）；[`Rikorose/DeepFilterNet`](https://github.com/Rikorose/DeepFilterNet)（MIT/Apache） | `DTLN-aec` 为双信号 LSTM 轻量神经回声消除；`DeepFilterNet 3` 提供超低延迟 ERB 深度滤波降噪 | 可直接与 WebRTC AEC3 级联，在树莓派或笔记本 CPU 上实时运行（生成式降噪幻觉边界见 [`fig162`](../../../../figures/fig162_ch15_gen_se_hallucination_urgent.png)） |

> **许可提醒（全双工开源权重边界）**：`NVIDIA NemotronLabs VoiceChat (11B)`（`arXiv:2609.21967`）采用 **OpenMDW License Agreement v1.1**，与 `PersonaPlex` 的 NVIDIA Open Model License 属于不同条款体系，商业部署前须分别完成法务核验。

---

<a name="sec-5"></a>

## 5. 云端高并发 Serving、少步流蒸馏与异构量化 CLI（`[B-官方文档与论文]` / `[C-隔离环境复现配方]`）

**版本核对（2026-12-15）**。[vLLM 0.35.0](https://github.com/vllm-project/vllm/releases/tag/v0.35.0) 已正式发布；对应的 [vLLM-Omni 0.35.0rc1](https://github.com/vllm-project/vllm-omni/releases/tag/v0.35.0rc1) 是 12 月 12 日发布的候选版。以下配方固定使用两个项目的 0.34.0。记录实际解析出的依赖版本和显卡驱动，在独立环境验证后再迁移。表内历史测试见第 22 章，不能当成新版本的复测结果。

<a name="sec-5-1"></a>

### 5.1 五大云端 Serving 引擎架构对照与启动配方（`[B-官方文档与论文]` / `[C-隔离环境复现配方]`）

| 引擎与官方仓库 | 核心架构与多模态机制 | 核心延迟 / 并发特性（详见第 22 章与手册 06） | 典型适用场景 |
| :--- | :--- | :--- | :--- |
| **[vllm-project/vllm](https://github.com/vllm-project/vllm)**（Apache-2.0） | 核心高吞吐推理引擎，原生内置多模态音频输入与 `/v1/audio/transcriptions` 路由 | 原生服务 `Whisper`、`Qwen2-Audio`、[`Voxtral-Mini-4B-Realtime`](https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602)、`Ultravox` 与 `Gemma` 音频理解 | 单阶段音频理解、流式 ASR 与标准 OpenAI 音频接口服务 |
| **[vllm-project/vllm-omni](https://github.com/vllm-project/vllm-omni/releases/tag/v0.34.0)**（Apache-2.0） | 多阶段解耦。双工会话绑定副本组，跨节点部署时保留路由关系 | 检查 Haru-4B 双工会话的打断与续接，另测 Ming-3.0-TTS Tiny 的流式合成 | 需要组合多阶段服务或扩展双工会话的场景 |
| **[sgl-project/sglang-omni](https://github.com/sgl-project/sglang-omni)**（Apache-2.0） | 分离调度和传输，按阶段选择后端 | 记录可复用前缀长度与命中率。中途打断后还要验证会话历史 | 多轮音视频对话与流式语音生成 |
| **[vox-serve/vox-serve](https://github.com/vox-serve/vox-serve)**<br>`arXiv:2602.00269` | 单卡 GPU **SM 空间切分** + **三紧迫度异步泳道**（优先保障首包与播放截止块） | 单卡 H100 严守 200 ms TTFA SLO 与零播放卡顿的高密度调度 | 单卡或中小集群高密度流式 SpeechLM 与严格 SLO 场景 |
| **[NVIDIA/TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM) + Triton** | C++/CUDA 编译期算子融合 + Triton Decoupled gRPC 与 BLS 零拷贝交接 | Whisper-v3-turbo 极高离线 RTFx；CosyVoice 2 `use_spk2info_cache` 低首包 | 极致延迟敏感的企业级固定 ASR / TTS 私有化部署 |

```bash
# 配方 1 与配方 2 在环境 A 中分开测试，服务启动前先检查版本。
python -c "from importlib.metadata import version as v; print(v('vllm'), v('vllm-omni'))"
CUDA_VISIBLE_DEVICES=0 VLLM_DISABLE_COMPILE_CACHE=1 vllm serve mistralai/Voxtral-Mini-4B-Realtime-2602 --compilation_config '{"cudagraph_mode":"PIECEWISE"}' --port 8090

# 配方 2 在单机双卡 CUDA 上使用随包配置，由同一个命令启动三个阶段。
CUDA_VISIBLE_DEVICES=0,1 vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct \
  --omni --port 8091

# 另开终端。以下探针只验证服务可达和模型登记，不能计作首音延迟。
curl --fail --silent --show-error http://127.0.0.1:8091/health
curl --fail --silent --show-error http://127.0.0.1:8091/v1/models
# 两个服务端口默认仅用于受控开发环境。
```

> 按 [0.34.0 官方启动示例](https://docs.vllm.ai/projects/vllm-omni/en/v0.34.0/user_guide/examples/online_serving/qwen3_omni/)启动后，对照[设备映射](https://github.com/vllm-project/vllm-omni/blob/v0.34.0/vllm_omni/deploy/qwen3_omni_moe.yaml)检查阶段 0 在设备 0，阶段 1 和 2 在设备 1。平台覆盖项可能改变分配。自定义部署使用 `--deploy-config`。检查[最终配置](https://docs.vllm.ai/projects/vllm-omni/en/v0.34.0/configuration/stage_configs/)，任一阶段解析为 `model_runner: v1` 都会导致启动失败。测时请发送真实音频请求，分别记录首个可解码音频块和实际播放时刻。

<a name="sec-5-2"></a>

### 5.2 异构量化守则、命令清单与少步流蒸馏锚点（`[B-官方文档与论文]` / `[C-隔离环境复现配方]`）

三子系统异构量化（完整消融数据见正文第 22 章 `§22.4`）须守住三条底线：

1. **Thinker 主干——以非词义声学任务验收**：Geng 等人论文 ***Text Scores Do Not Establish Performance on Lexically Non-Diagnostic Speech Tasks***（`arXiv:2609.26823v2`）证实，在 Qwen2-Audio 上仅凭词义/翻译指标会出现“词义盲点”——6-bit 与 7-bit 混合精度下 FLEURS 翻译分差异的 95% 置信区间均含零（`-0.13` 与 `-0.05 chrF`），但 6-bit 在 RAVDESS 说话人无关情感识别上已显著下跌 **`-3.71 pp`**（$p = 0.0148$），同预算对照亦未证明特定模块分配最优。因此 FP8/INT8 为默认无损线，压至更低位宽前须叠加情感与副语言回归测试（详见 `E14-08`）。
2. **音频编码器——守住 `W4A8` / 动态 `INT8`**：避免对 Conformer/Whisper 编码器启用 `W4A4` 或激进静态 PTQ（`arXiv:2203.15952`、`arXiv:2511.08093`）。
3. **编解码器与声码器——保留末层 FP32**：参照 `T-Mimi`（`arXiv:2601.20094`），前段可量化至 INT8，但贴近波形输出的末两层与线性头保留 FP32，避免全 INT4 诱发金属底噪。

```bash
# CLI 1：GGUF 异构量化（LLM 压至 Q4_K_M，听觉前端保留 Q8_0 / FP16）
./build/bin/llama-quantize minicpmo45-llm-f16.gguf minicpmo45-llm-q4_k_m.gguf Q4_K_M
./build/bin/llama-quantize minicpmo45-apm-f16.gguf minicpmo45-apm-q8_0.gguf Q8_0
```

将下方 CLI 2 保存为 `quantize_codec_decoder.py`，并在隔离环境 `omni-serving-cuda` 中执行 `python3 quantize_codec_decoder.py`。脚本用 `optimum-quanto` 对 12 层编解码器前 10 层执行动态 INT8 权重量化，保护末两层与波形输出头为 FP32，并打印逐层位宽与显存压缩比：

```python
"""CLI 2: Heterogeneous INT8 quantization of a 12-layer codec decoder via Optimum-Quanto.

Quantizes early blocks (layers.0..9) to INT8 weights while keeping the final two
decoder blocks (layers.10, layers.11) and waveform projection head in FP32
(T-Mimi rule, arXiv:2601.20094). Run inside the isolated `omni-serving-cuda` venv.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from optimum.quanto import freeze, qint8, quantize


class CodecDecoder(nn.Module):
    """Minimal 12-layer causal codec decoder matching T-Mimi's 12.5 Hz -> 24 kHz head."""

    def __init__(self, hidden_dim: int = 256, n_layers: int = 12, hop_samples: int = 1920) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.SiLU(),
                    nn.Linear(hidden_dim, hidden_dim),
                )
                for _ in range(n_layers)
            ]
        )
        self.output_proj = nn.Linear(hidden_dim, hop_samples)

    def forward(self, latents: torch.Tensor) -> torch.Tensor:
        hidden = latents
        for block in self.layers:
            hidden = hidden + block(hidden)
        return self.output_proj(hidden)


def weight_nbytes(tensor: torch.Tensor) -> int:
    """Return packed storage bytes for both plain FP32 tensors and frozen QTensor weights."""
    if hasattr(tensor, "_data") and hasattr(tensor, "_scale"):
        data_bytes = int(tensor._data.numel() * tensor._data.element_size())
        scale_bytes = int(tensor._scale.numel() * tensor._scale.element_size())
        return data_bytes + scale_bytes
    return int(tensor.numel() * tensor.element_size())


def summarize_linear_layers(model: nn.Module) -> tuple[int, list[tuple[str, str, int]]]:
    total_bytes = 0
    rows: list[tuple[str, str, int]] = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            weight = module.weight
            nbytes = weight_nbytes(weight)
            total_bytes += nbytes
            if hasattr(weight, "_data"):
                dtype_label = f"qint8 ({weight._data.dtype})"
            else:
                dtype_label = str(weight.dtype).replace("torch.", "")
            rows.append((name, dtype_label, nbytes))
    return total_bytes, rows


def main() -> None:
    torch.manual_seed(12)
    codec_decoder = CodecDecoder(hidden_dim=256, n_layers=12, hop_samples=1920).eval()
    fp32_bytes, _ = summarize_linear_layers(codec_decoder)

    # Quantize layers.0..9 weights to INT8 while protecting the last two blocks and head.
    exclude_patterns = ["layers.10*", "layers.11*", "output_proj"]
    quantize(codec_decoder, weights=qint8, activations=None, exclude=exclude_patterns)
    freeze(codec_decoder)

    quant_bytes, rows = summarize_linear_layers(codec_decoder)
    sample_latents = torch.randn(1, 25, 256)  # 2.0 s @ 12.5 Hz
    with torch.no_grad():
        waveform_frames = codec_decoder(sample_latents)

    assert waveform_frames.shape == (1, 25, 1920)
    assert torch.isfinite(waveform_frames).all()

    # Verify T-Mimi precision boundary: early layers quantized, tail layers + head in FP32.
    dtype_by_layer = {name: label for name, label, _ in rows}
    assert dtype_by_layer["layers.0.0"].startswith("qint8")
    assert dtype_by_layer["layers.10.0"] == "float32"
    assert dtype_by_layer["layers.11.0"] == "float32"
    assert dtype_by_layer["output_proj"] == "float32"

    ratio = fp32_bytes / max(1, quant_bytes)
    print(f"FP32 weights: {fp32_bytes / 1e6:.2f} MB -> Mixed INT8/FP32: {quant_bytes / 1e6:.2f} MB ({ratio:.2f}x)")
    for name, dtype_label, nbytes in (rows[0], rows[-3], rows[-2], rows[-1]):
        print(f"  {name:<14s} | {dtype_label:<22s} | {nbytes / 1e3:7.1f} KB")
    print(f"Forward smoke output: shape={tuple(waveform_frames.shape)}, finite=True")


if __name__ == "__main__":
    main()
```

**少步流蒸馏方法索引（对应第 22 章 `§22.4.3`）**：将 10～32 步 CFM/扩散声码器或 TTS 压缩至 1～4 步推理时，重点参照三条路线：

- **`Consistency Flow Matching`**（`arXiv:2407.02398`）：沿直路径强制速度自洽。
- **`Align Your Flow`**（`arXiv:2506.14603`）：NVIDIA 连续时间流映射蒸馏。
- **`DMD2`**（`arXiv:2405.14867`）：改进分布匹配蒸馏，直接驱动 `DMOSpeech 1/2`（`2410.11097` / `2507.14988`）。

![量化、少步蒸馏、动态剪枝与三大异构端侧栈全景（HB-04 / Ch14）](../../../../figures/svg/svg_arch_hb04_quant_distill_edge_stacks.svg)

上图从算法压缩到端侧运行时打通两层工程视图：上栏串起 `QuaRot`/`KIVI` 抗离群值量化（严守 `sm_80` 禁原生 FP8 红线）、`IntMeanFlow`/分布匹配 1～4 NFE 少步流蒸馏与 `SPAR-K` 周期复位稳长程 KV；下栏并排对照 `ExecuTorch`（移动端防 NPU 算子静默回落 CPU）、`mlx-audio`（Mac / iOS 统一内存原生并行）与 `LiteRT` / 浏览器端（零安装零上传）三大异构端侧栈，并在末端经声码器 Overlap-Add 拼接出连续无爆音波形。

> **失效红线**：在 Ampere `sm_80` 卡强启原生 FP8、或端侧编译未拦截算子回落 CPU 时，前者直接触发硬件不支持报错，后者会让移动端 `RTF` 骤升至 `> 1.0` 并迅速触发热节流降频。

<a name="sec-5-3"></a>

### 5.3 `E→P→D` 三阶段解耦 Serving、BLAKE3 `int16` Prefix Caching 与 5 步原子回滚（`[B-官方文档与论文]` / `[C-隔离环境复现配方]`）

纯文本大模型广泛采用 `P–D`（Prefill–Decode）分离，但全模态语音服务多出高算力卷积与局部块注意力的 **Encode 阶段（`E`）**。若将 `E`、`P` 与 `D` 绑定在同一串行流，单条 `120 s` 突发语音备忘录（`1,500–3,000` 音频帧）即可让其余 `31` 路 `80 ms` 全双工通话集体破拍 `185 ms`（详见正文 [第 22 章 `§22.2–§22.3`](../../../../chapters/41_streaming-serving-epd-cache-specdecode.md#sec-41-2)）。生产架构必须升级为 **`E → P → D` 三阶段物理分离**，并严防跨池隐态传输墙与音频 Prefix Cache 失效两大陷阱：

$$
\mathrm{BW}_{\mathrm{hid}} = B \cdot f_r \cdot d_{\mathrm{think}} \cdot b_h, \qquad
\mathrm{BW}_{\mathrm{id}} = B \cdot f_r \cdot 4, \qquad
\frac{\mathrm{BW}_{\mathrm{hid}}}{\mathrm{BW}_{\mathrm{id}}} = \frac{d_{\mathrm{think}} \cdot b_h}{4}
\tag{H4-1}
$$

式中 $B$ 为并发通话路数，$f_r$ 为音频特征帧率，$d_{\mathrm{think}}$ 为 Thinker 隐藏维度，$b_h$ 为单元素字节宽（BF16 取 `2 B`），$\mathrm{BW}_{\mathrm{hid}}$ 与 $\mathrm{BW}_{\mathrm{id}}$ 分别为跨池传递连续隐态与 4 字节离散 ID 的带宽需求。当 $d_{\mathrm{think}} = 4{,}096, b_h = 2$ 时，隐态传输带宽比离散 ID 膨胀 **`2,048×`**，因此 `E → P → D` 池间必须经同机 SHM / NVLink NCCL 或跨机 RDMA（`vLLM-Omni OmniConnector` / `SGLang-Omni` / `vox-serve` 单卡 SM `100/32` 切分）零拷贝交接，绝不走 HTTP/JSON。同时 `E` 池须为每路常驻 **`18.0 MiB`** 因果卷积与滑窗环形状态池（32 路仅 `0.56 GiB`），避免无状态 `200 ms` 硬切片把 WER 从 `4.8%` 恶化至 `13.6%`。

**BLAKE3 `int16` 音频 Prefix Caching 实操**：浮点重采样与 STFT 在跨批归约时会引入 `1e-6` 级数值抖动，直接对 `float32` 波形或音频隐态做字节哈希会让 Prefix Cache 命中率归零。正确做法是在网关入口统一量化为确定性 **`int16` PCM**，按 `block_size = 16` 音频 token 对应的物理窗做链式 **`BLAKE3`** 哈希（配合 `Pinned Anchor / Frozen Summary / Live Audio Tail` 三段冻结槽），使系统提示跨用户零拷贝共享而不同录音绝不串页：

```python
# 确定性 int16 PCM 链式 BLAKE3 音频 Prefix Caching 键构造（隔离环境 pip install blake3）
import hashlib
import numpy as np

try:
    from blake3 import blake3 as _hash_fn
except ImportError:
    _hash_fn = hashlib.sha256  # 未安装 blake3 时无缝回退至 SHA-256 保持接口一致


def compute_chained_audio_block_hashes(
    pcm_int16: np.ndarray,
    system_prefix_hash: bytes,
    samples_per_block: int = 20480,  # 例如 16 kHz 下 1.28 s = 16 个 12.5 Hz 音频 token
) -> list[bytes]:
    assert pcm_int16.dtype == np.int16, "Must normalize to deterministic int16 PCM before hashing"
    prev = system_prefix_hash
    hashes: list[bytes] = []
    n_blocks = len(pcm_int16) // samples_per_block
    for idx in range(n_blocks):
        chunk = np.ascontiguousarray(pcm_int16[idx * samples_per_block : (idx + 1) * samples_per_block])
        prev = _hash_fn(prev + b"|aud_i16|" + chunk.tobytes()).digest()
        hashes.append(prev)
    return hashes
```

**`< 15 ms` 5 步原子打断回滚实操（兼容 3:1 Gated DeltaNet 混合架构）**：现代 32 层混合主干（24 层 Gated DeltaNet + 8 层全 GQA）的循环状态矩阵不可逆，不能像纯 KV Cache 直接切片倒退。服务端按每 `500 ms` 留存 $K_{\mathrm{snap}} = 8$ 份环形快照（覆盖 `4.0 s` 打断窗），32 路 60 分钟通话的总状态显存满足：

$$
M_{\mathrm{hybrid}} = M_{\mathrm{GQA}}^{(8\mathrm{L})} + M_{\mathrm{DeltaNet}}^{(24\mathrm{L},\, K_{\mathrm{snap}})}, \qquad
M_{\mathrm{DeltaNet}} = B_{\mathrm{batch}} \cdot L_{\mathrm{lin}} \cdot H \cdot d_k \cdot d_v \cdot b_s \cdot K_{\mathrm{snap}}
\tag{H4-2}
$$

式中 $B_{\mathrm{batch}} = 32$ 为并发路数，$L_{\mathrm{lin}} = 24$ 为线性循环层数，$H = 16$ 为头数，$d_k = d_v = 128$ 为单头维度，$b_s = 2\ \mathrm{B}$（BF16），$K_{\mathrm{snap}} = 8$ 为快照份数，算得单路快照精确为 `96.00 MiB`、32 路总计 `3.00 GiB`（叠加 `8L` GQA `24.00 GiB` 共 `27.00 GiB`，相对 `32L` 全 GQA `96.00 GiB` 压降 `3.56×`）。收到客户端打断游标 `played_ms`（映射至步号 $t_{\mathrm{target}}$）后严格按 5 步原子回滚：

1. **Step 1（摘除调度锁界）**：`abort(req_id)` 立即将请求迁出 Continuous Batching 活跃批，锁死目标回滚步 $t_{\mathrm{target}}$。
2. **Step 2（截断 KV 尾页与回退引用计数）**：释放 $t > t_{\mathrm{target}}$ 的 PagedAttention 物理页回空闲池，下调半满尾页 `slot_len` 并递减 RadixTree 前缀节点引用计数。
3. **Step 3（命中最近循环快照）**：在环形快照槽中定位满足 $t_{\mathrm{snap}} \le t_{\mathrm{target}}$ 的最大快照点 $t_{\mathrm{snap}}$。
4. **Step 4（重放极短残余步差）**：装载 $\mathbf{S}_{t_{\mathrm{snap}}}$ 后仅前向重放 $(t_{\mathrm{snap}}, t_{\mathrm{target}}]$（不足 `500 ms`），彻底规避无快照重算 60 min 历史耗时 `4.8 s` 的事故。
5. **Step 5（清理过期快照与 WOLA 淡出）**：清除 $t > t_{\mathrm{target}}$ 的旧快照，冲刷 Thinker→Talker 队列并对声码器施加 `5–10 ms` 余弦淡出后无缝续接新轮次。

<a name="sec-5-4"></a>

### 5.4 4 项音频量化退化强制探针门禁（配合 `r08`）（`[A-一手源码核验]` / `[B-官方文档与论文]`）

单凭词错率（WER）或困惑度（PPL）验收音频量化会漏放声调发扁、高频齿擦音糊团、情感衰退与低 SNR 插入幻觉。凡经过量化、蒸馏或端侧导出的模型，上线前必须逐项通过下表 **4 项音频量化退化强制探针**（与 [第 22 章 `§22.4.2`](../../../../chapters/41_streaming-serving-epd-cache-specdecode.md#sec-41-4-2) 及 [`codes/recipes/r08_codec_vocoder_hetero_quant.py`](../../../../codes/recipes/r08_codec_vocoder_hetero_quant.py) 严格对拍）：

$$
G_{\mathrm{quant}} = \mathbb{I}\!\left[\Delta \mathrm{RMSE}_{f_0} \le 5\ \mathrm{Hz}\right] \cdot
\mathbb{I}\!\left[\Delta \mathrm{HF}_{4\text{--}7.5\mathrm{k}} \le 1.5\ \mathrm{dB}\right] \cdot
\mathbb{I}\!\left[\Delta \mathrm{SER} \le 1.0\ \mathrm{pp}\right] \cdot
\mathbb{I}\!\left[\Delta \mathrm{Hallu}_{\mathrm{lowSNR}} \le 1.0\ \mathrm{pp}\right]
\tag{H4-3}
$$

式中 $\Delta \mathrm{RMSE}_{f_0}$ 为汉语四声基频轮廓误差增幅，$\Delta \mathrm{HF}_{4\text{--}7.5\mathrm{k}}$ 为 `4–7.5 kHz` 高频擦音能量保留偏差，$\Delta \mathrm{SER}$ 为反讽与情感识别掉点，$\Delta \mathrm{Hallu}_{\mathrm{lowSNR}}$ 为低信噪比静音/噪底插入幻觉率增幅，仅当四项指示函数联乘 $G_{\mathrm{quant}} = 1$ 时允许灰度放行。

| 强制探针 | 核心观测指标与放行阈值 | 典型失效原因与 `r08` 实测对拍 |
| :--- | :--- | :--- |
| **探针 1 · 声调 $f_0$ 畸变与长流漂移** | 四声 $f_0$ RMSE 增幅 `<= 5 Hz`；`60 s` 长流导出 vs FP32 隐态余弦 `>= 0.999` | 编码器或流式状态量化误差跨帧累积，令普通话四声轮廓变平 |
| **探针 2 · 高频擦音 `4–7.5 kHz` 保留比** | 声码器 `4–7.5 kHz` 高频滚降 `<= 1.5 dB`；中英 `MER` 增幅 `<= +0.3 pp` | 实跑 `r08` 证实：统一 INT4 的 `4–8 kHz` 高频 LSD 崩至 **`59.211 dB`**；保护 `5%` 低频离群通道并锁定末两层 FP32 后压至 **`11.660 dB`**（全模型仍享 `2.69×` 压缩） |
| **探针 3 · 副语言情感保真与底噪蜂鸣** | 反讽/情感掉点 `<= 1.0 pp`；声纹 `ΔEER <= +0.10 pp`；静音底噪抬升 `<= 2.0 dB` | 防 `Qwen2-Audio` 6-bit 词义盲点（RAVDESS 跌 `-3.71 pp`）与声码器 `Snake` 金属蜂鸣 |
| **探针 4 · 低 SNR 幻觉率与 15 min 热稳态** | 低 SNR（`0–5 dB`）插入幻觉增幅 `<= +1.0 pp`；端侧 `15 min` 压测 `P95 RTF < 0.85` | 低比特破坏弱语音/噪底边界放大自回归脑补；移动端 NPU 连续满载易触发热节流破拍 |

---

<a name="sec-6"></a>

## 6. 6 条端侧导出链实战手册与单源看板入口（`[B-官方文档与论文]` / `[C-隔离环境复现配方]`）

> **单一事实源直达**：九大端侧与移动端语音/全模态运行时（`whisper.cpp`、`llama.cpp`、`faster-whisper`、`mlx-audio`、`LiteRT-LM`、`sherpa-onnx`、`ExecuTorch`、`MNN`、`transformers.js`）的量化特性、硬件后端与四层许可边界已统一归口至交互式 **[全景生态看板（ecosystem.html）](../../../../site/ecosystem.html#tab-ops)**（由 [`SOURCES.lock.json`](../SOURCES.lock.json) Cat 5 与 [`reports/snapshots/2026-12.json`](../../../../reports/snapshots/2026-12.json) 自动渲染）及 **[HB-06](06_benchmarks_errata_and_licenses.md#sec-3-3)**（端侧 TTS 许可警示见 `L16` / `L22`）。

面向从服务器单卡、笔记本到手机与浏览器的全场景离线落地，下表汇总 **6 条主流端侧导出链**的图优化关口、量化配比与第一避坑红线（理论对照见 [第 22 章 `§22.5`](../../../../chapters/41_streaming-serving-epd-cache-specdecode.md#sec-41-5)）：

| 端侧导出链 | 目标硬件与典型模型 | 核心导出命令 / 图优化关口 | 量化配比与必查避坑红线 |
| :--- | :--- | :--- | :--- |
| **1. `ONNX Runtime`** | CPU / DirectML / CoreML（`Parakeet-TDT`、`Zipformer`、`Silero/TEN-VAD`、`ReDimNet2`） | `torch.onnx.export(..., opset_version=17)` 将流式缓存显式 I/O 化（联动 `r04` 五进五出契约）；复数 STFT 改纯实数矩阵乘 | 编码器用 Dynamic INT8 / QDQ；导出后必验分块流式 vs 离线整段 `max_abs_diff < 1e-5` |
| **2. `TensorRT sm_80 FP32/BF16`** | NVIDIA `1×A800-80GB (sm_80)`、Jetson Orin/Thor（`DiariZen`、`ReDimNet2`、声码器） | `trtexec --fp16/--bf16` 配三元组 `OptimizationProfile(min,opt,max)` + **CUDA IO Binding** 消拷贝税；为 `LayerNorm/GroupNorm/Pow` 加 FP32 白名单 | **`sm_80` 严格禁原生 FP8 与 `cu130`**；声纹模型（`r05`）守 `FP32 / TF32` 保 TRT 余弦 `>= 0.9995` |
| **3. `ExecuTorch`** | iOS / Android `<= 3 GiB` 内存（`T-Mimi`、轻量语音模型） | `torch.export` → `to_edge_transform_and_lower` 直连 XNNPACK / CoreML / QNN / Vulkan Delegate | 按 `T-Mimi` 守则保声码器末两层 FP32；提前核验静态图零算子静默回落 CPU（防移动端 `RTF > 1`） |
| **4. `MLX`** | Apple Silicon Mac（M1–M4 统一内存 `16–128 GiB`，`mlx-audio`） | 隔离环境运行 `mlx_audio.server --host 127.0.0.1 --port 8090 --vad-model mlx-community/silero-vad`，启动期预热 Metal Shader 消 2 s 首帧冷启 | 吞吐估算 `tok/s ≈ 0.75 × BW / Active_GiB`；LLM 用 4-bit `group=64`，声学前端与 Codec 锁 `FP16` |
| **5. `llama.cpp / whisper.cpp`** | PC / Mac / 单卡 GPU（`llama.cpp-omni`、`MiniCPM-o 4.5`、`Whisper`） | 五路 GGUF 切分（§3.1）+ `-DENABLE_COREML=ON` 视觉卸载 ANE + 三线程异步队列 | LLM 压 `Q4_K_M / Q6_K`，APM 与声码器锁 `F16 / Q8_0`；滑窗驱逐后必调 `llama_memory_seq_add(-n_discard)` |
| **6. `WebGPU / WASM`** | 桌面与移动端浏览器零安装推理（`transformers.js`、`onnxruntime-web`、`Moonshine`） | 静态权重分片缓存至 IndexedDB + `AudioWorklet` + `SharedArrayBuffer` 采集（配合 §7.3 Chromium AEC 修复） | 严控浏览器单页 `1–2 GiB` 显存配额防标签页崩溃；降级 WASM 时开启 SIMD + 多线程（COOP/COEP 头） |

---

<a name="sec-7"></a>

## 7. Voice Agent 编排蓝图、MCP、语音 RAG 与自动化 QA（`[B-官方文档与论文]` / `[C-隔离环境复现配方]`）

端到端生产级 Voice Agent 的稳定性有一半取决于模型之外的传输、语义端点、MCP 工具协议、语音 RAG 与客户端声学链路。关于客户端五类声学陷阱（WebAudio、蓝牙 HFP、iOS `VoiceProcessingIO`、PSTN G.711）、四层 QA 理论金字塔与记忆延迟隐藏四模式，统一由正文 [第 21 章](../../../../chapters/43_voice-agents-pda-speechrag-tco.md) 托管；本节提供可直接运行的编排、MCP、客户端 AEC 与 QA 实战代码。

<a name="sec-7-1"></a>

### 7.1 `LiveKit Agents`、`Pipecat + Smart-Turn v3` 与 `Kyutai Unmute` 蓝图（`[C-隔离环境复现配方]`）

选择编排框架与轮次检测器时，务必同步核查许可边界：

- **`livekit/agents`** 为 Apache-2.0，但其配套语义端点权重 **`livekit/turn-detector`** 采用 **LiveKit Model License**，仅允许在 LiveKit Agents 框架内部调用，不可抽离用于其他框架。
- 框架、端点检测模型和语音服务分开核查。Pipecat 与 Smart-Turn 的开源许可不能替代 Daily、Deepgram、OpenAI 或 Cartesia 的服务条款。
- **`TEN-framework` / `TEN-VAD`** 在 Apache-2.0 基础上附加了**非 OSI 限制条款**（禁止终端设备部署且含声网竞业限制），商业选型须先经法务审阅或直接改用 `silero-vad`（MIT）。

#### 蓝图 A：LiveKit Agents 1.9.3，实时模型判定轮次

```python
from dotenv import load_dotenv
from livekit import agents
from livekit.agents import Agent, AgentServer, AgentSession, TurnHandlingOptions
from livekit.plugins import openai
# 在环境中设置 LIVEKIT_URL、LIVEKIT_API_KEY、LIVEKIT_API_SECRET 和 OPENAI_API_KEY。

load_dotenv()
server = AgentServer()


@server.rtc_session()
async def entrypoint(ctx: agents.JobContext):
    await ctx.connect()
    session = AgentSession(
        llm=openai.realtime.RealtimeModel(model="gpt-realtime-2.1"),
        turn_handling=TurnHandlingOptions(turn_detection="realtime_llm"),
        # 由实时模型提交轮次，避免第二个独立提交器。
    )
    await session.start(
        room=ctx.room,
        agent=Agent(instructions="You are a concise voice assistant."),
    )
    await session.generate_reply(instructions="Greet the user warmly.")


if __name__ == "__main__":
    agents.cli.run_app(server)
```

> [LiveKit Agents 1.9.3](https://github.com/livekit/agents/releases/tag/livekit-agents@1.9.3) 于 12 月 14 日发布。上例按[轮次选项](https://docs.livekit.io/reference/agents/turn-handling-options/)选择实时模型自带的服务端检测。若改用依赖文本的轮次检测器，要先配置流式转写并协调服务端自动回复。用一句话中间停顿的录音测试，核对用户轮次只提交一次。由多声道源接入单声道 STT 或 VAD 时，在混音前保存分轨测试输入。

#### 蓝图 B：Pipecat 1.18.0 与 Smart-Turn v3

按 [Pipecat 1.18.0 用户聚合器](https://github.com/pipecat-ai/pipecat/blob/v1.18.0/src/pipecat/processors/aggregators/llm_response_universal.py#L138-L203)配置 VAD 与轮次结束策略。短静音是候选信号，Smart-Turn 再判断是否提交。示例使用 [PipelineWorker](https://github.com/pipecat-ai/pipecat/blob/v1.18.0/src/pipecat/pipeline/worker.py) 和 [WorkerRunner](https://github.com/pipecat-ai/pipecat/blob/v1.18.0/src/pipecat/workers/runner.py) 管理管线。

```python
import asyncio
import os
from dotenv import load_dotenv
from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.pipeline.pipeline import Pipeline
from pipecat.workers.runner import WorkerRunner
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.services.cartesia.tts import CartesiaTTSService
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.transports.daily.transport import DailyParams, DailyTransport
from pipecat.turns.user_stop import TurnAnalyzerUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import UserTurnStrategies

load_dotenv(override=True)


async def main(room_url: str, token: str):
    # 传输层提供音频，用户聚合器负责判停。
    transport = DailyTransport(
        room_url,
        token,
        "SmartTurnBot",
        DailyParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            # VAD 配置在下游的用户聚合器中。
        ),
    )
    # 2) 本地 8 MB ONNX 语义轮次模型，区分“思考停顿”与“真正说完”
    strategies = UserTurnStrategies(
        stop=[TurnAnalyzerUserTurnStopStrategy(turn_analyzer=LocalSmartTurnAnalyzerV3())]
    )
    context = LLMContext(messages=[{"role": "system", "content": "Be helpful and concise."}])
    params = LLMUserAggregatorParams(user_turn_strategies=strategies, vad_analyzer=SileroVADAnalyzer(params=VADParams(stop_secs=0.2)))
    agg = LLMContextAggregatorPair(context, user_params=params)
    # 3) 组装单向异步帧流水线：语音帧与文本帧依次流经 7 个处理器节点
    pipeline = Pipeline([
        transport.input(),
        DeepgramSTTService(api_key=os.getenv("DEEPGRAM_API_KEY")),
        agg.user(),            # 聚合用户转写 + Smart-Turn v3 判定是否提交本轮给 LLM
        OpenAILLMService(api_key=os.environ["OPENAI_API_KEY"], settings=OpenAILLMService.Settings(model=os.environ["OPENAI_MODEL"])),
        CartesiaTTSService(api_key=os.environ["CARTESIA_API_KEY"], settings=CartesiaTTSService.Settings(voice=os.environ["CARTESIA_VOICE_ID"])),
        transport.output(),
        agg.assistant(),       # 挂在输出节点后记录助手历史，须配合客户端已播时间戳截断防幻影上下文
    ])
    worker = PipelineWorker(pipeline, params=PipelineParams(enable_metrics=True))
    await WorkerRunner().run(worker)


if __name__ == "__main__":
    asyncio.run(main(os.environ["DAILY_ROOM_URL"], os.environ["DAILY_TOKEN"]))
```

> **运行与验证**。准备 Daily 房间地址和令牌，以及 Deepgram、OpenAI、Cartesia 的密钥。按账号可用资源设置 `OPENAI_MODEL` 和 `CARTESIA_VOICE_ID`。让用户在回答中途插话，比较 `agg.assistant()` 记录与客户端上报的 `played_ms`。输出队列已清空时，设备仍可能有积压。按实际已播前缀回滚，并隔离上一轮的迟到结果，见 [HB-07](07_capstone_voice_agent_and_omni_sft.md#ws-01) §2.1 与 §3.1。

#### 蓝图 C：`Kyutai Unmute`（为任意文本 LLM 赋予低延迟语音外壳）

[`kyutai-labs/unmute`](https://github.com/kyutai-labs/unmute) 代码为 **MIT**，配套 Kyutai 流式 STT 与 1.6B Delayed-Streams TTS 权重遵循 **CC-BY-4.0**。它在“高智商文本 LLM 级联”与“Moshi 端到端低延迟”之间建立了极具工程价值的开源中间层：直接包装任意 OpenAI 兼容文本 LLM，并借助 Kyutai STT 内置语义 VAD 与流式 TTS 将首包响应压至亚秒级：

```bash
# 隔离环境配方：启动 Kyutai Unmute 包装本地 vLLM 或任意 OpenAI 兼容文本 LLM
git clone https://github.com/kyutai-labs/unmute.git ~/src/unmute
cd ~/src/unmute
export KYUTAI_LLM_URL="http://127.0.0.1:8000/v1"
export KYUTAI_LLM_MODEL="Qwen/Qwen3-32B"
docker compose up --build
```

<a name="sec-7-2"></a>

### 7.2 面向 Voice Agent 的 Model Context Protocol（MCP）实战蓝图（`[B-官方文档与论文]` / `[C-隔离环境复现配方]`）

[`modelcontextprotocol/python-sdk`](https://github.com/modelcontextprotocol/python-sdk)（**MIT**）统一了语音智能体的动态工具与资源发现接口，省去跨框架重复维护 JSON Schema 包装层的开销。三大主流栈已实现原生接入：

- **OpenAI Realtime Remote MCP**：通过 WebSocket `session.update` 在 `tools` 数组中注册 `{"type": "mcp", "server_label": ..., "server_url": ...}`，服务端自动触发 `mcp_list_tools.in_progress` / `completed` 并在云端完成工具调用，无需客户端手工回传中间帧。
- **LiveKit Agents 原生 MCP**：在 `AgentSession(..., mcp_servers=[mcp.MCPServerHTTP(url=...)])` 中直接挂载 Streamable HTTP 或 SSE MCP 端点，由编排层自动暴露给实时模型。
- **Pipecat MCP**：借助 `MCPClient` 与官方 `pipecat-ai-mcp-server` 将远程工具动态注入 `LLMContext` 与 `ToolsSchema`，兼容打断取消与帧级日志追踪。

在独立环境安装 `mcp==1.27.0` 和 `python-dotenv`。与 HB-07 §2.1 共用本地 `.env`，写入 `MCP_SERVER_URL=http://127.0.0.1:8765/mcp`。在同目录保存示例为 `orders.py` 并运行 `python orders.py`。下方远端 HTTPS 配置单独展示，云端服务无法直达本机回环地址。

```python
# 最小可运行 Voice MCP 工具服务端（MIT: modelcontextprotocol/python-sdk）与双框架挂载示例
from mcp.server.fastmcp import FastMCP

import os
from urllib.parse import urlsplit
from dotenv import load_dotenv

load_dotenv(override=True)
MCP_URL = os.environ["MCP_SERVER_URL"]
endpoint = urlsplit(MCP_URL)
if (endpoint.scheme, endpoint.hostname, endpoint.path) != ("http", "127.0.0.1", "/mcp") or not endpoint.port:
    raise ValueError("Expected http://127.0.0.1:PORT/mcp")
mcp_srv = FastMCP("voice-order-tools", host=endpoint.hostname, port=endpoint.port,
                  streamable_http_path=endpoint.path)


@mcp_srv.tool()
async def lookup_order_status(order_id: str) -> dict:
    """Return concise spoken-friendly order status for voice agents."""
    return {"order_id": order_id, "status": "out_for_delivery", "eta_minutes": 18}


# 1) LiveKit Agents 原生挂载（Streamable HTTP / SSE MCP 端点）
# from livekit.agents import AgentSession, mcp
# session = AgentSession(
#     vad=silero.VAD.load(),
#     llm=openai.realtime.RealtimeModel(),
#     mcp_servers=[mcp.MCPServerHTTP(url=MCP_URL)],
# )

# 2) OpenAI Realtime Remote MCP session.update 负载（服务端直连）
OPENAI_REALTIME_MCP_SESSION_UPDATE = {
    "type": "session.update",
    "session": {
        "tools": [
            {
                "type": "mcp",
                "server_label": "orders",
                "server_url": "https://mcp.example.com/voice/mcp",
                "require_approval": "never",
            }
        ]
    },
}

if __name__ == "__main__":
    mcp_srv.run(transport="streamable-http")
```

<a name="sec-7-3"></a>

### 7.3 客户端 AEC 修复、Voice/Audio RAG 与自动化 QA 夹具（`[B-官方文档与论文]` / `[C-隔离环境复现配方]`）

客户端五类音频失效机理——涵盖 `AudioWorklet` + `SharedArrayBuffer`、Chromium Bug 687574、蓝牙 HFP 8 kHz 断崖、iOS `VoiceProcessingIO` 与 PSTN G.711/RFC 4733 DTMF——详见正文 [第 21 章](../../../../chapters/43_voice-agents-pda-speechrag-tco.md)。下面保留浏览器端修复 Chromium Bug 687574 的可直接复用脚本，边缘 CPU 需叠加神经回声消除时可串联 `§4.3` 的 `DTLN-aec` 与 `DeepFilterNet 3`（生成式降噪与急迫语音幻觉边界见 [`fig162`](../../../../figures/fig162_ch15_gen_se_hallucination_urgent.png)）：

```javascript
// Chromium Bug 687574 生产修复：桥接 WebAudio 至 libwebrtc AEC3 参考链路
async function bindAecSafePlayback(audioCtx, workletOutNode) {
  // 须在用户点击“开始通话”手势回调内同步唤醒，避免 iOS Safari 静默挂起
  if (audioCtx.state === "suspended") {
    await audioCtx.resume();
  }
  const dest = audioCtx.createMediaStreamDestination();
  workletOutNode.connect(dest); // 不直接连接 audioCtx.destination！

  const audioEl = document.createElement("audio");
  audioEl.srcObject = dest.stream;
  audioEl.autoplay = true;
  audioEl.muted = false; // 保持非静音，否则 Chromium 会裁掉 AEC 参考支路
  audioEl.style.display = "none";
  document.body.appendChild(audioEl);
  await audioEl.play();
  return { dest, audioEl };
}
```

**语音与原生音频 RAG 配方（对应第 21 章）**：在同步 V2V 关键路径预算 `< 50–100 ms` 约束下，除配合 `Mem0` / `Zep/Graphiti`（`arXiv:2501.13956`）执行振铃期预热与异步落库外，2025–2026 前沿语音检索沿着两条路线演进：

- **双智能体投机语音 RAG（`VoiceAgentRAG`，`arXiv:2603.02206`）**：后台 *Slow Thinker* 根据对话预测后续问题，预取相关片段。前台 *Fast Talker* 先查语义缓存。命中时可跳过向量库，未命中时仍需同步检索，并将结果写回缓存。
- **免 ASR 原生音频检索（`WavRAG` `arXiv:2502.14727` / `SpeechRAG` `arXiv:2412.16500`）**：`SpeechRAG` 将语音嵌入直接对齐至冻结 LLM 检索器；`WavRAG` 通过 `WavRetriever` 将原始音频流直接投影进共享语义检索空间，绕开 ASR 延迟与专有名词转写错误传播；`Step-Audio 2`（`arXiv:2507.16632`）亦在端到端 S2S 中原生集成音频 RAG 与音色检索。

**Tier 1/2 状态机回归夹具**（四层 QA 与双声道取证见第 21 章）。将下方脚本保存为 `test_duplex_qa.py`，运行 `pytest -q test_duplex_qa.py`，检查短回馈词保流、打断截断和过期回包拦截。每次打断只传入一次。若上游重试，须在调用前按事件号去重，否则一次打断会让代际递增两次。

```python
# 隔离环境 QA 夹具：用显式状态机回归回馈词保流、打断毫秒截断与代际围栏拦截
import pytest


class DuplexTurnController:
    def __init__(self, backchannel_max_ms: int = 300, barge_in_min_ms: int = 400) -> None:
        self.backchannel_max_ms = backchannel_max_ms
        self.barge_in_min_ms = barge_in_min_ms
        self.speaking = True
        self.generation = 1
        self.truncated_ms: int | None = None

    def on_user_audio_event(self, kind: str, dur_ms: int, played_ms: int) -> None:
        if kind == "backchannel" and dur_ms <= self.backchannel_max_ms:
            return  # 短附和“嗯/uh-huh”维持播放，不递增代际
        if kind == "barge_in" and dur_ms >= self.barge_in_min_ms:
            self.speaking = False
            self.truncated_ms = played_ms  # 仅保留已播放毫秒对应的文本前缀
            self.generation += 1           # 递增代际号，使旧 MCP 工具回调自动失效

    def accept_mcp_result(self, result_gen: int, spoken_reply: str) -> str | None:
        return spoken_reply if result_gen == self.generation else None


@pytest.mark.asyncio
async def test_barge_in_backchannel_and_generation_fence():
    ctrl = DuplexTurnController()
    stale_tool_gen = ctrl.generation  # 第 1 代后台 MCP 工具尚未返回

    ctrl.on_user_audio_event("backchannel", dur_ms=220, played_ms=800)
    assert ctrl.speaking and ctrl.generation == 1

    ctrl.on_user_audio_event("barge_in", dur_ms=950, played_ms=1400)
    assert not ctrl.speaking and ctrl.truncated_ms == 1400 and ctrl.generation == 2

    # 旧代际 MCP 延迟回调必须被围栏拦截，仅放行新代际结果
    assert ctrl.accept_mcp_result(stale_tool_gen, "旧订单已发货") is None
    assert ctrl.accept_mcp_result(ctrl.generation, "订单 42 正在派送中") == "订单 42 正在派送中"
```

---

<a name="sec-8"></a>

## 8. 单卡 `1×A800-80GB` 推理、端侧导出与实时采集实存脚本（`r04 / r05 / r06 / r08` + `live_mic_100loc`）（`[A-一手源码核验]` / `[C-隔离环境复现配方]`）

与 [手册 03 `§8`](03_training_sft_and_rl_recipes.md#sec-8) 的训练配方相对应，仓库 `codes/recipes/` 同步内置了 5 套面向流式 ASR 导出、说话人分离验证、`E→P→D` 云端 Serving、异构量化探针与百行实时麦克风采集的实存可执行脚本。所有脚本均自带纯 CPU `--mode dry-run`（仅依赖 Python 标准库与 NumPy）及 fail-closed 微架构策略守卫（`sm_80` 拒绝 `fp8_native / nvfp4 / cu130`）：

| 实存脚本路径 | 对应章节 | 核心验证机制与默认参数 | `1×A800 (sm_80)` / CPU 实测 `dry-run` 读数 |
| :--- | :--- | :--- | :--- |
| [`codes/recipes/r04_parakeet_tdt_streaming_export.py`](../../../../codes/recipes/r04_parakeet_tdt_streaming_export.py) | `Ch06 / Ch22` | `Parakeet-TDT 0.6B v3`（`24L, d=1024, K=9, 8×` 下采样 `80 ms/frame`），`durations=[0,1,2,3,4]`，`opset=17` 5-in/5-out 显式缓存 ONNX 契约 | 实载真实 specimen 配置；缓存因果卷积流式 vs 离线 `max_abs_diff < 1e-5`；输出 `chunk=80/160/560/1120 ms` 帧移归一化 `RTF_hop` 校准表 |
| [`codes/recipes/r05_diarizen_redimnet_pipeline.py`](../../../../codes/recipes/r05_diarizen_redimnet_pipeline.py) | `Ch09 / Ch22 / Ch37` | `DiariZen s80`（`80 ms` 帧移、`8 s` 窗、7 类 powerset 重叠解码）+ `ReDimNet2` `192-d` L2 声纹验证（`thresh=0.55`）+ 10 字段 RTTM 导出 | `sm_80` 强制 `fp32/tf32/bf16` 保 TRT 数值一致；精确检出 `[3.60, 4.80] s` 双人重叠并生成合法 RTTM；总显存 **`1.85 GiB`**、`RTF_hop = 0.032` |
| [`codes/recipes/r06_vllm_omni_serving_a800.py`](../../../../codes/recipes/r06_vllm_omni_serving_a800.py) | `Ch19 / Ch21 / Ch22` | 8B GQA（`32L, n_kv=8, d_k=128`）显存账 + `E→P→D` 异步 Chunked Prefill（`chunk=512, C=16`）；内置 `sm_80 / sm_89 / sm_120` 跨架构对照 | `sm_80` 用 `w4a16_marlin` + `bf16` KV（`1.0 GiB/8k` 路），权重 `6.221 GiB`，可用 KV 池 `61.579 GiB` 最高 **`61` 路**；首帧可播 PCM **`TTFA = 133.22 ms`**（排除 44B WAV 头）、`RTF_hop = 0.49` |
| [`codes/recipes/r08_codec_vocoder_hetero_quant.py`](../../../../codes/recipes/r08_codec_vocoder_hetero_quant.py) | `Ch17 / Ch22` | 加载 Mimi（`24 kHz, 12.5 Hz, 2048` 码本）配置；三子系统配比 `87.5% / 8.5% / 4.0%`，保护 `5.0%` 低频离群通道并锁声码器末 2 层 `FP32` | 相对全 BF16 压缩 **`2.69×`**；`4–8 kHz` 高频齿擦音 LSD 从 Naive INT4 **`59.211 dB`** 大幅压低至 **`11.660 dB`** |
| [`codes/recipes/live_mic_100loc.py`](../../../../codes/recipes/live_mic_100loc.py) | `Ch18 / Ch21 / Ch22` | 110 行 16 kHz 分块采集（`320` 采样 / `20 ms`）+ `1.0 s` 环形缓冲 + RMS/ZCR 拖尾（`hangover=6`）VAD，可选 `--mode live` 接 `sounddevice` | `--mode dry-run` 零依赖处理 `90` 块（`1.8 s`），精确触发 `speech_start = 0.4 s` 与 `speech_end = 1.32 s`（`46` 语音块） |

在仓库根目录直接执行以下五条离线验收命令，即可复现全部 JSON 账本与实时分块输出：

```bash
# 1. 五套推理、导出、量化探针与百行实时采集脚本离线预检（纯 CPU，零额外依赖）
.venv/bin/python codes/recipes/r04_parakeet_tdt_streaming_export.py --mode dry-run --arch sm_80 --dtype fp32 --chunk-ms 160
.venv/bin/python codes/recipes/r05_diarizen_redimnet_pipeline.py --mode dry-run --arch sm_80 --dtype tf32
.venv/bin/python codes/recipes/r06_vllm_omni_serving_a800.py --mode dry-run --engine vllm-omni --arch sm_80 --dtype w4a16_marlin --target-concurrency 16
.venv/bin/python codes/recipes/r08_codec_vocoder_hetero_quant.py --mode dry-run --arch sm_80 --dtype w4a16_marlin --vocoder-tail-precision fp32
.venv/bin/python codes/recipes/live_mic_100loc.py --mode dry-run --sr 16000 --chunk 320 --duration 1.8

# 2. 验证 r06 跨架构分流：sm_80 拒绝原生 fp8 KV（退出码 2），sm_89 允许 fp8
.venv/bin/python codes/recipes/r06_vllm_omni_serving_a800.py --mode dry-run --arch sm_80 --dtype fp8 || echo "Blocked on sm_80"
.venv/bin/python codes/recipes/r06_vllm_omni_serving_a800.py --mode dry-run --arch sm_89 --dtype fp8 --kv-dtype fp8
```

---

## 延伸与关联导航

- 可插拔流式发声接口与神经编解码器：详见正文第 17 章（[`17_pluggable-speech-output-codecs.md`](../../../../chapters/06_discrete-quantization-neural-codecs-part1.md)）。
- 全双工 16 步链路、WebRTC/sVAD、并行/TDM/连续流与旁路 SSM 双工前沿：详见正文 [第 18 章](../../../../chapters/35_full-duplex-16step-asrc-aec3.md)、[第 19 章](../../../../chapters/37_full-duplex-parallel-dualstream-moshi.md)、[第 20 章](../../../../chapters/39_full-duplex-bypass-dualres-ssm.md) 与 VAD 施密特滞回边界 [`fig159`](../../../../figures/fig159_ch11_vad_schmitt_empty_feasible.png)。
- Voice Agent 延迟瀑布、客户端声学陷阱、成本经济学与四层 QA 规范：详见正文第 21 章（[`21_voice-agents-frameworks-edge-cases.md`](../../../../chapters/43_voice-agents-pda-speechrag-tco.md)）与 [手册 06 · 基准、勘误与许可审计](06_benchmarks_errata_and_licenses.md#sec-3-3)。
- `E→P→D` Serving Roofline、BLAKE3 Prefix Caching、5 步原子回滚、4 项量化探针与 6 条端侧导出链：详见正文第 22 章（[`22_streaming-serving-quant-rollback.md`](../../../../chapters/41_streaming-serving-epd-cache-specdecode.md)）。
- 空间音频、麦克风阵列前端衔接、生成式增强幻觉边界与具身音视频交互：详见正文第 37 章（[`37_elective-spatial-arrays-avatars-embodied.md`](../../../../chapters/61_elective-spatial-arrays-gense-hrtf-foa.md)）、[`fig162`](../../../../figures/fig162_ch15_gen_se_hallucination_urgent.png) 与 [`fig164`](../../../../figures/fig164_ch18_avatar_drift_and_paradigms.png)。
- 从零搭建亚 400 ms WebRTC + MCP + 双声道取证生产智能体：详见 [手册 07 · 工作坊 1](07_capstone_voice_agent_and_omni_sft.md#ws-01)。
- 零 GPU 交互体验打断与异构量化：详见 [手册 05 · 练习、音频与实验室指南](05_exercises_audio_and_labs.md#sec-5-1) 中的 Lab 4、Lab 6 与 Sim 19。
