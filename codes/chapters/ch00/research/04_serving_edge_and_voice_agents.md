# 手册 04 · 流式 Serving、端侧引擎与 Voice Agent 源码剖析（HB-04）

🌐 **简体中文** ｜ [English](../research_en/04_serving_edge_and_voice_agents.md)

> **手册定位**：本手册对应正文第 9、10、12 章，涵盖三套本地源码逐行核验系统（`MiniCPM-o 4.5`、`llama.cpp-omni`、`Gander`），以及云端多阶段 Serving 引擎（`vLLM-Omni`、`SGLang-Omni`、`VoxServe`、`TRT-LLM + Triton`）、端侧推理栈、WebRTC Voice Agent 蓝图、客户端音频陷阱与四层自动化 QA 体系。
> **证据徽章**：本页按 [`README.md`](README.md) 约定标注 **`[A-一手源码核验]`**、**`[B-官方文档与论文]`** 与 **`[C-隔离环境复现配方]`**；全部上游仓库与许可边界与 [`SOURCES.lock.json`](../SOURCES.lock.json) 同步。

---

## 1. 隔离环境约定与推理栈选型地图（`[C-隔离环境复现配方]`）

仓库根目录的 `.venv` 仅锁定 6 个零 GPU 基础包。复现本手册的 PyTorch/CUDA 云端服务、C++ 端侧编译、Apple Silicon MLX 或 LiveKit/Pipecat 实时语音智能体时，请按运行时类别拆分独立环境：

```bash
# 环境 A：云端多阶段 Omni Serving（vLLM-Omni / SGLang-Omni）
python3 -m venv ~/venvs/omni-serving-cuda
source ~/venvs/omni-serving-cuda/bin/activate
pip install --upgrade pip
pip install "vllm" "vllm-omni" "soundfile"

# 环境 B：实时 WebRTC Voice Agent（LiveKit Agents 或 100% 宽松许可 Pipecat + Smart-Turn v3）
python3 -m venv ~/venvs/omni-voice-agent
source ~/venvs/omni-voice-agent/bin/activate
pip install "livekit-agents[silero,turn-detector,openai]~=1.4" \
            "pipecat-ai[daily,silero,local-smart-turn-v3,deepgram,openai,cartesia]" \
            "pytest" "pytest-asyncio" "python-dotenv"
```

全模态推理与 Voice Agent 跨越从单台笔记本到多机 H100 集群的宽广硬件谱系。以下三节先对三套本地开源旗舰源码做逐行剖析，再系统整理云端高并发引擎、移动端/桌面端运行时与生产级实时智能体工程蓝图。

---

## 2. `MiniCPM-o 4.5`：1 Hz TDM 控制词表与三层服务源码（`[A-一手源码核验]`）

本节直接核验本地 `MiniCPM-o` 基础仓与 `MiniCPM-o-Demo-official` 生产仓。`MiniCPM-o 4.5`（9B）整合四大子模块：视觉侧为 27 层 `SigLIP2`（隐藏维 1152，补丁 14，NaViT 最多 9 切片与 64 查询 Resampler），听觉侧为 `Whisper-medium`（80 维梅尔，池化步幅 5，1.0 s 分片），语言主干为 `Qwen3-8B`，发声侧为 20 层 768 维 TTS 语言模型与 CosyVoice2-0.5B Token2Wav。

### 2.1 `added_tokens.json` 1 Hz TDM 控制词元全表（`[A-一手源码核验]`）

核验 `MiniCPMO45/added_tokens.json` 可见，模型并未依赖外置状态机硬编码全双工逻辑，而是直接在 Qwen3 词表尾部扩展了一组精确编号的时分复用（TDM）与副语言控制词元：

| 功能分组 | 核验控制词元与精确 Token ID | 在 1 Hz 全双工循环中的作用 |
| :--- | :--- | :--- |
| **时间切片单元边界** | `<unit>` (`151683`)、`</unit>` (`151684`) | 界定每个 1 秒同步音视频-对话切片的起止，兼作滑窗 KV 淘汰的原子粒度 |
| **思维链边界** | `<think>` (`151667`)、`</think>` (`151668`) | 区分内部推理片段与可发声文本，避免把思考过程送入 TTS 支路 |
| **音频与说话人定界** | `<|audio_start|>` (`151697`)、`<|audio|>` (`151698`)、`<|audio_end|>` (`151699`)<br>`<|spk_bos|>` (`151700`)、`<|spk|>` (`151701`)、`<|spk_eos|>` (`151702`) | 标定连续 Whisper 投影特征与参考音色提示的插入位置 |
| **TTS 支路定界** | `<|tts_bos|>` (`151703`)、`<|tts_eos|>` (`151704`)、`<|tts_pad|>` (`151722`) | 触发与对齐隐藏态到 25 Hz 语音离散码本的流式投影 |
| **全双工轮次原语** | `<|listen|>` (`151705`)、`<|speak|>` (`151706`)、`<|interrupt|>` (`151707`)<br>`<|vad_start|>` (`151708`)、`<|vad_end|>` (`151709`) | 每秒切片起始首步决策：继续静默聆听、开口说话或响应用户打断 |
| **轮次与分块标记** | `<|turn_bos|>` (`151716`)、`<|turn_eos|>` (`151717`)、`<|chunk_eos|>` (`151718`)<br>`<|chunk_bos|>` (`151719`)、`<|chunk_tts_bos|>` (`151720`)、`<|chunk_tts_eos|>` (`151721`) | 对齐多块流式文本生成与逐块 TTS 声学合成时钟 |
| **韵律与音色控制** | `<|emotion_{start,end}|>` (`151710`/`151711`)、`<|speed_{start,end}|>` (`151712`/`151713`)<br>`<|pitch_{start,end}|>` (`151714`/`151715`)、`<|timbre_7|>`～`<|timbre_31|>` (`151723`～`151747`) | 控制情感、语速、基频轮廓与离散音色锚点 |

### 2.2 流式音频编码、1 秒全双工循环与热切换机理（`[A-一手源码核验]`）

逐行审读 `MiniCPMO45/modeling_minicpmo.py`（4,944 行）、`modeling_minicpmo_unified.py` 与 `utils.py`（2,222 行），核心流式机制分为四环：

1. **流式 Whisper KV 缓存与重叠裁切（`modeling_minicpmo.py` L533–L649）**：音频编码器 `self.apm` 维护持久化 `audio_past_key_values`（当累计长度逼近 `apm.embed_positions.weight.shape[0]` 时自动重置），按 `conv2` 步幅 2 换算并裁除前后缀卷积重叠帧（`prefix_extra_frames` / `suffix_extra_frames`），随后经 `MultiModalProjector` 与步幅 5 的一维平均池化 `nn.AvgPool1d(5, stride=5)` 压至低帧率表征。
2. **1 Hz TDM 轮次调度与声学合成（`modeling_minicpmo.py` L3014–L3268）**：每个 1 秒分片依次执行 `duplex_prefill` 与 `duplex_generate`。解码端首先在 `<|listen|>` 与 `<|speak|>` 间采样，支持通过 `listen_prob_scale`、`listen_top_k` 与 `force_listen_count` 调节抢话保守度，并在当前发言未结束前阻止中途误切回聆听；每 1 秒切片最多生成 `max_new_speak_tokens_per_chunk=20` 个文本词元，随即追加 `</unit>` 并调用 `enforce_window` 与 `_realign_rotary_suffix`（L1477）完成滑窗 KV 裁剪和 RoPE 后缀重对齐。
3. **隐态直传 TTS 与防乱码清洗（`utils.py`）**：发声单元的 LLM 顶层隐态经 `_convert_results_to_tts_input` 送入 20 层 TTS 语言模型，每块稳定生成 `25 + 1 = 26` 个语音词元，再由 CosyVoice2-0.5B Token2Wav 缓存流式渲染为 24 kHz 波形。`ChunkPrefillChunkGenerate` 内置 `forbidden_tokens` 屏蔽列表，在解码期直接封禁 Markdown 符号与异常标点，从源头防止 TTS 误读格式字符，并由 `_validate_sampling_probs` 拦截多分类采样中的 `NaN` 或负概率异常。
4. **单卡四模式热切换与投机快照（`modeling_minicpmo_unified.py`）**：统一入口 `MiniCPMO` 组合 `DuplexCapability`，在单张 GPU（约 21.5 GiB 显存；A100 编译后约 `0.5 s/unit`）上实现单工对话、半双工、全模态全双工与纯音频全双工的 **< 0.1 ms 热切换**。`HalfDuplexView` 额外通过 `save_speculative_snapshot`（L1623）与 `restore_speculative_snapshot`（L1725）实现投机 KV 快照与回滚，高效处理半双工误触发打断。

### 2.3 Gateway / Worker / Backend 三层生产服务拓扑（`[A-一手源码核验]`）

`MiniCPM-o-Demo-official` 将高并发会话路由与重型 GPU 计算彻底分层：

```text
[Browser WebRTC/WS] ──► [gateway.py (1,574L, 无状态 FastAPI/WSS 路由)]
                            ├─ LRU KV-Cache 会话亲和调度 (worker_pool.py)
                            ├─ FIFO 等待队列上限 1000 + EMA 等待时间预估
                            └─ 参考音色登记与会话录制 (ref_audio_registry / session_recording)
                                          │
                                          ▼
                        [worker.py + runtime/{session,events,protocol}.py]
                            ├─ 路径 A：py_backend/server.py (UnifiedProcessor + SileroVAD)
                            └─ 路径 B：C++ llama-omni-server (零 Python GIL 端侧/高密度后端)
```

---

## 3. `llama.cpp-omni`：15k 行 C++ 端侧全模态运行时剖析（`[A-一手源码核验]`）

本地 `llama.cpp-omni/tools/omni/` 将完整的 MiniCPM-o 4.5 实时音视频全双工链路重写为约 15,000 行无 Python 依赖的 C++/ggml 引擎，可在配备 16 GiB+ 统一内存的 Apple Silicon 笔记本或单张 RTX 4090 上达成亚秒级端到端交互。

### 3.1 五路 GGUF 权重切分与纯 C++ Token2Wav 管线（`[A-一手源码核验]`）

核验 `tools/omni/convert/run_convert.sh`，模型转换脚本先通过 `surgery.py` 把原始 Hugging Face 权重拆解为 `vpm/`、`apm/`、`llm/`、`tts/` 四组子目录，随后生成 5 个独立 GGUF 文件，使不同子网络可以独立选择量化精度或卸载至不同硬件加速器：

| GGUF 编号与模块 | 转换脚本与核心源码 | 张量架构与推荐精度 | 运行期职责与细节 |
| :-: | :--- | :--- | :--- |
| **#1 VPM（视觉）** | `convert_vpm.py --minicpmv_version 100045`<br>`vision.h` / `vision.cpp`（87.7 KB） | SigLIP2 ViT + Resampler<br>FP16（支持 CoreML ANE 卸载） | 处理全局缩略图与局部高分切片，输出 64×4096 视觉嵌入 |
| **#2 APM（听觉）** | `convert_apm.py`<br>`audition.h` / `audition.cpp`（88.4 KB） | Whisper-medium + 梅尔滤波器 + 投影器<br>FP16 / Q8_0 | 16 kHz 输入，`n_fft=400, hop=160`，维护流式 Whisper KV 缓存（`audition_whisper_init_kv_cache`） |
| **#3 LLM（主干）** | `convert_hf_to_gguf.py` + `llama-quantize` | Qwen3-8B<br>F16 / **Q8_0** / **Q4_K_M** | 承担多模态理解、全双工决策与语义隐态输出，是显存压缩主战场 |
| **#4 TTS（声学 LM）** | `convert_hf_to_gguf.py --outtype f16` | 20 层 768 维 TTS LM<br>F16（`emb_code` 与 `head_code` 为 6562×768） | 自回归预测 25 Hz 离散声学码本，并带 RAS 重复循环检测 |
| **#5 Projector** | `convert_projector.py` → `projector.gguf` | 2 层 ggml MLP（`4096 → 768 → 768`，ReLU） | 在 `omni.cpp` 中通过 `projector_forward` 将 LLM 隐态映射至 TTS 嵌入空间 |
| **+ Token2Wav** | `tools/omni/token2wav/token2wav-impl.{h,cpp}`<br>（头文件 2,188 行） | 纯 C++/ggml CosyVoice2 因果 CFM DiT + UpsampleConformerV2 + HiFT | 快路径 `init_from_prompt_cache_gguf()` + `feed_window()`：采用 **28 词元滑窗**（**25 主词元 + 3 前瞻**，首窗用 3 个静音码 `4218` 初始化，步长 25）；另提供 `pyt2w/token2wav_service.py` 独立 GPU 管道回退（约占 3.3 GiB 显存） |

### 3.2 三线程异步流式队列、高/低水位滑窗 KV 与 RoPE 平移（`[A-一手源码核验]`）

为避免声码器合成或视觉编码阻塞主干语言模型推理，`tools/omni/omni.h`（L38–L75、L193–L200）构建了三条显式解耦的异步工作线程与同步原语：

- **`llm_thread`（`LLMThreadInfo`）**：消费由音视频编码器产出的 `omni_embeds*` 队列（含二维 `vision_embed` 与 `audio_embed`），在 `llama_mtx` 互斥锁保护下推进预填充与解码，同时把文本增量写入 `text_queue`（配 `std::mutex text_mtx` 与条件变量），并通过原子标志 `break_event`、`ended_with_listen` 与 `llm_generation_done` 响应即时打断。
- **`tts_thread`（`TTSThreadInfo`）**：异步接收 LLM 隐态，经 `projector.gguf` 投射后自回归生成语音码本，同时维护 `tts_all_generated_tokens` 做 RAS 重复抑制，并按每满 **25 个词元**向声码器队列刷新一块 `tts_token_buffer`。
- **`t2w_thread`（`T2WThreadInfo`）**：逐块取出携带 `is_chunk_end`、`is_final` 与 `round_idx` 标记的 `T2WOut*` 数据包，调用因果流匹配与 HiFT 声码器渲染 24 kHz 音频流。

在长时连续通话下，`omni.cpp` 实现了两套精确的 **KV 滑窗淘汰与 RoPE 位置平移**机制，防止上下文溢出或位置编码断裂：

1. **按轮次滑窗（`kv_cache_slide_window`，`omni.cpp` L805–L818）**：调用 `llama_memory_seq_rm(mem, 0, n_keep, delete_end_pos)` 精准删除系统提示之后的旧历史区间 `[n_keep, delete_end_pos)`，随即执行 **`llama_memory_seq_add(mem, 0, delete_end_pos, n_past, -n_discard)`** 将存活后缀的 RoPE 位置统一左移 `-n_discard`，并同步更新 `n_past -= n_discard`。
2. **全双工单元粒度迟滞滑窗（`omni.cpp` L3222–L3385）**：由 `SlidingWindowConfig`、`UnitEntry` 与 `sliding_window_enforce` 共同实现，采用 **高水位 4,000 词元 / 低水位 3,500 词元** 的双阈值迟滞设计（避免每新增 1 个单元就频繁搬移内存），严格保留 `system_preserve_length` 长度的系统提示，按最早非系统 `UnitEntry` 整块调用 `llama_memory_seq_rm(mem, 0, preserve, preserve + length)` 驱逐，累加 `position_offset += length` 校正后续 RoPE 位置，并在驱逐后运行一致性核验。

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

## 4. `Gander`：小脑-大脑分离式全双工 Voice Agent 源码（`[A-一手源码核验]`）

常规端到端语音模型若直接承担复杂代码检索、网页操作或多步外部 API 编排，长耗时工具调用会迅速卡死实时听觉循环；反之，纯级联架构又缺乏原生看听打断直觉。本地核验的 **`Gander`**（`arXiv:2609.08977`）给出了开源社区最清晰的 **Cerebellum–Cerebrum（小脑-大脑）双系统分离式**工程实现，全仓由 `minicpm_ft/mcpmft/`（流式小脑）与 `gander_runtime/gander_runtime/`（26 模块编排运行时）两大子系统组成。

### 4.1 1 秒因果小脑与解耦 Thinker–Talker（`[A-一手源码核验]`）

`minicpm_ft/mcpmft/` 基于 `MiniCPM-o 4.5` 构建，把实时音视频感知与对话控制展平为严格 1 秒因果单元：

```text
[1s Video Frame] + [1s Audio Chunk] + [Optional Active Task Context]
        ──► [Control-First Token: listen | speak | interrupt | tool]
        ──► [Spoken Text (8 tok/s) OR Structured 3-Primitive Tool Call]
```

- **控制优先解码（Control-First Decoding）**：先在 `listen`、`speak`、`interrupt`、`tool` 四类原语上做出“是否行动”的决策，再生成具体文本或工具指令，显著降低边听边说时的状态混淆。
- **两阶段解耦部署（`detached_talker.py`、`freeze.py` 与 `s3_target.py`）**：Stage 1 仅训练 LLM 与音频投影器（冻结视觉、Resampler 与 TTS），对交互控制词元施加 **1.5× 交叉熵加权**，每秒输出 **8 个文本词元**；Stage 2 冻结 Thinker，单独训练 TTS 投影器与解码器输出 **50 个 S3 语音词元/秒**（严格 **8:50 对齐**），再由因果流匹配 Token2Wav 合成。生产推荐 **3 卡隔离部署**——GPU 0 跑 Thinker、GPU 1 跑解耦 Talker、GPU 2 跑受管 `faster-whisper-large-v3` ASR——确保视觉听觉感知永不被语音合成阻塞。
- **无外置记忆模型的任务板上下文（`context_slate`）**：小脑保留最多 **128 个历史单元**与 **1,500 个前序上下文词元**（训练过滤上限 16,384 词元且不截断），默认运行在 `context_slate` 模式，将当前活跃后台任务摘要直接维护在实时上下文板中，无需额外调用外部记忆 LM。

### 4.2 三原语前脑契约、`TaskLedger` 代际围栏与 Stdio MCP 工具（`[A-一手源码核验]`）

`gander_runtime/gander_runtime/` 共 26 个 Python 模块，将复杂的后台长任务异步调度浓缩为极其稳健的工程契约：

| 源码模块 | 核验规模与核心类/函数 | 解决的 Voice Agent 核心痛点 |
| :--- | :--- | :--- |
| `lean_realtime.py`<br>`lean_control.py` | 极简三原语前脑接口：<br>`task_start`、`task_send`、`task_resolve` | 小脑只需发出三类结构化动作：`task_start` 发起新后台任务；`task_send` 支持 `mode=main`（中途改向主执行流）或 `mode=fork`（只读旁路追问）；`task_resolve` 用于取消任务或审批高风险权限，由确定性解析器绑定至 `ActiveTask` 任务板 |
| `supervision.py`<br>`gateway.py` | `TaskLedger`（2,117 行）<br>运行时网关（4,932 行）<br>`InteractionBroker` | 将对象严格分层为 `Projects / Tasks / Runs / Worker Events / Deliveries`。核心机制为**执行代际围栏（Execution-Generation Fencing）**：当用户在后台任务运行途中打断改向时，账本立即递增代际号，自动拦截并丢弃旧代际迟到的异步回调结果，彻底根除“双工竞态脏播报” |
| `coordination.py`<br>`codex_coordinator.py` | 策略协调层（1,491 行 + 1,065 行） | 可选启用协调器模式，通过 `NotifyPolicy`、`AskPolicy`、`AuthorityPolicy`、`DeliveryPolicy` 四套策略控制何时主动口头播报进度、何时请求用户澄清授权 |
| `asr_process.py`<br>`media_timeline.py`<br>`screen.py` | `AudioCaptureTimeline`<br>`LatestScreenFrameBuffer`<br>`ScreenFrameRateGate` | **双轨可信绑定**：小脑直接听原始波形感知停顿与打断，受管 `faster-whisper-large-v3` 则为后台大脑生成高准确度可信文本指令，并将摄像头/屏幕最新帧按统一时间戳对齐到对应语音轮次 |
| `providers/codex.py`<br>`worker_tool_router.py`<br>`worker_tools_mcp.py` | 可插拔后台大脑 + 无依赖 Stdio MCP 工具服务 | 后台大脑（如 `codex app-server --stdio`）通过鉴权路由反向调用 3 个与厂商解耦的拉取式工具：`context_fetch`（按需拉取历史轮次/工件/视频帧）、`memory_search`（检索跨会话记忆）与 `share`（将已核验的阶段性里程碑推送回实时口语播报） |

在 `Gander` 仓库 `README.md`（L179–L185）核验的基准成绩中，该架构在 **Full-Duplex-Bench v3** 上取得 **100%** 恰当轮次接管、仅 **8.0%** 过早打断、**0.759** 工具选择 F1、**0.503** 参数准确率与 **0.400** 严格 Pass@1；同时在全模态理解基准 **Daily-Omni** 达 **78.53%**、**WorldSense** 达 **49.62%**、VoiceBench AlpacaEval 达 **3.96/5**。

---

## 5. 云端高并发 Serving 引擎与异构量化守则（`[B-官方文档与论文]` / `[C-隔离环境复现配方]`）

多模态全双工或流式 TTS 的在线服务面临典型的**算力画像错配**：Thinker 解码受限于 HBM 显存带宽，而音频编码器与流匹配/卷积声码器属于密集计算型算子。将二者朴素混排会互相饿死并诱发严重的尾延迟尖峰。

### 5.1 四大生产级 Serving 引擎横向对比与启动配方（`[B-官方文档与论文]`）

| 引擎与官方仓库 | 核心架构创新 | 核验性能实测（`2026-12` 快照） | 典型适用场景 |
| :--- | :--- | :--- | :--- |
| **[vllm-project/vllm-omni](https://github.com/vllm-project/vllm-omni)** | 解耦多阶段流水线（`OmniRouter` + `OmniConnector` 异步张量面）、独立弹性池、PagedAttention 与前缀缓存、分阶段 CUDA Graph | **Qwen3-Omni（A100, C=1）**：TTFA 从 HF 426 s 降至 **1,164 ms**，RTF **0.21**（C=10 仍维持 **0.74**）；**Qwen3-TTS（H100/H200, C=1）**：TTFA **64 ms**，RTF **0.16** | 大规模开源全模态与 TTS 统一云端部署，原生兼容 OpenAI 接口 |
| **[sgl-project/sglang-omni](https://github.com/sgl-project/sglang-omni)** | 控制面与数据中继面分离（SHM/NCCL/NIXL/Mooncake IPC）、RadixAttention 跨轮前缀复用、原生 WebSocket `/v1/realtime` 打断支持 | CUDA-Graph 流式 CFM Talker 达 **RTF 0.0513**（19.65× 实时）；Qwen3-Omni 2 卡 2 s p99 SLO 下支持 `B=16` | 多轮长上下文音视频对话与需要深度定制前缀缓存的高吞吐服务 |
| **[vox-serve/vox-serve](https://github.com/vox-serve/vox-serve)**<br>`arXiv:2602.00269` | **单卡 GPU SM 空间三分**（100/32 SM 切分）+ **三紧迫度异步泳道**（LM 泳道、后台 Codec 泳道、全 GPU 紧急泳道优先保障首包与临近播放截止块） | **1×H100 跑 Qwen3-TTS-1.7B（200 ms TTFA SLO，0 播放卡顿）**：扛 **48 req/s (90% SLO)** / **44 req/s (99% SLO)**，较 SGLang-Omni（32 / 12 req/s）高 **1.5×～3.67×** | 单卡/中小集群高密度流式 SpeechLM 与超低首包 SLO 保障 |
| **[NVIDIA/TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM) + Triton** | C++/CUDA 编译期算子融合 + Triton **Decoupled gRPC** 与 Business Logic Scripting（BLS）零拷贝 GPU 交接 | **Whisper-v3-turbo**：单块 4 s 音频 ~96 ms，8×H100 MIG 达 **~2,400× RTFx**；**CosyVoice 2（L20/4090）**：启用 `use_spk2info_cache` 首包 P50 **~185 ms**（C=1），RTF **0.114** | 极致延迟敏感的企业级固定模型（ASR/TTS）私有化部署 |

```bash
# 隔离环境配方：vLLM-Omni 双卡解耦部署 Qwen3-Omni-30B-A3B（Stage 0 Thinker + Stage 1 Talker）
CUDA_VISIBLE_DEVICES=0 vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct \
  --omni --port 8091 --stage-id 0 \
  --omni-master-address 127.0.0.1 --omni-master-port 26000 &

CUDA_VISIBLE_DEVICES=1 vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct \
  --omni --stage-id 1 --headless \
  --omni-master-address 127.0.0.1 --omni-master-port 26000
```

### 5.2 三子系统异构量化工程守则（`[B-官方文档与论文]`）

正文第 12 章与 2026 年多项实证研究揭示了语音/全模态模型在量化上的剧烈非均匀性，对全部子模块一刀切压至 INT4 会直接摧毁声学与副语言能力：

1. **LLM 主干（Thinker）——警惕“词义盲点”**：`FP8` 与 `INT8` 通常无损；`AWQ/GPTQ INT4` 或 `Q4_K_M` 可大幅节省显存，但 `arXiv:2609.26823` 在 `Qwen2-Audio` 上证实，6-bit 量化时 FLEURS 翻译指标反升 +2.36 chrF，而 RAVDESS 声学情感识别已显著跌 **-3.91 pp**（$p=0.0148$），降至 4-bit 则全面暴跌 **约 -10 pp**。因此仅靠 WER/BLEU 验收量化模型会漏检副语言崩塌。
2. **音频编码器（Conformer / Whisper / AuT）——守住 W4A8 / INT8 底线**：`arXiv:2203.15952` 证实 `Conformer-L` 在 `W4A8` 下 `test-other` WER 保持 `4.6%` 零损失，但 `W4A4` 会使其飙升至 `8.2%`（`+3.6 pp`）；`arXiv:2511.08093` 亦表明 Whisper-small 优先选动态 INT8 PTQ，避免静态量化在 LayerNorm/Softmax 处产生剧烈失真。
3. **编解码器解码端与声码器——保持末层高精度**：Meta **`T-Mimi`**（`arXiv:2601.20094`，ICASSP 2026）在 12 层 Transformer Mimi 解码器上系统消融证实：全层 4-bit QAT 令 PESQ 从 `3.21` 骤降至 `2.32`（`-0.89`）；而将前 10 层量化为 8-bit、**把贴近波形输出的末两层 $T_{11\text{–}12}$ 与线性头 $L$ 保留在 FP32**，既可将体积压缩 58%（163.2 MB → 68.7 MB），又维持收敛 PESQ **3.16**，且在 Samsung Galaxy S22 手机 CPU 上解码 80 ms 音频块仅耗时 **4.4 ms**（较 CNN-Mimi 的 42.1 ms 快 **9.6×**，RTF **0.055**）。

---

## 6. 端侧与移动端全模态/语音运行时速查（`[B-官方文档与论文]` / `[C-隔离环境复现配方]`）

当业务受限于零云端延迟、离线隐私或硬件成本时，端侧运行时需按目标芯片精准选型，重点区分 Apple Silicon（Metal/ANE）、Qualcomm Hexagon NPU、手机 CPU 与浏览器 WebGPU 四类执行环境：

| 端侧运行时与仓库 | 底层后端与量化特性 | 核验代表模型与端侧实测表现 | 工程选型与硬件陷阱提示 |
| :--- | :--- | :--- | :--- |
| **[google-ai-edge/LiteRT](https://github.com/google-ai-edge/LiteRT)** | 原 TFLite 演进版（含 `LiteRT-LM`），支持 Android/iOS CPU/GPU/NPU | **Gemma 3n（E2B/E4B）** 与 **Gemma 4（Apache-2.0）**：MatFormer + PLE 嵌入卸载使活跃内存压至 **1.5～3.0 GiB**（USM 音频编码器约 390 MB），旗舰安卓多模态首包 49～350 ms | Gemma 3n 受 Gemma Terms of Use 约束；商用无附加条款优先升级至 **Gemma 4** |
| **[Blaizzy/mlx-audio](https://github.com/Blaizzy/mlx-audio)** | Apple Silicon MLX 统一内存零拷贝，自带 OpenAI `/v1/realtime` 服务 | 原生支持 **Qwen3-TTS-12Hz**、Kokoro、CSM、Dia、Whisper、Parakeet 与 Silero VAD；另配合 `kyutai-labs/moshi` 的 `moshi-mlx`（4-bit）在 M3 Mac 上跑通全双工 | 避免在 Apple Neural Engine 上强跑 INT4（ANE 偏好 FP16/INT8，INT4 易回退 Metal GPU） |
| **[k2-fsa/sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx)** | C++ ONNX Runtime 核 + 12 种语言绑定（含 iOS/Android/RPi/RISC-V） | 覆盖流式 Zipformer（X-ASR）、SenseVoice-Small、Parakeet、Kokoro-82M、Matcha-TTS、Silero VAD 与说话人日志 | 运行时为 Apache-2.0，但须逐一复核每个导出 ONNX 模型权重本身的许可 |
| **[pytorch/executorch](https://github.com/pytorch/executorch)** | `torch.export` 直出 + XNNPACK / CoreML / Qualcomm QNN / Vulkan | 官方提供 Whisper、Gemma 3n、Voxtral、Parakeet 与轻量化 TTS 端侧运行器（BSD-3-Clause） | 在 Qualcomm Hexagon NPU 上，STFT/梅尔前端常缺原生算子，须拆分为 CPU 前端 + NPU 主干 |
| **[alibaba/MNN](https://github.com/alibaba/MNN)** | 超轻量 C++ 移动端推理框架（`MNN-LLM` / `MNN-Chat`） | 原生支持手机端运行 Qwen2.5-Omni、Qwen3-Omni、Qwen2-Audio、CosyVoice 与 TaoAvatar 全栈 | 适合国产安卓/iOS 端到端离线音视频助手深度裁剪 |
| **[huggingface/transformers.js](https://github.com/huggingface/transformers.js)** | ONNX Runtime Web + **WebGPU** 着色器 + IndexedDB 离线缓存 | 浏览器零服务端本地运行 **Kokoro-82M**（24 kHz TTS）、Whisper、Moonshine（27M, ~50 ms TTFT）与 Silero VAD | 首次加载需提示模型缓存体积，并配合 `AudioWorklet` 避免阻塞 UI 主线程 |

```bash
# 隔离环境配方：Apple Silicon 本地运行 Qwen3-TTS-12Hz 与 OpenAI 兼容 Realtime 服务
pip install -U mlx-audio

# 本地 8-bit 流式合成并即时播放（Apache-2.0 权重）
mlx_audio.tts.generate \
  --model mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit \
  --text "Local streaming speech synthesis on Apple Silicon unified memory." \
  --voice Vivian --lang_code English --play

# 启动带 Silero VAD 的本地 /v1/realtime 音频 API 服务
mlx_audio.server --host 127.0.0.1 --port 8000 --vad-model mlx-community/silero-vad --start-ui
```

---

## 7. Voice Agent 生产蓝图、客户端音频陷阱与四层 QA（`[B-官方文档与论文]` / `[C-隔离环境复现配方]`）

端到端生产级 Voice Agent 的稳定性有一半取决于模型之外的实时传输、语义端点、客户端声学链路与回归测试。本节整理三大编排框架代码蓝图、最易诱发故障的浏览器/蓝牙/电话网音频陷阱，以及四层自动化验收金字塔。

### 7.1 `LiveKit Agents` 与 `Pipecat + Smart-Turn v3` 最小生产蓝图（`[C-隔离环境复现配方]`）

选择编排框架与轮次检测器时，务必同步核查许可边界：

- **`livekit/agents`** 为 Apache-2.0，但其配套语义端点权重 **`livekit/turn-detector`** 采用 **LiveKit Model License**，仅允许在 LiveKit Agents 框架内部调用，不可抽离用于其他框架。
- **`pipecat-ai/pipecat`** 与声学-语义一体端点模型 **`pipecat-ai/smart-turn`（v3，约 8 MB ONNX CPU）** 均为纯 **BSD-2-Clause**，搭配 MIT 许可的 **`snakers4/silero-vad`** 可构建 100% 商业无捆绑栈。
- **`TEN-framework` / `TEN-VAD`** 在 Apache-2.0 基础上附加了**非 OSI 限制条款**（禁止终端设备部署且含声网竞业限制），商业选型须先经法务审阅或直接改用 `silero-vad`（MIT）。

#### 蓝图 A：LiveKit Agents v1.4+ 全双工语义轮次检测

```python
from dotenv import load_dotenv
from livekit import agents
from livekit.agents import Agent, AgentServer, AgentSession, TurnHandlingOptions
from livekit.plugins import openai, silero
from livekit.plugins.turn_detector.multilingual import MultilingualModel

load_dotenv()
server = AgentServer()


@server.rtc_session()
async def entrypoint(ctx: agents.JobContext):
    await ctx.connect()
    session = AgentSession(
        vad=silero.VAD.load(),
        llm=openai.realtime.RealtimeModel(),  # 亦可替换为级联 STT + LLM + TTS 插件
        turn_handling=TurnHandlingOptions(turn_detection=MultilingualModel()),
    )
    await session.start(
        room=ctx.room,
        agent=Agent(instructions="You are a concise, natural full-duplex voice assistant."),
    )
    await session.generate_reply(instructions="Greet the user warmly.")


if __name__ == "__main__":
    agents.cli.run_app(agents.WorkerOptions(entrypoint_fnc=entrypoint))
```

#### 蓝图 B：100% 宽松许可（BSD-2-Clause + MIT）Pipecat + Smart-Turn v3

```python
import asyncio
import os
from dotenv import load_dotenv
from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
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
    transport = DailyTransport(
        room_url,
        token,
        "SmartTurnBot",
        DailyParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            vad_analyzer=SileroVADAnalyzer(params=VADParams(stop_secs=0.2)),
        ),
    )
    strategies = UserTurnStrategies(
        stop=[TurnAnalyzerUserTurnStopStrategy(turn_analyzer=LocalSmartTurnAnalyzerV3())]
    )
    context = LLMContext(messages=[{"role": "system", "content": "Be helpful and concise."}])
    agg = LLMContextAggregatorPair(context, user_params=LLMUserAggregatorParams(strategies=strategies))
    pipeline = Pipeline([
        transport.input(),
        DeepgramSTTService(api_key=os.getenv("DEEPGRAM_API_KEY")),
        agg.user(),
        OpenAILLMService(api_key=os.getenv("OPENAI_API_KEY"), model="gpt-4o-mini"),
        CartesiaTTSService(api_key=os.getenv("CARTESIA_API_KEY"), voice_id="79a125e8-cd45-4c13-8a67-188112f4dd22"),
        transport.output(),
        agg.assistant(),
    ])
    task = PipelineTask(pipeline, PipelineParams(allow_interruptions=True, enable_metrics=True))
    await PipelineRunner().run(task)


if __name__ == "__main__":
    asyncio.run(main(os.environ["DAILY_ROOM_URL"], os.environ["DAILY_TOKEN"]))
```

### 7.2 客户端声学陷阱与 Chromium Bug 687574 生产修复（`[B-官方文档与论文]` / `[C-隔离环境复现配方]`）

线上工单中超过半数的“模型自言自语”或“识别漏词”实际源于终端音频栈而非神经网络本身。下表汇总五大高频客户端陷阱及工程对策：

| 客户端环节 | 根因与失效表现 | 生产级工程修复方案 |
| :--- | :--- | :--- |
| **WebAudio 渲染线程** | 废弃的 `ScriptProcessorNode` 运行在 UI 主线程，重绘或 GC 触发爆音；`postMessage` 发送 128 采样块产生移动端抖动 | 一律迁移至 `AudioWorkletProcessor`（48 kHz 下每 128 样本 2.67 ms 零 GC 分配），在网络 Worker 与 Worklet 间通过 `SharedArrayBuffer + Atomics` 建立无锁 SPSC 环形缓冲（需配 COOP/COEP 响应头） |
| **Chromium Bug 687574（回声失控）** | 通过 `AudioWorklet` 直接播放至 `audioContext.destination` 的音频**对 Chromium 内置 `libwebrtc` AEC3 不可见**，即使开启 `echoCancellation: true` 也会引发剧烈自打断循环 | 将 WebAudio 输出接入 `MediaStreamAudioDestinationNode`，再把 `dest.stream` 绑定到一个隐藏但**保持非静音（`muted=false`）**的 `<audio>` 元素；优先直接走原生 WebRTC `RTCPeerConnection` 音轨 |
| **蓝牙 HFP / SCO 音质断崖** | 一旦 App 申请蓝牙麦克风，经典蓝牙立刻撕毁高保真 A2DP 立体声，整副耳机降级为单声道 **HFP 1.5 CVSD（8 kHz, 3.4 kHz 截止）**或 **HFP 1.6 mSBC（16 kHz）**，并叠加 100～200 ms 链路延迟 | 监听设备路由切换事件动态重标定 VAD 底噪；iOS 手持场景可用 `.allowBluetoothA2DP` 保留立体声输出并借用手机内置麦；逐步适配蓝牙 LE Audio（HFP 1.9 LC3-SWB，32 kHz / 20～30 ms） |
| **iOS `VoiceProcessingIO` 闪避两难** | iOS 硬件 AEC 要求 `AVAudioSession` 设为 `.playAndRecord` + `.voiceChat`，会压低音量并可能路由至听筒；切回 `.default` 虽恢复响度但静默关闭硬件 AEC | 显式叠加 `.defaultToSpeaker`；开场前 1.5 s 放低问候语渐变音量等待 AEC 滤波器收敛；iOS Safari 禁麦重开时销毁重建 `MediaStream` 而非反复翻转 `track.enabled` |
| **PSTN G.711 窄带与 DTMF** | 传统电话网 8 kHz G.711（$\mu$-law / A-law）在 **3,400 Hz** 处硬截断，抹除 `/s/ /f/ /θ/` 等 4～8 kHz 擦音能量并损坏情感特征；带内按键音易受蜂窝转码破坏 | 选用 8 kHz 电话专精 ASR 配置并支持 SIP 宽带 G.722/Opus 协商；PIN/卡号/邮编等敏感数字流强制通过 **RFC 4733 带外 RTP telephone-event** 采集，同时隔离 PCI/PII 录音落盘 |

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

### 7.3 四层自动化 QA 金字塔、双声道取证与亚百毫秒记忆（`[B-官方文档与论文]` / `[C-隔离环境复现配方]`）

传统确定性函数单测无法覆盖实时语音智能体的三重非确定性（声学抖动 × LLM 采样 × 播放时长变化）、异步工具竞态以及“幻影上下文”（用户中途打断后，70% 未播放的生成文本若未按已播毫秒数截断就会残留在对话历史中）。生产团队通常按四层金字塔构建自动化 QA：

| 测试层级 | 执行频率与耗时 | 覆盖边界与代表工具 | 核心断言目标 |
| :--- | :--- | :--- | :--- |
| **Tier 1 · 确定性轮次与工具单测** | 每次 PR（< 30 s） | `LiveKit Agents` `AgentSession` + `pytest` / `Vitest`；Pipecat 帧级单测 | 验证工具调用顺序、参数模式、护栏拒答与 LLM 语义裁判 `.judge()` |
| **Tier 2 · 本地零成本音频管线 CI** | PR 合并 / 每夜 | Pipecat Audio Evals + 本地 **Kokoro-82M** TTS 与 **Moonshine/Whisper** STT + 固定 `.wav` 夹具 | 验证真实音频帧流转、异步处理器无死锁（配 `pytest-timeout`）与打断状态机 |
| **Tier 3 · 多轮声学仿真与红队** | 发布前 / 定时 | **Hamming AI**、**Cekura**、**Coval**、**Bespoken** + Linux `tc netem` 丢包/抖动注入 | 拆分验证**回馈词组**（“嗯/对”150～300 ms 不误停）与**真打断组**（> 400 ms 在 200～300 ms 内停播并截断历史），叠加 5～15 dB 噪声、口音与 8 kHz G.711 损伤 |
| **Tier 4 · 生产回放与双声道取证** | 线上持续观测 | **Roark** + OpenTelemetry（导出至 Langfuse / Arize Phoenix）+ **边缘双声道录音** | 将线上 P0/P1 失败通话沉淀为永久回归夹具；LiveKit `lk.*` 与 Pipecat `setup_tracing()` 对齐边缘立体声 **`Ch0=用户上行 / Ch1=智能体下行`**，用离线能量裁判时钟测出真实 V2V 延迟、打断停播耗时与双讲重叠，揭穿服务端日志盲区 |

在跨会话持久化记忆侧，由于语音交互要求端到端 V2V 落在 500～800 ms 以内，记忆检索在同步关键路径上的预算应控制在 **< 50～100 ms（理想 0 ms）**。工程上常将 `Mem0`（区域内 Redis+Qdrant 约 30～80 ms）、`Zep/Graphiti`（`arXiv:2501.13956`，双时态图谱 p95 约 155～162 ms）或 `Letta` 组织为四条低延迟模式：

1. **振铃期预热核心记忆（0 ms 轮次开销）**：在 SIP 振铃或 WebRTC ICE 建链的 500～1,500 ms 窗口内一次性拉取静态画像与未决工单，钉入系统提示词且**整通通话期间保持前缀不变**，避免破坏 OpenAI Realtime 前缀缓存；
2. **部分转写投机预取**：不等端点触发，在流式 STT 吐出前半句假设词时即并行发起向量/图检索，待 EOT 到达时记忆已驻留本地内存；
3. **严格异步抽提落库**：将 `mem0.add()` 或图谱写入全部投递至后台消息队列，永不阻塞当前对话线程；
4. **声纹记忆合规门禁**：启用 `ECAPA-TDNN` / `TitaNet` / `WeSpeaker` 跨会话说话人识别前，须取得可审计的明示书面同意并支持级联硬删除（满足伊利诺伊州 BIPA §15 与欧盟 GDPR 第 9、17 条要求）。

---

## 延伸与关联导航

- 全双工五态机、回馈词与打断动力学推导：详见正文第 9 章（`09_full-duplex-dialogue.md`）。
- Voice Agent 延迟瀑布、成本经济学与自建盈亏平衡点：详见正文第 10 章（`10_voice-agent-engineering.md`）与 [手册 06 · 基准、勘误与许可审计](06_benchmarks_errata_and_licenses.md)。
- 零 GPU 交互体验打断与异构量化：详见 [手册 05 · 练习、音频与实验室指南](05_exercises_audio_and_labs.md) 中的 Lab 4、Lab 6 及 `E09`、`E10`、`E12` 练习组。
