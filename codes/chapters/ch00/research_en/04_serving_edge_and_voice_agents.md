# Handbook 04: Streaming Serving, Edge Engines & Voice Agent Source Analysis (HB-04)

🌐 [简体中文](../research/04_serving_edge_and_voice_agents.md) ｜ **English**

> **Handbook Scope**: Companion to Chapters 9, 10, and 12, providing line-by-line source analyses of three local systems (`MiniCPM-o 4.5`, `llama.cpp-omni`, `Gander`) alongside cloud multi-stage serving engines (`vLLM-Omni`, `SGLang-Omni`, `VoxServe`, `TRT-LLM + Triton`), edge inference stacks, WebRTC Voice Agent blueprints, client audio traps, and a four-tier automated QA pyramid.
> **Evidence Badges**: Tagged per [`README.md`](README.md) with **`[A-Source Verified]`**, **`[B-Official Docs & Paper]`**, and **`[C-Isolated GPU Recipe]`**; all upstream repositories and licenses match [`SOURCES.lock.json`](../SOURCES.lock.json).

---

## 1. Environment Isolation & Inference Stack Map (`[C-Isolated GPU Recipe]`)

The root `.venv` locks only six zero-GPU packages. Separate cloud PyTorch/CUDA serving, C++ edge builds, Apple Silicon MLX, and LiveKit/Pipecat voice-agent runtimes into dedicated environments:

```bash
# Environment A: Cloud multi-stage omni serving (vLLM-Omni / SGLang-Omni)
python3 -m venv ~/venvs/omni-serving-cuda
source ~/venvs/omni-serving-cuda/bin/activate
pip install --upgrade pip
pip install "vllm" "vllm-omni" "soundfile"

# Environment B: Real-time WebRTC Voice Agent (LiveKit Agents or 100% permissive Pipecat + Smart-Turn v3)
python3 -m venv ~/venvs/omni-voice-agent
source ~/venvs/omni-voice-agent/bin/activate
pip install "livekit-agents[silero,turn-detector,openai]~=1.4" \
            "pipecat-ai[daily,silero,local-smart-turn-v3,deepgram,openai,cartesia]" \
            "pytest" "pytest-asyncio" "python-dotenv"
```

Omni serving and voice agents span single laptops up to multi-node H100 clusters. The next three sections dissect three local open-source flagship codebases line by line, followed by high-concurrency cloud engines, mobile/desktop runtimes, and production Voice Agent blueprints.

---

## 2. `MiniCPM-o 4.5`: 1 Hz TDM Control Vocabulary & Three-Tier Serving (`[A-Source Verified]`)

This section audits the local `MiniCPM-o` base repository and `MiniCPM-o-Demo-official` production server. `MiniCPM-o 4.5` (9B) integrates four subsystems: a 27-layer `SigLIP2` vision tower (hidden 1152, patch 14, NaViT up to 9 slices, 64-query Resampler), a `Whisper-medium` audio tower (80 Mel bins, stride-5 pooling, 1.0 s slices), a `Qwen3-8B` backbone, and a 20-layer 768D TTS LM paired with CosyVoice2-0.5B Token2Wav.

### 2.1 Complete `added_tokens.json` 1 Hz TDM Control Token Table (`[A-Source Verified]`)

Auditing `MiniCPMO45/added_tokens.json` confirms that full-duplex turn control lives directly in extended Qwen3 special tokens rather than an external hard-coded state machine:

| Functional Group | Verified Control Tokens & Exact Token IDs | Role in the 1 Hz Full-Duplex Loop |
| :--- | :--- | :--- |
| **Time-Slice Unit Bounds** | `<unit>` (`151683`), `</unit>` (`151684`) | Delimits each 1 s synchronized AV-dialogue unit and serves as the atomic unit for sliding-window KV eviction |
| **Chain-of-Thought Bounds** | `<think>` (`151667`), `</think>` (`151668`) | Separates internal reasoning from spoken text so thought traces never leak into TTS |
| **Audio & Speaker Bounds** | `<|audio_start|>` (`151697`), `<|audio|>` (`151698`), `<|audio_end|>` (`151699`)<br>`<|spk_bos|>` (`151700`), `<|spk|>` (`151701`), `<|spk_eos|>` (`151702`) | Anchors continuous projected Whisper features and zero-shot speaker timbre prompts |
| **TTS Branch Bounds** | `<|tts_bos|>` (`151703`), `<|tts_eos|>` (`151704`), `<|tts_pad|>` (`151722`) | Triggers and aligns streaming projection from LLM hidden states into 25 Hz discrete speech tokens |
| **Full-Duplex Turn Primitives** | `<|listen|>` (`151705`), `<|speak|>` (`151706`), `<|interrupt|>` (`151707`)<br>`<|vad_start|>` (`151708`), `<|vad_end|>` (`151709`) | First decision per 1 s slice: continue listening silently, start speaking, or yield to user barge-in |
| **Turn & Chunk Markers** | `<|turn_bos|>` (`151716`), `<|turn_eos|>` (`151717`), `<|chunk_eos|>` (`151718`)<br>`<|chunk_bos|>` (`151719`), `<|chunk_tts_bos|>` (`151720`), `<|chunk_tts_eos|>` (`151721`) | Synchronizes chunked text generation clocks with chunked TTS acoustic synthesis |
| **Prosody & Timbre Control** | `<|emotion_{start,end}|>` (`151710`/`151711`), `<|speed_{start,end}|>` (`151712`/`151713`)<br>`<|pitch_{start,end}|>` (`151714`/`151715`), `<|timbre_7|>`–`<|timbre_31|>` (`151723`–`151747`) | Steers emotion, speaking rate, pitch contour, and discrete timbre anchors |

### 2.2 Streaming Audio Encoding, 1 s Full-Duplex Loop & Hot Mode Switching (`[A-Source Verified]`)

Reading `MiniCPMO45/modeling_minicpmo.py` (4,944 lines), `modeling_minicpmo_unified.py`, and `utils.py` (2,222 lines) reveals four interlocked streaming mechanisms:

1. **Streaming Whisper KV cache & overlap trimming (`modeling_minicpmo.py` L533–L649)**: The audio encoder `self.apm` keeps persistent `audio_past_key_values` (auto-resetting as length nears `apm.embed_positions.weight.shape[0]`), strips convolutional overlap frames (`prefix_extra_frames` / `suffix_extra_frames`) scaled by `conv2` stride 2, and downsamples via `MultiModalProjector` plus `nn.AvgPool1d(5, stride=5)`.
2. **1 Hz TDM turn scheduling & RoPE realignment (`modeling_minicpmo.py` L3014–L3268)**: Every 1 s slice runs `duplex_prefill` then `duplex_generate`. Decoding first chooses between `<|listen|>` and `<|speak|>`—tunable via `listen_prob_scale`, `listen_top_k`, and `force_listen_count` while preventing premature cutback mid-utterance—emits up to `max_new_speak_tokens_per_chunk=20` text tokens, appends `</unit>`, and calls `enforce_window` plus `_realign_rotary_suffix` (L1477) for sliding-window KV eviction and RoPE suffix repair.
3. **Hidden-state TTS handoff & markup blocking (`utils.py`)**: Spoken-unit LLM hidden states pass through `_convert_results_to_tts_input` to the 20-layer TTS LM, producing `25 + 1 = 26` speech tokens per chunk rendered by cached CosyVoice2-0.5B Token2Wav at 24 kHz. `ChunkPrefillChunkGenerate` masks `forbidden_tokens` (Markdown symbols and stray punctuation) at decode time while `_validate_sampling_probs` guards multinomial sampling against `NaN` or negative probabilities.
4. **Single-GPU four-mode hot switch & speculative snapshots (`modeling_minicpmo_unified.py`)**: `MiniCPMO` composes `DuplexCapability` on one GPU (~21.5 GiB VRAM; ~`0.5 s/unit` compiled on A100), hot-switching in **< 0.1 ms** among simplex chat, half-duplex, omni full-duplex, and audio-only full-duplex. `HalfDuplexView` adds `save_speculative_snapshot` (L1623) and `restore_speculative_snapshot` (L1725) for low-cost rollback on false half-duplex interruptions.

### 2.3 Gateway / Worker / Backend Three-Tier Serving Topology (`[A-Source Verified]`)

`MiniCPM-o-Demo-official` cleanly decouples high-concurrency session routing from heavy GPU inference:

```text
[Browser WebRTC/WS] ──► [gateway.py (1,574L, stateless FastAPI/WSS router)]
                            ├─ LRU KV-Cache session affinity (worker_pool.py)
                            ├─ FIFO wait queue capped at 1000 + EMA wait estimator
                            └─ Reference voice registry & recording (ref_audio_registry / session_recording)
                                          │
                                          ▼
                        [worker.py + runtime/{session,events,protocol}.py]
                            ├─ Path A: py_backend/server.py (UnifiedProcessor + SileroVAD)
                            └─ Path B: C++ llama-omni-server (zero-GIL edge / high-density backend)
```

---

## 3. `llama.cpp-omni`: 15k-Line C++ Edge Omni Runtime Analysis (`[A-Source Verified]`)

Local `llama.cpp-omni/tools/omni/` reimplements the full real-time AV full-duplex MiniCPM-o 4.5 stack in ~15,000 lines of Python-free C++/ggml code, delivering sub-second interaction on Apple Silicon laptops with 16 GiB+ unified memory or a single RTX 4090.

### 3.1 Five-GGUF Weight Split & Pure-C++ Token2Wav Pipeline (`[A-Source Verified]`)

Verified in `tools/omni/convert/run_convert.sh`, `surgery.py` partitions the Hugging Face checkpoint into `vpm/`, `apm/`, `llm/`, and `tts/` before exporting five separate GGUF artifacts so each subnet can adopt its own quantization or hardware accelerator:

| GGUF Module | Conversion Script & Source | Tensor Layout & Recommended Precision | Runtime Role & Details |
| :-: | :--- | :--- | :--- |
| **#1 VPM (Vision)** | `convert_vpm.py --minicpmv_version 100045`<br>`vision.h` / `vision.cpp` (87.7 KB) | SigLIP2 ViT + Resampler<br>FP16 (CoreML ANE offload supported) | Processes global thumbnails and high-res tiles into 64x4096 visual embeddings |
| **#2 APM (Audio)** | `convert_apm.py`<br>`audition.h` / `audition.cpp` (88.4 KB) | Whisper-medium + Mel filters + projector<br>FP16 / Q8_0 | 16 kHz input, `n_fft=400, hop=160`, with streaming Whisper KV cache (`audition_whisper_init_kv_cache`) |
| **#3 LLM (Backbone)** | `convert_hf_to_gguf.py` + `llama-quantize` | Qwen3-8B<br>F16 / **Q8_0** / **Q4_K_M** | Multimodal reasoning, duplex decisions, and semantic hidden states; main VRAM compression target |
| **#4 TTS (Acoustic LM)** | `convert_hf_to_gguf.py --outtype f16` | 20-layer 768D TTS LM<br>F16 (`emb_code` & `head_code`: 6562x768) | Autoregressively emits 25 Hz discrete acoustic tokens with RAS repetition-loop detection |
| **#5 Projector** | `convert_projector.py` -> `projector.gguf` | 2-layer ggml MLP (`4096 -> 768 -> 768`, ReLU) | Runs `projector_forward` in `omni.cpp` to bridge LLM hidden states into TTS embedding space |
| **+ Token2Wav** | `tools/omni/token2wav/token2wav-impl.{h,cpp}`<br>(header 2,188 lines) | Pure C++/ggml CosyVoice2 causal CFM DiT + UpsampleConformerV2 + HiFT | Fast path `init_from_prompt_cache_gguf()` + `feed_window()`: **28-token sliding window** (**25 main + 3 lookahead**, seeded with 3 silence tokens `4218`, stride 25); optional GPU fallback `pyt2w/token2wav_service.py` (~3.3 GiB VRAM) |

### 3.2 Three-Thread Async Queues, Hysteresis Sliding KV & RoPE Shifting (`[A-Source Verified]`)

To keep vocoding or vision encoding from blocking LLM decoding, `tools/omni/omni.h` (L38–L75, L193–L200) decouples three worker threads with explicit synchronization primitives:

- **`llm_thread` (`LLMThreadInfo`)**: Consumes `omni_embeds*` queues (2D `vision_embed` and `audio_embed`) under `llama_mtx`, writes text deltas to `text_queue` (`std::mutex text_mtx` + condition variable), and handles instant barge-in through atomics `break_event`, `ended_with_listen`, and `llm_generation_done`.
- **`tts_thread` (`TTSThreadInfo`)**: Projects LLM hidden states through `projector.gguf`, autoregressively samples acoustic tokens with `tts_all_generated_tokens` RAS suppression, and flushes `tts_token_buffer` to the vocoder every **25 tokens**.
- **`t2w_thread` (`T2WThreadInfo`)**: Pops `T2WOut*` packets tagged with `is_chunk_end`, `is_final`, and `round_idx`, rendering streaming 24 kHz audio through causal flow matching and HiFT.

During long continuous calls, `omni.cpp` maintains two exact **sliding-window KV eviction and RoPE position-shift** routines so context never overflows or corrupts relative positions:

1. **Turn-level sliding window (`kv_cache_slide_window`, `omni.cpp` L805–L818)**: Evicts stale history `[n_keep, delete_end_pos)` past the system prompt via `llama_memory_seq_rm(mem, 0, n_keep, delete_end_pos)`, shifts surviving suffix RoPE indices left by `-n_discard` using **`llama_memory_seq_add(mem, 0, delete_end_pos, n_past, -n_discard)`**, and updates `n_past -= n_discard`.
2. **Unit-granular hysteresis window (`omni.cpp` L3222–L3385)**: Implemented by `SlidingWindowConfig`, `UnitEntry`, and `sliding_window_enforce` with a **4,000-token high watermark and 3,500-token low watermark** (avoiding thrashing on every unit). It preserves `system_preserve_length`, evicts oldest non-system `UnitEntry` spans intact via `llama_memory_seq_rm(mem, 0, preserve, preserve + length)`, accumulates `position_offset += length`, and runs post-eviction consistency checks.

### 3.3 CoreML / ANE Vision Offload & Local Build Recipe (`[A-Source Verified]` / `[C-Isolated GPU Recipe]`)

Verified in `tools/omni/CMakeLists.txt` and `tools/omni/coreml/omni_coreml.mm`, building on macOS with `-DENABLE_COREML=ON` links `Foundation`, `CoreML`, and `Accelerate` (`-fobjc-arc`) to offload FP16 vision `.mlmodelc` (`coreml_minicpmo45_vit_all_f16`) onto the Apple Neural Engine.

The CoreML graph consumes `pixel_values [1, 3, 14, 14336]`, `position_ids [1, 1024]`, and `pos_embed_2d [1024, 1, 4096]` and emits `[1, 64, 4096]` visual features. At startup, `omni_warmup_ane` warms the NPU so vision compute never contends with LLM/TTS execution on the Metal GPU.

```bash
# Isolated build & run recipe for llama.cpp-omni (macOS Apple Silicon + CoreML ANE)
git clone https://github.com/OpenBMB/llama.cpp-omni.git ~/src/llama.cpp-omni
cd ~/src/llama.cpp-omni
cmake -B build -DCMAKE_BUILD_TYPE=Release -DENABLE_COREML=ON
cmake --build build --target llama-omni-cli --target llama-omni-server --target llama-omni-test-duplex -j

# Launch local full-duplex CLI with zero-shot voice prompt
./build/bin/llama-omni-cli \
  -m /path/to/MiniCPM-o-4_5-gguf/MiniCPM-o-4_5-Q4_K_M.gguf \
  --ref-audio /path/to/voice_prompt.wav
```

---

## 4. `Gander`: Cerebellum–Cerebrum Full-Duplex Voice Agent (`[A-Source Verified]`)

Running multi-step coding, browsing, or external API calls inside an end-to-end speech model stalls its real-time listening loop, whereas pure cascades lack native audio-visual interruption reflexes. Locally verified **`Gander`** (`arXiv:2609.08977`) implements a clean **Cerebellum–Cerebrum dual-system split** across `minicpm_ft/mcpmft/` (streaming cerebellum) and `gander_runtime/gander_runtime/` (26-module orchestration runtime).

### 4.1 1-Second Causal Cerebellum & Detached Thinker–Talker (`[A-Source Verified]`)

Built atop `MiniCPM-o 4.5`, `minicpm_ft/mcpmft/` flattens real-time AV perception and dialogue control into strict 1-second causal units:

```text
[1s Video Frame] + [1s Audio Chunk] + [Optional Active Task Context]
        ──► [Control-First Token: listen | speak | interrupt | tool]
        ──► [Spoken Text (8 tok/s) OR Structured 3-Primitive Tool Call]
```

- **Control-first decoding**: Predicts one of four action primitives (`listen`, `speak`, `interrupt`, `tool`) before generating spoken words or tool calls, sharply cutting state confusion during overlap.
- **Two-stage decoupled deployment (`detached_talker.py`, `freeze.py`, `s3_target.py`)**: Stage 1 trains only the LLM and audio projector (freezing vision, Resampler, and TTS) with **1.5x cross-entropy weighting** on control tokens, emitting **8 text tokens/s**. Stage 2 freezes Thinker and trains the TTS projector/decoder to emit **50 S3 speech tokens/s** (strict **8:50 alignment**) into causal Token2Wav. Production runs on **3 isolated GPUs**—GPU 0 Thinker, GPU 1 detached Talker, GPU 2 managed `faster-whisper-large-v3`—so perception never blocks on synthesis.
- **Zero-external-memory task slate (`context_slate`)**: Retains up to **128 history units** and **1,500 prior context tokens** (16,384-token training filter without truncation), maintaining active background task summaries directly on the live context slate without calling an external memory LM.

### 4.2 Three-Primitive Forebrain Contract, `TaskLedger` Fencing & Stdio MCP (`[A-Source Verified]`)

Across 26 Python modules, `gander_runtime/gander_runtime/` reduces long-running asynchronous background orchestration to a crisp, race-free contract:

| Source Module | Verified Scale & Key Classes | Core Voice Agent Failure Solved |
| :--- | :--- | :--- |
| `lean_realtime.py`<br>`lean_control.py` | Minimal 3-primitive forebrain API:<br>`task_start`, `task_send`, `task_resolve` | Cerebellum issues only three structured actions: `task_start` spawns background work; `task_send` supports `mode=main` (steer active execution) or `mode=fork` (read-only side question); `task_resolve` cancels or approves gated actions, bound deterministically to `ActiveTask` |
| `supervision.py`<br>`gateway.py` | `TaskLedger` (2,117 lines)<br>Runtime gateway (4,932 lines)<br>`InteractionBroker` | Structures state into `Projects / Tasks / Runs / Worker Events / Deliveries` with **Execution-Generation Fencing**: when a user barges in to redirect work, the ledger bumps the generation counter and drops stale late callbacks from prior generations, eliminating duplex race-condition broadcasts |
| `coordination.py`<br>`codex_coordinator.py` | Policy coordination layer (1,491 + 1,065 lines) | Optional coordinator mode governing spoken progress updates and user approval via `NotifyPolicy`, `AskPolicy`, `AuthorityPolicy`, and `DeliveryPolicy` |
| `asr_process.py`<br>`media_timeline.py`<br>`screen.py` | `AudioCaptureTimeline`<br>`LatestScreenFrameBuffer`<br>`ScreenFrameRateGate` | **Dual-track trusted binding**: cerebellum listens to raw waveforms for pauses and barge-in while managed `faster-whisper-large-v3` feeds accurate transcripts to the cerebrum, timestamp-binding the latest camera/screen frames to each turn |
| `providers/codex.py`<br>`worker_tool_router.py`<br>`worker_tools_mcp.py` | Pluggable cerebrum + dependency-free Stdio MCP tool server | Background cerebrum (e.g., `codex app-server --stdio`) invokes three vendor-neutral pull tools through an authenticated router: `context_fetch` (turns/artifacts/frames on demand), `memory_search`, and `share` (pushes verified milestones back to live speech) |

Per verified benchmarks in `Gander`'s `README.md` (L179–L185), this architecture scores **100%** appropriate turn take-over and **8.0%** premature interruption on **Full-Duplex-Bench v3**, with **0.759** tool selection F1, **0.503** argument accuracy, and **0.400** strict Pass@1, while reaching **78.53%** on **Daily-Omni**, **49.62%** on **WorldSense**, and **3.96/5** on VoiceBench AlpacaEval.

---

## 5. High-Concurrency Cloud Serving & Heterogeneous Quantization (`[B-Official Docs & Paper]` / `[C-Isolated GPU Recipe]`)

Serving streaming omni or TTS workloads exposes a severe **compute-profile mismatch**: Thinker decoding is HBM memory-bandwidth bound, whereas audio encoders and flow-matching or convolutional vocoders are compute-bound. Naive co-scheduling starves both stages and causes severe tail-latency spikes.

### 5.1 Comparison & Launch Recipe for Four Production Serving Engines (`[B-Official Docs & Paper]`)

| Engine & Official Repo | Core Architectural Innovation | Verified Measured Performance (`2026-12` Snapshot) | Best Fit |
| :--- | :--- | :--- | :--- |
| **[vllm-project/vllm-omni](https://github.com/vllm-project/vllm-omni)** | Disaggregated multi-stage pipelines (`OmniRouter` + async `OmniConnector`), independent elasticity pools, PagedAttention, prefix cache, per-stage CUDA Graphs | **Qwen3-Omni (A100, C=1)**: TTFA cut from HF 426 s to **1,164 ms**, RTF **0.21** (**0.74** at C=10); **Qwen3-TTS (H100/H200, C=1)**: TTFA **64 ms**, RTF **0.16** | Large-scale open omni & TTS cloud serving with native OpenAI-compatible APIs |
| **[sgl-project/sglang-omni](https://github.com/sgl-project/sglang-omni)** | Decoupled control and data relay planes (SHM/NCCL/NIXL/Mooncake IPC), RadixAttention multi-turn prefix reuse, native WebSocket `/v1/realtime` barge-in | CUDA-Graph streaming CFM Talker hits **RTF 0.0513** (19.65x real-time); Qwen3-Omni sustains `B=16` on 2 GPUs under a 2 s p99 SLO | Multi-turn long-context AV dialogue requiring aggressive prefix reuse |
| **[vox-serve/vox-serve](https://github.com/vox-serve/vox-serve)**<br>`arXiv:2602.00269` | **Spatial GPU SM partitioning** (100/32 SM split) + **three-urgency async lanes** (LM lane, background codec lane, full-GPU urgent lane protecting first packets and playback deadlines) | **1xH100 Qwen3-TTS-1.7B (200 ms TTFA SLO, 0 stalls)**: **48 req/s (90% SLO)** / **44 req/s (99% SLO)**—**1.5x–3.67x** over SGLang-Omni (32 / 12 req/s) | High-density single-GPU or small-cluster SpeechLM serving with strict TTFA SLOs |
| **[NVIDIA/TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM) + Triton** | Compiled C++/CUDA kernel fusion + Triton **Decoupled gRPC** and Business Logic Scripting (BLS) zero-copy GPU handoffs | **Whisper-v3-turbo**: ~96 ms per 4 s chunk, **~2,400x RTFx** on 8xH100 MIG; **CosyVoice 2 (L20/4090)** with `use_spk2info_cache`: P50 first packet **~185 ms** (C=1), RTF **0.114** | Ultra-low-latency private enterprise serving of fixed ASR/TTS models |

```bash
# Isolated recipe: vLLM-Omni 2-GPU disaggregated Qwen3-Omni-30B-A3B (Stage 0 Thinker + Stage 1 Talker)
CUDA_VISIBLE_DEVICES=0 vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct \
  --omni --port 8091 --stage-id 0 \
  --omni-master-address 127.0.0.1 --omni-master-port 26000 &

CUDA_VISIBLE_DEVICES=1 vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct \
  --omni --stage-id 1 --headless \
  --omni-master-address 127.0.0.1 --omni-master-port 26000
```

### 5.2 Three-Subsystem Heterogeneous Quantization Rules (`[B-Official Docs & Paper]`)

Chapter 12 and 2026 empirical studies prove that quantization sensitivity varies dramatically across audio subsystems; blanket INT4 compression destroys acoustic and paralinguistic fidelity:

1. **LLM backbone (Thinker)—watch the "semantic blind spot"**: `FP8` and `INT8` are typically lossless, and `AWQ/GPTQ INT4` or `Q4_K_M` slash VRAM. However, `arXiv:2609.26823` on `Qwen2-Audio` showed that 6-bit quantization slightly raised FLEURS translation (+2.36 chrF) while RAVDESS emotion recognition had already dropped **-3.91 pp** ($p=0.0148$), plunging **~-10 pp** at 4-bit. Never certify quantized audio LMs on WER/BLEU alone.
2. **Audio encoder (Conformer / Whisper / AuT)—hold the W4A8 / INT8 floor**: `arXiv:2203.15952` showed `Conformer-L` retains lossless `4.6%` `test-other` WER under `W4A8` but spikes to `8.2%` (`+3.6 pp`) under `W4A4`. Likewise, `arXiv:2511.08093` confirms dynamic INT8 PTQ beats static quantization on Whisper-small by avoiding LayerNorm/Softmax clipping.
3. **Codec decoder & vocoder—keep final waveform layers high-precision**: Meta **`T-Mimi`** (`arXiv:2601.20094`, ICASSP 2026) ablated a 12-layer Transformer Mimi decoder: uniform 4-bit QAT collapsed PESQ from `3.21` to `2.32` (`-0.89`). Quantizing layers 1–10 to 8-bit while keeping the **final two layers $T_{11\text{--}12}$ and linear head $L$ in FP32** cut model size 58% (163.2 MB -> 68.7 MB), preserved PESQ **3.16**, and decoded 80 ms frames in **4.4 ms** on a Galaxy S22 CPU (**9.6x** faster than CNN-Mimi's 42.1 ms; RTF **0.055**).

---

## 6. On-Device & Mobile Speech/Omni Runtimes (`[B-Official Docs & Paper]` / `[C-Isolated GPU Recipe]`)

When latency, offline privacy, or unit cost mandate on-device inference, match the runtime to the target silicon across Apple Silicon (Metal/ANE), Qualcomm Hexagon NPU, mobile CPU, and browser WebGPU:

| Edge Runtime & Repo | Backend & Quantization Traits | Verified Models & Measured Performance | Engineering & Silicon Traps |
| :--- | :--- | :--- | :--- |
| **[google-ai-edge/LiteRT](https://github.com/google-ai-edge/LiteRT)** | Successor to TFLite (with `LiteRT-LM`) for Android/iOS CPU/GPU/NPU | **Gemma 3n (E2B/E4B)** & **Gemma 4 (Apache-2.0)**: MatFormer + PLE offload cap active RAM at **1.5–3.0 GiB** (~390 MB USM audio tower); flagship Android first packet 49–350 ms | Gemma 3n carries Gemma Terms of Use; upgrade to **Gemma 4** for pure Apache-2.0 commercial deployment |
| **[Blaizzy/mlx-audio](https://github.com/Blaizzy/mlx-audio)** | Zero-copy Apple Silicon unified memory with built-in OpenAI `/v1/realtime` server | Native **Qwen3-TTS-12Hz**, Kokoro, CSM, Dia, Whisper, Parakeet, Silero VAD; pair with `kyutai-labs/moshi` `moshi-mlx` (4-bit) for M3 full-duplex | Avoid forcing INT4 onto Apple Neural Engine (ANE favors FP16/INT8 and falls back to Metal GPU on INT4) |
| **[k2-fsa/sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx)** | C++ ONNX Runtime core + 12 language bindings (iOS/Android/RPi/RISC-V) | Streaming Zipformer (X-ASR), SenseVoice-Small, Parakeet, Kokoro-82M, Matcha-TTS, Silero VAD, diarization | Runtime is Apache-2.0, but audit the license of every exported ONNX model weight individually |
| **[pytorch/executorch](https://github.com/pytorch/executorch)** | Direct `torch.export` targeting XNNPACK, CoreML, Qualcomm QNN, and Vulkan | Official runners for Whisper, Gemma 3n, Voxtral, Parakeet, and compact edge TTS (BSD-3-Clause) | Qualcomm Hexagon NPU often lacks native STFT/Mel ops; split into CPU front-end + NPU backbone |
| **[alibaba/MNN](https://github.com/alibaba/MNN)** | Ultra-lightweight C++ mobile engine (`MNN-LLM` / `MNN-Chat`) | Runs Qwen2.5-Omni, Qwen3-Omni, Qwen2-Audio, CosyVoice, and TaoAvatar natively on mobile devices | Strong option for deeply customized offline Android/iOS audio-visual assistants |
| **[huggingface/transformers.js](https://github.com/huggingface/transformers.js)** | ONNX Runtime Web + **WebGPU** shaders + IndexedDB offline cache | Zero-server browser execution of **Kokoro-82M** (24 kHz TTS), Whisper, Moonshine (27M, ~50 ms TTFT), and Silero VAD | Warn users of initial weight cache size and isolate audio I/O inside `AudioWorklet` off the UI thread |

```bash
# Isolated recipe: local Qwen3-TTS-12Hz and OpenAI-compatible Realtime server on Apple Silicon
pip install -U mlx-audio

# Local 8-bit streaming synthesis with immediate playback (Apache-2.0 weights)
mlx_audio.tts.generate \
  --model mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit \
  --text "Local streaming speech synthesis on Apple Silicon unified memory." \
  --voice Vivian --lang_code English --play

# Start local /v1/realtime audio server with Silero VAD
mlx_audio.server --host 127.0.0.1 --port 8000 --vad-model mlx-community/silero-vad --start-ui
```

---

## 7. Production Voice Agent Blueprints, Client Audio Traps & 4-Tier QA (`[B-Official Docs & Paper]` / `[C-Isolated GPU Recipe]`)

Half of production Voice Agent reliability lies outside the neural network—in real-time transport, semantic endpointing, client acoustic chains, and regression testing. This section collects reference orchestration blueprints, client-side audio pitfalls, and a four-tier QA pyramid.

### 7.1 Minimal Blueprints: `LiveKit Agents` & `Pipecat + Smart-Turn v3` (`[C-Isolated GPU Recipe]`)

Check turn-detector and framework licenses together before selecting an orchestrator:

- **`livekit/agents`** is Apache-2.0, but **`livekit/turn-detector`** uses the **LiveKit Model License**, which restricts execution to inside LiveKit Agents and prohibits extraction into third-party frameworks.
- **`pipecat-ai/pipecat`** and the acoustic-semantic endpoint model **`pipecat-ai/smart-turn` (v3, ~8 MB ONNX CPU)** are pure **BSD-2-Clause**; paired with MIT-licensed **`snakers4/silero-vad`**, they form a 100% unencumbered commercial stack.
- **`TEN-framework` / `TEN-VAD`** adds **non-OSI restrictions** atop Apache-2.0 (barring end-user device deployment and Agora competitive use); clear with legal counsel or use `silero-vad` (MIT).

#### Blueprint A: LiveKit Agents v1.4+ Full-Duplex Semantic Turn Detection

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
        llm=openai.realtime.RealtimeModel(),  # Or swap in cascaded STT + LLM + TTS plugins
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

#### Blueprint B: 100% Permissive (BSD-2-Clause + MIT) Pipecat + Smart-Turn v3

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

### 7.2 Client Acoustic Traps & Chromium Bug 687574 Fix (`[B-Official Docs & Paper]` / `[C-Isolated GPU Recipe]`)

Over half of production tickets claiming "the agent talks to itself" or "ASR drops words" trace back to client OS/browser audio stacks rather than the model. Five recurring client traps and fixes are summarized below:

| Client Layer | Root Cause & Failure Mode | Production Fix |
| :--- | :--- | :--- |
| **WebAudio render thread** | Deprecated `ScriptProcessorNode` runs on the UI thread (GC/layout pops); `postMessage` on 128-sample blocks jitters on mobile | Migrate exclusively to `AudioWorkletProcessor` (2.67 ms per 128 samples @ 48 kHz, zero GC), using a lock-free `SharedArrayBuffer + Atomics` SPSC ring buffer between network Worker and Worklet (requires COOP/COEP headers) |
| **Chromium Bug 687574 (echo loop)** | Audio routed from `AudioWorklet` directly to `audioContext.destination` is **invisible to Chromium's `libwebrtc` AEC3**, triggering endless self-interruption even with `echoCancellation: true` | Route WebAudio output into `MediaStreamAudioDestinationNode` and attach `dest.stream` to a hidden yet **unmuted (`muted=false`)** `<audio>` element; better yet, stream over native WebRTC `RTCPeerConnection` tracks |
| **Bluetooth HFP / SCO cliff** | Opening a Bluetooth mic tears down stereo A2DP and drops headsets to mono **HFP 1.5 CVSD (8 kHz, 3.4 kHz cutoff)** or **HFP 1.6 mSBC (16 kHz)** plus 100–200 ms latency | Re-calibrate VAD noise floor on route-change events; on handheld iOS, `.allowBluetoothA2DP` can keep stereo output with the phone's built-in mic; adopt Bluetooth LE Audio (HFP 1.9 LC3-SWB, 32 kHz / 20–30 ms) |
| **iOS `VoiceProcessingIO` ducking dilemma** | iOS hardware AEC requires `AVAudioSession` `.playAndRecord` + `.voiceChat`, ducking volume and routing to earpiece; switching to `.default` restores volume but silently disables AEC | Add `.defaultToSpeaker`, ramp greeting volume gently for the first 1.5 s while AEC converges, and destroy/recreate `MediaStream` on iOS Safari unmute instead of toggling `track.enabled` |
| **PSTN G.711 narrowband & DTMF** | 8 kHz G.711 ($\mu$-law / A-law) hard-cuts at **3,400 Hz**, erasing 4–8 kHz fricatives (`/s/ /f/ /θ/`) and prosodic cues; cellular transcoding corrupts in-band DTMF tones | Use 8 kHz telephony-tuned ASR models and negotiate wideband SIP G.722/Opus where possible; collect sensitive digits (PIN/card/ZIP) via **RFC 4733 out-of-band RTP telephone-event** with PCI/PII recording redaction |

```javascript
// Production fix for Chromium Bug 687574: bridge WebAudio into libwebrtc AEC3 reference path
async function bindAecSafePlayback(audioCtx, workletOutNode) {
  // Resume inside a user gesture handler ("Start Call") so iOS Safari does not stay suspended
  if (audioCtx.state === "suspended") {
    await audioCtx.resume();
  }
  const dest = audioCtx.createMediaStreamDestination();
  workletOutNode.connect(dest); // Never connect straight to audioCtx.destination

  const audioEl = document.createElement("audio");
  audioEl.srcObject = dest.stream;
  audioEl.autoplay = true;
  audioEl.muted = false; // Must remain unmuted or Chromium strips the AEC reference tap
  audioEl.style.display = "none";
  document.body.appendChild(audioEl);
  await audioEl.play();
  return { dest, audioEl };
}
```

### 7.3 Four-Tier QA Pyramid, Dual-Channel Forensics & Sub-100 ms Memory (`[B-Official Docs & Paper]` / `[C-Isolated GPU Recipe]`)

Standard unit tests miss three voice-agent hazards: triple nondeterminism (acoustic jitter x LLM sampling x playback timing), async tool races, and "phantom context" (unspoken text left in history when a user interrupts mid-reply). Production teams enforce a four-tier QA pyramid:

| QA Tier | Cadence & Budget | Coverage & Representative Tools | Primary Assertions |
| :--- | :--- | :--- | :--- |
| **Tier 1: Deterministic turn & tool tests** | Every PR (< 30 s) | `LiveKit Agents` `AgentSession` + `pytest` / `Vitest`; Pipecat frame unit tests | Tool ordering, argument schemas, guardrail refusals, and `.judge()` semantic checks |
| **Tier 2: Local zero-cost audio CI** | PR merge / nightly | Pipecat Audio Evals + local **Kokoro-82M** TTS and **Moonshine/Whisper** STT + fixed `.wav` fixtures | Real frame flow, async deadlock checks (`pytest-timeout`), and barge-in state transitions |
| **Tier 3: Multi-turn acoustic simulation & red-teaming** | Pre-release / scheduled | **Hamming AI**, **Cekura**, **Coval**, **Bespoken** + Linux `tc netem` packet loss/jitter injection | Separate **backchannel suite** ("uh-huh / yeah" 150–300 ms must not halt playback) from **true barge-in suite** (> 400 ms halts within 200–300 ms and truncates history) under 5–15 dB noise, accents, and 8 kHz G.711 |
| **Tier 4: Production replay & dual-channel forensics** | Continuous online | **Roark** + OpenTelemetry (Langfuse / Arize Phoenix) + **edge stereo recording** | Promotes P0/P1 production failures into permanent fixtures; aligns `lk.*` / `setup_tracing()` spans with edge stereo **`Ch0=user uplink / Ch1=agent downlink`** to measure true acoustic V2V latency, stop time, and double-talk overlap |

For cross-session persistent memory, keeping end-to-end V2V within 500–800 ms leaves **< 50–100 ms (ideally 0 ms)** on the synchronous critical path. Teams pair `Mem0` (~30–80 ms regional Redis+Qdrant), `Zep/Graphiti` (`arXiv:2501.13956`, bi-temporal graph p95 ~155–162 ms), or `Letta` using four low-latency patterns:

1. **Ring-time pre-warming (0 ms per-turn cost)**: Fetch static user profile and open tickets once during the 500–1,500 ms SIP ring or WebRTC ICE handshake and pin them inside an **immutable system prompt prefix** to preserve OpenAI Realtime prefix caching.
2. **Speculative prefetch on partial transcripts**: Launch vector/graph retrieval in parallel on streaming STT partials before EOT fires so results sit in RAM by turn end.
3. **Strictly asynchronous extraction writes**: Offload `mem0.add()` and graph updates to background queues, never blocking the live turn loop.
4. **Voiceprint memory compliance gate**: Before enabling cross-session speaker recognition (`ECAPA-TDNN`, `TitaNet`, `WeSpeaker`), capture auditable explicit written consent and support cascading hard deletion (satisfying Illinois BIPA §15 and EU GDPR Articles 9 and 17).

---

## Further Navigation

- Full-duplex five-state machine, backchannel, and barge-in dynamics: see Chapter 9 (`09_full-duplex-dialogue.md`).
- Voice Agent latency waterfalls, cost economics, and self-hosting breakeven points: see Chapter 10 (`10_voice-agent-engineering.md`) and [Handbook 06: Benchmarks, Errata & Licenses](06_benchmarks_errata_and_licenses.md).
- Zero-GPU interactive barge-in and heterogeneous quantization labs: see [Handbook 05: Exercises, Audio & Labs](05_exercises_audio_and_labs.md) (Labs 4 and 6; exercise sets `E09`, `E10`, `E12`).
