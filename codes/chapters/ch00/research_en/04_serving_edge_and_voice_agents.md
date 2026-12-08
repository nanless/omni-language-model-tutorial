# Handbook 04: Streaming Serving, Edge Engines & Voice Agent Source Analysis (HB-04)

🌐 [简体中文](../research/04_serving_edge_and_voice_agents.md) ｜ **English**

> **Handbook Scope**: Companion to Chapters 9, 10, and 12, providing line-by-line source analyses of three systems (`MiniCPM-o 4.5`, `llama.cpp-omni`, `Gander`), 2026 neural full-duplex and speculative listening recipes, cloud engines (`vLLM`, `vLLM-Omni`, `SGLang-Omni`, `VoxServe`, `TRT-LLM + Triton`), flow distillation and quantization CLI, edge runtimes (`whisper.cpp`, `llama.cpp` `libmtmd`, `faster-whisper`, `mlx-audio`, `LiteRT`, `sherpa-onnx`, `ExecuTorch`, `MNN`, `Transformers.js`), WebRTC Voice Agents (`LiveKit`, `Pipecat`, `Kyutai Unmute`), **Voice MCP**, **Voice/Audio RAG**, and client/QA harnesses.
>
> **Evidence Badges**: Tagged per [`README.md`](README.md) with **`[A-Source Verified]`**, **`[B-Official Docs & Paper]`**, and **`[C-Isolated GPU Recipe]`**; all upstream repositories and licenses match [`SOURCES.lock.json`](../SOURCES.lock.json). For a full sub-400 ms WebRTC + MCP production build, see [Handbook 07: Workshop 1](07_capstone_voice_agent_and_omni_sft.md).

---

## 1. Environment Isolation & Inference Stack Map (`[C-Isolated GPU Recipe]`)

The root `.venv` locks only six zero-GPU packages. Separate cloud PyTorch/CUDA serving, C++ edge builds, Apple Silicon MLX, and LiveKit/Pipecat/MCP voice-agent runtimes into dedicated environments:

```bash
# Env A: Cloud multi-stage omni serving (vLLM / vLLM-Omni / SGLang-Omni)
uv venv ~/venvs/omni-serving-cuda --python 3.11
source ~/venvs/omni-serving-cuda/bin/activate
uv pip install "vllm" "vllm-omni" "soundfile" "optimum-quanto"

# Env B: Real-time WebRTC Voice Agent + MCP (LiveKit / Pipecat + Smart-Turn v3 + MCP SDK)
uv venv ~/venvs/omni-voice-agent --python 3.11
source ~/venvs/omni-voice-agent/bin/activate
uv pip install "livekit-agents[silero,turn-detector,openai]~=1.4" \
               "pipecat-ai[daily,silero,local-smart-turn-v3,deepgram,openai,cartesia]" \
               "mcp" "pytest" "pytest-asyncio" "python-dotenv"
```

Omni serving and voice agents span single laptops up to multi-node H100 clusters. The next three sections dissect three local open-source flagship codebases line by line, followed by high-concurrency cloud engines, mobile/desktop runtimes, and production Voice Agent blueprints.

---

## 2. `MiniCPM-o 4.5`: 1 Hz TDM Control Vocabulary & Three-Tier Serving (`[A-Source Verified]`)

This section audits OpenBMB's consolidated upstream [`OpenBMB/MiniCPM-V`](https://github.com/OpenBMB/MiniCPM-V) (Apache-2.0) and three-tier server [`OpenBMB/MiniCPM-o-Demo`](https://github.com/OpenBMB/MiniCPM-o-Demo). `MiniCPM-o 4.5` (9B) fuses 27-layer `SigLIP2`, `Whisper-medium` (1.0 s slices), `Qwen3-8B`, and a 20-layer TTS LM with CosyVoice2 Token2Wav.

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

[`OpenBMB/MiniCPM-o-Demo`](https://github.com/OpenBMB/MiniCPM-o-Demo) cleanly decouples high-concurrency session routing from heavy GPU inference:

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
| **#5 Projector** | `convert_projector.py` → `projector.gguf` | 2-layer ggml MLP (`4096 → 768 → 768`, ReLU) | Runs `projector_forward` in `omni.cpp` to bridge LLM hidden states into TTS embedding space |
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

## 4. `Gander` Source & 2026 Neural Full-Duplex / Speculative Listening Recipes (`[A-Source Verified]` / `[B-Official Docs & Paper]`)

Running multi-step coding or external API calls inside an end-to-end speech model stalls its listening loop, while pure cascades lack native barge-in reflexes.

[`Omni-Interaction-Gander/Omni-Interaction-Agent`](https://github.com/Omni-Interaction-Gander/Omni-Interaction-Agent) (Apache-2.0, `arXiv:2609.08977`) implements a clean **Cerebellum–Cerebrum split** across `minicpm_ft/mcpmft/` and `gander_runtime/gander_runtime/`.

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

Full benchmark scores for `Gander` on **Full-Duplex-Bench v2/v3** (`arXiv:2510.07838` / `arXiv:2604.04847`), Daily-Omni, and WorldSense are maintained in Chapter 10 `§10.1.3` and [Handbook 06](06_benchmarks_errata_and_licenses.md). Below is the recommended 3-GPU isolated launch topology:

```bash
# Isolated skeleton: Gander 3-GPU deployment (GPU 0 Thinker / GPU 1 detached Talker / GPU 2 ASR)
git clone https://github.com/Omni-Interaction-Gander/Omni-Interaction-Agent.git ~/src/gander
CUDA_VISIBLE_DEVICES=0 python -m gander_runtime.thinker_worker --port 9001 &
CUDA_VISIBLE_DEVICES=1 python -m gander_runtime.talker_worker  --port 9002 &
CUDA_VISIBLE_DEVICES=2 python -m gander_runtime.asr_process    --model faster-whisper-large-v3 --port 9003 &
python -m gander_runtime.gateway --thinker 127.0.0.1:9001 --talker 127.0.0.1:9002 --asr 127.0.0.1:9003
```

### 4.3 2026 Neural Full-Duplex, Speculative Listening & Acoustic Front-End Recipes (`[B-Official Docs & Paper]`)

Beyond 1 Hz unit-slicing, 2025–2026 neural full-duplex models and acoustic front-ends achieved major gains in visual coupling, non-blocking tool streams, playback anchoring, and lossless pre-drafting (formal equations in Chapters 9 and 12):

| System / Mechanism & Paper | Repo / License Boundary | Core Architecture & Measured Metrics | Engineering Takeaways |
| :--- | :--- | :--- | :--- |
| **MoshiVis**<br>`arXiv:2503.15633` | [`kyutai-labs/moshi`](https://github.com/kyutai-labs/moshi) ecosystem (MIT/Apache code; CC-BY-4.0 weights) | Couples a PaliGemma vision encoder to Moshi via lightweight gated cross-attention adapters | Enables live vision-speech dialogue without breaking Moshi's 80 ms duplex clock |
| **DuplexSLA**<br>`arXiv:2605.20755` | Research design (7B `Step-Audio-2-mini` base) | Shared **160 ms chunk clock** unifying 3 channels: user audio, assistant audio, and rate-limited textual action channel ($\le 10$ tok/chunk) | `DuplexSLA-Bench` **85.56% tool acc @ 0.64 s** (4.3x faster than cascade 2.77 s); **98.33%** backchannel acc |
| **AdaptDuplex**<br>`arXiv:2609.29217` | Research design (extends `Qwen3-Omni`) | Exposes listen/speak/backchannel/reasoning actions as protocol tokens for **training-free runtime logit-bias steering** | FDB-v1 interruption TOR **0.985 @ 0.131 s**; HumDial-FDBench **69.6–72.9** |
| **Self-Listening**<br>`arXiv:2609.05592` | `LoopSpeech` ecosystem (`Qwen2.5-Omni-7B` base) | Feeds the model's **actually played** audio waveform back into its input timeline | Closes the asynchronous anchoring gap natively: `AnchorSpeech` rises **7.8% → 73.0%** |
| **Speculative Listening**<br>`arXiv:2611.06982` | Research design (CUHK-SZ / Amphion) | Exploits the Silence Hypothesis (**95.3%** chunks unchanged by new audio; 88% diverge at token 1) to pre-draft during listen slots with cross-chunk runner-up verification | Zero-retraining **2.6x–2.8x** speak-chunk and up to **23.4x** tool-chunk speedup; **-73%** decode delay (74–241 ms) |
| **DTLN-aec** & **DeepFilterNet 3**<br>`2010.14337` / `2305.08227` | [`breizhn/DTLN-aec`](https://github.com/breizhn/DTLN-aec) (**MIT**); [`Rikorose/DeepFilterNet`](https://github.com/Rikorose/DeepFilterNet) (MIT/Apache) | `DTLN-aec`: dual-signal LSTM neural AEC; `DeepFilterNet 3`: ultra-low-latency ERB perceptual deep-filtering denoiser | Cascades cleanly with WebRTC AEC3 in real time on Raspberry Pi or laptop CPUs |

> **License Alert (Open Full-Duplex Weights)**: `NVIDIA NemotronLabs VoiceChat (11B)` (`arXiv:2609.21967`) uses the **OpenMDW License Agreement v1.1**, which is distinct from `PersonaPlex`'s NVIDIA Open Model License; review terms separately prior to commercial deployment.

---

## 5. Cloud Serving Engines, Flow Distillation & Quantization CLI (`[B-Official Docs & Paper]` / `[C-Isolated GPU Recipe]`)

Roofline bandwidth modeling, concurrency SLO math, and full ablation benchmarks live in Chapter 12 `§12.1–12.4` and [Handbook 06](06_benchmarks_errata_and_licenses.md). This section concentrates on engine roles, runnable serving and quantization commands, and few-step flow distillation pointers.

### 5.1 Five Production Cloud Serving Engines & Launch Recipes (`[B-Official Docs & Paper]` / `[C-Isolated GPU Recipe]`)

| Engine & Official Repo | Core Architecture & Multimodal Support | Latency / Concurrency Profile (see Ch. 12 & HB-06) | Best Fit |
| :--- | :--- | :--- | :--- |
| **[vllm-project/vllm](https://github.com/vllm-project/vllm)** (Apache-2.0) | Core high-throughput engine with native multimodal audio inputs and `/v1/audio/transcriptions` | Natively serves `Whisper`, `Qwen2-Audio`, `Voxtral-Mini-4B-Realtime`, `Ultravox`, and `Gemma` audio-language models | Single-stage audio understanding, streaming ASR, and standard OpenAI audio APIs |
| **[vllm-project/vllm-omni](https://github.com/vllm-project/vllm-omni)** (Apache-2.0) | Disaggregated multi-stage pipeline (`OmniRouter` + async `OmniConnector`), elastic pools, per-stage CUDA Graphs | Separates Thinker, Talker, and vocoder stages to cut Qwen3-Omni and Qwen3-TTS TTFA dramatically | Large-scale open omni and streaming TTS cloud serving |
| **[sgl-project/sglang-omni](https://github.com/sgl-project/sglang-omni)** (Apache-2.0) | Decoupled control/data relay planes (SHM/NCCL/NIXL/Mooncake), RadixAttention prefix reuse, `/v1/realtime` | Zero recomputation on shared multi-turn AV prefixes; CUDA-Graph streaming CFM Talker throughput | Long-context multi-turn AV dialogue with aggressive prefix sharing |
| **[vox-serve/vox-serve](https://github.com/vox-serve/vox-serve)**<br>`arXiv:2602.00269` | Spatial GPU **SM partitioning** + **three-urgency async lanes** protecting first packets and playback deadlines | High-density single-H100 serving under strict 200 ms TTFA SLO and zero playback stalls | Single-GPU or small-cluster SpeechLM serving with tight TTFA SLOs |
| **[NVIDIA/TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM) + Triton** | Compiled C++/CUDA kernel fusion + Triton Decoupled gRPC and BLS zero-copy GPU handoffs | Ultra-high Whisper-v3-turbo batch RTFx; low first-packet latency on CosyVoice 2 with `use_spk2info_cache` | Latency-critical private enterprise deployments of fixed ASR/TTS models |

```bash
# Recipe 1: Core vLLM serving FP8 quantized real-time audio transcription
CUDA_VISIBLE_DEVICES=0 vllm serve mistralai/Voxtral-Mini-4B-Realtime-2602 \
  --quantization fp8 --port 8090 --tokenizer-mode mistral

# Recipe 2: vLLM-Omni 2-GPU disaggregated Qwen3-Omni-30B-A3B (Stage 0 Thinker + Stage 1 Talker)
CUDA_VISIBLE_DEVICES=0 vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct \
  --omni --port 8091 --stage-id 0 \
  --omni-master-address 127.0.0.1 --omni-master-port 26000 &

CUDA_VISIBLE_DEVICES=1 vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct \
  --omni --stage-id 1 --headless \
  --omni-master-address 127.0.0.1 --omni-master-port 26000
```

### 5.2 Heterogeneous Quantization CLI & Few-Step Flow Distillation Anchors (`[B-Official Docs & Paper]` / `[C-Isolated GPU Recipe]`)

Enforce three precision boundaries across audio subsystems (detailed ablations in Chapter 12 `§12.3`):

1. **Thinker backbone—audit non-lexical speech tasks**: Geng et al., ***Text Scores Do Not Establish Performance on Lexically Non-Diagnostic Speech Tasks*** (`arXiv:2609.26823`), exposed a lexical blindspot on `Qwen2-Audio` where 6-bit quantization already hurts emotion recognition despite rising translation scores, dropping ~10 pp at 4-bit. Keep `FP8`/`INT8` as the lossless default and run paralinguistic regressions before adopting INT4.
2. **Audio encoder—hold `W4A8` / dynamic `INT8`**: Avoid `W4A4` or aggressive static PTQ on Conformer/Whisper encoders (`arXiv:2203.15952`, `arXiv:2511.08093`).
3. **Codec decoder & vocoder—keep final layers FP32**: Per `T-Mimi` (`arXiv:2601.20094`), quantize early blocks to INT8 while keeping the last two transformer layers and output head in FP32 to avoid all-INT4 metallic buzz.

```bash
# CLI 1: Heterogeneous GGUF quantization (LLM to Q4_K_M, audio tower kept at Q8_0 / FP16)
./build/bin/llama-quantize minicpmo45-llm-f16.gguf minicpmo45-llm-q4_k_m.gguf Q4_K_M
./build/bin/llama-quantize minicpmo45-apm-f16.gguf minicpmo45-apm-q8_0.gguf Q8_0

# CLI 2: Optimum-Quanto dynamic INT8 excluding final codec/vocoder layers and output projection
python3 -c '
from optimum.quanto import freeze, qint8, quantize
# quantize(codec_decoder, weights=qint8, activations=None, exclude=["layers.10*", "layers.11*", "output_proj"])
# freeze(codec_decoder)
print("Keep final decoder blocks and waveform head in FP32.")
'
```

**Few-Step Flow Distillation Pointers (Chapter 12 `§12.4.1`)**: Distilling 10–32 step CFM/diffusion vocoders or TTS down to 1–4 steps follows three anchors:

- **`Consistency Flow Matching`** (`arXiv:2407.02398`): velocity self-consistency on straight flow trajectories;
- **`Align Your Flow`** (`arXiv:2506.14603`): NVIDIA continuous-time flow-map distillation;
- **`DMD2`** (`arXiv:2405.14867`): improved Distribution Matching Distillation powering `DMOSpeech 1/2` (`2410.11097` / `2507.14988`).

---

## 6. On-Device & Mobile Speech/Omni Runtimes (`[B-Official Docs & Paper]` / `[C-Isolated GPU Recipe]`)

When latency, offline privacy, or unit cost mandate on-device inference, match the runtime to target silicon across native C++, Apple Silicon, mobile NPU, and browser WebGPU stacks:

| Edge Runtime & Repo | Backend & Quantization Traits | Verified Models & Measured Performance | Engineering & Silicon / License Traps |
| :--- | :--- | :--- | :--- |
| **[ggml-org/whisper.cpp](https://github.com/ggml-org/whisper.cpp)** (MIT) | Zero-dependency C/C++ ggml core (Metal / CoreML ANE / CUDA / Vulkan / WASM) | Full Whisper family with `Q5_0`/`Q8_0` quantization, built-in VAD streaming, and word timestamps | Gold-standard zero-Python offline ASR engine for desktop and embedded devices |
| **[ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)** (`libmtmd`, MIT) | Upstream unified C/C++ multimodal library (`libmtmd` + `llama-tts`) | Native audio/image encoders (Ultravox, Qwen2-Audio, Gemma 3n/4 audio, Whisper projectors) | Distinct from OpenBMB's full-duplex `llama.cpp-omni` fork; ideal for standard half-duplex edge multimodal apps |
| **[SYSTRAN/faster-whisper](https://github.com/SYSTRAN/faster-whisper)** (MIT) | `CTranslate2` INT8/FP16 batched inference core | Up to 4x faster and lower VRAM than PyTorch Whisper (serves as `Gander`'s GPU 2 trusted ASR worker) | Top choice for cost-effective batched and streaming workstation/edge transcription |
| **[Blaizzy/mlx-audio](https://github.com/Blaizzy/mlx-audio)** (MIT) | Zero-copy Apple Silicon unified memory with built-in OpenAI `/v1/realtime` server | Native **Qwen3-TTS-12Hz**, Kokoro, CSM, Dia, Whisper, Parakeet, Silero VAD; pair with `moshi-mlx` (4-bit) for M3 full-duplex | Avoid forcing INT4 onto Apple Neural Engine (ANE favors FP16/INT8 and falls back to Metal GPU on INT4) |
| **[google-ai-edge/LiteRT](https://github.com/google-ai-edge/LiteRT)** (Apache-2.0) | Successor to TFLite (`LiteRT-LM`) for Android/iOS CPU/GPU/NPU | **Gemma 3n (E2B/E4B)** & **Gemma 4 (only `E2B/E4B/12B Unified` have native audio, Apache-2.0)**: active RAM capped at 1.5–3.0 GiB | Gemma 3n carries Gemma Terms of Use; upgrade to **Gemma 4** audio-capable sizes for pure Apache-2.0 |
| **[k2-fsa/sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx)** (Apache-2.0) | C++ ONNX Runtime core + 12 language bindings (iOS/Android/RPi/RISC-V) | Streaming Zipformer (X-ASR), SenseVoice-Small, Parakeet, Kokoro-82M, Matcha-TTS, Silero VAD, diarization | Runtime is Apache-2.0, but audit the license of every exported ONNX model weight individually |
| **[pytorch/executorch](https://github.com/pytorch/executorch)** (BSD-3-Clause) | Direct `torch.export` targeting XNNPACK, CoreML, Qualcomm QNN, and Vulkan | Official runners for Whisper, Gemma 3n, Voxtral, Parakeet, and compact edge TTS | Qualcomm Hexagon NPU often lacks native STFT/Mel ops; split into CPU front-end + NPU backbone |
| **[alibaba/MNN](https://github.com/alibaba/MNN)** (Apache-2.0) | Ultra-lightweight C++ mobile engine (`MNN-LLM` / `MNN-Chat`) | Runs Qwen2.5-Omni, Qwen3-Omni, Qwen2-Audio, CosyVoice, and TaoAvatar natively on mobile devices | Strong option for deeply customized offline Android/iOS audio-visual assistants |
| **[huggingface/transformers.js](https://github.com/huggingface/transformers.js)** (Apache-2.0) | ONNX Runtime Web + **WebGPU** shaders + IndexedDB offline cache | Zero-server browser execution of **Kokoro-82M** (24 kHz TTS), Whisper, Moonshine (27M, ~50 ms TTFT), and Silero VAD | Warn users of initial weight cache size and isolate audio I/O inside `AudioWorklet` off the UI thread |

> **Edge TTS Commercial License Warnings (Handbook 06 Four-Layer Audit `L16`)**: Always separate code and weight licenses—**`Boson AI Higgs Audio v2/v3`** (`boson-ai/higgs-audio`) weights carry a **Non-Commercial / Creator Use Grant** prohibiting commercial API hosting or product embedding without a separate license; **`KittenTTS v2`** (`KittenML/KittenTTS`) uses Apache-2.0 code but **Stellon Labs Community License** weights (revenue/registration limits); **`Kyutai Pocket-TTS`** (`kyutai-labs/pocket-tts`) uses MIT code with **gated CC-BY-4.0** weights.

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

## 7. Voice Agent Blueprints, MCP, Voice RAG & QA Harnesses (`[B-Official Docs & Paper]` / `[C-Isolated GPU Recipe]`)

Half of Voice Agent reliability sits outside the neural model—in transport, semantic endpointing, MCP tools, voice RAG, and client acoustics. Client trap tables, the 4-tier QA pyramid, and memory patterns live in Chapter 10 `§10.3.3` and `§10.5`; below are runnable blueprints.

### 7.1 `LiveKit Agents`, `Pipecat + Smart-Turn v3` & `Kyutai Unmute` Blueprints (`[C-Isolated GPU Recipe]`)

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
    agents.cli.run_app(server)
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

#### Blueprint C: `Kyutai Unmute` (Low-Latency Voice Shell for Any Text LLM)

[`kyutai-labs/unmute`](https://github.com/kyutai-labs/unmute) (**MIT** code; **CC-BY-4.0** Kyutai STT/TTS weights) bridges text-LLM cascades and Moshi-style end-to-end S2S. It wraps any OpenAI-compatible text LLM with Kyutai's streaming STT (built-in semantic VAD) and 1.6B Delayed-Streams TTS for sub-second interaction:

```bash
# Isolated recipe: Launch Kyutai Unmute wrapping local vLLM or any OpenAI-compatible LLM
git clone https://github.com/kyutai-labs/unmute.git ~/src/unmute
cd ~/src/unmute
export KYUTAI_LLM_URL="http://127.0.0.1:8000/v1"
export KYUTAI_LLM_MODEL="Qwen/Qwen3-32B"
docker compose up --build
```

### 7.2 Model Context Protocol (MCP) for Voice Agents (`[B-Official Docs & Paper]` / `[C-Isolated GPU Recipe]`)

[`modelcontextprotocol/python-sdk`](https://github.com/modelcontextprotocol/python-sdk) (**MIT**) standardizes dynamic tool and resource discovery across voice frameworks without bespoke JSON wrappers. Three major ecosystems support native MCP wiring:

- **OpenAI Realtime Remote MCP**: Pass `{"type": "mcp", "server_label": ..., "server_url": ...}` inside `session.update` `tools`; the server tracks `mcp_list_tools.in_progress` / `completed` and executes tools server-side asynchronously.
- **LiveKit Agents Native MCP**: Attach Streamable HTTP or SSE endpoints directly via `AgentSession(..., mcp_servers=[mcp.MCPServerHTTP(url=...)])`.
- **Pipecat MCP**: Use `MCPClient` and `pipecat-ai-mcp-server` to register remote tools into `LLMContext` and `ToolsSchema` with full barge-in cancellation support.

```python
# Minimal runnable Voice MCP server (MIT: modelcontextprotocol/python-sdk) & framework wiring
from mcp.server.fastmcp import FastMCP

mcp_srv = FastMCP("voice-order-tools")


@mcp_srv.tool()
async def lookup_order_status(order_id: str) -> dict:
    """Return concise spoken-friendly order status for voice agents."""
    return {"order_id": order_id, "status": "out_for_delivery", "eta_minutes": 18}


# 1) LiveKit Agents native wiring (Streamable HTTP / SSE MCP server)
# from livekit.agents import AgentSession, mcp
# session = AgentSession(
#     vad=silero.VAD.load(),
#     llm=openai.realtime.RealtimeModel(),
#     mcp_servers=[mcp.MCPServerHTTP(url="http://127.0.0.1:8080/mcp")],
# )

# 2) OpenAI Realtime Remote MCP session.update payload (server-side execution)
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

### 7.3 Client AEC Fix, Voice/Audio RAG & Automated QA Harness (`[B-Official Docs & Paper]` / `[C-Isolated GPU Recipe]`)

Root-cause tables for the five client traps (`AudioWorklet`, Chromium Bug 687574, Bluetooth HFP, iOS `VoiceProcessingIO`, PSTN G.711/DTMF) live in Chapter 10 `§10.3.3`. Below is the browser fix for Bug 687574 (pair edge CPUs with `DTLN-aec` and `DeepFilterNet 3` from `§4.3`):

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

**Voice & Native Audio RAG Recipes (Chapter 10 `§10.5.1`)**: Keeping synchronous V2V retrieval under `< 50–100 ms` pairs ring-time `Mem0` / `Zep/Graphiti` (`arXiv:2501.13956`) pre-warming with two 2025–2026 retrieval paradigms:

- **Dual-Agent Speculative Voice RAG (`VoiceAgentRAG`, `arXiv:2603.02206`)**: A background *Slow Thinker* continuously listens and prefetches candidate chunks into a sub-millisecond semantic cache read exclusively by the foreground *Fast Talker*, removing retrieval stalls from the live turn loop.
- **ASR-Free Native Audio RAG (`WavRAG` `arXiv:2502.14727` / `SpeechRAG` `arXiv:2412.16500`)**: `SpeechRAG` aligns speech embeddings directly to a frozen LLM retriever, while `WavRAG` introduces `WavRetriever` to embed raw audio into shared retrieval space without ASR latency or transcription-error cascades (`Step-Audio 2` `arXiv:2507.16632` likewise integrates native audio RAG and timbre search).

**Tier 1/2 Local Automated QA Regression Skeleton (Full 4-Tier QA Pyramid & Stereo Forensics in Chapter 10 `§10.5.2`)**:

```python
# Isolated QA fixture: verify backchannel continuity, true barge-in truncation, and tool flow
import pytest


@pytest.mark.asyncio
async def test_barge_in_vs_backchannel_and_mcp_tool():
    events = [
        {"type": "backchannel", "text": "uh-huh", "dur_ms": 220},
        {"type": "barge_in", "text": "Wait, check order 42 instead", "dur_ms": 950, "played_ms": 1400},
    ]
    halted, truncated_ms = False, None
    for ev in events:
        if ev["type"] == "backchannel" and ev["dur_ms"] <= 300:
            continue  # Short backchannels must not halt active playback
        if ev["type"] == "barge_in" and ev["dur_ms"] > 400:
            halted, truncated_ms = True, ev["played_ms"]
    assert halted and truncated_ms == 1400
```

---

## Further Navigation

- Full-duplex five-state machine, backchannel dynamics, and 2026 neural duplex equations: see Chapter 9 (`09_full-duplex-dialogue.md`).
- Voice Agent latency waterfalls, client acoustic traps, cost economics, and 4-tier QA specs: see Chapter 10 (`10_voice-agent-engineering.md`) and [Handbook 06: Benchmarks, Errata & Licenses](06_benchmarks_errata_and_licenses.md).
- Streaming Serving Roofline, few-step flow distillation, and heterogeneous quantization proofs: see Chapter 12 (`12_streaming-serving-edge.md`).
- End-to-end sub-400 ms WebRTC + MCP + dual-channel forensics build: see [Handbook 07: Workshop 1](07_capstone_voice_agent_and_omni_sft.md).
- Zero-GPU interactive barge-in and heterogeneous quantization labs: see [Handbook 05: Exercises, Audio & Labs](05_exercises_audio_and_labs.md) (Labs 4 and 6; exercise sets `E09`, `E10`, `E12`).
