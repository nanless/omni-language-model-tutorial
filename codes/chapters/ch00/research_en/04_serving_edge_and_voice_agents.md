# Handbook 04: Streaming Serving, Edge Engines, and Voice Agent Source Analysis (HB-04)

🌐 [简体中文](../research/04_serving_edge_and_voice_agents.md) ｜ **English**

> **Beginner Four-Question Orientation Card**
>
> - **When to read**: Read this after Volume 3 [Chapters 17–22](../../../../chapters_en/17_pluggable-speech-output-codecs.md) (and Volume 6 [Chapter 37](../../../../chapters_en/37_elective-spatial-arrays-avatars-embodied.md)) when deploying streaming audio endpoints, compiling edge runtimes, or debugging barge-in and echo issues.
> - **What you gain**: Serve an OpenAI-compatible streaming audio endpoint with live latency telemetry, and read the full-duplex source code of `MiniCPM-o 4.5`, `llama.cpp-omni`, and `Gander`.
> - **10-minute minimal path**: Launch `vllm serve` per your GPU architecture in §1.1 (or `mlx_audio.server` from §6 on a laptop), then transcribe `ch00_pcm_16bit.wav` with the 20-line client.
> - **What to skip first**: If you only need offline inference or fine-tuning, skip the C++ `llama.cpp-omni` walk-through (§3) and WebRTC blueprints (§7) until production deployment.

> **Handbook Scope** (Information cutoff: 2026-12-25; v3.0 Vol.8 update): Companion to Volume 3 [Chapter 17](../../../../chapters_en/17_pluggable-speech-output-codecs.md), [Chapter 18](../../../../chapters_en/18_full-duplex-16step-webrtc-svad.md), [Chapter 19](../../../../chapters_en/19_full-duplex-parallel-tdm-continuous.md), [Chapter 20](../../../../chapters_en/20_full-duplex-bypass-ssm-frontiers.md), [Chapter 21](../../../../chapters_en/21_voice-agents-frameworks-edge-cases.md), and [Chapter 22](../../../../chapters_en/22_streaming-serving-quant-rollback.md), plus Volume 6 [Chapter 37](../../../../chapters_en/37_elective-spatial-arrays-avatars-embodied.md). It covers streaming codecs, full-duplex systems, Voice Agents, `E→P→D` serving, quantization probes, edge export chains, and runnable `1×A800` scripts (`r04/r05/r06/r08` and `live_mic_100loc`).
>
> **Evidence Badges**: Tagged per [`README.md`](README.md) with **`[A-Source Verified]`**, **`[B-Official Docs & Paper]`**, and **`[C-Isolated GPU Recipe]`**. Complete edge-runtime taxonomies and four-layer licenses live in the interactive [Ecosystem Dashboard (`ecosystem.html`)](../../../../site_en/ecosystem.html#tab-ops) and [`SOURCES.lock.json`](../SOURCES.lock.json). For an end-to-end sub-400 ms WebRTC + MCP production build, see [Handbook 07: Workshop 1](07_capstone_voice_agent_and_omni_sft.md#ws-01).

---

<a name="sec-1"></a>

## 1. 20-Line Runnable Hello-World, Environment Isolation, and Flag Red Lines

Before diving into tens of thousands of lines of full-duplex C++ and Python source code, launch a local OpenAI-compatible audio serving endpoint and measure end-to-end latency with a 20-line client script.

<a name="sec-1-1"></a>

### 1.1 20-Line Minimal Runnable Hello-World `[Tier 1 Single GPU]`

Start an OpenAI-compatible audio server in Terminal 1. On a single GPU, route precision by architecture: use `--quantization fp8` on `Ada / Hopper` (`sm_89+`, e.g., RTX 4090 / L4 / H100), and `--dtype bfloat16` (or Marlin W4A16/W8A16) on `Ampere` (`sm_80/86`, e.g., A800 / A100 / RTX 3090). On a `[Tier 0 CPU / Apple Silicon]` laptop, substitute `mlx_audio.server --port 8090` or `whisper.cpp` from §6:

```bash
# Terminal 1 (Tier 1 Single GPU): serve FP8 real-time ASR (< 10 GiB VRAM)
CUDA_VISIBLE_DEVICES=0 vllm serve mistralai/Voxtral-Mini-4B-Realtime-2602 \
  --quantization fp8 --max-model-len 4096 --port 8090 --tokenizer-mode mistral
```

In Terminal 2, run the 20-line client `hello_audio_serving.py` below to stream the bundled repo clip [`codes/chapters/ch00/audio/ch00_pcm_16bit.wav`](../audio/ch00_pcm_16bit.wav) to the local server and time the response:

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

Expected terminal output (after warmup, a 2.0 s clip on localhost typically completes in 80–250 ms):

```text
[Serving Hello-World] HTTP=200 | E2E=142.6 ms | text='...'
```

> **Expected transcription note**: `ch00_pcm_16bit.wav` (`2.0 s`, 16 kHz) is sliced from the `0.10 s–2.10 s` prefix of the bundled Mandarin speech source [`assets/audio/real_voice/downloaded/zh_female_clean.wav`](../../../../assets/audio/real_voice/downloaded/zh_female_clean.wav) (`3.76 s`). The returned `text` therefore covers the opening half of that sentence; switch `AUDIO_PATH` to the full source file to check the complete utterance.

<a name="sec-1-2"></a>

### 1.2 Environment Isolation (`[C-Isolated GPU Recipe]`)

The repository root `.venv` locks only six zero-GPU packages. Separate cloud PyTorch/CUDA serving, C++ edge builds, Apple Silicon MLX, and LiveKit/Pipecat/MCP voice-agent runtimes into dedicated environments:

```bash
# Env A: Cloud multi-stage omni serving (vLLM / vLLM-Omni / SGLang-Omni)
uv venv ~/venvs/omni-serving-cuda --python 3.11
source ~/venvs/omni-serving-cuda/bin/activate
uv pip install "vllm==0.34.0" "vllm-omni==0.34.0" "soxr" "librosa" "soundfile" "optimum-quanto" "requests"

# Env B: Real-time WebRTC Voice Agent + MCP (LiveKit / Pipecat + Smart-Turn v3 + MCP SDK)
uv venv ~/venvs/omni-voice-agent --python 3.11
source ~/venvs/omni-voice-agent/bin/activate
uv pip install "livekit-agents[openai]==1.9.3" "livekit-plugins-openai==1.9.3" \
               "pipecat-ai[daily,silero,local-smart-turn,deepgram,openai,cartesia]==1.18.0" \
               "mcp" "pytest" "pytest-asyncio" "python-dotenv"
```

<a name="sec-1-3"></a>

### 1.3 Critical Flag Red-Line Table: Why Set It and Failure Modes

These seven flags account for the most common production outages across serving, edge full-duplex engines, and live voice agents:

| Flag / Contract | Why Set It | What Breaks When Misconfigured |
| :--- | :--- | :--- |
| **`--max-model-len`** | Bound the prompt and output length of a request. Count expanded audio and image tokens as well as the generation budget | A context beyond cache capacity can prevent startup. Check per-stage memory allocation, concurrency and actual KV usage |
| **`exclude=["layers.10*", "layers.11*", "output_proj"]`** | Enforces the `T-Mimi` heterogeneous quantization rule keeping final two vocoder layers and waveform head in FP32 | Quantizing straight to the waveform projection head in INT4/INT8 injects harsh metallic hiss (hear Ch. 22 failure WAVs) |
| **`llama_memory_seq_add(..., -n_discard)`** | Shifts surviving suffix RoPE positions left after `llama.cpp-omni` evicts stale KV history | Omitting this call leaves a position gap in KV space; after ~40 s of dialogue, broken relative offsets produce garbled output |
| **`VADParams(stop_secs=0.2)` + `Smart-Turn v3`** | Lets Pipecat's Silero VAD cut short pause candidates fast, delegating true turn-end to the semantic analyzer | Keeping a legacy 0.8 s VAD tail adds 600 ms of dead air before semantic turn detection even runs (see Schmitt hysteresis bounds in [`fig159`](../../../../figures_en/fig159_ch11_vad_schmitt_empty_feasible.png)) |
| **`listen_prob_scale` / `force_listen_count`** | Tunes how conservatively `MiniCPM-o 4.5` samples <code>&lt;&#124;listen&#124;&gt;</code> vs <code>&lt;&#124;speak&#124;&gt;</code> on step 1 of each 1 s slice | Setting too low triggers constant premature interruptions; setting too high creates awkward silent stalls after user speech |
| **`audioEl.muted = false` (Chromium Bug 687574)** | Bridges WebAudio through `MediaStreamDestination` into a hidden `<audio>` element to activate AEC3 reference | Setting `muted=true` or wiring straight to `audioCtx.destination` breaks echo cancellation, causing howling and self-barge-in |
| **`generation_id` fencing (`Gander`)** | Increments the task generation token on every user barge-in redirect to invalidate stale background callbacks | Without fencing, late async tool results from an abandoned turn speak outdated facts over the new topic |

<a name="sec-1-4"></a>

### 1.4 Closed-Source Real-Time Omni API Contracts vs. Open Self-Hosted Stacks

![Closed-source real-time omni API black-box contracts vs. open self-hosted stacks](../../../../figures_en/svg/svg_arch_hb04_closed_omni_contracts.svg)

Production voice systems draw a sharp boundary between closed real-time APIs and self-hosted open stacks along protocol contracts and control ownership. OpenAI `gpt-realtime / gpt-live-1.2` decouples a low-latency spoken foreground from slow tools and deep reasoning over session event frames, while Google `gemini-live-1 / gemini-live-duplex-1` streams native bidirectional audio and video over `v1beta`. Both run as black boxes; the white-box open stack below exposes auditable weights, client echo control, and zero vendor lock-in at the cost of owning GPU orchestration and tail-latency SLAs.

> **Failure boundary**: Relying heavily on closed real-time APIs without freezing static system prompts for prefix caching—or without a self-hosted fallback route in the gateway—triggers $O(K^2)$ long-call billing surges and service outages across deprecation windows (see latest sunset schedules in the [Ecosystem Dashboard](../../../../site_en/ecosystem.html#tab-pricing)).

---

<a name="sec-2"></a>

## 2. `MiniCPM-o 4.5`: 1 Hz TDM Control Vocabulary and Full-Duplex Main Loop Anatomy (`[A-Source Verified]`)

This section audits OpenBMB's consolidated upstream [`OpenBMB/MiniCPM-V`](https://github.com/OpenBMB/MiniCPM-V) (`C2-03`, Apache-2.0), the standalone repository [`OpenBMB/MiniCPM-o`](https://github.com/OpenBMB/MiniCPM-o) (`C2-49`, pinned in parallel), and the three-tier demo server [`OpenBMB/MiniCPM-o-Demo`](https://github.com/OpenBMB/MiniCPM-o-Demo) (`C6-19`). `MiniCPM-o 4.5` (9B) unites a 27-layer `SigLIP2` vision tower, `Whisper-medium` audio tower (stride-5 pooling, 1.0 s slices), `Qwen3-8B` backbone, and a 20-layer 768D TTS LM paired with CosyVoice2-0.5B Token2Wav.

<a name="sec-2-1"></a>

### 2.1 Complete `added_tokens.json` 1 Hz TDM Control Token Table (`[A-Source Verified]`)

Auditing `MiniCPMO45/added_tokens.json` confirms that full-duplex turn control lives directly inside extended Qwen3 special tokens rather than an external hard-coded state machine:

| Functional Group | Verified Control Tokens & Exact Token IDs | Role in the 1 Hz Full-Duplex Loop |
| :--- | :--- | :--- |
| **Time-Slice Unit Bounds** | `<unit>` (`151683`), `</unit>` (`151684`) | Delimits each 1 s synchronized AV-dialogue unit and serves as the atomic unit for sliding-window KV eviction |
| **Chain-of-Thought Bounds** | `<think>` (`151667`), `</think>` (`151668`) | Separates internal reasoning from spoken text so thought traces never leak into TTS |
| **Audio & Speaker Bounds** | <code>&lt;&#124;audio_start&#124;&gt;</code> (`151697`), <code>&lt;&#124;audio&#124;&gt;</code> (`151698`), <code>&lt;&#124;audio_end&#124;&gt;</code> (`151699`)<br><code>&lt;&#124;spk_bos&#124;&gt;</code> (`151700`), <code>&lt;&#124;spk&#124;&gt;</code> (`151701`), <code>&lt;&#124;spk_eos&#124;&gt;</code> (`151702`) | Anchors continuous projected Whisper features and zero-shot speaker timbre prompts |
| **TTS Branch Bounds** | <code>&lt;&#124;tts_bos&#124;&gt;</code> (`151703`), <code>&lt;&#124;tts_eos&#124;&gt;</code> (`151704`), <code>&lt;&#124;tts_pad&#124;&gt;</code> (`151722`) | Triggers and aligns streaming projection from LLM hidden states into 25 Hz discrete speech tokens |
| **Full-Duplex Turn Primitives** | <code>&lt;&#124;listen&#124;&gt;</code> (`151705`), <code>&lt;&#124;speak&#124;&gt;</code> (`151706`), <code>&lt;&#124;interrupt&#124;&gt;</code> (`151707`)<br><code>&lt;&#124;vad_start&#124;&gt;</code> (`151708`), <code>&lt;&#124;vad_end&#124;&gt;</code> (`151709`) | First decision per 1 s slice: continue listening silently, start speaking, or yield to user barge-in |
| **Turn & Chunk Markers** | <code>&lt;&#124;turn_bos&#124;&gt;</code> (`151716`), <code>&lt;&#124;turn_eos&#124;&gt;</code> (`151717`), <code>&lt;&#124;chunk_eos&#124;&gt;</code> (`151718`)<br><code>&lt;&#124;chunk_bos&#124;&gt;</code> (`151719`), <code>&lt;&#124;chunk_tts_bos&#124;&gt;</code> (`151720`), <code>&lt;&#124;chunk_tts_eos&#124;&gt;</code> (`151721`) | Synchronizes chunked text generation clocks with chunked TTS acoustic synthesis |
| **Prosody & Timbre Control** | <code>&lt;&#124;emotion_{start,end}&#124;&gt;</code> (`151710`/`151711`), <code>&lt;&#124;speed_{start,end}&#124;&gt;</code> (`151712`/`151713`)<br><code>&lt;&#124;pitch_{start,end}&#124;&gt;</code> (`151714`/`151715`), <code>&lt;&#124;timbre_7&#124;&gt;</code>–<code>&lt;&#124;timbre_31&#124;&gt;</code> (`151723`–`151747`) | Steers emotion, speaking rate, pitch contour, and discrete timbre anchors |

<a name="sec-2-2"></a>

### 2.2 Streaming Audio Encoding, 1 s Full-Duplex Loop, and Hot Mode Switching Anatomy (`[A-Source Verified]`)

Auditing `MiniCPMO45/modeling_minicpmo.py` (4,944 lines), `modeling_minicpmo_unified.py`, and `utils.py` (2,222 lines) yields the exact 1-second unit timeline below:

1. **Ingest & encode (`<unit>` start)**: Feed 1 s of microphone audio plus 1 video frame through streaming Whisper KV encoding and `AvgPool1d(5)` into `duplex_prefill()`.
2. **Step-1 action gate**: Scale step-1 logits with `listen_prob_scale`, then sample `<|listen|>` or `<|speak|>`.
3. **Listen branch (`<|listen|>`)**: Append `</unit>` directly and stay silent until the next 1 s slice.
4. **Speak branch (`<|speak|>`)**: Generate up to 20 text tokens while masking Markdown via `forbidden_tokens`, pass hidden states to the 20-layer TTS LM for `25 + 1 = 26` speech codes and Token2Wav 24 kHz synthesis, then append `</unit>` and run `enforce_window()` plus `_realign_rotary_suffix()`.

The condensed 25-line control flow below reconstructs `modeling_minicpmo.py` (L533–L649, L1477, L3014–L3268) and `modeling_minicpmo_unified.py` (L1623, L1725):

```python
# Source anatomy: MiniCPMO45/modeling_minicpmo.py (L533-L649, L1477, L3014-L3268) & utils.py
def run_one_second_duplex_unit(model, audio_1s, video_frame, kv_cache, cfg):
    # 1) Streaming Whisper encode: keeps persistent audio_past_key_values, trims conv overlap frames,
    #    then downsamples via MultiModalProjector + nn.AvgPool1d(5, stride=5)
    audio_emb = model.encode_streaming_audio(audio_1s, trim_overlap=True)
    vis_emb = model.encode_video_frame(video_frame) if video_frame is not None else None

    # 2) duplex_prefill: inject <unit> + AV embeddings to advance Qwen3-8B KV cache
    logits, kv_cache = model.duplex_prefill(audio_emb, vis_emb, kv_cache)

    # 3) Control step-1 sampling: listen_prob_scale & force_listen_count tune barge-in conservatism
    action = model.sample_duplex_action(
        logits, listen_prob_scale=cfg.listen_prob_scale, force_listen=cfg.force_listen_count
    )
    if action == "<|listen|>":
        kv_cache = model.append_unit_end(kv_cache)       # Stay silent; skip TTS branch
        return None, kv_cache

    # 4) duplex_generate: emit <= 20 spoken text tokens while masking Markdown via forbidden_tokens;
    #    _validate_sampling_probs catches NaN/negative probs; hidden states feed 20L TTS LM -> 26 codes
    text_toks, hidden_states, kv_cache = model.duplex_generate(
        kv_cache, max_new_speak_tokens_per_chunk=20, forbidden_tokens=cfg.forbidden_tokens
    )
    wav_24k = model.token2wav_stream(model.tts_lm_from_hidden(hidden_states))  # 25+1 codes -> 24 kHz

    # 5) Sliding-window KV eviction + RoPE suffix realignment to prevent long-call context overflow
    kv_cache = model.enforce_window(kv_cache)
    kv_cache = model._realign_rotary_suffix(kv_cache)    # L1477: realign rotary positional indices
    return wav_24k, kv_cache
```

For single-GPU deployment, `MiniCPMO` in `modeling_minicpmo_unified.py` composes `DuplexCapability` on one GPU (~21.5 GiB VRAM; ~`0.5 s/unit` compiled on A100), hot-switching in **< 0.1 ms** among simplex chat, half-duplex, omni full-duplex, and audio-only full-duplex. `HalfDuplexView` adds `save_speculative_snapshot` (L1623) and `restore_speculative_snapshot` (L1725) for low-cost rollback on false half-duplex interruptions.

<a name="sec-2-3"></a>

### 2.3 Gateway / Worker / Backend Three-Tier Serving Topology (`[A-Source Verified]`)

[`OpenBMB/MiniCPM-o-Demo`](https://github.com/OpenBMB/MiniCPM-o-Demo) cleanly decouples high-concurrency session routing from heavy GPU inference:

1. **Client ingress**: Browser WebRTC / WebSocket clients connect to the stateless FastAPI/WSS router `gateway.py` (1,574 lines).
2. **Gateway scheduling & services**: `worker_pool.py` enforces LRU KV-Cache session affinity; a FIFO wait queue capped at `1000` tracks wait time with an EMA estimator; `ref_audio_registry` and `session_recording` handle voice prompts and capture.
3. **Worker & dual backends**: Requests dispatch to `worker.py` and `runtime/{session,events,protocol}.py`, targeting either **Path A** (`py_backend/server.py` with `UnifiedProcessor` + `SileroVAD`) or **Path B** (C++ `llama-omni-server`, a zero-GIL edge and high-density backend).

![MiniCPM-o 4.5 production Gateway, Worker, and Backend serving topology](../../../../figures_en/svg/svg_arch_hb04_minicpmo45_gateway_worker_deploy.svg)

The three-tier topology isolates concerns across processes. A stateless `:8000` `Gateway` handles WebRTC/WSS ingress, queuing, and session routing so rolling restarts never drop live compute pools. The `Worker` tier owns the 1 Hz TDM session state machine and `< 0.1 ms` simplex/half-duplex/full-duplex mode switches, while the `Backend` tier fits inside ~`21.5 GiB` on a single GPU and swaps cleanly between Python `UnifiedProcessor` and C++ `llama-omni-server`.

> **Failure boundary**: Without `session_id`-keyed LRU affinity in the gateway, sessions drift onto cold workers, forcing full-duplex KV-cache rebuilds that cause multi-second first-packet stalls and broken conversation history.

---

<a name="sec-3"></a>

## 3. `llama.cpp-omni`: 15k-Line C++ Edge Omni Runtime Analysis (`[A-Source Verified]`)

Local `llama.cpp-omni/tools/omni/` (pinned commit `OpenBMB/llama.cpp-omni @ a64932ec61`, `C5-09`) reimplements the full real-time AV full-duplex MiniCPM-o 4.5 stack in ~15,000 lines of Python-free C++/ggml code, delivering sub-second interaction on Apple Silicon laptops with 16 GiB+ unified memory or a single RTX 4090.

<a name="sec-3-1"></a>

### 3.1 Five-GGUF Weight Split and Pure-C++ Token2Wav Pipeline (`[A-Source Verified]`)

Verified in `tools/omni/convert/run_convert.sh`, `surgery.py` partitions the Hugging Face checkpoint into `vpm/`, `apm/`, `llm/`, and `tts/` before exporting five separate GGUF artifacts so each subnet can adopt its own quantization or hardware accelerator:

| GGUF Module | Conversion Script & Source | Tensor Layout & Recommended Precision | Runtime Role & Details |
| :-: | :--- | :--- | :--- |
| **#1 VPM (Vision)** | `convert_vpm.py --minicpmv_version 100045`<br>`vision.h` / `vision.cpp` (87.7 KB) | SigLIP2 ViT + Resampler<br>FP16 (CoreML ANE offload supported) | Processes global thumbnails and high-res tiles into 64×4096 visual embeddings |
| **#2 APM (Audio)** | `convert_apm.py`<br>`audition.h` / `audition.cpp` (88.4 KB) | Whisper-medium + Mel filters + projector<br>FP16 / Q8_0 | 16 kHz input, `n_fft=400, hop=160`, with streaming Whisper KV cache (`audition_whisper_init_kv_cache`) |
| **#3 LLM (Backbone)** | `convert_hf_to_gguf.py` + `llama-quantize` | Qwen3-8B<br>F16 / **Q8_0** / **Q4_K_M** | Multimodal reasoning, duplex decisions, and semantic hidden states; main VRAM compression target |
| **#4 TTS (Acoustic LM)** | `convert_hf_to_gguf.py --outtype f16` | 20-layer 768D TTS LM<br>F16 (`emb_code` & `head_code`: 6562×768) | Autoregressively emits 25 Hz discrete acoustic tokens with RAS repetition-loop detection |
| **#5 Projector** | `convert_projector.py` → `projector.gguf` | 2-layer ggml MLP (`4096 → 768 → 768`, ReLU) | Runs `projector_forward` in `omni.cpp` to bridge LLM hidden states into TTS embedding space |
| **+ Token2Wav** | `tools/omni/token2wav/token2wav-impl.{h,cpp}`<br>(header 2,322 lines, `init_from_prompt_cache_gguf` / `feed_window @ a64932ec61`) | Pure C++/ggml CosyVoice2 causal CFM DiT + UpsampleConformerV2 + HiFT | Fast path `init_from_prompt_cache_gguf()` + `feed_window()`: **28-token sliding window** (**25 main + 3 lookahead**, seeded with 3 silence tokens `4218`, stride 25); optional GPU fallback `pyt2w/token2wav_service.py` (~3.3 GiB VRAM) |

<a name="sec-3-2"></a>

### 3.2 Three-Thread Async Queues, Hysteresis Sliding KV, and RoPE Shift Anatomy (`[A-Source Verified]`)

To keep vocoding or vision encoding from blocking LLM decoding, `tools/omni/omni.h` (`LLMThreadInfo` / `TTSThreadInfo` / `T2WThreadInfo @ a64932ec61` (L73–L105)) decouples three worker threads with explicit synchronization primitives:

- **`llm_thread` (`LLMThreadInfo`)**: Consumes `omni_embeds*` queues (2D `vision_embed` and `audio_embed`) under `llama_mtx`, writes text deltas to `text_queue` (`std::mutex text_mtx` + condition variable), and handles instant barge-in through atomics `break_event`, `ended_with_listen`, and `llm_generation_done`.
- **`tts_thread` (`TTSThreadInfo`)**: Projects LLM hidden states through `projector.gguf`, autoregressively samples acoustic tokens with `tts_all_generated_tokens` RAS suppression, and flushes `tts_token_buffer` to the vocoder every **25 tokens**.
- **`t2w_thread` (`T2WThreadInfo`)**: Pops `T2WOut*` packets tagged with `is_chunk_end`, `is_final`, and `round_idx`, rendering streaming 24 kHz audio through causal flow matching and HiFT.

During long continuous calls, `omni.cpp` prevents context overflow via a **4,000-token high watermark / 3,500-token low watermark hysteresis window** (avoiding thrashing on every unit) combined with **RoPE left-shifting**:

1. **Before eviction (crossing the 4,000-token high watermark)**: KV storage holds three spans—pinned system prompt `[0 .. n_keep - 1]`, oldest 500 history tokens `[n_keep .. del_end - 1]`, and recent context `[del_end .. 4000]`.
2. **Eviction and gap risk**: `llama_memory_seq_rm()` clears the middle 500-token span; without shifting positions, a 500-slot RoPE gap remains between system prompt and recent context.
3. **After eviction (trimmed to the 3,500-token low watermark)**: `llama_memory_seq_add(-500)` shifts the surviving recent context left into `[n_keep .. 3500]`, contiguous with `[0 .. n_keep - 1]`.

The condensed C++ anatomy below captures `llama_memory_seq_rm` / `llama_memory_seq_add` and unit-granular hysteresis eviction (`sliding_window_enforce @ a64932ec61`, L3525–L3806) in `omni.cpp`:

```cpp
// Source anatomy: llama.cpp-omni/tools/omni/omni.cpp — sliding_window_enforce @ a64932ec61 (L3525-L3806)
void kv_cache_slide_window_anatomy(llama_memory_t mem, int n_keep, int &n_past, int n_discard) {
    const int delete_end_pos = n_keep + n_discard;

    // 1) Evict stale history span [n_keep, delete_end_pos) directly past the pinned system prompt
    llama_memory_seq_rm(mem, /*seq_id=*/0, n_keep, delete_end_pos);

    // 2) Critical step: shift surviving suffix [delete_end_pos, n_past) RoPE indices left by -n_discard!
    //    Omitting this breaks query-key relative distances, causing garbled output after ~40 s of speech
    llama_memory_seq_add(mem, /*seq_id=*/0, delete_end_pos, n_past, -n_discard);

    // 3) Roll back logical cursor (full-duplex hysteresis evicts whole non-system UnitEntry spans + position_offset)
    n_past -= n_discard;
}
```

> **Architecture & Unit-Boundary Limits**: `llama_memory_seq_rm` plus `llama_memory_seq_add(-n_discard)` applies only to pure RoPE attention backbones (such as Qwen3-8B) and breaks on hybrid linear-attention/SSM layers (such as Qwen3.5-Omni's 3:1 Gated DeltaNet). Eviction spans must also align strictly to whole `<unit>...</unit>` boundaries so modal delimiters are never orphaned.

![llama.cpp-omni Python-free 16 GiB edge deployment and sliding-window KV anatomy](../../../../figures_en/svg/svg_arch_hb04_llamacpp_omni_gguf_threads.svg)

The three bands summarize how `llama.cpp-omni` achieves full-duplex interaction inside 16 GiB of unified memory. The top band splits weights into five heterogeneous GGUF files (~10–12 GiB total RAM), offloading `#1 VPM` to CoreML/ANE, compressing `#3 LLM` to `Q4_K_M` (~4.9 GiB), and keeping `#5 Token2Wav` on a 28-token sliding window. The middle band isolates `llama_mtx` across three lock-free ring-buffered threads flushing the vocoder every 25 tokens, while the bottom band illustrates 4,000 / 3,500 hysteresis eviction with `n_discard = 500` RoPE left-shifting.

> **Failure boundary**: Aggressively quantizing `#2 APM` or `#5 Token2Wav` to 4-bit collapses high-frequency clarity, while omitting `llama_memory_seq_add(-n_discard)` after eviction corrupts relative RoPE offsets into garbled speech after ~40 s.

<a name="sec-3-3"></a>

### 3.3 CoreML / ANE Vision Offload and Local Build Recipe (`[A-Source Verified]` / `[C-Isolated GPU Recipe]`)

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

<a name="sec-4"></a>

## 4. `Gander` Source and 2026 Neural Full-Duplex / Speculative Listening Recipes (`[A-Source Verified]` / `[B-Official Docs and Paper]`)

Running multi-step coding or external API calls inside an end-to-end speech model stalls its listening loop, while pure cascades lack native barge-in reflexes. [`Omni-Interaction-Gander/Omni-Interaction-Agent`](https://github.com/Omni-Interaction-Gander/Omni-Interaction-Agent) (Apache-2.0, `arXiv:2609.08977`) implements the clearest open **Cerebellum–Cerebrum split** across `minicpm_ft/mcpmft/` (streaming cerebellum) and `gander_runtime/gander_runtime/` (26-module orchestration runtime).

<a name="sec-4-1"></a>

### 4.1 1-Second Causal Cerebellum and Detached Thinker–Talker (`[A-Source Verified]`)

The [release README](https://github.com/Omni-Interaction-Gander/Omni-Interaction-Agent/blob/847ad12f7c6d4d0f1768fcd5b89a9628576d5f24/README.md#L88-L106) describes the one-second units used by `minicpm_ft/mcpmft/`, built on `MiniCPM-o 4.5`. The [paper's §§3.2.1 and 3.3.2](https://arxiv.org/html/2609.08977v3) and the Chapter 20/21 teaching kernel use three control values, wrap tool calls in special tokens and let text length $N_t$ vary by chunk, including zero. The release uses the following conventions.

1. **1-second causal input**: Concatenate 1 s video frame, 1 s audio chunk, and optional active task context.
2. **Control-first token**: Emit the gating primitive first (`listen`, `speak`, `interrupt`, or `tool`).
3. **Conditional payload.** A `speak` unit aligns eight text tokens with 50 S3 speech tokens. A `tool` unit carries a structured task operation.

- **Control-first decoding.** Count `tool` as a control value when inspecting a release trace. For the Chapter 21 exercise, count only `listen`, `speak` and `interrupt`, and record tool calls separately.
- **Two-stage training and deployment (`detached_talker.py`, `freeze.py`, `s3_target.py`).** Train the LLM and audio projector first, weighting the interaction-control loss by **1.5**. Then freeze the Thinker and train the TTS projector and decoder on aligned S3 targets. The release template assigns GPU 0 to the Thinker, GPU 1 to the detached Talker and GPU 2 to managed `faster-whisper-large-v3` ASR.
- **Zero-external-memory task slate (`context_slate`)**: Retains up to **128 history units** and **1,500 prior context tokens** (16,384-token training filter without truncation), maintaining active background task summaries directly on the live context slate without calling an external memory LM.

<a name="sec-4-2"></a>

### 4.2 Three-Primitive Forebrain Contract, `TaskLedger` Fencing Anatomy, and Stdio MCP (`[A-Source Verified]`)

The central concurrency-safety primitive inside `gander_runtime/gander_runtime/` is **Execution-Generation Fencing** in `supervision.py`. The 24-line anatomy below shows how it eliminates stale race-condition broadcasts after user barge-in redirects:

```python
# Source anatomy: gander_runtime/supervision.py (TaskLedger Execution-Generation Fencing)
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
        return 1  # Issue generation-1 token and dispatch background cerebrum asynchronously

    def task_send_main_redirect(self, task_id: str) -> int:
        # User barges in to redirect: bump generation immediately so in-flight old callbacks expire
        self.tasks[task_id].generation += 1
        return self.tasks[task_id].generation

    def try_deliver_worker_event(self, task_id: str, event_gen: int, spoken_text: str) -> str | None:
        # Fence check before delivery: late events from prior generations drop silently
        if event_gen != self.tasks[task_id].generation:
            return None  # STALE_EVENT_DROPPED
        return spoken_text
```

This sketch checks the main generation only. Also check the task key and terminal state before delivery. In Chapter 21's teaching `GanderTaskLedger`, save the generation at dispatch. After a redirect, call `request_permission(tid, prompt, run_generation=event_gen)` with that saved value. Missing and stale generations both fail. Pass the returned ID to `task_resolve` as `request_id`.

Responsibilities across the 26 Python runtime modules split cleanly as follows:

| Source Module | Verified Scale & Key Classes | Core Voice Agent Failure Solved |
| :--- | :--- | :--- |
| `lean_realtime.py`<br>`lean_control.py` | Minimal 3-primitive forebrain API:<br>`task_start`, `task_send`, `task_resolve` | Cerebellum issues only three structured actions: `task_start` spawns background work; `task_send` supports `mode=main` (steer active execution) or `mode=fork` (read-only side question); `task_resolve` cancels or approves gated actions, bound deterministically to `ActiveTask` |
| `supervision.py`<br>`gateway.py` | `TaskLedger` (2,117 lines)<br>Runtime gateway (4,932 lines)<br>`InteractionBroker` | Structures state into `Projects / Tasks / Runs / Worker Events / Deliveries` with execution-generation fencing to drop late stale callbacks after barge-in redirects |
| `coordination.py`<br>`codex_coordinator.py` | Policy coordination layer (1,491 + 1,065 lines) | Optional coordinator mode governing spoken progress updates and user approval via `NotifyPolicy`, `AskPolicy`, `AuthorityPolicy`, and `DeliveryPolicy` |
| `asr_process.py`<br>`media_timeline.py`<br>`screen.py` | `AudioCaptureTimeline`<br>`LatestScreenFrameBuffer`<br>`ScreenFrameRateGate` | **Dual-track trusted binding**: cerebellum listens to raw waveforms for pauses and barge-in while managed `faster-whisper-large-v3` feeds accurate transcripts to the cerebrum, timestamp-binding the latest camera/screen frames to each turn |
| `providers/codex.py`<br>`worker_tool_router.py`<br>`worker_tools_mcp.py` | Pluggable cerebrum + dependency-free Stdio MCP tool server | Background cerebrum (e.g., `codex app-server --stdio`) invokes three vendor-neutral pull tools through an authenticated router: `context_fetch` (turns/artifacts/frames on demand), `memory_search`, and `share` (pushes verified milestones back to live speech) |

Full benchmark scores for `Gander` on **Full-Duplex-Bench v2/v3** (`arXiv:2510.07838` / `arXiv:2604.04847`), Daily-Omni, and WorldSense are maintained in Chapters 20–21 and [Handbook 06](06_benchmarks_errata_and_licenses.md#sec-2-1). Below is the recommended 3-GPU isolated launch topology:

![Gander dual-brain coordination, TaskLedger generation fencing, and Stdio MCP topology](../../../../figures_en/svg/svg_arch_hb04_gander_taskledger_mcp_arch.svg)

The diagram traces `Gander`'s non-blocking dual-brain dataflow end to end. Live 16 kHz audio and 1 FPS video feed `lean_realtime.py` for the 1 Hz causal spoken cerebellum, while a parallel branch runs `asr_process.py` to deliver accurate transcripts to the `codex app-server` background cerebrum. Between them, the 2,117-line `TaskLedger` enforces execution-generation fencing (`event_gen == active.gen_id ?`) so background updates and dependency-free `worker_tools_mcp.py` Stdio MCP callbacks reach spoken output only after passing generation checks via `task_resolve` or `share`.

> **Failure boundary**: Allowing the background cerebrum to push text straight to TTS around the `TaskLedger` fence—or omitting `request_id` and active-generation checks during `task_resolve` approvals—lets stale tasks speak over redirected topics or approve obsolete high-risk actions.

```bash
# Isolated skeleton: Gander 3-GPU deployment (GPU 0 Thinker / GPU 1 detached Talker / GPU 2 ASR)
git clone https://github.com/Omni-Interaction-Gander/Omni-Interaction-Agent.git ~/src/gander
CUDA_VISIBLE_DEVICES=0 python -m gander_runtime.thinker_worker --port 9001 &
CUDA_VISIBLE_DEVICES=1 python -m gander_runtime.talker_worker  --port 9002 &
CUDA_VISIBLE_DEVICES=2 python -m gander_runtime.asr_process    --model faster-whisper-large-v3 --port 9003 &
python -m gander_runtime.gateway --thinker 127.0.0.1:9001 --talker 127.0.0.1:9002 --asr 127.0.0.1:9003
```

<a name="sec-4-3"></a>

### 4.3 2026 Neural Full-Duplex, Speculative Listening, and Acoustic Front-End Recipes (`[B-Official Docs and Paper]`)

Beyond 1 Hz unit-slicing, 2025–2026 neural full-duplex models and acoustic front-ends achieved major gains in visual coupling, non-blocking tool streams, playback anchoring, and zero-retraining acceleration (formal equations in Chapters 19–20 and 22):

| System / Mechanism & Paper | Repo / License Boundary | Core Architecture & Measured Metrics | Engineering Takeaways |
| :--- | :--- | :--- | :--- |
| **MoshiVis**<br>`arXiv:2503.15633` | [`kyutai-labs/moshi`](https://github.com/kyutai-labs/moshi) ecosystem (MIT/Apache code; CC-BY-4.0 weights) | Couples a PaliGemma vision encoder to Moshi via lightweight gated cross-attention adapters | Enables live vision-speech dialogue without breaking Moshi's 80 ms duplex clock |
| **DuplexSLA**<br>`arXiv:2605.20755` | Research design (7B `Step-Audio-2-mini` base) | Shared **160 ms chunk clock** unifying 3 channels: user audio, assistant audio, and rate-limited textual action channel ($\le 10$ tok/chunk) | `DuplexSLA-Bench` **85.56% tool acc @ 0.64 s** (4.3× faster than cascade 2.77 s); **98.33%** backchannel acc |
| **AdaptDuplex**<br>`arXiv:2609.29217` | Research design (extends `Qwen3-Omni`) | Exposes listen/speak/backchannel/reasoning actions as protocol tokens for **training-free runtime logit-bias steering** | FDB-v1 interruption TOR **0.985 @ 0.131 s**; HumDial-FDBench **69.6–72.9** |
| **Self-Listening**<br>`arXiv:2609.05592` | `LoopSpeech` ecosystem (`Qwen2.5-Omni-7B` base) | Feeds the model's **actually played** audio waveform back into its input timeline | Closes the asynchronous anchoring gap natively: `AnchorSpeech` rises **7.8% → 73.0%** |
| **Speculative Listening**<br>`arXiv:2611.06982` | Research design (CUHK-SZ / Amphion) | Exploits the Silence Hypothesis (new audio leaves **95.3%** of chunk outputs unchanged, and 88% of divergences occur at the first token) to pre-draft during listen slots with cross-chunk runner-up verification | Zero-retraining **2.6×–2.8×** speak-chunk and up to **23.4×** tool-chunk speedup; **-73%** decode delay (74–241 ms) |
| **DTLN-aec** & **DeepFilterNet 3**<br>`2010.14337` / `2305.08227` | [`breizhn/DTLN-aec`](https://github.com/breizhn/DTLN-aec) (**MIT**); [`Rikorose/DeepFilterNet`](https://github.com/Rikorose/DeepFilterNet) (MIT/Apache) | `DTLN-aec`: dual-signal LSTM neural AEC; `DeepFilterNet 3`: ultra-low-latency ERB perceptual deep-filtering denoiser | Cascades cleanly with WebRTC AEC3 in real time on Raspberry Pi or laptop CPUs (see generative SE hallucination bounds in [`fig162`](../../../../figures_en/fig162_ch15_gen_se_hallucination_urgent.png)) |

> **License Alert (Open Full-Duplex Weights)**: `NVIDIA NemotronLabs VoiceChat (11B)` (`arXiv:2609.21967`) uses the **OpenMDW License Agreement v1.1**, which is distinct from `PersonaPlex`'s NVIDIA Open Model License; review terms separately prior to commercial deployment.

---

<a name="sec-5"></a>

## 5. Cloud Serving Engines, Flow Distillation, and Heterogeneous Quantization CLI (`[B-Official Docs and Paper]` / `[C-Isolated GPU Recipe]`)

**Version check, 2026-12-15.** [vLLM 0.35.0](https://github.com/vllm-project/vllm/releases/tag/v0.35.0) is a final release. The corresponding [vLLM-Omni 0.35.0rc1](https://github.com/vllm-project/vllm-omni/releases/tag/v0.35.0rc1) shipped on December 12 as a release candidate. The recipes below pin both projects to 0.34.0. Record resolved dependencies and GPU drivers, then test upgrades in isolation. Chapter 22 gives historical benchmarks. Those numbers do not measure these releases.

<a name="sec-5-1"></a>

### 5.1 Five Production Cloud Serving Engines and Launch Recipes (`[B-Official Docs and Paper]` / `[C-Isolated GPU Recipe]`)

| Engine & Official Repo | Core Architecture & Multimodal Support | Latency / Concurrency Profile (see Ch. 22 & HB-06) | Best Fit |
| :--- | :--- | :--- | :--- |
| **[vllm-project/vllm](https://github.com/vllm-project/vllm)** (Apache-2.0) | Core high-throughput engine with native multimodal audio inputs and `/v1/audio/transcriptions` | Natively serves `Whisper`, `Qwen2-Audio`, [`Voxtral-Mini-4B-Realtime`](https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602), `Ultravox`, and `Gemma` audio-language models | Single-stage audio understanding, streaming ASR, and standard OpenAI audio APIs |
| **[vllm-project/vllm-omni](https://github.com/vllm-project/vllm-omni/releases/tag/v0.34.0)** (Apache-2.0) | Independent stages with duplex sessions pinned to a replica group across nodes | Test interruption and resumption with Haru-4B. Measure Ming-3.0-TTS Tiny streaming synthesis separately | Multistage serving and duplex session scaling |
| **[sgl-project/sglang-omni](https://github.com/sgl-project/sglang-omni)** (Apache-2.0) | Separate scheduling and transport with stage-specific backends | Track reusable prefix length and hit rate. Check session history after interruption | Multi-turn audiovisual dialogue and streaming speech generation |
| **[vox-serve/vox-serve](https://github.com/vox-serve/vox-serve)**<br>`arXiv:2602.00269` | Spatial GPU **SM partitioning** + **three-urgency async lanes** protecting first packets and playback deadlines | High-density single-H100 serving under strict 200 ms TTFA SLO and zero playback stalls | Single-GPU or small-cluster SpeechLM serving with tight TTFA SLOs |
| **[NVIDIA/TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM) + Triton** | Compiled C++/CUDA kernel fusion + Triton Decoupled gRPC and BLS zero-copy GPU handoffs | Ultra-high Whisper-v3-turbo batch RTFx; low first-packet latency on CosyVoice 2 with `use_spk2info_cache` | Latency-critical private enterprise deployments of fixed ASR/TTS models |

```bash
# Run the two recipes separately in environment A. Check versions before starting a service.
python -c "from importlib.metadata import version as v; print(v('vllm'), v('vllm-omni'))"
CUDA_VISIBLE_DEVICES=0 VLLM_DISABLE_COMPILE_CACHE=1 vllm serve mistralai/Voxtral-Mini-4B-Realtime-2602 --compilation_config '{"cudagraph_mode":"PIECEWISE"}' --port 8090

# Recipe 2 uses the bundled two-GPU CUDA profile on one host. One command launches all three stages.
CUDA_VISIBLE_DEVICES=0,1 vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct \
  --omni --port 8091

# In a second terminal, probe reachability and model registration. Neither probe measures time to first audio.
curl --fail --silent --show-error http://127.0.0.1:8091/health
curl --fail --silent --show-error http://127.0.0.1:8091/v1/models
# Use a controlled development environment for both service ports.
```

> Follow the [0.34.0 launch example](https://docs.vllm.ai/projects/vllm-omni/en/v0.34.0/user_guide/examples/online_serving/qwen3_omni/). Check the [device map](https://github.com/vllm-project/vllm-omni/blob/v0.34.0/vllm_omni/deploy/qwen3_omni_moe.yaml) for stage 0 on device 0 and stages 1 and 2 on device 1. Platform overrides can change placement. Use `--deploy-config` for custom deployments. Check the [resolved profile](https://docs.vllm.ai/projects/vllm-omni/en/v0.34.0/configuration/stage_configs/). Any `model_runner: v1` stage prevents startup. Time a real request and distinguish the first decodable audio chunk from actual playback.

<a name="sec-5-2"></a>

### 5.2 Heterogeneous Quantization Rules, CLI Recipes, and Few-Step Flow Distillation Anchors (`[B-Official Docs and Paper]` / `[C-Isolated GPU Recipe]`)

Enforce three precision boundaries across audio subsystems (detailed ablations in Chapter 22 `§22.4`):

1. **Thinker backbone—audit non-lexical speech tasks**: Geng et al., ***Text Scores Do Not Establish Performance on Lexically Non-Diagnostic Speech Tasks*** (`arXiv:2609.26823v2`), exposed a lexical blindspot on `Qwen2-Audio`: 6-bit and 7-bit FLEURS translation differences have 95% CIs including zero (`-0.13` and `-0.05 chrF`), yet 6-bit RAVDESS emotion accuracy drops significantly by **`-3.71 pp`** ($p = 0.0148$), and same-budget controls do not identify the selected allocation as best. Keep `FP8`/`INT8` as the lossless default and run paralinguistic regressions before adopting lower bit-widths (`E14-08`).
2. **Audio encoder—hold `W4A8` / dynamic `INT8`**: Avoid `W4A4` or aggressive static PTQ on Conformer/Whisper encoders (`arXiv:2203.15952`, `arXiv:2511.08093`).
3. **Codec decoder & vocoder—keep final layers FP32**: Per `T-Mimi` (`arXiv:2601.20094`), quantize early blocks to INT8 while keeping the last two transformer layers and waveform output head in FP32 to prevent all-INT4 metallic buzz.

```bash
# CLI 1: Heterogeneous GGUF quantization (LLM to Q4_K_M, audio tower kept at Q8_0 / FP16)
./build/bin/llama-quantize minicpmo45-llm-f16.gguf minicpmo45-llm-q4_k_m.gguf Q4_K_M
./build/bin/llama-quantize minicpmo45-apm-f16.gguf minicpmo45-apm-q8_0.gguf Q8_0
```

Save CLI 2 below as `quantize_codec_decoder.py` and run `python3 quantize_codec_decoder.py` inside the `omni-serving-cuda` venv to quantize early blocks to INT8 while holding the last two decoder layers and waveform head in FP32:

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

**Few-Step Flow Distillation Pointers (Chapter 22 `§22.4.3`)**: Distilling 10–32 step CFM/diffusion vocoders or TTS down to 1–4 steps follows three anchors:

- **`Consistency Flow Matching`** (`arXiv:2407.02398`): velocity self-consistency on straight flow trajectories;
- **`Align Your Flow`** (`arXiv:2506.14603`): NVIDIA continuous-time flow-map distillation;
- **`DMD2`** (`arXiv:2405.14867`): improved Distribution Matching Distillation powering `DMOSpeech 1/2` (`2410.11097` / `2507.14988`).

![Heterogeneous quantization, few-step distillation, pruning, and three edge runtime stacks](../../../../figures_en/svg/svg_arch_hb04_quant_distill_edge_stacks.svg)

The diagram connects model compression to heterogeneous edge runtimes across two layers. The upper layer links `QuaRot`/`KIVI` outlier-resistant quantization (enforcing the `sm_80` no-native-FP8 rule), `IntMeanFlow` and distribution-matching 1–4 NFE distillation, and `SPAR-K` periodic full-depth KV resets. The lower layer compares `ExecuTorch` (guarding mobile NPUs against silent CPU fallback), `mlx-audio` (native Apple Silicon unified memory), and `LiteRT` / browser execution (zero-install local inference), converging on vocoder Overlap-Add synthesis for click-free audio.

> **Failure boundary**: Enabling native FP8 on Ampere `sm_80` GPUs raises hardware errors immediately, while unguarded edge compilation that silently falls back to CPU pushes mobile `RTF` above `1.0` and triggers rapid thermal throttling.

<a name="sec-5-3"></a>

### 5.3 `E→P→D` Three-Stage Decoupled Serving, BLAKE3 `int16` Prefix Caching, and 5-Step Atomic Rollback (`[B-Official Docs and Paper]` / `[C-Isolated GPU Recipe]`)

Text-only LLMs stop at `P–D` (Prefill–Decode) disaggregation, whereas omni voice serving adds a compute-heavy convolutional and local-attention **Encode stage (`E`)**. Keeping `E`, `P`, and `D` serialized on one stream lets a single `120 s` voice memo (`1,500–3,000` audio frames) stall 31 concurrent `80 ms` full-duplex calls by `185 ms` (see [Chapter 22 `§22.2–§22.3`](../../../../chapters_en/22_streaming-serving-quant-rollback.md#sec-22-2)). Production systems upgrade to **`E → P → D` physical separation** while controlling inter-stage hidden-state bandwidth and prefix-cache determinism:

$$
\mathrm{BW}_{\mathrm{hid}} = B \cdot f_r \cdot d_{\mathrm{think}} \cdot b_h, \qquad
\mathrm{BW}_{\mathrm{id}} = B \cdot f_r \cdot 4, \qquad
\frac{\mathrm{BW}_{\mathrm{hid}}}{\mathrm{BW}_{\mathrm{id}}} = \frac{d_{\mathrm{think}} \cdot b_h}{4}
\tag{H4-1}
$$

Here, $B$ denotes concurrent call count, $f_r$ is the audio feature frame rate, $d_{\mathrm{think}}$ is the Thinker hidden width, $b_h$ is element width in bytes (`2 B` for BF16), and $\mathrm{BW}_{\mathrm{hid}}$ and $\mathrm{BW}_{\mathrm{id}}$ compare continuous hidden-state transport against 4-byte token IDs. At $d_{\mathrm{think}} = 4{,}096$ and $b_h = 2$, hidden-state traffic expands **`2,048×`** over discrete IDs, so `E → P → D` handoffs must run over zero-copy SHM, NVLink/NCCL, or RDMA (`vLLM-Omni OmniConnector`, `SGLang-Omni`, or `vox-serve` `100/32 SM` spatial partitioning) rather than HTTP/JSON. Meanwhile, the `E` pool retains an **`18.0 MiB`** per-stream causal-conv and sliding-window ring state (`0.56 GiB` across 32 streams), keeping WER at `5.1%` instead of collapsing to `13.6%` under stateless `200 ms` slicing.

**BLAKE3 `int16` Audio Prefix Caching**: Floating-point resampling and STFT reductions introduce `1e-6` cross-batch drift; hashing raw `float32` waveforms or hidden states drives Prefix Cache hit rates to `0%`. Normalize ingress audio to deterministic **`int16` PCM** and compute chained **`BLAKE3`** digests across `block_size = 16` audio-token physical blocks (paired with `Pinned Anchor`, `Frozen Summary`, and `Live Audio Tail` tiers) so shared prompts reuse pages with zero cross-session bleed:

```python
# Deterministic int16 PCM chained BLAKE3 audio prefix-cache keying (pip install blake3 in isolated venv)
import hashlib
import numpy as np

try:
    from blake3 import blake3 as _hash_fn
except ImportError:
    _hash_fn = hashlib.sha256  # Seamless fallback when blake3 is absent


def compute_chained_audio_block_hashes(
    pcm_int16: np.ndarray,
    system_prefix_hash: bytes,
    samples_per_block: int = 20480,  # e.g., 1.28 s @ 16 kHz = 16 audio tokens at 12.5 Hz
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

**`< 15 ms` 5-Step Atomic Barge-In Rollback (3:1 Gated DeltaNet Compatible)**: In 32-layer hybrid backbones (24 Gated DeltaNet layers plus 8 full GQA layers), recurrent state matrices are non-invertible and cannot be sliced backward like KV caches. Retaining $K_{\mathrm{snap}} = 8$ ring snapshots every `500 ms` (covering a `4.0 s` barge-in window) keeps 32-stream 60-minute state memory bounded by:

$$
M_{\mathrm{hybrid}} = M_{\mathrm{GQA}}^{(8\mathrm{L})} + M_{\mathrm{DeltaNet}}^{(24\mathrm{L},\, K_{\mathrm{snap}})}, \qquad
M_{\mathrm{DeltaNet}} = B_{\mathrm{batch}} \cdot L_{\mathrm{lin}} \cdot H \cdot d_k \cdot d_v \cdot b_s \cdot K_{\mathrm{snap}}
\tag{H4-2}
$$

Here, $B_{\mathrm{batch}} = 32$ streams, $L_{\mathrm{lin}} = 24$ recurrent layers, $H = 16$ heads, $d_k = d_v = 128$, $b_s = 2\ \mathrm{B}$ (BF16), and $K_{\mathrm{snap}} = 8$ snapshots yield exactly `96.00 MiB/stream` (`3.00 GiB` total across 32 streams; combined with `24.00 GiB` for 8L GQA, `27.00 GiB` cuts full 32L GQA `96.00 GiB` by `3.56×`). Upon receiving client `played_ms` (mapped to token step $t_{\mathrm{target}}$), execute five atomic steps:

1. **Step 1 (Abort & lock boundary)**: Call `abort(req_id)` to detach the request from Continuous Batching and freeze target step $t_{\mathrm{target}}$.
2. **Step 2 (Truncate KV pages & decrement refcounts)**: Return full PagedAttention blocks beyond $t_{\mathrm{target}}$ to the free pool, trim the partial tail `slot_len`, and decrement RadixTree prefix refcounts.
3. **Step 3 (Select nearest recurrent snapshot)**: Locate the latest ring snapshot $t_{\mathrm{snap}} \le t_{\mathrm{target}}$.
4. **Step 4 (Replay short residual delta)**: Restore $\mathbf{S}_{t_{\mathrm{snap}}}$ and replay only $(t_{\mathrm{snap}}, t_{\mathrm{target}}]$ (`< 500 ms`), avoiding a `4.8 s` full 60-minute recompute.
5. **Step 5 (Purge stale snapshots & WOLA fade-out)**: Discard snapshots beyond $t_{\mathrm{target}}$, flush Thinker→Talker queues, apply a `5–10 ms` cosine fade-out on the vocoder, and resume the new turn.

<a name="sec-5-4"></a>

### 5.4 Four Mandatory Audio Quantization Degradation Probes (Paired with `r08`) (`[A-Source Verified]` / `[B-Official Docs and Paper]`)

Checking WER or perplexity alone lets flattened tones, smeared fricatives, blunted emotion, and low-SNR hallucinations slip into production. Gate every quantized, distilled, or edge-exported checkpoint on all four mandatory audio probes (aligned with [Chapter 22 `§22.4.2`](../../../../chapters_en/22_streaming-serving-quant-rollback.md#sec-22-4-2) and [`codes/recipes/r08_codec_vocoder_hetero_quant.py`](../../../../codes/recipes/r08_codec_vocoder_hetero_quant.py)):

$$
G_{\mathrm{quant}} = \mathbb{I}\!\left[\Delta \mathrm{RMSE}_{f_0} \le 5\ \mathrm{Hz}\right] \cdot
\mathbb{I}\!\left[\Delta \mathrm{HF}_{4\text{--}7.5\mathrm{k}} \le 1.5\ \mathrm{dB}\right] \cdot
\mathbb{I}\!\left[\Delta \mathrm{SER} \le 1.0\ \mathrm{pp}\right] \cdot
\mathbb{I}\!\left[\Delta \mathrm{Hallu}_{\mathrm{lowSNR}} \le 1.0\ \mathrm{pp}\right]
\tag{H4-3}
$$

Here, $\Delta \mathrm{RMSE}_{f_0}$ measures tonal pitch-contour error growth, $\Delta \mathrm{HF}_{4\text{--}7.5\mathrm{k}}$ measures `4–7.5 kHz` sibilant energy deviation, $\Delta \mathrm{SER}$ measures sarcasm and emotion accuracy drop, and $\Delta \mathrm{Hallu}_{\mathrm{lowSNR}}$ measures low-SNR insertion-hallucination growth; promotion requires $G_{\mathrm{quant}} = 1$.

| Mandatory Probe | Acceptance Metric & Pass Threshold | Root Failure & `r08` Measured Verification |
| :--- | :--- | :--- |
| **Probe 1: Tonal $f_0$ Distortion & Long-Stream Drift** | Mandarin tone $f_0$ RMSE delta `<= 5 Hz`; `60 s` streaming export cosine vs. FP32 `>= 0.999` | Accumulated low-bit state drift flattens pitch contours over long sessions |
| **Probe 2: High-Frequency Fricative `4–7.5 kHz` Retention** | Vocoder `4–7.5 kHz` roll-off `<= 1.5 dB`; code-switched `MER` delta `<= +0.3 pp` | `r08` probe shows naive INT4 `4–8 kHz` LSD collapses to **`59.211 dB`**, while protecting `5%` low-frequency outlier channels plus FP32 final two layers cuts LSD to **`11.660 dB`** (`2.69×` compression) |
| **Probe 3: Paralinguistic Emotion & Silence Buzz** | Sarcasm/emotion drop `<= 1.0 pp`; speaker `ΔEER <= +0.10 pp`; silence floor rise `<= 2.0 dB` | Catches `Qwen2-Audio` 6-bit lexical blindspot (`-3.71 pp` RAVDESS) and `Snake` metallic buzz |
| **Probe 4: Low-SNR Hallucination & 15 min Thermal Steady State** | Low-SNR (`0–5 dB`) hallucination growth `<= +1.0 pp`; mobile `15 min` `P95 RTF < 0.85` | Coarse low-bit boundaries trigger autoregressive noise inserts and NPU thermal throttling |

---

<a name="sec-6"></a>

## 6. Six Edge Export Chains Playbook and Single-Source Dashboard Pointer (`[B-Official Docs and Paper]` / `[C-Isolated GPU Recipe]`)

> **Single-Source Dashboard**: Quantization traits, hardware backends, and four-layer license boundaries across nine edge and mobile audio/omni runtimes (`whisper.cpp`, `llama.cpp`, `faster-whisper`, `mlx-audio`, `LiteRT-LM`, `sherpa-onnx`, `ExecuTorch`, `MNN`, `transformers.js`) live canonically in the interactive **[Ecosystem Dashboard (`ecosystem.html`)](../../../../site_en/ecosystem.html#tab-ops)** (auto-rendered from [`SOURCES.lock.json`](../SOURCES.lock.json) Cat 5 and [`reports/snapshots/2026-12.json`](../../../../reports/snapshots/2026-12.json)) and **[HB-06](06_benchmarks_errata_and_licenses.md#sec-3-3)** (edge TTS license alerts in `L16`/`L22`).

To deploy offline across single-card servers, laptops, phones, and browsers, follow the **six edge export chains** summarized below (theoretical comparison in [Chapter 22 `§22.5`](../../../../chapters_en/22_streaming-serving-quant-rollback.md#sec-22-5)):

| Edge Export Chain | Target Hardware & Typical Models | Key Export Command / Graph Gate | Quantization Split & First Red Line |
| :--- | :--- | :--- | :--- |
| **1. `ONNX Runtime`** | CPU / DirectML / CoreML (`Parakeet-TDT`, `Zipformer`, `Silero/TEN-VAD`, `ReDimNet2`) | `torch.onnx.export(..., opset_version=17)` with explicit streaming cache I/O (matches `r04` 5-in/5-out contract); replace complex STFT with real matmuls | Dynamic INT8 / QDQ on encoders; verify streaming-vs-offline parity `max_abs_diff < 1e-5` |
| **2. `TensorRT sm_80 FP32/BF16`** | NVIDIA `1×A800-80GB (sm_80)`, Jetson Orin/Thor (`DiariZen`, `ReDimNet2`, vocoders) | `trtexec --fp16/--bf16` with `OptimizationProfile(min,opt,max)` + **CUDA IO Binding**; keep `LayerNorm/GroupNorm/Pow` in FP32 allowlist | **Forbid native FP8 and `cu130` on `sm_80`**; keep speaker models (`r05`) in `FP32 / TF32` (`cosine >= 0.9995`) |
| **3. `ExecuTorch`** | iOS / Android `<= 3 GiB` RAM (`T-Mimi`, compact speech models) | `torch.export` → `to_edge_transform_and_lower` to XNNPACK / CoreML / QNN / Vulkan delegates | Hold final two vocoder blocks in FP32 (`T-Mimi`); assert zero silent NPU-to-CPU fallback (`RTF < 1`) |
| **4. `MLX`** | Apple Silicon Macs (M1–M4 `16–128 GiB` unified memory, `mlx-audio`) | Run `mlx_audio.server --host 127.0.0.1 --port 8090 --vad-model mlx-community/silero-vad` in isolated venv; pre-warm Metal shaders to eliminate 2 s cold start | `tok/s ≈ 0.75 × BW / Active_GiB`; 4-bit `group=64` LLM backbone with `FP16` acoustic front-end and codec |
| **5. `llama.cpp / whisper.cpp`** | PC / Mac / single GPU (`llama.cpp-omni`, `MiniCPM-o 4.5`, `Whisper`) | Five-GGUF split (§3.1) + `-DENABLE_COREML=ON` ANE vision offload + three-thread async ring queues | `Q4_K_M / Q6_K` LLM, `F16 / Q8_0` APM and vocoder; always call `llama_memory_seq_add(-n_discard)` after eviction |
| **6. `WebGPU / WASM`** | Zero-install desktop/mobile browsers (`transformers.js`, `onnxruntime-web`, `Moonshine`) | Cache sharded weights in IndexedDB + `AudioWorklet` + `SharedArrayBuffer` (paired with §7.3 Chromium AEC fix) | Cap browser VRAM under `1–2 GiB` to prevent tab OOM; enable SIMD + threads (COOP/COEP headers) on WASM fallback |

---

<a name="sec-7"></a>

## 7. Voice Agent Blueprints, MCP, Voice RAG, and Automated QA (`[B-Official Docs and Paper]` / `[C-Isolated GPU Recipe]`)

Half of Voice Agent reliability sits outside the neural model—in transport, semantic endpointing, MCP tools, voice RAG, and client acoustics. Client acoustic traps (`AudioWorklet`, Bluetooth HFP, iOS `VoiceProcessingIO`, PSTN G.711), the 4-tier QA pyramid, and memory latency-hiding patterns live in [Chapter 21](../../../../chapters_en/21_voice-agents-frameworks-edge-cases.md); below are runnable blueprints.

<a name="sec-7-1"></a>

### 7.1 `LiveKit Agents`, `Pipecat + Smart-Turn v3`, and `Kyutai Unmute` Blueprints (`[C-Isolated GPU Recipe]`)

Check turn-detector and framework licenses together before selecting an orchestrator:

- **`livekit/agents`** is Apache-2.0, but **`livekit/turn-detector`** uses the **LiveKit Model License**, which restricts execution to inside LiveKit Agents and prohibits extraction into third-party frameworks.
- Check the framework, endpoint detector and hosted services separately. Open-source terms for Pipecat and Smart-Turn do not cover Daily, Deepgram, OpenAI or Cartesia services.
- **`TEN-framework` / `TEN-VAD`** adds **non-OSI restrictions** atop Apache-2.0 (barring end-user device deployment and Agora competitive use); clear with legal counsel or use `silero-vad` (MIT).

#### Blueprint A. LiveKit Agents 1.9.3 with server-side turn detection

```python
from dotenv import load_dotenv
from livekit import agents
from livekit.agents import Agent, AgentServer, AgentSession, TurnHandlingOptions
from livekit.plugins import openai
# Set LIVEKIT_URL, LIVEKIT_API_KEY, LIVEKIT_API_SECRET and OPENAI_API_KEY in the environment.

load_dotenv()
server = AgentServer()


@server.rtc_session()
async def entrypoint(ctx: agents.JobContext):
    await ctx.connect()
    session = AgentSession(
        llm=openai.realtime.RealtimeModel(model="gpt-realtime-2.1"),
        turn_handling=TurnHandlingOptions(turn_detection="realtime_llm"),
        # The realtime model alone commits turns.
    )
    await session.start(
        room=ctx.room,
        agent=Agent(instructions="You are a concise voice assistant."),
    )
    await session.generate_reply(instructions="Greet the user warmly.")


if __name__ == "__main__":
    agents.cli.run_app(server)
```

> [LiveKit Agents 1.9.3](https://github.com/livekit/agents/releases/tag/livekit-agents@1.9.3) shipped on December 14. These [turn options](https://docs.livekit.io/reference/agents/turn-handling-options/) select the realtime model's own detector. A text-based replacement requires streaming transcripts and coordination with automatic server replies. Test a sentence with a pause and verify that the user turn commits once. Preserve separate test tracks before multichannel input is mixed into a mono STT or VAD stream.

#### Blueprint B. Pipecat 1.18.0 and Smart-Turn v3

Configure VAD and turn-end strategies on the [Pipecat 1.18.0 user aggregator](https://github.com/pipecat-ai/pipecat/blob/v1.18.0/src/pipecat/processors/aggregators/llm_response_universal.py#L138-L203). Short silences are candidates for Smart-Turn to evaluate. [PipelineWorker](https://github.com/pipecat-ai/pipecat/blob/v1.18.0/src/pipecat/pipeline/worker.py) and [WorkerRunner](https://github.com/pipecat-ai/pipecat/blob/v1.18.0/src/pipecat/workers/runner.py) manage the pipeline.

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
    # The transport supplies audio. The user aggregator detects turn endings.
    transport = DailyTransport(
        room_url,
        token,
        "SmartTurnBot",
        DailyParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            # Configure VAD downstream in the user aggregator.
        ),
    )
    # 2) Local 8 MB ONNX semantic analyzer separates thinking pauses from true utterance completion
    strategies = UserTurnStrategies(
        stop=[TurnAnalyzerUserTurnStopStrategy(turn_analyzer=LocalSmartTurnAnalyzerV3())]
    )
    context = LLMContext(messages=[{"role": "system", "content": "Be helpful and concise."}])
    params = LLMUserAggregatorParams(user_turn_strategies=strategies, vad_analyzer=SileroVADAnalyzer(params=VADParams(stop_secs=0.2)))
    agg = LLMContextAggregatorPair(context, user_params=params)
    # 3) Wire the unidirectional async frame pipeline across 7 processor nodes
    pipeline = Pipeline([
        transport.input(),
        DeepgramSTTService(api_key=os.getenv("DEEPGRAM_API_KEY")),
        agg.user(),            # Aggregate user transcript + Smart-Turn v3 commit decision
        OpenAILLMService(api_key=os.environ["OPENAI_API_KEY"], settings=OpenAILLMService.Settings(model=os.environ["OPENAI_MODEL"])),
        CartesiaTTSService(api_key=os.environ["CARTESIA_API_KEY"], settings=CartesiaTTSService.Settings(voice=os.environ["CARTESIA_VOICE_ID"])),
        transport.output(),
        agg.assistant(),       # Log assistant turns downstream; pair with client played_ms rollback to avoid phantom context
    ])
    worker = PipelineWorker(pipeline, params=PipelineParams(enable_metrics=True))
    await WorkerRunner().run(worker)


if __name__ == "__main__":
    asyncio.run(main(os.environ["DAILY_ROOM_URL"], os.environ["DAILY_TOKEN"]))
```

> **Run and verify.** Supply a Daily room URL and token, along with credentials for Deepgram, OpenAI and Cartesia. Set `OPENAI_MODEL` and `CARTESIA_VOICE_ID` to resources available to your account. Interrupt a reply and compare the `agg.assistant()` record with client-reported `played_ms`. An empty output queue can still leave audio on the device. Roll back to the played prefix and isolate late results from the previous turn, as in [HB-07](07_capstone_voice_agent_and_omni_sft.md#ws-01) §2.1 and §3.1.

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

<a name="sec-7-2"></a>

### 7.2 Model Context Protocol (MCP) for Voice Agents (`[B-Official Docs and Paper]` / `[C-Isolated GPU Recipe]`)

[`modelcontextprotocol/python-sdk`](https://github.com/modelcontextprotocol/python-sdk) (**MIT**) standardizes dynamic tool and resource discovery across voice frameworks without bespoke JSON wrappers. Three major ecosystems support native MCP wiring:

- **OpenAI Realtime Remote MCP**: Pass `{"type": "mcp", "server_label": ..., "server_url": ...}` inside `session.update` `tools`; the server tracks `mcp_list_tools.in_progress` / `completed` and executes tools server-side asynchronously.
- **LiveKit Agents Native MCP**: Attach Streamable HTTP or SSE endpoints directly via `AgentSession(..., mcp_servers=[mcp.MCPServerHTTP(url=...)])`.
- **Pipecat MCP**: Use `MCPClient` and `pipecat-ai-mcp-server` to register remote tools into `LLMContext` and `ToolsSchema` with full barge-in cancellation support.

Run the local fixture in a separate environment with `mcp==1.27.0` and `python-dotenv`. Put `MCP_SERVER_URL=http://127.0.0.1:8765/mcp` in the same local `.env` as HB-07 §2.1. Save the example as `orders.py` there and run `python orders.py`. The remote HTTPS configuration below is a separate illustration. A hosted service cannot reach this loopback address.

```python
# Minimal runnable Voice MCP server (MIT: modelcontextprotocol/python-sdk) & framework wiring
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


# 1) LiveKit Agents native wiring (Streamable HTTP / SSE MCP server)
# from livekit.agents import AgentSession, mcp
# session = AgentSession(
#     vad=silero.VAD.load(),
#     llm=openai.realtime.RealtimeModel(),
#     mcp_servers=[mcp.MCPServerHTTP(url=MCP_URL)],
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

<a name="sec-7-3"></a>

### 7.3 Client AEC Fix, Voice/Audio RAG, and Automated QA Harness (`[B-Official Docs and Paper]` / `[C-Isolated GPU Recipe]`)

Root-cause tables for the five client traps (`AudioWorklet` + `SharedArrayBuffer`, Chromium Bug 687574, Bluetooth HFP 8 kHz cliff, iOS `VoiceProcessingIO`, PSTN G.711 / RFC 4733 DTMF) live in [Chapter 21](../../../../chapters_en/21_voice-agents-frameworks-edge-cases.md). The script below addresses browser Bug 687574. If you also need neural echo cancellation on an edge CPU, you can chain `DTLN-aec` and `DeepFilterNet 3` from `§4.3` (see generative SE hallucination limits in [`fig162`](../../../../figures_en/fig162_ch15_gen_se_hallucination_urgent.png)).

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

**Voice and Native Audio RAG Recipes (Chapter 21)**: Keeping synchronous V2V retrieval under `< 50–100 ms` pairs ring-time `Mem0` / `Zep/Graphiti` (`arXiv:2501.13956`) pre-warming with two 2025–2026 retrieval paradigms:

- **Dual-Agent Speculative Voice RAG (`VoiceAgentRAG`, `arXiv:2603.02206`)**. The background *Slow Thinker* predicts follow-up topics and prefetches chunks. The foreground *Fast Talker* checks the semantic cache. A hit bypasses the vector store. A miss triggers a synchronous search and a cache update.
- **ASR-Free Native Audio RAG (`WavRAG` `arXiv:2502.14727` / `SpeechRAG` `arXiv:2412.16500`)**: `SpeechRAG` aligns speech embeddings directly to a frozen LLM retriever, while `WavRAG` introduces `WavRetriever` to embed raw audio into shared retrieval space without ASR latency or transcription-error cascades (`Step-Audio 2` `arXiv:2507.16632` likewise integrates native audio RAG and timbre search).

**Tier 1/2 state-machine regression fixture** (see Chapter 21 for all four tiers and stereo checks). Save the script as `test_duplex_qa.py` and run `pytest -q test_duplex_qa.py` to check backchannel continuity, playback truncation and stale callbacks. Deliver each barge-in once. Deduplicate retries by event ID before calling the controller or one interruption will advance the generation twice.

```python
# Isolated QA fixture: explicit state-machine check for backchannel, barge-in truncation & generation fencing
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
            return  # Short backchannels ("uh-huh") keep playback flowing without bumping generation
        if kind == "barge_in" and dur_ms >= self.barge_in_min_ms:
            self.speaking = False
            self.truncated_ms = played_ms  # Retain only text prefix matching played milliseconds
            self.generation += 1           # Bump generation so stale MCP tool callbacks expire

    def accept_mcp_result(self, result_gen: int, spoken_reply: str) -> str | None:
        return spoken_reply if result_gen == self.generation else None


@pytest.mark.asyncio
async def test_barge_in_backchannel_and_generation_fence():
    ctrl = DuplexTurnController()
    stale_tool_gen = ctrl.generation  # Generation-1 background MCP call still in flight

    ctrl.on_user_audio_event("backchannel", dur_ms=220, played_ms=800)
    assert ctrl.speaking and ctrl.generation == 1

    ctrl.on_user_audio_event("barge_in", dur_ms=950, played_ms=1400)
    assert not ctrl.speaking and ctrl.truncated_ms == 1400 and ctrl.generation == 2

    # Late callback from prior generation must be dropped; current-generation result passes
    assert ctrl.accept_mcp_result(stale_tool_gen, "Old order has shipped") is None
    assert ctrl.accept_mcp_result(ctrl.generation, "Order 42 is out for delivery") == "Order 42 is out for delivery"
```

---

<a name="sec-8"></a>

## 8. Single-Card `1×A800-80GB` Serving, Export, and Live-Mic Repository Scripts (`r04 / r05 / r06 / r08` and `live_mic_100loc`) (`[A-Source Verified]` / `[C-Isolated GPU Recipe]`)

Complementing the training scripts in [Handbook 03 `§8`](03_training_sft_and_rl_recipes.md#sec-8), `codes/recipes/` ships five runnable scripts for streaming ASR export, speaker diarization/verification, `E→P→D` cloud serving, heterogeneous quantization probing, and 100-LOC live microphone capture. Each script provides a zero-GPU `--mode dry-run` (stdlib + NumPy only) and fail-closed GPU architecture checks (`sm_80` rejects `fp8_native`, `nvfp4`, and `cu130`):

| Repository Script | Chapter Scope | Core Contract & Default Flags | Measured `1×A800 (sm_80)` / CPU `dry-run` Readings |
| :--- | :--- | :--- | :--- |
| [`codes/recipes/r04_parakeet_tdt_streaming_export.py`](../../../../codes/recipes/r04_parakeet_tdt_streaming_export.py) | `Ch06 / Ch22` | `Parakeet-TDT 0.6B v3` (`24L, d=1024, K=9, 8×` subsampling `80 ms/frame`), `durations=[0,1,2,3,4]`, `opset=17` 5-in/5-out explicit-cache ONNX contract | Loads verified specimen config; causal-conv streaming vs. offline `max_abs_diff < 1e-5`; emits hop-normalized `RTF_hop` table for `chunk=80/160/560/1120 ms` |
| [`codes/recipes/r05_diarizen_redimnet_pipeline.py`](../../../../codes/recipes/r05_diarizen_redimnet_pipeline.py) | `Ch09 / Ch22 / Ch37` | `DiariZen s80` (`80 ms` shift, `8 s` window, 7-class powerset) + `ReDimNet2` `192-d` L2 verification (`thresh=0.55`) + 10-column RTTM export | Enforces `fp32/tf32/bf16` on `sm_80` for TRT parity; detects `[3.60, 4.80] s` overlap and emits valid RTTM; total VRAM **`1.85 GiB`**, `RTF_hop = 0.032` |
| [`codes/recipes/r06_vllm_omni_serving_a800.py`](../../../../codes/recipes/r06_vllm_omni_serving_a800.py) | `Ch19 / Ch21 / Ch22` | 8B GQA (`32L, n_kv=8, d_k=128`) KV budget + `E→P→D` async chunked prefill (`chunk=512, C=16`); cross-arch table (`sm_80 / sm_89 / sm_120`) | `sm_80` `w4a16_marlin` + `bf16` KV (`1.0 GiB/8k` stream), `6.221 GiB` weights, `61.579 GiB` KV pool supporting **`61`** streams; first-playable-PCM **`TTFA = 133.22 ms`** (excludes 44B WAV header), `RTF_hop = 0.49` |
| [`codes/recipes/r08_codec_vocoder_hetero_quant.py`](../../../../codes/recipes/r08_codec_vocoder_hetero_quant.py) | `Ch17 / Ch22` | Loads Mimi (`24 kHz, 12.5 Hz, 2048` codebook) specimen; `87.5% / 8.5% / 4.0%` 3-subsystem split, `5.0%` low-freq outlier guard + FP32 final 2 vocoder layers | **`2.69×`** compression vs. full BF16; reduces `4–8 kHz` sibilant LSD from naive INT4 **`59.211 dB`** down to **`11.660 dB`** |
| [`codes/recipes/live_mic_100loc.py`](../../../../codes/recipes/live_mic_100loc.py) | `Ch18 / Ch21 / Ch22` | 110-LOC 16 kHz chunked capture (`320` samples / `20 ms`) + `1.0 s` ring buffer + RMS/ZCR hangover (`6`) VAD; optional `--mode live` via `sounddevice` | `--mode dry-run` processes `90` chunks (`1.8 s`) on pure CPU, detecting `speech_start = 0.4 s` and `speech_end = 1.32 s` (`46` speech chunks) |

Execute the five offline commands below from the repository root to reproduce every JSON ledger and live-mic event trace:

```bash
# 1. Offline CPU dry-run verification across all five serving, export, quantization, and mic recipes
.venv/bin/python codes/recipes/r04_parakeet_tdt_streaming_export.py --mode dry-run --arch sm_80 --dtype fp32 --chunk-ms 160
.venv/bin/python codes/recipes/r05_diarizen_redimnet_pipeline.py --mode dry-run --arch sm_80 --dtype tf32
.venv/bin/python codes/recipes/r06_vllm_omni_serving_a800.py --mode dry-run --engine vllm-omni --arch sm_80 --dtype w4a16_marlin --target-concurrency 16
.venv/bin/python codes/recipes/r08_codec_vocoder_hetero_quant.py --mode dry-run --arch sm_80 --dtype w4a16_marlin --vocoder-tail-precision fp32
.venv/bin/python codes/recipes/live_mic_100loc.py --mode dry-run --sr 16000 --chunk 320 --duration 1.8

# 2. Verify r06 cross-architecture dispatch: sm_80 rejects native fp8 (exit 2), while sm_89 allows fp8
.venv/bin/python codes/recipes/r06_vllm_omni_serving_a800.py --mode dry-run --arch sm_80 --dtype fp8 || echo "Blocked on sm_80"
.venv/bin/python codes/recipes/r06_vllm_omni_serving_a800.py --mode dry-run --arch sm_89 --dtype fp8 --kv-dtype fp8
```

---

## Further Navigation

- Pluggable streaming speech output interfaces and neural codecs: see Chapter 17 ([`17_pluggable-speech-output-codecs.md`](../../../../chapters_en/17_pluggable-speech-output-codecs.md)).
- 16-step full-duplex pipeline, WebRTC/sVAD, parallel/TDM/continuous models, and bypass/SSM frontiers: see Chapters 18–20 ([`18_full-duplex-16step-webrtc-svad.md`](../../../../chapters_en/18_full-duplex-16step-webrtc-svad.md), [`19_full-duplex-parallel-tdm-continuous.md`](../../../../chapters_en/19_full-duplex-parallel-tdm-continuous.md), [`20_full-duplex-bypass-ssm-frontiers.md`](../../../../chapters_en/20_full-duplex-bypass-ssm-frontiers.md)) and VAD Schmitt hysteresis bounds [`fig159`](../../../../figures_en/fig159_ch11_vad_schmitt_empty_feasible.png).
- Voice Agent latency waterfalls, client acoustic traps, cost economics, and 4-tier QA specs: see Chapter 21 ([`21_voice-agents-frameworks-edge-cases.md`](../../../../chapters_en/21_voice-agents-frameworks-edge-cases.md)) and [Handbook 06: Benchmarks, Errata & Licenses](06_benchmarks_errata_and_licenses.md#sec-3-3).
- `E→P→D` serving roofline, BLAKE3 prefix caching, 5-step atomic rollback, 4 quantization probes, and 6 edge export chains: see Chapter 22 ([`22_streaming-serving-quant-rollback.md`](../../../../chapters_en/22_streaming-serving-quant-rollback.md)).
- Spatial arrays, generative SE hallucination boundaries, and embodied audiovisual avatars: see Chapter 37 ([`37_elective-spatial-arrays-avatars-embodied.md`](../../../../chapters_en/37_elective-spatial-arrays-avatars-embodied.md)), [`fig162`](../../../../figures_en/fig162_ch15_gen_se_hallucination_urgent.png), and [`fig164`](../../../../figures_en/fig164_ch18_avatar_drift_and_paradigms.png).
- End-to-end sub-400 ms WebRTC + MCP + dual-channel forensics build: see [Handbook 07: Workshop 1](07_capstone_voice_agent_and_omni_sft.md#ws-01).
- Zero-GPU interactive barge-in and heterogeneous quantization labs: see [Handbook 05: Exercises, Audio & Labs](05_exercises_audio_and_labs.md#sec-5-1) (Labs 4 and 6, and Sim 19).
