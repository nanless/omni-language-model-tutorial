# Handbook 02: ASR, TTS & Omni-Modal Open-Source Inference Analysis (HB-02)

🌐 [简体中文](../research/02_asr_tts_and_omni_models.md) ｜ **English**

> **Handbook Scope**: Companion to Chapters 5–8, covering four locally source-verified streaming ASR systems (`qwen3-asr-streaming`, `FunASR`, `X-ASR`, `sherpa-asr-mic`) alongside architecture contracts, four-layer license audits, isolated inference recipes, and `2026-12` benchmark snapshots for six upstream flagship models: `Qwen3-Omni`, `CosyVoice 3`, `F5-TTS`, `Audio Flamingo 3`, `Step-Audio-R1`, and `Meta SAM Audio`.
> **Evidence Badges**: Tagged per [`README.md`](README.md) with **`[A-Source Verified]`**, **`[B-Official Docs & Paper]`**, and **`[C-Isolated GPU Recipe]`**; all upstream repository URLs and licenses align with [`SOURCES.lock.json`](../SOURCES.lock.json).

---

## 1. Environment Isolation & Hardware Memory Baselines

The root `.venv` locks only six zero-GPU dependencies to keep pure-NumPy kernels and offline builds deterministic. When reproducing PyTorch/CUDA, Apple MLX, or `sherpa-onnx` inference recipes from this handbook, separate virtual environments by backend runtime.

```bash
# Environment A: NVIDIA GPU (PyTorch / Transformers / Qwen3 / CosyVoice / F5-TTS / SAM Audio)
python3 -m venv ~/venvs/omni-infer-cuda
source ~/venvs/omni-infer-cuda/bin/activate
pip install --upgrade pip
pip install "torch>=2.5" "torchaudio>=2.5" "transformers>=4.51" "soundfile" "accelerate"

# Environment B: Apple Silicon edge streaming ASR (MLX + sherpa-onnx, zero CUDA)
python3 -m venv ~/venvs/omni-asr-edge
source ~/venvs/omni-asr-edge/bin/activate
pip install "mlx-qwen3-asr" "sherpa-onnx" "sounddevice" "fastapi" "uvicorn" "websockets"
```

The table below lists minimum recommended memory and precision settings so you can verify hardware headroom before downloading checkpoints:

| Model / Runtime | Parameter Scale | Recommended Precision & Backend | Minimum VRAM / RAM Budget | Typical Interactive Role |
| :--- | :---: | :--- | :---: | :--- |
| **sherpa-onnx Zipformer** | ~70M–160M | FP32 / INT8 (CPU or CoreML) | < 1 GiB RAM | Zero-GPU laptop real-time dictation and edge voice input |
| **Qwen3-ASR-0.6B (MLX)** | 0.6B | BF16 / 4-bit MLX | ~1.2 GiB unified memory | Low-latency local WebSocket ASR on Apple Silicon |
| **F5-TTS / CosyVoice 3** | 0.3B–1.5B | FP16 / BF16 (CUDA) | 6–12 GiB VRAM | Zero-shot voice cloning and chunk-aware streaming synthesis |
| **Audio Flamingo 3 (7B)** | 7B Dense | BF16 (CUDA) | 18–24 GiB VRAM | Long-audio understanding, multi-turn QA, and captioning |
| **Meta SAM Audio (Base/Large)** | 1B / 3B DiT | BF16 (CUDA, 48 kHz) | 16–32 GiB VRAM | Text, visual, and span-prompted source separation |
| **Qwen3-Omni-30B-A3B** | 30.5B (3.3B active) | BF16 / FP8 MoE (CUDA) | 2x40 GiB or 1x80 GiB | End-to-end AV understanding and 234 ms first-packet omni output |
| **Step-Audio-R1 (33B)** | ~33B | BF16 / INT8 (CUDA) | 2x48 GiB or 1x80 GiB | Acoustically grounded long chain-of-thought reasoning (MGRD) |

---

## 2. Four-Layer License Audit of Flagship & Local Reference Repos (`[B-Official Docs & Paper]`)

Before deploying any speech or omni model, verify all four license boundaries together: **code license, weight license, upstream data or teacher lineage, and commercial admission**. Watch especially for split terms where code is MIT/Apache-2.0 while weights are non-commercial or gated (verified `2026-12-07`).

| Model / Repository | Official Source & Primary Paper | Owning Chapter | Code License | Weight License | Key Dependencies & Commercial Notes |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **Qwen3-Omni** | [QwenLM/Qwen3-Omni](https://github.com/QwenLM/Qwen3-Omni)<br>`arXiv:2509.17765` | Ch. 4 / 7 | Apache-2.0 | Apache-2.0 | Instruct, Thinking, and Captioner all commercially usable |
| **Qwen3-ASR** | [QwenLM/Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR)<br>`arXiv:2601.21337` | Ch. 5 | Apache-2.0 | Apache-2.0 | Includes 0.6B / 1.7B and forced aligner; commercial-friendly |
| **Qwen3-TTS** | [QwenLM/Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS)<br>`arXiv:2601.15621` | Ch. 6 | Apache-2.0 | Apache-2.0 | Dual-track 12.5 Hz streaming and Code2Wav; commercial-friendly |
| **FunASR / SenseVoice** | [modelscope/FunASR](https://github.com/modelscope/FunASR)<br>[FunAudioLLM/SenseVoice](https://github.com/FunAudioLLM/SenseVoice) | Ch. 5 | MIT | FunASR Model License | Commercial use permitted subject to model license attribution |
| **X-ASR (`icefall/k2`)** | [k2-fsa/icefall](https://github.com/k2-fsa/icefall)<br>Hub: `GilgameshWind/X-ASR-zh-en` | Ch. 5 | Apache-2.0 | Apache-2.0 | Unified streaming/offline Zipformer exporting directly to `sherpa-onnx` |
| **sherpa-onnx** | [k2-fsa/sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) | Ch. 5 / 12 | Apache-2.0 | Per exported ONNX model | Commercial-friendly runtime; audit each loaded model's license separately |
| **CosyVoice 3** | [FunAudioLLM/CosyVoice](https://github.com/FunAudioLLM/CosyVoice)<br>`arXiv:2505.17589` | Ch. 6 | Apache-2.0 | Apache-2.0 | 25 Hz FSQ + chunk-aware causal flow matching; commercial-friendly |
| **F5-TTS** | [SWivid/F5-TTS](https://github.com/SWivid/F5-TTS)<br>`arXiv:2410.06885` | Ch. 6 | MIT | **CC-BY-NC-4.0** | Inherits Emilia non-commercial terms; retrain for commercial deployment |
| **Audio Flamingo 3** | [NVIDIA/audio-flamingo](https://github.com/NVIDIA/audio-flamingo)<br>`arXiv:2507.08128` | Ch. 7 | MIT | **NVIDIA OneWay NC** | Weights restricted to non-commercial research; no commercial hosting |
| **Step-Audio-R1** | [stepfun-ai/Step-Audio-R1](https://github.com/stepfun-ai/Step-Audio-R1)<br>`arXiv:2511.15848` | Ch. 7 | Apache-2.0 | Apache-2.0 | Built on Qwen2.5-32B and Qwen2 audio tower; commercial-friendly |
| **Meta SAM Audio** | [facebookresearch/sam-audio](https://github.com/facebookresearch/sam-audio)<br>`arXiv:2512.18099` | Ch. 8 | **SAM License** | **SAM License (HF gated)** | Requires Hugging Face access approval and compliance with custom AUP |

---

## 3. Line-by-Line Source Analysis of Four Local Streaming ASR Repos (`[A-Source Verified]`)

Production ASR spans the full spectrum from zero-GPU CPU Transducers to Apple Silicon Encoder-LLM servers. Each of the four locally verified repositories below represents a distinct architecture suitable for Chapter 5 side-by-side source study.

### 3.1 Architecture & Streaming Stabilization Overview

| Local Repo | Paradigm & Key Source Files | Chunking, Endpointing & Anti-Flicker Mechanisms | Latency & Accuracy Profile |
| :--- | :--- | :--- | :--- |
| **`qwen3-asr-streaming`** | Encoder-LLM WebSocket server<br>`server_mlx.py` (872 lines)<br>`server_transformers.py` (527 lines) | `MLXStreamingSession` exposes `native`, `windowed`, and `accumulated` modes; `FireRedStreamVad` skips silence to block hallucinations, and `FireRedVad` re-checks `all_audio` on finish | 0.6B uses ~1.2 GiB on Apple Silicon MLX (~100 ms native latency); Transformers backend uses 4 s window / 2 s stride |
| **`funasr-repo`** | Modular unified speech toolkit (55 model types)<br>`funasr/models/llm_asr/model.py`<br>`funasr/models/llm_asr/adaptor.py` (154 lines) | `@tables.register` decouples encoder, projector, and LLM; `adaptor.py` implements `Linear`, `QFormer`, and `Transformer` projectors with an optional auxiliary `CTC` head | Co-hosts `LLMASR`, non-AR streaming `Paraformer`, `SenseVoice`, and `FSMN-VAD` for apples-to-apples comparisons |
| **`X-ASR-fork`** | Unified streaming/offline Zipformer Transducer<br>`X-ASR-zh-en/zipformer/`<br>`deployment/x-asr-live-demo/` | Trained on ~1M hours of bilingual speech across multiple chunks; single checkpoint switches `160 / 480 / 960 / 1920 ms` lookahead and offline modes with built-in casing/punctuation plus `FireRedVAD` | 160M greedy decoding: LS-clean `3.49% -> 2.56%`, WenetSpeech-meeting `10.47% -> 7.06%` |
| **`sherpa-asr-mic`** | Minimal zero-GPU mic streaming client<br>`stream_asr.py` (263 lines) | 100 ms `sounddevice` threaded queue -> `OnlineRecognizer.from_transducer` (`modified_beam_search`, `max_active_paths=8`); 3-rule endpointing + 4-frame majority/LCP stabilizer + reduplication whitelist | Self-contained 263-line teaching script running stably on laptop CPU/CoreML |

### 3.2 `qwen3-asr-streaming`: Three Encoder-LLM Streaming Trade-Offs & Dual-Stage VAD

Turning an autoregressive LLM-ASR checkpoint into a live service exposes two opposing failure modes: short chunk lookaheads cause boundary character glitches, whereas repeated full re-transcription flickers already-displayed prefixes. Inspecting `MLXStreamingSession` in `server_mlx.py` reveals three clear operating points:

1. **`native` mode**: Calls `self.session.init_streaming(...)` and `mlx-qwen3-asr`'s native `feed_audio()`. It minimizes first-token latency (~100 ms) but can produce splicing artifacts at tight boundaries on continuous Mandarin speech.
2. **`windowed` mode (default)**: Slices non-overlapping `chunk_size_sec = 4.0` windows, calls `self.session.transcribe(window)` independently, and appends `delta_text` with zero prefix flicker. Because cross-window context breaks, it retains `self.all_audio` for a single full-utterance pass inside `finish()`.
3. **`accumulated` mode**: Re-transcribes all accumulated `self.all_audio` every `chunk_size_sec` seconds and advances `confirmed_text` only up to the longest common prefix `lcp_len`. This balances continuity and incremental display at linearly growing compute cost.

To keep silent intervals from triggering LLM hallucinations, `feed_chunk()` runs `FireRedStreamVad.detect_chunk(chunk_int16)` with defaults `speech_threshold=0.5`, `min_speech_frame=8`, and `min_silence_frame=20`, skipping inference on non-speech chunks. On non-MLX platforms, `server_transformers.py` provides `TransformersASREngine` and `SlidingWindowSession` (default `4.0 s` window, `2.0 s` stride), auto-selecting CUDA BF16, Apple MPS, or CPU.

### 3.3 `funasr-repo`: `LLMASR` & Three Classic Cross-Modal Projectors

In `funasr/models/llm_asr/model.py`, the `LLMASR` constructor cleanly separates the audio encoder (optionally frozen via `requires_grad=False`), cross-modal adaptor, optional auxiliary `CTC` head (default `ctc_weight=0.5`), and Hugging Face `AutoModelForCausalLM`. In just 154 lines, `funasr/models/llm_asr/adaptor.py` lays out the tensor transforms of three standard projectors:

- **`Linear` (frame-stacking MLP)**: Drops trailing `seq_len % k` frames, reshapes via `x.view(B, T // k, dim * k)`, and projects to `llm_dim` through two linear layers with ReLU. Minimal and strictly frame-aligned.
- **`QFormer` (`EncoderProjectorQFormer`)**: Splits features into `0.333333 s` windows (scaled from a 30 s reference) via `F.unfold`, applies a 2-layer `Blip2QFormerModel` with `query_len=64` learnable queries, and projects through `Linear + LayerNorm`. High compression, softer timestamp sharpness.
- **`Transformer` (zero-padded stride stacking + self-attention)**: Zero-pads tail frames with `F.pad` to prevent truncation loss, downsamples via `linear1 -> ReLU -> linear2`, computes `olens = (ilens - 1) // k + 1` with `make_pad_mask`, and runs two 8-head `EncoderLayer` blocks for cross-frame context.

### 3.4 `X-ASR-fork`: Measured Latency–Accuracy Curve of Unified Multi-Chunk Zipformer

`X-ASR-zh-en` (~160M parameters, Apache-2.0) is trained on ~1M hours of Chinese and English speech using an `icefall/k2` Zipformer Transducer. Its primary practical advantage is **switching streaming lookahead chunks and offline mode within a single checkpoint**, complete with punctuation and casing. Verified repository greedy-search numbers (English WER %, Chinese CER %, lower is better):

| Decoding Mode | Streaming Chunk Lookahead | LS-clean (WER) | LS-other (WER) | GigaSpeech (WER) | WenetSpeech-net (CER) | WenetSpeech-meeting (CER) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Streaming** | **160 ms** | 3.49 | 8.75 | 10.32 | 8.72 | 10.47 |
| **Streaming** | **480 ms** | 2.99 | 7.36 | 9.70 | 7.46 | 9.11 |
| **Streaming** | **960 ms** | 2.87 | 6.77 | 9.59 | 6.97 | 8.40 |
| **Streaming** | **1920 ms** | 2.75 | 6.33 | 9.43 | 6.58 | 7.88 |
| **Offline** | Full bidirectional | **2.56** | **5.56** | **9.17** | **5.83** | **7.06** |

Relaxing chunk lookahead from `160 ms` to `480 ms` recovers nearly half of the streaming degradation (WenetSpeech-meeting drops from `10.47%` to `9.11%`), whereas widening further to `1920 ms` yields diminishing returns. Its local demo `X-ASR-zh-en/deployment/x-asr-live-demo` chains `Microphone -> FireRedVAD endpointing -> X-ASR streaming decode -> utterance commit`, illustrating canonical VAD/Transducer separation.

### 3.5 `sherpa-asr-mic`: 263-Line CPU Streaming Endpointing & Partial Stabilizer

For engineers implementing local microphone dictation from scratch, `sherpa-asr-mic/stream_asr.py` demonstrates four essential GPU-free engineering details (matching Chapter 5 Figures 28 and 105):

1. **Non-blocking audio capture**: `sounddevice.InputStream` writes `CHUNK_DURATION = 0.1 s` blocks (1,600 samples @ 16 kHz) from an audio callback thread into `queue.Queue()`. The main loop feeds `stream.accept_waveform()` and drains `recognizer.is_ready(stream)` so inference jitter never stalls the audio driver.
2. **Three-rule streaming endpointing**: `OnlineRecognizer.from_transducer` enables `enable_endpoint_detection=True` with `rule1_min_trailing_silence=1.8` (silence timeout before any word appears), `rule2_min_trailing_silence=0.45` (fast pause commit once words appear), and `rule3_min_utterance_length=12.0` (hard split on long monologues).
3. **Four-frame partial anti-flicker (`pick_stable_result`)**: Keeps a `deque(maxlen=4)` of recent partial hypotheses, preferring the longest string occurring `>= 2` times and falling back to the `longest_common_prefix` of the last two frames to curb subtitle jitter.
4. **Stutter scrubbing with reduplication whitelist (`sanitize_transcript`)**: Collapses accidental adjacent duplicate CJK characters (`0x4E00..0x9FFF`) from streaming decoding while explicitly protecting `SAFE_REDUPLICATION_CHARS` (natural Mandarin reduplications such as *ma, ba, man, gang, kan, dian, ha*) so expressions like *man-man kan* ("look slowly") stay intact.

---

## 4. Isolated-Environment Recipes for Six Flagship Upstream Models (`[C-Isolated GPU Recipe]`)

Each minimal script below runs in an isolated environment and highlights exact API entry points, critical hyperparameters, and failure traps without bloated boilerplate.

### 4.1 `Qwen3-Omni` & `Qwen3-ASR` (MoE Omni-Modal & AuT Speech Recognition)

- **Official Repos**: [`QwenLM/Qwen3-Omni`](https://github.com/QwenLM/Qwen3-Omni) (`arXiv:2509.17765`), [`QwenLM/Qwen3-ASR`](https://github.com/QwenLM/Qwen3-ASR) (`arXiv:2601.21337`)
- **Core Contract**: `Qwen3-Omni-30B-A3B` combines a 12.5 Hz AuT audio encoder, 30B-A3B MoE Thinker, 3B-A0.3B MoE Talker, and causal Code2Wav (234 ms cold first packet). Always pass `use_audio_in_video=True` when feeding video clips with audio tracks; otherwise the audio stream is silently ignored.

```bash
pip install -U "transformers>=4.51" "qwen-omni-utils" "qwen-asr" "accelerate" "soundfile"
```

```python
import soundfile as sf
import torch
from transformers import Qwen3OmniMoeForConditionalGeneration, Qwen3OmniMoeProcessor
from qwen_omni_utils import process_mm_info

model_id = "Qwen/Qwen3-Omni-30B-A3B-Instruct"
processor = Qwen3OmniMoeProcessor.from_pretrained(model_id)
model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(
    model_id, dtype=torch.bfloat16, device_map="auto"
)

conversation = [
    {"role": "user", "content": [
        {"type": "audio", "audio": "sample_16k.wav"},
        {"type": "text", "text": "Summarize the speaker's main points and emotional shifts."},
    ]}
]
text = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
audios, images, videos = process_mm_info(conversation, use_audio_in_video=True)
inputs = processor(text=text, audio=audios, images=images, videos=videos, return_tensors="pt", padding=True).to(model.device)

text_ids, audio_wav = model.generate(**inputs, return_audio=True, speaker="Chelsie")
print(processor.batch_decode(text_ids, skip_special_tokens=True)[0])
sf.write("qwen3_omni_reply.wav", audio_wav.reshape(-1).detach().cpu().numpy(), 24000)
```

> For lightweight multilingual ASR alone, load `qwen_asr.Qwen3ASRModel.from_pretrained("Qwen/Qwen3-ASR-1.7B", dtype=torch.bfloat16, device_map="auto")` and call `model.transcribe(audio=wav_16k, language=None)` to avoid Talker and vision memory overhead.

### 4.2 `CosyVoice 3` (25 Hz FSQ + Chunk-Aware Causal Flow-Matching TTS)

- **Official Repo**: [`FunAudioLLM/CosyVoice`](https://github.com/FunAudioLLM/CosyVoice) (`arXiv:2505.17589`, Apache-2.0)
- **Core Contract**: Supports 3-second zero-shot cloning, cross-lingual synthesis, instruction-steered emotion/dialect control, and inline pinyin polyphone overrides. Supply a clean 16 kHz mono reference prompt; synthesis outputs 24 kHz audio.

```bash
git clone --recursive https://github.com/FunAudioLLM/CosyVoice.git
cd CosyVoice && pip install -r requirements.txt
```

```python
import sys
import torchaudio

sys.path.append("third_party/Matcha-TTS")
from cosyvoice.cli.cosyvoice import AutoModel

cosy = AutoModel(model_dir="pretrained_models/Fun-CosyVoice3-0.5B")
# Zero-shot cloning: place <|endofprompt|> between the system instruction and prompt transcript
prompt = "You are a helpful assistant.<|endofprompt|>I hope your future work turns out even better."
# Inline bracketed pinyin overrides disambiguate Mandarin polyphones (e.g. bank president [hang][zhang])
target = "After reviewing the budget, ask [háng][zhǎng] to sign off before three o'clock."

for idx, out in enumerate(cosy.inference_zero_shot(target, prompt, "prompt_16k.wav", stream=False)):
    torchaudio.save(f"cosyvoice3_out_{idx}.wav", out["tts_speech"], cosy.sample_rate)
```

### 4.3 `F5-TTS` (Non-Autoregressive OT-CFM DiT + Sway Sampling)

- **Official Repo**: [`SWivid/F5-TTS`](https://github.com/SWivid/F5-TTS) (`arXiv:2410.06885`; code MIT, **pre-trained weights CC-BY-NC-4.0**)
- **Core Contract**: Eliminates external phoneme duration aligners by padding character streams with ConvNeXt V2 and running OT-CFM in Mel latent space. Recommended inference settings: `nfe_step=16..32`, `cfg_strength=2.0`, `sway_sampling_coef=-1.0`; pushing `cfg_strength` above 5 induces harsh metallic overshoot.

```bash
pip install f5-tts
# One-command CLI reproduction (downloads F5TTS_v1_Base; non-commercial evaluation only)
f5-tts_infer-cli \
  --model F5TTS_v1_Base \
  --ref_audio prompt_16k.wav \
  --ref_text "Exact verbatim transcript of the reference prompt audio." \
  --gen_text "Flow matching compresses acoustic sampling from hundreds of steps down to sixteen straight steps." \
  --nfe_step 16 --cfg_strength 2.0 --sway_sampling_coef -1.0 \
  --output_dir ./f5_out
```

### 4.4 `Audio Flamingo 3` (Unified AF-Whisper Encoder & Long-Audio Reasoning)

- **Official Repo**: [`NVIDIA/audio-flamingo`](https://github.com/NVIDIA/audio-flamingo) (`arXiv:2507.08128`); code MIT, **weights under NVIDIA OneWay Noncommercial License**.
- **Core Contract**: Replaces dual-tower concatenation with a unified `AF-Whisper` acoustic tower spanning speech, music, and ambient scenes, released as both base `AF3` and `+Think` chain-of-thought checkpoints.

```bash
git clone https://github.com/NVIDIA/audio-flamingo.git
cd audio-flamingo && pip install -e .
# Run the official CLI entry point (verify exact Hugging Face checkpoint ID in repo README)
python llava/cli/infer_audio.py \
  --model-base nvidia/audio-flamingo-3 \
  --media sample_scene.wav \
  --text "Which two ambient sounds appear sequentially in this clip, and is the background music major or minor?"
```

### 4.5 `Step-Audio-R1` (33B Acoustically Grounded Chain-of-Thought Reasoning, MGRD)

- **Official Repo**: [`stepfun-ai/Step-Audio-R1`](https://github.com/stepfun-ai/Step-Audio-R1) (`arXiv:2511.15848`, Apache-2.0)
- **Core Contract**: Pairs a frozen Qwen2-Audio encoder (25 Hz -> 2x downsampled to 12.5 Hz) with a Qwen2.5-32B backbone trained via Modality-Grounded Reasoning Distillation (MGRD) to defeat inverted scaling. Official serving runs an OpenAI-compatible vLLM endpoint supporting audio inputs and `<think>...</think>` traces.

```bash
# Start the vLLM server per Step-Audio-R1 official repo docs (requires >= 80 GiB VRAM)
git clone https://github.com/stepfun-ai/Step-Audio-R1.git
cd Step-Audio-R1
# Query acoustic reasoning via standard multimodal Chat Completions with base64 audio
python -c '
import base64, requests
audio_b64 = base64.b64encode(open("sample.wav", "rb").read()).decode()
payload = {
    "model": "Step-Audio-R1",
    "messages": [{"role": "user", "content": [
        {"type": "input_audio", "input_audio": {"data": audio_b64, "format": "wav"}},
        {"type": "text", "text": "Determine whether the speaker is sarcastic, citing specific pitch and pause cues."}
    ]}],
    "max_tokens": 1024, "temperature": 0.6
}
print(requests.post("http://localhost:8000/v1/chat/completions", json=payload, timeout=120).json()["choices"][0]["message"]["content"])
'
```

### 4.6 `Meta SAM Audio` (48 kHz DAC-VAE Dual-Track Flow Matching & Tri-Modal Separation)

- **Official Repo**: [`facebookresearch/sam-audio`](https://github.com/facebookresearch/sam-audio) (`arXiv:2512.18099`, **SAM License; HF gated, requires login and approval**)
- **Core Contract**: Compresses 48 kHz audio via a frozen DAC-VAE to 25 Hz 128D continuous latents. A DiT jointly predicts target and residual tracks `[z_tgt || z_res]` (256D) using a 16-step second-order Midpoint ODE + CFG, reranking $k=8$ candidates with `SAM-Audio-Judge` / CLAP under text, visual object mask (PE-AV), or temporal span prompts.

```bash
# Accept facebook/sam-audio-large gated terms on Hugging Face and run huggingface-cli login first
pip install git+https://github.com/facebookresearch/sam-audio.git soundfile
```

```python
import soundfile as sf
import torch
from sam_audio import SAMAudio, SAMAudioProcessor

device = "cuda" if torch.cuda.is_available() else "cpu"
model = SAMAudio.from_pretrained("facebook/sam-audio-large").to(device).eval()
processor = SAMAudioProcessor.from_pretrained("facebook/sam-audio-large")

# Text-prompted separation (optionally pass anchors=[[("+", 1.2, 4.5)]] to pin target time spans)
batch = processor(audios=["mixture_48k.wav"], descriptions=["a dog barking in the background"]).to(device)
with torch.inference_mode():
    result = model.separate(batch, predict_spans=False, reranking_candidates=8)

sr = processor.audio_sampling_rate  # 48000 Hz
sf.write("sam_target_48k.wav", result.target[0].cpu().numpy(), sr)
sf.write("sam_residual_48k.wav", result.residual[0].cpu().numpy(), sr)
```

---

## 5. `2026-12` Verified Quantitative Benchmark Snapshot (`[B-Official Docs & Paper]`)

To uphold SSOT discipline and like-for-like comparisons, the tables below record only date-stamped anchors from verified primary papers and official leaderboards; unreported cells are explicitly marked `N/A`.

### 5.1 Open ASR Leaderboard (English 8-Dataset Macro-Average WER % & RTFx)

| Model | Params | Architecture Route | Open ASR Avg WER (%) $\downarrow$ | RTFx $\uparrow$ | Verified Source |
| :--- | :---: | :--- | :---: | :---: | :--- |
| **Qwen3-ASR-1.7B** | 1.7B | AuT + Qwen3 LLM | **5.59** | N/A | `arXiv:2601.21337` |
| **NVIDIA Canary-Qwen-2.5B** | 2.5B | FastConformer + Qwen | **5.63** | 418.28 | Open ASR Leaderboard |
| **IBM Granite-Speech-3.3-8B** | 8B | Conformer + Granite | 5.85 | 31 | Open ASR Leaderboard |
| **NVIDIA Parakeet-TDT-0.6B v2** | 0.6B | FastConformer + TDT | 6.05 | **3,386.02** | Open ASR Leaderboard |
| **Microsoft Phi-4-Multimodal** | 5.6B | Conformer + MoLoRA | 6.14 | N/A | `arXiv:2503.01743` |
| **OpenAI Whisper-large-v3** | 1.55B | Transformer AED | 7.44 | 145.51 | Open ASR Leaderboard |
| **OpenAI Whisper-large-v3-turbo** | 809M | 32-Enc / 4-Dec AED | 7.83 | 200 | Open ASR Leaderboard |

### 5.2 Seed-TTS-Eval Zero-Shot Voice Cloning Snapshot (EN/ZH Error Rates & SIM-o)

| Model | Open | Paradigm | `test-en` WER (%) $\downarrow$ | `test-zh` CER (%) $\downarrow$ | `test-zh` SIM-o $\uparrow$ | Verified Source |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| **Human (Reference)** | — | Natural speech | 2.14 | 1.26 | 0.755 | Seed-TTS-Eval |
| **Qwen3-TTS-12Hz-1.7B** | Yes | 12.5 Hz dual-track multi-codebook | **1.24** | 0.77 | N/A | `arXiv:2601.15621` Tab. 5 |
| **CosyVoice 3** | Yes | LLM + chunk-aware flow matching | 1.45 | **0.71** | 0.781 *(1.5B table)* | `2601.15621` / VoxCPM table |
| **MiniMax-Speech** | No | Commercial autoregressive | 1.65 | 0.83 | 0.783 | `2601.15621` / VoxCPM table |
| **F5-TTS** | Yes *(NC)* | Non-AR OT-CFM DiT | 1.83 | 1.56 | 0.741 | `2601.15621` / ModelScope |
| **VoxCPM2 (48 kHz)** | Yes | Tokenizer-free continuous DiT-AR | 1.84 | 0.97 | **0.795** | OpenBMB VoxCPM2 repo |
| **IndexTTS 2** | Yes *(custom)* | GPT + Conformer | 2.23 | 1.03 | 0.765 | IndexTTS / ModelScope |

### 5.3 General Audio Understanding & Multi-Step Reasoning (MMAU / MMAR / Step-Audio-R1 Suite)

| Model | Open | MMAU (%) $\uparrow$ | MMAR (%) $\uparrow$ | Step-R1 5-Suite Avg (%) $\uparrow$ | Verified Source |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Gemini 3.1 Pro Preview** | No | 81.1 | **83.7** | N/A | Qwen3.5-Omni Tab. 5 |
| **Qwen3.5-Omni-Plus** | No | **82.2** | 80.0 | N/A | Qwen3.5-Omni Tab. 5 |
| **Gemini 3 Pro** | No | 78.9 | N/A | **85.1** *(BBA 92.1)* | `arXiv:2511.15848` Tab. 1 |
| **Step-Audio-R1** | Yes | 77.7 | N/A | **83.6** *(BBA 98.7)* | `arXiv:2511.15848` Tab. 1 |
| **Qwen3-Omni-30B-Thinking** | Yes | 77.6 | 66.4 | N/A | `arXiv:2509.17765` |
| **Audio Flamingo 3 (+Think)** | Yes *(NC)* | 74.26 | 60.1 | N/A | `arXiv:2507.08128` |
| **Step-Audio 2 (No-Reasoning Base)** | Yes | 78.0 | N/A | 68.3 *(BBA 59.1)* | `arXiv:2511.15848` Tab. 1 |

---

## 6. High-Frequency Inference Troubleshooting Checklist

1. **Streaming ASR emits "Subtitles provided by..." hallucinations during long silence**: AED and Encoder-LLM models lack a blank-token anchor. Place a low-latency streaming VAD (such as `FireRedStreamVad` or `Silero VAD`) at the ingress as in `qwen3-asr-streaming`, and skip decoding on near-zero-energy chunks.
2. **TTS reads Markdown asterisks, code blocks, or mispronounces Mandarin polyphones**: Never pass raw written text directly to acoustic synthesis. Mask markup tokens via `forbidden_tokens` during LLM decoding, run pre-TTS text normalization (TN) on non-standard words, and apply inline pinyin overrides for error-prone polyphones.
3. **Flow-matching TTS or SAM Audio sounds shrill or clips metallically**: Check whether CFG guidance `w_cfg` exceeds `3.0` or integration steps dropped below `8` on an undistilled model. Pull `w_cfg` back to `1.5–2.5` and inspect reference audio for room reverb or 16 kHz / 48 kHz resampling errors.
4. **Enabling long `<think>` traces lowers audio reasoning accuracy**: Without acoustically grounded distillation, long chains drift into text-only hallucination disconnected from acoustic evidence. Cap thinking budgets to 64–128 tokens or switch to an MGRD-trained checkpoint such as `Step-Audio-R1`.

---

## References

1. Xu J., et al. (Qwen Team). *Qwen3-Omni Technical Report* (`arXiv:2509.17765`); *Qwen3-ASR Technical Report* (`arXiv:2601.21337`); *Qwen3-TTS Technical Report* (`arXiv:2601.15621`).
2. Du Z., et al. *CosyVoice 3: Towards In-the-wild Speech Generation via Scaling-up and Post-training*. `arXiv:2505.17589`, 2025.
3. Chen Y., et al. *F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching*. `arXiv:2410.06885`, 2024.
4. Goel A., et al. (NVIDIA). *Audio Flamingo 3: Advancing Audio Intelligence with Fully Open Large Audio Language Models*. `arXiv:2507.08128`, 2025.
5. StepFun Audio Team. *Step-Audio-R1 Technical Report*. `arXiv:2511.15848`, 2025.
6. Meta AI. *SAM Audio: Segment Anything in Audio*. `arXiv:2512.18099`, 2025.
7. Xu K., et al. *FireRedASR: Open-Source Industrial-Grade Mandarin Speech Recognition Models from Encoder-Decoder to LLM Integration*. `arXiv:2501.14350`, 2025.
8. Abouelenin A., et al. *Phi-4-Mini Technical Report: Compact yet Powerful Multimodal Language Models via Mixture-of-LoRAs*. `arXiv:2503.01743`, 2025.
