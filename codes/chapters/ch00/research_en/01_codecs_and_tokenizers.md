# Handbook 01: Neural Audio Codecs & Speech Tokenizer Reproduction (HB-01)

🌐 [简体中文](../research/01_codecs_and_tokenizers.md) ｜ **English**

> **Handbook Scope**: Companion to Chapters 2 and 3, covering isolated-environment reproduction recipes, four-layer open-source license audits, cross-repo tensor axis bridging, sample-rate and streaming-chunk troubleshooting, and a `2026-12` verified benchmark snapshot for seven flagship neural audio codecs and speech tokenizers.
> **Evidence Badges**: Architectural parameters, repository paths, and benchmark figures follow [`README.md`](README.md) with **`[B-Official Docs & Paper]`** and **`[C-Isolated GPU Recipe]`** tags; all repositories and license fields match [`SOURCES.lock.json`](../SOURCES.lock.json).

---

## 1. Environment Isolation & Pre-Reproduction Setup

The root `.venv` locks only six zero-GPU packages so that pure-NumPy exercises and offline PDF builds remain reproducible in seconds. When reproducing PyTorch, CUDA, `torchaudio`, or third-party neural codec checkpoints, create a dedicated virtual environment per tool stack to avoid dependency conflicts.

```bash
# Recommended: create an isolated reproduction environment outside the repository
python3 -m venv ~/venvs/omni-codecs-2026
source ~/venvs/omni-codecs-2026/bin/activate
pip install --upgrade pip
pip install "torch>=2.4" "torchaudio>=2.4" "soundfile" "huggingface_hub" "transformers>=4.49"
```

Before running any encode or decode script, prepare fixed 24 kHz and 16 kHz versions of a test clip so loading bugs are never mistaken for codec distortion. The helper below standardizes resampling, mono downmixing, and amplitude clamping:

```python
import torch
import torchaudio


def load_mono_audio(path: str, target_sr: int) -> torch.Tensor:
    """Load mono float32 waveform in canonical (1, 1, T_wav) shape clipped to [-1, 1]."""
    wav, sr = torchaudio.load(path)  # (C, T)
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, orig_freq=sr, new_freq=target_sr)
    wav = wav.to(torch.float32).clamp(-1.0, 1.0)
    return wav.unsqueeze(0)  # (B=1, C=1, T_wav)
```

---

## 2. Seven Flagship Codecs & Four-Layer License Audit

In the open-source audio ecosystem, checking only the GitHub root `LICENSE` badge misses major commercial compliance risks. The table below audits **code license, weight license, upstream data and teacher lineage, and production clearance** for seven core targets and six common baselines (verified `2026-12-07`).

### 2.1 Seven Core Reproduction Targets (`[B-Official Docs & Paper]`)

| Model / Tokenizer | Official Repo & Primary Paper | Sample Rate / Frame Rate | Quantizer ($Q \times V$) & Bitrate | Streaming / Algo Delay | Code License | Weight License | Upstream Data & Teacher Lineage | Commercial Verdict |
| :--- | :--- | :---: | :--- | :--- | :--- | :--- | :--- | :--- |
| **Mimi** | [kyutai-labs/moshi](https://github.com/kyutai-labs/moshi)<br>`arXiv:2410.00037` | 24 kHz<br>12.5 Hz | Split-RVQ: 1 semantic + 7–31 acoustic<br>$V=2048$; default 8-cb = **1.10 kbps** | Strictly causal<br>**80 ms** frame | MIT (Py) /<br>Apache-2.0 (Rust) | **CC-BY-4.0** | WavLM-Large L6 distillation; no NC data taint declared | Commercial OK (attribution required) |
| **S3Tokenizer / CosyVoice 3** | [FunAudioLLM/CosyVoice](https://github.com/FunAudioLLM/CosyVoice)<br>`arXiv:2407.05407`, `2412.10117`, `2505.17589` | 16 kHz in /<br>24 kHz out<br>25 Hz | Supervised SenseVoice bottleneck<br>8D FSQ ($3^8=6561$), **0.32 kbps** | Chunk-aware causal flow matching<br>~150 ms first packet | Apache-2.0 | Apache-2.0 | SenseVoice-Large speech features and multilingual corpora | Commercial-friendly |
| **X-Codec 2.0** | [zhenye234/X-Codec-2.0](https://github.com/zhenye234/X-Codec-2.0)<br>Hub: [HKUSTAudio/xcodec2](https://github.com/HKUSTAudio/xcodec2)<br>`arXiv:2502.04128`, `2601.20185` | 16 kHz (50 Hz)<br>2026 update: 24 kHz / 25 Hz | Single-layer FSQ ($4^8=65536$)<br>~99% codebook utilization, **0.80 kbps** | Non-streaming offline<br>(w2v-BERT2 + Vocos) | MIT | **CC-BY-NC-4.0** | Inherits multilingual public speech and Emilia NC restriction | Research only; retrain on clean data for commercial use |
| **Qwen-TTS-Tokenizer-12Hz** | [QwenLM/Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS)<br>`arXiv:2601.15621`, `2509.17765` | 24 kHz<br>12.5 Hz | 16-level multi-codebook (1 semantic + 15 residual)<br>$V=2048$, **2.20 kbps** + Code2Wav | Strictly causal conv<br>80 ms frame (~97 ms TTS) | Apache-2.0 | Apache-2.0 | Qwen multilingual speech pipeline; end-to-end causal decoder | Commercial-friendly |
| **FocalCodec / -Stream** | [lucadellalib/focalcodec](https://github.com/lucadellalib/focalcodec)<br>`arXiv:2502.04465`, `2509.16195` | 16 kHz<br>50 / 25 / 12.5 Hz | Single-codebook Binary Spherical Quantization (BSQ)<br>$V=2^{13}=8192$, **0.16–0.80 kbps** | Offline / causal Stream<br>**80 ms** delay | Apache-2.0 | Apache-2.0 | WavLM feature extraction and multi-stage causal distillation | Commercial-friendly (check upstream WavLM terms) |
| **ZipCodec** | [lucadellalib/zipcodec](https://github.com/lucadellalib/zipcodec)<br>`arXiv:2609.11642` | 16 kHz<br>**6.25 Hz** | Scalar spherical quantization + latency-aware decoder<br>**0.80 kbps**, single-stream real-time on CPU | Strictly causal streaming<br>**160 ms** delay | Apache-2.0 | Apache-2.0 | Large-scale WavLM distillation; lightweight license chain | Commercial-friendly |
| **NeuCodec** | [neuphonic/neucodec](https://github.com/neuphonic/neucodec)<br>`arXiv:2509.09550` | 16 / 24 kHz<br>50 Hz | Single-codebook FSQ ($V=65536$)<br>**0.80 kbps**, includes distilled edge variant | Low-latency / edge-friendly | Apache-2.0 | Apache-2.0 | Built specifically on NC-free datasets for commercial speech LMs | Commercial-friendly (zero NC taint by design) |

### 2.2 Common Reference Baselines & Quantization Libraries (`SOURCES.lock.json` Cat 1)

| Repository | Role | Code / Weight License | Key Notes |
| :--- | :--- | :--- | :--- |
| [descriptinc/descript-audio-codec](https://github.com/descriptinc/descript-audio-codec) (`DAC`) | 44.1 kHz high-fidelity general audio & music baseline (9-RVQ, ~8 kbps) | MIT / MIT | Non-causal default; uses Snake activations and factorized $\ell_2$-normalized codebooks |
| [facebookresearch/encodec](https://github.com/facebookresearch/encodec) (`EnCodec`) | Classic 24 kHz (75 Hz) / 48 kHz (150 Hz) causal RVQ baseline | MIT / **CC-BY-NC-4.0** | Pre-trained weights are non-commercial; flattening 75 Hz rapidly blows up long contexts |
| [ZhangXInFD/SpeechTokenizer](https://github.com/ZhangXInFD/SpeechTokenizer) | 50 Hz 8-RVQ (HuBERT distilled into RVQ-1) | Apache-2.0 / Apache-2.0 | Serial RVQ exhibits a slight trade-off between semantic and acoustic objectives |
| [jishengpeng/WavTokenizer](https://github.com/jishengpeng/WavTokenizer) | 24 kHz single-codebook iSTFT codec (40/75 Hz) | MIT / MIT | Verify corpus license per published checkpoint |
| [Aria-K-Alethia/BigCodec](https://github.com/Aria-K-Alethia/BigCodec) | Large 159M-parameter single-codebook encoder (80 Hz, 1.04 kbps) | MIT / MIT | Non-causal BiLSTM demonstrating model capacity traded for single-codebook fidelity |
| [XiaomiMiMo/MiMo-Audio-Tokenizer](https://github.com/XiaomiMiMo/MiMo-Audio-Tokenizer) | 1.2B pure Transformer (25 Hz, 20-RVQ internally / top 8 layers for LM) | Apache-2.0 / MIT | Paired with 4x patch aggregation (6.25 Hz) in MiMo-Audio-7B |
| [open-mmlab/Amphion](https://github.com/open-mmlab/Amphion) (`DualCodec`) | 12.5 / 25 Hz dual-stream SSL + waveform codec | MIT / per checkpoint | Watch for inherited **CC-BY-NC-4.0** restrictions from Emilia datasets |
| [lucidrains/vector-quantize-pytorch](https://github.com/lucidrains/vector-quantize-pytorch) | Reference PyTorch implementations of RVQ / FSQ / LFQ / BSQ / SimVQ / GRVQ | MIT / No weights | Go-to pure PyTorch library for teaching and custom codec prototyping |

---

## 3. Cross-Repo Tensor Axis Bridge & Numerical Contracts (`N9`)

Open-source audio repositories disagree sharply on tensor axis ordering for waveforms, discrete codebooks, and acoustic frames. Passing one library's codes straight into another library's scheduler or LLM embedding table can silently transpose $Q$ and $T$: the forward pass still executes, but outputs collapse into noise.

### 3.1 Input/Output Tensor Contract Matrix for Seven Codecs

| Codec / Wrapper API | Encode Input Waveform | Encode Output Codes | Codebook Depth $Q$ & Index Range | Decode Output Waveform | Frame Hop (Samples) |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **Mimi (`moshi` / HF `MimiModel`)** | `(B, 1, T_wav)` | **`(B, Q, T)`** | $Q \in [1, 32]$ (default 8), `0..2047` | `(B, 1, T_wav)` | 1,920 (@24 kHz) |
| **S3Tokenizer (`CosyVoice 2/3`)** | `(B, T_mel, 128)` or 16k wav | **`(B, T)`** (single stream) | $Q = 1$, `0..6560` ($3^8$) | Flow matching + HiFTNet `(B, T_24k)` | 640 (@16 kHz) |
| **X-Codec 2.0 (`xcodec2`)** | `(B, T_wav)` | **`(B, 1, T)`** or `(B, T)` | $Q = 1$, `0..65535` ($4^8$) | `(B, 1, T_wav)` | 320 (@16 kHz) |
| **Qwen-TTS-Tokenizer-12Hz** | `(B, T_wav)` / list wrapper | **`(B, T, Q)`** (frame-major) or `(T, 16)` | $Q = 16$, `0..2047` | `(B, T_wav)` @24 kHz | 1,920 (@24 kHz) |
| **FocalCodec / -Stream** | `(B, T_wav)` | **`(B, T)`** (single-stream BSQ) | $Q = 1$, `0..8191` / `65535` | `(B, T_wav)` @16 kHz | 320 / 640 / 1,280 |
| **ZipCodec** | `(B, T_wav)` | **`(B, T)`** or `(B, Q, T)` | Compact scalar spherical stream (6.25 Hz) | `(B, T_wav)` @16 kHz | 2,560 (@16 kHz) |
| **NeuCodec** | `(B, 1, T_wav)` | **`(B, 1, T)`** | $Q = 1$, `0..65535` (FSQ) | `(B, 1, T_wav)` @24 kHz | 320 (@16k) / 480 (@24k) |
| **Repo Zero-GPU Kernel (`math_foundations`)** | `(T_wav,)` | **`(T, Q)`** (aligned to delay matrix) | Arbitrary $Q$ | `(T_wav,)` | Configurable |

### 3.2 Canonical Axis Adapter (Preventing Silent `(B, Q, T)` / `(B, T, Q)` Swaps)

When assembling multi-repo training or evaluation pipelines, normalize all discrete codes to a single internal convention (such as `(B, Q, T)`) at ingestion and assert both codebook count and vocabulary bounds before feeding any delay scheduler or language model:

```python
import torch


def to_canonical_bqt(codes: torch.Tensor, expected_q: int, vocab_size: int) -> torch.Tensor:
    """Convert (B, T), (T, Q), (B, T, Q), or (B, Q, T) to (B, Q, T) and validate range."""
    if codes.ndim == 1:
        codes = codes.unsqueeze(0).unsqueeze(0)  # (T,) -> (1, 1, T)
    elif codes.ndim == 2:
        if expected_q == 1:
            codes = codes.unsqueeze(1)  # (B, T) -> (B, 1, T)
        elif codes.shape[1] == expected_q:
            codes = codes.transpose(0, 1).unsqueeze(0)  # (T, Q) -> (1, Q, T)
        elif codes.shape[0] == expected_q:
            codes = codes.unsqueeze(0)  # (Q, T) -> (1, Q, T)
        else:
            raise ValueError(f"Cannot disambiguate 2D shape {tuple(codes.shape)} (expected_q={expected_q})")
    elif codes.ndim == 3:
        if codes.shape[1] == expected_q:
            pass  # Already (B, Q, T)
        elif codes.shape[2] == expected_q:
            codes = codes.transpose(1, 2).contiguous()  # (B, T, Q) -> (B, Q, T)
        else:
            raise ValueError(f"3D shape {tuple(codes.shape)} lacks codebook axis expected_q={expected_q}")
    else:
        raise ValueError(f"Only 1D-3D discrete code tensors are supported, got {codes.ndim}D")

    codes = codes.to(torch.long)
    if int(codes.min()) < 0 or int(codes.max()) >= vocab_size:
        raise ValueError(f"Codebook index out of bounds: [{int(codes.min())}, {int(codes.max())}] vs vocab {vocab_size}")
    return codes


def bqt_to_btq(codes_bqt: torch.Tensor) -> torch.Tensor:
    """Convert to time-major (B, T, Q) matching MusicGen Delay and Qwen3 Talker frame layouts."""
    return codes_bqt.transpose(1, 2).contiguous()
```

---

## 4. Common Sample-Rate, Spectral Front-End & Streaming-Chunk Pitfalls

Over half of auditory anomalies during reproduction—pitch shifts, wrong playback speed, harsh highs, chunk boundary clicks, or sudden reconstruction WER spikes—stem not from corrupted checkpoints but from five subtle contract mismatches:

1. **Silent input sample-rate mismatch (16 kHz vs. 24 kHz)**: Feeding raw 16 kHz audio into 24 kHz codecs like Mimi or Qwen-TTS-Tokenizer-12Hz without resampling makes the model interpret the clip at 1.5x speed and pitch, destroying phonemes. Conversely, feeding 24 kHz audio into 16 kHz X-Codec 2.0 or FocalCodec shifts all formants down by 0.67x.
2. **Asymmetric encode vs. decode sample rates**: S3Tokenizer (CosyVoice 2/3) and several NeuCodec checkpoints take **16 kHz** input (matching SenseVoice / Wav2Vec2 front-ends) yet decode **24 kHz** output waveforms. Always resample both reference and reconstructed audio to the metric's mandated rate (wideband PESQ-WB requires 16 kHz).
3. **Streaming chunk length misaligned to cumulative stride**: One Mimi frame (24 kHz, 12.5 Hz) equals `1920` samples, and one ZipCodec frame (16 kHz, 6.25 Hz) equals `2560` samples. Passing streaming chunks whose length is not an integer multiple of the frame hop injects zero-padding remainders that cause periodic phase jumps and audible clicks.
4. **Mimi variable-codebook truncation drift**: One Mimi checkpoint supports inference-time `num_quantizers` of `6` (0.83 kbps), `8` (1.10 kbps), or `16` (2.20 kbps). Always print active codebook count and resulting bitrate in evaluation logs so 6-codebook runs are never compared against 2.20 kbps competitors on PESQ.
5. **Mixing HTK and Slaney Mel filterbanks**: When training custom vocoders or extracting 128-bin Log-Mel features for S3Tokenizer, mixing `librosa`'s default equal-area Slaney normalization during training with equal-peak HTK filters at inference introduces more than 10 dB of high-frequency spectral tilt (see Chapter 2, Figure 9).

---

## 5. Minimal Isolated-Environment Reproduction Recipes (`[C-Isolated GPU Recipe]`)

Each of the seven scripts below targets an isolated GPU or CPU environment and follows a four-step loop: load a fixed-rate waveform, encode and verify tensor shape and bitrate, decode back to audio, and save the comparison WAV. Configure `HF_HOME` beforehand when pulling checkpoints from Hugging Face.

### 5.1 Mimi (Kyutai 12.5 Hz Causal Split-RVQ)

- **Official Repo**: [`kyutai-labs/moshi`](https://github.com/kyutai-labs/moshi) · Hugging Face: `kyutai/mimi`
- **Core Architecture**: 24 kHz causal SEANet `(4,5,6,8)` + 8-layer causal Transformer + stride-2 downsampling (total $1920\times$) -> 1 semantic VQ (WavLM-Large L6 distilled) + 7–31 parallel acoustic RVQ levels.

```bash
# Option A: via Hugging Face Transformers (zero build step, fastest reproduction)
pip install "transformers>=4.49" "torch>=2.4" "torchaudio>=2.4" "soundfile"
# Option B: official native streaming package (supports streaming_forever ring state)
pip install moshi
```

```python
import soundfile as sf
import torch
from transformers import AutoFeatureExtractor, MimiModel

device = "cuda" if torch.cuda.is_available() else "cpu"
model_id = "kyutai/mimi"
model = MimiModel.from_pretrained(model_id).to(device).eval()
fe = AutoFeatureExtractor.from_pretrained(model_id)

# Strictly 24 kHz mono input, truncated to an integer multiple of 1920 samples
wav_24k = load_mono_audio("sample.wav", target_sr=24000)  # (1, 1, T)
n_frames = wav_24k.shape[-1] // 1920
wav_24k = wav_24k[:, :, : n_frames * 1920].to(device)

with torch.no_grad():
    # Compare 8-codebook (1.10 kbps) and 16-codebook (2.20 kbps) inference truncation
    for n_q in (8, 16):
        enc = model.encode(wav_24k, num_quantizers=n_q)
        codes = enc.audio_codes  # (B=1, Q=n_q, T=n_frames)
        bitrate_kbps = 12.5 * n_q * 11 / 1000.0
        recon = model.decode(codes).audio_values.squeeze().cpu().numpy()
        print(f"[Mimi n_q={n_q}] codes={tuple(codes.shape)}, bitrate={bitrate_kbps:.2f} kbps")
        sf.write(f"out_mimi_q{n_q}.wav", recon, 24000)
```

### 5.2 S3Tokenizer / CosyVoice 3 (25 Hz Supervised 8D FSQ)

- **Official Repo**: [`FunAudioLLM/CosyVoice`](https://github.com/FunAudioLLM/CosyVoice)
- **Core Architecture**: Inserts an 8-dimensional Finite Scalar Quantization bottleneck (FSQ, $L=[3]^8 \implies V=6561$, nearly 100% utilization) inside the multilingual SenseVoice-Large ASR encoder, emitting a clean 25 Hz single-stream semantic token sequence decoded to 24 kHz speech via chunk-aware causal OT-CFM + HiFTNet.

```bash
git clone --recursive https://github.com/FunAudioLLM/CosyVoice.git
cd CosyVoice
pip install -r requirements.txt
# To extract 25 Hz S3Tokenizer v2/v3 tokens standalone, you may also install community wrapper s3tokenizer
```

```python
import sys
import torch
import torchaudio

# Run from the root of the cloned CosyVoice repository
sys.path.append("third_party/Matcha-TTS")
from cosyvoice.cli.cosyvoice import CosyVoice2  # CosyVoice 3 shares the same front-end extractor API

# 16 kHz input feature extraction -> 25 Hz single-stream discrete semantic tokens (B, T)
model_dir = "pretrained_models/CosyVoice2-0.5B"
cosy = CosyVoice2(model_dir, load_jit=False, load_trt=False, fp16=torch.cuda.is_available())

prompt_16k = load_mono_audio("sample.wav", target_sr=16000).squeeze(0)  # (1, T_16k)
speech_token, token_len = cosy.frontend._extract_speech_token(prompt_16k)
print(f"[S3Tokenizer] codes={tuple(speech_token.shape)}, vocab<=6561, rate~25 Hz")
# Note: S3Tokenizer retains linguistic semantics only; pair with a speaker prompt in flow matching for 24 kHz wav
```

### 5.3 X-Codec 2.0 (50 Hz Single-Codebook 65,536-Vocab FSQ)

- **Official Repo**: [`zhenye234/X-Codec-2.0`](https://github.com/zhenye234/X-Codec-2.0) · Hub: [`HKUSTAudio/xcodec2`](https://github.com/HKUSTAudio/xcodec2)
- **Core Architecture**: Fuses multilingual w2v-BERT 2.0 semantic features with an acoustic encoder through a single $4^8 = 65536$ FSQ codebook (50 Hz, 0.80 kbps) and a Vocos iSTFT decoder, avoiding multi-codebook flattening. Note that pre-trained weights carry **CC-BY-NC-4.0**.

```bash
pip install xcodec2  # Use an isolated venv pinned to the transformers version specified in the repo README
```

```python
import soundfile as sf
import torch
from xcodec2.modeling_xcodec2 import XCodec2Model

device = "cuda" if torch.cuda.is_available() else "cpu"
model = XCodec2Model.from_pretrained("HKUSTAudio/xcodec2").to(device).eval()

wav_16k = load_mono_audio("sample.wav", target_sr=16000).squeeze(1).to(device)  # (B=1, T_16k)
with torch.no_grad():
    vq_code = model.encode_code(input_waveform=wav_16k)  # (B=1, 1, T_50hz)
    recon = model.decode_code(vq_code).squeeze().cpu().numpy()

print(f"[X-Codec 2.0] codes={tuple(vq_code.shape)}, 50 Hz x 16 bits = 0.80 kbps")
sf.write("out_xcodec2.wav", recon, 16000)
```

### 5.4 Qwen-TTS-Tokenizer-12Hz (12.5 Hz 16-Codebook Causal Code2Wav)

- **Official Repo**: [`QwenLM/Qwen3-TTS`](https://github.com/QwenLM/Qwen3-TTS) · Hugging Face: `Qwen/Qwen3-TTS-Tokenizer-12Hz`
- **Core Architecture**: 12.5 Hz 16-level RVQ ($V=2048$, 2.20 kbps) acoustic codec sharing the Qwen3-Omni lineage. It replaces high-latency sliding-window DiT with **Code2Wav**, an ~200M-parameter strictly causal convolutional decoder (upsampling factors `[8, 5, 4, 3] x [2, 2] = 1920x`) streaming 24 kHz audio from frame 1 with zero lookahead.

```bash
pip install -U qwen-tts soundfile
```

```python
import soundfile as sf
import torch
from qwen_tts import Qwen3TTSTokenizer

device = "cuda:0" if torch.cuda.is_available() else "cpu"
tokenizer = Qwen3TTSTokenizer.from_pretrained("Qwen/Qwen3-TTS-Tokenizer-12Hz", device_map=device)

enc = tokenizer.encode("sample_24k.wav")
# Official API returns time-major 16-codebook tensor (T, 16) or a list wrapper
codes_tq = enc.audio_codes[0] if isinstance(enc.audio_codes, list) else enc.audio_codes
codes_bqt = to_canonical_bqt(codes_tq, expected_q=16, vocab_size=2048)
print(f"[Qwen-TTS-12Hz] raw={tuple(codes_tq.shape)} -> canonical={tuple(codes_bqt.shape)}, 2.20 kbps")

wavs, sr = tokenizer.decode(enc)
sf.write("out_qwen_12hz.wav", wavs[0], sr)  # sr == 24000
```

### 5.5 FocalCodec & FocalCodec-Stream (Single-Codebook BSQ, 0.16–0.80 kbps)

- **Official Repo**: [`lucadellalib/focalcodec`](https://github.com/lucadellalib/focalcodec)
- **Core Architecture**: Compresses WavLM representations down to 50 / 25 / 12.5 Hz via Focal Modulation networks and Binary Spherical Quantization (BSQ, $V=2^{13}=8192$ or $2^{16}=65536$). `FocalCodec-Stream` uses multi-stage causal distillation to achieve an **80 ms** theoretical algorithmic latency.

```bash
pip install focalcodec
```

```python
import soundfile as sf
import torch
from focalcodec import FocalCodec

device = "cuda" if torch.cuda.is_available() else "cpu"
# Choose ultra-low-bitrate offline variant (12.5 Hz, 0.16 kbps) or causal FocalCodec-Stream
codec = FocalCodec.from_pretrained("lucadellalib/focalcodec_50hz").to(device).eval()

wav_16k = load_mono_audio("sample.wav", target_sr=16000).squeeze(1).to(device)  # (B=1, T_16k)
with torch.no_grad():
    toks = codec.sig_to_toks(wav_16k)   # (B=1, T)
    recon = codec.toks_to_sig(toks).squeeze().cpu().numpy()

print(f"[FocalCodec] codes={tuple(toks.shape)}, BSQ single stream")
sf.write("out_focalcodec.wav", recon, 16000)
```

### 5.6 ZipCodec (6.25 Hz Ultra-Low-Frame-Rate Causal Streaming, 0.80 kbps)

- **Official Repo**: [`lucadellalib/zipcodec`](https://github.com/lucadellalib/zipcodec) · Paper: `arXiv:2609.11642`
- **Core Architecture**: A 2026 causal streaming codec designed for short-sequence speech language models. Operating at 16 kHz and **6.25 Hz** (2,560 samples = 160 ms per frame) with scalar spherical quantization and a latency-aware streaming decoder, it combines low reconstruction dWER (2.83%) at 0.80 kbps with real-time single-stream inference on consumer CPUs.

```bash
git clone https://github.com/lucadellalib/zipcodec.git
cd zipcodec && pip install -e .
```

```python
import soundfile as sf
import torch
from zipcodec import ZipCodec  # Confirm exported class name in zipcodec/__init__.py after install

device = "cuda" if torch.cuda.is_available() else "cpu"
codec = ZipCodec.from_pretrained("lucadellalib/zipcodec").to(device).eval()

# 16 kHz input aligned to 6.25 Hz hop of 2560 samples
wav_16k = load_mono_audio("sample.wav", target_sr=16000).squeeze(1)
n_frames = wav_16k.shape[-1] // 2560
wav_16k = wav_16k[:, : n_frames * 2560].to(device)

with torch.no_grad():
    codes = codec.encode(wav_16k)
    recon = codec.decode(codes).squeeze().cpu().numpy()

print(f"[ZipCodec] 6.25 Hz frames={n_frames}, codes={tuple(codes.shape)}, algo_delay=160 ms")
sf.write("out_zipcodec.wav", recon, 16000)
```

### 5.7 NeuCodec (0.80 kbps NC-Free Commercial Single-Codebook FSQ)

- **Official Repo**: [`neuphonic/neucodec`](https://github.com/neuphonic/neucodec) · Paper: `arXiv:2509.09550`
- **Core Architecture**: Built specifically for speech LMs requiring a clean commercial license chain. It uses 50 Hz single-codebook FSQ ($V = 65536$, 0.80 kbps), encoding 16 kHz speech and reconstructing 24 kHz waveforms, alongside an edge-oriented `Distill-NeuCodec` checkpoint.

```bash
pip install neucodec
```

```python
import soundfile as sf
import torch
from neucodec import NeuCodec

device = "cuda" if torch.cuda.is_available() else "cpu"
codec = NeuCodec.from_pretrained("neuphonic/neucodec").to(device).eval()

# Note: NeuCodec encodes 16 kHz (B, 1, T) and decodes 24 kHz waveforms
wav_16k = load_mono_audio("sample.wav", target_sr=16000).to(device)  # (1, 1, T_16k)
with torch.no_grad():
    fsq_codes = codec.encode_code(wav_16k)  # (1, 1, T_50hz)
    recon_24k = codec.decode_code(fsq_codes).squeeze().cpu().numpy()

print(f"[NeuCodec] codes={tuple(fsq_codes.shape)}, 0.80 kbps FSQ -> 24 kHz output")
sf.write("out_neucodec_24k.wav", recon_24k, 24000)
```

---

## 6. LibriSpeech `test-clean` Verified Benchmark Snapshot (`2026-12`, `[B-Official Docs & Paper]`)

All figures below come directly from primary paper tables evaluated on LibriSpeech `test-clean` (2,620 English read-speech utterances). Because sample-aligned signal metrics (PESQ/STOI) and phase-relaxed generative low-bitrate metrics (UTMOS/dWER/SIM) follow distinct evaluation protocols, they are split into two like-for-like subtables with explicit citations.

### 6.1 Signal-Level & Perceptual Protocol (PESQ-WB / STOI / UTMOS / SIM)

| Codec / Tokenizer | Source Table | Streaming & Frame Rate | Codebook Config | Bitrate (kbps) | PESQ-WB $\uparrow$ | STOI $\uparrow$ | UTMOS $\uparrow$ | SIM $\uparrow$ |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Ground Truth** | X-Codec2 / BigCodec | — | 16 kHz reference | — | 4.64 | 1.00 | 4.09 | 1.00 |
| **Qwen-TTS-Tokenizer-12Hz** | Qwen3-TTS Tab. 4 (`2601.15621`) | Causal / 12.5 Hz | $16 \times 2048$ | 2.20 | **3.21** | **0.96** | **4.16** | **0.95** |
| **Mimi (16-cb)** | Qwen3-TTS Tab. 4 (`2601.15621`) | Causal / 12.5 Hz | $16 \times 2048$ | 2.20 | 2.88 | 0.94 | 3.87 | 0.87 |
| **FireRedTTS-2 Tokenizer** | Qwen3-TTS Tab. 4 (`2601.15621`) | Causal / 12.5 Hz | $16 \times 2048$ | 2.20 | 2.73 | 0.94 | 3.88 | 0.87 |
| **EnCodec-6k (Baseline)** | BigCodec Tab. I (`2409.05377`) | Causal / 75.0 Hz | $8 \times 1024$ | 6.00 | 2.72 | 0.94 | N/A | 0.92 |
| **BigCodec (159M)** | BigCodec Tab. I (`2409.05377`) | Non-streaming / 80.0 Hz | $1 \times 8192$ | 1.04 | 2.68 | 0.93 | N/A | 0.84 |
| **SpeechTokenizer** | Qwen3-TTS Tab. 4 (`2601.15621`) | Non-streaming / 50.0 Hz | $8 \times 1024$ | 4.00 | 2.60 | 0.92 | 3.90 | 0.85 |
| **DAC-4k (Baseline)** | BigCodec Tab. I (`2409.05377`) | Non-streaming / 50.0 Hz | $8 \times 1024$ | 4.00 | 2.59 | 0.93 | N/A | 0.91 |
| **DualCodec 12.5Hz** | DualCodec Tab. 3 (Interspeech 25) | Non-streaming / 12.5 Hz | 6-RVQ | 0.93 | 2.54 | 0.92 | 4.11 | N/A |
| **X-Codec 2.0** | Qwen3-TTS Tab. 4 / `2502.04128` | Non-streaming / 50.0 Hz | $1 \times 65536$ FSQ | 0.80 | 2.43 | 0.92 | 4.13 | 0.82 |
| **Mimi (8-cb Default)** | Moshi (`2410.00037`) / BiMTokenizer | Causal / 12.5 Hz | $8 \times 2048$ | 1.10 | 2.26 | 0.90 | 3.50 | 0.70 |
| **Mimi (6-cb Truncated)** | DualCodec Tab. 3 (Interspeech 25) | Causal / 12.5 Hz | $6 \times 2048$ | 0.83 | 1.99 | 0.89 | 3.43 | N/A |

### 6.2 Ultra-Low-Bitrate Generative Decoding Protocol (UTMOS / dWER / WavLM SIM)

At ultra-low bitrates, FocalCodec and ZipCodec relax sample-level phase alignment to maximize intelligibility and naturalness. Following community practice, their papers omit PESQ/STOI and report `Whisper-small` differential word error rate (`dWER`) and speaker similarity (`SIM`):

| Codec Variant | Source Paper | Streaming & Algo Delay | Frame Rate (Hz) | Bitrate (kbps) | UTMOS $\uparrow$ | dWER (%) $\downarrow$ | SIM (%) $\uparrow$ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **FocalCodec @50** | `arXiv:2502.04465` | Offline non-streaming | 50.0 | 0.65 | 4.05 | **2.18** | **97.4** |
| **FocalCodec @12.5** | `arXiv:2502.04465` | Offline non-streaming | 12.5 | **0.16** | **4.22** | 7.94 | 93.9 |
| **FocalCodec-S@50-65k** | `arXiv:2509.16195` | Causal streaming / **80 ms** | 50.0 | 0.80 | 3.85 | 3.68 | **97.0** |
| **ZipCodec** | `arXiv:2609.11642` | Causal streaming / **160 ms** | **6.25** | 0.80 | **3.89** | **2.83** | N/A |

---

## 7. Engineering Selection Checklist

Filter candidates top-down by hard product constraints rather than chasing a single leaderboard headline score:

- **Strict full-duplex low latency with end-to-end causal decoding**: Prefer **Qwen-TTS-Tokenizer-12Hz** (Apache-2.0, 2.20 kbps, 97 ms TTS first packet) or **Mimi** (CC-BY-4.0, 80 ms frame, 1.10 kbps compact token budget).
- **Single-codebook flat vocabulary plugged directly into a standard text LLM**: For commercial compliance, choose **NeuCodec** (Apache-2.0, zero NC data taint), **S3Tokenizer / CosyVoice 3** (Apache-2.0 with flow-matching vocoder), or **FocalCodec / ZipCodec** (Apache-2.0). For academic LLaSA reproduction, **X-Codec 2.0** is an option (noting CC-BY-NC-4.0 weights).
- **Music, polyphonic vocals, and complex environmental SFX**: Speech-distilled codecs degrade chords and upper harmonics; switch to **DAC (44.1 kHz)**, **APCodec (48 kHz)**, or unified continuous latent representations (see Chapters 3 and 8).

---

## References

1. Défossez A., Mazaré L., Orsini M., et al. *Moshi: a speech-text foundation model for real-time dialogue*. `arXiv:2410.00037`, 2024.
2. Du Z., Chen Q., Zhang S., et al. *CosyVoice: A Scalable Multilingual Zero-shot Text-to-speech Synthesizer based on Supervised Semantic Tokens* (`arXiv:2407.05407`); *CosyVoice 2* (`arXiv:2412.10117`); *CosyVoice 3* (`arXiv:2505.17589`).
3. Ye Z., Sun P., Lei J., et al. *Codec Does Matter: Exploring the Semantic Shortcoming of Codec for Audio Language Model* (`arXiv:2408.17175`); *Llasa / X-Codec 2.0* (`arXiv:2502.04128`); *Improving X-Codec-2.0: 25 Hz Latent Rate and 24 kHz Sampling* (`arXiv:2601.20185`).
4. Xu J., et al. (Qwen Team). *Qwen3-Omni Technical Report* (`arXiv:2509.17765`); *Qwen3-TTS Technical Report* (`arXiv:2601.15621`).
5. Della Libera L., et al. *FocalCodec: Low-Bitrate Speech Coding via Focal Modulation Networks* (`arXiv:2502.04465`); *FocalCodec-Stream* (`arXiv:2509.16195`); *ZipCodec* (`arXiv:2609.11642`).
6. Neuphonic Team. *NeuCodec: Lightweight Commercial-Ready FSQ Neural Speech Codec*. `arXiv:2509.09550`, 2025.
7. Kumar R., Seetharaman P., Luebs A., Kumar I., Kumar K. *High-Fidelity Audio Compression with Improved RVQGAN (DAC)*. `arXiv:2306.06546`, 2023.
8. Xin D., Tan X., Takamichi S., Saruwatari H. *BigCodec: Pushing the Limits of Low-Bitrate Neural Speech Codec*. `arXiv:2409.05377`, 2024.
9. Li J., et al. *DualCodec: Low-Frame-Rate, Semantically-Enhanced Neural Audio Codec for Speech Generation*. `arXiv:2505.13000`, Interspeech 2025.
