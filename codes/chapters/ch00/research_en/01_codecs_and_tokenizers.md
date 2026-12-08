# Handbook 01: Neural Audio Codecs & Speech Tokenizer Reproduction (HB-01)

🌐 [简体中文](../research/01_codecs_and_tokenizers.md) ｜ **English**

> **Handbook Scope**: Companion to Chapters 2 and 3, covering isolated-environment reproduction recipes, four-layer open-source license audits, cross-repo tensor axis bridging, sample-rate and streaming-chunk troubleshooting, and a reference taxonomy of music, multilingual, and general-audio SSL encoders.
>
> **Evidence Badges & Canonical Sources**: Tagged per [`README.md`](README.md) with **`[B-Official Docs & Paper]`** and **`[C-Isolated GPU Recipe]`**; all repositories and licenses match [`SOURCES.lock.json`](../SOURCES.lock.json), and [`reports/snapshots/2026-12.json`](../../../../reports/snapshots/2026-12.json) Matrix 3 serves as the canonical numeric baseline.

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

## 2. Flagship Codecs, Continuous VAEs & SSL Four-Layer License Audit

In open-source audio, checking only the GitHub root `LICENSE` badge misses major commercial compliance risks. The tables below audit **code license, weight license, upstream data and teacher lineage, and production clearance** across seven core targets, extended 2023–2026 codecs, continuous VAEs, and SSL encoders (verified `2026-12-08`).

### 2.1 Seven Core Reproduction Targets (`[B-Official Docs & Paper]`)

| Model / Tokenizer | Official Repo & Primary Paper | Sample Rate / Frame Rate | Quantizer ($Q \times V$) & Bitrate | Streaming / Algo Delay | Code License | Weight License | Upstream Data & Teacher Lineage | Commercial Verdict |
| :--- | :--- | :---: | :--- | :--- | :--- | :--- | :--- | :--- |
| **Mimi** | [kyutai-labs/moshi](https://github.com/kyutai-labs/moshi)<br>`arXiv:2410.00037` | 24 kHz<br>12.5 Hz | Split-RVQ: 1 semantic + 7–31 acoustic<br>$V=2048$; default 8-cb = **1.10 kbps** | Strictly causal<br>**80 ms** frame (250-frame window = **10 s @ 25 Hz**) | MIT (Py) /<br>Apache-2.0 (Rust) | **CC-BY-4.0** | WavLM-Large L6 distillation; no NC data taint declared | Commercial OK (attribution required) |
| **S3Tokenizer / CosyVoice 3** | [FunAudioLLM/CosyVoice](https://github.com/FunAudioLLM/CosyVoice)<br>Standalone: [xingchensong/S3Tokenizer](https://github.com/xingchensong/S3Tokenizer)<br>`arXiv:2407.05407`, `2412.10117`, `2505.17589` | 16 kHz in /<br>24 kHz out<br>25 Hz | Supervised SenseVoice bottleneck<br>v1 VQ-4096 → v2/v3 8D FSQ ($3^8=6561$), **0.32 kbps** | Chunk-aware causal flow matching<br>~150 ms first packet | Apache-2.0 | Apache-2.0 | SenseVoice-Large multilingual features and multi-task supervision | Commercial-friendly |
| **X-Codec 2.0** | [zhenye234/X-Codec-2.0](https://github.com/zhenye234/X-Codec-2.0)<br>Hub: [HKUSTAudio/xcodec2](https://huggingface.co/HKUSTAudio/xcodec2)<br>`arXiv:2502.04128` | 16 kHz<br>50 Hz | Single-layer 8D FSQ `(4,4,4,4,4,4,4,4)`<br>$4^8=65{,}536$, **0.80 kbps** | Non-streaming offline<br>(w2v-BERT2 + Vocos) | MIT | **CC-BY-NC-4.0** | Inherits multilingual public speech and Emilia NC restriction | Research only; use **NeuCodec** or clean retraining commercially |
| **Qwen-TTS-Tokenizer-12Hz** | [QwenLM/Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS)<br>`arXiv:2601.15621`, `2509.17765` | 24 kHz<br>12.5 Hz | 16-level multi-codebook (1 semantic + 15 residual)<br>$V=2048$, **2.20 kbps** + Code2Wav | Strictly causal conv<br>80 ms frame (~97 ms TTS) | Apache-2.0 | Apache-2.0 | Qwen multilingual speech pipeline; end-to-end causal decoder | Commercial-friendly |
| **FocalCodec / -Stream** | [lucadellalib/focalcodec](https://github.com/lucadellalib/focalcodec)<br>`arXiv:2502.04465`, `2509.16195` | 16 kHz<br>50 / 25 / 12.5 Hz | Single-codebook Binary Spherical Quantization (BSQ)<br>$V=2^{13}=8192$ / $2^{16}=65536$, **0.16–0.80 kbps** | Offline / causal Stream<br>**80 ms** delay | Apache-2.0 | Apache-2.0 | WavLM feature extraction and multi-stage causal distillation | Commercial-friendly (check upstream WavLM terms) |
| **MOSS-Audio-Tokenizer (CAT)** | [OpenMOSS/MOSS-Audio-Tokenizer](https://github.com/OpenMOSS/MOSS-Audio-Tokenizer)<br>`arXiv:2602.10934` | 24 kHz mono (v1)<br>48 kHz stereo (v2)<br>**12.5 Hz** | 32-layer factorized RVQ ($V=1024$/layer)<br>Variable **0.125–4.0 kbps** | CNN-free strictly causal Transformer<br>**80 ms** frame (1.6B/2B/Nano) | Apache-2.0 | Apache-2.0 | Trained from scratch on 3M hrs speech + SFX + music | Commercial-friendly (unified causal flagship) |
| **NeuCodec** | [neuphonic/neucodec](https://github.com/neuphonic/neucodec)<br>`arXiv:2509.09550` | 16 kHz in /<br>24 kHz out<br>50 Hz | Single-codebook 8D FSQ `(4,4,4,4,4,4,4,4)`<br>$4^8=65{,}536$, **800 bps (0.80 kbps)** | Low-latency / includes 42M `Distill-NeuCodec` | Apache-2.0 | Apache-2.0 | NC-free commercial speech dataset; bit-flip transmission robust | Commercial-friendly (NC-free replacement for X-Codec 2.0) |

### 2.2 Extended Codecs, Continuous VAEs, Benchmarks & Quantization Libraries (`[B-Official Docs & Paper]`)

Beyond the seven core reproduction targets, production selection benefits from tracking the following 2023–2026 discrete codecs, continuous VAEs, classic baselines, and standardized evaluation suites:

| Model / Repository | Paper & Architectural Role | Code / Weight License | Key Engineering & Compliance Notes |
| :--- | :--- | :--- | :--- |
| **MingTok-Audio (`AudioVAE`)**<br>[inclusionAI/MingTok-Audio](https://github.com/inclusionAI/MingTok-Audio) | `arXiv:2511.05516`; ~1B CNN-free strictly causal Transformer continuous VAE (50 Hz) | Apache-2.0 / Apache-2.0 | Unified understanding, generation, and editing continuous benchmark against 1B+ RVQ codecs |
| **LongCat-Audio-Codec**<br>[meituan-longcat/LongCat-Audio-Codec](https://github.com/meituan-longcat/LongCat-Audio-Codec) | `arXiv:2510.15227`; 16.67 Hz, 0.43–0.87 kbps, decoupled 1 semantic + parallel/residual acoustic codebooks | MIT / MIT | Streaming low-latency detokenizer (~100 ms) designed specifically for speech LLMs |
| **FlowDec**<br>[facebookresearch/FlowDec](https://github.com/facebookresearch/FlowDec) | `arXiv:2503.01485` (ICLR 2025); 48 kHz full-band non-adversarial discrete codec + few-step CFM postfilter | Check repo license | Bridges classical discrete coding with stochastic conditional flow-matching refinement |
| **Higgs Audio v2 Tokenizer**<br>HF: `bosonai/higgs-audio-v2-tokenizer` | [boson-ai/higgs-audio](https://github.com/boson-ai/higgs-audio); 24 kHz, **25 Hz** (hop 960) unified speech + music + SFX RVQ | **Boson Higgs Audio 2 Community License** | Fast non-diffusion transposed-conv decoder; commercial use requires inquiry with Boson AI |
| **FACodec (NaturalSpeech 3)**<br>[open-mmlab/Amphion](https://github.com/open-mmlab/Amphion) | `arXiv:2403.03100` (Microsoft Research); Factorized VQ disentangling content, prosody, timbre, and detail | MIT / verify checkpoints | Supervised losses + gradient reversal establish a foundational disentangled codec paradigm |
| **LFSC (NVIDIA)**<br>[NVIDIA/NeMo](https://github.com/NVIDIA/NeMo) | `arXiv:2409.12117`; 21.5 Hz, 1.89 kbps FSQ + adversarial training low-frame-rate speech codec | Apache-2.0 / per checkpoint | Demonstrates fast Speech LLM training and inference via low-rate FSQ |
| **SoundStorm / AudioLM** | `arXiv:2305.09636` / `2209.03143` (Google); MaskGIT-style parallel non-AR RVQ acoustic token generation | Closed weights (community reimpls) | Established hierarchical semantic + acoustic coding and parallel masked decoding (precursor to MaskGCT) |
| **Stable Audio Open (`Oobleck VAE`)**<br>[Stability-AI/stable-audio-tools](https://github.com/Stability-AI/stable-audio-tools) | `arXiv:2407.14358`; canonical 44.1 kHz stereo continuous Audio-VAE | MIT / **Stability Community License (<1M USD ARR)** | Continuous-latent general-audio counterpart to discrete DAC/EnCodec; watch ARR threshold |
| **ZipCodec**<br>[lucadellalib/zipcodec](https://github.com/lucadellalib/zipcodec) | `arXiv:2609.11642`; 16 kHz, **6.25 Hz** (160 ms causal hop, 0.80 kbps) scalar spherical quantization | Apache-2.0 / Apache-2.0 | 842M research ultra-low-frame-rate codec, single-stream CPU real-time; check exported API class |
| **XY-Tokenizer / FireRedTTS-2** | `arXiv:2506.23325` (12.5 Hz 8-RVQ 1.00 kbps); `arXiv:2509.02020` (12.5 Hz 16-RVQ 2.20 kbps) | Verify repo root licenses | `XY-Tokenizer` mitigates semantic-acoustic conflict; `FireRedTTS-2` streams at ~140 ms TTFA |
| **DAC**<br>[descriptinc/descript-audio-codec](https://github.com/descriptinc/descript-audio-codec) | `arXiv:2306.06546`; 44.1 kHz high-fidelity general audio & music baseline (9-RVQ, ~8 kbps) | MIT / MIT | Non-causal default; Snake activations and factorized $\ell_2$-normalized codebooks |
| **EnCodec**<br>[facebookresearch/encodec](https://github.com/facebookresearch/encodec) | `arXiv:2210.13438`; 24 kHz mono (75 Hz, **causal**) / 48 kHz stereo (150 Hz, **non-causal**) | MIT / **CC-BY-NC-4.0** | Encoder downsampling strides are **`(2, 4, 5, 8)`** (decoder reversed `(8, 5, 4, 2)`); NC weights |
| **BigCodec**<br>[Aria-K-Alethia/BigCodec](https://github.com/Aria-K-Alethia/BigCodec) | `arXiv:2409.05377` (**Univ. of Tokyo & Microsoft Research**); 159M single-codebook (80 Hz, 1.04 kbps) | MIT / MIT | **Non-causal** BiLSTM demonstrating encoder capacity traded for single-codebook quality |
| **SpeechTokenizer / WavTokenizer / DualCodec / MiMo** | `SpeechTokenizer` (50 Hz 8-RVQ); `WavTokenizer` (single-codebook iSTFT); `DualCodec` (`Amphion`); `MiMo-Audio-Tokenizer` (1.2B 25 Hz) | Apache-2.0 / MIT (watch `DualCodec` Emilia NC) | `MiMo-Audio-Tokenizer` pairs with 4x patch aggregation (6.25 Hz) in MiMo-Audio-7B |
| **Codec-SUPERB, DASB & VQ Library** | `Codec-SUPERB` (`arXiv:2402.13071`); `DASB` (`arXiv:2406.14294`); [`vector-quantize-pytorch`](https://github.com/lucidrains/vector-quantize-pytorch) | Apache-2.0 / MIT | Multi-task codec evaluation suites beyond raw PESQ plus pure-PyTorch quantization reference code |

### 2.3 Landmark SSL Encoders: Music, Massively Multilingual, JEPA & Syllabic (`[B-Official Docs & Paper]`)

Complementing Chapter 2's speech SSL coverage (`HuBERT`, `WavLM`, `Whisper`), the table below indexes three essential encoder lineages:

| Encoder Lineage | Landmark Models & Verified Papers | Official Repos / Ecosystem | Architectural Significance |
| :--- | :--- | :--- | :--- |
| **Music SSL & Cross-Modal MIR** | **MERT** (`2306.00107`), **MuQ / MuQ-MuLan** (`2501.01108`), **CLaMP 2** (`2410.13267`), **CLaMP 3** (`2502.10362`) | `yizhilll/MERT`, `tencent-ailab/MuQ`, `sanderwood/clamp3` | `MERT` blends RVQ-VAE + CQT music teachers; `MuQ` adds bilingual music-text alignment; `CLaMP 3` unifies audio, MIDI, sheet music, and text |
| **Massively Multilingual Speech SSL** | **Google USM** (`2303.01037`, 2B / 12M h / 300+ langs), **XLS-R** (`2111.09296`, 128 langs), **Meta MMS** (`2305.13516`, 1,000+ langs), **Omnilingual ASR** (`2511.09690`, 7B / 1,600+ langs) | `facebookresearch/omnilingual-asr` (**Apache-2.0**), HF `facebook/mms-*` | Maps SSL scaling from 960 h English to 12M h and 1,600+ languages; `Omnilingual ASR` ships Apache-2.0 weights |
| **General Audio JEPA & Event Probing** | **Audio-JEPA** (`2507.02915`), **WavJEPA** (`2509.23238`, raw-waveform latent prediction), **Whisper-AT** (`2307.03183`) | `LudovicTuncay/Audio-JEPA`, `labhamlet/wavjepa`, `YorickHe/Whisper-AT` | `Audio-JEPA`/`WavJEPA` predict abstract latents without waveform reconstruction; `Whisper-AT` proves frozen Whisper encoders retain strong audio event cues |
| **Syllabic & Articulatory Coding** | **Sylber** (`2410.07168`, ~4–5 Hz syllabic embeddings), **SPARC** (`2406.12998`, 14-ch 50 Hz vocal-tract kinematics) | `Berkeley-Speech-Group/sylber`, `cheoljun95/Speech-Articulatory-Coding` | Compresses speech to near-text syllabic or articulatory rates, linking Chapter 3 ultra-low rates and Chapter 18 clinical speech |

---

## 3. Cross-Repo Tensor Axis Bridge & Numerical Contracts (`N9`)

Open-source audio repositories disagree sharply on tensor axis ordering for waveforms, discrete codebooks, and acoustic frames. Passing one library's codes straight into another library's scheduler or LLM embedding table can silently transpose $Q$ and $T$: the forward pass still executes, but outputs collapse into noise.

### 3.1 Input/Output Tensor Contract Matrix for Seven Codecs

| Codec / Wrapper API | Encode Input Waveform | Encode Output Codes | Codebook Depth $Q$ & Index Range | Decode Output Waveform | Frame Hop (Samples) |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **Mimi (`moshi` / HF `MimiModel`)** | `(B, 1, T_wav)` | **`(B, Q, T)`** | $Q \in [1, 32]$ (default 8), `0..2047` | `(B, 1, T_wav)` | 1,920 (@24 kHz) |
| **S3Tokenizer (`CosyVoice 2/3`)** | `(B, T_mel, 128)` or 16k wav | **`(B, T)`** (single stream) | $Q = 1$, `0..6560` ($3^8$) | Flow matching + HiFTNet `(B, T_24k)` | 640 (@16 kHz) |
| **X-Codec 2.0 (`xcodec2`)** | `(B, T_wav)` | **`(B, 1, T)`** or `(B, T)` | $Q = 1$, `0..65535` (8D FSQ $4^8$) | `(B, 1, T_wav)` | 320 (@16 kHz) |
| **Qwen-TTS-Tokenizer-12Hz** | `(B, T_wav)` / list wrapper | **`(B, T, Q)`** (frame-major) or `(T, 16)` | $Q = 16$, `0..2047` | `(B, T_wav)` @24 kHz | 1,920 (@24 kHz) |
| **FocalCodec / -Stream** | `(B, T_wav)` | **`(B, T)`** (single-stream BSQ) | $Q = 1$, `0..8191` / `65535` | `(B, T_wav)` @16 kHz | 320 / 640 / 1,280 |
| **MOSS-Audio-Tokenizer (CAT)** | `(B, C, T_wav)` | **`(Q, B, T)`** (slice top-$k$ RVQ) | $Q \le 32$, `0..1023` | `(B, C, T_wav)` @24/48 kHz | 1,920 (@24k) / 3,840 (@48k) |
| **NeuCodec** | `(B, 1, T_wav)` | **`(B, 1, T)`** | $Q = 1$, `0..65535` (8D FSQ `[4]*8`) | `(B, 1, T_wav)` @24 kHz | 320 (@16k) / 480 (@24k) |
| **Repo Zero-GPU Kernel (`math_foundations`)** | `(T_wav,)` | **`(T, Q)`** (aligned to delay matrix) | Arbitrary $Q$ | `(T_wav,)` | Configurable |

### 3.2 Canonical Axis Adapter (Preventing Silent `(B, Q, T)` / `(B, T, Q)` Swaps)

When assembling multi-repo training or evaluation pipelines, normalize all discrete codes to a single internal convention (such as `(B, Q, T)`) at ingestion and assert both codebook count and vocabulary bounds before feeding any delay scheduler or language model:

```python
import torch


def to_canonical_bqt(
    codes: torch.Tensor,
    expected_q: int,
    vocab_size: int,
    src_layout: str | None = None,
) -> torch.Tensor:
    """Convert 1D-3D discrete codes to (B, Q, T) with non-empty, layout, and range checks (Appendix A Rule N9)."""
    if codes.numel() == 0:
        raise ValueError("Discrete code tensor must be non-empty (numel == 0)")

    if src_layout is not None:
        layout = src_layout.upper()
        if layout == "T":
            if codes.ndim != 1 or expected_q != 1:
                raise ValueError(f"src_layout='T' requires 1D tensor and expected_q=1, got {tuple(codes.shape)}, q={expected_q}")
            codes = codes.unsqueeze(0).unsqueeze(0)
        elif layout == "BT":
            if codes.ndim != 2 or expected_q != 1:
                raise ValueError(f"src_layout='BT' requires 2D tensor and expected_q=1, got {tuple(codes.shape)}, q={expected_q}")
            codes = codes.unsqueeze(1)
        elif layout == "TQ":
            if codes.ndim != 2 or codes.shape[1] != expected_q:
                raise ValueError(f"src_layout='TQ' mismatch for shape {tuple(codes.shape)} (expected_q={expected_q})")
            codes = codes.transpose(0, 1).unsqueeze(0).contiguous()
        elif layout == "QT":
            if codes.ndim != 2 or codes.shape[0] != expected_q:
                raise ValueError(f"src_layout='QT' mismatch for shape {tuple(codes.shape)} (expected_q={expected_q})")
            codes = codes.unsqueeze(0)
        elif layout == "BQT":
            if codes.ndim != 3 or codes.shape[1] != expected_q:
                raise ValueError(f"src_layout='BQT' mismatch for shape {tuple(codes.shape)} (expected_q={expected_q})")
        elif layout == "BTQ":
            if codes.ndim != 3 or codes.shape[2] != expected_q:
                raise ValueError(f"src_layout='BTQ' mismatch for shape {tuple(codes.shape)} (expected_q={expected_q})")
            codes = codes.transpose(1, 2).contiguous()
        else:
            raise ValueError(f"Unsupported src_layout={src_layout!r} (expected one of T/BT/TQ/QT/BQT/BTQ)")
    elif codes.ndim == 1:
        if expected_q != 1:
            raise ValueError(f"1D code tensor requires single-codebook expected_q=1, got expected_q={expected_q}")
        codes = codes.unsqueeze(0).unsqueeze(0)  # (T,) -> (1, 1, T)
    elif codes.ndim == 2:
        if expected_q == 1:
            codes = codes.unsqueeze(1)  # (B, T) -> (B, 1, T)
        elif codes.shape[-2] == expected_q and codes.shape[-1] == expected_q:
            raise ValueError(
                f"Ambiguous square 2D shape {tuple(codes.shape)} for (T, Q)/(Q, T); pass explicit src_layout to prevent Appendix A N9 swap"
            )
        elif codes.shape[1] == expected_q:
            codes = codes.transpose(0, 1).unsqueeze(0).contiguous()  # (T, Q) -> (1, Q, T)
        elif codes.shape[0] == expected_q:
            codes = codes.unsqueeze(0)  # (Q, T) -> (1, Q, T)
        else:
            raise ValueError(f"Cannot disambiguate 2D shape {tuple(codes.shape)} (expected_q={expected_q})")
    elif codes.ndim == 3:
        if codes.shape[-2] == expected_q and codes.shape[-1] == expected_q:
            raise ValueError(
                f"Ambiguous square 3D shape {tuple(codes.shape)} for (B, Q, T)/(B, T, Q); pass explicit src_layout to prevent Appendix A N9 swap"
            )
        elif codes.shape[1] == expected_q:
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
3. **Streaming chunk alignment and sliding-window clock-rate traps**: Both Mimi and MOSS-Audio-Tokenizer (24 kHz, 12.5 Hz) use a `1920`-sample hop, while LongCat-Audio-Codec (24 kHz, 16.67 Hz) uses `1440` samples; non-multiple chunks inject zero-padding phase clicks. Furthermore, Mimi's `encoder_transformer` runs at **25 Hz** before stride-2 downsampling, so its `250`-frame sliding window equals **`10.0 s`** (not 20 s). Likewise, EnCodec's encoder uses strides `(2, 4, 5, 8)` (decoder reversed), and its 48 kHz stereo checkpoint is **non-causal**.
4. **Mimi variable-codebook truncation drift**: One Mimi checkpoint supports inference-time `num_quantizers` of `6` (0.83 kbps), `8` (1.10 kbps), or `16` (2.20 kbps). Always print active codebook count and resulting bitrate in evaluation logs so 6-codebook runs are never compared against 2.20 kbps competitors on PESQ.
5. **Mixing HTK and Slaney Mel filterbanks**: When training custom vocoders or extracting 128-bin Log-Mel features for S3Tokenizer, mixing `librosa`'s default equal-area Slaney normalization during training with equal-peak HTK filters at inference introduces more than 10 dB of high-frequency spectral tilt (see Chapter 2, Figure 9).

---

## 5. Minimal Isolated-Environment Reproduction Recipes (`[C-Isolated GPU Recipe]`)

Each of the seven scripts below targets an isolated GPU or CPU environment and follows a four-step loop: load a fixed-rate waveform, encode and verify tensor shape and bitrate, decode back to audio, and save the comparison WAV. Configure `HF_HOME` beforehand when pulling checkpoints from Hugging Face.

### 5.1 Mimi (Kyutai 12.5 Hz Causal Split-RVQ)

- **Official Repo**: [`kyutai-labs/moshi`](https://github.com/kyutai-labs/moshi) · Hugging Face: `kyutai/mimi`
- **Core Architecture**: 24 kHz causal SEANet `(4, 5, 6, 8)` downsamples to **25 Hz**, feeds an 8-layer causal Transformer (`d=512`, 8 heads, `250`-frame sliding window = **`10.0 s` at 25 Hz**, not 20 s), and applies a stride-2 causal conv to reach **12.5 Hz** ($1920\times$ total) → 1 semantic VQ (WavLM-Large L6 distilled) + 7–31 parallel acoustic RVQ levels.

```bash
# Option A: via Hugging Face Transformers (zero build step, fastest reproduction)
pip install "transformers>=4.49" "torch>=2.4" "torchaudio>=2.4" "soundfile"
# Option B: official native streaming package (supports streaming_forever ring state)
pip install moshi
```

```python
import soundfile as sf
import torch
from transformers import MimiModel

device = "cuda" if torch.cuda.is_available() else "cpu"
model_id = "kyutai/mimi"
model = MimiModel.from_pretrained(model_id).to(device).eval()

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

- **Official Repo**: [`FunAudioLLM/CosyVoice`](https://github.com/FunAudioLLM/CosyVoice) · Standalone wrapper: [`xingchensong/S3Tokenizer`](https://github.com/xingchensong/S3Tokenizer) (Apache-2.0)
- **Core Architecture & Versioning**: `v1` uses 50/25 Hz single-codebook VQ ($V=4096$); `v2` inserts an 8D FSQ bottleneck ($L=[3]^8 \implies V=6561$, 25 Hz) inside SenseVoice-Large; `v3` (CosyVoice 3) extends 25 Hz 8D FSQ with multi-task supervision, decoded to 24 kHz via chunk-aware causal OT-CFM + HiFTNet.

```bash
git clone --recursive https://github.com/FunAudioLLM/CosyVoice.git
cd CosyVoice
pip install -r requirements.txt
# To extract 25 Hz S3Tokenizer v2/v3 tokens standalone, you may also install community wrapper s3tokenizer
```

```python
import sys
import torch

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

- **Official Repo**: [`zhenye234/X-Codec-2.0`](https://github.com/zhenye234/X-Codec-2.0) · Hub: [`HKUSTAudio/xcodec2`](https://huggingface.co/HKUSTAudio/xcodec2) · Paper: `arXiv:2502.04128`
- **Core Architecture**: Fuses multilingual w2v-BERT 2.0 semantic features with an acoustic encoder through a single 8D FSQ `(4, 4, 4, 4, 4, 4, 4, 4)` codebook ($4^8 = 65{,}536$, 50 Hz, 0.80 kbps) and a Vocos iSTFT decoder. Because weights carry **CC-BY-NC-4.0** (Emilia NC inheritance), commercial products should switch to Apache-2.0 **NeuCodec** in §5.7.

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
layout = "TQ" if codes_tq.ndim == 2 else "BTQ"
codes_bqt = to_canonical_bqt(codes_tq, expected_q=16, vocab_size=2048, src_layout=layout)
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

### 5.6 MOSS-Audio-Tokenizer (12.5 Hz CNN-Free Causal Transformer, Apache-2.0)

- **Official Repo**: [`OpenMOSS/MOSS-Audio-Tokenizer`](https://github.com/OpenMOSS/MOSS-Audio-Tokenizer) · Paper: `arXiv:2602.10934` (OpenMOSS / Fudan Univ.)
- **Core Architecture**: A homogeneous, CNN-free strictly causal Transformer (CAT) trained from scratch on 3M hours of speech, sound effects, and music. It emits 12.5 Hz, 32-layer factorized RVQ tokens ($V=1024$/layer) with inference-time bitrate scaling from **0.125 to 4.0 kbps** across v1 (1.6B 24 kHz mono), v2 (2B 48 kHz stereo), and Nano (~20–22M) Apache-2.0 checkpoints.

```bash
pip install "torch>=2.4" "torchaudio>=2.4" "transformers>=4.49" "accelerate" "soundfile"
```

```python
import soundfile as sf
import torch
import torchaudio
from transformers import AutoModel

device = "cuda" if torch.cuda.is_available() else "cpu"
model_id = "OpenMOSS-Team/MOSS-Audio-Tokenizer"
model = AutoModel.from_pretrained(
    model_id, trust_remote_code=True, low_cpu_mem_usage=True
).eval().to(device)

wav, sr = torchaudio.load("sample.wav")
if sr != model.sampling_rate:
    wav = torchaudio.functional.resample(wav, sr, model.sampling_rate)
n_ch = model.config.number_channels
wav = wav.repeat(n_ch, 1) if wav.shape[0] == 1 else wav[:n_ch]
wav = wav.unsqueeze(0).to(device)  # (B=1, C, T_wav)

with torch.no_grad():
    # Pass chunk_duration=0.08 for streaming long-form audio chunks
    enc = model.encode(wav, return_dict=True)
    # Compare full 32-RVQ (4.0 kbps) against truncated 8-RVQ (1.0 kbps)
    for n_q in (8, 32):
        dec = model.decode(enc.audio_codes[:n_q], return_dict=True)
        audio_np = dec.audio.squeeze(0).transpose(0, 1).cpu().numpy()
        print(f"[MOSS-CAT n_q={n_q}] codes={tuple(enc.audio_codes[:n_q].shape)}, bitrate={12.5 * n_q * 10 / 1000:.2f} kbps")
        sf.write(f"out_moss_q{n_q}.wav", audio_np, model.sampling_rate)
```

### 5.7 NeuCodec (50 Hz 8D FSQ NC-Free Commercial Single-Codebook, 800 bps)

- **Official Repo**: [`neuphonic/neucodec`](https://github.com/neuphonic/neucodec) · Paper: `arXiv:2509.09550` (Julian et al., Neuphonic)
- **Core Architecture**: Built for speech LMs requiring an NC-free commercial license chain. It uses **8D FSQ `(4, 4, 4, 4, 4, 4, 4, 4)`** ($4^8 = 65{,}536$, 50 Hz x 16 bits = **800 bps / 0.80 kbps**), encoding 16 kHz speech and reconstructing 24 kHz waveforms. Built-in FSQ coordinate redundancy preserves intelligibility under 10%–20% channel bit flips; a 42M `Distill-NeuCodec` (`encRTF = 0.003`) serves edge targets.

```bash
pip install neucodec
```

```python
import soundfile as sf
import torch
from neucodec import NeuCodec

device = "cuda" if torch.cuda.is_available() else "cpu"
codec = NeuCodec.from_pretrained("neuphonic/neucodec").to(device).eval()

# NeuCodec encodes 16 kHz (B, 1, T) and decodes 24 kHz waveforms
wav_16k = load_mono_audio("sample.wav", target_sr=16000).to(device)  # (1, 1, T_16k)
with torch.no_grad():
    fsq_codes = codec.encode_code(wav_16k)  # (1, 1, T_50hz), 8D FSQ [4]*8 -> 0..65535
    recon_24k = codec.decode_code(fsq_codes).squeeze().cpu().numpy()

print(f"[NeuCodec] codes={tuple(fsq_codes.shape)}, 8D FSQ [4]*8 = 800 bps -> 24 kHz")
sf.write("out_neucodec_24k.wav", recon_24k, 24000)
```

---

## 6. Reproduction Pareto Anchors & Canonical Benchmark Pointer (`[B-Official Docs & Paper]`)

To eliminate drift across duplicated tables, [`reports/snapshots/2026-12.json`](../../../../reports/snapshots/2026-12.json) (**Matrix 3**) and [`06_benchmarks_errata_and_licenses.md`](06_benchmarks_errata_and_licenses.md) (`HB-06`) serve as the canonical numeric reference for exhaustive codec comparisons. The compact tables below retain only Pareto anchors directly matching §5 recipes, collapsing `FocalCodec` to two Pareto points.

### 6.1 LibriSpeech `test-clean` Signal & Perceptual Anchors (Synced to `2026-12.json` Matrix 3)

| Codec / Tokenizer | Source Table | Streaming & Frame Rate | Codebook Config | Bitrate (kbps) | PESQ-WB $\uparrow$ | STOI $\uparrow$ | UTMOS $\uparrow$ | SIM $\uparrow$ |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Ground Truth** | X-Codec2 / BigCodec | — | 16 kHz reference | — | 4.64 | 1.00 | 4.09 | 1.00 |
| **MOSS-Audio-Tokenizer v2 (32-cb)** | `arXiv:2602.10934` | Causal / 12.5 Hz | $32 \times 1024$ RVQ | 4.00 | **~3.75** | **~0.97** | N/A | **~0.97** |
| **Qwen-TTS-Tokenizer-12Hz** | Qwen3-TTS Tab. 4 (`2601.15621`) | Causal / 12.5 Hz | $16 \times 2048$ RVQ | 2.20 | **3.21** | **0.96** | **4.16** | **0.95** |
| **Mimi (16-cb)** | Qwen3-TTS Tab. 4 (`2601.15621`) | Causal / 12.5 Hz | $16 \times 2048$ RVQ | 2.20 | 2.88 | 0.94 | 3.87 | 0.87 |
| **MOSS-Audio-Tokenizer (8-cb)** | `arXiv:2602.10934` | Causal / 12.5 Hz | $8 \times 1024$ RVQ | 1.00 | ~2.87 | ~0.94 | N/A | ~0.88 |
| **X-Codec 2.0** *(NC weights)* | `2502.04128` / Qwen3-TTS Tab. 4 | Non-streaming / 50.0 Hz | 8D FSQ `[4]*8` | 0.80 | 2.44 | 0.92 | 4.13 | 0.82 |
| **Mimi (8-cb Default)** | Moshi (`2410.00037`) | Causal / 12.5 Hz | $8 \times 2048$ RVQ | 1.10 | 2.26 | 0.90 | 3.50 | 0.70 |

> **NeuCodec Separate Protocol Note (`arXiv:2509.09550` Tab. 2)**: The paper reports clean reconstruction on a **CMU-Arctic subset**—`NeuCodec` (635M, 24 kHz decode) scores STOI `0.90`, PESQ `2.04`, WER `2.6%`, `encRTF = 0.018`, while `Distill-NeuCodec` (42M, 24 kHz) achieves STOI `0.91`, PESQ `2.12`, WER `2.8%`, `encRTF = 0.003`. LibriSpeech `test-clean` is evaluated under 10%–20% bit-flip channel noise; keep protocols separate from clean LibriSpeech rows.

### 6.2 Ultra-Low-Bitrate Generative Pareto Pair (UTMOS / `Whisper-small` dWER / SIM)

At ultra-low bitrates, `FocalCodec` relaxes sample-level phase alignment. We retain strictly two Pareto anchors—the **offline extreme** and **80 ms causal streaming** checkpoints (see `2026-12.json` Matrix 3, `Codec-SUPERB`, and `DASB` for full sweeps):

| Codec Anchor | Source Paper | Streaming & Algo Delay | Frame Rate (Hz) | Bitrate (kbps) | UTMOS $\uparrow$ | dWER (%) $\downarrow$ | SIM (%) $\uparrow$ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **FocalCodec @12.5 (Offline Extreme)** | `arXiv:2502.04465` | Offline non-streaming | 12.5 | **0.16** | **4.22** | 7.94 | 93.9 |
| **FocalCodec-S@50-65k (Causal Stream)** | `arXiv:2509.16195` | Causal streaming / **80 ms** | 50.0 | 0.80 | 3.85 | **3.68** | **97.0** |

---

## 7. Engineering Selection Checklist

Filter candidates top-down by hard product constraints rather than chasing a single leaderboard headline score:

- **Strict full-duplex low latency with end-to-end causal decoding**: Prefer **MOSS-Audio-Tokenizer** (Apache-2.0, 12.5 Hz CNN-free causal, unified speech + SFX + music with variable bitrate), **Qwen-TTS-Tokenizer-12Hz** (Apache-2.0, 2.20 kbps, 97 ms TTFA), **LongCat-Audio-Codec** (MIT, 16.67 Hz, ~100 ms), or **Mimi** (CC-BY-4.0, 80 ms frame, 1.10 kbps).
- **Single-codebook flat vocabulary plugged directly into a standard text LLM**: For commercial compliance, choose **NeuCodec** (Apache-2.0, 8D FSQ `[4]*8`, zero NC data taint), **S3Tokenizer / CosyVoice 3** (Apache-2.0 with causal flow matching), or **FocalCodec** (Apache-2.0). For academic LLaSA reproduction, **X-Codec 2.0** remains available (CC-BY-NC-4.0 weights).
- **Music, polyphonic vocals, complex SFX, or continuous latents**: Switch to **MOSS-Audio-Tokenizer v2 (48 kHz)**, **DAC (44.1 kHz)**, **FlowDec (48 kHz)**, **MingTok-Audio (50 Hz causal continuous VAE)**, or **Stable Audio Open Oobleck VAE (44.1 kHz stereo)** (respecting ARR license terms).

---

## References

1. Défossez A., Mazaré L., Orsini M., et al. *Moshi: a speech-text foundation model for real-time dialogue*. `arXiv:2410.00037`, 2024.
2. Du Z., Chen Q., Zhang S., et al. *CosyVoice* (`arXiv:2407.05407`); *CosyVoice 2* (`arXiv:2412.10117`); *CosyVoice 3* (`arXiv:2505.17589`).
3. Ye Z., Sun P., Lei J., et al. *Codec Does Matter: Exploring the Semantic Shortcoming of Codec for Audio Language Model* (`arXiv:2408.17175`); *Llasa: Scaling Train-Time and Inference-Time Compute for Llama-based Speech Synthesis (X-Codec 2.0)* (`arXiv:2502.04128`).
4. Xu J., et al. (Qwen Team). *Qwen3-Omni Technical Report* (`arXiv:2509.17765`); Hu H., et al. (Qwen Team). *Qwen3-TTS Technical Report* (`arXiv:2601.15621`).
5. Della Libera L., et al. *FocalCodec* (`arXiv:2502.04465`); *FocalCodec-Stream* (`arXiv:2509.16195`); *ZipCodec* (`arXiv:2609.11642`).
6. Julian H., Beeson R., Konathala L., Ulin J., Gao J. (Neuphonic). *Finite Scalar Quantization Enables Redundant and Transmission-Robust Neural Audio Compression at Low Bit-rates*. `arXiv:2509.09550`, 2025.
7. Gong Y., et al. (OpenMOSS Team, Fudan Univ.). *MOSS-Audio-Tokenizer: Scaling Audio Tokenizers for Future Audio Foundation Models*. `arXiv:2602.10934`, 2026.
8. Yan C., et al. (inclusionAI / Ant Group). *Ming-UniAudio: Speech LLM for Joint Understanding, Generation and Editing with Unified Representation (MingTok-Audio)*. `arXiv:2511.05516`, 2025.
9. Zhao X., et al. (Meituan LongCat Team). *LongCat-Audio-Codec: An Audio Tokenizer and Detokenizer Solution Designed for Speech Large Language Models*. `arXiv:2510.15227`, 2025.
10. Welker S., Le M., Chen R. T. Q., et al. *FlowDec: A flow-based full-band general audio codec with high perceptual quality*. `arXiv:2503.01485`, ICLR 2025.
11. Ju Z., et al. (Microsoft Research). *NaturalSpeech 3: Zero-Shot Speech Synthesis with Factorized Codec and Diffusion Models (FACodec)*. `arXiv:2403.03100`, 2024.
12. Casanova E., et al. (NVIDIA). *Low Frame-rate Speech Codec (LFSC)*. `arXiv:2409.12117`, 2024.
13. Borsos Z., et al. (Google). *AudioLM* (`arXiv:2209.03143`); *SoundStorm: Efficient Parallel Audio Generation* (`arXiv:2305.09636`).
14. Evans Z., Pons J., et al. (Stability AI). *Stable Audio Open (Oobleck VAE)*. `arXiv:2407.14358`, 2024.
15. Défossez A., Copet J., Synnaeve G., Adi Y. *High Fidelity Neural Audio Compression (EnCodec)*. `arXiv:2210.13438`, 2022; Kumar R., et al. *DAC*. `arXiv:2306.06546`, 2023.
16. Xin D., Tan X., Takamichi S., Saruwatari H. (Univ. of Tokyo & Microsoft Research). *BigCodec: Pushing the Limits of Low-Bitrate Neural Speech Codec*. `arXiv:2409.05377`, 2024.
17. Li J., et al. *DualCodec* (`arXiv:2505.13000`); Gong Y., et al. *XY-Tokenizer* (`arXiv:2506.23325`); FireRedTeam. *FireRedTTS-2* (`arXiv:2509.02020`).
18. Wu H., et al. *Codec-SUPERB* (`arXiv:2402.13071`); Mousavi P., et al. *DASB: Discrete Audio and Speech Benchmark* (`arXiv:2406.14294`).
19. Music, Multilingual & JEPA SSL Landmarks: *MERT* (`arXiv:2306.00107`); *MuQ* (`arXiv:2501.01108`); *CLaMP 2/3* (`arXiv:2410.13267`, `2502.10362`); *Google USM* (`arXiv:2303.01037`); *XLS-R* (`arXiv:2111.09296`); *MMS* (`arXiv:2305.13516`); *Omnilingual ASR* (`arXiv:2511.09690`); *Audio-JEPA* (`arXiv:2507.02915`); *WavJEPA* (`arXiv:2509.23238`); *Whisper-AT* (`arXiv:2307.03183`); *Sylber* (`arXiv:2410.07168`); *SPARC* (`arXiv:2406.12998`).
