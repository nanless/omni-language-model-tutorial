# Handbook 01: Neural Audio Codecs and Speech Tokenizer Reproduction (HB-01)

🌐 [简体中文](../research/01_codecs_and_tokenizers.md) ｜ **English**

> **Beginner Four-Question Orientation Card**
>
> - **When to read**: Read this after v3.0 [Chapter 17](../../../../chapters_en/17_pluggable-speech-output-codecs.md) on pluggable output interfaces and RVQ/FSQ, or when mapping [Chapter 35](../../../../chapters_en/35_elective-modern-acoustic-generation.md) acoustic generation theory to real open-source codecs and debugging sample-rate or axis-order bugs.
> - **What you gain**: Compress a 24 kHz clip into a `(1, 8, 25)` code matrix on an everyday laptop, and master tensor contracts and commercial license boundaries for seven flagship codecs (including `MOSS-Audio-Tokenizer v1/v2/Nano`).
> - **10-minute minimal path**: Run only the 20-line `kyutai/mimi` Hello-World in §1 (CPU-friendly) and compare `Q=8` vs. `Q=16` bitrate and reconstruction quality.
> - **What to skip first**: If you only call cloud omni APIs or run text-side fine-tuning, skip §4.2–§4.7 and return when choosing a custom codec.

> **Handbook Scope and v3.0 Chapter Mapping** (Information cutoff: 2026-12-25): In the v3.0 nine-volume architecture, this handbook anchors **Vol. 3 [Chapter 17 (Pluggable Speech Output Interfaces and Neural Audio Codecs)](../../../../chapters_en/17_pluggable-speech-output-codecs.md)** and **Vol. 6 [Chapter 35 (Elective Modern Acoustic Generation Mathematical SSOT)](../../../../chapters_en/35_elective-modern-acoustic-generation.md)**, bridging upstream to Vol. 1 [Chapter 2](../../../../chapters_en/02_audio-io-physics-classical-features.md) and [Chapters 4–5](../../../../chapters_en/04_continuous-audio-encoders-alignment.md) (legacy pure-NumPy packages remain accessible as `ch02`/`ch03` via `omni_lab.py`). It progresses in four steps: **20-line runnable Hello-World → core upstream source anatomy → critical flag red-line table → isolated recipes for seven flagship codecs**.
>
> **Evidence Badges and Single Source**: Tagged per [`README.md`](README.md) with **`[A-Source Verified]`**, **`[B-Official Docs & Paper]`**, and **`[C-Isolated GPU Recipe]`**. Complete codec taxonomies, Pareto leaderboards, and four-layer open-source licenses live canonically in the interactive [Ecosystem Dashboard (`ecosystem.html`)](../../../../site_en/ecosystem.html#tab-sota) (rendered from [`reports/snapshots/2026-12.json`](../../../../reports/snapshots/2026-12.json) and [`SOURCES.lock.json`](../SOURCES.lock.json)) and [HB-06](06_benchmarks_errata_and_licenses.md#sec-3-3).

| v3.0 Chapter and Volume | Core Boundary (Preventing Duplicate Derivations) | Mapped Source Code and HF Specimens |
| :--- | :--- | :--- |
| **Vol. 1 [Ch. 2](../../../../chapters_en/02_audio-io-physics-classical-features.md) / [Ch. 4–5](../../../../chapters_en/04_continuous-audio-encoders-alignment.md)** | Sample-rate resampling, HTK/Slaney mel scales, and SSL teacher representations | §3 mel red lines, WavLM distillation, and `ch02` pure-NumPy kernel |
| **Vol. 3 [Ch. 17](../../../../chapters_en/17_pluggable-speech-output-codecs.md) (Interface SSOT)** | Six Thinker→Talker pluggable output protocols, VQ-STE/EMA/RVQ/FSQ (`G24`), the `6.25 Hz` cliff (`arXiv:2606.16969`), and vocoder phase/OLA/TTFA budgets (`G25`) | §2 Split-RVQ/8D FSQ/N9 axis contracts, §3.1 four vocoders, §4.1–§4.7 codecs; HF specimens `#08` (`kyutai/mimi`), `#19` (`Qwen3-TTS-12Hz`) |
| **Vol. 6 [Ch. 35](../../../../chapters_en/35_elective-modern-acoustic-generation.md) (Generation Math SSOT)** | AR/hybrid TTS stability, sole OT-CFM mathematical SSOT (`G39`), tokenizer-free continuous latents (`MELLE`/`σ-VAE`/`VibeVoice`/`Pocket-TTS`), and block diffusion/`VRPO` | §4.2 S3 Tokenizer flow-matching bridge, §4.6 `MOSS-Audio-Tokenizer` wideband foundation; HF specimens `#12` (`VibeVoice-1.5B`), `#15` (`MiMo Tokenizer`) |

---

<a name="sec-1"></a>

## 1. 20-Line Runnable Hello-World `[Tier 0 CPU]`

Skip the large selection matrices for now and run a real neural audio codec round-trip on an ordinary laptop CPU. The repo bundles a 2.0 s deterministic test clip [`codes/chapters/ch00/audio/ch00_pcm_16bit.wav`](../audio/ch00_pcm_16bit.wav) (16 kHz); resampled to 24 kHz, it yields exactly `48,000 = 25 × 1920` samples—zero trailing remainder—ready for `kyutai/mimi` encoding and waveform reconstruction.

First create a lightweight isolated environment outside the repository (do not install into the root zero-GPU `.venv`):

```bash
# Create an isolated venv outside the repo (runs on laptop CPU; auto-accelerates on NVIDIA GPU)
uv venv ~/venvs/omni-codecs-2026 --python 3.11
source ~/venvs/omni-codecs-2026/bin/activate
uv pip install "torch>=2.4" "torchaudio>=2.4" "soundfile" "transformers>=4.49"
```

Save the 20-line driver and mono audio loader below as `hello_mimi.py` and run it to inspect the discrete code matrix shape, the first five semantic token IDs, and the bitrate step between 8 and 16 codebooks:

```python
import soundfile as sf
import torch
import torchaudio
from transformers import MimiModel


def load_mono_audio(path: str, target_sr: int) -> torch.Tensor:
    """Load mono float32 waveform in canonical (1, 1, T_wav) shape clipped to [-1, 1]."""
    wav, sr = torchaudio.load(path)
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, orig_freq=sr, new_freq=target_sr)
    return wav.to(torch.float32).clamp(-1.0, 1.0).unsqueeze(0)


device = "cuda" if torch.cuda.is_available() else "cpu"
model = MimiModel.from_pretrained("kyutai/mimi").to(device).eval()
wav_24k = load_mono_audio("codes/chapters/ch00/audio/ch00_pcm_16bit.wav", 24000)
n_frames = wav_24k.shape[-1] // 1920  # 48000 // 1920 = 25 frames (12.5 Hz)
wav_24k = wav_24k[:, :, : n_frames * 1920].to(device)

with torch.no_grad():
    for n_q in (8, 16):
        codes = model.encode(wav_24k, num_quantizers=n_q).audio_codes  # (1, Q, 25)
        uniq = int(codes[:, 0, :].unique().numel())
        bitrate = 12.5 * n_q * 11 / 1000.0  # log2(2048) = 11 bits per codebook
        recon = model.decode(codes).audio_values.squeeze().cpu().numpy()
        sf.write(f"out_mimi_q{n_q}.wav", recon, 24000)
        print(f"[Mimi Q={n_q:2d}] shape={tuple(codes.shape)} | {bitrate:.2f} kbps | sem[:5]={codes[0, 0, :5].tolist()} | uniq_sem={uniq}/25")
```

Expected terminal output (exact integer IDs may vary slightly by checkpoint revision, while shapes and bitrates match exactly):

```text
[Mimi Q= 8] shape=(1, 8, 25)  | 1.10 kbps | sem[:5]=[1421, 883, 1904, 512, 77] | uniq_sem=19/25
[Mimi Q=16] shape=(1, 16, 25) | 2.20 kbps | sem[:5]=[1421, 883, 1904, 512, 77] | uniq_sem=19/25
```

> **Two Hands-On Intuitions to Verify**: First, compare `sem[:5]` across both lines—layer-0 semantic tokens are identical for `Q=8` and `Q=16`, proving Mimi inference truncation never alters earlier codebooks. Second, listen to `out_mimi_q8.wav` versus `out_mimi_q16.wav`, then compare them with the bundled pure-NumPy listening clips [`ch03_rvq_q1_50bps.wav`](../../ch03/audio/ch03_rvq_q1_50bps.wav) through [`ch03_rvq_q4_200bps.wav`](../../ch03/audio/ch03_rvq_q4_200bps.wav) to hear residual stages restore harmonics and clarity.

---

<a name="sec-2"></a>

## 2. Core Upstream Source Anatomy: Split-RVQ, 8D FSQ and Axis Bridging (`[A-Source Verified]`)

After running a black-box call, open two canonical upstream codebases to map v3.0 [Chapter 17](../../../../chapters_en/17_pluggable-speech-output-codecs.md) equations (formerly Chapter 3) directly onto live tensor flows: **Mimi Split-RVQ** (low-frame-rate multi-codebook standard) and **NeuCodec / S3 Tokenizer 8D FSQ** (codebook-free flat single-stream standard).

<a name="sec-2-1"></a>

### 2.1 Mimi Causal SEANet and Split-RVQ (`kyutai-labs/moshi`)

In [`kyutai-labs/moshi`](https://github.com/kyutai-labs/moshi) (`moshi/models/compression.py::MimiModel` and `moshi/quantization/vq.py::SplitResidualVectorQuantizer`), a 2.0 s, 24 kHz clip passes through five strictly causal stages:

```text
Waveform (1, 1, 48000) @ 24 kHz
  ─► 1. Causal SEANet downsample (4, 5, 6, 8) = 960x ─► (1, 512, 50) @ 25 Hz
  ─► 2. 8-layer causal Transformer (250-frame window = 10.0 s @ 25 Hz) ─► (1, 512, 50)
  ─► 3. Stride-2 causal conv downsample ─► (1, 512, 25) @ 12.5 Hz (total 1920x = 80 ms/frame)
  ─► 4. Split-RVQ parallel branches:
        ├─ Semantic branch rvq_first (1-VQ, V=2048, WavLM-Large L6 cosine distill) ─► z_sem (1, 512, 25)
        └─ Acoustic branch rvq_rest  (7..31 RVQ, V=2048, quantizes raw latent z_e) ─► z_ac  (1, 512, 25)
  ─► 5. Latent sum z_hat = z_sem + z_ac ─► Reversed causal decoder restores 24 kHz waveform
```

The condensed `SplitResidualVectorQuantizer.forward()` anatomy below aligns line by line with our Layer-1 pure-NumPy kernel [`ch03/core/vq_rvq_fsq.py`](../../ch03/core/vq_rvq_fsq.py):

```python
# Source anatomy: kyutai-labs/moshi -> moshi/quantization/vq.py (SplitResidualVectorQuantizer)
# Layer-1 pure-NumPy twin: ch03/core/vq_rvq_fsq.py::split_rvq_encode_decode & wavlm_cosine_distillation_loss
class SplitResidualVectorQuantizerAnatomy(torch.nn.Module):
    def forward(self, z_e: torch.Tensor, n_q: int = 8):
        # z_e has shape (B, D=512, T=25) at 12.5 Hz causal frame rate
        # 1) Semantic branch: dedicated input projection + 1-level VQ (distilled from WavLM-Large L6)
        sem_out = self.rvq_first(z_e, n_q=1)             # codes_sem: (B, 1, T), z_sem: (B, D, T)

        # 2) Acoustic branch: crucially takes raw z_e rather than residual (z_e - z_sem)!
        #    This prevents WavLM semantic loss from distorting the acoustic residual geometry
        ac_out = self.rvq_rest(z_e, n_q=n_q - 1)         # codes_ac: (B, Q-1, T), z_ac: (B, D, T)

        # 3) Independent output projections sum in latent space, while codes concat along codebook dim
        z_hat = sem_out.quantized + ac_out.quantized     # (B, D, T) -> causal SEANet decoder
        codes = torch.cat([sem_out.codes, ac_out.codes], dim=1)  # (B, Q, T)
        return z_hat, codes
```

> **Why not feed the semantic residual into the acoustic RVQ?** In classical serial RVQ, forcing level 1 to match WavLM semantic features discards speaker pitch and timbre, forcing later acoustic stages to compensate inside a warped residual coordinate system. Split-RVQ gives both branches independent input and output linear projections, disentangling semantics from timbre while retaining arbitrary `n_q` truncation at inference time.

<a name="sec-2-2"></a>

### 2.2 8D FSQ Source Anatomy in NeuCodec and S3 Tokenizer

To avoid managing 8 or 16 delayed codebooks inside a language model, the alternative paradigm uses **Finite Scalar Quantization (FSQ)** to compress continuous latents into a single flat vocabulary. [`neuphonic/neucodec`](https://github.com/neuphonic/neucodec) (8D `[4]*8`, vocab `65,536`) and S3 Tokenizer v2/v3 in [`FunAudioLLM/CosyVoice`](https://github.com/FunAudioLLM/CosyVoice) (8D `[3]*8`, vocab `6,561`) need no learnable codebook vectors at all (matching [`ch03/core/vq_rvq_fsq.py`](../../ch03/core/vq_rvq_fsq.py)`::fsq_encode_decode`):

```python
# Source anatomy: NeuCodec (L=[4]*8 -> 65536) / S3 Tokenizer v2-v3 (L=[3]*8 -> 6561)
# Layer-1 pure-NumPy twin: ch03/core/vq_rvq_fsq.py::fsq_encode_decode
def fsq_forward_anatomy(z_e: torch.Tensor, levels: tuple[int, ...] = (4,) * 8):
    # z_e shape (B, T, 8): encoder tail linearly projects latents into an 8D bottleneck
    lv = torch.tensor(levels, device=z_e.device, dtype=z_e.dtype)
    half_width = (lv - 1.0) / 2.0                        # 1.5 for L=4; 1.0 for L=3

    # 1) Bounded squash: tanh maps unconstrained reals into [-half_width, +half_width]
    bounded = torch.tanh(z_e) * half_width

    # 2) Nearest grid rounding + Straight-Through Estimator (STE) bypassing round() in backprop
    rounded = torch.round(bounded + half_width) - half_width
    z_q_ste = bounded + (rounded - bounded).detach()     # value == rounded, grad == d(bounded)

    # 3) Mixed-radix packing: bijectively packs 8 discrete digits [0..L-1] into one integer token ID
    digits = torch.clamp(torch.round(bounded + half_width).long(), 0, lv.long() - 1)
    strides = torch.cumprod(torch.tensor([1, *levels[:0:-1]], device=z_e.device), 0).flip(0)
    token_ids = (digits * strides).sum(dim=-1)           # (B, T), single stream for any text LLM
    return z_q_ste / half_width, token_ids               # normalized back to [-1, 1] for vocoder
```

FSQ rounds each axis independently, avoiding nearest-neighbor search and a learned codebook. Many inputs can still map to one cell. Measure both the number of active codes and their entropy on the same batch. Here each coordinate occupies two bits, so a single bit flip affects one coordinate. Waveform distortion depends on the bit position and the sensitivity of the decoder to that coordinate.

Watch two subtle implementation details when bridging across repos: first, the `strides = ...flip(0)` line packs digits big-endian, whereas `neucodec` and `vector-quantize-pytorch` pack **little-endian** via `cumprod([1, *levels[:-1]])`—unpacking NeuCodec IDs with a big-endian stride silently reverses all eight coordinates. Second, for even `L=4`, `torch.round(0 + 1.5)` applies round-half-to-even (`-> 2`), creating a zero-point asymmetry unless you match the Mentzer et al. even-level offset and contraction convention.

<a name="sec-2-3"></a>

### 2.3 Cross-Repo Tensor Axis Bridging and Silent Transposition Failure Demo (`N9`)

Open-source repositories split sharply on discrete codebook axis order. Before looking at the full adapter, examine a 10-line failure demo: a 2.0 s clip encoded by Mimi produces `(1, 8, 25)`, whereas a downstream consumer expects time-major `(B, T, Q)` and transposes it to `(1, 25, 8)`—passing it back unchecked into a `(B, Q, T)` decoder silently corrupts the audio:

```python
# Silent axis-transposition failure demo (Appendix A Rule N9)
codes_mimi = torch.randint(0, 2048, (1, 8, 25))   # Valid: (B=1, Q=8 codebooks, T=25 frames = 2.0 s)
codes_wrong = codes_mimi.transpose(1, 2)          # Broken: (1, 25, 8) -> misread as 25 codebooks, 8 frames (0.64 s)!

# Hidden corner case: a 0.64 s clip (8 frames @ 12.5 Hz) with 8 codebooks yields
# identical shape (1, 8, 8) for both (B, Q, T) and (B, T, Q), defeating shape-only inference!
```

Memorizing **two layout camps** prevents 90% of tensor-order bugs:

- **Codebook-first `(B, Q, T)` camp**: `Mimi`, `EnCodec`, `DAC`, `NeuCodec` (single codebook `(B, 1, T)`), and `MOSS-Audio-Tokenizer` (`(Q, B, T)`).
- **Time-first `(B, T, Q)` camp**: `Qwen-TTS-Tokenizer-12Hz`, MusicGen delay grids, and this book's zero-GPU kernels `ch03`/`ch04` (`(T, Q)`).

![Codec tensor axis contracts and silent N9 transposition gate](../../../../figures_en/svg/svg_arch_hb01_codec_tensor_axis_contract.svg)

Read the diagram from left to right to trace cross-repo axis bridging and contract checks. `Mimi` emits `(B, 8, 25)`, `NeuCodec` emits single-codebook `(B, 1, 50)`, and `S3Tokenizer` emits `(B, 25)` paired with valid lengths `lens`. All three streams must pass through `to_canonical_bqt()` with an explicit `src_layout` before converting to downstream `BTQ`, `BQT`, or masked `BT` formats. The right panel highlights three silent bugs—missing transposes, square-tensor `T = Q = 8` ambiguity, and dropped `lens` masks leaking right-padded frames—that raise no runtime shape errors and require explicit `assert codes.shape` guards.

> **Failure boundary**: Bypassing explicit `src_layout` or valid-length `lens` checks on square `T == Q` chunks or variable-length batches causes downstream decoders to misread codebook indices as time frames or decode zero-padded tails, silently outputting garbage noise with no exception.

The table below lists exact tensor contracts for the seven core targets and our zero-GPU kernel:

| Codec / Wrapper API | Encode Input Waveform | Encode Output Codes | Codebook Depth $Q$ & Index Range | Decode Output Waveform | Frame Hop (Samples) |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **Mimi (`moshi` / HF `MimiModel`)** | `(B, 1, T_wav)` | **`(B, Q, T)`** | $Q \in [1, 32]$ (default 8), `0..2047` | `(B, 1, T_wav)` | 1,920 (@24 kHz) |
| **CosyVoice wrapper** | 16 kHz mono waveform | `(B,T)`, valid token lengths | 1 stream, 0..6560 | Flow + HiFT decoder | 640 samples at 25 Hz |
| **S3Tokenizer C1-20** | `(B,128,T_mel)` + lengths | token IDs + valid lengths | 1 stream | Token extraction only | See lengths |
| **X-Codec 2.0 (`xcodec2`)** | `(B, T_wav)` | **`(B, 1, T)`** or `(B, T)` | $Q = 1$, `0..65535` (8D FSQ $4^8$) | `(B, 1, T_wav)` | 320 (@16 kHz) |
| **Qwen-TTS-Tokenizer-12Hz** | Waveforms + masks | List of `(T_i,16)` | 16, `0..2047` | Batch decode `(B,T,16)` to waves | 1920 at 24 kHz |
| **FocalCodec / -Stream** | `(B, T_wav)` | **`(B, T)`** (single-stream BSQ) | $Q = 1$, `0..8191` / `65535` | `(B, T_wav)` @16 kHz | 320 / 640 / 1,280 |
| **MOSS-Audio-Tokenizer (CAT)** | `(B, C, T_wav)` | **`(Q, B, T)`** (slice top-$k$ RVQ) | $Q \le 32$, `0..1023` | `(B, C, T_wav)` @24/48 kHz | 1,920 (@24k) / 3,840 (@48k) |
| **NeuCodec** | `(B, 1, T_wav)` | **`(B, 1, T)`** | $Q = 1$, `0..65535` (8D FSQ `[4]*8`) | `(B, 1, T_wav)` @24 kHz | 320 (@16k) / 480 (@24k) |
| **Repo Zero-GPU Kernel (`math_foundations`)** | `(T_wav,)` | **`(T, Q)`** (aligned to delay matrix) | Arbitrary $Q$ | `(T_wav,)` | Configurable |

Use [Appendix A §21.2](../../../../chapters_en/21_appendix-symbols-math.md#sec-21-2) after unpacking the wrapper. IDs below reference [the source lock](../SOURCES.lock.json).

| Boundary | What to keep |
|---|---|
| Waveform | CosyVoice accepts mono samples. Check the frontend version before invoking its private interface. |
| Mel and padding | C1-20 `9bf5d845`, `utils.py`. Transpose each `(T_i,128)` to `(128,T_i)` before right-padding time. Keep lengths `[250,173]` for two clips. |
| Quantization | C1-20 `model.py` expects `(2,128,250)` plus lengths. Mask padded frames and use the returned token lengths. A reshape does not transpose values. |
| Segments | C1-03 `0e2d0aed`, EnCodec returns a list of `(codes,scale)` pairs. Keep each optional scale and segment order, with `(B,Q,T)` inside each pair. |
| Decode | C3-02 `022e286b`, Qwen crops by valid mask, transposes and returns one matrix per clip. Retain the list for the wrapper. A batched decoder requires padding on the time axis and valid lengths for trimming. |

When wiring multi-repo pipelines, the 10-line core usage snippet and 3-line square-tensor failure counterexample below cover 90% of day-to-day bridging needs:

```python
# Core usage: declare src_layout explicitly to normalize any repo output to (B, Q, T), then convert to (B, T, Q) as needed
codes_bqt = to_canonical_bqt(mimi_codes, expected_q=8, vocab_size=2048, src_layout="BQT")
codes_btq = bqt_to_btq(codes_bqt)  # matches MusicGen Delay / Qwen3 Talker (B, T, Q)
moss_bqt = to_canonical_bqt(moss_codes, expected_q=8, vocab_size=1024, src_layout="QBT")

# 3-line failure counterexample: 0.64 s audio (T=8) with Q=8 has shape (1, 8, 8); omitting src_layout fails closed immediately
square_codes = torch.randint(0, 2048, (1, 8, 8))
# to_canonical_bqt(square_codes, expected_q=8, vocab_size=2048)            # -> ValueError: ambiguous square 3D shape
safe_codes = to_canonical_bqt(square_codes, expected_q=8, vocab_size=2048, src_layout="BTQ")
```

<details><summary>Expand: full defensive axis-normalization utility (with all boundary checks)</summary>

```python
import torch


def to_canonical_bqt(
    codes: torch.Tensor,
    expected_q: int,
    vocab_size: int,
    src_layout: str | None = None,
) -> torch.Tensor:
    """Normalize 1D-3D discrete codes to (B, Q, T) with non-empty, layout, and range checks (Appendix A Rule N9)."""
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
        elif layout == "QBT":
            if codes.ndim != 3 or codes.shape[0] != expected_q:
                raise ValueError(f"src_layout='QBT' mismatch for shape {tuple(codes.shape)} (expected_q={expected_q})")
            codes = codes.transpose(0, 1).contiguous()
        else:
            raise ValueError(f"Unsupported src_layout={src_layout!r} (expected one of T/BT/TQ/QT/BQT/BTQ/QBT)")
    elif codes.ndim == 1:
        if expected_q != 1:
            raise ValueError(f"1D code tensor requires single-codebook expected_q=1, got expected_q={expected_q}")
        codes = codes.unsqueeze(0).unsqueeze(0)
    elif codes.ndim == 2:
        if expected_q == 1:
            if codes.shape[0] != 1 and codes.shape[1] == 1:
                raise ValueError(
                    f"Ambiguous 2D single-codebook shape {tuple(codes.shape)} for (B, T)/(T, Q); pass explicit src_layout='BT' or 'TQ'"
                )
            codes = codes.unsqueeze(1)
        elif codes.shape[-2] == expected_q and codes.shape[-1] == expected_q:
            raise ValueError(
                f"Ambiguous square 2D shape {tuple(codes.shape)} for (T, Q)/(Q, T); pass explicit src_layout"
            )
        elif codes.shape[1] == expected_q:
            codes = codes.transpose(0, 1).unsqueeze(0).contiguous()
        elif codes.shape[0] == expected_q:
            codes = codes.unsqueeze(0)
        else:
            raise ValueError(f"Cannot disambiguate 2D shape {tuple(codes.shape)} (expected_q={expected_q})")
    elif codes.ndim == 3:
        if expected_q > 1 and codes.shape[0] == expected_q and codes.shape[1] == expected_q:
            raise ValueError(
                f"Ambiguous 3D shape {tuple(codes.shape)} for (B, Q, T)/(Q, B, T); pass explicit src_layout='BQT' or 'QBT'"
            )
        elif expected_q > 1 and codes.shape[-2] == expected_q and codes.shape[-1] == expected_q:
            raise ValueError(
                f"Ambiguous square 3D shape {tuple(codes.shape)} for (B, Q, T)/(B, T, Q); pass explicit src_layout"
            )
        elif expected_q > 1 and codes.shape[0] == expected_q and codes.shape[2] == expected_q:
            raise ValueError(
                f"Ambiguous 3D shape {tuple(codes.shape)} for (Q, B, T)/(B, T, Q); pass explicit src_layout='QBT' or 'BTQ'"
            )
        elif codes.shape[1] == expected_q:
            pass
        elif codes.shape[2] == expected_q:
            codes = codes.transpose(1, 2).contiguous()
        else:
            if codes.shape[0] == expected_q:
                raise ValueError(
                    f"3D shape {tuple(codes.shape)} matches expected_q={expected_q} on axis 0; pass explicit src_layout='QBT' for (Q, B, T)"
                )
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

</details>

---

<a name="sec-3"></a>

## 3. Critical Flag Red-Line Table: Why Set It and Failure Modes

Over half of auditory reproduction failures—pitch shifts, wrong playback speed, harsh highs, chunk clicks, or sudden reconstruction WER spikes—stem from parameter or contract mismatches rather than corrupted checkpoints. Guard these eight red lines:

| Flag / Contract | Why Set It | What Breaks When Misconfigured |
| :--- | :--- | :--- |
| **`target_sr` resampling (`16 kHz` vs `24 kHz`)** | Neural codec conv strides and formant priors are bound to training sample rate | Raw 16 kHz fed to 24 kHz Mimi/Qwen-TTS plays 1.5× fast and high-pitched, wrecking phonemes; 24 kHz fed to 16 kHz X-Codec 2.0 shifts formants down 0.67× |
| **Asymmetric codec rate alignment (`16k -> 24k`)** | S3 Tokenizer and NeuCodec encode 16 kHz input yet decode 24 kHz output | Scoring 16 kHz reference directly against 24 kHz output throws length errors or bogus low scores (PESQ-WB mandates 16 kHz on both sides) |
| **Hop-multiple chunk size (`1920` / `1440` / `320`)** | Mimi/MOSS-CAT 12.5 Hz frames span exactly 1,920 samples; LongCat uses 1,440 | Non-multiple chunks trigger tail zero-padding, injecting periodic boundary clicks (hear `ch03_chunk_hard_click.wav`) |
| **Explicit `num_quantizers` (`6`/`8`/`16`/`32`)** | Single Mimi and MOSS-CAT checkpoints truncate codebooks freely at inference | Omitting active depth causes benchmark drift—e.g., comparing 6-codebook 0.83 kbps runs against 2.20 kbps competitors on PESQ |
| **Explicit `src_layout` argument** | Upstream repos mix `(B, Q, T)`, `(B, T, Q)`, and `(Q, B, T)` conventions | On square `T == Q` tensors, dimension length cannot separate axes; silent transposition decodes codebook axes as noise |
| **Mimi 250-frame window clock (`25 Hz`)** | Mimi's `encoder_transformer` sits before stride-2 downsampling and runs at 25 Hz | Computing window duration at 12.5 Hz overstates the real **`10.0 s`** sliding window as 20 s, breaking streaming ring-buffer state |
| **Mel filterbank scale (`Slaney` vs `HTK`)** | S3 Tokenizer 128-bin Log-Mel features and custom vocoders must match training | Mixing `librosa` equal-area Slaney with equal-peak HTK creates >10 dB high-frequency spectral tilt (see [Chapter 2, Figure 9](../../../../figures_en/fig09_ch02_htk_vs_slaney_mel.png)) |
| **Non-commercial weight isolation (`X-Codec 2.0` / `EnCodec`)** | Both ship MIT code, yet official pretrained weights are **CC-BY-NC-4.0** | Commercial deployment of pretrained weights blocks compliance; use Apache-2.0 NC-free **NeuCodec** for commercial single-codebook setups |

> **EnCodec vs. Mimi Stride Cheat Sheet**: `EnCodec` 24 kHz mono causal encoder downsamples by strides `(2, 4, 5, 8)` (decoder reversed `(8, 5, 4, 2)`), and its 48 kHz stereo checkpoint is **non-causal**. `Mimi` downsamples by `(4, 5, 6, 8)` plus a post-Transformer stride `2` for `1920×` total compression.

<a name="sec-3-1"></a>

### 3.1 Four Neural Vocoder Source Architectures: BigVGAN v2, Vocos, HiFTNet and Code2Wav

![Four neural vocoder source architectures: upsampling artifacts, iSTFT synthesis, and causal streaming](../../../../figures_en/svg/svg_arch_hb01_vocoders_bigvgan_vocos_code2wav.svg)

Decoder waveform architecture directly governs high-frequency fidelity and first-packet latency. Time-domain transposed-convolution models like `BigVGAN v2` pair anti-aliased low-pass filtering with periodic `SnakeBeta` activations to suppress harmonic aliasing, though their non-causal receptive fields preclude single-frame streaming. Frequency-domain models like `Vocos` and `HiFTNet` predict magnitude and phase spectra before `iSTFT` inversion to remove checkerboard artifacts, with `HiFTNet` adding an $f_0$ harmonic excitation branch for `CosyVoice 2/3`. Strictly causal streaming decoders like `Qwen-TTS` `Code2Wav` use causal convolutions (`[8, 5, 4, 3] × [2, 2] = 1920×`) to achieve 97 ms first-packet output.

> **Failure boundary**: Hard-chunking non-causal `BigVGAN v2` or `Vocos` across blocks, or quantizing the final two vocoder layers and waveform head to INT4, injects periodic seam clicks at chunk boundaries and irreversible metallic buzzing across 4–8 kHz fricatives.

---

<a name="sec-4"></a>

## 4. Minimal Isolated-Environment Recipes for Seven Codecs (`[C-Isolated GPU Recipe]`)

Start at the tutorial root. Run `export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"` before changing directories. Each recipe imports its own [input helpers](../handbook_inputs.py), resolves the bundled file or an absolute path in `OMNI_WAV` before loading weights, and reads no state from §1. Install matching Torch and torchaudio builds for waveform conversion. §4.2 stops at tokens.

<a name="sec-4-1"></a>

### 4.1 Mimi (Kyutai 12.5 Hz Causal Split-RVQ)

- **Official Repo**: [`kyutai-labs/moshi`](https://github.com/kyutai-labs/moshi) · Hugging Face: `kyutai/mimi`
- **Core Architecture**: 24 kHz causal SEANet `(4, 5, 6, 8)` downsamples to **25 Hz**, feeds an 8-layer causal Transformer (`d=512`, 8 heads, `250`-frame sliding window = **`10.0 s` at 25 Hz**), and applies a stride-2 causal conv to reach **12.5 Hz** ($1920\times$ total) → 1 semantic VQ (WavLM-Large L6 distilled) + 7–31 parallel acoustic RVQ levels.

```bash
# Option A: via Hugging Face Transformers (zero build step, fastest reproduction)
pip install "transformers>=4.49" "torch>=2.4" "torchaudio>=2.4" "soundfile"
# Option B: official native streaming package (supports streaming_forever ring state)
pip install moshi
```

```python
from codes.chapters.ch00.handbook_inputs import resolve_audio, load_mono_audio
audio_path = resolve_audio()

import soundfile as sf
import torch
from transformers import MimiModel

device = "cuda" if torch.cuda.is_available() else "cpu"
model = MimiModel.from_pretrained("kyutai/mimi").to(device).eval()

# Strictly 24 kHz mono input, truncated to an integer multiple of 1920 samples
wav_24k = load_mono_audio(audio_path, target_sr=24000)
n_frames = wav_24k.shape[-1] // 1920
wav_24k = wav_24k[:, :, : n_frames * 1920].to(device)

with torch.no_grad():
    for n_q in (8, 16):
        enc = model.encode(wav_24k, num_quantizers=n_q)
        codes = enc.audio_codes  # (B=1, Q=n_q, T=n_frames)
        bitrate_kbps = 12.5 * n_q * 11 / 1000.0
        recon = model.decode(codes).audio_values.squeeze().cpu().numpy()
        print(f"[Mimi n_q={n_q}] codes={tuple(codes.shape)}, bitrate={bitrate_kbps:.2f} kbps")
        sf.write(f"out_mimi_q{n_q}.wav", recon, 24000)
```

> **Causal Streaming Ring-Buffer & Chunk Alignment Mechanics**: Even when every chunk is an exact integer multiple of `1,920` samples, looping stateless `model.encode(chunk)` still introduces boundary clicks and corrupted latents because the SEANet causal convolution caches and the 8-layer Transformer's 250-frame KV ring buffer reset to zero on each call. Production streaming must persist state across chunks: use `with mimi.streaming(batch_size=1):` in the official `moshi` package, or thread `padding_cache` and `encoder_past_key_values` across Hugging Face calls while trimming the causal `ConvTranspose1d` group-delay lead samples on decoder startup.

<a name="sec-4-2"></a>

### 4.2 S3 Tokenizer / CosyVoice 3 (25 Hz Supervised 8D FSQ)

- **Official Repo**: [`FunAudioLLM/CosyVoice`](https://github.com/FunAudioLLM/CosyVoice) · Standalone lightweight wrapper: [`xingchensong/S3Tokenizer`](https://github.com/xingchensong/S3Tokenizer) (Apache-2.0)
- **Core Architecture & Versioning**: `v1` uses 50/25 Hz single-codebook VQ ($V=4096$); `v2` inserts an 8D FSQ bottleneck ($L=[3]^8 \implies V=6561$, 25 Hz) inside SenseVoice-Large; `v3` (CosyVoice 3) places the 25 Hz 8D FSQ module inside the MinMo speech encoder and expands multi-task supervision, decoded to 24 kHz via chunk-aware causal OT-CFM + HiFTNet.

```bash
git clone --recursive https://github.com/FunAudioLLM/CosyVoice.git
cd CosyVoice
pip install -r requirements.txt
# To extract 25 Hz S3 Tokenizer v2/v3 tokens standalone, you may also install community wrapper s3tokenizer
```

```python
from codes.chapters.ch00.handbook_inputs import resolve_audio, load_mono_audio
audio_path = resolve_audio()

import sys
import torch

# Run from the root of the cloned CosyVoice repository
sys.path.append("third_party/Matcha-TTS")
from cosyvoice.cli.cosyvoice import CosyVoice2  # CosyVoice 3 shares the same front-end extractor API

model_dir = "pretrained_models/CosyVoice2-0.5B"
cosy = CosyVoice2(model_dir, load_jit=False, load_trt=False, fp16=torch.cuda.is_available())

# 16 kHz input feature extraction -> 25 Hz single-stream discrete semantic tokens (B, T)
prompt_16k = load_mono_audio(audio_path, target_sr=16000).squeeze(0)
speech_token, token_len = cosy.frontend._extract_speech_token(prompt_16k)
print(f"[S3 Tokenizer] codes={tuple(speech_token.shape)}, vocab<=6561, rate~25 Hz")
# Note: S3 Tokenizer retains linguistic semantics only; pair with a speaker prompt in flow matching for 24 kHz wav
```

<a name="sec-4-3"></a>

### 4.3 X-Codec 2.0 (50 Hz Single-Codebook 65,536-Vocab FSQ)

- **Official Repo**: [`zhenye234/X-Codec-2.0`](https://github.com/zhenye234/X-Codec-2.0) · Hub: [`HKUSTAudio/xcodec2`](https://huggingface.co/HKUSTAudio/xcodec2) · Paper: `arXiv:2502.04128`
- **Core Architecture**: Fuses multilingual w2v-BERT 2.0 semantic features with an acoustic encoder through a single 8D FSQ `(4, 4, 4, 4, 4, 4, 4, 4)` codebook ($4^8 = 65{,}536$, 50 Hz, 0.80 kbps) and a Vocos iSTFT decoder. Pretrained weights carry **CC-BY-NC-4.0** (Emilia NC inheritance); commercial deployments should switch to Apache-2.0 **NeuCodec** in §4.7.

```bash
pip install xcodec2  # Use an isolated venv pinned to the transformers version specified in the repo README
```

```python
from codes.chapters.ch00.handbook_inputs import resolve_audio, load_mono_audio
audio_path = resolve_audio()

import soundfile as sf
import torch
from xcodec2.modeling_xcodec2 import XCodec2Model

device = "cuda" if torch.cuda.is_available() else "cpu"
model = XCodec2Model.from_pretrained("HKUSTAudio/xcodec2").to(device).eval()

wav_16k = load_mono_audio(audio_path, target_sr=16000).squeeze(1).to(device)
with torch.no_grad():
    vq_code = model.encode_code(input_waveform=wav_16k)  # (B=1, 1, T_50hz)
    recon = model.decode_code(vq_code).squeeze().cpu().numpy()

print(f"[X-Codec 2.0] codes={tuple(vq_code.shape)}, 50 Hz x 16 bits = 0.80 kbps")
sf.write("out_xcodec2.wav", recon, 16000)
```

<a name="sec-4-4"></a>

### 4.4 Qwen-TTS-Tokenizer-12Hz (12.5 Hz 16-Codebook Causal Code2Wav)

- **Official Repo**: [`QwenLM/Qwen3-TTS`](https://github.com/QwenLM/Qwen3-TTS) · Hugging Face: `Qwen/Qwen3-TTS-Tokenizer-12Hz`
- **Core Architecture**: 12.5 Hz 16-level RVQ ($V=2048$, 2.20 kbps) acoustic codec sharing the Qwen3-Omni lineage. It replaces high-latency sliding-window DiT with **Code2Wav**, an ~200M-parameter strictly causal convolutional decoder (upsampling factors `[8, 5, 4, 3] × [2, 2] = 1920×`) streaming 24 kHz audio from frame 1 with zero lookahead.

```bash
pip install -U qwen-tts soundfile
```

```python
from codes.chapters.ch00.handbook_inputs import resolve_audio, qwen_rows_to_bqt
audio_path = resolve_audio()

import soundfile as sf
import torch
from qwen_tts import Qwen3TTSTokenizer

device = "cuda:0" if torch.cuda.is_available() else "cpu"
tokenizer = Qwen3TTSTokenizer.from_pretrained("Qwen/Qwen3-TTS-Tokenizer-12Hz", device_map=device)

enc = tokenizer.encode(audio_path)
for item in qwen_rows_to_bqt(enc.audio_codes):
    print(f"[Qwen-TTS-12Hz] valid codes={tuple(item.shape)}, 2.20 kbps")

wavs, sr = tokenizer.decode(enc)
sf.write("out_qwen_12hz.wav", wavs[0], sr)  # sr == 24000
```

<a name="sec-4-5"></a>

### 4.5 FocalCodec and FocalCodec-Stream (Single-Codebook BSQ, 0.16–0.80 kbps)

- **Official Repo**: [`lucadellalib/focalcodec`](https://github.com/lucadellalib/focalcodec)
- **Core Architecture**: Compresses WavLM representations down to 50 / 25 / 12.5 Hz via Focal Modulation networks and Binary Spherical Quantization (BSQ, $V=2^{13}=8192$ or $2^{16}=65536$). `FocalCodec-Stream` applies multi-stage causal distillation to reach an **80 ms** theoretical algorithmic latency.

```bash
pip install focalcodec
```

```python
from codes.chapters.ch00.handbook_inputs import resolve_audio, load_mono_audio
audio_path = resolve_audio()

import soundfile as sf
import torch
from focalcodec import FocalCodec

device = "cuda" if torch.cuda.is_available() else "cpu"
# Choose ultra-low-bitrate offline variant (12.5 Hz, 0.16 kbps) or causal FocalCodec-Stream
codec = FocalCodec.from_pretrained("lucadellalib/focalcodec_50hz").to(device).eval()

wav_16k = load_mono_audio(audio_path, target_sr=16000).squeeze(1).to(device)
with torch.no_grad():
    toks = codec.sig_to_toks(wav_16k)   # (B=1, T)
    recon = codec.toks_to_sig(toks).squeeze().cpu().numpy()

print(f"[FocalCodec] codes={tuple(toks.shape)}, BSQ single stream")
sf.write("out_focalcodec.wav", recon, 16000)
```

<a name="sec-4-6"></a>

### 4.6 MOSS-Audio-Tokenizer v1 / v2 / Nano (`12.5 Hz × 32 RVQ` CNN-Free Causal Transformer, Apache-2.0)

- **Official Repo and Lock**: [`OpenMOSS/MOSS-Audio-Tokenizer`](https://github.com/OpenMOSS/MOSS-Audio-Tokenizer) (`SOURCES.lock.json` ID `C1-16`, commit `592d42ab75`, full Apache-2.0) · Paper: `arXiv:2602.10934` (OpenMOSS / Fudan Univ., 2026-02, covering `v1` 1.6B 24 kHz mono); subsequent `Nano` (~20–22M) and `v2` (2B 48 kHz stereo) releases originate from the **2026-04 / 2026-06 official OpenMOSS release pages** (not the February paper).
- **Core Architecture and Three-Tier Family**: A homogeneous, CNN-free strictly causal Transformer (CAT) trained from scratch on 3M hours of speech, sound effects, and music without an external SSL teacher. All three tiers share a **`12.5 Hz × 32`** factorized RVQ interface ($V = 1024$, 10 bits per codebook) and `(Q, B, T)` output layout, scaling bitrate continuously at inference time by slicing the first $Q \in \{1,\dots,32\}$ layers:

$$
R(Q) = f_r \cdot Q \cdot \log_2 V = 12.5 \times Q \times 10 \;\mathrm{bps} = 0.125\,Q\;\mathrm{kbps}, \qquad H = \frac{f_s}{f_r} \tag{H1-1}
$$

where $R(Q)$ denotes the total discrete bitrate when keeping the top $Q$ RVQ levels, $f_r = 12.5\;\mathrm{Hz}$ is the frame rate (`80 ms` per frame), $V = 1024$ is the per-codebook vocabulary size, $H$ is the hop length in samples, and $f_s$ is the waveform sample rate (`H = 1920` samples at `24 kHz`, or `H = 3840` samples at `48 kHz`). Slicing $Q$ from `1` to `32` sweeps `0.125–4.00 kbps` without retraining, bridging cleanly to both `Ch17` pluggable speech output interfaces and `Ch35` wideband acoustic generation backbones.

| Variant Tier | Scale and Provenance | Rate and Channels | Token Interface and Hop | Bitrate Range ($Q=1..32$) | Target Role and v3.0 Chapters |
| :--- | :--- | :---: | :--- | :---: | :--- |
| **`v1` (Flagship)** | `1.6B` (`2602.10934`, 2026-02) | `24 kHz` mono | `12.5 Hz × 32 RVQ`, `H=1920` | `0.125–4.00 kbps` | Unified speech + SFX + music foundation (`Ch17` / `Ch35`) |
| **`v2` (Full-Band Stereo)** | `2B` (OpenMOSS release, 2026-06) | `48 kHz` stereo | `12.5 Hz × 32 RVQ`, `H=3840` | `0.125–4.00 kbps` | High-fidelity music, stereo imaging, and `>12 kHz` generation (`Ch35` / `Ch36`) |
| **`Nano` (Edge Compact)** | `~20–22M` (OpenMOSS release, 2026-04) | `24 kHz` mono | `12.5 Hz × 32 RVQ`, `H=1920` | `0.125–4.00 kbps` | Low-VRAM / CPU edge streaming pluggable Talker head (`Ch17` / `Ch22`) |

- **Cross-Repo Bridging Red Line**: `enc.audio_codes` uses **`(Q, B, T)`** layout; pass it through `to_canonical_bqt(codes, expected_q=n_q, vocab_size=1024, src_layout="QBT")` from §2.3 before feeding `Mimi`-style `(B, Q, T)` or `Qwen3-TTS`-style `(B, T, Q)` pipelines, and pass `chunk_duration=0.08` with `H`-aligned chunks during long-form streaming.

```bash
pip install "torch>=2.4" "torchaudio>=2.4" "transformers>=4.49" "accelerate" "soundfile"
```

```python
from codes.chapters.ch00.handbook_inputs import resolve_audio
audio_path = resolve_audio()

import soundfile as sf
import torch
import torchaudio
from transformers import AutoModel

device = "cuda" if torch.cuda.is_available() else "cpu"
# Swap checkpoint ID across v1 / v2 (48 kHz stereo) / Nano (~20-22M) Apache-2.0 releases as needed
model = AutoModel.from_pretrained(
    "OpenMOSS-Team/MOSS-Audio-Tokenizer", trust_remote_code=True, low_cpu_mem_usage=True
).eval().to(device)

wav, sr = torchaudio.load(audio_path)
if sr != model.sampling_rate:
    wav = torchaudio.functional.resample(wav, sr, model.sampling_rate)
n_ch = model.config.number_channels
wav = wav.repeat(n_ch, 1) if wav.shape[0] == 1 else wav[:n_ch]
wav = wav.unsqueeze(0).to(device)  # (B=1, C, T_wav)

with torch.no_grad():
    # Pass chunk_duration=0.08 (one 80 ms frame at 12.5 Hz) for streaming long-form audio chunks
    enc = model.encode(wav, return_dict=True)
    for n_q in (8, 32):
        dec = model.decode(enc.audio_codes[:n_q], return_dict=True)
        audio_np = dec.audio.squeeze(0).transpose(0, 1).cpu().numpy()
        print(f"[MOSS-CAT n_q={n_q}] codes={tuple(enc.audio_codes[:n_q].shape)}, bitrate={12.5 * n_q * 10 / 1000:.2f} kbps")
        sf.write(f"out_moss_q{n_q}.wav", audio_np, model.sampling_rate)
```

<a name="sec-4-7"></a>

### 4.7 NeuCodec (50 Hz 8D FSQ NC-Free Commercial Single-Codebook, 800 bps)

- **Official Repo**: [`neuphonic/neucodec`](https://github.com/neuphonic/neucodec) · Paper: `arXiv:2509.09550` (Julian et al., Neuphonic)
- **Core Architecture**: Built for commercial speech LMs requiring an NC-free license chain. It uses **8D FSQ `(4, 4, 4, 4, 4, 4, 4, 4)`** ($4^8 = 65{,}536$, 50 Hz × 16 bits = **800 bps / 0.80 kbps**), encoding 16 kHz speech and reconstructing 24 kHz waveforms. Built-in FSQ coordinate redundancy preserves intelligibility under 10%–20% channel bit flips; a 42M `Distill-NeuCodec` (`encRTF = 0.003`) serves edge targets.

```bash
pip install neucodec
```

```python
from codes.chapters.ch00.handbook_inputs import resolve_audio, load_mono_audio
audio_path = resolve_audio()

import soundfile as sf
import torch
from neucodec import NeuCodec

device = "cuda" if torch.cuda.is_available() else "cpu"
codec = NeuCodec.from_pretrained("neuphonic/neucodec").to(device).eval()

# NeuCodec encodes 16 kHz (B, 1, T) and decodes 24 kHz waveforms
wav_16k = load_mono_audio(audio_path, target_sr=16000).to(device)
with torch.no_grad():
    fsq_codes = codec.encode_code(wav_16k)  # (1, 1, T_50hz), 8D FSQ [4]*8 -> 0..65535
    recon_24k = codec.decode_code(fsq_codes).squeeze().cpu().numpy()

print(f"[NeuCodec] codes={tuple(fsq_codes.shape)}, 8D FSQ [4]*8 = 800 bps -> 24 kHz")
sf.write("out_neucodec_24k.wav", recon_24k, 24000)
```

---

<a name="sec-5"></a>

## 5. Ecosystem Selection, Pareto Leaderboards and Four-Layer Licenses (Single-Source Dashboard)

> **Single-Source Dashboard**: Full codec and SSL encoder taxonomies, LibriSpeech `test-clean` and ultra-low-bitrate Pareto leaderboards, and four-layer license audits (code × weights × upstream data × dependencies) live canonically in the interactive **[Ecosystem Dashboard (`ecosystem.html`)](../../../../site_en/ecosystem.html#tab-sota)** (auto-rendered from [`reports/snapshots/2026-12.json`](../../../../reports/snapshots/2026-12.json) Matrix 3 and [`SOURCES.lock.json`](../SOURCES.lock.json)). Check commercial traffic lights and `L01`–`L29` traps in **[HB-06](06_benchmarks_errata_and_licenses.md#sec-3-3)**, and authoritative retest protocols in [`docs/source-authority.md`](../../../../docs/source-authority.md#english).

---

<a name="sec-6"></a>

## 6. Engineering Selection Checklist

Filter candidates top-down by hard product constraints rather than chasing a single leaderboard headline score:

- **Strict full-duplex low latency with end-to-end causal decoding**: Prefer **MOSS-Audio-Tokenizer** (Apache-2.0, 12.5 Hz CNN-free causal, unified speech + SFX + music with variable bitrate), **Qwen-TTS-Tokenizer-12Hz** (Apache-2.0, 2.20 kbps, 97 ms TTS TTFA), **LongCat-Audio-Codec** (MIT, 16.67 Hz, ~100 ms), or **Mimi** (CC-BY-4.0, 80 ms frame, 1.10 kbps).
- **Single-codebook flat vocabulary plugged directly into a standard text LLM**: For commercial compliance, choose **NeuCodec** (Apache-2.0, 8D FSQ `[4]*8`, zero NC data taint), **S3 Tokenizer / CosyVoice 3** (Apache-2.0 with causal flow matching), or **FocalCodec** (Apache-2.0). For academic LLaSA reproduction, **X-Codec 2.0** remains available (CC-BY-NC-4.0 weights).
- **Music, polyphonic vocals, complex SFX, or continuous latents**: Switch to **MOSS-Audio-Tokenizer v2 (48 kHz)**, **DAC (44.1 kHz)**, **FlowDec (48 kHz)**, **MingTok-Audio (50 Hz causal continuous VAE)**, or **Stable Audio Open Oobleck VAE (44.1 kHz stereo)** (respecting ARR license terms).

### Further Navigation (v3.0 Chapter Calibration)

- **[Chapter 2: Digital Audio I/O Physics and Classical Acoustic Features](../../../../chapters_en/02_audio-io-physics-classical-features.md)** and **[Chapters 4–5: Continuous Audio Encoders and Speech SSL](../../../../chapters_en/04_continuous-audio-encoders-alignment.md)**: HTK vs. Slaney filterbank gain tilt is shown in [`fig09`](../../../../figures_en/fig09_ch02_htk_vs_slaney_mel.png).
- **[Chapter 17: Pluggable Speech Output Interfaces and Neural Audio Codecs](../../../../chapters_en/17_pluggable-speech-output-codecs.md)** (Vol. 3 interface and codec anchor): Codebook collapse vs. FSQ appears in [`fig15`](../../../../figures_en/fig15_ch03_codebook_collapse_vs_fsq.png), Mimi three-bitrate trade-offs in [`fig16`](../../../../figures_en/fig16_ch03_mimi_three_bitrates.png), and causal streaming vocoder OLA in [`fig18`](../../../../figures_en/fig18_ch03_vocoder_streaming_ola.png).
- **[Chapter 35: Elective Modern Acoustic Generation](../../../../chapters_en/35_elective-modern-acoustic-generation.md)** (Vol. 6 sole mathematical SSOT for acoustic generation): Covers streaming AR/hybrid TTS, OT-CFM (`G39`), tokenizer-free continuous latents (`VibeVoice`/`Pocket-TTS`), and discrete block diffusion.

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
20. Low Frame-Rate Degradation Analysis: *Probing Low Frame Rate Degradation in Neural Audio Codecs* (`arXiv:2606.16969`), 2026.
