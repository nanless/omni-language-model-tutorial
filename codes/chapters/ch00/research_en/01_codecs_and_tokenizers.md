# Handbook 01: Neural Audio Codecs & Speech Tokenizer Reproduction (HB-01)

🌐 [简体中文](../research/01_codecs_and_tokenizers.md) ｜ **English**

> **Handbook Scope**: Companion to [Chapter 2](../../../../chapters_en/02_acoustic-frontends-ssl.md) and [Chapter 3](../../../../chapters_en/03_neural-codecs-tokenizers.md), organized in a four-step progressive arc—**20-line minimal runnable Hello-World → line-by-line core upstream source anatomy → critical flag red-line table → postponed flagship selection & license dictionary**—so beginners first compress a 24 kHz waveform into a `(1, 8, 25)` discrete code matrix on an everyday laptop before mastering seven flagship codecs, cross-repo tensor bridging, and SSL encoder lineages.
>
> **Evidence Badges & Canonical Sources (Information cutoff: 2026-12-25)**: Tagged per [`README.md`](README.md) with **`[A-Source Verified]`**, **`[B-Official Docs & Paper]`**, and **`[C-Isolated GPU Recipe]`**; all repositories and licenses match [`SOURCES.lock.json`](../SOURCES.lock.json) (268 locked repositories), and canonical metrics follow [`docs/source-authority.md`](../../../../docs/source-authority.md#english) and [`reports/snapshots/2026-12.json`](../../../../reports/snapshots/2026-12.json) Matrix 3. In §6.1, **Mimi 8-cb** is anchored to **Llasa Tab. 1** (`PESQ-WB 2.25 / NB 2.80 / STOI 0.91 / UTMOS 3.56 / SIM 0.73`), with the SAC Tab. 1 retest (`2.26 / 2.80 / 0.91 / 3.63 / 0.74`) listed separately as a cross-protocol reference.

---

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

## 2. Core Upstream Source Anatomy: Split-RVQ, 8D FSQ & Axis Bridging (`[A-Source Verified]`)

After running a black-box call, open two canonical upstream codebases to map Chapter 3's equations directly onto live tensor flows: **Mimi Split-RVQ** (low-frame-rate multi-codebook standard) and **NeuCodec / S3 Tokenizer 8D FSQ** (codebook-free flat single-stream standard).

### 2.1 Mimi Causal SEANet & Split-RVQ (`kyutai-labs/moshi`)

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

### 2.2 8D FSQ Source Anatomy in NeuCodec & S3 Tokenizer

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

### 2.3 Cross-Repo Tensor Axis Bridging & Silent Transposition Failure Demo (`N9`)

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

When wiring multi-repo pipelines, normalize all codes to `(B, Q, T)` at ingestion with `to_canonical_bqt`, blocking empty tensors, square `T == Q` ambiguity, and out-of-range vocabulary indices:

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

---

## 3. Critical Flag Red-Line Table: Why Set It & Failure Modes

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

---

## 4. Minimal Isolated-Environment Recipes for Seven Codecs (`[C-Isolated GPU Recipe]`)

Start at the tutorial root. Run `export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"` before changing directories. Each recipe imports its own [input helpers](../handbook_inputs.py), resolves the bundled file or an absolute path in `OMNI_WAV` before loading weights, and reads no state from §1. Install matching Torch and torchaudio builds for waveform conversion. §4.2 stops at tokens.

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

### 4.5 FocalCodec & FocalCodec-Stream (Single-Codebook BSQ, 0.16–0.80 kbps)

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

### 4.6 MOSS-Audio-Tokenizer (12.5 Hz CNN-Free Causal Transformer, Apache-2.0)

- **Official Repo**: [`OpenMOSS/MOSS-Audio-Tokenizer`](https://github.com/OpenMOSS/MOSS-Audio-Tokenizer) · Paper: `arXiv:2602.10934` (OpenMOSS / Fudan Univ., 2026-02, covering `v1` 1.6B 24 kHz mono); subsequent `Nano` (~20–22M) and `v2` (2B 48 kHz stereo) releases originate from the **2026-04 / 2026-06 official OpenMOSS release pages** (not the February paper).
- **Core Architecture**: A homogeneous, CNN-free strictly causal Transformer (CAT) trained from scratch on 3M hours of speech, sound effects, and music. It emits 12.5 Hz, 32-layer factorized RVQ tokens ($V=1024$/layer) with inference-time bitrate scaling from **0.125 to 4.0 kbps** across `v1` (1.6B 24 kHz mono, Feb paper) plus subsequent official `v2` (2B 48 kHz stereo) and `Nano` (~20–22M) Apache-2.0 checkpoints.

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
    # Pass chunk_duration=0.08 for streaming long-form audio chunks
    enc = model.encode(wav, return_dict=True)
    for n_q in (8, 32):
        dec = model.decode(enc.audio_codes[:n_q], return_dict=True)
        audio_np = dec.audio.squeeze(0).transpose(0, 1).cpu().numpy()
        print(f"[MOSS-CAT n_q={n_q}] codes={tuple(enc.audio_codes[:n_q].shape)}, bitrate={12.5 * n_q * 10 / 1000:.2f} kbps")
        sf.write(f"out_moss_q{n_q}.wav", audio_np, model.sampling_rate)
```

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

## 5. Postponed Reference Catalog: Flagship Selection & Four-Layer License Audit (As of 2026-12-25)

> **Cross-Reference**: This section is the **Layer-2 extended source & license archive** for Chapter 3's 16-model tokenizer matrix ([§3.3.2](../../../../chapters_en/03_neural-codecs-tokenizers.md#sec-3-3-2)) and ultra-low fixed-rate frontier ([§3.4.2](../../../../chapters_en/03_neural-codecs-tokenizers.md#sec-3-4-2)). Beginners can read Chapter 3's slimmed decision table first and return here on demand during selection or reproduction.

In open-source speech and omni audio, inspecting only a GitHub root `LICENSE` badge misses major commercial risks. Use these lookup tables on demand to audit **code license, weight license, upstream data/teacher lineage, and commercial verdict** across seven core targets, extended codecs, continuous VAEs, and SSL encoders.

### 5.1 Seven Core Reproduction Targets (`[B-Official Docs & Paper]`)

| Model / Repo & Primary Paper | Sample & Frame Rate | Quantizer ($Q \times V$) & Bitrate | Streaming & Algo Delay | Code / Weight License | Upstream Lineage & Commercial Verdict |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **Mimi**<br>[kyutai-labs/moshi](https://github.com/kyutai-labs/moshi)<br>`arXiv:2410.00037` | 24 kHz<br>12.5 Hz | Split-RVQ: 1 semantic + 7–31 acoustic<br>$V=2048$; default 8-cb = **1.10 kbps** | Strictly causal<br>**80 ms** frame (25 Hz 250-frame window = **10 s**) | MIT (Py) / Apache-2.0 (Rust)<br>Weights **CC-BY-4.0** | WavLM-Large L6 distillation; no NC taint; **commercial OK (attribution required)** |
| **S3 Tokenizer / CosyVoice 3**<br>[FunAudioLLM/CosyVoice](https://github.com/FunAudioLLM/CosyVoice)<br>[xingchensong/S3Tokenizer](https://github.com/xingchensong/S3Tokenizer)<br>`2407.05407` / `2412.10117` / `2505.17589` | 16 kHz in /<br>24 kHz out<br>25 Hz | Supervised speech encoder bottleneck<br>v1 VQ-4096 → v2/v3 8D FSQ ($3^8=6561$), **0.32 kbps** | Chunk-aware causal flow matching<br>~150 ms TTFA | Code Apache-2.0<br>Weights Apache-2.0 | v2 uses SenseVoice-Large and v3 uses MinMo. See [CosyVoice 3 Figure 2(a)](https://arxiv.org/html/2505.17589v2) |
| **X-Codec 2.0**<br>[zhenye234/X-Codec-2.0](https://github.com/zhenye234/X-Codec-2.0)<br>Hub: [HKUSTAudio/xcodec2](https://huggingface.co/HKUSTAudio/xcodec2)<br>`arXiv:2502.04128` | 16 kHz<br>50 Hz | Single-layer 8D FSQ `(4,4,4,4,4,4,4,4)`<br>$4^8=65{,}536$, **0.80 kbps** | Non-streaming offline<br>(w2v-BERT2 + Vocos) | Code MIT<br>Weights **CC-BY-NC-4.0** | Inherits public speech + Emilia NC restriction; **academic research only** (use NeuCodec commercially) |
| **Qwen-TTS-Tokenizer-12Hz**<br>[QwenLM/Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS)<br>`arXiv:2601.15621`, `2509.17765` | 24 kHz<br>12.5 Hz | 16-level multi-codebook (1 semantic + 15 residual)<br>$V=2048$, **2.20 kbps** + Code2Wav | Strictly causal conv<br>80 ms frame (~97 ms TTS) | Code Apache-2.0<br>Weights Apache-2.0 | Qwen multilingual speech pipeline, end-to-end causal decoder; **commercial-friendly** |
| **FocalCodec / -Stream**<br>[lucadellalib/focalcodec](https://github.com/lucadellalib/focalcodec)<br>`arXiv:2502.04465`, `2509.16195` | 16 kHz<br>50 / 25 / 12.5 Hz | Single-codebook BSQ<br>$V=2^{13}=8192$ / $2^{16}=65536$, **0.16–0.80 kbps** | Offline / causal Stream<br>**80 ms** delay | Code Apache-2.0<br>Weights Apache-2.0 | WavLM-Large teacher (MIT) extraction and multi-stage causal distillation; **commercial-friendly** |
| **MOSS-Audio-Tokenizer (CAT)**<br>[OpenMOSS/MOSS-Audio-Tokenizer](https://github.com/OpenMOSS/MOSS-Audio-Tokenizer)<br>`arXiv:2602.10934` (v1); v2/Nano on 2026-04/06 official releases | 24 kHz mono (v1)<br>48 kHz stereo (v2)<br>**12.5 Hz** | 32-layer factorized RVQ ($V=1024$/layer)<br>Variable **0.125–4.0 kbps** | CNN-free strictly causal Transformer<br>**80 ms** frame (v1 1.6B; later v2 2B / Nano) | Code Apache-2.0<br>Weights Apache-2.0 | Trained from scratch on 3M hrs speech + SFX + music; **commercial-friendly (unified causal flagship)** |
| **NeuCodec**<br>[neuphonic/neucodec](https://github.com/neuphonic/neucodec)<br>`arXiv:2509.09550` | 16 kHz in /<br>24 kHz out<br>50 Hz | Single-codebook 8D FSQ `(4,4,4,4,4,4,4,4)`<br>$4^8=65{,}536$, **800 bps (0.80 kbps)** | Low-latency / includes 42M `Distill-NeuCodec` | Code Apache-2.0<br>Weights Apache-2.0 | NC-free commercial speech, bit-flip transmission robust; **commercial-friendly** |

### 5.2 Extended Codecs, Continuous VAEs, Benchmarks & Quantization Libraries (`[B-Official Docs & Paper]`)

Beyond the seven core reproduction scripts, production selection benefits from tracking these 2023–2026 discrete codecs, continuous VAEs, classic baselines, and standardized evaluation suites:

| Model / Repository | Paper & Architectural Role | Code / Weight License | Key Engineering & Compliance Notes |
| :--- | :--- | :--- | :--- |
| **MingTok-Audio (`AudioVAE`)**<br>[inclusionAI/MingTok-Audio](https://github.com/inclusionAI/MingTok-Audio) | `arXiv:2511.05516`; ~1B CNN-free strictly causal Transformer continuous VAE (50 Hz) | Apache-2.0 / Apache-2.0 | Unified understanding, generation, and editing continuous benchmark against 1B+ discrete RVQ codecs |
| **LongCat-Audio-Codec**<br>[meituan-longcat/LongCat-Audio-Codec](https://github.com/meituan-longcat/LongCat-Audio-Codec) | `arXiv:2510.15227`; 16.67 Hz, 0.43–0.87 kbps, decoupled 1 semantic + parallel/residual acoustic codebooks | MIT / MIT | Streaming low-latency detokenizer (~100 ms) designed specifically for speech LLMs; clean MIT terms |
| **FlowDec**<br>[facebookresearch/FlowDec](https://github.com/facebookresearch/FlowDec) | `arXiv:2503.01485` (ICLR 2025); 48 kHz full-band non-adversarial discrete codec + few-step CFM postfilter | **CC-BY-NC-4.0** (code & weights, non-commercial) | Bridges classical discrete coding with stochastic conditional flow-matching refinement; academic non-commercial research only |
| **Higgs Audio v2 Tokenizer**<br>HF: `bosonai/higgs-audio-v2-tokenizer` | [boson-ai/higgs-audio](https://github.com/boson-ai/higgs-audio); 24 kHz, **25 Hz** (hop 960) unified speech + music + SFX RVQ | **Boson Higgs Audio 2 Community License (`<= 100k` AAU free commercial, plus Meta Llama 3 terms)** | Fast non-diffusion transposed-conv decoder; exceeding 100k AAU or hosted commercial service requires a separate Boson AI license |
| **FACodec (NaturalSpeech 3)**<br>[open-mmlab/Amphion](https://github.com/open-mmlab/Amphion) | `arXiv:2403.03100` (Microsoft Research); Factorized VQ disentangling content, prosody, timbre, and acoustic detail | Code MIT (Amphion) / pretrained weights **CC-BY-NC-4.0** (research) | Supervised losses + gradient reversal establish orthogonal four-attribute disentanglement; retrain on clean data for commercial use |
| **LFSC (NVIDIA)**<br>[NVIDIA/NeMo](https://github.com/NVIDIA/NeMo) | `arXiv:2409.12117`; 21.5 Hz, 1.89 kbps FSQ + adversarial low-frame-rate speech codec | Code Apache-2.0 / official NeMo weights **CC-BY-4.0** (succeeded by 12.5 Hz `NanoCodec`) | Demonstrates fast Speech LLM training and inference convergence via low-rate FSQ |
| **SoundStorm / AudioLM** | `arXiv:2305.09636` / `2209.03143` (Google); MaskGIT-style parallel non-AR RVQ acoustic token generation | Closed weights (community reimpls) | Established hierarchical semantic + acoustic coding and parallel masked decoding (precursor to MaskGCT) |
| **Stable Audio Open (`Oobleck VAE`)**<br>[Stability-AI/stable-audio-tools](https://github.com/Stability-AI/stable-audio-tools) | `arXiv:2407.14358`; canonical 44.1 kHz stereo continuous Audio-VAE | MIT / **Stability Community License (<1M USD ARR)** | Continuous-latent general-audio counterpart to discrete DAC/EnCodec; observe ARR revenue ceiling |
| **ZipCodec**<br>[lucadellalib/zipcodec](https://github.com/lucadellalib/zipcodec) | `arXiv:2609.11642`; 16 kHz, **6.25 Hz** (160 ms causal hop, 0.80 kbps) scalar spherical quantization | Apache-2.0 / Apache-2.0 | 842M research ultra-low-frame-rate codec, single-stream CPU real-time; verify exported API class |
| **XY-Tokenizer / FireRedTTS-2** | `arXiv:2506.23325` (12.5 Hz 8-RVQ 1.00 kbps); `arXiv:2509.02020` (12.5 Hz 16-RVQ 2.20 kbps) | **XY-Tokenizer**: **Apache-2.0** stated in README & HF model card (no root `LICENSE` file on GitHub; archive the notice for enterprise audits); **FireRedTTS-2**: **Apache-2.0** | `XY-Tokenizer` (LibriSpeech unified `PESQ-WB 2.41` / `SIM 0.83`, author subset `2.49`; Seed-EN/ZH `2.14/2.24`) mitigates semantic-acoustic conflict; `FireRedTTS-2` streams at ~140 ms TTFA |
| **DAC**<br>[descriptinc/descript-audio-codec](https://github.com/descriptinc/descript-audio-codec) | `arXiv:2306.06546`; 44.1 kHz high-fidelity general audio & music baseline (9-RVQ, ~8 kbps) | MIT / MIT | Non-causal default; Snake activations and factorized $\ell_2$-normalized codebooks |
| **EnCodec**<br>[facebookresearch/encodec](https://github.com/facebookresearch/encodec) | `arXiv:2210.13438`; 24 kHz mono (75 Hz, **causal**) / 48 kHz stereo (150 Hz, **non-causal**) | MIT / **CC-BY-NC-4.0** | Encoder strides are **`(2, 4, 5, 8)`** (decoder reversed `(8, 5, 4, 2)`); weights are non-commercial |
| **BigCodec**<br>[Aria-K-Alethia/BigCodec](https://github.com/Aria-K-Alethia/BigCodec) | `arXiv:2409.05377` (**Univ. of Tokyo & Microsoft Research**); 159M single-codebook (80 Hz, 1.04 kbps) | MIT / MIT | The [encoder](https://arxiv.org/html/2409.05377v1) has two unidirectional LSTM layers. The full configuration is noncausal. Check convolutions and padding when assessing lookahead. |
| **SpeechTokenizer / WavTokenizer / DualCodec / MiMo** | `SpeechTokenizer` (50 Hz 8-RVQ); `WavTokenizer` (single-codebook iSTFT); `DualCodec` (`Amphion`); `MiMo-Audio-Tokenizer` (1.2B 25 Hz) | Apache-2.0 / MIT (watch `DualCodec` Emilia NC) | `MiMo-Audio-Tokenizer` pairs with 4× patch aggregation (6.25 Hz) in MiMo-Audio-7B |
| **Codec-SUPERB, DASB & VQ Library** | `Codec-SUPERB` (`arXiv:2402.13071`); `DASB` (`arXiv:2406.14294`); [`vector-quantize-pytorch`](https://github.com/lucidrains/vector-quantize-pytorch) | Apache-2.0 / MIT | Multi-task codec evaluation suites beyond raw LibriSpeech PESQ plus pure-PyTorch quantization reference code |

### 5.3 SSL Encoder Taxonomy: Music, Massively Multilingual, JEPA & Syllabic (`[B-Official Docs & Paper]`)

Complementing Chapter 2's speech SSL coverage (`HuBERT`, `WavLM`, `Whisper`), the table below indexes four essential encoder lineages:

| Encoder Lineage | Landmark Models & Verified Papers | Official Repos / Ecosystem | Architectural Significance |
| :--- | :--- | :--- | :--- |
| **Music SSL & Cross-Modal MIR** | **MERT** (`2306.00107`), **MuQ / MuQ-MuLan** (`2501.01108`), **CLaMP 2** (`2410.13267`), **CLaMP 3** (`2502.10362`) | `yizhilll/MERT`, `tencent-ailab/MuQ`, `sanderwood/clamp3` | `MERT` blends acoustic RVQ-VAE + music-theory CQT teachers; `MuQ` adds bilingual music-text alignment; `CLaMP 3` unifies audio, MIDI, sheet music, and text |
| **Massively Multilingual Speech SSL** | **Google USM** (`2303.01037`, 2B / 12M h / 300+ langs), **XLS-R** (`2111.09296`, 128 langs), **Meta MMS** (`2305.13516`, 1,000+ langs), **Omnilingual ASR** (`2511.09690`, 7B / 1,600+ langs) | `facebookresearch/omnilingual-asr` (**Apache-2.0**), HF `facebook/mms-*` | Maps SSL scaling from 1k h English to 12M h and 1,600+ languages; `Omnilingual ASR` ships Apache-2.0 weights |
| **General Audio JEPA & Event Probing** | **Audio-JEPA** (`2507.02915`), **WavJEPA** (`2509.23238`, raw-waveform latent prediction), **Whisper-AT** (`2307.03183`) | `LudovicTuncay/Audio-JEPA`, `labhamlet/wavjepa`, `YorickHe/Whisper-AT` | `Audio-JEPA`/`WavJEPA` predict abstract latents without waveform reconstruction; `Whisper-AT` proves frozen Whisper encoders retain strong audio event cues |
| **Syllabic & Articulatory Coding** | **Sylber** (`2410.07168`, ~4–5 Hz syllabic embeddings), **SPARC** (`2406.12998`, 14-ch 50 Hz vocal-tract kinematics) | `Berkeley-Speech-Group/sylber`, `Berkeley-Speech-Group/Speech-Articulatory-Coding` | Compresses speech to near-text syllabic or articulatory rates, linking Chapter 3 ultra-low rates and Chapter 20 clinical speech |

---

## 6. Reproduction Pareto Anchors & Canonical Benchmark Pointer (`[B-Official Docs & Paper]`)

Check the paper and configuration in the [metric ledger](../../../../docs/source-authority.md#english) and [HB-06](06_benchmarks_errata_and_licenses.md). This section shares one canonical baseline with the header: the **Mimi (8 codebooks)** primary row below anchors to the [Llasa Table 1](https://arxiv.org/html/2502.04128v1) retest (`PESQ-WB 2.25 / NB 2.80 / STOI 0.91 / UTMOS 3.56 / SIM 0.73`). The 16 kHz resampled [SAC Table 1](https://aclanthology.org/2026.acl-long.138.pdf#page=6) retest (`PESQ-WB 2.26 / NB 2.80 / STOI 0.91 / UTMOS 3.63 / SIM 0.74`, plotted in Figures 16 and 17) is kept separately as a cross-protocol reference, and [Moshi](https://arxiv.org/html/2410.00037v1) additionally reports ViSQOL, MOSNet, and MUSHRA.

### 6.1 LibriSpeech `test-clean` Signal & Perceptual Anchors (Compare with `2026-12.json` Matrix 3)

| Codec & Primary Source Table | Streaming Rate / Codebook Config & Bitrate | PESQ-WB $\uparrow$ | STOI $\uparrow$ | UTMOS $\uparrow$ | SIM $\uparrow$ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Ground Truth (Reference)**<br>X-Codec2 / BigCodec | 16 kHz original reference | 4.64 | 1.00 | 4.09 | 1.00 |
| **MOSS-Audio-Tokenizer (32-cb)**<br>`arXiv:2602.10934` Tab. 2 | Causal 12.5 Hz · $32 \times 1024$ RVQ · **4.00 kbps** | **3.69** | **0.97** | N/A | **0.97** |
| **Qwen-TTS-Tokenizer-12Hz**<br>Qwen3-TTS Tab. 4 (`2601.15621`) | Causal 12.5 Hz · $16 \times 2048$ RVQ · **2.20 kbps** | **3.21** | **0.96** | **4.16** | **0.95** |
| **Mimi (16-cb)**<br>Qwen3-TTS Tab. 4 (`2601.15621`) | Causal 12.5 Hz · $16 \times 2048$ RVQ · **2.20 kbps** | 2.88 | 0.94 | 3.87 | 0.87 |
| **MOSS-Audio-Tokenizer (8-cb)**<br>`arXiv:2602.10934` Tab. 2 | Causal 12.5 Hz · $8 \times 1024$ RVQ · **1.00 kbps** | 2.87 | 0.94 | N/A | 0.88 |
| **X-Codec 2.0** *(NC weights)*<br>`2502.04128` / Qwen3-TTS Tab. 4 | Non-streaming 50.0 Hz · 8D FSQ `[4]*8` · **0.80 kbps** | 2.43 | 0.92 | 4.13 | 0.82 |
| **XY-Tokenizer**<br>`2506.23325` / Qwen3-TTS Tab. 4 | Non-streaming 12.5 Hz · 8-RVQ ($V=1024$) · **1.00 kbps** | 2.41 | 0.91 | 3.98 | 0.83 |
| **Mimi (8 codebooks)**<br>[Llasa Table 1](https://arxiv.org/html/2502.04128v1) labels it Mini and cites Défossez et al. (`2410.00037`) in §3.1.2 | Causal 12.5 Hz · $8 \times 2048$ RVQ · **1.10 kbps** | 2.25 | 0.91 | 3.56 | 0.73 |

> **NeuCodec Separate Protocol Note (`arXiv:2509.09550` Tab. 2)**: The paper reports clean reconstruction on a **CMU-Arctic subset**—`NeuCodec` (635M, 24 kHz decode) scores STOI `0.90`, PESQ `2.04`, WER `2.6%`, `encRTF = 0.018`, while `Distill-NeuCodec` (42M, 24 kHz) achieves STOI `0.91`, PESQ `2.12`, WER `2.8%`, `encRTF = 0.003`. LibriSpeech `test-clean` is evaluated under 10%–20% bit-flip channel noise; keep protocols separate from clean LibriSpeech rows.

### 6.2 Ultra-Low-Bitrate Generative Pareto Pair (UTMOS / `Whisper-small` dWER / SIM)

At ultra-low bitrates, `FocalCodec` relaxes sample-level phase alignment. We retain strictly two Pareto anchors—the **offline extreme** and **80 ms causal streaming** checkpoints (see `2026-12.json` Matrix 3, `Codec-SUPERB`, and `DASB` for full sweeps):

| Codec Anchor & Source Paper | Streaming Delay & Frame Rate | Bitrate (kbps) | UTMOS $\uparrow$ | dWER (%) $\downarrow$ | SIM (%) $\uparrow$ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **FocalCodec @12.5 (Offline Extreme)**<br>`arXiv:2502.04465` | Offline non-streaming · 12.5 Hz | **0.16** | **4.22** | 7.94 | 93.9 |
| **FocalCodec-S@50-65k (Causal Stream)**<br>`arXiv:2509.16195` | Causal streaming **80 ms** · 50.0 Hz | 0.80 | 3.85 | **3.68** | **97.0** |

---

## 7. Engineering Selection Checklist

Filter candidates top-down by hard product constraints rather than chasing a single leaderboard headline score:

- **Strict full-duplex low latency with end-to-end causal decoding**: Prefer **MOSS-Audio-Tokenizer** (Apache-2.0, 12.5 Hz CNN-free causal, unified speech + SFX + music with variable bitrate), **Qwen-TTS-Tokenizer-12Hz** (Apache-2.0, 2.20 kbps, 97 ms TTS TTFA), **LongCat-Audio-Codec** (MIT, 16.67 Hz, ~100 ms), or **Mimi** (CC-BY-4.0, 80 ms frame, 1.10 kbps).
- **Single-codebook flat vocabulary plugged directly into a standard text LLM**: For commercial compliance, choose **NeuCodec** (Apache-2.0, 8D FSQ `[4]*8`, zero NC data taint), **S3 Tokenizer / CosyVoice 3** (Apache-2.0 with causal flow matching), or **FocalCodec** (Apache-2.0). For academic LLaSA reproduction, **X-Codec 2.0** remains available (CC-BY-NC-4.0 weights).
- **Music, polyphonic vocals, complex SFX, or continuous latents**: Switch to **MOSS-Audio-Tokenizer v2 (48 kHz)**, **DAC (44.1 kHz)**, **FlowDec (48 kHz)**, **MingTok-Audio (50 Hz causal continuous VAE)**, or **Stable Audio Open Oobleck VAE (44.1 kHz stereo)** (respecting ARR license terms).

### Further Navigation

- **[Chapter 2: Acoustic Front-Ends, Streaming Mel Spectrograms & Speech SSL](../../../../chapters_en/02_acoustic-frontends-ssl.md)**: HTK vs. Slaney filterbank gain tilt is shown in [`fig09`](../../../../figures_en/fig09_ch02_htk_vs_slaney_mel.png).
- **[Chapter 3: Neural Audio Codecs, Discrete Tokenizers & Vocoders](../../../../chapters_en/03_neural-codecs-tokenizers.md)**: Codebook collapse vs. FSQ appears in [`fig15`](../../../../figures_en/fig15_ch03_codebook_collapse_vs_fsq.png), Mimi three-bitrate trade-offs in [`fig16`](../../../../figures_en/fig16_ch03_mimi_three_bitrates.png), and causal streaming vocoder OLA in [`fig18`](../../../../figures_en/fig18_ch03_vocoder_streaming_ola.png).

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
