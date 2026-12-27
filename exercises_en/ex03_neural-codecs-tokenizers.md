# Workbook: Chapter 3: Neural Audio Codecs, Tokenizers & Streaming Vocoders

🌐 [简体中文](../exercises/ex03_neural-codecs-tokenizers.md) ｜ **English**

> This companion workbook collects all **20** zero-GPU exercises and progressive solutions (`E03-01–E03-20`) for [Chapter 3: Neural Audio Codecs, Tokenizers & Streaming Vocoders](../chapters_en/03_neural-codecs-tokenizers.md) in Volume III alongside the main monograph.
>
> - **Back to chapter**: [Chapter 3: Neural Audio Codecs, Tokenizers & Streaming Vocoders](../chapters_en/03_neural-codecs-tokenizers.md)
> - **Check student stubs**: `.venv/bin/python scripts/omni_lab.py check ch03`
> - **List chapter runners**: `.venv/bin/python scripts/omni_lab.py run ch03 --list`

---

### 3.6.3 20 Zero-GPU Exercises: 5 Core Must-Do + 15 Tiered Extensions (`E03-01` to `E03-20`)

All 20 deterministic experiments (`seed = 202603`, pure CPU runtime `< 0.3 s`) live in [`vq_rvq_fsq.py`](../codes/chapters/ch03/core/vq_rvq_fsq.py), [`vocoder_gan_flow.py`](../codes/chapters/ch03/core/vocoder_gan_flow.py), and [`tonal_pitch_collapse.py`](../codes/chapters/ch03/core/tonal_pitch_collapse.py). Run them from the repository root:

```bash
.venv/bin/python -m codes.chapters.ch03.chapter03_experiments
.venv/bin/python -m codes.chapters.ch03.examples.generate_ch03_audio --check
```

Below are the **5 core backbone exercises** to complete on a first pass, followed by a folded drawer holding the remaining 15 tiered derivations and code checks (all 20 exercise anchors are preserved).

<a id="e03-03"></a>

#### E03-03 (Core 1): VQ-VAE Straight-Through Forward Equivalence and Analytical Commitment Gradient

**Problem** (Hand math + check): Given $\mathbf{Z}_e = \begin{bmatrix}1.2 & -0.7\\ -0.8 & 0.9\end{bmatrix}$, codebook $\mathbf{E} = \begin{bmatrix}1.0 & -1.0\\ -1.0 & 1.0\\ 0.0 & 0.0\end{bmatrix}$, and $\beta_{\mathrm{cmt}} = 0.25$, use Eq. (3-5) to find nearest-neighbor indices, max forward deviation between STE and $\mathbf{Z}_q$, and codebook loss. Verify the analytical commitment partial derivative with respect to $z_{e,0,0}$ against central finite differences ($\epsilon = 10^{-6}$).

<details><summary>Hint</summary>

Under full-tensor mean normalization, divide by $TD = 4$; the commitment gradient scale factor on $z_{e,0,0}$ is $2\beta_{\mathrm{cmt}} / (TD)$.

</details>
<details><summary>Key Step</summary>

Frame 0 is closest to codeword 0 (squared distance $0.13$), and frame 1 is closest to codeword 1 (squared distance $0.05$), hitting `[0, 1]` with `0.0` forward deviation.

</details>
<details><summary>Final Answer</summary>

Codebook loss is $(0.13 + 0.05)/4 = \mathbf{0.045}$; analytical partial derivative is $\frac{2\times 0.25}{4}\times 0.2 = \mathbf{0.025}$, matching finite differences within `2.75 × 10⁻¹²`.

</details>

<a id="e03-08"></a>

#### E03-08 (Core 2): 8-Stage RVQ SNR Progression, Prefix Truncation Equivalence, and Axis-Order Bridge

**Problem** (Zero-GPU lab): Train an 8-stage RVQ (8 codewords per stage) on 128 frames of 8D Gaussian latents and log cumulative reconstruction SNR (`dB`) at $Q \in \{1, 2, 4, 8\}$ via Eq. (3-12). Run inference truncated to $Q_{\mathrm{drop}} = 4$, check that its MSE matches stage 4 of the full 8-stage pass, and transpose `(128, 8)` to codebook-first layout.

<details><summary>Hint</summary>

For isotropic Gaussian vectors, theoretical gain per stage is roughly $6.02 \times 3 / 8 \approx 2.26\ \mathrm{dB}$; LLMs expect `(T, Q)` while codec APIs often return `(Q, T)`.

</details>
<details><summary>Key Step</summary>

Cumulative SNR at $Q = 1, 2, 4, 8$ progresses through `2.256`, `4.482`, `8.975`, and `18.116 dB`.

</details>
<details><summary>Final Answer</summary>

Truncated 4-stage MSE matches full 8-stage level 4 within `< 10⁻¹²` (strictly equivalent); transposed codebook-first shape is `(8, 128)`.

</details>

<a id="e03-11"></a>

#### E03-11 (Core 3): Non-Uniform Codebook and Hybrid VQ+FSQ Information-Density Arithmetic

**Problem** (Hand math + check): Use decimal bitrate rules (Eqs. 3-11, 3-14, and 3-21) alongside `codec_bitrate_bps`, `nonuniform_rvq_bitrate`, and `hybrid_vq_fsq_bitrate` in `vq_rvq_fsq.py` to compute three budgets. (1) **Hybrid VQ+FSQ**: find semantic, acoustic, total bitrate, and semantic share for `Voxtral Codec` (`12.5 Hz`, 1-level `8,192` semantic VQ + 36D `21`-level acoustic FSQ). (2) **Non-uniform RVQ**: compute bitrates and savings vs. uniform `1,024` codebooks for `MiMo-Audio-Tokenizer` (`25 Hz`, `2×1024 + 18×128`) at `4 / 8 / 12 / 20` levels. (3) **Uniform baselines**: evaluate `Mimi` 6/8/16/32-cb, `Qwen3-TTS-12Hz` (16-cb), and four single-stream codecs (Single-Codec, S3Tokenizer, FocalCodec, TaDiCodec).

<details><summary>Hint</summary>

Recall per-axis bit counts: $\log_2 8192 = 13$, $\log_2 21 \approx 4.3923$, $\log_2 1024 = 10$, $\log_2 128 = 7$, and $\log_2 2048 = 11$; always convert audio bitrates with $1\ \mathrm{kbps} = 1{,}000\ \mathrm{bps}$.

</details>
<details><summary>Key Step</summary>

- **Voxtral hybrid**: semantic `162.50 bps` (`7.60%`) + acoustic `1,976.54 bps` (`92.40%`) = **`2,139.04 bps` (`2.14 kbps`)**;
- **MiMo non-uniform**: 4/8/12/20-cb yield **`0.85 / 1.55 / 2.25 / 3.65 kbps`**, saving **`15.0% / 22.5% / 25.0% / 27.0%`** over uniform `1,024`.

</details>
<details><summary>Final Answer</summary>

Mimi 6/8/16/32-cb give `0.825 / 1.10 / 2.20 / 4.40 kbps` (`Qwen3-TTS-12Hz` also equals `2.20 kbps`). Single-stream payloads are Single-Codec `304.6875 bps`, S3Tokenizer `316.9925 bps` (`325 bps` with 13-bit fixed packing), FocalCodec `162.5 bps`, and TaDiCodec `87.5 bps`.

</details>

<a id="e03-12"></a>

#### E03-12 (Core 4): Ultra-Low Frame-Rate Buffering Floor, Sub-6.25 Hz Analysis, and VFR / BPE Compression

**Problem** (Hand math + check): (1) Using Eq. (3-25), compute physical single-frame buffering latency (`ms`) for `50 / 25 / 12.5 / 7.5 (VibeVoice) / 6.25 / 5.0 / 3.125 / 1.5625 Hz`, and cite `arXiv:2606.16969` to explain why offline compression passes `6.25 Hz` while live full-duplex remains constrained; (2) merge the 20-frame sequence `[0,0,0,0, 1, 2,2,2, 3, 4,4,4,4, 5,5, 0,0,0, 6, 7]` with $L_{\max}=4$ to find $\rho_{\mathrm{VFR}}$ via Eq. (3-26); (3) merge pair `(1,2)` in the 14-token sequence `[1,2,3, 1,2,3, 4, 1,2,3, 5, 1,2,3]` to find $\rho_{\mathrm{BPE}}$.

<details><summary>Hint</summary>

Physical single-frame buffering is $1{,}000 / f_r\ \mathrm{ms}$; separate offline phonetic recoverability from live causal clock wait.

</details>
<details><summary>Key Step</summary>

The eight frame periods are **`20.0 / 40.0 / 80.0 / 133.33 / 160.0 / 200.0 / 320.0 / 640.0 ms`**. `2606.16969` refutes a `6.25 Hz` phoneme-collision cliff so offline models operate smoothly at `1.6–3.1 Hz`, yet `320–640 ms` buffering per frame exceeds live full-duplex interaction budgets.

</details>
<details><summary>Final Answer</summary>

VFR collapses 20 frames into 9 units for $\rho_{\mathrm{VFR}} = 20 / 9 \approx \mathbf{2.2222\times}$; BPE merges `(1, 2)` 4 times into 10 tokens for $\rho_{\mathrm{BPE}} = 14 / 10 = \mathbf{1.4\times}$.

</details>

<a id="e03-16"></a>

#### E03-16 (Core 5): Streaming Upsampling Chains and First-Packet Latency Ledger Across Four Flagship Systems

**Problem** (Hand math + check): Complete two checks using Eq. (3-32). (1) Verify the total upsampling ratios of `Code2Wav` `(8,5,4,3)` + `(2,2)` and `Mimi` `(2,8,6,5,4)`, confirming both map `12.5 Hz` back to `24 kHz`. (2) Compute first-packet latency for `Qwen3-TTS-Tokenizer-12Hz` (0.6B measured `93 ms` LM TTFP + `4 ms` decode; 1.7B `101 ms`), `Mimi + Moshi` (`12.5 Hz`, $B_{\mathrm{blk}}=1, B_{\mathrm{la}}=0, \Delta_{\mathrm{ac}}=1$), `CosyVoice 2` (2-token lookahead `150 ms` measured vs. 3-token lookahead `160 ms` algorithmic floor), and `Qwen2.5-Omni` sliding-window DiT (`50 Hz` Mel `24 + 24` frames + `80 ms` ODE).

<details><summary>Hint</summary>

`Qwen2.5-Omni`'s DiT expands `25 Hz` Talker tokens via `repeats = 2` into `50 Hz` Mel frames, so 48 frames equal exactly `960 ms` of buffering.

</details>
<details><summary>Key Step</summary>

`Code2Wav` gives $480 \times 4 = 1{,}920$ and `Mimi` gives $2\times 8\times 6\times 5\times 4 = 1{,}920$; multiplying by `12.5 Hz` yields `24 kHz` for both.

</details>
<details><summary>Final Answer</summary>

`Qwen3-TTS-12Hz`: **`97.0 ms`** (`93 + 4`; 1.7B is `101 ms`); `CosyVoice 2`: **`150.0 ms`** measured (`160.0 ms` 3-token algorithmic floor); `Mimi + Moshi`: **`160.0 ms`** algorithmic floor (~`200 ms` measured with compute); `Qwen2.5-Omni` sliding-window DiT: **`1,040.0 ms`**.

</details>

<details><summary>Extended Reading: Remaining 15 Tiered Experiments and Reference Answers (E03-01, 02, 04-07, 09, 10, 13-15, 17-20)</summary>

<a id="e03-01"></a>

#### E03-01: Multi-Resolution STFT Sensitivity to Phase Shifts vs. Envelope Distortion

**Problem**: Generate a `2,048`-sample `16 kHz` two-harmonic wave $0.6\sin(2\pi\cdot 220 t) + 0.3\sin(2\pi\cdot 880 t)$ and compare Eq. (3-1)–(3-2) losses across `(256/512/1024)` scales for identical inputs, pure phase shifts (`+0.8, -1.1 rad`), and high-frequency envelope distortion (`0.12`, `1200 Hz`).

<details><summary>Hint</summary>

Spectral convergence nearly vanishes under pure phase shifts, whereas log-magnitude retains a small finite-window floor.

</details>
<details><summary>Final Answer</summary>

Identical signal gives `0.0`; pure phase shift gives spectral convergence `0.0021` (total `0.3490`); envelope distortion raises spectral convergence to `0.4814` (total `1.3313`).

</details>

<a id="e03-02"></a>

#### E03-02: Hand Verification of GAN Hinge Objectives and Normalized Feature Matching

**Problem**: Given real scores `[1.2, 0.8, 0.5, 1.5]`, weak fake scores `[-0.9, -0.4, -1.3, -0.2]`, strong fake scores `[0.8, 0.9, 1.1, 0.7]`, layer-1 real/fake features $\begin{bmatrix}1.0 & -2.0\\ 0.5 & 1.5\end{bmatrix}$ vs. $\begin{bmatrix}0.9 & -1.8\\ 0.6 & 1.4\end{bmatrix}$, and layer-2 real/fake $[0.8, 0.2]$ vs. $[0.7, 0.3]$, evaluate Eqs. (3-3)–(3-4) by hand.

<details><summary>Hint</summary>

Normalize the $L_1$ difference per layer before averaging across layers.

</details>
<details><summary>Final Answer</summary>

Discriminator Hinge is `0.55` (real `0.175` + fake `0.375`); generator `codec_hinge` drops from `1.70` to `0.15`; normalized feature matching equals `(0.10 + 0.20)/2 = 0.15`.

</details>

<a id="e03-04"></a>

#### E03-04: Codebook Collapse and Recovery via EMA + Dead-Code Expiry Resets

**Problem**: With $V = 32, D = 4$, 160 zero-mean Gaussian frames (std `0.5`), and 28 codewords shifted by `+6.0`, compare naive lookup against 4 rounds of EMA dead-code resets ($\gamma = 0.8, N_{\mathrm{dead}} = 1.5$) using Eqs. (3-6)–(3-7).

<details><summary>Final Answer</summary>

Initially only `4/32` codes fire (utilization `0.125`, perplexity `3.595`); after 4 rounds totaling 33 resets, utilization reaches `1.0` and perplexity rises to `29.021`.

</details>

<a id="e03-05"></a>

#### E03-05: Global Coupled Update of SimVQ Linear Reparameterization

**Problem**: Freeze $\mathbf{C} \in \mathbb{R}^{16 \times 4}$, initialize $\mathbf{W} = \mathbf{I}_4$, and run one gradient step (lr `0.5`) via Eq. (3-8) when a single frame hits codeword 0 only. Compare how many effective codewords move under direct VQ vs. SimVQ.

<details><summary>Final Answer</summary>

Direct VQ moves only `1` codeword; SimVQ moves all `16/16` effective codewords through Gram coupling $\mathbf{C}\mathbf{C}^\top$.

</details>

<a id="e03-06"></a>

#### E03-06: Rotation Trick Orthogonality and Backward Gradient Rotation Check

**Problem**: Using Eqs. (3-9)–(3-10) with $\mathbf{z}_e = [2.0, 0, 0]^\top$, $\mathbf{z}_q = [0, 1.5, 0]^\top$, and $\mathbf{g} = [1.0, 0, 0]^\top$, compute $\lambda_0$, orthogonality and forward errors, and the rotated backward gradient.

<details><summary>Final Answer</summary>

$\lambda_0 = 0.75$; both orthogonality and forward reconstruction match to machine precision; backward gradient is $\lambda_0\mathbf{R}_0^\top\mathbf{g} = [0.0, -0.75, 0.0]^\top$.

</details>

<a id="e03-07"></a>

#### E03-07: Unit-Sphere Identity and Scale Invariance in DAC Factorized L2-Normalized VQ

**Problem**: Project 24 frames of 16D latents down to 8D and apply Eq. (3-13) over 32 codewords. Verify the unit-sphere squared-distance identity error and index invariance after scaling inputs by $5\times$.

<details><summary>Final Answer</summary>

Identity holds to machine precision; all 24 frame indices remain `100%` identical after $5\times$ scaling.

</details>

<a id="e03-09"></a>

#### E03-09: Unified Check of Lookup-Free Quantizers (FSQ, LFQ, and BSQ Error Bound)

**Problem**: Verify Eqs. (3-15)–(3-17): (1) `[3]^8` and `[4]^8` vocabulary sizes and NeuCodec `50 Hz` bitrate; (2) mixed-radix round-trip error; (3) measured max error vs. theoretical ceiling $2(1-1/\sqrt{13})$ for 13D BSQ; (4) uniform vs. collapsed entropy loss for 6D LFQ.

<details><summary>Final Answer</summary>

Vocabularies are `6,561` and `65,536`, NeuCodec bitrate is `800.0 bps`, and round-trip error is `0.0`. For 13D BSQ, ceiling is `1.4453` and measured max error is `0.665195`. For 6D LFQ, uniform loss `-3.6183` sits far below collapsed input (~`0`).

</details>

<a id="e03-10"></a>

#### E03-10: Mimi Pre-Attention 10-Layer Receptive Field, Parallel Split-RVQ, and WavLM Cosine Distillation

**Problem**: Compute Mimi's pre-attention 10-layer causal SEANet stride and receptive field via Eq. (3-18) (contrasting simplified 5-layer and EnCodec 10-layer stacks), then verify parallel Split-RVQ MSE and WavLM cosine loss on 64 frames of 8D latents via Eqs. (3-19)–(3-20).

<details><summary>Final Answer</summary>

Mimi pre-attention stride is `960` (`25 Hz`), receptive field is `4,280` samples (`178.33 ms`), and total stride is `1,920` (`12.5 Hz`). Simplified 5-layer yields `1,920 / 4,944` samples, and EnCodec 10-layer yields `320 / 1,438` samples. Split-RVQ MSE is `0.196548` and cosine distillation loss is `0.208828`.

</details>

<a id="e03-13"></a>

#### E03-13: Transposed-Convolution Checkerboard Aliasing and BigVGAN Snake Monotonicity

**Problem** (hand math + zero-GPU check): Compare interior overlap counts for $K=5$ vs. $K=4$ at $N_{\mathrm{in}}=8, S=2$ via Eq. (3-27), and check monotonicity of $\alpha=2.0$ Snake activation on a 9-point grid over `[-2, 2]` via Eq. (3-28).

<details><summary>Final Answer</summary>

At $K=5, S=2$, interior overlap alternates in `[2.0, 3.0]`, whereas $K=4, S=2$ stays constant at `[2.0, 2.0]`. Snake satisfies $f_2(0)=0.0$ with strictly positive forward differences.

</details>

<a id="e03-14"></a>

#### E03-14: Two-Layer Dilated Causal Conv1D Ring-Cache Equivalence and Streaming iSTFT Tail Length

**Problem** (hand math + zero-GPU check): Pass 40 frames of 3-channel input through two causal layers $(K_1=3, d_1=1)$ and $(K_2=3, d_2=2)$, compute ring-cache lengths via Eq. (3-30), compare irregular-chunk `[1,3,5,7,11,13]` streaming against offline output, and find the minimum iSTFT tail length for $N_{\mathrm{fft}}=1024, H=256$ via Eq. (3-29).

<details><summary>Final Answer</summary>

Cache sizes are `2` and `4` frames, irregular-chunk streaming matches offline to machine precision, and streaming iSTFT minimum tail length is `768` samples (`48 ms`).

</details>

<a id="e03-15"></a>

#### E03-15: Hard Chunk Cut vs. Complementary Hann OLA Click Suppression

**Problem** (zero-GPU experiment): Concatenate four `40 ms` chunks of a `240 Hz` sine wave at `16 kHz` (odd chunks phase-shifted by `0.75 rad`) using a 128-sample (`8 ms`) complementary Hann OLA via Eq. (3-31), and compare max boundary differences.

<details><summary>Final Answer</summary>

Window sum error is `0.0`; hard-cut max boundary diff `0.3435` drops under OLA to `0.0677` (`5.08×` click suppression).

</details>

<a id="e03-17"></a>

#### E03-17: Out-of-Domain Artifact Probe — Speech Codebook SNR Drop on Music and Fricatives

**Problem** (zero-GPU experiment): Fit a 16-codeword codebook on speech dominated by its first 4 low-frequency dimensions, then compare quantization SNR against high-frequency out-of-domain music/fricative inputs via Eq. (3-33).

<details><summary>Final Answer</summary>

In-domain speech achieves `3.411 dB` while out-of-domain drops to `0.372 dB`, a net loss of `3.04 dB`.

</details>

<a id="e03-18"></a>

#### E03-18: Full-Chapter End-to-End Verification

**Problem** (zero-GPU capstone): Run `chapter03_experiments --exercise E03-18` to verify Split-RVQ MSE, active codewords in 6D `[4]^6` FSQ, causal ring-cache error, complementary OLA click ratio, and `12.5 Hz` first-packet latency in one pass.

<details><summary>Final Answer</summary>

Split-RVQ MSE is `0.196548`; 64 frames naturally activate `63` distinct FSQ codewords; causal streaming matches offline to machine precision; OLA lowers click ratio from `7.281` to `1.469`; first-packet latency locks at `97.0 ms`.

</details>

<a id="e03-19"></a>

#### E03-19: Orthogonal Polynomial Signatures of Mandarin Four Tones and Cross-Speaker Semitone Invariance

**Problem**: Synthesize 40-frame Mandarin four-tone contours via Eq. (3-22) and compare orthogonal moment signatures, Tone 1 absolute frequencies, and semitone re-projection error between male ($f_{\mathrm{ref}}=130\ \mathrm{Hz}$) and female ($230\ \mathrm{Hz}$) voices.

<details><summary>Final Answer</summary>

Tone 1 $c_0 = +7.0000\ \mathrm{st}$, Tone 2 $c_1 = +5.5953\ \mathrm{st}$, Tone 3 $c_2 = +16.0000\ \mathrm{st}$, Tone 4 $c_1 = -10.0132\ \mathrm{st}$. Tone 1 absolute pitch is `194.78 Hz` (male) vs. `344.61 Hz` (female), with cross-speaker semitone error `3.55 × 10⁻¹⁵ st`.

</details>

<a id="e03-20"></a>

#### E03-20: Ultra-Low-Bitrate Tone Collapse vs. ToneUnit FSQ and Residual Pitch Codebook Recovery

**Problem**: Across 120 four-tone samples with formant interference, compare 4-cluster coarse semantic K-means ($w_{f_0}=0.05$), `ToneUnit` $5\times 5\times 5$ FSQ, and an added 16-codeword residual pitch VQ on RMSE and accuracy via Eqs. (3-23)–(3-24).

<details><summary>Final Answer</summary>

Coarse single-table semantic VQ keeps just `2.40%` pitch variance, giving RMSE `3.5378 st` (`353.8¢`) and `23.33%` accuracy. Both `ToneUnit` FSQ and residual pitch VQ restore `100.0%` accuracy, cutting RMSE to `1.4773 st` (`147.7¢`) and `0.4768 st` (`47.7¢`).

</details>

</details>

---

<a id="cap-03"></a>

## System Design Capstone (CAP-03)

> **Back to Core Theory**: Review [Chapter 3 §3.3 Semantic-Acoustic Decoupling](../chapters_en/03_neural-codecs-tokenizers.md#sec-3-3) and [§3.5 Streaming Vocoders](../chapters_en/03_neural-codecs-tokenizers.md#sec-3-5) before completing the architecture trade-offs and sizing budget.

> **Scope Note**: This standalone `[T5]` system design capstone sits outside the CLI exercise IDs `E03-01`–`E03-20`. After finishing the five core drills above, spend 30–45 minutes sketching the block diagram, computing all three budgets, and walking through both fault injections on your own before expanding the 100-point rubric below.

### Scenario & Design Task: End-to-End 12.5 Hz Streaming Codec & Causal Vocoder Architecture

Suppose you are designing the audio tokenization and streaming synthesis stack for a live Mandarin-and-multilingual voice assistant. The microphone streams `24 kHz` mono 16-bit PCM into a 7B–8B GQA-4 omni backbone (32 layers, $H_{\mathrm{kv}} = 8$, $d_h = 128$, BF16). Your hard service targets are: **encoder single-step accumulation `<= 80 ms`, vocoder first-packet latency `<= 100 ms`, backbone audio KV cache near `1 GiB` for a 10-minute call, and zero Mandarin four-tone collapse**. Deliver a complete design package in four parts:

1. **Draw the end-to-end system block diagram**: Trace the full chain from `24 kHz` input waveform → causal encoder (`SEANet` / strided CNN + causal sliding-window Transformer) → parallel semantic-acoustic decoupled quantizer (compare Mimi Split-RVQ vs. Voxtral hybrid VQ+FSQ and add a Mandarin tonal protection branch) → `N9` axis-order bridge `(B, Q, T) ↔ (B, T, Q)` → single-step causal vocoder (`Code2Wav` or ring-buffered decoder) → `24 kHz` output waveform. Label every stage's tensor shape and frame rate, plus three distinct arrow styles: main data flow, training-only teacher distillation control (marking the deployment strip boundary), and the red gradient-isolation line.
2. **Compute all three hard engineering ledgers (bitrate, latency, and VRAM)**:
   - **Bitrate ledger**: Using decimal bitrate (`1 kbps = 1,000 bps`), compute `12.5 Hz` bitrates and compression ratios against `24 kHz × 16-bit` PCM (`384 kbps`) for 8-level ($V = 2{,}048$) and 16-level configurations, and compare against Voxtral's hybrid semantic share (`1×8,192` semantic VQ + `36×21` acoustic FSQ).
   - **Latency ledger**: Break down strict causal encoder frame accumulation (`0 ms` lookahead) alongside first-packet decode latency across `Qwen3-TTS-12Hz / Code2Wav`, `Mimi + Moshi`, and `Qwen2.5-Omni` sliding-window DiT, explaining why live dialogue holds at `12.5 Hz` rather than pushing blindly to `3.125 Hz`.
   - **VRAM ledger**: Using `128 KiB/token`, compare 10-minute (`600 s`) backbone KV memory between step-parallel `12.5 Hz` (`7,500` steps) and flattened 8-codebook sequences (`60,000` steps), and estimate per-layer causal decoder ring-buffer frames via $C_l = (K_l - 1) d_l$.
3. **Fault Injection A (Silent `N9` Axis Transpose on Square Tensors)**: Streaming inference batches `8` frames at a time into an `8`-codebook decoder, forming a square `(1, 8, 8)` tensor. The upstream LLM outputs time-first `(B, T, Q)` while the downstream codec expects codebook-first `(B, Q, T)`. Execution finishes with zero exceptions yet emits harsh unintelligible noise. Diagnose the root cause, explain why plain shape assertions miss it, and specify an explicit `src_layout` contract fix (see [`HB-01 §2.3`](../codes/chapters/ch00/research_en/01_codecs_and_tokenizers.md#sec-2-3) and [`HB-01 §3`](../codes/chapters/ch00/research_en/01_codecs_and_tokenizers.md#sec-3)).
4. **Fault Injection B (Non-Causal Hard-Cut Clicks & Non-Multiple Chunking)**: A team deploys an offline vocoder with zero-padded hard chunks of `2,000` samples (not an integer multiple of stride `1,920`), producing periodic *"tick, tick"* pops and rhythm jitter. Separate both root causes, then quantitatively compare switching to a strict causal ring buffer versus retaining offline weights with complementary Hann OLA (including overlap fraction $\rho$, redundant compute overhead $\Omega(\rho) = \rho / (1 - \rho)$, and out-of-phase midpoint dip risk).

<details><summary>Reference Design Key Points & 100-Point Self-Assessment Rubric (complete independently before expanding)</summary>

#### 100-Point Self-Assessment Rubric (5 criteria; >= 80 points recommended to pass)

| Evaluation Criterion | Max Points | Full-Credit Standard (all items required) | Common Deductions |
|---|---:|---|---|
| **1. End-to-End Block Diagram & Three Arrow Classes** | 25 | Complete `24 kHz → 12.5 Hz (S=1920)` causal encoder, parallel decoupled quantizer, `N9` axis bridge, and single-step causal vocoder; accurate `(B, 1, 1920)`, `(B, 12.5T, 512)`, `(B, T, Q)` shapes plus main data, distillation control, and gradient-isolation lines | Missing WavLM teacher strip boundary (-6); missing causal left-padding or `1,920` stride (-5) |
| **2. Semantic-Acoustic Decoupling & Tonal Fidelity** | 20 | Explains why serial RVQ fails (acoustic residual leaks into semantic layer), specifies parallel Split-RVQ or VQ+FSQ, and adds $f_0$ / tone CTC or ToneUnit protection against Mandarin four-tone flattening | Uses serial CB0 distillation without gradient isolation (-8); omits tonal $f_0$ collapse remedy (-6) |
| **3. Bitrate, Latency & VRAM Ledgers** | 20 | Exact numbers: `8-cb = 1.10 kbps` (`349×`), `16-cb = 2.20 kbps` (`175×`), Voxtral `2.14 kbps` (`7.6%` semantic); `Code2Wav 97 ms` vs. `Mimi+Moshi 200 ms` vs. `DiT 1,040 ms`; 10-min step-parallel `937.5 MiB` vs. flattened `7.32 GiB` (`8×`) | Binary `1,024` used for bitrate or decimal `MB/GB` for VRAM (-5); confuses physical encode wait with LM TTFP (-5) |
| **4. Dual Fault-Injection Diagnosis & Closure** | 20 | **Fault A**: identifies `T == Q == 8` defeating shape checks, enforces explicit `src_layout` enum plus non-square `(1, 11, 8)` regression test; **Fault B**: identifies non-multiple `2,000` padding drift plus non-causal boundary phase cliff, computes `+100%` compute tax at `50%` OLA and phase-inversion dip, prefers causal ring cache $C_l = (K_l - 1) d_l$ | Fault A writes only "add transpose" without explaining square-tensor silent failure (-5); Fault B omits OLA compute formula $\rho/(1-\rho)$ (-5) |
| **5. Failure Boundaries & Architecture Trade-Offs** | 15 | States why production uses asymmetric "continuous input + discrete output", `<1 kbps` breathiness/tone floor, and why offline token-count cropping breaks `6.25 Hz` while live clock locks at `12.5 Hz` (cross-checked via [`HB-01 §3`](../codes/chapters/ch00/research_en/01_codecs_and_tokenizers.md#sec-3) and [`ecosystem.html`](../site_en/ecosystem.html#tab-sota)) | Confuses offline `2606.16969` crop artifact with live physical clock delay (-5); omits OOD music/fricative degradation (-5) |

</details>

---

> **If You Remember Only 3 Things & Next Chapter Navigation**
>
> 1. **Three Guardrails for Discrete Quantization**: Use the Straight-Through Estimator (STE) with symmetric pull-together losses (Eq. `3-5`) to preserve gradients; eliminate codebook collapse via EMA restarts, SimVQ, or lookup-free FSQ grids (Eq. `3-15`); add dedicated $f_0$ supervision for tonal languages like Mandarin to prevent four-tone flattening (Eq. `3-22`).
> 2. **Parallel Semantic-Acoustic Decoupling & Frame-Rate Boundaries**: Mimi parallel Split-RVQ (Eq. `3-19`) and Voxtral hybrid VQ+FSQ (Eq. `3-14`) stop semantic and acoustic gradients from fighting; offline codecs can push past `6.25 Hz` down to `1.6–3.1 Hz`, whereas real-time full-duplex stays anchored at `12.5 Hz` (`80 ms`) due to physical frame-accumulation budgets.
> 3. **Click-Free Vocoders & Sub-100 ms First Packets**: Enforce $S \mid K$ in transposed convolutions to eliminate checkerboard artifacts (Eq. `3-27`); strict causal ring buffers (Eq. `3-30`) paired with 16-codebook direct `Code2Wav` pull first-packet latency down to `97 ms`, while non-causal chunked decoding requires complementary Hann OLA (Eq. `3-31`) to remove seam clicks.
>
> **Next Chapter Navigation (Why Chapter 4 Returns to Chapter 2 While Chapters 5–6 Rely on Chapter 3)**: Next, move to **[Chapter 4: ASR, Post-ASR Text Layer, Simultaneous Translation & Speaker Intelligence](../chapters_en/04_asr-translation-speaker.md)**—because transcription only listens and never resynthesizes audio, production ASR loops back to Chapter 2's quantization-free continuous Mel and SSL front-ends. Once models must speak aloud in **[Chapter 5: Text-to-Speech, Zero-Shot Cloning, Flow Matching & Conversational Synthesis](../chapters_en/05_tts-speech-generation.md)** and **[Chapter 6: Multi-Stream Autoregressive & Unified Omni-Modal Backbone Architectures](../chapters_en/06_multistream-omni-architectures.md)**, this chapter's discrete codebooks and causal vocoders take center stage.

---
