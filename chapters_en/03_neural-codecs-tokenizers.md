# Chapter 3 · Neural Audio Codecs, Discrete Tokenizers, and Streaming Vocoders

🌐 [简体中文](../chapters/03_neural-codecs-tokenizers.md) ｜ **English**

> **Estimated Reading Time**: About **40–50 minutes** for a full read from scratch, or **18 minutes** via the fast-track delta below if you already know Transformers.
>
> **Skip-to-Audio-Delta for Text-LLM Engineers**: If you already work with text tokenizers and autoregressive decoding, three ideas separate audio tokenization from BPE. First, **audio has no lossless dictionary** (§3.1–§3.2): nearest-neighbor lookup has zero derivative, requiring straight-through gradients, multi-stage RVQ, or dead-code-free FSQ grids. Second, **semantics, acoustics, and lexical tones must not collide** (§3.3): coarse semantic clustering flattens Mandarin four-tone pitch contours, while parallel Split-RVQ and hybrid VQ+FSQ decouple them cleanly. Third, **production omni models converged on asymmetric "continuous input + discrete output"** (§3.3.2 decision card), paired with causal ring buffers that break the `100 ms` first-packet barrier (§3.5).
>
> **Prerequisites & Hands-On Entry**: Continuing from [Chapter 2](02_acoustic-frontends-ssl.md), this chapter ships with two 10-second audible micro-toys—`.venv/bin/python scripts/omni_lab.py toy 02` (RVQ `Q=1` metallic buzz and `160 ms` hard-cut clicks) and `omni_lab.py toy 03` (Mandarin four-tone $f_0$ collapse)—powered by Audio Pack v2 [`hero_en_cafe_clean_3200ms.wav`](../assets/audio/v2/hero/hero_en_cafe_clean_3200ms.wav) and real tonal anchors. Explore [Lab 1](../assets/readme/lab/lab01_mel_rvq_codec.html?lang=en) and [HB-01 §1](../codes/chapters/ch00/research_en/01_codecs_and_tokenizers.md#sec-1) alongside the text. Multi-codebook autoregressive layouts live in [Chapter 6](06_multistream-omni-architectures.md), and tokenizer-free continuous backbones live in [Chapter 17](17_continuous-and-diffusion-audio-lm.md).

A continuous waveform sampled at `24,000` points per second cannot let a discrete vocabulary listen and speak directly. A **Neural Audio Codec** builds the bidirectional compression bridge. Its encoder downsamples a `2.0 s · 24 kHz` mono clip `(1, 48000)` causally by `1,920×` into `25` continuous latent frames `(1, 25, 512)` (`80 ms` each) and quantizes them into an integer matrix `(1, 25, Q)`. Its decoder or vocoder then restores crisp `(1, 48000)` audio in tens of milliseconds without clicks.

### Chapter Core Symbol Quick Reference

| Symbol | Meaning and Engineering Role | Typical Shape / Unit |
|---|---|---|
| $f_s,\; f_r,\; S$ | Waveform sample rate, discrete token frame rate, and total stride ($f_r = f_s / S$) | `Hz`, `Hz`, positive int |
| $Q,\; V_q,\; R$ | Codebook depth, vocabulary size at level $q$, and decimal bitrate ($1\ \mathrm{kbps} = 1{,}000\ \mathrm{bps}$) | int, int, `bps / kbps` |
| $\mathbf{z}_{e,t},\; \mathbf{z}_{q,t},\; \mathbf{e}_{q,k}$ | Encoder latent at frame $t$, quantized vector, and codeword $k$ at level $q$ | $\mathbb{R}^{D}$ |
| $\operatorname{sg}[\cdot],\; \beta_{\mathrm{cmt}}$ | Stop-gradient operator (forward identity, backward zero) and commitment weight | operator, scalar (`0.25` typical) |
| $D_{\mathrm{fsq}},\; L_j,\; h_j,\; d_j$ | FSQ bottleneck dimension, axis-$j$ levels, half-span $(L_j-1)/2$, and grid index | positive int, int, half-int |
| $K_l,\; d_l,\; C_l,\; B_{\mathrm{blk}},\; B_{\mathrm{la}}$ | Conv kernel width, dilation, causal ring-buffer frames, block size, and lookahead | samples / frames |

---

<a name="sec-3-1"></a>

## 3.1 Reconstruction Losses & Quantization Gradients: Mapping Latents to Integers

Training "waveform $\to$ latents $\to$ integers $\to$ waveform" end-to-end requires clearing two hurdles. First, sample-wise squared error collapses under tiny phase shifts, so perceptual fidelity relies on multi-scale spectral magnitude losses and adversarial discriminators. Second, nearest-neighbor table lookup has zero derivative almost everywhere, requiring straight-through estimators and codebook constraints to keep gradients flowing.

<a name="sec-3-1-1"></a>

### 3.1.1 Multi-Resolution STFT Loss: Protecting Loud Fundamentals and Faint Fricatives

Shifting a sine wave by half a cycle flips its sign. Human ears barely register the change, yet time-domain squared error jumps to `4×` the original signal energy. Production codecs instead compute a **Multi-Resolution STFT (MR-STFT) loss** across $M$ window lengths spanning short windows (transients) and long windows (harmonics). Each scale pairs **linear spectral convergence** with **log-magnitude $L_1$**: the linear term anchors high-energy fundamentals, while the log term magnifies relative loss in quiet high-frequency fricatives.

Check this on two frequency bins with true magnitudes `[10, 2]` (loud fundamental plus quiet fricative) reconstructed as `[10, 1]` (half the fricative lost). Linear spectral convergence barely moves at `1 / 10.2 ≈ 0.10`. Log-magnitude error jumps on the faint bin by $|\ln 2 - \ln 1| = \ln 2 \approx \mathbf{0.69}$, pushing the two-bin average to **`0.35`** and putting fricative erosion squarely under the spotlight. Audition dense high-frequency sibilants directly in Audio Pack v2 [`broadcast_sibilant_en.wav`](../assets/audio/v2/scenes/broadcast_sibilant_en.wav).

$$
\begin{aligned}
\mathcal{L}_{\mathrm{sc}}^{(m)} &= \frac{\|\mathbf{S}_m - \hat{\mathbf{S}}_m\|_{F}}{\|\mathbf{S}_m\|_{F} + \varepsilon}, \\
\mathcal{L}_{\mathrm{mag}}^{(m)} &= \frac{1}{N_m}\left\|\ln(\mathbf{S}_m + \varepsilon) - \ln(\hat{\mathbf{S}}_m + \varepsilon)\right\|_{1}
\end{aligned} \tag{3-1}
$$

Here $\mathbf{S}_m$ and $\hat{\mathbf{S}}_m$ are the true and reconstructed magnitude spectrograms at scale $m$, $\|\cdot\|_F$ is the Frobenius norm (root sum of squared cell differences), $N_m$ is the total bin count, and $\varepsilon = 10^{-7}$ guards against division by zero and log underflow. Averaging across $M$ scales produces $\mathcal{L}_{\mathrm{MR\text{-}STFT}}$ (Eq. 3-2 below). On `E03-01`, pure phase shift keeps spectral convergence at `0.002`, whereas high-frequency envelope distortion pushes it to `0.48`.

<a name="sec-3-1-2"></a>

### 3.1.2 Adversarial Discriminators & Gradient Balancing: Removing Metallic Buzz

Magnitude spectra discard inter-bin phase coupling, leaving a metallic buzz at `1–3 kbps`. Modern codecs pair three complementary discriminator families. **Multi-Period Discriminators (MPD)** fold 1D waveforms by prime periods $p \in \{2,3,5,7,11\}$ into 2D grids so periodic harmonics align as vertical stripes. **Multi-Scale Discriminators (MSD)** audit macroscopic envelopes on downsampled waveforms, and **Multi-Scale Complex STFT Discriminators (MS-STFTD)** inspect real and imaginary STFT planes for phase consistency. During joint training, EnCodec rescales branch gradients via a moving-norm balancer; Mimi at `1.1 kbps` even drops pointwise reconstruction entirely and relies on clipped Hinge GAN, feature matching, and semantic distillation for sharper speech.

<details data-pdf-mode="open-compact"><summary>Derivation: Multi-Scale MR-STFT, Clipped Hinge GAN, and Normalized Feature Matching (Eqs. 3-2 to 3-4)</summary>

$$
\mathcal{L}_{\mathrm{MR\text{-}STFT}}(x, \hat{x}) = \frac{1}{M}\sum_{m=1}^{M}\left(\mathcal{L}_{\mathrm{sc}}^{(m)} + \mathcal{L}_{\mathrm{mag}}^{(m)}\right) \tag{3-2}
$$

Let $\{\mathcal{D}_{\phi, k}\}_{k=1}^{K_D}$ denote $K_D$ discriminators and $\hat{x} = \mathcal{G}_\theta(x)$ the decoded waveform. Clipped Hinge penalties saturate once real scores clear `+1` and fake scores drop below `-1`, while the codec generator term $\mathcal{L}_{\mathcal{G}}^{\mathrm{codec}}$ also stops pushing past `+1` to protect timbre:

$$
\begin{aligned}
\mathcal{L}_{\mathcal{D}}^{\mathrm{hinge}} &= \frac{1}{K_D}\sum_{k=1}^{K_D}\Big(\mathbb{E}_{x}[\max(0, 1 - \mathcal{D}_{\phi, k}(x))] \\
&\qquad + \mathbb{E}_{\hat{x}}[\max(0, 1 + \mathcal{D}_{\phi, k}(\hat{x}))]\Big), \\
\mathcal{L}_{\mathcal{G}}^{\mathrm{codec}} &= \frac{1}{K_D}\sum_{k=1}^{K_D}\mathbb{E}_{\hat{x}}[\max(0, 1 - \mathcal{D}_{\phi, k}(\hat{x}))], \\
\mathcal{L}_{\mathcal{G}}^{\mathrm{std}} &= -\frac{1}{K_D}\sum_{k=1}^{K_D}\mathbb{E}_{\hat{x}}[\mathcal{D}_{\phi, k}(\hat{x})]
\end{aligned} \tag{3-3}
$$

Normalized feature matching aligns intermediate activations across all $L_k$ layers of each discriminator (`E03-02` verification values: `0.55 / 0.15 / 0.15`):

$$
\mathcal{L}_{\mathrm{FM}}(\mathcal{G}_\theta) = \frac{1}{K_D}\sum_{k=1}^{K_D}\frac{1}{L_k}\sum_{l=1}^{L_k} \frac{\|\mathcal{D}_{\phi, k}^{(l)}(x) - \mathcal{D}_{\phi, k}^{(l)}(\hat{x})\|_{1}}{\|\mathcal{D}_{\phi, k}^{(l)}(x)\|_{1} + \varepsilon} \tag{3-4}
$$

</details>

<a name="sec-3-1-3"></a>

### 3.1.3 Quantization Gradients: Nearest-Neighbor VQ, STE & Commitment Pull

To map a continuous frame vector $\mathbf{z}_{e,t} \in \mathbb{R}^D$ to an integer, nearest-neighbor **Vector Quantization (VQ)** picks the closest entry in a $V$-entry codebook $\mathbf{E}$: $k_t^* = \arg\min_{k \in \{1,\dots,V\}} \|\mathbf{z}_{e,t} - \mathbf{e}_k\|_2^2$ and $\mathbf{z}_{q,t} = \mathbf{e}_{k_t^*}$. Because lookup behaves like a flat staircase with zero local slope, backpropagation stalls. The **Straight-Through Estimator (STE)** uses stop-gradient $\operatorname{sg}[\cdot]$ to pass the exact codeword forward while copying gradients straight back:

$$
\mathbf{z}_{q,t}^{\mathrm{STE}} = \mathbf{z}_{e,t} + \operatorname{sg}[\mathbf{z}_{q,t} - \mathbf{z}_{e,t}], \qquad
\frac{\partial \mathcal{L}_{\mathrm{rec}}}{\partial \mathbf{z}_{e,t}} = \frac{\partial \mathcal{L}_{\mathrm{rec}}}{\partial \mathbf{z}_{q,t}}
$$

Here $\mathbf{z}_{e,t}$ and $\mathbf{z}_{q,t}$ denote the continuous encoder frame and quantized codeword, while $\operatorname{sg}[\cdot]$ blocks gradients on the residual jump. Plug in $\mathbf{z}_e = [3, 2]$ and nearest codeword $\mathbf{z}_q = [2, 2]$. Forward evaluation yields $\mathbf{z}_q^{\mathrm{STE}} = [3, 2] + ([2, 2] - [3, 2]) = \mathbf{[2, 2]}$. During backpropagation, $\operatorname{sg}[\cdot]$ contributes zero derivative, so downstream gradients flow directly to $\mathbf{z}_e$. This approximation stays accurate only when the commitment loss below keeps $\mathbf{z}_e$ close to $\mathbf{z}_q$.

![Figure 98: Forward discrete argmin breakpoint vs. backward STE bridge, Rotation Trick, and SimVQ gradient flow](../figures_en/fig98_concept_vq_ste_gradient.png)

*Figure 98 shows the `argmin` discontinuity in the center, the STE bypass across the top (forward cancellation delivers $\mathbf{z}_q$, backward identity passes gradients), and three modern upgrades below: EMA dead-code revival, angle-preserving Rotation Trick, and SimVQ / FSQ.*

Because STE bypasses the codebook itself, standard **VQ-VAE** (`arXiv:1711.00937`) pairs two symmetric pull losses. **Codebook loss $\mathcal{L}_{\mathrm{cb}}$** freezes the encoder and pulls selected codewords toward $\mathbf{z}_e$. **Commitment loss $\mathcal{L}_{\mathrm{cmt}}$** freezes the codewords and gently tethers the encoder with weight $\beta_{\mathrm{cmt}} = 0.25$ so latent norms do not drift away:

$$
\begin{aligned}
\mathcal{L} &= \mathcal{L}_{\mathrm{rec}} + \mathcal{L}_{\mathrm{cb}} + \mathcal{L}_{\mathrm{cmt}}, \\
\mathcal{L}_{\mathrm{cb}} &= \frac{1}{TD}\sum_{t=1}^{T}\|\operatorname{sg}[\mathbf{z}_{e,t}] - \mathbf{e}_{k_t^*}\|_2^2, \\
\mathcal{L}_{\mathrm{cmt}} &= \frac{\beta_{\mathrm{cmt}}}{TD}\sum_{t=1}^{T}\|\mathbf{z}_{e,t} - \operatorname{sg}[\mathbf{e}_{k_t^*}]\|_2^2, \\
\frac{\partial \mathcal{L}}{\partial \mathbf{z}_{e,t}} &= \frac{\partial \mathcal{L}_{\mathrm{rec}}}{\partial \mathbf{z}_{q,t}} + \frac{2\beta_{\mathrm{cmt}}}{TD}(\mathbf{z}_{e,t} - \mathbf{e}_{k_t^*}), \\
\frac{\partial \mathcal{L}_{\mathrm{cb}}}{\partial \mathbf{e}_k} &= -\frac{2}{TD}\sum_{t:\, k_t^* = k}(\mathbf{z}_{e,t} - \mathbf{e}_k)
\end{aligned} \tag{3-5}
$$

Here $T$ and $D$ are batch frames and latent dimension, and $\beta_{\mathrm{cmt}}$ defaults to `0.25`. Look closely at the last line's summation condition $t:\, k_t^* = k$: **whenever a codeword receives zero assignments in a batch, its sum is empty, its gradient is exact `0`, and it freezes permanently as a dead code**. On 1 frame in 2D with $\mathbf{z}_e = [3, 2]$, $\mathbf{e}_1 = [2, 2]$ (squared distance `1`), $TD = 2$, and $\beta_{\mathrm{cmt}} = 0.25$, we get $\mathcal{L}_{\mathrm{cb}} = \mathbf{0.5}$, $\mathcal{L}_{\mathrm{cmt}} = \mathbf{0.125}$, commitment gradient $\mathbf{0.25}$, and zero gradient on all unpicked entries (`E03-03`).

**Table 3-0. Four Engineering Families for Discrete Vector Quantization**

| Quantization Family | Codebook Parameters & Gradient Path | Large-Vocab Utilization ($V \ge 4096$) | Sweet Spot & Failure Boundary |
|---|---|---|---|
| **VQ + EMA Revival** | Explicit table + STE + stale-code reset | Medium (depends on reset threshold & $\ell_2$ norm) | Mid-sized multi-level RVQ (EnCodec / DAC); collapses without resets |
| **SimVQ (Frozen Basis)** | Frozen random basis $\mathbf{C}$ + shared $\mathbf{W}$ | High (near `100%`, all codes move jointly) | Giant single codebooks ($V \ge 8192$); guard against rank collapse in $\mathbf{W}$ |
| **FSQ / BSQ (Codebook-Free)** | Zero codebook weights; bounded rounding + STE | Very high (symmetric lattice, zero dead codes) | Collapse-free low-VRAM streams (X-Codec 2.0 / Voxtral / NanoCodec) |
| **Rotation Trick** | Angle-preserving matrix $\lambda \mathbf{R}^\top$ gradient | High (retains encoder-codeword angle info) | Shallow fine-tuning; needs guard for zero or antipodal vectors |

<details data-pdf-mode="open-compact"><summary>Derivation: Utilization Diagnostics, EMA Revival, SimVQ Coupling & Rotation Trick (Eqs. 3-6 to 3-10)</summary>

**1. Active Utilization & Effective Perplexity (`E03-04`)**:

$$
\begin{aligned}
U &= \frac{1}{V}\sum_{k=1}^{V}\mathbb{I}(p_k > 0), \\
H &= -\sum_{k:\, p_k > 0} p_k \ln p_k, \qquad \mathrm{PPL} = \exp(H) \in [1, V]
\end{aligned} \tag{3-6}
$$

**2. EMA Update & Stale-Code Expiration (`E03-04`)**: Any codeword whose moving count drops below $N_{\mathrm{dead}}$ is re-seeded from an active encoder vector (resetting $N_k$ and $\mathbf{m}_k$ simultaneously):

$$
\begin{aligned}
N_k^{(t)} &= \gamma N_k^{(t-1)} + (1 - \gamma)\, n_k^{(t)}, \\
\mathbf{m}_k^{(t)} &= \gamma \mathbf{m}_k^{(t-1)} + (1 - \gamma)\sum_{i:\, k_i^* = k} \mathbf{z}_{e,i}, \\
\tilde{N}_k^{(t)} &= \frac{N_k^{(t)} + \varepsilon}{N_{\mathrm{tot}}^{(t)} + V\varepsilon}\, N_{\mathrm{tot}}^{(t)}, \qquad \mathbf{e}_k^{(t)} = \frac{\mathbf{m}_k^{(t)}}{\max(\tilde{N}_k^{(t)}, \varepsilon)}, \\
N_k^{(t)} &< N_{\mathrm{dead}} \implies \mathbf{e}_k^{(t)} \leftarrow \mathbf{z}_{e, r_k}
\end{aligned} \tag{3-7}
$$

**3. SimVQ Linear Reparameterization (`arXiv:2411.02038`, `E03-05`)**: Freezing $\mathbf{C}$ and optimizing only shared $\mathbf{W}$ couples every codeword through the Gram matrix $\mathbf{C}\mathbf{C}^\top$:

$$
\begin{aligned}
\mathbf{C}_{\mathrm{eff}} &= \mathbf{C}\mathbf{W}, \qquad \frac{\partial \mathcal{L}}{\partial \mathbf{W}} = \mathbf{C}^\top \mathbf{G}_{\mathrm{eff}}, \\
\Delta \mathbf{C}_{\mathrm{eff}} &= -\eta\left(\mathbf{C}\mathbf{C}^\top\right)\mathbf{G}_{\mathrm{eff}}
\end{aligned} \tag{3-8}
$$

**4. Rotation Trick via Dual Householder Reflections (`arXiv:2410.06424`, `E03-06`)**: With unit vectors $\hat{\mathbf{z}}_e, \hat{\mathbf{z}}_q$ and bisector $\hat{\mathbf{r}} = (\hat{\mathbf{z}}_e + \hat{\mathbf{z}}_q)/\|\hat{\mathbf{z}}_e + \hat{\mathbf{z}}_q\|_2$ (using an orthogonal fallback $\hat{\mathbf{u}}$ on antipodal inputs):

$$
\begin{aligned}
\lambda &= \frac{\|\mathbf{z}_q\|_2}{\|\mathbf{z}_e\|_2}, \qquad \mathbf{R} = \mathbf{I} - 2\hat{\mathbf{r}}\hat{\mathbf{r}}^\top + 2\hat{\mathbf{z}}_q\hat{\mathbf{z}}_e^\top, \\
\mathbf{z}_q^{\mathrm{rot}} &= \operatorname{sg}[\lambda \mathbf{R}]\mathbf{z}_e, \qquad \frac{\partial \mathcal{L}}{\partial \mathbf{z}_e} = \lambda \mathbf{R}^\top \frac{\partial \mathcal{L}}{\partial \mathbf{z}_q}
\end{aligned} \tag{3-9}
$$

$$
\begin{aligned}
\mathbf{R}\hat{\mathbf{z}}_e &= \hat{\mathbf{z}}_e - 2(\hat{\mathbf{r}}^\top\hat{\mathbf{z}}_e)\hat{\mathbf{r}} + 2\hat{\mathbf{z}}_q(\hat{\mathbf{z}}_e^\top\hat{\mathbf{z}}_e) \\
&= \hat{\mathbf{z}}_e - (\hat{\mathbf{z}}_e + \hat{\mathbf{z}}_q) + 2\hat{\mathbf{z}}_q = \hat{\mathbf{z}}_q, \\
\mathbf{R}^\top \mathbf{R} &= \mathbf{I} + 2\hat{\mathbf{z}}_e\hat{\mathbf{z}}_q^\top + 2\hat{\mathbf{z}}_q\hat{\mathbf{z}}_e^\top + 4\hat{\mathbf{z}}_e\hat{\mathbf{z}}_e^\top \\
&\quad - 2(\hat{\mathbf{z}}_e + \hat{\mathbf{z}}_q)\hat{\mathbf{z}}_e^\top - 2\hat{\mathbf{z}}_e(\hat{\mathbf{z}}_e + \hat{\mathbf{z}}_q)^\top = \mathbf{I}
\end{aligned} \tag{3-10}
$$

</details>

---

<a name="sec-3-2"></a>

## 3.2 Quantization Architectures & Bitrate Math: RVQ, Non-Uniform Codebooks, FSQ & Hybrids

A single small codebook cannot capture 512-dimensional speech nuances, yet scaling one table to millions of rows bloats the LLM output head. Engineering practice splits into three complementary designs: **multi-stage residual relays (RVQ)**, **codebook-free scalar grids (FSQ / BSQ)**, and **hybrid semantic-VQ plus acoustic-FSQ (Voxtral Codec)**.

![Figure 3-SVG-1: Four generations of discrete audio quantization: single VQ, residual RVQ, implicit FSQ grid, and Voxtral hybrid](../figures_en/svg/svg_ch03_vq_rvq_fsq.svg)

*Figure 3-SVG-1 contrasts four discretization designs from left to right: VQ and RVQ fit learned centroids to data density, FSQ uses a fixed hypercube grid with zero dead codes, and Voxtral's hybrid combines 1 semantic VQ with multi-axis acoustic FSQ.*

![Figure 3-ARCH-1: Three generations of neural audio codec architectures (EnCodec / DAC / S3Tokenizer / X-Codec 2.0 / Voxtral Codec)](../figures_en/svg/svg_arch_ch03_codec_lineage_encodec_dac_s3.svg)

*Figure 3-ARCH-1 compares three codec generations side by side from a full data-flow view. Gen-1 acoustic RVQ (EnCodec and DAC at `50–86 Hz`, `8–9` stages) delivers high fidelity but complicates multi-stream modeling. Gen-2 single-stream FSQ adds ASR supervision in S3Tokenizer (`25/50 Hz`) and fuses WavLM into X-Codec 2.0's zero-dead-code `[4]^8` (`65,536`-entry) grid for plain text LLMs. Gen-3 dual-branch hybrids such as `12.5 Hz` Voxtral route `7.6%` semantic VQ to the backbone and offload 36D acoustic FSQ to a parallel head.*

<a name="sec-3-2-1"></a>

### 3.2.1 Uniform & Non-Uniform Bitrate Arithmetic and Founding Acoustic Pillars

Compare any two codecs on one unified ruler: **decimal bitrate** ($1\ \mathrm{kbps} = 1{,}000\ \mathrm{bps}$). Indexing a $V_q$-entry table costs $\log_2(V_q)$ bits (`10 bit` for `1,024` entries). Also watch tensor layout when wiring into an LLM: backbones expect time-first `(B, T, Q)`, whereas official EnCodec, DAC, and Mimi APIs often return codebook-first `(B, Q, T)`.

$$
\begin{aligned}
f_r &= \frac{f_s}{S}, \\
R_{\mathrm{RVQ}} &= f_r \sum_{q=1}^{Q} \log_2(V_q)\ \mathrm{bps}
\end{aligned} \tag{3-11}
$$

Here $f_s, S, f_r$ are sample rate, total stride, and frame rate, while $Q$ and $V_q$ are codebook count and level-$q$ vocabulary size (varying $V_q$ yields a **non-uniform codebook**). Take `MiMo-Audio-Tokenizer` (`arXiv:2512.23808`, `25 Hz`, `2×1024 + 18×128`): the top 2 semantic layers carry `10 bit` each while the remaining 18 acoustic layers carry `7 bit` each. Truncating to 12 layers gives `2×10 + 10×7 = 90 bit/frame`, or $25 \times 90 = \mathbf{2{,}250\ \mathrm{bps}}$ (`2.25 kbps`; `3.65 kbps` at all 20 layers), saving `25%–27%` over uniform `1024`-entry tables (`E03-11`).

Two founding acoustic codecs established the modern blueprint. **EnCodec** (`arXiv:2210.13438`) cemented the `SEANet + RVQ + Quantizer Dropout + multi-discriminator GAN` recipe, offering a strictly causal `24 kHz` mono variant (strides `[2,4,5,8] = 320`, `75 Hz`, `1.5–24 kbps`). **DAC** (`arXiv:2306.06546`) pushed codebook usage near `100%` via low-dimensional $\ell_2$ hypersphere projection and periodic Snake activations. Its `16 kHz` speech checkpoint (`50 Hz`, 12 levels) reaches `PESQ-WB 2.72` at `4.0 kbps` (8 levels) before falling to `1.13–1.25` at `1.0 kbps`, while its `44.1 kHz` (`7.75 kbps`) model remains a full-band music and SFX baseline.

<a name="sec-3-2-2"></a>

### 3.2.2 Residual Vector Quantization (RVQ) & Quantizer Dropout

**Residual Vector Quantization (RVQ)** approximates a vector digit by digit: level 1 captures the coarse envelope, passes the leftover residual to level 2, and sums all selected codewords at the end. Training applies **Quantizer Dropout**—keeping only the first $Q_{\mathrm{drop}}$ levels at random per example—so primary structure concentrates in the earliest levels and one checkpoint supports variable bitrates at inference:

$$
\begin{aligned}
\mathbf{r}_0 &= \mathbf{z}_e, \qquad \mathbf{q}_q = \mathcal{Q}_q(\mathbf{r}_{q-1}), \\
\mathbf{r}_q &= \mathbf{r}_{q-1} - \mathbf{q}_q, \\
\hat{\mathbf{z}}_{1:Q_{\mathrm{drop}}} &= \sum_{q=1}^{Q_{\mathrm{drop}}}\mathbf{q}_q, \\
\mathrm{SNR}_q &= 10\log_{10}\frac{\mathbb{E}[\|\mathbf{z}_e\|_2^2]}{\mathbb{E}[\|\mathbf{r}_q\|_2^2]}
\end{aligned} \tag{3-12}
$$

Here $\mathbf{r}_q$ is the residual after stage $q$, $\mathcal{Q}_q$ is the level-$q$ quantizer, and $\mathrm{SNR}_q$ tracks reconstruction fidelity (each `10×` drop in error power adds `+10 dB`). Trace a **2-stage RVQ integer relay** on a 2D vector $\mathbf{z}_e = [10, 6]$. Stage 1 picks nearest coarse centroid $\mathbf{q}_1 = [8, 8]$, leaving residual $\mathbf{r}_1 = [10, 6] - [8, 8] = \mathbf{[+2, -2]}$. Stage 2 ignores the raw input and quantizes only that leftover residual, hitting $\mathbf{q}_2 = [+2, -2]$ cleanly with zero error. At decode time, summing both stages recovers $\hat{\mathbf{z}} = [8, 8] + [+2, -2] = \mathbf{[10, 6]}$ exactly. Scalar intuition works the same way: approximating `100`, level 1 picks `90` (residual **`10`**, $\mathrm{SNR}_1 = \mathbf{20\ \mathrm{dB}}$) and level 2 picks `9` (sum `99`, residual **`1`**, jumping to **`40 dB`**; see `E03-08`).

![Figure 14: Geometric decay of RVQ residual energy and diminishing cumulative SNR gains across codebook depth](../figures_en/fig14_ch03_rvq_residual_decay.png)

*Figure 14 (`25 Hz` four-vowel Mel features) shows residual energy shrinking from `30%` down to `1.2%` on the left, while the first two stages deliver `51%` of total SNR gain on the right—confirming why elastic truncation always keeps the leading codebooks.*

> **Three-Step Check in Lab 1**: Expand `Lab 1` below (or open the [full-screen view](../assets/readme/lab/lab01_mel_rvq_codec.html?lang=en)). First drag `Q = 8 → 1` to hear fidelity drop alongside live SNR; next toggle the Mandarin four-tone `/ma/` counterexample to watch pitch flatten into two steps; finally switch to the `X-Codec 2.0 FSQ` preset to inspect dead-code-free grid error.

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab01_mel_rvq_codec.html?embed=1&lang=en" data-sim-title="Lab 1 Kernel Lab: RVQ / FSQ / Voxtral Hybrid Quantization & Measured Waveform SNR">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Lab 1 Kernel Lab — RVQ / FSQ / Voxtral Hybrid Quantization &amp; Measured Waveform SNR
      <span class="sim-embed-sub">Load on demand · Drag RVQ depth Q and switch Mimi, X-Codec 2.0 FSQ, Voxtral 12.5 Hz hybrid, MiMo non-uniform, and VibeVoice 7.5 Hz presets to compute live waveform SNR</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Expand Interactive Micro-Simulator</button>
      <a href="../assets/readme/lab/lab01_mel_rvq_codec.html?lang=en" target="_blank" rel="noopener">Open in new tab</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

<details data-pdf-mode="open-compact"><summary>Derivation: DAC Factorized L2 Unit-Hypersphere Identity (Eq. 3-13)</summary>

DAC projects latents into a compact $d_c = 8$ subspace and normalizes both latents and codewords onto the unit sphere $\mathbb{S}^{d_c-1}$, making Euclidean distance strictly equivalent to cosine distance and invariant to overall scale (`E03-07`):

$$
\begin{aligned}
\hat{\mathbf{u}}_t &= \frac{\mathbf{u}_t}{\|\mathbf{u}_t\|_2}, \qquad \hat{\mathbf{e}}_k = \frac{\mathbf{e}_k}{\|\mathbf{e}_k\|_2}, \\
\|\hat{\mathbf{u}}_t - \hat{\mathbf{e}}_k\|_2^2 &= 2 - 2\langle \hat{\mathbf{u}}_t, \hat{\mathbf{e}}_k \rangle
\end{aligned} \tag{3-13}
$$

</details>

<a name="sec-3-2-3"></a>

### 3.2.3 Single-Codebook Sub-Kilobit Codecs

To let standard text LLMs emit speech without multi-head modifications, single-codebook designs ($Q=1$) pair larger vocabularies with stronger decoders at sub-kilobit rates. **BigCodec** (`arXiv:2409.05377`, `80 Hz`, $V=8{,}192$, `1.04 kbps`) reaches `PESQ-WB 2.68` on LibriSpeech `test-clean`. **WavTokenizer** delivers natural single-stream speech at `0.48/0.90 kbps` (`40/75 Hz`), while **Kanade / MioCodec** (`arXiv:2602.00594`) pushes single-layer content-timbre decoupling down to **`171–341 bps`**. Earlier multi-group, spectral-domain, and transitional codec families are archived in [`ecosystem.html`](../site_en/ecosystem.html#tab-repos) and [HB-01 §4](../codes/chapters/ch00/research_en/01_codecs_and_tokenizers.md#sec-4).

<a name="sec-3-2-4"></a>

### 3.2.4 Codebook-Free Scalar Quantization (FSQ / BSQ) & Voxtral Hybrid VQ+FSQ

**Finite Scalar Quantization (FSQ, `arXiv:2309.15505`)** eliminates learnable lookup tables altogether. Project features into a low-dimensional bottleneck, bound each coordinate, and round it onto $L_j$ evenly spaced integers. The implicit vocabulary is the product $\prod L_j$, and with zero learnable codebook parameters, orphan dead codes disappear by construction.

**Voxtral Codec** (`arXiv:2603.25551`) combines both worlds at `12.5 Hz`: a **1-level learnable semantic VQ** ($V_{\mathrm{sem}} = 8{,}192$) anchors linguistic content, while a **36-dimensional, 21-level acoustic FSQ** branch captures timbre and ambient texture without collapse:

$$
\begin{aligned}
b_{\mathrm{sem}} &= Q_{\mathrm{sem}} \log_2 V_{\mathrm{sem}}, \\
b_{\mathrm{fsq}} &= \sum_{j=1}^{D_{\mathrm{fsq}}} \log_2 L_j, \\
R_{\mathrm{hyb}} &= f_r (b_{\mathrm{sem}} + b_{\mathrm{fsq}})\ \mathrm{bps}, \\
\eta_{\mathrm{sem}} &= \frac{b_{\mathrm{sem}}}{b_{\mathrm{sem}} + b_{\mathrm{fsq}}}
\end{aligned} \tag{3-14}
$$

Here $b_{\mathrm{sem}}$ and $b_{\mathrm{fsq}}$ are per-frame semantic and acoustic bit budgets, and $\eta_{\mathrm{sem}}$ is the semantic share (`E03-11`). For Voxtral Codec (`12.5 Hz`, `1×8192` VQ + `36×21` FSQ), semantics cost `13 bit/frame` (`162.5 bps`), while 36 acoustic axes at $\log_2 21 \approx 4.39\ \mathrm{bit}$ each cost `158.1 bit/frame` (`1,976.5 bps`). Total bitrate is **`2.14 kbps`**—the main LLM predicts just the **`7.6%`** semantic stream while a lightweight acoustic head fills in the remaining **`92.4%`**.

FSQ maps each coordinate in three steps. First, squash via $h_j \tanh(z_j)$ into the symmetric open interval $(-h_j, h_j)$ (which also removes commitment loss). Second, **shift by `+h_j` before rounding** to land on integer indices $d_j \in \{0,\dots,L_j-1\}$ (for even $L_j$ such as `4` with $h_j=1.5$, forgetting `+h_j` silently loses one quantization level!). Third, pack coordinates into one integer $I$ using mixed-radix arithmetic (like converting hours-minutes-seconds into total seconds):

$$
\begin{aligned}
u_j &= h_j \tanh(z_j), \qquad h_j = \frac{L_j - 1}{2}, \\
d_j &= \operatorname{clip}\!\left(\operatorname{round}(u_j + h_j),\; 0,\; L_j - 1\right), \\
\hat{z}_j &= \frac{d_j - h_j}{h_j}, \qquad V_{\mathrm{FSQ}} = \prod_{j=1}^{D_{\mathrm{fsq}}} L_j, \\
I &= \sum_{j=1}^{D_{\mathrm{fsq}}} d_j \prod_{r = j+1}^{D_{\mathrm{fsq}}} L_r
\end{aligned} \tag{3-15}
$$

Here $z_j$ and $\hat{z}_j$ are raw and quantized scalars on axis $j$, $L_j$ and $h_j$ are level count and half-span, and $I \in \{0,\dots,V_{\mathrm{FSQ}}-1\}$ is the packed token ID (gradients flow via STE). On a 3D mixed-radix grid `L = [2, 5, 3]` ($V_{\mathrm{FSQ}} = 30$), coordinates `(1, 2, 1)` pack to $I = 1\times(5\times 3) + 2\times 3 + 1 = \mathbf{22}$ (`E03-09`). In production, **X-Codec 2.0** (`arXiv:2502.04128`) and **NeuCodec** (`arXiv:2509.09550`, Apache-2.0, distilled encoder `RTF = 0.003`) both use `50 Hz`, `[4]*8` single-stream FSQ ($4^8 = 65{,}536$, `16 bit/frame`, `800 bps`), while **NVIDIA NanoCodec** (`arXiv:2508.05835`) provides a `12.5 Hz` causal FSQ streaming pillar.

![Figure 91: Geometric comparison between learned multi-stage RVQ residuals and implicit FSQ integer grids](../figures_en/fig91_concept_rvq_fsq_geometry.png)

*Figure 91 contrasts learned RVQ residual chains against fixed FSQ hypercube grids: FSQ eliminates dead-code parameters, though high effective entropy still requires encoder activations to cover the grid.*

![Figure 15: Active codebook utilization and normalized entropy under naive VQ, EMA revival, and FSQ](../figures_en/fig15_ch03_codebook_collapse_vs_fsq.png)

*Figure 15 ($V=64$ drift simulation) tracks utilization and normalized entropy: naive VQ collapses to `62.5%`, EMA revival recovers to `92.2%`, and `[4,4,4]` FSQ stays pinned at `100%` with `93.1%` normalized entropy.*

<details data-pdf-mode="open-compact"><summary>Derivation: LFQ Dual-Entropy Objective & BSQ Hypersphere Error Bound (Eqs. 3-16, 3-17)</summary>

**LFQ** (`arXiv:2310.05737`) takes binary signs per axis and balances low per-frame entropy against high batch marginal diversity; **BSQ** (`arXiv:2406.07548`, `E03-09`) projects onto the unit sphere before snapping to hypercube vertices, yielding a tight worst-case error bound (FocalCodec at $D_{\mathrm{fsq}}=13$: theoretical bound `1.45`, measured max `0.67`):

$$
\begin{aligned}
\mathcal{L}_{\mathrm{ent}} &= \mathbb{E}_{\mathbf{z}}\!\left[H\!\left(q(c \mid \mathbf{z})\right)\right] \\
&\quad - \gamma\, H\!\left(\mathbb{E}_{\mathbf{z}}\!\left[q(c \mid \mathbf{z})\right]\right)
\end{aligned} \tag{3-16}
$$

$$
\begin{aligned}
\hat{\mathbf{u}} &= \frac{1}{\sqrt{D_{\mathrm{fsq}}}}\operatorname{sign}\!\left(\frac{\mathbf{z}}{\|\mathbf{z}\|_2}\right), \\
\|\mathbf{u} - \hat{\mathbf{u}}\|_2^2 &= 2 - \frac{2}{\sqrt{D_{\mathrm{fsq}}}}\|\mathbf{u}\|_1 \le 2\left(1 - \frac{1}{\sqrt{D_{\mathrm{fsq}}}}\right)
\end{aligned} \tag{3-17}
$$

</details>

<a name="sec-3-2-5"></a>

### 3.2.5 Listening Lab (Group A): Auditioning RVQ Depth & FSQ Grid Distortion

Run `.venv/bin/python scripts/omni_lab.py toy 02` (powered by Audio Pack v2 [`hero_en_cafe_clean_3200ms.wav`](../assets/audio/v2/hero/hero_en_cafe_clean_3200ms.wav)) to hear RVQ `Q=1` metallic artifacts, `Q=4` clarity, and `160 ms` hard-cut clicks in 10 seconds. The six deterministic `16 kHz`, `2.56 s` clips below derive from public-domain English speech `en_female_clean.wav` ([`MANIFEST.json`](../codes/chapters/ch03/audio/MANIFEST.json), shared export gain `0.341`; **`ch03_fsq_3level.wav` plays louder—lower volume first**):

| Audio Clip (real English voice, shared gain) | RMS / Peak (`dBFS`) | MR-STFT Loss | Listening Focus |
|---|---:|---:|---|
| [`ch03_ref_clean.wav`](../codes/chapters/ch03/audio/ch03_ref_clean.wav) | $-27.7$ / $-11.3$ | $0.00$ | Clean anchor: crisp sibilant brightness and natural formants |
| [`ch03_rvq_q1_50bps.wav`](../codes/chapters/ch03/audio/ch03_rvq_q1_50bps.wav) | $-34.7$ / $-21.6$ | $1.75$ | 1-level RVQ: coarse envelope only, muffled high band |
| [`ch03_rvq_q2_100bps.wav`](../codes/chapters/ch03/audio/ch03_rvq_q2_100bps.wav) | $-30.9$ / $-14.9$ | $1.59$ | 2-level RVQ: primary formants return, muffling eases |
| [`ch03_rvq_q4_200bps.wav`](../codes/chapters/ch03/audio/ch03_rvq_q4_200bps.wav) | $-31.0$ / $-15.4$ | $1.41$ | 4-level RVQ: fine texture restored, lowest distortion here |
| [`ch03_fsq_3level.wav`](../codes/chapters/ch03/audio/ch03_fsq_3level.wav) | $-22.7$ / $-1.4$ | $2.43$ | 3-level coarse FSQ: audible gritty stair-stepping on transitions |
| [`ch03_fsq_8level.wav`](../codes/chapters/ch03/audio/ch03_fsq_8level.wav) | $-30.5$ / $-16.2$ | $1.43$ | 8-level fine FSQ: smooth transitions matching `RVQ Q=4` |

Comparing two public-domain real-voice excerpts [`rv_001_20.wav`](../assets/audio/real_voice/rv_001_20.wav) and [`rv_001_50.wav`](../assets/audio/real_voice/rv_001_50.wav) ([`MANIFEST.json`](../assets/audio/real_voice/MANIFEST.json)) shows how fragile natural breathiness and micro-tremor are—production speech normally requires $Q \ge 4$ or a neural vocoder to restore phase.

---

<a name="sec-3-3"></a>

## 3.3 Semantic-Acoustic Decoupling, the Asymmetric Consensus & Active Pillars

Feeding pure acoustic codec tokens into an LLM leads to dropped words: changing speaker timbre or room reverb scrambles acoustic IDs for the exact same word, burning model capacity. Modern tokenizers explicitly separate **what was said (semantics)** from **how it sounded (timbre and acoustics)**.

<a name="sec-3-3-1"></a>

### 3.3.1 Mimi Parallel Split-RVQ & WavLM Cosine Distillation

Serial RVQ (such as the early semantic-distillation pioneer **SpeechTokenizer**) distills semantics into `CB0` and hands residual $\mathbf{z}_t - \mathbf{q}_0$ to acoustic levels `CB1..7`. Through that subtraction sign, acoustic reconstruction gradients leak backward into `CB0` and pollute semantic codes. To break this conflict, **Mimi** (Kyutai, `arXiv:2410.00037`) introduces strictly causal `12.5 Hz` (stride `1,920`, `80 ms` frames) **parallel Split-RVQ**. Shared latent $\mathbf{z}_t \in \mathbb{R}^{512}$ branches into a 1-VQ semantic head ($q=1$) and an independent acoustic RVQ ($q=2,\dots,Q$) that never subtracts the semantic codeword, then sums both decoded projections before the causal decoder:

```text
Serial RVQ (gradient clash):     z_t ──> CB0 (sem) ──> residual r1 = z_t - q0 ──> CB1..7 (ac)   [acoustic grad leaks into CB0]
Parallel Split-RVQ (Mimi):       z_t ──┬─> W_in^sem ─> CB0 (sem) ──────────────> W_out^sem ─┐
                                       └─> W_in^ac  ─> CB1..7 (indep. ac RVQ) ─> W_out^ac  ─┴─> (+) ─> Causal Decoder
```

<details data-pdf-mode="open-compact"><summary>Derivation: Mimi 10-Layer Causal SEANet Stride Chain & Pure Conv RF (Eq. 3-18)</summary>

The 10-layer causal SEANet applies strides `4 × 5 × 6 × 8 = 960` (`25 Hz`), followed by a `(4, 2, 1)` downsample to `12.5 Hz`. Pure convolutional receptive field before the 8-layer `10 s` causal Transformer is exactly `4,280` samples (`178.3 ms`, `E03-10`):

$$
\begin{aligned}
S_{\mathrm{SEANet}} &= 4 \times 5 \times 6 \times 8 = 960\ (25\ \mathrm{Hz}), \\
S_{\mathrm{Mimi}} &= 960 \times 2 = 1{,}920\ (12.5\ \mathrm{Hz}), \\
R_{\mathrm{SEANet}} &: 7 \to 16 \to 60 \to 320 \to 2{,}360 \to 4{,}280\ \mathrm{smp}
\end{aligned} \tag{3-18}
$$

</details>

$$
\begin{aligned}
v_{t,1} &= \arg\min_{k} \|\mathbf{z}_t \mathbf{W}_{\mathrm{in}}^{\mathrm{sem}} - \mathbf{e}_{1,k}\|_2^2, \\
\hat{\mathbf{z}}_t^{\mathrm{sem}} &= \mathbf{e}_{1, v_{t,1}} \mathbf{W}_{\mathrm{out}}^{\mathrm{sem}}, \\
\mathbf{r}_t^{(1)} &= \mathbf{z}_t \mathbf{W}_{\mathrm{in}}^{\mathrm{ac}}, \\
v_{t,q} &= \arg\min_{k} \|\mathbf{r}_t^{(q-1)} - \mathbf{e}_{q,k}\|_2^2, \qquad \mathbf{r}_t^{(q)} = \mathbf{r}_t^{(q-1)} - \mathbf{e}_{q, v_{t,q}} \quad (q = 2,\dots,Q), \\
\hat{\mathbf{z}}_t^{\mathrm{ac}} &= \Big(\sum_{q=2}^{Q}\mathbf{e}_{q, v_{t,q}}\Big)\mathbf{W}_{\mathrm{out}}^{\mathrm{ac}}, \\
\hat{\mathbf{z}}_t &= \hat{\mathbf{z}}_t^{\mathrm{sem}} + \hat{\mathbf{z}}_t^{\mathrm{ac}}
\end{aligned} \tag{3-19}
$$

Here $\mathbf{W}_{\mathrm{in/out}}^{\mathrm{sem/ac}}$ project between $D=512$ and subspace $d_c=256$; $v_{t,1}$ is the semantic token (`CB0`, `2,048` entries, `11 bit`); and $v_{t,2\dots Q}$ are independent acoustic residual tokens (`E03-10`). If the semantic branch projects to `[2, 0]` (picking `[2, 0]`) and the acoustic branch projects to `[0, 3]` (picking `[0, 3]` without subtracting semantics), their sum recovers `[2, 3]` cleanly with zero distillation gradient flowing through the acoustic branch.

![Figure 99: Serial RVQ gradient interference vs. Mimi causal parallel Split-RVQ decoupling](../figures_en/fig99_concept_split_rvq_mimi.png)

*Figure 99 contrasts serial residual interference (top) against Mimi's parallel split (bottom). The offline non-causal `WavLM-L6` teacher supervises only the semantic branch during training and exits completely at inference, preserving strict encoder causality.*

During training, frozen WavLM-Large layer 6 (pooled with kernel 8, stride 4 down to `12.5 Hz`) supervises the semantic branch via scale-invariant cosine distance:

$$
\begin{aligned}
\mathbf{p}_t &= \hat{\mathbf{z}}_t^{\mathrm{sem}}\mathbf{P}, \\
\mathcal{L}_{\mathrm{distill}} &= \frac{1}{T}\sum_{t=1}^{T}\left(1 - \frac{\langle \mathbf{p}_t,\; \bar{\mathbf{h}}_t^{(6)}\rangle}{\|\mathbf{p}_t\|_2\, \|\bar{\mathbf{h}}_t^{(6)}\|_2}\right)
\end{aligned} \tag{3-20}
$$

Here $\mathbf{P} \in \mathbb{R}^{512 \times 1024}$ aligns dimensions and $\bar{\mathbf{h}}_t^{(6)}$ is the `12.5 Hz` WavLM-L6 target. At inference, truncating Mimi to $Q \in \{6, 8, 16\}$ codebooks yields three operating points (Eq. `3-21`, `E03-11`): `6` levels at `825 bps` (`75 tok/s`), `8` levels at `1,100 bps` (`100 tok/s`), and `16` levels at `2,200 bps` (`200 tok/s`).

<details data-pdf-mode="open-compact"><summary>Formula Anchor: Mimi Three-Tier Truncated Bitrates (Eq. 3-21)</summary>

$$
\begin{aligned}
R_{\mathrm{Mimi}}(6) &= 12.5 \times 6 \times 11 = 825\ \mathrm{bps}\ (75\ \mathrm{tok/s}), \\
R_{\mathrm{Mimi}}(8) &= 12.5 \times 8 \times 11 = 1{,}100\ \mathrm{bps}\ (100\ \mathrm{tok/s}), \\
R_{\mathrm{Mimi}}(16) &= 12.5 \times 16 \times 11 = 2{,}200\ \mathrm{bps}\ (200\ \mathrm{tok/s})
\end{aligned} \tag{3-21}
$$

</details>

![Figure 16: Bitrates and reconstruction metrics across Mimi 6/8/16 depths vs. Qwen-TTS-12Hz](../figures_en/fig16_ch03_mimi_three_bitrates.png)

*Figure 16 compares Mimi `6/8/16`-level truncations (anchored to single sources: DualCodec, SAC, and Qwen3-TTS) with a matched `2.20 kbps / 200 tok/s` comparison on the right: `Qwen3-TTS-Tokenizer-12Hz` beats 16-level Mimi by `+0.33` `PESQ-WB` (`3.21` vs. `2.88`).*

![Figure 3-ARCH-2: End-to-end anatomy of Mimi 12.5 Hz Split-RVQ vs. low-frame-rate challengers (Mimi / MOSS / FocalCodec)](../figures_en/svg/svg_arch_ch03_mimi_moss_focalcodec.svg)

*Figure 3-ARCH-2 dissects Mimi's end-to-end causal Split-RVQ signal path and red-line gradient isolation boundary, while contrasting convolution-free pure causal Transformers and single-codebook binary quantization along the bottom panel.*

#### Flagship Anatomy of Mimi & Two Low-Rate Challengers

- **Flagship · Mimi (`12.5 Hz` Causal Split-RVQ)**: Accumulates each `80 ms` (`1,920`-sample) block of `24 kHz` audio into a 10-layer causal SEANet (strides `4×5×6×8` plus tail `2×`; `178.3 ms` pure-conv receptive field) and an 8-layer `10 s` causal sliding-window Transformer, yielding `(B, 12.5T, 512)`. Quantization splits into two parallel branches: the semantic path projects via $\mathbf{W}_{\mathrm{in}}^{\mathrm{sem}}$ to `256` dims through 1-stage `2,048`-entry VQ (`11 bits/frame`, distilled from frozen `WavLM-L6` during training and stripped at deployment), while the acoustic path projects via $\mathbf{W}_{\mathrm{in}}^{\mathrm{ac}}$ into an independent 7-stage RVQ (`77 bits/frame`, red-line isolated from the semantic branch). Decoded projections sum back in `512` dims and pass through a mirrored causal decoder with ring buffers to emit `24 kHz` waveforms. **Failure boundary**: 8-cb `1.1 kbps` prioritizes full-duplex speed at `PESQ-WB 2.25` (16-cb `2.2 kbps` lifts to `2.88`), and sub-1 kbps rates muffle lexical pitch and breathy cues (line-by-line source walkthrough in [`HB-01 §2.1`](../codes/chapters/ch00/research_en/01_codecs_and_tokenizers.md#sec-2-1)).
- **Challenger A · MOSS-Audio-Tokenizer (Convolution-Free Causal Cat-Transformer)**: Replaces SEANet convolutions entirely with a `1.6B` purely causal patch-plus-Transformer architecture, hitting `PESQ-WB 3.41` at `12.5 Hz / 16-cb / 2.00 kbps` (its `22M Nano` tier still reaches `2.89`). **Failure boundary**: the full-scale checkpoint carries heavier parameter and compute footprints than lightweight convolutional codecs.
- **Challenger B · FocalCodec (Single-Codebook BSQ, `50 → 12.5 Hz`)**: Uses single-stream Binary Spherical Quantization (`V=8,192 / 65,536`) for both streaming and ultra-low rates: `50 Hz / 0.80 kbps` causal streaming runs at `80 ms` latency, while offline `@12.5 Hz` compresses down to `0.16 kbps` (`UTMOS 4.22 / dWER 7.94%`). **Failure boundary**: ultra-low bitrates suffer markedly higher re-transcription `dWER` than `2 kbps` peers.

<a name="sec-3-3-2"></a>

### 3.3.2 Asymmetric Consensus Decision Card & Active Codec Pillars

Having seen continuous encoders in Chapter 2 and discrete codecs here, engineers always ask one architectural question: **if a discrete codec can both encode and decode, why do flagship omni models like `Qwen3/3.5-Omni` and `MiniCPM-o 4.5` stick to continuous encoders on input and discrete tokens on output?** The decision card below settles it:

> **Architectural Consensus Card: Why Omni Models Converge on "Continuous Input + Discrete Output"**
>
> | Dimension | Input Side (Auditory Understanding) | Output Side (Speech Generation) |
> |---|---|---|
> | **Production Consensus** | **Continuous encoder** (AuT / Whisper / OpenBEATs) | **Discrete tokens + causal vocoder** (Qwen3-TTS-12Hz / Mimi / Voxtral Codec) |
> | **Physical Reason** | Real sound is continuous multi-source superposition. **Zero quantization loss** preserves background scenes, musical harmony, faint sighs, and accents; understanding is many-to-one discrimination and needs no input sampling. | One sentence admits infinitely many valid speeds, pauses, and pitch contours (**multimodal distribution**). Direct MSE regression averages them into muddy hum, whereas discrete Softmax enables temperature sampling, parallel depth heads, and `<100 ms` causal decoding. |
> | **When to Break Symmetry?** | Pure low-latency speech duplexing can go **symmetric discrete** (Moshi uses Mimi both ways). Seamless audio editing or studio long-form podcasts can use **continuous flow matching** on output (VibeVoice `7.5 Hz` $\sigma$-VAE; see [Chapter 17](17_continuous-and-diffusion-audio-lm.md)). | Same boundary: forcing low-bitrate discrete tokens onto understanding inputs permanently truncates ambient cues and paralinguistics before the LLM ever sees them. |

Across discrete output and duplex tokenizers, active production pillars cluster into four lanes (full 268-repo and 4-layer license ledger in [HB-01 §5](../codes/chapters/ch00/research_en/01_codecs_and_tokenizers.md#sec-5) and [`ecosystem.html`](../site_en/ecosystem.html#tab-license)):

- **Causal High-Fidelity Multi-Codebook Streaming**: **`MOSS-Audio-Tokenizer`** (Apache-2.0, 1.6B causal Transformer hitting `PESQ-WB 3.41` at `12.5 Hz / 2.00 kbps`, plus a 22M `Nano` tier at `2.89`), **`Qwen3-TTS-Tokenizer-12Hz`** (`arXiv:2601.15621`, 16-cb `2.20 kbps` with 5-layer MTP and causal Code2Wav achieving `97 ms` first packet and `PESQ-WB 3.21 / UTMOS 4.16`), **`Mimi`** (`12.5 Hz` Split-RVQ template), and founding baselines **`EnCodec / DAC`**.
- **Collapse-Free FSQ & Hybrid Dual-Branch**: **`X-Codec 2.0`** (`50 Hz · 0.80 kbps` flat single-stream FSQ), **`NeuCodec`** (Apache-2.0, `RTF = 0.003`), **`NVIDIA NanoCodec`** (`arXiv:2508.05835`, `12.5 Hz` causal FSQ), and **`Voxtral Codec`** (`12.5 Hz` hybrid 1 semantic VQ + 36D acoustic FSQ at `2.14 kbps`).
- **Ultra-Low-Bitrate Comms & Decoupled Single Stream**: **`ZipCodec`** (`arXiv:2609.11642`, `6.25 Hz / 0.80 kbps` causal spherical scalar, `UTMOS 3.89 / dWER 2.83%`), **`FocalCodec`** (single-codebook BSQ), and **`Kanade / MioCodec`** (`171–341 bps` content-timbre decoupling).
- **Continuous Latent Bridges**: **`VibeVoice 7.5 Hz`** (`arXiv:2508.19205`, dual-path $\sigma$-VAE) and **`MingTok-Audio`** (`50 Hz` unified continuous latent), feeding directly into [Chapter 17](17_continuous-and-diffusion-audio-lm.md).

<a name="sec-3-3-3"></a>

### 3.3.3 Matched-Protocol Benchmark Ledger & Rate-Quality Pareto Frontier

> **Minimal Operational Metric Box (details in [Chapter 15](15_evaluation-benchmarks-selection.md))**: `PESQ-WB ↑` (wideband speech quality, max `4.64`), `STOI ↑` (intelligibility `[0, 1]`), `UTMOS ↑` (reference-free naturalness proxy `1–5`, not equivalent to human MOS), `dWER ↓` (re-transcription WER under a fixed ASR), and `SIM-o / SIM-r ↑` (speaker cosine similarity to original / reconstructed audio).

**Table 3-1. LibriSpeech `test-clean` Reconstruction Comparison Across Core Pillars (Single-Source Anchored)**

| Codec Pillar | Causality / Rate | Bitrate (`kbps`) | PESQ-WB $\uparrow$ | STOI / UTMOS / SIM | Engineering Role |
|---|---|---:|---:|---|---|
| **Ground Truth** | — / 16 kHz | — | $4.64$ | $1.00$ / $4.09$ / $1.00$ | Ceiling reference (WER `1.96%`) |
| **MOSS-Audio-Tokenizer** (16-cb) | **Causal** / 12.5 Hz | $2.00$ | **$3.41$** | **$0.96$** / — / $0.95$ | Pure causal Transformer frontier (`Nano` `2.89`) |
| **Qwen3-TTS-Tokenizer-12Hz** (16-cb) | **Causal** / 12.5 Hz | $2.20$ | $3.21$ | **$0.96$** / **$4.16$** / **$0.95$** | `2601.15621` Table 4; `97 ms` first packet |
| **MiMo-Audio-Tokenizer** (12-cb) | Offline / 25.0 Hz | $2.25$ | $3.05$ | $0.95$ / — / $0.89$ | Non-uniform `2×1024 + 18×128` truncation |
| **Mimi 16-cb / 8-cb** (Split-RVQ) | **Causal** / 12.5 Hz | $2.20$ / $1.10$ | $2.88$ / $2.25$ | $0.94$ / $3.87$ (16); $0.91$ / $3.56$ / $0.73$ (8) | 8-cb anchored to Llasa single source (see `ecosystem.html`) |
| **X-Codec 2.0** (flat FSQ $4^8$) | Offline / 50.0 Hz | $0.80$ | $2.43$ | $0.92$ / $4.13$ / $0.82$ | Flat single stream for unmodified text LLMs (WER `2.47%`) |
| **EnCodec-6k / DAC-4k** (founding) | Causal / Offline | $6.00$ / $4.00$ | $2.77$ / $2.72$ | $0.94$ / — / $0.89$ ($0.87$) | Classic baselines; DAC `1.0 kbps` drops to `1.13–1.25` |

<!-- ECOSYSTEM_SLICE: ch03 max=5 -->

![Figure 17: Bitrate vs. PESQ-WB Pareto frontier on LibriSpeech test-clean](../figures_en/fig17_ch03_codec_bitrate_pesq_pareto.png)

*Figure 17 (top-left is better) traces the teal Pareto frontier through `X-Codec 2.0 (0.80, 2.43)`, `DualCodec (0.93, 2.54)`, `X-Codec (1.00, 2.68)`, and `MOSS-Audio-Tokenizer (2.00, 3.41)`. High reconstruction scores do not guarantee easy LLM learnability—always check the gap between generation WER and reconstruction WER (`arXiv:2612.14317`).*

<a name="sec-3-3-4"></a>

### 3.3.4 Low-Bitrate Pitch Collapse in Tonal Languages & Tone-Preserving Tokenization

Over 60% of the world's languages (Mandarin, Cantonese, Vietnamese, Thai) distinguish word meaning through pitch $f_0$ contours—such as the four lexical tones of Mandarin `/ma/` (high-level, rising, dipping, falling). Mandarin probing (`arXiv:2604.07467`) reveals a stark asymmetry: on unsupervised 500-cluster K-means, segmental phoneme F1 stays at `0.99`, while lexical tone F1 plunges from `0.94` to `0.70`.

To measure tones identically across male and female speakers, normalize voiced pitch $f_0(t)$ by speaker baseline $f_{\mathrm{ref}}$ into **relative semitones** $p_{\mathrm{st}}(t) = 12 \log_2(f_0 / f_{\mathrm{ref}})$ (`12 st` per octave). Then project onto three orthogonal polynomials $\{\phi_0 = 1,\; \phi_1 = u,\; \phi_2 = u^2 - \overline{u^2}\}$ over centered time $u_t = \frac{t-1}{T-1} - \frac{1}{2}$ to separate **height $c_0$** (Tone 1), **slope $c_1$** (Tones 2 & 4), and **curvature $c_2$** (Tone 3 dip):

$$
\begin{aligned}
p_{\mathrm{st}}(t) &= 12\log_2\!\left(\frac{f_0(t)}{f_{\mathrm{ref}}}\right), \\
c_0 &= \frac{1}{T}\sum_{t=1}^{T} p_{\mathrm{st}}(t), \\
c_1 &= \frac{\sum_{t=1}^{T} p_{\mathrm{st}}(t)u_t}{\sum_{t=1}^{T} u_t^2}, \qquad
c_2 = \frac{\sum_{t=1}^{T} p_{\mathrm{st}}(t)\phi_2(u_t)}{\sum_{t=1}^{T}\phi_2(u_t)^2}
\end{aligned} \tag{3-22}
$$

Here shifting a speaker's pitch uniformly by $\kappa$ cancels cleanly inside $f_0(t)/f_{\mathrm{ref}}$. On three frames $u = [-0.5, 0, +0.5]$ ($\sum u_t^2 = 0.5$), a pure rising contour $p_{\mathrm{st}} = [-2, 0, +2]\ \mathrm{st}$ yields height $c_0 = 0$, slope $c_1 = (1 + 0 + 1)/0.5 = \mathbf{+4\ \mathrm{st}}$, and curvature $c_2 = 0$ (`E03-19`). Always mask unvoiced consonants and filter octave jumps before fitting.

<details data-pdf-mode="open-compact"><summary>Derivation: Pitch Variance Swamping in Coarse VQ & ToneUnit Recovery (Eqs. 3-23, 3-24)</summary>

Without explicit tone supervision, the squared pitch weight is tiny ($w_{f_0}^2 = 0.0025$), letting formant variance dominate cluster assignment. **ToneUnit** (`arXiv:2406.08989`) adds tone CTC supervision or a bounded FSQ / 16-entry residual pitch codebook to restore `100%` tone accuracy:

$$
\begin{aligned}
\mathcal{J}_{\mathrm{VQ}} &= \frac{1}{N}\sum_{i=1}^{N}\min_{k \in \{1,\dots,K\}} \Bigl(\lVert\mathbf{s}_i - \boldsymbol{\mu}_{k,s}\rVert_2^2 \\
&\qquad + w_{f_0}^2\lVert\mathbf{p}_i - \boldsymbol{\mu}_{k,p}\rVert_2^2\Bigr)
\end{aligned} \tag{3-23}
$$

$$
\begin{aligned}
\tilde{z}_d &= \operatorname{clip}\!\left(\frac{z_d}{s_d},\ -1,\ 1\right), \\
b_d &= \operatorname{round}\!\bigl((\tilde{z}_d + 1)h_d\bigr), \qquad \hat{z}_d = \left(\frac{b_d}{h_d} - 1\right)s_d
\end{aligned} \tag{3-24}
$$

</details>

![Figure 80: Mandarin four-tone /ma/ f0 collapse under coarse semantic quantization vs. ToneUnit recovery](../figures_en/fig80_ch18_tonal_f0_collapse.png)

*Figure 80 (`E03-20`) shows coarse K-means retaining just `2.4%` of pitch variance and dropping tone accuracy to `23.3%`, whereas adding a `5×5×5` ToneUnit FSQ or 16-code residual VQ restores `100%`. Run `.venv/bin/python scripts/omni_lab.py toy 03` or compare [`ch19_mandarin_4tones_clean.wav`](../codes/chapters/ch19/audio/ch19_mandarin_4tones_clean.wav) against [`ch19_mandarin_4tones_collapsed.wav`](../codes/chapters/ch19/audio/ch19_mandarin_4tones_collapsed.wav) (shared gain `0.563`; lower volume first).*

---

<a name="sec-3-4"></a>

## 3.4 Ultra-Low Frame Rates, Training Artifacts & Variable-Rate Costs

<a name="sec-3-4-1"></a>

### 3.4.1 The "6.25 Hz Cliff" as a Training Artifact (`arXiv:2606.16969`) vs. Physical Accumulation Floor

Lowering token rate $f_r$ cuts quadratic attention compute by the square of the reduction, yet linearly raises the **physical accumulation delay** on live microphone capture—the encoder cannot emit token 1 until a full frame of samples arrives:

$$
\begin{aligned}
T_{\mathrm{frame}} &= \frac{1}{f_r}, \\
\frac{C_{\mathrm{attn}}(f_{r,1})}{C_{\mathrm{attn}}(f_{r,2})} &= \left(\frac{f_{r,1}}{f_{r,2}}\right)^2
\end{aligned} \tag{3-25}
$$

Here $T_{\mathrm{frame}}$ is the single-frame accumulation period and $C_{\mathrm{attn}}$ scales quadratically with token rate. Dropping from `50 Hz` to `12.5 Hz` (`4×` slower) cuts attention compute to **`1/16`** while raising frame time from `20 ms` to **`80 ms`**. Dropping further to `6.25 Hz` cuts compute to **`1/64`** at a **`160 ms`** floor.

> **Key Correction: The "6.25 Hz Quality Cliff" Is a Training Artifact**. Early codec studies blamed an information-theoretic "phoneme collision cliff" whenever quality crashed below `6.25 Hz`. **`Probing Low Frame Rate` (`arXiv:2606.16969`)** uncovered the real root cause: **standard codec training crops audio by fixed short duration (typically `1–2 s`)**. At `50 Hz`, a `2 s` crop holds `100` tokens, but at `6.25 Hz` it shrinks to `12` tokens—and at `3.125 Hz` to just `6` tokens! Severe context starvation crippled the decoder. **Training ultra-low-rate codecs must instead crop by fixed token count** (extending clip duration in seconds as frame rate drops). Once that training artifact is fixed, offline reconstruction glides smoothly down to **`1.6–3.1 Hz`** without collapsing.
>
> What actually pins **real-time full-duplex dialogue** to `6.25–12.5 Hz` is the wall clock, not channel capacity. Natural human turn pauses hover near `200 ms`, and full-duplex first-response budgets sit near `320 ms`. At `3.125 Hz`, simply waiting for frame 1 burns `320 ms` (`640 ms` at `1.56 Hz`) before the model even starts computing.

![Figure 3-SVG-2: Physical 6.25 Hz streaming accumulation floor vs. arXiv:2606.16969 offline 1.6-3.1 Hz breakthrough](../figures_en/svg/svg_ch03_low_fps_cliff.svg)

*Figure 3-SVG-2 plots physical single-frame accumulation on a linear millisecond axis: the orange line marks the `6.25 Hz` (`160 ms`) streaming threshold and the red line marks the `320 ms` full-duplex ceiling. Keep live dialogue at `12.5 Hz` (or `6.25–7.5 Hz`), and unlock `1.6–3.1 Hz` for offline long-audio indexing by cropping on token count.*

<a name="sec-3-4-2"></a>

### 3.4.2 Fixed Ultra-Low-Frame-Rate Pillars: ZipCodec, FocalCodec & Kanade

**Table 3-2. Active Ultra-Low-Bitrate Representatives on LibriSpeech `test-clean`**

| Codec | Streaming & Frame Delay | Rate / Bitrate | Quantizer | UTMOS $\uparrow$ | dWER / Sim |
|---|---|---|---|---:|---|
| **Ground Truth** | — | — | — | $4.07\text{–}4.09$ | $0.0\%$ / $100\%$ |
| **ZipCodec** (`2609.11642`) | **Causal / 160 ms** | **$6.25\ \mathrm{Hz}$ / $0.80\ \mathrm{kbps}$** | Spherical scalar + WavLM | **$3.89$** | **$2.83\%$** / $98.0\%$ |
| **FocalCodec-S** (`2509.16195`) | **Causal / 80 ms** | $50.0\ \mathrm{Hz}$ / $0.80\ \mathrm{kbps}$ | $1\times 65536$ BSQ | $3.85$ | $3.68\%$ / **$97.0\%$** |
| **Kanade / MioCodec** (`2602.00594`) | Low-rate decoupled | Single / **$0.17\text{–}0.34\ \mathrm{kbps}$** | Content-timbre single layer | Separate protocol | Sub-350 bps ultra-lean stream |
| **FocalCodec @12.5** (`2502.04465`) | Offline ultra-low | $12.5\ \mathrm{Hz}$ / $0.16\ \mathrm{kbps}$ | $1\times 8192$ BSQ | **$4.22$** | $7.94\%$ / $93.9\%$ |

<a name="sec-3-4-3"></a>

### 3.4.3 Streaming Jitter Cost of Variable Frame Rates (VFR) & Acoustic BPE

Fixed grids spend identical tokens on silence and sustained vowels. **Variable-Frame-Rate (VFR)** merging collapses 8 frames `[a, a, a, a, b, c, c, d]` into 4 run-length units `[a×4, b×1, c×2, d×1]`, while **Acoustic BPE** iteratively merges frequent adjacent pairs (full variants indexed in [`ecosystem.html`](../site_en/ecosystem.html#tab-repos) and [HB-01 §4](../codes/chapters/ch00/research_en/01_codecs_and_tokenizers.md#sec-4)). Both excel at offline archival, yet both introduce **variable close-out jitter** in streaming: after seeing the first `a`, the encoder must wait until frame 5 (`b`) arrives before closing out `a×4`.

<details data-pdf-mode="open-compact"><summary>Derivation: VFR and Acoustic BPE Compression Ratios (Eq. 3-26)</summary>

$$
\begin{aligned}
\rho_{\mathrm{VFR}} &= \frac{T_{\mathrm{fixed}}}{T_{\mathrm{VFR}}}, \\
\rho_{\mathrm{BPE}} &= \frac{L_{\mathrm{raw}}}{L_{\mathrm{merged}}}
\end{aligned} \tag{3-26}
$$

In `E03-12`, merging 20 frames with max span 4 produces 9 units ($\rho_{\mathrm{VFR}} = 2.22\times$), and four BPE merges shrink 14 tokens to 10 ($\rho_{\mathrm{BPE}} = 1.4\times$).

</details>

---

<a name="sec-3-5"></a>

## 3.5 Neural Vocoders & Streaming Synthesis: Click-Free `97 ms` First-Packet Audio

The final mile belongs to the **Neural Vocoder** or **Detokenizer**: how do we convert sparse integers or Mel frames back into crisp `24 kHz` waveforms in tens of milliseconds with zero boundary clicks?

<a name="sec-3-5-1"></a>

### 3.5.1 Transposed-Convolution Checkerboard Artifacts vs. Frequency-Domain iSTFT

Vocoders split into **time-domain upsamplers** (HiFi-GAN, BigVGAN) and **complex-spectrum + iSTFT** decoders (Vocos, HiFTNet). Transposed convolution works like a rubber stamp of width $K$ stepped forward by stride $S$ at each input frame. Every output sample gets stamped the exact same number of times only when $S$ divides $K$ ($S \mid K$). Whenever $S \nmid K$, overlap thickness alternates thick-thin-thick, injecting an audible electronic buzz at $f_s / S$ (**checkerboard artifacts**):

$$
\begin{aligned}
m[n] &= \sum_{t=0}^{N_{\mathrm{in}}-1} \mathbb{I}\!\left(tS \le n < tS + K\right), \\
K &= qS + r\ (0 \le r < S) \implies \text{uniform} \iff S \mid K
\end{aligned} \tag{3-27}
$$

Here $m[n]$ counts how many shifted kernels cover output sample $n$ (`E03-13`). At stride $S = 2$ over interior samples `n = 4, 5, 6, 7, 8`, kernel width $K = 5$ (remainder `1`) produces sawtooth overlap counts **`3, 2, 3, 2, 3`**. Changing to $K = 4$ ($2 \mid 4$) flattens every sample to **`2, 2, 2, 2, 2`**, eliminating checkerboard buzz completely.

![Figure 3-SVG-3: Transposed-convolution stamp overlap checkerboard artifacts (K=5, S=2 vs. K=4, S=2) and Vocos frequency-domain iSTFT](../figures_en/svg/svg_ch03_checkerboard_istft.svg)

*Figure 3-SVG-3 contrasts sawtooth overlap (`K=5, S=2`) against uniform overlap (`K=4, S=2`), while the lower track shows Vocos-style spectral vocoders—built on a 1D depthwise-separable **ConvNeXt** backbone—predicting complex STFT coefficients directly and inverting via fixed iSTFT to bypass transposed convolution entirely. Detailed vocoder and codec parameter red-line cards (`ARCH-32` and streaming contracts) live in [`HB-01 §3`](../codes/chapters/ch00/research_en/01_codecs_and_tokenizers.md#sec-3).*

<details data-pdf-mode="open-compact"><summary>Derivation: BigVGAN Snake Activation & iSTFT Unit-Circle Phase Tail Cache (Eqs. 3-28, 3-29)</summary>

BigVGAN adds monotonic periodic **Snake** activations (paired with anti-aliased resampling) for harmonic fidelity. Vocos and HiFTNet predict log-magnitude plus unit-circle coordinates $(\cos\hat{\phi}, \sin\hat{\phi})$ to avoid $-\pi/+\pi$ phase wraps; streaming chunks persist an OLA tail buffer of $L_{\mathrm{tail}} = N_{\mathrm{fft}} - H$ samples (`1024 - 256 = 768` samples, `E03-14`):

$$
\begin{aligned}
f_\alpha(x) &= x + \frac{1}{\alpha}\sin^2(\alpha x), \\
f_\alpha'(x) &= 1 + \sin(2\alpha x) \ge 0
\end{aligned} \tag{3-28}
$$

$$
\begin{aligned}
\hat{X}[k,\ell] &= \exp(\hat{a}[k,\ell])\left(\cos\hat{\phi}[k,\ell] + \mathrm{j}\sin\hat{\phi}[k,\ell]\right), \\
L_{\mathrm{tail}} &= N_{\mathrm{fft}} - H
\end{aligned} \tag{3-29}
$$

</details>

<a name="sec-3-5-2"></a>

### 3.5.2 Architectural Fork: Two-Stage Sliding-Window DiT vs. Single-Step Causal Code2Wav

A two-stage sliding-window DiT acts like an oil painter: receiving semantic-only tokens, it waits for both the current chunk and a future lookahead chunk, then runs `10` ODE steps from noise (nearly doubling FLOPs under CFG) before calling a vocoder. Single-step causal decoders such as **Code2Wav** shift timbre upstream into 16 codebooks, turning frame 1 straight into `1,920` crisp `24 kHz` samples in one forward pass with zero lookahead and zero ODE iterations.

![Figure 100: Two-stage sliding-window DiT detokenizer vs. zero-lookahead single-step causal Code2Wav](../figures_en/fig100_concept_code2wav_vs_dit.png)

*Figure 100 contrasts two-stage sliding-window DiT (lookahead buffer plus multi-step ODE) against `Qwen3-TTS-Tokenizer-12Hz` single-step causal decoding (`97 ms` first packet via 5-layer MTP + Code2Wav). CosyVoice 2 trims flow-matching lookahead to `2–3` tokens plus HiFTNet to reach `150 ms`.*

<a name="sec-3-5-3"></a>

### 3.5.3 Click-Free Streaming: Causal Ring Buffers vs. Complementary Hann OLA

Running an offline non-causal vocoder chunk by chunk with zero padding creates phase cliffs at every boundary, producing audible periodic clicks. Production deployment follows two routes depending on whether the vocoder weights are causal:

**1. Strictly Causal Conv1D with Per-Layer Ring Buffers (`E03-14`)**. A strictly causal layer with kernel $K_l$ and dilation $d_l$ looks exclusively into the past, so streaming across chunks only persists the trailing $C_l = (K_l - 1)d_l$ frames in a ring buffer. For $K=3, d=2$, computing step $t$ reads `t-4, t-2, t`—saving just `4` frames gives $O(1)$ memory, **`0%`** redundant compute, and bit-exact equivalence to offline causal decoding:

$$
\begin{aligned}
\mathbf{y}_t^{(l)} &= \mathbf{b}_l + \sum_{k=0}^{K_l - 1} \mathbf{W}_{l, k}\,\mathbf{x}_{t - (K_l - 1 - k)d_l}^{(l)}, \\
C_l &= (K_l - 1)d_l
\end{aligned} \tag{3-30}
$$

Here $\mathbf{x}_t^{(l)}$ and $\mathbf{y}_t^{(l)}$ are layer-$l$ inputs and outputs at frame $t$, tap $k = K_l - 1$ aligns with the current frame, and $C_l$ is the persistent ring-buffer frame count.

**2. Complementary Hann Overlap-Add (OLA) for Non-Causal Chunks (`E03-15`)**. When reusing an offline vocoder, compute extra overlap $L_{\mathrm{ovl}}$ between chunks and cross-fade with complementary half-Hann windows summing to `1`. However, overlap fraction $\rho = L_{\mathrm{ovl}} / L_{\mathrm{chunk}}$ incurs redundant compute overhead $\Omega(\rho) = \rho / (1 - \rho)$: overlapping `50 ms` out of every `100 ms` chunk ($\rho = 50\%$) advances only `50 ms` per pass, doubling compute (`+100%`):

$$
\begin{aligned}
w_{\mathrm{in}}[n] &= \frac{1}{2}\!\left(1 - \cos\frac{\pi (n + 0.5)}{L_{\mathrm{ovl}}}\right), \\
w_{\mathrm{out}}[n] &= 1 - w_{\mathrm{in}}[n], \\
y_{\mathrm{seam}}[n] &= w_{\mathrm{out}}[n]y_{\mathrm{prev}}[n] + w_{\mathrm{in}}[n]y_{\mathrm{next}}[n], \\
\Omega(\rho) &= \frac{\rho}{1 - \rho}
\end{aligned} \tag{3-31}
$$

Here $w_{\mathrm{in}}$ and $w_{\mathrm{out}}$ are complementary fade windows, $y_{\mathrm{prev}}$ and $y_{\mathrm{next}}$ are overlapping chunk tails and heads, and $\Omega(\rho)$ is the compute overhead ratio (note that exact phase inversion across a seam still dips midpoint loudness under linear cross-fading).

![Figure 18: Streaming vocoder chunk-boundary continuity waveforms and OLA compute overhead curve](../figures_en/fig18_ch03_vocoder_streaming_ola.png)

*Figure 18 zooms into a `20 ms` seam on the left—hard-cut cliff (red), `4 ms` Hann OLA fade (blue), and exact causal ring buffer (teal)—while the right panel shows OLA overhead surging to `100%` at `50%` overlap versus zero overhead and zero error for causal caching.*

> **Listening Lab (Group B, real English voice, shared gain `0.944`; lower volume first)**: Compare [`ch03_chunk_hard_click.wav`](../codes/chapters/ch03/audio/ch03_chunk_hard_click.wav) (periodic phase-flipped cuts every `0.16 s` with crisp pops and peak jump `1.10`) against [`ch03_chunk_ola_smooth.wav`](../codes/chapters/ch03/audio/ch03_chunk_ola_smooth.wav) (`16 ms` Hann OLA wipes out periodic clicks, slashing boundary jump `28.8×` to `0.038`).

<a name="sec-3-5-4"></a>

### 3.5.4 Causal First-Packet Latency Ledger & Code2Wav Breakdown

Total first-packet latency sums block wait, lookahead wait, and semantic-to-acoustic stagger converted to milliseconds plus actual compute time. Keep the protocol boundary straight: **live microphone encoding must wait out physical wall-clock block duration $1000\cdot B_{\mathrm{blk}}/f_r$, whereas TTS decoding replaces physical wait with measured LM time-to-first-packet (TTFP)**:

$$
\begin{aligned}
L_{\mathrm{total}} &= 1000\cdot\frac{B_{\mathrm{blk}} + B_{\mathrm{la}} + \Delta_{\mathrm{ac}}}{f_r} + L_{\mathrm{compute}}, \\
U_{\mathrm{Code2Wav}} &= (8 \times 5 \times 4 \times 3) \times (2 \times 2) = 1{,}920
\end{aligned} \tag{3-32}
$$

Here $B_{\mathrm{blk}}, B_{\mathrm{la}}, \Delta_{\mathrm{ac}}$ are block frames, lookahead frames, and semantic-acoustic delay offset; $L_{\mathrm{compute}}$ is forward compute time (`ms`); and $U_{\mathrm{Code2Wav}} = 1{,}920$ upsamples `12.5 Hz` cleanly to `24 kHz` (`E03-16`).

| Flagship System (Frame Rate & Protocol) | Block Wait / LM TTFP | Lookahead | Stagger | Vocoder Compute | Total First Packet |
|---|---|---|---|---|---|
| **`Qwen3-TTS-12Hz`** (`12.5 Hz`, 0.6B decode) | `93 ms` (TTFP) | `0 ms` (causal) | `0 ms` | `4 ms` | **`97 ms`** (1.7B: `101 ms`) |
| **`CosyVoice 2`** (`25.0 Hz`, Chunk OT-CFM) | `40 ms` (1 frame) | `80 ms` (2-tok) | `0 ms` | `30 ms` | **`150 ms`** |
| **`Mimi + Moshi`** (`12.5 Hz`, encode duplex) | `80 ms` (physical) | `0 ms` (causal) | `80 ms` ($\Delta_{\mathrm{ac}}=1$) | `40 ms` | **`200 ms`** (alg floor `160 ms`) |
| **`Qwen2.5-Omni`** (`50.0 Hz`, sliding DiT) | `480 ms` (24 frames) | `480 ms` (24 frames) | `0 ms` | `80 ms` | **`1,040 ms`** (`>10×` slower) |

Because mono discrete codecs destroy microsecond inter-microphone phase differences, far-field microphone arrays must obey the **"array first, codec second"** law—run linear beamforming before mono encoding (proved in [Chapter 18 §18.1.2](18_spatial-array-enhancement-bridge.md#sec-18-1-2)).

![Figure 19: First-packet latency breakdown and NFE/CFG compute multiplier for causal Code2Wav vs. sliding DiT](../figures_en/fig19_ch03_causal_vs_dit_latency.png)

*Figure 19 marks the `200 ms` human pause threshold in blue on the left (`Qwen3-TTS-12Hz`, `CosyVoice 2`, and `Mimi + Moshi` all stay under `200 ms`, while large-window DiT hits `1,040 ms`). On the right, causal single-step decoding stays at `1×` compute while 10-step Euler DiT with CFG multiplies compute to `17.1×`.*

<a id="omni-mini-2"></a>

> **Omni-Mini Milestone 2 / 9 (Day 4 · RVQ & Bitrate Ledger)**: Continuing from [Chapter 2 Milestone 1b](02_acoustic-frontends-ssl.md#omni-mini-1b), run `.venv/bin/python scripts/omni_lab.py run E03-08` and `E03-11`, then complete the matching stubs in `codes/chapters/ch03/student/stubs.py`. Next stop: [Chapter 4 Milestone 3](04_asr-translation-speaker.md#omni-mini-3) for CTC transcription.

---

<a name="sec-3-6"></a>

## 3.6 Out-of-Domain Degradation, Engineering Selection & Workbook

<a name="sec-3-6-1"></a>

### 3.6.1 Out-of-Domain Artifact Probe & Full Failure-Boundary Ledger

Speech-only codebooks suffer severe chord collapse on polyphonic music or intense fricatives. Quantify this gap via the out-of-domain SNR drop (`E03-17` measures `3.41 dB` in-domain collapsing to `0.37 dB` OOD, a `3.04 dB` drop):

$$
\Delta \mathrm{SNR}_{\mathrm{OOD}} = \mathrm{SNR}_{\mathrm{speech}} - \mathrm{SNR}_{\mathrm{OOD}} \tag{3-33}
$$

Here $\mathrm{SNR}_{\mathrm{speech}}$ and $\mathrm{SNR}_{\mathrm{OOD}}$ denote matched-bitrate reconstruction SNR on in-domain speech and out-of-domain audio.

| Mechanism | Falsifiable Failure Boundary | Engineering Remedy / Alternative |
|---|---|---|
| **Naive VQ + STE** | Large tables ($V \ge 4096$) without resets drop below `25%` usage; STE ignores angular mismatch | Switch to FSQ / BSQ, or pair SimVQ + Rotation Trick + EMA resets |
| **Even-Level FSQ Mapping** | Omitting `+h_j` before rounding on even $L_j$ makes open-interval endpoints unreachable, losing 1 level per axis | Follow Eq. `(3-15)` strictly: shift by `+h_j` before rounding |
| **Serial RVQ Distillation** | Acoustic residual gradients flow backward into semantic `CB0`, creating a tug-of-war between words and timbre | Use Mimi parallel Split-RVQ or Voxtral hybrid VQ+FSQ |
| **Ultra-Low-Rate Crops & Live** | Fixed short-second crops trigger context-starvation collapse (`2606.16969`); `< 6.25 Hz` exceeds `160 ms` frame wait | Crop low-rate training by token count; keep live dialogue at `12.5 Hz` (`6.25–7.5 Hz` floor) and reserve `1.6–3.1 Hz` for offline |
| **Hard-Cut Offline Vocoder** | Slicing non-causal vocoders without overlap causes `>20×` phase clicks at every chunk seam | Prefer causal ring buffers (Code2Wav / Mimi), or add complementary Hann OLA |

<a name="sec-3-6-2"></a>

### 3.6.2 Production Codec Selection Matrix Across Six Scenarios

| Production Scenario | Recommended Codec / Tokenizer | Recommended Vocoder / Decoder | Rate / Bitrate / First Packet | Core Rationale |
|---|---|---|---|---|
| **Ultra-Low-Latency Full-Duplex** | **MOSS-Audio-Tokenizer** (incl. Nano) / **Qwen3-TTS-12Hz** / **Mimi** | Built-in causal decoder / **Code2Wav** | 12.5 Hz · 1.1–2.2 kbps · 80–97 ms | Zero-lookahead causal ring cache (Ch. 6, 9) |
| **Multilingual High-Fidelity Omni** | **Voxtral Codec** (1×VQ + 36D FSQ) / **MiMo-Audio-Tokenizer** | Parallel acoustic decoder / causal conv | 12.5–25 Hz · 2.14–2.25 kbps | Avoids deep RVQ drift; semantics take only `7.6%` |
| **Unmodified Text LLM Single Stream** | **NeuCodec (Apache-2.0)** / **X-Codec 2.0** / **NVIDIA NanoCodec** | Built-in single-stream / **Vocos** | 12.5–50 Hz · 0.80 kbps | Collapse-free flat FSQ trained via simple vocab expansion |
| **Ultra-Low-Bandwidth Comms / Archive** | **ZipCodec** / **Kanade (MioCodec)** / **FocalCodec (BSQ)** | Causal spherical or light decoder | 6.25–12.5 Hz · 0.17–0.80 kbps | Sub-kilobit clarity when `80–160 ms` frame hop is acceptable |
| **Continuous Backbones & Podcasts** | **VibeVoice 7.5 Hz** ($\sigma$-VAE) / **MingTok-Audio** | Continuous flow matching / diffusion | 7.5–50 Hz · continuous latent | Zero quantization loss; feeds [Chapter 17](17_continuous-and-diffusion-audio-lm.md) |
| **Music & Full-Band Sound Effects** | **DAC (44.1 kHz)** / **Oobleck VAE** / **Higgs v2** | **BigVGAN v2** / **Vocos** | 25–86 Hz · 2.0–7.75 kbps | Preserves full-band overtones and polyphonic phase ([Ch. 8](08_music-sfx-av-generation.md)) |

> **Baton → Chapter 4**: Together, Chapters 2 and 3 have built both foundations of omni-modal audio—continuous encoders for lossless listening and discrete codecs for fast, click-free synthesis. Now we step up from raw signal representations into our first full language-intelligence task: hearing words accurately from a live acoustic stream. [Chapter 4 · ASR, Post-ASR Text Layer, Simultaneous Translation & Speaker Intelligence](04_asr-translation-speaker.md) starts from a 5-frame `"book"` puzzle to unpack CTC, RNN-T, TDT, and LLM-ASR, builds hallucination-proof streaming text layers and simultaneous translation, and closes with cocktail-party target speaker extraction.

### Hands-On Micro-Toys & Standalone Workbook (E03-01–E03-20, 20 Exercises, including CAP-03)

> To keep the core chapter focused on intuition and principles without spoiling solutions inline, all **20 zero-GPU exercises (`E03-01–E03-20`)** and the standalone system design capstone **`CAP-03`** live in Volume III.
>
- **10-Second Audible Collapse Micro-Toys (`toy02` & `toy03`)**: Run `.venv/bin/python scripts/omni_lab.py toy 02` to hear RVQ `Q=1` metallic buzz and `160 ms` hard-cut clicks, and `omni_lab.py toy 03` to hear coarse quantization flatten Mandarin four-tone $f_0$ (both support `--in your_voice.wav` and `--student`).
- **Open full workbook & solutions**: [Chapter 3: Neural Audio Codecs, Tokenizers & Streaming Vocoders Workbook (20 exercises, including CAP-03)](../exercises_en/ex03_neural-codecs-tokenizers.md) · [CAP-03 System Design Capstone](../exercises_en/ex03_neural-codecs-tokenizers.md#cap-03)
- **Verify student implementation**: `.venv/bin/python scripts/omni_lab.py check E03-01` or `check ch03`

## Primary Sources and Further Reading

1. **Quantization & Gradient Stabilization**: VQ-VAE (`arXiv:1711.00937`); FSQ (`arXiv:2309.15505`); LFQ (`arXiv:2310.05737`); BSQ (`arXiv:2406.07548`); Rotation Trick (`arXiv:2410.06424`); SimVQ (`arXiv:2411.02038`).
2. **Causal Streaming & Acoustic Pillars**: SoundStream (`arXiv:2107.03312`); EnCodec (`arXiv:2210.13438`); DAC (`arXiv:2306.06546`); BigCodec (`arXiv:2409.05377`); Moshi & Mimi (`arXiv:2410.00037`); Qwen3-TTS-Tokenizer-12Hz (`arXiv:2601.15621`); MOSS-Audio-Tokenizer (`arXiv:2602.10934`); MiMo-Audio-Tokenizer (`arXiv:2512.23808`); SAC (`arXiv:2510.16841`).
3. **FSQ, Hybrid Quantization & Continuous Bridging**: X-Codec 2.0 (`arXiv:2502.04128`); NVIDIA NanoCodec (`arXiv:2508.05835`); NeuCodec (`arXiv:2509.09550`); VibeVoice (`arXiv:2508.19205`, `2601.18184`); MingTok-Audio (`arXiv:2511.05516`); Voxtral Codec (`arXiv:2603.25551`); Kanade / MioCodec (`arXiv:2602.00594`); Writability Probe (`arXiv:2612.14317`).
4. **Ultra-Low Frame Rates & Tonal Fidelity**: FocalCodec & Stream (`arXiv:2502.04465`, `2509.16195`); Probing Low Frame Rate (`arXiv:2606.16969`); ZipCodec (`arXiv:2609.11642`); ToneUnit (`arXiv:2406.08989`); Lexical Tone Quantization (`arXiv:2604.07467`).
5. **Neural Vocoders & Streaming Synthesis**: HiFi-GAN (`arXiv:2010.05646`); BigVGAN (`arXiv:2206.04658`); Vocos (`arXiv:2306.00814`); HiFTNet (`arXiv:2309.09493`); Qwen2.5-Omni Sliding-Window DiT (`arXiv:2503.20215`).
