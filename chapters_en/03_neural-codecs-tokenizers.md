# Chapter 3: Neural Audio Codecs, Tokenizers & Streaming Vocoders

🌐 [简体中文](../chapters/03_neural-codecs-tokenizers.md) ｜ **English**

> **Prerequisites & Reproducibility**: Building on the signal and receptive-field bedrock of [Chapter 0](00_math-foundations.md) and the acoustic front-ends of [Chapter 2](02_acoustic-frontends-ssl.md), this chapter derives discrete quantization from first principles and dissects **Mimi, Qwen-TTS-Tokenizer-12Hz, S3Tokenizer, X-Codec 2.0, and Code2Wav**. Multi-codebook autoregressive layouts live in Chapter 6, full-duplex scheduling in Chapter 9, benchmark ledgers in Chapter 15, and continuous alternatives in Chapter 17. All 20 zero-GPU experiments and 8 audio clips reside in [`chapter03_experiments.py`](../codes/chapters/ch03/chapter03_experiments.py) and [`MANIFEST.json`](../codes/chapters/ch03/audio/MANIFEST.json); pair your reading with interactive **[Lab 1: Mel, RVQ & Neural Codecs](../assets/readme/lab/lab01_mel_rvq_codec.html?lang=en)** to sweep parameters and listen live.
>
> **Dual-Track Reading Map (beginners: follow the first-pass backbone first; revisit proofs and folded catalogs on pass two)**:
>
> - **🌱 First-Pass Backbone (Core Path)**: §3.1.1–§3.2.5 (STE, RVQ/FSQ, and synthetic vs. real-speech listening checks), §3.3.1–§3.3.3 (Mimi Split-RVQ and the 4-school decision table), §3.5.3–§3.6.2 (causal streaming synthesis and chapter synthesis).
> - **🔬 Second-Pass Deep Dive & Catalogs**: §3.1.3 SimVQ & Rotation Trick double-mirror proof, §3.3.4 tonal $f_0$ preservation, §3.4 ultra-low-rate / VFR jitter analysis, folded model catalogs in §3.3.2 / §3.4.2, and [HB-01 Codec & Tokenizer Handbook](../codes/chapters/ch00/research_en/01_codecs_and_tokenizers.md).

Chapter 2 solved how an LLM *listens* to waveforms. Whenever a model must **speak aloud—or listen and speak inside one shared discrete vocabulary**—it needs a bidirectional discrete bridge: an encoder compressing waveforms into ultra-low-bitrate integers, and a decoder or vocoder restoring crisp waveforms in tens of milliseconds without clicks.

> **30-Second Overview of a Neural Audio Codec (Running 2-Second Anchor)**
>
> Before touching a single loss function, lock the full pipeline in place. Track **$2.0\ \mathrm{s}$ of $24\ \mathrm{kHz}$ mono speech** `(1, 48000)`:
>
> `Waveform (1, 48000)` $\xrightarrow{\text{Causal Enc } 1920\times}$ `Latents (1, 25, 512)` $\xrightarrow{\text{Lookup / Grid}}$ `Integers (1, 25, 8) ∈ [0..2047]` $\xrightarrow{\text{Causal Dec } 1920\times}$ `Waveform (1, 48000)`.
>
> **Start with a tiny 1D/2D quantization toy to build core intuition**:
>
> - **1D intuition**: The encoder emits a continuous value `2.3`, while the codebook only holds integer ticks `{0, 1, 2, 3}`; nearest-neighbor lookup snaps it to `2.0`.
> - **2D STE toy (matching Figure 98's top banner)**: The encoder outputs $\mathbf{z}_e = [2.3, 1.8]$ and hits nearest codeword $\mathbf{z}_q = [2.0, 2.0]$. Because nearest-neighbor lookup is a flat staircase with zero derivative almost everywhere, backpropagation breaks! The Straight-Through Estimator (STE) builds a bridge via $\mathbf{z}_q^{\mathrm{STE}} = \mathbf{z}_e + \operatorname{sg}[\mathbf{z}_q - \mathbf{z}_e]$: forward, $\mathbf{z}_e$ cancels to output exact $[2.0, 2.0]$; backward, $\operatorname{sg}[\cdot]$ blocks gradients so the derivative is identically $1$, passing upstream gradients straight back to $\mathbf{z}_e$.
>
> With this map in mind, the entire chapter addresses **five core design problems** that turn this toy pipeline into a production codec:
>
> 1. **§3.1 (Phase-Tolerant Losses & Gradient Flow)**: Making reconstruction loss phase-tolerant while fixing discrete gradient breaks and dead-code collapse;
> 2. **§3.2 (Quantization Capacity & Codebook Utilization)**: Stacking **Residual Vector Quantization (RVQ)** when one table is too coarse, or replacing lookup tables with **implicit grids (FSQ/BSQ)**;
> 3. **§3.3 (Semantic-Acoustic Decoupling)**: Decoupling `CB0` semantic distillation from `CB1..7` acoustics in parallel as in **Mimi Split-RVQ**;
> 4. **§3.4 (Frame-Rate Reduction vs. Buffering Latency)**: Why $6.25\ \mathrm{Hz}$ hits a $160\ \mathrm{ms}$ physical buffering floor and why variable frame rates add lookahead jitter;
> 5. **§3.5 (Low-Latency Click-Free Synthesis)**: Using causal ring caches and complementary Hann OLA to stream click-free audio within $97\ \mathrm{ms}$.

> **Minimal Operational Metric Box (Codec Quality Quick Reference; Full Definitions in Chapter 15)**
>
> - **`PESQ-WB / PESQ-NB ↑`**: ITU-T P.862 intrusive speech quality score (capped at $4.64$ wideband / $4.55$ narrowband); strongly sensitive to sample-level alignment.
> - **`STOI ↑`**: Short-Time Objective Intelligibility ($[0, 1]$), measuring time-frequency envelope correlation against reference speech.
> - **`UTMOS ↑`**: Reference-free neural naturalness predictor ($1\text{–}5$); a proxy metric only—**never equivalent to human blind-listening MOS**.
> - **`dWER ↓`**. In Table 3-2, ZipCodec compares Whisper-small transcripts of the original and reconstructed signals, using the original transcript as reference. Scoring the reconstruction against a human transcript gives reconstruction WER.
> - **`WavLM SIM-o / SIM-r ↑`**. Raw cosine similarity between speaker embeddings ranges from $-1$ for opposite directions to $1$ for matching directions. `SIM-o` uses the original reference. `SIM-r` uses a reference reconstructed by the same codec, so shared coloration can inflate the score. Check the reference, embedding model and score mapping before comparing systems (§15.3.3).

Keep two practical guardrails in mind throughout this chapter. High proxy scores can conceal localized electronic artifacts and must be verified with listening checks and out-of-domain probes. Likewise, chunked `streaming` is not synonymous with `strictly causal`, so first-packet latency must always split buffering, lookahead, and compute cleanly.

### Chapter Highlights Quick Index (Highlights → Equations / Figures / Experiments)

| Chapter Highlight | Equations | Figures | Experiments / Exercises |
|---|---|---|---|
| Multi-Res STFT, GAN Discriminators & STE/EMA VQ ([§3.1](#sec-3-1)) | Eq. (3-1)–Eq. (3-10) | Fig. 98 | [`E03-01`](#e03-01)–[`E03-06`](#e03-06) |
| RVQ Scaling & Lookup-Free FSQ/LFQ/BSQ ([§3.2](#sec-3-2)) | Eq. (3-11)–Eq. (3-17) | Fig. 14, Fig. 91, Fig. 15 | [`E03-07`](#e03-07)–[`E03-09`](#e03-09) |
| Split-RVQ Distillation (Mimi) & Tonal $f_0$ Collapse ([§3.3](#sec-3-3)) | Eq. (3-18)–Eq. (3-24) | Fig. 99, Fig. 16, Fig. 17, Fig. 80 | [`E03-10`](#e03-10), [`E03-11`](#e03-11), [`E03-19`](#e03-19), [`E03-20`](#e03-20) |
| Ultra-Low-Rate Tokenizers & Streaming Vocoder OLA ([§3.4–§3.5](#sec-3-4)) | Eq. (3-25)–Eq. (3-33) | Fig. 100, Fig. 18, Fig. 19 | [`E03-12`](#e03-12)–[`E03-18`](#e03-18) |

---

<a name="sec-3-1"></a>

## 3.1 Neural Codec Objectives: Multi-Resolution STFT, Adversarial GANs, and Quantization Gradients

With the "waveform $\to$ latents $\to$ discrete lookup $\to$ waveform" skeleton clear, end-to-end training first faces three foundational questions: why does raw waveform MSE fail, how do we stabilize multi-discriminator GANs, and how do gradients cross a discrete table lookup?

<a name="sec-3-1-1"></a>

### 3.1.1 Multi-Resolution STFT Loss: Why Time-Domain L2 Fails Under Phase Shifts

**Two tiny numerical checks reveal the design motive**. First, why does sample-wise time-domain $L_2$ break? Shift a pure sine wave $\sin(\omega t)$ by half a cycle to $-\sin(\omega t)$: human hearing notices almost no change, yet sample-wise squared error $\|\sin - (-\sin)\|_2^2 = \|2\sin\|_2^2 = 4\|\sin\|_2^2$ explodes to **four times** the original energy! Facing hard-to-predict high-frequency phase, time-domain $L_2$ pushes decoders toward muffled near-zero averages.

Production codecs therefore optimize a **Multi-Resolution STFT (MR-STFT) loss** that pairs **linear spectral convergence** with **log-magnitude $L_1$**. Compare two bins to see why both terms are indispensable:

- **Loud low-frequency fundamental** (target `10.0` vs. prediction `9.5`): linear difference `0.5` is large while log difference $|\ln 10 - \ln 9.5| \approx 0.05$ is tiny—so the linear term locks down the high-energy harmonic skeleton.
- **Faint high-frequency fricative** (target `0.01` vs. prediction `0.001`): linear difference `0.009` barely registers, while log difference $|\ln 0.01 - \ln 0.001| \approx 2.30$ jumps out—so the log term catches subtle sibilant and overtone distortion.

Let $x[n]$ and $\hat{x}[n]$ denote target and reconstructed waveforms across $M$ STFT setups $\{(N_{\mathrm{fft}}^{(m)}, H^{(m)}, N_{\mathrm{win}}^{(m)})\}_{m=1}^{M}$ spanning short windows (transients) and long windows (harmonics). Writing magnitude spectra as $\mathbf{S}_m = |X_m[k,\ell]|$ and $\hat{\mathbf{S}}_m = |\hat{X}_m[k,\ell]|$, single-scale spectral convergence and log-magnitude $L_1$ losses are:

$$\mathcal{L}_{\mathrm{sc}}^{(m)}(x, \hat{x}) = \frac{\|\mathbf{S}_m - \hat{\mathbf{S}}_m\|_{F}}{\|\mathbf{S}_m\|_{F} + \varepsilon}, \qquad \mathcal{L}_{\mathrm{mag}}^{(m)}(x, \hat{x}) = \frac{1}{N_m}\left\|\ln(\mathbf{S}_m + \varepsilon) - \ln(\hat{\mathbf{S}}_m + \varepsilon)\right\|_{1} \tag{3-1}$$

Here $\|\cdot\|_F$ is the Frobenius norm, $N_m$ is the number of time-frequency bins, and $\varepsilon = 10^{-7}$ prevents log underflow. Averaging over all $M$ scales yields the MR-STFT objective:

$$\mathcal{L}_{\mathrm{MR\text{-}STFT}}(x, \hat{x}) = \frac{1}{M}\sum_{m=1}^{M}\left(\mathcal{L}_{\mathrm{sc}}^{(m)}(x, \hat{x}) + \mathcal{L}_{\mathrm{mag}}^{(m)}(x, \hat{x})\right) \tag{3-2}$$

Every term vanishes identically when $\hat{x} \equiv x$. On `E03-01`'s $16\ \mathrm{kHz}$ two-harmonic test (`256/512/1024` scales), `multi_resolution_stft_loss` yields exact **`0.0`** on identical inputs, just **`0.0021`** spectral convergence (`0.3490` total) under pure phase shifts ($+0.8 / -1.1\ \mathrm{rad}$), and spectral convergence rises to **`0.4814`** (`1.3313` total) under high-frequency envelope distortion. With periodic Hann windows and quarter-window hops, divide the unrounded mean spectral convergence values to obtain a factor of **224.25**. Dividing the rounded displays would inflate the ratio.

<a name="sec-3-1-2"></a>

### 3.1.2 Adversarial GAN Hinge Loss, Feature Matching, and Gradient Balancing

> **Prerequisite Micro-Bridge: Hinge GAN and Flow Matching Intuition**. **Hinge GANs** (popularized alongside VQGAN `arXiv:2012.09841`) push discriminators to score real speech above $+1$ and fake speech below $-1$, while feature matching aligns intermediate acoustic statistics. **DiT / Conditional Flow Matching (CFM)**—which we meet in §3.5.2—integrates noise along a learned velocity field into Mel spectra (Chapters 5 and 8), trading multi-step ODE compute for rich fidelity.

Magnitude-only losses erase phase coupling and sound buzzy at $1\text{–}3\ \mathrm{kbps}$. Production codecs therefore combine three complementary discriminator families:

- **Multi-Period Discriminator (MPD)**: Folds a length-$L$ 1D waveform into a $\lceil L/p \rceil \times p$ 2D grid so $p$-spaced samples $x[n], x[n+p], \dots$ align in one column for $k_h \times 1$ vertical kernels. Prime periods $\{2, 3, 5, 7, 11\}$ avoid common-multiple overlap (unlike $\{2, 4, 8\}$), exposing aperiodic voiced-harmonic glitches.
- **Multi-Scale Discriminator (MSD)**: Applies strided 1D convolutions over raw, $2\times$, and $4\times$ average-pooled waveforms to audit multi-band time-domain envelopes (paired with MPD in HiFi-GAN, §3.5.1).
- **Multi-Scale Complex STFT Discriminator (MS-STFTD)**: EnCodec and Mimi upgrade time-domain MSD to 2D convolutions over real and imaginary STFT planes at multiple window scales, directly inspecting local phase coherence.

Denote $K_D$ discriminators by $\{\mathcal{D}_{\phi, k}\}_{k=1}^{K_D}$ and reconstructed audio by $\hat{x} = \mathcal{G}_\theta(x)$. The hinge adversarial objectives are:

$$\begin{aligned}
\mathcal{L}_{\mathcal{D}}^{\mathrm{hinge}} &= \frac{1}{K_D}\sum_{k=1}^{K_D}\left(\mathbb{E}_{x}\!\left[\max\!\left(0,\, 1 - \mathcal{D}_{\phi, k}(x)\right)\right] + \mathbb{E}_{\hat{x}}\!\left[\max\!\left(0,\, 1 + \mathcal{D}_{\phi, k}(\hat{x})\right)\right]\right), \\
\mathcal{L}_{\mathcal{G}}^{\mathrm{codec}} &= \frac{1}{K_D}\sum_{k=1}^{K_D}\mathbb{E}_{\hat{x}}\!\left[\max\!\left(0,\, 1 - \mathcal{D}_{\phi, k}(\hat{x})\right)\right], \qquad
\mathcal{L}_{\mathcal{G}}^{\mathrm{std}} = -\frac{1}{K_D}\sum_{k=1}^{K_D}\mathbb{E}_{\hat{x}}\!\left[\mathcal{D}_{\phi, k}(\hat{x})\right]
\end{aligned} \tag{3-3}$$

SoundStream, EnCodec, and Mimi use the margin-clipped $\mathcal{L}_{\mathcal{G}}^{\mathrm{codec}}$: its derivative $\partial\mathcal{L}_{\mathcal{G}}^{\mathrm{codec}}/\partial\mathcal{D}(\hat{x})$ equals $-1$ for $\mathcal{D}(\hat{x}) < 1$ and saturates to $0$ once $\mathcal{D}(\hat{x}) \ge 1$, avoiding the unbounded $-1$ push of $\mathcal{L}_{\mathcal{G}}^{\mathrm{std}}$ that can distort timbre.

Training pairs this with a **normalized feature-matching loss** across all $L_k$ intermediate layers of each discriminator:

$$\mathcal{L}_{\mathrm{FM}}(\mathcal{G}_\theta) = \frac{1}{K_D}\sum_{k=1}^{K_D}\frac{1}{L_k}\sum_{l=1}^{L_k} \frac{\left\|\mathcal{D}_{\phi, k}^{(l)}(x) - \mathcal{D}_{\phi, k}^{(l)}(\hat{x})\right\|_{1}}{\left\|\mathcal{D}_{\phi, k}^{(l)}(x)\right\|_{1} + \varepsilon} \tag{3-4}$$

Multi-loss training often suffers from one gradient scale drowning out the rest—for instance, if MR-STFT has gradient norm $100$ while GAN has norm $1$, naive equal-weight addition leaves GAN at under $1\%$ influence. EnCodec (`arXiv:2210.13438`) adds a **gradient loss balancer** at the decoder output, rescaling each loss gradient by its moving norm $\tilde{\mathbf{g}}_i = w_i \frac{\mathbf{g}_i}{\mathrm{EMA}(\|\mathbf{g}_i\|_2)}$ before weighting. Mimi (`arXiv:2410.00037`) further showed that at $1.1\ \mathrm{kbps}$, dropping pointwise reconstruction for Hinge GAN, feature matching, and distillation yields sharper speech.

**Hand verification (`E03-02`)**: Take real scores `[1.2, 0.8, 0.5, 1.5]`, weak fake scores `[-0.9, -0.4, -1.3, -0.2]`, and strong fake scores `[0.8, 0.9, 1.1, 0.7]`.

Eq. (3-3) gives real mean $0.175$ plus weak fake mean $0.375$, totaling $\mathcal{L}_{\mathcal{D}}^{\mathrm{hinge}} = \mathbf{0.55}$; generator `codec_hinge` drops from $\mathbf{1.70}$ (weak) to $\mathbf{0.15}$ (strong); two-layer normalized feature matching averages $(0.10 + 0.20)/2 = \mathbf{0.15}$.

<a name="sec-3-1-3"></a>

### 3.1.3 Quantization Gradient Flow: Exact STE Backprop, EMA Dead-Code Reset, SimVQ, and the Rotation Trick

Return to our opening 2D toy $\mathbf{z}_e = [2.3, 1.8] \to \mathbf{z}_q = [2.0, 2.0]$. Standard **VQ-VAE** (`arXiv:1711.00937`) training hits two stubborn bugs: **codebook collapse** (most entries never win selection and stay dead—early CosyVoice 1 used only ~$23\%$) and **STE's identity Jacobian ignoring angle mismatch**. Four generations of fixes emerged.

![Figure 98: VQ-VAE non-differentiable forward break alongside Straight-Through Estimator, Rotation Trick, and SimVQ gradient flows](../figures_en/fig98_concept_vq_ste_gradient.png)

**Three Steps to Read Figure 98**:

1. **Follow the red top banner and middle break**: Encoder ① outputs $\mathbf{z}_e = [2.3, 1.8]$, then hits a zero-gradient wall at ② `argmin` lookup (red dashed box). Top banner ⑤ STE $\mathbf{z}_q^{\mathrm{STE}} = \mathbf{z}_e + \operatorname{sg}[\mathbf{z}_q - \mathbf{z}_e]$ acts as an overpass: forward it feeds exact $[2.0, 2.0]$ into decoder ④; backward it copies $\partial\mathcal{L}/\partial\mathbf{z}_q$ straight over the break ($\times 1$) back to encoder ①.
2. **Decode PyTorch's `.detach()` line in two steps**: Why does `z_q_ste = z_e + (z_q - z_e).detach()` preserve forward values while restoring gradients? Forward arithmetic cancels cleanly: $\mathbf{z}_e + (\mathbf{z}_q - \mathbf{z}_e) = \mathbf{z}_q$. Backward, stop-gradient $\operatorname{sg}[\cdot]$ zeroes the parentheses, leaving $\partial \mathbf{z}_e / \partial \mathbf{z}_e = \mathbf{I}$.
3. **Scan the three evolution cards below**: Card 1 revives dead codes with codebook/commitment losses or EMA resets; Card 2 injects angle and norm scaling into backpropagation via the **Rotation Trick**; Card 3 couples the entire table via **SimVQ** or drops lookup tables altogether via §3.2.4's implicit grids (FSQ / BSQ).

#### 1. VQ-VAE Element-Wise Analytical Gradients and Tug-of-War Losses (`E03-03`)

Nearest-neighbor lookup $k_t^*(\mathbf{z}_{e,t}) = \arg\min_k \|\mathbf{z}_{e,t} - \mathbf{e}_k\|_2^2$ is locally constant inside each Voronoi cell interior, so $\partial \mathbf{e}_{k_t^*}/\partial \mathbf{z}_{e,t} = \mathbf{0}$ almost everywhere.

STE replaces that zero Jacobian with $\partial \mathbf{z}_{q,t}^{\mathrm{STE}}/\partial \mathbf{z}_{e,t} = \mathbf{I}$ via the chain rule, updating only the encoder while leaving codebook $\mathbf{E}$ untouched. We therefore pair **codebook loss $\mathcal{L}_{\mathrm{cb}}$** and **commitment loss $\mathcal{L}_{\mathrm{cmt}}$**, averaging over all $TD$ entries of $\mathbf{Z}_e \in \mathbb{R}^{T \times D}$ and $\mathbf{E} \in \mathbb{R}^{V \times D}$:

$$\begin{aligned}
\mathbf{z}_{q,t}^{\mathrm{STE}} &= \mathbf{z}_{e,t} + \operatorname{sg}\!\left[\mathbf{z}_{q,t} - \mathbf{z}_{e,t}\right], \\
\mathcal{L}_{\mathrm{cb}} &= \frac{1}{TD}\sum_{t=1}^{T}\left\|\operatorname{sg}[\mathbf{z}_{e,t}] - \mathbf{e}_{k_t^*}\right\|_2^2, \qquad
\mathcal{L}_{\mathrm{cmt}} = \frac{\beta_{\mathrm{cmt}}}{TD}\sum_{t=1}^{T}\left\|\mathbf{z}_{e,t} - \operatorname{sg}[\mathbf{e}_{k_t^*}]\right\|_2^2, \\
\frac{\partial \mathcal{L}}{\partial \mathbf{z}_{e,t}} &= \frac{\partial \mathcal{L}_{\mathrm{rec}}}{\partial \mathbf{z}_{q,t}} + \frac{2\beta_{\mathrm{cmt}}}{TD}\left(\mathbf{z}_{e,t} - \mathbf{e}_{k_t^*}\right), \qquad
\frac{\partial \mathcal{L}_{\mathrm{cb}}}{\partial \mathbf{e}_k} = -\frac{2}{TD}\sum_{t:\, k_t^* = k}\left(\mathbf{z}_{e,t} - \mathbf{e}_k\right)
\end{aligned} \tag{3-5}$$

Stop-gradient isolation gives $\partial\mathcal{L}_{\mathrm{cb}}/\partial\mathbf{z}_{e,t}=\mathbf{0}$ and $\partial\mathcal{L}_{\mathrm{cmt}}/\partial\mathbf{e}_k=\mathbf{0}$, while SGD along $-\eta\partial\mathcal{L}_{\mathrm{cb}}/\partial\mathbf{e}_k$ moves each codeword toward the centroid of its assigned frames. Both extremes of $\beta_{\mathrm{cmt}}$ fail: $\beta_{\mathrm{cmt}}=0$ lets $\|\mathbf{z}_{e,t}\|_2$ drift unboundedly away from $\mathbf{e}_k$, whereas $\beta_{\mathrm{cmt}}\gg 1$ pins encoder outputs onto a single stationary codeword.

**Hand check**: Set $T=2, D=2, \beta_{\mathrm{cmt}}=0.25$, $\mathbf{z}_{e,0} = [1.2, -0.7]^\top$, $\mathbf{z}_{e,1} = [-0.8, 0.9]^\top$, and $\mathbf{e}_0 = [1, -1]^\top$, $\mathbf{e}_1 = [-1, 1]^\top$, $\mathbf{e}_2 = [0, 0]^\top$. Nearest neighbors hit `[0, 1]` with $0.0$ forward error. Squared norms $0.04+0.09=0.13$ and $0.04+0.01=0.05$ sum to $0.18$, giving $\mathcal{L}_{\mathrm{cb}} = 0.18/4 = \mathbf{0.045}$. The commitment partial on $z_{e,0,0}$ is $0.025$ (diff $2.75 \times 10^{-12}$); active codeword $\partial\mathcal{L}_{\mathrm{cb}}/\partial\mathbf{e}_0 = [-0.1, -0.15]^\top$, whereas dead $\partial\mathcal{L}_{\mathrm{cb}}/\partial\mathbf{e}_2 = [0, 0]^\top$.

#### 2. Diagnosing Codebook Collapse and EMA Dead-Code Reset (`E03-04`)

Look at the last line of Eq. (3-5): any codeword $\mathbf{e}_k$ initialized off-manifold that wins zero frames gets exact zero gradient and stays **permanently dead**. Monitor both **active utilization $U$** and **perplexity $\mathrm{PPL}$** from empirical batch hit rates $p_k$:

$$U = \frac{1}{V}\sum_{k=1}^{V}\mathbb{I}(p_k > 0), \qquad H = -\sum_{k:\, p_k > 0} p_k \ln p_k, \qquad \mathrm{PPL} = \exp(H) \in [1, V] \tag{3-6}$$

SoundStream and EnCodec apply online $k$-means EMA updates with a dead-code threshold $N_{\mathrm{dead}}$, respawning cold entries onto randomly sampled active encoder vectors:

$$\begin{aligned}
N_k^{(t)} &= \gamma N_k^{(t-1)} + (1 - \gamma)\, n_k^{(t)}, \qquad \mathbf{m}_k^{(t)} = \gamma \mathbf{m}_k^{(t-1)} + (1 - \gamma)\sum_{i:\, k_i^* = k} \mathbf{z}_{e,i}, \\
\tilde{N}_k^{(t)} &= \frac{N_k^{(t)} + \varepsilon}{N_{\mathrm{tot}}^{(t)} + V\varepsilon}\, N_{\mathrm{tot}}^{(t)}, \qquad \mathbf{e}_k^{(t)} = \frac{\mathbf{m}_k^{(t)}}{\max(\tilde{N}_k^{(t)}, \varepsilon)}, \qquad N_k^{(t)} < N_{\mathrm{dead}} \implies \mathbf{e}_k^{(t)} \leftarrow \mathbf{z}_{e, r_k}
\end{aligned} \tag{3-7}$$

EMA drops $\mathcal{L}_{\mathrm{cb}}$ (keeping only $\mathcal{L}_{\mathrm{cmt}}$) and tracks an exponentially weighted centroid over an effective window of $1/(1-\gamma)$ steps ($\gamma=0.99 \Rightarrow 100$ batches; $\gamma\to 0$ gives noisy batch $k$-means; $\gamma\to 1$ freezes the table). Laplace smoothing preserves total mass $\sum_k \tilde{N}_k = N_{\mathrm{tot}}$, tracks $N_k$ when active ($N_k\gg\varepsilon$), and floors dead entries ($N_k=0$) at $\approx\varepsilon>0$ to avoid `0/0`.

One critical implementation detail: respawning $\mathbf{e}_k \leftarrow \mathbf{z}_{e, r_k}$ must simultaneously reset $N_k^{(t)} \leftarrow \max(N_{\mathrm{dead}}, 1)$ and $\mathbf{m}_k^{(t)} \leftarrow N_k^{(t)}\mathbf{z}_{e, r_k}$, otherwise the next $\mathbf{m}_k/\tilde{N}_k$ snaps the code back to its stale state. For example, at $\gamma=0.8, N_{\mathrm{dead}}=1.5$, when count $1.8$ decays to $1.44<1.5$, resetting $N_k=1.5$ and $\mathbf{m}_k=1.5\mathbf{z}_{e,r_k}$ keeps $\mathbf{m}_k/N_k=\mathbf{z}_{e,r_k}$. In `E03-04` ($V=32, D=4$), naive lookup hits $4/32$ ($U=\mathbf{0.125}$, $\mathrm{PPL}=\mathbf{3.595}$); $4$ reset rounds ($33$ resets) lift utilization to **$1.0$** and perplexity to **$29.021$** (Figure 15).

#### 3. SimVQ: Coupling Every Codeword by Rotating the Whole Board (`E03-05`)

Can one linear layer end isolated codeword updates without heuristic resets? **SimVQ** (ICCV 2025, `arXiv:2411.02038`) **freezes** a random basis $\mathbf{C} \in \mathbb{R}^{V \times D_c}$ and trains a single shared matrix $\mathbf{W} \in \mathbb{R}^{D_c \times D}$ to form $\mathbf{C}_{\mathrm{eff}} = \mathbf{C}\mathbf{W}$.

Picture standard VQ as nudging one chess piece at a time, whereas SimVQ glues all pieces onto one clear sheet and moves the entire sheet $\mathbf{W}$! Writing $\mathbf{G}_{\mathrm{eff}} = \frac{\partial \mathcal{L}}{\partial \mathbf{C}_{\mathrm{eff}}}$:

$$\mathbf{C}_{\mathrm{eff}} = \mathbf{C}\mathbf{W}, \qquad \frac{\partial \mathcal{L}}{\partial \mathbf{W}} = \mathbf{C}^\top \mathbf{G}_{\mathrm{eff}}, \qquad \Delta \mathbf{C}_{\mathrm{eff}} = \mathbf{C}\left(\mathbf{W} - \eta \frac{\partial \mathcal{L}}{\partial \mathbf{W}}\right) - \mathbf{C}\mathbf{W} = -\eta\left(\mathbf{C}\mathbf{C}^\top\right)\mathbf{G}_{\mathrm{eff}} \tag{3-8}$$

When **just 1 codeword** receives a nonzero gradient, the corresponding column of $\mathbf{C}\mathbf{C}^\top$ determines which entries move under the update above. All $V$ effective entries move only if every element in that column is nonzero (`E03-05`: direct VQ moves `1`, SimVQ moves all **`16/16`**; setting $\mathbf{C} = \mathbf{I}_V$ collapses back to standard VQ). Complementarily, **IBQ** (`arXiv:2412.02692`) backpropagates through soft distributions over the entire vocabulary.

#### 4. Rotation Trick: Angle- and Norm-Preserving Gradient Transport (`E03-06`)

**2D geometry first (Figure 98, Card 2)**: Suppose the encoder outputs east-pointing $\mathbf{z}_e = [2.0, 0]$ and snaps to north-pointing $\mathbf{z}_q = [0, 1.5]$ ($+90^\circ$ rotation, $0.75\times$ scaling). Now an eastward upstream gradient $\mathbf{g} = [1.0, 0]$ arrives. A direct gradient descent step on $\mathbf{z}_q$ would move west, along $-\mathbf{g}$.

Standard STE copies $[1.0, 0]$ straight onto $\mathbf{z}_e$, so a small gradient descent step directly on $\mathbf{z}_e$ would move it west and shorten it. The **Rotation Trick** (ICLR 2025, `arXiv:2410.06424`) builds orthogonal rotation $\mathbf{R}$ and scalar $\lambda$ so $\mathbf{z}_q = \lambda\mathbf{R}\mathbf{z}_e$ holds identically, stops gradients through $\lambda\mathbf{R}$, and transports gradients via $\lambda\mathbf{R}^\top$—rotating $[1.0, 0]$ clockwise by $90^\circ$ to $[0, -0.75]$. A gradient descent step directly on $\mathbf{z}_e$ would therefore move north.

Write unit vectors $\hat{\mathbf{z}}_e = \mathbf{z}_e / \|\mathbf{z}_e\|_2$, $\hat{\mathbf{z}}_q = \mathbf{z}_q / \|\mathbf{z}_q\|_2$, and bisector $\hat{\mathbf{r}} = \frac{\hat{\mathbf{z}}_e + \hat{\mathbf{z}}_q}{\|\hat{\mathbf{z}}_e + \hat{\mathbf{z}}_q\|_2}$.

In the antipodal limit $\hat{\mathbf{z}}_q = -\hat{\mathbf{z}}_e$ ($D \ge 2$), pick any unit $\hat{\mathbf{u}} \perp \hat{\mathbf{z}}_e$ and set $\mathbf{R} = \mathbf{I} - 2\hat{\mathbf{z}}_e\hat{\mathbf{z}}_e^\top - 2\hat{\mathbf{u}}\hat{\mathbf{u}}^\top \in \mathrm{SO}(D)$. In general, two Householder reflections give:

$$\begin{aligned}
\lambda &= \frac{\|\mathbf{z}_q\|_2}{\|\mathbf{z}_e\|_2}, \qquad \mathbf{R} = \mathbf{I} - 2\hat{\mathbf{r}}\hat{\mathbf{r}}^\top + 2\hat{\mathbf{z}}_q\hat{\mathbf{z}}_e^\top, \\
\mathbf{z}_q^{\mathrm{rot}} &= \operatorname{sg}\!\left[\lambda \mathbf{R}\right]\mathbf{z}_e, \qquad \frac{\partial \mathcal{L}}{\partial \mathbf{z}_e} = \left(\lambda \mathbf{R}\right)^\top \frac{\partial \mathcal{L}}{\partial \mathbf{z}_q} = \lambda \mathbf{R}^\top \frac{\partial \mathcal{L}}{\partial \mathbf{z}_q}
\end{aligned} \tag{3-9}$$

**Zero-skip proof**: Let $c = \hat{\mathbf{z}}_e^\top \hat{\mathbf{z}}_q$, so $\|\hat{\mathbf{z}}_e + \hat{\mathbf{z}}_q\|_2^2 = 2(1 + c)$ and $\hat{\mathbf{r}}^\top \hat{\mathbf{z}}_e = \hat{\mathbf{r}}^\top \hat{\mathbf{z}}_q = \sqrt{(1 + c)/2}$. Expanding $\mathbf{R}\hat{\mathbf{z}}_e$ and $\mathbf{R}^\top \mathbf{R}$:

$$\begin{aligned}
\mathbf{R}\hat{\mathbf{z}}_e &= \hat{\mathbf{z}}_e - 2\left(\hat{\mathbf{r}}^\top \hat{\mathbf{z}}_e\right)\hat{\mathbf{r}} + 2\hat{\mathbf{z}}_q\left(\hat{\mathbf{z}}_e^\top \hat{\mathbf{z}}_e\right) = \hat{\mathbf{z}}_e - (\hat{\mathbf{z}}_e + \hat{\mathbf{z}}_q) + 2\hat{\mathbf{z}}_q = \hat{\mathbf{z}}_q, \\
\mathbf{R}^\top \mathbf{R} &= \left(\mathbf{I} - 2\hat{\mathbf{r}}\hat{\mathbf{r}}^\top + 2\hat{\mathbf{z}}_e\hat{\mathbf{z}}_q^\top\right)\left(\mathbf{I} - 2\hat{\mathbf{r}}\hat{\mathbf{r}}^\top + 2\hat{\mathbf{z}}_q\hat{\mathbf{z}}_e^\top\right) \\
&= \mathbf{I} + 2\hat{\mathbf{z}}_e\hat{\mathbf{z}}_q^\top + 2\hat{\mathbf{z}}_q\hat{\mathbf{z}}_e^\top - 4(\hat{\mathbf{r}}^\top\hat{\mathbf{z}}_q)\hat{\mathbf{r}}\hat{\mathbf{z}}_e^\top - 4(\hat{\mathbf{z}}_q^\top\hat{\mathbf{r}})\hat{\mathbf{z}}_e\hat{\mathbf{r}}^\top + 4\hat{\mathbf{z}}_e\hat{\mathbf{z}}_e^\top \\
&= \mathbf{I} + 2\hat{\mathbf{z}}_e\hat{\mathbf{z}}_q^\top + 2\hat{\mathbf{z}}_q\hat{\mathbf{z}}_e^\top - 2(\hat{\mathbf{z}}_e + \hat{\mathbf{z}}_q)\hat{\mathbf{z}}_e^\top - 2\hat{\mathbf{z}}_e(\hat{\mathbf{z}}_e + \hat{\mathbf{z}}_q)^\top + 4\hat{\mathbf{z}}_e\hat{\mathbf{z}}_e^\top = \mathbf{I}
\end{aligned} \tag{3-10}$$

When $\mathbf{z}_e = \mathbf{z}_q$, $\lambda = 1$ and $\mathbf{R} = \mathbf{I}$, collapsing back to standard STE. `E03-06` verifies orthogonality and forward errors of **$4.44 \times 10^{-16}$** on `[2.0, 0, 0]` vs. `[0, 1.5, 0]`, with backward gradient exact **`[0.0, -0.75, 0.0]`**.

> **Intuition for Eq. (3-9): Periscope Double-Mirror Reflection & $2\times 2$ Hand-Worked Check (paired with Fig. 98, Card 2)**
>
> Why write Eq. (3-9) as $\mathbf{R} = \mathbf{I} - 2\hat{\mathbf{r}}\hat{\mathbf{r}}^\top + 2\hat{\mathbf{z}}_q\hat{\mathbf{z}}_e^\top$ instead of an $O(D^3)$ matrix exponential or Givens/SVD? Because in any $D$-dimensional space, **two mirror reflections equal one planar rotation**, computed with only $O(D)$ vector dot products:
> 1. **Mirror 1 (hyperplane perpendicular to bisector $\mathbf{H}_1 = \mathbf{I} - 2\hat{\mathbf{r}}\hat{\mathbf{r}}^\top$)**: reflects $\hat{\mathbf{z}}_e$ onto $-\hat{\mathbf{z}}_q$ while leaving every direction orthogonal to $\operatorname{span}(\hat{\mathbf{z}}_e, \hat{\mathbf{z}}_q)$ untouched;
> 2. **Mirror 2 (hyperplane perpendicular to $\hat{\mathbf{z}}_q$, $\mathbf{H}_2 = \mathbf{I} - 2\hat{\mathbf{z}}_q\hat{\mathbf{z}}_q^\top$)**: flips $-\hat{\mathbf{z}}_q$ back to $+\hat{\mathbf{z}}_q$. Multiplying them gives $\mathbf{H}_2\mathbf{H}_1 = (\mathbf{I}-2\hat{\mathbf{z}}_q\hat{\mathbf{z}}_q^\top)(\mathbf{I}-2\hat{\mathbf{r}}\hat{\mathbf{r}}^\top) = \mathbf{I} - 2\hat{\mathbf{r}}\hat{\mathbf{r}}^\top - 2\hat{\mathbf{z}}_q\hat{\mathbf{z}}_q^\top + 2\hat{\mathbf{z}}_q(\hat{\mathbf{z}}_e + \hat{\mathbf{z}}_q)^\top = \mathbf{I} - 2\hat{\mathbf{r}}\hat{\mathbf{r}}^\top + 2\hat{\mathbf{z}}_q\hat{\mathbf{z}}_e^\top$, reproducing Eq. (3-9) identically.
> 3. **$2\times 2$ hand check ($\theta = 90^\circ, \lambda = 0.75$)**: with $\mathbf{z}_e = [2.0, 0]^\top$ ($\hat{\mathbf{z}}_e = [1, 0]^\top$), $\mathbf{z}_q = [0, 1.5]^\top$ ($\hat{\mathbf{z}}_q = [0, 1]^\top$), and $45^\circ$ bisector $\hat{\mathbf{r}} = [1/\sqrt{2}, 1/\sqrt{2}]^\top$, we get $\mathbf{H}_1 = \begin{bmatrix}0 & -1\\-1 & 0\end{bmatrix}$ ($[1,0]^\top \mapsto [0,-1]^\top$), $\mathbf{H}_2 = \begin{bmatrix}1 & 0\\0 & -1\end{bmatrix}$ ($[0,-1]^\top \mapsto [0,1]^\top$), and $\mathbf{R} = \mathbf{H}_2\mathbf{H}_1 = \begin{bmatrix}0 & -1\\1 & 0\end{bmatrix}$ (exact $+90^\circ$ counter-clockwise rotation). Given an eastward downstream gradient $\mathbf{g}_q = [1.0, 0]^\top$, naive STE passes $[1.0, 0]^\top$ (**radial shrinkage** changing only $\|\mathbf{z}_e\|_2$ with zero rotation), whereas the Rotation Trick passes $\lambda\mathbf{R}^\top\mathbf{g}_q = 0.75[0, -1]^\top = [0, -0.75]^\top$ (**tangential clockwise torque** rotating $\mathbf{z}_e$ while preserving norm ratio).

**Table 3-0: Engineering Decision Matrix Across the Four Vector-Quantization Schools**

| Quantization School | Codebook Parameters & Backward Channel | Large-Vocab Utilization ($V \ge 4096$) | Primary Engineering Fit | Core Failure Boundary |
|---|---|---|---|---|
| **VQ + EMA + Dead-Code Restart** | Explicit learnable matrix + identity STE (radial shift only, zero angular torque) | Medium (relies on dead-code threshold restarts and $\ell_2$ normalization) | Small/medium multi-stage RVQ (EnCodec / DAC, $V \le 1024$) | Without restarts, high-$D$ large codebooks often collapse below $25\%$ within thousands of steps |
| **SimVQ (Frozen Basis + LinearProj)** | Frozen random basis $\mathbf{C}_0$ + learnable $\mathbf{W}$ (gradients move all entries jointly) | High (near $100\%$ utilization without isolated dead vectors) | Large single-codebook speech tokenizers ($V = 8192\text{--}65536$) | Rank collapse in $\mathbf{W}$ shrinks effective capacity unless regularized |
| **FSQ / BSQ (Codebook-Free Grid)** | Zero codebook parameters; bounded per-axis rounding or hyperspherical binary sign + STE | Very high (regular hypercube/hypersphere lattice fills space symmetrically) | Zero-collapse, memory-frugal large-scale AR acoustic tokenizers | Rigid lattice geometry constrains per-stage flexibility at ultra-low bitrates |
| **Rotation Trick** | Double-Householder rotation + norm scaling $\lambda\mathbf{R}^\top\mathbf{g}_q$ (injects tangential torque) | High (preserves encoder–codeword angular curvature) | High-fidelity single/few-stage waveform or latent codec fine-tuning | Requires numerical fallback guards near $\|\mathbf{z}_e\|_2 \to 0$ or antipodal $\hat{\mathbf{z}}_e \approx -\hat{\mathbf{z}}_q$ |

> **Section Failure Boundary**: Multi-discriminator training without gradient balancing and with excessive adversarial weight can induce high-frequency hiss; naive VQ at large vocabulary sizes ($V \ge 4096$) without EMA resets, SimVQ, or spherical normalization routinely collapses below $25\%$ utilization within thousands of steps.

---

<a name="sec-3-2"></a>

## 3.2 Acoustic Codec Taxonomy: RVQ, Quantizer Dropout, and Lookup-Free Scalar Quantization

Once gradient flow works, the next bottleneck is **single-codebook capacity**: Representing a 512D speech frame losslessly with one table would require an astronomical vocabulary ($10^9+$ entries). Acoustic codecs solve this via two complementary paths: **multi-stage residual relays (RVQ)** or **lookup-free implicit integer grids (FSQ / LFQ / BSQ)**.

<a name="sec-3-2-1"></a>

### 3.2.1 Discrete Bitrate Arithmetic, Tensor Axis Bridging, and Multi-Stage RVQ Decay

Given sampling rate $f_s$ and cumulative stride $S$, the frame rate is $f_r = f_s / S$. Emitting $Q$ codebooks of sizes $V_q$ per frame produces decimal bitrate $R$ (in `bps`, $1\ \mathrm{kbps} = 1{,}000\ \mathrm{bps}$):

$$f_r = \frac{f_s}{S}, \qquad R = f_r \sum_{q=1}^{Q} \log_2(V_q)\ \mathrm{bps} \tag{3-11}$$

The three knobs $(f_r, Q, V_q)$ in Eq. (3-11) carry distinct costs: doubling $V_q$ adds only $+1$ bit/frame ($\log_2 V_q$) while doubling the LM softmax size, whereas doubling $Q$ or $f_r$ scales bitrate and LLM token cost linearly.

**Tensor axis bridging tip**: LLM training pipelines expect time-first layout `(B, T, Q)`, whereas official EnCodec, DAC, and Mimi encoders often return codebook-first `(B, Q, T)`. Our helper `swap_time_codebook_axes` in `vq_rvq_fsq.py` transposes explicitly so codebook axes are never fed into temporal attention.

**Hand-work a 3-stage 2D RVQ to see "decimal-digit refinement"**. Instead of one giant table, approximate $\mathbf{z}_e = [3.7, -2.4]$ with $3$ tiny relay tables from coarse to fine:

- **Stage 1 (coarse skeleton)**: Pick nearest entry $\mathbf{q}_1 = [3.0, -2.0]$ from table 1, leaving **residual** $\mathbf{r}_1 = \mathbf{z}_e - \mathbf{q}_1 = [0.7, -0.4]$.
- **Stage 2 (medium detail)**: Quantize $\mathbf{r}_1$ with table 2 to $\mathbf{q}_2 = [0.5, -0.5]$, leaving $\mathbf{r}_2 = \mathbf{r}_1 - \mathbf{q}_2 = [0.2, 0.1]$.
- **Stage 3 (fine tail)**: Quantize $\mathbf{r}_2$ with table 3 to $\mathbf{q}_3 = [0.2, 0.1]$, driving residual to zero! Summing $\mathbf{q}_1 + \mathbf{q}_2 + \mathbf{q}_3 = [3.7, -2.4]$ recovers the vector cleanly.

**Residual Vector Quantization (RVQ)** multiplies expressive power exponentially across tiny tables: $8$ tables of $V = 1{,}024$ store only $8{,}192$ vectors yet represent $2^{80}$ states. Pairing RVQ with **Quantizer Dropout**—sampling a random truncation depth $Q_{\mathrm{drop}} \sim \mathcal{U}\{1, \dots, Q\}$ per example—forces stage 1 to carry the main skeleton and higher stages to hold fine residuals:

$$\begin{aligned}
\mathbf{r}_0 &= \mathbf{z}_e, \qquad \mathbf{q}_q = \mathcal{Q}_q(\mathbf{r}_{q-1}), \qquad \mathbf{r}_q = \mathbf{r}_{q-1} - \mathbf{q}_q, \\
\hat{\mathbf{z}}_{1:Q_{\mathrm{drop}}} &= \sum_{q=1}^{Q_{\mathrm{drop}}}\mathbf{q}_q, \qquad \mathrm{SNR}_q = 10\log_{10}\frac{\mathbb{E}[\|\mathbf{z}_e\|_2^2]}{\mathbb{E}[\|\mathbf{r}_q\|_2^2]}
\end{aligned} \tag{3-12}$$

> **Interactive Lab ([Lab 1](../assets/readme/lab/lab01_mel_rvq_codec.html?lang=en))**: Open **Lab 1** now and drag the RVQ depth slider from $Q=1$ to $Q=8$. Watch residual energy bars decay stage by stage while auditioning how spectral detail returns across bitrates!

During training, Quantizer Dropout optimizes the nested prefix objective $\frac{1}{Q}\sum_{q=1}^Q \mathcal{L}(\hat{\mathbf{z}}_{1:q}, \mathbf{z}_e)$, making every prefix independently decodable. When residual energy decays geometrically ($\mathbb{E}[\|\mathbf{r}_q\|_2^2] \approx \rho^q \mathbb{E}[\|\mathbf{z}_e\|_2^2]$), Eq. (3-12) yields linear dB growth $\mathrm{SNR}_q \approx -10 q \log_{10}\rho$.

Under high-rate Shannon–Gersho scaling $\rho \propto 2^{-2(\log_2 V)/D}$, isotropic $D=8, K=8$ ($3$ bits) gives $6.02 \times 3/8 \approx \mathbf{2.26\ \mathrm{dB/stage}}$, matching `E03-08`'s measured **`[2.256, 4.482, 8.975, 18.116]` dB** at $Q=1, 2, 4, 8$ (with exact stage-4 truncation equivalence).

![Figure 14: Geometric decay of RVQ residual energy across codebook depth and diminishing marginal SNR gains](../figures_en/fig14_ch03_rvq_residual_decay.png)

**Three Steps to Read Figure 14** ($25\ \mathrm{Hz}, K=8$, $75\ \mathrm{bps}$/stage on four-vowel log-Mel latents):

1. **Read panel (a)'s log percentage axis**: Residual energy $\|\mathbf{r}_q\|_2^2 / \|\mathbf{z}\|_2^2$ tracks the gray geometric envelope ($\rho = 0.63$ per stage) from ~30% down to $1.2\%$, confirming exponential residual convergence.
2. **Use the dual y-axes in panel (b)**: The blue curve (left axis) tracks cumulative SNR climbing from `5.4` to `19.4 dB`, while teal bars (right axis) show marginal gain $\Delta\mathrm{SNR}_q$. Stages $1$ and $2$ deliver $+5.4$ and $+4.4\ \mathrm{dB}$ (**$51\%$** of total gain!), while stages $4\text{–}8$ taper to ~$+1.4\ \mathrm{dB}$ each.
3. **Compare Figure 14 against `E03-08`**: Real speech frames are strongly correlated with steep leading PCA eigenvalues, so stages 1–2 capture $51\%$ of Figure 14's gain; `E03-08` tests isotropic white Gaussian vectors, matching the uniform ~$+2.26\ \mathrm{dB/stage}$ slope above.

<a name="sec-3-2-2"></a>

### 3.2.2 Acoustic Codec Evolution: SoundStream, EnCodec, DAC, and Grouped / Multi-Scale Topologies

Follow the bottleneck chain **"causal baseline $\to$ spherical anti-collapse $\to$ single-codebook slimming $\to$ lookup-free grids"** to navigate acoustic codecs:

- **Gen-1 anchors: SoundStream (`2107.03312`) and EnCodec (`2210.13438`)**. Established the **SEANet + RVQ + Quantizer Dropout + multi-discriminator GAN** template (**SEANet** pairs causal strided downsampling and dilated residual blocks with a mirrored transposed-conv decoder). EnCodec 24 kHz mono is strictly causal with strides $(2,4,5,8) \Rightarrow S = 320$ ($75\ \mathrm{Hz}$, $13.33\ \mathrm{ms}$/frame), 2-layer LSTM, and $V=1{,}024$ over $Q \in \{2,\dots,32\}$ ($1.5\text{–}24\ \mathrm{kbps}$; its **48 kHz stereo version is non-causal**), yet needs ~$6\ \mathrm{kbps}$ for crispness and risks deep-stage collapse.
- **Gen-2 high-fidelity anchor: Descript Audio Codec (DAC, `2306.06546`)**. Its 44.1 kHz general-audio model uses strides $(2,4,8,8) = 512$ ($86.13\ \mathrm{Hz}$, $Q=9, V=1024$, ~$7.75\text{–}8.0\ \mathrm{kbps}$) and drives utilization near $100\%$ via BigVGAN Snake activations (§3.5.1), stronger discriminators, and **factorized $\ell_2$-normalized codebooks** from **ViT-VQGAN** (`2110.04627`).

**Deriving DAC's spherical identity and scale invariance (`E03-07`)**: Project features into a low-dimensional space ($d_c = 8$) via $\mathbf{W}_{\mathrm{in}} \in \mathbb{R}^{D \times d_c}$, then normalize both $\mathbf{u}_t = \mathbf{z}_{e,t}\mathbf{W}_{\mathrm{in}}$ and codewords $\mathbf{e}_k$ onto the unit sphere $\mathbb{S}^{d_c-1}$:

$$\hat{\mathbf{u}}_t = \frac{\mathbf{u}_t}{\|\mathbf{u}_t\|_2}, \qquad \hat{\mathbf{e}}_k = \frac{\mathbf{e}_k}{\|\mathbf{e}_k\|_2}, \qquad \|\hat{\mathbf{u}}_t - \hat{\mathbf{e}}_k\|_2^2 = \|\hat{\mathbf{u}}_t\|_2^2 + \|\hat{\mathbf{e}}_k\|_2^2 - 2\langle \hat{\mathbf{u}}_t, \hat{\mathbf{e}}_k \rangle = 2 - 2\langle \hat{\mathbf{u}}_t, \hat{\mathbf{e}}_k \rangle \tag{3-13}$$

Euclidean nearest-neighbor search becomes exact cosine maximization, making discrete indices invariant to $5\times$ input scaling (`E03-07` verifies $8.88 \times 10^{-16}$ identity error). Yet DAC exposes a clear trade-off for language modeling: **9 high-rate codebooks burden autoregressive LLMs, whereas truncating to $1\ \mathrm{kbps}$ drops `PESQ-WB` from `2.59` to `1.25`**.

Four specialized extensions broadened codebook depth and bandwidth, including HiFi-Codec's channel-grouped GRVQ:

$$\mathbf{z}_e = \left[\mathbf{z}_e^{(1)},\, \dots,\, \mathbf{z}_e^{(G)}\right], \qquad \hat{\mathbf{z}}_e^{(g)} = \sum_{q=1}^{Q'} \mathcal{Q}_{g,q}\!\left(\mathbf{r}_{q-1}^{(g)}\right), \qquad \hat{\mathbf{z}}_e = \left[\hat{\mathbf{z}}_e^{(1)},\, \dots,\, \hat{\mathbf{z}}_e^{(G)}\right] \tag{3-14}$$

| Acoustic Extension | Core Topological Highlight | Rate / Bandwidth / Bitrate |
|---|---|---|
| **HiFi-Codec (`2305.02765`)** | Channel-grouped parallel shallow GRVQ (Eq. 3-14) | 50 Hz / 16 kHz / $2.0\ \mathrm{kbps}$ |
| **APCodec / APCodec+ (`2402.10533`)** | Parallel ConvNeXt v2 amplitude + phase spectra + iSTFT | 150 Hz / 48 kHz / $4.5\text{–}6.0\ \mathrm{kbps}$ |
| **SNAC (`2410.14411`)** | Multi-scale temporal RVQ (12 / 23 / 47 Hz) | Mixed rates / 24 kHz / $0.98\ \mathrm{kbps}$ |
| **FlowDec / Oobleck VAE** | Few-step CFM postfilter (48k discrete) / stereo continuous VAE | 48 kHz discrete / 44.1 kHz continuous (Ch. 8, 17) |

<a name="sec-3-2-3"></a>

### 3.2.3 The Single-Codebook Wave: WavTokenizer, BigCodec, and Single-Codec

To avoid multi-codebook flattening or delay patterns inside an LLM (Chapter 6), three architectures proved **single-codebook ($Q=1$)** codecs work below $1.1\ \mathrm{kbps}$:

1. **WavTokenizer (`2408.16532`)**: Single codebook ($Q=1, V=4{,}096$) with a Vocos-style attention iSTFT decoder on 24 kHz audio at $40\ \mathrm{Hz}$ ($0.48\ \mathrm{kbps}$) or $75\ \mathrm{Hz}$ ($0.90\ \mathrm{kbps}$), scoring LibriTTS `UTMOS` $4.02 / 4.26$.
2. **BigCodec (`2409.05377`)**. This $159\ \mathrm{M}$-parameter model uses a two-layer unidirectional LSTM in the encoder. Its single codebook ($Q=1,V=8{,}192,80\ \mathrm{Hz}$) gives a nominal bitrate of $1.04\ \mathrm{kbps}$. `PESQ-WB` reached **$2.68$** on 2,620 LibriSpeech test-clean utterances. On 10 randomly selected utterances, 29 retained listeners gave BigCodec and $6\ \mathrm{kbps}$ EnCodec mean `MUSHRA` scores of **$92.33\pm1.29$** and $70.11\pm2.32$, respectively, with $95\%$ confidence intervals.
3. **Single-Codec (`2406.07422`)**: Strips timbre with a global speaker encoder; stride $1{,}024$ at 24 kHz gives $23.4375\ \mathrm{Hz}$ and $V=8{,}192$ ($13\ \mathrm{bit}$), reaching **$304.6875\ \mathrm{bps}$** (`E03-11`).

<a name="sec-3-2-4"></a>

### 3.2.4 Lookup-Free Implicit Scalar Quantization (FSQ, LFQ, BSQ) and NeuCodec

EMA resets and SimVQ both keep an explicit lookup table. An alternative maps each scalar to a bounded interval and rounds it onto a fixed grid. This removes learned codebook vectors. The encoder can still concentrate inputs on just a few grid points.

#### 1. Finite Scalar Quantization (FSQ, `arXiv:2309.15505`) and Two Must-Know Hand Checks

**Check 1 — Odd vs. even level grids.** For odd $L_j=3$ ($h_j=1.0$), calling `round(u_j)` on $u_j\in(-1,1)$ hits all three levels `{-1, 0, 1}` at thresholds $\pm 0.5$, matching `round(u_j+1)-1` identically. For even $L_j=4$ ($h_j=1.5$), `round(u_j)` on $(-1.5,1.5)$ yields only `-1, 0, 1` (losing 1 level due to open endpoints); shifting first via `round(u_j + 1.5)` produces `0, 1, 2, 3`, mapping cleanly to `-1, -1/3, 1/3, 1`.

Uniform and Gaussian inputs behave differently on $(0,3)$. With thresholds $0.5, 1.5, 2.5$ (bin widths $0.5, 1, 1, 0.5$), uniform $u_j$ assigns $1/6$ to outer levels and $1/3$ to inner levels. For $z_j \sim \mathcal{N}(0,1)$ under $\tanh$, outer thresholds $u_j=\pm 1 \Leftrightarrow z_j=\pm\operatorname{arctanh}(2/3)\approx\pm 0.805$ yield balanced $\approx 21\%/29\%/29\%/21\%$ occupancies. Moreover, the STE derivative $\partial(u_j/h_j)/\partial z_j = \operatorname{sech}^2(z_j) \to 0$ at large $|z_j|$ acts as an **implicit commitment regularizer**, explaining why FSQ needs neither $\mathcal{L}_{\mathrm{cb}}$ nor $\mathcal{L}_{\mathrm{cmt}}$.

**Check 2 — 3D mixed-radix round-trip**: Set per-axis levels $L = [3, 4, 3]$ for implicit vocabulary $V = 3 \times 4 \times 3 = 36$ (zero table weights!). If one frame rounds to $\mathbf{d} = (2, 1, 2)$:

- **Encode to one integer ID**: Multiply each digit by trailing radices: $I = 2 \times (4 \times 3) + 1 \times 3 + 2 = 24 + 3 + 2 = \mathbf{29}$.
- **Decode back losslessly**: $29 \bmod 3 = 2$ (quotient $9$), $9 \bmod 4 = 1$ (quotient $2$), $2 \bmod 3 = 2 \implies$ exact `(2, 1, 2)`!

Writing this parity-unified shift, STE gradient bridge, and mixed-radix bijection generally:

$$\begin{aligned}
u_j &= h_j \tanh(z_j) \in (-h_j,\, +h_j), \qquad
d_j = \operatorname{clip}\!\left(\operatorname{round}(u_j + h_j),\; 0,\; L_j - 1\right), \\
\hat{z}_j &= \frac{d_j - h_j}{h_j} \in [-1, +1], \qquad
\hat{z}_j^{\mathrm{STE}} = \frac{u_j}{h_j} + \operatorname{sg}\!\left[\hat{z}_j - \frac{u_j}{h_j}\right], \\
I &= \sum_{j=1}^{d_{\mathrm{fsq}}} d_j \prod_{r = j+1}^{d_{\mathrm{fsq}}} L_r, \qquad V_{\mathrm{FSQ}} = \prod_{j=1}^{d_{\mathrm{fsq}}} L_j
\end{aligned} \tag{3-15}$$

`E03-09` verifies exact **$0.0$** round-trip error. Representative models include **LFSC** (`2409.12117`, $21.5\ \mathrm{Hz}$) and **Stable Codec** (`2411.19842`, $25\ \mathrm{Hz}, [6]^6$).

For commercially clean data, **NeuCodec** (`arXiv:2509.09550`, Apache-2.0) ingests fixed **$16\ \mathrm{kHz}$ input** (decoding to $24\ \mathrm{kHz}$) at $50\ \mathrm{Hz}$ with 8D `[4]*8`, giving $V = 4^8 = \mathbf{65{,}536}$ ($16\ \mathrm{bits/frame}$) and exact bitrate **$800.0\ \mathrm{bps}$**. Against $16\ \mathrm{kHz}$ 16-bit PCM ($16{,}000 \times 16 = 256{,}000\ \mathrm{bps}$), compression is $256{,}000 / 800 = \mathbf{320\times}$ (`E03-09`), with a 42M distilled encoder at RTF $0.003$.

Keep two FSQ failure boundaries and one cross-repo detail in mind: overly large $\prod L_j$ bloats the LLM softmax head, and if $u_j = h_j\tanh(z_j)$ contracts inside any single width-$1$ rounding cell—such as $(-0.5, 0.5)$ around the center code for odd $L_j$—frames still collapse onto one code. Also, Eq. (3-15) uses big-endian weights whereas `neuphonic/neucodec` (`vector-quantize-pytorch`) uses even-level pre-shifting with a **little-endian** basis $\sum_{j=1}^8 d_j 4^{j-1}$—align endianness when matching upstream token IDs.

#### 2. Lookup-Free Quantization (LFQ, `arXiv:2310.05737`) and Two-Term Entropy Tug-of-War

Setting $L_j = 2$ yields binary **LFQ**: $\hat{\mathbf{z}} = \operatorname{sign}(\mathbf{z}) \in \{-1, +1\}^d$ ($V = 2^d$), with bit probability $P(b_j=1\mid z_j) = \sigma(2z_j / T_{\mathrm{temp}})$. Two opposing entropy terms keep codes healthy—the first lowers per-frame uncertainty (forcing **decisive assignment**), while the second raises batch marginal entropy (forcing **balanced usage across all codes**):

$$\mathcal{L}_{\mathrm{ent}} = \underbrace{\mathbb{E}_{\mathbf{z}}\!\left[H\!\left(q(c \mid \mathbf{z})\right)\right]}_{\text{sample certainty}} - \gamma\, \underbrace{H\!\left(\mathbb{E}_{\mathbf{z}}\!\left[q(c \mid \mathbf{z})\right]\right)}_{\text{batch diversity}} \tag{3-16}$$

#### 3. Binary Spherical Quantization (BSQ, `arXiv:2406.07548`) and Unit-Circle Worst-Angle Intuition

Unbounded LFQ norms can let quantization error blow up. **BSQ** first projects onto the unit sphere $\mathbf{u} = \mathbf{z}/\|\mathbf{z}\|_2$, then signs onto inscribed hypercube corners $\hat{\mathbf{u}} = \frac{1}{\sqrt{d}}\operatorname{sign}(\mathbf{u})$. A zero vector has no direction. The teaching code rejects norms below $10^{-8}$ by default. Clamping the denominator instead could leave the projection inside the sphere and invalidate the bound. For an individual zero coordinate, this example takes the positive sign.

Picture the 2D unit circle's worst case: when $\mathbf{u} = (1, 0)$ points along an axis, it sits $45^\circ$ from the nearest corner $(\pm\frac{1}{\sqrt{2}}, \pm\frac{1}{\sqrt{2}})$, minimizing $\|\mathbf{u}\|_1 = 1$. Since $\|\mathbf{u}\|_1 \ge \|\mathbf{u}\|_2 = 1$, squared error obeys a tight upper bound:

$$\hat{\mathbf{u}} = \frac{1}{\sqrt{d}}\operatorname{sign}\!\left(\frac{\mathbf{z}}{\|\mathbf{z}\|_2}\right), \qquad \|\mathbf{u} - \hat{\mathbf{u}}\|_2^2 = 2 - 2\langle \mathbf{u}, \hat{\mathbf{u}} \rangle = 2 - \frac{2}{\sqrt{d}}\|\mathbf{u}\|_1 \le 2\left(1 - \frac{1}{\sqrt{d}}\right) \tag{3-17}$$

At $d = 1$ the bound is $0$; at $d = 13$ (FocalCodec, $V = 8{,}192$), the bound is **$1.445300$** while `E03-09` measures max error **$0.665195$**. Living on the unit sphere pairs BSQ cleanly with WavLM cosine distillation.

First contrast the geometric philosophies of multi-stage RVQ residual refinement and implicit FSQ integer lattices in Figure 91, then inspect the quantitative anti-collapse curves in Figure 15:

![Figure 91: Two geometric philosophies of discrete audio quantization—multi-stage RVQ residual refinement vs. implicit FSQ integer lattices](../figures_en/fig91_concept_rvq_fsq_geometry.png)

In Figure 91, **RVQ** subtracts the selected codeword at each stage. Learned entries can concentrate in dense regions. **FSQ** bounds and rounds activations on a fixed grid, so there is no table to train. The grid size counts possible codes. Actual utilization depends on the input distribution and sample size. If every input falls in one cell of a 64-cell grid, utilization is only $1/64$.

![Figure 15: Evolution of active codebook utilization and normalized entropy under naive VQ, EMA dead-code reset, and FSQ](../figures_en/fig15_ch03_codebook_collapse_vs_fsq.png)

**Three Steps to Read Figure 15** ($V = 64$, 60 drifting steps; tweak live in **[Lab 1](../assets/readme/lab/lab01_mel_rvq_codec.html?lang=en)**):

1. **How many codes appear in panel (a)?** In the final simulated batch, naive VQ uses 40 entries (`62.5%`), EMA with dead-code resets uses 59 (`92.2%`), and FSQ visits all 64 points of the $4\times4\times4$ grid (`100%`). Another batch can give a different result.
2. **How evenly are codes used in panel (b)?** Normalized entropy $H/\ln V$ approaches 1 as usage becomes more uniform. The final values are about `82.04%` for naive VQ, `93.23%` for EMA with resets and `93.08%` for FSQ. FSQ reaches every cell but visits some more often than others.
3. **Note the scale difference vs. `E03-04`**: Figure 15 traces a 60-step evolution at $V=64$; exercise `E03-04` reproduces the same recovery mechanism at $V=32$ over 4 extreme-drift steps (`12.5% → 100%`).

<a name="sec-3-2-5"></a>

### 3.2.5 Listening Comparison (Group A): Increasing RVQ Depth vs. FSQ Grid Density

**`[Synthetic Mechanistic Audio]`**: These $6$ deterministic $16\ \mathrm{kHz}$, $2.56\ \mathrm{s}$ clips come from [`generate_ch03_audio.py`](../codes/chapters/ch03/examples/generate_ch03_audio.py) with one shared gain `0.585951` (full metadata in [MANIFEST.json](../codes/chapters/ch03/audio/MANIFEST.json); lower volume before playback). Deterministic four-vowel formant synthesis isolates pure RVQ residual depth versus FSQ grid quantization without neural training confounds. The reference glides across four vowels `/a/→/i/→/u/→/e/` (`0.00–2.56 s`) with a high-frequency voiceless fricative burst near **`t = 1.25 s`**.

> **Real-human reference (public domain)**: synthetic formants are too "clean" to expose what quantisation does to jitter, breathiness and glottal onsets, so the repository adds 9 real-speech clips of 2.4 s each (LibriVox public-domain recordings, 16 kHz mono, 0.66 MiB total). Per-clip provenance (source file, offset, SHA-256) is in [`assets/audio/real_voice/MANIFEST.json`](../assets/audio/real_voice/MANIFEST.json); licensing is recorded in [`THIRD_PARTY_EN.md`](../codes/chapters/ch00/THIRD_PARTY_EN.md).

| Audio Clip (2.56 s, shared gain `0.585951`) | RMS / Peak (dBFS) | MR-STFT Loss | Key Listening Cue | Perceptual Impression & Mechanism |
|---|---:|---:|---|---|
| [`ch03_ref_clean.wav`](../codes/chapters/ch03/audio/ch03_ref_clean.wav) | $-18.29$ / $-6.58$ | $0.0000$ | `t = 1.25 s` | Clean four-vowel formant glide and crisp high-frequency fricative |
| [`ch03_rvq_q1_50bps.wav`](../codes/chapters/ch03/audio/ch03_rvq_q1_50bps.wav) | $-22.19$ / $-8.98$ | $1.0253$ | Full glide | 25 Hz RVQ $Q=1$ (50 bps): coarse outline, boxy stepping and dullness |
| [`ch03_rvq_q2_100bps.wav`](../codes/chapters/ch03/audio/ch03_rvq_q2_100bps.wav) | $-21.56$ / $-6.58$ | $0.9138$ | `0.5–1.5 s` | 25 Hz RVQ $Q=2$ (100 bps): formant path emerges, loss drops $10.9\%$ |
| [`ch03_rvq_q4_200bps.wav`](../codes/chapters/ch03/audio/ch03_rvq_q4_200bps.wav) | $-20.47$ / $-6.26$ | $0.8268$ | `t = 1.25 s` | 25 Hz RVQ $Q=4$ (200 bps): fricative brightness returns, steps fade |
| [`ch03_fsq_3level.wav`](../codes/chapters/ch03/audio/ch03_fsq_3level.wav) | $-18.12$ / $-1.41$ | $1.0672$ | Vowel transitions | 25 Hz FSQ $[3]^6$ ($V=729$): coarse 3-level grid causes pitch steps |
| [`ch03_fsq_8level.wav`](../codes/chapters/ch03/audio/ch03_fsq_8level.wav) | $-20.34$ / $-4.85$ | $0.7873$ | Full comparison | 25 Hz FSQ $[8]^6$ ($V=262{,}144$): dense grid sounds smooth, lowest loss |

> **Interpreting the comparison.** The RVQ rates of 50, 100 and 200 bps count indices only. The generator fits codebooks and the FSQ projection on this clip and reuses its phase. Phase jitter bounds also vary, from 0.65 to 0.35 to 0.12 rad for RVQ and from 0.42 to 0.06 rad for FSQ. Both quantization and phase affect the sound.

**Real Human Speech Acoustic Reference (LibriVox, Public Domain Mark 1.0; lower headphone volume before playback)**: These two unprocessed real-speech excerpts contrast directly with the smooth synthetic vowel glides above. Natural unvoiced fricative bursts, breath intakes, and pitch micro-tremor typically require higher RVQ depth ($Q \ge 4$) or neural vocoder phase synthesis to preserve:

| Real-Speech Reference Clip | Duration / Rate | Source & License | Acoustic Listening Cue (vs. Synthetic Glide) |
|---|---|---|---|
| [`rv_001_20.wav`](../assets/audio/real_voice/rv_001_20.wav) | 2.40 s / 16 kHz mono | LibriVox *Sestinas* `001` @ 20 s (Public Domain Mark 1.0) | Natural breath intake and unvoiced fricative onset testing high-frequency envelope and phase fragility |
| [`rv_001_50.wav`](../assets/audio/real_voice/rv_001_50.wav) | 2.40 s / 16 kHz mono | LibriVox *Sestinas* `001` @ 50 s (Public Domain Mark 1.0) | Continuous-speech pitch micro-tremor and formant jitter contrasting with low-rate stepping |

---

<a name="sec-3-3"></a>

## 3.3 Semantic-Acoustic Disentanglement and Unified Speech Tokenizers: Mimi, Qwen-TTS-12Hz, S3Tokenizer, and X-Codec 2.0

Feeding purely acoustic tokens straight into an LLM inflates word error rate and drops syllables (*Codec Does Matter*, `arXiv:2408.17175`): slight reverberation or timbre shifts map the same spoken word to totally different codes. **AudioLM** (`2209.03143`) and **SoundStorm** (`2305.09636`) introduced the "semantic + acoustic" hierarchy, after which speech tokenizers evolved four architectural pillars to reconcile **high-level semantic alignment with acoustic fidelity**.

<a name="sec-3-3-1"></a>

### 3.3.1 Serial Distillation Conflict and Mimi's Causal Split-RVQ Deep Dive

**SpeechTokenizer** (`2308.16692`, $50\ \mathrm{Hz}$, 8-stage RVQ, $4.0\ \mathrm{kbps}$) pioneered distilling frozen HuBERT features into layer 0 (`CB0`), while **FACodec** (`2403.03100`) used factorized VQ and gradient reversal to separate content, prosody, timbre, and detail. Serial RVQ passes the first residual $\mathbf{r}_1 = \mathbf{z}_s - \mathbf{q}_0$ to `CB1..7`. When `CB0` prioritizes phonetic information, the remaining stages still have to reconstruct acoustic detail. In Table 3 of the Moshi report, Kyutai documents a **trade-off between phonetic discriminability and reconstruction quality**, measured by ABX error and MUSHRA listening scores, respectively.

**Mimi** (Kyutai, `arXiv:2410.00037`) solved this with three coordinated choices, setting the $12.5\ \mathrm{Hz}$ causal streaming standard:

#### 1. Strictly Causal Stride Chain and Layer-by-Layer Receptive Field (`E03-10`)

Ingesting $24\ \mathrm{kHz}$ mono PCM with zero lookahead (`kyutai-labs/moshi` `loaders.py`), Mimi's pre-attention 10-layer causal SEANet stacks stem `(7,1,1)`, four `res(3,1,1) + down(2s,s,1)` stages ($4, 5, 6, 8$), and tail `(3,1,1)` to reach $25\ \mathrm{Hz}$ ($S_{\mathrm{SEANet}} = 960$, $512$ channels), followed by an 8-layer causal Transformer (`250`-frame sliding window $= 10.0\ \mathrm{s}$) and a stride-2 causal conv `(4,2,1)` to **$12.5\ \mathrm{Hz}$** ($S_{\mathrm{Mimi}} = 1{,}920$, $80\ \mathrm{ms}$/frame). Its pre-attention pure convolutional receptive field steps through:

- Tracing $R_l = R_{l-1} + (k_l - 1)S_{l-1}$ layer by layer: stem `(7,1)` gives $R_0 = 7$ ($S_0 = 1$); stage 1 residual `(3,1)` adds $2\times 1$ to $9$ and downsample `(8,4)` adds $7\times 1$ to $16$ ($S=4$); stage 2 residual `(3,1)` adds $2\times 4$ to $24$ and downsample `(10,5)` adds $9\times 4$ to $60$ ($S=20$); stages 3 and 4 expand identically through $320 \to 2{,}360$, and tail `(3,1,1)` adds $2\cdot 960$ to reach $R_{\mathrm{SEANet}} = \mathbf{4{,}280}$ samples ($4{,}280 / 24{,}000 = \mathbf{178.33\ \mathrm{ms}}$):

$$\begin{aligned}
S_{\mathrm{SEANet}} &= 4 \times 5 \times 6 \times 8 = 960\ (25\ \mathrm{Hz}), \qquad S_{\mathrm{Mimi}} = 960 \times 2 = \mathbf{1{,}920} \implies f_r = \mathbf{12.5\ \mathrm{Hz}}\ (80\ \mathrm{ms/\text{frame}}), \\
R_{\mathrm{SEANet}} &: 7 \to 16 \to 60 \to 320 \to 2{,}360 \to \mathbf{4{,}280\ \text{samples}}\ (\mathbf{178.33\ \mathrm{ms}},\ \text{pre-attention})
\end{aligned} \tag{3-18}$$

The decoder mirrors the encoder strictly: stride-2 causal transposed conv $\to$ 8-layer causal Transformer $\to$ reverse $(8, 6, 5, 4)$ SEANet upsampling, restoring click-free $24\ \mathrm{kHz}$ audio frame by frame.

#### 2. Parallel Split-RVQ Disentanglement and WavLM Layer-6 Cosine Distillation

At the bottleneck, Mimi forks $\mathbf{z}_t \in \mathbb{R}^{512}$ into two parallel projections: a **semantic 1-VQ branch (`CB0`)** and an **acoustic $(Q-1)$-RVQ branch (`CB1..7`) quantizing the raw $\mathbf{z}_t$ rather than the semantic residual**, projecting both back to $\mathbb{R}^{512}$ and summing (engineering notation and Figure 99 use 0-based `CB0` / `CB1..7`, corresponding to 1-based $q = 1$ and $q = 2\dots Q$ below):

$$\begin{aligned}
v_{t,1} &= \arg\min_{k \in \{1,\dots,2048\}} \left\|\mathbf{z}_t \mathbf{W}_{\mathrm{in}}^{\mathrm{sem}} - \mathbf{e}_{1,k}\right\|_2^2, \qquad
\hat{\mathbf{z}}_t^{\mathrm{sem}} = \mathbf{e}_{1, v_{t,1}} \mathbf{W}_{\mathrm{out}}^{\mathrm{sem}}, \\
\mathbf{r}_t^{(1)} &= \mathbf{z}_t \mathbf{W}_{\mathrm{in}}^{\mathrm{ac}}, \qquad
v_{t,q} = \arg\min_{k \in \{1,\dots,2048\}} \left\|\mathbf{r}_t^{(q-1)} - \mathbf{e}_{q,k}\right\|_2^2, \qquad
\mathbf{r}_t^{(q)} = \mathbf{r}_t^{(q-1)} - \mathbf{e}_{q, v_{t,q}}\quad (q = 2,\dots,Q), \\
\hat{\mathbf{z}}_t^{\mathrm{ac}} &= \left(\sum_{q=2}^{Q}\mathbf{e}_{q, v_{t,q}}\right)\mathbf{W}_{\mathrm{out}}^{\mathrm{ac}}, \qquad
\hat{\mathbf{z}}_t = \hat{\mathbf{z}}_t^{\mathrm{sem}} + \hat{\mathbf{z}}_t^{\mathrm{ac}} \in \mathbb{R}^{512}
\end{aligned} \tag{3-19}$$

![Figure 99: Serial RVQ residual gradient conflict versus Mimi's parallel causal Split-RVQ semantic-acoustic decoupling architecture](../figures_en/fig99_concept_split_rvq_mimi.png)

**Three Steps to Read Figure 99**:

1. **Check the brick-red residual alarm in panel (a)**: In serial SpeechTokenizer, forcing `CB0` to match HuBERT semantics spikes the residual $\mathbf{r}_1 = \mathbf{z}_s - \mathbf{q}_0$ bar, forcing downstream `CB1..7` to spend capacity repairing acoustic detail dropped by `CB0`—triggering a semantic-vs-acoustic gradient clash.
2. **Trace the parallel fork in panel (b)**: Box ② summarizes causal SEANet `(4,5,6,8)` + 8L causal Transformer + stride-2 causal conv (`1,920×` total), outputting continuous latents $\mathbf{z}_s$ `(B, 512, 12.5T)`. Upper acoustic branch ③a (`CB1..7`) emits 7-level `ID: (B, 7, 12.5T)` and $\hat{\mathbf{z}}_{\mathrm{ac}}$, while lower semantic branch ③b (`CB0`) emits 1-level `ID: (B, 1, 12.5T)` and $\hat{\mathbf{z}}_{\mathrm{sem}}$ (supervised during training only by frozen `WavLM-L6` $\mathcal{L}_{\mathrm{distill}}$), summing conflict-free at `+` into mirrored causal decoder ④.
3. **Distinguish the two tensor shapes above and below `+`**: The upper ochre badge marks the 8-codebook **discrete bitstream index matrix** `ID: (B, 8, 12.5T)` (`12.5 Hz × (1+7) × 11 b = 1.1 kbps`, `1,920` samples = `80 ms`/frame), whereas the lower white badge marks the summed **continuous decoder latent** $\hat{\mathbf{z}} = \hat{\mathbf{z}}_{\mathrm{sem}} + \hat{\mathbf{z}}_{\mathrm{ac}}$ whose channel dimension remains `(B, 512, 12.5T)`.

The example in Figure 99 uses frozen WavLM-Large layer 6 states at $50\ \mathrm{Hz}$. The teacher path applies a linear projection followed by noncausal average pooling with kernel size $8$ ($160\ \mathrm{ms}$) and stride $4$, aligning the frame rate to $50 / 4 = 12.5\ \mathrm{Hz}$ to obtain $\bar{\mathbf{h}}_t^{(6)}$ (at inference time, only the strictly causal student encoder runs). The equation below maps the student semantic vector via $\mathbf{P}\in\mathbb{R}^{512\times1024}$ for cosine distance:

$$\mathcal{L}_{\mathrm{distill}} = \frac{1}{T}\sum_{t=1}^{T}\left(1 - \frac{\left\langle \hat{\mathbf{z}}_t^{\mathrm{sem}}\mathbf{P},\; \bar{\mathbf{h}}_t^{(6)}\right\rangle}{\left\|\hat{\mathbf{z}}_t^{\mathrm{sem}}\mathbf{P}\right\|_2\, \left\|\bar{\mathbf{h}}_t^{(6)}\right\|_2}\right) \tag{3-20}$$

Gradient routing makes the decoupling mechanism explicit: Eq. (3-20) depends solely on the semantic branch $\hat{\mathbf{z}}_t^{\mathrm{sem}}$, so every acoustic stage $q \ge 2$ satisfies $\partial\mathcal{L}_{\mathrm{distill}}/\partial\mathbf{e}_{q,k} = \mathbf{0}$ and $\partial\mathcal{L}_{\mathrm{distill}}/\partial\mathbf{W}_{\mathrm{in}}^{\mathrm{ac}} = \mathbf{0}$.

The two branches meet only at the shared latent $\mathbf{z}_t$, allowing $\mathbf{W}_{\mathrm{in}}^{\mathrm{sem}}$ and $\mathbf{W}_{\mathrm{in}}^{\mathrm{ac}}$ to carve out approximately orthogonal subspaces—whereas in serial RVQ the residual $\mathbf{r}_t^{(1)} = \mathbf{z}_t - \mathbf{e}_{1,v_{t,1}}$ routes acoustic reconstruction gradients straight back into `CB0`, colliding with distillation. Meanwhile, cosine distance $1 - \cos\theta \in [0, 2]$ is scale-invariant, fitting WavLM-L6 features with drifting norms better than $L_2$ MSE.

> **Cross-chapter question. Phoneme purity peaks at layer 8 in Figure 11 of Chapter 2. Why can this example use layer 6 of a different model?**
>
> Figure 11 uses simulated data. Choose the teacher layer empirically for the distillation objective. During training, a bidirectional teacher may use future context. At streaming inference, only the causal student runs. Compare phonetic discrimination errors and reconstruction listening scores across candidate teacher layers.

`E03-10` reproduces these parameters on 8D orthogonal latents: pre-attention SEANet stride `960` (`25 Hz`) and local conv receptive field **`4,280` samples (`178.33 ms`)**, post-attention total stride `1,920` (`12.5 Hz`), Split-RVQ MSE `0.196548`, and cosine distillation loss `0.208828`. Mimi alone incurs $80\ \mathrm{ms}$ algorithmic latency; adding Moshi's 1-frame acoustic offset ($\Delta_{\mathrm{ac}} = 1$) yields $160\ \mathrm{ms}$ theoretical and ~$200\ \mathrm{ms}$ measured latency (Chapters 6 and 9).

#### 3. Literature Pitfall: Mimi's Three Truncated Bitrates (0.83 / 1.10 / 2.20 kbps)

Official Mimi weights support up to $Q = 32$ with inference-time truncation. Papers evaluate different depths, causing hidden apples-to-oranges errors; plugging $12.5\ \mathrm{Hz}$ and $V_q = 2048$ ($11\ \mathrm{bits}$) into Eq. (3-11) gives the three common operating points:

$$\begin{aligned}
R_{\mathrm{Mimi}}(Q=6) &= 12.5 \times 6 \times 11 = \mathbf{825\ \mathrm{bps}}\ (\approx 0.83\ \mathrm{kbps},\ 75\ \mathrm{tok/s}), \\
R_{\mathrm{Mimi}}(Q=8) &= 12.5 \times 8 \times 11 = \mathbf{1{,}100\ \mathrm{bps}}\ (1.10\ \mathrm{kbps},\ 100\ \mathrm{tok/s},\ \text{Moshi default}), \\
R_{\mathrm{Mimi}}(Q=16) &= 12.5 \times 16 \times 11 = \mathbf{2{,}200\ \mathrm{bps}}\ (2.20\ \mathrm{kbps},\ 200\ \mathrm{tok/s},\ \text{Qwen-TTS matched})
\end{aligned} \tag{3-21}$$

![Figure 16. Mimi at three codebook depths and Qwen-TTS-12Hz. SAC supplies the eight-codebook Mimi results.](../figures_en/fig16_ch03_mimi_three_bitrates.png)

**Three Steps to Read Figure 16**:

1. **Check the sources in panel (a).** Read PESQ-WB first and UTMOS second. Mimi scores 1.99 and 3.43 with six codebooks in [DualCodec Table 3, E5](https://arxiv.org/html/2505.13000v1), 2.26 and 3.63 with eight in [SAC Table 1](https://aclanthology.org/2026.acl-long.138.pdf#page=6), and 2.88 and 3.87 with sixteen in [Qwen3-TTS Table 4](https://arxiv.org/html/2601.15621v1). These independent evaluations cannot isolate the effect of codebook count.
2. **Read both axes in panel (b).** Multiply 12.5 frames per second by 6, 8 or 16 codebooks to get 75, 100 or 200 tokens per second. Mimi operates natively at 24 kHz. The SAC authors evaluated the official checkpoint on the 2,620 recordings at 16 kHz in LibriSpeech test-clean. Eight codebooks gave a STOI of 0.91.
3. **Compare within one study.** The rightmost two columns come from Qwen3-TTS Table 4 at 2.20 kbps and 200 tokens per second. The PESQ-WB difference between Qwen-TTS-12Hz and 16-codebook Mimi is 3.21 − 2.88 = 0.33.

<a name="sec-3-3-2"></a>

### 3.3.2 Four Disentanglement Schools: From Parallel Multi-Codebook to Single-Stream FSQ Fusion

Production tokenizers from 2024–2026 split into four clear architectural schools. The beginner decision table below summarizes each paradigm (full repo lineage, licenses, and recipes live in [HB-01 Codec & Tokenizer Handbook](../codes/chapters/ch00/research_en/01_codecs_and_tokenizers.md)):

| School | Core Decoupling Mechanism | Anchor Models (1–2) | Rate / Bitrate Sweet Spot | Primary Downstream Task |
|---|---|---|---|---|
| **1. Parallel Multi-Codebook Causal** | `CB0` semantic distillation + parallel `CB1..Q-1` acoustic residuals | Mimi, Qwen-TTS-12Hz | 12.5 Hz / 1.1–2.2 kbps | Live full-duplex voice dialogue |
| **2. Supervised Semantic Single-Stream** | FSQ bottleneck inside an ASR/speech encoder; decoder restores acoustics | S3Tokenizer, GLM-4-Voice | 12.5–25 Hz / 0.17–0.32 kbps | Flow-matching TTS / semantic-first LLM |
| **3. Semantic-Acoustic Fusion** | Fuse SSL semantics + acoustics before single-layer FSQ / compact RVQ | X-Codec 2.0, DualCodec | 12.5–50 Hz / 0.80–0.93 kbps | Drop-in text-LLM speech without multi-cb edits |
| **4. Global Timbre & Continuous Bridges** | Separate global timbre tokens or keep continuous VAE latents | BiCodec, MingTok-Audio | 50 Hz / continuous or hybrid | General audio/music & continuous backbones (Ch. 17) |

<details><summary>📚 Extended Reading: Full 16-Model Lineage Across Four Semantic-Acoustic Schools (details in HB-01)</summary>

1. **School 1: Parallel Multi-Codebook Causal Streaming (Mimi $\to$ Qwen-TTS-12Hz $\to$ MOSS-Audio-Tokenizer)**.
    - **Qwen-TTS-Tokenizer-12Hz** (`arXiv:2601.15621`, shared with Qwen3-Omni) expands Mimi to $12.5\ \mathrm{Hz} \times 16$-layer RVQ ($2.20\ \mathrm{kbps}$, 1 semantic + 15 acoustic), hitting LibriSpeech `PESQ-WB` **$3.21$**, `UTMOS` **$4.16$**, and `SIM-o` **$0.95$**. The original paper labels it only `SIM` without distinguishing `SIM-o`/`SIM-r`; we classify it as `SIM-o` because the reconstruction is compared against the original reference (§15.3.3). The backbone predicts `CB0`, a lightweight 5-layer **MTP (Multi-Token Prediction sub-net, conceptually akin to Chapter 6's Moshi Depth Transformer)** completes `CB1..15` within the frame, and causal Code2Wav decodes immediately (§3.5.2).
    - **MOSS-Audio-Tokenizer** (`arXiv:2602.10934`, Apache-2.0) drops CNNs completely for a 1.6B strictly causal homogeneous Transformer (CAT) at $12.5\ \mathrm{Hz}$, reporting LibriSpeech test-clean `PESQ-WB` at $2.00\ \mathrm{kbps}$ (16 codebooks) of **$3.41$**. Related multi-codebook designs include $16.67\ \mathrm{Hz}$ **LongCat-Audio-Codec** (`2510.15227`, MIT), $25\ \mathrm{Hz}$ unified speech/music/SFX **Higgs Audio v2 Tokenizer** (Community License, $2.00\ \mathrm{kbps}$, `PESQ-WB` $3.11$ in the same table), **XY-Tokenizer** (`2506.23325`, $12.5\ \mathrm{Hz}$ 8-RVQ at $1.00\ \mathrm{kbps}$, LibriSpeech test-clean `PESQ-WB` $2.41$ in `Qwen3-TTS` `2601.15621` Table 4 vs. $2.49$ in the original paper's Table 1), and **FireRedTTS-2**.
2. **School 2. A single semantic token stream in a supervised speech encoder (S3Tokenizer / GLM-4-Voice / Kimi-Audio)**. **S3Tokenizer** uses FSQ inside SenseVoice-Large in CosyVoice 2 (`2412.10117`) and inside the MinMo voice encoder in CosyVoice 3 (`2505.17589`). For v2, $25\ \mathrm{Hz}$ and $3^8=6{,}561$ codes give **$316.99\ \mathrm{bps}$** by log vocabulary size or $325\ \mathrm{bps}$ at $13$ fixed bits per frame. **GLM-4-Voice** (`2412.02612`) inserts a discrete bottleneck into Whisper. **Kimi-Audio** (`2504.18425`) uses the same discrete stream at $12.5\ \mathrm{Hz},V=16{,}384$ (**$175.0\ \mathrm{bps}$**) and adds continuous acoustic features at the input. See Chapter 5 for flow-matching decoding.
3. **School 3: Semantic-Acoustic Fusion (X-Codec 2.0 & DualCodec)**. **X-Codec 2.0** (Llasa, `2502.04128`) fuses w2v-BERT 2.0 semantics with acoustics into one FSQ codebook ($4^8 = 65{,}536$) at $50\ \mathrm{Hz}$ ($0.80\ \mathrm{kbps}$), letting plain Llama speak with zero architectural changes (a community $25\ \mathrm{Hz}$ variant `xcodec2-25TPS-24k` also exists, `2601.20185`). **DualCodec** (`2505.13000`) uses dual-stream encoding. Configuration G5 in Table 3 uses six RVQ stages at $12.5\ \mathrm{Hz}$ and $0.93\ \mathrm{kbps}$ for reconstruction on LibriSpeech test-clean, with a `MUSHRA` score of $88.2$. The downstream TTS comparison in Table 4 uses eight stages and reports lower WER on Seed-TTS-Eval than the Mimi and SpeechTokenizer baselines.
4. **School 4: Global Timbre Disentanglement & Continuous Bridges**. **BiCodec** (`2503.01710`) prepends 32 global timbre tokens to a 50 Hz semantic stream; **SemantiCodec** (`2405.00233`) pairs Audio-MAE + diffusion for music and SFX; **MingTok-Audio** (`2511.05516`) and **DashengTokenizer** (`2602.23765`) operate in continuous latent space, bridging straight to Chapter 17.

</details>

Watch out for tonal fidelity: overly heavy semantic distillation can flatten $f_0$ pitch contours in tonal languages such as Mandarin and Vietnamese (see [§3.3.4](#sec-3-3-4) for a synthetic Mandarin probe).

<a name="sec-3-3-3"></a>

### 3.3.3 Slimmed Benchmark Matrix and Bitrate-Quality Pareto Frontier

**Beginner 3-step table reading tip**: (1) match bitrate tier first (e.g., `2.0–2.2` vs. `0.8–1.1 kbps`); (2) check whether a codec is **causal streaming** for real-time voice; (3) never cross-compare mismatched truncation depths such as Mimi 6-cb (`0.83 kbps`) against 16-cb (`2.20 kbps`).

Figure 17 plots 17 operating points. A single codec can contribute several points at different codebook depths. Table 3-1 gives eight representative rows on LibriSpeech `test-clean`. See [HB-01 §6](../codes/chapters/ch00/research_en/01_codecs_and_tokenizers.md) for selected results by protocol and the handbook for reproduction recipes. For cross-task evaluation, see Codec-SUPERB (`2402.13071`) and DASB (`2406.14294`).

**Table 3-1. Selected codec reconstruction results on LibriSpeech `test-clean`**

| Codec (Representative School) | Causal / Rate | Bitrate (kbps) | PESQ-WB $\uparrow$ | STOI / UTMOS | Primary Engineering Role |
|---|---|---:|---:|---|---|
| **Ground Truth** | — / 16 kHz | — | $4.64$ | $1.00$ / $4.09$ | Upper reference (WER $1.96\%$) |
| **MOSS-Audio-Tokenizer** (CAT) | **Causal** / 12.5 Hz | $2.00$ | **$3.41$** | **$0.96$** / — | 1.6B pure causal Transformer frontier |
| **Qwen-TTS-12Hz** (16-cb RVQ) | **Causal** / 12.5 Hz | $2.20$ | $3.21$ (MOSS Tab. 2: $3.19$) | **$0.96$** / **$4.16$** | Causal streaming anchor, 97 ms TTS |
| **Higgs Audio v2** (8-cb RVQ) | Non-stream / 25.0 Hz | $2.00$ | $3.11$ | $0.85$ / — | Unified speech + music + SFX (comm. lic.) |
| **Mimi 16 / 8 codebooks** (Split-RVQ) | **Causal** / 12.5 Hz | $2.20$ / $1.10$ | $2.88$ / $2.25$ | $0.94$ / $3.87$ (16 codebooks) | The 8-codebook result uses the Mini row in [Llasa Table 1](https://arxiv.org/html/2502.04128v1). See below. |
| **DualCodec** (G5, six codebooks, 16,384 entries in the first and 4,096 in each remaining layer) | Non-stream / 12.5 Hz | $0.93$ | $2.54$ | $0.92$ / $4.11$ | Sub-kbps low-rate intelligibility frontier |
| **X-Codec 2.0** (1-cb FSQ $4^8$) | Non-stream / 50.0 Hz | $0.80$ | $2.43$ | $0.92$ / $4.13$ | Flat single stream for plain LLMs (WER $2.47\%$) |
| **BigCodec** (159M single-cb) | Non-causal / 80.0 Hz | $1.04$ | $2.68$ | $0.93$ / — | Offline high-fidelity 1-cb (MUSHRA $92.3$) |
| **EnCodec-6k / DAC-4k** (early) | Causal / Non-stream | $6.00$ / $4.00$ | $2.72$ / $2.59$ | $0.94$ / — (EnCodec) | Historical anchors; DAC-1k drops to $1.25$ |

![Figure 17: LibriSpeech test-clean bitrate-vs-PESQ Pareto frontier including MOSS-Audio-Tokenizer and Higgs Audio v2](../figures_en/fig17_ch03_codec_bitrate_pesq_pareto.png)

**Three Steps to Read Figure 17** (follow the top-left badge `↖ Upper-left (low bitrate + high quality)`):

1. **Trace the dashed teal line.** Sort all 17 points by increasing kbps, breaking ties by decreasing PESQ-WB. Keep only strict score improvements. The survivors are `X-Codec 2.0 (0.80, 2.43)`, `DualCodec (0.93, 2.54)`, `X-Codec (1.00, 2.68)` and `MOSS-Audio-Tokenizer (2.00, 3.41)`. The short table omits X-Codec, which matches BigCodec at 2.68 using 0.04 kbps less. This comparison uses the displayed scores and ignores streaming constraints and listener ratings.
2. **Why does one configuration have two scores?** The eight-codebook Mimi point (1.10, 2.26) uses SAC Table 1. Table 3-1 uses 2.25 from Llasa Table 1. Section 3.1.2 of Llasa attributes the Mini entry to Défossez et al. Each study ran its own evaluation. [Moshi Tables 3 and 4](https://arxiv.org/html/2410.00037v1) report ViSQOL, MOSNet and MUSHRA.
3. **Separate reconstruction from generation.** The open ring marks nearby SpeechTokenizer and DAC-4k points. To test how easily a generator predicts a representation, Jin et al. (`arXiv:2612.14317v1`, §3) fix the training data, architecture and steps. For each language, subtract the character error rate of reconstructed recordings from that of speech generated from text. For example, 5% minus 2% gives 3 percentage points. Reconstruction error need not be a lower bound. Evaluate timbre and prosody separately.

---

<a name="sec-3-3-4"></a>

### 3.3.4 Tonal Pitch Collapse Under Low-Bitrate Tokenizers and Tone-Preserving Designs

Over $60\%$ of languages use tonal contrasts. In Mandarin, Cantonese, Vietnamese, Thai, and Yorùbá, $f_0$ contours can distinguish words. Mandarin `/ma/` with Chao contours `55`, `35`, `214`, and `51` means “mother,” “hemp,” “horse,” and “scold,” respectively. An octave spans $12$ semitones, with $1\ \mathrm{st}=100\text{¢}$. Continuous SSL representations encode lexical tone (`arXiv:2403.16865`). In a Mandarin probe (`arXiv:2604.07467`, Table 1), frame-level K-means with $500$ centroids reduced tone F1 from $0.94$ to $0.70$, while phone F1 stayed at $0.99$.

For $T\ge 3$, given voiced pitch $f_0(t) > 0$ over frames $t \in \{1, \dots, T\}$ and speaker baseline $f_{\mathrm{ref}} > 0$, the speaker-normalized semitone trajectory $p_{\mathrm{st}}(t)$ and its projections onto the discrete orthogonal quadratic basis $\{\phi_0=1,\ \phi_1=u,\ \phi_2=u^2-\overline{u^2}\}$ over centered time $u_t = \frac{t-1}{T-1} - \frac{1}{2}$ are:

$$p_{\mathrm{st}}(t) = 12\log_2\!\left(\frac{f_0(t)}{f_{\mathrm{ref}}}\right), \qquad c_0 = \frac{1}{T}\sum_{t=1}^{T} p_{\mathrm{st}}(t), \quad c_1 = \frac{\sum_{t=1}^{T} p_{\mathrm{st}}(t)u_t}{\sum_{t=1}^{T} u_t^2}, \quad c_2 = \frac{\sum_{t=1}^{T} p_{\mathrm{st}}(t)\phi_2(u_t)}{\sum_{t=1}^{T}\phi_2(u_t)^2} \tag{3-22}$$

Eq. (3-22) guarantees **cross-speaker multiplicative pitch-shift invariance**: scaling frequencies by any factor $f_0 \to \kappa f_0, f_{\mathrm{ref}} \to \kappa f_{\mathrm{ref}}$ cancels $\kappa$ identically inside the ratio, yielding $12\log_2\!\left(\frac{\kappa f_0}{\kappa f_{\mathrm{ref}}}\right) = p_{\mathrm{st}}(t)$. Even a biased baseline estimate $f_{\mathrm{ref}}$ adds only a constant offset; because the orthogonal basis satisfies $\sum u_t = \sum \phi_2(u_t) = \sum u_t\phi_2(u_t) = 0$, that offset is isolated completely inside $c_0$ while slope $c_1$ and curvature $c_2$ stay strictly invariant.

Consequently, a male voice ($f_{\mathrm{ref}}=130\ \mathrm{Hz}$, Tone 1 $+7.0\ \mathrm{st} \Rightarrow 194.78\ \mathrm{Hz}$) and a female voice ($f_{\mathrm{ref}}=230\ \mathrm{Hz} \Rightarrow 344.61\ \mathrm{Hz}$) differ by nearly $150\ \mathrm{Hz}$ in linear frequency yet collapse onto identical orthogonal moments (Tone 1 $c_0=+7.00\ \mathrm{st}$, Tone 2 $c_1=+5.60\ \mathrm{st}$, Tone 3 valley $c_2=+16.00\ \mathrm{st}$, Tone 4 $c_1=-10.01\ \mathrm{st}$). Under unsupervised $K$-centroid VQ on joint features $\mathbf{x}_i = [\mathbf{s}_i;\ w_{f_0}\mathbf{p}_i]$:

$$\mathcal{J}_{\mathrm{VQ}} = \frac{1}{N}\sum_{i=1}^{N}\min_{k \in \{1,\dots,K\}}\Bigl(\underbrace{\lVert\mathbf{s}_i - \boldsymbol{\mu}_{k,s}\rVert_2^2}_{D_{\mathrm{seg}}} + w_{f_0}^2\underbrace{\lVert\mathbf{p}_i - \boldsymbol{\mu}_{k,p}\rVert_2^2}_{D_{f_0}}\Bigr) \tag{3-23}$$

If $w_{f_0}^2 D_{f_0} \ll D_{\mathrm{seg}}$, segmental features have more influence on cluster assignments. At $w_{f_0}=0.05$, the pitch error has a coefficient of $0.0025$. If the four tones are equally frequent and cluster assignments are independent of tone, a classifier using only cluster IDs has expected accuracy $25\%$. The following designs test whether quantization can preserve more tone information.

1. **Tonal CTC Supervision + Bounded Finite Scalar Quantization (ToneUnit, `arXiv:2406.08989`)**: ToneUnit jointly tunes the encoder, quantizer, and decoder using phones with tone markers as CTC targets. Partitioning a physically bounded pitch channel $z_d \in [-s_d, s_d]$ uniformly into $L_d \ge 2$ levels with half-span $h_d = (L_d-1)/2$ gives step size $\Delta_d = 2s_d/(L_d-1)$, so nearest-level rounding error is strictly bounded by $\Delta_d/2 = s_d/(L_d-1)$ (e.g., $1.125\ \mathrm{st}$ for $L_d=5, s_0=4.5\ \mathrm{st}$). Eq. (3-24) uses linear `clip` for physically bounded pitch channels, contrasting with the smooth `tanh` applied to unbounded latents in Eq. (3-15):
   $$\tilde{z}_d = \operatorname{clip}\!\left(\frac{z_d}{s_d},\ -1,\ 1\right), \qquad b_d = \operatorname{round}\!\bigl((\tilde{z}_d + 1)h_d\bigr), \qquad \hat{z}_d = \left(\frac{b_d}{h_d} - 1\right)s_d \tag{3-24}$$
2. **Two-stage segmental and residual quantization (`arXiv:2604.07467`)**. The authors first cluster phone representations with $50$ centroids, then use $450$ centroids for the residual after subtracting each phone centroid. The figure simplifies this idea to a pitch example. A second codebook with $K_2=16$ entries quantizes the pitch residual $\mathbf{r}_i^{(f_0)} = \mathbf{p}_i - \hat{\mathbf{p}}_i^{(1)}$.

![Figure 80: Mandarin four-tone /ma/ f0 collapse under coarse semantic quantization vs. ToneUnit FSQ and residual pitch VQ recovery](../figures_en/fig80_ch18_tonal_f0_collapse.png)

Verify three simulation results in Figure 80 alongside Exercises `E03-19` and `E03-20`: (1) in panel `(a)`, coarse semantic K-means (dotted gray band) retains only **$2.40\%$** of $f_0$ variance; (2) in panel `(b)`, single-stream semantic quantization collapses to **$23.33\%$** four-tone accuracy ($3.5378\ \mathrm{st} = 353.8\text{¢}$ RMSE); (3) both the `ToneUnit`-inspired $5\times 5\times 5$ FSQ and 16-code residual pitch VQ restore **$100.0\%$** accuracy, cutting pitch RMSE to $147.7\text{¢}$ and **$47.7\text{¢}$**.

> **Mandarin Four-Tone Collapse Audition (Shared Gain `0.8028`, Lower Playback Volume First)**
>
> | Audition WAV File | Shared Gain | RMS / Peak (dBFS) | Key Timestamps & Perceptual Focus |
> |---|---|---|---|
> | [`ch19_mandarin_4tones_clean.wav`](../codes/chapters/ch19/audio/ch19_mandarin_4tones_clean.wav) | `0.8028` | $-14.30$ / $-1.41$ | Distinct level, rising, dipping, and falling contours at `0.08 / 0.72 / 1.36 / 2.00 s` |
> | [`ch19_mandarin_4tones_collapsed.wav`](../codes/chapters/ch19/audio/ch19_mandarin_4tones_collapsed.wav) | `0.8028` | $-14.62$ / $-1.81$ | This simulation flattens the four `/ma/` fundamental frequency contours ($f_0$) to 192 Hz, removing the pitch cue. Both versions retain vowel formants at 730, 1090 and 2440 Hz. |


<a name="sec-3-4"></a>

## 3.4 Ultra-Low Frame Rates, Variable Frame Rates, and Acoustic BPE Frontiers

While $12.5\ \mathrm{Hz}$ ($80\ \mathrm{ms}$/frame) anchors streaming production systems, it still produces long sequences over multi-minute audio. Recent work explores how far token sequences can shrink while respecting the physical frame-buffering latency floor.

<a name="sec-3-4-1"></a>

### 3.4.1 Physical Latency Floor of Frame-Rate Compression

Lowering frame rate from $f_{r,1}$ to $f_{r,2}$ cuts downstream self-attention compute quadratically, yet unavoidably raises the physical buffering floor—the encoder must collect one full frame before emitting its first token:

$$T_{\mathrm{frame}} = \frac{1}{f_r}, \qquad \frac{C_{\mathrm{attn}}(f_{r,1})}{C_{\mathrm{attn}}(f_{r,2})} = \left(\frac{f_{r,1}}{f_{r,2}}\right)^2 \tag{3-25}$$

Checking all five steps in `E03-12`: $50\ \mathrm{Hz} \to 20\ \mathrm{ms}$, $25\ \mathrm{Hz} \to 40\ \mathrm{ms}$, $12.5\ \mathrm{Hz} \to 80\ \mathrm{ms}$, $6.25\ \mathrm{Hz} \to \mathbf{160\ \mathrm{ms}}$, and $5.0\ \mathrm{Hz} \to \mathbf{200\ \mathrm{ms}}$. Dropping to $6.25\ \mathrm{Hz}$ cuts attention $4\times$ further, yet burns $160\ \mathrm{ms}$ buffering before compute even begins—crowding human conversational turn-taking (~$200\ \mathrm{ms}$).

<a name="sec-3-4-2"></a>

### 3.4.2 Ultra-Low Fixed Rates and Streaming Designs: FocalCodec, ZipCodec, TaDiCodec, and U-Codec

At the `6.25–12.5 Hz` ultra-low fixed-rate frontier, design centers on three hard constraints:
1. **Sequence-compression gain**: halving frame rate cuts downstream self-attention compute to $1/4$, extending long-audio context windows;
2. **Physical buffering floor**: fixed $12.5\ \mathrm{Hz}$ and $6.25\ \mathrm{Hz}$ impose $80\ \mathrm{ms}$ and $160\ \mathrm{ms}$ first-frame waits, pressing against live conversational turn-taking budgets;
3. **Streaming vs. offline split**: causal streaming relies on BSQ/spherical scalar quantization around `~0.80 kbps` for intelligibility, while offline diffusion/factorized routes push below `<0.1 kbps`.

<details><summary>📚 Extended Reading: Ultra-Low Fixed-Rate & Streaming Model Catalog (FocalCodec / ZipCodec / TaDiCodec / U-Codec)</summary>

- **Low-rate streaming (FocalCodec-Stream & ZipCodec)**. Offline **FocalCodec** (`2502.04465`) uses the first six WavLM-large layers, focal modulation, and $d=13$ **BSQ** ($V=8{,}192$) for **$162.5\ \mathrm{bps}$** at $12.5\ \mathrm{Hz}$. FocalCodec-Stream (`2509.16195`) uses causal distillation and has a theoretical latency of $80\ \mathrm{ms}$. At $0.80\ \mathrm{kbps}$ on LibriSpeech test-clean, its WavLM speaker embedding similarity (`Sim`) is **$97.0\%$**. On the same split, **ZipCodec** (`2609.11642`) at **$6.25\ \mathrm{Hz}$** and $0.80\ \mathrm{kbps}$ scores **$3.89$** on the `UTMOS` proxy and **$2.83\%$** Whisper-small `dWER`. Its theoretical latency is $160\ \mathrm{ms}$. Single-stream inference on an Intel i7-10875H takes $124.68\ \mathrm{ms}$ per step at the 99th percentile, excluding audio buffering and network transport.
- **Offline compression extremes (TaDiCodec & U-Codec)**: **TaDiCodec** (`2508.16790`) pairs text-aware diffusion with $d = 14$ BSQ at $6.25\ \mathrm{Hz}$ for **$87.5\ \mathrm{bps}$**; **U-Codec** (`2510.16718`) pushes fixed rates down to $5.0\ \mathrm{Hz}$ via factorized residual quantization.

</details>

Table 3-2 separates predicted naturalness (`UTMOS`), transcript differences (`dWER`) and speaker embedding similarity (`Sim`). Check the evaluation split, recognizer and embedding model before comparing scores in a column.

**Table 3-2: Slimmed Comparison of Ultra-Low-Bitrate and Streaming Generative Codecs on LibriSpeech `test-clean`**

| Codec Variant | Streaming / Latency | Rate / Bitrate | Quantizer Setup | UTMOS $\uparrow$ | dWER / Sim |
|---|---|---|---|---:|---|
| **Ground Truth** | — | — | — | $4.07\sim 4.09$ | $0.00\%$ / $100.0\%$ |
| **TaDiCodec** (`2508.16790`) | Offline diffusion | **$6.25\ \mathrm{Hz}$ / $0.0875\ \mathrm{kbps}$** | $1\times 16384$ BSQ | Separate harness | Separate harness |
| **FocalCodec @12.5** (`2502.04465`) | Offline ultra-low | $12.5\ \mathrm{Hz}$ / $0.16\ \mathrm{kbps}$ | $1\times 8192$ BSQ | **$4.22$** | $7.94\%$ / $93.9\%$ |
| **FocalCodec-S @50-65k** (`2509.16195`) | **Causal / 80 ms** | $50.0\ \mathrm{Hz}$ / $0.80\ \mathrm{kbps}$ | $1\times 65536$ BSQ | $3.85$ | $3.68\%$ / **$97.0\%$** |
| **ZipCodec** (`2609.11642`) | **Causal / 160 ms** | **$6.25\ \mathrm{Hz}$ / $0.80\ \mathrm{kbps}$** | Scalar spherical + WavLM | **$3.89$** | **$2.83\%$** / $98.0\%$ |

> The column retains the source label `Sim`. The 98.0% value comes from English LibriSpeech resynthesis in [ZipCodec Table 2](https://arxiv.org/html/2609.11642v1). When a paper does not distinguish `SIM-o` from `SIM-r`, check the reference audio processing before assigning either label.

<a name="sec-3-4-3"></a>

### 3.4.3 Variable Frame Rate (VFR), the RDPP Quadrilemma, and Acoustic BPE

**An 8-frame toy shows both the gain and the streaming jitter trap of VFR / Acoustic BPE**: Take 8 consecutive acoustic tokens `[a, a, a, a, b, c, c, d]`. A fixed grid consumes 8 slots. **Variable Frame Rate (VFR)** merges steady runs into `[a×4, b×1, c×2, d×1]` (4 units, $2\times$ shorter), while **Acoustic BPE** merges frequent adjacent pairs into new subword-like IDs ($2\sim 5\times$ shorter). In live streaming, however, once the run-length encoder receives the first `a`, **it must wait until frame 5 (`b`) arrives to know whether the run was four `a`s or five `a`s**—injecting variable lookahead jitter proportional to vowel length!

Non-uniform compression therefore shines mostly in offline long-context audio and high-throughput synthesis:

- **Dynamic VFR**: **FlexiCodec** (`2510.00981`) merges similar frames down to $3\sim 12.5\ \mathrm{Hz}$; **VARSTok** (`2509.04685`) and **DyCAST** (`2601.23174`) compress via density clustering and soft character alignment.
- **RDPP quadrilemma & text alignment**: Beyond classical Rate–Distortion–Perception, LLM speech tokenizers add a fourth axis—**autoregressive predictability (LM perplexity)**. **TASTE / TASTE2** (`2504.07053`, `2609.08956`) pool speech onto text positions; **LLM-Codec** (`2604.17852`) adds future-token prediction during training to lower LM perplexity.
- **Acoustic BPE** (`2310.14580`, `2407.03892`) shortens sequences by repeatedly merging frequent acoustic token pairs. To evaluate `codec_bpe` on vLLM, hold the model, concurrency and output duration fixed. Measure sequence compression and inference time separately.

Compression ratios measure both VFR merging and Acoustic BPE uniformly:

$$\rho_{\mathrm{VFR}} = \frac{T_{\mathrm{fixed}}}{T_{\mathrm{VFR}}}, \qquad \rho_{\mathrm{BPE}} = \frac{L_{\mathrm{raw}}}{L_{\mathrm{merged}}} \tag{3-26}$$

In `E03-12`, merging a 20-frame sequence with max span $L_{\max} = 4$ yields 9 units ($\rho_{\mathrm{VFR}} = \mathbf{2.2222}$); merging four `(1, 2)` pairs in a 14-token sequence leaves 10 tokens ($\rho_{\mathrm{BPE}} = \mathbf{1.4}$).

> **Section Failure Boundary**: Fixed $5\sim 6.25\ \mathrm{Hz}$ rates enforce a $160\sim 200\ \mathrm{ms}$ buffering floor that crowds sub-$200\ \mathrm{ms}$ live conversation, while multi-frame VFR and Acoustic BPE cannot close a merged span until it ends, adding variable lookahead jitter.

---

> **Mid-Chapter Checkpoint (Bridge to Part 2)**: Part 1 (§§3.1–3.4) compressed a $24\ \mathrm{kHz}$ waveform reliably into low-bitrate integer matrices `(B, T, Q)`. Part 2 (§3.5) turns to synthesis: how do neural vocoders and detokenizers reconstruct crisp, click-free waveforms from those integers in under 100 ms?

<a name="sec-3-5"></a>

## 3.5 Neural Vocoders and Streaming Reconstruction: Sliding-Window DiT vs. Causal Conv Code2Wav

Whether upstream stages emit Mel spectra, single-stream semantic tokens, or 16-layer RVQ matrices, the final mile relies on a **neural vocoder or detokenizer** to restore $16\sim 48\ \mathrm{kHz}$ waveforms.

<a name="sec-3-5-1"></a>

### 3.5.1 Time-Domain GANs vs. Spectral iSTFT: Checkerboard Aliasing and Snake Activation

Production vocoders divide into two camps:

- **Time-domain transposed convolution.** HiFi-GAN (`2010.05646`) combines multi-receptive-field residual blocks with MPD and MSD discriminators. BigVGAN (`2206.04658`) adds anti-aliased representations and periodic activations. Its Table 1 compares synthesis speed at 24 kHz.
- **Spectral synthesis.** Vocos (`2306.00814`) generates Fourier coefficients directly. APNet2 (`2311.11545`) predicts amplitude and phase in parallel. HiFTNet (`2309.09493`) retains transposed convolutions for upsampling before the inverse STFT. Check each speedup against its own hardware and baseline.

Three crisp signal-processing mechanisms govern vocoder audio quality:

#### 1. Transposed-Convolution Checkerboard Aliasing and Divisibility (`E03-13`)

Count kernel overlaps across 5 input frames (interior samples $n = 4\dots 8$, stride $S = 2$) to see checkerboard aliasing instantly:

- With kernel $K = 5$ (not divisible by $S = 2$), interior output coverage alternates **`..., 3, 2, 3, 2, 3, ...`**, injecting a harsh periodic buzz at $f_s / S$!
- With kernel $K = 4$ ($K \bmod S = 0$), interior coverage stays perfectly flat at **`..., 2, 2, 2, 2, ...`**, removing the buzz completely.

For a unit-weight transposed convolution of stride $S$ and kernel $K$ over $N_{\mathrm{in}}$ frames, overlap multiplicity at sample $n$ is:

$$m[n] = \sum_{t=0}^{N_{\mathrm{in}}-1} \mathbb{I}\!\left(tS \le n < tS + K\right) \tag{3-27}$$

Writing kernel width via Euclidean division $K = qS + r$ ($0 \le r < S$), any interior sample $K-1 \le n \le (N_{\mathrm{in}}-1)S$ is covered by $q+1$ integer frames $t$ satisfying $tS \le n < tS + K$ when $(n \bmod S) < r$, and by $q$ frames when $(n \bmod S) \ge r$. This produces a period-$S$ square-wave gain modulation that injects spectral aliasing at $f_s/S$ and its harmonics, vanishing if and only if $r = 0$ (i.e., $S \mid K$).

`E03-13` verifies that $K=5, S=2$ oscillates over **`[2.0, 3.0]`** internally, whereas $K=4, S=2$ locks flat at **`[2.0, 2.0]`**. Satisfying $S \mid K$ alone still cannot prevent learned filter weights and pointwise nonlinear activations from generating ultrasonic aliasing above $f_s/2$, which motivates BigVGAN's upsampled low-pass Snake block below.

#### 2. BigVGAN Snake Periodic Activation and Anti-Aliasing (`E03-13`)

Voice and instruments consist of periodic harmonics that plain ReLU lacks inductive bias for. BigVGAN uses the learnable-frequency ($\alpha > 0$) Snake activation—$2\times$ upsampling before each nonlinearity, filtering ultrasonic aliases with a Kaiser low-pass filter, then downsampling back:

$$f_\alpha(x) = x + \frac{1}{\alpha}\sin^2(\alpha x), \qquad f_\alpha'(x) = 1 + \frac{2\alpha\sin(\alpha x)\cos(\alpha x)}{\alpha} = 1 + \sin(2\alpha x) \ge 0 \tag{3-28}$$

The function satisfies $f_\alpha(0)=0$. Its derivative is nonnegative and vanishes only at isolated points, so the function is strictly increasing. For fixed $x$, the bound $|\sin(\alpha x)|\le |\alpha x|$ gives $0\le f_\alpha(x)-x\le\alpha x^2$. Hence the function approaches the identity as $\alpha\to0^+$. `E03-13` checks that function values increase strictly on a grid at $\alpha=2.0$.

#### 3. Spectral iSTFT Unit-Circle Phase Prediction and Tail Cache (`E03-14`)

Vocos and HiFTNet predict log-magnitude $\hat{a}[k,\ell]$ and unit-circle coordinates $(\cos\hat{\phi}, \sin\hat{\phi})$ rather than raw angles $\hat{\phi}$, avoiding the artificial $-\pi / +\pi$ wraparound jump. Since $N_{\mathrm{fft}} > H$, streaming iSTFT maintains a persistent overlap-add tail buffer:

$$\hat{X}[k,\ell] = \exp\!\left(\hat{a}[k,\ell]\right)\left(\cos\hat{\phi}[k,\ell] + \mathrm{j}\sin\hat{\phi}[k,\ell]\right), \qquad L_{\mathrm{tail}} = N_{\mathrm{fft}} - H \tag{3-29}$$

`E03-14` verifies $L_{\mathrm{tail}} = \mathbf{768}$ samples ($48\ \mathrm{ms}$ at $16\ \mathrm{kHz}$) for $N_{\mathrm{fft}} = 1024, H = 256$.

<a name="sec-3-5-2"></a>

### 3.5.2 The 2025 Architectural Fork: A Stopwatch Race for the First 80 ms (Sliding DiT vs. Causal Code2Wav)

![Figure 100: Two-stage sliding-window DiT flow-matching detokenizer versus zero-lookahead single-step causal Code2Wav](../figures_en/fig100_concept_code2wav_vs_dit.png)

**Three Steps to Read Figure 100 (a stopwatch race to emit the first playable audio)**:

1. **Top track (a) — Two-stage generative detokenizer (Qwen2.5-Omni / CosyVoice 2)**: Upstream emits single-stream semantic tokens without timbre. The decoder must buffer current block `b` (`blk = 24`) **and wait for future lookahead block `b+1` (red box)**, run a 22-layer sliding DiT for **10 Euler ODE steps** into Mel spectra, and vocode with BigVGAN—pushing first-packet latency to **500 ms–1 s+**. CosyVoice 2 shrinks lookahead to 2–3 tokens with HiFTNet for ~$150\ \mathrm{ms}$ TTS; SoundStorm and FlowDec follow the same iterative-refinement camp.
2. **Bottom track (b) — Single-step causal direct decode (Qwen3-Omni / Qwen3-TTS)**: Move timbre up front into 16 discrete codebooks! As soon as ① the MoE Talker emits frame-1 `CB0` ($80\ \mathrm{ms}$), ② a 5-layer lightweight MTP (~80M) fills `CB1..15` inside the frame, and ③ ~200M strictly causal **Code2Wav** runs **one forward conv pass**—two-stage upsampling `[8,5,4,3]` $\times$ `[2,2]` $= 1{,}920\times$ (matching Mimi)—to play ④ 1,920 samples immediately, hitting **`97 ms`** TTS and **`234 ms`** omni cold-start latency!
3. **Read the bottom summary bar**: Whether you need a sliding-window DiT depends on whether upstream tokens carry timbre—single-stream semantics keep the LM head tiny but push the latency bill onto the vocoder, whereas 16-codebook causal decoding eliminates lookahead blocks and multi-step ODE loops altogether.

<a name="sec-3-5-3"></a>

### 3.5.3 Click-Free Streaming Engineering: Causal Ring Buffers vs. Complementary Hann OLA Crossfade

Running a non-causal vocoder chunk by chunk with zero padding injects harsh phase jumps (clicks) at every seam. Production systems fix boundaries with two exact mathematical tools.

#### 1. Strictly Causal Conv1D with Ring State Caches (5-Frame Array Trace, `E03-14`)

For strictly causal layer $l$ with kernel $K_l$ and dilation $d_l$, pad left-only with $P_{\mathrm{left},l} = (K_l - 1)d_l$ zeros (zero right padding):

$$\mathbf{y}_t^{(l)} = \mathbf{b}_l + \sum_{k=0}^{K_l - 1} \mathbf{W}_{l, k}\,\mathbf{x}_{t - (K_l - 1 - k)d_l}^{(l)}, \qquad C_l = (K_l - 1)d_l \tag{3-30}$$

**5-frame array trace showing bit-exact parity**: Set $K = 3, d = 1$, requiring ring buffer $\mathbf{B}$ of length $C = 2$ (initially `[0, 0]`). Stream `[x0, x1, x2, x3, x4]` in two uneven chunks:

- **Chunk 1 `[x0, x1]` arrives**: Concatenate `[0, 0, x0, x1]`, compute `y0(0,0,x0)` and `y1(0,x0,x1)`, then save the trailing 2 frames **`[x0, x1]`** into $\mathbf{B}$.
- **Chunk 2 `[x2, x3, x4]` arrives**: Concatenate `[x0, x1, x2, x3, x4]`, compute `y2(x0,x1,x2)`, `y3(x1,x2,x3)`, `y4(x2,x3,x4)`, and save `[x3, x4]` into $\mathbf{B}$.

Every single output sees the exact same 3 historical inputs as full-sequence offline causal inference, with **exact $0\%$ redundant compute**; total vocoder cache memory is fixed at $\sum_l C_{\mathrm{in},l}(K_l - 1)d_l$—strictly $O(1)$ with respect to both utterance length $T$ and chunk size $B$! On two dilated causal layers (caches `[2, 4]`) fed uneven chunks `[1, 3, 5, 7, 11, 13]`, `E03-14` measures max error **$4.44 \times 10^{-16}$**.

#### 2. Complementary Hann OLA Crossfade for Non-Causal Chunks (`E03-15`)

When reusing non-causal checkpoints (standard HiFi-GAN / BigVGAN), compute an extra overlap margin $L_{\mathrm{ovl}}$, trim zero-padded edges, and crossfade seams with a **complementary half-Hann window**:

$$\begin{aligned}
w_{\mathrm{in}}[n] &= \frac{1}{2}\!\left(1 - \cos\frac{\pi (n + 0.5)}{L_{\mathrm{ovl}}}\right), \qquad
w_{\mathrm{out}}[n] = 1 - w_{\mathrm{in}}[n] \implies w_{\mathrm{out}}[n] + w_{\mathrm{in}}[n] \equiv 1, \\
y_{\mathrm{seam}}[n] &= w_{\mathrm{out}}[n]\, y_{\mathrm{prev}}[n] + w_{\mathrm{in}}[n]\, y_{\mathrm{next}}[n], \qquad
\Omega(\rho) = \frac{\rho}{1 - \rho}
\end{aligned} \tag{3-31}$$

In Eq. (3-31), the half-sample offset $(n+0.5)/L_{\mathrm{ovl}}$ keeps window values strictly inside $(0, 1)$ and enforces mirror symmetry $w_{\mathrm{in}}[L_{\mathrm{ovl}}-1-n] = w_{\mathrm{out}}[n]$.

With overlap ratio $\rho = L_{\mathrm{ovl}} / L_{\mathrm{chunk}}$, each chunk emits only $H_{\mathrm{hop}} = (1-\rho)L_{\mathrm{chunk}}$ new samples, giving compute multiplier $L_{\mathrm{chunk}}/H_{\mathrm{hop}} = 1 + \rho/(1-\rho)$ and redundant overhead $\Omega(\rho) = \rho/(1-\rho)$: $0$ at $\rho=0$, $33.3\%$ at $\rho=0.25$, $100\%$ at $\rho=0.5$, and diverging as $\rho \to 1$.

Linear complementary Hann blending yields zero gain ripple for in-phase splices, but carries an **anti-phase failure boundary**: when two non-causal chunks arrive out of phase by $\Delta\phi \approx \pi$ ($y_{\mathrm{next}} \approx -y_{\mathrm{prev}}$), the window midpoint evaluates to $y_{\mathrm{seam}} = 0.5 y_{\mathrm{prev}} + 0.5(-y_{\mathrm{prev}}) = 0$, causing audible volume dips or comb notching (amplitude-preserving Hann windows suit coherent speech, whereas power-preserving $\sqrt{w}$ crossfades fit uncorrelated noise).

On four 240 Hz chunks with $0.75\ \mathrm{rad}$ phase offsets (`E03-15`), hard-cut seam diff `0.3435` drops $5.08\times$ to `0.0677` under 128-sample OLA with exact `0.0` window-sum error.

![Figure 18: Waveform boundary continuity comparison for streaming vocoders and OLA redundant-compute overhead curve](../figures_en/fig18_ch03_vocoder_streaming_ola.png)

**Three Steps to Read Figure 18**:

1. **Inspect the `20.0 ms` cliff in panel (a)**: Red dotted stateless hard cutting drops straight off a vertical cliff at `20.0 ms` and leaves phase-mismatch spikes across `20–22 ms`—producing audible clicks. Blue dashed 4 ms Hann OLA smooths the jump, while solid teal causal ring caching overlaps offline ground truth identically.
2. **Read panel (b)'s dual y-axes**: Raising OLA overlap from `0%` to `50%` drives boundary error (red solid, left axis) from `-6 dB` down to `-58 dB`, but pushes redundant forward compute (blue dashed, right axis) up to **`100%`** (2× cost).
3. **Check the bottom green dash-dot line**: Strict causal ring caching stays at `0%` compute overhead with exact **`0.0e+00`** error (plotted at `-70 dB` solely as a log floor).

#### 3. Listening Comparison (Group B): Hard-Cut Clicks vs. Complementary Hann OLA

These $2$ deterministic $16\ \mathrm{kHz}$, $2.56\ \mathrm{s}$ harmonic vowel streams alternate $2.2\ \mathrm{rad}$ phase offsets every **$160\ \mathrm{ms}$** (`0.16 s, 0.32 s, 0.48 s, ...`) at shared gain `0.861948` (see [MANIFEST.json](../codes/chapters/ch03/audio/MANIFEST.json); lower volume before playback):

| Audio Clip (2.56 s, shared gain `0.861948`) | RMS / Peak (dBFS) | Max Seam Diff / Click Ratio | Key Timestamps & Perceptual Impression |
|---|---:|---|---|
| [`ch03_chunk_hard_click.wav`](../codes/chapters/ch03/audio/ch03_chunk_hard_click.wav) | $-8.28$ / $-1.41$ | **`1.0580`** / **`57.38×`** | Harsh periodic "tick, tick" pops every `0.16 s` (`0.16 / 0.32 / 0.48 s...`) |
| [`ch03_chunk_ola_smooth.wav`](../codes/chapters/ch03/audio/ch03_chunk_ola_smooth.wav) | $-8.45$ / $-1.41$ | **`0.0555`** / **`3.06×`** | `16 ms` complementary Hann OLA removes pops, cutting seam jump $19\times$ |

> **Auditory Takeaway**: Offline vocoder weights can never be shipped with stateless hard chunking. Prefer ring buffers that reuse convolution states to avoid redundant computation when the model is natively causal (Mimi / Code2Wav), and reserve overlap plus complementary Hann OLA for non-causal checkpoints.

<a name="sec-3-5-4"></a>

### 3.5.4 First-Packet Streaming Latency Decomposition and NFE / CFG Compute Scaling

Summing chunk buffering, lookahead, acoustic offset, and compute yields total first-packet latency alongside Code2Wav's upsampling chain:

$$L_{\mathrm{total}} = \underbrace{\frac{B_{\mathrm{blk}}}{f_r}}_{L_{\mathrm{chunk}}} + \underbrace{\frac{B_{\mathrm{la}}}{f_r}}_{L_{\mathrm{lookahead}}} + \underbrace{\frac{\Delta_{\mathrm{ac}}}{f_r}}_{L_{\mathrm{delay}}} + L_{\mathrm{compute}}, \qquad U_{\mathrm{Code2Wav}} = (8 \times 5 \times 4 \times 3) \times (2 \times 2) = 1{,}920 \tag{3-32}$$

When applying Eq. (3-32), distinguish **real-time encoder capture** from **autoregressive decoder generation**: a streaming encoder (such as Mimi) must wait on the physical wall clock to collect $B_{\mathrm{blk}}/f_r = 80\ \mathrm{ms}$ of audio samples, whereas a TTS or Talker decoder generates tokens much faster than real time ($\mathrm{RTF} \ll 1$), so waiting for $B_{\mathrm{blk}} + B_{\mathrm{la}}$ output tokens spends LM compute time rather than full audio duration.

This explains why Qwen3-TTS-12Hz measures `93 ms` LM TTFP plus `4 ms` decoding (`97 ms` total) while CosyVoice 2 measures roughly `150 ms`: Figure 19 shows the 2-token lookahead budget (`40 + 80 + 30 = 150 ms`), while `E03-16` separately evaluates the 3-token lookahead algorithmic budget (`40 + 120 = 160 ms`).

Before reading Figure 19(b), lock in two recurring diffusion terms: **NFE (Number of Function Evaluations)** counts how many sequential neural forward passes an ODE solver runs (e.g., 10 Euler steps $= \mathrm{NFE} = 10$); **CFG (Classifier-Free Guidance)** runs both conditional and unconditional branches at every ODE step to sharpen output, doubling per-step compute (Chapters 5 and 8).

![Figure 19: First-packet latency breakdown comparing causal direct decoding vs. sliding-window DiT, plus NFE and CFG compute amplification](../figures_en/fig19_ch03_causal_vs_dit_latency.png)

**Three Steps to Read Figure 19** (paired with `E03-16`):

1. **Check the `200 ms` blue conversational threshold in panel (a)**: `Qwen3-TTS-12Hz Code2Wav` reaches **`97 ms`** as LM TTFP `93 ms` plus decode `4 ms` (0.6B measured; `101 ms` for 1.7B); `CosyVoice 2 Chunk OT-CFM` (`≈150 ms`; $160\ \mathrm{ms}$ with 3-token lookahead) and `Mimi + Moshi` ($160\ \mathrm{ms}$ algorithmic / $200\ \mathrm{ms}$ measured) all meet or sit right at the 200 ms line. The sole authority for latency decomposition is Chapter 14; this section reports only this model's measured value. The bar uses an illustrative 80 ms buffer plus 17 ms compute. The model measurement uses different stages.
2. **Check Qwen2.5-Omni sliding-window DiT's clock**: Its first window waits for `24` current frames + `24` lookahead frames (48 frames total). In the HF DiT implementation, `repeats=2` expands the upstream $25\ \mathrm{Hz}$ Talker tokens into **$50\ \mathrm{Hz}$** mel frames (two frames per token), while `block_size` uses the config default of 24 and counts this 48-frame window. On the $50\ \mathrm{Hz}$ acoustic clock, $48 \times 20 = 960\ \mathrm{ms}$ of buffering plus ~$80\ \mathrm{ms}$ of ODE compute gives **`1,040 ms`**; there is no second $25\ \mathrm{Hz}$ clock. Large lookahead blocks still push onset into the second range.
3. **Compare compute slopes in panel (b)**: Bottom green dash-dot single-step causal conv (Code2Wav / Mimi) stays constant at **`1×`** regardless of NFE, whereas sliding-window DiT sums a fixed `0.55×` BigVGAN vocoding cost plus per-step ODE cost—reaching $0.55 + 1.65 \times 10 = \mathbf{17.05\times}$ with CFG at the default 10-step Euler line (red solid, annotated `~17×`) and $0.55 + 0.85 \times 10 = \mathbf{9.05\times}$ even without CFG.

> **⚠️ Multi-Microphone Far-Field Phase-Collapse Warning (Mono Codecs → Ch. 18 Spatial Array Bridge)**
> Every discrete neural codec in this chapter (EnCodec, DAC, Mimi, Qwen-TTS-Tokenizer) optimizes **monaural perceptual reconstruction**: running RVQ and neural vocoding independently per microphone channel before beamforming injects uncorrelated phase jitter that destroys inter-channel phase differences and First-Order Ambisonics (FOA) active intensity vectors (see [Chapter 18 §18.2 & Figure 70](18_spatial-array-enhancement-bridge.md#sec-18-2)). Always run linear beamforming and observation adding upstream of single-channel neural tokenization.

<a id="omni-mini-2"></a>

> **🔧 Omni-Mini Zero-GPU Station 2 / 9 (Day 4 · Residual Vector Quantization & Bitrate Ledger)**
> Building on [Station 1b](02_acoustic-frontends-ssl.md#omni-mini-1b), audition codebook depth in [Browser Lab 01](../assets/readme/lab/lab01_mel_rvq_codec.html?lang=en), then code the multi-stage RVQ residual loop and exact bitrate formula.
>
> - **Verify reference oracle**: `python3 -m codes.chapters.ch03.chapter03_experiments --exercise E03-08` and `--exercise E03-11`
> - **Zero-leakage student workspace**: Implement `todo_e03_08_rvq_loop` and `todo_e03_11_codec_bitrate_bps` in `codes/chapters/ch03/student/stubs.py`, then run `--mode student --check-student`.
> - **Next stop**: Proceed to [Chapter 4 · Station 3](04_asr-translation-speaker.md#omni-mini-3) to master single-stream listening via CTC decoding.

---

<a name="sec-3-6"></a>

## 3.6 Failure Boundaries, Codec Selection, and 20 Exercises (E03-01 to E03-20)

<a name="sec-3-6-1"></a>

### 3.6.1 Out-of-Domain Artifact Probe and Chapter Failure Ledger

Audio evaluation must also probe how low-bitrate codecs degrade on out-of-domain acoustics (polyphonic music, sharp fricatives, laughter, and lexical tones). Codecs trained strictly on clean read speech with speech-SSL distillation (Mimi, BigCodec, S3Tokenizer) concentrate codes in low-frequency formant subspaces, suffering chord collapse on active high-frequency inputs. Define out-of-domain SNR drop:

$$\Delta \mathrm{SNR}_{\mathrm{OOD}} = \mathrm{SNR}_{\mathrm{speech}} - \mathrm{SNR}_{\mathrm{OOD}} \tag{3-33}$$

In `E03-17`, fitting $K=16$ codes on low-frequency-dominant speech yields **`3.411 dB`** in-domain SNR, plunging to **`0.372 dB`** on high-frequency OOD inputs—a **`3.04 dB`** collapse. The table below consolidates all six falsifiable failure boundaries in this chapter:

| Mechanism | Valid Regime | One-Sentence Falsifiable Failure Boundary | Engineering Remedy / Alternative |
|---|---|---|---|
| **Naive VQ + STE** | Small vocab, stationary latents | At $V \ge 4096$ under drift without EMA/SimVQ/$\ell_2$-norm, utilization often falls below $25\%$ and STE ignores angle bias | Switch to FSQ/BSQ, or enable SimVQ + Rotation Trick + EMA reset |
| **Even-level FSQ** | Any integer $L_j \ge 2$ | Rounding $u_j \in (-h_j, h_j)$ directly before shifting on even $L_j$ loses $1$ level per axis due to unreachable open endpoints (e.g., $L_j=4$ leaves $3$ levels and $L_j=2$ collapses to $1$) | Strictly add $h_j$ before rounding per Eq. (3-15) |
| **Serial RVQ distillation** | Balance semantics and quality | If the first stage prioritizes phonetics, later stages must still reconstruct acoustic detail. Compare ABX error and MUSHRA scores within the same listening panel | Compare Mimi parallel Split-RVQ with dual-stream feature fusion (DualCodec / X-Codec 2.0) |
| **Mimi cross-table bias** | Matched bitrate & token rate | Mixing Mimi truncation depths (6/8/16-cb $= 0.83 / 1.10 / 2.20\ \mathrm{kbps}$) manufactures a spurious $+0.89$ PESQ gap | Lock bitrate and active codebook depth $Q$ before comparing |
| **Speech-only codebooks** | Clean read or dialogue voice | Speech-distilled codebooks collapse on polyphonic music/SFX because high-frequency subspaces go uncovered (`E03-17`) | Use DAC 44.1k, APCodec 48k, SemantiCodec, or DashengTokenizer |
| **Non-causal hard chunks** | Offline full-utterance synth | Hard-chunking non-causal HiFi-GAN/BigVGAN injects seam clicks dozens of times louder than interior audio | Use causal ring caches (Code2Wav / Mimi) or complementary Hann OLA |

<a name="sec-3-6-2"></a>

### 3.6.2 Engineering Selection Matrix: Recommended Starting Points Across Six Workloads

Balancing latency budgets, acoustic domains, and license compliance (registry in [`SOURCES.lock.json`](../codes/chapters/ch00/SOURCES.lock.json), detailed audit in Chapter 15), the matrix below gives recommended starting points for six workloads:

| Workload | Recommended Codec / Tokenizer | Recommended Vocoder / Decoder | Rate / Bitrate / Latency | Primary Engineering Rationale |
|---|---|---|---|---|
| **Ultra-low-latency full-duplex voice** | **MOSS-Audio-Tokenizer** / **Mimi (8/16-cb)** / **Qwen-TTS-12Hz** | Built-in causal decoder / **Code2Wav** | 12.5 Hz · 1.1–2.2 kbps · 80–97 ms | Strictly causal ring cache, zero lookahead, click-free first-frame play (Ch. 6, 9) |
| **Zero-shot expressive TTS** | **S3Tokenizer ($3^8$)** / **Qwen-TTS-12Hz** / **LongCat-Audio-Codec** | **CosyVoice 2/3 OT-CFM + HiFTNet** / **Code2Wav** | 12.5–25 Hz · 0.32–2.2 kbps · 97–150 ms | Clean semantics for cloning, or 16-cb MTP skipping large-window ODE (Ch. 5) |
| **Minimal-diff text LLM adaptation** | **NeuCodec (Apache-2.0)** / **X-Codec 2.0 ($4^8$)** | Built-in single-stream decoder / **Vocos** | 25–50 Hz · 0.40–0.80 kbps | Collapse-free single codebook for direct vocab expansion; prefer clean NeuCodec commercially |
| **Ultra-low-bandwidth telecom / archival** | **FocalCodec (BSQ)** / **TaDiCodec** / **ZipCodec** | Causal spherical decoder (ZipCodec) or diffusion | 6.25–12.5 Hz · 0.0875–0.80 kbps | Extreme compression; accepts $\ge 160\ \mathrm{ms}$ frame floor or relaxed phase |
| **Music & general SFX generation** | **DAC (44.1k)** / **Oobleck VAE** / **Higgs v2** / **FlowDec (48k)** | **BigVGAN v2** / **Vocos** / **CFM postfilter** | 25–150 Hz · 2.0–8.0 kbps or continuous | Preserves full-band harmonics and polyphonic phase (Ch. 8) |
| **Long audiobooks / offline batch** | **FlexiCodec (VFR)** / **U-Codec (5 Hz)** / **Acoustic BPE** | Offline batch or streaming OLA vocoder | 3–6.25 Hz dynamic or merged | Slashes long-context quadratic attention when sub-100 ms chat is unneeded |

<a name="sec-3-6-3"></a>

### 3.6.3 Twenty Zero-GPU Hands-On Exercises (`E03-01` to `E03-20`)

All 20 deterministic experiments (`seed = 202603`, runtime $< 0.3\ \mathrm{s}$) reside in [`vq_rvq_fsq.py`](../codes/chapters/ch03/core/vq_rvq_fsq.py), [`vocoder_gan_flow.py`](../codes/chapters/ch03/core/vocoder_gan_flow.py), and [`tonal_pitch_collapse.py`](../codes/chapters/ch03/core/tonal_pitch_collapse.py), run via [`chapter03_experiments.py`](../codes/chapters/ch03/chapter03_experiments.py) from the repository root:

```bash
.venv/bin/python -m codes.chapters.ch03.chapter03_experiments --lang en
.venv/bin/python -m codes.chapters.ch03.examples.generate_ch03_audio --check
```

The $20$ exercises follow a **4-tier progressive roadmap**. Try deriving each problem for $2$ minutes before opening the hint and reference answer:

| Exercise Tier | Exercise IDs | Core Training Focus | Suggested Approach |
|---|---|---|---|
| **Tier 1 · Losses & Quantization Gradients** | [E03-01](#e03-01)–[E03-06](#e03-06) | MR-STFT, GAN Hinge/FM, STE, EMA reset, SimVQ & Rotation Trick | Hand math + CPU check |
| **Tier 2 · Quantizer Families** | [E03-07](#e03-07)–[E03-09](#e03-09) | DAC spherical identity, 8-stage RVQ decay/truncation & FSQ/LFQ/BSQ | Formulas + Lab 1 sliders |
| **Tier 3 · Disentanglement & Low Rates** | [E03-10](#e03-10)–[E03-12](#e03-12), [E03-19](#e03-19)–[E03-20](#e03-20) | Mimi Split-RVQ & distillation, 3-bitrate trap, ultra-low/VFR & BPE | Metric audit + script check |
| **Tier 4 · Streaming Vocoders & Closure** | [E03-13](#e03-13)–[E03-18](#e03-18) | Checkerboard/Snake, ring cache, Hann OLA, latency, OOD & closure | End-to-end verification |

<a id="e03-01"></a>

#### E03-01: Multi-Resolution STFT Sensitivity to Phase Shift vs. Envelope Distortion

**Problem** (zero-GPU code experiment): Synthesize a $2{,}048$-sample, $16\ \mathrm{kHz}$ two-harmonic reference $y(t) = 0.6\sin(2\pi\cdot 220 t) + 0.3\sin(2\pi\cdot 880 t)$, a pure phase-shifted signal ($+0.8, -1.1\ \mathrm{rad}$), and an envelope-distorted signal (second harmonic changed to $0.12\sin(2\pi\cdot 1200 t)$). Using Eqs. (3-1)–(3-2) across $(256, 64, 256)$, $(512, 128, 512)$, and $(1024, 256, 1024)$, find spectral convergence and total MR-STFT loss for all three cases.

<details>
<summary>💡 Hint</summary>

1. Run `chapter03_experiments` and inspect `sc` (spectral convergence) and `mag` (log-magnitude $L_1$) separately.
2. **Common pitfall**: Under pure phase shift, spectral convergence is near zero, yet total loss is non-zero (`0.349`) because finite-window truncation perturbs tiny near-zero log-magnitude bins.

</details>

<details>
<summary>🔑 Key Step</summary>

- **Identical vs. phase-shifted**: Identical input yields exact **`0.0`**; pure phase shift yields spectral convergence **`0.0021`** and total loss **`0.3490`**.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Envelope distortion**: Shifting harmonic frequency and amplitude spikes spectral convergence $>200\times$ to **`0.4814`** and total MR-STFT loss to **`1.3313`**.

</details>

<a id="e03-02"></a>

#### E03-02: Hand-Verified GAN Hinge Objectives and Normalized Feature Matching

**Problem** (hand math + check): Discriminator outputs are $[1.2, 0.8, 0.5, 1.5]$ on real audio, $[-0.9, -0.4, -1.3, -0.2]$ on a weak generator, and $[0.8, 0.9, 1.1, 0.7]$ on a strong generator. Feature maps are Layer 1 real $\begin{bmatrix}1.0 & -2.0\\ 0.5 & 1.5\end{bmatrix}$ vs. fake $\begin{bmatrix}0.9 & -1.8\\ 0.6 & 1.4\end{bmatrix}$, and Layer 2 real $[0.8, 0.2]$ vs. fake $[0.7, 0.3]$. Using Eqs. (3-3)–(3-4), hand-compute discriminator Hinge loss, weak/strong codec generator Hinge losses, and two-layer mean normalized feature-matching loss.

<details>
<summary>💡 Hint</summary>

1. Hinge clamps at $\max(0, \cdot)$: real scores above $+1$ and fake scores below $-1$ contribute zero.
2. **Common pitfall**: Eq. (3-4) divides each layer's $L_1$ error by that layer's real $L_1$ norm *before* averaging across layers—do not sum numerators and denominators across layers first!

</details>

<details>
<summary>🔑 Key Step</summary>

- **Hinge losses**: Under the weak generator, real branch $\operatorname{mean}([0, 0.2, 0.5, 0]) = 0.175$ plus fake branch $\operatorname{mean}([0.1, 0.6, 0, 0.8]) = 0.375$ yields discriminator loss **`0.55`**; codec generator loss drops from **`1.70`** (weak) to **`0.15`** (strong).

</details>

<details>
<summary>✅ Final Answer</summary>

- **Feature matching**: Layer 1 gives $0.125 / 1.25 = 0.10$, Layer 2 gives $0.10 / 0.50 = 0.20$, averaging to **`0.15`**.

</details>

<a id="e03-03"></a>

#### E03-03: VQ-VAE STE Forward Equivalence and Analytical Commitment Gradient

**Problem** (hand math + check): Given $2 \times 2$ latents $\mathbf{Z}_e = \begin{bmatrix}1.2 & -0.7\\ -0.8 & 0.9\end{bmatrix}$, codebook $\mathbf{E} = \begin{bmatrix}1.0 & -1.0\\ -1.0 & 1.0\\ 0.0 & 0.0\end{bmatrix}$, and $\beta_{\mathrm{cmt}} = 0.25$, use Eq. (3-5) to compute nearest indices, forward STE max discrepancy vs. $\mathbf{Z}_q$, element-averaged codebook loss, and the analytical commitment gradient w.r.t. $z_{e,0,0}$ checked against central finite differences ($\epsilon = 10^{-6}$).

<details>
<summary>💡 Hint</summary>

1. Compute squared Euclidean distance from each frame to all 3 codewords; under full-tensor averaging, divide by $TD = 2 \times 2 = 4$.
2. Include the factor $2\beta_{\mathrm{cmt}} / (TD)$ when differentiating the commitment loss w.r.t. $z_{e,0,0}$.

</details>

<details>
<summary>🔑 Key Step</summary>

- **Indices and forward identity**: Frame 0 hits entry 0 (sq. dist. $0.13$), frame 1 hits entry 1 (sq. dist. $0.05$), giving indices **`[0, 1]`** and exact **`0.0`** forward STE error.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Loss and gradient**: Codebook loss $(0.13 + 0.05)/4 = \mathbf{0.045}$; analytical partial $\frac{2\times 0.25}{4}\times 0.2 = \mathbf{0.025}$, matching finite differences within **$2.75 \times 10^{-12}$**.

</details>

<a id="e03-04"></a>

#### E03-04: Codebook Collapse Under Drift and EMA + Dead-Code Reset Recovery

**Problem** (zero-GPU code experiment): Take codebook $V = 32, D = 4$ with $28$ entries shifted $+6.0$ off a zero-mean Gaussian manifold ($160$ frames, $\sigma = 0.5$). Using Eqs. (3-6)–(3-7), compare utilization and perplexity under naive lookup vs. $4$ EMA + dead-code reset steps ($\gamma = 0.8$, threshold $1.5$), reporting total resets.

<details>
<summary>💡 Hint</summary>

1. Shifting $28$ entries to $+6.0$ makes them unlikely to be selected. This batch has an initial utilization of $4/32 = 12.5\%$.
2. Track how dead-code resets respawn cold entries onto active batch vectors across the 4 steps.

</details>

<details>
<summary>🔑 Key Step</summary>

- **Initial collapse**: Only $4/32$ codes fire: utilization **`0.125`** ($12.5\%$), perplexity **`3.595`**.

</details>

<details>
<summary>✅ Final Answer</summary>

- **EMA reset recovery**: Over $4$ steps with **$33$** cumulative resets, utilization reaches **`1.0`** ($100\%$) and perplexity climbs to **`29.021`** (near full entropy $32$).

</details>

<a id="e03-05"></a>

#### E03-05: SimVQ Global Coupled Codebook Updates via $\mathbf{C}_{\mathrm{eff}} = \mathbf{C}\mathbf{W}$

**Problem** (derivation + zero-GPU check): Take frozen basis $\mathbf{C} \in \mathbb{R}^{16 \times 4}$ and trainable $\mathbf{W} \in \mathbb{R}^{4 \times 4}$ (initialized $\mathbf{I}_4$) forming $\mathbf{C}_{\mathrm{eff}} = \mathbf{C}\mathbf{W}$ (Eq. 3-8). When a single input hits only codeword 0 and takes one SGD step ($\eta = 0.5$), compare how many effective codewords move under direct VQ vs. SimVQ.

<details>
<summary>💡 Hint</summary>

1. Inspect $\Delta\mathbf{C}_{\mathrm{eff}} = -\eta(\mathbf{C}\mathbf{C}^\top)\mathbf{G}_{\mathrm{eff}}$ in Eq. (3-8): every row of $\mathbf{C}$ with a non-zero dot product against row 0 moves simultaneously!
2. Assume a nonzero gradient. If only row $0$ is hit, its update stays isolated when that row is orthogonal to every other row. Guaranteeing isolation for every possible single hit requires mutually orthogonal rows of $\mathbf{C}$. An identity matrix would work in a different shape. Here $16$ nonzero rows cannot all be mutually orthogonal in $4$ dimensions.

</details>

<details>
<summary>🔑 Key Step</summary>

- **Direct VQ vs. SimVQ**: Direct VQ moves only **`1`** codeword (row 0); SimVQ couples all non-orthogonal rows through shared $\mathbf{W}$ and moves all **`16 / 16`** effective codewords at once.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Physical takeaway**: Adding one shared linear projection turns isolated point updates into global rotation/scaling of the entire table, suppressing dead codes algebraically.

</details>

<a id="e03-06"></a>

#### E03-06: Rotation Trick Orthogonality, Forward Equivalence, and Gradient Rotation

**Problem** (hand math + check): Using Eqs. (3-9)–(3-10) on frame 0 with $\mathbf{z}_e = [2.0, 0.0, 0.0]^\top$, $\mathbf{z}_q = [0.0, 1.5, 0.0]^\top$, and upstream gradient $\mathbf{g} = [1.0, 0.0, 0.0]^\top$, find scale $\lambda_0$, orthogonality and forward errors of $\mathbf{R}_0$, and backward gradient $\nabla_{\mathbf{z}_e}\mathcal{L}$.

<details>
<summary>💡 Hint</summary>

1. $\mathbf{z}_e$ lies on $+x$ and $\mathbf{z}_q$ on $+y$, so $\mathbf{R}_0$ rotates $+x$ counterclockwise by $+90^\circ$ onto $+y$.
2. **Common pitfall**: Backpropagation applies the transpose $\mathbf{R}_0^\top$ (clockwise $-90^\circ$); dropping the transpose flips the sign from $-y$ to $+y$!

</details>

<details>
<summary>🔑 Key Step</summary>

- **Scale and orthogonality**: $\lambda_0 = 1.5 / 2.0 = \mathbf{0.75}$; orthogonality error and forward reconstruction error both equal **$4.44 \times 10^{-16}$**.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Rotated backward gradient**: $\mathbf{R}_0^\top [1, 0, 0]^\top = [0, -1, 0]^\top$, scaled by $\lambda_0$ to **`[0.0, -0.75, 0.0]^\top`**.

</details>

<a id="e03-07"></a>

#### E03-07: DAC Factorized $\ell_2$-Normalized VQ Spherical Identity and Scale Invariance

**Problem** (hand math + zero-GPU check): Project $24$ frames of $16$-dim latents via $\mathbf{W}_{\mathrm{in}} \in \mathbb{R}^{16 \times 8}$ and run $\ell_2$-normalized VQ against $32$ unit codewords (Eq. 3-13). Verify: (1) max error of $\|\hat{\mathbf{u}}_t - \hat{\mathbf{e}}_k\|_2^2 = 2 - 2\langle\hat{\mathbf{u}}_t, \hat{\mathbf{e}}_k\rangle$; (2) index invariance when scaling all inputs by $5\times$.

<details>
<summary>💡 Hint</summary>

1. Expand $\|\hat{\mathbf{u}} - \hat{\mathbf{e}}\|_2^2 = \|\hat{\mathbf{u}}\|_2^2 + \|\hat{\mathbf{e}}\|_2^2 - 2\langle\hat{\mathbf{u}}, \hat{\mathbf{e}}\rangle$ and substitute unit norms $1$.
2. Positive scalar $c = 5$ cancels identically in $(c\mathbf{u}) / \|c\mathbf{u}\|_2$.

</details>

<details>
<summary>🔑 Key Step</summary>

- **Spherical identity and scale invariance**: Max discrepancy across all $24 \times 32$ pairs is **$8.88 \times 10^{-16}$**; scaling inputs by $5\times$ keeps all $24$ indices **$100\%$ identical**.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Physical takeaway**: Factorized low-dim projection plus unit-sphere normalization eliminates norm drift, underpinning DAC's high codebook utilization.

</details>

<a id="e03-08"></a>

#### E03-08: Eight-Stage RVQ SNR Decay, Truncation Equivalence, and Axis Bridging

**Problem** (zero-GPU code experiment): Fit an $8$-stage RVQ ($8$ codewords/stage) on $128 \times 8$ Gaussian latents via Eq. (3-12) and record cumulative SNR ($\mathrm{dB}$) at $Q \in \{1, 2, 4, 8\}$. Verify that $Q_{\mathrm{drop}} = 4$ truncated inference matches stage 4 of the full 8-stage run identically, and transpose `(128, 8)` to codebook-first layout.

<details>
<summary>💡 Hint</summary>

1. Run `chapter03_experiments` and compare isotropic Gaussian gains (~$+2.2\ \mathrm{dB}$/stage) against Figure 14's speech gains (front-loaded in stages 1–2).
2. LLMs expect `(T, Q)`, while EnCodec/Mimi expect `(Q, T)`—always transpose explicitly at boundaries.

</details>

<details>
<summary>🔑 Key Step</summary>

- **SNR progression**: Cumulative SNR at $Q = 1, 2, 4, 8$ equals **`2.256`, `4.482`, `8.975`, `18.116 dB`**.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Truncation and layout**: Stage-4 truncated MSE matches the full 8-stage run within $< 10^{-12}$; codebook-first shape is **`(8, 128)`**.

</details>

<a id="e03-09"></a>

#### E03-09: Implicit Lookup-Free Quantizers — FSQ, LFQ, and BSQ Error Bounds

**Problem** (hand math + zero-GPU check): Using Eqs. (3-15)–(3-17): (1) compute implicit vocabularies for S3Tokenizer $[3]^8$, X-Codec 2.0 $[4]^8$, and NeuCodec `[4]*8`, plus NeuCodec's $50\ \mathrm{Hz}$ decimal bitrate; (2) check NeuCodec mixed-radix round-trip error; (3) test $d = 13$ BSQ max squared error across $64$ frames against $2(1 - 1/\sqrt{d})$; (4) verify at $d = 6, \gamma = 1.0$ that LFQ assigns lower entropy loss to uniform spread than to constant collapse.

<details>
<summary>💡 Hint</summary>

1. Part (1) is pure hand arithmetic: $3^8 = 6{,}561$, $4^8 = 2^{16} = 65{,}536$, and $16\ \mathrm{bits/frame} \times 50\ \mathrm{Hz}$.
2. Part (3) evaluates $2(1 - 1/\sqrt{13}) \approx 2(1 - 0.27735)$; for even $L_j = 4$, remember to shift by $+1.5$ before rounding.

</details>

<details>
<summary>🔑 Key Step</summary>

- **(1)–(2) FSQ vocab, bitrate & bijection**: Vocabularies are **`6,561`**, **`65,536`**, and **`65,536`**; NeuCodec bitrate is $50 \times 16 = \mathbf{800.0\ \mathrm{bps}}$; mixed-radix round-trip max error is exact **`0.0`**.

</details>

<details>
<summary>✅ Final Answer</summary>

- **(3)–(4) BSQ bound & LFQ entropy**: Theoretical bound at $d = 13$ is **`1.4453`**, safely above measured max error **`0.665195`**; LFQ uniform distribution yields strictly lower entropy loss than collapsed constant inputs. Use all 64 sign patterns at amplitude 2 for 6D LFQ, then repeat the all-positive vector 64 times. Losses are −3.6183 and approximately 0. Mixed-radix FSQ, 16D LFQ and 18D BSQ are extensions.

</details>

<a id="e03-10"></a>

#### E03-10: Mimi Pre-Attention Stack, Parallel Split-RVQ, and WavLM Cosine Distillation

**Problem.** Follow Eq. (3-18) at 24 kHz. Mimi starts with `(7,1,1)`, then pairs `(3,1,1)` with `(2s,s,1)` for each stride 4, 5, 6 and 8, ending with `(3,1,1)`. Find the stride, rate and local span before attention, then the total stride and rate after attention and 2× downsampling. Contrast a simplified five-layer chain using only `(2s,s,1)` for strides 4, 5, 6, 8, 2 and the ten-layer EnCodec comparison with middle strides 2, 4, 5, 8.

Use Eqs. (3-19)–(3-20) to check the parallel Split-RVQ toy on 64 eight-dimensional frames (one semantic and three acoustic codebooks, eight entries each). Report MSE and WavLM cosine loss.

<details>
<summary>💡 Hint</summary>

1. Start at `R=S=1`. For every layer add `(k−1)S` to R before multiplying S by the stride. The prefix strides `1, 4, 20, 120, 960` correspond only to the five-layer comparison.
2. Run `chapter03_experiments` (`seed = 202603`) to verify the deterministic Split-RVQ MSE and distillation distance.

</details>

<details>
<summary>🔑 Key Step</summary>

- **Mimi geometry**: Pre-attention 10-layer causal SEANet stride $4\times 5\times 6\times 8 = 960$ ($25\ \mathrm{Hz}$) with pure conv receptive field **`4,280`** samples (**$178.33\ \mathrm{ms}$**), followed by 8-layer $10\ \mathrm{s}$ causal sliding attention and $s=2$ downsampling to total stride **`1,920`** (**`12.5 Hz`**). The simplified five layers give stride 1920 and span 4944. The EnCodec chain gives stride 320 and span 1438. Both spans are in samples. Neither includes sliding attention.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Split-RVQ & distillation**: Parallel reconstruction MSE **`0.196548`**, WavLM-L6 cosine distillation loss **`0.208828`**.

</details>

<a id="e03-11"></a>

#### E03-11: The Mimi Three-Bitrate Trap and Major Tokenizer Bitrate Arithmetic

**Problem** (hand math + check): Using decimal bitrates ($1\ \mathrm{kbps} = 1{,}000\ \mathrm{bps}$, Eq. 3-11), compute bitrates for Mimi ($12.5\ \mathrm{Hz}, V_q = 2{,}048$) at $6$, $8$, and $16$ codebooks plus Qwen3-TTS-12Hz ($12.5\ \mathrm{Hz}, 16 \times 2{,}048$).

Also compute four single-stream bitrates: Single-Codec ($24{,}000/1{,}024\ \mathrm{Hz}, V = 8{,}192$), S3Tokenizer ($25\ \mathrm{Hz}, V = 3^8$), FocalCodec ($12.5\ \mathrm{Hz}, V = 2^{13}$), and TaDiCodec ($6.25\ \mathrm{Hz}, V = 2^{14}$).

<details>
<summary>💡 Hint</summary>

1. Convert vocab sizes to bits first: $2048 \to 11$, $8192 \to 13$, $16384 \to 14$, and $3^8 = 6561 \to 8\log_2 3 \approx 12.6797$.
2. **Common pitfall**: Audio bitrates always use decimal $1\ \mathrm{kbps} = 1{,}000\ \mathrm{bps}$, never binary $1{,}024$!

</details>

<details>
<summary>🔑 Key Step</summary>

- **Mimi tiers & Qwen3-TTS-12Hz**: Mimi 6/8/16-cb equal **`0.825`, `1.10`, and `2.20 kbps`**; Qwen3-TTS-12Hz matches at **`2.20 kbps`**.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Ultra-low single streams**: Single-Codec **`304.6875 bps`**; S3Tokenizer **`316.9925 bps`**; FocalCodec **`162.5 bps`**; TaDiCodec **`87.5 bps`**. These payloads use the ideal log vocabulary size. A fixed-width S3 index needs 13 bits, giving 25 × 13 = 325 bps before framing. The 32-codebook Mimi extension gives 4.40 kbps.

</details>

<a id="e03-12"></a>

#### E03-12: Ultra-Low Frame-Rate Latency Floors, VFR Merging, and Acoustic BPE

**Problem** (hand math + check): (1) Using Eq. (3-25), find single-frame physical buffering floors ($\mathrm{ms}$) for $50$, $25$, $12.5$, $6.25$, and $5\ \mathrm{Hz}$. (2) Merge identical adjacent runs (max span $4$) in the $20$-frame sequence `[0,0,0,0, 1, 2,2,2, 3, 4,4,4,4, 5,5, 0,0,0, 6, 7]` to find $\rho_{\mathrm{VFR}}$ (Eq. 3-26). (3) Merge pair `(1, 2)` in the $14$-token stream `[1,2,3, 1,2,3, 4, 1,2,3, 5, 1,2,3]` to find $\rho_{\mathrm{BPE}}$.

<details>
<summary>💡 Hint</summary>

1. Single-frame buffering floor is simply the frame period $1000 / f_r\ \mathrm{ms}$.
2. In part (2), group identical contiguous digits into 9 runs: `0×4, 1, 2×3, 3, 4×4, 5×2, 0×3, 6, 7`.

</details>

<details>
<summary>🔑 Key Step</summary>

- **(1) Latency floors**: **`20.0`, `40.0`, `80.0`, `160.0`, and `200.0 ms`**.

</details>

<details>
<summary>✅ Final Answer</summary>

- **(2)–(3) Compression ratios**: VFR merges to $9$ units ($\rho_{\mathrm{VFR}} = 20 / 9 \approx \mathbf{2.2222\times}$); BPE merges four `(1, 2)` pairs down to $10$ tokens ($\rho_{\mathrm{BPE}} = 14 / 10 = \mathbf{1.4\times}$).

</details>

<a id="e03-13"></a>

#### E03-13: Transposed-Conv1D Checkerboard Aliasing and BigVGAN Snake Activation

**Problem** (hand math + zero-GPU check): (1) For $N_{\mathrm{in}} = 8$ and stride $S = 2$, use Eq. (3-27) to compute interior overlap multiplicity for $K = 5$ vs. $K = 4$. (2) On a $9$-point uniform grid over $[-2, 2]$, verify BigVGAN's Snake activation ($\alpha = 2.0$, Eq. 3-28) value at $0$ and strict monotonicity.

<details>
<summary>💡 Hint</summary>

1. Sketch intervals of width $K$ starting at $0, 2, 4, \dots$ and tally coverage per sample to see why $K \bmod S = 0$ flattens overlap.
2. Differentiate via double-angle identity $\sin(2\alpha x) = 2\sin(\alpha x)\cos(\alpha x)$ to confirm $1 + \sin(2\alpha x) \ge 0$.

</details>

<details>
<summary>🔑 Key Step</summary>

- **(1) Checkerboard aliasing**: $K = 5, S = 2$ oscillates over **`[2.0, 3.0]`**, injecting periodic buzz; divisible $K = 4, S = 2$ stays flat at **`[2.0, 2.0]`**.

</details>

<details>
<summary>✅ Final Answer</summary>

- **(2) Snake activation**: $f_2(0) = \mathbf{0.0}$, derivative $1 + \sin(4x) \ge 0$ everywhere, and all grid differences are strictly positive.

</details>

<a id="e03-14"></a>

#### E03-14: Dilated Causal Conv1D Ring-Buffer Equivalence and Streaming iSTFT Tail

**Problem** (hand math + zero-GPU check): Pass a $T = 40$, 3-channel stream through two strictly causal convolutions: Layer 1 $(K_1 = 3, d_1 = 1)$ and Layer 2 $(K_2 = 3, d_2 = 2)$. Using Eq. (3-30), compute ring-buffer lengths $C_l = (K_l - 1)d_l$ and max error between offline causal execution and uneven streaming chunks `[1, 3, 5, 7, 11, 13]`. Also find Eq. (3-29)'s iSTFT tail for $N_{\mathrm{fft}} = 1{,}024, H = 256$.

<details>
<summary>💡 Hint</summary>

1. Dilation $d_l$ expands effective kernel span to $(K_l - 1)d_l + 1$, so cache length multiplies by $d_l$.
2. Streaming iSTFT advances by $H$ samples per frame, leaving $N_{\mathrm{fft}} - H$ tail samples to overlap into subsequent frames.

</details>

<details>
<summary>🔑 Key Step</summary>

- **Ring caches and parity**: Cache lengths are **`2`** and **`4`** frames; uneven chunk streaming matches offline causal output to **$4.44 \times 10^{-16}$** (machine zero).

</details>

<details>
<summary>✅ Final Answer</summary>

- **Streaming iSTFT tail**: $L_{\mathrm{tail}} = 1{,}024 - 256 = \mathbf{768}$ samples ($48\ \mathrm{ms}$ at 16 kHz).

</details>

<a id="e03-15"></a>

#### E03-15: Chunk-Boundary Hard Cut vs. Complementary Hann OLA Crossfade

**Problem** (zero-GPU code experiment): Synthesize $4$ chunks of a $16\ \mathrm{kHz}$, $240\ \mathrm{Hz}$ sine wave (amplitude $0.7$, hop $640$ samples $= 40\ \mathrm{ms}$) with $0.75\ \mathrm{rad}$ phase shifts on odd chunks. Apply $128$-sample ($8\ \mathrm{ms}$) complementary half-Hann OLA (Eq. 3-31), verifying unity-sum error, hard-cut vs. OLA max seam first-difference, and suppression factor.

<details>
<summary>💡 Hint</summary>

1. Check $w_{\mathrm{out}}[n] = 1 - w_{\mathrm{in}}[n]$ pointwise, then run `chapter03_experiments` to compare peak seam jumps.
2. Remember the cost trade-off: larger overlap ratio $\rho$ smooths seams further while adding $\rho / (1 - \rho)$ redundant compute.

</details>

<details>
<summary>🔑 Key Step</summary>

- **Unity sum**: $\max|w_{\mathrm{out}} + w_{\mathrm{in}} - 1| = \mathbf{0.0}$.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Click suppression**: Hard-cut max seam jump **`0.3435`** drops to **`0.0677`** with $8\ \mathrm{ms}$ complementary Hann OLA—a **`5.08×`** reduction.

</details>

<a id="e03-16"></a>

#### E03-16: Streaming Vocoder Upsampling Chains and First-Packet Latency Budgets

**Problem** (hand math + check): Using Eq. (3-32) and Qwen3-TTS's official measurements: (1) verify that Code2Wav's chain `(8,5,4,3)` $\times$ `(2,2)` and Mimi's `(2,8,6,5,4)` both map $12.5\ \mathrm{Hz}$ to $24\ \mathrm{kHz}$.

(2) Compute algorithmic or total first-packet latencies for Mimi+Moshi ($12.5\ \mathrm{Hz}, B_{\mathrm{blk}}=1, B_{\mathrm{la}}=0, \Delta_{\mathrm{ac}}=1$); for Code2Wav use the official 0.6B measurement of $97\ \mathrm{ms}$ (LM TTFP $93\ \mathrm{ms}$ + decode $4\ \mathrm{ms}$; $101\ \mathrm{ms}$ for 1.7B);

CosyVoice 2 ($25\ \mathrm{Hz}, B_{\mathrm{blk}}=1, B_{\mathrm{la}}=3$), and Qwen2.5-Omni sliding-window DiT ($50\ \mathrm{Hz}$ mel frames, $B_{\mathrm{blk}}=24, B_{\mathrm{la}}=24, L_{\mathrm{compute}}\approx 80\ \mathrm{ms}$).

<details>
<summary>💡 Hint</summary>

1. Convert rates to frame periods first: $12.5\ \mathrm{Hz} \to 80\ \mathrm{ms}$, $25\ \mathrm{Hz} \to 40\ \mathrm{ms}$, $50\ \mathrm{Hz} \to 20\ \mathrm{ms}$.
2. **Common pitfall**: Qwen2.5-Omni's DiT is clocked by internal $50\ \mathrm{Hz}$ mel frames ($48 \times 20 + 80 \approx 1040\ \mathrm{ms}$); `repeats=2` already expands each $25\ \mathrm{Hz}$ Talker token into two frames, so there is no second $25\ \mathrm{Hz}$ clock.

</details>

<details>
<summary>🔑 Key Step</summary>

- **(1) Upsampling product**: Code2Wav $480 \times 4 = \mathbf{1{,}920}$ and Mimi $2\times 8\times 6\times 5\times 4 = \mathbf{1{,}920}$; both yield $12.5 \times 1{,}920 = 24\ \mathrm{kHz}$.

</details>

<details>
<summary>✅ Final Answer</summary>

- **(2) Latency ledger**: Code2Wav (0.6B measured) **`97.0 ms`** (LM TTFP `93.0 ms` + decode `4.0 ms`; `101.0 ms` for 1.7B); Mimi+Moshi algorithmic **`160.0 ms`**; CosyVoice 2 algorithmic **`160.0 ms`**; Qwen2.5-Omni sliding DiT (50 Hz mel frames, including 80 ms ODE) **`1,040.0 ms`**.

</details>

<a id="e03-17"></a>

#### E03-17: Out-of-Domain Artifact Probe — Speech Codebooks on Music and Sibilants

**Problem** (zero-GPU code experiment): In an $8$-dim latent space, fit $16$ codes on speech concentrated in low-frequency dims $0\text{–}3$ ($\sigma = 1.2$; dims $4\text{–}7$ at $0.1$). Evaluate SNR on in-domain speech vs. OOD music/sibilants (dims $4\text{–}7$ at $\sigma = 1.5$, dims $0\text{–}3$ at $0.8$) and compute $\Delta\mathrm{SNR}_{\mathrm{OOD}}$ via Eq. (3-33).

<details>
<summary>💡 Hint</summary>

1. All 16 centroids pack into the low-frequency subspace (dims $0\text{–}3$), leaving coordinates $4\text{–}7$ near zero.
2. When OOD samples excite dims $4\text{–}7$, almost all upper-subspace energy turns straight into quantization error, collapsing SNR.

</details>

<details>
<summary>🔑 Key Step</summary>

- **In-domain vs. OOD SNR**: In-domain speech scores **`3.411 dB`**, while high-frequency OOD audio plunges to **`0.372 dB`**.

</details>

<details>
<summary>✅ Final Answer</summary>

- **OOD drop**: $\Delta\mathrm{SNR}_{\mathrm{OOD}} = 3.411 - 0.372 = \mathbf{3.04\ \mathrm{dB}}$.

</details>

<a id="e03-18"></a>

#### E03-18: End-to-End Chapter Capstone — Quantization, Streaming, and Latency Closure

**Problem** (zero-GPU capstone regression; run `chapter03_experiments`): Chain five chapter subsystems and verify all five health gates: (1) Mimi-style Split-RVQ MSE on $64 \times 8$ orthogonal latents; (2) active codes of $6$-dim FSQ $[4]^6$ ($V = 4{,}096$) across $64$ frames; (3) $2$-layer causal Conv1D ring-buffer max error across uneven chunks; (4) complementary Hann OLA vs. hard-cut boundary click ratio; (5) $12.5\ \mathrm{Hz}$ causal Code2Wav first-packet latency.

<details>
<summary>💡 Hint</summary>

1. This capstone unifies all five production gates: decoupled quantization, collapse-free utilization, bit-exact causal streaming, click-free seams, and sub-$100\ \mathrm{ms}$ onset.
2. Note that click ratio here is "peak seam diff / interior median diff" (`7.281 → 1.469`), distinct from `E03-15`'s raw diff (`0.3435 → 0.0677`).

</details>

<details>
<summary>🔑 Key Step</summary>

- **Quantization health**: Split-RVQ MSE **`0.196548`**; $6$-dim FSQ naturally activates **`63`** unique codes across $64$ frames with zero collapse.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Streaming & latency closure**: Ring-buffer max error **$4.44 \times 10^{-16}$**; complementary Hann OLA cuts click ratio from **`7.281`** down to **`1.469`**; causal Code2Wav locks onset at **`97.0 ms`** (using the `80 ms` frame + `17 ms` compute illustrative budget).

</details>

<a id="e03-19"></a>

#### E03-19: Mandarin Four-Tone Orthogonal Polynomial Signatures and Cross-Speaker Semitone Invariance

**Problem** (zero-GPU hand calculation & coding lab): Over $40$ frames, synthesize Chao `55` (Tone 1, $+7.0\ \mathrm{st}$), `35` (Tone 2), `214` (Tone 3), and `51` (Tone 4) pitch contours via Eq. (3-22) for male ($f_{\mathrm{ref}} = 130\ \mathrm{Hz}$) and female ($f_{\mathrm{ref}} = 230\ \mathrm{Hz}$) baselines. Report the orthogonal polynomial moments $(c_0, c_1, c_2)$, absolute Tone 1 frequencies in Hz, and maximum cross-speaker semitone transposition error.

<details>
<summary>💡 Hint</summary>

1. Invert Eq. (3-22) as $f_0 = f_{\mathrm{ref}}\cdot 2^{p_{\mathrm{st}}/12}$ at $+7.0\ \mathrm{st}$ for both speaker baselines.
2. **Pitfall**: The $\sim 150\ \mathrm{Hz}$ register shift between male and female speakers is purely multiplicative ($230/130$) and cancels identically under $\log_2(f_0/f_{\mathrm{ref}})$.

</details>

<details>
<summary>🔑 Key Step</summary>

- **Orthogonal signatures**: Tone 1 mean $c_0 = \mathbf{+7.0000\ \mathrm{st}}$; Tone 2 slope $c_1 = \mathbf{+5.5953\ \mathrm{st}}$; Tone 3 dipping curvature $c_2 = \mathbf{+16.0000\ \mathrm{st}}$; Tone 4 falling slope $c_1 = \mathbf{-10.0132\ \mathrm{st}}$.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Register invariance**: Male Tone 1 sits at **$194.78\ \mathrm{Hz}$** vs. female **$344.61\ \mathrm{Hz}$**, yet re-projecting to relative semitones gives max discrepancy **`3.55 × 10⁻¹⁵ st`** (machine epsilon).

</details>

<a id="e03-20"></a>

#### E03-20: Low-Bitrate Semantic Tone Collapse vs. ToneUnit FSQ and Residual Pitch Codebooks

**Problem** (zero-GPU coding lab): Across $120$ Mandarin four-tone trajectories ($30$ per tone) mixed with strong formant timbre distractors, evaluate Eqs. (3-23)–(3-24) across (1) 4-cluster semantic K-means ($w_{f_0} = 0.05$), (2) `ToneUnit` $5 \times 5 \times 5$ bounded FSQ, and (3) a 16-entry residual pitch VQ stage. Compare $f_0$ RMSE (in semitones and cents) and four-tone classification accuracy.

<details>
<summary>💡 Hint</summary>

1. In Eq. (3-23), $w_{f_0}^2 = 0.0025$ shrinks pitch distance below $0.04\%$ of segmental variance, letting speaker formants monopolize all centroids.
2. Remember $1\ \mathrm{st} = 100\text{¢}$ when matching Figure 80(b)'s right-hand axis.

</details>

<details>
<summary>🔑 Key Step</summary>

- **Single-stream semantic collapse**: retains only **`2.40%`** of $f_0$ variance with **`3.5378 st` (`353.8¢`)** RMSE and chance-level **`23.33%`** accuracy.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Tone-preserving recovery**: `ToneUnit` $5\times 5\times 5$ FSQ cuts RMSE to **`1.4773 st` (`147.7¢`)** at **`100.0%`** accuracy, while 16-entry residual pitch VQ reaches **`0.4768 st` (`47.7¢`)** ($>7.4\times$ error reduction), confirming tonal speech products must avoid tone-unsupervised ultra-low-bitrate single-codebook tokenizers.

</details>

---

## Primary References and Further Reading

1. **Quantization & Gradient Stabilization**: van den Oord, A. et al. (2017), *VQ-VAE* (`arXiv:1711.00937`); Esser, P. et al. (2020), *VQGAN* (`arXiv:2012.09841`); Yu, J. et al. (2021), *ViT-VQGAN* (`arXiv:2110.04627`); Mentzer, F. et al. (2023), *FSQ* (`arXiv:2309.15505`); Yu, L. et al. (2023), *LFQ / MAGVIT-v2* (`arXiv:2310.05737`); Zhao, Y. et al. (2024), *BSQ* (`arXiv:2406.07548`); Fifty, C. et al. (2024), *Rotation Trick* (`arXiv:2410.06424`); Zhu, Y. et al. (2024), *SimVQ* (`arXiv:2411.02038`); Shi, F. et al. (2024), *IBQ* (`arXiv:2412.02692`).
2. **Acoustic Codec Lineage**: SoundStream (`arXiv:2107.03312`); EnCodec (`arXiv:2210.13438`); HiFi-Codec (`arXiv:2305.02765`); DAC (`arXiv:2306.06546`); APCodec / APCodec+ (`arXiv:2402.10533`, `2410.22807`); Single-Codec (`arXiv:2406.07422`); Evans, Z. et al. (2024), *Stable Audio Open* (`arXiv:2407.14358`); WavTokenizer (`arXiv:2408.16532`); Xin, D. et al. (2024), *BigCodec* (`arXiv:2409.05377`); Casanova, E. et al. (2024), *LFSC* (`arXiv:2409.12117`); SNAC (`arXiv:2410.14411`); Stable Codec (`arXiv:2411.19842`); Welker, S. et al. (2025), *FlowDec* (`arXiv:2503.01485`); Julian, H. et al. (2025), *Finite Scalar Quantization Enables Redundant and Transmission-Robust Neural Audio Compression at Low Bit-rates (NeuCodec)* (`arXiv:2509.09550`).
3. **Semantic-Acoustic Disentanglement, Unified Tokenizers & Benchmarks**: Borsos, Z. et al. (2022/2023), *AudioLM & SoundStorm* (`arXiv:2209.03143`, `2305.09636`); SpeechTokenizer (`arXiv:2308.16692`); Wu, H. et al. (2024), *Codec-SUPERB* (`arXiv:2402.13071`); Ju, Z. et al. (2024), *NaturalSpeech 3 / FACodec* (`arXiv:2403.03100`); SemantiCodec (`arXiv:2405.00233`); Mousavi, P. et al. (2024), *DASB* (`arXiv:2406.14294`); CosyVoice 1/2/3 & S3Tokenizer (`arXiv:2407.05407`, `2412.10117`, `2505.17589`); Ye, Z. et al. (2024/2025), *X-Codec 1.0 & 2.0* (`arXiv:2408.17175`, `2502.04128`); Zolkepli, H. (2026), *Improving X-Codec-2.0 for Multi-Lingual Speech* (`arXiv:2601.20185`); Moshi & Mimi (`arXiv:2410.00037`); GLM-4-Voice (`arXiv:2412.02612`); Spark-TTS / BiCodec (`arXiv:2503.01710`); Kimi-Audio (`arXiv:2504.18425`); DualCodec (`arXiv:2505.13000`); Gong, Y. et al. (2025), *XY-Tokenizer* (`arXiv:2506.23325`); Xie, K. et al. (2025), *FireRedTTS-2* (`arXiv:2509.02020`); Qwen3-Omni & Qwen3-TTS-12Hz (`arXiv:2509.17765`, `2601.15621`); Zhao, X. et al. (2025), *LongCat-Audio-Codec* (`arXiv:2510.15227`); Yan, C. et al. (2025), *Ming-UniAudio / MingTok-Audio* (`arXiv:2511.05516`); Gong, Y. et al. (2026), *MOSS-Audio-Tokenizer* (`arXiv:2602.10934`); DashengTokenizer (`arXiv:2602.23765`).
4. **Ultra-Low Frame Rate, VFR, and Acoustic BPE**: Acoustic BPE (`arXiv:2310.14580`, `2407.03892`); FocalCodec / Stream / ZipCodec (`arXiv:2502.04465`, `2509.16195`, `2609.11642`); TASTE / Streaming / TASTE2 (`arXiv:2504.07053`, `2603.12350`, `2609.08956`); TaDiCodec (`arXiv:2508.16790`); VARSTok (`arXiv:2509.04685`); FlexiCodec (`arXiv:2510.00981`); U-Codec (`arXiv:2510.16718`); DyCAST (`arXiv:2601.23174`); LLM-Codec (`arXiv:2604.17852`).
5. **Neural Vocoders & Streaming Reconstruction**: HiFi-GAN (`arXiv:2010.05646`); BigVGAN (`arXiv:2206.04658`); Vocos (`arXiv:2306.00814`); HiFTNet (`arXiv:2309.09493`); APNet2 (`arXiv:2311.11545`); Qwen2.5-Omni Sliding-Window DiT (`arXiv:2503.20215`).
6. **Tonal Pitch Collapse & Tone-Preserving Discretization**: Shen, G. et al. (2024), *Encoding of Lexical Tone in Self-Supervised Models of Spoken Language* (`arXiv:2403.16865`); Tao, D. et al. (2024), *ToneUnit* (`arXiv:2406.08989`); Osakuade, O. & King, S. (2026), *Lexical Tone is Hard to Quantize* (`arXiv:2604.07467`).
