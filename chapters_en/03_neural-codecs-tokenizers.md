# Chapter 3 · Neural Audio Codecs, Discrete Tokenizers, and Streaming Vocoders

🌐 [简体中文](../chapters/03_neural-codecs-tokenizers.md) ｜ **English**

> **Prerequisites & Reading Guide**: Building on the convolutional receptive fields of [Chapter 0](00_math-foundations.md) and the auditory front-ends of [Chapter 2](02_acoustic-frontends-ssl.md), this chapter develops the core mathematical intuition behind discrete audio codecs, semantic-acoustic decoupling, and streaming vocoders. Multi-codebook autoregressive layouts appear in [Chapter 6](06_multistream-omni-architectures.md), full-duplex scheduling in [Chapter 9](09_full-duplex-dialogue.md), evaluation protocols in [Chapter 15](15_evaluation-benchmarks-selection.md), and continuous latent backbones in [Chapter 17](17_continuous-and-diffusion-audio-lm.md). All 20 zero-GPU experiments live in [`chapter03_experiments.py`](../codes/chapters/ch03/chapter03_experiments.py), and source-code notes live in [HB-01](../codes/chapters/ch00/research_en/01_codecs_and_tokenizers.md).

Raw audio at `24,000` samples per second cannot be fed directly into a large language model: a 10-second conversation unfolds into `240,000` steps, overflowing self-attention memory and preventing a discrete vocabulary from handling both listening and speaking. A **Neural Audio Codec** serves as a bidirectional compression bridge. Its encoder downsamples waveforms by hundreds to thousands of times into `6.25` to `50` integer frames per second, and its decoder or vocoder restores crisp audio within tens of milliseconds without clicks. Track our running `2.0 s`, `24 kHz` mono anchor throughout this chapter: a `(1, 48000)` waveform undergoes `1,920×` causal downsampling into `(1, 25, 512)` continuous latents, quantizes into `(1, 25, Q)` integers, and decodes causally back to `(1, 48000)`. In plain terms, 2 seconds of `48,000` loudness samples are sliced every `80 ms` into `25` frames, turned into `512` continuous decimals per frame, and looked up in dictionaries as $Q$ integer page numbers.

### Chapter Core Symbol Quick Reference

| Symbol | Meaning and Intuition | Typical Shape / Units |
|---|---|---|
| $f_s,\; f_r,\; S$ | Waveform sample rate, discrete token frame rate, and total downsampling stride ($f_r = f_s / S$) | `Hz`, `Hz`, dimensionless integer |
| $Q,\; V_q,\; R$ | Number of codebook levels, vocabulary size of level $q$, and decimal bitrate ($1\ \mathrm{kbps} = 1{,}000\ \mathrm{bps}$) | integer, integer, `bps / kbps` |
| $\mathbf{z}_{e,t},\; \mathbf{z}_{q,t},\; \mathbf{e}_{q,k}$ | Continuous encoder output at frame $t$, quantized vector, and codeword $k$ of codebook level $q$ | $\mathbb{R}^{D}$ |
| $\operatorname{sg}[\cdot],\; \beta_{\mathrm{cmt}}$ | Stop-gradient operator (identity in forward pass, zero derivative in backward pass) and commitment weight | operator, scalar (typically $0.25$) |
| $\mathbf{r}_q,\; Q_{\mathrm{drop}}$ | Residual vector after stage $q$ and randomly retained codebook depth during training | $\mathbb{R}^{D}$, $\{1,\dots,Q\}$ |
| $D_{\mathrm{fsq}},\; L_j,\; h_j,\; d_j$ | FSQ bottleneck dimension, quantization levels on axis $j$, half-span $(L_j-1)/2$, and rounded grid index | positive int, int, half-int, $\{0,\dots,L_j-1\}$ |
| $K_l,\; d_l,\; C_l$ | 1D convolution kernel width, dilation rate, and strictly causal ring-buffer frame count at layer $l$ | samples / frames |
| $B_{\mathrm{blk}},\; B_{\mathrm{la}},\; L_{\mathrm{total}}$ | Streaming decode block size, lookahead frames, and end-to-end first-packet latency | frames, frames, `ms` |

---

<a name="sec-3-1"></a>

## 3.1 Reconstruction Losses and Quantization Gradients: Mapping Continuous Latents to Integers

Training "waveform $\to$ latents $\to$ discrete indices $\to$ waveform" end-to-end requires clearing two hurdles. First, time-domain mean squared error collapses under tiny phase shifts, so perceptual fidelity relies on multi-scale spectral magnitude losses and adversarial discriminators. Second, nearest-neighbor table lookup behaves like a flat staircase with zero derivative almost everywhere, requiring straight-through estimators and codebook stabilization to restore gradient flow.

<a name="sec-3-1-1"></a>

### 3.1.1 Multi-Resolution STFT Loss: Balancing Loud Fundamentals and Faint High-Frequency Fricatives

Shifting a pure sine wave $\sin(\omega t)$ by half a cycle turns it into $-\sin(\omega t)$. Human hearing notices almost no difference, yet sample-wise squared error $\|\sin - (-\sin)\|_2^2 = 4\|\sin\|_2^2$ surges to four times the original signal energy. Faced with high-frequency overtones whose phase is hard to align sample by sample, optimizing raw time-domain $L_2$ forces the decoder toward muffled, near-zero averages.

Production codecs instead compute a **Multi-Resolution STFT (MR-STFT) loss** over magnitude spectrograms across $M$ window lengths, pairing **linear spectral convergence** with **log-magnitude $L_1$**. The linear term anchors loud low-frequency fundamentals carrying most of the signal energy, whereas the logarithmic term magnifies relative errors in faint high-frequency fricatives. For example, if a quiet fricative drops by half from `0.01` to `0.005`, the linear difference is a tiny `0.005`, yet taking logarithms turns it into $|\ln 0.01 - \ln 0.005| = \ln 2 \approx \mathbf{0.693}$, pulling faint high-frequency distortion straight into the spotlight.

$$
\begin{aligned}
\mathcal{L}_{\mathrm{sc}}^{(m)} &= \frac{\|\mathbf{S}_m - \hat{\mathbf{S}}_m\|_{F}}{\|\mathbf{S}_m\|_{F} + \varepsilon}, \\
\mathcal{L}_{\mathrm{mag}}^{(m)} &= \frac{1}{N_m}\left\|\ln(\mathbf{S}_m + \varepsilon) - \ln(\hat{\mathbf{S}}_m + \varepsilon)\right\|_{1}
\end{aligned} \tag{3-1}
$$

> **Symbol Quick Reference**: Here $x$ and $\hat{x}$ denote target and reconstructed waveforms; $X_m[k,\ell]$ is the complex STFT coefficient of scale $m$ at frequency bin $k$ and time frame $\ell$; $\mathbf{S}_m = |X_m[k,\ell]|$ and $\hat{\mathbf{S}}_m$ are the corresponding linear magnitude spectrograms; $\|\cdot\|_F$ denotes the Frobenius norm (summing squared cell-by-cell differences across the whole spectrogram and taking the square root); $N_m$ is the total number of time-frequency bins; and $\varepsilon = 10^{-7}$ prevents division by zero and log underflow. Averaging across all $M$ window scales yields $\mathcal{L}_{\mathrm{MR\text{-}STFT}}$ (Eq. 3-2 in the next section's folded derivation).

On the `16 kHz` two-harmonic test in `E03-01` (three scales `256 / 512 / 1024`, periodic Hann windows, quarter-window hops), identical inputs produce exact `0.0` loss. Under a pure phase shift, spectral convergence stays tiny at `0.0021` (total loss `0.3490`), whereas high-frequency envelope distortion pushes spectral convergence up to `0.4814` (total loss `1.3313`), cleanly separating benign phase shifts from genuine spectral distortion.

> **Failure Boundary**: Eq. `(3-1)` inspects magnitude spectra only and ignores inter-bin phase coupling, so using it alone at `1–3 kbps` still leaves metallic buzz unless paired with the discriminators in §3.1.2; likewise, relying on a single STFT window forces an unavoidable blur between plosive transients and low-frequency harmonics.

<a name="sec-3-1-2"></a>

### 3.1.2 Adversarial Discriminators and Gradient Balancing: Eliminating Low-Bitrate Metallic Buzz

Magnitude-only spectral losses discard phase coupling and often leave a metallic buzz at `1–3 kbps`. Industrial codecs add three complementary discriminator families to audit waveforms together. A **Multi-Period Discriminator (MPD)** folds the 1D waveform by prime periods $p \in \{2,3,5,7,11\}$ into 2D matrices—like folding a long paper strip into columns of different widths so regular periodic harmonics line up as crisp vertical stripes while any distortion glitch stands out immediately. A **Multi-Scale Discriminator (MSD)** inspects envelope smoothness across downsampled waveforms, and a **Multi-Scale Complex STFT Discriminator (MS-STFTD)** runs 2D convolutions directly on real and imaginary STFT planes to enforce local phase coherence.

During joint multi-loss training, if MR-STFT gradients are two orders of magnitude larger than adversarial gradients, the GAN term becomes ineffective. EnCodec introduces a **gradient loss balancer** at the decoder output that normalizes each loss gradient by its moving norm before weighting. At `1.1 kbps`, Mimi goes further by dropping pointwise reconstruction altogether and relying on Hinge GAN, feature matching, and semantic distillation for crisper speech.

<details data-pdf-mode="open-compact"><summary>Derivation & Proof: Multi-Scale MR-STFT Aggregation, Clipped Hinge GAN, and Normalized Feature Matching (Eqs. 3-2 to 3-4)</summary>

**1. Multi-Scale Aggregation**: Average Eq. (3-1) across $M$ STFT configurations spanning short windows (capturing transients) and long windows (resolving harmonics):

$$
\mathcal{L}_{\mathrm{MR\text{-}STFT}}(x, \hat{x}) = \frac{1}{M}\sum_{m=1}^{M}\left(\mathcal{L}_{\mathrm{sc}}^{(m)} + \mathcal{L}_{\mathrm{mag}}^{(m)}\right) \tag{3-2}
$$

Here $M$ is the number of STFT window scales, and $\mathcal{L}_{\mathrm{sc}}^{(m)}, \mathcal{L}_{\mathrm{mag}}^{(m)}$ denote the single-scale spectral convergence and log-magnitude $L_1$ terms from Eq. (3-1).

**2. Margin-Clipped Hinge Adversarial Objective**: Let $\{\mathcal{D}_{\phi, k}\}_{k=1}^{K_D}$ denote $K_D$ discriminators and $\hat{x} = \mathcal{G}_\theta(x)$ denote the reconstructed waveform. Both $\max(0, 1 - \mathcal{D}(x))$ and $\max(0, 1 + \mathcal{D}(\hat{x}))$ act as "stop pushing once safe" hinge penalties whose loss hits zero once real scores exceed `+1` and fake scores fall below `-1`. SoundStream, EnCodec, and Mimi likewise use the margin-clipped generator objective $\mathcal{L}_{\mathcal{G}}^{\mathrm{codec}}$, whose derivative vanishes once the discriminator score on fake audio reaches $+1$, preventing the generator from chasing unbounded scores at the expense of timbre:

$$
\begin{aligned}
\mathcal{L}_{\mathcal{D}}^{\mathrm{hinge}} &= \frac{1}{K_D}\sum_{k=1}^{K_D}\Big(\mathbb{E}_{x}[\max(0, 1 - \mathcal{D}_{\phi, k}(x))] \\
&\qquad + \mathbb{E}_{\hat{x}}[\max(0, 1 + \mathcal{D}_{\phi, k}(\hat{x}))]\Big), \\
\mathcal{L}_{\mathcal{G}}^{\mathrm{codec}} &= \frac{1}{K_D}\sum_{k=1}^{K_D}\mathbb{E}_{\hat{x}}[\max(0, 1 - \mathcal{D}_{\phi, k}(\hat{x}))], \\
\mathcal{L}_{\mathcal{G}}^{\mathrm{std}} &= -\frac{1}{K_D}\sum_{k=1}^{K_D}\mathbb{E}_{\hat{x}}[\mathcal{D}_{\phi, k}(\hat{x})]
\end{aligned} \tag{3-3}
$$

Here $\mathcal{L}_{\mathcal{D}}^{\mathrm{hinge}}$ is the discriminator hinge loss, $\mathcal{L}_{\mathcal{G}}^{\mathrm{codec}}$ is the clipped codec generator loss, and $\mathcal{L}_{\mathcal{G}}^{\mathrm{std}}$ is the standard unclipped hinge generator loss.

**3. Normalized Feature-Matching Loss**: Align intermediate activations across all $L_k$ hidden layers of each discriminator to stabilize adversarial training:

$$
\mathcal{L}_{\mathrm{FM}}(\mathcal{G}_\theta) = \frac{1}{K_D}\sum_{k=1}^{K_D}\frac{1}{L_k}\sum_{l=1}^{L_k} \frac{\|\mathcal{D}_{\phi, k}^{(l)}(x) - \mathcal{D}_{\phi, k}^{(l)}(\hat{x})\|_{1}}{\|\mathcal{D}_{\phi, k}^{(l)}(x)\|_{1} + \varepsilon} \tag{3-4}
$$

Here $\mathcal{D}_{\phi, k}^{(l)}(\cdot)$ denotes the layer-$l$ feature map of discriminator $k$, $L_k$ is its number of tapped layers, and $\varepsilon > 0$ avoids division by zero.

In the `E03-02` hand check, real scores `[1.2, 0.8, 0.5, 1.5]` paired with weak fake scores `[-0.9, -0.4, -1.3, -0.2]` give $\mathcal{L}_{\mathcal{D}}^{\mathrm{hinge}} = 0.55$. The generator `codec_hinge` loss drops from `1.70` on weak fakes to `0.15` on strong fakes, and two-layer normalized feature matching averages `(0.10 + 0.20) / 2 = 0.15`.

</details>

<a name="sec-3-1-3"></a>

### 3.1.3 Quantization and Backpropagation: Nearest-Neighbor VQ, Straight-Through Estimator, and Commitment Pull

Turning continuous speech features into integers works like rounding someone's height to the nearest centimeter. Prepare a dictionary (**codebook** $\mathbf{E}$) containing $V$ standard template vectors. Whenever a continuous frame vector arrives, look up the closest template in the dictionary and record its page number.

#### Core Equation 1: Nearest-Neighbor Vector Quantization (VQ)

$$
\begin{aligned}
k_t^* &= \arg\min_{k \in \{1,\dots,V\}} \left\|\mathbf{z}_{e,t} - \mathbf{e}_k\right\|_2^2, \\
\mathbf{z}_{q,t} &= \mathbf{e}_{k_t^*}
\end{aligned}
$$

| Symbol | Role | Plain-English Meaning | Shape, Units, and Range |
|---|---|---|---|
| $D$ | Control | Shared per-frame feature dimension of encoder and codebook | positive integer, typically $256\text{–}512$ |
| $\mathbf{z}_{e,t}$ | Input | Continuous speech feature vector emitted by the encoder at frame $t$ | $\mathbb{R}^{D}$, real vector |
| $\mathbf{e}_k$ | State | Template vector (codeword) $k$ stored in the codebook | $\mathbb{R}^{D}$, $k \in \{1,\dots,V\}$ |
| $V$ | Control | Codebook vocabulary size (total dictionary entries) | positive integer, typically $1{,}024\text{–}8{,}192$ |
| $k_t^*$ | Target | Discrete integer token index selected at frame $t$ | integer, $k_t^* \in \{1,\dots,V\}$ |
| $\mathbf{z}_{q,t}$ | Target | Quantized vector retrieved by lookup and passed to the decoder | $\mathbb{R}^{D}$ |

> **30-Second Numerical Check**: Using $1$-based indexing matching the equation, let a 2D codebook ($D=2$) hold 3 codewords: $\mathbf{e}_1 = [1, -1]^\top$, $\mathbf{e}_2 = [-1, 1]^\top$, and $\mathbf{e}_3 = [0, 0]^\top$. For frame 1 output $\mathbf{z}_{e,1} = [1.2, -0.7]^\top$, compute squared distances: to $\mathbf{e}_1$ is $(0.2)^2 + (0.3)^2 = \mathbf{0.13}$; to $\mathbf{e}_2$ is $(2.2)^2 + (-1.7)^2 = 7.73$; to $\mathbf{e}_3$ is $1.44 + 0.49 = 1.93$. The minimum lies at $k=1$, giving $k_1^* = 1$ and $\mathbf{z}_{q,1} = [1.0, -1.0]^\top$ (in `0`-based Python/NumPy arrays, this corresponds to frame `0`, codewords `0, 1, 2`, and output index `0`).

> **Failure Boundary**: When vocabulary size $V \ge 4{,}096$ without normalization or dead-code resets, codewords far from the data cloud never win nearest-neighbor competition, and active utilization can collapse below `25%` within a few thousand steps (**codebook collapse**).

Nearest-neighbor lookup outputs a constant vector inside every Voronoi cell (the territory of feature space closest to one codeword). Like flat stair steps, nudging the input by `0.01` on a step still lands on the exact same step with `0` output change, so the slope (derivative) is zero almost everywhere and backpropagation stops dead. The **Straight-Through Estimator (STE)** bridges this break with the stop-gradient operator $\operatorname{sg}[\cdot]$, forwarding the exact discrete codeword while routing gradients straight back as an identity map.

Beginners often ask: **if STE pretends a zero derivative equals the identity matrix $\mathbf{I}$, why does training still converge instead of going astray?** The commitment loss introduced next holds the answer: because it keeps each encoder vector $\mathbf{z}_{e,t}$ tethered close to its nearest codeword $\mathbf{z}_{q,t}$, any gradient direction that makes audio sound better at $\mathbf{z}_{q,t}$ also points nearly in the right direction for $\mathbf{z}_{e,t}$.

#### Core Equation 2: Straight-Through Estimator (STE)

$$
\begin{aligned}
\mathbf{z}_{q,t}^{\mathrm{STE}} &= \mathbf{z}_{e,t} + \operatorname{sg}[\mathbf{z}_{q,t} - \mathbf{z}_{e,t}], \\
\frac{\partial \mathbf{z}_{q,t}^{\mathrm{STE}}}{\partial \mathbf{z}_{e,t}} &= \mathbf{I}, \\
\frac{\partial \mathcal{L}_{\mathrm{rec}}}{\partial \mathbf{z}_{e,t}} &= \frac{\partial \mathcal{L}_{\mathrm{rec}}}{\partial \mathbf{z}_{q,t}}
\end{aligned}
$$

| Symbol | Role | Plain-English Meaning | Shape, Units, and Range |
|---|---|---|---|
| $\mathbf{z}_{q,t}^{\mathrm{STE}}$ | Target | Forward-equivalent surrogate vector sent to the decoder | $\mathbb{R}^{D}$, numerically equal to $\mathbf{z}_{q,t}$ |
| $\operatorname{sg}[\cdot]$ | Control | Stop-gradient operator (`.detach()` in PyTorch) | identity in forward pass, $\mathbf{0}$ derivative matrix in backward pass |
| $\mathcal{L}_{\mathrm{rec}}$ | Target | Decoder reconstruction loss (such as MR-STFT plus GAN) | scalar, non-negative real |
| $\mathbf{I}$ | State | Straight-through surrogate Jacobian (multivariable derivative matrix set to identity) | $\mathbb{R}^{D \times D}$ |

> **30-Second Numerical Check**: Matching the top banner of Figure 98, take $\mathbf{z}_e = [2.3, 1.8]$ and nearest codeword $\mathbf{z}_q = [2.0, 2.0]$. In the forward pass, $\mathbf{z}_q^{\mathrm{STE}} = [2.3, 1.8] + ([2.0, 2.0] - [2.3, 1.8]) = [2.3, 1.8] + [-0.3, 0.2] = \mathbf{[2.0, 2.0]}$, matching the true codeword with zero error. In the backward pass, the bracketed difference sits inside $\operatorname{sg}[\cdot]$ with zero derivative, so $\partial \mathbf{z}_q^{\mathrm{STE}} / \partial \mathbf{z}_e = \mathbf{I}$ and an upstream gradient $[0.5, -0.25]$ passes unchanged to the encoder.

> **Failure Boundary**: STE forces the multivariable derivative matrix to be $\mathbf{I}$, ignoring the angle and norm ratio between $\mathbf{z}_e$ and $\mathbf{z}_q$. When quantization error is large, the encoder misses rotational torque; fine-tuning stages can replace STE with the Rotation Trick derived in the folded proof below.

![Figure 98: VQ-VAE non-differentiable forward break alongside Straight-Through Estimator, Rotation Trick, and SimVQ gradient flows](../figures_en/fig98_concept_vq_ste_gradient.png)

**Three Questions to Read Figure 98**: (1) **Which path should you trace?** Follow the red break at `argmin` in the middle row and the STE bypass bridge across the top banner. (2) **Why do the forward and backward passes not conflict?** In the forward pass, adding and subtracting $\mathbf{z}_e$ cancels out cleanly to emit $\mathbf{z}_q$; in the backward pass, `.detach()` zeros the bracket so only the identity path survives. (3) **What do the three bottom cards show?** They trace the progression from dead-code protection (EMA / commitment) to angle-preserving gradients (Rotation Trick) and globally coupled or lookup-free quantization (SimVQ / FSQ).

STE rescues the encoder, yet bypasses the codebook $\mathbf{E}$ completely—reconstruction gradients never touch dictionary entries. Standard **VQ-VAE** (`arXiv:1711.00937`) pairs two symmetric pulling terms:

$$
\mathcal{L}_{\mathrm{cb}} = \frac{1}{TD}\sum_{t=1}^{T}\|\operatorname{sg}[\mathbf{z}_{e,t}] - \mathbf{e}_{k_t^*}\|_2^2, \qquad
\mathcal{L}_{\mathrm{cmt}} = \frac{\beta_{\mathrm{cmt}}}{TD}\sum_{t=1}^{T}\|\mathbf{z}_{e,t} - \operatorname{sg}[\mathbf{e}_{k_t^*}]\|_2^2
$$

Here the entire cleverness lies in **which vector $\operatorname{sg}[\cdot]$ pins down**. Ignoring $\beta_{\mathrm{cmt}}$, both terms have identical numerical values; they differ solely in who moves during backpropagation. **Codebook loss $\mathcal{L}_{\mathrm{cb}}$ pins $\mathbf{z}_{e,t}$ in place** so only selected codewords $\mathbf{e}_{k_t^*}$ move toward the encoder, whereas **commitment loss $\mathcal{L}_{\mathrm{cmt}}$ pins $\mathbf{e}_{k_t^*}$ in place** so only the encoder nudges gently toward codewords (weighted by a smaller $\beta_{\mathrm{cmt}}=0.25$ so the encoder still explores freely). Combining total loss, both terms, and both analytical gradients yields Eq. (3-5):

#### Core Equation 3: Codebook Loss, Commitment Loss, and Analytical Gradients (`E03-03`)

$$
\begin{aligned}
\mathcal{L} &= \mathcal{L}_{\mathrm{rec}} + \mathcal{L}_{\mathrm{cb}} + \mathcal{L}_{\mathrm{cmt}}, \\
\mathcal{L}_{\mathrm{cb}} &= \frac{1}{TD}\sum_{t=1}^{T}\|\operatorname{sg}[\mathbf{z}_{e,t}] - \mathbf{e}_{k_t^*}\|_2^2, \\
\mathcal{L}_{\mathrm{cmt}} &= \frac{\beta_{\mathrm{cmt}}}{TD}\sum_{t=1}^{T}\|\mathbf{z}_{e,t} - \operatorname{sg}[\mathbf{e}_{k_t^*}]\|_2^2, \\
\frac{\partial \mathcal{L}}{\partial \mathbf{z}_{e,t}} &= \frac{\partial \mathcal{L}_{\mathrm{rec}}}{\partial \mathbf{z}_{q,t}} + \frac{2\beta_{\mathrm{cmt}}}{TD}(\mathbf{z}_{e,t} - \mathbf{e}_{k_t^*}), \\
\frac{\partial \mathcal{L}_{\mathrm{cb}}}{\partial \mathbf{e}_k} &= -\frac{2}{TD}\sum_{t:\, k_t^* = k}(\mathbf{z}_{e,t} - \mathbf{e}_k)
\end{aligned} \tag{3-5}
$$

| Symbol | Role | Plain-English Meaning | Shape, Units, and Range |
|---|---|---|---|
| $T,\; D$ | Input | Number of frames in the batch and per-frame feature dimension | positive integers, total elements $TD$ |
| $\mathcal{L},\; \mathcal{L}_{\mathrm{rec}}$ | Target | Total training objective and downstream reconstruction loss | scalar, $\ge 0$ |
| $\mathcal{L}_{\mathrm{cb}}$ | Target | Codebook loss: pins encoder, pulls selected codewords to track encoder | scalar, $\ge 0$ |
| $\mathcal{L}_{\mathrm{cmt}}$ | Target | Commitment loss: pins codewords, gently tethers encoder against norm drift | scalar, $\ge 0$ |
| $\beta_{\mathrm{cmt}}$ | Control | Commitment weight balancing how tightly the encoder sticks to codewords | scalar, typically $0.25$ |
| $\partial \mathcal{L}_{\mathrm{cb}} / \partial \mathbf{e}_k$ | State | Gradient for codeword $k$; empty sum yields exact $\mathbf{0}$ if unselected | $\mathbb{R}^{D}$ |

Notice the final line of Eq. (3-5)—it is the **mathematical death sentence behind codebook collapse**. The summation filter $t:\, k_t^* = k$ means only frames that actually picked codeword $k$ send it a gradient. Any cold codeword sitting far from the data cloud gets an empty sum and an exact $\mathbf{0}$ gradient, freezing it permanently as a dead code.

> **30-Second Numerical Check**: Continuing Core Equation 1's $1$-based indexing, take $T=2, D=2, \beta_{\mathrm{cmt}} = 0.25$, with $\mathbf{z}_{e,1} = [1.2, -0.7]^\top$ (matching $\mathbf{e}_1 = [1,-1]^\top$, squared error $0.13$) and $\mathbf{z}_{e,2} = [-0.8, 0.9]^\top$ (matching $\mathbf{e}_2 = [-1,1]^\top$, squared error $0.05$). Dividing the sum $0.18$ by $TD = 4$ yields $\mathcal{L}_{\mathrm{cb}} = \mathbf{0.045}$ and $\mathcal{L}_{\mathrm{cmt}} = 0.25 \times 0.045 = \mathbf{0.01125}$. The commitment partial derivative for the first coordinate of frame 1 (labeled $z_{e,0,0}$ with indices `[0, 1]` in `0`-based `E03-03`) is $\frac{2 \times 0.25}{4} \times (1.2 - 1.0) = \mathbf{0.025}$, matching finite differences within $2.75 \times 10^{-12}$, while unselected $\mathbf{e}_3 = [0,0]^\top$ receives exact zero gradient.

> **Failure Boundary**: Setting $\beta_{\mathrm{cmt}} = 0$ lets encoder norms diverge from the codebook, whereas $\beta_{\mathrm{cmt}} \gg 1$ locks all outputs onto a single static codeword. Moreover, the last line of Eq. (3-5) shows that dead codewords get exact zero gradient, so EMA resets, SimVQ, or lookup-free quantization are essential.

**Table 3-0: Four Engineering Schools of Discrete Vector Quantization**

| Quantization School | Codebook Parameters & Gradient Path | Large-Vocab Utilization ($V \ge 4096$) | Typical Use Cases | Core Failure Boundary |
|---|---|---|---|---|
| **VQ + EMA Dead-Code Reset** | Explicit matrix + STE + expiry reset | Medium (depends on reset threshold and $\ell_2$ norm) | Mid-size multi-level RVQ (EnCodec / DAC) | Without resets, large tables collapse below $25\%$ |
| **SimVQ (Frozen Basis)** | Frozen random basis $\mathbf{C}$ + trainable matrix $\mathbf{W}$ | High (near $100\%$, all codewords coupled) | Very large single codebooks ($V = 8192\text{–}65536$) | Effective rank shrinks if $\mathbf{W}$ becomes ill-conditioned |
| **FSQ / BSQ (Lookup-Free)** | Zero codebook weights, bounded per-axis rounding + STE | Very high (symmetric hypercube grid) | Zero-collapse low-VRAM acoustic or hybrid streams (X-Codec2 / Voxtral) | Rigid grid trails learned tables at single-layer ultra-low bitrates |
| **Rotation Trick** | Double Householder rotation $\lambda\mathbf{R}^\top$ gradient path | High (preserves angle between latent and codeword) | High-fidelity few-layer waveform or latent fine-tuning | Needs numerical guards as $\lVert\mathbf{z}_e\rVert_2 \to 0$ or at antipodal points |

<details data-pdf-mode="open-compact"><summary>Derivation & Proof: Codebook Utilization Diagnostics, EMA Dead-Code Reset, SimVQ Global Coupling, and Rotation Trick Double Reflection (Eqs. 3-6 to 3-10)</summary>

**1. Active Utilization and Perplexity Diagnostics (`E03-04`)**: Let $p_k$ denote the empirical selection frequency of codeword $k$ within a batch. Active utilization $U$ and effective perplexity $\mathrm{PPL}$ are defined as:

$$
\begin{aligned}
U &= \frac{1}{V}\sum_{k=1}^{V}\mathbb{I}(p_k > 0), \\
H &= -\sum_{k:\, p_k > 0} p_k \ln p_k, \qquad \mathrm{PPL} = \exp(H) \in [1, V]
\end{aligned} \tag{3-6}
$$

Here $V$ is codebook size, $\mathbb{I}(\cdot)$ is the indicator function, $H$ is Shannon entropy in nats, and $\mathrm{PPL}$ measures the effective number of equally active codewords.

**2. Online EMA Updates and Dead-Code Expiry Resets (`E03-04`)**: SoundStream and EnCodec replace $\mathcal{L}_{\mathrm{cb}}$ with exponential moving averages (keeping $\mathcal{L}_{\mathrm{cmt}}$) and reset cold codewords whose moving count drops below $N_{\mathrm{dead}}$ to active encoder vectors from the current batch:

$$
\begin{aligned}
N_k^{(t)} &= \gamma N_k^{(t-1)} + (1 - \gamma)\, n_k^{(t)}, \\
\mathbf{m}_k^{(t)} &= \gamma \mathbf{m}_k^{(t-1)} + (1 - \gamma)\sum_{i:\, k_i^* = k} \mathbf{z}_{e,i}, \\
\tilde{N}_k^{(t)} &= \frac{N_k^{(t)} + \varepsilon}{N_{\mathrm{tot}}^{(t)} + V\varepsilon}\, N_{\mathrm{tot}}^{(t)}, \qquad \mathbf{e}_k^{(t)} = \frac{\mathbf{m}_k^{(t)}}{\max(\tilde{N}_k^{(t)}, \varepsilon)}, \\
N_k^{(t)} &< N_{\mathrm{dead}} \implies \mathbf{e}_k^{(t)} \leftarrow \mathbf{z}_{e, r_k}
\end{aligned} \tag{3-7}
$$

Here $\gamma \in (0, 1)$ is the decay rate (commonly $0.99$), $n_k^{(t)}$ is the current batch hit count for codeword $k$, $N_k^{(t)}$ and $N_{\mathrm{tot}}^{(t)} = \sum_k N_k^{(t)}$ are moving hit counts and their sum, $\mathbf{m}_k^{(t)}$ is the moving vector sum, $\tilde{N}_k^{(t)}$ is the Laplace-smoothed count ($\varepsilon > 0$), $N_{\mathrm{dead}}$ is the expiry threshold, and $\mathbf{z}_{e, r_k}$ is a randomly sampled active encoder vector.

When resetting $\mathbf{e}_k \leftarrow \mathbf{z}_{e, r_k}$, you must also reset $N_k^{(t)} \leftarrow \max(N_{\mathrm{dead}}, 1)$ and $\mathbf{m}_k^{(t)} \leftarrow N_k^{(t)}\mathbf{z}_{e, r_k}$; otherwise the next division pulls the refreshed entry back toward its stale dead state. In `E03-04` ($V=32, D=4$), naive lookup activates only `4/32` entries ($U=0.125$, $\mathrm{PPL}=3.595$); after 4 rounds totaling 33 resets, utilization reaches `1.0` and perplexity climbs to `29.021`.

**3. SimVQ Linear Reparameterization (ICCV 2025, `arXiv:2411.02038`, `E03-05`)**: Direct VQ behaves like `1,000` loose chess pieces (moving only whichever piece is picked); SimVQ welds all pieces onto one elastic fishing net by freezing a random basis $\mathbf{C} \in \mathbb{R}^{V \times D_c}$ and training a single shared projection matrix $\mathbf{W} \in \mathbb{R}^{D_c \times D}$ to form $\mathbf{C}_{\mathrm{eff}} = \mathbf{C}\mathbf{W}$, so tugging even one piece shifts the entire net together. Writing $\mathbf{G}_{\mathrm{eff}} = \partial\mathcal{L}/\partial\mathbf{C}_{\mathrm{eff}}$:

$$
\begin{aligned}
\mathbf{C}_{\mathrm{eff}} &= \mathbf{C}\mathbf{W}, \qquad \frac{\partial \mathcal{L}}{\partial \mathbf{W}} = \mathbf{C}^\top \mathbf{G}_{\mathrm{eff}}, \\
\Delta \mathbf{C}_{\mathrm{eff}} &= -\eta\left(\mathbf{C}\mathbf{C}^\top\right)\mathbf{G}_{\mathrm{eff}}
\end{aligned} \tag{3-8}
$$

Here $\mathbf{C}$ is the frozen basis matrix, $\mathbf{W}$ is the shared trainable projection, $\mathbf{G}_{\mathrm{eff}}$ is the effective codebook gradient, $\eta > 0$ is the learning rate, and $\Delta \mathbf{C}_{\mathrm{eff}}$ is the resulting one-step displacement across the entire effective codebook. Even if a batch selects only one codeword, nonzero entries in the basis inner-product (Gram) matrix $\mathbf{C}\mathbf{C}^\top$ rotate all $V$ codewords together (`E03-05`: direct VQ moves 1 codeword, while SimVQ moves all `16/16`).

**4. Rotation Trick Angle- and Norm-Preserving Gradients (ICLR 2025, `arXiv:2410.06424`, `E03-06`)**: When $\mathbf{z}_e$ and $\mathbf{z}_q$ sit at an angle, copying gradients straight across via STE skews their direction; the Rotation Trick first rotates and rescales the gradient back to align with $\mathbf{z}_e$ before delivering it to the encoder. Define unit vectors $\hat{\mathbf{z}}_e = \mathbf{z}_e / \|\mathbf{z}_e\|_2$, $\hat{\mathbf{z}}_q = \mathbf{z}_q / \|\mathbf{z}_q\|_2$, and their bisector $\hat{\mathbf{r}} = (\hat{\mathbf{z}}_e + \hat{\mathbf{z}}_q) / \|\hat{\mathbf{z}}_e + \hat{\mathbf{z}}_q\|_2$.

At the antipodal degeneracy $\hat{\mathbf{z}}_q = -\hat{\mathbf{z}}_e$, pick any orthogonal unit vector $\hat{\mathbf{u}} \perp \hat{\mathbf{z}}_e$ and set $\mathbf{R} = \mathbf{I} - 2\hat{\mathbf{z}}_e\hat{\mathbf{z}}_e^\top - 2\hat{\mathbf{u}}\hat{\mathbf{u}}^\top \in \mathrm{SO}(D)$. In the general case, two Householder reflections build $\mathbf{R}$ in $O(D)$ time:

$$
\begin{aligned}
\lambda &= \frac{\|\mathbf{z}_q\|_2}{\|\mathbf{z}_e\|_2}, \qquad \mathbf{R} = \mathbf{I} - 2\hat{\mathbf{r}}\hat{\mathbf{r}}^\top + 2\hat{\mathbf{z}}_q\hat{\mathbf{z}}_e^\top, \\
\mathbf{z}_q^{\mathrm{rot}} &= \operatorname{sg}[\lambda \mathbf{R}]\mathbf{z}_e, \qquad \frac{\partial \mathcal{L}}{\partial \mathbf{z}_e} = \lambda \mathbf{R}^\top \frac{\partial \mathcal{L}}{\partial \mathbf{z}_q}
\end{aligned} \tag{3-9}
$$

Here $\lambda$ is the norm ratio, $\mathbf{R}$ is the orthogonal rotation matrix aligning $\hat{\mathbf{z}}_e$ onto $\hat{\mathbf{z}}_q$, and $\mathbf{z}_q^{\mathrm{rot}}$ is the forward-equivalent surrogate vector. Setting $c = \hat{\mathbf{z}}_e^\top\hat{\mathbf{z}}_q$ gives $\|\hat{\mathbf{z}}_e + \hat{\mathbf{z}}_q\|_2^2 = 2(1+c)$ and $\hat{\mathbf{r}}^\top\hat{\mathbf{z}}_e = \hat{\mathbf{r}}^\top\hat{\mathbf{z}}_q = \sqrt{(1+c)/2}$. Expanding term by term proves both exact forward mapping and orthogonality:

$$
\begin{aligned}
\mathbf{R}\hat{\mathbf{z}}_e &= \hat{\mathbf{z}}_e - 2(\hat{\mathbf{r}}^\top\hat{\mathbf{z}}_e)\hat{\mathbf{r}} + 2\hat{\mathbf{z}}_q(\hat{\mathbf{z}}_e^\top\hat{\mathbf{z}}_e) \\
&= \hat{\mathbf{z}}_e - (\hat{\mathbf{z}}_e + \hat{\mathbf{z}}_q) + 2\hat{\mathbf{z}}_q = \hat{\mathbf{z}}_q, \\
\mathbf{R}^\top \mathbf{R} &= \mathbf{I} + 2\hat{\mathbf{z}}_e\hat{\mathbf{z}}_q^\top + 2\hat{\mathbf{z}}_q\hat{\mathbf{z}}_e^\top + 4\hat{\mathbf{z}}_e\hat{\mathbf{z}}_e^\top \\
&\quad - 2(\hat{\mathbf{z}}_e + \hat{\mathbf{z}}_q)\hat{\mathbf{z}}_e^\top - 2\hat{\mathbf{z}}_e(\hat{\mathbf{z}}_e + \hat{\mathbf{z}}_q)^\top = \mathbf{I}
\end{aligned} \tag{3-10}
$$

Here $\mathbf{I}$ is the identity matrix, confirming $\mathbf{R}^\top\mathbf{R} = \mathbf{I}$ and $\mathbf{R}\hat{\mathbf{z}}_e = \hat{\mathbf{z}}_q$. For $\mathbf{z}_e = [2.0, 0, 0]^\top$, $\mathbf{z}_q = [0, 1.5, 0]^\top$, and upstream gradient $\mathbf{g} = [1.0, 0, 0]^\top$ (`E03-06`), we get $\lambda = 0.75$, orthogonality and forward errors of $4.44 \times 10^{-16}$, and a gradient rotated $90^\circ$ clockwise via $\lambda\mathbf{R}^\top$ to exact `[0.0, -0.75, 0.0]`.

</details>

---

<a name="sec-3-2"></a>

## 3.2 Quantization Architectures and Bitrate Arithmetic: RVQ, Non-Uniform Codebooks, FSQ, and Hybrid Quantization

One small codebook cannot capture 512-dimensional speech features accurately, while scaling a single table to millions of entries overwhelms both codec training and language-model output heads. Engineering practice therefore branched into three complementary paths: **multi-stage Residual Vector Quantization (RVQ)**, **lookup-free implicit scalar grids (FSQ / BSQ)**, and the 2026 **hybrid semantic-VQ plus acoustic-FSQ dual branch (Voxtral Codec)**.

![Figure 3-A: Four generations of discrete audio quantization paradigms: single-table VQ, multi-stage RVQ, implicit-grid FSQ, and Voxtral hybrid VQ+FSQ](../figures_en/svg/svg_ch03_vq_rvq_fsq.svg)

**Three Questions to Read Figure 3-A**: (1) **What axis organizes the four columns?** From left to right: single-codebook VQ, multi-stage residual RVQ, lookup-free regular-grid FSQ, and 2026 hybrid VQ+FSQ (`Voxtral Codec`). (2) **Where do they differ geometrically?** VQ and RVQ fit non-uniform learned centroids to the data manifold, whereas FSQ fixes a regular hypercube grid and eliminates table weights and dead-code maintenance. (3) **How does that guide model choice?** Pick single-table VQ or FSQ for minimal flat single streams, Split-RVQ for low-bitrate elastic full-duplex streams, and hybrid VQ+FSQ for high-fidelity multilingual omni systems.

<a name="sec-3-2-1"></a>

### 3.2.1 Uniform and Non-Uniform Bitrate Arithmetic and Foundational Acoustic Pillars (EnCodec / DAC / MiMo)

Before comparing codecs, map frame rate, codebook depth, and per-level vocabulary onto one common ruler: **decimal bitrate** ($1\ \mathrm{kbps} = 1{,}000\ \mathrm{bps}$). Why does a vocabulary of size $V_q$ cost $\log_2(V_q)$ bits? Indexing a `1,024`-page dictionary in binary `0/1` switches takes exactly `10` bits ($2^{10} = 1{,}024$). Notice an axis-order convention trap as well: language models typically expect time-first tensors `(B, T, Q)`, whereas official EnCodec, DAC, and Mimi APIs often return codebook-first `(B, Q, T)`, requiring an explicit transpose (`swap_time_codebook_axes`).

#### Core Equation 4: Uniform and Non-Uniform RVQ Bitrate Arithmetic (`E03-11`)

$$
\begin{aligned}
f_r &= \frac{f_s}{S}, \\
R_{\mathrm{RVQ}} &= f_r \sum_{q=1}^{Q} \log_2(V_q)\ \mathrm{bps}
\end{aligned} \tag{3-11}
$$

| Symbol | Role | Plain-English Meaning | Shape, Units, and Range |
|---|---|---|---|
| $f_s,\; S$ | Input | Input waveform sample rate and total encoder downsampling stride | `Hz`, positive integer |
| $f_r$ | State | Discrete token frame rate (frames emitted per second) | `Hz`, $f_r = f_s / S$ |
| $Q$ | Control | Number of active codebook levels | positive integer |
| $V_q$ | Control | Vocabulary size of level $q$ (may vary across levels in **non-uniform codebooks**) | integer $\ge 2$, contributing $\log_2 V_q$ bits/frame |
| $R_{\mathrm{RVQ}}$ | Target | Theoretical payload bitrate (excluding container headers) | `bps` (divide by $1{,}000$ for `kbps`) |

> **30-Second Numerical Check**: At `25 Hz`, `MiMo-Audio-Tokenizer` (`arXiv:2512.23808`) uses a **non-uniform codebook layout `2×1024 + 18×128`**: the first 2 levels allocate $\log_2 1024 = 10\ \mathrm{bit}$ each for core semantics and coarse acoustics, while the remaining 18 levels allocate $\log_2 128 = 7\ \mathrm{bit}$ each for fine detail. Plugging into Eq. (3-11) gives:
>
> - **4-level truncation** (`2×1024 + 2×128`): $2\times 10 + 2\times 7 = 34\ \mathrm{bit}$/frame, bitrate $25 \times 34 = \mathbf{850\ \mathrm{bps}}$ (**`0.85 kbps`**, saving `15.0%` vs. uniform 1024);
> - **8-level truncation** (`2×1024 + 6×128`): $20 + 42 = 62\ \mathrm{bit}$/frame, bitrate $25 \times 62 = \mathbf{1{,}550\ \mathrm{bps}}$ (**`1.55 kbps`**, saving `22.5%`);
> - **12-level truncation** (`2×1024 + 10×128`): $20 + 70 = 90\ \mathrm{bit}$/frame, bitrate $25 \times 90 = \mathbf{2{,}250\ \mathrm{bps}}$ (**`2.25 kbps`**, saving `25.0%`);
> - **Full 20 levels** (`2×1024 + 18×128`): $20 + 126 = 146\ \mathrm{bit}$/frame, bitrate $25 \times 146 = \mathbf{3{,}650\ \mathrm{bps}}$ (**`3.65 kbps`**, saving `27.0%`).

> **Failure Boundary**: Doubling $V_q$ adds only $+1\ \mathrm{bit}$ per frame yet doubles the downstream LLM Softmax vocabulary. Non-power-of-two vocabularies (such as $3^8 = 6{,}561$) also occupy more bits under fixed-width or byte-aligned packing than the theoretical $\log_2 V_q$ entropy floor.

Two foundational acoustic pillars established the architectural backbone shared by most later codecs:

- **EnCodec (`arXiv:2210.13438`)**: Built on SoundStream's symmetric **SEANet + RVQ + Quantizer Dropout + multi-discriminator GAN** blueprint. Its `24 kHz` mono variant is **strictly causal**, downsampling by `[2, 4, 5, 8] = 320` (`75 Hz`, `13.33 ms`/frame) with a 2-layer LSTM and $V = 1{,}024$ codebooks, spanning `1.5–24 kbps` across $Q \in \{2,\dots,32\}$ (the `48 kHz` stereo variant is non-causal).
- **Descript Audio Codec (DAC, `arXiv:2306.06546`)**: Pushed codebook utilization near `100%` using low-dimensional factorized $\ell_2$-normalized codebooks and Snake activations. Keep its two stride presets distinct: the **`16 kHz` speech variant** uses strides **`[2, 4, 5, 8] = 320`** (`50 Hz`, 12-level RVQ, `6.0 kbps` full), often evaluated at 8 levels for `4.0 kbps` (`PESQ-WB 2.72` on LibriSpeech `test-clean`), though truncating to `1.0 kbps` (2 levels) drops `PESQ-WB` sharply to `1.13–1.25`. The **`44.1 kHz` general-audio variant** uses strides `[2, 4, 8, 8] = 512` (`86.13 Hz`, 9-level RVQ, ~`7.75 kbps`) and remains an evergreen music and sound-effects baseline.

<a name="sec-3-2-2"></a>

### 3.2.2 Residual Vector Quantization (RVQ) Recursion and Quantizer Dropout

**Residual Vector Quantization (RVQ)** approximates a vector digit by digit like a decimal number. Stage 1 captures the coarse outline, passes the leftover error (residual) to stage 2, which passes its smaller residual to stage 3, and finally sums all selected codewords to reconstruct the latent. Eight small dictionaries of `1,024` entries each store only `8,192` vectors yet represent $2^{80}$ distinct combinations.

Training pairs RVQ with **Quantizer Dropout** for a simple reason: without randomly dropping deeper levels, early levels get lazy and push core structure onto later stages. Randomly feeding only the first $Q_{\mathrm{drop}}$ stages forces the main acoustic skeleton into the earliest levels so one checkpoint adapts seamlessly to multiple bandwidths. In the last line below, keep a handy rule of thumb for decibels (`dB`): **cutting residual error power by `10×` adds `+10 dB` of SNR; cutting it by `100×` adds `+20 dB`**.

#### Core Equation 5: Residual Vector Quantization (RVQ) Recursion and SNR in dB (`E03-08`)

$$
\begin{aligned}
\mathbf{r}_0 &= \mathbf{z}_e, \qquad \mathbf{q}_q = \mathcal{Q}_q(\mathbf{r}_{q-1}), \\
\mathbf{r}_q &= \mathbf{r}_{q-1} - \mathbf{q}_q, \\
\hat{\mathbf{z}}_{1:Q_{\mathrm{drop}}} &= \sum_{q=1}^{Q_{\mathrm{drop}}}\mathbf{q}_q, \\
\mathrm{SNR}_q &= 10\log_{10}\frac{\mathbb{E}[\|\mathbf{z}_e\|_2^2]}{\mathbb{E}[\|\mathbf{r}_q\|_2^2]}
\end{aligned} \tag{3-12}
$$

| Symbol | Role | Plain-English Meaning | Shape, Units, and Range |
|---|---|---|---|
| $\mathbf{r}_{q-1},\; \mathbf{r}_q$ | State | Residual error entering stage $q$ and new residual after subtracting stage $q$ | $\mathbb{R}^{D}$, initialized at $\mathbf{r}_0 = \mathbf{z}_e$ |
| $\mathcal{Q}_q(\cdot),\; \mathbf{q}_q$ | Control | Nearest-neighbor quantizer at stage $q$ and its chosen codeword | $\mathbb{R}^{D}$, $q \in \{1,\dots,Q\}$ |
| $Q_{\mathrm{drop}}$ | Control | Number of prefix codebook stages enabled in this forward pass | integer $\in \{1,\dots,Q\}$ |
| $\hat{\mathbf{z}}_{1:Q_{\mathrm{drop}}}$ | Target | Reconstructed latent obtained by summing the first $Q_{\mathrm{drop}}$ stages | $\mathbb{R}^{D}$ |
| $\mathrm{SNR}_q$ | Target | Signal-to-residual-error power ratio after $q$ stages | `dB` (`+10 dB` per `10×` error drop) |

> **30-Second Numerical Check (3-Stage Residual Relay Table)**: Quantize a 1D scalar $z_e = 3.74$ across 3 stages to watch residual error shrink and SNR climb step by step (on `E03-08`'s 8D isotropic Gaussian benchmark with 8-stage RVQ, cumulative SNR at $Q = 1, 2, 4, 8$ climbs linearly as `2.256 / 4.482 / 8.975 / 18.116 dB`, about `+2.26 dB` per stage):

| Stage $q$ (Step) | Input Residual $r_{q-1}$ | Chosen Code $q_q$ | Leftover $r_q$ | Running Sum $\hat{z}_{1:q}$ | Cumulative $\mathrm{SNR}_q$ |
|---|---|---|---|---|---|
| Stage 1 (`1.0`) | $3.74$ | $3.00$ | $\mathbf{0.74}$ | $3.00$ | $10\log_{10}(3.74^2/0.74^2) = \mathbf{14.07\ \mathrm{dB}}$ |
| Stage 2 (`0.1`) | $0.74$ | $0.70$ | $\mathbf{0.04}$ | $3.70$ | $10\log_{10}(3.74^2/0.04^2) = \mathbf{39.42\ \mathrm{dB}}$ |
| Stage 3 (`0.05`) | $0.04$ | $0.05$ | $\mathbf{-0.01}$ | **$3.75$** | $10\log_{10}(3.74^2/0.01^2) = \mathbf{51.46\ \mathrm{dB}}$ |

> **Failure Boundary**: Multi-level RVQ turns each frame into $Q$ integers, inflating sequence length by $Q\times$ unless the downstream LLM adds a Delay Pattern or a lightweight depth head (Chapter 6). Also, RVQ trained without Quantizer Dropout degrades severely if truncated at inference.

![Figure 14: Geometric decay of RVQ residual energy across codebook depth and diminishing marginal SNR gains](../figures_en/fig14_ch03_rvq_residual_decay.png)

**Three Questions to Read Figure 14** (`25 Hz` four-vowel log-Mel latents): (1) **Which curve leads the left panel?** Residual energy ratio falls along a decay envelope ($\rho = 0.63$) from roughly `30%` down to `1.2%`. (2) **What do the dual axes on the right show?** The blue left axis tracks cumulative SNR (`5.4 → 19.4 dB`) while cyan bars on the right axis show per-stage gain, with levels 1–2 delivering `51%` of the total lift. (3) **Why does this differ from `E03-08`'s linear gain?** Adjacent real speech frames are strongly correlated and concentrate energy in top principal components, whereas `E03-08`'s isotropic Gaussian vectors spread variance equally across all dimensions.

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab01_mel_rvq_codec.html?embed=1&lang=en" data-sim-title="Lab 1 / Sim-03 Kernel Lab: RVQ / FSQ / Voxtral Hybrid Quantization & Measured Waveform SNR">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Lab 1 / Sim-03 Kernel Lab — RVQ / FSQ / Voxtral Hybrid Quantization &amp; Measured Waveform SNR
      <span class="sim-embed-sub">Load on demand · Drag RVQ depth Q and switch Mimi, X-Codec 2.0 FSQ, Voxtral 12.5 Hz hybrid, MiMo non-uniform, and VibeVoice 7.5 Hz presets to compute live waveform SNR</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Expand Interactive Micro-Simulator</button>
      <a href="../assets/readme/lab/lab01_mel_rvq_codec.html?lang=en" target="_blank" rel="noopener">Open in new tab</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

> **Standalone Full-Screen Version**: [Browser Lab 1: Mel Spectrogram & RVQ/FSQ Live Simulator](../assets/readme/lab/lab01_mel_rvq_codec.html?lang=en) (works offline with zero install and shared-gain playback).

<details data-pdf-mode="open-compact"><summary>Derivation & Proof: DAC Factorized L2-Normalized Unit-Sphere Identity (Eq. 3-13)</summary>

1. **DAC Factorized $\ell_2$-Normalized Unit-Sphere Identity (`E03-07`)**: To eliminate high-dimensional codebook collapse and norm drift, DAC first projects latents via $\mathbf{W}_{\mathrm{in}} \in \mathbb{R}^{D \times d_c}$ down to $d_c = 8$ as $\mathbf{u}_t = \mathbf{z}_{e,t}\mathbf{W}_{\mathrm{in}}$, then normalizes both projected features and codewords onto the unit hypersphere $\mathbb{S}^{d_c - 1}$:

$$
\begin{aligned}
\hat{\mathbf{u}}_t &= \frac{\mathbf{u}_t}{\|\mathbf{u}_t\|_2}, \qquad \hat{\mathbf{e}}_k = \frac{\mathbf{e}_k}{\|\mathbf{e}_k\|_2}, \\
\|\hat{\mathbf{u}}_t - \hat{\mathbf{e}}_k\|_2^2 &= 2 - 2\langle \hat{\mathbf{u}}_t, \hat{\mathbf{e}}_k \rangle
\end{aligned} \tag{3-13}
$$

Here $\hat{\mathbf{u}}_t, \hat{\mathbf{e}}_k \in \mathbb{S}^{d_c - 1}$ are unit-norm projected latents and codewords, and $\langle \cdot,\cdot\rangle$ denotes inner product. Euclidean nearest neighbor becomes identical to maximum cosine similarity, so scaling inputs by $5\times$ leaves every nearest-neighbor index unchanged (`E03-07` identity error $8.88 \times 10^{-16}$).

</details>

<a name="sec-3-2-3"></a>

### 3.2.3 Single-Codebook Compression and Transitional Lineage

To let text-only language models emit speech without multi-codebook heads, the single-codebook track ($Q=1$) scaled up table capacity and decoder strength at sub-kilobit rates. **BigCodec** (`arXiv:2409.05377`, 159M parameters, `80 Hz`, single codebook $V=8{,}192$, `1.04 kbps`) achieves `PESQ-WB 2.68` and `MUSHRA 92.33` on LibriSpeech `test-clean`. **WavTokenizer** reaches high single-stream naturalness at `0.48/0.90 kbps` (`40/75 Hz`), while **Kanade / MioCodec** (`arXiv:2602.00594`) pushes single-layer content-timbre decoupling down to **`171–341 bps`**.

Earlier transitional designs explored shallower layers, spectral targets, and explicit factorization: `HiFi-Codec` (group-parallel shallow RVQ), `APCodec` (48 kHz amplitude/phase dual-path iSTFT), `Single-Codec` (`304.69 bps` global timbre split), `LFSC` (early 21.5 Hz FSQ, succeeded by **NVIDIA NanoCodec**), `SpeechTokenizer` (serial semantic distillation), `FACodec` (multi-factor gradient reversal), and `U-Codec` (5 Hz factorized residuals). Together they paved the way toward modern low-frame-rate, collapse-free, and hybrid architectures (full lineage and repositories appear in [ecosystem.html](../site_en/ecosystem.html) and [HB-01](../codes/chapters/ch00/research_en/01_codecs_and_tokenizers.md)).

<a name="sec-3-2-4"></a>

### 3.2.4 Lookup-Free Implicit Scalar Quantization (FSQ / BSQ) and Voxtral Hybrid VQ+FSQ

Instead of patching dead entries in a learned lookup table, **Finite Scalar Quantization (FSQ, `arXiv:2309.15505`)** drops the codebook matrix altogether: rather than learning dictionary entries, it squashes each axis smoothly into a fixed range and rounds directly onto $L_j$ evenly spaced ruler ticks (full step-by-step equations follow in Core Equation 7), so slicing axis $j$ into $L_j$ ticks naturally carries $\log_2 L_j$ bits per frame. In 2026, **Voxtral Codec** (`arXiv:2603.25551`) combines the strengths of VQ and FSQ at `12.5 Hz` across two heterogeneous branches: a semantic branch keeps **1 level of learned VQ** ($V_{\mathrm{sem}} = 8{,}192$) to align tightly with linguistic content, while an acoustic branch uses **36-dimensional 21-level FSQ** to capture timbre, prosody, and room detail without dead codes or deep RVQ residual drift. First budget the hybrid payload on our uniform decimal bitrate scale:

#### Core Equation 6: Hybrid Semantic-VQ + Multi-Axis Acoustic-FSQ Bitrate Arithmetic (`E03-11`)

$$
\begin{aligned}
b_{\mathrm{sem}} &= Q_{\mathrm{sem}} \log_2 V_{\mathrm{sem}}, \\
b_{\mathrm{fsq}} &= \sum_{j=1}^{D_{\mathrm{fsq}}} \log_2 L_j, \\
R_{\mathrm{hyb}} &= f_r (b_{\mathrm{sem}} + b_{\mathrm{fsq}})\ \mathrm{bps}, \\
\eta_{\mathrm{sem}} &= \frac{b_{\mathrm{sem}}}{b_{\mathrm{sem}} + b_{\mathrm{fsq}}}
\end{aligned} \tag{3-14}
$$

| Symbol | Role | Plain-English Meaning | Shape, Units, and Range |
|---|---|---|---|
| $f_r$ | Control | Discrete token frame rate | positive real, `Hz` (Voxtral: $12.5\ \mathrm{Hz}$) |
| $Q_{\mathrm{sem}},\; V_{\mathrm{sem}}$ | Control | Codebook depth and vocabulary size of the semantic VQ branch | positive integers (Voxtral: $1$ and $8{,}192$) |
| $D_{\mathrm{fsq}},\; j,\; L_j$ | Control | Bottleneck width, axis index, and discrete tick count on axis $j$ of acoustic FSQ | $j \in \{1,\dots,D_{\mathrm{fsq}}\}$ (Voxtral: $D_{\mathrm{fsq}}=36, L_j=21$) |
| $b_{\mathrm{sem}},\; b_{\mathrm{fsq}}$ | State | Per-frame bits allocated to semantic VQ and acoustic FSQ | `bit / frame` |
| $R_{\mathrm{hyb}},\; \eta_{\mathrm{sem}}$ | Target | Combined decimal bitrate and semantic branch share of payload | `bps`, `0%–100%` (matching `hybrid_vq_fsq_bitrate`) |

> **30-Second Numerical Check**: Budget **`Voxtral Codec`** ($f_r = 12.5\ \mathrm{Hz}$, $Q_{\mathrm{sem}} = 1, V_{\mathrm{sem}} = 8{,}192$, $D_{\mathrm{fsq}} = 36, L_j = 21$):
>
> - Semantic branch: $b_{\mathrm{sem}} = \log_2 8{,}192 = 13.0\ \mathrm{bit}$/frame, giving $12.5 \times 13.0 = \mathbf{162.50\ \mathrm{bps}}$;
> - Acoustic branch: $\log_2 21 \approx 4.3923\ \mathrm{bit}$/axis, totaling $b_{\mathrm{fsq}} = 158.1234\ \mathrm{bit}$/frame and $12.5 \times 158.1234 = \mathbf{1{,}976.54\ \mathrm{bps}}$;
> - Combined payload: $162.50 + 1{,}976.54 = \mathbf{2{,}139.04\ \mathrm{bps}}$ (**`2.14 kbps`**). Semantics occupy only $\eta_{\mathrm{sem}} = 13.0 / 171.1234 = \mathbf{7.60\%}$ while acoustics carry **`92.40%`**, so the main LLM predicts a lightweight `7.6%` semantic stream and a parallel acoustic head fills in the FSQ grid.

> **Failure Boundary**: Expanding an acoustic FSQ branch across many axes (such as 36 independent dimensions) requires grouped parallel prediction or flow-matching decoding; predicting all 36 dimensions autoregressively one by one would erase the low-frame-rate speedup.

With the bit budget set, break FSQ into **three clear steps**. Why is FSQ immune to dead-code parameter collapse? Because VQ collapses when standalone codebook rows receive zero gradient, whereas FSQ has no learnable codebook matrix at all—grid ticks are carved by fixed arithmetic.

- **Step 1 — Bounded squashing (why multiply by $h_j\tanh(z_j)$)**: $\tanh(z_j)$ smoothly compresses any real number into $(-1, +1)$, and multiplying by the half-span $h_j = (L_j - 1)/2$ fits it neatly inside $(-h_j, h_j)$, preventing norm drift (eliminating $\mathcal{L}_{\mathrm{cmt}}$) while preparing uniform spacing.
- **Step 2 — Shift-then-round-then-rescale (concrete check for even $L_j = 4,\ h_j = 1.5$)**: If you skip `+ 1.5` and round $(-1.5, 1.5)$ directly, the open endpoints are unreachable so rounding lands only in `{-1, 0, +1}`—losing a full level! Adding `1.5` first shifts the open interval to $(0, 3)$, where rounding cleanly produces all four indices `{0, 1, 2, 3}`, and `(d_j - 1.5) / 1.5` restores the symmetric coordinates `{-1, -1/3, +1/3, +1}`:

$$
u_j = h_j \tanh(z_j) \in (-h_j, h_j) \;\longrightarrow\; d_j = \operatorname{clip}\!\left(\operatorname{round}(u_j + h_j),\, 0,\, L_j - 1\right) \;\longrightarrow\; \hat{z}_j = \frac{d_j - h_j}{h_j}
$$

Here $h_j = (L_j - 1)/2$ is the half-span, $d_j \in \{0,\dots,L_j-1\}$ is the shifted non-negative grid integer, and $\hat{z}_j \in [-1, +1]$ is the symmetric rescaled coordinate.

- **Step 3 — Mixed-radix packing (like converting hours–minutes–seconds into total seconds)**: Packing coordinates $(d_1,\dots,d_{D_{\mathrm{fsq}}})$ into one integer $I$ multiplies each digit by the product of all trailing radices $\prod_{r=j+1}^{D_{\mathrm{fsq}}} L_r$ and sums them. Putting all three steps together yields Eq. (3-15):

#### Core Equation 7: Finite Scalar Quantization (FSQ) Implicit Grid and Mixed-Radix Bijection (`E03-09`)

$$
\begin{aligned}
u_j &= h_j \tanh(z_j), \qquad h_j = \frac{L_j - 1}{2}, \\
d_j &= \operatorname{clip}\!\left(\operatorname{round}(u_j + h_j),\; 0,\; L_j - 1\right), \\
\hat{z}_j &= \frac{d_j - h_j}{h_j}, \qquad V_{\mathrm{FSQ}} = \prod_{j=1}^{D_{\mathrm{fsq}}} L_j, \\
I &= \sum_{j=1}^{D_{\mathrm{fsq}}} d_j \prod_{r = j+1}^{D_{\mathrm{fsq}}} L_r
\end{aligned} \tag{3-15}
$$

| Symbol | Role | Plain-English Meaning | Shape, Units, and Range |
|---|---|---|---|
| $D_{\mathrm{fsq}},\; j,\; r$ | Control | Total FSQ dimensions, current axis index, and higher-order radix product index | $j \in \{1,\dots,D_{\mathrm{fsq}}\}$, $r \in \{j+1,\dots,D_{\mathrm{fsq}}\}$; empty product at $j=D_{\mathrm{fsq}}$ equals $1$ |
| $z_j$ | Input | Continuous scalar projected onto axis $j$ of the FSQ bottleneck | real number |
| $L_j,\; h_j$ | Control | Number of discrete levels on axis $j$ and symmetric half-span $(L_j - 1)/2$ | integer $\ge 2$, half-integer |
| $u_j,\; d_j$ | State | Bounded squashed value in $(-h_j, h_j)$ and shifted rounded integer grid coordinate | $u_j \in (-h_j, h_j)$, $d_j \in \{0,\dots,L_j-1\}$ |
| $\hat{z}_j$ | Target | Discrete grid coordinate rescaled to $[-1, +1]$ (backward pass still uses STE) | $\{-1, \dots, +1\}$ |
| $I,\; V_{\mathrm{FSQ}}$ | Target | Single mixed-radix packed token ID and total implicit vocabulary size | $I \in \{0,\dots,V_{\mathrm{FSQ}}-1\}$ |

> **30-Second Numerical Check**: (1) **X-Codec 2.0 / NeuCodec vocabulary**: Take $D_{\mathrm{fsq}} = 8$ axes with uniform 4-level ticks `levels = [4]*8` ($h_j = 1.5$ each). Total implicit vocabulary is $V_{\mathrm{FSQ}} = 4^8 = \mathbf{65{,}536}$ ($\log_2 65536 = 16\ \mathrm{bit}$/frame). At `50 Hz`, the bitrate is $50 \times 16 = \mathbf{800.0\ \mathrm{bps}}$—a **`320×`** compression relative to `16 kHz / 16-bit` PCM (`256,000 bps`). (2) **3D mixed-radix packing**: For `L = [3, 4, 3]` ($V_{\mathrm{FSQ}} = 36$), packing coordinate `(2, 1, 2)` sums place values to **`29`** (unpacking yields $29 \bmod 3 = 2$, $9 \bmod 4 = 1$, $2 \bmod 3 = 2$, exact `0.0` round-trip error):

| Axis $j$ | Levels $L_j$ | Grid Digit $d_j$ | Trailing Radix Weight $\prod_{r>j} L_r$ | Place Contribution |
|---|---|---|---|---|
| $j=1$ (highest) | $3$ | $2$ | $4 \times 3 = 12$ | $2 \times 12 = 24$ |
| $j=2$ (middle) | $4$ | $1$ | $3$ | $1 \times 3 = 3$ |
| $j=3$ (lowest) | $3$ | $2$ | $1$ (empty product) | $2 \times 1 = 2$ |
| **Total ID $I$** | **$V_{\mathrm{FSQ}} = 36$** | **`(2, 1, 2)`** | — | **$24 + 3 + 2 = \mathbf{29}$** |

> **Failure Boundary**: For even level counts (such as $L_j = 4, h_j = 1.5$), omitting the $+ h_j$ shift before rounding makes the endpoints of $(-1.5, 1.5)$ unreachable, silently dropping 1 level per axis (4 levels collapse to 3, and 2 levels collapse to a single point). Furthermore, oversized $\prod L_j$ inflates the single-stream Softmax head, and `neucodec`'s reference implementation uses little-endian radix order, so align endianness when matching official IDs.

FSQ has powered several low-VRAM industrial benchmarks. **X-Codec 2.0** (`arXiv:2502.04128`) fuses semantic and acoustic features into a single `[4]*8` FSQ stream so text LLMs can speak without architectural changes. **NeuCodec** (`arXiv:2509.09550`, Apache-2.0) also adopts 8D `[4]*8` FSQ at `50 Hz` (`800 bps`), and its 42M distilled encoder achieves an encoding **RTF** (Real-Time Factor, compute time divided by audio duration; lower than `1` is faster than real time) of just `0.003`—processing 1 second of audio in 3 milliseconds. **NVIDIA NanoCodec** (`arXiv:2508.05835`) replaces legacy LFSC with a `12.5 Hz` causal FSQ architecture as a real-time FSQ reference.

![Figure 91: Two geometric philosophies of discrete audio quantization: multi-stage RVQ residual approximation vs. FSQ implicit integer grid](../figures_en/fig91_concept_rvq_fsq_geometry.png)

**Three Questions to Read Figure 91**: (1) **What spaces do the left and right panels depict?** The left shows stage-by-stage residual vectors in a learned codebook, while the right shows a fixed hypercube scalar grid. (2) **Why does FSQ have no permanently dead codebook weights?** Grid points arise implicitly from rounding rather than individually updated embedding rows. (3) **Does a full grid automatically guarantee high utilization?** No—if an encoder maps every frame into the same cell, only 1 of 64 grid points will ever fire.

![Figure 15: Evolution of active codebook utilization and normalized entropy across naive VQ, EMA dead-code resets, and FSQ](../figures_en/fig15_ch03_codebook_collapse_vs_fsq.png)

**Three Questions to Read Figure 15** ($V = 64$, 60-step drift simulation): (1) **What do the three curves on the left show?** Final-batch active utilization reaches only `62.5%` (40/64) for naive VQ, recovers to `92.2%` (59/64) with EMA resets, and hits `100%` (64/64) for `[4,4,4]` FSQ. (2) **What does the right vertical axis measure?** Normalized entropy $H / \ln V$ gauges hit uniformity, reading `82.04%`, `93.23%`, and `93.08%` respectively. (3) **What is the takeaway?** Monitor both coverage (how many codes fire) and balance (how evenly they fire).

<details data-pdf-mode="open-compact"><summary>Derivation & Proof: LFQ Dual-Entropy Game and BSQ Spherical Binary Error Bound (Eqs. 3-16 and 3-17)</summary>

**1. Lookup-Free Quantization (LFQ, `arXiv:2310.05737`) Dual-Entropy Regularizer**: Setting $L_j = 2$ on every axis gives binary signs $\hat{\mathbf{z}} = \operatorname{sign}(\mathbf{z}) \in \{-1, +1\}^{D_{\mathrm{fsq}}}$ with soft probabilities $P(b_j=1\mid z_j) = \sigma(2z_j / T_{\mathrm{temp}})$. The first term lowers per-frame uncertainty while the second maximizes batch marginal entropy:

$$
\begin{aligned}
\mathcal{L}_{\mathrm{ent}} &= \mathbb{E}_{\mathbf{z}}\!\left[H\!\left(q(c \mid \mathbf{z})\right)\right] \\
&\quad - \gamma\, H\!\left(\mathbb{E}_{\mathbf{z}}\!\left[q(c \mid \mathbf{z})\right]\right)
\end{aligned} \tag{3-16}
$$

Here $q(c \mid \mathbf{z})$ is the soft assignment distribution over implicit binary codewords $c$, $H(\cdot)$ is Shannon entropy, and $\gamma > 0$ weights batch diversity.

**2. Binary Spherical Quantization (BSQ, `arXiv:2406.07548`, `E03-09`)**: Project onto the unit sphere $\mathbf{u} = \mathbf{z} / \|\mathbf{z}\|_2$ (excluding the zero vector), then take signs scaled onto inscribed hypercube vertices $\hat{\mathbf{u}} = \frac{1}{\sqrt{D_{\mathrm{fsq}}}}\operatorname{sign}(\mathbf{u})$. Because $\|\mathbf{u}\|_1 \ge \|\mathbf{u}\|_2 = 1$, squared quantization error obeys a tight upper bound:

$$
\begin{aligned}
\hat{\mathbf{u}} &= \frac{1}{\sqrt{D_{\mathrm{fsq}}}}\operatorname{sign}\!\left(\frac{\mathbf{z}}{\|\mathbf{z}\|_2}\right), \\
\|\mathbf{u} - \hat{\mathbf{u}}\|_2^2 &= 2 - \frac{2}{\sqrt{D_{\mathrm{fsq}}}}\|\mathbf{u}\|_1 \le 2\left(1 - \frac{1}{\sqrt{D_{\mathrm{fsq}}}}\right)
\end{aligned} \tag{3-17}
$$

Here $\mathbf{u}$ is the unit-sphere projection, $\hat{\mathbf{u}}$ is its binary spherical quantization, and $D_{\mathrm{fsq}}$ is the bottleneck dimension. At FocalCodec's $D_{\mathrm{fsq}}=13$ ($V=8{,}192$), the theoretical ceiling is `1.445300`, and `E03-09` measures a maximum squared error of `0.665195`.

</details>

<a name="sec-3-2-5"></a>

### 3.2.5 Listening Comparison (Group A): Hearing RVQ Depth and FSQ Grid Artifacts Firsthand

> **Listening Comparison (Group A)**: These 6 deterministic `16 kHz`, `2.56 s` contrast clips are reconstructed via `25 Hz` Mel RVQ and FSQ from a public-domain real English female speech master (`en_female_clean.wav`, LibriVox Public Domain Mark 1.0; see [`MANIFEST.json`](../codes/chapters/ch03/audio/MANIFEST.json), shared export gain `0.341059`; lower your volume before listening), isolating how quantization depth behaves on real human speech. Two standalone public-domain real-voice excerpts (LibriVox, [`MANIFEST.json`](../assets/audio/real_voice/MANIFEST.json)) follow for comparing natural breathiness and pitch micro-tremor.

| Audio Clip (real English female speech `en_female_clean.wav`, shared gain `0.341059`) | RMS / Peak (dBFS) | MR-STFT Loss | What Artifact to Listen For |
|---|---:|---:|---|
| [`ch03_ref_clean.wav`](../codes/chapters/ch03/audio/ch03_ref_clean.wav) | $-27.67$ / $-11.28$ | $0.0000$ | Real English female reference: crisp sibilant detail and natural formants |
| [`ch03_rvq_q1_50bps.wav`](../codes/chapters/ch03/audio/ch03_rvq_q1_50bps.wav) | $-34.74$ / $-21.59$ | $1.7461$ | Full clip: single-stage RVQ keeps only a coarse spectral envelope and muffled highs |
| [`ch03_rvq_q2_100bps.wav`](../codes/chapters/ch03/audio/ch03_rvq_q2_100bps.wav) | $-30.92$ / $-14.89$ | $1.5924$ | Continuous syllables: stage 2 restores main formant tracks, reducing dullness |
| [`ch03_rvq_q4_200bps.wav`](../codes/chapters/ch03/audio/ch03_rvq_q4_200bps.wav) | $-30.95$ / $-15.39$ | $1.4067$ | Full clip: 4-stage residuals restore fine texture with the lowest MR-STFT loss here |
| [`ch03_fsq_3level.wav`](../codes/chapters/ch03/audio/ch03_fsq_3level.wav) | $-22.73$ / $-1.41$ | $2.4343$ | Syllable transitions: coarse 3-level FSQ jumps abruptly across grid boundaries |
| [`ch03_fsq_8level.wav`](../codes/chapters/ch03/audio/ch03_fsq_8level.wav) | $-30.54$ / $-16.21$ | $1.4251$ | Full clip check: fine 8-level FSQ tracks smoothly, just behind `RVQ Q=4` |

Note: `50 / 100 / 200 bps` for RVQ counts index payload only; on this real-speech group, **`RVQ Q=4` (`1.4067`) slightly outperforms `FSQ 8-level` (`1.4251`)**, and the reconstructions pair graded phase perturbations (up to `0.65 / 0.35 / 0.12 rad` for RVQ and `0.42 / 0.06 rad` for FSQ), so perceptual improvement reflects both finer quantization and cleaner phase. Comparing the standalone real human clips [`rv_001_20.wav`](../assets/audio/real_voice/rv_001_20.wav) (listen for natural breaths and fricative transients) and [`rv_001_50.wav`](../assets/audio/real_voice/rv_001_50.wav) (listen for continuous-speech pitch micro-tremor) confirms that real high-frequency detail is fragile and usually requires $Q \ge 4$ or a neural vocoder to rebuild phase.

---

<a name="sec-3-3"></a>

## 3.3 Semantic-Acoustic Decoupling and Core Architecture Pillars: Mimi, Qwen3-TTS-12Hz, and MOSS

Feeding pure acoustic codec tokens directly into an LLM drives up word error rates and causes dropped syllables: changing speaker timbre or room reverb alters the acoustic tokens for the exact same spoken word, wasting language-model capacity. A modern speech tokenizer must separate **what was said (semantics)** from **how it was said (timbre and acoustics)** at very low frame rates.

<a name="sec-3-3-1"></a>

### 3.3.1 Mimi Parallel Split-RVQ and WavLM Cosine Distillation

Early serial designs (such as SpeechTokenizer) applied semantic distillation to layer 0 (`CB0`) and handed its residual $\mathbf{r}_1 = \mathbf{z}_t - \mathbf{q}_0$ to `CB1..7`. Because deeper layers consume "latent minus semantic codeword," acoustic reconstruction gradients flow straight back across that subtraction and contaminate `CB0`, creating a tug-of-war between phonetic purity and audio fidelity. **Mimi** (Kyutai, `arXiv:2410.00037`) switches to strictly causal `12.5 Hz` (`80 ms`/frame, total stride `1,920`) parallel **Split-RVQ**—like photocopying the shared latent $\mathbf{z}_t \in \mathbb{R}^{512}$ into two independent copies so semantics and acoustics quantize separately before summing back together.

To keep 0-based code labels aligned with 1-based math subscripts: semantic `CB0` maps to $q=1$, acoustic `CB1..Q-1` maps to $q=2,\dots,Q$, and the initial input entering the acoustic branch is denoted $\mathbf{r}_t^{(1)} = \mathbf{z}_t \mathbf{W}_{\mathrm{in}}^{\mathrm{ac}}$. Here the superscript `(1)` marks entry into stage 1 of the acoustic branch before subtracting any acoustic codeword, playing the same role as $\mathbf{r}_0$ in Eq. 3-12. Read the six equations in three small steps:

- **Step 1 (Semantic 1-VQ)**: Project $\mathbf{z}_t$ through $\mathbf{W}_{\mathrm{in}}^{\mathrm{sem}}$, look up `CB0` ($q=1$), and lift back via $\mathbf{W}_{\mathrm{out}}^{\mathrm{sem}}$ to get $\hat{\mathbf{z}}_t^{\mathrm{sem}}$.
- **Step 2 (Independent Acoustic RVQ)**: Bypass the semantic residual completely, initialize $\mathbf{r}_t^{(1)} = \mathbf{z}_t \mathbf{W}_{\mathrm{in}}^{\mathrm{ac}}$, run $q=2,\dots,Q$ residual quantization, and project their sum back as $\hat{\mathbf{z}}_t^{\mathrm{ac}}$.
- **Step 3 (Conflict-Free Summation)**: Add both reconstructed vectors directly before decoding:

$$
\hat{\mathbf{z}}_t = \hat{\mathbf{z}}_t^{\mathrm{sem}} + \hat{\mathbf{z}}_t^{\mathrm{ac}}
$$

Here $\hat{\mathbf{z}}_t^{\mathrm{sem}}$ and $\hat{\mathbf{z}}_t^{\mathrm{ac}}$ carry the semantic and acoustic reconstructions independently. Combining all three steps gives Eq. (3-19):

<details data-pdf-mode="open-compact"><summary>Derivation & Proof: Mimi 10-Layer Causal SEANet Stride Chain and Pure-Conv Receptive Field Recursion (Eq. 3-18)</summary>

1. **Strictly Causal Stride Chain and Receptive Field (`E03-10`)**: Before entering its 8-layer, `10 s` sliding-window causal Transformer to emit $\mathbf{z}_t$, Mimi runs a 10-layer causal SEANet: an input layer `(7,1,1)`, four `residual(3,1,1) + downsample(2s,s,1)` blocks (strides `4, 5, 6, 8`), and a final `(3,1,1)` layer reaching stride $960$ (`25 Hz`), followed by a stride-`2` convolution `(4,2,1)` down to `12.5 Hz`. Applying $R_l = R_{l-1} + (k_l - 1)S_{l-1}$ yields a pre-attention convolutional receptive field of exactly `4,280` samples (`178.33 ms`):

$$
\begin{aligned}
S_{\mathrm{SEANet}} &= 4 \times 5 \times 6 \times 8 = 960\ (25\ \mathrm{Hz}), \\
S_{\mathrm{Mimi}} &= 960 \times 2 = 1{,}920\ (12.5\ \mathrm{Hz}), \\
R_{\mathrm{SEANet}} &: 7 \to 16 \to 60 \to 320 \to 2{,}360 \to 4{,}280\ \mathrm{smp}
\end{aligned} \tag{3-18}
$$

Here $S_{\mathrm{SEANet}}$ and $S_{\mathrm{Mimi}}$ are the 10-layer SEANet stride and overall encoder stride, and $R_{\mathrm{SEANet}}$ is the recursive pure-convolution receptive field in samples (`smp`).

</details>

#### Core Equation 8: Mimi Split-RVQ Parallel Semantic-Acoustic Dual Stream (`E03-10`)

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

| Symbol | Role | Plain-English Meaning | Shape, Units, and Range |
|---|---|---|---|
| $\mathbf{z}_t$ | Input | Shared latent emitted by causal SEANet + Transformer at frame $t$ | $\mathbb{R}^{D}$ (Mimi uses $D=512$ at 12.5 Hz) |
| $d_c$ | Control | Bottleneck codebook subspace dimension for low-dimensional lookup | positive int, $d_c \le D$ (Mimi default $d_c = 256$) |
| $\mathbf{W}_{\mathrm{in}}^{\mathrm{sem}},\; \mathbf{W}_{\mathrm{in}}^{\mathrm{ac}}$ | Control | Parallel input projections splitting semantic and acoustic subspaces | $\mathbb{R}^{D \times d_c}$ |
| $\mathbf{W}_{\mathrm{out}}^{\mathrm{sem}},\; \mathbf{W}_{\mathrm{out}}^{\mathrm{ac}}$ | Control | Output projections lifting looked-up codewords back to backbone width | $\mathbb{R}^{d_c \times D}$ |
| $\mathbf{e}_{q,k},\; \mathbf{r}_t^{(q-1)}$ | State | Codeword $k$ of level $q$ and acoustic residual entering level $q$ | in $\mathbb{R}^{d_c}$; superscript `(1)` marks initial acoustic input $\mathbf{r}_t^{(1)}$ before any subtraction |
| $v_{t,1},\; v_{t,q}$ | Target | Semantic token (`CB0`, $q=1$) and acoustic residual tokens (`CB1..Q-1`, $q=2\dots Q$) | integer $\in \{1,\dots,2048\}$ (11 bit) |
| $\hat{\mathbf{z}}_t^{\mathrm{sem}},\; \hat{\mathbf{z}}_t^{\mathrm{ac}}$ | State | Reconstructed vectors lifted from $\mathbb{R}^{d_c}$ back to $\mathbb{R}^{D}$ | $\mathbb{R}^{D}$ |
| $\hat{\mathbf{z}}_t$ | Target | Combined latent sum fed to the causal decoder without residual conflict | $\mathbb{R}^{D}$ |

> **30-Second Numerical Check**: Split an 8D shared latent $\mathbf{z}_t = [1.2, -0.5, 0.8, 0.3,\; 2.0, -1.1, 0.4, -0.9]$ using orthogonal first-4/last-4 projections ($D=8, d_c=4$). Semantic branch `CB0` ($q=1$) reads only the first 4 entries, looks up a codeword, and projects back to $[1.0, -0.5, 0.8, 0.2, 0, 0, 0, 0]$. The acoustic branch starts from $\mathbf{r}_t^{(1)} = [2.0, -1.1, 0.4, -0.9]$—ignoring the semantic residual $[0.2, 0, 0, 0.1]$—quantizes `CB1..3` recursively ($q=2,3,4$), and projects back to $[0, 0, 0, 0, 1.9, -1.0, 0.4, -0.8]$. Summing both yields $[1.0, -0.5, 0.8, 0.2, 1.9, -1.0, 0.4, -0.8]$. In `E03-10` (64 frames, 8D), parallel reconstruction MSE is `0.196548`, and acoustic codebook gradients from semantic distillation are strictly zero.

> **Failure Boundary**: Parallel summation does not make the two branches statistically independent on its own; without the semantic distillation loss below, the model packs acoustic details into `CB0` and degrades semantic purity.

![Figure 99: Serial RVQ residual gradient conflict vs. Mimi causal parallel Split-RVQ semantic-acoustic decoupling architecture](../figures_en/fig99_concept_split_rvq_mimi.png)

**Three Questions to Read Figure 99**: (1) **What is the core difference between top and bottom?** In serial RVQ (top), `CB0`'s residual feeds `CB1..7`, causing gradient interference; in parallel Split-RVQ (bottom), both branches read the shared latent $\mathbf{z}_t$ independently and meet only at the `+` sum. (2) **Why do the two boxes above and below `+` have different shapes?** The upper yellow box holds discrete transmission indices `(B, 8, 12.5T)` (`1.1 kbps`), whereas the lower white box holds summed continuous embeddings `(B, 512, 12.5T)`. (3) **Does the teacher break streaming causality?** No—non-causal `WavLM-L6` computes distillation loss only during training; online inference runs only the strictly causal encoder.

During training, Mimi supervises its semantic branch with frozen offline WavLM-Large layer 6 (kernel width 8, stride 4 pooling aligned to `12.5 Hz`). Two intuitions make Eq. (3-20) immediate: first, **cosine distance** aligns vector direction regardless of magnitude scale; second, the bidirectional WavLM teacher **never breaks online causality** because the teacher only grades papers during training and clocks out completely at inference time:

$$
\begin{aligned}
\mathbf{p}_t &= \hat{\mathbf{z}}_t^{\mathrm{sem}}\mathbf{P}, \\
\mathcal{L}_{\mathrm{distill}} &= \frac{1}{T}\sum_{t=1}^{T}\left(1 - \frac{\langle \mathbf{p}_t,\; \bar{\mathbf{h}}_t^{(6)}\rangle}{\|\mathbf{p}_t\|_2\, \|\bar{\mathbf{h}}_t^{(6)}\|_2}\right)
\end{aligned} \tag{3-20}
$$

> **Symbol Quick Reference**: Here $\mathbf{P} \in \mathbb{R}^{512 \times 1024}$ is a trainable linear alignment matrix, and $\bar{\mathbf{h}}_t^{(6)}$ is the `12.5 Hz` pooled WavLM-Large layer-6 teacher vector. Cosine distance spans $[0, 2]$; `E03-10` measures a distillation loss of `0.208828`, with strictly zero gradient on acoustic levels $q \ge 2$.

<details data-pdf-mode="open-compact"><summary>Derivation & Proof: Mimi Three-Tier Inference Truncation Bitrate Calculation (Eq. 3-21)</summary>

1. **Mimi Three-Tier Truncation Bitrate Trap (`E03-11`)**: Official Mimi checkpoints support up to $Q = 32$ levels and allow arbitrary prefix truncation at inference ($f_r = 12.5\ \mathrm{Hz}, V_q = 2{,}048 \Rightarrow 11\ \mathrm{bit}$):

$$
\begin{aligned}
R_{\mathrm{Mimi}}(6) &= 12.5 \times 6 \times 11 = 825\ \mathrm{bps}\ (75\ \mathrm{tok/s}), \\
R_{\mathrm{Mimi}}(8) &= 12.5 \times 8 \times 11 = 1{,}100\ \mathrm{bps}\ (100\ \mathrm{tok/s}), \\
R_{\mathrm{Mimi}}(16) &= 12.5 \times 16 \times 11 = 2{,}200\ \mathrm{bps}\ (200\ \mathrm{tok/s})
\end{aligned} \tag{3-21}
$$

Here $R_{\mathrm{Mimi}}(Q)$ denotes the decimal payload bitrate (`bps`) when retaining the first $Q$ codebooks, and values in parentheses show the corresponding token emission rate (`tok/s`).

</details>

![Figure 16: Bitrates and reconstruction metrics across three Mimi codebook depths and Qwen-TTS-12Hz (Mimi 8-cb column sourced intact from SAC Table 1)](../figures_en/fig16_ch03_mimi_three_bitrates.png)

**Three Questions to Read Figure 16**: (1) **Why should you not treat the 6/8/16-cb Mimi bars on the left as one controlled curve?** Those three columns come from separate evaluation pipelines: 6-cb from DualCodec Table 3, 8-cb taken as a complete single-source column from SAC Table 1 (`arXiv:2510.16841`: `PESQ-WB 2.26 / STOI 0.91 / UTMOS 3.63`), and 16-cb from Qwen3-TTS Table 4 (single-source comparisons against Llasa Table 1 and FlowTokenizer Table 8 appear in the Table 3-1 note below). (2) **What do the right dual axes show?** At `12.5 Hz`, expanding from 6 to 16 codebooks scales token emission linearly from `75` to `200 tok/s`. (3) **Where is the one strictly same-table comparison?** The two rightmost bars both come from `Qwen3-TTS` Table 4 at identical `2.20 kbps / 200 tok/s`, where `Qwen3-TTS-Tokenizer-12Hz` beats Mimi 16-cb by `+0.33` `PESQ-WB` (`3.21` vs. `2.88`).

<a name="sec-3-3-2"></a>

### 3.3.2 Eight Core Pillars as of 2026: Four Causal Streaming + Four Low-Bitrate, FSQ, and Continuous Routes

To serve both real-time causal dialogue and ultra-low-bitrate or continuous bridging, this chapter focuses on **8 representative pillars** as of `2026-12-25` (full repositories, license tiers, and reproduction scripts live in [HB-01](../codes/chapters/ch00/research_en/01_codecs_and_tokenizers.md) and [ecosystem.html](../site_en/ecosystem.html)).

**Part I — Four Causal Streaming Pillars**:

**(1) `MOSS-Audio-Tokenizer` (including `Nano`, Apache-2.0)**: Replaces convolutions with a pure Causal Audio Transformer (CAT, 1.6B parameters), pushing LibriSpeech `PESQ-WB` to `3.41` at `12.5 Hz / 2.00 kbps` (16-cb). Its 22M-parameter, 48 kHz stereo lightweight variant **`MOSS-Audio-Tokenizer-Nano`** still hits `PESQ-WB 2.89 / STOI 0.95` at the same bitrate for edge full-duplex deployment.

**(2) `Qwen3-TTS-Tokenizer-12Hz` (`arXiv:2601.15621`)**: Scales causal parallel RVQ to `12.5 Hz × 16` levels (1 semantic + 15 acoustic, `2.20 kbps`). The backbone predicts only `CB0` while a lightweight 5-layer **MTP** (Multi-Token Prediction) head fills `CB1..15` in one step. Paired with causal **Code2Wav**, it reaches `97 ms` first-packet latency and LibriSpeech `PESQ-WB 3.21 / UTMOS 4.16 / SIM-o 0.95` (a `25 Hz` variant handles slower fine-grained synthesis).

**(3) `Mimi` (Kyutai, `arXiv:2410.00037`)**: Established the `12.5 Hz` Split-RVQ and parallel WavLM-L6 distillation template, operating by default at 8-cb `1.10 kbps` (`80 ms` frame latency) as the standard front-end for Moshi and related full-duplex backbones.

**(4) `EnCodec` and `DAC`**: Established the SEANet + RVQ + Quantizer Dropout and low-dimensional $\ell_2$-sphere anti-collapse foundations (`16 kHz` DAC uses stride `[2,4,5,8]` for `50 Hz` 12-RVQ, while `44.1 kHz` DAC remains an evergreen music and sound-effects baseline).

**Part II — Four Low-Bitrate, Hybrid FSQ, and Continuous Latent Pillars**:

**(5) `X-Codec 2.0` and `NVIDIA NanoCodec`**: `X-Codec 2.0` (`50 Hz`, `[4]*8` single-stream FSQ, `0.80 kbps`) lets pure text LLMs speak with zero architectural changes; `NVIDIA NanoCodec` (`arXiv:2508.05835`) officially succeeds legacy LFSC with `12.5 Hz` causal FSQ.

**(6) `Voxtral Codec` (`arXiv:2603.25551`)**: Combines 1-level semantic VQ (`8,192`) with 36-axis acoustic FSQ (`21` levels) at `12.5 Hz` for `2.14 kbps` total (Eq. 3-14), sidestepping deep RVQ residual drift.

**(7) `ZipCodec` and `Kanade / MioCodec`**: `ZipCodec` (`arXiv:2609.11642`) achieves `UTMOS 3.89 / dWER 2.83%` in causal streaming at `6.25 Hz / 0.80 kbps`; `Kanade / MioCodec` (`arXiv:2602.00594`) pushes single-layer decoupling down to `171–341 bps`.

**(8) `VibeVoice` 7.5 Hz and `MingTok-Audio`**: `VibeVoice` (`arXiv:2508.19205`) adopts a **`7.5 Hz` (`133.3 ms`/frame) continuous $\sigma$-VAE dual semantic-acoustic tokenizer** to avoid discrete quantization loss completely; `MingTok-Audio` provides unified `50 Hz` continuous representations, bridging into the continuous audio backbones of [Chapter 17](17_continuous-and-diffusion-audio-lm.md) (single-stream semantic tokenizers `S3Tokenizer`, `GLM-4-Voice`, and `DualCodec` are covered in Chapter 5 and [HB-01](../codes/chapters/ch00/research_en/01_codecs_and_tokenizers.md)).

<a name="sec-3-3-3"></a>

### 3.3.3 Single-Source Benchmark Comparison and the Bitrate-Quality Pareto Frontier

> **Metric Quick Reference**: Full definitions appear in [Chapter 15](15_evaluation-benchmarks-selection.md). `PESQ-WB ↑` measures wideband speech quality (capped at `4.64`, highly sensitive to sample alignment); `STOI ↑` measures short-time intelligibility (`[0,1]`); `UTMOS ↑` is a reference-free naturalness proxy (`1–5`, not equivalent to human blind MOS); `dWER ↓` compares ASR transcripts of original and reconstructed speech using the same ASR model; and `SIM-o / SIM-r ↑` measure speaker cosine similarity (`SIM-o` against original reference audio; `SIM-r` against codec-reconstructed reference audio, which shared coloration can inflate).

**Table 3-1: Single-Source Reconstruction Benchmarks on LibriSpeech `test-clean` (Strict Protocol Lock)**

| Codec (Architectural Pillar) | Causal / Rate | Bitrate (kbps) | PESQ-WB $\uparrow$ | STOI / UTMOS / SIM | Single Source & Engineering Role |
|---|---|---:|---:|---|---|
| **Ground Truth** | — / 16 kHz | — | $4.64$ | $1.00$ / $4.09$ / $1.00$ | Ceiling reference (reconstruction WER `1.96%`) |
| **MOSS-Audio-Tokenizer** (16-cb) | **Causal** / 12.5 Hz | $2.00$ | **$3.41$** | **$0.96$** / — / $0.95$ | 1.6B pure causal Transformer frontier (`Nano` 22M: `2.89`) |
| **Qwen3-TTS-Tokenizer-12Hz** (16-cb) | **Causal** / 12.5 Hz | $2.20$ | $3.21$ | **$0.96$** / **$4.16$** / **$0.95$** | `arXiv:2601.15621` Table 4; `97 ms` TTS first packet |
| **MiMo-Audio-Tokenizer** (12-cb) | Non-streaming / 25.0 Hz | $2.25$ | $3.05$ | $0.95$ / — / $0.89$ | Non-uniform `2×1024+18×128` truncation |
| **Mimi 16-cb / 8-cb** (Split-RVQ) | **Causal** / 12.5 Hz | $2.20$ / $1.10$ | $2.88$ / $2.25$ | $0.94$ / $3.87$ (16); $0.91$ / $3.56$ / $0.73$ (8) | 8-cb anchored to Llasa Table 1 (see note below) |
| **X-Codec 2.0** (1-stream FSQ $4^8$) | Non-streaming / 50.0 Hz | $0.80$ | $2.43$ | $0.92$ / $4.13$ / $0.82$ | Flat single stream for unmodified text LLMs (WER `2.47%`) |
| **EnCodec-6k / DAC-4k** (Foundational) | Causal / Non-streaming | $6.00$ / $4.00$ | $2.77$ / $2.72$ | $0.94$ / — / $0.89$ ($0.87$) | Classic acoustic baselines; DAC `1.0 kbps` drops to `1.13–1.25` |

> **Single-Source Protocol Note**: `Mimi 8-cb` drifts slightly across paper pipelines. Table 3-1 anchors strictly to the complete Llasa Table 1 column (`arXiv:2502.04128v1`, printed as `Mini` in the paper) at **`PESQ-WB 2.25 / STOI 0.91 / UTMOS 3.56 / SIM 0.73`** (WER `2.96%`). Figures 16 and 17 both use the complete single-source SAC Table 1 column (`arXiv:2510.16841` / ACL 2026) at **`PESQ-WB 2.26 / STOI 0.91 / UTMOS 3.63 / SIM 0.74`** (WER `3.24%`), while FlowTokenizer Table 8 (Findings ACL 2026) independently reports `PESQ-WB 2.26 / STOI 0.90 / UTMOS 3.50 / SIM 0.70` (WER `6.91%`). When citing or auditing, keep each single-source column intact rather than mixing rows.

<!-- ECOSYSTEM_SLICE: ch03 max=5 -->

![Figure 17: Bitrate vs. PESQ Pareto frontier of neural audio codecs on LibriSpeech test-clean, including MOSS-Audio-Tokenizer and Higgs Audio v2](../figures_en/fig17_ch03_codec_bitrate_pesq_pareto.png)

**Three Questions to Read Figure 17** (upper-left is better: lower bitrate and higher fidelity): (1) **Which four points trace the teal dashed Pareto frontier?** In order: `X-Codec 2.0 (0.80, 2.43)`, `DualCodec (0.93, 2.54)`, `X-Codec (1.00, 2.68)`, and `MOSS-Audio-Tokenizer (2.00, 3.41)`. (2) **Where does `MiMo-Audio-Tokenizer (2.25, 3.05)` sit?** Its non-uniform 12-cb setting sits right in the `2.2 kbps` top tier, just below causal `Qwen3-TTS-12Hz (2.20, 3.21)` and `MOSS (2.00, 3.41)`. (3) **Does a high reconstruction score guarantee an easy-to-model LLM target?** Not automatically—you must also check the predictability gap (generation WER minus reconstruction WER) at fixed data and step budgets (`arXiv:2612.14317`).

<a name="sec-3-3-4"></a>

### 3.3.4 Low-Bitrate Pitch Collapse in Tonal Languages and Tone-Preserving Tokenization

Over 60% of the world's languages (Mandarin, Cantonese, Vietnamese, Thai, Yoruba, and more) rely on fundamental-frequency ($f_0$) contours to distinguish word meanings. In Mandarin, `/ma/` paired with Tone 1 (`55`), Tone 2 (`35`), Tone 3 (`214`), and Tone 4 (`51`) means "mother," "hemp," "horse," and "scold." Frame-wise K-means probing on Mandarin (`arXiv:2604.07467`) showed that after clustering into 500 centroids, segmental classification F1 stays high at `0.99`, while lexical tone F1 plunges from `0.94` to `0.70`.

How do we describe tone contours on one shared ruler for both deep male voices and high female voices? Two plain-English ideas explain Eq. (3-22): first, **why $12\log_2(f_0/f_{\mathrm{ref}})$?** Moving up one piano octave doubles frequency across exactly `12` semitones; dividing voiced pitch $f_0(t)$ by each speaker's baseline $f_{\mathrm{ref}}$ before taking $\log_2$ makes male and female contours for the same tone overlap identically. Second, **why project onto three orthogonal building blocks $\{\phi_0=1,\, \phi_1=u,\, \phi_2=u^2-\overline{u^2}\}$?** It splits any tone curve into three non-interfering shapes: $c_0$ tracks **average height** (Tone 1 `55`), $c_1$ tracks **rising vs. falling slope** (Tone 2 `35` / Tone 4 `51`), and $c_2$ tracks **dipping curvature** (Tone 3 `214`'s U-hook), while subtracting $\overline{u^2}$ stops curvature from stealing credit from height (centered time $u_t = \frac{t-1}{T-1} - \frac{1}{2}$):

$$
\begin{aligned}
p_{\mathrm{st}}(t) &= 12\log_2\!\left(\frac{f_0(t)}{f_{\mathrm{ref}}}\right), \\
c_0 &= \frac{1}{T}\sum_{t=1}^{T} p_{\mathrm{st}}(t), \\
c_1 &= \frac{\sum_{t=1}^{T} p_{\mathrm{st}}(t)u_t}{\sum_{t=1}^{T} u_t^2}, \qquad
c_2 = \frac{\sum_{t=1}^{T} p_{\mathrm{st}}(t)\phi_2(u_t)}{\sum_{t=1}^{T}\phi_2(u_t)^2}
\end{aligned} \tag{3-22}
$$

> **Symbol Quick Reference**: Here $p_{\mathrm{st}}(t)$ is the relative semitone contour (`12 st = 1,200¢` per octave); $c_0, c_1, c_2$ measure mean pitch height, rising/falling slope, and dipping curvature. Under speaker pitch transposition $f_0 \to \kappa f_0$, the factor $\kappa$ cancels exactly in the ratio: in `E03-19`, a male voice ($f_{\mathrm{ref}}=130\ \mathrm{Hz}$) and female voice ($230\ \mathrm{Hz}$) differ by nearly `150 Hz` on Tone 1 yet collapse identically onto $c_0 = +7.00\ \mathrm{st}$ (re-projection error $3.55 \times 10^{-15}\ \mathrm{st}$).

> **30-Second Numerical Check & Failure Boundary**: On a 3-frame rising contour $p_{\mathrm{st}} = [-2, 0, +2]\ \mathrm{st}$ at centered times $u = [-0.5, 0, +0.5]$, Eq. `(3-22)` yields $c_0 = 0$, $\sum u_t^2 = 0.5$, $c_1 = [(-2)(-0.5) + 0 + (+2)(+0.5)] / 0.5 = \mathbf{+4.0\ \mathrm{st}}$, and $c_2 = 0$, isolating a pure rising Tone 2 slope. **Failure Boundary**: Eq. `(3-22)` requires voiced pitch $f_0(t) > 0$; unvoiced consonants or silence make $\log_2 0$ undefined, and octave-halving pitch-tracker errors ($-12\ \mathrm{st}$ jumps) corrupt all three moments unless voiced masking and de-glitching run first.

<details data-pdf-mode="open-compact"><summary>Derivation & Proof: Pitch Weight Drowning in Coarse Semantic VQ and ToneUnit Bounded FSQ Recovery (Eqs. 3-23 and 3-24)</summary>

**1. Segmental Monopoly Under Unsupervised Clustering**: Concatenating segmental features $\mathbf{s}_i$ with weighted pitch $\mathbf{p}_i$ into $[\mathbf{s}_i;\, w_{f_0}\mathbf{p}_i]$ for $K$-means quantization minimizes:

$$
\begin{aligned}
\mathcal{J}_{\mathrm{VQ}} &= \frac{1}{N}\sum_{i=1}^{N}\min_{k \in \{1,\dots,K\}} \Bigl(\lVert\mathbf{s}_i - \boldsymbol{\mu}_{k,s}\rVert_2^2 \\
&\qquad + w_{f_0}^2\lVert\mathbf{p}_i - \boldsymbol{\mu}_{k,p}\rVert_2^2\Bigr)
\end{aligned} \tag{3-23}
$$

Here $\boldsymbol{\mu}_{k,s}, \boldsymbol{\mu}_{k,p}$ are the segmental and pitch components of centroid $k$, $N$ is the sample count, and $w_{f_0}$ is the pitch weight. When $w_{f_0} = 0.05$, the squared pitch weight is only `0.0025`, so centroids lock onto segmental formants and four-tone accuracy falls toward the `25%` random baseline.

**2. Tone CTC Supervision + Physically Bounded FSQ (`ToneUnit`, `arXiv:2406.08989`)**: Clip and round each physically bounded pitch channel $[-s_d, s_d]$ onto $L_d$ uniform levels (strictly capping worst-case error at $s_d / (L_d - 1)$), or append a 16-codeword residual pitch VQ stage:

$$
\begin{aligned}
\tilde{z}_d &= \operatorname{clip}\!\left(\frac{z_d}{s_d},\ -1,\ 1\right), \\
b_d &= \operatorname{round}\!\bigl((\tilde{z}_d + 1)h_d\bigr), \qquad \hat{z}_d = \left(\frac{b_d}{h_d} - 1\right)s_d
\end{aligned} \tag{3-24}
$$

Here $z_d$ is the raw coordinate on channel $d$, $s_d > 0$ is its physical bound, $h_d = (L_d - 1)/2$ is the level half-span, $b_d \in \{0,\dots,L_d-1\}$ is the integer grid index, and $\hat{z}_d$ is the dequantized value.

</details>

![Figure 80: Collapse of Mandarin four-tone /ma/ pitch contours under coarse semantic VQ vs. tone recovery via ToneUnit FSQ and residual pitch VQ](../figures_en/fig80_ch18_tonal_f0_collapse.png)

**Three Questions to Read Figure 80** (`E03-20`): (1) **What happened to the gray dotted curve on the left?** Unsupervised coarse semantic K-means retains just `2.40%` of pitch variance, flattening all four tones. (2) **What do the bars on the right prove?** Single-codebook four-tone accuracy drops to `23.33%` (RMSE `353.8¢`), whereas `ToneUnit` $5\times 5\times 5$ FSQ and a 16-codeword residual pitch VQ both restore `100.0%` accuracy while cutting RMSE to `147.7¢` and `47.7¢`. (3) **How can you hear it directly?** Compare [`ch19_mandarin_4tones_clean.wav`](../codes/chapters/ch19/audio/ch19_mandarin_4tones_clean.wav) (vocal-tract formants extracted from a real Mandarin four-tone recording `zh_four_tones.wav`, CC BY 3.0; clear four-tone melodies at `0.08 / 0.72 / 1.36 / 2.00 s`) with [`ch19_mandarin_4tones_collapsed.wav`](../codes/chapters/ch19/audio/ch19_mandarin_4tones_collapsed.wav) (same vocal tract flattened to `192 Hz`, erasing tone distinctions; shared gain `0.56301`, lower volume before listening).

---

<a name="sec-3-4"></a>

## 3.4 Ultra-Low Frame Rates, Variable Frame Rates, and Acoustic BPE Frontiers

<a name="sec-3-4-1"></a>

### 3.4.1 Streaming Buffering Floor vs. Offline Breakthroughs Below 6.25 Hz (`arXiv:2606.16969`)

Lowering the token frame rate $f_r$ cuts downstream quadratic self-attention compute quadratically, yet linearly raises the **physical frame-buffering latency** of a causal encoder—a live microphone stream must collect one full frame of samples before the encoder can emit token 1:

$$
\begin{aligned}
T_{\mathrm{frame}} &= \frac{1}{f_r}, \\
\frac{C_{\mathrm{attn}}(f_{r,1})}{C_{\mathrm{attn}}(f_{r,2})} &= \left(\frac{f_{r,1}}{f_{r,2}}\right)^2
\end{aligned} \tag{3-25}
$$

> **Symbol Quick Reference**: Here $T_{\mathrm{frame}}$ is the physical single-frame buffering duration (`s`; multiply by `1,000` for `ms`), and $C_{\mathrm{attn}}(f_r)$ is quadratic self-attention compute for a fixed speech duration. Dropping from `50 Hz` to `12.5 Hz` ($4\times$ compression) reduces attention compute to $1/16$ while raising the frame floor from `20 ms` to `80 ms`. Pushing down to `7.5 Hz` (VibeVoice) and `6.25 Hz` (ZipCodec / AuT) consumes `133.3 ms` and `160.0 ms` per frame.

> **Intuition Anchor**: **Theoretical Correction — `Probing Low Frame Rate` (`arXiv:2606.16969`) Refutes the "6.25 Hz Phoneme-Collision Cliff."** Because natural speech runs around 10–15 phonemes per second, earlier intuition held that dropping below `6.25 Hz` triggers an irreversible phoneme-collapse cliff. High-capacity contextual reconstruction probes in `arXiv:2606.16969` prove otherwise: **no information-theoretic cliff exists at `6.25 Hz`, and offline compression extends smoothly down to `1.6–3.1 Hz` with high intelligibility.** What keeps real-time full-duplex dialogue near `6.25–12.5 Hz` is physical clock time, not channel capacity. Natural human turn-taking pauses average around `200 ms`, giving full-duplex systems an end-to-end engineering ceiling near `320 ms`. At `3.125 Hz`, simply waiting for frame 1 takes `320 ms` (`640 ms` at `1.56 Hz`), exhausting the budget before inference even starts.

![Figure 3-B: Physical 6.25 Hz streaming buffering floor vs. offline 1.6-3.1 Hz breakthroughs from arXiv:2606.16969](../figures_en/svg/svg_ch03_low_fps_cliff.svg)

**Three Questions to Read Figure 3-B**: (1) **What scale is on the horizontal axis?** Strictly linear milliseconds of physical single-frame buffering $\Delta t = 1{,}000 / f_r$, excluding model compute and network transit. (2) **What do the orange and red dashed vertical lines mark?** The orange line marks the `6.25 Hz` (`160 ms`) streaming floor; the red line marks the ~`320 ms` full-duplex end-to-end latency ceiling (sitting above the `200 ms` human turn-taking threshold to allow for compute and network overhead). (3) **How should the two tracks split?** Keep real-time dialogue at `12.5 Hz` (`80 ms` sweet spot) or `6.25–7.5 Hz`, and deploy `1.6–3.1 Hz` for offline long-audio comprehension, meeting summaries, and retrieval.

<a name="sec-3-4-2"></a>

### 3.4.2 Fixed Ultra-Low-Frame-Rate Representatives: ZipCodec, FocalCodec, Kanade, and TaDiCodec

**Table 3-2: Concise Comparison of Ultra-Low-Bitrate Models on LibriSpeech `test-clean`**

| Codec | Streaming & Frame Latency | Rate / Bitrate | Quantization Scheme | UTMOS $\uparrow$ | dWER / Sim |
|---|---|---|---|---:|---|
| **Ground Truth** | — | — | — | $4.07\text{–}4.09$ | $0.00\%$ / $100.0\%$ |
| **ZipCodec** (`2609.11642`) | **Causal / 160 ms** | **$6.25\ \mathrm{Hz}$ / $0.80\ \mathrm{kbps}$** | Spherical scalar + WavLM | **$3.89$** | **$2.83\%$** / $98.0\%$ |
| **FocalCodec-S** (`2509.16195`) | **Causal / 80 ms** | $50.0\ \mathrm{Hz}$ / $0.80\ \mathrm{kbps}$ | $1\times 65536$ BSQ | $3.85$ | $3.68\%$ / **$97.0\%$** |
| **Kanade / MioCodec** (`2602.00594`) | Low-rate decoupled | 1-stream / **$0.17\text{–}0.34\ \mathrm{kbps}$** | Content-timbre single layer | Separate protocol | Targets sub-350 bps flat single stream |
| **FocalCodec @12.5** (`2502.04465`) | Offline ultra-low | $12.5\ \mathrm{Hz}$ / $0.16\ \mathrm{kbps}$ | $1\times 8192$ BSQ | **$4.22$** | $7.94\%$ / $93.9\%$ |
| **TaDiCodec** (`2508.16790`) | Offline diffusion | **$6.25\ \mathrm{Hz}$ / $0.0875\ \mathrm{kbps}$** | $1\times 16384$ BSQ | Separate protocol | Text-aware diffusion extreme compression |

Note: Each row retains its source paper's `Sim` protocol. On an Intel i7-10875H CPU, single-stream causal ZipCodec measures a 99th-percentile per-step latency of `124.68 ms` (excluding capture, playback, and network).

<a name="sec-3-4-3"></a>

### 3.4.3 Streaming Jitter Cost of Variable Frame Rates (VFR) and Acoustic BPE

Fixed grids treat long silences and sustained vowels identically, producing redundant repeated tokens. Given an 8-frame symbol run `[a, a, a, a, b, c, c, d]`, **Variable Frame Rate (VFR)** merging collapses it into 4 run-length units `[a×4, b×1, c×2, d×1]` (as in `FlexiCodec`, `VARSTok`, and `DyCAST`), while **Acoustic BPE** iteratively merges frequent bigrams like text tokenization (`TASTE2`, `LLM-Codec`, which also lowers LM perplexity). In live streaming, however, both trigger **variable-length lookahead jitter**: upon hearing the first `a`, the encoder cannot close the token until frame 5 (`b`) arrives to confirm a run of four `a`s.

<details data-pdf-mode="open-compact"><summary>Derivation & Proof: Compression Ratio Definitions for VFR Merging and Acoustic BPE (Eq. 3-26)</summary>

Measure sequence shrinkage uniformly for VFR and acoustic BPE via length reduction ratios:

$$
\begin{aligned}
\rho_{\mathrm{VFR}} &= \frac{T_{\mathrm{fixed}}}{T_{\mathrm{VFR}}}, \\
\rho_{\mathrm{BPE}} &= \frac{L_{\mathrm{raw}}}{L_{\mathrm{merged}}}
\end{aligned} \tag{3-26}
$$

Here $T_{\mathrm{fixed}}$ and $T_{\mathrm{VFR}}$ are fixed-grid and merged frame counts, while $L_{\mathrm{raw}}$ and $L_{\mathrm{merged}}$ are pre-merge and post-merge token sequence lengths. In `E03-12`, merging a 20-frame steady sequence with span cap $L_{\max} = 4$ yields 9 units ($\rho_{\mathrm{VFR}} = 2.2222\times$), and merging 4 occurrences of `(1, 2)` in a 14-token string yields 10 tokens ($\rho_{\mathrm{BPE}} = 1.4\times$).

</details>

> **Failure Boundary**: Offline long-audio pipelines benefit directly from `1.6–3.1 Hz` grids, VFR, or BPE compression. Applying cross-frame VFR merging directly to live dialogue introduces unpredictable commit jitter that fluctuates with phoneme duration.

---

<a name="sec-3-5"></a>

## 3.5 Neural Vocoders and Streaming Synthesis: Mechanics of Zero-Click Audio and 97 ms First Packets

The first four sections compressed waveforms into low-frame-rate integer matrices. Now consider the final mile in reverse: **how does a neural vocoder or detokenizer turn sparse discrete tokens or spectrograms back into crisp `24 kHz` waveforms in tens of milliseconds without audible clicks?**

<a name="sec-3-5-1"></a>

### 3.5.1 Transposed-Convolution Checkerboard Artifacts and the Spectral iSTFT Route

Industrial vocoders split into two mainlines: **time-domain upsampling** (HiFi-GAN, BigVGAN) and **direct complex-spectrum prediction + iSTFT** (Vocos, HiFTNet). The classic pitfall in time-domain transposed convolutions is **checkerboard aliasing**: picture a **rubber stamp of width $K$ slots that advances $S$ slots each step**. When $K$ is an exact multiple of $S$, every output spot gets stamped the exact same number of layers; whenever $K$ is not divisible by $S$, neighboring samples receive alternating thick and thin stamp overlap, injecting harsh electronic buzz at frequency $f_s / S$.

#### Core Equation 9: Transposed-Convolution Checkerboard Overlap Condition (`E03-13`)

$$
\begin{aligned}
m[n] &= \sum_{t=0}^{N_{\mathrm{in}}-1} \mathbb{I}\!\left(tS \le n < tS + K\right), \\
K &= qS + r\ (0 \le r < S) \implies \text{uniform} \iff S \mid K
\end{aligned} \tag{3-27}
$$

| Symbol | Role | Plain-English Meaning | Shape, Units, and Range |
|---|---|---|---|
| $N_{\mathrm{in}},\; t$ | Input | Number of input feature frames and frame index | positive integer, $t \in \{0,\dots,N_{\mathrm{in}}-1\}$ |
| $S,\; K$ | Control | Transposed-convolution stride (step size) and kernel width (stamp width) | positive integers (commonly $K = 2S$) |
| $\mathbb{I}(\cdot)$ | Control | Indicator function: $1$ when the inequality holds, $0$ otherwise | $\{0, 1\}$ |
| $m[n]$ | Target | Number of stamps overlapping output sample $n$ | non-negative integer |
| $q,\; r,\; S \mid K$ | State | Quotient and remainder of $K / S$; $S \mid K$ means "$S$ divides $K$" ($r = 0$) | $r \in \{0,\dots,S-1\}$ |

> **30-Second Numerical Check (Stamp Overlap Table)**: Set stride $S = 2$ and trace interior output samples $n = 4\dots 8$ for $K = 5$ ($r=1$) vs. $K = 4$ ($S \mid K$); each `1` marks a stamp hit (`E03-13`):

| Frame $t$ ($K=5$ span / $K=4$ span) | $n=4$ | $n=5$ | $n=6$ | $n=7$ | $n=8$ |
|---|---|---|---|---|---|
| $t=0$ ($[0,4]$ / $[0,3]$) | `1` / `0` | `0` / `0` | `0` / `0` | `0` / `0` | `0` / `0` |
| $t=1$ ($[2,6]$ / $[2,5]$) | `1` / `1` | `1` / `1` | `1` / `0` | `0` / `0` | `0` / `0` |
| $t=2$ ($[4,8]$ / $[4,7]$) | `1` / `1` | `1` / `1` | `1` / `1` | `1` / `1` | `1` / `0` |
| $t=3$ ($[6,10]$ / $[6,9]$) | `0` / `0` | `0` / `0` | `1` / `1` | `1` / `1` | `1` / `1` |
| $t=4$ ($[8,12]$ / $[8,11]$) | `0` / `0` | `0` / `0` | `0` / `0` | `0` / `0` | `1` / `1` |
| **Total $m[n]$ ($K=5$ vs. $K=4$)** | **`3` / `2`** | **`2` / `2`** | **`3` / `2`** | **`2` / `2`** | **`3` / `2`** |

The bottom row makes the buzz visual: $K=5$ oscillates **`3, 2, 3, 2, 3`**, whereas $K=4$ stays flat at **`2, 2, 2, 2, 2`**.

> **Failure Boundary**: Ensuring $S \mid K$ fixes static overlap imbalance only; pointwise nonlinearities can still generate frequencies above the Nyquist limit $f_s / 2$ (the highest distortion-free frequency representable at sample rate $f_s$), so BigVGAN wraps its periodic Snake activation in $2\times$ upsampling and anti-aliased Kaiser low-pass filtering.

<details data-pdf-mode="open-compact"><summary>Derivation & Proof: BigVGAN Snake Periodic Activation and Spectral iSTFT Unit-Circle Tail Buffer (Eqs. 3-28 and 3-29)</summary>

**1. BigVGAN Snake Activation (`E03-13`)**: Introduces a learnable periodic frequency parameter $\alpha > 0$ suited to speech harmonics, bracketed by $2\times$ upsampling and Kaiser low-pass filtering to suppress aliasing:

$$
\begin{aligned}
f_\alpha(x) &= x + \frac{1}{\alpha}\sin^2(\alpha x), \\
f_\alpha'(x) &= 1 + \sin(2\alpha x) \ge 0
\end{aligned} \tag{3-28}
$$

Here $x$ is the activation input and $\alpha > 0$ controls oscillation frequency. The function satisfies $f_\alpha(0) = 0$, has non-negative derivative vanishing only at isolated points (hence strictly increasing), and smoothly reduces to the identity as $\alpha \to 0^+$.

**2. Spectral iSTFT Complex Prediction and Persistent Tail Buffer (`E03-14`)**: Predicting raw phase angle $\hat{\phi}$ suffers a sharp cliff between $-180^\circ$ and $+180^\circ$ ($-\pi$ and $+\pi$); Vocos and HiFTNet instead predict log-magnitude $\hat{a}[k,\ell]$ and continuous unit-circle coordinates $(\cos\hat{\phi}, \sin\hat{\phi})$, while streaming chunked synthesis retains an $L_{\mathrm{tail}}$-sample **OLA** (Overlap-Add) tail buffer across chunks:

$$
\begin{aligned}
\hat{X}[k,\ell] &= \exp(\hat{a}[k,\ell])\left(\cos\hat{\phi}[k,\ell] + \mathrm{j}\sin\hat{\phi}[k,\ell]\right), \\
L_{\mathrm{tail}} &= N_{\mathrm{fft}} - H
\end{aligned} \tag{3-29}
$$

Here $\hat{X}[k,\ell]$ is the predicted complex STFT bin, $N_{\mathrm{fft}}$ is the FFT length, and $H$ is the hop size. For $N_{\mathrm{fft}} = 1{,}024$ and $H = 256$, the minimum tail buffer is exactly `768` samples (`48 ms` at `16 kHz`).

</details>

<a name="sec-3-5-2"></a>

### 3.5.2 Architectural Fork: Two-Stage Sliding-Window DiT vs. Single-Step Causal Code2Wav

![Figure 100: Two-stage sliding-window DiT flow-matching detokenizer vs. zero-lookahead single-step causal Code2Wav decoding](../figures_en/fig100_concept_code2wav_vs_dit.png)

**Three Questions to Read Figure 100**: (1) **Why does the top track take half a second to a full second for its first packet?** When upstream emits only a single semantic stream, a two-stage sliding-window DiT must buffer both the current chunk and future lookahead blocks (red box), run 10 Euler ODE steps to synthesize Mel frames, and pass them through a vocoder (CosyVoice 2 trims lookahead to 2–3 tokens with HiFTNet to reach `150 ms`). (2) **How does the bottom track achieve a `97 ms` first packet?** `Qwen3-TTS-Tokenizer-12Hz` packs timbre upfront into 16 discrete codebooks: once the backbone emits frame 1's `CB0`, a 5-layer MTP fills `CB1..15`, and strictly causal **Code2Wav** emits `1,920` samples at `24 kHz` in one forward pass. (3) **What is the core engineering trade-off?** Single-stream semantics simplify the LLM head but push latency onto the vocoder, whereas 16-codebook causal direct decoding eliminates lookahead blocks and multi-step ODE loops.

<a name="sec-3-5-3"></a>

### 3.5.3 Click-Free Streaming Synthesis: Causal Ring-State Caches vs. Complementary Hann OLA

Slicing a non-causal vocoder into zero-padded chunks creates phase cliffs at every chunk boundary, producing rhythmic clicking noises. Production pipelines select their streaming mechanism according to whether the model weights are strictly causal:

#### 1. Strictly Causal Conv1D and Per-Layer Ring-State Caching (`E03-14`)

For a strictly causal convolution at layer $l$ with kernel width $K_l$ and dilation $d_l$, pad only on the historical left with zero right padding. Do not let the subscript $t - (K_l - 1 - k)d_l$ intimidate you—plug in $K=3, d=2$ (reading every other frame): computing frame $t$ reads exactly three past frames **`t-4, t-2, t`**, so saving the last $(3-1)\times 2 = \mathbf{4}$ frames in a ring cache prevents amnesia at the start of the next chunk while keeping memory strictly $O(1)$:

$$
\begin{aligned}
\mathbf{y}_t^{(l)} &= \mathbf{b}_l + \sum_{k=0}^{K_l - 1} \mathbf{W}_{l, k}\,\mathbf{x}_{t - (K_l - 1 - k)d_l}^{(l)}, \\
C_l &= (K_l - 1)d_l
\end{aligned} \tag{3-30}
$$

> **Symbol Quick Reference**: Here $\mathbf{x}_t^{(l)}$ and $\mathbf{y}_t^{(l)}$ are layer-$l$ input and output vectors at frame $t$; $k \in \{0,\dots,K_l-1\}$ indexes kernel taps ($k = K_l - 1$ aligns with current frame $t$ while all earlier taps inspect past frames); $\mathbf{W}_{l,k}$ and $\mathbf{b}_l$ are layer weights and bias; $K_l, d_l$ are kernel width and dilation; and $C_l$ is the exact historical ring-buffer length per layer.

> **30-Second Numerical Check (Chunk-Stitching Table)**: For $K = 3, d = 1$ (cache length $C = 2$, initialized to `[0, 0]`), stream `[x0, x1, x2, x3, x4]` in two chunks (bit-exact with offline causal convolution at `0%` extra compute; `E03-14`'s two-layer dilated stack with caches `[2, 4]` matches offline within `4.44 × 10⁻¹⁶`):

| Incoming Chunk | Stitched Window (Old Cache + New Chunk) | Outputs & 3 Taps Read | Updated Ring Cache |
|---|---|---|---|
| Chunk 1 `[x0, x1]` | `[0, 0, x0, x1]` | `y0(0,0,x0)`, `y1(0,x0,x1)` | `[x0, x1]` |
| Chunk 2 `[x2, x3, x4]` | `[x0, x1, x2, x3, x4]` | `y2(x0,x1,x2)`, `y3(x1,x2,x3)`, `y4(x2,x3,x4)` | `[x3, x4]` |

#### 2. Complementary Hann OLA Cross-Fading for Non-Causal Chunks (`E03-15`)

When reusing non-causal checkpoints (such as standard HiFi-GAN or BigVGAN), adjacent chunks apply **Overlap-Add (OLA)**: compute an extra overlap span $L_{\mathrm{ovl}}$, trim zero-padded edges, and cross-fade the seam with half-Hann windows that sum identically to $1$. Two quick details clarify Eq. (3-31): using `n + 0.5` samples symmetrically at half-steps so endpoints approach `0` and `1` without clamping identically flat, and redundant compute equals $\Omega(\rho) = \rho/(1-\rho)$ rather than $\rho$ because overlapping `50 ms` out of a `100 ms` chunk ($\rho = 50\%$) advances only `50 ms` of new audio while computing `50 ms` extra—a **`100%`** compute doubling:

$$
\begin{aligned}
w_{\mathrm{in}}[n] &= \frac{1}{2}\!\left(1 - \cos\frac{\pi (n + 0.5)}{L_{\mathrm{ovl}}}\right), \\
w_{\mathrm{out}}[n] &= 1 - w_{\mathrm{in}}[n], \\
y_{\mathrm{seam}}[n] &= w_{\mathrm{out}}[n]y_{\mathrm{prev}}[n] + w_{\mathrm{in}}[n]y_{\mathrm{next}}[n], \\
\Omega(\rho) &= \frac{\rho}{1 - \rho}
\end{aligned} \tag{3-31}
$$

> **Symbol Quick Reference**: Here $n \in \{0,\dots,L_{\mathrm{ovl}}-1\}$ indexes samples inside the overlap zone; $L_{\mathrm{ovl}}$ and $L_{\mathrm{chunk}}$ are overlap length and total chunk length; $y_{\mathrm{prev}}[n]$ and $y_{\mathrm{next}}[n]$ are the trailing and leading waveforms of consecutive chunks; $y_{\mathrm{seam}}[n]$ is the cross-faded seam; $w_{\mathrm{in}}, w_{\mathrm{out}}$ are complementary fade-in/fade-out windows ($w_{\mathrm{out}}[n] + w_{\mathrm{in}}[n] \equiv 1$); $\rho = L_{\mathrm{ovl}} / L_{\mathrm{chunk}}$ is the overlap ratio; and $\Omega(\rho)$ is redundant compute overhead ($\rho = 25\%$ adds `33.3%` compute; $\rho = 50\%$ doubles compute). Note that if adjacent non-causal chunks happen to be $180^\circ$ out of phase ($\Delta\phi \approx \pi$) across the seam, linear cross-fading cancels amplitude at the midpoint and causes a momentary volume dip.

![Figure 18: Streaming vocoder chunk-boundary continuity comparison and OLA redundant compute cost curve](../figures_en/fig18_ch03_vocoder_streaming_ola.png)

**Three Questions to Read Figure 18**: (1) **Which curve snaps at `20.0 ms` on the left?** The red dotted curve (cacheless hard cut) breaks vertically, the blue dashed curve (`4 ms` Hann OLA) smooths the seam, and the solid teal curve (causal ring cache) overlays the offline ground truth identically. (2) **What trade-off do the right dual axes reveal?** Raising overlap to `50%` drives OLA error down to `-58 dB`, but the blue dashed compute overhead climbs to `100%`. (3) **Why does the green line hug the zero-overhead floor?** Causal state caching attains exact `0.0` error at `0%` redundant compute.

> **Listening Comparison (Group B, real English female speech `en_female_clean.wav`, shared gain `0.944352`; lower your volume before listening)**: Slicing the `16 kHz` real English female master into `0.16 s` chunks with $\pi\ \mathrm{rad}$ phase inversion on odd chunks, compare [`ch03_chunk_hard_click.wav`](../codes/chapters/ch03/audio/ch03_chunk_hard_click.wav) (`-17.64 / -1.41 dBFS`, `max_seam_diff = 1.0958`, `click_ratio = 94.713`, showing unmistakable rhythmic pops) with [`ch03_chunk_ola_smooth.wav`](../codes/chapters/ch03/audio/ch03_chunk_ola_smooth.wav) (`-17.82 / -1.41 dBFS`, where `16 ms` complementary Hann OLA slashes `max_seam_diff` by `28.8×` to `0.0380` and `click_ratio` by `27.2×` to `3.482`, removing the clicks completely).

<a name="sec-3-5-4"></a>

### 3.5.4 First-Packet Latency Decomposition and the Code2Wav Measurement Ledger

Auditing first-packet latency separates into two clean pieces: converting buffered frames (block wait + lookahead + acoustic offset) to milliseconds plus model compute ($L_{\mathrm{total}}$), and verifying the vocoder upsampling chain ($U_{\mathrm{Code2Wav}}$) maps `12.5 Hz` back to `24 kHz`. Keep one boundary distinction sharp: **live encoding waits the real physical clock span $1000\cdot B_{\mathrm{blk}}/f_r\ \mathrm{ms}$, whereas TTS or dialogue decoding substitutes the LLM's measured Time to First Packet (TTFP) for that physical block wait**.

#### Core Equation 10: Streaming First-Packet Total Latency and Code2Wav Upsampling Chain (`E03-16`)

$$
\begin{aligned}
L_{\mathrm{total}} &= 1000\cdot\frac{B_{\mathrm{blk}} + B_{\mathrm{la}} + \Delta_{\mathrm{ac}}}{f_r} + L_{\mathrm{compute}}, \\
U_{\mathrm{Code2Wav}} &= (8 \times 5 \times 4 \times 3) \times (2 \times 2) = 1{,}920
\end{aligned} \tag{3-32}
$$

| Symbol | Role | Plain-English Meaning | Shape, Units, and Range |
|---|---|---|---|
| $L_{\mathrm{total}}$ | Target | End-to-end streaming first-packet latency (buffered frames in ms + compute) | `ms` |
| $B_{\mathrm{blk}},\; f_r$ | Input | Block size & frame rate (physical clock $1000\cdot B_{\mathrm{blk}}/f_r$ on encode; LM TTFP on decode) | frames, `Hz` |
| $B_{\mathrm{la}}$ | Control | Extra future lookahead frames waited for smoothing (`0` if strictly causal) | frames ($1000\cdot B_{\mathrm{la}}/f_r\ \mathrm{ms}$) |
| $\Delta_{\mathrm{ac}}$ | Control | Intentional frame offset between semantic and acoustic streams (Moshi: $\Delta_{\mathrm{ac}} = 1$) | frames ($1000\cdot \Delta_{\mathrm{ac}}/f_r\ \mathrm{ms}$) |
| $L_{\mathrm{compute}}$ | State | Measured forward pass latency of vocoder, ODE, or neural decoder | `ms` |
| $U_{\mathrm{Code2Wav}}$ | Target | Total two-stage causal transposed-convolution upsampling factor ($12.5\ \mathrm{Hz} \times 1{,}920 = 24\ \mathrm{kHz}$) | dimensionless integer `1,920` |

> **30-Second Numerical Check (Four-System First-Packet Ledger)**: Matching Figure 19's left panel (`12.5 Hz → 80 ms/frame`, `25 Hz → 40 ms/frame`, `50 Hz → 20 ms/frame`), compare all four systems side by side:

| System (Rate & Scope) | Block Wait / LM TTFP | Lookahead | Offset Wait | Vocoder Compute | Total First Packet |
|---|---|---|---|---|---|
| **`Qwen3-TTS-12Hz`** (`12.5 Hz`, 0.6B decode) | `93 ms` (LM TTFP) | `0 ms` (causal) | `0 ms` | `4 ms` (Code2Wav) | **`97 ms`** (1.7B: `101 ms`) |
| **`CosyVoice 2`** (`25.0 Hz`, Chunk OT-CFM) | `40 ms` (1 frame) | `80 ms` (2-tok) | `0 ms` | `30 ms` (CFM+HiFT) | **`150 ms`** (3-tok buf `160 ms`) |
| **`Mimi + Moshi`** (`12.5 Hz`, encode duplex) | `80 ms` (capture) | `0 ms` (causal) | `80 ms` ($\Delta_{\mathrm{ac}}=1$) | `40 ms` (inference) | **`200 ms`** (floor `160 ms`) |
| **`Qwen2.5-Omni`** (`50.0 Hz`, window DiT) | `480 ms` (24 frames) | `480 ms` (24 frames) | `0 ms` | `80 ms` (10 ODE) | **`1,040 ms`** (`>10×` slower) |

> **Failure Boundary**: Encoding must obey real-time physical sampling clocks ($1000\cdot B_{\mathrm{blk}} / f_r\ \mathrm{ms}$), whereas decoding runs far faster than real time ($\mathrm{RTF} \ll 1$); mixing physical frame periods with measured LM TTFP skews latency budgets. Moreover, mono discrete codecs destroy inter-microphone phase differences, so far-field arrays must perform linear beamforming before entering a mono codec (see [Chapter 18 §18.2](18_spatial-array-enhancement-bridge.md#sec-18-2)).

![Figure 19: First-packet latency breakdown for causal direct decoding vs. sliding-window DiT, alongside NFE step count and CFG compute scaling](../figures_en/fig19_ch03_causal_vs_dit_latency.png)

**Three Questions to Read Figure 19**: (1) **What does the blue `200 ms` vertical dashed line on the left mark?** The natural human turn-taking pause threshold. `Qwen3-TTS-12Hz` (`93 + 4 = 97 ms`), `CosyVoice 2` (`40 + 80 + 30 = 150 ms`), and `Mimi + Moshi` (`200 ms`) all stay at or below `200 ms`—leaving headroom well below Figure 3-B's `320 ms` full-duplex ceiling—while large-window lookahead DiT jumps to `1,040 ms`. (2) **What are `NFE` and `CFG` on the right?** `NFE` is the number of ODE solver steps in flow matching, and `CFG` (Classifier-Free Guidance) doubles compute per step by running conditional and unconditional branches together. (3) **How steep is the compute gap?** Causal direct decoding stays flat at `1×` along the bottom, whereas at the 10-step Euler dashed line, DiT reaches `9.05×` without CFG and `17.05×` with CFG.

<a id="omni-mini-2"></a>

> **Micro-Simulator**: **Omni-Mini Zero-GPU Checkpoint 2 / 9 (Day 4 · RVQ & Bitrate Ledger)** — Continuing from [Chapter 2 Checkpoint 1b](02_acoustic-frontends-ssl.md#omni-mini-1b), first sweep codebook depth interactively in Lab 1 / Sim-03 above, then run `python3 -m codes.chapters.ch03.chapter03_experiments --exercise E03-08` and `--exercise E03-11`, and fill in the matching stubs in `codes/chapters/ch03/student/stubs.py`. Continue next to [Chapter 4 Checkpoint 3](04_asr-translation-speaker.md#omni-mini-3) for CTC transcription.

---

<a name="sec-3-6"></a>

## 3.6 Out-of-Domain Degradation, Production Selection, and Tiered Exercises (E03-01 to E03-20)

<a name="sec-3-6-1"></a>

### 3.6.1 Out-of-Domain Artifact Probe and Chapter Failure-Boundary Ledger

Codecs trained purely on clean speech with speech SSL distillation pack their codewords tightly inside the low-frequency formant subspace. When presented with polyphonic music or sharp high-frequency fricatives, chords collapse audibly. Quantify this degradation via the out-of-domain SNR drop:

$$
\Delta \mathrm{SNR}_{\mathrm{OOD}} = \mathrm{SNR}_{\mathrm{speech}} - \mathrm{SNR}_{\mathrm{OOD}} \tag{3-33}
$$

> **Symbol Quick Reference**: Here $\mathrm{SNR}_{\mathrm{speech}}$ and $\mathrm{SNR}_{\mathrm{OOD}}$ denote the reconstruction SNR (`dB`) of the same codebook on in-domain speech versus high-frequency out-of-domain inputs. `E03-17` measures `3.411 dB` in-domain versus `0.372 dB` out-of-domain, a net drop of `3.04 dB`.

| Module | Falsifiable One-Line Failure Boundary | Engineering Alternative / Remedy |
|---|---|---|
| **Naive VQ + STE** | Large tables ($V \ge 4096$) without resets or normalization collapse below $25\%$; STE ignores angle mismatch | Use FSQ / BSQ, or combine SimVQ + Rotation Trick + EMA |
| **Even-Level FSQ** | Omitting the $+ h_j$ shift before rounding on even $L_j$ makes open endpoints unreachable and drops 1 level/axis | Follow Eq. (3-15) strictly: shift by $+ h_j$ before rounding |
| **Serial RVQ Distillation** | Semantic residuals feed directly into acoustic levels, pitting phonetic accuracy against audio fidelity | Switch to Mimi parallel Split-RVQ or Voxtral hybrid VQ+FSQ |
| **Ultra-Low-Rate Streaming** | Below `6.25 Hz` has no offline phoneme cliff (`2606.16969`), yet `>160 ms` frame buffering breaks live dialogue | Stay at `12.5 Hz` (or `6.25–7.5 Hz`) live; reserve `1.6–3.1 Hz` for offline |
| **Hard-Cut Non-Causal Vocoding** | Slicing offline vocoders directly into chunks triggers huge phase clicks at every boundary | Prefer causal ring caches (Code2Wav / Mimi); otherwise apply complementary Hann OLA |

<a name="sec-3-6-2"></a>

### 3.6.2 Codec Selection Starting Points Across Six Production Scenarios

| Production Scenario | Recommended Codec / Tokenizer | Recommended Vocoder / Decoder | Rate / Bitrate / First Packet | Core Selection Rationale |
|---|---|---|---|---|
| **Ultra-Low-Latency Full-Duplex** | **MOSS-Audio-Tokenizer** (incl. Nano) / **Qwen3-TTS-12Hz** / **Mimi** | Built-in causal decoder / **Code2Wav** | 12.5 Hz · 1.1–2.2 kbps · 80–97 ms | Strictly causal ring cache, zero lookahead, click-free first-frame playback (Ch. 6, 9) |
| **Multilingual High-Fidelity Omni** | **Voxtral Codec** (1×VQ + 36D FSQ) / **MiMo-Audio-Tokenizer** | Parallel acoustic decoder / causal conv | 12.5–25 Hz · 2.14–2.25 kbps | Avoids deep RVQ drift; semantics take only `7.6%` of payload |
| **Unmodified Text LLM Single Stream** | **NeuCodec (Apache-2.0)** / **X-Codec 2.0** / **NVIDIA NanoCodec** | Built-in single-stream decoder / **Vocos** | 12.5–50 Hz · 0.80 kbps | Collapse-free flat FSQ stream trainable via simple vocabulary expansion |
| **Ultra-Low-Bandwidth Comms / Archive** | **ZipCodec** / **Kanade (MioCodec)** / **FocalCodec (BSQ)** | Causal spherical or lightweight decoder | 6.25–12.5 Hz · 0.17–0.80 kbps | Sub-kilobit intelligibility when `80–160 ms` frame latency is acceptable |
| **Continuous Backbones & Long Podcasts** | **VibeVoice 7.5 Hz** ($\sigma$-VAE) / **MingTok-Audio** | Continuous flow matching / diffusion | 7.5–50 Hz · continuous latent | Avoids discrete quantization error; feeds Chapter 17 continuous backbones |
| **Music & Full-Band Sound Effects** | **DAC (44.1 kHz)** / **Oobleck VAE** / **Higgs v2** | **BigVGAN v2** / **Vocos** | 25–86 Hz · 2.0–7.75 kbps | Preserves full-band overtones and polyphonic phase beyond speech codebooks (Ch. 8) |

<a name="sec-3-6-3"></a>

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

**Problem** (Hand math + check): Using decimal bitrate rules (Eqs. 3-11, 3-14, and 3-21) alongside `codec_bitrate_bps`, `nonuniform_rvq_bitrate`, and `hybrid_vq_fsq_bitrate` in `vq_rvq_fsq.py`, compute three budgets: (1) **Hybrid VQ+FSQ**: semantic, acoustic, total bitrate, and semantic share for `Voxtral Codec` (`12.5 Hz`, 1-level `8,192` semantic VQ + 36D `21`-level acoustic FSQ); (2) **Non-uniform RVQ**: bitrates and savings vs. uniform `1,024` codebooks for `MiMo-Audio-Tokenizer` (`25 Hz`, `2×1024 + 18×128`) at `4 / 8 / 12 / 20` levels; (3) **Uniform baselines**: `Mimi` 6/8/16/32-cb, `Qwen3-TTS-12Hz` (16-cb), and four single-stream codecs (Single-Codec, S3Tokenizer, FocalCodec, TaDiCodec).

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

**Problem** (Hand math + check): Using Eq. (3-32), complete two checks: (1) verify total upsampling ratios of `Code2Wav` `(8,5,4,3)` + `(2,2)` and `Mimi` `(2,8,6,5,4)`, confirming both map `12.5 Hz` back to `24 kHz`; (2) compute first-packet latency for `Qwen3-TTS-Tokenizer-12Hz` (0.6B measured `93 ms` LM TTFP + `4 ms` decode; 1.7B `101 ms`), `Mimi + Moshi` (`12.5 Hz`, $B_{\mathrm{blk}}=1, B_{\mathrm{la}}=0, \Delta_{\mathrm{ac}}=1$), `CosyVoice 2` (2-token lookahead `150 ms` measured vs. 3-token lookahead `160 ms` algorithmic floor), and `Qwen2.5-Omni` sliding-window DiT (`50 Hz` Mel `24 + 24` frames + `80 ms` ODE).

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

$\lambda_0 = 0.75$; both orthogonality and forward error equal `4.44 × 10⁻¹⁶`; backward gradient is $\lambda_0\mathbf{R}_0^\top\mathbf{g} = [0.0, -0.75, 0.0]^\top$.

</details>

<a id="e03-07"></a>

#### E03-07: Unit-Sphere Identity and Scale Invariance in DAC Factorized L2-Normalized VQ

**Problem**: Project 24 frames of 16D latents down to 8D and apply Eq. (3-13) over 32 codewords. Verify the unit-sphere squared-distance identity error and index invariance after scaling inputs by $5\times$.

<details><summary>Final Answer</summary>

Maximum identity error is `8.88 × 10⁻¹⁶`; all 24 frame indices remain `100%` identical after $5\times$ scaling.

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

Cache sizes are `2` and `4` frames, irregular-chunk max error is `4.44 × 10⁻¹⁶`, and streaming iSTFT minimum tail length is `768` samples (`48 ms`).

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

Split-RVQ MSE is `0.196548`; 64 frames naturally activate `63` distinct FSQ codewords; causal streaming error is `4.44 × 10⁻¹⁶`; OLA lowers click ratio from `7.281` to `1.469`; first-packet latency locks at `97.0 ms`.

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

## Primary Sources and Further Reading

1. **Quantization & Gradient Stabilization**: van den Oord, A. et al. (2017), *VQ-VAE* (`arXiv:1711.00937`); Mentzer, F. et al. (2023), *FSQ* (`arXiv:2309.15505`); Yu, L. et al. (2023), *LFQ / MAGVIT-v2* (`arXiv:2310.05737`); Zhao, Y. et al. (2024), *BSQ* (`arXiv:2406.07548`); Fifty, C. et al. (2024), *Rotation Trick* (`arXiv:2410.06424`); Zhu, Y. et al. (2024), *SimVQ* (`arXiv:2411.02038`).
2. **Causal Streaming & Acoustic Pillars**: SoundStream (`arXiv:2107.03312`); EnCodec (`arXiv:2210.13438`); DAC (`arXiv:2306.06546`); BigCodec (`arXiv:2409.05377`); Moshi & Mimi (`arXiv:2410.00037`); Qwen3-TTS-Tokenizer-12Hz (`arXiv:2601.15621`); MOSS-Audio-Tokenizer (`arXiv:2602.10934`); MiMo-Audio-Tokenizer (`arXiv:2512.23808`); SAC (`arXiv:2510.16841`).
3. **FSQ, Hybrid Quantization & Continuous Bridging**: X-Codec 2.0 / Llasa (`arXiv:2502.04128`); NVIDIA NanoCodec (`arXiv:2508.05835`); NeuCodec (`arXiv:2509.09550`); VibeVoice (`arXiv:2508.19205`, `2601.18184`); MingTok-Audio (`arXiv:2511.05516`); Voxtral Codec (`arXiv:2603.25551`); Kanade / MioCodec (`arXiv:2602.00594`); Writability Probe (`arXiv:2612.14317`).
4. **Ultra-Low Frame Rates, VFR & Tonal Fidelity**: FocalCodec & Stream (`arXiv:2502.04465`, `2509.16195`); TaDiCodec (`arXiv:2508.16790`); FlexiCodec (`arXiv:2510.00981`); Probing Low Frame Rate (`arXiv:2606.16969`); ZipCodec (`arXiv:2609.11642`); ToneUnit (`arXiv:2406.08989`); Lexical Tone Quantization (`arXiv:2604.07467`).
5. **Neural Vocoders & Streaming Synthesis**: HiFi-GAN (`arXiv:2010.05646`); BigVGAN (`arXiv:2206.04658`); Vocos (`arXiv:2306.00814`); HiFTNet (`arXiv:2309.09493`); Qwen2.5-Omni Sliding-Window DiT (`arXiv:2503.20215`).
