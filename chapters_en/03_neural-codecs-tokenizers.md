# Chapter 3: Neural Audio Codecs, Tokenizers & Streaming Vocoders

🌐 [简体中文](../chapters/03_neural-codecs-tokenizers.md) ｜ **English**

> **Scope & Reproducibility**: This chapter covers **Gate 2a**, building on Chapter 0's quantization mathematics ([§0.3](00_math-foundations.md#sec-0-3)) and Chapter 2's acoustic front-ends. It provides the full technical dissection of **Mimi, Qwen-TTS-Tokenizer-12Hz, S3Tokenizer, X-Codec 2.0, and Code2Wav**. Multi-codebook autoregressive layouts reside in Chapter 4, full-duplex state machines in Chapter 9, full benchmark ledgers in Chapter 13, and tokenizer-free continuous approaches in Chapter 15. All 18 zero-GPU experiments and 8 audio clips live in [`chapter03_experiments.py`](../codes/chapters/ch03/chapter03_experiments.py) and [`MANIFEST.json`](../codes/chapters/ch03/audio/MANIFEST.json), with interactive visualizations in [Lab 1](../assets/readme/lab/lab01_mel_rvq_codec.html).

Chapter 2 addressed how models *listen* to sound waves. Yet whenever a model must **speak aloud or handle listening and speaking inside a unified discrete vocabulary**, it needs a symmetric bidirectional discrete pathway: an encoder compressing waveforms into ultra-low-bitrate integer symbols, and a decoder or vocoder restoring high-fidelity audio within tens of milliseconds without boundary clicks. This chapter dissects training losses and quantization gradients, acoustic codecs and lookup-free scalar quantization, semantic-acoustic disentangled tokenizers, ultra-low and variable frame-rate frontiers, and streaming vocoder architectures.

> **Minimal Operational Metric Box #1 (Codec Reconstruction Quick Reference; Full Definitions & Red Lines → Chapter 13)**
>
> - **`PESQ-WB / PESQ-NB ↑`**: ITU-T P.862 intrusive speech quality score, capped at $4.64$ (wideband) and $4.55$ (narrowband), strongly sensitive to sample-level temporal and phase alignment.
> - **`STOI ↑`**: Short-Time Objective Intelligibility in $[0, 1]$, measuring time-frequency envelope correlation between reconstructed and reference speech.
> - **`UTMOS ↑`**: Neural reference-free naturalness predictor ($1\sim 5$); a proxy metric only—**never equivalent to human blind-listening MOS**, and absolute scores across separate listening panels are never directly comparable.
> - **`dWER ↓`**: Decoded Word Error Rate (%), obtained by transcribing reconstructed audio with a frozen ASR model against ground truth to measure linguistic fidelity.
> - **`WavLM SIM ↑`**: Cosine similarity in $[0, 1]$ (or $0\sim 100\%$) between reconstructed and reference speaker embeddings from a speaker-verification fine-tuned WavLM model.

Keep two evaluation red lines in mind while reading the quantitative tables below. High proxy scores can conceal localized metallic artifacts and must be verified with listening checks and out-of-domain probes. Likewise, `streaming` and `strictly causal` are distinct properties whose latency must be broken into chunk buffering, lookahead, and compute overhead (all four red lines are detailed in Chapter 13).

---

<a name="sec-3-1"></a>

## 3.1 Neural Codec Objectives: Multi-Resolution STFT, Adversarial GANs, and Quantization Gradients

Training a high-fidelity neural audio codec confronts two fundamental obstacles. First, sample-wise time-domain mean squared error collapses under perceptually inaudible phase shifts, driving models to emit muffled average waveforms. Second, discrete nearest-neighbor lookup severs backpropagation at $\arg\min$. This section derives the core equations that resolve both barriers.

<a name="sec-3-1-1"></a>

### 3.1.1 Multi-Resolution STFT Loss: Why Time-Domain L2 Fails Under Phase Shifts

**Physical intuition**. Human hearing is largely insensitive to a global phase offset on a steady vowel: as long as the harmonic amplitude envelope and local group delay match, the sound remains natural. In raw waveform space, however, shifting a sinusoid by half a cycle inflates sample-wise $L_2$ error to four times the original signal energy, forcing networks to output near-zero averages in hard-to-predict high frequencies.

Neural codecs and vocoders therefore optimize a **Multi-Resolution STFT (MR-STFT) loss**. Let $x[n]$ and $\hat{x}[n]$ denote ground-truth and reconstructed waveforms, and choose $M$ STFT configurations $\{(N_{\mathrm{fft}}^{(m)}, H^{(m)}, N_{\mathrm{win}}^{(m)})\}_{m=1}^{M}$ spanning short and long windows. Writing linear magnitude spectrograms at scale $m$ as $\mathbf{S}_m = |X_m[k,\ell]|$ and $\hat{\mathbf{S}}_m = |\hat{X}_m[k,\ell]|$, single-scale **spectral convergence** and **log-magnitude $L_1$** losses are:

$$\mathcal{L}_{\mathrm{sc}}^{(m)}(x, \hat{x}) = \frac{\|\mathbf{S}_m - \hat{\mathbf{S}}_m\|_{F}}{\|\mathbf{S}_m\|_{F} + \varepsilon}, \qquad \mathcal{L}_{\mathrm{mag}}^{(m)}(x, \hat{x}) = \frac{1}{N_m}\left\|\ln(\mathbf{S}_m + \varepsilon) - \ln(\hat{\mathbf{S}}_m + \varepsilon)\right\|_{1} \tag{3-1}$$

Here $\|\cdot\|_F$ is the Frobenius norm, $N_m$ is the total number of time-frequency bins, and $\varepsilon = 10^{-7}$ prevents logarithmic overflow. Averaging across all $M$ scales yields the total MR-STFT objective:

$$\mathcal{L}_{\mathrm{MR\text{-}STFT}}(x, \hat{x}) = \frac{1}{M}\sum_{m=1}^{M}\left(\mathcal{L}_{\mathrm{sc}}^{(m)}(x, \hat{x}) + \mathcal{L}_{\mathrm{mag}}^{(m)}(x, \hat{x})\right) \tag{3-2}$$

**Complementary roles and degenerate check**. Spectral convergence $\mathcal{L}_{\mathrm{sc}}^{(m)}$ emphasizes high-energy fundamentals and low-frequency formants, whereas $\mathcal{L}_{\mathrm{mag}}^{(m)}$ magnifies faint high-frequency harmonics and fricatives on a logarithmic scale. Short windows lock onto plosive transients, while long windows resolve closely spaced harmonics. When $\hat{x} \equiv x$, $\mathbf{S}_m \equiv \hat{\mathbf{S}}_m$ and every term vanishes identically.

**Numerical verification (`E03-01`)**. At $f_s = 16\ \mathrm{kHz}$, form a $2048$-sample two-harmonic reference $y_{\mathrm{clean}} = 0.6\sin(2\pi\cdot 220 t_{\mathrm{c}}) + 0.3\sin(2\pi\cdot 880 t_{\mathrm{c}})$. Compare two perturbations: $y_{\mathrm{phase}}$, which adds only $+0.8 / -1.1\ \mathrm{rad}$ phase shifts, and $y_{\mathrm{env}}$, which replaces the upper harmonic with $0.12\sin(2\pi\cdot 1200 t_{\mathrm{c}})$.

Across the three STFT scales $(256,64,256)$, $(512,128,512)$, and $(1024,256,1024)$, `multi_resolution_stft_loss` outputs:

- Identical signal: total loss is exact **`0.0`**;
- Pure phase shift: spectral convergence is only **`0.0021`** (highly robust to phase shift), total loss **`0.3490`**;
- Spectral envelope distortion: spectral convergence surges to **`0.4814`** (over $229\times$ higher), total loss **`1.3313`**.

<a name="sec-3-1-2"></a>

### 3.1.2 Adversarial GAN Hinge Loss, Feature Matching, and Gradient Balancing

> **Prerequisite Micro-Bridge: GAN Hinge Training and DiT / Flow Matching Intuition**. Before reading Eq. (3-3) and §3.5.2, keep two generative primitives in mind. **Adversarial Hinge GANs**—popularized for discrete codecs alongside VQGAN (`arXiv:2012.09841`)—train discriminators to score real audio above $+1$ and fake audio below $-1$, while feature matching anchors intermediate perceptual statistics. **Diffusion Transformers (DiTs) and Conditional Flow Matching (CFM)** iteratively integrate a learned velocity field from pure noise back to clean Mel spectra or waveforms (full ODE math in Chapters 6 and 8), achieving rich fidelity at the cost of multi-step inference and chunk-window latency.

Magnitude spectra discard fine phase coupling, so at $1\sim 3\ \mathrm{kbps}$ MR-STFT alone often leaves metallic buzzing. Modern codecs therefore pair multi-discriminator adversarial training—typically combining a **Multi-Period Discriminator (MPD)** checking pitch periodicity with a **Multi-Scale Complex STFT Discriminator (MS-STFTD)** checking real/imaginary phase coherence.

Denote $K_D$ discriminators by $\{\mathcal{D}_{\phi, k}\}_{k=1}^{K_D}$ (global notation `N6`) and generated waveforms by $\hat{x} = \mathcal{G}_\theta(x)$. The hinge adversarial objectives are:

$$\begin{aligned}
\mathcal{L}_{\mathcal{D}}^{\mathrm{hinge}} &= \frac{1}{K_D}\sum_{k=1}^{K_D}\left(\mathbb{E}_{x}\!\left[\max\!\left(0,\, 1 - \mathcal{D}_{\phi, k}(x)\right)\right] + \mathbb{E}_{\hat{x}}\!\left[\max\!\left(0,\, 1 + \mathcal{D}_{\phi, k}(\hat{x})\right)\right]\right), \\
\mathcal{L}_{\mathcal{G}}^{\mathrm{codec}} &= \frac{1}{K_D}\sum_{k=1}^{K_D}\mathbb{E}_{\hat{x}}\!\left[\max\!\left(0,\, 1 - \mathcal{D}_{\phi, k}(\hat{x})\right)\right], \qquad
\mathcal{L}_{\mathcal{G}}^{\mathrm{std}} = -\frac{1}{K_D}\sum_{k=1}^{K_D}\mathbb{E}_{\hat{x}}\!\left[\mathcal{D}_{\phi, k}(\hat{x})\right]
\end{aligned} \tag{3-3}$$

SoundStream, EnCodec, and Mimi use the margin-clipped generator objective $\mathcal{L}_{\mathcal{G}}^{\mathrm{codec}}$: once synthetic audio scores above $1$, adversarial gradients halt, preventing runaway score chasing that degrades audio quality. By contrast, the standard Lim–Ye formulation $\mathcal{L}_{\mathcal{G}}^{\mathrm{std}}$ is unbounded above.

To feed intermediate perceptual features from the discriminators back to the generator, training adds a **normalized feature-matching loss**. Letting $\mathcal{D}_{\phi,k}^{(\ell)}$ denote layer $\ell$ (out of $L_k$) of discriminator $k$:

$$\mathcal{L}_{\mathrm{FM}}(\mathcal{G}_\theta) = \frac{1}{K_D}\sum_{k=1}^{K_D}\frac{1}{L_k}\sum_{\ell=1}^{L_k} \frac{\left\|\mathcal{D}_{\phi, k}^{(\ell)}(x) - \mathcal{D}_{\phi, k}^{(\ell)}(\hat{x})\right\|_{1}}{\left\|\mathcal{D}_{\phi, k}^{(\ell)}(x)\right\|_{1} + \varepsilon} \tag{3-4}$$

EnCodec (`arXiv:2210.13438`) further introduced a **gradient loss balancer** at the decoder output, normalizing each loss gradient by its moving norm so reconstruction, adversarial, and feature-matching ratios stay scale-invariant. At $1.1\ \mathrm{kbps}$, Mimi (`arXiv:2410.00037`) showed that dropping pointwise reconstruction losses entirely—relying purely on adversarial hinge, feature matching, and semantic distillation—produces crisper, more natural speech.

**Hand-worked toy example (`E03-02`)**. Take real discriminator logits $[1.2, 0.8, 0.5, 1.5]$, weak fake logits $[-0.9, -0.4, -1.3, -0.2]$, and strong fake logits $[0.8, 0.9, 1.1, 0.7]$:

1. Real hinge mean is $\operatorname{mean}([0, 0.2, 0.5, 0]) = 0.175$; weak fake hinge mean is $\operatorname{mean}([0.1, 0.6, 0, 0.8]) = 0.375$, summing to $\mathcal{L}_{\mathcal{D}}^{\mathrm{hinge}} = \mathbf{0.55}$.
2. Weak generator `codec_hinge` is $\operatorname{mean}([1.9, 1.4, 2.3, 1.2]) = \mathbf{1.70}$; strong generator drops to $\operatorname{mean}([0.2, 0.1, 0, 0.3]) = \mathbf{0.15}$.
3. Across two feature maps, layer 1 has mean absolute real norm $1.25$ and $L_1$ difference $0.125$ (ratio $0.10$), while layer 2 has $0.50$ and $0.10$ (ratio $0.20$), averaging to $\mathcal{L}_{\mathrm{FM}} = \mathbf{0.15}$.

<a name="sec-3-1-3"></a>

### 3.1.3 Quantization Gradient Flow: Exact STE Backprop, EMA Dead-Code Reset, SimVQ, and the Rotation Trick

Standard **VQ-VAE** (`arXiv:1711.00937`) training suffers two chronic pathologies in audio codecs: **codebook collapse** (most entries become inactive—early CosyVoice 1 VQ utilized only ~23% of its codes) and **geometric distortion from STE's identity Jacobian**. Four generations of systematic fixes emerged to address them.

![Figure 98: Non-differentiable discrete forward break in VQ-VAE alongside Straight-Through Estimator, Rotation Trick, and SimVQ gradient flows](../figures_en/fig98_concept_vq_ste_gradient.png)

When reading **Figure 98**, follow the dashed red backward arrow and the three bottom panels. Forward nearest-neighbor $\arg\min$ has zero derivative almost everywhere, so STE copies $\partial\mathcal{L}/\partial\mathbf{z}_q$ directly to $\mathbf{z}_e$. The three boxes below correspond to (1) codebook/commitment losses with EMA resets, (2) the Rotation Trick restoring angle and norm alignment, and (3) SimVQ linear coupling alongside lookup-free quantization.

#### 1. Element-Wise Analytical Gradient Check for VQ-VAE (`E03-03`)

Given latent vectors $\mathbf{Z}_e \in \mathbb{R}^{T \times D}$ and codebook $\mathbf{E} \in \mathbb{R}^{V \times D}$, let $k_t^* = \arg\min_k \|\mathbf{z}_{e,t} - \mathbf{e}_k\|_2^2$ and $\mathbf{z}_{q,t} = \mathbf{e}_{k_t^*}$. Under mean normalization over all $TD$ elements, the forward surrogate, auxiliary losses, and analytical gradients are:

$$\begin{aligned}
\mathbf{z}_{q,t}^{\mathrm{STE}} &= \mathbf{z}_{e,t} + \operatorname{sg}\!\left[\mathbf{z}_{q,t} - \mathbf{z}_{e,t}\right], \\
\mathcal{L}_{\mathrm{cb}} &= \frac{1}{TD}\sum_{t=1}^{T}\left\|\operatorname{sg}[\mathbf{z}_{e,t}] - \mathbf{e}_{k_t^*}\right\|_2^2, \qquad
\mathcal{L}_{\mathrm{cmt}} = \frac{\beta_{\mathrm{cmt}}}{TD}\sum_{t=1}^{T}\left\|\mathbf{z}_{e,t} - \operatorname{sg}[\mathbf{e}_{k_t^*}]\right\|_2^2, \\
\frac{\partial \mathcal{L}}{\partial \mathbf{z}_{e,t}} &= \frac{\partial \mathcal{L}_{\mathrm{rec}}}{\partial \mathbf{z}_{q,t}} + \frac{2\beta_{\mathrm{cmt}}}{TD}\left(\mathbf{z}_{e,t} - \mathbf{e}_{k_t^*}\right), \qquad
\frac{\partial \mathcal{L}_{\mathrm{cb}}}{\partial \mathbf{e}_k} = -\frac{2}{TD}\sum_{t:\, k_t^* = k}\left(\mathbf{z}_{e,t} - \mathbf{e}_k\right)
\end{aligned} \tag{3-5}$$

**Hand-worked check**. Set $T=2, D=2, \beta_{\mathrm{cmt}}=0.25$, with $\mathbf{z}_{e,0} = [1.2, -0.7]^\top$, $\mathbf{z}_{e,1} = [-0.8, 0.9]^\top$, and codebook $\mathbf{e}_0 = [1, -1]^\top$, $\mathbf{e}_1 = [-1, 1]^\top$, $\mathbf{e}_2 = [0, 0]^\top$. Nearest neighbors hit `[0, 1]` with exact $0.0$ forward discrepancy.

The two squared-error norms are $0.2^2 + 0.3^2 = 0.13$ and $0.2^2 + (-0.1)^2 = 0.05$; dividing by $TD = 4$ gives $\mathcal{L}_{\mathrm{cb}} = \mathbf{0.045}$. The analytical commitment derivative with respect to $z_{e,0,0}$ is $\frac{2\times 0.25}{4}\times 0.2 = 0.025$, matching centered finite differences to **$2.75 \times 10^{-12}$**.

#### 2. Diagnosing Codebook Collapse and EMA Dead-Code Reset (`E03-04`)

Codebook health requires tracking both **active utilization $U$** and **codebook perplexity $\mathrm{PPL}$**. Let $p_k$ be the empirical usage probability of code $k$ in a batch:

$$U = \frac{1}{V}\sum_{k=1}^{V}\mathbb{I}(p_k > 0), \qquad H = -\sum_{k:\, p_k > 0} p_k \ln p_k, \qquad \mathrm{PPL} = \exp(H) \in [1, V] \tag{3-6}$$

Under uniform usage, $H = \ln V$ and $\mathrm{PPL} = V$. SoundStream and EnCodec replace codebook gradients with online $k$-means EMA updates, Laplace-smoothed counts, and dead-code resets below threshold $N_{\mathrm{dead}}$:

$$\begin{aligned}
N_k^{(t)} &= \gamma N_k^{(t-1)} + (1 - \gamma)\, n_k^{(t)}, \qquad \mathbf{m}_k^{(t)} = \gamma \mathbf{m}_k^{(t-1)} + (1 - \gamma)\sum_{i:\, k_i^* = k} \mathbf{z}_{e,i}, \\
\tilde{N}_k^{(t)} &= \frac{N_k^{(t)} + \varepsilon}{N_{\mathrm{tot}}^{(t)} + V\varepsilon}\, N_{\mathrm{tot}}^{(t)}, \qquad \mathbf{e}_k^{(t)} = \frac{\mathbf{m}_k^{(t)}}{\max(\tilde{N}_k^{(t)}, \varepsilon)}, \qquad N_k^{(t)} < N_{\mathrm{dead}} \implies \mathbf{e}_k^{(t)} \leftarrow \mathbf{z}_{e, r_k}
\end{aligned} \tag{3-7}$$

Here $r_k$ is sampled randomly from active encoder vectors in the current batch. In `E03-04`'s drift simulation ($V=32, D=4$) where 28 initial codes start off-manifold, naive lookup activates only $4/32$ codes ($U = \mathbf{0.125}$, $\mathrm{PPL} = \mathbf{3.595}$); after 4 EMA + reset steps (**$33$** resets total), utilization climbs to **$1.0$** and perplexity reaches **$29.021$**.

![Figure 15: Evolution of active codebook utilization and normalized entropy under naive VQ, EMA dead-code reset, and FSQ](../figures_en/fig15_ch03_codebook_collapse_vs_fsq.png)

In **Figure 15**, compare utilization (left) and normalized entropy (right) under feature drift. Naive VQ-VAE stalls at $44\%\sim 65\%$ active codes because unselected entries receive zero gradient, whereas EMA dead-code reset pushes utilization to $90\%\sim 98\%$ and normalized entropy near $95\%$.

By contrast, implicit-grid FSQ ($L=[4,4,4]$) sustains $95\%\sim 100\%$ utilization and $93\%\sim 98\%$ normalized entropy from step 0 with zero codebook parameters or reset heuristics. When implementing even levels ($L_j = 4$), add the half-width $h_j = 1.5$ before rounding per §3.2.4 Eq. (3-15) so round-to-even never collapses four levels into two.

#### 3. SimVQ: Coupling Every Codeword via One Linear Layer (`E03-05`)

The final line of Eq. (3-5) reveals the algebraic root of VQ collapse: $\partial\mathcal{L}_{\mathrm{cb}}/\partial\mathbf{e}_k$ is non-zero only for codes selected in the current batch, leaving all others frozen. In **SimVQ** (ICCV 2025, `arXiv:2411.02038`), Zhu et al. freeze a random basis matrix $\mathbf{C} \in \mathbb{R}^{V \times D_c}$ and generate the effective codebook through one shared linear layer $\mathbf{W} \in \mathbb{R}^{D_c \times D}$: $\mathbf{C}_{\mathrm{eff}} = \mathbf{C}\mathbf{W}$.

Writing the direct gradient on the effective codebook as $\mathbf{G}_{\mathrm{eff}} = \frac{\partial \mathcal{L}}{\partial \mathbf{C}_{\mathrm{eff}}}$, the matrix chain rule yields the update on $\mathbf{W}$ and the resulting simultaneous shift across all $V$ effective codes at step size $\eta$:

$$\mathbf{C}_{\mathrm{eff}} = \mathbf{C}\mathbf{W}, \qquad \frac{\partial \mathcal{L}}{\partial \mathbf{W}} = \mathbf{C}^\top \mathbf{G}_{\mathrm{eff}}, \qquad \Delta \mathbf{C}_{\mathrm{eff}} = \mathbf{C}\left(\mathbf{W} - \eta \frac{\partial \mathcal{L}}{\partial \mathbf{W}}\right) - \mathbf{C}\mathbf{W} = -\eta\left(\mathbf{C}\mathbf{C}^\top\right)\mathbf{G}_{\mathrm{eff}} \tag{3-8}$$

**Algebraic insight and degenerate check**. Whenever the rows of $\mathbf{C}$ are not mutually orthogonal, the Gram matrix $\mathbf{C}\mathbf{C}^\top$ is dense almost everywhere. Even if a batch hits **only $1$ single codeword**, the gradient through $\mathbf{W}$ rotates and rescales **all $V$ effective codewords together**.

In `E03-05` ($V=16, D=4$, single frame hitting 1 code), direct VQ moves just **$1$** entry while SimVQ updates all **$16/16$** effective codewords. Degenerate limit: setting $\mathbf{C} = \mathbf{I}_V$ gives $\mathbf{C}\mathbf{C}^\top = \mathbf{I}_V$, reducing Eq. (3-8) identically to isolated standard VQ. Complementarily, **IBQ** (Index Backpropagation Quantization, `arXiv:2412.02692`) backpropagates through soft similarities across the entire vocabulary to achieve joint full-codebook updates.

#### 4. Rotation Trick: Angle- and Norm-Preserving Gradient Transport (`E03-06`)

Standard STE forces $\partial \mathbf{z}_q / \partial \mathbf{z}_e = \mathbf{I}$, discarding the angle and magnitude ratio between $\mathbf{z}_e$ and $\mathbf{z}_q$. In the **Rotation Trick** (ICLR 2025, `arXiv:2410.06424`), Fifty et al. construct a frame-specific orthogonal rotation $\mathbf{R}$ and scalar rescaling $\lambda$ satisfying $\mathbf{z}_q = \lambda\mathbf{R}\mathbf{z}_e$ identically, then apply stop-gradient to $\lambda\mathbf{R}$.

Let unit vectors be $\hat{\mathbf{z}}_e = \mathbf{z}_e / \|\mathbf{z}_e\|_2$, $\hat{\mathbf{z}}_q = \mathbf{z}_q / \|\mathbf{z}_q\|_2$, and their bisector $\hat{\mathbf{r}} = \frac{\hat{\mathbf{z}}_e + \hat{\mathbf{z}}_q}{\|\hat{\mathbf{z}}_e + \hat{\mathbf{z}}_q\|_2}$. In the antipodal case $\hat{\mathbf{z}}_q = -\hat{\mathbf{z}}_e$ ($D \ge 2$), pick any unit $\hat{\mathbf{u}} \perp \hat{\mathbf{z}}_e$ and form the proper $180^\circ$ rotation $\mathbf{R} = \mathbf{I} - 2\hat{\mathbf{z}}_e\hat{\mathbf{z}}_e^\top - 2\hat{\mathbf{u}}\hat{\mathbf{u}}^\top \in \mathrm{SO}(D)$ (reducing to $-\mathbf{I}$ at $D=2$). Generally, two Householder reflections yield:

$$\begin{aligned}
\lambda &= \frac{\|\mathbf{z}_q\|_2}{\|\mathbf{z}_e\|_2}, \qquad \mathbf{R} = \mathbf{I} - 2\hat{\mathbf{r}}\hat{\mathbf{r}}^\top + 2\hat{\mathbf{z}}_q\hat{\mathbf{z}}_e^\top, \\
\mathbf{z}_q^{\mathrm{rot}} &= \operatorname{sg}\!\left[\lambda \mathbf{R}\right]\mathbf{z}_e, \qquad \frac{\partial \mathcal{L}}{\partial \mathbf{z}_e} = \left(\lambda \mathbf{R}\right)^\top \frac{\partial \mathcal{L}}{\partial \mathbf{z}_q} = \lambda \mathbf{R}^\top \frac{\partial \mathcal{L}}{\partial \mathbf{z}_q}
\end{aligned} \tag{3-9}$$

**Zero-skip proof**. Write $c = \hat{\mathbf{z}}_e^\top \hat{\mathbf{z}}_q$, so $\|\hat{\mathbf{z}}_e + \hat{\mathbf{z}}_q\|_2^2 = 2(1 + c)$ and $\hat{\mathbf{r}}^\top \hat{\mathbf{z}}_e = \hat{\mathbf{r}}^\top \hat{\mathbf{z}}_q = \sqrt{(1 + c)/2}$. Expanding $\mathbf{R}\hat{\mathbf{z}}_e$ and $\mathbf{R}^\top \mathbf{R}$ term by term:

$$\begin{aligned}
\mathbf{R}\hat{\mathbf{z}}_e &= \hat{\mathbf{z}}_e - 2\left(\hat{\mathbf{r}}^\top \hat{\mathbf{z}}_e\right)\hat{\mathbf{r}} + 2\hat{\mathbf{z}}_q\left(\hat{\mathbf{z}}_e^\top \hat{\mathbf{z}}_e\right) = \hat{\mathbf{z}}_e - (\hat{\mathbf{z}}_e + \hat{\mathbf{z}}_q) + 2\hat{\mathbf{z}}_q = \hat{\mathbf{z}}_q, \\
\mathbf{R}^\top \mathbf{R} &= \left(\mathbf{I} - 2\hat{\mathbf{r}}\hat{\mathbf{r}}^\top + 2\hat{\mathbf{z}}_e\hat{\mathbf{z}}_q^\top\right)\left(\mathbf{I} - 2\hat{\mathbf{r}}\hat{\mathbf{r}}^\top + 2\hat{\mathbf{z}}_q\hat{\mathbf{z}}_e^\top\right) \\
&= \mathbf{I} + 2\hat{\mathbf{z}}_e\hat{\mathbf{z}}_q^\top + 2\hat{\mathbf{z}}_q\hat{\mathbf{z}}_e^\top - 4(\hat{\mathbf{r}}^\top\hat{\mathbf{z}}_q)\hat{\mathbf{r}}\hat{\mathbf{z}}_e^\top - 4(\hat{\mathbf{z}}_q^\top\hat{\mathbf{r}})\hat{\mathbf{z}}_e\hat{\mathbf{r}}^\top + 4\hat{\mathbf{z}}_e\hat{\mathbf{z}}_e^\top \\
&= \mathbf{I} + 2\hat{\mathbf{z}}_e\hat{\mathbf{z}}_q^\top + 2\hat{\mathbf{z}}_q\hat{\mathbf{z}}_e^\top - 2(\hat{\mathbf{z}}_e + \hat{\mathbf{z}}_q)\hat{\mathbf{z}}_e^\top - 2\hat{\mathbf{z}}_e(\hat{\mathbf{z}}_e + \hat{\mathbf{z}}_q)^\top + 4\hat{\mathbf{z}}_e\hat{\mathbf{z}}_e^\top = \mathbf{I}
\end{aligned} \tag{3-10}$$

Multiplying both sides by $\|\mathbf{z}_q\|_2$ recovers the exact forward identity $\lambda \mathbf{R}\mathbf{z}_e = \mathbf{z}_q$. Degenerate check: when $\mathbf{z}_e = \mathbf{z}_q$, $\lambda=1$, $\hat{\mathbf{r}} = \hat{\mathbf{z}}_e$, and $\mathbf{R} = \mathbf{I}$, smoothly reducing back to standard STE.

**3D hand-worked example (`E03-06`)**. Set frame 0 to $\mathbf{z}_e = [2.0, 0, 0]^\top$, $\mathbf{z}_q = [0, 1.5, 0]^\top$, and upstream gradient $\mathbf{g} = [1.0, 0, 0]^\top$. We obtain $\lambda = 1.5 / 2.0 = \mathbf{0.75}$ and $\hat{\mathbf{r}} = \frac{1}{\sqrt{2}}[1, 1, 0]^\top$, so $\mathbf{R}$ rotates the $x$-axis counterclockwise by $+90^\circ$ onto the $y$-axis.

Measured orthogonality error and forward error are both **$4.44 \times 10^{-16}$**. The backward gradient rotates clockwise and rescales to $\lambda \mathbf{R}^\top \mathbf{g} = \mathbf{[0.0, -0.75, 0.0]^\top}$, preserving relative geometry instead of blindly copying $[1.0, 0, 0]^\top$ as STE does.

> **Section Failure Boundary**: Multi-discriminator GAN training without gradient balancing and with excessive adversarial weight induces high-frequency hiss and linguistic distortion. Likewise, naive VQ on large vocabularies ($V \ge 4096$) without EMA resets, SimVQ, or spherical normalization routinely drops below $25\%$ codebook utilization within a few thousand steps.

---

<a name="sec-3-2"></a>

## 3.2 Acoustic Codec Taxonomy: RVQ, Quantizer Dropout, and Lookup-Free Scalar Quantization

Acoustic codecs evolved along two axes between 2021 and 2026: bitrates fell from $6\sim 24\ \mathrm{kbps}$ to sub-kbps single codebooks, while quantization shifted from explicit lookup tables toward **implicit lookup-free scalar quantization**.

<a name="sec-3-2-1"></a>

### 3.2.1 Discrete Bitrate Arithmetic, Tensor Axis Bridging, and Multi-Stage RVQ Decay

Given sampling rate $f_s$ and cumulative stride $S$, the frame rate is $f_r = f_s / S$. When each frame emits $Q$ codebooks of sizes $V_q$, the decimal bitrate $R$ (in `bps`, convention `N7`) is:

$$f_r = \frac{f_s}{S}, \qquad R = f_r \sum_{q=1}^{Q} \log_2(V_q)\ \mathrm{bps} \tag{3-11}$$

**Tensor axis bridging (convention `N9`)**. Language-model training pipelines typically use time-first layout `(B, T, Q)`, whereas codec repositories such as EnCodec, DAC, and Mimi commonly return codebook-first layout `(B, Q, T)`. Our helper `swap_time_codebook_axes` in `vq_rvq_fsq.py` converts explicitly between both layouts so codebook axes are never mistakenly fed into temporal attention.

**Multi-stage RVQ and Quantizer Dropout**. During training, each utterance samples a random truncation depth $Q_{\mathrm{drop}} \sim \mathcal{U}\{1, \dots, Q\}$ and sums only the first $Q_{\mathrm{drop}}$ stages into the decoder:

$$\begin{aligned}
\mathbf{r}_0 &= \mathbf{z}_e, \qquad \mathbf{q}_q = \mathcal{Q}_q(\mathbf{r}_{q-1}), \qquad \mathbf{r}_q = \mathbf{r}_{q-1} - \mathbf{q}_q, \\
\hat{\mathbf{z}}_{1:Q_{\mathrm{drop}}} &= \sum_{q=1}^{Q_{\mathrm{drop}}}\mathbf{q}_q, \qquad \mathrm{SNR}_q = 10\log_{10}\frac{\mathbb{E}[\|\mathbf{z}_e\|_2^2]}{\mathbb{E}[\|\mathbf{r}_q\|_2^2]}
\end{aligned} \tag{3-12}$$

Quantizer Dropout yields two advantages: a single checkpoint supports elastic bitrate truncation at inference time, while early stages are forced to absorb the highest-variance skeleton first in a strict coarse-to-fine hierarchy. In `E03-08`, an 8-stage $K=8$ RVQ on $128 \times 8$ features reaches SNRs of **`[2.256, 4.482, 8.975, 18.116]` dB** at $Q=1,2,4,8$, with exact stage-4 truncation equivalence and transposed shape `[8, 128]`.

![Figure 14: Geometric decay of RVQ residual energy across codebook depth and diminishing marginal SNR gains](../figures_en/fig14_ch03_rvq_residual_decay.png)

In **Figure 14** (25 Hz, $K=8$, $75\ \mathrm{bps}$/stage on four-vowel log-Mel latents), compare the two panels. Left: residual energy ratio decays geometrically with factor $\rho = 0.63$ per stage. Right: the first two stages contribute $+5.4\ \mathrm{dB}$ and $+4.4\ \mathrm{dB}$, whereas stages $4\sim 8$ taper to roughly $+1.4\ \mathrm{dB}$ each (reaching $19.4\ \mathrm{dB}$ cumulatively), explaining why LLM trunks often predict only shallow layers directly.

<a name="sec-3-2-2"></a>

### 3.2.2 Acoustic Codec Evolution: SoundStream, EnCodec, DAC, and Grouped / Multi-Scale Topologies

First-generation acoustic codecs prioritized full-bandwidth waveform fidelity across speech, music, and environmental sound:

- **SoundStream (Google, 2021, `arXiv:2107.03312`) and EnCodec (Meta, 2022, `arXiv:2210.13438`)**: Established the causal SEANet + RVQ + Quantizer Dropout + multi-discriminator GAN blueprint. EnCodec 24 kHz mono is strictly causal with encoder downsampling strides $(2,4,5,8)$ (decoder upsampling $(8,5,4,2)$), total stride $S = 320$ ($75\ \mathrm{Hz}$, $13.33\ \mathrm{ms}$ hop), a 2-layer LSTM, and $V=1{,}024$ across $Q \in \{2,\dots,32\}$ ($1.5\sim 24\ \mathrm{kbps}$); by contrast, **48 kHz stereo EnCodec ($150\ \mathrm{Hz}$) is non-causal**.
- **Descript Audio Codec (DAC, 2023, `arXiv:2306.06546`)**: High-fidelity general-audio benchmark whose 44.1 kHz model uses strides $(2,4,8,8)=512$ ($86.13\ \mathrm{Hz}$), $Q=9, V=1024$ (~$7.75\sim 8.0\ \mathrm{kbps}$). DAC drives utilization near $100\%$ via BigVGAN Snake activations (§3.5.1), upgraded discriminators, and **low-dimensional factorized $\ell_2$-normalized codebooks** pioneered by **ViT-VQGAN** (`arXiv:2110.04627`).

**Deriving DAC's spherical identity and scale invariance (`E03-07`)**. DAC projects features through $\mathbf{W}_{\mathrm{in}} \in \mathbb{R}^{D \times d_c}$ into a compact space (e.g., $d_c=8$), then normalizes both $\mathbf{u}_t = \mathbf{z}_{e,t}\mathbf{W}_{\mathrm{in}}$ and codewords $\mathbf{e}_k$ onto the unit hypersphere $\mathbb{S}^{d_c-1}$:

$$\hat{\mathbf{u}}_t = \frac{\mathbf{u}_t}{\|\mathbf{u}_t\|_2}, \qquad \hat{\mathbf{e}}_k = \frac{\mathbf{e}_k}{\|\mathbf{e}_k\|_2}, \qquad \|\hat{\mathbf{u}}_t - \hat{\mathbf{e}}_k\|_2^2 = \|\hat{\mathbf{u}}_t\|_2^2 + \|\hat{\mathbf{e}}_k\|_2^2 - 2\langle \hat{\mathbf{u}}_t, \hat{\mathbf{e}}_k \rangle = 2 - 2\langle \hat{\mathbf{u}}_t, \hat{\mathbf{e}}_k \rangle \tag{3-13}$$

Scaling any input by $\alpha > 0$ leaves $\hat{\mathbf{u}}_t$ unchanged, making Euclidean nearest-neighbor search equivalent to maximizing cosine similarity and immune to norm drift. In `E03-07`, spherical identity error is **$8.88 \times 10^{-16}$** with identical indices under $5\times$ scaling. Yet DAC collapses at ultra-low bitrates: truncating to $1\ \mathrm{kbps}$ (`DAC-1k`) on LibriSpeech `test-clean` drops `PESQ-WB` from $2.59$ (`DAC-4k`) to $1.25$ and `SIM` to $0.44$.

Three additional acoustic topologies broadened codebook depth and bandwidth:

- **HiFi-Codec (2023, `arXiv:2305.02765`) Group RVQ (GRVQ)**: Splits channels into $G$ parallel groups with shallow $Q'$-stage RVQ, cutting total depth to 4 layers (50 Hz, $2.0\ \mathrm{kbps}$):
  $$\mathbf{z}_e = \left[\mathbf{z}_e^{(1)},\, \dots,\, \mathbf{z}_e^{(G)}\right], \qquad \hat{\mathbf{z}}_e^{(g)} = \sum_{q=1}^{Q'} \mathcal{Q}_{g,q}\!\left(\mathbf{r}_{q-1}^{(g)}\right), \qquad \hat{\mathbf{z}}_e = \left[\hat{\mathbf{z}}_e^{(1)},\, \dots,\, \hat{\mathbf{z}}_e^{(G)}\right] \tag{3-14}$$
- **APCodec / APCodec+ (2024, `arXiv:2402.10533`, `2410.22807`)**: Encodes amplitude and phase spectra in parallel on ConvNeXt v2 and reconstructs via iSTFT, reaching **48 kHz** at $4.5\sim 6.0\ \mathrm{kbps}$ ($150\ \mathrm{Hz}$); streaming APCodec-S lowers latency via non-causal-to-causal distillation.
- **SNAC (2024, `arXiv:2410.14411`)**: Multi-scale RVQ assigns coarser-to-finer temporal rates across stages—12 Hz, 23 Hz, and 47 Hz for 24 kHz speech (~$0.98\ \mathrm{kbps}$ total).
- **FlowDec (2025, `arXiv:2503.01485`) and Stable Audio Open Oobleck VAE (2024, `arXiv:2407.14358`)**: FlowDec pairs a non-adversarial full-band 48 kHz discrete codec with a few-step conditional flow-matching stochastic postfilter for high perceptual quality without GAN discriminators; Stable Audio Open's Oobleck VAE anchors 44.1 kHz stereo continuous-latent general audio as the continuous counterpart to discrete DAC (Chapters 8 and 15).

<a name="sec-3-2-3"></a>

### 3.2.3 The Single-Codebook Wave: WavTokenizer, BigCodec, and Single-Codec

To eliminate multi-codebook flattening or delay-pattern complexity (Chapter 4), three architectures demonstrated viable **single-codebook ($Q=1$)** speech codecs below $1.1\ \mathrm{kbps}$:

1. **WavTokenizer (2024, `arXiv:2408.16532`)**: Single codebook ($Q=1, V=4{,}096$) with a Vocos-style attention iSTFT decoder compressing 24 kHz general audio to **$40\ \mathrm{Hz}$** ($0.48\ \mathrm{kbps}$) or **$75\ \mathrm{Hz}$** ($0.90\ \mathrm{kbps}$). On LibriTTS `test-clean`, $0.5 / 0.9\ \mathrm{kbps}$ achieves `UTMOS` $4.0186 / 4.2580$ and `PESQ` $2.1142 / 2.4923$ (ground truth `UTMOS` $4.3794$).
2. **BigCodec (Univ. of Tokyo & Microsoft Research, 2024, `arXiv:2409.05377`)**: Non-causal architecture scaling codec capacity to **$159\ \mathrm{M}$** parameters with BiLSTMs. Its 16 kHz single codebook ($Q=1, V=8{,}192$, $80\ \mathrm{Hz}$) operates at **$1.04\ \mathrm{kbps}$**, reaching `PESQ-WB` **$2.68$**, `STOI` **$0.93$**, `SIM` **$0.84$**, and `MUSHRA` **$92.33$** on LibriSpeech `test-clean` (surpassing 6 kbps EnCodec at $70.33$), at the cost of offline compute.
3. **Single-Codec (2024, `arXiv:2406.07422`)**: Disentangles timbre from frame content using BLSTM context and a global reference speaker encoder. At 24 kHz with stride $1{,}024$ (**$23.4375\ \mathrm{Hz}$**) and $V=8{,}192$ ($13\ \mathrm{bit}$), its exact bitrate is **$304.6875\ \mathrm{bps}$** (~$304.7\ \mathrm{bps}$, `E03-11`).

<a name="sec-3-2-4"></a>

### 3.2.4 Lookup-Free Implicit Scalar Quantization (FSQ, LFQ, BSQ) and NeuCodec

Recent single-codebook tokenizers increasingly abandon explicit $V \times D$ lookup tables in favor of **implicit integer-grid quantization**, which is structurally immune to codebook collapse.

#### 1. Parity-Unified Mapping for Finite Scalar Quantization (FSQ, `arXiv:2309.15505`)

To prevent the even-level round-to-even collapse exposed in Figure 15, for any level count $L_j \ge 2$ (odd or even), always **shift by half-width $h_j = (L_j - 1)/2$ before rounding**, then index via lossless mixed-radix bijection:

$$\begin{aligned}
u_j &= h_j \tanh(z_j) \in (-h_j,\, +h_j), \qquad
d_j = \operatorname{clip}\!\left(\operatorname{round}(u_j + h_j),\; 0,\; L_j - 1\right), \\
\hat{z}_j &= \frac{d_j - h_j}{h_j} \in [-1, +1], \qquad
\hat{z}_j^{\mathrm{STE}} = \frac{u_j}{h_j} + \operatorname{sg}\!\left[\hat{z}_j - \frac{u_j}{h_j}\right], \\
I &= \sum_{j=1}^{d_{\mathrm{fsq}}} d_j \prod_{r = j+1}^{d_{\mathrm{fsq}}} L_r, \qquad V_{\mathrm{FSQ}} = \prod_{j=1}^{d_{\mathrm{fsq}}} L_j
\end{aligned} \tag{3-15}$$

**Even/odd sanity check**: For $L_j=4$, $h_j=1.5$, so $u_j + h_j \in (0, 3)$ rounds cleanly onto all four indices $\{0,1,2,3\}$, producing evenly spaced values $\{-1, -\frac{1}{3}, +\frac{1}{3}, +1\}$. In `E03-09`, mixed-radix round-trip error is exact **$0.0$**. Notable deployments include:

- **LFSC (NVIDIA, 2024, `arXiv:2409.12117`) and Stable Codec / TAAE (2024, `arXiv:2411.19842`)**: LFSC operates at $21.5\ \mathrm{Hz}$ ($1.89\ \mathrm{kbps}$) with FSQ and adversarial training, proving that low-frame-rate FSQ accelerates Speech LLM training and inference; Stable Codec uses a 25 Hz pure-Transformer autoencoder with $[6]^6 = 46{,}656$ ($400\ \mathrm{bps}$) or 2-stage residual FSQ $2\times [5]^6$ ($700\ \mathrm{bps}$).
- **NeuCodec (Neuphonic, 2025, `arXiv:2509.09550`)**: Commercially clean Apache-2.0 24 kHz speech codec trained strictly on CC-BY/CC0 corpora (with 42M on-device Distill-NeuCodec), operating at **$50\ \mathrm{Hz}$** with 8D FSQ levels **`[4, 4, 4, 4, 4, 4, 4, 4]`** ($V = 4^8 = \mathbf{65{,}536} = 2^{16}$, $16\ \mathrm{bits/frame}$), yielding an exact bitrate of **$800.0\ \mathrm{bps}$** ($0.80\ \mathrm{kbps}$, `E03-09`). On CMU-Arctic 24 kHz, Distill-NeuCodec reaches `PESQ` $2.12$, `STOI` $0.91$, and `WER` $2.8\%$ (encoder RTF $0.003$).

#### 2. Lookup-Free Quantization (LFQ, `arXiv:2310.05737`) and Entropy Regularization

Setting $L_j = 2$ on every dimension recovers MAGVIT-v2's binary **LFQ**: $\hat{\mathbf{z}} = \operatorname{sign}(\mathbf{z}) \in \{-1, +1\}^d$ ($V=2^d$). With independent bit probabilities $P(b_j=1\mid z_j) = \sigma(2z_j / T_{\mathrm{temp}})$ at temperature $T_{\mathrm{temp}}$, a two-term entropy regularizer balances per-sample sharpness against batch marginal diversity:

$$\mathcal{L}_{\mathrm{ent}} = \underbrace{\mathbb{E}_{\mathbf{z}}\!\left[H\!\left(q(c \mid \mathbf{z})\right)\right]}_{\text{sample certainty}} - \gamma\, \underbrace{H\!\left(\mathbb{E}_{\mathbf{z}}\!\left[q(c \mid \mathbf{z})\right]\right)}_{\text{batch diversity}} \tag{3-16}$$

At $d=6$, `E03-09` confirms that uniform bit usage incurs a strictly lower entropy penalty $\mathcal{L}_{\mathrm{ent}}$ than a collapsed codebook, naturally discouraging dead codes.

#### 3. Binary Spherical Quantization (BSQ, `arXiv:2406.07548`) and Bounded-Error Theorem

Because standard LFQ inputs have unbounded norm, quantization error can diverge. **BSQ** (ICLR 2025) first projects features onto the unit hypersphere $\mathbf{u} = \mathbf{z} / \|\mathbf{z}\|_2 \in \mathbb{S}^{d-1}$, then quantizes onto inscribed hypercube vertices $\hat{\mathbf{u}} = \frac{1}{\sqrt{d}}\operatorname{sign}(\mathbf{u})$.

Since $\|\mathbf{u}\|_2 = \|\hat{\mathbf{u}}\|_2 = 1$ and $u_j\operatorname{sign}(u_j) = |u_j|$, we have $\langle\mathbf{u},\hat{\mathbf{u}}\rangle = \frac{1}{\sqrt{d}}\|\mathbf{u}\|_1$. By the norm inequality $\|\mathbf{u}\|_1 \ge \|\mathbf{u}\|_2 = 1$ (attained only when $\mathbf{u}$ aligns with a coordinate axis), squared quantization error is strictly bounded:

$$\hat{\mathbf{u}} = \frac{1}{\sqrt{d}}\operatorname{sign}\!\left(\frac{\mathbf{z}}{\|\mathbf{z}\|_2}\right), \qquad \|\mathbf{u} - \hat{\mathbf{u}}\|_2^2 = 2 - 2\langle \mathbf{u}, \hat{\mathbf{u}} \rangle = 2 - \frac{2}{\sqrt{d}}\|\mathbf{u}\|_1 \le 2\left(1 - \frac{1}{\sqrt{d}}\right) \tag{3-17}$$

**Degenerate check and verification (`E03-09`)**. At $d=1$ the bound is $0$. At $d=13$ (FocalCodec, $V=8{,}192$), the worst-case theoretical bound is **$1.445300$**, while `E03-09` measures a maximum squared error of only **$0.665195$**. Operating directly on the unit sphere makes BSQ a natural partner for WavLM cosine distillation.

<a name="sec-3-2-5"></a>

### 3.2.5 Listening Comparison (Group A): Increasing RVQ Depth vs. FSQ Grid Density

These six deterministic 16 kHz, 2.56 s synthesized clips are produced by [`generate_ch03_audio.py`](../codes/chapters/ch03/examples/generate_ch03_audio.py) using a **single shared export gain of `0.585951`** (no per-file peak normalization; lower device volume before playback):

| Audio Clip (16 kHz, 2.56 s, shared gain `0.585951`) | RMS (dBFS) | Peak (dBFS) | MR-STFT Loss | Perceptual Cue & Mechanism |
|---|---:|---:|---:|---|
| [`ch03_ref_clean.wav`](../codes/chapters/ch03/audio/ch03_ref_clean.wav) | $-18.293$ | $-6.581$ | $0.0000$ | Clean four-vowel formants with voiceless fricative burst at $t=1.25\ \mathrm{s}$ |
| [`ch03_rvq_q1_50bps.wav`](../codes/chapters/ch03/audio/ch03_rvq_q1_50bps.wav) | $-22.191$ | $-8.980$ | $1.0253$ | 25 Hz RVQ $Q=1$ (50 bps): coarse contour, boxy stepping and dullness |
| [`ch03_rvq_q2_100bps.wav`](../codes/chapters/ch03/audio/ch03_rvq_q2_100bps.wav) | $-21.557$ | $-6.581$ | $0.9138$ | 25 Hz RVQ $Q=2$ (100 bps): clearer formant paths, loss drops $10.9\%$ |
| [`ch03_rvq_q4_200bps.wav`](../codes/chapters/ch03/audio/ch03_rvq_q4_200bps.wav) | $-20.470$ | $-6.264$ | $0.8268$ | 25 Hz RVQ $Q=4$ (200 bps): high-frequency brightness returns, stepping fades |
| [`ch03_fsq_3level.wav`](../codes/chapters/ch03/audio/ch03_fsq_3level.wav) | $-18.121$ | $-1.412$ | $1.0672$ | 25 Hz FSQ $[3]^6$ ($V=729$): coarse 3-level grid yields audible pitch steps |
| [`ch03_fsq_8level.wav`](../codes/chapters/ch03/audio/ch03_fsq_8level.wav) | $-20.344$ | $-4.849$ | $0.7873$ | 25 Hz FSQ $[8]^6$ ($V=262{,}144$): dense grid sounds smooth with lowest loss |

---

<a name="sec-3-3"></a>

## 3.3 Semantic-Acoustic Disentanglement and Unified Speech Tokenizers: Mimi, Qwen-TTS-12Hz, S3Tokenizer, and X-Codec 2.0

Feeding purely acoustic codec tokens directly into an LLM routinely inflates word error rates and causes dropped syllables (*Codec Does Matter*, `arXiv:2408.17175`): minor shifts in reverberation or timbre map the same spoken word to entirely different codes, diluting linguistic capacity. **AudioLM** (`arXiv:2209.03143`) and **SoundStorm** (`arXiv:2305.09636`) pioneered the hierarchical semantic (w2v-BERT) + acoustic (SoundStream) paradigm and parallel non-autoregressive RVQ decoding, paving the way for modern disentangled and pure-Transformer speech tokenizers.

<a name="sec-3-3-1"></a>

### 3.3.1 Serial Distillation Conflict and Mimi's Causal Split-RVQ Deep Dive

**SpeechTokenizer** (`arXiv:2308.16692`) operates at 16 kHz, 50 Hz, with 8-stage RVQ ($V=1024, 4.0\ \mathrm{kbps}$) and pioneered distilling frozen HuBERT features into RVQ-1; **FACodec** (NaturalSpeech 3, `arXiv:2403.03100`) extends disentanglement via factorized VQ and gradient reversal across four orthogonal attributes (content, prosody, timbre, and acoustic detail). While building Moshi, however, Kyutai discovered a **gradient conflict in serial RVQ distillation**: forcing RVQ-1 to shed timbre and pitch for semantic alignment inflates the first residual $\mathbf{r}_1$, noticeably lowering reconstructed `PESQ` and `UTMOS`.

**Mimi** (Kyutai, `arXiv:2410.00037`) established the streaming speech codec benchmark through three coordinated design choices:

#### 1. Strictly Causal Stride Chain and Exact Receptive Field Arithmetic (`E03-10`)

Ingesting $24\ \mathrm{kHz}$ mono audio with zero lookahead, Mimi's encoder runs four causal SEANet downsampling blocks $(4, 5, 6, 8)$ to $25\ \mathrm{Hz}$ ($512$ channels), an 8-layer causal Transformer ($d=512$, 8 heads, 250-frame sliding window strictly equal to $10.0\ \mathrm{s}$ at $25\ \mathrm{Hz}$—avoid dividing 250 by the post-downsample $12.5\ \mathrm{Hz}$ rate!), and a final stride-2 causal convolution down to **$12.5\ \mathrm{Hz}$** ($80\ \mathrm{ms}$/frame). Using kernel widths $k_\ell = 2 s_\ell$, the receptive field recurrence gives:

$$\begin{aligned}
S_{\mathrm{Mimi}} &= 4 \times 5 \times 6 \times 8 \times 2 = \mathbf{1{,}920} \implies f_r = \frac{24{,}000}{1{,}920} = \mathbf{12.5\ \mathrm{Hz}}\ (80\ \mathrm{ms/\text{frame}}), \\
R_1 &= 8,\quad R_2 = 44,\quad R_3 = 264,\quad R_4 = 2{,}064,\quad R_5 = 2{,}064 + 3\cdot 960 = \mathbf{4{,}944\ \text{samples}}
\end{aligned} \tag{3-18}$$

The decoder mirrors the encoder strictly: stride-2 causal transposed convolution $\to$ 8-layer causal Transformer $\to$ reverse $(8, 6, 5, 4)$ SEANet upsampling, restoring 24 kHz waveforms frame by frame without clicks.

#### 2. Parallel Split-RVQ Disentanglement and WavLM Layer-6 Cosine Distillation

At its bottleneck, Mimi projects $\mathbf{z}_t \in \mathbb{R}^{512}$ separately into a $d_q = 256$ **semantic 1-VQ branch** and a parallel **acoustic $(Q-1)$-RVQ branch**. Crucially, the acoustic branch quantizes the original $\mathbf{z}_t$ rather than the semantic residual, and both branches project back to $\mathbb{R}^{512}$ and sum linearly:

$$\begin{aligned}
v_{t,1} &= \arg\min_{k \in \{1,\dots,2048\}} \left\|\mathbf{z}_t \mathbf{W}_{\mathrm{in}}^{\mathrm{sem}} - \mathbf{e}_{1,k}\right\|_2^2, \qquad
\hat{\mathbf{z}}_t^{\mathrm{sem}} = \mathbf{e}_{1, v_{t,1}} \mathbf{W}_{\mathrm{out}}^{\mathrm{sem}}, \\
\mathbf{r}_t^{(1)} &= \mathbf{z}_t \mathbf{W}_{\mathrm{in}}^{\mathrm{ac}}, \qquad
v_{t,q} = \arg\min_{k \in \{1,\dots,2048\}} \left\|\mathbf{r}_t^{(q-1)} - \mathbf{e}_{q,k}\right\|_2^2, \qquad
\mathbf{r}_t^{(q)} = \mathbf{r}_t^{(q-1)} - \mathbf{e}_{q, v_{t,q}}\quad (q = 2,\dots,Q), \\
\hat{\mathbf{z}}_t^{\mathrm{ac}} &= \left(\sum_{q=2}^{Q}\mathbf{e}_{q, v_{t,q}}\right)\mathbf{W}_{\mathrm{out}}^{\mathrm{ac}}, \qquad
\hat{\mathbf{z}}_t = \hat{\mathbf{z}}_t^{\mathrm{sem}} + \hat{\mathbf{z}}_t^{\mathrm{ac}} \in \mathbb{R}^{512}
\end{aligned} \tag{3-19}$$

![Figure 99: Comparison between standard serial RVQ distillation conflict and Mimi's parallel causal Split-RVQ architecture](../figures_en/fig99_concept_split_rvq_mimi.png)

Comparing panels `(a)` and `(b)` of **Figure 99** clarifies the disentanglement mechanism. Only Mimi's single semantic branch receives supervision from frozen **WavLM-Large layer 6**. The 50 Hz teacher states $\mathbf{h}_{\mathrm{WavLM}}^{(6)} \in \mathbb{R}^{4T\times 1024}$ are $4\times$ average-pooled to $12.5\ \mathrm{Hz}$ ($\bar{\mathbf{h}}_t^{(6)}$) and aligned through projection $\mathbf{P} \in \mathbb{R}^{512\times 1024}$ via cosine-distance distillation:

$$\mathcal{L}_{\mathrm{distill}} = \frac{1}{T}\sum_{t=1}^{T}\left(1 - \frac{\left\langle \hat{\mathbf{z}}_t^{\mathrm{sem}}\mathbf{P},\; \bar{\mathbf{h}}_t^{(6)}\right\rangle}{\left\|\hat{\mathbf{z}}_t^{\mathrm{sem}}\mathbf{P}\right\|_2\, \left\|\bar{\mathbf{h}}_t^{(6)}\right\|_2}\right) \tag{3-20}$$

**Verification (`E03-10`)**. On 8D orthogonal semantic/acoustic toy latents, parallel Split-RVQ encode–decode verification reproduces Mimi's exact spatiotemporal parameters and losses: a cumulative stride of $1920$ samples, a $12.5\ \mathrm{Hz}$ frame rate, a $4944$-sample receptive field, a Split-RVQ reconstruction MSE of $0.196548$, and a WavLM cosine distillation loss of $0.208828$. Mimi itself has $80\ \mathrm{ms}$ algorithmic latency; adding Moshi's 1-frame acoustic offset ($\Delta_{\mathrm{ac}}=1$) gives $160\ \mathrm{ms}$ theoretical latency and ~200 ms measured latency (Moshi full-duplex details reside in Chapters 4 and 9).

#### 3. Literature Pitfall: Mimi's Three Truncated Bitrates (0.83 / 1.10 / 2.20 kbps)

Official Mimi weights support up to $Q=32$ codebooks with inference-time truncation. Papers often evaluate different depths, causing silent cross-table apples-to-oranges errors. Substituting $f_r=12.5\ \mathrm{Hz}$ and $V_q=2048$ (11 bits/token) into Eq. (3-11) reveals the three common operating points:

$$\begin{aligned}
R_{\mathrm{Mimi}}(Q=6) &= 12.5 \times 6 \times 11 = \mathbf{825\ \mathrm{bps}}\ (\approx 0.83\ \mathrm{kbps},\ 75\ \mathrm{tok/s}), \\
R_{\mathrm{Mimi}}(Q=8) &= 12.5 \times 8 \times 11 = \mathbf{1{,}100\ \mathrm{bps}}\ (1.10\ \mathrm{kbps},\ 100\ \mathrm{tok/s},\ \text{Moshi default}), \\
R_{\mathrm{Mimi}}(Q=16) &= 12.5 \times 16 \times 11 = \mathbf{2{,}200\ \mathrm{bps}}\ (2.20\ \mathrm{kbps},\ 200\ \mathrm{tok/s},\ \text{Qwen-TTS matched})
\end{aligned} \tag{3-21}$$

![Figure 17: Quality, intelligibility, and token-rate comparison across Mimi's three truncated bitrates and matched-bitrate Qwen-TTS-12Hz](../figures_en/fig17_ch03_mimi_three_bitrates.png)

**Figure 17** makes the gap unmistakable. The exact same Mimi checkpoint scores `PESQ-WB` $1.99$, `UTMOS` $3.43$, and `STOI` $0.89$ at 6 codebooks ($0.83\ \mathrm{kbps}$), rises to $2.26 / 3.50 / 0.90$ at Moshi's default 8 codebooks ($1.10\ \mathrm{kbps}$), and jumps to $2.88 / 3.87 / 0.94$ at 16 codebooks ($2.20\ \mathrm{kbps}$). Only at the matched $2.20\ \mathrm{kbps}$ (200 tok/s) column on the right does Qwen-TTS-12Hz's genuine architectural leap stand out cleanly.

<a name="sec-3-3-2"></a>

### 3.3.2 The Other Four Pillars: Qwen-TTS-12Hz, S3Tokenizer, X-Codec 2.0, and DualCodec

1. **Qwen-TTS-Tokenizer-12Hz (Alibaba, `arXiv:2601.15621`; aligned with Qwen3-Omni `2509.17765`)**: Causal 24 kHz, **$12.5\ \mathrm{Hz}$**, **$Q=16$ RVQ** ($V=2048$, 1 semantic + 15 acoustic, **$2.20\ \mathrm{kbps}$**). In Qwen3-TTS Table 4 on LibriSpeech `test-clean`, it achieves **`PESQ-WB` $3.21$, `PESQ-NB` $3.68$, `STOI` $0.96$, `UTMOS` $4.16$, and `WavLM SIM` $0.95$**, outperforming matched-bitrate Mimi 16-cb ($2.88 / 0.94 / 3.87 / 0.87$) across the board. At inference, the main Talker emits layer-0 semantic codes, a 5-layer MTP head completes the remaining 15 layers, and causal **Code2Wav** decodes from frame 1 (§3.5.2).
2. **S3Tokenizer (CosyVoice 1/2/3, `2407.05407`, `2412.10117`, `2505.17589`)**: Represents the **supervised ASR-bottleneck route**, inserting a discrete bottleneck inside a multilingual **SenseVoice-Large** encoder. Across versions, v1 uses 50/25 Hz VQ ($V=4096$), v2 adopts 8D FSQ (**$3^8 = 6{,}561$**, ~100% utilization) at **$25\ \mathrm{Hz}$** (**$316.9925\ \mathrm{bps}$**, `E03-11`), and v3 (CosyVoice 3) trains multi-task FSQ 6561; because speaker timbre is stripped, a flow-matching detokenizer clones voice at synthesis (Chapter 6). Related ASR-bottleneck tokenizers **GLM-4-Voice** (`2412.02612`) and **Kimi-Audio** (`2504.18425`) insert a single VQ into Whisper at $12.5\ \mathrm{Hz}, V=16{,}384$ (**$175.0\ \mathrm{bps}$**).
3. **X-Codec 2.0 (Llasa, `arXiv:2502.04128`)**: Evolves X-Codec 1.0 (`2408.17175`) by dropping 8-stage RVQ entirely, fusing multilingual **w2v-BERT 2.0** into a single FSQ codebook (**$4^8 = 65{,}536$**, ~99% utilization) at **$50\ \mathrm{Hz}$** (**$0.80\ \mathrm{kbps}$** flat stream) so a plain Llama text LLM can speak with zero architectural changes. On LibriSpeech `test-clean`, it scores `PESQ-WB` $2.43\sim 2.44$, `UTMOS` $4.13$, and HuBERT-L reconstruction `WER` **$2.47\%$**. An independent community extension by Husein Zolkepli (`arXiv:2601.20185`, `Scicom-intl/xcodec2-25TPS-24k`) separately adapts X-Codec 2.0 to **$25\ \mathrm{Hz}$** / **24 kHz**.
4. **DualCodec (Amphion, `arXiv:2505.13000`)**: Native low-frame-rate dual-stream (SSL + waveform) RVQ supporting up to 8 layers at 12.5 Hz ($V_1=16{,}384, V_{2..8}=4{,}096$). At 6 layers ($0.93\ \mathrm{kbps}$), it achieves `PESQ-WB` $2.54$, `UTMOS` $4.11$, and `MUSHRA` **$88.2$**; inside a matched VALL-E backbone on Seed-TTS-Eval, downstream EN/ZH `WER` drops to **$4.40\% / 4.90\%$**, sharply outperforming Mimi ($8.16\% / 10.5\%$).
5. **2025–2026 Pure-Transformer & Unified Tokenizers**: **MOSS-Audio-Tokenizer** (`arXiv:2602.10934`, Apache-2.0) eliminates CNNs with a strictly causal homogeneous Transformer (CAT) across 1.6B (24 kHz), 2B (48 kHz stereo), and 22M Nano scales at **$12.5\ \mathrm{Hz}$** (32-layer factorized RVQ, $0.125\text{–}4.0\ \mathrm{kbps}$), hitting `PESQ-WB` **$3.41$** and `SIM` **$0.95$** at 2.0 kbps (16-cb). **LongCat-Audio-Codec** (`arXiv:2510.15227`, MIT) decouples semantic and acoustic codebooks at $16.67\ \mathrm{Hz}$ with ~100 ms streaming decoding (`UTMOS` $4.12$ on LibriTTS-clean-b). **Higgs Audio v2 Tokenizer** (Boson AI, custom Community License `L16`) unifies speech, music, and SFX at 24 kHz / 25 Hz (8-cb RVQ, $2.0\ \mathrm{kbps}$, `PESQ-WB` $3.11$). Related 12.5 Hz multi-codebook codecs include **XY-Tokenizer** (`arXiv:2506.23325`, $8\times 1024$) and **FireRedTTS-2** (`arXiv:2509.02020`, $16\times 2048$, ~140 ms streaming).

Four specialized branches warrant attention for controllable synthesis and continuous latents: **BiCodec** (Spark-TTS, `2503.01710`) prepends 32 global timbre tokens to 50 Hz semantic tokens; **SemantiCodec** (`2405.00233`) pairs Audio-MAE with diffusion for music and SFX; **MingTok-Audio** (`arXiv:2511.05516`, Apache-2.0 weights, ~1B pure causal CNN-free Transformer VAE) operates on 50 Hz continuous unified latents (Seed-EN `PESQ-WB` $4.04$, `STOI` $0.98$); and **DashengTokenizer** (`2602.23765`) feeds 25 Hz continuous latents to Vocos, bridging to Chapter 15.

Watch out for lexical tone preservation: overly aggressive semantic distillation can flatten $f_0$ pitch contours in tonal languages such as Mandarin and Vietnamese; cross-lingual tonal evaluation is detailed in Chapter 18 §18.1.

<a name="sec-3-3-3"></a>

### 3.3.3 Matched-Protocol Benchmark Matrix and Bitrate-Quality Pareto Frontier

Following our eight-element reporting standard, Table 3-1 groups primary LibriSpeech `test-clean` ($N=2{,}620$, zero-shot reconstruction) numbers by shared evaluation harness; broader downstream codec suites across ASR, understanding, and generation are standardized in **Codec-SUPERB** (`arXiv:2402.13071`) and **DASB** (`arXiv:2406.14294`). Ultra-low-bitrate generative codecs appear separately in §3.4 Table 3-2.

**Table 3-1: LibriSpeech `test-clean` Neural Audio Codec Reconstruction Benchmarks (Signal-Level + Perceptual Proxies)**

| Codec / Tokenizer | Shared-Harness Source | Causal / Latency | $f_s$ / Frame Rate | Codebook $Q \times V$ | Bitrate (kbps) | PESQ-WB $\uparrow$ | STOI $\uparrow$ | UTMOS $\uparrow$ | SIM $\uparrow$ | Notes (MUSHRA / WER) |
|---|---|---|---|---|---:|---:|---:|---:|---:|---|
| **Ground Truth** | X-Codec2 / BigCodec | — | 16 kHz / — | — | — | $4.64$ | $1.00$ | $4.09$ | $1.00$ | MUSHRA $91.84$; WER $1.96\%$ |
| **MOSS-Audio-Tokenizer** | MOSS Table (`2602.10934`) | **Causal** / 80 ms | 24 kHz / 12.5 Hz | $16 \times 1024$ (CAT) | $2.00$ | **$3.41$** | **$0.96$** | — | **$0.95$** | 1.6B pure Transformer; 32-cb hits $3.69$ |
| **Qwen-TTS-12Hz** | Qwen3-TTS Table 4 (`2601.15621`) | **Causal** / 80 ms | 24 kHz / 12.5 Hz | $16 \times 2048$ | $2.20$ | $3.21$ | **$0.96$** | **$4.16$** | **$0.95$** | PESQ-NB $3.68$; TTS 97 ms |
| **Higgs Audio v2 Tokenizer** | MOSS Table (Boson AI) | Non-streaming | 24 kHz / 25.0 Hz | $8 \times 1024$ | $2.00$ | $3.11$ | $0.85$ | — | $0.90$ | Unified speech+music+SFX; community lic. |
| **Mimi (16-cb)** | Qwen3-TTS Table 4 (`2601.15621`) | **Causal** / 80 ms | 24 kHz / 12.5 Hz | $16 \times 2048$ | $2.20$ | $2.88$ | $0.94$ | $3.87$ | $0.87$ | PESQ-NB $3.42$; matched baseline |
| **FireRedTTS-2** (`2509.02020`) | Qwen3-TTS Table 4 (`2601.15621`) | **Causal** | 24 kHz / 12.5 Hz | $16 \times 2048$ | $2.20$ | $2.73$ | $0.94$ | $3.88$ | $0.87$ | PESQ-NB $3.28$ |
| **X-Codec 1.0** | Qwen3-TTS Table 4 (`2601.15621`) | Non-streaming | 16 kHz / 50.0 Hz | $2 \times 1024$ | $1.00$ | $2.68$ | $0.86$ | $4.11$ | $0.84$ | SSL-fused RVQ baseline |
| **SpeechTokenizer** | Qwen3-TTS Table 4 (`2601.15621`) | Non-streaming | 16 kHz / 50.0 Hz | $8 \times 1024$ | $4.00$ | $2.60$ | $0.92$ | $3.90$ | $0.85$ | Serial HuBERT distillation |
| **X-Codec 2.0** | `2601.15621` & `2502.04128` | Non-streaming | 16 kHz / 50.0 Hz | $1 \times 65536$ (FSQ) | $0.80$ | $2.43\sim 2.44$ | $0.92$ | $4.13$ | $0.82$ | HuBERT-L WER **$2.47\%$** |
| **XY-Tokenizer** (`2506.23325`) | Qwen3-TTS Table 4 (`2601.15621`) | Non-streaming | 16/24k / 12.5 Hz | $8 \times 1024$ | $1.00$ | $2.41$ | $0.91$ | $3.98$ | $0.83$ | Low-rate multi-cb reference |
| **DualCodec 12.5 Hz** | DualCodec Table 3 (`2505.13000`) | Non-streaming | 24 kHz / 12.5 Hz | $6$ ($16\mathrm{k}+4\mathrm{k}^5$) | $0.93$ | $2.54$ | $0.92$ | $4.11$ | — | MUSHRA **$88.2$** (75 tok/s) |
| **WavTokenizer 75 Hz** | DualCodec Table 3 (`2505.13000`) | Non-streaming | 24 kHz / 75.0 Hz | $1 \times 4096$ | $0.90$ | $2.05$ | $0.89$ | $3.87$ | — | MUSHRA $81.0$ |
| **Mimi (6-cb)** | DualCodec Table 3 (`2505.13000`) | **Causal** / 80 ms | 24 kHz / 12.5 Hz | $6 \times 2048$ | $0.83$ | $1.99$ | $0.89$ | $3.43$ | — | MUSHRA $72.8$ (75 tok/s) |
| **Mimi (8-cb default)** | Moshi (`2410.00037`) | **Causal** / 80 ms | 24 kHz / 12.5 Hz | $8 \times 2048$ | $1.10$ | $2.26$ | $0.90$ | $3.50$ | $0.70$ | Reconstruction WER $6.91\%$ |
| **BigCodec (159M)** | BigCodec Table I (`2409.05377`) | Non-causal | 16 kHz / 80.0 Hz | $1 \times 8192$ | $1.04$ | $2.68$ | $0.93$ | — | $0.84$ | MUSHRA **$92.33$** |
| **EnCodec-6k (14M)** | BigCodec Table I (`2409.05377`) | **Causal** / 13.3 ms | 24 kHz / 75.0 Hz | $8 \times 1024$ | $6.00$ | $2.72$ | $0.94$ | — | $0.92$ | MUSHRA $70.33$ |
| **DAC-4k / DAC-1k** | BigCodec Table I (`2409.05377`) | Non-streaming | 16 kHz / 50.0 Hz | $8\times 1024$ / $2\times 1024$ | $4.00$ / $1.00$ | $2.59$ / $1.25$ | $0.93$ / $0.70$ | — | $0.91$ / $0.44$ | Illustrates low-bitrate collapse |

![Figure 16: Bitrate-vs-PESQ Pareto frontier on LibriSpeech test-clean comparing causal streaming and offline neural codecs](../figures_en/fig16_ch03_codec_bitrate_pesq_pareto.png)

In **Figure 16**, trace three takeaways. The dashed teal Pareto frontier climbs from `X-Codec 2.0 (0.80 kbps, 2.43)`, `DualCodec 12.5 Hz (0.93 kbps, 2.54)`, and `BigCodec (1.04 kbps, 2.68)` up to causal streaming `Qwen-TTS-12Hz (2.20 kbps, 3.21)`, clearly dominating older $4\sim 6\ \mathrm{kbps}$ codecs.

The dotted blue trajectory tracks the same Mimi checkpoint across 6, 8, and 16 codebooks. Comparing squares (causal streaming) against circles (offline) confirms that recent causal streaming codecs at $2.2\ \mathrm{kbps}$ now surpass earlier high-bitrate offline baselines.

---

<a name="sec-3-4"></a>

## 3.4 Ultra-Low Frame Rates, Variable Frame Rates, and Acoustic BPE Frontiers

While $12.5\ \mathrm{Hz}$ ($80\ \mathrm{ms}$/frame) has become the streaming standard for Mimi, Qwen3-Omni, GLM-4-Voice, and Voxtral Realtime, recent research pushes past the fixed $12.5\ \mathrm{Hz}$ grid along four fronts: ultra-low fixed rates, dynamic variable frame rates (VFR), text/LM alignment, and acoustic BPE compression.

<a name="sec-3-4-1"></a>

### 3.4.1 Physical Latency Floor of Frame-Rate Compression

Reducing frame rate from $f_{r,1}$ to $f_{r,2}$ shrinks downstream self-attention compute quadratically, yet simultaneously raises an immovable physical buffering floor—the encoder must collect one complete frame before emitting its first token:

$$T_{\mathrm{frame}} = \frac{1}{f_r}, \qquad \frac{C_{\mathrm{attn}}(f_{r,1})}{C_{\mathrm{attn}}(f_{r,2})} = \left(\frac{f_{r,1}}{f_{r,2}}\right)^2 \tag{3-22}$$

Checking the five rates in `E03-12`: $50\ \mathrm{Hz}$ requires $20.0\ \mathrm{ms}$, $25\ \mathrm{Hz}$ requires $40.0\ \mathrm{ms}$, $12.5\ \mathrm{Hz}$ requires $80.0\ \mathrm{ms}$, $6.25\ \mathrm{Hz}$ requires **$160.0\ \mathrm{ms}$**, and $5.0\ \mathrm{Hz}$ requires **$200.0\ \mathrm{ms}$**.

Dropping to $6.25\ \mathrm{Hz}$ cuts attention compute another $4\times$, yet spends $160\ \mathrm{ms}$ buffering before audio even enters the neural network—crowding the ~200 ms human conversational turn-taking gap.

<a name="sec-3-4-2"></a>

### 3.4.2 Ultra-Low Fixed Rates and Streaming Designs: FocalCodec, ZipCodec, TaDiCodec, and U-Codec

1. **FocalCodec & FocalCodec-Stream (Mila, 2025, `arXiv:2502.04465`, `2509.16195`)**: Combines focal modulation networks with $d=13$ **BSQ** ($Q=1, V=2^{13}=8{,}192$) distilled from WavLM. Offline 16 kHz variants run at $50 / 25 / 12.5\ \mathrm{Hz}$, reaching $12.5 \times 13 = \mathbf{162.5\ \mathrm{bps}}$ (~$0.16\ \mathrm{kbps}$, `E03-11`). Via multi-stage causal distillation, **FocalCodec-Stream** achieves **$80\ \mathrm{ms}$** theoretical latency and $97.0\%$ speaker similarity at $0.55\sim 0.80\ \mathrm{kbps}$.
2. **ZipCodec (2026, `arXiv:2609.11642`)**: Tackles ultra-low-rate streaming directly by uniting large-scale WavLM distillation, Transformers, scalar spherical quantization, and a latency-aware streaming decoder. At **$6.25\ \mathrm{Hz}$** ($0.80\ \mathrm{kbps}$, **$160\ \mathrm{ms}$** causal latency), it scores `UTMOS` **$3.89$** and `dWER` **$2.83\%$**; despite $842\ \mathrm{M}$ parameters, single-stream inference runs in real time on a consumer CPU.
3. **TaDiCodec (2025, `arXiv:2508.16790`)**: Text-aware diffusion Transformer codec. Using single-stage $d=14$ **BSQ** ($V=16{,}384$) at **$6.25\ \mathrm{Hz}$**, it reconstructs 24 kHz speech at **$87.5\ \mathrm{bps}$** ($0.0875\ \mathrm{kbps}$, `E03-11`), injecting text guidance directly into its diffusion decoder without an SSL teacher (offline).
4. **U-Codec (2025, `arXiv:2510.16718`)**: Combines long-range inter-frame Transformers with factorized residual quantization (FRVQ) to compress fixed frame rates down to **$5.0\ \mathrm{Hz}$** ($200\ \mathrm{ms}$/frame), accelerating downstream autoregressive TTS by roughly $3\times$.

Table 3-2 compiles LibriSpeech `test-clean` ($N=2{,}620$) benchmarks for ultra-low-bitrate generative codecs. Because generative decoders relax sample-accurate phase alignment to preserve naturalness at extreme compression, authors intentionally omit `PESQ/STOI` and report `Whisper-small dWER`, `UTMOS`, and `WavLM SIM`:

**Table 3-2: LibriSpeech `test-clean` Pareto Anchors for Ultra-Low-Bitrate and Streaming Generative Codecs**

| Codec Variant | Streaming / Latency | Rate (Hz) | Quantizer Setup | Bitrate (kbps) | UTMOS $\uparrow$ | dWER (%) $\downarrow$ | SIM (%) $\uparrow$ |
|---|---|---:|---|---:|---:|---:|---:|
| **Ground Truth** | — | — | — | — | $4.07\sim 4.09$ | $0.00$ | $100.0$ |
| **TaDiCodec** (`2508.16790`) | Offline (Diffusion) | **$6.25$** | $1\times 16384$ BSQ | **$0.0875$** | Separate harness | Separate harness | Separate harness |
| **FocalCodec @12.5** (`2502.04465`) | Offline Ultra-Low Anchor | $12.5$ | $1\times 8192$ BSQ | $0.16$ | **$4.22$** | $7.94$ | $93.9$ |
| **FocalCodec-S @50-65k** (`2509.16195`) | **Causal / 80 ms** | $50.0$ | $1\times 65536$ BSQ | $0.80$ | $3.85$ | $3.68$ | **$97.0$** |
| **ZipCodec** (`2609.11642`) | **Causal / 160 ms** | **$6.25$** | Scalar spherical + WavLM | $0.80$ | **$3.89$** | **$2.83$** | Not publicly reported |

<a name="sec-3-4-3"></a>

### 3.4.3 Variable Frame Rate (VFR), Text/LM Alignment, and Acoustic BPE

Fixed temporal grids waste tokens on silence and steady-state vowels. Three non-uniform compression methods break the uniform clock:

1. **Dynamic Variable Frame Rate (VFR)**: **FlexiCodec** (ICLR 2026, `arXiv:2510.00981`) uses ASR-guided dual streams to merge similar adjacent frames dynamically, allowing inference-time control across **$3\sim 12.5\ \mathrm{Hz}$** average rates. **VARSTok** (`2509.04685`) cuts up to $23\%$ of tokens via density-peak clustering and implicit duration coding; **DyCAST** (`2601.23174`) adds soft character alignment for explicit synthesis duration control.
2. **Text Alignment and LM-Objective Alignment (RDPP Quadrilemma)**: Classical codecs trade off Rate, Distortion, and Perception, whereas Speech LLM tokenizers add a fourth axis—**autoregressive predictability (LM perplexity)**—forming the **RDPP quadrilemma**. **TASTE / TASTE-Streaming / TASTE2** (`2504.07053`, `2603.12350`, `2609.08956`) pool prosody-bearing speech onto text-token positions via cross-attention, extending to causal CTC streaming and full-duplex interruption. **LLM-Codec** (`2604.17852`) introduces Future Token Prediction (FTP) and differentiable Gumbel semantic alignment during training, lowering LM perplexity with zero inference overhead.
3. **Acoustic BPE (`2310.14580`, `2407.03892`)**: Iteratively applies byte-pair merging to frequent discrete speech code sequences. Open-source `codec_bpe` flattens multi-stage RVQ streams into Unicode and trains BPE, compressing sequence lengths $2\sim 5\times$ on unmodified vLLM stacks.

Both VFR merging and Acoustic BPE sequence reduction are measured uniformly by compression ratio:

$$\rho_{\mathrm{VFR}} = \frac{T_{\mathrm{fixed}}}{T_{\mathrm{VFR}}}, \qquad \rho_{\mathrm{BPE}} = \frac{L_{\mathrm{raw}}}{L_{\mathrm{merged}}} \tag{3-23}$$

**Hand-worked example (`E03-12`)**. Merging identical adjacent frames in the 20-frame sequence `[0,0,0,0,1,2,2,2,3,4,4,4,4,5,5,0,0,0,6,7]` up to cap $L_{\max}=4$ yields 9 units, giving $\rho_{\mathrm{VFR}} = 20 / 9 = \mathbf{2.2222}$.

In a separate 14-token sequence `[1,2,3,1,2,3,4,1,2,3,5,1,2,3]`, replacing the four occurrences of bigram `(1,2)` with symbol `100` leaves 10 tokens, giving $\rho_{\mathrm{BPE}} = 14 / 10 = \mathbf{1.4}$.

> **Section Failure Boundary**: Fixed $5\sim 6.25\ \mathrm{Hz}$ rates impose a $160\sim 200\ \mathrm{ms}$ physical frame-buffering floor, making them unsuitable on their own for sub-200 ms conversational turn-taking. Multi-frame VFR and Acoustic BPE cannot finalize a merged symbol until its span ends, introducing variable-length lookahead jitter.

---

<a name="sec-3-5"></a>

## 3.5 Neural Vocoders and Streaming Reconstruction: Sliding-Window DiT vs. Causal Conv Code2Wav

Whether upstream stages output Mel spectrograms, single-stream semantic tokens, or 16-layer RVQ codes, the final mile relies on a **neural vocoder or detokenizer** to restore $16\sim 48\ \mathrm{kHz}$ waveforms. This section covers vocoder signal physics, the major streaming architectural fork, and click-free streaming engineering.

<a name="sec-3-5-1"></a>

### 3.5.1 Time-Domain GANs vs. Spectral iSTFT: Checkerboard Aliasing and Snake Activation

- **HiFi-GAN (2020, `arXiv:2010.05646`)**: Transposed-convolution upsampling + multi-receptive-field (MRF) dilated residuals + MPD/MSD discriminators; established the real-time baseline, yet suffers checkerboard aliasing and out-of-domain timbre degradation.
- **BigVGAN / v2 (NVIDIA, 2022/2024, `arXiv:2206.04658`)**: Universal zero-shot time-domain benchmark. Its AMP block executes $2\times$ upsampling $\to$ periodic Snake activation $\to$ Kaiser low-pass anti-aliasing $\to$ downsampling; v2 adds fused CUDA kernels and multi-scale sub-band CQT discriminators up to 44.1 kHz.
- **Vocos (2023, `2306.00814`) and APNet2 (2023, `2311.11545`)**: Drop transposed convolutions completely, predicting log-magnitude and phase at frame rate with ConvNeXt blocks followed by iSTFT—eliminating checkerboard artifacts and running ~10$\times$ faster than HiFi-GAN. **HiFTNet** (`2309.09493`) fuses $f_0$ source-filter excitation with iSTFT as CosyVoice 1/2/3's vocoder backbone.

#### 1. Transposed-Convolution Checkerboard Aliasing and Divisibility Criterion (`E03-13`)

When a unit-weight transposed convolution of stride $S$ and kernel size $K$ upsamples $N_{\mathrm{in}}$ frames, the kernel-overlap multiplicity at output sample $n$ is:

$$m[n] = \sum_{t=0}^{N_{\mathrm{in}}-1} \mathbb{I}\!\left(tS \le n < tS + K\right) \tag{3-24}$$

Whenever $K \bmod S = 0$, interior multiplicity stays constant at $m[n] \equiv K/S$. When $K \bmod S \ne 0$, $m[n]$ oscillates with period $S$, injecting periodic checkerboard artifacts at $f_s / S$ and its harmonics. `E03-13` confirms that $K=5, S=2$ fluctuates over **`[2.0, 3.0]`** internally, whereas $K=4, S=2$ remains flat at **`[2.0, 2.0]`**.

#### 2. BigVGAN Snake Activation and Monotonicity Proof (`E03-13`)

Speech and music are built from periodic harmonics, whereas ReLU lacks periodic inductive bias. BigVGAN uses the learnable-frequency ($\alpha > 0$) Snake activation:

$$f_\alpha(x) = x + \frac{1}{\alpha}\sin^2(\alpha x), \qquad f_\alpha'(x) = 1 + \frac{2\alpha\sin(\alpha x)\cos(\alpha x)}{\alpha} = 1 + \sin(2\alpha x) \ge 0 \tag{3-25}$$

Because $f_\alpha(0) = 0$ and $f_\alpha'(x) \ge 0$ everywhere, Snake is strictly non-decreasing—injecting controllable periodic structure without the sign-flipping gradients of raw $\sin(x)$. As $\alpha \to 0^+$, it smoothly reduces to the identity map $x$. At $\alpha=2.0$, `E03-13` numerically confirms $f_\alpha(0) = 0$ at the origin and a strictly non-negative derivative $f_\alpha'(x) \ge 0$ across the full input grid.

#### 3. Spectral iSTFT Synthesis and Streaming OLA Tail Cache (`E03-14`)

Vocos and HiFTNet predict log-magnitude $\hat{a}[k,\ell]$ and phase $\hat{\phi}[k,\ell]$ to synthesize complex spectra. Because window size exceeds hop ($N_{\mathrm{fft}} > H$), streaming iSTFT must carry a persistent overlap-add tail buffer across chunks:

$$\hat{X}[k,\ell] = \exp\!\left(\hat{a}[k,\ell]\right)\left(\cos\hat{\phi}[k,\ell] + \mathrm{j}\sin\hat{\phi}[k,\ell]\right), \qquad L_{\mathrm{tail}} = N_{\mathrm{fft}} - H \tag{3-26}$$

For $N_{\mathrm{fft}} = 1024$ and $H = 256$, `E03-14` computes an exact tail buffer length of **$768$** samples ($48\ \mathrm{ms}$ at 16 kHz).

<a name="sec-3-5-2"></a>

### 3.5.2 The 2025 Architectural Fork: Sliding-Window DiT / Flow Matching vs. Causal Conv Code2Wav

![Figure 100: Comparison between two-stage sliding-window DiT flow-matching detokenizers and zero-lookahead single-step causal Code2Wav](../figures_en/fig100_concept_code2wav_vs_dit.png)

Comparing the top and bottom pipelines in **Figure 100** reveals the major architectural shift in detokenizers:

1. **Path A: Two-Stage Generative Detokenizer** (single-stream semantic tokens $\to$ sliding-window DiT / OT-CFM / parallel masked decoding $\to$ Mel or full RVQ $\to$ vocoder). **SoundStorm** (`arXiv:2305.09636`) pioneered parallel masked non-autoregressive RVQ completion, while **FlowDec** (`arXiv:2503.01485`) applies a few-step CFM postfilter at 48 kHz. For Speech LLMs, single-stream semantic tokens (S3Tokenizer, GLM-4-Voice, Kimi-Audio, Qwen2.5-Omni) drop speaker timbre and rely on conditional flow matching (Chapter 6) to restore Mel spectra: **CosyVoice 2** (`2412.10117`) pairs chunk-causal OT-CFM (2–3 token lookahead) with HiFTNet for ~**$150\ \mathrm{ms}$** first-packet latency, while **Qwen2.5-Omni** (`2503.20215`) uses a **22-layer sliding-window DiT** (`block_size=24`, span $[b-2, b+1]$) plus ~10 Euler steps and BigVGAN (requiring a **48-token** first window).
2. **Path B: Zero-Lookahead Single-Step Causal Direct Decoding** (multi-codebook semantic + acoustic tokens $\to$ causal Conv / Transformer $\to$ waveform). **Qwen3-Omni** (`2509.17765`) and **Qwen3-TTS** (`2601.15621`) retire sliding-window DiT completely: a $12.5\ \mathrm{Hz}$ MoE Talker emits layer-0 semantic codes, a lightweight 5-layer MTP head (~80M) fills all 16 RVQ layers per frame, and a ~**200M strictly causal convolutional Code2Wav** decodes 24 kHz audio in one pass. Its two-stage upsampling `[8,5,4,3]` ($480\times$) $\times$ `[2,2]` ($4\times$) equals exact **$1{,}920\times$** (matching Mimi's `[2,8,6,5,4]` product), with zero lookahead and zero ODE steps—achieving ~**$97\ \mathrm{ms}$** TTS first-packet latency and **$234\ \mathrm{ms}$** omni cold-start latency (sub-stage breakdown of 234 ms is undisclosed in the report).

<a name="sec-3-5-3"></a>

### 3.5.3 Click-Free Streaming Engineering: Causal Ring Buffers vs. Complementary Hann OLA Crossfade

Running a non-causal vocoder chunk by chunk with zero padding creates harsh phase clicks at every chunk seam. Production engines enforce boundary continuity through two mathematically exact mechanisms.

#### 1. Strictly Causal Conv1D with Per-Layer Ring State Caches (`E03-14`)

For a strictly causal layer $\ell$ of kernel size $K_\ell$ and dilation $d_\ell$, apply left-only zero padding $P_{\mathrm{left},\ell} = (K_\ell - 1)d_\ell$ (zero right padding):

$$\mathbf{y}_t^{(\ell)} = \mathbf{b}_\ell + \sum_{k=0}^{K_\ell - 1} \mathbf{W}_{\ell, k}\,\mathbf{x}_{t - (K_\ell - 1 - k)d_\ell}^{(\ell)}, \qquad C_\ell = (K_\ell - 1)d_\ell \tag{3-27}$$

**Bit-exact equivalence proof**. Each layer keeps a zero-initialized ring cache $\mathbf{B}_\ell$ of length $C_\ell$. When a new chunk $\mathbf{X}_{\mathrm{chunk}}$ arrives, concatenate $\mathbf{U} = [\mathbf{B}_\ell, \mathbf{X}_{\mathrm{chunk}}]$, run valid causal convolution, and update $\mathbf{B}_\ell$ with the last $C_\ell$ frames of $\mathbf{U}$.

Because every output frame reads the exact same $K_\ell$ historical inputs as full-sequence offline inference, streaming and offline outputs agree bit for bit with **exact $0\%$ redundant compute**. On a two-layer dilated causal Conv1D with cache sizes of `[2, 4]` frames fed uneven chunks `[1,3,5,7,11,13]`, `E03-14` measures a maximum absolute error of **$4.44 \times 10^{-16}$**.

#### 2. Complementary Hann OLA Crossfade for Non-Causal Chunks (`E03-15`)

When reusing non-causal checkpoints (such as stock HiFi-GAN or BigVGAN), pad each chunk with an overlap margin $L_{\mathrm{ovl}}$, crop zero-padded edges, and blend consecutive overlaps using a **complementary half-Hann crossfade window**:

$$\begin{aligned}
w_{\mathrm{in}}[n] &= \frac{1}{2}\!\left(1 - \cos\frac{\pi (n + 0.5)}{L_{\mathrm{ovl}}}\right), \qquad
w_{\mathrm{out}}[n] = 1 - w_{\mathrm{in}}[n] \implies w_{\mathrm{out}}[n] + w_{\mathrm{in}}[n] \equiv 1, \\
y_{\mathrm{seam}}[n] &= w_{\mathrm{out}}[n]\, y_{\mathrm{prev}}[n] + w_{\mathrm{in}}[n]\, y_{\mathrm{next}}[n], \qquad
\Omega(\rho) = \frac{\rho}{1 - \rho}
\end{aligned} \tag{3-28}$$

Because $w_{\mathrm{out}}[n] + w_{\mathrm{in}}[n] \equiv 1$ pointwise, in-phase seams suffer zero amplitude ripple while phase jumps blend smoothly under a cosine taper. Writing overlap fraction as $\rho = L_{\mathrm{ovl}} / L_{\mathrm{chunk}}$, advancing by $(1-\rho)L_{\mathrm{chunk}}$ still computes a full $L_{\mathrm{chunk}}$, adding redundant compute overhead $\Omega(\rho) = \frac{\rho}{1-\rho}$ (doubling compute at $\rho = 50\%$).

On four 240 Hz chunks with $0.75\ \mathrm{rad}$ phase shifts (`E03-15`), window-sum error is exact **`0.0`**, while maximum seam jump drops from **`0.3435`** (hard cut) to **`0.0677`** under 128-sample Hann OLA—a **`5.08×`** click reduction.

![Figure 18: Waveform boundary continuity comparison for streaming vocoders and OLA redundant-compute overhead curve](../figures_en/fig18_ch03_vocoder_streaming_ola.png)

In **Figure 18**, compare both panels. Left: at the $20.0\ \mathrm{ms}$ seam, stateless hard cutting (red dotted) creates a sharp vertical cliff, 4 ms Hann OLA (blue dashed) smooths it sharply, and causal ring caching (solid teal) overlaps offline ground truth identically. Right: raising OLA overlap from $0\%$ to $50\%$ drives redundant compute to $100\%$, whereas strict causal caching stays at zero overhead and zero error.

#### 3. Listening Comparison (Group B): Hard-Cut Clicks vs. Complementary Hann OLA

These two 16 kHz, 2.56 s harmonic vowel streams (alternating $2.2\ \mathrm{rad}$ phase offsets every 160 ms chunk) share export gain **`0.861948`** (lower device volume before listening):

| Audio Clip (16 kHz, 2.56 s, shared gain `0.861948`) | RMS (dBFS) | Peak (dBFS) | Max Seam Diff | Click Ratio | Perceptual Impression |
|---|---:|---:|---:|---:|---|
| [`ch03_chunk_hard_click.wav`](../codes/chapters/ch03/audio/ch03_chunk_hard_click.wav) | $-8.279$ | $-1.412$ | **$1.0580$** | **$57.377\times$** | Harsh periodic electronic ticking/popping every 160 ms |
| [`ch03_chunk_ola_smooth.wav`](../codes/chapters/ch03/audio/ch03_chunk_ola_smooth.wav) | $-8.445$ | $-1.412$ | **$0.0555$** | **$3.063\times$** | 16 ms complementary Hann OLA eliminates pops; $19\times$ lower seam jump |

<a name="sec-3-5-4"></a>

### 3.5.4 First-Packet Streaming Latency Decomposition Across Four Flagships

Combining chunk buffering, lookahead, acoustic delay offset, and compute yields total first-packet latency alongside Code2Wav's upsampling product:

$$L_{\mathrm{total}} = \underbrace{\frac{B_{\mathrm{blk}}}{f_r}}_{L_{\mathrm{chunk}}} + \underbrace{\frac{B_{\mathrm{la}}}{f_r}}_{L_{\mathrm{lookahead}}} + \underbrace{\frac{\Delta_{\mathrm{ac}}}{f_r}}_{L_{\mathrm{delay}}} + L_{\mathrm{compute}}, \qquad U_{\mathrm{Code2Wav}} = (8 \times 5 \times 4 \times 3) \times (2 \times 2) = 1{,}920 \tag{3-29}$$

![Figure 19: First-packet latency breakdown comparing causal direct decoding vs. sliding-window DiT, plus NFE and CFG compute amplification](../figures_en/fig19_ch03_causal_vs_dit_latency.png)

Read **Figure 19** alongside the exact accounting in `E03-16`:

- **Qwen3-TTS-12Hz Code2Wav**: $80\ \mathrm{ms}$ single frame + zero lookahead + ~17 ms compute = **`97.0 ms`** (zero ODE steps, constant $1\times$ compute).
- **Mimi + Moshi ($\Delta_{\mathrm{ac}}=1$)**: $80\ \mathrm{ms}$ single frame + $80\ \mathrm{ms}$ acoustic offset = **`160.0 ms`** theoretical algorithmic latency (~200 ms measured).
- **CosyVoice 2 Chunk OT-CFM**: ~**$150\ \mathrm{ms}$** with 2-token lookahead plus compute at $25\ \mathrm{Hz}$ (Figure 19a); 3-token lookahead (`E03-16`) yields $(1+3)\times 40 = \mathbf{160.0\ \mathrm{ms}}$ algorithmic latency.
- **Qwen2.5-Omni Sliding-Window DiT (48-token window)**: At a 50 Hz clock (Figure 19a), buffering requires $960\ \mathrm{ms}$ plus ~80 ms compute (~$1{,}040\ \mathrm{ms}$ total); on a 25 Hz coarse clock (`E03-16`), 48 tokens span **`1920.0 ms`**. Figure 19b further shows that 10 ODE steps with dual-pass CFG amplify vocoder compute roughly $17\times$ over single-step causal convolutions.

---

<a name="sec-3-6"></a>

## 3.6 Failure Boundaries, Codec Selection, and 18 Exercises (E03-01 to E03-18)

<a name="sec-3-6-1"></a>

### 3.6.1 Red Line #4 Out-of-Domain Artifact Probe and Chapter Failure Ledger

Evaluation Red Line #4 requires testing low-bitrate codecs on out-of-domain acoustics (polyphonic music, sharp fricatives, laughter, and lexical tones). Codecs trained exclusively on clean read speech with speech-SSL distillation (such as Mimi, BigCodec, and S3Tokenizer) pack their codebooks into low-frequency formant subspaces, suffering chord collapse on active high-frequency inputs. Define the out-of-domain SNR drop:

$$\Delta \mathrm{SNR}_{\mathrm{OOD}} = \mathrm{SNR}_{\mathrm{speech}} - \mathrm{SNR}_{\mathrm{OOD}} \tag{3-30}$$

In `E03-17`, training a $K=16$ codebook on low-frequency speech features achieves **`3.411 dB`** in-domain SNR, yet plunges to **`0.372 dB`** on high-frequency out-of-domain inputs—a systematic **`3.04 dB`** drop. The ledger below summarizes all six falsifiable failure boundaries in this chapter:

| Mechanism | Valid Regime | One-Sentence Falsifiable Failure Boundary | Engineering Remedy / Alternative |
|---|---|---|---|
| **Naive VQ + STE** | Small vocab, stationary latents | For $V \ge 4096$ under drift without EMA/SimVQ/$\ell_2$-norm, utilization often falls below $25\%$ while STE ignores angular mismatch | Switch to FSQ/BSQ, or enable SimVQ + Rotation Trick + EMA reset |
| **Even-level FSQ** | Any integer $L_j \ge 2$ | Rounding before adding half-width $h_j$ on even $L_j$ lets round-to-even permanently kill half of every dimension's levels | Strictly add $h_j$ before rounding per Eq. (3-15) |
| **Serial RVQ distillation** | Joint semantics & audio quality | Distilling SSL directly into serial RVQ-1 strips timbre from layer 1, inflating residuals and lowering `PESQ/UTMOS` | Use Mimi parallel Split-RVQ or dual-stream fusion (DualCodec / X-Codec 2.0) |
| **Mimi cross-table comparisons** | Matched bitrate & token rate | Comparing Mimi across mismatched truncation depths (6/8/16 layers = $0.83 / 1.10 / 2.20\ \mathrm{kbps}$) creates a spurious $+0.89$ PESQ swing | Lock eight-element protocol and codebook depth $Q$ before comparing |
| **Speech-only codebooks** | Clean read or conversational voice | Speech-distilled codebooks collapse polyphonic music and SFX because high-frequency subspaces go uncovered (`E03-17`) | Choose DAC 44.1k, APCodec 48k, SemantiCodec, or DashengTokenizer for general audio |
| **Non-causal hard chunking** | Offline full-utterance synthesis | Hard-chunking non-causal HiFi-GAN/BigVGAN injects boundary clicks dozens of times louder than interior waveforms | Switch to causal ring caches (Code2Wav / Mimi) or add complementary Hann OLA |

<a name="sec-3-6-2"></a>

### 3.6.2 Engineering Selection Matrix: Recommended Starting Points Across Six Workloads

Balancing latency budgets, acoustic domains, and four-layer license compliance (registry in [`SOURCES.lock.json`](../codes/chapters/ch00/SOURCES.lock.json), detailed audit in Chapter 13), the matrix below maps six production scenarios to strong starting architectures:

| Workload | Recommended Codec / Tokenizer | Recommended Vocoder / Decoder | Rate / Bitrate / Latency | Primary Engineering Rationale |
|---|---|---|---|---|
| **Ultra-low-latency full-duplex voice** | **MOSS-Audio-Tokenizer** / **Mimi (8/16-cb)** / **Qwen-TTS-12Hz** | Built-in causal decoder / **Code2Wav** | 12.5 Hz · 1.1–2.2 kbps · 80–97 ms | Strictly causal ring cache, zero lookahead, click-free first-frame playback (Ch. 4/9) |
| **Zero-shot expressive TTS** | **S3Tokenizer ($3^8$)** / **Qwen-TTS-12Hz** / **LongCat-Audio-Codec** | **CosyVoice 2/3 OT-CFM + HiFTNet** / **Code2Wav** | 12.5–25 Hz · 0.32–2.2 kbps · 97–150 ms | Clean semantics for cloning, or 16-cb MTP / 16.67 Hz skipping large-window ODE (Ch. 6) |
| **Minimal-diff text LLM adaptation** | **NeuCodec (Apache-2.0)** / **X-Codec 2.0 ($4^8$)** | Built-in single-stream decoder / **Vocos** | 25–50 Hz · 0.40–0.80 kbps | Collapse-free single codebook for direct vocab expansion; only NeuCodec is commercially clean (X-Codec 2.0 weights are CC-BY-NC-4.0, research-only) |
| **Ultra-low-bandwidth telecom / archival** | **FocalCodec (BSQ)** / **TaDiCodec** / **ZipCodec** | Causal spherical decoder (ZipCodec) or diffusion | 6.25–12.5 Hz · 0.0875–0.80 kbps | Extreme compression; accepts $\ge 160\ \mathrm{ms}$ frame floor or relaxed phase |
| **Music & general SFX generation** | **DAC (44.1k)** / **Oobleck VAE** / **Higgs v2** / **FlowDec (48k)** | **BigVGAN v2** / **Vocos** / **CFM postfilter** | 25–150 Hz · 2.0–8.0 kbps or continuous | Retains full-band harmonics and polyphonic phase (Ch. 8); watch Higgs/Oobleck license caps |
| **Long audiobooks / offline batch** | **FlexiCodec (VFR)** / **U-Codec (5 Hz)** / **Acoustic BPE** | Offline batch or streaming OLA vocoder | 3–6.25 Hz dynamic or merged | Slashes quadratic long-context compute when sub-100 ms interactivity is unneeded |

<a name="sec-3-6-3"></a>

### 3.6.3 Eighteen Zero-GPU Exercises and Reference Outputs (`E03-01` to `E03-18`)

All 18 deterministic experiments (`seed=202603`, runtime $< 0.3\ \mathrm{s}$) reside in [`vq_rvq_fsq.py`](../codes/chapters/ch03/core/vq_rvq_fsq.py) and [`vocoder_gan_flow.py`](../codes/chapters/ch03/core/vocoder_gan_flow.py), invoked via [`chapter03_experiments.py`](../codes/chapters/ch03/chapter03_experiments.py). Run from the repository root:

```bash
.venv/bin/python -m codes.chapters.ch03.chapter03_experiments
.venv/bin/python -m codes.chapters.ch03.examples.generate_ch03_audio --check
```

The $18$ exercises below are organized into two difficulty tiers spanning objectives, quantization, disentangled tokenizers, and streaming vocoders:

| Study Tier | Exercise IDs | Core Skills | Text Sections |
|---|---|---|---|
| **Core & Foundational Exercises** | [E03-01](#e03-01)–[E03-09](#e03-09) | MR-STFT, GAN hinge & feature matching, VQ-VAE STE, EMA reset, SimVQ, Rotation Trick, $\ell_2$-VQ, RVQ & implicit quantizers | §§3.1–3.2 |
| **★ Advanced & Frontier Exercises** | [E03-10](#e03-10)–[E03-18](#e03-18) | Mimi Split-RVQ & distillation, 3-bitrate trap, ultra-low/VFR/BPE, checkerboard/Snake, causal cache, OLA, latency & OOD probe | §§3.3–3.6 |

<a id="e03-01"></a>

#### E03-01: Multi-Resolution STFT Sensitivity to Phase Shift vs. Envelope Distortion

**Problem**: Synthesize a $2{,}048$-sample, $16\ \mathrm{kHz}$ two-harmonic reference signal $y(t) = 0.6\sin(2\pi\cdot 220 t) + 0.3\sin(2\pi\cdot 880 t)$, alongside a pure phase-shifted version ($+0.8$ and $-1.1\ \mathrm{rad}$ offsets) and an envelope-distorted version (replacing the second harmonic with $0.12\sin(2\pi\cdot 1200 t)$). Using Eqs. (3-1) and (3-2) across $(256, 64, 256)$, $(512, 128, 512)$, and $(1024, 256, 1024)$, compare spectral convergence and total MR-STFT loss across all three cases.

**Reference Answer**: Averaging spectral convergence and log-magnitude $L_1$ across the three STFT scales:

- **Identical signal vs. pure phase shift**: Identical signals yield a total MR-STFT loss of strictly $0.0$. Pure phase shifting introduces only minor finite-window leakage, yielding spectral convergence $0.0021$ and total loss $0.349$ (driven mostly by near-silent log-magnitude bins).
- **Envelope and harmonic distortion**: Shifting the upper harmonic frequency and amplitude raises spectral convergence over $200\times$ to $0.4814$ and lifts total MR-STFT loss to $1.3313$.

**Physical takeaway**: MR-STFT forgives perceptually inaudible global phase offsets while heavily penalizing formant and harmonic envelope errors, avoiding the muffled averaging artifacts of raw time-domain $L_2$.

<a id="e03-02"></a>

#### E03-02: Hand-Verified GAN Hinge Objectives and Normalized Feature Matching

**Problem**: Suppose a discriminator outputs $[1.2, 0.8, 0.5, 1.5]$ on real audio, $[-0.9, -0.4, -1.3, -0.2]$ on a weak generator, and $[0.8, 0.9, 1.1, 0.7]$ on a strong generator. Also consider two intermediate feature maps: Layer 1 real $\begin{bmatrix}1.0 & -2.0\\ 0.5 & 1.5\end{bmatrix}$ vs. fake $\begin{bmatrix}0.9 & -1.8\\ 0.6 & 1.4\end{bmatrix}$, and Layer 2 real $[0.8, 0.2]$ vs. fake $[0.7, 0.3]$. Using Eqs. (3-3) and (3-4), hand-compute discriminator hinge loss, weak/strong codec generator hinge losses, and normalized feature matching loss.

**Reference Answer**: Evaluating each margin clamp $\max(0, \cdot)$ and normalized $L_1$ ratio:

- **Discriminator and generator hinge terms**: Under the weak generator, real margin losses are $[0, 0.2, 0.5, 0]$ (mean $0.175$) and fake margin losses are $[0.1, 0.6, 0, 0.8]$ (mean $0.375$), totaling $0.55$. The codec generator hinge $\mathbb{E}[\max(0, 1 - D(\hat{x}))]$ equals $(1.9 + 1.4 + 2.3 + 1.2)/4 = 1.7$ for the weak generator and drops sharply to $(0.2 + 0.1 + 0 + 0.3)/4 = 0.15$ for the strong generator.
- **Normalized feature matching**: Layer 1 mean absolute error $0.125$ divided by mean real magnitude $1.25$ gives $0.10$; Layer 2 gives $0.10 / 0.50 = 0.20$; averaging across layers gives $0.15$.

**Physical takeaway**: Hinge margins stop saturating gradients beyond $\pm 1$, while normalized feature matching supplies stable multi-layer perceptual targets for the waveform generator.

<a id="e03-03"></a>

#### E03-03: VQ-VAE STE Forward Equivalence and Analytical Commitment Gradient

**Problem**: Given encoder latents $\mathbf{Z}_e = \begin{bmatrix}1.2 & -0.7\\ -0.8 & 0.9\end{bmatrix}$, codebook $\mathbf{E} = \begin{bmatrix}1.0 & -1.0\\ -1.0 & 1.0\\ 0.0 & 0.0\end{bmatrix}$, and commitment weight $\beta_{\mathrm{cmt}} = 0.25$, use Eq. (3-5) to find nearest indices, forward STE discrepancy $\max|\mathbf{Z}_q^{\mathrm{STE}} - \mathbf{Z}_q|$, element-averaged codebook loss, and the analytical commitment gradient w.r.t. $z_{e,0,0}$ checked against central finite differences ($\epsilon = 10^{-6}$).

**Reference Answer**: Computing Euclidean distances and analytical partial derivatives:

- **Indices and forward identity**: Frame $0$ ($[1.2, -0.7]$) sits closest to entry $0$ (squared distance $0.04 + 0.09 = 0.13$) and frame $1$ ($[-0.8, 0.9]$) sits closest to entry $1$ (squared distance $0.04 + 0.01 = 0.05$), yielding indices $[0, 1]$. The STE surrogate $\mathbf{Z}_e + \mathrm{sg}[\mathbf{Z}_q - \mathbf{Z}_e]$ matches $\mathbf{Z}_q$ with forward difference $0.0$.
- **Codebook loss and gradient check**: Averaging squared error over $TD = 4$ elements gives codebook loss $(0.13 + 0.05)/4 = 0.045$. The analytical commitment derivative $\frac{2\beta_{\mathrm{cmt}}}{TD}(z_{e,0,0} - z_{q,0,0}) = \frac{0.5}{4}(0.2) = 0.025$ matches central finite differences within $2.75 \times 10^{-12}$.

**Physical takeaway**: STE restores gradient flow across $\arg\min$ via an identity Jacobian approximation, making the commitment penalty essential to bind encoder latents to their assigned codewords.

<a id="e03-04"></a>

#### E03-04: Codebook Collapse Under Drift and EMA + Dead-Code Reset Recovery

**Problem**: Take a codebook of size $V = 32$ in $D = 4$ dimensions initialized with $28$ entries shifted by $+6.0$ off the zero-mean data manifold ($160$ latent frames, $\sigma = 0.5$). Using Eq. (3-6) and Eq. (3-7), compare codebook utilization and perplexity under naive lookup versus $4$ steps of EMA updates (decay $\gamma = 0.8$, dead-code threshold $1.5$, resampling from active batch latents) and report total resets.

**Reference Answer**: Contrasting collapsed initialization against online EMA recovery:

- **Initial collapse**: All $28$ drifted codewords fail to win a single assignment; only $4/32$ codes fire, producing utilization $0.125$ ($12.5\%$) and perplexity $3.595$.
- **EMA + dead-code recovery**: Over $4$ update steps triggering $33$ cumulative dead-code resets, inactive vectors relocate onto the data manifold, raising utilization to $1.0$ ($100\%$) and perplexity to $29.021$ (out of $32$).

**Failure boundary**: Under pure gradient-descent VQ, unvisited codewords receive identically zero gradient and stay dead forever; EMA combined with dead-code expiration is the standard safeguard for large codebooks.

<a id="e03-05"></a>

#### E03-05: SimVQ Global Coupled Codebook Updates via $\mathbf{C}_{\mathrm{eff}} = \mathbf{C}\mathbf{W}$

**Problem**: Construct an effective codebook $\mathbf{C}_{\mathrm{eff}} = \mathbf{C}\mathbf{W}$ (Eq. (3-8)) from a frozen basis $\mathbf{C} \in \mathbb{R}^{16 \times 4}$ and trainable projection $\mathbf{W} \in \mathbb{R}^{4 \times 4}$ initialized to $\mathbf{I}_4$. Feed a single latent frame that hits only codeword $0$ and apply one gradient step with learning rate $0.5$. Compare how many of the $16$ codewords move under direct VQ versus SimVQ.

**Reference Answer**: Comparing sparse lookup updates against coupled linear reparameterization:

- **Direct VQ update**: Because only row $0$ of $\mathbf{G}_{\mathrm{eff}}$ is non-zero, standard VQ moves just $1$ codeword out of $16$, leaving $15$ frozen.
- **SimVQ coupled update**: Under Eq. (3-8), $\partial\mathcal{L}/\partial\mathbf{W} = \mathbf{C}^\top\mathbf{G}_{\mathrm{eff}}$ writes the error from codeword $0$ into shared matrix $\mathbf{W}$, shifting every effective codeword non-orthogonal to $\mathbf{c}_0$; all $16$ out of $16$ codewords move simultaneously.

**Physical takeaway**: Reparameterizing a frozen basis through one shared linear projection couples gradients across the entire vocabulary, suppressing codebook collapse without heuristic resets.

<a id="e03-06"></a>

#### E03-06: Rotation Trick Orthogonality, Forward Equivalence, and Gradient Rotation

**Problem**: Apply the Rotation Trick (Eq. (3-9) and Eq. (3-10)) to frame $0$ with $\mathbf{z}_e = [2.0, 0.0, 0.0]^\top$, $\mathbf{z}_q = [0.0, 1.5, 0.0]^\top$, and upstream gradient $\mathbf{g} = [1.0, 0.0, 0.0]^\top$ (paired with a second general 3D frame). Verify frame-$0$ norm scaling $\lambda_0$, rotation orthogonality error, forward reconstruction error, and backward gradient $\nabla_{\mathbf{z}_e}\mathcal{L}$.

**Reference Answer**: Applying the two-Householder orthogonal transform from Eq. (3-9) and Eq. (3-10):

- **Scale factor and exact forward match**: Frame $0$ has norm ratio $\lambda_0 = \|\mathbf{z}_q\| / \|\mathbf{z}_e\| = 1.5 / 2.0 = 0.75$. The matrix $\mathbf{R}_0$ rotates $+x$ by $+90^\circ$ onto $+y$, with both orthogonality error $\max|\mathbf{R}_0^\top\mathbf{R}_0 - \mathbf{I}_3|$ and forward reconstruction error at $4.44 \times 10^{-16}$ (machine zero).
- **Rotated backward gradient**: Eq. (3-10) gives $\nabla_{\mathbf{z}_e}\mathcal{L} = \lambda_0\mathbf{R}_0^\top\mathbf{g} = 0.75\cdot[0.0, -1.0, 0.0]^\top = [0.0, -0.75, 0.0]^\top$, rotating and scaling the gradient instead of copying $[1.0, 0.0, 0.0]^\top$ blindly as STE does.

**Physical takeaway**: The Rotation Trick preserves exact forward discrete outputs while injecting quantization angle and norm geometry into backpropagation, improving utilization and reconstruction fidelity.

<a id="e03-07"></a>

#### E03-07: DAC Factorized $\ell_2$-Normalized VQ Spherical Identity and Scale Invariance

**Problem**: Project $24$ frames of $16$-dim latents into an $8$-dim subspace ($\mathbf{W}_{\mathrm{in}} \in \mathbb{R}^{16 \times 8}$) and quantize against $32$ unit-normalized codewords via Eq. (3-13). Verify: (1) maximum numerical error of $\|\hat{\mathbf{u}}_t - \hat{\mathbf{e}}_k\|_2^2 = 2 - 2\langle\hat{\mathbf{u}}_t, \hat{\mathbf{e}}_k\rangle$; (2) whether scaling all input latents by $5\times$ preserves every discrete index identically.

**Reference Answer**: Checking unit-hypersphere geometry and positive homogeneity:

- **(1) Unit-sphere identity**: Because $\|\hat{\mathbf{u}}_t\|_2 = \|\hat{\mathbf{e}}_k\|_2 = 1$, squared Euclidean distance reduces identically to $2 - 2\langle\hat{\mathbf{u}}_t, \hat{\mathbf{e}}_k\rangle$; across all $24 \times 32$ pairs, maximum error is $8.88 \times 10^{-16}$.
- **(2) Exact scale invariance**: Scaling $\mathbf{z}_e \mapsto 5\mathbf{z}_e$ cancels identically during $\ell_2$ normalization, yielding $100\%$ identical discrete indices across all $24$ frames.

**Physical takeaway**: Low-dimensional factorized projection paired with unit-sphere normalization removes magnitude drift between encoder and codebook, underpinning DAC's high codebook utilization.

<a id="e03-08"></a>

#### E03-08: Eight-Stage RVQ SNR Decay, Truncation Equivalence, and Axis Bridging

**Problem**: Quantize $128$ frames of $8$-dim Gaussian latents with an $8$-stage RVQ ($8$ codewords per stage) using Eq. (3-12). Report cumulative SNR ($\mathrm{dB}$) at $Q = 1, 2, 4, 8$, verify that truncated $Q_{\mathrm{drop}} = 4$ inference matches stage $4$ of the full $8$-stage run identically, and swap the time-major index tensor $(128, 8)$ into codebook-major layout.

**Reference Answer**: Tracking residual energy removal across stages:

- **Monotonic SNR growth**: Cumulative SNR rises smoothly across $Q = 1, 2, 4, 8$ from $2.256\ \mathrm{dB}$ to $4.482\ \mathrm{dB}$, $8.975\ \mathrm{dB}$, and $18.116\ \mathrm{dB}$ (roughly $+2.2\text{–}2.3\ \mathrm{dB}$ per added stage).
- **Exact prefix truncation and layout bridge**: Because stage $q$ depends solely on stages $1 \dots q - 1$, $4$-stage truncated MSE agrees with stage $4$ of the full run within $< 10^{-12}$. Transposing time-major $(128, 8)$ to EnCodec/Mimi codebook-major convention yields shape $(8, 128)$.

**Physical takeaway**: Training with quantizer dropout lets one deployed RVQ model dynamically shed higher codebooks under bandwidth constraints without retraining.

<a id="e03-09"></a>

#### E03-09: Implicit Lookup-Free Quantizers — FSQ, LFQ, and BSQ Error Bounds

**Problem**: Verify four lookup-free quantization properties via Eq. (3-15) to Eq. (3-17): (1) implicit vocabulary sizes for S3Tokenizer $[3]^8$, X-Codec 2.0 $[4]^8$, and NeuCodec $[4, 4, 4, 4, 4, 4, 4, 4]$, plus NeuCodec's $50\ \mathrm{Hz}$ bitrate; (2) NeuCodec 8D FSQ mixed-radix round-trip error; (3) BSQ maximum squared error on $64$ frames in $d = 13$ versus Eq. (3-17)'s bound $2(1 - 1/\sqrt{d})$; (4) LFQ ($d = 6, \gamma = 1.0$) entropy loss ordering between spread vs. collapsed inputs.

**Reference Answer**: Evaluating each implicit quantizer analytically and numerically:

- **(1)–(2) FSQ vocabularies, bitrate, and bijection**: Vocabularies equal $3^8 = 6{,}561$ (S3Tokenizer), $4^8 = 65{,}536$ (X-Codec 2.0), and $4^8 = 65{,}536$ (NeuCodec 8D `[4]*8`, carrying $16\ \mathrm{bits/frame} \implies 50 \times 16 = 800.0\ \mathrm{bps}$). Mixed-radix encoding and inversion have $0.0$ round-trip error.
- **(3)–(4) BSQ bound and LFQ entropy penalty**: At $d = 13$, Eq. (3-17)'s upper bound is $2(1 - 1/\sqrt{13}) \approx 1.4453$, strictly above the measured worst-case squared error of $0.665195$. Under LFQ, uniform spread achieves higher marginal entropy than constant collapsed inputs, producing a strictly lower Eq. (3-16) entropy loss.

**Physical takeaway**: Lookup-free scalar and spherical quantizers remove explicit embedding tables entirely, making $65\mathrm{k}$-scale single-codebook vocabularies immune to traditional codebook collapse.

<a id="e03-10"></a>

#### E03-10: Mimi Stride Chain, Parallel Split-RVQ, and WavLM Cosine Distillation

**Problem**: Verify Mimi's $5$-stage causal SEANet downsampling chain `[(8,4,1), (10,5,1), (12,6,1), (16,8,1), (4,2,1)]` at $24\ \mathrm{kHz}$ (stride, frame rate, and receptive field). Then evaluate parallel Split-RVQ (1 semantic VQ + 3 acoustic RVQ stages, $V = 8$ each) on $64 \times 8$ orthogonal semantic/acoustic latents via Eq. (3-18) to Eq. (3-20), reporting total reconstruction MSE and WavLM-L6 cosine distillation loss.

**Reference Answer**: Computing temporal geometry and subspace decoupling losses:

- **Mimi stride and receptive field**: Total downsampling stride equals $4 \times 5 \times 6 \times 8 \times 2 = 1{,}920$ samples, yielding $24{,}000 / 1{,}920 = 12.5\ \mathrm{Hz}$ and a receptive field of $4{,}944$ samples ($206.0\ \mathrm{ms}$).
- **Split-RVQ and distillation loss**: Quantizing semantic dims $0\text{–}3$ and acoustic dims $4\text{–}7$ along parallel projected branches yields a total reconstruction MSE of $0.196548$, while Eq. (3-20)'s mean cosine distillation distance on the semantic branch equals $0.208828$.

**Physical takeaway**: Parallel Split-RVQ prevents semantic distillation gradients from fighting waveform reconstruction inside the same codebook, reconciling linguistic clarity with rich acoustic detail at $12.5\ \mathrm{Hz}$.

<a id="e03-11"></a>

#### E03-11: The Mimi Three-Bitrate Trap and Major Tokenizer Bitrate Arithmetic

**Problem**: Using Eq. (3-11) in decimal units ($1\ \mathrm{kbps} = 1{,}000\ \mathrm{bps}$), compute exact bitrates for eight representative configurations: Mimi ($12.5\ \mathrm{Hz}, V_q = 2{,}048$) at $6$, $8$, and $16$ codebooks; Qwen3-TTS-Tokenizer-12Hz ($12.5\ \mathrm{Hz}, 16 \times 2{,}048$); Single-Codec ($24{,}000/1{,}024\ \mathrm{Hz}, V = 8{,}192$); S3Tokenizer ($25\ \mathrm{Hz}, V = 3^8$); FocalCodec ($12.5\ \mathrm{Hz}, V = 2^{13}$); and TaDiCodec ($6.25\ \mathrm{Hz}, V = 2^{14}$).

**Reference Answer**: Multiplying frame rates by $\sum_q \log_2 V_q$:

- **Mimi tiers and Qwen3-TTS-12Hz**: Each $2{,}048$-entry codebook contributes $11\ \mathrm{bits/frame}$, so Mimi spans $0.825\ \mathrm{kbps}$ ($6$ codebooks), $1.1\ \mathrm{kbps}$ ($8$ codebooks), and $2.2\ \mathrm{kbps}$ ($16$ codebooks); Qwen3-TTS-12Hz ($16$ codebooks at $12.5\ \mathrm{Hz}$) likewise equals $2.2\ \mathrm{kbps}$.
- **Ultra-low single-stream tokenizers**: Single-Codec yields $23.4375 \times 13 = 304.6875\ \mathrm{bps}$; S3Tokenizer yields $25 \times \log_2(6{,}561) \approx 316.9925\ \mathrm{bps}$; FocalCodec yields $12.5 \times 13 = 162.5\ \mathrm{bps}$; TaDiCodec reaches $6.25 \times 14 = 87.5\ \mathrm{bps}$.

**Failure boundary**: Benchmark tables frequently cite Mimi without specifying whether $6$, $8$, or $16$ codebooks were decoded—a $2.67\times$ bitrate spread that invalidates apples-to-apples comparisons if unchecked.

<a id="e03-12"></a>

#### E03-12: Ultra-Low Frame-Rate Latency Floors, VFR Merging, and Acoustic BPE

**Problem**: (1) Compute single-frame latency floors $T_{\mathrm{frame}} = 1/f_r$ ($\mathrm{ms}$, Eq. (3-22)) for $50$, $25$, $12.5$, $6.25$, and $5\ \mathrm{Hz}$. (2) Merge identical adjacent runs (max span $4$) on the $20$-frame sequence `[0,0,0,0, 1, 2,2,2, 3, 4,4,4,4, 5,5, 0,0,0, 6, 7]` to find $\rho_{\mathrm{VFR}}$ (Eq. (3-23)). (3) Merge adjacent pair `(1, 2)` on the $14$-token sequence `[1,2,3, 1,2,3, 4, 1,2,3, 5, 1,2,3]` to find $\rho_{\mathrm{BPE}}$.

**Reference Answer**: Computing physical frame floors and compression ratios:

- **(1) Frame-period latency floors**: Even with zero lookahead and zero compute, buffering one frame takes $20.0\ \mathrm{ms}$ ($50\ \mathrm{Hz}$), $40.0\ \mathrm{ms}$ ($25\ \mathrm{Hz}$), $80.0\ \mathrm{ms}$ ($12.5\ \mathrm{Hz}$), $160.0\ \mathrm{ms}$ ($6.25\ \mathrm{Hz}$), and $200.0\ \mathrm{ms}$ ($5\ \mathrm{Hz}$).
- **(2)–(3) VFR and BPE compression**: Collapsing runs reduces $20$ fixed frames to $9$ VFR units ($\rho_{\mathrm{VFR}} = 20 / 9 \approx 2.2222\times$). Merging the $4$ occurrences of `(1, 2)` shrinks $14$ tokens to $10$ ($\rho_{\mathrm{BPE}} = 14 / 10 = 1.4\times$).

**Physical takeaway**: Pushing frame rates to $5\text{–}6.25\ \mathrm{Hz}$ slashes offline quadratic attention but drives the single-frame floor near the $200\ \mathrm{ms}$ conversational limit, suiting audiobooks over full-duplex chat.

<a id="e03-13"></a>

#### E03-13: Transposed-Conv1D Checkerboard Aliasing and BigVGAN Snake Activation

**Problem**: (1) For $N_{\mathrm{in}} = 8$ and stride $S = 2$, use Eq. (3-24) to compute interior kernel overlap multiplicity (excluding $4$ samples on each end) for non-divisible $K = 5$ vs. divisible $K = 4$. (2) Evaluate BigVGAN's Snake activation $f_\alpha(x) = x + \frac{1}{\alpha}\sin^2(\alpha x)$ (Eq. (3-25)) at $\alpha = 2.0$ over $9$ uniform points on $[-2, 2]$, verifying $f_2(0)$ and strict monotonicity.

**Reference Answer**: Auditing upsampling uniformity and periodic activation derivatives:

- **(1) Checkerboard overlap**: When $K = 5, S = 2$ ($K \bmod S \neq 0$), interior samples alternate between $2$ and $3$ overlapping kernels ($[2.0, 3.0]$), creating periodic spectral replicas at $f_s / S$. Choosing divisible $K = 4, S = 2$ flattens interior overlap strictly to $[2.0, 2.0]$.
- **(2) Snake properties**: At $x = 0$, $f_2(0) = 0.0$. Its derivative $f_\alpha'(x) = 1 + \sin(2\alpha x) \ge 0$ is everywhere non-negative and zero only at isolated points, yielding strictly positive grid differences and periodic inductive bias.

**Physical takeaway**: Neural vocoders enforce $K \bmod S = 0$ (typically $K = 2S$) to prevent structural checkerboard hiss, while Snake activations improve harmonic extrapolation to unseen pitches and instruments.

<a id="e03-14"></a>

#### E03-14: Dilated Causal Conv1D Ring-Buffer Equivalence and Streaming iSTFT Tail

**Problem**: Feed a $(3, 40)$ signal through a $2$-layer strictly causal Conv1D stack: Layer 1 ($K_1 = 3, d_1 = 1$, $4$ out channels) and Layer 2 ($K_2 = 3, d_2 = 2$, $2$ out channels). Using Eq. (3-27), find each layer's ring-buffer length $C_\ell = (K_\ell - 1)d_\ell$ and check maximum absolute error between offline causal execution and uneven chunk streaming `[1, 3, 5, 7, 11, 13]`. Also find Eq. (3-26)'s streaming iSTFT tail for $N_{\mathrm{fft}} = 1{,}024, H = 256$.

**Reference Answer**: Computing persistent state lengths and streaming equivalence:

- **Ring-buffer lengths and exact parity**: Layer 1 caches $(3 - 1) \times 1 = 2$ frames and Layer 2 caches $(3 - 1) \times 2 = 4$ frames. Carrying both ring buffers across arbitrary chunk boundaries matches offline causal output to $4.44 \times 10^{-16}$ (double-precision machine zero).
- **Streaming iSTFT tail**: For $N_{\mathrm{fft}} = 1{,}024$ and hop $H = 256$, Vocos-style streaming iSTFT requires a persistent overlap-add tail of $L_{\mathrm{tail}} = 1{,}024 - 256 = 768$ samples.

**Physical takeaway**: Streaming vocoder deployments must guarantee sample-exact parity with offline causal passes across irregular chunk sizes; omitting any layer cache or iSTFT tail injects periodic boundary clicks.

<a id="e03-15"></a>

#### E03-15: Chunk-Boundary Hard Cut vs. Complementary Hann OLA Crossfade

**Problem**: Generate $4$ chunks of a $16\ \mathrm{kHz}$, $240\ \mathrm{Hz}$ sinusoid (amplitude $0.7$, hop $640$ samples $= 40\ \mathrm{ms}$) with an alternating $0.75\ \mathrm{rad}$ phase offset on odd chunks to mimic non-causal chunk boundary drift. Apply Eq. (3-28)'s $128$-sample ($8\ \mathrm{ms}$) complementary half-Hann OLA crossfade, verify $\max|w_{\mathrm{out}} + w_{\mathrm{in}} - 1|$, and compare maximum seam first-differences and click suppression factor against hard cutting.

**Reference Answer**: Quantifying window unity and seam discontinuity suppression:

- **Unity-sum verification**: Complementary half-Hann weights satisfy $w_{\mathrm{out}}[n] + w_{\mathrm{in}}[n] = 1$ with error strictly $0.0$, guaranteeing zero amplitude ripple on phase-coherent signals.
- **Click suppression**: Hard cutting leaves a sharp $0.3435$ first-difference jump at phase-mismatched seams; $8\ \mathrm{ms}$ complementary Hann OLA lowers peak seam difference to $0.0677$, suppressing boundary clicks by $5.08\times$.

**Physical takeaway**: Whenever chunked vocoders or block diffusion decoders lack strict causality across boundaries, an overlap region with complementary Hann crossfading eliminates audible seam pops cheaply.

<a id="e03-16"></a>

#### E03-16: Streaming Vocoder Upsampling Chains and First-Packet Latency Budgets

**Problem**: Using Eq. (3-29): (1) verify that Code2Wav's upsampling chain $(8, 5, 4, 3)$ plus $(2, 2)$ and Mimi's chain $(2, 8, 6, 5, 4)$ both map $12.5\ \mathrm{Hz}$ to $24\ \mathrm{kHz}$; (2) compute algorithmic or total first-packet latencies for Mimi in Moshi ($12.5\ \mathrm{Hz}, B_{\mathrm{blk}} = 1, B_{\mathrm{la}} = 0, \Delta_{\mathrm{ac}} = 1$), Code2Wav TTS demo ($12.5\ \mathrm{Hz}, B_{\mathrm{blk}} = 1, B_{\mathrm{la}} = 0, L_{\mathrm{compute}} = 17.0\ \mathrm{ms}$), CosyVoice 2 ($25\ \mathrm{Hz}, B_{\mathrm{blk}} = 1, B_{\mathrm{la}} = 3$), and Qwen2.5-Omni sliding-window DiT ($25\ \mathrm{Hz}, B_{\mathrm{blk}} = 24, B_{\mathrm{la}} = 24$).

**Reference Answer**: Multiplying stage factors and summing frame-period budgets:

- **(1) Upsampling parity**: Code2Wav yields $(8 \times 5 \times 4 \times 3) \times (2 \times 2) = 1{,}920$ and Mimi yields $2 \times 8 \times 6 \times 5 \times 4 = 1{,}920$; multiplying $12.5\ \mathrm{Hz}$ by $1{,}920$ recovers $24{,}000\ \mathrm{Hz}$ exactly.
- **(2) Four-system latency comparison**: Mimi in Moshi incurs $(1 + 0 + 1) \times 80 = 160.0\ \mathrm{ms}$ algorithmic latency; strictly causal Code2Wav totals $80.0 + 17.0 = 97.0\ \mathrm{ms}$ end-to-end; CosyVoice 2 ($40\ \mathrm{ms}$ frame) incurs $(1 + 3) \times 40 = 160.0\ \mathrm{ms}$ algorithmic latency; Qwen2.5-Omni sliding-window DiT spans $(24 + 24) \times 40 = 1{,}920.0\ \mathrm{ms}$.

**Physical takeaway**: Replacing block-windowed diffusion DiTs with lightweight strictly causal convolutional vocoders cuts algorithmic buffering by an order of magnitude, unlocking sub-$100\ \mathrm{ms}$ speech onset.

<a id="e03-17"></a>

#### E03-17: Red Line #4 Out-of-Domain Probe — Speech Codebooks on Music and Sibilants

**Problem**: Fit a $16$-code codebook on $8$-dim speech latents concentrated in low-frequency dims $0\text{–}3$ ($\sigma = 1.2$, dims $4\text{–}7$ at $\sigma = 0.1$). Evaluate quantization SNR ($\mathrm{dB}$) on in-domain speech versus out-of-domain music/sibilant inputs activating dims $4\text{–}7$ ($\sigma = 1.5$, dims $0\text{–}3$ at $\sigma = 0.8$), and compute $\Delta\mathrm{SNR}_{\mathrm{OOD}}$ via Eq. (3-30).

**Reference Answer**: Measuring residual distortion inside and outside the training subspace:

- **In-domain vs. OOD SNR**: In-domain speech aligns with the learned subspace and achieves $3.411\ \mathrm{dB}$ SNR, whereas music/sibilant energy in unpopulated dims $4\text{–}7$ collapses SNR down to $0.372\ \mathrm{dB}$.
- **OOD degradation**: Eq. (3-30) quantifies the drop as $\Delta\mathrm{SNR}_{\mathrm{OOD}} = 3.411 - 0.372 = 3.04\ \mathrm{dB}$.

**Failure boundary**: High UTMOS and low dWER on clean speech mask severe spectral collapse on singing, music harmonics, and fricative-rich audio—mandating out-of-domain probes before omni-modal deployment.

<a id="e03-18"></a>

#### E03-18: End-to-End Chapter Capstone — Quantization, Streaming, and Latency Closure

**Problem**: Chain five core subsystems from this chapter into one end-to-end regression check: (1) Mimi-style Split-RVQ reconstruction MSE on $64 \times 8$ orthogonal latents; (2) active code count of $6$-dim FSQ $[4]^6$ ($V = 4{,}096$) across $64$ frames; (3) $2$-layer causal Conv1D ring-buffer streaming error; (4) complementary Hann OLA vs. hard-cut boundary click ratio (peak seam diff divided by interior median diff); (5) $12.5\ \mathrm{Hz}$ Code2Wav first-packet latency.

**Reference Answer**: Summarizing all five end-to-end acceptance gates:

- **Quantization health**: Split-RVQ retains clean subspace separation at MSE $0.196548$, while $6$-dim FSQ activates $63$ unique codes across $64$ frames with zero collapse.
- **Streaming and latency closure**: Two-layer causal ring-buffer streaming matches offline execution to $4.44 \times 10^{-16}$. Complementary Hann OLA compresses boundary click ratio from $7.281$ (hard cut) down to $1.469$, while $12.5\ \mathrm{Hz}$ Code2Wav achieves a $97.0\ \mathrm{ms}$ end-to-end first-packet latency.

**Physical takeaway**: A production omni-modal speech tokenizer and vocoder must clear all five gates together—disentangled quantization, collapse-free utilization, exact causal streaming, click-free stitching, and sub-$100\ \mathrm{ms}$ onset.

---

## Primary References and Further Reading

1. **Quantization & Gradient Stabilization**: van den Oord, A. et al. (2017), *VQ-VAE* (`arXiv:1711.00937`); Esser, P. et al. (2020), *VQGAN* (`arXiv:2012.09841`); Yu, J. et al. (2021), *ViT-VQGAN* (`arXiv:2110.04627`); Mentzer, F. et al. (2023), *FSQ* (`arXiv:2309.15505`); Yu, L. et al. (2023), *LFQ / MAGVIT-v2* (`arXiv:2310.05737`); Zhao, Y. et al. (2024), *BSQ* (`arXiv:2406.07548`); Fifty, C. et al. (2024), *Rotation Trick* (`arXiv:2410.06424`); Zhu, Y. et al. (2024), *SimVQ* (`arXiv:2411.02038`); Shi, F. et al. (2024), *IBQ* (`arXiv:2412.02692`).
2. **Acoustic Codec Lineage**: SoundStream (`arXiv:2107.03312`); EnCodec (`arXiv:2210.13438`); HiFi-Codec (`arXiv:2305.02765`); DAC (`arXiv:2306.06546`); APCodec / APCodec+ (`arXiv:2402.10533`, `2410.22807`); Single-Codec (`arXiv:2406.07422`); Evans, Z. et al. (2024), *Stable Audio Open* (`arXiv:2407.14358`); WavTokenizer (`arXiv:2408.16532`); Xin, D. et al. (2024), *BigCodec* (`arXiv:2409.05377`); Casanova, E. et al. (2024), *LFSC* (`arXiv:2409.12117`); SNAC (`arXiv:2410.14411`); Stable Codec (`arXiv:2411.19842`); Welker, S. et al. (2025), *FlowDec* (`arXiv:2503.01485`); Julian, H. et al. (2025), *Finite Scalar Quantization Enables Redundant and Transmission-Robust Neural Audio Compression at Low Bit-rates (NeuCodec)* (`arXiv:2509.09550`).
3. **Semantic-Acoustic Disentanglement, Unified Tokenizers & Benchmarks**: Borsos, Z. et al. (2022/2023), *AudioLM & SoundStorm* (`arXiv:2209.03143`, `2305.09636`); SpeechTokenizer (`arXiv:2308.16692`); Wu, H. et al. (2024), *Codec-SUPERB* (`arXiv:2402.13071`); Ju, Z. et al. (2024), *NaturalSpeech 3 / FACodec* (`arXiv:2403.03100`); SemantiCodec (`arXiv:2405.00233`); Mousavi, P. et al. (2024), *DASB* (`arXiv:2406.14294`); CosyVoice 1/2/3 & S3Tokenizer (`arXiv:2407.05407`, `2412.10117`, `2505.17589`); Ye, Z. et al. (2024/2025), *X-Codec 1.0 & 2.0* (`arXiv:2408.17175`, `2502.04128`); Zolkepli, H. (2026), *Improving X-Codec-2.0 for Multi-Lingual Speech* (`arXiv:2601.20185`); Moshi & Mimi (`arXiv:2410.00037`); GLM-4-Voice (`arXiv:2412.02612`); Spark-TTS / BiCodec (`arXiv:2503.01710`); Kimi-Audio (`arXiv:2504.18425`); DualCodec (`arXiv:2505.13000`); Gong, Y. et al. (2025), *XY-Tokenizer* (`arXiv:2506.23325`); Xie, K. et al. (2025), *FireRedTTS-2* (`arXiv:2509.02020`); Qwen3-Omni & Qwen3-TTS-12Hz (`arXiv:2509.17765`, `2601.15621`); Zhao, X. et al. (2025), *LongCat-Audio-Codec* (`arXiv:2510.15227`); Yan, C. et al. (2025), *Ming-UniAudio / MingTok-Audio* (`arXiv:2511.05516`); Gong, Y. et al. (2026), *MOSS-Audio-Tokenizer* (`arXiv:2602.10934`); DashengTokenizer (`arXiv:2602.23765`).
4. **Ultra-Low Frame Rate, VFR, and Acoustic BPE**: Acoustic BPE (`arXiv:2310.14580`, `2407.03892`); FocalCodec / Stream / ZipCodec (`arXiv:2502.04465`, `2509.16195`, `2609.11642`); TASTE / Streaming / TASTE2 (`arXiv:2504.07053`, `2603.12350`, `2609.08956`); TaDiCodec (`arXiv:2508.16790`); VARSTok (`arXiv:2509.04685`); FlexiCodec (`arXiv:2510.00981`); U-Codec (`arXiv:2510.16718`); DyCAST (`arXiv:2601.23174`); LLM-Codec (`arXiv:2604.17852`).
5. **Neural Vocoders & Streaming Reconstruction**: HiFi-GAN (`arXiv:2010.05646`); BigVGAN (`arXiv:2206.04658`); Vocos (`arXiv:2306.00814`); HiFTNet (`arXiv:2309.09493`); APNet2 (`arXiv:2311.11545`); Qwen2.5-Omni Sliding-Window DiT (`arXiv:2503.20215`).
