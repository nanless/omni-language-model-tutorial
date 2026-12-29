# Chapter 4 · Modern Continuous Audio Encoder Backbones and Cross-Modal Norm Calibration

🌐 [简体中文](../chapters/04_continuous-audio-encoders-alignment.md) ｜ **English**

> **Estimated Reading Time**: **40–50 minutes** for a full first-principles study; **18 minutes** via the fast-track diff below if you already know text Transformers and Whisper.
>
> **Fast-Track Diff for LLM Engineers**: If you already understand standard LLM backbones, five engineering mechanisms account for the real gap in continuous audio encoders. First, **2D strided-convolution receptive fields and Whisper padding waste** (§4.1) show why a fixed 30-second window wastes `93.33%` of linear compute and `99.56%` of attention pairs on a 2-second voice command. Second, **Conformer and Cache-Aware FastConformer dual ring-buffers** (§4.2) explain why nonzero per-layer right context $C_{\mathrm{right}} > 0$ inflates algorithmic latency linearly with depth, whereas dual ring-buffers preserve exact float64 train-inference equivalence below $10^{-12}$. Third, **Zipformer's multi-scale U-Net, triple reuse of $QK^\top$, `BiasNorm`, and `SwooshR`** (§4.3) demonstrate in a quick mental check why plain RMSNorm inflates quiet noise into vowel-level norms while `BiasNorm` preserves energy magnitude. Fourth, **three generations of AuT dynamic windows** (§4.4) trace the jump from `20M h / 12.5 Hz` to `40M h / 6.25 Hz`, unifying streaming and offline modes in one weight set via $W \in [1\ \mathrm{s}, 8\ \mathrm{s}]$ block-diagonal FlashAttention. Fifth, **five cross-modal adapters and Pre-RMSNorm residual-stream norm calibration** (§4.5) expose the geometry behind residual dominance and cross-modal gradient imbalance.
>
> **Prerequisites and Hands-On Entry**: This chapter builds directly on STFT and Log-Mel representations from [Chapter 2](02_audio-io-physics-classical-features.md) and the clean Branch-A acoustic features preserved after AEC in [Chapter 3](03_front-end-enhancement-aec-kws-vad.md). The core teaching kernel is [`codes/kernels/g08_cache_aware_chunk_attn.py`](../codes/kernels/g08_cache_aware_chunk_attn.py). Pair your reading with [Sim-01 (Receptive Field tab)](../assets/readme/lab/sim01_math_sampling_stft_rope.html?tab=rf&lang=en) and [Sim-02 (Mel and Causal Convolutions)](../assets/readme/lab/sim02_frontend_mel_rf.html?lang=en) to verify stride, lookahead, and frame-rate budgets live. Self-supervised speech representations such as WavLM, BEST-RQ, and OpenBEATs live in [Chapter 5](05_self-supervised-speech-audio-ssl.md); ASR decoding algorithms (CTC, RNN-T, TDT) live in [Chapter 6](06_streaming-asr-core-algorithms.md); omni-modal multi-stream backbones and TMRoPE timelines belong to Vol.2 Ch.12–13.

After passing through the Chapter 3 front-end gate, an audio encoder receives a continuous Log-Mel stream at `100 Hz` (`10 ms` per frame) with `80` or `128` frequency bins. A `10 s` clip produces `1,000` frames, and a `10 min` meeting produces `60,000` frames. Feeding a `100 Hz` sequence directly into a deep self-attention stack or an LLM blows up quadratic attention and KV-cache memory immediately. Neighboring frames inside steady vowels are also highly redundant, which dilutes attention weights.

Modern continuous audio encoders and cross-modal adapters converge around three progressive goals. At the entry stem, strided convolutions compress frame rate while respecting strict causal lookahead limits. In the backbone, architectures balance short consonant transients against long-range context while unifying streaming and offline execution in one set of weights. At the exit, cross-modal adapters compress sequence length and calibrate output norms to match a Pre-RMSNorm LLM residual stream.

### Core Notation Quick Reference

| Symbol | Meaning and Engineering Role | Typical Value / Unit |
|---|---|---|
| $S_L, R_L, P_L, L_{\mathrm{la}}$ | Cumulative stride, receptive field, left padding, and future lookahead after $L$ conv layers | Frames or samples; $L_{\mathrm{la}} \equiv 0$ if strictly causal |
| $R_{\mathrm{wav}}, S_{\mathrm{wav}}, T_{\mathrm{front}}$ | Waveform-equivalent receptive field, total hop in samples, and front-end algorithmic wait floor | Samples / `ms` |
| $C_{\mathrm{chunk}}, C_{\mathrm{left}}, C_{\mathrm{right}}, K_c$ | Streaming main chunk size, left cache frames, per-layer right lookahead, and depthwise conv width | Frames; $C_{\mathrm{right}} = 0$ for strict chunked streaming |
| $\mathbf{A}, \mathbf{b}, \gamma$ | Zipformer shared attention matrix, BiasNorm offset vector, and log-scale scalar | $\mathbf{b} \in \mathbb{R}^{d}$, $\gamma \in \mathbb{R}$ |
| $W, \mathbf{H}_a, \mathbf{Z}_a$ | AuT dynamic block-diagonal window, encoder output, and adapted audio prefix sequence | $W \in [1\ \mathrm{s}, 8\ \mathrm{s}]$, `(B, T_a, d_llm)` |
| $\alpha_t, \beta_{\mathrm{cif}}, \gamma_l$ | CIF frame weight, firing threshold, and zero-initialized cross-attention gate | $\alpha_t \in (0,1)$, $\beta_{\mathrm{cif}}=1.0$ |
| $\sigma_{\mathrm{txt}}, \mathbf{h}^{(l)}$ | Target LLM text-embedding RMS scale and layer-$l$ residual stream vector | $\sigma_{\mathrm{txt}} \approx 0.02\text{--}0.08$ |

---

<a name="sec-4-1"></a>

## 4.1 Convolutional Subsampling Front-Ends and Exact 2D-Stride Receptive-Field Accounting

Compressing speech from `100 Hz` down to `50 Hz`, `25 Hz`, `12.5 Hz`, or `6.25 Hz` cannot be done by naive frame averaging. Averaging eight adjacent frames together smears out voiceless plosives and consonant transitions that last only `20–40 ms`. Instead, modern encoders place two to four strided 1D or 2D convolution layers at the input stem, trading temporal resolution for richer channel depth.

Beneath this familiar entry block lie three accounting errors that repeatedly break production systems. Engineers routinely miscalculate **future lookahead jumps under different padding modes**, undercount **millisecond waveform receptive fields across 2D Mel convolutions**, and underestimate **compute waste inside Whisper's fixed 30-second zero-padded window**.

<a name="sec-4-1-1"></a>

### 4.1.1 Padding Modes, Exact Input Intervals, and the Centered-Padding Lookahead Jump

Kernel size and receptive field alone cannot tell you whether a stem is strictly causal or secretly peeking into the future. Check a single 1D convolution `(k=3, s=2, d=1)` at output step $t = 1$ (nominal input index `2`). Strictly causal mode pads only on the left with $p^{\mathrm{left}} = k - 1 = 2$ zeros, so it reads input indices `[0, 1, 2]` with **`0` frames** of lookahead. Switching accidentally to PyTorch's common centered `padding=1` reads `[1, 2, 3]`, sneaking **`1` frame** into the future.

Define cumulative stride $S_l = \prod_{j=1}^l s_j$ with $S_0 = 1$, receptive field $R_l = R_{l-1} + (k_l - 1)d_l S_{l-1}$ with $R_0 = 1$, and cumulative left padding $P_l = P_{l-1} + p_l^{\mathrm{left}} S_{l-1}$ with $P_0 = 0$. The exact input index interval feeding layer-$L$ output frame $t$ and the **convolutional lookahead** $L_{\mathrm{la}}$ follow immediately:

$$
n(t) \in \left[S_L t - P_L,\; S_L t - P_L + R_L - 1\right], \qquad
L_{\mathrm{la}} = \max\!\left(0,\; R_L - 1 - P_L\right)
\tag{4-1}
$$

> **Symbol Glossary**: Here, $S_L$ and $R_L$ denote cumulative stride and receptive field after $L$ convolutional layers. The term $P_L = \sum_{j=1}^{L} p_j^{\mathrm{left}} S_{j-1}$ projects every layer's left padding onto the layer-0 input grid, and $L_{\mathrm{la}}$ counts future frames accessed beyond the nominal time $S_L t$. Strictly causal stems enforce $p_l^{\mathrm{left}} = (k_l - 1)d_l$ at every layer, giving $P_L = R_L - 1$ and $L_{\mathrm{la}} \equiv 0$. Symmetric centered padding cuts $P_L$ roughly in half to $(R_L - 1)/2$, inflating lookahead to roughly $\lfloor R_L / 2 \rfloor$.
>
> **Quick 3-Layer Lookahead Counterexample**: Take a standard 3-layer `(k=3, s=2, d=1)` stem with $S_3 = 2^3 = 8$ and $R_3 = 1 + 2(1 + 2 + 4) = 15$ frames, evaluated at output step $t = 2$ (nominal input frame `16`). Strictly causal padding sets `(left=2, right=0)` per layer, yielding $P_3 = 14$, input window `[2, 16]`, and **`0` frames (`0 ms`)** of lookahead. Centered padding sets `(left=1, right=1)` per layer, dropping $P_3$ to `7` and shifting the window to `[9, 23]`—silently peeking **`7` frames (`70 ms`)** into the future. Likewise, accidentally enabling centered padding on `Voxtral Realtime`'s 2-layer `(k=3, s=2)` stem pushes lookahead from **`0 ms` to `20 ms`** with zero runtime errors, silently breaking streaming causality.

<details data-pdf-mode="open-compact">
<summary>Derivation: Proof of Eq. (4-1) for Exact Multi-Layer Strided Convolution Intervals</summary>

At the base case $l = 0$, $S_0 = 1$, $R_0 = 1$, and $P_0 = 0$, so the interval $[t, t]$ holds trivially. Assume layer $l-1$ output position $u$ depends on raw input interval $[S_{l-1}u - P_{l-1},\; S_{l-1}u - P_{l-1} + R_{l-1} - 1]$. Layer $l$ at output index $v$ reads layer $l-1$ indices $[u_{\min}, u_{\max}] = [s_l v - p_l^{\mathrm{left}},\; s_l v - p_l^{\mathrm{left}} + (k_l - 1)d_l]$. Substituting both endpoints yields:

$$
\begin{aligned}
n_{\min}^{(l)}(v) &= S_{l-1}\bigl(s_l v - p_l^{\mathrm{left}}\bigr) - P_{l-1} = S_l v - P_l, \\
n_{\max}^{(l)}(v) &= n_{\min}^{(l)}(v) + S_{l-1}(k_l - 1)d_l + R_{l-1} - 1 = S_l v - P_l + R_l - 1
\end{aligned}
$$

Subtracting the nominal aligned index $S_L t$ from the right endpoint gives the future lookahead $L_{\mathrm{la}} = \max(0,\; R_L - 1 - P_L)$.

</details>

<a name="sec-4-1-2"></a>

### 4.1.2 Converting 2D Mel Convolutions to Waveform Receptive Fields and Front-End Ledger

When 2D strided convolutions operate on a Log-Mel tensor `(B, 1, F, T)`, the time receptive field $R_{\mathrm{mel}} = R_L^{(t)}$ and frequency receptive field $R_L^{(f)}$ each obey the 1D recurrence independently. However, converting $R_{\mathrm{mel}}$ back to `16 kHz` waveform samples trips up many newcomers who simply multiply $R_{\mathrm{mel}} \cdot H$ and forget the width of the first STFT window.

The exact staircase geometry is simple: **frame 0 already spans one full STFT window $N_{\mathrm{win}}$, and every additional Mel frame extends the waveform span by only one hop $H$**:

$$
R_{\mathrm{wav}} = N_{\mathrm{win}} + \left(R_{\mathrm{mel}} - 1\right) H, \qquad
S_{\mathrm{wav}} = S_L^{(t)} H, \qquad
T_{\mathrm{front}} = \frac{1000\, S_{\mathrm{wav}}}{f_s} + T_{\mathrm{la,conv}} + T_{\mathrm{la,attn}}
\tag{4-2}
$$

> **Symbol Glossary**: Here, $R_{\mathrm{mel}}$ and $S_L^{(t)}$ are the convolutional stem's receptive field and cumulative stride along the Mel time axis. The STFT parameters $N_{\mathrm{win}}$, $H$, and $f_s$ denote window length, hop size, and sampling rate (typically `400`, `160`, and `16000` at `16 kHz`). The waveform span $R_{\mathrm{wav}}$ and hop $S_{\mathrm{wav}}$ are measured in samples; forgetting the first window undercounts by $N_{\mathrm{win}} - H = 240$ samples (`15 ms`). Finally, $T_{\mathrm{la,conv}}$ and $T_{\mathrm{la,attn}}$ capture extra future waiting from convolutions and attention, yielding the steady-state front-end algorithmic latency floor $T_{\mathrm{front}}$ in `ms`.

| Reference Continuous Front-End (`16 kHz`, $N_{\mathrm{win}}=400, H=160$) | Time Stride $S_L^{(t)}$ | Mel Span $R_{\mathrm{mel}}$ | Waveform Span $R_{\mathrm{wav}}$ | Output Rate / Hop | Causality and Streaming Role |
|---|---:|---:|---:|---|---|
| **Whisper Encoder** (2 centered Conv1D layers) | `2` | `5` frames | `1,040` pts (`65 ms`) | `50.0 Hz` / `20 ms` | Non-streaming, fixed 30 s zero-padded bidirectional |
| **SenseVoice LFR (7/6)** (zero-param stacking) | `6` | `7` frames | `1,360` pts (`85 ms`) | `16.67 Hz` / `60 ms` | Non-streaming, 560-dim direct into SAN-M |
| **FastConformer / Parakeet** (3 DW-Conv2D layers) | `8` | `15` frames | `2,640` pts (`165 ms`) | `12.5 Hz` / `80 ms` | Supports Cache-Aware causal streaming |
| **Qwen3-Omni AuT** (3 `Conv2D(3×3,s=2)` layers) | `8` | `15` frames | `2,640` pts (`165 ms`) | `12.5 Hz` / `80 ms` | Unified dynamic-window streaming and offline |
| **Qwen3.5-Omni AuT** (4 `Conv2D(3×3,s=2)` layers) | `16` | `31` frames | `5,200` pts (`325 ms`) | **`6.25 Hz`** / `160 ms` | Dynamic window, halves long-context step count |
| **Voxtral Realtime** (2 causal Conv layers + `r=4` stack) | `2` → `8` | `5` frames (`11` after stack) | `1,040` pts / `65 ms` (`2,000` pts / `125 ms` after `r=4` exit stack) | `12.5 Hz` / `80 ms` | Strictly causal, `0 ms` conv and window lookahead |

![Figure 10: Cumulative stride, convolutional receptive field, and overlap ratio across five audio front-end stems](../figures_en/fig10_ch02_ssl_stride_rf_compare.png)

*Figure 10 compares cumulative stride $\Delta t$ and receptive field $R$ (left) alongside local overlap ratio $R / \Delta t$ (right). At the same `20 ms` stride, Whisper's STFT window plus 2-layer stem covers `2.6×` more waveform span than a 7-layer raw-waveform CNN, while AuT and `8×` subsampling stems keep a `1.25×–2.1×` local overlap so consonant edges stay intact.*

<a name="sec-4-1-3"></a>

### 4.1.3 Compute Waste Accounting for Whisper's Fixed 30-Second Window

As a foundational open-source speech recognition backbone, **Whisper** (`arXiv:2212.04356`) made a deliberate simplification to make batching trivial: every clip, regardless of duration, is truncated or right-padded with zeros to exactly **`30 s`** (`3,000` Log-Mel frames at `100 Hz`). After two strided convolution layers, every utterance becomes a fixed sequence of $T_{\mathrm{pad}} = 1{,}500$ encoder frames paired with fixed-length absolute positional embeddings inside a bidirectional Transformer.

In everyday voice-assistant traffic, a spoken command such as *"Set the living-room AC to 24 degrees"* averages around **`2 s`** ($T_{\mathrm{eff}} = 100$ active encoder frames). Two lines of arithmetic reveal how much compute a fixed 30-second window throws away:

$$
\rho_{\mathrm{lin}} = 1 - \frac{T_{\mathrm{eff}}}{T_{\mathrm{pad}}} = 1 - \frac{2}{30} = \mathbf{93.33\%}, \qquad
\rho_{\mathrm{attn}} = 1 - \left(\frac{T_{\mathrm{eff}}}{T_{\mathrm{pad}}}\right)^2 = 1 - \frac{1}{225} = \mathbf{99.56\%}
\tag{4-3}
$$

> **Symbol Glossary**: Here, $T_{\mathrm{eff}}$ counts active encoder frames occupied by real speech, and $T_{\mathrm{pad}}$ is the fixed length after padding to 30 seconds. The ratio $\rho_{\mathrm{lin}}$ measures compute wasted on silence padding in $O(T)$ convolutions, projections, and feed-forward layers, while $\rho_{\mathrm{attn}}$ measures wasted pairs in $O(T^2)$ self-attention matrices.

On a short 2-second utterance, `93.33%` of feed-forward work and **`99.56%`** of self-attention pairs burn compute on meaningless zero padding. That overhead inflates time-to-first-token and GPU energy bills while blocking native incremental streaming. The three modern backbones examined next—**Cache-Aware FastConformer**, **Zipformer**, and **AuT Dynamic Windows**—all eliminate fixed 30-second padding through variable-length, low-rate, streaming-native designs.

> **Interactive Verification (`Sim-01` / `Sim-02`)**: Expand **Sim-01** below to inspect sampling, STFT window length, and receptive-field accounting, or open [`Sim-02`](../assets/readme/lab/sim02_frontend_mel_rf.html?lang=en) in a new tab to toggle causal left-padding against centered padding and watch lookahead jump from `0 ms` to `20 ms` or `70 ms`.

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim01_math_sampling_stft_rope.html?embed=1&amp;tab=rf&amp;lang=en" data-sim-title="Sim-01: Sampling, STFT Windowing, and Front-End Receptive Field Kernel Lab">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Interactive Micro-Simulator: Sim-01 Audio Math and Receptive Field Lab — STFT Grid, Conv Span, and RoPE
      <span class="sim-embed-sub">Load on demand · Tune sampling rate, STFT window, stride, and positional encodings to verify Eqs. (4-1)–(4-2) live</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Expand Interactive Simulator</button>
      <a href="../assets/readme/lab/sim01_math_sampling_stft_rope.html?tab=rf&amp;lang=en" target="_blank" rel="noopener">Open in New Window</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

---

<a name="sec-4-2"></a>

## 4.2 Conformer, FastConformer, and G08 Dual Ring-Buffer Equivalence

Standard Transformers excel at modeling multi-second semantic context and resolving homophones through global self-attention, yet they are less sensitive to local formant slopes and short plosive bursts spanning tens of milliseconds. Pure convolutional networks show the opposite strengths: crisp local sensitivity without long-range reach. **Conformer** (Gulati et al., `arXiv:2005.08100`) merges both inside a clean four-stage sandwich, while **FastConformer** (`arXiv:2305.05084`) and **Cache-Aware Conformer** (Noroozi et al., `arXiv:2312.17279`) remove its compute bottleneck and eliminate streaming train-inference drift.

<a name="sec-4-2-1"></a>

### 4.2.1 Conformer Macaron Half-Step FFN Sandwich and the Six-Step ConvMod Tensor Flow

Rather than placing one full feed-forward block after attention, Conformer borrows the Macaron-Net layout. It splits the feed-forward network into two **half-step FFNs** scaled by `0.5`, wrapping multi-head self-attention (MHSA) and a depthwise separable convolution module (`ConvMod`) in between, followed by a final `LayerNorm`:

$$
\begin{aligned}
\tilde{\mathbf{x}}_l &= \mathbf{x}_l + \tfrac{1}{2}\,\mathrm{FFN}_1(\mathbf{x}_l), \\
\mathbf{x}_l' &= \tilde{\mathbf{x}}_l + \mathrm{MHSA}(\tilde{\mathbf{x}}_l), \\
\mathbf{x}_l'' &= \mathbf{x}_l' + \mathrm{ConvMod}(\mathbf{x}_l'), \\
\mathbf{x}_{l+1} &= \mathrm{LayerNorm}\!\left(\mathbf{x}_l'' + \tfrac{1}{2}\,\mathrm{FFN}_2(\mathbf{x}_l'')\right)
\end{aligned}
\tag{4-4}
$$

> **Symbol Glossary**: Here, $\mathbf{x}_l \in \mathbb{R}^{B \times T \times D}$ denotes the input tensor to Conformer block $l$. The sublayers $\mathrm{FFN}_1$ and $\mathrm{FFN}_2$ are independent Pre-LN feed-forward blocks with `SiLU`/Swish activation, each scaled by `1/2` before residual addition. The middle modules $\mathrm{MHSA}$ and $\mathrm{ConvMod}$ provide relative-position global attention and local acoustic convolution.

When adapting Conformer for streaming, **`ConvMod`** is the module most likely to be misimplemented or to leak future frames. Below is its exact **six-step tensor flow** (dropping batch dimension $B$ so input and output shapes read `(T, D)`):

$$
\begin{aligned}
\text{(1)}\;\; \mathbf{u}_1 &= \mathrm{LayerNorm}(\mathbf{x}_l') \in \mathbb{R}^{T \times D}, \\
\text{(2)}\;\; [\mathbf{a};\, \mathbf{b}] &= \mathrm{PWConv1D}_{D \to 2D}(\mathbf{u}_1) \in \mathbb{R}^{T \times 2D}, \\
\text{(3)}\;\; \mathbf{u}_2 &= \mathbf{a} \odot \sigma(\mathbf{b}) \in \mathbb{R}^{T \times D} \quad (\text{GLU}), \\
\text{(4)}\;\; \mathbf{u}_3 &= \mathrm{DWConv1D}_{K_c}(\mathbf{u}_2) \in \mathbb{R}^{T \times D}, \\
\text{(5)}\;\; \mathbf{u}_4 &= \mathrm{SiLU}\!\left(\mathrm{Norm}(\mathbf{u}_3)\right) \in \mathbb{R}^{T \times D}, \\
\text{(6)}\;\; \mathrm{ConvMod}(\mathbf{x}_l') &= \mathrm{Dropout}\!\left(\mathrm{PWConv1D}_{D \to D}(\mathbf{u}_4)\right) \in \mathbb{R}^{T \times D}
\end{aligned}
\tag{4-5}
$$

> **Symbol Glossary**: Step (2) uses a kernel-1 pointwise convolution (`PWConv1D`) to expand channels to `2D` and split them into main branch $\mathbf{a}$ and gate branch $\mathbf{b}$. Step (3) applies a gated linear unit (`GLU`) $\mathbf{a} \odot \sigma(\mathbf{b})$ to suppress silent or noisy channels frame by frame. Step (4) runs a depthwise 1D convolution (`DWConv1D`) of width $K_c$ (`31` in original Conformer, `9` in FastConformer) along time to extract local spectral slopes. Steps (5)–(6) normalize, activate with `SiLU`, and remix channels via a second pointwise convolution.

**Two Mandatory Streaming Fixes**: First, the original Step (4) depthwise convolution uses symmetric centered padding, so $K_c = 31$ looks `15` frames into the future at every layer. Streaming deployments must convert it to **strictly causal left padding** (`K_c - 1` frames of history or zeros on the left, `0` on the right) so convolutional lookahead stays zero. Second, the original Step (5) relies on `BatchNorm` across time steps, which causes severe train-inference mean and variance drift on short streaming chunks or long silences; modern streaming FastConformer replaces it with frame-independent `LayerNorm` or batch-free `GroupNorm`.

<a name="sec-4-2-2"></a>

### 4.2.2 FastConformer and G08 Cache-Aware Dual Ring-Buffer Equivalence

Original Conformer downsamples by only `4×` (`25 Hz`), which still strains self-attention memory on long meetings. **NVIDIA FastConformer** (`arXiv:2305.05084`, the backbone behind Parakeet-TDT `arXiv:2509.14128` and NEST) applies three surgical upgrades. It replaces the stem with **3 depthwise-separable 2D convolutions (`8×` subsampling)** to compress `100 Hz` Mel features directly to `12.5 Hz` (`80 ms` per frame), halving sequence length and cutting attention pairs by `4×`. It narrows stem channels to `256` and shrinks `ConvMod` width from `31` to `9` to trim edge memory bandwidth. Finally, it adopts **Cache-Aware Streaming** (`arXiv:2312.17279`) to eliminate the latency blow-up and redundant recomputation of sliding-window ASR.

To see how cache-aware streaming works, start with the exact banded attention mask. Partition a length-$T$ encoder sequence into contiguous main chunks of width $C_{\mathrm{chunk}}$. Query frame $i \in \{0, \dots, T-1\}$ belongs to chunk $b = \lfloor i / C_{\mathrm{chunk}} \rfloor$ and may attend only to key/value indices $j$ inside:

$$
\mathcal{V}(i) = \left\{ j \;\middle|\; \max(0,\; b C_{\mathrm{chunk}} - C_{\mathrm{left}}) \;\le\; j \;<\; \min\!\left(T,\; (b + 1) C_{\mathrm{chunk}} + C_{\mathrm{right}}\right) \right\}, \qquad
b = \left\lfloor \frac{i}{C_{\mathrm{chunk}}} \right\rfloor
\tag{4-6}
$$

> **Symbol Glossary**: Here, $C_{\mathrm{chunk}}$ is the current streaming chunk width (bidirectional attention is allowed inside the chunk to preserve local syllable disambiguation), $C_{\mathrm{left}}$ is the cached left-context length in frames, and $C_{\mathrm{right}}$ is the extra right lookahead allowed beyond the chunk boundary. During training, this banded mask runs over the full utterance in one parallel pass, keeping GPU utilization high.

Now verify the **multi-layer lookahead inflation law**, which often surprises engineers building streaming models. If you permit even a small nonzero right lookahead ($C_{\mathrm{right}} > 0$) inside each attention layer, future dependencies snowball down the stack like dominoes. Computing the current chunk at layer $N_{\mathrm{lyr}}$ requires layer $N_{\mathrm{lyr}}-1$ up to $C_{\mathrm{right}}$ frames ahead, which in turn requires layer $N_{\mathrm{lyr}}-2$ up to $2 C_{\mathrm{right}}$ frames ahead. The total algorithmic waiting floor across $N_{\mathrm{lyr}}$ layers therefore grows linearly with depth:

$$
T_{\mathrm{algo}} = \left(C_{\mathrm{chunk}} + N_{\mathrm{lyr}}\, C_{\mathrm{right}}\right)\Delta t
\tag{4-7}
$$

> **Symbol Glossary and Quick Mental Check**: Here, $\Delta t$ is the encoder frame stride (`80 ms` at `12.5 Hz`) and $N_{\mathrm{lyr}}$ is the number of encoder layers (typically `18`). Suppose you pick a `320 ms` chunk ($C_{\mathrm{chunk}} = 4$) and allow a seemingly modest $C_{\mathrm{right}} = 2$ frames of right lookahead per layer. Plugging into Eq. `(4-7)` inflates total algorithmic latency to $(4 + 18 \times 2) \times 80 = \mathbf{3{,}200\ ms}$ (`3.2 s`), destroying real-time interaction. Setting inter-chunk right lookahead to **$C_{\mathrm{right}} = 0$** (keeping bidirectional attention strictly inside chunk $C_{\mathrm{chunk}}$) kills the $N_{\mathrm{lyr}} C_{\mathrm{right}}$ term completely, locking latency at $C_{\mathrm{chunk}} \Delta t = \mathbf{320\ ms}$ whether the encoder has `18` or `32` layers.

To step chunk by chunk at inference time without recomputing history, Cache-Aware FastConformer maintains two fixed-capacity **FIFO ring-buffers** per layer, named `cache_last_channel` and `cache_last_time` in NVIDIA NeMo (illustrated in original paper figure `PF-94` below):

1. **Attention KV Ring-Buffer (`cache_last_channel`, capacity $C_{\mathrm{left}}$ frames)**: Stores the most recent $C_{\mathrm{left}}$ computed historical keys/values (or Pre-LN hidden states). When a new chunk arrives, only the $C_{\mathrm{chunk}}$ queries in the current chunk attend to `[history cache || current chunk]`. After the pass, **strictly only the current main chunk `[start, end)` is committed** into the ring-buffer; any temporary $C_{\mathrm{right}} > 0$ lookahead frames are never committed so they cannot contaminate future state.
2. **Causal Depthwise-Conv Ring-Buffer (`cache_last_time`, capacity $K_c - 1$ frames)**: Initialized to zeros, it holds the last $K_c - 1$ inputs fed to causal `DWConv1D`. Prepending it to the incoming chunk produces exact boundary-free causal convolution before pushing the new chunk's trailing $K_c - 1$ frames into the queue.

![Figure 4-PF-94: Original Cache-Aware Conformer dual ring-buffer diagram showing self-attention and causal convolution caches across chunks](../figures/papers/tier1/PF-94.png)

*Figure 4-PF-94 (adapted from Noroozi et al., `arXiv:2312.17279`, Fig. 3; `CC BY 4.0`). Orange blocks represent fixed-capacity caches carried across chunks, while black blocks are newly computed activations. In self-attention (bottom), orange cached frames concatenate with the current chunk as Keys and Values while only the current chunk acts as Queries. In causal depthwise convolution (top), the orange conv cache prepends to the current chunk, matching full-utterance offline features exactly.*

Running `run_demo()` in our deterministic pure-NumPy kernel [`codes/kernels/g08_cache_aware_chunk_attn.py`](../codes/kernels/g08_cache_aware_chunk_attn.py) on a non-divisible sequence length $T = 29$ (testing tail-chunk handling) with $d_{\mathrm{model}} = 16$, $H = 4$, $C_{\mathrm{chunk}} = 4$, $C_{\mathrm{left}} = 8$, and $K_c = 5$ compares full-sequence banded offline execution against chunk-by-chunk dual ring-buffer streaming:

| `G08` Verification Case ($T=29, C_{\mathrm{chunk}}=4, C_{\mathrm{left}}=8, K_c=5$) | Nonzero Mask Density | KV / Conv Cache Capacity | Peak KV Window per Step | Offline vs. Streaming Max Abs Diff |
|---|---:|---|---:|---:|
| Zero-lookahead strict chunk streaming ($C_{\mathrm{right}} = 0$) | `35.32%` | `8` frames / `4` frames | `12` frames | **$< 10^{-12}$** (float64 `7 ulp`) |
| Local-lookahead chunk streaming ($C_{\mathrm{right}} = 2$) | — | `8` frames / `4` frames | `14` frames | **$< 10^{-12}$** (float64 `6 ulp`) |

This float64 machine-precision equivalence eliminates a classic streaming headache. Instead of running overlapping sliding windows that discard edge frames, burn `2×–3×` redundant compute, and suffer boundary drift, engineers train once with a banded mask and deploy with zero-redundancy ring-buffers at exact numerical parity.

---

<a name="sec-4-3"></a>

## 4.3 Zipformer Multi-Scale U-Net, Triple Reuse of $QK^\top$, BiasNorm, and SwooshR

FastConformer cuts compute dramatically by locking the whole network at `12.5 Hz`, yet running every layer at one uniform frame rate still forces a compromise. Shallow layers need finer temporal resolution (`50 Hz` or `25 Hz`) to pin down crisp consonant onsets and alignment boundaries, whereas deeper semantic layers operate comfortably at `12.5 Hz` or `6.25 Hz`. **Zipformer** (Yao et al., ICLR 2024), the flagship encoder of the next-generation Kaldi (`icefall`) ecosystem, redesigns topology, attention reuse, normalization geometry, activation, and optimization together to push the accuracy-speed Pareto frontier forward.

![Figure 4-SVG-1: Comparison of uniform-rate Conformer/FastConformer against Zipformer's six-stack multi-scale U-Net and internal operators](../figures_en/svg/svg_v3_v1_03_conformer_zipformer.svg)

*Figure 4-SVG-1 contrasts a uniform-rate Conformer/FastConformer stack (left) with Zipformer's six-stack U-Net pyramid (right). Zipformer concentrates its widest channels and deepest blocks in the bottom `12.5 Hz` and `6.25 Hz` stacks while combining triple $QK^\top$ reuse, `BiasNorm`, and `SwooshR` for fast convergence and strong accuracy.*

<a name="sec-4-3-1"></a>

### 4.3.1 Six-Stack Multi-Scale U-Net Pyramid `[1, 2, 4, 8, 4, 2]`

Zipformer starts with a lightweight `Conv2d` stem that subsamples `100 Hz` Mel frames by `2×` to **`50 Hz`**. Instead of running a dozen flat layers at that single rate, it splits the encoder into **six sequential stacks** whose temporary downsampling factors relative to `50 Hz` follow the symmetric U-Net profile **`[1, 2, 4, 8, 4, 2]`**, tracing an exact physical frame-rate trajectory:

$$
100\ \mathrm{Hz} \xrightarrow{\text{Stem } 2\times}
\underbrace{50\ \mathrm{Hz}}_{\text{Stack 1 } (1\times)} \longrightarrow
\underbrace{25\ \mathrm{Hz}}_{\text{Stack 2 } (2\times)} \longrightarrow
\underbrace{12.5\ \mathrm{Hz}}_{\text{Stack 3 } (4\times)} \longrightarrow
\underbrace{6.25\ \mathrm{Hz}}_{\text{Stack 4 } (8\times)} \longrightarrow
\underbrace{12.5\ \mathrm{Hz}}_{\text{Stack 5 } (4\times)} \longrightarrow
\underbrace{25\ \mathrm{Hz}}_{\text{Stack 6 } (2\times)}
$$

> **Symbol Glossary**: Here, `Stem 2×` denotes the entry 2D convolutional stem compressing `100 Hz` Mel features to `50 Hz`. Parenthetical factors `1×` through `8×` indicate each stack's temporary downsampling ratio relative to the `50 Hz` baseline, forming the symmetric pyramid `[1, 2, 4, 8, 4, 2]`.

At each downsampling step, Zipformer uses a `Downsample` module with learnable soft attention weights to pool adjacent frames without losing fine cues. On the upward leg, it applies parameter-free `SimpleUpsample` frame repetition fused with cross-scale **Bypass** skip connections from matching high-resolution stacks, outputting a uniform `25 Hz` (`40 ms`) sequence for CTC or RNN-T decoding. Crucially, Zipformer puts its widest hidden dimension (such as `512`) and deepest block count into the `12.5 Hz` and `6.25 Hz` middle stacks. At `6.25 Hz`, sequence length is `1/8` of `50 Hz`, cutting attention pairs by **`64×`** and buying far higher model capacity and receptive reach per FLOP.

<a name="sec-4-3-2"></a>

### 4.3.2 Computing $QK^\top$ Once and Reusing It Three Times: NLA, SA-1, and SA-2

Inside a standard Conformer block, forming the attention weight matrix $\mathbf{A} = \operatorname{Softmax}(QK^\top / \sqrt{d_k} + \mathbf{P}_{\mathrm{rel}})$ dominates memory bandwidth on long audio. Zipformer observes that frame-to-frame similarity changes only slightly before and after local convolutional refinements within the same block. Each Zipformer block therefore computes the attention matrix $\mathbf{A}$ **once** and reuses it **three times**:

$$
\begin{aligned}
\mathbf{A} &= \operatorname{Softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^\top + \mathbf{P}_{\mathrm{rel}}}{\sqrt{d_k}}\right), \\
\text{(1) NLA:}\;\; \mathbf{y}_{\mathrm{nla}} &= \mathbf{W}_o^{\mathrm{nla}}\Bigl(\mathbf{g}_1 \odot \bigl(\mathbf{A}\,(\mathbf{g}_2 \odot \mathbf{V}_{\mathrm{nla}})\bigr)\Bigr), \\
\text{(2) SA-1:}\;\; \mathbf{y}_{\mathrm{sa1}} &= \mathrm{MHSA}_{\mathrm{apply}}(\mathbf{A},\, \mathbf{V}_1), \\
\text{(3) SA-2:}\;\; \mathbf{y}_{\mathrm{sa2}} &= \mathrm{MHSA}_{\mathrm{apply}}(\mathbf{A},\, \mathbf{V}_2)
\end{aligned}
\tag{4-8}
$$

> **Symbol Glossary**: Here, $\mathbf{A} \in \mathbb{R}^{H \times T \times T}$ is the multi-head attention weight matrix (including relative positional bias $\mathbf{P}_{\mathrm{rel}}$) computed once per block. Tensors $\mathbf{g}_1$ and $\mathbf{g}_2$ are gating projections from the hidden state, and $\mathbf{V}_{\mathrm{nla}}, \mathbf{V}_1, \mathbf{V}_2$ are three separate value projections. The block executes in sequence: half-step FFN → compute $\mathbf{A}$ once → NLA → SA-1 → ConvMod-1 → half-step FFN → ConvMod-2 → half-step FFN → SA-2 → BiasNorm.

The first consumer, **Non-Linear Attention (NLA)**, is particularly clever. It gates value vectors by $\mathbf{g}_2$ before multiplying by $\mathbf{A}$, then gates the aggregated result by $\mathbf{g}_1$, injecting second-order cross-frame nonlinearity without computing another $QK^\top$. After two local convolution modules refine the hidden state, **SA-2** reuses the very same $\mathbf{A}$ at the end of the block for a second global value aggregation. One $O(T^2)$ scoring pass pays for three global mixing operations, slashing attention memory traffic on long recordings.

<a name="sec-4-3-3"></a>

### 4.3.3 BiasNorm and a Quick Mental Check: Why Standard RMSNorm Destroys Speech Energy Priors

In text LLMs, each token represents an abstract symbol whose vector norm carries no physical loudness meaning, so projecting every vector onto a unit hypersphere via `LayerNorm` or `RMSNorm` (Zhang & Sennrich, NeurIPS 2019) works smoothly. In speech encoders, however, flattening vector norms creates a hidden trap: **a near-zero silence noise frame gets divided by its tiny RMS under standard RMSNorm and blown up to the exact same norm as a loud, stressed vowel.**

Zipformer fixes this geometry cleanly with **`BiasNorm`**. It subtracts a learnable per-channel offset $\mathbf{b}$ inside the denominator's RMS while leaving the numerator $\mathbf{x}$ unshifted, then applies a learnable scalar log-gain $e^{\gamma}$:

$$
\operatorname{BiasNorm}(\mathbf{x}) = \frac{\mathbf{x}}{\operatorname{RMS}(\mathbf{x} - \mathbf{b})}\, e^{\gamma}, \qquad
\operatorname{RMS}(\mathbf{u}) = \sqrt{\frac{1}{D}\sum_{j=1}^{D} u_j^2 + \varepsilon}
\tag{4-9}
$$

> **Symbol Glossary**: Here, $\mathbf{x} \in \mathbb{R}^{D}$ is the current frame vector, $\mathbf{b} \in \mathbb{R}^{D}$ is a learnable denominator anchor preventing collapse as $\mathbf{x} \to \mathbf{0}$, $\gamma \in \mathbb{R}$ is a learnable log-scale gain, and $\varepsilon > 0$ ensures numerical stability. Setting $\mathbf{b} = \mathbf{0}$ recovers standard `RMSNorm` with scalar gain.
>
> **Quick Energy-Preservation Check**: Set a 2D anchor $\mathbf{b} = [-2, -2]$ with $\gamma = 0$ ($e^{\gamma} = 1$), ignore tiny $\varepsilon$, and compare `RMSNorm` against `BiasNorm` across three loudness levels:
>
> - **Quiet background noise** $\mathbf{x} = [0.002, 0.002]$: `RMSNorm` divides by `0.002` and explodes the noise to **`[1.00, 1.00]`**, whereas `BiasNorm` divides by $\operatorname{RMS}([2.002, 2.002]) \approx 2$ to yield **`[0.001, 0.001]`**, keeping silence near zero.
> - **Normal speech frame** $\mathbf{x} = [2, 2]$: $\mathbf{x} - \mathbf{b} = [4, 4]$ gives denominator `4`, so `BiasNorm` outputs **`[0.50, 0.50]`**.
> - **Loud stressed vowel** $\mathbf{x} = [6, 6]$: $\mathbf{x} - \mathbf{b} = [8, 8]$ gives denominator `8`, so `BiasNorm` outputs **`[0.75, 0.75]`** (while `RMSNorm` outputs an identical `[1.00, 1.00]` for both normal and loud frames).

Those three lines capture the exact geometry of `BiasNorm`. The offset $\mathbf{b}$ anchors the denominator so large amplitudes stay bounded against exploding gradients while monotonic magnitude ordering from silence through stressed vowels remains intact, sharply stabilizing early training.

<a name="sec-4-3-4"></a>

### 4.3.4 Analytical SwooshR Activation with ScaledAdam and Eden Optimization

Zipformer pairs `BiasNorm` with matching activation and optimization choices built for deep speech networks. Plain `ReLU` suffers dead neurons on the negative half-axis, while `Swish / SiLU` approaches zero gradient for strongly negative inputs. Zipformer introduces **`SwooshR`** (alongside its gentler sibling `SwooshL`) with the exact analytical form:

$$
\operatorname{SwooshR}(x) = \ln\!\left(1 + e^{x - 1}\right) - 0.08\, x - \ln\!\left(1 + e^{-1}\right)
\tag{4-10}
$$

> **Symbol Glossary and Anchor Values**: Here, $\ln(1 + e^{x-1})$ is a Softplus shifted right by one unit, approaching a smooth linear slope of `0.92` as $x \to +\infty$. The linear term $-0.08x$ preserves a nonzero negative slope across the entire negative axis, preventing dead zones, while subtracting $\ln(1 + e^{-1}) \approx 0.313262$ anchors $\operatorname{SwooshR}(0) = 0$. Checking exact points: $x = -2 \to -0.1047$, $x = -1 \to -0.1063$ (a mild smooth dip), $x = 0 \to 0.0000$, $x = 1 \to +0.2999$, $x = 2 \to +0.8400$, and $x = 5 \to +3.3049$.

To train six deep stacks smoothly without fragile learning-rate tuning, Zipformer replaces `Adam + Noam` with **`ScaledAdam`** and the **`Eden`** scheduler. `ScaledAdam` scales every parameter tensor's update in proportion to its own current RMS norm, so tiny offsets $\mathbf{b}$, scalar gains $\gamma$, and large weight matrices all evolve at matched relative step sizes without aggressive gradient clipping. `Eden` decays the learning rate smoothly along both iteration count and epoch count, avoiding the gradient-spike instability common near Noam warmup peaks.

---

<a name="sec-4-4"></a>

## 4.4 Three Generations of AuT Dynamic Windows: Unified Streaming and Offline Weights

FastConformer and Zipformer shine as dedicated ASR engines trained on tens to hundreds of thousands of transcribed speech hours, focusing primarily on words. Omni-modal speech LLMs demand much more: their auditory encoder must decode multilingual speech and dialects, understand music, ambient scenes, emotion, and laughter, and run at an **ultra-low frame rate (`12.5 Hz` or `6.25 Hz`)** so audio shares the LLM context window gracefully alongside video tokens. The **AuT (Audio Transformer)** family developed for Qwen omni-modal models exemplifies this modern continuous omni-audio backbone.

<a name="sec-4-4-1"></a>

### 4.4.1 Exact Boundaries Across Three AuT Generations: Data, Conv Depth, and Frame-Rate Drops

When reading technical reports or reproducing open weights, never conflate the three generations of `AuT`. Across just three iterations, the architecture doubled its supervised audio scale and halved its output frame rate. The table below pins down the exact generation boundaries from primary reports:

| AuT Generation and Source Report | Supervised Audio Pretraining Scale | Entry 2D Conv Stem | Output Rate / Step | Waveform Span ($16\ \mathrm{kHz}$) | Architectural Role and Delta |
|---|---|---|---|---|---|
| **Gen 1 · Qwen3-Omni AuT** (`arXiv:2509.17765`) | ~**20 million hours** (`20M h`) | **3 layers `Conv2D(3×3, s=2)`** (`8×`) | **`12.5 Hz`** / `80 ms` | `2,640` pts (`165 ms`) | Trained from scratch; drops Whisper 30 s window; introduces dynamic block-diagonal FlashAttention |
| **Gen 2 · Qwen3-ASR AuT** (`arXiv:2601.21337`) | Expanded to **40 million hours** (`40M h`) | Keeps `8×` conv subsampling stem | **`12.5 Hz`** / `80 ms` | `2,640` pts (`165 ms`) | Doubles data at the same frame rate, boosting multilingual, dialect, noisy, and singing ASR |
| **Gen 3 · Qwen3.5-Omni AuT** (`arXiv:2604.15804`) | Built on **40 million hours** (`40M h`) | Upgraded to **4 layers `Conv2D(3×3, s=2)`** (`16×`) | **`6.25 Hz`** / `160 ms` | `5,200` pts (`325 ms`) | Adds a 4th strided conv stage to halve output steps and cut long audiovisual KV cost by `2×` |

> **Cross-Generation Note**: Subsequent `Qwen3.8-Omni` (`arXiv:2609.25611`) extends the Gen-3 `6.25 Hz` AuT base with a First-Order Ambisonics (FOA) spatial acoustic branch for embodied directional perception; full spatial audio modeling is covered in Vol.6 Ch.37.

Figure `PF-67` below, adapted from the `Qwen3.5-Omni` technical report, shows the full Gen-3 AuT pipeline at a glance. Input `16 kHz` audio is converted to `10 ms` FBank (`128-Mel`) features, passed through **4 downsampling `Conv2D` layers** (`16×`) and **32 self-attention layers**, and emitted directly at **`6.25 Hz`**. During standalone pretraining, an **8-layer autoregressive AuT decoder** sits on top to supervise the encoder with massive speech transcripts and audio captions; during omni-modal alignment, that decoder is discarded and only the 32-layer encoder connects to the Thinker LLM via a lightweight projector.

![Figure 4-PF-67: Original Qwen3.5-Omni Gen-3 AuT encoder with 4-layer Conv2d subsampling (16× total), 32 self-attention layers to 6.25 Hz, and pretraining decoder](../figures/papers/tier1/PF-67.png)

*Figure 4-PF-67 (adapted from Qwen Team, `arXiv:2604.15804`, Fig. 3; `CC BY 4.0`). Shows `10 ms` FBank features compressed via 4-layer Conv2d subsampling (16× total) and `32×` self-attention layers to `6.25 Hz` hidden states, supervised during pretraining by an `8×` cross-attention decoder.*

<a name="sec-4-4-2"></a>

### 4.4.2 Dynamic Block-Diagonal FlashAttention Window $W \in [1\ \mathrm{s}, 8\ \mathrm{s}]$

Historically, supporting both low-latency streaming dialogue and high-accuracy offline long-form transcription meant maintaining two separate encoder checkpoints: one causal sliding-window model and one full-utterance bidirectional model. `AuT` bridges this split cleanly with a **Dynamic Block-Diagonal FlashAttention Window**, letting one single weight set serve both streaming and offline regimes:

$$
M_{W}(i, j) =
\begin{cases}
1, & \left\lfloor \dfrac{i}{N_W} \right\rfloor = \left\lfloor \dfrac{j}{N_W} \right\rfloor, \\[8pt]
0, & \text{otherwise}
\end{cases}, \qquad
N_W = W \cdot f_r, \quad W \in [1\ \mathrm{s},\; 8\ \mathrm{s}]
\tag{4-11}
$$

> **Symbol Glossary**: Here, $f_r$ is the encoder backbone frame rate (`12.5 Hz` in Gen 1–2, `6.25 Hz` in Gen 3), $W$ is the active attention window duration in seconds (sampled randomly from $[1\ \mathrm{s}, 8\ \mathrm{s}]$ per batch or sample during training), and $N_W = W f_r$ is the frame count per block (`6–50` frames at `6.25 Hz`, `12–100` frames at `12.5 Hz`). The mask $M_W(i, j) = 1$ allows full bidirectional FlashAttention only between frames inside the same time block while isolating distinct blocks completely.

This design unlocks three engineering wins at once. First, it **eliminates Whisper's 30-second padding waste**: whether an utterance lasts `1.8 s` or `40 min`, complexity scales linearly with true duration as $O(T \cdot N_W)$. Second, **zero cross-block overlap prevents multi-layer latency inflation**: because blocks never attend across boundaries (matching $C_{\mathrm{right}} = 0$ in Eq. `4-7`), algorithmic waiting stays locked to $W$ even across `32` layers. Third, **inference switches modes without retraining**: real-time voice assistants select $W = 1\ \mathrm{s}$ (or finer streaming slices) for fast first-token response, while offline transcription and multi-hop audio reasoning widen the window to $W = 8\ \mathrm{s}$ using the exact same checkpoint.

![Figure 4-SVG-2: AuT dynamic block-diagonal FlashAttention window switching between 1 s and 8 s across three generations](../figures_en/svg/svg_v3_v1_04_aut_dynamic_window.svg)

*Figure 4-SVG-2 compares Whisper's fixed 30 s padded full matrix against AuT's fine-grained $W = 1\ \mathrm{s}$ streaming block mask and wide $W = 8\ \mathrm{s}$ offline block mask, alongside the `12.5 Hz → 6.25 Hz` generational frame-rate drop.*

---

<a name="sec-4-5"></a>

## 4.5 Five Cross-Modal Adapters and Pre-RMSNorm Residual-Stream Norm Calibration

Once an encoder produces continuous features $\mathbf{H}_a \in \mathbb{R}^{B \times T' \times d_a}$, one final bridge connects them to the LLM: the **Cross-Modal Adapter (Projector)**. This layer must compress the sequence to fit LLM KV-cache budgets, map dimension $d_a$ into $d_{\mathrm{llm}}$, and solve a subtle geometric failure mode that routinely stalls multimodal training: **residual-stream norm calibration for Pre-RMSNorm LLMs**.

<a name="sec-4-5-1"></a>

### 4.5.1 Mechanics of Five Cross-Modal Adapters and the 10-Minute Audio KV-Cache Ledger

Start with a concrete memory budget. Consider a 32-layer BF16 LLM with grouped-query attention ($n_{\mathrm{kv}} = 8$, head dimension $d_k = 128$), where each token consumes $32 \times 2 \times 8 \times 128 \times 2\ \mathrm{B} = 131{,}072\ \mathrm{B} = \mathbf{128\ KiB}$ of KV cache. Given a **`10 min` (`600 s`) recording** plus `128` text prompt tokens, prepending raw `50 Hz` encoder features (`30,000` steps) straight into the LLM costs **`3,766.0 MiB`** of backbone KV cache for one stream alone and `9.08 × 10⁸` self-attention pairs. To tame that memory wall, practitioners rely on five adapter families.

![Figure 95: Tensor-shape and frame-rate compression chain from raw 16 kHz waveform to LLM tokens](../figures_en/fig95_concept_waveform_to_llm_chain.png)

*Figure 95 traces a `10 s`, `16 kHz` clip across six stages: `160,000` raw samples compress through STFT, Log-Mel, a `50 Hz` encoder, and a `4×` cross-modal projector into `125` tokens (`12.5 Hz`), achieving `1,280×` length compression and cutting quadratic attention cost by six orders of magnitude.*

**Families 1 and 2 — Fixed-Clock Workhorses: Frame-Stacking MLP and Strictly Causal Strided Conv1D**. A frame-stacking MLP (such as SLAM-ASR `arXiv:2402.08846` with $r = 5$, or Voxtral Realtime `arXiv:2602.11298` with $r = 4$) concatenates $r$ consecutive frames along the channel axis into $r d_a$ dimensions and applies a two-layer MLP to reach $d_{\mathrm{llm}}$, preserving every bit of information with maximally regular memory access. A strided 1D convolution uses a kernel wider than its stride (e.g., $k = 5, r = 4$) to blend frame boundaries smoothly without slicing short consonants; setting left padding $p_L = k - 1$ and right padding $p_R = 0$ keeps it strictly causal:

$$
\mathbf{Z}_a^{\mathrm{conv}}[b, t, o]
= b_o + \sum_{c=1}^{d_a}\sum_{u=0}^{k-1} W_{\mathrm{conv}}[o, c, u]\, \mathbf{H}_a^{\mathrm{pad}}[b,\, r t + u,\, c], \qquad
T_a = \left\lfloor \frac{T' + p_L + p_R - k}{r} \right\rfloor + 1
\tag{4-12}
$$

> **Symbol Glossary**: Here, $\mathbf{H}_a^{\mathrm{pad}}$ is the encoder output padded by $(p_L, p_R)$, $r$ and $k$ are stride and kernel width, $\mathbf{W}_{\mathrm{conv}} \in \mathbb{R}^{d_{\mathrm{llm}} \times d_a \times k}$ is the convolution tensor, and $T_a$ is the adapted sequence length. Connecting `d_a = 1280` to an 8B backbone (`d_llm = 4096`) takes roughly `37.8M` parameters for an `r=4` stacked MLP and `26.2M` for a `k=5` strided Conv1D. On `10 s` at `50 Hz` ($T' = 500$), choosing $k = 5, r = 4, p_L = 4, p_R = 0$ yields exactly $T_a = 125$ steps (`12.5 Hz`).

**Family 3 — Windowed Q-Former Cross-Attention Resampler**. Inspired by BLIP-2 (`arXiv:2301.12597`) and Flamingo (`arXiv:2204.14198`), SALMONN (`arXiv:2310.13289`) slices `50 Hz` audio into fixed windows of width $W_{\mathrm{qf}} = 17$ frames (`0.34 s`) and uses $N_q$ learnable query vectors $\mathbf{Q}$ to extract compact summaries per window before concatenating them in time order:

$$
\mathbf{Z}_a^{(w)}
= \operatorname{Softmax}\!\left(\frac{\mathbf{Q}\left(\mathbf{H}_a^{(w)}\mathbf{W}_K\right)^\top}{\sqrt{d_q}}\right)
  \left(\mathbf{H}_a^{(w)}\mathbf{W}_V\right)\mathbf{W}_O \in \mathbb{R}^{N_q \times d_{\mathrm{llm}}}, \qquad
\mathbf{Z}_a = \operatorname{Concat}_{w=1}^{M_w}\!\left(\mathbf{Z}_a^{(w)}\right)
\tag{4-13}
$$

> **Symbol Glossary and the "Who Is Q" Shape Rule**: Here, $\mathbf{H}_a^{(w)} \in \mathbb{R}^{W_{\mathrm{qf}} \times d_a}$ is window $w$ out of $M_w = \lceil T' / W_{\mathrm{qf}} \rceil$ windows, and $\mathbf{Q} \in \mathbb{R}^{N_q \times d_q}$ is the shared learnable query bank (only `~5.1M` parameters total). Remember the cross-attention shape rule: **whichever tensor sets output length must be `Q`, and the long audio bank must be `K/V`**. Multiplying short queries `(N_q, d)` against `(d, W_qf)` and `(W_qf, d)` locks output length at `(N_q, d)`; swapping them destroys compression. When window width exceeds `0.3 s` with a single query, intra-window syllable timestamps blur together and long silences still emit empty tokens.

**Family 4 — Content-Adaptive Soft Integration via CIF / C-Former**. To spend fewer tokens on silence and more on rapid speech, **Continuous Integrate-and-Fire (CIF)** (`arXiv:1905.11235`) and **X-LLM C-Former** (`arXiv:2305.04160`) predict a scalar weight $\alpha_t = \sigma(\mathbf{w}_\alpha^\top \mathbf{h}_t + b_\alpha) \in (0, 1)$ per frame and accumulate it like pouring water into a cup of capacity $\beta_{\mathrm{cif}}$ (`1.0`). Below full capacity, features accumulate; once full, the current frame splits cleanly into $\alpha_{t,1}$ to fill the cup and $\alpha_{t,2}$ to carry over, strictly conserving $\tilde{L}\beta_{\mathrm{cif}} + a_{\mathrm{rem}} = \sum \alpha_t$:

$$
\begin{aligned}
a + \alpha_t < \beta_{\mathrm{cif}}: \quad
  & a \leftarrow a + \alpha_t, \qquad \mathbf{c} \leftarrow \mathbf{c} + \alpha_t \mathbf{h}_t, \\
a + \alpha_t \ge \beta_{\mathrm{cif}}: \quad
  & \alpha_{t,1} = \beta_{\mathrm{cif}} - a, \qquad \alpha_{t,2} = \alpha_t - \alpha_{t,1}, \\
  & \mathbf{z}_j = \frac{1}{\beta_{\mathrm{cif}}}\mathbf{W}_p\left(\mathbf{c} + \alpha_{t,1}\mathbf{h}_t\right), \quad
    a \leftarrow \alpha_{t,2}, \quad \mathbf{c} \leftarrow \alpha_{t,2}\mathbf{h}_t
\end{aligned}
\tag{4-14}
$$

> **Symbol Glossary and Quick 6-Frame Conservation Check**: Here, $a$ and $\mathbf{c}$ track running water level and accumulated features (initialized to zero), and $\mathbf{W}_p \in \mathbb{R}^{d_{\mathrm{llm}} \times d_a}$ projects each fired token; a quantity loss $\lvert \sum \alpha_t - L_{\mathrm{target}} \rvert$ aligns token counts during training. Scale the threshold by `10×` to `10` and feed six frame weights `[1, 4, 7, 1, 5, 5]` (sum `23`). Frames 0–1 fill to `1 + 4 = 5`. Frame 2 adds `7` to hit **`12 >= 10`**, using `5` to fire $\mathbf{z}_1$ and carrying **`2`** forward. Frame 3 adds `1` (`3`), frame 4 adds `5` (`8`), and frame 5 adds `5` to reach **`13 >= 10`**, firing $\mathbf{z}_2$ with residual **`3`**. Conservation holds exactly: `2 × 10 + 3 = 23`.

![Figure 4-SVG-CIF: CIF soft-integration water-level accumulation and multi-stage frame-rate compression](../figures_en/svg/svg_ch02_cif_waterlevel.svg)

*Figure 4-SVG-CIF contrasts fixed-stride downsampling (`125` steps) against silence-skipping CIF (`~25` steps) on top, and steps frame by frame through firing events at `t=2` and `t=5` with exact remainder carry-over below.*

**Family 5 — External Gated Cross-Attention**. For ultra-long audio, **Audio Flamingo 1 / 2** (`arXiv:2402.01831`, `2503.03983`) keep audio features $\mathbf{Z}_a$ outside text self-attention altogether, injecting them only at interleaved LLM layers through a zero-initialized gate $\tanh(\gamma_l)$:

$$
\mathbf{Y}_{\mathrm{txt}}^{(l)}
= \mathbf{X}_{\mathrm{txt}}^{(l)}
+ \tanh(\gamma_l)\,
  \operatorname{Softmax}\!\left(\frac{\left(\mathbf{X}_{\mathrm{txt}}^{(l)}\mathbf{W}_Q\right)\left(\mathbf{Z}_a\mathbf{W}_K\right)^\top}{\sqrt{d_k}}\right)
  \left(\mathbf{Z}_a\mathbf{W}_V\right)\mathbf{W}_O
\tag{4-15}
$$

> **Symbol Glossary**: Here, $\mathbf{X}_{\mathrm{txt}}^{(l)}, \mathbf{Y}_{\mathrm{txt}}^{(l)} \in \mathbb{R}^{B \times L_{\mathrm{txt}} \times d_{\mathrm{llm}}}$ are text hidden states before and after injection, and initializing $\gamma_l = 0$ yields $\tanh(0) = 0$ so the frozen backbone starts as an exact identity map.

Expanding the quadratic prefix attention count $(L_{\mathrm{txt}} + T_a)^2 = L_{\mathrm{txt}}^2 + 2 L_{\mathrm{txt}} T_a + T_a^2$ clarifies the scaling law. Compressing a prefix by factor $r$ yields linear $r\times$ KV savings and quadratic $r^2\times$ attention savings. External cross-attention drops the $T_a^2$ term completely (leaving $L_{\mathrm{txt}}^2 + L_{\mathrm{txt}} T_a$), at the cost of holding static audio KV states in interleaved cross-attention layers (for example, `234.4 MiB` for `7,500` frames across 8 interleaved layers in a 32-layer LLM):

$$
\frac{\mathrm{KV}_{\mathrm{raw}}}{\mathrm{KV}_{r}}
= \frac{T' + L_{\mathrm{txt}}}{T'/r + L_{\mathrm{txt}}} \xrightarrow{T' \gg L_{\mathrm{txt}}} r, \qquad
\frac{C_{\mathrm{raw}}}{C_{r}}
= \frac{(T' + L_{\mathrm{txt}})^2}{(T'/r + L_{\mathrm{txt}})^2} \xrightarrow{T' \gg L_{\mathrm{txt}}} r^2
\tag{4-16}
$$

> **Symbol Glossary**: Here, $\mathrm{KV}_{\mathrm{raw}}$ and $\mathrm{KV}_r$ denote backbone self-attention KV memory for raw `50 Hz` vs. `r×`-compressed prefixes, while $C_{\mathrm{raw}}$ and $C_r$ denote corresponding per-layer attention pair counts.

The table below compiles the complete compute and memory ledger for a **10-minute recording (`600 s`, `50 Hz`, $L_{\mathrm{txt}} = 128$, `128 KiB` per token)** across all five adapter families:

| Adapter Design (Full 10-Minute Audio Ledger) | Audio Steps / Effective Rate | Attention Pairs | Compute Cut vs. 50 Hz | Backbone Self-Attn KV (MiB) |
|---|---|---|---|---:|
| Uncompressed raw `50 Hz` prefix | `30,000` (`50.0 Hz`) | `9.08 × 10⁸` | `1.0×` | `3,766.0` |
| **1. Frame-Stack MLP (`r=4`)** | `7,500` (`12.5 Hz`) | `5.82 × 10⁷` | `15.6×` | `953.5` |
| **1b. Frame-Stack MLP (`r=8`)** | `3,750` (`6.25 Hz`) | `1.50 × 10⁷` | `60.4×` | `484.8` |
| **2. Strided Conv1D (`s=4`)** | `7,500` (`12.5 Hz`) | `5.82 × 10⁷` | `15.6×` | `953.5` |
| **3. Window Q-Former (`W=17`)** | `1,765` (`2.94 Hz`) | `3.58 × 10⁶` | `253.3×` | `236.6` |
| **4. CIF / C-Former (adaptive)** | `2,100` (`~3.5 Hz`) | `4.96 × 10⁶` | `182.9×` | `278.5` |
| **5. Gated XATTN (`12.5 Hz` external)** | `7,500` (`0` prefix) | **`9.76 × 10⁵`** | **`929.7×`** | **`16.0 + 234.4 = 250.4`** (backbone + 8 cross layers) |

![Figure 97: Topology comparison of five continuous audio-to-LLM cross-modal adapters on a shared anchor](../figures_en/fig97_concept_five_adapters.png)

*Figure 97 benchmarks all five adapters on the same `10 s` (`500`-frame, `50 Hz`) encoder sequence: frame-stacking MLP and strided Conv1D output `125` fixed-rate steps, windowed Q-Former and CIF shrink to roughly `25–30` tokens, and gated cross-attention injects audio externally with zero prefix tokens.*

![Figure 12: Per-minute token compression and quadratic attention savings across seven audio prefix projectors relative to raw 50 Hz](../figures_en/fig12_ch02_projector_compression.png)

*Figure 12 illustrates quadratic attention savings across compression ratios (`4×` saves `16×`, `8×` saves `64×`, windowed Q-Former saves `278×`). Notably, **Audio Flamingo 3** (`arXiv:2507.08128`) eventually abandoned external gated cross-attention and returned to a simple MLP prefix: keeping audio outside the residual stream prevents layer-by-layer interaction with text chains of thought, capping complex multi-hop reasoning.*

![Figure 13: Native backbone frame rates vs. final LLM interface rates across major speech and general audio encoders](../figures_en/fig13_ch02_audio_encoder_rates.png)

*Figure 13 summarizes the industry convergence: real-time assistants and strong ASR cluster inside the `12.5 Hz` (`80 ms`) green band, while Qwen3.5-Omni and Ultravox push down to `6.25 Hz` (`160 ms`) to halve long-audio context memory.*

<a name="sec-4-5-2"></a>

### 4.5.2 Pre-RMSNorm Residual-Stream Norm Calibration: Residual Dominance and Gradient Imbalance

When teams hook a freshly initialized MLP adapter directly into a frozen modern LLM (such as Qwen3 or Llama 3), training loss often flatlines for thousands of steps while the LLM ignores the audio completely. Informal posts sometimes blame "Softmax numerical overflow in layer-1 attention caused by oversized adapter outputs." **That diagnosis is wrong for modern Pre-RMSNorm backbones.** Because every attention and FFN sublayer applies **Pre-RMSNorm** (Xiong et al., ICML 2020) right at its entry, inputs are divided by their own RMS before touching $Q, K, V$ projections, so large entry norms cannot overflow first-layer Softmax directly.

The real culprit hides in two geometric effects: the **unnormalized residual highway** bypassing Pre-RMSNorm and the **inverse-norm Jacobian law** of RMSNorm during backpropagation. Write the forward update of layer $l$ in a Pre-RMSNorm Transformer:

$$
\mathbf{h}^{(l+1)} = \mathbf{h}^{(l)} + \mathcal{F}_l\!\left(\operatorname{RMSNorm}\!\left(\mathbf{h}^{(l)}\right)\right), \qquad
\frac{\left\|\Delta \mathbf{h}^{(l)}\right\|_2}{\left\|\mathbf{h}^{(0)}\right\|_2}
\approx \frac{\sigma_{\mathrm{txt}}}{\left\|\mathbf{z}_a\right\|_2 / \sqrt{d_{\mathrm{llm}}}}
\tag{4-17}
$$

> **Symbol Glossary**: Here, $\mathbf{h}^{(l)} \in \mathbb{R}^{d_{\mathrm{llm}}}$ is the layer-$l$ residual stream vector (starting at $\mathbf{h}^{(0)} = \mathbf{z}_a$ for audio positions), $\mathcal{F}_l$ is an attention or FFN sublayer after Pre-RMSNorm, and $\Delta \mathbf{h}^{(l)} = \mathcal{F}_l(\operatorname{RMSNorm}(\mathbf{h}^{(l)}))$ is the sublayer update, calibrated during text pretraining to match text embedding RMS $\sigma_{\mathrm{txt}}$ (typically `0.02–0.08`).

**Mechanism 1 — Residual-Stream Dominance**: A standard Xavier/Kaiming MLP projecting `LayerNorm`-normalized encoder features (per-dimension RMS around `1.0`) to $d_{\mathrm{llm}}$ outputs vectors with RMS `0.8–1.0`. Compared to a frozen LLM text-embedding RMS of $\sigma_{\mathrm{txt}} = 0.04$, the audio vector enters **`20×` to `25×` too large**. Although Pre-RMSNorm keeps each sublayer delta $\Delta \mathbf{h}^{(l)}$ at a healthy `~0.04`, adding `0.04` onto a `1.0`-RMS residual vector changes it by less than `4%`. Audio tokens pass straight through shallow and middle layers like rigid iron rods, resisting contextual rewriting by the LLM.

**Mechanism 2 — Cross-Modal Gradient Scale Imbalance**: Backpropagation exposes an equally severe penalty. Because $\operatorname{RMSNorm}(\alpha \mathbf{x}) = \operatorname{RMSNorm}(\mathbf{x})$ is homogeneous of degree zero for any $\alpha > 0$, Euler's theorem implies that its Jacobian norm scales **inversely with input RMS**:

$$
\frac{\partial \operatorname{RMSNorm}(\mathbf{x})}{\partial \mathbf{x}}
= \frac{1}{\operatorname{RMS}(\mathbf{x})}\,\mathrm{diag}(\mathbf{g})\!\left(\mathbf{I} - \frac{\mathbf{x}\mathbf{x}^\top}{\|\mathbf{x}\|_2^2}\right)
\implies
\left\|\nabla_{\mathbf{x}}\mathcal{L}_{\mathrm{sub}}\right\|_2 \propto \frac{1}{\operatorname{RMS}(\mathbf{x})}
\tag{4-18}
$$

> **Symbol Glossary and Quick Ratio Check**: Here, $\mathbf{g} \in \mathbb{R}^{d_{\mathrm{llm}}}$ is the learnable RMSNorm gain vector, and $\nabla_{\mathbf{x}}\mathcal{L}_{\mathrm{sub}}$ is the gradient flowing backward through the Pre-RMSNorm sublayer into the residual stream. If audio adapter RMS exceeds text embeddings by **`20×`** (`0.80` vs. `0.04`), gradients returning to the adapter and encoder shrink by **`20×`**, freezing audio learning in place. Conversely, over-shrinking the final adapter layer to RMS `0.004` (`10×` below text) amplifies backward gradients by **`10×`**, blowing up adapter weights within dozens of steps.

![Figure 4-SVG-3: Five cross-modal adapter families and Pre-RMSNorm residual-stream norm calibration geometry](../figures_en/svg/svg_v3_v1_05_adapters_norm_calib.svg)

*Figure 4-SVG-3 summarizes the five adapter tensor pipelines (left) and dissects Pre-RMSNorm residual-stream calibration (right). Uncalibrated audio norms swamp sublayer updates while dividing backward gradients by $\operatorname{RMS}(\mathbf{x})$; appending `RMSNorm` plus a learnable scalar initialized to $\sigma_{\mathrm{txt}}$ cures both failures simultaneously.*

**Three-Step Calibration Checklist** (verify before launching multimodal training): First, sample the target LLM's token embedding table to measure its empirical RMS $\sigma_{\mathrm{txt}} = \sqrt{\mathbb{E}[\|\mathbf{e}_{\mathrm{txt}}\|_2^2 / d_{\mathrm{llm}}]}$ (typically `0.02–0.08` for modern 7B–8B models). Second, append a bias-free `RMSNorm` followed by a single learnable scalar $s_{\mathrm{cal}}$ initialized exactly to $\sigma_{\mathrm{txt}}$ at the adapter exit (or scale the final linear weight initialization by $\sigma_{\mathrm{txt}} / \sqrt{d_{\mathrm{in}}}$). Third, log the layer-0 RMS ratio $\operatorname{RMS}(\mathbf{z}_a) / \operatorname{RMS}(\mathbf{e}_{\mathrm{txt}})$ across the first `100` steps and confirm it stays inside the **`0.8×–1.25×`** safe band.

---

<a name="sec-4-6"></a>

## 4.6 Failure-Boundary Ledger, Encoder-Adapter Selection Matrix, and Exercises

<a name="sec-4-6-1"></a>

### 4.6.1 Chapter Failure-Boundary Ledger

| Encoder / Alignment Module | Falsifiable Failure Boundary | Diagnostic Check and Remedy |
|---|---|---|
| **Pseudo-Causal Conv Subsampling** | Centered padding on 3-layer `(k=3, s=2)` leaks `7` frames (`70 ms`) of lookahead; omitting first-window width undercounts waveform span by `15 ms` | Enforce $p_L = (k-1)d, p_R = 0$ everywhere; unit-test by mutating future frames and verifying zero past drift |
| **Fixed 30 s Window Encoder** | `Whisper` wastes `93.33%` of linear FLOPs and `99.56%` of attention pairs on `2 s` commands and cannot stream incrementally | Use Cache-Aware FastConformer, Zipformer, or AuT dynamic windows for short commands and streaming |
| **Stacked Nonzero Right Lookahead** | Allowing $C_{\mathrm{right}}=2$ per layer across 18 layers at `12.5 Hz` inflates total algorithmic wait to `3,200 ms` | Lock $C_{\mathrm{right}}=0$ across chunks; use intra-chunk attention + dual ring-buffers for exact float64 parity |
| **Silence Amplification Without BiasNorm** | Standard `RMSNorm` inflates quiet noise `[0.002, 0.002]` to `[1, 1]`, matching loud vowels | Use `BiasNorm` (paired with `SwooshR` and `ScaledAdam`) in speech backbones to preserve loudness gradients |
| **External XATTN and Uncalibrated Norms** | External XATTN limits deep multi-hop reasoning; a `20×` norm mismatch triggers residual dominance and `20×` gradient shrinkage | Prefer MLP or strided Conv1D prefixes for reasoning; append exit `RMSNorm` + $\sigma_{\mathrm{txt}}$-initialized scale |

<a name="sec-4-6-2"></a>

### 4.6.2 Encoder and Adapter Selection Matrix for Five Typical Tasks

| Target Application | Recommended Continuous Audio Backbone | Recommended Adapter and Interface Rate | Key Engineering Trade-Off |
|---|---|---|---|
| **Ultra-Low-Latency Streaming ASR** | Cache-Aware FastConformer / Streaming Zipformer | Direct CTC / RNN-T / TDT head (`12.5–25 Hz`) | $C_{\mathrm{right}}=0$ dual ring-buffers lock latency to one chunk with zero LLM prefix overhead |
| **Real-Time Omni-Modal Voice Agent** | Qwen3-Omni AuT ($W=1\ \mathrm{s}$) or Voxtral Realtime | `r=4` stacked MLP / causal Conv1D (`12.5 Hz`) + norm calibration | Tight first-packet wait and streaming memory while preserving prosody and scene cues |
| **Long Audio and Audiovisual Understanding** | Qwen3.5-Omni AuT (`6.25 Hz`, $W=8\ \mathrm{s}$) | Lightweight MLP prefix (`6.25 Hz`, `3,750` steps per 10 min) | Entry `16×` subsampling preserves deep reasoning while halving KV-cache memory |
| **High-Throughput Edge / Offline Multilingual ASR** | Zipformer / Qwen3-ASR AuT (`40M h`) | Light projection or direct streaming/offline head (`12.5–25 Hz`) | Triple $QK^\top$ reuse and U-Net pyramid maximize single-GPU throughput |
| **Extreme Compression Long-Audio Summarization** | Frozen Whisper + OpenBEATs dual stream | Window Q-Former (`~3 Hz`) or CIF (with VAD gate against silence ghosts) | Trades fine syllable timestamps for `180×–250×` attention compute reduction |

> **Handoff to Vol.1 Ch.5**: We have now built the full pipeline from clean `100 Hz` Log-Mel spectra through modern supervised and streaming encoders to norm-calibrated LLM adapters. Yet supervised encoders depend on millions of hours of transcribed or weakly labeled audio. When facing unlabeled audio archives, low-resource languages, or the need for strong semantic teachers to distill low-bitrate neural codecs, how can an encoder learn phonemes, speaker identity, and musical structure from raw sound alone? Next, [Chapter 5 · Self-Supervised Speech and General Audio Representation Learning](05_self-supervised-speech-audio-ssl.md) dissects the eight foundational self-supervised audio families—from `WavLM` and `BEST-RQ` to `Dasheng 1.2B` and `EAT`.

---

### Chapter Exercises (E04-01 to E04-06)

> These six graded exercises cover every derivation and tensor budget in this chapter. The zero-GPU reference kernel lives in [`codes/kernels/g08_cache_aware_chunk_attn.py`](../codes/kernels/g08_cache_aware_chunk_attn.py), and full step-by-step solutions appear in the Vol.7 standalone workbook.

- <a id="q-e04-01"></a>**E04-01 (★☆☆ · Four-Stage Conv Receptive Field and Whisper Padding Waste)**: Using Eqs. `(4-1)` and `(4-2)`, derive the cumulative time stride, Mel receptive field $R_{\mathrm{mel}}$, waveform receptive field $R_{\mathrm{wav}}$, and centered-padding lookahead for `Qwen3.5-Omni AuT`'s 4-layer `(k=3, s=2, d=1)` stem (`16 kHz`, $N_{\mathrm{win}}=400, H=160$). Then apply Eq. `(4-3)` to compute Whisper's linear and attention compute waste on `1.5 s` and `6.0 s` utterances.
- <a id="q-e04-02"></a>**E04-02 (★★☆ · Conformer ConvMod Six-Step Tensor Shapes and Causality Traps)**: Given an input tensor of shape `(B=4, T=125, D=512)`, write the exact output shape and parameter count for each of the six `ConvMod` steps in Eq. `(4-5)`. Explain why streaming inference must switch `DWConv1D` ($K_c=9$) from symmetric padding to left-pad `8` / right-pad `0`, and why `LayerNorm` replaces `BatchNorm`.
- <a id="q-e04-03"></a>**E04-03 (★★☆ · G08 Multi-Layer Lookahead Inflation and Dual Ring-Buffer Parity)**: Using Eq. `(4-7)`, compute total algorithmic latency for a `24`-layer `12.5 Hz` FastConformer with $C_{\mathrm{chunk}} = 4$ under $C_{\mathrm{right}} = 0$, $C_{\mathrm{right}} = 1$, and $C_{\mathrm{right}} = 2$. Next, run `full_sequence_chunk_block` and `streaming_chunk_block` in `codes/kernels/g08_cache_aware_chunk_attn.py` on a non-divisible length $T = 37$ to verify discrepancy below `1e-12`, then intentionally commit lookahead frames into the KV cache and observe the immediate streaming drift.
- <a id="q-e04-04"></a>**E04-04 (★★☆ · Zipformer BiasNorm Energy Preservation and SwooshR Asymptotics)**: Applying Eq. `(4-9)` with $\mathbf{b} = [-2, -2]$ and $\gamma = 0$, compare `RMSNorm` against `BiasNorm` outputs and Euclidean norms on silence `[0.004, 0.004]`, soft speech `[1, 1]`, and loud vowels `[4, 4]`. Then verify $\operatorname{SwooshR}(0) = 0$ from Eq. `(4-10)` and differentiate to find its asymptotic slopes as $x \to -\infty$ and $x \to +\infty$.
- <a id="q-e04-05"></a>**E04-05 (★★☆ · AuT Dynamic Block-Diagonal FLOPs and CIF Conservation Trace)**: For a `10 min` (`600 s`) recording on Gen-3 `6.25 Hz` AuT, compare single-layer attention pair counts across $W = 1\ \mathrm{s}$, $W = 8\ \mathrm{s}$, and full bidirectional attention. Then trace a 7-frame CIF weight sequence `[2, 5, 4, 1, 6, 4, 3]` (scaled threshold `10`) frame by frame, recording running water level, firing steps, final remainder, and total conservation.
- <a id="q-e04-06"></a>**E04-06 (★★★ · Pre-RMSNorm Residual Norm Calibration and Inverse-Gradient Law)**: Using Eqs. `(4-17)` and `(4-18)`, quantify both the shallow residual-update suppression and backward gradient distortion when a frozen 8B LLM has $\sigma_{\mathrm{txt}} = 0.035$ while an uncalibrated adapter outputs RMS `0.70`. Write a three-line PyTorch-style initialization snippet for an exit `RMSNorm + learnable scalar` calibration block, and explain why "Softmax overflow" is not the true root cause.

---

## Primary References and Further Reading

1. **Convolutional Front-Ends and Classic Speech Encoders**: Radford, A. et al. (2022), *Robust Speech Recognition via Large-Scale Weak Supervision (Whisper)* ([arXiv:2212.04356](https://arxiv.org/abs/2212.04356)); Gulati, A. et al. (2020), *Conformer: Convolution-augmented Transformer for Speech Recognition* ([arXiv:2005.08100](https://arxiv.org/abs/2005.08100)); Rekesh, D. et al. (2023), *Fast Conformer with Linearly Scalable Attention for Efficient Speech Recognition* ([arXiv:2305.05084](https://arxiv.org/abs/2305.05084)); Noroozi, V. et al. (2023), *Stateful Conformer with Cache-based Inference for Streaming Automatic Speech Recognition* ([arXiv:2312.17279](https://arxiv.org/abs/2312.17279)); Sekoyan, N. et al. (2025), *Canary-1B-v2 & Parakeet-TDT-0.6B-v3* ([arXiv:2509.14128](https://arxiv.org/abs/2509.14128)).
2. **Multi-Scale Zipformer and Causal Real-Time Front-Ends**: Yao, Z. et al. (2024), *Zipformer: A faster and better encoder for automatic speech recognition*, ICLR 2024; FunAudioLLM / Alibaba (2024), *SenseVoice* ([arXiv:2407.04051](https://arxiv.org/abs/2407.04051)); Mistral AI (2026), *Voxtral Realtime* ([arXiv:2602.11298](https://arxiv.org/abs/2602.11298)).
3. **Three Generations of AuT Dynamic-Window Omni Encoders**: Xu, J. et al. / Qwen Team (2025), *Qwen3-Omni Technical Report* ([arXiv:2509.17765](https://arxiv.org/abs/2509.17765)); Shi et al. / Qwen Team (2026), *Qwen3-ASR Technical Report* ([arXiv:2601.21337](https://arxiv.org/abs/2601.21337)); Qwen Team (2026), *Qwen3.5-Omni Technical Report* ([arXiv:2604.15804](https://arxiv.org/abs/2604.15804)); Qwen Team (2026), *Qwen3.8-Omni: Towards Native Omni-Modal Agents* ([arXiv:2609.25611](https://arxiv.org/abs/2609.25611)).
4. **Cross-Modal Adapters and Residual Normalization Theory**: Dong, L. & Xu, B. (2020), *CIF: Continuous Integrate-and-Fire for End-to-End Speech Recognition* ([arXiv:1905.11235](https://arxiv.org/abs/1905.11235)); Alayrac, J.-B. et al. (2022), *Flamingo* ([arXiv:2204.14198](https://arxiv.org/abs/2204.14198)); Li, J. et al. (2023), *BLIP-2* ([arXiv:2301.12597](https://arxiv.org/abs/2301.12597)); Chen, F. et al. (2023), *X-LLM* ([arXiv:2305.04160](https://arxiv.org/abs/2305.04160)); Tang, C. et al. (2024), *SALMONN* ([arXiv:2310.13289](https://arxiv.org/abs/2310.13289)); Ma, Z. et al. (2024), *SLAM-ASR* ([arXiv:2402.08846](https://arxiv.org/abs/2402.08846)); Kong, Z. / Goel, S. et al. (2024–2025), *Audio Flamingo 1–3* ([arXiv:2402.01831](https://arxiv.org/abs/2402.01831), [arXiv:2503.03983](https://arxiv.org/abs/2503.03983), [arXiv:2507.08128](https://arxiv.org/abs/2507.08128)); Zhang, B. & Sennrich, R. (2019), *Root Mean Square Layer Normalization (RMSNorm)*, NeurIPS 2019; Xiong, R. et al. (2020), *On Layer Normalization in the Transformer Architecture*, ICML 2020.
