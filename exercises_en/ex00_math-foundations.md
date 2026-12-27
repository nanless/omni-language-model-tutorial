# Workbook: Chapter 0: Just-in-Time Signal, Information & Attention Foundations

🌐 [简体中文](../exercises/ex00_math-foundations.md) ｜ **English**

> This companion workbook collects all **8** zero-GPU exercises and progressive solutions (`E00-01–E00-08`) for [Chapter 0: Just-in-Time Signal, Information & Attention Foundations](../chapters_en/00_math-foundations.md) in Volume III alongside the main monograph.
>
> - **Back to chapter**: [Chapter 0: Just-in-Time Signal, Information & Attention Foundations](../chapters_en/00_math-foundations.md)
> - **Check student stubs**: `.venv/bin/python scripts/omni_lab.py check ch00`
> - **List chapter runners**: `.venv/bin/python scripts/omni_lab.py run ch00 --list`

---

### 0.3.2 Chapter Exercises (4 Core Required + 4 Folded Extensions, E00-01 to E00-08)

All eight zero-GPU exercises use fresh engineering parameters distinct from the main-text worked examples. Four core required exercises appear directly below (covering quantization decibels, stable Softmax, Mimi receptive fields, and causal attention with RoPE); the remaining four extension exercises live in the collapsible drawer underneath. Run from the repository root:

```bash
.venv/bin/python -m codes.chapters.ch00.chapter00_exercises --list
.venv/bin/python -m codes.chapters.ch00.chapter00_exercises --exercise E00-07 --trace
```

<a id="e00-01"></a>

#### E00-01: Effective SQNR of 12-bit & 24-bit PCM on Wide-Dynamic Speech and Power vs. Amplitude dB

**Problem**: Consider natural speech with soft pauses having crest factor $\mathrm{CF}_{\mathrm{dB}} = 12.0\ \mathrm{dB}$. Compute both the full-scale sine theoretical SQNR and the effective speech SQNR for `12-bit` and `24-bit` uniform PCM, and compare the decibel gain of a $4\times$ power increase versus a $4\times$ amplitude increase.

<details>
<summary>Hint</summary>

Apply Eq. (0-2) for the full-scale sine baseline. For wide-dynamic real speech, the effective SQNR depends on the crest-factor offset $4.7712 - \mathrm{CF}_{\mathrm{dB}}$ (where $4.7712 = 10\log_{10}(3) \approx 1.7609 + 3.0103$ combines the full-scale sine intercept and sine crest factor). Distinguish power ($10\log_{10}$) from amplitude ($20\log_{10}$) when converting $4\times$ gains.

</details>

<details>
<summary>Key Step</summary>

Write down the per-bit SQNR slope $20\log_{10} 2 \approx 6.0206\ \mathrm{dB}$ and the crest-factor drop relative to a full-scale sine wave $\Delta_{\mathrm{CF}} = 12.0 - 3.0103 = 8.9897\ \mathrm{dB}$; then evaluate at $B_{\mathrm{bit}} \in \{12, 24\}$ and for the $4\times$ factor.

</details>

<details>
<summary>Final Answer</summary>

- **`12-bit` / `24-bit` SQNR**: `12-bit` full-scale sine **$74.0081\ \mathrm{dB}$**, effective speech **$65.0184\ \mathrm{dB}$**; `24-bit` full-scale sine **$146.2553\ \mathrm{dB}$**, effective speech **$137.2656\ \mathrm{dB}$** (exact difference **$72.2472\ \mathrm{dB}$**).
- **Decibel gain**: $4\times$ power $\Rightarrow \mathbf{+6.0206\ \mathrm{dB}}$; $4\times$ amplitude $\Rightarrow \mathbf{+12.0412\ \mathrm{dB}}$.

</details>

<a id="e00-02"></a>

#### E00-02: High-Temperature Distillation vs. Standard Stable Softmax, fp16 Overflow Shift & Cross-Entropy

**Problem**: Distinct from Anchor Calculation 0-1, take wide-margin 3-class logits $\mathbf{z} = [4.0, 1.0, 0.0]^\top$ with true class $y = 0$. Compute predicted probabilities $\mathbf{p}$, cross-entropy $\mathcal{L}_{\mathrm{CE}}$, and perplexity $\mathrm{PPL}$ at standard temperature $T_{\mathrm{temp}} = 1.0$ and distillation temperature $T_{\mathrm{temp}} = 2.0$, and verify that shifting all logits by $+80.0$ (which overflows naive `float16` exponentials) yields `0.0` maximum absolute error.

<details>
<summary>Hint</summary>

To prevent `float16` exponent overflow, subtract the maximum entry $m = \max_k z_k = 4.0$ first, then divide by $T_{\mathrm{temp}}$ before computing the partition function $Z_T = \sum_k \exp((z_k - m)/T_{\mathrm{temp}})$.

</details>

<details>
<summary>Key Step</summary>

The shifted vector is $[0, -3, -4]^\top$: at $T_{\mathrm{temp}} = 1.0$, $Z_1 = 1 + e^{-3} + e^{-4} \approx 1.068103$; at $T_{\mathrm{temp}} = 2.0$, the scaled vector is $[0, -1.5, -2.0]^\top$ with $Z_2 = 1 + e^{-1.5} + e^{-2} \approx 1.358465$. Because $z_y = m$, $\mathcal{L}_{\mathrm{CE}} = \ln Z_T$.

</details>

<details>
<summary>Final Answer</summary>

- **Standard $T_{\mathrm{temp}} = 1.0$**: $\mathbf{p}_1 = [\mathbf{0.936240},\ 0.046613,\ 0.017148]^\top$, $\mathcal{L}_{\mathrm{CE}} = \mathbf{0.065884\ \mathrm{nats}}$, $\mathrm{PPL} = \mathbf{1.068103}$.
- **High temperature $T_{\mathrm{temp}}=2$**: $\mathbf{p}_2=[0.736125,0.164252,0.099624]^\top$, cross-entropy is $0.306356\ \mathrm{nats}$, and $\mathrm{PPL}=1/p_{2,0}\approx1.358465$. In `float64`, shifting by $+80$ gives `0.0` max absolute error; summing $70{,}000$ ones overflows in `float16` but equals exactly $70{,}000$ in `float32`.

</details>

<a id="e00-07"></a>

#### E00-07: Mimi Codec Pre-Attention 25 Hz 10-Layer SEANet Receptive Field & 12.5 Hz Total Stride

**Problem**: Before its 8-layer causal Transformer, Mimi ($f_s = 24\ \mathrm{kHz}$) runs a complete **10-layer causal SEANet conv chain** `[(7,1), (3,1), (8,4), (3,1), (10,5), (3,1), (12,6), (3,1), (16,8), (3,1)]` ($d_l=1$), followed post-attention by one `(4, 2)` causal downsampling conv down to $12.5\ \mathrm{Hz}$. Find the pre-attention cumulative stride $S_{\mathrm{pre}}$, pure-conv receptive field $R_{\mathrm{pre}}$ (in samples and milliseconds), and total end-to-end stride $S_{\mathrm{tot}}$.

<details>
<summary>Hint</summary>

Do not skip the `4` residual convs plus `1` tail conv—all `5` have kernel width `3` and stride `1`. Even though they leave cumulative stride $S$ unchanged, each expands the receptive field by $2 S_{l-1}$; include the post-attention `(4, 2)` layer separately for total stride.

</details>

<details>
<summary>Key Step</summary>

The 10-layer pre-attention stride product is $S_{\mathrm{pre}} = 1\times 1\times 4\times 1\times 5\times 1\times 6\times 1\times 8\times 1 = 960$. Accumulating $(k_l - 1)S_{l-1}$ gives $560 + 15\times 120 = 2{,}360$ at layer 9 and $2{,}360 + 2\times 960 = 4{,}280$ samples at layer 10.

</details>

<details>
<summary>Final Answer</summary>

- **Pre-attention 10-layer conv chain**: $S_{\mathrm{pre}} = \mathbf{960}$ (pre-attention frame rate **$25.0\ \mathrm{Hz}$**), $R_{\mathrm{pre}} = \mathbf{4{,}280}$ samples (**$178.3333\ \mathrm{ms}$** at $24\ \mathrm{kHz}$).
- **End-to-end total stride**: $S_{\mathrm{tot}} = 960 \times 2 = \mathbf{1{,}920}$ (output frame rate **$12.5\ \mathrm{Hz}$**, hop $80.0\ \mathrm{ms}$).

</details>

<a id="e00-08"></a>

#### E00-08: Asymmetric 2×2 Causal Scaled Dot-Product Attention & 1D RoPE Relative-Offset Invariance

**Problem**: Set $d_h = 2$, $\mathbf{Q} = \begin{bmatrix}1 & 1\\ 0 & 1\end{bmatrix}$, $\mathbf{K} = \mathbf{I}_2$, and $\mathbf{V} = \begin{bmatrix}4 & 0\\ 0 & 8\end{bmatrix}$. Compute the causally masked attention weights $\mathbf{A}$ and output matrix $\mathbf{A}\mathbf{V}$. Next, using default base $B_{\mathrm{rope}} = 10{,}000$ on 4D vectors $\mathbf{a} = [1.0, 2.0, -1.0, 0.5]^\top$ and $\mathbf{b} = [0.5, -1.5, 2.0, 1.0]^\top$, verify $\langle \mathbf{R}_0\mathbf{a}, \mathbf{R}_3\mathbf{b}\rangle = \langle \mathbf{R}_7\mathbf{a}, \mathbf{R}_{10}\mathbf{b}\rangle$.

<details>
<summary>Hint</summary>

Causal masking sets future scores ($s > t$) to $-\infty$, locking row $0$'s weights without needing any exponentials. 1D RoPE relies on the orthogonal group property $\mathbf{R}_m^\top \mathbf{R}_n = \mathbf{R}_{n-m}$.

</details>

<details>
<summary>Key Step</summary>

Scaled scores $\mathbf{Q}\mathbf{K}^\top / \sqrt{2}$ become $[1/\sqrt{2}, -\infty]$ on row $0$ and $[0, 1/\sqrt{2}]$ on row $1$, yielding binary Softmax weights $[1/(1+e^{1/\sqrt{2}}),\ e^{1/\sqrt{2}}/(1+e^{1/\sqrt{2}})]$, which then multiply $\mathbf{V} = \mathrm{diag}(4, 8)$.

</details>

<details>
<summary>Final Answer</summary>

- **Causal attention**: weights $\mathbf{A} \approx \begin{bmatrix}\mathbf{1.0} & \mathbf{0.0}\\ \mathbf{0.330238} & \mathbf{0.669762}\end{bmatrix}$, output matrix $\approx \begin{bmatrix}\mathbf{4.0000} & \mathbf{0.0000}\\ \mathbf{1.3210} & \mathbf{5.3581}\end{bmatrix}$.
- **1D RoPE**: With base $10{,}000$ and adjacent coordinate pairing, both position pairs share relative offset $3$, rotating the two planes by $3$ and $0.03$ radians. Pair 1 contributes $-2.5\cos(3)+2.5\sin(3)$ and pair 2 contributes $-1.5\cos(0.03)+2\sin(0.03)$, summing to **`1.388447211432`**, invariant under shifting $(0,3)$ to $(7,10)$.

</details>

<details>
<summary>Further Reading: 4 Extension Exercises (E00-03 to E00-06: Asymmetric KL, WOLA Breakdown, 128-Band Mel & DAC RF)</summary>

<a id="e00-03"></a>

#### E00-03: Quantifying Forward vs. Reverse KL Asymmetry on a Sharp Distribution

**Problem**: Given a sharp true distribution $\mathbf{p} = [0.90, 0.10]^\top$ and a flat approximation $\mathbf{q} = [0.50, 0.50]^\top$, compute both forward KL $D_{\mathrm{KL}}(\mathbf{p}\parallel\mathbf{q})$ and reverse KL $D_{\mathrm{KL}}(\mathbf{q}\parallel\mathbf{p})$ in $\mathrm{nats}$.

<details>
<summary>Hint</summary>

Expand $\sum_i p_i \ln(p_i / q_i)$ using Eq. (0-6). Swapping $\mathbf{p}$ and $\mathbf{q}$ flips both the expectation weights and the log-ratio fraction simultaneously.

</details>

<details>
<summary>Key Step</summary>

Write out both exact log sums: $D_{\mathrm{KL}}(\mathbf{p}\parallel\mathbf{q}) = 0.9\ln(0.9/0.5) + 0.1\ln(0.1/0.5)$, whereas $D_{\mathrm{KL}}(\mathbf{q}\parallel\mathbf{p}) = 0.5\ln(0.5/0.9) + 0.5\ln(0.5/0.1) = 0.5\ln(25/9)$.

</details>

<details>
<summary>Final Answer</summary>

- **Forward KL**: $D_{\mathrm{KL}}(\mathbf{p}\parallel\mathbf{q}) = \mathbf{0.368064\ \mathrm{nats}}$.
- **Reverse KL**: $D_{\mathrm{KL}}(\mathbf{q}\parallel\mathbf{p}) = \mathbf{0.510826\ \mathrm{nats}}$ (significantly larger than forward KL).

</details>

<a id="e00-04"></a>

#### E00-04: Periodic Hann WOLA Reconstruction Under 60% Overlap (NOLA) vs. Zero-Overlap Failure

**Problem**: At $f_s=16000\ \mathrm{Hz}$, construct a 1680-sample signal $x[n]=\sin(2\pi\,440n/f_s)+0.5\cos(2\pi\,1000n/f_s)$ using a 400-point periodic Hann window and 400-point FFT. Use the full signal for hop 160, and the first 1600 samples for hop 400 (keeping exact whole frames). Trim 400 samples from each end in both cases and compare the interior minimum squared-window sum and maximum absolute reconstruction error.

<details>
<summary>Hint</summary>

Exact WOLA inversion requires only NOLA ($W_2[n] > 0$) in Eq. (0-8), not constant COLA; inspect the value of the periodic Hann window at frame start $m = 0$.

</details>

<details>
<summary>Key Step</summary>

Because $w_{\mathrm{Hann}}[0] = 0$, `hop_length = 160` (60% overlap) covers every zero with neighboring frames so interior $W_2[n] > 0$; at `hop_length = 400` (zero overlap), every seam $n = 400k$ is touched by one frame alone, causing $W_2[400k] = 0$ and irreversible zeroing.

</details>

<details>
<summary>Final Answer</summary>

- **Hop 160**: On interior $400\le n<1280$, the squared-window sum ranges from minimum `0.856762746` to maximum `1.018237254`, satisfying NOLA and reconstructing the signal to machine precision.
- **Hop 400**: On interior $400\le n<1200$, seams have $W_2[400k]=0$; every 400 samples holds exactly 11 sine cycles and 25 cosine cycles so $x[400k]=0.5$, which reconstruction wipes to zero for a max absolute error near `0.5`.

</details>

<a id="e00-05"></a>

#### E00-05: 128-Band Log-Mel Frequency Compression Ratio & Time Frame-Rate Conservation

**Problem**: Project the $16\ \mathrm{kHz}$ power STFT above ($N_{\mathrm{fft}}=400, H=160$) onto a modern $B_{\mathrm{mel}} = 128$-channel log-Mel spectrogram (as used in Whisper-v3 / Qwen3-ASR). Compute the per-frame frequency compression ratio, output matrix shape, and output time frame rate.

<details>
<summary>Hint</summary>

Separate frequency-axis subspace projection from time-axis framing: left-multiplying by $\mathbf{W}_{\mathrm{mel}} \in \mathbb{R}^{B_{\mathrm{mel}} \times F}$ reduces only the frequency row count while keeping frame count $L$ untouched.

</details>

<details>
<summary>Key Step</summary>

From $N_{\mathrm{fft}} = 400$, one-sided non-negative bins equal $F = 400/2 + 1 = 201$; framing $1{,}680$ samples with $N_{\mathrm{win}}=400, H=160$ produces $L = (1680 - 400)/160 + 1 = 9$ frames.

</details>

<details>
<summary>Final Answer</summary>

- **Output shape & frequency compression**: shape **`(128, 9)`**, per-frame compression ratio $201 / 128 \approx \mathbf{1.5703\times}$.
- **Time frame rate**: strictly conserved at $16000 / 160 = \mathbf{100.0\ \mathrm{Hz}}$ ($10.0\ \mathrm{ms}$ hop).

</details>

<a id="e00-06"></a>

#### E00-06: Recursive Frame Rate & Receptive Field of DAC (44.1 kHz) Five-Stage Backbone

**Problem**: Distinct from the wav2vec 2.0 example in the text, take the high-fidelity music codec **DAC `44.1 kHz`** 5-stage 1D causal downsampling backbone `[(7, 1), (4, 2), (8, 4), (16, 8), (16, 8)]` (dilation $d_l = 1$). Use Eq. (0-10) step by step to find total cumulative stride $S_5$, latent frame rate ($\mathrm{Hz}$), and backbone receptive field $R_5$ (in samples and milliseconds).

<details>
<summary>Hint</summary>

Recur bottom-up via Eq. (0-10) from $S_0 = 1, R_0 = 1$: always multiply $(k_l - 1) d_l$ by the *incoming* stride $S_{l-1}$ before updating $S_l = S_{l-1} s_l$.

</details>

<details>
<summary>Key Step</summary>

The first four stages yield $(R_1,S_1)=(7,1) \to (10,2) \to (24,8) \to (144,64)$; stage 5 `(16, 8)` adds $(16 - 1)\times 64 = 960$ samples, and dividing by $f_s$ converts stride and RF into $\mathrm{Hz}$ and milliseconds.

</details>

<details>
<summary>Final Answer</summary>

- **Total stride & latent frame rate**: $S_5 = \mathbf{512}$, frame rate $44100 / 512 = \mathbf{86.1328\ \mathrm{Hz}}$ ($11.61\ \mathrm{ms}$ hop).
- **5-stage conv receptive field**: $R_5 = \mathbf{1{,}104}$ samples, equivalent to **$25.0340\ \mathrm{ms}$**.

</details>

</details>

---

> **If You Remember Only 3 Things & Next Chapter Navigation**
>
> 1. **Physical Floor of Audio Digitization**: Sample above twice the highest signal frequency to prevent high-frequency aliasing foldback (Eq. `0-1`); each extra quantization bit reliably gains `6.02 dB` of SNR (Eq. `0-2`), and decibels must always return to the linear power domain before averaging.
> 2. **Sequence Compression & Causality Floor**: Log-Mel spectrograms discard phase and compress frequency bands (Eq. `0-9`), forming an irreversible one-way map; streaming convolutions left-pad only, and causal attention adds $-\infty$ before Softmax to mask future steps (Eqs. `0-10`, `0-11`), because a wide historical receptive field never requires future lookahead latency.
> 3. **Two Levers for Long-Audio VRAM Savings**: Lowering the frame rate together with Grouped-Query Attention (GQA) cuts one-hour KV cache VRAM by `16×`; 1-D Rotary Position Embedding (RoPE) makes attention dot products depend solely on relative distance $n - m$ (Eq. `0-12`).
>
> **Next Chapter Navigation**: Carry these three mathematical rulers into **[Chapter 1: From Waveforms to Omni-Modal Intelligence](../chapters_en/01_problem-definition.md)** to distinguish the five speech system classes at a glance and quantify the 6,000× rate mismatch, six architectural paradigms, and the Voice Tax.
