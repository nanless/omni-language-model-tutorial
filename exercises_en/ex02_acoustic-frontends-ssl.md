# Workbook: Chapter 2: Acoustic Front-Ends, SSL Encoders & Projectors

🌐 [简体中文](../exercises/ex02_acoustic-frontends-ssl.md) ｜ **English**

> This companion workbook collects all **16** zero-GPU exercises and progressive solutions (`E02-01–E02-16`) for [Chapter 2: Acoustic Front-Ends, SSL Encoders & Projectors](../chapters_en/02_acoustic-frontends-ssl.md) in Volume III alongside the main monograph.
>
> - **Back to chapter**: [Chapter 2: Acoustic Front-Ends, SSL Encoders & Projectors](../chapters_en/02_acoustic-frontends-ssl.md)
> - **Check student stubs**: `.venv/bin/python scripts/omni_lab.py check ch02`
> - **List chapter runners**: `.venv/bin/python scripts/omni_lab.py run ch02 --list`

---

### 2.5.3 16 Zero-GPU Exercises: 5 Core Required + 11 Progressive Extensions (`E02-01` – `E02-16`)

Run the commands below from the repository root to reproduce all 16 deterministic experiments on CPU in roughly `0.2 s` (algorithmic kernels live in `codes/chapters/ch02/core/`):

```bash
.venv/bin/python -m codes.chapters.ch02.chapter02_experiments
.venv/bin/python -m codes.chapters.ch02.examples.generate_ch02_audio --check
```

Below are the **5 core required exercises** spanning all four parts of the chapter, followed by a folded drawer preserving all 11 progressive exercises, anchors, and exact reference values.

<a id="e02-01"></a>

#### E02-01 (Core 1): 128-Band HTK/Slaney Empty-Band Trap (`N_fft=256/400/512`) & `N_fft=1024` Fix

**Problem** (hand calculation + zero-GPU check): Set $B_{\mathrm{mel}} = 128$, $f_s = 16\ \mathrm{kHz}$, and passband $[0, 8{,}000]\ \mathrm{Hz}$. Using Eqs. `(2-1)` and `(2-2)`, compute: (1) full base width $W_0 = f_2 - f_0$ of filter 0 under HTK and Slaney; (2) all-zero empty-band counts for both scales at $N_{\mathrm{fft}} \in \{256, 400, 512\}$ ($\Delta f \in \{62.5, 40.0, 31.25\}\ \mathrm{Hz}$); (3) empty-band counts and flat white-noise top-quarter to bottom-quarter mean ratios after zero-padding to $N_{\mathrm{fft}} = 1{,}024$.

<details><summary>Hint</summary>

Band $b$ is non-empty if and only if an integer $k$ satisfies $f_b < k\Delta f < f_{b+2}$. HTK reaches `2840.0237 mel` at `8,000 Hz` (first step `13.8088 Hz`), while Slaney's linear step below `1 kHz` is constant at `23.3828 Hz`.

</details>
<details><summary>Key Step</summary>

Filter 0 full base widths: HTK gives $W_{\mathrm{HTK},0} = \mathbf{27.8901\ \mathrm{Hz}}$, while Slaney gives $W_{\mathrm{Slaney},0} = 2 \times 23.3828 = \mathbf{46.7655\ \mathrm{Hz}}$.

</details>
<details><summary>Final Answer</summary>

For `N_fft = 256 / 400 / 512 / 1024`, HTK empty bands are **`14 / 4 / 1 / 0`** and Slaney empty bands are **`13 / 0 / 0 / 0`**. Zero-padding to `1024` ($\Delta f = \mathbf{15.625\ \mathrm{Hz}}$) clears all empty bands; white-noise top/bottom quarter mean ratios are **`1.001×`** (Slaney) and **`6.525×`** (HTK).

</details>

<a id="e02-05"></a>

#### E02-05 (Core 2): Qwen3.5-Omni AuT 4-Stage 2D Mel Subsampling (`16×`) & Waveform Receptive Field

**Problem** (hand calculation + verification): An ultra-low-rate front-end (Qwen3.5/3.8-Omni AuT `6.25 Hz` mode) stacks **4 centered 2D layers `Conv2D(k=(3,3), s=(2,2), d=(1,1))`** on `100 Hz` Mel spectrograms (`16 kHz` PCM, $N_{\mathrm{win}}=400, H=160$). Using Eq. `(2-5)`, compute: (1) cumulative stride $S_4$, output frame rate, and hop in milliseconds; (2) 2D Mel receptive fields $(R_{4,t}, R_{4,f})$; (3) raw waveform sample span $R_{\mathrm{wav}}$, duration in milliseconds, and overlap between adjacent tokens.

<details><summary>Hint</summary>

Preceding cumulative strides are $1, 2, 4, 8$; convert to waveform span via $R_{\mathrm{wav}} = N_{\mathrm{win}} + (R_{\mathrm{mel}} - 1)H$ without omitting the extra `240` samples (`15 ms`) from the first window.

</details>
<details><summary>Key Step</summary>

$S_4 = 2^4 = \mathbf{16} \Rightarrow \mathbf{6.25\ \mathrm{Hz}}$ (hop **`160.0 ms`** = `2,560` samples); both Mel receptive fields equal $R_{4,t} = R_{4,f} = 1 + 2(1+2+4+8) = \mathbf{31}$.

</details>
<details><summary>Final Answer</summary>

Waveform receptive field is $R_{\mathrm{wav}} = 400 + 30 \times 160 = \mathbf{5{,}200}$ samples (**`325.0 ms`**); adjacent `6.25 Hz` tokens overlap by $325.0 - 160.0 = \mathbf{165.0\ \mathrm{ms}}$.

</details>

<a id="e02-10"></a>

#### E02-10 (Core 3): wav2vec 2.0 Masked Contrastive InfoNCE & Orthogonal Collapse Limit

**Problem** (hand calculation + verification): Using the §2.3.2 wav2vec 2.0 InfoNCE contrastive loss $\mathcal{L}_m = -\ln\frac{\exp(\mathrm{sim}(\mathbf{c}_t,\mathbf{q}_t)/\kappa)}{\exp(\mathrm{sim}(\mathbf{c}_t,\mathbf{q}_t)/\kappa)+\sum_{j=1}^{N_{\mathrm{neg}}}\exp(\mathrm{sim}(\mathbf{c}_t,\tilde{\mathbf{q}}_j)/\kappa)}$ with $N_{\mathrm{neg}} = 3$ and $\kappa = 0.1$, compute the loss in `nats` for two cases: (1) context-to-positive cosine `1.0` and all 3 negatives `0.0`; (2) all positive and negative cosines `0.0`, checking the discrepancy against $\ln(1 + N_{\mathrm{neg}})$.

<details><summary>Hint</summary>

Divide cosine similarities by $\kappa = 0.1$ before applying Softmax negative log-likelihood in natural log units (`nats`).

</details>
<details><summary>Key Step</summary>

Under perfect alignment, scaled logits are `(10, 0, 0, 0)`, giving loss $\ln(1 + 3e^{-10}) \approx \mathbf{0.000136\ \mathrm{nats}}$.

</details>
<details><summary>Final Answer</summary>

The all-orthogonal limit equals $\ln 4 \approx \mathbf{1.386294\ \mathrm{nats}}$, matching the closed-form reference with exact **`0.0`** discrepancy.

</details>

<a id="e02-14"></a>

#### E02-14 (Core 4): CIF Adaptive Silence Skipping & Exact Weight Conservation

**Problem** (hand calculation + verification): Given $T' = 10$ frame weights $\boldsymbol{\alpha} = [0.05, 0.05, 0.05, 0.40, 0.50, 0.30, 0.05, 0.05, 0.60, 0.70]$ and threshold $\beta_{\mathrm{cif}} = 1.0$, trace accumulator $a$ via Eq. `(2-14)` to find total weight, emitted token count, firing frame indices, residual weight, and conservation error.

<details><summary>Hint</summary>

Whenever the sum crosses `1.0`, carry overflow $\alpha_{t,2} = a + \alpha_t - 1.0$ into the next step, then check $\tilde{L}\cdot 1.0 + a_{\mathrm{rem}} = \sum \alpha_t$.

</details>
<details><summary>Key Step</summary>

The first 3 silent frames sum to `0.15`; `t = 4` hits `1.05` and fires first (carry `0.05`); `t = 5–7` reach `0.45`; `t = 8` hits `1.05` and fires second (carry `0.05`); final frame `t = 9` leaves **`0.75`**.

</details>
<details><summary>Final Answer</summary>

Total weight is **`2.75`**, emitting **$\tilde{L} = 2$** tokens at indices **`[4, 8]`**, with tail residual **`0.75`** ($2 \times 1.0 + 0.75 = 2.75$, conservation error **`0.0`**).

</details>

<a id="e02-16"></a>

#### E02-16 (Core 5): Chapter Capstone—10-Minute Audio Compute & KV Cache Ledger Across Five Adapters

**Problem** (hand math + system check): A `10 min` (`600 s`) recording passes through a `50 Hz` encoder and joins $L_{\mathrm{txt}} = 128$ text tokens on a 32-layer, $H_{\mathrm{kv}}=8$, $d_h=128$, FP16 backbone (`128 KiB = 0.125 MiB` per token). Using Eq. `(2-16)`, compute audio tokens, attention reduction ratio, and backbone self-attention KV (`MiB`) for raw `50 Hz`, `4×` MLP (`12.5 Hz`), Window Q-Former (`W=17, N_q=1`), and external Gated XATTN (`12.5 Hz`).

<details><summary>Hint</summary>

Under external cross-attention, backbone self-attention holds only the $L_{\mathrm{txt}}=128$ text tokens, while the `7,500` audio tokens appear only in the cross term $L_{\mathrm{txt}} T_a$.

</details>
<details><summary>Key Step</summary>

Raw `50 Hz` baseline: `30,000` audio tokens, total length `30,128`, **`9.08 × 10^8`** attention pairs, **`3,766.0 MiB`** KV. `4×` MLP: `7,500` audio tokens, **`5.82 × 10^7`** pairs (**`15.6×`** cut), **`953.5 MiB`** KV.

</details>
<details><summary>Final Answer</summary>

Window Q-Former keeps $\lceil 30{,}000/17 \rceil = \mathbf{1{,}765}$ tokens (**`253.3×`** cut, **`236.6 MiB`** KV); Gated XATTN needs just `976,384` pairs (**`929.7×`** cut) and locks backbone self-attention KV at **`16.0 MiB`**.

</details>

<details>
<summary>Extended Exercises: Remaining 11 Progressive Experiments and Reference Solutions (E02-02–04, E02-06–09, E02-11–13, E02-15)</summary>

<a id="e02-02"></a>

#### E02-02: Periodic Hann STFT WOLA Perfect Reconstruction & Frequency Grid

**Problem**: Generate 80 frames of a voiced vowel trajectory at $f_s = 16\ \mathrm{kHz}$ ($N = 13{,}040$ samples) and run periodic Hann STFT and WOLA iSTFT ($N_{\mathrm{fft}}=400, H=160$, [Chapter 0 Eqs. 0-7–0-8](../chapters_en/00_math-foundations.md#sec-0-2-1)). Find the complex spectrogram shape, maximum interior error on `[400, N-400)`, and bin spacing $\Delta f$ for $N_{\mathrm{fft}} \in \{256, 512, 1024\}$.

<details><summary>Hint and Reference Answer</summary>

Non-negative bins equal $400/2+1 = 201$, giving shape **`201 × 80`**; pointwise squared-window normalization matches unity on interior frames to machine precision; $\Delta f = f_s / N_{\mathrm{fft}}$ equals **`62.50 Hz`**, **`31.25 Hz`**, and **`15.625 Hz`** (script prints `15.62 Hz`).

</details>

<a id="e02-03"></a>

#### E02-03: Orthogonal DCT-II Matrix & 39-Dim MFCC Covariance Decorrelation

**Problem**: Extract 40-band log-Mel features from `E02-02`'s 80 frames, build the $40 \times 40$ orthonormal DCT-II matrix, and stack the first 13 static cepstra with $\Delta, \Delta^2$ ($W_\Delta = 2$) into 39-dim MFCCs. Verify orthogonality error, output shape, and the drop in off-diagonal covariance ratio $\rho_{\mathrm{off}}$.

<details><summary>Hint and Reference Answer</summary>

Orthogonality $\mathbf{C}\mathbf{C}^\top = \mathbf{I}_{40}$ holds to machine precision, MFCC shape is **`39 × 80`**, and off-diagonal covariance ratio drops from **`0.9225`** to **`0.7821`** (Frobenius norm strictly conserved).

</details>

<a id="e02-04"></a>

#### E02-04: Frame Energy, Autocorrelation Pitch Tracking & 40/8-Band Mel Inversion Probes

**Problem**: On a `16 kHz`, `0.815 s` four-vowel voiced signal ($f_0(t)=150+25\sin(2\pi\cdot 1.2 t)\ \mathrm{Hz}$), run three probes: frame RMS energy ($N_{\mathrm{win}}=400, H=160$), autocorrelation plus parabolic interpolation $f_0$ ($N_{\mathrm{win}}=512$), and 40/8-band Mel pseudoinverse with 16-iteration Griffin-Lim LSD.

<details><summary>Hint and Reference Answer</summary>

Mean frame RMS energy is **`-12.56 dB`**; voiced fraction is **`1.0`** with parabolic $f_0$ MAE **`0.092 Hz`**; 40-band inversion LSD is **`26.428 dB`**, degrading at 8 bands to **`47.777 dB`** (`+21.35 dB` worse).

</details>

<a id="e02-06"></a>

#### E02-06: Whisper Encoder vs. SenseVoice LFR Frame Rate & Waveform Span

**Problem**: Both consume `100 Hz`, 80-dim Mel/Fbank features ($N_{\mathrm{win}}=400, H=160, f_s=16\ \mathrm{kHz}$). Whisper uses two centered convolutions `[(3,1,1),(3,2,1)]`; SenseVoice uses LFR ($m=7, n=6$). Using Eq. `(2-5)`, find output rate, hop, waveform receptive field, and LFR stacked dimension.

<details><summary>Hint and Reference Answer</summary>

**Whisper**: `50.0 Hz` (`20.0 ms`), $R_{\mathrm{mel}}=5$ frames, waveform span **`1,040` samples (`65.0 ms`)**. **SenseVoice LFR**: `16.67 Hz` (`60.0 ms`), $R_{\mathrm{mel}}=7$ frames, waveform span **`1,360` samples (`85.0 ms`)**, stacked width $7 \times 80 = \mathbf{560}$.

</details>

<a id="e02-07"></a>

#### E02-07: Qwen3-Omni AuT 2D Subsampling vs. Voxtral Realtime Strictly Causal Front-End

**Problem**: Both ingest `100 Hz` Mel spectrograms and emit `12.5 Hz` to the LLM. AuT uses 3 centered `Conv2D(k=(3,3), s=(2,2))` layers; Voxtral Realtime uses a 2-layer causal stem `[(3,1,1),(3,2,1)]` to `50 Hz`, 32 layers of `15.0 s` causal sliding-window attention, and an exit `4×` frame stack to `12.5 Hz`. Using Eqs. `(2-4)`–`(2-5)`, find Mel spans, local waveform spans, and conv lookahead.

<details><summary>Hint and Reference Answer</summary>

**Qwen3-Omni AuT**: `12.5 Hz`, both Mel receptive fields **`15`**, waveform span **`2,640` samples (`165.0 ms`)**. **Voxtral Realtime**: causal stem outputs `50 Hz`, $R_{\mathrm{mel}} = \mathbf{5}$ frames, local waveform span **`1,040` samples (`65.0 ms`)**, conv lookahead strictly **`0.0 ms`**; exit `4×` stack outputs **`12.5 Hz` (`80.0 ms` hop)**.

</details>

<a id="e02-08"></a>

#### E02-08: Causal vs. Centered Input Intervals & Naive Temporal Subsampling Distortion

**Problem**: (1) For three 1D conv layers `[(3,2,1)]×3` ($S_3=8, R_3=15$), use Eq. `(2-4)` to find exact input closed intervals and right lookahead at $t=2$ under strict causal and centered padding; (2) naively block-average `E02-02`'s 80-frame magnitude spectrogram to `50 Hz` and `12.5 Hz`, upsample back, and compute relative Frobenius magnitude error.

<details><summary>Hint and Reference Answer</summary>

Strict causal ($P_3=14$) has **`0` frames** lookahead over **`[2, 16]`**; centered ($P_3=7$) has **`7` frames** lookahead over **`[9, 23]`**. Naive averaging yields relative magnitude error **`0.1196`** at `50 Hz`, jumping to **`0.3570`** at `12.5 Hz`.

</details>

<a id="e02-09"></a>

#### E02-09: Deterministic $k$-Means++ Monotonic Inertia Drop & Four-Vowel Cluster Purity

**Problem**: On `E02-03`'s `80 × 40` four-vowel log-Mel matrix, run $k$-means++ and Lloyd iterations with seed `2026` and $K=4$ (Eq. 2-6). Verify iteration count, monotonic inertia drop, and vowel cluster purity.

<details><summary>Hint and Reference Answer</summary>

Converges in **`3` steps**, dropping inertia monotonically from **`19,467.87`** to **`7,392.66`**; four-vowel cluster purity is **`0.70`** (`70%`).

</details>

<a id="e02-11"></a>

#### E02-11: HuBERT Masked Cross-Entropy & Shallow/Mid/Top Layer Purity Evolution

**Problem**: Construct $T=64$ frames of orthogonal 4-phoneme × 4-speaker synthetic features (shallow speaker weight `0.85`, mid phoneme weight `0.85`, top phoneme weight `0.65`). Using the §2.3.2–§2.3.3 HuBERT masked cross-entropy (cosine softmax over frozen $k$-means cluster centroids scaled by $1/T_{\mathrm{hub}}$ with $T_{\mathrm{hub}}=0.1$; cf. Eq. `(2-9)` for its noisy WavLM generalization), compute masked cross-entropy on mid-layer even frames and compare $K=4$ purity across the three layers.

<details><summary>Hint and Reference Answer</summary>

Mean cross-entropy across the 32 masked even frames is **`0.0111 nats`**; shallow → mid → top phoneme purity is **`0.2500 → 1.0000 → 0.7969`**, while speaker purity is **`1.0000 → 0.2500 → 0.390625`** (note this 3-layer 4-phoneme probe is distinct from Figure 11's 12-layer simulation).

</details>

<a id="e02-12"></a>

#### E02-12: Frame-Stack MLP & Strict Causal Strided Conv1D Future-Leakage Test

**Problem** (hand math + zero-GPU check): Given input `(B=2, T'=100, d_a=16)`, target $d_{\mathrm{llm}}=24$, and $r=4$, apply Eq. `(2-12)` to find output shapes for a frame-stack MLP (hidden 32) and strict causal Conv1D ($k=5, r=4, p_L=4, p_R=0$). Inject a `+10.0` spike at $t\ge 41$ to measure max drift on steps `0–10`, and find output shape after tail zero-padding.

<details><summary>Hint and Reference Answer</summary>

Both emit shape **`(2, 25, 24)`**; steps `0–10` read only $t \le 40$, so max absolute drift is exact **`0.0`**; appending 1 zero at stream end yields **`(2, 26, 24)`**.

</details>

<a id="e02-13"></a>

#### E02-13: SALMONN-Style Window Q-Former Compression Ratio & Attention Normalization

**Problem** (hand math + check): For a single utterance with $T'=102, d_a=16$, construct a Window Q-Former with $W=17, N_q=1, d_q=12, d_{\mathrm{llm}}=24$ via Eq. `(2-13)`. Compute output tensor shape, temporal compression factor, and window-0 attention weight sum.

<details><summary>Hint and Reference Answer</summary>

Window count $M_w = 102/17 = 6$, output shape **`(1, 6, 24)`**, temporal compression **`17.0×`** (`50 Hz → 2.94 Hz`), and window-0 17-frame weights sum to exact **`1.0`**.

</details>

<a id="e02-15"></a>

#### E02-15: Zero-Initialized Identity Check for Gated Cross-Attention XATTN-Dense

**Problem** (hand math + zero-GPU check): Following Eq. `(2-15)` with text hidden states `(1, 8, 16)` and audio context `(1, 25, 16)`, evaluate max absolute drift relative to input text and cross-attention matrix shape at $\gamma=0.0$ and $\gamma=0.8$.

<details><summary>Hint and Reference Answer</summary>

At $\gamma=0.0$, $\tanh(0)=0$ yields exact **`0.0`** drift; at $\gamma=0.8$, $\tanh(0.8)\approx 0.6640$ gives max hidden shift **`0.43639`** and cross-attention shape **`8 × 25`**.

</details>

</details>

---

> **If You Remember Only 3 Things & Next Chapter Navigation**
>
> 1. **Two Hidden Front-End Regression Traps**: Mixing equal-peak HTK and equal-area Slaney filterbanks skews high-frequency white noise by `+8.1 dB` (Eq. `2-2`); pairing `128`-Mel with `N_fft = 400` creates four all-zero dead bands at low frequency; omitting a single left-pad in streaming convolution leaks future frames (Eq. `2-4`).
> 2. **Never Blindly Tap the Top SSL Layer**: wav2vec 2.0, HuBERT, and WavLM share a masked-prediction backbone where shallow layers retain timbre, mid-to-upper layers yield the purest phonemes, and the top layer regresses; probe layer by layer or fuse via learned layer weights (Eq. `2-10`), and pair polyphonic music or soundscapes with OpenBEATs, EAT, or MERT/MuQ.
> 3. **Adapters Govern Rate and Memory**: Fixed `12.5 Hz` projectors (frame-stacking MLP or causal Conv1D) balance frame alignment and streaming cost; switch to windowed Q-Former, CIF, or external cross-attention (Eq. `2-16`) when processing ultra-long recordings.
>
> **Next Chapter Navigation**: Every front-end in this chapter emits **continuous floating-point vectors**—enough for an LLM to understand audio, yet not enough to speak back token by token. Advance to **[Chapter 3: Neural Audio Codecs, Discrete Tokenizers, and Streaming Vocoders](../chapters_en/03_neural-codecs-tokenizers.md)** to learn how continuous audio compresses into discrete codebooks and reconstructs click-free waveforms.

---
