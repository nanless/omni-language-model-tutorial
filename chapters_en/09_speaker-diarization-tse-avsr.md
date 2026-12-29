# Chapter 9 · Speaker Intelligence, Cocktail-Party Speech Separation, and Audio-Visual Lip-Reading

🌐 [简体中文](../chapters/09_speaker-diarization-tse-avsr.md) ｜ **English**

> **Vol.1 Capstone and Reading Pace**: This chapter closes *Vol.1 · Acoustic Foundations, Front-End Gating, Self-Supervised Representations, ASR, and Multi-Speaker Processing*. It serves as the primary reference for **speaker verification and diarization (§9.1–§9.2)**, **cocktail-party separation and target-speaker extraction (§9.3)**, and **audio-visual noise-robust lip-reading (§9.4)**. Plan **50–65 minutes** for a full read; engineers fluent in end-to-end ASR can focus on four core derivations—access-control cost calibration, arrival-order cache eviction, silence-aware negative loss, and zero-initialized gated cross-attention.
>
> - **Kernels and Interactive Entry**: Two zero-GPU pure-NumPy kernels anchor the math—[`codes/kernels/g16_speaker_aam_asnorm_eer.py`](../codes/kernels/g16_speaker_aam_asnorm_eer.py) (AAM-Softmax, AS-Norm, EER, and minDCF sweep) and [`codes/kernels/g17_powerset_diar_cpwer_der.py`](../codes/kernels/g17_powerset_diar_cpwer_der.py) (7-class Powerset decoding, Hungarian `cpWER / tcpWER`, and `DER` three-way decomposition)—paired with `toy11` artifact listening and [Sim-16 AV Sync Micro-Simulator](../assets/readme/lab/sim16_av_lipsync_estop.html?embed=1&tab=sync&lang=en).

Transcribing a quiet solo speaker is only the first gate of auditory perception. Real conference rooms juggle four overlapping voices, call-center headsets pick up nearby chatter, and in-vehicle microphones sit inside `0 dB` road noise and babble. Under those conditions, single-stream ASR attributes an interrupter's numbers to the host or turns background TV dialogue into voice commands while the user's mouth stays shut. Holding perception steady in complex acoustic scenes requires clearing three hurdles: answering **"who is speaking"** (verification and diarization), **"extracting only the target voice"** (separation, voiceprint PSE, and lip-guided AV-TSE), and reading **"what the lips are saying"** when audio spectra collapse (AVSR).

> **Minimal Operational Metrics Box (Full Protocols and Red Lines in Vol.5 Evaluation Chapter)**
>
> - **Speaker Verification**: `EER` ($\downarrow$) marks where false-accept and miss rates match. `minDCF` ($\downarrow$) and `actDCF` ($\downarrow$, using a threshold frozen on an independent dev set) apply asymmetric costs under target prior $P_{\mathrm{tgt}}$; never substitute `EER` for `actDCF` in access control.
> - **Diarization and Multi-Talker ASR**: `DER` ($\downarrow$) sums missed speech, false alarms, and speaker confusion divided by total active speaker time. `cpWER` ($\downarrow$) ignores timestamps, while `tcpWER` ($\downarrow$) forbids alignment outside tolerance window $\Delta$ to catch cross-time hallucinations.
> - **Separation and AVSR**: `SI-SDR` ($\uparrow$) measures scale-invariant target-to-error energy ratio in `dB`. Non-target rejection must separately verify residual suppression (`dB`) during target silence plus downstream ASR false wake-ups; AVSR must report WER deltas across `MUSAN` Babble `-5 / 0 / +5 dB`.

### Core Chapter Symbols

| Symbol | Meaning and Engineering Intuition | First Seen |
|---|---|---|
| $\hat{\mathbf{e}}_i,\ \hat{\mathbf{w}}_j,\ \theta_{i,j},\ s,\ m$ | Unit speaker embedding, class prototype, hypersphere angle, scale radius, and additive angular margin | §9.1.2 |
| $s_{\mathrm{AS}}(e,t),\ P_{\mathrm{miss}},\ P_{\mathrm{fa}},\ \mathrm{DCF}_{\mathrm{norm}}$ | Symmetric AS-Norm score, miss rate, false-accept rate, and normalized detection cost | §9.1.3 |
| $\mathbf{M}_{\mathrm{pow}},\ \hat{\mathbf{y}}_t^{\mathrm{hard}},\ \hat{\mathbf{y}}_t^{\mathrm{soft}}$ | Powerset binary map, hard speaker-activity vector, and soft marginal probabilities | §9.2.1 |
| $u_t(s),\ m_s,\ \mathrm{DER},\ \mathrm{cpWER},\ \mathrm{tcpWER}$ | AOSC single-speaker purity score, cache quota, and core multi-talker metrics | §9.2.3 |
| $\boldsymbol{\gamma},\ \boldsymbol{\beta},\ \mathcal{L}_{\mathrm{sil}},\ g_{\mathrm{gate}}$ | FiLM affine scale/shift, silence-aware negative loss, and smooth closed-lip gate gain | §9.3.2 |
| $\alpha_g,\ \tanh(\alpha_g),\ p_{\mathrm{vis}},\ \Delta\mathrm{SNR}_{\mathrm{eff}}$ | Zero-init gate scalar, gate weight, viseme error floor, and effective SNR gain | §9.4.1 |

---

<a name="sec-9-1"></a>

## 9.1 Speaker Embeddings, AAM-Softmax, and Access-Control Threshold Calibration

Speaker verification asks whether an enrolled recording $e$ and a live test clip $t$ come from the same person. Unlike speech recognition, a speaker encoder must erase words, speaking rate, and emotion while compressing vocal-tract geometry and phonation habits into a compact fixed-length vector.

<a name="sec-9-1-1"></a>

### 9.1.1 From `x-vector` and `ECAPA-TDNN` to `ReDimNet / ReDimNet2`

Classic **`x-vector`** established the three-stage recipe of frame-level TDNN layers, mean-and-standard-deviation statistics pooling, and utterance-level embeddings. However, standard 1D convolutions scramble local frequency structure early, and uniform pooling blends silence frames with voiced vowels. **`ECAPA-TDNN`** (`arXiv:2005.07143`) solved both flaws with `SE-Res2Block` multi-scale receptive fields, multi-layer feature aggregation (MFA), and **channel-dependent attentive statistics pooling**—letting low-frequency channels attend to steady formants while high-frequency channels focus on speaker-specific fricatives—forming a lasting baseline inside `WeSpeaker` (`arXiv:2210.17016`).

Pure 1D networks aggregate long temporal context well yet lose frequency topology, whereas pure 2D CNNs capture formant textures well yet struggle across long spans. **`ReDimNet`** (Yakovlev et al., Interspeech 2024, `IDRnD/ReDimNet`) and its variable-length successor **`ReDimNet2`** (`arXiv:2603.11841`, MIT, `0.287%` EER on VoxCeleb1-O) unite both strengths by **alternately reshaping features between 2D time-frequency maps and 1D temporal streams**. Across domain shifts from broadcast interviews (`VoxCeleb`, `arXiv:1706.08612`) to singing, podcasts, and diverse Mandarin genres (`CN-Celeb`, `arXiv:2012.12468`), this multi-scale fusion generalizes more reliably than pure 1D trunks.

> **Original Paper Architecture Figure (Web/Local View Only, Excluded from Print PDF)**: [Figure PF-33: ReDimNet alternating 2D/1D dimension reshaping and multi-scale aggregation (MIT, IDRnD/ReDimNet)](../figures/papers/tier2/PF-33.png).

*Figure PF-33 depicts ReDimNet's dual-track topology (ID R&D / Yakovlev et al., 2024, MIT): after `Stem 2d`, upper `Block 2d` stages halve frequency bins while doubling channels, while lower `Reshape 2d -> 1d` stages model sequence context via `Block 1d` with weighted multi-scale skip fusion before feeding `Pooling`.*

Figure PF-33 rests on a neat dimension-conservation identity. If stage $l$'s 2D branch outputs shape $(C_l, F_l, T)$, halving frequency while doubling channels keeps the flattened width $D_{\mathrm{1d}} = F_l \cdot C_l$ strictly constant across every depth:

$$
\begin{aligned}
F_l &= \frac{F_0}{2^{l-1}}, \qquad C_l = 2^{l-1} C_0 \implies F_l \cdot C_l = F_0 C_0 = D_{\mathrm{1d}}, \\
\mathbf{Z}_l^{\mathrm{1d}} &= \mathrm{Reshape}_{2\mathrm{D}\to 1\mathrm{D}}\!\bigl(\mathbf{Z}_l^{\mathrm{2d}}\bigr) \in \mathbb{R}^{D_{\mathrm{1d}} \times T}, \qquad
\tilde{\mathbf{Z}}_l^{\mathrm{1d}} = \mathrm{Block}_{1\mathrm{d}}\!\bigl(\mathbf{Z}_l^{\mathrm{1d}}\bigr) + \sum_{r=0}^{l-1} \lambda_{l,r}\,\tilde{\mathbf{Z}}_r^{\mathrm{1d}}
\end{aligned} \tag{9-1}
$$

Here, $F_0$ and $C_0$ are initial frequency bins and channels, $D_{\mathrm{1d}}$ is the constant flattened dimension, and $\lambda_{l,r}$ weights cross-scale skip connections. Fine shallow formants and deep global cues add directly without extra projections. `ReDimNet2` extends reshaping along time pooling as well, keeping discrimination steady from `1 s` wake-words up to `10 s` meeting turns.

> **Failure Boundary**: When active speech drops below `0.8 s` or narrowband telephony cuts everything above `3.4 kHz`, deeper 2D/1D backbones alone cannot shrink within-speaker variance; teams must aggregate multiple utterances or front-load self-supervised `WavLM` (`arXiv:2110.13900`).

<a name="sec-9-1-2"></a>

### 9.1.2 AAM-Softmax (ArcFace) Hypersphere Margin and Train/Inference Decoupling

Plain classification Softmax only requires samples to sit on the right side of a hyperplane, leaving loose clusters near the boundary that overlap badly on unseen enrolled users. **AAM-Softmax (`ArcFace`, `arXiv:1801.07698`)** $L_2$-normalizes both embeddings $\mathbf{e}_i$ and class prototypes $\mathbf{w}_j$ onto the unit hypersphere. It then adds an angular penalty $m > 0$ (typically `0.2 rad` $\approx 11.5^\circ$) to the true class angle $\theta_{i,y_i}$, scales by radius $s \in [16, 32]$, and attaches a monotonic linear tail when $\theta + m > \pi$ to prevent gradient reversal:

$$
\begin{aligned}
\theta_{i,j} &= \arccos\!\bigl(\mathrm{clip}(\hat{\mathbf{w}}_j^\top \hat{\mathbf{e}}_i,\,-1+\epsilon,\,1-\epsilon)\bigr), \\
\phi(\theta) &= \begin{cases}
\cos(\theta + m), & \text{if } \cos\theta \ge \cos(\pi - m), \\
\cos\theta - m\sin(\pi - m), & \text{otherwise},
\end{cases} \\
\mathcal{L}_{\mathrm{AAM}} &= -\frac{1}{N}\sum_{i=1}^{N} \ln \frac{\exp\!\bigl(s\,\phi(\theta_{i,y_i})\bigr)}{\exp\!\bigl(s\,\phi(\theta_{i,y_i})\bigr) + \sum_{j \ne y_i} \exp\!\bigl(s\cos\theta_{i,j}\bigr)}
\end{aligned} \tag{9-2}
$$

Here, $N$ is batch size, $\hat{\mathbf{e}}_i$ and $\hat{\mathbf{w}}_j$ are unit vectors, $s$ is hypersphere scale, and $m$ is additive angular margin. Setting $m = 0$ recovers plain cosine Softmax; with $m > 0$, even samples at $\theta \to 0$ experience residual pull from $\cos m < 1$, tightening clusters continuously.

![Figure 9-SVG-0: AAM-Softmax 2D unit-circle angular safety margin comparing zero-margin Softmax vs additive +m clustering](../figures_en/svg/svg_ch04_aam_softmax_hypersphere.svg)

*Figure 9-SVG-0 visualizes how adding $+m$ carves a clear angular buffer on the unit circle, compressing each speaker's recordings into a narrow sector.*

Verify the gradient pull on a 2D unit circle (matching [`codes/kernels/g16_speaker_aam_asnorm_eer.py`](../codes/kernels/g16_speaker_aam_asnorm_eer.py)): set orthogonal prototypes $\hat{\mathbf{w}}_0=[1,0]^\top, \hat{\mathbf{w}}_1=[0,1]^\top$ with $s=16.0, m=0.2\ \mathrm{rad}$. Sample 0 belongs to class 0 at angular offset $30^\circ$, and Sample 1 belongs to class 1 at angular offset $15^\circ$:

| Calculation Step ($s=16.0$) | Sample 0 (Class 0, offset $30^\circ$) | Sample 1 (Class 1, offset $15^\circ$) | Batch Mean Loss |
|---|---:|---:|---:|
| **Zero-margin cosines** $(\cos\theta_{i,y_i},\ \cos\theta_{i,\bar{y}_i})$ | `(0.8660, 0.5000)` | `(0.9659, 0.2588)` | — |
| **Zero-margin logit gap** $s(\cos\theta_{i,y_i}-\cos\theta_{i,\bar{y}_i})$ | `+5.8564` | `+11.3137` | **`0.00143`** |
| **True-class cosine after $m=0.2\ \mathrm{rad}$** | `0.7494` | `0.8953` | — |
| **AAM logit gap** $s(\phi(\theta_{i,y_i})-\cos\theta_{i,\bar{y}_i})$ | **`+3.9908`** | **`+10.1829`** | **`0.00918`** (up **`6.4×`**) |

Without a margin, Sample 0 sits $30^\circ$ off center yet already incurs near-zero loss, stalling gradients. Adding `0.2 rad` raises mean loss `6.4×`, restoring strong pull toward the prototype. In deployment, keep training and inference strictly decoupled: **during training** on `VoxCeleb2` (`arXiv:1806.05622`) or `CN-Celeb` (`arXiv:1911.01799`), head $\mathbf{W}$ carves hypersphere geometry; **at open-set inference**, discard $\mathbf{W}$ completely and compare unit embeddings $\hat{\mathbf{e}}$ by cosine similarity followed by cohort normalization and `dev`-calibrated thresholding.

<a name="sec-9-1-3"></a>

### 9.1.3 AS-Norm Score Normalization, the EER Trap, and `minDCF / actDCF` Calibration

Cross-microphone trials suffer from speaker- and channel-dependent baseline drift: deep resonant voices score high against nearly every impostor, whereas reverberant genuine trials score low, breaking any fixed raw threshold. **Adaptive Symmetric Normalization (AS-Norm)** keeps a diverse offline imposter cohort and averages two z-scores computed from each side's **Top-$K$** closest hard impostors:

$$
z_e = \frac{s_{\mathrm{raw}}(e, t) - \mu_e}{\sigma_e}, \qquad
z_t = \frac{s_{\mathrm{raw}}(e, t) - \mu_t}{\sigma_t}, \qquad
s_{\mathrm{AS}}(e, t) = \frac{1}{2}\bigl(z_e + z_t\bigr) \tag{9-3}
$$

Here, $s_{\mathrm{raw}}(e, t) = \hat{\mathbf{e}}_e^\top \hat{\mathbf{e}}_t$ is raw cosine similarity, and $(\mu_e, \sigma_e)$ and $(\mu_t, \sigma_t)$ are population means and standard deviations over each side's Top-$K$ cohort matches. Why normalize both sides symmetrically? One-sided `Z-Norm` (enrollment only) or `T-Norm` (test only) corrects just half the mismatch: enrolling on a quiet phone and verifying over a noisy car hands-free mic shrinks test-side variance sharply. Averaging $z_e$ and $z_t$ aligns both enrollment bias and live channel distortion onto one scale while Top-$K$ filtering prevents irrelevant opposite-gender voices from diluting the local boundary.

Hand-check with `g16`: let $s_{\mathrm{raw}} = 0.80$ and $K = 2$. Enrollment cohort scores `[-0.20, -0.10, 0.00, 0.40]` give Top-2 `[0.00, 0.40]` ($\mu_e=0.20, \sigma_e=0.20 \Rightarrow z_e=3.0$). Test cohort scores `[-0.10, 0.10, 0.30, 0.50]` give Top-2 `[0.30, 0.50]` ($\mu_t=0.40, \sigma_t=0.10 \Rightarrow z_t=4.0$). Their average yields $s_{\mathrm{AS}} = \mathbf{3.5}$ exactly, and $(\mu_e, \sigma_e)$ caches once at enrollment for zero online overhead.

Real decision cost at threshold $\eta$ (accept if score $\ge \eta$) depends on target prior $P_{\mathrm{tgt}}$, miss cost $C_{\mathrm{miss}}$, and false-accept cost $C_{\mathrm{fa}}$. NIST normalized detection cost $\mathrm{DCF}_{\mathrm{norm}}$ divides raw expected cost by the trivial reject-all/accept-all baseline $C_{\mathrm{def}} = \min(C_{\mathrm{miss}} P_{\mathrm{tgt}}, C_{\mathrm{fa}}(1 - P_{\mathrm{tgt}}))$:

$$
\begin{aligned}
P_{\mathrm{miss}}(\eta) &= \frac{\lvert\{s \in \mathcal{S}_{\mathrm{tgt}} : s < \eta\}\rvert}{\lvert\mathcal{S}_{\mathrm{tgt}}\rvert}, \qquad
P_{\mathrm{fa}}(\eta) = \frac{\lvert\{s \in \mathcal{S}_{\mathrm{non}} : s \ge \eta\}\rvert}{\lvert\mathcal{S}_{\mathrm{non}}\rvert}, \\
\mathrm{DCF}_{\mathrm{norm}}(\eta) &= \frac{C_{\mathrm{miss}}\, P_{\mathrm{tgt}}\, P_{\mathrm{miss}}(\eta) + C_{\mathrm{fa}}\,(1 - P_{\mathrm{tgt}})\, P_{\mathrm{fa}}(\eta)}{\min\!\bigl(C_{\mathrm{miss}} P_{\mathrm{tgt}},\; C_{\mathrm{fa}}(1 - P_{\mathrm{tgt}})\bigr)}, \qquad
\mathrm{minDCF} = \min_{\eta}\,\mathrm{DCF}_{\mathrm{norm}}(\eta)
\end{aligned} \tag{9-4}
$$

Here, $\mathcal{S}_{\mathrm{tgt}}$ and $\mathcal{S}_{\mathrm{non}}$ are target and impostor trial score sets, and any threshold with $\mathrm{DCF}_{\mathrm{norm}} \ge 1.0$ performs worse than turning off verification and rejecting everyone. Sweeping 4 genuine scores `[0.4, 0.6, 0.8, 0.9]` against 4 impostor scores `[0.1, 0.2, 0.3, 0.5]` with $C_{\mathrm{miss}} = C_{\mathrm{fa}} = 1.0$ and $P_{\mathrm{tgt}} = 0.2$ (impostors 4× more likely, $C_{\mathrm{def}} = 0.2$, so $\mathrm{DCF}_{\mathrm{norm}} = P_{\mathrm{miss}} + 4 P_{\mathrm{fa}}$) exposes why deploying at `EER` fails:

| Threshold $\eta$ | Miss Rate $P_{\mathrm{miss}}$ | False-Accept $P_{\mathrm{fa}}$ | $\mathrm{DCF}_{\mathrm{norm}} = P_{\mathrm{miss}} + 4 P_{\mathrm{fa}}$ | Engineering Diagnosis |
|---:|---:|---:|---:|---|
| `0.35` | `0.00` (`0/4`) | `0.25` (`1/4`) | `1.00` | Ties blind reject-all |
| **`0.45` (`EER` point)** | **`0.25`** (`1/4`) | **`0.25`** (`1/4`) | **`1.25`** (worse than reject-all!) | **False-accept cost explodes at `EER=25%`** |
| **`0.55` (`minDCF` point)** | **`0.25`** (`1/4`) | **`0.00`** (`0/4`) | **`0.25`** (optimal minimum) | Raising $\eta$ by `0.10` zeroes impostors, cutting cost `5×` |
| `0.70` | `0.50` (`2/4`) | `0.00` (`0/4`) | `0.50` | Doubles genuine rejections |
| `1.90` (reject-all) | `1.00` (`4/4`) | `0.00` (`0/4`) | `1.00` | Trivial default floor |

In banking fraud defense ($P_{\mathrm{tgt}} = 0.01$, weighting false accepts `99×`), shipping an `EER` threshold causes severe security breaches. Release gates must also separate **`minDCF`** (oracle lower bound swept after seeing test scores) from **`actDCF`** (evaluating a blind test set with threshold $\eta_{\mathrm{dev}}$ frozen on an independent in-domain `dev` set). Standard calibration fits logistic regression on `dev` to map `AS-Norm` scores into calibrated log-likelihood ratios $\mathrm{LLR} = a\,s_{\mathrm{AS}} + b$, then applies the theoretical Bayes threshold $\eta_{\mathrm{Bayes}} = -\ln\frac{C_{\mathrm{miss}} P_{\mathrm{tgt}}}{C_{\mathrm{fa}}(1-P_{\mathrm{tgt}})}$. If hardware swaps shift scores, `minDCF` stays flat while `actDCF` spikes immediately. Remember also that speaker verification only tests voice similarity and must pair with Vol.4 anti-spoofing against replay and voice-cloning attacks. Run `.venv/bin/python codes/kernels/g16_speaker_aam_asnorm_eer.py` to reproduce every number above.

---

<a name="sec-9-2"></a>

## 9.2 Speaker Diarization: Powerset, DiariZen, Sortformer, and `cpWER / DER`

Place a table mic in an hour-long meeting with unknown participants and no enrolled voiceprints, and the system must automatically segment **"who spoke when"**—the task of **speaker diarization**.

<a name="sec-9-2-1"></a>

### 9.2.1 Overlap Floors in Classic Clustering and 7-Class `Powerset` Encoding

Modular "VAD + sliding embeddings + clustering" assigns at most one speaker per frame, creating a hard overlap miss floor. If two talkers each speak 60 frames with 20 frames overlapping (`120` total speaker-active frames), even perfect single-talker labeling hits a `20 / 120 = 16.7%` miss floor. End-to-end **`EEND`** (`arXiv:1909.05952`, `1909.06247`) handles overlaps naturally via multi-label Sigmoid outputs and Permutation-Invariant Training (PIT), but demands careful per-channel threshold tuning without hard concurrency bounds.

**`Powerset` mutually exclusive encoding** (Plaquet & Bredin, Interspeech 2023; deployed in `pyannote.audio` `arXiv:1911.01255` and `DiariZen`) observes that inside a `5–10 s` local window, active speakers rarely exceed $S = 3$ with at most $K = 2$ simultaneous talkers. All legal states form $C = \sum_{k=0}^{2}\binom{3}{k} = \mathbf{7}$ mutually exclusive classes solved by standard single-label Softmax:

| Powerset Class $c$ | Active Speaker Set | Map Row $\mathbf{M}_{\mathrm{pow}}[c, :]$ | Frame State | Extract Voiceprint? (Pure Mask) |
|---:|---|---|---|---:|
| `0` | $\varnothing$ (silence) | `[0, 0, 0]` | Silence / pure noise | No |
| **`1`** | `{0}` (spk-0 only) | `[1, 0, 0]` | **Pure single-talker frame** | **Yes (extract spk-0)** |
| **`2`** | `{1}` (spk-1 only) | `[0, 1, 0]` | **Pure single-talker frame** | **Yes (extract spk-1)** |
| **`3`** | `{2}` (spk-2 only) | `[0, 0, 1]` | **Pure single-talker frame** | **Yes (extract spk-2)** |
| `4` | `{0, 1}` (2-way overlap) | `[1, 1, 0]` | Overlapping speech | No (prevents blend pollution) |
| `5` | `{0, 2}` (2-way overlap) | `[1, 0, 1]` | Overlapping speech | No (prevents blend pollution) |
| `6` | `{1, 2}` (2-way overlap) | `[0, 1, 1]` | Overlapping speech | No (prevents blend pollution) |

At inference, `argmax` decodes hard activity with zero threshold tuning, multiplying by binary matrix $\mathbf{M}_{\mathrm{pow}} \in \{0,1\}^{7\times 3}$ yields soft marginals, and `c* ∈ {1, 2, 3}` produces a **pure single-talker mask** $m_t^{\mathrm{pure}}$ keeping overlapped frames out of embedding pooling:

$$
\begin{aligned}
c_t^* &= \arg\max_{c \in \{0,\dots,6\}} p_t(c), \qquad
\hat{\mathbf{y}}_t^{\mathrm{hard}} = \mathbf{M}_{\mathrm{pow}}[c_t^*, :] \in \{0, 1\}^{3}, \\
\hat{\mathbf{y}}_t^{\mathrm{soft}} &= \mathbf{p}_t^\top \mathbf{M}_{\mathrm{pow}} \in [0, 1]^{3}, \qquad
m_t^{\mathrm{pure}} = \mathbb{I}\!\bigl[c_t^* \in \{1, 2, 3\}\bigr]
\end{aligned} \tag{9-5}
$$

Here, $\mathbf{p}_t \in \Delta^6$ is the 7-class probability vector, and $\hat{\mathbf{y}}_t^{\mathrm{hard}}$ and $\hat{\mathbf{y}}_t^{\mathrm{soft}}$ are hard and soft speaker activities. Matching `g17`'s 4-frame check: on overlap frame 2 (`[0.01, 0.08, 0.07, 0.02, 0.76, 0.04, 0.02]`), spk-0 sums classes `{1,4,5}` to `0.88`, spk-1 sums `{2,4,6}` to `0.85`, and spk-2 sums `{3,5,6}` to `0.08`, while the 4-frame pure mask outputs `[False, True, False, True]` cleanly—blocking "ghost embeddings" from corrupting clustering.

Watch sliding-window edge effects in practice too. Local Powerset runs across long recordings with `5–10 s` windows stepping every `~1 s`. Before global clustering, adjacent overlapping windows align local speaker slots by maximum correlation and average soft marginals $\hat{\mathbf{y}}_t^{\mathrm{soft}}$ to smooth boundary jitter, while still restricting embedding extraction strictly to high-confidence pure single-talker frames (`c* ∈ {1, 2, 3}`).

![Figure 106: Three paradigms for overlapped multi-talker ASR and diarization: PIT, SOT, and Sortformer/Powerset](../figures_en/fig106_concept_sot_pit_diarization.png)

*Figure 106 contrasts how PIT (permutation-invariant multi-channel separation), SOT (onset-ordered serialization for LLMs), and Powerset/Sortformer (exclusive state encoding or arrival-time ordering) handle a 4-second two-talker barge-in.*

<a name="sec-9-2-2"></a>

### 9.2.2 `DiariZen` Four-Step Loop: WavLM `s80` Pruning, Pure Embeddings, and VBx Clustering

Because local windows are independent and cap at 3 talkers, multi-minute meetings need global stitching. **`DiariZen`** (Han, Landini et al., BUT, `arXiv:2409.09408`) sets the open high-accuracy benchmark across `AMI`, `DIHARD III` (`arXiv:2012.01477`), and `AISHELL-4` (`arXiv:2104.03603`) via four tightly linked stages:

1. **Weighted 25-Layer WavLM Aggregation**: Learnable Softmax weights $v_m$ blend all 25 layers of overlap-pretrained `WavLM Large`—combining shallow timbre with deep turn context—into a compact Conformer emitting 7-class Powerset probabilities.
2. **`s80` First-Order Taylor 80% Structured Pruning and KL Distillation**: Ranking attention heads and FFN channels by first-order Taylor importance $\mathcal{I}(\theta_g)$ prunes 80% of parameters while frame-wise KL and hidden-state distillation from the full teacher slash VRAM and latency:

$$
\mathbf{H}_{\mathrm{agg}} = \sum_{m=0}^{24} \frac{\exp(v_m)}{\sum_{r=0}^{24} \exp(v_r)}\,\mathbf{H}^{(m)}, \qquad
\mathcal{I}(\theta_g) = \left\lvert \theta_g \cdot \frac{\partial \mathcal{L}_{\mathrm{task}}}{\partial \theta_g} \right\rvert \tag{9-6}
$$

Here, $\mathbf{H}^{(m)}$ is WavLM layer-$m$ frame features, $v_m$ is the learnable layer logit, and $\mathcal{I}(\theta_g)$ scores parameter group $g$ for structured pruning.

3. **Pure Single-Talker Embedding Extraction**: Applying Equation `(9-5)`'s `c* ∈ {1, 2, 3}` mask feeds strictly non-overlapping frames into `WeSpeaker` or `ReDimNet2`.
4. **AHC Seeding and VBx Variational-Bayes HMM Global Clustering**: Agglomerative clustering initializes clusters before VBx (Landini et al., CSL 2022) merges speakers across the full session beyond the 3-talker local cap. Three physical knobs govern VBx: acoustic scale $F_A$ weights observations, speaker regularization $F_B$ penalizes phantom clusters, and self-loop probability $P_{\mathrm{loop}}$ enforces turn continuity before mapping overlapped frames to global IDs and exporting 10-column NIST **`RTTM`**.

Check the first three lines of `AMI_EN2002a` inside [`04_nist_diarization.rttm`](../assets/annotations/specimens/04_nist_diarization.rttm) and [`18_sot_sc_vs_rttm.txt`](../assets/annotations/specimens/18_sot_sc_vs_rttm.txt):

```text
# Columns: Type | File_ID | Chnl | Tbeg(s) | Tdur(s) | Ortho | Stype | Spk_Name | Conf | Slat
SPEAKER AMI_EN2002a 1 354.750 2.380 <NA> <NA> SPK_A <NA> <NA>
SPEAKER AMI_EN2002a 1 356.800 2.650 <NA> <NA> SPK_B <NA> <NA>
SPEAKER AMI_EN2002a 1 357.400 3.450 <NA> <NA> SPK_A <NA> <NA>
```

Line 1 covers `SPK_A` over `[354.750, 357.130] s`; line 2 shows `SPK_B` interrupting at `356.800 s` for a `330 ms` first overlap; line 3 shows `SPK_A` replying at `357.400 s` across `SPK_B` (until `359.450 s`) for a `2,050 ms` second overlap.

Compare this with **Serialized Output Training (SOT, `arXiv:2003.12687`)** and speaker-aware `SA-SOT` (`arXiv:2403.02010`) in the same specimen: SOT orders turns by onset separated by `<sc>`, avoiding multi-channel decoders while dropping millisecond bounds, whereas naive single-stream ASR drops the quieter voice and attributes `SPK_B`'s `"thirty thousand"` to `SPK_A`, flipping the meeting decision. Cite `DiariZen` directly via `arXiv:2409.09408` and BUT's official repo, and note that several pretrained weights carry `CC-BY-NC-4.0`—commercial pipelines should audit four-layer licenses or switch to `Streaming Sortformer v2/v2.1` or `pyannote 3.1`.

<a name="sec-9-2-3"></a>

### 9.2.3 `Streaming Sortformer`: Arrival Order and $O(1)$-Memory AOSC Cache Eviction

Offline VBx waits until a call finishes, whereas live diarization must output stable IDs every second with flat memory. NVIDIA **`Sortformer`** (`arXiv:2409.06656`) and **`Streaming Sortformer`** (`arXiv:2507.18446`) lock slots `spk-0..spk-3` strictly by **arrival order** (first-spoken order) using a hybrid **`0.5 PIL + 0.5 ATS`** objective that eliminates cross-window label swapping:

$$
\mathcal{L}_{\mathrm{Sortformer}} = 0.5\,\underbrace{\min_{\pi \in \mathfrak{S}_{S_{\max}}} \mathrm{BCE}\!\bigl(\hat{\mathbf{Y}},\, \mathbf{Y}_{\pi}\bigr)}_{\text{PIL (Permutation-Invariant)}} + 0.5\,\underbrace{\mathrm{BCE}\!\bigl(\hat{\mathbf{Y}},\, \mathbf{Y}_{\mathrm{arr}}\bigr)}_{\text{ATS (Arrival-Time Sorted)}} \tag{9-7}
$$

Here, $\hat{\mathbf{Y}} \in [0,1]^{T \times S_{\max}}$ holds frame-wise predicted speaker probabilities, $\mathbf{Y}_{\pi}$ permutes ground truth by $\pi$, and $\mathbf{Y}_{\mathrm{arr}}$ orders targets deterministically by first onset. Pure `ATS` oscillates heavily in early epochs before embeddings separate voices; blending `0.5 PIL` builds clean voice clusters rapidly while `0.5 ATS` anchors output slots into deterministic arrival order.

> **Original Paper Architecture Figure (Web/Local View Only, Excluded from Print PDF)**: [Figure PF-02: Streaming Sortformer three-segment architecture with AOSC arrival-order cache, FIFO queue, and input buffer (CC BY 4.0, arXiv:2507.18446 Fig. 1)](../figures/papers/tier2/PF-02.png).

*Figure PF-02 shows the constant-length context layout (Medennikov et al., 2025, `arXiv:2507.18446` Fig. 1, CC BY 4.0): incoming `1.04 s` chunks enter `Input Buffer`, flow through a `15 s` `FIFO Queue`, and compress into a `15 s` arrival-ordered `AOSC` cache on overflow.*

To lock self-attention memory at $O(1)$ (`31.04 s` total context regardless of session length), whenever frames pop from `FIFO` into a full `AOSC` cache, the cache prunes each speaker slot to its Top-$m_s$ frames ranked by **single-speaker exclusive purity score $u_t(s)$** (the joint log-probability that *only* speaker $s$ is active):

$$
\begin{aligned}
u_t(s) &= \ln p_{t,s} + \sum_{r \ne s} \ln(1 - p_{t,r})
        = \ln\frac{p_{t,s}}{1 - p_{t,s}} + \sum_{r=0}^{S_{\max}-1} \ln(1 - p_{t,r}), \\
\mathcal{C}_s^{\mathrm{new}} &= \mathrm{TopK}_{m_s}\!\bigl(\{t \in \mathcal{C}_s \cup \mathcal{F}_{\mathrm{pop}}\},\; \text{key}=u_t(s)\bigr), \qquad
\sum_{s=0}^{S_{\max}-1} m_s \le M_{\mathrm{cache}}
\end{aligned} \tag{9-8}
$$

Here, $S_{\max} = 4$ is the slot cap, $\mathcal{F}_{\mathrm{pop}}$ are popped FIFO frames, $m_s$ is speaker $s$'s frame quota, and $M_{\mathrm{cache}}$ is total cache capacity. Two frames illustrate its sharpness for `spk-0`: pure solo frame A `[0.92, 0.02, 0.01, 0.01]` gives $u_A(0) = \ln 0.92 + \ln 0.98 + 2\ln 0.99 \approx \mathbf{-0.124}$; overlapped frame B `[0.92, 0.88, 0.01, 0.01]` suffers $\ln(1 - 0.88) = \ln 0.12 \approx -2.120$, plummeting to $u_B(0) \approx \mathbf{-2.224}$. One concurrent talker docks `2.10` log units immediately, evicting overlapped frames automatically.

After pruning, cached frames reorder cleanly by `spk-0..spk-3` with brief silence spacers between slots so self-attention never fuses distinct voices. Even if `spk-0` stays quiet for half an hour and resumes speaking, their cleanest acoustic anchors remain at the left edge of the cache, keeping their live ID locked at slot `0`. Respect the **4-speaker ceiling**: meetings with more than 4 concurrent participants must fall back to Powerset + VBx or expanded-slot variants.

<a name="sec-9-2-4"></a>

### 9.2.4 Multi-Talker Evaluation Triad: `cpWER`, `tcpWER`, and Exact Three-Way `DER`

![Figure 9-SVG-1: Full speaker-intelligence stack spanning verification, Powerset/Sortformer diarization, and cocktail-party TSE](../figures_en/svg/svg_v3_v1_11_speaker_stack_tse.svg)

*Figure 9-SVG-1 connects §9.1–§9.3: verification defines identity coordinates on the left, diarization branches into offline `DiariZen + VBx` and live $O(1)$ `Streaming Sortformer` in the center, and TSE feeds `DER / tcpWER` auditing on the right.*

Both `MeetEval` (`arXiv:2307.11394`) `cpWER / tcpWER` and NIST `DER` find the optimal one-to-one speaker assignment $\pi^*$ via $O(S_{\max}^3)$ Hungarian matching (padding empty streams to $S_{\max}$ when counts differ):

$$
\begin{aligned}
\mathrm{cpWER} &= \frac{\min_{\pi} \sum_{r=1}^{S_{\max}} \mathrm{ED}\!\bigl(R_r,\, H_{\pi(r)}\bigr)}{\sum_{r} \lvert R_r\rvert}, \qquad
\mathrm{tcpWER}(\Delta) = \frac{\min_{\pi} \sum_{r=1}^{S_{\max}} \mathrm{ED}_{\Delta}\!\bigl(R_r,\, H_{\pi(r)}\bigr)}{\sum_{r} \lvert R_r\rvert}, \\
\mathrm{DER} &= \frac{\mathrm{MS} + \mathrm{FA} + \mathrm{SC}}{T_{\mathrm{ref}}}, \quad
\begin{cases}
\mathrm{MS} = \sum_t w_t \max(0,\, N_{\mathrm{ref},t} - N_{\mathrm{hyp},t}), \\
\mathrm{FA} = \sum_t w_t \max(0,\, N_{\mathrm{hyp},t} - N_{\mathrm{ref},t}), \\
\mathrm{SC} = \sum_t w_t \bigl(\min(N_{\mathrm{ref},t}, N_{\mathrm{hyp},t}) - N_{\mathrm{corr},t}\bigr), \\
T_{\mathrm{ref}} = \sum_t w_t N_{\mathrm{ref},t}
\end{cases}
\end{aligned} \tag{9-9}
$$

Here, $\mathrm{ED}_{\Delta}$ allows matching or substituting reference span $[r_s, r_e]$ with hypothesis span $[h_s, h_e]$ only when $\max(r_s, h_s) \le \min(r_e, h_e) + \Delta$ (otherwise splitting into 1 deletion + 1 insertion), $w_t$ is segment duration, and $N_{\mathrm{ref},t}, N_{\mathrm{hyp},t}, N_{\mathrm{corr},t}$ count reference, hypothesis, and correctly matched active speakers. Three exact integer checks (matching [`g17_powerset_diar_cpwer_der.py`](../codes/kernels/g17_powerset_diar_cpwer_der.py)) expose every scoring trap:

1. **Swapped Labels `cpWER = 25%`**: Ref `{A: ["hello","world"], B: ["good","morning"]}` vs Hyp `{spk0: ["good","evening"], spk1: ["hello","world"]}` matches `A <-> spk1` (`0` errors) and `B <-> spk0` (`1` error), giving `1 / 4 = 25%`.
2. **Monotonic Cross-Time Hallucination Trap**: Ref `{A: [("yes", 1.0 s), ("ok", 10.0 s)]}` vs Hyp `{spk0: [("yes", 1.2 s), ("ok", 25.0 s)]}`. Both timestamp streams increase strictly, yet `"ok"` drifted `15 s`: `cpWER` ignores time and reports a bogus **`0.0`**, while `tcpWER` ($\Delta = 5.0\ \mathrm{s}$) blocks alignment and records 1 deletion + 1 insertion = **`2 / 2 = 1.0 (100%)`**.
3. **Four 1 s Segments with 1 s Overlap (`DER = 75%`)**: As tabulated below, the 1 s overlap segment adds **`2 s`** to denominator $T_{\mathrm{ref}}$, while silence false alarms add `0 s` (which is why heavy false alarms can push `DER` past `100%`):

| Segment ($1\ \mathrm{s}$ each) | Ref Active | Hyp Active | $N_{\mathrm{ref}}$ | $N_{\mathrm{hyp}}$ | $N_{\mathrm{corr}}$ | `MS / FA / SC` Attribution |
|---|---|---|---:|---:|---:|---|
| Seg 0 `[0, 1) s` | `{A}` | `{A}` | `1` | `1` | `1` | `0 / 0 / 0` (exact match) |
| **Seg 1 `[1, 2) s` (overlap)** | **`{A, B}`** | `{A}` | **`2`** | `1` | `1` | **`MS = 1 s`** (denom gets 2 s!) |
| Seg 2 `[2, 3) s` | `{B}` | `{A}` | `1` | `1` | `0` | **`SC = 1 s`** (speaker confusion) |
| Seg 3 `[3, 4) s` | `{}` | `{B}` | `0` | `1` | `0` | **`FA = 1 s`** (false alarm) |
| **Total** | — | — | **$T_{\mathrm{ref}} = 4\ \mathrm{s}$** | `4 s` | `2 s` | $\mathrm{DER} = (1+1+1)/4 = \mathbf{75\%}$ |

Always declare overlap inclusion and `collar` settings across benchmarks such as `CHiME-8 DASR` (`arXiv:2407.16447`), `NOTSOFAR-1` (`arXiv:2401.08887`), and `SpeakerLM` (`arXiv:2508.06372`). Run `.venv/bin/python codes/kernels/g17_powerset_diar_cpwer_der.py` to reproduce all four demos, and listen (lower volume first; shared gain `0.996`) to our barge-in clips: male [`ch05_speaker_a_ref.wav`](../codes/chapters/ch05/audio/ch05_speaker_a_ref.wav), female [`ch05_speaker_b_ref.wav`](../codes/chapters/ch05/audio/ch05_speaker_b_ref.wav), overlapped mix [`ch05_overlap_two_talkers.wav`](../codes/chapters/ch05/audio/ch05_overlap_two_talkers.wav), and stereo [`duplex_bargein_yield_stereo.wav`](../assets/audio/v2/scenes/duplex_bargein_yield_stereo.wav).

---

<a name="sec-9-3"></a>

## 9.3 Cocktail-Party Speech Separation and Target-Speaker Extraction

Interactive voice devices often want the opposite of meeting transcripts: **pull out only the single active user from cocktail-party chatter and crush nearby voices and TV audio to zero**. Three core stacks serve this need: blind source separation (BSS), audio-only enrolled personalized enhancement (PSE), and zero-enrollment visually guided extraction (AV-TSE).

<a name="sec-9-3-1"></a>

### 9.3.1 Blind Source Separation Benchmarks: `MossFormer2` and `TF-GridNet`

Single-channel blind separation recovers $C$ clean waveforms from mixture $\mathbf{x} = \sum_{c=1}^{C}\mathbf{s}_c + \mathbf{n}$ without prior identity cues, evaluated primarily by **Scale-Invariant Signal-to-Distortion Ratio (`SI-SDR`)**:

$$
\mathbf{s}_{\mathrm{target}} = \frac{\langle \hat{\mathbf{s}}, \mathbf{s}\rangle}{\lVert \mathbf{s} \rVert_2^2}\,\mathbf{s}, \qquad
\mathbf{e}_{\mathrm{noise}} = \hat{\mathbf{s}} - \mathbf{s}_{\mathrm{target}}, \qquad
\mathrm{SI\text{-}SDR}(\hat{\mathbf{s}}, \mathbf{s}) = 10\log_{10}\frac{\lVert \mathbf{s}_{\mathrm{target}} \rVert_2^2}{\lVert \mathbf{e}_{\mathrm{noise}} \rVert_2^2} \tag{9-10}
$$

Here, $\mathbf{s}_{\mathrm{target}}$ is the optimal scaled projection of reference $\mathbf{s}$ onto estimate $\hat{\mathbf{s}}$, and $\mathbf{e}_{\mathrm{noise}}$ is residual distortion. A quick 2D vector check clarifies why `SI-SDR` ignores loudness yet penalizes phase/orthogonal noise: for $\mathbf{s} = [3, 4]$ ($\lVert \mathbf{s}\rVert_2^2 = 25$), doubling volume to $\hat{\mathbf{s}}_1 = [6, 8]$ leaves $\mathbf{e}_{\mathrm{noise}} = [0, 0]$ (`SI-SDR = +∞ dB`).

Add a small orthogonal disturbance instead, $\hat{\mathbf{s}}_2 = [3, 4] + [-0.4, 0.3] = [2.6, 4.3]$, and $\lVert \mathbf{e}_{\mathrm{noise}}\rVert_2^2 = 0.25$ yields `SI-SDR = 10 log10(25 / 0.25) = +20.0 dB`. Always check downstream ASR WER alongside `SI-SDR` (`arXiv:2201.06685` shows aggressive waveform optimization can introduce spectral artifacts that hurt recognition). Building on `Conv-TasNet` (`arXiv:1809.07454`), blind separation centers on two flagships:

**Time-Domain Flagship `MossFormer2`** (`arXiv:2312.11825`; note its paper figure and parts of its release carry **`CC BY-NC-SA 4.0`**, requiring commercial audit). Each repeated layer pairs a joint local-global `MossFormer Module` with an **RNN-free gated `Recurrent Module`**, capturing long pitch continuity and periodicity without sequential RNN bottlenecks.

![Figure PF-58: MossFormer vs MossFormer2 time-domain single-channel separation architectures (CC BY-NC-SA 4.0, arXiv:2312.11825 Fig. 1)](../figures/papers/tier1/PF-58.png)

*Figure PF-58 compares MossFormer (top) and MossFormer2 (bottom) (Zhao et al., 2023, `arXiv:2312.11825` Fig. 1, CC BY-NC-SA 4.0): each block chains an RNN-free `Recurrent Module` behind `MossFormer Module` with outer residuals before mask multiplication and decoding.*

**Complex Time-Frequency Flagship `TF-GridNet`** (`arXiv:2211.12433`, `CC BY 4.0`). Magnitude masks (IRM) reuse noisy mixture phase, hitting a phase-error ceiling at low SNR. `TF-GridNet` operates directly on real and imaginary STFT grids $(D, F, T)$ through three orthogonal scanning modules per block, restoring amplitude and phase jointly to lead reverberant noisy benchmarks `WHAM!` (`arXiv:1907.01160`) and `WHAMR!` (`arXiv:1910.10279`):

> **Original Paper Architecture Figure (Web/Local View Only, Excluded from Print PDF)**: [Figure PF-59: TF-GridNet intra-frame full-band, sub-band temporal, and cross-frame self-attention block (CC BY 4.0, arXiv:2211.12433 Fig. 2)](../figures/papers/tier2/PF-59.png).

*Figure PF-59 dissects one `TF-GridNet block × B` (Wang et al., 2022, `arXiv:2211.12433` Fig. 2, CC BY 4.0): intra-frame full-band scanning locks harmonic combs, sub-band temporal scanning strips reverb tails, and cross-frame self-attention tracks voiceprints across pauses before `Deconv2D` outputs complex spectra.*

Those three modules divide acoustic physics cleanly: intra-frame full-band scanning binds fundamental frequency and overtones so consonants stay with their vowels; sub-band temporal scanning strips narrowband reverberation decay; and cross-frame self-attention preserves speaker continuity across multi-second pauses. The table below contrasts four BSS baselines including lightweight frequency-split `TIGER` (`arXiv:2410.01469`):

| BSS Architecture | Signal Domain | Long-Range Mechanism | Streaming Adaptation | Role and Licensing Note |
|---|---|---|---|---|
| **`Conv-TasNet`** (`1809.07454`) | Learned short time windows | Dilated depthwise 1D convs | Low (causal padding) | Lightweight baseline; limited in heavy reverb |
| **`MossFormer2`** (`2312.11825`) | Time-domain encoder features | Joint attention + RNN-free recurrent module | Medium (chunked causal mask) | High-fidelity time-domain BSS; note `CC BY-NC-SA 4.0` |
| **`TF-GridNet`** (`2211.12433`) | Complex STFT grid | Full-band + sub-band + cross-frame attention | High (dense global compute) | Reverberant offline accuracy leader and teacher (`CC BY 4.0`) |
| **`TIGER`** (`2410.01469`) | Band-split complex spectra | Band compression + lightweight TF attention | Low-medium (low MACs) | Compute-constrained server and edge separation |

Blind separation still carries two inherent hurdles: it must know source count $C$ ahead of time and still cannot tell which output track belongs to the target user. **Target-Speaker Extraction (TSE)** bypasses both limits using a conditioning cue.

<a name="sec-9-3-2"></a>

### 9.3.2 Audio-Only Personalized Enhancement (PSE): FiLM, Block-Causal KV, and Silence-Aware Loss

Audio-only **PSE** enrolls `3–5 s` of the user's voice into embedding $\mathbf{e}_{\mathrm{tgt}}$ and conditions a streaming extractor to output only that talker. **Zero-initialized residual FiLM** (Perez et al., AAAI 2018) provides the cleanest conditioning path:

$$
\tilde{\mathbf{H}} = \bigl(\mathbf{1} + \boldsymbol{\gamma}(\mathbf{e}_{\mathrm{tgt}})\bigr) \odot \mathbf{H} + \boldsymbol{\beta}(\mathbf{e}_{\mathrm{tgt}}), \qquad
\boldsymbol{\gamma}_0 = \mathbf{0},\quad \boldsymbol{\beta}_0 = \mathbf{0} \implies \tilde{\mathbf{H}}_0 = \mathbf{H} \tag{9-11}
$$

Here, $\mathbf{H} \in \mathbb{R}^{C\times T}$ is an intermediate feature map and $\odot$ broadcasts channel-wise multiplication. Zero-initializing $\boldsymbol{\gamma}_0, \boldsymbol{\beta}_0$ preserves an exact identity map at step 0 without disturbing pretrained denoising, adds **zero sequence length**, and precomputes constant vectors offline for native compatibility with **block-causal UDiT streaming KV caches**. When finer enrollment phonetics matter, teams choose frame-level `Cross-Attention` or read-only **block-causal static prefix KV**:

| Conditioning Mechanism | Sequence and Compute Profile | Block-Causal KV Compatibility | Best Fit and Trade-Off |
|---|---|---|---|
| **Identity-Init FiLM** | Zero sequence growth, near-zero per-channel cost | Native (offline constant vectors) | First choice for CPU edge and streaming UDiT; single vector loses fine detail |
| **Frame Cross-Attention** | Adds $O(T \cdot T_{\mathrm{enr}})$ compute per layer | Requires separate enrollment K/V store | Resists short/long-utterance drift; cost scales with enrollment length |
| **Block-Causal Static Prefix KV** | Fixed static prefix reused with zero recompute | Native to block-causal Transformer / UDiT | Deep interaction at bounded block latency; monitor positional extrapolation |

The deadliest production bug in cocktail-party PSE is **target-silence over-extraction**: the enrolled user is completely silent while a bystander or TV talks, yet the network warps the bystander into the user's timbre and feeds phantom speech to ASR. The root cause hides in Equation `(9-10)`: when target truth $\mathbf{s} \equiv \mathbf{0}$, `SI-SDR` hits `0 / 0`, and standard two-talker corpora (`LibriMix`, `arXiv:2005.11262`) never teach the network to emit silence. Industrial PSE combines three defenses:

1. **Mix `15%–25%` Target-Silent Negative Examples per Batch**: Pair interference-only audio (bystanders, TV, noise) with unrelated enrollment voiceprints and all-zero targets.
2. **Switch to Dual-Branch Silence-Aware Loss**: Optimize `SI-SDR` plus multi-resolution complex spectral loss whenever the target speaks, and automatically switch to absolute energy suppression anchored to mixture floor $\tau_{\mathrm{sil}} \in [10^{-4}, 10^{-3}]$ whenever the target is silent:

$$
\mathcal{L}_{\mathrm{PSE}}(\hat{\mathbf{s}}, \mathbf{s}, \mathbf{x}) =
\begin{cases}
-\,\mathrm{SI\text{-}SDR}(\hat{\mathbf{s}}, \mathbf{s}) + \lambda_{\mathrm{spec}}\,\mathcal{L}_{\mathrm{MR\text{-}STFT}}(\hat{\mathbf{s}}, \mathbf{s}), & \text{if } \lVert \mathbf{s} \rVert_2^2 > \varepsilon_{\mathrm{act}}, \\
10\log_{10}\!\Bigl(\lVert \hat{\mathbf{s}} \rVert_2^2 + \tau_{\mathrm{sil}}\,\lVert \mathbf{x} \rVert_2^2 + \epsilon\Bigr) - 10\log_{10}\!\bigl(\tau_{\mathrm{sil}}\,\lVert \mathbf{x} \rVert_2^2 + \epsilon\bigr), & \text{otherwise}
\end{cases} \tag{9-12}
$$

Here, $\varepsilon_{\mathrm{act}}$ is the target-activity energy threshold, $\lambda_{\mathrm{spec}}$ weights spectral loss, and $\tau_{\mathrm{sil}}$ prevents gradient blow-up near zero so silence loss drops smoothly to `0` as $\hat{\mathbf{s}} \to \mathbf{0}$.

3. **Gate Releases on Non-Target Rejection Tests and Add Silence Gating**: Never judge PSE by overlapped `SI-SDRi` alone—verify `> 25–35 dB` non-target suppression and zero ASR false wake-ups. Check the math on two channels with amplitude `10` each: while speaking, FiLM applies $1+\boldsymbol{\gamma}=[2,0]$ to output `20` target and `0` interferer; while silent, even if the separator leaks amplitude `2` (`14 dB` suppression), cascading a smooth closed-lip gate $g_{\mathrm{gate}}=0.05$ drives residual leakage down to `0.1` (**`40 dB`** total suppression). In live streaming UDiT deployments, enforce fixed block commit contracts (committing only causally completed frames while reusing past block KV read-only) and cascade "spatial beamforming first, voiceprint PSE second" on multi-mic devices.

**Real-Bench TSE and Cross-Style Speaker Listening Bench (`rb_t9`, 7 clips, shared export gain `0.591107`, Public Domain Mark 1.0)**. Lower playback volume first and audition the full matched-gain set covering enrollment, two- and three-talker mixtures, sample-aligned ground truth, long-window speaker transitions, and cross-accent controls:

| Audio Clip Link | Duration | Real Acoustic and Speaker Condition | Extraction and Voiceprint Listening Focus |
|---|---:|---|---|
| [rb_t9_01_tse_enroll_target_zh.ogg](../assets/audio/real_bench/part2/rb_t9_01_tse_enroll_target_zh.ogg) | `3.61 s` | TSE triplet (1/3): clean Mandarin female enrollment anchor | Clean target timbre and pitch enrollment cue |
| [rb_t9_02_tse_mixture_2spk_0db.ogg](../assets/audio/real_bench/part2/rb_t9_02_tse_mixture_2spk_0db.ogg) | `4.01 s` | TSE triplet (2/3): `0 dB SIR` two-speaker overlap mixture | Equal-energy linear mix of target female and male interferer |
| [rb_t9_03_tse_clean_target_gt.ogg](../assets/audio/real_bench/part2/rb_t9_03_tse_clean_target_gt.ogg) | `4.01 s` | TSE triplet (3/3): sample-aligned clean target ground truth | Phase-aligned to `rb_t9_02` for direct A/B and `SI-SDR` reference |
| [rb_t9_04_tse_mixture_3spk_cafe.ogg](../assets/audio/real_bench/part2/rb_t9_04_tse_mixture_3spk_cafe.ogg) | `4.01 s` | TSE stress test: 3-speaker cocktail party + cafe babble | Target mixed with two talkers (`+2/+4 dB SIR`) and `+12 dB` babble |
| [rb_t9_05_long_window_boundary_6s.ogg](../assets/audio/real_bench/part2/rb_t9_05_long_window_boundary_6s.ogg) | `6.41 s` | Long-window boundary: `6.4 s` stream shifting speaker at `4.4 s` | Tests chunked streaming boundary tracking without speaker bleed |
| [rb_t9_06_cross_accent_en_speaker_a.ogg](../assets/audio/real_bench/part2/rb_t9_06_cross_accent_en_speaker_a.ogg) | `4.20 s` | Cross-style English speaker A: formal British narration (~$122\ \mathrm{Hz}$) | Articulated low-pitch speaker control A |
| [rb_t9_07_cross_accent_en_speaker_b.ogg](../assets/audio/real_bench/part2/rb_t9_07_cross_accent_en_speaker_b.ogg) | `4.65 s` | Cross-style English speaker B: conversational US speech with pauses | Natural breaths and cadence paired with A for accent robustness |

<a name="sec-9-3-3"></a>

### 9.3.3 Zero-Enrollment Visually Guided `AV-TSE`: 25 fps Clock Grid and Four-State Closed-Lip Gating

When walk-up visitors have no enrolled voiceprint or two same-gender speakers sit side by side, camera-equipped devices turn to **zero-enrollment visually guided `AV-TSE`** (pioneered by `Looking to Listen`, `arXiv:1804.03619`). Strictly causal audio-visual streaming starts from an exact **`25 fps` zero-drift integer clock grid**:

$$
T_v = \frac{1}{25\ \mathrm{fps}} = 40\ \mathrm{ms}, \qquad
N_{\mathrm{samp}} = \frac{16{,}000\ \mathrm{Hz}}{25\ \mathrm{fps}} = 640\ \mathrm{samples/frame}, \qquad
K_{\mathrm{stft}} = \frac{100\ \mathrm{Hz}}{25\ \mathrm{fps}} = 4\ \mathrm{STFT\ frames/video\ frame} \tag{9-13}
$$

Here, $T_v$ is video frame duration, $N_{\mathrm{samp}}$ is exact `16 kHz` audio samples per frame, and $K_{\mathrm{stft}}$ is the integer alignment ratio against `10 ms`-hop STFT frames. Unlike `30 fps` (`533.33...` fractional samples causing cumulative jitter), `25 fps` locks audio and video on an exact integer tree.

A pure-CPU causal front-end couples **`SCRFD`** (millisecond face and lip detection), **causal `LR-ASD`** (`40 ms` active-speaker probability $p_{\mathrm{asd}}$), and a low-latency neural VAD ($p_{\mathrm{vad}}$, filtering silent chewing) to drive a **two-level, four-state closed-lip mute gate**. Keep one strict licensing red line front and center: open research prototypes often wire **`TEN-VAD`**, which carries **`L08` non-OSI restrictions explicitly prohibiting terminal/edge-device deployment and prohibiting competition with Agora**. For commercial tablets, in-vehicle head units, or embedded hardware production, **you must replace `TEN-VAD` with `Silero VAD` (MIT) or `FireRedVAD` (Apache-2.0)**.

| State Node | Transition Trigger | Output Gain Policy | Engineering Pain Solved |
|---|---|---|---|
| **`IDLE`** | No face detected or target quiet | Muted output (gate closed) | Stops background chatter wake-ups |
| **`LOCKED_SPEAKING`** | Causal `LR-ASD` + VAD dual confirmation | `0 dB` pass-through + rolling acoustic buffer | Zero-enrollment lock onto on-screen talker |
| **`OCCLUDED_HOLD`** | Looking down to write, hand over mouth, head turn | Holds **`1.5 s` occlusion bridge** while VAD stays active | Prevents chopping sentences during note-taking |
| **`SILENT_GATED`** | Confirmed closed lips or `> 1.5 s` occlusion mismatch | Smooth **`-40 dB`** attenuation before returning to `IDLE` | Cuts bystander bleed the instant target closes lips |

```text
 [IDLE] --(LR-ASD & VAD Dual Active)--> [LOCKED_SPEAKING] --(Look-Down/Hand/Exit)--> [OCCLUDED_HOLD]
 (Mute)                                   |    ^    (0 dB Pass)                        |  (Hold 1.5 s)
   ^                                      |    +------(Face Returns + Lip Sync)--------+       |
   |                                      |(Confirmed Closed Lips + Debounce)   (Timeout 1.5 s / Mismatch)
   |                                      v                                                    |
   +----(Smooth Cosine Fade-Out)--- [SILENT_GATED (-40 dB Deep Attenuation)] <-----------------+
```

Every transition uses dual-threshold hysteresis—for example, `3` consecutive frames (`120 ms`) to enter `LOCKED_SPEAKING` and `4` frames (`160 ms`) to drop into `SILENT_GATED` with a `15–20 ms` cosine fade envelope—preventing single-frame detector flicker from clicking audibly.

![Figure 9-SVG-2: Cocktail-party table filter contrasting audio-only PSE, zero-enrollment AV-TSE four-state gating, and overlap separation](../figures_en/svg/svg_v3_v1_12_cocktail_table_filter.svg)

*Figure 9-SVG-2 contrasts audio-only PSE (FiLM / block-causal KV + silence-aware loss) against zero-enrollment `25 fps` four-state closed-lip gating (`1.5 s` occlusion hold and `-40 dB` mute).*

> **Honest Engineering Boundary (State-Gating Engine vs End-to-End AV Separation)**: Distinguish these two systems sharply. A **pure-CPU state-detection and silence-gating engine** (`SCRFD + causal LR-ASD + neural VAD + four-state gate`, replacing `L08`-restricted `TEN-VAD` with `Silero VAD` or `FireRedVAD` on commercial edge devices) runs ultra-cheaply, crushes bystander bleed by `-40 dB` whenever the target closes their lips, and bridges `1.5 s` look-downs—yet because it contains no complex spectral separator, **a scalar gain cannot strip a bystander speaking during the exact same second inside `LOCKED_SPEAKING`**. Resolving same-second overlap requires cascading an **end-to-end AV separation backbone** (such as causal lightweight `TF-GridNet` or AV-UDiT) behind the gate: gating controls on/off, separation clears concurrent overlap.

---

<a name="sec-9-4"></a>

## 9.4 Audio-Visual Lip-Reading Fusion (AVSR) for Severe Noise

When road noise or cafe babble reaches `0 dB` to `-5 dB`, or a user whispers without vocal-fold vibration ($f_0 = 0$), microphone spectra alone break down. Fusing `25 fps` lip imagery directly into the speech recognizer—**Audio-Visual Speech Recognition (AVSR)**—provides the ultimate anti-noise defense.

<a name="sec-9-4-1"></a>

### 9.4.1 Viseme Homophene Ceiling and 25 fps Lip-ROI Diagnostic Specimens

Why can pure silent lip-reading never replace sound completely? Articulatory anatomy enforces a **many-to-one viseme collapse**: cameras see outer lip closure and jaw opening, yet cannot see hidden vocal-fold voicing in the larynx or velum nasal coupling behind the teeth (classic deep lip-reading analysis in `arXiv:1806.06053`). Three homophene groups illustrate this physical ceiling:

| Articulation Place | Visible Lip Geometry (Camera Sees) | Phonemes Collapsing to One Viseme | Hidden Acoustic Cue (Camera Cannot See) |
|---|---|---|---|
| **Bilabial** | Complete upper/lower lip closure and release | English `/p, b, m/`; Mandarin `b, p, m` | Voicing vibration, aspiration strength, nasal airflow |
| **Labiodental** | Upper teeth lightly grazing lower lip | English `/f, v/`; Mandarin `f` | Periodic vocal-fold voicing |
| **Alveolar and Velar** | Slightly parted lips; tongue hidden behind teeth | English `/t, d, n, l/` and `/k, g/` | Tongue constriction, aspiration length, nasal formants |

Because of viseme ambiguity, pure lip-reading hits an irreducible error floor in total silence. Let $\gamma$ denote acoustic SNR, $p_{\mathrm{exc}}(\gamma) = \bigl[1 + \exp(\beta_{\mathrm{snr}}(\gamma - \gamma_0))\bigr]^{-1}$ the logistic degradation curve, $p_{a0}$ clean-audio WER, and $p_{\mathrm{vis}}$ the visual homophene floor (`~25%–36%`). Audio-only WER, fused AVSR WER, and effective SNR gain satisfy:

$$
\begin{aligned}
\mathrm{WER}_{\mathrm{A}}(\gamma) &= p_{a0} + (1 - p_{a0})\,p_{\mathrm{exc}}(\gamma), \qquad
\mathrm{WER}_{\mathrm{AV}}(\gamma) = p_{a0} + (p_{\mathrm{vis}} - p_{a0})\,p_{\mathrm{exc}}(\gamma), \\
\Delta\mathrm{SNR}_{\mathrm{eff}}(e^*) &= \frac{1}{\beta_{\mathrm{snr}}}\ln\frac{1 - e^*}{p_{\mathrm{vis}} - e^*}, \qquad e^* \in (p_{a0},\, p_{\mathrm{vis}})
\end{aligned} \tag{9-14}
$$

Here, $\gamma_0$ and $\beta_{\mathrm{snr}}$ set the degradation midpoint and slope. Plugging in $p_{a0}=0.03, p_{\mathrm{vis}}=0.36, \gamma_0=-2\ \mathrm{dB}, \beta_{\mathrm{snr}}=0.30$ shows the synergy: silent lip-reading stalls at `36%`, yet in heavy noise audio still carries low-frequency voicing while video clearly reveals lip closure—**orthogonal errors cancel**, buying **`+5.36 dB`** effective SNR gain at $e^*=0.20$ and cutting `0 dB` Babble WER by more than half.

Inspecting three extreme stress cases in [`assets/annotations/specimens/20_avsr_25fps_lip_roi.json`](../assets/annotations/specimens/20_avsr_25fps_lip_roi.json) verifies both recovery gains and hijack protection:

| Specimen ID and Regime | Acoustic and Sync State | Audio-Only Outcome | `25 fps` Lip-ROI Fusion Diagnosis |
|---|---|---|---|
| **`aishell6_whisper_0042`** (Mandarin whisper) | $f_0 = 0$, `-28.4 dBFS`, `0 ms` offset | Energy VAD misses entire utterance | Lip opening `0.22–0.41` + ASD `0.88–0.96` rescues full text |
| **`lrs3_babble_neg5db_0088`** (`-5 dB` Babble) | `MUSAN` multi-talker babble, `0 ms` offset | Audio-only WER surges to **`42.9%`** | AVSR slashes WER to **`7.1%`** (`35.8`-point drop) |
| **`avhbench_conflict_0119`** (Off-screen voice conflict) | **`+240 ms`** desync (outside `[-45,+125] ms`), mouth ratio `0.04` | Off-screen speaker B confirms an order | Dual desync + still-lip alarm blocks hijacking onto on-screen person A |

Never evaluate AVSR solely on clean `LRS3-TED` (`arXiv:1809.00496`); always test across `MUSAN` (`arXiv:1510.08484`) `-5 / 0 / +5 / +10 dB` tiers plus AV-conflict clips. The same JSON specimen enforces the `25 fps` frame contract: video frames `0 / 1 / 2` (`0 / 40 / 80 ms`) pair strictly with `16 kHz` audio spans `[0, 640]`, `[640, 1280]`, and `[1280, 1920]` alongside `lip_bbox_xyxy`, `mouth_open_ratio`, and `active_speaker_prob`. Whenever cameras drop frames (`> 120 ms`), re-align to presentation timestamps and smoothly decay visual gating to zero to fall back safely to audio-only ASR.

<a name="sec-9-4-2"></a>

### 9.4.2 Four Generations of AVSR Unpacked: `AV-HuBERT` to `MMS-LLaMA`

**Generation 1 · `AV-HuBERT` (Shi et al., ICLR 2022)** extends HuBERT masked cluster prediction to audio-visual streams: round 1 clusters audio MFCCs as pseudo-targets, later rounds re-cluster fused representations, and **modality dropout** forces the visual encoder to infer phoneme clusters alone—providing the shared visual foundation for all later generations.

**Generation 2 · `Auto-AVSR` (Ma et al., ICASSP 2023, `mpc001/auto_avsr`)** breaks the small-dataset bottleneck by running strong audio ASR over unlabeled face videos to scale English supervised AVSR training to **`3,448` hours**.

> **Original Paper Architecture Figure (Web/Local View Only, Excluded from Print PDF)**: [Figure PF-85: Auto-AVSR 3D conv, ResNet-18, Conformer, and hybrid CTC/CE decoder (Apache-2.0, mpc001/auto_avsr)](../figures/papers/tier2/PF-85.png)
*Figure PF-85 traces Auto-AVSR's lip-reading path (Ma et al., `mpc001/auto_avsr`, Apache-2.0): `25 fps` mouth crops pass through `3D Convolution`, `ResNet-18`, and `Conformer Encoder` into joint `CTC Loss` and `Transformer Decoder CE Loss`.*

**Generation 3 · `Whisper-Flamingo` (Rouditchenko et al., Interspeech 2024, `roudimit/whisper-flamingo`)** avoids retraining huge backbones from scratch. It freezes both `Whisper` (`arXiv:2212.04356`) and `AV-HuBERT` encoders, **`2×`-upsamples** `25 Hz` lip embeddings to Whisper's `50 Hz` grid, and inserts trainable **zero-initialized gated cross-attention layers** before frozen decoder blocks (inspired by `Flamingo`, `arXiv:2204.14198`).

> **Original Paper Architecture Figure (Web/Local View Only, Excluded from Print PDF)**: [Figure PF-86: Whisper-Flamingo frozen dual encoders and zero-init tanh gated cross-attention decoder (BSD-3-Clause, roudimit/whisper-flamingo)](../figures/papers/tier2/PF-86.jpg).

*Figure PF-86 separates frozen and trainable blocks (Rouditchenko et al., `roudimit/whisper-flamingo`, BSD-3-Clause): snowflakes mark frozen `AV-HuBERT`, `Whisper` encoder, and original decoder layers; flames mark each trainable `Gated Cross Attention Layer` containing `Cross Attention + tanh gating` and `FFW + tanh gating` for English ASR and `En-X` translation.*

Why must the gate use **zero-initialized $\tanh(\alpha_g)$ ($\alpha_g = 0$)**? Checking forward identity and step-0 gradient makes it crystal clear:

$$
\begin{aligned}
\mathbf{h}' &= \mathbf{h} + \tanh(\alpha_g)\,\mathrm{CrossAttn}\!\bigl(\mathbf{h},\, \mathbf{V}_{\uparrow 2\times}\bigr), \\
\mathrm{Init}\ (\alpha_g = 0): &\quad \tanh(0) = 0 \implies \mathbf{h}' = \mathbf{h}, \\
\mathrm{Grad}\ (\alpha_g = 0): &\quad \left.\frac{\partial \mathbf{h}'}{\partial \alpha_g}\right|_{\alpha_g = 0}
= \mathrm{sech}^2(0)\,\mathrm{CrossAttn}\!\bigl(\mathbf{h},\, \mathbf{V}_{\uparrow 2\times}\bigr)
= 1 \cdot \mathrm{CrossAttn}\!\bigl(\mathbf{h},\, \mathbf{V}_{\uparrow 2\times}\bigr) \ne \mathbf{0}
\end{aligned} \tag{9-15}
$$

Here, $\mathbf{h}$ is the decoder hidden state, $\mathbf{V}_{\uparrow 2\times}$ is `2×`-upsampled `50 Hz` lip features, $\alpha_g$ starts at `0`, and $\mathrm{sech}^2(x) = 1 - \tanh^2(x)$. Test 1D numbers: let $h = 2.0$, cross-attention output $c = -0.8$, and upstream gradient $\partial\mathcal{L}/\partial h' = +1.0$. At step 0, $h' = 2.0$ preserves frozen Whisper bit-identically against random initialization noise, while backprop yields $\partial\mathcal{L}/\partial\alpha_g = 1.0 \times \mathrm{sech}^2(0) \times (-0.8) = \mathbf{-0.8}$ at unit slope `1`—immediately waking up the visual branch. By contrast, $\mathrm{sigmoid}(0) = 0.5$ corrupts step-0 outputs, while $\alpha_g^2$ has zero derivative at `0` and deadlocks training.

Reproducing `Whisper-Flamingo` requires one decisive training habit: **heavy noise injection to defeat modality laziness**. Because frozen Whisper already approaches zero errors on clean clips, fine-tuning only on clean video lets $\alpha_g$ sleep near `0`. Mixing `MUSAN` Babble and environmental noise heavily during training forces the decoder to open both $\tanh$ gates and read lips when acoustics fail, while retaining clean clips prevents quiet-room regression.

On LRS3 `0 dB` Babble, `Whisper-Flamingo` slashes audio-only Whisper WER from **`11.7%` down to `5.6%`** (over 50% relative reduction), with cross-lingual gains confirmed on `MuAViC` (`arXiv:2303.00628`). Watch the official demo card **`OD-30`** (external link only): [Whisper-Flamingo Interspeech 2024 Noisy Lip-Reading Comparison Video (`OD-30`)](https://youtu.be/elHF-EQgmNs) to observe `25 fps` lip cues rescuing corrupted words live.

**Generation 4 · `MMS-LLaMA` (Yeo et al., ACL 2025)** attacks LLM sequence bloat directly. Standard `25–50 Hz` streams burn thousands of tokens per minute, crowding context windows and slowing first-token latency. Matching human speech's natural 3–5 syllables/s information rate, `MMS-LLaMA` introduces an **adaptive speech-rate compressor** merging steady redundant frames down to **`3.5 tok/s`** (**`14.3×`** shorter than `50 Hz`, **`7.1×`** shorter than `25 Hz`) before LLM projection—unlocking noisy lip-reading at near-text compute cost. For Mandarin and far-field cabin tests, pair `MISP 2022` (`arXiv:2303.06326`) and `AISHELL-5` (`arXiv:2505.23036`).

![Figure 9-SVG-3: Four generations of AVSR lip-reading fusion from AV-HuBERT and Auto-AVSR to Whisper-Flamingo and MMS-LLaMA](../figures_en/svg/svg_v3_v1_13_avsr_lip_fusion.svg)

*Figure 9-SVG-3 charts four AVSR eras atop the `25 fps` (`640` samples/frame) base—from masked pretraining and pseudo-label scale through zero-init $\tanh(\alpha_g)$ gating to `3.5 tok/s` LLM bridging.*

| AVSR Generation and Model | Core Paradigm | AV Token Rate | Key Quantitative Gain and Boundary |
|---|---|---|---|
| **Gen 1 · `AV-HuBERT`** (ICLR 2022) | Masked AV self-supervision + modality dropout | `25 Hz` | Universal visual backbone; requires downstream fine-tuning |
| **Gen 2 · `Auto-AVSR`** (ICASSP 2023) | Pseudo-labeled `3,448 h` + Conformer | `25 Hz` | Breaks data bottleneck; full-model retraining is heavy |
| **Gen 3 · `Whisper-Flamingo`** (Interspeech 2024) | Dual frozen encoders + zero-init $\tanh(\alpha_g)$ gate | `25 Hz -> 50 Hz` | `0 dB` Babble WER **`11.7% -> 5.6%`**; keeps `50 Hz` length |
| **Gen 4 · `MMS-LLaMA`** (ACL 2025) | Adaptive information-rate compressor + LLM bridge | **`3.5 tok/s`** | **`14.3×`** shorter than `50 Hz`; guard fast speech against over-compression |

---

<a name="sec-9-5"></a>

## 9.5 Engineering Selection Decision Tree, Interactive Practice, and Exercises

<a name="sec-9-5-1"></a>

### 9.5.1 Engineering Selection Decision Tree Across Four Core Scenarios

In design reviews, four yes/no splits—archive everyone vs target-only, streaming vs offline, camera availability, and noise/fraud severity—converge rapidly on the right stack:

```text
Incoming Audio / Audio-Visual Stream
  |-- [Branch A: Keep Every Talker & Attribution] --> Diarization + Multi-Talker ASR
  |     |-- Offline / > 4 talkers (licensed)      --> DiariZen (WavLM s80 + Powerset + VBx) + tcpWER
  |     +-- Live <= 4 talkers / commercial clean  --> Streaming Sortformer v2/v2.1 (AOSC O(1)) + SA-SOT
  |
  +-- [Branch B: Keep Target Only, Suppress Bystanders] --> Extraction & Anti-Noise
        |-- Banking / access-control verification --> ReDimNet2 + Top-K AS-Norm + dev actDCF (never EER)
        |-- No camera (call centers / headsets)   --> Audio-only PSE (FiLM / block-causal KV + 15-25% silent negs)
        |-- In-vehicle noise / far-field whisper  --> Mic array + 25 fps Whisper-Flamingo or MMS-LLaMA fusion
        +-- Live multi-mic / AI teaching tablet   --> Zero-enrollment AV-TSE (SCRFD + LR-ASD + Silero VAD / FireRedVAD
                                                      commercial-clean 4-state gate [1.5 s / -40 dB];
                                                      research TEN-VAD carries L08 edge-deployment ban)
                                                      +-- Same-second overlap --> Cascade causal TF-GridNet / MossFormer2
```

| Business Scenario | Recommended Primary Stack | Release Acceptance Metrics | Top Production Red Lines and Safeguards |
|---|---|---|---|
| **Meeting Minutes** | `DiariZen` offline (`> 4` talkers); `Streaming Sortformer v2/v2.1` live (`<= 4` commercial) | 3-way `DER` (with overlap) + `tcpWER` ($\Delta = 5\ \mathrm{s}$) | Relying on `cpWER` hides time drift; > 4 talkers overflows 4 slots; audit `DiariZen` NC weights |
| **Call Center and Access Control** | `ReDimNet2` + Top-$K$ `AS-Norm` + block-causal `FiLM` PSE | `dev`-frozen `actDCF` + non-target suppression `> 30 dB` | Deploying `EER` threshold causes fraud; omitting `15%–25%` silent negatives triggers over-extraction |
| **In-Vehicle High-Noise Voice** | Multi-mic array + `25 fps` `Whisper-Flamingo` or `MMS-LLaMA` (`3.5 tok/s`) | `MUSAN` `-5 / 0 / +5 dB` WER ladder + conflict block rate | Testing only clean `LRS3`; missing `[-45,+125] ms` desync + lip check allows off-screen hijack |
| **Live Multi-Mic and AI Tablet** | `SCRFD + causal LR-ASD + Silero VAD` (MIT) / `FireRedVAD` (Apache-2.0) 4-state gate + optional separator | Occlusion drop rate + `-40 dB` mute + overlap ASR WER | Shipping `TEN-VAD` on commercial edge hardware violates `L08` non-OSI ban (no terminal deployment, no Agora competition); omitting `1.5 s` hold chops look-downs; mistaking gating for overlap separation |

Audit four cross-layer rules before shipping. First, inspect code, weights, and extra clauses separately: `Streaming Sortformer v2/v2.1`, `ReDimNet2`, `Silero VAD` (MIT), and `FireRedVAD` (Apache-2.0) are commercially clean; parts of `DiariZen` and `MossFormer2` carry non-commercial terms; and **`TEN-VAD` carries `L08` non-OSI restrictions explicitly prohibiting terminal/edge-device deployment and competing with Agora**, making `Silero VAD` or `FireRedVAD` mandatory for commercial hardware. Second, normalize streaming `RTF` strictly by **new hop duration** with exact hardware SKU and concurrency. Third, sum buffer latency across array, PSE, and AVSR so AV offset stays inside perception bounds. Fourth, whenever mics, rooms, or codecs change, immediately recalibrate `AS-Norm` cohorts and `actDCF` thresholds on an independent `dev` set.

<a name="sec-9-5-2"></a>

### 9.5.2 Master Summary of Falsifiable Failure Boundaries

| Core Mechanism | One-Line Falsifiable Failure Boundary | Engineering Remedy or Replacement |
|---|---|---|
| **`EER` access threshold** | On 4-genuine/4-impostor ($P_{\mathrm{tgt}}=0.2$), `EER=25%` gives $\mathrm{DCF}_{\mathrm{norm}}=1.25 > 1.0$ | Apply Top-$K$ `AS-Norm`, freeze threshold on `dev`, and monitor `actDCF` |
| **Classic single-talker clustering** | Max 1 talker/frame locks a 20%-overlap miss floor and pollutes voiceprints | Switch to 7-class `Powerset` + `c* ∈ {1,2,3}` pure mask + VBx clustering |
| **`Streaming Sortformer`** | Fixed 4-slot architecture merges or drops speakers once `> 4` talkers participate | Fall back to local Powerset + VBx or expanded-slot models above 4 talkers |
| **`cpWER` alone** | Reports `0.0` perfection even when words drift `15 s` off true timing | Always co-report `MeetEval tcpWER` with $\Delta = 5\ \mathrm{s}$ |
| **PSE without silent negatives** | `SI-SDR` is undefined at zero target; model warps bystanders during user silence | Mix `15%–25%` silent negatives + silence-aware loss (Eq. `9-12`) + lip gate |
| **Gating without occlusion hold** | Brief look-downs or hand-over-mouth gestures chop live sentences into bursts | Enable `OCCLUDED_HOLD` (`1.5 s`) and smooth `-40 dB` `SILENT_GATED` fade |
| **Pure lip-reading / un-gated AVSR** | `/p,b,m/` viseme collapse floors error at `25%–36%`; `+240 ms` desync hijacks | Combine audio + zero-init $\tanh(\alpha_g)$ + desync and mouth-ratio alarms |

<a name="sec-9-5-3"></a>

### 9.5.3 Interactive Micro-Simulator and 10-Second Auditory Micro-Toy

Both AVSR and `AV-TSE` depend tightly on `25 fps` lip-sync bounds. Expand **Sim-16 (Tab 1 AV Sync Perceiver)** below and drag offset $\Delta_{\mathrm{AV}}$ to feel why audio leading video breaks perception far sooner than audio lagging video:

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim16_av_lipsync_estop.html?embed=1&amp;tab=sync&amp;lang=en" data-sim-title="Sim-16 True-Kernel Lab: Asymmetric AV Sync Perceptual Window and 25 fps Lip-Sync Bench">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Micro-Simulator: Sim-16 True-Kernel Lab — Asymmetric AV Sync Window and 25 fps Lip-Sync Bench
      <span class="sim-embed-sub">On-demand load · Drag Δ_AV across EBU R37 and ITU-R BT.1359 asymmetric windows with mute-safe audiovisual pulse checks</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Expand Interactive Simulator</button>
      <a href="../assets/readme/lab/sim16_av_lipsync_estop.html?tab=sync&amp;lang=en" target="_blank" rel="noopener">Open in New Window</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

> **Hands-On Playbook ([Open Sim-16 Full Screen](../assets/readme/lab/sim16_av_lipsync_estop.html?tab=sync&lang=en) and `toy11`)**
>
> 1. **Click `Counterexample A (+75 ms Audio Leads Video)` in Sim-16 Tab 1**: Experience why early audio trips perception immediately, tying back to `20_avsr_25fps_lip_roi.json`'s `+240 ms` conflict alarm and confirming why `25 fps` phase lock comes first.
> 2. **Run the 10-second listening toy `toy11`**: Execute `.venv/bin/python scripts/omni_lab.py toy 11` (accepts `--in your_voice.wav`) to compare `-18 dBFS` shared-gain over-subtraction (`02_collapse_over_se_hollow.wav`), `2 ms` comb metallic filtering (`03_collapse_2ms_comb_metallic.wav`, `250 Hz` first notch), and gentle Wiener protection (`04_ok_aligned_wiener.wav`), hearing enhancement artifacts directly.

> **Vol.1 Handoff to Vol.2 · Chapter 10**: This finishes all nine chapters of Vol.1—from acoustic spectra, front-end gating, neural codecs, and ASR to speaker verification, diarization, cocktail-party extraction, and lip-reading. Starting in *Vol.2 · General Audio Understanding, Paralinguistics, Omni Backbones, Acoustic Reasoning, and Interpretability* (Chapter 10), we shift from transcribing words and separating talkers to understanding full soundscapes, vocal emotion, and unified omni-modal reasoning.

<a name="sec-9-5-4"></a>

### 9.5.4 Core Practice Exercises (E09-01 to E09-08)

> Below are eight core chapter exercises; complete worked solutions live in the Vol.7 standalone workbook alongside zero-GPU kernels `g16` and `g17`.

<div id="q-e09-01"></div>

1. **`E09-01` (AAM-Softmax Angular Margin and Linear Tail Protection)**: On the 2D unit circle with orthogonal prototypes $\hat{\mathbf{w}}_0=[1,0]^\top, \hat{\mathbf{w}}_1=[0,1]^\top$ and $s=16.0, m=0.2\ \mathrm{rad}$, compute by hand the mean batch loss under zero-margin and AAM-Softmax for Sample 0 at polar angle $30^\circ$ (angular offset $30^\circ$ from prototype 0, class 0) and Sample 1 at polar angle $75^\circ$ (angular offset $15^\circ$ from prototype 1, class 1). Then prove why omitting the linear tail when $\theta + m > \pi$ reverses gradients. (Check: `g16_speaker_aam_asnorm_eer.py::aam_softmax_loss`)

<div id="q-e09-02"></div>

2. **`E09-02` (Top-$K$ AS-Norm Symmetric Normalization)**: Given raw cosine `0.80`, enrollment cohort `[-0.20, -0.10, 0.00, 0.40]`, and test cohort `[-0.10, 0.10, 0.30, 0.50]`, compute $z_e, z_t$, and $s_{\mathrm{AS}}$ for $K=2$, and explain the latency savings of caching $(\mu_e, \sigma_e)$ at enrollment. (Check: `g16_speaker_aam_asnorm_eer.py::as_norm_score`)

<div id="q-e09-03"></div>

3. **`E09-03` (`EER` Access-Control Trap and `minDCF / actDCF`)**: Sweep thresholds on 4 genuine scores `[0.4, 0.6, 0.8, 0.9]` and 4 impostors `[0.1, 0.2, 0.3, 0.5]` with $P_{\mathrm{tgt}}=0.2, C_{\mathrm{miss}}=C_{\mathrm{fa}}=1.0$. Show that `EER=25%` gives $\mathrm{DCF}_{\mathrm{norm}}=1.25$ while `0.55` achieves `minDCF=0.25`, then explain why production must monitor `actDCF` on an independent `dev` set. (Check: `g16_speaker_aam_asnorm_eer.py::compute_eer_and_mindcf`)

<div id="q-e09-04"></div>

4. **`E09-04` (7-Class Powerset Decoding and Pure Mask)**: Write out the $7\times 3$ matrix $\mathbf{M}_{\mathrm{pow}}$ for $S=3, K=2$. For probability row `[0.01, 0.08, 0.07, 0.02, 0.76, 0.04, 0.02]`, compute hard activity, soft marginals, and the pure single-talker mask, explaining how pooling this frame harms `VBx`. (Check: `g17_powerset_diar_cpwer_der.py::powerset_decode`)

<div id="q-e09-05"></div>

5. **`E09-05` (`cpWER / tcpWER` and Three-Way `DER`)**: Compute by hand the swapped-label `cpWER = 25%`, monotonic 15 s drift `cpWER = 0.0` vs `tcpWER(5 s) = 1.0`, and 4-segment `DER = 75%` with 1 s overlap; then construct a minimal counterexample yielding `DER = 150%`. (Check: `g17_powerset_diar_cpwer_der.py::run_demo`)

<div id="q-e09-06"></div>

6. **`E09-06` (AOSC Exclusive Purity Eviction)**: Using Equation `(9-8)`, compute $u_t(0)$ for pure frame A `[0.92, 0.02, 0.01, 0.01]` and overlapped frame B `[0.92, 0.88, 0.01, 0.01]`, explaining how `Streaming Sortformer` preserves arrival order `spk-0..spk-3` and $O(1)$ memory across `FIFO` overflows.

<div id="q-e09-07"></div>

7. **`E09-07` (Identity FiLM and Silence-Aware Negative Loss)**: Using Equations `(9-11)` and `(9-12)`, explain why `SI-SDR` breaks during target silence, the role of $\tau_{\mathrm{sil}}\lVert\mathbf{x}\rVert_2^2$, and how FiLM differs from frame Cross-Attention inside block-causal UDiT KV caches.

<div id="q-e09-08"></div>

8. **`E09-08` (Zero-Init Gate Gradient and Multi-Scenario Selection)**: Using Equation `(9-15)`, compare $\tanh(\alpha_g)$, $\mathrm{sigmoid}(\alpha_g)$, and $\alpha_g^2$ at $\alpha_g=0$ for forward identity and gradient flow; then draft an architecture and license compliance checklist for three clients: 6-person offline roundtable minutes, high-noise in-car navigation, and an AI teaching tablet.

---

## Further Reading and Primary References

1. **Speaker Embeddings and Toolkits**: Deng, J. et al. (2019), *ArcFace* (`arXiv:1801.07698`); Desplanques, B. et al. (2020), *ECAPA-TDNN* (`arXiv:2005.07143`); Chen, S. et al. (2022), *WavLM* (`arXiv:2110.13900`); Wang, H. et al. (2023), *WeSpeaker* (`arXiv:2210.17016`); Yakovlev, I. et al. (2024), *ReDimNet* (Interspeech 2024, `IDRnD/ReDimNet`); *ReDimNet2* (`arXiv:2603.11841`); Corpora: *VoxCeleb* (`arXiv:1706.08612`), *VoxCeleb2* (`arXiv:1806.05622`), *CN-Celeb* (`arXiv:1911.01799`, `arXiv:2012.12468`).
2. **Speaker Diarization, Powerset, and Multi-Talker Metrics**: Fujita, Y. et al. (2019), *EEND* (`arXiv:1909.05952`, `arXiv:1909.06247`); Bredin, H. et al. (2020), *pyannote.audio* (`arXiv:1911.01255`); Plaquet, A. & Bredin, H. (2023), *Powerset Multi-Class Cross Entropy Loss for Neural Speaker Diarization* (Interspeech 2023); Landini, F. et al. (2022), *VBx* (Computer Speech & Language); Han, J. et al. (2024), *DiariZen* (`arXiv:2409.09408`); Park, T. et al. (2024), *Sortformer* (`arXiv:2409.06656`); Medennikov, I. et al. (2025), *Streaming Sortformer* (`arXiv:2507.18446`); Kanda, N. et al. (2020), *SOT* (`arXiv:2003.12687`) and *SA-SOT* (`arXiv:2403.02010`); von Neumann, T. et al. (2023), *MeetEval* (`arXiv:2307.11394`); Benchmarks: *DIHARD III* (`arXiv:2012.01477`), *AISHELL-4* (`arXiv:2104.03603`), *NOTSOFAR-1* (`arXiv:2401.08887`), *CHiME-8 DASR* (`arXiv:2407.16447`), *AISHELL-5* (`arXiv:2505.23036`), *SpeakerLM* (`arXiv:2508.06372`).
3. **Speech Separation and Target-Speaker Extraction**: Luo, Y. & Mesgarani, N. (2019), *Conv-TasNet* (`arXiv:1809.07454`); Ephrat, A. et al. (2018), *Looking to Listen* (`arXiv:1804.03619`); Perez, E. et al. (2018), *FiLM* (AAAI 2018); Iwamoto, K. et al. (2022), *Enhancement Artifacts on ASR* (`arXiv:2201.06685`); Wang, Z.-Q. et al. (2023), *TF-GridNet* (`arXiv:2211.12433`); Zhao, S. et al. (2024), *MossFormer2* (`arXiv:2312.11825`); Xu, M. et al. (2024), *TIGER* (`arXiv:2410.01469`); Corpora: *WHAM!* (`arXiv:1907.01160`), *WHAMR!* (`arXiv:1910.10279`), *LibriMix* (`arXiv:2005.11262`).
4. **Audio-Visual Lip-Reading Fusion (AVSR)**: Chung, J. S. & Zisserman, A. (2018), *Deep Lip Reading* (`arXiv:1806.06053`); Afouras, T. et al. (2018), *LRS3-TED* (`arXiv:1809.00496`); Snyder, D. et al. (2015), *MUSAN* (`arXiv:1510.08484`); Shi, B. et al. (2022), *AV-HuBERT* (ICLR 2022); Alayrac, J.-B. et al. (2022), *Flamingo* (`arXiv:2204.14198`); Radford, A. et al. (2022), *Whisper* (`arXiv:2212.04356`); Ma, P. et al. (2023), *Auto-AVSR* (ICASSP 2023, `mpc001/auto_avsr`); Anwar, M. et al. (2023), *MuAViC* (`arXiv:2303.00628`); Wang, Z. et al. (2023), *MISP 2022* (`arXiv:2303.06326`); Rouditchenko, A. et al. (2024), *Whisper-Flamingo* (Interspeech 2024, `roudimit/whisper-flamingo`); Yeo, J. H. et al. (2025), *MMS-LLaMA* (ACL 2025).
