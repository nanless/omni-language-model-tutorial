# Companion Workbook · Chapter 11 · Paralinguistics, Emotion and Sarcasm Recognition, Speaker Debiasing, and Auditory Scene Analysis

🌐 [简体中文](../exercises/ex11_paralinguistics-emotion-asa.md) ｜ **English**

> This standalone solutions workbook (Volume VII) accompanies [Chapter 11 · Paralinguistics, Emotion and Sarcasm Recognition, Speaker Debiasing, and Auditory Scene Analysis](../chapters_en/11_paralinguistics-emotion-asa.md). It covers all **10 registered zero-GPU exercises** (`E11-01`–`E11-10`). The first five retain classic checks on DPI `81.13%` sarcasm loss, the VERA voice tax, cross-corpus SER debiasing, dysarthric vowel collapse, and `80 ms` ECoG latency budgets; the next five cover `SD-Eval` information destruction, voice-tax versus prosody-bonus decomposition, closed-form DPI, cross-gender $f_0$ z-norm, and four-track ASA orthogonality.

## Quick Reference for All 10 Exercises

| Exercise | Tier | CLI Runner (`python3 scripts/omni_lab.py run ... --trace`) | Core Concept |
| :---: | :---: | :--- | :--- |
| [`E11-01`](#e11-01) | T4 | `E01-11` | DPI text-bottleneck sarcasm information loss (`81.13%`) |
| [`E11-02`](#e11-02) | T4 | `E01-12` | VERA voice-tax quantification and three-scenario selection |
| [`E11-03`](#e11-03) | T3 | `E07-08` | Imbalanced cross-corpus SER shift and z-norm recovery |
| [`E11-04`](#e11-04) | T1 | `E20-02` | Dysarthric VSA collapse, FCR rise, and `30 s` truncation |
| [`E11-05`](#e11-05) | T1 | `E20-05` | `80 ms` causal streaming ECoG speech latency budget |
| [`E11-06`](#e11-06) | T1 | `V3-E11-06` | `SD-Eval` four-axis paralinguistic destruction audit |
| [`E11-07`](#e11-07) | T2 | `V3-E11-07` | VERA voice tax vs. prosodic disambiguation audio bonus |
| [`E11-08`](#e11-08) | T2 | `V3-E11-08` | Closed-form Data-Processing Inequality (`81.13%`) |
| [`E11-09`](#e11-09) | T3 | `V3-E11-09` | Cross-gender $f_0$ speaker-level z-norm debiasing |
| [`E11-10`](#e11-10) | T3 | `V3-E11-10` | Four-track ASA orthogonality and affect–speaker crosstalk |

### Bidirectional Map: End-of-Chapter Questions and Workbook CLI Solutions

| Chapter Question | Mapped CLI Solution | Coverage and Notes |
| :---: | :---: | :--- |
| [`q-e11-01`](../chapters_en/11_paralinguistics-emotion-asa.md#q-e11-01) | [`E11-01`](#e11-01) / [`E11-08`](#e11-08) | Exact match for DPI `81.13%` and noisy channel (`3.97×` ratio) |
| [`q-e11-02`](../chapters_en/11_paralinguistics-emotion-asa.md#q-e11-02) | [`E11-09`](#e11-09) | Same topic (`130 Hz` male vs. `180 Hz` female rank flip below) |
| [`q-e11-03`](../chapters_en/11_paralinguistics-emotion-asa.md#q-e11-03) | [`E11-10`](#e11-10) (related) | Standalone threshold $\alpha^* = 0.25$ and CLUB upper bound |
| [`q-e11-04`](../chapters_en/11_paralinguistics-emotion-asa.md#q-e11-04) | [`E11-03`](#e11-03) / [`E11-06`](#e11-06) | Same topic (`90:10`, `CCC = 0.667`, and variant scope below) |
| [`q-e11-05`](../chapters_en/11_paralinguistics-emotion-asa.md#q-e11-05) | [`E11-10`](#e11-10) (related) | Standalone ASG overlap ($\mathrm{IoU}_{\mathrm{ovl}} = 0.714$) and swap chain |

---

<a id="e11-01"></a>

### E11-01: Data-Processing Inequality and Sarcasm Information Loss in a Text Bottleneck

**Type**: T4 System · Information-Theoretic Channel | **CLI**: `python3 scripts/omni_lab.py run E01-11 --trace`

**Problem**: Let literal sentiment be $W \sim \mathrm{Bernoulli}(0.5)$, independent sarcasm flag $S \sim \mathrm{Bernoulli}(p_{\mathrm{irony}})$, and true intent $Y = W \oplus S$ ($H(Y) = 1.0\ \mathrm{bit}$). Full audio $X = (W, A)$ flips $S$ into cue $A$ with error $\epsilon_a$, while cascaded ASR transcript $\hat{W}$ drops $A$ and flips $W$ with error $\epsilon_w$. Find: (1) $I(Y;X)$, $I(Y;\hat{W})$, and loss rate at $p_{\mathrm{irony}} = 0.25$ with zero noise; (2) $I(Y;\hat{W})$ at $p_{\mathrm{irony}} = 0.50$; (3) both mutual informations at $\epsilon_a = 0.10, \epsilon_w = 0.05$.

$$
I(Y;\hat{W}) = 1 - H_2(p_{\mathrm{eff}}) \le I(Y;X) = 1 - H(S \mid A) \tag{S11-1}
$$

Here, $p_{\mathrm{eff}} = p_{\mathrm{irony}}(1 - \epsilon_w) + (1 - p_{\mathrm{irony}})\epsilon_w$ denotes the composite text-channel flip rate, $H_2(q) = -q\log_2 q - (1 - q)\log_2(1 - q)$ is binary entropy, and $H(S \mid A)$ averages posterior binary entropies over $A \in \{0, 1\}$.

<details><summary>Worked Solution and Numerical Verification</summary>

1. **Zero-noise `0% WER` ($p_{\mathrm{irony}} = 0.25$)**: $I(Y;X) = \mathbf{1.0\ \mathrm{bit}}$, $I(Y;\hat{W}) = 1 - H_2(0.25) \approx \mathbf{0.188722\ \mathrm{bit}}$, losing **`0.811278 bit`** (**`81.13%`**) irreversibly.
2. **Maximum sarcasm uncertainty ($p_{\mathrm{irony}} = 0.50$)**: $I(Y;\hat{W}) = \mathbf{0.0\ \mathrm{bit}}$—even flawless transcription conveys zero intent.
3. **Noisy channel ($\epsilon_a = 0.10, \epsilon_w = 0.05$)**: text flip rate `0.275` yields $I(Y;\hat{W}) \approx \mathbf{0.151452\ \mathrm{bit}}$; acoustic marginals $P(A=1) = 0.30, P(A=0) = 0.70$ and posteriors `0.75` and `1/28` give $I(Y;X) \approx \mathbf{0.601017\ \mathrm{bit}}$. Every regime strictly satisfies $I(Y;\hat{W}) \le I(Y;X)$.

</details>

**Common Pitfall**: Under asymmetric prior $p_{\mathrm{irony}} = 0.25$, $H(S \mid A)$ does not simplify to $H_2(\epsilon_a)$; moreover, `81.13%` is a synthetic-channel information bound rather than an empirical dialogue accuracy drop.

---

<a id="e11-02"></a>

### E11-02: Quantifying the "Voice Tax" and Paradigm Selection Across Three Workloads

**Type**: T4 System · Quantitative Selection | **CLI**: `python3 scripts/omni_lab.py run E01-12 --trace`

**Problem**: On VERA (`arXiv:2509.26542`) competition math, accuracy drops from `74.8%` in text to `6.1%` in native speech (with low-latency streaming plateauing near `10.0%`). Compute absolute drop, intelligence retention, and relative voice tax, then recommend architectures for (a) bank compliance QA, (b) ultra-low-latency emotional small talk, and (c) an on-device audio-visual assistant.

$$
\Delta A_{\mathrm{pp}} = A_{\mathrm{text}} - A_{\mathrm{voice}}, \qquad R_{\mathrm{intel}} = \frac{A_{\mathrm{voice}}}{A_{\mathrm{text}}}, \qquad \mathrm{Tax}_{\mathrm{rel}} = 1 - R_{\mathrm{intel}} \tag{S11-2}
$$

Here, $A_{\mathrm{text}}$ and $A_{\mathrm{voice}}$ denote text and voice accuracies, $\Delta A_{\mathrm{pp}}$ is absolute percentage-point drop, $R_{\mathrm{intel}}$ is intelligence retention, and $\mathrm{Tax}_{\mathrm{rel}}$ is relative voice tax.

<details><summary>Worked Solution and Numerical Verification</summary>

Absolute drop is **`68.70 pp`** (`64.80 pp` even at the streaming plateau), intelligence retention is `6.1 / 74.8 = 8.16%`, and relative voice tax reaches **`91.84%`**. Recommended stacks: (a) **cascaded or frozen-backbone Thinker–Talker** for bank compliance (zero voice tax and full text auditability); (b) **native time–depth dual-stream full duplex** for emotional chat (`~200 ms` barge-in); (c) **on-device TDM Thinker–Talker** for live sight-and-sound assistance (balancing AV synchronization with reasoning strength).

</details>

**Common Pitfall**: Moving complex financial or mathematical reasoning wholesale onto native speech-to-speech backbones exposes production accuracy to a `91.84%` relative voice tax.

---

<a id="e11-03"></a>

### E11-03: Imbalanced Cross-Corpus SER Domain Shift and Speaker z-norm Recovery

**Type**: T3 Experiment · Mechanism Simulation | **CLI**: `python3 scripts/omni_lab.py run E07-08 --trace`

**Problem**: Apply an affine shift $x' = sx + b\ (s > 0)$ to an imbalanced 4-class emotion test set (`180` neutral, `60` happy, `45` angry, `45` sad; `330` total). Compute all-neutral `WA` and `UA`, and compare source, bare-transfer, and training-free z-norm recovery metrics.

$$
\mathrm{WA} = \frac{\sum_{c=1}^{C}\mathrm{TP}_c}{\sum_{c=1}^{C} N_c}, \qquad \mathrm{UA} = \frac{1}{C}\sum_{c=1}^{C}\frac{\mathrm{TP}_c}{N_c} \tag{S11-3}
$$

Here, $C = 4$ denotes the number of emotion classes, and $N_c$ and $\mathrm{TP}_c$ denote total and correctly classified samples in class $c$.

<details><summary>Worked Solution and Numerical Verification</summary>

Always predicting neutral yields $\mathrm{WA} = 180 / 330 \approx \mathbf{0.5455}$ but $\mathrm{UA} = 1/4 = \mathbf{0.2500}$. Source accuracy is `WA = 0.9152, UA = 0.8875`; bare affine shift drops to `WA = 0.6970, UA = 0.7042` (`UA` falls **`18.33 pp`**). Domain z-norm cancels the linear shift without retraining, restoring **`WA = 0.9152, UA = 0.8819`**.

</details>

**Common Pitfall**: Reporting `WA` alone on imbalanced SER corpora hides total collapse on minority emotions; always pair `WA` with `UA` (and `CCC` for continuous valence/arousal).

---

<a id="e11-04"></a>

### E11-04: Dysarthric Vowel-Space Collapse, FCR Rise, and 30-Second Truncation Audit

**Type**: T1 Warm-Up · Exact Algorithm | **CLI**: `python3 scripts/omni_lab.py run E20-02 --trace`

**Problem**: Given healthy vowels `/a/(730,1090), /i/(270,2290), /u/(300,870)` (`Hz`) and dysarthric vowels `/a/(580,1260), /i/(380,1790), /u/(400,1140)`, compute `VSA`, collapse ratio, and `FCR`. Compare duration and `30 s` window truncation for a `35`-word utterance at `140 WPM` versus `48 WPM`.

$$
\mathrm{VSA} = \frac{1}{2}\left|F_{1,a}(F_{2,i}-F_{2,u}) + F_{1,i}(F_{2,u}-F_{2,a}) + F_{1,u}(F_{2,a}-F_{2,i})\right|, \qquad \mathrm{FCR} = \frac{F_{2,u}+F_{2,a}+F_{1,i}+F_{1,u}}{F_{2,i}+F_{1,a}} \tag{S11-4}
$$

Here, $F_{1,v}$ and $F_{2,v}$ denote the first and second formant frequencies (`Hz`) of corner vowel $v \in \{\mathrm{a},\mathrm{i},\mathrm{u}\}$.

<details><summary>Worked Solution and Numerical Verification</summary>

Healthy speech yields `VSA = 308,600.0 Hz^2` and `FCR = 0.8377`; dysarthric speech shrinks to `VSA = 59,700.0 Hz^2` (an **`80.65%`** collapse) and `FCR = 1.3418` (degenerate coinciding formants yield `VSA = 0, FCR = 2.0`). A 35-word sentence takes `15.0 s` at `140 WPM` but **`43.75 s`** at `48 WPM`, where a rigid `30 s` cutoff discards **`31.43%`** of the utterance tail.

</details>

**Common Pitfall**: Applying generic `30 s` window caps and aggressive VAD endpoints to slow clinical speech severs sentence endings and distorts both semantics and affect.

---

<a id="e11-05"></a>

### E11-05: `80 ms` Causal Streaming ECoG Speech BCI Versus Utterance-Buffered Latency

**Type**: T1 Warm-Up · Exact Algorithm | **CLI**: `python3 scripts/omni_lab.py run E20-05 --trace`

**Problem**: Fixed downstream BCI latencies comprise encoder `28 ms`, transducer `22 ms`, vocoder `45 ms`, and playback buffer `35 ms`. Compare first-audio latency and speedup across `80 ms` streaming, `500 ms` sliding window, and `3,500 ms` full-utterance batching, plus serial $\mathrm{RTF}_{\mathrm{causal}}$ at `80 ms`.

$$
L_{\mathrm{E2E}} = T_{\mathrm{chunk}} + t_{\mathrm{enc}} + t_{\mathrm{trans}} + t_{\mathrm{voc}} + t_{\mathrm{play}}, \qquad \mathrm{RTF}_{\mathrm{causal}} = \frac{t_{\mathrm{enc}} + t_{\mathrm{trans}} + t_{\mathrm{voc}}}{D_{\mathrm{hop}}} \tag{S11-5}
$$

Here, $T_{\mathrm{chunk}}$ denotes initial chunk acquisition wait, $D_{\mathrm{hop}}$ is steady-state hop size, and $t_{\mathrm{enc}}, t_{\mathrm{trans}}, t_{\mathrm{voc}}, t_{\mathrm{play}}$ are downstream stage latencies.

<details><summary>Worked Solution and Numerical Verification</summary>

Fixed downstream stages sum to **`130.0 ms`**. Full-utterance batching takes **`3,630.0 ms`** (`726.0×` the `5 ms` hearing-aid threshold); `500 ms` windowing takes `630.0 ms` (`5.76×` faster); `80 ms` causal streaming reaches **`210.0 ms`** (**`17.29×`** faster, `42.0×` the hearing-aid line). Serial $\mathrm{RTF}_{\mathrm{causal}} = 95 / 80 = \mathbf{1.1875} > 1$, so steady-state execution requires 3-stage pipelining (slowest stage `45 ms < 80 ms`, preventing backlog).

</details>

**Common Pitfall**: Streaming `RTF` must divide by the steady-state hop (`80 ms`); a serial `RTF > 1` still runs backlog-free once pipelined if every individual stage stays below the hop duration.

---

<a id="e11-06"></a>

### E11-06: `SD-Eval` Four-Axis Paralinguistic Text-Bottleneck Destruction Audit

**Type**: T1 Warm-Up · Information Audit | **CLI**: `python3 scripts/omni_lab.py run V3-E11-06 --trace`

**Problem**: Each of `SD-Eval`'s four axes (emotion, accent, age, environment) has 4 balanced classes (`2.0 bits` each, `8.0 bits` total). Clean text transcription retains only `0.20 / 0.05 / 0.10 / 0.00 bits`. Compute retained bits, retention ratio, and destruction rate.

<details><summary>Worked Solution and Numerical Verification</summary>

Total retained information is `0.35 bits` (with environment dropping completely to `0.00 bits`), giving a retention rate of **`4.375%`** and an information destruction rate of **`95.625%`** (`majority_destroyed = True`).

</details>

**Common Pitfall**: When citing empirical `SD-Eval` scores, always separate its `7,303`-utterance / `8.76 h` test split from its `1,052.72 h` training set.

---

<a id="e11-07"></a>

### E11-07: `VERA` Voice-Tax Versus Prosodic-Disambiguation Audio-Bonus Decomposition

**Type**: T2 Derivation · Comparative Breakdown | **CLI**: `python3 scripts/omni_lab.py run V3-E11-07 --trace`

**Problem**: Given `(text, speech)` accuracies `factual_qa (0.86, 0.78)`, `multi_step_math (0.82, 0.69)`, and `prosody_disambiguation (0.50, 0.84)`, compute per-task voice tax (`pp`), mean cognitive voice tax, and prosodic audio bonus.

$$
\mathrm{Tax}_k = 100\left(A_{\mathrm{text},k} - A_{\mathrm{speech},k}\right), \qquad \mathrm{Bonus}_{\mathrm{prosody}} = -\mathrm{Tax}_{\mathrm{prosody}} \tag{S11-6}
$$

Here, $A_{\mathrm{text},k}$ and $A_{\mathrm{speech},k}$ denote text and speech accuracies on task $k$, where positive $\mathrm{Tax}_k$ indicates cognitive degradation and negative values indicate an audio advantage.

<details><summary>Worked Solution and Numerical Verification</summary>

Voice tax equals **`+8.0 pp`** on `factual_qa` and **`+13.0 pp`** on `multi_step_math`, averaging **`+10.5 pp`** across cognitive tasks. On `prosody_disambiguation`, voice tax is **`-34.0 pp`**, corresponding to a **`+34.0 pp`** prosodic audio bonus (`audio_beats_text_on_prosody = True`).

</details>

**Common Pitfall**: Averaging cognitive reasoning and prosodic disambiguation into one headline number cancels out both effects; always report cognitive tax and acoustic bonus separately.

---

<a id="e11-08"></a>

### E11-08: Closed-Form DPI Sarcasm Information Loss (`81.13%`)

**Type**: T2 Derivation · Closed-Form Calculation | **CLI**: `python3 scripts/omni_lab.py run V3-E11-08 --trace`

**Problem**: Under balanced binary intent $H(Y) = 1.0\ \mathrm{bit}$ and sarcasm rate $p_{\mathrm{irony}} = 0.25$ through a noiseless text bottleneck $T$, compute $H(Y \mid T)$, $I(Y; T)$, and percentage loss in closed form, cross-checking `E11-01`.

$$
H(Y \mid T) = -\left[p_{\mathrm{irony}}\log_2 p_{\mathrm{irony}} + (1-p_{\mathrm{irony}})\log_2(1-p_{\mathrm{irony}})\right], \qquad \mathrm{Loss\%} = 100\left(1 - \frac{H(Y)-H(Y \mid T)}{H(Y)}\right) \tag{S11-7}
$$

Here, $T$ denotes literal-word text output, and $H(Y \mid T)$ represents residual uncertainty (in `bits`) about true intent given the transcript.

<details><summary>Worked Solution and Numerical Verification</summary>

Evaluating directly gives $H(Y \mid T) = -(0.25\log_2 0.25 + 0.75\log_2 0.75) = \mathbf{0.811278\ \mathrm{bits}}$, $I(Y; T) = 1.0 - 0.811278 = \mathbf{0.188722\ \mathrm{bits}}$, and exact information loss **`81.13%`**.

</details>

**Common Pitfall**: Mixing natural logarithms (`nats`) into an equation scaled against `1.0 bit` corrupts the result to `43.8%`; keep base-2 logs consistent throughout.

---

<a id="e11-09"></a>

### E11-09: Cross-Gender Speaker-Level $f_0$ z-norm Debiasing Verification

**Type**: T3 Experiment · Statistical Debiasing | **CLI**: `python3 scripts/omni_lab.py run V3-E11-09 --trace`

**Problem**: Male pitch contour `[110, 115, 120, 125, 130] Hz` and female contour `[200, 210, 220, 230, 240] Hz` follow an identical emotional arc. Compute raw mean gap plus per-speaker z-norm mean, standard deviation, and maximum cross-speaker z-score difference.

$$
z_{s,t} = \frac{f_{0,s,t} - \mu_s}{\sigma_s} \tag{S11-8}
$$

Here, $f_{0,s,t}$ denotes pitch (`Hz`) for speaker $s$ at frame $t$, $\mu_s$ and $\sigma_s$ are speaker-specific mean and standard deviation, and $z_{s,t}$ is the debiased arousal score.

<details><summary>Worked Solution and Numerical Verification</summary>

Raw cross-gender mean gap is **`100.0 Hz`** (`220` vs. `120 Hz`). After speaker-level z-norm, both contours have mean **`0.0`**, standard deviation **`1.0`**, and identical standardized trajectories (`cross_speaker_z_max_diff = 0.0`, `physiological_bias_removed = True`).

</details>

**Common Pitfall**: Dividing by a tiny sample standard deviation during the first `1–2 s` of a live call amplifies noise; apply Bayesian shrinkage toward a gender/vocal-tract prior before switching to pure online speaker statistics.

---

<a id="e11-10"></a>

### E11-10: Four-Track ASA Disentanglement Orthogonality and Crosstalk Detection

**Type**: T3 Experiment · Matrix Orthogonality Audit | **CLI**: `python3 scripts/omni_lab.py run V3-E11-10 --trace`

**Problem**: Given a four-track unit-row representation matrix $\mathbf{Q} \in \mathbb{R}^{4\times 4}$ (content, speaker, emotion, environment), measure crosstalk by maximum off-diagonal magnitude of the Gram matrix (alarm threshold `0.15`), comparing ideal $\mathbf{I}_4$ against $\mathbf{Q}_{\mathrm{leaky}}$ with `0.35` speaker leakage into the emotion track.

$$
\mathbf{G} = \mathbf{Q}\mathbf{Q}^\top, \qquad c_{\max} = \max_{i \ne j}\left|G_{ij}\right| \tag{S11-9}
$$

Here, each row of $\mathbf{Q}$ denotes one track's unit direction vector, $\mathbf{G}$ is the cosine-correlation Gram matrix, and $c_{\max}$ is maximum cross-track crosstalk.

<details><summary>Worked Solution and Numerical Verification</summary>

Ideal orthogonal basis $\mathbf{I}_4$ scores **`0.0`** crosstalk. Once the emotion track (row 3: `[0, 0.35, 0.93675, 0]`) leaks `0.35` onto the speaker axis, maximum off-diagonal correlation jumps to **`0.35 > 0.15`**, firing the alarm (`crosstalk_alarm_triggered = True`).

</details>

**Common Pitfall**: Minimizing an InfoNCE lower bound on mutual information does not guarantee that true mutual information decreases; blocking affect–content or affect–speaker leakage requires minimizing an upper bound such as CLUB.

---

## Supplementary Notes on End-of-Chapter Questions

<details>
<summary>Expand Supplementary Notes on Chapter 11 End-of-Chapter Questions</summary>

- **`q-e11-01` (Noisy-Channel Mutual Information Ratio)**: Extending `E11-01` at $\epsilon_a = 0.10, \epsilon_w = 0.05$, the acoustic channel $I(Y;X) \approx 0.601017\ \mathrm{bit}$ carries **`3.97×`** as much intent information as the text channel $I(Y;\hat{W}) \approx 0.151452\ \mathrm{bit}$. Keep the scope explicit: `81.13%` is a theoretical mutual-information ceiling for a balanced binary synthetic channel at `25%` sarcasm rate, not an empirical accuracy drop on natural dialogue.
- **`q-e11-02` (Cross-Gender Rank Reversal and Cold-Start Shrinkage)**: Raw pitch ranks agitated male speech (`130 Hz`) below downcast female speech (`180 Hz`), fooling any global threshold. Speaker-level z-norm yields $z_A = (130 - 100) / 10 = \mathbf{+3.0}$ and $z_B = (180 - 220) / 20 = \mathbf{-2.0}$, restoring true arousal order. Over the first `1.2 s` cold-start window, blend a gender/vocal-tract prior with online observations via Bayesian shrinkage and transition smoothly as voiced duration grows.
- **`q-e11-03` (Textual Hijacking Threshold and CLUB Upper Bound)**: Solving $(1 - \alpha^*)\Delta_a = \alpha^*\Delta_t$ with $\Delta_a = 1, \Delta_t = 3$ yields critical weight $\alpha^* = 1 / (1 + 3) = \mathbf{0.25}$. At $\alpha = 0.30$, net fused margin turns negative at $(1 - 0.30) \times 1 - 0.30 \times 3 = \mathbf{-0.20 < 0}$, confirming literal-text hijacking. `SECap` uses CLUB instead of InfoNCE because InfoNCE bounds mutual information from below, whereas CLUB provides a differentiable upper bound tightened by inner updates to $q_\psi$ and minimized by outer updates to enforce decoupling.
- **`q-e11-04` (`90:10` Imbalance, CCC Bias Penalty, and Variant Scope)**: Predicting all-neutral gives `WA = 90 / 100 = 90.0%`, while `UA = (1.0 + 0.0) / 2 = 50.0%` exposes zero recall on anger. For continuous arousal shifted by `0.5` ($\rho = 1.0, \sigma_y = \sigma_{\hat{y}} = 0.5$), $\mathrm{CCC} = (2 \times 1.0 \times 0.5 \times 0.5) / (0.25 + 0.25 + 0.25) = \mathbf{2/3 \approx 0.6667}$—a **`0.3333`** drop below `1.0`. Reporting requires separating `262 h` `emotion2vec` base from `40,000 h` `emotion2vec+`, and separating `SD-Eval`'s `7,303`-utterance / `8.76 h` test set from its `1,052.72 h` training corpus.
- **`q-e11-05` (Four-Track Overlap and `Diarization Swap` Failure Chain)**: Overlapping barge-in `[3.0, 5.2] s` and fire alarm `[3.2, 5.8] s` share intersection `[3.2, 5.2] s` (`2.0 s`) and union `[3.0, 5.8] s` (`2.8 s`), yielding $\mathrm{IoU}_{\mathrm{ovl}} = 2.0 / 2.8 = \mathbf{5/7 \approx 0.7143}$. One `Diarization Swap` simultaneously misattributes speaker identity, applies the wrong historical pitch baseline $\mu_s$ to corrupt z-norm emotion scoring, and assigns urgent barge-in commands to the wrong participant, cascading into erroneous dialogue actions.

</details>
