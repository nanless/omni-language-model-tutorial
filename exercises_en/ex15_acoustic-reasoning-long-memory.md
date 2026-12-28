# Standalone Solutions · Chapter 15 · Acoustic Multi-Hop Reasoning, Long-Context Memory, and Audio Tool-Calling

🌐 [简体中文](../exercises/ex15_acoustic-reasoning-long-memory.md) ｜ **English**

> This booklet belongs to *Vol. 7 · Standalone Exercise Solutions* and accompanies [Chapter 15 · Acoustic Multi-Hop Reasoning, Long-Context Memory, and Audio Tool-Calling](../chapters_en/15_acoustic-reasoning-long-memory.md). It covers all **12** zero-GPU exercises (`E15-01`–`E15-12`) with independent equation numbering (`S15-k`), verified numerically via `omni_lab.py`.

| Exercise | Core Topic | Difficulty | CLI Route | Section |
| :--- | :--- | :---: | :--- | :--- |
| [`E15-01`](#e15-01) | Critical text-weight threshold flipping sarcasm prediction | ★☆☆☆ | `E07-09` | §15.1 |
| [`E15-02`](#e15-02) | Audio attention mass decay across long acoustic chains of thought | ★★☆☆ | `E07-10` | §15.2 |
| [`E15-03`](#e15-03) | Naive CoT inverted scaling vs. MGRD positive scaling | ★★☆☆ | `E07-11` | §15.2 / §15.3 |
| [`E15-04`](#e15-04) | Concept-level MGRD acoustic-grounding trajectory filter | ★★☆☆ | `E07-12` | §15.3 |
| [`E15-05`](#e15-05) | Logit Lens depth convergence and LatentLens hallucination diagnosis | ★★★★ | `E07-14` | §15.3 |
| [`E15-06`](#e15-06) | Long-context RoPE base mismatch and high-frequency phase drift | ★★★★ | `E21-13` | §15.2 / §15.5 |
| [`E15-07`](#e15-07) | Three-tier hierarchical memory token budget for hour-long audio | ★☆☆☆ | `V3-E15-07` | §15.5 |
| [`E15-08`](#e15-08) | SAKURA multi-hop conditional retention and shortcut-guess rate | ★★☆☆ | `V3-E15-08` | §15.1 |
| [`E15-09`](#e15-09) | Long-audio `<think>` length and acoustic-anchor coverage gate | ★★☆☆ | `V3-E15-09` | §15.3 |
| [`E15-10`](#e15-10) | Symmetric RoPE attention dilution and periodic re-injection recovery | ★★★☆ | `V3-E15-10` | §15.2 |
| [`E15-11`](#e15-11) | Counterfactual audio-blinding gate $\Delta_{\mathrm{blind}} \ge 0.25$ | ★★★☆ | `V3-E15-11` | §15.3 |
| [`E15-12`](#e15-12) | Local replay tool (`12.5` vs. `100 Hz`) and 5-frame merge conservation | ★★★★ | `V3-E15-12` | §15.4 / §15.5 |

### Chapter Review Questions ↔ Workbook CLI Solutions

| Chapter Anchor | Solution ID | Mapping and Notes |
| :---: | :---: | :--- |
| [`q-e15-01`](../chapters_en/15_acoustic-reasoning-long-memory.md#q-e15-01) | [`E15-02`](#e15-02) / [`E15-03`](#e15-03) | Same mechanism with alternate counts (`2` audio + `k` words quick check); see end notes |
| [`q-e15-02`](../chapters_en/15_acoustic-reasoning-long-memory.md#q-e15-02) | [`E15-08`](#e15-08) | Same formulas at scale (`1,000 / 840 / 462 / 420`); see end notes |
| [`q-e15-03`](../chapters_en/15_acoustic-reasoning-long-memory.md#q-e15-03) | [`E15-10`](#e15-10) | Direct match: even symmetry of RoPE kernel and `4.30% / 14.32% / 35.68%` recovery |
| [`q-e15-04`](../chapters_en/15_acoustic-reasoning-long-memory.md#q-e15-04) | [`E15-10`](#e15-10) (related) | Standalone derivation (symmetric log-envelope and hinge-floor derivative); see end notes |
| [`q-e15-05`](../chapters_en/15_acoustic-reasoning-long-memory.md#q-e15-05) | [`E15-04`](#e15-04) / [`E15-11`](#e15-11) | Same gate on alternate traces (`A: 0.69 / B: 0.02 / C: 0.17`); see end notes |
| [`q-e15-06`](../chapters_en/15_acoustic-reasoning-long-memory.md#q-e15-06) | [`E15-12`](#e15-12) | Extends `crop_and_zoom` `30 min` budget (`87.17%` savings); see end notes |
| [`q-e15-07`](../chapters_en/15_acoustic-reasoning-long-memory.md#q-e15-07) | [`E15-12`](#e15-12) | Extends mixed 3-segment timestamp conservation (`5×80 + 3×10 + 4×80 ms`); see end notes |
| [`q-e15-08`](../chapters_en/15_acoustic-reasoning-long-memory.md#q-e15-08) | [`E15-07`](#e15-07) / [`E15-12`](#e15-12) | Standalone system design (`2`-hour in-cabin four-engine stack); see end notes |

---

<a id="e15-01"></a>

### E15-01: Critical Text-Weight Threshold for Text-Shortcut Flip in Sarcastic Speech

**Type and Difficulty**: Hand Derivation and Verification · ★☆☆☆ (Tier 1) | **CLI**: `python3 scripts/omni_lab.py run E07-09 --trace`

**Problem**: In a 3-class angry-sarcasm classifier with $\mathbf{z}_{\mathrm{aud}} = (2.4, -0.8, 0.2)^\top$, $\mathbf{z}_{\mathrm{txt}} = (-1.0, 3.0, 0.1)^\top$, and fused logits $\mathbf{z}(\alpha) = (1 - \alpha)\mathbf{z}_{\mathrm{aud}} + \alpha\mathbf{z}_{\mathrm{txt}}$, find the flip threshold $\alpha^*$ and predicted classes at $\alpha \in \{0.35, 0.50, 0.70\}$.

$$
(1 - \alpha^*)\Delta_a = \alpha^*\Delta_t \implies \alpha^* = \frac{\Delta_a}{\Delta_a + \Delta_t} \tag{S15-1}
$$

Here, $\alpha^*$ denotes the critical text weight where predictions flip, $\Delta_a = 2.4 - (-0.8) = 3.2$ denotes the acoustic margin, and $\Delta_t = 3.0 - (-1.0) = 4.0$ denotes the opposing text-shortcut margin.

<details>
<summary>Worked Solution and Numerical Verification</summary>

The critical threshold is $\alpha^* = 3.2 / 7.2 = 4/9 \approx$ **`0.4444`**. At $\alpha = 0.35$, the model predicts class **`0`** (correct); at both $\alpha = 0.50$ and $\alpha = 0.70$, it flips erroneously to class **`1`**.

</details>

**Common Pitfall**: Assuming an equal 50/50 modality blend ($\alpha = 0.50$) protects acoustic cues overlooks that a stronger text margin flips the decision as early as `0.4444`.

---

<a id="e15-02"></a>

### E15-02: Audio Attention Mass Decay in Long Acoustic Chains of Thought

**Type and Difficulty**: Dynamics Derivation · ★★☆☆ (Tier 2) | **CLI**: `python3 scripts/omni_lab.py run E07-10 --trace`

**Problem**: With $T_a = 200, \Delta_{\mathrm{mod}} = 1.6$, and $\lambda_{\mathrm{echo}} = 0.004$, compute audio attention share $A_{\mathrm{aud}}(s)$ at $s = 20$ and $s = 500$, plus chain-average and final-step shares for $L_{\mathrm{cot}} \in \{0, 20, 60, 120, 250, 500\}$.

$$
A_{\mathrm{aud}}(s) = \frac{T_a}{T_a + s \exp(\Delta_{\mathrm{mod}} + \lambda_{\mathrm{echo}} s)}, \qquad \bar{A}_{\mathrm{aud}}(L) = \frac{1}{L+1}\sum_{s=0}^{L} A_{\mathrm{aud}}(s) \tag{S15-2}
$$

Here, $A_{\mathrm{aud}}(s)$ denotes step-$s$ audio attention mass, $\bar{A}_{\mathrm{aud}}(L)$ denotes the mean share over a length-$L$ chain, $T_a$ denotes audio key count, $\Delta_{\mathrm{mod}}$ denotes text-affinity bias, and $\lambda_{\mathrm{echo}}$ denotes the self-echo growth rate.

<details>
<summary>Worked Solution and Numerical Verification</summary>

Audio attention drops from **`0.6508`** at $s = 20$ to **`0.0108`** at $s = 500$. Mean shares run `[1.0000, 0.7964, 0.5791, 0.4114, 0.2496, 0.1381]`, while terminal single-step shares fall along `[1.0000, 0.6508, 0.3461, 0.1723, 0.0561, 0.0108]`.

</details>

**Common Pitfall**: Estimating audio attention purely from token counts (`200/700 ≈ 28.6%`) misses the 26-fold extra dilution driven by exponential text affinity and self-echo.

---

<a id="e15-03"></a>

### E15-03: Naive Long-CoT Inverted Scaling vs. MGRD Positive Scaling

**Type and Difficulty**: Dynamics Modeling · ★★☆☆ (Tier 2) | **CLI**: `python3 scripts/omni_lab.py run E07-11 --trace`

**Problem**: Reusing `E15-02` parameters with $p_{\mathrm{ideal}}(L) = 0.58 + 0.34(1 - e^{-L/45})$, $p_{\mathrm{surr}} = 0.42$, and $g_{\mathrm{MGRD}}(L) = \max(\bar{A}_{\mathrm{aud}}(L), 0.78)$, calculate MGRD accuracy at $L = 400$, plus the naive peak, inverted drop, and net gain.

$$
\mathrm{Acc}(L) = g(L)\,p_{\mathrm{ideal}}(L) + \bigl(1 - g(L)\bigr)\,p_{\mathrm{surr}} \tag{S15-3}
$$

Here, $\mathrm{Acc}(L)$ denotes expected accuracy at reasoning length $L$, $g(L)$ denotes acoustic grounding strength, $p_{\mathrm{ideal}}$ denotes ideal audio-grounded accuracy, and $p_{\mathrm{surr}}$ denotes the audio-blind baseline.

<details>
<summary>Worked Solution and Numerical Verification</summary>

At $L = 400$, $p_{\mathrm{ideal}} \approx 0.91995$, giving MGRD accuracy $0.78 \times 0.91995 + 0.22 \times 0.42 =$ **`0.8100`**. Naive CoT peaks at $L = 40$ (**`0.6613`**) before collapsing to **`0.5044`** at $L = 400$ (**`-15.69 pp`**), leaving MGRD ahead by **`+30.55 pp`**.

</details>

**Common Pitfall**: Extending reasoning budgets blindly from text-LLM habits without grounding guards makes long chains perform worse than zero-thinking answers.

---

<a id="e15-04"></a>

### E15-04: Concept-Level MGRD Acoustic-Grounding Trajectory Filter

**Type and Difficulty**: Data-Filtering Accounting · ★★☆☆ (Tier 2) | **CLI**: `python3 scripts/omni_lab.py run E07-12 --trace`

**Problem**: Among 20 candidate chains, 12 answer correctly (7 high-grounding: `0.88, 0.84, 0.79, 0.76, 0.91, 0.72, 0.82`; 5 low-grounding: `0.21, 0.34, 0.18, 0.42, 0.29`) and 8 fail. At threshold $\theta_g = 0.65$, compare retained counts and mean grounding under naive filtering versus MGRD dual gating.

$$
\mathcal{D}_{\mathrm{MGRD}} = \left\{\tau_i \;\middle|\; y_i = y_i^* \land g(\tau_i) \ge \theta_g\right\}, \qquad \bar{g} = \frac{1}{|\mathcal{D}|}\sum_{\tau \in \mathcal{D}} g(\tau) \tag{S15-4}
$$

Here, $\mathcal{D}_{\mathrm{MGRD}}$ denotes the retained trajectory pool, $\tau_i$ denotes chain $i$, $y_i = y_i^*$ marks a correct answer, $g(\tau_i)$ denotes acoustic grounding, $\theta_g = 0.65$ is the gate threshold, and $\bar{g}$ denotes mean pool grounding.

<details>
<summary>Worked Solution and Numerical Verification</summary>

Naive correctness filtering keeps `12` chains with mean grounding `7.16 / 12 =` **`0.5967`**. MGRD rejects all `5` shortcut traces, keeping **`7`** chains whose mean grounding rises to `5.72 / 7 =` **`0.8171`** (**`+0.2204`** gain).

</details>

**Common Pitfall**: Self-distilling purely on answer correctness feeds text-guessed pseudo-reasoning traces back into training.

---

<a id="e15-05"></a>

### E15-05: Logit Lens Depth Convergence and LatentLens Hallucination Diagnosis

**Type and Difficulty**: Mechanistic Diagnosis · ★★★★ (Tier 4) | **CLI**: `python3 scripts/omni_lab.py run E07-14 --trace`

**Problem**: Verify 6-layer Logit Lens Top-1 and KL convergence. For an 8-frame clip (frames `2`–`4` alarm `(0.88, 0.04, 0.04, 0.04)`, 5 background frames `(0.10, 0.10, 0.10, 0.70)`), attention weights `(0.04, 0.06, 0.28, 0.32, 0.20, 0.05, 0.03, 0.02)`, and hallucinated output $\mathbf{p}_{\mathrm{dec}} = (0.08, 0.07, 0.80, 0.05)$, find total alarm attention, alignment cosine, and JSD.

$$
\mathbf{q}_{\mathrm{att}} = \sum_{t=0}^{T-1}\alpha_t \mathbf{q}_t, \qquad \mathrm{JSD}(\mathbf{q}_{\mathrm{att}} \,\|\, \mathbf{p}_{\mathrm{dec}}) = \frac{1}{2}D_{\mathrm{KL}}(\mathbf{q}_{\mathrm{att}} \,\|\, \mathbf{m}) + \frac{1}{2}D_{\mathrm{KL}}(\mathbf{p}_{\mathrm{dec}} \,\|\, \mathbf{m}) \tag{S15-5}
$$

Here, $\mathbf{q}_{\mathrm{att}}$ denotes the attention-weighted acoustic semantic distribution, $\mathbf{p}_{\mathrm{dec}}$ denotes the decoder output distribution, $\alpha_t$ denotes frame-$t$ attention weight, $\mathbf{q}_t$ denotes frame semantics, and $\mathbf{m} = (\mathbf{q}_{\mathrm{att}} + \mathbf{p}_{\mathrm{dec}})/2$ is their midpoint distribution.

<details>
<summary>Worked Solution and Numerical Verification</summary>

Logit Lens Top-1 evolves as `[1, 1, 0, 0, 0, 0]` while KL drops from **`4.1672`** to **`0.0`**. Alarm frames receive **`0.8000`** total attention, giving $\mathbf{q}_{\mathrm{att}} = (0.724, 0.052, 0.052, 0.172)$, yet cosine similarity against the hallucinated output is just **`0.1848`** with JSD **`0.3642 nats`**.

</details>

**Common Pitfall**: Assuming `0.80` attention on alarm frames rules out hallucination overlooks late-layer language priors overriding acoustic evidence.

---

<a id="e15-06"></a>

### E15-06: Long-Context RoPE Base Mismatch and High-Frequency Phase Decoherence

**Type and Difficulty**: Long-Window Positional Debugging · ★★★★ (Tier 4) | **CLI**: `python3 scripts/omni_lab.py run E21-13 --trace`

**Problem**: In a $d = 64$ head with seed `2026` (`q = k`), compare self-dot products at lags `1,024` and `3,000` for $\theta_{\mathrm{base}} = 10^6$ versus $10^4$, plus zero-lag shift error at positions `100` and `500` under matched versus mismatched bases (query $10^6$, key $10^4$).

$$
\phi_i(m, n) = \bigl(\omega_i^{(q)} - \omega_i^{(k)}\bigr) m + \omega_i^{(k)}(m - n) \tag{S15-6}
$$

Here, $\phi_i(m, n)$ denotes the relative phase of rotation pair $i$ at positions $(m, n)$, $\omega_i = \theta_{\mathrm{base}}^{-2i/d}$ denotes angular frequency, $d = 64$ is head width, and $m, n$ denote query and key indices.

<details>
<summary>Worked Solution and Numerical Verification</summary>

With $\theta_{\mathrm{base}} = 10^6$, lags `1,024 / 3,000` preserve self-dot products **`+0.703245 / +0.635807`**, whereas $10^4$ decays to **`+0.382638 / -0.164554`**. Matched bases yield strictly **`0.0`** shift error; mismatched bases leave **`0.039195`** phase drift between positions `100` and `500`.

</details>

**Common Pitfall**: Letting an inference engine silently default `rope_theta` to `10000` instead of matching checkpoint configs flips long-range correlations negative.

---

<a id="e15-07"></a>

### E15-07: Three-Tier Hierarchical Memory Token Budget for Hour-Long Audio

**Type and Difficulty**: Memory Budget Accounting · ★☆☆☆ (Tier 1) | **CLI**: `python3 scripts/omni_lab.py run V3-E15-07 --trace`

**Problem**: A 1-hour `12.5 Hz` recording uses three memory tiers: full-resolution working memory for the latest `2 min`, `16×`-compressed summaries (ceiling) for the preceding `58 min`, and `64` anchor indices of `8` tokens each. Compute raw length, hierarchical total, compression ratio, and fit within an `8,192`-token window.

$$
N_{\mathrm{hier}} = f_r T_{\mathrm{work}} + \left\lceil \frac{f_r T_{\mathrm{hist}}}{c_{\mathrm{sum}}} \right\rceil + K_{\mathrm{anc}} L_{\mathrm{anc}}, \qquad R_{\mathrm{comp}} = \frac{f_r T_{\mathrm{tot}}}{N_{\mathrm{hier}}} \tag{S15-7}
$$

Here, $N_{\mathrm{hier}}$ denotes total hierarchical tokens, $R_{\mathrm{comp}}$ denotes compression ratio, $f_r = 12.5\ \mathrm{Hz}$ is frame rate, $T_{\mathrm{tot}} = 3{,}600\ \mathrm{s}$, $T_{\mathrm{work}} = 120\ \mathrm{s}$, and $T_{\mathrm{hist}} = 3{,}480\ \mathrm{s}$ denote total, working, and historical spans, $c_{\mathrm{sum}} = 16$ is summary ratio, and $K_{\mathrm{anc}} = 64, L_{\mathrm{anc}} = 8$ denote anchor count and width.

<details>
<summary>Worked Solution and Numerical Verification</summary>

Raw audio spans **`45,000`** tokens. The three tiers sum to `1,500 + 2,719 + 512 =` **`4,731`** tokens—a **`9.5117×`** compression ratio that fits comfortably inside `8,192`.

</details>

**Common Pitfall**: Summarizing all 60 minutes (double-counting the active 2-minute window) or using floor division truncates trailing frames.

---

<a id="e15-08"></a>

### E15-08: SAKURA Multi-Hop Conditional Retention and Shortcut-Guess Rate

**Type and Difficulty**: Multi-Hop Anti-Shortcut Audit · ★★☆☆ (Tier 2) | **CLI**: `python3 scripts/omni_lab.py run V3-E15-08 --trace`

**Problem**: Across 20 items, models A and B both score `14/20` on Hop 1 (`6` wrong). On Hop 2, model A scores `12/14` (given Hop 1 right) and `1/6` (given Hop 1 wrong), while model B scores `7/14` and `5/6`. Compare marginal Hop-2 accuracy, conditional retention, and lucky-guess rate.

$$
\rho_{\mathrm{hop}} = P(h_2 = 1 \mid h_1 = 1) = \frac{N_{11}}{N_{1\cdot}}, \qquad p_{\mathrm{lucky}} = P(h_2 = 1 \mid h_1 = 0) = \frac{N_{01}}{N_{0\cdot}} \tag{S15-8}
$$

Here, $\rho_{\mathrm{hop}}$ denotes multi-hop conditional retention, $p_{\mathrm{lucky}}$ denotes lucky-guess rate after perception failure, $h_1, h_2 \in \{0, 1\}$ denote per-hop indicators, and $N_{11}, N_{1\cdot}, N_{01}, N_{0\cdot}$ denote contingency counts.

<details>
<summary>Worked Solution and Numerical Verification</summary>

Both models hit `0.7000` on Hop 1 and sit only `5 pp` apart on marginal Hop 2 (`0.6500` vs. `0.6000`). Conditioning exposes the gap: model A achieves **`0.8571`** retention and **`0.1667`** lucky guesses, whereas model B drops to **`0.5000`** retention with **`0.8333`** lucky guesses, tripping the shortcut alarm.

</details>

**Common Pitfall**: Reporting only marginal Hop-2 accuracy without conditioning on `hop1=1` and `hop1=0` masks inflated scores from shortcut-guessing models.

---

<a id="e15-09"></a>

### E15-09: Long-Audio `<think>` Length and Acoustic-Anchor Coverage Gate

**Type and Difficulty**: Reasoning Gate Audit · ★★☆☆ (Tier 2) | **CLI**: `python3 scripts/omni_lab.py run V3-E15-09 --trace`

**Problem**: Under a gate requiring at least `2` acoustic anchors and at most `400` tokens, audit three traces: `c1` (`180` tokens / `3` anchors), `c2` (`620` tokens / `0` anchors), and `c3` (`240` tokens / `2` anchors).

$$
\mathrm{Pass}(c) = \mathbb{I}\bigl(A(c) \ge A_{\min}\bigr)\cdot \mathbb{I}\bigl(L(c) \le L_{\max}\bigr) \tag{S15-9}
$$

Here, $\mathrm{Pass}(c) \in \{0, 1\}$ denotes acceptance of trace $c$, $A(c)$ denotes acoustic-evidence anchor count, $L(c)$ denotes chain length, and $A_{\min} = 2, L_{\max} = 400$ denote minimum anchors and maximum length.

<details>
<summary>Worked Solution and Numerical Verification</summary>

Exactly **`2/3`** traces pass (`c1` and `c3`), while the unanchored over-length trace **`c2`** is blocked cleanly.

</details>

**Common Pitfall**: Rewarding longer reasoning chains without enforcing acoustic-anchor coverage trains models to pad answers with empty verbal repetition.

---

<a id="e15-10"></a>

### E15-10: Physically Symmetric RoPE Attention Dilution and Periodic Re-Injection Recovery

**Type and Difficulty**: Symmetric Kernel and Re-Injection Simulation · ★★★☆ (Tier 3) | **CLI**: `python3 scripts/omni_lab.py run V3-E15-10 --trace`

**Problem**: Verify even symmetry $K_{\mathrm{rope}}(\Delta) \equiv K_{\mathrm{rope}}(-\Delta)$. Simulate baseline audio attention share at $k \in \{10, 100, 400\}$, plus recovered share and net gain at $k = 400$ after enabling periodic re-injection with attention bias.

$$
K_{\mathrm{rope}}(\Delta) = \frac{1}{d/2}\sum_{i=0}^{d/2-1}\cos(\omega_i \Delta) = K_{\mathrm{rope}}(-\Delta), \qquad \Delta_{\mathrm{rec}} = A_{\mathrm{reinj+bias}}(400) - A_{\mathrm{base}}(400) \tag{S15-10}
$$

Here, $K_{\mathrm{rope}}(\Delta)$ denotes the symmetric RoPE kernel at lag $\Delta$, $d$ denotes head dimension, $\omega_i$ denotes rotation pair $i$'s frequency, $A_{\mathrm{base}}(400)$ and $A_{\mathrm{reinj+bias}}(400)$ denote baseline and intervened audio attention at $k = 400$, and $\Delta_{\mathrm{rec}}$ denotes net recovery.

<details>
<summary>Worked Solution and Numerical Verification</summary>

Kernel symmetry error is strictly **`0.0`**. Baseline audio attention decays monotonically from **`0.584269`** to **`0.150283`** and **`0.043009`**. Enabling periodic re-injection plus bias at `k = 400` lifts audio share to **`0.356790`**, a **`+0.313781`** net recovery.

</details>

**Common Pitfall**: Applying distance decay only to audio keys while leaving past reasoning tokens undecayed misrepresents physical RoPE and distorts self-echo dominance.

---

<a id="e15-11"></a>

### E15-11: Counterfactual Audio-Blinding Filter Gate $\Delta_{\mathrm{blind}} \ge 0.25$

**Type and Difficulty**: Counterfactual Causal Gating · ★★★☆ (Tier 3) | **CLI**: `python3 scripts/omni_lab.py run V3-E15-11 --trace`

**Problem**: Audit three examples under $\Delta_{\mathrm{blind}} = P_{\mathrm{orig}} - \max(P_0, P_{\mathrm{noise}}) \ge 0.25$: genuine listening `(0.91, 0.28, 0.31)`, text guessing `(0.88, 0.84, 0.82)`, and borderline `(0.62, 0.40, 0.45)`.

$$
\Delta_{\mathrm{blind}} = P(y^* \mid \mathbf{a}, q) - \max\!\bigl(P(y^* \mid \mathbf{0}, q),\ P(y^* \mid \boldsymbol{\epsilon}, q)\bigr) \ge 0.25 \tag{S15-11}
$$

Here, $\Delta_{\mathrm{blind}}$ denotes the counterfactual audio-blinding confidence gap, $y^*$ denotes the target answer, $q$ denotes the prompt, and $\mathbf{a}, \mathbf{0}, \boldsymbol{\epsilon}$ denote original audio, zero silence, and energy-matched noise.

<details>
<summary>Worked Solution and Numerical Verification</summary>

Computed gaps are **`0.6000`** (accept), **`0.0400`** (reject text guess), and **`0.1700`** (reject borderline sample).

</details>

**Common Pitfall**: Testing only all-zero silence without energy-matched white noise lets fake listeners pass by detecting mere nonzero input energy.

---

<a id="e15-12"></a>

### E15-12: Local Replay Tool (`12.5` vs. `100 Hz`) and 5-Frame Dynamic Merge Conservation

**Type and Difficulty**: Temporal Resolution and Conservation · ★★★★ (Tier 4) | **CLI**: `python3 scripts/omni_lab.py run V3-E15-12 --trace`

**Problem**: Compare resolved peak counts for two closely spaced impulses under `12.5 Hz` coarse scanning versus `100 Hz` local replay. Then merge `5` steady `80 ms` frames at cosine threshold `0.95` and verify super-frame count plus total duration conservation.

$$
\Delta t_{\mathrm{super}} = \sum_{j \in \mathcal{G}} \Delta t_j, \qquad \sum_{k=1}^{K'} \Delta t_{\mathrm{super}, k} \equiv \sum_{t=1}^{T} \Delta t_t \tag{S15-12}
$$

Here, $\Delta t_{\mathrm{super}}$ denotes the physical span of a merged super-frame, $\mathcal{G}$ denotes the group of adjacent similar frames, $\Delta t_j$ denotes each raw frame span, and $K', T$ denote post-merge and pre-merge frame counts.

<details>
<summary>Worked Solution and Numerical Verification</summary>

Coarse `12.5 Hz` (`80 ms` step) resolves only **`1`** merged peak, whereas `100 Hz` replay cleanly separates **`2`** peaks. Merging the 5 steady frames produces **`1`** super-frame conserving total duration at **`400.0 ms`** (error $< 10^{-12}$).

</details>

**Common Pitfall**: Dropping redundant frames without accumulating their durations into timestamp metadata causes systematic drift in downstream event localization.

---

## Supplementary Notes for End-of-Chapter Review Questions

<details>
<summary>Expand supplementary notes (parameter-sweep and standalone review hints)</summary>

- **`q-e15-01` (Quick mental check for inverted scaling and four factors)**: Using $A_{\mathrm{aud}}(k) = 2/(2 + 4.5k)$ gives $2/11 \approx \mathbf{18.18\%}$ at $k = 2$, $2/92 \approx \mathbf{2.17\%}$ at $k = 20$, and $2/452 \approx \mathbf{0.44\%}$ at $k = 100$ (exact $e^{1.5} \approx 4.4817$ yields `18.24% / 2.18% / 0.44%`). Four factors—symmetric RoPE decay, growing text key counts, cross-modal affinity bias, and text self-echo—compound past turning point $L^*$ until acoustic evidence drowns out, producing inverted scaling.
- **`q-e15-02` (`SAKURA` conditional retention calculation)**: Across `1,000` samples, $\mathrm{Acc}_{\mathrm{single}} = 840/1000 = \mathbf{84.0\%}$, $\mathrm{Acc}_{\mathrm{multi}} = 462/1000 = \mathbf{46.2\%}$, absolute drop $\Delta_{\mathrm{hop}} = \mathbf{37.8\ \mathrm{pp}}$, and conditional retention $\rho_{\mathrm{hop}} = 420/840 = \mathbf{50.0\%}$. The remaining `42` correct multi-hop answers lie inside the `160` Hop-1 failures (lucky-guess rate $42/160 = \mathbf{26.25\%}$), exposing modality-island text guessing.
- **`q-e15-04` (Symmetric log-envelope and hinge-floor derivative)**: Physical RoPE applies the same relative-distance decay to both audio keys and earlier reasoning tokens, so past text keys must also include $-\gamma_{\mathrm{rope}}\ln(1+k-j)$ to avoid misestimating old-text weight. For $\mathcal{L}_{\mathrm{floor}} = \max(0, \tau_{\mathrm{floor}} - A_{\mathrm{aud}})^2$, the derivative is $-2(\tau_{\mathrm{floor}} - A_{\mathrm{aud}}) < 0$ when $A_{\mathrm{aud}} < \tau_{\mathrm{floor}}$ (pulling audio attention up) and **`0`** when $A_{\mathrm{aud}} \ge \tau_{\mathrm{floor}}$ (leaving healthy steps untouched).
- **`q-e15-05` (MGRD blinding gate on three traces)**: With threshold $\theta_g = 0.25$: Trace A gives $0.91 - 0.22 = \mathbf{0.69 \ge 0.25}$ (**accept**); Trace B gives $0.88 - 0.86 = \mathbf{0.02 < 0.25}$ (**reject**, pure text guess); Trace C gives $0.62 - 0.45 = \mathbf{0.17 < 0.25}$ (**reject**, weak acoustic reliance).
- **`q-e15-06` (`crop_and_zoom` `30 min` token ledger)**: Over $D = 1{,}800\ \mathrm{s}$, continuous `100 Hz` requires `180,000` tokens. By Equation `(15-9)`, a `12.5 Hz` coarse scan (`22,500` tokens) plus `3 × 2.0 = 6.0 s` of `100 Hz` zoom (`600` tokens) totals **`23,100`** tokens, saving $\eta_{\mathrm{save}} = 1 - 23{,}100/180{,}000 = \mathbf{87.17\%}$ (or `23,025` tokens / `87.21%` if deducting `75` overlapped coarse frames). Two `12 ms` pulses separated by `30 ms` span `54 ms < 80 ms`, collapsing into one `12.5 Hz` bin and erasing the valley.
- **`q-e15-07` (Dynamic merge timestamp conservation)**: The three segments merge into `5` super-tokens: `[0, 400] ms` (`5` steady frames merged into `400 ms`), `[400, 410] ms`, `[410, 420] ms`, `[420, 430] ms` (`3` transient `10 ms` frames kept intact), and `[430, 750] ms` (`4` steady frames merged into `320 ms`). Total duration $400 + 30 + 320 = \mathbf{750\ \mathrm{ms}}$ matches raw audio with **`0.0 ms`** error.
- **`q-e15-08` (`2`-hour in-cabin four-engine architecture)**: Combine hierarchical memory (latest `2 min` full-frame working buffer + prior `118 min` at `16×` summary plus event anchors), dynamic frame merging to compress silence and steady road noise, and a ring-buffered DeltaNet/summary cache for bounded VRAM. When brake anomalies or exact quote queries arrive, anchor indices narrow candidate seconds before `crop_and_zoom` switches to `100 Hz` replay with speaker verification to return millisecond boundaries.

</details>
