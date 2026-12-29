# Chapter 15 · Acoustic Multi-Hop Reasoning, Long-Context Memory, and Audio Tool-Calling

🌐 [简体中文](../chapters/15_acoustic-reasoning-long-memory.md) ｜ **English**

> **Vol.2 Positioning and Reading Guide**: This chapter examines the "slow thinking and long memory" machinery inside an omni-modal language model's reasoning core. It explains why long-chain acoustic reasoning triggers inverted scaling, how symmetric RoPE attention re-injection and counterfactual gating keep inference anchored to raw sound, and how the four `Think-with-Audio` auditory tools plus hour-scale memory engines break through low-frame-rate and long-context ceilings.
>
> - **Dual-Track Reading Path (`Skip-to-Delta`)**: Algorithm researchers already comfortable with text-only reasoning models and chain-of-thought (CoT) can skip the System 1 / System 2 primer in §15.1.1 and jump straight to §15.1.2 (`SAKURA` single-hop vs. multi-hop drop-off), §15.2 (four-factor attention decay and symmetric RoPE re-injection), and §15.3 (five acoustic Thinker lineages and counterfactual audio-blind audits). Systems engineers focused on long-audio QA, podcast retrieval, and tool-calling deployment should read §15.4 (`crop_and_zoom` local high-rate zoom saving `87.3%` of tokens) and §15.5 (dynamic frame-rate timestamp conservation and four hour-scale memory engines).
> - **Estimated Reading Budget**: High-level scan `20 min` | Full section-by-section reading and derivations `55 min` | Running kernel `G22`, micro-toy `toy15`, and listening to all `10` real multi-hop audio clips `30 min`.
> - **Cross-Volume Scope and Companion Assets**: Full mathematical derivations of reinforcement learning policy gradients, group relative advantage (GRPO / GSPO), and unbiased KL estimators live exclusively in the Vol.4 reinforcement learning chapter; this chapter focuses strictly on acoustic reasoning paradigms, thought structure, and anti-blindness gating. The companion zero-GPU NumPy kernel is [`codes/kernels/g22_rope_decay_reinject.py`](../codes/kernels/g22_rope_decay_reinject.py), the audible collapse micro-toy is [`codes/toys/toy15_audio_zoom_and_mgrd_rl.py`](../codes/toys/toy15_audio_zoom_and_mgrd_rl.py) (`omni_lab.py toy 15`), and the interactive lab is [Sim-17 Audio Reasoning and Sarcasm Micro-Simulator](../assets/readme/lab/sim17_audio_reasoning_sarcasm.html?lang=en).

After dissecting how mainstream omni-modal Thinker backbones encode, align, and route audio, engineers often expect a straightforward payoff: once a strong encoder feeds waveforms into a large language model, turning on `<think>` slow reasoning should let the model solve multi-hop acoustic QA and hour-long recordings just like math word problems. Real benchmarks and production logs tell a harsher story. The longer a scratchpad grows, the more the model acts as if it unplugged its headphones and forgot the raw sound. On single-hop questions such as "What animal is in the clip?", accuracy exceeds `80%`, yet switching to a two-hop question about that animal's habitat or physiology causes accuracy to collapse. On hour-long meetings, even million-token context windows routinely drift on second-level event localization. This chapter follows the engineering progression from why long chains go audio-blind, through attention-decay modeling and re-injection, to modern reasoning Thinkers, auditory zoom tools, and hour-scale memory.

> **Minimal Operational Metrics Box (Full Benchmarks and Evaluation Rules in Vol.5 Evaluation Chapter)**
>
> - **Multi-Hop Reasoning and Chain-Break Diagnosis**: Single-hop accuracy $\mathrm{Acc}_{\mathrm{single}} \uparrow$ measures basic source or attribute perception. Conditional multi-hop retention $\rho_{\mathrm{hop}} = P(\mathrm{Multi}=1 \mid \mathrm{Single}=1) \uparrow$ measures whether the model can still reason correctly once it hears the right entity.
> - **Counterfactual Net Audio Gain**: Net audio gain $\Delta_{\mathrm{audio}} = \mathrm{Acc}_{\mathrm{audio}} - \mathrm{Acc}_{\mathrm{blind}} \uparrow$ re-evaluates identical questions on raw audio versus equal-length silence or matched-energy Gaussian noise, stripping away inflated scores won purely from text priors.
> - **Long-Horizon Localization and Counting**: Event counting must report exact-match accuracy under shared export gain and explicit frame-rate contracts. Hour-scale localization must report temporal IoU (`tIoU`) alongside event-level F1 so coarse summary accuracy is never conflated with second-level localization.

### Core Chapter Symbols

| Symbol | Meaning and Engineering Intuition | First Seen |
|---|---|---|
| $\rho_{\mathrm{hop}},\ \Delta_{\mathrm{mod}}$ | Conditional multi-hop retention rate and text-over-audio cross-modal affinity bias | §15.1.2 |
| $A_{\mathrm{aud}}(s),\ \bar{A}_{\mathrm{aud}}(L_{\mathrm{cot}}),\ L^*$ | Step-$s$ audio attention share, chain-mean share, and inverted-scaling peak length | §15.2.1 |
| $K_{\mathrm{rope}}(\Delta),\ \theta_j,\ b_{\mathrm{aud}},\ \tau_{\mathrm{floor}}$ | Physically symmetric RoPE kernel, angular frequency, audio re-injection bias, and attention floor | §15.2.2 |
| $\Delta_{\mathrm{audio}},\ g_{\mathrm{MGRD}},\ \theta_g$ | Net audio gain, MGRD counterfactual mute gate, and confidence-gain threshold | §15.3.4 |
| $f_r^{\mathrm{coarse}},\ f_r^{\mathrm{fine}},\ N_{\mathrm{zoom}}$ | Coarse scan rate (`12.5 Hz`), local zoom rate (`100 Hz`), and total zoomed token budget | §15.4.2 |
| $\Delta t_j,\ t_k,\ \tau_{\mathrm{merge}},\ \mathbf{h}_t$ | Merged frame duration, conserved physical timestamp, merge similarity threshold, and SSM state | §15.5.2 |

---

<a name="sec-15-1"></a>

## 15.1 Fast Intuition vs. Slow Thinking, SAKURA Multi-Hop Cliffs, and Inverted Scaling

Before writing equations, consider a single real audio clip that shatters the myth that longer scratchpads always yield smarter answers. Feed a model the `3.14 s` Mandarin clip [`sarcasm_zh_ironic.wav`](../assets/audio/v2/scenes/sarcasm_zh_ironic.wav), whose literal wording translates to `"Sure, you're just brilliant!"`. Acoustically, the delivery drips with sarcasm: a `0.5 s` opening sigh, speaking duration stretched `2.58×` slower than sincere praise, median fundamental frequency depressed to `139 Hz` with a flat contour (`30 Hz` interquartile range), and a cold `360 ms` mid-utterance pause. Allowed to generate an unconstrained long chain of thought, the model briefly notes slow pacing early on. By thinking token `150`, however, it keeps echoing its own transcript ("approving phrase, strong positive adjective, exclamation mark") and confidently predicts "sincere praise, happy mood." Worse still, on other multi-hop multiple-choice audio sets, replacing the entire waveform with silence lets many "deep reasoning" models keep guessing a large fraction of answers correctly from text co-occurrence alone.

<a name="sec-15-1-1"></a>

### 15.1.1 System 1 Fast Intuition and the Four-Step System 2 Acoustic Protocol

Borrowing dual-process terminology from cognitive science, an omni-modal Thinker must switch dynamically between two distinct inference regimes. **Fast intuition (System 1)** emits no internal scratchpad and decodes a reply straight from the audio prefix, keeping time-to-first-token below `250 ms`. That profile fits simple voice commands, routine transcription, clear emotional acknowledgement, and full-duplex small talk. Forcing a 300-word monologue before answering "Set the living-room AC to 26 degrees" adds seconds of dead air and ruins conversational flow.

When an utterance exhibits literal-versus-prosodic conflict, multi-source temporal causality, fast transient counting, or multi-hop world knowledge, a single intuitive forward pass lacks working memory for intermediate variables and verification. The model must then engage **slow thinking (System 2)**. Audio slow thinking differs fundamentally from text math: text numbers are discrete, unambiguous tokens, whereas audio evidence is continuous, overlapping, and noisy. To stop `<think>` blocks from drifting into acoustic hallucination, production systems enforce an auditable **four-step acoustic slow-thinking protocol**:

```text
Input audio: sarcasm_zh_ironic.wav (3.14 s, median f0 139 Hz, IQR 30 Hz, opening sigh + 360 ms pause)
======================================================================
[Track A - Ungrounded Textual Surrogate Reasoning (TSR, drifts off-audio)]
1. Transcript: "Sure, you're just brilliant!" (Mandarin sarcastic delivery)
2. Lexical parse: "Sure" signals approval; "brilliant" is strong praise.
3. Pragmatic guess: Exclamation marks in daily speech usually express enthusiasm.
4. (By step 150: audio attention drops below 13%; reasoning attends mostly to prior text)
5. Self-reinforcement: Approval plus strong positive wording implies happy praise.
6. Conclusion: The speaker is offering sincere praise.                    [WRONG]

[Track B - Four-Step Acoustically Grounded Thinking (ATT, anchored to sound)]
1. [Hop 1 - Timestamped Acoustic Anchoring] [0.0-0.5 s] Opening sigh; [0.6-3.1 s] literal
   praise delivered 2.58x slower than sincere baseline.
2. [Hop 2 - Physical & Paralinguistic Attribution] Median f0 depressed to 139 Hz with flat
   contour (IQR 30 Hz) and a cold 360 ms mid-sentence pause.
3. [Hop 3 - Cross-Modal Pragmatic Deduction] Strong positive wording clashes sharply with
   flat, slow, sigh-prefixed prosody.
4. [Hop 4 - Counterfactual Self-Check] Stripping prosody flips the text toward praise, so
   the verdict depends directly on acoustic cues.
5. Conclusion: The speaker is delivering cold sarcasm.                    [CORRECT]
```

Comparing the two tracks clarifies where slow thinking's real value lies. Writing longer text does not help by itself; the gain comes from **forcing the model to pin millisecond-stamped acoustic facts into the context first (Hops 1 and 2)**, running deduction strictly over those anchored facts (Hop 3), and verifying counterfactually that the conclusion is driven by sound rather than text priors (Hop 4). Skipping Hop 1 drops the model straight into **Textual Surrogate Reasoning (TSR)**.

<a name="sec-15-1-2"></a>

### 15.1.2 `SAKURA` Single-Hop vs. Multi-Hop Cliffs and Latent Representation Breaks

Even without long scratchpads, multi-hop acoustic reasoning exhibits a striking cognitive discontinuity. **`SAKURA`** (Yang et al., 2025, `arXiv:2505.13237`) pairs single-hop and multi-hop queries across four acoustic attributes: animal, emotion, gender, and language. A single-hop item asks directly "What animal is heard in the clip?" (such as elephant, frog, or sheep), whereas its paired multi-hop item omits the entity name from both prompt and choices and asks "Which physiological or ecological trait belongs to the animal making this sound?"

![Figure 15-1 (PF-48): Overview of SAKURA single-hop auditory perception versus cross-modal multi-hop reasoning drop-off (CC BY 4.0, adapted from Yang et al., arXiv:2505.13237 Fig. 1)](../figures/papers/tier1/PF-48.png)

*Figure 15-1 (PF-48) illustrates the core diagnostic setup of `SAKURA` (CC BY 4.0, from Yang et al., `arXiv:2505.13237` Fig. 1): evaluating the same clip on single-hop source recognition and multi-hop knowledge deduction reveals how many omni-modal models hear the source accurately yet fail on the very next reasoning step.*

To quantify this drop-off without conflating it with differences in raw perception strength, we compute both the **conditional multi-hop retention rate** $\rho_{\mathrm{hop}}$ and the **cross-modal transmission drop** $\Delta_{\mathrm{hop}}$:

$$
\rho_{\mathrm{hop}} = P\bigl(Y_{\mathrm{multi}} = 1 \mid Y_{\mathrm{single}} = 1\bigr) = \frac{\lvert\mathcal{S}_{\mathrm{single}=1} \cap \mathcal{S}_{\mathrm{multi}=1}\rvert}{\lvert\mathcal{S}_{\mathrm{single}=1}\rvert}, \qquad
\Delta_{\mathrm{hop}} = \mathrm{Acc}_{\mathrm{single}} - \mathrm{Acc}_{\mathrm{multi}}
\tag{15-1}
$$

Here, $Y_{\mathrm{single}}, Y_{\mathrm{multi}} \in \{0, 1\}$ indicate correctness on the paired single-hop perception and multi-hop reasoning items for the same clip, $\mathcal{S}_{\mathrm{single}=1}$ is the subset solved on single-hop, and $\mathrm{Acc}_{\mathrm{single}}$ and $\mathrm{Acc}_{\mathrm{multi}}$ are full-set accuracies. Suppose a model scores `85%` on single-hop animal recognition and `92%` on the matching text-only knowledge question ("elephant"). Naive independence predicts roughly `0.85 × 0.92 ≈ 78%` on audio multi-hop. Yet in `SAKURA`, many mainstream audio LLMs plummet to `40%–55%`, leaving $\rho_{\mathrm{hop}}$ far below the text branch.

The underlying failure is **latent modality isolation**. Audio tokens projected into the Thinker form linearly separable "elephant call" clusters in early-to-middle layers—enough for a classification readout to emit the word `elephant`. However, pretraining and instruction tuning mostly expose shallow "audio → short label or caption" mappings, never wiring continuous acoustic states cleanly into the deep MLP knowledge-retrieval circuits of the language backbone. Asking for a two-hop answer in one shot fails to trigger the "elephant → largest land mammal / trunk / herd" pathway. Once structured slow thinking forces Hop 1 to emit "low-frequency elephant trumpet detected," that self-generated text token bridges modalities and reconnects the language backbone's deep knowledge store, lifting $\rho_{\mathrm{hop}}$ back toward text parity.

<a name="sec-15-1-3"></a>

### 15.1.3 Four Drivers of Inverted Scaling and a Quick Mental Check

Writing explicit intermediate steps fixes `SAKURA`'s latent break, yet immediately exposes the opposite cliff: **Inverted Scaling**. In text math and coding, longer test-time thinking generally raises accuracy monotonically. In audio reasoning, letting a model emit hundreds of unconstrained `<think>` tokens causes accuracy to rise briefly, peak, and then fall steadily—often dropping below zero-thinking fast intuition. Four compounding mechanisms drive this reversal:

1. **RoPE relative-distance decay**: High-frequency channels in Rotary Position Embedding (RoPE) oscillate out of phase as relative separation $\Delta$ grows, shrinking effective inner products between late decoding queries and the leading audio prefix while rewarding freshly written thinking tokens with minimum distance.
2. **Linear token-count dilution**: The audio prefix length $L_a$ stays fixed for a clip (`50` tokens for `4 s` at `12.5 Hz`), while thinking tokens $k$ grow every step, inflating the text share in the Softmax denominator.
3. **Softmax amplification of cross-modal affinity bias**: After trillion-token text pretraining, text queries and text keys inhabit tightly aligned subspaces, giving text keys a positive affinity bias $\Delta_{\mathrm{mod}} > 0$ that $\exp(\cdot)$ magnifies into multi-fold weight dominance.
4. **Text priors and self-echo amplification**: Early draft guesses—even slightly flawed ones—remain as high-confidence text keys that resonate strongly with later queries, creating a **self-echo** loop that drowns out faint acoustic counter-evidence.

A quick mental check reveals how fast token dilution plus affinity bias crushes audio attention. Take a toy clip with `2` equal-weight audio tokens (baseline logit `0`) and `2` generated thinking tokens, assuming a text-over-text affinity edge of $\Delta_{\mathrm{mod}} = +1.5$ (exponential factor $e^{1.5} \approx 4.5$). The total audio attention share is:

$$
A_{\mathrm{aud}}(k = 2) = \frac{2 \times 1}{2 \times 1 + 2 \times 4.5} = \frac{2}{2 + 9} = \frac{2}{11} \approx \mathbf{18.2\%}
$$

Here, $k = 2$ is the current thinking-token count, the numerator `2` is fixed audio weight, and the denominator `2 + 9` sums audio and thinking-token weights. Now expand the scratchpad `10×` to $k = 20$ thinking tokens while the audio stays fixed at `2` tokens. Even before adding RoPE decay or self-echo growth, the audio share collapses to:

$$
A_{\mathrm{aud}}(k = 20) = \frac{2 \times 1}{2 \times 1 + 20 \times 4.5} = \frac{2}{2 + 90} = \frac{2}{92} \approx \mathbf{2.17\%} \approx \mathbf{2.2\%}
$$

Here, $k = 20$ reflects the `10×` scratchpad expansion, pushing text denominator weight to `90` and squeezing audio weight down to `2.2%`. Just tenfold scratchpad growth slices audio's voice in attention from `18%` to `2.2%`. Add RoPE distance decay and self-echo accumulation on top, and after a few hundred steps the audio prefix becomes ornamental.

---

<a name="sec-15-2"></a>

## 15.2 Inverted-Scaling Dynamics and Symmetric RoPE Attention Re-Injection (`G22`)

Turning "long thinking forgets the sound" from an anecdote into an engineerable control problem requires two layers of modeling. First, we write the master attention-dilution equation with self-echo and locate the exact inverted-scaling peak $L^*$. Second, we introduce the physically symmetric RoPE distance kernel and periodic anchor re-injection implemented in zero-GPU kernel `G22`, measuring how effectively it pulls collapsed audio attention back into the safe operating band.

<a name="sec-15-2-1"></a>

### 15.2.1 Master Long-Chain Audio Attention Dilution Equation and Peak $L^*$

Picture the audio prefix as $T_a$ spectrogram evidence cards on a desk; every thinking step $s$ stacks a higher-affinity text note card on top. Setting the baseline audio-key logit to `0` and giving text keys both cross-modal bias $\Delta_{\mathrm{mod}}$ and linear self-echo growth $\lambda_{\mathrm{echo}} s$, the step-$s$ audio attention share $A_{\mathrm{aud}}(s)$ and chain-average share $\bar{A}_{\mathrm{aud}}(L_{\mathrm{cot}})$ over length $L_{\mathrm{cot}}$ follow:

$$
A_{\mathrm{aud}}(s) = \frac{T_a}{T_a + s\,\exp\!\bigl(\Delta_{\mathrm{mod}} + \lambda_{\mathrm{echo}} s\bigr)}, \qquad
\bar{A}_{\mathrm{aud}}(L_{\mathrm{cot}}) = \frac{1}{L_{\mathrm{cot}}}\sum_{s=1}^{L_{\mathrm{cot}}} A_{\mathrm{aud}}(s)
\tag{15-2}
$$

Here, $T_a$ is the audio prefix token count, $s \in \{1, \dots, L_{\mathrm{cot}}\}$ indexes decoding steps, $\Delta_{\mathrm{mod}} > 0$ is text cross-modal affinity advantage, $\lambda_{\mathrm{echo}} \ge 0$ is the self-echo accumulation rate, and $A_{\mathrm{aud}}(s)$ and $\bar{A}_{\mathrm{aud}}(L_{\mathrm{cot}})$ are the per-step and chain-mean audio attention shares.

Plug in the calibrated reference values $T_a = 200,\ \Delta_{\mathrm{mod}} = 1.6,\ \lambda_{\mathrm{echo}} = 0.004$ (with $e^{1.6} \approx 5.0$). At step `1`, the competing text term is just `5`, leaving audio at `97.6%`. By step `60`, competition rises to `378` and audio drops to `34.6%`. By step `150`, it sinks to `12.9%`. At step `500`, $e^{3.6} \approx 36.6$ drives the text denominator to `18,299`, leaving audio at **`1.1%`**. Turning off self-echo ($\lambda_{\mathrm{echo}} = 0$) leaves `7.5%` at step `500`, confirming that late exponential collapse is powered by self-echo snowballing.

![Figure 15-2 (15-SVG-0): Long-chain audio attention dilution curves versus temporal blindness under global average pooling](../figures_en/svg/svg_ch07_attn_dilution.svg)

*Figure 15-2 (15-SVG-0) compares self-echo dilution (red), no-echo gradual decay (orange dashed), and acoustically grounded floor retention (green) across thinking lengths on the left, while the right panel illustrates how global average pooling makes "laugh then scold" indistinguishable from "scold then laugh."*

As thinking lengthens, two opposing forces compete. Logical decomposition brings diminishing ideal reasoning gain $p_{\mathrm{ideal}}(L_{\mathrm{cot}}) = p_0 + \Delta p_{\mathrm{reason}}(1 - e^{-L_{\mathrm{cot}}/L_0})$, while chain-level acoustic grounding $g(L_{\mathrm{cot}}) \in [0, 1]$ decays alongside $\bar{A}_{\mathrm{aud}}(L_{\mathrm{cot}})$, pulling an ungrounded model back toward the text-surrogate guess rate $p_{\mathrm{surr}} < p_0$. Expected accuracy is their convex combination:

$$
\mathrm{Acc}(L_{\mathrm{cot}}) = g(L_{\mathrm{cot}})\,p_{\mathrm{ideal}}(L_{\mathrm{cot}}) + \bigl(1 - g(L_{\mathrm{cot}})\bigr)\,p_{\mathrm{surr}}
\tag{15-3}
$$

Here, $p_0$ is zero-thinking fast-answer accuracy, $\Delta p_{\mathrm{reason}}$ is maximum reasoning gain, $L_0$ is the characteristic reasoning scale, $g(L_{\mathrm{cot}})$ is acoustic grounding strength, and $p_{\mathrm{surr}}$ is ungrounded textual-surrogate accuracy. With calibrated parameters $p_0 = 0.58,\ \Delta p_{\mathrm{reason}} = 0.34,\ L_0 = 45,\ p_{\mathrm{surr}} = 0.42$, the table below contrasts naive ungrounded chains against an acoustically grounded floor $g_{\mathrm{floor}} = 0.78$:

| Chain Length $L_{\mathrm{cot}}$ | Chain-Mean Audio Share $\bar{A}_{\mathrm{aud}}$ | Ideal Grounded Ceiling $p_{\mathrm{ideal}}$ | Naive Ungrounded Accuracy | Acoustically Grounded Accuracy (Floor `0.78`) |
|---:|---:|---:|---:|---:|
| `0` (Fast intuition) | `100.0%` | `58.0%` | `58.0%` | `58.0%` |
| `20` | `79.6%` | `70.2%` | `64.5%` | `64.5%` |
| **`44` (Exact peak $L^*$)** | `65.0%` | `79.2%` | **`66.2%`** | `71.0%` |
| **`400` (Long CoT)** | `16.9%` | `92.0%` | **`50.4%` (-15.8 pp)** | **`81.0%` (+30.6 pp)** |

Before the exact turning point $L^* = 44$, positive reasoning gains dominate and scratchpads help. Past $L^* = 44$, grounding loss overwhelms logic gains: by step `400`, accuracy falls to `50.4%`, worse than zero-thinking `58.0%`. Maintaining a grounding floor $g_{\mathrm{floor}} = 0.78$ via architecture or training turns that collapse into monotonic scaling up to `81.0%`—a `30.6 pp` gain over naive long CoT.

![Figure 15-3 (Fig. 38): Audio CoT inverted-scaling turning point versus acoustically grounded scaling and long-chain attention dilution simulation](../figures_en/fig38_ch07_audio_cot_inverted_scaling.png)

*Figure 15-3 (Fig. 38) plots the inverted-scaling turning point (left) alongside per-step audio attention plunging below the `10%` warning line after roughly one hundred steps (right).*

<details data-pdf-mode="open-compact">
<summary>Advanced Derivation (T3): First-Order Stationary Condition for Peak $L^*$ and Two-Regime Limits</summary>

Differentiating Eq. `(15-3)` with respect to chain length $L$ and setting the derivative to zero gives:

$$
\frac{\mathrm{d}\mathrm{Acc}}{\mathrm{d}L} = g(L)\,p'_{\mathrm{ideal}}(L) + g'(L)\,\bigl(p_{\mathrm{ideal}}(L) - p_{\mathrm{surr}}\bigr) = 0
$$

Because $p'_{\mathrm{ideal}}(L) = \frac{\Delta p_{\mathrm{reason}}}{L_0} e^{-L/L_0} > 0$ decays exponentially with $L$, while $g'(L) < 0$ and the gap $p_{\mathrm{ideal}}(L) - p_{\mathrm{surr}} > 0$ widens monotonically, the two terms balance at a unique stationary point $L^*$. In the short regime ($L < L^*$), the first term dominates; in the long regime ($L > L^*$), the negative second term drives accuracy down toward $p_{\mathrm{surr}} = 0.42$. Once re-injection or counterfactual grounding locks $g(L) \ge g_{\mathrm{floor}} = 0.78$, we have $g'(L) = 0$ and accuracy rises monotonically toward $0.78 \times 0.92 + 0.22 \times 0.42 = 0.810$.

</details>

<a name="sec-15-2-2"></a>

### 15.2.2 Physically Symmetric RoPE Decay Kernel and Periodic Re-Injection (`G22` Verified)

Eq. `(15-2)` captures dilution through lumped parameters, but inside a real Transformer decoder, positional decay comes directly from cosine interference across RoPE frequency pairs. For head dimension $d_k$ and RoPE base $\theta_{\mathrm{base}}$, assuming zero-mean unit-variance query and key components, the expected inner-product kernel at relative offset $\Delta = p_q - p_k$ is strictly **even-symmetric**:

$$
\theta_j = \theta_{\mathrm{base}}^{-2j/d_k}, \qquad
K_{\mathrm{rope}}(\Delta) = \frac{2}{d_k}\sum_{j=0}^{d_k/2 - 1} \cos(\Delta\,\theta_j), \qquad
K_{\mathrm{rope}}(\Delta) \equiv K_{\mathrm{rope}}(-\Delta)
\tag{15-4}
$$

Here, $\theta_j$ is the angular frequency of rotation pair $j \in \{0, \dots, d_k/2 - 1\}$, $\Delta$ is query-to-key relative distance, and $K_{\mathrm{rope}}(\Delta)$ is the expected inner-product kernel. Because $\cos(\cdot)$ is an exact even function, the kernel exhibits exact left-right symmetry (kernel `G22` verifies symmetry error `0.0`), peaks at `1.0` for $\Delta = 0$, and attenuates through high-frequency phase dispersion as $\lvert\Delta\rvert$ grows, leaving distant audio keys far weaker than adjacent thinking tokens.

**The most direct physical countermeasure is Periodic Audio Anchor Re-injection**: every $W_{\mathrm{ref}}$ thinking tokens, the system appends $m_r$ compressed audio summary anchors at the current position to reset their RoPE distance, optionally paired with a modest audio logit bias $b_{\mathrm{aud}} > 0$. We cross-check this mechanism with two complementary models:

**Model 1 · Exact Cosine RoPE Kernel Simulation (matches [`codes/kernels/g22_rope_decay_reinject.py`](../codes/kernels/g22_rope_decay_reinject.py))**: Set audio prefix $N_a = 32$, head dimension $d_k = 128$, $\theta_{\mathrm{base}} = 10^4$, dot-product scale `4.0`, re-injection period $W_{\mathrm{ref}} = 64$, anchors per cycle $m_r = 8$, and bias $b_{\mathrm{aud}} = 1.2$. Running `.venv/bin/python codes/kernels/g22_rope_decay_reinject.py` produces the exact step-by-step table:

| Thinking Length $k$ | Baseline (No Re-inject) | Periodic Re-inject Only ($b_{\mathrm{aud}}=0$) | Re-inject + Audio Bias ($b_{\mathrm{aud}}=1.2$) | Gain vs. Baseline |
|---:|---:|---:|---:|---:|
| `10` | **`58.43%`** | `58.43%` | `82.35%` | `1.41×` |
| `50` | `25.47%` | `25.47%` | `53.15%` | `2.09×` |
| `100` | `15.03%` | `19.97%` | `45.31%` | `3.02×` |
| `200` | `8.30%` | `19.63%` | `44.78%` | `5.40×` |
| **`400`** | **`4.30%`** | **`14.32%`** | **`35.68%`** | **`8.30×`** |

**Model 2 · Symmetric Log-Envelope Analytic Model (with Cross-Modal Bias $\Delta_{\mathrm{mod}}$)**: To avoid the unphysical artifact of decaying audio while exempting old text tokens, both audio frames $t \in \{1, \dots, L_a\}$ and prior thinking tokens $j \in \{1, \dots, k-1\}$ must undergo **symmetric logarithmic RoPE decay**, alongside re-injected anchor batches at positions $p_r = r W_{\mathrm{ref}} \le k$:

$$
\begin{aligned}
\ell_t^{\mathrm{aud}} &= s_{\mathrm{sink}}\,\mathbb{I}[t = 1] - \gamma_{\mathrm{rope}}\ln(1 + L_a + k - t) + b_{\mathrm{aud}}, \\
\ell_j^{\mathrm{txt}} &= \Delta_{\mathrm{mod}} + \eta_{\mathrm{echo}}\frac{j}{k} - \gamma_{\mathrm{rope}}\ln(1 + k - j), \\
\ell_{r,u}^{\mathrm{anc}} &= b_{\mathrm{aud}} - \gamma_{\mathrm{rope}}\ln\bigl(1 + \max(1, k - p_r)\bigr)
\end{aligned}
\tag{15-5}
$$

Here, $s_{\mathrm{sink}}$ is initial-frame attention-sink strength, $\gamma_{\mathrm{rope}}$ is symmetric log-decay rate, $\eta_{\mathrm{echo}}$ is text self-echo slope, and $p_r = r W_{\mathrm{ref}}$ is the insertion index of re-injected anchor batch $r$ ($m_r$ tokens each).

Under representative multimodal settings ($L_a = 50,\ \Delta_{\mathrm{mod}} = 1.5,\ \gamma_{\mathrm{rope}} = 0.3,\ s_{\mathrm{sink}} = 0,\ \eta_{\mathrm{echo}} = 0$, $W_{\mathrm{ref}} = 64,\ m_r = 8$), unassisted audio attention plunges from **`41.96%`** at $k=10$ to **`1.92%`** at $k=400$ (a `21.9×` drop). Periodic re-injection alone ($b_{\mathrm{aud}}=0$) lifts $k=400$ only to `4.58%`. Adding a mild audio bias $b_{\mathrm{aud}} = 1.5$ holds **`17.71%`** (`9.2×` over baseline), and $b_{\mathrm{aud}} = 2.0$ holds **`26.19%`** (`13.6×`).

Both models yield the same engineering verdict: **resetting position via periodic anchor insertion cures RoPE distance decay alone, leaving cross-modal text bias $\Delta_{\mathrm{mod}}$ intact; production designs must pair position reset with audio logit bias or attention-floor regularization**. During training, an **audio attention-floor loss** $\mathcal{L}_{\mathrm{floor}}$ directly enforces a minimum audio share $\tau_{\mathrm{floor}}$ on selected middle-to-upper retrieval heads:

$$
\mathcal{L}_{\mathrm{floor}} = \frac{1}{\lvert\mathcal{H}_{\mathrm{aud}}\rvert\,L_{\mathrm{cot}}} \sum_{h \in \mathcal{H}_{\mathrm{aud}}} \sum_{s=1}^{L_{\mathrm{cot}}} \max\!\Bigl(0,\; \tau_{\mathrm{floor}} - A_{\mathrm{aud}}^{(h)}(s)\Bigr)^2
\tag{15-6}
$$

Here, $\mathcal{H}_{\mathrm{aud}}$ is the chosen set of cross-modal acoustic retrieval heads, $A_{\mathrm{aud}}^{(h)}(s)$ is head $h$'s total attention mass on all audio keys at thinking step $s$, and $\tau_{\mathrm{floor}} \in [0.15, 0.30]$ is the target floor. Whenever audio attention stays above $\tau_{\mathrm{floor}}$, the gradient vanishes and leaves language fluency untouched; once it dips below the floor, the quadratic penalty pushes query and key projections back toward sound.

<details data-pdf-mode="open-compact">
<summary>Advanced Architecture (T3): RoPE-Free Gated Cross-Attention Re-Injection Across Layers</summary>

Rather than re-inserting audio anchors into the self-attention sequence, a long-thinking Thinker can attach a **RoPE-Free Gated Cross-Attention** sub-layer every $M$ Transformer blocks (for instance, every 8 layers):

$$
\mathbf{H}_{\mathrm{out}}^{(l)} = \mathbf{H}_{\mathrm{in}}^{(l)} + \tanh(\alpha_l)\,\mathrm{CrossAttn}\!\bigl(\mathbf{Q} = \mathbf{H}_{\mathrm{in}}^{(l)}\mathbf{W}_Q^{(l)},\;\mathbf{K} = \mathbf{E}_{\mathrm{aud}}\mathbf{W}_K^{(l)},\;\mathbf{V} = \mathbf{E}_{\mathrm{aud}}\mathbf{W}_V^{(l)}\bigr)
$$

Because cross-attention keys $\mathbf{E}_{\mathrm{aud}}$ carry no decoding-step RoPE phase, acoustic-to-thought inner products suffer zero positional decay whether the scratchpad sits at step 50 or step 2,000. Zero-initializing $\alpha_l$ preserves pretrained text abilities at the start of training, at the cost of roughly `12%–18%` extra parameters per gated layer plus dedicated cross-attention KV bandwidth.

</details>

> **Failure Boundary**: When a long clip contains conflicting acoustic evidence across different timestamps, a global scalar bias $b_{\mathrm{aud}}$ raises total audio mass without guaranteeing focus on the right time span; precise grounding requires the timestamp verification and local zoom tools in §15.4.

---

<a name="sec-15-3"></a>

## 15.3 Five Acoustic Reasoning Thinker Lineages and Anti-Blindness Audits

With attention dilution and multi-hop breaks quantified, the five major lineages of acoustic reasoning Thinkers become easy to read: each generation targets a specific failure mode exposed by the one before it.

> **Cross-Volume Boundary Note**: This section examines each Thinker lineage's **thought structure, anti-blindness data filtering, and self-supervised acoustic tasks**. Complete derivations of underlying reinforcement learning algorithms (GRPO, DAPO, GSPO policy gradients and unbiased KL estimation) and multi-GPU training recipes belong to the Vol.4 reinforcement learning chapter and are not duplicated here.

<a name="sec-15-3-1"></a>

### 15.3.1 `Audio-Reasoner`: Four-Stage Structured `CoTA` Cold Start

Early audio language models emitted brief single-line answers to complex queries, offering neither intermediate working memory nor error auditability. **`Audio-Reasoner`** (`arXiv:2503.02318`) pioneered structured deep reasoning for general audio by curating roughly `1.2M` explicit traces called **`CoTA` (Chain-of-Thought for Audio)**, training Thinkers to follow four strict segments inside `<think>`:

1. **Planning**: Read the question and enumerate which acoustic dimensions to inspect (such as machinery pitch shift, speaker tone, and event order).
2. **Caption**: Transcribe fine-grained speech, non-speech events, and prosodic details relevant to the query, bridging `SAKURA`'s single-to-multi-hop latent break directly.
3. **Reasoning**: Perform comparison, elimination, counting, or causal deduction strictly over the anchored caption.
4. **Summary**: Verify consistency with the prompt and distill a concise final answer.

This four-stage cold start proved the value of explicit acoustic captions as cross-modal bridges. Yet pure supervised fine-tuning (SFT) hits two ceilings: teacher-distilled drafts tend to be verbose and formulaic, re-triggering §15.2's TSR dilution late in the Reasoning block, and static SFT cannot filter out "lucky guesses" whose caption was hallucinated even though the final choice matched.

<a name="sec-15-3-2"></a>

### 15.3.2 `Step-Audio-R1 / R1.5`: Acoustically Grounded Long Thinking and Dual-Gate Filtering

To break both SFT template rigidity and long-chain inverted scaling, **`Step-Audio-R1`** (`arXiv:2511.15848`) introduced **Modality-Grounded Reasoning Distillation (MGRD)**. Launching reinforcement learning directly on a base model without acoustic CoT warm-up stalls in two ways: on hard multi-hop items every rollout fails so group advantage variance collapses to zero, or the policy quickly discovers text-only shortcuts that ignore the waveform.

`Step-Audio-R1` solves both issues with a four-stage loop. An initial reasoning model samples multiple candidate `<think>` traces per clip, then passes them through a **dual-gate rejection filter**: a trace enters the self-distillation pool only if its final answer is right *and* its reasoning genuinely cites raw audio such that masking key sound segments collapses answer probability. Alternating filtered self-distillation with RL refinement raises the open-source 32B `Step-Audio-R1` average across five major speech-to-text (S2T) reasoning benchmarks from a `68.3%` baseline to **`83.6%`**, reaching **`77.7%`** on `MMAU` and **`98.7%`** on `Big-Bench Audio`.

![Figure 15-4 (Fig. 111): Textual Surrogate Reasoning failure on sarcastic audio versus the Step-Audio-R1 MGRD three-step iterative distillation pipeline](../figures_en/fig111_concept_inverted_scaling_mgrd.png)

*Figure 15-4 (Fig. 111) contrasts how an ungrounded TSR track loses raw sound over steps against how `Step-Audio-R1` closes the anti-blindness loop via cold start, dual-gate acoustic faithfulness filtering, and iterative reinforcement.*

Its successor **`Step-Audio-R1.5`** (`arXiv:2604.25719`) exposed a subtler risk—the **verifiable-reward trap**. Training exclusively on `0/1` binary rewards from multiple-choice and closed-form QA lifts leaderboard numbers while turning the model into a stiff "test-taking bot" that loses natural conversational warmth and nuanced paralinguistic empathy. Together with **`AudioRubrics`** (`arXiv:2608.02831`, reaching `78.0%` on `MMAU` and `65.8%` on `MMAR` at 7B scale), `Step-Audio-R1.5` replaces rigid binary checks with dynamic **waveform-grounded rubrics** that score acoustic completeness, temporal fidelity, and pragmatic naturalness side by side.

<a name="sec-15-3-3"></a>

### 15.3.3 `Audio-DeepThinker`, `Audio-R1`, and `Audio-Cogito`

Alongside teacher-distilled loops, recent research has slashed the cost of building grounded reasoning traces along two complementary axes: emergent self-reflection and label-free deterministic acoustic tasks.

**`Audio-DeepThinker`** (`arXiv:2604.18187`) challenges the assumption that slow audio thinking requires millions of hand-crafted CoT SFT traces first. A two-stage incentive pipeline elicits spontaneous auditory verification and self-correction directly, hitting **`78.5%`** on `MMAU` and **`74.0%`** on the tougher `MMAR` benchmark (`arXiv:2505.13032`). Routing analysis of its Mixture-of-Experts (MoE) trunk reveals that slow-thinking adaptation concentrates in deep semantic integration experts while leaving shallow acoustic feature routing intact. Along the same vein, **`Audio-Cogito`** (`arXiv:2604.12527`) injects explicit self-verification checkpoints into general auditory reasoning, prompting the scratchpad to re-check source and duration hypotheses before early errors snowball.

**`Audio-R1`** (`arXiv:2610.34609`) tackles the scarcity of human-labeled multi-hop audio QA with three **zero-annotation, deterministically verifiable acoustic tasks**. These cover (1) **cross-segment source and attribute discrimination** inside noisy mixes, (2) **masked acoustic span recovery** from surrounding soundscape context, and (3) **multi-event shuffled reordering** that reconstructs physical start-to-end chronology. Because text priors cannot game any of the three tasks, the Thinker is forced back onto raw acoustic cues, reaching **`70.3%`** on `MMAR` with strong zero-shot transfer to open audio QA.

<a name="sec-15-3-4"></a>

### 15.3.4 `Omni-R1` and Counterfactual Audio-Blind Red-Team Audits

Early RL migrations to audio QA—notably **`R1-AQA`** (`arXiv:2503.11197`) and **`Omni-R1`** (`arXiv:2505.09439`)—delivered sharp benchmark gains while surfacing a critical vulnerability: many public multiple-choice audio sets leak severe **text bias**. When only one choice fits everyday physics or prompt wording hints at emotion, an audio-blind model scores well above chance without listening at all.

To separate genuine listening from text guessing, every acoustic reasoning model must pass a **counterfactual mute audit** (`Omni-R1` and `Not All Audio Counts`, `arXiv:2612.13543`). Evaluate the same test suite on both raw audio $\mathbf{x}$ and a degraded control $\mathbf{x}_{\mathrm{blind}}$ (equal-length silence, energy-matched white noise, or local muting of the target event window) to measure **counterfactual net audio gain** $\Delta_{\mathrm{audio}}$:

$$
\Delta_{\mathrm{audio}} = \mathrm{Acc}(\mathbf{x}) - \mathrm{Acc}(\mathbf{x}_{\mathrm{blind}}), \qquad
\Delta p_i = P_\theta(y_i^* \mid \mathbf{x}_i, q_i) - P_\theta(y_i^* \mid \mathbf{x}_{i,\mathrm{blind}}, q_i)
\tag{15-7}
$$

Here, $\mathrm{Acc}(\mathbf{x})$ and $\mathrm{Acc}(\mathbf{x}_{\mathrm{blind}})$ are raw-audio and blind-control accuracies, $P_\theta(y_i^* \mid \cdot)$ is the model's probability on the ground-truth answer $y_i^*$ for item $i$, and $\Delta p_i$ is per-sample acoustic confidence gain. The companion **MGRD counterfactual dual gate** (matching [`codes/toys/toy15_audio_zoom_and_mgrd_rl.py`](../codes/toys/toy15_audio_zoom_and_mgrd_rl.py) line for line) awards positive reward only when muting breaks correctness ($\mathrm{acc}_{\mathrm{muted}} < 0.5$) *and* acoustic confidence gain clears threshold $\theta_g = 0.25$:

$$
g_{\mathrm{MGRD}} = \mathbb{I}\bigl[\mathrm{acc}_{\mathrm{muted}} < 0.5\bigr]\cdot \mathbb{I}\bigl[\max(0,\, p_{\mathrm{aud}} - p_{\mathrm{muted}}) \ge \theta_g\bigr], \qquad
R_{\mathrm{MGRD}} = R_{\mathrm{acc}}\cdot g_{\mathrm{MGRD}}
\tag{15-8}
$$

Here, $R_{\mathrm{acc}} \in \{0, 1\}$ is raw correctness reward, $p_{\mathrm{aud}}$ and $p_{\mathrm{muted}}$ are answer probabilities under raw and locally muted audio, and $\theta_g$ is the causal confidence-gain threshold. Running `toy15_audio_zoom_and_mgrd_rl.py` verifies the gate cleanly: on a text-shortcut sample that stays right when muted ($p_{\mathrm{aud}} = 0.88,\ p_{\mathrm{muted}} = 0.86,\ \Delta p = 0.02 < 0.25$), naive reward gives `R_naive = 1.0`, whereas MGRD zeroes it to **`R_MGRD = 0.0`**. On a genuinely transient-grounded trace ($p_{\mathrm{aud}} = 0.91,\ p_{\mathrm{muted}} = 0.22,\ \Delta p = 0.69 \ge 0.25$, wrong when muted), the gate passes **`R_MGRD = 1.0`**.

| Acoustic Reasoning Lineage | Core Thinker Thought Structure | Primary Failure Mode Addressed | Representative Anchors and Limits |
|---|---|---|---|
| **`Audio-Reasoner`** (`2503.02318`) | Four-stage `CoTA` (Planning / Caption / Reasoning / Summary) | Single-step latent break (`SAKURA`) | `1.2M` cold start sets structured template; pure SFT still faces long-chain TSR dilution |
| **`Step-Audio-R1 / R1.5`** (`2511.15848` / `2604.25719`) | ATT acoustic grounding + MGRD dual gate + waveform rubrics | Long-chain inverted scaling and rigid test-bot tone | R1 averages `83.6%` across 5 S2T sets (`MMAU 77.7%`); R1.5 adds `AudioRubrics` for open chat |
| **`Audio-DeepThinker`** (`2604.18187`) + `Audio-Cogito` | Two-stage SFT-free emergence + reflection checkpoints | Costly long-CoT labeling and early-error snowballs | `MMAU 78.5%` / `MMAR 74.0%`; routing shifts concentrate in deep MoE layers |
| **`Audio-R1`** (`2610.34609`) | Label-free deterministic acoustic tasks (discriminate / unmask / reorder) | Scarce multi-hop labels and text guessing | `MMAR 70.3%`; strong zero-shot transfer to open acoustic scene QA |
| **`Omni-R1`** (`2505.09439`) + Counterfactual Auditor | Audio-text reasoning + silence/local-mute red-team checks | Dataset text-bias inflation and audio blindness | Establishes $\Delta_{\mathrm{audio}}$ release gate; still needs tools for low-rate blind spots |

For live spoken dialogue, pausing silently for three seconds to finish a serial `<think>` block destroys interactivity. Frontier duplex architectures such as `StepAudio 3 Realtime` (`arXiv:2609.14005`) therefore explore **thinking while speaking**: a fast shallow lane emits natural acknowledgements and filler transitions within two hundred milliseconds while a deep lane runs tool lookups and multi-hop checks in parallel. Vol.3 covers their full duplex clocking and barge-in protocols.

![Figure 15-5 (15-ARCH-1): End-to-end closed loop combining anti-blindness acoustic reasoning, auditory zoom tools, and mechanistic intervention](../figures_en/svg/svg_arch_ch07_audio_reasoning_r1_audiosae.svg)

*Figure 15-5 (15-ARCH-1) ties together the omni-modal understanding brain's anti-blindness loop: the upper track shows ungrounded chains slipping into TSR blindness, while the lower track coordinates structured thinking, MGRD counterfactual filtering, local high-rate zoom, and Chapter 16's mechanistic interventions.*

---

<a name="sec-15-4"></a>

## 15.4 `Think-with-Audio` Four Auditory Tools and Local High-Rate Zoom

Even after curing attention dilution and text shortcuts, an omni-modal Thinker faces a **physical sampling wall** that larger parameter counts cannot climb. To fit tens of minutes of audio, production encoders typically compress frame rates down to `12.5 Hz` (`80 ms` per frame) or `6.25 Hz` (`160 ms` per frame). By Nyquist sampling limits, whenever two impacts sit closer than `80 ms` apart—rapid knocks, fast drum rolls, bearing-fault impulses, or a `14 ms` glass micro-crack—coarse pooling smears adjacent pulses into one blurry frame. No amount of slow thinking can recover erased transients. Conversely, encoding a full `10`-minute recording at `100 Hz` (`10 ms` per frame) explodes the sequence to `60,000` audio tokens, blowing up self-attention memory and prefill latency.

<a name="sec-15-4-1"></a>

### 15.4.1 Four Standard Auditory Tool Primitives and Unified JSON Contracts

Mirroring how humans skim a recording and rewind suspicious moments for a closer listen, **`Think-with-Audio`** keeps the raw waveform buffer resident during inference and lets the Thinker invoke structured auditory tools inside `<think>`. Four orthogonal primitives cover most failure modes:

| Tool Primitive and JSON Signature | Underlying Physical Operator | Perception / Reasoning Blind Spot Solved | Typical Incremental Cost |
|---|---|---|---|
| **`crop_and_zoom`**<br>`{"t_start": 3.0, "t_end": 4.2, "fine_hz": 100}` | Slices raw audio and re-encodes at `100 Hz` (`10 ms` window) or extracts fine energy envelope | `12.5 Hz` coarse scans merge rapid knocks, short plosives, or high-frequency cracks | `1.2 s` zoom adds only `120` tokens (`~+65 ms`) |
| **`separate_source`**<br>`{"t_start": 1.0, "t_end": 4.5, "target": "siren"}` | Runs a lightweight target-source separator to peel away overlapping speech, music, or broadband noise | Background sirens, instruments, or weak targets masked in cocktail-party mixes | Local slice separation (`~40–90 ms` CPU/GPU) |
| **`pitch_tempo_probe`**<br>`{"t_start": 0.6, "t_end": 3.1, "metrics": ["f0_iqr", "pause_ms"]}` | Deterministic DSP measuring median/IQR $f_0$, syllable rate, and millisecond pause durations | Subtle sarcasm, tonal glides, and hesitation lack objective numeric evidence | `< 5 ms` pure CPU, deterministic, zero hallucination |
| **`verify_timestamp`**<br>`{"event": "bearing_fault", "t_hint": 2.2, "window_s": 0.6}` | `10 ms` spectral-flux onset and energy cross-check around a candidate window | Long-recording boundary drift, hallucinated timestamps, and swapped event order | `< 10 ms` deterministic refinement to `±20 ms` |

All four primitives follow one clean engineering boundary: **delegate deterministic physical measurement to lightweight DSP/front-end operators, and reserve high-level semantic integration and causal reasoning for the Thinker**. Appending timestamped high-resolution tool observations to the active context also places fresh acoustic tokens at minimum RoPE distance, directly relieving §15.2's attention decay.

<a name="sec-15-4-2"></a>

### 15.4.2 `crop_and_zoom` Token Budget and `G22` / `toy15` Transient Resolution

For a clip of total duration $D$ seconds, uniform high-rate encoding at $f_r^{\mathrm{fine}}$ costs $N_{\mathrm{full}} = D f_r^{\mathrm{fine}}$ tokens. Scanning globally at $f_r^{\mathrm{coarse}}$ and zooming into $K$ suspicious spans totaling $\sum_{i=1}^{K}\Delta d_i$ yields total token count $N_{\mathrm{zoom}}$ and savings fraction $\eta_{\mathrm{save}}$:

$$
N_{\mathrm{zoom}} = D\,f_r^{\mathrm{coarse}} + \sum_{i=1}^{K} \Delta d_i\,f_r^{\mathrm{fine}}, \qquad
\eta_{\mathrm{save}} = 1 - \frac{N_{\mathrm{zoom}}}{D\,f_r^{\mathrm{fine}}} = 1 - \frac{f_r^{\mathrm{coarse}}}{f_r^{\mathrm{fine}}} - \frac{\sum_{i=1}^{K} \Delta d_i}{D}
\tag{15-9}
$$

Here, $D$ is total duration, $f_r^{\mathrm{coarse}}$ and $f_r^{\mathrm{fine}}$ are coarse and fine frame rates, $\Delta d_i$ is the $i$-th zoomed span duration, and $\eta_{\mathrm{save}}$ is the sequence-length savings ratio. **Quick integer check**: for a `10`-minute recording ($D = 600\ \mathrm{s}$), uniform `100 Hz` requires `60,000` tokens. Coarse `12.5 Hz` scanning takes `600 × 12.5 = 7,500` tokens, and zooming into `1.2 s` adds just `1.2 × 100 = 120` tokens, totaling `7,620` tokens—**cutting sequence length by `87.3%`** (and slashing quadratic attention FLOPs by over `98.3%`).

Next, verify transient separation directly via `crop_and_zoom_resample` in [`codes/kernels/g22_rope_decay_reinject.py`](../codes/kernels/g22_rope_decay_reinject.py). On a `1.0 s` (`16 kHz`) waveform with light Gaussian noise, inject two `12 ms` pulses at `1.8 kHz` occupying `[0.410, 0.422 s]` and `[0.452, 0.464 s]` (center separation `42 ms`, edge gap `30 ms`). Because both pulses fall inside a single `80 ms` (`12.5 Hz`) coarse frame `[0.40, 0.48 s]`, running `G22` and `toy15` yields the exact contrast below:

| Test Bench and Signal Setup | `12.5 Hz` Coarse Scan (`80 ms` Frame) | `100 Hz` Local Zoom (`10 ms` Frame) | Physical Diagnosis |
|---|---|---|---|
| **`G22` Dual-Pulse Transient**<br>Two `12 ms` pulses, `30 ms` edge gap | Resolves only **`1` merged peak**<br>Peak-to-median contrast **`19.37×`** | Cleanly resolves **`2` distinct peaks**<br>Contrast jumps to **`36.15×`** | `8×` rate zoom breaks Nyquist merging and nearly doubles contrast |
| **`toy15` Real Speech + High-Freq Ping**<br>`hero_zh_cafe` + `14 ms` `4.2 kHz` ping | High-band peak-to-mean ratio `176.15`<br>Wide frame dilutes ping in speech | Peak-to-mean ratio surges to **`679.58`**<br>Pinpoints transient at `1.24 s` | Narrow window stops background speech from smearing brief events |

The `<= 28`-line orchestration loop below shows how an inference engine wires all four primitives into `<think>` (full A800 GPU GRPO/MGRD training and inference code lives in [`codes/recipes/r03_qwen_omni_grpo_mgrd_a800.py`](../codes/recipes/r03_qwen_omni_grpo_mgrd_a800.py) and Layer-2 handbooks):

```python
def think_with_audio_loop(wav_16k, query, thinker, max_hops=3):
    """Two-stage coarse scan -> on-demand audio tool inspection -> grounded answer."""
    coarse_tokens = thinker.encode(wav_16k, frame_hz=12.5)
    ctx = [coarse_tokens, f"User: {query}\n<think>"]
    for _ in range(max_hops):
        draft, tool_call = thinker.generate_until_tool_or_end(ctx)
        ctx.append(draft)
        if tool_call is None:
            break
        name, args = tool_call["name"], tool_call["arguments"]
        if name == "crop_and_zoom":
            zoom_tok = thinker.encode_slice(wav_16k, args["t_start"], args["t_end"], frame_hz=100.0)
            ctx.append(f"<obs tool='crop_and_zoom' span='[{args['t_start']},{args['t_end']}]'>{zoom_tok}</obs>")
        elif name == "pitch_tempo_probe":
            stats = dsp_extract_f0_and_pauses(wav_16k, args["t_start"], args["t_end"])
            ctx.append(f"<obs tool='pitch_tempo_probe'>{stats}</obs>")
        elif name == "separate_source":
            iso_wav = run_target_separator(wav_16k, args["t_start"], args["t_end"], args["target"])
            ctx.append(f"<obs tool='separate_source'>{thinker.encode(iso_wav, frame_hz=25.0)}</obs>")
        elif name == "verify_timestamp":
            onset_s = detect_spectral_flux_onset(wav_16k, args["t_hint"], args["window_s"])
            ctx.append(f"<obs tool='verify_timestamp'>onset_s={onset_s:.3f}</obs>")
    return thinker.finalize_answer(ctx)
```

> **Failure Boundary**: When an entire clip consists of dense continuous impacts (such as a ten-second drum solo at 15 hits per second), the zoom ratio $\sum \Delta d_i / D$ approaches `1.0` and `crop_and_zoom` loses all token savings; in that regime, emit deterministic DSP envelope peak tables to the Thinker instead of flooding the context with high-rate tokens.

---

<a name="sec-15-5"></a>

## 15.5 Hour-Scale Audio Memory Engines, Dynamic Frame Conservation, and Sequence Parallelism

Stretching input audio from tens of seconds to `30 min` or `2 hours` of meetings, podcasts, or courtroom transcripts triggers both a **quadratic memory wall** and **long-range temporal drift**. Check the raw memory bill: one hour (`3,600 s`) at `25 Hz` emits $N = 90{,}000$ audio tokens. Storing a dense FP16 (`2 B`) $N \times N$ attention score matrix for just *one layer and one head* consumes:

$$
M_{\mathrm{attn}} = \frac{2 \times N^2}{1024^3} = \frac{2 \times (90{,}000)^2}{1.0737 \times 10^9} \approx \mathbf{15.09\ \mathrm{GiB}}
\tag{15-10}
$$

Here, $N$ is the audio token count processed by a single layer and head, `2` is the FP16/BF16 byte width, and $M_{\mathrm{attn}}$ covers only one head's dense score matrix. Even when FlashAttention eliminates $O(N^2)$ score materialization, an hour at `12.5 Hz` still occupies `45,000` KV slots filled mostly with silence and filler that dilute attention SNR. Long-audio benchmarks **`BLAB`** (`arXiv:2505.03054`, mean length **`51 min`**) and **`VoiceGiraffe`** (`arXiv:2605.27976`, mean `55.2 min`) expose the gap starkly: on second-level event localization over `51 min` recordings, even closed flagship models with million-token windows score as low as **`3.02`** F1. Fitting inside a window is worlds apart from localizing accurately inside it.

<a name="sec-15-5-1"></a>

### 15.5.1 Sequence Parallelism and `AF-Next` 30-Minute Timestamp-Anchored Context

To extend native open-source omni-modal context to half-hour audio, **`Audio Flamingo Next` (`AF-Next`)** (Ghosh et al., 2026, `arXiv:2604.10905`) combines two engineering pillars. First, **Sequence Parallelism (SP)** shards continuous `30 min` acoustic sequences evenly across multiple GPUs for distributed long-range attention, lifting single-GPU activation and KV ceilings. Second, long-window training weaves explicit `[t_start, t_end]` anchors into chains of thought so the model first narrows down relevant topic segments before pulling fine evidence—reaching `75.76%` on `MMAU`, `63.0%` on `MMAR`, and `58.7%` on `MMAU-Pro` (`arXiv:2508.13992`).

![Figure 15-6 (PF-41): Audio Flamingo Next architecture with sequence parallelism and timestamp-anchored slow reasoning (CC BY 4.0, adapted from Ghosh et al., arXiv:2604.10905 Fig. 3)](../figures/papers/tier1/PF-41.png)

*Figure 15-6 (PF-41) depicts `Audio Flamingo Next`'s unified architecture across speech, environmental soundscapes, and music (CC BY 4.0, from Ghosh et al., `arXiv:2604.10905` Fig. 3), showing how long-window encoding pairs with timestamp-anchored slow reasoning.*

<a name="sec-15-5-2"></a>

### 15.5.2 Dynamic Frame-Rate Token Merging and Exact Timestamp Conservation (`G22`)

In real meetings and podcasts, `35%–60%` of runtime is silence, steady HVAC hum, or sustained vowels. Spending uniform `12.5 Hz` or `25 Hz` token density across every second wastes most of the KV budget on redundancy. **Transient-aware Dynamic Frame Merging** scans encoder outputs $\mathbf{u}_t$ sequentially to avoid this waste. When a new frame's cosine similarity to the current group anchor $\mathbf{u}_{\mathrm{anc}}$ exceeds threshold $\tau_{\mathrm{merge}}$ (such as `0.95`), it merges into the steady group; otherwise a new group opens immediately to preserve sharp transients.

Naive merging introduces a fatal clock bug: dropping per-token physical durations makes token index drift wildly with silence ratio, breaking second-level localization. Systems must therefore pair **duration-weighted feature pooling** with **strict physical timestamp conservation**:

$$
\bar{\mathbf{u}}_k = \frac{\sum_{t \in \mathcal{G}_k} \delta_t\,\mathbf{u}_t}{\Delta t_k}, \qquad
\Delta t_k = \sum_{t \in \mathcal{G}_k} \delta_t, \qquad
t_k = \sum_{j \le k} \Delta t_j, \qquad
\sum_{k=1}^{K} \Delta t_k \equiv \sum_{t=1}^{T} \delta_t
\tag{15-11}
$$

Here, $\mathcal{G}_k$ is the index set of raw frames merged into super-token $k$, $\delta_t$ is raw frame $t$'s physical span (supporting mixed `80 ms` coarse and `10 ms` zoomed frames), $\Delta t_k$ is super-token $k$'s conserved duration, and $t_k$ is its exact physical end timestamp.

**Quick mental verification**: suppose a recording starts with `5` steady `80 ms` silence frames merged into token `1`. Recording $\Delta t_1 = 5 \times 80 = 400\ \mathrm{ms}$ anchors the very next `80 ms` glass-shatter token at `[400 ms, 480 ms]` via prefix sum—zero drift despite `5:1` compression. Running `dynamic_frame_merge` in [`codes/kernels/g22_rope_decay_reinject.py`](../codes/kernels/g22_rope_decay_reinject.py) on a `12`-frame mixed stream (`4` steady `80 ms` frames + `4` heterogeneous `10 ms` transients + `4` steady `80 ms` frames, total `0.68 s`) compresses the stream losslessly into `4` groups with total duration conservation error $< 10^{-12}$ (within `1 ulp` of float64 machine zero).

<a name="sec-15-5-3"></a>

### 15.5.3 Four Hour-Scale Streaming Memory Engines and Audio-Visual Conflict Calibration

For `1–3` hour live auditory assistants, brute-force attention expansion is neither economical nor robust. Production architectures combine four complementary memory engines according to workload:

1. **Engine 1 · Short-Term High-Resolution Sliding Window**: Retains the latest `30–60 s` of continuous features and KV Cache untouched at `12.5–25 Hz`, protecting sarcasm prosody, barge-in cues, and immediate coreference.
2. **Engine 2 · Hierarchical Episodic Summary Slots**: As audio ages past `60 s`, a lightweight summarizer condenses each minute into fixed `[t_start, t_end]` slots (`32–64` tokens/min) carrying speaker IDs and key events, then rolls up chapter digests every `10` minutes into a three-tier temporal tree.
3. **Engine 3 · Voiceprint and Event Vector Index (Audio-RAG)**: Extracts segmented acoustic embeddings (such as `CLAP`), speaker embeddings, and lightweight ASR snippets into a time-filtered vector store. Queries like "What happened when the female engineer reported a fault sound 42 minutes ago?" retrieve top-$K$ candidate `2 min` clips in `20 ms` for full Thinker inspection.
4. **Engine 4 · State-Space Compression and Hybrid Linear Backbones (SSM / Hybrid Memory)**: Discrete state-space models such as **`DASS`** (`arXiv:2407.04082`) or `3:1` Gated DeltaNet maintain fixed-size recurrent state:

$$
\mathbf{h}_t = \bar{\mathbf{A}}_t\,\mathbf{h}_{t-1} + \bar{\mathbf{B}}_t\,\mathbf{u}_t, \qquad
\mathbf{y}_t = \mathbf{C}_t\,\mathbf{h}_t + \mathbf{D}\,\mathbf{u}_t
\tag{15-12}
$$

Here, $\mathbf{h}_t$ is the fixed-dimension recurrent state at step $t$, $\bar{\mathbf{A}}_t$ and $\bar{\mathbf{B}}_t$ are zero-order-hold discretized input-dependent transition and input matrices, $\mathbf{u}_t$ is the current acoustic frame, and $\mathbf{C}_t$ and $\mathbf{D}$ are output and skip matrices. Because memory stays $O(1)$ regardless of duration, `DASS` trained only on `10 s` clips extrapolates cleanly to **`2.5 hours`** on `Audio-NIAH`. Interleaving one full-precision GQA layer every four blocks anchors retrieval so long steady noise cannot overwrite early instructions.

| Hour-Scale Memory Engine | Memory Complexity | Second-Level Recall | Best-Fit Workload | Typical Failure Mode |
|---|:---:|:---:|---|---|
| **Short-Term Sliding Window** | $O(W_{\mathrm{win}})$ | Very high (raw frames) | Recent `1 min` live dialogue and sarcasm checks | Immediate amnesia past window edge |
| **Hierarchical Episodic Slots** | $O(D / 60)$ | Medium (minute anchors) | Multi-hour meeting notes and topic jumps | Summarizer omits faint cues (coughs, soft alarms) |
| **Voiceprint / Event Vector Index** | External $O(D)$ | High (top-$K$ raw recall) | Cross-hour "who said what when" lookups | Recall miss under noise drops upstream evidence |
| **State-Space Compression (SSM)** | **$O(1)$** | Medium (needs GQA anchors) | Continuous multi-hour streaming monitoring | Sustained loud background washes out fixed state |

![Figure 15-7 (15-SVG-1): Symmetric RoPE decay and periodic re-injection, Think-with-Audio four-tool loop, and four hour-scale memory engines](../figures_en/svg/svg_v3_v2_09_reasoning_zoom_memory.svg)

*Figure 15-7 (15-SVG-1) summarizes the chapter's three engineering pillars: symmetric RoPE decay with periodic re-injection and bias restoring `400`-step audio focus (left), on-demand `Think-with-Audio` tool invocation (center), and four hour-scale memory engines paired with timestamp-conserving dynamic merging (right).*

In long audio-visual reasoning (`Daily-Omni`, `arXiv:2505.17862`; open hallucination benchmark `MISHAP-Bench`), another imbalance appears: **visual priors hijack auditory evidence**. Because `2 fps` video consumes `128–256` tokens/s versus `12.5` tokens/s for audio, showing a sunny beach over a real fire-engine siren often tempts the model to fabricate waves. Systems counter this with **reliability-weighted log-likelihood-ratio Bayesian calibration**:

$$
\ln\frac{P(y \mid \mathbf{x}_{\mathrm{aud}}, \mathbf{x}_{\mathrm{vis}})}{P(\bar{y} \mid \mathbf{x}_{\mathrm{aud}}, \mathbf{x}_{\mathrm{vis}})}
= \ln\frac{P(y)}{P(\bar{y})}
+ w_{\mathrm{aud}}\,\ell_{\mathrm{aud}}(y)
+ w_{\mathrm{vis}}\,\ell_{\mathrm{vis}}(y), \qquad
w_m = \frac{\kappa_m\,\mathrm{conf}_m}{\sum_{m'} \kappa_{m'}\,\mathrm{conf}_{m'}}
\tag{15-13}
$$

Here, $\ell_{\mathrm{aud}}(y)$ and $\ell_{\mathrm{vis}}(y)$ are single-modality log-likelihood ratios, $w_{\mathrm{aud}}$ and $w_{\mathrm{vis}}$ are reliability-calibrated fusion weights, $\kappa_m$ balances modality token disparity, and $\mathrm{conf}_m$ measures modality confidence. Whenever a prompt asks about actual sounds under clean audio SNR, upweight $\kappa_{\mathrm{aud}}$ and require `<think>` to log pure-audio observations first before comparing against video frames.

---

<a name="sec-15-6"></a>

## 15.6 Six Immersive Slow-Thinking Walkthroughs, Listening Bench, and Exercises

Every mechanism above must hold up on real waveforms. Using the bundled `rb_t5` multi-hop reasoning and spatial acoustics suite (`10` `.ogg` Opus clips sharing an exact `export_gain = 0.829398`, with the first `4` in `48 kbps` binaural stereo and the last `6` in `24–32 kbps` mono), we walk through **6 diagnostic slow-thinking cases** from raw acoustic cues and naive blind spots to verified `<think>` + tool closure.

> **Listening Volume and Headphone Note**: All 10 clips live in `assets/audio/real_bench/part2/` under one shared export gain to preserve true level and directional cues. Cases 1 and 2 rely on real binaural ITD/ILD spatial cues—**wear headphones with correct left/right orientation** and start at a comfortable volume.

<a name="sec-15-6-1"></a>

### 15.6.1 Full 10-Clip Real-Audio Index and Six Slow-Thinking Case Walkthroughs

| Case and Core Diagnostic | Bundled Real Audio (Shared Gain `0.829398`) | Channels / Duration | Exact Physical Acoustic Setup |
|---|---|---:|---|
| **Case 1 · Static Binaural Localization Blind Spot** | [`rb_t5_01_binaural_left_zh.ogg`](../assets/audio/real_bench/part2/rb_t5_01_binaural_left_zh.ogg)<br>[`rb_t5_02_binaural_right_zh.ogg`](../assets/audio/real_bench/part2/rb_t5_02_binaural_right_zh.ogg) | Stereo `4.01 s`<br>Stereo `4.01 s` | Same Mandarin female voice placed at **`-48°` front-left** vs. **`+48°` front-right**, faint cafe noise at `+35°` |
| **Case 2 · Dynamic Trajectory and Bilingual Attribution** | [`rb_t5_03_binaural_moving_siren.ogg`](../assets/audio/real_bench/part2/rb_t5_03_binaural_moving_siren.ogg)<br>[`rb_t5_04_binaural_dual_talker_lr.ogg`](../assets/audio/real_bench/part2/rb_t5_04_binaural_dual_talker_lr.ogg) | Stereo `4.41 s`<br>Stereo `4.41 s` | Siren sweeps **`-65°` to `+65°`** over `-12 dB` rain; left **`-55°` English female** overlaps right **`+55°` Mandarin male** |
| **Case 3 · Counterfactual Event-Order Swap** | [`rb_t5_05_multihop_event_order_a.ogg`](../assets/audio/real_bench/part2/rb_t5_05_multihop_event_order_a.ogg)<br>[`rb_t5_06_multihop_event_order_b.ogg`](../assets/audio/real_bench/part2/rb_t5_06_multihop_event_order_b.ogg) | Mono `5.21 s`<br>Mono `5.21 s` | Order A: **nightingale → rain → siren**; counterfactual swap B: **siren → nightingale → rain** |
| **Case 4 · Rapid Ceramic-Drum Hit Counting** | [`rb_t5_07_multihop_count_3hits.ogg`](../assets/audio/real_bench/part2/rb_t5_07_multihop_count_3hits.ogg)<br>[`rb_t5_08_multihop_count_5hits.ogg`](../assets/audio/real_bench/part2/rb_t5_08_multihop_count_5hits.ogg) | Mono `4.21 s`<br>Mono `4.21 s` | Real CC0 ceramic African drum struck **`3` times** vs. **`5` times** over `-18 dB` light cafe noise |
| **Case 5 · Multi-Source Causal Scene Deduction** | [`rb_t5_09_scene_speech_cafe_causal.ogg`](../assets/audio/real_bench/part2/rb_t5_09_scene_speech_cafe_causal.ogg) | Mono `4.51 s` | Real Mandarin speech mixed with **`+7 dB` SNR cafe chatter** and **`+15 dB` SNR Bach piano** |
| **Case 6 · Industrial Bearing-Fault Onset Pinpointing** | [`rb_t5_10_scene_industrial_fault_vs_speech.ogg`](../assets/audio/real_bench/part2/rb_t5_10_scene_industrial_fault_vs_speech.ogg) | Mono `4.51 s` | English speech over CWRU healthy bearing that switches at **`2.25 s`** to outer-race fault impulses |

Complementing `rb_t5`, the bundled `rb_add_01` tonal-dialect pair (`2` `.ogg` Opus clips under `assets/audio/real_bench/part1/`, shared export gain `1.011648`, LibriVox Public Domain Mark 1.0) tests fine-grained phonological reasoning between 4-tone Mandarin and 6-tone / checked-coda Cantonese:

| Supplementary Tonal Probe | Bundled Real Audio (Shared Gain `1.011648`) | Channels / Duration | Exact Acoustic Setup and Diagnostic Focus |
|---|---|---:|---|
| **Tonal Probe A · Mandarin Reference** | [`rb_add_01_01.ogg`](../assets/audio/real_bench/part1/rb_add_01_01.ogg) | Mono `3.77 s` | Standard Mandarin 4-tone reading baseline (Lu Xun, *Wandering*, Ch. 01) |
| **Tonal Probe B · Cantonese Contrast** | [`rb_add_01_02.ogg`](../assets/audio/real_bench/part1/rb_add_01_02.ogg) | Mono `4.61 s` | Real Cantonese dictionary reading contrast (6-tone contour and `-p/-t/-k` checked codas) |

**Case 1 (Static Binaural Localization: `rb_t5_01` vs. `rb_t5_02`)**: Query: "Is the speaker to the listener's left or right?" Most loaders start with `wav = wav.mean(dim=0)`, downmixing stereo to mono on line one. That single operation erases interaural time difference (ITD) and level difference (ILD), making `-48°` and `+48°` physically identical so any `<think>` chain collapses to `50%` guessing. Proper processing preserves stereo or supplies explicit cross-correlation lag and high-band ILD: Hop 1 logs `ILD < 0` (stronger, earlier left ear), and Hop 2 classifies `rb_t5_01` as front-left and `rb_t5_02` as front-right.

**Case 2 (Dynamic Trajectory and Bilingual Space: `rb_t5_03` and `rb_t5_04`)**: Queries ask whether the siren travels left-to-right in `rb_t5_03` and which side speaks Mandarin in `rb_t5_04`. Both combine spatial tracking with multi-hop binding. For `rb_t5_03`, tracking left/right energy centroids across `[0.0–1.5 s]`, `[1.5–3.0 s]`, and `[3.0–4.4 s]` confirms continuous sweep from `-65°` to `+65°`. For `rb_t5_04`, spatial channel decoupling prevents English-Mandarin word blending: Hop 1 anchors left-channel English female speech and right-channel Mandarin male speech, letting Hop 2 answer "right side."

**Case 3 (Counterfactual Event-Order Swap: `rb_t5_05` vs. `rb_t5_06`)**: Both clips share the exact same three real sounds in reversed order; the query asks whether the siren starts before or after rain. Global average pooling gives both clips near-`1.0` cosine similarity, while text priors favor "birds, then rain, then siren." Proper `<think>` lists `[nightingale → rain → siren]` on `rb_t5_05` ("after rain"), flips immediately to "before rain" on `rb_t5_06`, and locks onset boundaries via `verify_timestamp`, passing §15.3.4's counterfactual consistency check.

**Case 4 (Rapid Ceramic-Drum Counting: `rb_t5_07` vs. `rb_t5_08`)**: Query: "How many ceramic drum hits occur over the light background noise?" Low-rate encoders either merge rapid strikes or double-count resonant tails. In the tool loop, the Thinker scans at `12.5 Hz`, spots tightly spaced impacts, calls `crop_and_zoom(0.0, 4.2, fine_hz=100)`, tags each `10 ms` high-band envelope peak by millisecond timestamp, and cleanly separates `3` hits (`rb_t5_07`) from `5` hits (`rb_t5_08`).

**Case 5 (Multi-Source Causal Scene: `rb_t5_09`)**: Query: "Combining the speech and both background audio layers, what indoor venue is the speaker most likely in?" ASR alone drops both `+7 dB` chatter and `+15 dB` piano. Grounded `<think>` transcribes the Mandarin speech in Hop 1, invokes `separate_source` to peel away foreground speech, identifies soft piano solo plus dining chatter in Hop 2, and deduces a cafe or restaurant with live/background piano in Hop 3.

**Case 6 (Industrial Bearing-Fault Onset: `rb_t5_10`)**: Query: "At what second during the inspector's English report does the bearing switch from healthy running to fault impulses?" Steady healthy noise hides under speech, tempting ungrounded CoT to guess a round integer ("around 2 or 3 seconds"). The grounded loop spots mid-clip high-frequency modulation at `12.5 Hz`, invokes `separate_source` to suppress foreground English speech, and runs `verify_timestamp` plus `crop_and_zoom(1.8, 2.8, fine_hz=100)` to pinpoint outer-race impulse onset at **`2.25 s`** within tens of milliseconds.

<a name="sec-15-6-2"></a>

### 15.6.2 Interactive Micro-Simulator and `toy15` Ten-Second Audible Lab

The embedded **Sim-17** micro-simulator places sarcasm prosody contours, text-prior bias pressure, and anti-blindness reasoning controls on one live canvas so you can watch how bias shifts flip verdicts in real time:

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim17_audio_reasoning_sarcasm.html?embed=1&amp;lang=en" data-sim-title="Sim-17 Kernel Lab: Anti-Blindness Audio Reasoning, Sarcasm Prosody, and Steering Contrast">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Micro-Simulator: Sim-17 Kernel Lab — Anti-Blindness Audio Reasoning, Sarcasm Prosody, and Steering Contrast
      <span class="sim-embed-sub">Load on demand · Audition sincere vs. sarcastic ZH/EN clips, sweep text bias and acoustic focus, and observe Audio-Blind flips</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Expand Interactive Micro-Simulator</button>
      <a href="../assets/readme/lab/sim17_audio_reasoning_sarcasm.html?lang=en" target="_blank" rel="noopener">Open in New Tab</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

> **Hands-On Playbook ([Open Sim-17 Fullscreen](../assets/readme/lab/sim17_audio_reasoning_sarcasm.html?lang=en), `G22`, and `toy15`)**
>
> 1. **Toggle sincere vs. sarcastic Mandarin audio in Sim-17**: Play `sarcasm_zh_sincere.wav` then `sarcasm_zh_ironic.wav`, raise the text-prior bias slider, and watch an ungrounded reasoning track get hijacked by literal praise wording.
> 2. **Run the 10-second audible micro-toy `toy15`**: Execute `.venv/bin/python scripts/omni_lab.py toy 15` (optionally with `--break no_zoom` and `--verify`). Compare the `-18 dBFS` shared-gain exports `01_coarse_12p5hz_missed.wav`, `02_zoom_100hz_resolved.wav`, and `03_blind_shortcut_muted.wav` to confirm `12.5 Hz` transient dilution (`176.15`) vs. `100 Hz` zoom recovery (`679.58`), plus MGRD zeroing text-shortcut reward from `1.0` to `0.0`.
> 3. **Verify zero-GPU kernel `G22`**: Run `.venv/bin/python codes/kernels/g22_rope_decay_reinject.py` to confirm `0.0` RoPE symmetry error, `k=400` audio attention recovery from `4.30%` to `35.68%`, `1`-peak to `2`-peak transient separation, and float64 machine-zero duration conservation.

<a name="sec-15-6-3"></a>

### 15.6.3 Falsifiable Failure Boundaries Across Chapter Mechanisms

| Core Mechanism | One-Sentence Falsifiable Failure Boundary | Engineering Remedy or Fallback |
|---|---|---|
| **Ungrounded long `<think>`** | Past $L^* = 44$, text self-echo dominates; by `L=400`, audio attention drops to `1.1%–4.3%` and accuracy falls below fast intuition | Enforce Hop 1 timestamp anchoring + periodic re-injection with audio bias + MGRD filtering |
| **Direct multi-hop without entity hop** | Continuous audio states fail to fire deep text-backbone MLP knowledge, driving `SAKURA` $\rho_{\mathrm{hop}}$ far below text parity | Use four-stage `CoTA` or explicit two-step entity anchoring before world-knowledge deduction |
| **Raw-audio-only accuracy checks** | On text-biased benchmarks, pure silence still yields high accuracy and hides complete audio blindness | Require net counterfactual gain $\Delta_{\mathrm{audio}}$ and MGRD dual-gate pass rate before release |
| **Fixed `12.5 Hz` coarse counting** | Two pulses with a `30 ms` edge gap land inside one `80 ms` frame, merging into a single coarse peak | Keep raw waveform buffer and call `crop_and_zoom(fine_hz=100)` on dense spans |
| **Span-less token merging** | Merging variable silence decouples token indices from physical seconds, causing systematic localization drift | Track per-token span $\Delta t_k$ and conserve physical time via $t_k = \sum_{j \le k}\Delta t_j$ |
| **Mono downmixing on binaural tasks** | `wav.mean(dim=0)` erases ITD/ILD completely, making `-48°` and `+48°` mirror clips indistinguishable | Preserve stereo channels or extract explicit cross-correlation lag and ILD front-end features |

> **Vol.2 Handoff → Chapter 16**: This chapter diagnosed why omni-modal Thinkers go audio-blind during slow thinking and lose track of timestamps over hour-long recordings, solving those issues through attention dynamics, auditory tools, and hybrid memory. Even so, the multi-billion-parameter trunk remains a black box: when a deployed model hallucinates sirens inside quiet AC hum or wrongly refuses urgent medical speech, collecting fresh data for full retraining is slow and risks hurting clean ASR. Next, [Chapter 16 · Mechanistic Interpretability for Audio LLMs: AudioSAE and SARSteer Orthogonal Safety Steering](16_mechanistic-interp-audiosae-steer.md) opens that black box with selective probes, causal activation patching, sparse autoencoders, and SVD orthogonal projection to perform zero-retrain forward-hook microsurgery.

<a name="sec-15-6-4"></a>

### 15.6.4 Core Chapter Exercises (E15-01 – E15-08)

> Below are the 8 core exercise prompts for this chapter; step-by-step solutions and non-circular numerical assertions are maintained separately in the standalone exercise workbook and [`codes/kernels/g22_rope_decay_reinject.py`](../codes/kernels/g22_rope_decay_reinject.py).

<div id="q-e15-01"></div>

1. **`E15-01` (Inverted-Scaling Mental Check and Four-Factor Decomposition)**: Given `2` fixed audio tokens (baseline logit `0`) and $k$ thinking tokens with cross-modal text affinity bias $\Delta_{\mathrm{mod}} = +1.5$ ($e^{1.5} \approx 4.5$), compute audio attention shares by hand at $k=2$, $k=20$, and $k=100$. Explain qualitatively how adding symmetric RoPE decay and text self-echo produces the turning point $L^*$.

<div id="q-e15-02"></div>

2. **`E15-02` (`SAKURA` Conditional Retention Diagnosis)**: On `1,000` paired clips, an audio LLM answers `840` single-hop source items and `462` multi-hop items correctly (`420` clips correct on both). Using Eq. `(15-1)`, compute $\mathrm{Acc}_{\mathrm{single}}$, $\mathrm{Acc}_{\mathrm{multi}}$, $\rho_{\mathrm{hop}}$, and $\Delta_{\mathrm{hop}}$, and explain via modality isolation why `42` items were missed on single-hop yet answered right on multi-hop.

<div id="q-e15-03"></div>

3. **`E15-03` (Symmetric RoPE Kernel Parity and Re-Injection Verification)**: Prove from Eq. `(15-4)` that $K_{\mathrm{rope}}(\Delta) \equiv K_{\mathrm{rope}}(-\Delta)$. Run `g22_rope_decay_reinject.py::simulate_rope_attention_dilution` to compare $k=400$ shares across no re-injection (`4.30%`), periodic re-injection only (`14.32%`), and re-injection plus bias `1.2` (`35.68%`), explaining why re-insertion alone cannot neutralize text affinity bias.

<div id="q-e15-04"></div>

4. **`E15-04` (Symmetric Log-Envelope Model and Attention-Floor Regularizer)**: Using Eqs. `(15-5)` and `(15-6)`, explain why prior thinking tokens must receive the same $-\gamma_{\mathrm{rope}}\ln(1+k-j)$ decay as audio frames. Derive the first derivative of $\mathcal{L}_{\mathrm{floor}}$ with respect to $A_{\mathrm{aud}}^{(h)}(s)$ for both $A_{\mathrm{aud}}^{(h)}(s) < \tau_{\mathrm{floor}}$ and $A_{\mathrm{aud}}^{(h)}(s) \ge \tau_{\mathrm{floor}}$.

<div id="q-e15-05"></div>

5. **`E15-05` (MGRD Counterfactual Mute-Gate Evaluation)**: Using Eqs. `(15-7)` and `(15-8)` with threshold $\theta_g = 0.25$, decide which traces pass into self-distillation: Trace A (raw right `0.91`, muted wrong `0.22`), Trace B (raw right `0.88`, muted right `0.86`), and Trace C (raw right `0.62`, muted wrong `0.45`). Cross-check edge cases with `toy15_audio_zoom_and_mgrd_rl.py --verify`.

<div id="q-e15-06"></div>

6. **`E15-06` (`crop_and_zoom` Token Budget and Transient Resolution)**: A `30 min` meeting needs `100 Hz` zoom only on `3` disputed `2.0 s` spans, with `12.5 Hz` coarse scanning elsewhere. Using Eq. `(15-9)`, compute total tokens and savings $\eta_{\mathrm{save}}$ versus uniform `100 Hz`. Then re-run `g22_rope_decay_reinject.py::crop_and_zoom_resample` to explain why two `12 ms` pulses separated by `30 ms` merge into one peak at `12.5 Hz`.

<div id="q-e15-07"></div>

7. **`E15-07` (Dynamic Frame-Rate Merging and Timestamp Conservation)**: A mixed stream contains `5` steady `80 ms` silence frames, `3` distinct `10 ms` transient frames, and `4` steady `80 ms` background frames. Merge contiguous steady runs via Eq. `(15-11)`, write each super-token's span $\Delta t_k$ and exact interval $[t_{k-1}, t_k]$, and verify zero total duration error (`g22_rope_decay_reinject.py::dynamic_frame_merge`).

<div id="q-e15-08"></div>

8. **`E15-08` (Hour-Scale Four-Engine Architecture Design)**: Design an in-cabin voice assistant supporting live `2`-hour meeting minutes, on-demand millisecond retrieval of any speaker's quote, and abnormal brake-squeal detection. Combine the four memory engines of §15.5.3 with §15.4's auditory tools, detailing memory budgets and end-to-end anomaly localization.

---

## Further Reading and Primary References

1. **Multi-Hop Breaks, Inverted Scaling, and Acoustic Reasoning Thinkers**: Yang, C.-K. et al. (2025), *SAKURA: On the Multi-hop Reasoning of Large Audio-Language Models Based on Speech and Audio Information* (`arXiv:2505.13237`); Xie, Z. et al. (2025), *Audio-Reasoner: Improving Reasoning Capability in Large Audio Language Models* (`arXiv:2503.02318`); Li, G. et al. (2025), *Reinforcement Learning Outperforms Supervised Fine-Tuning: A Case Study on Audio Question Answering (R1-AQA)* (`arXiv:2503.11197`); Zhong, J. et al. (2025), *Omni-R1* (`arXiv:2505.09439`); Tian, F. et al. (2025) & Zhang, Y. et al. (2026), *Step-Audio-R1 & Step-Audio-R1.5* (`arXiv:2511.15848`, `arXiv:2604.25719`); He, X. et al. (2026), *Audio-DeepThinker* (`arXiv:2604.18187`); *Audio-Cogito* (`arXiv:2604.12527`); Yu, Z. et al. (2026), *AudioRubrics* (`arXiv:2608.02831`); Jeong, H. et al. (2026), *Audio-R1* (`arXiv:2610.34609`); Lin, Z. et al. (2026), *StepAudio 3 Realtime* (`arXiv:2609.14005`); *Not All Audio Counts* (`arXiv:2612.13543`).
2. **Long-Audio Context, Sequence Parallelism, and State-Space Memory**: Goel, S. et al. (2025), *Audio Flamingo 3* (`arXiv:2507.08128`); Ghosh, S. et al. (2026), *Audio Flamingo Next* (`arXiv:2604.10905`); Bhati, S. et al. (2024), *DASS: Distilled Audio State Space Models Are Stronger and More Duration-Scalable Learners* (`arXiv:2407.04082`); Ahia, O. et al. (2025), *BLAB: Brutally Long Audio Bench* (`arXiv:2505.03054`); Ye, Z. et al. (2026), *VoiceGiraffe* (`arXiv:2605.27976`); Xu, J. et al. (2025) & Qwen Team (2026), *Qwen3-Omni & Qwen3.5-Omni* (`arXiv:2509.17765`, `arXiv:2604.15804`).
3. **Multimodal Acoustic Reasoning and Paralinguistic Benchmarks**: Sakshi, S. et al. (2024), *MMAU* (`arXiv:2410.19168`); Ma, Z. et al. (2025), *MMAR* (`arXiv:2505.13032`); Kumar, S. et al. (2025), *MMAU-Pro* (`arXiv:2508.13992`); Jun, S. et al. (2024), *SD-Eval* (`arXiv:2406.13340`); Zhou, Z. et al. (2025), *Daily-Omni* (`arXiv:2505.17862`).
