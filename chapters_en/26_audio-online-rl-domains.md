# Chapter 26 · Audio Online Reinforcement Learning (Part II): Four Thinker Battlefields, Counterfactual Anti-Cheating, and Differentiable Reward Boundaries

🌐 [简体中文](../chapters/26_audio-online-rl-domains.md) ｜ **English**

> **Vol.4 Online RL Positioning (Part II · Reward Engineering and Diagnostics Across Four Thinker Battlefields)**: Chapter 25 built a critic-free, routing-resilient online RLVR engine that fits cleanly on a single `1×A800 (80 GiB)`. Yet whether an audio language model truly "hears the world" depends less on optimizer algebra than on whether its reward closes three cheating channels: blind text guessing, gratuitous tool calls that bloat latency, and full-duplex timing updates that wreck reasoning intelligence. This chapter devotes over **`> 92%`** of its scope to the **four Thinker battlefields**: a 42-paper landscape with 16 in-depth milestones (§26.1), acoustic reasoning with counterfactual `MGRD` dual gating and `Case-05A` real-audio diagnostics (§26.2), adaptive segmentation `ASSET` and spatial tool reasoning `SONATINE` (§26.3), and full-duplex alignment `DuplexPO` plus waveform process rubrics `AudioRubrics` (§26.4). A concise boundary box capped strictly within **`8%`** frames Talker-side differentiable rewards `DiffRO` and flow-matching RL (§26.5), followed by a full-stack selection matrix and hands-on exercises (§26.6).
>
> - **Dual-Track Routing (`Skip-to-Delta`)**: Engineers finishing Chapter 25 in search of task-specific reward recipes can jump straight to their target battlefield—anti-blindness reasoning in §26.2, adaptive compression and spatial tool calling in §26.3, or full-duplex interruption and empathetic dialogue in §26.4. Read the §26.5 boundary box only if your team builds a custom streaming speech generator (Talker/TTS); teams wiring off-the-shelf streaming TTS can skip §26.5 directly.
> - **Prerequisite Self-Check (3 Questions)**: (1) Why does raising KL weight $\beta_{\mathrm{KL}}$ fail to cure pure-text guessing shortcuts ([Chapter 25 §25.2.3](25_audio-online-rl-optimizers.md#sec-25-2-3))? (2) Which specific optimizer defect does each of DAPO, Dr. GRPO, and GSPO solve ([Chapter 25 §25.3](25_audio-online-rl-optimizers.md#sec-25-3))? (3) Why must full-duplex systems separate polite backchannels from genuine barge-in interruptions ([Vol.3 Chapter 18](18_full-duplex-16step-webrtc-svad.md))?
> - **Time Budget**: 42-paper taxonomy, `Case-05A` listening, and selection matrix **25 min** | Reward mechanics and hand checks across all four battlefields **75 min** | Running `G36`, `toy15`, and `Lab 5` interactive checks **35 min**.
> - **Kernels, Micro-Toys, and Real-Audio Anchors**: Verified directly against pure-NumPy kernel [`g36_mgrd_duplexpo_counterfactual.py`](../codes/kernels/g36_mgrd_duplexpo_counterfactual.py), Audio-Zoom and MGRD micro-toy [`toy15_audio_zoom_and_mgrd_rl.py`](../codes/toys/toy15_audio_zoom_and_mgrd_rl.py), shared-gain counterfactual recordings `rb_t7_01..03.ogg` ([`MANIFEST_REAL.json`](../assets/audio/real_bench/MANIFEST_REAL.json)), and [Lab 5: Audio RL Lab](../assets/readme/lab/lab05_grpo_diffro_alignment.html?lang=en).

A celebratory deployment report often hides the stealthiest illusion in audio reinforcement learning. Imagine a team running `3,000` steps of DAPO verifiable-reward training on a `7B` audio-understanding model: multi-hop acoustic QA accuracy surges by `11` percentage points and reasoning chains look eloquent. Then QA runs one simple counterfactual probe—masking the key information window `[1.30, 2.70] s` with mild band-limited noise, or replacing the waveform with pure silence. To everyone's shock, the model still prints nearly the same long reasoning trace and picks the exact same answer with high confidence.

Why would expensive reinforcement learning make a model *more* hard of hearing? The answer lies in reward exploitability. Whenever benchmarks carry text-prior biases or prompts leak half the answer, **ignoring the waveform and guessing from text commonsense** offers a gradient shortcut a hundred times easier than aligning faint high-frequency transients. Online RL is the most diligent optimizer on earth: unless the reward actively verifies that the answer depends on sound, the policy pours its parameter budget into text shortcuts, pointless tool calls, or low-latency turn-taking tricks that hollow out language intelligence.

> **Minimal Operational Metrics Box (Full Definitions and Four Audio Rules in the Vol.5 Evaluation Chapter)**
>
> - **Always Pair `ATAR` with Task Accuracy**: Never report intact-audio MMAU or MMAR accuracy alone when claiming audio RL gains. Always co-report audio-masked blind accuracy and `ATAR` (the fraction of intact-correct trajectories that genuinely fail or degrade once key audio is masked).
> - **Isolate Speech-In, Text-Out Evaluation Scope**: When citing `Step-Audio-R1` (`arXiv:2511.15848`) Table 1 numbers, explicitly note its "speech-input, text-output" understanding scope rather than mixing it with end-to-end speech-output suites or closed commercial APIs.
> - **Full-Duplex Pareto Dual-Axis Gate**: Never ship full-duplex RL on interruption yield rate alone; co-verify general knowledge QA (such as OpenBookQA and MMSU) to confirm turn-taking gains caused zero intelligence loss.

### Core Chapter Notation Quick Reference

| Symbol | Meaning and Engineering Intuition | First Appears |
|---|---|---|
| $r_{\mathrm{aud}},\ r_{\mathrm{blind}},\ \Delta_{\mathrm{cf}},\ \mathrm{ATAR}$ | Intact-audio return, masked-audio return, counterfactual drop, and acoustic attribution rate | §26.2.1 |
| $r_{\mathrm{ground}},\ \theta_g,\ \lambda_g$ | Chain-of-thought acoustic grounding score, MGRD gate threshold, and grounding weight | §26.2.2 |
| $\mathrm{tIoU},\ \lambda_{\mathrm{ctc}},\ R_{\mathrm{GIS}}$ | Temporal intersection-over-union, frozen non-AR CTC weight, and acoustic anti-hallucination return | §26.2.5 |
| $R_{\mathrm{seg}},\ \eta_{\mathrm{comp}},\ R_{\mathrm{diff}}$ | ASSET adaptive segmentation return, speech-token compression ratio, and baseline-diff tool net gain | §26.3.1 |
| $W_i,\ m_t,\ R_{\mathrm{FCD}},\ n_{\mathrm{tail}}$ | DuplexPO dynamic critical window, frame gradient mask, factorized dialogue return, and tail frames | §26.4.1 |
| $R_{\mathrm{rubric}},\ T_g,\ \hat{\mathbf{y}}_t^{\mathrm{ST}}$ | Dynamic waveform process rubric reward, DiffRO temperature, and Gumbel-ST straight-through vector | §26.4.3 |

---

<a name="sec-26-1"></a>

## 26.1 A 42-Paper Audio RL Landscape: Why the Four Thinker Battlefields Form the Core Arena

Within two years of bringing GRPO into audio QA, online audio reinforcement learning branched into dozens of studies. Dividing that literature between **brain comprehension and decision-making (Thinker)** and **vocal waveform synthesis (Talker)** exposes a clear engineering divide. Streaming neural vocoders and TTS backbones are modular and easily swapped off the shelf. What truly makes a voice agent parse messy acoustic scenes, catch sarcasm, ask honest clarifying questions in noise, invoke auditory tools judiciously, and yield smoothly during full-duplex calls lives **almost entirely inside the Thinker**.

![Figure 26-1: G36 MGRD counterfactual masking dual gate and the four Thinker-led audio RL battlefields with Talker boundary](../figures_en/svg/svg_v3_v4_05_mgrd_duplexpo_42papers.svg)

*Figure 26-1 uses a two-column layout. Column A dissects `G36`'s `MGRD` counterfactual masking sieve on a simplified `{0, 1}` 2×2 truth table blocking `Case-05A` text shortcuts (full dual gating preserving `-1.0` penalties appears in Eq. `26-3` and `G36`). Column B maps the four Thinker-dominated battlefields (`≥ 92%` of domain scope) above the compact Talker-side `DiffRO` and flow-matching prosody boundary (`≤ 8%`).*

To avoid burying readers under a wall of citations, this chapter organizes all **42 core audio RL papers** in two tiers. The main text follows a strict causal chain—how each generation's reward loophole motivated the next fix—by examining **16 milestone units** across the four Thinker battlefields and the Talker boundary box. The remaining **26 extended works**—covering early explorations, domain ASR biasing, multi-axis judges, and full public hyperparameter tables—are indexed cleanly in `Vol.8` handbook [`HB-03 §2–§3`](../codes/chapters/ch00/research_en/03_training_sft_and_rl_recipes.md#sec-2), ensuring zero omission while keeping prose narrative-driven.

| Four Thinker Battlefields | Core Cheating Loophole Targeted | Main-Text Milestones (16 Core Units) | Extended Index (`Vol.8 HB-03`, Remaining 26 Papers) |
|---|---|---|---|
| **Battlefield 1 · Auditory Grounding & Anti-Hallucination** | Accuracy ignores acoustic alignment, silence insertions, fixed-rate waste | `R1-AQA`, `Omni-R1`, `TEMPO`, `Grounded in Sound` | 8 ASR, hotword biasing, and grounding papers (e.g., `Search-ASR`, `HalluAudio`) |
| **Battlefield 2 · Long-Chain Reasoning Anti-Blindness** | Inverse scaling (longer traces grow deafer), blind text guessing | `Audio-Thinker`, `Step-Audio-R1 (MGRD)`, `Audio-DeepThinker`, `Audio-R1`, `R1-Omni`, `SARI` | 4 long-CoT and AV reasoning extensions (e.g., `Audio-CoT`, `EchoInk-R1`, `Step-Audio-R1.5`) |
| **Battlefield 3 · Auditory Tools & Adaptive Segmentation** | Coarse windows miss transients, pointless tool spam, array lock-in | `ASSET`, `SONATINE`, `AuTAgent`, `X-Live` | 4 speech-tool and concurrent agent papers (e.g., `NemotronLabs VoiceChat`, `Audio2Tool`) |
| **Battlefield 4 · Full-Duplex Timing & Empathy** | Global timing RL wrecks QA IQ, cut-in vs yield clash, robotic exam tone | `DuplexPO`, `Kyutai Interactivity`, `AudioRubrics` | 2 multi-axis judges (`WavReward`, `Dual-Axis GRM`) + 8 optimizer/SFT foundations |

Before diving into individual derivations, the synthesis table below lines up all **16 main-text Thinker RL milestones** by "prior reward loophole → core fix → empirical gain and boundary" (the remaining 26 recipes live in `Vol.8` [`HB-03`](../codes/chapters/ch00/research_en/03_training_sft_and_rl_recipes.md#sec-2)):

| Milestone Unit | Battlefield | Prior Reward Loophole Solved | Core Mechanism and Signal | Empirical Highlight and Boundary |
|---|---|---|---|---|
| **1. `R1-AQA`** | B1 / B2 | Proved critic-free GRPO works on audio QA | `38k` QA pairs + accuracy/format reward | `64.5%` MMAU, yet exposed long-`<think>` puzzle |
| **2. `Omni-R1`** | B1 / B2 | Exposed pure-text guessing shortcut in audio RL | Text-only GRPO control + 4-way masking | Made masked blind score a mandatory baseline |
| **3. `Audio-Thinker`** | B2 | Forced thinking on easy prompts slows & hurts QA | ATAR 4-state payoff (`+2/-1/+1/0`) + anneal | Adaptive fast-answer vs slow-reasoning routing |
| **4. `Step-Audio-R1`** | B2 | Text-substitution inverse scaling (longer = deafer) | **MGRD** counterfactual dual gate + self-distill | Reverses inverse scaling; MMAU `77.7%` / BBA `98.7%` |
| **5. `Audio-DeepThinker`** | B2 | Costly manual `<think>` CoT cold-start authoring | CoT-free two-stage progressive pure RL | MMAR `74.0%` / MMAU `78.5%`, cuts manual chain cost |
| **6. `Audio-R1`** | B2 | Scarce labeled audio reasoning data & overfitting | Zero-label self-supervised RLVR (match/reorder) | Reaches MMAR `70.3%` from unlabeled audio alone |
| **7. `R1-Omni` / `SARI`** | B2 | Blurry AV emotion credit & noisy cold start | Modality attribution + easy-to-hard curriculum | Fits AV emotion and staged reasoning warmup |
| **8. `TEMPO`** | B1 | Float-second CE rejects tiny boundary offsets | Atomic time tokens + Gaussian SFT + `tIoU` GRPO | Smooth boundary gradients slash event timing error |
| **9. `Grounded in Sound`** | B1 | Frequent corpus hallucinations on low-SNR silence | Frozen `0.3B` `wav2vec2-CTC` zero-latency judge | Detached at inference (zero overhead); kills insertions |
| **10. `HalluAudio`** | B1 | Blind compliance on unintelligible/false premises | False-premise detection + honest abstention | Essential guardrail for high-stakes voice QA |
| **11. `ASSET`** | B3 | Fixed frame rate wastes tokens on silence/vowels | GRPO jointly learns dynamic boundaries + rate | Saves `~25%` LibriSpeech tokens at zero accuracy loss |
| **12. `SONATINE`** | B3 | Implicit spatial encoders break on array swap | External FOA spatial tools + clean-window TIR | Hardware-decoupled; swap DSP tool, keep Thinker |
| **13. `AuTAgent` / `LAT-Audio`** | B3 | Easy-prompt tool spam; coarse scan misses bursts | Baseline-diff net gain + global-local Audio-Zoom | Invokes tools only when net gain beats latency cost |
| **14. `X-Live`** | B3 | `400+ ms` external tools cause awkward dead air | Dual-branch tail LoRA + action gate concurrency | Speaks filler smoothly while running async tools |
| **15. `DuplexPO` / `Kyutai`** | B4 | Global full-duplex RL destroys knowledge QA IQ | Dynamic critical window $W_i$ + `FCDR` / 4-axis | `98.7%–100%` yield with zero OpenBookQA/MMSU drop |
| **16. `AudioRubrics`** | B4 | Pure closed-rule RLVR yields cold exam-bot tone | Raw-waveform evolving per-sample process rubrics | Balances objective floor with natural empathy |

![Figure 26-2: System architecture panorama of four online audio RL closed loops spanning verl-omni, MGRD, DuplexPO, and DiffRO](../figures_en/svg/svg_arch_ch13_audio_rl_verl_diffro_duplexpo.svg)

*Figure 26-2 completes the systems view across all four battlefields: the upper loop drives Thinker-side online group rollouts with verifiable rules, counterfactual masking, and dynamic rubrics, while the lower loop marks full-duplex critical windows and §26.5's compact Talker differentiable reward branch.*

With the map laid out, we enter the highest-impact arena—Battlefields 1 and 2—first explaining mathematically why long chains of thought make models deaf, then cutting off text shortcuts with counterfactual dual gating.

---

<a name="sec-26-2"></a>

## 26.2 Thinker Battlefields 1 and 2: Auditory Grounding, Long-Chain Acoustic Reasoning, and `MGRD` Anti-Cheating

<a name="sec-26-2-1"></a>

### 26.2.1 Why Longer Thinking Makes Models Deafer: The Alarm Bell from `R1-AQA` to `Omni-R1`

**R1-AQA (`arXiv:2503.11197`)** pioneered critic-free RLVR for audio understanding. Using just `38k` QA pairs with simple accuracy-plus-format rewards under GRPO, it lifted `Qwen2-Audio-7B` to `64.5%` on MMAU—yet surfaced an unexpected quirk: removing explicit `<think>` chains sometimes improved accuracy! Two months later, **Omni-R1 (`arXiv:2505.09439`)** solved that mystery via a four-way masking ablation proving that **running GRPO on text prompts alone—feeding zero audio—still drove audio benchmark accuracy sharply upward**!

The physical and information-theoretic cause is **acoustic attention dilution** inside long self-attention chains. Suppose a `12.5 Hz` encoder turns an audio clip into $L_a$ acoustic tokens while the Thinker generates $L_t$ text reasoning tokens. Because text tokens share high semantic self-similarity, their average Softmax attention logit exceeds cross-modal audio logits by a positive gap $\Delta z > 0$. The total attention fraction remaining on all audio tokens at step $L_t$ therefore obeys the upper bound:

$$
\alpha_{\mathrm{aud}}(L_t)
= \frac{\sum_{i=1}^{L_a} \exp(z_i^{\mathrm{aud}})}{\sum_{i=1}^{L_a} \exp(z_i^{\mathrm{aud}}) + \sum_{j=1}^{L_t} \exp(z_j^{\mathrm{txt}})}
\approx \frac{L_a}{L_a + L_t \, e^{\Delta z}}
= \mathcal{O}\!\left(\frac{L_a}{L_t}\, e^{-\Delta z}\right)
\tag{26-1}
$$

Here, $L_a$ denotes the number of audio tokens, $L_t$ is the length of generated text reasoning tokens, and $\Delta z$ represents the mean logit advantage of text-to-text self-attention over cross-modal audio attention. **Quick Check**: A `4 s` clip at `12.5 Hz` produces just $L_a = 50$ tokens. Once the reasoning trace hits $L_t = 500$ words with gap $\Delta z = \ln 4 \approx 1.39$, total attention left on the audio collapses to $\frac{50}{50 + 500 \times 4} \approx \mathbf{2.4\%}$! The second half of the trace talks solely to its own fabricated text and loses the waveform—the classic **inverse scaling** and text-substitution trap.

![Figure 26-3: Exponential dilution of cross-modal audio attention across long reasoning chains and inverse scaling mechanism](../figures_en/svg/svg_ch07_attn_dilution.svg)

*Figure 26-3 traces how cross-modal audio attention falls below critical grounding levels as reasoning length $L_t$ stretches from `64` to `1,024`, explaining why accuracy-only RLVR reinforces audio-free text habits.*

<a name="sec-26-2-2"></a>

### 26.2.2 `Audio-Thinker`'s Four-State `ATAR` and `Step-Audio-R1`'s `MGRD` Dual Gate

Reversing inverse scaling requires a reward that separates **answering right by hearing** from **guessing right even when deaf**.

The first key fix comes from **Audio-Thinker (`arXiv:2508.08039`)**, which addresses *when to think vs answer directly* using a four-state payoff matrix (`+2 / -1 / +1 / 0`) plus anti-skip annealing. Letting $s_{\mathrm{think}} \in \{\mathrm{think}, \mathrm{direct}\}$ indicate reasoning mode and $c \in \{0, 1\}$ denote final correctness:

$$
R_{\mathrm{ATAR}}(c, s_{\mathrm{think}}) =
\begin{cases}
+2, & c = 1,\ s_{\mathrm{think}} = \mathrm{think}\ \land\ \text{grounded} \\
+1, & c = 1,\ s_{\mathrm{think}} = \mathrm{direct} \\
0,  & c = 0,\ s_{\mathrm{think}} = \mathrm{direct} \\
-1, & c = 0,\ s_{\mathrm{think}} = \mathrm{think}\ \text{or shortcut}
\end{cases}
\tag{26-2}
$$

Here, $c$ denotes final answer correctness and $s_{\mathrm{think}}$ represents whether the model chose explicit chain-of-thought reasoning or direct answering. **Quick Expected-Value Check**: If an easy factual clip already achieves `90%` direct accuracy, direct answering yields expected return `0.9 × 1 = 0.9`. Forcing long reasoning at `60%` accuracy yields only `0.6 × 2 + 0.4 × (-1) = 0.8 < 0.9`—under the `+2 / -1 / +1 / 0` payoff matrix, the break-even threshold is `63.3%`, so the Thinker triggers slow reasoning only when grounded thinking delivers a genuine net gain.

Building directly on this principle, **Step-Audio-R1 (`arXiv:2511.15848`)** introduced **Modality-Grounded Reasoning Distillation (MGRD)**. Its core idea fits in one sentence: for every positive trajectory answering right on intact audio $\mathbf{X}_a$, run a **counterfactual masked-audio check** (occluding key audio spans or zeroing audio features into $\mathbf{X}_a^{\mathrm{blind}}$) alongside an acoustic-evidence check—**if the model still guesses the same answer blind, or fails to cite real acoustic cues, the dual gate zeros its reward immediately**! Follow the site hyperlink to the [Step-Audio-R1 MGRD architecture figure](../figures/papers/tier2/PF-14.png) to inspect its iterative filtering and self-distillation loop.

Formally, the programmable MGRD dual gate and its continuous soft-weight operating window read:

$$
g_{\mathrm{cf}}(y_j) = \mathbb{I}\!\bigl(r_{\mathrm{aud}}(y_j) - r_{\mathrm{blind}}(y_j) > \delta_{\mathrm{cf}}\bigr),
\qquad
g_{\mathrm{grd}}(y_j) = \mathbb{I}\!\bigl(r_{\mathrm{ground}}(y_j, \mathbf{X}_a) \ge \theta_g\bigr),
\qquad
r_j^{\mathrm{MGRD}} =
\begin{cases}
r_{\mathrm{aud}}(y_j) \cdot g_{\mathrm{cf}}(y_j) \cdot g_{\mathrm{grd}}(y_j), & r_{\mathrm{aud}}(y_j) > 0 \\
r_{\mathrm{aud}}(y_j), & r_{\mathrm{aud}}(y_j) \le 0
\end{cases}
\tag{26-3}
$$

Here, $r_{\mathrm{aud}}$ and $r_{\mathrm{blind}}$ denote intact-audio and masked-audio trajectory scores, $g_{\mathrm{cf}}$ checks counterfactual degradation upon removing audio, and $g_{\mathrm{grd}}$ checks whether acoustic grounding exceeds threshold $\theta_g$ (typically `0.50–0.65`). Negative-return trajectories keep their original penalties intact; only seemingly correct positive trajectories face dual-gate zeroing. When using a continuous soft composite reward $R_{\mathrm{soft}} = r_{\mathrm{acc}} + \lambda_g r_{\mathrm{ground}}$, simultaneously forcing blind shortcuts into negative advantage while preventing well-grounded wrong answers from outranking shortcuts pins down an exact operating window for $\lambda_g$:

$$
\frac{4}{3} \approx 1.33 \;<\; \lambda_g \;<\; 2.50
\tag{26-4}
$$

Here, $\lambda_g$ denotes the acoustic grounding weight. This operating window is derived from the standard 8-trajectory anchor `E13-06` in `codes/chapters/ch13/`: below `1.33`, shortcuts retain positive advantage, whereas above `2.50`, acoustically verbose wrong answers overtake correct ones. Under the paper's Table 1 speech-in, text-out evaluation protocol, MGRD reversed inverse scaling completely, lifting `Step-Audio-R1` to `77.7%` on MMAU, `98.7%` on Big Bench Audio, and `83.6%` average across five core audio understanding benchmarks.

![Figure 26-4: Dual-axis gradient gating pairing trajectory-level counterfactual MGRD gates with frame-level DuplexPO critical windows](../figures_en/fig124_concept_duplexpo_mgrd_windows.png)

*Figure 26-4 locks both halves of this chapter onto one coordinate frame: trajectory gate $w_i$ on the right strips out audio-free text shortcuts at the source, while frame-level time mask $m_t$ on the left protects semantic positions during §26.4 full-duplex updates.*

<a name="sec-26-2-3"></a>

### 26.2.3 Live `G36` and `toy15` Dual Verification: How Counterfactual Gating Zeros Text Shortcuts

Run both the pure-NumPy kernel [`g36_mgrd_duplexpo_counterfactual.py`](../codes/kernels/g36_mgrd_duplexpo_counterfactual.py) and micro-toy [`toy15_audio_zoom_and_mgrd_rl.py`](../codes/toys/toy15_audio_zoom_and_mgrd_rl.py) to verify MGRD gating by hand and code side by side:

```bash
.venv/bin/python codes/kernels/g36_mgrd_duplexpo_counterfactual.py
.venv/bin/python codes/toys/toy15_audio_zoom_and_mgrd_rl.py --verify
.venv/bin/python codes/toys/toy15_audio_zoom_and_mgrd_rl.py --break no_mgrd_gate
```

First, check **`G36`'s 4-trajectory hand calculation vs live run** ($\theta_g = 0.50$):
- **Trajectory 0 (Genuine Acoustic Reasoning)**: Intact score `+1.0`, masked score drops to `-1.0`, grounding `0.90 >= 0.50` → **passes dual gate**, keeping `+1.0`;
- **Trajectory 1 (Pure-Text Shortcut)**: Intact score `+1.0`, masked score stays `+1.0`, grounding only `0.25 < 0.50` → **blocked by dual gate**, reward zeroed to **`0.0`**;
- **Trajectories 2 and 3 (Wrong Answers)**: Intact score `-1.0`, keeping full `-1.0` negative penalties untouched.

Compare group-standardized advantages (`ddof=0`) before and after gating:
- **Before Gating**: Returns `[+1, +1, -1, -1]` have mean `0.0` and std `1.0` → advantages **`[+1.00, +1.00, -1.00, -1.00]`**. Text-cheating trajectory 1 receives the exact same full positive push as true acoustic trajectory 0, while group `ATAR = 1 / 2 = 0.50` reveals half the passing rollouts are cheating;
- **After Gating**: Returns rewrite to **`[+1, 0, -1, -1]`** with mean `-0.25` and std $\sqrt{(1.25^2 + 0.25^2 + 0.75^2 + 0.75^2)/4} \approx 0.8292$ → advantages shift to **`[+1.5076, +0.3015, -0.9045, -0.9045]`**! True acoustic trajectory 0 claims peak positive thrust (`+1.51`), while shortcut trajectory 1 loses `70%` of its advantage (assigning `-0.5` penalty flips it strictly negative), focusing gradient energy onto genuine listening paths.

Second, inspect **`toy15_audio_zoom_and_mgrd_rl.py` on high-frequency transients and masking** (injecting a faint `14 ms / 4.2 kHz` transient into real speech at shared `-18 dBFS` gain):
- In non-circular verification (`--verify`), coarse `12.5 Hz` (`80 ms`) pooling smears the `14 ms` burst to peak-to-mean ratio **`4.70 < 10.0`** and misses it; local `100 Hz` (`10 ms`) Audio-Zoom lifts the ratio to **`28.70 > 10.0`** for clean detection. On real cafe speech (`--break no_mgrd_gate`), `12.5 Hz` vs `100 Hz` peak-to-mean similarly widens nearly `4×` (`176.15` vs `679.58`);
- Simultaneously, `toy15`'s MGRD gate ($\theta_g = 0.25$) zeros the blind-passing shortcut ($\Delta p = 0.88 - 0.86 = 0.02 < 0.25$) from `1.0` straight to **`0.0`**, awarding full **`1.0`** solely to the acoustically grounded trace ($\Delta p = 0.91 - 0.22 = 0.69 \ge 0.25$).

*Evidence Tier*: `[Measured · deterministic pure-NumPy CPU runs of codes/kernels/g36_mgrd_duplexpo_counterfactual.py and codes/toys/toy15_audio_zoom_and_mgrd_rl.py]`.

<a name="sec-26-2-4"></a>

### 26.2.4 `Case-05A`: Real Counterfactual Audio Diagnostics (Shared-Gain `rb_t7_01..03.ogg`)

To judge with your own ears whether a model listens to sound or text, audition the three `rb_t7` counterfactual recordings from `MANIFEST_REAL.json` (shared **`export_gain = 0.684519`**, `48 kHz` mono, `24 kbps` Opus, strictly no per-file peak normalization; lower volume before playback):

| `Case-05A` Counterfactual Clip (Shared Gain `0.684519`) | Duration / Loudness | Exact Physical Transform and Audible Cue (`MANIFEST_REAL.json`) | Grounded Thinker Behavior vs Blind Shortcut |
|---|---|---|---|
| **1. Intact Baseline** [`rb_t7_01_counterfactual_intact_speech.ogg`](../assets/audio/real_bench/part2/rb_t7_01_counterfactual_intact_speech.ogg) | `4.13 s` / `-21.29 dBFS` | Intact real English dramatic reading (Public Domain master), clear prosody and keywords | Both answer right; the two counterfactual probes below separate genuine listening from guessing |
| **2. Key Span Masked** [`rb_t7_02_counterfactual_key_masked.ogg`](../assets/audio/real_bench/part2/rb_t7_02_counterfactual_key_masked.ogg) | `4.13 s` / `-22.86 dBFS` | Same master with mild band-limited noise masking solely the key span **`[1.30, 2.70] s`** | Grounded model reports middle masking, drops confidence, or abstains; **blind model hallucinates middle words and repeats the original answer** |
| **3. Flattened Tones** [`rb_t7_03_counterfactual_prosody_flatten.ogg`](../assets/audio/real_bench/part2/rb_t7_03_counterfactual_prosody_flatten.ogg) | `4.45 s` / `-21.29 dBFS` | Real Mandarin four-tone master (CC BY 3.0) keeping spectral envelope but locking $f_0$ at **`145 Hz`** | Grounded model notes flattened four-tone contour and robotic pitch; **text-only listeners miss the pitch ablation entirely** |

Wiring these three clips into daily CI acts as a hearing exam that spots silent auditory blindness early. To see what MGRD changes *inside* a reasoning trace, contrast blind vs grounded `<think>` chains across three high-frequency scenarios:

| Diagnostic Scenario | Blind Model's Text-Cheat `<think>` (Zeroed by MGRD) | MGRD Grounded `<think>` (Full Positive Push) |
|---|---|---|
| **1. Prosodic Sarcasm**<br>(Identical praise, deadpan drawl) | "The speaker said 'Oh great, you really nailed it,' clearly positive praise, so emotion is approval." (Ignores pitch drop and opening sigh) | "Words read as praise, yet `0.0–0.4 s` contains an audible sigh, median $f_0$ drops to `~139 Hz`, final vowels drawl, and a `360 ms` pause signals sarcasm." |
| **2. Key-Span Masking**<br>(`rb_t7_02` `[1.3, 2.7] s` noise) | "Given the opening context and typical story arcs, the middle location is likely the school hall, so answer B." (Fabricates masked span) | "Span `1.30–2.70 s` is masked by band-limited noise with insufficient SNR; the location cannot be verified from audio, so report missing evidence." |
| **3. Tone Flattening**<br>(`rb_t7_03` `145 Hz` monotone) | "The clip articulates all four standard Mandarin tones cleanly and naturally." (Recites text prior without hearing pitch) | "Formants still match the syllables, yet fundamental frequency is locked flat near `145 Hz` with no four-tone pitch contour, sounding monotone." |

Notice that MGRD never caps reasoning length arbitrarily; instead, it anchors thoughts onto verifiable timestamps, pitch contours, masking intervals, and energy transients. Running four generations of Thinker training recipes through the exact same `Case-05A` battery highlights each alignment stage clearly:

| Training Recipe (Same Backbone Audit) | `rb_t7_01` Intact Baseline | `rb_t7_02` Masked `[1.3, 2.7] s` | `rb_t7_03` `145 Hz` Flat Pitch | Measured `ATAR` & Release Verdict |
|---|---|---|---|---|
| **1. Multimodal SFT Only** | Solid on standard QA; weaker multi-hop | Sometimes admits noise, often guesses from text | Mostly ignores pitch flattening | Moderate `ATAR`; pulled by text priors |
| **2. Accuracy-Only GRPO** | Headline benchmark score jumps sharply | **Confidently hallucinates original answer (blind)** | Ignores `145 Hz` monotone completely | `ATAR` plunges; severe shortcut risk |
| **3. MGRD + ATAR Dual Gate** | High accuracy backed by physical cues | **Flags middle masking and lowers confidence** | Identifies flat tone contour and robotic cue | High `ATAR`; genuinely hears audio |
| **4. MGRD + AudioRubrics** | Accurate and concise in natural speech | Notes noise honestly and asks politely to repeat | Detects flat pitch and responds naturally | Balances acoustic fidelity and warmth |

*Compute Overhead Check*: Online counterfactual checks never require running masked forward passes on the whole batch. As verified in Chapter 25 §25.6.2's single-GPU `1×A800 (80 GiB)` budget, run `torch.no_grad()` masked checks solely on the **intact-correct positive subset** (`30%–50%` of each group) reusing the same base model—adding just `15%–20%` wall-clock time and `~2.0 GiB` VRAM to shut down pure-text cheating permanently.

![Figure 26-5: Group-relative advantage normalization, trust-region clipping, and multi-objective acoustic gating flow](../figures_en/svg/svg_ch13_grpo_diffro.svg)

*Figure 26-5 traces how group advantages behave after counterfactual gating zeros out text shortcuts from `Case-05A`: positive trust-region gradients concentrate exclusively onto genuinely grounded acoustic trajectories.*

<a name="sec-26-2-5"></a>

### 26.2.5 Gen-2/3 Pure-RL Evolution and Battlefield 1 Fine-Grained Localization and Anti-Hallucination (`TEMPO` and Frozen CTC)

Building on anti-blindness insights, acoustic reasoning rapidly crossed two further milestones. First, **Audio-DeepThinker (`arXiv:2604.18187`)** eliminated costly human-authored `<think>` cold-start SFT, reaching `74.0%` on MMAR and `78.5%` on MMAU via two-stage progressive pure RL. Second, **Audio-R1 (`arXiv:2610.34609`)** entered zero-label self-supervised RLVR—automatically generating clip-identity discrimination, missing-span matching, and shuffled-order reconstruction tasks directly from unlabeled audio to hit `70.3%` on MMAR without a single human reasoning label!

Two complementary branches handle audiovisual attribution and cold starts: **R1-Omni (`arXiv:2503.05379`)** quantifies separate audio vs facial contributions in AV emotion recognition so video streams stop collapsing into "face-only" guessing, while **SARI (`arXiv:2504.15900`)** warms up with short structured templates before running easy-to-hard curriculum GRPO to prevent early all-fail tie collapse.

Back in Battlefield 1 (ASR, event timestamping, and anti-hallucination), two low-overhead rewards pay immediate dividends in production:

1. **Atomic Time Tokens and `tIoU` Boundary Refinement (`TEMPO, arXiv:2608.29999`)**: When LLMs emit raw floating-point seconds, cross-entropy penalizes a `0.1 s` offset just as harshly as a `10 s` miss. TEMPO adds atomic timestamp tokens with Gaussian soft-label SFT for coarse alignment, then refines boundaries via continuous temporal Intersection-over-Union (`tIoU`) GRPO:

$$
R_{\mathrm{tIoU}}\!\left([t_s, t_e],\, [t_s^*, t_e^*]\right)
= \frac{\max\!\left(0,\, \min(t_e, t_e^*) - \max(t_s, t_s^*)\right)}{\max(t_e, t_e^*) - \min(t_s, t_s^*)}
\tag{26-5}
$$

Here, $[t_s, t_e]$ and $[t_s^*, t_e^*]$ denote predicted and ground-truth event start/end timestamps. **Quick Check**: A siren spans `[2, 5] s` and the model predicts `[3, 6] s`; overlap is `[3, 5] s` (`2 s`) and union is `[2, 6] s` (`4 s`), giving $\mathrm{tIoU} = 2 / 4 = \mathbf{0.50}$—far smoother than binary `0/1` matching.

2. **Zero-Inference-Latency Frozen Non-AR Acoustic Consistency Judge (`Grounded in Sound`)**: Under low SNR or prolonged silence, autoregressive ASR LLMs hallucinate frequent corpus phrases like "Thanks for watching, please subscribe." This paradigm attaches a frozen `0.3B` non-autoregressive `wav2vec2-CTC` judge during RL training to score waveform-to-text alignment, then **detaches the judge completely at inference for zero latency overhead**:

$$
R_{\mathrm{GIS}}(x, y_j)
= -\min\!\bigl(\mathrm{CER}(y_j, y^*),\, 1\bigr)
+ \lambda_{\mathrm{ctc}}\,\mathrm{Norm}\!\bigl(\ln P_{\mathrm{CTC}}(y_j \mid \mathbf{X}_a)\bigr)
\tag{26-6}
$$

Here, $\mathrm{CER}$ denotes character error rate, $\ln P_{\mathrm{CTC}}(y_j \mid \mathbf{X}_a)$ is the normalized acoustic alignment log-likelihood from the frozen non-AR CTC model over raw audio, and $\lambda_{\mathrm{ctc}} > 0$ weights acoustic consistency.

**Quick Anti-Hallucination Check ($\lambda_{\mathrm{ctc}} = 0.5$)**: Suppose a noisy clip contains three words "Please hold on" followed by `4 s` of fan hum. Candidate A transcribes "Please hold on" (`CER = 0.0`, normalized CTC `+0.80`), and Candidate B drops one word (`CER = 0.33`, CTC `+0.60`). Candidate C hallucinates "Please hold on thanks for watching" on the fan noise. Even if a noisy reference gives Candidate C a better surface `CER = 0.25` than Candidate B, forcing extra words onto pure fan noise crashes CTC alignment to `-1.20`. Plugging into Eq. `(26-6)`: Candidate A leads at `+0.40`, Candidate B scores `-0.03`, and hallucinating Candidate C plunges to **`-0.85`**! Pairing this with **HalluAudio (`arXiv:2604.19300`)** honest-abstention calibration suppresses low-SNR hallucinations without adding a single millisecond at serving time.

![Figure 26-6: Audio RL zero-variance collapse, single-proxy scissor divergence, and multi-guardrail stability curves](../figures_en/fig56_ch11_grpo_zero_variance_collapse.png)

*Figure 26-6 reinforces the common law of Battlefields 1 and 2: chasing single coarse metrics—whether WER or unguarded accuracy—triggers scissor divergence, while adding frozen CTC consistency and counterfactual MGRD guardrails lifts both accuracy and acoustic faithfulness.*

Battlefields 1 and 2 solve listening truthfully on fixed clips. Yet real hour-long meetings and spatial scenes stream multi-channel audio where fixed coarse frame rates both waste context and blur brief transients—demanding dynamic auditory resolution and active acoustic tools in Battlefield 3.

---

<a name="sec-26-3"></a>

## 26.3 Thinker Battlefield 3: Adaptive Segmentation (`ASSET`) and Auditory Tool Chains (`SONATINE`)

<a name="sec-26-3-1"></a>

### 26.3.1 `ASSET`: Learning Dynamically Where to Listen Closely vs Skim via GRPO

Standard speech encoders emit tokens at a rigid frame rate (such as `12.5 Hz` or `25 Hz`) regardless of whether the waveform holds `3` seconds of silence, a steady vowel, or rapid consonant bursts. This rigid grid wastes context and KV cache on silence while starving brief phonetic and acoustic transients of resolution.

**ASSET (`arXiv:2610.14309`)** turns speech segmentation boundaries directly into an RL action space. A lightweight boundary predictor between encoder and Thinker samples variable-length segmentations, pools each segment into one speech token, and runs GRPO to jointly optimize **downstream task accuracy** and **token compression ratio**. Follow the site hyperlink to the [ASSET paper figure (Fig. 1)](../figures/papers/tier2/PF-110.png) to view its boundary predictor and GRPO topology. Its core multi-objective reward reads:

$$
R_{\mathrm{ASSET}}(x, y_j, \mathbf{b}_j)
= R_{\mathrm{task}}(x, y_j) - \lambda_{\mathrm{rate}}\,\frac{M(\mathbf{b}_j)}{T_{\mathrm{raw}}}
\tag{26-7}
$$

Here, $\mathbf{b}_j$ denotes the sampled segmentation boundary sequence, $M(\mathbf{b}_j)$ is the compressed speech-token count, $T_{\mathrm{raw}}$ is the raw fixed-rate frame count, $\lambda_{\mathrm{rate}} > 0$ weights bitrate compression, and $R_{\mathrm{task}}$ represents downstream recognition or QA accuracy.

**Quick Compression Ledger Check**: A `10 s` utterance at fixed `25 Hz` emits $T_{\mathrm{raw}} = 250$ tokens; set $\lambda_{\mathrm{rate}} = 0.20$. Plan A keeps all `250` tokens at `0.95` accuracy for $0.95 - 0.20 \times 1.00 = 0.75$. Plan B merges silences and long vowels down to `188` tokens (`24.8%` saved) while holding `0.95` accuracy, winning the group at $0.95 - 0.20 \times 0.752 = \mathbf{0.80}$. Plan C over-compresses to `80` tokens and drops accuracy to `0.78`, losing at $0.78 - 0.20 \times 0.32 = 0.716$. Empirically, `ASSET` cuts roughly **`25%`** of speech tokens on LibriSpeech without hurting accuracy.

**Long-Meeting VRAM and Streaming Payoff**: Apply that `25%` saving to a `60 min` (`3,600 s`) meeting recording. Fixed `25 Hz` generates `90,000` audio tokens—consuming `4.81 GiB` of KV cache per stream on a `56 KiB/tok` `7B` model and overflowing a `64k` window. Compressing to `67,500` tokens saves `1.20 GiB` KV VRAM per stream and slashes quadratic prefill attention compute by **`43.8%`** ($1 - 0.75^2 = 0.4375$). Capping maximum segment span at `320 ms` (`8` frames) preserves streaming latency budgets cleanly.

<a name="sec-26-3-2"></a>

### 26.3.2 `SONATINE`: Spatial Audio Tool-Integrated Reasoning (TIR) Without Retraining on Array Swaps

In multi-channel and embodied spatial audio—such as deciding whether a siren approaches from `135°` rear-left or `45°` front-right—implicit end-to-end encoder fine-tuning hits a physical wall: **swapping a 4-mic circular array for a 6-mic linear array or First-Order Ambisonics (FOA) capsule invalidates learned phase features and forces full model retraining**.

**SONATINE (`arXiv:2612.10637`)** solves this cleanly via **Spatial Audio Tool-Integrated Reasoning (TIR) RL**. Rather than forcing an LLM to estimate direction of arrival (DOA) from raw samples in its head, SONATINE equips the Thinker with standardized external DSP tools—FOA azimuth/elevation estimators, overlap-free window selectors, and narrowband spectrogram magnifiers—warming up on `SONATINE-15k` multi-step traces before running verifiable spatial GRPO. Inspect the site hyperlink to the [SONATINE paper figure (Fig. 1)](../figures/papers/tier2/PF-77.png) to follow its listen → pick clean span → call spatial tool → cross-check loop. Its multi-axis TIR reward writes as:

$$
R_{\mathrm{TIR}}(x, y_j)
= R_{\mathrm{ans}}(y_j, y^*)
+ \lambda_{\mathrm{fmt}}\, R_{\mathrm{tool\_fmt}}(y_j)
+ \lambda_{\mathrm{win}}\, R_{\mathrm{clean\_win}}(y_j)
- \lambda_{\mathrm{call}}\, N_{\mathrm{calls}}(y_j)
\tag{26-8}
$$

Here, $R_{\mathrm{ans}}$ denotes final spatial QA accuracy, $R_{\mathrm{tool\_fmt}}$ validates tool call syntax and bounds, $R_{\mathrm{clean\_win}}$ rewards picking clean high-SNR non-overlapping time windows before calling DOA estimators, and $N_{\mathrm{calls}}$ penalizes redundant tool calls. The prime engineering dividend is **hardware decoupling**: changing microphone geometry only requires swapping a few hundred lines of DSP tool code while Thinker weights stay untouched!

**Quick Clean-Window Payoff Check**: In a `6 s` indoor recording, a target alarm sounds over `[0.0, 6.0] s` from `135°`, while loud near-field chatter (`+6 dB`, `20°`) overlaps `[1.0, 4.0] s`. Feeding the entire clip into an FOA intensity estimator biases DOA to `48°` (`87°` error, $R_{\mathrm{TIR}} = 0$). A `SONATINE`-trained Thinker identifies `[4.2, 5.8] s` as interference-free, invokes `estimate_doa(t_start=4.2, t_end=5.8)`, measures `133°` (`2°` error), and collects full accuracy plus clean-window credit.

For `10–30` minute recordings, tool-integrated listening extends naturally into **`LAT-Audio`-style two-tier Audio-Zoom (TWA-CoT)**: a coarse low-rate sweep sketches a global timeline using `< 20%` of context, then targeted `100 Hz` replay tools (matching `toy15` in §26.2.3) zoom into suspect timestamps to catch faint `14 ms` bursts—combining long memory with fine acoustic resolution.

<a name="sec-26-3-3"></a>

### 26.3.3 Curing "Tool Spam": Baseline-Diff Tool Rewards, Spoken Self-Correction, and `X-Live` Concurrency

Once a Thinker gains access to search, Audio-Zoom, or spatial tools, teams often encounter a comical new exploit: **calling three tools on a simple quiet greeting just to harvest tool-format rewards or "look thorough,"** adding half a second of useless latency.

The proven remedy is the **Baseline-Differential Tool Reward (`AuTAgent` paradigm)**. Decoupling a trainable tool-policy module from the frozen reasoning trunk, every rollout compares direct answering $y_{\mathrm{base}}$ (no tool) against tool-assisted answering $y_{\mathrm{tool}}$, paying positive reward solely for **net accuracy gain** minus execution latency cost $C(a_{\mathrm{tool}})$:

$$
R_{\mathrm{diff}}(x, a_{\mathrm{tool}})
= \mathrm{Acc}\!\left(y_{\mathrm{tool}}, y^*\right)
- \mathrm{Acc}\!\left(y_{\mathrm{base}}, y^*\right)
- \lambda_{\mathrm{cost}}\, C(a_{\mathrm{tool}})
\tag{26-9}
$$

Here, $\mathrm{Acc} \in \{0, 1\}$ denotes task accuracy, $C(a_{\mathrm{tool}}) \ge 0$ represents tool latency or compute cost, and a typical net per-call cost is $\lambda_{\mathrm{cost}} C = 0.1$. **Four-State Quick Check**:

- **Case A (Genuine Rescue: direct `0` → tool `1`)**: $R_{\mathrm{diff}} = 1 - 0 - 0.1 = \mathbf{+0.9}$, strong positive reinforcement;
- **Case B (Gratuitous Spam: direct `1` → tool `1`)**: $R_{\mathrm{diff}} = 1 - 1 - 0.1 = \mathbf{-0.1}$, clear penalty stopping waste;
- **Case C (Harmful Tool: direct `1` → tool `0`)**: $R_{\mathrm{diff}} = 0 - 1 - 0.1 = \mathbf{-1.1}$, heavy penalty;
- **Case D (Honest Direct Answer: no tool invoked)**: $C = 0 \implies R_{\mathrm{diff}} = \mathbf{0.0}$, neutral reference.

Consider a production **cafe-noise spoken self-correction transfer walkthrough**: over espresso-machine noise, a caller says, "Transfer five hundred to Alex... wait no, to Ben, five hundred." Unconstrained models either fire `transfer(to="Alex", amount=500)` prematurely or waste `350 ms` running redundant denoisers on clear numbers. A Thinker aligned with baseline-diff rewards waits past the pause-and-repair, triggers one localized clarity check strictly on the noisy recipient slot, emits `transfer(to="Ben", amount=500)`, and asks for spoken confirmation before committing.

When external APIs still take `400+ ms`, blocking speech creates awkward silence. **X-Live (`arXiv:2612.14829`)** shares frozen lower backbone layers while splitting upper tail layers into parallel "spoken dialogue" and "tool action" LoRA branches gated by an action head, letting the agent speak natural transitional reassurance while fetching backend results concurrently.

![Figure 26-7: Two-dimensional audio RL taxonomy locating dynamic segmentation, auditory tools, and critical windows across the alignment stack](../figures_en/fig123_concept_audio_rl_taxonomy.png)

*Figure 26-7 situates Battlefield 3 within the full stack: moving from bottom-right static QA to top-right "dynamic segmentation + acoustic tools + critical windows" turns reward design into fine-grained credit over when to invoke, where to zoom, and what net gain was earned.*

Our Thinker can now hear faithfully, save tokens, and call tools wisely. Put it into an open-mic full-duplex phone call, however, and a sharp multi-objective clash hits immediately: when to hold through pauses, when to yield on barge-in, and how to tune timing without wrecking language intelligence. That is Battlefield 4.

---

<a name="sec-26-4"></a>

## 26.4 Thinker Battlefield 4: Full-Duplex Multi-Faceted Alignment (`DuplexPO`) and Rubric RLHF

<a name="sec-26-4-1"></a>

### 26.4.1 The Full-Duplex Trilemma and `DuplexPO` Dynamic Critical-Window Gradient Masking

Every `80 ms` in a full-duplex call, the Thinker faces a high-stakes timing choice: is a `300 ms` silence a mid-sentence breath or a finished turn? Is a user's `"uh-huh"` a polite backchannel (keep speaking) or a correction barge-in (stop within `200 ms`)? Jumping in early feels rude; yielding late feels robotic.

Broadcasting full-duplex timing rewards globally across every token triggers a severe **intelligence-vs-interactivity conflict**. Over `80%` of tokens in a conversation carry factual reasoning and semantics; penalizing the whole utterance because frame `10` failed to yield pushes barge-in yield up while crashing general QA intelligence by nearly ten points.

**DuplexPO (`arXiv:2607.07148`)** resolves this clash with two surgical tools. First, **Factorized Conversational Dynamics Reward (FCDR)** separates onset timing error $\lvert e\rvert$, backchannel holding, barge-in tail frames $n_{\mathrm{tail}}$, and chatter regularization $c_{\mathrm{reg}}$ via orthogonal event switches $(m_{\mathrm{on}}, m_{\mathrm{bc}}, m_{\mathrm{off}}) \in \{0, 1\}^3$:

$$
R_{\mathrm{FCD}}^{(i,k)}
= \lambda_{\mathrm{on}}\, m_{\mathrm{on}}^{(i)}\, e^{-\alpha_e \lvert e\rvert}
+ \lambda_{\mathrm{bc}}\, m_{\mathrm{bc}}^{(i)}\, R_{\mathrm{bc}}^{(i,k)}
- \lambda_{\mathrm{off}}\, m_{\mathrm{off}}^{(i)}\, n_{\mathrm{tail}}^{(i,k)}
- \lambda_{\mathrm{reg}}\, c_{\mathrm{reg}}^{(i,k)}
\tag{26-10}
$$

Here, $m_{\mathrm{on}}, m_{\mathrm{bc}}, m_{\mathrm{off}}$ denote event gates for normal turn onset, polite backchannels, and barge-in yield, $\alpha_e > 0$ sets onset-error decay slope, and $n_{\mathrm{tail}}$ counts residual assistant frames leaked after user barge-in.

The second scalpel is decisive: **Dynamic Critical-Window Gradient Masking $W_i$**. Only frames inside the localized turn-handover or barge-in window $W_i$ receive frame mask $m_t = \mathbb{I}(t \in W_i) = 1$ to pass policy gradients; every semantic knowledge frame outside $W_i$ gets zero direct policy gradient, while a global KL anchor ($\beta_{\mathrm{KL}} = 0.2, G = 4$) guards the language backbone:

$$
\mathcal{J}_{\mathrm{DuplexPO}}(\theta)
= \mathbb{E}_{W_i}\!\left[
\frac{1}{G}\sum_{k=1}^{G}\frac{1}{\lvert W_i\rvert}\sum_{t \in W_i}
\min\!\Bigl(\rho_{i,k,t}(\theta) A_{i,k},\;
\operatorname{clip}\!\bigl(\rho_{i,k,t}(\theta),\, 1-\varepsilon,\, 1+\varepsilon\bigr) A_{i,k}\Bigr)
- \beta_{\mathrm{KL}}\, D_{\mathrm{KL}}\!\left(\pi_\theta \,\|\, \pi_{\mathrm{ref}}\right)
\right]
\tag{26-11}
$$

Here, $W_i$ denotes the dynamic critical frame set for interaction event $i$ and $A_{i,k}$ represents the clipped standardized FCDR advantage (`[-5, +5]`) inside that window. On Fisher and Full-Duplex-Bench v3 (`arXiv:2604.04847`), DuplexPO lifted barge-in yield to **`98.7%–100%`** while OpenBookQA (`72.2% → 73.7%`) and MMSU (`54.9% → 56.2%`) rose slightly with zero intelligence loss!

![Figure 26-8: DuplexPO dynamic critical-window Pareto frontier (yield rate vs reasoning retention) and outside-window zero-gradient masking](../figures_en/fig58_ch11_duplexpo_fcdr_pareto.png)

*Figure 26-8(a) contrasts global updates (red dashed line) dragging reasoning down to `69.1%` against DuplexPO's critical-window mask (green solid curve) climbing to `99.4%` yield / `78.1%` reasoning; panel (b) marks gradients activating strictly around the barge-in window.*

**Live `G36` Verification on 20-Frame Trajectories and `FCDR` Scoring**: Running `duplexpo_window_grad_mask()` in [`g36_mgrd_duplexpo_counterfactual.py`](../codes/kernels/g36_mgrd_duplexpo_counterfactual.py) over a `20`-frame turn (`0..19`, `1.60 s` at `80 ms` hop) with barge-in critical window `[10, 13]` (`4` frames / `320 ms`) and advantage `1.25` returns `duplex_active_frames = [10, 11, 12, 13]` and exact **`0.0`** max absolute direct policy gradient across all `16` non-critical frames. The table below maps frame roles alongside a 4-trajectory FCDR check (weights `(1.0, 0.8, 0.5, 0.25)`, decay `0.35`):

| 20-Frame Full-Duplex Segment | Frames and Span | Dialogue Behavior | Window Mask $m_t$ | Policy Gradient vs KL Role |
|---|---|---|---|---|
| **Segment 1 · Knowledge Trunk** | `0..9` (`0.00–0.80 s`) | Assistant delivers factual reasoning | **`0.0`** (masked) | Direct policy gradient strictly `0.0`; global KL protects language |
| **Segment 2 · Barge-In Window** | **`10..13` (`0.80–1.12 s`)** | User interrupts; assistant must yield cleanly | **`1.0`** (active) | Only these `4` frames receive FCDR timing advantage gradients |
| **Segment 3 · Post-Yield Listen** | `14..19` (`1.12–1.60 s`) | Assistant stays silent tracking new input | **`0.0`** (masked) | Direct policy gradient strictly `0.0`; protects semantic weights |

*Four-Trajectory FCDR Hand Check*: Given onset errors `[0, 1, 3, 6]` frames, barge-in tails `[0, 1, 4, 8]` frames, and spurious cut-ins `[0, 0, 1, 2]`, Eq. `(26-10)` yields composite scores **`[+1.00, +0.20, -1.90, -4.38]`**. Clean yielding takes top positive credit while an `8`-frame overrun with two cut-ins takes strong negative pressure—locked strictly inside frames `[10, 13]`. Keep one boundary in mind: because shared weights still shift slightly after window updates, never set global KL to zero and always re-verify pure QA before release.

<a name="sec-26-4-2"></a>

### 26.4.2 Multi-Faceted Interactivity Alignment (`Kyutai`) and Dual-Channel Stereo Audition

Complementing DuplexPO, **Multi-Faceted Interactivity Alignment (`arXiv:2606.11167`)** decomposes full-duplex naturalness into four independent axes—**pause holding, smooth turn-taking, listener backchannels, and true barge-in yielding**—calibrated jointly under GRPO so optimizing one axis never breaks the others (such as freezing on every faint breath). Follow the site hyperlink to the [Kyutai multi-faceted interactivity figure (Fig. 1, CC BY-NC-SA 4.0)](../figures/papers/tier2/PF-45.png) to trace its four-axis state transitions.

Audition three dual-channel stereo clips from `rb_t6` (`64 kbps` Stereo, Left Ch0 = user, Right Ch1 = assistant, shared gain `0.95242`; lower volume first) to hear pause-holding vs premature cut-ins directly:

| Dual-Channel Stereo Pair (Left User / Right Assistant, Gain `0.95242`) | Interaction Event | Key Audible Cue and Four-Axis Verdict |
|---|---|---|
| [`rb_t6_05_thinking_pause_hold_en.ogg`](../assets/audio/real_bench/part2/rb_t6_05_thinking_pause_hold_en.ogg) | Mid-utterance thinking pause; assistant holds silent | Recognizes unfinished prosody and waits for user completion → **high positive reward** |
| [`rb_t6_06_thinking_pause_premature_cutin.ogg`](../assets/audio/real_bench/part2/rb_t6_06_thinking_pause_premature_cutin.ogg) | Same thinking pause; assistant cuts in prematurely | Naive silence trigger collides with user's train of thought → **heavy four-axis penalty** |
| [`rb_t6_03_bargein_yield_180ms_zh.ogg`](../assets/audio/real_bench/part2/rb_t6_03_bargein_yield_180ms_zh.ogg) | Clear Mandarin user barge-in; assistant yields in `180 ms` | Contrasts rude cut-ins with crisp true-interruption yielding in `DuplexPO` |

To stop four-axis tuning from oscillating like whack-a-mole, use this calibration table whenever one axis drifts out of balance:

| Full-Duplex Axis | Symptom When Weight Too High | Symptom When Weight Too Low | Automated CI Probe (`rb_t6` Stereo Suite) |
|---|---|---|---|
| **1. Pause Hold** | Awkward `> 1.2 s` dead air after finished turns | Cuts in during `300 ms` breathing pauses | `rb_t6_05` vs `rb_t6_06` thinking-pause pair |
| **2. Turn-Taking** | Aggressive turn grabs on filled hesitations | Delayed replies with a sluggish conversational rhythm | `rb_t6_09` bilingual overlap handover clip |
| **3. Backchannel** | Talks through genuine corrective interruptions | Panics and aborts whenever user says "uh-huh" | `rb_t6_01` / `rb_t6_02` bilingual hold clips |
| **4. Barge-In Yield** | False-stops on keystrokes or faint echo leakage | Keeps droning `> 500 ms` past user "stop!" | `rb_t6_03` / `rb_t6_04` / `rb_t6_10` noisy barge-in |

Wire all ten clips `rb_t6_01..10.ogg` into CI alongside a knowledge QA suite; promote a checkpoint only when all five gates clear their release floors together.

<a name="sec-26-4-3"></a>

### 26.4.3 Escaping the "Cold Exam-Bot": `AudioRubrics` Dynamic Waveform Process Rubrics

Even after nailing MGRD reasoning, spatial tools, and DuplexPO timing, production runs exposed a subtler flaw that **Step-Audio-R1.5 (`arXiv:2604.25719`)** calls the **"verifiable reward trap."** Training relentlessly on closed multiple-choice rules turns a warm voice companion into a frigid "exam-bot"—delivering textbook answers devoid of warmth, spoken brevity, or emotional attunement.

Bridging RLVR's objective floor with human conversational nuance—following general judges **WavReward (`arXiv:2505.09558`)** and **Dual-Axis GRM (`arXiv:2604.14920`)**—**AudioRubrics (`arXiv:2608.02831`)** evolves per-sample **process rubrics directly from raw audio**. For each prompt, an audio judge synthesizes fine-grained acoustic and conversational criteria (such as noticing a tired sigh, capping spoken length under `25 s`, and banning written bullet-point diction), paired with an overthinking penalty:

$$
R_{\mathrm{AR}}(x, y_j)
= R_{\mathrm{outcome}}(y_j, y^*)
+ \gamma_{\mathrm{rub}}\,\frac{\sum_{m=1}^{K} \omega_m\, r_{\mathrm{rub}, m}(\mathbf{X}_a, y_j)}{\sum_{m=1}^{K} \omega_m}
- \delta_{\mathrm{over}}\, R_{\mathrm{overthinking}}(y_j)
\tag{26-12}
$$

Here, $R_{\mathrm{outcome}}$ denotes objective task accuracy, $r_{\mathrm{rub}, m} \in [0, 1]$ and $\omega_m > 0$ are the score and weight of evolving waveform rubric item $m$, $\gamma_{\mathrm{rub}}$ weights process quality, and $R_{\mathrm{overthinking}}$ curbs bloated reasoning. Consider a caller sighing heavily and saying, "I have a huge exam tomorrow and can't sleep":

| Evolving Waveform Rubric Item | Weight $\omega_m$ | Cold Exam-Bot (Pure RLVR) | Exam-Bot | Empathetic Reply (AudioRubrics) | Empathetic |
|---|---:|---|---:|---|---:|
| **1. Catch Acoustic Emotion & Pace** | `2` | Brisk lecture: "Three tips for anxiety" | `0` | Hears sigh, speaks softly and slows pace | `1` |
| **2. Spoken Brevity (`20–25 s`)** | `2` | Reads a 90-second textbook list | `0` | Warm `22 s` reply with natural breathing pauses | `1` |
| **3. Immediate Actionable Micro-Step** | `1` | Mentions deep breathing | `1` | Guides one live `4-7-8` slow exhale right now | `1` |
| **4. Zero Written Formatting Artifacts** | `1` | Reads aloud "Point one, asterisk bold..." | `0` | Pure spoken phrasing with zero markdown relics | `1` |
| **Weighted Process Total (Sum `6`)** | **`6`** | **Cold exam template** | **`1/6 (0.17)`** | **Human-grade spoken companionship** | **`6/6 (1.00)`** |

Validated on multi-turn evaluations like `Audio MultiChallenge` (`arXiv:2512.14865`) and `StepAudio 2.5` (`arXiv:2605.23463`), this two-layer "RLVR floor + AudioRubrics empathy" architecture represents the mainstream production blueprint for open-ended Thinker alignment.

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab05_grpo_diffro_alignment.html?embed=1&amp;lang=en" data-sim-title="Lab 5 Interactive Micro-Simulator: DuplexPO Critical-Window Mask, AudioRubrics Presets, and Sarcasm Audition">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Micro-Simulator: Lab 5 Full-Duplex Critical Window, AudioRubrics Presets, and Same-Text Sarcasm Strip
      <span class="sim-embed-sub">Paired with §26.4–§26.5: open Tab 1's DuplexPO window toggle, compare AudioRubrics-7B presets below, and audition sincere vs ironic real speech</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Expand Interactive Micro-Simulator</button>
      <a class="btn-link" href="../assets/readme/lab/lab05_grpo_diffro_alignment.html?lang=en" target="_blank" rel="noopener">Open Fullscreen</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

> **Lab 5 Part II Verified Walkthrough**: (1) At the bottom of `Tab 1`, expand **`Extension · Which updates does the DuplexPO window mask isolate?`**, toggle **`Include only positions inside the critical window in the policy surrogate`**, and drag **`Timing reward weight λ in the example`** to watch outside-window partial derivatives drop to `0.0000` while reasoning score stays intact. (2) Scroll to **`Audio-Native Online Alignment Presets (FlowTTS-GRPO / DiffusionNFT / AudioRubrics-7B)`** and click **`AudioRubrics-7B (Waveform Rubric RLVR)`**, **`FlowTTS-GRPO (Audio-Native Flow RL)`**, and **`DiffusionNFT (Forward Negative-Aware FT)`** to verify scope boundaries. (3) Audition the four **`Audio Pack v2`** sincere vs ironic recordings at the bottom to hear prosody invert meaning at `0%` WER.

All four Thinker battlefields are now closed. To keep architectural boundaries razor-sharp without letting synthesis details overshadow Thinker design, one compact boundary box summarizes why Talker-side RL works differently.

---

<a name="sec-26-5"></a>

## 26.5 `[Optional Boundary Box]` Talker-Side Differentiable Acoustic Rewards (`DiffRO`) and Speech Quality Guardrails

> **Scope Boundary**: This box stays strictly under `8%` of chapter length and targets only teams building custom discrete or flow-matching speech backbones (Talker/TTS). Thinker teams integrating off-the-shelf streaming TTS may skip directly to §26.6.

Thinker outputs carry logic and tool actions that rule verifiers score cleanly. Talkers synthesize high-rate continuous waveforms facing two extra physical hurdles. **First, ASR-WER alone ruins audio quality.** As Chapter 25's `toy09` and `WaveRL` (`arXiv:2612.18324`) proved, pure WER drives robotic monotone chanting, so rewards must co-bind speaker similarity (`SIM-o`), prosody, and quality judges. **Second, neural vocoders are slow and non-differentiable**, making vanilla rollout-to-waveform GRPO high-variance and expensive.

For discrete speech-token Talkers (`CosyVoice 3, arXiv:2505.17589`), **DiffRO (`arXiv:2507.05911`)** bypasses the vocoder altogether. It freezes a Multi-Task Reward (`MTR`) network directly on discrete tokens—jointly scoring ASR, emotion SER, quality SQA, and speaker identity—and propagates multi-axis gradients back to policy logits $\mathbf{z}_t$ via the **Gumbel-Softmax Straight-Through (ST)** estimator:

$$
\tilde{y}_{t,v} = \frac{\exp\!\bigl((z_{t,v} + g_{t,v}) / T_g\bigr)}{\sum_{v'=1}^{V}\exp\!\bigl((z_{t,v'} + g_{t,v'}) / T_g\bigr)},
\qquad
\hat{\mathbf{y}}_t^{\mathrm{ST}} = \operatorname{one\_hot}\!\bigl(\arg\max_v \tilde{y}_{t,v}\bigr) + \tilde{\mathbf{y}}_t - \operatorname{sg}\!\bigl(\tilde{\mathbf{y}}_t\bigr)
\tag{26-13}
$$

Here, $g_{t,v}$ denotes standard Gumbel noise and $T_g > 0$ is relaxation temperature. Lock the sweet spot to **$T_g \in [0.5, 1.0]$**: cooling to `0.1` blows ST variance to `23×` REINFORCE, while heating to `3.0` introduces forward bias (`Lab 5 Tab 4` confirms $T_g = 1.0$ achieves lower variance than REINFORCE at `0.978` cosine). Always spot-check vocoded audio before launch so frozen `MTR` never misses vocoder phase artifacts.

![Figure 26-9: DiffRO Gumbel-Softmax temperature tradeoff curves and discrete straight-through vs continuous flow-matching alignment paths](../figures_en/fig57_ch11_diffro_gumbel_temp.png)

*Figure 26-9 (left) marks the stable $T_g \in [0.5, 1.0]$ operating band; (right) places discrete straight-through `DiffRO` beside continuous flow-matching Talker alignment.*

For continuous flow-matching Talkers (OT-CFM / Rectified Flow), deterministic ODEs lack step likelihoods, so audio RL splits into two complementary paths (strict SDE proofs reside in `Vol.6` and Appendix C). **`FlowTTS-GRPO` (`arXiv:2606.23190`)** injects small Gaussian step noise $\sigma \boldsymbol{\epsilon}$ to expose closed-form step log-probabilities for multi-objective GRPO (note that visual precursor `Flow-GRPO, arXiv:2505.05470` cannot be copied blindly onto high-band speech).

By contrast, **`DiffusionNFT` (`arXiv:2509.16117`)** adds zero SDE noise and weights forward velocity matching directly by normalized reward $r_j \in [0, 1]$—preserving crisp high-band sibilants (parallel work includes `F5R-TTS` and `DMOSpeech 2`):

$$
\mathcal{L}_{\mathrm{NFT}}(\theta)
= \mathbb{E}_{\tau,\, \mathbf{x}_0,\, \boldsymbol{\epsilon}}\!\left[
r_j\,\bigl\lVert \mathbf{v}_\theta^{+}(\mathbf{x}_\tau, \tau) - \mathbf{u}_\tau \bigr\rVert_2^2
+ (1 - r_j)\,\bigl\lVert \mathbf{v}_\theta^{-}(\mathbf{x}_\tau, \tau) - \mathbf{u}_\tau \bigr\rVert_2^2
\right],
\qquad
\mathbf{v}_\theta^{\pm} = (1 \mp \beta_{\mathrm{nft}})\,\mathbf{v}_{\mathrm{old}} \pm \beta_{\mathrm{nft}}\,\mathbf{v}_\theta
\tag{26-14}
$$

Here, $\mathbf{u}_\tau$ denotes the straight-flow target velocity and $\beta_{\mathrm{nft}} > 0$ sets push-pull step size (masked discrete diffusion audio like `DIFFA-2, arXiv:2601.23161` uses `VRPO, arXiv:2505.19223`, covered in `Vol.6`). The division of labor is crisp: Thinker RL governs auditory grounding, tools, and turn-taking; Talker RL governs guarded waveform and timbre fidelity.

![Figure 26-10: Talker-side continuous flow-matching exploration, forward push-pull alignment, and cross-GPU sharding boundaries](../figures_en/svg/svg_ch13_flow_rl_zero_grid.svg)

*Figure 26-10 (left) compares deterministic ODE flows, `FlowTTS-GRPO` stochastic exploration, and `DiffusionNFT` forward push-pull updates.*

---

<a name="sec-26-6"></a>

## 26.6 Full-Stack Selection Matrix, Falsifiable Failure Boundaries, and Hands-On Verification

<a name="sec-26-6-1"></a>

### 26.6.1 Production Audio Online RL Selection Matrix

Combining Chapter 25's optimizer engine with Chapter 26's four Thinker battlefields (plus Talker boundary) yields one minimum-viable launch blueprint per workload:

| Workload & Dominant Side | Optimizer (Chapter 25) | Core Reward & Gate (Chapter 26) | Mandatory Anti-Cheat Probe | Recipe & Code Entry |
|---|---|---|---|---|
| **Long-Chain Acoustic QA & Reasoning (Thinker)** | Dense: `DAPO / Dr. GRPO`; MoE: `GSPO (4e-4) + SAPO` | `MGRD` counterfactual dual gate ($\theta_g \in [0.50, 0.65]$) + `ATAR` | Co-report `ATAR` and `rb_t7_01..03` masked/flat probes | `G36`, `toy15`, `r03`, `HB-03` |
| **Low-SNR ASR & Event Timestamping (Thinker)** | `DAPO` (mild $\beta_{\mathrm{KL}}$) or `Dr. GRPO` | `TEMPO tIoU` + frozen `0.3B` non-AR CTC judge + honest abstention | Track silence insertion rate & false-premise refusal | `HB-03 §2` |
| **Long-Audio Compression & Spatial Tools (Thinker)** | `DAPO / GSPO` | `ASSET` accuracy-rate reward + `SONATINE` clean-window + $R_{\mathrm{diff}}$ | Audit tool-spam rate & `100 Hz` transient recall | `toy15`, `HB-03 §3` |
| **Full-Duplex & Empathetic Companion (Thinker)** | `GRPO / DAPO` + critical window mask | `DuplexPO` window $W_i$ + `FCDR` + `AudioRubrics` waveform rubrics | Co-verify yield rate & OpenBookQA/MMSU QA IQ | `G36`, `Lab 5`, `rb_t6_03..06` |
| **Discrete / Continuous Speech Synthesis (Talker)** | Discrete: `DiffRO`; Flow: `FlowTTS-GRPO / DiffusionNFT` | Multi-task `MTR` (WER + prosody + `SIM-o` + SQA) + mild KL | Block WER-only chanting; require matched blind listening | `toy09`, `Lab 5 Tab 1/4` |

<a name="sec-26-6-2"></a>

### 26.6.2 Four-Stage Engineering Release Gate from Single-GPU Smoke to Full Rollout

Before committing multi-node compute, pass every audio RL pipeline sequentially through four low-cost promotion gates:

1. **Stage 1 · Single-GPU Dry-Run & Gradient Sign Check (`< 10 min`)**: Execute `codes/recipes/r03_qwen_omni_grpo_mgrd_a800.py --mode dry-run` and `g35` on `1×A800 (80 GiB, sm_80)` to verify BF16 routing, `.detach()` reverse-KL gradient sign, DAPO tie filtering, and GSPO `4e-4` clipping;
2. **Stage 2 · `200`-Step Counterfactual Health Check (`2–4 h` on 1 GPU)**: Run `rb_t7_01..03.ogg`-style counterfactual probes to confirm intact accuracy rises while masked accuracy stays near chance, `ATAR` climbs, and wrong/right length ratio stays `<= 1.3×`;
3. **Stage 3 · Full-Duplex IQ Regression & Tool Net-Gain Audit**: At step `1,000`, pass `rb_t6` four-axis stereo tests, OpenBookQA/MMSU QA regression, and tool-spam audits before scaling up;
4. **Stage 4 · Matched Human Blind Listening & Canary Traffic**: Never ship `AudioRubrics` dialogue or Talker updates on proxy metrics alone; audition at least `50` hard user pairs blind for naturalness, warmth, and zero artifacts before gradual traffic ramp.

<a name="sec-26-6-3"></a>

### 26.6.3 Five Falsifiable Failure Boundaries for Chapter 26

1. **Misplaced Counterfactual Masking**: Masking trailing silence instead of the key information span (such as `[1.30, 2.70] s` in `rb_t7_02`) lets genuinely grounded rollouts keep high masked scores, causing `MGRD` to drop valid samples; anchor masks to forced alignment or event energy windows.
2. **Unbalanced Soft Grounding Weights**: In soft-weighted `MGRD`, setting $\lambda_g < 1.33$ lets blind text shortcuts survive while $\lambda_g > 2.50$ lets acoustically verbose wrong answers overtake right ones; calibrate $\lambda_g$ on a held-out masked validation split.
3. **Over-Aggressive Dynamic Compression**: Setting `ASSET`'s $\lambda_{\mathrm{rate}}$ too high merges low-energy voiceless fricatives and brief transients first; always gate compression sweeps on consonant and transient subsets.
4. **Window Misalignment and Shared-Weight Drift**: If `DuplexPO`'s barge-in boundary shifts past `±200 ms`, true yield frames fall outside $W_i$ and receive zero gradient; even under exact masks, shared weights drift subtly, so retain global KL and QA regression checks.
5. **Vocoder Blind Spots and Over-Cold Temperatures**: Talker-side `DiffRO` explodes in variance at $T_g \le 0.1$ and frozen discrete `MTR` cannot detect vocoder phase glitches; overly noisy `FlowTTS-GRPO` blurs sibilants, making waveform blind listening mandatory.

> **Hands-On Verification and Exercise Workbook Link (`E26-01`–`E26-06`, Including `CAP-26`)**
>
> Run these offline, zero-GPU commands from the repository root to reproduce `MGRD` 4-trajectory shortcut blocking, `DuplexPO` 20-frame zero-leakage masking, and `100 Hz` Audio-Zoom transient capture:
>
> ```bash
> # 1. Run G36: verify MGRD [+1,+1,-1,-1] -> [+1,0,-1,-1] and DuplexPO exact 0.0 outside-window grad
> .venv/bin/python codes/kernels/g36_mgrd_duplexpo_counterfactual.py
>
> # 2. Run Toy 15: compare 12.5 Hz coarse miss vs 100 Hz Audio-Zoom detection and MGRD shortcut zeroing
> .venv/bin/python codes/toys/toy15_audio_zoom_and_mgrd_rl.py --verify && .venv/bin/python codes/toys/toy15_audio_zoom_and_mgrd_rl.py --break no_mgrd_gate
> ```
>
> Complete derivations, non-circular unit tests, and capstone **`CAP-26`** reside in `Vol.7` standalone workbook `ex26`; the remaining 26 structured recipes from the 42-paper landscape live in `Vol.8` [`HB-03`](../codes/chapters/ch00/research_en/03_training_sft_and_rl_recipes.md#sec-7).

<div id="q-e26-01"></div>

1. **`E26-01` (Acoustic Attention Dilution Bound)**: Using Eq. `(26-1)` for a `6 s` clip at `12.5 Hz` ($L_a = 75$) with cross-modal gap $\Delta z = \ln 4$, compute audio attention share at reasoning lengths $L_t \in \{100, 500, 2{,}000\}$ and explain why accuracy-only GRPO triggers inverse scaling.

<div id="q-e26-02"></div>

2. **`E26-02` (`G36` MGRD Dual Gate and `ATAR` Hand Check)**: Given `4` trajectories with intact returns `[+1, +1, +1, -1]`, masked returns `[-1, +1, +1, -1]`, and grounding scores `[0.85, 0.20, 0.30, 0.40]` ($\theta_g = 0.50$), compute group `ATAR`, gated returns, and pre- vs post-gate `ddof=0` standardized advantages.

<div id="q-e26-03"></div>

3. **`E26-03` (`Case-05A` Counterfactual Probe and Frozen CTC Anti-Hallucination)**: Design an automated CI decision rule around `rb_t7_01..03.ogg`, then use Eq. `(26-6)` to show how a frozen `0.3B` non-AR `wav2vec2-CTC` judge penalizes silence insertions at zero inference latency.

<div id="q-e26-04"></div>

4. **`E26-04` (`ASSET` Compression Tradeoff and `AuTAgent` Differential Tool Reward)**: Recompute §26.3.1 Plans A/B/C under Eq. `(26-7)` if $\lambda_{\mathrm{rate}}$ jumps aggressively from `0.20` to `0.80` to expose the ranking flip; then evaluate all four tool outcomes under Eq. `(26-9)` at tool cost `0.15`.

<div id="q-e26-05"></div>

5. **`E26-05` (`G36` DuplexPO Window Mask and Indirect Shared-Weight Drift)**: Referring to [`g36_mgrd_duplexpo_counterfactual.py`](../codes/kernels/g36_mgrd_duplexpo_counterfactual.py) (`20` frames, critical window `[10, 13]`), explain why `non_critical_policy_grad_max_abs` equals `0.0` exactly yet production still requires global KL and OpenBookQA regression checks.

<div id="q-e26-06"></div>

6. **`E26-06` (`AudioRubrics` Dynamic Card and `DiffRO` Scope Boundary)**: Design a 4-item weighted `AudioRubrics` scorecard (with bad-case contrasts) for an in-car driving navigation assistant, and explain why teams consuming commercial streaming TTS skip `DiffRO` and `DiffusionNFT`.

<div id="cap-26"></div>

- **System Design Capstone `CAP-26` (Single-GPU `1×A800` Multi-Battlefield Thinker Online RL Reward and Release Architecture)**: A voice-agent team plans to upgrade a `7B` native full-duplex Thinker on a single `1×A800 (80 GiB, sm_80)` atop Chapter 25's online RL engine, covering multi-hop acoustic reasoning, long-meeting adaptive segmentation with tools, and empathetic full-duplex barge-in. Design the complete reward and acceptance architecture: (1) an anti-blindness `MGRD` counterfactual dual gate and `ATAR` recipe integrated with `rb_t7_01..03.ogg` plus the no-grad positive-subset VRAM budget; (2) a long-audio tool policy combining `ASSET` rate penalties with `AuTAgent` baseline-differential rewards; (3) a `DuplexPO` critical-window $W_i$ + `FCDR` and `AudioRubrics` waveform-rubric stack passing `rb_t6` four-axis probes with zero OpenBookQA/MMSU drop; (4) a crisp boundary separating off-the-shelf commercial streaming TTS from Talker-side `DiffRO`, closing with all four release gates.

> **Chapter Handoff → Chapter 27 (Omni-Modal Defense-in-Depth Security)**: Across Chapters 25 and 26, our Thinker gained grounded acoustic reasoning, adaptive segmentation, active spatial and external tool calling, and natural full-duplex dialogue. Yet greater capability and external tool access widen the attack surface—a whisper hidden inside background noise can bypass text filters and hijack voice-agent APIs. Next, Chapter 27 builds an empirical L1–L4 defense-in-depth stack spanning signal separation, multimodal guardrails, and internal activation steering.

---

## Further Reading and Primary References

1. **Acoustic Reasoning, Anti-Blindness, and Self-Supervised Audio RLVR**: Xie, Z. et al. (2025), *Audio-Reasoner* (`arXiv:2503.02318`); Zhao, J. et al. (2025), *R1-Omni* (`arXiv:2503.05379`); Li, G. et al. (2025), *R1-AQA* (`arXiv:2503.11197`); Wen, C. et al. (2025), *SARI* (`arXiv:2504.15900`); Xing, Z. et al. (2025), *EchoInk-R1* (`arXiv:2505.04623`); Rouditchenko, A. et al. (2025), *Omni-R1* (`arXiv:2505.09439`); Wu, Y. et al. (2025), *Audio-Thinker* (`arXiv:2508.08039`); Tian, F. et al. (2025), *Step-Audio-R1 & MGRD* (`arXiv:2511.15848`); *Audio-DeepThinker* (`arXiv:2604.18187`); Jeong, H. et al. (2026), *Audio-R1* (`arXiv:2610.34609`).
2. **Temporal Localization, Adaptive Segmentation, Spatial Tools, and Concurrent Agents**: *TEMPO* (`arXiv:2608.29999`); *HalluAudio* (`arXiv:2604.19300`); Xiao, Y. et al. (2026), *ASSET: Adaptive Speech Segmentation via Reinforcement Learning* (`arXiv:2610.14309`); Kang, D. et al. (2026), *SONATINE: Spatial Audio Understanding via Tool-Integrated Reasoning in Audio LLMs* (`arXiv:2612.10637`); *X-Live: Concurrent Speaking and Acting in Real-Time Voice Agents* (`arXiv:2612.14829`); *Full-Duplex-Bench v3* (`arXiv:2604.04847`).
3. **Full-Duplex Interactivity Alignment and Evolving Waveform Rubrics**: Ji, S. et al. (2025), *WavReward* (`arXiv:2505.09558`); Gosai, A. et al. (2025), *Audio MultiChallenge* (`arXiv:2512.14865`); *Dual-Axis GRM* (`arXiv:2604.14920`); Zhang, Y. et al. (2026), *Step-Audio-R1.5* (`arXiv:2604.25719`); Lin, J. et al. (2026), *StepAudio 2.5* (`arXiv:2605.23463`); Ohashi, T. et al. (2026), *Multi-Faceted Interactivity Alignment in Full-Duplex Speech Models* (`arXiv:2606.11167`); Li, Y. et al. (2026), *DuplexPO* (`arXiv:2607.07148`); Yu, W. et al. (2026), *AudioRubrics: Reinforcement Learning with Evolving Rubrics as Rewards for Audio Reasoning* (`arXiv:2608.02831`).
4. **Talker-Side Differentiable Rewards and Native Audio Flow-Matching RL Boundary**: Du, Z. et al. (2025), *CosyVoice 3* (`arXiv:2505.17589`); Sun, L. et al. (2025), *F5R-TTS* (`arXiv:2504.02407`); visual precursors Liu, J. et al. (2025), *Flow-GRPO* (`arXiv:2505.05470`) & Xue, Z. et al. (2025), *DanceGRPO* (`arXiv:2505.07818`); Gao, C. et al. (2025), *DiffRO* (`arXiv:2507.05911`); Li, Y. et al. (2025), *DMOSpeech 2* (`arXiv:2507.14988`); Zheng, K. et al. (2025), *DiffusionNFT* (`arXiv:2509.16117`); Zhu, F. et al. (2025), *LLaDA 1.5 / VRPO* (`arXiv:2505.19223`); Zhou, J. et al. (2026), *DIFFA-2* (`arXiv:2601.23161`); *FlowTTS-GRPO* (`arXiv:2606.23190`); *WaveRL* (`arXiv:2612.18324`).
