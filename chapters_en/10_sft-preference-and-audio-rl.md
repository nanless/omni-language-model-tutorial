# Chapter 10: Multimodal SFT, Preference Optimization & Audio RL

🌐 [简体中文](../chapters/10_sft-preference-and-audio-rl.md) ｜ **English**

> **Prerequisites & Dual-Track Reading Guide**: This chapter sits at **Gate 2b+3**, continuing from [Chapter 9 (Audio Data Engineering & Multimodal Pretraining)](09_data-engineering-and-multimodal-pretraining.md) and assuming Chapter 0 foundations (log-likelihood, KL divergence, cross-entropy) alongside Chapter 9's speech scaling laws, corpus governance, and Stages 1–3 pretraining. **§10.1–§10.4** form the required engineering core (multimodal SFT and anti-forgetting, SFT quality gating and packing, one master RL equation with offline preference optimization, and online/flow/differentiable audio RL); first-pass readers may skip `[★★ Advanced]` **§10.5**. Pair your reading with interactive **[Browser Lab 5 (GRPO/GSPO, DiffRO & DuplexPO Alignment Lab)](../assets/readme/lab/lab05_grpo_diffro_alignment.html?lang=en)**, **4 deterministic comparative listening clips** ([`MANIFEST.json`](../codes/chapters/ch10/audio/MANIFEST.json)), and **18 pure-NumPy zero-GPU exercises** ([`chapter10_experiments.py`](../codes/chapters/ch10/chapter10_experiments.py)). Policy-gradient proofs live in [Appendix C §22.1](22_appendix-advanced-math.md#sec-22-1), discrete-diffusion VRPO lives in [Chapter 16 §16.3](16_continuous-and-diffusion-audio-lm.md#sec-16-3), and multi-GPU CLI recipes plus bilingual LoRA deployment live in [HB-03](../codes/chapters/ch00/research_en/03_training_sft_and_rl_recipes.md) and [HB-07 Workshop 2](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md).

| Reading Track | Recommended Coverage | Interactive Lab, Audio & Skip Guidance |
|---|---|---|
| **🌱 First-Pass Core Track (§10.1–§10.4, §10.6)** | §10.1 SFT adherence & anti-forgetting → §10.2 synthetic chat & packing → §10.3 one master equation & offline preference → §10.4 online & differentiable audio RL → §10.6 | Pair with [Lab 5](../assets/readme/lab/lab05_grpo_diffro_alignment.html?lang=en) and the 4 audio clips; **`§10.1–§10.4` have zero dependency on Ch11** |
| **🔬 Second-Pass Advanced Track (§10.5 `[★★]`)** | Full chapter including §10.5 (DuplexPO, MGRD, 2026 Post-RLVR Audio RLHF & MoE ZeRO-2/3 VRAM) | Pair with [Appendix C §22.1](22_appendix-advanced-math.md#sec-22-1) proofs, [HB-03](../codes/chapters/ch00/research_en/03_training_sft_and_rl_recipes.md) & [HB-07 Workshop 2](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md) |

> **Recommended Causal Reading Order for Part III**: **`Ch09 → Ch11 → Ch10 → Ch12`**. Reading [Chapter 11](11_full-duplex-dialogue.md) first builds physical intuition for full-duplex turn-taking before `§10.5.1 DuplexPO`. Readers following numeric order `Ch09 → Ch10 → Ch11` never need to jump forward: `§10.1–§10.4` have **zero dependency** on Chapter 11, and `§10.5.1` opens with a self-contained 5-state and 4-metric micro-card.

[Chapter 9](09_data-engineering-and-multimodal-pretraining.md) established million-hour audio governance, four-layer licensing gates, deduplication, and Stages 1–3 four-modality pretraining. Yet two post-training chasms still separate a freshly pretrained checkpoint from a production assistant: **SFT forgetting and instruction dulling**—amplifying the "voice tax," eroding text reasoning, and breaking formatting—and the **likelihood-versus-perception mismatch**, where teacher-forced cross-entropy fails against exposure bias, inverted CoT scaling, monotone prosody, and full-duplex cut-ins.

This chapter follows a three-step arc: protect existing intelligence first, unify the RL framework second, and then dissect each audio-specific knob one by one. Section §10.1 covers multimodal SFT instruction adherence, five anti-forgetting defenses, and replay dynamics; §10.2 bridges Chapter 9's funnel into synthetic spoken dialogue, multi-stream masking, and leak-free `varlen` packing; §10.3 unifies the chapter under **one Master Audio-RL Equation + six architectural knobs** and derives offline DPO, SimPO, and KTO.

Section §10.4 dissects online verifiable RL (GRPO, GSPO, and the four upgrades `DAPO`, `Dr. GRPO`, `SAPO`, `CISPO`), continuous flow-matching RL, and differentiable token optimization (DiffRO). Section §10.5 examines critical-window full-duplex surgery (DuplexPO), acoustic-grounded filtering (MGRD), 2026 Post-RLVR Audio RLHF, and multi-GPU MoE stability; §10.6 compiles failure boundaries, selection matrices, and 18 tiered zero-GPU exercises.

### Chapter Highlights Quick Index (Highlights → Equations / Figures / Experiments)

| Chapter Highlight | Equations | Figures | Experiments / Exercises |
|---|---|---|---|
| Multimodal SFT, MoLoRA Isolation, Replay & Zero-Pad Packing ([§10.1–§10.2](#sec-10-1)) | Eq. (10-1)–Eq. (10-8) | Fig. 166 | [`E10-01`](#e10-01)–[`E10-07`](#e10-07) |
| Master Audio-RL Equation & Offline DPO/SimPO/KTO ([§10.3](#sec-10-3)) | Eq. (10-9)–Eq. (10-12) | Fig. 123, Fig. 157 | [`E10-08`](#e10-08)–[`E10-10`](#e10-10) |
| Online Audio RL: GRPO, Zero-Variance, MoE GSPO & DiffRO ([§10.4](#sec-10-4)) | Eq. (10-13)–Eq. (10-20) | Fig. 56, Fig. 151, Fig. 57, Fig. 158 | [`E10-11`](#e10-11)–[`E10-14`](#e10-14) |
| Critical-Window DuplexPO, Grounded MGRD & Anti-Hacking ([§10.5](#sec-10-5)) | Eq. (10-21)–Eq. (10-24) | Fig. 58, Fig. 124 | [`E10-15`](#e10-15)–[`E10-18`](#e10-18) |

---

<a name="sec-10-1"></a>

## 10.1 Multimodal SFT, Instruction Adherence & Anti-Forgetting Defenses

<a name="sec-10-1-1"></a>

### 10.1.1 Handoff from Chapter 9 Pretraining & Multimodal SFT Instruction Adherence

[Chapter 9 §9.5 (including Figure 122)](09_data-engineering-and-multimodal-pretraining.md) already detailed Stages 1–3 of the five-stage pretraining curriculum across Moshi, GLM-4-Voice, Qwen2.5/3/3.5-Omni, Phi-4-Multimodal, MiniCPM-o 4.5, and MiMo-Audio. This section picks up directly at Stage 4 (multimodal and full-duplex SFT), focusing on shaping a hearing-and-speaking base model into an instruction-following conversational assistant without erasing text intelligence.

Post-training audits from 2025–2026 exposed a pervasive failure mode: models scoring strongly on ASR and audio MCQs often fail spoken prompts carrying strict constraints such as word limits, JSON slots, or multi-turn persona shifts. Two diagnostic benchmarks and two sample-efficient SFT paradigms now anchor Stage 4:

- **Quantitative adherence & forgetting probes**: **IFEval-Audio** (Gao et al., `arXiv:2505.16774`) pairs audio with written instructions and checks output format, length and other constraints. **Speech-IFEval** (Lu et al., `arXiv:2505.19037`) compares a speech model with a cascade using its original text model and measures forgetting by the relative difference in instruction-following rates.
- **Sample-efficient self-distilled SFT**: **SALAD** (Cuervo et al., `arXiv:2510.13632`) combines active uncertainty sampling with cross-modal teacher distillation to narrow the speech-text gap using **over `10×` less speech data**; **DeSTA2.5-Audio** (Lu et al., `arXiv:2507.02768`) aligns general hearing on `5M` self-generated QA pairs without external style mismatch; **MiniCPM-o 4.5** (Cui et al., `arXiv:2604.27393`) jointly fine-tunes live audiovisual instructions over `1 Hz` TDM frames.

<a name="sec-10-1-2"></a>

### 10.1.2 Five Engineering Defenses Against the "Voice Tax" & Catastrophic Forgetting

Injecting hearing into a strong text LLM exposes engineers to three tightly coupled failure modes:

1. **Modality Gap & "Voice Tax"**: Even when speech is heard flawlessly, end-to-end audio LLMs score sharply lower on spoken math and logic queries than on identical text prompts. VERA (`arXiv:2509.26542`) documents native spoken math accuracy plunging from `74.8%` to `6.1%`, corroborated by VoiceBench (`arXiv:2410.17196`) and $\tau$-Voice.
2. **Catastrophic Forgetting**: Updating full LLM weights directly on narrow speech distributions (ASR or short QA) rapidly overwrites world knowledge, coding skill, and safety alignment.
3. **Task Overfitting**: Even under LoRA, prolonged tuning on short transcriptions and captions suppresses emergent cross-modal reasoning and open-ended storytelling.

Practice across 2024–2026 crystallized **five complementary anti-forgetting defenses**, acting on parameter isolation, scaling regularization, target distributions, data ratios, and modular topology:

- **Defense 1 — Frozen Backbone + Modality-Routed Adapters (MoLoRA)**: Pioneered by **Phi-4-Multimodal** (`arXiv:2503.01743`) and **Freeze-Omni** (`arXiv:2411.00774`), locking `100%` of base text weights while activating dedicated audio $\mathrm{LoRA}_A$ and projectors exclusively on audio paths. Pure text prompts bypass audio adapters entirely, guaranteeing mathematically zero text drift.
- **Defense 2 — SALMONN Stage-3 Activation Tuning**: LoRA attaches a low-rank parallel branch $\mathbf{W}' = \mathbf{W} + \frac{\alpha}{r}\mathbf{B}\mathbf{A}$ beside frozen weights $\mathbf{W}$. **SALMONN** (`arXiv:2310.13289`) showed that after short-caption overfitting, cross-modal storytelling is masked rather than erased by an oversized scale $\alpha / r$: dialing $\alpha / r$ down toward `2.0` at inference immediately restores emergence. Self-generating a few long completions at reduced scale and tuning `~12` steps at full scale permanently lifts the suppression.
- **Defense 3 — Self-Generated Cross-Modal Context Distillation**: External human or third-party audio SFT targets differ stylistically from the base LLM, pulling its distribution off-center under cross-entropy. **DiVA** (`arXiv:2410.02678`) feeds speech transcripts through the frozen base LLM as a teacher and minimizes KL divergence so the audio-conditioned student matches its own text distribution—beating early full-tuning baselines with `~3,500 h` at `<1%` compute (over `100×` cheaper). **DeSTA2.5-Audio** (`arXiv:2507.02768`) scales this to `5M` self-generated pairs (`DeSTA-AQA5M`).
- **Defense 4 — High-Ratio Pure Text Replay & Interleaved Continual Pre-Training**: Full-parameter unfreezing for deep acoustic reasoning requires sustained text replay in every batch. Industrial consensus converges near **`50%`**: **Moshi** (`arXiv:2410.00037`) retains `50%` pure text batches in Stage 1, **MiMo-Audio** (`arXiv:2512.23808`) trains on **`2.6T` text vs. `2.4T` audio (`~52%` text)**, and **GLM-4-Voice** (`arXiv:2412.02612`) synthesizes interleaved audio tokens straight from web text.
- **Defense 5 — Thinker–Talker & Sparse MoE Decoupling**: **Qwen2.5-Omni** (`arXiv:2503.20215`) and **Qwen3-Omni** (`arXiv:2509.17765`) confine semantic planning to the Thinker and isolate high-rate acoustic codebooks in a separate Talker, blocking fine-grained acoustic gradients from eroding core language features. Sparse MoE routing further partitions acoustic and textual capacity across specialized experts.

For self-generated context distillation (Defense 3, extending Chapter 9 SALAD Eq. `(9-2)` to multi-step SFT sequences), let $\mathbf{X}_a$ denote encoded audio, $\mathbf{X}_t$ its transcript or metadata prompt, $p_{\mathrm{ref}}(\cdot \mid \mathbf{X}_t)$ the frozen text teacher, and $p_\theta(\cdot \mid \mathbf{X}_a)$ the trainable audio student. Token-level forward KL distillation optimizes:

$$
\mathcal{L}_{\mathrm{distill}}(\theta)
= \frac{1}{L}\sum_{i=1}^{L} D_{\mathrm{KL}}\!\left(p_{\mathrm{ref}}\!\left(\cdot \mid \mathbf{X}_t, y_{<i}\right) \,\Big\|\, p_\theta\!\left(\cdot \mid \mathbf{X}_a, y_{<i}\right)\right)
\tag{10-1}
$$

Because the base model generates its own teacher distribution, aligning audio embeddings to equivalent text hidden states drives $\mathcal{L}_{\mathrm{distill}} \to 0$ without disturbing base style, safety boundaries, or reasoning chains.

<a name="sec-10-1-3"></a>

### 10.1.3 Temperature-Scaled Mixing & Text-Replay Forgetting Dynamics

Building on the pretraining mix and Figure 55 Pareto knee in [Chapter 9 §9.5.3](09_data-engineering-and-multimodal-pretraining.md#sec-9-5-3), Stage 4 multimodal SFT multi-task mixing and replay still requires setting two core hyperparameters: sampling weights across imbalanced task domains, and whether pure text replay ratio $\rho_{\mathrm{txt}}$ belongs at `10%`, `50%`, or `80%`. We derive closed-form models for both via the five-step protocol.

Imagine scooping training batches from four water tanks. Scooping strictly proportional to tank volume starves a `1%` rare-dialect tank; scooping equally across all four rapidly drains and overfits the small tank. **Temperature-scaled sampling** provides a smooth exponent dial between those extremes.

Meanwhile, continual pre-training acts like a tug-of-war: audio updates pull weights away from the text optimum while text replay pulls them back, settling into a dynamic steady state.

**Minimal Two-Domain Hand Example (matching `E10-01`)**: Take two domains: high-resource $N_1 = 100$ and low-resource $N_2 = 1$. Natural low-resource share is $p_2(1) = 1/101 \approx 0.009901$. Setting mixing temperature $T_{\mathrm{mix}} = 2$ takes square roots ($100^{1/2} = 10$ and $1^{1/2} = 1$), lifting the rare domain's sampling probability to:

$$
p_2(2) = \frac{1^{1/2}}{100^{1/2} + 1^{1/2}} = \frac{1}{11} \approx 0.090909, \qquad
\kappa_2(2) = \frac{1/11}{1/101} = \frac{101}{11} \approx 9.1818
$$

Raising temperature from $1$ to $2$ amplifies rare-domain visibility more than ninefold while leaving the major domain with `90.9%` dominance.

**General Mixing Law & Forgetting Dynamics**: Across $D$ positive-size domains $\{N_d\}_{d=1}^{D}$ (here $D$ denotes the domain count, distinct from total token budget $D$ in Chapter 9 scaling laws) and temperature $T_{\mathrm{mix}} > 0$, the numerically stable temperature-scaled mixing distribution is:

$$
p_d(T_{\mathrm{mix}})
= \frac{N_d^{1/T_{\mathrm{mix}}}}{\sum_{d'=1}^{D} N_{d'}^{1/T_{\mathrm{mix}}}}
= \frac{\exp\!\left(\frac{1}{T_{\mathrm{mix}}}(\ln N_d - \ln N_{\max})\right)}{\sum_{d'=1}^{D}\exp\!\left(\frac{1}{T_{\mathrm{mix}}}(\ln N_{d'} - \ln N_{\max})\right)}
\tag{10-2}
$$

where $N_{\max} = \max_{d'} N_{d'}$ prevents floating-point overflow on trillion-token counts. Equation `(10-2)` yields each domain's oversampling boost $\kappa_d$ and sampling Shannon entropy $H(p)$:

$$
\kappa_d(T_{\mathrm{mix}}) = \frac{p_d(T_{\mathrm{mix}})}{N_d / \sum_{d'=1}^{D} N_{d'}}, \qquad
H(p) = -\sum_{d=1}^{D} p_d(T_{\mathrm{mix}})\ln p_d(T_{\mathrm{mix}})
\tag{10-3}
$$

Next, model text-replay ratio $\rho \in [0, 1]$ via two-state linear relaxation dynamics. Let normalized text retention $r_{\mathrm{txt}}(s) \in [r_{\min}, 1]$ start at $r_{\mathrm{txt}}(0) = 1$ with forgetting floor $r_{\min} = \mathrm{Acc}_{\mathrm{floor}} / \mathrm{Acc}_{\mathrm{base}}$. Audio fraction $1-\rho$ decays retention toward $r_{\min}$ at rate $\gamma_f$, while text replay fraction $\rho$ restores it toward $1$ at rate $\gamma_r$:

$$
\frac{d r_{\mathrm{txt}}}{ds} = -\gamma_f (1 - \rho)\left(r_{\mathrm{txt}} - r_{\min}\right) + \gamma_r \rho \left(1 - r_{\mathrm{txt}}\right)
\tag{10-4}
$$

Collecting $r_{\mathrm{txt}}$ terms in Eq. `(10-4)` with total relaxation rate $\lambda_{\mathrm{tot}} = \gamma_f (1 - \rho) + \gamma_r \rho$ and steady-state equilibrium $r_{\mathrm{txt}}^{\infty}(\rho) = \frac{\gamma_r \rho + \gamma_f (1 - \rho) r_{\min}}{\lambda_{\mathrm{tot}}}$ yields the standard first-order linear ODE $\frac{d r_{\mathrm{txt}}}{ds} + \lambda_{\mathrm{tot}} r_{\mathrm{txt}} = \lambda_{\mathrm{tot}} r_{\mathrm{txt}}^{\infty}(\rho)$.

Multiplying both sides by the integrating factor $e^{\lambda_{\mathrm{tot}} s}$ collapses the left side into $\frac{d}{ds}\bigl(e^{\lambda_{\mathrm{tot}} s} r_{\mathrm{txt}}(s)\bigr)$. Integrating from $s = 0$ to $S$ with $r_{\mathrm{txt}}(0) = 1$ gives:

$$
\left.e^{\lambda_{\mathrm{tot}} s}\, r_{\mathrm{txt}}(s)\right|_{0}^{S}
= e^{\lambda_{\mathrm{tot}} S} r_{\mathrm{txt}}(S) - 1
= r_{\mathrm{txt}}^{\infty}(\rho)\!\left(e^{\lambda_{\mathrm{tot}} S} - 1\right)
$$

Multiplying through by $e^{-\lambda_{\mathrm{tot}} S}$ and pairing with exponential audio skill acquisition $a_{\mathrm{aud}}(S)$ yields the exact closed-form solution:

$$
\begin{aligned}
r_{\mathrm{txt}}^{\infty}(\rho) &= \frac{\gamma_r \rho + \gamma_f (1 - \rho) r_{\min}}{\gamma_f (1 - \rho) + \gamma_r \rho}, \qquad
r_{\mathrm{txt}}(S) = r_{\mathrm{txt}}^{\infty}(\rho) + \left(1 - r_{\mathrm{txt}}^{\infty}(\rho)\right) e^{-\lambda_{\mathrm{tot}} S}, \\
\mathrm{Acc}_{\mathrm{txt}}(\rho, S) &= \mathrm{Acc}_{\mathrm{base}}\, r_{\mathrm{txt}}(S), \qquad
\mathrm{Acc}_{\mathrm{aud}}(\rho, S) = \mathrm{Acc}_{\mathrm{ceil}}\left(1 - e^{-\gamma_a (1 - \rho) S}\right)
\end{aligned}
\tag{10-5}
$$

**Degenerate-limit & experimental checks**:

1. **Mixing temperature (`E10-01`).** Temperature 1 gives natural proportions. Infinite temperature gives uniform sampling. As temperature approaches zero in Eq. (10-2), only the $m$ largest tied domains retain mass, each with probability $1/m$. Entropy approaches $\ln m$, zero only for $m=1$. Budget $B$ gives $E_d=Bp_d/N_d=B\kappa_d/N_{\mathrm{tot}}$ passes. For sizes 2600B, 1800B, 400B, 50B and budget 4850B, temperatures 1, 2, 5 give dialect shares of 1.031%, 5.869%, 14.777%, or 1, 5.69, 14.33 passes. At 1000 the $L_1$ distance to uniform is 0.001364.
2. **Replay boundaries & concavity (`E10-02`)**: Define the recovery-to-forgetting ratio $\eta_r = \gamma_r / \gamma_f$. Dividing numerator and denominator of $r_{\mathrm{txt}}^{\infty}(\rho)$ in Eq. `(10-5)` by $\gamma_f$ rewrites it as $r_{\mathrm{txt}}^{\infty}(\rho) = r_{\min} + (1 - r_{\min})\frac{\eta_r \rho}{(1 - \rho) + \eta_r \rho}$, whose second derivative is $\frac{d^2 r_{\mathrm{txt}}^{\infty}}{d\rho^2} = (1 - r_{\min})\frac{-2\eta_r(\eta_r - 1)}{[1 + (\eta_r - 1)\rho]^3}$. Whenever recovery outpaces forgetting ($\eta_r > 1$; here $\eta_r = 0.0060 / 0.0024 = 2.5$), this curvature is strictly negative: $r_{\mathrm{txt}}^{\infty}(\rho)$ is strictly concave, rising sharply at small $\rho$ and flattening past $\rho \approx 0.50$ to form the Pareto knee. At $\rho = 1$, text holds `0.7800` with `0.0` audio; at $\rho = 0$, audio hits `0.8529` while text drops to `0.3435` (`0.4365` voice tax); at $\rho = 0.50$, text holds `0.6449` and audio reaches `0.7820`, with harmonic mean peaking at $\rho^* = 0.55$ (`0.7086`), matching Moshi (`50%`) and MiMo-Audio (`52%`).
3. **Five-defense head-to-head probe (`E10-03`)**: On an 8D bimodal interference linear probe (text baseline `1.0000`), naive full tuning reaches `0.7937` audio accuracy while text drops to `0.6750`. Adding `50%` text replay recovers text to `0.8438`; SALMONN 12-step activation tuning lifts it to `0.7688`; MoLoRA achieves exact `0.0` text KL drift (`1.0000` text, `0.7375` audio); self-generated KL context distillation achieves both `1.0000` text and top `0.8438` audio accuracy (cross-modal KL `0.0774`).

**Cross-Chapter Figure Link (Chapter 9 Figure 55)**: Both curves are housed in **[Chapter 9 §9.5.3 Figure 55](09_data-engineering-and-multimodal-pretraining.md#sec-9-5-3)**. Its left panel illustrates how $T_{\mathrm{mix}}$ widens rare domains while warning against excessive repetition, and its right panel overlays text accuracy, audio accuracy, and harmonic mean against $\rho_{\mathrm{txt}}$, pinpointing the `0.45–0.55` Pareto knee.

> **Failure boundary.** Fix replay at 5% and use the initial conditions and rates of `E10-02`. Equation (10-5) predicts a text accuracy loss of 9.65 percentage points after 100 steps and 39.20 after 1,000. Replay below 10% alone cannot predict a loss above 15 points. Likewise, epoch counts measure exposure. Test memorization separately by comparing training and held-out examples.

---

<a name="sec-10-2"></a>

## 10.2 SFT Quality Gating, Synthetic Spoken Dialogue & Leak-Free Packing

<a name="sec-10-2-1"></a>

### 10.2.1 Wild-Audio Curation Handoff (→ Chapter 9) & SFT Quality Gating

Complete six-stage wild-audio curation (`Emilia-Pipe`, `Emilia2`, `YODAS v3`, `DuplexChat`), acoustic MinHash deduplication, decontamination, and four-layer commercial licensing gates are covered in full in **[Chapter 9 §9.2–§9.4 (including Figure 54)](09_data-engineering-and-multimodal-pretraining.md)**. Before Stage 4 multimodal SFT or voice fine-tuning, teams still audit every curated shard's yield-versus-precision budget quantitatively.

Let $\mathcal{S}_k \subseteq \mathcal{S}_{k-1}$ denote clips surviving stage $k \in \{1,\dots,6\}$ (matching **Emilia-Pipe** `arXiv:2407.05361`), $d_i$ clip duration, and $c_i \in \{0, 1\}$ true clean-usability ground truth. Duration yield $\eta_k$, precision $\mathrm{Prec}_k$, and residual contamination $\mathrm{Contam}_k$ obey:

$$
\eta_k = \frac{\sum_{i \in \mathcal{S}_k} d_i}{\sum_{i \in \mathcal{S}_0} d_i}, \qquad
\mathrm{Prec}_k = \frac{1}{|\mathcal{S}_k|}\sum_{i \in \mathcal{S}_k} c_i, \qquad
\mathrm{Contam}_k = 1 - \mathrm{Prec}_k
\tag{10-6}
$$

`E10-04` and `E10-05` use 4,000 simulated quality records to interpret [Figure 54 in Chapter 9](09_data-engineering-and-multimodal-pretraining.md#sec-9-3-2). Contamination by clip count falls from 49.20% to 1.43%. Retained duration is 36.24% of the original. Mean DNSMOS reaches 3.598 and mean WER reaches 9.54% on the retained clips. When raising the DNSMOS cutoff from 3.0 to 3.5, weigh purity against lost hours. Before adopting a cutoff, listen to rejected clips to check for excessive removal of dialects or quiet voices.

<a name="sec-10-2-2"></a>

### 10.2.2 Synthetic Spoken Dialogue Engines & Multi-Stream Cross-Entropy Masking

Real-world archives rarely contain large-scale assistant spoken QA, natural mid-turn barge-in recovery, or structured acoustic chain-of-thought. Modern SFT and alignment pipelines therefore rely on a **four-stage synthetic speech data engine**:

1. **Spoken Rewriting (De-Markdowning)**: Raw LLM chats contain tables, bullet lists, code blocks, URLs, and long written clauses that sound robotic when read aloud. An LLM rewriter converts them into spoken scripts—expanding numbers and abbreviations, splitting clauses, and injecting conversational fillers and backchannels ("uh-huh", "got it", "hold on")—exemplified by **VoiceAssistant-400K** (Mini-Omni, `arXiv:2408.16725`) and **InstructS2S-200K** (LLaMA-Omni, `arXiv:2409.06666`).
2. **Multi-Speaker Expressive Rendering & Vocoder-Free Shortcuts**: User turns render via diverse zero-shot cloned voices (varying gender, age, accent, rate), while assistant turns lock to a target persona voice. Moshi recorded `170 h` of scripted speech to train its own TTS before synthesizing `>20k h` of dialogues; Step-Audio used generative engines for dialects and emotion. At trillion-token pre-training scale, **GLM-4-Voice** (`arXiv:2412.02612`) pioneered a **token-only shortcut**: a lightweight text-to-token model synthesizes discrete speech streams directly from web text, bypassing expensive neural vocoding completely.
3. **Dual-Track Full-Duplex Acoustic Mixing**: Aligns user channel $U(t)$ and assistant channel $A(t)$ on a shared clock—truncating assistant output at interruption time $t_{\mathrm{int}}$, overlapping early user speech, inserting recovery turns, injecting non-interrupting backchannels during continuous speech, and convolving room impulse responses (RIRs) plus background babble at random SNRs.
4. **Acoustic CoT & Preference-Pair Synthesis**: Examples include **Audio-Reasoner**'s (`arXiv:2503.02318`) `1.2M` structured `CoTA` traces, **Tango 2**'s (`arXiv:2404.09956`) `Audio-alpaca`, **INTP**'s (`arXiv:2505.04113`) tongue-twister and code-switching hard pairs, and **Step-Audio-EditX**'s (`arXiv:2511.03601`) large-margin emotion-edit pairs.

When multi-stream, multi-codebook data enters autoregressive training, **loss masking and codebook weighting** determine convergence. Using Moshi's dual-stream codebooks and MiMo-Audio's stage switch, let $W_t$ be step-$t$ text, $\tilde{V}_{t,q}$ ($q\in\{1,\dots,Q\}$) delayed assistant codebooks, and user mic tokens $U_t$ masked strictly to zero loss:

$$
\begin{aligned}
\mathcal{L}_{\mathrm{ms}}(\theta)
&= -\frac{1}{Z_w}\sum_{t=1}^{T}\Biggl[
\alpha_{\mathrm{txt}}\, m_t^{\mathrm{txt}}\ln \pi_\theta\!\left(W_t \mid \mathcal{H}_{<t}\right) \\
&\qquad + \mathbb{I}_{\mathrm{aud}}\Biggl(
\alpha_{\mathrm{sem}}\ln \pi_\theta\!\left(\tilde{V}_{t,1}\mid \mathcal{H}_{<t}, W_t\right) \\
&\qquad\qquad + \sum_{q=2}^{Q}\alpha_{\mathrm{aco}}\ln \pi_\theta\!\left(\tilde{V}_{t,q}\mid \mathcal{H}_{<t}, W_t, \tilde{V}_{t,<q}\right)
\Biggr)
\Biggr], \\
Z_w &= \sum_{t=1}^{T}\alpha_{\mathrm{txt}}\, m_t^{\mathrm{txt}} + \mathbb{I}_{\mathrm{aud}}\, T\!\left(\alpha_{\mathrm{sem}} + (Q - 1)\alpha_{\mathrm{aco}}\right)
\end{aligned}
\tag{10-7}
$$

Equation `(10-7)` looks dense at first glance, yet unpacking it into a **4-step minimal toy table** makes every mask transparent. Set $T = 4$ (2 content words and 2 silence `<PAD>` steps), $Q = 3$ codebooks, $\alpha_{\mathrm{txt}} = 1$, $\alpha_{\mathrm{sem}} = 10$, $\alpha_{\mathrm{aco}} = 1$, and $\mathbb{I}_{\mathrm{aud}} = 1$:

| Step $t$ | User Mic $U_t$ (Mask) | Assistant Text $W_t$ ($m_t^{\mathrm{txt}}$) | Semantic $\tilde{V}_{t,1}$ ($\alpha_{\mathrm{sem}}$) | Acoustic Residuals $\tilde{V}_{t,2..3}$ ($\alpha_{\mathrm{aco}}$) |
|---|---|---|---|---|
| `t = 1` | Mic audio (**`0` ignored**) | `"Hello"` (**`1.0`**) | Semantic token (**`10.0`**) | 2 residual layers (**`1.0`** each) |
| `t = 2` | Mic audio (**`0` ignored**) | `<PAD>` (**`0.5` down-weighted**) | Semantic token (**`10.0`**) | 2 residual layers (**`1.0`** each) |
| `t = 3` | Mic audio (**`0` ignored**) | `"Please"` (**`1.0`**) | Semantic token (**`10.0`**) | 2 residual layers (**`1.0`** each) |
| `t = 4` | Mic audio (**`0` ignored**) | `<PAD>` (**`0.5` down-weighted**) | Semantic token (**`10.0`**) | 2 residual layers (**`1.0`** each) |

Hand-summing the joint normalizer gives $Z_w = (1.0 + 0.5 + 1.0 + 0.5) + 4 \times (10 + 2 \times 1) = 3.0 + 48.0 = 51.0$. Inside every audio step, the first semantic codebook commands $10 / 12 = 83.33\%$ of the audio weight, preventing high-frequency acoustic residuals from drowning out spoken content.

Equation `(10-7)` encodes three battle-tested recipes, with joint normalizer $Z_w$ summing active text and audio weights (while per-branch diagnostics normalize text by $\sum_t m_t^{\mathrm{txt}}$ and audio by $T(\alpha_{\mathrm{sem}} + (Q-1)\alpha_{\mathrm{aco}})$). First, because silence and inter-word `PAD` frames dominate conversational timelines, Moshi halves text-pad loss weight $m_t^{\mathrm{txt}}$ to `0.5` (`1.0` on content words) to avoid diluting semantic gradients.

Second, the first semantic codebook ($q=1$) governs lexical coherence and receives a much larger weight $\alpha_{\mathrm{sem}}$ than residual acoustic layers $\alpha_{\mathrm{aco}}$ (up to $100\times$ higher in early Moshi recipes). Third, MiMo-Audio sets $\mathbb{I}_{\mathrm{aud}} = 0$ during Stage 1 comprehension warmup with differential learning rates before flipping to `1` in Stage 2.

Experiment `E10-06` verifies 8-codebook multi-stream loss: Stage 1 audio loss equals exact `0.0` (weighted text loss `3.7085`). Enabling Stage 2 with $\alpha_{\mathrm{txt}}=1,\ \alpha_{\mathrm{sem}}=10,\ \alpha_{\mathrm{aco}}=1$ directs `58.82%` ($10/17$) of audio gradient weight onto the semantic codebook, pulling weighted audio loss from `4.50774` (uniform) down to `3.72934` and yielding a joint Eq. `(10-7)` total loss of **`3.72846`**.

![Figure 166: Multi-stream SFT loss-weight matrix (Eq. 10-7) and five anti-forgetting defenses against the voice tax](../figures_en/fig166_concept_multistream_sft_mask_antiforget.png)

Figure 166 brings this section together with §10.1.2 on one reference canvas. Panel `(a)` maps Eq. `(10-7)`'s 5-stream loss mask—zeroing user mic steps, halving assistant `<PAD>` weight, elevating semantic codebooks, and toggling the Stage 1/2 audio gate $\mathbb{I}_{\mathrm{aud}}$—while panel `(b)` summarizes the five §10.1.2 anti-forgetting defenses (`MoLoRA`, `50%` text replay, `Thinker–Talker` isolation, `DeSTA` self-distillation, and `SALMONN` activation tuning).

<a name="sec-10-2-3"></a>

### 10.2.3 Distributed Streaming Loaders, Dynamic Bucketing & FlashAttention `varlen` Packing

Sequential `.tar` streaming (`WebDataset` and `Lhotse` Shar, Żelasko et al., `arXiv:2110.12561`), duration-aware bucketing (`DynamicCutSampler`), and leak-free block-diagonal packing (`FlashAttention varlen` with `cu_seqlens`) are detailed in full in **[Chapter 9 §9.3.3 (including Figure 148)](09_data-engineering-and-multimodal-pretraining.md#sec-9-3-3)**. Rather than repeating storage and I/O mechanics, we directly quantify Stage-4 SFT padding waste and quadratic self-attention overhead.

Let clip $i$'s token length at frame rate $f_r$ be $L_i = \lceil d_i f_r \rceil$. Padding a fixed batch of size $B$ to $L_{\max} = \max_i L_i$ yields exact **padding waste** and **quadratic self-attention compute overhead**:

$$
W_{\mathrm{pad}} = 1 - \frac{\sum_{i=1}^{B} L_i}{B \cdot L_{\max}}, \qquad
\mathrm{Speedup}_{\mathrm{attn}} = \frac{\sum_{b} B_b L_{\max, b}^{2}}{\sum_{i} L_i^{2}}
\tag{10-8}
$$

Equation `(10-8)` exposes quadratic amplification cleanly on a 4-clip hand example: suppose one batch holds token lengths `[10, 12, 15, 100]` (`137` real tokens). Naive zero-padding inflates the tensor to $4 \times 100 = 400$ tokens—a **`65.75%`** padding waste.

Self-attention FLOPs explode even faster, jumping from real block-diagonal work $10^2 + 12^2 + 15^2 + 100^2 = 10{,}469$ to $4 \times 100^2 = 40{,}000$, wasting **`3.82×`** compute! Packing with FlashAttention `varlen` and block-diagonal `cu_seqlens` masks (visualized in [Chapter 9 §9.3.3 Figure 148](09_data-engineering-and-multimodal-pretraining.md)) reclaims all wasted FLOPs with zero leakage.

`E10-07` draws 512 log-normal durations, clips them to 1–45 s, and converts them to lengths at 12.5 Hz. Each sequence fits in a 2048-token container. For longer inputs, define a splitting rule and compare identical useful tokens. The factors below are attention operation ratios from Eq. (10-8). Memory access and scheduling also affect elapsed time.

- **Fixed-16 random padded batches**: **`68.49%`** padding waste (only `31.51%` active tokens).
- **Eight duration buckets.** Simulating a 120 s batch budget gives 20.21% padding waste. Fixed batches require 3.87 times as many attention operations.
- **Simulated FlashAttention `varlen` packing.** The 2048-token containers have 0.90% spare capacity and 99.10% utilization. Fixed batches require 6.53 times as many attention operations. For up to four examples in the first container, a direct check of the block-diagonal causal mask gives total cross-example attention of 0.0.

> **Section Failure Boundary**: Packing concatenated audio dialogues without passing block-diagonal `cu_seqlens` masks and resetting positional indices causes cross-sample attention leakage—bleeding speaker timbre and background noise from an unrelated preceding recording into the current reply.

---

<a name="sec-10-3"></a>

## 10.3 One Master Audio-RL Equation, Six Architectural Knobs & Offline Preference Families

> **Zero-Prerequisite RL Three-Question Micro-Bridge (aligned with [Chapter 0 §0.2.6](00_math-foundations.md#sec-0-2-6))**
>
> Before unpacking the master equation and six knobs, anchor three intuitions behind every policy-gradient formula in this chapter:
>
> 1. **Why does the probability ratio $\rho_{j,t} = \pi_\theta / \pi_{\mathrm{old}}$ appear? (Off-policy importance sampling)**: Picture $\pi_{\mathrm{old}}$ as yesterday's recorded batch of speech practice rollouts. Today's updated policy $\pi_\theta$ does not need to re-run costly vocoder/ASR sampling on every step; multiplying by $\rho_{j,t}$ unbiasedly re-estimates the new policy gradient from those old samples.
> 2. **Why `clip` $\rho_{j,t}$ inside $[1-\varepsilon_{\mathrm{clip}}, 1+\varepsilon_{\mathrm{clip}}]$? (Proximal trust-region guardrail)**: When a low-probability speech trajectory gets a high reward by chance, $\rho_{j,t}$ can spike tenfold and shove the policy into gibberish collapse. Clipping flattens the slope to zero once the ratio exits the band, locking down single-step movement.
> 3. **Why does group advantage $\hat{A}_j = (R_j - \mu_R)/(\sigma_R + \varepsilon)$ drop the bulky Critic network? (GRPO `ddof=0` & zero-variance stall)**: Sampling $G$ parallel rollouts per prompt lets them serve as each other's baseline. This book strictly uses **population std** $\sigma_R = \sqrt{\frac{1}{G}\sum_{j=1}^G (R_j - \mu_R)^2}$ (NumPy `ddof=0`, not sample std `ddof=1`); when all $G$ replies tie ($\sigma_R = 0$), $R_j - \mu_R \equiv 0 \Rightarrow \hat{A}_j \equiv 0$, zeroing the group gradient.

Even after Stages 1–4 supervised training, autoregressive speech and audio generators suffer **exposure bias**. Picture a `25 Hz` TTS stream: during teacher-forced training, the model always receives ground-truth prior codebooks; at inference, one slightly off-pitch token at frame 12 forces frames 13–20 to condition on a noisy prefix, snowballing into skipped words, repetition loops, hard-word collapse, or robotic monotone prosody.

Chapter 6 §6.5 and Chapter 8 §8.1 defined four verifiable perceptual axes (intelligibility, speaker similarity, naturalness, and paralinguistic affect). Readers opening audio post-training papers often confront over a dozen acronyms—DPO, SimPO, KTO, GRPO, GSPO, DiffRO, DAPO, Flow-GRPO, DuplexPO, and MGRD—and mistake them for a dozen unrelated mathematical frameworks.

The opposite is true. **Before memorizing a single acronym, you only need one unified Master Audio-RL Equation.** Recall plain REINFORCE: sample reply $y$ for audio prompt $x$; if its relative advantage $A(x, y) > 0$, push its log-probability up along $+\nabla_\theta \ln \pi_\theta(y \mid x)$; if $A(x, y) < 0$, push it down; then subtract a KL anchor against frozen reference policy $\pi_{\mathrm{ref}}$ to prevent forgetting.

Writing that intuition with six tunable knobs produces the **unified audio policy-update skeleton** (unnumbered; every algorithm in this chapter specializes one or two knobs):

$$
\nabla_\theta \mathcal{J}_{\mathrm{master}}(\theta)
= \mathbb{E}_{x,\, y \sim \pi_{\mathrm{samp}}}\!\left[
\sum_{t \in \mathcal{M}(y)}
\underbrace{w_{j,t}(\theta)}_{\text{Knob 3: Trust-region ratio/gate}}
\cdot
\underbrace{A_j(x, y)}_{\text{Knob 2: Credit and reward source}}
\cdot
\underbrace{\nabla_\theta \ln \pi_\theta\!\left(y_{j,t} \mid x, y_{j,<t}\right)}_{\text{Knob 4/6: Mask granularity and diff. path}}
\right]
- \underbrace{\beta_{\mathrm{KL}}\, \nabla_\theta D_{\mathrm{KL}}\!\left(\pi_\theta \,\|\, \pi_{\mathrm{ref}}\right)}_{\text{Knob 5: Reference policy anchor}}
$$

Here $j$ indexes rollouts within a prompt group: $j=1$ for single-reply or paired-preference settings, whereas online group RL implicitly averages $\frac{1}{G}\sum_{j=1}^{G}$ over $\{y_j\}_{j=1}^{G}$ inside the outer expectation, with $y_{j,t}$ denoting step $t$ of trajectory $y_j$. Every audio alignment method in this chapter simply **turns one or two of these six architectural knobs** to cure a concrete audio failure mode:

| Architectural Knob | Audio Pain Point Solved | Knob Setting → Algorithm Family |
|---|---|---|
| **Knob 1: Sampling & Data Mode** ($\pi_{\mathrm{samp}}$) | No online verifier? Only offline pairs or unary thumbs-down logs? | Offline pairs → **DPO / SimPO**; unary feedback → **KTO**; online $G$ rollouts → **GRPO family** |
| **Knob 2: Credit & Reward Source** ($A_j$) | Critic VRAM too high? Bare WER/MCQ rules turn chat into an "answering machine"? | Group z-score (no Critic) → **GRPO**; drop `/std` → **Dr. GRPO**; acoustic grounding → **MGRD**; open chat → **Rubric Gen-RM** |
| **Knob 3: Trust-Region Granularity** ($w_{j,t}$) | Sparse MoE routing flips spike per-token ratios? Hard clip creates dead zones? | Sequence geometric mean → **GSPO**; clip-higher → **DAPO**; soft gate → **SAPO**; stop-grad clip weight → **CISPO** |
| **Knob 4: Time / Trajectory Mask** ($\mathcal{M}(y)$) | Full-duplex timing RL erodes QA IQ? All-tie groups waste zero-grad FLOPs? | Barge-in window mask → **DuplexPO**; online drop zero-var ties → **DAPO**; word-error mask → **FPO / TKTO** |
| **Knob 5: Reference Anchor** ($\beta_{\mathrm{KL}}$) | Long speech log-prob sums incentivize rushed delivery? Reference doubles VRAM? | Reference-free length normalization → **SimPO**; token non-negative anchor → **Schulman $k_3$ KL** |
| **Knob 6: Discrete / Continuous Bridge** | Vocoder waveform decoding too slow? Deterministic flow ODE lacks step density? | Skip vocoder + Gumbel-ST into frozen MTR → **DiffRO**; flow ODE → Gaussian SDE → **Flow-GRPO / DanceGRPO** |

Projecting these six knobs onto **sampling mode (offline vs. online)** versus **credit and gradient granularity (black-box advantages vs. acoustic-surgical / differentiable gradients)** yields our chapter-wide 2D mechanism map:

![Figure 123 2D mechanism map of audio reinforcement learning and preference optimization across sampling mode and credit-gradient granularity](../figures_en/fig123_concept_audio_rl_taxonomy.png)

> **Three-Step Figure Guide (Figure 123)**:
>
> 1. **Read the two axes first**: The horizontal axis sets **how data are sampled** (static offline preferences on the left; on-policy online group rollouts on the right). The vertical axis sets **gradient precision** (sequence/token black-box advantage at bottom; acoustic/temporal surgery or end-to-end differentiable backprop at top).
> 2. **Compare the two foundational bottom quadrants**: Bottom-left **DPO / SimPO / KTO** cancel the partition function in closed form without rollouts yet remain capped by static datasets (§10.3). Bottom-right **GRPO / GSPO** eliminate the Critic via group-relative advantages and smooth sparse-MoE routing spikes via sequence geometric mean $s_j = (\prod \rho_t)^{1/L}$ (§10.4.1–§10.4.2).
> 3. **Inspect the two audio-specialized top quadrants**: Top-left **DiffRO** (CosyVoice 3) uses Straight-Through Gumbel-Softmax to skip the vocoder and backpropagate frozen ASR/SER rewards straight into `25 Hz` discrete tokens (§10.4.3). Top-right **DuplexPO** (temporal key-window mask `m = 0/1/0`) and **MGRD** (rejecting text shortcut STT, passing acoustic-anchored ATT) pin credit directly to physical acoustic causality (§10.5).

With this 2D map and six knobs in hand, we start in the cleanest bottom-left quadrant—offline preference optimization—and turn each knob sequentially.

<a name="sec-10-3-1"></a>

### 10.3.1 DPO Implicit Rewards & the Audio Duration-Bias Trap

In 2024–2025, **Direct Preference Optimization (DPO, Rafailov et al., `arXiv:2305.18290`)** was used for offline audio preference alignment. Without training a separate reward model or running online rollouts, it converts paired preferences $(x, y_w, y_l)$ ($y_w \succ y_l$) into closed-form supervised updates, inspiring major audio adaptations:

- **SpeechAlign (`arXiv:2404.05600`)**: Pairs codec tokens from real speech ($y_w$) with model-generated tokens ($y_l$) for iterative preference optimization to narrow the gap between training and inference.
- **Tango 2 (`arXiv:2404.09956`)**: Applies **Diffusion-DPO** on synthetic `Audio-alpaca` pairs to fix missing sound events and inverted temporal order in text-to-audio diffusion.
- **Emo-DPO (`arXiv:2409.10157`)**: Contrasts target-emotion renditions against neutral or mismatched ones for fine-grained paralinguistic intensity control beyond discrete emotion labels.
- **INTP (`arXiv:2505.04113`) & FPO (`arXiv:2502.02950`)**: INTP targets out-of-distribution tongue twisters, repeats, and code-switching on CosyVoice 2, F5-TTS, and MaskGCT; FPO performs fine-grained segment/token preference optimization so one mispronounced word does not penalize an otherwise flawless utterance.
- **Qwen2.5/3-Omni Talker & ARDM-DPO (`arXiv:2509.18928`)**: Qwen-Omni relies on DPO for Talker stability and prosody; ARDM-DPO extends DPO to hybrid autoregressive-diffusion speech trajectories.
- **Expressive & Style-Controlled Spoken Alignment**: **OpenOmni** (Luo et al., `arXiv:2501.04561`) layers emotional speech preference tuning atop progressive multimodal alignment; **Step-Audio-AQAA** (Huang et al., `arXiv:2506.08967`) and **UltraVoice** (Tu et al., `arXiv:2510.22588`, MIT commercially clean) align expressive spoken dialogues across emotion, rate, volume, and accent.

**Two-Line KL-Rewrite Proof of the Gibbs Optimum**: Define partition function $Z(x) = \sum_y \pi_{\mathrm{ref}}(y\mid x)\exp\!\left(r(x,y)/\beta_{\mathrm{DPO}}\right)$ and Gibbs distribution $\pi^*(y\mid x) = \frac{1}{Z(x)}\pi_{\mathrm{ref}}(y\mid x)\exp\!\left(r(x,y)/\beta_{\mathrm{DPO}}\right)$. Factoring out $-\beta_{\mathrm{DPO}}$ rewrites the KL-regularized objective identically as $\mathbb{E}_{y\sim\pi}[r(x,y)] - \beta_{\mathrm{DPO}} D_{\mathrm{KL}}(\pi \| \pi_{\mathrm{ref}}) = -\beta_{\mathrm{DPO}}\,\mathbb{E}_{y\sim\pi}\!\left[\ln\frac{\pi(y\mid x)}{\pi^*(y\mid x)}\right] + \beta_{\mathrm{DPO}}\ln Z(x) = -\beta_{\mathrm{DPO}} D_{\mathrm{KL}}(\pi \| \pi^*) + \beta_{\mathrm{DPO}}\ln Z(x)$.

Since $Z(x)$ does not depend on $\pi$ and $D_{\mathrm{KL}}(\pi \| \pi^*) \ge 0$ vanishes if and only if $\pi = \pi^*$, the unique global maximizer is:

$$
\pi^*(y \mid x) = \frac{1}{Z(x)}\,\pi_{\mathrm{ref}}(y \mid x)\exp\!\left(\frac{r(x, y)}{\beta_{\mathrm{DPO}}}\right)
$$

Taking natural logs on both sides and rearranging exposes the implicit reward immediately:

$$
r(x, y) = \beta_{\mathrm{DPO}} \ln\frac{\pi^*(y \mid x)}{\pi_{\mathrm{ref}}(y \mid x)} + \beta_{\mathrm{DPO}} \ln Z(x)
$$

Subtracting $r(x, y_l)$ from $r(x, y_w)$ under the same prompt $x$ cancels the intractable normalizer $\beta_{\mathrm{DPO}} \ln Z(x)$ identically! Plugging the difference into the Bradley–Terry win probability $P(y_w \succ y_l \mid x) = \sigma(r(x, y_w) - r(x, y_l))$ compresses RL into binary cross-entropy (full variational proof in Appendix C §22.1).

**Minimal Preference-Pair Example**: Take TTS prompt $x$ with winner $y_w$ and loser $y_l$, log-probabilities $\ln\pi_\theta(y_w\mid x) = -8.0$, $\ln\pi_{\mathrm{ref}}(y_w\mid x) = -9.5$, $\ln\pi_\theta(y_l\mid x) = -11.0$, $\ln\pi_{\mathrm{ref}}(y_l\mid x) = -10.5$, and KL coefficient $\beta_{\mathrm{DPO}} = 0.25$.

Implicit rewards are $r_\theta(x, y_w) = 0.25(-8.0 + 9.5) = +0.375$ and $r_\theta(x, y_l) = 0.25(-11.0 + 10.5) = -0.125$, giving margin $\Delta_{\mathrm{DPO}} = +0.50$. The negative log-sigmoid loss and gradient weight evaluate directly to:

$$
\mathcal{L}_{\mathrm{DPO}} = -\ln\sigma(0.50) = \ln\!\left(1 + e^{-0.50}\right) \approx 0.474077, \qquad
\frac{\partial \mathcal{L}_{\mathrm{DPO}}}{\partial \ln\pi_\theta(y_w\mid x)} = -0.25\,\sigma(-0.50) \approx -0.094385
$$

**DPO Objective & Degenerate Limits**: Substituting the implicit reward difference into negative log win probability gives the DPO objective:

$$
\begin{aligned}
\Delta_{\mathrm{DPO}}(\theta; x, y_w, y_l)
&= \beta_{\mathrm{DPO}} \ln\frac{\pi_\theta(y_w \mid x)}{\pi_{\mathrm{ref}}(y_w \mid x)}
 - \beta_{\mathrm{DPO}} \ln\frac{\pi_\theta(y_l \mid x)}{\pi_{\mathrm{ref}}(y_l \mid x)}, \\
\mathcal{L}_{\mathrm{DPO}}(\theta)
&= -\mathbb{E}_{(x, y_w, y_l)\sim\mathcal{D}}\!\left[\ln \sigma\!\left(\Delta_{\mathrm{DPO}}(\theta; x, y_w, y_l)\right)\right]
\end{aligned}
\tag{10-9}
$$

Because $-\ln\sigma(u) = \ln(1 + e^{-u})$, differentiating directly gives $\frac{d}{du}\big(-\ln\sigma(u)\big) = \frac{-e^{-u}}{1 + e^{-u}} = -\frac{1}{1 + e^u} = -\sigma(-u) = -(1 - \sigma(u))$. Applying the chain rule to each log-probability yields clean adaptive gradient weights:

$$
\frac{\partial \mathcal{L}_{\mathrm{DPO}}}{\partial \ln\pi_\theta(y_w \mid x)} = -\beta_{\mathrm{DPO}}\,\sigma(-\Delta_{\mathrm{DPO}}), \qquad
\frac{\partial \mathcal{L}_{\mathrm{DPO}}}{\partial \ln\pi_\theta(y_l \mid x)} = +\beta_{\mathrm{DPO}}\,\sigma(-\Delta_{\mathrm{DPO}})
\tag{10-10}
$$

When rankings are inverted ($\Delta_{\mathrm{DPO}} < 0$), $\sigma(-\Delta_{\mathrm{DPO}}) \to 1$ pushes hard to boost $y_w$ and suppress $y_l$; once separated cleanly, weights decay exponentially. In `E10-08`, analytical gradients match central finite differences within `7.18e-11`.

Guard also against **likelihood displacement**: because Eq. `(10-9)` depends solely on the difference $\ln\pi_\theta(y_w\mid x) - \ln\pi_\theta(y_l\mid x)$, minimizing $\mathcal{L}_{\mathrm{DPO}}$ can push **both** winner and loser log-probabilities downward as long as $y_l$ falls faster, eroding TTS fidelity or inducing mispronunciations. Adding a lightweight winner NLL anchor $-\lambda_{\mathrm{NLL}}\frac{1}{|y_w|}\ln\pi_\theta(y_w\mid x)$ to $\mathcal{L}_{\mathrm{DPO}}$ pins winner likelihood from collapsing.

**Degenerate-limit & audio-specific trap checks**:

1. **Initialization limit**: At step 0 ($\pi_\theta \equiv \pi_{\mathrm{ref}}$), $\Delta_{\mathrm{DPO}} = 0$, loss equals exact $\ln 2 \approx 0.693147$ (`0.0` error in `E10-08`), and gradient weight equals `0.5`.
2. **Audio Duration Scale Bias**: At `12.5–25 Hz`, an expressive, naturally paused winner $y_w$ often runs twice as long as a rushed loser $y_l$. Because per-token log-probabilities are negative, unnormalized sequence sums trigger **length inversion and amplified reference drift** (`E10-08`, $\beta_{\mathrm{DPO}} = 0.1$):

| Candidate Speech (`E10-08` Pair) | Token Length | Mean Log-Prob $\overline{\ln\pi_\theta}$ | Unnormalized Sum | Ref Mean $\overline{\ln\pi_{\mathrm{ref}}}$ | Per-Token Drift × Length |
|---|---:|---:|---:|---:|---:|
| **Expressive Winner $y_w$ (natural pauses)** | **`160` tokens** | **`-1.10`** (`+0.25` better) | **`-176.0`** (`68` lower!) | `-1.02` | `(-0.08) × 160 = -12.8` |
| **Rushed Loser $y_l$ (clipped pacing)** | `80` tokens | `-1.35` | `-108.0` | `-1.42` | `(+0.07) × 80 = +5.6` |

Audio duration scale bias operates along **two distinct pathways**. Pathway 1 is **raw unnormalized sum inversion**: because per-token log-probabilities are negative, doubling length turns a `+0.25/tok` better winner into a `68-nat` lower total (`-176.0` vs. `-108.0`).

Pathway 2 is **length-amplified reference drift**: even relative to $\pi_{\mathrm{ref}}$, tiny per-token shifts scale linearly with length (`-0.08 × 160 = -12.8` vs. `+0.07 × 80 = +5.6`), giving $\Delta_{\mathrm{DPO}} = 0.1(-12.8 - 5.6) = -1.84$. Minimizing $\mathcal{L}_{\mathrm{DPO}}$ on this pair still pushes the longer winner up relative to the loser; however, whenever noisy labels or speed correlations mark shorter clips as winners, unnormalized sums amplify short-utterance updates, so claiming rushed delivery requires matched-content duration and pause measurements.

<a name="sec-10-3-2"></a>

### 10.3.2 SimPO Length Normalization, Unpaired KTO & Terminology Disambiguation

Turning **Knob 5** to cure duration inversion while eliminating $\pi_{\mathrm{ref}}$ VRAM overhead, **Simple Preference Optimization (SimPO, Meng et al., `arXiv:2405.14734`)** uses **length-normalized average log-likelihood** as its implicit reward alongside an explicit target margin $\gamma > 0$:

$$
\mathcal{L}_{\mathrm{SimPO}}(\theta)
= -\mathbb{E}_{(x, y_w, y_l)\sim\mathcal{D}}\!\left[
\ln\sigma\!\left(
\frac{\beta_{\mathrm{SimPO}}}{|y_w|}\ln\pi_\theta(y_w \mid x)
- \frac{\beta_{\mathrm{SimPO}}}{|y_l|}\ln\pi_\theta(y_l \mid x)
- \gamma
\right)
\right]
\tag{10-11}
$$

Writing $\Delta_{\mathrm{SimPO}} = \frac{\beta_{\mathrm{SimPO}}}{|y_w|}\ln\pi_\theta(y_w\mid x) - \frac{\beta_{\mathrm{SimPO}}}{|y_l|}\ln\pi_\theta(y_l\mid x) - \gamma$ and applying $\frac{d}{du}(-\ln\sigma(u)) = -\sigma(-u)$ gives analytical gradients $\frac{\partial\mathcal{L}_{\mathrm{SimPO}}}{\partial\ln\pi_\theta(y_w\mid x)} = -\frac{\beta_{\mathrm{SimPO}}}{|y_w|}\sigma(-\Delta_{\mathrm{SimPO}})$ and $\frac{\partial\mathcal{L}_{\mathrm{SimPO}}}{\partial\ln\pi_\theta(y_l\mid x)} = +\frac{\beta_{\mathrm{SimPO}}}{|y_l|}\sigma(-\Delta_{\mathrm{SimPO}})$, balancing per-token gradient scale across unequal durations. Why is $\gamma > 0$ mandatory? Without $\pi_{\mathrm{ref}}$ to anchor the margin, setting $\gamma = 0$ already produces $\Delta_{\mathrm{SimPO}} > 0$ whenever the winner edges ahead by a razor-thin `0.01/tok`, prematurely decaying gradients; $\gamma > 0$ enforces a minimum per-token separation $\gamma / \beta_{\mathrm{SimPO}}$ robust to sampling noise.

In experiment `E10-09`, on the same 2:1 duration pair (`160` vs. `80` tokens, $\beta_{\mathrm{SimPO}}=2.0,\ \gamma=0.3$), SimPO yields normalized rewards `-2.20` vs. `-2.70` and a clean positive margin `+0.20` (loss `0.598139`). Doubling both durations and total log-likelihoods produces exact **`0.0`** loss change, proving strict scale invariance.

> **SimPO and the translation paper.** SimPO (`arXiv:2405.14734`) optimizes preferences without a reference model. Tan et al. called their simultaneous translation method [SimPOTrans](https://arxiv.org/abs/2610.35042v1) in version 1 and **SimEvolve** in [version 2](https://arxiv.org/abs/2610.35042v2). It adapts an offline translation model in two reinforcement learning stages (§5.3.4).

A second industrial hurdle is **missing preference pairs**. Live voice-support and TTS telemetry provide abundant unary thumbs-up/down labels (mispronounced clips or high-satisfaction recordings) without matched winner-loser pairs for the identical utterance.

**Kahneman–Tversky Optimization (KTO, Ethayarajh et al., `arXiv:2402.01306`)** applies prospect-theoretic **loss aversion**—humans resent one harsh audio glitch far more than they celebrate one routine good utterance—directly to unpaired binary labels $(x, y, s \in \{+1, -1\})$.

With log-ratio $r_{\mathrm{KL}} = \ln\frac{\pi_\theta(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}$, stop-gradient batch KL baseline $z_0 = \max\!\left(0, \operatorname{sg}\!\left(\mathbb{E}[r_{\mathrm{KL}}]\right)\right)$, and asymmetric weights $\lambda_U > \lambda_D$ (typically $\lambda_D = 1.0,\ \lambda_U = 1.33$):

$$
\mathcal{L}_{\mathrm{KTO}}(\theta)
= \mathbb{E}_{(x, y, s)}\!\left[
\mathbb{I}[s=+1]\,\lambda_D\!\left(1 - \sigma\!\left(\beta_{\mathrm{KTO}}(r_{\mathrm{KL}} - z_0)\right)\right)
+ \mathbb{I}[s=-1]\,\lambda_U\!\left(1 - \sigma\!\left(\beta_{\mathrm{KTO}}(z_0 - r_{\mathrm{KL}})\right)\right)
\right]
\tag{10-12}
$$

Letting $u_i = \beta_{\mathrm{KTO}} s_i (r_{\mathrm{KL}} - z_0)$ and $\lambda_i \in \{\lambda_D, \lambda_U\}$ with $z_0$ held stop-gradient, differentiating gives $\frac{\partial\mathcal{L}_{\mathrm{KTO}}}{\partial\ln\pi_\theta(y_i\mid x_i)} = -\lambda_i \beta_{\mathrm{KTO}} s_i\,\sigma(u_i)\bigl(1 - \sigma(u_i)\bigr)$. Unlike DPO's $-\ln\sigma(u)$, whose weight stays near `1` on mislabeled outliers, KTO's bounded sigmoid derivative obeys $\sigma(u_i)(1 - \sigma(u_i)) \le 0.25$ and vanishes as $|u_i| \to \infty$, dampening noisy telemetry labels. Stopping gradients through $z_0$ is equally essential—otherwise the optimizer could cheat on negative clips simply by inflating the batch KL baseline $z_0$. Finally, KTO carries a strict class-imbalance failure boundary: effective class weight must satisfy $\frac{\lambda_D n_D}{\lambda_U n_U} \in [1,\, 4/3]$, or skewed production logs overwhelm the update and trigger collapse.

Feel loss aversion via a **2-sample KTO hand calculation**: set $\beta_{\mathrm{KTO}} = 0.2$, $z_0 = 0.25$, $\lambda_D = 1.0$, and $\lambda_U = 1.33$ on one thumbs-up clip ($s=+1, r_{\mathrm{KL}}=+1.0$) and one thumbs-down glitchy clip ($s=-1, r_{\mathrm{KL}}=-1.0$):

- **Positive loss**: $1.0 \times \bigl(1 - \sigma(0.2 \times (1.0 - 0.25))\bigr) = 1 - \sigma(0.15) = \mathbf{0.4626}$;
- **Negative loss**: $1.33 \times \bigl(1 - \sigma(0.2 \times (0.25 - (-1.0)))\bigr) = 1.33 \times (1 - \sigma(0.25)) = 1.33 \times 0.4378 = \mathbf{0.5823}$. The coefficient 1.33 increases this term’s gradient magnitude by 33%. The resulting error rate also depends on the other examples and shared parameters.

In speech synthesis, **TKTO** (`arXiv:2510.05799`) estimates token weights from unpaired preference data for targeted KTO updates. The authors report a `54%` relative reduction in character error rate in their Japanese pronunciation experiment. Related extensions address rater noise and multi-objective balance: **UNO** (`arXiv:2406.00654`, uncertainty-aware), **RIO** (`arXiv:2407.02243`, inverse Bayesian consistency), and **MPO** (`arXiv:2509.00685`, multi-dimensional preference optimization).

Earlier milestones—**MusicRL** (`arXiv:2402.04229`, `300k` music preference RLHF) and **Seed-TTS** (`arXiv:2406.02430`, RL plus self-distillation)—likewise proved perceptual alignment's leverage. Experiment `E10-10` verifies KTO loss (`0.583765`) and analytical gradients across 6 imbalanced unpaired clips to `3.70e-11` finite-difference accuracy.

![Figure 157: DPO duration-scale sign-flip trap vs. length-invariant SimPO margin and unpaired KTO loss-aversion curves](../figures_en/fig157_ch10_dpo_duration_bias_simpo_kto.png)

Figure 157 contrasts both offline preference families directly. In panel `(a)`, raw DPO enters the sign-flip danger zone past length ratio `1.227×` (dropping to `-1.84` in `E10-08` at `2.0×`), whereas length-normalized SimPO holds an invariant `+0.20` margin; in panel `(b)`, unpaired KTO with $\lambda_U = 1.33$ exhibits bounded loss-aversion weighting (`0.4626` positive vs. `0.5823` negative).

Offline preference optimization is clean and stable, yet capped by static datasets—the policy cannot explore better reasoning chains or prosodic pacing online. Next, we cross into the right and upper quadrants of Figure 123: online verifiable RL and differentiable token optimization (§10.4).

---

<a name="sec-10-4"></a>

## 10.4 Online Verifiable RL & Differentiable Token Optimization: GRPO, GSPO & DiffRO

Offline DPO overfits static datasets quickly, whereas audio tasks—acoustic QA, event timestamping, simultaneous translation, and multi-axis prosody—naturally supply cheap, objective **programmatic verifiers** and **frozen perceptual evaluators**. Across 2025–2026, this fueled three landmark online and differentiable audio RL lines: **GRPO**, **GSPO**, and **DiffRO**.

> **Interactive Lab Fast-Track**: While reading this section, open zero-install **[Lab 5 (GRPO/GSPO, DiffRO & DuplexPO Alignment Lab)](../assets/readme/lab/lab05_grpo_diffro_alignment.html?lang=en)** in your browser—drag group size $G$, prompt pass rate $p$, sparse-MoE routing-flip rate, and Gumbel temperature $T_g$ to observe zero-variance collapse, GSPO ratio compression, and DiffRO bias–variance trade-offs live.

<a name="sec-10-4-1"></a>

### 10.4.1 GRPO Group Advantages, Zero-Variance Collapse & Reward Hacking

Standard PPO maintains a value Critic equal in size to the policy, adding `40%–50%` VRAM and tuning overhead on 7B–32B omni backbones. **Group Relative Policy Optimization (GRPO, Shao et al., `arXiv:2402.03300`)** turns **Knobs 1 and 2** of the Master Equation: for each audio prompt $x$, $\pi_{\mathrm{old}}$ samples $G$ candidate replies $\{y_1, \dots, y_G\}$, computing relative advantages directly from group mean and standard deviation without any Critic.

In Reinforcement Learning with Verifiable Rewards (RLVR) for audio, each rollout's composite scalar reward combines **verifiable accuracy**, **structural formatting**, and **anti-cheating penalties**:

$$
\begin{aligned}
R(x, y_j) &= \lambda_{\mathrm{acc}}\, R_{\mathrm{acc}}(x, y_j) + \lambda_{\mathrm{fmt}}\, R_{\mathrm{fmt}}(y_j) - \lambda_{\mathrm{pen}}\, R_{\mathrm{pen}}(y_j), \\
R_{\mathrm{ASR}} &= \max\!\left(0,\, 1 - \mathrm{WER}(y_j, y^*)\right), \qquad
\mathrm{tIoU}\!\left([t_s, t_e], [t_s^*, t_e^*]\right) = \frac{\max\!\left(0,\, \min(t_e, t_e^*) - \max(t_s, t_s^*)\right)}{\max(t_e, t_e^*) - \min(t_s, t_s^*)}
\end{aligned}
\tag{10-13}
$$

Hand the same listening exam simultaneously to $G$ students of identical skill ($G$ independent policy rollouts). After objective grading, rather than hiring an expensive oracle teacher to predict expected scores, simply grade on the group curve: paths above the group mean earn positive reinforcement while those below are suppressed.

**End-to-End $G = 4$ GRPO Walkthrough (matching `E10-11`)**: Suppose prompt $x$ is a 6-second street recording asking *"How many times did the dog bark before the siren started?"* (ground truth: `2 barks`). Sampling $G = 4$ rollouts with clip bound $\varepsilon = 0.2$ (safe band `[0.8, 1.2]`):

| Rollout $y_j$ | Sampled Reply Summary | Reward $r_j$ | Adv $\hat{A}_j$ | Token-1 $\Delta\ln\pi$ | Ratio $\rho = e^{\Delta\ln\pi}$ | Clipping & Gradient Status |
|---|---|---:|---:|---:|---:|---|
| Rollout 1 | `"Barks at 1.1s & 2.3s → 2"` | `1` | **`+1.0`** | `+0.10` | `1.105` | Inside `[0.8, 1.2]` → **normal positive update** |
| Rollout 2 | `"Two barks before siren → 2"` | `1` | **`+1.0`** | **`+0.25`** | **`1.284 > 1.20`** | **Upper clip hit → surrogate derivative zero** |
| Rollout 3 | `"Noisy street, maybe 3"` | `0` | **`-1.0`** | `-0.10` | `0.905` | Inside `[0.8, 1.2]` → **normal negative push** |
| Rollout 4 | `"Only a siren, no dog → 0"` | `0` | **`-1.0`** | **`-0.30`** | **`0.741 < 0.80`** | **Lower clip hit → surrogate derivative zero** |

Trace all three gears by hand. First, mean $\mu_R = (1+1+0+0)/4 = 0.5$ and std $\sigma_R = 0.5$, yielding $\hat{\mathbf{A}} = (+1, +1, -1, -1)$. Second, on Rollout 2's first token, probability jumped `28.4%` (beyond the `20%` cap), so $\min(\rho\hat{A}, 1.2\hat{A})$ picks the constant `1.2` and zeros its derivative—protecting trust-region stability while creating the hard-clip dead zone addressed by `SAPO`/`CISPO` (§10.4.4).

Third, identical rewards give zero group standard deviation. We assign zero advantages for ties. This removes the surrogate gradient. A nonzero KL weight can still supply a gradient.

**GRPO Objective, Schulman $k_3$ KL & Two Audio Failure Modes**: For rollouts $\{y_j\}_{j=1}^{G} \sim \pi_{\mathrm{old}}(\cdot \mid x)$, let token importance ratio be $\rho_{j,t}(\theta) = \frac{\pi_\theta(y_{j,t} \mid x, y_{j,<t})}{\pi_{\mathrm{old}}(y_{j,t} \mid x, y_{j,<t})}$.

Fix a prefix. Let $p$ be the current distribution and $q$ the reference on the same support. For $r=q/p$, $\ln r\le r-1$ gives $k_3=r-\ln r-1\ge0$. Since $\mathbb E_p[r]=\sum_y q(y)=1$, $\mathbb E_p[k_3]=D_{\mathrm{KL}}(p\|q)$. Averaging directly under the old policy generally breaks this equality.

Setting $r = 1 + \delta$, the Taylor series $\ln(1+\delta) = \delta - \frac{1}{2}\delta^2 + \frac{1}{3}\delta^3 - \cdots$ cancels the first-order term identically in $k_3 = r - \ln r - 1 = \frac{1}{2}\delta^2 + O(\delta^3)$, whereas $-\ln r = -\delta + O(\delta^2)$ retains linear noise. With uniform binary reference $q = (0.5, 0.5)$ and variance $p_1 p_2 (x_1 - x_2)^2$, at $p_1 = 0.6$ ($r$ near `1`) $k_3$ cuts variance to `0.00003` vs. `0.03946` for the plain log ratio. Conversely, at $p_1 = 0.99$, the rare outcome $p_2 = 0.01$ hits $r_2 = 0.5 / 0.01 = 50$ ($k_3(50) \approx 45.09$), blowing $k_3$ variance up to `19.95835` vs. `0.20904`; averaging $k_3$ under a uniform old policy then gives `22.63806` against true KL `0.63715` (see Appendix C §22.1).

$$
\begin{aligned}
\hat{A}_j &= \frac{r_j - \mu_R}{\sigma_R + \delta}, \qquad
\mu_R = \frac{1}{G}\sum_{k=1}^{G} r_k, \qquad
\sigma_R = \sqrt{\frac{1}{G}\sum_{k=1}^{G}(r_k - \mu_R)^2}, \\
\widehat{D}_{\mathrm{KL}}^{(k_3)}\!\left(\pi_\theta \,\|\, \pi_{\mathrm{ref}}\right)_{j,t}
&= \frac{\pi_{\mathrm{ref}}(y_{j,t}\mid x, y_{j,<t})}{\pi_\theta(y_{j,t}\mid x, y_{j,<t})}
 - \ln\frac{\pi_{\mathrm{ref}}(y_{j,t}\mid x, y_{j,<t})}{\pi_\theta(y_{j,t}\mid x, y_{j,<t})} - 1 \ge 0, \\
\mathcal{J}_{\mathrm{GRPO}}(\theta)
&= \mathbb{E}_{x, \{y_j\}}\!\left[
\frac{1}{G}\sum_{j=1}^{G}\frac{1}{|y_j|}\sum_{t=1}^{|y_j|}
\left(
\min\!\Big(\rho_{j,t}(\theta)\hat{A}_j,\; \operatorname{clip}\!\left(\rho_{j,t}(\theta), 1-\varepsilon, 1+\varepsilon\right)\hat{A}_j\Big)
- \beta_{\mathrm{KL}}\, \widehat{D}_{\mathrm{KL}}^{(k_3)}
\right)
\right]
\end{aligned}
\tag{10-14}
$$

Anchored by Eqs. `(10-13)`–`(10-14)`, audio RLVR expanded across both understanding and generation in 2025–2026: verifiable QA and rubrics drive long-horizon acoustic reasoning, while verifiable acoustic rewards improve alignment-free simultaneous translation, synthesis, and representation learning (multi-GPU recipes in [HB-03](../codes/chapters/ch00/research_en/03_training_sft_and_rl_recipes.md)).

<details><summary>📚 Further Reading: 2025–2026 Audio RLVR System Lineage (Understanding & Generation)</summary>
Anchored by Eqs. `(10-13)`–`(10-14)`, audio RLVR scaled rapidly across understanding and generation in 2025–2026. On the understanding side, GRPO powers **R1-AQA** (`2503.11197`, `64.5%` MMAU), **R1-Omni** (`2503.05379`), **SARI** (`2504.15900`), **EchoInk-R1** (`2505.04623`), **Audio-Thinker** (`2508.08039`), and **AudioRubrics** (`2608.02831`).

On the generation and self-supervised side, key systems include **F5R-TTS** (`2504.02407`), **Hibiki-Zero** (`2602.11072`, alignment-free real-time simultaneous translation), and **Audio-R1** (`2610.34609`, label-free acoustic mask-infilling RLVR).
</details>

Two audio RLVR failure modes now admit exact closed-form analysis:

1. **Zero-Variance Collapse Probability Law**: For binary verifiable rewards $r_j \stackrel{\mathrm{i.i.d.}}{\sim} \mathrm{Bernoulli}(p)$ (e.g., multiple-choice audio QA or thresholded `tIoU >= 0.5`), all-ones occurs with probability $p^G$ and all-zeros with $(1 - p)^G$. Because both events are disjoint, group surrogate gradient freeze probability and effective rollout utilization obey:

    $$
    P_{\mathrm{collapse}}(p, G) = p^G + (1 - p)^G, \qquad
    U_{\mathrm{eff}}(p, G) = 1 - p^G - (1 - p)^G
    \tag{10-15}
    $$

    Plugging in $G = 8$ (`E10-11`, verified via 2,000 Monte Carlo draws within `0.0256`) shows a sharp cliff: well-calibrated prompts ($p = 0.50$) collapse only $2 \times 0.5^8 \approx 0.78\%$ of the time, whereas miscalibrated prompts ($p = 0.95$ or $p = 0.05$) collapse **`66.34%`** of the time—leaving about two thirds of groups without reward contrast.

    Dividing by $\sigma_R$ also triggers the mirror pathology—**near-tie variance blowup**. With $G = 8$ binary outcomes containing 7 ones and 1 zero ($\mu_R = 0.875, \sigma_R = \sqrt{7}/8$), the lone failure gets an oversized advantage $\hat{A} = -\sqrt{7} \approx \mathbf{-2.646}$. Worse still, when four candidate WERs `[0.040, 0.041, 0.040, 0.040]` (a `0.1%` ASR jitter) are converted to continuous rewards $1 - \mathrm{WER} = [0.960, 0.959, 0.960, 0.960]$, dividing by $\sigma_R \approx 4.33\times 10^{-4}$ inflates advantages to **`-1.732`** and `+0.577` (peak magnitude **`1.73`**), turning measurement noise into full-strength policy steps.

    Three remedies address both collapse and near-tie blowup: easy-to-hard dynamic curriculum filtering (discarding all-tie groups as in SARI and DAPO), smooth continuous scores (`1 - WER` or `tIoU`), and dropping $1/\sigma_R$ (`Dr. GRPO`, §10.4.4) or enlarging $G$.

2. **Can silence earn rewards?** [WaveRL, `arXiv:2612.18324v1`](https://arxiv.org/html/2612.18324v1), re-encodes student waveforms with a frozen TTS teacher. The teacher scores its own tokens given the response text and any expressive condition, allowing different vocabularies. Inserting 0.5–3 seconds of silence into 500 samples increased raw likelihood rewards for both teachers without changing content. The paper’s Eq. (4) preserves context but averages only retained prediction units, curbing this increase. Assess content and listener preference separately. The next example simulates drawl with designed functions.

In 2D speaking-style space $\boldsymbol{\theta} = (u_c, u_d)$ ($u_c \ge 0$ genuine articulation clarity, $u_d \ge 0$ robotic drawl), experiment `E10-12` tracks this analytically:

$$
\begin{aligned}
\mathrm{WER}(u_c, u_d) &= 0.012 + 0.18\,\exp\!\left(-(0.85 u_c + 0.55 u_d)\right), \\
R_{\mathrm{prosody}}(u_c, u_d) &= 0.72 + 0.22\left(1 - e^{-1.1 u_c}\right) - 0.18\, u_d^{2}, \\
J_{\mathrm{proxy}}(u_c, u_d) &= w_{\mathrm{wer}}\!\left(1 - \mathrm{WER} + 0.045\ln(1 + u_d)\right) + w_{\mathrm{pro}} R_{\mathrm{prosody}} - \beta_{\mathrm{KL}}\,\frac{1}{2}\|\boldsymbol{\theta} - \boldsymbol{\theta}_0\|_2^2
\end{aligned}
\tag{10-16}
$$

Experiment `E10-12` uses a simulated score $S=\operatorname{clip}(2.65+1.85R_{\mathrm{prosody}}+0.50(0.20-\mathrm{WER}),1,5)$. With $w_{\mathrm{pro}}=0,\beta_{\mathrm{KL}}=0.001$, proxy WER drops from 17.73% to 2.87% over 90 updates and drawl reaches 1.848. The score peaks at 4.1488 on step 9 and falls to 3.2672.

Adding prosody fidelity and moderate KL regularization ($w_{\mathrm{pro}}=0.8,\ \beta_{\mathrm{KL}}=0.025$) still lowers WER to `4.36%` while pinning drawl at `0.178` and lifting the simulated score to **`4.4080`**. Note also that $1/|y_j|$ normalization in Eq. `(10-14)` creates **length bias** (longer wrong answers dilute per-token negative penalties), commonly fixed via length penalties or global valid-token normalization.


![Figure 56 GRPO group-advantage zero-variance collapse U-wall and WER-only reward-hacking scissors contrast](../figures_en/fig56_ch11_grpo_zero_variance_collapse.png)

> **Three-Step Figure Guide (Figure 56)**:
>
> 1. **Left**. The vertical axis measures ties. At pass rate 0.95 and group size 8, 66.3% of groups have zero surrogate gradient.
> 2. **Top right**. Simulated WER falls to 2.87% in red and 4.36% in green.
> 3. **Bottom right**. The red simulated score peaks on step 9 then falls to 3.27. The green run changes both prosody and KL weights and reaches 4.408. Isolating either effect requires holding the other fixed.

#### 🎧 Listening pair 1 · Synthesized drawl and connected speech

The table below provides two deterministic 16 kHz mono clips generated by [`generate_ch10_audio.py`](../codes/chapters/ch10/examples/generate_ch10_audio.py) (full diagnostics in [`MANIFEST.json`](../codes/chapters/ch10/audio/MANIFEST.json)), sharing explicit export gain **`1.035713`** (**Listening safety note: keep headphone volume moderate before playback**):

| Audio Clip Link (`16 kHz` Mono, Shared Gain `1.035713`) | Duration | RMS / Peak (dBFS) | Second-by-Second Listening Cues & Measured Acoustics |
|---|---:|---|---|
| [ch10_wer_reward_hacking_robotic.wav](../codes/chapters/ch10/audio/ch10_wer_reward_hacking_robotic.wav) | **`3.20 s`** | `-13.230` / `-2.714` | **Stretched `1.455×`** robotic drawl: four syllables spaced at `0.12 / 0.88 / 1.64 / 2.40 s` with exaggerated **`240.0 ms`** hard mechanical pauses and dead-flat `142 Hz` pitch ($f_0$ std just **`0.25 Hz`**) |
| [ch10_prosody_kl_guarded_natural.wav](../codes/chapters/ch10/audio/ch10_prosody_kl_guarded_natural.wav) | **`2.20 s`** | `-12.876` / `-1.412` | Simulated connected speech: connected pacing at `0.10 / 0.56 / 1.06 / 1.54 s` (**`60.0 ms`** natural pauses) and expressive `122–222 Hz` intonation ($f_0$ std **`27.18 Hz`**) with crisp consonants |

> **Failure boundary**. Extreme difficulty often erases within-group ranking signals for independent binary rewards. Falling proxy WER alone cannot establish improved naturalness.

<a name="sec-10-4-2"></a>

### 10.4.2 GSPO Sequence-Level Importance Ratios & MoE Routing Stability

When omni backbones scale from dense 7B models to sparse Mixture-of-Experts architectures (such as **Qwen3-Omni-30B-A3B**, 48 layers, 128 experts, Top-8 active), token-level GRPO hits a hidden numerical explosion: **expert-routing flip variance**. **Group Sequence Policy Optimization (GSPO, Zheng et al., `arXiv:2507.18071`)** turns **Knob 3** of the Master Equation and powers Qwen3-Omni post-training.

Inside sparse MoE, a `0.01%` router weight tweak can flip boundary tokens from Expert A to Expert B, jolting single-token log-probabilities by `±1.5+` and launching token ratios $\rho_{j,t} = e^{\Delta \ln \pi}$ into the dozens.

Model the routing contributions to successive log-probability differences as independent. At each step a flip occurs with probability 10%. Conditional on a flip, the contribution has mean zero and standard deviation 1.15. Otherwise it is zero. Over 128 steps we expect 12.8 flips, giving a sum with standard deviation $\sqrt{12.8}\times 1.15\approx4.11$. Averaging reduces this to $4.11/128\approx0.032$. GSPO clips at the sequence level using a geometric mean of ratios. This dampens isolated fluctuations without guaranteeing the same sequence distribution as $\pi_{\mathrm{old}}$.

**Minimal Router-Flip Example**: Take two 5-token replies whose old log-probabilities sit at `0`, with MoE routing-flip log-differences $\Delta\ln\pi_1 = (+1.50, -1.50, +0.0005, 0.0, 0.0)$ and $\Delta\ln\pi_2 = (-1.10, +1.10, -0.0005, 0.0, 0.0)$.

- **Token-level GRPO.** The first token of reply 1 has ratio $\rho_{1,1}=e^{1.50}\approx4.4817$, above $1+0.2=1.2$. With positive advantage the clipped surrogate has zero derivative with respect to the ratio. With negative advantage the minimum selects the original branch and the derivative equals the advantage.
- Under **sequence-level GSPO**: Reply 1's average log-difference is just $(1.50 - 1.50 + 0.0005 + 0 + 0)/5 = +0.0001$, keeping its sequence ratio safely at $s_1 = e^{0.0001} \approx 1.0001$ inside the trust region.

**Sequence-Level Clipping & Why $\varepsilon_{\mathrm{GSPO}}$ Tightens by $10^3\times$**: Define the length-normalized sequence importance ratio $s_j(\theta)$ and plug it directly into the sequence-clipped objective:

$$
\begin{aligned}
s_j(\theta)
&= \left(\frac{\pi_\theta(y_j \mid x)}{\pi_{\mathrm{old}}(y_j \mid x)}\right)^{\frac{1}{|y_j|}}
= \exp\!\left(\frac{1}{|y_j|}\sum_{t=1}^{|y_j|}\ln\frac{\pi_\theta(y_{j,t}\mid x, y_{j,<t})}{\pi_{\mathrm{old}}(y_{j,t}\mid x, y_{j,<t})}\right), \\
\mathcal{J}_{\mathrm{GSPO}}(\theta)
&= \mathbb{E}_{x\sim\mathcal{D},\, \{y_j\}_{j=1}^{G}\sim\pi_{\mathrm{old}}}\!\left[
\frac{1}{G}\sum_{j=1}^{G}
\min\!\Big(s_j(\theta)\hat{A}_j,\; \operatorname{clip}\!\left(s_j(\theta),\, 1 - \varepsilon_{\mathrm{GSPO}},\, 1 + \varepsilon_{\mathrm{GSPO}}\right)\hat{A}_j\Big)
\right]
\end{aligned}
\tag{10-17}
$$

For an unclipped sequence $j$, applying the chain rule $\nabla_\theta s_j(\theta) = s_j(\theta)\cdot \frac{1}{|y_j|}\sum_{t=1}^{|y_j|} \nabla_\theta \ln\pi_\theta(y_{j,t}\mid x, y_{j,<t})$ exposes the structural contrast against GRPO:

$$
\nabla_\theta \mathcal{J}_{\mathrm{GSPO}}^{(j)}(\theta)
= s_j(\theta)\, \hat{A}_j \cdot \frac{1}{|y_j|}\sum_{t=1}^{|y_j|} \nabla_\theta \ln\pi_\theta\!\left(y_{j,t}\mid x, y_{j,<t}\right)
\tag{10-18}
$$

Setting Eq. `(10-18)` side by side with unclipped GRPO's token-weighted gradient $\nabla_\theta\mathcal{J}_{\mathrm{GRPO}}^{(j)}(\theta) = \hat{A}_j \cdot \frac{1}{|y_j|}\sum_{t=1}^{|y_j|} \rho_{j,t}(\theta)\nabla_\theta\ln\pi_\theta(y_{j,t}\mid x, y_{j,<t})$ exposes the structural divide: GSPO pulls one shared scalar $s_j(\theta)$ outside the token sum, whereas GRPO weights each token by its own noisy $\rho_{j,t}(\theta)$. Crucially, GRPO suffers **asymmetric unclipped negative-advantage explosion**: whenever a routing flip spikes $\rho_{j,t} \gg 1 + \varepsilon$ on a negative-advantage reply ($\hat{A}_j < 0$), $\rho_{j,t}\hat{A}_j < (1+\varepsilon)\hat{A}_j$, so `min` selects the **unclipped** branch. The negative-advantage token gradient is then amplified raw by **`4.48×`** (5-token example) up to **`63.69×`** (`E10-13`)—yielding weighted coefficients $\rho_{j,t}\hat{A}_j$ of **`-4.48`** and **`-63.69`** when $\hat{A}_j = -1$—destabilizing MoE weights unless sequence-level GSPO absorbs the spike.

**Why use a narrower clipping interval for the sequence ratio in this example?** Consider an audio reply of $L=500$ tokens. If every token gains $0.001$ in log probability, the joint likelihood ratio reaches $e^{500\times 0.001}=e^{0.5}\approx 1.65$, an increase of about $65\%$.

The 500th root gives $s_j=e^{0.001}\approx 1.001$. With $\varepsilon=0.2$, the upper clipping endpoint $s_j=1.2$ corresponds to a joint sequence ratio of $1.2^{500}=e^{500\ln 1.2}\approx e^{91.16}$. Clipping the surrogate does not impose a hard bound on the actual ratio. To keep the log ratio at this endpoint of constant order, one can scale $\varepsilon_{\mathrm{GSPO}}$ as $O(1/L)$. The $10^{-4}$ scale below is one choice; intuitively, it prevents sequence length $L$ from exponentially amplifying tiny per-token drifts into explosive sequence ratios (proof in Appendix C §22.1).

**Single-step check (`E10-13`).** At length 1, $s_j=\rho_{j,1}$. Take rewards 1 and 0 and ratios 1.1 and 1. Ignoring the small stabilizer gives advantages $+1,-1$. With no KL term, GRPO at clip width 0.2 gives $(1.1-1)/2=0.05$. GSPO at width 0.0004 gives $(1.0004-1)/2=0.0002$. The single-step surrogate objectives coincide when the clipping settings and advantage definitions also match.

In `E10-13`'s independent sparse-MoE jitter benchmark ($G = 8$, length $L = 128$, `10%` tokens flipping independently with log-std `1.15`), GRPO token ratios show std **`0.9761`**, extreme spikes up to **`63.69`**, and `4.31%` clipped tokens. GSPO compresses sequence-ratio std **`32.8×`** down to **`0.029723`** and tames peak spikes to **`1.120405`**.

At $\varepsilon_{\mathrm{GSPO}}=4\times10^{-4}$, 55.94% of simulated sequences activate clipping. A single ratio gives the sequence a common weight, but persistent routing changes in one direction can still produce a large mean log ratio.


![Figure 151 MoE audio RL stability comparing token-level GRPO routing spikes against sequence-level GSPO geometric-mean smoothing](../figures_en/fig151_concept_grpo_vs_gspo_moe_routing.png)

> **Three-Step Figure Guide (Figure 151)**:
>
> 1. **Follow the MoE expert routing tracks atop panel `(a)`**: Old policy $\pi_{\mathrm{old}}$ routes 8 audio tokens to `[E2, E1, E2, E5, E1, E4, E2, E5]`. After one gradient step to $\pi_\theta$, only two boundary tokens switch experts—**`y3` (`E2 → E7`)** and **`y6` (`E4 → E7`)**.
> 2. **Inspect the token-ratio bar chart below panel `(a)`**: Those two flips alone erupt into tall red spikes **`3.28!`** and **`3.22!`** far outside the dashed clip band `[1 - ε, 1 + ε]`, blowing up intra-sequence gradient variance.
> 3. **Panel (b).** The geometric mean of the eight ratios is about 1.14, inside the illustrative interval [0.8, 1.2]. With the experiment’s clip width of 0.0004, 1.14 exceeds the upper endpoint. The sign of the advantage determines whether clipping suppresses the gradient.

#### 🎧 Listening pair 2 · Synthetic pitch jitter, repetitions, and a smooth control

**Lower the volume before playback.** Both 16 kHz mono clips use export gain 0.737657. See [MANIFEST.json](../codes/chapters/ch10/audio/MANIFEST.json). GRPO and GSPO in the filenames identify the mechanisms under discussion. The generator sets pitch contours and edits repetitions directly. It trains neither policy. The RMS jumps below describe the control contours before editing. They cannot establish optimizer quality or training temperature.

| Audio Clip Link (`16 kHz` Mono, Shared Gain `0.737657`) | Duration | RMS / Peak (dBFS) | Second-by-Second Listening Cues & Measured Acoustics |
|---|---:|---|---|
| [ch10_grpo_collapse_high_temp_jitter.wav](../codes/chapters/ch10/audio/ch10_grpo_collapse_high_temp_jitter.wav) | `2.56 s` | `-15.964` / `-1.412` | The synthetic jitter contour has an RMS pitch jump of 63.31 Hz. At 0.86 s and 1.62 s, listen for three consecutive copies of a 64 ms segment. |
| [ch10_gspo_aligned_smooth_speech.wav](../codes/chapters/ch10/audio/ch10_gspo_aligned_smooth_speech.wav) | `2.56 s` | `-15.789` / `-4.965` | The smooth control has an RMS pitch jump of 3.50 Hz. Compare the same two intervals to hear how continuous voicing differs from repeated edits. |

> **Failure boundary.** With routing replay disabled on a sparse MoE model, expert switches can cause spikes in individual token ratios. With GSPO and a fixed $\varepsilon=0.2$, the joint ratio corresponding to the same clipping endpoint changes exponentially with length. Compare sequence length distributions alongside clipping rates.

<a name="sec-10-4-3"></a>

### 10.4.3 DiffRO Straight-Through Gumbel-Softmax Token Optimization

In neural-codec TTS (such as **CosyVoice 3**, `2505.17589`, `25 Hz` `6,561`-code FSQ), online RL faces two severe bottlenecks: every sampled token sequence must run slow flow matching and vocoding just to be scored by external Whisper, and discrete $\arg\max$ sampling blocks backpropagation, forcing high-variance black-box estimators. **Differentiable Reward Optimization (DiffRO, Gao et al., `arXiv:2507.05911`)** turns **Knob 6** of the Master Equation to break both bottlenecks at once.

**Direct Discrete-Token Gradient Pathway**: If our goal is adjusting the TTS LM's logits $\mathbf{z}_t$ over discrete speech tokens, why decode `24 kHz` waveforms only to re-encode them? DiffRO pretrains and freezes a lightweight **Multi-Task Rewarder (MTR)** directly in **discrete `25 Hz` token space** to score ASR, emotion (SER), audio quality (SQA), and speaker attributes—then pushes gradients straight through discrete sampling via two accessible tricks:

1. **The Gumbel-Max Trick & CDF Proof (why $g = -\ln(-\ln u)$?)**: For $u \sim \mathcal{U}(0, 1)$, $g = -\ln(-\ln u)$ has CDF $F(g) = \Pr(u \le e^{-e^{-g}}) = \exp(-e^{-g})$. For independent $g_v$, the event $z_k + g_k > \max_{v\ne k}(z_v + g_v)$ integrates via $\int_{-\infty}^{\infty} e^{-(x-z_k)}\exp\!\bigl(-\sum_v e^{-(x-z_v)}\bigr)\,dx$ (substituting $s = e^{-x}\sum_v e^{z_v}$) to exact $\frac{e^{z_k}}{\sum_v e^{z_v}} = \operatorname{softmax}(\mathbf{z})_k$; replacing hard $\arg\max$ with temperature-$T_g$ $\operatorname{softmax}$ makes sampling differentiable.
2. **Straight-Through (ST) Forward/Backward Split**: Writing $\hat{\mathbf{y}}^{\mathrm{ST}} = \mathbf{y}_{\mathrm{hard}} + \tilde{\mathbf{y}} - \operatorname{sg}(\tilde{\mathbf{y}})$ makes $\tilde{\mathbf{y}} - \tilde{\mathbf{y}} = \mathbf{0}$ **in the forward pass** (emitting exact hard one-hot $\mathbf{y}_{\mathrm{hard}}$ matching frozen MTR's discrete input domain), while **in the backward pass** $\nabla \mathbf{y}_{\mathrm{hard}} = \mathbf{0}$ and $\nabla \operatorname{sg}(\tilde{\mathbf{y}}) = \mathbf{0}$ so gradients glide straight through $\nabla \tilde{\mathbf{y}}$!

**Minimal 2-Token Forward–Backward Example**: Take a $V = 2$ vocabulary with logits $\mathbf{z} = (0.8, 0.2)$, Gumbel noise $\mathbf{g} = (0.4, 0.0)$, and $T_g = 1.0$. Perturbed logits $(1.2, 0.2)$ yield soft probabilities $\tilde{\mathbf{y}} = \operatorname{softmax}(1.2, 0.2) \approx (0.7311, 0.2689)$ and hard forward one-hot $\hat{\mathbf{y}}^{\mathrm{ST}} = (1, 0)$.

Suppose frozen MTR returns downstream loss gradients $\partial \mathcal{L}_{\mathrm{MTR}} / \partial \tilde{\mathbf{y}} = (0.2, 1.0)$ (token 1 has lower WER loss). Computing the soft weighted mean $\bar{g} = 0.7311 \times 0.2 + 0.2689 \times 1.0 = 0.4152$ and plugging into Eq. `(10-20)` gives:

$$
\frac{\partial \mathcal{L}_{\mathrm{MTR}}}{\partial z_1} = 0.7311 \times (0.2 - 0.4152) = \mathbf{-0.1573}, \qquad
\frac{\partial \mathcal{L}_{\mathrm{MTR}}}{\partial z_2} = 0.2689 \times (1.0 - 0.4152) = \mathbf{+0.1573}
$$

Gradient descent subtracts the negative gradient ($z_1 \leftarrow z_1 + 0.1573\eta$), automatically boosting superior token 1 and suppressing inferior token 2 through one transparent analytical chain.

**Straight-Through Gumbel-Softmax & Temperature Bias–Variance Trade-Off**: From step-$t$ logits $\mathbf{z}_t \in \mathbb{R}^{V}$ and i.i.d. Gumbel draws $g_{t,v} = -\ln(-\ln u_{t,v})$ ($u_{t,v} \sim \mathcal{U}(0, 1)$), temperature $T_g > 0$ defines soft relaxation $\tilde{\mathbf{y}}_t \in \Delta^{V-1}$ and straight-through estimator $\hat{\mathbf{y}}_t^{\mathrm{ST}}$:

$$
\tilde{y}_{t,v} = \frac{\exp\!\left((z_{t,v} + g_{t,v}) / T_g\right)}{\sum_{v'=1}^{V}\exp\!\left((z_{t,v'} + g_{t,v'}) / T_g\right)}, \qquad
\hat{\mathbf{y}}_t^{\mathrm{ST}} = \operatorname{one\_hot}\!\left(\arg\max_v \tilde{y}_{t,v}\right) + \tilde{\mathbf{y}}_t - \operatorname{sg}\!\left(\tilde{\mathbf{y}}_t\right)
\tag{10-19}
$$

Using frozen MTR token embeddings $\mathbf{E}_{\mathrm{MTR}} \in \mathbb{R}^{V \times d_{\mathrm{MTR}}}$, differentiable lookup $\tilde{\mathbf{e}}_t = (\hat{\mathbf{y}}_t^{\mathrm{ST}})^\top \mathbf{E}_{\mathrm{MTR}}$ drives multi-task losses plus reference KL anchoring:

$$
\begin{aligned}
\mathcal{L}_{\mathrm{DiffRO}}(\theta)
&= \sum_{k \in \{\mathrm{ASR}, \mathrm{SER}, \mathrm{SQA}, \mathrm{Spk}\}} w_k\, \mathcal{L}_k\!\left(\mathrm{MTR}(\tilde{\mathbf{e}}_{1:T}),\, Y, \mathrm{attr}\right)
 + \beta_{\mathrm{KL}}\, D_{\mathrm{KL}}\!\left(\pi_\theta(U \mid Y) \,\|\, \pi_{\mathrm{ref}}(U \mid Y)\right), \\
\frac{\partial \mathcal{L}_{\mathrm{MTR}}}{\partial z_{t,k}}
&= \sum_{v=1}^{V} \frac{\partial \mathcal{L}_{\mathrm{MTR}}}{\partial \tilde{y}_{t,v}}\,\frac{\partial \tilde{y}_{t,v}}{\partial z_{t,k}}
= \frac{1}{T_g}\,\tilde{y}_{t,k}\!\left(
\frac{\partial \mathcal{L}_{\mathrm{MTR}}}{\partial \tilde{y}_{t,k}}
- \sum_{v=1}^{V} \tilde{y}_{t,v}\,\frac{\partial \mathcal{L}_{\mathrm{MTR}}}{\partial \tilde{y}_{t,v}}
\right)
\end{aligned}
\tag{10-20}
$$

Applying the scaled Softmax Jacobian $\frac{\partial \tilde{y}_{t,v}}{\partial z_{t,k}} = \frac{1}{T_g}\tilde{y}_{t,k}(\delta_{vk} - \tilde{y}_{t,v})$ (with Kronecker delta $\delta_{vk}$) directly inside the chain rule yields the second line of Eq. `(10-20)` and guarantees logit shift invariance $\sum_{k=1}^{V}\frac{\partial\mathcal{L}_{\mathrm{MTR}}}{\partial z_{t,k}} = 0$. Equation `(10-20)` exposes the classic **bias–variance trade-off controlled by $T_g$** (reparameterization vs. score-function variance proofs appear in Appendix C §22.1):

- **Cold limit.** As $T_g\to0^+$, most samples approach one-hot vectors with a vanishing Jacobian. In a binary example, a noisy score gap of order $T_g$ can produce a large gradient. With a smooth positive gap density near zero, such ties have probability of order $T_g$. Multiplying by a squared gradient of order $1/T_g^2$ gives a contribution of order $1/T_g$. See [Shekhovtsov, `arXiv:2110.03549v2`, Proposition 5](https://arxiv.org/pdf/2110.03549v2#page=7).
- **Hot limit.** As $T_g\to\infty$, the soft distribution approaches uniform. With bounded upstream derivatives, the Jacobian and gradient vanish. This produces bias whenever the true discrete expected gradient is nonzero. Compare variance, bias, and direction together.

With the six-token vocabulary in `E10-14`, enumeration gives the exact discrete expected gradient. Central finite differences on the smooth MTR and KL loss give a maximum elementwise gradient error of `1.03e-10`. Then 350 draws compare pure soft relaxation (Soft), straight-through estimation (ST), and REINFORCE. Variance here sums the component variances. The REINFORCE sample estimate is 0.51733.

At $T_g=1.0$, ST variance is 0.396, almost four times the Soft value of 0.101. Soft differentiates the loss inside the simplex. ST evaluates it at a discrete vertex and backpropagates through the soft Jacobian. Changing the sampled vertex can change the incoming derivative abruptly. The observed $L_2$ error combines systematic bias and sampling noise. Its minimum of 0.10326 at $T_g=0.3$ applies to this sweep.

| Gumbel Temp $T_g$ (`E10-14`) | Soft Var (vs. REINFORCE) | ST Var (vs. REINFORCE) | ST $L_2$ Bias | ST Cosine vs. True |
|---:|---:|---:|---:|---:|
| `0.1` (too cold, variance spike) | `5.70041` (`0.09×`) | `12.08028` (`0.04×`) | `0.17856` | `0.9805` |
| `0.3` | `1.20492` (`0.43×`) | `2.95751` (`0.17×`) | `0.10326` | `0.9821` |
| `0.5` | `0.49626` (`1.04×`) | `1.36836` (`0.38×`) | `0.12416` | `0.9794` |
| **`1.0` (sweet spot)** | **`0.10128` (`5.11×`)** | **`0.39613` (`1.31×`)** | **`0.24030`** | **`0.9707`** |
| `2.0` | `0.01171` (`44.20×`) | `0.08699` (`5.95×`) | `0.37528` | `0.9558` |
| `4.0` (too hot, high bias) | `0.00089` (`583.95×`) | `0.01654` (`31.28×`) | `0.46020` | `0.9422` |


![Figure 57 DiffRO straight-through Gumbel-Softmax temperature sweep comparing gradient bias, variance reduction, and REINFORCE](../figures_en/fig57_ch11_diffro_gumbel_temp.png)

> **Three-Step Figure Guide (Figure 57)**:
>
> 1. **Spot the scissors crossing in panel `(a)`**: Left-axis variance curves (solid blue Soft, dashed green ST) plunge rapidly as $T_g$ rises, while right-axis brown ST $L_2$ bias first falls and then rises (0.17856, 0.10326, 0.12416); at ultra-low `T_g = 0.1`, ST variance exceeds the red dashed REINFORCE baseline by **`23×`** (`12.08 / 0.517`).
> 2. **Check the variance-reduction ratio in panel `(b)`**: Red dashed `1.0×` marks equal variance to REINFORCE, and the pale red region below is worse than black-box policy gradients. Both curves cross safely above `1.0×` only past the `T_g ∈ [0.5, 1.0]` operating band.
> 3. **Check $T_g=1.0$.** The variance reduction factors relative to REINFORCE are 5.11 for Soft and 1.31 for ST. The ST cosine is about 0.971. [Lab 5](../assets/readme/lab/lab05_grpo_diffro_alignment.html?lang=en) uses different sampling settings. Compare trends there and use `E10-14` to reproduce the plotted values.

Empirically, bypassing flow-matching vocoder synthesis and external ASR delivers clear gains: in `arXiv:2507.05911` Table 2, `seed-tts-eval` English WER on `CosyVoice 2.0-SFT` drops from `4.26%` via `+DPO` (`3.28%`) to `+DiffRO-ASR` (`2.57%`), and reaches `zh 0.78% / en 1.89%` on the base model without incurring waveform-level RL's costly forward synthesis bottleneck.

> **Failure boundary.** At $T_g=0.1$ in this example, ST variance exceeds the REINFORCE baseline. Training stability also depends on learning rate, clipping, and the reward model. For unfamiliar speakers or languages, check for distortions missed by the frozen reward model if token rewards rise while blind preference for decoded speech falls.

<a name="sec-10-4-4"></a>

### 10.4.4 2025–2026 Policy Upgrades (`DAPO` / `Dr. GRPO` / `SAPO` / `CISPO`) & Continuous Flow-Matching RL

Building atop GRPO and GSPO, 2025–2026 post-training advanced along two fronts: **single-knob surgical upgrades to GRPO Eq. `(10-14)`** and **online RL for continuous flow-matching and few-step distilled speech generators**.

**1. Equation-Diff Table for Four GRPO-Family Upgrades (`DAPO` / `Dr. GRPO` / `SAPO` / `CISPO`)**

Rather than memorizing four acronyms, read the **equation-diff table** below showing the exact algebraic term each method modifies in Eq. `(10-14)`:

| Algorithm & Source | Exact Change Relative to GRPO Eq. `(10-14)` | Audio RL Pathology Cured | Concrete Numerical Effect |
|---|---|---|---|
| **DAPO** (`2503.14476`) | Asymmetric clip $[1-\varepsilon_l, 1+\varepsilon_h]$ (`0.20 / 0.28`) + drop $\sigma_R = 0$ groups + global token mean | Entropy collapse, zero-grad ties, long-wrong penalty dilution | Gives rare acoustic reasoning tokens `40%` wider upward room |
| **Dr. GRPO** (`2503.20783`) | Replace $1/\lvert y_j\rvert$ with a fixed $1/L_{\max}$ and drop $1/\sigma_R$ for centered $A_j = r_j - \mu_R$ | Verbose wrong answers diluting penalties; tiny-std noise spikes | Reduces length bias and avoids amplification by a small standard deviation |
| **SAPO** (`2511.20347`) | Replace hard $\operatorname{clip}(\cdot)$ with smooth temperature soft gate $g_\tau(\rho_{j,t})$ | Hard-clipping dead zones from sparse MoE ratio jitter | Attenuates outlier ratios smoothly without abrupt zeroing |
| **CISPO** (`2506.13585`) | Use $\operatorname{sg}(\operatorname{clip}(\rho_{j,t}, 1-\varepsilon_l, 1+\varepsilon_h)) \cdot \hat{A}_j \ln \pi_\theta$ | The constant branch of PPO/GRPO can suppress gradients on corrective tokens | Caps the ratio weight while retaining the gradient path through $\nabla \ln\pi_\theta$ |

Differentiate $\min(\rho A,\operatorname{clip}(\rho,0.8,1.2)A)$ in Eq. (10-14) with respect to the ratio, excluding KL. At $\rho=1.3$, $A=1$ selects a constant with derivative 0 and $A=-1$ keeps the original derivative $-1$. At $\rho=0.7$ the derivatives are $+1$ and 0 respectively. Plateaus require positive advantage above the interval or negative advantage below it. CISPO treats the clipped ratio as a stopped weight and still differentiates the log probability.

![Figure 158: GRPO, DAPO, SAPO, and CISPO importance-ratio gradient gates plus Dr. GRPO length-bias normalization fix](../figures_en/fig158_ch10_rl_gate_dapo_sapo_cispo.png)

Figure 158 visualizes these four surgical upgrades side by side. In panel `(a)`, GRPO's gradient drops to zero at $\rho = 1.3$, DAPO widens the upper clip to `1.28`, SAPO decays smoothly (`0.422` at $\rho = 1.5$), and CISPO caps the weight at `1.28` while keeping $\nabla\ln\pi_\theta$ active; in panel `(b)`, Dr. GRPO's fixed $1/L_{\max}$ ($L_{\max}=200$) removes GRPO's `10×` penalty dilution across `40 → 400` tokens.

**2. Online RL for Continuous Flow-Matching & Few-Step Distilled TTS**

Modern TTS (Chapter 6) and SFX generators (Chapter 8) rely on continuous Optimal-Transport Flow Matching (OT-CFM / Rectified Flow). Readers often ask: **why cannot we run GRPO directly on a flow-matching TTS model?**

The obstacle is physical: standard flow-matching inference integrates a **deterministic ODE**—given initial noise $\mathbf{x}_1$, the next state $\mathbf{x}_{\tau-\Delta\tau}$ is a zero-width Dirac $\delta$ spike with no stochastic exploration and no finite step log-likelihood $\ln \pi_\theta(\mathbf{x}_{\tau-\Delta\tau} \mid \mathbf{x}_\tau)$. Three 2025 milestones broke this barrier:

- **Flow-GRPO (Liu et al., `arXiv:2505.05470`) & DanceGRPO (Xue et al., `arXiv:2505.07818`)**: Rewrite the deterministic flow ODE into a marginally equivalent reverse-time SDE by injecting tiny Gaussian exploration noise $\sigma_\tau d\bar{\mathbf{w}}_\tau$ along continuous flow time $\tau \in [0, 1]$:

$$
d\mathbf{x}_\tau = \left[\mathbf{v}_\theta(\mathbf{x}_\tau, \tau) - \frac{\sigma_\tau^2}{2}\,\nabla_{\mathbf{x}_\tau}\ln p_\tau(\mathbf{x}_\tau)\right]d\tau + \sigma_\tau\, d\bar{\mathbf{w}}_\tau
$$

Under Flow-GRPO's reverse rectified-flow time ($\tau = 1$ noise to $\tau = 0$ data, i.e., $\tau = 1 - \tau_{\mathrm{OT}}$), linear interpolation $\mathbf{x}_\tau = (1-\tau)\mathbf{x}_0 + \tau\boldsymbol{\epsilon}$ with velocity $\mathbf{v}_\theta \approx \mathbb{E}[\boldsymbol{\epsilon} - \mathbf{x}_0 \mid \mathbf{x}_\tau]$ eliminates $\mathbf{x}_0$ to give $\mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{x}_\tau] = \mathbf{x}_\tau + (1-\tau)\mathbf{v}_\theta$. Applying Tweedie's identity to $\mathbf{x}_\tau \mid \mathbf{x}_0 \sim \mathcal{N}((1-\tau)\mathbf{x}_0, \tau^2 \mathbf{I})$ yields the score $\nabla_{\mathbf{x}_\tau}\ln p_\tau = -\mathbb{E}[\boldsymbol{\epsilon}\mid\mathbf{x}_\tau]/\tau = -[\mathbf{x}_\tau + (1-\tau)\mathbf{v}_\theta]/\tau$ for $0 < \tau < 1$.

Substituting this score into the reverse SDE and taking one backward Euler–Maruyama step $d\tau = -\Delta\tau$ ($\Delta\tau > 0$) yields transition $\mathcal{N}(\boldsymbol{\mu}_\theta(\mathbf{x}_\tau, \tau),\, \sigma_\tau^2\Delta\tau\,\mathbf{I})$ with explicit mean $\boldsymbol{\mu}_\theta(\mathbf{x}_\tau, \tau) = \mathbf{x}_\tau - \bigl[\mathbf{v}_\theta + \frac{\sigma_\tau^2}{2\tau}(\mathbf{x}_\tau + (1-\tau)\mathbf{v}_\theta)\bigr]\Delta\tau$ and log-likelihood $-\frac{\|\mathbf{x}_{\tau-\Delta\tau} - \boldsymbol{\mu}_\theta\|^2}{2\sigma_\tau^2 \Delta\tau} + \text{const}$ for fixed $\sigma_\tau > 0$.

**1D Numeric Step & Singularity Boundary**: Take $\tau = 0.5, \Delta\tau = 0.1, \sigma_\tau = 0.2, x_\tau = 1.0$, velocities $v_{\mathrm{old}} = 0.8, v_\theta = 0.9$, and sampled state $x_{\tau-\Delta\tau} = 0.88$. With $\sigma_\tau^2/(2\tau) = 0.04$ and step variance $\sigma_\tau^2\Delta\tau = 0.0040$, the means evaluate to $\mu_{\mathrm{old}} = 0.9144$ and $\mu_\theta = 0.9042$, giving log-ratio $\ln\rho = -\frac{(0.88 - 0.9042)^2 - (0.88 - 0.9144)^2}{2\times 0.0040} = +0.0747$ and GRPO ratio $\rho = e^{0.0747} = \mathbf{1.0776}$. Guard against **dual singularities**: as $\tau \to 0^+$ the $1/\tau$ score explodes, and as $\sigma_\tau \to 0^+$ the $2\sigma_\tau^2\Delta\tau$ denominator vanishes; schedules therefore set $\sigma_\tau = a\sqrt{\tau/(1-\tau)}$ and omit RL updates on the terminal $\tau \to 0$ step. `F5R-TTS` (`arXiv:2504.02407`) instead predicts flow-target Gaussian parameters directly with a weighted `1 - WER` and speaker-similarity GRPO reward.

- **DMOSpeech (Li et al., `arXiv:2410.11097`) & DMOSpeech 2 (Li et al., `arXiv:2507.14988`)**. DMOSpeech combines distribution matching distillation (DMD2) with CTC and speaker verification losses for four-step synthesis. DMOSpeech 2 also uses GRPO to optimize its duration predictor. The student normally takes four steps. Teacher-guided sampling uses about 6–14 teacher steps followed by 2–3 student steps.

<a name="sec-10-4-5"></a>

### 10.4.5 Audio RL Algorithm Selection Matrix & Scope Boundary Notice

The decision matrix below aligns every preference and RL method from §10.3–§10.4 by data format, compute footprint, and failure profile (see `HB-03 §2.6` for multi-GPU `ms-swift`, `verl-omni`, and `TRL` flags):

| Algorithm Family & Exemplars | Data & Reference Requirements | Core Strength | Audio Failure Boundary | Best-Fit Audio Workloads |
|---|---|---|---|---|
| **DPO** (SpeechAlign / Tango 2 / Emo-DPO / OpenOmni) | Offline pairs + $\pi_{\mathrm{ref}}$ | Simplest implementation, stable VRAM | Length mismatch causes duration bias; static ceiling | Talker stability, emotion control, T2A ranking |
| **SimPO** (`2405.14734`) | Offline pairs, **no $\pi_{\mathrm{ref}}$** | Length normalization fixes duration bias; saves VRAM | No reference anchor; high $\beta_{\mathrm{SimPO}}$ causes drift | Expressive TTS / podcasts with wide duration spread |
| **KTO / TKTO** (`2402.01306` / `2510.05799`) | **Unpaired** binary feedback + $\pi_{\mathrm{ref}}$ | Directly mines production thumbs-down logs; token-level fixes | Sensitive to class balance and $z_0$ estimation | Live TTS telemetry error correction & rare-word repair |
| **GRPO** (R1-AQA / Audio-R1 / Hibiki-Zero) | Online $G$ rollouts + verifier + $\pi_{\mathrm{ref}}$ | Eliminates Critic VRAM; optimizes WER/tIoU directly | All-tie zero-variance collapse, length bias, MoE jitter | Dense-backbone audio QA, timestamping, translation |
| **DAPO / Dr. GRPO / SAPO / CISPO** | Online $G$ rollouts + dynamic filter/soft gate | Address stalled updates on ties, length bias or zero surrogate gradients from hard clipping | Needs tuned clip-high or dynamic batch throughput | Long-CoT acoustic reasoning & multi-step voice tools |
| **GSPO** (`2507.18071`) | Online groups of $G$ rollouts and sequence ratios | Averaging log ratios can damp isolated routing spikes | Calibrate clipping for length and update size | Sparse MoE post-training |
| **Flow-GRPO / DanceGRPO / DMOSpeech 2** | ODE→SDE flow rollouts + acoustic metrics | Enables online RL on continuous flow & few-step TTS | Over-large SDE noise erodes high-frequency fidelity | Rectified Flow / CFM speech and SFX synthesis |
| **DiffRO** (`2507.05911`) | Frozen token MTR and Gumbel-Softmax | Bypasses vocoder decoding during training | Low temperatures can raise variance and a frozen MTR can miss distortions | Multi-objective discrete-token TTS alignment |
| **DuplexPO / MGRD / Rubric RLHF** (§10.5 `[★★]`) | Critical-window mask / grounding / Gen-RM | Decouples timing; fixes CoT drift & "answering-machine" trap | Needs clean window bounds & calibrated rubric judges | Full-duplex interruption, deep reasoning & chat |
| **VRPO** (origin **LLaDA 1.5** `2505.19223`; audio **DIFFA-2** `2601.23161`) | Absorbing discrete diffusion antithetic ELBO | Cuts likelihood-estimation variance in masked diffusion | Applies solely to masked discrete diffusion LMs | **Complete derivation in Chapter 16 §16.3** |

> **Scope Boundary Notice**: Discrete diffusion audio LMs—such as **DIFFA-2** (`arXiv:2601.23161`), which adopts **VRPO** originated by **LLaDA 1.5** (`arXiv:2505.19223`)—lack exact autoregressive token likelihoods and rely on absorbing-state continuous-time ELBOs with antithetic sampling. Complete derivations reside in **[Chapter 16 §16.3](16_continuous-and-diffusion-audio-lm.md#sec-16-3)** and **[Appendix C §22.2](22_appendix-advanced-math.md#sec-22-2)**.

---

<a name="sec-10-5"></a>

## 10.5 `[★★ Advanced]` Full-Duplex RL, Grounded Filtering, 2026 Post-RLVR Audio RLHF & Distributed Stability

> **Dual-Track Note**: This section targets researchers and systems engineers tackling full-duplex RL, grounded long-horizon reasoning, Post-RLVR generative reward models, and multi-GPU omni clusters. First-pass readers may jump straight to §10.6. Multi-node CLI commands for `ms-swift`, `verl-omni`, `TRL`, and `OpenRLHF` live in [HB-03](../codes/chapters/ch00/research_en/03_training_sft_and_rl_recipes.md) and [HB-07 Workshop 2](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md).

Pushing RL from single-turn QA and static TTS to **live full-duplex dialogue**, **open-ended multi-turn voice chat**, and **30B+ sparse MoE clusters** surfaces four obstacles: timing gradients eroding text IQ, shortcut text-surrogate reasoning, pure verifiable rules flattening models into robotic "answering machines," and heterogeneous audio heads deadlocking under ZeRO sharding. Below we unpack all four 2025–2026 breakthroughs.

<a name="sec-10-5-1"></a>

### 10.5.1 DuplexPO & FCDR Decoupling on Dynamics-Critical Windows

[Chapter 11](11_full-duplex-dialogue.md) formalizes the five full-duplex interaction states and barge-in dynamics. **WavReward** (`2505.09558`) scores dialogue quality, **ORISE** (COLM 2025) automates online labeling, and **Dual-Axis GRM** (`2604.14920`) separates content from timing. **Multi-Faceted Interactivity Alignment** (Ohashi et al., `arXiv:2606.11167`) targets pauses, turn-taking, backchannels and interruptions. To study the **Intelligence–Dynamics Trade-Off**, track both interaction and OpenBookQA or MMSU scores. Cross-system differences alone cannot establish that rewarding interruptions across all tokens harms reasoning.

**DuplexPO** (Li et al., `arXiv:2607.07148`) optimizes *when to speak* separately from *what to say*. The window limits which positions contribute directly to the policy loss. Updates to shared parameters can still affect other positions.

In a five-minute conversation, select **Dynamics-Critical Windows $W_i$** around turn boundaries, backchannels and user interruptions. DuplexPO computes the policy loss only on sampled tokens inside these windows. A KL term limits deviations from the rollout behavior policy. In Table 4, the SFT baseline and DuplexPO scored 72.2% and 73.7% on OpenBookQA, respectively, and 54.9% and 56.2% on MMSU.

> **Reading-Order Note**: Recommended after [Chapter 11 §11.1–§11.4](11_full-duplex-dialogue.md#sec-11-1). The self-contained card below lets numeric-order readers follow directly with zero forward jumps.
>
> **Self-Contained Full-Duplex 5-State & 4-Metric Micro-Card**
>
> - **5-state machine**: `IDLE` (silent standby), `LISTEN` (listening to user), `WAIT` (mid-utterance pause hold), `SPEAK` (system speaking), `DUAL` (overlapping listen-and-speak).
> - **Turn boundaries**: **TRP** (transition-relevance place) marks a natural syntactic/prosodic point to take the turn; **backchannel** ("uh-huh/okay", non-turn-taking) should keep system speech steady without stalling, whereas **barge-in** (user reclaims the floor) requires immediate yield.
> - **4 physical quantities entering `FCDR`**: onset offset frame error $\lvert e \rvert$ (deviation from the ideal take-over frame), post-barge-in tail frames $n_{\mathrm{tail}}$ (over-talk penalty), backchannel compliance $\mathrm{bc} \in \{0, 1\}$ (staying steady through "uh-huh"), and semantic coherence/chatter regularization $c$ (or $\mathrm{reg}$, blocking the "stay completely silent for zero tail" exploit).

**Four-Factor FCDR Decomposition (Equation Before Numbers)**: Inside $W_i$, the **Factorized Conversational Dynamics Reward (FCDR)** decomposes rollout $k$'s temporal credit into four orthogonal terms:

$$
R_{\mathrm{FCD}}^{(i,k)}
= \lambda_{\mathrm{on}}\, m_{\mathrm{on}}^{(i)}\, R_{\mathrm{on}}^{(i,k)}
+ \lambda_{\mathrm{bc}}\, m_{\mathrm{bc}}^{(i)}\, R_{\mathrm{bc}}^{(i,k)}
+ \lambda_{\mathrm{off}}\, m_{\mathrm{off}}^{(i)}\, R_{\mathrm{off}}^{(i,k)}
+ \lambda_{\mathrm{reg}}\, R_{\mathrm{reg}}^{(i,k)}
\tag{10-21}
$$

The three binary gates $(m_{\mathrm{on}}^{(i)}, m_{\mathrm{bc}}^{(i)}, m_{\mathrm{off}}^{(i)}) \in \{0, 1\}^3$ map conversational dynamics cleanly across three canonical events alongside the always-on chatter regularizer $R_{\mathrm{reg}}^{(i,k)}$: normal turn onset sets **`(1, 0, 0)`** to activate exponential onset reward $R_{\mathrm{on}}^{(i,k)}$ over lag $e_{i,k} = \Delta(\hat{g}_{i,k} - g_i)$; non-intrusive backchannels set **`(0, 1, 0)`** to activate $R_{\mathrm{bc}}^{(i,k)}$; user barge-ins set **`(0, 0, 1)`** (pure yield tail penalty $R_{\mathrm{off}}^{(i,k)}$) or **`(1, 0, 1)`** (yield plus resumption onset). Primary-source boundary: exact $(\lambda_{\mathrm{on}}, \lambda_{\mathrm{bc}}, \lambda_{\mathrm{off}}, \lambda_{\mathrm{reg}})$ and kernel bandwidths are `[not disclosed in paper]`; both the inline worked example below and `E10-15` use illustrative weights matching the published structure.

**Inline 12-Token Prose Worked Example**: Plugging Eq. `(10-21)` into an interruption window $W_i$ spanning steps `3, 4, 5` of a $T=12$-token reply (leaving 9 plain semantic steps outside), use $G = 4$ rollouts and active event gates $(m_{\mathrm{on}}, m_{\mathrm{bc}}, m_{\mathrm{off}}) = (1, 0, 1)$.

In the illustrative structure, onset reward is $R_{\mathrm{on}} = e^{-0.35|e|}$, tail penalty $R_{\mathrm{off}} = -n_{\mathrm{tail}}$, and chatter penalty $R_{\mathrm{reg}} = -c$, with weights `(1.0, 0.8, 0.5, 0.25)`. Across four rollouts with onset errors `[0, 2, 4, 7]`, stop-tail leaks `[0, 1, 3, 6]`, and chatter counts `[0, 0, 1, 2]`, Rollout 2 ($e = 2, n_{\mathrm{tail}} = 1, c = 0$) evaluates to:

$$
R_{\mathrm{FCD}}^{(i, 2)} = 1.0 \times e^{-0.35 \times 2} - 0.5 \times 1 - 0.25 \times 0 = 0.4966 - 0.5000 = \mathbf{-0.0034}
$$

Evaluating all four rollouts yields FCDR scores `[+1.0000, -0.0034, -1.5034, -3.4137]` and population-standardized (`ddof=0`) clipped advantages `[+1.1902, +0.5871, -0.3145, -1.4628]`, while surrogate derivatives on all 9 outside semantic tokens equal exact **`0.0`**.

> **Parameter Isolation Note (12-Token Prose Example vs. `E10-15` 10-Token CLI)**: The walkthrough above is the **12-token inline prose toy example** ($T=12$, $\lvert e\rvert=[0, 2, 4, 7]$, $n_{\mathrm{tail}}=[0, 1, 3, 6]$, `ddof=0` advantages `[+1.1902, +0.5871, -0.3145, -1.4628]`). By contrast, **`E10-15` is a standalone 10-token CLI verification setup** ($T=10$, window indices $\{2, 3, 4\}$, $\lvert e\rvert=[0, 1, 3, 6]$, $n_{\mathrm{tail}}=[0, 1, 4, 8]$, `ddof=0` advantages `[+1.0881, +0.7066, -0.3031, -1.4916]`, clipped policy gradient norm `0.08571`). Do not mix parameters across the two.

Equation (10-22) illustrates this update using the rollout behavior policy as the reference. Group-normalized advantages clip to $[-5, 5]$ to tame long-tail outliers, and policy updates sum strictly over $t \in W_i$:

$$
\begin{aligned}
&A_{i,k} = \operatorname{clip}\!\left(\frac{R_{\mathrm{FCD}}^{(i,k)} - \mu_i}{\sigma_i + \delta},\; -5,\; 5\right), \\
&\mathcal{J}_{\mathrm{DuplexPO}}(\theta) = \mathbb{E}_{W_i}\!\Biggl[
\frac{1}{G}\sum_{k=1}^{G}\frac{1}{|y_{i,k}|}\sum_{t \in W_i}
\min\!\Bigl(\rho_{i,k,t}(\theta) A_{i,k}, \\
&\qquad\qquad \operatorname{clip}\!\left(\rho_{i,k,t}(\theta), 1-\varepsilon, 1+\varepsilon\right) A_{i,k}\Bigr)
- \beta_{\mathrm{KL}}\, D_{\mathrm{KL}}\!\left(\pi_\theta \,\|\, \pi_{\mathrm{ref}}\right)
\Biggr]
\end{aligned}
\tag{10-22}
$$

Equation `(10-22)` guarantees an exact algebraic invariant: for every outside semantic token $t \notin W_i$, the surrogate derivative is strictly zero. Experiment `E10-15` confirms exact `0.0` outside-window semantic gradient leakage versus `0.08571` in-window gradient norm.

Two subtle mechanics govern stability: first, dividing by full reply length $|y_{i,k}|$ rather than window length $|W_i|$ scales timing gradients by the occupancy ratio $|W_i|/|y_{i,k}|$ (gentler timing steps on long replies, whereas normalizing by $|W_i|$ stays length-invariant); second, global KL across the full sequence acts as an **anti-drift anchor** countering indirect shared-parameter drift outside $W_i$—e.g., at an outside binary prediction $p=0.8, q=0.5$, unit-weight KL supplies a restoring logit derivative $p(1-p)\ln 4 = 0.16\ln 4$.

Table 2 in `arXiv:2607.07148` reports Fisher yield rates of 98.7% for full turns and 100% for backchannels with DuplexPO. Full-Duplex-Bench v3 measures whether the agent yields before the user resumes speaking. Table 3 reports 100% on that metric. In `E10-15`'s simulation, naive global RL lifts yielding from `76.0%` to `97.09%` while dragging reasoning down to `69.08%`, whereas DuplexPO reaches **`99.38%`** yielding and **`78.12%`** reasoning retention (**`+9.04`** percentage points saved).


![Figure 58 Simulated yield and reasoning retention with a critical-window mask](../figures_en/fig58_ch11_duplexpo_fcdr_pareto.png)

> **Three-Step Figure Guide (Figure 58)**:
>
> 1. **Panel (a) is a simulation.** Yield starts at 76.0%. Global updates end near 97.1% yield and 69.1% reasoning retention. Windowed updates end near 99.4% and 78.1%. Initial reasoning retention is 78.4% in the illustration and 78.5% in `E10-15`. These scores illustrate an assumed trade-off. See the start of this section for the paper’s OpenBookQA and MMSU results.
> 2. **Panel (b).** At 12.5 Hz, 4.8 seconds give 60 frames. The mask indicates which frames enter the surrogate objective directly. Global updates include all 60 frames. Even a selected frame’s gradient depends on advantage and clipping.
> 3. **Find the interruption at 2.56 seconds.** Windowed updates select eight nearby frames spanning 640 ms. The surrogate derivative with respect to each outside log probability is zero. Shared weights and the global KL term can still change outputs at other positions.

> **Failure boundary.** Shift the window in either direction and check whether it still covers the interruption onset. Evaluate derivatives at the original semantic positions. When the window misses the event, a zero derivative outside it says little about timing quality.

<a name="sec-10-5-2"></a>

### 10.5.2 MGRD Acoustic-Grounding Rejection Filtering & Iterative Distillation

Chapter 7 §7.4 diagnosed "Inverted Scaling" in audio chains of thought via attention dilution, where models turn `<think>` traces into audio-blind **Surrogate Text Thinking (STT)**. At the training level, **Step-Audio-R1** (`arXiv:2511.15848`) fixes this directly through **Modality-Grounded Reasoning Distillation (MGRD)**.

Why does standard accuracy-only GRPO fail against text surrogates? On four-way multiple-choice audio QA or guessable scenarios, an audio-blind trace that guesses the right letter still receives **full positive advantage**, actively reinforcing "ignore the audio, guess from text" shortcuts. MGRD seals that loophole with two coupled gates:

$$
\begin{aligned}
R_{\mathrm{MGRD}}(y_j \mid \mathbf{X}_a, y^*)
&= r_{\mathrm{acc}}(y_{\mathrm{ans}, j}, y^*)
 + \lambda_g\, r_{\mathrm{ground}}(y_{\mathrm{think}, j}, \mathbf{X}_a)
 + \lambda_{\mathrm{fmt}}\, r_{\mathrm{fmt}}(y_j), \\
\mathcal{D}_{\mathrm{ATT}}^{(m)}
&= \left\{(\mathbf{X}_a, \mathbf{X}_p, y_j) \;\middle|\; r_{\mathrm{acc}} = 1 \;\land\; r_{\mathrm{fmt}} = 1 \;\land\; r_{\mathrm{ground}}(y_{\mathrm{think}, j}, \mathbf{X}_a) \ge \theta_g \right\}
\end{aligned}
\tag{10-23}
$$

MGRD cycles through four iterative steps: cold-start SFT, rollout sampling with Eq. `(10-23)` acoustic-grounding rejection filtering at outer round $m = 1,\dots,M$, self-distillation SFT on accepted grounded traces $\mathcal{D}_{\mathrm{ATT}}^{(m)}$, and composite-reward GRPO.

Step-Audio-R1 ablations also prove that strict `<think>...</think>` formatting reward $r_{\mathrm{fmt}}$ is mandatory to prevent reasoning-length collapse across rounds. Primary-source boundary: exact $\lambda_g$ and outer iteration count $M$ are `[not disclosed in paper]`.

To make the contrast between audio-blind **Surrogate Text Thinking (STT)** and genuine **Acoustic-Anchored Thinking (ATT)** concrete, consider a sarcastic recording where the speaker drawls *"Great!"* over a brief scoff and distant siren:

- **Text-Shortcut Trace (STT, rejected by MGRD)**: `<think>The transcript says "Great!", which lexically expresses positive praise, so the sentiment is positive...</think>`—even if it guesses the multiple-choice answer by luck, it never listened to the audio.
- **Acoustic-Anchored Trace (ATT, passed by MGRD)**: `<think>Between 0.8 and 1.4 s, the vowel in "Great" drops abnormally in pitch and stretches into a drawl followed by a short scoff, clashing with the literal words—true intent is sarcastic.</think>`

How is acoustic grounding $r_{\mathrm{ground}}(y_{\mathrm{think}, j}, \mathbf{X}_a)$ scored automatically? Two complementary checks work together: an acoustic evidence verifier checks whether cited timestamps, pitch shifts, pauses, or sound events match measured waveform cues; and a **counterfactual audio-masking test** blanks out $\mathbf{X}_a$ leaving only text—if the trace still reaches the same conclusion effortlessly, it relied on a text shortcut rather than physical sound.

Experiment `E10-16` compares both methods across 8 rollouts (3 genuinely grounded correct traces, 2 lucky ungrounded text-surrogate guesses, and 3 wrong traces):

- **Naive accuracy-only GRPO**: Retains all 5 correct traces (mean grounding only `0.5900`) and hands the 2 ungrounded shortcuts an identical **`+0.7746`** positive advantage.
- **MGRD filtering + composite reward**: Rejects both shortcuts cleanly, lifting distilled corpus grounding to **`0.8500`**, while at $\lambda_g = 0.60$ steering dominant GRPO advantage **`+0.9884`** onto grounded reasoning and halving shortcut advantage to **`+0.3565`**.

One can solve for `E10-16`'s **exact operating window** in closed form: group mean reward is $\mu_R = 0.80 + 0.50\lambda_g$, the two shortcuts average $1.20 + 0.20\lambda_g$, and the high-grounding wrong trace ($r_{\mathrm{acc}}=0, r_{\mathrm{ground}}=0.60$) scores $0.20 + 0.60\lambda_g$. Pushing shortcut advantage strictly negative demands $1.20 + 0.20\lambda_g < 0.80 + 0.50\lambda_g \iff \lambda_g > 4/3 \approx \mathbf{1.33}$ (at $\lambda_g = 1.50$, shortcut mean advantage flips to **`-0.0611`** while grounded traces climb to `+1.1297`); keeping the high-grounding wrong trace below lucky correct shortcuts demands $0.20 + 0.60\lambda_g < 1.20 + 0.20\lambda_g \iff \lambda_g < \mathbf{2.50}$. MGRD therefore operates cleanly inside **`1.33 < λ_g < 2.50`**.

![Figure 124: Dual-axis gradient gating comparing DuplexPO frame-level window masking (m_t) against trajectory-level acoustic-judge gating (w_i) in an RLVR loop](../figures_en/fig124_concept_duplexpo_mgrd_windows.png)

> **Three-Step Figure Guide (Figure 124)**:
>
> 1. **Frame mask in panel (a).** The rows show the user, the system, and the FCDR mask. Around the interruption and the system’s `<sil>` response, $m_t=1$. Other positions have $m_t=0$ and make no direct contribution to this policy term.
> 2. **Follow panel `(b)`'s trajectory-level acoustic-judge gate ($w_i \in \{0,1\}$) and RLVR loop**: Group rollouts $y_1\dots y_4$ pass in parallel through the objective RLVR verifier ($r_i \in \{0,1\}$) and counterfactual audio-stripping judge ($w_i \in \{0,1\}$), discarding text shortcut $y_1$ ($w_1=0$) and zero-variance group $y_4$ while updating on grounded $y_2, y_3$ (for the sarcasm trace see [Chapter 7 Figure 111](07_audio-understanding-reasoning.md#sec-7-4-2)).
> 3. **Combined update at lower right.** Multiplying trajectory weight $w_i$ and frame mask $m_t$ gives $\nabla_\theta J \propto \frac{1}{G}\sum_i w_i \hat{A}_i \sum_t m_t \nabla_\theta \ln \pi_\theta(y_{i,t})$. This selects contributions to the sum. Compare outputs on matched questions before and after training to check whether shared parameters changed semantic performance.

<a name="sec-10-5-3"></a>

### 10.5.3 The 2026 Post-RLVR Shift: From the "Verifiable Reward Trap" to Rubric Audio RLHF

Inspired by text math reasoning, 2025 audio post-training bet heavily on rule-based Reinforcement Learning with Verifiable Rewards (RLVR). Two landmark empirical studies from late 2025 and 2026 redrew the limits of pure RLVR for speech.

First, **Omni-R1** (Rouditchenko et al., `arXiv:2505.09439`) ran a striking ablation: fine-tuning an audio LLM via **text-only GRPO** without any audio input still yielded substantial gains on audio multiple-choice benchmarks. This proved that pure MCQ RLVR gains can largely reflect text-formatting polish and option-elimination priors rather than deeper acoustic perception.

Next, **Step-Audio-R1.5** (Zhang et al., `arXiv:2604.25719`, 32B closed weights—distinct from Dual-Brain streaming `Step-Audio-R1.1` and open `Step-Audio-R1`) diagnosed the **"Verifiable Reward Trap."**

Optimizing aggressively against closed-form verifiers (MCQ letters, discrete labels, or bare WER) compresses rich, continuous human speech into rigid text outputs. Models top objective leaderboards yet degrade into stiff **"answering machines"** lacking prosodic flow, emotional continuity, and multi-turn conversational immersion.

Frontier 2026 pipelines escaped this trap by pivoting toward **Post-RLVR Rubric Audio RLHF and a three-pillar post-training stack**:

1. **Rubric-Based Generative-RM Audio RLHF (`Step-Audio-R1.5`, Text-Output `AQTA`)**: Operating in audio-in / text-out (`AQTA`, `arXiv:2604.25719`) mode, a rubric-guided generative reward model scores acoustic correctness, multi-turn empathy, and conversational text phrasing (`R1.5` itself emits text rather than speech waveforms). `Step-Audio-R1.5` attains a **`77.97`** 8-benchmark average—including **`79.03` on `MMSU`**, **`98.30` on `Big Bench Audio`**, **`77.90` on `MMAU`**, and **`41.15`** on **Audio MultiChallenge** (`arXiv:2512.14865`).
2. **Task-specific acoustic RLHF and multi-token decoding**. **StepAudio 2.5** (Lin et al., `arXiv:2605.23463`) shares an audio-language backbone. ASR uses verifiable multi-token decoding to improve transcription efficiency. TTS combines preference-based RLHF with contextual supervision. Realtime dialogue uses a generative reward model and interaction criteria.
3. **The 2026 Audio Post-Training Triad**: Production stacks combine three engines—**RLVR (`DAPO` / `GSPO` / `MGRD`)** for objective localization, reasoning, and tool accuracy; **Rubric Generative-RM Audio RLHF** for empathetic text replies (`R1.5`) and live vocal prosody (`StepAudio 2.5`); and **`DiffRO` / `Flow-GRPO` / `DMOSpeech 2`** for direct token and flow waveform fidelity.

What does a practical **Spoken Output Rubric** (for speech-emitting branches such as `StepAudio 2.5` Realtime) look like? Below is a four-axis acoustic scorecard for an anxious user saying *"I have an exam tomorrow and I'm too stressed to sleep"*:

| Spoken Rubric Axis | High-Score Behavior (Reward `+1`) | "Answering-Machine" Failure (Penalty `-1`) |
|---|---|---|
| **1. Acoustic Empathy & Pacing** | Slightly slower, warm tone opening with genuine emotional reassurance | Cold newscaster cadence racing through a textbook stress checklist |
| **2. Spoken Conciseness** | Fits within `20–25 s` using natural short breath-phrased sentences | Recites "First, second, third..." for ninety uninterrupted seconds |
| **3. Actionable Micro-Step** | Offers 1–2 immediate actions (box breathing or locking key notes) | Generic platitudes or off-topic factual trivia |
| **4. Zero Text / Robotic Artifacts** | No vocalized Markdown symbols and no mechanical catchphrase loops | Reads asterisks/colons aloud or lapses into robotic syllable drawl |

<a name="sec-10-5-4"></a>

### 10.5.4 MoE Expert Parallelism (EP), DeepSpeed ZeRO-2/3 Audio-Head Boundaries & VRAM Budgets

Deploying these algorithms on multi-GPU clusters requires accounting for four systems realities driven by **audio sequence inflation** and **heterogeneous multimodal heads**:

1. **Frame rate sets the long-context VRAM floor**: Compared to `~3.5 tok/s` text, raw `50 Hz` encoders emit `30,000` tokens per 10 minutes; `25 Hz` (CosyVoice / Step-Audio) emits `15,000`; `12.5 Hz` (Mimi / GLM-4-Voice / Kimi-Audio / Qwen3-Omni AuT) compresses to `7,500`; `6.25 Hz` patching (MiMo-Audio) drops to `3,750`. Long-window jobs require FlashAttention `varlen` packing plus activation checkpointing.
2. **BF16 stability & mixed-precision AdamW VRAM breakdown**: Deep Conformers, log-Mel normalization, Gumbel-Softmax, and Schulman KL exponentials overflow FP16 scaling into NaNs readily, making **`bfloat16`** compute with **`fp32`** optimizer states the industry standard. Where do the **`16 bytes/param`** come from, and what does each ZeRO stage shard? Breaking down the ledger makes it unmistakable:

    | Stored State | Precision & Bytes/Param | ZeRO-0 (None) | ZeRO-1 (Opt) | ZeRO-2 (Opt+Grad) | ZeRO-3 (All) |
    |---|---:|---|---|---|---|
    | **Forward Weights** | BF16 · **`2 B`** | Full | Full | Full | Sharded $1/P_{\mathrm{DP}}$ |
    | **Backward Gradients** | BF16 · **`2 B`** | Full | Full | Sharded $1/P_{\mathrm{DP}}$ | Sharded $1/P_{\mathrm{DP}}$ |
    | **FP32 Master + Adam $m, v$** | FP32 · `4+4+4 = 12 B` | Full | Sharded $1/P_{\mathrm{DP}}$ | Sharded $1/P_{\mathrm{DP}}$ | Sharded $1/P_{\mathrm{DP}}$ |
    | **Per-Param GPU Total** | **`16 B` total** | `16` | `4 + 12/P` | `2 + 14/P` | `16/P` |

    Given total parameters $N$, data parallelism $P_{\mathrm{DP}}$, expert parallelism $P_{\mathrm{EP}}$, and expert share $f_{\mathrm{exp}}$, local parameter count is $N_{\mathrm{loc}} = N(1 - f_{\mathrm{exp}} + f_{\mathrm{exp}}/P_{\mathrm{EP}})$.

    In checkpointed activation Eq. `(10-24)`, **$2 L_{\mathrm{lyr}}$** stores one BF16 input boundary tensor per layer (`2 B × L`), while **`34`** approximates the transient peak bytes needed to recompute one Transformer block's attention, FFN, and norm activations during backprop (see Chapter 13 and Megatron activation accounting):

    $$
    M_{\mathrm{static}}(z) = \frac{1}{2^{30}}
    \begin{cases}
    16 N_{\mathrm{loc}}, & z = 0 \\
    \left(4 + \frac{12}{P_{\mathrm{DP}}}\right) N_{\mathrm{loc}}, & z = 1 \\
    \left(2 + \frac{14}{P_{\mathrm{DP}}}\right) N_{\mathrm{loc}}, & z = 2 \\
    \frac{16}{P_{\mathrm{DP}}} N_{\mathrm{loc}}, & z = 3
    \end{cases}
    \ (\mathrm{GiB}), \qquad
    M_{\mathrm{act}}^{\mathrm{ckpt}} \approx \frac{B\, S\, d_{\mathrm{model}}\,(2 L_{\mathrm{lyr}} + 34)}{2^{30}}\ (\mathrm{GiB})
    \tag{10-24}
    $$

    For LoRA with frozen BF16 base weights (`2 B`/param) and trainable adapter fraction $f_{\mathrm{lora}}$ carrying `2 B` gradients plus `12 B` FP32 AdamW states (`14 B`), static VRAM simplifies to $M_{\mathrm{static}}^{\mathrm{LoRA}} = \frac{(2 + 14 f_{\mathrm{lora}}) N_{\mathrm{loc}}}{2^{30}}\ (\mathrm{GiB})$. At 7B and $f_{\mathrm{lora}} = 0.015$, static memory equals $(2 + 14\times 0.015)\times 7\times 10^9 / 2^{30} = \mathbf{14.41\ \mathrm{GiB}}$, plus `3.06 GiB` checkpointed 8K activations for **`17.47 GiB`** total. Experiment `E10-17` audits per-GPU VRAM at `S=8192` with activation checkpointing for dense 7B and sparse 30B-A3B MoE (strictly separating decimal GB vs. binary GiB per `N7`):

    | Model & Parallel Layout (`E10-17`, `S=8192` + Ckpt) | Static + Activation VRAM / GPU (GiB) | Hardware Tier & Systems Notes |
    |---|---:|---|
    | 7B full-param 1×GPU ZeRO-0 (static floor `104.31 GiB` / `112.0 GB`) | `107.37 GiB` | Includes `3.06 GiB` activations; exceeds single `80 GiB` H100/A100 |
    | 7B full-param 4×GPU ZeRO-2 | `38.92 GiB` | Fits `4×48/80 GiB` comfortably; **safe with Talker audio heads** |
    | 7B full-param 4×GPU ZeRO-3 | `29.14 GiB` | Saves `~9.8 GiB` weight VRAM; guard against Talker gather deadlocks |
    | 7B BF16 LoRA 1×GPU (`1.5%` trainable) | `17.47 GiB` | Runs audio SFT & lightweight alignment on one `24 GiB` consumer GPU |
    | 30B-A3B MoE (48L, `88%` experts) 8×GPU `EP=4` + `DP=2` ZeRO-2 | `87.53 GiB` | Simplified $P_{\mathrm{DP}}=2$ sharding; sharding non-experts across all 8 GPUs saves `~17.6 GiB` |

3. **DeepSpeed ZeRO-2 vs. ZeRO-3 Audio-Head Compatibility & Megatron EP**: Official `ms-swift` recipes for Qwen2.5/3-Omni expose one sharp systems boundary: under **DeepSpeed ZeRO-3** full parameter sharding, conditional branching or dynamic Talker execution can trigger cross-rank all-gather deadlocks or gradient mismatches. Thinker-only training under ZeRO-3 or Megatron-Core therefore mandates `ENABLE_AUDIO_OUTPUT=0`; joint Thinker+Talker tuning should default to **DeepSpeed ZeRO-2** or Megatron-Core with expert parallelism `EP`, grouped GEMM, and sequence parallelism.
4. **Differential Cross-Modal Learning Rates & Global Grad-Norm Clipping**: Why cannot every module share one learning rate? Picture loss curvature (Hessian $H$): a freshly initialized audio projector sits in a **wide shallow bowl** ($H = 4$) needing large steps, whereas a trillion-token pretrained LLM sits inside a **steep narrow canyon** ($H = 180$) whose stability ceiling is $\eta < 2 / H = 0.011$—any larger step vaults across the canyon wall and diverges exponentially! In `E10-18` (initial loss `47.6250`), a uniform `0.08` LR sends max LLM step to `3.24e+44`, whereas differential LRs (e.g., MiMo-Audio `2e-4` projector vs. `3e-5` LLM) plus global norm clipping (7 clip events, max LLM step `0.0367`) converge smoothly to **`0.0003`** in 40 steps.

The table below maps major 2025–2026 open audio/omni training stacks; full multi-GPU YAML recipes live in [HB-03](../codes/chapters/ch00/research_en/03_training_sft_and_rl_recipes.md), and the 500-clip bilingual `ms-swift` LoRA capstone lives in [HB-07 Workshop 2](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md):

| Training Framework | Core Role & Native Audio/Omni Coverage | Primary Training & RL Features | Selection Boundary |
|---|---|---|---|
| **`ms-swift`** | All-round leader; native support for Qwen2-Audio, Qwen2.5/3-Omni, MiniCPM-o | SFT, LoRA, DPO, GRPO/GSPO/DAPO/SAPO, Megatron EP | Fastest omni SFT & RL path; set `ENABLE_AUDIO_OUTPUT=0` on ZeRO-3 |
| **`verl` / `verl-omni`** | Multi-node distributed RL engine (FSDP + vLLM/SGLang hybrid rollouts) | High-throughput GRPO, GSPO, DAPO, AV RL | Top choice when online rollout throughput bottlenecks multi-node RLVR |
| **`TRL` / `OpenRLHF`** | Hugging Face post-training library & Ray+vLLM distributed RLHF engine | `Dr. GRPO`/`DAPO` loss plugins, Rubric Gen-RM Audio RLHF | Fast mid-scale ablations (TRL) & 30B+ Generative-RM RLHF (OpenRLHF) |
| **`Lhotse` + `NVIDIA NeMo`** | Industrial speech data layer (`Shar`, `DynamicCutSampler`) & SALM training | Million-hour bucketing, resumable state, Megatron scale | Foundation for ultra-scale ASR/SpeechLM data pipelines |
| **`Amphion` / `CosyVoice`** | Speech/music generation, codecs, and `Emilia-Pipe` curation | 6-stage wild curation, flow-matching TTS, DiffRO | Top toolkit for TTS corpus building & differentiable token RL |
| **`SLAM-LLM` / `ESPnet` / `LLaMA-Factory`** | Modular academic SpeechLM suites & low-friction YAML single-GPU tuning | Fast encoder+adapter ablations, single-GPU LoRA/QLoRA/DPO | Small/mid-compute research & rapid voice prototyping |

---

<a name="sec-10-6"></a>

## 10.6 Failure Boundaries, Engineering Selection Matrix & 18 Zero-GPU Exercises (`E10-01` – `E10-18`)

<a name="sec-10-6-1"></a>

### 10.6.1 Falsifiable Failure-Boundary Ledger

Before launching multimodal SFT, preference optimization, or audio RL at cluster scale, audit these ten falsifiable failure boundaries:

1. **Text replay and forgetting.** Compare replay ratios and parameter isolation at equal update counts. Report changes in mathematics, instruction following, and audio tasks separately. The forgetting rates in `E10-02` serve the simulation.
2. **Repeated exposure in a small domain.** Combine budget and sampling probability to estimate passes. If exposure rises and held-out performance falls, check for shared templates across training and test data.
3. **Unmasked sequence packing leaks speaker timbre**: Concatenating audio dialogues without block-diagonal `cu_seqlens` masks and position resets bleeds preceding voices and noise floors into the active utterance.
4. **High DNSMOS gates**. Figure 54 retains 6.95% of duration at 3.9 and 4.15% at 4.0. Check diversity separately by voice and emotion.
5. **DPO length risk**. A negative margin indicates a current ranking error. Check post-training duration distributions on matched content at different speaking rates.
6. **GRPO ties**. Ties zero the surrogate derivative. The total gradient also depends on KL.
7. **Proxy risk**. WER may miss robotic drawl. Check human listening scores separately.
8. **Sparse MoE ratio spikes and GSPO clipping.** Check whether routing changes produce token-level spikes. In the long-sequence example above, compare the joint ratios corresponding to $\varepsilon=0.2$ and $\varepsilon=4\times 10^{-4}$ alongside the averaged ratios.
9. **Low temperatures and distributed training.** Monitor gradient variance and clipping frequency at low temperatures. Under ZeRO-3 check that ranks execute the same audio output branches so their collective operations stay in order.
10. **Pure RLVR "answering-machine" trap & noisy Flow-GRPO SDE**: Over-optimizing closed-form RLVR in open spoken chat strips prosody and empathy via the Verifiable Reward Trap; excessive SDE noise in Flow-GRPO degrades high-frequency acoustic fidelity.

<a name="sec-10-6-2"></a>

### 10.6.2 Engineering Selection Matrix: SFT, Alignment, RL & Distributed Stacks

| Scenario & Primary Constraint | Recommended Starting Path | Critical Configuration & Guardrails | Cross-Chapter & Handbook Links |
|---|---|---|---|
| **Zero-regression speech SFT (small/mid GPU)** | Frozen LLM + MoLoRA (Phi-4-Multimodal) or self-distillation (DiVA / DeSTA2.5 / SALAD) | Bypass audio adapters on text paths; audit forgetting via `IFEval-Audio`/`Speech-IFEval` | Ch. 9 §9.1; `HB-03`; `HB-07` Workshop 2 |
| **Native omni pretraining & wild data curation** | 5-stage curriculum + 4-layer CI license gate + acoustic MinHash + `~50%` text replay | Full scaling laws, curation funnels, A/V sync, and collapse defenses live in Chapter 9 | **Chapter 9 (full)**; `HB-06 §1A` |
| **Offline TTS & expressive dialogue alignment** | SimPO (wide duration spread / VRAM saving), KTO/TKTO (unpaired logs), or `UltraVoice` | Audit length ratios against rushed speech; distinguish SimPO vs. `SimEvolve` (originally `SimPOTrans`) | Ch. 6 4D reward interface |
| **Discrete or flow-matching TTS online RL** | Discrete tokens: **DiffRO**; continuous flow: **Flow-GRPO / DanceGRPO / DMOSpeech 2** | Hold DiffRO $T_g \in [0.5, 1.0]$; bound Flow-GRPO SDE noise; audit real vocoder waveforms | Ch. 3 FSQ/RVQ; Ch. 6 CFM; [App. C §22.1](22_appendix-advanced-math.md#sec-22-1) |
| **Dense/MoE audio reasoning & full-duplex RL** | Dense: **GRPO / DAPO / Dr. GRPO**; MoE: **GSPO / SAPO / CISPO**; CoT: **MGRD**; duplex: **DuplexPO** | GSPO $\varepsilon \approx 4\times 10^{-4}$; DAPO dynamic filter & Clip-Higher; lock DuplexPO $W_i$ | Ch. 7 CoT; [Ch. 11](11_full-duplex-dialogue.md) duplex; [HB-03](../codes/chapters/ch00/research_en/03_training_sft_and_rl_recipes.md) |
| **Open multi-turn natural spoken dialogue** | **Post-RLVR Triad**: RLVR for objective accuracy + **Rubric Gen-RM Audio RLHF** (`Step-Audio-R1.5` / `StepAudio 2.5`) | Avoid closed-form "answering-machine" degradation; audit on `Audio MultiChallenge` | [HB-03](../codes/chapters/ch00/research_en/03_training_sft_and_rl_recipes.md) §2.6/§3.2; `TRL`/`OpenRLHF` |
| **Masked discrete diffusion audio LM alignment** | **VRPO** (origin `LLaDA 1.5`; audio `DIFFA-2`) | Sole home in [Ch. 16 §16.3](16_continuous-and-diffusion-audio-lm.md#sec-16-3) & [App. C §22.2](22_appendix-advanced-math.md#sec-22-2); do not apply AR exact likelihoods | [Ch. 16 §16.3](16_continuous-and-diffusion-audio-lm.md#sec-16-3); [App. C §22.2](22_appendix-advanced-math.md#sec-22-2) |

<a name="sec-10-6-3"></a>

### 10.6.3 18 Zero-GPU Hands-On Exercises (`E10-01` – `E10-18`)

Run the command below from the repository root to deterministically reproduce all 18 experiments in **`~0.19 s`** on a standard laptop CPU. Pure-NumPy kernels reside in [`data_curriculum_mixer.py`](../codes/chapters/ch10/core/data_curriculum_mixer.py) and [`grpo_dpo_diffro_toy.py`](../codes/chapters/ch10/core/grpo_dpo_diffro_toy.py), driven by [`chapter10_experiments.py`](../codes/chapters/ch10/chapter10_experiments.py); pair with interactive **[Browser Lab 5](../assets/readme/lab/lab05_grpo_diffro_alignment.html?lang=en)** and listening diagnostics in [`ch10/audio/MANIFEST.json`](../codes/chapters/ch10/audio/MANIFEST.json):

```bash
.venv/bin/python -m codes.chapters.ch10.chapter10_experiments --lang en
```

All 18 exercises follow a **T1–T4 four-tier roadmap** aligned 1:1 with the chapter's dual-track structure:

| Exercise Tier | Exercise IDs | Chapter Section | Target Skills & Prerequisites |
|---|---|---|---|
| **T1 Warm-Up** | `E10-01`–`E10-05` | §10.1, §10.2.1 | Master temperature mixing, text-replay dynamics, five anti-forgetting defenses & Emilia curation funnel |
| **T2 Hand Math** | `E10-06`–`E10-10` | §10.2.2–§10.3 | Compute multi-stream masks, `varlen` packing, DPO duration bias, SimPO invariance & KTO loss aversion |
| **T3 Mechanism** | `E10-11`–`E10-14` | §10.4 (paired w/ Lab 5) | Diagnose GRPO zero-variance collapse, WER reward hacking, GSPO MoE jitter & DiffRO temperature sweep |
| **T4 Frontier & Systems** | `E10-15`–`E10-18` | §10.5 `[★★ Advanced]` | Master DuplexPO key-window surgery, MGRD acoustic grounding, MoE ZeRO-2/3 VRAM & differential LRs |

> **Study Workflow**: Estimate the key numbers or predict the parameter perturbation before expanding `💡 Hint`, `🔑 Key Step`, and `✅ Final Answer`, then cross-check with `chapter10_experiments.py` and [Lab 5](../assets/readme/lab/lab05_grpo_diffro_alignment.html?lang=en).

<a id="e10-01"></a>

#### E10-01: `[T1 Warm-Up]` Temperature-Scaled Multi-Domain Mixing and Rare-Dialect Limits

Using the temperature-scaled sampling law $p_d \propto N_d^{1/T_{\mathrm{mix}}}$ from Eqs. `(10-2)`–`(10-3)`, solve two mixing problems:

1. For the two-domain hand example $N = [100, 1]$ at $T_{\mathrm{mix}} = 2$, compute the low-resource domain's sampling share and relative oversampling boost;
2. For a four-domain pretraining corpus (text $2600\ \mathrm{B}$, speech $1800\ \mathrm{B}$, general audio $400\ \mathrm{B}$, rare dialect $50\ \mathrm{B}$ tokens), compute dialect share and boost across $T_{\mathrm{mix}} \in \{1, 2, 5\}$, plus the $L_1$ distance to uniform at $T_{\mathrm{mix}} = 1000$.

**Try Changing Parameters**: Set $T_{\mathrm{mix}} = 0.5$ inside `temperature_scaled_mix()` and predict whether rare-dialect sampling share expands or shrinks further.

<details>
<summary>💡 Hint</summary>

1. **Subtract $\ln N_{\max}$ before exponentiating**: Computing $2600^{1/T_{\mathrm{mix}}}$ in log-space via Softmax avoids trillion-token floating-point overflow while staying mathematically exact.
2. **Boost definition**: Oversampling boost $\kappa_d$ divides temperature-scaled share $p_d(T_{\mathrm{mix}})$ by natural share $p_d(1)$, not by uniform $1/D$.

</details>

<details>
<summary>🔑 Key Step</summary>

On the two-domain example, square-root scaling gives unnormalized weights $[100^{1/2}, 1^{1/2}] = [10, 1]$, so the small domain's share is $1 / 11 = 0.090909$. Relative to its natural share $1 / 101$, the oversampling boost is $(1/11)/(1/101) = 101 / 11 = 9.181818\times$.

</details>

<details>
<summary>✅ Final Answer</summary>

Across the $4850\ \mathrm{B}$-token four-domain corpus, rare-dialect allocation evolves as follows:

| Mixing Temperature $T_{\mathrm{mix}}$ | Rare-Dialect Share $p_4$ | Relative Oversampling Boost $\kappa_4$ |
|---:|---:|---:|
| $1.0$ (natural) | $1.031\%$ | $1.0000\times$ |
| $2.0$ | $5.869\%$ | $5.6926\times$ |
| $5.0$ | $14.777\%$ | $14.3336\times$ |

At $T_{\mathrm{mix}} = 1000$, the sampling weights collapse toward uniform $[0.25, 0.25, 0.25, 0.25]$ with an $L_1$ error of just $0.001364$.

</details>

<a id="e10-02"></a>

#### E10-02: `[T1 Warm-Up]` Voice-Tax Text-Replay Dynamics and the Pareto Knee

Evaluate the closed-form continual-pretraining ODE in Eqs. `(10-4)`–`(10-5)` with base text accuracy $0.78$, forgetting floor $0.30$, audio ceiling $0.86$, rates $\gamma_f = 0.0024$, $\gamma_r = 0.0060$, $\gamma_a = 0.0048$, and $S = 1000$ steps. Compute text accuracy, voice-tax drop, and audio accuracy at text-replay ratios $\rho \in \{0, 0.50, 1.0\}$, then locate the optimal ratio $\rho^*$ maximizing the bimodal harmonic mean.

**Try Changing Parameters**: Extend $S$ to `5000` steps in `voice_tax_replay_retention()` and observe how closely $\rho = 0$ text accuracy approaches the `0.30` forgetting floor.

<details>
<summary>💡 Hint</summary>

1. **Normalized floor $r_{\min}$**: Convert $r_{\min} = 0.30 / 0.78 \approx 0.3846$ first, solve for $r_{\mathrm{txt}}(S)$, and multiply back by $\mathrm{Acc}_{\mathrm{base}} = 0.78$.
2. **Harmonic mean penalizes imbalance**: $2ab/(a+b)$ collapses strictly to `0` whenever either modality hits `0` (such as audio at $\rho = 1$).

</details>

<details>
<summary>🔑 Key Step</summary>

With total relaxation rate $\lambda_{\mathrm{tot}} = \gamma_f(1 - \rho) + \gamma_r \rho$ evaluated at $S = 1000$, Eqs. `(10-4)`–`(10-5)` produce three clear regimes:

| Text Replay Ratio $\rho$ | Text Accuracy | Voice-Tax Drop | Audio Accuracy | Qualitative Regime |
|---:|---:|---:|---:|---|
| $0.00$ (audio-only) | $0.3435$ | $0.4365$ | $0.8529$ | Severe catastrophic forgetting |
| $0.50$ (balanced) | $0.6449$ | $0.1351$ | $0.7820$ | Balanced bimodal retention |
| $1.00$ (text-only) | $0.7800$ | $0.0000$ | $0.0000$ | Zero forgetting, zero audio |

</details>

<details>
<summary>✅ Final Answer</summary>

Scanning $\rho \in [0, 1]$ at $0.01$ resolution places the harmonic-mean optimum at $\rho^* = 0.55$, attaining a joint score of $0.7086$.

</details>

<a id="e10-03"></a>

#### E10-03: `[T1 Warm-Up]` Head-to-Head Comparison of Five Anti-Forgetting Defenses

Compare in-sample results on 160 simulated eight-dimensional, four-class examples used for both fitting and evaluation. Use 80 steps at base rate 0.15 for full tuning and 50% replay. Rank-2 MoLoRA multiplies the rate by 1.4. The SALMONN simulation scales the update by 0.35 to generate targets and adds 12 steps at 3.5 times the rate. KL distillation in Eq. (10-1) uses a multiplier of $0.85\times0.45$. The training budgets differ. Assess generalization separately.

**Try Changing Parameters**: Raise MoLoRA rank from `2` to `4` in `molora_activation_distill_compare()` and predict whether audio accuracy approaches self-distillation while text KL drift stays identically `0.0`.

<details>
<summary>💡 Hint</summary>

1. **Physical isolation vs. dynamic balance**: Only architectures freezing base text weights completely (MoLoRA and frozen-backbone KL distillation) guarantee exact `0.0` text KL drift.
2. **Why SALMONN tunes only 12 steps**: Activation tuning lifts LoRA masking; running too many steps re-induces overfitting.

</details>

<details>
<summary>🔑 Key Step</summary>

At fixed seed, the five defenses separate cleanly across accuracy and drift:

| Anti-Forgetting Defense | Text Acc ($\uparrow$) | Audio Acc ($\uparrow$) | Key Drift Characteristic |
|---|---:|---:|---|
| **Naive full fine-tuning** | $0.6750$ | $0.7937$ | Overwrites text weights heavily |

</details>

<details>
<summary>✅ Final Answer</summary>

| Anti-Forgetting Defense | Text Acc ($\uparrow$) | Audio Acc ($\uparrow$) | Key Drift Characteristic |
|---|---:|---:|---|
| **$50\%$ text replay** | $0.8438$ | $0.6813$ | Recovers text; dilutes audio gradients |
| **SALMONN activation tuning** | $0.7688$ | $0.7438$ | 12 lightweight steps partially restore text |
| **MoLoRA frozen backbone** | $1.0000$ | $0.7375$ | Exact $0.0$ text KL drift via routing |
| **Self-generated KL distillation** | $1.0000$ | $0.8438$ | Cross-modal KL $0.0774$; best on both |

</details>

<a id="e10-04"></a>

#### E10-04: `[T1 Warm-Up]` Six-Stage Emilia-Pipe Wild-Audio Curation Funnel

Simulate six Emilia-Pipe filtering stages on $4,000$ synthetic quality records ($15.22\ \mathrm{h}$ raw audio spanning clean speech, music-backed speech, multi-speaker overlap, low-SNR noise, and ASR hallucinations): standardization, source separation, diarization (purity $\ge 0.80$), VAD segmentation ($3$–$30\ \mathrm{s}$), ASR filtering ($\mathrm{WER} \le 25\%$), and acoustic gating ($\mathrm{DNSMOS} \ge 3.0$, $\mathrm{SNR} \ge 10\ \mathrm{dB}$). Audit yield, precision, contamination, DNSMOS, and WER via Eq. `(10-6)`.

**Try Changing Parameters**: Disable stage `S2` source separation in `emilia_quality_funnel_sim()` and predict how many percentage points final duration yield drops.

<details>
<summary>💡 Hint</summary>

1. **Duration yield, not clip count**: Eq. `(10-6)` defines $\eta_k$ by surviving hours over raw hours so tiny silent fragments do not skew corpus estimates.
2. **Complementary metrics**: Clean precision and noise contamination always satisfy $\mathrm{Prec}_k + \mathrm{Contam}_k \equiv 1$.

</details>

<details>
<summary>🔑 Key Step</summary>

Cascading source separation with progressive acoustic and text gates dramatically purifies the corpus:

- **Volume & yield**: Retained duration trims from $15.22\ \mathrm{h}$ to $5.52\ \mathrm{h}$, an hour retention ratio of $36.24\%$.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Purity & contamination**: Clean precision jumps from $50.80\%$ raw to $98.57\%$ final, while noise contamination collapses from $49.20\%$ down to $1.43\%$.
- **Acoustic & transcript quality**: Mean DNSMOS climbs from $2.932$ to $3.598$, and final retained transcripts achieve a mean WER of $9.54\%$.

</details>

<a id="e10-05"></a>

#### E10-05: `[T1 Warm-Up]` DNSMOS Quality Threshold Yield–Precision Pareto Sweep

Holding stages 1–5 of `E10-04` fixed over the same $4,000$ simulated quality records, sweep the final DNSMOS gate across $2.0$, $2.5$, $3.0$, $3.5$, and $4.0$. Compare duration retention, clean precision, and mean retained DNSMOS across all five points, explaining why $3.0$ marks a trade-off in this simulation.

**Try Changing Parameters**. Compare thresholds `3.0` and `3.5` in `emilia_threshold_sweep()`. How many hours of speech are lost on average per percentage point of purity gained? For which use cases is raising the threshold to `3.5` worthwhile?

<details>
<summary>💡 Hint</summary>

1. **Watch the marginal cliff**: Moving `2.5 → 3.0` buys almost `+5 pp` purity for `-3.5 pp` duration; moving `3.0 → 3.5` buys only `+1.43 pp` purity while discarding nearly `40%` of remaining hours.
2. **Chapter 9**. Compare Figure 54 with the ten individual clips in `E09-02`.

</details>

<details>
<summary>🔑 Key Step</summary>

Sweeping the acoustic threshold maps a sharp Pareto elbow:

| DNSMOS Threshold | Hour Retention | Clean Precision | Mean Retained DNSMOS |
|---:|---:|---:|---:|
| $2.0$ | $40.11\%$ | $93.03\%$ | $3.520$ |
| $2.5$ | $39.76\%$ | $93.89\%$ | $3.531$ |
| $3.0$ | **$36.24\%$** | **$98.57\%$** | **$3.598$** |
| $3.5$ | $21.65\%$ | $100.00\%$ | $3.806$ |
| $4.0$ | $4.15\%$ | $100.00\%$ | $4.155$ |

</details>

<details>
<summary>✅ Final Answer</summary>

Moving from $2.5$ to $3.0$ costs only $3.52$ percentage points of audio while pushing precision from $93.89\%$ to $98.57\%$. Pushing further to $3.5$ or $4.0$ gains just $1.43$ points of purity while discarding $40\%$–$89\%$ of remaining hours.

</details>

<a id="e10-06"></a>

#### E10-06: `[T2 Hand Math]` Multi-Stream Masked Cross-Entropy (Moshi Weighting & MiMo Stages)

Consider an 8-codebook audio-text model ($T = 20$ steps, text vocab $32$, audio vocab $64$) where $50\%$ of text positions are padding tokens down-weighted by $0.5$. Codebook 1 carries semantic tokens ($\alpha_{\mathrm{sem}} = 10.0$) and codebooks 2–8 carry acoustic residuals ($\alpha_{\mathrm{aco}} = 1.0$). Using Eq. `(10-7)`, compare Stage 1 (audio loss masked off) vs. Stage 2 (audio enabled), and contrast weighted vs. equal-weighted ($\alpha_{\mathrm{sem}} = 1.0$) audio losses and semantic weight share.

**Try Changing Parameters**: Raise $\alpha_{\mathrm{sem}}$ to `100.0` (early Moshi recipe) in `multistream_ce_loss_masked()` and hand-compute the new semantic audio gradient share.

<details>
<summary>💡 Hint</summary>

1. **Per-step denominator**: Total audio weight per step is $\alpha_{\mathrm{sem}} + (Q - 1)\alpha_{\mathrm{aco}} = 10 + 7 \times 1 = 17$, giving semantic share $10 / 17$.
2. **Joint vs. branch normalization**: Stage-2 total loss divides by joint $Z_w$, whereas standalone audio diagnostics divide by $17 T$.

</details>

<details>
<summary>🔑 Key Step</summary>

Evaluating Eq. `(10-7)` under the fixed seed gives:

- **Stage 1 (understanding warm-up)**: Weighted text cross-entropy equals $3.7085$, while audio weights are zeroed so audio loss is strictly $0.0$.
- **Stage 2 (joint generation)**: Raw semantic codebook loss is $3.03742$ vs. mean acoustic residual loss $4.71779$. The semantic codebook commands an audio gradient share of

$$
w_{\mathrm{sem}} = \frac{\alpha_{\mathrm{sem}}}{\alpha_{\mathrm{sem}} + 7\alpha_{\mathrm{aco}}} = \frac{10}{10 + 7} = 58.82\%.
$$

</details>

<details>
<summary>✅ Final Answer</summary>

Weighted audio loss therefore drops to $3.72934$, and combining text and weighted audio under the Eq. `(10-7)` joint denominator $Z_w$ gives a Stage-2 total loss of **$3.72846$**; equal weighting ($1:1$) lets the seven high-entropy acoustic layers dominate, raising audio loss to $4.50774$.

</details>

<a id="e10-07"></a>

#### E10-07: `[T2 Hand Math]` Lhotse Dynamic Bucketing vs. FlashAttention `varlen` Packing

On $512$ heavy-tailed log-normal audio clips ($1$–$45\ \mathrm{s}$ at $12.5\ \mathrm{Hz}$), evaluate Eq. `(10-8)` across three batching strategies: naive fixed batching ($B = 16$), Lhotse 8-bucket dynamic duration sampling ($120\ \mathrm{s}$ max batch), and FlashAttention `varlen` packing into $2048$-token containers with block-diagonal `cu_seqlens` masks. Compare padding waste, self-attention FLOP speedup, and cross-example leakage.

**Try Changing Parameters**: Reduce bucket count from `8` to `2` in `lhotse_dynamic_bucket_and_varlen()` and predict how sharply dynamic-bucketing padding waste rebounds.

<details>
<summary>💡 Hint</summary>

1. **Quadratic amplification**: Never estimate attention speedup as `1 / active_ratio`—self-attention FLOPs scale as $L_{\max}^2$, so `68%` padding wastes over `6×` attention compute.
2. **Leakage boundary**: Leak-free packing requires block-diagonal `cu_seqlens` masks (Chapter 9 Figure 148).

</details>

<details>
<summary>🔑 Key Step</summary>

Because clip durations span over an order of magnitude, fixed random batches pad short utterances to the batch maximum and pay quadratic $O(L_{\max}^2)$ attention waste:

| Batching / Packing Method | Padding Waste ($\downarrow$) | Token Utilization ($\uparrow$) | Attention FLOP Speedup | Cross-Example Leakage |
|---|---:|---:|---:|---:|
| **Naive fixed batch ($B = 16$)** | $68.49\%$ | $31.51\%$ | $1.00\times$ | $0.0$ |
| **Lhotse 8-bucket dynamic** | $20.21\%$ | $79.79\%$ | $3.87\times$ | $0.0$ |
| **FlashAttention `varlen`** | **$0.90\%$** | **$99.10\%$** | **$6.53\times$** | **$0.0$** |

</details>

<details>
<summary>✅ Final Answer</summary>

Explicit block-diagonal causal masking across packed sequences guarantees zero cross-document attention probability mass ($0.0$).

</details>

<a id="e10-08"></a>

#### E10-08: `[T2 Hand Math]` DPO Hand Derivation, Gradient Check, and Audio Duration Bias

For Eqs. `(10-9)`–`(10-10)` with $\beta_{\mathrm{DPO}} = 0.2$, take $\ln\pi_\theta(y_w) = -10.0$, $\ln\pi_\theta(y_l) = -14.0$, $\ln\pi_{\mathrm{ref}}(y_w) = -12.0$, and $\ln\pi_{\mathrm{ref}}(y_l) = -13.0$. Compute the DPO margin, loss, analytical gradient with respect to $\ln\pi_\theta(y_w)$, and exact loss at $\pi_\theta = \pi_{\mathrm{ref}}$.

Next, test a $2:1$ duration pair (expressive winner: $160$ tokens at $-1.10$/tok; rushed loser: $80$ tokens at $-1.35$/tok; skewed reference at $-1.02$/tok vs. $-1.42$/tok, $\beta_{\mathrm{DPO}} = 0.1$) for raw sequence-gap inversion and length-amplified DPO margin.

**Try Changing Parameters**: Scale $\beta_{\mathrm{DPO}}$ from `0.2` up to `2.0` in `dpo_loss_and_grad()` and watch how rapidly gradient weight $\sigma(-\Delta_{\mathrm{DPO}})$ saturates toward zero.

<details>
<summary>💡 Hint</summary>

1. **Watch the double negatives**: Implicit reward difference is $(\ln\pi_\theta(y_w) - \ln\pi_{\mathrm{ref}}(y_w)) - (\ln\pi_\theta(y_l) - \ln\pi_{\mathrm{ref}}(y_l))$; keep signs carefully paired on $y_l$.
2. **Length magnifies drift**: Sequence log-prob equals `length × mean_log_prob`, so `160` tokens turn a tiny `-0.08/tok` reference mismatch into `-12.8`.

</details>

<details>
<summary>🔑 Key Step</summary>

Plugging into Eq. `(10-9)` yields the implicit reward margin:

$$
\Delta_{\mathrm{DPO}} = 0.2 \times \bigl[(-10.0 - (-12.0)) - (-14.0 - (-13.0))\bigr] = 0.2 \times (2.0 + 1.0) = 0.600000.
$$

</details>

<details>
<summary>✅ Final Answer</summary>

Thus $\mathcal{L}_{\mathrm{DPO}} = \ln(1 + e^{-0.6}) = 0.437488$, and Eq. `(10-10)` gives gradient $-0.2\,\sigma(-0.6) = -0.070869$ (matching central finite differences to $7.18 \times 10^{-11}$). At $\pi_\theta = \pi_{\mathrm{ref}}$, $\Delta_{\mathrm{DPO}} = 0$ and the loss equals $\ln 2 = 0.693147$ exactly (error $0.0$).

For 160 and 80 tokens the current log probabilities are $-176,-108$, with reference $160(-1.02)=-163.2$ and $80(-1.42)=-113.6$. Holding the reference fixed gives $\Delta=0.1(-12.8-5.6)=-1.84$. From $L=\ln(1+e^{-\Delta})$, the two partials are $-0.1\sigma(1.84)=-0.086295$ and $+0.086295$. Gradient descent favors the longer winner. Swapping labels reverses the direction.

</details>

<a id="e10-09"></a>

#### E10-09: `[T2 Hand Math]` SimPO Length Normalization and Exact Scale Invariance

Apply reference-free SimPO (Eq. `(10-11)`, $\beta_{\mathrm{SimPO}} = 2.0$, $\gamma = 0.3$) to the duration-mismatched audio pair from `E10-08` ($|y_w| = 160$, $\ln\pi_\theta(y_w) = -176.0$; $|y_l| = 80$, $\ln\pi_\theta(y_l) = -108.0$). Compute the length-normalized rewards, margin, and loss, then verify exact invariance when both lengths and log-probabilities double ($320$ and $160$ tokens).

**Try Changing Parameters**: Raise target margin $\gamma$ from `0.3` to `0.8` in `simpo_loss_and_grad()` and predict whether $\Delta_{\mathrm{SimPO}}$ flips negative and increases gradient magnitude.

<details>
<summary>💡 Hint</summary>

1. **Divide by individual lengths first**: Eq. `(10-11)` normalizes each utterance by its own token length $|y_w|$ or $|y_l|$ before multiplying by $\beta_{\mathrm{SimPO}}$ and subtracting $\gamma$.
2. **Terminology check**: Reference-free preference loss `SimPO` is completely distinct from simultaneous speech translation RL `SimEvolve` (originally `SimPOTrans`).

</details>

<details>
<summary>🔑 Key Step</summary>

Dividing each sequence's total log-probability by its length and scaling by $\beta_{\mathrm{SimPO}} = 2.0$ yields:

$$
\hat{r}_w = 2.0 \times \frac{-176.0}{160} = -2.20, \qquad
\hat{r}_l = 2.0 \times \frac{-108.0}{80} = -2.70.
$$

</details>

<details>
<summary>✅ Final Answer</summary>

Subtracting target margin $\gamma = 0.3$ restores a positive preference margin $\Delta_{\mathrm{SimPO}} = -2.20 - (-2.70) - 0.30 = +0.200000$, with loss $\ln(1 + e^{-0.2}) = 0.598139$.

Scaling both lengths and total log-probabilities by $2\times$ ($-352.0/320$ and $-216.0/160$) leaves per-token averages untouched, yielding a loss difference of strictly $0.0$.

</details>

<a id="e10-10"></a>

#### E10-10: `[T2 Hand Math]` KTO Unpaired Preference Optimization and Loss-Aversion Gradients

Evaluate KTO (Eq. `(10-12)`, $\beta_{\mathrm{KTO}} = 0.2$, $\lambda_D = 1.0$, $\lambda_U = 1.33$, baseline $z_0 = 0.25$) on six unpaired audio clips—two desirable followed by four undesirable—with policy log-probabilities $[-8.0, -9.5, -11.0, -10.5, -13.0, -12.0]$ and reference log-probabilities $[-9.0, -9.5, -10.5, -11.5, -12.0, -11.5]$. Compute total loss, desirable vs. undesirable mean losses, and finite-difference gradient agreement.

**Try Changing Parameters**: Change $\lambda_U$ from `1.33` to symmetric `1.0` in `kto_loss_and_grad()` and predict how sharply undesirable mean loss and total batch loss drop.

<details>
<summary>💡 Hint</summary>

1. **Opposite sign conventions**: Desirable clips pass $\beta_{\mathrm{KTO}}(r_i - z_0)$ inside the sigmoid, whereas undesirable clips pass $\beta_{\mathrm{KTO}}(z_0 - r_i)$; never swap the two.
2. **Stop-gradient baseline $z_0$**: Treat $z_0$ as a fixed constant when differentiating with respect to $\ln \pi_\theta$.

</details>

<details>
<summary>🔑 Key Step</summary>

Per-clip log-ratios are $r = [+1.0, 0.0, -0.5, +1.0, -1.0, -0.5]$. Evaluating $\lambda_i\bigl(1 - \sigma(\beta_{\mathrm{KTO}} s_i(r_i - z_0))\bigr)$ separates the two groups cleanly:

- **Desirable clips ($s = +1, \lambda_D = 1.0$)**: Mean loss equals $0.487534$.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Undesirable clips ($s = -1, \lambda_U = 1.33$)**: Prospect-theory loss aversion amplifies penalty weight, raising mean loss to $0.631881$.
- **Batch total & gradient verification**: Overall KTO loss equals $0.583765$; treating $z_0$ as stop-gradient, analytical gradients match central finite differences within $3.70 \times 10^{-11}$.

</details>

<a id="e10-11"></a>

#### E10-11: `[T3 Mechanism]` GRPO Group Advantages, Schulman KL, and Zero-Variance Collapse

Evaluate Eq. `(10-14)` on a $G = 4, T = 3$ rollout group with rewards $\mathbf{r} = [1, 1, 0, 0]$, $\varepsilon = 0.2$, $\beta_{\mathrm{KL}} = 0.04$, uniform $\ln\pi_{\mathrm{old}} = -2.0$, $\ln\pi_{\mathrm{ref}} = -2.05$, and new-policy shifts $[0.10, 0.05, 0]$, $[0.25, 0, 0]$, $[-0.10, 0, 0]$, $[-0.30, 0, 0]$.

Compute group advantages, objective value, Schulman KL, clipped fraction, and all-tie gradient norm, plus Eq. `(10-15)` collapse rates at $G = 8$ for $p \in \{0.05, 0.50, 0.95\}$.

**Try Changing Parameters**: Double $G$ from `8` to `16` in `grpo_zero_variance_collapse_sim()` or [Lab 5](../assets/readme/lab/lab05_grpo_diffro_alignment.html?lang=en) and predict how far the `p = 0.95` collapse rate falls from `66.34%`.

<details>
<summary>💡 Hint</summary>

1. **Count only active clip directions**: Positive advantage ($\hat{A}_j > 0$) clips only when $\rho > 1 + \varepsilon$, while negative advantage ($\hat{A}_j < 0$) clips only when $\rho < 1 - \varepsilon$.
2. **Schulman $k_3$ ratio direction**: Eq. `(10-14)` uses $r = \pi_{\mathrm{ref}} / \pi_\theta = \exp(\ln\pi_{\mathrm{ref}} - \ln\pi_\theta)$, not $\pi_\theta / \pi_{\mathrm{ref}}$.

</details>

<details>
<summary>🔑 Key Step</summary>

Reward mean $\mu_r = 0.5$ and std $\sigma_r = 0.5$ yield group advantages $\hat{\mathbf{A}} = [+1.0, +1.0, -1.0, -1.0]$. Across the 12 tokens, two trigger clipping—token $(1,0)$ has $e^{0.25} = 1.284 > 1.2$ with positive advantage, and token $(3,0)$ has $e^{-0.30} = 0.741 < 0.8$ with negative advantage—so the clipped fraction is $2 / 12 = 16.67\%$.

</details>

<details>
<summary>✅ Final Answer</summary>

Eq. (10-14) gives $J=0.053966$ and sample mean $k_3=0.008356$. With all rewards set to 1 and probabilities unchanged, the surrogate gradient norm is zero. With KL, the negative objective derivative for a current token log probability shifted by $d$ is $(0.04/12)[1-\exp(-0.05-d)]$. The 12 entries have norm 0.0014741571. Model parameter gradients additionally require the Jacobian.

For $G = 8$, Eq. `(10-15)` yields $P_{\mathrm{collapse}} = p^8 + (1-p)^8 = 66.34\%$ at both $p = 0.05$ and $p = 0.95$, versus only $0.78\%$ at $p = 0.50$ (2,000-trial MC max error $0.0256$).

</details>

<a id="e10-12"></a>

#### E10-12: `[T3 Mechanism]` WER-Only Reward Hacking vs. Multi-Metric Prosody Guardrails

For both runs, start at $\boldsymbol{\theta}^{(0)}=(u_c,u_d)=(0.10,0)$ and hold the quadratic penalty anchor fixed at $\boldsymbol{\theta}_0=(0.10,0)$. Eq. `(10-16)` gives an initial $\mathrm{WER}\approx17.73\%$. Apply 90 simultaneous gradient-ascent updates to both coordinates with $\eta=0.45$. Compare the WER proxy with weak KL ($w_{\mathrm{wer}}=1.0,w_{\mathrm{pro}}=0,\beta_{\mathrm{KL}}=0.001$) against the combined intervention ($w_{\mathrm{wer}}=1.0,w_{\mathrm{pro}}=0.8,\beta_{\mathrm{KL}}=0.025$). Track WER, drawl and the simulated naturalness score.

**Try Changing Parameters**: Keep $w_{\mathrm{pro}} = 0$ while raising $\beta_{\mathrm{KL}}$ to `0.15` in `audio_reward_hacking_sim()` and test whether strong KL anchoring alone preserves the simulated naturalness score or also slows WER improvement.

<details>
<summary>💡 Hint</summary>

1. Compare the changes in WER and simulated score around step 9.
2. Hold prosody weight fixed to isolate the KL effect.

</details>

<details>
<summary>🔑 Key Step</summary>

Because proxy ASR rewards slightly favor slow hyper-articulation even after natural clarity saturates, unguarded optimization rapidly over-optimizes drawl:

| Optimization Regime | Final WER ($\downarrow$) | Final Drawl | Peak Simulated Score | Final Simulated Score ($\uparrow$) | Simulated Score Drop from Peak |
|---|---:|---:|---:|---:|---:|
| **WER proxy, weak KL** | $2.87\%$ | $1.848$ | $4.1488$ | $3.2672$ | $-0.8816$ |
| **Prosody + KL guardrails** | $4.36\%$ | $0.178$ | — | **$4.4080$** | Monotonic rise |

</details>

<details>
<summary>✅ Final Answer</summary>

After 90 updates the simulated scores are 3.2672 and 4.4080. Both prosody and KL weights change, so this comparison measures the joint intervention.

</details>

<a id="e10-13"></a>

#### E10-13: `[T3 Mechanism]` GSPO Sequence-Level Ratios vs. Sparse MoE Routing Jitter

Compare token-level GRPO against sequence-level GSPO (Eqs. `(10-17)`–`(10-18)`) when sparse MoE routing flips cause large zero-mean per-token log-prob spikes. First test a 2-sequence, 4-token hand example with shifts $[+1.20, -1.20, 0.0002, 0.0002]$ and $[-0.90, +0.90, -0.0002, -0.0002]$.

Then evaluate 40 Monte Carlo batches ($G = 8, L = 128$, $10\%$ independent routing-flip rate, GRPO $\varepsilon = 0.2$, GSPO $\varepsilon = 4 \times 10^{-4}$).

**Try Changing Parameters**: Quadruple sequence length $L$ from `128` to `512` in `simulate_moe_routing_jitter_compare()` or [Lab 5](../assets/readme/lab/lab05_grpo_diffro_alignment.html?lang=en) and predict by CLT how much further GSPO sequence-ratio std shrinks (hint: $\sqrt{4} = 2\times$). With `seq_len=512` and seed 2026 in Python, the standard deviation falls from 0.029723 to 0.014817, roughly halving under independent jitter.

<details>
<summary>💡 Hint</summary>

1. **Average in log-space before exponentiating**: GSPO computes $s_j = \exp(\frac{1}{|y_j|}\sum \Delta \ln \pi_t)$, canceling opposite-sign flips inside the mean before applying `exp`.
2. **Check the clip width against length.** Raise the clipping endpoint to power $L$ to compare whole-sequence ratios. Section 10.4.2 uses a width on the order of $10^{-4}$ for $L=500$. Recompute when length changes.

</details>

<details>
<summary>🔑 Key Step</summary>

In the hand example, opposing routing flips drive the peak token ratio to $e^{1.20} = 3.3201$, whereas GSPO's sequence geometric mean cancels the spikes directly to $e^{0.0001} = 1.0001$.

</details>

<details>
<summary>✅ Final Answer</summary>

Across the 128-token MoE Monte Carlo benchmark, independent log-ratio averaging obeys the $1/\sqrt{L}$ Central Limit Theorem scaling law (Appendix C §22.1.5 Eq. `(22-12)`):

- **Token-level GRPO**: Ratio std hits $0.9761$ with outlier spikes up to $63.69$, clipping $4.31\%$ of tokens while injecting severe intra-sequence weight noise.
- **GSPO**. The simulated sequence ratios have standard deviation 0.029723, about $1/32.8$ of the token-level value, and maximum 1.120405. With $\varepsilon_{\mathrm{GSPO}}=4\times10^{-4}$, clipping affects 55.94% of sequences. It changes the surrogate objective. Raw ratios can still lie outside the interval.

</details>

<a id="e10-14"></a>

#### E10-14: `[T3 Mechanism]` DiffRO Straight-Through Gumbel-Softmax Gradients and Temperature Sweep

On a DiffRO step ($V = 6$ speech tokens, $D = 4$ frozen MTR embedding, $\beta_{\mathrm{KL}} = 0.1$, Eqs. `(10-19)`–`(10-20)`), verify the soft-branch analytical Jacobian against central finite differences at $T_g = 0.8$. Then run 350 Monte Carlo draws comparing REINFORCE (variance $0.51733$) against both soft relaxation and straight-through (ST) Gumbel-Softmax across $T_g \in \{0.1, 0.3, 0.5, 1.0, 2.0, 4.0\}$.

**Try Changing Parameters**: Lower $T_g$ to `0.05` in `diffro_temperature_bias_variance()` or [Lab 5](../assets/readme/lab/lab05_grpo_diffro_alignment.html?lang=en) and predict by how many times ST variance explodes past REINFORCE. Using the same Python inputs with `temps=(0.05,)`, seed 2026 and 350 draws gives 21.37021 / 0.51733, about 41.31 times. Compare trends with the browser’s own draws.

<details>
<summary>💡 Hint</summary>

1. **Separate Soft from ST**: Straight-through uses hard one-hot forward draws with soft backward Jacobians, creating higher variance than pure soft relaxation (`1.31×` ST vs. `5.11×` Soft at $T_g = 1.0$).
2. **Check the gap at low temperature.** When near ties have probability proportional to $T_g$, weight the $1/T_g^2$ factor in the squared gradient by that probability. See the binary example in §10.4.3. Estimate the six-token variance directly.

</details>

<details>
<summary>🔑 Key Step</summary>

At $T_g = 0.8$, the soft-branch analytical gradient agrees with finite differences to $1.03 \times 10^{-10}$. Refer to the full 6-temperature sweep table in §10.4.3 (paired with Figure 57); the three defining anchors are cold $T_g = 0.1$ blowup (`5.70` Soft / `12.08` ST, degrading to `0.04×` vs. REINFORCE), the $T_g = 0.3$ finite-sample $L_2$ bias trough (`0.10326`, cosine `0.9821`), and the $T_g = 1.0$ sweet spot (`0.10128` Soft at `5.11×` vs. `0.39613` ST at `1.31×`, bias `0.24030`, cosine `0.9707`).

</details>

<details>
<summary>✅ Final Answer</summary>

In this sample, the soft and straight-through estimators have variances of 5.70 and 12.08 at $T_g=0.1$. At $T_g=1.0$, dividing REINFORCE variance by each variance gives 5.11 and 1.31, respectively. The straight-through gradient has cosine similarity 0.9707 with the reference. At $T_g=2.0$, its variance reduction factor rises to 5.95 while the cosine falls to 0.9558.

</details>

<a id="e10-15"></a>

#### E10-15: `[T4 Frontier]` ★ DuplexPO Critical-Window FCDR and Zero Semantic Gradient Leakage

Evaluate Eqs. `(10-21)`–`(10-22)` on four 10-token duplex rollouts where only tokens $\{2, 3, 4\}$ form the Dynamics-Critical Window $W_i$ (all other positions are semantic content). Given onset errors $[0, 1, 3, 6]$, barge-in tails $[0, 1, 4, 8]$, excess chatter $[0, 0, 1, 2]$, event masks $(1, 0, 1)$, weights $(1.0, 0.8, 0.5, 0.25)$, and decay $0.35$, compute FCDR scores, clipped advantages, outside-window gradient leakage, window gradient norm, and the 50-step yield–reasoning Pareto outcomes.

**Try changing parameters**. Keep the original seven semantic positions per reply in `semantic_eval_mask`. Expand only the training window to all ten tokens. Predict the maximum absolute surrogate derivative.

<details>
<summary>💡 Hint</summary>

1. **Backchannel gate $m_{\mathrm{bc}} = 0$**: Because the event mask is `(1, 0, 1)`, the middle backchannel term $R_{\mathrm{bc}}$ multiplies by zero, leaving only onset, stop-tail, and chatter terms.
2. **Surrogate gradient.** Outside positions do not enter the surrogate sum in Eq. (10-22). Ratios in [0.9067, 1.0720] avoid clipping at width 0.2. The four within-window sums of squared ratios are 3.01448143, 2.93245955, 2.87646581, and 2.90214127. The respective maxima outside the original window are 1.04345382, 1.06506640, 1.04276351, and 1.00527856.

</details>

<details>
<summary>🔑 Key Step</summary>

Substituting onset decay $e^{-0.35|e|}$, tail penalty $-0.5 n_{\mathrm{tail}}$, and chatter penalty $-0.25 c$ into Eq. `(10-21)` yields FCDR scores $[1.0000, 0.2047, -1.9001, -4.3775]$ and clipped standardized advantages $[+1.0881, +0.7066, -0.3031, -1.4916]$.

</details>

<details>
<summary>✅ Final Answer</summary>

Let $S_k$ denote the four sums and $M_k$ the four maxima from the hint. Using unrounded advantages and $GT=4\times10=40$ gives an inside norm of $\sqrt{\sum_k A_k^2 S_k}/40\approx0.085712$. The surrogate derivative vanishes at the 28 outside positions. Expanding the training window gives a maximum absolute derivative of $\max_k |A_k|M_k/40\approx0.037487$ there. Recomputing the complement would give an empty set, reported as `None`.

The following 50 steps form a separate teaching simulation starting at 76.0% yield and 78.5% reasoning retention. The illustrative trajectory in Figure 58 starts at 78.4% reasoning retention.

- **Naive global duplex RL**: Lifts yield to $97.09\%$, yet degrades semantic reasoning down to $69.08\%$.
- **DuplexPO windowed FCDR**: Reaches **$99.38\%$** yield while retaining **$78.12\%$** reasoning—saving **$+9.04$ percentage points** of reasoning accuracy.

</details>

<a id="e10-16"></a>

#### E10-16: `[T4 Frontier]` ★ MGRD Acoustic-Grounded Rejection and Shortcut Advantage Suppression

Consider 8 audio chain-of-thought rollouts: 5 are answer-correct and well-formatted (3 genuinely grounded with acoustic scores $0.92, 0.85, 0.78$; 2 lucky text-surrogate shortcuts scoring $0.22, 0.18$) and 3 are incorrect (scores $0.60, 0.30, 0.15$; last also misformatted). Applying Eq. `(10-23)` with $\theta_g = 0.65$, $\lambda_g = 0.60$, and $\lambda_{\mathrm{fmt}} = 0.20$, compare naive accuracy filtering against MGRD on retention counts, mean grounding, and group advantages.

**Try Changing Parameters**: Raise $\lambda_g$ to `1.5` in `mgrd_rejection_and_distill_loop()` and predict whether the two lucky text-shortcut traces drop below zero into negative advantage.

<details>
<summary>💡 Hint</summary>

1. **Two coupled defenses**: MGRD prunes shortcuts via the hard gate $\theta_g = 0.65$ before self-distillation AND separates grounded vs. lucky traces inside GRPO via $\lambda_g r_{\mathrm{ground}}$.
2. **Retained mean grounding**: Average the three accepted acoustic traces directly: $(0.92 + 0.85 + 0.78) / 3 = 0.8500$.

</details>

<details>
<summary>🔑 Key Step</summary>

Naive RLVR treats all five correct traces equally, reinforcing lucky text-only shortcuts alongside genuine listening:

| Filtering & Reward Policy | Retained Traces | Shortcuts Rejected | Retained Mean Grounding | Shortcut Mean Adv | Grounded Mean Adv |
|---|---:|---:|---:|---:|---:|
| **Naive accuracy-only RLVR** | $5$ | $0$ | $0.5900$ | $+0.7746$ | $+0.7746$ |
| **MGRD acoustic-grounded** | **$3$** | **$2$** | **$0.8500$** | **$+0.3565$** | **$+0.9884$** |

</details>

<details>
<summary>✅ Final Answer</summary>

MGRD filters out both shortcuts ($2$ rejected), raises distillation grounding quality from $0.5900$ to $0.8500$, boosts grounded advantage to $+0.9884$, and cuts shortcut advantage more than in half to $+0.3565$.

</details>

<a id="e10-17"></a>

#### E10-17: `[T4 Systems]` ★ 7B Dense and 30B-A3B MoE BF16 Distributed VRAM Budgets

Using Eq. `(10-24)` for mixed-precision BF16 + FP32 AdamW ($16\ \mathrm{B/param}$ static: 2 B weights, 2 B grads, 12 B FP32 optimizer states) at $S = 8192$, $B = 1$ with activation checkpointing, compute the 7B decimal static floor and per-GPU binary `GiB` totals for:

1. 7B dense ($L_{\mathrm{lyr}} = 32, d = 4096$): 1-GPU ZeRO-0, 4-GPU ZeRO-2, 4-GPU ZeRO-3, and 1-GPU LoRA ($1.5\%$ trainable);
2. 30B-A3B MoE ($L_{\mathrm{lyr}} = 48, d = 2048$, $88\%$ expert params): 8 GPUs with $\mathrm{EP} = 4$ and ZeRO-2.

**Try Changing Parameters**: Increase expert parallelism to `EP = 8` for the 30B-A3B MoE inside `distributed_memory_budget()` and check whether per-GPU VRAM drops safely under the `80 GiB` H100 ceiling.

<details>
<summary>💡 Hint</summary>

1. **Separate GB from GiB strictly**: $1\ \mathrm{GiB} = 2^{30} \approx 1.0737 \times 10^9\ \mathrm{B}$, so $112.0\ \mathrm{GB} / 1.07374 = 104.31\ \mathrm{GiB}$.
2. **MoE local parameter count**: $N_{\mathrm{loc}} = 30\mathrm{B} \times (0.12 + 0.88 / 4) = 10.2\mathrm{B}$, then apply ZeRO-2's `2 + 14/P_DP = 9 B/param` at `P_DP = 8 / 4 = 2`.

</details>

<details>
<summary>🔑 Key Step</summary>

Applying Eq. `(10-24)` (full 5-row comparison in §10.5.4), the 7B full-parameter static floor is $7\times 10^9 \times 16 = 112.0\ \mathrm{GB}$ decimal ($104.31\ \mathrm{GiB}$ binary), plus $3.06\ \mathrm{GiB}$ of 8K checkpointed activations for $107.37\ \mathrm{GiB}$ (1-GPU ZeRO-0). Four-GPU ZeRO-2 (`5.5 B`/param) and ZeRO-3 (`4 B`/param) give $35.86 + 3.06 = 38.92\ \mathrm{GiB}$ and $26.08 + 3.06 = 29.14\ \mathrm{GiB}$; 1.5% LoRA uses $(2 + 14\times 0.015)N_{\mathrm{loc}}$ for $14.41 + 3.06 = 17.47\ \mathrm{GiB}$; and 30B-A3B MoE ($N_{\mathrm{loc}} = 10.2\mathrm{B}$, `9 B`/param at $P_{\mathrm{DP}}=2$) gives $85.50 + 2.03 = 87.53\ \mathrm{GiB}$.

</details>

<details>
<summary>✅ Final Answer</summary>

Note: This simplified budget shards replicated non-expert grads and optimizer states across $P_{\mathrm{DP}} = N_{\mathrm{GPU}} / P_{\mathrm{EP}} = 2$; sharding non-expert states across all 8 GPUs saves an additional $\approx 17.6\ \mathrm{GiB}$.

</details>

<a id="e10-18"></a>

#### E10-18: `[T4 Systems]` ★ Differential Cross-Modal Learning Rates and Global Gradient Clipping

Simulate 40 steps of noisy SGD ($\sigma = 0.15$) on three coupled quadratic blocks modeling an audio projector ($H = 4$, $w_0 = 3.5$), pretrained encoder ($H = 35$, $w_0 = 1.0$), and pretrained LLM ($H = 180$, $w_0 = 0.25$). Contrast a uniform projector learning rate ($0.08$, unclipped) against differential learning rates ($0.08 / 0.015 / 0.004$) with global norm clipping ($12.0$) on initial loss, final loss, clip count, and peak LLM step size.

**Try Changing Parameters**: Keep differential LRs in `cross_modal_grad_clip_sim()`, raise only the LLM LR to `0.012` (just past the $2 / 180 = 0.0111$ boundary), and predict whether the LLM branch begins oscillating again.

<details>
<summary>💡 Hint</summary>

1. **Stability ceiling $\eta < 2 / H$**: One SGD step on $\frac{1}{2} H x^2$ multiplies $x$ by $(1 - \eta H)$; once $|1 - \eta H| > 1$ ($\eta > 2/H$), sign-flipping oscillations grow exponentially.
2. **45× curvature spread**: Stability ceilings span `< 0.50` (projector), `< 0.057` (encoder), and `< 0.0111` (pretrained LLM).

</details>

<details>
<summary>🔑 Key Step</summary>

Initial coupled quadratic loss equals

$$
\mathcal{L}_0 = \frac{1}{2}\bigl(4\times 3.5^2 + 35\times 1.0^2 + 180\times 0.25^2\bigr) = 47.6250.
$$

</details>

<details>
<summary>✅ Final Answer</summary>

Stability for curvature $H$ demands $\eta < 2 / H$:

- **Uniform high LR ($\eta = 0.08$, unclipped)**: Fine for the projector ($0.08\times 4 = 0.32 < 2$), but catastrophic for the stiff LLM ($0.08\times 180 = 14.4 \gg 2$), causing explosive divergence with peak LLM step $3.24 \times 10^{44}$.
- **Differential LRs + global clipping**: The LLM block obeys $0.004\times 180 = 0.72 < 2$, global clipping fires across the opening $7$ steps to cap transient spikes, max LLM step stays bounded at $0.0367$, and loss converges cleanly to $0.0003$.

</details>

---

**Handbook Bridges & Handoff to Chapter 12 (Causal Track `Ch09 → Ch11 → Ch10 → Ch12`)**:

- **Multi-GPU SFT & RL recipes**: Full `ms-swift`, `verl-omni`, and `TRL` commands live in Layer-2 Handbook **[HB-03](../codes/chapters/ch00/research_en/03_training_sft_and_rl_recipes.md)**, and end-to-end bilingual LoRA deployment lives in **[HB-07 Workshop 2](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md)**; policy-gradient and discrete-diffusion VRPO proofs reside in **[Appendix C §22.1–§22.2](22_appendix-advanced-math.md#sec-22-1)** and **[Chapter 16 §16.3](16_continuous-and-diffusion-audio-lm.md#sec-16-3)**.
- **Next station on the causal track**: Having built the five-state duplex machine (Chapter 11) and completed multimodal SFT, preference alignment, and audio RL here, proceed next to [Chapter 12 (Real-Time Voice Agent Systems Engineering)](12_voice-agent-engineering.md) to wire the aligned duplex model into streaming tool use, orchestration, and session memory (readers following numeric file order `Ch09 → Ch10` should visit [Chapter 11 (Full-Duplex Real-Time Spoken Dialogue)](11_full-duplex-dialogue.md) before Chapter 12).

---

## Primary References and Further Reading

1. **Multimodal SFT, Instruction Adherence, Anti-Forgetting & Streaming Packing**: Żelasko, P. et al. (2021), *Lhotse* ([arXiv:2110.12561](https://arxiv.org/abs/2110.12561)); Tang, C. et al. (2023), *SALMONN* ([arXiv:2310.13289](https://arxiv.org/abs/2310.13289)); He, H. et al. (2024), *Emilia* ([arXiv:2407.05361](https://arxiv.org/abs/2407.05361)); Xie, Z. & Wu, C. (2024), *Mini-Omni & VoiceAssistant-400K* ([arXiv:2408.16725](https://arxiv.org/abs/2408.16725)); Fang, Q. et al. (2024), *LLaMA-Omni & InstructS2S-200K* ([arXiv:2409.06666](https://arxiv.org/abs/2409.06666)); Défossez, A. et al. (2024), *Moshi* ([arXiv:2410.00037](https://arxiv.org/abs/2410.00037)); Held, W. et al. (2024), *DiVA* ([arXiv:2410.02678](https://arxiv.org/abs/2410.02678)); Chen, Y. et al. (2024), *VoiceBench* ([arXiv:2410.17196](https://arxiv.org/abs/2410.17196)); Wang, X. et al. (2024), *Freeze-Omni* ([arXiv:2411.00774](https://arxiv.org/abs/2411.00774)); Zeng, A. et al. (2024), *GLM-4-Voice* ([arXiv:2412.02612](https://arxiv.org/abs/2412.02612)); Abouelenin, A. et al. (2025), *Phi-4-Multimodal* ([arXiv:2503.01743](https://arxiv.org/abs/2503.01743)); Xu, J. et al. (2025), *Qwen2.5-Omni* ([arXiv:2503.20215](https://arxiv.org/abs/2503.20215)) & *Qwen3-Omni* ([arXiv:2509.17765](https://arxiv.org/abs/2509.17765)); Gao, Y. et al. (2025), *IFEval-Audio* ([arXiv:2505.16774](https://arxiv.org/abs/2505.16774)); Lu, K.-H. et al. (2025), *Speech-IFEval* ([arXiv:2505.19037](https://arxiv.org/abs/2505.19037)) & *DeSTA2.5-Audio* ([arXiv:2507.02768](https://arxiv.org/abs/2507.02768)); Lin, Y. et al. (2025), *VERA* ([arXiv:2509.26542](https://arxiv.org/abs/2509.26542)); Cuervo, S. et al. (2025), *SALAD* ([arXiv:2510.13632](https://arxiv.org/abs/2510.13632)); Xiaomi MiMo-Audio Core Team (2025), *MiMo-Audio* ([arXiv:2512.23808](https://arxiv.org/abs/2512.23808)); Cui, J. et al. (2026), *MiniCPM-o 4.5* ([arXiv:2604.27393](https://arxiv.org/abs/2604.27393)).
2. **Offline Preference Optimization & Audio Alignment (DPO / SimPO / KTO)**: Rafailov, R. et al. (2023), *Direct Preference Optimization* ([arXiv:2305.18290](https://arxiv.org/abs/2305.18290)); Ethayarajh, K. et al. (2024), *KTO* ([arXiv:2402.01306](https://arxiv.org/abs/2402.01306)); Cideron, G. et al. (2024), *MusicRL* ([arXiv:2402.04229](https://arxiv.org/abs/2402.04229)); Zhang, D. et al. (2024), *SpeechAlign* ([arXiv:2404.05600](https://arxiv.org/abs/2404.05600)); Majumder, N. et al. (2024), *Tango 2* ([arXiv:2404.09956](https://arxiv.org/abs/2404.09956)); Meng, Y. et al. (2024), *SimPO* ([arXiv:2405.14734](https://arxiv.org/abs/2405.14734)); Chen, C. et al. (2024), *UNO* ([arXiv:2406.00654](https://arxiv.org/abs/2406.00654)); Anastassiou, P. et al. (2024), *Seed-TTS* ([arXiv:2406.02430](https://arxiv.org/abs/2406.02430)); Hu, Y. et al. (2024), *RIO* ([arXiv:2407.02243](https://arxiv.org/abs/2407.02243)); Gao, X. et al. (2024), *Emo-DPO* ([arXiv:2409.10157](https://arxiv.org/abs/2409.10157)); Luo, R. et al. (2025), *OpenOmni* ([arXiv:2501.04561](https://arxiv.org/abs/2501.04561)); *FPO* ([arXiv:2502.02950](https://arxiv.org/abs/2502.02950)); *INTP* ([arXiv:2505.04113](https://arxiv.org/abs/2505.04113)); Huang, A. et al. (2025), *Step-Audio-AQAA* ([arXiv:2506.08967](https://arxiv.org/abs/2506.08967)); Xia, K. et al. (2025), *MPO* ([arXiv:2509.00685](https://arxiv.org/abs/2509.00685)); *ARDM-DPO* ([arXiv:2509.18928](https://arxiv.org/abs/2509.18928)); Kotoge, R. et al. (2025), *TKTO* ([arXiv:2510.05799](https://arxiv.org/abs/2510.05799)); Tu, W. et al. (2025), *UltraVoice* ([arXiv:2510.22588](https://arxiv.org/abs/2510.22588)); *Step-Audio-EditX* ([arXiv:2511.03601](https://arxiv.org/abs/2511.03601)); Tan, H. et al. (2026), *SimPOTrans* (two-stage simultaneous translation RL, distinct from SimPO, [arXiv:2610.35042](https://arxiv.org/abs/2610.35042)).
3. **Online Policy Optimization (GRPO / GSPO / DAPO / Dr. GRPO / SAPO / CISPO), Flow RL & DiffRO**: Shao, Z. et al. (2024), *DeepSeekMath / GRPO* ([arXiv:2402.03300](https://arxiv.org/abs/2402.03300)); Li, Y. A. et al. (2024/2025), *DMOSpeech & DMOSpeech 2* ([arXiv:2410.11097](https://arxiv.org/abs/2410.11097), [arXiv:2507.14988](https://arxiv.org/abs/2507.14988)); Xie, Z. et al. (2025), *Audio-Reasoner* ([arXiv:2503.02318](https://arxiv.org/abs/2503.02318)); Zhao, J. et al. (2025), *R1-Omni* ([arXiv:2503.05379](https://arxiv.org/abs/2503.05379)); Li, G. et al. (2025), *R1-AQA* ([arXiv:2503.11197](https://arxiv.org/abs/2503.11197)); Yu, Q. et al. (2025), *DAPO* ([arXiv:2503.14476](https://arxiv.org/abs/2503.14476)); Liu, Z. et al. (2025), *Dr. GRPO* ([arXiv:2503.20783](https://arxiv.org/abs/2503.20783)); Sun, X. et al. (2025), *F5R-TTS* ([arXiv:2504.02407](https://arxiv.org/abs/2504.02407)); Wen, C. et al. (2025), *SARI* ([arXiv:2504.15900](https://arxiv.org/abs/2504.15900)); Xing, Z. et al. (2025), *EchoInk-R1* ([arXiv:2505.04623](https://arxiv.org/abs/2505.04623)); Liu, J. et al. (2025), *Flow-GRPO* ([arXiv:2505.05470](https://arxiv.org/abs/2505.05470)); Xue, Z. et al. (2025), *DanceGRPO* ([arXiv:2505.07818](https://arxiv.org/abs/2505.07818)); Du, Z. et al. (2025), *CosyVoice 3* ([arXiv:2505.17589](https://arxiv.org/abs/2505.17589)); MiniMax (2025), *MiniMax-M1 / CISPO* ([arXiv:2506.13585](https://arxiv.org/abs/2506.13585)); Gao, C., Du, Z. & Zhang, S. (2025), *DiffRO* ([arXiv:2507.05911](https://arxiv.org/abs/2507.05911)); Zheng, C. et al. (2025), *GSPO* ([arXiv:2507.18071](https://arxiv.org/abs/2507.18071)); Wu, S. et al. (2025), *Audio-Thinker* ([arXiv:2508.08039](https://arxiv.org/abs/2508.08039)); Gao, C. et al. (2025), *SAPO* ([arXiv:2511.20347](https://arxiv.org/abs/2511.20347)); Labiausse, T. et al. (2026), *Hibiki-Zero* ([arXiv:2602.11072](https://arxiv.org/abs/2602.11072)); Yu, F. et al. (2026), *AudioRubrics* ([arXiv:2608.02831](https://arxiv.org/abs/2608.02831)); Jeong, J. et al. (2026), *Audio-R1* ([arXiv:2610.34609](https://arxiv.org/abs/2610.34609)).
4. **Full-Duplex RL, Grounded Distillation, 2026 Post-RLVR Audio RLHF & Discrete-Diffusion VRPO**: Rouditchenko, A. et al. (2025), *Omni-R1* ([arXiv:2505.09439](https://arxiv.org/abs/2505.09439)); Ji, S. et al. (2025), *WavReward* ([arXiv:2505.09558](https://arxiv.org/abs/2505.09558)); Zhu, F. et al. (2025), *LLaDA 1.5: Variance-Reduced Preference Optimization (VRPO)* ([arXiv:2505.19223](https://arxiv.org/abs/2505.19223)); Chen, C. et al. (2025), *ORISE* (COLM 2025, OpenReview); Tian, F. et al. (2025), *Step-Audio-R1 & MGRD* ([arXiv:2511.15848](https://arxiv.org/abs/2511.15848)); Gosai, A. et al. (2025), *Audio MultiChallenge* ([arXiv:2512.14865](https://arxiv.org/abs/2512.14865)); Zhou, J. et al. (2026), *DIFFA-2* (adopts VRPO; derivation in Chapter 16 §16.3, [arXiv:2601.23161](https://arxiv.org/abs/2601.23161)); *Dual-Axis Generative Reward Model* ([arXiv:2604.14920](https://arxiv.org/abs/2604.14920)); Zhang, Y. et al. (2026), *Step-Audio-R1.5 Technical Report* ([arXiv:2604.25719](https://arxiv.org/abs/2604.25719)); Lin, B. et al. (2026), *StepAudio 2.5 Technical Report* ([arXiv:2605.23463](https://arxiv.org/abs/2605.23463)); Ohashi, A. et al. (2026), *Multi-Faceted Interactivity Alignment in Full-Duplex Speech Models* ([arXiv:2606.11167](https://arxiv.org/abs/2606.11167)); Li, Y. et al. (2026), *DuplexPO* ([arXiv:2607.07148](https://arxiv.org/abs/2607.07148)).
