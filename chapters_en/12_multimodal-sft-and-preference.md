# Chapter 12: Multimodal SFT, Anti-Forgetting Defenses & Offline Preference Alignment

🌐 [简体中文](../chapters/12_multimodal-sft-and-preference.md) ｜ **English**

> **Prerequisites & Dual-Track Reading Guide**: This chapter sits at **Gate 2b**, continuing directly from [Chapter 11 (Audio Data Engineering, Dataset Curation & Multimodal Pretraining)](11_data-engineering-and-multimodal-pretraining.md) and assuming Chapter 0 foundations (log-likelihood, KL divergence, Gibbs' inequality, and cross-entropy) alongside Chapter 6 omni backbones, Chapter 9 full-duplex turn-taking, and Chapter 11 Stages 1–3 pretraining. **Zero online policy-gradient prerequisites are required here.** Pair your reading with **10 pure-NumPy zero-GPU exercises (`E12-01`–`E12-10`)** in [`chapter10_experiments.py`](../codes/chapters/ch10/chapter10_experiments.py); multi-GPU YAML recipes and bilingual LoRA deployment live in [HB-03](../codes/chapters/ch00/research_en/03_training_sft_and_rl_recipes.md) and [HB-07 Workshop 2](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md).

| Reading Track | Recommended Coverage | Exercises & Next-Step Guidance |
|---|---|---|
| **🌱 First-Pass Core Track (Tracks A / B Required)** | §12.1 SFT adherence & 5 anti-forgetting defenses → §12.2 synthetic spoken chat, multi-stream masks & `varlen` packing → §12.3 Master Alignment Equation & offline DPO/SimPO/KTO → §12.4 | Complete `E12-01`–`E12-10`; continues smoothly into [Chapter 13 §13.1–§13.2](13_audio-reinforcement-learning.md#sec-13-1) |
| **🔬 Second-Pass Deep Dive (Track B Adv. / Track D)** | Full chapter + variational optimal-policy proof + multi-GPU `ms-swift` bilingual LoRA run | Pair with [Appendix C §23.1](23_appendix-advanced-math.md#sec-23-1), [HB-03](../codes/chapters/ch00/research_en/03_training_sft_and_rl_recipes.md) & [HB-07 Workshop 2](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md) |

[Chapter 11](11_data-engineering-and-multimodal-pretraining.md) established million-hour audio governance, four-layer licensing gates, deduplication, and Stages 1–3 four-modality pretraining. Yet a freshly pretrained checkpoint still faces the first post-training chasm before becoming a reliable assistant: **SFT catastrophic forgetting and offline preference mismatch**—naive speech fine-tuning amplifies the "voice tax" by eroding math and formatting skills, while unnormalized pairwise log-likelihoods invite speaking-rate bias and duration sign flips.

This chapter advances in three clean steps: protect existing language intelligence first, engineer leak-free multi-stream packing second, and unify offline preference alignment under one KL-regularized view third. Section §12.1 covers multimodal SFT instruction adherence, five anti-forgetting defenses, and text-replay dynamics; §12.2 bridges Chapter 11's curation funnel into synthetic spoken dialogue, multi-stream loss masking, and zero-pad `varlen` block-diagonal packing; §12.3 introduces **one Master Audio-Alignment Equation + six architectural knobs** spanning Chapters 12–13 and derives offline DPO, SimPO, and unpaired KTO; §12.4 compiles offline failure boundaries, selection matrices, and 10 zero-GPU exercises.

### Chapter Highlights Quick Index (Highlights → Equations / Figures / Experiments)

| Chapter Highlight | Equations | Figures | Experiments / Exercises |
|---|---|---|---|
| Multimodal SFT, MoLoRA Isolation, Replay & Zero-Pad Packing ([§12.1–§12.2](#sec-12-1)) | Eq. (12-1)–Eq. (12-8) | Fig. 166 | [`E12-01`](#e12-01)–[`E12-07`](#e12-07) |
| Master Audio-Alignment Equation & Offline DPO/SimPO/KTO ([§12.3](#sec-12-3)) | Eq. (12-9)–Eq. (12-12) | Fig. 123, Fig. 157 | [`E12-08`](#e12-08)–[`E12-10`](#e12-10) |

---

<a name="sec-12-1"></a>

## 12.1 Multimodal SFT, Instruction Adherence & Anti-Forgetting Defenses

<a name="sec-12-1-1"></a>

### 12.1.1 Handoff from Chapter 11 Pretraining & Multimodal SFT Instruction Adherence

[Chapter 11 §11.5 (including Figure 122)](11_data-engineering-and-multimodal-pretraining.md) already detailed Stages 1–3 of the five-stage pretraining curriculum across Moshi, GLM-4-Voice, Qwen2.5/3/3.5-Omni, Phi-4-Multimodal, MiniCPM-o 4.5, and MiMo-Audio. This section picks up directly at Stage 4 (multimodal and full-duplex SFT), focusing on shaping a hearing-and-speaking base model into an instruction-following conversational assistant without erasing text intelligence.

Post-training audits from 2025–2026 exposed a pervasive failure mode: models scoring strongly on ASR and audio MCQs often fail spoken prompts carrying strict constraints such as word limits, JSON slots, or multi-turn persona shifts. Two diagnostic benchmarks and two sample-efficient SFT paradigms now anchor Stage 4:

- **Quantitative adherence & forgetting probes**: **IFEval-Audio** (Gao et al., `arXiv:2505.16774`) pairs audio with written instructions and checks output format, length and other constraints. **Speech-IFEval** (Lu et al., `arXiv:2505.19037`) compares a speech model with a cascade using its original text model and measures forgetting by the relative difference in instruction-following rates.
- **Sample-efficient self-distilled SFT**: **SALAD** (Cuervo et al., `arXiv:2510.13632`) combines active uncertainty sampling with cross-modal teacher distillation to narrow the speech-text gap using **over `10×` less speech data**; **DeSTA2.5-Audio** (Lu et al., `arXiv:2507.02768`) aligns general hearing on `5M` self-generated QA pairs without external style mismatch; **MiniCPM-o 4.5** (Cui et al., `arXiv:2604.27393`) jointly fine-tunes live audiovisual instructions over `1 Hz` TDM frames.

<a name="sec-12-1-2"></a>

### 12.1.2 Five Engineering Defenses Against the "Voice Tax" & Catastrophic Forgetting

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

For self-generated context distillation (Defense 3, extending Chapter 11 SALAD Eq. `(11-2)` to multi-step SFT sequences), let $\mathbf{X}_a$ denote encoded audio, $\mathbf{X}_t$ its transcript or metadata prompt, $p_{\mathrm{ref}}(\cdot \mid \mathbf{X}_t)$ the frozen text teacher, and $p_\theta(\cdot \mid \mathbf{X}_a)$ the trainable audio student. Token-level forward KL distillation optimizes:

$$
\mathcal{L}_{\mathrm{distill}}(\theta)
= \frac{1}{L}\sum_{i=1}^{L} D_{\mathrm{KL}}\!\left(p_{\mathrm{ref}}\!\left(\cdot \mid \mathbf{X}_t, y_{<i}\right) \,\Big\|\, p_\theta\!\left(\cdot \mid \mathbf{X}_a, y_{<i}\right)\right)
\tag{12-1}
$$

Because the base model generates its own teacher distribution, aligning audio embeddings to equivalent text hidden states drives $\mathcal{L}_{\mathrm{distill}} \to 0$ without disturbing base style, safety boundaries, or reasoning chains.

<a name="sec-12-1-3"></a>

### 12.1.3 Temperature-Scaled Mixing & Text-Replay Forgetting Dynamics

Building on the pretraining mix and Figure 55 Pareto knee in [Chapter 11 §11.5.3](11_data-engineering-and-multimodal-pretraining.md#sec-11-5-3), Stage 4 multimodal SFT multi-task mixing and replay still requires setting two core hyperparameters: sampling weights across imbalanced task domains, and whether pure text replay ratio $\rho_{\mathrm{txt}}$ belongs at `10%`, `50%`, or `80%`. We derive closed-form models for both via the five-step protocol.

Imagine scooping training batches from four water tanks. Scooping strictly proportional to tank volume starves a `1%` rare-dialect tank; scooping equally across all four rapidly drains and overfits the small tank. **Temperature-scaled sampling** provides a smooth exponent dial between those extremes.

Meanwhile, continual pre-training acts like a tug-of-war: audio updates pull weights away from the text optimum while text replay pulls them back, settling into a dynamic steady state.

**Minimal Two-Domain Hand Example (matching `E12-01`)**: Take two domains: high-resource $N_1 = 100$ and low-resource $N_2 = 1$. Natural low-resource share is $p_2(1) = 1/101 \approx 0.009901$. Setting mixing temperature $T_{\mathrm{mix}} = 2$ takes square roots ($100^{1/2} = 10$ and $1^{1/2} = 1$), lifting the rare domain's sampling probability to:

$$
p_2(2) = \frac{1^{1/2}}{100^{1/2} + 1^{1/2}} = \frac{1}{11} \approx 0.090909, \qquad
\kappa_2(2) = \frac{1/11}{1/101} = \frac{101}{11} \approx 9.1818
$$

Raising temperature from $1$ to $2$ amplifies rare-domain visibility more than ninefold while leaving the major domain with `90.9%` dominance.

**General Mixing Law & Forgetting Dynamics**: Across $D$ positive-size domains $\{N_d\}_{d=1}^{D}$ (here $D$ denotes the domain count, distinct from total token budget $D$ in Chapter 11 scaling laws) and temperature $T_{\mathrm{mix}} > 0$, the numerically stable temperature-scaled mixing distribution is:

$$
p_d(T_{\mathrm{mix}})
= \frac{N_d^{1/T_{\mathrm{mix}}}}{\sum_{d'=1}^{D} N_{d'}^{1/T_{\mathrm{mix}}}}
= \frac{\exp\!\left(\frac{1}{T_{\mathrm{mix}}}(\ln N_d - \ln N_{\max})\right)}{\sum_{d'=1}^{D}\exp\!\left(\frac{1}{T_{\mathrm{mix}}}(\ln N_{d'} - \ln N_{\max})\right)}
\tag{12-2}
$$

where $N_{\max} = \max_{d'} N_{d'}$ prevents floating-point overflow on trillion-token counts. Equation `(12-2)` yields each domain's oversampling boost $\kappa_d$ and sampling Shannon entropy $H(p)$:

$$
\kappa_d(T_{\mathrm{mix}}) = \frac{p_d(T_{\mathrm{mix}})}{N_d / \sum_{d'=1}^{D} N_{d'}}, \qquad
H(p) = -\sum_{d=1}^{D} p_d(T_{\mathrm{mix}})\ln p_d(T_{\mathrm{mix}})
\tag{12-3}
$$

Next, model text-replay ratio $\rho \in [0, 1]$ via two-state linear relaxation dynamics. Let normalized text retention $r_{\mathrm{txt}}(s) \in [r_{\min}, 1]$ start at $r_{\mathrm{txt}}(0) = 1$ with forgetting floor $r_{\min} = \mathrm{Acc}_{\mathrm{floor}} / \mathrm{Acc}_{\mathrm{base}}$. Audio fraction $1-\rho$ decays retention toward $r_{\min}$ at rate $\gamma_f$, while text replay fraction $\rho$ restores it toward $1$ at rate $\gamma_r$:

$$
\frac{d r_{\mathrm{txt}}}{ds} = -\gamma_f (1 - \rho)\left(r_{\mathrm{txt}} - r_{\min}\right) + \gamma_r \rho \left(1 - r_{\mathrm{txt}}\right)
\tag{12-4}
$$

Collecting $r_{\mathrm{txt}}$ terms in Eq. `(12-4)` with total relaxation rate $\lambda_{\mathrm{tot}} = \gamma_f (1 - \rho) + \gamma_r \rho$ and steady-state equilibrium $r_{\mathrm{txt}}^{\infty}(\rho) = \frac{\gamma_r \rho + \gamma_f (1 - \rho) r_{\min}}{\lambda_{\mathrm{tot}}}$ yields the standard first-order linear ODE $\frac{d r_{\mathrm{txt}}}{ds} + \lambda_{\mathrm{tot}} r_{\mathrm{txt}} = \lambda_{\mathrm{tot}} r_{\mathrm{txt}}^{\infty}(\rho)$.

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
\tag{12-5}
$$

**Degenerate-limit & experimental checks**:

1. **Mixing temperature (`E12-01`).** Temperature 1 gives natural proportions. Infinite temperature gives uniform sampling. As temperature approaches zero in Eq. (12-2), only the $m$ largest tied domains retain mass, each with probability $1/m$. Entropy approaches $\ln m$, zero only for $m=1$. Budget $B$ gives $E_d=Bp_d/N_d=B\kappa_d/N_{\mathrm{tot}}$ passes. For sizes 2600B, 1800B, 400B, 50B and budget 4850B, temperatures 1, 2, 5 give dialect shares of 1.031%, 5.869%, 14.777%, or 1, 5.69, 14.33 passes. At 1000 the $L_1$ distance to uniform is 0.001364.
2. **Replay boundaries & concavity (`E12-02`)**: Define the recovery-to-forgetting ratio $\eta_r = \gamma_r / \gamma_f$. Dividing numerator and denominator of $r_{\mathrm{txt}}^{\infty}(\rho)$ in Eq. `(12-5)` by $\gamma_f$ rewrites it as $r_{\mathrm{txt}}^{\infty}(\rho) = r_{\min} + (1 - r_{\min})\frac{\eta_r \rho}{(1 - \rho) + \eta_r \rho}$, whose second derivative is $\frac{d^2 r_{\mathrm{txt}}^{\infty}}{d\rho^2} = (1 - r_{\min})\frac{-2\eta_r(\eta_r - 1)}{[1 + (\eta_r - 1)\rho]^3}$. Whenever recovery outpaces forgetting ($\eta_r > 1$; here $\eta_r = 0.0060 / 0.0024 = 2.5$), this curvature is strictly negative: $r_{\mathrm{txt}}^{\infty}(\rho)$ is strictly concave, rising sharply at small $\rho$ and flattening past $\rho \approx 0.50$ to form the Pareto knee. At $\rho = 1$, text holds `0.7800` with `0.0` audio; at $\rho = 0$, audio hits `0.8529` while text drops to `0.3435` (`0.4365` voice tax); at $\rho = 0.50$, text holds `0.6449` and audio reaches `0.7820`, with harmonic mean peaking at $\rho^* = 0.55$ (`0.7086`), matching Moshi (`50%`) and MiMo-Audio (`52%`).
3. **Five-defense head-to-head probe (`E12-03`)**: On an 8D bimodal interference linear probe (text baseline `1.0000`), naive full tuning reaches `0.7937` audio accuracy while text drops to `0.6750`. Adding `50%` text replay recovers text to `0.8438`; SALMONN 12-step activation tuning lifts it to `0.7688`; MoLoRA achieves exact `0.0` text KL drift (`1.0000` text, `0.7375` audio); self-generated KL context distillation achieves both `1.0000` text and top `0.8438` audio accuracy (cross-modal KL `0.0774`).

**Cross-Chapter Figure Link (Chapter 11 Figure 55)**: Both curves are housed in **[Chapter 11 §11.5.3 Figure 55](11_data-engineering-and-multimodal-pretraining.md#sec-11-5-3)**. Its left panel illustrates how $T_{\mathrm{mix}}$ widens rare domains while warning against excessive repetition, and its right panel overlays text accuracy, audio accuracy, and harmonic mean against $\rho_{\mathrm{txt}}$, pinpointing the `0.45–0.55` Pareto knee.

> **Failure boundary.** Fix replay at 5% and use the initial conditions and rates of `E12-02`. Equation (12-5) predicts a text accuracy loss of 9.65 percentage points after 100 steps and 39.20 after 1,000. Replay below 10% alone cannot predict a loss above 15 points. Likewise, epoch counts measure exposure. Test memorization separately by comparing training and held-out examples.

---

<a name="sec-12-2"></a>

## 12.2 SFT Quality Gating, Synthetic Spoken Dialogue & Leak-Free Packing

<a name="sec-12-2-1"></a>

### 12.2.1 Wild-Audio Curation Handoff (→ Chapter 11) & SFT Quality Gating

Complete six-stage wild-audio curation (`Emilia-Pipe`, `Emilia2`, `YODAS v3`, `DuplexChat`), acoustic MinHash deduplication, decontamination, and four-layer commercial licensing gates are covered in full in **[Chapter 11 §11.2–§11.4 (including Figure 54)](11_data-engineering-and-multimodal-pretraining.md)**. Before Stage 4 multimodal SFT or voice fine-tuning, teams still audit every curated shard's yield-versus-precision budget quantitatively.

Let $\mathcal{S}_k \subseteq \mathcal{S}_{k-1}$ denote clips surviving stage $k \in \{1,\dots,6\}$ (matching **Emilia-Pipe** `arXiv:2407.05361`), $d_i$ clip duration, and $c_i \in \{0, 1\}$ true clean-usability ground truth. Duration yield $\eta_k$, precision $\mathrm{Prec}_k$, and residual contamination $\mathrm{Contam}_k$ obey:

$$
\eta_k = \frac{\sum_{i \in \mathcal{S}_k} d_i}{\sum_{i \in \mathcal{S}_0} d_i}, \qquad
\mathrm{Prec}_k = \frac{1}{|\mathcal{S}_k|}\sum_{i \in \mathcal{S}_k} c_i, \qquad
\mathrm{Contam}_k = 1 - \mathrm{Prec}_k
\tag{12-6}
$$

`E12-04` and `E12-05` use 4,000 simulated quality records to interpret [Figure 54 in Chapter 11](11_data-engineering-and-multimodal-pretraining.md#sec-11-3-2). Contamination by clip count falls from 49.20% to 1.43%. Retained duration is 36.24% of the original. Mean DNSMOS reaches 3.598 and mean WER reaches 9.54% on the retained clips. When raising the DNSMOS cutoff from 3.0 to 3.5, weigh purity against lost hours. Before adopting a cutoff, listen to rejected clips to check for excessive removal of dialects or quiet voices.

<a name="sec-12-2-2"></a>

### 12.2.2 Synthetic Spoken Dialogue Engines & Multi-Stream Cross-Entropy Masking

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
\tag{12-7}
$$

Equation `(12-7)` looks dense at first glance, yet unpacking it into a **4-step minimal toy table** makes every mask transparent. Set $T = 4$ (2 content words and 2 silence `<PAD>` steps), $Q = 3$ codebooks, $\alpha_{\mathrm{txt}} = 1$, $\alpha_{\mathrm{sem}} = 10$, $\alpha_{\mathrm{aco}} = 1$, and $\mathbb{I}_{\mathrm{aud}} = 1$:

| Step $t$ | User Mic $U_t$ (Mask) | Assistant Text $W_t$ ($m_t^{\mathrm{txt}}$) | Semantic $\tilde{V}_{t,1}$ ($\alpha_{\mathrm{sem}}$) | Acoustic Residuals $\tilde{V}_{t,2..3}$ ($\alpha_{\mathrm{aco}}$) |
|---|---|---|---|---|
| `t = 1` | Mic audio (**`0` ignored**) | `"Hello"` (**`1.0`**) | Semantic token (**`10.0`**) | 2 residual layers (**`1.0`** each) |
| `t = 2` | Mic audio (**`0` ignored**) | `<PAD>` (**`0.5` down-weighted**) | Semantic token (**`10.0`**) | 2 residual layers (**`1.0`** each) |
| `t = 3` | Mic audio (**`0` ignored**) | `"Please"` (**`1.0`**) | Semantic token (**`10.0`**) | 2 residual layers (**`1.0`** each) |
| `t = 4` | Mic audio (**`0` ignored**) | `<PAD>` (**`0.5` down-weighted**) | Semantic token (**`10.0`**) | 2 residual layers (**`1.0`** each) |

Hand-summing the joint normalizer gives $Z_w = (1.0 + 0.5 + 1.0 + 0.5) + 4 \times (10 + 2 \times 1) = 3.0 + 48.0 = 51.0$. Inside every audio step, the first semantic codebook commands $10 / 12 = 83.33\%$ of the audio weight, preventing high-frequency acoustic residuals from drowning out spoken content.

Equation `(12-7)` encodes three battle-tested recipes, with joint normalizer $Z_w$ summing active text and audio weights (while per-branch diagnostics normalize text by $\sum_t m_t^{\mathrm{txt}}$ and audio by $T(\alpha_{\mathrm{sem}} + (Q-1)\alpha_{\mathrm{aco}})$). First, because silence and inter-word `PAD` frames dominate conversational timelines, Moshi halves text-pad loss weight $m_t^{\mathrm{txt}}$ to `0.5` (`1.0` on content words) to avoid diluting semantic gradients.

Second, the first semantic codebook ($q=1$) governs lexical coherence and receives a much larger weight $\alpha_{\mathrm{sem}}$ than residual acoustic layers $\alpha_{\mathrm{aco}}$ (up to $100\times$ higher in early Moshi recipes). Third, MiMo-Audio sets $\mathbb{I}_{\mathrm{aud}} = 0$ during Stage 1 comprehension warmup with differential learning rates before flipping to `1` in Stage 2.

Experiment `E12-06` verifies 8-codebook multi-stream loss: Stage 1 audio loss equals exact `0.0` (weighted text loss `3.7085`). Enabling Stage 2 with $\alpha_{\mathrm{txt}}=1,\ \alpha_{\mathrm{sem}}=10,\ \alpha_{\mathrm{aco}}=1$ directs `58.82%` ($10/17$) of audio gradient weight onto the semantic codebook, pulling weighted audio loss from `4.50774` (uniform) down to `3.72934` and yielding a joint Eq. `(12-7)` total loss of **`3.72846`**.

![Figure 166: Multi-stream SFT loss-weight matrix (Eq. 12-7) and five anti-forgetting defenses against the voice tax](../figures_en/fig166_concept_multistream_sft_mask_antiforget.png)

Figure 166 brings this section together with §12.1.2 on one reference canvas. Panel `(a)` maps Eq. `(12-7)`'s 5-stream loss mask—zeroing user mic steps, halving assistant `<PAD>` weight, elevating semantic codebooks, and toggling the Stage 1/2 audio gate $\mathbb{I}_{\mathrm{aud}}$—while panel `(b)` summarizes the five §12.1.2 anti-forgetting defenses (`MoLoRA`, `50%` text replay, `Thinker–Talker` isolation, `DeSTA` self-distillation, and `SALMONN` activation tuning).

<a name="sec-12-2-3"></a>

### 12.2.3 Distributed Streaming Loaders, Dynamic Bucketing & FlashAttention `varlen` Packing

Sequential `.tar` streaming (`WebDataset` and `Lhotse` Shar, Żelasko et al., `arXiv:2110.12561`), duration-aware bucketing (`DynamicCutSampler`), and leak-free block-diagonal packing (`FlashAttention varlen` with `cu_seqlens`) are detailed in full in **[Chapter 11 §11.3.3 (including Figure 148)](11_data-engineering-and-multimodal-pretraining.md#sec-11-3-3)**. Rather than repeating storage and I/O mechanics, we directly quantify Stage-4 SFT padding waste and quadratic self-attention overhead.

Let clip $i$'s token length at frame rate $f_r$ be $L_i = \lceil d_i f_r \rceil$. Padding a fixed batch of size $B$ to $L_{\max} = \max_i L_i$ yields exact **padding waste** and **quadratic self-attention compute overhead**:

$$
W_{\mathrm{pad}} = 1 - \frac{\sum_{i=1}^{B} L_i}{B \cdot L_{\max}}, \qquad
\mathrm{Speedup}_{\mathrm{attn}} = \frac{\sum_{b} B_b L_{\max, b}^{2}}{\sum_{i} L_i^{2}}
\tag{12-8}
$$

Equation `(12-8)` exposes quadratic amplification cleanly on a 4-clip hand example: suppose one batch holds token lengths `[10, 12, 15, 100]` (`137` real tokens). Naive zero-padding inflates the tensor to $4 \times 100 = 400$ tokens—a **`65.75%`** padding waste.

Self-attention FLOPs explode even faster, jumping from real block-diagonal work $10^2 + 12^2 + 15^2 + 100^2 = 10{,}469$ to $4 \times 100^2 = 40{,}000$, wasting **`3.82×`** compute! Packing with FlashAttention `varlen` and block-diagonal `cu_seqlens` masks (visualized in [Chapter 11 §11.3.3 Figure 148](11_data-engineering-and-multimodal-pretraining.md)) reclaims all wasted FLOPs with zero leakage.

`E12-07` draws 512 log-normal durations, clips them to 1–45 s, and converts them to lengths at 12.5 Hz. Each sequence fits in a 2048-token container. For longer inputs, define a splitting rule and compare identical useful tokens. The factors below are attention operation ratios from Eq. (12-8). Memory access and scheduling also affect elapsed time.

- **Fixed-16 random padded batches**: **`68.49%`** padding waste (only `31.51%` active tokens).
- **Eight duration buckets.** Simulating a 120 s batch budget gives 20.21% padding waste. Fixed batches require 3.87 times as many attention operations.
- **Simulated FlashAttention `varlen` packing.** The 2048-token containers have 0.90% spare capacity and 99.10% utilization. Fixed batches require 6.53 times as many attention operations. For up to four examples in the first container, a direct check of the block-diagonal causal mask gives total cross-example attention of 0.0.

> **Section Failure Boundary**: Packing concatenated audio dialogues without passing block-diagonal `cu_seqlens` masks and resetting positional indices causes cross-sample attention leakage—bleeding speaker timbre and background noise from an unrelated preceding recording into the current reply.

---

<a name="sec-12-3"></a>

## 12.3 One Master Audio-RL Equation, Six Architectural Knobs & Offline Preference Families

> **Zero-Prerequisite RL Three-Question Micro-Bridge (aligned with [Chapter 13 §13.1](13_audio-reinforcement-learning.md#sec-13-1))**
>
> Before unpacking the master equation and six knobs, anchor three intuitions behind every alignment and policy-gradient formula across Chapters 12–13:
>
> 1. **Why does the probability ratio $\rho_{j,t} = \pi_\theta / \pi_{\mathrm{old}}$ appear? (Off-policy importance sampling)**: Picture $\pi_{\mathrm{old}}$ as yesterday's recorded batch of speech practice rollouts. Today's updated policy $\pi_\theta$ does not need to re-run costly vocoder/ASR sampling on every step; multiplying by $\rho_{j,t}$ unbiasedly re-estimates the new policy gradient from those old samples.
> 2. **Why `clip` $\rho_{j,t}$ inside $[1-\varepsilon_{\mathrm{clip}}, 1+\varepsilon_{\mathrm{clip}}]$? (Proximal trust-region guardrail)**: When a low-probability speech trajectory gets a high reward by chance, $\rho_{j,t}$ can spike tenfold and shove the policy into gibberish collapse. Clipping flattens the slope to zero once the ratio exits the band, locking down single-step movement.
> 3. **Why does group advantage $\hat{A}_j = (R_j - \mu_R)/(\sigma_R + \varepsilon)$ drop the bulky Critic network? (GRPO `ddof=0` & zero-variance stall)**: Sampling $G$ parallel rollouts per prompt lets them serve as each other's baseline. This book strictly uses **population std** $\sigma_R = \sqrt{\frac{1}{G}\sum_{j=1}^G (R_j - \mu_R)^2}$ (NumPy `ddof=0`, not sample std `ddof=1`); when all $G$ replies tie ($\sigma_R = 0$), $R_j - \mu_R \equiv 0 \Rightarrow \hat{A}_j \equiv 0$, zeroing the group gradient.

Even after Stages 1–4 supervised training, autoregressive speech and audio generators suffer **exposure bias**. Picture a `25 Hz` TTS stream: during teacher-forced training, the model always receives ground-truth prior codebooks; at inference, one slightly off-pitch token at frame 12 forces frames 13–20 to condition on a noisy prefix, snowballing into skipped words, repetition loops, hard-word collapse, or robotic monotone prosody.

Chapter 5 §5.5 and Chapter 8 §8.1 defined four verifiable perceptual axes (intelligibility, speaker similarity, naturalness, and paralinguistic affect). Readers opening audio post-training papers often confront over a dozen acronyms—DPO, SimPO, KTO, GRPO, GSPO, DiffRO, DAPO, Flow-GRPO, DuplexPO, and MGRD—and mistake them for a dozen unrelated mathematical frameworks.

The opposite is true. **Before memorizing a single acronym, you only need one unified Master Audio-RL Equation.** Recall plain REINFORCE: sample reply $y$ for audio prompt $x$; if its relative advantage $A(x, y) > 0$, push its log-probability up along $+\nabla_\theta \ln \pi_\theta(y \mid x)$; if $A(x, y) < 0$, push it down; then subtract a KL anchor against frozen reference policy $\pi_{\mathrm{ref}}$ to prevent forgetting.

Writing that intuition with six tunable knobs produces the **unified audio policy-update skeleton** (unnumbered; every post-training algorithm in Chapters 12–13 specializes one or two knobs):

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
> 2. **Compare the two foundational bottom quadrants**: Bottom-left **DPO / SimPO / KTO** cancel the partition function in closed form without rollouts yet remain capped by static datasets (§12.3). Bottom-right **GRPO / GSPO** eliminate the Critic via group-relative advantages and smooth sparse-MoE routing spikes via sequence geometric mean $s_j = (\prod \rho_t)^{1/L}$ (§13.2.1–§13.2.2).
> 3. **Inspect the two audio-specialized top quadrants**: Top-left **DiffRO** (CosyVoice 3) uses Straight-Through Gumbel-Softmax to skip the vocoder and backpropagate frozen ASR/SER rewards straight into `25 Hz` discrete tokens (§13.2.3). Top-right **DuplexPO** (temporal key-window mask `m = 0/1/0`) and **MGRD** (rejecting text shortcut STT, passing acoustic-anchored ATT) pin credit directly to physical acoustic causality (§13.3).

With this 2D map and six knobs in hand, we start in the cleanest bottom-left quadrant—offline preference optimization—and turn each knob sequentially.

<a name="sec-12-3-1"></a>

### 12.3.1 DPO Implicit Rewards & the Audio Duration-Bias Trap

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

Subtracting $r(x, y_l)$ from $r(x, y_w)$ under the same prompt $x$ cancels the intractable normalizer $\beta_{\mathrm{DPO}} \ln Z(x)$ identically! Plugging the difference into the Bradley–Terry win probability $P(y_w \succ y_l \mid x) = \sigma(r(x, y_w) - r(x, y_l))$ compresses RL into binary cross-entropy (full variational proof in Appendix C §23.1).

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
\tag{12-9}
$$

Because $-\ln\sigma(u) = \ln(1 + e^{-u})$, differentiating directly gives $\frac{d}{du}\big(-\ln\sigma(u)\big) = \frac{-e^{-u}}{1 + e^{-u}} = -\frac{1}{1 + e^u} = -\sigma(-u) = -(1 - \sigma(u))$. Applying the chain rule to each log-probability yields clean adaptive gradient weights:

$$
\frac{\partial \mathcal{L}_{\mathrm{DPO}}}{\partial \ln\pi_\theta(y_w \mid x)} = -\beta_{\mathrm{DPO}}\,\sigma(-\Delta_{\mathrm{DPO}}), \qquad
\frac{\partial \mathcal{L}_{\mathrm{DPO}}}{\partial \ln\pi_\theta(y_l \mid x)} = +\beta_{\mathrm{DPO}}\,\sigma(-\Delta_{\mathrm{DPO}})
\tag{12-10}
$$

When rankings are inverted ($\Delta_{\mathrm{DPO}} < 0$), $\sigma(-\Delta_{\mathrm{DPO}}) \to 1$ pushes hard to boost $y_w$ and suppress $y_l$; once separated cleanly, weights decay exponentially. In `E12-08`, analytical gradients match central finite differences within `7.18e-11`.

Guard also against **likelihood displacement**: because Eq. `(12-9)` depends solely on the difference $\ln\pi_\theta(y_w\mid x) - \ln\pi_\theta(y_l\mid x)$, minimizing $\mathcal{L}_{\mathrm{DPO}}$ can push **both** winner and loser log-probabilities downward as long as $y_l$ falls faster, eroding TTS fidelity or inducing mispronunciations. Adding a lightweight winner NLL anchor $-\lambda_{\mathrm{NLL}}\frac{1}{|y_w|}\ln\pi_\theta(y_w\mid x)$ to $\mathcal{L}_{\mathrm{DPO}}$ pins winner likelihood from collapsing.

**Degenerate-limit & audio-specific trap checks**:

1. **Initialization limit**: At step 0 ($\pi_\theta \equiv \pi_{\mathrm{ref}}$), $\Delta_{\mathrm{DPO}} = 0$, loss equals exact $\ln 2 \approx 0.693147$ (`0.0` error in `E12-08`), and gradient weight equals `0.5`.
2. **Audio Duration Scale Bias**: At `12.5–25 Hz`, an expressive, naturally paused winner $y_w$ often runs twice as long as a rushed loser $y_l$. Because per-token log-probabilities are negative, unnormalized sequence sums trigger **length inversion and amplified reference drift** (`E12-08`, $\beta_{\mathrm{DPO}} = 0.1$):

| Candidate Speech (`E12-08` Pair) | Token Length | Mean Log-Prob $\overline{\ln\pi_\theta}$ | Unnormalized Sum | Ref Mean $\overline{\ln\pi_{\mathrm{ref}}}$ | Per-Token Drift × Length |
|---|---:|---:|---:|---:|---:|
| **Expressive Winner $y_w$ (natural pauses)** | **`160` tokens** | **`-1.10`** (`+0.25` better) | **`-176.0`** (`68` lower!) | `-1.02` | `(-0.08) × 160 = -12.8` |
| **Rushed Loser $y_l$ (clipped pacing)** | `80` tokens | `-1.35` | `-108.0` | `-1.42` | `(+0.07) × 80 = +5.6` |

Audio duration scale bias operates along **two distinct pathways**. Pathway 1 is **raw unnormalized sum inversion**: because per-token log-probabilities are negative, doubling length turns a `+0.25/tok` better winner into a `68-nat` lower total (`-176.0` vs. `-108.0`).

Pathway 2 is **length-amplified reference drift**: even relative to $\pi_{\mathrm{ref}}$, tiny per-token shifts scale linearly with length (`-0.08 × 160 = -12.8` vs. `+0.07 × 80 = +5.6`), giving $\Delta_{\mathrm{DPO}} = 0.1(-12.8 - 5.6) = -1.84$. Minimizing $\mathcal{L}_{\mathrm{DPO}}$ on this pair still pushes the longer winner up relative to the loser; however, whenever noisy labels or speed correlations mark shorter clips as winners, unnormalized sums amplify short-utterance updates, so claiming rushed delivery requires matched-content duration and pause measurements.

<a name="sec-12-3-2"></a>

### 12.3.2 SimPO Length Normalization, Unpaired KTO & Terminology Disambiguation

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
\tag{12-11}
$$

Writing $\Delta_{\mathrm{SimPO}} = \frac{\beta_{\mathrm{SimPO}}}{|y_w|}\ln\pi_\theta(y_w\mid x) - \frac{\beta_{\mathrm{SimPO}}}{|y_l|}\ln\pi_\theta(y_l\mid x) - \gamma$ and applying $\frac{d}{du}(-\ln\sigma(u)) = -\sigma(-u)$ gives analytical gradients $\frac{\partial\mathcal{L}_{\mathrm{SimPO}}}{\partial\ln\pi_\theta(y_w\mid x)} = -\frac{\beta_{\mathrm{SimPO}}}{|y_w|}\sigma(-\Delta_{\mathrm{SimPO}})$ and $\frac{\partial\mathcal{L}_{\mathrm{SimPO}}}{\partial\ln\pi_\theta(y_l\mid x)} = +\frac{\beta_{\mathrm{SimPO}}}{|y_l|}\sigma(-\Delta_{\mathrm{SimPO}})$, balancing per-token gradient scale across unequal durations. Why is $\gamma > 0$ mandatory? Without $\pi_{\mathrm{ref}}$ to anchor the margin, setting $\gamma = 0$ already produces $\Delta_{\mathrm{SimPO}} > 0$ whenever the winner edges ahead by a razor-thin `0.01/tok`, prematurely decaying gradients; $\gamma > 0$ enforces a minimum per-token separation $\gamma / \beta_{\mathrm{SimPO}}$ robust to sampling noise.

In experiment `E12-09`, on the same 2:1 duration pair (`160` vs. `80` tokens, $\beta_{\mathrm{SimPO}}=2.0,\ \gamma=0.3$), SimPO yields normalized rewards `-2.20` vs. `-2.70` and a clean positive margin `+0.20` (loss `0.598139`). Doubling both durations and total log-likelihoods produces exact **`0.0`** loss change, proving strict scale invariance.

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
\tag{12-12}
$$

Letting $u_i = \beta_{\mathrm{KTO}} s_i (r_{\mathrm{KL}} - z_0)$ and $\lambda_i \in \{\lambda_D, \lambda_U\}$ with $z_0$ held stop-gradient, differentiating gives $\frac{\partial\mathcal{L}_{\mathrm{KTO}}}{\partial\ln\pi_\theta(y_i\mid x_i)} = -\lambda_i \beta_{\mathrm{KTO}} s_i\,\sigma(u_i)\bigl(1 - \sigma(u_i)\bigr)$. Unlike DPO's $-\ln\sigma(u)$, whose weight stays near `1` on mislabeled outliers, KTO's bounded sigmoid derivative obeys $\sigma(u_i)(1 - \sigma(u_i)) \le 0.25$ and vanishes as $|u_i| \to \infty$, dampening noisy telemetry labels. Stopping gradients through $z_0$ is equally essential—otherwise the optimizer could cheat on negative clips simply by inflating the batch KL baseline $z_0$. Finally, KTO carries a strict class-imbalance failure boundary: effective class weight must satisfy $\frac{\lambda_D n_D}{\lambda_U n_U} \in [1,\, 4/3]$, or skewed production logs overwhelm the update and trigger collapse.

Feel loss aversion via a **2-sample KTO hand calculation**: set $\beta_{\mathrm{KTO}} = 0.2$, $z_0 = 0.25$, $\lambda_D = 1.0$, and $\lambda_U = 1.33$ on one thumbs-up clip ($s=+1, r_{\mathrm{KL}}=+1.0$) and one thumbs-down glitchy clip ($s=-1, r_{\mathrm{KL}}=-1.0$):

- **Positive loss**: $1.0 \times \bigl(1 - \sigma(0.2 \times (1.0 - 0.25))\bigr) = 1 - \sigma(0.15) = \mathbf{0.4626}$;
- **Negative loss**: $1.33 \times \bigl(1 - \sigma(0.2 \times (0.25 - (-1.0)))\bigr) = 1.33 \times (1 - \sigma(0.25)) = 1.33 \times 0.4378 = \mathbf{0.5823}$. The coefficient 1.33 increases this term’s gradient magnitude by 33%. The resulting error rate also depends on the other examples and shared parameters.

In speech synthesis, **TKTO** (`arXiv:2510.05799`) estimates token weights from unpaired preference data for targeted KTO updates. The authors report a `54%` relative reduction in character error rate in their Japanese pronunciation experiment. Related extensions address rater noise and multi-objective balance: **UNO** (`arXiv:2406.00654`, uncertainty-aware), **RIO** (`arXiv:2407.02243`, inverse Bayesian consistency), and **MPO** (`arXiv:2509.00685`, multi-dimensional preference optimization).

Earlier milestones—**MusicRL** (`arXiv:2402.04229`, `300k` music preference RLHF) and **Seed-TTS** (`arXiv:2406.02430`, RL plus self-distillation)—likewise proved perceptual alignment's leverage. Experiment `E12-10` verifies KTO loss (`0.583765`) and analytical gradients across 6 imbalanced unpaired clips to `3.70e-11` finite-difference accuracy.

![Figure 157: DPO duration-scale sign-flip trap vs. length-invariant SimPO margin and unpaired KTO loss-aversion curves](../figures_en/fig157_ch10_dpo_duration_bias_simpo_kto.png)

Figure 157 contrasts both offline preference families directly. In panel `(a)`, raw DPO enters the sign-flip danger zone past length ratio `1.227×` (dropping to `-1.84` in `E12-08` at `2.0×`), whereas length-normalized SimPO holds an invariant `+0.20` margin; in panel `(b)`, unpaired KTO with $\lambda_U = 1.33$ exhibits bounded loss-aversion weighting (`0.4626` positive vs. `0.5823` negative).

Offline preference optimization is clean and stable, yet capped by static datasets—the policy cannot explore better reasoning chains or prosodic pacing online. In [Chapter 13](13_audio-reinforcement-learning.md), we cross into the right and upper quadrants of Figure 123—starting from a self-contained three-page episodic MDP and clipped importance-sampling primer (§13.1) before dissecting online verifiable RL, flow-matching RL, differentiable token optimization, and critical-window full-duplex alignment.

<a id="omni-mini-8a"></a>

> **🔧 Omni-Mini Zero-GPU Station 8a / 9 (Day 12 · Anti-Voice-Tax Text Replay Knee & Offline DPO Gradients)**
> Building on [Station 7](10_voice-agent-engineering.md#omni-mini-7), solve for the text-replay Pareto knee during multimodal SFT and compute exact offline `DPO` implicit reward margins and gradient weights in pure NumPy (sharing package `ch10` with Chapter 13).
>
> - **Verify reference oracle**: `python3 -m codes.chapters.ch10.chapter10_experiments --exercise E12-02` and `--exercise E12-08`
> - **Zero-leakage student workspace**: Complete `todo_e10_02_text_replay_pareto` and `todo_e10_08_dpo_margin_and_grad` in `codes/chapters/ch10/student/stubs.py`, then check with `--mode student --check-student`.
> - **Next stop**: For non-differentiable black-box metrics like `WER` and barge-in yield windows, continue to [Chapter 13 · Station 8b](13_audio-reinforcement-learning.md#omni-mini-8b).

---

<a name="sec-12-4"></a>

## 12.4 Failure Boundaries, Engineering Selection Matrix & 10 Zero-GPU Exercises (`E12-01` – `E12-10`)

<a name="sec-12-4-1"></a>

### 12.4.1 Falsifiable Failure-Boundary Ledger

Before launching multimodal SFT, sequence packing, or offline preference alignment at cluster scale, audit these five falsifiable failure boundaries:

1. **Text replay and forgetting.** Compare replay ratios and parameter isolation at equal update counts. Report changes in mathematics, instruction following, and audio tasks separately. The forgetting rates in `E12-02` serve the simulation.
2. **Repeated exposure in a small domain.** Combine budget and sampling probability to estimate passes. If exposure rises and held-out performance falls, check for shared templates across training and test data.
3. **Unmasked sequence packing leaks speaker timbre**: Concatenating audio dialogues without block-diagonal `cu_seqlens` masks and position resets bleeds preceding voices and noise floors into the active utterance.
4. **High DNSMOS gates**. Figure 54 retains 6.95% of duration at 3.9 and 4.15% at 4.0. Check diversity separately by voice and emotion.
5. **DPO length risk**. A negative margin indicates a current ranking error. Check post-training duration distributions on matched content at different speaking rates.

<a name="sec-12-4-2"></a>

### 12.4.2 Engineering Selection Matrix: Multimodal SFT & Offline Preference Alignment

| Scenario & Primary Constraint | Recommended Starting Path | Critical Configuration & Guardrails | Cross-Chapter & Handbook Links |
|---|---|---|---|
| **Zero-regression speech SFT (small/mid GPU)** | Frozen LLM + MoLoRA (Phi-4-Multimodal) or self-distillation (DiVA / DeSTA2.5 / SALAD) | Bypass audio adapters on text paths; audit forgetting via `IFEval-Audio`/`Speech-IFEval` | Ch. 11 §11.1; `HB-03`; `HB-07` Workshop 2 |
| **Native omni pretraining & wild data curation** | 5-stage curriculum + 4-layer CI license gate + acoustic MinHash + `~50%` text replay | Full scaling laws, curation funnels, A/V sync, and collapse defenses live in Chapter 11 | **Chapter 11 (full)**; `HB-06 §1A` |
| **Offline TTS & expressive dialogue alignment** | SimPO (wide duration spread / VRAM saving), KTO/TKTO (unpaired logs), or `UltraVoice` | Audit length ratios against rushed speech; distinguish SimPO vs. `SimEvolve` (originally `SimPOTrans`) | Ch. 5 4D reward interface |

<a name="sec-12-4-3"></a>

### 12.4.3 10 Zero-GPU Hands-On Exercises (`E12-01` – `E12-10`)

Run the command below from the repository root to deterministically reproduce this chapter's 10 SFT and offline-preference experiments on a standard laptop CPU (the internal package directory remains frozen as `codes/chapters/ch10`, accepting both canonical IDs `E12-01`–`E12-10` and legacy aliases `E10-01`–`E10-10`):

```bash
.venv/bin/python -m codes.chapters.ch10.chapter10_experiments --lang en --exercise E12-01
```

All 10 exercises follow a **T1–T2 two-tier progression** aligned 1:1 with Sections §12.1–§12.3:

| Exercise Tier | Exercise IDs | Chapter Section | Target Skills & Prerequisites |
|---|---|---|---|
| **T1 Warm-Up** | `E12-01`–`E12-05` | §12.1, §12.2.1 | Master temperature mixing, text-replay dynamics, five anti-forgetting defenses & Emilia curation funnel |
| **T2 Hand Math** | `E12-06`–`E12-10` | §12.2.2–§12.3 | Compute multi-stream masks, `varlen` packing, DPO duration bias, SimPO invariance & KTO loss aversion |

> **Study Workflow**: Estimate the key numbers or predict the parameter perturbation before expanding `💡 Hint`, `🔑 Key Step`, and `✅ Final Answer`, then cross-check with `chapter10_experiments.py`.

<a id="e12-01"></a>

#### E12-01: `[T1 Warm-Up]` Temperature-Scaled Multi-Domain Mixing and Rare-Dialect Limits

Using the temperature-scaled sampling law $p_d \propto N_d^{1/T_{\mathrm{mix}}}$ from Eqs. `(12-2)`–`(12-3)`, solve two mixing problems:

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

<a id="e12-02"></a>

#### E12-02: `[T1 Warm-Up]` Voice-Tax Text-Replay Dynamics and the Pareto Knee

Evaluate the closed-form continual-pretraining ODE in Eqs. `(12-4)`–`(12-5)` with base text accuracy $0.78$, forgetting floor $0.30$, audio ceiling $0.86$, rates $\gamma_f = 0.0024$, $\gamma_r = 0.0060$, $\gamma_a = 0.0048$, and $S = 1000$ steps. Compute text accuracy, voice-tax drop, and audio accuracy at text-replay ratios $\rho \in \{0, 0.50, 1.0\}$, then locate the optimal ratio $\rho^*$ maximizing the bimodal harmonic mean.

**Try Changing Parameters**: Extend $S$ to `5000` steps in `voice_tax_replay_retention()` and observe how closely $\rho = 0$ text accuracy approaches the `0.30` forgetting floor.

<details>
<summary>💡 Hint</summary>

1. **Normalized floor $r_{\min}$**: Convert $r_{\min} = 0.30 / 0.78 \approx 0.3846$ first, solve for $r_{\mathrm{txt}}(S)$, and multiply back by $\mathrm{Acc}_{\mathrm{base}} = 0.78$.
2. **Harmonic mean penalizes imbalance**: $2ab/(a+b)$ collapses strictly to `0` whenever either modality hits `0` (such as audio at $\rho = 1$).

</details>

<details>
<summary>🔑 Key Step</summary>

With total relaxation rate $\lambda_{\mathrm{tot}} = \gamma_f(1 - \rho) + \gamma_r \rho$ evaluated at $S = 1000$, Eqs. `(12-4)`–`(12-5)` produce three clear regimes:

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

<a id="e12-03"></a>

#### E12-03: `[T1 Warm-Up]` Head-to-Head Comparison of Five Anti-Forgetting Defenses

Compare in-sample results on 160 simulated eight-dimensional, four-class examples used for both fitting and evaluation. Use 80 steps at base rate 0.15 for full tuning and 50% replay. Rank-2 MoLoRA multiplies the rate by 1.4. The SALMONN simulation scales the update by 0.35 to generate targets and adds 12 steps at 3.5 times the rate. KL distillation in Eq. (12-1) uses a multiplier of $0.85\times0.45$. The training budgets differ. Assess generalization separately.

**Try Changing Parameters**: Raise MoLoRA rank from `2` to `4` in `molora_activation_distill_compare()` and predict whether audio accuracy approaches self-distillation while text KL drift stays identically `0.0`.

<details>
<summary>💡 Hint</summary>

1. **Physical isolation vs. dynamic balance**: Only architectures freezing base text weights completely (MoLoRA and frozen-backbone KL distillation) guarantee exact `0.0` text KL drift.
2. **Why SALMONN tunes only 12 steps**: Activation tuning lifts LoRA masking; running too many steps re-induces overfitting.

</details>

<details>
<summary>🔑 Key Step</summary>

Split the five defenses by whether base text weights move: unfrozen full fine-tuning drops text accuracy to $0.6750$ while replay and activation tuning trade off text retention against audio adaptation; freezing the text backbone under MoLoRA or self-generated KL distillation algebraically locks pure-text KL drift at exactly $0.0$.

</details>

<details>
<summary>✅ Final Answer</summary>

At fixed seed, all five defenses compare head-to-head in a single unified table:

| Anti-Forgetting Defense | Text Acc ($\uparrow$) | Audio Acc ($\uparrow$) | Key Drift Characteristic |
|---|---:|---:|---|
| **Naive full fine-tuning** | $0.6750$ | $0.7937$ | Overwrites text weights heavily |
| **$50\%$ text replay** | $0.8438$ | $0.6813$ | Recovers text; dilutes audio gradients |
| **SALMONN activation tuning** | $0.7688$ | $0.7438$ | 12 lightweight steps partially restore text |
| **MoLoRA frozen backbone** | $1.0000$ | $0.7375$ | Exact $0.0$ text KL drift via routing |
| **Self-generated KL distillation** | $1.0000$ | $0.8438$ | Cross-modal KL $0.0774$; best on both |

</details>

<a id="e12-04"></a>

#### E12-04: `[T1 Warm-Up]` Six-Stage Emilia-Pipe Wild-Audio Curation Funnel

Simulate six Emilia-Pipe filtering stages on $4,000$ synthetic quality records ($15.22\ \mathrm{h}$ raw audio spanning clean speech, music-backed speech, multi-speaker overlap, low-SNR noise, and ASR hallucinations): standardization, source separation, diarization (purity $\ge 0.80$), VAD segmentation ($3$–$30\ \mathrm{s}$), ASR filtering ($\mathrm{WER} \le 25\%$), and acoustic gating ($\mathrm{DNSMOS} \ge 3.0$, $\mathrm{SNR} \ge 10\ \mathrm{dB}$). Audit yield, precision, contamination, DNSMOS, and WER via Eq. `(12-6)`.

**Try Changing Parameters**: Disable stage `S2` source separation in `emilia_quality_funnel_sim()` and predict how many percentage points final duration yield drops.

<details>
<summary>💡 Hint</summary>

1. **Duration yield, not clip count**: Eq. `(12-6)` defines $\eta_k$ by surviving hours over raw hours so tiny silent fragments do not skew corpus estimates.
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

<a id="e12-05"></a>

#### E12-05: `[T1 Warm-Up]` DNSMOS Quality Threshold Yield–Precision Pareto Sweep

Holding stages 1–5 of `E12-04` fixed over the same $4,000$ simulated quality records, sweep the final DNSMOS gate across $2.0$, $2.5$, $3.0$, $3.5$, and $4.0$. Compare duration retention, clean precision, and mean retained DNSMOS across all five points, explaining why $3.0$ marks a trade-off in this simulation.

**Try Changing Parameters**. Compare thresholds `3.0` and `3.5` in `emilia_threshold_sweep()`. How many hours of speech are lost on average per percentage point of purity gained? For which use cases is raising the threshold to `3.5` worthwhile?

<details>
<summary>💡 Hint</summary>

1. **Watch the marginal cliff**: Moving `2.5 → 3.0` buys almost `+5 pp` purity for `-3.5 pp` duration; moving `3.0 → 3.5` buys only `+1.43 pp` purity while discarding nearly `40%` of remaining hours.
2. **Chapter 11**. Compare Figure 54 with the ten individual clips in `E11-02`.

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

<a id="e12-06"></a>

#### E12-06: `[T2 Hand Math]` Multi-Stream Masked Cross-Entropy (Moshi Weighting & MiMo Stages)

Consider an 8-codebook audio-text model ($T = 20$ steps, text vocab $32$, audio vocab $64$) where $50\%$ of text positions are padding tokens down-weighted by $0.5$. Codebook 1 carries semantic tokens ($\alpha_{\mathrm{sem}} = 10.0$) and codebooks 2–8 carry acoustic residuals ($\alpha_{\mathrm{aco}} = 1.0$). Using Eq. `(12-7)`, compare Stage 1 (audio loss masked off) vs. Stage 2 (audio enabled), and contrast weighted vs. equal-weighted ($\alpha_{\mathrm{sem}} = 1.0$) audio losses and semantic weight share.

**Try Changing Parameters**: Raise $\alpha_{\mathrm{sem}}$ to `100.0` (early Moshi recipe) in `multistream_ce_loss_masked()` and hand-compute the new semantic audio gradient share.

<details>
<summary>💡 Hint</summary>

1. **Per-step denominator**: Total audio weight per step is $\alpha_{\mathrm{sem}} + (Q - 1)\alpha_{\mathrm{aco}} = 10 + 7 \times 1 = 17$, giving semantic share $10 / 17$.
2. **Joint vs. branch normalization**: Stage-2 total loss divides by joint $Z_w$, whereas standalone audio diagnostics divide by $17 T$.

</details>

<details>
<summary>🔑 Key Step</summary>

Evaluating Eq. `(12-7)` under the fixed seed gives:

- **Stage 1 (understanding warm-up)**: Weighted text cross-entropy equals $3.7085$, while audio weights are zeroed so audio loss is strictly $0.0$.
- **Stage 2 (joint generation)**: Raw semantic codebook loss is $3.03742$ vs. mean acoustic residual loss $4.71779$. The semantic codebook commands an audio gradient share of

$$
w_{\mathrm{sem}} = \frac{\alpha_{\mathrm{sem}}}{\alpha_{\mathrm{sem}} + 7\alpha_{\mathrm{aco}}} = \frac{10}{10 + 7} = 58.82\%.
$$

</details>

<details>
<summary>✅ Final Answer</summary>

Weighted audio loss therefore drops to $3.72934$, and combining text and weighted audio under the Eq. `(12-7)` joint denominator $Z_w$ gives a Stage-2 total loss of **$3.72846$**; equal weighting ($1:1$) lets the seven high-entropy acoustic layers dominate, raising audio loss to $4.50774$.

</details>

<a id="e12-07"></a>

#### E12-07: `[T2 Hand Math]` Lhotse Dynamic Bucketing vs. FlashAttention `varlen` Packing

On $512$ heavy-tailed log-normal audio clips ($1$–$45\ \mathrm{s}$ at $12.5\ \mathrm{Hz}$), evaluate Eq. `(12-8)` across three batching strategies: naive fixed batching ($B = 16$), Lhotse 8-bucket dynamic duration sampling ($120\ \mathrm{s}$ max batch), and FlashAttention `varlen` packing into $2048$-token containers with block-diagonal `cu_seqlens` masks. Compare padding waste, self-attention FLOP speedup, and cross-example leakage.

**Try Changing Parameters**: Reduce bucket count from `8` to `2` in `lhotse_dynamic_bucket_and_varlen()` and predict how sharply dynamic-bucketing padding waste rebounds.

<details>
<summary>💡 Hint</summary>

1. **Quadratic amplification**: Never estimate attention speedup as `1 / active_ratio`—self-attention FLOPs scale as $L_{\max}^2$, so `68%` padding wastes over `6×` attention compute.
2. **Leakage boundary**: Leak-free packing requires block-diagonal `cu_seqlens` masks (Chapter 11 Figure 148).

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

<a id="e12-08"></a>

#### E12-08: `[T2 Hand Math]` DPO Hand Derivation, Gradient Check, and Audio Duration Bias

For Eqs. `(12-9)`–`(12-10)` with $\beta_{\mathrm{DPO}} = 0.2$, take $\ln\pi_\theta(y_w) = -10.0$, $\ln\pi_\theta(y_l) = -14.0$, $\ln\pi_{\mathrm{ref}}(y_w) = -12.0$, and $\ln\pi_{\mathrm{ref}}(y_l) = -13.0$. Compute the DPO margin, loss, analytical gradient with respect to $\ln\pi_\theta(y_w)$, and exact loss at $\pi_\theta = \pi_{\mathrm{ref}}$.

Next, test a $2:1$ duration pair (expressive winner: $160$ tokens at $-1.10$/tok; rushed loser: $80$ tokens at $-1.35$/tok; skewed reference at $-1.02$/tok vs. $-1.42$/tok, $\beta_{\mathrm{DPO}} = 0.1$) for raw sequence-gap inversion and length-amplified DPO margin.

**Try Changing Parameters**: Scale $\beta_{\mathrm{DPO}}$ from `0.2` up to `2.0` in `dpo_loss_and_grad()` and watch how rapidly gradient weight $\sigma(-\Delta_{\mathrm{DPO}})$ saturates toward zero.

<details>
<summary>💡 Hint</summary>

1. **Watch the double negatives**: Implicit reward difference is $(\ln\pi_\theta(y_w) - \ln\pi_{\mathrm{ref}}(y_w)) - (\ln\pi_\theta(y_l) - \ln\pi_{\mathrm{ref}}(y_l))$; keep signs carefully paired on $y_l$.
2. **Length magnifies drift**: Sequence log-prob equals `length × mean_log_prob`, so `160` tokens turn a tiny `-0.08/tok` reference mismatch into `-12.8`.

</details>

<details>
<summary>🔑 Key Step</summary>

Plugging into Eq. `(12-9)` yields the implicit reward margin:

$$
\Delta_{\mathrm{DPO}} = 0.2 \times \bigl[(-10.0 - (-12.0)) - (-14.0 - (-13.0))\bigr] = 0.2 \times (2.0 + 1.0) = 0.600000.
$$

</details>

<details>
<summary>✅ Final Answer</summary>

Thus $\mathcal{L}_{\mathrm{DPO}} = \ln(1 + e^{-0.6}) = 0.437488$, and Eq. `(12-10)` gives gradient $-0.2\,\sigma(-0.6) = -0.070869$ (matching central finite differences to $7.18 \times 10^{-11}$). At $\pi_\theta = \pi_{\mathrm{ref}}$, $\Delta_{\mathrm{DPO}} = 0$ and the loss equals $\ln 2 = 0.693147$ exactly (error $0.0$).

For 160 and 80 tokens the current log probabilities are $-176,-108$, with reference $160(-1.02)=-163.2$ and $80(-1.42)=-113.6$. Holding the reference fixed gives $\Delta=0.1(-12.8-5.6)=-1.84$. From $L=\ln(1+e^{-\Delta})$, the two partials are $-0.1\sigma(1.84)=-0.086295$ and $+0.086295$. Gradient descent favors the longer winner. Swapping labels reverses the direction.

</details>

<a id="e12-09"></a>

#### E12-09: `[T2 Hand Math]` SimPO Length Normalization and Exact Scale Invariance

Apply reference-free SimPO (Eq. `(12-11)`, $\beta_{\mathrm{SimPO}} = 2.0$, $\gamma = 0.3$) to the duration-mismatched audio pair from `E12-08` ($|y_w| = 160$, $\ln\pi_\theta(y_w) = -176.0$; $|y_l| = 80$, $\ln\pi_\theta(y_l) = -108.0$). Compute the length-normalized rewards, margin, and loss, then verify exact invariance when both lengths and log-probabilities double ($320$ and $160$ tokens).

**Try Changing Parameters**: Raise target margin $\gamma$ from `0.3` to `0.8` in `simpo_loss_and_grad()` and predict whether $\Delta_{\mathrm{SimPO}}$ flips negative and increases gradient magnitude.

<details>
<summary>💡 Hint</summary>

1. **Divide by individual lengths first**: Eq. `(12-11)` normalizes each utterance by its own token length $|y_w|$ or $|y_l|$ before multiplying by $\beta_{\mathrm{SimPO}}$ and subtracting $\gamma$.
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

<a id="e12-10"></a>

#### E12-10: `[T2 Hand Math]` KTO Unpaired Preference Optimization and Loss-Aversion Gradients

Evaluate KTO (Eq. `(12-12)`, $\beta_{\mathrm{KTO}} = 0.2$, $\lambda_D = 1.0$, $\lambda_U = 1.33$, baseline $z_0 = 0.25$) on six unpaired audio clips—two desirable followed by four undesirable—with policy log-probabilities $[-8.0, -9.5, -11.0, -10.5, -13.0, -12.0]$ and reference log-probabilities $[-9.0, -9.5, -10.5, -11.5, -12.0, -11.5]$. Compute total loss, desirable vs. undesirable mean losses, and finite-difference gradient agreement.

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

---

**Handbook Handoff & Next Chapter Navigation**:

- **Multi-GPU SFT & Offline Alignment Recipes**: Full `ms-swift` / `LLaMA-Factory` configurations live in **[HB-03](../codes/chapters/ch00/research_en/03_training_sft_and_rl_recipes.md)**, and the 500-clip bilingual `Qwen2.5-Omni` LoRA capstone lives in **[HB-07 Workshop 2](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md)**; variational KL-optimal policy proofs live in **[Appendix C §23.1](23_appendix-advanced-math.md#sec-23-1)**; for interactive online policy-gradient contrast, open **[Lab 5](../assets/readme/lab/lab05_grpo_diffro_alignment.html?lang=en)**.
- **Next Chapter Navigation**: Offline preference optimization is clean and stable, yet bounded by static logs—the policy cannot actively explore sharper reasoning chains or crisp full-duplex turn timing online. Continue to **[Chapter 13: Online Audio Reinforcement Learning, Flow-RL & Full-Duplex Alignment](13_audio-reinforcement-learning.md)**, opening with a three-page episodic MDP and clipped importance-sampling primer (§13.1) before tackling GRPO/GSPO, Flow-GRPO, DiffRO, and DuplexPO.

---

## Primary References and Further Reading

1. **Multimodal SFT, Instruction Adherence, Anti-Forgetting & Streaming Packing**: Żelasko, P. et al. (2021), *Lhotse* ([arXiv:2110.12561](https://arxiv.org/abs/2110.12561)); Tang, C. et al. (2023), *SALMONN* ([arXiv:2310.13289](https://arxiv.org/abs/2310.13289)); He, H. et al. (2024), *Emilia* ([arXiv:2407.05361](https://arxiv.org/abs/2407.05361)); Xie, Z. & Wu, C. (2024), *Mini-Omni & VoiceAssistant-400K* ([arXiv:2408.16725](https://arxiv.org/abs/2408.16725)); Fang, Q. et al. (2024), *LLaMA-Omni & InstructS2S-200K* ([arXiv:2409.06666](https://arxiv.org/abs/2409.06666)); Défossez, A. et al. (2024), *Moshi* ([arXiv:2410.00037](https://arxiv.org/abs/2410.00037)); Held, W. et al. (2024), *DiVA* ([arXiv:2410.02678](https://arxiv.org/abs/2410.02678)); Chen, Y. et al. (2024), *VoiceBench* ([arXiv:2410.17196](https://arxiv.org/abs/2410.17196)); Wang, X. et al. (2024), *Freeze-Omni* ([arXiv:2411.00774](https://arxiv.org/abs/2411.00774)); Zeng, A. et al. (2024), *GLM-4-Voice* ([arXiv:2412.02612](https://arxiv.org/abs/2412.02612)); Abouelenin, A. et al. (2025), *Phi-4-Multimodal* ([arXiv:2503.01743](https://arxiv.org/abs/2503.01743)); Xu, J. et al. (2025), *Qwen2.5-Omni* ([arXiv:2503.20215](https://arxiv.org/abs/2503.20215)) & *Qwen3-Omni* ([arXiv:2509.17765](https://arxiv.org/abs/2509.17765)); Gao, Y. et al. (2025), *IFEval-Audio* ([arXiv:2505.16774](https://arxiv.org/abs/2505.16774)); Lu, K.-H. et al. (2025), *Speech-IFEval* ([arXiv:2505.19037](https://arxiv.org/abs/2505.19037)) & *DeSTA2.5-Audio* ([arXiv:2507.02768](https://arxiv.org/abs/2507.02768)); Lin, Y. et al. (2025), *VERA* ([arXiv:2509.26542](https://arxiv.org/abs/2509.26542)); Cuervo, S. et al. (2025), *SALAD* ([arXiv:2510.13632](https://arxiv.org/abs/2510.13632)); Xiaomi MiMo-Audio Core Team (2025), *MiMo-Audio* ([arXiv:2512.23808](https://arxiv.org/abs/2512.23808)); Cui, J. et al. (2026), *MiniCPM-o 4.5* ([arXiv:2604.27393](https://arxiv.org/abs/2604.27393)); Xie, Z. et al. (2025), *Audio-Reasoner* ([arXiv:2503.02318](https://arxiv.org/abs/2503.02318)).
2. **Offline Preference Optimization & Audio Alignment (DPO / SimPO / KTO)**: Rafailov, R. et al. (2023), *Direct Preference Optimization* ([arXiv:2305.18290](https://arxiv.org/abs/2305.18290)); Ethayarajh, K. et al. (2024), *KTO* ([arXiv:2402.01306](https://arxiv.org/abs/2402.01306)); Cideron, G. et al. (2024), *MusicRL* ([arXiv:2402.04229](https://arxiv.org/abs/2402.04229)); Zhang, D. et al. (2024), *SpeechAlign* ([arXiv:2404.05600](https://arxiv.org/abs/2404.05600)); Majumder, N. et al. (2024), *Tango 2* ([arXiv:2404.09956](https://arxiv.org/abs/2404.09956)); Meng, Y. et al. (2024), *SimPO* ([arXiv:2405.14734](https://arxiv.org/abs/2405.14734)); Chen, C. et al. (2024), *UNO* ([arXiv:2406.00654](https://arxiv.org/abs/2406.00654)); Anastassiou, P. et al. (2024), *Seed-TTS* ([arXiv:2406.02430](https://arxiv.org/abs/2406.02430)); Hu, Y. et al. (2024), *RIO* ([arXiv:2407.02243](https://arxiv.org/abs/2407.02243)); Gao, X. et al. (2024), *Emo-DPO* ([arXiv:2409.10157](https://arxiv.org/abs/2409.10157)); Luo, R. et al. (2025), *OpenOmni* ([arXiv:2501.04561](https://arxiv.org/abs/2501.04561)); *FPO* ([arXiv:2502.02950](https://arxiv.org/abs/2502.02950)); *INTP* ([arXiv:2505.04113](https://arxiv.org/abs/2505.04113)); Huang, A. et al. (2025), *Step-Audio-AQAA* ([arXiv:2506.08967](https://arxiv.org/abs/2506.08967)); Xia, K. et al. (2025), *MPO* ([arXiv:2509.00685](https://arxiv.org/abs/2509.00685)); *ARDM-DPO* ([arXiv:2509.18928](https://arxiv.org/abs/2509.18928)); Kotoge, R. et al. (2025), *TKTO* ([arXiv:2510.05799](https://arxiv.org/abs/2510.05799)); Tu, W. et al. (2025), *UltraVoice* ([arXiv:2510.22588](https://arxiv.org/abs/2510.22588)); *Step-Audio-EditX* ([arXiv:2511.03601](https://arxiv.org/abs/2511.03601)); Tan, H. et al. (2026), *SimPOTrans* (two-stage simultaneous translation RL, distinct from SimPO, [arXiv:2610.35042](https://arxiv.org/abs/2610.35042)).
