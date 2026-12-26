# Chapter 12: Multimodal Instruction Tuning, Anti-Forgetting Defenses, and Offline Preference Optimization

🌐 [简体中文](../chapters/12_multimodal-sft-and-preference.md) ｜ **English**

> **Prerequisites & Dual-Track Reading Guide (as of 2026-12-25)**: This chapter forms **Gate 2b**, following directly from [Chapter 11 (Audio Data Engineering, Dataset Governance, and Multimodal Pretraining)](11_data-engineering-and-multimodal-pretraining.md). It assumes Chapter 0 foundations in log-likelihood, KL divergence, and cross-entropy, together with Chapter 6 multi-stream omni backbones, Chapter 9 full-duplex turn-taking, and Chapter 11 Stages 1–3 pretraining. The focus here is offline post-training without online rollouts: **multimodal SFT, anti-forgetting text replay, pad-free variable-length packing, and offline preference alignment (DPO, SimPO, and KTO)**. The chapter pairs with **10 pure-NumPy, zero-GPU exercises (`E12-01`–`E12-10`)** in [`chapter10_experiments.py`](../codes/chapters/ch10/chapter10_experiments.py); multi-GPU recipes and bilingual LoRA workflows live in [HB-03](../codes/chapters/ch00/research_en/03_training_sft_and_rl_recipes.md) and [HB-07 Workshop 2](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md).

| Reading Track | Recommended Coverage | Exercises & Next-Step Guidance |
|---|---|---|
| **First-Pass Core Track (Tracks A / B Required)** | §12.1 Five anti-forgetting defenses and text-replay ODE → §12.2 multi-stream masking and `varlen` packing → §12.3 offline DPO / SimPO / KTO → §12.4 | Prioritize the 5 core exercises, pair with [Sim-09](../assets/readme/lab/sim09_data_mix_replay.html?lang=en), then continue to [Chapter 13 §13.1](13_audio-reinforcement-learning.md#sec-13-1) |
| **Second-Pass Deep Dive & Practice (Track B Adv. / D)** | Expand all collapsible proofs + compare offline frameworks `ms-swift` and `LLaMA-Factory` in practice | Complete all 10 exercises alongside [Appendix C §23.1](23_appendix-advanced-math.md#sec-23-1), [HB-03](../codes/chapters/ch00/research_en/03_training_sft_and_rl_recipes.md), and [HB-07 Workshop 2](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md) |

An audio foundation model leaving the [Chapter 11](11_data-engineering-and-multimodal-pretraining.md) pretraining pipeline still stands behind the first post-training gate before becoming a reliable spoken assistant: **SFT catastrophic forgetting and offline preference mismatch**. Feeding speech instructions naively magnifies the "voice tax", eroding the original text model's mathematical reasoning and format adherence. At the same time, unnormalized pairwise preference log-likelihoods invite sign flips and speaking-rate bias across utterances of unequal length.

This chapter proceeds in three clear steps: safeguard base text intelligence first, establish leak-free multi-stream packing second, and deliver offline preference alignment third. Section 12.1 examines instruction-following degradation, five anti-forgetting defenses, and text-replay dynamics. Section 12.2 unpacks synthetic spoken dialogues, multi-stream loss masking, and zero-pad `varlen` block-diagonal packing. Section 12.3 develops offline DPO, length-normalized SimPO, and unpaired KTO, while §12.4 consolidates failure boundaries, offline framework comparisons, and tiered exercises.

### Chapter Highlights Quick Index (Topic → Equations / Figures / Experiments)

| Chapter Topic | Equations | Figures / Micro-Simulator | Experiments / Exercises |
|---|---|---|---|
| Instruction adherence, five anti-forgetting defenses, and text-replay ODE ([§12.1](#sec-12-1)) | Eqs. (12-1), (12-4)–(12-5) | [Sim-09](../assets/readme/lab/sim09_data_mix_replay.html?lang=en) (links to Fig. 55) | [`E12-01`](#e12-01)–[`E12-03`](#e12-03) |
| Synthetic spoken dialogue, multi-stream loss masking, and `varlen` packing ([§12.2](#sec-12-2)) | Eqs. (12-6)–(12-8) | Fig. 166 (links to Figs. 54, 148) | [`E12-04`](#e12-04)–[`E12-07`](#e12-07) |
| Offline preference alignment: DPO sign-flip trap, SimPO fix, and KTO ([§12.3](#sec-12-3)) | Eqs. (12-9)–(12-12) | Fig. 12-SVG, Fig. 157 | [`E12-08`](#e12-08)–[`E12-10`](#e12-10) |

---

<a name="sec-12-1"></a>

## 12.1 Multimodal Instruction Tuning, Adherence Audits, and Anti-Forgetting Defenses

<a name="sec-12-1-1"></a>

### 12.1.1 Handoff from Pretraining and Multimodal Instruction-Adherence Diagnostics

[Chapter 11 §11.5 (including Figure 122)](11_data-engineering-and-multimodal-pretraining.md) laid out Stages 1–3 of the five-stage pretraining curriculum. Upon entering Stage 4 multimodal supervised fine-tuning (SFT), evaluation benchmarks reveal a recurring pathology: models that score strongly on ASR and audio multiple-choice questions often drop markedly in compliance when spoken prompts impose word limits, JSON schemas, or persona shifts.

In response, researchers and engineers have converged on two diagnostic benchmarks and a set of sample-efficient alignment recipes:

- **Quantitative adherence and forgetting probes**: **IFEval-Audio** (Gao et al., `arXiv:2505.16774`) pairs audio clips with textual instructions to verify format and length constraints. **Speech-IFEval** (Lu et al., `arXiv:2505.19037`) compares an end-to-end speech model against a cascade built on its original text LLM, quantifying forgetting via the relative gap in instruction-following rate.
- **Sample-efficient self-distillation and full-duplex SFT**: **SALAD** (Cuervo et al., `arXiv:2510.13632`) selects high-uncertainty examples for cross-modal teacher distillation, narrowing the speech-text reasoning gap with over `10×` less speech data. **DeSTA2.5-Audio** (Lu et al., `arXiv:2507.02768`) uses 5M base-generated audio QA pairs to avoid external style mismatch, while the edge model **MiniCPM-o 4.5** (Cui et al., `arXiv:2604.27393`) jointly fine-tunes hearing, vision, and speaking over a 1 Hz audiovisual TDM template.

<a name="sec-12-1-2"></a>

### 12.1.2 Five Engineering Defenses Against the "Voice Tax" and Catastrophic Forgetting

Injecting auditory perception into a text LLM triggers three coupled degradations. The **Voice Tax** causes accuracy on spoken prompts to lag far behind identical text queries—for instance, VERA (`arXiv:2509.26542`) records native spoken math accuracy plunging from `74.8%` to `6.1%`, a gap also cataloged by VoiceBench (`arXiv:2410.17196`). **Catastrophic forgetting** occurs when full-parameter speech updates overwrite base knowledge and safety boundaries, while **task overfitting** during extended short-transcript training suppresses long-form emergent reasoning.

Engineering practice has established five complementary anti-forgetting defenses acting on parameter isolation, scaling regularization, target distributions, data mixing, and modular topology:

1. **Frozen backbone plus modality-routed adapters (MoLoRA)**: **Phi-4-Multimodal** (`arXiv:2503.01743`) and **Freeze-Omni** (`arXiv:2411.00774`) lock `100%` of base text weights and activate dedicated low-rank matrices $\mathrm{LoRA}_A$ and projectors only on audio paths. Pure-text queries bypass the audio branch entirely, guaranteeing zero drift on text algebraically.
2. **SALMONN Activation Tuning**: LoRA yields an effective weight $\mathbf{W}' = \mathbf{W} + \frac{\alpha}{r}\mathbf{B}\mathbf{A}$—picture base weight $\mathbf{W}$ as the narrator's native voice, adapter $\mathbf{B}\mathbf{A}$ as an add-on audio speaker, and $\alpha / r$ as its **external volume knob**. **SALMONN** (`arXiv:2310.13289`) showed that short-transcript overfitting is merely an oversized knob masking the backbone: turning $\alpha / r$ down to `~2.0` at inference restores cross-modal emergence, and tuning for `~12` steps on a few self-generated long replies at full scale removes the suppression permanently.
3. **Self-generated cross-modal context distillation**: External human labels deviate stylistically from the base model's native distribution. **DiVA** (`arXiv:2410.02678`) passes transcripts into the frozen text base as a teacher and pulls the audio student toward it via forward KL divergence, surpassing earlier full-tuned models with `~3,500 h` of data at under `1%` of the compute; **DeSTA2.5-Audio** scales this approach to `DeSTA-AQA5M`.
4. **Roughly `50%` pure-text replay**: When full-parameter unfreezing is needed for deep acoustic reasoning, every batch must preserve roughly half pure-text replay. **Moshi** (`arXiv:2410.00037`) keeps `50%` text in Stage 1, **MiMo-Audio** (`arXiv:2512.23808`) uses `2.6T` text against `2.4T` audio (`~52%` text), and **GLM-4-Voice** (`arXiv:2412.02612`) synthesizes interleaved audio-text streams directly from web prose.
5. **Thinker–Talker decoupling and sparse MoE**: **Qwen2.5-Omni** (`arXiv:2503.20215`) and **Qwen3-Omni** (`arXiv:2509.17765`) keep semantic planning inside the Thinker while isolating high-rate acoustic codebook prediction in a separate Talker, preventing acoustic residual gradients from eroding core language representations.

The token-level forward KL objective for Defense 3 (self-generated cross-modal context distillation) is:

$$
\mathcal{L}_{\mathrm{distill}}(\theta)
= \frac{1}{L}\sum_{i=1}^{L} D_{\mathrm{KL}}\!\left(p_{\mathrm{ref}}\!\left(\cdot \mid \mathbf{X}_t, y_{<i}\right) \,\Big\|\, p_\theta\!\left(\cdot \mid \mathbf{X}_a, y_{<i}\right)\right)
\tag{12-1}
$$

| Symbol | Role | Plain Meaning | Dimension, Unit, and Range |
|---|---|---|---|
| $\theta$ | Parameters | Trainable student parameters (audio projector, adapters, or unfrozen weights) | Real parameter vector $\theta \in \mathbb{R}^{P}$ |
| $\mathbf{X}_a,\ \mathbf{X}_t$ | Inputs | Encoded audio feature sequence and matching text transcript embeddings | $\mathbf{X}_a \in \mathbb{R}^{T_a \times d_{\mathrm{model}}}$, $\mathbf{X}_t \in \mathbb{R}^{T_t \times d_{\mathrm{model}}}$ |
| $y_{<i},\ \cdot,\ \mathcal{V}$ | Context | Reply prefix $(y_1,\dots,y_{i-1})$ before step $i$, next-token slot, and shared vocabulary | $y_{<i} \in \mathcal{V}^{i-1}$, vocabulary size $\lvert \mathcal{V} \rvert$ |
| $p_{\mathrm{ref}}(\cdot \mid \mathbf{X}_t, y_{<i})$ | Reference | Frozen text base model's next-token teacher distribution at step $i$ | Probability simplex $\Delta^{\lvert \mathcal{V} \rvert - 1}$ |
| $p_\theta(\cdot \mid \mathbf{X}_a, y_{<i})$ | Target | Audio student's next-token probability distribution at step $i$ under $\theta$ | Probability simplex $\Delta^{\lvert \mathcal{V} \rvert - 1}$ |
| $L,\ D_{\mathrm{KL}}$ | Loss | Target reply length and natural-log forward KL divergence (zero at exact match) | $L \in \mathbb{Z}_{\ge 1}$ (tokens); $D_{\mathrm{KL}}, \mathcal{L}_{\mathrm{distill}} \ge 0$ (`nats`) |

Once the projector maps acoustic features onto the equivalent text latent space, $\mathcal{L}_{\mathrm{distill}}$ approaches zero without altering the language backbone. The table below summarizes the head-to-head `E12-03` 8D linear-probe benchmark (text baseline `1.0000`) across all five defenses:

| Anti-Forgetting Defense (`E12-03` Benchmark) | Text Acc | Audio Acc | Drift / Alignment Metric | Operational Profile |
|---|---:|---:|---:|---|
| Naive full fine-tuning (no guard) | `0.6750` | `0.7937` | Severe text drop | Heaviest voice tax |
| `50%` pure-text replay | `0.8438` | `0.6813` | Major forgetting cut | Suited to full-param CPT |
| SALMONN 12-step activation tuning | `0.7688` | `0.7438` | Mild recovery | Lifts short-transcript suppression |
| **MoLoRA frozen text backbone** | **`1.0000`** | `0.7375` | Text KL drift **`0.0`** | Algebraic zero-drift guarantee |
| **Self-generated KL distill (Eq. `12-1`)** | **`1.0000`** | **`0.8438`** | Cross-modal KL `0.0774` | Zero text loss & top audio acc |

<a name="sec-12-1-3"></a>

### 12.1.3 Text-Replay Forgetting Dynamics (ODE) and the Pareto Knee

Temperature-scaled multi-domain mixing ($p_d \propto N_d^{1/T_{\mathrm{mix}}}$) and its oversampling trade-offs were derived in full in [Chapter 11 §11.5.3 (including Figure 55)](11_data-engineering-and-multimodal-pretraining.md#sec-11-5-3); the formulas are summarized in the collapsible card below for quick reference. Once full-parameter fine-tuning begins in Stage 4, the decisive control knob becomes the **pure-text replay ratio $\rho \in [0, 1]$**.

<details data-pdf-mode="open-compact"><summary>Formula Review: Temperature-Scaled Multi-Domain Mixing and Oversampling Boost (Links to Ch. 11 and E12-01)</summary>

Given $D$ corpus domains with positive sizes $\{N_d\}_{d=1}^{D} > 0$ and mixing temperature $T_{\mathrm{mix}} > 0$, the log-stable mixing distribution, relative oversampling boost, and Shannon entropy are defined as (verified numerically in `E12-01`):

$$
p_d(T_{\mathrm{mix}})
= \frac{N_d^{1/T_{\mathrm{mix}}}}{\sum_{d'=1}^{D} N_{d'}^{1/T_{\mathrm{mix}}}}
= \frac{\exp\!\left(\frac{1}{T_{\mathrm{mix}}}(\ln N_d - \ln N_{\max})\right)}{\sum_{d'=1}^{D}\exp\!\left(\frac{1}{T_{\mathrm{mix}}}(\ln N_{d'} - \ln N_{\max})\right)}
\tag{12-2}
$$

$$
\kappa_d(T_{\mathrm{mix}}) = \frac{p_d(T_{\mathrm{mix}})}{N_d / \sum_{d'=1}^{D} N_{d'}}, \qquad
H(p) = -\sum_{d=1}^{D} p_d(T_{\mathrm{mix}})\ln p_d(T_{\mathrm{mix}})
\tag{12-3}
$$

Here $N_d > 0$ is the raw size of domain $d$ in shared units (tokens or hours), $N_{\max} = \max_{d' \in \{1,\dots,D\}} N_{d'}$ prevents log-sum-exp overflow, and $T_{\mathrm{mix}} > 0$ is dimensionless. The sampling probability $p_d(T_{\mathrm{mix}}) \in (0, 1)$ sums to $1$, the oversampling factor $\kappa_d(T_{\mathrm{mix}}) > 0$ equals $1$ when unadjusted, and the Shannon entropy $H(p) \in [0, \ln D]$ is measured in `nats`.

On the two-domain hand example $N = [100, 1]$ at $T_{\mathrm{mix}} = 2$, $p_2 = 1/11 \approx 0.090909$ and $\kappa_2 = 101/11 \approx 9.1818\times$. On the four-domain corpus (`2600B / 1800B / 400B / 50B`), dialect shares at $T_{\mathrm{mix}} \in \{1, 2, 5\}$ are `1.031% / 5.869% / 14.777%`, and $T_{\mathrm{mix}} = 1000$ sits at $L_1 = 0.001364$ from uniform. Under budget $B$, domain $d$ averages $E_d = B p_d / N_d$ epochs.

</details>

**Intuition**: Picture full-parameter fine-tuning as a tug-of-war split into two terms: a **decay term** $-\gamma_f(1-\rho)(r_{\mathrm{txt}} - r_{\min})$ (the larger the audio share $1-\rho$ and distance above floor $r_{\min}$, the harder it drags retention down) and a **recovery term** $+\gamma_r\rho(1 - r_{\mathrm{txt}})$ (the larger the text-replay share $\rho$ and gap below `1`, the faster it restores retention). Setting decay equal to recovery ($\frac{dr_{\mathrm{txt}}}{ds} = 0$) solves for the dynamic equilibrium $r_{\mathrm{txt}}^{\infty}(\rho)$.

#### Core Equation 1: First-Order Text-Replay ODE and Bimodal Closed-Form Solution (`E12-02`)

$$
\frac{d r_{\mathrm{txt}}}{ds} = -\gamma_f (1 - \rho)\left(r_{\mathrm{txt}} - r_{\min}\right) + \gamma_r \rho \left(1 - r_{\mathrm{txt}}\right)
\tag{12-4}
$$

Here $r_{\mathrm{txt}}(s)$ is the normalized text-retention ratio at step $s$, $\rho \in [0, 1]$ is the pure-text replay ratio, and $\gamma_f, \gamma_r > 0$ are the forgetting and recovery rates. With total relaxation rate $\lambda_{\mathrm{tot}} = \gamma_f(1 - \rho) + \gamma_r\rho$, the gap to equilibrium decays exponentially, yielding the closed-form bimodal trajectories:

$$
\begin{aligned}
r_{\mathrm{txt}}^{\infty}(\rho) &= \frac{\gamma_r \rho + \gamma_f (1 - \rho) r_{\min}}{\gamma_f (1 - \rho) + \gamma_r \rho}, \qquad
r_{\mathrm{txt}}(S) = r_{\mathrm{txt}}^{\infty}(\rho) + \left(1 - r_{\mathrm{txt}}^{\infty}(\rho)\right) e^{-\lambda_{\mathrm{tot}} S}, \\
\mathrm{Acc}_{\mathrm{txt}}(\rho, S) &= \mathrm{Acc}_{\mathrm{base}}\, r_{\mathrm{txt}}(S), \qquad
\mathrm{Acc}_{\mathrm{aud}}(\rho, S) = \mathrm{Acc}_{\mathrm{ceil}}\left(1 - e^{-\gamma_a (1 - \rho) S}\right)
\end{aligned}
\tag{12-5}
$$

| Symbol | Role | Plain Meaning | Dimension, Unit, and Range |
|---|---|---|---|
| $s,\ S$ | Steps | Current step and total Stage-4 fine-tuning optimization steps | $s \in [0, S]$, $S \in \mathbb{Z}_{\ge 1}$ (optimization steps) |
| $r_{\mathrm{txt}}(s)$ | State | Normalized text retention at step $s$ (starting from $r_{\mathrm{txt}}(0) = 1$) | Dimensionless $\in [r_{\min}, 1]$ |
| $\rho$ | Control | Fraction of pure-text replay samples in every training batch | Scalar $\in [0, 1]$ |
| $\gamma_f,\ \gamma_r,\ \gamma_a$ | Rates | Audio forgetting rate, text recovery rate, and audio skill acquisition rate | Positive scalars (per optimization step) |
| $\lambda_{\mathrm{tot}}$ | Auxiliary | Total relaxation rate $\lambda_{\mathrm{tot}} = \gamma_f(1 - \rho) + \gamma_r\rho$ | Positive scalar (per step); sets speed toward $r_{\mathrm{txt}}^{\infty}$ |
| $r_{\min},\ \mathrm{Acc}_{\mathrm{floor}}$ | Bounds | Audio-only long-run retention floor $r_{\min} = \mathrm{Acc}_{\mathrm{floor}} / \mathrm{Acc}_{\mathrm{base}}$ and floor accuracy | $r_{\min} \in (0, 1)$, $\mathrm{Acc}_{\mathrm{floor}} \in (0, \mathrm{Acc}_{\mathrm{base}})$ |
| $\mathrm{Acc}_{\mathrm{base}},\ \mathrm{Acc}_{\mathrm{ceil}}$ | Baselines | Original pure-text accuracy and theoretical ceiling on the audio task | Dimensionless ratios $\in (0, 1]$ |
| $\mathrm{Acc}_{\mathrm{txt}},\ \mathrm{Acc}_{\mathrm{aud}}$ | Outputs | Text and audio accuracies after $S$ replay fine-tuning steps | $\mathrm{Acc}_{\mathrm{txt}} \in [\mathrm{Acc}_{\mathrm{floor}}, \mathrm{Acc}_{\mathrm{base}}]$, $\mathrm{Acc}_{\mathrm{aud}} \in [0, \mathrm{Acc}_{\mathrm{ceil}})$ |

> **30-Second Sanity Check** (`E12-02`): Set $\mathrm{Acc}_{\mathrm{base}} = 0.78$, $\mathrm{Acc}_{\mathrm{floor}} = 0.30$ ($r_{\min} \approx 0.3846$), $\mathrm{Acc}_{\mathrm{ceil}} = 0.86$, $\gamma_f = 0.0024$, $\gamma_r = 0.0060$, $\gamma_a = 0.0048$, and $S = 1000$. Four operating points are compared below; optimal knee **`ρ* = 0.55`** matches empirical Moshi (`50%`) and MiMo-Audio (`52%`) schedules:

| Text Replay $\rho$ | Rate $\lambda_{\mathrm{tot}}$ | Equilibrium $r_{\mathrm{txt}}^{\infty}$ | Text Acc $\mathrm{Acc}_{\mathrm{txt}}$ | Audio Acc $\mathrm{Acc}_{\mathrm{aud}}$ | Bimodal Harmonic Mean |
|---|---:|---:|---:|---:|---:|
| `0.00` (audio-only) | `0.00240` | `0.3846` | **`0.3435`** (`-0.4365`) | `0.8529` | `0.4898` |
| `0.50` (`50%` replay) | `0.00420` | `0.8242` | **`0.6449`** | **`0.7820`** | `0.7069` |
| **`0.55` (optimal knee)** | `0.00438` | `0.8483` | **`0.6631`** | **`0.7608`** | **`0.7086`** |
| `1.00` (text-only) | `0.00600` | `1.0000` | `0.7800` | `0.0000` | `0.0000` |

<details data-pdf-mode="open-compact"><summary>Proof: Deviation Substitution for Eq. 12-4 and Strict Concavity Behind the Pareto Knee</summary>

1. **Intuitive substitution (no integrating factor needed)**: Collect $r_{\mathrm{txt}}$ terms on the right side of Eq. `(12-4)` into $\frac{d r_{\mathrm{txt}}}{ds} = -\lambda_{\mathrm{tot}}\bigl(r_{\mathrm{txt}} - r_{\mathrm{txt}}^{\infty}(\rho)\bigr)$. Define the deviation from equilibrium $u(s) \triangleq r_{\mathrm{txt}}(s) - r_{\mathrm{txt}}^{\infty}(\rho)$. Because $r_{\mathrm{txt}}^{\infty}(\rho)$ is constant in $s$, the ODE simplifies to standard exponential decay $\frac{du}{ds} = -\lambda_{\mathrm{tot}} u$, with solution $u(S) = u(0) e^{-\lambda_{\mathrm{tot}} S}$. Substituting $u(0) = 1 - r_{\mathrm{txt}}^{\infty}(\rho)$ back into $r_{\mathrm{txt}}(S) = r_{\mathrm{txt}}^{\infty}(\rho) + u(S)$ produces Eq. `(12-5)`.
2. **Strict concavity and knee mechanism**: Let $\eta_r = \gamma_r / \gamma_f$ denote the recovery-to-forgetting ratio, so $r_{\mathrm{txt}}^{\infty}(\rho) = r_{\min} + (1 - r_{\min})\frac{\eta_r \rho}{(1 - \rho) + \eta_r \rho}$. Differentiating twice gives $\frac{d^2 r_{\mathrm{txt}}^{\infty}}{d\rho^2} = (1 - r_{\min})\frac{-2\eta_r(\eta_r - 1)}{[1 + (\eta_r - 1)\rho]^3}$. Whenever recovery outpaces forgetting ($\eta_r > 1$; in `E12-02`, $\eta_r = 2.5$), the second derivative is strictly negative: text retention climbs steeply at low $\rho$ and flattens beyond `0.50`, creating a smooth harmonic-mean knee in `0.45–0.60` (see [Chapter 11 Figure 55](11_data-engineering-and-multimodal-pretraining.md#sec-11-5-3)).

</details>

> **Failure Boundary**: Fixing text replay at `5%` under the `E12-02` rates, Eq. `(12-5)` predicts a text drop of `9.65` percentage points after `100` steps and `39.20` points after `1,000` steps. Whether severe forgetting occurs depends on step count, learning rate, and parameter isolation; a replay share below `10%` alone does not guarantee a drop exceeding `15` points.

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim09_data_mix_replay.html?lang=en&embed=1" data-sim-title="Sim-09 Kernel Lab: Multi-Domain Temperature Mixing and Text-Replay Anti-Forgetting ODE Pareto Knee">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Micro-Simulator: Sim-09 Kernel Lab — Multi-Domain Temperature Mixing and Text-Replay Anti-Forgetting Pareto Knee
      <span class="sim-embed-sub">Load on demand · Drag mixing temperature T_mix, text-replay ratio ρ_txt, and continued-pretraining steps S (100–2000, fixed η_r = 2.5), toggle frozen backbone (μ_iso = ∞; see Chapter 11 Eq. 11-10), and test long-audio DPO vs. SimPO sign flips in Tab 3</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Expand Interactive Micro-Simulator</button>
      <a class="btn-link" href="../assets/readme/lab/sim09_data_mix_replay.html?lang=en">Open Fullscreen</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

> **Standalone Full-Screen Version**: [Micro-Simulator Sim-09: Multi-Domain Mixing Temperature and Text-Replay Anti-Forgetting Lab](../assets/readme/lab/sim09_data_mix_replay.html?lang=en) (zero-install offline runtime).

---

<a name="sec-12-2"></a>

## 12.2 Synthetic Spoken Dialogues, Multi-Stream Masking, and Pad-Free Sequence Packing

<a name="sec-12-2-1"></a>

### 12.2.1 Wild-Audio Quality-Gate Handoff (Back-Reference to Chapter 11)

The six-stage wild-audio curation funnel (Emilia-Pipe, Emilia2, YODAS v3, DuplexChat), acoustic deduplication, and four-layer commercial licensing gates were detailed in [Chapter 11 §11.2–§11.4 (including Figure 54)](11_data-engineering-and-multimodal-pretraining.md). Before Stage 4 fine-tuning begins, teams simply audit the duration yield and clean precision of incoming shards. The metric formulas and 4,000-clip threshold sweep are housed in the collapsible card below to avoid repeating Chapter 11.

<details data-pdf-mode="open-compact"><summary>Extended Audit: SFT Ingestion Quality-Gate Metrics and DNSMOS Threshold Sweep (Links to Ch. 11 Fig. 54, E12-04, and E12-05)</summary>

Let $\mathcal{S}_0$ be the raw ingested clip set, $\mathcal{S}_k \subseteq \mathcal{S}_{k-1}$ the clips surviving stage $k \in \{1, \dots, 6\}$ (following Emilia-Pipe, `arXiv:2407.05361`) with count $|\mathcal{S}_k| \ge 1$, clip duration $d_i > 0$ (in `s`), and clean-label indicator $c_i \in \{0, 1\}$ (`1` clean, `0` contaminated). Duration yield $\eta_k \in [0, 1]$, clean precision $\mathrm{Prec}_k \in [0, 1]$, and residual contamination $\mathrm{Contam}_k \in [0, 1]$ satisfy:

$$
\eta_k = \frac{\sum_{i \in \mathcal{S}_k} d_i}{\sum_{i \in \mathcal{S}_0} d_i}, \qquad
\mathrm{Prec}_k = \frac{1}{|\mathcal{S}_k|}\sum_{i \in \mathcal{S}_k} c_i, \qquad
\mathrm{Contam}_k = 1 - \mathrm{Prec}_k
\tag{12-6}
$$

Across the 4,000 simulated quality records in `E12-04` and `E12-05` (`15.22 h` raw), six-stage filtering retains `5.52 h` (`36.24%` duration yield), cutting contamination from `49.20%` down to `1.43%` (`98.57%` precision) while raising mean DNSMOS to `3.598` and lowering mean WER to `9.54%`. Lifting the DNSMOS gate from `2.5` to `3.0` sacrifices just `3.52` percentage points of duration while raising precision from `93.89%` to `98.57%`. Pushing further to `3.5` or `4.0` slashes retention to `21.65%` and `4.15%`, so engineers should audition rejected clips beforehand to avoid stripping dialects and quiet voices.

</details>

<a name="sec-12-2-2"></a>

### 12.2.2 Synthetic Spoken Dialogue Engines and Multi-Stream Loss Masking

Real-world recordings rarely supply large-scale dual-track corpora for multi-turn spoken assistant QA, mid-turn barge-in recovery, or acoustic chain-of-thought. Modern SFT pipelines therefore rely on a four-step synthesis engine. First, **spoken rewriting** strips Markdown tables and code blocks while injecting pauses and backchannels, as in **VoiceAssistant-400K** (`arXiv:2408.16725`) and **InstructS2S-200K** (`arXiv:2409.06666`). Second, **multi-voice rendering or token-only shortcuts** assign diverse zero-shot cloned voices to user turns and a fixed persona voice to the assistant, while **GLM-4-Voice** maps text straight into discrete speech tokens via a lightweight model to bypass neural vocoders.

Third, **dual-track full-duplex mixing** aligns user channel $U(t)$ and assistant channel $A(t)$ on a shared clock, injecting barge-in cutoffs, short backchannels, and random room impulse responses (RIRs) for noise robustness. Fourth, **acoustic chain-of-thought and hard preference pairs** add reasoning and expressive contrast, exemplified by **Audio-Reasoner**'s `1.2M` `CoTA` traces (`arXiv:2503.02318`) and **Step-Audio-EditX** emotion-edit pairs (`arXiv:2511.03601`).

When dual-stream, multi-codebook sequences enter autoregressive cross-entropy training, **loss masking and codebook weighting** determine whether silence and acoustic residuals drown out semantic gradients. Start with the **one-line three-block skeleton**:

> **Three-Block Skeleton**: `Total Loss = -(1 / Effective Weight) × Sum over Frames [ (1) Assistant Text Block + Audio Switch × ( (2) Layer-1 Semantic Block + (3) Layers 2..Q Residual Acoustic Block ) ]`

Two design choices make the formula click immediately. First, **each frame follows a strict word → semantic → residual order**: predict assistant word $W_t$ from causal history $\mathcal{H}_{<t}$, condition on $W_t$ to predict layer-1 semantic code $\tilde{V}_{t,1}$, and then condition on earlier layers $\tilde{V}_{t,<q}$ to fill in acoustic details. Second, **why weight `<PAD>` silence at `0.5` instead of `0` or `1`?** Zero weight stops the model from ever learning when to stay quiet, while weight `1` lets long stretches of silence dilute content-word gradients; Moshi's `0.5` compromise preserves turn rhythm without drowning out spoken words (user mic $U_t$ stays masked at `0`).

#### Core Equation 2: Multi-Stream Loss Masking and Stage Audio Gate (`E12-06`)

Let $\pi_\theta$ denote the conditional policy probability of the multi-stream autoregressive model (identical to $p_\theta$ in Eq. `12-1`, standardized as $\pi_\theta$ across post-training chapters per global notation `N5`), $T$ the total sequence steps, and the tilde `~` the time-delayed audio token stream aligned across codebook depth (see Chapter 6 delay patterns):

$$
\begin{aligned}
\mathcal{L}_{\mathrm{ms}}(\theta)
&= -\frac{1}{Z_w}\sum_{t=1}^{T}\Biggl[
\alpha_{\mathrm{txt}}\, m_t^{\mathrm{txt}}\ln \pi_\theta\!\left(W_t \mid \mathcal{H}_{<t}\right) \\
&\qquad + \mathbb{I}_{\mathrm{aud}}\Biggl(
\alpha_{\mathrm{sem}}\ln \pi_\theta\!\left(\tilde{V}_{t,1}\mid \mathcal{H}_{<t}, W_t\right)
+ \sum_{q=2}^{Q}\alpha_{\mathrm{aco}}\ln \pi_\theta\!\left(\tilde{V}_{t,q}\mid \mathcal{H}_{<t}, W_t, \tilde{V}_{t,<q}\right)
\Biggr)\Biggr], \\
Z_w &= \sum_{t=1}^{T}\alpha_{\mathrm{txt}}\, m_t^{\mathrm{txt}} + \mathbb{I}_{\mathrm{aud}}\, T\!\left(\alpha_{\mathrm{sem}} + (Q - 1)\alpha_{\mathrm{aco}}\right)
\end{aligned}
\tag{12-7}
$$

| Symbol | Role | Plain Meaning | Dimension, Unit, and Range |
|---|---|---|---|
| $\pi_\theta$ | Policy | Multi-stream autoregressive conditional policy (same object as $p_\theta$ in Eq. `12-1`) | Probability $\in (0, 1]$; log-prob $\ln\pi_\theta \le 0$ (`nats`) |
| $T,\ Q$ | Dimensions | Total dialogue time steps and total number of audio codebook layers | Positive integers $T \ge 1$, $Q \ge 1$ |
| $W_t,\ \tilde{V}_{t,q},\ \tilde{V}_{t,<q}$ | Targets | Step-$t$ assistant text token, delayed layer-$q$ audio token, and layers $1\dots q-1$ prefix | Discrete indices, $q \in \{1,\dots,Q\}$; user mic $U_t$ masked to `0` |
| $\mathcal{H}_{<t}$ | Context | Multi-stream causal history before step $t$ (user mic, assistant text, and audio) | Strictly causal context prefix |
| $m_t^{\mathrm{txt}}$ | Control | Assistant text step mask: `1.0` on content words, `0.5` on silence `<PAD>` | Scalar $\in \{0, 0.5, 1.0\}$ |
| $\alpha_{\mathrm{txt}},\ \alpha_{\mathrm{sem}},\ \alpha_{\mathrm{aco}}$ | Control | Weights for text stream, layer-1 semantic codebook, and layers $2..Q$ acoustic residuals | Positive scalars; typical ratio `1 : 10 : 1` |
| $\mathbb{I}_{\mathrm{aud}}$ | Switch | Stage audio-loss master switch (`0` in MiMo-Audio Stage 1; `1` from Stage 2 onward) | Binary indicator $\in \{0, 1\}$ |
| $Z_w$ | Normalizer | Joint effective weight denominator scaling text and active audio gradients together | Positive scalar |

> **30-Second Sanity Check**: Start with the 4-step toy table below ($T = 4, Q = 3, \alpha_{\mathrm{txt}} = 1, \alpha_{\mathrm{sem}} = 10, \alpha_{\mathrm{aco}} = 1, \mathbb{I}_{\mathrm{aud}} = 1$). The joint denominator is $Z_w = (1.0 + 0.5 + 1.0 + 0.5) + 4 \times (10 + 2 \times 1) = 3.0 + 48.0 = \mathbf{51.0}$, and the semantic layer claims $10 / 12 = \mathbf{83.33\%}$ of audio weight. In the 8-codebook `E12-06` run ($Q = 8, T = 20$), Stage 1 audio loss is exact **`0.0`** (text loss `3.7085`); Stage 2 assigns $10 / (10 + 7) = \mathbf{58.82\%}$ audio weight to layer 1, cutting weighted audio loss from `4.50774` (uniform) to `3.72934` and joint loss to **`3.72846`**.

| Time Step $t$ | User Mic Stream $U_t$ | Assistant Text $W_t$ ($m_t^{\mathrm{txt}}$) | Semantic Codebook $\tilde{V}_{t,1}$ ($\alpha_{\mathrm{sem}}$) | Acoustic Residuals $\tilde{V}_{t,2..3}$ ($\alpha_{\mathrm{aco}}$) |
|---|---|---|---|---|
| `t = 1` | Mic audio (`0` masked) | `"Hello"` (`1.0`) | Semantic token (`10.0`) | 2 residual layers (`1.0` each) |
| `t = 2` | Mic audio (`0` masked) | `<PAD>` (`0.5` halved) | Semantic token (`10.0`) | 2 residual layers (`1.0` each) |
| `t = 3` | Mic audio (`0` masked) | `"Please"` (`1.0`) | Semantic token (`10.0`) | 2 residual layers (`1.0` each) |
| `t = 4` | Mic audio (`0` masked) | `<PAD>` (`0.5` halved) | Semantic token (`10.0`) | 2 residual layers (`1.0` each) |

<details data-pdf-mode="open-compact"><summary>Proof: Decomposition of Joint Denominator vs. Per-Branch Diagnostics</summary>

Per-branch diagnostics normalize text loss by $\sum_t m_t^{\mathrm{txt}}$ and audio loss by $T(\alpha_{\mathrm{sem}} + (Q - 1)\alpha_{\mathrm{aco}})$, so the joint loss $\mathcal{L}_{\mathrm{ms}}$ is exactly the convex combination of the two branch losses weighted by their effective denominator shares $\frac{\sum_t \alpha_{\mathrm{txt}} m_t^{\mathrm{txt}}}{Z_w}$ and $\frac{\mathbb{I}_{\mathrm{aud}} T(\alpha_{\mathrm{sem}} + (Q-1)\alpha_{\mathrm{aco}})}{Z_w}$.

</details>

> **Failure Boundary**: Setting equal weights across all codebooks ($\alpha_{\mathrm{sem}} = \alpha_{\mathrm{aco}} = 1$) in an 8-layer or deeper RVQ multi-stream model lets the 7 high-entropy acoustic residual layers consume `87.5%` of the audio gradient, degrading lexical coherence and causing frequent word drops.

![Figure 166: Multi-stream SFT loss-weight matrix (Eq. 12-7) and five anti-forgetting defenses suppressing the voice tax](../figures_en/fig166_concept_multistream_sft_mask_antiforget.png)

**Three-Question Guide to Figure 166**: (1) **Why is the user microphone row in top panel `(a)` shaded completely gray at `0.0`?** Because user speech is an external conditioning input rather than a prediction target; zeroing it stops the model from wasting capacity fitting user-side background noise. (2) **Within the audio block, why does layer-1 semantic weight tower over the residual rows below it?** The semantic layer carries word identity and prosodic structure, whereas residual layers are high-entropy fine details; concentrating weight on layer 1 protects intelligibility. (3) **How should you pick among the five defenses in bottom panel `(b)`?** Choose `MoLoRA` or `DeSTA` self-distillation for zero text regression, or combine `50%` text replay with `Thinker–Talker` decoupling when full-parameter unfreezing is needed for deep auditory reasoning.

<a name="sec-12-2-3"></a>

### 12.2.3 Variable-Length `varlen` Block-Diagonal Packing and Compute Savings

Sequential `.tar` streaming shards (WebDataset and Lhotse Shar, `arXiv:2110.12561`) and the storage I/O design of `cu_seqlens` leak-free block-diagonal masks were presented in [Chapter 11 §11.3.3 (including Figure 148)](11_data-engineering-and-multimodal-pretraining.md#sec-11-3-3). In Stage 4 spoken-dialogue fine-tuning, a single batch often mixes 2-second quick replies with 40-second monologues; naive zero-padding to the longest clip allows quadratic $O(L^2)$ self-attention to turn empty padding into a massive compute sink.

**Intuition**: Think of naive padded batching as dispatching four 100-seat buses to carry `[10, 12, 15, 100]` passengers—three buses run nearly empty. FlashAttention `varlen` packing seats everyone compactly on one train car while sliding invisible dividers (`cu_seqlens` block-diagonal masks) between groups so every seat is filled without cross-talk.

#### Core Equation 3: Variable-Length Batch Padding Waste and Quadratic Attention Overhead (`E12-07`)

Discretizing clip $i$ of duration $d_i$ seconds at frame rate $f_r$ yields exact token length $L_i = \lceil d_i f_r \rceil$ (ceiling preserves the final partial frame), giving padding waste and theoretical attention FLOP speedup:

$$
W_{\mathrm{pad}} = 1 - \frac{\sum_{i=1}^{B} L_i}{B \cdot L_{\max}}, \qquad
\mathrm{Speedup}_{\mathrm{attn}} = \frac{\sum_{b} B_b L_{\max, b}^{2}}{\sum_{i} L_i^{2}}
\tag{12-8}
$$

| Symbol | Role | Plain Meaning | Dimension, Unit, and Range |
|---|---|---|---|
| $d_i,\ f_r$ | Inputs | Duration of clip $i$ and discrete codec frame rate | $d_i > 0$ (`s`), $f_r > 0$ (`Hz`, typically `12.5` or `25`) |
| $L_i$ | Input | Real token length of dialogue $i$ after discretization, $\lceil d_i f_r \rceil$ | Positive integer (tokens) |
| $B,\ B_b$ | Controls | Fixed batch size and sample count inside dynamic batch $b$ | Positive integers |
| $L_{\max},\ L_{\max, b}$ | State | Longest sequence length in the current batch (padding reference) | Positive integer (tokens) |
| $W_{\mathrm{pad}}$ | Metric | Fraction of tokens wasted on empty `<PAD>` entries in a padded batch | Dimensionless $\in [0, 1)$ |
| $\mathrm{Speedup}_{\mathrm{attn}}$ | Metric | Theoretical self-attention FLOP speedup of block-diagonal packing over padded batches | Scalar $\ge 1$ |

> **30-Second Sanity Check**: For four dialogues `[10, 12, 15, 100]` (`137` real tokens), naive zero-padding stretches to `400` tokens ($W_{\mathrm{pad}} = 1 - 137 / 400 = \mathbf{65.75\%}$) and blows attention ops from $10^2 + 12^2 + 15^2 + 100^2 = 10{,}469$ to $40{,}000$ (**`3.82×`** overhead). Across the `512` heavy-tailed clips (`1–45 s`, `12.5 Hz`) in `E12-07`:

| Batching Strategy (`E12-07`, `512` Heavy-Tailed Clips) | Padding Waste $W_{\mathrm{pad}}$ | Utilization | Attention FLOP Speedup | Cross-Sample Leak |
|---|---:|---:|---:|---:|
| Fixed-16 padded batches (baseline) | `68.49%` | `31.51%` | `1.00×` | `0.0` |
| Lhotse 8-bucket dynamic batching | `20.21%` | `79.79%` | `3.87×` | `0.0` |
| **FlashAttention `varlen` (`2048` bins)** | **`0.90%`** | **`99.10%`** | **`6.53×`** | **`0.0`** |

<details data-pdf-mode="open-compact"><summary>Proof: Conditions for Block-Diagonal Causal Masks to Prevent Cross-Utterance Leakage</summary>

After concatenating multiple clips into a 1D packed sequence of length $L_{\mathrm{pack}} = \sum_{m=1}^{M} L_m$, the dataloader must pass both the cumulative boundary vector $\mathrm{cu\_seqlens} = [0, L_1, L_1 + L_2, \dots, L_{\mathrm{pack}}]$ and per-segment reset position indices so RoPE phase restarts at position $0$ for every clip. The block-diagonal mask satisfies $M_{p,q} = 1$ if and only if indices $p, q$ lie in the same segment $[c_{m-1}, c_m)$ and $q \le p$; all cross-segment pairs are set to $-\infty$ before Softmax, guaranteeing that cross-dialogue attention weight sums strictly to `0.0`.

</details>

> **Failure Boundary**: Concatenating multiple audio clips into one sequence without passing `cu_seqlens` block-diagonal masks and segment-reset position IDs leaks attention across utterances, bleeding speaker timbre and background noise from an unrelated preceding clip into the active reply.

---

<a name="sec-12-3"></a>

## 12.3 Offline Preference Alignment: DPO Sign-Flip Trap, SimPO Fix, and KTO

Even after Stage 4 SFT, autoregressive speech models remain vulnerable to **exposure bias**: teacher forcing supplies exact ground-truth prefixes during training, whereas a single slightly off-target acoustic token at inference can snowball into skipped words, repetition loops, or flat prosody. Offline preference optimization steers the model toward cleaner, more natural speech directly from static preference data without deploying expensive online rollouts or live judges. When a task requires exploring acoustic reasoning chains online or optimizing non-differentiable metrics like WER and full-duplex barge-in latency, proceed to the unified online reinforcement learning framework and taxonomy in [Chapter 13 §13.1](13_audio-reinforcement-learning.md#sec-13-1).

<a name="sec-12-3-1"></a>

### 12.3.1 DPO Closed-Form Implicit Rewards and the 30-Second Duration Sign-Flip Trap

**Direct Preference Optimization (DPO, Rafailov et al., `arXiv:2305.18290`)** turns static preference triples $(x, y_w, y_l)$ into a supervised binary classification loss, where the strict preference relation **$y_w \succ y_l$** means that under the same prompt $x$, human raters or judges prefer winning candidate $y_w$ over losing candidate $y_l$. Audio research has produced multiple DPO variants spanning synthesis, sound effects, and emotional control, summarized in the collapsible card below.

<details data-pdf-mode="open-compact"><summary>Further Reading: Six Representative DPO Variants and Applications in Audio</summary>

1. **SpeechAlign** (`arXiv:2404.05600`): Uses codec tokens from real speech as $y_w$ and model-generated tokens as $y_l$ in iterative preference optimization to shrink the train-inference gap.
2. **Tango 2 / Diffusion-DPO** (`arXiv:2404.09956`): Trains on synthetic `Audio-alpaca` pairs to repair missing sound events and inverted event order in text-to-audio diffusion models.
3. **Emo-DPO** (`arXiv:2409.10157`): Contrasts target-emotion utterances against neutral renditions for finer paralinguistic intensity control than discrete emotion tags.
4. **INTP and FPO** (`arXiv:2505.04113`, `arXiv:2502.02950`): INTP focuses on tongue twisters and code-switching hard cases; FPO shifts to word- and segment-level preference updates when only one word in an otherwise clean utterance is mispronounced.
5. **Qwen2.5/3-Omni Talker and ARDM-DPO** (`arXiv:2509.18928`): Qwen-Omni applies DPO to stabilize Talker prosody, while ARDM-DPO extends DPO to hybrid autoregressive-diffusion speech trajectories.
6. **Expressive and style-controlled spoken alignment**: **OpenOmni** (`arXiv:2501.04561`), **Step-Audio-AQAA** (`arXiv:2506.08967`), and **UltraVoice** (`arXiv:2510.22588`) build multi-style spoken preference corpora covering emotion, pace, loudness, and accent.

</details>

**Three-Sentence Core Intuition of DPO**: (1) **Relative gain (implicit reward)**: $\ln\frac{\pi_\theta(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}$ measures not absolute score, but how much *more* the updated policy likes an utterance than the frozen reference does. (2) **Binary cross-entropy**: feeding the winner-minus-loser gain difference $\Delta_{\mathrm{DPO}}$ into $-\ln\sigma(\Delta_{\mathrm{DPO}})$ turns alignment into logistic classification pushing the gap positive. (3) **Inverted-rank push $\sigma(-\Delta_{\mathrm{DPO}})$**: gradients scale by $\sigma(-\Delta_{\mathrm{DPO}})$—when the model ranks the pair backward ($\Delta_{\mathrm{DPO}} < 0$), push nears full `1` to correct it; once comfortably positive, push tapers toward `0` automatically.

#### Core Equation 4: DPO Closed-Form Implicit Margin, Loss, and Adaptive Gradients (`E12-08`)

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

Here $r_\theta(x, y) = \beta_{\mathrm{DPO}} \ln\frac{\pi_\theta(y \mid x)}{\pi_{\mathrm{ref}}(y \mid x)}$ is the implicit reward up to a $y$-independent partition constant, $\Delta_{\mathrm{DPO}} = r_\theta(x, y_w) - r_\theta(x, y_l)$ is the winner-minus-loser reward margin, $\mathcal{D}$ is the offline preference distribution, $\mathbb{E}[\cdot]$ denotes expectation over $\mathcal{D}$, and $\sigma(u) = \frac{1}{1+e^{-u}}$ is the logistic sigmoid. Differentiating with respect to each policy log-likelihood yields adaptively weighted gradients:

$$
\frac{\partial \mathcal{L}_{\mathrm{DPO}}}{\partial \ln\pi_\theta(y_w \mid x)} = -\beta_{\mathrm{DPO}}\,\sigma(-\Delta_{\mathrm{DPO}}), \qquad
\frac{\partial \mathcal{L}_{\mathrm{DPO}}}{\partial \ln\pi_\theta(y_l \mid x)} = +\beta_{\mathrm{DPO}}\,\sigma(-\Delta_{\mathrm{DPO}})
\tag{12-10}
$$

| Symbol | Role | Plain Meaning | Dimension, Unit, and Range |
|---|---|---|---|
| $\mathcal{D},\ \mathbb{E}[\cdot]$ | Data | Distribution of offline preference triples $(x, y_w, y_l)$ and expectation operator | Static offline preference dataset |
| $y_w \succ y_l$ | Input | Strict preference ordering: winning clip $y_w$ beats losing clip $y_l$ given $x$ | Paired discrete speech or text sequences |
| $\pi_\theta,\ \pi_{\mathrm{ref}}$ | Policies | Trainable policy and frozen SFT reference conditional sequence probabilities | Sequence probabilities; $\ln\pi \le 0$ (`nats`) |
| $\beta_{\mathrm{DPO}}$ | Control | KL anchoring temperature; larger values stay closer to the reference policy | Positive scalar, typically $0.1\text{–}0.5$ |
| $r_\theta(x, y)$ | Reward | Implicit reward $\beta_{\mathrm{DPO}}\ln\frac{\pi_\theta(y \mid x)}{\pi_{\mathrm{ref}}(y \mid x)}$ omitting the $y$-independent partition term | Real scalar (`nats` scale) |
| $\Delta_{\mathrm{DPO}}$ | State | Implicit reward margin $r_\theta(x, y_w) - r_\theta(x, y_l)$; positive means correct ranking | Real scalar (`nats` scale) |
| $\sigma(u),\ \sigma(-\Delta_{\mathrm{DPO}})$ | Function | Logistic sigmoid $\frac{1}{1 + e^{-u}}$ and adaptive gradient factor (near `1` if inverted, `0` at large margin) | $\sigma(\cdot) \in (0, 1)$, satisfying $1 - \sigma(u) = \sigma(-u)$ |

> **30-Second Sanity Check (Basic Check + Pure Length-Triggered 30-Second Sign Flip)**:
>
> 1. **Basic check**: Set $\beta_{\mathrm{DPO}} = 0.25$, $\ln\pi_\theta(y_w) = -8.0$, $\ln\pi_{\mathrm{ref}}(y_w) = -9.5$, $\ln\pi_\theta(y_l) = -11.0$, and $\ln\pi_{\mathrm{ref}}(y_l) = -10.5$. Implicit rewards are $+0.375$ and $-0.125$, giving $\Delta_{\mathrm{DPO}} = +0.50$, loss $\ln(1 + e^{-0.50}) \approx \mathbf{0.474077}$, and winner gradient $-0.25\,\sigma(-0.50) \approx \mathbf{-0.094385}$ (`E12-08` finite-difference error `7.18e-11`; $\pi_\theta = \pi_{\mathrm{ref}}$ gives exact $\ln 2 \approx 0.693147$).
> 2. **30-second pure length-ratio sign flip (`25 Hz` stream, $\beta_{\mathrm{DPO}} = 0.1$)**: Give the winner policy mean `-1.10` vs. reference `-1.02` (per-token shift **`-0.08`**) and the loser policy mean `-1.35` vs. reference `-1.25` (per-token shift **`-0.10`**, strictly worse). **At matched length (15 s vs. 15 s, `375 vs 375`)**, total shifts are `-30.00` vs. `-37.50`, giving $\Delta_{\mathrm{DPO}} = 0.1 \times (-30.00 - (-37.50)) = \mathbf{+0.75 > 0}$ (loss `0.3869`)—ranking is completely right. Once the winner stretches naturally to **30 s (`750 vs 375`, `2.0×` ratio)**: unnormalized total log-prob `-825.00` trails `-506.25` by `318.75 nats`, and winner total shift doubles to `-60.00`, flipping $\Delta_{\mathrm{DPO}} = 0.1 \times (-60.00 - (-37.50)) = \mathbf{-2.25 < 0}$ (loss `2.3502`). Crossing critical ratio $|-0.10|/|-0.08| = \mathbf{1.25\times}$ flips a valid ranking purely by length—matching Figure 157's `>1.227×` zero-crossing mechanism (`E12-08` and Figure 12-SVG also illustrate opposite-sign reference drift `-0.08` vs. `+0.07` amplifying further to `-1.84` / `-8.625`).

| 30 s vs. 15 s Speech Pair (`25 Hz`, $\beta_{\mathrm{DPO}}=0.1$) | Length (tokens) | Policy Mean / Sum | Ref Mean / Shift | Total Shift | DPO Margin $\Delta_{\mathrm{DPO}}$ |
|---|---:|---:|---:|---:|---:|
| Equal-length control: $y_w$ / $y_l$ (15 s vs. 15 s) | `375` / `375` | `-1.10` / `-1.35` | `-1.02` (`-0.08`) / `-1.25` (`-0.10`) | `-30.00` / `-37.50` | **`+0.75`** (correct order) |
| **Winning long clip $y_w$ (30 s natural pauses)** | **`750`** | `-1.10` / **`-825.00`** | `-1.02` / **`-0.08`** | **`-60.00`** | **`-2.25`** (`2.0× > 1.25×` flip) |
| **Losing short clip $y_l$ (15 s rushed pace)** | `375` | `-1.35` / `-506.25` | `-1.25` / `-0.10` | `-37.50` | Loss climbs to `2.3502` |

<details data-pdf-mode="open-compact"><summary>Proof: Gibbs Optimal-Policy Inversion, Chain-Rule Gradient, and Likelihood-Displacement Guard</summary>

1. **Optimal policy inversion and partition cancellation**: Define partition function $Z(x) = \sum_y \pi_{\mathrm{ref}}(y\mid x)\exp(r(x,y)/\beta_{\mathrm{DPO}})$ and Gibbs tilted distribution $\pi^*(y\mid x) = \frac{1}{Z(x)}\pi_{\mathrm{ref}}(y\mid x)\exp(r(x,y)/\beta_{\mathrm{DPO}})$. The KL-regularized RL objective rewrites as $-\beta_{\mathrm{DPO}} D_{\mathrm{KL}}(\pi \| \pi^*) + \beta_{\mathrm{DPO}}\ln Z(x)$; by non-negativity of KL divergence, $\pi^*$ is the unique global maximizer. Taking logs yields $r(x,y) = \beta_{\mathrm{DPO}}\ln\frac{\pi^*(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)} + \beta_{\mathrm{DPO}}\ln Z(x)$, and substituting into the Bradley–Terry probability $P(y_w \succ y_l \mid x) = \sigma(r(x, y_w) - r(x, y_l))$ cancels $\beta_{\mathrm{DPO}}\ln Z(x)$ identically (full variational proof in [Appendix C §23.1](23_appendix-advanced-math.md#sec-23-1)).
2. **Gradient derivation**: Since $-\ln\sigma(u) = \ln(1 + e^{-u})$, differentiating gives $\frac{d}{du}(-\ln\sigma(u)) = -\frac{e^{-u}}{1 + e^{-u}} = -\sigma(-u)$. Multiplying by the partial derivatives $\pm\beta_{\mathrm{DPO}}$ of $\Delta_{\mathrm{DPO}}$ with respect to $\ln\pi_\theta(y_w\mid x)$ and $\ln\pi_\theta(y_l\mid x)$ yields Eq. `(12-10)`.
3. **Likelihood-displacement guard**: Because Eq. `(12-9)` constrains only the difference between winner and loser log-likelihoods, both probabilities can drop together and degrade speech fidelity. Production recipes therefore add a lightweight winner NLL anchor $-\lambda_{\mathrm{NLL}}\frac{1}{|y_w|}\ln\pi_\theta(y_w\mid x)$ to floor absolute winner likelihood.

</details>

> **Failure Boundary**: When audio preference pairs span wide duration gaps and label noise or speaking-rate bias favors shorter clips, unnormalized DPO sums amplify length bias and depress long-clip likelihoods; always audit post-training pause and duration distributions on matched-content controls spoken at different speeds.

<a name="sec-12-3-2"></a>

### 12.3.2 SimPO Length-Mean Normalization and Terminology Disambiguation

To eliminate the 30-second duration sign flip while removing the memory cost of keeping a frozen reference model $\pi_{\mathrm{ref}}$ resident in VRAM, **Simple Preference Optimization (SimPO, Meng et al., `arXiv:2405.14734`)** replaces the implicit reward with the **length-normalized average log-likelihood** and enforces an explicit positive margin $\gamma > 0$.

**Intuition**: Comparing a 30-second recitation against a 15-second rushed reading by summing per-word penalties automatically handicaps the longer passage. SimPO instead compares the "average acoustic quality score per token" and requires the better utterance to clear the worse one by an explicit safety buffer $\gamma$.

#### Core Equation 5: SimPO Length-Normalized Reference-Free Preference Objective (`E12-09`)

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

| Symbol | Role | Plain Meaning | Dimension, Unit, and Range |
|---|---|---|---|
| $\lvert y_w \rvert,\ \lvert y_l \rvert$ | Normalizers | Discrete token lengths of the winning and losing speech sequences | Positive integers (tokens) |
| $\frac{1}{\lvert y \rvert}\ln\pi_\theta(y\mid x)$ | State | Length-normalized mean log-likelihood, aligned with inference perplexity | Negative real (`nats/token`) |
| $\beta_{\mathrm{SimPO}}$ | Control | Reward scaling coefficient controlling sigmoid slope and gradient scale | Positive scalar, typically $2.0\text{–}2.5$ |
| $\gamma$ | Control | Explicit target safety margin preventing premature gradient decay on tiny gaps | Positive scalar $\gamma > 0$, typically $0.3\text{–}1.0$ |
| $\Delta_{\mathrm{SimPO}}$ | State | Net margin $\frac{\beta_{\mathrm{SimPO}}}{\lvert y_w \rvert}\ln\pi_\theta(y_w\mid x) - \frac{\beta_{\mathrm{SimPO}}}{\lvert y_l \rvert}\ln\pi_\theta(y_l\mid x) - \gamma$ | Real scalar |

> **30-Second Sanity Check (SimPO Fix on the Same 30-Second Speech Pair)**: Plug the 30 s winner (`|y_w| = 750`, total `-825.0`) and 15 s loser (`|y_l| = 375`, total `-506.25`) into Eq. `(12-11)` ($\beta_{\mathrm{SimPO}} = 2.0, \gamma = 0.3$). Results match `E12-09`'s `160 vs 80` and `320 vs 160` pairs identically (scale-invariance error exact **`0.0`**):

| Alignment Method (Same 30 s vs. 15 s Pair) | Winner $y_w$ Reward | Loser $y_l$ Reward | Net Margin $\Delta$ | Loss & Ranking |
|---|---:|---:|---:|---|
| **DPO (unnormalized sum, $\beta=0.1$)** | `-6.00` (shift `-60.0`) | `-3.75` (shift `-37.5`) | **`-2.25`** (flipped) | `2.3502` (penalizes winner) |
| **SimPO (length mean, $\beta=2.0, \gamma=0.3$)** | **`-2.20`** (`-825/750×2`) | `-2.70` (`-506.25/375×2`) | **`+0.2000`** (fixed) | **`0.598139`** (correct order) |

<details data-pdf-mode="open-compact"><summary>Proof: Length-Balanced SimPO Gradients, Margin Role, and SimPO vs. SimEvolve Disambiguation</summary>

1. **Per-token scale-aligned gradients**: Using $\frac{d}{du}(-\ln\sigma(u)) = -\sigma(-u)$, the partial derivatives with respect to sequence log-likelihoods are $-\frac{\beta_{\mathrm{SimPO}}}{|y_w|}\sigma(-\Delta_{\mathrm{SimPO}})$ on the winner and $+\frac{\beta_{\mathrm{SimPO}}}{|y_l|}\sigma(-\Delta_{\mathrm{SimPO}})$ on the loser. Dividing each side by its own length balances per-token gradient magnitudes across short and long utterances.
2. **Why $\gamma > 0$ cannot be omitted**: Without a reference anchor $\pi_{\mathrm{ref}}$, setting $\gamma = 0$ would let a tiny `0.01` edge in mean log-likelihood turn the margin positive and weaken updates. Enforcing $\gamma > 0$ forces the policy to open at least a $\gamma / \beta_{\mathrm{SimPO}}$ per-token quality separation.
3. **Terminology note (SimPO vs. SimEvolve)**: **SimPO** (`arXiv:2405.14734`) here is a reference-free offline preference algorithm. The two-stage simultaneous-translation RL paper by Tan et al. was initially posted as `SimPOTrans` (`arXiv:2610.35042v1`) and renamed **SimEvolve** in v2 (see Chapter 4 §4.3.4); the two systems are unrelated.

</details>

> **Failure Boundary**: Removing the reference policy $\pi_{\mathrm{ref}}$ removes KL anchoring as well; excessive training steps, oversized learning rates, or narrow preference coverage can trigger prosodic drift and general capability loss, so production runs pair SimPO with early stopping and conservative learning rates.

![Figure 12-SVG: Audio DPO length-bias sign-flip trap versus SimPO length-mean normalization](../figures_en/svg/svg_ch12_dpo_vs_simpo.svg)

**Three-Question Guide to Figure 12-SVG**: (1) **Why does the left DPO panel assign a negative margin to the superior 30-second clip?** At `25 Hz`, the 30 s winner $y_w$ (`750 tok`) sums to `-825.00`, trailing the 15 s loser $y_l$ (`375 tok`, `-506.25`) by `-318.75 nats`; the left panel shows extreme opposite-sign reference drift `-60.00` vs. `+26.25` amplifying to `-8.625` (sharing the exact same unnormalized-sum root cause as the text's same-sign `-0.08/-0.10` pure length flip to `-2.25`). (2) **How does the right SimPO panel restore the right ordering?** Dividing by lengths puts both normalized rewards on one scale (`-2.20` vs. `-2.70`), and subtracting $\gamma = 0.30$ yields $\Delta_{\mathrm{SimPO}} = +0.2000$. (3) **When should you switch to SimPO?** Prefer SimPO when duration ratios exceed `1.5×` or VRAM cannot host $\pi_{\mathrm{ref}}$, or sweep lengths interactively in **[Sim-09 Tab 3](../assets/readme/lab/sim09_data_mix_replay.html?lang=en)**.

<a name="sec-12-3-3"></a>

### 12.3.3 Unpaired Prospect-Theoretic KTO and Loss Aversion

Production voice agents and TTS logs yield abundant **isolated binary feedback**—users downvote a crackling glitch or upvote a helpful reply—yet rarely provide paired winning and losing recordings for the exact same prompt. **Kahneman–Tversky Optimization (KTO, Ethayarajh et al., `arXiv:2402.01306`)** applies prospect-theoretic **loss aversion**—listeners penalize one harsh audio artifact far more than they reward one routine clean utterance—to align policies directly from single labeled clips $(x, y, s \in \{+1, -1\})$.

**Three-Sentence Core Intuition of KTO**: (1) **Dynamic reference bar $z_0$**: $\max(0, \operatorname{sg}(\mathbb{E}[r_{\mathrm{KL}}]))$ acts as the batch's moving pass line, measuring whether a clip improved more or less than batch peers. (2) **Bounded prospect loss $1 - \sigma(\cdot)$**: loss is capped inside $[0, \lambda]$ so mislabeled outlier logs have vanishing slope, while downvoted failures carry a `1.33×` loss-aversion multiplier. (3) **Flipped subtraction unifies direction**: positive clips pass $r_{\mathrm{KL}} - z_0$ (higher score lowers loss) while negative clips pass $z_0 - r_{\mathrm{KL}}$ (lower score lowers loss), folding both pushing up good clips and suppressing bad clips into one decreasing function.

#### Core Equation 6: Unpaired Prospect-Theoretic Asymmetric KTO Loss (`E12-10`)

$$
\mathcal{L}_{\mathrm{KTO}}(\theta)
= \mathbb{E}_{(x, y, s)}\!\left[
\mathbb{I}[s=+1]\,\lambda_D\!\left(1 - \sigma\!\left(\beta_{\mathrm{KTO}}(r_{\mathrm{KL}} - z_0)\right)\right)
+ \mathbb{I}[s=-1]\,\lambda_U\!\left(1 - \sigma\!\left(\beta_{\mathrm{KTO}}(z_0 - r_{\mathrm{KL}})\right)\right)
\right]
\tag{12-12}
$$

| Symbol | Role | Plain Meaning | Dimension, Unit, and Range |
|---|---|---|---|
| $s \in \{+1, -1\}$ | Input | Isolated binary feedback on one clip (`+1` desirable, `-1` undesirable) | Unpaired unary label |
| $\mathbb{I}[\cdot]$ | Operator | Indicator function (`1` if true, `0` if false) routing positive and negative terms | Binary scalar $\in \{0, 1\}$ |
| $r_{\mathrm{KL}}$ | State | Per-sample log-likelihood ratio $\ln\frac{\pi_\theta(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}$ against reference | Real scalar (`nats`) |
| $\operatorname{sg}(\cdot)$ | Operator | Stop-gradient operator: identity in forward pass, zero gradient in backward pass | Preserves shape; blocks gradient flow |
| $z_0$ | Baseline | Stop-gradient batch KL baseline $\max(0, \operatorname{sg}(\mathbb{E}[r_{\mathrm{KL}}]))$ | Non-negative scalar (`nats`); constant in backprop |
| $\lambda_D,\ \lambda_U$ | Controls | Desirable gain weight and undesirable loss-aversion weight ($\lambda_U > \lambda_D$) | Typically $\lambda_D = 1.0$, $\lambda_U = 1.33$ |
| $\beta_{\mathrm{KTO}}$ | Control | Value-function curvature temperature | Positive scalar, typically $0.1\text{–}0.5$ |

> **30-Second Sanity Check**: At $\beta_{\mathrm{KTO}} = 0.2, z_0 = 0.25, \lambda_D = 1.0, \lambda_U = 1.33$, the table below compares one upvoted clip against one downvoted glitchy clip (loss aversion amplifies the negative gradient by `33%`). On the 6 imbalanced clips in `E12-10` (2 positive, 4 negative), mean positive loss is `0.487534`, mean negative loss is `0.631881`, batch mean loss is **`0.583765`**, and analytical gradients with $z_0$ stopped match finite differences within **`3.70e-11`**.

| Unpaired Log Clip ($\beta_{\mathrm{KTO}}=0.2, z_0=0.25$) | Log-Ratio $r_{\mathrm{KL}}$ | Signed Margin Term | Aversion Weight $\lambda$ | Per-Clip KTO Loss |
|---|---:|---:|---:|---:|
| **Upvoted desirable ($s = +1$)** | `+1.0` | $0.2\times(1.0 - 0.25) = +0.15$ | `1.00` | **`0.4626`** (boosts likelihood) |
| **Downvoted glitch ($s = -1$)** | `-1.0` | $0.2\times(0.25 - (-1.0)) = +0.25$ | **`1.33`** | **`0.5823`** (`+33%` suppression) |

<details data-pdf-mode="open-compact"><summary>Proof: KTO Bounded Noise-Resistant Gradient, Class-Balance Band, and Audio Extensions</summary>

1. **Bounded gradient and stop-gradient $z_0$**: Let $u_i = \beta_{\mathrm{KTO}} s_i (r_{\mathrm{KL}} - z_0)$ and $\lambda_i \in \{\lambda_D, \lambda_U\}$. Differentiating with $z_0$ frozen gives $\frac{\partial\mathcal{L}_{\mathrm{KTO}}}{\partial\ln\pi_\theta(y_i\mid x_i)} = -\lambda_i \beta_{\mathrm{KTO}} s_i\,\sigma(u_i)(1 - \sigma(u_i))$. Since $\sigma(u_i)(1 - \sigma(u_i)) \le 0.25$ and decays exponentially as $|u_i| \to \infty$, KTO automatically dampens mislabeled outliers. Without stop-gradient on $z_0$, the optimizer would inflate $z_0$ artificially to reduce negative loss.
2. **Class-imbalance safety band**: With $n_D$ desirable and $n_U$ undesirable clips in a batch, effective class weight must stay within $\frac{\lambda_D n_D}{\lambda_U n_U} \in [1,\, 4/3]$; otherwise the majority class overwhelms updates and triggers collapse.
3. **Audio extensions**: **TKTO** (`arXiv:2510.05799`) estimates token-level weights from unpaired data and reports a `54%` relative CER drop on Japanese ambiguous-reading tests. Related perceptual-alignment work addressing rater variance and multi-objective trade-offs includes **UNO** (`arXiv:2406.00654`), **RIO** (`arXiv:2407.02243`), **MPO** (`arXiv:2509.00685`), plus earlier milestones **MusicRL** (`arXiv:2402.04229`) and **Seed-TTS** (`arXiv:2406.02430`).

</details>

> **Failure Boundary**: If unpaired production logs drift outside $\frac{\lambda_D n_D}{\lambda_U n_U} \in [1, 4/3]$ without rebalancing $\lambda_D / \lambda_U$, or if stop-gradient on $z_0$ is omitted, KTO suffers one-sided collapse and acoustic distortion.

![Figure 157: DPO duration-scaling sign-flip trap versus length-invariant SimPO margin and unpaired KTO loss-aversion curves](../figures_en/fig157_ch10_dpo_duration_bias_simpo_kto.png)

**Three-Question Guide to Figure 157**: (1) **Where does the raw DPO curve in left panel `(a)` cross zero into the danger zone?** The solid red curve (unnormalized total log-likelihood gap) drops below zero once the duration ratio exceeds `1.227×` and hits `-6.80` at `2.0×`, while the dashed brown curve (`E12-08` reference-mismatched DPO margin) reaches `-1.84` at `2.0×`. (2) **Why does the green SimPO line stay completely flat?** Length normalization removes the sequence-step factor altogether, holding the margin steady at `+0.20`. (3) **How does right panel `(b)` visualize prospect-theoretic loss aversion?** At identical deviations, the red undesirable curve ($\lambda_U = 1.33$) stays strictly above the blue desirable curve ($\lambda_D = 1.0$), matching the hand-calculated `0.5823` versus `0.4626` gap.

<a id="omni-mini-8a"></a>

> **Omni-Mini Zero-GPU Station 8a / 9 (Day 12 · Anti-Voice-Tax Text-Replay Knee and Offline DPO Gradients)**
> Continuing from [Station 7](10_voice-agent-engineering.md#omni-mini-7), this station solves for the multimodal SFT text-replay Pareto knee in pure NumPy and computes exact offline `DPO` implicit reward margins and analytical gradients (sharing code package `ch10` with Chapter 13).
>
> - **Verify reference solution**: `python3 -m codes.chapters.ch10.chapter10_experiments --lang en --exercise E12-02` and `--exercise E12-08`
> - **Zero-leakage coding stubs**: Complete `todo_e10_02_text_replay_pareto` and `todo_e10_08_dpo_margin_and_grad` in `codes/chapters/ch10/student/stubs.py`, then run `--mode student --check-student`.
> - **Next station**: When targets shift to non-differentiable `WER` or full-duplex barge-in windows, proceed to [Chapter 13 · Station 8b](13_audio-reinforcement-learning.md#omni-mini-8b) for online group-sampling RL.

---

<a name="sec-12-4"></a>

## 12.4 Failure Boundaries, Framework Selection Matrix, and Zero-GPU Exercises (`E12-01`–`E12-10`)

<a name="sec-12-4-1"></a>

### 12.4.1 One-Sentence Falsifiable Failure-Boundary Ledger

Before scaling multimodal SFT, sequence packing, and offline preference alignment to multi-GPU clusters, verify these five falsifiable checks:

1. **Text replay and forgetting**: Compare replay ratios and parameter isolation at equal optimizer steps and report math, instruction-following, and audio scores separately; the rates in `E12-02` are pedagogical modeling parameters.
2. **Repeated exposure in small domains**: Combine training budget and sampling share to audit domain epoch counts; if held-out quality drops as exposure climbs, inspect for train-test template overlap.
3. **Unmasked sequence-packing cross-talk**: Packing multiple audio dialogues into one context without `cu_seqlens` block-diagonal masks and segment position resets leaks attention across utterances, bleeding timbre and background noise.
4. **Over-aggressive DNSMOS filtering**: Figure 54 keeps only `6.95%` of duration at threshold `3.9` and `4.15%` at `4.0`; after raising gates, audit diversity across speaker timbre, dialect, and emotion separately.
5. **DPO duration risk and KTO imbalance**: Negative margins signal current ranking mismatch and require matched-content speaking-rate checks on post-training durations; KTO batches must hold effective weight ratio in `[1, 4/3]` with stop-gradient on $z_0$.

<a name="sec-12-4-2"></a>

### 12.4.2 Engineering Selection Matrix and Offline Fine-Tuning Frameworks (Including `LLaMA-Factory`)

| Scenario & Primary Constraint | Recommended Starting Route | Critical Settings & Anti-Failure Checks | Cross-Chapter & Handbook Links |
|---|---|---|---|
| **Zero-regression speech understanding & SFT** | Frozen backbone + MoLoRA or self-distillation (DiVA / DeSTA2.5 / SALAD) | Bypass audio adapters on text paths; audit forgetting with `IFEval-Audio` / `Speech-IFEval` | Ch. 11 §11.1; [HB-03](../codes/chapters/ch00/research_en/03_training_sft_and_rl_recipes.md) |
| **Full-parameter multimodal SFT & speech output** | `~50%` pure-text replay + multi-stream mask (Eq. `12-7`) + `varlen` packing | Upweight semantic codebook, halve `<PAD>`, enforce `cu_seqlens` against cross-talk | Ch. 11 §11.5; [HB-07 Workshop 2](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md) |
| **Offline TTS & expressive dialogue preference** | **SimPO** for wide length spread or tight VRAM; **KTO / TKTO** for unpaired logs | Audit matched-content pace distributions; add winner NLL anchor to DPO against likelihood drift | Ch. 5 4D rewards; Ch. 13 online RL |

The table below maps the division of labor across mainstream open-source offline fine-tuning frameworks. Multi-GPU setup, YAML recipes, and an end-to-end bilingual LoRA walkthrough appear in [HB-03](../codes/chapters/ch00/research_en/03_training_sft_and_rl_recipes.md) and [HB-07 Workshop 2](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md):

| Offline Framework | Native Audio & Omni Coverage | Core SFT & Preference Capabilities | Typical Selection Boundary |
|---|---|---|---|
| **`ms-swift`** | Native support for Qwen2-Audio, Qwen2.5/3-Omni, MiniCPM-o families | Full/LoRA SFT, DPO / SimPO / KTO, multi-stream packing | Fastest path for multi-GPU omni SFT and bilingual alignment |
| **`LLaMA-Factory`** | Low-barrier unified YAML entry for multimodal and audio-adapter models | Single/multi-GPU LoRA, QLoRA, DPO / SimPO / KTO, WebUI | First choice for mid-scale research repro, single-GPU prototypes, and preference ablations |
| **`TRL`** | Lightweight Hugging Face post-training modules paired with custom encoders | `SFTTrainer`, `DPOTrainer`, `CPO/SimPO`, `KTOTrainer` | Custom loss masks or tightly controlled small-scale ablations |
| **`Lhotse` + `SLAM-LLM`** | Million-hour Shar sharding, dynamic bucketing, and modular SpeechLM encoders | `DynamicCutSampler`, rapid encoder + projector ablations | Large-scale audio preprocessing layer and lightweight academic prototypes |

<a name="sec-12-4-3"></a>

### 12.4.3 Ten Zero-GPU Hands-On Exercises (`E12-01`–`E12-10`)

Run the command below from the repository root to reproduce all 10 chapter experiments deterministically in seconds on a laptop CPU. The scripts reside in `codes/chapters/ch10/`; invoke `--exercise E12-01` through `E12-10` directly:

```bash
.venv/bin/python -m codes.chapters.ch10.chapter10_experiments --lang en --exercise E12-02
```

The main text highlights 5 core exercises tied directly to the core equations (`E12-02`, `E12-06`, `E12-08`, `E12-09`, `E12-10`), while the remaining 5 staged experiments are grouped in the collapsible "Extended Exercises" section at the end. Compute or predict each perturbation by hand before expanding the hint and answer cards.

<a id="e12-02"></a>

#### E12-02: `[T1 Warm-Up · Script Check]` "Voice Tax" Text-Replay Dynamics and Pareto Knee

Using the closed-form dynamics in Eqs. `(12-4)`–`(12-5)`, set base text accuracy `0.78`, forgetting floor `0.30`, audio ceiling `0.86`, rates $\gamma_f = 0.0024$, $\gamma_r = 0.0060$, $\gamma_a = 0.0048$, and total steps $S = 1000$. Compute text accuracy, voice-tax drop, and audio accuracy for $\rho \in \{0, 0.50, 1.0\}$, then locate the harmonic-mean optimal replay ratio $\rho^*$ on a fine grid.

**Parameter Perturbation**: Increase $S$ to `5000` in `voice_tax_replay_retention()` (or drag the step slider to its `2000` cap in [Sim-09](../assets/readme/lab/sim09_data_mix_replay.html?lang=en) Tab 2) and observe how closely text accuracy at $\rho = 0$ approaches the `0.30` floor.

<details><summary>Hint</summary>

First convert the normalized floor $r_{\min} = 0.30 / 0.78 \approx 0.3846$, evaluate retention $r_{\mathrm{txt}}(S)$, and multiply back by `0.78`. The harmonic mean $2ab/(a+b)$ collapses strictly to `0` whenever either modality reaches `0`.

</details>
<details><summary>Key Step</summary>

Substituting $\lambda_{\mathrm{tot}} = \gamma_f(1 - \rho) + \gamma_r\rho$ at $S = 1000$ gives three anchor points: at $\rho = 0$, text `0.3435` (drop `0.4365`) and audio `0.8529`; at $\rho = 0.50$, text `0.6449` (drop `0.1351`) and audio `0.7820`; at $\rho = 1.0$, text `0.7800` (drop `0.0000`) and audio `0.0000`.

</details>
<details><summary>Final Answer</summary>

Maximizing the bimodal harmonic mean on a `0.01`-step grid places the Pareto knee at **`ρ* = 0.55`**, reaching a peak joint score of **`0.7086`**.

</details>

<a id="e12-06"></a>

#### E12-06: `[T2 Hand Math · Paper + Script]` Multi-Stream Masked Cross-Entropy (Moshi Down-Weighting and MiMo Stage Switch)

Consider an 8-codebook multi-stream model ($T = 20$ steps, text vocabulary `32`, audio vocabulary `64`) where `50%` of text positions are silence padding down-weighted by `0.5`. Layer-1 semantic weight is $\alpha_{\mathrm{sem}} = 10.0$ and the 7 residual layers use $\alpha_{\mathrm{aco}} = 1.0$. Using Eq. `(12-7)`, compare Stage 1 (audio off) versus Stage 2 (audio on), and contrast weighted versus uniform ($\alpha_{\mathrm{sem}} = 1.0$) audio losses and semantic weight share.

**Parameter Perturbation**: Raise $\alpha_{\mathrm{sem}}$ to `100.0` in `multistream_ce_loss_masked()` and compute the new layer-1 semantic share of audio gradients by hand.

<details><summary>Hint</summary>

Per-step total audio weight is $10 + 7 \times 1 = 17$, giving a semantic share of $10/17$. Stage-2 total loss normalizes by joint $Z_w$, while per-branch diagnostics normalize by each branch's own total weight.

</details>
<details><summary>Key Step</summary>

Stage 1 weighted text loss equals `3.7085` with audio loss strictly `0.0`. In Stage 2, raw semantic loss is `3.03742` versus `4.71779` averaged across the 7 residual layers, and the semantic layer commands $10/17 = \mathbf{58.82\%}$ of audio weight.

</details>
<details><summary>Final Answer</summary>

Stage 2 weighted audio loss drops to **`3.72934`** (versus **`4.50774`** under uniform weights), and the joint Stage 2 total loss under $Z_w$ in Eq. `(12-7)` is **`3.72846`**.

</details>

<a id="e12-08"></a>

#### E12-08: `[T2 Hand Math · Paper + Script]` DPO Analytical Gradient Check and Audio Duration-Bias Trap

Using Eqs. `(12-9)`–`(12-10)` with $\beta_{\mathrm{DPO}} = 0.2$, $\ln\pi_\theta(y_w) = -10.0$, $\ln\pi_\theta(y_l) = -14.0$, $\ln\pi_{\mathrm{ref}}(y_w) = -12.0$, and $\ln\pi_{\mathrm{ref}}(y_l) = -13.0$, compute the margin, loss, gradient with respect to $\ln\pi_\theta(y_w)$, and exact loss at $\pi_\theta = \pi_{\mathrm{ref}}$. Next, examine a `2:1` duration pair—a `160`-token long clip (policy mean `-1.10`, ref `-1.02`) against an `80`-token short clip (policy `-1.35`, ref `-1.42`) at $\beta_{\mathrm{DPO}} = 0.1$—and compute the raw total log-likelihood gap plus the DPO margin and gradients under the mismatched reference.

**Parameter Perturbation**: Scale $\beta_{\mathrm{DPO}}$ from `0.2` to `2.0` in `dpo_loss_and_grad()` and watch how quickly $\sigma(-\Delta_{\mathrm{DPO}})$ decays toward zero once the margin grows tenfold.

<details><summary>Hint</summary>

The implicit reward difference is $(\ln\pi_\theta(y_w) - \ln\pi_{\mathrm{ref}}(y_w)) - (\ln\pi_\theta(y_l) - \ln\pi_{\mathrm{ref}}(y_l))$; keep signs paired carefully on $y_l$. Sequence log-likelihood equals length times mean per-token log-likelihood.

</details>
<details><summary>Key Step</summary>

The basic margin is $\Delta_{\mathrm{DPO}} = 0.2 \times [(-10.0 - (-12.0)) - (-14.0 - (-13.0))] = \mathbf{0.600000}$. For the duration pair, current totals are `-176.0` versus `-108.0` (`68.0 nats` lower on the winner) and reference totals are `-163.2` versus `-113.6`.

</details>
<details><summary>Final Answer</summary>

The basic DPO loss is **`0.437488`** with analytical gradient $-0.2\,\sigma(-0.6) = \mathbf{-0.070869}$ (`7.18e-11` finite-difference error), and $\pi_\theta = \pi_{\mathrm{ref}}$ gives exact $\ln 2 = \mathbf{0.693147}$ (`0.0` error). On the duration pair under the skewed reference, the margin flips to **`-1.84`** with partial derivatives **`-0.086295`** and **`+0.086295`**.

</details>

<a id="e12-09"></a>

#### E12-09: `[T2 Hand Math · Paper + Script]` SimPO Length-Normalized Reward and Exact Scale Invariance

Apply Eq. `(12-11)` with $\beta_{\mathrm{SimPO}} = 2.0$ and $\gamma = 0.3$ to the inverted duration pair from `E12-08` ($|y_w| = 160$, total `-176.0`; $|y_l| = 80$, total `-108.0`). Compute the length-normalized rewards, margin, and loss, and check whether doubling both lengths and total log-likelihoods keeps the loss strictly invariant.

**Parameter Perturbation**: Raise $\gamma$ from `0.3` to `0.8` in `simpo_loss_and_grad()` and predict whether $\Delta_{\mathrm{SimPO}}$ turns negative and strengthens gradient push.

<details><summary>Hint</summary>

Divide each sequence's total log-likelihood by its own length $|y_w|$ or $|y_l|$ before multiplying by $\beta_{\mathrm{SimPO}}$ and subtracting $\gamma$.

</details>
<details><summary>Key Step</summary>

The length-normalized rewards are $\hat{r}_w = 2.0 \times (-176.0 / 160) = \mathbf{-2.20}$ and $\hat{r}_l = 2.0 \times (-108.0 / 80) = \mathbf{-2.70}$.

</details>
<details><summary>Final Answer</summary>

The net SimPO margin turns positive at **`+0.200000`** with loss $\ln(1 + e^{-0.2}) = \mathbf{0.598139}$. Doubling lengths and log-likelihoods together (`-352.0 / 320` versus `-216.0 / 160`) leaves per-token averages unchanged, yielding exact **`0.0`** scale-invariance error.

</details>

<a id="e12-10"></a>

#### E12-10: `[T2 Hand Math · Paper + Script]` Unpaired KTO and Prospect-Theoretic Loss-Aversion Gradients

Given 6 unpaired clips (first 2 positive, last 4 negative) with policy log-likelihoods $[-8.0, -9.5, -11.0, -10.5, -13.0, -12.0]$ and reference log-likelihoods $[-9.0, -9.5, -10.5, -11.5, -12.0, -11.5]$, evaluate Eq. `(12-12)` at $\beta_{\mathrm{KTO}} = 0.2$, $\lambda_D = 1.0$, $\lambda_U = 1.33$, and $z_0 = 0.25$. Compute overall loss, positive and negative means, and analytical gradient accuracy.

**Parameter Perturbation**: Set $\lambda_U$ to symmetric `1.0` in `kto_loss_and_grad()` and predict how much the negative mean loss and batch mean loss fall.

<details><summary>Hint</summary>

Positive clips pass $\beta_{\mathrm{KTO}}(r_i - z_0)$ into the sigmoid, while negative clips pass $\beta_{\mathrm{KTO}}(z_0 - r_i)$; treat stop-gradient $z_0$ as constant during differentiation.

</details>
<details><summary>Key Step</summary>

The log-ratios are $r_i = [+1.0, 0.0, -0.5, +1.0, -1.0, -0.5]$, giving a positive mean loss of **`0.487534`** across the 2 desirable clips ($\lambda_D = 1.0$).

</details>
<details><summary>Final Answer</summary>

Loss aversion ($\lambda_U = 1.33$) lifts the 4 negative clips' mean loss to **`0.631881`**, yielding a 6-clip batch mean KTO loss of **`0.583765`**. With $z_0$ stop-gradient, analytical gradients match central finite differences to **`3.70e-11`**.

</details>

<details><summary>Extended Exercises: Five Additional Staged Experiments and Solutions (E12-01, E12-03, E12-04, E12-05, E12-07)</summary>

<a id="e12-01"></a>

#### E12-01: `[T1 Warm-Up · Paper + Script]` Temperature-Scaled Multi-Domain Mixing and Rare-Dialect Limits

Using Eqs. `(12-2)`–`(12-3)`, compute two cases: (1) the two-domain hand example $N = [100, 1]$ at $T_{\mathrm{mix}} = 2$ for rare-domain share and oversampling factor; and (2) the four-domain corpus (`2600B / 1800B / 400B / 50B`) across $T_{\mathrm{mix}} \in \{1, 2, 5\}$ for dialect share and boost, plus the $L_1$ distance from uniform at $T_{\mathrm{mix}} = 1000$. Setting $T_{\mathrm{mix}} = 0.5$ in `temperature_scaled_mix()` illustrates head concentration.

<details><summary>Final Answer</summary>

Two-domain rare share is `1/11 = 0.090909` with oversampling boost `101/11 = 9.181818×`. Four-domain dialect shares are `1.031%` (`1.0000×`), `5.869%` (`5.6926×`), and `14.777%` (`14.3336×`); at $T_{\mathrm{mix}} = 1000$, $L_1$ error from uniform shrinks to `0.001364`.

</details>

<a id="e12-03"></a>

#### E12-03: `[T1 Warm-Up · Script Check]` Head-to-Head Quantitative Comparison of Five Anti-Forgetting Defenses

Compare all five defenses in-sample on 160 simulated 8D four-class examples (base step size `0.15`, `80` steps; rank-2 MoLoRA scaled by `1.4`; SALMONN reduced by `0.35` then `12` steps at `3.5×` rate; Eq. `(12-1)` KL distillation scaled by `0.85 × 0.45`). Raising MoLoRA rank to `4` in `molora_activation_distill_compare()` shows fitting capacity shifts.

<details><summary>Final Answer</summary>

Naive full tuning: text `0.6750` / audio `0.7937`; `50%` text replay: `0.8438` / `0.6813`; SALMONN activation tuning: `0.7688` / `0.7438`; MoLoRA frozen backbone: `1.0000` / `0.7375` (exact `0.0` text KL drift); self-generated KL distillation: `1.0000` / `0.8438` (cross-modal KL `0.0774`).

</details>

<a id="e12-04"></a>

#### E12-04: `[T1 Warm-Up · Script Check]` Emilia-Pipe Six-Stage Wild-Audio Curation Funnel Audit

Simulate six-stage filtering via Eq. `(12-6)` on 4,000 synthetic quality records (`15.22 h` total) with speaker purity `>= 0.80`, duration `3–30 s`, `WER <= 25%`, `DNSMOS >= 3.0`, and `SNR >= 10 dB`, auditing yield, precision, contamination, and acoustic quality. Skipping `S2` in `emilia_quality_funnel_sim()` quantifies source-separation gain.

<details><summary>Final Answer</summary>

Duration trims from `15.22 h` to `5.52 h` (`36.24%` retention); clean precision rises from `50.80%` to `98.57%` as residual contamination drops from `49.20%` to `1.43%`; mean DNSMOS increases from `2.932` to `3.598` with retained mean WER `9.54%`.

</details>

<a id="e12-05"></a>

#### E12-05: `[T1 Warm-Up · Script Check]` DNSMOS Quality-Threshold Yield–Precision Pareto Sweep

On the same 4,000 records from `E12-04`, sweep the Stage-6 DNSMOS gate across `2.0 / 2.5 / 3.0 / 3.5 / 4.0` and compare retention, precision, and mean DNSMOS. Use `emilia_threshold_sweep()` to quantify the marginal cost from `3.0` to `3.5`.

<details><summary>Final Answer</summary>

Across the five gates (duration retention / clean precision / mean DNSMOS): `2.0` → `40.11% / 93.03% / 3.520`; `2.5` → `39.76% / 93.89% / 3.531`; `3.0` → **`36.24% / 98.57% / 3.598`** (knee); `3.5` → `21.65% / 100.00% / 3.806`; `4.0` → `4.15% / 100.00% / 4.155`.

</details>

<a id="e12-07"></a>

#### E12-07: `[T2 Hand Math · Paper + Script]` Lhotse Dynamic Bucketing and FlashAttention `varlen` Packing

On 512 heavy-tailed log-normal clips (`1–45 s` at `12.5 Hz`), compare fixed-16 padded batches, Lhotse 8-bucket dynamic batching (`120 s` max), and FlashAttention `varlen` packing (`2048`-token containers + `cu_seqlens` block-diagonal masks) via Eq. `(12-8)` for padding waste, attention FLOP speedup, and cross-example leakage. Reducing buckets to `2` in `lhotse_dynamic_bucket_and_varlen()` shows waste rebounding.

<details><summary>Final Answer</summary>

Naive fixed batch: `68.49%` waste, `31.51%` utilization, `1.00×` baseline; Lhotse 8 buckets: `20.21%` waste, `79.79%` utilization, `3.87×` speedup; FlashAttention `varlen` packing: **`0.90%`** waste, **`99.10%`** utilization, **`6.53×`** speedup, with exact **`0.0`** cross-example attention weight under block-diagonal masking.

</details>

</details>

---

**Handbook Links & Next-Chapter Navigation**:

- **Multi-GPU SFT & offline preference practice**: Complete `ms-swift` and `LLaMA-Factory` fine-tuning recipes live in **[HB-03](../codes/chapters/ch00/research_en/03_training_sft_and_rl_recipes.md)**, and the 500-example bilingual `Qwen2.5-Omni` LoRA end-to-end walkthrough lives in **[HB-07 Workshop 2](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md)**. The variational proof of the KL-regularized optimal policy is archived in **[Appendix C §23.1](23_appendix-advanced-math.md#sec-23-1)**.
- **Next chapter**: Offline preference alignment is clean and stable, yet bounded by static logs—the policy cannot roll out new candidates to discover better acoustic reasoning chains or barge-in timing. Proceed to **[Chapter 13: Online Audio Reinforcement Learning, Flow-Matching Policy Optimization, and Full-Duplex Alignment](13_audio-reinforcement-learning.md)**, starting from a concise three-page MDP primer and unified online policy equation (§13.1) before tackling GRPO / GSPO, audio-native flow and diffusion RL (`FlowTTS-GRPO`, `DiffusionNFT`), DiffRO, and critical-window full-duplex alignment (DuplexPO), paired with the offline browser lab **[Lab 5 (GRPO/GSPO, DiffRO & WER Prosody Alignment Lab)](../assets/readme/lab/lab05_grpo_diffro_alignment.html?lang=en)** to contrast offline and online alignment behavior directly.

---

## Primary Sources and Further Reading

1. **Multimodal SFT, Instruction Adherence, Anti-Forgetting, and Streaming Packing**: Żelasko, P. et al. (2021), *Lhotse* ([arXiv:2110.12561](https://arxiv.org/abs/2110.12561)); Tang, C. et al. (2023), *SALMONN* ([arXiv:2310.13289](https://arxiv.org/abs/2310.13289)); He, H. et al. (2024), *Emilia* ([arXiv:2407.05361](https://arxiv.org/abs/2407.05361)); Xie, Z. & Wu, C. (2024), *Mini-Omni & VoiceAssistant-400K* ([arXiv:2408.16725](https://arxiv.org/abs/2408.16725)); Fang, Q. et al. (2024), *LLaMA-Omni & InstructS2S-200K* ([arXiv:2409.06666](https://arxiv.org/abs/2409.06666)); Défossez, A. et al. (2024), *Moshi* ([arXiv:2410.00037](https://arxiv.org/abs/2410.00037)); Held, W. et al. (2024), *DiVA* ([arXiv:2410.02678](https://arxiv.org/abs/2410.02678)); Chen, Y. et al. (2024), *VoiceBench* ([arXiv:2410.17196](https://arxiv.org/abs/2410.17196)); Wang, X. et al. (2024), *Freeze-Omni* ([arXiv:2411.00774](https://arxiv.org/abs/2411.00774)); Zeng, A. et al. (2024), *GLM-4-Voice* ([arXiv:2412.02612](https://arxiv.org/abs/2412.02612)); Abouelenin, A. et al. (2025), *Phi-4-Multimodal* ([arXiv:2503.01743](https://arxiv.org/abs/2503.01743)); Xu, J. et al. (2025), *Qwen2.5-Omni* ([arXiv:2503.20215](https://arxiv.org/abs/2503.20215)) & *Qwen3-Omni* ([arXiv:2509.17765](https://arxiv.org/abs/2509.17765)); Xie, Z. et al. (2025), *Audio-Reasoner* ([arXiv:2503.02318](https://arxiv.org/abs/2503.02318)); Gao, Y. et al. (2025), *IFEval-Audio* ([arXiv:2505.16774](https://arxiv.org/abs/2505.16774)); Lu, K.-H. et al. (2025), *Speech-IFEval* ([arXiv:2505.19037](https://arxiv.org/abs/2505.19037)) & *DeSTA2.5-Audio* ([arXiv:2507.02768](https://arxiv.org/abs/2507.02768)); Lin, Y. et al. (2025), *VERA* ([arXiv:2509.26542](https://arxiv.org/abs/2509.26542)); Cuervo, S. et al. (2025), *SALAD* ([arXiv:2510.13632](https://arxiv.org/abs/2510.13632)); Xiaomi MiMo-Audio Core Team (2025), *MiMo-Audio* ([arXiv:2512.23808](https://arxiv.org/abs/2512.23808)); Cui, J. et al. (2026), *MiniCPM-o 4.5* ([arXiv:2604.27393](https://arxiv.org/abs/2604.27393)).
2. **Offline Preference Optimization and Audio Alignment (DPO / SimPO / KTO)**: Rafailov, R. et al. (2023), *Direct Preference Optimization* ([arXiv:2305.18290](https://arxiv.org/abs/2305.18290)); Ethayarajh, K. et al. (2024), *KTO* ([arXiv:2402.01306](https://arxiv.org/abs/2402.01306)); Cideron, G. et al. (2024), *MusicRL* ([arXiv:2402.04229](https://arxiv.org/abs/2402.04229)); Zhang, D. et al. (2024), *SpeechAlign* ([arXiv:2404.05600](https://arxiv.org/abs/2404.05600)); Majumder, N. et al. (2024), *Tango 2* ([arXiv:2404.09956](https://arxiv.org/abs/2404.09956)); Meng, Y. et al. (2024), *SimPO* ([arXiv:2405.14734](https://arxiv.org/abs/2405.14734)); Chen, C. et al. (2024), *UNO* ([arXiv:2406.00654](https://arxiv.org/abs/2406.00654)); Anastassiou, P. et al. (2024), *Seed-TTS* ([arXiv:2406.02430](https://arxiv.org/abs/2406.02430)); Hu, Y. et al. (2024), *RIO* ([arXiv:2407.02243](https://arxiv.org/abs/2407.02243)); Gao, X. et al. (2024), *Emo-DPO* ([arXiv:2409.10157](https://arxiv.org/abs/2409.10157)); Luo, R. et al. (2025), *OpenOmni* ([arXiv:2501.04561](https://arxiv.org/abs/2501.04561)); *FPO* ([arXiv:2502.02950](https://arxiv.org/abs/2502.02950)); *INTP* ([arXiv:2505.04113](https://arxiv.org/abs/2505.04113)); Huang, A. et al. (2025), *Step-Audio-AQAA* ([arXiv:2506.08967](https://arxiv.org/abs/2506.08967)); Xia, K. et al. (2025), *MPO* ([arXiv:2509.00685](https://arxiv.org/abs/2509.00685)); *ARDM-DPO* ([arXiv:2509.18928](https://arxiv.org/abs/2509.18928)); Kotoge, R. et al. (2025), *TKTO* ([arXiv:2510.05799](https://arxiv.org/abs/2510.05799)); Tu, W. et al. (2025), *UltraVoice* ([arXiv:2510.22588](https://arxiv.org/abs/2510.22588)); *Step-Audio-EditX* ([arXiv:2511.03601](https://arxiv.org/abs/2511.03601)); Tan, H. et al. (2026), *SimEvolve* (formerly `SimPOTrans`, two-stage RL for simultaneous speech translation, distinct from SimPO, [arXiv:2610.35042](https://arxiv.org/abs/2610.35042)).
