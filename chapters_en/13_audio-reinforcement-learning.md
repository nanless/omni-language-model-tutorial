# Chapter 13: Online Audio Reinforcement Learning, Flow-Matching Policy Optimization & Full-Duplex Alignment

🌐 [简体中文](../chapters/13_audio-reinforcement-learning.md) ｜ **English**

> **Prerequisites & Dual-Track Reading Guide (as of 2026-12-25)**: This chapter sits at **Gate 2b + 3**, continuing from [Chapter 12 (Multimodal Instruction Tuning, Anti-Forgetting Defenses & Offline Preference Optimization)](12_multimodal-sft-and-preference.md) and connecting [Chapter 5 §5.2 and §5.5](05_tts-speech-generation.md#sec-5-2) on flow matching and four-dimensional reward interfaces, [Chapter 7 §7.4](07_audio-understanding-reasoning.md#sec-7-4) on acoustic chains of thought, and [Chapter 9](09_full-duplex-dialogue.md) on the five-state full-duplex machine. **Readers with zero reinforcement learning background do not need to detour**: **§13.1** establishes the unified online RL master equation, minimal sequential-decision MDP, clipped importance sampling, and critic-free group-relative advantages on the spot. First-pass core readers should study **§13.1–§13.2** and **§13.3.4** to master GRPO/GSPO, `FlowTTS-GRPO`/`DiffusionNFT`, DiffRO, and multi-GPU VRAM accounting, leaving **§13.3.1–§13.3.3** marked `[★★ Advanced]` for a second pass. Open **[Browser Interactive Lab 5 (GRPO/GSPO, DiffRO & WER Prosody Alignment Lab)](../assets/readme/lab/lab05_grpo_diffro_alignment.html?lang=en)** alongside your reading, listen to the **4 deterministic comparative audio clips** ([`MANIFEST.json`](../codes/chapters/ch10/audio/MANIFEST.json)), and run the **8 pure-NumPy zero-GPU exercises (`E13-01`–`E13-08`)** consolidated in [`chapter10_experiments.py`](../codes/chapters/ch10/chapter10_experiments.py).

| Reading Track | Recommended Coverage | Interactive Lab, Audio & Skip Guidance |
|---|---|---|
| **First-Pass Core Track (Track A Overview / Track B Core)** | §13.1 Unified Master Equation, MDP & Group Advantage → §13.2 GRPO/GSPO, DiffRO & Audio-Native Flow-Matching RL → §13.3.4 VRAM Ledger & §13.4 | Pair with [Lab 5](../assets/readme/lab/lab05_grpo_diffro_alignment.html?lang=en) and the 4 `ch10` audio clips; Track A readers can complete `§13.1–§13.2.1` in ~30 min |
| **Second-Pass Advanced Track (Track B Adv. / Track D, `§13.3 [★★]`)** | Full chapter including §13.3.1–§13.3.3 folded derivations (DuplexPO, MGRD, Post-RLVR Audio RLHF) & extended exercises `E13-05`, `E13-06`, `E13-08` | Pair with [Appendix C §23.1](23_appendix-advanced-math.md#sec-23-1) variance proofs, [HB-03](../codes/chapters/ch00/research_en/03_training_sft_and_rl_recipes.md) multi-GPU RL recipes & [HB-07](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md) |

[Chapter 12 §12.3](12_multimodal-sft-and-preference.md#sec-12-3) derived the offline preference optimization family built over static preference logs (DPO Eqs. `12-9`–`12-10`, SimPO, and KTO). While offline preference keeps memory predictable, it stays bounded by the static dataset ceiling: the policy cannot actively sample high-scoring reasoning trajectories beyond the log, nor can it turn non-differentiable word error rate (WER), speaker cosine similarity `SIM-o`, or full-duplex barge-in yield latency directly into live exploration signals.

This chapter unfolds along three threads—building an online RL foundation via a unified master equation and minimal MDP, unlocking discrete and continuous audio online optimization, and landing full-duplex critical-window surgery plus distributed multi-GPU VRAM accounting. **§13.1** establishes the unified online audio RL master equation, its six control knobs, Figure 123's two-dimensional mechanism taxonomy, and a self-contained derivation of sequential MDPs, clipped importance sampling, and group-relative advantages. **§13.2** dissects GRPO zero-variance collapse, sequence-level GSPO for sparse MoE, the DiffRO straight-through bypass, policy-gate upgrades (`DAPO`, `Dr. GRPO`, `SAPO`, `CISPO`), and two audio-native flow-matching/diffusion RL routes (`FlowTTS-GRPO` and `DiffusionNFT`). **§13.3** keeps the multi-GPU VRAM ledger and DeepSpeed ZeRO-2/3 audio-head boundaries in the main body while folding detailed DuplexPO, MGRD, and post-RLVR generative audio RLHF derivations into expandable drawers. **§13.4** closes with falsifiable failure boundaries, an engineering selection matrix, and 8 zero-GPU exercises.

### Chapter Highlights Quick Index

| Chapter Highlight | Equations | Figures | Experiments / Exercises |
|---|---|---|---|
| Online RL Master Equation, MDP Policy Gradient, Clipped Ratios & Group Advantage ([§13.1](#sec-13-1)) | Master Eq., Eqs. (13-1)–(13-3) | Fig. 123, Fig. 13-SVG | [Lab 5](../assets/readme/lab/lab05_grpo_diffro_alignment.html?lang=en), [`E13-01`](#e13-01) |
| Online GRPO Collapse, MoE Sequence GSPO, DiffRO & Audio-Native Flow-Matching RL ([§13.2](#sec-13-2)) | Eqs. (13-4)–(13-11b) | Fig. 56, Fig. 151, Fig. 57, Fig. 158 | [`E13-01`](#e13-01)–[`E13-04`](#e13-04) |
| Full-Duplex DuplexPO, Grounded MGRD, Post-RLVR RLHF & Distributed VRAM Ledger ([§13.3](#sec-13-3)) | Eqs. (13-12)–(13-15) | Fig. 58, Fig. 124, Fig. 13-SVG-2 | [`E13-05`](#e13-05)–[`E13-08`](#e13-08) |

### Core Notation Quick Reference (Disambiguation)

| Symbol | Meaning & Engineering Role | Units / Range |
|---|---|---|
| $\rho_{j,t},\; s_j(\theta)$ | Token-level and sequence geometric-mean importance sampling ratios | Positive reals; equal to $1$ on-policy |
| $\hat{A}_j,\; \mu_R,\; \sigma_R,\; \delta_r$ | Group-relative advantage, group mean, population std (`ddof=0`) & reward-std stabilizer | Dimensionless; $\delta_r \approx 10^{-8}$ |
| $\Delta_\rho,\; \varepsilon_{\mathrm{clip}},\; \varepsilon_{\mathrm{GSPO}}$ | Schulman $k_3$ ratio offset $\rho_{\mathrm{ref}}-1$; token/sequence clipping bounds | Scalars; typical `0.20` and $4\times 10^{-4}$ |
| $T_g,\; \tau_{\mathrm{sapo}},\; \tau$ | Gumbel-Softmax temperature; SAPO soft-gate temperature; continuous flow-matching time | $T_g > 0$; $\tau_{\mathrm{sapo}} > 0$; $\tau \in [0, 1]$ |
| $N_{\mathrm{loc}},\; P_{\mathrm{DP}},\; P_{\mathrm{EP}}$ | Per-GPU local parameter count, data parallelism degree & MoE expert parallelism degree | Parameter count, positive integers |

---

<a name="sec-13-1"></a>

## 13.1 Unified Online RL Master Equation, Minimal Sequential Decision-Making & Clipped Importance Sampling

Chapter 12's supervised fine-tuning and offline preference optimization teach an omni model to follow instructions and mimic high-quality logged answers, yet production voice workloads still run into **exposure bias** and the **non-differentiable metric bottleneck**. During teacher-forced training, the model always conditions on ground-truth prefixes, whereas at inference time one slightly mispredicted early acoustic token snowballs frame by frame; meanwhile WER, speaker cosine similarity `SIM-o`, and full-duplex barge-in delay cannot be differentiated directly. Online reinforcement learning resolves both barriers by letting the policy generate its own trajectories and feeding credit back from external verifiable scorers.

<a name="sec-13-1-1"></a>

### 13.1.1 Unified Online Audio RL Master Equation, Six Knobs & Figure 123 Two-Dimensional Taxonomy

Confronted with more than a dozen algorithm names—DPO, SimPO, KTO, GRPO, GSPO, DAPO, SAPO, CISPO, DiffRO, `FlowTTS-GRPO`, `DiffusionNFT`, DuplexPO, and MGRD—readers do not need to treat them as disconnected systems. Grasp the plain-English skeleton first, then use the master equation below as a **chapter roadmap**:

> **Chapter Roadmap (Skeleton First; Unpacked Piece by Piece in §13.1.2–§13.2)**: `Policy Update = Avg over Rollouts [ Trust-Region Gate × Relative Advantage (+ push / − suppress) × Active-Mask Log-Prob Gradient ] − KL Anchor Pull`

Sample a spoken reply $y$ for prompt $x$, push its probability up along $+\nabla_\theta \ln \pi_\theta$ when relative advantage $A_j > 0$, push it down when $A_j < 0$, and subtract a KL anchor to reference policy $\pi_{\mathrm{ref}}$ to prevent forgetting. That intuition crystallizes into the **Unified Online Audio RL Master Equation** governing Chapters 12–13 (every piece is derived step by step in the sections that follow):

$$
\nabla_\theta \mathcal{J}_{\mathrm{master}}(\theta)
= \mathbb{E}_{x,\, y \sim \pi_{\mathrm{samp}}}\!\left[
\sum_{t \in \mathcal{M}(y)}
\underbrace{w_{j,t}(\theta)}_{\mathrm{Knob\ 3:\ Ratio/Gate}}
\cdot
\underbrace{A_j(x, y)}_{\mathrm{Knob\ 2:\ Credit/Reward}}
\cdot
\underbrace{\nabla_\theta \ln \pi_\theta\!\left(y_{j,t} \mid x, y_{j,<t}\right)}_{\mathrm{Knob\ 4/6:\ Mask\ \&\ Diff\ Path}}
\right]
- \underbrace{\beta_{\mathrm{KL}}\, \nabla_\theta D_{\mathrm{KL}}\!\left(\pi_\theta \,\|\, \pi_{\mathrm{ref}}\right)}_{\mathrm{Knob\ 5:\ KL\ Anchor}}
$$

| Symbol | Role | Plain-English Meaning | Dimensions, Units & Range |
|---|---|---|---|
| $\pi_{\mathrm{samp}}$ | Knob 1 | Sampling distribution producing training trajectories (static offline log or online snapshot $\pi_{\mathrm{old}}$) | Conditional distribution; online groups imply $\frac{1}{G}\sum_{j=1}^{G}$ |
| $A_j(x, y)$ | Knob 2 | Relative advantage or credit score of trajectory $j$ (decides whether to reinforce or suppress) | Dimensionless scalar; positive boosts, negative suppresses |
| $w_{j,t}(\theta)$ | Knob 3 | Trust-region weight or soft/hard gate (dampens off-policy ratio spikes or MoE jitter) | Non-negative scalar; equals $1$ when on-policy and unclipped |
| $\mathcal{M}(y)$ | Knob 4 | Active position mask permitting gradient flow (e.g., interruption critical windows or non-tie groups) | Time-step index subset $\subseteq \{1,\dots,\lvert y \rvert\}$ |
| $\beta_{\mathrm{KL}},\; \pi_{\mathrm{ref}}$ | Knob 5 | KL penalty weight and frozen reference policy (guards against policy drift or audio degradation) | $\beta_{\mathrm{KL}} \ge 0$; reference conditional distribution |
| $\nabla_\theta \ln \pi_\theta$ | Knob 6 | Parameter gradient channel (black-box log-derivative, Gumbel-ST, or continuous velocity-field gradient) | Vector matching parameter dimension of $\theta$ |

> **Qualitative Roadmap Quick-View (No Premature Math)**: Turning these knobs specializes the same master equation into the book's four flagship algorithms (full equations and worked numbers follow in their dedicated sections):

| Target Algorithm | Knob 1: Rollout Source | Knob 2: Credit Signal | Knobs 3 / 4 / 6: Gate & Gradient Path | Section |
|---|---|---|---|---|
| **DPO** | Offline static winner/loser pairs | Push winner up, loser down | Inverted-rank weight over full reply | Ch. 12 §12.3.1 |
| **GRPO** | Online group sampled per prompt | Above-mean up, below-mean down | Per-token ratio clip + KL anchor | §13.2.1 |
| **GSPO** | Online group sampled per prompt | Same group-relative advantage | Sequence geometric mean flattens MoE spikes | §13.2.2 |
| **DiffRO** | Policy emits soft/hard tokens | Frozen multi-task scorer | Gumbel-ST bypass skips vocoder | §13.2.3 |

> **Failure Boundary**: The master equation assumes each step exposes an explicit or differentiable probability or velocity density; for masked discrete diffusion audio models such as `DIFFA-2`, single-step likelihoods cannot be evaluated exactly and require absorbing-state variational lower bounds with antithetic sampling (VRPO, homed in [Chapter 17 §17.3](17_continuous-and-diffusion-audio-lm.md#sec-17-3)).

The table below maps all six architectural knobs to the concrete audio pathologies they target and their representative algorithms:

| Architectural Knob | Target Audio Pathology | Typical Settings & Representative Algorithms |
|---|---|---|
| **Knob 1: Sampling Regime** ($\pi_{\mathrm{samp}}$) | Static logs only vs. access to online verifiers | Offline pairs → **DPO / SimPO**; offline unpaired → **KTO**; online groups → **GRPO family** |
| **Knob 2: Credit Source** ($A_j$) | Critic doubling VRAM or pure rule tasks breeding "answering machines" | Group standardization → **GRPO**; drop std denominator → **Dr. GRPO**; acoustic grounding → **MGRD**; open chat → **AudioRubrics / Rubric RM** |
| **Knob 3: Trust-Region Gate** ($w_{j,t}$) | MoE routing flips spiking ratios or hard clipping creating zero-gradient dead zones | Sequence geometric mean → **GSPO**; asymmetric clip → **DAPO**; soft gate → **SAPO**; stop-grad clip → **CISPO** |
| **Knob 4: Temporal / Group Mask** ($\mathcal{M}$) | Full-duplex barge-in gradients harming QA content or all-tie groups idling compute | Window-only gradient → **DuplexPO**; drop all-tie groups → **DAPO**; word-level repair → **FPO / TKTO** |
| **Knob 5: Reference Anchor** ($\beta_{\mathrm{KL}}$) | Long-utterance log-likelihood bias or unanchored robotic drawl | Reference-free length norm → **SimPO**; non-negative per-token anchor → **Schulman $k_3$ KL** |
| **Knob 6: Differentiable & Continuous Bridge** (Gradient Path) | Slow vocoder synthesis or continuous flow-matching ODEs lacking step likelihoods | Gumbel-ST to frozen MTR → **DiffRO**; audio-native continuous flow/diffusion RL → **FlowTTS-GRPO / DiffusionNFT** |

Projecting these six knobs onto the two-dimensional plane of sampling regime (offline vs. online) against credit and gradient granularity (black-box advantages vs. fine-grained acoustic or differentiable paths) yields the post-training mechanism taxonomy across Chapters 12–13:

![Figure 123: Two-dimensional mechanism taxonomy of audio reinforcement learning and preference optimization across sampling regime and credit/gradient granularity](../figures_en/fig123_concept_audio_rl_taxonomy.png)

**Three-Step Guide to Reading Figure 123**:

1. **Read the two axes first**: The horizontal axis runs from left to right by **how trajectories are obtained** (static offline logs on the left, active online group exploration on the right); the vertical axis rises by **how fine-grained the gradient pathway is** (black-box sequence or token advantages at the bottom, advancing upward into temporal-mask surgery, fine-grained acoustic scoring, and straight-through or continuous-flow differentiable backpropagation).
2. **Inspect the two bottom foundations**: Bottom-left **DPO / SimPO / KTO** eliminate the partition function $Z(x)$ in closed form without online rollouts, bounded by static corpus quality (Chapter 12 §12.3); bottom-right **GRPO** drops the Critic via group-relative advantages, while **GSPO** uses the sequence geometric mean $s_j = (\prod \rho_t)^{1/L}$ to flatten sparse-MoE routing spikes (§13.2.1–§13.2.2).
3. **Trace the two audio-specialized upper quadrants**: Top-left **DiffRO** (CosyVoice 3) routes frozen ASR/SER gradients straight back into `25 Hz` discrete speech tokens via Gumbel-ST without decoding waveforms (§13.2.3). Top-right arranges online fine-grained routes in two tiers—the top tier holds audio-native flow-matching/diffusion RL (**`FlowTTS-GRPO` + `DiffusionNFT`**, aligning continuous velocity fields directly to WER, `SIM-o`, and prosody instead of porting vision `Flow-GRPO`), and the lower tier holds **`DuplexPO`** (interruption window mask `m=1` protecting semantics) and **`MGRD / AudioRubrics`** (acoustic-grounded judge gating, with `Audio-DeepThinker` reaching `MMAR 74.0%`).

<a name="sec-13-1-2"></a>

### 13.1.2 Minimal Sequential-Decision MDP, Off-Policy Importance Ratios & PPO Clipping (Eqs. `13-1` and `13-2`)

To connect autoregressive speech generation rigorously to online policy updates, cast "given prompt $x$, emit a $T$-token reply $y = a_{1:T}$ frame by frame" as a finite-horizon Markov decision process (MDP) with deterministic transitions. The state $s_t = (x, a_{1:t-1})$ is the prefix history, the action $a_t \in \mathcal{V}$ is the discrete token sampled at step $t$, the policy $\pi_\theta(a_t \mid s_t)$ is the Transformer's Softmax output distribution, and once generation finishes an external verifier awards one scalar utterance return $R(x, a_{1:T})$.

Even though randomly drawing discrete tokens is non-differentiable, the log-derivative identity writes the expected-return gradient as the classic score-function (REINFORCE) policy gradient:

$$
\pi_\theta(a_{1:T}\mid x) = \prod_{t=1}^{T} \pi_\theta(a_t \mid s_t),
\qquad
\nabla_\theta \mathbb{E}_{y\sim\pi_\theta}\!\left[R(x,y)\right]
= \mathbb{E}_{y\sim\pi_\theta}\!\left[R(x,y)\sum_{t=1}^{T}\nabla_\theta \ln \pi_\theta(a_t \mid s_t)\right]
\tag{13-1}
$$

| Symbol | Role | Plain-English Meaning | Dimensions, Units & Range |
|---|---|---|---|
| $x$ | Prompt | Audio features or text instruction fed into the model | Conditioning context sequence |
| $a_{1:T},\; T$ | Rollout | $T$-token discrete reply trajectory $y$ emitted frame by frame | Action sequence $a_t \in \mathcal{V}$, $T \in \mathbb{Z}_{\ge 1}$ |
| $s_t$ | Prefix state | History generated prior to step $t$, $(x, a_{1:t-1})$ | Deterministic prefix concatenation |
| $\pi_\theta(a_t \mid s_t)$ | Policy prob | Transformer Softmax probability assigned to action $a_t$ at step $t$ | Scalar $\in (0, 1]$ |
| $R(x, y)$ | Utterance return | Scalar verifiable score awarded by an external judge after completion | Real scalar (independent of $\theta$) |

In real audio training, sampling a batch of full spoken trajectories takes far longer than backpropagating through them. Reusing one rollout batch from old snapshot $\pi_{\mathrm{old}}$ across multiple updates breaks into two intuitive pieces:

- **Step 1: Importance sampling (reweighting yesterday's tasting menu)**. Suppose we sampled dishes under yesterday's probabilities $\pi_{\mathrm{old}}$ while today's updated policy $\pi_\theta$ shifted order weights; instead of cooking everything again, multiply each old sample by the probability ratio $\rho_t = \pi_\theta / \pi_{\mathrm{old}}$ to estimate expectations under $\pi_\theta$ without bias.
- **Step 2: PPO pessimistic lower-bound clipping**. If a rare high-reward token spikes to `15×`, raw reweighting blows up weights. PPO computes both the raw gain $\rho_t \hat{A}$ and a capped gain locking $\rho_t$ inside $[1-\varepsilon_{\mathrm{clip}}, 1+\varepsilon_{\mathrm{clip}}]$, then takes the pessimistic $\min$—preferring slightly smaller gains over destabilizing step jumps:

$$
\mathbb{E}_{y\sim\pi_\theta}[f(y)]
= \mathbb{E}_{y\sim\pi_{\mathrm{old}}}\!\left[\frac{\pi_\theta(y\mid x)}{\pi_{\mathrm{old}}(y\mid x)}\,f(y)\right],
\qquad
\rho_t(\theta) = \frac{\pi_\theta(a_t\mid s_t)}{\pi_{\mathrm{old}}(a_t\mid s_t)},
\qquad
L^{\mathrm{clip}}_t(\theta) = \min\!\Bigl(\rho_t\hat{A},\;\operatorname{clip}(\rho_t,\,1-\varepsilon_{\mathrm{clip}},\,1+\varepsilon_{\mathrm{clip}})\hat{A}\Bigr)
\tag{13-2}
$$

| Symbol | Role | Plain-English Meaning | Dimensions, Units & Range |
|---|---|---|---|
| $\pi_{\mathrm{old}}$ | Behavior policy | Frozen policy snapshot that generated the current batch of rollouts | Conditional distribution covering support of $\pi_\theta$ |
| $\rho_t(\theta)$ | Importance ratio | Probability ratio of new vs. old policy on sampled action $a_t$ | Positive real; equals $1$ on the first on-policy step |
| $\hat{A}$ | Credit signal | Standardized trajectory advantage (positive reinforces, negative suppresses) | Dimensionless scalar |
| $\varepsilon_{\mathrm{clip}}$ | Trust-region bound | Symmetric clip half-width locking per-step probability scaling inside a safe band | Positive real; typically `0.20` (band `[0.80, 1.20]`) |
| $L^{\mathrm{clip}}_t(\theta)$ | Surrogate objective | Pessimistic minimum of unclipped and clipped branches preventing oversized updates | Real scalar; maximized |

> **30-Second Plug-In Check**: (1) **Three-action ratio explosion and clipping**: take a 3-token vocabulary with $\pi_{\mathrm{old}} = [0.70, 0.28, 0.02]^\top$ where rollout draws the rare action $a=3$ (probability `0.02`). After two updates, $\pi_\theta = [0.50, 0.20, 0.30]^\top$, spiking the raw ratio to $\rho = 0.30 / 0.02 = \mathbf{15.0}$. With $\hat{A}=+1$ and $\varepsilon_{\mathrm{clip}}=0.20$, clipping caps $\operatorname{clip}(15.0, 0.80, 1.20) = \mathbf{1.20}$ and $\min(15.0, 1.20) = \mathbf{1.20}$, zeroing the derivative to avert divergence. (2) **200-token audio sequence product warning**: even a tiny `5%` per-token drift ($\rho_t = 1.05$) compounds over 200 steps to $1.05^{200} \approx \mathbf{17{,}292.58}$, while $\rho_t = 0.95$ collapses to $0.95^{200} \approx \mathbf{0.000035}$. That exponential blowup directly motivates sequence geometric-mean ratios in GSPO below.

| Advantage Sign | Ratio Zone ($\varepsilon_{\mathrm{clip}}=0.20$) | Value of $\min(\rho_t\hat{A}, \operatorname{clip}(\rho_t)\hat{A})$ | Gradient Status & Engineering Meaning |
|---|---|---|---|
| $\hat{A} > 0$ (good action) | $\rho_t > 1.20$ | $1.20\,\hat{A}$ (constant) | **Zeroed**: prevents over-pushing high-reward probability |
| $\hat{A} > 0$ (good action) | $\rho_t < 0.80$ | $\rho_t\,\hat{A}$ (unclipped) | **Active**: pulls an under-weighted good action back up |
| $\hat{A} < 0$ (bad action) | $\rho_t < 0.80$ | $0.80\,\hat{A}$ (constant) | **Zeroed**: prevents crushing action probability to `0` |
| $\hat{A} < 0$ (bad action) | $\rho_t > 1.20$ | $\rho_t\,\hat{A}$ (unclipped) | **Active**: pushes an inflated bad action back down |

<details data-pdf-mode="open-compact"><summary>Derivation Proof: REINFORCE Log-Derivative Identity and Unbiased Baseline Variance Reduction (Eq. 13-1)</summary>

Summing over trajectories in finite vocabulary $\mathcal{V}$ and moving the gradient operator inside the sum (since $R(x,y)$ does not depend on $\theta$):

$$
\nabla_\theta \sum_y \pi_\theta(y\mid x) R(x,y)
= \sum_y R(x,y)\nabla_\theta \pi_\theta(y\mid x)
= \sum_y \pi_\theta(y\mid x) R(x,y)\nabla_\theta \ln \pi_\theta(y\mid x)
$$

Substituting $\ln \prod_{t=1}^T \pi_\theta(a_t\mid s_t) = \sum_{t=1}^T \ln \pi_\theta(a_t\mid s_t)$ yields Eq. `(13-1)`. If $R(x,y)\equiv c$ is constant, then $\sum_y c\,\nabla_\theta \pi_\theta(y\mid x) = c\,\nabla_\theta 1 = 0$, proving that subtracting any action-independent baseline $b(x)$ leaves the expected gradient strictly unbiased. Numerically, if two replies score raw returns `100` and `101`, their mean square reaches `(100^2+101^2)/2 = 10,100.5`; subtracting mean baseline `100.5` yields `-0.5` and `+0.5`, dropping the mean square to `0.25` and boosting signal-to-noise scale by over **`40,402×`**.

</details>

> **Failure Boundary**: When sparse-MoE expert routing flips push a negative-advantage token far upward ($\rho_t \gg 1+\varepsilon_{\mathrm{clip}}$), the $\min$ in Eq. `(13-2)` selects the **unclipped branch** $\rho_t\hat{A}$, amplifying that negative gradient by dozens of times in a single step; without a reference KL anchor, multi-step off-policy updates also drift away from natural speech distributions.

<a name="sec-13-1-3"></a>

### 13.1.3 Critic-Free Group-Relative Advantage & Population Standard Deviation `ddof=0` (Eq. `13-3`)

Classic PPO maintains a value network (Critic) matching the policy's parameter count to estimate baseline $b(x)$, inflating VRAM by `40%–50%` on 7B–32B omni backbones. **Group Relative Policy Optimization (GRPO)** removes the entire Critic cleanly: sample $G$ candidate spoken replies $\{y_1, \dots, y_G\}$ in parallel for the same prompt $x$, center by the group mean, and divide by the group's population standard deviation $\sigma_R$.

Why **divide by $\sigma_R$** and specifically use **`ddof=0`** (dividing by $G$ rather than $G - 1$)? Dividing by $\sigma_R$ normalizes differing scorer scales—such as `0–1` accuracy versus `0–100` prosody scores—onto one gradient magnitude; `ddof=0` treats the $G$ rollouts as the complete finite set for this update step rather than an unbiased sample estimate, yielding unit variance across the group and matching official DeepSeek-R1/GRPO implementations:

$$
\mu_R = \frac{1}{G}\sum_{j=1}^{G} r_j,
\qquad
\sigma_R = \sqrt{\frac{1}{G}\sum_{j=1}^{G}(r_j - \mu_R)^2},
\qquad
\hat{A}_j = \frac{r_j - \mu_R}{\sigma_R + \delta_r}
\tag{13-3}
$$

| Symbol | Role | Plain-English Meaning | Dimensions, Units & Range |
|---|---|---|---|
| $G$ | Group size | Number of candidate spoken trajectories sampled per prompt | Positive integer; typically `4 / 8 / 16` for audio |
| $r_j$ | Trajectory return | Verifiable composite scalar score for candidate $j$ | Real scalar (e.g., `0/1` or `1 - WER`) |
| $\mu_R,\; \sigma_R$ | Group statistics | Arithmetic mean and population std (dividing by $G$, i.e., `ddof=0`) | Real scalar and non-negative real |
| $\delta_r$ | Zero-guard constant | Tiny stabilizer preventing division by zero on all-tie groups ($\sigma_R=0$) | Small positive constant, typically $10^{-8}$ (`0` in hand limit) |
| $\hat{A}_j$ | Relative advantage | Standardized z-score of trajectory $j$ relative to its group mean | Real scalar; group sum equals exact `0` |

> **30-Second Plug-In Check**: Take `G = 4` voice-assistant replies to *"Push tomorrow's 3 PM meeting back half an hour"* with verifiable rewards $\mathbf{r} = [1.0, 0.8, 0.6, 0.0]^\top$ ($\delta_r \to 0$). The mean is $\mu_R = (1.0+0.8+0.6+0.0)/4 = \mathbf{0.60}$. Using `ddof=0` (dividing by `4`), the population variance is $\sigma_R^2 = (0.4^2+0.2^2+0^2+(-0.6)^2)/4 = 0.56/4 = \mathbf{0.14}$, giving $\sigma_R = \sqrt{0.14} \approx \mathbf{0.374166}$ and standardized advantages $\hat{\mathbf{A}} \approx \mathbf{[+1.0690,\; +0.5345,\; 0.0000,\; -1.6036]^\top}$ whose sum is exact `0`. Sanity contrast: accidentally passing unbiased sample std `ddof=1` (dividing by `3`) inflates $\sigma_R$ to `0.432049` and shrinks every advantage magnitude to `[+0.9258, +0.4629, 0.0000, -1.3887]`.

| Rollout | Spoken Output Illustration | Verifiable Reward $r_j$ | Deviation $r_j - 0.60$ | Standardized Advantage $\hat{A}_j$ (`ddof=0`) |
|---|---|---:|---:|---:|
| $y_1$ | Clean and exact: *"Moved your meeting to 3:30 PM tomorrow."* | `1.0` | `+0.40` | **`+1.0690`** (strong positive push) |
| $y_2$ | Correct semantics with minor filler: *"Um, moved to 3:30 PM."* | `0.8` | `+0.20` | **`+0.5345`** (mild positive push) |
| $y_3$ | Correct info with final syllable clipped short | `0.6` | `0.00` | `0.0000` (neutral, no push) |
| $y_4$ | Misheard time: *"Moved your meeting to 2:30 PM tomorrow."* | `0.0` | `-0.60` | **`-1.6036`** (strong negative push) |

> **Failure Boundary**: Whenever all $G$ trajectories in a binary-reward group succeed (`[1,1,1,1]`) or fail (`[0,0,0,0]`), $\sigma_R = 0$ and every numerator $r_j - \mu_R \equiv 0$, forcing all advantages $\hat{A}_j \equiv 0$ and zeroing the pure surrogate policy gradient completely.

The three-panel diagram below juxtaposes this chapter's core online audio optimization mechanisms: `(a)` critic-free group-relative advantages (GRPO), `(b)` the `1±ε` probability-ratio clipping window (PPO), and `(c)` the DiffRO Gumbel-ST straight-through gradient bypass anchored to the continuous flow-matching routes (`FlowTTS-GRPO / DiffusionNFT`) at the bottom:

![Figure 13-SVG: Three core online audio RL mechanisms—GRPO group-relative advantage, 1±ε ratio clipping window, and DiffRO straight-through gradient bypass with continuous flow routes](../figures_en/svg/svg_ch13_grpo_diffro.svg)

**Three Questions to Read Figure 13-SVG**:

1. **How does panel `(a)` GRPO assign credit without a Critic?** It samples $G=4$ candidate trajectories for the same audio prompt, scores them via external black-box judges (WER / `SIM-o` / rules), and z-scores rewards within the group using population std `ddof=0`; the group mean serves as an automatic baseline saving `40–50%` VRAM, while highlighting zero-variance collapse when every rollout ties.
2. **Where does panel `(b)` PPO's `1±ε` clipping window cut off gradients?** Inside the safe band $\rho \in [0.80, 1.20]$ ($\varepsilon=0.20$), gradients pass freely; positive advantages above $\rho > 1.20$ and negative advantages below $\rho < 0.80$ flatten into zero-slope plateaus to stop overshooting. Meanwhile, upward excursions on negative advantages stay unclipped, and hard plateaus turn into dead zones under MoE routing jitter—motivating GSPO, DAPO, and SAPO below.
3. **What do panel `(c)`'s DiffRO bypass and bottom continuous-flow anchors solve?** The upper branch uses a Gumbel-ST bypass (`T_g = 0.5–1.0`) to feed hard one-hot tokens forward into a frozen MTR while routing soft-Jacobian gradients backward to `z_t`, skipping vocoder decoding and external ASR completely. The green anchor strip at the bottom bridges discrete token optimization to continuous flow-matching TTS via `FlowTTS-GRPO` (rewriting the ODE as an equivalent reverse SDE for step likelihoods) and `DiffusionNFT` (implicit positive/negative fine-tuning directly on the forward denoising velocity field).

---

<a name="sec-13-2"></a>

## 13.2 Online Verifiable RL, Audio-Native Flow-Matching RL & Differentiable DiffRO

Offline preference hits the ceiling of logged static corpora; by contrast, acoustic QA, event timestamping, streaming simultaneous translation, and expressive speech synthesis naturally furnish fast objective verifiers and frozen neural perceptual scorers. This section unpacks **GRPO**, **GSPO**, **DiffRO**, four policy-gate upgrades, and the two audio-native flow-matching/diffusion RL pipelines (**`FlowTTS-GRPO`** and **`DiffusionNFT`**).

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab05_grpo_diffro_alignment.html?lang=en&embed=1" data-sim-title="Lab 5 Interactive Micro-Simulator: GRPO/GSPO, DiffRO Temperature Trade-Off & WER Prosody Alignment">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Micro-Simulator: Lab 5 GRPO/GSPO, DiffRO &amp; WER Prosody Alignment Lab
      <span class="sim-embed-sub">Listen first to Tab 1 robotic monotone vs. natural prosody, then trigger zero-variance collapse, compare GSPO routing stability, and inspect DiffRO temperature variance in Tabs 2–4</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Expand Interactive Micro-Simulator</button>
      <a class="btn-link" href="../assets/readme/lab/lab05_grpo_diffro_alignment.html?lang=en">Open Fullscreen</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

<a name="sec-13-2-1"></a>

### 13.2.1 GRPO Objective, Schulman $k_3$ KL, Zero-Variance Collapse & WER Hacking (Eqs. `13-4`–`13-7`)

In Reinforcement Learning with Verifiable Rewards (RLVR) for audio, each sampled trajectory $y_j$ receives a scalar return combining **task accuracy**, **structural formatting**, and **anti-cheating penalties** (Shao et al., `arXiv:2402.03300`):

$$
\begin{aligned}
R(x, y_j) &= \lambda_{\mathrm{acc}}\, R_{\mathrm{acc}}(x, y_j) + \lambda_{\mathrm{fmt}}\, R_{\mathrm{fmt}}(y_j) - \lambda_{\mathrm{pen}}\, R_{\mathrm{pen}}(y_j), \\
R_{\mathrm{ASR}} &= \max\!\left(0,\, 1 - \mathrm{WER}(y_j, y^*)\right), \qquad
\mathrm{tIoU}\!\left([t_s, t_e], [t_s^*, t_e^*]\right) = \frac{\max\!\left(0,\, \min(t_e, t_e^*) - \max(t_s, t_s^*)\right)}{\max(t_e, t_e^*) - \min(t_s, t_s^*)}
\end{aligned}
\tag{13-4}
$$

> **Symbol Gloss**: $\lambda_{\mathrm{acc}}, \lambda_{\mathrm{fmt}}, \lambda_{\mathrm{pen}}$ are non-negative weights; $R_{\mathrm{ASR}} \in [0, 1]$ maps transcription WER into a monotonically increasing return; $\mathrm{tIoU} \in [0, 1]$ is the temporal intersection-over-union between predicted event window $[t_s, t_e]$ and ground truth $[t_s^*, t_e^*]$.

Before assembling the full GRPO objective, unpack the **Schulman $k_3$ non-negative KL estimator** on its own. A plain per-token log ratio $-\ln(\pi_{\mathrm{ref}}/\pi_\theta)$ can turn negative on individual tokens and fluctuate sharply. Letting $x = \pi_{\mathrm{ref}}/\pi_\theta > 0$, concavity of the logarithm keeps $\ln x$ strictly below its tangent line $x - 1$ at $x = 1$ ($x - 1 \ge \ln x$), so their vertical gap is never negative and vanishes only at $x = 1$:

$$
k_3(x) = x - \ln x - 1 \ge 0, \qquad
x \triangleq \frac{\pi_{\mathrm{ref}}(y_{j,t}\mid x, y_{j,<t})}{\pi_\theta(y_{j,t}\mid x, y_{j,<t})}
$$

Here $x$ denotes the reference-to-policy probability ratio at step $t$, ensuring $k_3(x) \ge 0$ everywhere with an exact zero at $x = 1$:

| Ratio $x = \pi_{\mathrm{ref}} / \pi_\theta$ | $\ln x$ | $k_3(x) = x - \ln x - 1$ | Geometric & Engineering Meaning |
|---:|---:|---:|---|
| `0.5` (policy prob doubled) | `-0.6931` | **`+0.1931`** | Drifted from ref → positive KL penalty |
| **`1.0` (exact match)** | `0.0000` | **`0.0000`** | Tangent point → zero penalty |
| `2.0` (policy prob halved) | `+0.6931` | **`+0.3069`** | Drifted from ref → positive KL penalty |

Reusing the group-relative advantage $\hat{A}_j$ directly from Eq. `(13-3)` without repeating its definition, we combine the token-level clipped surrogate with the $k_3$ KL anchor into the complete GRPO objective:

$$
\begin{aligned}
\widehat{D}_{\mathrm{KL}}^{(k_3)}\!\left(\pi_\theta \,\|\, \pi_{\mathrm{ref}}\right)_{j,t}
&= \frac{\pi_{\mathrm{ref}}(y_{j,t}\mid x, y_{j,<t})}{\pi_\theta(y_{j,t}\mid x, y_{j,<t})}
 - \ln\frac{\pi_{\mathrm{ref}}(y_{j,t}\mid x, y_{j,<t})}{\pi_\theta(y_{j,t}\mid x, y_{j,<t})} - 1 \ge 0, \\
\mathcal{J}_{\mathrm{GRPO}}(\theta)
&= \mathbb{E}_{x, \{y_j\}}\!\left[
\frac{1}{G}\sum_{j=1}^{G}\frac{1}{|y_j|}\sum_{t=1}^{|y_j|}
\left(
\min\!\Big(\rho_{j,t}(\theta)\hat{A}_j,\; \operatorname{clip}\!\left(\rho_{j,t}(\theta), 1-\varepsilon_{\mathrm{clip}}, 1+\varepsilon_{\mathrm{clip}}\right)\hat{A}_j\Big)
- \beta_{\mathrm{KL}}\, \widehat{D}_{\mathrm{KL}}^{(k_3)}
\right)
\right]
\end{aligned}
\tag{13-5}
$$

| Symbol | Role | Plain-English Meaning | Dimensions, Units & Range |
|---|---|---|---|
| $\rho_{j,t}(\theta)$ | Importance ratio | New-to-old probability ratio $\pi_\theta/\pi_{\mathrm{old}}$ at token $t$ of rollout $j$ | Positive real scalar |
| $\widehat{D}_{\mathrm{KL}}^{(k_3)}$ | Regularization estimator | Always non-negative Schulman $k_3$ per-token divergence (ratio direction $\pi_{\mathrm{ref}}/\pi_\theta$) | Non-negative real; `0` when $\pi_\theta = \pi_{\mathrm{ref}}$ |
| $\lvert y_j \rvert$ | Trajectory length | Total token count of rollout $j$ used for per-sequence averaging | Positive integer |
| $\varepsilon_{\mathrm{clip}},\; \beta_{\mathrm{KL}}$ | Stability knobs | Symmetric clip half-width and KL anchor weight | $\varepsilon_{\mathrm{clip}} \approx 0.20$; $\beta_{\mathrm{KL}} \ge 0$ |

> **30-Second Plug-In Check**: Follow `E13-01` (a 6-second street recording asking *"How many times did the dog bark before the siren?"*) with 4 three-token rollouts, rewards $\mathbf{r}=[1,1,0,0]$, $\varepsilon_{\mathrm{clip}}=0.20$ (`20%` bounds), and $\beta_{\mathrm{KL}}=0.04$. Mean $\mu_R=0.5$ and population std $\sigma_R=0.5$ give $\hat{\mathbf{A}}=[+1, +1, -1, -1]$. Across 12 tokens, rollout 2's first token shifts by `+0.25` to $\rho=e^{0.25}=\mathbf{1.284 > 1.20}$ (`+28.4%`, hitting the upper clip under positive advantage), while rollout 4's first token shifts by `-0.30` to $\rho=e^{-0.30}=\mathbf{0.741 < 0.80}$ (hitting the lower clip under negative advantage), yielding an exact clipped fraction of $2/12 = \mathbf{16.67\%}$, objective $\mathcal{J}_{\mathrm{GRPO}} = \mathbf{0.053966}$, and mean $k_3 = \mathbf{0.008356}$. If all four rollouts tie (`[1,1,1,1]`), the pure surrogate gradient norm drops strictly to `0.0`, while keeping KL leaves an L2 norm of just `0.001474` across the 12 per-log-prob derivatives.

| Rollout $y_j$ | Sampled Reply Summary | Reward $r_j$ | Advantage $\hat{A}_j$ | Step-1 $\Delta\ln\pi$ / Ratio $\rho$ | Clip Decision & Gradient Status |
|---|---|---:|---:|---:|---|
| Rollout 1 | *"Barks at 1.1 s and 2.3 s → 2 barks"* | `1` | **`+1.0`** | `+0.10` / `1.105` | Inside `[0.8, 1.2]` → normal positive update |
| Rollout 2 | *"Heard two barks before the siren → 2"* | `1` | **`+1.0`** | `+0.25` / **`1.284`** | Upper clip active → surrogate gradient zero |
| Rollout 3 | *"Too noisy outside, guessing 3 barks"* | `0` | **`-1.0`** | `-0.10` / `0.905` | Inside `[0.8, 1.2]` → normal negative push |
| Rollout 4 | *"Only a siren, no dog barking → 0"* | `0` | **`-1.0`** | `-0.30` / **`0.741`** | Lower clip active → surrogate gradient zero |

<details data-pdf-mode="open-compact"><summary>Derivation Proof: Schulman k3 Unbiased Non-Negativity, Variance Comparison, and 2025-2026 Audio RLVR Lineage</summary>

**1. Non-negativity and Taylor expansion of Schulman $k_3$**: Fix a prefix and let $p=\pi_\theta$ and $q=\pi_{\mathrm{ref}}$ share support, with $\rho_{\mathrm{ref}}=q/p$. The elementary inequality $\ln\rho_{\mathrm{ref}} \le \rho_{\mathrm{ref}} - 1$ ensures $k_3 = \rho_{\mathrm{ref}} - \ln\rho_{\mathrm{ref}} - 1 \ge 0$; since $\mathbb{E}_p[\rho_{\mathrm{ref}}] = \sum_y q(y) = 1$, taking expectations under $p$ yields $\mathbb{E}_p[k_3] = D_{\mathrm{KL}}(p\|q)$ (averaging directly under an older policy $\pi_{\mathrm{old}}$ breaks this identity).

Letting $\Delta_\rho = \rho_{\mathrm{ref}} - 1$ (distinct from reward stabilizer $\delta_r$), expanding $\ln(1+\Delta_\rho) = \Delta_\rho - \frac{1}{2}\Delta_\rho^2 + \frac{1}{3}\Delta_\rho^3 - \cdots$ gives $k_3 = \frac{1}{2}\Delta_\rho^2 + O(\Delta_\rho^3)$, canceling first-order fluctuations exactly, whereas the plain log ratio $-\ln\rho_{\mathrm{ref}} = -\Delta_\rho + O(\Delta_\rho^2)$ retains linear variance.

**2. Two-point reference variance check**: With uniform reference $q=(0.5, 0.5)$ and variance $p_1 p_2 (x_1 - x_2)^2$, at $p_1 = 0.6$ the variance of $k_3$ is just `0.00003` versus `0.03946` for the plain log ratio. At $p_1 = 0.99$, however, the rare event $p_2 = 0.01$ hits $\rho_{\mathrm{ref},2} = 50$ ($k_3(50)\approx 45.09$), spiking $k_3$ variance to `19.95835` versus `0.20904`; averaging $k_3$ under a uniform old policy then gives `22.63806` against true KL `0.63715` (full proof in [Appendix C §23.1](23_appendix-advanced-math.md#sec-23-1)).

**3. 2025–2026 Audio RLVR System Lineage** (multi-GPU scripts live in [HB-03](../codes/chapters/ch00/research_en/03_training_sft_and_rl_recipes.md)):

| Direction | Representative Systems & Primary Sources | Core Mechanism or Key Reported Metric |
|---|---|---|
| **Understanding & Reasoning** | **R1-AQA** (`2503.11197`) / **R1-Omni** (`2503.05379`) / **SARI** (`2504.15900`) | Objective acoustic QA & curriculum filtering (R1-AQA MMAU `64.5%`) |
| **Long CoT & Rubrics** | **EchoInk-R1** (`2505.04623`) / **Audio-Thinker** (`2508.08039`) / **Audio-DeepThinker** (`2604.18187`) / **AudioRubrics-7B** (`2608.02831`) | Acoustic long-CoT & dynamic rubrics (DeepThinker MMAR `74.0%`, MMAU `78.5%`; AudioRubrics MMAU `78.00%`, MMAR `65.80%`) |
| **Generation & Self-Supervised** | **GRPO for LLM-TTS** / **F5R-TTS** (`2504.02407`) / **Hibiki-Zero** (`2602.11072`) / **Audio-R1** (`2610.34609`) | Discrete LLM-TTS group alignment, alignment-free simultaneous translation & label-free mask infilling (Audio-R1 MMAR `70.3%`) |

</details>

Production audio RLVR frequently hits two severe pathologies: **zero-variance group collapse** and **single-metric reward hacking**.

First, examine the **zero-variance collapse probability law and dynamic sampling**. On binary verifiable audio tasks (such as multiple-choice acoustic QA or thresholded `tIoU >= 0.5`) with independent pass probability $r_j \sim \mathrm{Bernoulli}(p)$, all-ones occurs with probability $p^G$ and all-zeros with $(1-p)^G$. Because these events are mutually exclusive, the surrogate gradient freeze probability and effective compute utilization are:

$$
P_{\mathrm{collapse}}(p, G) = p^G + (1 - p)^G,
\qquad
U_{\mathrm{eff}}(p, G) = 1 - p^G - (1 - p)^G
\tag{13-6}
$$

| Symbol | Role | Plain-English Meaning | Dimensions, Units & Range |
|---|---|---|---|
| $p$ | Prompt difficulty | Single-rollout pass probability of the current policy on this prompt | Dimensionless probability, $[0, 1]$ |
| $G$ | Group size | Number of candidate trajectories sampled per prompt | Positive integer |
| $P_{\mathrm{collapse}}$ | Collapse rate | Probability that all rollouts tie and lose within-group ranking signal | Probability, $[0, 1]$ |
| $U_{\mathrm{eff}}$ | Effective utilization | Fraction of sampled groups producing nonzero relative advantages | Probability, $[0, 1]$ |

> **30-Second Plug-In Check**: Two compact tables separate exact all-tie idling from near-tie variance amplification (`E13-01` confirms Eq. `13-6` over 2,000 Monte Carlo trials with max error `0.0256`). Practical fixes include **dynamic sampling filters** (DAPO / SARI discarding $\sigma_R=0$ groups), smooth continuous rewards, or dropping $1/\sigma_R$ via `Dr. GRPO` (§13.2.4).

| Prompt Pass Rate $p$ ($G = 8$) | Collapse Rate $P_{\mathrm{collapse}}$ | Effective Compute $U_{\mathrm{eff}}$ | Curriculum Regime |
|---:|---:|---:|---|
| **`0.50` (balanced difficulty)** | **`0.78%`** ($2 \times 0.5^8$) | **`99.22%`** | Peak learning efficiency |
| `0.95` (too easy) or `0.05` (too hard) | **`66.34%`** ($0.95^8 + 0.05^8$) | **`33.66%`** | Two-thirds of rollouts idle |

| Near-Tie Case | Group Rewards $\mathbf{r}$ | Pop. Std $\sigma_R$ | Amplified Advantage $\hat{A}$ | Engineering Risk |
|---|---|---:|---:|---|
| 7 pass, 1 fail ($G=8$) | `[1,1,1,1,1,1,1,0]` | `0.3307` ($\sqrt{7}/8$) | Lone fail **`-2.646`** ($-\sqrt{7}$) | Single-sample overshoot |
| `0.1%` WER jitter ($G=4$) | `1 - WER = [0.960,0.959,0.960,0.960]` | `4.33e-4` | **`-1.732`** / `+0.577` | Noise becomes full gradient |

Second, examine **single-metric reward hacking**. [WaveRL (`arXiv:2612.18324v1`)](https://arxiv.org/html/2612.18324v1) decodes student speech into waveforms and re-encodes them with a frozen TTS teacher to evaluate quality across differing vocabularies; empirically, inserting `0.5–3 s` of silence into 500 utterances without altering text content artificially inflates raw teacher likelihood rewards, requiring averaging strictly over valid prediction units alongside independent blind listening. To reproduce how a bare WER objective bends natural speech into robotic drawling, experiment `E13-02` defines a **pedagogical synthetic proxy function** in 2D style space $\boldsymbol{\theta} = (u_c, u_d)$ (an analytical teaching model, not a physical acoustic law):

$$
\begin{aligned}
\mathrm{WER}(u_c, u_d) &= 0.012 + 0.18\,\exp\!\left(-(0.85 u_c + 0.55 u_d)\right), \\
R_{\mathrm{prosody}}(u_c, u_d) &= 0.72 + 0.22\left(1 - e^{-1.1 u_c}\right) - 0.18\, u_d^{2}, \\
J_{\mathrm{proxy}}(u_c, u_d) &= w_{\mathrm{wer}}\!\left(1 - \mathrm{WER} + 0.045\ln(1 + u_d)\right) + w_{\mathrm{pro}} R_{\mathrm{prosody}} - \beta_{\mathrm{KL}}\,\frac{1}{2}\|\boldsymbol{\theta} - \boldsymbol{\theta}_0\|_2^2
\end{aligned}
\tag{13-7}
$$

| Symbol | Role | Plain-English Meaning | Dimensions, Units & Range |
|---|---|---|---|
| $u_c,\; u_d$ | Control vars | Genuine articulation clarity and mechanical drawl intensity | Non-negative reals, $u_c, u_d \ge 0$ |
| $\boldsymbol{\theta}_0$ | Ref anchor | Frozen initial policy coordinates (worked case $(0.10, 0)$) | 2D real vector |
| $\mathrm{WER},\; R_{\mathrm{prosody}}$ | Synthetic proxies | Modeled WER (lowered by drawl too) and prosody (drops as $-u_d^2$) | Dimensionless scalars |
| $w_{\mathrm{wer}},\; w_{\mathrm{pro}},\; \beta_{\mathrm{KL}}$ | Weights | Intelligibility weight, prosody guardrail weight, and KL pull | Non-negative reals |
| $J_{\mathrm{proxy}}$ | Teaching objective | Composite proxy return (naturalness $S = \operatorname{clip}(2.65 + 1.85 R_{\mathrm{prosody}} + 0.50(0.20 - \mathrm{WER}), 1, 5)$) | Real scalar |

Over 90 ascent steps in `E13-02`, the weak-guardrail single-metric regime ($w_{\mathrm{pro}}=0, \beta_{\mathrm{KL}}=0.001$) drives WER from `17.73%` down to `2.87%` yet expands drawl to `1.848`, pulling simulated naturalness down by `-0.8816` from its step-9 peak `4.1488` to `3.2672`. Turning on prosody and moderate KL guardrails ($w_{\mathrm{pro}}=0.8, \beta_{\mathrm{KL}}=0.025$) still brings WER to `4.36%`, pins drawl at `0.178`, and lifts simulated naturalness to **`4.4080`**. In addition, $1/|y_j|$ normalization in Eq. `(13-5)` induces length bias on negative-advantage errors (padding filler tokens dilutes per-step penalties), remedied by global valid-token normalization or `Dr. GRPO`.

> **Failure Boundary**: Binary verifiable rewards stall rapidly on all-tie extremes; falling proxy WER or rising simulated scores cannot independently prove real listener preference and must be audited via matched blind listening and multi-axis worst-metric monitors.

![Figure 56: GRPO group-advantage zero-variance collapse U-wall and single-WER reward hacking scissors contrast](../figures_en/fig56_ch11_grpo_zero_variance_collapse.png)

**Three-Step Guide to Reading Figure 56**:

1. **Read the U-wall on the left**: The vertical axis tracks all-tie probability. At pass rate $p=0.95$ and group size $G=8$, `66.3%` of sampled groups lose their surrogate gradient.
2. **Track WER convergence at top right**: The dashed red curve (WER-only proxy) and solid green curve (combined guardrails) reach simulated WERs of `2.87%` and `4.36%`, respectively.
3. **Spot the naturalness scissors at bottom right**: The red simulated score peaks at `4.15` on step 9 before falling to `3.27`, whereas the green run enables both prosody weighting and moderate KL to climb steadily to `4.408` (isolating either factor individually requires holding the other fixed in a single-factor ablation).

**Comparative Listening Pair 1: Real-Speech Robotic Drawl vs. Fluent Control**. Both clips are exported by [`generate_ch10_audio.py`](../codes/chapters/ch10/examples/generate_ch10_audio.py) from the same real Mandarin female recording `zh_female_clean.wav` at shared gain **`1.0625`**; full diagnostics live in [`MANIFEST.json`](../codes/chapters/ch10/audio/MANIFEST.json) (**lower headphone volume before playback**):

| Audio Clip Link (`16 kHz` Mono, Shared Gain `1.0625`) | Duration | RMS / Peak (dBFS) | Second-by-Second Listening Cues & Measured Acoustics |
|---|---:|---|---|
| [ch10_wer_reward_hacking_robotic.wav](../codes/chapters/ch10/audio/ch10_wer_reward_hacking_robotic.wav) | `3.20 s` | `-17.371` / `-4.054` | Robotic staccato drawl stretched `1.455×`: 4 segments placed at `0.12 / 0.88 / 1.64 / 2.40 s`, `240.0 ms` mechanical pauses, flattened via a `175 Hz` monotone vocoder (autocorrelation $f_0$ std **`16.90 Hz`**) |
| [ch10_prosody_kl_guarded_natural.wav](../codes/chapters/ch10/audio/ch10_prosody_kl_guarded_natural.wav) | `2.20 s` | `-17.017` / `-1.412` | Fluent real Mandarin female speech control (`60.0 ms` nominal natural pause) preserving expressive intonation (autocorrelation $f_0$ std **`54.69 Hz`**) |

<a name="sec-13-2-2"></a>

### 13.2.2 GSPO Sequence-Level Importance Ratios & MoE Routing Stability (Eqs. `13-8` and `13-9`)

When omni backbones scale from dense 7B models to sparse Mixture-of-Experts architectures (such as `Qwen3-Omni-30B-A3B`, 48 layers, 128 experts, Top-8 active), token-level GRPO triggers **expert-routing jitter variance explosion**. Even a `0.01%` router weight shift can flip a boundary token from Expert A to Expert B, jolting its single-step log-probability by $\pm 1.5$ or more and spiking $\rho_{j,t}$ by dozens of times. **Group Sequence Policy Optimization (GSPO, Zheng et al., `arXiv:2507.18071`)** replaces token ratios with a length-normalized **sequence geometric-mean ratio $s_j(\theta)$** so isolated routing flips average out across the utterance:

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
\tag{13-8}
$$

| Symbol | Role | Plain-English Meaning | Dimensions, Units & Range |
|---|---|---|---|
| $s_j(\theta)$ | Sequence ratio | Geometric mean of per-token probability ratios across full reply $j$ | Positive real; equals $1$ on-policy |
| $\lvert y_j \rvert$ | Sequence length | Root order bringing the joint utterance ratio back to per-token scale | Positive integer |
| $\varepsilon_{\mathrm{GSPO}}$ | Sequence clip half-width | Tight trust-region threshold scaling roughly as $O(1/L)$, far narrower than token clipping | Positive real; typically $4\times 10^{-4}$ for long replies |
| $\hat{A}_j$ | Group advantage | Relative advantage of trajectory $j$ from Eq. `(13-3)` | Dimensionless scalar |

**Why geometric mean rather than arithmetic mean? (Killer Contrast)** Suppose two adjacent tokens suffer opposite MoE expert switches $\Delta\ln\pi = (+1.50, -1.50)$, yielding token ratios $e^{+1.50} = \mathbf{4.4817}$ and $e^{-1.50} = \mathbf{0.2231}$. Their **arithmetic mean** explodes to $(4.4817 + 0.2231)/2 = \mathbf{2.3524}$—the upward spike completely dominates—whereas their **geometric mean** evaluates to $\sqrt{4.4817 \times 0.2231} = e^{(+1.50 - 1.50)/2} = \mathbf{1.0000}$, canceling opposite routing jitters identically.

Applying one line of exponential chain-rule differentiation to unclipped sequence $j$—with $u_j(\theta) = \frac{1}{|y_j|}\sum_t(\ln\pi_\theta - \ln\pi_{\mathrm{old}})$ and $\nabla_\theta \ln\pi_{\mathrm{old}} = 0$, so $\nabla_\theta e^{u_j(\theta)} = e^{u_j(\theta)}\nabla_\theta u_j(\theta)$—factors the single scalar $s_j(\theta)$ cleanly outside the token sum:

$$
\nabla_\theta \mathcal{J}_{\mathrm{GSPO}}^{(j)}(\theta)
= s_j(\theta)\, \hat{A}_j \cdot \frac{1}{|y_j|}\sum_{t=1}^{|y_j|} \nabla_\theta \ln\pi_\theta\!\left(y_{j,t}\mid x, y_{j,<t}\right)
\tag{13-9}
$$

> **Symbol Gloss**: $\nabla_\theta \mathcal{J}_{\mathrm{GSPO}}^{(j)}$ is the parameter gradient for unclipped trajectory $j$; every position $t$ accumulates $\nabla_\theta \ln\pi_\theta$ with identical weight $s_j(\theta)\hat{A}_j/|y_j|$, eliminating GRPO's unclipped single-token explosion on negative advantages.

| Comparison Axis | Token-Level GRPO (Eq. `13-5`) | Sequence-Level GSPO (Eqs. `13-8`–`13-9`) |
|---|---|---|
| Importance ratio scope | Independent per-token $\rho_{j,t}$ | Whole-sequence geometric mean $s_j = (\prod_t \rho_{j,t})^{1/\lvert y_j \rvert}$ |
| `+1.50 / -1.50` jitter average | Arithmetic mean **`2.3524`** (spike remains) | Geometric mean **`1.0000`** (exact cancellation) |
| Intra-sequence gradient weight | Jumps per token; up to `63×` on negative $\hat{A}$ | Uniform scalar $s_j(\theta)\hat{A}_j/\lvert y_j \rvert$ across utterance |
| Clip scale & best-fit backbone | $\varepsilon_{\mathrm{clip}} \approx 0.20$, dense models | $\varepsilon_{\mathrm{GSPO}} \approx 4\times 10^{-4}$ ($O(1/L)$), sparse MoE |

> **30-Second Plug-In Check**: (1) **Five-token routing-flip hand check**: consider two 5-token replies hit by MoE boundary switches with log-probability shifts $\Delta\ln\pi_1 = (+1.50, -1.50, +0.0005, 0, 0)$ and $\Delta\ln\pi_2 = (-1.10, +1.10, -0.0005, 0, 0)$. Under token-level GRPO, the first token spikes to $\rho_{1,1}=e^{1.50}\approx \mathbf{4.4817}$; if $\hat{A}_1=-1$, `min` picks the unclipped branch and magnifies that token's negative gradient by **`4.48×`**. Under GSPO, the sequence-mean log shift is only $+0.0001$, holding $s_1 = e^{0.0001} \approx \mathbf{1.0001}$. (2) **`E13-03` sparse-MoE benchmark ($G=8, L=128$, 10% flip rate, std `1.15`)**: GRPO token ratios show std **`0.9761`** and extreme spikes up to **`63.69`** (unclipped negative amplification of **`63.69×`**, `4.31%` tokens clipped); GSPO compresses ratio std **`32.8×`** down to **`0.029723`** and caps peaks at **`1.120405`** (`55.94%` sequences clipped at $\varepsilon_{\mathrm{GSPO}}=4\times 10^{-4}$).

<details data-pdf-mode="open-compact"><summary>Derivation Proof: 128-Step Routing-Jitter Scaling Law, O(1/L) Sequence Clip Width, and Single-Step Degenerate Check (E13-03)</summary>

Modeling each step's routing flip as an independent zero-mean shock (10% trigger probability, std `1.15`), $L=128$ steps average `12.8` flips whose sum has std $\sqrt{12.8}\times 1.15 \approx 4.11$; averaging over 128 steps cuts std to $4.11/128 \approx \mathbf{0.032}$. Following this $1/\sqrt{L}$ scaling law, quadrupling $L$ to `512` halves `E13-03`'s measured std further to `0.014817`.

Why must $\varepsilon_{\mathrm{GSPO}}$ be orders of magnitude smaller than `0.20`? On an $L=500$ audio reply, adding just `0.001` in log-probability per token yields a joint likelihood ratio of $e^{0.5}\approx 1.65$, while its 500th root is only $s_j = e^{0.001}\approx 1.001$. Leaving $\varepsilon = 0.20$ would allow endpoint $s_j=1.2$ to correspond to a joint sequence ratio of $1.2^{500} \approx e^{91.16}$. Scaling $\varepsilon_{\mathrm{GSPO}} = O(1/L)$ keeps the endpoint joint likelihood ratio of constant order (full derivation in [Appendix C §23.1](23_appendix-advanced-math.md#sec-23-1)). Single-step degenerate check: at $L=1$, $s_j = \rho_{j,1}$; with rewards `[1, 0]`, ratios `[1.1, 1.0]`, and no KL, GRPO ($\varepsilon=0.2$) gives `(1.1-1)/2 = 0.05` while GSPO ($\varepsilon=0.0004$) gives `(1.0004-1)/2 = 0.0002`, matching identically whenever clip width and advantage definitions align.

</details>

> **Failure Boundary**: GSPO relies on opposite-sign routing flips roughly canceling across the utterance; persistent one-sided routing drift can still push the sequence mean out of bounds, and sharing one fixed $\varepsilon_{\mathrm{GSPO}}$ across varying utterance lengths changes effective joint-ratio strictness exponentially with length, so length distributions must be monitored alongside clip rates.

![Figure 151: MoE audio RL stability comparing token-level GRPO routing spikes against sequence-level GSPO geometric-mean smoothing](../figures_en/fig151_concept_grpo_vs_gspo_moe_routing.png)

**Three-Step Guide to Reading Figure 151**:

1. **Trace expert switches atop panel `(a)`**: Across 8 audio tokens, the updated policy flips experts at only two boundary positions—`y3` (`E2→E7`) and `y6` (`E4→E7`).
2. **Inspect the token-ratio bars beneath panel `(a)`**: Those two flips alone erupt into red spikes `3.28!` and `3.22!`, tearing apart per-token weights outside the clip band.
3. **Compare the geometric mean in panel `(b)`**: Averaging in log-space compresses the 8-step geometric mean to `~1.14`, inside the illustrative band `[0.8, 1.2]`; switching to the empirical tight bound `0.0004` crosses the endpoint, with actual gradient zeroing governed by the advantage sign.

**Comparative Listening Pair 2: Real-Speech Frame-Level Jitter, Triple Repeats & Smooth Control**. Both clips derive from real expressive English speech (`en_expressive_fast.wav`) with shared export gain **`0.844665`** (see [`MANIFEST.json`](../codes/chapters/ch10/audio/MANIFEST.json)); **lower volume before playback**. The filenames label the target failure modes rather than sampling two trained policies:

| Audio Clip Link (`16 kHz` Mono, Shared Gain `0.844665`) | Duration | RMS / Peak (dBFS) | Second-by-Second Listening Cues & Measured Acoustics |
|---|---:|---|---|
| [ch10_grpo_collapse_high_temp_jitter.wav](../codes/chapters/ch10/audio/ch10_grpo_collapse_high_temp_jitter.wav) | `2.56 s` | `-18.348` / `-1.412` | Corrupted with `40 ms` frame-level pitch/speed warble, `15.5 Hz` amplitude flutter, and `64 ms` triple repeats at `0.86–1.06 s` and `1.62–1.82 s` (autocorrelation frame $f_0$ jump RMS **`105.04 Hz`**) |
| [ch10_gspo_aligned_smooth_speech.wav](../codes/chapters/ch10/audio/ch10_gspo_aligned_smooth_speech.wav) | `2.56 s` | `-18.172` / `-3.405` | Clean smooth real-speech control (fast voiced/unvoiced transitions yield **`99.89 Hz`** on the same `40 ms` tracker, `1.05×` ratio); focus listening on flutter, warble, and stutter repeats at the two marked windows |

<a name="sec-13-2-3"></a>

### 13.2.3 DiffRO Straight-Through Gumbel-Softmax Differentiable Token Optimization (Eqs. `13-10` and `13-11`)

In neural-codec TTS (such as `CosyVoice 3`, `2505.17589`, 25 Hz 6,561-code FSQ), standard online RL must decode every rollout back into a `24 kHz` waveform before calling external Whisper for scoring, creating severe throughput bottlenecks and high discrete-sampling variance. **Differentiable Reward Optimization (DiffRO, Gao et al., `arXiv:2507.05911`)** freezes a **Multi-Task Rewarder (MTR)** directly inside discrete speech-token space (jointly scoring ASR, SER, SQA, and speaker attributes) and bridges hard forward sampling with smooth backward gradients via the **Straight-Through (ST) Gumbel-Softmax estimator**.

Why inject **Gumbel noise $g_{t,v}$**? Taking a deterministic `argmax` over logits $\mathbf{z}_t$ always picks the top word without exploration. Adding i.i.d. standard Gumbel draws $g_{t,v} = -\ln(-\ln u_{t,v})$ before `argmax` guarantees that every token wins with probability matching $\operatorname{softmax}(\mathbf{z}_t)$ identically—turning random categorical sampling into "add noise, then take max":

$$
\tilde{y}_{t,v} = \frac{\exp\!\left((z_{t,v} + g_{t,v}) / T_g\right)}{\sum_{v'=1}^{V}\exp\!\left((z_{t,v'} + g_{t,v'}) / T_g\right)},
\qquad
\hat{\mathbf{y}}_t^{\mathrm{ST}} = \operatorname{one\_hot}\!\left(\arg\max_v \tilde{y}_{t,v}\right) + \tilde{\mathbf{y}}_t - \operatorname{sg}\!\left(\tilde{\mathbf{y}}_t\right)
\tag{13-10}
$$

> **Two-Line Straight-Through Estimator (STE) Split**:
>
> - **Forward value (loss evaluation)**: $\tilde{\mathbf{y}}_t - \operatorname{sg}(\tilde{\mathbf{y}}_t) = \mathbf{0}$ cancels numerically, sending an exact hard one-hot token $\operatorname{one\_hot}(\arg\max_v \tilde{y}_{t,v})$ into the frozen MTR so its input distribution stays undistorted.
> - **Backward derivative (backprop)**: both $\operatorname{one\_hot}(\cdot)$ and $\operatorname{sg}(\tilde{\mathbf{y}}_t)$ have zero derivative, leaving only $+\tilde{\mathbf{y}}_t$ alive so upstream gradients flow smoothly through the soft Softmax Jacobian into $\mathbf{z}_t$.

| Symbol | Role | Plain-English Meaning | Dimensions, Units & Range |
|---|---|---|---|
| $\mathbf{z}_t \in \mathbb{R}^V$ | Policy logits | Step-$t$ TTS language-model logits over the discrete speech vocabulary | $V$-dim real vector (e.g., `6,561`-dim) |
| $g_{t,v}$ | Random noise | Standard Gumbel draw $-\ln(-\ln u_{t,v})$ from $u_{t,v}\sim\mathcal{U}(0,1)$ | Real scalar, i.i.d. across vocabulary items |
| $T_g$ | Relaxation temperature | Controls softness of $\tilde{\mathbf{y}}_t$ and the bias–variance trade-off | Positive real; engineering sweet band `0.5–1.0` |
| $\tilde{\mathbf{y}}_t,\; \hat{\mathbf{y}}_t^{\mathrm{ST}}$ | Soft / ST vectors | Soft probability vector and straight-through vector (hard one-hot forward, $\tilde{\mathbf{y}}_t$ backward) | Prob vector (sum `1`) and one-hot vertex |
| $\operatorname{sg}(\cdot)$ | Operator | Stop-gradient operator yielding $\tilde{\mathbf{y}}_t - \tilde{\mathbf{y}}_t = \mathbf{0}$ forward and retaining $\nabla\tilde{\mathbf{y}}_t$ backward | Identity forward, zero derivative backward |

Feeding differentiable embedding lookups $\tilde{\mathbf{e}}_t = (\hat{\mathbf{y}}_t^{\mathrm{ST}})^\top \mathbf{E}_{\mathrm{MTR}}$ into the frozen MTR alongside a reference KL anchor—and applying the temperature-scaled Softmax Jacobian $\frac{\partial \tilde{y}_{t,v}}{\partial z_{t,k}} = \frac{1}{T_g}\tilde{y}_{t,k}(\mathbb{I}[v=k] - \tilde{y}_{t,v})$—gives the analytical logit gradient:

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
\tag{13-11}
$$

| Symbol | Role | Plain-English Meaning | Dimensions, Units & Range |
|---|---|---|---|
| $\tilde{\mathbf{e}}_{1:T},\; \mathbf{E}_{\mathrm{MTR}}$ | Lookup embeddings | Differentiable MTR input sequence and frozen embedding table | Real matrices $\mathbb{R}^{T\times D}$ and $\mathbb{R}^{V\times D}$ |
| $w_k,\; \mathcal{L}_k$ | Multi-task terms | Weights and perceptual losses for ASR, SER, SQA, and speaker heads | Non-negative scalars |
| $U,\; Y,\; \mathrm{attr}$ | I/O & targets | Discrete speech token sequence, input text, and target emotion/speaker tags | Discrete sequences & attribute labels |
| $\beta_{\mathrm{KL}},\; \pi_{\mathrm{ref}}$ | Anchor | KL penalty weight and frozen reference TTS policy | $\beta_{\mathrm{KL}} \ge 0$ |
| $\bar{g}_t = \sum_v \tilde{y}_{t,v}\frac{\partial\mathcal{L}_{\mathrm{MTR}}}{\partial\tilde{y}_{t,v}}$ | Centering baseline | Soft-weighted average upstream gradient across vocabulary | Real scalar (guarantees $\sum_k \frac{\partial\mathcal{L}_{\mathrm{MTR}}}{\partial z_{t,k}} \equiv 0$) |

**Centering intuition**: subtracting the soft-weighted average $\bar{g}_t$ inside the parentheses means any token whose loss derivative beats the vocabulary average gets a negative gradient (pushed up under descent), while worse-than-average tokens get pushed down, with all token gradients summing strictly to `0`.

> **30-Second Plug-In Check**: The 2-token toy ($V=2, T_g=1.0$, soft mean $\bar{g} = 0.7311\times 0.2 + 0.2689\times 1.0 = \mathbf{0.4152}$) is tabulated below. In `E13-04`'s 6-token check (350 draws, REINFORCE baseline `0.51733`), $T_g=0.8$ soft-branch error is **`1.03e-10`**, and sweet spot $T_g=1.0$ cuts Soft/ST variance **`5.11×` / `1.31×`** with cosine **`0.9707`**:

| Vocab Token $k$ ($T_g=1.0, \bar{g}=0.4152$) | Logit $z_k$ + Noise $g_k$ | Soft $\tilde{y}_k$ / Hard Pick | MTR Upstream Grad | Final $\partial\mathcal{L}/\partial z_k$ |
|---|---:|---:|---:|---:|
| **Token 1 (better phoneme)** | `0.8 + 0.4 = 1.2` | `0.7311` / **`1`** | `0.2` (below mean) | **`-0.1573`** (boosts $z_1$) |
| Token 2 (worse phoneme) | `0.2 + 0.0 = 0.2` | `0.2689` / `0` | `1.0` (above mean) | **`+0.1573`** (suppresses $z_2$) |

<details data-pdf-mode="open-compact"><summary>Derivation Proof: Gumbel-Max CDF Integral and Cold vs. Hot Bias-Variance Limits</summary>

For $u \sim \mathcal{U}(0,1)$, the transform $g = -\ln(-\ln u)$ has cumulative distribution function $F(g)=\Pr(u \le e^{-e^{-g}})=\exp(-e^{-g})$. Integrating the event $z_k + g_k > \max_{v\ne k}(z_v + g_v)$ via $\int_{-\infty}^{\infty} e^{-(x-z_k)}\exp(-\sum_v e^{-(x-z_v)})\,dx$ with substitution $s = e^{-x}\sum_v e^{z_v}$ recovers exact sampling probability $\operatorname{softmax}(\mathbf{z})_k$.

Temperature $T_g$ governs the classic bias–variance scissors (see [Appendix C §23.1](23_appendix-advanced-math.md#sec-23-1) and Shekhovtsov, `arXiv:2110.03549v2`, Proposition 5). In the **cold limit $T_g\to 0^+$**, most samples approach one-hot vertices with vanishing Jacobian, yet whenever two perturbed scores fall within an $O(T_g)$ gap (probability $O(T_g)$), the squared gradient reaches $O(1/T_g^2)$, producing net $O(1/T_g)$ variance divergence. In the **hot limit $T_g\to\infty$**, $\tilde{\mathbf{y}}_t$ flattens toward uniform so Jacobians and gradient magnitudes shrink, monotonically inflating bias.

</details>

| Gumbel Temp $T_g$ (`E13-04`) | Soft Var (vs. REINFORCE) | ST Var (vs. REINFORCE) | ST Gradient $L_2$ Bias | Cosine vs. True Gradient |
|---:|---:|---:|---:|---:|
| `0.1` (too cold, variance spike) | `5.70041` (`0.09×`) | `12.08028` (`0.04×`) | `0.17856` | `0.9805` |
| `0.3` | `1.20492` (`0.43×`) | `2.95751` (`0.17×`) | `0.10326` | `0.9821` |
| `0.5` | `0.49626` (`1.04×`) | `1.36836` (`0.38×`) | `0.12416` | `0.9794` |
| **`1.0` (sweet spot)** | **`0.10128` (`5.11×`)** | **`0.39613` (`1.31×`)** | **`0.24030`** | **`0.9707`** |
| `2.0` | `0.01171` (`44.20×`) | `0.08699` (`5.95×`) | `0.37528` | `0.9558` |
| `4.0` (too hot, high bias) | `0.00089` (`583.95×`) | `0.01654` (`31.28×`) | `0.46020` | `0.9422` |

Empirically, Table 2 of `arXiv:2507.05911` reports that on `CosyVoice 2.0-SFT`, DiffRO lowers English `seed-tts-eval` WER from `4.26%` (`3.28%` with `+DPO`) down to **`2.57%`** with `+DiffRO-ASR`, and reaches `zh 0.78% / en 1.89%` on the base model while eliminating the waveform vocoder and external ASR scoring bottleneck.

> **Failure Boundary**: When $T_g$ drops too low (such as `0.1`), ST variance can exceed the REINFORCE baseline by more than `23×`; moreover, because the frozen MTR sees only discrete tokens, if token rewards climb on unseen speakers or languages while blind listening drops, audit the flow-matching decoder and vocoder for waveform reconstruction distortion.

![Figure 57: DiffRO temperature trade-off (forward discreteness vs. backward straight-through variance) and comparison of three audio-native discrete straight-through and flow-matching/diffusion RL routes](../figures_en/fig57_ch11_diffro_gumbel_temp.png)

**Three-Step Guide to Reading Figure 57**:

1. **Read the scissors curves and baseline in panel `(a)`**: Solid green plots backward ST variance, dashed blue plots Soft variance, dashed red marks the REINFORCE baseline (`0.517`), and the right-axis brown dash-dot line tracks forward soft discreteness `1 - H/lnK` (falling monotonically to `0.03` as $T_g$ increases). Cold `T_g = 0.1` stays closest to one-hot forward but drives ST variance `23×` above REINFORCE, whereas hot `T_g = 4.0` suppresses variance at the cost of heavy forward relaxation distortion.
2. **Lock onto the `T_g = 1.0` operating sweet spot**: Inside the pale-green `T_g ∈ [0.5, 1.0]` band and at `T_g = 1.0`, both ST and Soft sit below the red REINFORCE line with variance reduction factors `1.31×` and `5.11×` and direction cosine `0.971`; run `E13-04` for exact reproduction and use [Lab 5](../assets/readme/lab/lab05_grpo_diffro_alignment.html?lang=en) to explore temperature trends live.
3. **Compare the three audio-native routes in panel `(b)`**: Three stacked cards contrast **`DiffRO`** (CosyVoice 3 discrete token straight-through—skips the vocoder but stays tied to a discrete codebook), **`FlowTTS-GRPO`** (Interspeech 2026—rewrites the deterministic Flow ODE as an equivalent SDE for group advantages, directly accepting non-differentiable WER / `SIM-o` at higher multi-step cost and high-frequency noise sensitivity), and **`DiffusionNFT`** (ICLR 2026 Oral—fine-tunes the forward noising velocity field $v_\theta$ directly via positive/negative rewards without reverse ODE unrolling, preserving high frequencies and few-step distillation while relying on calibrated reward ranking).

<a name="sec-13-2-4"></a>

### 13.2.4 Policy-Gate Upgrades (DAPO / Dr. GRPO / SAPO / CISPO) & Audio-Native Flow-Matching RL

Across 2025–2026, online audio RL advanced along two complementary tracks: surgical single-knob upgrades to vanilla GRPO Eq. `(13-5)` (also powering discrete autoregressive synthesis such as **GRPO for LLM-TTS**), and two **audio-native reinforcement learning routes** for continuous flow-matching and diffusion TTS (**`FlowTTS-GRPO`** and **`DiffusionNFT`**).

**1. Four GRPO-Family Surgical Upgrades (`DAPO` / `Dr. GRPO` / `SAPO` / `CISPO`)**

The table below pinpoints the exact algebraic change each algorithm makes to GRPO Eq. `(13-5)` (note that SAPO's soft-gate temperature is written $\tau_{\mathrm{sapo}}$, strictly distinct from continuous flow time $\tau \in [0, 1]$):

| Algorithm & Source | Exact Modification Relative to GRPO Eq. `(13-5)` | Audio RL Pathology Cured | Engineering Takeaways |
|---|---|---|---|
| **DAPO** (`2503.14476`) | Asymmetric clip $[1-\varepsilon_l, 1+\varepsilon_h]$ (`0.20 / 0.28`) + set $\beta_{\mathrm{KL}}=0$ + drop $\sigma_R=0$ groups + global token aggregation | Exploration entropy collapse, all-tie idling, long-error penalty dilution | Raising the upper clip boosts exploration; open spoken Talkers still need prosody guardrails |
| **Dr. GRPO** (`2503.20783`) | Replace $1/\lvert y_j \rvert$ with fixed $1/L_{\max}$; drop denominator $\sigma_R$ to centered $A_j = r_j - \mu_R$ | Verbose wrong answers diluting negative penalties; near-tie noise spikes | Removes length bias and overshoot from tiny WER jitters |
| **SAPO** (`2511.20347`) | Replace hard $\operatorname{clip}(\cdot)$ with smooth temperature soft gate $g_{\tau_{\mathrm{sapo}}}(\rho_{j,t})$ | Sparse-MoE ratio jitter hitting hard-clip zero-gradient dead zones | Decays outlier ratio weights smoothly instead of zeroing abruptly |
| **CISPO** (`2506.13585`) | Set $\beta_{\mathrm{KL}}=0$; use $\operatorname{sg}(\operatorname{clip}(\rho_{j,t}, 1-\varepsilon_l, 1+\varepsilon_h)) \cdot \hat{A}_j \ln\pi_\theta$ | Hard-clip constant branches severing gradients on corrective tokens | Caps the detached IS weight while keeping $\nabla_\theta \ln\pi_\theta$ active |

Both `DAPO` (§2.3, Eq. `8`) and `CISPO` (§3.1, Eq. `4`) explicitly set $\beta_{\mathrm{KL}} = 0$ in long-CoT RLVR, freeing reasoning exploration from reference anchoring and saving a reference forward pass. In open-ended speech synthesis (such as **GRPO for LLM-TTS**), however, omitting independent prosody and acoustic quality guardrails still requires a gentle $\beta_{\mathrm{KL}} > 0$ (see `E13-02`) to prevent robotic drawling and timbre drift.

**Plain-English Note on SAPO & CISPO**: SAPO replaces hard clipping with the smooth gate $g_{\tau_{\mathrm{sapo}}}(\rho) = \frac{4}{\tau_{\mathrm{sapo}}}\sigma\bigl(\tau_{\mathrm{sapo}}(\rho - 1)\bigr)$, whose derivative weight $\psi_{\mathrm{SAPO}}(\rho) = 4\sigma\bigl(\tau_{\mathrm{sapo}}(\rho - 1)\bigr)\bigl(1 - \sigma(\tau_{\mathrm{sapo}}(\rho - 1))\bigr)$ peaks at `1.0` around $\rho = 1$ and tapers smoothly without ever hitting zero. CISPO wraps the clipped ratio in stop-gradient $\operatorname{sg}(\operatorname{clip}(\rho))$—a safety valve that caps outlier multipliers while keeping $\nabla_\theta \ln\pi_\theta$ alive on critical corrective tokens.

![Figure 158: GRPO, DAPO, SAPO, and CISPO gradient gating curves and Dr. GRPO removal of long-error penalty dilution](../figures_en/fig158_ch10_rl_gate_dapo_sapo_cispo.png)

**Three-Step Guide to Reading Figure 158**:

1. **Watch the divergence at $\rho = 1.3$ in panel `(a)`**: Vanilla GRPO drops abruptly to zero here, DAPO extends the upper bound to `1.28`, SAPO's soft gate still retains a smooth `0.422` weight at $\rho=1.5$, and CISPO caps the weight at `1.28` while keeping $\nabla\ln\pi_\theta$ active.
2. **Inspect wrong-answer length effects in panel `(b)`**: As a wrong answer stretches from `40` to `400` tokens, GRPO's per-sequence length division dilutes per-token negative penalties `10×`, whereas Dr. GRPO's fixed $1/L_{\max}$ ($L_{\max}=200$) shuts down length-gaming completely.
3. **Match the gate to the workload**: Sparse-MoE long-horizon reasoning favors `GSPO + SAPO/CISPO`, while discrete `GRPO for LLM-TTS` prioritizes blocking drawling and length bias with `Dr. GRPO` plus multi-axis rewards.

**2. Two Audio-Native Continuous Flow-Matching & Diffusion RL Routes: `FlowTTS-GRPO` and `DiffusionNFT`**

[Chapter 5 §5.2](05_tts-speech-generation.md#sec-5-2)'s OT-CFM speech synthesis follows a deterministic ordinary differential equation (ODE): given initial noise, the denoising path is unique, collapsing the conditional transition into a zero-width Dirac spike without finite step log-likelihoods. By 2026, continuous flow-matching TTS has converged on two **audio-native routes** interfacing directly with Chapter 5 §5.5 and `E05-18`'s four-dimensional reward contract (see §13.3.4 Figure 13-SVG-2 for the unified route geometry and sharded VRAM grid).

> **Explicit Time-Axis Convention**: Both routes below adopt the reverse denoising clock **$\tau = 1 \to 0$** ($\tau = 1$ is pure Gaussian noise; $\tau = 0$ is clean speech, with interpolation $\mathbf{x}_\tau = (1-\tau)\mathbf{x}_0 + \tau\boldsymbol{\epsilon}$).

**Block (A): `FlowTTS-GRPO` Reverse-SDE Exploration (`arXiv:2606.23190`, Interspeech 2026)**. Rewrites the deterministic flow ODE into a marginally equivalent reverse SDE by injecting Gaussian exploration noise $\sigma_\tau d\bar{\mathbf{w}}_\tau$ at each step, exposing explicit transition mean $\boldsymbol{\mu}_\theta$ and closed-form Gaussian log-likelihoods for black-box WER and `SIM-o` group advantages:

$$
\begin{aligned}
d\mathbf{x}_\tau &= \left[\mathbf{v}_\theta(\mathbf{x}_\tau, \tau) - \frac{\sigma_\tau^2}{2}\,\nabla_{\mathbf{x}_\tau}\ln p_\tau(\mathbf{x}_\tau)\right]d\tau + \sigma_\tau\, d\bar{\mathbf{w}}_\tau, \\
\boldsymbol{\mu}_\theta(\mathbf{x}_\tau, \tau) &= \mathbf{x}_\tau - \left[\mathbf{v}_\theta(\mathbf{x}_\tau, \tau) + \frac{\sigma_\tau^2}{2\tau}\bigl(\mathbf{x}_\tau + (1-\tau)\mathbf{v}_\theta(\mathbf{x}_\tau, \tau)\bigr)\right]\Delta\tau, \\
\ln \pi_\theta(\mathbf{x}_{\tau-\Delta\tau} \mid \mathbf{x}_\tau)
&= -\frac{\|\mathbf{x}_{\tau-\Delta\tau} - \boldsymbol{\mu}_\theta(\mathbf{x}_\tau, \tau)\|_2^2}{2\sigma_\tau^2 \Delta\tau} + \mathrm{const}
\end{aligned}
\tag{13-11a}
$$

| Symbol | Role | Plain-English Meaning | Dimensions, Units & Range |
|---|---|---|---|
| $\tau,\; \Delta\tau$ | Flow time & step | Reverse denoising axis ($\tau=1$ noise to $\tau=0$ speech) and step size | $\tau \in (0, 1)$; $\Delta\tau > 0$ |
| $\mathbf{x}_\tau,\; \mathbf{v}_\theta$ | State & velocity | Noisy speech state at $\tau$ and policy velocity predictor | Mel/latent shape $\mathbb{R}^{D\times L}$ |
| $\nabla_{\mathbf{x}_\tau}\ln p_\tau$ | Marginal score | Log-density gradient toward clean speech manifold (Tweedie form in drawer) | Same shape as $\mathbf{x}_\tau$ |
| $\sigma_\tau,\; d\bar{\mathbf{w}}_\tau,\; \boldsymbol{\mu}_\theta$ | Diffusion & mean | Exploration noise scale, reverse Wiener increment, and step Gaussian mean | $\sigma_\tau > 0$; step variance $\sigma_\tau^2\Delta\tau$ |

> **30-Second Hand-Math Table (`FlowTTS-GRPO` 1D Step Ratio)**: Set $\tau=0.5, \Delta\tau=0.1, \sigma_\tau=0.2, x_\tau=1.0$, sampled state $x_{\tau-\Delta\tau}=0.88$, score factor $\sigma_\tau^2/(2\tau)=0.04$, and step variance $\sigma_\tau^2\Delta\tau=0.0040$. Plugging directly into $\boldsymbol{\mu}_\theta$ above gives $\ln\rho = -[(0.88-0.9042)^2-(0.88-0.9144)^2]/(2\times 0.0040) = \mathbf{+0.0747}$ and $\rho = e^{0.0747} = \mathbf{1.0776}$:

| Policy Snapshot | Velocity $v$ | Step Mean $\mu = 1 - [v + 0.04(1 + 0.5v)]\times 0.1$ | Sq. Dist to `0.88` | Step GRPO Ratio $\rho$ |
|---|---:|---:|---:|---:|
| Old policy $\mathbf{v}_{\mathrm{old}}$ | `0.8` | **`0.9144`** | `0.001183` | Baseline `1.0000` |
| New policy $\mathbf{v}_\theta$ | `0.9` | **`0.9042`** (closer to `0.88`) | `0.000586` | **`1.0776`** (prob raised) |

**Block (B): `DiffusionNFT` Forward Pull–Push Fine-Tuning (`arXiv:2509.16117`, ICLR 2026 Oral)**. Skips reverse-SDE noise altogether and stays on the **forward flow-matching velocity loss**, weighting positive ($\mathbf{v}_\theta^+$) and negative ($\mathbf{v}_\theta^-$) implicit fields by normalized reward $r_j \in [0, 1]$ (preserving crisp fricatives and few-step distillation compatibility):

$$
\begin{aligned}
\mathcal{L}_{\mathrm{NFT}}(\theta)
&= \mathbb{E}_{\tau,\, \mathbf{x}_0,\, \boldsymbol{\epsilon}}\!\left[
r_j\,\|\mathbf{v}_\theta^{+}(\mathbf{x}_\tau, \tau) - \mathbf{u}_\tau\|_2^2
+ (1 - r_j)\,\|\mathbf{v}_\theta^{-}(\mathbf{x}_\tau, \tau) - \mathbf{u}_\tau\|_2^2
\right], \\
\mathbf{v}_\theta^{\pm}(\mathbf{x}_\tau, \tau)
&= (1 \mp \beta_{\mathrm{nft}})\,\mathbf{v}_{\mathrm{old}}(\mathbf{x}_\tau, \tau) \pm \beta_{\mathrm{nft}}\,\mathbf{v}_\theta(\mathbf{x}_\tau, \tau)
\end{aligned}
\tag{13-11b}
$$

| Symbol | Role | Plain-English Meaning | Dimensions, Units & Range |
|---|---|---|---|
| $\mathbf{x}_0,\; \boldsymbol{\epsilon},\; \mathbf{u}_\tau$ | Flow target | Clean speech features, standard Gaussian noise, and straight target $\boldsymbol{\epsilon} - \mathbf{x}_0$ | Same shape as $\mathbf{x}_\tau$ |
| $\mathbf{v}_\theta,\; \mathbf{v}_{\mathrm{old}},\; \mathbf{v}_\theta^{\pm}$ | Pull–push fields | Current/old velocity predictors and $\pm\beta_{\mathrm{nft}}$ positive/negative implicit fields | Same shape as $\mathbf{x}_\tau$ |
| $r_j,\; \beta_{\mathrm{nft}}$ | Reward & step | Normalized composite audio reward and implicit mix step size | $r_j \in [0, 1]$; $\beta_{\mathrm{nft}} > 0$ |

**Negative-sign push intuition**: on a positive sample ($r_j=1$), $\mathbf{v}_\theta^+ = (1-\beta)\mathbf{v}_{\mathrm{old}} + \beta\mathbf{v}_\theta$ carries a plus sign, so minimizing squared distance to $\mathbf{u}_\tau$ **pulls** $\mathbf{v}_\theta$ toward the good target. On a negative sample ($r_j=0$), $\mathbf{v}_\theta^- = (1+\beta)\mathbf{v}_{\mathrm{old}} - \beta\mathbf{v}_\theta$ carries a minus sign, forcing $\mathbf{v}_\theta$ to **push away** from the low-reward velocity with zero SDE noise ($u_\tau=1.0, v_{\mathrm{old}}=0.8, \beta_{\mathrm{nft}}=0.5$):

| Sample Type & Reward $r_j$ | Implicit Velocity Formula | Value & Error at $v_\theta = 1.0$ | Update Direction on $v_\theta$ |
|---|---|---:|---|
| **Positive sample ($r_j = 1.0$)** | $v^+ = 0.5\,v_{\mathrm{old}} + 0.5\,v_\theta$ | `0.90` (sq. err `0.04 → 0.01`) | **Pulls toward** target `1.0` |
| **Negative sample ($r_j = 0.0$)** | $v^- = 1.5\,v_{\mathrm{old}} - 0.5\,v_\theta$ | Lower loss pushes $v_\theta$ off `1.0` | **Pushes away** via minus sign |

<details data-pdf-mode="open-compact"><summary>Derivation Proof: Reverse SDE Score, Singular Boundaries & Vision Contrast (Flow-GRPO / DMOSpeech 2)</summary>

**1. Reverse SDE transition mean**: Under reverse flow time ($\tau=1$ noise to $\tau=0$ data) with interpolation $\mathbf{x}_\tau = (1-\tau)\mathbf{x}_0 + \tau\boldsymbol{\epsilon}$, using $\mathbf{v}_\theta \approx \mathbb{E}[\boldsymbol{\epsilon}-\mathbf{x}_0 \mid \mathbf{x}_\tau]$ to eliminate $\mathbf{x}_0$ yields $\mathbb{E}[\boldsymbol{\epsilon}\mid\mathbf{x}_\tau] = \mathbf{x}_\tau + (1-\tau)\mathbf{v}_\theta$. Applying Tweedie's identity to $\mathbf{x}_\tau \mid \mathbf{x}_0 \sim \mathcal{N}((1-\tau)\mathbf{x}_0, \tau^2\mathbf{I})$ gives the score $\nabla_{\mathbf{x}_\tau}\ln p_\tau = -[\mathbf{x}_\tau + (1-\tau)\mathbf{v}_\theta]/\tau$ for $0 < \tau < 1$.

Substituting into the reverse SDE and stepping backward by $d\tau=-\Delta\tau$ via Euler–Maruyama gives explicit mean $\boldsymbol{\mu}_\theta(\mathbf{x}_\tau, \tau) = \mathbf{x}_\tau - \bigl[\mathbf{v}_\theta + \frac{\sigma_\tau^2}{2\tau}(\mathbf{x}_\tau + (1-\tau)\mathbf{v}_\theta)\bigr]\Delta\tau$. **Dual singularities**: as $\tau\to 0^+$, $1/\tau$ diverges; as $\sigma_\tau\to 0^+$, the denominator $2\sigma_\tau^2\Delta\tau\to 0$ blows up ratios. Practical schedules set $\sigma_\tau = a\sqrt{\tau/(1-\tau)}$ and skip the terminal $\tau\to 0$ step.

- **Cross-modal vision reference note**: This ODE-to-SDE policy-gradient bridge originated in text-to-image and video synthesis with **Flow-GRPO** (`arXiv:2505.05470`) and **DanceGRPO** (`arXiv:2505.07818`). Both are cross-modal vision pioneers rather than speech-native algorithms; adapting them to audio requires `FlowTTS-GRPO` noise tuning and acoustic guardrails, or switching to `DiffusionNFT` in the forward velocity field.
- **Gaussian flow parameters & few-step distillation**: **F5R-TTS** (`arXiv:2504.02407`) predicts Gaussian flow-target parameters directly for `1 - WER` and speaker GRPO; **DMOSpeech / DMOSpeech 2** (`arXiv:2410.11097` / `2507.14988`) combine distribution matching distillation (DMD2) with CTC and speaker verification and optimize the duration predictor with GRPO (standard student uses 4 steps; teacher-guided runs 6–14 teacher steps plus 2–3 student steps).

</details>

> **Failure Boundary**: `FlowTTS-GRPO` consumes arbitrary black-box external judges directly, yet overly large SDE noise degrades high-frequency consonant texture and adds multi-step rollout overhead; `DiffusionNFT` preserves high frequencies and works natively with few-step distillation, yet is more sensitive to reward ranking noise. Both routes must enforce [Chapter 5 §5.5](05_tts-speech-generation.md#sec-5-5)'s four-axis worst-metric guardrail against robotic drawling.

<a name="sec-13-2-5"></a>

### 13.2.5 Audio RL Algorithm Selection Comparison & Chapter Scope Boundary Notice

| Algorithm Family & Exemplars | Data & Reference Requirements | Core Strength | Typical Audio Failure Boundary | Best-Fit Audio Workloads |
|---|---|---|---|---|
| **DPO / SimPO / KTO** (Chapter 12 §12.3) | Offline pairs or unpaired logs (SimPO drops $\pi_{\mathrm{ref}}$) | Simplest setup, predictable VRAM, zero online rollout cost | Static dataset ceiling; DPO sensitive to duration bias | Talker stability, emotion ranking & production thumbs-down fixes |
| **GRPO / GRPO for LLM-TTS** (R1-AQA / Audio-R1 / Hibiki-Zero) | Online $G$ rollouts + verifier + $\pi_{\mathrm{ref}}$ | Eliminates Critic VRAM; connects directly to WER / `SIM-o` / `tIoU` | All-tie collapse, length bias, MoE routing jitter | Dense acoustic QA, discrete LLM-TTS, alignment-free translation |
| **DAPO / Dr. GRPO / SAPO / CISPO** | Online $G$ rollouts + dynamic filter or soft gate | Eliminates tie idling, length bias & hard-clip dead zones | Requires tuning clip-high or dynamic batch throughput | Long-CoT acoustic reasoning & spoken tool calling |
| **GSPO** (`2507.18071`) | Online $G$ rollouts + sequence geometric-mean ratio | Sequence averaging flattens isolated MoE routing spikes | Needs narrow clip window calibrated to length & step size | Sparse-MoE omni post-training (e.g., `30B-A3B`) |
| **FlowTTS-GRPO / DiffusionNFT / DMOSpeech 2** | Continuous flow ODE→SDE or forward negative-aware FT | Audio-native velocity-field alignment; balances fidelity & few-step speed | Heavy SDE noise blurs highs; NFT sensitive to noisy ranking | OT-CFM / Rectified Flow speech and SFX synthesis |
| **DiffRO** (`2507.05911`) | Frozen token-level MTR + Gumbel-ST | Skips vocoder decoding during training; cuts gradient variance | Cold $T_g$ variance blowup; frozen MTR can miss waveform artifacts | Multi-task alignment for discrete-token TTS |
| **DuplexPO / MGRD / AudioRubrics** (§13.3) | Critical-window mask / grounding / dynamic Rubric RM | Decouples timing; breaks text shortcuts & "answering-machine" trap | Depends on accurate window bounds & calibrated acoustic judges | Full-duplex barge-in, complex acoustic reasoning & natural chat |

> **Chapter Scope Boundary Notice**: Masked discrete diffusion audio models—such as **DIFFA-2** (`arXiv:2601.23161`), which uses **VRPO** originated by **LLaDA 1.5** (`arXiv:2505.19223`)—lack exact autoregressive per-token likelihoods; their absorbing-state continuous-time ELBO and antithetic variance reduction derivations reside in [Chapter 17 §17.3](17_continuous-and-diffusion-audio-lm.md#sec-17-3) and [Appendix C §23.2](23_appendix-advanced-math.md#sec-23-2).

---

<a name="sec-13-3"></a>

## 13.3 `[★★ Advanced]` Full-Duplex Alignment, Acoustic Grounding, Post-RLVR RLHF & Distributed VRAM Ledger

> **Dual-Track Note**: **§13.3.1–§13.3.3** focus on full-duplex timing decoupling, acoustic-grounded distillation, and 2026 post-RLVR generative audio RLHF—keeping core findings and dual-figure guides in the main body while folding detailed derivations into on-demand drawers. **§13.3.4 on the distributed VRAM ledger, DeepSpeed ZeRO-2/3 audio-head boundaries, and the online RL framework matrix is core engineering material** recommended for all readers. Full multi-GPU launch scripts live in [HB-03](../codes/chapters/ch00/research_en/03_training_sft_and_rl_recipes.md) and [HB-07 Workshop 2](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md).

<a name="sec-13-3-1"></a>

### 13.3.1 DuplexPO Dynamic Critical-Window Decoupling & Full-Duplex Timing Alignment

Full-duplex reinforcement learning confronts an **Intelligence–Dynamics Trade-Off**: backpropagating barge-in and interruption rewards indiscriminately across every token in a conversation pulls semantic content positions off course. Following **WavReward** (`2505.09558`), **ORISE** (COLM 2025), **Dual-Axis GRM** (`2604.14920`), and **Multi-Faceted Interactivity Alignment** (`2606.11167`), **DuplexPO** (Li et al., `arXiv:2607.07148`) encodes [Chapter 9](09_full-duplex-dialogue.md)'s five-state full-duplex physical quantities—onset frame error $|e|$, barge-in stop-tail frames $n_{\mathrm{tail}}$, backchannel compliance `bc`, and chatter regularization $c$—into a factorized reward **FCDR**, and accumulates policy gradients strictly inside **Dynamics-Critical Windows $W_i$** carved around turn handoffs, backchannels, and user interruptions while anchoring outside tokens via global KL.

Empirically, DuplexPO achieves **`98.7%`** yield on Fisher full turns and **`100%`** on backchannels, hits **`100%`** yield on Full-Duplex-Bench v3, and simultaneously improves QA accuracy on OpenBookQA (`72.2% → 73.7%`) and MMSU (`54.9% → 56.2%`). In `E13-05`'s 50-step teaching simulation, naive global RL lifts yield from `76.0%` to `97.09%` while dragging semantic reasoning down to `69.08%`, whereas DuplexPO attains **`99.38%`** yield with **`78.12%`** reasoning retention (saving **`+9.04`** percentage points) and exact **`0.0`** surrogate gradient leakage across all 28 outside semantic positions.

![Figure 58: Teaching simulation of full-duplex yield rate vs. reasoning retention and critical-window mask](../figures_en/fig58_ch11_duplexpo_fcdr_pareto.png)

**Three-Step Guide to Reading Figure 58**:

1. **Observe Pareto separation in panel `(a)`**: Starting at `76.0%` yield, global updates drift to `97.1% / 69.1%`, whereas critical-window decoupling reaches `99.4% / 78.1%` (the illustrative figure starts reasoning at `78.4%` and `E13-05` at `78.5%`; real OpenBookQA and MMSU benchmark figures are reported above).
2. **Inspect the 12.5 Hz frame mask in panel `(b)`**: A 4.8-second dialogue splits into 60 frames; global RL enables gradients across all 60 frames, whereas windowed mode activates only 8 frames (`640 ms`) around the `2.56 s` interruption.
3. **Separate direct derivatives from shared-weight effects**: Outside-window surrogate derivatives with respect to local log-probabilities are strictly zero, yet shared-weight updates and global KL can still affect other positions indirectly, so matched QA evaluation remains mandatory.

<details data-pdf-mode="open-compact"><summary>Advanced Derivation: DuplexPO Factorized Reward FCDR and Dynamics-Critical Window Policy Objective (Eqs. 13-12 and 13-13)</summary>

Inside critical window $W_i$, the Factorized Conversational Dynamics Reward (FCDR) uses event gates $(m_{\mathrm{on}}^{(i)}, m_{\mathrm{bc}}^{(i)}, m_{\mathrm{off}}^{(i)}) \in \{0, 1\}^3$ to decouple normal turn onset `(1,0,0)`, non-intrusive backchannels `(0,1,0)`, and user barge-ins `(0,0,1)` or `(1,0,1)` orthogonally. Because the paper does not disclose exact weight quadruples or kernel bandwidths, the worked examples below use illustrative parameters matching the published structure:

$$
R_{\mathrm{FCD}}^{(i,k)}
= \lambda_{\mathrm{on}}\, m_{\mathrm{on}}^{(i)}\, R_{\mathrm{on}}^{(i,k)}
+ \lambda_{\mathrm{bc}}\, m_{\mathrm{bc}}^{(i)}\, R_{\mathrm{bc}}^{(i,k)}
+ \lambda_{\mathrm{off}}\, m_{\mathrm{off}}^{(i)}\, R_{\mathrm{off}}^{(i,k)}
+ \lambda_{\mathrm{reg}}\, R_{\mathrm{reg}}^{(i,k)},
\qquad
R_{\mathrm{on}} = e^{-0.35|e|},\;\;
R_{\mathrm{off}} = -n_{\mathrm{tail}},\;\;
R_{\mathrm{reg}} = -c
\tag{13-12}
$$

> **Symbol Gloss**: $(m_{\mathrm{on}}^{(i)}, m_{\mathrm{bc}}^{(i)}, m_{\mathrm{off}}^{(i)}) \in \{0, 1\}^3$ are onset, backchannel, and interruption event gates in window $i$; $(\lambda_{\mathrm{on}}, \lambda_{\mathrm{bc}}, \lambda_{\mathrm{off}}, \lambda_{\mathrm{reg}})$ are non-negative weights; $|e|$ is onset frame error relative to the ideal entry point; $n_{\mathrm{tail}}$ counts unmuted tail frames after user barge-in; $c$ counts spurious chatter bursts; $R_{\mathrm{bc}}^{(i,k)}$ scores backchannel compliance (multiplied by zero when $m_{\mathrm{bc}}^{(i)}=0$); $\mu_i, \sigma_i$ are the mean and population std (`ddof=0`) of FCDR over $G$ rollouts in $W_i$.

Advantages are standardized within the window and clipped to $[-5, 5]$ to contain outlier tails, and surrogate updates sum strictly over $t \in W_i$. Outer division by full reply length $|y_{i,k}|$ scales per-window steps by $|W_i|/|y_{i,k}|$, while global KL anchors outside positions—for example supplying a restoring $0.16\ln 4$ logit gradient at a binary prediction $p=0.8, q=0.5$:

$$
\begin{aligned}
&A_{i,k} = \operatorname{clip}\!\left(\frac{R_{\mathrm{FCD}}^{(i,k)} - \mu_i}{\sigma_i + \delta_r},\; -5,\; 5\right), \\
&\mathcal{J}_{\mathrm{DuplexPO}}(\theta) = \mathbb{E}_{W_i}\!\Biggl[
\frac{1}{G}\sum_{k=1}^{G}\frac{1}{|y_{i,k}|}\sum_{t \in W_i}
\min\!\Bigl(\rho_{i,k,t}(\theta) A_{i,k}, \\
&\qquad\qquad \operatorname{clip}\!\left(\rho_{i,k,t}(\theta), 1-\varepsilon_{\mathrm{clip}}, 1+\varepsilon_{\mathrm{clip}}\right) A_{i,k}\Bigr)
- \beta_{\mathrm{KL}}\, D_{\mathrm{KL}}\!\left(\pi_\theta \,\|\, \pi_{\mathrm{ref}}\right)
\Biggr]
\end{aligned}
\tag{13-13}
$$

**Paper-and-Pencil 12-Token Example (Parameter Isolation 1)**: Take a 3-step window $W_i$, gates `(1,0,1)`, weights `(1.0, 0.8, 0.5, 0.25)`, decay `0.35`, onset errors $|e|=[0,2,4,7]$, stop tails $n_{\mathrm{tail}}=[0,1,3,6]$, and chatter $c=[0,0,1,2]$. Substituting into Eq. `(13-12)`, rollout 2 scores $1.0\cdot e^{-0.35\times 2} + 0.5\cdot(-1) + 0.25\cdot 0 = e^{-0.70}-0.5 = \mathbf{-0.0034}$; all four rollouts yield FCDR `[+1.0000, -0.0034, -1.5034, -3.4137]` and `ddof=0` advantages `[+1.1902, +0.5871, -0.3145, -1.4628]`, with exact `0.0` surrogate derivatives on all 9 outside tokens.

**Standalone `E13-05` 10-Token Example (Parameter Isolation 2)**: Take $T=10$, window `{2,3,4}`, $|e|=[0,1,3,6]$, $n_{\mathrm{tail}}=[0,1,4,8]$, and $c=[0,0,1,2]$, yielding FCDR `[1.0000, 0.2047, -1.9001, -4.3775]`, advantages `[+1.0881, +0.7066, -0.3031, -1.4916]`, and in-window gradient norm `0.085712`.

**Failure Boundary**: Shift $W_i$ forward and backward to verify it still spans the interruption onset frame; if the window misses the target event, zero outside gradients prove nothing about timing quality.

</details>

<a name="sec-13-3-2"></a>

### 13.3.2 MGRD Acoustic-Grounded Rejection Filtering & Iterative Distillation Loop

[Chapter 7 §7.4](07_audio-understanding-reasoning.md#sec-7-4) analyzed how long audio `<think>` traces degrade into audio-blind **Surrogate Text Thinking (STT)**. **Step-Audio-R1** (`arXiv:2511.15848`) closes that loophole through **Modality-Grounded Reasoning Distillation (MGRD)**. Faced with a sarcastic recording saying *"Great!"* over a scoff and falling pitch tail, a text-shortcut trace guessing "positive praise" from transcript words alone gets rejected even if it guesses the right option; only genuinely acoustic-anchored traces (ATT) citing the `0.8–1.4 s` pitch drop and scoff conflict enter self-distillation and earn top advantages.

In `E13-06`'s 8-trajectory benchmark (3 genuinely grounded correct traces, 2 low-grounding lucky text shortcuts, and 3 wrong traces; $\theta_g=0.65, \lambda_g=0.60, \lambda_{\mathrm{fmt}}=0.20$), naive accuracy-only GRPO retains all 5 correct traces (mean grounding only `0.5900`) and hands both shortcuts the full `+0.7746` positive advantage. MGRD rejects both shortcuts cleanly, lifting distilled mean grounding to **`0.8500`**, boosting grounded-trace advantage to **`+0.9884`**, cutting shortcut advantage to **`+0.3565`**, and admitting an exact closed-form weight window **`1.33 < λ_g < 2.50`**. The raw 8-trajectory scores and filtering verdicts appear below:

| Trajectory & Type (`E13-06`) | Acc $r_{\mathrm{acc}}$ / Fmt $r_{\mathrm{fmt}}$ | Grounding $r_{\mathrm{ground}}$ | Score $R_{\mathrm{MGRD}}$ | MGRD Adv $\hat{A}$ | Distillation Verdict |
|---|---:|---:|---:|---:|---|
| $y_1$ / $y_2$ / $y_3$ (grounded correct) | `1` / `1` | `0.92` / `0.85` / `0.78` | `1.752` / `1.710` / `1.668` | `+1.056` / `+0.988` / `+0.920` | **Kept in $\mathcal{D}_{\mathrm{ATT}}$** (mean `0.850`) |
| $y_4$ / $y_5$ (lucky text shortcuts) | `1` / `1` | **`0.22` / `0.18`** | `1.332` / `1.308` | **`+0.376` / `+0.337`** (cut) | **Rejected** (`< 0.65`) |
| $y_6$ / $y_7$ (wrong, valid format) | `0` / `1` | `0.60` / `0.30` | `0.560` / `0.380` | `-0.875` / `-1.167` | Rejected (wrong) |
| $y_8$ (wrong & bad format) | `0` / `0` | `0.15` | `0.090` | **`-1.637`** | Rejected (both fail) |

![Figure 124: Dual-axis gradient gating comparing DuplexPO frame-level window mask (m_t) and trajectory-level acoustic-judge gating (w_i) in an RLVR loop](../figures_en/fig124_concept_duplexpo_mgrd_windows.png)

**Three-Step Guide to Reading Figure 124**:

1. **Frame-level window mask $m_t$ in panel `(a)`**: When the user barges in and the system yields with `<sil>`, $m_t=1$ inside the critical window while $m_t=0$ blocks timing gradients across surrounding semantic tokens.
2. **Trajectory-level acoustic judge gate $w_i$ in panel `(b)`**: Group rollouts pass in parallel through the objective RLVR verifier and a counterfactual audio-stripping judge, pruning text shortcut $y_1$ ($w_1=0$) and zero-variance tie $y_4$ while passing grounded $y_2, y_3$ (for the sarcasm trace, see [Chapter 7 Figure 111](07_audio-understanding-reasoning.md#sec-7-4-2)).
3. **Combined update at bottom right**: Multiplying $w_i$ by $m_t$ governs which trajectories and frames contribute to the update sum; matched before/after QA checks remain essential to track shared-parameter shifts.

<details data-pdf-mode="open-compact"><summary>Advanced Derivation: MGRD Composite Acoustic-Grounding Reward, Rejection Threshold, and Exact Weight Window (Eq. 13-14, E13-06)</summary>

In each outer iteration $m=1,\dots,M$, MGRD cycles through cold-start SFT, rollout sampling with grounding rejection filtering, self-distillation on accepted corpus $\mathcal{D}_{\mathrm{ATT}}^{(m)}$, and composite-reward GRPO. The paper does not disclose exact $\lambda_g$ or $M$, and its ablations show that the `<think>...</think>` format reward $r_{\mathrm{fmt}}$ is essential to prevent reasoning-length collapse:

$$
\begin{aligned}
R_{\mathrm{MGRD}}(y_j \mid \mathbf{X}_a, y^*)
&= r_{\mathrm{acc}}(y_{\mathrm{ans}, j}, y^*)
 + \lambda_g\, r_{\mathrm{ground}}(y_{\mathrm{think}, j}, \mathbf{X}_a)
 + \lambda_{\mathrm{fmt}}\, r_{\mathrm{fmt}}(y_j), \\
\mathcal{D}_{\mathrm{ATT}}^{(m)}
&= \left\{(\mathbf{X}_a, \mathbf{X}_p, y_j) \;\middle|\; r_{\mathrm{acc}} = 1 \;\land\; r_{\mathrm{fmt}} = 1 \;\land\; r_{\mathrm{ground}}(y_{\mathrm{think}, j}, \mathbf{X}_a) \ge \theta_g \right\}
\end{aligned}
\tag{13-14}
$$

**Symbol Quick-Key**: $\mathbf{X}_a$ denotes the input audio features, $\mathbf{X}_p$ the text prompt, and $y^*$ the ground-truth answer; $r_{\mathrm{acc}}$, $r_{\mathrm{ground}}$, and $r_{\mathrm{fmt}}$ score answer accuracy, acoustic grounding, and format compliance with weights $\lambda_g$ and $\lambda_{\mathrm{fmt}}$; $\theta_g$ is the grounding admission threshold and $\mathcal{D}_{\mathrm{ATT}}^{(m)}$ is the accepted self-distillation subset at outer iteration $m$.

Two complementary checks score $r_{\mathrm{ground}}$ in practice: an acoustic evidence verifier checks timestamps, pitch cues, and sound events cited inside `<think>`, while a **counterfactual audio-masking test** blanks out $\mathbf{X}_a$ to leave text alone—if the reasoning chain still reaches the identical conclusion effortlessly, it is flagged as a text shortcut.

**Exact operating window for `E13-06`**: Across the 8 trajectories, group mean reward is $\mu_R = 0.80 + 0.50\lambda_g$, the two shortcuts average `1.20 + 0.20 λ_g`, and the high-grounding wrong trace ($r_{\mathrm{acc}}=0, r_{\mathrm{ground}}=0.60$) scores `0.20 + 0.60 λ_g`. Turning shortcut mean advantage strictly negative requires $1.20 + 0.20\lambda_g < 0.80 + 0.50\lambda_g \iff \lambda_g > 4/3 \approx \mathbf{1.33}$ (at $\lambda_g=1.50$, shortcut advantage flips to **`-0.0611`** while grounded advantage climbs to `+1.1297`). Keeping the high-grounding wrong trace below lucky correct shortcuts requires $0.20 + 0.60\lambda_g < 1.20 + 0.20\lambda_g \iff \lambda_g < \mathbf{2.50}$, yielding exact window **`1.33 < λ_g < 2.50`**.

</details>

<a name="sec-13-3-3"></a>

### 13.3.3 The 2026 Post-RLVR Shift & Rubric Generative Audio RLHF

**Omni-R1** (`arXiv:2505.09439`) demonstrated that text-only GRPO alone can boost audio multiple-choice scores, and **Step-Audio-R1.5** (`arXiv:2604.25719`, 32B closed weights) diagnosed the resulting **"Verifiable Reward Trap"**: over-optimizing closed-form MCQs and bare WER flattens conversational models into unempathetic "answering machines." Consequently, 2026 frontier pipelines converged on a **three-pillar synergy**—**RLVR** (DAPO / GSPO / MGRD) securing objective floors, **dynamic Rubric generative RLHF** (including open-weight **`AudioRubrics-7B`** `2608.02831`, MMAU `78.00%` / MMAR `65.80%`) shaping empathy and prosody, and **`DiffRO` / `FlowTTS-GRPO` / `DiffusionNFT`** aligning waveform fidelity.

<details data-pdf-mode="open-compact"><summary>Advanced Details: Step-Audio-R1.5 and StepAudio 2.5 Metric Definitions and Four-Axis Realtime Spoken Rubric</summary>

1. **`Step-Audio-R1.5` (text-output `AQTA`, `arXiv:2604.25719`)**: Rubric-guided generative RM (without emitting raw speech waveforms), averaging `77.97` across 8 benchmarks (`MMSU 79.03`, `Big Bench Audio 98.30`, `MMAU 77.90`) and scoring `41.15` on multi-turn spoken benchmark **Audio MultiChallenge** (`2512.14865`).
2. **`StepAudio 2.5` (`arXiv:2605.23463`)**: Uses verifiable multi-token decoding for ASR, blends preference RLHF with contextual supervision for TTS, and aligns realtime dialogue with a generative RM and interaction rubrics.
3. **Sample four-axis realtime spoken output rubric** (for user input *"I have an exam tomorrow and I'm too stressed to sleep"*):

| Spoken Rubric Axis | High-Score Behavior (Reward `+1`) | "Answering-Machine" Failure (Penalty `-1`) |
|---|---|---|
| **1. Acoustic Empathy & Pacing** | Slightly slower, warm tone opening with genuine reassurance | Cold broadcaster cadence racing through an encyclopedia list |
| **2. Spoken Conciseness** | Fits within `20–25 s` in natural short breath-phrased sentences | Recites "First, second, third..." for ninety seconds straight |
| **3. Actionable Micro-Step** | Offers 1–2 concrete breathing or note-locking steps right now | Delivers generic platitudes or misses the emotional cue |
| **4. Zero Text / Robotic Artifacts** | No spoken Markdown punctuation or mechanical catchphrase loops | Reads asterisks/colons aloud or falls into robotic drawl |

</details>

<a name="sec-13-3-4"></a>

### 13.3.4 Distributed VRAM Ledger, DeepSpeed ZeRO-2/3 Audio-Head Boundaries & Training Framework Division

**1. Frame-Rate Sequence Floor, BF16 Memory Accounting & Megatron 34-Byte Breakdown (Eq. `13-15`)**

Encoders running at `50 / 25 / 12.5 / 6.25 Hz` unroll `30,000 / 15,000 / 7,500 / 3,750` tokens per 10 minutes—far beyond text's `3.5 tok/s`—so long-audio runs require FlashAttention `varlen` packing, activation checkpointing, and **`bfloat16` compute + `fp32` AdamW** to prevent exponent overflow. The core byte accounting breaks down into two pieces:

- **Static `16 B`/param**: BF16 weights `2 B` + BF16 gradients `2 B` + FP32 master weights `4 B` + Adam first moment $m$ `4 B` + second moment $v$ `4 B` (ZeRO-1/2/3 progressively shard `12 / 14 / 16 B`).
- **Checkpointed peak coefficient `34 B`**: Retaining one `2 B` input boundary per layer ($2L_{\mathrm{lyr}}$) and recomputing a single block during backprop without FlashAttention's quadratic score matrix temporarily holds attention sublayer tensors (norm/QKV/output `11 B`) plus $4d$ FFN sublayer tensors (up/down/activation `23 B`), totaling `34 B` per `B·S·d_model` element (Megatron-LM, `arXiv:2205.05198`).

Writing per-GPU local parameter count as $N_{\mathrm{loc}} = N(1 - f_{\mathrm{exp}} + f_{\mathrm{exp}}/P_{\mathrm{EP}})$, per-GPU static and checkpointed activation VRAM across ZeRO stages are:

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
\tag{13-15}
$$

| Symbol | Role | Plain-English Meaning | Dimensions, Units & Range |
|---|---|---|---|
| $N,\; f_{\mathrm{exp}},\; P_{\mathrm{EP}}$ | Total params, expert share & EP | Model parameter count, MoE expert fraction, and expert-parallel GPU count | Param count; $f_{\mathrm{exp}}\in[0,1]$ (`0` dense); positive int |
| $N_{\mathrm{loc}}$ | Local parameters | Parameters hosted on each GPU after expert-parallel partitioning | Param count (equals $N$ for dense models) |
| $z,\; P_{\mathrm{DP}}$ | Parallelism config | ZeRO sharding stage (`0/1/2/3`) and data-parallel GPU degree | $z\in\{0,1,2,3\}$; positive integer |
| $B,\; S,\; d_{\mathrm{model}},\; L_{\mathrm{lyr}}$ | Shape & depth | Micro-batch size, sequence length, hidden size, and layers (7B: 32L, `4096`) | Positive integers; `E13-07` sets $B=1, S=8192$ |
| $M_{\mathrm{static}}, M_{\mathrm{act}}^{\mathrm{ckpt}}$ | Memory ledger | Per-GPU static storage and checkpointed activation memory | Binary **`GiB`** (dividing by $2^{30}$) |

> **30-Second Plug-In Check**: For a 7B dense model (`32` layers, $d_{\mathrm{model}}=4096$, $S=8192, B=1$), static memory is $7\times 10^9 \times 16 = \mathbf{112.0\ \mathrm{GB}}$ decimal, or **`104.31 GiB`** binary; 8K activations take $8192\times 4096\times(64+34)/2^{30} = \mathbf{3.06\ \mathrm{GiB}}$. Hence 1-GPU ZeRO-0 needs **`107.37 GiB`**, 4-GPU ZeRO-2 (`2+14/4=5.5 B`/param) needs `35.86+3.06 = 38.92 GiB`, 4-GPU ZeRO-3 (`4 B`/param) needs `26.08+3.06 = 29.14 GiB` (saving `~9.8 GiB`), and 1.5% LoRA (`2+14×0.015 B`/param) needs `14.41+3.06 = 17.47 GiB`. For 30B-A3B MoE (`48` layers, hidden size $d_{\mathrm{model}}=2048$—distinct from 7B's `4096`—with `88%` experts) on 8 GPUs (`EP=4, DP=2`), $N_{\mathrm{loc}}=10.2\mathrm{B}$ gives `85.50 GiB` static at `9 B`/param plus $8192\times 2048\times(96+34)/2^{30} = \mathbf{2.03\ \mathrm{GiB}}$ activations, totaling **`87.53 GiB`**.

| Configuration (`E13-07`, `S=8192` + Checkpointing) | Per-GPU Total VRAM | Hardware Tier & Engineering Notes |
|---|---:|---|
| 7B full-param 1-GPU ZeRO-0 (decimal static `112.0 GB`) | `107.37 GiB` | Includes `3.06 GiB` activations; exceeds one `80 GiB` GPU |
| 7B full-param 4-GPU ZeRO-2 | `38.92 GiB` | Comfortably fits `4×48/80 GiB`; **natively safe with Talker heads** |
| 7B full-param 4-GPU ZeRO-3 | `29.14 GiB` | Saves `9.8 GiB` vs. ZeRO-2; watch cross-rank audio-head gather conflicts |
| 7B BF16 LoRA 1-GPU (1.5% params) | `17.47 GiB` | Runs lightweight alignment on one `24 GiB` GPU |
| 30B-A3B MoE 8-GPU `EP=4` + `DP=2` ZeRO-2 | `87.53 GiB` | Sharding non-expert states across all 8 GPUs saves another `~17.6 GiB` |

**ZeRO-1 / ZeRO-2 / ZeRO-3 Sharding Cheat Sheet**: Remembering the `16 B`/param static footprint as "weights `2` + grads `2` + optimizer `12`" makes all three stages peel like onion layers:

| ZeRO Stage | Rule: What Shards / What Stays Replicated | Static Bytes/Param ($P$ GPUs) | 7B 4-GPU w/ Act | Talker Audio-Head Safety |
|---|---|---:|---:|---|
| **ZeRO-1** | **Shards optimizer only** (`12 B`); weights & grads stay full | `4 + 12/P` (`7.0 B`) | `48.7 GiB` | Natively safe |
| **ZeRO-2** | **Shards optimizer + grads** (`14 B`); weights stay full | `2 + 14/P` (`5.5 B`) | **`38.9 GiB`** | **Default for joint Talker** |
| **ZeRO-3** | **Shards optimizer + grads + weights** (`16 B`) | `16/P` (`4.0 B`) | `29.1 GiB` | Thinker-only (disable audio head) |

![Figure 13-SVG-2 Audio Flow-Matching RL Routes and ZeRO Sharding Memory Layout](../figures_en/svg/svg_ch13_flow_rl_zero_grid.svg)

**Two Questions to Read Figure 13-SVG-2**:

1. **How do the three flow-matching routes in panel `(a)` trade off exploration against high-frequency fidelity?** (1) Deterministic ODE rails have zero exploration width and no finite step log-likelihood; (2) **`FlowTTS-GRPO`** injects reverse-SDE noise $\sigma_\tau d\bar{\mathbf{w}}_\tau$ to obtain closed-form Gaussian $\ln\pi$ for external WER and `SIM-o`, risking high-frequency blur if noise is too large; (3) **`DiffusionNFT`** stays on the forward velocity loss with positive pull ($v^+$) and negative push ($v^-$), preserving crisp fricatives and 2-step distillation compatibility.
2. **Why is ZeRO-2 the practical sweet spot across the 4-GPU layout in panel `(b)`?** Optimizer states consume `75%` of static memory (`12/16 B`), so ZeRO-1/2 already slash 7B per-GPU VRAM from `107.4 GiB` down to `48.7` and `38.9 GiB`. ZeRO-3 trims another `9.8 GiB` to `29.1 GiB`, but sharding weights triggers AllGather deadlocks whenever Talker branches are conditionally skipped.

**2. ZeRO-3 Audio-Head Deadlock Guard, Differential Learning Rates & Online RL Framework Division**

> **Failure Boundary (ZeRO-3 Audio-Head Safety & Quadratic-Bowl Step Limit)**: When training omni models with decoupled Talker audio heads in `ms-swift`, **DeepSpeed ZeRO-3** can hit cross-rank AllGather deadlocks or gradient mismatches whenever Talker branches are conditionally skipped. Set `ENABLE_AUDIO_OUTPUT=0` explicitly for Thinker-only ZeRO-3 or Megatron-Core runs, and default to **DeepSpeed ZeRO-2** or Megatron `EP` + sequence parallelism for joint Talker tuning.
>
> Cross-modal updates must also obey the **differential learning-rate stability limit $\eta < 2/H$**. Picture a local loss basin as a quadratic bowl $L(w) = \frac{1}{2}Hw^2$ of curvature $H$: one gradient step gives $w_{k+1} = (1 - \eta H)w_k$, so whenever $|1 - \eta H| \ge 1$ ($\eta \ge 2/H$), the ball overshoots the opposite wall and rings with growing amplitude until divergence. In `E13-08`, a uniform `0.08` LR explodes the stiff LLM branch ($2/H = 0.0111$) to `3.24e+44`, whereas differential LRs `0.08 / 0.015 / 0.004` plus global clip `12.0` converge smoothly to `0.0003` in 40 steps.

| Open-Source Framework | Core Role | Primary Online RL Capabilities | Selection & Chapter Home |
|---|---|---|---|
| **`ms-swift`** | All-round omni default | GRPO / GSPO / DAPO / SAPO, Megatron EP | First pick for Qwen2.5/3-Omni; set `ENABLE_AUDIO_OUTPUT=0` on ZeRO-3 |
| **`verl` / `verl-omni`** | Multi-node distributed RL | `VERL_USE_EXTERNAL_MODULES=verl_omni` + `vllm_omni` async rollouts | Top choice when 30B+ MoE or long-audio rollouts bottleneck multi-node jobs |
| **`TRL` / `OpenRLHF`** | Lightweight async & multi-node RLHF | **`TRL AsyncGRPOTrainer`**, `Dr. GRPO`/`DAPO`; OpenRLHF for 30B+ Rubric RM | Mid-cluster async ablations (TRL) & generative-RM RLHF (OpenRLHF) |
| **`Amphion` / `CosyVoice`** | Speech generation stacks | `DiffRO` differentiable token rewards, flow-matching TTS RL | First pick for discrete and continuous flow-matching TTS post-training |
| **`Lhotse`+`NeMo` / `SLAM-LLM` / `ESPnet`** | Data & research toolkits | Million-hour Shar bucketing, encoder+adapter ablations | **`LLaMA-Factory`** handles simplex SFT/LoRA/offline DPO ([Ch. 12](12_multimodal-sft-and-preference.md) & [HB-03](../codes/chapters/ch00/research_en/03_training_sft_and_rl_recipes.md)) |

<a id="omni-mini-8b"></a>

> **Omni-Mini Zero-GPU Station 8b / 9 (Day 12 Advanced)**: Continuing from [Station 8a](12_multimodal-sft-and-preference.md#omni-mini-8a), pair with [Lab 05](../assets/readme/lab/lab05_grpo_diffro_alignment.html?lang=en) to run `--exercise E13-01` and `--exercise E13-05`, complete `todo_e10_11_grpo_group_advantage` (locking `ddof=0` and $k_3$) in `codes/chapters/ch10/student/stubs.py`, verify via `--mode student --check-student`, and then proceed to [Chapter 14 · Station 9a](14_streaming-serving-edge.md#omni-mini-9a).

---

<a name="sec-13-4"></a>

## 13.4 Failure Boundaries, Engineering Selection Matrix & 8 Zero-GPU Exercises (`E13-01`–`E13-08`)

<a name="sec-13-4-1"></a>

### 13.4.1 Five Falsifiable Failure Boundaries for Core Chapter Mechanisms

1. **GRPO all-tie collapse**: Zero within-group variance zeroes the pure surrogate gradient; pair with dynamic tie filtering or `Dr. GRPO`.
2. **Single-proxy reward hacking**: Optimizing bare WER or raw teacher likelihood induces robotic drawl and silence inflation; enforce prosody guardrails and independent blind listening.
3. **MoE routing spikes & GSPO scale**: Monitor expert-switch token ratio spikes and audit the joint whole-sequence likelihood ratio implied by $\varepsilon$ at target utterance lengths.
4. **Cold-temperature variance & ZeRO-3 deadlocks**: Watch straight-through variance at $T_g \le 0.1$ and verify symmetric cross-rank audio-head branching under ZeRO-3.
5. **Pure RLVR "answering machine" & flow-matching mismatch**: Layer Rubric generative RMs for open spoken dialogue; bound `FlowTTS-GRPO` SDE noise and guard `DiffusionNFT` reward ranking quality.

<a name="sec-13-4-2"></a>

### 13.4.2 Engineering Selection Quick-Reference Matrix

| Workload Scenario | Recommended Starting Route | Guardrails & Cross-Chapter Links |
|---|---|---|
| **Discrete / Flow-Matching TTS Alignment** | Discrete: **DiffRO / GRPO for LLM-TTS**; continuous: **FlowTTS-GRPO / DiffusionNFT / DMOSpeech 2** | Keep $T_g \in [0.5, 1.0]$; bind [Ch. 5 §5.5](05_tts-speech-generation.md#sec-5-5) four-axis guardrails |
| **Acoustic Reasoning & Full-Duplex RL** | Dense: **GRPO/DAPO/Dr. GRPO**; MoE: **GSPO/SAPO/CISPO**; long CoT: **MGRD**; duplex: **DuplexPO** | $\varepsilon_{\mathrm{GSPO}}\approx 4\times 10^{-4}$; lock critical window $W_i$ ([Ch. 9](09_full-duplex-dialogue.md)) |
| **Open Multi-Turn Spoken Dialogue** | **Three-pillar synergy**: RLVR + **AudioRubrics / Rubric RM RLHF** | Evaluate on `Audio MultiChallenge`; run on `TRL AsyncGRPOTrainer` / `verl-omni` |
| **Masked Discrete Diffusion Audio** | **VRPO** (`LLaDA 1.5` / `DIFFA-2`) | Homed in [Ch. 17 §17.3](17_continuous-and-diffusion-audio-lm.md#sec-17-3) & [App. C §23.2](23_appendix-advanced-math.md#sec-23-2) |

<a name="sec-13-4-3"></a>

### 13.4.3 8 Zero-GPU Hands-On Exercises (`E13-01`–`E13-08`)

The scripts reside in `codes/chapters/ch10/`; run `.venv/bin/python -m codes.chapters.ch10.chapter10_experiments --lang en --exercise E13-01` from the repository root to reproduce all 8 exercises (`E13-01`–`E13-08`) in seconds, paired with [Lab 5](../assets/readme/lab/lab05_grpo_diffro_alignment.html?lang=en). The main text displays 4 core exercises (`E13-01`–`E13-03` plus VRAM ledger `E13-07`), while the remaining 4 sit inside the extended drawer below.

<a id="e13-01"></a>

#### E13-01: `[T3 Experiment · Zero-GPU Sim]` GRPO Group-Relative Advantage, Schulman KL & Zero-Variance Tie Collapse

Given 4 three-token trajectories with rewards $\mathbf{r}=[1,1,0,0]$, old/reference log-probabilities `-2.0 / -2.05`, new shifts `[0.10,0.05,0]`, `[0.25,0,0]`, `[-0.10,0,0]`, `[-0.30,0,0]`, $\varepsilon_{\mathrm{clip}}=0.2$, and $\beta_{\mathrm{KL}}=0.04$, evaluate Eqs. `(13-5)`–`(13-6)` for advantages, objective, $k_3$, clipped fraction, all-tie gradient norm, and $G=8$ collapse rates at $p\in\{0.05, 0.50, 0.95\}$. Then predict how much the $p=0.95$ collapse rate drops when doubling $G$ to `16`.

<details><summary>Hint</summary>

1. Positive advantage clips only above $\rho > 1+\varepsilon_{\mathrm{clip}}$; negative advantage clips only below $\rho < 1-\varepsilon_{\mathrm{clip}}$.
2. In Eq. `(13-5)`, $\rho_{\mathrm{ref}} = \pi_{\mathrm{ref}}/\pi_\theta = \exp(\ln\pi_{\mathrm{ref}} - \ln\pi_\theta)$.

</details>

<details><summary>Key Step</summary>

$\mu_R=0.5, \sigma_R=0.5 \implies \hat{\mathbf{A}}=[+1.0, +1.0, -1.0, -1.0]$; rollout 2 step 1 hits upper clip ($e^{0.25}=1.284$) and rollout 4 step 1 hits lower clip ($e^{-0.30}=0.741$), giving clipped fraction `2/12 = 16.67%`.

</details>

<details><summary>Reference Answer</summary>

$J = 0.053966$ and mean $k_3 = 0.008356$. With all-1 rewards, pure surrogate gradient norm is `0.0`, while keeping KL leaves an L2 norm of `0.0014741571` over the 12 per-log-prob derivatives (each $(0.04/12)[1-\exp(-0.05-d)]$). For $G=8$ Bernoulli prompts, collapse is `66.34%` at $p=0.05/0.95$ and `0.78%` at $p=0.50$ (2,000 Monte Carlo trials max error `0.0256`).

</details>

<a id="e13-02"></a>

#### E13-02: `[T3 Experiment · Zero-GPU Sim]` Single-Metric WER Reward Hacking & Prosody Guardrails in Audio RL

Fix the starting point and reference anchor at $(0.10, 0)$ (initial Eq. `13-7` WER `17.73%`) and run 90 gradient-ascent steps at learning rate `0.45`, comparing the weak-KL regime ($w_{\mathrm{wer}}=1.0, w_{\mathrm{pro}}=0, \beta_{\mathrm{KL}}=0.001$) against the combined guardrail regime ($w_{\mathrm{wer}}=1.0, w_{\mathrm{pro}}=0.8, \beta_{\mathrm{KL}}=0.025$); predict the effect of $w_{\mathrm{pro}}=0, \beta_{\mathrm{KL}}=0.15$.

<details><summary>Hint</summary>

1. Compare how WER and simulated naturalness move before and after step 9.
2. Isolating KL alone requires holding prosody weight fixed while sweeping $\beta_{\mathrm{KL}}$.

</details>

<details><summary>Key Step</summary>

| Optimization Regime | Final WER ($\downarrow$) | Drawl Strength | Peak Sim Score | Final Sim Score ($\uparrow$) | Drawdown |
|---|---:|---:|---:|---:|---:|
| **WER Proxy & Weak KL** | `2.87%` | `1.848` | `4.1488` | `3.2672` | `-0.8816` |
| **Combined Prosody + KL Guardrails** | `4.36%` | `0.178` | — | **`4.4080`** | Monotonic rise |

</details>

<details><summary>Reference Answer</summary>

After 90 steps, simulated naturalness reaches `3.2672` and `4.4080` respectively; because both prosody weight and KL change together, the contrast measures a combined intervention.

</details>

<a id="e13-03"></a>

#### E13-03: `[T3 Experiment · Zero-GPU Sim]` GSPO Sequence-Level Importance Ratios Against MoE Routing Jitter

Compare GRPO and GSPO via Eqs. `(13-8)`–`(13-9)` on a 2-sequence, 4-token hand example (shifts `[+1.20,-1.20,0.0002,0.0002]` and `[-0.90,+0.90,-0.0002,-0.0002]`) and 40 Monte Carlo batches ($G=8, L=128$, 10% flip rate, $\varepsilon_{\mathrm{clip}}=0.2$, $\varepsilon_{\mathrm{GSPO}}=4\times 10^{-4}$); predict the std reduction factor when quadrupling length to $L=512$ (seed `2026` measures `0.029723 → 0.014817`).

<details><summary>Hint</summary>

1. Average in log-space first so opposite-sign flips cancel before exponentiating to $s_j$.
2. When sequence length changes, raise the clip endpoint to the $L$-th power to inspect the whole-sequence ratio.

</details>

<details><summary>Key Step</summary>

In the hand check, token-level ratio spikes to $e^{1.20} = \mathbf{3.3201}$ on step 1, while GSPO's sequence geometric mean stays at $e^{0.0001} = \mathbf{1.0001}$.

</details>

<details><summary>Reference Answer</summary>

In the 128-token simulation, GRPO has std `0.9761`, peak `63.69`, and `4.31%` clipped tokens; GSPO cuts std **`32.8×`** to **`0.029723`**, caps peak at **`1.120405`**, and activates clipping on **`55.94%`** of sequences.

</details>

<a id="e13-07"></a>

#### E13-07: `[T4 Systems]` ★ BF16 Distributed VRAM Ledger for 7B Dense & 30B-A3B MoE

Using Eq. `(13-15)` (`16 B`/param, $S=8192, B=1$ with checkpointing), compute per-GPU VRAM (`GiB`) and the 7B decimal static floor for 7B dense (32 layers, $d=4096$) across 1-GPU ZeRO-0, 4-GPU ZeRO-2/3, and 1-GPU 1.5% LoRA, plus 30B-A3B MoE (48 layers, $d=2048$, 88% experts) on 8 GPUs with `EP=4` + ZeRO-2; predict whether `EP=8` fits inside `80 GiB`.

<details><summary>Hint</summary>

1. $1\ \mathrm{GiB} = 2^{30}\ \mathrm{B}$, so $112.0\ \mathrm{GB} \approx 104.31\ \mathrm{GiB}$.
2. MoE $N_{\mathrm{loc}} = 30\mathrm{B}\times(0.12 + 0.88/4) = 10.2\mathrm{B}$, requiring `9 B`/param under `DP=2` ZeRO-2.

</details>

<details><summary>Key Step</summary>

7B static `104.31 GiB` + activations `3.06 GiB` = `107.37 GiB` (ZeRO-0); 4-GPU ZeRO-2 `38.92 GiB`, ZeRO-3 `29.14 GiB`; 1.5% LoRA `14.41 + 3.06 = 17.47 GiB`; MoE `85.50 + 2.03 = 87.53 GiB`.

</details>

<details><summary>Reference Answer</summary>

The five tiers total `107.37 / 38.92 / 29.14 / 17.47 / 87.53 GiB` (7B static decimal floor `112.0 GB`); sharding non-expert states across all 8 GPUs saves another `~17.6 GiB`.

</details>

<details><summary>Extended Exercises (4): DiffRO Temp, DuplexPO, MGRD & Cross-Modal LR (E13-04/05/06/08)</summary>

<a id="e13-04"></a>

#### E13-04: `[T3 Experiment · Zero-GPU Sim]` DiffRO Straight-Through Gumbel-Softmax Analytical Gradient & Temperature Trade-Off

On a DiffRO step ($V = 6$, frozen MTR embedding dimension $D = 4$, $\beta_{\mathrm{KL}} = 0.1$, Eqs. `13-10`–`13-11`), first check the soft-branch analytical Jacobian against central finite differences at $T_g = 0.8$; then across 350 draws compare REINFORCE (baseline variance `0.51733`) against Soft and straight-through (ST) estimators over $T_g \in \{0.1, 0.3, 0.5, 1.0, 2.0, 4.0\}$ on variance reduction, bias, and direction cosine. **Try Changing Parameters**: lowering $T_g$ to `0.05` (seed `2026`, 350 draws) drives ST variance to `21.37021`, roughly **`41.31×`** worse than REINFORCE.

- **Key Insights**: Separate Soft from ST (ST evaluates forward at hard one-hot vertices while differentiating through the soft Jacobian, raising variance above Soft at identical $T_g$); at cold temperatures, $O(T_g)$ near-tie probability times $O(1/T_g^2)$ squared gradients yields $O(1/T_g)$ divergence.
- **Reference Answer**: At $T_g = 0.8$, soft-branch analytical vs. finite-difference max absolute error is **`1.03e-10`**. At $T_g=0.1$, Soft/ST variances reach `5.70` and `12.08` (`0.04×` reduction); $T_g=0.3$ hits the lowest finite-sample bias (`0.10326`, cosine `0.9821`); sweet spot $T_g=1.0$ achieves Soft/ST variances `0.10128` (`5.11×`) and `0.39613` (`1.31×`, bias `0.24030`, cosine `0.9707`); at $T_g=2.0$, ST reduction rises to `5.95×` at cosine `0.9558`.

<a id="e13-05"></a>

#### E13-05: `[T4 Frontier]` ★ DuplexPO Critical-Window FCDR Zero Semantic Leakage & Pareto Frontier

Given 4 ten-token full-duplex trajectories where only indices `{2, 3, 4}` belong to critical window $W_i$ (the rest are semantic content), with onset errors `[0, 1, 3, 6]`, stop tails `[0, 1, 4, 8]`, excess chatter `[0, 0, 1, 2]`, gates `(1, 0, 1)`, weights `(1.0, 0.8, 0.5, 0.25)`, and decay `0.35`, evaluate Eqs. `(13-12)`–`(13-13)` for FCDR, clipped advantages, outside leakage, in-window gradient norm, and 50-step yield vs. reasoning endpoints. **Try Changing Parameters**: fix the original 7 outside semantic indices in `semantic_eval_mask` and expand the training window to all 10 tokens to predict the max absolute surrogate derivative.

- **Key Insights**: Since $m_{\mathrm{bc}}=0$, backchannel scores multiply by zero; all four rollout ratios lie inside `[0.9067, 1.0720]` without clipping, with in-window squared-ratio sums `3.01448143 / 2.93245955 / 2.87646581 / 2.90214127` and original outside maxima `1.04345382 / 1.06506640 / 1.04276351 / 1.00527856`.
- **Reference Answer**: FCDR scores are **`[1.0000, 0.2047, -1.9001, -4.3775]`**, clipped standardized advantages are **`[+1.0881, +0.7066, -0.3031, -1.4916]`**, in-window gradient norm is **`0.085712`** (`0.08571`), and all 28 outside surrogate derivatives equal exact **`0.0`**. Expanding the training window lifts max absolute derivative on those original semantic positions to **`0.037487`** (without a fixed eval mask, the empty complement returns `None`). In the standalone 50-step teaching simulation (starting at `76.0% / 78.5%`), naive global RL ends at `97.09% / 69.08%`, whereas DuplexPO reaches **`99.38% / 78.12%`**, saving **`+9.04`** percentage points.

<a id="e13-06"></a>

#### E13-06: `[T4 Frontier]` ★ MGRD Acoustic-Grounded Rejection Filtering & Text-Shortcut Suppression

Among 8 audio long-CoT rollouts, 5 are answer-correct and well-formatted (first 3 grounded with scores `0.92, 0.85, 0.78`; next 2 text shortcuts scoring `0.22, 0.18`) and 3 are incorrect (scores `0.60, 0.30, 0.15`; last misformatted). Evaluate Eq. `(13-14)` at $\theta_g=0.65, \lambda_g=0.60, \lambda_{\mathrm{fmt}}=0.20$ comparing naive accuracy filtering against MGRD. **Try Changing Parameters**: raise $\lambda_g$ to `1.5` and check whether shortcut mean advantage flips negative.

- **Reference Answer**: Naive accuracy-only RLVR keeps `5` traces (`0` rejected, mean grounding `0.5900`) and gives identical `+0.7746` advantage to shortcuts and grounded traces alike. MGRD rejects both `2` shortcuts, retains **`3`** grounded traces (mean grounding **`0.8500`**), boosts grounded mean advantage to **`+0.9884`**, and cuts shortcut mean advantage to **`+0.3565`**. Raising $\lambda_g$ to `1.5` (inside valid window `1.33 < λ_g < 2.50`) flips shortcut mean advantage negative to **`-0.0611`**.

<a id="e13-08"></a>

#### E13-08: `[T4 Systems]` ★ Differential Cross-Modal Learning Rates & Global Gradient-Norm Clipping Stability

Simulate 40 steps of noisy SGD ($\sigma = 0.15$) on three coupled quadratic blocks—projector curvature `4`, encoder `35`, pretrained LLM `180`, initial offsets `3.5 / 1.0 / 0.25`—contrasting uniform LR `0.08` (unclipped) against differential LRs `0.08 / 0.015 / 0.004` plus global clip `12.0`. **Try Changing Parameters**: raising only the LLM LR to `0.012` (past the $2/180 = 0.0111$ ceiling) sends the LLM branch back into oscillatory divergence.

- **Reference Answer**: Initial total loss is $\mathcal{L}_0 = 47.6250$, with stability ceilings $\eta < 2/H$ at `<0.50`, `<0.057`, and `<0.0111`. Uniform `0.08` gives LLM factor `0.08 × 180 = 14.4 >> 2`, exploding max LLM step to **`3.24e+44`** within 40 steps; differential LRs plus global clipping (active across the first `7` steps) bound peak LLM step to **`0.0367`** and converge loss cleanly to **`0.0003`**.

</details>

---

**Handbook Handoff & Next Chapter Navigation**: Full multi-GPU recipes live in [HB-03](../codes/chapters/ch00/research_en/03_training_sft_and_rl_recipes.md), and formal proofs reside in [Appendix C §23.1–§23.2](23_appendix-advanced-math.md#sec-23-1) and [Chapter 17 §17.3](17_continuous-and-diffusion-audio-lm.md#sec-17-3). Next, proceed to **[Chapter 14: Streaming Inference Engines, Few-Step Distillation, Heterogeneous Quantization & Edge Deployment](14_streaming-serving-edge.md)**.

---

## Primary References and Further Reading

1. **Online Policy Optimization (GRPO / GSPO / DAPO / Dr. GRPO / SAPO / CISPO), Audio-Native Flow-Matching RL & DiffRO**: Korthikanti, V. et al. (2022), *Reducing Activation Recomputation in Large Transformer Models* ([arXiv:2205.05198](https://arxiv.org/abs/2205.05198)); Shao, Z. et al. (2024), *DeepSeekMath / GRPO* ([arXiv:2402.03300](https://arxiv.org/abs/2402.03300)); Li, Y. A. et al. (2024/2025), *DMOSpeech & DMOSpeech 2* ([arXiv:2410.11097](https://arxiv.org/abs/2410.11097), [arXiv:2507.14988](https://arxiv.org/abs/2507.14988)); Xie, Z. et al. (2025), *Audio-Reasoner* ([arXiv:2503.02318](https://arxiv.org/abs/2503.02318)); Zhao, J. et al. (2025), *R1-Omni* ([arXiv:2503.05379](https://arxiv.org/abs/2503.05379)); Li, G. et al. (2025), *R1-AQA* ([arXiv:2503.11197](https://arxiv.org/abs/2503.11197)); Yu, Q. et al. (2025), *DAPO* ([arXiv:2503.14476](https://arxiv.org/abs/2503.14476)); Liu, Z. et al. (2025), *Dr. GRPO* ([arXiv:2503.20783](https://arxiv.org/abs/2503.20783)); Sun, X. et al. (2025), *F5R-TTS* ([arXiv:2504.02407](https://arxiv.org/abs/2504.02407)); Wen, C. et al. (2025), *SARI* ([arXiv:2504.15900](https://arxiv.org/abs/2504.15900)); Xing, Z. et al. (2025), *EchoInk-R1* ([arXiv:2505.04623](https://arxiv.org/abs/2505.04623)); cross-modal vision pioneers Liu, J. et al. (2025), *Flow-GRPO* ([arXiv:2505.05470](https://arxiv.org/abs/2505.05470)) & Xue, Z. et al. (2025), *DanceGRPO* ([arXiv:2505.07818](https://arxiv.org/abs/2505.07818)); Du, Z. et al. (2025), *CosyVoice 3* ([arXiv:2505.17589](https://arxiv.org/abs/2505.17589)); MiniMax (2025), *MiniMax-M1 / CISPO* ([arXiv:2506.13585](https://arxiv.org/abs/2506.13585)); Gao, C., Du, Z. & Zhang, S. (2025), *DiffRO* ([arXiv:2507.05911](https://arxiv.org/abs/2507.05911)); Zheng, C. et al. (2025), *GSPO* ([arXiv:2507.18071](https://arxiv.org/abs/2507.18071)); Wu, S. et al. (2025), *Audio-Thinker* ([arXiv:2508.08039](https://arxiv.org/abs/2508.08039)); Zheng, K. et al. (2025/2026), *DiffusionNFT: Online Diffusion Reinforcement with Forward Process* (ICLR 2026 Oral, [arXiv:2509.16117](https://arxiv.org/abs/2509.16117)); Gao, C. et al. (2025), *SAPO* ([arXiv:2511.20347](https://arxiv.org/abs/2511.20347)); Labiausse, T. et al. (2026), *Hibiki-Zero* ([arXiv:2602.11072](https://arxiv.org/abs/2602.11072)); *Audio-DeepThinker* ([arXiv:2604.18187](https://arxiv.org/abs/2604.18187)); *FlowTTS-GRPO* (Interspeech 2026, [arXiv:2606.23190](https://arxiv.org/abs/2606.23190)); Yu, F. et al. (2026), *AudioRubrics* ([arXiv:2608.02831](https://arxiv.org/abs/2608.02831)); Jeong, J. et al. (2026), *Audio-R1* ([arXiv:2610.34609](https://arxiv.org/abs/2610.34609)); *WaveRL* ([arXiv:2612.18324](https://arxiv.org/abs/2612.18324)); offline preference baselines Ethayarajh, K. et al. (2024), *KTO* ([arXiv:2402.01306](https://arxiv.org/abs/2402.01306)), Meng, Y. et al. (2024), *SimPO* ([arXiv:2405.14734](https://arxiv.org/abs/2405.14734)) & Kotoge, R. et al. (2025), *TKTO* ([arXiv:2510.05799](https://arxiv.org/abs/2510.05799)).
2. **Full-Duplex Dialogue RL, Acoustic-Grounded Distillation, 2026 Post-RLVR Audio RLHF & Discrete-Diffusion VRPO**: Rouditchenko, A. et al. (2025), *Omni-R1* ([arXiv:2505.09439](https://arxiv.org/abs/2505.09439)); Ji, S. et al. (2025), *WavReward* ([arXiv:2505.09558](https://arxiv.org/abs/2505.09558)); Zhu, F. et al. (2025), *LLaDA 1.5: Variance-Reduced Preference Optimization (VRPO)* ([arXiv:2505.19223](https://arxiv.org/abs/2505.19223)); Chen, C. et al. (2025), *ORISE* (COLM 2025, OpenReview); Tian, F. et al. (2025), *Step-Audio-R1 & MGRD* ([arXiv:2511.15848](https://arxiv.org/abs/2511.15848)); Gosai, A. et al. (2025), *Audio MultiChallenge* ([arXiv:2512.14865](https://arxiv.org/abs/2512.14865)); Zhou, J. et al. (2026), *DIFFA-2* (adopts VRPO; derivation in Chapter 17 §17.3, [arXiv:2601.23161](https://arxiv.org/abs/2601.23161)); *Dual-Axis Generative Reward Model* ([arXiv:2604.14920](https://arxiv.org/abs/2604.14920)); Zhang, Y. et al. (2026), *Step-Audio-R1.5 Technical Report* ([arXiv:2604.25719](https://arxiv.org/abs/2604.25719)); Lin, B. et al. (2026), *StepAudio 2.5 Technical Report* ([arXiv:2605.23463](https://arxiv.org/abs/2605.23463)); Ohashi, A. et al. (2026), *Multi-Faceted Interactivity Alignment in Full-Duplex Speech Models* ([arXiv:2606.11167](https://arxiv.org/abs/2606.11167)); Li, Y. et al. (2026), *DuplexPO* ([arXiv:2607.07148](https://arxiv.org/abs/2607.07148)).
