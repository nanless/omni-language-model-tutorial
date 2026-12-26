# Workbook: Chapter 13: Online Audio Reinforcement Learning, Flow-RL & Full-Duplex Alignment

🌐 [简体中文](../exercises/ex13_audio-reinforcement-learning.md) ｜ **English**

> Standalone zero-GPU exercises and step-by-step solutions for [Chapter 13: Online Audio Reinforcement Learning, Flow-RL & Full-Duplex Alignment](../chapters_en/13_audio-reinforcement-learning.md) (**8** exercises: `E13-01–E13-08`). In Edition 2.0, exercises are separated from the core text into Volume III.
>
> - **Back to chapter**: [Chapter 13: Online Audio Reinforcement Learning, Flow-RL & Full-Duplex Alignment](../chapters_en/13_audio-reinforcement-learning.md)
> - **Check student stubs**: `.venv/bin/python scripts/omni_lab.py check ch13`
> - **List chapter runners**: `.venv/bin/python scripts/omni_lab.py run ch13 --list`

---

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

Fix the starting point and reference anchor at $(0.10, 0)$ (initial WER `17.73%` under §13.2.1's two-axis "chant-bot" acoustic toy model and Eq. `(13-6)` guardrail objective) and run 90 gradient-ascent steps at learning rate `0.45`, comparing the weak-KL regime ($w_{\mathrm{wer}}=1.0, w_{\mathrm{pro}}=0, \beta_{\mathrm{KL}}=0.001$) against the combined guardrail regime ($w_{\mathrm{wer}}=1.0, w_{\mathrm{pro}}=0.8, \beta_{\mathrm{KL}}=0.025$); predict the effect of $w_{\mathrm{pro}}=0, \beta_{\mathrm{KL}}=0.15$.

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

On a DiffRO step ($V = 6$, frozen MTR embedding dimension $D = 4$, $\beta_{\mathrm{KL}} = 0.1$, Eqs. `13-10`–`13-11`), first check the soft-branch analytical Jacobian against central finite differences at $T_g = 0.8$. Next, across 350 draws compare REINFORCE (baseline variance `0.51733`) against Soft and straight-through (ST) estimators over $T_g \in \{0.1, 0.3, 0.5, 1.0, 2.0, 4.0\}$ on variance reduction, bias, and direction cosine. **Try Changing Parameters**: lowering $T_g$ to `0.05` (seed `2026`, 350 draws) drives ST variance to `21.37021`, roughly **`41.31×`** worse than REINFORCE.

- **Key Insights**: Separate Soft from ST (ST evaluates forward at hard one-hot vertices while differentiating through the soft Jacobian, raising variance above Soft at identical $T_g$); at cold temperatures, $O(T_g)$ near-tie probability times $O(1/T_g^2)$ squared gradients yields $O(1/T_g)$ divergence.
- **Reference Answer**: At $T_g = 0.8$, soft-branch analytical vs. finite-difference max absolute error is **`1.03e-10`**. At $T_g=0.1$, Soft/ST variances reach `5.70` and `12.08` (`0.04×` reduction); $T_g=0.3$ hits the lowest finite-sample bias (`0.10326`, cosine `0.9821`); sweet spot $T_g=1.0$ achieves Soft/ST variances `0.10128` (`5.11×`) and `0.39613` (`1.31×`, bias `0.24030`, cosine `0.9707`); at $T_g=2.0$, ST reduction rises to `5.95×` at cosine `0.9558`.

<a id="e13-05"></a>

#### E13-05: `[T4 Frontier]` ★ DuplexPO Critical-Window FCDR Zero Semantic Leakage & Pareto Frontier

Consider 4 ten-token full-duplex trajectories where only indices `{2, 3, 4}` belong to critical window $W_i$ (the rest are semantic content), with onset errors `[0, 1, 3, 6]`, stop tails `[0, 1, 4, 8]`, excess chatter `[0, 0, 1, 2]`, gates `(1, 0, 1)`, weights `(1.0, 0.8, 0.5, 0.25)`, and decay `0.35`. Evaluate Eqs. `(13-12)`–`(13-13)` for FCDR, clipped advantages, outside leakage, in-window gradient norm, and 50-step yield vs. reasoning endpoints. **Try Changing Parameters**: fix the original 7 outside semantic indices in `semantic_eval_mask` and expand the training window to all 10 tokens to predict the max absolute surrogate derivative.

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

**Handbook Handoff & Next Chapter Navigation**: Full multi-GPU recipes live in [HB-03](../codes/chapters/ch00/research_en/03_training_sft_and_rl_recipes.md), and formal proofs reside in [Appendix C §23.1–§23.2](../chapters_en/23_appendix-advanced-math.md#sec-23-1) and [Chapter 17 §17.3](../chapters_en/17_continuous-and-diffusion-audio-lm.md#sec-17-3). Next, proceed to **[Chapter 14: Streaming Inference Engines, Few-Step Distillation, Heterogeneous Quantization & Edge Deployment](../chapters_en/14_streaming-serving-edge.md)**.

---
