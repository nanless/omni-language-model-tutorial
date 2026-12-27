# Workbook: Chapter 12: Multimodal SFT, Anti-Forgetting Defenses & Offline Preference Alignment

🌐 [简体中文](../exercises/ex12_multimodal-sft-and-preference.md) ｜ **English**

> This companion workbook collects all **10** zero-GPU exercises and progressive solutions (`E12-01–E12-10`) for [Chapter 12: Multimodal SFT, Anti-Forgetting Defenses & Offline Preference Alignment](../chapters_en/12_multimodal-sft-and-preference.md) in Volume III alongside the main monograph.
>
> - **Back to chapter**: [Chapter 12: Multimodal SFT, Anti-Forgetting Defenses & Offline Preference Alignment](../chapters_en/12_multimodal-sft-and-preference.md)
> - **Check student stubs**: `.venv/bin/python scripts/omni_lab.py check ch12`
> - **List chapter runners**: `.venv/bin/python scripts/omni_lab.py run ch12 --list`

---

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

> **If You Remember Only 3 Things**
>
> 1. **Prefer Isolation First, Replay Second Against Voice Tax & Forgetting**: To guarantee zero text regression, freeze the backbone (MoLoRA) or apply forward-KL self-distillation from frozen teacher probabilities (Eq. `12-1`); when full-parameter unfreezing is unavoidable, hold `50%–55%` pure-text replay at the Pareto knee (Eqs. `12-4`–`12-5`).
> 2. **Multi-Stream SFT Uses Weights Against Hijacking & `cu_seqlens` Against Bleed**: Zero out user microphone tokens, halve text `<PAD>` to `0.5`, and give the semantic codebook a `10 : 1` weight advantage over residual layers (Eq. `12-7`); pack variable-length clips with FlashAttention `varlen` and per-segment RoPE resets (Eq. `12-8`).
> 3. **Pick Offline Preference Losses by Data Shape & Length Ratio**: Once winner-loser durations diverge past `1.25×`, unnormalized DPO flips sign and penalizes good long utterances—switch to reference-free length-normalized **SimPO** (Eq. `12-11`); when production only logs unpaired thumbs-up/down feedback, use stop-gradient **KTO** (Eq. `12-12`).

**Handbook Links & Next-Chapter Navigation**:

- **Multi-GPU SFT & offline preference practice**: Complete `ms-swift` and `LLaMA-Factory` fine-tuning recipes live in **[HB-03](../codes/chapters/ch00/research_en/03_training_sft_and_rl_recipes.md#sec-2-2)**, and the 500-example bilingual `Qwen2.5-Omni` LoRA end-to-end walkthrough lives in **[HB-07 Workshop 3](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md#ws-03)**. The variational proof of the KL-regularized optimal policy is archived in **[Appendix C §23.1](../chapters_en/23_appendix-advanced-math.md#sec-23-1)**.
- **Next chapter**: Offline preference alignment is clean and stable, yet bounded by static logs—the policy cannot roll out new candidates to discover better acoustic reasoning chains or barge-in timing. Proceed to **[Chapter 13: Online Audio Reinforcement Learning, Flow-Matching Policy Optimization, and Full-Duplex Alignment](../chapters_en/13_audio-reinforcement-learning.md)**, starting from a concise three-page MDP primer and unified online policy equation (§13.1) before tackling GRPO / GSPO, audio-native flow and diffusion RL (`FlowTTS-GRPO`, `DiffusionNFT`), DiffRO, and critical-window full-duplex alignment (DuplexPO), paired with the offline browser lab **[Lab 5 (GRPO/GSPO, DiffRO & WER Prosody Alignment Lab)](../assets/readme/lab/lab05_grpo_diffro_alignment.html?lang=en)** to contrast offline and online alignment behavior directly.

---
