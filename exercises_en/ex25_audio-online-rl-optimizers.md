# Companion Solutions · Chapter 25 · Audio Online Reinforcement Learning (Part I): Policy Gradient Intuition, KL Estimators, and Six RLVR Optimizers

🌐 [简体中文](../exercises/ex25_audio-online-rl-optimizers.md) ｜ **English**

> This companion workbook belongs to Volume VII and collects pure step-by-step solutions for [Chapter 25](../chapters_en/25_audio-online-rl-optimizers.md). It covers all **12** zero-GPU exercises (`E25-01`–`E25-12`) and maps item-by-item to the chapter-end prompts [`q-e25-01`](../chapters_en/25_audio-online-rl-optimizers.md#q-e25-01)–[`q-e25-06`](../chapters_en/25_audio-online-rl-optimizers.md#q-e25-06), with alternate-parameter checks detailed in the closing notes. Unified reproduction entry point: `python3 scripts/omni_lab.py run <CLI_ID> --trace`.

| ID | Difficulty and Type | CLI ID | Chapter Prompt | Core Skill |
|---|---|---|---|---|
| [`E25-01`](#e25-01) | T2 · Hand-Calc + Verify | `E12-09` | — | SimPO length-normalized reward and exact scale invariance |
| [`E25-02`](#e25-02) | T2 · Hand-Calc + Verify | `E12-10` | — | KTO unpaired preference optimization and loss-aversion gradients |
| [`E25-03`](#e25-03) | T3 · Sim + Stub | `E13-01` | [`q-e25-01`](../chapters_en/25_audio-online-rl-optimizers.md#q-e25-01) | GRPO group-relative advantage, KL, and zero-variance collapse |
| [`E25-04`](#e25-04) | T3 · Zero-GPU Sim | `E13-02` | — | WER-only reward hacking and composite prosody guardrails |
| [`E25-05`](#e25-05) | T3 · Zero-GPU Sim | `E13-03` | [`q-e25-04`](../chapters_en/25_audio-online-rl-optimizers.md#q-e25-04) | GSPO sequence-level ratio against MoE routing jitter |
| [`E25-06`](#e25-06) | T3 · Zero-GPU Sim | `E13-04` | — | DiffRO straight-through Gumbel-Softmax and temperature trade-off |
| [`E25-07`](#e25-07) | T4 · Hand-Calc + Verify | `E13-07` | [`q-e25-06`](../chapters_en/25_audio-online-rl-optimizers.md#q-e25-06) | 7B dense and 30B-A3B MoE BF16 distributed VRAM ledger |
| [`E25-08`](#e25-08) | T2 · V3 Kernel | `V3-E25-08` | [`q-e25-02`](../chapters_en/25_audio-online-rl-optimizers.md#q-e25-02) | `G35` Schulman $k_3$ autograd direction finite-difference check |
| [`E25-09`](#e25-09) | T3 · V3 Kernel | `V3-E25-09` | [`q-e25-05`](../chapters_en/25_audio-online-rl-optimizers.md#q-e25-05) | Six RLVR optimizers and SAPO derivative checkpoints |
| [`E25-10`](#e25-10) | T2 · V3 Analytic Audit | `V3-E25-10` | [`q-e25-06`](../chapters_en/25_audio-online-rl-optimizers.md#q-e25-06) | Three-distribution off-policy ratio drift and capped IS correction |
| [`E25-11`](#e25-11) | T3 · V3 Kernel | `V3-E25-11` | [`q-e25-03`](../chapters_en/25_audio-online-rl-optimizers.md#q-e25-03) | DAPO dynamic filtering and Dr.GRPO length debiasing |
| [`E25-12`](#e25-12) | T2 · V3 Kernel | `V3-E25-12` | [`q-e25-04`](../chapters_en/25_audio-online-rl-optimizers.md#q-e25-04) | GSPO geometric mean and $\varepsilon = 4 \times 10^{-4}$ narrow clip |

<a id="e25-01"></a>

### E25-01 · SimPO Length-Normalized Reward and Exact Scale Invariance

`[T2 Derivation · Hand-Calc and Verify]` | `python3 scripts/omni_lab.py run E12-09 --trace`

**Problem**: For a 2:1 inverted audio pair ($|y_w| = 160$ with total log-prob `-176.0`; $|y_l| = 80$ with total log-prob `-108.0`), set $\beta_{\mathrm{SimPO}} = 2.0$ and $\gamma_{\mathrm{sim}} = 0.3$. Compute length-normalized rewards, margin, loss, and scale error after doubling both lengths and total log-probabilities proportionally.

$$
\hat{r}(y) = \frac{\beta_{\mathrm{SimPO}}}{\lvert y \rvert}\ln\pi_\theta(y \mid x), \qquad \Delta_{\mathrm{SimPO}} = \hat{r}(y_w) - \hat{r}(y_l) - \gamma_{\mathrm{sim}} \tag{S25-1}
$$

Here, $\lvert y \rvert$ denotes response length, $\beta_{\mathrm{SimPO}}$ denotes the reward scaling factor, and $\gamma_{\mathrm{sim}}$ denotes the target margin.

<details><summary>Detailed Solution and Numerical Verification</summary>

The normalized rewards are $\hat{r}_w = \mathbf{-2.20}$ and $\hat{r}_l = \mathbf{-2.70}$, restoring margin **`+0.200000`** and loss **`0.598139`**. Doubling lengths and log-probs leaves per-token averages invariant with exact **`0.0`** scale error.

</details>

**Common Pitfall**: Because SimPO removes the reference model, pair it with a smaller learning rate and strict early stopping to avoid unanchored distribution drift.

<a id="e25-02"></a>

### E25-02 · KTO Unpaired Preference Optimization and Loss-Aversion Gradients

`[T2 Derivation · Hand-Calc and Verify]` | `python3 scripts/omni_lab.py run E12-10 --trace`

**Problem**: Given six unpaired utterances (2 positive, 4 negative) with policy log-probs `[-8.0, -9.5, -11.0, -10.5, -13.0, -12.0]` and reference log-probs `[-9.0, -9.5, -10.5, -11.5, -12.0, -11.5]`, set $\beta_{\mathrm{KTO}} = 0.2, \lambda_D = 1.0, \lambda_U = 1.33, z_0 = 0.25$. Compute positive, negative, and total mean losses plus gradient accuracy.

<details><summary>Detailed Solution and Numerical Verification</summary>

Log-probability ratios equal `[+1, 0, -0.5, +1, -1, -0.5]`. Positive mean loss is **`0.487534`**, weighted negative mean loss is **`0.631881`**, and total mean loss is **`0.583765`**. With stop-gradient on $z_0$, central FD maximum error is **`3.70e-11`**.

</details>

**Common Pitfall**: Always apply stop-gradient to the KTO baseline $z_0$, or backward gradients through $z_0$ cancel the optimization signal.

<a id="e25-03"></a>

### E25-03 · GRPO Group-Relative Advantage, Schulman KL, and Zero-Variance Collapse

`[T3 Experiment · Sim and Stub]` | `python3 scripts/omni_lab.py run E13-01 --trace` | Stub: `check E13-01`

**Problem**: Consider four 3-token rollouts with rewards `[1, 1, 0, 0]`, old/ref log-probs `-2.0 / -2.05`, new offsets `[0.10, 0.05, 0]`, `[0.25, 0, 0]`, `[-0.10, 0, 0]`, `[-0.30, 0, 0]`, $\varepsilon_{\mathrm{clip}} = 0.2$, and $\beta_{\mathrm{KL}} = 0.04$. Using [§25.3](../chapters_en/25_audio-online-rl-optimizers.md#sec-25-3) Eqs. `(25-8)`–`(25-10)`, compute advantages, objective, clip fraction, all-tie gradient, and $G = 8$ collapse rate.

$$
P_{\mathrm{collapse}}(p, G) = p^G + (1 - p)^G, \qquad \hat{A}_j = \frac{R_j - \mu_R}{\sigma_R} \tag{S25-2}
$$

Here, $p$ denotes per-rollout pass probability, $G$ denotes group size, and $\mu_R$ and $\sigma_R$ denote group mean and population standard deviation (`ddof = 0`).

<details><summary>Detailed Solution and Numerical Verification</summary>

1. Group advantages are $\hat{\mathbf{A}} = [+1, +1, -1, -1]$, clip fraction is `2/12 = 16.67%`, objective equals $J = \mathbf{0.053966}$, and mean $k_3 = \mathbf{0.008356}$.
2. On all-tie groups, pure surrogate gradient is **`0.0`** (with KL $L_2$ norm **`0.0014741571`**). At $G = 8$, collapse hits **`66.34%`** for $p = 0.05 / 0.95$ versus **`0.78%`** at $p = 0.50$.

</details>

**Common Pitfall**: Once easy prompts reach `95%` pass rate, two-thirds of $G = 8$ groups spin with zero variance; switch to dynamic oversampling and filtering.

<a id="e25-04"></a>

### E25-04 · WER-Only Reward Hacking in Audio RL and Composite Prosody Guardrails

`[T3 Experiment · Zero-GPU Sim]` | `python3 scripts/omni_lab.py run E13-02 --trace`

**Problem**: Starting from `(0.10, 0)` (initial WER `17.73%`), run 90 steps at step size `0.45` comparing weak-KL WER-only optimization ($w_{\mathrm{pro}} = 0, \beta_{\mathrm{KL}} = 0.001$) against a composite prosody-plus-KL guardrail ($w_{\mathrm{pro}} = 0.8, \beta_{\mathrm{KL}} = 0.025$). Compare final WER, drawl intensity, and naturalness drawdown.

<details><summary>Detailed Solution and Numerical Verification</summary>

WER-only optimization lowers WER to **`2.87%`**, but drawl rises to `1.848` and simulated naturalness drops `-0.8816` from its `4.1488` peak down to **`3.2672`**. The composite guardrail holds WER at **`4.36%`**, suppresses drawl to `0.178`, and raises naturalness steadily to **`4.4080`**.

</details>

**Common Pitfall**: Driving audio RL on WER alone encourages slow, hyper-enunciated chanting that games the ASR verifier while ruining naturalness.

<a id="e25-05"></a>

### E25-05 · GSPO Sequence-Level Importance Ratio Against MoE Routing Jitter

`[T3 Experiment · Zero-GPU Sim]` | `python3 scripts/omni_lab.py run E13-03 --trace`

**Problem**: Using Eqs. `(25-13)`–`(25-14)`, compare GRPO and GSPO on a 4-token hand example with offsets `[+1.20, -1.20, 0.0002, 0.0002]` and on a 40-batch $G = 8, L = 128$ sparse MoE simulation (`10%` expert flips, $\varepsilon_{\mathrm{GSPO}} = 4 \times 10^{-4}$).

$$
s_j(\theta) = \exp\!\left(\frac{1}{L_j}\sum_{t=1}^{L_j} \ln\frac{\pi_\theta(y_{j,t} \mid x, y_{j,<t})}{\pi_{\mathrm{old}}(y_{j,t} \mid x, y_{j,<t})}\right) \tag{S25-3}
$$

Here, $L_j$ denotes sequence length and $s_j(\theta)$ denotes the sequence-level geometric-mean importance ratio.

<details><summary>Detailed Solution and Numerical Verification</summary>

In the hand example, token-1 ratio spikes to `3.3201` whereas the GSPO geometric mean stays **`1.0001`**. Across the 128-token MoE simulation, GRPO suffers `0.9761` std and a `63.69` spike, while GSPO compresses std **`32.8×`** to **`0.029723`** and peak ratio to **`1.120405`** (`55.94%` clipped).

</details>

**Common Pitfall**: Sparse MoE expert flips amplify into extreme token-level ratio spikes under GRPO; switch to sequence-level GSPO for stable MoE RL.

<a id="e25-06"></a>

### E25-06 · DiffRO Straight-Through Gumbel-Softmax Analytic Gradients and Temperature Trade-Off

`[T3 Experiment · Zero-GPU Sim]` | `python3 scripts/omni_lab.py run E13-04 --trace`

**Problem**: On the $V = 6, D = 4, \beta_{\mathrm{KL}} = 0.1$ benchmark, verify soft-branch analytic gradient precision at $T_g = 0.8$, then compare REINFORCE (variance `0.51733`) against soft and straight-through (ST) estimators across $T_g \in \{0.1, 0.3, 0.5, 1.0, 2.0, 4.0\}$.

<details><summary>Detailed Solution and Numerical Verification</summary>

Soft-branch analytic gradients match finite differences to **`1.03e-10`** at $T_g = 0.8$. At $T_g = 0.1$, soft/ST variance explodes to `5.70 / 12.08`. At the $T_g = 1.0$ sweet spot, soft/ST variances drop to **`0.10128`** (`5.11×`) and **`0.39613`** (`1.31×`, cosine `0.9707`), while $T_g = 2.0$ compresses ST variance by **`5.95×`**.

</details>

**Common Pitfall**: Temperatures below $T_g = 0.1$ trigger $O(1/T_g)$ variance blow-up that destabilizes straight-through updates.

<a id="e25-07"></a>

### E25-07 · 7B Dense and 30B-A3B MoE BF16 Distributed VRAM Ledger

`[T4 System · Hand-Calc and Verify]` | `python3 scripts/omni_lab.py run E13-07 --trace`

**Problem**: Using [§25.6](../chapters_en/25_audio-online-rl-optimizers.md#sec-25-6) Eq. `(25-19)` (`16 B/param` plus checkpointed activations) in `GiB`, compute per-GPU VRAM for 7B dense under 1-GPU ZeRO-0, 4-GPU ZeRO-2/3, and 1-GPU `1.5%` LoRA, plus 30B-A3B MoE (`88%` expert weights) on 8 GPUs with `EP = 4` and ZeRO-2.

<details><summary>Detailed Solution and Numerical Verification</summary>

7B dense static state (`112.0 GB` decimal = `104.31 GiB`) plus `3.06 GiB` activations yields **`107.37 GiB`** on 1-GPU ZeRO-0, **`38.92 GiB`** on 4-GPU ZeRO-2, **`29.14 GiB`** on 4-GPU ZeRO-3, and **`17.47 GiB`** with `1.5%` LoRA. 30B-A3B on 8 GPUs takes **`87.53 GiB`** per card; sharding non-expert parameters across all 8 GPUs saves roughly **`17.6 GiB`** more.

</details>

**Common Pitfall**: Avoid ZeRO-3 when jointly training Talker audio heads with conditional control flow, because mismatched execution branches can deadlock cross-GPU `AllGather` collectives.

<a id="e25-08"></a>

### E25-08 · Finite-Difference Check of Schulman $k_3$ KL Autograd Direction

`[T2 Derivation · V3 Kernel Run]` | `python3 scripts/omni_lab.py run V3-E25-08 --trace`

**Problem**: Following [§25.2](../chapters_en/25_audio-online-rl-optimizers.md#sec-25-2) Eqs. `(25-5)`–`(25-7)` with $p = [0.75, 0.25]$ and $q = [0.5, 0.5]$, run [`g35_six_rlvr_kl_k3.py`](../codes/kernels/g35_six_rlvr_kl_k3.py) to verify direction splitting across direct `k3` autograd, stop-gradient surrogate, and the full Leibniz expansion.

$$
k_3(r) = (r - 1) - \ln r, \qquad \mathbb{E}_{y \sim \operatorname{sg}[\pi_\theta]}\!\bigl[\nabla_\theta k_3(r)\bigr] = \nabla_\theta D_{\mathrm{KL}}(\pi_{\mathrm{ref}} \,\|\, \pi_\theta) \tag{S25-4}
$$

Here, $r = \pi_{\mathrm{ref}} / \pi_\theta$ denotes the policy probability ratio and $\operatorname{sg}[\cdot]$ denotes the stop-gradient operator.

<details><summary>Detailed Solution and Numerical Verification</summary>

Direct `k3` autograd yields **`+0.250000`** matching Forward KL (error `3.4944e-11`), the stop-gradient surrogate yields **`+0.205990`** matching Reverse KL (error `3.3154e-11`), and the full Leibniz identity matches within **`3.6623e-11`** (`direction_split_verified = True`).

</details>

**Common Pitfall**: Subtracting an un-detached $k_3$ inside the advantage mixes pathwise and score-function derivatives, causing gradient conflict or sign reversal.

<a id="e25-09"></a>

### E25-09 · Six Critic-Free RLVR Optimizers and SAPO Derivative Checkpoints

`[T3 Experiment · V3 Kernel Run]` | `python3 scripts/omni_lab.py run V3-E25-09 --trace`

**Problem**: Using [§25.4](../chapters_en/25_audio-online-rl-optimizers.md#sec-25-4) Eqs. `(25-15)`–`(25-16)`, compute exact SAPO derivatives $f'(\rho)$ at $\rho \in \{1, 1 + \ln 3, 1 + \ln 7\}$ ($\tau_{\mathrm{sapo}} = 1.0$) and compare backpropagated gradients across all six optimizers at out-of-band $\rho = 1.5$.

$$
f'(\rho) = 4\,s\,(1 - s), \qquad s = \sigma_{\mathrm{sig}}\!\bigl(\tau_{\mathrm{sapo}}(\rho - 1)\bigr) \tag{S25-5}
$$

Here, $\rho$ denotes the importance ratio, $\tau_{\mathrm{sapo}}$ denotes the smooth decay temperature, and $f'(\rho)$ denotes the continuous gating derivative.

<details><summary>Detailed Solution and Numerical Verification</summary>

1. Exact checkpoint derivatives equal **`[1.0, 0.75, 0.4375]`** ($1, 3/4, 7/16$) with finite-difference error **`1.0483e-10`**.
2. At $\rho = 1.5$, all four hard-clipped methods (`grpo / dapo / dr_grpo / gspo`) drop to exact **`0.0`**, whereas smooth methods preserve nonzero exploration gradients (`cispo = 0.134924`, `sapo = 0.148629`).

</details>

**Common Pitfall**: Hard clipping zeros out gradients on out-of-band self-reflection tokens, whereas CISPO and SAPO preserve smooth exploration signal.

<a id="e25-10"></a>

### E25-10 · Three-Distribution Off-Policy Drift and Capped IS Correction

`[T2 Derivation · V3 Analytic Audit]` | `python3 scripts/omni_lab.py run V3-E25-10 --trace`

**Problem**: Given $\pi_\theta = 0.4$, $\pi_{\mathrm{old}} = 0.2$, and $\pi_{\mathrm{beh}} = 0.1$, apply [§25.5](../chapters_en/25_audio-online-rl-optimizers.md#sec-25-5) Eq. `(25-17)` to compute the naive ratio, true off-policy ratio, underestimation factor, and capped IS ratio at $C_{\mathrm{is}} = 1.5$.

$$
\rho_{\mathrm{true}} = \frac{\pi_\theta}{\pi_{\mathrm{old}}} \cdot \frac{\pi_{\mathrm{old}}}{\pi_{\mathrm{beh}}}, \qquad \rho_{\mathrm{capped}} = \rho_{\mathrm{naive}} \cdot \min(w_{\mathrm{stale}}, C_{\mathrm{is}}) \tag{S25-6}
$$

Here, $\pi_{\mathrm{beh}}$ denotes the rollout engine behavior policy, $w_{\mathrm{stale}}$ denotes the train-vs.-inference mismatch ratio, and $C_{\mathrm{is}}$ denotes the importance-sampling cap.

<details><summary>Detailed Solution and Numerical Verification</summary>

The naive ratio **`2.00`** underestimates the true off-policy ratio **`4.00`** by **`2.0×`**. Capping the mismatch weight `2.0` at $C_{\mathrm{is}} = 1.5$ yields a corrected ratio of **`3.0`**.

</details>

**Common Pitfall**: Async rollout workers must log actual `rollout_logprob`; recomputing $\pi_{\mathrm{old}}$ on the trainer hides quantization and kernel drift.

<a id="e25-11"></a>

### E25-11 · DAPO Dynamic Oversampling Filter and Dr.GRPO Length Debiasing

`[T3 Experiment · V3 Kernel Run]` | `python3 scripts/omni_lab.py run V3-E25-11 --trace`

**Problem**: Following Eqs. `(25-10)`–`(25-12)`, verify DAPO all-correct group dropping, effective retention and oversampling factor at $p = 0.8, G = 8$, and per-token gradient ratio between a short correct answer (48 tokens) and a long wrong answer (320 tokens) under GRPO vs. Dr.GRPO.

$$
U_{\mathrm{eff}}(p, G) = 1 - p^G - (1 - p)^G, \qquad M_{\mathrm{over}} = \frac{1}{U_{\mathrm{eff}}(p, G)} \tag{S25-7}
$$

Here, $U_{\mathrm{eff}}$ denotes the non-tie effective group retention rate and $M_{\mathrm{over}}$ denotes the dynamic oversampling multiplier.

<details><summary>Detailed Solution and Numerical Verification</summary>

All-correct groups drop automatically (`tie_group_dropped = True`). Retention is **`0.832225`** with oversampling multiplier **`1.201598×`**. GRPO shrinks the long-wrong per-token gradient ratio to **`0.1500`**, while Dr.GRPO restores exact **`1.0000`** parity.

</details>

**Common Pitfall**: Standard GRPO per-sequence averaging mathematically rewards wrong answers for padding extra tokens to dilute penalties; switch to a fixed denominator $C_{\max}$.

<a id="e25-12"></a>

### E25-12 · GSPO Geometric-Mean Ratio and $\varepsilon = 4 \times 10^{-4}$ Narrow Clipping

`[T2 Derivation · V3 Kernel Run]` | `python3 scripts/omni_lab.py run V3-E25-12 --trace`

**Problem**: On 10-token rollouts with rewards `[1, 0]`, apply Eqs. `(25-13)`–`(25-14)` to check GSPO clipping under default narrow band `4e-4` at mean log-prob shifts `+1e-3` and `+2e-4`.

$$
\frac{\pi_\theta(y_j \mid x)}{\pi_{\mathrm{old}}(y_j \mid x)} = \bigl(s_j(\theta)\bigr)^{L_j} \le (1 + \varepsilon_{\mathrm{GSPO}})^{L_j} \tag{S25-8}
$$

Here, $s_j(\theta)$ denotes the geometric-mean ratio, $\varepsilon_{\mathrm{GSPO}} = 4 \times 10^{-4}$ denotes the narrow clipping threshold, and $L_j$ denotes rollout length.

<details><summary>Detailed Solution and Numerical Verification</summary>

Default bounds are `[0.0004, 0.0004]`. At shift `+1e-3`, $s_j = \mathbf{1.001001} > 1.0004$ clips gradient to exact **`0.0`**. At shift `+2e-4`, $s_j = \mathbf{1.0002} \le 1.0004$ preserves an active gradient of **`0.05001`**.

</details>

**Common Pitfall**: Copying token-level `0.20` clip thresholds into sequence-level GSPO breaks the trust region once raised to the $L$-th power.

---

## Supplementary Notes for Chapter-End Prompts

- **[`q-e25-01`](../chapters_en/25_audio-online-rl-optimizers.md#q-e25-01) (Zero-Variance Table and Baseline Unbiasedness)**: Evaluating $P_{\mathrm{collapse}} = p^G + (1 - p)^G$ at $G = 4/8/16$ gives `12.50% / 0.78% / 0.003%` for $p = 0.50$, `41.12% / 16.78% / 2.81%` for $p = 0.80$, and `81.45% / 66.34% / 44.01%` for $p = 0.95$. Because any action-independent baseline obeys $\mathbb{E}_{y\sim\pi_\theta}[b(x)\nabla_\theta\ln\pi_\theta(y\mid x)] = b(x)\nabla_\theta\sum_y\pi_\theta(y\mid x) = 0$, subtracting $b(x)$ leaves expected policy gradients strictly unbiased.
- **[`q-e25-02`](../chapters_en/25_audio-online-rl-optimizers.md#q-e25-02) (`G35` $\pi_\theta = [0.9, 0.1]$ Direction Split and `.detach()` Trap)**: At $\pi_\theta = [0.9, 0.1]$ and $\pi_{\mathrm{ref}} = [0.5, 0.5]$, differentiating `k3` directly with respect to logit $z$ yields Forward KL gradient $p_1 - q_1 = \mathbf{0.4000}$, while true Reverse KL gradient is $p_1 p_2\ln\frac{p_1 q_2}{p_2 q_1} = 0.09\ln 9 \approx \mathbf{0.1978}$—a **`2.02×`** (`2.0228×`) overshoot. Subtracting un-detached `k3` inside $A - \beta k_3$ lets autograd differentiate `k3` directly against the score-function term, risking sign reversal or KL blow-up.
- **[`q-e25-03`](../chapters_en/25_audio-online-rl-optimizers.md#q-e25-03) (`L = [2, 2, 2, 8]` Three-Optimizer Length-Bias Audit)**: With rewards `R = [1, 1, 0, 0]` and $C_{\max} = 8$, GRPO assigns **`-0.1250`** per token to the short wrong rollout versus **`-0.03125`** to the long wrong rollout (both totaling **`-0.2500`** per sequence). DAPO normalizes by group total `14`, assigning **`-0.0714`** (`-1/14`) per token and **`-0.1429 / -0.5714`** (`4×`) per sequence. Dr. GRPO removes standard-deviation division with fixed denominator $G C_{\max} = 32$, assigning **`-0.015625`** (`-1/64`) per token and **`-0.03125 / -0.1250`** (`4×`) per sequence, matching `g35` exactly.
- **[`q-e25-04`](../chapters_en/25_audio-online-rl-optimizers.md#q-e25-04) (GSPO Cancellation and `L = 250` Narrow-Window Scaling)**: Adjacent log-offsets `+1.5` and `-1.5` cancel exactly under geometric averaging at $\exp(0) = \mathbf{1.0}$, whereas arithmetic averaging inflates the ratio to $(e^{1.5} + e^{-1.5})/2 \approx \mathbf{2.352}$. Over a `250`-token chain of thought, $\varepsilon_{\mathrm{GSPO}} = 4 \times 10^{-4}$ bounds the sequence ratio at $(1 + 4\times 10^{-4})^{250} \approx \mathbf{1.105}$, while misusing `0.20` explodes to $1.20^{250} \approx \mathbf{6.24 \times 10^{19}}$.
- **[`q-e25-05`](../chapters_en/25_audio-online-rl-optimizers.md#q-e25-05) (CISPO vs. SAPO at $\rho = 1 + \ln 7$)**: At $\hat{A} = +1$ and $\tau_{\mathrm{sapo}}^+ = 1.0$, hard-clipped GRPO and DAPO give **`0.0`**. CISPO clamps the stop-gradient weight to the upper bound while retaining the log-prob gradient at coefficient **`1.28`**. SAPO's smooth gate derivative $f'(\rho) = 7/16 = \mathbf{0.4375}$ multiplies the chain factor $\rho$ for a net $\ln\pi_\theta$ coefficient of $\rho f'(\rho) = (1 + \ln 7) \times 0.4375 \approx \mathbf{1.2888}$. Setting $\tau_{\mathrm{sapo}}^- > \tau_{\mathrm{sapo}}^+$ decays out-of-band negative-advantage pushes faster to prevent over-suppressing tokens into distribution collapse.
- **[`q-e25-06`](../chapters_en/25_audio-online-rl-optimizers.md#q-e25-06) (`G = 8` Single-GPU VRAM Audit and $\eta_{\mathrm{drift}}$ Alarm)**: Doubling `G = 4` to `G = 8` (`L = 2048`) via Eq. `(25-18)` keeps frozen base plus LoRA at `16.50 GiB`, doubles KV to **`0.88 GiB`**, doubles checkpointed activations to **`4.92–8.80 GiB`**, and doubles one FP32 logits buffer to **`9.28 GiB`**. Unchunked forward/backward uses `2–3` buffers (`18.56–27.84 GiB`), bringing total peak with counterfactual forward and `6.00–8.00 GiB` allocator overhead to **`46.86–62.02 GiB`** (still under `80 GiB` with tighter headroom); Chunked Log-Softmax caps logits below `2.5 GiB` and trims total peak to **`30.80–36.67 GiB`**. Alert whenever mean $|\ln \eta_{\mathrm{drift}}|$ exceeds **`0.05`** or clipping surges, then switch to BF16 sampling or enable `[0.5, 2.0]` capped IS with at most `1`-step async lag.
