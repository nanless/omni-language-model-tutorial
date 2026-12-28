# Companion Solutions · Chapter 24 · Multimodal Supervised Fine-Tuning (SFT), Anti-Forgetting, and Offline Preference Optimization

🌐 [简体中文](../exercises/ex24_multimodal-sft-offline-preference.md) ｜ **English**

> This companion workbook belongs to Volume VII and collects pure step-by-step solutions for [Chapter 24](../chapters_en/24_multimodal-sft-offline-preference.md). It covers all **11** zero-GPU exercises (`E24-01`–`E24-11`) and maps item-by-item to the chapter-end prompts [`q-e24-01`](../chapters_en/24_multimodal-sft-offline-preference.md#q-e24-01)–[`q-e24-08`](../chapters_en/24_multimodal-sft-offline-preference.md#q-e24-08), with alternate-parameter checks detailed in the closing notes. Unified reproduction entry point: `python3 scripts/omni_lab.py run <CLI_ID> --trace`.

| ID | Difficulty and Type | CLI ID | Chapter Prompt | Core Skill |
|---|---|---|---|---|
| [`E24-01`](#e24-01) | T1 · Hand-Calc + Verify | `E12-01` | — | Temperature-scaled multi-domain mixing and dialect oversampling limit |
| [`E24-02`](#e24-02) | T1 · Verify + Stub | `E12-02` | [`q-e24-02`](../chapters_en/24_multimodal-sft-offline-preference.md#q-e24-02) | Voice-tax text-replay dynamics and Pareto knee |
| [`E24-03`](#e24-03) | T1 · Zero-GPU Sim | `E12-03` | [`q-e24-01`](../chapters_en/24_multimodal-sft-offline-preference.md#q-e24-01), [`q-e24-02`](../chapters_en/24_multimodal-sft-offline-preference.md#q-e24-02) | Head-to-head comparison of five anti-forgetting defenses |
| [`E24-04`](#e24-04) | T1 · Zero-GPU Sim | `E12-04` | — | Emilia-Pipe six-stage in-the-wild audio curation funnel |
| [`E24-05`](#e24-05) | T1 · Zero-GPU Sim | `E12-05` | — | DNSMOS threshold yield-vs.-purity Pareto sweep |
| [`E24-06`](#e24-06) | T2 · Hand-Calc + Verify | `E12-06` | [`q-e24-08`](../chapters_en/24_multimodal-sft-offline-preference.md#q-e24-08) | Multi-stream masked cross-entropy and semantic codebook up-weighting |
| [`E24-07`](#e24-07) | T2 · Hand-Calc + Verify | `E12-07` | — | Lhotse dynamic bucketing and `varlen` packing |
| [`E24-08`](#e24-08) | T2 · Hand-Calc + Stub | `E12-08` | [`q-e24-06`](../chapters_en/24_multimodal-sft-offline-preference.md#q-e24-06) | DPO analytic gradient check and audio duration sign-flip |
| [`E24-09`](#e24-09) | T2 · V3 Kernel | `V3-E24-09` | [`q-e24-03`](../chapters_en/24_multimodal-sft-offline-preference.md#q-e24-03) | `G34` MoLoRA ice-breaking gradient and zero text drift |
| [`E24-10`](#e24-10) | T3 · V3 Kernel | `V3-E24-10` | [`q-e24-04`](../chapters_en/24_multimodal-sft-offline-preference.md#q-e24-04), [`q-e24-07`](../chapters_en/24_multimodal-sft-offline-preference.md#q-e24-07) | `labels = -100` isolation and four offline preference FD checks |
| [`E24-11`](#e24-11) | T4 · V3 VRAM Audit | `V3-E24-11` | [`q-e24-05`](../chapters_en/24_multimodal-sft-offline-preference.md#q-e24-05) | Single-GPU `1×A800-80GB` (`80 GiB`) full-FT vs. MoLoRA VRAM audit |

<a id="e24-01"></a>

### E24-01 · Temperature-Scaled Multi-Domain Mixing and Scarce-Dialect Oversampling Limit

`[T1 Warm-Up · Hand-Calc and Verify]` | `python3 scripts/omni_lab.py run E12-01 --trace`

**Problem**: (1) For two domains $N = [100, 1]$ at mixing temperature $T_{\mathrm{mix}} = 2$, compute the scarce-domain share and oversampling multiplier. (2) For four domains `2600B / 1800B / 400B / 50B` at $T_{\mathrm{mix}} \in \{1, 2, 5\}$, find dialect share and multiplier, plus the $L_1$ distance to uniform at $T_{\mathrm{mix}} = 1000$.

$$
p_i(T_{\mathrm{mix}}) = \frac{N_i^{1 / T_{\mathrm{mix}}}}{\sum_{j=1}^{M} N_j^{1 / T_{\mathrm{mix}}}}, \qquad \kappa_i(T_{\mathrm{mix}}) = \frac{p_i(T_{\mathrm{mix}})}{p_i(1)} \tag{S24-1}
$$

Here, $N_i$ denotes token volume in domain $i$, $T_{\mathrm{mix}}$ denotes mixing temperature, and $\kappa_i$ denotes the oversampling multiplier relative to natural corpus proportions.

<details><summary>Detailed Solution and Numerical Verification</summary>

1. In the two-domain case at $T_{\mathrm{mix}} = 2$, the scarce share equals `1/11 = 0.090909` with an oversampling multiplier of **`9.181818×`**.
2. Across the four domains, dialect share climbs through `1.031%` (`1.0000×`), **`5.869%`** (**`5.6926×`**), and **`14.777%`** (**`14.3336×`**). At $T_{\mathrm{mix}} = 1000$, the $L_1$ error to uniform shrinks to **`0.001364`**.

</details>

**Common Pitfall**: Raising mixing temperature above `3.0` frequently repeats scarce dialects more than four epochs and triggers memorization.

<a id="e24-02"></a>

### E24-02 · Voice-Tax Text-Replay Dynamics and the Pareto Knee

`[T1 Warm-Up · Verify and Stub]` | `python3 scripts/omni_lab.py run E12-02 --trace` | Stub: `check E12-02`

**Problem**: Given base text accuracy `0.78`, forgetting floor `0.30`, audio ceiling `0.86`, rates $\gamma_f = 0.0024, \gamma_r = 0.0060, \gamma_a = 0.0048$, and $S = 1000$ steps, evaluate text and audio accuracies at $\rho \in \{0, 0.50, 1.0\}$. Then sweep a fine grid to locate the optimal bimodal harmonic-mean replay ratio $\rho^*$.

$$
H_{\mathrm{bi}}(\rho) = \frac{2\,\mathrm{Acc}_{\mathrm{txt}}(\rho)\,\mathrm{Acc}_{\mathrm{aud}}(\rho)}{\mathrm{Acc}_{\mathrm{txt}}(\rho) + \mathrm{Acc}_{\mathrm{aud}}(\rho)} \tag{S24-2}
$$

Here, $\rho$ denotes the pure-text replay share, $\mathrm{Acc}_{\mathrm{txt}}$ and $\mathrm{Acc}_{\mathrm{aud}}$ denote text and audio accuracies, and $H_{\mathrm{bi}}$ denotes their harmonic mean.

<details><summary>Detailed Solution and Numerical Verification</summary>

1. At $\rho = 0$, text accuracy falls to **`0.3435`** (`-0.4365`) while audio reaches `0.8529`. At $\rho = 0.50$, text holds **`0.6449`** and audio reaches **`0.7820`**. At $\rho = 1.0$, text stays `0.7800` while audio stays `0.0000`.
2. The fine-grid knee sits at $\rho^* = \mathbf{0.55}$ with a peak harmonic mean of **`0.7086`**.

</details>

**Common Pitfall**: Monitoring only audio training loss without pure-text regression probes lets general reasoning erode silently during early steps.

<a id="e24-03"></a>

### E24-03 · Head-to-Head Quantitative Comparison of Five Anti-Forgetting Defenses

`[T1 Warm-Up · Zero-GPU Sim]` | `python3 scripts/omni_lab.py run E12-03 --trace`

**Problem**: Following [§24.1](../chapters_en/24_multimodal-sft-offline-preference.md#sec-24-1) Eqs. `(24-1)`–`(24-2)`, compare five methods on 160 bimodal 8-dim 4-class examples: naive full-parameter SFT, `50%` text replay, SALMONN activation tuning, frozen-backbone MoLoRA, and self-generated forward-KL distillation.

<details><summary>Detailed Solution and Numerical Verification</summary>

Text/audio accuracies read `0.6750 / 0.7937` for naive full-FT, `0.8438 / 0.6813` for `50%` replay, and `0.7688 / 0.7438` for SALMONN. MoLoRA delivers **`1.0000 / 0.7375`** with exact **`0.0`** text KL drift, while self-generated forward-KL distillation reaches **`1.0000 / 0.8438`** (cross-modal KL **`0.0774`**).

</details>

**Common Pitfall**: Running multi-epoch full-parameter fine-tuning on small speech sets severely damages the base LLM; start with frozen-backbone isolation or self-distillation.

<a id="e24-04"></a>

### E24-04 · Emilia-Pipe Six-Stage In-the-Wild Audio Curation Audit

`[T1 Warm-Up · Zero-GPU Sim]` | `python3 scripts/omni_lab.py run E12-04 --trace`

**Problem**: Pass 4,000 candidate clips (`15.22 h`) through the six-stage filter (purity `>= 0.80`, duration `3–30 s`, `WER <= 25%`, `DNSMOS >= 3.0`, `SNR >= 10 dB`) and verify surviving duration, clean purity, contamination rate, mean DNSMOS, and mean WER.

<details><summary>Detailed Solution and Numerical Verification</summary>

Duration narrows to **`5.52 h`** (**`36.24%`** retention). Clean purity rises from `50.80%` to **`98.57%`**, cutting contamination to **`1.43%`**. Mean DNSMOS improves from `2.932` to **`3.598`**, with surviving mean WER at **`9.54%`**.

</details>

**Common Pitfall**: Scoring DNSMOS before front-end source separation falsely discards clean speech whenever background music is present.

<a id="e24-05"></a>

### E24-05 · DNSMOS Threshold Yield-vs.-Purity Pareto Sweep

`[T1 Warm-Up · Zero-GPU Sim]` | `python3 scripts/omni_lab.py run E12-05 --trace`

**Problem**: On the same corpus as `E24-04`, sweep the DNSMOS cutoff across `2.0 / 2.5 / 3.0 / 3.5 / 4.0`, compare retention, purity, and mean score, and identify the Pareto knee.

<details><summary>Detailed Solution and Numerical Verification</summary>

Retention / purity / mean DNSMOS across the five cutoffs are: `2.0` → `40.11% / 93.03% / 3.520`; `2.5` → `39.76% / 93.89% / 3.531`; **`3.0` → `36.24% / 98.57% / 3.598`** (Pareto knee); `3.5` → `21.65% / 100.00% / 3.806`; `4.0` → **`4.15% / 100.00% / 4.155`**.

</details>

**Common Pitfall**: Pushing the cutoff to `3.5+` buys minimal purity gain while sacrificing nearly forty percent of usable hours and expressive prosody.

<a id="e24-06"></a>

### E24-06 · Multi-Stream Masked Cross-Entropy: Moshi Down-Weighting and MiMo Stage Switch

`[T2 Derivation · Hand-Calc and Verify]` | `python3 scripts/omni_lab.py run E12-06 --trace`

**Problem**: Following [§24.6](../chapters_en/24_multimodal-sft-offline-preference.md#sec-24-6) Eq. `(24-14)` for an 8-codebook model, down-weight `50%` text `<PAD>` tokens by `0.5`, set layer-1 semantic weight $\alpha_{\mathrm{sem}} = 10.0$, and keep the 7 acoustic layers at $\alpha_{\mathrm{aco}} = 1.0$. Compare Stage 1 vs. Stage 2 and weighted vs. equal-weight audio losses.

$$
w_{\mathrm{sem}} = \frac{\alpha_{\mathrm{sem}}}{\alpha_{\mathrm{sem}} + (Q - 1)\,\alpha_{\mathrm{aco}}} \tag{S24-3}
$$

Here, $\alpha_{\mathrm{sem}}$ and $\alpha_{\mathrm{aco}}$ denote semantic and residual codebook loss weights, $Q = 8$ denotes total codebooks, and $w_{\mathrm{sem}}$ denotes semantic gradient share.

<details><summary>Detailed Solution and Numerical Verification</summary>

Stage 1 gives text loss **`3.7085`** and audio loss **`0.0`**. Stage 2 assigns semantic share $10/17 = \mathbf{58.82\%}$, producing weighted audio loss **`3.72934`** (versus equal-weight **`4.50774`**) and joint loss **`3.72846`**.

</details>

**Common Pitfall**: Equal weights across 8 codebooks let 7 acoustic residual layers consume `87.5%` of audio gradient, yielding crisp acoustics with garbled semantics.

<a id="e24-07"></a>

### E24-07 · Lhotse Dynamic Bucketing and FlashAttention `varlen` Packing

`[T2 Derivation · Hand-Calc and Verify]` | `python3 scripts/omni_lab.py run E12-07 --trace`

**Problem**: On 512 heavy-tailed clips spanning `1–45 s`, compare fixed 16-clip padded batches, Lhotse 8-bucket dynamic batching, and FlashAttention `varlen` packing in padding waste, speedup, and cross-sample leakage.

<details><summary>Detailed Solution and Numerical Verification</summary>

Fixed batching wastes **`68.49%`** of tokens. Lhotse 8-bucket batching cuts waste to **`20.21%`** (**`3.87×`** speedup), and `varlen` packing drives waste down to **`0.90%`** (`99.10%` utilization, **`6.53×`** speedup) with exact **`0.0`** cross-sample attention weight.

</details>

**Common Pitfall**: Rectangular batching on wide-duration speech wastes over two-thirds of GPU compute on padding tokens.

<a id="e24-08"></a>

### E24-08 · DPO Analytic Gradient Verification and Audio Duration Sign-Flip Trap

`[T2 Derivation · Hand-Calc and Stub]` | `python3 scripts/omni_lab.py run E12-08 --trace` | Stub: `check E12-08`

**Problem**: Using [§24.5](../chapters_en/24_multimodal-sft-offline-preference.md#sec-24-5) Eqs. `(24-8)`–`(24-9)`: (1) for $\beta_{\mathrm{DPO}} = 0.2$, current `(-10, -14)`, and reference `(-12, -13)`, compute margin, loss, and gradient; (2) for a 2:1 duration pair (160 tokens at `-1.10 / -1.02` mean vs. 80 tokens at `-1.35 / -1.42` mean, $\beta = 0.1$), compute total log-likelihoods and mismatched-reference margin.

$$
\Delta_{\mathrm{DPO}} = \beta_{\mathrm{DPO}}\!\left[\ln\frac{\pi_\theta(y_w)}{\pi_{\mathrm{ref}}(y_w)} - \ln\frac{\pi_\theta(y_l)}{\pi_{\mathrm{ref}}(y_l)}\right], \qquad \frac{\partial \mathcal{L}_{\mathrm{DPO}}}{\partial \ln\pi_\theta(y_w)} = -\beta_{\mathrm{DPO}}\,\sigma_{\mathrm{sig}}(-\Delta_{\mathrm{DPO}}) \tag{S24-4}
$$

Here, $\beta_{\mathrm{DPO}}$ denotes the KL deviation scale, $y_w$ and $y_l$ denote preferred and rejected responses, and $\sigma_{\mathrm{sig}}$ denotes the sigmoid function.

<details><summary>Detailed Solution and Numerical Verification</summary>

1. The base case gives $\Delta_{\mathrm{DPO}} = \mathbf{0.600000}$, loss **`0.437488`**, and gradient **`-0.070869`** (FD error **`7.18e-11`**). At equal policy and reference log-probs, loss equals exact $\ln 2 = \mathbf{0.693147}$.
2. On the 2:1 duration pair, the longer winner sums to `-176.0` below the shorter loser `-108.0`, flipping the mismatched-reference margin to **`-1.84`** with partial derivatives **`-0.086295 / +0.086295`**.

</details>

**Common Pitfall**: Unnormalized DPO on variable-length audio systematically favors shorter clips, compressing natural pauses into rushed robotic delivery.

<a id="e24-09"></a>

### E24-09 · MoLoRA Asymmetric Zero-Init Ice-Breaking and Zero Pure-Text Drift

`[T2 Derivation · V3 Kernel Run]` | `python3 scripts/omni_lab.py run V3-E24-09 --trace`

**Problem**: Following [§24.2](../chapters_en/24_multimodal-sft-offline-preference.md#sec-24-2) Eqs. `(24-3)`–`(24-4)`, set $d = 2, r = 1, \alpha = 2$, $\mathbf{A}_0 = [1, 0]$, $\mathbf{B}_0 = [0, 0]^\top$, audio input `[1, 0]`, upstream gradient `[1, -1]`, and $\eta = 0.1$. Hand-compute the first two ice-breaking gradient steps and verify zero text drift via [`g34_lora_molora_routing.py`](../codes/kernels/g34_lora_molora_routing.py).

$$
\frac{\partial \mathcal{L}}{\partial \mathbf{B}} = \frac{\alpha}{r}\,\mathbf{g}_{\mathrm{aud}}\,(\mathbf{A}\mathbf{x}_{\mathrm{aud}})^\top, \qquad \frac{\partial \mathcal{L}}{\partial \mathbf{A}} = \frac{\alpha}{r}\,(\mathbf{B}^\top \mathbf{g}_{\mathrm{aud}})\,\mathbf{x}_{\mathrm{aud}}^\top \tag{S24-5}
$$

Here, $\alpha / r$ denotes the low-rank scaling factor, while $\mathbf{g}_{\mathrm{aud}}$ and $\mathbf{x}_{\mathrm{aud}}$ denote audio-position upstream gradients and activations after gating pure-text positions to zero.

<details><summary>Detailed Solution and Numerical Verification</summary>

At step 0, $\Delta \mathbf{h}$ norm and $\partial\mathcal{L}/\partial\mathbf{A}$ norm are both `0.0`, while $\partial\mathcal{L}/\partial\mathbf{B} = \mathbf{[2.0, -2.0]^\top}$ is nonzero. After one update, step-1 $\partial\mathcal{L}/\partial\mathbf{A}$ norm breaks the ice at **`0.8000`**, and maximum pure-text drift remains exact **`0.0`**.

</details>

**Common Pitfall**: Zero-initializing both $\mathbf{A}$ and $\mathbf{B}$ zeros out both step-0 gradients simultaneously, locking the adapter at a saddle point.

<a id="e24-10"></a>

### E24-10 · `labels = -100` Gradient Isolation and Four Offline Preference Checks

`[T3 Experiment · V3 Kernel Run]` | `python3 scripts/omni_lab.py run V3-E24-10 --trace`

**Problem**: Following Eqs. `(24-6)` and `(24-11)`–`(24-12)`, verify: (1) ignored-position gradient norm and masked cross-entropy for `labels = [-100, -100, 2, 0]`; (2) ORPO odds ratio, all four preference losses, and finite-difference accuracy for $p_w = 0.5, p_l = 0.2$ (reference `0.4 / 0.3`, $\beta = 0.1$).

$$
\mathrm{OR}_\theta(y_w, y_l) = \frac{p_w / (1 - p_w)}{p_l / (1 - p_l)} \tag{S24-6}
$$

Here, $p_w$ and $p_l$ denote length-averaged token probabilities for the preferred and rejected responses, and $\mathrm{OR}_\theta$ denotes the reference-free odds ratio.

<details><summary>Detailed Solution and Numerical Verification</summary>

1. Ignored positions carry exact **`0.0`** gradient norm, with `masked_ce_loss = 0.420472`.
2. `orpo_odds_ratio = 4.0`. The four losses evaluate to `dpo_nll = 0.80084`, `simpo = 0.918035`, `kto = 0.492143`, and `orpo = 0.715462`, with central FD maximum error **`1.8291e-11`**.

</details>

**Common Pitfall**: Setting `labels = -100` masks cross-entropy loss gradients only and does not block forward attention—never confuse it with `attention_mask = 0`.

<a id="e24-11"></a>

### E24-11 · Single-GPU A800 (`80 GiB`) BF16 Full-FT vs. MoLoRA VRAM Audit

`[T4 System · V3 VRAM Audit]` | `python3 scripts/omni_lab.py run V3-E24-11 --trace`

**Problem**: On `1×A800-80GB` (`80.0 GiB` VRAM, `sm_80` BF16), apply [§24.4](../chapters_en/24_multimodal-sft-offline-preference.md#sec-24-4) Eq. `(24-7)` in strict binary `GiB` to compare 7B full-parameter AdamW (`16 B/param`) against `2%`-trainable MoLoRA with `6.0 GiB` checkpointed activations.

$$
M_{\mathrm{full}} = \frac{16 P_{\mathrm{base}}}{2^{30}}, \qquad M_{\mathrm{MoLoRA}} = \frac{2 P_{\mathrm{base}} + 16 P_{\mathrm{train}}}{2^{30}} + M_{\mathrm{act}}^{\mathrm{ckpt}} \tag{S24-7}
$$

Here, $P_{\mathrm{base}}$ and $P_{\mathrm{train}}$ denote total base and trainable parameter counts, and $M_{\mathrm{act}}^{\mathrm{ckpt}}$ denotes checkpointed activation memory in `GiB`.

<details><summary>Detailed Solution and Numerical Verification</summary>

1. 7B full-parameter static state consumes **`104.3081 GiB > 80.0 GiB`**, exceeding single-card VRAM (`full_ft_fits_single_a800 = False`).
2. `2%` MoLoRA needs `13.0385 GiB` frozen weights plus `2.0862 GiB` adapter state plus `6.0 GiB` activations = **`21.1247 GiB`**, leaving **`58.8753 GiB`** headroom on one GPU.

</details>

**Common Pitfall**: BF16 mixed-precision training stores FP32 master weights plus AdamW first and second moments, making full-FT static state `16 B/param` rather than `2 B/param`.

---

## Supplementary Notes for Chapter-End Prompts

- **[`q-e24-01`](../chapters_en/24_multimodal-sft-offline-preference.md#q-e24-01) (Asymmetric KL Mode-Covering vs. Mode-Seeking Hand-Calc)**: For teacher `[0.6, 0.3, 0.1]` and student `[0.4, 0.4, 0.2]`, Eq. `(24-1)` yields Forward KL **`0.0877`** (`0.08766`) and Reverse KL **`0.0915`** (`0.09152`). If the student pushes token 3 down to `0.001`, the third Forward KL term alone spikes to $0.1\ln 100 \approx \mathbf{0.4605}$ to enforce mode-covering, while the matching Reverse KL term is only $0.001\ln 0.01 \approx -0.0046$, barely penalizing tail dropping.
- **[`q-e24-02`](../chapters_en/24_multimodal-sft-offline-preference.md#q-e24-02) (Anti-Forgetting Plan for 600 Finance-Dialect Recordings)**: Start at Step 0 with a zero-training baseline using glossary prompts, hotword biasing, and deterministic post-processing. If errors remain, apply the five rules of §24.1: freeze the audio encoder and LLM backbone permanently, attach low-rank LoRA (`r = 8–16`, `0.3%–1%` trainable), train `1–2 epochs` at `lr = 5e-5–1e-4`, mix `1:1–1:2` general speech and pure-text finance replay, and run dual probes every `50` steps with early stop at **`0.5 pp`** text drop.
- **[`q-e24-03`](../chapters_en/24_multimodal-sft-offline-preference.md#q-e24-03) (`G34` MoLoRA Two-Step Ice-Breaking Verification)**: Given $\mathbf{A}_0 = [1, -1]$, $\mathbf{B}_0 = [0, 0]^\top$, $\mathbf{x}_1 = [3, 1]^\top$, and $\mathbf{g}_1 = [1, -2]^\top$, we obtain $\mathbf{A}_0\mathbf{x}_1 = 2$. At step 0, $\partial\mathcal{L}/\partial\mathbf{B} = 2[1, -2]^\top \cdot 2 = [4, -8]^\top$ has norm $\sqrt{80} \approx \mathbf{8.944}$ while $\partial\mathcal{L}/\partial\mathbf{A} = \mathbf{0}$. Updating to $\mathbf{B}_1 = [-0.4, 0.8]^\top$ gives $\mathbf{B}_1^\top\mathbf{g}_1 = -2.0$ and step-1 $\partial\mathcal{L}/\partial\mathbf{A} = 2(-2)[3, 1] = [-12, -4]$ with norm $\sqrt{160} \approx \mathbf{12.649}$, matching `g34` exactly.
- **[`q-e24-04`](../chapters_en/24_multimodal-sft-offline-preference.md#q-e24-04) (`labels = -100` Orthogonal Circuits and Audio-Blind Filter)**: All five segments keep `attention_mask = 1`, while only `Assistant Tool Call` and `Assistant Reply` retain true token IDs in `labels`; the other three segments, including `User Audio` and `Tool JSON`, receive `-100`. Because assistant tokens attend causally to audio keys and values, gradients flow backward through attention into the audio projector. The sample gives $\Delta_{\mathrm{blind}} = 0.88 - 0.72 = \mathbf{0.16 < 0.25}$, flagging it as text-shortcut pseudo-CoT for removal.
- **[`q-e24-05`](../chapters_en/24_multimodal-sft-offline-preference.md#q-e24-05) (`R02` Single-GPU `1×A800-80GB` Four-Account Audit)**: By Eq. `(24-7)`, `8.9B` BF16 weights take **`16.578 GiB`**, `183.24M` trainable optimizer states take **`2.730 GiB`**, and one `4096 × 152,064` FP32 logits buffer takes **`2.320 GiB`** (peak **`4.641 GiB`** when forward and backward buffers coexist). Enabling `Liger Kernel` fused cross-entropy compresses logits below `1.0 GiB`, saving roughly **`3.6–3.7 GiB`** per step.
- **[`q-e24-06`](../chapters_en/24_multimodal-sft-offline-preference.md#q-e24-06) (DPO Sign-Flip and SimPO Recovery)**: Total log-likelihood is $60 \times (-0.9) = -54.0$ for the winner versus $25 \times (-1.6) = -40.0$ for the loser, flipping the reference-matched DPO margin to **`-14.0`**. Length-normalized SimPO restores the margin to $(-0.9) - (-1.6) - 0.3 = \mathbf{+0.40}$.
- **[`q-e24-07`](../chapters_en/24_multimodal-sft-offline-preference.md#q-e24-07) (ORPO Odds Ratio and KTO Balance Band)**: At $p_w = 0.6$ and $p_l = 0.25$, the odds ratio is $\mathrm{OR}_\theta = 1.5 / (1/3) = \mathbf{4.5}$, giving penalty $-\ln\sigma(\ln 4.5) = \ln(11/9) \approx \mathbf{0.2007}$. On support logs, $\frac{\lambda_D n_D}{\lambda_U n_U} = \frac{1.0 \times 400}{1.33 \times 300} \approx \mathbf{1.0025}$, sitting squarely inside KTO's `[1, 4/3]` safe band.
- **[`q-e24-08`](../chapters_en/24_multimodal-sft-offline-preference.md#q-e24-08) (Talker Up-Weighting and Audio-Blind Troubleshooting)**: Layer-1 semantic gradient share in 8-codebook RVQ stands at **`12.50%`**, **`58.82%`**, and **`93.46%`** under equal, `10:1`, and `100:1` weighting. When loss plunges yet muted-audio accuracy matches full-audio accuracy, verify in order whether audio features were zeroed out, whether text shortcuts leaked into prompts, and whether the audio projector was accidentally frozen.
