# Appendix C: Gate-3 Advanced Mathematical Toolbox (On-Demand Proofs)

🌐 [简体中文](../chapters/23_appendix-advanced-math.md) ｜ **English**

> **Companion Handbooks & Labs**: Check [HB-03](../codes/chapters/ch00/research_en/03_training_sft_and_rl_recipes.md#sec-3-1) for distributed `verl-omni` and `ms-swift` GRPO/GSPO recipes, and [HB-05](../codes/chapters/ch00/research_en/05_exercises_audio_and_labs.md#sec-2-4) for the `appendix_c` zero-GPU verification suite. Explore flow-matching ODE bounds in [Lab 3](../assets/readme/lab/lab03_flow_matching_ode.html?lang=en), GRPO collapse and DiffRO in [Lab 5](../assets/readme/lab/lab05_grpo_diffro_alignment.html?lang=en), and Hessian mixed-precision quantization plus 3D FOA intensity in [Lab 6](../assets/readme/lab/lab06_quantization_vram_spatial.html?lang=en).

This appendix collects the Gate-3 proof library by topic. It covers post-training alignment (§23.1 → Ch 12–13), absorbing discrete diffusion and VRPO (§23.2 → Ch 17), and InfoNCE plus PSD-safe FAD (§23.3 → Ch 7–8, 15). It also covers FOA core laws bridged to Ch 18 (§23.4), queueing tail latency and CTMC turn dynamics (§23.5 → Ch 9–10, 14), and second-order Hessian KKT bit allocation (§23.6 → Ch 14). Every equation tag increases strictly monotonically under [Appendix A](21_appendix-symbols-math.md) rules `N1`–`N8`.

Run the [Gate-3 proof verifier](../codes/chapters/appendix_c/verify_gate3.py) to check all six sections independently in `0.08 s`, or pass `--exercise E23-01` (or `--exercise 23.1`) for a single section.

### Chapter Highlights Quick Index (Highlights → Equations / Figures / Experiments)

| Chapter Highlight | Equations | Figures | Experiments / Exercises |
|---|---|---|---|
| Asymmetric PPO clip, DPO partition cancel, $k_3$ KL, GSPO & DiffRO ([§23.1](#sec-23-1)) | Eq. (23-1)–Eq. (23-14) | Fig. 85 | [`E23-01`](#e23-01) |
| Absorbing discrete-diffusion ELBO cancellation & VRPO variance ([§23.2](#sec-23-2)) | Eq. (23-15)–Eq. (23-23) | Figure 23-SVG-1 | [`E23-02`](#e23-02) |
| InfoNCE ceiling, PSD-safe FAD, `SIM-r` bias & Bradley–Terry Elo ([§23.3](#sec-23-3)) | Eq. (23-24)–Eq. (23-34) | Figure 23-SVG-2 | [`E23-03`](#e23-03) |
| First-Order Ambisonics (FOA), Wigner-D rotation group & FuMa map ([§23.4](#sec-23-4)) | Eq. (23-35)–Eq. (23-42) | Figure 23-SVG-3 | [`E23-04`](#e23-04) |
| Kingman/P-K tail latency, CTMC turn generator & Hessian KKT ([§23.5](#sec-23-5), [§23.6](#sec-23-6), [§23.7](#sec-23-7)) | Eq. (23-45)–Eq. (23-60) | Fig. 86, Fig. 87, Fig. 142, Figure 23-SVG-4 | [`E23-05`](#e23-05), [`E23-06`](#e23-06) |

---

<a name="sec-23-1"></a>

## 23.1 Audio Reinforcement Learning, Preference Alignment & Straight-Through Gumbel-Softmax

This section proves the core post-training results used in [Chapter 12](12_multimodal-sft-and-preference.md) and [Chapter 13](13_audio-reinforcement-learning.md): optimal policy-gradient baselines, asymmetric PPO clipping, DPO/SimPO partition cancellation, $k_3$ KL variance reduction, GSPO ratio stabilization, and DiffRO Jacobians.

<a id="sec-23-1-4"></a>
<a name="sec-23-1-1"></a>

### 23.1.1 Optimal Policy-Gradient Baseline, PPO Clipping & DPO/SimPO Elimination

Discrete audio-token sampling is non-differentiable, and utterance rewards $r(x,y)$ such as naturalness, reasoning correctness, or turn timing arrive only at sequence end. Policy gradients rewrite discrete expectations as score-weighted log-likelihood gradients, offline preference methods eliminate the partition function via the Gibbs optimum, and DiffRO propagates gradients through Gumbel-Softmax relaxation.

**Two-action mental-math anchor**: Let $\boldsymbol{\pi} = [\frac{4}{5}, \frac{1}{5}]^\top$ and $\mathbf{r} = [2, 1]^\top$. The score vectors are $\mathbf{s}_0 = [\frac{1}{5}, -\frac{1}{5}]^\top$ and $\mathbf{s}_1 = [-\frac{4}{5}, \frac{4}{5}]^\top$, giving squared-norm ratio $\|\mathbf{s}_1\|_2^2 : \|\mathbf{s}_0\|_2^2 = 16 : 1$. Weighting rewards by squared score norm yields the optimal baseline directly by mental math: $b^* = \frac{\frac{4}{5}\cdot 2\cdot 1 + \frac{1}{5}\cdot 1\cdot 16}{\frac{4}{5}\cdot 1 + \frac{1}{5}\cdot 16} = \frac{24/5}{20/5} = \mathbf{\frac{6}{5}}$ (`1.2`, lower than mean baseline $b_{\mathrm{mean}} = \frac{9}{5} = 1.8$).

Plugging $b^*$ back in gives $(2 - \frac{6}{5})\mathbf{s}_0 = [\frac{4}{25}, -\frac{4}{25}]^\top$ for action 0 and $(1 - \frac{6}{5})\mathbf{s}_1 = [\frac{4}{25}, -\frac{4}{25}]^\top$ for action 1. Both branches produce identical gradients, reducing variance exactly to zero, whereas the mean baseline cuts unbaselined trace variance to one quarter. In the four-action `verify_gate3.py` script check, machine trace variance drops from `0.35` (unbaselined) to `0.16` (mean baseline) and `0.14` (optimal baseline), with full precision printed by `--exercise E23-01` and strictly unbiased expectation.

<details data-pdf-mode="open-compact"><summary>Derivation: REINFORCE score identity and unbiased baseline lemma (Eqs. 23-1–23-2)</summary>

Assume $\pi_\theta(y\mid x)>0$ is differentiable in $\theta$ with finite support or dominated convergence. Using $\nabla_\theta\pi_\theta=\pi_\theta\nabla_\theta\ln\pi_\theta$ gives:

$$
\begin{aligned}
\nabla_\theta J(\theta)
&= \nabla_\theta \sum_{y} \pi_\theta(y\mid x)\, r(x,y)
= \sum_{y} r(x,y)\,\nabla_\theta \pi_\theta(y\mid x) \\
&= \sum_{y} \pi_\theta(y\mid x)\, r(x,y)\,\nabla_\theta \ln\pi_\theta(y\mid x)
= \mathbb{E}_{y\sim\pi_\theta}\!\left[r(x,y)\,\nabla_\theta \ln\pi_\theta(y\mid x)\right].
\end{aligned} \tag{23-1}
$$

where $J(\theta)$ is expected return, $\pi_\theta(y\mid x)$ is the policy, and $r(x,y)$ is trajectory reward. Any baseline $b(x)$ independent of sampled output $y$ adds zero expected bias:

$$
\mathbb{E}_{y\sim\pi_\theta}\!\left[b(x)\,\nabla_\theta \ln\pi_\theta(y\mid x)\right] = b(x)\sum_{y} \nabla_\theta \pi_\theta(y\mid x) = b(x)\,\nabla_\theta \!\left(\sum_{y}\pi_\theta(y\mid x)\right) = b(x)\,\nabla_\theta(1) = \mathbf{0} \tag{23-2}
$$

Let $\mathbf{s}_\theta(y)=\nabla_\theta\ln\pi_\theta(y\mid x)$ and $\hat{\mathbf{g}}_b=(r-b)\mathbf{s}_\theta$. Differentiating trace variance with respect to $b$ yields $-2\mathbb{E}[(r-b)\|\mathbf{s}_\theta\|_2^2]=0$ with strictly positive second derivative, giving Eq. `(23-3)`.

</details>

When the score vector has finite, non-degenerate second moment, the unique constant baseline minimizing REINFORCE trace variance weights rewards by squared score norm:

$$
b^*(x) = \frac{\mathbb{E}_{y\sim\pi_\theta}\!\left[r(x,y)\,\|\nabla_\theta \ln\pi_\theta(y\mid x)\|_2^2\right]}{\mathbb{E}_{y\sim\pi_\theta}\!\left[\|\nabla_\theta \ln\pi_\theta(y\mid x)\|_2^2\right]} \tag{23-3}
$$

**Symbols**: $b^*(x)$ is the optimal constant baseline, $r(x,y)$ is scalar reward, and $\nabla_\theta\ln\pi_\theta(y\mid x)$ is the score vector (low-probability actions carry larger score norms and higher weight). When score norm and reward are nearly independent, $b^*(x)$ reduces to the mean baseline $V(x)$.

During off-policy updates, PPO forms an asymmetric pessimistic trust region using the clipped surrogate objective:

$$
L^{\mathrm{CLIP}}(\theta) = \mathbb{E}_{t}\!\left[\min\!\Big(\rho_t(\theta)\,\hat{A}_t,\; \operatorname{clip}\!\bigl(\rho_t(\theta),\, 1-\varepsilon_{\mathrm{clip}},\, 1+\varepsilon_{\mathrm{clip}}\bigr)\hat{A}_t\Big)\right] \tag{23-4}
$$

where $\rho_t(\theta)=\pi_\theta(y_t\mid x,y_{<t})/\pi_{\mathrm{old}}(y_t\mid x,y_{<t})$ is the importance ratio, $\hat{A}_t$ is estimated advantage, and $\varepsilon_{\mathrm{clip}}\in(0,1)$ is the clip radius. Taking inward subderivatives at the kinks and using $\nabla_\theta\rho_t=\rho_t\nabla_\theta\ln\pi_\theta$, the gradient zeroes out only in the two over-pushed quadrants while keeping full corrective pull in the opposite direction:

$$
\nabla_\theta L_t^{\mathrm{CLIP}}(\theta) = \begin{cases}
\mathbf{0}, & \hat{A}_t > 0 \ \text{and}\ \rho_t(\theta) > 1 + \varepsilon_{\mathrm{clip}}, \\
\mathbf{0}, & \hat{A}_t < 0 \ \text{and}\ \rho_t(\theta) < 1 - \varepsilon_{\mathrm{clip}}, \\
\rho_t(\theta)\,\hat{A}_t\,\nabla_\theta \ln\pi_\theta(y_t\mid x, y_{<t}), & \text{otherwise}.
\end{cases} \tag{23-5}
$$

**Behavior**: When $\hat{A}_t>0$ and $\rho_t<1-\varepsilon_{\mathrm{clip}}$, $\rho_t\hat{A}_t<(1-\varepsilon_{\mathrm{clip}})\hat{A}_t$ wins the minimum and pulls the under-weighted good action back up. Symmetrically, when $\hat{A}_t<0$ and $\rho_t>1+\varepsilon_{\mathrm{clip}}$, the full gradient pushes the bad action back down. On the first on-policy step ($\rho_t=1$), Eq. `(23-5)` reduces to standard policy gradient.

<details data-pdf-mode="open-compact"><summary>Derivation: KL-regularized Gibbs optimum and DPO partition cancellation (Eqs. 23-6–23-8)</summary>

Consider the KL-regularized variational problem:

$$
\max_{\pi} \; \mathbb{E}_{y\sim\pi(\cdot\mid x)}[r(x,y)] - \beta_{\mathrm{DPO}}\, D_{\mathrm{KL}}\!\left(\pi(\cdot\mid x)\,\|\,\pi_{\mathrm{ref}}(\cdot\mid x)\right) \tag{23-6}
$$

where $\beta_{\mathrm{DPO}}>0$ is inverse temperature and $\pi_{\mathrm{ref}}$ is the frozen reference policy. When $\pi\ll\pi_{\mathrm{ref}}$ and $Z(x)=\sum_y\pi_{\mathrm{ref}}(y\mid x)\exp(r(x,y)/\beta_{\mathrm{DPO}})<\infty$, define $\pi^*(y\mid x)=\pi_{\mathrm{ref}}(y\mid x)\exp(r(x,y)/\beta_{\mathrm{DPO}})/Z(x)$ and rewrite:

$$
\begin{aligned}
\mathbb{E}_{y\sim\pi}\!\left[\ln\frac{\pi(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)} - \frac{r(x,y)}{\beta_{\mathrm{DPO}}}\right]
&= \mathbb{E}_{y\sim\pi}\!\left[\ln\frac{\pi(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)\exp(r(x,y)/\beta_{\mathrm{DPO}}) / Z(x)} - \ln Z(x)\right] \\
&= D_{\mathrm{KL}}\!\left(\pi(\cdot\mid x)\,\|\,\pi^*(\cdot\mid x)\right) - \ln Z(x).
\end{aligned} \tag{23-7}
$$

By Gibbs' inequality $D_{\mathrm{KL}}(\pi\|\pi^*)\ge 0$, the unique maximizer is $\pi\equiv\pi^*$. Taking logarithms yields the implicit reward:

$$
r(x,y) = \beta_{\mathrm{DPO}}\ln\frac{\pi^*(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)} + \beta_{\mathrm{DPO}}\ln Z(x) \tag{23-8}
$$

Because preferred $y_w$ and dispreferred $y_l$ share input $x$, the term $\beta_{\mathrm{DPO}}\ln Z(x)$ cancels identically when taking their difference.

</details>

Under Bradley–Terry preferences and realizable Gibbs optimality, DPO eliminates $Z(x)$ and yields an adaptive gradient weighted by hard-example score $\sigma_{\mathrm{sig}}(-m_\theta)$:

$$
\nabla_\theta \mathcal{L}_{\mathrm{DPO}}(\theta) = -\beta_{\mathrm{DPO}}\,\sigma_{\mathrm{sig}}(-m_\theta)\!\left[\nabla_\theta \ln\pi_\theta(y_w\mid x) - \nabla_\theta \ln\pi_\theta(y_l\mid x)\right] \tag{23-9}
$$

**Symbols**: $m_\theta=\beta_{\mathrm{DPO}}\bigl(\ln\frac{\pi_\theta(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)}-\ln\frac{\pi_\theta(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}\bigr)$ is the implicit preference margin, $\sigma_{\mathrm{sig}}(-m_\theta)\in(0,1)$ approaches $1$ on misranked pairs and $0$ on confident pairs, and $y_w,y_l$ are preferred and dispreferred trajectories.

Replacing the reference-anchored reward with length-normalized $r_{\mathrm{SimPO}}(x,y)=\frac{\beta_{\mathrm{SimPO}}}{|y|}\ln\pi_\theta(y\mid x)$ and target margin $\gamma_{\mathrm{SimPO}}>0$ removes duration bias in TTS preference training:

$$
\begin{aligned}
\mathcal{L}_{\mathrm{SimPO}}(\theta) &= -\ln\sigma_{\mathrm{sig}}\!\left(\frac{\beta_{\mathrm{SimPO}}}{|y_w|}\ln\pi_\theta(y_w\mid x) - \frac{\beta_{\mathrm{SimPO}}}{|y_l|}\ln\pi_\theta(y_l\mid x) - \gamma_{\mathrm{SimPO}}\right), \\
\nabla_\theta \mathcal{L}_{\mathrm{SimPO}}(\theta) &= -\beta_{\mathrm{SimPO}}\,\sigma_{\mathrm{sig}}(-m_{\mathrm{SimPO}})\!\left[\frac{1}{|y_w|}\nabla_\theta\ln\pi_\theta(y_w\mid x) - \frac{1}{|y_l|}\nabla_\theta\ln\pi_\theta(y_l\mid x)\right].
\end{aligned} \tag{23-10}
$$

**Symbols**: $\beta_{\mathrm{SimPO}}$ is inverse temperature, $\gamma_{\mathrm{SimPO}}>0$ is target margin, and $|y_w|,|y_l|$ are trajectory lengths. In `verify_gate3.py`, analytic gradients for Eqs. `(23-9)` and `(23-10)` match central finite differences to full double-precision accuracy.

<a id="sec-23-1-5"></a>
<a id="sec-23-1-6"></a>
<a name="sec-23-1-2"></a>

### 23.1.2 $k_3$ KL, GSPO Sequence-Level Variance Reduction & DiffRO Relaxation

Online audio RL must contain three variance sources: negative KL estimator jitter, per-token MoE routing ratio spikes, and blocked discrete gradients. Assuming $\pi_\theta$ and $\pi_{\mathrm{ref}}$ share support with $\mathbb{E}_{\pi_\theta}|\ln\rho_{\mathrm{ref}}|<\infty$ ($\rho_{\mathrm{ref}}=\pi_{\mathrm{ref}}/\pi_\theta$), Schulman's $k_3$ estimator adds the zero-mean control variate $\mathbb{E}_{\pi_\theta}[\rho_{\mathrm{ref}}-1]=0$ to stay pointwise nonnegative and unbiased:

$$
\begin{aligned}
\text{(non-negativity)}\quad & u = \ln \rho_{\mathrm{ref}} \implies k_3(\rho_{\mathrm{ref}}) = e^u - u - 1 \ge 0 \quad (\forall u\in\mathbb{R}), \\
\text{(unbiasedness)}\quad & \mathbb{E}_{y\sim\pi_\theta}[k_3(\rho_{\mathrm{ref}})] = \sum_{y}\pi_\theta(y)\frac{\pi_{\mathrm{ref}}(y)}{\pi_\theta(y)} - \mathbb{E}_{\pi_\theta}[\ln \rho_{\mathrm{ref}}] - 1 = D_{\mathrm{KL}}(\pi_\theta\|\pi_{\mathrm{ref}}).
\end{aligned} \tag{23-11}
$$

**Numerical check & boundary cautions**: On the four-outcome example in `verify_gate3.py` (true KL `0.1236`), $k_3$ drops estimator variance from `0.2510` (naive $k_1$) to `0.0040` (**`62.5×`** lower). Two failure modes apply: missing policy support (e.g., `[1, 0]` against uniform reference) introduces bias by missing unvisited mass, and extreme skew (`[0.99, 0.01]` against uniform reference) stays unbiased yet inflates variance from `0.209` to `19.958`.

Under i.i.d. zero-mean Gaussian log-ratio jitter $\Delta_{j,t}\sim\mathcal{N}(0,\sigma_{\mathrm{jit}}^2)$, replacing per-token ratios $\rho_{j,t}=e^{\Delta_{j,t}}$ with the sequence geometric mean $s_j=\exp\bigl(\frac{1}{L}\sum_{t=1}^L\Delta_{j,t}\bigr)$ compresses both log and linear variance by $1/L$ via the lognormal variance identity $\operatorname{Var}(e^X)=e^{\sigma^2}(e^{\sigma^2}-1)$:

$$
\begin{aligned}
\operatorname{Var}(\ln s_j) &= \operatorname{Var}\!\left(\frac{1}{L}\sum_{t=1}^{L}\Delta_{j,t}\right) = \frac{\sigma_{\mathrm{jit}}^2}{L}, \\
\operatorname{Var}(\rho_{j,t}) &= e^{\sigma_{\mathrm{jit}}^2}\!\left(e^{\sigma_{\mathrm{jit}}^2} - 1\right), \qquad
\operatorname{Var}(s_j) = e^{\sigma_{\mathrm{jit}}^2/L}\!\left(e^{\sigma_{\mathrm{jit}}^2/L} - 1\right) \approx \frac{\sigma_{\mathrm{jit}}^2}{L}.
\end{aligned} \tag{23-12}
$$

**Symbols**: $\Delta_{j,t}=\ln(\pi_\theta/\pi_{\mathrm{old}})$ is per-step log-ratio, $\sigma_{\mathrm{jit}}^2$ is per-token routing jitter variance, and $L$ is sequence length (the final approximation holds when $\sigma_{\mathrm{jit}}^2/L\ll 1$). At $L=64$ with `15%` spike tokens, GSPO shrinks log variance by **`69.1×`** and linear variance by **`249.5×`**. Group-relative advantages $\hat{A}_j=(r_j-\mu_R)/(\sigma_R+\delta)$ always sum to zero across a group, giving zero pure-advantage gradient on all-tied rollouts; full-duplex **DuplexPO** weights barge-in windows by timing advantage and content windows by semantic advantage.

![Figure 85: Token-level GRPO vs sequence-level GSPO importance ratio variance compression and Schulman k_3 vs k_1 divergence estimator nonnegativity and variance reduction](../figures_en/fig85_appc_grpo_gspo_ratio_variance.png)

**How to read Fig. 85**: In `(a)`, `15%` MoE jitter tokens push GRPO ratio variance to `0.444` (`249.5×` spike), whereas GSPO geometric mean $s_j$ holds variance at `0.0018` inside `[0.8, 1.2]`. In `(b)`, $k_3$ stays strictly nonnegative and cuts estimator variance by `62.5×` relative to $k_1$.

<details data-pdf-mode="open-compact"><summary>Derivation & counterexample: Gumbel-Max identity and straight-through limit bias (Eq. 23-13)</summary>

Drawing $u_v\sim\mathcal{U}(0,1)$ and setting $g_v=-\ln(-\ln u_v)$ (CDF $F(x)=e^{-e^{-x}}$, density $f(x)=e^{-x-e^{-x}}$), channel independence and the substitution $w=Ce^{-g_c}$ recover exact Softmax probabilities:

$$
\begin{aligned}
P\!\left(c = \arg\max_{v}(z_v + g_v)\right)
&= \int_{-\infty}^{+\infty} f(g_c) \prod_{v\ne c} F(z_c + g_c - z_v)\,\mathrm{d}g_c \\
&= \int_{-\infty}^{+\infty} \exp\!\left(-g_c - e^{-g_c}\sum_{v=1}^{V} e^{z_v - z_c}\right)\mathrm{d}g_c
= \frac{e^{z_c}}{\sum_{v=1}^{V} e^{z_v}}.
\end{aligned} \tag{23-13}
$$

where $z_v$ is logit $v$ and $g_v$ is independent standard Gumbel noise.

**Straight-through limit bias counterexample (`1/4` vs. `3/8`)**: Let binary logit gap be $a$. The difference $G=g_1-g_0$ is standard logistic with $f_G(0)=1/4$. Set soft output $s=\sigma_{\mathrm{sig}}((a+G)/T_g)$, hard output $h=\mathbf{1}_{s>1/2}$, and loss $\mathcal{L}(y)=y^3$. The true derivative of $\mathbb{E}[h^3]=\sigma_{\mathrm{sig}}(a)$ at $a=0$ is `1/4`. Substituting $u=s$ with $\frac{\partial s}{\partial a}\mathrm{d}G=\mathrm{d}u$ as $T_g\to 0^+$ yields an unbiased soft gradient $\int_0^1 3u^2\cdot\frac{1}{4}\mathrm{d}u=\mathbf{1/4}$, whereas straight-through plugs $h$ into $\mathcal{L}'(h)=3h^2$ to produce $\int_{1/2}^1 3\cdot\frac{1}{4}\mathrm{d}u=\mathbf{3/8}$, an irreducible bias.

</details>

DiffRO uses temperature-$T_g$ Gumbel-Softmax relaxation $\tilde{y}_v$ to backpropagate analytic gradients from frozen multi-task reward models straight into vocabulary logits $z_k$:

$$
\frac{\partial \tilde{y}_v}{\partial z_k} = \frac{1}{T_g}\,\tilde{y}_v\bigl(\delta_{vk} - \tilde{y}_k\bigr), \qquad \frac{\partial \mathcal{L}}{\partial z_k} = \sum_{v=1}^{V}\frac{\partial \mathcal{L}}{\partial \tilde{y}_v}\frac{\partial \tilde{y}_v}{\partial z_k} = \frac{1}{T_g}\,\tilde{y}_k\!\left(\frac{\partial \mathcal{L}}{\partial \tilde{y}_k} - \sum_{v=1}^{V}\tilde{y}_v\frac{\partial \mathcal{L}}{\partial \tilde{y}_v}\right) \tag{23-14}
$$

**Symbols**: $z_k$ is logit $k$, $\tilde{y}_v$ is soft probability at temperature $T_g>0$, $\delta_{vk}$ is the Kronecker delta, and $\mathcal{L}$ is reward loss. Raising $T_g$ across `0.2, 1.0, 2.0` drops gradient variance from `0.1017` to `0.0080` and `0.0013`.

<a id="sec-23-1-7"></a>
<a name="sec-23-1-3"></a>

### 23.1.3 Comparison of Seven Audio RL Algorithms & Production Guardrails

| Algorithm | Gradient Mechanism | Needs $\pi_{\mathrm{ref}}$ | Ratio / Margin Granularity | Dominant Variance Source | Key Audio & Omni Risk |
|---|---|---|---|---|---|
| **REINFORCE** | Score function + constant baseline | No | Full trajectory | Reward scale & long-sequence score norm | High variance slows convergence on long audio |
| **PPO** | One-sided token clip + Critic | Yes (KL) | Per-token $\rho_t$ | Value error & off-policy drift | Extra Critic doubles long-context VRAM |
| **DPO** | Gibbs optimum eliminates $Z(x)$ | Yes | Full-sequence implicit margin | Offline preference label noise | Favors short or boilerplate utterances |
| **SimPO** | Length-normalized avg log-prob | No | Per-token averaged margin | Drift without reference anchor | Large $\gamma_{\mathrm{SimPO}}$ harms fluency |
| **GRPO** | Group-relative norm, Critic-free | Yes ($k_3$ KL) | Per-token $\rho_{j,t}$ | Skewed difficulty ties & MoE jitter | Zero-variance collapse on ties; MoE blow-up |
| **GSPO** | Length-normalized geometric ratio | Yes ($k_3$ KL) | Sequence-level $s_j$ | Sequence residual ($L\times$ below token) | Reusing PPO $\varepsilon=0.2$ breaks trust region |
| **DiffRO** | Straight-through Gumbel-Softmax | Yes (KL) | Token soft Jacobian | Low-$T_g$ variance & ST bias | Reward overfitting creates vocoder artifacts |

> **Failure boundary**: Passing soft-objective gradient checks does not guarantee perceptual waveform fidelity. Production RL runs must track KL against $\pi_{\mathrm{ref}}$ alongside blind human listening checks on decoded audio.

<a id="e23-01"></a>

#### E23-01: Proof & Degenerate-Limit Check (§23.1 · Machine Check `--exercise E23-01`)

**Problem**: With PPO clipping radius $\varepsilon_{\mathrm{clip}} = 0.2$, an audio token has advantage $\hat{A}_t = +1.5$, while the current policy ratio unexpectedly drops to $\rho_t = 0.65$. Does PPO clipping zero out this token's gradient?

<details>
<summary>Hint</summary>

Exiting $[1-\varepsilon_{\mathrm{clip}}, 1+\varepsilon_{\mathrm{clip}}]$ does not automatically zero gradients; PPO's $\min(\cdot,\cdot)$ surrogate is directionally asymmetric. Check Eq. `(23-5)`.

</details>

<details>
<summary>Key Step</summary>

Evaluate both branches of $\min$: for $\hat{A}_t = +1.5 > 0$ and $\rho_t = 0.65 < 0.8$, the unclipped branch is $\rho_t \hat{A}_t = 0.65 \times 1.5 = 0.975$, while the clipped branch is $(1 - \varepsilon_{\mathrm{clip}})\hat{A}_t = 0.8 \times 1.5 = 1.20$.

</details>

<details>
<summary>Final Answer</summary>

**No, the gradient is not zeroed.** Because $0.975 < 1.20$, the unclipped branch $\rho_t \hat{A}_t$ wins the minimum, preserving the full corrective gradient (coefficient $+1.5$) to pull the under-weighted good action back up.

</details>

---

<a name="sec-23-2"></a>

## 23.2 Absorbing-Mask Continuous-Time Discrete Diffusion ELBO & VRPO Lower Bound

This section proves the anti-idempotent generator exponential, continuous-time ELBO singularity cancellation, and VRPO antithetic variance reduction behind absorbing discrete diffusion audio models (DIFFA-2, LLaDA-TTS, Omni-Diffusion) in [Chapter 17](17_continuous-and-diffusion-audio-lm.md).

<a name="sec-23-2-1"></a>

### 23.2.1 Absorbing Black-Hole Transition Matrix & Continuous-Time ELBO Cancellation

For a length-$L$ discrete token sequence $\mathbf{x}_0\in\{1,\dots,V\}^L$ over forward masking time $\tau_{\mathrm{mask}}\in[0,1]$ ($0$ clean $\to 1$ fully masked), each token jumps independently into the absorbing mask state $\mathrm{[M]}$ (index $V+1$) at rate $\sigma(\tau_{\mathrm{mask}})\ge 0$. For $V=2$ (states `[a, b, M]`) and cumulative integral $\Lambda=\ln 2$ (survival $\bar{\alpha}=0.5$):

$$
\mathbf{Q}_{\mathrm{abs}} = \begin{bmatrix} -1 & 0 & 1 \\ 0 & -1 & 1 \\ 0 & 0 & 0 \end{bmatrix}, \qquad
\mathbf{P}(\Lambda = \ln 2) = \begin{bmatrix} 0.5 & 0 & 0.5 \\ 0 & 0.5 & 0.5 \\ 0 & 0 & 1.0 \end{bmatrix} \tag{23-15}
$$

**Symbols**: $\mathbf{Q}_{\mathrm{abs}}=\mathbf{1}\mathbf{e}_{\mathrm{M}}^\top-\mathbf{I}\in\mathbb{R}^{S\times S}$ is the absorbing rate generator (zero row sums), and $\mathbf{P}(\Lambda)$ is the closed-form transition matrix at cumulative mask integral $\Lambda$.

Using $\mathbf{e}_{\mathrm{M}}^\top\mathbf{1}=1$, direct multiplication shows that $\mathbf{Q}_{\mathrm{abs}}$ is strictly **anti-idempotent** ($-\mathbf{Q}_{\mathrm{abs}}$ is an idempotent projection):

$$
\mathbf{Q}_{\mathrm{abs}}^2 = \bigl(\mathbf{1}\mathbf{e}_{\mathrm{M}}^\top - \mathbf{I}\bigr)^2 = \mathbf{1}(\mathbf{e}_{\mathrm{M}}^\top \mathbf{1})\mathbf{e}_{\mathrm{M}}^\top - 2\mathbf{1}\mathbf{e}_{\mathrm{M}}^\top + \mathbf{I} = -\bigl(\mathbf{1}\mathbf{e}_{\mathrm{M}}^\top - \mathbf{I}\bigr) = -\mathbf{Q}_{\mathrm{abs}} \tag{23-16}
$$

Every higher power satisfies $\mathbf{Q}_{\mathrm{abs}}^k=(-1)^{k-1}\mathbf{Q}_{\mathrm{abs}}$ ($k\ge 1$), and rate matrices commute across time. Substituting into the Taylor series gives an exact closed-form transition matrix without matrix inversion:

$$
\begin{aligned}
\mathbf{P}(\tau_{\mathrm{mask}})
&= \mathbf{I} + \sum_{k=1}^{\infty} \frac{\Lambda(\tau_{\mathrm{mask}})^k}{k!}\,\mathbf{Q}_{\mathrm{abs}}^k
= \mathbf{I} - \left(\sum_{k=1}^{\infty}\frac{(-\Lambda(\tau_{\mathrm{mask}}))^k}{k!}\right)\mathbf{Q}_{\mathrm{abs}} \\
&= \mathbf{I} - \bigl(e^{-\Lambda(\tau_{\mathrm{mask}})} - 1\bigr)\bigl(\mathbf{1}\mathbf{e}_{\mathrm{M}}^\top - \mathbf{I}\bigr)
= \bar{\alpha}_{\tau_{\mathrm{mask}}}\,\mathbf{I} + (1 - \bar{\alpha}_{\tau_{\mathrm{mask}}})\,\mathbf{1}\mathbf{e}_{\mathrm{M}}^\top,
\end{aligned} \tag{23-17}
$$

**Symbols**: $\Lambda(\tau_{\mathrm{mask}})=\int_0^{\tau_{\mathrm{mask}}}\sigma(u)\,\mathrm{d}u$ is cumulative mask hazard, $\bar{\alpha}_{\tau_{\mathrm{mask}}}=e^{-\Lambda(\tau_{\mathrm{mask}})}\in[0,1]$ is clean survival probability, and $\mathbf{e}_{\mathrm{M}}$ is the one-hot mask vector. At $V=4,\Lambda=0.75$, this formula matches scaling-and-squaring matrix exponentiation to double precision.

<details data-pdf-mode="open-compact"><summary>Derivation: Discrete single-step posterior and continuous-time ELBO limit (Eqs. 23-18–23-19)</summary>

Partition $[0,1]$ into $N$ equal steps ($\delta=1/N$) and apply Jensen's inequality to obtain a sum of step-wise reverse KL terms. Clean states reverse deterministically with zero KL. When $x_k=\mathrm{[M]}$, Bayes' rule with step survival ratio $\bar{\alpha}_k/\bar{\alpha}_{k-1}$ gives the exact reverse posterior:

$$
q(x_{k-1} \mid x_k = \mathrm{[M]},\, x_0) = \frac{\bar{\alpha}_{k-1} - \bar{\alpha}_k}{1 - \bar{\alpha}_k}\,\mathbf{e}_{x_0} + \frac{1 - \bar{\alpha}_{k-1}}{1 - \bar{\alpha}_k}\,\mathbf{e}_{\mathrm{M}} \tag{23-18}
$$

The reverse model $p_\theta(x_{k-1}\mid\mathbf{x}_k)$ replaces one-hot $\mathbf{e}_{x_0}$ with predicted distribution $\hat{\mathbf{p}}_\theta(\cdot\mid\mathbf{x}_k)$ while matching the mask mass exactly, so the single-token KL collapses to:

$$
\begin{aligned}
D_{\mathrm{KL}}\!\left(q(x_{k-1}\mid x_k=\mathrm{[M]}, x_0) \,\|\, p_\theta(x_{k-1}\mid \mathbf{x}_k)\right)
&= \frac{\bar{\alpha}_{k-1} - \bar{\alpha}_k}{1 - \bar{\alpha}_k}\ln\frac{\frac{\bar{\alpha}_{k-1} - \bar{\alpha}_k}{1 - \bar{\alpha}_k}}{\frac{\bar{\alpha}_{k-1} - \bar{\alpha}_k}{1 - \bar{\alpha}_k}\,\hat{p}_\theta(x_0\mid \mathbf{x}_k)} \\
&= \frac{\bar{\alpha}_{k-1} - \bar{\alpha}_k}{1 - \bar{\alpha}_k}\,\bigl(-\ln \hat{p}_\theta(x_0\mid \mathbf{x}_k)\bigr).
\end{aligned} \tag{23-19}
$$

Summing across conditionally independent positions $i=1,\dots,L$ and letting $\delta\to 0^+$ gives Eq. `(23-20)`.

</details>

As $\delta\to 0^+$, the discrete negative ELBO converges to a weighted continuous-time masked cross-entropy integral:

$$
-\ln p_\theta(\mathbf{x}_0) \le \mathcal{L}_{\mathrm{NELBO}}(\theta) = \int_0^1 \frac{-{\bar{\alpha}}'_{\tau_{\mathrm{mask}}}}{1 - \bar{\alpha}_{\tau_{\mathrm{mask}}}}\,\mathbb{E}_{q(\mathbf{x}_{\tau_{\mathrm{mask}}}\mid \mathbf{x}_0)}\!\left[\sum_{i=1}^{L} \mathbb{I}\!\left[x_{\tau_{\mathrm{mask}},i} = \mathrm{[M]}\right]\bigl(-\ln \hat{p}_\theta(x_{0,i}\mid \mathbf{x}_{\tau_{\mathrm{mask}}})\bigr)\right]\mathrm{d}\tau_{\mathrm{mask}} \tag{23-20}
$$

**Symbols**: $\mathcal{L}_{\mathrm{NELBO}}(\theta)$ is the negative log-likelihood upper bound, ${\bar{\alpha}}'_{\tau_{\mathrm{mask}}}$ is the survival derivative, and $\mathbb{I}[x_{\tau_{\mathrm{mask}},i}=\mathrm{[M]}]$ indicates masked positions. Under the linear schedule $\bar{\alpha}_{\tau_{\mathrm{mask}}}=1-\tau_{\mathrm{mask}}$, the outer weight $1/\tau_{\mathrm{mask}}$ cancels the marginal mask probability $\tau_{\mathrm{mask}}$ identically; a single-token loss $0.40+1.20\tau_{\mathrm{mask}}$ integrates to **`1.0000 nats`** (500-step discrete sum error `0.0012`).

<a id="sec-23-2-3"></a>
<a id="sec-23-2-4"></a>
<a name="sec-23-2-2"></a>

### 23.2.2 VRPO Antithetic Variance Reduction & Parallel Decoding Total Correlation

Discrete diffusion lacks exact autoregressive likelihoods, so preference alignment (`LLaDA 1.5` / `DIFFA-2` **VRPO**) estimates preference margins via Monte Carlo ELBOs. With finite second moments for unbiased negative losses $g_w,g_l$, $K$ independent time draws incur variance:

$$
\operatorname{Var}\!\left(\widehat{\Delta}_{\mathrm{ind}}\right) = \frac{1}{K}\Bigl(\operatorname{Var}(g_w) + \operatorname{Var}(g_l)\Bigr) \tag{23-21}
$$

where $K$ is an even evaluation budget. VRPO applies two hedges: sharing $\tau_{\mathrm{mask}}$ across the winning and losing trajectories via $h=g_w-g_l$ to cancel shared difficulty noise, and pairing draws into antithetic couples $(u_m,1-u_m)$. The unbiased estimator has exact variance:

$$
\begin{aligned}
\operatorname{Var}\!\left(\widehat{\Delta}_{\mathrm{VRPO}}\right)
&= \frac{1}{K}\Bigl(\operatorname{Var}(h(u)) + \operatorname{Cov}\!\bigl(h(u),\, h(1 - u)\bigr)\Bigr), \\
\operatorname{Var}(h) &= \operatorname{Var}(g_w) + \operatorname{Var}(g_l) - 2\,\operatorname{Cov}(g_w, g_l).
\end{aligned} \tag{23-22}
$$

**Symbols**: $h(u)=g_w(u)-g_l(u)$ is the shared-time margin difference, and $(u,1-u)$ with $u\sim\mathcal{U}(0,1)$ is an antithetic time pair. For any monotone $h$, $(h(U)-h(V))(h(1-U)-h(1-V))\le 0$ ensures $\operatorname{Cov}(h(u),h(1-u))\le 0$. On the quadratic simulation benchmark, VRPO preserves unbiased mean **`0.4167`** while cutting variance from `0.0869` to $7.0\times 10^{-6}$ (**`12,475×`** lower). If $h$ is non-monotone (such as $(u-0.5)^2$), antithetic pairing instead doubles variance (`2×`).

| Sampling Strategy ($K=2$, true `+0.40`) | Winner Times $\tau_{\mathrm{mask}}^{(w)}$ | Loser Times $\tau_{\mathrm{mask}}^{(l)}$ | Margin Estimate $\widehat{\Delta}$ | Error vs. Truth |
|---|---|---|---|---|
| Independent draws | $(0.20,\ 0.85)$ | $(0.70,\ 0.15)$ | $+0.2925$ | $-0.1075$ |
| Shared times (no antithetic) | $(0.20,\ 0.85)$ | $(0.20,\ 0.85)$ | $+0.4025$ | $+0.0025$ |
| **VRPO shared + antithetic** | $(0.20,\ 0.80)$ | $(0.20,\ 0.80)$ | **`+0.4000`** | **`0.0000` (exact linear cancel)** |

![Figure 23-SVG-1: Absorbing black-hole transition matrix and VRPO antithetic cancellation geometry](../figures_en/svg/svg_ch23_ctmc_vrpo.svg)

**How to read Figure 23-SVG-1**: The left panel shows one-way absorption into $\mathrm{[M]}$ via the anti-idempotent generator. The right panel contrasts independent draws against the VRPO antithetic pair `(0.20, 0.80)`, which cancels linear error to zero and cuts nonlinear monotone variance by over four orders of magnitude.

Conditioned on $\mathbf{x}_{\tau_{\mathrm{mask}}}$, unmasking a parallel subset $\mathcal{U}$ independently incurs a KL gap from the true joint posterior equal to conditional total correlation:

$$
\begin{aligned}
D_{\mathrm{KL}}\!\left(p(\mathbf{x}_{0,\mathcal{U}}\mid \mathbf{x}_{\tau_{\mathrm{mask}}}) \,\Big\|\, \prod_{i\in\mathcal{U}} p(x_{0,i}\mid \mathbf{x}_{\tau_{\mathrm{mask}}})\right)
&= \sum_{i\in\mathcal{U}} H(x_{0,i}\mid \mathbf{x}_{\tau_{\mathrm{mask}}}) - H(\mathbf{x}_{0,\mathcal{U}}\mid \mathbf{x}_{\tau_{\mathrm{mask}}}) \\
&= \mathcal{I}\!\left(\mathbf{x}_{0,\mathcal{U}} \mid \mathbf{x}_{\tau_{\mathrm{mask}}}\right) \ge 0.
\end{aligned} \tag{23-23}
$$

**Symbols**: $\mathcal{I}(\cdot)$ is conditional total correlation and $H(\cdot)$ is Shannon entropy. If two adjacent acoustic tokens match `90%` of the time (`0.45` each) with uniform marginals, independent parallel sampling lifts mismatch rate from `10%` to `50%` (`0.3681 nats` gap). Note that per-token marginal error $\sum_i D_{\mathrm{KL}}(p_i\|q_i)$ remains even when unmasking one token at a time ($|\mathcal{U}|=1$).

> **Failure boundary**: Eq. `(23-20)` assumes conditionally independent reverse steps. Unmasking strongly coupled adjacent acoustic tokens in one coarse jump leaves a large total-correlation gap that causes timbre wobble, requiring multi-step confidence scheduling or block-diffusion decoding.

<a id="e23-02"></a>

#### E23-02: Proof & Degenerate-Limit Check (§23.2 · Machine Check `--exercise E23-02`)

**Problem**: Under linear schedule $\bar{\alpha}_{\tau_{\mathrm{mask}}} = 1 - \tau_{\mathrm{mask}}$, the outer weight $\frac{-{\bar{\alpha}}'_{\tau_{\mathrm{mask}}}}{1 - \bar{\alpha}_{\tau_{\mathrm{mask}}}} = \frac{1}{\tau_{\mathrm{mask}}}$ in Eq. `(23-20)` diverges as $\tau_{\mathrm{mask}} \to 0^+$. If conditional mean cross-entropy on masked tokens is uniformly bounded, why does the negative ELBO integral stay finite?

<details>
<summary>Hint</summary>

Track how the probability that mask indicator $\mathbb{I}[x_{\tau_{\mathrm{mask}},i} = \mathrm{[M]}]$ equals 1 behaves as $\tau_{\mathrm{mask}} \to 0^+$.

</details>

<details>
<summary>Key Step</summary>

Under linear schedule $\bar{\alpha}_{\tau_{\mathrm{mask}}} = 1 - \tau_{\mathrm{mask}}$, each token's marginal mask probability is $P(x_{\tau_{\mathrm{mask}},i} = \mathrm{[M]}) = 1 - \bar{\alpha}_{\tau_{\mathrm{mask}}} = \tau_{\mathrm{mask}}$, which multiplies the outer weight upon taking expectation.

</details>

<details>
<summary>Final Answer</summary>

The diverging outer weight cancels the marginal mask probability identically in expectation: $\frac{1}{\tau_{\mathrm{mask}}} \cdot P(x_{\tau_{\mathrm{mask}},i} = \mathrm{[M]}) = \frac{1}{\tau_{\mathrm{mask}}} \cdot \tau_{\mathrm{mask}} \equiv \mathbf{1}$. What remains is the sum of conditional masked cross-entropies, which is uniformly bounded on $\tau_{\mathrm{mask}} \in (0, 1]$, keeping the integral finite.

</details>

---

<a name="sec-23-3"></a>

## 23.3 InfoNCE Mutual-Information Lower Bound & PSD-Safe Fréchet Audio Distance (FAD)

This section provides the non-asymptotic mutual-information bound and positive-semidefinite optimal-transport proof supporting CLAP contrastive learning ([Chapter 7](07_audio-understanding-reasoning.md)), audio generation metrics ([Chapter 8](08_music-sfx-av-generation.md)), and the `FAD` matrix square-root trap ([Chapter 15](15_evaluation-benchmarks-selection.md)).

<a name="sec-23-3-1"></a>

### 23.3.1 InfoNCE Log Ceiling, PSD-Safe FAD & Finite-Sample Positive Bias

Cross-modal contrastive training pairs `1` positive with $K-1$ independent negatives. Under a uniform prior, the Bayes posterior equals the normalized density ratio:

$$
\mathcal{L}_{\mathrm{InfoNCE}}(f; K) = -\mathbb{E}\!\left[\ln\frac{e^{f(a, t_1)}}{e^{f(a, t_1)} + \sum_{j=2}^{K} e^{f(a, t_j)}}\right] \tag{23-24}
$$

where $\mathcal{L}_{\mathrm{InfoNCE}}$ is contrastive cross-entropy, $f(a,t)$ is the audio-text score, $t_1$ is the matched positive, and $t_{2:K}$ are negatives.

$$
P(\text{pos}=1 \mid a, t_{1:K}) = \frac{p(t_1\mid a)\prod_{j=2}^K p(t_j)}{\sum_{m=1}^K p(t_m\mid a)\prod_{j\ne m} p(t_j)} = \frac{\dfrac{p(t_1\mid a)}{p(t_1)}}{\sum_{m=1}^K \dfrac{p(t_m\mid a)}{p(t_m)}} \tag{23-25}
$$

Thus the optimal score satisfies $e^{f^*(a,t)}\propto\frac{p(a,t)}{p(a)p(t)}$. Under the decoupled measure $Q=p(a)\prod_{m=1}^K p(t_m)$, exchangeability gives $\mathbb{E}_Q[e^g]=1$ for $g=\ln\frac{Ke^{f(a,t_1)}}{\sum_m e^{f(a,t_m)}}$. Applying the Donsker–Varadhan bound $\mathbb{E}_P[h]-\ln\mathbb{E}_Q[e^h]\le D_{\mathrm{KL}}(P\|Q)$ produces a non-asymptotic mutual-information lower bound capped at $\ln K$:

$$
\begin{aligned}
\ln K - \mathcal{L}_{\mathrm{InfoNCE}}(f; K)
&= \mathbb{E}_{P}\!\left[g(a, t_1; t_{2:K})\right] - \ln\mathbb{E}_{Q}\!\left[e^{g(a, t_1; t_{2:K})}\right] \\
&\le D_{\mathrm{KL}}\!\left(P \,\|\, Q\right) = I(A; T_1 \mid T_{2:K}) = I(A; T).
\end{aligned} \tag{23-26}
$$

**Symbols**: $P=p(a,t_1)\prod_{j=2}^K p(t_j)$ is the joint batch measure and $I(A;T)$ is audio-text mutual information. On a correlated 2D Gaussian ($\rho=0.85$, true MI `1.2819 nats`), the bound climbs monotonically across $K=4/16/64$ (`0.7629`, `1.1210`, `1.2513`). Under independence, only the optimal score achieves zero (an uncalibrated $f(a,t)=t$ at $K=2$ yields `-0.0601`). For unit CLAP embeddings $\mathbf{u}_a,\mathbf{v}_{t_j}$ at temperature $T_{\mathrm{temp}}$, the gradient pulls the positive closer and repels negatives by softmax weight $p_{1j}$:

$$
\frac{\partial \mathcal{L}_{\mathrm{InfoNCE}}}{\partial \mathbf{u}_a} = \frac{1}{T_{\mathrm{temp}}}\!\left(\sum_{j=1}^{K} p_{1j}\,\mathbf{v}_{t_j} - \mathbf{v}_{t_1}\right) \tag{23-27}
$$

<details data-pdf-mode="open-compact"><summary>Derivation: Gaussian 2-Wasserstein optimal transport and Schur complement (Eqs. 23-28–23-31)</summary>

Define the squared 2-Wasserstein distance between $d$-dimensional Gaussians $P_r=\mathcal{N}(\boldsymbol{\mu}_r,\boldsymbol{\Sigma}_r)$ and $P_g=\mathcal{N}(\boldsymbol{\mu}_g,\boldsymbol{\Sigma}_g)$:

$$
W_2^2(P_r, P_g) = \inf_{\gamma \in \Pi(P_r, P_g)} \mathbb{E}_{(\mathbf{x},\mathbf{y})\sim\gamma}\!\left[\|\mathbf{x} - \mathbf{y}\|_2^2\right] \tag{23-28}
$$

where $\Pi(P_r,P_g)$ is the set of couplings with marginals $P_r$ and $P_g$. Centering both variables gives:

$$
W_2^2(P_r, P_g) = \|\boldsymbol{\mu}_r - \boldsymbol{\mu}_g\|_2^2 + \operatorname{Tr}(\boldsymbol{\Sigma}_r) + \operatorname{Tr}(\boldsymbol{\Sigma}_g) - 2\sup_{\mathbf{C}}\operatorname{Tr}(\mathbf{C}) \tag{23-29}
$$

where $\mathbf{C}=\mathbb{E}[\tilde{\mathbf{x}}\tilde{\mathbf{y}}^\top]$ is the cross-covariance. Joint positive semidefiniteness is equivalent to the Schur complement condition:

$$
\begin{bmatrix} \boldsymbol{\Sigma}_r & \mathbf{C} \\ \mathbf{C}^\top & \boldsymbol{\Sigma}_g \end{bmatrix} \succeq \mathbf{0} \iff \boldsymbol{\Sigma}_g - \mathbf{C}^\top \boldsymbol{\Sigma}_r^{-1} \mathbf{C} \succeq \mathbf{0} \tag{23-30}
$$

Setting contraction $\mathbf{V}=\boldsymbol{\Sigma}_r^{-1/2}\mathbf{C}\boldsymbol{\Sigma}_g^{-1/2}$ ($\|\mathbf{V}\|_2\le 1$) and applying von Neumann's trace inequality to the SVD of $\boldsymbol{\Sigma}_g^{1/2}\boldsymbol{\Sigma}_r^{1/2}$ yields:

$$
\operatorname{Tr}(\mathbf{C}) = \operatorname{Tr}\!\left(\boldsymbol{\Sigma}_r^{1/2}\mathbf{V}\boldsymbol{\Sigma}_g^{1/2}\right) = \operatorname{Tr}\!\left(\mathbf{V}\boldsymbol{\Sigma}_g^{1/2}\boldsymbol{\Sigma}_r^{1/2}\right) \le \bigl\|\boldsymbol{\Sigma}_g^{1/2}\boldsymbol{\Sigma}_r^{1/2}\bigr\|_* = \operatorname{Tr}\!\left(\bigl(\boldsymbol{\Sigma}_r^{1/2}\boldsymbol{\Sigma}_g\boldsymbol{\Sigma}_r^{1/2}\bigr)^{1/2}\right) \tag{23-31}
$$

where $\|\cdot\|_*$ is the nuclear norm. Polar decomposition attains equality, and taking $\boldsymbol{\Sigma}+\varepsilon\mathbf{I}$ as $\varepsilon\to 0^+$ extends Eq. `(23-32)` to rank-deficient covariances.

</details>

When sample count is smaller than embedding dimension ($n<d$) or covariances do not commute, taking the square root of asymmetric $\boldsymbol{\Sigma}_r\boldsymbol{\Sigma}_g$ triggers complex conjugate pairs or tiny negative eigenvalues. Always evaluate the explicitly symmetrized PSD-safe form using `eigvalsh` and $\lambda_k^+=\max(\lambda_k,0)$:

$$
\mathrm{FAD}(P_r, P_g) = \|\boldsymbol{\mu}_r - \boldsymbol{\mu}_g\|_2^2 + \operatorname{Tr}(\boldsymbol{\Sigma}_r + \boldsymbol{\Sigma}_g) - 2\operatorname{Tr}\!\left(\bigl(\boldsymbol{\Sigma}_r^{1/2}\boldsymbol{\Sigma}_g\boldsymbol{\Sigma}_r^{1/2}\bigr)^{1/2}\right) \tag{23-32}
$$

**Numerical check**: Symmetrizing $\mathbf{M}=\frac{1}{2}(\tilde{\mathbf{M}}+\tilde{\mathbf{M}}^\top)$ for $\tilde{\mathbf{M}}=\boldsymbol{\Sigma}_r^{1/2}\boldsymbol{\Sigma}_g\boldsymbol{\Sigma}_r^{1/2}$ guarantees a real spectrum. **Perfect-square diagonal mental-math check**: Set equal means $\boldsymbol{\mu}_r = \boldsymbol{\mu}_g = \mathbf{0}$ with diagonal covariances $\boldsymbol{\Sigma}_r = \operatorname{diag}(4, 1)$ and $\boldsymbol{\Sigma}_g = \operatorname{diag}(1, 4)$. Their product $\boldsymbol{\Sigma}_r^{1/2}\boldsymbol{\Sigma}_g\boldsymbol{\Sigma}_r^{1/2} = \operatorname{diag}(4, 4)$ has square root $\operatorname{diag}(2, 2)$, yielding $\mathrm{FAD} = 0 + (5 + 5) - 2(2 + 2) = \mathbf{2}$ by mental math. In `verify_gate3.py`, machine diagonal accuracy stays within $10^{-12}$ of exact closed form, and the rank-deficient test ($n = 5 < d = 12$) eliminates negative rounding eigenvalues to output a finite real value (see `--exercise E23-03` output).

With independent finite samples ($n_r,n_g\ge 2$), the sample mean distance adds two positive variance terms:

$$
\mathbb{E}\!\left[\|\hat{\boldsymbol{\mu}}_r - \hat{\boldsymbol{\mu}}_g\|_2^2\right] = \|\boldsymbol{\mu}_r - \boldsymbol{\mu}_g\|_2^2 + \frac{\operatorname{Tr}(\boldsymbol{\Sigma}_r)}{n_r} + \frac{\operatorname{Tr}(\boldsymbol{\Sigma}_g)}{n_g} \tag{23-33}
$$

Moreover, PSD-cone convexity makes the fidelity functional $\Phi(\mathbf{X},\mathbf{Y})=\sup_{\mathbf{C}}\operatorname{Tr}(\mathbf{C})$ jointly concave (Uhlmann–Lieb theorem). Multivariate Jensen's inequality lowers the expected cross term, proving positive finite-sample bias $\mathbb{E}[\widehat{\mathrm{FAD}}]\ge \mathrm{FAD}_\infty$:

$$
\mathbb{E}\!\left[\Phi\!\left(\widehat{\boldsymbol{\Sigma}}_r,\, \widehat{\boldsymbol{\Sigma}}_g\right)\right] \le \Phi\!\left(\mathbb{E}[\widehat{\boldsymbol{\Sigma}}_r],\, \mathbb{E}[\widehat{\boldsymbol{\Sigma}}_g]\right) = \Phi(\boldsymbol{\Sigma}_r,\, \boldsymbol{\Sigma}_g) \tag{23-34}
$$

**Symbols**: $\widehat{\boldsymbol{\Sigma}}_r,\widehat{\boldsymbol{\Sigma}}_g$ are unbiased sample covariances. Drawing two standard-normal samples per side yields exact expected bias $3-4/\pi>0$. When extrapolating against $1/n$, fix the $d/n$ ratio and check intercept stability via resampling.

![Figure 23-SVG-2: InfoNCE ln K ceiling and PSD eigenvalue truncation geometry](../figures_en/svg/svg_ch23_infonce_psd.svg)

**How to read Figure 23-SVG-2**: Left shows the $\ln K\approx 3.47\ \mathrm{nats}$ ceiling at $K=32$. Right shows how symmetrized `eigvalsh` and $\lambda_k^+=\max(\lambda_k,0)$ project rank-deficient matrices onto the PSD cone, connecting to the positive finite-sample bias in Eq. `(23-34)`.

> **Failure boundary**: Small batches cap the InfoNCE bound at $\ln K$, limiting fine-grained acoustic discrimination. FAD relies on a single Gaussian embedding assumption, so multimodal distributions or `16 kHz` VGGish features scored on `48 kHz` music can miss severe perceptual defects.

<a id="sec-23-3-simr"></a>

<a name="sec-23-3-2"></a>

### 23.3.2 Rationalized Derivation of `SIM-r` Vocoder Coloration Bias (Echoing Ch 15 §15.3.3)

**Physical intuition**: Suppose a lossy codec or vocoder injects a shared "metallic" coloration vector $\beta_{\mathrm{col}}\mathbf{c}$ into every reconstructed waveform. Computing cosine similarity against a resynthesized reference (`SIM-r`) pulls both embeddings toward $\mathbf{c}$ and adds a spurious positive inner product $+\beta_{\mathrm{col}}^2$. By contrast, comparing directly against the raw recording (`SIM-o`) omits that shared coloration term and penalizes timbre distortion honestly.

**2D right-triangle mental-math check**: On orthonormal axes $\{\mathbf{u}, \mathbf{c}\}$ ($\mathbf{u}$ for true timbre, $\mathbf{c}$ for coloration), let the raw reference be unit vector $\mathbf{e}_{\mathrm{ref}} = \mathbf{u}$. A lossy vocoder maps audio to $4\mathbf{u} + 3\mathbf{c}$ (norm `5`), normalizing to $\mathbf{e}_{\mathrm{resyn}} = \mathbf{e}_{\mathrm{gen}} = \frac{4}{5}\mathbf{u} + \frac{3}{5}\mathbf{c}$. Mental math gives $\mathrm{SIM\text{-}o} = \frac{4}{5} = \mathbf{0.8}$, penalizing the coloration honestly, while $\mathrm{SIM\text{-}r} = \frac{16+9}{25} = \mathbf{1.0}$ reports a fake perfect score.

**3D orthonormal rationalized proof**: Introduce a third unit axis $\mathbf{v}_1$ orthogonal to $\{\mathbf{u}, \mathbf{c}\}$ for new-sentence lexical content. Set raw reference $\mathbf{e}_{\mathrm{ref}} = \mathbf{u}$, resynthesized reference $\tilde{\mathbf{e}}_{\mathrm{resyn}} = \alpha\mathbf{u} + \beta_{\mathrm{col}}\mathbf{c}$ ($\alpha > 0,\ \beta_{\mathrm{col}} \ge 0$), and cross-sentence generation $\tilde{\mathbf{e}}_{\mathrm{gen}} = \gamma\mathbf{u} + \beta_{\mathrm{col}}\mathbf{c} + \eta\mathbf{v}_1$ ($\gamma > 0,\ \eta \ge 0$). Normalizing and taking orthonormal inner products gives both similarities:

$$
\mathrm{SIM\text{-}o} = \frac{\gamma}{\sqrt{\gamma^2 + \beta_{\mathrm{col}}^2 + \eta^2}}, \qquad \mathrm{SIM\text{-}r} = \frac{\alpha\gamma + \beta_{\mathrm{col}}^2}{\sqrt{\alpha^2 + \beta_{\mathrm{col}}^2}\,\sqrt{\gamma^2 + \beta_{\mathrm{col}}^2 + \eta^2}}
$$

Here, $\alpha$ and $\gamma$ are the true-timbre weights of the resynthesized reference and generated utterance, $\beta_{\mathrm{col}}$ is shared vocoder coloration strength, and $\eta$ is new-sentence content shift. Let $D_g = \sqrt{\gamma^2 + \beta_{\mathrm{col}}^2 + \eta^2} > 0$. Combining $\mathrm{SIM\text{-}r} - \mathrm{SIM\text{-}o}$ over a common denominator and rationalizing $\alpha - \sqrt{\alpha^2 + \beta_{\mathrm{col}}^2}$ via its conjugate yields:

$$
\begin{aligned}
\alpha - \sqrt{\alpha^2 + \beta_{\mathrm{col}}^2}
&= \frac{\alpha^2 - (\alpha^2 + \beta_{\mathrm{col}}^2)}{\alpha + \sqrt{\alpha^2 + \beta_{\mathrm{col}}^2}}
= \frac{-\beta_{\mathrm{col}}^2}{\alpha + \sqrt{\alpha^2 + \beta_{\mathrm{col}}^2}}, \\
D_g\sqrt{\alpha^2 + \beta_{\mathrm{col}}^2}\,\bigl(\mathrm{SIM\text{-}r} - \mathrm{SIM\text{-}o}\bigr)
&= \beta_{\mathrm{col}}^2 + \gamma\!\left(\alpha - \sqrt{\alpha^2 + \beta_{\mathrm{col}}^2}\right)
= \beta_{\mathrm{col}}^2\!\left(1 - \frac{\gamma}{\alpha + \sqrt{\alpha^2 + \beta_{\mathrm{col}}^2}}\right).
\end{aligned}
$$

The left-hand prefactor $D_g\sqrt{\alpha^2+\beta_{\mathrm{col}}^2}$ is strictly positive, while the right-hand side factors out the nonnegative coloration square $\beta_{\mathrm{col}}^2$. Three corollaries and degenerate limits follow immediately:

1. **Zero-coloration limit ($\beta_{\mathrm{col}} = 0$)**: The right-hand side vanishes identically, so $\mathrm{SIM\text{-}r} \equiv \mathrm{SIM\text{-}o}$.
2. **Universal positive bonus ($\beta_{\mathrm{col}} > 0$ and $\gamma \le \alpha$)**: Same-utterance resynthesis retains at least as much true timbre as cross-sentence generation ($\gamma \le \alpha < \alpha + \sqrt{\alpha^2 + \beta_{\mathrm{col}}^2}$). The bracketed factor stays strictly positive, forcing $\mathrm{SIM\text{-}r} > \mathrm{SIM\text{-}o}$.
3. **Zero-timbre rank inversion**: When true timbre vanishes ($\alpha,\gamma \to 0^+$), $\mathrm{SIM\text{-}o} \to 0$ flags the failure, whereas $\mathrm{SIM\text{-}r} \to \beta_{\mathrm{col}}/\sqrt{\beta_{\mathrm{col}}^2 + \eta^2} > 0$ stays artificially high. A heavily colored weak model can therefore beat a high-fidelity model on `SIM-r` whenever its coloration bonus outweighs its timbre gap (see [Ch 15 §15.3.3](15_evaluation-benchmarks-selection.md#sec-15-3-3), Figure 15-SVG, and `E15-06`).

> **Failure boundary**: `SIM-r` is admissible only as an auxiliary ablation when two candidate systems share one frozen vocoder verbatim. Cross-model and cross-codec speaker evaluations must standardize exclusively on `SIM-o`.

<a id="sec-23-3-bt-elo"></a>

<a name="sec-23-3-3"></a>

### 23.3.3 Bradley–Terry Win-Probability Model, Elo MLE & Swap-Order Debiasing (Echoing Ch 15 §15.7.1)

**Statistical intuition**: Incremental online Elo scores drift with match ingestion order. Modern blind speech arenas instead fit order-invariant **Bradley–Terry (BT)** maximum likelihood estimates, assigning log-strength vector $\boldsymbol{\beta} = (\beta_1, \dots, \beta_M)^\top$ to $M$ systems so pairwise win odds depend only on strength differences.

**Two-system mental-math anchor**: Suppose systems $A$ and $B$ compete in 40 blind trials, with $A$ winning 30 and $B$ winning 10 (empirical win rate $\frac{3}{4}$). Fix zero-sum centering $\beta_A + \beta_B = 0$. Setting the first derivative to zero gives $\sigma_{\mathrm{sig}}(\beta_A - \beta_B) = \frac{3}{4}$, so $\beta_A - \beta_B = \ln 3 \approx 1.10$. Scaling by $400/\ln 10 \approx 173.7$ yields an Elo gap of roughly `191` points (`1095` vs. `905` around center `1000`).

**Log-likelihood concavity, stationary optimality & anchoring uniqueness**: Let $w_{ij}$ count wins of system $i$ over $j$, let $n_{ij} = w_{ij} + w_{ji}$ be total matches between them, and let $p_{ij} = \sigma_{\mathrm{sig}}(\beta_i - \beta_j) = \bigl(1 + e^{-(\beta_i - \beta_j)}\bigr)^{-1}$. The full log-likelihood reads:

$$
\ell(\boldsymbol{\beta}) = \sum_{i \neq j} w_{ij}\ln p_{ij} = \sum_{i < j}\Bigl(w_{ij}(\beta_i - \beta_j) - n_{ij}\ln\bigl(1 + e^{\beta_i - \beta_j}\bigr)\Bigr)
$$

Because $\ell(\boldsymbol{\beta})$ depends solely on aggregate counts $w_{ij}$ and $n_{ij}$, it is strictly invariant to match order. Using $\frac{\mathrm{d}}{\mathrm{d}z}\ln(1 + e^z) = \sigma_{\mathrm{sig}}(z)$, differentiating with respect to $\beta_i$ and setting the gradient to zero yields:

$$
\frac{\partial \ell}{\partial \beta_i} = \sum_{j \neq i}\bigl(w_{ij} - n_{ij}\,p_{ij}\bigr) = 0 \iff \sum_{j \neq i} w_{ij} = \sum_{j \neq i} n_{ij}\,p_{ij}
$$

At the stationary point, every system's observed total wins match its model-expected total wins exactly. Define nonnegative edge weights $a_{ij} = n_{ij}\,p_{ij}(1 - p_{ij}) \ge 0$. The Hessian $\mathbf{H}_{\mathrm{BT}} = \nabla^2 \ell(\boldsymbol{\beta})$ has diagonal entries $-\sum_{j \neq i} a_{ij}$ and off-diagonal entries $+a_{ij}$, equaling the negative weighted comparison-graph Laplacian $-\mathbf{L}_{\mathrm{BT}}$. For any nonzero vector $\mathbf{v} \in \mathbb{R}^M$:

$$
\mathbf{v}^\top \mathbf{H}_{\mathrm{BT}} \mathbf{v} = -\mathbf{v}^\top \mathbf{L}_{\mathrm{BT}} \mathbf{v} = -\sum_{i < j} a_{ij}(v_i - v_j)^2 \le 0
$$

This nonpositive quadratic form proves $\ell(\boldsymbol{\beta})$ is globally concave on $\mathbb{R}^M$. Translation invariance $p_{ij}(\boldsymbol{\beta} + c\mathbf{1}) = p_{ij}(\boldsymbol{\beta})$ makes the all-ones vector $\mathbf{1}$ span the null space. When the directed win graph is strongly connected (ruling out undefeated islands) and anchored by $\sum_{k=1}^M \beta_k = 0$, the negative log-likelihood is strictly convex with a unique global MLE $\hat{\boldsymbol{\beta}}$. Mapping linearly to the 400-point Elo scale via $R_i = R_0 + \frac{400}{\ln 10}\hat{\beta}_i$ matches $p_{ij} = (1 + 10^{(R_j - R_i)/400})^{-1}$ identically (see [Ch 15 §15.7.1](15_evaluation-benchmarks-selection.md#sec-15-7-1)).

**Position-swap dual-order debiasing**: LLM judges often exhibit first-position bias $\delta_{\mathrm{pos}} \in \mathbb{R}$, preferring whichever clip plays first. Write forward $(i, j)$ and reversed $(j, i)$ win probabilities jointly as $p_{i \succ j}^{\mathrm{fwd}} = \sigma_{\mathrm{sig}}(\beta_i - \beta_j + \delta_{\mathrm{pos}})$ and $p_{i \succ j}^{\mathrm{rev}} = \sigma_{\mathrm{sig}}(\beta_i - \beta_j - \delta_{\mathrm{pos}})$. Scoring every pair in both orders ($n_{ij}^{\mathrm{fwd}} = n_{ij}^{\mathrm{rev}}$) cancels position bias exactly in log-odds space:

$$
\frac{1}{2}\left(\operatorname{logit} p_{i \succ j}^{\mathrm{fwd}} + \operatorname{logit} p_{i \succ j}^{\mathrm{rev}}\right) = \frac{1}{2}\Bigl[(\beta_i - \beta_j + \delta_{\mathrm{pos}}) + (\beta_i - \beta_j - \delta_{\mathrm{pos}})\Bigr] = \beta_i - \beta_j
$$

Here, $\operatorname{logit}(p) = \ln\frac{p}{1 - p}$ denotes log-odds. In a joint BT MLE that includes intercept $\delta_{\mathrm{pos}}$, symmetric swap-order evaluation absorbs playback-order bias cleanly into $\delta_{\mathrm{pos}}$ without corrupting system rankings.

> **Failure boundary**: The BT model assumes one-dimensional transitive strength. Intransitive cycles (A beats B in quiet speech, B beats C in noise, C beats A on emotion) or `100%` undefeated systems distort or diverge the 1D MLE, requiring per-scenario leaderboards and weak Gaussian prior regularization.

<a id="e23-03"></a>

#### E23-03: Proof & Degenerate-Limit Check (§23.3 · Machine Check `--exercise E23-03`)

**Problem**: A CLAP audio–text task has true mutual information $I(A;T) = 5.0\ \mathrm{nats}$, but training uses batch size $K = 32$. What is the hard ceiling on the InfoNCE lower bound $\ln K - \mathcal{L}_{\mathrm{InfoNCE}}$ imposed by candidate count?

<details>
<summary>Hint</summary>

Recall Eq. `(23-26)` $I(A; T) \ge \ln K - \mathcal{L}_{\mathrm{InfoNCE}}$ and note the nonnegative floor of multiclass cross-entropy $\mathcal{L}_{\mathrm{InfoNCE}}$.

</details>

<details>
<summary>Key Step</summary>

Because 1-of-$K$ Softmax cross-entropy satisfies $\mathcal{L}_{\mathrm{InfoNCE}} \ge 0$ (approaching $0$ only as positive probability approaches $1$), the lower bound cannot exceed $\ln K$.

</details>

<details>
<summary>Final Answer</summary>

The InfoNCE lower bound cannot exceed $\ln 32 \approx \mathbf{3.4657\ \mathrm{nats}}$. Reaching true mutual information $5.0\ \mathrm{nats}$ requires at least $K \ge \lceil e^5 \rceil = \mathbf{149}$ candidates—a necessary condition, though not sufficient for tightness.

</details>

---

<a name="sec-23-4"></a>

## 23.4 First-Order Ambisonics (FOA) Core Laws & Ch 18 Equivariance Index

This section shares the right-handed 3D coordinate system of [Chapter 18 §18.3](18_spatial-array-enhancement-bridge.md#sec-18-3) (front $+x$, left $+y$, up $+z$; azimuth $\phi$ positive left, elevation $\theta_{\mathrm{el}}$ positive up). Engineering interfaces, physical microphone front-ends, and wearable latency walls live in [Chapter 18 §18.3–§18.4](18_spatial-array-enhancement-bridge.md#sec-18-3). This section concentrates the core equations checked by `verify_gate3.py` together with the complete first- and higher-order **Wigner-D spherical-harmonic rotation group and FuMa-to-AmbiX conversion proofs** (§23.4.3).

<a name="sec-23-4-1"></a>

### 23.4.1 AmbiX Encoding, Active Sound Intensity & Diffuseness

A far-field plane wave from unit direction $\vec{u}=[\cos\theta_{\mathrm{el}}\cos\phi,\ \cos\theta_{\mathrm{el}}\sin\phi,\ \sin\theta_{\mathrm{el}}]^\top$ encodes into four AmbiX (ACN/SN3D) channels, defining active intensity $\vec{I}_a$, local energy $E$, and diffuseness $\psi$:

$$
\mathbf{b}_{\mathrm{FOA}}(k,\ell) = \begin{bmatrix} W_{\mathrm{FOA}}(k,\ell) \\ Y(k,\ell) \\ Z(k,\ell) \\ X(k,\ell) \end{bmatrix} = \begin{bmatrix} 1 \\ u_y \\ u_z \\ u_x \end{bmatrix} S(k,\ell) \tag{23-35}
$$

where $[u_x,u_y,u_z]^\top$ is the far-field arrival unit vector and $S(k,\ell)$ is the source STFT complex envelope.

$$
\vec{I}_a(k,\ell) = \operatorname{Re}\!\left\{W_{\mathrm{FOA}}^*(k,\ell)\,\vec{V}(k,\ell)\right\} = \operatorname{Re}\!\left\{W_{\mathrm{FOA}}^*\begin{bmatrix} X \\ Y \\ Z \end{bmatrix}\right\}, \qquad E(k,\ell) = \frac{1}{2}\!\left(\lvert W_{\mathrm{FOA}}\rvert^2 + \|\vec{V}\|_2^2\right) \tag{23-36}
$$

where $W_{\mathrm{FOA}}^*$ is conjugated omnidirectional pressure and $\vec{V}=[X,Y,Z]^\top$ is normalized particle velocity.

$$
\psi = 1 - \frac{\|\mathbb{E}[\vec{I}_a]\|_2}{\mathbb{E}[E]} \in [0, 1] \tag{23-38}
$$

**Symbols**: $W_{\mathrm{FOA}}$ is zero-order pressure and $\vec{V}=[X,Y,Z]^\top$ is first-order particle velocity. By AM-GM, $\|\vec{I}_a\|_2\le E$ always holds: a single free-field plane wave has $\psi=0$, whereas six orthogonal isotropic waves give $\psi=1$. Both Ch 18 §18.3 and `verify_gate3.py` verify exact DOA recovery and energy bounds.

<a id="sec-23-4-4"></a>
<a name="sec-23-4-2"></a>

### 23.4.2 $\mathrm{SO}(3)$ Rotation Covariance & Phase-Destructive Codec Attenuation

For any 3D rotation $\mathbf{R}\in\mathrm{SO}(3)$, applying $\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R})=\operatorname{diag}(1,\mathbf{P}_{\mathrm{ACN}}\mathbf{R}\mathbf{P}_{\mathrm{ACN}}^\top)$ transforms active intensity covariantly while preserving its Euclidean norm. Per-order norm preservation alone does not guarantee equivariance—for example, $\operatorname{diag}(1,-1,-1)$ flips directions—so checks must compare full vectors. If an independent per-channel codec adds relative phase shift $\Delta\phi_c$ on axis $c$, reconstructed intensity attenuates by $\cos(\Delta\phi_c)$:

$$
\vec{I}_a' = \operatorname{Re}\!\left\{W_{\mathrm{FOA}}^* (\mathbf{R}\vec{V})\right\} = \mathbf{R}\,\vec{I}_a, \qquad \|\vec{I}_a'\|_2 = \sqrt{\vec{I}_a^\top \mathbf{R}^\top \mathbf{R}\vec{I}_a} = \|\vec{I}_a\|_2 \tag{23-41}
$$

$$
\hat{I}_{a,c} = \operatorname{Re}\!\left\{W_{\mathrm{FOA}}^*\, u_c\, S\, e^{\mathrm{j}\Delta\phi_c}\right\} = \lvert S\rvert^2\, u_c \cos(\Delta\phi_c), \qquad c \in \{x, y, z\} \tag{23-42}
$$

**Symbols**: $\vec{I}_a'$ is rotated intensity and $\Delta\phi_c$ is dipole phase drift relative to $W_{\mathrm{FOA}}$. At $\pm\pi/2$ drift, localization vanishes on axis $c$; past $\pi/2$, the image mirrors across the origin. Mono downmix collapses $\|\vec{I}_a^{\mathrm{mono}}\|_2=0$ and $\psi=1$. Complete first- and higher-order Wigner-D proofs and the FuMa-to-AmbiX linear map follow directly in §23.4.3 below.

<a id="sec-23-4-wigner"></a>

<a name="sec-23-4-3"></a>

### 23.4.3 Wigner-D Rotation Matrices, Closed-Form FOA/HOA Rotation Group & FuMa-to-AmbiX Conversion

**Physical intuition**: When a listener wearing smart glasses rotates their head by $\mathbf{R} \in \mathrm{SO}(3)$, a far-field arrival unit vector transforms in device coordinates from $\vec{u}$ to $\vec{u}' = \mathbf{R}\vec{u}$. Real spherical harmonics decompose by order $n = 0, 1, 2, \dots$ into mutually orthogonal $(2n+1)$-dimensional invariant subspaces, so every 3D rotation mixes channels orthogonally within each order without cross-order leakage.

**90-degree counterclockwise $+z$-rotation mental-math check**: Place a source straight ahead at $\vec{u} = [1, 0, 0]^\top$, encoded in AmbiX as $\mathbf{b}_{\mathrm{AmbiX}} = [W_{\mathrm{FOA}}, Y, Z, X]^\top = [1, 0, 0, 1]^\top$. Rotating $90^\circ$ counterclockwise around $+z$ moves the arrival vector directly left to $\vec{u}' = [0, 1, 0]^\top$, yielding $\mathbf{b}'_{\mathrm{AmbiX}} = [1, 1, 0, 0]^\top$. Zero-order pressure $W_{\mathrm{FOA}} = 1$ stays untouched, dipole energy rotates cleanly from $X = 1$ to $Y = 1$, and total acoustic energy $E = \frac{1}{2}(1^2 + 1^2) = 1$ is exactly conserved.

**First-order real Wigner-D closed form & energy-conservation proof**: Let $\vec{V} = [X, Y, Z]^\top$ be the Cartesian particle-velocity vector, ordered in AmbiX ACN `(0, 1, 2, 3)` as $\mathbf{b}_{\mathrm{AmbiX}} = [W_{\mathrm{FOA}}, Y, Z, X]^\top$. Introduce the $3 \times 3$ orthogonal permutation matrix $\mathbf{P}_{\mathrm{ACN}}$ satisfying $\mathbf{P}_{\mathrm{ACN}}[X, Y, Z]^\top = [Y, Z, X]^\top$ and $\mathbf{P}_{\mathrm{ACN}}^\top \mathbf{P}_{\mathrm{ACN}} = \mathbf{I}_3$. This constructs the first-order Wigner-D block $\mathbf{D}^{(1)}(\mathbf{R})$ and full four-channel operator $\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R})$:

$$
\mathbf{P}_{\mathrm{ACN}} = \begin{bmatrix} 0 & 1 & 0 \\ 0 & 0 & 1 \\ 1 & 0 & 0 \end{bmatrix}, \qquad \mathbf{D}^{(1)}(\mathbf{R}) = \mathbf{P}_{\mathrm{ACN}}\,\mathbf{R}\,\mathbf{P}_{\mathrm{ACN}}^\top, \qquad \mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R}) = \begin{bmatrix} 1 & \mathbf{0}^\top \\ \mathbf{0} & \mathbf{D}^{(1)}(\mathbf{R}) \end{bmatrix}
$$

Here, $\mathbf{R} \in \mathrm{SO}(3)$ is a 3D real orthogonal rotation ($\mathbf{R}^\top\mathbf{R} = \mathbf{I}_3,\ \det\mathbf{R} = +1$), and $\mathbf{D}^{(1)}(\mathbf{R})$ is the order-1 real spherical-harmonic Wigner-D matrix. Left-multiplying $\mathbf{b}_{\mathrm{AmbiX}}$ and expanding orthogonality proves three closed-form group properties:

$$
\begin{aligned}
\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R})\,\mathbf{b}_{\mathrm{AmbiX}}
&= \begin{bmatrix} W_{\mathrm{FOA}} \\ \mathbf{P}_{\mathrm{ACN}}\mathbf{R}\mathbf{P}_{\mathrm{ACN}}^\top (\mathbf{P}_{\mathrm{ACN}}\vec{V}) \end{bmatrix}
= \begin{bmatrix} W_{\mathrm{FOA}} \\ \mathbf{P}_{\mathrm{ACN}}(\mathbf{R}\vec{V}) \end{bmatrix}
= \begin{bmatrix} W_{\mathrm{FOA}} \\ Y' \\ Z' \\ X' \end{bmatrix}, \\
\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R})^\top \mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R})
&= \operatorname{diag}\!\left(1,\; \mathbf{P}_{\mathrm{ACN}}\mathbf{R}^\top\mathbf{R}\mathbf{P}_{\mathrm{ACN}}^\top\right) = \mathbf{I}_4, \\
\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R}_2\mathbf{R}_1)
&= \mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R}_2)\,\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R}_1), \qquad
\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R}^{-1}) = \mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R})^\top.
\end{aligned}
$$

The first line proves the order-1 Wigner-D matrix is simply $\mathbf{R}$ conjugated into ACN channel order. The second line proves strict conservation of four-channel Euclidean norm and total energy $E = \frac{1}{2}(\lvert W_{\mathrm{FOA}}\rvert^2 + \|\vec{V}\|_2^2)$. The third line establishes the group homomorphism and shows inverse rotation is an exact matrix transpose requiring no numerical inversion.

**Higher-order HOA ($n \ge 2$) block-diagonal extension**: Across all $(N+1)^2$ ACN/SN3D channels of order-$N$ Ambisonics, each real spherical-harmonic order spans an independent irreducible orthogonal representation $\mathbf{D}^{(n)}(\mathbf{R}) \in \mathrm{SO}(2n+1)$, yielding a strictly block-diagonal rotation operator:

$$
\mathbf{D}_{\mathrm{HOA}}(\mathbf{R}) = \operatorname{blkdiag}\!\left(1,\; \mathbf{D}^{(1)}(\mathbf{R}),\; \mathbf{D}^{(2)}(\mathbf{R}),\; \dots,\; \mathbf{D}^{(N)}(\mathbf{R})\right)
$$

Higher-order blocks $\mathbf{D}^{(n)}(\mathbf{R})$ follow directly from $\mathbf{D}^{(1)}(\mathbf{R})$ via the purely real Ivanic–Ruedenberg recurrence. Because every block is orthogonal, each order's energy sum $\sum_{m=-n}^{n}\lvert B_{n,m}\rvert^2$ is conserved independently under arbitrary 3D rotations.

**Exact FuMa-to-AmbiX (ACN/SN3D) linear conversion**: Legacy B-Format follows the FuMa convention $\mathbf{b}_{\mathrm{FuMa}} = [W_{\mathrm{FOA}}/\sqrt{2},\ X,\ Y,\ Z]^\top$, carrying a $-3\ \mathrm{dB}$ attenuation on omnidirectional pressure and `W-X-Y-Z` channel order. Converting to modern AmbiX (ACN/SN3D) requires one $4 \times 4$ sparse linear matrix $\mathbf{T}_{\mathrm{FuMa}\to\mathrm{AmbiX}}$:

$$
\mathbf{b}_{\mathrm{AmbiX}} = \begin{bmatrix} W_{\mathrm{FOA}} \\ Y \\ Z \\ X \end{bmatrix} = \begin{bmatrix} \sqrt{2} & 0 & 0 & 0 \\ 0 & 0 & 1 & 0 \\ 0 & 0 & 0 & 1 \\ 0 & 1 & 0 & 0 \end{bmatrix} \begin{bmatrix} W_{\mathrm{FOA}}/\sqrt{2} \\ X \\ Y \\ Z \end{bmatrix} = \mathbf{T}_{\mathrm{FuMa}\to\mathrm{AmbiX}}\,\mathbf{b}_{\mathrm{FuMa}}
$$

The first row's $\sqrt{2}$ restores the $-3\ \mathrm{dB}$ FuMa attenuation on $W_{\mathrm{FOA}}$, while the remaining three rows cyclically permute `[X, Y, Z]` to `[Y, Z, X]`. Feeding raw FuMa into an AmbiX pipeline without this map rotates horizontal azimuth by $90^\circ$, scrambles elevation, and shrinks active-intensity norm by $1/\sqrt{2}$ so diffuseness $\psi$ reads artificially high (echoing [Ch 18 §18.4.1](18_spatial-array-enhancement-bridge.md#sec-18-4-1) and `E18-11`).

![Figure 23-SVG-3: FOA spherical harmonic polarity and SO(3) rotation equivariance diagram](../figures_en/svg/svg_ch23_foa_so3.svg)

**How to read Figure 23-SVG-3**: Left illustrates how omnidirectional $W_{\mathrm{FOA}}$ plus dipoles $(Y,Z,X)$ break front-back ambiguity in one frame. Right depicts $\mathrm{SO}(3)$ rotation equivariance alongside the cosine phase-drift attenuation law.

> **Failure boundary**: In near-field speech or strong early reflections, pressure and velocity drift out of phase. Nonzero reactive intensity biases single-frame DOA estimates, requiring diffuseness gating or multi-frame HOA modeling.

<a id="e23-04"></a>

#### E23-04: Proof & Degenerate-Limit Check (§23.4 · Machine Check `--exercise E23-04`)

**Problem**: An ordinary audio codec compresses FOA channels independently and introduces a $120^\circ$ ($2\pi/3$) phase lag on $X$ relative to $W_{\mathrm{FOA}}$. Where is a source located straight ahead ($+x$) localized after reconstruction?

<details>
<summary>Hint</summary>

FOA direction is determined by active intensity $\vec{I}_a \propto \operatorname{Re}(W_{\mathrm{FOA}}^* \cdot [X, Y, Z]^\top)$ in Eq. `(23-42)`; the sign of $\cos(\Delta\phi_x)$ governs front vs. back.

</details>

<details>
<summary>Key Step</summary>

Plug phase lag $\Delta\phi_x = 120^\circ$ into the reconstructed $X$-axis active intensity: $\hat{I}_{a,x} = |S|^2 \cos(120^\circ)$.

</details>

<details>
<summary>Final Answer</summary>

$\hat{I}_{a,x} = \mathbf{-\frac{1}{2}|S|^2 < 0}$: active intensity flips sign and halves in magnitude, mirroring the front ($+x$) source erroneously to **directly behind ($-x$)**.

</details>

---

<a name="sec-23-5"></a>

## 23.5 G/G/1 Kingman Tail Latency & Continuous-Time Markov Turn Hazard

This section derives heavy-traffic queueing divergence, Kolmogorov conservation equations, and competing turn-taking hazards supporting [Chapter 9](09_full-duplex-dialogue.md), [Chapter 10](10_voice-agent-engineering.md), and [Chapter 14](14_streaming-serving-edge.md).

<a id="sec-23-5-2"></a>
<a id="sec-23-5-3"></a>
<a name="sec-23-5-1"></a>

### 23.5.1 Kingman Heavy-Traffic Law, Four-State CTMC & Pause Hazard Competition

<details data-pdf-mode="open-compact"><summary>Derivation: Lindley recursion, idle orthogonality, and Kingman calibration (Eqs. 23-45–23-46)</summary>

For a single inference server with inter-arrival $A_n$, service time $S_n$, net increment $U_n=S_n-A_{n+1}$, and utilization $\rho_{\mathrm{util}}=\lambda\mathbb{E}[S]<1$, waiting times follow Lindley's recursion:

$$
W_{n+1} = \max\!\bigl(0,\; W_n + S_n - A_{n+1}\bigr) \tag{23-45}
$$

Defining idle period $I_n=\max(0,-(W_n+U_n))$ yields orthogonality $W_{n+1}I_n\equiv 0$. Squaring in steady state and taking expectations gives:

$$
\begin{aligned}
\mathbb{E}[W^2] + \mathbb{E}[I^2]
&= \mathbb{E}[W^2] + 2\,\mathbb{E}[W]\,\mathbb{E}[U] + \mathbb{E}[U^2] \\
\Longrightarrow\quad \mathbb{E}[W] &= \frac{\mathbb{E}[U^2] - \mathbb{E}[I^2]}{-2\,\mathbb{E}[U]} = \frac{\sigma_U^2 + (\mathbb{E}[U])^2 - \mathbb{E}[I^2]}{2\,(1/\lambda - \mathbb{E}[S])}.
\end{aligned} \tag{23-46}
$$

Calibrating at both the heavy-traffic limit $\rho_{\mathrm{util}}\to 1^-$ and Poisson arrivals ($c_a^2=1$, where memorylessness gives $\mathbb{E}[I^2]=2(1-\rho_{\mathrm{util}})/\lambda^2$) yields Eq. `(23-47)` and recovers the exact M/G/1 Pollaczek–Khinchine law.

</details>

Combining heavy-traffic and Poisson calibration yields the **Kingman approximation** and **Little's Law**:

$$
W_q^{\mathrm{Kingman}} \approx \frac{\rho_{\mathrm{util}}}{1 - \rho_{\mathrm{util}}}\cdot\frac{c_a^2 + c_s^2}{2}\cdot\mathbb{E}[S], \qquad L_q = \lambda\, W_q \tag{23-47}
$$

**Symbols**: $W_q$ is mean queueing wait, $\rho_{\mathrm{util}}<1$ is server utilization, $c_a^2,c_s^2$ are squared CVs of arrival and service times, $\mathbb{E}[S]$ is mean service time, and $L_q$ is mean queue length. At $\mathbb{E}[S]=20\ \mathrm{ms}$: for $\rho_{\mathrm{util}}=0.8$, M/M/1 ($c_a^2=c_s^2=1$) waits **`80.0 ms`** whereas deterministic M/D/1 ($c_s^2=0$) halves to **`40.0 ms`**; raising $\rho_{\mathrm{util}}$ from `0.50` to `0.95` inflates M/M/1 wait from `20 ms` to `380 ms` (**`19.0×`**).

On the four full-duplex states $\mathcal{S}=\{\mathrm{SILENCE},\,\mathrm{USER},\,\mathrm{SYSTEM},\,\mathrm{OVERLAP}\}$, transition matrix $\mathbf{P}(t)$ solves the **Kolmogorov forward equation** driven by rate generator $\mathbf{Q}_{\mathrm{ctmc}}$ (nonnegative off-diagonals, zero row sums):

$$
\frac{\mathrm{d}\mathbf{P}(t)}{\mathrm{d}t} = \mathbf{P}(t)\mathbf{Q}_{\mathrm{ctmc}}, \qquad \mathbf{P}(0) = \mathbf{I} \quad\Longrightarrow\quad \mathbf{P}(t) = \exp(t\mathbf{Q}_{\mathrm{ctmc}}) = \sum_{k=0}^{\infty}\frac{t^k}{k!}\mathbf{Q}_{\mathrm{ctmc}}^k \tag{23-48}
$$

$$
\mathbf{Q}_{\mathrm{ctmc}} = \begin{bmatrix}
-3.0 & 1.8 & 1.2 & 0.0 \\
1.5 & -2.5 & 0.4 & 0.6 \\
1.2 & 0.3 & -2.3 & 0.8 \\
0.2 & 3.5 & 1.3 & -5.0
\end{bmatrix} \tag{23-49}
$$

**Properties**: Uniformization guarantees $\mathbf{P}(t)\ge\mathbf{0}$, $\mathbf{P}(t)\mathbf{1}=\mathbf{1}$, and the semigroup law $\mathbf{P}(t_1)\mathbf{P}(t_2)=\mathbf{P}(t_1+t_2)$. With yield rate $3.5\ \mathrm{s}^{-1}$ far exceeding barge-in rate $1.3\ \mathrm{s}^{-1}$, this generator converges to the unique stationary distribution **`[0.2912, 0.3606, 0.2629, 0.0853]`** (`8.53%` overlap). `verify_gate3.py` confirms probability conservation, semigroup associativity, and ergodicity to double precision.

After the user pauses at $t=0$, let speaker hazards be $\lambda_{\mathrm{usr}}(t)$ and $\lambda_{\mathrm{sys}}(t)$. Silence survival $S(t)$ and system takeover probability satisfy:

$$
S(t) = \exp\!\left(-\int_0^t \bigl(\lambda_{\mathrm{usr}}(u) + \lambda_{\mathrm{sys}}(u)\bigr)\,\mathrm{d}u\right), \qquad P(\text{sys wins}) = \int_0^{\infty} \lambda_{\mathrm{sys}}(t)\,S(t)\,\mathrm{d}t \tag{23-50}
$$

**Numerical check**: Constant rates $\lambda_{\mathrm{usr}}=1.2\ \mathrm{s}^{-1}$ and $\lambda_{\mathrm{sys}}=2.8\ \mathrm{s}^{-1}$ yield $S(t)=e^{-4t}$ and $P(\text{sys wins})=2.8/4=\mathbf{0.7}$. Across a `250 ms` observation window, silence survival is $S(0.25)=e^{-1}\approx\mathbf{0.3679}$ and system takeover probability is $0.7(1-e^{-1})\approx\mathbf{0.4425}$.

![Figure 86: G/G/1 Kingman heavy-traffic tail latency divergence and four-state turn-taking CTMC probability evolution](../figures_en/fig86_appc_ctmc_gg1_tail_latency.png)

**How to read Fig. 86**: Left `(a)` marks the avalanche region above $\rho_{\mathrm{util}}>0.80$ (`19.0×` jump from `0.50` to `0.95`) and the halving gain of deterministic M/D/1. Right `(b)` overlays four-state cyclic CTMC trajectories (solid) with pre-departure silence survival (dashed).

<details data-pdf-mode="open-compact"><summary>Extension: Non-homogeneous Weibull pause hazard and Fenton–Wilkinson tail convolution (Eqs. 23-51–23-52)</summary>

To model low takeover during brief `150 ms` breaths followed by decisive turn takeover after `300 ms`, apply a Weibull hazard with shape $k>1$ and scale $\eta>0$:

$$
\lambda_{\mathrm{sys}}(t) = \frac{k}{\eta}\left(\frac{t}{\eta}\right)^{k-1}, \qquad S_{\mathrm{sys}}(t) = \exp\!\left(-\int_0^t \lambda_{\mathrm{sys}}(u)\,\mathrm{d}u\right) = \exp\!\left(-\left(\frac{t}{\eta}\right)^{k}\right) \tag{23-51}
$$

Setting $k=1$ recovers constant exponential hazard, while $k=2$ yields linearly rising Rayleigh hazard. For $M$ independent serial lognormal stages $L_m\sim\mathrm{LogNormal}(\mu_m,\sigma_m^2)$, Fenton–Wilkinson moment matching approximates end-to-end $p95$ ($z_{0.95}\approx 1.6449$):

$$
\begin{aligned}
M_1 &= \sum_{m=1}^{M} e^{\mu_m + \sigma_m^2 / 2}, \qquad
V_{\mathrm{tot}} = \sum_{m=1}^{M} \bigl(e^{\sigma_m^2} - 1\bigr) e^{2\mu_m + \sigma_m^2}, \\
\sigma_{\mathrm{eff}}^2 &= \ln\!\left(1 + \frac{V_{\mathrm{tot}}}{M_1^2}\right), \qquad
L_{\mathrm{V2V}}^{(p95)} \approx \frac{M_1}{\sqrt{1 + V_{\mathrm{tot}}/M_1^2}}\,\exp\!\left(1.6449\,\sigma_{\mathrm{eff}}\right).
\end{aligned} \tag{23-52}
$$

Two stages with medians `100 / 200 ms` ($\sigma=0.4$) yield $p95\approx\mathbf{511.2\ \mathrm{ms}}$—within `0.9 ms` of 200k-trial Monte Carlo (`512.1 ms`), whereas summing individual $p95$ values overestimates it at `579.3 ms`.

</details>

> **Failure boundary**: Kingman's approximation can underestimate jitter under very light load or strongly correlated traffic bursts. Homogeneous CTMCs assume memoryless stays, so production turn-taking feeds neural time-varying hazards into non-homogeneous Eq. `(23-50)`.

<a id="e23-05"></a>

#### E23-05: Proof & Degenerate-Limit Check (§23.5 · Machine Check `--exercise E23-05`)

**Problem**: A streaming vocoder has mean service time $\mathbb{E}[S] = 20\ \mathrm{ms}$ under Poisson arrivals ($c_a^2 = 1$) at utilization $\rho_{\mathrm{util}} = 0.75$. Holding mean service constant, enabling CUDA Graph lowers service jitter from exponential ($c_s^2 = 1$) to deterministic ($c_s^2 = 0$). What is the new mean queueing wait $W_q$? (Note: the script additionally verifies $\rho_{\mathrm{util}}=0.8$, giving `80 ms` vs. `40 ms`; solve here for the stated $\rho_{\mathrm{util}}=0.75$.)

<details>
<summary>Hint</summary>

Apply the Pollaczek–Khinchine waiting law in Eq. `(23-47)` with Poisson $c_a^2 = 1$, comparing $c_s^2 = 1$ (M/M/1) against $c_s^2 = 0$ (M/D/1).

</details>

<details>
<summary>Key Step</summary>

Compute congestion factor $\frac{\rho_{\mathrm{util}}}{1 - \rho_{\mathrm{util}}} = \frac{0.75}{1 - 0.75} = 3$ and plug into $W_q = \frac{\rho_{\mathrm{util}}}{1 - \rho_{\mathrm{util}}} \cdot \frac{c_a^2 + c_s^2}{2} \cdot \mathbb{E}[S]$.

</details>

<details>
<summary>Final Answer</summary>

Before optimization ($c_s^2 = 1$), $W_q = 3 \times 1 \times 20 = \mathbf{60.0\ \mathrm{ms}}$; under deterministic service ($c_s^2 = 0$), queueing wait halves exactly to **`30.0 ms`**.

</details>

---

<a name="sec-23-6"></a>

## 23.6 Second-Order Hessian Trace $\operatorname{Tr}(\mathbf{H}_l)$ Quantization & KKT Optimal Allocation

This section proves the theoretical foundation for [Chapter 14](14_streaming-serving-edge.md)'s three-subsystem heterogeneous quantization rule: second-order Hessian perturbation, heavy-tailed 4-bit SQNR collapse, closed-form KKT bit allocation, budget-feasible discrete tiers, and SmoothQuant channel migration.

<a id="sec-23-6-3"></a>
<a id="sec-23-6-1"></a>

<a name="sec-23-6-1"></a>

### 23.6.1 Hessian Trace Theorem, Closed-Form KKT Rule & Four Feasible Discrete Tiers

Near a converged minimum ($\nabla_{\mathbf{w}_l}\mathcal{L}(\mathbf{w}^*)\approx\mathbf{0}$, $\mathbf{H}_l\succeq\mathbf{0}$), block-diagonal second-order Taylor expansion gives:

$$
\Delta\mathcal{L} = \mathcal{L}(\mathbf{w}^* + \Delta\mathbf{w}) - \mathcal{L}(\mathbf{w}^*) \approx \sum_{l=1}^{L} \frac{1}{2}\,\Delta\mathbf{w}_l^\top \mathbf{H}_l\, \Delta\mathbf{w}_l \tag{23-53}
$$

where $\Delta\mathbf{w}_l=\widehat{\mathbf{w}}_l-\mathbf{w}_l^*$ is layer-$l$ quantization error and $\mathbf{H}_l$ is its Hessian (replaced by Gauss–Newton/Fisher at saddles). Under Bennett's high-resolution independence assumption (typically $B_l\ge 4$), rounding error is uniform on $[-\Delta_l/2,+\Delta_l/2]$ with variance $\Delta_l^2/12$. Trace cyclicity gives the expected loss increase:

$$
\begin{aligned}
\mathbb{E}[\Delta\mathcal{L}_l]
&= \frac{1}{2}\,\operatorname{Tr}\!\left(\mathbf{H}_l\,\mathbb{E}\!\left[\Delta\mathbf{w}_l \Delta\mathbf{w}_l^\top\right]\right)
= \frac{1}{2}\,\operatorname{Tr}\!\left(\mathbf{H}_l \cdot \frac{\Delta_l^2}{12}\,\mathbf{I}_{N_l}\right) \\
&= \frac{\Delta_l^2}{24}\,\operatorname{Tr}(\mathbf{H}_l).
\end{aligned} \tag{23-54}
$$

**Numerical check**: On a coupled 12D positive-definite Hessian ($\Delta=0.05$, 20,000 draws), theory (`0.01750`) matches Monte Carlo (`0.01753`) within `0.16%`.

<details data-pdf-mode="open-compact"><summary>Derivation: Hutchinson trace probe, heavy-tailed step width, and convex KKT (Eqs. 23-55–23-58)</summary>

Large models estimate $\operatorname{Tr}(\mathbf{H}_l)$ via Rademacher probes $\mathbf{v}\in\{-1,+1\}^{N_l}$ ($\mathbb{E}[\mathbf{v}\mathbf{v}^\top]=\mathbf{I}_{N_l}$) and Hessian-vector products. Because $v_j^2\equiv 1$, diagonal entries contribute zero estimator variance:

$$
\mathbb{E}_{\mathbf{v}}\!\left[\mathbf{v}^\top \mathbf{H}_l \mathbf{v}\right] = \operatorname{Tr}\!\left(\mathbf{H}_l\,\mathbb{E}[\mathbf{v}\mathbf{v}^\top]\right) = \operatorname{Tr}(\mathbf{H}_l) \tag{23-55}
$$

Uniform quantization step width scales with full dynamic range $R_l=2x_{\max,l}$, so rare outlier channels widen step size for the entire group:

$$
\Delta_l(B_l) = \frac{R_l}{2^{B_l} - 1} \approx R_l\, 2^{-B_l} \quad\Longrightarrow\quad \Delta_l^2 \approx R_l^2 \cdot 4^{-B_l} \tag{23-56}
$$

Define total sensitivity $c_l=\frac{1}{24}\operatorname{Tr}(\mathbf{H}_l)R_l^2$ and per-parameter density $\rho_l=c_l/N_l$. Under average bit budget $\bar{B}$, solve the strictly convex problem:

$$
\min_{\{B_l\}} \sum_{l=1}^{L} c_l\, 4^{-B_l} \qquad \text{s.t.}\quad \sum_{l=1}^{L} N_l B_l \le N_{\mathrm{tot}}\,\bar{B} \tag{23-57}
$$

Setting the Lagrangian gradient to zero yields:

$$
\begin{aligned}
\frac{\partial \mathscr{L}}{\partial B_l} &= -c_l (\ln 4)\, 4^{-B_l} + \nu N_l = 0 \\
\Longrightarrow\quad 2^{-2 B_l^*} = 4^{-B_l^*} &= \frac{\nu}{(\ln 4)\,\rho_l} \\
\Longrightarrow\quad B_l^* &= \frac{1}{2}\log_2 \rho_l - \frac{1}{2}\log_2\!\left(\frac{\nu}{\ln 4}\right).
\end{aligned} \tag{23-58}
$$

Strict convexity ($\nu>0$ binding the budget constraint) and Slater's condition guarantee the unique global minimizer Eq. `(23-59)`.

</details>

Solving Eqs. `(23-57)`–`(23-58)` yields the unique global continuous optimal bit allocation:

$$
B_l^* = \bar{B} + \frac{1}{2}\log_2\!\left(\frac{\rho_l}{\prod_{m=1}^{L} \rho_m^{N_m / N_{\mathrm{tot}}}}\right) \tag{23-59}
$$

**Symbols**: $B_l^*$ is continuous optimal bit width, $\bar{B}$ is average budget, and the denominator is the parameter-weighted geometric mean of sensitivity densities. Differencing any two modules yields the **KKT Golden Rule** $B_a^*-B_b^*=\frac{1}{2}\log_2(\rho_a/\rho_b)$: **every `16×` jump in sensitivity earns `+2.0 bit`**, and `4096×` earns `+6.0 bit`.

Take LLM backbone, audio encoder, and vocoder tail sizes `[7000, 300, 40]` million parameters with sensitivities `[1, 16, 4096]` under a `6.0 bit` budget (**`44,040`** Mbit). Continuous KKT `[5.8856, 7.8856, 11.8856]` cuts proxy loss by **`20.42×`**, whereas naive ceiling `[6, 8, 12]` overshoots budget by `840` Mbit. Under strict budget $\le 44{,}040$ Mbit and the encoder $\ge 8\ \mathrm{bit}$ heavy-tail guardrail (excluding `[6, 5, 12]`), exhaustive search yields four feasible discrete tiers:

| Tier | Bit Widths (Backbone, Encoder, Vocoder Tail) | Mbit | Proxy Loss | Gain vs. Uniform | Feasibility & Deployment Role |
|---|---|---:|---:|---:|---|
| Uniform baseline | `[6, 6, 6]` | `44,040` | `42.8809` | `1.00×` | Strictly feasible reference |
| Continuous KKT | `[5.8856, 7.8856, 11.8856]` | `44,040` | `2.1001` | `20.42×` | Continuous relaxation lower bound |
| **Intra-layer mixed (Tier 1)** | **`[5.875, 8, 12]`** | **`44,005`** | **`2.4329`** | **`17.63×`** | Feasible (`7/8` layers 6b + `1/8` layers 5b, convex mix) |
| **Recommended native (Tier 2)** | **`[5, 8, 16]`** | **`38,040`** | **`6.9092`** | **`6.21×`** | Feasible (`5b + INT8 + FP16`, standard kernels) |
| **Compact integer (Tier 3)** | `[5, 8, 12]` | `37,880` | `6.9189` | `6.20×` | Feasible (needs 12-bit packing) |
| **Mainstream serving (Tier 4)** | `[4, 8, 16]` | `31,040` | `27.4170` | `1.56×` | Feasible (saves `29.5%` VRAM; `W4A16+INT8+FP16`) |

![Figure 87: Per-subsystem Hessian sensitivity KKT optimal bit allocation and heavy-tailed outlier activation SQNR cliff](../figures_en/fig87_appc_hessian_quant_sensitivity.png)

**How to read Fig. 87**: Left `(a)` trims the LLM backbone slightly (`6.0b` to `5.89b`) to fund `7.89b` on the encoder and `11.89b` on the vocoder tail, slashing second-order loss by `20.4×`. Right `(b)` compares equal-variance Gaussian activations (kurtosis `2.98`) against heavy-tailed mixture activations (kurtosis `34.14`), where 4-bit SQNR falls from `16.13 dB` to `4.90 dB` (**`11.23 dB`** drop).

<a id="sec-23-6-4"></a>
<a name="sec-23-6-2"></a>

### 23.6.2 SmoothQuant Equivalent Outlier Channel Smoothing

To tame heavy-tailed outlier activations, divide activation channel $j$ by $s_j>0$ and multiply weight column $j$ by $s_j$ ($\mathbf{S}=\operatorname{diag}(s_1,\dots,s_{d_{\mathrm{in}}})$). Matrix multiplication stays algebraically identical while difficulty migrates onto the weight side:

$$
\mathbf{Y} = \mathbf{X}\mathbf{W}^\top = \bigl(\mathbf{X}\mathbf{S}^{-1}\bigr)\bigl(\mathbf{S}\mathbf{W}^\top\bigr) = \widehat{\mathbf{X}}\widehat{\mathbf{W}}^\top, \qquad s_j = \frac{\max_t \lvert X_{t,j}\rvert^{\alpha_{\mathrm{sq}}}}{\max_o \lvert W_{o,j}\rvert^{1 - \alpha_{\mathrm{sq}}}} \tag{23-60}
$$

**Symbols**: $\mathbf{X},\mathbf{W}$ are activations and weights, and $\alpha_{\mathrm{sq}}\in[0,1]$ controls migration strength. At $\alpha_{\mathrm{sq}}=0.5$, AM-GM proves $s_j^*=\sqrt{M_X/M_W}$ simultaneously minimizes the sum and maximum of rescaled peaks (e.g., $M_X=64, M_W=1 \Rightarrow s_j^*=8$). Skip zero-peak channels by setting $s_j=1$.

![Figure 23-SVG-4: SmoothQuant outlier channel equivalence diagram showing diagonal scaling S^-1 / S migrating activation spikes onto weights](../figures_en/svg/svg_ch23_smoothquant_migration.svg)

**How to read Figure 23-SVG-4**: Left shows sparse activation outlier channels stretching the quantization grid. Center applies $s_j^{-1}$ and $s_j$ while preserving $\mathbf{Y}=\mathbf{X}\mathbf{W}^\top$ identically. Right equalizes both peak ranges (e.g., `64` and `1` balanced to `8` each) inside the safe INT8 envelope.

> **Failure boundary**: Eqs. `(23-53)` and `(23-59)` assume a local quadratic basin and independent cross-layer errors. At extreme bit widths ($B_l\le 2\ \mathrm{bit}$), weights jump out of the local basin and static Hessian traces underpredict degradation, requiring QAT and paralinguistic blind tests.

<a id="e23-06"></a>

#### E23-06: Proof & Degenerate-Limit Check (§23.6 · Machine Check `--exercise E23-06`)

**Problem**: (1) If an audio encoder layer has `256×` higher unit sensitivity than the LLM backbone, how many extra bits should it receive under the KKT Golden Rule? (2) If a channel has activation peak $M_X = 64$ and weight peak $M_W = 1$, what are the balanced peaks after applying optimal SmoothQuant factor $s_j^*$?

<details>
<summary>Hint</summary>

For (1), use the KKT optimal bit difference $\Delta B^* = \frac{1}{2}\log_2(\rho_a / \rho_b)$; for (2), equate scaled activation peak $M_X / s_j$ and scaled weight peak $M_W s_j$.

</details>

<details>
<summary>Key Step</summary>

(1) Substitute $\rho_a / \rho_b = 256 = 2^8$ into $\frac{1}{2}\log_2(2^8)$; (2) solve $M_X / s_j^* = M_W s_j^*$ for geometric-mean scale $s_j^* = \sqrt{M_X / M_W} = \sqrt{64 / 1}$.

</details>

<details>
<summary>Final Answer</summary>

- **(1) Optimal extra bit width**: $\Delta B^* = \mathbf{+4\ \mathrm{bit}}$.
- **(2) SmoothQuant equalization**: Optimal scale $s_j^* = \mathbf{8}$, balancing both activation and weight peaks at $\widehat{M}_X = \widehat{M}_W = \mathbf{8}$.

</details>

---

<a name="sec-23-7"></a>

## 23.7 Gate-3 Mathematical Unification & Zero-GPU Verification Summary

Dozens of equations across this monograph converge onto three unified pillars. First, energy and phase conservation govern time-frequency and spherical-harmonic space (Gates 1A/1B + §23.4). Second, quantization, mutual-information bounds, and optimal transport anchor information bottlenecks (Gates 2a/2b + §23.2–§23.3). Third, online variance control, stochastic turn dynamics, and second-order curvature allocation govern post-training and serving (§23.1, §23.5–§23.6).

![Figure 142: Unified theoretical map linking six Gate-3 advanced math pillars to core engineering and frontier chapters](../figures_en/fig142_concept_gate3_math_unification.png)

**How to read Fig. 142**: The base row lists the four foundational gates (`1A`, `1B`, `2a`, `2b`). The middle row links all six Gate-3 toolboxes (§23.1–§23.6) directly to their home chapters and four frontier extensions, with dashed lines marking queueing tail-latency reuse in streaming serving (Ch 14). Run `.venv/bin/python -m codes.chapters.appendix_c.verify_gate3` from the repository root to verify all six modules in `0.08 s`:

| Proof Module & Self-Check | Core Theorems Verified | Key Machine Results (`verify_gate3.py`) | Consumer Chapters |
|---|---|---|---|
| **§23.1 · [`E23-01`](#e23-01)** | REINFORCE baseline, PPO, DPO/SimPO, $k_3$ KL, GSPO & DiffRO | DPO partition cancel; $k_3$ var `-62.5×`; GSPO linear var `-249.5×`; DiffRO matches FD | Ch 12–13 |
| **§23.2 · [`E23-02`](#e23-02)** | Absorbing CTMC exponential, continuous ELBO & VRPO antithetic | Anti-idempotent matches `expm`; ELBO err `0.0012`; VRPO var `-12,475×` | Ch 17 (DIFFA-2) |
| **§23.3 · [`E23-03`](#e23-03)** | InfoNCE MI bound, PSD-safe FAD, `SIM-r` bias & BT-Elo | Bound approaches `1.28 nats`; perfect-square diagonal hand check equals `2`; rank-def `n=5<d=12` finite real | Ch 7–8, Ch 15 |
| **§23.4 · [`E23-04`](#e23-04)** | FOA AmbiX intensity, Wigner-D rotation group & FuMa map | Exact DOA; free/diffuse $\psi = 0 / 1$; 3D rotation covariance; mono intensity zero | Ch 18 (Arrays) |
| **§23.5 · [`E23-05`](#e23-05)** | G/G/1 Kingman tail latency & 4-state turn CTMC forward ODE | M/M/1 `80 ms` vs. M/D/1 `40 ms`; $\rho:0.5\to 0.95$ jumps `19×`; CTMC conservation | Ch 9–10, Ch 14 |
| **§23.6 · [`E23-06`](#e23-06)** | Second-order Hessian trace, KKT bit allocation & SmoothQuant | Hessian rel err `0.16%`; KKT `-20.42×` loss; heavy-tail 4-bit SQNR `-11.23 dB` | Ch 14, Ch 16/20 |

| Gate-3 Module | Core Mathematical Premise | Required Degenerate-Limit Check | Engineering Compensation |
|---|---|---|---|
| **§23.1 RL & DiffRO** | Absolute continuity, active KL anchor, zero reward shift | $\rho_t\equiv 1$ gives PG; $L=1$ GSPO gives GRPO; $\rho_{\mathrm{ref}}\equiv 1 \Rightarrow k_3=0$ | Filter difficulty ties; tighten $\varepsilon_{\mathrm{GSPO}}$ & KL; run blind listening |
| **§23.2 Diffusion & VRPO** | Independent forward noise, fine reverse steps | Linear $\tau_{\mathrm{mask}}\cdot(1/\tau_{\mathrm{mask}})=1$; $\lvert\mathcal{U}\rvert=1 \Rightarrow \mathcal{I}=0$ | Use block diffusion to cap total correlation; pair antithetic draws |
| **§23.3 InfoNCE & FAD** | Independent marginal negatives; Gaussian embedding fit | Constant score loss $= \ln K$; self-comparison FAD $= 0$ | Audit negative pool; check $1/n$ intercept stability at fixed $d/n$ |
| **§23.4 FOA & $\mathrm{SO}(3)$** | Far-field in-phase plane wave; calibrated channels | Free field $\psi=0$, diffuse $\psi=1$; $\lVert\vec{I}_a\rVert_2$ invariant | Weight by diffuseness or upgrade to HOA; quantize channels jointly |
| **§23.5 Kingman & CTMC** | Stationary independent traffic; irreducible Markov chain | $c_a=c_s=1$ gives M/M/1; $c_s=0$ gives M/D/1; $\mathbf{P}(t)\mathbf{1}=\mathbf{1}$ | Hold $\rho_{\mathrm{util}}<0.75$ headroom; use neural time-varying hazards |
| **§23.6 Hessian & KKT** | Local quadratic basin; independent cross-layer errors | Equal sensitivity gives uniform bits; $\mathbb{E}[\mathbf{v}\mathbf{v}^\top]=\mathbf{I}$ | Switch to QAT at ultra-low bits; add SmoothQuant; lock vocoder FP16 |
