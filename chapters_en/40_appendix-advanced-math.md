# Appendix C: Advanced Mathematical Derivations and Six New Theorem Proofs (T3 Track)

🌐 [简体中文](../chapters/40_appendix-advanced-math.md) ｜ **English**

> **Volume 7 Role and Tiered Reading Contract**: This appendix belongs to **Vol. 7 (Exercises and Appendices)** and hosts the `T3` advanced proofs deferred from the 41 main chapters (Vol. 0–Vol. 6), keeping introductory tracks free of premature proof overhead. It preserves all six foundational Gate-3 proof modules and completes zero-skip proofs, degenerate-limit checks, and falsifiable failure boundaries for six new core theorems (`C-N1`–`C-N6`).
>
> **Handbooks, Kernels, and Interactive Labs**: See [HB-03](../codes/chapters/ch00/research_en/03_training_sft_and_rl_recipes.md#sec-3-1) for distributed RL recipes and [HB-05](../codes/chapters/ch00/research_en/05_exercises_audio_and_labs.md#sec-2-4) for the verification suite. Zero-GPU kernels include the [Gate-3 proof verifier](../codes/chapters/appendix_c/verify_gate3.py) (`0.08 s` across all six modules; run `PYTHONPATH=. .venv/bin/python codes/chapters/appendix_c/verify_gate3.py`, legacy flag `--exercise E23-01..06`) plus five new kernels: [`g19`](../codes/kernels/g19_tmrope_3d_interleaved.py), [`g21`](../codes/kernels/g21_gated_deltanet_wy.py), [`g23`](../codes/kernels/g23_audiosae_sarsteer_svd.py), [`g35`](../codes/kernels/g35_six_rlvr_kl_k3.py), and [`g39`](../codes/kernels/g39_otcfm_bimodal_euler_heun.py). Interactive companions include [Lab 3](../assets/readme/lab/lab03_flow_matching_ode.html?lang=en), [Lab 5](../assets/readme/lab/lab05_grpo_diffro_alignment.html?lang=en), and [Lab 6](../assets/readme/lab/lab06_quantization_vram_spatial.html?lang=en).

Every display equation in this appendix follows the strictly increasing Appendix C namespace `C-1` through `C-56`, obeying the 137 authoritative symbols and 30 collision-prevention rules in [Appendix A](38_appendix-symbols-math.md). Throughout all six modules, forward flow time $\tau$, reverse diffusion time $\tau_{\mathrm{rev}}$, and forward masking time $\tau_{\mathrm{mask}}$ remain strictly separated. Likewise, the asynchronous behavior policy $\pi_{\mathrm{beh}}$ is kept distinct from the old training snapshot $\pi_{\mathrm{old}}$, while the benign orthonormal basis $\mathbf{Q}_{\mathrm{safe}}$, attention query matrix $\mathbf{Q}$, absorbing generator $\mathbf{Q}_{\mathrm{abs}}$, and turn-taking generator $\mathbf{Q}_{\mathrm{ctmc}}$ never share notation.

### Quick Index of Core Theorems in Appendix C

| Module and Source Chapters | Core Theorems Covered (Including `C-N1`–`C-N6`) | Equations | Figures and Kernels |
|---|---|---|---|
| **§C.1 Audio RL and Off-Policy Alignment** (Chapters 24–26) | REINFORCE/PPO/DPO/SimPO, $k_3$ KL, GSPO, DiffRO, **Theorem C-N3 (Three-Distribution Async Off-Policy IS)** | Eq. (C-1)–(C-14) | Fig. 85, Fig. C-1 / `verify_gate3`, `G35` |
| **§C.2 Discrete Diffusion, VRPO, and OT-CFM** (Chapter 35) | Absorbing ELBO, **Theorem C-N4 (VRPO Antithetic Variance and Jensen Rate)**, **Theorem C-N6 (1D Bimodal OT-CFM and Heun)** | Eq. (C-15)–(C-27) | Fig. C-2, Fig. C-3, Fig. 31 / `verify_gate3`, `G39` |
| **§C.3 Backbone Position, State Space, and Safety Steering** (Chapters 12, 16) | **Theorem C-N1 (3D Interleaved TMRoPE)**, **Theorem C-N2 (DeltaNet Spectral Bound and WY Equivalence)**, **Theorem C-N5 (SARSteer Orthogonal Projection)** | Eq. (C-28)–(C-38) | Fig. C-4, Fig. C-5, Fig. C-6 / `G19`, `G21`, `G23` |
| **§C.4 Contrastive Learning and Evaluation Theory** (Chapters 23, 31, 34, 36) | InfoNCE MI lower bound, PSD-safe FAD, `SIM-r` shared bias, Bradley–Terry Elo asymptotic variance and dual-order debiasing | Eq. (C-39)–(C-46) | Fig. C-7 / `verify_gate3` |
| **§C.5 Spatial Acoustics and Spherical Harmonic Rotations** (Chapter 37) | FOA AmbiX active intensity, non-phase-preserving decay, Wigner-D $\mathrm{SO}(3)$ equivariance, HOA and FuMa transform | Eq. (C-47)–(C-50) | Fig. C-8 / `verify_gate3` |
| **§C.6 Queueing Tail Latency and Hessian KKT Quantization** (Chapters 18–19, 21–22) | G/G/1 Kingman heavy-traffic divergence, 4-state CTMC, Weibull/F–W, Hessian-trace KKT allocation and SmoothQuant | Eq. (C-51)–(C-56) | Fig. 86, Fig. 87, Fig. C-9 / `verify_gate3` |

---

<a name="sec-c-1"></a>

## C.1 Audio Reinforcement Learning, Preference Alignment, DiffRO, and Three-Distribution Off-Policy Sampling

This section backs [Chapter 24](24_multimodal-sft-offline-preference.md), [Chapter 25](25_audio-online-rl-optimizers.md), and [Chapter 26](26_audio-online-rl-domains.md). It derives the optimal policy-gradient baseline, asymmetric PPO clipping, DPO/SimPO partition cancellation, $k_3$ KL estimation, GSPO variance compression, DiffRO soft relaxation, and **Theorem C-N3**.

<a name="sec-c-1-1"></a>

### C.1.1 Optimal Policy-Gradient Baseline, Asymmetric PPO Clipping, and DPO/SimPO Partition Cancellation

Sampling discrete audio tokens is non-differentiable, and rewards for naturalness, acoustic reasoning accuracy, or barge-in timing arrive only as a scalar $r(x,y)$ at the end of a full utterance. Policy gradients differentiate through the log-likelihood score identity, offline preference optimization cancels the intractable partition function via the Gibbs optimum, and DiffRO propagates reward gradients through a continuous Gumbel-Softmax relaxation.

**Two-Action Optimal Baseline Hand Check**: Consider a two-action policy $\boldsymbol{\pi} = [\frac{4}{5}, \frac{1}{5}]^\top$ with rewards $\mathbf{r} = [2, 1]^\top$. The score vectors $\mathbf{s}_0 = [\frac{1}{5}, -\frac{1}{5}]^\top$ and $\mathbf{s}_1 = [-\frac{4}{5}, \frac{4}{5}]^\top$ have squared norms in the ratio $16:1$. Weighting rewards by squared score norms yields the optimal baseline $b^* = \frac{\frac{4}{5}\cdot 2\cdot 1 + \frac{1}{5}\cdot 1\cdot 16}{\frac{4}{5}\cdot 1 + \frac{1}{5}\cdot 16} = \frac{6}{5}$, well below the mean baseline `1.8`. Substituting back gives the exact gradient $[\frac{4}{25}, -\frac{4}{25}]^\top$ on both branches with zero variance. In `verify_gate3.py`, a four-action test reduces trace variance from `0.3506` through the mean baseline `0.1623` down to `0.1442`, with expectation drift $< 10^{-12}$ (float64 machine-precision floor).

**Preliminary Derivation — REINFORCE Score Identity and Unbiased Baseline Lemma (Eq. C-1)**: Assume $\pi_\theta(y\mid x)>0$ is differentiable in $\theta$ under dominated convergence. Using $\nabla_\theta\pi_\theta=\pi_\theta\nabla_\theta\ln\pi_\theta$ and the zero derivative of the constant probability sum yields:

$$
\begin{aligned}
\nabla_\theta J(\theta)
&= \sum_{y} r(x,y)\,\nabla_\theta \pi_\theta(y\mid x)
= \mathbb{E}_{y\sim\pi_\theta}\!\left[r(x,y)\,\nabla_\theta \ln\pi_\theta(y\mid x)\right], \\
\mathbb{E}_{y\sim\pi_\theta}\!\left[b(x)\,\nabla_\theta \ln\pi_\theta(y\mid x)\right]
&= b(x)\,\nabla_\theta \!\left(\sum_{y}\pi_\theta(y\mid x)\right) = \mathbf{0}.
\end{aligned} \tag{C-1}
$$

Here, $J(\theta)$ denotes expected return, $\pi_\theta(y\mid x)$ is the policy distribution, $r(x,y)$ is trajectory reward, and $b(x)$ is any action-independent baseline. Writing $\mathbf{s}_\theta=\nabla_\theta\ln\pi_\theta$ and $\hat{\mathbf{g}}_b=(r-b)\mathbf{s}_\theta$, setting the first derivative of trace variance $\mathbb{E}[\|\hat{\mathbf{g}}_b\|_2^2]-\|\nabla_\theta J\|_2^2$ with respect to $b$ to zero—with strictly positive second derivative—gives the unique optimum in Eq. `(C-2)`.

When the score vector has a finite, nonzero second moment, the unique constant baseline minimizing REINFORCE trace variance is:

$$
b^*(x) = \frac{\mathbb{E}_{y\sim\pi_\theta}\!\left[r(x,y)\,\|\nabla_\theta \ln\pi_\theta(y\mid x)\|_2^2\right]}{\mathbb{E}_{y\sim\pi_\theta}\!\left[\|\nabla_\theta \ln\pi_\theta(y\mid x)\|_2^2\right]} \tag{C-2}
$$

Here, $b^*(x)$ denotes the variance-minimizing constant baseline, $r(x,y)$ is scalar reward, and $\nabla_\theta\ln\pi_\theta(y\mid x)$ is the score vector. Rare actions carry larger squared score norms and receive higher weight; when score norms and rewards are roughly independent, Eq. `(C-2)` reduces to the standard mean-value baseline $V(x)$.

During off-policy updates, PPO enforces an asymmetric trust region via a pessimistic lower bound. Defining the per-step clipped surrogate objective and checking which branch of $\min$ wins in each quadrant (taking the interior derivative at kinks) yields:

$$
\begin{aligned}
L^{\mathrm{CLIP}}(\theta) &= \mathbb{E}_{t}\!\left[\min\!\Big(\rho_t(\theta)\,\hat{A}_t,\; \operatorname{clip}\!\bigl(\rho_t(\theta),\, 1-\varepsilon_{\mathrm{clip}},\, 1+\varepsilon_{\mathrm{clip}}\bigr)\hat{A}_t\Big)\right], \\
\nabla_\theta L_t^{\mathrm{CLIP}}(\theta) &= \begin{cases}
\mathbf{0}, & \hat{A}_t > 0 \ \text{and}\ \rho_t(\theta) > 1 + \varepsilon_{\mathrm{clip}}, \\
\mathbf{0}, & \hat{A}_t < 0 \ \text{and}\ \rho_t(\theta) < 1 - \varepsilon_{\mathrm{clip}}, \\
\rho_t(\theta)\,\hat{A}_t\,\nabla_\theta \ln\pi_\theta(y_t\mid x, y_{<t}), & \text{otherwise}.
\end{cases}
\end{aligned} \tag{C-3}
$$

Here, $\rho_t(\theta)=\pi_\theta(y_t\mid x,y_{<t})/\pi_{\mathrm{old}}(y_t\mid x,y_{<t})$ denotes the importance ratio, $\hat{A}_t$ is the advantage estimate, and $\varepsilon_{\mathrm{clip}}\in(0,1)$ is the clipping radius. Gradients vanish only when a positive advantage is over-pushed or a negative advantage is over-suppressed; excursions in the opposite direction retain their full corrective gradient, and the first on-policy step ($\rho_t=1$) reduces to standard policy gradient.

**Preliminary Derivation — KL-Regularized Gibbs Optimum and DPO Partition Cancellation (Eq. C-4)**: Consider the variational objective $\max_{\pi}\ \mathbb{E}_{y\sim\pi}[r(x,y)] - \beta_{\mathrm{DPO}}\, D_{\mathrm{KL}}(\pi\,\|\,\pi_{\mathrm{ref}})$ with $\beta_{\mathrm{DPO}}>0$. Assuming $\pi\ll\pi_{\mathrm{ref}}$ and finite partition function $Z(x)=\sum_y\pi_{\mathrm{ref}}(y\mid x)\exp(r(x,y)/\beta_{\mathrm{DPO}})<\infty$, define $\pi^*(y\mid x)=\pi_{\mathrm{ref}}(y\mid x)\exp(r(x,y)/\beta_{\mathrm{DPO}})/Z(x)$ and rearrange:

$$
\begin{aligned}
\mathbb{E}_{y\sim\pi}\!\left[\ln\frac{\pi(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)} - \frac{r(x,y)}{\beta_{\mathrm{DPO}}}\right]
&= D_{\mathrm{KL}}\!\left(\pi(\cdot\mid x)\,\|\,\pi^*(\cdot\mid x)\right) - \ln Z(x), \\
r(x,y) &= \beta_{\mathrm{DPO}}\ln\frac{\pi^*(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)} + \beta_{\mathrm{DPO}}\ln Z(x).
\end{aligned} \tag{C-4}
$$

Here, $Z(x)$ depends solely on prompt $x$ and $\pi_{\mathrm{ref}}$ denotes the frozen reference policy. By Gibbs' inequality, $\pi\equiv\pi^*$ is the unique minimizer; because the winning and losing trajectories $y_w, y_l$ share the same $x$, taking their difference cancels $\beta_{\mathrm{DPO}}\ln Z(x)$ exactly.

Under the Bradley–Terry preference model with a realizable Gibbs optimum, DPO eliminates the partition function and produces an adaptive gradient weighted by the hard-example factor $\operatorname{sigmoid}(-m_\theta)$:

$$
\nabla_\theta \mathcal{L}_{\mathrm{DPO}}(\theta) = -\beta_{\mathrm{DPO}}\,\operatorname{sigmoid}(-m_\theta)\!\left[\nabla_\theta \ln\pi_\theta(y_w\mid x) - \nabla_\theta \ln\pi_\theta(y_l\mid x)\right] \tag{C-5}
$$

Here, $m_\theta=\beta_{\mathrm{DPO}}\bigl(\ln\frac{\pi_\theta(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)}-\ln\frac{\pi_\theta(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}\bigr)$ denotes the implicit preference margin between preferred trajectory $y_w$ and dispreferred trajectory $y_l$. Misranked pairs push the weight toward `1`, while high-confidence pairs drive it toward `0`.

Replacing the reference-anchored reward with the reference-free, length-normalized implicit reward $r_{\mathrm{SimPO}}(x,y)=\frac{\beta_{\mathrm{SimPO}}}{|y|}\ln\pi_\theta(y\mid x)$ plus a target margin $\gamma_{\mathrm{SimPO}}>0$ eliminates utterance-duration bias in speech preference alignment:

$$
\begin{aligned}
\mathcal{L}_{\mathrm{SimPO}}(\theta) &= -\ln\operatorname{sigmoid}\!\left(\frac{\beta_{\mathrm{SimPO}}}{|y_w|}\ln\pi_\theta(y_w\mid x) - \frac{\beta_{\mathrm{SimPO}}}{|y_l|}\ln\pi_\theta(y_l\mid x) - \gamma_{\mathrm{SimPO}}\right), \\
\nabla_\theta \mathcal{L}_{\mathrm{SimPO}}(\theta) &= -\beta_{\mathrm{SimPO}}\,\operatorname{sigmoid}(-m_{\mathrm{SimPO}})\!\left[\frac{1}{|y_w|}\nabla_\theta\ln\pi_\theta(y_w\mid x) - \frac{1}{|y_l|}\nabla_\theta\ln\pi_\theta(y_l\mid x)\right].
\end{aligned} \tag{C-6}
$$

Here, $\beta_{\mathrm{SimPO}}$ denotes the inverse temperature, $\gamma_{\mathrm{SimPO}}>0$ is the target margin, and $|y_w|, |y_l|$ are the winning and losing token lengths. Finite-difference checks in `verify_gate3.py` confirm analytic gradient errors of `7.92e-12` for Eq. `(C-5)` and `2.20e-11` for Eq. `(C-6)`.

<a name="sec-c-1-2"></a>

### C.1.2 The $k_3$ KL Estimator, GSPO Sequence Variance Compression, and DiffRO Differentiable Bypass

Online audio RL must simultaneously suppress three variance sources: negative KL fluctuations, per-token ratio spikes triggered by sparse MoE routing jitter, and zero gradients across discrete token sampling. Suppose $\pi_\theta$ and $\pi_{\mathrm{ref}}$ share support with $\mathbb{E}_{\pi_\theta}|\ln\rho_{\mathrm{ref}}|<\infty$, where $\rho_{\mathrm{ref}}=\pi_{\mathrm{ref}}/\pi_\theta$. Schulman's $k_3$ estimator adds the zero-mean control variate $\mathbb{E}_{\pi_\theta}[\rho_{\mathrm{ref}}-1]=0$ to guarantee both pointwise non-negativity and exact unbiasedness:

$$
\begin{aligned}
u = \ln \rho_{\mathrm{ref}} &\implies \widehat{D}_{\mathrm{KL}}^{(k_3)}(\rho_{\mathrm{ref}}) = e^u - u - 1 \ge 0 \quad (\forall u\in\mathbb{R}), \\
\mathbb{E}_{y\sim\pi_\theta}\!\left[\widehat{D}_{\mathrm{KL}}^{(k_3)}(\rho_{\mathrm{ref}})\right] &= \sum_{y}\pi_\theta(y)\frac{\pi_{\mathrm{ref}}(y)}{\pi_\theta(y)} - \mathbb{E}_{\pi_\theta}[\ln \rho_{\mathrm{ref}}] - 1 = D_{\mathrm{KL}}(\pi_\theta\|\pi_{\mathrm{ref}}).
\end{aligned} \tag{C-7}
$$

Here, $\rho_{\mathrm{ref}}=\pi_{\mathrm{ref}}/\pi_\theta$ denotes the reference likelihood ratio. On the four-outcome benchmark in `verify_gate3.py` (true KL `0.1236`), $k_3$ cuts estimator variance from `0.2510` under naive $k_1$ down to `0.0040`, a **`62.5×`** reduction. Two counterexamples require caution: missing policy support (such as `[1, 0]` against a uniform reference) introduces bias, while extreme policy shift (`[0.99, 0.01]` against uniform) remains unbiased yet inflates variance from `0.209` to `19.958`.

Under i.i.d. zero-mean Gaussian log-ratio jitter $\Delta_{j,t}\sim\mathcal{N}(0,\sigma_{\mathrm{jit}}^2)$, GSPO (`arXiv:2507.18071`) replaces token-level ratios $\rho_{j,t}=e^{\Delta_{j,t}}$ with the length-$L$ geometric-mean sequence ratio $s_j=\exp\bigl(\frac{1}{L}\sum_{t=1}^L\Delta_{j,t}\bigr)$. By the log-normal variance identity, both log-space and linear ratio variances contract by $1/L$:

$$
\operatorname{Var}(\ln s_j) = \frac{\sigma_{\mathrm{jit}}^2}{L}, \qquad \operatorname{Var}(\rho_{j,t}) = e^{\sigma_{\mathrm{jit}}^2}\!\left(e^{\sigma_{\mathrm{jit}}^2} - 1\right), \qquad \operatorname{Var}(s_j) = e^{\sigma_{\mathrm{jit}}^2/L}\!\left(e^{\sigma_{\mathrm{jit}}^2/L} - 1\right) \approx \frac{\sigma_{\mathrm{jit}}^2}{L} \tag{C-8}
$$

Here, $\Delta_{j,t}=\ln(\pi_\theta/\pi_{\mathrm{old}})$ denotes the single-step log ratio, $\sigma_{\mathrm{jit}}^2$ is per-step routing jitter variance, and $L$ is sequence length (the final approximation holds for $\sigma_{\mathrm{jit}}^2/L\ll 1$). In a simulated $L=64$ batch with 15% routing spikes, log and linear variances shrink by **`69.05×`** and **`249.5×`**, respectively.

![Figure 85: Token-level GRPO versus sequence-level GSPO importance ratio variance compression and Schulman k_3 versus k_1 KL estimator non-negativity and variance reduction](../figures_en/fig85_appc_grpo_gspo_ratio_variance.png)

**Reading Figure 85**: In panel `(a)`, roughly `15%` jittery tokens push GRPO ratio variance to `0.444`, whereas the GSPO geometric mean $s_j$ compresses it to `0.0018` inside `[0.8, 1.2]`. In panel `(b)`, $k_3$ stays strictly non-negative everywhere and cuts variance by `62.5×` relative to $k_1$.

**Preliminary Derivation and Counterexample — Exact Gumbel-Max Distribution and Straight-Through Bias Limit (Eq. C-9)**: Draw $u_v\sim\mathcal{U}(0,1)$ and set $g_v=-\ln(-\ln u_v)$, which has CDF $F(x)=e^{-e^{-x}}$ and density $f(x)=e^{-x-e^{-x}}$. Using independence across vocabulary entries and the substitution $w=Ce^{-g_c}$ recovers the exact Softmax distribution:

$$
P\!\left(c = \arg\max_{v}(z_v + g_v)\right) = \int_{-\infty}^{+\infty} f(g_c) \prod_{v\ne c} F(z_c + g_c - z_v)\,\mathrm{d}g_c = \frac{e^{z_c}}{\sum_{v=1}^{V} e^{z_v}} \tag{C-9}
$$

Here, $z_v$ denotes the $v$-th vocabulary logit and $g_v$ is independent standard Gumbel noise.

**Straight-Through Estimator (STE) Limit-Bias Counterexample (`1/4` vs `3/8`)**: Let a binary logit gap be $a$. The difference of two independent Gumbel variates $G=g_1-g_0$ follows a standard logistic distribution with density $f_G(0)=1/4$. Define soft output $s=\operatorname{sigmoid}((a+G)/T_g)$, hard output $h=\mathbf{1}_{s>1/2}$, and loss $\mathcal{L}(y)=y^3$; the hard expectation $\mathbb{E}[h^3]=\operatorname{sigmoid}(a)$ has true derivative `1/4` at $a=0$. Substituting $u=s$ as $T_g\to 0^+$, the soft gradient integrates to $\int_0^1 3u^2\cdot\frac{1}{4}\,\mathrm{d}u = 1/4$ (unbiased), whereas STE evaluates $\mathcal{L}'(h)=3h^2$ on the hard indicator and yields $\int_{1/2}^1 3\cdot\frac{1}{4}\,\mathrm{d}u = 3/8$. This irreducible bias is reproduced by `verify_gate3.py` as `0.25` versus `0.375`.

DiffRO propagates analytic gradients from a frozen multi-task reward model back to vocabulary logits $z_k$ through the temperature-$T_g$ ($T_g>0$) Gumbel-Softmax relaxation $\tilde{y}_v$:

$$
\frac{\partial \tilde{y}_v}{\partial z_k} = \frac{1}{T_g}\,\tilde{y}_v\bigl(\delta_{vk} - \tilde{y}_k\bigr), \qquad \frac{\partial \mathcal{L}}{\partial z_k} = \frac{1}{T_g}\,\tilde{y}_k\!\left(\frac{\partial \mathcal{L}}{\partial \tilde{y}_k} - \sum_{v=1}^{V}\tilde{y}_v\frac{\partial \mathcal{L}}{\partial \tilde{y}_v}\right) \tag{C-10}
$$

Here, $z_k$ denotes the $k$-th vocabulary logit, $\tilde{y}_v$ is the soft probability at temperature $T_g$, $\delta_{vk}$ is the Kronecker delta, and $\mathcal{L}$ is the reward loss. Sweeping $T_g = 0.2, 1.0, 2.0$ lowers gradient variance from `0.1017` to `0.0080` and `0.0013`, with an analytic gradient check error of `4.84e-11`.

<a name="sec-c-1-3"></a>

### C.1.3 Theorem C-N3: Three-Distribution Asynchronous Off-Policy Importance Sampling and Clipped Bias-Variance Trade-Off

**Engineering Intuition** (continuing [Chapter 25 §25.5.1](25_audio-online-rl-optimizers.md#sec-25-5-1)): In asynchronous RL, the rollout inference engine generates trajectories under a lagging or quantized behavior policy $\pi_{\mathrm{beh}}$. The trainer recomputes log-probabilities on its first forward pass to form an old snapshot $\pi_{\mathrm{old}}$ and then updates $\pi_\theta$ across minibatches (Chapter 25 uses the equivalent aliases $\pi_{\mathrm{rollout}}\equiv\pi_{\mathrm{beh}}$ and $\eta_{\mathrm{drift}}\equiv w_{\mathrm{stale}}$). Omitting the staleness drift factor $w_{\mathrm{stale}}=\pi_{\mathrm{old}}/\pi_{\mathrm{beh}}$ biases gradients, whereas retaining extreme ratios unclipped causes variance to explode.

**Theorem (Theorem C-N3)**: Assume $\pi_\theta \ll \pi_{\mathrm{old}} \ll \pi_{\mathrm{beh}}$, and let the target gradient be $\mathbb{E}_{y\sim\pi_\theta}[g(y)]$ with square-integrable $g(y)=\hat{A}(y)\nabla_\theta\ln\pi_\theta(y)$. Define the true importance ratio $\rho_{\mathrm{true}}(y) = \pi_\theta(y)/\pi_{\mathrm{beh}}(y)$ and the clipped ratio $\bar{\rho}(y) = \min(\rho_{\mathrm{true}}(y), C_{\mathrm{is}})$ for any threshold $C_{\mathrm{is}} > 0$.

1. **Exact Three-Distribution Decomposition and Unbiasedness**: Inserting the positive factor $\pi_{\mathrm{old}}(y)$ and applying a change of measure yields the unbiased estimator $\hat{\mathbf{g}}_{\mathrm{true}} = \rho_{\mathrm{true}}(y)g(y)$:

$$
\rho_{\mathrm{true}}(y) = \frac{\pi_\theta(y)}{\pi_{\mathrm{beh}}(y)} = \underbrace{\frac{\pi_\theta(y)}{\pi_{\mathrm{old}}(y)}}_{\rho_{\mathrm{inner}}(y)} \cdot \underbrace{\frac{\pi_{\mathrm{old}}(y)}{\pi_{\mathrm{beh}}(y)}}_{w_{\mathrm{stale}}(y)}, \qquad \mathbb{E}_{y\sim\pi_{\mathrm{beh}}}\!\left[\rho_{\mathrm{true}}(y)\,g(y)\right] = \mathbb{E}_{y\sim\pi_\theta}\!\left[g(y)\right] \tag{C-11}
$$

Here, $\rho_{\mathrm{inner}}$ denotes the trainer's inner-loop update ratio and $w_{\mathrm{stale}}$ denotes the version and numerical drift ratio between rollout and training engines. Dropping $w_{\mathrm{stale}}$ collapses the expected estimate to $\mathbb{E}_{\pi_\theta}[w_{\mathrm{stale}}^{-1}g]$, leaving a nonzero bias $\mathbb{E}_{\pi_{\mathrm{beh}}}[g] - \mathbb{E}_{\pi_{\mathrm{old}}}[g]$ even on the very first step when $\pi_\theta = \pi_{\mathrm{old}}$.

2. **Upper Bound on Clipped Estimator Bias**: Set $\hat{\mathbf{g}}_C = \bar{\rho}(y)g(y)$. Using $\rho_{\mathrm{true}} - \bar{\rho} = (\rho_{\mathrm{true}} - C_{\mathrm{is}})_+ \ge 0$ together with the Cauchy–Schwarz inequality gives:

$$
\begin{aligned}
\bigl\|\mathrm{Bias}(\hat{\mathbf{g}}_C)\bigr\|_2
&= \left\|\mathbb{E}_{y\sim\pi_{\mathrm{beh}}}\!\left[\bigl(\bar{\rho}(y) - \rho_{\mathrm{true}}(y)\bigr)g(y)\right]\right\|_2
\le \mathbb{E}_{y\sim\pi_{\mathrm{beh}}}\!\left[\bigl(\rho_{\mathrm{true}}(y) - C_{\mathrm{is}}\bigr)_+\,\|g(y)\|_2\right] \\
&\le \sqrt{\mathbb{E}_{\pi_{\mathrm{beh}}}\!\left[(\rho_{\mathrm{true}} - C_{\mathrm{is}})_+^2\right]}\;\sqrt{\mathbb{E}_{\pi_{\mathrm{beh}}}\!\left[\|g(y)\|_2^2\right]}.
\end{aligned} \tag{C-12}
$$

Here, $\mathrm{Bias}(\hat{\mathbf{g}}_C) = \mathbb{E}_{\pi_{\mathrm{beh}}}[\hat{\mathbf{g}}_C] - \mathbb{E}_{\pi_\theta}[g]$ and $\chi^2 = \chi^2(\pi_\theta\|\pi_{\mathrm{beh}}) = \mathbb{E}_{\pi_{\mathrm{beh}}}[\rho_{\mathrm{true}}^2] - 1 < \infty$. Under bounded scores ($\|g\|_2 \le G_{\max}$), applying $(\rho_{\mathrm{true}}-C_{\mathrm{is}})_+ \le \rho_{\mathrm{true}}^2/C_{\mathrm{is}}$ gives $\mathbb{E}_{\pi_{\mathrm{beh}}}[(\rho_{\mathrm{true}}-C_{\mathrm{is}})_+] \le (\chi^2+1)/C_{\mathrm{is}} = O(1/C_{\mathrm{is}})$. If scores are only square-integrable, the final Cauchy–Schwarz bound still vanishes as $o(1)$ by dominated convergence whenever $\chi^2$ is finite.

3. **Second-Moment Compression and Batch MSE Trade-Off**: Expanding $\rho_{\mathrm{true}}^2 - \bar{\rho}^2 = (\rho_{\mathrm{true}} - C_{\mathrm{is}})_+(\rho_{\mathrm{true}} + C_{\mathrm{is}}) \ge 2 C_{\mathrm{is}}(\rho_{\mathrm{true}} - C_{\mathrm{is}})_+$ and decomposing the mean $\bar{\mathbf{g}}_{C,B}$ of $B$ independent samples into orthogonal bias and variance terms gives:

$$
\begin{aligned}
\mathbb{E}_{\pi_{\mathrm{beh}}}\!\left[\|\hat{\mathbf{g}}_C\|_2^2\right] &\le C_{\mathrm{is}}^2\,\mathbb{E}_{\pi_{\mathrm{beh}}}\!\left[\|g\|_2^2\right], \\
\mathbb{E}_{\pi_{\mathrm{beh}}}\!\left[\|\hat{\mathbf{g}}_{\mathrm{true}}\|_2^2\right] - \mathbb{E}_{\pi_{\mathrm{beh}}}\!\left[\|\hat{\mathbf{g}}_C\|_2^2\right] &\ge 2 C_{\mathrm{is}}\,\mathbb{E}_{\pi_{\mathrm{beh}}}\!\left[(\rho_{\mathrm{true}} - C_{\mathrm{is}})_+\,\|g\|_2^2\right], \\
\mathrm{MSE}\!\left(\bar{\mathbf{g}}_{C,B}\right) &= \bigl\|\mathrm{Bias}(\hat{\mathbf{g}}_C)\bigr\|_2^2 + \frac{1}{B}\operatorname{Tr}\!\left(\operatorname{Cov}_{\pi_{\mathrm{beh}}}(\hat{\mathbf{g}}_C)\right).
\end{aligned} \tag{C-13}
$$

Here, even if the unclipped variance diverges, the clipped second moment stays strictly capped at $C_{\mathrm{is}}^2\mathbb{E}[\|g\|_2^2]$. As $C_{\mathrm{is}}$ grows, the bias bound in Eq. `(C-12)` decreases monotonically to `0` while the second moment in Eq. `(C-13)` rises monotonically; under heavy-tailed ratios, a finite batch size $B$ admits a finite optimum $C_{\mathrm{is}}^*(B)$ that strictly outperforms unbiased sampling in MSE.

**Minimal Two-State Hand Check**: Take $\pi_{\mathrm{beh}} = [0.99, 0.01]$, $\pi_{\mathrm{old}} = [0.95, 0.05]$, and $\pi_\theta = [0.90, 0.10]$ with score $g = [1, 1]$ (true expectation `1.0`). State-by-state ratios give $\rho_{\mathrm{inner}} = [0.9474, 2.0000]$ and $w_{\mathrm{stale}} = [0.9596, 5.0000]$, whose product is $\rho_{\mathrm{true}} = [0.9091, 10.0000]$.

The unclipped unbiased estimator suffers a single-sample variance of $0.99(0.9091 - 1)^2 + 0.01(10 - 1)^2 = 0.8182$. Clipping at $C_{\mathrm{is}} = 2.0$ shifts the expectation to `0.9200` (bias `-0.0800`, squared bias `0.0064`), slashes single-sample variance to **`0.0118`** (a **`69.4×`** drop), and cuts total single-sample MSE from `0.8182` to **`0.0182`** (a **`45.0×`** reduction).

**Degenerate Limits and Failure Boundary**: First, letting $C_{\mathrm{is}}\to\infty$ drives bias to zero and restores exact unbiasedness. Second, synchronous execution with $\pi_{\mathrm{beh}}\equiv\pi_{\mathrm{old}}$ sets $w_{\mathrm{stale}}\equiv 1$ and collapses Eq. `(C-11)` to standard two-distribution PPO/GRPO. Conversely, excessive policy lag causing support mismatch—or aggressive clipping below $C_{\mathrm{is}} < 1.2$—systematically suppresses high-advantage exploratory rollouts; production systems should monitor $\lvert\ln w_{\mathrm{stale}}\rvert$, cap asynchronous lag at `1` step, and keep clipping inside `[0.5, 2.0]`.

![Figure C-1: Evolution of six RLVR optimizers and the three-distribution asynchronous off-policy drift ratio loop](../figures_en/svg/svg_v3_v4_03_rlvr_6optimizers_offpolicy.svg)

**Reading Figure C-1**: The lower band maps the $\pi_{\mathrm{beh}}\to\pi_{\mathrm{old}}\to\pi_\theta$ three-distribution ratio chain and clipping guardrail, linking the `G35` zero-GPU kernel directly to Eqs. `(C-11)`–`(C-13)`.

<a name="sec-c-1-4"></a>

### C.1.4 Comparison of Seven Audio RL Algorithms and Production Guardrails

| Algorithm | Gradient Mechanism | Needs $\pi_{\mathrm{ref}}$ | Ratio / Margin Granularity | Dominant Variance Source | Typical Audio and Omni Risk |
|---|---|---|---|---|---|
| **REINFORCE** | Score function with constant baseline | No | Full utterance | Reward scale and long-sequence score norm | Slow convergence on long speech rollouts |
| **PPO** | One-sided clipped token ratio plus Critic | Yes (KL penalty) | Per-token $\rho_t$ | Value error and off-policy drift | Extra Critic model raises long-context VRAM |
| **DPO** | Partition cancellation via Gibbs optimum | Yes | Sequence implicit margin | Offline preference label noise | Favors short utterances or safe templates |
| **SimPO** | Length-normalized average log-likelihood | No | Per-token averaged margin | Distribution drift without reference anchor | Oversized $\gamma_{\mathrm{SimPO}}$ degrades fluency |
| **GRPO** | Group-relative normalization without Critic | Yes ($k_3$ KL) | Per-token $\rho_{j,t}$ | All-tie groups and MoE routing jitter | Zero-variance collapse on ties; MoE blow-up |
| **GSPO** | Length-normalized sequence geometric mean | Yes ($k_3$ KL) | Sequence-level $s_j$ | Sequence-averaged residual ($L\times$ below token) | Reusing PPO $\varepsilon_{\mathrm{clip}}=0.2$ breaks trust region |
| **DiffRO** | Straight-through Gumbel-Softmax bypass | Yes (KL anchor) | Soft token Jacobian | Low-temperature variance and STE bias | Reward overfitting triggers vocoder artifacts |

Group-relative advantages $\hat{A}_j=(r_j-\mu_R)/(\sigma_R+\delta)$ obey a zero-sum identity within every group and collapse identically to zero whenever all candidates tie:

$$
\sum_{j=1}^{G}\hat{A}_j = \frac{\sum_{j=1}^G(r_j - \mu_R)}{\sigma_R + \delta} = 0, \qquad \bigl(\forall j,\, r_j = r_0\bigr) \implies \hat{A}_j \equiv 0 \tag{C-14}
$$

Here, $G$ denotes the group size, $\mu_R$ and $\sigma_R$ are the group reward mean and standard deviation, and $\delta>0$ prevents division by zero. In `verify_gate3.py`, the group-sum error stays $< 10^{-12}$ (float64 machine-precision floor) and the all-tie maximum magnitude is exactly `0.0`. Because frozen token-level rewards can still drift from human perceptual quality, production training must pair $k_3$ KL monitoring with periodic blind listening audits.

---

<a name="sec-c-2"></a>

## C.2 Absorbing Discrete-Diffusion ELBO, VRPO Antithetic Variance, and Bimodal OT-CFM Second-Order Convergence

This section backs [Chapter 35](35_elective-modern-acoustic-generation.md). It covers absorbing-state masked discrete diffusion (DIFFA-2, LLaDA 1.5), **Theorem C-N4** (VRPO antithetic variance reduction and Jensen bias convergence rate), and **Theorem C-N6** (closed-form 1D symmetric bimodal OT-CFM velocity and second-order Heun error bounds).

<a name="sec-c-2-1"></a>

### C.2.1 Absorbing-State Transition Matrix and Continuous-Time ELBO Singularity Cancellation

For a length-$L$ discrete audio token sequence $\mathbf{x}_0\in\{1,\dots,V\}^L$, let forward masking time be $\tau_{\mathrm{mask}}\in[0,1]$ (`0` clean to `1` fully masked). Each position transitions independently and irreversibly at rate $\sigma(\tau_{\mathrm{mask}})\ge 0$ into the absorbing state $\mathrm{[M]}$, giving $S=V+1$ total states. Defining the base generator $\mathbf{Q}_{\mathrm{abs}} = \mathbf{1}\mathbf{e}_{\mathrm{M}}^\top - \mathbf{I}$ and expanding its square using $\mathbf{e}_{\mathrm{M}}^\top\mathbf{1}=1$ yields strict **anti-idempotency**; setting $V=2$ (`[a, b, M]`) and $\Lambda=\ln 2$ gives a minimal hand-checkable transition matrix:

$$
\mathbf{Q}_{\mathrm{abs}}^2 = \bigl(\mathbf{1}\mathbf{e}_{\mathrm{M}}^\top - \mathbf{I}\bigr)^2 = \mathbf{1}(\mathbf{e}_{\mathrm{M}}^\top \mathbf{1})\mathbf{e}_{\mathrm{M}}^\top - 2\mathbf{1}\mathbf{e}_{\mathrm{M}}^\top + \mathbf{I} = -\mathbf{Q}_{\mathrm{abs}}, \qquad
\mathbf{P}(\Lambda = \ln 2) = \begin{bmatrix} 0.5 & 0 & 0.5 \\ 0 & 0.5 & 0.5 \\ 0 & 0 & 1.0 \end{bmatrix} \tag{C-15}
$$

Here, $\mathbf{Q}_{\mathrm{abs}}$ has zero row sums and satisfies $\mathbf{Q}_{\mathrm{abs}}^k=(-1)^{k-1}\mathbf{Q}_{\mathrm{abs}}$ for every $k\ge 1$, while $\mathbf{e}_{\mathrm{M}}$ denotes the one-hot vector for the absorbing state. Because rate matrices at different times commute, summing the exponential power series yields an exact closed-form transition matrix requiring no matrix inversion:

$$
\mathbf{P}(\tau_{\mathrm{mask}}) = \mathbf{I} - \left(\sum_{k=1}^{\infty}\frac{(-\Lambda(\tau_{\mathrm{mask}}))^k}{k!}\right)\mathbf{Q}_{\mathrm{abs}} = \bar{\alpha}_{\tau_{\mathrm{mask}}}\,\mathbf{I} + (1 - \bar{\alpha}_{\tau_{\mathrm{mask}}})\,\mathbf{1}\mathbf{e}_{\mathrm{M}}^\top \tag{C-16}
$$

Here, $\Lambda(\tau_{\mathrm{mask}})=\int_0^{\tau_{\mathrm{mask}}}\sigma(u)\,\mathrm{d}u$ denotes cumulative masking hazard and $\bar{\alpha}_{\tau_{\mathrm{mask}}}=e^{-\Lambda(\tau_{\mathrm{mask}})}\in[0,1]$ is the clean survival probability. At $V=4$ and $\Lambda=0.75$, `verify_gate3.py` confirms agreement with scaling-and-squaring matrix exponentiation to $< 10^{-12}$ (float64 machine-precision floor).

**Preliminary Derivation — Discrete Single-Step Posterior and Per-Position Reverse KL Simplification (Eq. C-17)**: Partition $[0,1]$ into $N$ uniform steps of width $\delta=1/N$. Unmasked tokens incur zero reverse KL; only masked positions ($x_k=\mathrm{[M]}$) contribute. Applying Bayes' rule with single-step survival ratio $\bar{\alpha}_k/\bar{\alpha}_{k-1}$ gives the true reverse posterior, and substituting the network's predicted clean distribution $\hat{\mathbf{p}}_\theta(\cdot\mid\mathbf{x}_k)$ for the one-hot target $\mathbf{e}_{x_0}$ (where the mask-state log-ratio vanishes) simplifies the single-position KL to:

$$
\begin{aligned}
q(x_{k-1} \mid x_k = \mathrm{[M]},\, x_0) &= \frac{\bar{\alpha}_{k-1} - \bar{\alpha}_k}{1 - \bar{\alpha}_k}\,\mathbf{e}_{x_0} + \frac{1 - \bar{\alpha}_{k-1}}{1 - \bar{\alpha}_k}\,\mathbf{e}_{\mathrm{M}}, \\
D_{\mathrm{KL}}\!\left(q(x_{k-1}\mid x_k=\mathrm{[M]}, x_0) \,\|\, p_\theta(x_{k-1}\mid \mathbf{x}_k)\right)
&= \frac{\bar{\alpha}_{k-1} - \bar{\alpha}_k}{1 - \bar{\alpha}_k}\,\bigl(-\ln \hat{p}_\theta(x_0\mid \mathbf{x}_k)\bigr).
\end{aligned} \tag{C-17}
$$

Here, $x_{k-1}$ and $x_k$ denote adjacent discrete-time states and $\hat{p}_\theta(x_0\mid\mathbf{x}_k)$ is the predicted probability of the true clean token. Conditional independence across positions splits the step loss into a sum over $L$ sites, converging as $\delta\to 0^+$ to Eq. `(C-18)`.

Taking the continuous-time limit $\delta\to 0^+$ converts the discrete negative ELBO into a hazard-weighted masked cross-entropy integral:

$$
-\ln p_\theta(\mathbf{x}_0) \le \mathcal{L}_{\mathrm{NELBO}}(\theta) = \int_0^1 \frac{-{\bar{\alpha}}'_{\tau_{\mathrm{mask}}}}{1 - \bar{\alpha}_{\tau_{\mathrm{mask}}}}\,\mathbb{E}_{q(\mathbf{x}_{\tau_{\mathrm{mask}}}\mid \mathbf{x}_0)}\!\left[\sum_{i=1}^{L} \mathbb{I}\!\left[x_{\tau_{\mathrm{mask}},i} = \mathrm{[M]}\right]\bigl(-\ln \hat{p}_\theta(x_{0,i}\mid \mathbf{x}_{\tau_{\mathrm{mask}}})\bigr)\right]\mathrm{d}\tau_{\mathrm{mask}} \tag{C-18}
$$

Here, $\mathcal{L}_{\mathrm{NELBO}}(\theta)$ denotes the negative log-likelihood upper bound, ${\bar{\alpha}}'_{\tau_{\mathrm{mask}}}$ is the survival-rate derivative, and $\mathbb{I}[x_{\tau_{\mathrm{mask}},i}=\mathrm{[M]}]$ indicates masked positions. Under the linear schedule $\bar{\alpha}_{\tau_{\mathrm{mask}}}=1-\tau_{\mathrm{mask}}$, the singular outer weight $1/\tau_{\mathrm{mask}}$ cancels the marginal masking probability $\tau_{\mathrm{mask}}$ in expectation to exactly `1`. For a per-token cross-entropy of $0.40+1.20\tau_{\mathrm{mask}}$, the analytic integral equals **`1.0000 nats`**, matching a 500-step Riemann sum to within `0.0012`.

<a name="sec-c-2-2"></a>

### C.2.2 Theorem C-N4: VRPO Antithetic ELBO Variance Reduction and Jensen Bias Convergence Rate

**Problem Motivation** (continuing [Chapter 35 §35.4.3](35_elective-modern-acoustic-generation.md#sec-35-4-3)): To match the notation of Chapter 35 §35.4.3, this subsection aliases discrete masking time as $\tau_{\mathrm{rev}} \equiv \tau_{\mathrm{mask}} \in [\varepsilon_\tau, 1]$. Because discrete diffusion lacks an exact autoregressive likelihood, LLaDA 1.5 (`arXiv:2505.19223`) and DIFFA-2 (`arXiv:2601.23161`) approximate the preference margin $\hat{\Delta}$ via Monte Carlo ELBO. Since the DPO loss $f(z)=-\ln\operatorname{sigmoid}(z)$ is strictly convex, estimator variance inflates expected loss via Jensen's inequality; meanwhile, sampling time must be truncated to $[\varepsilon_\tau, 1]$ (typically `0.02`) so that the second moment of $1/\tau_{\mathrm{rev}}$ stays finite.

**Theorem (Theorem C-N4)**: Let a single ELBO draw $Z(\tau_{\mathrm{rev}}, \mathbf{u})$ have conditional mean $\mu(\tau_{\mathrm{rev}})$ and conditional variance $v(\tau_{\mathrm{rev}})$ under a fixed total forward-pass budget $N_{\mathrm{mc}} = n_{\tau_{\mathrm{rev}}}\,n_{\mathrm{mask}}$ with even $N_{\mathrm{mc}}$.

1. **Law-of-Total-Variance Optimal Budget Allocation ($n_{\mathrm{mask}}=1$)**: Expanding the variance of the nested sample average $\bar{Z}_{n_{\tau_{\mathrm{rev}}}, n_{\mathrm{mask}}}$ by the law of total variance gives:

$$
\operatorname{Var}\!\left(\bar{Z}_{n_{\tau_{\mathrm{rev}}}, n_{\mathrm{mask}}}\right) = \frac{\operatorname{Var}_{\tau_{\mathrm{rev}}}\!\bigl(\mu(\tau_{\mathrm{rev}})\bigr)}{n_{\tau_{\mathrm{rev}}}} + \frac{\mathbb{E}_{\tau_{\mathrm{rev}}}\!\bigl[v(\tau_{\mathrm{rev}})\bigr]}{N_{\mathrm{mc}}} \tag{C-19}
$$

Here, the second term is invariant for any fixed total budget $N_{\mathrm{mc}}$, whereas the first term decreases strictly with $n_{\tau_{\mathrm{rev}}}$. Consequently, the unique variance-minimizing allocation is $n_{\mathrm{mask}}=1$ and $n_{\tau_{\mathrm{rev}}}=N_{\mathrm{mc}}$, dedicating every forward pass to a distinct time step.

2. **Negative Covariance Under Mirrored Time** ($\tau'_{\mathrm{rev}} = 1 + \varepsilon_\tau - \tau_{\mathrm{rev}}$): Let $\tau_{\mathrm{rev}} \sim \mathcal{U}[\varepsilon_\tau, 1]$. The reflected variable $\tau'_{\mathrm{rev}} = 1 + \varepsilon_\tau - \tau_{\mathrm{rev}}$ shares the exact same marginal distribution $\mathcal{U}[\varepsilon_\tau, 1]$, preserving strict unbiasedness. For any monotone function $h(\tau_{\mathrm{rev}})$ and i.i.d. copies $U, V \sim \mathcal{U}[\varepsilon_\tau, 1]$, the differences $h(U)-h(V)$ and $h(1+\varepsilon_\tau-U)-h(1+\varepsilon_\tau-V)$ always carry opposite signs (or vanish). Expanding the expectation of their product establishes Chebyshev's negative-covariance theorem:

$$
\begin{aligned}
0 &\ge \mathbb{E}\!\Bigl[\bigl(h(U) - h(V)\bigr)\bigl(h(1+\varepsilon_\tau - U) - h(1+\varepsilon_\tau - V)\bigr)\Bigr] \\
&= 2\,\operatorname{Cov}\!\bigl(h(\tau_{\mathrm{rev}}),\, h(\tau'_{\mathrm{rev}})\bigr) \implies \operatorname{Cov}\!\bigl(h(\tau_{\mathrm{rev}}),\, h(\tau'_{\mathrm{rev}})\bigr) \le 0.
\end{aligned} \tag{C-20}
$$

Here, whenever $h$ is strictly monotone and non-constant on $[\varepsilon_\tau, 1]$, the inequality is strict ($\operatorname{Cov} < 0$, correlation $\rho < 0$); for any linear $h$, equality holds with $\rho = -1$ and variance collapses to zero.

3. **Closed-Form Variance Reduction for Antithetic Averaging**: Form a single antithetic pair $\hat{L}_{\mathrm{anti}}^{(1)}=\frac{1}{2}(h(\tau_{\mathrm{rev}})+h(\tau'_{\mathrm{rev}}))$ and average $N_{\mathrm{mc}}/2$ independent pairs into $\hat{L}_{\mathrm{anti}}$ (while sharing time steps and complementary masks $\mathbf{1}-\mathbf{u}$ across the preference gap $h=g_w-g_l$):

$$
\begin{aligned}
\operatorname{Var}\!\left(\hat{L}_{\mathrm{anti}}^{(1)}\right) &= \frac{1 + \rho}{2}\,\operatorname{Var}(h) < \frac{1}{2}\operatorname{Var}(h), \qquad
\operatorname{Var}\!\left(\hat{L}_{\mathrm{anti}}\right) = \frac{1 + \rho}{N_{\mathrm{mc}}}\,\operatorname{Var}(h) = (1 + \rho)\,\operatorname{Var}\!\left(\hat{L}_{N_{\mathrm{mc}}}^{\mathrm{iid}}\right), \\
\operatorname{Var}(h) &= \operatorname{Var}(g_w) + \operatorname{Var}(g_l) - 2\,\operatorname{Cov}(g_w, g_l).
\end{aligned} \tag{C-21}
$$

Here, $\hat{L}_{N_{\mathrm{mc}}}^{\mathrm{iid}}$ denotes the equal-budget i.i.d. estimator. Any negative correlation $\rho < 0$ pushes single-pair variance strictly below half the single-draw variance and scales total-budget variance by $(1+\rho)<1$. On a quadratic-curvature test in `verify_gate3.py`, antithetic pairing preserves the unbiased mean **`0.4167`** while shrinking variance from `0.0869` to $6.97\times 10^{-6}$ (a **`12,475×`** drop). On the Chapter 35 $N_{\mathrm{mc}}=8$ benchmark, combining `1×8 -> 8×1` allocation with complementary antithetic pairing ($\rho=-0.48$) cuts variance from `3.42` to `0.58` (**`5.94×`** overall).

4. $O(1/N_{\mathrm{mc}})$ **Jensen Bias Convergence Rate**: For $f(z)=-\ln\operatorname{sigmoid}(z)$, differentiating twice gives the uniform curvature bound $f''(z)=\operatorname{sigmoid}(z)(1-\operatorname{sigmoid}(z)) \in (0, \frac{1}{4}]$. Expanding $f(\beta_{\mathrm{DPO}}\hat{\Delta})$ around $z_0=\beta_{\mathrm{DPO}}\Delta$ with Lagrange remainder and taking expectations (the linear term vanishes by unbiasedness) proves:

$$
0 \le \mathbb{E}\!\bigl[f(\beta_{\mathrm{DPO}}\hat{\Delta})\bigr] - f(\beta_{\mathrm{DPO}}\Delta) = \frac{1}{2}\,\mathbb{E}\!\Bigl[f''(\xi)\,\beta_{\mathrm{DPO}}^2(\hat{\Delta}-\Delta)^2\Bigr] \le \frac{\beta_{\mathrm{DPO}}^2\,(1+\rho)\,\operatorname{Var}(h)}{8\,N_{\mathrm{mc}}} = O\!\left(\frac{1}{N_{\mathrm{mc}}}\right) \tag{C-22}
$$

Here, $\xi$ lies between $z_0$ and $\beta_{\mathrm{DPO}}\hat{\Delta}$. Positive Jensen bias therefore decays at $O(1/N_{\mathrm{mc}})$ with the same $(1+\rho)$ compression factor; on the Chapter 35 $N_{\mathrm{mc}}=8$ benchmark, bias drops from `0.0230` to `0.0036` (a **`6.4×`** debiasing gain).

| Sampling Strategy ($K=2$, True Value `+0.40`) | Winner Times $\tau_{\mathrm{rev}}^{(w)}$ | Loser Times $\tau_{\mathrm{rev}}^{(l)}$ | Estimated Margin $\widehat{\Delta}$ | Error vs True Value |
|---|---|---|---|---|
| Independent random draws | $(0.20,\ 0.85)$ | $(0.70,\ 0.15)$ | $+0.2925$ | $-0.1075$ |
| Shared times (unpaired) | $(0.20,\ 0.85)$ | $(0.20,\ 0.85)$ | $+0.4025$ | $+0.0025$ |
| **VRPO shared plus antithetic pair** | $(0.20,\ 0.80)$ | $(0.20,\ 0.80)$ | **`+0.4000`** | **`0.0000` (exact linear cancellation)** |

![Figure C-2: Absorbing transition matrix and VRPO antithetic cancellation geometry](../figures_en/svg/svg_ch23_ctmc_vrpo.svg)

![Figure C-3: VRPO Jensen convex-bowl inflation mechanism and complementary antithetic variance reduction geometry](../figures_en/svg/svg_ch17_vrpo_jensen_antithetic.svg)

**Reading Figures C-2 and C-3**: Figure C-2 links the anti-idempotent absorbing generator to symmetric antithetic cancellation, while Figure C-3 illustrates how the Jensen chord height shrinks linearly with estimator variance.

Moreover, when unmasking a parallel subset $\mathcal{U}$ in one step, the KL divergence from the true joint posterior to the product of true marginals equals the exact conditional total correlation:

$$
D_{\mathrm{KL}}\!\left(p(\mathbf{x}_{0,\mathcal{U}}\mid \mathbf{x}_{\tau_{\mathrm{mask}}}) \,\Big\|\, \prod_{i\in\mathcal{U}} p(x_{0,i}\mid \mathbf{x}_{\tau_{\mathrm{mask}}})\right) = \sum_{i\in\mathcal{U}} H(x_{0,i}\mid \mathbf{x}_{\tau_{\mathrm{mask}}}) - H(\mathbf{x}_{0,\mathcal{U}}\mid \mathbf{x}_{\tau_{\mathrm{mask}}}) = \mathcal{I}\!\left(\mathbf{x}_{0,\mathcal{U}} \mid \mathbf{x}_{\tau_{\mathrm{mask}}}\right) \ge 0 \tag{C-23}
$$

Here, $\mathcal{I}(\cdot)$ denotes conditional total correlation and $H(\cdot)$ is Shannon entropy; for single-token unmasking ($|\mathcal{U}|=1$), total correlation vanishes. **VRPO Failure Boundary**: If $h(\tau_{\mathrm{rev}})$ is even-symmetric about the midpoint (such as $(\tau_{\mathrm{rev}}-0.5)^2$), mirrored points yield identical values with $\rho=+1$, doubling variance (`2×`); production jobs must verify empirical $\rho < 0$ before enabling antithetic pairing.

<a name="sec-c-2-3"></a>

### C.2.3 Theorem C-N6: Closed-Form 1D Symmetric Bimodal OT-CFM Marginal Velocity and Second-Order Heun Error Bound

**Geometric Intuition** (continuing [Chapter 35 §35.2.1–§35.2.2](35_elective-modern-acoustic-generation.md#sec-35-2-1) and `G39`): Although every conditional path $x_\tau=(1-\tau)x_0+\tau x_1$ is a straight line, inference particles must follow the posterior-weighted mean velocity of all conditional paths passing through $(x,\tau)$. A bimodal target therefore forces a sharp early fork near the origin followed by straight trajectories once a mode is selected.

**Theorem (Theorem C-N6)**: Let the source follow $x_0\sim\mathcal{N}(0,\sigma_0^2)$ and the target be an equal-weight symmetric mixture $\frac{1}{2}\mathcal{N}(+\mu,\sigma_1^2)+\frac{1}{2}\mathcal{N}(-\mu,\sigma_1^2)$ with $\mu>0$, $\sigma_0>0$, and $\sigma_1\ge 0$, evolving under independent coupling $x_\tau=(1-\tau)x_0+\tau x_1$.

1. **Continuity Equation and Closed-Form Posterior Velocity**: Each conditional density $p_\tau(x\mid x_0,x_1)=\delta(x-x_\tau)$ satisfies the conditional continuity equation; integrating over the joint coupling shows that the MSE-optimal marginal velocity $u_\tau(x)=\mathbb{E}[x_1-x_0\mid x_\tau=x]$ solves $\partial_\tau p_\tau+\partial_x(p_\tau u_\tau)=0$. Introduce an equiprobable mode indicator $s\in\{\pm 1\}$. Conditioned on $s$, the pair $(x_\tau, x_1-x_0)$ is jointly Gaussian with component variance $\sigma_\tau^2=(1-\tau)^2\sigma_0^2+\tau^2\sigma_1^2$ and cross-covariance $\tau\sigma_1^2-(1-\tau)\sigma_0^2$, yielding single-mode velocity $s\mu+\frac{\tau\sigma_1^2-(1-\tau)\sigma_0^2}{\sigma_\tau^2}(x-s\tau\mu)$. Bayes' rule gives posterior odds $\frac{P(s=+1\mid x)}{P(s=-1\mid x)}=\exp(\frac{2\tau\mu x}{\sigma_\tau^2})$, so the posterior mode mean is $m_{\mathrm{post}}(x,\tau)=\mu\tanh(\frac{\tau\mu x}{\sigma_\tau^2})$. Averaging over $s$ yields the exact `G39` closed form and its $\sigma_1=0$ dual-Dirac limit:

$$
\begin{aligned}
u_\tau(x) &= \mathbb{E}\!\left[x_1 - x_0 \mid x_\tau = x\right] = m_{\mathrm{post}}(x, \tau) + \frac{\tau \sigma_1^2 - (1 - \tau)\sigma_0^2}{\sigma_\tau^2}\Bigl(x - \tau\, m_{\mathrm{post}}(x, \tau)\Bigr), \\
m_{\mathrm{post}}(x, \tau) &= \mu \tanh\!\left(\frac{\tau \mu x}{\sigma_\tau^2}\right), \qquad \sigma_\tau^2 = (1 - \tau)^2 \sigma_0^2 + \tau^2 \sigma_1^2, \qquad
u_\tau(x)\big|_{\sigma_1 = 0} = \frac{\mu \tanh\!\left(\frac{\tau \mu x}{(1 - \tau)^2 \sigma_0^2}\right) - x}{1 - \tau}.
\end{aligned} \tag{C-24}
$$

Here, $m_{\mathrm{post}}(x,\tau)$ denotes the posterior target-mode mean and $\sigma_\tau^2$ is the component marginal variance. Setting $\sigma_1=0$ simplifies the denominator to $(1-\tau)^2\sigma_0^2$ and collapses the expression to the final dual-Dirac identity.

2. **Odd Symmetry and Exact Origin Balance ($u_0(0)=0$)**: Because $\tanh(-a)=-\tanh(a)$, we have $m_{\mathrm{post}}(-x,\tau)=-m_{\mathrm{post}}(x,\tau)$, which makes the entire field globally odd in $x$. Evaluating at $\tau=0, x=0$ with $\sigma_0^2>0$ and $\tanh(0)=0$ cancels both terms identically:

$$
u_\tau(-x) = -u_\tau(x), \qquad u_0(0) = \mu\tanh(0) + \frac{-\sigma_0^2}{\sigma_0^2}\bigl(0 - 0\bigr) = \mathbf{0} \tag{C-25}
$$

Here, the opposing pulls of the two symmetric modes cancel cleanly at the origin (`G39` measures `u0_at_zero = 0.0`), while even a tiny perturbation saturates $\tanh$ rapidly and bends the trajectory sharply early in time.

3. **Explicit Euler $O(h)$ and Second-Order Heun $O(h^2)$ Local and Global Error Bounds**: For $x'(\tau)=f(\tau,x)$ with $f\in C^3$ and Lipschitz constant $L_f$, expand the true trajectory over step $h=\Delta\tau$: $x(\tau_k+h)=x(\tau_k)+hf+\frac{h^2}{2}(f_\tau+f_x f)+\frac{h^3}{6}(f_{\tau\tau}+2f_{\tau x}f+f_{xx}f^2+f_x f_\tau+f_x^2 f)+O(h^4)$. Explicit Euler $x_{k+1}^{\mathrm{Eu}}=x_k+hf(\tau_k,x_k)$ cancels only the linear term, so discrete Grönwall's inequality gives the first-order global bound:

$$
e_{k+1}^{\mathrm{Eu}} = \frac{h^2}{2}\,x''(\tau_k) + O(h^3) = O(h^2), \qquad \bigl|x(1) - x_N^{\mathrm{Eu}}\bigr| \le \frac{e^{L_f} - 1}{L_f}\cdot\frac{M_2}{2}\,h = O(h) \tag{C-26}
$$

Here, $M_2=\sup_{\tau\in[0,1]}|x''(\tau)|$ denotes the maximum trajectory curvature, which concentrates in the early branching region and dominates Euler drift.

For second-order Heun ($k_1=f(\tau_k,x_k)$, $k_2=f(\tau_k+h,x_k+hk_1)$, $x_{k+1}^{\mathrm{Heun}}=x_k+\frac{h}{2}(k_1+k_2)$), expanding $k_2=f+h(f_\tau+f_x f)+\frac{h^2}{2}(f_{\tau\tau}+2f_{\tau x}f+f_{xx}f^2)+O(h^3)$ and substituting into the update cancels both first- and second-order terms exactly, leaving only third-order local error:

$$
\begin{aligned}
e_{k+1}^{\mathrm{Heun}} &= h^3\left(\frac{1}{6}\,f_x(f_\tau + f_x f) - \frac{1}{12}\bigl(f_{\tau\tau} + 2 f_{\tau x} f + f_{xx} f^2\bigr)\right) + O(h^4) = O(h^3), \\
\bigl|x(1) - x_N^{\mathrm{Heun}}\bigr| &\le \frac{e^{\tilde{L}_f} - 1}{\tilde{L}_f}\,C_{\mathrm{Heun}}\,h^2 = O(h^2).
\end{aligned} \tag{C-27}
$$

Here, $\tilde{L}_f=L_f(1+\frac{h}{2}L_f)$ denotes the Heun increment Lipschitz constant and $C_{\mathrm{Heun}}$ bounds the third-order derivative terms. **Hand Check and `G39` Verification**: On $x'(\tau)=2\tau$ with $x(0)=0$, because $x'''\equiv 0$, a single Heun step has exact error **`0.0`** (versus `1.0` for Euler). On the `G39` bimodal benchmark ($\mu=8, \sigma_0=1, \sigma_1=0.5$) at matched NFE budgets of `4 / 8 / 16`, Heun achieves MAE `0.350 / 0.221 / 0.081`, outperforming Euler (`0.887 / 0.430 / 0.207`) by **`1.94×–2.54×`**.

![Figure 31: ODE step-error convergence curves across vector fields and few-step distillation with CFG-free latency compression](../figures_en/fig31_ch06_otcfm_nfe_tradeoff.png)

**Reading Figure 31**: The left panel confirms the log-log slope gap between first-order Euler and second-order Heun predicted by Eqs. `(C-26)`–`(C-27)`. **Failure Boundary**: As $\sigma_1\to 0$ and $\tau\to 1^-$, the $1-\tau$ denominator drives the stiff Lipschitz constant to infinity; production solvers retain $\sigma_{\min}\approx 10^{-4}$ and apply Sway Sampling to cluster steps near the early fork.

---

<a name="sec-c-3"></a>

## C.3 Three New Theorems on Omni Backbone Positional Encoding, Linear State Spaces, and Orthogonal Safety Steering

This section backs [Chapter 12](12_omni-backbone-tmrope-deltanet.md) and [Chapter 16](16_mechanistic-interp-audiosae-steer.md), delivering zero-skip proofs for **Theorem C-N1**, **Theorem C-N2**, and **Theorem C-N5**.

<a name="sec-c-3-1"></a>

### C.3.1 Theorem C-N1: Maximum Alias-Free Physical Duration Bound for 3D Interleaved TMRoPE

**Physical Intuition** (continuing [Chapter 12 §12.3.2–§12.3.3](12_omni-backbone-tmrope-deltanet.md#sec-12-3-2) and `G19`): Three-dimensional rotary positional encoding splits each attention head of width $d_k=128$ into 64 two-dimensional complex rotation channels ($j\in\{0,\dots,63\}$). Those channels are partitioned disjointly as $\mathcal{J}_T\sqcup\mathcal{J}_H\sqcup\mathcal{J}_W=\{0,\dots,63\}$ across the physical clock axis $t_{\mathrm{clk}}$ and spatial image axes $(h_{\mathrm{pos}}, w_{\mathrm{pos}})$.

**Theorem (Theorem C-N1)**: Given $d_k=128$, base frequency $\theta_{\mathrm{base}}>1$, and physical clock tick $\Delta t_{\mathrm{tick}}>0$, define channel angular frequency $\omega_j=\theta_{\mathrm{base}}^{-2j/d_k}$ and block-diagonal rotation operator $\mathbf{R}_{\mathrm{3D}}(\mathbf{p})=\operatorname{blkdiag}_{j}(\mathbf{R}_2(p_{a(j)}\omega_j))$.

1. **Maximum Alias-Free Physical Duration Bound**: The step period $\Lambda_j$ and physical wavelength $\lambda_j^{\mathrm{sec}}$ at which channel $j$ completes its first full $2\pi$ phase wrap are:

$$
\omega_j = \theta_{\mathrm{base}}^{-2j/d_k}, \qquad \Lambda_j = \frac{2\pi}{\omega_j} = 2\pi\,\theta_{\mathrm{base}}^{2j/d_k}, \qquad \lambda_j^{\mathrm{sec}} = \Lambda_j\,\Delta t_{\mathrm{tick}} = 2\pi\,\theta_{\mathrm{base}}^{2j/d_k}\,\Delta t_{\mathrm{tick}} \tag{C-28}
$$

Here, $\lambda_j^{\mathrm{sec}}$ grows strictly exponentially with channel index $j$. During multimodal audiovisual synchronization, video frames pin $(h_{\mathrm{pos}},w_{\mathrm{pos}})$ to spatial grid coordinates, leaving $\mathcal{J}_T$ solely responsible for relative time resolution. Once a span exceeds the slowest temporal channel's period $\lambda_{j_{\max}}^{\mathrm{sec}}$ ($j_{\max}=\max\mathcal{J}_T$), every channel in $\mathcal{J}_T$ has wrapped past $2\pi$, triggering irreversible low-frequency phase aliasing.

2. **Proof of `6.40 s` Truncation Aliasing vs `108.19–112.52 h` Interleaved Horizon**: Fix production parameters $\theta_{\mathrm{base}}=10^6$ and $d_k=128$. Contiguous partitioning `[16, 24, 24]` (Qwen2.5-Omni, `arXiv:2503.20215`) traps all time channels in the high-frequency front $\mathcal{J}_T^{\mathrm{contig}}=\{0,\dots,15\}$ ($j_{\max}=15$), truncating a `25 Hz` clock ($\Delta t_{\mathrm{tick}}=0.04\ \mathrm{s}$) at `6.40 s`. Interleaved allocation `[24, 20, 20]` (Qwen3-Omni) sets $\mathcal{J}_T^{\mathrm{inter}}=\{3m\}_{m=0}^{19}\cup\{60,61,62,63\}$, pushing $j_{\max}$ to `63` and yielding at `13 Hz` and `12.5 Hz`:

$$
\begin{aligned}
\lambda_{\max}^{\mathrm{contig}} &= 2\pi\cdot (10^6)^{15/64}\cdot 0.04 \approx 160.1140 \times 0.04 = \mathbf{6.4046\ \mathrm{s}}, \\
\Lambda_{63} &= 2\pi\cdot (10^6)^{63/64} \approx 5{,}063{,}255.79\ \text{steps}, \\
\lambda_{\max}^{\mathrm{inter}}(13\ \mathrm{Hz}) &= \frac{\Lambda_{63}}{13 \times 3600} \approx \mathbf{108.1892\ \mathrm{h}}, \qquad
\lambda_{\max}^{\mathrm{inter}}(12.5\ \mathrm{Hz}) = \frac{\Lambda_{63}\cdot 0.08}{3600} \approx \mathbf{112.5168\ \mathrm{h}}, \\
\frac{\lambda_{\max}^{\mathrm{inter}}}{\lambda_{\max}^{\mathrm{contig}}} &= 10^{4.5}\,\frac{\Delta t_{\mathrm{tick}}^{\mathrm{inter}}}{0.04} \approx \mathbf{6.08\times 10^4\times}\ (13\ \mathrm{Hz})\ \text{to}\ \mathbf{6.32\times 10^4\times}\ (12.5\ \mathrm{Hz}).
\end{aligned} \tag{C-29}
$$

Here, interleaving alone (even at an unchanged `25 Hz` tick) multiplies the alias-free span by $10^{4.5}\approx 31{,}622.8\times$ to `56.2584 h`; pairing it with `13 Hz` or `12.5 Hz` ticks reaches **`108.19–112.52 h`**, matching `G19` exactly.

3. **Orthogonal Translation Invariance, Exact 1D Audio Degeneration, and Multi-Turn Offset**: Expanding inner products via $\mathbf{R}_2(\alpha)^\top\mathbf{R}_2(\beta)=\mathbf{R}_2(\beta-\alpha)$ and initializing each new turn's offset $t_0^{(r+1)}$ strictly above the previous three-axis maximum gives:

$$
\begin{aligned}
\mathbf{R}_{\mathrm{3D}}(\mathbf{p})^\top \mathbf{R}_{\mathrm{3D}}(\mathbf{p}) &= \mathbf{I}_{d_k}, \qquad
\bigl\langle \mathbf{R}_{\mathrm{3D}}(\mathbf{p}_q + \boldsymbol{\delta})\mathbf{q},\; \mathbf{R}_{\mathrm{3D}}(\mathbf{p}_k + \boldsymbol{\delta})\mathbf{k} \bigr\rangle
= \bigl\langle \mathbf{q},\; \mathbf{R}_{\mathrm{3D}}(\mathbf{p}_k - \mathbf{p}_q)\mathbf{k} \bigr\rangle, \\
t_0^{(r+1)} &= 1 + \max_{(t_{\mathrm{clk}}, h_{\mathrm{pos}}, w_{\mathrm{pos}}) \in \mathcal{P}^{(r)}} \max\bigl(t_{\mathrm{clk}},\; h_{\mathrm{pos}},\; w_{\mathrm{pos}}\bigr).
\end{aligned} \tag{C-30}
$$

Here, pure-audio tokens occupy diagonal coordinates $(t_{\mathrm{clk}},t_{\mathrm{clk}},t_{\mathrm{clk}})$, so the three channel subsets reunite over all 64 pairs and degenerate exactly into full-capacity 1D RoPE. In `G19`, the 1D degeneration discrepancy is exact `0.0`, while orthogonality and translation errors both lie $< 10^{-12}$ (float64 machine-precision floor). Thus the `6.40 s` ceiling restricts only cross-modal audiovisual alignment, never pure audio. **Failure Boundary**: Computing $t_{\mathrm{clk}}\cdot\omega_j$ in FP16 on ultra-long streams introduces trigonometric argument-reduction drift, so rotary operators must remain in FP32 throughout.

![Figure C-4: 3D interleaved TMRoPE channel layout comparing 6.40-second contiguous truncation against the 112.52-hour interleaved wavelength spectrum](../figures_en/svg/svg_v3_v2_05_tmrope_3d_interleaved.svg)

**Reading Figure C-4**: Contiguous slicing pins the time axis inside the high-frequency front (`6.40 s`), whereas interleaved dealing extends temporal channels out to `j = 63` (`108.19–112.52 h`) while preserving ample wavelengths for image grids.

<a name="sec-c-3-2"></a>

### C.3.2 Theorem C-N2: Gated DeltaNet Generalized Householder Spectral Bound and WY Chunk-Parallel Equivalence

**Linear-Algebra Intuition** (continuing [Chapter 12 §12.5](12_omni-backbone-tmrope-deltanet.md#sec-12-5) and `G21`): Gated DeltaNet (`arXiv:2412.06464`) treats its fixed-size state $\mathbf{S}_t\in\mathbb{R}^{d_v\times d_k}$ as an associative whiteboard. Each step applies a global decay $\alpha_t$ and performs a targeted erase-and-write along key $\mathbf{k}_t$ with step size $\beta_t$, requiring both a single-step spectral stability bound and exact algebraic equivalence to chunk-parallel WY execution.

**Theorem (Theorem C-N2)**: Consider the recurrence $\mathbf{S}_t = \alpha_t\mathbf{S}_{t-1}(\mathbf{I}_{d_k}-\beta_t\mathbf{k}_t\mathbf{k}_t^\top)+\beta_t\mathbf{v}_t\mathbf{k}_t^\top$, and define the right-multiplying transition operator $\mathbf{M}_t = \alpha_t(\mathbf{I}_{d_k}-\beta_t\mathbf{k}_t\mathbf{k}_t^\top)$ for $\mathbf{k}_t\ne\mathbf{0}$.

1. **Generalized Householder Spectrum and Stability Bound**: Because $\mathbf{M}_t$ is real symmetric, its spectral norm equals its largest eigenvalue in magnitude. Testing eigenvectors along the orthogonal decomposition $\operatorname{span}\{\mathbf{k}_t\}\oplus\operatorname{span}\{\mathbf{k}_t\}^\perp$ gives:

$$
\mathbf{M}_t \mathbf{k}_t = \alpha_t\bigl(1 - \beta_t \|\mathbf{k}_t\|_2^2\bigr)\,\mathbf{k}_t, \qquad \mathbf{M}_t \mathbf{u}_\perp = \alpha_t\,\mathbf{u}_\perp \quad (\forall \mathbf{u}_\perp \perp \mathbf{k}_t) \tag{C-31}
$$

Here, $\mathbf{M}_t$ has eigenvalue $\alpha_t$ with multiplicity $d_k-1$ and a single parallel eigenvalue $\alpha_t(1-\beta_t\|\mathbf{k}_t\|_2^2)$. Under $\alpha_t>0$ and $L_2$-normalized keys ($\|\mathbf{k}_t\|_2=1$), uniform single-step contraction obeys the exact necessary and sufficient condition:

$$
\bigl\|\mathbf{M}_t\bigr\|_2 = \alpha_t \max\!\bigl(1,\; \lvert 1 - \beta_t\rvert\bigr) \le \alpha_t \le 1 \iff \alpha_t \in (0, 1] \land \beta_t \in [0, 2] \tag{C-32}
$$

Here, relaxing the target to $\|\mathbf{M}_t\|_2 \le 1$ for a specific $\alpha_t\in(0,1]$ gives the pointwise range $\beta_t\in[1-1/\alpha_t,\; 1+1/\alpha_t]$, whereas Eq. `(C-32)` locks $\beta_t\in[0,2]$ uniformly across all $\alpha_t\in(0,1]$ so that $\|\mathbf{M}_t\|_2\le\alpha_t\le 1$ always holds and orthogonal keys experience zero crosstalk ($\mathbf{S}_t\mathbf{k}_\perp=\alpha_t\mathbf{S}_{t-1}\mathbf{k}_\perp$). Degenerate checks confirm exact erasure at $\beta_t=1$ and classic Householder reflection ($\lambda_\parallel=-\alpha_t$) at $\beta_t=2$. Dropping key normalization so that $\beta_t\|\mathbf{k}_t\|_2^2 > 1+1/\alpha_t$ (for example $\alpha_t=1, \beta_t=1.5, \|\mathbf{k}_t\|_2=2 \Rightarrow \lambda_\parallel=-5$) triggers exponential blow-up.

2. **Chunk-Parallel WY Representation and Algebraic Identity (Proof by Induction)**: Over a chunk of arbitrary length $c$ ($t=1,\dots,c$, starting from $\mathbf{S}_0=\mathbf{S}_{\mathrm{start}}$), define cumulative decay $\gamma_t=\prod_{j=1}^t\alpha_j>0$ ($\gamma_0=1$) and net write vector $\mathbf{u}_t^{\mathrm{eff}}=\beta_t(\mathbf{v}_t-\alpha_t\mathbf{S}_{t-1}\mathbf{k}_t)$, so that $\mathbf{S}_t=\alpha_t\mathbf{S}_{t-1}+\mathbf{u}_t^{\mathrm{eff}}\mathbf{k}_t^\top$.

**Inductive Proof**: At $t=0$, the empty sum vanishes and $\gamma_0=1$, so the base case $\mathbf{S}_0=\mathbf{S}_0$ holds directly. Assuming $\mathbf{S}_{t-1}=\gamma_{t-1}\mathbf{S}_0+\sum_{j=1}^{t-1}\frac{\gamma_{t-1}}{\gamma_j}\mathbf{u}_j^{\mathrm{eff}}\mathbf{k}_j^\top$, substituting into step $t$ and using $\alpha_t\gamma_{t-1}=\gamma_t$ completes the induction. Right-multiplying by $\alpha_t\mathbf{k}_t$, substituting into the definition of $\mathbf{u}_t^{\mathrm{eff}}$, and collecting terms yields a unit lower-triangular linear system:

$$
\begin{aligned}
\mathbf{S}_t &= \gamma_t\mathbf{S}_0 + \sum_{j=1}^{t}\frac{\gamma_t}{\gamma_j}\,\mathbf{u}_j^{\mathrm{eff}}\mathbf{k}_j^\top, \qquad
\mathbf{u}_t^{\mathrm{eff}} + \sum_{j=1}^{t-1}\beta_t\,\frac{\gamma_t}{\gamma_j}\,(\mathbf{k}_j^\top\mathbf{k}_t)\,\mathbf{u}_j^{\mathrm{eff}} = \beta_t\mathbf{v}_t - \beta_t\gamma_t\,\mathbf{S}_0\mathbf{k}_t, \\
A_{t,j} &= \delta_{t,j} + \mathbb{I}[j < t]\,\beta_t\,\frac{\gamma_t}{\gamma_j}\,(\mathbf{k}_j^\top\mathbf{k}_t), \qquad
\mathbf{A}\,\mathbf{U}_{\mathrm{eff}} = \operatorname{diag}(\boldsymbol{\beta})\mathbf{V} - \operatorname{diag}(\boldsymbol{\beta}\odot\boldsymbol{\gamma})\mathbf{K}\mathbf{S}_0^\top.
\end{aligned} \tag{C-33}
$$

Here, $\mathbf{A}\in\mathbb{R}^{c\times c}$ has all ones on its main diagonal ($\det\mathbf{A}\equiv 1$, hence unconditionally invertible), while $\mathbf{K}\in\mathbb{R}^{c\times d_k}$ and $\mathbf{V}\in\mathbb{R}^{c\times d_v}$ stack the chunk keys and values.

Introduce the chunk query matrix $\mathbf{Q}\in\mathbb{R}^{c\times d_k}$ (row $t$ equals $\mathbf{q}_t^\top$) and stack step readouts $\mathbf{o}_t=\mathbf{S}_t\mathbf{q}_t$ into $\mathbf{O}\in\mathbb{R}^{c\times d_v}$. Left-multiplying by $\mathbf{A}^{-1}$ yields $\mathbf{S}_0$-independent intra-chunk WY factors $\mathbf{W}=\mathbf{A}^{-1}\operatorname{diag}(\boldsymbol{\beta}\odot\boldsymbol{\gamma})\mathbf{K}$ and $\mathbf{U}=\mathbf{A}^{-1}\operatorname{diag}(\boldsymbol{\beta})\mathbf{V}$. Solving $\mathbf{U}_{\mathrm{eff}}=\mathbf{U}-\mathbf{W}\mathbf{S}_0^\top$ produces the chunk-parallel outputs $\mathbf{O}$ and terminal state $\mathbf{S}_{\mathrm{end}}$:

$$
\begin{aligned}
\mathbf{U}_{\mathrm{eff}} &= \mathbf{U} - \mathbf{W}\mathbf{S}_{\mathrm{start}}^\top, \qquad
\mathbf{O} = \operatorname{diag}(\boldsymbol{\gamma})\mathbf{Q}\mathbf{S}_{\mathrm{start}}^\top + \bigl(\mathbf{M}_{\mathrm{dec}} \odot (\mathbf{Q}\mathbf{K}^\top)\bigr)\mathbf{U}_{\mathrm{eff}}, \\
\mathbf{S}_{\mathrm{end}} &= \gamma_c\,\mathbf{S}_{\mathrm{start}} + \Bigl(\operatorname{diag}\!\bigl(\gamma_c / \boldsymbol{\gamma}\bigr)\mathbf{U}_{\mathrm{eff}}\Bigr)^\top \mathbf{K}.
\end{aligned} \tag{C-34}
$$

Here, $\mathbf{M}_{\mathrm{dec}}$ denotes the lower-triangular decay mask ($\gamma_t/\gamma_j$ for $j\le t$ and `0` elsewhere); zero approximations enter anywhere, so chunk-parallel execution is algebraically identical to sequential recurrence. **Hand Check and `G21` Verification**: Taking $\mathbf{S}_0=[10,0]$, oblique unit key $\mathbf{k}=[0.6,0.8]^\top$, $v=10$, and $\alpha=\beta=1$ yields $\mathbf{S}_1=[12.4, 3.2]$ with exact readout $\mathbf{S}_1\mathbf{k}=10.0$. Cross-checking sequential and WY paths in `G21` yields maximum output and final-state discrepancies both $< 10^{-12}$ (float64 machine-precision floor).

![Figure C-5: Gated DeltaNet fixed-size associative whiteboard overwrite and 3:1 hybrid layer topology](../figures_en/svg/svg_ch06_gated_deltanet.svg)

**Reading Figure C-5**: Within each linear layer, WY factorization turns recurrence into hardware-friendly GEMMs, while a `3:1` hybrid interleave with full GQA mitigates the $d_k$-dimensional orthogonal capacity ceiling. **Failure Boundary**: Direct ratios $\gamma_t/\gamma_j$ underflow when $\gamma_t\to 0^+$; implementations must accumulate $\ln\gamma_t=\sum_{j=1}^t\ln\alpha_j$ in log space and compute $\exp(\ln\gamma_t-\ln\gamma_j)$.

<a name="sec-c-3-3"></a>

### C.3.3 Theorem C-N5: Necessary and Sufficient Condition for Zero Benign Drift in SARSteer SVD Orthogonal Projection

**Geometric Intuition** (continuing [Chapter 16 §16.4.2](16_mechanistic-interp-audiosae-steer.md#sec-16-4-2) and `G23`): Activations from ordinary and benign urgent speech span an $r$-dimensional safe subspace $\mathcal{S}_{\mathrm{safe}}=\operatorname{col}(\mathbf{Q}_{\mathrm{safe}})\subset\mathbb{R}^d$. SARSteer (`arXiv:2510.17633`) extracts an orthonormal basis via thin SVD and projects the refusal direction onto the orthogonal complement so that forward steering leaves first- and second-order statistics on $\mathcal{S}_{\mathrm{safe}}$ untouched.

**Theorem (Theorem C-N5)**: Compute the thin SVD of benign calibration activations $\mathbf{H}_{\mathrm{safe}}\in\mathbb{R}^{N_{\mathrm{safe}}\times d}$ as $\mathbf{H}_{\mathrm{safe}}=\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$. Keep the top $r$ right singular vectors capturing cumulative variance $\rho_{\mathrm{var}}$ (for instance `95%`) to form $\mathbf{Q}_{\mathrm{safe}}=\mathbf{V}_{:,1:r}\in\mathbb{R}^{d\times r}$ ($\mathbf{Q}_{\mathrm{safe}}^\top\mathbf{Q}_{\mathrm{safe}}=\mathbf{I}_r$), and define the orthogonal-complement projector $\mathbf{P}_\perp$:

$$
\mathbf{P}_\perp = \mathbf{I}_d - \mathbf{Q}_{\mathrm{safe}}\mathbf{Q}_{\mathrm{safe}}^\top, \qquad \mathbf{P}_\perp^\top = \mathbf{P}_\perp = \mathbf{P}_\perp^2, \qquad \mathbf{P}_\perp \mathbf{Q}_{\mathrm{safe}} = \mathbf{0} \tag{C-35}
$$

Here, $\mathbf{P}_\perp$ is symmetric and idempotent with range $\operatorname{Im}(\mathbf{P}_\perp)=\ker(\mathbf{Q}_{\mathrm{safe}}^\top)=\mathcal{S}_{\mathrm{safe}}^\perp$ and rank $d-r$. Apply forward steering $\mathbf{h}'=\mathbf{h}+\eta\mathbf{v}$ for any $\eta\ne 0$ and $\mathbf{v}\in\mathbb{R}^d$.

1. **Necessary and Sufficient Zero-Drift Condition (First and Second Order)**: Define projected coordinates $\mathbf{z}(\mathbf{h})=\mathbf{Q}_{\mathrm{safe}}^\top\mathbf{h}$ and projected second-moment energy $\mathbf{C}(\mathbf{h})=\mathbf{Q}_{\mathrm{safe}}^\top\mathbf{h}\mathbf{h}^\top\mathbf{Q}_{\mathrm{safe}}$, then expand both perturbations:

$$
\begin{aligned}
\mathbf{z}(\mathbf{h}') - \mathbf{z}(\mathbf{h}) &= \eta\,\mathbf{Q}_{\mathrm{safe}}^\top\mathbf{v}, \\
\mathbf{C}(\mathbf{h}') - \mathbf{C}(\mathbf{h}) &= \eta\bigl(\mathbf{z}(\mathbf{h})(\mathbf{Q}_{\mathrm{safe}}^\top\mathbf{v})^\top + (\mathbf{Q}_{\mathrm{safe}}^\top\mathbf{v})\mathbf{z}(\mathbf{h})^\top\bigr) + \eta^2\,(\mathbf{Q}_{\mathrm{safe}}^\top\mathbf{v})(\mathbf{Q}_{\mathrm{safe}}^\top\mathbf{v})^\top, \\
\forall \mathbf{h}\in\mathbb{R}^d,\ \forall\eta\ne 0:\quad & \mathbf{z}(\mathbf{h}') = \mathbf{z}(\mathbf{h}) \ \land\ \mathbf{C}(\mathbf{h}') = \mathbf{C}(\mathbf{h}) \iff \mathbf{Q}_{\mathrm{safe}}^\top\mathbf{v} = \mathbf{0} \iff \mathbf{v} \in \operatorname{Im}(\mathbf{P}_\perp).
\end{aligned} \tag{C-36}
$$

Here, sufficiency follows immediately because $\mathbf{Q}_{\mathrm{safe}}^\top\mathbf{v}=\mathbf{0}$ annihilates both first- and second-order shifts. For necessity, setting $\mathbf{z}(\mathbf{h}')=\mathbf{z}(\mathbf{h})$—or evaluating the trace of $\mathbf{C}(\mathbf{h}')-\mathbf{C}(\mathbf{h})$ at $\mathbf{h}=\mathbf{0}$, which gives $\eta^2\|\mathbf{Q}_{\mathrm{safe}}^\top\mathbf{v}\|_2^2=0$—forces $\mathbf{Q}_{\mathrm{safe}}^\top\mathbf{v}=\mathbf{0}$ whenever $\eta\ne 0$, equivalently $\mathbf{v}=\mathbf{P}_\perp\mathbf{v}$.

2. **Lagrangian Uniqueness of the Optimal Unit Steering Vector**: Maximize cosine fidelity $\mathbf{v}^\top\mathbf{v}_{\mathrm{ref}}$ over the zero-drift unit sphere $\{\mathbf{v} : \mathbf{Q}_{\mathrm{safe}}^\top\mathbf{v}=\mathbf{0},\ \|\mathbf{v}\|_2=1\}$. Setting the gradient of $\mathscr{L}=\mathbf{v}^\top\mathbf{v}_{\mathrm{ref}}-\boldsymbol{\mu}^\top\mathbf{Q}_{\mathrm{safe}}^\top\mathbf{v}-\frac{\nu}{2}(\mathbf{v}^\top\mathbf{v}-1)$ to zero yields $\nu\mathbf{v}=\mathbf{v}_{\mathrm{ref}}-\mathbf{Q}_{\mathrm{safe}}\boldsymbol{\mu}$. Left-multiplying by $\mathbf{Q}_{\mathrm{safe}}^\top$ isolates $\boldsymbol{\mu}=\mathbf{Q}_{\mathrm{safe}}^\top\mathbf{v}_{\mathrm{ref}}$; normalizing with $\nu>0$ gives the unique global maximizer:

$$
\mathbf{v}_\perp = \frac{\mathbf{P}_\perp \mathbf{v}_{\mathrm{ref}}}{\|\mathbf{P}_\perp \mathbf{v}_{\mathrm{ref}}\|_2}, \qquad \mathbf{v}_\perp^\top \mathbf{v}_{\mathrm{ref}} = \|\mathbf{P}_\perp \mathbf{v}_{\mathrm{ref}}\|_2 > 0 \tag{C-37}
$$

Here, a unique zero-drift optimal direction exists if and only if $\mathbf{v}_{\mathrm{ref}}\notin\mathcal{S}_{\mathrm{safe}}$, that is, $\mathbf{P}_\perp\mathbf{v}_{\mathrm{ref}}\ne\mathbf{0}$.

3. **Rank Degeneracy and Principal-Angle Condition Bound**: Let $\theta_{\mathrm{sub}}\in[0,\pi/2]$ be the principal angle between $\mathbf{v}_{\mathrm{ref}}$ and $\mathcal{S}_{\mathrm{safe}}$, so the retained norm fraction equals $\sin\theta_{\mathrm{sub}}=\|\mathbf{P}_\perp\mathbf{v}_{\mathrm{ref}}\|_2/\|\mathbf{v}_{\mathrm{ref}}\|_2$. First-order perturbation of the normalization map under calibration noise $\boldsymbol{\delta}_v$ yields:

$$
\operatorname{rank}(\mathbf{P}_\perp) = d - r, \qquad \bigl\|\Delta\mathbf{v}_\perp\bigr\|_2 \le \frac{2\,\|\mathbf{P}_\perp \boldsymbol{\delta}_v\|_2}{\|\mathbf{P}_\perp \mathbf{v}_{\mathrm{ref}}\|_2} \le \frac{2}{\sin\theta_{\mathrm{sub}}}\cdot\frac{\|\boldsymbol{\delta}_v\|_2}{\|\mathbf{v}_{\mathrm{ref}}\|_2} \tag{C-38}
$$

Here, $r=d$ collapses $\mathbf{P}_\perp=\mathbf{0}$ and eliminates all nonzero zero-drift directions, whereas $r=0$ gives $\mathbf{P}_\perp=\mathbf{I}_d$ and reverts to unprotected steering. Whenever $\sin\theta_{\mathrm{sub}}<0.1$, normalization amplifies calibration noise by over `20×` while stripping away safety refusal strength. **Hand Check and `G23` Verification**: Taking $\mathbf{Q}_{\mathrm{safe}}=[1,0,0]^\top$ and $\mathbf{v}_{\mathrm{ref}}=[0.8, 0.6, 0]^\top$ gives $\sin\theta_{\mathrm{sub}}=0.6$ and $\mathbf{v}_\perp=[0,1,0]^\top$. In `G23` ($d=64, r=12$), both orthogonality error and benign-subspace drift remain $< 10^{-12}$ (float64 machine-precision floor).

![Figure C-6: Four-step training-free forward-hook surgical loop for AudioSAE and SARSteer orthogonal safety steering](../figures_en/svg/svg_v3_v2_10_audiosae_sarsteer_4steps.svg)

**Reading Figure C-6**: The pipeline progresses from probe screening and causal patching to SVD extraction of $\mathbf{Q}_{\mathrm{safe}}$ and forward-hook injection of $\mathbf{v}_\perp$, guarded by a four-dimensional bidirectional regression gate. **Failure Boundary**: Observing $\sin\theta_{\mathrm{sub}}<0.1$ indicates that benign urgency and malicious intent remain linearly entangled at the chosen layer; move to a deeper causal bottleneck or tighten subspace rank $r$.

---

<a name="sec-c-4"></a>

## C.4 InfoNCE Mutual Information Lower Bound, PSD-Safe FAD, `SIM-r` Shared Bias, and Bradley–Terry Elo

This section backs [Chapter 23](23_data-pipelines-omni-pretraining.md), [Chapter 31](31_eval-principles-anti-shortcuts.md), [Chapter 34](34_benchmarks-tracks-6-7-hardcases.md), and [Chapter 36](36_elective-music-sfx-av-separation.md). It proves the contrastive mutual-information ceiling, positive-semidefinite optimal-transport FAD, `SIM-r` vocoder coloration bias, and Bradley–Terry Elo asymptotic variance with dual-order debiasing.

<a name="sec-c-4-1"></a>

### C.4.1 InfoNCE Logarithmic Ceiling, PSD-Safe FAD, and Finite-Sample Positive Bias

Cross-modal contrastive loss pairs `1` positive match with $K-1$ independent negatives via $\mathcal{L}_{\mathrm{InfoNCE}}(f;K)=-\mathbb{E}[\ln\frac{e^{f(a,t_1)}}{\sum_{m=1}^K e^{f(a,t_m)}}]$. Under a uniform positive-index prior, the Bayes-optimal score matches the density ratio $e^{f^*(a,t)}\propto\frac{p(a,t)}{p(a)p(t)}$. Define the joint law $P=p(a,t_1)\prod_{j=2}^K p(t_j)$, product law $Q=p(a)\prod_{m=1}^K p(t_m)$, and witness $g=\ln\frac{Ke^{f(a,t_1)}}{\sum_m e^{f(a,t_m)}}$. Exchangeability gives $\mathbb{E}_Q[e^g]=1$, so the Donsker–Varadhan variational bound proves a mutual-information lower bound capped at $\ln K$:

$$
P(\text{pos}=1 \mid a, t_{1:K}) = \frac{p(t_1\mid a)/p(t_1)}{\sum_{m=1}^K p(t_m\mid a)/p(t_m)}, \qquad \ln K - \mathcal{L}_{\mathrm{InfoNCE}}(f; K) = \mathbb{E}_{P}[g] - \ln\mathbb{E}_{Q}[e^{g}] \le D_{\mathrm{KL}}(P \,\|\, Q) = I(A; T) \tag{C-39}
$$

Here, $K$ denotes the total candidate count per batch and $I(A;T)$ is audio-text mutual information. On the 2D Gaussian test in `verify_gate3.py` ($\rho=0.85$, true MI `1.2819 nats`), the bound rises monotonically across $K=4, 16, 64$ as `0.7629 / 1.1210 / 1.2513`. Under independence, only the optimal bound equals zero; a mismatched critic $f(a,t)=t$ at $K=2$ yields `-0.0601`.

For unit-norm CLAP embeddings $\mathbf{u}_a$ and $\mathbf{v}_{t_j}$ at contrastive temperature $T_{\mathrm{nce}}$, the gradient acts as a clean geometric pull-push force:

$$
\frac{\partial \mathcal{L}_{\mathrm{InfoNCE}}}{\partial \mathbf{u}_a} = \frac{1}{T_{\mathrm{nce}}}\!\left(\sum_{j=1}^{K} p_{1j}\,\mathbf{v}_{t_j} - \mathbf{v}_{t_1}\right) \tag{C-40}
$$

Here, $p_{1j}$ denotes the in-batch Softmax matching probability, pulling $\mathbf{u}_a$ toward the positive text vector $\mathbf{v}_{t_1}$ while repelling negatives in proportion to their probability mass.

**Preliminary Derivation — Gaussian 2-Wasserstein Optimal Transport, Schur Complement, and von Neumann Trace Bound (Eq. C-41)**: Center two $d$-dimensional Gaussians $P_r=\mathcal{N}(\boldsymbol{\mu}_r,\boldsymbol{\Sigma}_r)$ and $P_g=\mathcal{N}(\boldsymbol{\mu}_g,\boldsymbol{\Sigma}_g)$ and let $\mathbf{C}=\mathbb{E}[\tilde{\mathbf{x}}\tilde{\mathbf{y}}^\top]$ be their cross-covariance. The Schur-complement constraint $\boldsymbol{\Sigma}_g-\mathbf{C}^\top\boldsymbol{\Sigma}_r^{-1}\mathbf{C}\succeq\mathbf{0}$ defines a whitened contraction $\mathbf{V}=\boldsymbol{\Sigma}_r^{-1/2}\mathbf{C}\boldsymbol{\Sigma}_g^{-1/2}$ with $\|\mathbf{V}\|_2\le 1$. Applying SVD and von Neumann's trace inequality gives:

$$
\begin{aligned}
W_2^2(P_r, P_g) &= \|\boldsymbol{\mu}_r - \boldsymbol{\mu}_g\|_2^2 + \operatorname{Tr}(\boldsymbol{\Sigma}_r) + \operatorname{Tr}(\boldsymbol{\Sigma}_g) - 2\sup_{\mathbf{C}}\operatorname{Tr}(\mathbf{C}), \\
\operatorname{Tr}(\mathbf{C}) &= \operatorname{Tr}\!\left(\mathbf{V}\boldsymbol{\Sigma}_g^{1/2}\boldsymbol{\Sigma}_r^{1/2}\right) \le \bigl\|\boldsymbol{\Sigma}_g^{1/2}\boldsymbol{\Sigma}_r^{1/2}\bigr\|_* = \operatorname{Tr}\!\left(\bigl(\boldsymbol{\Sigma}_r^{1/2}\boldsymbol{\Sigma}_g\boldsymbol{\Sigma}_r^{1/2}\bigr)^{1/2}\right).
\end{aligned} \tag{C-41}
$$

Here, $\|\cdot\|_*$ denotes the nuclear norm. Polar decomposition attains exact equality, and taking $\boldsymbol{\Sigma}+\varepsilon\mathbf{I}$ as $\varepsilon\to 0^+$ extends the identity to rank-deficient covariances, producing Eq. `(C-42)`.

When sample counts are rank-deficient ($n<d$) or covariances fail to commute, taking the square root of the non-symmetric product $\boldsymbol{\Sigma}_r\boldsymbol{\Sigma}_g$ can create complex conjugates or tiny negative eigenvalues. Production code must use the explicitly symmetrized positive-semidefinite (PSD) form with `eigvalsh` and $\lambda_k^+=\max(\lambda_k,0)$ clipping:

$$
\mathrm{FAD}(P_r, P_g) = \|\boldsymbol{\mu}_r - \boldsymbol{\mu}_g\|_2^2 + \operatorname{Tr}(\boldsymbol{\Sigma}_r + \boldsymbol{\Sigma}_g) - 2\sum_{k=1}^{d}\sqrt{\lambda_k^+\!\left(\frac{\tilde{\mathbf{M}} + \tilde{\mathbf{M}}^\top}{2}\right)}, \qquad \tilde{\mathbf{M}} = \boldsymbol{\Sigma}_r^{1/2}\boldsymbol{\Sigma}_g\boldsymbol{\Sigma}_r^{1/2} \tag{C-42}
$$

Here, explicit symmetrization guarantees a real spectrum. **Diagonal Perfect-Square Hand Check**: Equal means with $\boldsymbol{\Sigma}_r=\operatorname{diag}(4,1)$ and $\boldsymbol{\Sigma}_g=\operatorname{diag}(1,4)$ give $\tilde{\mathbf{M}}=\operatorname{diag}(4,4)$ and exact $\mathrm{FAD}=10-2(2+2)=2$. On a rank-deficient test ($n=5 < d=12$), `verify_gate3.py` eliminates negative roots and returns the finite real value `17.7858`.

With independent finite samples ($n_r, n_g\ge 2$), the squared mean gap picks up positive sampling variance while the fidelity functional $\Phi(\mathbf{X},\mathbf{Y})=\sup_{\mathbf{C}}\operatorname{Tr}(\mathbf{C})$ is jointly concave by the Uhlmann–Lieb theorem. Combining both terms via Jensen's inequality proves systematic finite-sample positive bias ($\mathbb{E}[\widehat{\mathrm{FAD}}]\ge \mathrm{FAD}_\infty$):

$$
\mathbb{E}\!\left[\|\hat{\boldsymbol{\mu}}_r - \hat{\boldsymbol{\mu}}_g\|_2^2\right] = \|\boldsymbol{\mu}_r - \boldsymbol{\mu}_g\|_2^2 + \frac{\operatorname{Tr}(\boldsymbol{\Sigma}_r)}{n_r} + \frac{\operatorname{Tr}(\boldsymbol{\Sigma}_g)}{n_g}, \qquad \mathbb{E}\!\left[\Phi\!\left(\widehat{\boldsymbol{\Sigma}}_r,\, \widehat{\boldsymbol{\Sigma}}_g\right)\right] \le \Phi(\boldsymbol{\Sigma}_r,\, \boldsymbol{\Sigma}_g) \tag{C-43}
$$

Here, $n_r$ and $n_g$ denote the reference and generated sample sizes, and $\widehat{\boldsymbol{\Sigma}}_r, \widehat{\boldsymbol{\Sigma}}_g$ are unbiased sample covariances. Drawing just two standard normal samples per set produces an exact expected FAD of $3-4/\pi\approx 1.7268 > 0$ even when both distributions are identical.

![Figure C-7: InfoNCE lnK ceiling and PSD eigenvalue clipping geometry](../figures_en/svg/svg_ch23_infonce_psd.svg)

**Reading Figure C-7**: The left panel marks the $\ln K\approx 3.47\ \mathrm{nats}$ ceiling at $K=32$, while the right panel shows symmetrized clipping projecting rank-deficient matrices orthogonally onto the PSD cone.

<a name="sec-c-4-2"></a>

### C.4.2 Rationalized Derivation of `SIM-r` Shared Vocoder Coloration Bias

When a lossy neural vocoder injects a fixed coloration vector $\beta_{\mathrm{col}}\mathbf{c}$ into every reconstructed waveform, `SIM-r` (measured against the resynthesized reference) collects a spurious positive inner product $+\beta_{\mathrm{col}}^2$, whereas `SIM-o` (against the original reference) faithfully penalizes timbre distortion.

**Two-Dimensional Hand Check**: On an orthonormal basis $\{\mathbf{u},\mathbf{c}\}$, let the raw reference be $\mathbf{e}_{\mathrm{ref}}=\mathbf{u}$ while both resynthesized and generated audio map to $\frac{4}{5}\mathbf{u}+\frac{3}{5}\mathbf{c}$. Then $\mathrm{SIM\text{-}o} = 0.8$ while $\mathrm{SIM\text{-}r} = 1.0$.

Adding an orthogonal novel-text content axis $\mathbf{v}_1$, write $\tilde{\mathbf{e}}_{\mathrm{resyn}}=\alpha\mathbf{u}+\beta_{\mathrm{col}}\mathbf{c}$ and $\tilde{\mathbf{e}}_{\mathrm{gen}}=\gamma\mathbf{u}+\beta_{\mathrm{col}}\mathbf{c}+\eta\mathbf{v}_1$ ($\alpha,\gamma>0$, $\beta_{\mathrm{col}},\eta\ge 0$), with $D_g=\sqrt{\gamma^2+\beta_{\mathrm{col}}^2+\eta^2}$. Rationalizing the numerator of their difference yields:

$$
\begin{aligned}
\mathrm{SIM\text{-}o} &= \frac{\gamma}{D_g}, \qquad \mathrm{SIM\text{-}r} = \frac{\alpha\gamma + \beta_{\mathrm{col}}^2}{\sqrt{\alpha^2 + \beta_{\mathrm{col}}^2}\,D_g}, \\
D_g\sqrt{\alpha^2 + \beta_{\mathrm{col}}^2}\,\bigl(\mathrm{SIM\text{-}r} - \mathrm{SIM\text{-}o}\bigr)
&= \beta_{\mathrm{col}}^2\!\left(1 - \frac{\gamma}{\alpha + \sqrt{\alpha^2 + \beta_{\mathrm{col}}^2}}\right).
\end{aligned} \tag{C-44}
$$

Here, $\alpha$ and $\gamma$ denote true timbre weights for the reference and generated clips, $\beta_{\mathrm{col}}$ is shared coloration strength, and $\eta$ captures lexical content shift. Three corollaries follow: (1) $\beta_{\mathrm{col}}=0$ enforces $\mathrm{SIM\text{-}r}\equiv\mathrm{SIM\text{-}o}$; (2) $\gamma\le\alpha$ guarantees $\mathrm{SIM\text{-}r}>\mathrm{SIM\text{-}o}$; and (3) vanishing timbre ($\alpha,\gamma\to 0^+$) drives $\mathrm{SIM\text{-}o}\to 0$ while $\mathrm{SIM\text{-}r}\to \beta_{\mathrm{col}}/\sqrt{\beta_{\mathrm{col}}^2+\eta^2}>0$, inducing rank reversal. Cross-model benchmarks must therefore lock on `SIM-o`.

<a name="sec-c-4-3"></a>

### C.4.3 Bradley–Terry Win-Rate Model, Elo Asymptotic Variance, and Dual-Order Debiasing

Online incremental Elo drifts with the arrival order of matches, so modern speech arenas adopt order-invariant **Bradley–Terry (BT)** maximum likelihood estimation. **Two-System Hand Check**: If System $A$ beats System $B$ 30 times against 10 losses, MLE solves $\beta_A-\beta_B=\ln 3\approx 1.10$, which scales via $400/\ln 10\approx 173.7$ to an Elo gap of roughly `191` points on the 400-point scale.

Let $w_{ij}$ count wins of $i$ over $j$, $n_{ij}=w_{ij}+w_{ji}$, $p_{ij}=\operatorname{sigmoid}(\beta_i-\beta_j)$, and edge weights $a_{ij}=n_{ij}p_{ij}(1-p_{ij})\ge 0$. The log-likelihood $\ell(\boldsymbol{\beta})$, stationarity equations, Laplacian Hessian $\mathbf{H}_{\mathrm{BT}}=-\mathbf{L}_{\mathrm{BT}}$, and zero-sum asymptotic covariance are:

$$
\begin{aligned}
\ell(\boldsymbol{\beta}) &= \sum_{i < j}\Bigl(w_{ij}(\beta_i - \beta_j) - n_{ij}\ln\bigl(1 + e^{\beta_i - \beta_j}\bigr)\Bigr), \qquad
\frac{\partial \ell}{\partial \beta_i} = \sum_{j\ne i}(w_{ij} - n_{ij}p_{ij}) = 0, \\
\mathbf{v}^\top \mathbf{H}_{\mathrm{BT}} \mathbf{v} &= -\mathbf{v}^\top \mathbf{L}_{\mathrm{BT}} \mathbf{v} = -\sum_{i < j} a_{ij}(v_i - v_j)^2 \le 0, \qquad
\operatorname{Cov}_{\mathrm{asym}}(\hat{\boldsymbol{\beta}}) = \mathbf{L}_{\mathrm{BT}}^+.
\end{aligned} \tag{C-45}
$$

Here, $\mathbf{L}_{\mathrm{BT}}$ denotes the weighted comparison-graph Laplacian and $\mathbf{L}_{\mathrm{BT}}^+$ is its Moore–Penrose pseudoinverse. When the directed win graph is strongly connected and anchored by $\sum_k\beta_k=0$, the negative log-likelihood is strictly convex and admits a unique global maximizer $\hat{\boldsymbol{\beta}}$.

Asymptotically, $\hat{\boldsymbol{\beta}}-\boldsymbol{\beta}^*\xrightarrow{d}\mathcal{N}(\mathbf{0},\mathbf{L}_{\mathrm{BT}}^+)$, so the variance of a pairwise skill gap $\hat{\beta}_i-\hat{\beta}_j$ equals the effective graph resistance $(\mathbf{e}_i-\mathbf{e}_j)^\top\mathbf{L}_{\mathrm{BT}}^+(\mathbf{e}_i-\mathbf{e}_j)$, mapped onto the 400-point Elo scale via $R_i=R_0+\frac{400}{\ln 10}\hat{\beta}_i$.

When an LLM judge exhibits position bias $\delta_{\mathrm{pos}}$, evaluating every pair equally in forward $(i,j)$ and reversed $(j,i)$ order gives $p_{i\succ j}^{\mathrm{fwd}}=\operatorname{sigmoid}(\beta_i-\beta_j+\delta_{\mathrm{pos}})$ and $p_{i\succ j}^{\mathrm{rev}}=\operatorname{sigmoid}(\beta_i-\beta_j-\delta_{\mathrm{pos}})$. Averaging their log-odds cancels position bias identically:

$$
\frac{1}{2}\left(\operatorname{logit} p_{i \succ j}^{\mathrm{fwd}} + \operatorname{logit} p_{i \succ j}^{\mathrm{rev}}\right) = \frac{1}{2}\Bigl[(\beta_i - \beta_j + \delta_{\mathrm{pos}}) + (\beta_i - \beta_j - \delta_{\mathrm{pos}})\Bigr] = \beta_i - \beta_j \tag{C-46}
$$

Here, $\operatorname{logit}(p)=\ln\frac{p}{1-p}$ denotes the log-odds transform, and joint MLE absorbs position preference cleanly into the nuisance parameter $\delta_{\mathrm{pos}}$. **Failure Boundaries**: InfoNCE saturates at $\ln K$, FAD relies on unimodal Gaussianity, and BT scores distort or diverge under non-transitive cycles or `100%` complete separation—requiring domain-stratified arenas and weak Gaussian priors.

---

<a name="sec-c-5"></a>

## C.5 Spherical Harmonics, Wigner-D $\mathrm{SO}(3)$ Equivariant Rotation, and Higher-Order Ambisonics

This section backs [Chapter 37](37_elective-spatial-arrays-avatars-embodied.md) under the same right-handed 3D frame (front $+x$, left $+y$, up $+z$; azimuth $\phi$ positive to the left, elevation $\theta_{\mathrm{el}}$ positive upward). It proves the core FOA identities, the Wigner-D rotation group homomorphism, HOA block-diagonalization, and the FuMa-to-AmbiX mapping.

<a name="sec-c-5-1"></a>

### C.5.1 AmbiX Encoding, Active Acoustic Intensity, and Diffuseness

A far-field plane wave arriving from unit direction $\vec{u}=[\cos\theta_{\mathrm{el}}\cos\phi,\ \cos\theta_{\mathrm{el}}\sin\phi,\ \sin\theta_{\mathrm{el}}]^\top$ encodes into four AmbiX (ACN/SN3D) channels, defining active acoustic intensity $\vec{I}_a$, total energy density $E$, and diffuseness $\psi$:

$$
\begin{aligned}
\mathbf{b}_{\mathrm{FOA}}(k,\ell) &= \begin{bmatrix} W_{\mathrm{FOA}} \\ Y \\ Z \\ X \end{bmatrix} = \begin{bmatrix} 1 \\ u_y \\ u_z \\ u_x \end{bmatrix} S(k,\ell), \\
\vec{I}_a(k,\ell) &= \operatorname{Re}\!\left\{W_{\mathrm{FOA}}^*\,\vec{V}\right\}, \qquad E(k,\ell) = \frac{1}{2}\!\left(\lvert W_{\mathrm{FOA}}\rvert^2 + \|\vec{V}\|_2^2\right), \qquad \psi = 1 - \frac{\|\mathbb{E}[\vec{I}_a]\|_2}{\mathbb{E}[E]} \in [0, 1].
\end{aligned} \tag{C-47}
$$

Here, $W_{\mathrm{FOA}}$ denotes the zeroth-order omnidirectional pressure channel, $\vec{V}=[X,Y,Z]^\top$ is the first-order velocity dipole triplet, and $S(k,\ell)$ is the source STFT envelope. By AM–GM, $\|\vec{I}_a\|_2\le E$ always holds, giving $\psi=0$ in a free field and $\psi=1$ in an isotropic diffuse field (`verify_gate3.py` confirms DOA error $< 10^{-12}\ \mathrm{deg}$ at the float64 machine-precision floor).

<a name="sec-c-5-2"></a>

### C.5.2 $\mathrm{SO}(3)$ Rotational Covariance, First- and Higher-Order Wigner-D Groups, and FuMa Conversion

Under any head rotation $\mathbf{R}\in\mathrm{SO}(3)$, real spherical harmonics decompose into orthogonal $(2n+1)$-dimensional invariant subspaces for each order $n=0,1,2,\dots$, so 3D rotation mixes channels strictly within the same order with zero cross-order leakage.

**Counterclockwise $90^\circ$ Yaw Hand Check**: Rotating a front source $\mathbf{b}_{\mathrm{AmbiX}}=[1,0,0,1]^\top$ about $+z$ moves it to the left $\mathbf{b}'_{\mathrm{AmbiX}}=[1,1,0,0]^\top$; zeroth-order pressure $W_{\mathrm{FOA}}=1$ is invariant, the dipole rotates from $X=1$ to $Y=1$, and total energy $E=1$ is conserved.

Under 3D rotation, active intensity transforms covariantly with invariant norm; if independent per-channel coding introduces a relative phase shift $\Delta\phi_c$, reconstructed intensity attenuates as a cosine:

$$
\vec{I}_a' = \operatorname{Re}\!\left\{W_{\mathrm{FOA}}^* (\mathbf{R}\vec{V})\right\} = \mathbf{R}\,\vec{I}_a, \qquad \|\vec{I}_a'\|_2 = \|\vec{I}_a\|_2, \qquad \hat{I}_{a,c} = \lvert S\rvert^2\, u_c \cos(\Delta\phi_c) \quad (c \in \{x, y, z\}) \tag{C-48}
$$

Here, $\vec{I}_a'$ denotes the rotated intensity vector and $\Delta\phi_c$ is the phase drift of dipole axis $c$ relative to $W_{\mathrm{FOA}}$. A $\pm\pi/2$ phase drift wipes out localization, drift beyond $\pi/2$ mirror-flips the source, and mono downmixing forces $\|\vec{I}_a^{\mathrm{mono}}\|_2=0$ and $\psi=1$.

Define the $3\times 3$ orthogonal permutation matrix $\mathbf{P}_{\mathrm{ACN}}$ mapping $[X,Y,Z]^\top\mapsto[Y,Z,X]^\top$ ($\mathbf{P}_{\mathrm{ACN}}^\top\mathbf{P}_{\mathrm{ACN}}=\mathbf{I}_3$). This constructs the first-order Wigner-D block $\mathbf{D}^{(1)}(\mathbf{R})$ and the four-channel AmbiX rotation operator $\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R})$:

$$
\begin{aligned}
\mathbf{P}_{\mathrm{ACN}} &= \begin{bmatrix} 0 & 1 & 0 \\ 0 & 0 & 1 \\ 1 & 0 & 0 \end{bmatrix}, \qquad \mathbf{D}^{(1)}(\mathbf{R}) = \mathbf{P}_{\mathrm{ACN}}\,\mathbf{R}\,\mathbf{P}_{\mathrm{ACN}}^\top, \qquad \mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R}) = \begin{bmatrix} 1 & \mathbf{0}^\top \\ \mathbf{0} & \mathbf{D}^{(1)}(\mathbf{R}) \end{bmatrix}, \\
\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R})\,\mathbf{b}_{\mathrm{AmbiX}} &= \begin{bmatrix} W_{\mathrm{FOA}} \\ \mathbf{P}_{\mathrm{ACN}}(\mathbf{R}\vec{V}) \end{bmatrix}, \qquad
\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R})^\top \mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R}) = \mathbf{I}_4, \qquad
\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R}_2\mathbf{R}_1) = \mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R}_2)\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R}_1).
\end{aligned} \tag{C-49}
$$

Here, $\mathbf{D}^{(1)}(\mathbf{R})$ denotes the order-1 real spherical-harmonic Wigner-D matrix; the second line proves channel covariance, total energy conservation, group homomorphism, and inverse-equals-transpose simultaneously (`verify_gate3.py` confirms orthogonality, equivariance, and norm errors all $< 10^{-12}$ at the float64 machine-precision floor).

Across all $(N+1)^2$ ACN/SN3D channels of $N$-th-order Higher-Order Ambisonics (HOA), the rotation operator is strictly block-diagonal, while legacy FuMa ($[W_{\mathrm{FOA}}/\sqrt{2}, X, Y, Z]^\top$) converts to AmbiX via one sparse $4\times 4$ matrix $\mathbf{T}_{\mathrm{FuMa}\to\mathrm{AmbiX}}$:

$$
\begin{aligned}
\mathbf{D}_{\mathrm{HOA}}(\mathbf{R}) &= \operatorname{blkdiag}\!\left(1,\; \mathbf{D}^{(1)}(\mathbf{R}),\; \mathbf{D}^{(2)}(\mathbf{R}),\; \dots,\; \mathbf{D}^{(N)}(\mathbf{R})\right), \\
\mathbf{b}_{\mathrm{AmbiX}} &= \begin{bmatrix} W_{\mathrm{FOA}} \\ Y \\ Z \\ X \end{bmatrix} = \begin{bmatrix} \sqrt{2} & 0 & 0 & 0 \\ 0 & 0 & 1 & 0 \\ 0 & 0 & 0 & 1 \\ 0 & 1 & 0 & 0 \end{bmatrix} \begin{bmatrix} W_{\mathrm{FOA}}/\sqrt{2} \\ X \\ Y \\ Z \end{bmatrix} = \mathbf{T}_{\mathrm{FuMa}\to\mathrm{AmbiX}}\,\mathbf{b}_{\mathrm{FuMa}}.
\end{aligned} \tag{C-50}
$$

Here, every higher-order block $\mathbf{D}^{(n)}(\mathbf{R})\in\mathrm{SO}(2n+1)$ can be generated recursively in pure real arithmetic from $\mathbf{D}^{(1)}(\mathbf{R})$ via the Ivanic–Ruedenberg recurrence, conserving acoustic energy independently at each order. Omitting the FuMa transform rotates azimuth by `90°`, swaps elevation, and inflates measured diffuseness.

![Figure C-8: FOA spherical-harmonic polarity and SO(3) rotational equivariance commutative diagram](../figures_en/svg/svg_ch23_foa_so3.svg)

**Reading Figure C-8**: The left panel shows how one monopole plus three dipoles resolve front-back confusion, while the right panel pairs the $\mathrm{SO}(3)$ equivariance diagram with cosine phase-drift attenuation. **Failure Boundary**: Near-field sources, heavy reverberation, or capsule aliasing above `4–5 kHz` bias single-frame intensity DOA; gate on diffuseness or upgrade to HOA.

---

<a name="sec-c-6"></a>

## C.6 G/G/1 Kingman Queueing Tail Latency, Turn-Taking CTMC, and Hessian-Trace KKT Mixed Quantization

This section backs [Chapter 18](18_full-duplex-16step-webrtc-svad.md), [Chapter 19](19_full-duplex-parallel-tdm-continuous.md), [Chapter 21](21_voice-agents-frameworks-edge-cases.md), and [Chapter 22](22_streaming-serving-quant-rollback.md). It derives heavy-traffic queueing divergence, the four-state turn-taking CTMC, and the second-order Hessian KKT optimal bit-allocation theorem.

<a name="sec-c-6-1"></a>

### C.6.1 G/G/1 Kingman Heavy-Traffic Divergence, Four-State CTMC, and Competing Pause Hazards

For a single real-time inference server, let $A_n$ be inter-arrival times, $S_n$ be service durations, and $U_n=S_n-A_{n+1}$ be net increments at utilization $\rho_{\mathrm{util}}=\lambda\mathbb{E}[S]<1$. From Lindley's recursion $W_{n+1}=\max(0, W_n+U_n)$ and idle time $I_n=\max(0,-(W_n+U_n))$, squaring the complementarity identity $W_{n+1}I_n\equiv 0$ in steady state and calibrating against both the heavy-traffic limit ($\rho_{\mathrm{util}}\to 1^-$) and Poisson arrivals ($c_a^2=1$) yields **Kingman's G/G/1 approximation** alongside **Little's Law**:

$$
\begin{aligned}
W_{n+1} &= \max\!\bigl(0,\; W_n + S_n - A_{n+1}\bigr), \qquad \mathbb{E}[W] = \frac{\sigma_U^2 + (\mathbb{E}[U])^2 - \mathbb{E}[I^2]}{2\,(1/\lambda - \mathbb{E}[S])}, \\
W_q^{\mathrm{Kingman}} &\approx \frac{\rho_{\mathrm{util}}}{1 - \rho_{\mathrm{util}}}\cdot\frac{c_a^2 + c_s^2}{2}\cdot\mathbb{E}[S], \qquad L_q = \lambda\, W_q.
\end{aligned} \tag{C-51}
$$

Here, $W_q$ denotes mean queueing wait, $c_a^2$ and $c_s^2$ are squared coefficients of variation for arrivals and service, $\mathbb{E}[S]$ is mean service time, and $L_q$ is mean queue length. For $\mathbb{E}[S]=20\ \mathrm{ms}$ at $\rho_{\mathrm{util}}=0.8$, an M/M/1 queue waits **`80.0 ms`** whereas deterministic M/D/1 halves this to **`40.0 ms`**. Raising $\rho_{\mathrm{util}}$ from `0.50` to `0.95` drives the $(1-\rho_{\mathrm{util}})^{-1}$ pole and sends M/M/1 wait from `20 ms` to `380 ms` (**`19.0×`**), with bursty traffic (high $c_a^2$) amplifying tail spikes further.

Over the four-state full-duplex space $\mathcal{S}=\{\mathrm{SILENCE},\,\mathrm{USER},\,\mathrm{SYSTEM},\,\mathrm{OVERLAP}\}$, state transitions obey the Kolmogorov forward equation governed by generator $\mathbf{Q}_{\mathrm{ctmc}}$. Once the user pauses at $t=0$, competing hazards $\lambda_{\mathrm{usr}}(t)$ and $\lambda_{\mathrm{sys}}(t)$ determine silence survival $S(t)$ and system takeover probability:

$$
\begin{aligned}
\frac{\mathrm{d}\mathbf{P}(t)}{\mathrm{d}t} &= \mathbf{P}(t)\mathbf{Q}_{\mathrm{ctmc}} \implies \mathbf{P}(t) = \exp(t\mathbf{Q}_{\mathrm{ctmc}}), \qquad
\mathbf{Q}_{\mathrm{ctmc}} = \begin{bmatrix}
-3.0 & 1.8 & 1.2 & 0.0 \\
1.5 & -2.5 & 0.4 & 0.6 \\
1.2 & 0.3 & -2.3 & 0.8 \\
0.2 & 3.5 & 1.3 & -5.0
\end{bmatrix}, \\
S(t) &= \exp\!\left(-\int_0^t \bigl(\lambda_{\mathrm{usr}}(u) + \lambda_{\mathrm{sys}}(u)\bigr)\,\mathrm{d}u\right), \qquad P(\text{sys wins}) = \int_0^{\infty} \lambda_{\mathrm{sys}}(t)\,S(t)\,\mathrm{d}t.
\end{aligned} \tag{C-52}
$$

Here, the four-state generator (in $\mathrm{s}^{-1}$) converges to the unique stationary vector **`[0.2912, 0.3606, 0.2629, 0.0853]`** (`8.53%` double-talk; probability conservation and semigroup errors both lie $< 10^{-12}$ at the float64 machine-precision floor). Constant hazards $\lambda_{\mathrm{usr}}=1.2$ and $\lambda_{\mathrm{sys}}=2.8\ \mathrm{s}^{-1}$ yield `250 ms` silence survival `0.3679`, total takeover probability `0.7000`, and in-window takeover `0.4425`.

![Figure 86: G/G/1 Kingman heavy-traffic tail latency divergence and four-state turn-taking CTMC probability evolution](../figures_en/fig86_appc_ctmc_gg1_tail_latency.png)

**Reading Figure 86**: Panel `(a)` highlights the avalanche regime above $\rho_{\mathrm{util}}>0.80$ (`19.0×` jump) and the `50%` deterministic-service cut, while panel `(b)` overlays four-state CTMC relaxation with the silence survival curve.

**Extended Derivation — Non-Homogeneous Weibull Pause Hazard and Fenton–Wilkinson Tail-Latency Convolution (Eq. C-53)**: A Weibull hazard with shape $k>1$ and scale $\eta>0$ models holding back on brief breaths while taking the floor decisively after long pauses. For $M_{\mathrm{hop}}$ cascaded log-normal stages $L_m\sim\mathrm{LogNormal}(\mu_m,\sigma_m^2)$, Fenton–Wilkinson moment matching rapidly approximates end-to-end $p95$ ($z_{0.95}\approx 1.6449$):

$$
\begin{aligned}
\lambda_{\mathrm{sys}}(t) &= \frac{k}{\eta}\left(\frac{t}{\eta}\right)^{k-1}, \qquad S_{\mathrm{sys}}(t) = \exp\!\left(-\left(\frac{t}{\eta}\right)^{k}\right), \\
M_1 &= \sum_{m=1}^{M_{\mathrm{hop}}} e^{\mu_m + \sigma_m^2 / 2}, \qquad V_{\mathrm{tot}} = \sum_{m=1}^{M_{\mathrm{hop}}} \bigl(e^{\sigma_m^2} - 1\bigr) e^{2\mu_m + \sigma_m^2}, \\
\sigma_{\mathrm{eff}}^2 &= \ln\!\left(1 + \frac{V_{\mathrm{tot}}}{M_1^2}\right), \qquad L_{\mathrm{V2V}}^{(p95)} \approx \frac{M_1}{\sqrt{1 + V_{\mathrm{tot}}/M_1^2}}\,\exp\!\left(1.6449\,\sigma_{\mathrm{eff}}\right).
\end{aligned} \tag{C-53}
$$

Here, $M_1$ and $V_{\mathrm{tot}}$ denote the summed mean and variance across hops, and $\sigma_{\mathrm{eff}}$ is the equivalent log standard deviation. For two stages with medians `100 ms` and `200 ms` ($\sigma=0.4$), hand calculation gives $p95\approx 511.2\ \mathrm{ms}$ (simulation `512.1 ms`, error `0.9 ms`), whereas naively summing stage $p95$ values overestimates at `579.3 ms`.

<a name="sec-c-6-2"></a>

### C.6.2 Second-Order Hessian-Trace KKT Mixed-Precision Bit Allocation and SmoothQuant Migration

Expand the loss to second order around a converged minimum ($\nabla_{\mathbf{w}_l}\mathcal{L}(\mathbf{w}^*)\approx\mathbf{0}$, $\mathbf{H}_l\succeq\mathbf{0}$) under a block-diagonal Hessian approximation. Under Bennett's high-resolution independent quantization noise model ($B_l\ge 4$, variance $\Delta_l^2/12$), cyclic trace invariance gives expected loss inflation; at large model scale, Rademacher probes $\mathbf{v}\in\{-1,+1\}^{N_l}$ paired with Hessian-vector products estimate the trace unbiasedly (with zero variance on diagonal Hessians):

$$
\mathbb{E}[\Delta\mathcal{L}_l] = \frac{1}{2}\,\operatorname{Tr}\!\left(\mathbf{H}_l \cdot \frac{\Delta_l^2}{12}\,\mathbf{I}_{N_l}\right) = \frac{\Delta_l^2}{24}\,\operatorname{Tr}(\mathbf{H}_l), \qquad \mathbb{E}_{\mathbf{v}}\!\left[\mathbf{v}^\top \mathbf{H}_l \mathbf{v}\right] = \operatorname{Tr}(\mathbf{H}_l) \tag{C-54}
$$

Here, $\Delta_l\approx R_l 2^{-B_l}$ denotes the quantization step size, $R_l=2x_{\max,l}$ is the full dynamic span, and $\mathbf{H}_l$ is the layer-$l$ Hessian (replaced by Gauss–Newton or Fisher matrices near saddle points). On a 12-dimensional coupled positive-definite Hessian test, relative error is only **`0.16%`**.

Define total sensitivity $c_l=\frac{1}{24}\operatorname{Tr}(\mathbf{H}_l)R_l^2$ and per-parameter sensitivity $\rho_l=c_l/N_l$ across layers or subsystems $l=1,\dots,L_{\mathrm{lyr}}$ (distinct from sequence length $L$). Minimizing the strictly convex objective $\sum_{l=1}^{L_{\mathrm{lyr}}} c_l 4^{-B_l}$ subject to the average bit budget $\sum_{l=1}^{L_{\mathrm{lyr}}} N_l B_l \le N_{\mathrm{tot}}\bar{B}$ satisfies Slater's condition with strictly positive curvature; setting the Lagrangian derivative $-c_l(\ln 4)4^{-B_l^*}+\nu N_l=0$ yields the unique global continuous allocation:

$$
4^{-B_l^*} = \frac{\nu}{(\ln 4)\,\rho_l}, \qquad B_l^* = \bar{B} + \frac{1}{2}\log_2\!\left(\frac{\rho_l}{\prod_{m=1}^{L_{\mathrm{lyr}}} \rho_m^{N_m / N_{\mathrm{tot}}}}\right) \tag{C-55}
$$

Here, $B_l^*$ denotes the continuous optimal bit-width, $L_{\mathrm{lyr}}$ is the number of allocated modules, $\bar{B}$ is the average bit budget, and the denominator is the parameter-weighted geometric mean of sensitivities. Subtracting two modules yields the **golden engineering rule** $B_a^*-B_b^*=\frac{1}{2}\log_2(\rho_a/\rho_b)$: every **`16×`** jump in sensitivity warrants **`+2.0 bits`**, and a **`4096×`** jump warrants **`+6.0 bits`**.

In millions of parameters, let an LLM backbone, audio encoder, and final vocoder stage have sizes `[7000, 300, 40]` and sensitivities `[1, 16, 4096]` under a `6.0 bit` average budget (**`44,040`** Mbit total). The continuous KKT optimum `[5.8856, 7.8856, 11.8856]` cuts proxy loss by **`20.42×`**, whereas naive ceiling rounding `[6, 8, 12]` overshoots by `840` Mbit and is infeasible. Respecting both total budget and an encoder floor of $\ge 8\ \mathrm{bit}$ yields four feasible discrete deployments:

| Scheme Category | Bit-Widths (Backbone, Encoder, Vocoder Tail) | Mbit Total | Proxy Loss | Loss Cut vs Uniform | Budget Status and Deployment Profile |
|---|---|---:|---:|---:|---|
| Uniform baseline | `[6, 6, 6]` | `44,040` | `42.8809` | `1.00×` | Strictly feasible (reference anchor) |
| Continuous KKT optimum | `[5.8856, 7.8856, 11.8856]` | `44,040` | `2.1001` | `20.42×` | Continuous relaxation lower bound |
| **Mixed-layer (Feasible 1)** | **`[5.875, 8, 12]`** | **`44,005`** | **`2.4329`** | **`17.63×`** | Strictly feasible (`7/8` backbone 6b + `1/8` 5b) |
| **Recommended integer (Feasible 2)** | **`[5, 8, 16]`** | **`38,040`** | **`6.9092`** | **`6.21×`** | Strictly feasible (native `5b + INT8 + FP16`) |
| **Compact integer (Feasible 3)** | `[5, 8, 12]` | `37,880` | `6.9189` | `6.20×` | Strictly feasible (requires 12-bit packing) |
| **Commodity integer (Feasible 4)** | `[4, 8, 16]` | `31,040` | `27.4170` | `1.56×` | Strictly feasible (`29.5%` memory saved, `W4A16+INT8+FP16`) |

![Figure 87: Per-subsystem Hessian-sensitivity KKT bit allocation and heavy-tailed outlier activation SQNR collapse curves](../figures_en/fig87_appc_hessian_quant_sensitivity.png)

**Reading Figure 87**: Panel `(a)` shows how trimming the backbone slightly to `5.89b` frees high-precision headroom for the encoder and vocoder tail, slashing loss `20.42×`. Panel `(b)` shows heavy-tailed activations (kurtosis `34.14`) losing **`11.23 dB`** of 4-bit SQNR (`16.13` down to `4.90 dB`) compared with equal-variance Gaussians (`2.98`).

To tame heavy-tailed activation outliers, SmoothQuant divides activation channels and multiplies matching weight channels by positive scale factors $s_j>0$ ($\mathbf{S}=\operatorname{diag}(s_1,\dots,s_{d_{\mathrm{in}}})$), preserving the exact matrix product while migrating quantization difficulty into weights:

$$
\mathbf{Y} = \mathbf{X}\mathbf{W}^\top = \bigl(\mathbf{X}\mathbf{S}^{-1}\bigr)\bigl(\mathbf{S}\mathbf{W}^\top\bigr) = \widehat{\mathbf{X}}\widehat{\mathbf{W}}^\top, \qquad s_j = \frac{\max_t \lvert X_{t,j}\rvert^{\alpha_{\mathrm{sq}}}}{\max_o \lvert W_{o,j}\rvert^{1 - \alpha_{\mathrm{sq}}}} \tag{C-56}
$$

Here, $\mathbf{X}$ and $\mathbf{W}$ denote activations and weights and $\alpha_{\mathrm{sq}}\in[0,1]$ controls migration strength. At $\alpha_{\mathrm{sq}}=0.5$, AM–GM shows that $s_j^*=\sqrt{M_X/M_W}$ simultaneously minimizes both the sum and maximum of the two peaks (for example, $M_X=64, M_W=1 \Rightarrow s_j^*=8$); channels with a zero peak on either side default to $s_j=1$.

![Figure C-9: SmoothQuant outlier channel equivalence diagram migrating single-channel activation spikes onto weights via diagonal scaling S⁻¹ and S](../figures_en/svg/svg_ch23_smoothquant_migration.svg)

**Reading Figure C-9**: Dividing by $s_j$ and multiplying by $s_j$ in the center panel preserves $\mathbf{Y}=\mathbf{X}\mathbf{W}^\top$ identically, balancing both peaks at `8` inside the safe INT8 range on the right.

**Failure Boundaries**: Kingman underestimates jitter under strongly autocorrelated bursts, and homogeneous CTMCs must be replaced by neural time-varying hazards. Hessian KKT also understates distortion below $B_l\le 2\ \mathrm{bit}$ once perturbations exit the local quadratic basin, requiring QAT plus paralinguistic blind listening checks.

---

<a name="sec-c-7"></a>

## C.7 Unified Mathematical Panorama, Zero-GPU Verification Ledger, and Appendix C Advanced Exercises

The book's advanced equations converge along three unifying threads. First, orthogonal phase conservation governs 3D positional encoding and spherical-harmonic acoustics (§C.3.1 and §C.5). Second, information bottlenecks unify quantization, mutual-information bounds, probability flows, and discrete diffusion (§C.2 and §C.4). Third, off-policy gradients, fixed-size state spaces, orthogonal safety steering, queueing processes, and second-order curvature allocation anchor interactive production serving (§C.1, §C.3.2–§C.3.3, and §C.6).

![Figure 142: Unified theoretical map linking six Gate-3 advanced mathematical branches to core engineering and frontier chapters](../figures_en/fig142_concept_gate3_math_unification.png)

**Reading Figure 142**: The bottom tier lists foundational mathematics, while the middle tier connects six toolboxes directly to core engineering and frontier chapters, weaving `C-N1`–`C-N6` into a single proof backbone.

### C.7.1 Complete Zero-GPU Numerical Verification and Degenerate-Limit Master Ledger

| Module / Theorem | Core Verification Target | Key Zero-GPU Measured Readings | Mandatory Degenerate-Limit Check | Source Chapters |
|---|---|---|---|---|
| **§C.1 Core + `C-N3`** | Baseline/PPO/DPO/$k_3$/GSPO/DiffRO + clipped 3-dist IS | $k_3$ cuts var `62.5×`; GSPO `249.5×`; `C-N3` cuts MSE `45×` | $C_{\mathrm{is}}\to\infty$ unbiased; $w_{\mathrm{stale}}\equiv 1$ 2-dist | Chapters 24–26 |
| **§C.2 Core + `C-N4`** | Absorbing ELBO cancellation + VRPO antithetic & Jensen | ELBO err `0.0012`; VRPO `12,475×` / `5.94×` var, `6.4×` bias | $\tau_{\mathrm{mask}}\cdot(1/\tau_{\mathrm{mask}})=1$; even $h\Rightarrow\rho=+1$ | Chapter 35 |
| **§C.2.3 · `C-N6`** | 1D symmetric bimodal OT-CFM closed form & Heun error | `u0_at_zero = 0.0`; $x'=2\tau$ Heun `0.0`; 4/8/16 NFE `1.94–2.54×` | $\sigma_1=0$ dual-Dirac limit; odd zero at $x=0$ | Chapter 35 |
| **§C.3.1 · `C-N1`** | 3D interleaved TMRoPE alias-free span & translation | Contig `6.4046 s` vs inter `108.19–112.52 h` (`6.32e4×`); 1D `0.0` | Pure-audio diagonal reduces to full 1D RoPE | Chapter 12 |
| **§C.3.2 · `C-N2`** | Gated DeltaNet generalized Householder bound & WY | Oblique readout `10.0`; WY output & state diff $< 10^{-12}$ (float64) | $\beta_t=1$ exact erase; $\beta_t=2$ Householder reflection | Chapter 12 |
| **§C.3.3 · `C-N5`** | SARSteer SVD orthogonal zero benign drift & rank bound | 3D yields `[0, 1, 0]`; $d=64,r=12$ orth & drift $< 10^{-12}$ (float64) | $r=0$ naive steering; $r=d \Rightarrow \mathbf{P}_\perp=\mathbf{0}$ | Chapter 16 |
| **§C.4 Contrastive & Eval** | InfoNCE bound, PSD FAD, `SIM-r` bias & BT-Elo | Approaches `1.28 nats`; diag FAD exact `2`; $n=5<d=12$ finite real | $\beta_{\mathrm{col}}=0\Rightarrow\mathrm{SIM\text{-}r}=\mathrm{SIM\text{-}o}$; dual-order cancels $\delta_{\mathrm{pos}}$ | Chapters 23, 31, 34, 36 |
| **§C.5 Spatial & Rotation** | FOA active intensity, Wigner-D $\mathrm{SO}(3)$ & HOA | DOA err $< 10^{-12}\ \mathrm{deg}$; $\psi=0/1$; rot err $< 10^{-12}$ (float64) | Mono downmix sets intensity `0`, $\psi=1$ | Chapter 37 |
| **§C.6 Queue & Quant** | Kingman tail latency, 4-state CTMC & Hessian KKT/SQ | M/M/1 `80 ms` vs M/D/1 `40 ms`; Hessian `0.16%`; KKT `20.42×` | $c_s^2=0$ recovers M/D/1; equal sensitivity uniform | Chapters 18–19, 21–22 |

<a name="sec-c-7-2"></a>

### C.7.2 Appendix C Advanced Exercise Prompts (E38-01 through E38-06)

> Below are all six advanced proof and numerical verification prompts for Appendix C; complete step-by-step solutions and non-circular assertions live in the standalone workbook [`ex38_appendix-advanced-math.md`](../exercises_en/ex38_appendix-advanced-math.md#e38-01).

<a id="q-e38-01"></a>

1. **`E38-01` (Asymmetric PPO Clipping and Three-Distribution Async Off-Policy IS · §C.1 / `C-N3`)**: (1) With $\varepsilon_{\mathrm{clip}}=0.2$, an audio token has advantage $\hat{A}_t=+1.5$ and ratio $\rho_t=0.65$; use Eq. `(C-3)` to decide whether its gradient locks to zero. (2) For $\pi_{\mathrm{beh}}=[0.99,0.01]$, $\pi_{\mathrm{old}}=[0.95,0.05]$, and $\pi_\theta=[0.90,0.10]$ with $g=[1,1]$, use Eqs. `(C-11)`–`(C-13)` to compute bias, variance, and single-sample MSE both unclipped and clipped at $C_{\mathrm{is}}=2.0$. See [`E38-01`](../exercises_en/ex38_appendix-advanced-math.md#e38-01) for full solutions.

<a id="q-e38-02"></a>

2. **`E38-02` (Absorbing ELBO, VRPO Jensen Convergence, and Bimodal OT-CFM · §C.2 / `C-N4` / `C-N6`)**: (1) Under the linear schedule $\bar{\alpha}_{\tau_{\mathrm{mask}}}=1-\tau_{\mathrm{mask}}$, prove from Eq. `(C-18)` why the $1/\tau_{\mathrm{mask}}$ weight does not make the integral diverge. (2) Construct a function even-symmetric about $\tau_{\mathrm{rev}}=0.5$ to verify that antithetic pairing yields $\rho=+1$ and doubles variance. (3) For $\mu=\pm 2$, $\sigma_0=1$, and $\sigma_1=0$, evaluate the marginal velocity at $(\tau=0.5, x=0.5)$ via Eq. `(C-24)` and prove that single-step Heun error vanishes on $x'(\tau)=2\tau$. See [`E38-02`](../exercises_en/ex38_appendix-advanced-math.md#e38-02) for full solutions.

<a id="q-e38-03"></a>

3. **`E38-03` (3D Interleaved TMRoPE, DeltaNet Spectral Bound, and SARSteer · §C.3 / `C-N1` / `C-N2` / `C-N5`)**: (1) At $\theta_{\mathrm{base}}=10^6$ and $d_k=128$, recompute from Eq. `(C-29)` the duration ratio between contiguous `[16,24,24]` (`25 Hz`) and interleaved `[24,20,20]` (`12.5 Hz`), and explain why pure audio escapes the `6.40 s` ceiling. (2) For $\|\mathbf{k}_t\|_2=2$, $\alpha_t=1$, and $\beta_t=1.5$, determine stability via Eq. `(C-31)`. (3) For $\mathbf{Q}_{\mathrm{safe}}=[1,0,0]^\top$ and $\mathbf{v}_{\mathrm{ref}}=[0.8,0.6,0]^\top$, compute the optimal unit steering vector and retained norm ratio via Eqs. `(C-37)`–`(C-38)`. See [`E38-03`](../exercises_en/ex38_appendix-advanced-math.md#e38-03) for full solutions.

<a id="q-e38-04"></a>

4. **`E38-04` (InfoNCE Ceiling, PSD FAD, and BT-Elo Debiasing · §C.4)**: (1) Given true mutual information $I(A;T)=5.0\ \mathrm{nats}$ and $K=32$, compute the InfoNCE lower-bound ceiling and the minimum candidate count $K_{\min}$ needed to reach the true value via Eq. `(C-39)`. (2) Compute by hand the exact FAD between equal-mean diagonal Gaussians $\boldsymbol{\Sigma}_r=\operatorname{diag}(4,1)$ and $\boldsymbol{\Sigma}_g=\operatorname{diag}(1,4)$. (3) Prove via Eq. `(C-46)` how symmetric dual-order swapping eliminates judge position bias $\delta_{\mathrm{pos}}$. See [`E38-04`](../exercises_en/ex38_appendix-advanced-math.md#e38-04) for full solutions.

<a id="q-e38-05"></a>

5. **`E38-05` (FOA Non-Phase-Preserving Inversion and Wigner-D Rotational Conservation · §C.5)**: (1) If independent per-channel compression introduces a $120^\circ$ phase lag on $X$ relative to $W_{\mathrm{FOA}}$, use Eq. `(C-48)` to determine the reconstructed direction and amplitude attenuation of a front source. (2) Use Eq. `(C-49)` to verify the output channels and energy conservation when the first-order Wigner-D matrix for a counterclockwise $90^\circ$ rotation about $+z$ acts on $[1,0,0,1]^\top$. See [`E38-05`](../exercises_en/ex38_appendix-advanced-math.md#e38-05) for full solutions.

<a id="q-e38-06"></a>

6. **`E38-06` (Kingman Deterministic Halving and Hessian KKT / SmoothQuant · §C.6)**: (1) For $\mathbb{E}[S]=20\ \mathrm{ms}$, $c_a^2=1$, and $\rho_{\mathrm{util}}=0.75$, enabling CUDA Graphs lowers $c_s^2$ from `1` to `0`; compute the reduction in mean queueing wait $W_q$ via Eq. `(C-51)`. (2) If the audio encoder has `256×` higher per-parameter Hessian sensitivity than the backbone, compute the extra bits allocated to it via Eq. `(C-55)`. (3) For $M_X=64$ and $M_W=1$, compute the optimal SmoothQuant scale $s_j^*$ and balanced peak magnitude via Eq. `(C-56)`. See [`E38-06`](../exercises_en/ex38_appendix-advanced-math.md#e38-06) for full solutions.
