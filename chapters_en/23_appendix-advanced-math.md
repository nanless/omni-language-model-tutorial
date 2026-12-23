# Appendix C: Gate 3 Advanced Math Toolbox (On-Demand)

🌐 [简体中文](../chapters/23_appendix-advanced-math.md) ｜ **English**

> **Companion Handbooks & Browser Labs**: Refer to [HB-03](../codes/chapters/ch00/research_en/03_training_sft_and_rl_recipes.md) for `verl-omni` and `ms-swift` distributed GRPO/GSPO recipes and [HB-05](../codes/chapters/ch00/research_en/05_exercises_audio_and_labs.md) for the `appendix_c` zero-GPU verification suite; use [Lab 3](../assets/readme/lab/lab03_flow_matching_ode.html?lang=en) for flow-matching ODE trajectory bounds, [Lab 5](../assets/readme/lab/lab05_grpo_diffro_alignment.html?lang=en) for GRPO zero-variance collapse and DiffRO, and [Lab 6](../assets/readme/lab/lab06_quantization_vram_spatial.html?lang=en) for Hessian mixed-precision quantization and the 3D FOA active intensity compass.

Gates 1A and 1B in Chapter 0 cover sampling, time–frequency analysis, attention and position encoding. Chapters 3–6 introduce neural quantization, CTC alignment and optimal-transport flow matching at Gates 2a and 2b. These tools support the main sequence in Chapters 1–16.

When diving deeper into audio reinforcement learning (Chapters 12–13), heterogeneous mixed-precision quantization (Chapter 14), distributional evaluation distances (Chapter 15), spatial Ambisonics rotations (Chapter 18), absorbing-state discrete diffusion (Chapter 17), or queueing tail latency and turn-taking hazards (Chapters 9–10), you will want step-by-step proofs and tight variance bounds.

This appendix forms the book's **Gate 3 on-demand advanced math toolbox**. To preserve zero forward mathematical dependencies, all six self-contained modules are isolated outside Chapter 0 and can be skipped on a first read of the core spine. Unlike Appendices A and B—which provide lookup-oriented convention and fault-triage cards (`E20`/`E21`)—Appendix C uses a **proof-verification exercise layout**: hand-worked toy anchors, zero-skip `aligned` proofs, anchored **proof and degenerate-limit checks (`E23-01`–`E23-06`)**, and sub-0.1 s machine verification via [`verify_gate3.py`](../codes/chapters/appendix_c/verify_gate3.py) (accepting `--exercise 22.1` or aliases `--exercise E23-01` / `--exercise P22-01`).

> **Gate 3 On-Demand Index**: §23.1 serves [Chapter 12](12_multimodal-sft-and-preference.md) and [Chapter 13](13_audio-reinforcement-learning.md) (preference alignment & audio RL); §23.2 serves [Chapter 17](17_continuous-and-diffusion-audio-lm.md) (absorbing discrete diffusion & VRPO); §23.3 serves [Chapter 7](07_audio-understanding-reasoning.md), [Chapter 8](08_music-sfx-av-generation.md), and [Chapter 15](15_evaluation-benchmarks-selection.md) (InfoNCE & PSD-safe FAD); §23.4 serves [Chapter 18](18_spatial-array-enhancement-bridge.md) (FOA & $\mathrm{SO}(3)$ rotations); §23.5 serves [Chapter 9](09_full-duplex-dialogue.md) and [Chapter 10](10_voice-agent-engineering.md) (queueing tail latency & CTMC turn hazards); §23.6 serves [Chapter 14](14_streaming-serving-edge.md) (Hessian quantization sensitivity & optimal bit allocation). All notation obeys [Appendix A](21_appendix-symbols-math.md) rules `N1`–`N8`.

### Chapter Highlights Quick Index (Highlights → Equations / Figures / Experiments)

| Chapter Highlight | Equations | Figures | Experiments / Exercises |
|---|---|---|---|
| PPO Asymmetric Clipping, DPO Partition Cancellation & DiffRO ([§23.1](#sec-23-1)) | Eq. (23-1)–Eq. (23-14) | Fig. 85 | [`E23-01`](#e23-01) |
| Absorbing-Mask Continuous-Time ELBO & Antithetic VRPO Bound ([§23.2](#sec-23-2)) | Eq. (23-15)–Eq. (23-23) | — | [`E23-02`](#e23-02) |
| InfoNCE Ceiling, PSD-Safe FAD & FOA $\mathrm{SO}(3)$ Equivariance ([§23.3](#sec-23-3), [§23.4](#sec-23-4)) | Eq. (23-24)–Eq. (23-44) | — | [`E23-03`](#e23-03), [`E23-04`](#e23-04) |
| Kingman/P-K Queueing Tail, CTMC Generator & Hessian KKT Bits ([§23.5](#sec-23-5), [§23.6](#sec-23-6), [§23.7](#sec-23-7)) | Eq. (23-45)–Eq. (23-60) | Fig. 86, Fig. 87, Fig. 142 | [`E23-05`](#e23-05), [`E23-06`](#e23-06) |

---

<a name="sec-23-1"></a>

## 23.1 Audio Reinforcement Learning, Preference Alignment, and Straight-Through Gumbel-Softmax

This section provides complete derivations for the reinforcement learning interfaces in [Chapter 12](12_multimodal-sft-and-preference.md) (and Chapters 4, 5, 7, and 9): score-function expectations, trust-region clipped gradients, variational Gibbs optima, unbiased KL estimators, sequence-level importance variance compression, and differentiable discrete sampling gradients.

<a name="sec-23-1-1"></a>

### 23.1.1 Physical & Information-Theoretic Intuition and Hand-Worked Toy Anchors

Post-training speech and omni models faces one fundamental obstacle: sampling discrete audio tokens is non-differentiable, whereas naturalness, verifiable acoustic reasoning answers, and full-duplex barge-in timing often yield only a scalar sequence reward $r(x,y)$ once the utterance ends.

Policy-gradient methods (REINFORCE, PPO, GRPO, and GSPO) convert differentiation through discrete sampling into reward-weighted differentiation of log-likelihoods, controlling variance via baselines, clipping, group normalization, or sequence geometric means. Offline preference methods (DPO, SimPO) cancel intractable partition functions analytically via variational Gibbs optima, while DiffRO backpropagates differentiable multi-task reward gradients straight into token logits via Gumbel-Softmax.

Three pencil-and-paper numerical anchors ground these mechanics (the last two match `verify_gate3.py` §23.1):

1. **Two-action hand-worked optimal baseline (30-second check)**: Take $\boldsymbol{\pi} = [0.8, 0.2]^\top$ and $\mathbf{r} = [2, 1]^\top$. Softmax scores $\mathbf{s}(a) = \mathbf{e}_a - \boldsymbol{\pi}$ give $\mathbf{s}(1) = [0.2, -0.2]^\top$ ($\|\mathbf{s}(1)\|_2^2 = 0.08$) and rare-action score $\mathbf{s}(2) = [-0.8, 0.8]^\top$ ($\|\mathbf{s}(2)\|_2^2 = 1.28$, `16×` larger squared leverage), with true gradient $\nabla J = [0.16, -0.16]^\top$. Zero baseline ($b=0$) yields trace variance **`0.4608`**; mean baseline $b_{\mathrm{mean}} = 1.8$ cuts it `4×` to **`0.1152`**; Eq. `(23-3)` gives $b^* = \frac{0.8\cdot 2\cdot 0.08 + 0.2\cdot 1\cdot 1.28}{0.8\cdot 0.08 + 0.2\cdot 1.28} = \mathbf{1.2}$, where both realizations $(2-1.2)[0.2,-0.2]^\top$ and $(1-1.2)[-0.8,0.8]^\top$ equal $[0.16,-0.16]^\top$ and trace variance collapses to **`0.0`**.
2. **Four-action variance-optimal baseline**: Set logits $\mathbf{z} = [0.6, -0.2, 0.1, -0.5]^\top$ (probs $[0.4186, 0.1881, 0.2539, 0.1394]^\top$) and rewards $\mathbf{r} = [1.2, 0.2, 0.8, -0.3]^\top$. With $b=0$, trace variance is **`0.350569`**; subtracting $b_{\mathrm{mean}} = 0.7013$ halves it to **`0.162314`**; the optimal baseline $b^* = 0.5409$ lowers it further to **`0.144164`**, while every constant baseline introduces machine-zero bias **`8.33e-17`**.
3. **Exact DPO partition cancellation**: Take inverse temperature $\beta_{\mathrm{DPO}} = 0.25$ and reference policy $\pi_{\mathrm{ref}} = \operatorname{softmax}([0.2, 0.5, -0.3, 0.1])$, and construct the exact Gibbs optimum $\pi^*(y) = \pi_{\mathrm{ref}}(y)\exp(r(y)/\beta_{\mathrm{DPO}})/Z$. For pair $(y_w=0, y_l=3)$, the implicit reward margin $\beta_{\mathrm{DPO}}\ln\frac{\pi^*(0)}{\pi_{\mathrm{ref}}(0)} - \beta_{\mathrm{DPO}}\ln\frac{\pi^*(3)}{\pi_{\mathrm{ref}}(3)}$ equals the true reward gap $1.2 - (-0.3) = 1.5$ to **`2.22e-16`**.

<a name="sec-23-1-2"></a>

### 23.1.2 REINFORCE Score-Function Gradient and Variance-Optimal Baseline Theorem

Let $\pi_\theta(y\mid x) > 0$ be continuously differentiable in $\theta$ on a finite support—or under dominated convergence on countable supports—so $\nabla_\theta$ exchanges with $\sum_y$ and $\nabla_\theta\ln\pi_\theta$ is well defined. Maximize $J(\theta) = \mathbb{E}_{y\sim\pi_\theta(\cdot\mid x)}[r(x,y)]$ via the log-derivative identity $\nabla_\theta \pi_\theta(y\mid x) = \pi_\theta(y\mid x)\nabla_\theta \ln\pi_\theta(y\mid x)$:

$$\begin{aligned}
\nabla_\theta J(\theta)
&= \nabla_\theta \sum_{y} \pi_\theta(y\mid x)\, r(x,y)
= \sum_{y} r(x,y)\,\nabla_\theta \pi_\theta(y\mid x) \\
&= \sum_{y} \pi_\theta(y\mid x)\, r(x,y)\,\nabla_\theta \ln\pi_\theta(y\mid x)
= \mathbb{E}_{y\sim\pi_\theta}\!\left[r(x,y)\,\nabla_\theta \ln\pi_\theta(y\mid x)\right].
\end{aligned} \tag{23-1}$$

To cut Monte Carlo variance, subtract any baseline $b(x)$ independent of the sampled output $y$. Checking the expectation of the subtracted term confirms strict zero bias:

$$\mathbb{E}_{y\sim\pi_\theta}\!\left[b(x)\,\nabla_\theta \ln\pi_\theta(y\mid x)\right] = b(x)\sum_{y} \nabla_\theta \pi_\theta(y\mid x) = b(x)\,\nabla_\theta \!\left(\sum_{y}\pi_\theta(y\mid x)\right) = b(x)\,\nabla_\theta(1) = \mathbf{0} \tag{23-2}$$

Writing the trajectory score vector $\mathbf{s}_\theta(y) = \nabla_\theta \ln\pi_\theta(y\mid x)$, Eq. `(23-2)` guarantees that $\hat{\mathbf{g}}_b = (r(x,y) - b(x))\,\mathbf{s}_\theta(y)$ is unbiased for all $b(x)$. Since mean $\nabla_\theta J$ does not depend on $b$, expanding the trace variance gives:

$$\operatorname{Tr}(\operatorname{Cov}(\hat{\mathbf{g}}_b)) = \mathbb{E}\!\left[\|\hat{\mathbf{g}}_b - \nabla_\theta J\|_2^2\right] = \mathbb{E}\!\left[\|\hat{\mathbf{g}}_b\|_2^2\right] - \|\nabla_\theta J\|_2^2,$$

Assume the first term is finite and $0<\mathbb{E}[\|\mathbf{s}_\theta\|_2^2]<\infty$. If the score vanishes almost surely, all constant baselines give the same variance. Outside this degenerate case, differentiate the first term with respect to $b$.

$$\begin{aligned}
\frac{\partial}{\partial b}\mathbb{E}\!\left[(r - b)^2 \|\mathbf{s}_\theta\|_2^2\right]
&= -2\,\mathbb{E}\!\left[(r - b)\|\mathbf{s}_\theta\|_2^2\right] = 0 \\
\Longrightarrow\quad b^*(x) &= \frac{\mathbb{E}_{y\sim\pi_\theta}\!\left[r(x,y)\,\|\nabla_\theta \ln\pi_\theta(y\mid x)\|_2^2\right]}{\mathbb{E}_{y\sim\pi_\theta}\!\left[\|\nabla_\theta \ln\pi_\theta(y\mid x)\|_2^2\right]}.
\end{aligned} \tag{23-3}$$

Because the second derivative $2\,\mathbb{E}[\|\mathbf{s}_\theta\|_2^2] > 0$, $b^*(x)$ is the unique global variance minimizer. Geometrically, rare actions carry much longer score vectors and heavier gradient leverage, so $b^*$ weights rewards by $\|\mathbf{s}_\theta\|_2^2$ and pulls toward rare-action rewards (as in §23.1.1, where $b^*=1.2$ moves toward $r_2=1$). When score norm and reward are nearly independent, $b^*(x)$ simplifies to $V(x) = \mathbb{E}[r(x,y)]$—the origin of value critics and GRPO group-mean baselines.

<a name="sec-23-1-3"></a>

### 23.1.3 PPO Trust-Region Clipped Surrogate and Piecewise Gradient Analysis

In multi-step online updates, rollouts are drawn from behavior policy $\pi_{\mathrm{old}}$ while updating $\pi_\theta$. By importance sampling, the expected advantage under $\pi_\theta$ becomes $\mathbb{E}_{y\sim\pi_{\mathrm{old}}}[\rho(\theta)\hat{A}]$, with token ratio $\rho_t(\theta) = \pi_\theta(y_t\mid x,y_{<t})/\pi_{\mathrm{old}}(y_t\mid x,y_{<t})$.

Unbounded importance ratios let a single outlier batch collapse the policy. PPO introduces clipping radius $\varepsilon_{\mathrm{clip}} \in (0, 1)$ to build a pessimistic lower-bound surrogate:

$$L^{\mathrm{CLIP}}(\theta) = \mathbb{E}_{t}\!\left[\min\!\Big(\rho_t(\theta)\,\hat{A}_t,\; \operatorname{clip}\!\bigl(\rho_t(\theta),\, 1-\varepsilon_{\mathrm{clip}},\, 1+\varepsilon_{\mathrm{clip}}\bigr)\hat{A}_t\Big)\right] \tag{23-4}$$

By the chain rule, $\nabla_\theta \rho_t(\theta) = \frac{\nabla_\theta \pi_\theta}{\pi_{\mathrm{old}}} = \rho_t(\theta)\,\nabla_\theta \ln\pi_\theta(y_t\mid x, y_{<t})$. Checking every cell of the `2×3` sign-and-interval truth table shows which branch wins $\min(\rho_t \hat{A}_t,\, \operatorname{clip}(\rho_t)\hat{A}_t)$:

| Advantage Sign | Left ($\rho_t < 1 - \varepsilon_{\mathrm{clip}}$) | Trust Region ($1 - \varepsilon_{\mathrm{clip}} \le \rho_t \le 1 + \varepsilon_{\mathrm{clip}}$) | Right ($\rho_t > 1 + \varepsilon_{\mathrm{clip}}$) |
|---|---|---|---|
| **Positive $\hat{A}_t > 0$ (good token)** | $\rho_t\hat{A}_t$ is smaller $\Rightarrow$ **Active gradient** (corrective pull) | Both match $\Rightarrow$ **Active gradient** | $(1+\varepsilon_{\mathrm{clip}})\hat{A}_t$ caps it $\Rightarrow$ **Locked to $\mathbf{0}$** |
| **Negative $\hat{A}_t < 0$ (bad token)** | $(1-\varepsilon_{\mathrm{clip}})\hat{A}_t$ caps it $\Rightarrow$ **Locked to $\mathbf{0}$** | Both match $\Rightarrow$ **Active gradient** | $\rho_t\hat{A}_t$ is more negative $\Rightarrow$ **Active gradient** (push down) |

At a kink the two one-sided derivatives differ. The table and formula use the derivative from inside the interval at equality. Clipping zeros the gradient only beyond the relevant endpoint:

$$\nabla_\theta L_t^{\mathrm{CLIP}}(\theta) = \begin{cases}
\mathbf{0}, & \hat{A}_t > 0 \ \text{and}\ \rho_t(\theta) > 1 + \varepsilon_{\mathrm{clip}}, \\
\mathbf{0}, & \hat{A}_t < 0 \ \text{and}\ \rho_t(\theta) < 1 - \varepsilon_{\mathrm{clip}}, \\
\rho_t(\theta)\,\hat{A}_t\,\nabla_\theta \ln\pi_\theta(y_t\mid x, y_{<t}), & \text{otherwise}.
\end{cases} \tag{23-5}$$

The intuition is crisp: if a beneficial token ($\hat{A}_t > 0$) has already risen above $(1 + \varepsilon_{\mathrm{clip}})\pi_{\mathrm{old}}$, stop pushing it further; if its ratio instead dropped below $1 - \varepsilon_{\mathrm{clip}}$, keep full gradient flow to pull it back. Degenerate check: on the first on-policy step ($\pi_\theta = \pi_{\mathrm{old}}$), $\rho_t \equiv 1$ and Eq. `(23-5)` reduces identically to standard policy gradient with a baseline.

<a name="sec-23-1-4"></a>

### 23.1.4 KL-Regularized Optimum, DPO Partition Cancellation, and SimPO Length Normalization

Offline audio preference alignment maximizes implicit reward while anchoring the policy close to $\pi_{\mathrm{ref}}$ via a KL-regularized variational problem:

$$\max_{\pi} \; \mathbb{E}_{y\sim\pi(\cdot\mid x)}[r(x,y)] - \beta_{\mathrm{DPO}}\, D_{\mathrm{KL}}\!\left(\pi(\cdot\mid x)\,\|\,\pi_{\mathrm{ref}}(\cdot\mid x)\right) \tag{23-6}$$

Restrict to $\pi \ll \pi_{\mathrm{ref}}$ with finite partition $Z(x) = \sum_{y}\pi_{\mathrm{ref}}(y\mid x)\exp\!\left(\frac{r(x,y)}{\beta_{\mathrm{DPO}}}\right) < \infty$, and define the Gibbs distribution $\pi^*(y\mid x) = \frac{1}{Z(x)}\pi_{\mathrm{ref}}(y\mid x)\exp\!\left(\frac{r(x,y)}{\beta_{\mathrm{DPO}}}\right)$. Multiplying the objective by $-1/\beta_{\mathrm{DPO}}$ and regrouping the log-ratio gives:

$$\begin{aligned}
\mathbb{E}_{y\sim\pi}\!\left[\ln\frac{\pi(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)} - \frac{r(x,y)}{\beta_{\mathrm{DPO}}}\right]
&= \mathbb{E}_{y\sim\pi}\!\left[\ln\frac{\pi(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)\exp(r(x,y)/\beta_{\mathrm{DPO}}) / Z(x)} - \ln Z(x)\right] \\
&= D_{\mathrm{KL}}\!\left(\pi(\cdot\mid x)\,\|\,\pi^*(\cdot\mid x)\right) - \ln Z(x).
\end{aligned} \tag{23-7}$$

Since $\ln Z(x)$ does not depend on $\pi$ and $\ln u \le u - 1$ proves Gibbs' inequality $D_{\mathrm{KL}}(\pi\|\pi^*) = -\mathbb{E}_\pi[\ln(\pi^*/\pi)] \ge -\mathbb{E}_\pi[\pi^*/\pi - 1] = 0$, the unique global optimum is $\pi \equiv \pi^*$. Taking logs solves for the implicit reward in closed form:

$$r(x,y) = \beta_{\mathrm{DPO}}\ln\frac{\pi^*(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)} + \beta_{\mathrm{DPO}}\ln Z(x) \tag{23-8}$$

Under a well-specified Bradley–Terry preference model and policy realizability $\pi^* \in \{\pi_\theta\}$, substituting Eq. `(23-8)` into $P(y_w \succ y_l \mid x) = \sigma(r(x,y_w) - r(x,y_l))$ and parameterizing $\pi^*$ by $\pi_\theta$ cancels the prompt-only partition term $\beta_{\mathrm{DPO}}\ln Z(x)$ identically.

Define margin $m_\theta = \beta_{\mathrm{DPO}}\!\left(\ln\frac{\pi_\theta(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)} - \ln\frac{\pi_\theta(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}\right)$. Since $\pi_{\mathrm{ref}}$ is frozen ($\nabla_\theta \ln\pi_{\mathrm{ref}} = \mathbf{0}$) and $\frac{\mathrm{d}}{\mathrm{d}m}\bigl(-\ln\sigma(m)\bigr) = \frac{\mathrm{d}}{\mathrm{d}m}\ln(1 + e^{-m}) = \frac{-e^{-m}}{1 + e^{-m}} = -\sigma(-m)$, the chain rule yields:

$$\nabla_\theta \mathcal{L}_{\mathrm{DPO}}(\theta) = -\beta_{\mathrm{DPO}}\,\sigma(-m_\theta)\!\left[\nabla_\theta \ln\pi_\theta(y_w\mid x) - \nabla_\theta \ln\pi_\theta(y_l\mid x)\right] \tag{23-9}$$

Here $\sigma(-m_\theta) \in (0, 1)$ acts as an adaptive hard-example weight: near zero when the pair is already ranked confidently, and near $1$ when ranked backward. Replacing the implicit reward with reference-free length-normalized average log-likelihood $r_{\mathrm{SimPO}}(x,y) = \frac{\beta_{\mathrm{SimPO}}}{|y|}\ln\pi_\theta(y\mid x)$ plus target margin $\gamma_{\mathrm{SimPO}} > 0$ eliminates duration bias in TTS preference training:

$$\begin{aligned}
\mathcal{L}_{\mathrm{SimPO}}(\theta) &= -\ln\sigma\!\left(\frac{\beta_{\mathrm{SimPO}}}{|y_w|}\ln\pi_\theta(y_w\mid x) - \frac{\beta_{\mathrm{SimPO}}}{|y_l|}\ln\pi_\theta(y_l\mid x) - \gamma_{\mathrm{SimPO}}\right), \\
\nabla_\theta \mathcal{L}_{\mathrm{SimPO}}(\theta) &= -\beta_{\mathrm{SimPO}}\,\sigma(-m_{\mathrm{SimPO}})\!\left[\frac{1}{|y_w|}\nabla_\theta\ln\pi_\theta(y_w\mid x) - \frac{1}{|y_l|}\nabla_\theta\ln\pi_\theta(y_l\mid x)\right].
\end{aligned} \tag{23-10}$$

In `verify_gate3.py`, the analytical gradients of Eqs. `(23-9)` and `(23-10)` match central finite differences to maximum elementwise errors of **`7.92e-12`** and **`2.20e-11`**, respectively.

<a name="sec-23-1-5"></a>

### 23.1.5 Schulman $k_3$ KL Estimator, GRPO Zero-Variance Collapse, and GSPO Variance Compression

Online audio RL estimates $D_{\mathrm{KL}}(\pi_\theta\|\pi_{\mathrm{ref}}) = \mathbb{E}_{y\sim\pi_\theta}[-\ln \rho_{\mathrm{ref}}(y)]$ along sampled rollouts $y \sim \pi_\theta$, where $\rho_{\mathrm{ref}}(y) = \pi_{\mathrm{ref}}(y)/\pi_\theta(y)$.

Assume both distributions are positive on the same support and $\mathbb E_{\pi_\theta}|\ln\rho_{\mathrm{ref}}|<\infty$. The ratio is defined on sampled outcomes and the reference assigns total mass one there. Set $k_1=-\ln\rho_{\mathrm{ref}}$ and $X=\rho_{\mathrm{ref}}-1$. Then $\mathbb E_{\pi_\theta}X=0$, so $k_3=k_1+X$ is unbiased and pointwise nonnegative.

$$\begin{aligned}
\text{(non-negativity)}\quad & u = \ln \rho_{\mathrm{ref}} \implies k_3(\rho_{\mathrm{ref}}) = e^u - u - 1 \ge 0 \quad (\forall u\in\mathbb{R}), \\
\text{(unbiasedness)}\quad & \mathbb{E}_{y\sim\pi_\theta}[k_3(\rho_{\mathrm{ref}})] = \sum_{y}\pi_\theta(y)\frac{\pi_{\mathrm{ref}}(y)}{\pi_\theta(y)} - \mathbb{E}_{\pi_\theta}[\ln \rho_{\mathrm{ref}}] - 1 = D_{\mathrm{KL}}(\pi_\theta\|\pi_{\mathrm{ref}}).
\end{aligned} \tag{23-11}$$

With policy $[1,0]$ and uniform reference, only the first outcome is sampled. Now $\mathbb E k_3=\ln 2-0.5$ while KL is $\ln 2$. The sum in Eq. `(23-11)` misses half the reference mass.

With common support, finite second moments and $\operatorname{Var}(X)>0$, expand $\operatorname{Var}(k_1+cX)=\operatorname{Var}(k_1)+2c\operatorname{Cov}(k_1,X)+c^2\operatorname{Var}(X)$. Setting its derivative to zero gives $c^*=-\operatorname{Cov}(k_1,X)/\operatorname{Var}(X)$. Choosing $c=1$ cancels the linear term of $-\ln(1+X)$ near zero, but need not minimize variance.

In the four-outcome example in `verify_gate3.py`, KL is `0.123622` and variance falls from `0.251042` to `0.004016`, a factor of `62.5`. With policy $[0.99,0.01]$ and uniform reference, both estimators remain unbiased while variance rises from about $0.209$ to $19.958$.

For GRPO group-relative advantages $\hat{A}_j = (r_j - \mu_R)/(\sigma_R + \delta)$, within-group advantages always sum to zero ($\sum_{j=1}^G \hat{A}_j = 0$, verified to `1.11e-16`). Whenever all $G$ rollouts tie on reward (all right or all wrong), every numerator vanishes and the advantage term has zero gradient. The KL penalty can still contribute a gradient, as in E13-01.

In sparse MoE omni models, router-boundary flips inject independent log-probability spikes $\Delta_{j,t} = \ln\frac{\pi_\theta(y_{j,t}\mid\cdot)}{\pi_{\mathrm{old}}(y_{j,t}\mid\cdot)}$ on individual tokens. Under $\Delta_{j,t} \stackrel{\mathrm{i.i.d.}}{\sim} \mathcal{N}(0, \sigma_{\mathrm{jit}}^2)$, use the Gaussian moment-generating function $\mathbb{E}[e^{tX}] = \exp(t^2\sigma^2/2)$ for $X \sim \mathcal{N}(0,\sigma^2)$ at $t=1, 2$ to get the exact log-normal variance:

$$\operatorname{Var}(e^X) = \mathbb{E}[e^{2X}] - \bigl(\mathbb{E}[e^X]\bigr)^2 = e^{2\sigma^2} - e^{\sigma^2} = e^{\sigma^2}\!\left(e^{\sigma^2} - 1\right).$$

Applying this identity to token ratio $\rho_{j,t} = e^{\Delta_{j,t}}$ ($\sigma^2 = \sigma_{\mathrm{jit}}^2$) and **GSPO**'s length-normalized sequence geometric ratio $s_j = \exp\!\left(\frac{1}{L}\sum_{t=1}^L \Delta_{j,t}\right)$ ($\sigma^2 = \sigma_{\mathrm{jit}}^2 / L$) gives:

$$\begin{aligned}
\operatorname{Var}(\ln s_j) &= \operatorname{Var}\!\left(\frac{1}{L}\sum_{t=1}^{L}\Delta_{j,t}\right) = \frac{\sigma_{\mathrm{jit}}^2}{L}, \\
\operatorname{Var}(\rho_{j,t}) &= e^{\sigma_{\mathrm{jit}}^2}\!\left(e^{\sigma_{\mathrm{jit}}^2} - 1\right), \qquad
\operatorname{Var}(s_j) = e^{\sigma_{\mathrm{jit}}^2/L}\!\left(e^{\sigma_{\mathrm{jit}}^2/L} - 1\right) \approx \frac{\sigma_{\mathrm{jit}}^2}{L}.
\end{aligned} \tag{23-12}$$

The final approximation $e^u(e^u - 1) \approx u$ relies on the small-variance regime $u = \sigma_{\mathrm{jit}}^2/L \ll 1$. Intuitively, one rogue MoE routing spike of $e^5 \approx 148$ wrecks an arithmetic average in linear space, whereas GSPO averages in log space first to dilute single-token glitches by $1/L$. However, if adjacent tokens share router correlation length $\tau_{\mathrm{corr}}$, sequence-ratio variance degrades from $O(1/L)$ to $O(\tau_{\mathrm{corr}}/L)$.

On `verify_gate3.py` at $L=64$—using a non-Gaussian mixture where 15% of tokens incur $\sigma=0.9$ routing spikes, giving roughly $3\times$ larger token linear variance than a matched-variance Gaussian—GSPO compresses log-variance by **`69.05×`** and linear ratio variance by **`249.5×`**. The scaling $\operatorname{Std}(s_j) = O(\sigma_{\mathrm{jit}}/\sqrt{L})$ describes fluctuations. Chapter 13 also considers how the joint likelihood ratio changes with length when narrowing $\varepsilon_{\mathrm{GSPO}}$ from the PPO example of `0.2` to $3\times 10^{-4}\text{–}4\times 10^{-4}$. Variance alone cannot determine the clip width.

In full-duplex **DuplexPO**, timing advantage $\hat{A}^{\mathrm{time}}$ multiplies only tokens inside turn-transition and barge-in windows, while semantic advantage $\hat{A}^{\mathrm{cont}}$ governs content windows. Orthogonal temporal masking prevents interruption penalties from washing out knowledge-QA gradients.

<a name="sec-23-1-6"></a>

### 23.1.6 DiffRO Straight-Through Gumbel-Softmax Distribution and Jacobian Proof

**DiffRO** reparameterizes discrete speech tokens over $\{1,\dots,V\}$ using the Gumbel-Max trick. Draw $u_v \stackrel{\mathrm{i.i.d.}}{\sim} \mathcal{U}(0,1)$ and set $g_v = -\ln(-\ln u_v)$. Inverse-CDF inversion gives its exact CDF and PDF:

$$\begin{aligned}
F(x) &= P(g_v \le x) = P\!\bigl(-\ln(-\ln u_v) \le x\bigr) = P\!\bigl(-\ln u_v \ge e^{-x}\bigr) = P\!\left(u_v \le e^{-e^{-x}}\right) = e^{-e^{-x}}, \\
f(x) &= F'(x) = e^{-e^{-x}}\cdot\bigl(-(-e^{-x})\bigr) = e^{-x - e^{-x}}.
\end{aligned}$$

Because continuous Gumbel draws have zero tie probability and are i.i.d., $c$ wins iff $g_v \le z_c + g_c - z_v$ independently for all $v\ne c$, justifying the product $\prod_{v\ne c} F(\cdot)$ line by line:

$$\begin{aligned}
P\!\left(c = \arg\max_{v}(z_v + g_v)\right)
&= \int_{-\infty}^{+\infty} f(g_c) \prod_{v\ne c} F(z_c + g_c - z_v)\,\mathrm{d}g_c \\
&= \int_{-\infty}^{+\infty} \exp\!\left(-g_c - e^{-g_c} - \sum_{v\ne c} e^{-(z_c - z_v + g_c)}\right)\mathrm{d}g_c \\
&= \int_{-\infty}^{+\infty} \exp\!\left(-g_c - e^{-g_c}\sum_{v=1}^{V} e^{z_v - z_c}\right)\mathrm{d}g_c
= \frac{1}{\sum_{v=1}^{V} e^{z_v - z_c}} = \frac{e^{z_c}}{\sum_{v=1}^{V} e^{z_v}}.
\end{aligned} \tag{23-13}$$

In the penultimate step, set $C = \sum_{v=1}^V e^{z_v - z_c}$ and substitute $w = C e^{-g_c}$, so $\mathrm{d}w = -C e^{-g_c}\,\mathrm{d}g_c$. As $g_c$ runs from $-\infty$ to $+\infty$, $w$ drops from $+\infty$ to $0$, and the minus sign flips limits to give $\frac{1}{C}\int_0^{+\infty} e^{-w}\,\mathrm{d}w = \frac{1}{C}$.

Replacing $\arg\max$ with temperature-$T_g$ relaxation $\tilde{y}_v = \frac{\exp((z_v + g_v)/T_g)}{\sum_{v'} \exp((z_{v'} + g_{v'})/T_g)}$, applying the quotient rule for $v = k$ vs. $v \ne k$ and the chain rule gives:

$$\frac{\partial \tilde{y}_v}{\partial z_k} = \frac{1}{T_g}\,\tilde{y}_v\bigl(\delta_{vk} - \tilde{y}_k\bigr), \qquad \frac{\partial \mathcal{L}}{\partial z_k} = \sum_{v=1}^{V}\frac{\partial \mathcal{L}}{\partial \tilde{y}_v}\frac{\partial \tilde{y}_v}{\partial z_k} = \frac{1}{T_g}\,\tilde{y}_k\!\left(\frac{\partial \mathcal{L}}{\partial \tilde{y}_k} - \sum_{v=1}^{V}\tilde{y}_v\frac{\partial \mathcal{L}}{\partial \tilde{y}_v}\right) \tag{23-14}$$

Equation `(23-14)` evaluates the loss derivative at the **soft output**. Centered differences in `verify_gate3.py` perturb the same soft objective, with error `< 5e-11` (`3.76e-11` to `4.84e-11` across platforms). Total gradient variances here are `0.101715`, `0.007995` and `0.001335` for $T_g=0.2,1,2$. A straight-through estimator evaluates the derivative at the **hard one-hot output**, then uses the soft Jacobian. The soft forward pass converges to one-hot in the absence of ties, yet the gradient estimate can stay biased.

Consider binary logit difference $a$ and the standard logistic difference $G$ of two i.i.d. standard Gumbels, with PDF $f_G(g)=\sigma(g)(1-\sigma(g))\le 1/4$ and $f_G(0)=1/4$. Let $s=\operatorname{sigmoid}((a+G)/T_g)$, $h=\mathbf{1}_{s>1/2}$, and $\mathcal{L}(y)=y^3$. The hard expected loss $\mathbb{E}[h^3]=\operatorname{sigmoid}(a)$ has derivative $1/4$ at $a=0$.

Substitute $u=s$, so $G=T_g\ln\frac{u}{1-u}-a$ and $\frac{\partial s}{\partial a}\frac{\mathrm{d}G}{\mathrm{d}u}=\frac{u(1-u)}{T_g}\cdot\frac{T_g}{u(1-u)}=1$. At $a=0$, $f_G(T_g\ln\frac{u}{1-u})\le 1/4$ tends pointwise to $f_G(0)=1/4$ as $T_g\to 0^+$. Contrasting $\mathcal{L}'(s)=3u^2$ with $\mathcal{L}'(h)=3\mathbf{1}_{u>1/2}$, bounded convergence gives limiting expectations $\int_0^1 \frac{3u^2}{4}\,\mathrm{d}u=1/4$ for the soft loss and $\int_{1/2}^1 \frac{3}{4}\,\mathrm{d}u=3/8$ for straight-through.

![Figure 85: Token-level GRPO vs. sequence-level GSPO importance ratio variance compression and Schulman k_3 vs. k_1 KL estimator positivity and variance reduction](../figures_en/fig85_appc_grpo_gspo_ratio_variance.png)

**How to Read Figure 85 in Three Steps**:

1. **Inspect the log-density y-axis and the `3.2+` outlier spike in Panel `(a)`**: Using a logarithmic probability-density scale exposes heavy-tail outliers invisible on linear axes—the red arrow points to the clipped `3.2+` pileup where roughly `15%` of MoE-jittered tokens inflate token-level GRPO ratio variance to `0.444` (a **`249.5×`** variance spike).
2. **Contrast with the tight teal GSPO distribution in Panel `(a)`**: Sequence-level GSPO takes the length-normalized geometric mean $s_j$ across the sequence, diluting single-token glitches by $1/L$ so variance collapses to `0.0018` and stays tightly locked inside the gray `[0.8, 1.2]` clip window.
3. **Verify the §23.1.5 Schulman $k_3$ KL gain in Panel `(b)`**: Around exact KL `0.1236`, naive $k_1 = -\ln\rho_{\mathrm{ref}}$ swings negative with high variance (`0.2510`), whereas $k_3 = \rho_{\mathrm{ref}} - 1 - \ln\rho_{\mathrm{ref}}$ stays strictly non-negative everywhere (minimum `8e-6`) and cuts variance by **`62.5×`** to `0.0040`.

> **Failure boundary.** A frozen token reward can diverge from perceived waveform quality even when the soft gradient checks out. Check KL to the reference policy and conduct blind tests on the rendered waveform.

<a name="sec-23-1-7"></a>

### 23.1.7 Mathematical Comparison of Core Audio RL Optimizers

To guide algorithm selection and hyperparameter diagnostics in [Chapter 12](12_multimodal-sft-and-preference.md), the table below contrasts all seven optimizers proved in this section:

| Algorithm | Gradient Mechanism | Needs $\pi_{\mathrm{ref}}$ | Ratio / Margin Granularity | Dominant Variance Source | Typical Audio / Omni Failure Mode |
|---|---|---|---|---|---|
| **REINFORCE** | Score function + constant baseline | No | Full trajectory | Reward scale & long-sequence score norm | Slow or unstable convergence on long speech |
| **PPO** | One-sided token clipping + value critic | Yes (KL penalty) | Per-token $\rho_t$ | Critic error & off-policy token drift | High VRAM overhead for critic on long contexts |
| **DPO** | Gibbs optimum canceling partition $Z(x)$ | Yes | Sequence implicit margin | Offline preference label noise | Favors shorter or safe boilerplate replies (length bias) |
| **SimPO** | Length-normalized average log-likelihood | No | Token-averaged margin | Distribution drift without reference anchor | Excessive $\gamma_{\mathrm{SimPO}}$ degrades general fluency |
| **GRPO** | Critic-free within-group normalization | Yes ($k_3$ KL) | Per-token $\rho_{j,t}$ | All-tie prompt groups & MoE routing jitter | Skewed difficulty triggers zero-variance collapse; MoE spikes |
| **GSPO** | Length-normalized sequence geometric mean | Yes ($k_3$ KL) | Sequence-level $s_j$ | Averaged sequence residual ($L\times$ smaller) | Keeping PPO $\varepsilon=0.2$ destroys trust-region constraint |
| **DiffRO** | ST Gumbel-Softmax reparameterization | Yes (KL anchor) | Soft token Jacobian | Low-temperature variance and straight-through bias | Reward-model overfitting triggers vocoder artifacts |

Building on this unified ratio-and-variance foundation, [Chapter 13 §13.2](13_audio-reinforcement-learning.md#sec-13-2) covers modern variants including **DAPO** (Clip-Higher and dynamic sampling), **Dr. GRPO** (debiased length/std normalization), **SAPO** (smooth soft gating), and **Flow-GRPO** for continuous flow-matching SDE rollouts.

<a id="e23-01"></a>

#### E23-01: Theorem Proof & Degenerate Boundary Check (§23.1 · CLI `--exercise E23-01`)

**Question**: Under PPO clipping radius $\varepsilon_{\mathrm{clip}} = 0.2$, an audio token has advantage $\hat{A}_t = +1.5$ while its policy ratio drops to $\rho_t = 0.65$. Does PPO freeze its gradient to zero?

<details>
<summary>💡 Hint</summary>

Falling outside $[1-\varepsilon_{\mathrm{clip}}, 1+\varepsilon_{\mathrm{clip}}]$ does NOT always zero the PPO gradient—check the asymmetric `min` branches in the `2×3` sign table of §23.1.3.

</details>

<details>
<summary>🔑 Key Step</summary>

Evaluate both arguments of $\min(\rho_t \hat{A}_t,\; \operatorname{clip}(\rho_t, 0.8, 1.2)\hat{A}_t)$ at $\hat{A}_t = +1.5, \rho_t = 0.65$: unclipped gives $0.65 \times 1.5 = 0.975$, whereas clipped gives $0.8 \times 1.5 = 1.20$.

</details>

<details>
<summary>✅ Final Answer</summary>

**No (gradient is NOT zeroed).** Since $0.975 < 1.20$, the unclipped branch $\rho_t \hat{A}_t$ wins the `min`, preserving full gradient flow to pull the under-weighted positive-advantage token back up.

</details>

---

<a name="sec-23-2"></a>

## 23.2 Absorbing-Mask Continuous-Time Discrete Diffusion ELBO and VRPO Bounds

This section gives complete derivations for absorbing-mask discrete diffusion audio and omni models in [Chapter 17](17_continuous-and-diffusion-audio-lm.md) (DIFFA, DIFFA-2, LLaDA-TTS, Omni-Diffusion): generator anti-idempotence, closed-form transition exponentials, the continuous-time variational ELBO, and VRPO antithetic variance reduction.

<a name="sec-23-2-1"></a>

### 23.2.1 Intuition, Minimal Toy Example, and Closed-Form Generator Exponential

Consider a length-$L$ discrete audio token sequence $\mathbf{x}_0 = (x_{0,1},\dots,x_{0,L}) \in \{1,\dots,V\}^L$. Following discrete-diffusion convention, $\tau_{\mathrm{mask}}=0$ here denotes clean tokens and $\tau_{\mathrm{mask}}=1$ denotes the fully masked state so integration follows forward corruption.

As $\tau_{\mathrm{mask}}$ increases from $0$ to $1$, each position independently jumps at rate $\sigma(\tau_{\mathrm{mask}}) \ge 0$ into an absorbing mask state $\mathrm{[M]}$ (index $V+1$) from which it never leaves.

Start with a hand-worked $V=2$ ($S=3$ states: `[a, b, M]`) transition matrix. At cumulative noise integral $\Lambda = \ln 2 \approx 0.6931$, survival probability is $\bar{\alpha} = e^{-\Lambda} = 0.5$: each clean token stays unchanged with `50%` probability or enters $\mathrm{[M]}$ with `50%` probability, while $\mathrm{[M]}$ stays absorbed with `100%` probability:

$$\mathbf{Q}_{\mathrm{abs}} = \begin{bmatrix} -1 & 0 & 1 \\ 0 & -1 & 1 \\ 0 & 0 & 0 \end{bmatrix}, \qquad
\mathbf{P}(\Lambda = \ln 2) = \begin{bmatrix} 0.5 & 0 & 0.5 \\ 0 & 0.5 & 0.5 \\ 0 & 0 & 1.0 \end{bmatrix} \tag{23-15}$$

For general vocabulary size $V$ ($S = V + 1$), write the base generator $\mathbf{Q}_{\mathrm{abs}} = \mathbf{1}\mathbf{e}_{\mathrm{M}}^\top - \mathbf{I} \in \mathbb{R}^{S\times S}$, where $\mathbf{1}$ is the all-ones vector and $\mathbf{e}_{\mathrm{M}}$ is the absorbing-state one-hot vector.

First confirm row-sum conservation $\mathbf{Q}_{\mathrm{abs}}\mathbf{1} = \mathbf{1}(\mathbf{e}_{\mathrm{M}}^\top \mathbf{1}) - \mathbf{1} = \mathbf{0}$, then use $\mathbf{e}_{\mathrm{M}}^\top \mathbf{1} = 1$ to square the generator:

$$\mathbf{Q}_{\mathrm{abs}}^2 = \bigl(\mathbf{1}\mathbf{e}_{\mathrm{M}}^\top - \mathbf{I}\bigr)^2 = \mathbf{1}(\mathbf{e}_{\mathrm{M}}^\top \mathbf{1})\mathbf{e}_{\mathrm{M}}^\top - 2\mathbf{1}\mathbf{e}_{\mathrm{M}}^\top + \mathbf{I} = -\bigl(\mathbf{1}\mathbf{e}_{\mathrm{M}}^\top - \mathbf{I}\bigr) = -\mathbf{Q}_{\mathrm{abs}} \tag{23-16}$$

Thus $\mathbf{Q}_{\mathrm{abs}}$ is **anti-idempotent** ($\mathbf{Q}_{\mathrm{abs}}^2 = -\mathbf{Q}_{\mathrm{abs}}$), **not idempotent**: an idempotent matrix satisfies $\mathbf{M}^2 = +\mathbf{M}$ (so $-\mathbf{Q}_{\mathrm{abs}}$ is an idempotent projection), whereas $\mathbf{Q}_{\mathrm{abs}}$ itself has eigenvalues $0$ and $-1$. Physically, absorbing state $\mathrm{[M]}$ acts like a one-way black hole—once a token falls in, repeated transitions cannot send it anywhere new, so all higher powers collapse onto one line with alternating signs.

By induction, $\mathbf{Q}_{\mathrm{abs}}^k = (-1)^{k-1}\mathbf{Q}_{\mathrm{abs}} = -(-1)^k\mathbf{Q}_{\mathrm{abs}}$ for all $k \ge 1$. In the time-inhomogeneous ODE $\frac{\mathrm{d}\mathbf{P}}{\mathrm{d}\tau_{\mathrm{mask}}} = \mathbf{P}(\tau_{\mathrm{mask}})\sigma(\tau_{\mathrm{mask}})\mathbf{Q}_{\mathrm{abs}}$, rate matrices at any two times are scalar multiples of the same constant $\mathbf{Q}_{\mathrm{abs}}$ and thus commute, yielding $\mathbf{P}(\tau_{\mathrm{mask}}) = \exp(\Lambda(\tau_{\mathrm{mask}})\mathbf{Q}_{\mathrm{abs}})$ with $\Lambda(\tau_{\mathrm{mask}}) = \int_0^{\tau_{\mathrm{mask}}} \sigma(u)\,\mathrm{d}u$ without Magnus time ordering:

$$\begin{aligned}
\mathbf{P}(\tau_{\mathrm{mask}})
&= \mathbf{I} + \sum_{k=1}^{\infty} \frac{\Lambda(\tau_{\mathrm{mask}})^k}{k!}\,\mathbf{Q}_{\mathrm{abs}}^k
= \mathbf{I} - \left(\sum_{k=1}^{\infty}\frac{(-\Lambda(\tau_{\mathrm{mask}}))^k}{k!}\right)\mathbf{Q}_{\mathrm{abs}} \\
&= \mathbf{I} - \bigl(e^{-\Lambda(\tau_{\mathrm{mask}})} - 1\bigr)\bigl(\mathbf{1}\mathbf{e}_{\mathrm{M}}^\top - \mathbf{I}\bigr)
= \bar{\alpha}_{\tau_{\mathrm{mask}}}\,\mathbf{I} + (1 - \bar{\alpha}_{\tau_{\mathrm{mask}}})\,\mathbf{1}\mathbf{e}_{\mathrm{M}}^\top,
\end{aligned} \tag{23-17}$$

where $\bar{\alpha}_{\tau_{\mathrm{mask}}} = e^{-\Lambda(\tau_{\mathrm{mask}})} \in [0, 1]$ is the exact survival probability at time $\tau_{\mathrm{mask}}$. Numerical checks use scaling-and-squaring $\exp(\mathbf{A}) = (\exp(\mathbf{A}/2^s))^{2^s}$ with $s$ chosen so $\|\mathbf{A}/2^s\|_\infty \le 1/2$, avoiding catastrophic alternating-sign cancellation in Taylor or Padé series. On `verify_gate3.py` ($V=4,\ \Lambda=0.75$), anti-idempotence error is **`0.0`**, matrix-exponential deviation is **`2.22e-16`**, and row-sum error is **`0.0`**.

<a name="sec-23-2-2"></a>

### 23.2.2 Step-by-Step Continuous-Time Discrete Diffusion ELBO Proof

Divide $[0, 1]$ into $N$ steps of size $\delta = 1/N$ with $\tau_{\mathrm{mask},k} = k\delta$ and $\bar{\alpha}_k = \bar{\alpha}_{\tau_{\mathrm{mask},k}}$. The ELBO lower-bounds the log likelihood. Its negative (NELBO) upper-bounds the negative log likelihood. Jensen's inequality and the Markov factorization give prior, reverse KL and reconstruction terms:

$$\begin{aligned}
-\ln p_\theta(\mathbf{x}_0)
&\le \mathbb{E}_{q(\mathbf{x}_{1:N}\mid \mathbf{x}_0)}\!\left[-\ln\frac{p_\theta(\mathbf{x}_{0:N})}{q(\mathbf{x}_{1:N}\mid \mathbf{x}_0)}\right] \\
&= \underbrace{D_{\mathrm{KL}}\!\bigl(q(\mathbf{x}_N\mid \mathbf{x}_0)\,\|\,p_\theta(\mathbf{x}_N)\bigr)}_{\text{prior }\to\, 0}
+ \sum_{k=2}^{N}\mathbb{E}_{q(\mathbf{x}_k\mid \mathbf{x}_0)}\!\left[D_{\mathrm{KL}}\!\bigl(q(\mathbf{x}_{k-1}\mid \mathbf{x}_k,\mathbf{x}_0)\,\|\,p_\theta(\mathbf{x}_{k-1}\mid \mathbf{x}_k)\bigr)\right]
- \mathbb{E}_{q(\mathbf{x}_1\mid \mathbf{x}_0)}\!\left[\ln p_\theta(\mathbf{x}_0\mid \mathbf{x}_1)\right].
\end{aligned}$$

In the forward absorbing chain, any token still clean at $\tau_{\mathrm{mask},k}$ must have been that exact clean token at $\tau_{\mathrm{mask},k-1}$, giving zero KL. Uncertainty arises only when $x_k = \mathrm{[M]}$: the semigroup transition $\mathbf{P}(\tau_{\mathrm{mask},k-1},\tau_{\mathrm{mask},k}) = \exp((\Lambda_k - \Lambda_{k-1})\mathbf{Q}_{\mathrm{abs}})$ gives one-step survival $e^{-(\Lambda_k-\Lambda_{k-1})} = \bar{\alpha}_k / \bar{\alpha}_{k-1}$ and masking jump probability $1 - \bar{\alpha}_k/\bar{\alpha}_{k-1}$. Applying Bayes' rule gives:

$$q(x_{k-1}=x_0 \mid x_k=\mathrm{[M]},\, x_0) = \frac{q(x_k=\mathrm{[M]}\mid x_{k-1}=x_0)\,q(x_{k-1}=x_0\mid x_0)}{q(x_k=\mathrm{[M]}\mid x_0)} = \frac{\bigl(1 - \bar{\alpha}_k/\bar{\alpha}_{k-1}\bigr)\bar{\alpha}_{k-1}}{1 - \bar{\alpha}_k} = \frac{\bar{\alpha}_{k-1} - \bar{\alpha}_k}{1 - \bar{\alpha}_k}.$$

The complementary mask probability is $1 - \frac{\bar{\alpha}_{k-1}-\bar{\alpha}_k}{1-\bar{\alpha}_k} = \frac{1-\bar{\alpha}_{k-1}}{1-\bar{\alpha}_k}$, yielding the exact single-step posterior:

$$q(x_{k-1} \mid x_k = \mathrm{[M]},\, x_0) = \frac{\bar{\alpha}_{k-1} - \bar{\alpha}_k}{1 - \bar{\alpha}_k}\,\mathbf{e}_{x_0} + \frac{1 - \bar{\alpha}_{k-1}}{1 - \bar{\alpha}_k}\,\mathbf{e}_{\mathrm{M}} \tag{23-18}$$

The reverse model $p_\theta(x_{k-1}\mid \mathbf{x}_k)$ uses the identical mean parameterization, replacing unknown truth $\mathbf{e}_{x_0}$ with network prediction $\hat{\mathbf{p}}_\theta(\cdot\mid \mathbf{x}_k)$ (zero mass on $\mathrm{[M]}$). Because both distributions assign identical mass $\frac{1-\bar{\alpha}_{k-1}}{1-\bar{\alpha}_k}$ to $\mathrm{[M]}$, the mask term contributes $\frac{1-\bar{\alpha}_{k-1}}{1-\bar{\alpha}_k}\ln 1 = 0$, leaving only the $x_0$ term:

$$\begin{aligned}
D_{\mathrm{KL}}\!\left(q(x_{k-1}\mid x_k=\mathrm{[M]}, x_0) \,\|\, p_\theta(x_{k-1}\mid \mathbf{x}_k)\right)
&= \frac{\bar{\alpha}_{k-1} - \bar{\alpha}_k}{1 - \bar{\alpha}_k}\ln\frac{\frac{\bar{\alpha}_{k-1} - \bar{\alpha}_k}{1 - \bar{\alpha}_k}}{\frac{\bar{\alpha}_{k-1} - \bar{\alpha}_k}{1 - \bar{\alpha}_k}\,\hat{p}_\theta(x_0\mid \mathbf{x}_k)} \\
&= \frac{\bar{\alpha}_{k-1} - \bar{\alpha}_k}{1 - \bar{\alpha}_k}\,\bigl(-\ln \hat{p}_\theta(x_0\mid \mathbf{x}_k)\bigr).
\end{aligned} \tag{23-19}$$

Because both $q(\mathbf{x}_{k-1}\mid\mathbf{x}_k,\mathbf{x}_0)$ and factorized $p_\theta(\mathbf{x}_{k-1}\mid\mathbf{x}_k)$ are conditionally independent across positions given $\mathbf{x}_k$, the joint KL splits identically into $\sum_{i=1}^L$. Under $\bar{\alpha}_0 = 1$, $\bar{\alpha}_1 = 0$, and $\bar{\alpha}_\delta = 1 - O(\delta)$, the prior term vanishes and only $O(L\delta)$ positions are masked at step 1 so the reconstruction term vanishes as $O(L\delta) \to 0$. Taking $\delta \to 0^+$ with $\bar{\alpha}_{k-1} - \bar{\alpha}_k = -\bar{\alpha}'_{\tau_{\mathrm{mask}}}\,\mathrm{d}\tau_{\mathrm{mask}} + o(\mathrm{d}\tau_{\mathrm{mask}})$ yields the **continuous-time negative ELBO (NELBO)**:

$$-\ln p_\theta(\mathbf{x}_0) \le \mathcal{L}_{\mathrm{NELBO}}(\theta) = \int_0^1 \frac{-\bar{\alpha}'_{\tau_{\mathrm{mask}}}}{1 - \bar{\alpha}_{\tau_{\mathrm{mask}}}}\,\mathbb{E}_{q(\mathbf{x}_{\tau_{\mathrm{mask}}}\mid \mathbf{x}_0)}\!\left[\sum_{i=1}^{L} \mathbb{I}\!\left[x_{\tau_{\mathrm{mask}},i} = \mathrm{[M]}\right]\bigl(-\ln \hat{p}_\theta(x_{0,i}\mid \mathbf{x}_{\tau_{\mathrm{mask}}})\bigr)\right]\mathrm{d}\tau_{\mathrm{mask}} \tag{23-20}$$

**Singularity cancellation and convergence check**: Under a linear schedule $\bar{\alpha}_{\tau_{\mathrm{mask}}} = 1 - \tau_{\mathrm{mask}}$, the prefactor $\frac{-\bar{\alpha}'_{\tau_{\mathrm{mask}}}}{1 - \bar{\alpha}_{\tau_{\mathrm{mask}}}} = \frac{1}{\tau_{\mathrm{mask}}}$ looks singular as $\tau_{\mathrm{mask}} \to 0^+$. Yet the marginal mask indicator probability is $\mathbb{E}[\mathbb{I}[x_{\tau_{\mathrm{mask}},i}=\mathrm{[M]}]] = 1 - \bar{\alpha}_{\tau_{\mathrm{mask}}} = \tau_{\mathrm{mask}}$, cancelling $1/\tau_{\mathrm{mask}}$ identically in expectation.

For per-mask cross-entropy $c(\tau_{\mathrm{mask}}) = 0.40 + 1.20\tau_{\mathrm{mask}}$, Eq. `(23-20)` averaged over positions integrates exactly to $\int_0^1 (0.40 + 1.20\tau_{\mathrm{mask}})\,\mathrm{d}\tau_{\mathrm{mask}} = \mathbf{1.0000\ \mathrm{nats}}$. A 500-step discrete KL sum in `verify_gate3.py` converges within **`0.0012`**.

<a name="sec-23-2-3"></a>

### 23.2.3 VRPO Discrete-Diffusion Preference Optimization and Antithetic Variance Reduction

Discrete diffusion audio models—such as `DIFFA-2`, which adopts **VRPO** originally introduced by `LLaDA 1.5` for masked diffusion LMs—lack exact autoregressive log-likelihoods $\ln \pi_\theta(y\mid x)$, relying instead on Monte Carlo ELBO estimates $\widehat{\mathrm{ELBO}}_\theta(y\mid x) = -\widehat{\mathcal{L}}_{\mathrm{NELBO}}(\theta; y)$. Denote the single-time unbiased negative loss on preferred and dispreferred outputs by $g_w(\tau_{\mathrm{mask}})$ and $g_l(\tau_{\mathrm{mask}})$.

Assume $g_w$ and $g_l$ each have a finite second moment under uniform sampling. Their difference alone can have a finite variance even when a shared term with infinite variance cancels out.

Drawing $K$ independent uniform times $\tau_{\mathrm{mask},k}^{(w)}, \tau_{\mathrm{mask},k}^{(l)} \sim \mathcal{U}(0,1)$ for each response makes the variance of $\widehat{\Delta}_{\mathrm{ind}} = \frac{1}{K}\sum_{k=1}^K g_w(\tau_{\mathrm{mask},k}^{(w)}) - \frac{1}{K}\sum_{k=1}^K g_l(\tau_{\mathrm{mask},k}^{(l)})$ the direct sum of both variances:

$$\operatorname{Var}\!\left(\widehat{\Delta}_{\mathrm{ind}}\right) = \frac{1}{K}\Bigl(\operatorname{Var}(g_w) + \operatorname{Var}(g_l)\Bigr) \tag{23-21}$$

**Variance-Reduced Preference Optimization (VRPO)** applies two stacked variance-cancellation layers. First, share identical times $\tau_{\mathrm{mask},k}$ across $(y_w, y_l)$ so positively correlated mask-rate trends cancel out. Second, couple the $K$ times into **antithetic pairs** $(u_m, 1 - u_m)$ for $m = 1,\dots,K/2$.

Set $h(\tau_{\mathrm{mask}}) = g_w(\tau_{\mathrm{mask}}) - g_l(\tau_{\mathrm{mask}})$. Because $u$ and $1-u$ share identical marginal distributions, one antithetic pair has variance:

$$\operatorname{Var}\!\left(\frac{h(u)+h(1-u)}{2}\right) = \frac{1}{4}\Bigl(\operatorname{Var}(h(u)) + \operatorname{Var}(h(1-u)) + 2\operatorname{Cov}(h(u), h(1-u))\Bigr).$$

Averaging $K/2$ independent antithetic pairs yields the unbiased estimator $\widehat{\Delta}_{\mathrm{VRPO}} = \frac{1}{K/2}\sum_{m=1}^{K/2}\frac{h(u_m) + h(1 - u_m)}{2}$ with exact variance:

$$\begin{aligned}
\operatorname{Var}\!\left(\widehat{\Delta}_{\mathrm{VRPO}}\right)
&= \frac{1}{K}\Bigl(\operatorname{Var}(h(u)) + \operatorname{Cov}\!\bigl(h(u),\, h(1 - u)\bigr)\Bigr), \\
\operatorname{Var}(h) &= \operatorname{Var}(g_w) + \operatorname{Var}(g_l) - 2\,\operatorname{Cov}(g_w, g_l).
\end{aligned} \tag{23-22}$$

A linear loss has a constant pair average at $u$ and $1-u$. A nonlinear monotone loss need not straddle its mean at every pair. For $h(u)=u^{20}$, both $h(0.2)$ and $h(0.8)$ are below $1/21$.

Take linear loss curves $g_w(\tau_{\mathrm{mask}}) = -(0.30 + 1.0\tau_{\mathrm{mask}})$ and $g_l(\tau_{\mathrm{mask}}) = -(0.65 + 1.1\tau_{\mathrm{mask}})$, whose true margin is $+0.40$. A hand-worked $K=2$ example shows both variance hedges immediately:

| Sampling Strategy ($K=2$ Evaluations) | Winner Times $\tau_{\mathrm{mask}}^{(w)}$ | Loser Times $\tau_{\mathrm{mask}}^{(l)}$ | Estimated Margin $\widehat{\Delta}$ | Error vs. Truth $+0.40$ |
|---|---|---|---|---|
| Independent draws | $(0.20,\ 0.85)$ | $(0.70,\ 0.15)$ | $+0.2925$ | $-0.1075$ (high noise) |
| Shared times (no antithetic pairing) | $(0.20,\ 0.85)$ | $(0.20,\ 0.85)$ | $+0.4025$ | $+0.0025$ (sharp drop) |
| **VRPO shared + antithetic pair** | $(0.20,\ 0.80)$ | $(0.20,\ 0.80)$ | **`+0.4000`** | **`0.0000` (linear trend cancels)** |

For square-integrable monotone $h$ and independent uniform $U,V$, the product $(h(U)-h(V))(h(1-U)-h(1-V))$ is nonpositive. Its expectation equals twice the covariance by expansion. The covariance is strictly negative if $h$ is not almost surely constant. Near-monotonicity alone gives no such guarantee. With $h(u)=(u-0.5)^2$ the pair repeats one value and has twice the variance of the mean of two independent draws.

For linear $h(\tau_{\mathrm{mask}})$, antithetic variance collapses to machine zero (`3.36e-32` in `verify_gate3.py`). Even with nonlinear quadratic curvature (true margin `0.416667`), VRPO stays unbiased (**`0.416665`**) while slashing variance from **`0.086902`** down to **`6.97e-06`**—a **`12,475.0×`** reduction.

> **Section Failure Boundary**: Eq. `(23-20)` approximates multi-token parallel unmasking with a conditionally independent factorized reverse step. Unmasking too many strongly correlated neighboring audio tokens simultaneously opens a joint entropy gap that causes timbre jitter, requiring confidence-guided multi-step schedules or block-diffusion hybrids.

<a name="sec-23-2-4"></a>

### 23.2.4 Parallel Decoding Joint Entropy Gap Bound and Streaming Block Diffusion

Fix the observed context $\mathbf x_{\tau_{\mathrm{mask}}}$ and the subset $\mathcal U$ unmasked in this step. Suppose the **true conditional marginals** are available. To measure dependence lost through independent sampling, compare the true joint posterior with the product of its own marginals.

$$\begin{aligned}
D_{\mathrm{KL}}\!\left(p(\mathbf{x}_{0,\mathcal{U}}\mid \mathbf{x}_{\tau_{\mathrm{mask}}}) \,\Big\|\, \prod_{i\in\mathcal{U}} p(x_{0,i}\mid \mathbf{x}_{\tau_{\mathrm{mask}}})\right)
&= \sum_{i\in\mathcal{U}} H(x_{0,i}\mid \mathbf{x}_{\tau_{\mathrm{mask}}}) - H(\mathbf{x}_{0,\mathcal{U}}\mid \mathbf{x}_{\tau_{\mathrm{mask}}}) \\
&= \mathcal{I}\!\left(\mathbf{x}_{0,\mathcal{U}} \mid \mathbf{x}_{\tau_{\mathrm{mask}}}\right) \ge 0.
\end{aligned} \tag{23-23}$$

The right side of Eq. `(23-23)` is conditional total correlation. Suppress the fixed context and denote the true joint by $p$, its marginals by $p_i$ and model predictions by $q_i$, positive wherever $p_i>0$. Insert $\prod_i p_i$ into the log ratio and take expectations under $p$. Each position-specific term averages under $p_i$, giving $D_{\mathrm{KL}}(p\|\prod_i q_i)=\mathcal I+\sum_i D_{\mathrm{KL}}(p_i\|q_i)$.

Unmasking one position gives zero total correlation. Yet for a true marginal $[0.5,0.5]$ and prediction $[0.75,0.25]$, KL is $\frac12\ln(4/3)\approx0.143841$. Exact sampling in a step requires conditional independence and correct marginals.

**Block diffusion** divides the sequence into causal blocks of length $B_{\mathrm{blk}}$, passes KV caches autoregressively between blocks and iterates within blocks. This limits each dependence approximation to $|\mathcal U|\le B_{\mathrm{blk}}$ positions. Marginal prediction errors still need separate checks.

<a id="e23-02"></a>

#### E23-02: Theorem Proof & Degenerate Boundary Check (§23.2 · CLI `--exercise E23-02`)

**Question**: Under linear schedule $\bar{\alpha}_{\tau_{\mathrm{mask}}} = 1 - \tau_{\mathrm{mask}}$, the prefactor $\frac{-\bar{\alpha}'_{\tau_{\mathrm{mask}}}}{1-\bar{\alpha}_{\tau_{\mathrm{mask}}}} = \frac{1}{\tau_{\mathrm{mask}}}$ in Eq. `(23-20)` blows up as $\tau_{\mathrm{mask}} \to 0^+$. Why is the negative ELBO finite if the mean cross-entropy conditional on masking is uniformly bounded?

<details>
<summary>💡 Hint</summary>

Inspect the integrand of Eq. `(23-20)` as $\tau_{\mathrm{mask}} \to 0^+$: check the marginal probability of the masking indicator $\mathbb{I}[x_{\tau_{\mathrm{mask}},i} = \mathrm{[M]}]$.

</details>

<details>
<summary>🔑 Key Step</summary>

Under the linear schedule $\bar{\alpha}_{\tau_{\mathrm{mask}}} = 1 - \tau_{\mathrm{mask}}$, each token is masked at time $\tau_{\mathrm{mask}}$ with probability $P(x_{\tau_{\mathrm{mask}},i} = \mathrm{[M]}) = 1 - \bar{\alpha}_{\tau_{\mathrm{mask}}} = \tau_{\mathrm{mask}}$; multiply this expectation against the outer factor $1/\tau_{\mathrm{mask}}$.

</details>

<details>
<summary>✅ Final Answer</summary>

The $1/\tau_{\mathrm{mask}}$ singularity cancels identically in expectation: $\frac{1}{\tau_{\mathrm{mask}}} \cdot P(x_{\tau_{\mathrm{mask}},i} = \mathrm{[M]}) = \frac{1}{\tau_{\mathrm{mask}}} \cdot \tau_{\mathrm{mask}} \equiv \mathbf{1}$. The remaining sum of conditional mean cross-entropies is uniformly bounded by assumption over $\tau_{\mathrm{mask}} \in (0, 1]$.

</details>

---

<a name="sec-23-3"></a>

## 23.3 InfoNCE Mutual Information Lower Bound and PSD-Safe Fréchet Audio Distance (FAD)

This section supplies rigorous information-theoretic and optimal-transport proofs for CLAP contrastive pre-training ([Chapter 7](07_audio-understanding-reasoning.md)), music/SFX distributional evaluation ([Chapter 8](08_music-sfx-av-generation.md)), and the rank-deficient `FAD` matrix square-root trap ([Chapter 15](15_evaluation-benchmarks-selection.md)).

<a name="sec-23-3-1"></a>

### 23.3.1 Exact InfoNCE Mutual Information Lower Bound and Symmetric CLAP Gradient

Let audio representation $A$ and paired text representation $T$ follow joint distribution $p(a,t)$ with mutual information $I(A;T) = \mathbb{E}_{p(a,t)}[\ln\frac{p(a,t)}{p(a)p(t)}]$. In a batch of size $K$, anchor $a$ pairs with one true positive $t_1 \sim p(t\mid a)$ and $K-1$ independent negatives $t_2,\dots,t_K \stackrel{\mathrm{i.i.d.}}{\sim} p(t)$. For any critic $f(a,t)$, the InfoNCE loss is:

$$\mathcal{L}_{\mathrm{InfoNCE}}(f; K) = -\mathbb{E}\!\left[\ln\frac{e^{f(a, t_1)}}{e^{f(a, t_1)} + \sum_{j=2}^{K} e^{f(a, t_j)}}\right] \tag{23-24}$$

First solve for the Bayes-optimal critic $f^*$ at finite $K$. Under a uniform positive-index prior $P(\text{pos}=m)=1/K$ and strict positivity $p(t_j)>0$, Bayes' theorem and dividing numerator and denominator by $\prod_{j=1}^K p(t_j)$ give:

$$P(\text{pos}=1 \mid a, t_{1:K}) = \frac{p(t_1\mid a)\prod_{j=2}^K p(t_j)}{\sum_{m=1}^K p(t_m\mid a)\prod_{j\ne m} p(t_j)} = \frac{\dfrac{p(t_1\mid a)}{p(t_1)}}{\sum_{m=1}^K \dfrac{p(t_m\mid a)}{p(t_m)}} \tag{23-25}$$

Cross-entropy attains its global minimum when predicted probabilities match this posterior, giving $e^{f^*(a,t)} \propto \frac{p(t\mid a)}{p(t)} = \frac{p(a,t)}{p(a)p(t)}$. We now establish the strict **non-asymptotic mutual-information lower bound** for **every** critic $f(a,t)$ via Poole et al. (2019)'s exchangeability argument and Donsker–Varadhan duality.

Let $P = p(a, t_1)\prod_{j=2}^K p(t_j)$ denote the batch joint law and $Q = p(a)\prod_{m=1}^K p(t_m)$ denote the decoupled product law, and define the log-ratio bounded above by $\ln K$, $g(a, t_1; t_{2:K}) = \ln\frac{K\, e^{f(a, t_1)}}{\sum_{m=1}^K e^{f(a, t_m)}}$.

Under $Q$, $t_1,\dots,t_K$ are i.i.d. (exchangeable) and independent of $a$, so splitting $K$ copies across all $m$ gives $\mathbb{E}_Q[e^g] = K\,\mathbb{E}_Q\!\left[\frac{e^{f(a, t_1)}}{\sum_{j=1}^K e^{f(a, t_j)}}\right] = \sum_{m=1}^K \mathbb{E}_Q\!\left[\frac{e^{f(a, t_m)}}{\sum_{j=1}^K e^{f(a, t_j)}}\right] = \mathbb{E}_Q[1] = 1$, whence $\ln\mathbb{E}_Q[e^g] = 0$.

Now prove the **Donsker–Varadhan upper bound** in three elementary lines (no black box): assume finite mutual information and a measurable $h$ integrable under P with finite, positive exponential moment under Q. Define the tilted distribution $\mathrm{d}\tilde{Q} = \frac{e^h}{\mathbb{E}_Q[e^h]}\,\mathrm{d}Q$. By Gibbs' inequality ($D_{\mathrm{KL}} \ge 0$):

$$0 \le D_{\mathrm{KL}}\!\left(P \,\|\, \tilde{Q}\right) = \mathbb{E}_P\!\left[\ln\frac{\mathrm{d}P}{\mathrm{d}Q} - h + \ln\mathbb{E}_Q[e^h]\right] = D_{\mathrm{KL}}(P \,\|\, Q) - \mathbb{E}_P[h] + \ln\mathbb{E}_Q[e^h],$$

which rearranges to $\mathbb{E}_P[h] - \ln\mathbb{E}_Q[e^h] \le D_{\mathrm{KL}}(P \,\|\, Q)$. Because $\prod_{j=2}^K p(t_j)$ cancels in $\mathrm{d}P/\mathrm{d}Q$, we have $D_{\mathrm{KL}}(P \,\|\, Q) = I(A; T_1 \mid T_{2:K}) = I(A; T)$. Substituting $h = g$ yields:

$$\begin{aligned}
\ln K - \mathcal{L}_{\mathrm{InfoNCE}}(f; K)
&= \mathbb{E}_{P}\!\left[g(a, t_1; t_{2:K})\right] - \ln\mathbb{E}_{Q}\!\left[e^{g(a, t_1; t_{2:K})}\right] \\
&\le D_{\mathrm{KL}}\!\left(P \,\|\, Q\right) = I(A; T_1 \mid T_{2:K}) = I(A; T).
\end{aligned} \tag{23-26}$$

Under the stated sampling assumptions, nonnegative cross-entropy and Eq. `(23-26)` imply $\ln K-\mathcal L_{\mathrm{InfoNCE}}\le\min(I(A;T),\ln K)$ for any critic with finite expected loss. A constant critic gives zero. The supremum over a class containing constants is therefore nonnegative.

Take independent $A,T$, $K=2$, two independent fair binary candidates and score $f(a,t)=t$. The four equiprobable pairs give mean loss $[2\ln2+\ln(1+e)+\ln(1+e^{-1})]/4\approx0.753204$, hence a bound of $-0.060057$. Under independence, only the optimal bound is guaranteed to be zero.

In symmetric CLAP training, let $\mathbf{u}_a, \mathbf{v}_{t_j} \in \mathbb{S}^{d-1}$ be $\ell_2$-normalized embeddings ($\|\mathbf{u}_a\|_2 = \|\mathbf{v}_{t_j}\|_2 = 1$) with temperature-scaled cosine similarity $f(a,t) = \mathbf{u}_a^\top \mathbf{v}_t / T_{\mathrm{temp}}$ and softmax confusion probabilities $p_{1j} = \frac{\exp(f(a, t_j))}{\sum_{m=1}^K \exp(f(a, t_m))}$. The row-loss gradient with respect to normalized $\mathbf{u}_a$ is:

$$\frac{\partial \mathcal{L}_{\mathrm{InfoNCE}}}{\partial \mathbf{u}_a} = \frac{1}{T_{\mathrm{temp}}}\!\left(\sum_{j=1}^{K} p_{1j}\,\mathbf{v}_{t_j} - \mathbf{v}_{t_1}\right) \tag{23-27}$$

Geometrically, this pulls $\mathbf{u}_a$ toward positive text $\mathbf{v}_{t_1}$ while pushing hardest against whichever hard negatives carry the highest confusion probabilities $p_{1j}$.

**Degenerate check and 2D-vector Gaussian verification**: When $A \perp T$, $I(A;T) = 0$ and $f^* \equiv 0$ yields $\mathcal{L}_{\mathrm{InfoNCE}} = \ln K$, giving an exact lower bound of `0.0` (verified to `0.0`).

For **two correlated 2D standard Gaussian vectors** $A, T \in \mathbb{R}^2$ (a 4D joint Gaussian composed of two independent scalar bivariate pairs each with correlation $\rho = 0.85$), each coordinate contributes $-\frac{1}{2}\ln(1 - \rho^2) \approx 0.640967\ \mathrm{nats}$, so exact mutual information sums to $I(A;T) = 2 \times \bigl[-\frac{1}{2}\ln(1 - 0.85^2)\bigr] = -\ln(1 - 0.85^2) = \mathbf{1.281934\ \mathrm{nats}}$.

This matches `d_mi = 2` in `verify_gate3.py` (distinct from a 1D scalar bivariate normal's $-\frac{1}{2}\ln(1-\rho^2)$). The InfoNCE lower bound tightens monotonically with batch size: **`0.762909`** ($K=4$), **`1.121021`** ($K=16$), and **`1.251332`** ($K=64$), staying strictly below truth.

<a name="sec-23-3-2"></a>

### 23.3.2 Gaussian 2-Wasserstein Distance (FAD) and Rank-Deficient PSD-Safe Eigendecomposition

**1D scalar FAD warmup**: Before tackling matrix square roots, check two 1D Gaussians $P_r = \mathcal{N}(\mu_r, \sigma_r^2)$ and $P_g = \mathcal{N}(\mu_g, \sigma_g^2)$. The optimal monotone transport stretches $x \mapsto \mu_g + \frac{\sigma_g}{\sigma_r}(x - \mu_r)$, giving:

$$W_2^2(P_r, P_g) = (\mu_r - \mu_g)^2 + (\sigma_r - \sigma_g)^2 = (\mu_r - \mu_g)^2 + \sigma_r^2 + \sigma_g^2 - 2\sigma_r\sigma_g.$$

In $d$ dimensions, covariances $\boldsymbol{\Sigma}_r, \boldsymbol{\Sigma}_g$ generally fail to commute, so $2\sigma_r\sigma_g$ generalizes to $2\operatorname{Tr}((\boldsymbol{\Sigma}_r^{1/2}\boldsymbol{\Sigma}_g\boldsymbol{\Sigma}_r^{1/2})^{1/2})$. Now model reference and generated embeddings as $P_r = \mathcal{N}(\boldsymbol{\mu}_r, \boldsymbol{\Sigma}_r)$ and $P_g = \mathcal{N}(\boldsymbol{\mu}_g, \boldsymbol{\Sigma}_g)$, minimizing squared Euclidean transport cost over all couplings $\gamma \in \Pi(P_r, P_g)$:

$$W_2^2(P_r, P_g) = \inf_{\gamma \in \Pi(P_r, P_g)} \mathbb{E}_{(\mathbf{x},\mathbf{y})\sim\gamma}\!\left[\|\mathbf{x} - \mathbf{y}\|_2^2\right] \tag{23-28}$$

Centering via $\tilde{\mathbf{x}} = \mathbf{x} - \boldsymbol{\mu}_r$ and $\tilde{\mathbf{y}} = \mathbf{y} - \boldsymbol{\mu}_g$ eliminates $\mathbb{E}[(\boldsymbol{\mu}_r - \boldsymbol{\mu}_g)^\top(\tilde{\mathbf{x}} - \tilde{\mathbf{y}})] = 0$. Every coupling $\gamma$'s transport cost depends only on its cross-covariance $\mathbf{C}_\gamma = \mathbb{E}_\gamma[\tilde{\mathbf{x}}\tilde{\mathbf{y}}^\top]$, yielding the Gelbrich lower bound:

$$W_2^2(P_r, P_g) = \|\boldsymbol{\mu}_r - \boldsymbol{\mu}_g\|_2^2 + \operatorname{Tr}(\boldsymbol{\Sigma}_r) + \operatorname{Tr}(\boldsymbol{\Sigma}_g) - 2\sup_{\mathbf{C}}\operatorname{Tr}(\mathbf{C}) \tag{23-29}$$

Assume first that $\boldsymbol{\Sigma}_r, \boldsymbol{\Sigma}_g \succ \mathbf{0}$ (the rank-deficient PSD case follows by continuity via $+\varepsilon\mathbf{I}$ or pseudoinverses). Cross-covariance $\mathbf{C} = \mathbb{E}[\tilde{\mathbf{x}}\tilde{\mathbf{y}}^\top]$ must keep the joint covariance block positive semidefinite, expressed via the Schur complement as:

$$\begin{bmatrix} \boldsymbol{\Sigma}_r & \mathbf{C} \\ \mathbf{C}^\top & \boldsymbol{\Sigma}_g \end{bmatrix} \succeq \mathbf{0} \iff \boldsymbol{\Sigma}_g - \mathbf{C}^\top \boldsymbol{\Sigma}_r^{-1} \mathbf{C} \succeq \mathbf{0} \tag{23-30}$$

Setting $\mathbf{U} = \boldsymbol{\Sigma}_r^{-1/2}\mathbf{C}$ gives $\mathbf{U}^\top\mathbf{U} \preceq \boldsymbol{\Sigma}_g$, so $\mathbf{V} = \mathbf{U}\boldsymbol{\Sigma}_g^{-1/2}$ is a contraction with $\|\mathbf{V}\|_2 \le 1$ ($\mathbf{U} = \mathbf{V}\boldsymbol{\Sigma}_g^{1/2}$). Write the SVD $\mathbf{A} = \boldsymbol{\Sigma}_g^{1/2}\boldsymbol{\Sigma}_r^{1/2} = \mathbf{P}\mathbf{S}\mathbf{Q}^\top$ ($s_i \ge 0$) and set $\mathbf{W} = \mathbf{Q}^\top\mathbf{V}\mathbf{P}$.

Since $\|\mathbf{W}\|_2 = \|\mathbf{V}\|_2 \le 1$, Cauchy–Schwarz bounds every diagonal entry $W_{ii} = \mathbf{e}_i^\top \mathbf{W}\mathbf{e}_i \le \|\mathbf{W}\mathbf{e}_i\|_2 \le 1$, directly proving the von Neumann trace bound:

$$\operatorname{Tr}(\mathbf{V}\mathbf{A}) = \operatorname{Tr}(\mathbf{Q}^\top\mathbf{V}\mathbf{P}\mathbf{S}) = \sum_{i=1}^{d} W_{ii}\,s_i \le \sum_{i=1}^{d} s_i = \bigl\|\mathbf{A}\bigr\|_*.$$

Substituting $\mathbf{C} = \boldsymbol{\Sigma}_r^{1/2}\mathbf{V}\boldsymbol{\Sigma}_g^{1/2}$ and nuclear norm $\|\mathbf{A}\|_* = \operatorname{Tr}((\mathbf{A}^\top\mathbf{A})^{1/2})$ gives:

$$\operatorname{Tr}(\mathbf{C}) = \operatorname{Tr}\!\left(\boldsymbol{\Sigma}_r^{1/2}\mathbf{V}\boldsymbol{\Sigma}_g^{1/2}\right) = \operatorname{Tr}\!\left(\mathbf{V}\boldsymbol{\Sigma}_g^{1/2}\boldsymbol{\Sigma}_r^{1/2}\right) \le \bigl\|\boldsymbol{\Sigma}_g^{1/2}\boldsymbol{\Sigma}_r^{1/2}\bigr\|_* = \operatorname{Tr}\!\left(\bigl(\boldsymbol{\Sigma}_r^{1/2}\boldsymbol{\Sigma}_g\boldsymbol{\Sigma}_r^{1/2}\bigr)^{1/2}\right) \tag{23-31}$$

Equality holds at the explicit polar factor $\mathbf{V}^* = \mathbf{Q}\mathbf{P}^\top$, which yields $\mathbf{W}=\mathbf{I}_d$ and $\mathbf{C}^* = \boldsymbol{\Sigma}_r^{1/2}(\boldsymbol{\Sigma}_r^{1/2}\boldsymbol{\Sigma}_g\boldsymbol{\Sigma}_r^{1/2})^{1/2}\boldsymbol{\Sigma}_r^{-1/2}$. Defining symmetric $\mathbf{B} = \boldsymbol{\Sigma}_r^{-1/2}(\boldsymbol{\Sigma}_r^{1/2}\boldsymbol{\Sigma}_g\boldsymbol{\Sigma}_r^{1/2})^{1/2}\boldsymbol{\Sigma}_r^{-1/2}$, the Gaussian Monge map $\mathbf{T}^*(\mathbf{x}) = \boldsymbol{\mu}_g + \mathbf{B}(\mathbf{x}-\boldsymbol{\mu}_r)$ satisfies $\operatorname{Cov}(\mathbf{T}^*(\mathbf{x})) = \mathbf{B}\boldsymbol{\Sigma}_r\mathbf{B} = \boldsymbol{\Sigma}_g$ and attains the Gelbrich bound. By eigenvalue continuity of $(\boldsymbol{\Sigma}_r+\varepsilon\mathbf{I})^{1/2}(\boldsymbol{\Sigma}_g+\varepsilon\mathbf{I})(\boldsymbol{\Sigma}_r+\varepsilon\mathbf{I})^{1/2}$ as $\varepsilon\to 0^+$, the inverse-free **Fréchet Audio Distance (FAD)** remains exact on rank-deficient PSD matrices:

$$\mathrm{FAD}(P_r, P_g) = \|\boldsymbol{\mu}_r - \boldsymbol{\mu}_g\|_2^2 + \operatorname{Tr}(\boldsymbol{\Sigma}_r + \boldsymbol{\Sigma}_g) - 2\operatorname{Tr}\!\left(\bigl(\boldsymbol{\Sigma}_r^{1/2}\boldsymbol{\Sigma}_g\boldsymbol{\Sigma}_r^{1/2}\bigr)^{1/2}\right) \tag{23-32}$$

**Hand-worked diagonal Gaussian anchor**: Set $\boldsymbol{\mu}_r = [0, 1, -0.5, 0.2]^\top$, $\boldsymbol{\mu}_g = [0.5, 0.2, -0.5, 0.7]^\top$, and diagonal variances $\boldsymbol{\lambda}_r = [1, 4, 9, 0.25]$, $\boldsymbol{\lambda}_g = [4, 1, 16, 0.25]$. Mean squared distance is $0.25 + 0.64 + 0 + 0.25 = 1.14$, standard-deviation squared difference is $(1-2)^2 + (2-1)^2 + (3-4)^2 + 0 = 3.00$, summing exactly to **`4.140000`**.

**Why avoid taking the matrix square root of non-symmetric $\boldsymbol{\Sigma}_r\boldsymbol{\Sigma}_g$ directly?** Although $\boldsymbol{\Sigma}_r\boldsymbol{\Sigma}_g$ shares theoretical non-negative eigenvalues with symmetric PSD $\mathbf{M} = \boldsymbol{\Sigma}_r^{1/2}\boldsymbol{\Sigma}_g\boldsymbol{\Sigma}_r^{1/2}$, when evaluation sets are rank-deficient ($n < d$), rounding errors cause general eigensolvers to emit tiny negative or complex conjugate eigenvalues that corrupt the square root.

The safe implementation computes $\boldsymbol{\Sigma}_r^{1/2}$ via symmetric eigendecomposition, forms $\tilde{\mathbf{M}} = \boldsymbol{\Sigma}_r^{1/2}\boldsymbol{\Sigma}_g\boldsymbol{\Sigma}_r^{1/2}$, explicitly symmetrizes $\mathbf{M} = \frac{1}{2}(\tilde{\mathbf{M}} + \tilde{\mathbf{M}}^\top)$, calls `eigvalsh`, and clips $\lambda_k^+ = \max(\lambda_k, 0)$.

On `verify_gate3.py`, this routine hits **`0.0`** error on the diagonal anchor and **`< 1e-13`** symmetry and self-distance errors (`2.1e-14` to `7.1e-14`) on random full-rank inputs. Under rank-deficient stress ($n=5 < d=12$), it cleanly absorbs `-4.3e-16` to `-2.4e-16` rounding eigenvalues and returns real, non-negative FAD **`17.785776`**.

<a name="sec-23-3-3"></a>

### 23.3.3 Joint Concavity and the Direction of Finite-Sample Bias in $\widehat{\mathrm{FAD}}(n)$

[Chapter 15](15_evaluation-benchmarks-selection.md) discusses small-sample FAD extrapolation. Here we ask which way the average estimate moves across repeated samples.

Assume independent reference and generated groups, i.i.d. within each, with finite second moments and $n_r,n_g\ge2$. Use each sample mean and the unbiased sample covariance with denominator $n-1$ in each group. Expanding the squared mean difference using zero-mean estimation errors and independence gives

$$\mathbb{E}\!\left[\|\hat{\boldsymbol{\mu}}_r - \hat{\boldsymbol{\mu}}_g\|_2^2\right] = \|\boldsymbol{\mu}_r - \boldsymbol{\mu}_g\|_2^2 + \frac{\operatorname{Tr}(\boldsymbol{\Sigma}_r)}{n_r} + \frac{\operatorname{Tr}(\boldsymbol{\Sigma}_g)}{n_g} \tag{23-33}$$

Now examine the cross term $-2\operatorname{Tr}((\widehat{\boldsymbol{\Sigma}}_r^{1/2}\widehat{\boldsymbol{\Sigma}}_g\widehat{\boldsymbol{\Sigma}}_r^{1/2})^{1/2})$. By Eqs. `(23-30)`–`(23-31)`, $\Phi(\mathbf{X}, \mathbf{Y}) = \operatorname{Tr}((\mathbf{X}^{1/2}\mathbf{Y}\mathbf{X}^{1/2})^{1/2})$ maximizes linear $\operatorname{Tr}(\mathbf{C})$ over a PSD block constraint.

Joint concavity follows directly because the PSD cone is convex: for any $\lambda \in [0, 1]$ and two feasible triples, $\lambda\mathbf{C}_1 + (1-\lambda)\mathbf{C}_2$ remains feasible for the convex combination of covariances (equivalently Uhlmann–Lieb). Multivariate Jensen's inequality then forces:

$$\mathbb{E}\!\left[\Phi\!\left(\widehat{\boldsymbol{\Sigma}}_r,\, \widehat{\boldsymbol{\Sigma}}_g\right)\right] \le \Phi\!\left(\mathbb{E}[\widehat{\boldsymbol{\Sigma}}_r],\, \mathbb{E}[\widehat{\boldsymbol{\Sigma}}_g]\right) = \Phi(\boldsymbol{\Sigma}_r,\, \boldsymbol{\Sigma}_g) \tag{23-34}$$

The cross term has a negative sign and both covariance traces are unbiased. Equations `(23-33)` and `(23-34)` imply $\mathbb E[\widehat{\mathrm{FAD}}]\ge\mathrm{FAD}_\infty$. A single estimate can fall below the population value. Both sides vanish when both groups are identical constants.

Draw two independent standard normals per group. The mean term has expectation $1$. Each sample standard deviation $S=|X_1-X_2|/\sqrt2$ has the law of an absolute standard normal, so $\mathbb ES=\sqrt{2/\pi}$ and $\mathbb ES^2=1$. The covariance term $(S_r-S_g)^2$ has expectation $2-4/\pi$, giving a total of $3-4/\pi$.

Joint concavity establishes the direction of bias. It does not specify dimension dependence or a second-order remainder. To try linear extrapolation in $1/n$, hold embedding dimension and group size ratio fixed, repeat sampling across sizes and examine residuals and intercept stability.

> **Section Failure Boundary**: InfoNCE cannot exceed $\ln K$, starving small-batch contrastive runs of fine acoustic discrimination. FAD assumes unimodal Gaussian embeddings, so multimodal audio distributions or 16 kHz VGGish features applied to 48 kHz music can miss severe perceptual defects.

<a id="e23-03"></a>

#### E23-03: Theorem Proof & Degenerate Boundary Check (§23.3 · CLI `--exercise E23-03`)

**Question**: Suppose a CLAP audio–text dataset has true mutual information $I(A;T) = 5.0\ \mathrm{nats}$, but you train with batch size $K = 32$. What ceiling does the batch size impose on the InfoNCE bound $\ln K - \mathcal{L}_{\mathrm{InfoNCE}}$?

<details>
<summary>💡 Hint</summary>

Recall the §23.3 InfoNCE bound $I(A; T) \ge \ln K - \mathcal{L}_{\mathrm{InfoNCE}}$ and use the non-negativity floor of discrete cross-entropy $\mathcal{L}_{\mathrm{InfoNCE}}$.

</details>

<details>
<summary>🔑 Key Step</summary>

Because $K$-way Softmax cross-entropy satisfies $\mathcal{L}_{\mathrm{InfoNCE}} \ge 0$ everywhere, the bound $\ln K - \mathcal{L}_{\mathrm{InfoNCE}}$ is hard-capped at $\ln K$ regardless of how high true $I(A; T)$ is.

</details>

<details>
<summary>✅ Final Answer</summary>

At $K = 32$, the InfoNCE bound cannot exceed $\ln 32 \approx \mathbf{3.4657\ \mathrm{nats}}$ (well below $5.0\ \mathrm{nats}$; reaching $5.0$ requires candidate pool size $K \ge \lceil e^5 \rceil = \mathbf{149}$). This is a necessary condition, with no guarantee that the bound is tight.

</details>

---

<a name="sec-23-4"></a>

## 23.4 First-Order Ambisonics (FOA) Active Intensity and $\mathrm{SO}(3)$ Rotational Equivariance

This section builds the formal mathematical bridge between spatial audio foundation models in [Chapter 18](18_spatial-array-enhancement-bridge.md) and the companion monograph *Microphone Array Signal Processing*. We derive AmbiX (ACN/SN3D) active intensity DOA estimation, diffuseness bounds, first-order Wigner-D equivariance under $\mathrm{SO}(3)$, and closed-form codec phase-error degradation.

<a name="sec-23-4-1"></a>

### 23.4.1 Acoustic Physics and AmbiX (ACN/SN3D) Four-Channel Encoding

A single omnidirectional microphone collapses all arriving wavefronts into one scalar pressure trace, irreversibly discarding 3D direction. **First-Order Ambisonics (FOA)** measures zeroth-order omnidirectional pressure alongside three orthogonal first-order dipole pressure gradients at one point, capturing both local pressure and acoustic particle velocity.

Under the **AmbiX (ACN channel order / SN3D semi-normalization)** standard used across spatial audio LMs, let a far-field source lie along unit vector $\vec{u} = [\cos\theta\cos\phi,\; \cos\theta\sin\phi,\; \sin\theta]^\top \in \mathbb{S}^2$ (azimuth $\phi$, elevation $\theta$) with STFT complex envelope $S(k,\ell)$. Ordering real spherical harmonics by magnetic quantum number $m = -1, 0, +1$ yields ACN indices $0,1,2,3$, giving $\mathbf{b}_{\mathrm{FOA}} = [W_{\mathrm{FOA}}, Y, Z, X]^\top$:

$$\mathbf{b}_{\mathrm{FOA}}(k,\ell) = \begin{bmatrix} W_{\mathrm{FOA}}(k,\ell) \\ Y(k,\ell) \\ Z(k,\ell) \\ X(k,\ell) \end{bmatrix} = \begin{bmatrix} 1 \\ \cos\theta\sin\phi \\ \sin\theta \\ \cos\theta\cos\phi \end{bmatrix} S(k,\ell) = \begin{bmatrix} 1 \\ u_y \\ u_z \\ u_x \end{bmatrix} S(k,\ell) \tag{23-35}$$

By the linearized Euler momentum equation $\rho_0 \frac{\partial \vec{v}}{\partial t} = -\nabla p$, a far-field plane wave has pressure $P(k,\ell) \propto W_{\mathrm{FOA}}(k,\ell)$ strictly in phase with normalized particle velocity $\vec{V}(k,\ell) = [X(k,\ell), Y(k,\ell), Z(k,\ell)]^\top = \vec{u}\,S(k,\ell)$.

<a name="sec-23-4-2"></a>

### 23.4.2 Active Sound Intensity Vector, Exact DOA Recovery, and Diffuseness Bounds

Under SN3D unity normalization across $W_{\mathrm{FOA}}$ and $[Y,Z,X]$, define the normalized **active sound intensity vector** $\vec{I}_a$ and acoustic energy density $E$ at bin $[k,\ell]$; raw FuMa $W_{\mathrm{FuMa}}=W_{\mathrm{FOA}}/\sqrt{2}$ breaks this energy balance unless converted first:

$$\vec{I}_a(k,\ell) = \operatorname{Re}\!\left\{W_{\mathrm{FOA}}^*(k,\ell)\,\vec{V}(k,\ell)\right\} = \operatorname{Re}\!\left\{W_{\mathrm{FOA}}^*\begin{bmatrix} X \\ Y \\ Z \end{bmatrix}\right\}, \qquad E(k,\ell) = \frac{1}{2}\!\left(\lvert W_{\mathrm{FOA}}\rvert^2 + \|\vec{V}\|_2^2\right) \tag{23-36}$$

For any soundfield, combining $\|\operatorname{Re}\mathbf{z}\|_2 \le \|\mathbf{z}\|_2$ and scalar homogeneity $\|W_{\mathrm{FOA}}^*\vec{V}\|_2 = |W_{\mathrm{FOA}}|\|\vec{V}\|_2$ with AM–GM proves that active intensity magnitude never exceeds total energy density:

$$\|\vec{I}_a\|_2 = \left\|\operatorname{Re}\!\left\{W_{\mathrm{FOA}}^*\vec{V}\right\}\right\|_2 \le \lvert W_{\mathrm{FOA}}\rvert\,\|\vec{V}\|_2 \le \frac{1}{2}\!\left(\lvert W_{\mathrm{FOA}}\rvert^2 + \|\vec{V}\|_2^2\right) = E \tag{23-37}$$

Take expectations and use the triangle inequality on mean intensity. For finite positive mean energy this gives a bounded dimensionless **soundfield diffuseness** $\psi$:

$$\psi = 1 - \frac{\|\mathbb{E}[\vec{I}_a]\|_2}{\mathbb{E}[E]} \in [0, 1] \tag{23-38}$$

Check both physical limits. First, substituting a single free-field plane wave from Eq. `(23-35)` gives $\vec{I}_a = \lvert S\rvert^2 \vec{u}$ and $E = \lvert S\rvert^2$, so $\psi = 0$ and $\hat{\vec{u}} = \vec{I}_a / \|\vec{I}_a\|_2$ recovers exact azimuth $\hat{\phi} = \operatorname{atan2}(\hat{u}_y, \hat{u}_x)$ and elevation $\hat{\theta} = \arcsin(\hat{u}_z)$.

Second, an isotropic diffuse reverberant field formed by six uncorrelated equal-energy plane waves along $\pm x, \pm y, \pm z$ cancels opposing dipoles so $\mathbb{E}[\vec{I}_a] = \mathbf{0}$ while $\mathbb{E}[E] > 0$, yielding $\psi = 1$. On `verify_gate3.py` at $(\phi=37^\circ, \theta=22^\circ)$, free-field DOA error is **`3.55e-15°`**, free-field diffuseness is **`0.0`**, and six-wave diffuse field $\psi$ is exactly **`1.0`**.

<a name="sec-23-4-3"></a>

### 23.4.3 $\mathrm{SO}(3)$ Wigner-D Equivariance and Codec Phase-Distortion Bound

**Two-angle intuition bridge ($0^\circ$ vs. $90^\circ$)**: Place a horizontal loudspeaker ($\theta = 0^\circ$) with complex envelope $S$ dead ahead at $\phi = 0^\circ$ ($\vec{u} = [1, 0, 0]^\top$). Eq. `(23-35)` encodes it as $[1, 0, 0, 1]^\top S$, putting all dipole energy in $X$ and zero in $Y$.

Rotate the source $90^\circ$ counter-clockwise to the left at $\phi = 90^\circ$ ($\vec{u}' = [0, 1, 0]^\top$). The encoding becomes $[1, 1, 0, 0]^\top S$: omnidirectional $W_{\mathrm{FOA}} = S$ and vertical $Z = 0$ stay untouched while dipole energy shifts cleanly from $X$ to $Y$.

In plain words, **rotational equivariance** means that rotating the source (or listener head) by $\mathbf{R}$ in 3D space and then encoding produces the exact same 4-channel vector as encoding first and left-multiplying by a fixed $4\times 4$ orthogonal matrix $\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R})$.

Now generalize to any 3D rotation $\mathbf{R} \in \mathrm{SO}(3)$ ($\mathbf{R}^\top\mathbf{R} = \mathbf{I}_3$, $\det\mathbf{R} = +1$), rotating the source to $\vec{u}' = \mathbf{R}\vec{u}$. Let $\mathbf{P}_{\mathrm{acn}}$ permute Cartesian $[X, Y, Z]^\top$ into AmbiX ACN dipole order $[Y, Z, X]^\top$:

$$\begin{aligned}
\mathbf{P}_{\mathrm{acn}} &= \begin{bmatrix} 0 & 1 & 0 \\ 0 & 0 & 1 \\ 1 & 0 & 0 \end{bmatrix}, \qquad \mathbf{D}^{(1)}(\mathbf{R}) = \mathbf{P}_{\mathrm{acn}}\,\mathbf{R}\,\mathbf{P}_{\mathrm{acn}}^\top \in \mathrm{SO}(3), \\
\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R}) &= \begin{bmatrix} 1 & \mathbf{0}^\top \\ \mathbf{0} & \mathbf{D}^{(1)}(\mathbf{R}) \end{bmatrix} \in \mathrm{SO}(4)
\end{aligned} \tag{23-39}$$

Because $\mathbf{P}_{\mathrm{acn}}$ is an even 3-cycle, $\det(\mathbf{P}_{\mathrm{acn}})=+1$, so $\det(\mathbf{D}^{(1)}(\mathbf{R}))=\det(\mathbf{R})=+1$ and the representation is a group homomorphism $\mathbf{D}^{(1)}(\mathbf{R}_1\mathbf{R}_2)=\mathbf{D}^{(1)}(\mathbf{R}_1)\mathbf{D}^{(1)}(\mathbf{R}_2)$. Pairing $\mathbf{D}^{(1)}(\mathbf{R})$ with scalar order 0 forms $\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R})$, matching Chapter 18 Eq. `(18-21)`, and maps $[1, 0, 0, 1]^\top S$ straight to $[1, 1, 0, 0]^\top S$ under $\mathbf{R}_z(\pi/2)$.

For any $\mathbf{R} \in \mathrm{SO}(3)$, **first-order AmbiX rotational equivariance** follows immediately:

$$\begin{aligned}
\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R})\,\mathbf{b}_{\mathrm{FOA}}(\vec{u})
&= \begin{bmatrix} 1 & \mathbf{0}^\top \\ \mathbf{0} & \mathbf{P}_{\mathrm{acn}}\mathbf{R}\mathbf{P}_{\mathrm{acn}}^\top \end{bmatrix}
\begin{bmatrix} 1 \\ \mathbf{P}_{\mathrm{acn}}\vec{u} \end{bmatrix} S
= \begin{bmatrix} 1 \\ \mathbf{P}_{\mathrm{acn}}\mathbf{R}(\mathbf{P}_{\mathrm{acn}}^\top \mathbf{P}_{\mathrm{acn}})\vec{u} \end{bmatrix} S \\
&= \begin{bmatrix} 1 \\ \mathbf{P}_{\mathrm{acn}}(\mathbf{R}\vec{u}) \end{bmatrix} S
= \mathbf{b}_{\mathrm{FOA}}(\mathbf{R}\vec{u}).
\end{aligned} \tag{23-40}$$

Omnidirectional $W_{\mathrm{FOA}}$ stays invariant under every 3D rotation while $\vec{V}' = \mathbf{R}\vec{V}$. Because $\mathbf{R}$ is real, it commutes with $\operatorname{Re}\{\cdot\}$, establishing active-intensity covariance and Euclidean norm conservation:

$$\vec{I}_a' = \operatorname{Re}\!\left\{W_{\mathrm{FOA}}^* (\mathbf{R}\vec{V})\right\} = \mathbf{R}\,\vec{I}_a, \qquad \|\vec{I}_a'\|_2 = \sqrt{\vec{I}_a^\top \mathbf{R}^\top \mathbf{R}\vec{I}_a} = \|\vec{I}_a\|_2 \tag{23-41}$$

Now quantify what happens when a phase-agnostic codec quantizes the four channels independently, injecting relative phase drifts $\Delta\phi_x, \Delta\phi_y, \Delta\phi_z$ against $W_{\mathrm{FOA}}$. Substituting into Eq. `(23-36)` and applying Euler's identity $\operatorname{Re}\{e^{\mathrm{j}\Delta\phi_c}\} = \cos(\Delta\phi_c)$ yields cosine attenuation along each axis:

$$\hat{I}_{a,c} = \operatorname{Re}\!\left\{W_{\mathrm{FOA}}^*\, u_c\, S\, e^{\mathrm{j}\Delta\phi_c}\right\} = \lvert S\rvert^2\, u_c \cos(\Delta\phi_c), \qquad c \in \{x, y, z\} \tag{23-42}$$

A $\pm\pi/2$ inter-channel phase error zeroes out that spatial axis entirely, and errors beyond $\pi/2$ mirror-flip the perceived source direction. Downmixing FOA to mono (dropping $Y,Z,X$) collapses $\vec{I}_a^{\mathrm{mono}} = \mathbf{0}$ and $\psi = 1.0$.

On `verify_gate3.py` for arbitrary Euler rotation ($48^\circ, -27^\circ, 63^\circ$), orthogonality error is **`<= 4.5e-16`**, determinant is **`1.0`**, equivariance error is **`<= 4.5e-16`**, intensity covariance error is **`< 1.5e-16`**, norm conservation error is **`<= 1.2e-16`**, and mono downmix intensity is **`0.0`**.

> **Section Failure Boundary**: In near-field or heavily reverberant scenes, pressure and particle velocity develop quadrature phase shifts so reactive intensity $\vec{I}_r = \operatorname{Im}\{W_{\mathrm{FOA}}^*\vec{V}\} \ne \mathbf{0}$, biasing single-frame DOA estimates. Mitigate with diffuseness gating or multi-frame Higher-Order Ambisonics (HOA).

<a name="sec-23-4-4"></a>

### 23.4.4 FuMa-to-AmbiX Conversion Matrix and Higher-Order Ambisonics (HOA) Interface

When bridging legacy Furse–Malham (FuMa) spatial recordings into modern AmbiX (ACN/SN3D) spatial audio LMs, note that FuMa scales $W_{\mathrm{FuMa}} = W_{\mathrm{FOA}} / \sqrt{2}$ and orders channels as $[W_{\mathrm{FuMa}}, X, Y, Z]^\top$. The exact linear conversion matrix is:

$$\mathbf{b}_{\mathrm{AmbiX}} = \begin{bmatrix} W_{\mathrm{FOA}} \\ Y \\ Z \\ X \end{bmatrix} = \begin{bmatrix}
\sqrt{2} & 0 & 0 & 0 \\
0 & 0 & 1 & 0 \\
0 & 0 & 0 & 1 \\
0 & 1 & 0 & 0
\end{bmatrix}
\begin{bmatrix} W_{\mathrm{FuMa}} \\ X \\ Y \\ Z \end{bmatrix} = \mathbf{T}_{\mathrm{FuMa}\to\mathrm{AmbiX}}\,\mathbf{b}_{\mathrm{FuMa}} \tag{23-43}$$

Generalizing to $N$-th order spherical harmonics (**Higher-Order Ambisonics, HOA**), each order $n \in \{0, 1, \dots, N\}$ spans $2n + 1$ orthogonal basis functions for $\sum_{n=0}^N (2n + 1) = (N + 1)^2$ total channels. Under any 3D rotation $\mathbf{R} \in \mathrm{SO}(3)$, distinct orders never mix, giving a clean **block-diagonal Wigner-D operator**:

$$\mathbf{D}_{\mathrm{HOA}}^{(N)}(\mathbf{R}) = \operatorname{diag}\!\Big(1,\; \mathbf{D}^{(1)}(\mathbf{R}),\; \mathbf{D}^{(2)}(\mathbf{R}),\; \dots,\; \mathbf{D}^{(N)}(\mathbf{R})\Big) \in \mathrm{SO}\!\bigl((N+1)^2\bigr) \tag{23-44}$$

For $N=1$, Eq. `(23-44)` gives a $1\oplus3$ representation. For identical input and output representations, a network $F$ is equivariant if $F(D(R)x)=D(R)F(x)$ for every rotation $R$ and input $x$. Preserving each block norm alone cannot ensure the right direction.

In first-order Cartesian coordinates take $F=\operatorname{diag}(1,-1,-1)$ and a positive $90^\circ$ rotation $R$ about $z$. Then $FR\mathbf e_x=-\mathbf e_y$ while $RF\mathbf e_x=\mathbf e_y$, both of norm $1$. The identity operator commutes with every rotation. Compare directional components when testing equivariance.

<a id="e23-04"></a>

#### E23-04: Theorem Proof & Degenerate Boundary Check (§23.4 · CLI `--exercise E23-04`)

**Question**: A phase-agnostic neural codec compresses the four FOA channels independently and introduces a $120^\circ$ ($2\pi/3$) phase lag on channel $X$ relative to $W_{\mathrm{FOA}}$. Where does a source originally straight ahead ($+x$) appear after decoding?

<details>
<summary>💡 Hint</summary>

FOA directional localization is governed by the active acoustic intensity vector $\vec{I}_a \propto \operatorname{Re}(W_{\mathrm{FOA}}^* \cdot [X, Y, Z]^\top)$ (Eq. `23-42`), whose sign follows $\cos(\Delta\phi)$.

</details>

<details>
<summary>🔑 Key Step</summary>

Substitute the $120^\circ$ inter-channel phase lag on $X$ into Eq. `(23-42)`: $\hat{I}_{a,x} = |S|^2 \cos(120^\circ)$.

</details>

<details>
<summary>✅ Final Answer</summary>

$\hat{I}_{a,x} = \mathbf{-\frac{1}{2}|S|^2 < 0}$: the sign flips negative at half magnitude, reflecting the perceived source from dead ahead ($+x$) to **directly behind ($-x$)**.

</details>

---

<a name="sec-23-5"></a>

## 23.5 G/G/1 Kingman Queueing Tail Latency and Continuous-Time Markov Turn Hazards

This section derives the continuous-time full-duplex turn dynamics of [Chapter 9](09_full-duplex-dialogue.md) and concurrent queueing tail latency of [Chapter 10](10_voice-agent-engineering.md), explaining heavy-traffic latency cliffs and probability conservation across bidirectional dialogue states.

<a name="sec-23-5-1"></a>

### 23.5.1 Lindley Recursion, Exact M/G/1 Limit, and Kingman Heavy-Traffic Law

Model a single real-time speech inference node (streaming ASR, Thinker, or vocoder server). Assume first-come, first-served operation. Inter-arrival times and service times each form an independent, identically distributed sequence. The two sequences are independent of one another. Inter-arrival times $A_n$ have mean $1/\lambda$ and squared coefficient of variation $c_a^2 = \operatorname{Var}(A)/\mathbb{E}[A]^2$; service times $S_n$ have mean $\mathbb{E}[S] = 1/\mu$ and squared CV $c_s^2 = \operatorname{Var}(S)/\mathbb{E}[S]^2$; server utilization is $\rho_{\mathrm{util}} = \lambda\mathbb{E}[S] < 1$.

Queueing waiting times $W_n$ obey **Lindley's recursion**:

$$W_{n+1} = \max\!\bigl(0,\; W_n + S_n - A_{n+1}\bigr) \tag{23-45}$$

Let net increment $U_n = S_n - A_{n+1}$ with mean $\mathbb{E}[U] = \mathbb{E}[S](1 - 1/\rho_{\mathrm{util}}) < 0$ and variance $\sigma_U^2 = \operatorname{Var}(S) + \operatorname{Var}(A)$. Introduce **server idle time** $I_n = \max(0, -(W_n + U_n))$—how long the GPU sits waiting after finishing job $n$ before job $n+1$ arrives. Either job $n+1$ arrives before or exactly at completion ($I_n=0$) or the server idles ($W_{n+1}=0$), giving $W_{n+1} - I_n = W_n + U_n$ and $W_{n+1}I_n \equiv 0$.

Assume finite stationary second moment $\mathbb{E}[W^2] < \infty$. Because $W_n$ depends only on prior history, $W_n$ is independent of $U_n = S_n - A_{n+1}$, justifying $\mathbb{E}[W_n U_n] = \mathbb{E}[W]\mathbb{E}[U]$. Squaring both sides and taking stationary expectations ($W_{n+1} \stackrel{d}{=} W_n$) yields:

$$\begin{aligned}
\mathbb{E}[W^2] + \mathbb{E}[I^2]
&= \mathbb{E}[W^2] + 2\,\mathbb{E}[W]\,\mathbb{E}[U] + \mathbb{E}[U^2] \\
\Longrightarrow\quad \mathbb{E}[W] &= \frac{\mathbb{E}[U^2] - \mathbb{E}[I^2]}{-2\,\mathbb{E}[U]} = \frac{\sigma_U^2 + (\mathbb{E}[U])^2 - \mathbb{E}[I^2]}{2\,(1/\lambda - \mathbb{E}[S])}.
\end{aligned} \tag{23-46}$$

**Key bridge (`(22-46) → (22-47)`): why does Kingman calibrate $c_a^2 / \rho_{\mathrm{util}}$ to $\rho_{\mathrm{util}}\,c_a^2$?** Plugging $\sigma_U^2 = (c_s^2 + c_a^2 / \rho_{\mathrm{util}}^2)\mathbb{E}[S]^2$ and $1/\lambda - \mathbb{E}[S] = \frac{1-\rho_{\mathrm{util}}}{\rho_{\mathrm{util}}}\mathbb{E}[S]$ into Eq. `(23-46)` and naively dropping $(\mathbb{E}[U])^2 - \mathbb{E}[I^2]$ gives:

$$\frac{\sigma_U^2}{2\,(1/\lambda - \mathbb{E}[S])} = \frac{\rho_{\mathrm{util}}\, c_s^2 + c_a^2 / \rho_{\mathrm{util}}}{2\,(1 - \rho_{\mathrm{util}})}\,\mathbb{E}[S].$$

Notice that $c_a^2$ carries factor $1/\rho_{\mathrm{util}}$ rather than $\rho_{\mathrm{util}}$. Kingman calibrates it to $\rho_{\mathrm{util}}(c_a^2 + c_s^2)$ for two exact reasons: first, as $\rho_{\mathrm{util}} \to 1^-$, $1/\rho_{\mathrm{util}}$ and $\rho_{\mathrm{util}}$ both approach $1$, so both expressions are asymptotically identical.

Second, for Poisson arrivals ($c_a^2 = 1$), steady-state balance gives $\mathbb{E}[I]=-\mathbb{E}[U]=(1-\rho_{\mathrm{util}})/\lambda$, and exponential memorylessness yields $I\mid\{I>0\}\sim\mathrm{Exp}(\lambda)$ with $P(I>0)=\lambda\mathbb{E}[I]=1-\rho_{\mathrm{util}}$. Hence $\mathbb{E}[I^2]=2(1-\rho_{\mathrm{util}})/\lambda^2$ and $\sigma_U^2+(\mathbb{E}[U])^2-\mathbb{E}[I^2]=(c_s^2+1)\mathbb{E}[S]^2$, recovering the exact **M/G/1 Pollaczek–Khinchine formula** for all $\rho_{\mathrm{util}} \in (0, 1)$, paired below with **Little's Law**:

$$W_q^{\mathrm{Kingman}} \approx \frac{\rho_{\mathrm{util}}}{1 - \rho_{\mathrm{util}}}\cdot\frac{c_a^2 + c_s^2}{2}\cdot\mathbb{E}[S], \qquad L_q = \lambda\, W_q \tag{23-47}$$

Eq. `(23-47)` makes three sharp, testable engineering predictions:

1. **Exact M/M/1 limit** ($c_a^2 = 1, c_s^2 = 1$): Exact with zero approximation error: $W_q = \frac{\rho_{\mathrm{util}}}{1-\rho_{\mathrm{util}}}\mathbb{E}[S]$. At $\mathbb{E}[S] = 20\ \mathrm{ms}$ and $\rho_{\mathrm{util}} = 0.8$, waiting time is exactly **`80.0 ms`**.
2. **How much does service variability matter?** Keep Poisson arrivals, mean service time and utilization fixed. The M/G/1 mean wait is $40(1+c_s^2)$ ms. Reducing $c_s^2$ from 1 to 0.25 lowers it from 80 to 50 ms. Only deterministic service (M/D/1, $c_s^2=0$) reaches **`40.0 ms`**. Remeasure the service mean and variance after enabling CUDA Graphs or fixed batching.
3. **Distinguish arrivals from occupancy.** In the M/M/1 example, raising utilization from 0.50 to 0.95 changes the arrival rate from 25 to 47.5 requests per second. Mean waiting time rises from 20 to 380 ms, a **`19.0×`** increase. Including the request in service, mean occupancy $\lambda(W_q+\mathbb{E}[S])$ rises from $25\times0.04=1$ to $47.5\times0.40=19$.

<a name="sec-23-5-2"></a>

### 23.5.2 Turn-Taking CTMC Kolmogorov Forward Equation, Semigroup, and Competing Risks

At any instant $t \ge 0$, a full-duplex conversation occupies one of four states $\mathcal{S} = \{\mathrm{SILENCE},\, \mathrm{USER},\, \mathrm{SYSTEM},\, \mathrm{OVERLAP}\}$. In rate generator $\mathbf{Q}_{\mathrm{ctmc}} \in \mathbb{R}^{4\times 4}$, off-diagonal hazards satisfy $Q_{ij} \ge 0$ and diagonal exit rates satisfy $Q_{ii} = -\sum_{j\ne i} Q_{ij} \le 0$, so $\mathbf{Q}_{\mathrm{ctmc}}\mathbf{1} = \mathbf{0}$.

Write transition probabilities $P_{ij}(t) = P(X_t = j \mid X_0 = i)$. Over infinitesimal step $h \to 0^+$, the Markov property gives $\mathbf{P}(t + h) = \mathbf{P}(t)(\mathbf{I} + h\mathbf{Q}_{\mathrm{ctmc}} + o(h))$. Dividing by $h$ yields the **Kolmogorov forward ODE** and matrix exponential solution:

$$\frac{\mathrm{d}\mathbf{P}(t)}{\mathrm{d}t} = \mathbf{P}(t)\mathbf{Q}_{\mathrm{ctmc}}, \qquad \mathbf{P}(0) = \mathbf{I} \quad\Longrightarrow\quad \mathbf{P}(t) = \exp(t\mathbf{Q}_{\mathrm{ctmc}}) = \sum_{k=0}^{\infty}\frac{t^k}{k!}\mathbf{Q}_{\mathrm{ctmc}}^k \tag{23-48}$$

Three exact conservation laws follow immediately:

1. **Non-negativity and unit row sums**: Uniformizing $\mathbf{Q}_{\mathrm{ctmc}} = \mathbf{M} - \gamma\mathbf{I}$ with $\gamma \ge \max_i |Q_{ii}|$ makes $\mathbf{M} \ge \mathbf{0}$ entrywise, so $\mathbf{P}(t) = e^{-\gamma t}\exp(t\mathbf{M}) \ge \mathbf{0}$; moreover $\mathbf{Q}_{\mathrm{ctmc}}\mathbf{1} = \mathbf{0}$ forces $\mathbf{Q}_{\mathrm{ctmc}}^k\mathbf{1} = \mathbf{0}$ for $k \ge 1$, giving $\mathbf{P}(t)\mathbf{1} = \mathbf{1}$ for all $t \ge 0$.
2. **Chapman–Kolmogorov semigroup**: Since $t_1\mathbf{Q}_{\mathrm{ctmc}}$ and $t_2\mathbf{Q}_{\mathrm{ctmc}}$ commute, $\mathbf{P}(t_1)\mathbf{P}(t_2) = e^{t_1\mathbf{Q}_{\mathrm{ctmc}}}e^{t_2\mathbf{Q}_{\mathrm{ctmc}}} = \mathbf{P}(t_1 + t_2)$.
3. **Stationary balance & ergodicity**: Because $P_{ii}(t) \ge e^{Q_{ii}t} > 0$, any finite irreducible CTMC is automatically aperiodic, admitting a unique stationary distribution $\boldsymbol{\pi}^\top\mathbf{Q}_{\mathrm{ctmc}} = \mathbf{0}$, $\boldsymbol{\pi}^\top\mathbf{1} = 1$, with $\mathbf{P}(t) \to \mathbf{1}\boldsymbol{\pi}^\top$ as $t \to \infty$.

Inspect the four-state dialogue generator verified in `verify_gate3.py` (units $\mathrm{s}^{-1}$):

$$\mathbf{Q}_{\mathrm{ctmc}} = \begin{bmatrix}
-3.0 & 1.8 & 1.2 & 0.0 \\
1.5 & -2.5 & 0.4 & 0.6 \\
1.2 & 0.3 & -2.3 & 0.8 \\
0.2 & 3.5 & 1.3 & -5.0
\end{bmatrix} \tag{23-49}$$

In row 4 (`OVERLAP`), the agent yields back to `USER` at $3.5\ \mathrm{s}^{-1}$—nearly triple its floor-grab rate of $1.3\ \mathrm{s}^{-1}$—naturally capping steady-state double-talk. Solving $\boldsymbol{\pi}^\top \mathbf{Q}_{\mathrm{ctmc}} = \mathbf{0}$ gives unique stationary probabilities **`[0.2912, 0.3606, 0.2629, 0.0853]`** (`8.53%` overlap), with verified row-sum error **`2.22e-16`**, conservation error **`1.44e-15`**, semigroup error **`1.50e-15`**, stationary residual **`1.43e-16`**, and ergodic error **`1.89e-15`**.

Next derive [Chapter 9](09_full-duplex-dialogue.md)'s **non-homogeneous competing-risk pause equation**. Once the user pauses at $t=0$, let $\lambda_{\mathrm{usr}}(t)$ and $\lambda_{\mathrm{sys}}(t)$ be cause-specific hazards with zero simultaneous tie probability and $\int_0^\infty(\lambda_{\mathrm{usr}}+\lambda_{\mathrm{sys}})\,\mathrm{d}u=\infty$ so $S(\infty)=0$. Joint silence survival $S(t)$ satisfies $\frac{\mathrm{d}S}{\mathrm{d}t} = -(\lambda_{\mathrm{usr}}(t) + \lambda_{\mathrm{sys}}(t))S(t)$, integrating to:

$$S(t) = \exp\!\left(-\int_0^t \bigl(\lambda_{\mathrm{usr}}(u) + \lambda_{\mathrm{sys}}(u)\bigr)\,\mathrm{d}u\right), \qquad P(\text{sys wins}) = \int_0^{\infty} \lambda_{\mathrm{sys}}(t)\,S(t)\,\mathrm{d}t \tag{23-50}$$

Take constant hazards $\lambda_{\mathrm{usr}}=1.2\ \mathrm{s}^{-1}$ and $\lambda_{\mathrm{sys}}=2.8\ \mathrm{s}^{-1}$. With **no deadline**, Eq. `(23-50)` gives $\int_0^\infty 2.8e^{-4t}\,\mathrm dt=2.8/4=0.7$. At $250\ \mathrm{ms}$, survival is $S(0.25)=e^{-1}\approx0.367879$. The probability that the system speaks first within this window is $\int_0^{0.25}2.8e^{-4t}\,\mathrm dt=0.7(1-e^{-1})\approx0.442484$.

![Figure 86: G/G/1 Kingman heavy-traffic tail-latency divergence curves and four-state turn-taking CTMC probability evolution](../figures_en/fig86_appc_ctmc_gg1_tail_latency.png)

**How to Read Figure 86 in Three Steps**:

1. **Locate the $\rho > 0.80$ overload cliff and the `19.0×` jump in Panel `(a)`**: The pink shaded band marks the tail-latency cliff; on the blue M/M/1 mean-wait curve, raising GPU queue utilization from `0.50` to `0.95` multiplies mean waiting time **`19.0×`** (`20 → 380 ms`), while the red Lindley-simulated M/M/1 $p_{99}$ tail rockets toward the vertical asymptote past `0.80`.
2. **Compare mean waits in panel (a).** At utilization 0.8, M/M/1 gives 80 ms and deterministic M/D/1 gives 40 ms. For $c_a^2=c_s^2=2$, Eq. (23-47) estimates 160 ms for G/G/1, about twice the M/M/1 value.
3. **Panel (b) overlays two models.** The four solid curves in Eq. `(23-49)` allow returns to silence. The dashed rust curve uses separate rates in Eq. `(23-50)` and counts survival until first exit. The red point has height `0.368`. The separate probability that the system speaks first within this window is about `44.25%`.

> **Section Failure Boundary**: Kingman's approximation can underpredict jitter under ultra-low load or bursty correlated arrivals. Homogeneous CTMCs assume memoryless exponential dwell times, whereas real human pauses evolve non-monotonically; production turn-taking models feed neural time-varying hazards into Eq. `(23-50)`.

<a name="sec-23-5-3"></a>

### 23.5.3 Non-Homogeneous Weibull Pause Hazard and Multi-Stage Log-Normal Tail Convolution

To lift the memoryless constraint of homogeneous CTMCs, conversational analysis often models pause take-over with a **Weibull time-varying hazard**: during the first 150 ms of a pause the speaker is likely just drawing breath, keeping agent hazard low, before rising sharply past 300 ms once syntax closes. With shape $k > 1$ and scale $\eta > 0$:

$$\lambda_{\mathrm{sys}}(t) = \frac{k}{\eta}\left(\frac{t}{\eta}\right)^{k-1}, \qquad S_{\mathrm{sys}}(t) = \exp\!\left(-\int_0^t \lambda_{\mathrm{sys}}(u)\,\mathrm{d}u\right) = \exp\!\left(-\left(\frac{t}{\eta}\right)^{k}\right) \tag{23-51}$$

Degenerate checks: $k = 1$ collapses to memoryless constant hazard $1/\eta$, while $k = 2$ (Rayleigh hazard) ramps linearly with pause length, suppressing premature interruptions early while taking the floor decisively on longer silences.

Meanwhile, for the five-stage serial cascaded agent in [Chapter 10](10_voice-agent-engineering.md) and [Appendix B](22_appendix-guide.md) `E22-10`, independent log-normal stages $L_m \sim \mathrm{LogNormal}(\mu_m, \sigma_m^2)$ have exact additive mean and variance. Matching moments via the **Fenton–Wilkinson approximation** yields a closed-form $p95$ estimator:

$$\begin{aligned}
M_1 &= \sum_{m=1}^{M} e^{\mu_m + \sigma_m^2 / 2}, \qquad
V_{\mathrm{tot}} = \sum_{m=1}^{M} \bigl(e^{\sigma_m^2} - 1\bigr) e^{2\mu_m + \sigma_m^2}, \\
\sigma_{\mathrm{eff}}^2 &= \ln\!\left(1 + \frac{V_{\mathrm{tot}}}{M_1^2}\right), \qquad
L_{\mathrm{V2V}}^{(p95)} \approx \frac{M_1}{\sqrt{1 + V_{\mathrm{tot}}/M_1^2}}\,\exp\!\left(1.6449\,\sigma_{\mathrm{eff}}\right).
\end{aligned} \tag{23-52}$$

Here $\mu_{\mathrm{eff}} = \ln M_1 - \sigma_{\mathrm{eff}}^2/2$ matches the log-location parameter and $z_{0.95} = \Phi^{-1}(0.95) \approx 1.6449$ is the standard normal 95th percentile. This closed form lets architects estimate $p95$ budgets for arbitrary cascaded stacks on a whiteboard and instantly identify which stage's $\sigma_m$ dominates $V_{\mathrm{tot}}$.

<a id="e23-05"></a>

#### E23-05: Theorem Proof & Degenerate Boundary Check (§23.5 · CLI `--exercise E23-05`)

**Question**: A streaming vocoder has mean service time $\mathbb{E}[S] = 20\ \mathrm{ms}$ under Poisson arrivals ($c_a^2 = 1$) at utilization $\rho_{\mathrm{util}} = 0.75$. Suppose the mean stays fixed and enabling CUDA Graphs turns exponential service jitter ($c_s^2 = 1$) into fixed deterministic runtime ($c_s^2 = 0$). What is the new mean queueing wait $W_q$?

The section verifier uses $\rho_{\mathrm{util}}=0.8$ as a separate control. With the same service time it gives 80 and 40 ms. For the paper calculation below, keep $\rho_{\mathrm{util}}=0.75$ throughout.

<details>
<summary>💡 Hint</summary>

Apply the Pollaczek–Khinchine waiting-time formula (Eq. `23-47`) in §23.5 with Poisson arrivals ($c_a^2 = 1$), comparing $c_s^2 = 1$ (M/M/1) against $c_s^2 = 0$ (M/D/1).

</details>

<details>
<summary>🔑 Key Step</summary>

Compute the utilization factor $\frac{\rho_{\mathrm{util}}}{1 - \rho_{\mathrm{util}}} = \frac{0.75}{0.25} = 3$ and evaluate $W_q = 3 \cdot \frac{c_a^2 + c_s^2}{2} \cdot \mathbb{E}[S]$ at $\mathbb{E}[S] = 20\ \mathrm{ms}$.

</details>

<details>
<summary>✅ Final Answer</summary>

Baseline M/M/1 mean queue wait is **$60.0\ \mathrm{ms}$** ($c_s^2 = 1$); the assumed deterministic service ($c_s^2 = 0$, M/D/1) cuts $W_q$ in half to **$30.0\ \mathrm{ms}$**.

</details>

---

<a name="sec-23-6"></a>

## 23.6 Second-Order Taylor Hessian Trace $\operatorname{Tr}(\mathbf{H}_l)$ Quantization Perturbation and KKT Bit Allocation

This section proves the second-order perturbation theory underpinning [Chapter 14](14_streaming-serving-edge.md)'s three-subsystem heterogeneous quantization law, quantifies how heavy-tailed outlier kurtosis collapses 4-bit SQNR, and derives closed-form KKT optimal bit allocation plus $O(N_l)$ Hutchinson trace estimation.

<a name="sec-23-6-1"></a>

### 23.6.1 Second-Order Taylor Hessian-Trace Quantization Perturbation Theorem

Consider a converged omni model with $L$ layers or subsystems, where layer $l$ has parameter vector $\mathbf{w}_l^* \in \mathbb{R}^{N_l}$. Uniform quantization with step $\Delta_l$ injects perturbation $\Delta\mathbf{w}_l = \widehat{\mathbf{w}}_l - \mathbf{w}_l^*$.

Near convergence, first-order gradients nearly vanish ($\nabla_{\mathbf{w}_l}\mathcal{L}(\mathbf{w}^*) \approx \mathbf{0}$). A second-order Taylor expansion under block-diagonal Hessian approximation gives:

$$\Delta\mathcal{L} = \mathcal{L}(\mathbf{w}^* + \Delta\mathbf{w}) - \mathcal{L}(\mathbf{w}^*) \approx \sum_{l=1}^{L} \frac{1}{2}\,\Delta\mathbf{w}_l^\top \mathbf{H}_l\, \Delta\mathbf{w}_l \tag{23-53}$$

where $\mathbf{H}_l = \nabla_{\mathbf{w}_l}^2 \mathcal{L}(\mathbf{w}^*) \succeq \mathbf{0}$ at a local minimum; near saddle points with negative curvature, practitioners substitute the PSD Gauss–Newton or Fisher matrix $\mathbf{G}_l$. Intuitively it measures valley steepness: the vocoder tail sits in a steep canyon where tiny perturbations spike loss, whereas the LLM backbone rests in a wide basin tolerating 4-bit rounding.

Under Bennett's high-resolution independent rounding model (typically requiring $B_l \ge 4$), each error coordinate $e_{l,j} \sim \mathcal{U}[-\Delta_l / 2, +\Delta_l / 2]$ has zero mean and variance $\frac{1}{\Delta_l}\int_{-\Delta_l/2}^{\Delta_l/2} e^2\,\mathrm{d}e = \frac{\Delta_l^2}{12}$, giving covariance $\mathbb{E}[e_{l,j} e_{l,k}] = \frac{\Delta_l^2}{12}\,\delta_{jk}$.

Taking expectations via cyclic trace invariance $\mathbb{E}[\mathbf{e}^\top \mathbf{H} \mathbf{e}] = \operatorname{Tr}(\mathbf{H}\,\mathbb{E}[\mathbf{e}\mathbf{e}^\top])$ yields:

$$\begin{aligned}
\mathbb{E}[\Delta\mathcal{L}_l]
&= \frac{1}{2}\,\operatorname{Tr}\!\left(\mathbf{H}_l\,\mathbb{E}\!\left[\Delta\mathbf{w}_l \Delta\mathbf{w}_l^\top\right]\right)
= \frac{1}{2}\,\operatorname{Tr}\!\left(\mathbf{H}_l \cdot \frac{\Delta_l^2}{12}\,\mathbf{I}_{N_l}\right) \\
&= \frac{\Delta_l^2}{24}\,\operatorname{Tr}(\mathbf{H}_l).
\end{aligned} \tag{23-54}$$

Eq. `(23-54)` isolates the physical driver of heterogeneous quantization: per-layer loss degradation scales proportionally to squared step size $\Delta_l^2$ times Hessian trace $\operatorname{Tr}(\mathbf{H}_l)$. On `verify_gate3.py`'s 12D coupled positive-definite Hessian test ($\Delta = 0.05$, 20,000 rounding draws), Eq. `(23-54)` predicts **`0.017503`** vs. empirical mean **`0.017531`**—a **`0.161%`** relative error.

Materializing an $N_l \times N_l$ Hessian for billion-parameter omni models is impossible. Instead, **Hutchinson's stochastic trace estimator** draws Rademacher probe vectors $\mathbf{v} \in \{-1, +1\}^{N_l}$ satisfying $\mathbb{E}[\mathbf{v}\mathbf{v}^\top] = \mathbf{I}_{N_l}$.

One extra autograd backward pass computes the Hessian–vector product $\mathbf{H}_l\mathbf{v} = \nabla_{\mathbf{w}_l}(\mathbf{v}^\top \nabla_{\mathbf{w}_l}\mathcal{L})$ in $O(N_l)$ time. Rademacher probes strictly beat Gaussian $\mathcal{N}(0,1)$ probes because $\operatorname{Var}(\mathbf{v}^\top\mathbf{H}_l\mathbf{v}) = 2\sum_{j\ne k} H_{l,jk}^2$ has zero variance on diagonal Hessians, eliminating the extra $+2\sum_j H_{l,jj}^2$ Gaussian diagonal variance:

$$\mathbb{E}_{\mathbf{v}}\!\left[\mathbf{v}^\top \mathbf{H}_l \mathbf{v}\right] = \operatorname{Tr}\!\left(\mathbf{H}_l\,\mathbb{E}[\mathbf{v}\mathbf{v}^\top]\right) = \operatorname{Tr}(\mathbf{H}_l) \tag{23-55}$$

Do not conflate two distinct second-order quantization paradigms: **HAWQ-V2** (Dong et al., `arXiv:1911.03852`) uses the forward per-parameter Hessian trace $\operatorname{Tr}(\mathbf{H}_l)/N_l$ from Eq. `(23-55)` to rank **cross-layer** sensitivity for mixed-precision bit allocation (§23.6.3), whereas **GPTQ / Optimal Brain Surgeon** (Frantar et al., `arXiv:2210.17323`) forms the **inverse** empirical layer-input Hessian $\mathbf{H}_F^{-1} = (2\mathbf{X}_l\mathbf{X}_l^\top)^{-1}$ to sequentially compensate remaining **intra-layer** weights via $\delta\mathbf{w} = -\frac{w_q - \mathrm{quant}(w_q)}{[\mathbf{H}_F^{-1}]_{qq}}(\mathbf{H}_F^{-1})_{:,q}$.

<a name="sec-23-6-2"></a>

### 23.6.2 Heavy-Tailed Outlier Kurtosis $\kappa$ and 4-Bit SQNR Collapse

Even at comparable Hessian trace, high-frequency fricative activations in audio encoders and periodic `Snake` activations in neural vocoders break far faster at 4 bits than near-Gaussian LLM weights. The reason is that uniform step size scales with full dynamic span $R_l = 2 x_{\max,l}$:

$$\Delta_l(B_l) = \frac{R_l}{2^{B_l} - 1} \approx R_l\, 2^{-B_l} \quad\Longrightarrow\quad \Delta_l^2 \approx R_l^2 \cdot 4^{-B_l} \tag{23-56}$$

At fixed unit variance $\sigma^2 = 1$, larger kurtosis $\kappa = \mathbb{E}[x^4]/\sigma^4 \gg 3$ (standard Gaussian baseline $3$) sends a handful of outlier channels far out on the tail, stretching $x_{\max}$ and forcing 99% of ordinary values into a few coarse quantization bins.

To ensure strictly finite moments of all orders and closed-form analytical kurtosis, `verify_gate3.py` models heavy-tailed outlier activations via a unit-variance two-component Gaussian scale mixture $(1-p)\mathcal{N}(0,1) + p\mathcal{N}(0,s^2)$ ($p=0.02, s=7.0$, $N=50{,}000$, seed `2026`), with exact analytical kurtosis $\kappa = 3\frac{(1-p) + p s^4}{((1-p) + p s^2)^2} = \mathbf{38.27}$.

Use the two’s-complement grid $[-2^{B-1},2^{B-1}-1]$ with step $\Delta=2x_{\max}/(2^B-1)$, retaining zero and all $2^B$ levels. For two groups of $50{,}000$ samples at seed `2026`, Gaussian and heavy-tailed 4-bit SQNR are `16.13 dB` and `4.90 dB`.

In this sample the heavy-tailed group has lower SQNR throughout `2–8 bits`. The gap decreases from `11.82134 dB` at 5 bits to `11.80193 dB` at 6 bits, ruling out monotone growth. For comparable signal powers and high-resolution error power near $\Delta^2/12$, the peak ratio predicts a gap near $20\log_{10}(x_{\max,\mathrm{heavy}}/x_{\max,\mathrm{gauss}})\approx11.8\ \mathrm{dB}$.

<a name="sec-23-6-3"></a>

### 23.6.3 Closed-Form KKT Optimal Cross-Subsystem Bit Allocation Theorem

Substituting Eq. `(23-56)` into Eq. `(23-54)`, define total subsystem sensitivity $c_l = \frac{1}{24}\operatorname{Tr}(\mathbf{H}_l) R_l^2 > 0$ and per-parameter sensitivity $\rho_l = c_l / N_l > 0$. Under average bit budget $\bar{B}$ across $N_{\mathrm{tot}} = \sum_{l=1}^L N_l$ parameters, solve the strictly convex problem:

$$\min_{\{B_l\}} \sum_{l=1}^{L} c_l\, 4^{-B_l} \qquad \text{s.t.}\quad \sum_{l=1}^{L} N_l B_l \le N_{\mathrm{tot}}\,\bar{B} \tag{23-57}$$

Form Lagrangian $\mathscr{L}(\mathbf{B}, \nu) = \sum_{l=1}^L c_l 4^{-B_l} + \nu(\sum_{l=1}^L N_l B_l - N_{\mathrm{tot}}\bar{B})$ with multiplier $\nu > 0$, set partial derivatives to zero, and take $\log_2$ using $4^{-B_l^*} = 2^{-2 B_l^*}$:

$$\begin{aligned}
\frac{\partial \mathscr{L}}{\partial B_l} &= -c_l (\ln 4)\, 4^{-B_l} + \nu N_l = 0 \\
\Longrightarrow\quad 2^{-2 B_l^*} = 4^{-B_l^*} &= \frac{\nu}{(\ln 4)\,\rho_l} \\
\Longrightarrow\quad B_l^* &= \frac{1}{2}\log_2 \rho_l - \frac{1}{2}\log_2\!\left(\frac{\nu}{\ln 4}\right).
\end{aligned} \tag{23-58}$$

Stationarity forces $\nu = (\ln 4)\rho_l 4^{-B_l^*} > 0$, so complementary slackness enforces tight equality $\sum_{l=1}^L N_l B_l^* = N_{\mathrm{tot}}\bar{B}$. Because the objective has strictly positive diagonal Hessian $c_l(\ln 4)^2 4^{-B_l} > 0$ and the linear constraint satisfies Slater's condition, KKT is both necessary and sufficient for the unique global minimum. Substituting Eq. `(23-58)` into $\sum_{l=1}^L \frac{N_l}{N_{\mathrm{tot}}} B_l^* = \bar{B}$ gives $-\frac{1}{2}\log_2(\nu/\ln 4) = \bar{B} - \frac{1}{2}\sum_{m=1}^L \frac{N_m}{N_{\mathrm{tot}}}\log_2 \rho_m$, yielding the **closed-form KKT optimal heterogeneous bit-allocation theorem**:

$$B_l^* = \bar{B} + \frac{1}{2}\log_2\!\left(\frac{\rho_l}{\prod_{m=1}^{L} \rho_m^{N_m / N_{\mathrm{tot}}}}\right) \tag{23-59}$$

**Memorable KKT thumb-rule ("16× higher sensitivity ⇒ +2 bits")**: Subtracting Eq. `(23-59)` between any two subsystems cancels the budget constant and geometric mean, leaving $B_a^* - B_b^* = \frac{1}{2}\log_2(\rho_a / \rho_b)$. Every **`16×` sensitivity jump buys `+2 bits`** ($\frac{1}{2}\log_2 16 = 2$), and a `4096×` jump buys `+6 bits`—matching `5.8856 → 7.8856 → 11.8856` in the table below to four decimals.

**Continuous solution and discrete budget.** Equations `(23-57)`–`(23-59)` solve a continuous relaxation. Equal sensitivities per parameter make the log term vanish and give uniform allocation. With box constraints, fix the active bounds and recompute the remaining budget. Rounding individually to hardware tiers can overspend.

The backbone, encoder and vocoder tail have $[7000,300,40]$ million parameters with per-parameter sensitivities $[1,16,4096]$. An average limit of 6 bits gives $7340\times6=44040$ million bits. Check $\sum_l N_lB_l$ first and compare proxy loss $\sum_l c_l4^{-B_l}$ only among feasible choices.

| Allocation | Bits (backbone, encoder, vocoder tail) | Million bits | Proxy loss | Budget check |
|---|---|---:|---:|---|
| Uniform | `[6, 6, 6]` | 44040 | 42.8809 | Feasible |
| Continuous optimum | `[5.8856, 7.8856, 11.8856]` | 44040 | 2.1001 | Continuously feasible |
| Rounded | `[6, 8, 12]` | 44880 | 1.7920 | Over by 840 |
| Discrete example | `[6, 8, 16]` | 45040 | 1.7823 | Over by 1000 |

The continuous row uses unrounded values for storage and loss. The `20.42×` ratio compares uniform and continuously optimal proxy losses. Exclude both over-budget candidates. The continuous calculation alone cannot predict actual device memory or listening quality.

![Figure 87: Per-subsystem Hessian sensitivity with KKT optimal bit allocation and heavy-tailed activation SQNR cliff across bit-widths](../figures_en/fig87_appc_hessian_quant_sensitivity.png)

**How to Read Figure 87 in Three Steps**:

1. **Compare gray uniform `6.0b` bars against KKT bars in Panel `(a)`**: Under the same `6.0-bit` average budget, uniform quantization treats every module alike; KKT shaves just `0.11b` off the 95%-share LLM backbone (teal **`5.89b`**) to lift the audio encoder to **`7.89b`** and protect the tiny 0.54%-share vocoder tail at **`11.89b`** (rust-red bar).
2. **Follow the dashed blue sensitivity diamonds on the right log axis of Panel `(a)`**: Per-parameter Hessian sensitivity $\rho_l$ climbs `1× → 16× → 4096×`, earning `+2.0 bits` for every `16×` jump, while the red callout shows total second-order quantization loss dropping **`20.4×`**.
3. **Read the 4-bit values in panel (b).** The solid teal Gaussian curve has kurtosis near `2.98`. The dashed rust heavy-tailed curve has kurtosis near `34.14`. The difference between `16.13 dB` and `4.90 dB` is `11.23 dB`.

> **Section Failure Boundary**: Eqs. `(23-53)` and `(23-59)` assume a local quadratic basin and cross-layer error independence. At ultra-low precision ($B_l \le 2\ \mathrm{bit}$), weights exit the local basin and static diagonal Hessian traces underpredict degradation; pair with Quantization-Aware Training (QAT) and blind paralinguistic probes.

<a name="sec-23-6-4"></a>

### 23.6.4 Equivalent Outlier-Channel Smoothing (SmoothQuant) and Group Dynamic-Range Compression

In §23.6.2, heavy-tailed activations ($\kappa=34.14$) make a shared quantization range inefficient. For each channel with positive activation and weight peaks, divide the activation by $s_j>0$ and multiply the weight by $s_j$. In exact arithmetic the factors cancel. Floating-point rounding can still affect the output. Collect the factors in $\mathbf{S}=\operatorname{diag}(s_1,\dots,s_{d_{\mathrm{in}}})$.

$$\mathbf{Y} = \mathbf{X}\mathbf{W}^\top = \bigl(\mathbf{X}\mathbf{S}^{-1}\bigr)\bigl(\mathbf{S}\mathbf{W}^\top\bigr) = \widehat{\mathbf{X}}\widehat{\mathbf{W}}^\top, \qquad s_j = \frac{\max_t \lvert X_{t,j}\rvert^{\alpha_{\mathrm{sq}}}}{\max_o \lvert W_{o,j}\rvert^{1 - \alpha_{\mathrm{sq}}}} \tag{23-60}$$

**Balancing two peaks.** Let $M_X=\max_t\lvert X_{t,j}\rvert>0$ and $M_W=\max_o\lvert W_{o,j}\rvert>0$. For $M_X=64$ and $M_W=1$, choosing $s_j=8$ gives $64/8=8$ and $8\times1=8$. For any $s_j>0$, the rescaled peaks $\widehat{M}_X=M_X/s_j$ and $\widehat{M}_W=s_jM_W$ have product $M_X M_W$. The larger peak is at least their arithmetic mean, which is at least their geometric mean. Thus

$$\widehat{M}_X + \widehat{M}_W = \frac{M_X}{s_j} + s_j M_W \ge 2\sqrt{M_X M_W}, \qquad \max\!\bigl(\widehat{M}_X, \widehat{M}_W\bigr) \ge \sqrt{M_X M_W}.$$

Both bounds hold with equality if and only if $M_X/s_j=s_jM_W$. Multiply by $s_j$, divide by $M_W$, and take the positive square root to get $s_j^*=\sqrt{M_X/M_W}$. This is Eq. (23-60) with $\alpha_{\mathrm{sq}}=0.5$. It minimizes the sum of the two peaks and their maximum, with equal weight on both sides.

If exactly one peak is zero, a positive finite scale cannot equalize the two peaks. If both vanish, every positive scale works. In either case one can skip rescaling by setting $s_j=1$. With groups of $G_{\mathrm{grp}}=64$ or $128$ channels, another channel can set the group range $R_l$. Measure the resulting task error for `W4A8` or dynamic `INT8` separately.

<a id="e23-06"></a>

#### E23-06: Theorem Proof & Degenerate Boundary Check (§23.6 · CLI `--exercise E23-06`)

**Question**: (1) If an audio encoder layer is `256×` more sensitive per parameter than the LLM backbone, how many extra bits does KKT assign it? (2) If channel peaks are $M_X = 64$ and $M_W = 1$, what rescaled peaks result from optimal SmoothQuant $s_j^*$?

<details>
<summary>💡 Hint</summary>

For (1), apply the §23.6 Hessian-trace KKT bit-allocation rule $\Delta B^* = \frac{1}{2}\log_2(\rho_a / \rho_b)$; for (2), equate scaled peaks $M_X / s_j^* = M_W s_j^*$.

</details>

<details>
<summary>🔑 Key Step</summary>

Set up both relations: (1) plug $\rho_a / \rho_b = 256 = 2^8$ into $\frac{1}{2}\log_2(2^8)$; (2) solve $s_j^* = \sqrt{M_X / M_W} = \sqrt{64 / 1}$.

</details>

<details>
<summary>✅ Final Answer</summary>

- **(1) Optimal bitwidth premium**: $\Delta B^* = \mathbf{+4\ \mathrm{bit}}$.
- **(2) SmoothQuant equalized peaks**: $s_j^* = \mathbf{8}$, yielding $\widehat{M}_X = \widehat{M}_W = \mathbf{8}$.

</details>

---

<a name="sec-23-7"></a>

## 23.7 Gate 3 Mathematical Unification and Zero-GPU Verification Summary

Looking back from Chapter 0 to Appendix C, dozens of equations spanning acoustic signal processing, neural codecs, omni backbones, core audio-visual tasks, full-duplex agents, RL alignment, and streaming deployment converge onto three unifying mathematical pillars.

First is energy and phase conservation in time–frequency and spherical-harmonic spaces (Gates 1A/1B + §23.4). Second is discrete quantization, mutual-information bounds, and continuous/discrete probability transport under information bottlenecks (Gates 2a/2b + §23.2 + §23.3). Third is online policy-gradient variance control, continuous-time stochastic processes, and second-order curvature allocation (§23.1 + §23.5 + §23.6).

![Figure 142: Unified theoretical mapping between the six Gate 3 advanced math branches and the core engineering and frontier chapters](../figures_en/fig142_concept_gate3_math_unification.png)

**How to Read Figure 142 in Three Steps (3-Layer Dependency Network)**:

1. **Start from the four foundational gates along the bottom (the engine)**: `Gate 1A / 1B / 2a / 2b` (Gates 1A/1B in Ch 0 and Gates 2a/2b in Ch 3–6) provide sampling/STFT, Transformer/RoPE, VQ/CTC, and flow-matching foundations, feeding upward via color-coded many-to-many arrows into the middle toolbox.
2. **Scan the six Gate 3 toolkits across the middle (`§23.1`–`§23.6`, the dashboard)**: Note two strict notation anchors—`§23.1` follows Appendix A `N5` by keeping $k_3(\rho_{\mathrm{ref}})$, GSPO sequence ratio $s_j = (\prod_t \rho_t)^{1/L}$, and reward $r$ strictly distinct, while `§23.2` labels the absorbing generator **anti-idempotent** $\mathbf{Q}_{\mathrm{abs}}^2 = -\mathbf{Q}_{\mathrm{abs}}$ (non-idempotent; $-\mathbf{Q}_{\mathrm{abs}}$ is the idempotent operator).
3. **Trace the upward arrows to the six top chapter groups**: Solid arrows map primary home chapters (`§23.1 → Ch 12–13`, `§23.5 → Ch 9 & 10`, and `§23.6 → Ch 14` with `+Ch 16` noted inside the Ch 14 box), while the dashed secondary bridge `§23.5 → Ch 14` highlights cross-domain reuse of queueing tail latency in streaming serving.

Run the command below from the repository root to re-verify all six modules in 0.08 seconds:

```bash
.venv/bin/python -m codes.chapters.appendix_c.verify_gate3 --lang en
```

The table below records the deterministic numerical verification fingerprints produced by `verify_gate3.py` across all six Gate 3 sections:

| Proof Module & Anchor | Core Theorems & Verified Objects | Key Machine Verification Fingerprints (`verify_gate3.py`) | Calling Chapters |
|---|---|---|---|
| **§23.1 · [`E23-01`](#e23-01)** | REINFORCE baseline, PPO, DPO/SimPO, $k_3$ KL, GRPO/GSPO & DiffRO | DPO cancel err `<= 2.22e-16`; $k_3$ var cut `62.5×`; GSPO linear var cut `249.5×`; DiffRO grad err `< 5e-11` | Ch 12–13 (and Ch 4/5/7/11) |
| **§23.2 · [`E23-02`](#e23-02)** | Absorbing CTMC anti-idempotence, continuous ELBO & VRPO antithetics | Anti-idempotence `0.0`; matrix exp err `<= 2.22e-16`; ELBO err `0.0012`; VRPO var cut `12,475×` | Ch 17 (DIFFA-2 / Omni-Diffusion) |
| **§23.3 · [`E23-03`](#e23-03)** | InfoNCE MI lower bound & PSD-safe Bures–Wasserstein FAD | Truth `1.2819 nats` ($K=4/16/64 \to 0.76/1.12/1.25$); diag FAD err `0.0`; rank-def FAD `17.7858` | Ch 7, Ch 8, Ch 15 |
| **§23.4 · [`E23-04`](#e23-04)** | FOA AmbiX active intensity, diffuseness & $\mathrm{SO}(3)$ Wigner-D | DOA err `3.55e-15°`; free/diffuse $\psi = 0.0 / 1.0$; equivariance `<= 4.5e-16`; mono downmix `0.0` | Ch 18 (Mic-Array companion bridge) |
| **§23.5 · [`E23-05`](#e23-05)** | G/G/1 Kingman tail latency & four-state turn-taking CTMC | M/M/1 `80 ms` vs. M/D/1 `40 ms`; $\rho:0.5\to 0.95$ jumps `19×`; CTMC invariants `< 2.5e-15` | Ch 9, Ch 10 |
| **§23.6 · [`E23-06`](#e23-06)** | Second-order Hessian trace, HAWQ-V2/GPTQ, kurtosis & KKT bits | Hessian trace rel err `0.161%`; full-$2^B$ heavy-tail ($\kappa=34.14$) 4-bit drop `>11 dB` (positive across 2–8b); KKT `[5.89, 7.89, 11.89]` cuts loss `20.42×` | Ch 14 (hetero quant & `T-Mimi`) |

Before turning any Gate 3 theorem into production code or a new research objective, audit the **assumptions and zero-cost degenerate unit tests** below. Any implementation that fails to recover its closed-form degenerate limit almost certainly hides a sign error, missing gradient term, or broken normalizer.

| Gate 3 Module | Core Mathematical Assumptions | Mandatory Degenerate-Limit Unit Checks | Engineering Safeguard When Violated |
|---|---|---|---|
| **§23.1 RL & DiffRO** | Absolute continuity, active KL anchor, bounded scorer domain shift | On-policy $\rho_t \equiv 1$ recovers PG; $L=1$ GSPO matches GRPO; $\rho_{\mathrm{ref}} \equiv 1 \Rightarrow k_3 = 0$ | Filter prompt difficulty; tighten $\varepsilon_{\mathrm{GSPO}}$ & KL weight; run blind vocoder checks |
| **§23.2 Discrete Diffusion & VRPO** | Independent forward corruption; fine reverse steps bounding total correlation | Linear $\tau_{\mathrm{mask}}\cdot(1/\tau_{\mathrm{mask}})=1$ cancellation; $\lvert\mathcal{U}\rvert=1$ gives $\mathcal{I} = 0$ | Switch to streaming block diffusion; enforce shared-time antithetic VRPO pairing |
| **§23.3 InfoNCE and FAD** | Independent negatives from the marginal, Gaussian fit for FAD | Independent data with constant scores give loss $\ln K$. Population self-FAD is zero | Check negative sampling and test $1/n$ extrapolation across repeated samples |
| **§23.4 FOA & $\mathrm{SO}(3)$** | Far-field in-phase plane wave; calibrated inter-channel gain & phase | Free-field $\psi = 0$, 6-wave diffuse $\psi = 1$; exact $\lVert\vec{I}_a\rVert_2$ rotation invariance | Weight by diffuseness or upgrade to HOA; use joint phase-preserving spatial codecs |
| **§23.5 Kingman & CTMC** | Stationary independent arrivals/service; finite irreducible Markov chain | $c_a=c_s=1$ gives M/M/1; $c_s=0$ gives M/D/1; $\mathbf{P}(t)\mathbf{1}=\mathbf{1}$ for all $t$ | Provision headroom $\rho_{\mathrm{util}} < 0.75$; use neural time-varying pause hazards |
| **§23.6 Hessian & KKT** | Valid local quadratic basin; independent cross-layer rounding noise | Equal $\rho_l$ yields uniform $B_l^* \equiv \bar{B}$; exact $\mathbb{E}[\mathbf{v}\mathbf{v}^\top] = \mathbf{I}$ | Apply QAT at ultra-low bits; add SmoothQuant + small groups; keep vocoder tail FP16/FP32 |

With these three reference appendices, our journey from waveform sampling and decibels through acoustic front-ends, neural codecs, omni backbones, core audio-visual tasks, full-duplex agents, large-scale data engineering and multimodal pre-training (Chapter 11), audio RL, streaming deployment, evaluation red lines, and five frontier domains reaches complete closure across global notation, full-stack triage, and advanced mathematics.

Open checkpoints, serving engines, and commercial APIs will keep evolving rapidly over the coming years, yet the physical conservation laws, information bottlenecks, and real-time engineering discipline governing speech and omni intelligence endure. May every zero-GPU verification kernel and falsifiable failure boundary in this monograph serve as a dependable compass for your long-term exploration of speech, audio, and omni-modal intelligence.
