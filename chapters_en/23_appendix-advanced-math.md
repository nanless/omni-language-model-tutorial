# Appendix C: Gate 3 Advanced Math Toolbox (On-Demand)

🌐 [简体中文](../chapters/23_appendix-advanced-math.md) ｜ **English**

> **Companion Handbooks & Browser Labs**: Consult [HB-03](../codes/chapters/ch00/research_en/03_training_sft_and_rl_recipes.md) for distributed `verl-omni` and `ms-swift` GRPO/GSPO recipes and [HB-05](../codes/chapters/ch00/research_en/05_exercises_audio_and_labs.md) for the `appendix_c` zero-GPU verification suite. Use [Lab 3](../assets/readme/lab/lab03_flow_matching_ode.html?lang=en) for flow-matching ODE trajectory bounds, [Lab 5](../assets/readme/lab/lab05_grpo_diffro_alignment.html?lang=en) for GRPO zero-variance collapse and DiffRO, and [Lab 6](../assets/readme/lab/lab06_quantization_vram_spatial.html?lang=en) for Hessian mixed-precision quantization and the 3D FOA active intensity compass.

Chapter 0 (Gates 1A and 1B) builds sampling, time–frequency transforms, attention, and position encoding, while Chapters 3–6 (Gates 2a and 2b) cover neural quantization, CTC alignment, and optimal-transport flow matching. Moving into post-training alignment, absorbing-mask discrete diffusion, distributional audio evaluation, 3D Ambisonics, full-duplex queueing dynamics, and heterogeneous mixed-precision quantization requires deeper probability and matrix theorems. This appendix collects our on-demand Gate 3 toolbox: the main body highlights physical intuition, assumptions, headline equations, and engineering red lines, while complete zero-skip derivations, intermediate steps, and boundary counterexamples reside in adjacent expandable proof cards. Whenever main-body equation numbers jump, expand the proof card immediately below to follow every step in order; PDF builds expand every card automatically.

When running the [proof verification script](../codes/chapters/appendix_c/verify_gate3.py), select the first section with `--exercise E23-01` or `--exercise 23.1` (legacy aliases `22.1` and `P22-01` map to the same module).

> **Gate 3 On-Demand Index**: §23.1 serves [Chapter 12](12_multimodal-sft-and-preference.md) and [Chapter 13](13_audio-reinforcement-learning.md) on preference alignment and audio RL; §23.2 serves [Chapter 17](17_continuous-and-diffusion-audio-lm.md) on absorbing discrete diffusion and VRPO; §23.3 serves [Chapter 7](07_audio-understanding-reasoning.md), [Chapter 8](08_music-sfx-av-generation.md), and [Chapter 15](15_evaluation-benchmarks-selection.md) on InfoNCE mutual information and PSD-safe FAD; §23.4 serves [Chapter 18](18_spatial-array-enhancement-bridge.md) on First-Order Ambisonics and $\mathrm{SO}(3)$ rotations; §23.5 serves [Chapter 9](09_full-duplex-dialogue.md) and [Chapter 10](10_voice-agent-engineering.md) on queueing tail latency and CTMC turn models; §23.6 serves [Chapter 14](14_streaming-serving-edge.md) on second-order Hessian quantization sensitivity and optimal bit allocation. All equations follow [Appendix A](21_appendix-symbols-math.md) global notation rules `N1`–`N8`.

### Chapter Highlights Quick Index (Highlights → Equations / Figures / Experiments)

| Chapter Highlight | Equations | Figures | Experiments / Exercises |
|---|---|---|---|
| PPO Asymmetric Clipping, DPO Partition Cancellation, $k_3$ KL, GSPO & DiffRO ([§23.1](#sec-23-1)) | Eq. (23-1)–Eq. (23-14) | Fig. 85 | [`E23-01`](#e23-01) |
| Absorbing-Mask Continuous-Time Discrete Diffusion ELBO & VRPO Variance Bound ([§23.2](#sec-23-2)) | Eq. (23-15)–Eq. (23-23) | Fig. 23-SVG1 | [`E23-02`](#e23-02) |
| InfoNCE Mutual-Information Log Ceiling & PSD-Safe Bures–Wasserstein FAD ([§23.3](#sec-23-3)) | Eq. (23-24)–Eq. (23-34) | Fig. 23-SVG2 | [`E23-03`](#e23-03) |
| First-Order Ambisonics (FOA) Active Intensity, Diffuseness & $\mathrm{SO}(3)$ Equivariance ([§23.4](#sec-23-4)) | Eq. (23-35)–Eq. (23-44) | Fig. 23-SVG3 | [`E23-04`](#e23-04) |
| Kingman/P-K Queueing Tail, CTMC Turn Generator & Hessian KKT Discrete Allocation ([§23.5](#sec-23-5), [§23.6](#sec-23-6), [§23.7](#sec-23-7)) | Eq. (23-45)–Eq. (23-60) | Fig. 86, Fig. 87, Fig. 142 | [`E23-05`](#e23-05), [`E23-06`](#e23-06) |

---

<a name="sec-23-1"></a>

## 23.1 Audio Reinforcement Learning, Preference Alignment & Straight-Through Gumbel-Softmax

This section provides rigorous proofs for the post-training interfaces in [Chapter 12](12_multimodal-sft-and-preference.md), [Chapter 13](13_audio-reinforcement-learning.md), and Chapters 4, 5, 7, and 9: optimal policy-gradient baselines, PPO clipped gradients, DPO/SimPO partition cancellation, the $k_3$ KL estimator, GSPO sequence-ratio variance compression, and DiffRO straight-through Jacobians.

<a id="sec-23-1-4"></a>

<a name="sec-23-1-1"></a>

### 23.1.1 Intuition Anchors & Core Theorems for Policy Gradients, PPO, and DPO

Speech post-training faces a core obstacle: sampling discrete audio tokens is non-differentiable, while naturalness, verifiable acoustic answers, and interruption timing yield only a scalar reward $r(x,y)$ after the full utterance completes. Policy-gradient methods replace differentiation through discrete samples with reward-weighted differentiation of log-likelihoods, controlling variance via baselines, clipping, and sequence geometric means. Offline preference methods cancel intractable partition functions through variational Gibbs optima, whereas DiffRO relaxes discrete tokens via Gumbel-Softmax to backpropagate multi-task reward gradients into logits.

Two quick hand-verifiable numerical anchors ground the algebra:

- **Two-action optimal baseline zeroing variance**: For policy $\boldsymbol{\pi}=[0.8,0.2]^\top$ and rewards $\mathbf{r}=[2,1]^\top$ (softmax logit score $\mathbf{e}_y-\boldsymbol{\pi}$), the rare action's squared score norm `1.28` is `16×` larger than the common action's `0.08`, with true gradient $[0.16,-0.16]^\top$. Zero baseline gives trace variance **`0.4608`**, mean baseline $b_{\mathrm{mean}}=1.8$ cuts it `4×` to **`0.1152`**, and score-norm-weighted $b^*=\mathbf{1.2}$ makes both realizations equal the true gradient exactly, driving variance to **`0.0`**.
- **Four-action script anchor & DPO cancellation**: On logits $\mathbf{z}=[0.6,-0.2,0.1,-0.5]^\top$ and rewards $\mathbf{r}=[1.2,0.2,0.8,-0.3]^\top$, trace variance falls from **`0.350569`** (no baseline) through **`0.162314`** (mean baseline) to **`0.144164`** (optimal baseline, expectation bias `8.33e-17`). Under inverse temperature $\beta_{\mathrm{DPO}}=0.25$ and Gibbs optimum $\pi^*$, the implicit reward gap on pair $(0,3)$ matches the true gap $1.5$ to **`2.22e-16`**.

For a differentiable parameterized policy $\pi_\theta(y\mid x)>0$ with finite, non-degenerate score second moment, the unique constant baseline minimizing REINFORCE trace variance weights rewards by squared score norm:

$$b^*(x) = \frac{\mathbb{E}_{y\sim\pi_\theta}\!\left[r(x,y)\,\|\nabla_\theta \ln\pi_\theta(y\mid x)\|_2^2\right]}{\mathbb{E}_{y\sim\pi_\theta}\!\left[\|\nabla_\theta \ln\pi_\theta(y\mid x)\|_2^2\right]} \tag{23-3}$$

> **Symbol Key**: $b^*(x)$ is the optimal constant baseline depending only on prompt $x$; $r(x,y)$ is trajectory reward; $\nabla_\theta \ln\pi_\theta(y\mid x)$ is the trajectory score vector (rare actions carry larger norms and higher weight); when score norm and reward are nearly independent, $b^*(x)$ reduces to the mean baseline $V(x)$.

In off-policy multi-step updates, PPO uses a pessimistic lower bound to build an asymmetric trust region. Taking the interior derivative at kinks, the clipped gradient locks to zero only when pushing a good action too high or a bad action too low, keeping full corrective gradients on opposite deviations:

$$\nabla_\theta L_t^{\mathrm{CLIP}}(\theta) = \begin{cases}
\mathbf{0}, & \hat{A}_t > 0 \ \text{and}\ \rho_t(\theta) > 1 + \varepsilon_{\mathrm{clip}}, \\
\mathbf{0}, & \hat{A}_t < 0 \ \text{and}\ \rho_t(\theta) < 1 - \varepsilon_{\mathrm{clip}}, \\
\rho_t(\theta)\,\hat{A}_t\,\nabla_\theta \ln\pi_\theta(y_t\mid x, y_{<t}), & \text{otherwise}.
\end{cases} \tag{23-5}$$

> **Symbol Key**: $\rho_t(\theta)=\pi_\theta(y_t\mid x,y_{<t})/\pi_{\mathrm{old}}(y_t\mid x,y_{<t})$ is step-$t$ importance ratio; $\hat{A}_t$ is estimated advantage; $\varepsilon_{\mathrm{clip}}\in(0,1)$ is clipping radius; on the first on-policy step ($\rho_t=1$), it reduces exactly to standard policy gradient.

Under Bradley–Terry preferences and a realizable Gibbs optimum, DPO cancels the prompt-only partition function $\ln Z(x)$ analytically, yielding an adaptive gradient weighted by $\sigma(-m_\theta)$:

$$\nabla_\theta \mathcal{L}_{\mathrm{DPO}}(\theta) = -\beta_{\mathrm{DPO}}\,\sigma(-m_\theta)\!\left[\nabla_\theta \ln\pi_\theta(y_w\mid x) - \nabla_\theta \ln\pi_\theta(y_l\mid x)\right] \tag{23-9}$$

> **Symbol Key**: $\beta_{\mathrm{DPO}}>0$ is KL inverse temperature; $m_\theta=\beta_{\mathrm{DPO}}\bigl(\ln\frac{\pi_\theta(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)}-\ln\frac{\pi_\theta(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}\bigr)$ is implicit preference margin; $\sigma(-m_\theta)\in(0,1)$ approaches $1$ on misranked pairs and $0$ on confident pairs; $y_w,y_l$ are chosen and rejected trajectories.

<details data-pdf-mode="open-compact"><summary>Proof Card: REINFORCE Optimal Baseline, PPO Clipping Truth Table, and DPO/SimPO Partition Cancellation (Eq. 23-1 to 23-10)</summary>

**(1) REINFORCE score function and zero-bias baseline (Eq. `23-1`–`23-2`)**: Assuming $\pi_\theta(y\mid x)>0$ is differentiable in $\theta$ on a finite support (or under dominated convergence), apply $\nabla_\theta\pi_\theta=\pi_\theta\nabla_\theta\ln\pi_\theta$:

$$\begin{aligned}
\nabla_\theta J(\theta)
&= \nabla_\theta \sum_{y} \pi_\theta(y\mid x)\, r(x,y)
= \sum_{y} r(x,y)\,\nabla_\theta \pi_\theta(y\mid x) \\
&= \sum_{y} \pi_\theta(y\mid x)\, r(x,y)\,\nabla_\theta \ln\pi_\theta(y\mid x)
= \mathbb{E}_{y\sim\pi_\theta}\!\left[r(x,y)\,\nabla_\theta \ln\pi_\theta(y\mid x)\right].
\end{aligned} \tag{23-1}$$

For any baseline $b(x)$ independent of sampled output $y$, verify zero expectation bias:

$$\mathbb{E}_{y\sim\pi_\theta}\!\left[b(x)\,\nabla_\theta \ln\pi_\theta(y\mid x)\right] = b(x)\sum_{y} \nabla_\theta \pi_\theta(y\mid x) = b(x)\,\nabla_\theta \!\left(\sum_{y}\pi_\theta(y\mid x)\right) = b(x)\,\nabla_\theta(1) = \mathbf{0} \tag{23-2}$$

Let $\mathbf{s}_\theta(y)=\nabla_\theta\ln\pi_\theta(y\mid x)$ and $\hat{\mathbf{g}}_b=(r-b)\mathbf{s}_\theta$, so $\operatorname{Tr}(\operatorname{Cov}(\hat{\mathbf{g}}_b))=\mathbb{E}[\|\hat{\mathbf{g}}_b\|_2^2]-\|\nabla_\theta J\|_2^2$. Under $0<\mathbb{E}[\|\mathbf{s}_\theta\|_2^2]<\infty$, setting the derivative in $b$ to zero gives $-2\mathbb{E}[(r-b)\|\mathbf{s}_\theta\|_2^2]=0$ with positive second derivative $2\mathbb{E}[\|\mathbf{s}_\theta\|_2^2]>0$, proving Eq. `(23-3)`.

**(2) PPO pessimistic surrogate and 2×3 sign truth table (Eq. `23-4`)**: Define the clipped objective:

$$L^{\mathrm{CLIP}}(\theta) = \mathbb{E}_{t}\!\left[\min\!\Big(\rho_t(\theta)\,\hat{A}_t,\; \operatorname{clip}\!\bigl(\rho_t(\theta),\, 1-\varepsilon_{\mathrm{clip}},\, 1+\varepsilon_{\mathrm{clip}}\bigr)\hat{A}_t\Big)\right] \tag{23-4}$$

Using $\nabla_\theta \rho_t(\theta) = \rho_t(\theta)\nabla_\theta \ln\pi_\theta(y_t\mid x, y_{<t})$, inspecting each quadrant of $\min$ yields Eq. `(23-5)`:

| Advantage Sign | Left $\rho_t < 1 - \varepsilon_{\mathrm{clip}}$ | Inside $1 - \varepsilon_{\mathrm{clip}} \le \rho_t \le 1 + \varepsilon_{\mathrm{clip}}$ | Right $\rho_t > 1 + \varepsilon_{\mathrm{clip}}$ |
|---|---|---|---|
| **Positive $\hat{A}_t > 0$ (good action)** | $\rho_t\hat{A}_t$ smaller $\Rightarrow$ active gradient (corrective pull) | Equal $\Rightarrow$ active gradient | $(1+\varepsilon_{\mathrm{clip}})\hat{A}_t$ caps $\Rightarrow$ locked to $\mathbf{0}$ |
| **Negative $\hat{A}_t < 0$ (bad action)** | $(1-\varepsilon_{\mathrm{clip}})\hat{A}_t$ caps $\Rightarrow$ locked to $\mathbf{0}$ | Equal $\Rightarrow$ active gradient | $\rho_t\hat{A}_t$ more negative $\Rightarrow$ active gradient (push back) |

**(3) KL-regularized Gibbs optimum, DPO cancellation, and SimPO length normalization (Eq. `23-6`–`23-10`)**: Solve the variational problem:

$$\max_{\pi} \; \mathbb{E}_{y\sim\pi(\cdot\mid x)}[r(x,y)] - \beta_{\mathrm{DPO}}\, D_{\mathrm{KL}}\!\left(\pi(\cdot\mid x)\,\|\,\pi_{\mathrm{ref}}(\cdot\mid x)\right) \tag{23-6}$$

For $\pi\ll\pi_{\mathrm{ref}}$ and $Z(x)=\sum_y\pi_{\mathrm{ref}}(y\mid x)\exp(r(x,y)/\beta_{\mathrm{DPO}})<\infty$, define $\pi^*(y\mid x)=\pi_{\mathrm{ref}}(y\mid x)\exp(r(x,y)/\beta_{\mathrm{DPO}})/Z(x)$ and rescale by $-1/\beta_{\mathrm{DPO}}$:

$$\begin{aligned}
\mathbb{E}_{y\sim\pi}\!\left[\ln\frac{\pi(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)} - \frac{r(x,y)}{\beta_{\mathrm{DPO}}}\right]
&= \mathbb{E}_{y\sim\pi}\!\left[\ln\frac{\pi(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)\exp(r(x,y)/\beta_{\mathrm{DPO}}) / Z(x)} - \ln Z(x)\right] \\
&= D_{\mathrm{KL}}\!\left(\pi(\cdot\mid x)\,\|\,\pi^*(\cdot\mid x)\right) - \ln Z(x).
\end{aligned} \tag{23-7}$$

By $\ln u\le u-1$, Gibbs's inequality $D_{\mathrm{KL}}(\pi\|\pi^*)\ge 0$ attains its unique minimum at $\pi\equiv\pi^*$. Taking logarithms yields the implicit reward:

$$r(x,y) = \beta_{\mathrm{DPO}}\ln\frac{\pi^*(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)} + \beta_{\mathrm{DPO}}\ln Z(x) \tag{23-8}$$

Substituting into $P(y_w\succ y_l\mid x)=\sigma(r(x,y_w)-r(x,y_l))$ cancels $\beta_{\mathrm{DPO}}\ln Z(x)$, and $\frac{\mathrm{d}}{\mathrm{d}m}\ln(1+e^{-m})=-\sigma(-m)$ with frozen $\pi_{\mathrm{ref}}$ yields Eq. `(23-9)`. Replacing implicit reward with reference-free length-normalized $r_{\mathrm{SimPO}}(x,y)=\frac{\beta_{\mathrm{SimPO}}}{|y|}\ln\pi_\theta(y\mid x)$ plus margin $\gamma_{\mathrm{SimPO}}>0$ removes TTS duration bias:

$$\begin{aligned}
\mathcal{L}_{\mathrm{SimPO}}(\theta) &= -\ln\sigma\!\left(\frac{\beta_{\mathrm{SimPO}}}{|y_w|}\ln\pi_\theta(y_w\mid x) - \frac{\beta_{\mathrm{SimPO}}}{|y_l|}\ln\pi_\theta(y_l\mid x) - \gamma_{\mathrm{SimPO}}\right), \\
\nabla_\theta \mathcal{L}_{\mathrm{SimPO}}(\theta) &= -\beta_{\mathrm{SimPO}}\,\sigma(-m_{\mathrm{SimPO}})\!\left[\frac{1}{|y_w|}\nabla_\theta\ln\pi_\theta(y_w\mid x) - \frac{1}{|y_l|}\nabla_\theta\ln\pi_\theta(y_l\mid x)\right].
\end{aligned} \tag{23-10}$$

`verify_gate3.py` checks analytic Eq. `(23-9)` and `(23-10)` gradients against centered finite differences to max errors **`7.92e-12`** and **`2.20e-11`**.

</details>

<a id="sec-23-1-5"></a>
<a id="sec-23-1-6"></a>

<a name="sec-23-1-2"></a>

### 23.1.2 $k_3$ KL, GSPO Sequence Variance Compression & DiffRO Differentiable Bypass

Online audio RL must simultaneously suppress three variance sources: negative KL estimator jitter, per-token ratio spikes from sparse-MoE expert routing flips, and non-differentiable discrete token sampling. Under i.i.d. zero-mean Gaussian log-jitter $\Delta_{j,t}\sim\mathcal{N}(0,\sigma_{\mathrm{jit}}^2)$, replacing per-token ratio $\rho_{j,t}=e^{\Delta_{j,t}}$ with the length-$L$ sequence geometric mean $s_j=\exp\bigl(\frac{1}{L}\sum_{t=1}^L\Delta_{j,t}\bigr)$ compresses log-variance by $1/L$ and flattens linear ratio spikes:

$$\begin{aligned}
\operatorname{Var}(\ln s_j) &= \operatorname{Var}\!\left(\frac{1}{L}\sum_{t=1}^{L}\Delta_{j,t}\right) = \frac{\sigma_{\mathrm{jit}}^2}{L}, \\
\operatorname{Var}(\rho_{j,t}) &= e^{\sigma_{\mathrm{jit}}^2}\!\left(e^{\sigma_{\mathrm{jit}}^2} - 1\right), \qquad
\operatorname{Var}(s_j) = e^{\sigma_{\mathrm{jit}}^2/L}\!\left(e^{\sigma_{\mathrm{jit}}^2/L} - 1\right) \approx \frac{\sigma_{\mathrm{jit}}^2}{L}.
\end{aligned} \tag{23-12}$$

> **Symbol Key**: $\Delta_{j,t}=\ln(\pi_\theta/\pi_{\mathrm{old}})$ is step-$t$ log-likelihood ratio in sequence $j$; $\sigma_{\mathrm{jit}}^2$ is per-token routing jitter variance; $L$ is sequence length; $\rho_{j,t}$ and $s_j$ are token-level and GSPO sequence-level importance ratios; the final approximation assumes $\sigma_{\mathrm{jit}}^2/L \ll 1$.

DiffRO uses temperature-$T_g$ Gumbel-Softmax relaxation $\tilde{y}_v$ to backpropagate analytic gradients from frozen multi-task reward models straight into vocabulary logits $z_k$:

$$\frac{\partial \tilde{y}_v}{\partial z_k} = \frac{1}{T_g}\,\tilde{y}_v\bigl(\delta_{vk} - \tilde{y}_k\bigr), \qquad \frac{\partial \mathcal{L}}{\partial z_k} = \sum_{v=1}^{V}\frac{\partial \mathcal{L}}{\partial \tilde{y}_v}\frac{\partial \tilde{y}_v}{\partial z_k} = \frac{1}{T_g}\,\tilde{y}_k\!\left(\frac{\partial \mathcal{L}}{\partial \tilde{y}_k} - \sum_{v=1}^{V}\tilde{y}_v\frac{\partial \mathcal{L}}{\partial \tilde{y}_v}\right) \tag{23-14}$$

> **Symbol Key**: $z_k$ is logit for vocab item $k$; $\tilde{y}_v$ is soft output with standard Gumbel noise $g_v=-\ln(-\ln u_v)$ at temperature $T_g>0$; $\delta_{vk}$ is Kronecker delta; $\mathcal{L}$ is the soft-input reward loss (straight-through hard evaluation retains a limiting bias; see counterexample below).

![Fig. 85 GRPO Token-Level vs. GSPO Sequence-Level Importance Ratio Variance Compression and Schulman k3 vs. k1 KL Estimator](../figures_en/fig85_appc_grpo_gspo_ratio_variance.png)

**Three-Step Guide to Fig. 85**: ① **Inspect the log-scale tail at `3.2+` in Panel `(a)`**: roughly `15%` MoE routing-jitter tokens spill into the outlier tail, pushing token-level GRPO ratio variance to `0.444` (a **`249.5×`** variance spike); ② **Compare the tight teal curve in Panel `(a)`**: sequence-level GSPO geometric mean $s_j$ averages spikes down by $1/L$ to `0.0018`, staying inside `[0.8, 1.2]`; ③ **Check $k_3$ variance reduction in Panel `(b)`**: around true KL `0.1236`, naive $k_1$ swings negative with variance `0.2510`, while $k_3$ stays strictly nonnegative (min `8e-6`) with variance `0.0040` (**`62.5×`** cleaner).

<details data-pdf-mode="open-compact"><summary>Proof Card and Counterexamples: k3 KL Support/Variance Boundary, GSPO MGF, and Straight-Through Gumbel-Softmax Bias (Eq. 23-11 to 23-14)</summary>

**(1) Schulman $k_3$ KL unbiasedness, nonnegativity, and counterexample boundary (Eq. `23-11`)**: Assume $\pi_\theta$ and $\pi_{\mathrm{ref}}$ are strictly positive on the same support with $\mathbb{E}_{\pi_\theta}|\ln\rho_{\mathrm{ref}}|<\infty$ ($\rho_{\mathrm{ref}}=\pi_{\mathrm{ref}}/\pi_\theta$). Letting $k_1=-\ln\rho_{\mathrm{ref}}$ and $X=\rho_{\mathrm{ref}}-1$ ($\mathbb{E}_{\pi_\theta}[X]=0$), $k_3=k_1+X$ is pointwise nonnegative and unbiased:

$$\begin{aligned}
\text{(non-negativity)}\quad & u = \ln \rho_{\mathrm{ref}} \implies k_3(\rho_{\mathrm{ref}}) = e^u - u - 1 \ge 0 \quad (\forall u\in\mathbb{R}), \\
\text{(unbiasedness)}\quad & \mathbb{E}_{y\sim\pi_\theta}[k_3(\rho_{\mathrm{ref}})] = \sum_{y}\pi_\theta(y)\frac{\pi_{\mathrm{ref}}(y)}{\pi_\theta(y)} - \mathbb{E}_{\pi_\theta}[\ln \rho_{\mathrm{ref}}] - 1 = D_{\mathrm{KL}}(\pi_\theta\|\pi_{\mathrm{ref}}).
\end{aligned} \tag{23-11}$$

**Counterexample 1 (Missing-support bias and extreme-shift variance reversal)**: If $\pi_\theta=[1,0]$ and $\pi_{\mathrm{ref}}=[0.5,0.5]$, samples hit only state 1, yielding $\mathbb{E}k_3=\ln 2-0.5$ vs. true KL $\ln 2$ because half of $\pi_{\mathrm{ref}}$'s mass is unobserved. On shared support with finite second moments and $\operatorname{Var}(X)>0$, the optimal control-variate coefficient is $c^*=-\operatorname{Cov}(k_1,X)/\operatorname{Var}(X)$; fixing $c=1$ cancels only the first-order term near $X=0$. In `verify_gate3.py`'s 4-state test (KL `0.123622`), variance drops from `0.251042` to `0.004016` (`62.5×`); for $\pi_\theta=[0.99,0.01]$ vs. uniform $\pi_{\mathrm{ref}}$, both remain unbiased yet variance climbs from `~0.209` to `19.958`.

**(2) GRPO zero-variance collapse, GSPO moment-generating derivation, and DuplexPO masking**: Group advantages $\hat{A}_j=(r_j-\mu_R)/(\sigma_R+\delta)$ satisfy $\sum_{j=1}^G\hat{A}_j=0$ (error `1.11e-16`). When all group rewards tie, pure advantage gradients vanish (though an active KL penalty gradient can remain nonzero; see `E13-01`). For $X\sim\mathcal{N}(0,\sigma^2)$, the MGF $\mathbb{E}[e^{tX}]=\exp(t^2\sigma^2/2)$ gives $\operatorname{Var}(e^X)=e^{2\sigma^2}-e^{\sigma^2}=e^{\sigma^2}(e^{\sigma^2}-1)$; substituting $\sigma_{\mathrm{jit}}^2$ and $\sigma_{\mathrm{jit}}^2/L$ proves Eq. `(23-12)`.

If adjacent tokens have routing correlation length $\tau_{\mathrm{corr}}$, variance scales as $O(\tau_{\mathrm{corr}}/L)$. In the $L=64$ simulation with 15% tokens carrying $\sigma=0.9$ spikes, token ratio variance is `~3×` that of an equal-variance Gaussian, and log/linear variances compress by **`69.05×`** and **`249.5×`**. Chapters 12–13 tighten $\varepsilon_{\mathrm{GSPO}}$ from PPO's `0.2` to $3\times 10^{-4}\text{–}4\times 10^{-4}$ to reflect cumulative sequence-level likelihood shifts. Full-duplex **DuplexPO** weights turn-barge-in windows by timing advantage $\hat{A}^{\mathrm{time}}$ and remaining content spans by semantic advantage $\hat{A}^{\mathrm{cont}}$ so timing penalties never erase QA gradients.

**(3) Exact Gumbel-Max identity and straight-through bias counterexample (Eq. `23-13`)**: Drawing $u_v\sim\mathcal{U}(0,1)$, $g_v=-\ln(-\ln u_v)$ has CDF $F(x)=e^{-e^{-x}}$ and density $f(x)=e^{-x-e^{-x}}$. By independence and substitution $w=Ce^{-g_c}$ ($C=\sum_{v=1}^V e^{z_v-z_c}$):

$$\begin{aligned}
P\!\left(c = \arg\max_{v}(z_v + g_v)\right)
&= \int_{-\infty}^{+\infty} f(g_c) \prod_{v\ne c} F(z_c + g_c - z_v)\,\mathrm{d}g_c \\
&= \int_{-\infty}^{+\infty} \exp\!\left(-g_c - e^{-g_c} - \sum_{v\ne c} e^{-(z_c - z_v + g_c)}\right)\mathrm{d}g_c \\
&= \int_{-\infty}^{+\infty} \exp\!\left(-g_c - e^{-g_c}\sum_{v=1}^{V} e^{z_v - z_c}\right)\mathrm{d}g_c
= \frac{1}{\sum_{v=1}^{V} e^{z_v - z_c}} = \frac{e^{z_c}}{\sum_{v=1}^{V} e^{z_v}}.
\end{aligned} \tag{23-13}$$

Under soft targets, Eq. `(23-14)` matches centered finite differences to `< 5e-11` (`3.76e-11`–`4.84e-11`), with total gradient variance `0.101715`, `0.007995`, and `0.001335` at $T_g=0.2, 1, 2$.

**Counterexample 2 (Non-vanishing straight-through limit bias)**: For a binary logit gap $a$, the difference $G$ of two standard Gumbels is standard logistic ($f_G(g)=\sigma(g)(1-\sigma(g))\le 1/4$, $f_G(0)=1/4$). With $s=\operatorname{sigmoid}((a+G)/T_g)$, $h=\mathbf{1}_{s>1/2}$, and cubic loss $\mathcal{L}(y)=y^3$, the true hard expectation $\mathbb{E}[h^3]=\operatorname{sigmoid}(a)$ has derivative `1/4` at $a=0$. Changing variable $u=s$ gives $\frac{\partial s}{\partial a}\frac{\mathrm{d}G}{\mathrm{d}u}=1$; as $T_g\to 0^+$, bounded convergence sends the soft gradient expectation to $\int_0^1\frac{3u^2}{4}\,\mathrm{d}u=1/4$, whereas the straight-through expectation converges to $\int_{1/2}^1\frac{3}{4}\,\mathrm{d}u=\mathbf{3/8}$—a permanent bias.

</details>

<a id="sec-23-1-7"></a>

<a name="sec-23-1-3"></a>

### 23.1.3 Comparison of Seven Audio RL Algorithms & Engineering Red Line

| Algorithm | Gradient Mechanism | Needs $\pi_{\mathrm{ref}}$ | Ratio / Margin Granularity | Dominant Variance Source | Audio & Omni Production Risk |
|---|---|---|---|---|---|
| **REINFORCE** | Score function + constant baseline | No | Full utterance | Reward scale & long-sequence score norm | Excess variance on long speech clips |
| **PPO** | One-sided token clip + Critic | Yes (KL) | Per-token $\rho_t$ | Critic error & off-policy drift | Extra Critic doubles long-context VRAM |
| **DPO** | Gibbs optimum cancels $Z(x)$ | Yes | Utterance implicit margin | Offline preference label noise | Favors short utterances or safe templates |
| **SimPO** | Length-normalized avg log-prob | No | Token-averaged margin | Drift without reference anchor | Excess $\gamma_{\mathrm{SimPO}}$ degrades fluency |
| **GRPO** | Group-normalized critic-free | Yes ($k_3$ KL) | Per-token $\rho_{j,t}$ | Skewed ties & MoE routing jitter | Ties trigger zero-var collapse; MoE diverges |
| **GSPO** | Length-norm sequence geom mean | Yes ($k_3$ KL) | Sequence-level $s_j$ | Sequence residual (`L×` below token) | Reusing PPO $\varepsilon=0.2$ breaks trust region |
| **DiffRO** | Straight-through Gumbel-Softmax | Yes (KL) | Token soft Jacobian | Low-temp variance & ST bias | Overfitting rewarder causes vocoder artifacts |

[Chapter 13 §13.2](13_audio-reinforcement-learning.md#sec-13-2) extends these primitives to **DAPO**, **Dr. GRPO**, **SAPO**, and continuous **Flow-GRPO**.

> **Section Failure Boundary**: Even when soft-target gradients pass finite-difference checks, frozen token-space reward models can diverge from human waveform perception; production runs must jointly track KL to $\pi_{\mathrm{ref}}$ and real-waveform blind listening tests.

<a id="e23-01"></a>

#### E23-01: Proof & Degenerate-Limit Check (§23.1 · Machine Check `--exercise E23-01`)

**Problem**: With PPO clipping radius $\varepsilon_{\mathrm{clip}} = 0.2$, an audio token has advantage $\hat{A}_t = +1.5$, while the current policy ratio unexpectedly drops to $\rho_t = 0.65$. Does PPO clipping zero out this token's gradient?

<details>
<summary>Hint</summary>

Exiting $[1-\varepsilon_{\mathrm{clip}}, 1+\varepsilon_{\mathrm{clip}}]$ does not automatically zero gradients; PPO's $\min(\cdot,\cdot)$ surrogate is directionally asymmetric. Check Eq. (23-5) and the 2x3 truth table.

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

## 23.2 Absorbing-Mask Continuous-Time Discrete Diffusion ELBO & VRPO Bound

This section proves the anti-idempotent generator exponential, continuous-time ELBO singularity cancellation, and VRPO antithetic variance reduction underlying [Chapter 17](17_continuous-and-diffusion-audio-lm.md)'s absorbing-mask audio diffusion LMs (DIFFA, DIFFA-2, LLaDA-TTS, Omni-Diffusion).

<a name="sec-23-2-1"></a>

### 23.2.1 Absorbing Black-Hole Transition Matrix & Continuous-Time ELBO Cancellation

For a length-$L$ discrete audio sequence $\mathbf{x}_0\in\{1,\dots,V\}^L$, let forward masking time be $\tau_{\mathrm{mask}}\in[0,1]$ ($0$ clean $\to 1$ fully masked); the integral weight in Eq. `(23-20)` is defined on $(0,1]$ and meets the measure-zero endpoint $\tau_{\mathrm{mask}}=0$ with a finite limit after cancelling the marginal mask probability. Each position jumps independently at instantaneous rate $\sigma(\tau_{\mathrm{mask}})\ge 0$ into absorbing state $\mathrm{[M]}$ (index $V+1$) and never leaves. On a minimal hand-worked example with $V=2$ (`S=3`: `[a, b, M]`) and cumulative integral $\Lambda=\ln 2\approx 0.6931$ (survival $\bar{\alpha}=0.5$), each clean token stays unchanged with `50%` probability and falls into $\mathrm{[M]}$ with `50%`, while $\mathrm{[M]}$ stays put with `100%`:

$$\mathbf{Q}_{\mathrm{abs}} = \begin{bmatrix} -1 & 0 & 1 \\ 0 & -1 & 1 \\ 0 & 0 & 0 \end{bmatrix}, \qquad
\mathbf{P}(\Lambda = \ln 2) = \begin{bmatrix} 0.5 & 0 & 0.5 \\ 0 & 0.5 & 0.5 \\ 0 & 0 & 1.0 \end{bmatrix} \tag{23-15}$$

> **Symbol Key**: $\mathbf{Q}_{\mathrm{abs}}=\mathbf{1}\mathbf{e}_{\mathrm{M}}^\top-\mathbf{I}\in\mathbb{R}^{S\times S}$ is the absorbing rate generator (zero row sums; anti-idempotent $\mathbf{Q}_{\mathrm{abs}}^2=-\mathbf{Q}_{\mathrm{abs}}$, not idempotent); $\mathbf{P}(\Lambda)$ is the closed-form transition matrix at cumulative mask integral $\Lambda$.

Because all higher powers of $\mathbf{Q}_{\mathrm{abs}}$ collapse onto the same line and rate matrices commute across time, the forward transition matrix admits an exact inversion-free closed form:

$$\begin{aligned}
\mathbf{P}(\tau_{\mathrm{mask}})
&= \mathbf{I} + \sum_{k=1}^{\infty} \frac{\Lambda(\tau_{\mathrm{mask}})^k}{k!}\,\mathbf{Q}_{\mathrm{abs}}^k
= \mathbf{I} - \left(\sum_{k=1}^{\infty}\frac{(-\Lambda(\tau_{\mathrm{mask}}))^k}{k!}\right)\mathbf{Q}_{\mathrm{abs}} \\
&= \mathbf{I} - \bigl(e^{-\Lambda(\tau_{\mathrm{mask}})} - 1\bigr)\bigl(\mathbf{1}\mathbf{e}_{\mathrm{M}}^\top - \mathbf{I}\bigr)
= \bar{\alpha}_{\tau_{\mathrm{mask}}}\,\mathbf{I} + (1 - \bar{\alpha}_{\tau_{\mathrm{mask}}})\,\mathbf{1}\mathbf{e}_{\mathrm{M}}^\top,
\end{aligned} \tag{23-17}$$

> **Symbol Key**: $\Lambda(\tau_{\mathrm{mask}})=\int_0^{\tau_{\mathrm{mask}}}\sigma(u)\,\mathrm{d}u$ is cumulative masking intensity; $\bar{\alpha}_{\tau_{\mathrm{mask}}}=e^{-\Lambda(\tau_{\mathrm{mask}})}\in[0,1]$ is clean-token survival probability at $\tau_{\mathrm{mask}}$; $\mathbf{e}_{\mathrm{M}}$ is the absorbing-state one-hot vector. On $V=4, \Lambda=0.75$, `verify_gate3.py` confirms anti-idempotency and row-sum error **`0.0`**, and matrix-exponential deviation **`2.22e-16`**.

Under reverse mean parameterization and per-position conditional independence, taking step size $\delta=1/N\to 0^+$ turns the discrete negative ELBO into a continuous weighted masked cross-entropy integral:

$$-\ln p_\theta(\mathbf{x}_0) \le \mathcal{L}_{\mathrm{NELBO}}(\theta) = \int_0^1 \frac{-{\bar{\alpha}}'_{\tau_{\mathrm{mask}}}}{1 - \bar{\alpha}_{\tau_{\mathrm{mask}}}}\,\mathbb{E}_{q(\mathbf{x}_{\tau_{\mathrm{mask}}}\mid \mathbf{x}_0)}\!\left[\sum_{i=1}^{L} \mathbb{I}\!\left[x_{\tau_{\mathrm{mask}},i} = \mathrm{[M]}\right]\bigl(-\ln \hat{p}_\theta(x_{0,i}\mid \mathbf{x}_{\tau_{\mathrm{mask}}})\bigr)\right]\mathrm{d}\tau_{\mathrm{mask}} \tag{23-20}$$

> **Symbol Key**: $\mathcal{L}_{\mathrm{NELBO}}(\theta)$ is the negative log-likelihood upper bound; ${\bar{\alpha}}'_{\tau_{\mathrm{mask}}}$ is survival derivative; $\mathbb{I}[x_{\tau_{\mathrm{mask}},i}=\mathrm{[M]}]$ indicates masked positions; $\hat{p}_\theta(x_{0,i}\mid\mathbf{x}_{\tau_{\mathrm{mask}}})$ is the denoiser prediction. Under linear schedule $\bar{\alpha}_{\tau_{\mathrm{mask}}}=1-\tau_{\mathrm{mask}}$, outer weight $1/\tau_{\mathrm{mask}}$ on $(0,1]$ cancels marginal mask probability $\tau_{\mathrm{mask}}$ cleanly as $\tau_{\mathrm{mask}}\to 0^+$; per-token CE $c(\tau_{\mathrm{mask}})=0.40+1.20\tau_{\mathrm{mask}}$ integrates analytically to **`1.0000 nats`** (500-step Riemann error **`0.0012`**).

<a id="sec-23-2-3"></a>
<a id="sec-23-2-4"></a>

<a name="sec-23-2-2"></a>

### 23.2.2 VRPO Antithetic Variance Formula & Geometric Walkthrough

Because discrete diffusion models lack exact autoregressive likelihoods, preference alignment (e.g., `DIFFA-2` adopting `LLaDA 1.5` **VRPO**) substitutes Monte Carlo ELBO margins. VRPO applies two hedges: sharing random time $\tau_{\mathrm{mask}}$ across $(y_w,y_l)$ cancels shared masking noise, and pairing $K$ draws into antithetic couples $(u_m, 1-u_m)$ preserves unbiasedness under finite second moments while slashing margin variance:

$$\begin{aligned}
\operatorname{Var}\!\left(\widehat{\Delta}_{\mathrm{VRPO}}\right)
&= \frac{1}{K}\Bigl(\operatorname{Var}(h(u)) + \operatorname{Cov}\!\bigl(h(u),\, h(1 - u)\bigr)\Bigr), \\
\operatorname{Var}(h) &= \operatorname{Var}(g_w) + \operatorname{Var}(g_l) - 2\,\operatorname{Cov}(g_w, g_l).
\end{aligned} \tag{23-22}$$

> **Symbol Key**: $g_w(\tau_{\mathrm{mask}}),g_l(\tau_{\mathrm{mask}})$ are unbiased negative losses for chosen and rejected samples at $\tau_{\mathrm{mask}}$; $h(\tau_{\mathrm{mask}})=g_w(\tau_{\mathrm{mask}})-g_l(\tau_{\mathrm{mask}})$ is the shared-time margin; $u\sim\mathcal{U}(0,1)$ and $1-u$ form an antithetic pair; $K$ is total evaluations (even).

Setting $g_w(\tau_{\mathrm{mask}})=-(0.30+1.0\tau_{\mathrm{mask}})$ and $g_l(\tau_{\mathrm{mask}})=-(0.65+1.1\tau_{\mathrm{mask}})$ (true margin `+0.40`), a $K=2$ hand check contrasts all three estimators:

| Sampling Strategy ($K=2$ Evals) | Winner Times $\tau_{\mathrm{mask}}^{(w)}$ | Loser Times $\tau_{\mathrm{mask}}^{(l)}$ | Estimated Margin $\widehat{\Delta}$ | Error vs. Truth $+0.40$ |
|---|---|---|---|---|
| Independent random draws | $(0.20,\ 0.85)$ | $(0.70,\ 0.15)$ | $+0.2925$ | $-0.1075$ (high noise) |
| Shared time (no antithetic) | $(0.20,\ 0.85)$ | $(0.20,\ 0.85)$ | $+0.4025$ | $+0.0025$ (tighter) |
| **VRPO shared + antithetic** | $(0.20,\ 0.80)$ | $(0.20,\ 0.80)$ | **`+0.4000`** | **`0.0000` (exact linear cancellation)** |

![Fig. 23-SVG1 Absorbing Black-Hole Transition Matrix and VRPO Antithetic Cancellation Geometry](../figures_en/svg/svg_ch23_ctmc_vrpo.svg)

**Three Questions to Read Fig. 23-SVG1**: ① **Why is the absorbing generator anti-idempotent?** The left panel shows clean states flowing one-way into black hole $\mathrm{[M]}$ at rate $+\sigma(\tau)$ with zero exit rate; every row of $V=2$ obeys $(-1)+(+1)=0$, giving $\mathbf{Q}_{\mathrm{abs}}^2=-\mathbf{Q}_{\mathrm{abs}}$ and collapsing $\exp(\Lambda\mathbf{Q}_{\mathrm{abs}})$ to $\bar{\alpha}_{\tau_{\mathrm{mask}}}\mathbf{I}+(1-\bar{\alpha}_{\tau_{\mathrm{mask}}})\mathbf{1}\mathbf{e}_{\mathrm{M}}^\top$; ② **How does the right panel contrast independent sampling vs. VRPO?** Against the `+0.4000` dashed truth, independent draws drop to `+0.2925` (`-0.1075` error), whereas antithetic pair `(0.20, 0.80)` cancels `-0.030/+0.030` deviations identically; ③ **Why does nonlinear variance drop 10,000×?** Shared times cancel common difficulty, and antithetic pairing on monotone curves guarantees $\operatorname{Cov}(h(u),h(1-u))<0$, cutting variance from `0.086902` to `6.97e-06` (**`12,475.0×`**).

<details data-pdf-mode="open-compact"><summary>Proof Card and Counterexamples: Anti-Idempotent Exponential, Continuous ELBO Limit, VRPO Non-Monotone Counterexample, and Total Correlation (Eq. 23-16 to 23-23)</summary>

**(1) Anti-idempotency check and scaling-and-squaring verification (Eq. `23-16`)**: Using $\mathbf{e}_{\mathrm{M}}^\top\mathbf{1}=1$:

$$\mathbf{Q}_{\mathrm{abs}}^2 = \bigl(\mathbf{1}\mathbf{e}_{\mathrm{M}}^\top - \mathbf{I}\bigr)^2 = \mathbf{1}(\mathbf{e}_{\mathrm{M}}^\top \mathbf{1})\mathbf{e}_{\mathrm{M}}^\top - 2\mathbf{1}\mathbf{e}_{\mathrm{M}}^\top + \mathbf{I} = -\bigl(\mathbf{1}\mathbf{e}_{\mathrm{M}}^\top - \mathbf{I}\bigr) = -\mathbf{Q}_{\mathrm{abs}} \tag{23-16}$$

Thus $\mathbf{Q}_{\mathrm{abs}}^k=(-1)^{k-1}\mathbf{Q}_{\mathrm{abs}}$ for all $k\ge 1$, proving Eq. `(23-17)` via Taylor series (note that $-\mathbf{Q}_{\mathrm{abs}}$ is the idempotent projector). Numerical checks compare against scaling-and-squaring $\exp(\mathbf{A})=(\exp(\mathbf{A}/2^s))^{2^s}$ ($\|\mathbf{A}/2^s\|_\infty\le 1/2$) to avoid catastrophic series cancellation.

**(2) Zero-skip continuous-time ELBO limit (Eq. `23-18`–`23-19`)**: Discretize $[0,1]$ into $N$ steps ($\delta=1/N$). Applying Jensen's inequality and Markov factorization yields a prior term, a sum of reverse-step KLs, and a step-1 reconstruction term. Unmasked states have deterministic reverse transitions (zero KL); only when $x_k=\mathrm{[M]}$ does Bayes's rule with single-step survival ratio $\bar{\alpha}_k/\bar{\alpha}_{k-1}$ produce the exact posterior:

$$q(x_{k-1} \mid x_k = \mathrm{[M]},\, x_0) = \frac{\bar{\alpha}_{k-1} - \bar{\alpha}_k}{1 - \bar{\alpha}_k}\,\mathbf{e}_{x_0} + \frac{1 - \bar{\alpha}_{k-1}}{1 - \bar{\alpha}_k}\,\mathbf{e}_{\mathrm{M}} \tag{23-18}$$

The reverse model $p_\theta(x_{k-1}\mid\mathbf{x}_k)$ replaces one-hot $\mathbf{e}_{x_0}$ with predicted distribution $\hat{\mathbf{p}}_\theta(\cdot\mid\mathbf{x}_k)$ while matching the mask mass (log-ratio $\ln 1=0$), simplifying per-position KL to:

$$\begin{aligned}
D_{\mathrm{KL}}\!\left(q(x_{k-1}\mid x_k=\mathrm{[M]}, x_0) \,\|\, p_\theta(x_{k-1}\mid \mathbf{x}_k)\right)
&= \frac{\bar{\alpha}_{k-1} - \bar{\alpha}_k}{1 - \bar{\alpha}_k}\ln\frac{\frac{\bar{\alpha}_{k-1} - \bar{\alpha}_k}{1 - \bar{\alpha}_k}}{\frac{\bar{\alpha}_{k-1} - \bar{\alpha}_k}{1 - \bar{\alpha}_k}\,\hat{p}_\theta(x_0\mid \mathbf{x}_k)} \\
&= \frac{\bar{\alpha}_{k-1} - \bar{\alpha}_k}{1 - \bar{\alpha}_k}\,\bigl(-\ln \hat{p}_\theta(x_0\mid \mathbf{x}_k)\bigr).
\end{aligned} \tag{23-19}$$

Per-position conditional independence decomposes joint KL into a sum over $L$ sites; boundary terms vanish when $\bar{\alpha}_0=1, \bar{\alpha}_1=0, \bar{\alpha}_\delta=1-O(\delta)$, converging to Eq. `(23-20)` as $\delta\to 0^+$.

**(3) Independent VRPO baseline and non-monotone counterexample (Eq. `23-21`)**: Assuming both $g_w$ and $g_l$ have finite second moments (finite difference variance alone does not rule out an infinite-variance shared component), $K$ independent draws have variance:

$$\operatorname{Var}\!\left(\widehat{\Delta}_{\mathrm{ind}}\right) = \frac{1}{K}\Bigl(\operatorname{Var}(g_w) + \operatorname{Var}(g_l)\Bigr) \tag{23-21}$$

Expanding the antithetic pair average $\frac{h(u)+h(1-u)}{2}$ yields Eq. `(23-22)`. **Counterexample 3 (Nonlinear pointwise wobble and non-monotone variance doubling)**: Linear $h$ gives constant pair averages (measured variance `3.36e-32`), whereas steep monotone $h(u)=u^{20}$ lies below its mean $1/21$ at both $u=0.2$ and $0.8$. For any monotone finite-variance $h$, independent uniform $U,V$ obey $(h(U)-h(V))(h(1-U)-h(1-V))\le 0$, so taking expectations proves $\operatorname{Cov}(h(U),h(1-U))\le 0$ (strictly negative if non-constant). If non-monotone, $h(u)=(u-0.5)^2$ satisfies $h(u)\equiv h(1-u)$, doubling variance to `2×` two independent draws. With quadratic curvature (truth `0.416667`), VRPO stays unbiased (**`0.416665`**) while cutting variance from **`0.086902`** to **`6.97e-06`** (`12,475.0×`).

**(4) Parallel decoding joint-entropy gap and single-site counterexample (Eq. `23-23`)**: Given context $\mathbf{x}_{\tau_{\mathrm{mask}}}$ and parallel unmasking set $\mathcal{U}$, the KL from the true joint posterior to the product of true marginals equals conditional total correlation:

$$\begin{aligned}
D_{\mathrm{KL}}\!\left(p(\mathbf{x}_{0,\mathcal{U}}\mid \mathbf{x}_{\tau_{\mathrm{mask}}}) \,\Big\|\, \prod_{i\in\mathcal{U}} p(x_{0,i}\mid \mathbf{x}_{\tau_{\mathrm{mask}}})\right)
&= \sum_{i\in\mathcal{U}} H(x_{0,i}\mid \mathbf{x}_{\tau_{\mathrm{mask}}}) - H(\mathbf{x}_{0,\mathcal{U}}\mid \mathbf{x}_{\tau_{\mathrm{mask}}}) \\
&= \mathcal{I}\!\left(\mathbf{x}_{0,\mathcal{U}} \mid \mathbf{x}_{\tau_{\mathrm{mask}}}\right) \ge 0.
\end{aligned} \tag{23-23}$$

**Counterexample 4 (Marginal prediction error does not vanish)**: Writing model marginals as $q_i$ ($q_i>0$ wherever $p_i>0$) and inserting $\prod_i p_i$ gives $D_{\mathrm{KL}}(p\|\prod_i q_i)=\mathcal{I}+\sum_i D_{\mathrm{KL}}(p_i\|q_i)$. Even when unmasking a single token ($\mathcal{I}=0$), true marginal $[0.5,0.5]$ vs. predicted $[0.75,0.25]$ still incurs KL $\frac{1}{2}\ln(4/3)\approx 0.143841$. **Block diffusion** caps $|\mathcal{U}|\le B_{\mathrm{blk}}$ inside causal blocks, while marginal calibration must still be verified independently.

</details>

> **Section Failure Boundary**: Eq. `(23-20)` relies on per-position conditional independence in each reverse step; unmasking too many tightly coupled adjacent acoustic tokens at once creates joint-entropy jitter, requiring multi-step confidence scheduling or block-diffusion hybrid decoding.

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

This section provides non-asymptotic information-theoretic bounds and positive-semidefinite optimal-transport proofs for CLAP contrastive pretraining ([Chapter 7](07_audio-understanding-reasoning.md)), audio/music evaluation ([Chapter 8](08_music-sfx-av-generation.md)), and matrix square-root pitfalls in `FAD` ([Chapter 15](15_evaluation-benchmarks-selection.md)).

<a id="sec-23-3-2"></a>
<a id="sec-23-3-3"></a>

<a name="sec-23-3-1"></a>

### 23.3.1 InfoNCE Log Ceiling, PSD-Safe FAD & Finite-Sample Positive Bias

Cross-modal contrastive learning scores $1$ positive pair against $K-1$ independent negatives via critic $f(a,t)$. By batch exchangeability and the Donsker–Varadhan identity, every finite-loss critic yields a non-asymptotic mutual-information lower bound strictly capped by $\ln K$ (since $\mathcal{L}_{\mathrm{InfoNCE}}\ge 0$):

$$\begin{aligned}
\ln K - \mathcal{L}_{\mathrm{InfoNCE}}(f; K)
&= \mathbb{E}_{P}\!\left[g(a, t_1; t_{2:K})\right] - \ln\mathbb{E}_{Q}\!\left[e^{g(a, t_1; t_{2:K})}\right] \\
&\le D_{\mathrm{KL}}\!\left(P \,\|\, Q\right) = I(A; T_1 \mid T_{2:K}) = I(A; T).
\end{aligned} \tag{23-26}$$

> **Symbol Key**: $K$ is total candidate count per batch (1 positive + $K-1$ negatives); $P=p(a,t_1)\prod_{j=2}^K p(t_j)$ is the joint batch distribution; $Q=p(a)\prod_{m=1}^K p(t_m)$ is the decoupled marginal reference; $g(a,t_1;t_{2:K})=\ln\frac{Ke^{f(a,t_1)}}{\sum_{m=1}^K e^{f(a,t_m)}}$. On 2D correlated standard Gaussians (`d_mi=2`, $\rho=0.85$, true $I(A;T)=-\ln(1-0.85^2)=\mathbf{1.281934\ \mathrm{nats}}$), the bound tightens monotonically across $K=4/16/64$ to **`0.762909`**, **`1.121021`**, and **`1.251332`**.

In distributional audio evaluation, closed-form Gaussian 2-Wasserstein distance is **Fréchet Audio Distance (FAD)**. In rank-deficient regimes ($n<d$), taking the square root of asymmetric product $\boldsymbol{\Sigma}_r\boldsymbol{\Sigma}_g$ triggers tiny negative or complex eigenvalues; production code must use the explicitly symmetrized PSD-safe form via `eigvalsh` and $\lambda_k^+=\max(\lambda_k,0)$:

$$\mathrm{FAD}(P_r, P_g) = \|\boldsymbol{\mu}_r - \boldsymbol{\mu}_g\|_2^2 + \operatorname{Tr}(\boldsymbol{\Sigma}_r + \boldsymbol{\Sigma}_g) - 2\operatorname{Tr}\!\left(\bigl(\boldsymbol{\Sigma}_r^{1/2}\boldsymbol{\Sigma}_g\boldsymbol{\Sigma}_r^{1/2}\bigr)^{1/2}\right) \tag{23-32}$$

> **Symbol Key**: $(\boldsymbol{\mu}_r,\boldsymbol{\Sigma}_r)$ and $(\boldsymbol{\mu}_g,\boldsymbol{\Sigma}_g)$ are reference and generated embedding means and PSD covariances; $\mathbf{M}=\frac{1}{2}(\tilde{\mathbf{M}}+\tilde{\mathbf{M}}^\top)$ ($\tilde{\mathbf{M}}=\boldsymbol{\Sigma}_r^{1/2}\boldsymbol{\Sigma}_g\boldsymbol{\Sigma}_r^{1/2}$) ensures real eigenvalues. The diagonal anchor hits **`4.140000`** (error **`0.0`**); under rank-deficient stress ($n=5<d=12$), symmetric truncation cleanly absorbs `-4.3e-16` to `-2.4e-16` rounding noise, returning real nonnegative **`17.785776`**.

For i.i.d. finite samples ($n_r,n_g\ge 2$, unbiased covariances), the fidelity functional $\Phi(\mathbf{X},\mathbf{Y})=\operatorname{Tr}((\mathbf{X}^{1/2}\mathbf{Y}\mathbf{X}^{1/2})^{1/2})$ is **jointly concave** on the PSD cone product (Uhlmann–Lieb). By multivariate Jensen's inequality, finite-sample cross-terms underestimate truth in expectation, guaranteeing positive bias $\mathbb{E}[\widehat{\mathrm{FAD}}]\ge \mathrm{FAD}_\infty$:

$$\mathbb{E}\!\left[\Phi\!\left(\widehat{\boldsymbol{\Sigma}}_r,\, \widehat{\boldsymbol{\Sigma}}_g\right)\right] \le \Phi\!\left(\mathbb{E}[\widehat{\boldsymbol{\Sigma}}_r],\, \mathbb{E}[\widehat{\boldsymbol{\Sigma}}_g]\right) = \Phi(\boldsymbol{\Sigma}_r,\, \boldsymbol{\Sigma}_g) \tag{23-34}$$

> **Symbol Key**: $\widehat{\boldsymbol{\Sigma}}_r,\widehat{\boldsymbol{\Sigma}}_g$ are unbiased sample covariances; $\Phi(\cdot,\cdot)$ is the SDP variational fidelity functional. This proves expected bias is nonnegative, though single draws may still fall below truth and $1/n$ linear extrapolation still requires checking second-order residuals.

![Fig. 23-SVG2 InfoNCE lnK Ceiling and PSD Eigenvalue Truncation Geometry](../figures_en/svg/svg_ch23_infonce_psd.svg)

**Three Questions to Read Fig. 23-SVG2**: ① **Why do small batches miss high-MI acoustic detail?** The left panel shows the InfoNCE bound hard-capped at $\ln K$; at true MI $5.0\ \mathrm{nats}$, $K=32$ tops out at `3.47 nats` (`1.53 nats` blind gap), requiring $K\ge 149$; ② **How does eigenvalue truncation in right inset ① stop complex roots?** When $n<d$, zero eigenvalues of symmetric $\mathbf{M}$ drift to `~-4.3e-16`, crashing direct square roots into complex `NaN`; `eigvalsh` plus $\lambda_k^+=\max(\lambda_k,0)$ zeroes them safely; ③ **How does PSD cone projection in inset ② link to positive bias?** Truncation equals exact Frobenius projection $\mathbf{M}_+$ onto cone $\mathbb{S}_+^d$ (`n=5<d=12` gives `17.7858`), while joint concavity in Eq. `(23-34)` plus mean-variance terms guarantees $\mathbb{E}[\widehat{\mathrm{FAD}}]\ge \mathrm{FAD}_\infty$.

<details data-pdf-mode="open-compact"><summary>Proof Card and Counterexamples: InfoNCE Variational Bound, Negative Independent Counterexample, Bures-Wasserstein OT, and Finite-Sample FAD Bias (Eq. 23-24 to 23-34)</summary>

**(1) InfoNCE Bayes critic, self-contained Donsker–Varadhan proof, and CLAP gradient (Eq. `23-24`–`23-27`)**: Define batch loss and uniform-prior posterior:

$$\mathcal{L}_{\mathrm{InfoNCE}}(f; K) = -\mathbb{E}\!\left[\ln\frac{e^{f(a, t_1)}}{e^{f(a, t_1)} + \sum_{j=2}^{K} e^{f(a, t_j)}}\right] \tag{23-24}$$

$$P(\text{pos}=1 \mid a, t_{1:K}) = \frac{p(t_1\mid a)\prod_{j=2}^K p(t_j)}{\sum_{m=1}^K p(t_m\mid a)\prod_{j\ne m} p(t_j)} = \frac{\dfrac{p(t_1\mid a)}{p(t_1)}}{\sum_{m=1}^K \dfrac{p(t_m\mid a)}{p(t_m)}} \tag{23-25}$$

Hence the optimal critic satisfies $e^{f^*(a,t)}\propto\frac{p(a,t)}{p(a)p(t)}$. Under decoupled $Q$, $t_1,\dots,t_K$ are i.i.d. and independent of $a$, so exchangeability gives $\mathbb{E}_Q[e^g]=K\mathbb{E}_Q\bigl[\frac{e^{f(a,t_1)}}{\sum_j e^{f(a,t_j)}}\bigr]=\mathbb{E}_Q[1]=1$. For any integrable $h$ with $0<\mathbb{E}_Q[e^h]<\infty$, tilting $\mathrm{d}\tilde{Q}=\frac{e^h}{\mathbb{E}_Q[e^h]}\mathrm{d}Q$ gives $0\le D_{\mathrm{KL}}(P\|\tilde{Q})=D_{\mathrm{KL}}(P\|Q)-\mathbb{E}_P[h]+\ln\mathbb{E}_Q[e^h]$; setting $h=g$ proves Eq. `(23-26)`.

**Counterexample 5 (Negative lower bound under independence)**: Combining $\mathcal{L}_{\mathrm{InfoNCE}}\ge 0$ with Eq. `(23-26)` gives $\ln K-\mathcal{L}_{\mathrm{InfoNCE}}\le\min(I(A;T),\ln K)$; constant $f\equiv 0$ hits `0.0` (`verify_gate3.py` error `0.0`). Yet if $A\perp T$, $K=2$, both candidates are independent fair bits, and $f(a,t)=t$, the four equiprobable outcomes average $[2\ln 2+\ln(1+e)+\ln(1+e^{-1})]/4\approx 0.753204$, giving a **negative** bound **`-0.060057`**—only the optimal bound is guaranteed zero under independence. On unit hypersphere embeddings $\mathbf{u}_a,\mathbf{v}_{t_j}\in\mathbb{S}^{d-1}$ with temperature $T_{\mathrm{temp}}$, CLAP's gradient acts as a geometric pull–push force:

$$\frac{\partial \mathcal{L}_{\mathrm{InfoNCE}}}{\partial \mathbf{u}_a} = \frac{1}{T_{\mathrm{temp}}}\!\left(\sum_{j=1}^{K} p_{1j}\,\mathbf{v}_{t_j} - \mathbf{v}_{t_1}\right) \tag{23-27}$$

**(2) Gaussian 2-Wasserstein distance and Gelbrich lower bound (Eq. `23-28`–`23-31`)**: In 1D, monotone transport between $\mathcal{N}(\mu_r,\sigma_r^2)$ and $\mathcal{N}(\mu_g,\sigma_g^2)$ costs $(\mu_r-\mu_g)^2+(\sigma_r-\sigma_g)^2$. In $\mathbb{R}^d$, center $\tilde{\mathbf{x}}=\mathbf{x}-\boldsymbol{\mu}_r,\ \tilde{\mathbf{y}}=\mathbf{y}-\boldsymbol{\mu}_g$:

$$W_2^2(P_r, P_g) = \inf_{\gamma \in \Pi(P_r, P_g)} \mathbb{E}_{(\mathbf{x},\mathbf{y})\sim\gamma}\!\left[\|\mathbf{x} - \mathbf{y}\|_2^2\right] \tag{23-28}$$

$$W_2^2(P_r, P_g) = \|\boldsymbol{\mu}_r - \boldsymbol{\mu}_g\|_2^2 + \operatorname{Tr}(\boldsymbol{\Sigma}_r) + \operatorname{Tr}(\boldsymbol{\Sigma}_g) - 2\sup_{\mathbf{C}}\operatorname{Tr}(\mathbf{C}) \tag{23-29}$$

Assume first $\boldsymbol{\Sigma}_r,\boldsymbol{\Sigma}_g\succ\mathbf{0}$; joint covariance PSDness constrains cross-covariance $\mathbf{C}=\mathbb{E}[\tilde{\mathbf{x}}\tilde{\mathbf{y}}^\top]$ via Schur complement:

$$\begin{bmatrix} \boldsymbol{\Sigma}_r & \mathbf{C} \\ \mathbf{C}^\top & \boldsymbol{\Sigma}_g \end{bmatrix} \succeq \mathbf{0} \iff \boldsymbol{\Sigma}_g - \mathbf{C}^\top \boldsymbol{\Sigma}_r^{-1} \mathbf{C} \succeq \mathbf{0} \tag{23-30}$$

Setting $\mathbf{V}=\boldsymbol{\Sigma}_r^{-1/2}\mathbf{C}\boldsymbol{\Sigma}_g^{-1/2}$ ($\|\mathbf{V}\|_2\le 1$), taking SVD $\mathbf{A}=\boldsymbol{\Sigma}_g^{1/2}\boldsymbol{\Sigma}_r^{1/2}=\mathbf{P}\mathbf{S}\mathbf{Q}^\top$, and writing $\mathbf{W}=\mathbf{Q}^\top\mathbf{V}\mathbf{P}$ ($W_{ii}\le 1$) yields von Neumann's trace bound:

$$\operatorname{Tr}(\mathbf{C}) = \operatorname{Tr}\!\left(\boldsymbol{\Sigma}_r^{1/2}\mathbf{V}\boldsymbol{\Sigma}_g^{1/2}\right) = \operatorname{Tr}\!\left(\mathbf{V}\boldsymbol{\Sigma}_g^{1/2}\boldsymbol{\Sigma}_r^{1/2}\right) \le \bigl\|\boldsymbol{\Sigma}_g^{1/2}\boldsymbol{\Sigma}_r^{1/2}\bigr\|_* = \operatorname{Tr}\!\left(\bigl(\boldsymbol{\Sigma}_r^{1/2}\boldsymbol{\Sigma}_g\boldsymbol{\Sigma}_r^{1/2}\bigr)^{1/2}\right) \tag{23-31}$$

Choosing polar orthogonal $\mathbf{V}^*=\mathbf{Q}\mathbf{P}^\top$ and symmetric $\mathbf{B}=\boldsymbol{\Sigma}_r^{-1/2}(\boldsymbol{\Sigma}_r^{1/2}\boldsymbol{\Sigma}_g\boldsymbol{\Sigma}_r^{1/2})^{1/2}\boldsymbol{\Sigma}_r^{-1/2}$, linear Gaussian pushforward $\mathbf{T}^*(\mathbf{x})=\boldsymbol{\mu}_g+\mathbf{B}(\mathbf{x}-\boldsymbol{\mu}_r)$ achieves equality; taking $\boldsymbol{\Sigma}+\varepsilon\mathbf{I}$ as $\varepsilon\to 0^+$ extends Eq. `(23-32)` to rank-deficient covariances.

The diagonal check ($\boldsymbol{\mu}_r=[0,1,-0.5,0.2]^\top$, $\boldsymbol{\mu}_g=[0.5,0.2,-0.5,0.7]^\top$, $\boldsymbol{\lambda}_r=[1,4,9,0.25]$, $\boldsymbol{\lambda}_g=[4,1,16,0.25]$) equals $1.14+3.00=\mathbf{4.140000}$; full-rank symmetry and self-distance errors stay `< 1e-13` (`2.1e-14`–`7.1e-14`).

**(3) Finite-sample positive bias and two-sample anchor (Eq. `23-33`)**: Under independent groups, expected squared mean gap adds two variance terms:

$$\mathbb{E}\!\left[\|\hat{\boldsymbol{\mu}}_r - \hat{\boldsymbol{\mu}}_g\|_2^2\right] = \|\boldsymbol{\mu}_r - \boldsymbol{\mu}_g\|_2^2 + \frac{\operatorname{Tr}(\boldsymbol{\Sigma}_r)}{n_r} + \frac{\operatorname{Tr}(\boldsymbol{\Sigma}_g)}{n_g} \tag{23-33}$$

Because the PSD cone is convex, convex combinations of feasible block matrices stay feasible, making $\Phi(\mathbf{X},\mathbf{Y})=\sup_{\mathbf{C}}\operatorname{Tr}(\mathbf{C})$ jointly concave; Jensen's inequality gives Eq. `(23-34)` and proves $\mathbb{E}[\widehat{\mathrm{FAD}}]\ge \mathrm{FAD}_\infty$. **Counterexample 6 (Exact two-sample bias and extrapolation check)**: With 2 standard normal samples per group, mean expectation is `1`, sample std $S=|X_1-X_2|/\sqrt{2}$ has $\mathbb{E}S=\sqrt{2/\pi}$ and $\mathbb{E}S^2=1$, giving covariance term $2-4/\pi$ and exact total expectation $3-4/\pi$. Since concavity does not bound second-order remainders, $1/n$ linear extrapolation requires fixed dimension/ratio resampling checks on residuals and intercept stability.

</details>

> **Section Failure Boundary**: InfoNCE lower bounds are capped at $\ln K$, limiting resolution of fine acoustic detail in small batches; FAD assumes single multivariate Gaussians in embedding space and misses severe distortion on multimodal sets or when scoring `48 kHz` music with `16 kHz` VGGish features.

<a id="e23-03"></a>

#### E23-03: Proof & Degenerate-Limit Check (§23.3 · Machine Check `--exercise E23-03`)

**Problem**: A CLAP audio–text task has true mutual information $I(A;T) = 5.0\ \mathrm{nats}$, but training uses batch size $K = 32$. What is the hard ceiling on the InfoNCE lower bound $\ln K - \mathcal{L}_{\mathrm{InfoNCE}}$ imposed by candidate count?

<details>
<summary>Hint</summary>

Recall Eq. (23-26) $I(A; T) \ge \ln K - \mathcal{L}_{\mathrm{InfoNCE}}$ and note the nonnegative floor of multiclass cross-entropy $\mathcal{L}_{\mathrm{InfoNCE}}$.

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

## 23.4 First-Order Ambisonics (FOA) Active Intensity & $\mathrm{SO}(3)$ Rotation Equivariance

Aligned with [Chapter 18 §18.3](18_spatial-array-enhancement-bridge.md#sec-18-3) and our sister book *Microphone Array Signal Processing*, we adopt the right-handed 3D coordinate system: **front $+x$ (azimuth $\phi=0^\circ$), left $+y$ ($\phi=+90^\circ$, left positive), up $+z$ (elevation $\theta_{\mathrm{el}}=+90^\circ$, up positive)**. Below we derive AmbiX (ACN/SN3D) active sound intensity DOA, diffuseness bounds, $\mathrm{SO}(3)$ Wigner-D equivariance, and phase-drift attenuation.

<a name="sec-23-4-1"></a>

### 23.4.1 AmbiX Four-Channel Encoding, Active Intensity & Diffuseness Bounds

A single microphone collapses 3D soundfields into scalar pressure, discarding direction. **First-Order Ambisonics (FOA)** co-locates omnidirectional pressure $W_{\mathrm{FOA}}$ with three orthogonal figure-of-eight particle-velocity dipoles $(X,Y,Z)$. For a far-field unit direction $\vec{u}=[\cos\theta_{\mathrm{el}}\cos\phi,\; \cos\theta_{\mathrm{el}}\sin\phi,\; \sin\theta_{\mathrm{el}}]^\top\in\mathbb{S}^2$, ACN ordering $0,1,2,3$ stacks $[W_{\mathrm{FOA}}, Y, Z, X]^\top$:

$$\mathbf{b}_{\mathrm{FOA}}(k,\ell) = \begin{bmatrix} W_{\mathrm{FOA}}(k,\ell) \\ Y(k,\ell) \\ Z(k,\ell) \\ X(k,\ell) \end{bmatrix} = \begin{bmatrix} 1 \\ \cos\theta_{\mathrm{el}}\sin\phi \\ \sin\theta_{\mathrm{el}} \\ \cos\theta_{\mathrm{el}}\cos\phi \end{bmatrix} S(k,\ell) = \begin{bmatrix} 1 \\ u_y \\ u_z \\ u_x \end{bmatrix} S(k,\ell) \tag{23-35}$$

> **Symbol Key**: $\phi$ is azimuth ($0^\circ$ front, left positive); $\theta_{\mathrm{el}}$ is elevation ($0^\circ$ horizontal, up positive); $S(k,\ell)$ is complex STFT source spectrum; $\vec{u}=[u_x,u_y,u_z]^\top$ is unit arrival direction; $W_{\mathrm{FOA}}$ and $[X,Y,Z]^\top$ use SN3D semi-normalization (peak gain `1`).

By the linearized Euler momentum equation, far-field plane-wave pressure $W_{\mathrm{FOA}}$ and normalized particle velocity $\vec{V}=[X,Y,Z]^\top$ are strictly in phase. Under SN3D normalization (unconverted FuMa $W_{\mathrm{FuMa}}=W_{\mathrm{FOA}}/\sqrt{2}$ breaks the energy bound below), define **active sound intensity** $\vec{I}_a$ and total energy density $E$:

$$\vec{I}_a(k,\ell) = \operatorname{Re}\!\left\{W_{\mathrm{FOA}}^*(k,\ell)\,\vec{V}(k,\ell)\right\} = \operatorname{Re}\!\left\{W_{\mathrm{FOA}}^*\begin{bmatrix} X \\ Y \\ Z \end{bmatrix}\right\}, \qquad E(k,\ell) = \frac{1}{2}\!\left(\lvert W_{\mathrm{FOA}}\rvert^2 + \|\vec{V}\|_2^2\right) \tag{23-36}$$

> **Symbol Key**: $W_{\mathrm{FOA}}^*$ is complex conjugate pressure; $\vec{V}=[X,Y,Z]^\top$ is normalized particle velocity; $\vec{I}_a\in\mathbb{R}^3$ points along active energy flow; $E\ge 0$ is local total acoustic energy density.

Averaging intensity and energy across time–frequency bins yields dimensionless **soundfield diffuseness** $\psi$:

$$\psi = 1 - \frac{\|\mathbb{E}[\vec{I}_a]\|_2}{\mathbb{E}[E]} \in [0, 1] \tag{23-38}$$

> **Symbol Key**: $\psi\in[0,1]$ quantifies isotropic reverberation ($\psi=0$ single free-field plane wave; $\psi=1$ six orthogonal isotropic waves). At $(\phi=37^\circ, \theta_{\mathrm{el}}=22^\circ)$, `verify_gate3.py` records free-field DOA error **`3.55e-15°`**, free-field diffuseness **`0.0`**, and diffuse-field diffuseness **`1.0`**.

<a id="sec-23-4-3"></a>
<a id="sec-23-4-4"></a>

<a name="sec-23-4-2"></a>

### 23.4.2 $\mathrm{SO}(3)$ Rotation Equivariance, Phase Degradation & Geometric Walkthrough

Intuitively, a horizontal source ($\theta_{\mathrm{el}}=0^\circ$) straight ahead ($\phi=0^\circ$) encodes to $[1,0,0,1]^\top S$, and rotating $+90^\circ$ left moves it cleanly to $[1,1,0,0]^\top S$: $W_{\mathrm{FOA}}$ and $Z$ stay invariant while energy shifts from $X$ to $Y$. For any 3D rotation $\mathbf{R}\in\mathrm{SO}(3)$ ($\mathbf{R}^\top\mathbf{R}=\mathbf{I}_3, \det\mathbf{R}=+1$), rotating the physical source then encoding equals encoding then multiplying by block-diagonal $\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R})$, making active intensity strictly covariant with conserved norm:

$$\vec{I}_a' = \operatorname{Re}\!\left\{W_{\mathrm{FOA}}^* (\mathbf{R}\vec{V})\right\} = \mathbf{R}\,\vec{I}_a, \qquad \|\vec{I}_a'\|_2 = \sqrt{\vec{I}_a^\top \mathbf{R}^\top \mathbf{R}\vec{I}_a} = \|\vec{I}_a\|_2 \tag{23-41}$$

> **Symbol Key**: $\mathbf{R}\in\mathrm{SO}(3)$ is a right-handed 3D rotation matrix; $\vec{I}_a'$ is rotated active intensity. On arbitrary Euler angles $(48^\circ,-27^\circ,63^\circ)$, `verify_gate3.py` confirms orthogonality/equivariance error **`<= 4.5e-16`**, determinant **`1.0`**, intensity covariance error **`< 1.5e-16`**, and norm conservation error **`<= 1.2e-16`**.

If an ordinary phase-unaware codec compresses the four channels independently and introduces relative phase drift $\Delta\phi_c$ on axis $c\in\{x,y,z\}$ against $W_{\mathrm{FOA}}$, reconstructed active intensity attenuates by a cosine factor:

$$\hat{I}_{a,c} = \operatorname{Re}\!\left\{W_{\mathrm{FOA}}^*\, u_c\, S\, e^{\mathrm{j}\Delta\phi_c}\right\} = \lvert S\rvert^2\, u_c \cos(\Delta\phi_c), \qquad c \in \{x, y, z\} \tag{23-42}$$

> **Symbol Key**: $\Delta\phi_c$ is dipole-$c$ phase error relative to $W_{\mathrm{FOA}}$; $\hat{I}_{a,c}$ is reconstructed intensity along axis $c$. At $\pm\pi/2$ localization collapses to zero; beyond $\pi/2$ it mirror-flips. Downmixing to mono (zeroing $Y,Z,X$) forces $\|\vec{I}_a^{\mathrm{mono}}\|_2=\mathbf{0.0}$ and $\psi=1.0$.

![Fig. 23-SVG3 FOA Spherical-Harmonic Polarity and SO(3) Rotation Equivariance Commutative Diagram](../figures_en/svg/svg_ch23_foa_so3.svg)

**Three Questions to Read Fig. 23-SVG3**: ① **How do four channels break front–back confusion in one frame?** The left panel displays monopole $W_{\mathrm{FOA}}$ and three dipoles $(Y,Z,X)$ encoding $(\phi,\theta_{\mathrm{el}})$: multiplying by $W_{\mathrm{FOA}}^*$ flips sign between $+x$ and $-x$; ② **How does the right panel show $\mathrm{SO}(3)$ equivariance?** Rotating the source $+90^\circ$ around $Z$ then encoding hits the same vector as encoding then applying $\operatorname{diag}(1,\mathbf{P}_{\mathrm{ACN}}\mathbf{R}\mathbf{P}_{\mathrm{ACN}}^\top)$ (error $\le 4.5\times 10^{-16}$), obeying homomorphism $\mathbf{D}^{(1)}(\mathbf{R}_1\mathbf{R}_2)$; ③ **Why does independent per-channel compression fail?** Eq. `(23-42)` scales intensity by $\cos(\Delta\phi_c)$ (zero at $\pm 90^\circ$), requiring joint phase-preserving quantization.

<details data-pdf-mode="open-compact"><summary>Proof Card and Counterexamples: Diffuseness Energy Bound, Wigner-D Equivariance, FuMa Conversion, and Norm-Preserving Non-Equivariant Counterexample (Eq. 23-37 to 23-44)</summary>

**(1) Active intensity energy bound and two physical limits (Eq. `23-37`)**: Combining real-part norm bound, homogeneity, and AM-GM pointwise:

$$\|\vec{I}_a\|_2 = \left\|\operatorname{Re}\!\left\{W_{\mathrm{FOA}}^*\vec{V}\right\}\right\|_2 \le \lvert W_{\mathrm{FOA}}\rvert\,\|\vec{V}\|_2 \le \frac{1}{2}\!\left(\lvert W_{\mathrm{FOA}}\rvert^2 + \|\vec{V}\|_2^2\right) = E \tag{23-37}$$

Averaging and applying the triangle inequality $\|\mathbb{E}[\vec{I}_a]\|_2\le\mathbb{E}[\|\vec{I}_a\|_2]\le\mathbb{E}[E]$ proves $\psi\in[0,1]$ in Eq. `(23-38)` whenever average energy is positive and finite. A single free-field plane wave in Eq. `(23-35)` yields $\vec{I}_a=|S|^2\vec{u}, E=|S|^2 \Rightarrow \psi=0$, recovering exact $\hat{\phi}=\operatorname{atan2}(\hat{u}_y,\hat{u}_x)$ and $\hat{\theta}_{\mathrm{el}}=\arcsin(\hat{u}_z)$ (matching Ch 18 $\operatorname{atan2}(I_z,\sqrt{I_x^2+I_y^2})$). Six uncorrelated equal-energy waves along $\pm x,\pm y,\pm z$ cancel dipole cross-terms, giving $\mathbb{E}[\vec{I}_a]=\mathbf{0}$ and $\psi=1$.

**(2) First-order Wigner-D permutation conjugation and equivariance proof (Eq. `23-39`–`23-40`)**: Define the even cyclic permutation matrix $\mathbf{P}_{\mathrm{ACN}}$ ($\det\mathbf{P}_{\mathrm{ACN}}=+1$) mapping Cartesian $[X,Y,Z]^\top$ to ACN $[Y,Z,X]^\top$:

$$\begin{aligned}
\mathbf{P}_{\mathrm{ACN}} &= \begin{bmatrix} 0 & 1 & 0 \\ 0 & 0 & 1 \\ 1 & 0 & 0 \end{bmatrix}, \qquad \mathbf{D}^{(1)}(\mathbf{R}) = \mathbf{P}_{\mathrm{ACN}}\,\mathbf{R}\,\mathbf{P}_{\mathrm{ACN}}^\top \in \mathrm{SO}(3), \\
\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R}) &= \begin{bmatrix} 1 & \mathbf{0}^\top \\ \mathbf{0} & \mathbf{D}^{(1)}(\mathbf{R}) \end{bmatrix} \in \mathrm{SO}(4)
\end{aligned} \tag{23-39}$$

It satisfies group homomorphism $\mathbf{D}^{(1)}(\mathbf{R}_1\mathbf{R}_2)=\mathbf{D}^{(1)}(\mathbf{R}_1)\mathbf{D}^{(1)}(\mathbf{R}_2)$, matching Ch 18 Eq. `(18-21)`. Direct multiplication proves equivariance:

$$\begin{aligned}
\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R})\,\mathbf{b}_{\mathrm{FOA}}(\vec{u})
&= \begin{bmatrix} 1 & \mathbf{0}^\top \\ \mathbf{0} & \mathbf{P}_{\mathrm{ACN}}\mathbf{R}\mathbf{P}_{\mathrm{ACN}}^\top \end{bmatrix}
\begin{bmatrix} 1 \\ \mathbf{P}_{\mathrm{ACN}}\vec{u} \end{bmatrix} S
= \begin{bmatrix} 1 \\ \mathbf{P}_{\mathrm{ACN}}\mathbf{R}(\mathbf{P}_{\mathrm{ACN}}^\top \mathbf{P}_{\mathrm{ACN}})\vec{u} \end{bmatrix} S \\
&= \begin{bmatrix} 1 \\ \mathbf{P}_{\mathrm{ACN}}(\mathbf{R}\vec{u}) \end{bmatrix} S
= \mathbf{b}_{\mathrm{FOA}}(\mathbf{R}\vec{u}).
\end{aligned} \tag{23-40}$$

Because $\mathbf{R}$ is real, it commutes with $\operatorname{Re}\{\cdot\}$, establishing Eq. `(23-41)`.

**(3) FuMa-to-AmbiX conversion, HOA extension, and norm-preserving counterexample (Eq. `23-43`–`23-44`)**: Converting legacy Furse–Malham recordings ($W_{\mathrm{FuMa}}=W_{\mathrm{FOA}}/\sqrt{2}$, order $[W_{\mathrm{FuMa}},X,Y,Z]^\top$) to AmbiX requires:

$$\mathbf{b}_{\mathrm{AmbiX}} = \begin{bmatrix} W_{\mathrm{FOA}} \\ Y \\ Z \\ X \end{bmatrix} = \begin{bmatrix}
\sqrt{2} & 0 & 0 & 0 \\
0 & 0 & 1 & 0 \\
0 & 0 & 0 & 1 \\
0 & 1 & 0 & 0
\end{bmatrix}
\begin{bmatrix} W_{\mathrm{FuMa}} \\ X \\ Y \\ Z \end{bmatrix} = \mathbf{T}_{\mathrm{FuMa}\to\mathrm{AmbiX}}\,\mathbf{b}_{\mathrm{FuMa}} \tag{23-43}$$

For order-$N$ Higher-Order Ambisonics (HOA, $(N+1)^2$ channels), spherical-harmonic orders never mix under rotation, preserving block-diagonal Wigner-D form:

$$\mathbf{D}_{\mathrm{HOA}}^{(N)}(\mathbf{R}) = \operatorname{diag}\!\Big(1,\; \mathbf{D}^{(1)}(\mathbf{R}),\; \mathbf{D}^{(2)}(\mathbf{R}),\; \dots,\; \mathbf{D}^{(N)}(\mathbf{R})\Big) \in \mathrm{SO}\!\bigl((N+1)^2\bigr) \tag{23-44}$$

**Counterexample 7 (Orderwise norm preservation does not imply equivariance)**: Equivariance requires $F(D(R)x)=D(R)F(x)$ for every rotation. On Cartesian dipoles, $F=\operatorname{diag}(1,-1,-1)$ preserves norms everywhere, yet for a $+90^\circ$ rotation $R$ around $z$, $FR\mathbf{e}_x=-\mathbf{e}_y$ while $RF\mathbf{e}_x=+\mathbf{e}_y$ (same norm `1`, opposite sign). Always verify equivariance componentwise.

</details>

> **Section Failure Boundary**: In near-field sources or strong early reflections, pressure and velocity develop quadrature phase shifts, giving nonzero reactive intensity $\vec{I}_r=\operatorname{Im}\{W_{\mathrm{FOA}}^*\vec{V}\}$ that biases single-frame DOA; combine diffuseness gating or multi-frame HOA modeling.

<a id="e23-04"></a>

#### E23-04: Proof & Degenerate-Limit Check (§23.4 · Machine Check `--exercise E23-04`)

**Problem**: An ordinary audio codec compresses FOA channels independently and introduces a $120^\circ$ ($2\pi/3$) phase lag on $X$ relative to $W_{\mathrm{FOA}}$. Where is a source located straight ahead ($+x$) localized after reconstruction?

<details>
<summary>Hint</summary>

FOA direction is determined by active intensity $\vec{I}_a \propto \operatorname{Re}(W_{\mathrm{FOA}}^* \cdot [X, Y, Z]^\top)$ in Eq. (23-42); the sign of $\cos(\Delta\phi_x)$ governs front vs. back.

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

## 23.5 G/G/1 Kingman Queueing Tail Latency & Continuous-Time Markov Turn Hazards

This section derives heavy-traffic latency divergence, Kolmogorov conservation laws, and competing-risk pause hazards supporting full-duplex turn dynamics ([Chapter 9](09_full-duplex-dialogue.md)) and concurrent voice agent serving ([Chapter 10](10_voice-agent-engineering.md)).

<a id="sec-23-5-2"></a>
<a id="sec-23-5-3"></a>

<a name="sec-23-5-1"></a>

### 23.5.1 Kingman Heavy-Traffic Law, Four-State CTMC Evolution & Competing Pause Risks

For a single real-time inference server with i.i.d. mutually independent inter-arrival and service times (mean service $\mathbb{E}[S]=1/\mu$, arrival rate $\lambda$, utilization $\rho_{\mathrm{util}}=\lambda\mathbb{E}[S]<1$), Lindley's recursion plus heavy-traffic and Poisson-arrival calibration yields **Kingman's approximation** (exact **M/G/1 Pollaczek–Khinchine** when $c_a^2=1$) and **Little's Law**:

$$W_q^{\mathrm{Kingman}} \approx \frac{\rho_{\mathrm{util}}}{1 - \rho_{\mathrm{util}}}\cdot\frac{c_a^2 + c_s^2}{2}\cdot\mathbb{E}[S], \qquad L_q = \lambda\, W_q \tag{23-47}$$

> **Symbol Key**: $W_q$ is mean queueing wait; $\rho_{\mathrm{util}}<1$ is server utilization; $c_a^2,c_s^2$ are squared coefficients of variation of inter-arrival and service times; $L_q$ is mean queue length. At $\mathbb{E}[S]=20\ \mathrm{ms}$: ① for $\rho_{\mathrm{util}}=0.8$, M/M/1 ($c_a^2=c_s^2=1$) is exactly **`80.0 ms`**, cutting service jitter to $c_s^2=0.25$ lowers wait to `50 ms`, and deterministic M/D/1 ($c_s^2=0$) halves it to **`40.0 ms`**; ② pushing utilization from `0.50` to `0.95` ($\lambda: 25\to 47.5\ \mathrm{req/s}$) spikes M/M/1 wait from `20 ms` to `380 ms` (**`19.0×`**), raising system occupancy $\lambda(W_q+\mathbb{E}[S])$ from `1` to `19`.

In continuous-time full-duplex dialogue over $\mathcal{S}=\{\mathrm{SILENCE},\,\mathrm{USER},\,\mathrm{SYSTEM},\,\mathrm{OVERLAP}\}$, transition matrix $\mathbf{P}(t)$ is uniquely determined by rate generator $\mathbf{Q}_{\mathrm{ctmc}}$ (nonnegative off-diagonals, zero row sums) via the **Kolmogorov forward equation**:

$$\frac{\mathrm{d}\mathbf{P}(t)}{\mathrm{d}t} = \mathbf{P}(t)\mathbf{Q}_{\mathrm{ctmc}}, \qquad \mathbf{P}(0) = \mathbf{I} \quad\Longrightarrow\quad \mathbf{P}(t) = \exp(t\mathbf{Q}_{\mathrm{ctmc}}) = \sum_{k=0}^{\infty}\frac{t^k}{k!}\mathbf{Q}_{\mathrm{ctmc}}^k \tag{23-48}$$

> **Symbol Key**: $P_{ij}(t)=P(X_t=j\mid X_0=i)$ is the duration-$t$ transition probability; $\mathbf{Q}_{\mathrm{ctmc}}\in\mathbb{R}^{4\times 4}$ is the instantaneous hazard generator. For the proof card's four-state generator (overlap yielding rate $3.5\ \mathrm{s}^{-1}$ far exceeding grab rate $1.3\ \mathrm{s}^{-1}$), the unique stationary distribution is **`[0.2912, 0.3606, 0.2629, 0.0853]`** (only `8.53%` double-talk).

After the user pauses at $t=0$, let cause-specific hazards for user resumption and system take-over be $\lambda_{\mathrm{usr}}(t)$ and $\lambda_{\mathrm{sys}}(t)$ (zero probability of exact simultaneous onset; divergent total integral). Silence survival $S(t)$ and unbounded system-win probability satisfy:

$$S(t) = \exp\!\left(-\int_0^t \bigl(\lambda_{\mathrm{usr}}(u) + \lambda_{\mathrm{sys}}(u)\bigr)\,\mathrm{d}u\right), \qquad P(\text{sys wins}) = \int_0^{\infty} \lambda_{\mathrm{sys}}(t)\,S(t)\,\mathrm{d}t \tag{23-50}$$

> **Symbol Key**: $S(t)$ is probability that silence persists through $t$; $P(\text{sys wins})$ is probability the system speaks first. For constant rates $\lambda_{\mathrm{usr}}=1.2\ \mathrm{s}^{-1}, \lambda_{\mathrm{sys}}=2.8\ \mathrm{s}^{-1}$, unbounded system win probability is $2.8/4=\mathbf{0.7}$; inside a `250 ms` window, silence survival is $S(0.25)=e^{-1}\approx\mathbf{0.367879}$ and within-window system take-over probability is $0.7(1-e^{-1})\approx\mathbf{0.442484}$.

![Fig. 86 G/G/1 Kingman Heavy-Traffic Tail Latency Divergence and Four-State Turn-Taking CTMC Evolution](../figures_en/fig86_appc_ctmc_gg1_tail_latency.png)

**Three-Step Guide to Fig. 86**: ① **Watch the `ρ > 0.80` cliff and `19.0×` callout in Panel `(a)`**: blue M/M/1 mean wait surges **`19.0×`** (`20 → 380 ms`) from `0.50` to `0.95` utilization, while red Lindley-simulated $p_{99}$ hugs the vertical asymptote; ② **Compare service-jitter impact**: at $\rho_{\mathrm{util}}=0.8$, M/M/1 is `80 ms`, deterministic M/D/1 is `40 ms`, and high-jitter $c_a^2=c_s^2=2$ hits `160 ms` (`2×` M/M/1); ③ **Separate the two models overlaid in Panel `(b)`**: four solid curves trace Eq. `(23-49)` (allowing re-entry into silence), whereas dashed rust tracks Eq. `(23-50)` first-exit survival under distinct rates (red dot `0.368`; within-window system win `~44.25%`).

<details data-pdf-mode="open-compact"><summary>Proof Card and Extensions: Lindley Idle Cancellation, Kingman Calibration, CTMC Conservation, Weibull Hazards, and Fenton-Wilkinson Convolution (Eq. 23-45 to 23-52)</summary>

**(1) Lindley recursion, idle-time orthogonality, and Kingman calibration (Eq. `23-45`–`23-46`)**: With inter-arrival $A_n$, service $S_n$, and net step $U_n=S_n-A_{n+1}$ (mean $\mathbb{E}[U]=\mathbb{E}[S]\,(1-1/\rho_{\mathrm{util}})<0$, variance $\sigma_U^2=\operatorname{Var}(S)+\operatorname{Var}(A)$), waiting time obeys:

$$W_{n+1} = \max\!\bigl(0,\; W_n + S_n - A_{n+1}\bigr) \tag{23-45}$$

Introduce idle time $I_n=\max(0,-(W_n+U_n))$, so $W_{n+1}-I_n=W_n+U_n$ with mutual exclusion $W_{n+1}I_n\equiv 0$. Squaring and taking steady-state expectations ($\mathbb{E}[W^2]<\infty$, $W_n\perp U_n$):

$$\begin{aligned}
\mathbb{E}[W^2] + \mathbb{E}[I^2]
&= \mathbb{E}[W^2] + 2\,\mathbb{E}[W]\,\mathbb{E}[U] + \mathbb{E}[U^2] \\
\Longrightarrow\quad \mathbb{E}[W] &= \frac{\mathbb{E}[U^2] - \mathbb{E}[I^2]}{-2\,\mathbb{E}[U]} = \frac{\sigma_U^2 + (\mathbb{E}[U])^2 - \mathbb{E}[I^2]}{2\,(1/\lambda - \mathbb{E}[S])}.
\end{aligned} \tag{23-46}$$

**Why calibrate $c_a^2/\rho_{\mathrm{util}}$ to $\rho_{\mathrm{util}}\,c_a^2$?** Simply dropping $(\mathbb{E}[U])^2-\mathbb{E}[I^2]$ with $\sigma_U^2=(c_s^2+c_a^2/\rho_{\mathrm{util}}^2)\mathbb{E}[S]^2$ yields $\frac{\rho_{\mathrm{util}}c_s^2+c_a^2/\rho_{\mathrm{util}}}{2(1-\rho_{\mathrm{util}})}\mathbb{E}[S]$.

Kingman calibrates this to Eq. `(23-47)` for two strict reasons: first, $1/\rho_{\mathrm{util}}$ and $\rho_{\mathrm{util}}$ agree asymptotically as $\rho_{\mathrm{util}}\to 1^-$; second, under Poisson arrivals ($c_a^2=1$), memorylessness gives $I\mid\{I>0\}\sim\mathrm{Exp}(\lambda)$ with $P(I>0)=1-\rho_{\mathrm{util}}$, so $\mathbb{E}[I^2]=2(1-\rho_{\mathrm{util}})/\lambda^2$ reduces the numerator to $(c_s^2+1)\mathbb{E}[S]^2$, recovering exact M/G/1 Pollaczek–Khinchine across all $\rho_{\mathrm{util}}\in(0,1)$.

**(2) Three CTMC conservation laws and four-state generator check (Eq. `23-49`)**: ① **Nonnegativity and unit row sums**: choosing $\gamma\ge\max_i|Q_{ii}|$ writes uniformization $\mathbf{Q}_{\mathrm{ctmc}}=\mathbf{M}-\gamma\mathbf{I}$ ($\mathbf{M}\ge\mathbf{0}$), giving $\mathbf{P}(t)=e^{-\gamma t}\exp(t\mathbf{M})\ge\mathbf{0}$ and $\mathbf{Q}_{\mathrm{ctmc}}\mathbf{1}=\mathbf{0}\Rightarrow\mathbf{P}(t)\mathbf{1}=\mathbf{1}$; ② **Chapman–Kolmogorov semigroup**: $t_1\mathbf{Q}_{\mathrm{ctmc}}$ and $t_2\mathbf{Q}_{\mathrm{ctmc}}$ commute, so $\mathbf{P}(t_1)\mathbf{P}(t_2)=\mathbf{P}(t_1+t_2)$.

③ **Ergodic convergence**: continuous-time chains are automatically aperiodic, so finite irreducible chains converge to unique stationary $\boldsymbol{\pi}^\top\mathbf{Q}_{\mathrm{ctmc}}=\mathbf{0}$ with $\mathbf{P}(t)\to\mathbf{1}\boldsymbol{\pi}^\top$. The four-state generator in `verify_gate3.py` ($\mathrm{s}^{-1}$) is:

$$\mathbf{Q}_{\mathrm{ctmc}} = \begin{bmatrix}
-3.0 & 1.8 & 1.2 & 0.0 \\
1.5 & -2.5 & 0.4 & 0.6 \\
1.2 & 0.3 & -2.3 & 0.8 \\
0.2 & 3.5 & 1.3 & -5.0
\end{bmatrix} \tag{23-49}$$

Numerical verification yields row-sum error **`2.22e-16`**, conservation error **`1.44e-15`**, semigroup error **`1.50e-15`**, stationarity residual **`1.43e-16`**, and ergodic error **`1.89e-15`**.

**(3) Non-homogeneous Weibull pause hazard and Fenton–Wilkinson tail convolution (Eq. `23-51`–`23-52`)**: To move beyond memoryless exponential dwells and model low take-over during `<150 ms` breath pauses followed by decisive take-over past `300 ms`, use shape-$k>1$, scale-$\eta>0$ Weibull hazards ($k=1$ reduces to constant exponential; $k=2$ yields linear Rayleigh hazard):

$$\lambda_{\mathrm{sys}}(t) = \frac{k}{\eta}\left(\frac{t}{\eta}\right)^{k-1}, \qquad S_{\mathrm{sys}}(t) = \exp\!\left(-\int_0^t \lambda_{\mathrm{sys}}(u)\,\mathrm{d}u\right) = \exp\!\left(-\left(\frac{t}{\eta}\right)^{k}\right) \tag{23-51}$$

For $M$ independent serial lognormal stages $L_m\sim\mathrm{LogNormal}(\mu_m,\sigma_m^2)$ in [Chapter 10](10_voice-agent-engineering.md) and [Appendix B](22_appendix-guide.md) `E22-10`, Fenton–Wilkinson two-moment matching ($\mu_{\mathrm{eff}}=\ln M_1-\sigma_{\mathrm{eff}}^2/2$, $z_{0.95}=\Phi^{-1}(0.95)\approx 1.6449$) approximates end-to-end $p95$:

$$\begin{aligned}
M_1 &= \sum_{m=1}^{M} e^{\mu_m + \sigma_m^2 / 2}, \qquad
V_{\mathrm{tot}} = \sum_{m=1}^{M} \bigl(e^{\sigma_m^2} - 1\bigr) e^{2\mu_m + \sigma_m^2}, \\
\sigma_{\mathrm{eff}}^2 &= \ln\!\left(1 + \frac{V_{\mathrm{tot}}}{M_1^2}\right), \qquad
L_{\mathrm{V2V}}^{(p95)} \approx \frac{M_1}{\sqrt{1 + V_{\mathrm{tot}}/M_1^2}}\,\exp\!\left(1.6449\,\sigma_{\mathrm{eff}}\right).
\end{aligned} \tag{23-52}$$

</details>

> **Section Failure Boundary**: Kingman's approximation can underestimate jitter at very low loads or under correlated bursty arrivals; homogeneous constant-rate CTMCs assume memoryless pauses, whereas human turn-taking requires neural time-varying hazards plugged into non-homogeneous Eq. `(23-50)`.

<a id="e23-05"></a>

#### E23-05: Proof & Degenerate-Limit Check (§23.5 · Machine Check `--exercise E23-05`)

**Problem**: A streaming vocoder has mean service time $\mathbb{E}[S] = 20\ \mathrm{ms}$ under Poisson arrivals ($c_a^2 = 1$) at utilization $\rho_{\mathrm{util}} = 0.75$. Holding mean service constant, enabling CUDA Graph lowers service jitter from exponential ($c_s^2 = 1$) to deterministic ($c_s^2 = 0$). What is the new mean queueing wait $W_q$? (Note: the script additionally verifies $\rho_{\mathrm{util}}=0.8$, giving `80 ms` vs. `40 ms`; solve here for the stated $\rho_{\mathrm{util}}=0.75$.)

<details>
<summary>Hint</summary>

Apply the Pollaczek–Khinchine waiting law in Eq. (23-47) with Poisson $c_a^2 = 1$, comparing $c_s^2 = 1$ (M/M/1) against $c_s^2 = 0$ (M/D/1).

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

## 23.6 Second-Order Hessian Trace $\operatorname{Tr}(\mathbf{H}_l)$ Perturbation & KKT Optimal Bit Allocation

This section proves the second-order Hessian perturbation law, heavy-tail kurtosis 4-bit SQNR collapse, closed-form KKT bit allocation, exhaustive budget-feasible discrete solutions, and SmoothQuant channel equalization supporting [Chapter 14](14_streaming-serving-edge.md)'s three-subsystem heterogeneous quantization rule.

<a id="sec-23-6-3"></a>

<a name="sec-23-6-1"></a>

### 23.6.1 Hessian-Trace Expectation Theorem, Closed-Form KKT Law & Four Feasible Discrete Solutions

Near a converged minimum (vanishing gradient, local Hessian $\mathbf{H}_l\succeq\mathbf{0}$), vocoder tail layers sit inside razor-thin valleys where tiny weight noise spikes loss, whereas the LLM backbone sits inside a broad basin tolerant of coarse grids. Under Bennett's high-resolution independent-error assumption (typically $B_l\ge 4$), uniform quantization with step $\Delta_l$ adds second-order expected loss proportional to step squared times Hessian trace:

$$\begin{aligned}
\mathbb{E}[\Delta\mathcal{L}_l]
&= \frac{1}{2}\,\operatorname{Tr}\!\left(\mathbf{H}_l\,\mathbb{E}\!\left[\Delta\mathbf{w}_l \Delta\mathbf{w}_l^\top\right]\right)
= \frac{1}{2}\,\operatorname{Tr}\!\left(\mathbf{H}_l \cdot \frac{\Delta_l^2}{12}\,\mathbf{I}_{N_l}\right) \\
&= \frac{\Delta_l^2}{24}\,\operatorname{Tr}(\mathbf{H}_l).
\end{aligned} \tag{23-54}$$

> **Symbol Key**: $\Delta\mathbf{w}_l=\widehat{\mathbf{w}}_l-\mathbf{w}_l^*$ is layer-$l$ quantization error; $\mathbf{H}_l=\nabla_{\mathbf{w}_l}^2\mathcal{L}(\mathbf{w}^*)$ is its Hessian (replaced by Gauss–Newton/Fisher at saddles); $\Delta_l$ is step size; $N_l$ is parameter count. On a 12D coupled positive-definite Hessian ($\Delta=0.05$, 20,000 draws), theory **`0.017503`** matches Monte Carlo **`0.017531`** to **`0.161%`**.

Define subsystem sensitivity $c_l=\frac{1}{24}\operatorname{Tr}(\mathbf{H}_l)R_l^2$ ($R_l=2x_{\max,l}$) and per-parameter density $\rho_l=c_l/N_l$. Under average bit budget $\bar{B}$ across $N_{\mathrm{tot}}=\sum_l N_l$ parameters, strict convexity gives the unique global continuous KKT optimum:

$$B_l^* = \bar{B} + \frac{1}{2}\log_2\!\left(\frac{\rho_l}{\prod_{m=1}^{L} \rho_m^{N_m / N_{\mathrm{tot}}}}\right) \tag{23-59}$$

> **Symbol Key**: $B_l^*$ is continuous optimal bit width for subsystem $l$; $\bar{B}$ is global average budget; the denominator is the parameter-weighted geometric mean of sensitivities. Subtracting two subsystems yields the **Golden Engineering Rule**: $B_a^*-B_b^*=\frac{1}{2}\log_2(\rho_a/\rho_b)$—**every `16×` jump in sensitivity earns `+2.0000 bit`** and `4096×` earns `+6.0000 bit` (`5.8856 → 7.8856 → 11.8856` below; equal sensitivities collapse to uniform bits).

**From continuous KKT optimum to budget-feasible discrete deployments (4 verified solutions)**: For LLM backbone, audio encoder, and vocoder tail with `[7000, 300, 40]` million parameters and unit sensitivities `[1, 16, 4096]`, a `6.0 bit` average sets total budget **`44,040`** Mbit. Continuous KKT `[5.8856, 7.8856, 11.8856]` cuts proxy loss $\sum_l c_l 4^{-B_l}$ by **`20.42×`**, whereas naive ceiling rounding `[6, 8, 12]` and `[6, 8, 16]` overshoot the budget by `840` and `1,000` Mbit and are infeasible. Enforcing strict budget $\le 44{,}040$ Mbit and the encoder $\ge 8\ \mathrm{bit}$ heavy-tail guardrail yields **4 verified budget-feasible discrete tiers**:

| Tier Classification | Bit Widths (Backbone, Encoder, Vocoder Tail) | Mbit | Proxy Loss | Reduction vs. Uniform | Budget Status & Deployment Role |
|---|---|---:|---:|---:|---|
| Uniform baseline | `[6, 6, 6]` | `44,040` | `42.8809` | `1.00×` | Strictly feasible (reference baseline) |
| Continuous KKT optimum | `[5.8856, 7.8856, 11.8856]` | `44,040` | `2.1001` | `20.42×` | Continuous relaxation lower bound |
| **Intra-layer mixed (Feasible 1)** | **`[5.875, 8, 12]`** | **`44,005`** | **`2.4329`** | **`17.63×`** | Strictly feasible (`35` spare; backbone `7/8` 6b + `1/8` 5b, exact convex combo) |
| **Recommended hardware tier (Feasible 2)** | **`[5, 8, 16]`** | **`38,040`** | **`6.9092`** | **`6.21×`** | Strictly feasible (`6,000` spare; native `5b + INT8 + FP16`) |
| **Compact integer tier (Feasible 3)** | `[5, 8, 12]` | `37,880` | `6.9189` | `6.20×` | Strictly feasible (`6,160` spare; needs non-standard 12-bit packing) |
| **Zero-custom-kernel tier (Feasible 4)** | `[4, 8, 16]` | `31,040` | `27.4170` | `1.56×` | Strictly feasible (`29.5%` VRAM saved; standard `W4A16+INT8+FP16`) |
| Elementwise ceiling (excluded) | `[6, 8, 12]` | `44,880` | `1.7920` | — | **Exceeds budget by `840` (infeasible)** |
| Discrete reference (excluded) | `[6, 8, 16]` | `45,040` | `1.7823` | — | **Exceeds budget by `1,000` (infeasible)** |

> **Discrete Selection Red Line**: These figures reflect the second-order proxy model and must be validated on real hardware and listening tests. Because $4^{-B}$ is strictly convex, mixed-layer `[5.875, 8, 12]` must evaluate the backbone by convex combination $\frac{7}{8}4^{-6}+\frac{1}{8}4^{-5}$—never by plugging average bit width into $4^{-5.875}$—yielding exact proxy loss $7000(\frac{7}{8}4^{-6}+\frac{1}{8}4^{-5})+4800\cdot 4^{-8}+163840\cdot 4^{-12}=2.3499+0.0830=\mathbf{2.4329}$ (**`17.63×`** reduction). Within the encoder $\ge 8\ \mathrm{bit}$ set, `[5, 16, 16]` (`40,440` Mbit) reduces loss by only `1.06%` over `[5, 8, 16]` while spending `2,400` extra Mbit. Choose **`[5, 8, 16]`** (`6.21×`) for native uniform-tier kernels, **`[5.875, 8, 12]`** (`17.63×`) when per-layer mixed precision is available, or **`[4, 8, 16]`** (`1.56×`) under standard `W4A16` runtimes.

![Fig. 87 Per-Subsystem Hessian-Sensitivity KKT Bit Allocation and Heavy-Tail Outlier SQNR Drop Curves](../figures_en/fig87_appc_hessian_quant_sensitivity.png)

**Three-Step Guide to Fig. 87**: ① **Compare KKT bars against the gray `6.0b` baseline in Panel `(a)`**: trimming the >95%-parameter LLM backbone to teal **`5.89b`** lifts the encoder to **`7.89b`** and the tiny 0.54%-parameter vocoder tail to rust **`11.89b`**; ② **Follow the blue sensitivity curve on the right log axis**: as $\rho_l$ climbs `1× → 16× → 4096×`, every `16×` jump adds `+2.0 bit` and cuts continuous loss **`20.4×`**; ③ **Inspect 4-bit heavy-tail collapse in Panel `(b)`**: matched-variance Gaussian activations (solid teal, sample kurtosis `2.98`) hit **`16.13 dB`** at 4-bit, whereas heavy-tail mixture activations (dashed rust, sample kurtosis `34.14`) plunge to **`4.90 dB`**—an **`11.23 dB`** drop.

<a id="sec-23-6-4"></a>

<a name="sec-23-6-2"></a>

### 23.6.2 SmoothQuant Equivalent Outlier-Channel Smoothing

For heavy-tail activations with raw kurtosis $\kappa_{\mathrm{raw}}=34.14$, dividing activation channel $j$ and multiplying weight column $j$ by positive scale $s_j>0$ ($\mathbf{S}=\operatorname{diag}(s_1,\dots,s_{d_{\mathrm{in}}})$) preserves matrix multiplication identically in exact arithmetic while migrating outlier difficulty from activations to weights:

$$\mathbf{Y} = \mathbf{X}\mathbf{W}^\top = \bigl(\mathbf{X}\mathbf{S}^{-1}\bigr)\bigl(\mathbf{S}\mathbf{W}^\top\bigr) = \widehat{\mathbf{X}}\widehat{\mathbf{W}}^\top, \qquad s_j = \frac{\max_t \lvert X_{t,j}\rvert^{\alpha_{\mathrm{sq}}}}{\max_o \lvert W_{o,j}\rvert^{1 - \alpha_{\mathrm{sq}}}} \tag{23-60}$$

> **Symbol Key**: $\mathbf{X},\mathbf{W}$ are input activations and linear weights; $s_j>0$ is channel-$j$ scale; $\alpha_{\mathrm{sq}}\in[0,1]$ sets migration strength. At balanced $\alpha_{\mathrm{sq}}=0.5$, $s_j^*=\sqrt{M_X/M_W}$ simultaneously minimizes the sum and maximum of scaled peaks (e.g., $M_X=64, M_W=1 \Rightarrow s_j^*=8$, balancing both at `8`); if either peak is zero, set $s_j=1$ and skip scaling.

<details data-pdf-mode="open-compact"><summary>Proof Card and Counterexamples: Second-Order Taylor and Hutchinson Trace, Non-Monotone Heavy-Tail Gap, KKT Lagrangian, and SmoothQuant Boundaries (Eq. 23-53 to 23-60)</summary>

**(1) Second-order block expansion and Hutchinson trace estimator (Eq. `23-53`, `23-55`)**: Expand around converged minimum $\nabla_{\mathbf{w}_l}\mathcal{L}(\mathbf{w}^*)\approx\mathbf{0}$:

$$\Delta\mathcal{L} = \mathcal{L}(\mathbf{w}^* + \Delta\mathbf{w}) - \mathcal{L}(\mathbf{w}^*) \approx \sum_{l=1}^{L} \frac{1}{2}\,\Delta\mathbf{w}_l^\top \mathbf{H}_l\, \Delta\mathbf{w}_l \tag{23-53}$$

Under Bennett's assumption $\mathbb{E}[e_{l,j}e_{l,k}]=\frac{\Delta_l^2}{12}\delta_{jk}$, cyclic trace invariance gives Eq. `(23-54)`. Because forming $N_l\times N_l$ Hessians is infeasible, Rademacher probes $\mathbf{v}\in\{-1,+1\}^{N_l}$ ($\mathbb{E}[\mathbf{v}\mathbf{v}^\top]=\mathbf{I}_{N_l}$) estimate the trace via Hessian-vector products $\mathbf{H}_l\mathbf{v}=\nabla_{\mathbf{w}_l}(\mathbf{v}^\top\nabla_{\mathbf{w}_l}\mathcal{L})$:

$$\mathbb{E}_{\mathbf{v}}\!\left[\mathbf{v}^\top \mathbf{H}_l \mathbf{v}\right] = \operatorname{Tr}\!\left(\mathbf{H}_l\,\mathbb{E}[\mathbf{v}\mathbf{v}^\top]\right) = \operatorname{Tr}(\mathbf{H}_l) \tag{23-55}$$

Rademacher probes carry variance $2\sum_{j\ne k}H_{l,jk}^2$ (exact zero on diagonal Hessians, avoiding Gaussian probes' extra $+2\sum_j H_{l,jj}^2$). Distinguish two second-order families: **HAWQ-V2** (Dong et al., `arXiv:1911.03852`) uses average Hessian trace $\operatorname{Tr}(\mathbf{H}_l)/N_l$ for **cross-layer** bit allocation, whereas **GPTQ / OBS** (Frantar et al., `arXiv:2210.17323`) uses inverse diagonals of empirical $\mathbf{H}_F=2\mathbf{X}_l\mathbf{X}_l^\top$ for **intra-layer** column compensation.

**(2) Heavy-tail kurtosis step widening and non-monotone drop counterexample (Eq. `23-56`)**: Uniform step size scales with dynamic range $R_l=2x_{\max,l}$:

$$\Delta_l(B_l) = \frac{R_l}{2^{B_l} - 1} \approx R_l\, 2^{-B_l} \quad\Longrightarrow\quad \Delta_l^2 \approx R_l^2 \cdot 4^{-B_l} \tag{23-56}$$

`verify_gate3.py` draws from a matched-variance two-component Gaussian scale mixture $(1-p)\mathcal{N}(0,1)+p\mathcal{N}(0,s^2)$ ($p=0.02, s=7.0, N=50{,}000$, seed `2026`), guaranteeing finite moments with closed-form raw kurtosis $\kappa_{\mathrm{raw}}=\mathbf{38.27}$. Rare outliers inflate $x_{\max}$ and widen $\Delta$, cramming `99%` of normal values into coarse bins; on the full $2^B$-level two's-complement grid $[-2^{B-1},2^{B-1}-1]$ with $\Delta=2x_{\max}/(2^B-1)$, 4-bit SQNR drops from `16.13 dB` (Gaussian) to `4.90 dB` (heavy tail).

**Counterexample 8 (Non-monotone SQNR gap and unconstrained integer trap)**: Across `2–8 bit`, heavy-tail SQNR always trails Gaussian, yet the 5-bit gap (`11.82134 dB`) slightly exceeds 6-bit (`11.80193 dB`) rather than growing strictly monotonically (high-resolution peak ratio estimates $20\log_{10}(x_{\max,\mathrm{heavy}}/x_{\max,\mathrm{gauss}})\approx 11.8\ \mathrm{dB}$). Likewise, exhaustive search over `{2,3,4,5,6,8,12,16}` finds pure-integer mathematical minimum `[6, 5, 12]` (`43,980` Mbit, loss `6.4062`, `6.69×`), which squeezes the heavy-tail audio encoder to `5 bit` below the LLM backbone—violating the heavy-tail guardrail and excluded from deployment.

**(3) Strictly convex KKT proof and SmoothQuant AM-GM optimality (Eq. `23-57`–`23-58`)**: Minimize the strictly convex program:

$$\min_{\{B_l\}} \sum_{l=1}^{L} c_l\, 4^{-B_l} \qquad \text{s.t.}\quad \sum_{l=1}^{L} N_l B_l \le N_{\mathrm{tot}}\,\bar{B} \tag{23-57}$$

Form Lagrangian $\mathscr{L}(\mathbf{B},\nu)=\sum_l c_l 4^{-B_l}+\nu(\sum_l N_l B_l - N_{\mathrm{tot}}\bar{B})$ and set stationarity conditions:

$$\begin{aligned}
\frac{\partial \mathscr{L}}{\partial B_l} &= -c_l (\ln 4)\, 4^{-B_l} + \nu N_l = 0 \\
\Longrightarrow\quad 2^{-2 B_l^*} = 4^{-B_l^*} &= \frac{\nu}{(\ln 4)\,\rho_l} \\
\Longrightarrow\quad B_l^* &= \frac{1}{2}\log_2 \rho_l - \frac{1}{2}\log_2\!\left(\frac{\nu}{\ln 4}\right).
\end{aligned} \tag{23-58}$$

Stationarity forces $\nu>0$, complementary slackness binds the budget at equality, and positive diagonal Hessians $c_l(\ln 4)^2 4^{-B_l}>0$ with Slater's condition prove Eq. `(23-59)` is the unique global minimum (box bounds fix active coordinates and re-solve the remainder). For SmoothQuant with $M_X,M_W>0$, product $\widehat{M}_X\widehat{M}_W=M_XM_W$ is invariant, so AM-GM $\widehat{M}_X+\widehat{M}_W\ge 2\sqrt{M_XM_W}$ and $\max(\widehat{M}_X,\widehat{M}_W)\ge\sqrt{M_XM_W}$ both attain equality iff $s_j^*=\sqrt{M_X/M_W}$. Under groupwise $G_{\mathrm{grp}}=64/128$ or `W4A8` / dynamic `INT8`, neighboring channels also affect $R_l$, requiring empirical task validation.

</details>

> **Section Failure Boundary**: Eq. `(23-53)` and Eq. `(23-59)` assume local quadratic accuracy and cross-layer error independence; ultra-low bit widths ($B_l\le 2\ \mathrm{bit}$) or strong recurrent error amplification escape the local basin, requiring quantization-aware training (QAT) and paralinguistic blind tests.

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

## 23.7 Gate 3 Unified Theory Map & Zero-GPU Verification Overview

Stepping back from Chapter 0 through this appendix, dozens of equations spanning acoustic front-ends, neural codecs, omni backbones, speech/AV tasks, full-duplex agents, audio RL, and streaming serving converge into three mathematical pillars: energy and phase conservation in time–frequency and spherical-harmonic spaces (Gates 1A/1B + §23.4); rate–distortion quantization, mutual-information bounds, and continuous/discrete probability transport (Gates 2a/2b + §23.2 + §23.3); and online policy-gradient variance control, continuous-time stochastic processes, and second-order curvature resource allocation (§23.1 + §23.5 + §23.6).

![Fig. 142 Gate 3 Six Advanced Math Branches Mapped to Core Engineering and Frontier Chapters](../figures_en/fig142_concept_gate3_math_unification.png)

**Three-Step Guide to Fig. 142 (Three-Tier Mathematical Dependency Graph)**: ① **Start at the bottom foundation strip**: `1A` (Ch 0 §0.1), `1B` (Ch 0 §0.2), `2a` (Ch 3–4), and `2b` (Ch 5–6) match cleanly to the colored prerequisite badges beneath each middle-row §23.x card with zero crossing wires. ② **Sweep the six Gate 3 toolboxes (§23.1–§23.6)**: note §23.1's clean separation of $\rho_{\mathrm{ref}}$, $\rho_t$, and $r$ (plus $k_3$ and GSPO $s_j$), and §23.2's explicit anti-idempotent $\mathbf{Q}_{\mathrm{abs}}^2=-\mathbf{Q}_{\mathrm{abs}}$. ③ **Follow upward arrows to core and frontier chapters**: solid lines connect primary owners (`Ch 12–13`, `Ch 17 Frontier I`, `Ch 15 (+Ch 7/8)`, `Ch 18 Frontier II`, `Ch 9–10 (+Ch 19)`, `Ch 14 (+Ch 16/20)`), while dashed orange `§23.5 → Ch 14` highlights queueing tail reuse in streaming serving alongside the four frontier modules `Ch 17–Ch 20`.

Run the command below from the repository root to verify all six sections' analytic gradients, probability conservation, rotation equivariance, and optimization theorems in `0.08 s`:

```bash
.venv/bin/python -m codes.chapters.appendix_c.verify_gate3
```

| Proof Module & Check | Core Theorems Verified | Key Machine-Verified Anchors (`verify_gate3.py`) | Consumer Chapters |
|---|---|---|---|
| **§23.1 · [`E23-01`](#e23-01)** | REINFORCE baseline, PPO, DPO/SimPO, $k_3$ KL, GRPO/GSPO & DiffRO | DPO error `<= 2.22e-16`; $k_3$ var cut `62.5×`; GSPO linear var cut `249.5×`; DiffRO `< 5e-11` | Ch 12–13 (plus Ch 4/5/7/11) |
| **§23.2 · [`E23-02`](#e23-02)** | Absorbing CTMC anti-idempotent exp, continuous ELBO & VRPO | Anti-idempotency `0.0`; matrix exp `<= 2.22e-16`; ELBO `0.0012`; VRPO var cut `12,475×` | Ch 17 (DIFFA-2 / Omni-Diffusion) |
| **§23.3 · [`E23-03`](#e23-03)** | InfoNCE mutual-information bound & PSD-safe Bures–Wasserstein FAD | Truth `1.2819 nats` ($K=4/16/64$: `0.76/1.12/1.25`); diag FAD err `0.0`; rank-def `17.7858` | Ch 7, Ch 8, Ch 15 |
| **§23.4 · [`E23-04`](#e23-04)** | FOA AmbiX active intensity, diffuseness & $\mathrm{SO}(3)$ Wigner-D | DOA error `3.55e-15°`; free/diffuse $\psi = 0.0 / 1.0$; equivariance `<= 4.5e-16`; mono `0.0` | Ch 18 (sister array book bridge) |
| **§23.5 · [`E23-05`](#e23-05)** | G/G/1 Kingman tail latency & four-state turn CTMC forward eq. | M/M/1 `80 ms` vs. M/D/1 `40 ms`; $\rho:0.5\to 0.95$ `19×`; CTMC errors `< 2.5e-15` | Ch 9, Ch 10 (reused in Ch 14) |
| **§23.6 · [`E23-06`](#e23-06)** | Hessian trace, outlier kurtosis, continuous KKT & 4 feasible tiers | Hessian err `0.161%`; heavy-tail ($\kappa_{\mathrm{raw}}=34.14$) 4-bit `>11 dB` drop; cont `20.42×`, `[5.875,8,12]` `17.63×` (`2.4329`), `[5,8,16]` `6.21×` | Ch 14 (hetero quant & `T-Mimi`) |

Before turning these theorems into production code or new algorithms, run the **mandatory degenerate-limit unit checks** below: any implementation that fails to recover the closed form at a degenerate limit almost certainly hides a sign flip, missing term, or broken normalization constant.

| Gate 3 Module | Core Mathematical Assumption | Mandatory Degenerate-Limit Unit Check | Engineering Safeguard When Violated |
|---|---|---|---|
| **§23.1 RL & DiffRO** | Shared support, active KL anchor, calibrated token rewards | On-policy $\rho_t \equiv 1$ recovers PG; $L=1$ collapses GSPO to GRPO; $\rho_{\mathrm{ref}} \equiv 1 \Rightarrow k_3 = 0$ | Filter prompt difficulty; tighten $\varepsilon_{\mathrm{GSPO}}$ & KL; run periodic blind waveform checks |
| **§23.2 MDLM & VRPO** | Independent forward masking; fine reverse steps to cap total corr | Linear schedule cancels $\tau_{\mathrm{mask}}\cdot(1/\tau_{\mathrm{mask}}) = 1$; single unmask $\lvert\mathcal{U}\rvert=1 \Rightarrow \mathcal{I} = 0$ | Use block diffusion to cap local correlation; enforce shared-time antithetic VRPO pairs |
| **§23.3 InfoNCE & FAD** | Independent marginal negatives; Gaussian embedding assumption | Independent data + constant critic gives loss $\ln K$; identical distribution gives zero FAD | Audit negative sampling; check fixed-dimension $1/n$ extrapolation residuals |
| **§23.4 FOA & $\mathrm{SO}(3)$** | Far-field in-phase plane wave; calibrated channel gain/phase | Free field $\psi = 0$, 6-wave diffuse $\psi = 1$; 3D rotation conserves $\lVert\vec{I}_a\rVert_2$ exactly | Combine diffuseness gating or HOA in reverb; use joint phase-preserving spatial RVQ |
| **§23.5 Kingman & CTMC** | Stationary independent arrivals/service; irreducible finite chain | $c_a=c_s=1$ recovers M/M/1; $c_s=0$ recovers M/D/1; $\mathbf{P}(t)\mathbf{1}=\mathbf{1}$ for all $t$ | Reserve $\rho_{\mathrm{util}} < 0.75$ headroom; plug neural time-varying hazards into Eq. `(23-50)` |
| **§23.6 Hessian & KKT** | Local quadratic minimum; independent cross-layer errors | Equal sensitivity recovers uniform $B_l^* \equiv \bar{B}$; Rademacher $\mathbb{E}[\mathbf{v}\mathbf{v}^\top] = \mathbf{I}$ | Switch to QAT at ultra-low bits; add SmoothQuant to outlier encoders; lock vocoder tail FP16/FP32 |

From waveform sampling and decibels through acoustic front-ends, neural codecs, omni backbones, core speech and audio-visual tasks, full-duplex voice agents, large-scale data engineering (Chapter 11), audio RL, streaming serving, evaluation red lines, and four frontier domains, these three appendices bring the monograph's global notation, production triage, and advanced math to a unified close. Open weights, serving runtimes, and commercial APIs will keep evolving rapidly, yet physical conservation laws, information bottlenecks, and real-time systems discipline endure; may every zero-GPU verification script and falsifiable failure boundary in this book serve as a reliable compass for your work in speech and omni-modal AI.
