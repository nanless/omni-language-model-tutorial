# Chapter 13: Online Audio Reinforcement Learning, Flow-RL & Full-Duplex Alignment

🌐 [简体中文](../chapters/13_audio-reinforcement-learning.md) ｜ **English**

> **Prerequisites & Dual-Track Reading Guide**: This chapter sits at **Gate 2b + 3**, continuing from [Chapter 12 (Multimodal SFT, Anti-Forgetting Defenses & Offline Preference Alignment)](12_multimodal-sft-and-preference.md) and connecting [Chapter 5 §5.2](05_tts-speech-generation.md#sec-5-2) flow matching, [Chapter 7 §7.4](07_audio-understanding-reasoning.md#sec-7-4) audio reasoning, and [Chapter 9](09_full-duplex-dialogue.md) five-state full-duplex turn-taking. **No prior RL course is required**: **§13.1** derives episodic MDPs, clipped importance sampling, and critic-free group-relative advantages from scratch using only conditional probabilities and weighted averages. First-pass readers should study **§13.1–§13.2** and skip `[★★ Advanced]` **§13.3**. Pair your reading with interactive **[Browser Lab 5 (GRPO/GSPO, DiffRO & DuplexPO Alignment Lab)](../assets/readme/lab/lab05_grpo_diffro_alignment.html?lang=en)**, **4 deterministic comparative listening clips** ([`MANIFEST.json`](../codes/chapters/ch10/audio/MANIFEST.json)), and **8 pure-NumPy zero-GPU exercises (`E13-01`–`E13-08`)** in [`chapter10_experiments.py`](../codes/chapters/ch10/chapter10_experiments.py).

| Reading Track | Recommended Coverage | Interactive Lab, Audio & Skip Guidance |
|---|---|---|
| **🌱 First-Pass Core Track (Track A Overview / Track B Core)** | §13.1 Minimal MDP, clipped IS & group advantage → §13.2 Online GRPO/GSPO, Flow-GRPO & differentiable DiffRO → §13.4 (`E13-01`–`E13-04`) | Pair with [Lab 5](../assets/readme/lab/lab05_grpo_diffro_alignment.html?lang=en) and the 4 `ch10` audio clips; Track A readers can complete `§13.1–§13.2.1` in ~30 min |
| **🔬 Second-Pass Advanced Track (Track B Adv. / Track D, `§13.3 [★★]`)** | Full chapter including §13.3 (DuplexPO, MGRD, 2026 Post-RLVR Audio RLHF & MoE ZeRO-2/3 VRAM) + `E13-05`–`E13-08` | Pair with [Appendix C §23.1](23_appendix-advanced-math.md#sec-23-1) variance proofs, [HB-03](../codes/chapters/ch00/research_en/03_training_sft_and_rl_recipes.md) & [HB-07](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md) |

In [Chapter 12 §12.3](12_multimodal-sft-and-preference.md#sec-12-3)'s Master Alignment Equation (Eq. `12-9`) and Figure 123 family tree, offline preference methods (DPO/SimPO/KTO) optimize over static logs—unable to actively explore novel reasoning trajectories online or turn non-differentiable metrics like WER, speaker similarity, or full-duplex barge-in yield latency into live exploration signals.

This chapter builds that online engine step by step: §13.1 establishes a self-contained three-page primer on audio-trajectory MDPs, clipped importance sampling, and critic-free group-relative advantages; §13.2 dissects online verifiable RL (GRPO, MoE sequence-level GSPO, and the four upgrades `DAPO`, `Dr. GRPO`, `SAPO`, `CISPO`), continuous flow-matching SDE conversion (Flow-GRPO), and straight-through differentiable token optimization (DiffRO); §13.3 `[★★]` builds directly on Chapter 9's five-state duplex machine to examine critical-window surgery (DuplexPO), acoustic-grounded filtering (MGRD), 2026 Post-RLVR Audio RLHF, and multi-GPU MoE stability; §13.4 compiles online RL failure boundaries, selection matrices, and 8 zero-GPU exercises.

### Chapter Highlights Quick Index (Highlights → Equations / Figures / Experiments)

| Chapter Highlight | Equations | Figures | Experiments / Exercises |
|---|---|---|---|
| Minimal Episodic MDP, Off-Policy Importance Sampling Clipping & Group Advantage ([§13.1](#sec-13-1)) | Eq. (13-1)–Eq. (13-3) | — | [Lab 5](../assets/readme/lab/lab05_grpo_diffro_alignment.html?lang=en), [`E13-01`](#e13-01) |
| Online Audio RL: GRPO, Zero-Variance, MoE GSPO, Flow-GRPO & DiffRO ([§13.2](#sec-13-2)) | Eq. (13-4)–Eq. (13-11) | Fig. 56, Fig. 151, Fig. 57, Fig. 158 | [`E13-01`](#e13-01)–[`E13-04`](#e13-04) |
| Critical-Window DuplexPO, Grounded MGRD, Audio RLHF & Multi-GPU Stability ([§13.3](#sec-13-3)) | Eq. (13-12)–Eq. (13-15) | Fig. 58, Fig. 124 | [`E13-05`](#e13-05)–[`E13-08`](#e13-08) |

---

<a name="sec-13-1"></a>

## 13.1 Minimal Sequential Decision-Making (MDP) & Off-Policy Importance Sampling Bridge

[Chapter 12](12_multimodal-sft-and-preference.md) covered everything needed for multimodal supervised fine-tuning (SFT) and offline preference optimization (DPO/SimPO/KTO). However, when production speech tasks ask a model to **lower word error rate (WER), eliminate acoustic chain-of-thought hallucinations, and stop speaking within 100 ms upon full-duplex barge-in**, cross-entropy teacher forcing ([Chapter 0 §0.1.4](00_math-foundations.md#sec-0-1-4)) or static offline preference pairs hit a wall. Teacher forcing only penalizes single-step token mistakes while conditioning on ground-truth prefixes. At inference time, one early acoustic slip compounds frame by frame (**exposure bias**), and real utterance-level objectives such as WER, speaker cosine similarity, and format-rule checks are typically **non-differentiable**.

To connect full-utterance autoregressive generation to reinforcement learning, we need only three minimal mathematical bridges: an episodic Markov decision process (MDP) with policy gradients, off-policy importance sampling with clipping, and critic-free group-relative advantages (GRPO).

<a name="sec-13-1-1"></a>

### 13.1.1 Casting Autoregressive Audio Generation as an Episodic MDP (Equation `(13-1)`)

View “given prompt $x$, autoregressively sample a $T$-token reply $y = a_{1:T}$” as a finite-horizon episodic MDP:

- **State $s_t = (x, a_{1:t-1})$**: The original prompt concatenated with all text or audio tokens generated through step $t - 1$.
- **Action $a_t \in \mathcal{V}$**: The next discrete token sampled from vocabulary $\mathcal{V}$ at step $t$.
- **Deterministic transition**: Selecting $a_t$ deterministically appends it to form $s_{t+1} = (s_t, a_t)$; there is no extra environment stochasticity.
- **Policy $\pi_\theta(a_t \mid s_t)$**: Simply the Softmax output head of our Transformer at step $t$.
- **Episode return $R(x, a_{1:T})$**: A verifiable scalar reward awarded once the utterance finishes, such as $1 - \mathrm{WER}$, speaker cosine similarity, or a $0/1$ rule-compliance score.

The trajectory likelihood factorization and the score-function (REINFORCE) policy-gradient identity read:

$$
\pi_\theta(a_{1:T}\mid x) = \prod_{t=1}^{T} \pi_\theta(a_t \mid s_t),
\qquad
\nabla_\theta \mathbb{E}_{y\sim\pi_\theta}\!\left[R(x,y)\right]
= \mathbb{E}_{y\sim\pi_\theta}\!\left[R(x,y)\sum_{t=1}^{T}\nabla_\theta \ln \pi_\theta(a_t \mid s_t)\right].
\tag{13-1}
$$

How can a non-differentiable black-box reward yield a valid gradient over discrete token sampling? Three lines of elementary calculus over finite vocabulary $\mathcal{V}$ prove it:

1. Expand the expectation and move $\nabla_\theta$ inside the sum: $\nabla_\theta \sum_y \pi_\theta(y\mid x) R(x,y) = \sum_y R(x,y)\nabla_\theta \pi_\theta(y\mid x)$ (the black-box verifier $R(x,y)$ does not depend on $\theta$).
2. Apply the log-derivative identity $\nabla_\theta \ln f(\theta) = \frac{\nabla_\theta f(\theta)}{f(\theta)}$ to rewrite $\nabla_\theta \pi_\theta(y\mid x) = \pi_\theta(y\mid x)\nabla_\theta \ln \pi_\theta(y\mid x)$.
3. Fold $\pi_\theta(y\mid x)$ back into the expectation $\mathbb{E}_{y\sim\pi_\theta}[\cdot]$ and expand $\ln \prod_{t=1}^T \pi_\theta(a_t\mid s_t) = \sum_{t=1}^T \ln \pi_\theta(a_t\mid s_t)$ to recover the right-hand side of Eq. `(13-1)`.

**Degenerate sanity check (constant reward & baseline invariance)**: If every output $y$ receives the exact same constant reward $R(x,y) \equiv c$, the expected gradient must be zero. Substituting gives $\sum_y c\,\nabla_\theta \pi_\theta(y\mid x) = c\,\nabla_\theta \sum_y \pi_\theta(y\mid x) = c\,\nabla_\theta 1 = 0$. This three-line proof immediately justifies **subtracting any action-independent baseline $b(x)$ from $R(x,y)$ without biasing the expected gradient**. A quick numeric check shows why baselines matter so dramatically: if two replies score raw rewards $100$ and $101$, the mean squared reward magnitude is $(100^2 + 101^2)/2 = 10{,}100.5$, drowning the signal in a huge shared constant. Subtracting baseline $b = 100.5$ turns them into $-0.5$ and $+0.5$, slashing the mean square to $0.25$—a variance-scale drop of $40{,}402\times$.

<a name="sec-13-1-2"></a>

### 13.1.2 Off-Policy Importance Sampling, Ratio Explosion, and Clipping (Equation `(13-2)`)

In real speech training, decoding 8 full spoken-audio rollouts takes seconds. Throwing those samples away after a single gradient step (strictly on-policy) wastes most GPU time waiting on autoregressive generation. Instead, practical pipelines draw a batch of rollouts once from an older snapshot $\pi_{\mathrm{old}}$ and run several gradient updates on $\pi_\theta$ using those cached trajectories (**off-policy** updates).

To keep expectations unbiased under the shift from $\pi_{\mathrm{old}}$ to $\pi_\theta$, we insert the **importance sampling ratio** $\rho$ (valid whenever $\pi_{\mathrm{old}}(y\mid x) > 0$ everywhere $\pi_\theta(y\mid x) > 0$):

$$
\mathbb{E}_{y\sim\pi_\theta}[f(y)]
= \mathbb{E}_{y\sim\pi_{\mathrm{old}}}\!\left[\frac{\pi_\theta(y\mid x)}{\pi_{\mathrm{old}}(y\mid x)}\,f(y)\right],
\qquad
\rho_t(\theta) = \frac{\pi_\theta(a_t\mid s_t)}{\pi_{\mathrm{old}}(a_t\mid s_t)},
\qquad
L^{\mathrm{clip}}_t(\theta) = \min\!\Bigl(\rho_t\hat{A},\;\operatorname{clip}(\rho_t,\,1-\varepsilon_{\mathrm{clip}},\,1+\varepsilon_{\mathrm{clip}})\hat{A}\Bigr).
\tag{13-2}
$$

In the on-policy limit $\pi_\theta = \pi_{\mathrm{old}}$, the ratio collapses cleanly to $\rho_t = 1$. Once the policies diverge, however, raw ratios can explode. A **3-action hand calculation** illustrates clipping in action:

- Suppose the vocabulary has 3 tokens with old probabilities $\pi_{\mathrm{old}} = [0.70,\, 0.28,\, 0.02]^\top$, and the rollout happens to sample the rare action $a = 3$ ($\pi_{\mathrm{old}}(3) = 0.02$).
- After two gradient steps, the updated policy shifts to $\pi_\theta = [0.50,\, 0.20,\, 0.30]^\top$. The raw importance ratio jumps to $\rho = 0.30 / 0.02 = \mathbf{15.0}$.
- Multiplied directly by positive advantage $\hat{A} = +1$, one lucky rare sample would get amplified $15\times$ and destabilize training. With symmetric clipping $\varepsilon_{\mathrm{clip}} = 0.20$, $\operatorname{clip}(15.0, 0.80, 1.20) = \mathbf{1.20}$, and $\min(15.0, 1.20) = 1.20$ cleanly caps the update.

| Advantage sign | Ratio zone ($\varepsilon_{\mathrm{clip}}=0.20$) | Value of $\min(\rho_t\hat{A}, \operatorname{clip}(\rho_t)\hat{A})$ | Gradient behavior & intuition |
| :--- | :--- | :--- | :--- |
| $\hat{A} > 0$ (good action) | $\rho_t > 1.20$ | $1.20\,\hat{A}$ (constant) | **Zeroed out**: stops over-pushing good tokens |
| $\hat{A} > 0$ (good action) | $\rho_t < 0.80$ | $\rho_t\,\hat{A}$ (active) | **Active**: lets under-weighted good tokens recover |
| $\hat{A} < 0$ (bad action) | $\rho_t < 0.80$ | $0.80\,\hat{A}$ (constant) | **Zeroed out**: prevents crushing probability to $0$ |
| $\hat{A} < 0$ (bad action) | $\rho_t > 1.20$ | $\rho_t\,\hat{A}$ (active) | **Active**: pushes inflated bad tokens back down |

**Long-sequence ratio explosion warning**: Multiplying per-token ratios across a 200-token audio sequence $\prod_{t=1}^{200} \rho_t$ compounds tiny per-token drifts exponentially: $\rho_t = 1.05$ at every step blows up to $1.05^{200} \approx \mathbf{17{,}292.58}$, while $\rho_t = 0.95$ collapses to $0.95^{200} \approx \mathbf{0.000035}$. That is why GSPO (`§13.2` below) replaces the raw product with the **sequence geometric-mean ratio** $s_j(\theta) = \bigl(\pi_\theta(y_j\mid x)/\pi_{\mathrm{old}}(y_j\mid x)\bigr)^{1/\lvert y_j\rvert}$ to keep variance on a stable token-scale footing. Practical objectives also add a gentle KL penalty $\beta D_{\mathrm{KL}}(\pi_\theta \| \pi_{\mathrm{ref}})$ against a frozen reference policy to discourage reward hacking into garbled speech.

<a name="sec-13-1-3"></a>

### 13.1.3 Critic-Free Group-Relative Advantage & Population Std `ddof=0` (Equation `(13-3)`)

Standard PPO trains a separate Critic network roughly as large as the policy itself to estimate the baseline $b(x)$, nearly doubling VRAM footprint for audio LLMs. GRPO eliminates the Critic completely: **sample a group of $G$ replies $\{y_1, \dots, y_G\}$ for the same prompt $x$, score them with scalar rewards $\{r_1, \dots, r_G\}$, and standardize each reward relative to the group mean and population standard deviation**:

$$
\mu_R = \frac{1}{G}\sum_{j=1}^{G} r_j,
\qquad
\sigma_R = \sqrt{\frac{1}{G}\sum_{j=1}^{G}(r_j - \mu_R)^2},
\qquad
\hat{A}_j = \frac{r_j - \mu_R}{\sigma_R + \delta}.
\tag{13-3}
$$

Watch one subtle implementation detail: **Eq. `(13-3)` uses the population standard deviation (`ddof=0`, dividing by $G$), not the unbiased sample standard deviation (`ddof=1`, dividing by $G - 1$)**. Let us work through $G = 4$ rollouts with $\delta \to 0$ and reward vector $\mathbf{r} = [1.0,\, 0.8,\, 0.6,\, 0.0]^\top$:

$$
\mu_R = \frac{1.0 + 0.8 + 0.6 + 0.0}{4} = 0.60,
\qquad
\sigma_R^2 = \frac{0.4^2 + 0.2^2 + 0.0^2 + (-0.6)^2}{4} = \frac{0.56}{4} = 0.14,
\qquad
\sigma_R = \sqrt{0.14} \approx 0.374166,
$$
$$
\hat{\mathbf{A}} = \frac{[+0.4,\; +0.2,\; 0.0,\; -0.6]^\top}{0.374166}
\approx [+1.0690,\; +0.5345,\; 0.0000,\; -1.6036]^\top.
$$

Sanity check: the four advantages sum exactly to zero ($+1.0690 + 0.5345 + 0.0000 - 1.6036 \approx 0$), reinforcing the strongest rollout and suppressing below-average ones. By contrast, accidentally passing `ddof=1` (dividing by $3$) yields $\sigma_R \approx 0.432049$ and shrinks all advantage magnitudes to $[+0.9258, +0.4629, 0.0000, -1.3887]^\top$.

Mapping those abstract numbers to a real voice-assistant request (“Move tomorrow’s 3 PM meeting back by half an hour”) makes the reward signal concrete:

| Rollout | Spoken response outcome | Verifiable reward $r_j$ | Deviation $r_j - 0.60$ | Standardized advantage $\hat{A}_j$ (`ddof=0`) |
| :--- | :--- | :--- | :--- | :--- |
| $y_1$ | Clean & exact: “Moved to 3:30 PM tomorrow.” | $1.0$ | $+0.40$ | $+1.0690$ (strong reinforce) |
| $y_2$ | Correct with filler word: “Um, moved to 3:30 PM.” | $0.8$ | $+0.20$ | $+0.5345$ (mild reinforce) |
| $y_3$ | Correct info, trailing syllable clipped | $0.6$ | $0.00$ | $0.0000$ (neutral) |
| $y_4$ | Wrong time: “Moved to 2:30 PM tomorrow.” | $0.0$ | $-0.60$ | $-1.6036$ (strong suppress) |

**Zero-variance failure boundary & GRPO vs. DiffRO preview**: If all four rollouts in a binary-reward group succeed (`[1,1,1,1]`) or all four fail (`[0,0,0,0]`), then $\sigma_R = 0$ and every numerator $r_j - \mu_R = 0$, so **the entire group produces zero gradient**. This chapter explores two complementary alignment paths:

- **GRPO (black-box discrete rewards)**: Relies on Eqs. `(13-1)–(13-3)` so it works with any non-differentiable ASR WER scorer or rule verifier, at the cost of rollout sampling.
- **DiffRO (differentiable reward backpropagation)**: When a reward model (such as a differentiable speaker or prosody judge) is smooth with respect to continuous audio features, it bypasses high-variance sampling by passing gradients directly through Gumbel-Softmax relaxations.

Try setting all four rewards equal inside [Lab 5: Audio RL GRPO / DiffRO Alignment Lab](../assets/readme/lab/lab05_grpo_diffro_alignment.html?lang=en) to watch the gradient collapse to zero in real time (`§13.2` below covers dynamic filtering and curriculum sampling to mitigate this bottleneck).

---

<a name="sec-13-2"></a>

## 13.2 Online Verifiable RL & Differentiable Token Optimization: GRPO, GSPO & DiffRO

Offline DPO overfits static datasets quickly, whereas audio tasks—acoustic QA, event timestamping, simultaneous translation, and multi-axis prosody—naturally supply cheap, objective **programmatic verifiers** and **frozen perceptual evaluators**. Across 2025–2026, this fueled three landmark online and differentiable audio RL lines: **GRPO**, **GSPO**, and **DiffRO**.

> **Interactive Lab Fast-Track**: While reading this section, open zero-install **[Lab 5 (GRPO/GSPO, DiffRO & DuplexPO Alignment Lab)](../assets/readme/lab/lab05_grpo_diffro_alignment.html?lang=en)** in your browser—drag group size $G$, prompt pass rate $p$, sparse-MoE routing-flip rate, and Gumbel temperature $T_g$ to observe zero-variance collapse, GSPO ratio compression, and DiffRO bias–variance trade-offs live.

<a name="sec-13-2-1"></a>

### 13.2.1 GRPO Group Advantages, Zero-Variance Collapse & Reward Hacking

Standard PPO maintains a value Critic equal in size to the policy, adding `40%–50%` VRAM and tuning overhead on 7B–32B omni backbones. **Group Relative Policy Optimization (GRPO, Shao et al., `arXiv:2402.03300`)** turns **Knobs 1 and 2** of the Master Equation: for each audio prompt $x$, $\pi_{\mathrm{old}}$ samples $G$ candidate replies $\{y_1, \dots, y_G\}$, computing relative advantages directly from group mean and standard deviation without any Critic.

In Reinforcement Learning with Verifiable Rewards (RLVR) for audio, each rollout's composite scalar reward combines **verifiable accuracy**, **structural formatting**, and **anti-cheating penalties**:

$$
\begin{aligned}
R(x, y_j) &= \lambda_{\mathrm{acc}}\, R_{\mathrm{acc}}(x, y_j) + \lambda_{\mathrm{fmt}}\, R_{\mathrm{fmt}}(y_j) - \lambda_{\mathrm{pen}}\, R_{\mathrm{pen}}(y_j), \\
R_{\mathrm{ASR}} &= \max\!\left(0,\, 1 - \mathrm{WER}(y_j, y^*)\right), \qquad
\mathrm{tIoU}\!\left([t_s, t_e], [t_s^*, t_e^*]\right) = \frac{\max\!\left(0,\, \min(t_e, t_e^*) - \max(t_s, t_s^*)\right)}{\max(t_e, t_e^*) - \min(t_s, t_s^*)}
\end{aligned}
\tag{13-4}
$$

Hand the same listening exam simultaneously to $G$ students of identical skill ($G$ independent policy rollouts). After objective grading, rather than hiring an expensive oracle teacher to predict expected scores, simply grade on the group curve: paths above the group mean earn positive reinforcement while those below are suppressed.

**End-to-End $G = 4$ GRPO Walkthrough (matching `E13-01`)**: Suppose prompt $x$ is a 6-second street recording asking *"How many times did the dog bark before the siren started?"* (ground truth: `2 barks`). Sampling $G = 4$ rollouts with clip bound $\varepsilon \equiv \varepsilon_{\mathrm{clip}} = 0.2$ (safe band `[0.8, 1.2]`, reusing $\mu_R$, $\sigma_R$, and $\hat{A}_j$ from Eq. (13-3)):

| Rollout $y_j$ | Sampled Reply Summary | Reward $r_j$ | Adv $\hat{A}_j$ | Token-1 $\Delta\ln\pi$ | Ratio $\rho = e^{\Delta\ln\pi}$ | Clipping & Gradient Status |
|---|---|---:|---:|---:|---:|---|
| Rollout 1 | `"Barks at 1.1s & 2.3s → 2"` | `1` | **`+1.0`** | `+0.10` | `1.105` | Inside `[0.8, 1.2]` → **normal positive update** |
| Rollout 2 | `"Two barks before siren → 2"` | `1` | **`+1.0`** | **`+0.25`** | **`1.284 > 1.20`** | **Upper clip hit → surrogate derivative zero** |
| Rollout 3 | `"Noisy street, maybe 3"` | `0` | **`-1.0`** | `-0.10` | `0.905` | Inside `[0.8, 1.2]` → **normal negative push** |
| Rollout 4 | `"Only a siren, no dog → 0"` | `0` | **`-1.0`** | **`-0.30`** | **`0.741 < 0.80`** | **Lower clip hit → surrogate derivative zero** |

Trace all three gears by hand. First, mean $\mu_R = (1+1+0+0)/4 = 0.5$ and std $\sigma_R = 0.5$, yielding $\hat{\mathbf{A}} = (+1, +1, -1, -1)$. Second, on Rollout 2's first token, probability jumped `28.4%` (beyond the `20%` cap), so $\min(\rho\hat{A}, 1.2\hat{A})$ picks the constant `1.2` and zeros its derivative—protecting trust-region stability while creating the hard-clip dead zone addressed by `SAPO`/`CISPO` (§13.2.4).

Third, identical rewards give zero group standard deviation. We assign zero advantages for ties. This removes the surrogate gradient. A nonzero KL weight can still supply a gradient.

**GRPO Objective, Schulman $k_3$ KL & Two Audio Failure Modes**: For rollouts $\{y_j\}_{j=1}^{G} \sim \pi_{\mathrm{old}}(\cdot \mid x)$, let token importance ratio be $\rho_{j,t}(\theta) = \frac{\pi_\theta(y_{j,t} \mid x, y_{j,<t})}{\pi_{\mathrm{old}}(y_{j,t} \mid x, y_{j,<t})}$.

Fix a prefix. Let $p$ be the current distribution and $q$ the reference on the same support. For $\rho_{\mathrm{ref}}=q/p$, $\ln\rho_{\mathrm{ref}}\le\rho_{\mathrm{ref}}-1$ gives $k_3=\rho_{\mathrm{ref}}-\ln\rho_{\mathrm{ref}}-1\ge0$. Since $\mathbb E_p[\rho_{\mathrm{ref}}]=\sum_y q(y)=1$, $\mathbb E_p[k_3]=D_{\mathrm{KL}}(p\|q)$. Averaging directly under the old policy generally breaks this equality.

Setting $\rho_{\mathrm{ref}} = 1 + \delta$, the Taylor series $\ln(1+\delta) = \delta - \frac{1}{2}\delta^2 + \frac{1}{3}\delta^3 - \cdots$ cancels the first-order term identically in $k_3 = \rho_{\mathrm{ref}} - \ln\rho_{\mathrm{ref}} - 1 = \frac{1}{2}\delta^2 + O(\delta^3)$, whereas $-\ln\rho_{\mathrm{ref}} = -\delta + O(\delta^2)$ retains linear noise. With uniform binary reference $q = (0.5, 0.5)$ and variance $p_1 p_2 (x_1 - x_2)^2$, at $p_1 = 0.6$ ($\rho_{\mathrm{ref}}$ near `1`) $k_3$ cuts variance to `0.00003` vs. `0.03946` for the plain log ratio. Conversely, at $p_1 = 0.99$, the rare outcome $p_2 = 0.01$ hits $\rho_{\mathrm{ref},2} = 0.5 / 0.01 = 50$ ($k_3(50) \approx 45.09$), blowing $k_3$ variance up to `19.95835` vs. `0.20904`; averaging $k_3$ under a uniform old policy then gives `22.63806` against true KL `0.63715` (see Appendix C §23.1).

$$
\begin{aligned}
\hat{A}_j &= \frac{r_j - \mu_R}{\sigma_R + \delta}, \qquad
\mu_R = \frac{1}{G}\sum_{k=1}^{G} r_k, \qquad
\sigma_R = \sqrt{\frac{1}{G}\sum_{k=1}^{G}(r_k - \mu_R)^2}, \\
\widehat{D}_{\mathrm{KL}}^{(k_3)}\!\left(\pi_\theta \,\|\, \pi_{\mathrm{ref}}\right)_{j,t}
&= \frac{\pi_{\mathrm{ref}}(y_{j,t}\mid x, y_{j,<t})}{\pi_\theta(y_{j,t}\mid x, y_{j,<t})}
 - \ln\frac{\pi_{\mathrm{ref}}(y_{j,t}\mid x, y_{j,<t})}{\pi_\theta(y_{j,t}\mid x, y_{j,<t})} - 1 \ge 0, \\
\mathcal{J}_{\mathrm{GRPO}}(\theta)
&= \mathbb{E}_{x, \{y_j\}}\!\left[
\frac{1}{G}\sum_{j=1}^{G}\frac{1}{|y_j|}\sum_{t=1}^{|y_j|}
\left(
\min\!\Big(\rho_{j,t}(\theta)\hat{A}_j,\; \operatorname{clip}\!\left(\rho_{j,t}(\theta), 1-\varepsilon, 1+\varepsilon\right)\hat{A}_j\Big)
- \beta_{\mathrm{KL}}\, \widehat{D}_{\mathrm{KL}}^{(k_3)}
\right)
\right]
\end{aligned}
\tag{13-5}
$$

Anchored by Eqs. `(13-4)`–`(13-5)`, audio RLVR expanded across both understanding and generation in 2025–2026: verifiable QA and rubrics drive long-horizon acoustic reasoning, while verifiable acoustic rewards improve alignment-free simultaneous translation, synthesis, and representation learning (multi-GPU recipes in [HB-03](../codes/chapters/ch00/research_en/03_training_sft_and_rl_recipes.md)).

<details><summary>📚 Further Reading: 2025–2026 Audio RLVR System Lineage (Understanding & Generation)</summary>
On the understanding side, GRPO powers **R1-AQA** (`2503.11197`, `64.5%` MMAU), **R1-Omni** (`2503.05379`), **SARI** (`2504.15900`), **EchoInk-R1** (`2505.04623`), **Audio-Thinker** (`2508.08039`), and **AudioRubrics** (`2608.02831`).

On the generation and self-supervised side, key systems include **F5R-TTS** (`2504.02407`), **Hibiki-Zero** (`2602.11072`, alignment-free real-time simultaneous translation), and **Audio-R1** (`2610.34609`, label-free acoustic mask-infilling RLVR).
</details>

Two audio RLVR failure modes now admit exact closed-form analysis:

1. **Zero-Variance Collapse Probability Law**: For binary verifiable rewards $r_j \stackrel{\mathrm{i.i.d.}}{\sim} \mathrm{Bernoulli}(p)$ (e.g., multiple-choice audio QA or thresholded `tIoU >= 0.5`), all-ones occurs with probability $p^G$ and all-zeros with $(1 - p)^G$. Because both events are disjoint, group surrogate gradient freeze probability and effective rollout utilization obey:

    $$
    P_{\mathrm{collapse}}(p, G) = p^G + (1 - p)^G, \qquad
    U_{\mathrm{eff}}(p, G) = 1 - p^G - (1 - p)^G
    \tag{13-6}
    $$

    Plugging in $G = 8$ (`E13-01`, verified via 2,000 Monte Carlo draws within `0.0256`) shows a sharp cliff: well-calibrated prompts ($p = 0.50$) collapse only $2 \times 0.5^8 \approx 0.78\%$ of the time, whereas miscalibrated prompts ($p = 0.95$ or $p = 0.05$) collapse **`66.34%`** of the time—leaving about two thirds of groups without reward contrast.

    Dividing by $\sigma_R$ also triggers the mirror pathology—**near-tie variance blowup**. With $G = 8$ binary outcomes containing 7 ones and 1 zero ($\mu_R = 0.875, \sigma_R = \sqrt{7}/8$), the lone failure gets an oversized advantage $\hat{A} = -\sqrt{7} \approx \mathbf{-2.646}$. Worse still, when four candidate WERs `[0.040, 0.041, 0.040, 0.040]` (a `0.1%` ASR jitter) are converted to continuous rewards $1 - \mathrm{WER} = [0.960, 0.959, 0.960, 0.960]$, dividing by $\sigma_R \approx 4.33\times 10^{-4}$ inflates advantages to **`-1.732`** and `+0.577` (peak magnitude **`1.73`**), turning measurement noise into full-strength policy steps.

    Three remedies address both collapse and near-tie blowup: easy-to-hard dynamic curriculum filtering (discarding all-tie groups as in SARI and DAPO), smooth continuous scores (`1 - WER` or `tIoU`), and dropping $1/\sigma_R$ (`Dr. GRPO`, §13.2.4) or enlarging $G$.

2. **Can silence earn rewards?** [WaveRL, `arXiv:2612.18324v1`](https://arxiv.org/html/2612.18324v1), re-encodes student waveforms with a frozen TTS teacher. The teacher scores its own tokens given the response text and any expressive condition, allowing different vocabularies. Inserting 0.5–3 seconds of silence into 500 samples increased raw likelihood rewards for both teachers without changing content. The paper’s Eq. (4) preserves context but averages only retained prediction units, curbing this increase. Assess content and listener preference separately. The next example simulates drawl with designed functions.

In 2D speaking-style space $\boldsymbol{\theta} = (u_c, u_d)$ ($u_c \ge 0$ genuine articulation clarity, $u_d \ge 0$ robotic drawl), experiment `E13-02` tracks this analytically:

$$
\begin{aligned}
\mathrm{WER}(u_c, u_d) &= 0.012 + 0.18\,\exp\!\left(-(0.85 u_c + 0.55 u_d)\right), \\
R_{\mathrm{prosody}}(u_c, u_d) &= 0.72 + 0.22\left(1 - e^{-1.1 u_c}\right) - 0.18\, u_d^{2}, \\
J_{\mathrm{proxy}}(u_c, u_d) &= w_{\mathrm{wer}}\!\left(1 - \mathrm{WER} + 0.045\ln(1 + u_d)\right) + w_{\mathrm{pro}} R_{\mathrm{prosody}} - \beta_{\mathrm{KL}}\,\frac{1}{2}\|\boldsymbol{\theta} - \boldsymbol{\theta}_0\|_2^2
\end{aligned}
\tag{13-7}
$$

Experiment `E13-02` uses a simulated score $S=\operatorname{clip}(2.65+1.85R_{\mathrm{prosody}}+0.50(0.20-\mathrm{WER}),1,5)$. With $w_{\mathrm{pro}}=0,\beta_{\mathrm{KL}}=0.001$, proxy WER drops from 17.73% to 2.87% over 90 updates and drawl reaches 1.848. The score peaks at 4.1488 on step 9 and falls to 3.2672.

Adding prosody fidelity and moderate KL regularization ($w_{\mathrm{pro}}=0.8,\ \beta_{\mathrm{KL}}=0.025$) still lowers WER to `4.36%` while pinning drawl at `0.178` and lifting the simulated score to **`4.4080`**. Note also that $1/|y_j|$ normalization in Eq. `(13-5)` creates **length bias** (longer wrong answers dilute per-token negative penalties), commonly fixed via length penalties or global valid-token normalization.


![Figure 56 GRPO group-advantage zero-variance collapse U-wall and WER-only reward-hacking scissors contrast](../figures_en/fig56_ch11_grpo_zero_variance_collapse.png)

> **Three-Step Figure Guide (Figure 56)**:
>
> 1. **Left**. The vertical axis measures ties. At pass rate 0.95 and group size 8, 66.3% of groups have zero surrogate gradient.
> 2. **Top right**. Simulated WER falls to 2.87% in red and 4.36% in green.
> 3. **Bottom right**. The red simulated score peaks on step 9 then falls to 3.27. The green run changes both prosody and KL weights and reaches 4.408. Isolating either effect requires holding the other fixed.

#### 🎧 Listening pair 1 · Synthesized drawl and connected speech

The table below provides two deterministic 16 kHz mono clips generated by [`generate_ch10_audio.py`](../codes/chapters/ch10/examples/generate_ch10_audio.py) (full diagnostics in [`MANIFEST.json`](../codes/chapters/ch10/audio/MANIFEST.json)), sharing explicit export gain **`1.035713`** (**Listening safety note: keep headphone volume moderate before playback**):

| Audio Clip Link (`16 kHz` Mono, Shared Gain `1.035713`) | Duration | RMS / Peak (dBFS) | Second-by-Second Listening Cues & Measured Acoustics |
|---|---:|---|---|
| [ch10_wer_reward_hacking_robotic.wav](../codes/chapters/ch10/audio/ch10_wer_reward_hacking_robotic.wav) | **`3.20 s`** | `-13.230` / `-2.714` | **Stretched `1.455×`** robotic drawl: four syllables spaced at `0.12 / 0.88 / 1.64 / 2.40 s` with exaggerated **`240.0 ms`** hard mechanical pauses and dead-flat `142 Hz` pitch ($f_0$ std just **`0.25 Hz`**) |
| [ch10_prosody_kl_guarded_natural.wav](../codes/chapters/ch10/audio/ch10_prosody_kl_guarded_natural.wav) | **`2.20 s`** | `-12.876` / `-1.412` | Simulated connected speech: connected pacing at `0.10 / 0.56 / 1.06 / 1.54 s` (**`60.0 ms`** natural pauses) and expressive `122–222 Hz` intonation ($f_0$ std **`27.18 Hz`**) with crisp consonants |

> **Failure boundary**. Extreme difficulty often erases within-group ranking signals for independent binary rewards. Falling proxy WER alone cannot establish improved naturalness.

<a name="sec-13-2-2"></a>

### 13.2.2 GSPO Sequence-Level Importance Ratios & MoE Routing Stability

When omni backbones scale from dense 7B models to sparse Mixture-of-Experts architectures (such as **Qwen3-Omni-30B-A3B**, 48 layers, 128 experts, Top-8 active), token-level GRPO hits a hidden numerical explosion: **expert-routing flip variance**. **Group Sequence Policy Optimization (GSPO, Zheng et al., `arXiv:2507.18071`)** turns **Knob 3** of the Master Equation and powers Qwen3-Omni post-training.

Inside sparse MoE, a `0.01%` router weight tweak can flip boundary tokens from Expert A to Expert B, jolting single-token log-probabilities by `±1.5+` and launching token ratios $\rho_{j,t} = e^{\Delta \ln \pi}$ into the dozens.

Model the routing contributions to successive log-probability differences as independent. At each step a flip occurs with probability 10%. Conditional on a flip, the contribution has mean zero and standard deviation 1.15. Otherwise it is zero. Over 128 steps we expect 12.8 flips, giving a sum with standard deviation $\sqrt{12.8}\times 1.15\approx4.11$. Averaging reduces this to $4.11/128\approx0.032$. GSPO clips at the sequence level using a geometric mean of ratios. This dampens isolated fluctuations without guaranteeing the same sequence distribution as $\pi_{\mathrm{old}}$.

**Minimal Router-Flip Example**: Take two 5-token replies whose old log-probabilities sit at `0`, with MoE routing-flip log-differences $\Delta\ln\pi_1 = (+1.50, -1.50, +0.0005, 0.0, 0.0)$ and $\Delta\ln\pi_2 = (-1.10, +1.10, -0.0005, 0.0, 0.0)$.

- **Token-level GRPO.** The first token of reply 1 has ratio $\rho_{1,1}=e^{1.50}\approx4.4817$, above $1+0.2=1.2$. With positive advantage the clipped surrogate has zero derivative with respect to the ratio. With negative advantage the minimum selects the original branch and the derivative equals the advantage.
- Under **sequence-level GSPO**: Reply 1's average log-difference is just $(1.50 - 1.50 + 0.0005 + 0 + 0)/5 = +0.0001$, keeping its sequence ratio safely at $s_1 = e^{0.0001} \approx 1.0001$ inside the trust region.

**Sequence-Level Clipping & Why $\varepsilon_{\mathrm{GSPO}}$ Tightens by $10^3\times$**: Define the length-normalized sequence importance ratio $s_j(\theta)$ and plug it directly into the sequence-clipped objective:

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

For an unclipped sequence $j$, applying the chain rule $\nabla_\theta s_j(\theta) = s_j(\theta)\cdot \frac{1}{|y_j|}\sum_{t=1}^{|y_j|} \nabla_\theta \ln\pi_\theta(y_{j,t}\mid x, y_{j,<t})$ exposes the structural contrast against GRPO:

$$
\nabla_\theta \mathcal{J}_{\mathrm{GSPO}}^{(j)}(\theta)
= s_j(\theta)\, \hat{A}_j \cdot \frac{1}{|y_j|}\sum_{t=1}^{|y_j|} \nabla_\theta \ln\pi_\theta\!\left(y_{j,t}\mid x, y_{j,<t}\right)
\tag{13-9}
$$

Setting Eq. `(13-9)` side by side with unclipped GRPO's token-weighted gradient $\nabla_\theta\mathcal{J}_{\mathrm{GRPO}}^{(j)}(\theta) = \hat{A}_j \cdot \frac{1}{|y_j|}\sum_{t=1}^{|y_j|} \rho_{j,t}(\theta)\nabla_\theta\ln\pi_\theta(y_{j,t}\mid x, y_{j,<t})$ exposes the structural divide: GSPO pulls one shared scalar $s_j(\theta)$ outside the token sum, whereas GRPO weights each token by its own noisy $\rho_{j,t}(\theta)$. Crucially, GRPO suffers **asymmetric unclipped negative-advantage explosion**: whenever a routing flip spikes $\rho_{j,t} \gg 1 + \varepsilon$ on a negative-advantage reply ($\hat{A}_j < 0$), $\rho_{j,t}\hat{A}_j < (1+\varepsilon)\hat{A}_j$, so `min` selects the **unclipped** branch. The negative-advantage token gradient is then amplified raw by **`4.48×`** (5-token example) up to **`63.69×`** (`E13-03`)—yielding weighted coefficients $\rho_{j,t}\hat{A}_j$ of **`-4.48`** and **`-63.69`** when $\hat{A}_j = -1$—destabilizing MoE weights unless sequence-level GSPO absorbs the spike.

**Why use a narrower clipping interval for the sequence ratio in this example?** Consider an audio reply of $L=500$ tokens. If every token gains $0.001$ in log probability, the joint likelihood ratio reaches $e^{500\times 0.001}=e^{0.5}\approx 1.65$, an increase of about $65\%$.

The 500th root gives $s_j=e^{0.001}\approx 1.001$. With $\varepsilon=0.2$, the upper clipping endpoint $s_j=1.2$ corresponds to a joint sequence ratio of $1.2^{500}=e^{500\ln 1.2}\approx e^{91.16}$. Clipping the surrogate does not impose a hard bound on the actual ratio. To keep the log ratio at this endpoint of constant order, one can scale $\varepsilon_{\mathrm{GSPO}}$ as $O(1/L)$. The $10^{-4}$ scale below is one choice; intuitively, it prevents sequence length $L$ from exponentially amplifying tiny per-token drifts into explosive sequence ratios (proof in Appendix C §23.1).

**Single-step check (`E13-03`).** At length 1, $s_j=\rho_{j,1}$. Take rewards 1 and 0 and ratios 1.1 and 1. Ignoring the small stabilizer gives advantages $+1,-1$. With no KL term, GRPO at clip width 0.2 gives $(1.1-1)/2=0.05$. GSPO at width 0.0004 gives $(1.0004-1)/2=0.0002$. The single-step surrogate objectives coincide when the clipping settings and advantage definitions also match.

In `E13-03`'s independent sparse-MoE jitter benchmark ($G = 8$, length $L = 128$, `10%` tokens flipping independently with log-std `1.15`), GRPO token ratios show std **`0.9761`**, extreme spikes up to **`63.69`**, and `4.31%` clipped tokens. GSPO compresses sequence-ratio std **`32.8×`** down to **`0.029723`** and tames peak spikes to **`1.120405`**.

At $\varepsilon_{\mathrm{GSPO}}=4\times10^{-4}$, 55.94% of simulated sequences activate clipping. A single ratio gives the sequence a common weight, but persistent routing changes in one direction can still produce a large mean log ratio.


![Figure 151 MoE audio RL stability comparing token-level GRPO routing spikes against sequence-level GSPO geometric-mean smoothing](../figures_en/fig151_concept_grpo_vs_gspo_moe_routing.png)

> **Three-Step Figure Guide (Figure 151)**:
>
> 1. **Follow the MoE expert routing tracks atop panel `(a)`**: Old policy $\pi_{\mathrm{old}}$ routes 8 audio tokens to `[E2, E1, E2, E5, E1, E4, E2, E5]`. After one gradient step to $\pi_\theta$, only two boundary tokens switch experts—**`y3` (`E2 → E7`)** and **`y6` (`E4 → E7`)**.
> 2. **Inspect the token-ratio bar chart below panel `(a)`**: Those two flips alone erupt into tall red spikes **`3.28!`** and **`3.22!`** far outside the dashed clip band `[1 - ε, 1 + ε]`, blowing up intra-sequence gradient variance.
> 3. **Panel (b).** The geometric mean of the eight ratios is about 1.14, inside the illustrative interval [0.8, 1.2]. With the experiment’s clip width of 0.0004, 1.14 exceeds the upper endpoint. The sign of the advantage determines whether clipping suppresses the gradient.

#### 🎧 Listening pair 2 · Synthetic pitch jitter, repetitions, and a smooth control

**Lower the volume before playback.** Both 16 kHz mono clips use export gain 0.737657. See [MANIFEST.json](../codes/chapters/ch10/audio/MANIFEST.json). GRPO and GSPO in the filenames identify the mechanisms under discussion. The generator sets pitch contours and edits repetitions directly. It trains neither policy. The RMS jumps below describe the control contours before editing. They cannot establish optimizer quality or training temperature.

| Audio Clip Link (`16 kHz` Mono, Shared Gain `0.737657`) | Duration | RMS / Peak (dBFS) | Second-by-Second Listening Cues & Measured Acoustics |
|---|---:|---|---|
| [ch10_grpo_collapse_high_temp_jitter.wav](../codes/chapters/ch10/audio/ch10_grpo_collapse_high_temp_jitter.wav) | `2.56 s` | `-15.964` / `-1.412` | The synthetic jitter contour has an RMS pitch jump of 63.31 Hz. At 0.86 s and 1.62 s, listen for three consecutive copies of a 64 ms segment. |
| [ch10_gspo_aligned_smooth_speech.wav](../codes/chapters/ch10/audio/ch10_gspo_aligned_smooth_speech.wav) | `2.56 s` | `-15.789` / `-4.965` | The smooth control has an RMS pitch jump of 3.50 Hz. Compare the same two intervals to hear how continuous voicing differs from repeated edits. |

> **Failure boundary.** With routing replay disabled on a sparse MoE model, expert switches can cause spikes in individual token ratios. With GSPO and a fixed $\varepsilon=0.2$, the joint ratio corresponding to the same clipping endpoint changes exponentially with length. Compare sequence length distributions alongside clipping rates.

<a name="sec-13-2-3"></a>

### 13.2.3 DiffRO Straight-Through Gumbel-Softmax Token Optimization

In neural-codec TTS (such as **CosyVoice 3**, `2505.17589`, `25 Hz` `6,561`-code FSQ), online RL faces two severe bottlenecks: every sampled token sequence must run slow flow matching and vocoding just to be scored by external Whisper, and discrete $\arg\max$ sampling blocks backpropagation, forcing high-variance black-box estimators. **Differentiable Reward Optimization (DiffRO, Gao et al., `arXiv:2507.05911`)** turns **Knob 6** of the Master Equation to break both bottlenecks at once.

**Direct Discrete-Token Gradient Pathway**: If our goal is adjusting the TTS LM's logits $\mathbf{z}_t$ over discrete speech tokens, why decode `24 kHz` waveforms only to re-encode them? DiffRO pretrains and freezes a lightweight **Multi-Task Rewarder (MTR)** directly in **discrete `25 Hz` token space** to score ASR, emotion (SER), audio quality (SQA), and speaker attributes—then pushes gradients straight through discrete sampling via two accessible tricks:

1. **The Gumbel-Max Trick & CDF Proof (why $g = -\ln(-\ln u)$?)**: For $u \sim \mathcal{U}(0, 1)$, $g = -\ln(-\ln u)$ has CDF $F(g) = \Pr(u \le e^{-e^{-g}}) = \exp(-e^{-g})$. For independent $g_v$, the event $z_k + g_k > \max_{v\ne k}(z_v + g_v)$ integrates via $\int_{-\infty}^{\infty} e^{-(x-z_k)}\exp\!\bigl(-\sum_v e^{-(x-z_v)}\bigr)\,dx$ (substituting $s = e^{-x}\sum_v e^{z_v}$) to exact $\frac{e^{z_k}}{\sum_v e^{z_v}} = \operatorname{softmax}(\mathbf{z})_k$; replacing hard $\arg\max$ with temperature-$T_g$ $\operatorname{softmax}$ makes sampling differentiable.
2. **Straight-Through (ST) Forward/Backward Split**: Writing $\hat{\mathbf{y}}^{\mathrm{ST}} = \mathbf{y}_{\mathrm{hard}} + \tilde{\mathbf{y}} - \operatorname{sg}(\tilde{\mathbf{y}})$ makes $\tilde{\mathbf{y}} - \tilde{\mathbf{y}} = \mathbf{0}$ **in the forward pass** (emitting exact hard one-hot $\mathbf{y}_{\mathrm{hard}}$ matching frozen MTR's discrete input domain), while **in the backward pass** $\nabla \mathbf{y}_{\mathrm{hard}} = \mathbf{0}$ and $\nabla \operatorname{sg}(\tilde{\mathbf{y}}) = \mathbf{0}$ so gradients glide straight through $\nabla \tilde{\mathbf{y}}$!

**Minimal 2-Token Forward–Backward Example**: Take a $V = 2$ vocabulary with logits $\mathbf{z} = (0.8, 0.2)$, Gumbel noise $\mathbf{g} = (0.4, 0.0)$, and $T_g = 1.0$. Perturbed logits $(1.2, 0.2)$ yield soft probabilities $\tilde{\mathbf{y}} = \operatorname{softmax}(1.2, 0.2) \approx (0.7311, 0.2689)$ and hard forward one-hot $\hat{\mathbf{y}}^{\mathrm{ST}} = (1, 0)$.

Suppose frozen MTR returns downstream loss gradients $\partial \mathcal{L}_{\mathrm{MTR}} / \partial \tilde{\mathbf{y}} = (0.2, 1.0)$ (token 1 has lower WER loss). Computing the soft weighted mean $\bar{g} = 0.7311 \times 0.2 + 0.2689 \times 1.0 = 0.4152$ and plugging into Eq. `(13-11)` gives:

$$
\frac{\partial \mathcal{L}_{\mathrm{MTR}}}{\partial z_1} = 0.7311 \times (0.2 - 0.4152) = \mathbf{-0.1573}, \qquad
\frac{\partial \mathcal{L}_{\mathrm{MTR}}}{\partial z_2} = 0.2689 \times (1.0 - 0.4152) = \mathbf{+0.1573}
$$

Gradient descent subtracts the negative gradient ($z_1 \leftarrow z_1 + 0.1573\eta$), automatically boosting superior token 1 and suppressing inferior token 2 through one transparent analytical chain.

**Straight-Through Gumbel-Softmax & Temperature Bias–Variance Trade-Off**: From step-$t$ logits $\mathbf{z}_t \in \mathbb{R}^{V}$ and i.i.d. Gumbel draws $g_{t,v} = -\ln(-\ln u_{t,v})$ ($u_{t,v} \sim \mathcal{U}(0, 1)$), temperature $T_g > 0$ defines soft relaxation $\tilde{\mathbf{y}}_t \in \Delta^{V-1}$ and straight-through estimator $\hat{\mathbf{y}}_t^{\mathrm{ST}}$:

$$
\tilde{y}_{t,v} = \frac{\exp\!\left((z_{t,v} + g_{t,v}) / T_g\right)}{\sum_{v'=1}^{V}\exp\!\left((z_{t,v'} + g_{t,v'}) / T_g\right)}, \qquad
\hat{\mathbf{y}}_t^{\mathrm{ST}} = \operatorname{one\_hot}\!\left(\arg\max_v \tilde{y}_{t,v}\right) + \tilde{\mathbf{y}}_t - \operatorname{sg}\!\left(\tilde{\mathbf{y}}_t\right)
\tag{13-10}
$$

Using frozen MTR token embeddings $\mathbf{E}_{\mathrm{MTR}} \in \mathbb{R}^{V \times d_{\mathrm{MTR}}}$, differentiable lookup $\tilde{\mathbf{e}}_t = (\hat{\mathbf{y}}_t^{\mathrm{ST}})^\top \mathbf{E}_{\mathrm{MTR}}$ drives multi-task losses plus reference KL anchoring:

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

Applying the scaled Softmax Jacobian $\frac{\partial \tilde{y}_{t,v}}{\partial z_{t,k}} = \frac{1}{T_g}\tilde{y}_{t,k}(\delta_{vk} - \tilde{y}_{t,v})$ (with Kronecker delta $\delta_{vk}$) directly inside the chain rule yields the second line of Eq. `(13-11)` and guarantees logit shift invariance $\sum_{k=1}^{V}\frac{\partial\mathcal{L}_{\mathrm{MTR}}}{\partial z_{t,k}} = 0$. Equation `(13-11)` exposes the classic **bias–variance trade-off controlled by $T_g$** (reparameterization vs. score-function variance proofs appear in Appendix C §23.1):

- **Cold limit.** As $T_g\to0^+$, most samples approach one-hot vectors with a vanishing Jacobian. In a binary example, a noisy score gap of order $T_g$ can produce a large gradient. With a smooth positive gap density near zero, such ties have probability of order $T_g$. Multiplying by a squared gradient of order $1/T_g^2$ gives a contribution of order $1/T_g$. See [Shekhovtsov, `arXiv:2110.03549v2`, Proposition 5](https://arxiv.org/pdf/2110.03549v2#page=7).
- **Hot limit.** As $T_g\to\infty$, the soft distribution approaches uniform. With bounded upstream derivatives, the Jacobian and gradient vanish. This produces bias whenever the true discrete expected gradient is nonzero. Compare variance, bias, and direction together.

With the six-token vocabulary in `E13-04`, enumeration gives the exact discrete expected gradient. Central finite differences on the smooth MTR and KL loss give a maximum elementwise gradient error of `1.03e-10`. Then 350 draws compare pure soft relaxation (Soft), straight-through estimation (ST), and REINFORCE. Variance here sums the component variances. The REINFORCE sample estimate is 0.51733.

At $T_g=1.0$, ST variance is 0.396, almost four times the Soft value of 0.101. Soft differentiates the loss inside the simplex. ST evaluates it at a discrete vertex and backpropagates through the soft Jacobian. Changing the sampled vertex can change the incoming derivative abruptly. The observed $L_2$ error combines systematic bias and sampling noise. Its minimum of 0.10326 at $T_g=0.3$ applies to this sweep.

| Gumbel Temp $T_g$ (`E13-04`) | Soft Var (vs. REINFORCE) | ST Var (vs. REINFORCE) | ST $L_2$ Bias | ST Cosine vs. True |
|---:|---:|---:|---:|---:|
| `0.1` (too cold, variance spike) | `5.70041` (`0.09×`) | `12.08028` (`0.04×`) | `0.17856` | `0.9805` |
| `0.3` | `1.20492` (`0.43×`) | `2.95751` (`0.17×`) | `0.10326` | `0.9821` |
| `0.5` | `0.49626` (`1.04×`) | `1.36836` (`0.38×`) | `0.12416` | `0.9794` |
| **`1.0` (sweet spot)** | **`0.10128` (`5.11×`)** | **`0.39613` (`1.31×`)** | **`0.24030`** | **`0.9707`** |
| `2.0` | `0.01171` (`44.20×`) | `0.08699` (`5.95×`) | `0.37528` | `0.9558` |
| `4.0` (too hot, high bias) | `0.00089` (`583.95×`) | `0.01654` (`31.28×`) | `0.46020` | `0.9422` |


![Figure 57 DiffRO straight-through Gumbel-Softmax temperature sweep comparing gradient bias, variance reduction, and REINFORCE](../figures_en/fig57_ch11_diffro_gumbel_temp.png)

> **Three-Step Figure Guide (Figure 57)**:
>
> 1. **Spot the scissors crossing in panel `(a)`**: Left-axis variance curves (solid blue Soft, dashed green ST) plunge rapidly as $T_g$ rises, while right-axis brown ST $L_2$ bias first falls and then rises (0.17856, 0.10326, 0.12416); at ultra-low `T_g = 0.1`, ST variance exceeds the red dashed REINFORCE baseline by **`23×`** (`12.08 / 0.517`).
> 2. **Check the variance-reduction ratio in panel `(b)`**: Red dashed `1.0×` marks equal variance to REINFORCE, and the pale red region below is worse than black-box policy gradients. Both curves cross safely above `1.0×` only past the `T_g ∈ [0.5, 1.0]` operating band.
> 3. **Check $T_g=1.0$.** The variance reduction factors relative to REINFORCE are 5.11 for Soft and 1.31 for ST. The ST cosine is about 0.971. [Lab 5](../assets/readme/lab/lab05_grpo_diffro_alignment.html?lang=en) uses different sampling settings. Compare trends there and use `E13-04` to reproduce the plotted values.

Empirically, bypassing flow-matching vocoder synthesis and external ASR delivers clear gains: in `arXiv:2507.05911` Table 2, `seed-tts-eval` English WER on `CosyVoice 2.0-SFT` drops from `4.26%` via `+DPO` (`3.28%`) to `+DiffRO-ASR` (`2.57%`), and reaches `zh 0.78% / en 1.89%` on the base model without incurring waveform-level RL's costly forward synthesis bottleneck.

> **Failure boundary.** At $T_g=0.1$ in this example, ST variance exceeds the REINFORCE baseline. Training stability also depends on learning rate, clipping, and the reward model. For unfamiliar speakers or languages, check for distortions missed by the frozen reward model if token rewards rise while blind preference for decoded speech falls.

<a name="sec-13-2-4"></a>

### 13.2.4 2025–2026 Policy Upgrades (`DAPO` / `Dr. GRPO` / `SAPO` / `CISPO`) & Continuous Flow-Matching RL

Building atop GRPO and GSPO, 2025–2026 post-training advanced along two fronts: **single-knob surgical upgrades to GRPO Eq. `(13-5)`** and **online RL for continuous flow-matching and few-step distilled speech generators**.

**1. Equation-Diff Table for Four GRPO-Family Upgrades (`DAPO` / `Dr. GRPO` / `SAPO` / `CISPO`)**

Rather than memorizing four acronyms, read the **equation-diff table** below showing the exact algebraic term each method modifies in Eq. `(13-5)`:

| Algorithm & Source | Exact Change Relative to GRPO Eq. `(13-5)` | Audio RL Pathology Cured | Concrete Numerical Effect |
|---|---|---|---|
| **DAPO** (`2503.14476`) | Asymmetric clip $[1-\varepsilon_l, 1+\varepsilon_h]$ (`0.20 / 0.28`) + set $\beta_{\mathrm{KL}} = 0$ + drop $\sigma_R = 0$ groups + global token mean | Entropy collapse, KL over-constraint on long CoT, zero-grad ties, penalty dilution | Widens upward clip room (`0.20 → 0.28`) and drops reference anchoring for long reasoning |
| **Dr. GRPO** (`2503.20783`) | Replace $1/\lvert y_j\rvert$ with a fixed $1/L_{\max}$ and drop $1/\sigma_R$ for centered $A_j = r_j - \mu_R$ | Verbose wrong answers diluting penalties; tiny-std noise spikes | Reduces length bias and avoids amplification by a small standard deviation |
| **SAPO** (`2511.20347`) | Replace hard $\operatorname{clip}(\cdot)$ with smooth temperature soft gate $g_\tau(\rho_{j,t})$ | Hard-clipping dead zones from sparse MoE ratio jitter | Attenuates outlier ratios smoothly without abrupt zeroing |
| **CISPO** (`2506.13585`) | Set $\beta_{\mathrm{KL}} = 0$ and use $\operatorname{sg}(\operatorname{clip}(\rho_{j,t}, 1-\varepsilon_l, 1+\varepsilon_h)) \cdot \hat{A}_j \ln \pi_\theta$ (tuning upper clip in experiments) | The constant branch of PPO/GRPO can suppress gradients on corrective tokens | Caps the detached IS weight while retaining the gradient path through $\nabla_\theta \ln\pi_\theta$ |

Differentiate $\min(\rho A,\operatorname{clip}(\rho,0.8,1.2)A)$ in Eq. `(13-5)` with respect to $\rho$, excluding KL: at $\rho=1.3$, $A=1$ hits the constant branch with derivative `0` whereas $A=-1$ keeps `-1`; at $\rho=0.7$, derivatives are `+1` and `0`, so zero-gradient plateaus arise only above the upper clip for $A>0$ or below the lower clip for $A<0$, whereas CISPO detaches the clipped ratio weight and still differentiates $\ln\pi_\theta$. Notably, both **DAPO** (§2.3, Eq. `(8)`) and **CISPO** (§3.1, Eq. `(4)`) explicitly omit the reference KL penalty ($\beta_{\mathrm{KL}} = 0$ in Eq. `(13-5)`): during long-CoT verifiable RL, a reasoning policy must diverge substantially from its initial reference $\pi_{\mathrm{ref}}$, so anchoring to $\pi_{\mathrm{ref}}$ throttles exploration and wastes reference forward passes. **Audio transfer boundary**: $\beta_{\mathrm{KL}} = 0$ is effective when objective verifiers guard Thinker reasoning or ASR (RLVR), whereas open-ended spoken Talker generation still requires $\beta_{\mathrm{KL}} > 0$ or explicit prosody/acoustic reward guardrails (§13.2.1 `E13-02`) to prevent prosodic collapse and robotic drawl.

![Figure 158: GRPO, DAPO, SAPO, and CISPO importance-ratio gradient gates plus Dr. GRPO length-bias normalization fix](../figures_en/fig158_ch10_rl_gate_dapo_sapo_cispo.png)

Figure 158 visualizes these four surgical upgrades side by side. In panel `(a)`, GRPO's gradient drops to zero at $\rho = 1.3$, DAPO widens the upper clip to `1.28`, SAPO decays smoothly (`0.422` at $\rho = 1.5$), and CISPO caps the weight at `1.28` while keeping $\nabla\ln\pi_\theta$ active; in panel `(b)`, Dr. GRPO's fixed $1/L_{\max}$ ($L_{\max}=200$) removes GRPO's `10×` penalty dilution across `40 → 400` tokens.

**2. Online RL for Continuous Flow-Matching & Few-Step Distilled TTS**

Modern TTS (Chapter 5) and SFX generators (Chapter 8) rely on continuous Optimal-Transport Flow Matching (OT-CFM / Rectified Flow). Readers often ask: **why cannot we run GRPO directly on a flow-matching TTS model?**

The obstacle is physical: standard flow-matching inference integrates a **deterministic ODE**—given initial noise $\mathbf{x}_1$, the next state $\mathbf{x}_{\tau-\Delta\tau}$ is a zero-width Dirac $\delta$ spike with no stochastic exploration and no finite step log-likelihood $\ln \pi_\theta(\mathbf{x}_{\tau-\Delta\tau} \mid \mathbf{x}_\tau)$. Three 2025 milestones broke this barrier:

- **Flow-GRPO (Liu et al., `arXiv:2505.05470`) & DanceGRPO (Xue et al., `arXiv:2505.07818`)**: Rewrite the deterministic flow ODE into a marginally equivalent reverse-time SDE by injecting tiny Gaussian exploration noise $\sigma_\tau d\bar{\mathbf{w}}_\tau$ along continuous flow time $\tau \in [0, 1]$:

$$
d\mathbf{x}_\tau = \left[\mathbf{v}_\theta(\mathbf{x}_\tau, \tau) - \frac{\sigma_\tau^2}{2}\,\nabla_{\mathbf{x}_\tau}\ln p_\tau(\mathbf{x}_\tau)\right]d\tau + \sigma_\tau\, d\bar{\mathbf{w}}_\tau
$$

Under Flow-GRPO's reverse rectified-flow time ($\tau = 1$ noise to $\tau = 0$ data, i.e., $\tau = 1 - \tau_{\mathrm{OT}}$), linear interpolation $\mathbf{x}_\tau = (1-\tau)\mathbf{x}_0 + \tau\boldsymbol{\epsilon}$ with velocity $\mathbf{v}_\theta \approx \mathbb{E}[\boldsymbol{\epsilon} - \mathbf{x}_0 \mid \mathbf{x}_\tau]$ eliminates $\mathbf{x}_0$ to give $\mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{x}_\tau] = \mathbf{x}_\tau + (1-\tau)\mathbf{v}_\theta$. Applying Tweedie's identity to $\mathbf{x}_\tau \mid \mathbf{x}_0 \sim \mathcal{N}((1-\tau)\mathbf{x}_0, \tau^2 \mathbf{I})$ yields the score $\nabla_{\mathbf{x}_\tau}\ln p_\tau = -\mathbb{E}[\boldsymbol{\epsilon}\mid\mathbf{x}_\tau]/\tau = -[\mathbf{x}_\tau + (1-\tau)\mathbf{v}_\theta]/\tau$ for $0 < \tau < 1$.

Substituting this score into the reverse SDE and taking one backward Euler–Maruyama step $d\tau = -\Delta\tau$ ($\Delta\tau > 0$) yields transition $\mathcal{N}(\boldsymbol{\mu}_\theta(\mathbf{x}_\tau, \tau),\, \sigma_\tau^2\Delta\tau\,\mathbf{I})$ with explicit mean $\boldsymbol{\mu}_\theta(\mathbf{x}_\tau, \tau) = \mathbf{x}_\tau - \bigl[\mathbf{v}_\theta + \frac{\sigma_\tau^2}{2\tau}(\mathbf{x}_\tau + (1-\tau)\mathbf{v}_\theta)\bigr]\Delta\tau$ and log-likelihood $-\frac{\|\mathbf{x}_{\tau-\Delta\tau} - \boldsymbol{\mu}_\theta\|^2}{2\sigma_\tau^2 \Delta\tau} + \text{const}$ for fixed $\sigma_\tau > 0$.

**1D Numeric Step & Singularity Boundary**: Take $\tau = 0.5, \Delta\tau = 0.1, \sigma_\tau = 0.2, x_\tau = 1.0$, velocities $v_{\mathrm{old}} = 0.8, v_\theta = 0.9$, and sampled state $x_{\tau-\Delta\tau} = 0.88$. With $\sigma_\tau^2/(2\tau) = 0.04$ and step variance $\sigma_\tau^2\Delta\tau = 0.0040$, the means evaluate to $\mu_{\mathrm{old}} = 0.9144$ and $\mu_\theta = 0.9042$, giving log-ratio $\ln\rho = -\frac{(0.88 - 0.9042)^2 - (0.88 - 0.9144)^2}{2\times 0.0040} = +0.0747$ and GRPO ratio $\rho = e^{0.0747} = \mathbf{1.0776}$. Guard against **dual singularities**: as $\tau \to 0^+$ the $1/\tau$ score explodes, and as $\sigma_\tau \to 0^+$ the $2\sigma_\tau^2\Delta\tau$ denominator vanishes; schedules therefore set $\sigma_\tau = a\sqrt{\tau/(1-\tau)}$ and omit RL updates on the terminal $\tau \to 0$ step. `F5R-TTS` (`arXiv:2504.02407`) instead predicts flow-target Gaussian parameters directly with a weighted `1 - WER` and speaker-similarity GRPO reward.

- **DMOSpeech (Li et al., `arXiv:2410.11097`) & DMOSpeech 2 (Li et al., `arXiv:2507.14988`)**. DMOSpeech combines distribution matching distillation (DMD2) with CTC and speaker verification losses for four-step synthesis. DMOSpeech 2 also uses GRPO to optimize its duration predictor. The student normally takes four steps. Teacher-guided sampling uses about 6–14 teacher steps followed by 2–3 student steps.

<a name="sec-13-2-5"></a>

### 13.2.5 Audio RL Algorithm Selection Matrix & Scope Boundary Notice

The decision matrix below aligns every preference and RL method from §12.3–§13.2 by data format, compute footprint, and failure profile (see `HB-03 §2.6` for multi-GPU `ms-swift`, `verl-omni`, and `TRL` flags):

| Algorithm Family & Exemplars | Data & Reference Requirements | Core Strength | Audio Failure Boundary | Best-Fit Audio Workloads |
|---|---|---|---|---|
| **DPO** (SpeechAlign / Tango 2 / Emo-DPO / OpenOmni) | Offline pairs + $\pi_{\mathrm{ref}}$ | Simplest implementation, stable VRAM | Length mismatch causes duration bias; static ceiling | Talker stability, emotion control, T2A ranking |
| **SimPO** (`2405.14734`) | Offline pairs, **no $\pi_{\mathrm{ref}}$** | Length normalization fixes duration bias; saves VRAM | No reference anchor; high $\beta_{\mathrm{SimPO}}$ causes drift | Expressive TTS / podcasts with wide duration spread |
| **KTO / TKTO** (`2402.01306` / `2510.05799`) | **Unpaired** binary feedback + $\pi_{\mathrm{ref}}$ | Directly mines production thumbs-down logs; token-level fixes | Sensitive to class balance and $z_0$ estimation | Live TTS telemetry error correction & rare-word repair |
| **GRPO** (R1-AQA / Audio-R1 / Hibiki-Zero) | Online $G$ rollouts + verifier + $\pi_{\mathrm{ref}}$ | Eliminates Critic VRAM; optimizes WER/tIoU directly | All-tie zero-variance collapse, length bias, MoE jitter | Dense-backbone audio QA, timestamping, translation |
| **DAPO / Dr. GRPO / SAPO / CISPO** | Online $G$ rollouts + dynamic filter/soft gate | Address stalled updates on ties, length bias or zero surrogate gradients from hard clipping | Needs tuned clip-high or dynamic batch throughput | Long-CoT acoustic reasoning & multi-step voice tools |
| **GSPO** (`2507.18071`) | Online groups of $G$ rollouts and sequence ratios | Averaging log ratios can damp isolated routing spikes | Calibrate clipping for length and update size | Sparse MoE post-training |
| **Flow-GRPO / DanceGRPO / DMOSpeech 2** | ODE→SDE flow rollouts + acoustic metrics | Enables online RL on continuous flow & few-step TTS | Over-large SDE noise erodes high-frequency fidelity | Rectified Flow / CFM speech and SFX synthesis |
| **DiffRO** (`2507.05911`) | Frozen token MTR and Gumbel-Softmax | Bypasses vocoder decoding during training | Low temperatures can raise variance and a frozen MTR can miss distortions | Multi-objective discrete-token TTS alignment |
| **DuplexPO / MGRD / Rubric RLHF** (§13.3 `[★★]`) | Critical-window mask / grounding / Gen-RM | Decouples timing; fixes CoT drift & "answering-machine" trap | Needs clean window bounds & calibrated rubric judges | Full-duplex interruption, deep reasoning & chat |
| **VRPO** (origin **LLaDA 1.5** `2505.19223`; audio **DIFFA-2** `2601.23161`) | Absorbing discrete diffusion antithetic ELBO | Cuts likelihood-estimation variance in masked diffusion | Applies solely to masked discrete diffusion LMs | **Complete derivation in Chapter 17 §17.3** |

> **Scope Boundary Notice**: Discrete diffusion audio LMs—such as **DIFFA-2** (`arXiv:2601.23161`), which adopts **VRPO** originated by **LLaDA 1.5** (`arXiv:2505.19223`)—lack exact autoregressive token likelihoods and rely on absorbing-state continuous-time ELBOs with antithetic sampling. Complete derivations reside in **[Chapter 17 §17.3](17_continuous-and-diffusion-audio-lm.md#sec-17-3)** and **[Appendix C §23.2](23_appendix-advanced-math.md#sec-23-2)**.

---

<a name="sec-13-3"></a>

## 13.3 `[★★ Advanced]` Full-Duplex RL, Grounded Filtering, 2026 Post-RLVR Audio RLHF & Distributed Stability

> **Dual-Track Note**: This section targets researchers and systems engineers tackling full-duplex RL, grounded long-horizon reasoning, Post-RLVR generative reward models, and multi-GPU omni clusters. First-pass readers may jump straight to §13.4. Multi-node CLI commands for `ms-swift`, `verl-omni`, `TRL`, and `OpenRLHF` live in [HB-03](../codes/chapters/ch00/research_en/03_training_sft_and_rl_recipes.md) and [HB-07 Workshop 2](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md).

Pushing RL from single-turn QA and static TTS to **live full-duplex dialogue**, **open-ended multi-turn voice chat**, and **30B+ sparse MoE clusters** surfaces four obstacles: timing gradients eroding text IQ, shortcut text-surrogate reasoning, pure verifiable rules flattening models into robotic "answering machines," and heterogeneous audio heads deadlocking under ZeRO sharding. Below we unpack all four 2025–2026 breakthroughs.

<a name="sec-13-3-1"></a>

### 13.3.1 DuplexPO & FCDR Decoupling on Dynamics-Critical Windows

[Chapter 9](09_full-duplex-dialogue.md) formalizes the five full-duplex interaction states and barge-in dynamics. **WavReward** (`2505.09558`) scores dialogue quality, **ORISE** (COLM 2025) automates online labeling, and **Dual-Axis GRM** (`2604.14920`) separates content from timing. **Multi-Faceted Interactivity Alignment** (Ohashi et al., `arXiv:2606.11167`) targets pauses, turn-taking, backchannels and interruptions. To study the **Intelligence–Dynamics Trade-Off**, track both interaction and OpenBookQA or MMSU scores. Cross-system differences alone cannot establish that rewarding interruptions across all tokens harms reasoning.

**DuplexPO** (Li et al., `arXiv:2607.07148`) optimizes *when to speak* separately from *what to say*. The window limits which positions contribute directly to the policy loss. Updates to shared parameters can still affect other positions.

In a five-minute conversation, select **Dynamics-Critical Windows $W_i$** around turn boundaries, backchannels and user interruptions. DuplexPO computes the policy loss only on sampled tokens inside these windows. A KL term limits deviations from the rollout behavior policy. In Table 4, the SFT baseline and DuplexPO scored 72.2% and 73.7% on OpenBookQA, respectively, and 54.9% and 56.2% on MMSU.

> **Seamless Bridge from Chapter 9 Full-Duplex Physics**: Recall the five-state full-duplex machine (`IDLE / LISTEN / WAIT / SPEAK / DUAL`) and transition-relevance places (TRPs) built in [Chapter 9 §9.1–§9.4](09_full-duplex-dialogue.md#sec-9-1): non-turn-taking backchannels ("uh-huh/okay", `bc`) require holding steady speech without stalling, whereas genuine user barge-ins require immediate yield. Below, `FCDR` maps Chapter 9's four measurable physical quantities—onset frame error $\lvert e \rvert$, post-barge-in tail frames $n_{\mathrm{tail}}$, backchannel compliance $\mathrm{bc} \in \{0, 1\}$, and anti-silence/chatter regularization $c$—directly into policy-gradient updates over critical windows $W_i$.

**Four-Factor FCDR Decomposition (Equation Before Numbers)**: Inside $W_i$, the **Factorized Conversational Dynamics Reward (FCDR)** decomposes rollout $k$'s temporal credit into four orthogonal terms:

$$
R_{\mathrm{FCD}}^{(i,k)}
= \lambda_{\mathrm{on}}\, m_{\mathrm{on}}^{(i)}\, R_{\mathrm{on}}^{(i,k)}
+ \lambda_{\mathrm{bc}}\, m_{\mathrm{bc}}^{(i)}\, R_{\mathrm{bc}}^{(i,k)}
+ \lambda_{\mathrm{off}}\, m_{\mathrm{off}}^{(i)}\, R_{\mathrm{off}}^{(i,k)}
+ \lambda_{\mathrm{reg}}\, R_{\mathrm{reg}}^{(i,k)}
\tag{13-12}
$$

The three binary gates $(m_{\mathrm{on}}^{(i)}, m_{\mathrm{bc}}^{(i)}, m_{\mathrm{off}}^{(i)}) \in \{0, 1\}^3$ map conversational dynamics cleanly across three canonical events alongside the always-on chatter regularizer $R_{\mathrm{reg}}^{(i,k)}$: normal turn onset sets **`(1, 0, 0)`** to activate exponential onset reward $R_{\mathrm{on}}^{(i,k)}$ over lag $e_{i,k} = \Delta(\hat{g}_{i,k} - g_i)$; non-intrusive backchannels set **`(0, 1, 0)`** to activate $R_{\mathrm{bc}}^{(i,k)}$; user barge-ins set **`(0, 0, 1)`** (pure yield tail penalty $R_{\mathrm{off}}^{(i,k)}$) or **`(1, 0, 1)`** (yield plus resumption onset). Primary-source boundary: exact $(\lambda_{\mathrm{on}}, \lambda_{\mathrm{bc}}, \lambda_{\mathrm{off}}, \lambda_{\mathrm{reg}})$ and kernel bandwidths are `[not disclosed in paper]`; both the inline worked example below and `E13-05` use illustrative weights matching the published structure.

**Inline 12-Token Prose Worked Example**: Plugging Eq. `(13-12)` into an interruption window $W_i$ spanning steps `3, 4, 5` of a $T=12$-token reply (leaving 9 plain semantic steps outside), use $G = 4$ rollouts and active event gates $(m_{\mathrm{on}}, m_{\mathrm{bc}}, m_{\mathrm{off}}) = (1, 0, 1)$.

In the illustrative structure, onset reward is $R_{\mathrm{on}} = e^{-0.35|e|}$, tail penalty $R_{\mathrm{off}} = -n_{\mathrm{tail}}$, and chatter penalty $R_{\mathrm{reg}} = -c$, with weights `(1.0, 0.8, 0.5, 0.25)`. Across four rollouts with onset errors `[0, 2, 4, 7]`, stop-tail leaks `[0, 1, 3, 6]`, and chatter counts `[0, 0, 1, 2]`, Rollout 2 ($e = 2, n_{\mathrm{tail}} = 1, c = 0$) evaluates to:

$$
R_{\mathrm{FCD}}^{(i, 2)} = 1.0 \times e^{-0.35 \times 2} - 0.5 \times 1 - 0.25 \times 0 = 0.4966 - 0.5000 = \mathbf{-0.0034}
$$

Evaluating all four rollouts yields FCDR scores `[+1.0000, -0.0034, -1.5034, -3.4137]` and population-standardized (`ddof=0`) clipped advantages `[+1.1902, +0.5871, -0.3145, -1.4628]`, while surrogate derivatives on all 9 outside semantic tokens equal exact **`0.0`**.

> **Parameter Isolation Note (12-Token Prose Example vs. `E13-05` 10-Token CLI)**: The walkthrough above is the **12-token inline prose toy example** ($T=12$, $\lvert e\rvert=[0, 2, 4, 7]$, $n_{\mathrm{tail}}=[0, 1, 3, 6]$, `ddof=0` advantages `[+1.1902, +0.5871, -0.3145, -1.4628]`). By contrast, **`E13-05` is a standalone 10-token CLI verification setup** ($T=10$, window indices $\{2, 3, 4\}$, $\lvert e\rvert=[0, 1, 3, 6]$, $n_{\mathrm{tail}}=[0, 1, 4, 8]$, `ddof=0` advantages `[+1.0881, +0.7066, -0.3031, -1.4916]`, clipped policy gradient norm `0.08571`). Do not mix parameters across the two.

Equation (13-13) illustrates this update using the rollout behavior policy as the reference. Group-normalized advantages clip to $[-5, 5]$ to tame long-tail outliers, and policy updates sum strictly over $t \in W_i$:

$$
\begin{aligned}
&A_{i,k} = \operatorname{clip}\!\left(\frac{R_{\mathrm{FCD}}^{(i,k)} - \mu_i}{\sigma_i + \delta},\; -5,\; 5\right), \\
&\mathcal{J}_{\mathrm{DuplexPO}}(\theta) = \mathbb{E}_{W_i}\!\Biggl[
\frac{1}{G}\sum_{k=1}^{G}\frac{1}{|y_{i,k}|}\sum_{t \in W_i}
\min\!\Bigl(\rho_{i,k,t}(\theta) A_{i,k}, \\
&\qquad\qquad \operatorname{clip}\!\left(\rho_{i,k,t}(\theta), 1-\varepsilon, 1+\varepsilon\right) A_{i,k}\Bigr)
- \beta_{\mathrm{KL}}\, D_{\mathrm{KL}}\!\left(\pi_\theta \,\|\, \pi_{\mathrm{ref}}\right)
\Biggr]
\end{aligned}
\tag{13-13}
$$

Equation `(13-13)` guarantees an exact algebraic invariant: for every outside semantic token $t \notin W_i$, the surrogate derivative is strictly zero. Experiment `E13-05` confirms exact `0.0` outside-window semantic gradient leakage versus `0.08571` in-window gradient norm.

Two subtle mechanics govern stability: first, dividing by full reply length $|y_{i,k}|$ rather than window length $|W_i|$ scales timing gradients by the occupancy ratio $|W_i|/|y_{i,k}|$ (gentler timing steps on long replies, whereas normalizing by $|W_i|$ stays length-invariant); second, global KL across the full sequence acts as an **anti-drift anchor** countering indirect shared-parameter drift outside $W_i$—e.g., at an outside binary prediction $p=0.8, q=0.5$, unit-weight KL supplies a restoring logit derivative $p(1-p)\ln 4 = 0.16\ln 4$.

Table 2 in `arXiv:2607.07148` reports Fisher yield rates of 98.7% for full turns and 100% for backchannels with DuplexPO. Full-Duplex-Bench v3 measures whether the agent yields before the user resumes speaking. Table 3 reports 100% on that metric. In `E13-05`'s simulation, naive global RL lifts yielding from `76.0%` to `97.09%` while dragging reasoning down to `69.08%`, whereas DuplexPO reaches **`99.38%`** yielding and **`78.12%`** reasoning retention (**`+9.04`** percentage points saved).


![Figure 58 Simulated yield and reasoning retention with a critical-window mask](../figures_en/fig58_ch11_duplexpo_fcdr_pareto.png)

> **Three-Step Figure Guide (Figure 58)**:
>
> 1. **Panel (a) is a simulation.** Yield starts at 76.0%. Global updates end near 97.1% yield and 69.1% reasoning retention. Windowed updates end near 99.4% and 78.1%. Initial reasoning retention is 78.4% in the illustration and 78.5% in `E13-05`. These scores illustrate an assumed trade-off. See the start of this section for the paper’s OpenBookQA and MMSU results.
> 2. **Panel (b).** At 12.5 Hz, 4.8 seconds give 60 frames. The mask indicates which frames enter the surrogate objective directly. Global updates include all 60 frames. Even a selected frame’s gradient depends on advantage and clipping.
> 3. **Find the interruption at 2.56 seconds.** Windowed updates select eight nearby frames spanning 640 ms. The surrogate derivative with respect to each outside log probability is zero. Shared weights and the global KL term can still change outputs at other positions.

> **Failure boundary.** Shift the window in either direction and check whether it still covers the interruption onset. Evaluate derivatives at the original semantic positions. When the window misses the event, a zero derivative outside it says little about timing quality.

<a name="sec-13-3-2"></a>

### 13.3.2 MGRD Acoustic-Grounding Rejection Filtering & Iterative Distillation

Chapter 7 §7.4 diagnosed "Inverted Scaling" in audio chains of thought via attention dilution, where models turn `<think>` traces into audio-blind **Surrogate Text Thinking (STT)**. At the training level, **Step-Audio-R1** (`arXiv:2511.15848`) fixes this directly through **Modality-Grounded Reasoning Distillation (MGRD)**.

Why does standard accuracy-only GRPO fail against text surrogates? On four-way multiple-choice audio QA or guessable scenarios, an audio-blind trace that guesses the right letter still receives **full positive advantage**, actively reinforcing "ignore the audio, guess from text" shortcuts. MGRD seals that loophole with two coupled gates:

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

MGRD cycles through four iterative steps: cold-start SFT, rollout sampling with Eq. `(13-14)` acoustic-grounding rejection filtering at outer round $m = 1,\dots,M$, self-distillation SFT on accepted grounded traces $\mathcal{D}_{\mathrm{ATT}}^{(m)}$, and composite-reward GRPO.

Step-Audio-R1 ablations also prove that strict `<think>...</think>` formatting reward $r_{\mathrm{fmt}}$ is mandatory to prevent reasoning-length collapse across rounds. Primary-source boundary: exact $\lambda_g$ and outer iteration count $M$ are `[not disclosed in paper]`.

To make the contrast between audio-blind **Surrogate Text Thinking (STT)** and genuine **Acoustic-Anchored Thinking (ATT)** concrete, consider a sarcastic recording where the speaker drawls *"Great!"* over a brief scoff and distant siren:

- **Text-Shortcut Trace (STT, rejected by MGRD)**: `<think>The transcript says "Great!", which lexically expresses positive praise, so the sentiment is positive...</think>`—even if it guesses the multiple-choice answer by luck, it never listened to the audio.
- **Acoustic-Anchored Trace (ATT, passed by MGRD)**: `<think>Between 0.8 and 1.4 s, the vowel in "Great" drops abnormally in pitch and stretches into a drawl followed by a short scoff, clashing with the literal words—true intent is sarcastic.</think>`

How is acoustic grounding $r_{\mathrm{ground}}(y_{\mathrm{think}, j}, \mathbf{X}_a)$ scored automatically? Two complementary checks work together: an acoustic evidence verifier checks whether cited timestamps, pitch shifts, pauses, or sound events match measured waveform cues; and a **counterfactual audio-masking test** blanks out $\mathbf{X}_a$ leaving only text—if the trace still reaches the same conclusion effortlessly, it relied on a text shortcut rather than physical sound.

Experiment `E13-06` compares both methods across 8 rollouts (3 genuinely grounded correct traces, 2 lucky ungrounded text-surrogate guesses, and 3 wrong traces):

- **Naive accuracy-only GRPO**: Retains all 5 correct traces (mean grounding only `0.5900`) and hands the 2 ungrounded shortcuts an identical **`+0.7746`** positive advantage.
- **MGRD filtering + composite reward**: Rejects both shortcuts cleanly, lifting distilled corpus grounding to **`0.8500`**, while at $\lambda_g = 0.60$ steering dominant GRPO advantage **`+0.9884`** onto grounded reasoning and halving shortcut advantage to **`+0.3565`**.

One can solve for `E13-06`'s **exact operating window** in closed form: group mean reward is $\mu_R = 0.80 + 0.50\lambda_g$, the two shortcuts average $1.20 + 0.20\lambda_g$, and the high-grounding wrong trace ($r_{\mathrm{acc}}=0, r_{\mathrm{ground}}=0.60$) scores $0.20 + 0.60\lambda_g$. Pushing shortcut advantage strictly negative demands $1.20 + 0.20\lambda_g < 0.80 + 0.50\lambda_g \iff \lambda_g > 4/3 \approx \mathbf{1.33}$ (at $\lambda_g = 1.50$, shortcut mean advantage flips to **`-0.0611`** while grounded traces climb to `+1.1297`); keeping the high-grounding wrong trace below lucky correct shortcuts demands $0.20 + 0.60\lambda_g < 1.20 + 0.20\lambda_g \iff \lambda_g < \mathbf{2.50}$. MGRD therefore operates cleanly inside **`1.33 < λ_g < 2.50`**.

![Figure 124: Dual-axis gradient gating comparing DuplexPO frame-level window masking (m_t) against trajectory-level acoustic-judge gating (w_i) in an RLVR loop](../figures_en/fig124_concept_duplexpo_mgrd_windows.png)

> **Three-Step Figure Guide (Figure 124)**:
>
> 1. **Frame mask in panel (a).** The rows show the user, the system, and the FCDR mask. Around the interruption and the system’s `<sil>` response, $m_t=1$. Other positions have $m_t=0$ and make no direct contribution to this policy term.
> 2. **Follow panel `(b)`'s trajectory-level acoustic-judge gate ($w_i \in \{0,1\}$) and RLVR loop**: Group rollouts $y_1\dots y_4$ pass in parallel through the objective RLVR verifier ($r_i \in \{0,1\}$) and counterfactual audio-stripping judge ($w_i \in \{0,1\}$), discarding text shortcut $y_1$ ($w_1=0$) and zero-variance group $y_4$ while updating on grounded $y_2, y_3$ (for the sarcasm trace see [Chapter 7 Figure 111](07_audio-understanding-reasoning.md#sec-7-4-2)).
> 3. **Combined update at lower right.** Multiplying trajectory weight $w_i$ and frame mask $m_t$ gives $\nabla_\theta J \propto \frac{1}{G}\sum_i w_i \hat{A}_i \sum_t m_t \nabla_\theta \ln \pi_\theta(y_{i,t})$. This selects contributions to the sum. Compare outputs on matched questions before and after training to check whether shared parameters changed semantic performance.

<a name="sec-13-3-3"></a>

### 13.3.3 The 2026 Post-RLVR Shift: From the "Verifiable Reward Trap" to Rubric Audio RLHF

Inspired by text math reasoning, 2025 audio post-training bet heavily on rule-based Reinforcement Learning with Verifiable Rewards (RLVR). Two landmark empirical studies from late 2025 and 2026 redrew the limits of pure RLVR for speech.

First, **Omni-R1** (Rouditchenko et al., `arXiv:2505.09439`) ran a striking ablation: fine-tuning an audio LLM via **text-only GRPO** without any audio input still yielded substantial gains on audio multiple-choice benchmarks. This proved that pure MCQ RLVR gains can largely reflect text-formatting polish and option-elimination priors rather than deeper acoustic perception.

Next, **Step-Audio-R1.5** (Zhang et al., `arXiv:2604.25719`, 32B closed weights—distinct from Dual-Brain streaming `Step-Audio-R1.1` and open `Step-Audio-R1`) diagnosed the **"Verifiable Reward Trap."**

Optimizing aggressively against closed-form verifiers (MCQ letters, discrete labels, or bare WER) compresses rich, continuous human speech into rigid text outputs. Models top objective leaderboards yet degrade into stiff **"answering machines"** lacking prosodic flow, emotional continuity, and multi-turn conversational immersion.

Frontier 2026 pipelines escaped this trap by pivoting toward **Post-RLVR Rubric Audio RLHF and a three-pillar post-training stack**:

1. **Rubric-Based Generative-RM Audio RLHF (`Step-Audio-R1.5`, Text-Output `AQTA`)**: Operating in audio-in / text-out (`AQTA`, `arXiv:2604.25719`) mode, a rubric-guided generative reward model scores acoustic correctness, multi-turn empathy, and conversational text phrasing (`R1.5` itself emits text rather than speech waveforms). `Step-Audio-R1.5` attains a **`77.97`** 8-benchmark average—including **`79.03` on `MMSU`**, **`98.30` on `Big Bench Audio`**, **`77.90` on `MMAU`**, and **`41.15`** on **Audio MultiChallenge** (`arXiv:2512.14865`).
2. **Task-specific acoustic RLHF and multi-token decoding**. **StepAudio 2.5** (Lin et al., `arXiv:2605.23463`) shares an audio-language backbone. ASR uses verifiable multi-token decoding to improve transcription efficiency. TTS combines preference-based RLHF with contextual supervision. Realtime dialogue uses a generative reward model and interaction criteria.
3. **The 2026 Audio Post-Training Triad**: Production stacks combine three engines—**RLVR (`DAPO` / `GSPO` / `MGRD`)** for objective localization, reasoning, and tool accuracy; **Rubric Generative-RM Audio RLHF** for empathetic text replies (`R1.5`) and live vocal prosody (`StepAudio 2.5`); and **`DiffRO` / `Flow-GRPO` / `DMOSpeech 2`** for direct token and flow waveform fidelity.

What does a practical **Spoken Output Rubric** (for speech-emitting branches such as `StepAudio 2.5` Realtime) look like? Below is a four-axis acoustic scorecard for an anxious user saying *"I have an exam tomorrow and I'm too stressed to sleep"*:

| Spoken Rubric Axis | High-Score Behavior (Reward `+1`) | "Answering-Machine" Failure (Penalty `-1`) |
|---|---|---|
| **1. Acoustic Empathy & Pacing** | Slightly slower, warm tone opening with genuine emotional reassurance | Cold newscaster cadence racing through a textbook stress checklist |
| **2. Spoken Conciseness** | Fits within `20–25 s` using natural short breath-phrased sentences | Recites "First, second, third..." for ninety uninterrupted seconds |
| **3. Actionable Micro-Step** | Offers 1–2 immediate actions (box breathing or locking key notes) | Generic platitudes or off-topic factual trivia |
| **4. Zero Text / Robotic Artifacts** | No vocalized Markdown symbols and no mechanical catchphrase loops | Reads asterisks/colons aloud or lapses into robotic syllable drawl |

<a name="sec-13-3-4"></a>

### 13.3.4 MoE Expert Parallelism (EP), DeepSpeed ZeRO-2/3 Audio-Head Boundaries & VRAM Budgets

Deploying these algorithms on multi-GPU clusters requires accounting for four systems realities driven by **audio sequence inflation** and **heterogeneous multimodal heads**:

1. **Frame rate sets the long-context VRAM floor**: Compared to `~3.5 tok/s` text, raw `50 Hz` encoders emit `30,000` tokens per 10 minutes; `25 Hz` (CosyVoice / Step-Audio) emits `15,000`; `12.5 Hz` (Mimi / GLM-4-Voice / Kimi-Audio / Qwen3-Omni AuT) compresses to `7,500`; `6.25 Hz` patching (MiMo-Audio) drops to `3,750`. Long-window jobs require FlashAttention `varlen` packing plus activation checkpointing.
2. **BF16 stability & mixed-precision AdamW VRAM breakdown**: Deep Conformers, log-Mel normalization, Gumbel-Softmax, and Schulman KL exponentials overflow FP16 scaling into NaNs readily, making **`bfloat16`** compute with **`fp32`** optimizer states the industry standard. Where do the **`16 bytes/param`** come from, and what does each ZeRO stage shard? Breaking down the ledger makes it unmistakable:

    | Stored State | Precision & Bytes/Param | ZeRO-0 (None) | ZeRO-1 (Opt) | ZeRO-2 (Opt+Grad) | ZeRO-3 (All) |
    |---|---:|---|---|---|---|
    | **Forward Weights** | BF16 · **`2 B`** | Full | Full | Full | Sharded $1/P_{\mathrm{DP}}$ |
    | **Backward Gradients** | BF16 · **`2 B`** | Full | Full | Sharded $1/P_{\mathrm{DP}}$ | Sharded $1/P_{\mathrm{DP}}$ |
    | **FP32 Master + Adam $m, v$** | FP32 · `4+4+4 = 12 B` | Full | Sharded $1/P_{\mathrm{DP}}$ | Sharded $1/P_{\mathrm{DP}}$ | Sharded $1/P_{\mathrm{DP}}$ |
    | **Per-Param GPU Total** | **`16 B` total** | `16` | `4 + 12/P` | `2 + 14/P` | `16/P` |

    Given total parameters $N$, data parallelism $P_{\mathrm{DP}}$, expert parallelism $P_{\mathrm{EP}}$, and expert share $f_{\mathrm{exp}}$, local parameter count is $N_{\mathrm{loc}} = N(1 - f_{\mathrm{exp}} + f_{\mathrm{exp}}/P_{\mathrm{EP}})$.

    In checkpointed activation Eq. `(13-15)`, **$2 L_{\mathrm{lyr}}$** stores one BF16 input boundary tensor per layer (`2 B × L`), while **`34`** approximates the transient peak bytes needed to recompute one Transformer block's attention, FFN, and norm activations during backprop (see Chapter 14 and Megatron activation accounting):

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

    For LoRA with frozen BF16 base weights (`2 B`/param) and trainable adapter fraction $f_{\mathrm{lora}}$ carrying `2 B` gradients plus `12 B` FP32 AdamW states (`14 B`), static VRAM simplifies to $M_{\mathrm{static}}^{\mathrm{LoRA}} = \frac{(2 + 14 f_{\mathrm{lora}}) N_{\mathrm{loc}}}{2^{30}}\ (\mathrm{GiB})$. At 7B and $f_{\mathrm{lora}} = 0.015$, static memory equals $(2 + 14\times 0.015)\times 7\times 10^9 / 2^{30} = \mathbf{14.41\ \mathrm{GiB}}$, plus `3.06 GiB` checkpointed 8K activations for **`17.47 GiB`** total. Experiment `E13-07` audits per-GPU VRAM at `S=8192` with activation checkpointing for dense 7B and sparse 30B-A3B MoE (strictly separating decimal GB vs. binary GiB per `N7`):

    | Model & Parallel Layout (`E13-07`, `S=8192` + Ckpt) | Static + Activation VRAM / GPU (GiB) | Hardware Tier & Systems Notes |
    |---|---:|---|
    | 7B full-param 1×GPU ZeRO-0 (static floor `104.31 GiB` / `112.0 GB`) | `107.37 GiB` | Includes `3.06 GiB` activations; exceeds single `80 GiB` H100/A100 |
    | 7B full-param 4×GPU ZeRO-2 | `38.92 GiB` | Fits `4×48/80 GiB` comfortably; **safe with Talker audio heads** |
    | 7B full-param 4×GPU ZeRO-3 | `29.14 GiB` | Saves `~9.8 GiB` weight VRAM; guard against Talker gather deadlocks |
    | 7B BF16 LoRA 1×GPU (`1.5%` trainable) | `17.47 GiB` | Runs audio SFT & lightweight alignment on one `24 GiB` consumer GPU |
    | 30B-A3B MoE (48L, `88%` experts) 8×GPU `EP=4` + `DP=2` ZeRO-2 | `87.53 GiB` | Simplified $P_{\mathrm{DP}}=2$ sharding; sharding non-experts across all 8 GPUs saves `~17.6 GiB` |

3. **DeepSpeed ZeRO-2 vs. ZeRO-3 Audio-Head Compatibility & Megatron EP**: Official `ms-swift` recipes for Qwen2.5/3-Omni expose one sharp systems boundary: under **DeepSpeed ZeRO-3** full parameter sharding, conditional branching or dynamic Talker execution can trigger cross-rank all-gather deadlocks or gradient mismatches. Thinker-only training under ZeRO-3 or Megatron-Core therefore mandates `ENABLE_AUDIO_OUTPUT=0`; joint Thinker+Talker tuning should default to **DeepSpeed ZeRO-2** or Megatron-Core with expert parallelism `EP`, grouped GEMM, and sequence parallelism.
4. **Differential Cross-Modal Learning Rates & Global Grad-Norm Clipping**: Why cannot every module share one learning rate? Picture loss curvature (Hessian $H$): a freshly initialized audio projector sits in a **wide shallow bowl** ($H = 4$) needing large steps, whereas a trillion-token pretrained LLM sits inside a **steep narrow canyon** ($H = 180$) whose stability ceiling is $\eta < 2 / H = 0.011$—any larger step vaults across the canyon wall and diverges exponentially! In `E13-08` (initial loss `47.6250`), a uniform `0.08` LR sends max LLM step to `3.24e+44`, whereas differential LRs (e.g., MiMo-Audio `2e-4` projector vs. `3e-5` LLM) plus global norm clipping (7 clip events, max LLM step `0.0367`) converge smoothly to **`0.0003`** in 40 steps.

The table below maps major 2025–2026 open audio/omni training stacks; full multi-GPU YAML recipes live in [HB-03](../codes/chapters/ch00/research_en/03_training_sft_and_rl_recipes.md), and the 500-clip bilingual `ms-swift` LoRA capstone lives in [HB-07 Workshop 2](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md):

| Training Framework | Core Role & Native Audio/Omni Coverage | Primary Training & RL Features | Selection Boundary |
|---|---|---|---|
| **`ms-swift`** | All-round leader; native support for Qwen2-Audio, Qwen2.5/3-Omni, MiniCPM-o | SFT, LoRA, DPO, GRPO/GSPO/DAPO/SAPO, Megatron EP | Fastest omni SFT & RL path; set `ENABLE_AUDIO_OUTPUT=0` on ZeRO-3 |
| **`verl` / `verl-omni`** | Multi-node distributed RL engine (FSDP + vLLM/SGLang hybrid rollouts) | High-throughput GRPO, GSPO, DAPO, AV RL | Top choice when online rollout throughput bottlenecks multi-node RLVR |
| **`TRL` / `OpenRLHF`** | Hugging Face post-training library & Ray+vLLM distributed RLHF engine | `Dr. GRPO`/`DAPO` loss plugins, Rubric Gen-RM Audio RLHF | Fast mid-scale ablations (TRL) & 30B+ Generative-RM RLHF (OpenRLHF) |
| **`Lhotse` + `NVIDIA NeMo`** | Industrial speech data layer (`Shar`, `DynamicCutSampler`) & SALM training | Million-hour bucketing, resumable state, Megatron scale | Foundation for ultra-scale ASR/SpeechLM data pipelines |
| **`Amphion` / `CosyVoice`** | Speech/music generation, codecs, and `Emilia-Pipe` curation | 6-stage wild curation, flow-matching TTS, DiffRO | Top toolkit for TTS corpus building & differentiable token RL |
| **`SLAM-LLM` / `ESPnet` / `LLaMA-Factory`** | Modular academic SpeechLM suites & low-friction YAML single-GPU tuning | Fast encoder+adapter ablations, single-GPU LoRA/QLoRA/DPO | Small/mid-compute research & rapid voice prototyping |

<a id="omni-mini-8b"></a>

> **🔧 Omni-Mini Zero-GPU Station 8b / 9 (Day 12 · GRPO Group Advantage & DuplexPO Window Masking)**
> Building on [Station 8a](12_multimodal-sft-and-preference.md#omni-mini-8a), explore tie-group zero-variance collapse in [Browser Lab 05](../assets/readme/lab/lab05_grpo_diffro_alignment.html?lang=en), then implement `ddof=0` `GRPO` group normalization and `DuplexPO` critical-window masking (`ch10`).
>
> - **Verify reference oracle**: `python3 -m codes.chapters.ch10.chapter10_experiments --exercise E13-01` and `--exercise E13-05`
> - **Zero-leakage student workspace**: Implement `todo_e10_11_grpo_group_advantage` (with `ddof=0` and non-negative `k_3(\rho_{\mathrm{ref}})`) in `codes/chapters/ch10/student/stubs.py` and verify via `--mode student --check-student`.
> - **Next stop**: Take your aligned model to [Chapter 14 · Station 9a](14_streaming-serving-edge.md#omni-mini-9a) for hop-normalized streaming `RTF` and heterogeneous quantization budgeting.

---

<a name="sec-13-4"></a>

## 13.4 Failure Boundaries, Engineering Selection Matrix & 8 Zero-GPU Exercises (`E13-01` – `E13-08`)

<a name="sec-13-4-1"></a>

### 13.4.1 Falsifiable Failure-Boundary Ledger

Before launching online audio RL, flow-matching policy optimization, or full-duplex alignment across multi-GPU clusters, audit these five falsifiable failure boundaries:

1. **GRPO ties**. Ties zero the surrogate derivative. The total gradient also depends on KL.
2. **Proxy risk**. WER may miss robotic drawl. Check human listening scores separately.
3. **Sparse MoE ratio spikes and GSPO clipping.** Check whether routing changes produce token-level spikes. In the long-sequence example above, compare the joint ratios corresponding to $\varepsilon=0.2$ and $\varepsilon=4\times 10^{-4}$ alongside the averaged ratios.
4. **Low temperatures and distributed training.** Monitor gradient variance and clipping frequency at low temperatures. Under ZeRO-3 check that ranks execute the same audio output branches so their collective operations stay in order.
5. **Pure RLVR "answering-machine" trap & noisy Flow-GRPO SDE**: Over-optimizing closed-form RLVR in open spoken chat strips prosody and empathy via the Verifiable Reward Trap; excessive SDE noise in Flow-GRPO degrades high-frequency acoustic fidelity.

<a name="sec-13-4-2"></a>

### 13.4.2 Engineering Selection Matrix: Online Audio RL, Full-Duplex Alignment & Distributed Stacks

| Scenario & Primary Constraint | Recommended Starting Path | Critical Configuration & Guardrails | Cross-Chapter & Handbook Links |
|---|---|---|---|
| **Discrete or flow-matching TTS online RL** | Discrete tokens: **DiffRO**; continuous flow: **Flow-GRPO / DanceGRPO / DMOSpeech 2** | Hold DiffRO $T_g \in [0.5, 1.0]$; bound Flow-GRPO SDE noise; audit real vocoder waveforms | Ch. 3 FSQ/RVQ; Ch. 5 CFM; [App. C §23.1](23_appendix-advanced-math.md#sec-23-1) |
| **Dense/MoE audio reasoning & full-duplex RL** | Dense: **GRPO / DAPO / Dr. GRPO**; MoE: **GSPO / SAPO / CISPO**; CoT: **MGRD**; duplex: **DuplexPO** | GSPO $\varepsilon \approx 4\times 10^{-4}$; DAPO dynamic filter & Clip-Higher; lock DuplexPO $W_i$ | Ch. 7 CoT; [Ch. 9](09_full-duplex-dialogue.md) duplex; [HB-03](../codes/chapters/ch00/research_en/03_training_sft_and_rl_recipes.md) |
| **Open multi-turn natural spoken dialogue** | **Post-RLVR Triad**: RLVR for objective accuracy + **Rubric Gen-RM Audio RLHF** (`Step-Audio-R1.5` / `StepAudio 2.5`) | Avoid closed-form "answering-machine" degradation; audit on `Audio MultiChallenge` | [HB-03](../codes/chapters/ch00/research_en/03_training_sft_and_rl_recipes.md) §2.6/§3.2; `TRL`/`OpenRLHF` |
| **Masked discrete diffusion audio LM alignment** | **VRPO** (origin `LLaDA 1.5`; audio `DIFFA-2`) | Sole home in [Ch. 17 §17.3](17_continuous-and-diffusion-audio-lm.md#sec-17-3) & [App. C §23.2](23_appendix-advanced-math.md#sec-23-2); do not apply AR exact likelihoods | [Ch. 17 §17.3](17_continuous-and-diffusion-audio-lm.md#sec-17-3); [App. C §23.2](23_appendix-advanced-math.md#sec-23-2) |

<a name="sec-13-4-3"></a>

### 13.4.3 8 Zero-GPU Hands-On Exercises (`E13-01` – `E13-08`)

Run the command below from the repository root to deterministically reproduce all 8 online RL, full-duplex alignment, and multi-GPU systems experiments on a laptop CPU (sharing frozen package `codes/chapters/ch10` and accepting both canonical IDs `E13-01`–`E13-08` and legacy aliases `E10-11`–`E10-18`); pair with interactive **[Browser Lab 5](../assets/readme/lab/lab05_grpo_diffro_alignment.html?lang=en)** and listening diagnostics in [`ch10/audio/MANIFEST.json`](../codes/chapters/ch10/audio/MANIFEST.json):

```bash
.venv/bin/python -m codes.chapters.ch10.chapter10_experiments --lang en --exercise E13-01
```

All 8 exercises follow a **T3–T4 two-tier roadmap** aligned 1:1 with Sections §13.2–§13.3:

| Exercise Tier | Exercise IDs | Chapter Section | Target Skills & Prerequisites |
|---|---|---|---|
| **T3 Mechanism** | `E13-01`–`E13-04` | §13.2 (paired w/ Lab 5) | Diagnose GRPO zero-variance collapse, WER reward hacking, GSPO MoE jitter & DiffRO temperature sweep |
| **T4 Frontier & Systems** | `E13-05`–`E13-08` | §13.3 `[★★ Advanced]` | Master DuplexPO key-window surgery, MGRD acoustic grounding, MoE ZeRO-2/3 VRAM & differential LRs |

> **Study Workflow**: Estimate the key numbers or predict the parameter perturbation before expanding `💡 Hint`, `🔑 Key Step`, and `✅ Final Answer`, then cross-check with `chapter10_experiments.py` and [Lab 5](../assets/readme/lab/lab05_grpo_diffro_alignment.html?lang=en).

<a id="e13-01"></a>

#### E13-01: `[T3 Mechanism]` GRPO Group Advantages, Schulman KL, and Zero-Variance Collapse

Evaluate Eq. `(13-5)` on a $G = 4, T = 3$ rollout group with rewards $\mathbf{r} = [1, 1, 0, 0]$, $\varepsilon = 0.2$, $\beta_{\mathrm{KL}} = 0.04$, uniform $\ln\pi_{\mathrm{old}} = -2.0$, $\ln\pi_{\mathrm{ref}} = -2.05$, and new-policy shifts $[0.10, 0.05, 0]$, $[0.25, 0, 0]$, $[-0.10, 0, 0]$, $[-0.30, 0, 0]$.

Compute group advantages, objective value, Schulman KL, clipped fraction, and all-tie gradient norm, plus Eq. `(13-6)` collapse rates at $G = 8$ for $p \in \{0.05, 0.50, 0.95\}$.

**Try Changing Parameters**: Double $G$ from `8` to `16` in `grpo_zero_variance_collapse_sim()` or [Lab 5](../assets/readme/lab/lab05_grpo_diffro_alignment.html?lang=en) and predict how far the `p = 0.95` collapse rate falls from `66.34%`.

<details>
<summary>💡 Hint</summary>

1. **Count only active clip directions**: Positive advantage ($\hat{A}_j > 0$) clips only when $\rho > 1 + \varepsilon$, while negative advantage ($\hat{A}_j < 0$) clips only when $\rho < 1 - \varepsilon$.
2. **Schulman $k_3$ ratio direction**: Eq. `(13-5)` uses $\rho_{\mathrm{ref}} = \pi_{\mathrm{ref}} / \pi_\theta = \exp(\ln\pi_{\mathrm{ref}} - \ln\pi_\theta)$, not $\pi_\theta / \pi_{\mathrm{ref}}$.

</details>

<details>
<summary>🔑 Key Step</summary>

Reward mean $\mu_r = 0.5$ and std $\sigma_r = 0.5$ yield group advantages $\hat{\mathbf{A}} = [+1.0, +1.0, -1.0, -1.0]$. Across the 12 tokens, two trigger clipping—token $(1,0)$ has $e^{0.25} = 1.284 > 1.2$ with positive advantage, and token $(3,0)$ has $e^{-0.30} = 0.741 < 0.8$ with negative advantage—so the clipped fraction is $2 / 12 = 16.67\%$.

</details>

<details>
<summary>✅ Final Answer</summary>

Eq. (13-5) gives $J=0.053966$ and sample mean $k_3=0.008356$. With all rewards set to 1 and probabilities unchanged, the surrogate gradient norm is zero. With KL, the negative objective derivative for a current token log probability shifted by $d$ is $(0.04/12)[1-\exp(-0.05-d)]$. The 12 entries have norm 0.0014741571. Model parameter gradients additionally require the Jacobian.

For $G = 8$, Eq. `(13-6)` yields $P_{\mathrm{collapse}} = p^8 + (1-p)^8 = 66.34\%$ at both $p = 0.05$ and $p = 0.95$, versus only $0.78\%$ at $p = 0.50$ (2,000-trial MC max error $0.0256$).

</details>

<a id="e13-02"></a>

#### E13-02: `[T3 Mechanism]` WER-Only Reward Hacking vs. Multi-Metric Prosody Guardrails

For both runs, start at $\boldsymbol{\theta}^{(0)}=(u_c,u_d)=(0.10,0)$ and hold the quadratic penalty anchor fixed at $\boldsymbol{\theta}_0=(0.10,0)$. Eq. `(13-7)` gives an initial $\mathrm{WER}\approx17.73\%$. Apply 90 simultaneous gradient-ascent updates to both coordinates with $\eta=0.45$. Compare the WER proxy with weak KL ($w_{\mathrm{wer}}=1.0,w_{\mathrm{pro}}=0,\beta_{\mathrm{KL}}=0.001$) against the combined intervention ($w_{\mathrm{wer}}=1.0,w_{\mathrm{pro}}=0.8,\beta_{\mathrm{KL}}=0.025$). Track WER, drawl and the simulated naturalness score.

**Try Changing Parameters**: Keep $w_{\mathrm{pro}} = 0$ while raising $\beta_{\mathrm{KL}}$ to `0.15` in `audio_reward_hacking_sim()` and test whether strong KL anchoring alone preserves the simulated naturalness score or also slows WER improvement.

<details>
<summary>💡 Hint</summary>

1. Compare the changes in WER and simulated score around step 9.
2. Hold prosody weight fixed to isolate the KL effect.

</details>

<details>
<summary>🔑 Key Step</summary>

Because proxy ASR rewards slightly favor slow hyper-articulation even after natural clarity saturates, unguarded optimization rapidly over-optimizes drawl:

| Optimization Regime | Final WER ($\downarrow$) | Final Drawl | Peak Simulated Score | Final Simulated Score ($\uparrow$) | Simulated Score Drop from Peak |
|---|---:|---:|---:|---:|---:|
| **WER proxy, weak KL** | $2.87\%$ | $1.848$ | $4.1488$ | $3.2672$ | $-0.8816$ |
| **Prosody + KL guardrails** | $4.36\%$ | $0.178$ | — | **$4.4080$** | Monotonic rise |

</details>

<details>
<summary>✅ Final Answer</summary>

After 90 updates the simulated scores are 3.2672 and 4.4080. Both prosody and KL weights change, so this comparison measures the joint intervention.

</details>

<a id="e13-03"></a>

#### E13-03: `[T3 Mechanism]` GSPO Sequence-Level Ratios vs. Sparse MoE Routing Jitter

Compare token-level GRPO against sequence-level GSPO (Eqs. `(13-8)`–`(13-9)`) when sparse MoE routing flips cause large zero-mean per-token log-prob spikes. First test a 2-sequence, 4-token hand example with shifts $[+1.20, -1.20, 0.0002, 0.0002]$ and $[-0.90, +0.90, -0.0002, -0.0002]$.

Then evaluate 40 Monte Carlo batches ($G = 8, L = 128$, $10\%$ independent routing-flip rate, GRPO $\varepsilon = 0.2$, GSPO $\varepsilon = 4 \times 10^{-4}$).

**Try Changing Parameters**: Quadruple sequence length $L$ from `128` to `512` in `simulate_moe_routing_jitter_compare()` or [Lab 5](../assets/readme/lab/lab05_grpo_diffro_alignment.html?lang=en) and predict by CLT how much further GSPO sequence-ratio std shrinks (hint: $\sqrt{4} = 2\times$). With `seq_len=512` and seed 2026 in Python, the standard deviation falls from 0.029723 to 0.014817, roughly halving under independent jitter.

<details>
<summary>💡 Hint</summary>

1. **Average in log-space before exponentiating**: GSPO computes $s_j = \exp(\frac{1}{|y_j|}\sum \Delta \ln \pi_t)$, canceling opposite-sign flips inside the mean before applying `exp`.
2. **Check the clip width against length.** Raise the clipping endpoint to power $L$ to compare whole-sequence ratios. Section 13.2.2 uses a width on the order of $10^{-4}$ for $L=500$. Recompute when length changes.

</details>

<details>
<summary>🔑 Key Step</summary>

In the hand example, opposing routing flips drive the peak token ratio to $e^{1.20} = 3.3201$, whereas GSPO's sequence geometric mean cancels the spikes directly to $e^{0.0001} = 1.0001$.

</details>

<details>
<summary>✅ Final Answer</summary>

Across the 128-token MoE Monte Carlo benchmark, independent log-ratio averaging obeys the $1/\sqrt{L}$ Central Limit Theorem scaling law (Appendix C §23.1.5 Eq. `(23-12)`):

- **Token-level GRPO**: Ratio std hits $0.9761$ with outlier spikes up to $63.69$, clipping $4.31\%$ of tokens while injecting severe intra-sequence weight noise.
- **GSPO**. The simulated sequence ratios have standard deviation 0.029723, about $1/32.8$ of the token-level value, and maximum 1.120405. With $\varepsilon_{\mathrm{GSPO}}=4\times10^{-4}$, clipping affects 55.94% of sequences. It changes the surrogate objective. Raw ratios can still lie outside the interval.

</details>

<a id="e13-04"></a>

#### E13-04: `[T3 Mechanism]` DiffRO Straight-Through Gumbel-Softmax Gradients and Temperature Sweep

On a DiffRO step ($V = 6$ speech tokens, $D = 4$ frozen MTR embedding, $\beta_{\mathrm{KL}} = 0.1$, Eqs. `(13-10)`–`(13-11)`), verify the soft-branch analytical Jacobian against central finite differences at $T_g = 0.8$. Then run 350 Monte Carlo draws comparing REINFORCE (variance $0.51733$) against both soft relaxation and straight-through (ST) Gumbel-Softmax across $T_g \in \{0.1, 0.3, 0.5, 1.0, 2.0, 4.0\}$.

**Try Changing Parameters**: Lower $T_g$ to `0.05` in `diffro_temperature_bias_variance()` or [Lab 5](../assets/readme/lab/lab05_grpo_diffro_alignment.html?lang=en) and predict by how many times ST variance explodes past REINFORCE. Using the same Python inputs with `temps=(0.05,)`, seed 2026 and 350 draws gives 21.37021 / 0.51733, about 41.31 times. Compare trends with the browser’s own draws.

<details>
<summary>💡 Hint</summary>

1. **Separate Soft from ST**: Straight-through uses hard one-hot forward draws with soft backward Jacobians, creating higher variance than pure soft relaxation (`1.31×` ST vs. `5.11×` Soft at $T_g = 1.0$).
2. **Check the gap at low temperature.** When near ties have probability proportional to $T_g$, weight the $1/T_g^2$ factor in the squared gradient by that probability. See the binary example in §13.2.3. Estimate the six-token variance directly.

</details>

<details>
<summary>🔑 Key Step</summary>

At $T_g = 0.8$, the soft-branch analytical gradient agrees with finite differences to $1.03 \times 10^{-10}$. Refer to the full 6-temperature sweep table in §13.2.3 (paired with Figure 57); the three defining anchors are cold $T_g = 0.1$ blowup (`5.70` Soft / `12.08` ST, degrading to `0.04×` vs. REINFORCE), the $T_g = 0.3$ finite-sample $L_2$ bias trough (`0.10326`, cosine `0.9821`), and the $T_g = 1.0$ sweet spot (`0.10128` Soft at `5.11×` vs. `0.39613` ST at `1.31×`, bias `0.24030`, cosine `0.9707`).

</details>

<details>
<summary>✅ Final Answer</summary>

In this sample, the soft and straight-through estimators have variances of 5.70 and 12.08 at $T_g=0.1$. At $T_g=1.0$, dividing REINFORCE variance by each variance gives 5.11 and 1.31, respectively. The straight-through gradient has cosine similarity 0.9707 with the reference. At $T_g=2.0$, its variance reduction factor rises to 5.95 while the cosine falls to 0.9558.

</details>

<a id="e13-05"></a>

#### E13-05: `[T4 Frontier]` ★ DuplexPO Critical-Window FCDR and Zero Semantic Gradient Leakage

Evaluate Eqs. `(13-12)`–`(13-13)` on four 10-token duplex rollouts where only tokens $\{2, 3, 4\}$ form the Dynamics-Critical Window $W_i$ (all other positions are semantic content). Given onset errors $[0, 1, 3, 6]$, barge-in tails $[0, 1, 4, 8]$, excess chatter $[0, 0, 1, 2]$, event masks $(1, 0, 1)$, weights $(1.0, 0.8, 0.5, 0.25)$, and decay $0.35$, compute FCDR scores, clipped advantages, outside-window gradient leakage, window gradient norm, and the 50-step yield–reasoning Pareto outcomes.

**Try changing parameters**. Keep the original seven semantic positions per reply in `semantic_eval_mask`. Expand only the training window to all ten tokens. Predict the maximum absolute surrogate derivative.

<details>
<summary>💡 Hint</summary>

1. **Backchannel gate $m_{\mathrm{bc}} = 0$**: Because the event mask is `(1, 0, 1)`, the middle backchannel term $R_{\mathrm{bc}}$ multiplies by zero, leaving only onset, stop-tail, and chatter terms.
2. **Surrogate gradient.** Outside positions do not enter the surrogate sum in Eq. (13-13). Ratios in [0.9067, 1.0720] avoid clipping at width 0.2. The four within-window sums of squared ratios are 3.01448143, 2.93245955, 2.87646581, and 2.90214127. The respective maxima outside the original window are 1.04345382, 1.06506640, 1.04276351, and 1.00527856.

</details>

<details>
<summary>🔑 Key Step</summary>

Substituting onset decay $e^{-0.35|e|}$, tail penalty $-0.5 n_{\mathrm{tail}}$, and chatter penalty $-0.25 c$ into Eq. `(13-12)` yields FCDR scores $[1.0000, 0.2047, -1.9001, -4.3775]$ and clipped standardized advantages $[+1.0881, +0.7066, -0.3031, -1.4916]$.

</details>

<details>
<summary>✅ Final Answer</summary>

Let $S_k$ denote the four sums and $M_k$ the four maxima from the hint. Using unrounded advantages and $GT=4\times10=40$ gives an inside norm of $\sqrt{\sum_k A_k^2 S_k}/40\approx0.085712$. The surrogate derivative vanishes at the 28 outside positions. Expanding the training window gives a maximum absolute derivative of $\max_k |A_k|M_k/40\approx0.037487$ there. Recomputing the complement would give an empty set, reported as `None`.

The following 50 steps form a separate teaching simulation starting at 76.0% yield and 78.5% reasoning retention. The illustrative trajectory in Figure 58 starts at 78.4% reasoning retention.

- **Naive global duplex RL**: Lifts yield to $97.09\%$, yet degrades semantic reasoning down to $69.08\%$.
- **DuplexPO windowed FCDR**: Reaches **$99.38\%$** yield while retaining **$78.12\%$** reasoning—saving **$+9.04$ percentage points** of reasoning accuracy.

</details>

<a id="e13-06"></a>

#### E13-06: `[T4 Frontier]` ★ MGRD Acoustic-Grounded Rejection and Shortcut Advantage Suppression

Consider 8 audio chain-of-thought rollouts: 5 are answer-correct and well-formatted (3 genuinely grounded with acoustic scores $0.92, 0.85, 0.78$; 2 lucky text-surrogate shortcuts scoring $0.22, 0.18$) and 3 are incorrect (scores $0.60, 0.30, 0.15$; last also misformatted). Applying Eq. `(13-14)` with $\theta_g = 0.65$, $\lambda_g = 0.60$, and $\lambda_{\mathrm{fmt}} = 0.20$, compare naive accuracy filtering against MGRD on retention counts, mean grounding, and group advantages.

**Try Changing Parameters**: Raise $\lambda_g$ to `1.5` in `mgrd_rejection_and_distill_loop()` and predict whether the two lucky text-shortcut traces drop below zero into negative advantage.

<details>
<summary>💡 Hint</summary>

1. **Two coupled defenses**: MGRD prunes shortcuts via the hard gate $\theta_g = 0.65$ before self-distillation AND separates grounded vs. lucky traces inside GRPO via $\lambda_g r_{\mathrm{ground}}$.
2. **Retained mean grounding**: Average the three accepted acoustic traces directly: $(0.92 + 0.85 + 0.78) / 3 = 0.8500$.

</details>

<details>
<summary>🔑 Key Step</summary>

Naive RLVR treats all five correct traces equally, reinforcing lucky text-only shortcuts alongside genuine listening:

| Filtering & Reward Policy | Retained Traces | Shortcuts Rejected | Retained Mean Grounding | Shortcut Mean Adv | Grounded Mean Adv |
|---|---:|---:|---:|---:|---:|
| **Naive accuracy-only RLVR** | $5$ | $0$ | $0.5900$ | $+0.7746$ | $+0.7746$ |
| **MGRD acoustic-grounded** | **$3$** | **$2$** | **$0.8500$** | **$+0.3565$** | **$+0.9884$** |

</details>

<details>
<summary>✅ Final Answer</summary>

MGRD filters out both shortcuts ($2$ rejected), raises distillation grounding quality from $0.5900$ to $0.8500$, boosts grounded advantage to $+0.9884$, and cuts shortcut advantage more than in half to $+0.3565$.

</details>

<a id="e13-07"></a>

#### E13-07: `[T4 Systems]` ★ 7B Dense and 30B-A3B MoE BF16 Distributed VRAM Budgets

Using Eq. `(13-15)` for mixed-precision BF16 + FP32 AdamW ($16\ \mathrm{B/param}$ static: 2 B weights, 2 B grads, 12 B FP32 optimizer states) at $S = 8192$, $B = 1$ with activation checkpointing, compute the 7B decimal static floor and per-GPU binary `GiB` totals for:

1. 7B dense ($L_{\mathrm{lyr}} = 32, d = 4096$): 1-GPU ZeRO-0, 4-GPU ZeRO-2, 4-GPU ZeRO-3, and 1-GPU LoRA ($1.5\%$ trainable);
2. 30B-A3B MoE ($L_{\mathrm{lyr}} = 48, d = 2048$, $88\%$ expert params): 8 GPUs with $\mathrm{EP} = 4$ and ZeRO-2.

**Try Changing Parameters**: Increase expert parallelism to `EP = 8` for the 30B-A3B MoE inside `distributed_memory_budget()` and check whether per-GPU VRAM drops safely under the `80 GiB` H100 ceiling.

<details>
<summary>💡 Hint</summary>

1. **Separate GB from GiB strictly**: $1\ \mathrm{GiB} = 2^{30} \approx 1.0737 \times 10^9\ \mathrm{B}$, so $112.0\ \mathrm{GB} / 1.07374 = 104.31\ \mathrm{GiB}$.
2. **MoE local parameter count**: $N_{\mathrm{loc}} = 30\mathrm{B} \times (0.12 + 0.88 / 4) = 10.2\mathrm{B}$, then apply ZeRO-2's `2 + 14/P_DP = 9 B/param` at `P_DP = 8 / 4 = 2`.

</details>

<details>
<summary>🔑 Key Step</summary>

Applying Eq. `(13-15)` (full 5-row comparison in §13.3.4), the 7B full-parameter static floor is $7\times 10^9 \times 16 = 112.0\ \mathrm{GB}$ decimal ($104.31\ \mathrm{GiB}$ binary), plus $3.06\ \mathrm{GiB}$ of 8K checkpointed activations for $107.37\ \mathrm{GiB}$ (1-GPU ZeRO-0). Four-GPU ZeRO-2 (`5.5 B`/param) and ZeRO-3 (`4 B`/param) give $35.86 + 3.06 = 38.92\ \mathrm{GiB}$ and $26.08 + 3.06 = 29.14\ \mathrm{GiB}$; 1.5% LoRA uses $(2 + 14\times 0.015)N_{\mathrm{loc}}$ for $14.41 + 3.06 = 17.47\ \mathrm{GiB}$; and 30B-A3B MoE ($N_{\mathrm{loc}} = 10.2\mathrm{B}$, `9 B`/param at $P_{\mathrm{DP}}=2$) gives $85.50 + 2.03 = 87.53\ \mathrm{GiB}$.

</details>

<details>
<summary>✅ Final Answer</summary>

Note: This simplified budget shards replicated non-expert grads and optimizer states across $P_{\mathrm{DP}} = N_{\mathrm{GPU}} / P_{\mathrm{EP}} = 2$; sharding non-expert states across all 8 GPUs saves an additional $\approx 17.6\ \mathrm{GiB}$.

</details>

<a id="e13-08"></a>

#### E13-08: `[T4 Systems]` ★ Differential Cross-Modal Learning Rates and Global Gradient Clipping

Simulate 40 steps of noisy SGD ($\sigma = 0.15$) on three coupled quadratic blocks modeling an audio projector ($H = 4$, $w_0 = 3.5$), pretrained encoder ($H = 35$, $w_0 = 1.0$), and pretrained LLM ($H = 180$, $w_0 = 0.25$). Contrast a uniform projector learning rate ($0.08$, unclipped) against differential learning rates ($0.08 / 0.015 / 0.004$) with global norm clipping ($12.0$) on initial loss, final loss, clip count, and peak LLM step size.

**Try Changing Parameters**: Keep differential LRs in `cross_modal_grad_clip_sim()`, raise only the LLM LR to `0.012` (just past the $2 / 180 = 0.0111$ boundary), and predict whether the LLM branch begins oscillating again.

<details>
<summary>💡 Hint</summary>

1. **Stability ceiling $\eta < 2 / H$**: One SGD step on $\frac{1}{2} H x^2$ multiplies $x$ by $(1 - \eta H)$; once $|1 - \eta H| > 1$ ($\eta > 2/H$), sign-flipping oscillations grow exponentially.
2. **45× curvature spread**: Stability ceilings span `< 0.50` (projector), `< 0.057` (encoder), and `< 0.0111` (pretrained LLM).

</details>

<details>
<summary>🔑 Key Step</summary>

Initial coupled quadratic loss equals

$$
\mathcal{L}_0 = \frac{1}{2}\bigl(4\times 3.5^2 + 35\times 1.0^2 + 180\times 0.25^2\bigr) = 47.6250.
$$

</details>

<details>
<summary>✅ Final Answer</summary>

Stability for curvature $H$ demands $\eta < 2 / H$:

- **Uniform high LR ($\eta = 0.08$, unclipped)**: Fine for the projector ($0.08\times 4 = 0.32 < 2$), but catastrophic for the stiff LLM ($0.08\times 180 = 14.4 \gg 2$), causing explosive divergence with peak LLM step $3.24 \times 10^{44}$.
- **Differential LRs + global clipping**: The LLM block obeys $0.004\times 180 = 0.72 < 2$, global clipping fires across the opening $7$ steps to cap transient spikes, max LLM step stays bounded at $0.0367$, and loss converges cleanly to $0.0003$.

</details>

---

**Handbook Handoff & Next Chapter Navigation**:

- **Multi-GPU Online RL & Distributed Recipes**: Full `ms-swift` / `verl-omni` / `TRL` / `OpenRLHF` configurations live in **[HB-03](../codes/chapters/ch00/research_en/03_training_sft_and_rl_recipes.md)**; unbiased $k_3$ KL proofs, GSPO geometric variance compression, and discrete-diffusion VRPO proofs live in **[Appendix C §23.1–§23.2](23_appendix-advanced-math.md#sec-23-1)** and **[Chapter 17 §17.3](17_continuous-and-diffusion-audio-lm.md#sec-17-3)**.
- **Next Chapter Navigation**: Part IV is now complete—spanning million-hour pretraining (Chapter 11), anti-forgetting SFT and offline preference alignment (Chapter 12), and online audio RL plus full-duplex alignment (Chapter 13). Next, Part V opens production deployment and sign-off in **[Chapter 14: Streaming Serving, Distillation, Quantization & Edge](14_streaming-serving-edge.md)**, fitting multi-billion-parameter omni models onto tight VRAM budgets at sub-second concurrency.

---

## Primary References and Further Reading

1. **Online Policy Optimization (GRPO / GSPO / DAPO / Dr. GRPO / SAPO / CISPO), Flow RL & DiffRO**: Shao, Z. et al. (2024), *DeepSeekMath / GRPO* ([arXiv:2402.03300](https://arxiv.org/abs/2402.03300)); Li, Y. A. et al. (2024/2025), *DMOSpeech & DMOSpeech 2* ([arXiv:2410.11097](https://arxiv.org/abs/2410.11097), [arXiv:2507.14988](https://arxiv.org/abs/2507.14988)); Xie, Z. et al. (2025), *Audio-Reasoner* ([arXiv:2503.02318](https://arxiv.org/abs/2503.02318)); Zhao, J. et al. (2025), *R1-Omni* ([arXiv:2503.05379](https://arxiv.org/abs/2503.05379)); Li, G. et al. (2025), *R1-AQA* ([arXiv:2503.11197](https://arxiv.org/abs/2503.11197)); Yu, Q. et al. (2025), *DAPO* ([arXiv:2503.14476](https://arxiv.org/abs/2503.14476)); Liu, Z. et al. (2025), *Dr. GRPO* ([arXiv:2503.20783](https://arxiv.org/abs/2503.20783)); Sun, X. et al. (2025), *F5R-TTS* ([arXiv:2504.02407](https://arxiv.org/abs/2504.02407)); Wen, C. et al. (2025), *SARI* ([arXiv:2504.15900](https://arxiv.org/abs/2504.15900)); Xing, Z. et al. (2025), *EchoInk-R1* ([arXiv:2505.04623](https://arxiv.org/abs/2505.04623)); Liu, J. et al. (2025), *Flow-GRPO* ([arXiv:2505.05470](https://arxiv.org/abs/2505.05470)); Xue, Z. et al. (2025), *DanceGRPO* ([arXiv:2505.07818](https://arxiv.org/abs/2505.07818)); Du, Z. et al. (2025), *CosyVoice 3* ([arXiv:2505.17589](https://arxiv.org/abs/2505.17589)); MiniMax (2025), *MiniMax-M1 / CISPO* ([arXiv:2506.13585](https://arxiv.org/abs/2506.13585)); Gao, C., Du, Z. & Zhang, S. (2025), *DiffRO* ([arXiv:2507.05911](https://arxiv.org/abs/2507.05911)); Zheng, C. et al. (2025), *GSPO* ([arXiv:2507.18071](https://arxiv.org/abs/2507.18071)); Wu, S. et al. (2025), *Audio-Thinker* ([arXiv:2508.08039](https://arxiv.org/abs/2508.08039)); Gao, C. et al. (2025), *SAPO* ([arXiv:2511.20347](https://arxiv.org/abs/2511.20347)); Labiausse, T. et al. (2026), *Hibiki-Zero* ([arXiv:2602.11072](https://arxiv.org/abs/2602.11072)); Yu, F. et al. (2026), *AudioRubrics* ([arXiv:2608.02831](https://arxiv.org/abs/2608.02831)); Jeong, J. et al. (2026), *Audio-R1* ([arXiv:2610.34609](https://arxiv.org/abs/2610.34609)); offline comparison baselines Ethayarajh, K. et al. (2024), *KTO* ([arXiv:2402.01306](https://arxiv.org/abs/2402.01306)), Meng, Y. et al. (2024), *SimPO* ([arXiv:2405.14734](https://arxiv.org/abs/2405.14734)) & Kotoge, R. et al. (2025), *TKTO* ([arXiv:2510.05799](https://arxiv.org/abs/2510.05799)).
2. **Full-Duplex RL, Grounded Distillation, 2026 Post-RLVR Audio RLHF & Discrete-Diffusion VRPO**: Rouditchenko, A. et al. (2025), *Omni-R1* ([arXiv:2505.09439](https://arxiv.org/abs/2505.09439)); Ji, S. et al. (2025), *WavReward* ([arXiv:2505.09558](https://arxiv.org/abs/2505.09558)); Zhu, F. et al. (2025), *LLaDA 1.5: Variance-Reduced Preference Optimization (VRPO)* ([arXiv:2505.19223](https://arxiv.org/abs/2505.19223)); Chen, C. et al. (2025), *ORISE* (COLM 2025, OpenReview); Tian, F. et al. (2025), *Step-Audio-R1 & MGRD* ([arXiv:2511.15848](https://arxiv.org/abs/2511.15848)); Gosai, A. et al. (2025), *Audio MultiChallenge* ([arXiv:2512.14865](https://arxiv.org/abs/2512.14865)); Zhou, J. et al. (2026), *DIFFA-2* (adopts VRPO; derivation in Chapter 17 §17.3, [arXiv:2601.23161](https://arxiv.org/abs/2601.23161)); *Dual-Axis Generative Reward Model* ([arXiv:2604.14920](https://arxiv.org/abs/2604.14920)); Zhang, Y. et al. (2026), *Step-Audio-R1.5 Technical Report* ([arXiv:2604.25719](https://arxiv.org/abs/2604.25719)); Lin, B. et al. (2026), *StepAudio 2.5 Technical Report* ([arXiv:2605.23463](https://arxiv.org/abs/2605.23463)); Ohashi, A. et al. (2026), *Multi-Faceted Interactivity Alignment in Full-Duplex Speech Models* ([arXiv:2606.11167](https://arxiv.org/abs/2606.11167)); Li, Y. et al. (2026), *DuplexPO* ([arXiv:2607.07148](https://arxiv.org/abs/2607.07148)).
