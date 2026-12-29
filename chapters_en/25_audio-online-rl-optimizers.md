# Chapter 25 · Audio Online Reinforcement Learning (Part I): Policy Gradient Intuition, KL Estimators, and Six RLVR Optimizers

🌐 [简体中文](../chapters/25_audio-online-rl-optimizers.md) ｜ **English**

> **Vol.4 Online RL Positioning (Part I · Thinker Algorithms and Asynchronous Engines)**: After multimodal pretraining and offline supervised or preference alignment, a model imitates reference answers fluently yet remains capped by static dataset ceilings during multi-step acoustic reasoning, active auditory tool use, and real-time turn-taking. This chapter focuses 100% on the mathematical engine and systems architecture behind Thinker-side online reinforcement learning (Online RL). We begin with a beginner-friendly policy-gradient ramp (§25.1), neutralize the subtle Schulman `KL k_3` autograd sign-reversal trap (§25.2), dissect six critic-free RLVR optimizers against live `G35` runs (§25.3–§25.4), and finish with three-distribution off-policy drift, reward-hacking defenses (§25.5), single-GPU `1×A800 (80 GiB, sm_80)` VRAM accounting, and a six-axis auto-trip panel (§25.6).
>
> - **Dual-Track Routing (`Skip-to-Delta`)**: Algorithm engineers already fluent in PPO and standard GRPO can skip the §25.1 policy-gradient ramp and jump straight to the `KL k_3` autograd reversal proof (§25.2), the six RLVR optimizer failure modes with `G35` verification (§25.3–§25.4), and three-distribution off-policy drift plus single-GPU A800 VRAM accounting (§25.5–§25.6). Beginners without an RL background and speech engineers should read §25.1–§25.3 sequentially; §25.4 is marked `[Advanced · Optional]` and can wait for a second pass.
> - **Prerequisite Self-Check (3 Questions)**: (1) How do cross-entropy loss and gradient descent update weights by raising the log-probability of target tokens? (2) How do you estimate memory for LoRA adapters and BF16 model weights? (3) Why does a sparse Mixture-of-Experts (MoE) router assign adjacent tokens to different experts ([Vol.2 Chapter 12 §12.4](12_omni-backbone-tmrope-deltanet.md))?
> - **Time Budget**: Policy-gradient intuition, six-optimizer selection, and VRAM ledger **25 min** | Full `KL k_3` direction proof and hand-worked optimizer checks **75 min** | Running `G35`, `toy09`, `r03`, and `Lab 5` **35 min**.
> - **Kernels, Recipes, and Interactive Labs**: Verified directly against the pure-NumPy kernel [`g35_six_rlvr_kl_k3.py`](../codes/kernels/g35_six_rlvr_kl_k3.py), the 10-second audible micro-toy [`toy09_grpo_chanting.py`](../codes/toys/toy09_grpo_chanting.py), the single-GPU A800 recipe [`r03_qwen_omni_grpo_mgrd_a800.py`](../codes/recipes/r03_qwen_omni_grpo_mgrd_a800.py), and the offline interactive workbench [Lab 5: Audio RL and Prosody Alignment Lab](../assets/readme/lab/lab05_grpo_diffro_alignment.html?lang=en).

Two real production training failures immediately expose the core engineering tension of this chapter. In the first incident, an algorithm team ported standard text-LLM online reinforcement learning straight into an audio-understanding model. Overnight test accuracy jumped by `12` percentage points; the next morning, an ablation replaced every input waveform with pure silence, yet the model still wrote a 300-word reasoning trace and guessed the exact same answer. In the second incident, a team moved the same token-level clipping recipe onto a `30B-A3B` sparse MoE speech backbone. By step `40`, gradient norms spiked by two orders of magnitude and generation collapsed into gibberish.

Both incidents point to one underlying reality: offline supervised fine-tuning (SFT) and offline preference optimization (DPO/SimPO) only teach a model to recite static corpora. Enabling an audio Thinker to explore acoustic reasoning chains and self-correct misheard cues requires online RL. Yet dropping text-domain defaults onto long multimodal chains of thought and sparse MoE backbones uncovers four hidden mines: autograd direction reversal, length and difficulty bias, routing spikes, and sampling-engine off-policy drift. This chapter defuses each mine in turn, starting from intuitive policy gradients and ending with a critic-free RLVR engine that runs cleanly on a single `1×A800 (80 GiB)`.

> **Minimal Operational Metrics Box (Full Definitions and Four Audio Rules in the Vol.5 Evaluation Chapter)**
>
> - **Group Rewards vs Single-Metric Traps**: External RL verifiers such as accuracy, `1 - WER`, or `tIoU` are task proxy signals. A rising proxy score never guarantees better perceived audio quality or genuine auditory comprehension; pair every run with counterfactual audio-masking probes and matched human blind listening.
> - **Off-Policy Lag and Distribution Boundaries**: Quantization differences, fused kernels, and async weight lag between the rollout engine (`vLLM/SGLang`) and the training stack (`FSDP/DeepSpeed`) create off-policy drift. Always report off-policy lag steps alongside policy-entropy curves.
> - **Binary Memory vs Decimal Bandwidth Units (`N7`)**: Report weights, activations, logits, and KV caches in binary `KiB / MiB / GiB`, and NIC or HBM bandwidth in decimal `GB/s / TB/s`, to avoid overestimating single-GPU concurrency or batch budgets.

### Core Chapter Notation Quick Reference

| Symbol | Meaning and Engineering Intuition | First Appears |
|---|---|---|
| $x = (\mathbf{X}_a, q),\ y_j,\ L_j$ | Prompt combining audio features and query, $j$-th sampled trajectory, and token length $\lvert y_j\rvert$ | §25.1.1 |
| $\pi_\theta,\ \pi_{\mathrm{old}},\ \pi_{\mathrm{beh}},\ \pi_{\mathrm{ref}}$ | Active policy, previous snapshot, async inference behavior (rollout) policy, and frozen reference policy | §25.1.3 |
| $R(x, y_j),\ b(x),\ \hat{A}_j,\ \mu_R,\ \sigma_R$ | Trajectory scalar return, baseline, group relative advantage, group mean, and population std (`ddof=0`) | §25.1.2 |
| $\rho_{j,t}(\theta),\ s_j(\theta),\ \varepsilon_{\mathrm{low}},\ \varepsilon_{\mathrm{high}}$ | Token importance ratio, GSPO sequence geometric-mean ratio, and asymmetric clip bounds | §25.1.3 |
| $k_1,\ k_2,\ k_3,\ \beta_{\mathrm{KL}},\ \operatorname{sg}[\cdot]$ | Schulman KL estimators, KL penalty weight, and stop-gradient operator (`.detach()`) | §25.2.1 |
| $f(\rho),\ f'(\rho),\ \tau_{\mathrm{sapo}}^+,\ \tau_{\mathrm{sapo}}^-$ | SAPO smooth surrogate factor, soft-gate derivative weight, and asymmetric positive/negative temperatures | §25.4.2 |

---

<a name="sec-25-1"></a>

## 25.1 Zero-Barrier Policy Gradient Ramp: From Blindfolded Free Throws to Critic-Free Optimization

Readers arriving from speech signal processing or pure supervised fine-tuning often stall when they hit jargon like "Markov decision process," "value function," and "importance sampling." In language models and audio Thinkers, however, the core accounting of online reinforcement learning is no harder than adjusting your wrist force based on whether a free throw went in. This section walks the four-step intuition ladder cleanly before introducing any specialized RLVR variant.

<a name="sec-25-1-1"></a>

### 25.1.1 Why Offline SFT Memorizes Reference Answers While Online RL Takes Its Own Shots

Imagine coaching a blindfolded beginner to shoot free throws. Offline supervised fine-tuning (SFT) grabs the beginner's arm and guides it along a single "reference arc" a thousand times until every joint angle matches the demonstration. That works well on textbook drills, yet under unfamiliar distances or crosswinds—such as heavy room reverberation, overlapping speech, or multi-hop acoustic reasoning—the learner has never tested a shot on their own. One tiny early slip compounds along exposure bias until the entire trajectory misses wide.

Online reinforcement learning replaces hand-holding with a different rule: the coach steps back and lets the learner take `4` independent shots at the same hoop, corresponding to sampling `4` candidate responses $y_1, y_2, y_3, y_4$ for one audio prompt. The coach never prescribes finger angles; instead, a verifiable scoreboard flashes `+1` for a make and `0` for a miss. The update rule fits in one sentence: **raise the probability of muscle patterns that scored, and lower the probability of patterns that missed**. Over hundreds of rounds, the player discovers robust arcs that the coach never wrote down.

Inside an audio language model, this blindfolded free-throw loop maps directly onto a finite-horizon sequential decision process. Given audio features $\mathbf{X}_a$ and user query $q$ forming prompt $x = (\mathbf{X}_a, q)$, the model observes prefix state $s_t = (x, y_{<t})$ at step $t$ and samples token action $y_t$ from its Softmax policy $\pi_\theta(y_t \mid s_t)$. Once the complete answer $y = (y_1, \dots, y_L)$ finishes, an external programmatic verifier—such as an answer matcher, temporal IoU scorer, or acoustic consistency checker—returns a scalar reward $R(x, y)$. Even when the verifier uses non-differentiable string matching or discrete counts, the log-derivative identity $\nabla_\theta \pi_\theta = \pi_\theta \nabla_\theta \ln \pi_\theta$ multiplies that scalar directly onto the trajectory log-probability gradient, yielding the classic **REINFORCE policy gradient**:

$$
\pi_\theta(y \mid x) = \prod_{t=1}^{L} \pi_\theta\!\left(y_t \mid x, y_{<t}\right),
\qquad
\nabla_\theta \mathcal{J}_{\mathrm{PG}}(\theta)
= \mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}\!\left[
R(x, y) \sum_{t=1}^{L} \nabla_\theta \ln \pi_\theta\!\left(y_t \mid x, y_{<t}\right)
\right]
\tag{25-1}
$$

Here, $\mathcal{J}_{\mathrm{PG}}(\theta) = \mathbb{E}_{y \sim \pi_\theta}[R(x, y)]$ denotes the expected return objective, $L = \lvert y\rvert$ represents the generated answer length, and $y_{<t}$ is the prefix of tokens generated before step $t$.

Equation `(25-1)` has a remarkably clear operational reading. Ordinary SFT cross-entropy multiplies the reference answer's $\nabla_\theta \ln \pi_\theta$ by a fixed constant `+1` to push its likelihood up. REINFORCE instead multiplies the model's **own sampled answer** gradient $\nabla_\theta \ln \pi_\theta$ by verifier score $R(x, y)$: high scores act like "positive SFT" that reinforces the trajectory, while negative scores act like "reverse SFT" that pushes it away.

![Figure 25-1: Two-dimensional mechanism taxonomy of audio reinforcement learning and preference optimization across sampling mode and credit granularity](../figures_en/fig123_concept_audio_rl_taxonomy.png)

*Figure 25-1 organizes audio alignment methods along "offline static vs online exploration" (horizontal axis) and "black-box advantage vs fine-grained mask/straight-through/continuous-flow credit" (vertical axis). This chapter builds the online policy optimization engine on the right half; Chapter 26 connects that engine to counterfactual gating, acoustic tools, and full-duplex critical windows in the upper-right quadrant.*

<a name="sec-25-1-2"></a>

### 25.1.2 Subtracting a Baseline to Cut Variance: From Praising Everyone to Ranking 4 Exam Papers

Multiplying raw return $R(x, y)$ directly onto log-probability gradients hits an immediate snag. Suppose an audio verifier scores answers between `90` and `100`: answer A scores `100` and answer B scores `90`. Because both returns are positive, REINFORCE pushes up the probabilities of both A and B, merely pushing A slightly faster. Worse still, a huge positive offset inflates gradient variance across random rollouts, turning the training curve into jagged noise.

The fix is surprisingly simple: subtract a response-independent **baseline** $b(x)$ from every score on the same prompt, turning raw scores into relative **advantages** $A(x, y) = R(x, y) - b(x)$:

$$
\nabla_\theta \mathcal{J}_{\mathrm{PG}}(\theta)
= \mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}\!\left[
\bigl(R(x, y) - b(x)\bigr) \sum_{t=1}^{L} \nabla_\theta \ln \pi_\theta\!\left(y_t \mid x, y_{<t}\right)
\right]
\tag{25-2}
$$

Here, $b(x)$ denotes a scalar baseline depending solely on prompt $x$ and not on sampled answer $y$. Because probabilities across all candidate completions sum identically to `1`, their gradient satisfies $\sum_y \nabla_\theta \pi_\theta(y \mid x) = \nabla_\theta 1 = 0$. Therefore, subtracting any $y$-independent baseline adds $\mathbb{E}_{y \sim \pi_\theta}[b(x)\nabla_\theta \ln \pi_\theta] = b(x)\sum_y \nabla_\theta \pi_\theta = 0$—preserving the **exact expected gradient direction** while cutting gradient variance by orders of magnitude.

A quick mental check on `4` exam papers makes this concrete. Given one audio prompt, the model writes `4` answers: `2` pass (`1` point each) and `2` fail (`0` points each). Taking the group mean $b(x) = (1 + 1 + 0 + 0) / 4 = 0.5$ turns raw scores into symmetric relative advantages `[+0.5, +0.5, -0.5, -0.5]`. Passing answers receive positive push, failing answers receive equal negative pull, and low-scoring mistakes are never accidentally reinforced.

<a name="sec-25-1-3"></a>

### 25.1.3 Importance Sampling Ratios and PPO Clipping: Holding the Reins on Reused Rollouts

Strict on-policy updates under Eq. `(25-2)` invalidate every sampled answer the instant weights $\theta$ step once, forcing a brand-new audio forward pass and rollout. In audio language models, encoding waveforms and autoregressively decoding hundreds of reasoning tokens consume over `70%` of training wall-clock time. Discarding an entire batch of expensive audio rollouts after a single gradient step wastes too much compute.

To reuse one rollout batch sampled from snapshot $\pi_{\mathrm{old}}$ across `2` to `4` minibatch gradient steps, statistics offers **importance sampling**: weight each token by the new-to-old probability ratio $\rho_t(\theta) = \pi_\theta(y_t \mid s_t) / \pi_{\mathrm{old}}(y_t \mid s_t)$. Yet if a rare token had old probability `0.02` and climbs to `0.30` after two updates, $\rho_t$ rockets to `15×` and blows up the weights. **Proximal Policy Optimization (PPO)** wraps $\rho_t$ inside a trust-region clip window $[1 - \varepsilon_{\mathrm{clip}},\, 1 + \varepsilon_{\mathrm{clip}}]$ (classic radius $\varepsilon_{\mathrm{clip}} = 0.20$) to form a pessimistic lower-bound surrogate:

$$
\rho_t(\theta) = \frac{\pi_\theta\!\left(y_t \mid x, y_{<t}\right)}{\pi_{\mathrm{old}}\!\left(y_t \mid x, y_{<t}\right)},
\qquad
\mathcal{L}^{\mathrm{clip}}_t(\theta)
= \min\!\Bigl(\rho_t(\theta)\,\hat{A}_t,\;\operatorname{clip}\!\bigl(\rho_t(\theta),\, 1 - \varepsilon_{\mathrm{clip}},\, 1 + \varepsilon_{\mathrm{clip}}\bigr)\,\hat{A}_t\Bigr)
\tag{25-3}
$$

Here, $\rho_t(\theta)$ denotes the token-level importance ratio at step $t$, $\hat{A}_t$ represents the step advantage estimate, and $\operatorname{clip}(u, a, b) = \min(\max(u, a), b)$ is the clamping operator.

**Quick Check on the Two Faces of PPO Clipping**: Let $\varepsilon_{\mathrm{clip}} = 0.20$, giving clip band `[0.80, 1.20]`. When a trajectory succeeds ($\hat{A}_t = +1$) and one token ratio spikes to `1.50`, $\min(1.50, 1.20) = 1.20$ caps the surrogate—the constant has zero gradient with respect to $\theta$, safely halting runaway growth. Yet when a trajectory fails ($\hat{A}_t = -1$) and a token ratio drifts up to `1.50` due to shared updates, comparing two negative numbers yields $\min(-1.50, -1.20) = -1.50$: the outer $\min$ selects the **unclipped, more negative branch**! PPO clipping therefore fails to bound right-tail spikes on negative-advantage trajectories, explaining why a single MoE routing jump can smash weights in one step.

<a name="sec-25-1-4"></a>

### 25.1.4 Why Long-Audio Reasoning Drops the Critic: Six Knobs in One Master Equation

Classic PPO computes per-token baselines $b(s_t)$ by training a separate **value network (Critic)** matching the Actor in parameter count. On a `7B` to `30B` audio Thinker generating `2,048` to `4,096` reasoning tokens, a Critic triggers three structural failures. First, memory doubles: storing Actor, Critic, Reference, and Reward weights plus optimizer states overflows a single `80 GiB` GPU immediately. Second, cold-start variance explodes: audio reasoning yields one sparse outcome reward at the final token, so the Critic spends hundreds of early steps guessing intermediate token values and distorting policy updates. Third, multimodal non-stationarity means the Critic struggles to track simultaneous shifts in the audio frontend and language trunk.

Since the group mean across `4` sampled answers already serves as an unbiased baseline, why keep a Critic at all? That insight powers the modern critic-free RLVR family starting with GRPO (`arXiv:2402.03300`)—spanning GRPO, DAPO, Dr. GRPO, GSPO, CISPO, and SAPO. Before dissecting each optimizer, one master equation unifies the entire chapter into **six tunable knobs**:

$$
\nabla_\theta \mathcal{J}_{\mathrm{master}}(\theta)
= \mathbb{E}_{x,\, \{y_j\} \sim \pi_{\mathrm{samp}}}\!\left[
\sum_{t \in \mathcal{M}(y_j)}
\underbrace{w_{j,t}(\theta)}_{\mathrm{Gate\ Weight}}
\cdot
\underbrace{A_j(x, y_j)}_{\mathrm{Relative\ Adv}}
\cdot
\underbrace{\nabla_\theta \ln \pi_\theta\!\left(y_{j,t} \mid x, y_{j,<t}\right)}_{\mathrm{LogProb\ Grad}}
\right]
- \beta_{\mathrm{KL}}\, \nabla_\theta D_{\mathrm{KL}}\!\left(\pi_\theta \,\|\, \pi_{\mathrm{ref}}\right)
\tag{25-4}
$$

Here, $\pi_{\mathrm{samp}}$ denotes the actual rollout sampling distribution, $\mathcal{M}(y_j)$ is the active token mask receiving policy gradients, $w_{j,t}(\theta)$ represents the trust-region gating weight, $A_j(x, y_j)$ is trajectory-level relative advantage, and $\beta_{\mathrm{KL}} \ge 0$ controls anchoring to reference policy $\pi_{\mathrm{ref}}$. Every optimizer in this chapter simply adjusts how $A_j$ is normalized, how $w_{j,t}$ clips or decays, how $\mathcal{M}(y_j)$ filters groups, and how the trailing KL term is differentiated.

![Figure 25-2: Group-relative critic-free advantage construction and trust-region clipping window schematic](../figures_en/svg/svg_ch13_grpo_diffro.svg)

*Figure 25-2(a) illustrates critic-free optimization: sampling $G = 4$ trajectories per prompt computes relative advantages $\hat{A}_j$ directly from group mean and population standard deviation. Panel (b) marks active vs clipped bands inside $1 \pm \varepsilon$; the differentiable straight-through and continuous-flow branches on the right are covered in Chapter 26's boundary box.*

Removing the Critic cuts static memory in half, yet we still attach a KL leash at the end of Eq. `(25-4)` to stop online updates from corrupting fluent listening and language skills. Ironically, that innocent-looking KL regularizer hides the most common silent autograd bug in production RL codebases.

---

<a name="sec-25-2"></a>

## 25.2 Schulman KL Estimators and the `.detach()` Autograd Trap First

Summing exact KL divergence across a `152k`-token vocabulary at every decoding step would blow out memory storing full probability tensors. Almost every open-source RL framework therefore uses Monte Carlo estimators evaluated solely on sampled tokens—specifically John Schulman's $k_1, k_2, k_3$ estimators. Nearly every GRPO tutorial recommends $k_3$ because it is strictly non-negative and low-variance near $\pi_{\mathrm{ref}}$. Yet dropping `k3` straight into a PyTorch loss triggers a silent calculus direction reversal.

<a name="sec-25-2-1"></a>

### 25.2.1 Production Takeaway First: Autodiff on `k3` vs Forgetting `.detach()` Inside Advantage

Let us state the engineering rule up front, then prove the calculus line by line. Define the per-step reference-minus-policy log-ratio $\Delta_t = \ln \pi_{\mathrm{ref}}(y_t) - \ln \pi_\theta(y_t)$ and probability ratio $r_t = \exp(\Delta_t) = \pi_{\mathrm{ref}}(y_t) / \pi_\theta(y_t)$. Schulman's three estimators read:

$$
k_1(r_t) = -\ln r_t = \ln \frac{\pi_\theta(y_t)}{\pi_{\mathrm{ref}}(y_t)},
\qquad
k_2(r_t) = \frac{1}{2}\bigl(\ln r_t\bigr)^2,
\qquad
k_3(r_t) = r_t - \ln r_t - 1 \ge 0
\tag{25-5}
$$

Here, $r_t = \pi_{\mathrm{ref}}(y_t) / \pi_\theta(y_t) > 0$ denotes the reference-to-policy probability ratio at sampled token $y_t$. By the elementary convexity bound $e^u - u - 1 \ge 0$ (zero iff $r_t = 1$), $k_3$ is non-negative at every sample. Taking expectation under $y \sim \pi_\theta$ gives $\mathbb{E}_{y \sim \pi_\theta}[\pi_{\mathrm{ref}}(y)/\pi_\theta(y)] = \sum_y \pi_{\mathrm{ref}}(y) = 1$, so $\mathbb{E}_{y \sim \pi_\theta}[k_3(r)] = D_{\mathrm{KL}}(\pi_\theta \,\|\, \pi_{\mathrm{ref}})$. As a **scalar value estimator**, $k_3$ is strictly unbiased for reverse KL.

However, **an unbiased value estimate for reverse KL does not mean calling `.backward()` on `k3` produces the reverse-KL gradient**. Three common PyTorch patterns behave very differently:

```python
# logp_theta requires_grad=True; logp_ref is frozen; log_ratio = logp_ref - logp_theta
r = torch.exp(log_ratio)
k3 = r - log_ratio - 1.0  # scalar expectation == D_KL(pi_theta || pi_ref)

# [Pattern A: Direct autodiff as a standalone loss term]
# Exact expected gradient equals FORWARD KL: d/dtheta D_KL(pi_ref || pi_theta)!
loss_forward_kl = policy_loss + beta_kl * k3.mean()

# [Pattern B: Exact reverse-KL optimization] -> MUST use .detach() to stop gradient!
# Variant B1 (score function): E[sg(log(pi_theta / pi_ref)) * log pi_theta]
loss_reverse_kl_score = policy_loss + beta_kl * ((-log_ratio).detach() * logp_theta).mean()
# Variant B2 (full Leibniz product rule): k3 + sg(k3) * log pi_theta
loss_reverse_kl_leibniz = policy_loss + beta_kl * (k3 + k3.detach() * logp_theta).mean()

# [DANGEROUS BUG C: Subtracting un-detached k3 inside Advantage before multiplying logp_theta]
# adv_bad = adv_raw - beta_kl * k3  # <-- missing .detach()!
# loss_bad = -(adv_bad * logp_theta).mean()
# Consequence: autodiff differentiates k3 inside adv_bad and multiplies by logp_theta!
# Because logp_theta is always negative (typically -2 to -10), the extra term both
# amplifies gradient magnitude and INVERTS THE KL SIGN, pushing pi_theta away from pi_ref!
```

Those fifteen lines of code prevent two of the stealthiest bugs in online RL. First, adding `k3` straight into the loss (Pattern A) runs cleanly with a smooth loss curve, yet actually minimizes **forward KL** $D_{\mathrm{KL}}(\pi_{\mathrm{ref}} \,\|\, \pi_\theta)$ (mode-covering, diversity-preserving) rather than **reverse KL** $D_{\mathrm{KL}}(\pi_\theta \,\|\, \pi_{\mathrm{ref}})$ (mode-seeking, locking onto high-confidence peaks). Second, subtracting KL as a per-token reward penalty $\tilde{A}_t = \hat{A}_t - \beta_{\mathrm{KL}} k_{3,t}$ without calling `.detach()` on `k3` (Bug C) differentiates `k3` inside the product $\tilde{A}_t \ln \pi_\theta$ and multiplies by negative $\ln \pi_\theta$, flipping the KL gradient sign and destabilizing training.

<a name="sec-25-2-2"></a>

### 25.2.2 Why Direct Autodiff on `k3` Yields Exact Forward KL

Three zero-skip calculus steps reveal the mechanism. In Monte Carlo rollouts, sampled tokens $y \sim \pi_\theta$ are discrete constants once generated, so PyTorch autodiff treats the sampling distribution as frozen ($\operatorname{sg}[\pi_\theta]$) and differentiates only the explicit $\theta$ inside $k_3(r(y; \theta))$. Applying the full Leibniz product rule to $\nabla_\theta \mathbb{E}_{y \sim \pi_\theta}[k_3(r)]$ produces two terms:

$$
\nabla_\theta D_{\mathrm{KL}}\!\left(\pi_\theta \,\|\, \pi_{\mathrm{ref}}\right)
= \nabla_\theta \sum_y \pi_\theta(y)\, k_3\!\bigl(r(y)\bigr)
= \underbrace{\mathbb{E}_{y \sim \operatorname{sg}[\pi_\theta]}\!\left[\nabla_\theta k_3\!\bigl(r(y)\bigr)\right]}_{\mathrm{Path\ Term\ (direct\ autodiff\ on\ } k_3\mathrm{)}}
+ \underbrace{\mathbb{E}_{y \sim \operatorname{sg}[\pi_\theta]}\!\left[\operatorname{sg}\!\bigl[k_3(r(y))\bigr]\,\nabla_\theta \ln \pi_\theta(y)\right]}_{\mathrm{Score\ Function\ Term}}
\tag{25-6}
$$

Here, $\operatorname{sg}[\cdot]$ denotes the stop-gradient operator. Now evaluate the first term (direct autodiff on `k3`) explicitly. Because $\nabla_\theta r = \nabla_\theta(\pi_{\mathrm{ref}} / \pi_\theta) = -r\,\nabla_\theta \ln \pi_\theta$ and $\nabla_\theta(-\ln r) = +\nabla_\theta \ln \pi_\theta$, adding them yields $\nabla_\theta k_3(r) = (1 - r)\nabla_\theta \ln \pi_\theta$. Taking expectation under $y \sim \pi_\theta$ splits into two sums:

$$
\begin{aligned}
\mathbb{E}_{y \sim \operatorname{sg}[\pi_\theta]}\!\left[\nabla_\theta k_3\!\bigl(r(y)\bigr)\right]
&= \sum_y \pi_\theta(y)\,\bigl(1 - r(y)\bigr)\,\nabla_\theta \ln \pi_\theta(y) \\
&= \underbrace{\sum_y \pi_\theta(y)\,\nabla_\theta \ln \pi_\theta(y)}_{=\,\nabla_\theta \sum_y \pi_\theta(y)\,=\,0}
 - \sum_y \pi_\theta(y)\,\frac{\pi_{\mathrm{ref}}(y)}{\pi_\theta(y)}\,\nabla_\theta \ln \pi_\theta(y) \\
&= -\sum_y \pi_{\mathrm{ref}}(y)\,\nabla_\theta \ln \pi_\theta(y)
 = \nabla_\theta \sum_y \pi_{\mathrm{ref}}(y)\,\ln\frac{\pi_{\mathrm{ref}}(y)}{\pi_\theta(y)}
 = \nabla_\theta D_{\mathrm{KL}}\!\left(\pi_{\mathrm{ref}} \,\|\, \pi_\theta\right)
\end{aligned}
\tag{25-7}
$$

Here, the first sum vanishes identically by normalization, while $\pi_\theta(y)$ cancels in the second sum to recover the exact gradient of **forward KL** $D_{\mathrm{KL}}(\pi_{\mathrm{ref}} \,\|\, \pi_\theta)$. Sanity check at the degenerate limit: when $\pi_\theta = \pi_{\mathrm{ref}}$, we have $r(y) \equiv 1$ and both forward and reverse KL gradients vanish; once $\pi_\theta$ drifts away, the two directions diverge sharply.

![Figure 25-3: Schulman KL k3 autodiff direction reversal mechanism and single-GPU A800 online RL VRAM breakdown](../figures_en/svg/svg_v3_v4_04_a800_rl_vram_kl_k3.svg)

*Figure 25-3 (left) contrasts direct `k3` autodiff (forward KL gradient) against `.detach()`-protected reverse KL paths (`k3 + k3.detach()*log pi` and `k1.detach()`), flagging the sign reversal when `.detach()` is omitted inside advantage subtraction. Panel (right) previews §25.6's single-GPU A800 (`80 GiB`, `G = 4, L = 2048`) VRAM stack.*

<details data-pdf-mode="open-compact"><summary>[Math Deep Dive] Exact Fraction Proof and G35 Kernel Verification on Binary Vocabulary [3/4, 1/4]</summary>

Consider a minimal binary policy governed by a single logit $z$: $\pi_\theta(z) = [\sigma_{\mathrm{sig}}(z),\, 1 - \sigma_{\mathrm{sig}}(z)]$, with uniform reference $\pi_{\mathrm{ref}} = [\frac{1}{2}, \frac{1}{2}]$. Evaluate at $\pi_\theta = [\frac{3}{4}, \frac{1}{4}]$ ($z_0 = \ln 3$):

1. Compute ratios and weights: $r = [\frac{1/2}{3/4},\, \frac{1/2}{1/4}] = [\frac{2}{3},\, 2]$, so $1 - r = [+\frac{1}{3},\, -1]$.
2. Compute log-probability derivatives with respect to $z$: $\frac{\partial \ln \pi_\theta(0)}{\partial z} = 1 - \frac{3}{4} = +\frac{1}{4}$ and $\frac{\partial \ln \pi_\theta(1)}{\partial z} = -\frac{3}{4}$.
3. Compute the expected direct-autodiff gradient of `k3`:

   $$
   \frac{3}{4} \cdot \left(+\frac{1}{3}\right) \cdot \left(+\frac{1}{4}\right) + \frac{1}{4} \cdot (-1) \cdot \left(-\frac{3}{4}\right) = \frac{1}{16} + \frac{3}{16} = +\frac{4}{16} = +\frac{1}{4} = +0.25
   $$
4. Compare with exact forward KL gradient: $\frac{\partial}{\partial z} D_{\mathrm{KL}}(\pi_{\mathrm{ref}} \,\|\, \pi_\theta) = \pi_\theta(0) - \pi_{\mathrm{ref}}(0) = \frac{3}{4} - \frac{1}{2} = \mathbf{+0.25}$—an exact match.
5. Compare with exact reverse KL gradient: $\frac{\partial}{\partial z} D_{\mathrm{KL}}(\pi_\theta \,\|\, \pi_{\mathrm{ref}}) = \frac{3}{4} \cdot \frac{1}{4} \cdot \bigl(\ln\frac{3}{2} - \ln\frac{1}{2}\bigr) = \frac{3}{16}\ln 3 \approx \mathbf{+0.2060}$.

Running `kl_k3_grad_check()` in [`g35_six_rlvr_kl_k3.py`](../codes/kernels/g35_six_rlvr_kl_k3.py) with central finite differences confirms `fd_k3_autodiff_grad = +0.2500` matching analytic forward KL (`+0.2500`), while both the stop-gradient surrogate and the Leibniz form return `+0.2060` matching analytic reverse KL (`+0.2060`). When the policy sharpens to $\pi_\theta = [0.9, 0.1]$, forward KL gradient climbs to `+0.4000` while reverse KL gradient is only `+0.1978`—a **`2.02×`** discrepancy.

</details>

<a name="sec-25-2-3"></a>

### 25.2.3 Engineering Policy Choice and a Crucial Audio Warning: KL Cannot Cure "Auditory Blindness"

Once the directions are transparent, picking a KL formulation is straightforward. If your task benefits from preserving exploration diversity—such as open-ended acoustic reasoning across multiple auditory cues—Pattern A (direct autodiff on `k3`) is fine. Simply record it honestly in logs as a forward-KL mode-covering constraint. Conversely, if your task demands tight suppression of low-probability hallucinations—such as strict voice instruction following or full-duplex safety anchoring—use Pattern B1 or B2 with `.detach()` for exact reverse KL.

Keep one domain-specific warning firmly in mind for audio Thinkers: **neither forward KL nor reverse KL cures the "silent-audio guessing" blindness from the chapter opening**. The reason is simple: reference model $\pi_{\mathrm{ref}}$ itself was pretrained on massive text corpora before audio adaptation, so it carries strong text-prior habits. Cranking up $\beta_{\mathrm{KL}}$ pulls the policy right back toward guessing from text priors! Curing auditory blindness requires cutting off reward at the source via Chapter 26's counterfactual audio-masking gate (MGRD), not tightening the KL leash.

With KL direction secured, we put standard GRPO on the track. Yet merely stretching one wrong exam answer to four times its original length exposes four structural defects—leading directly to the four flagship optimizers dissected next.

---

<a name="sec-25-3"></a>

## 25.3 Four Flagship RLVR Optimizers: One Failure Mode, One Scalpel

Modern critic-free optimizers are not isolated inventions; they form a clean causal chain where each fix uncovers the next scale-dependent bottleneck. **GRPO** removes the Critic yet introduces length bias, difficulty variance skew, and entropy collapse. **DAPO** adds asymmetric Clip-Higher bounds, dynamic tie filtering, and token-level global normalization. **Dr. GRPO** strips out both length and standard-deviation bias for unbiased gradients. At sparse-MoE scale, **GSPO** upgrades ratios to sequence geometric mean. Below we derive each step with hand-checkable counterexamples.

<a name="sec-25-3-1"></a>

### 25.3.1 GRPO: Critic-Free Starting Point and Four Hidden Failure Modes

**Group Relative Policy Optimization (GRPO, `arXiv:2402.03300`)** samples $G$ trajectories $\{y_1, \dots, y_G\}$ for each audio prompt $x$, collects scalar verifier scores $\{R_1, \dots, R_G\}$, and standardizes them using the group mean and population standard deviation (`ddof=0`, since these $G$ draws constitute the full finite update group):

$$
\mu_R = \frac{1}{G}\sum_{j=1}^{G} R_j,
\qquad
\sigma_R = \sqrt{\frac{1}{G}\sum_{j=1}^{G}\left(R_j - \mu_R\right)^2},
\qquad
\hat{A}_j = \frac{R_j - \mu_R}{\sigma_R + \delta_r}
\tag{25-8}
$$

Here, $\mu_R$ and $\sigma_R$ denote the group return mean and population standard deviation across $G$ rollouts, and $\delta_r \approx 10^{-8}$ prevents division by zero. Broadcasting $\hat{A}_j$ to every token in trajectory $j$ inside PPO clipping plus a KL penalty gives the standard GRPO objective:

$$
\mathcal{J}_{\mathrm{GRPO}}(\theta)
= \mathbb{E}_{x,\, \{y_j\}}\!\left[
\frac{1}{G}\sum_{j=1}^{G}\frac{1}{L_j}\sum_{t=1}^{L_j}
\left(
\min\!\Bigl(\rho_{j,t}(\theta)\hat{A}_j,\;\operatorname{clip}\!\bigl(\rho_{j,t}(\theta), 1 - \varepsilon, 1 + \varepsilon\bigr)\hat{A}_j\Bigr)
- \beta_{\mathrm{KL}}\, \widehat{D}_{\mathrm{KL}}^{(k_3)}
\right)
\right]
\tag{25-9}
$$

Here, $L_j = \lvert y_j\rvert$ represents the length of trajectory $j$ and $\varepsilon = 0.20$ is the symmetric clipping radius.

Though Eq. `(25-8)` and `(25-9)` look elegant, deploying them on real audio reasoning immediately triggers four failure modes:

1. **Defect 1 · Diluted Penalties on Long Wrong Answers (Length Bias)**: Take `4` exam papers with returns $R = [1, 1, 0, 0]$, giving $\mu_R = 1/2$, $\sigma_R = 1/2$, and $\hat{A} = [+1, +1, -1, -1]$. Suppose the two right answers and the `3`-rd short wrong answer have length $L = 2$, while the `4`-th long wrong answer rambles for $L = 8$ tokens. Plugging into $\frac{1}{G \cdot L_j}$ in Eq. `(25-9)`: each wrong token in the short failure receives gradient weight $\frac{1}{4 \times 2} = \mathbf{\frac{1}{8}}$ (`-0.125`), whereas each wrong token in the long ramble gets diluted to $\frac{1}{4 \times 8} = \mathbf{\frac{1}{32}}$ (`-0.03125`)—**rambling cuts the per-token penalty by `4×`**! Models quickly learn to pad uncertain answers with filler so wrong reasoning traces grow ever longer.
2. **Defect 2 · Zero-Variance Tie Collapse and Difficulty Skew**: Sampling $G$ rollouts on a binary audio prompt with pass rate $p$ yields all-pass ($p^G$) or all-fail ($(1-p)^G$) ties where $\sigma_R = 0$ and the policy surrogate gradient vanishes identically:

$$
P_{\mathrm{collapse}}(p, G) = p^G + (1 - p)^G,
\qquad
U_{\mathrm{eff}}(p, G) = 1 - p^G - (1 - p)^G
\tag{25-10}
$$

Here, $P_{\mathrm{collapse}}$ denotes the probability of a zero-variance tie group and $U_{\mathrm{eff}}$ represents effective batch utilization. Quick check at `G = 8`: medium prompts ($p = 0.5$) waste only $2 \times 0.5^8 \approx \mathbf{0.8\%}$, whereas easy prompts ($p = 0.95$) collapse $0.95^8 \approx \mathbf{66.3\%}$ of the time—two-thirds of expensive audio rollouts do zero learning! Conversely, extreme prompts like `[1, 1, 1, 0]` or `[1, 0, 0, 0]` have smaller $\sigma_R = \sqrt{3}/4 \approx 0.433$ than medium prompts (`0.5`), so dividing by $\sigma_R$ magnifies gradients on outlier prompts and introduces hidden difficulty bias.

3. **Defect 3 · Symmetric Clipping Starves Low-Probability Exploration Tokens (Entropy Collapse)**: Self-correction pivot tokens in audio reasoning—such as `"Wait"` or `"actually that was a siren"`—often start with probability `0.01`. Symmetric cap `1 + 0.20 = 1.20` lets them reach at most `0.012` per update before gradients zero out, whereas safe filler tokens at `0.80` jump straight to `0.96`. Exploratory tokens starve and policy entropy collapses.
4. **Defect 4 · Sparse MoE Per-Token Routing Spikes**: In sparse MoE backbones, a single routing switch sends one token's $\rho_{j,t}$ soaring by tens of multiples, overwhelming token-level clipping.

![Figure 25-4: GRPO zero-variance collapse U-shaped wall and single-proxy reward hacking scissor curves](../figures_en/fig56_ch11_grpo_zero_variance_collapse.png)

*Figure 25-4 (left) plots the U-shaped tie wall where fixed $G = 8$ waste exceeds `66%` as $p \to 0$ or $p \to 1$; (right) previews §25.5's single-proxy scissor divergence where proxy scores keep climbing while real perceived audio quality degrades past the inflection point.*

<a name="sec-25-3-2"></a>

### 25.3.2 DAPO: Clip-Higher, Dynamic Sampling, and Token-Level Global Loss

**DAPO (`arXiv:2503.14476`)** takes three surgical scalpels to GRPO's first three defects at once. First, **decoupled clipping bounds (Clip-Higher)** keep tight lower bound $\varepsilon_{\mathrm{low}} = 0.20$ to prevent sudden probability drops while raising upper bound $\varepsilon_{\mathrm{high}} = 0.28$ so rare reflection tokens have room to grow. Second, **dynamic sampling** filters out zero-variance all-pass or all-fail groups online, refilling batches exclusively with mixed groups satisfying $0 < \lvert\{j : R_j = 1\}\rvert < G$. Third, **token-level global normalization** replaces per-trajectory $1 / L_j$ averaging with the group total token count $\sum_{j=1}^G L_j$:

$$
\mathcal{J}_{\mathrm{DAPO}}(\theta)
= \mathbb{E}_{x,\, \{y_j\}}\!\left[
\frac{1}{\sum_{j=1}^{G} L_j}
\sum_{j=1}^{G}\sum_{t=1}^{L_j}
\min\!\Bigl(\rho_{j,t}(\theta)\hat{A}_j,\;\operatorname{clip}\!\bigl(\rho_{j,t}(\theta),\, 1 - \varepsilon_{\mathrm{low}},\, 1 + \varepsilon_{\mathrm{high}}\bigr)\hat{A}_j\Bigr)
\right]
\tag{25-11}
$$

Here, denominator $\sum_{j=1}^{G} L_j$ denotes total generated tokens across all $G$ trajectories in the group, dynamic filtering enforces $\sigma_R > 0$, and typical clip radii are $\varepsilon_{\mathrm{low}} = 0.20$ and $\varepsilon_{\mathrm{high}} = 0.28$.

**Two Quick Checks on DAPO Gains**: (1) Suppose reflection token `"Wait"` rises from `0.01` to `0.0125`, giving $\rho = 1.25$: GRPO (`1.20` ceiling) zeros its gradient, whereas DAPO (`1.28` ceiling) preserves full positive signal and slows entropy decay. (2) Returning to the `L = [2, 2, 2, 8]` exam papers (`14` total tokens), DAPO assigns every wrong token equal weight `-1/14 ≈ -0.0714`. Total negative penalty on the `8`-token ramble (`-0.5714`) is now **`4×`** the `2`-token mistake (`-0.1429`), closing the verbosity loophole!

**Audio Migration Warning**: The original DAPO paper dropped KL regularization ($\beta_{\mathrm{KL}} = 0$) on math competitions to maximize exploration. In open-ended audio QA, paralinguistics, and full-duplex speech, zero KL lets policies drift rapidly off natural spoken cadence into brittle templates. Keep a mild KL weight ($\beta_{\mathrm{KL}} \in [0.005, 0.02]$) on audio tasks, and watch wall-clock overhead when very hard prompts trigger heavy dynamic resampling.

<a name="sec-25-3-3"></a>

### 25.3.3 Dr. GRPO: Removing Length and Standard-Deviation Bias for Unbiased Gradients

Even in DAPO, the denominator $\sum_j L_j$ fluctuates randomly with sampled lengths, and dividing by $\sigma_R$ keeps difficulty bias. **Dr. GRPO (`arXiv:2503.20783`)** restores first-principles unbiasedness with two edits. First, replace $L_j$ with a fixed constant $C_{\max}$ (such as $L_{\max}$). Second, drop $\sigma_R$ to keep pure mean-centered advantage $\tilde{A}_j = R_j - \mu_R$:

$$
\tilde{A}_j = R_j - \frac{1}{G}\sum_{k=1}^{G} R_k,
\qquad
\mathcal{J}_{\mathrm{Dr.GRPO}}(\theta)
= \mathbb{E}_{x,\, \{y_j\}}\!\left[
\frac{1}{G \cdot C_{\max}}\sum_{j=1}^{G}\sum_{t=1}^{L_j}
\min\!\Bigl(\rho_{j,t}(\theta)\tilde{A}_j,\;\operatorname{clip}\!\bigl(\rho_{j,t}(\theta),\, 1 - \varepsilon,\, 1 + \varepsilon\bigr)\tilde{A}_j\Bigr)
\right]
\tag{25-12}
$$

Here, $C_{\max}$ denotes a fixed normalization constant independent of realized rollout length and $\tilde{A}_j$ represents the unscaled group-centered advantage. Because $G \cdot C_{\max}$ is constant and $\mu_R$ has zero expected bias (leave-one-out is strictly unbiased; group mean differs only by constant factor $(G-1)/G$), Dr. GRPO restores an unbiased policy-gradient estimator. Inspect the site hyperlink to the [R1-Zero critical analysis paper figure (Dr. GRPO Fig. 1)](../figures/papers/tier2/PF-76.png) to see how eliminating length bias halts runaway wrong-answer expansion at equal accuracy.

Check the same `4` papers (`L = [2, 2, 2, 8]`, $R = [1, 1, 0, 0]$, $C_{\max} = 8$): $\tilde{A} = [+0.5, +0.5, -0.5, -0.5]$ and shared scale is $\frac{1}{4 \times 8} = \frac{1}{32}$. Every wrong token receives identical gradient $-\frac{0.5}{32} = -\frac{1}{64}$ (`-0.015625`). The long failure thus takes `-0.125` total penalty—exactly `4×` the short failure's `-0.03125`—without $1/\sigma_R$ skew on easy groups like `[1, 1, 1, 0]`. **Falsifiable Failure Boundary**: In multi-task audio mixtures with mismatched reward scales (say ASR in `[0, 1]` vs full-duplex reward in `[-5, +5]`), dropping $1/\sigma_R$ lets large-scale tasks dominate. Normalize task reward scales externally before entering the optimizer.

![Figure 25-5: Gradient gating curves for GRPO, DAPO, SAPO, and CISPO alongside Dr. GRPO removal of long-error penalty dilution](../figures_en/fig158_ch10_rl_gate_dapo_sapo_cispo.png)

*Figure 25-5(b) stretches a wrong answer from `40` to `400` tokens: vanilla GRPO dilutes per-token penalty by `10×`, while Dr. GRPO holds the penalty completely flat to seal the verbosity shortcut. Panel (a) contrasts out-of-band derivative behavior across four gates explored further in §25.4.*

<a name="sec-25-3-4"></a>

### 25.3.4 GSPO: Sequence Geometric-Mean Ratio and the `4e-4` Narrow Window That Saves Sparse MoE

Once an audio backbone scales from a `7B` dense model to a `30B-A3B` sparse MoE (such as `128` experts with top-`8` routing per layer), all three token-level optimizers hit routing instability within tens of steps. Even a tiny router weight nudge can flip borderline acoustic tokens from expert A to expert B, jumping single-step log-probabilities by $\pm 1.5$ and pushing $\rho_{j,t}$ past `4.5` or even `40`. Under §25.1.3's negative-advantage loophole, a single routing spike on a failing trajectory blasts the entire gradient batch.

**Group Sequence Policy Optimization (GSPO, `arXiv:2507.18071`)** realigns ratio granularity with reward granularity: because RLVR awards one score per trajectory, importance sampling belongs at the **sequence level**, not stitched token by token. To avoid length-dependent numerical underflow, GSPO defines $s_j(\theta)$ as the **length-normalized geometric mean** of token ratios across sequence $y_j$:

$$
s_j(\theta)
= \left(\frac{\pi_\theta(y_j \mid x)}{\pi_{\mathrm{old}}(y_j \mid x)}\right)^{\frac{1}{L_j}}
= \exp\!\left(\frac{1}{L_j}\sum_{t=1}^{L_j}\ln\frac{\pi_\theta\!\left(y_{j,t} \mid x, y_{j,<t}\right)}{\pi_{\mathrm{old}}\!\left(y_{j,t} \mid x, y_{j,<t}\right)}\right)
\tag{25-13}
$$

Here, $s_j(\theta)$ denotes the sequence-level geometric-mean importance ratio for trajectory $j$ and $L_j = \lvert y_j\rvert$ is sequence length. Substituting $s_j(\theta)$ into the clipped surrogate gives one shared scalar weight across every token in the unclipped sequence:

$$
\mathcal{J}_{\mathrm{GSPO}}(\theta)
= \mathbb{E}_{x,\, \{y_j\}}\!\left[
\frac{1}{G}\sum_{j=1}^{G}
\min\!\Bigl(s_j(\theta)\hat{A}_j,\;\operatorname{clip}\!\bigl(s_j(\theta),\, 1 - \varepsilon_{\mathrm{GSPO}},\, 1 + \varepsilon_{\mathrm{GSPO}}\bigr)\hat{A}_j\Bigr)
\right],
\qquad
\nabla_\theta \mathcal{J}_{\mathrm{GSPO}}^{(j)}
= \frac{s_j(\theta)\,\hat{A}_j}{G \cdot L_j}\sum_{t=1}^{L_j}\nabla_\theta \ln \pi_\theta(y_{j,t})
\tag{25-14}
$$

Here, $\varepsilon_{\mathrm{GSPO}}$ denotes the sequence-level clip radius, which production runs lock strictly to **`3e-4`–`4e-4`**—never reusing token-level `0.20`.

**Two Must-Know Mental Rules for GSPO**:

1. **Why geometric mean instead of arithmetic mean?** Suppose two neighboring tokens suffer opposite MoE routing log-shifts `+1.5` and `-1.5` (ratios `4.48` and `0.22`). Their arithmetic mean stays inflated at `(4.48 + 0.22) / 2 = 2.35`, leaving spikes alive; their geometric mean is $\sqrt{4.48 \times 0.22} = \exp((+1.5 - 1.5)/2) = \mathbf{1.00}$, canceling opposite routing jumps cleanly in log space!
2. **Why lock $\varepsilon_{\mathrm{GSPO}}$ near `4e-4`?** On an `L = 100`-token response, small-deviation compounding $(1 + \varepsilon)^L \approx 1 + L\varepsilon$ shows that $\varepsilon_{\mathrm{GSPO}} = 4 \times 10^{-4}$ (`0.04%` per token) bounds full-sequence probability drift near `100 × 0.04% = 4%` ($1.0004^{100} \approx 1.041$). Accidentally pasting token-level `0.20` into GSPO allows sequence ratio drift up to $1.20^{100} \approx \mathbf{8.3 \times 10^7}$, erasing the trust region entirely!

**Falsifiable Failure Boundary**: On very long dense outputs—such as a `5`-minute speech transcript containing only one error at the end—pure sequence averaging smears credit across hundreds of correct tokens and dilutes localized fixes. Pair GSPO with segment-level advantages or Chapter 26's critical-window masks on such tasks.

![Figure 25-6: Comparison of token-level GRPO routing spikes versus sequence-level GSPO geometric-mean smoothing in sparse MoE audio RL](../figures_en/fig151_concept_grpo_vs_gspo_moe_routing.png)

*Figure 25-6(a) shows just two MoE expert jumps creating sharp `3.28` and `3.22` token spikes; panel (b) shows sequence geometric averaging compressing the entire trajectory smoothly back near `1.14`, enabling stable sparse-MoE convergence with a `4e-4` clip window.*

To hear the acoustic contrast between high-temperature token-level variance collapse and sequence-level GSPO smoothing, the table below mounts the **`ch10`** shared-gain listening pair (`16 kHz` mono, `2.56 s`, real expressive English speech master, locked export gain **`0.844665`**). Please **lower your volume before playback**:

| Audio File (`ch10` Shared-Gain Pair) | Frame $f_0$ Delta `RMS` | Listening Focus (GRPO High-Temp Collapse vs GSPO Smooth Alignment) |
|---|---|---|
| [ch10_grpo_collapse_high_temp_jitter.wav](../codes/chapters/ch10/audio/ch10_grpo_collapse_high_temp_jitter.wav) | `105.04 Hz` (`1.05×` rougher) | **GRPO high-temp collapse**: `40 ms` pitch/tempo warble and amplitude flutter with `64 ms` triple stutter repeats at `0.86–1.06 s` and `1.62–1.82 s` |
| [ch10_gspo_aligned_smooth_speech.wav](../codes/chapters/ch10/audio/ch10_gspo_aligned_smooth_speech.wav) | `99.89 Hz` (baseline) | **GSPO smooth control**: Clean expressive speech control preserving fluent prosody with zero frame-level routing jitter or stutter repeats |

These four core optimizers handle over ninety percent of production audio RL deployments, yet all four rely on **hard clipping**—once a ratio crosses threshold, its gradient drops abruptly to zero. When you want rare exploratory tokens to retain bounded gradients or want negative advantages to decay smoothly faster than positive ones, two continuous-gating frontier variants enter the picture. First-time readers may skip §25.4 and jump straight to §25.5.

---

<a name="sec-25-4"></a>

## 25.4 `[Advanced · Optional]` CISPO, SAPO, and `G35` Six-Optimizer Numerical Benchmarks

<a name="sec-25-4-1"></a>

### 25.4.1 CISPO: Clip the Importance Weight Without Severing the Log-Probability Gradient

Long-chain acoustic reasoning often hinges on a few branching pivot tokens (such as `"However"` or `"re-listening to the high band"`). Because these tokens start at very low probability, $\rho_{j,t}$ easily leaps to `1.5` in one step; hard clipping in GRPO, DAPO, and Dr. GRPO cuts their gradient to zero right when learning matters most. **CISPO (`arXiv:2506.13585`)** eliminates this dead zone with a single stop-gradient wrap: detach $\operatorname{clip}(\rho_{j,t})$ as a pure scalar coefficient multiplying differentiable $\ln \pi_\theta$:

$$
\mathcal{J}_{\mathrm{CISPO}}(\theta)
= \mathbb{E}_{x,\, \{y_j\}}\!\left[
\frac{1}{G}\sum_{j=1}^{G}\frac{1}{L_j}\sum_{t=1}^{L_j}
\operatorname{sg}\!\Bigl(\operatorname{clip}\!\bigl(\rho_{j,t}(\theta),\, 1 - \varepsilon_{\mathrm{low}},\, 1 + \varepsilon_{\mathrm{high}}\bigr)\Bigr)
\,\hat{A}_j\,\ln \pi_\theta\!\left(y_{j,t} \mid x, y_{j,<t}\right)
\right]
\tag{25-15}
$$

Here, $\operatorname{sg}[\cdot]$ blocks gradients through the clipped ratio itself while keeping the full gradient path through $\ln \pi_\theta$ open. Quick comparison on pivot token `"However"` ($\rho = 1.5 > 1.28$, $\hat{A} = +1$): GRPO and DAPO pass `0` gradient, whereas CISPO caps the weight at `1.28` and still delivers bounded thrust $+1.28\,\nabla_\theta \ln \pi_\theta$. Without a hard zero barrier, however, high off-policy lag demands tighter $\varepsilon_{\mathrm{high}}$ paired with KL and entropy trips.

<a name="sec-25-4-2"></a>

### 25.4.2 SAPO: Separating the Surrogate Factor, Soft-Gate Derivative, and Asymmetric Temperatures

Whereas CISPO retains a piecewise-constant cap, **SAPO (`arXiv:2511.20347`)** drops hard cutoffs altogether. It assigns every token a smooth Sigmoid bell gate that decays exponentially with deviation, while using asymmetric temperatures $\tau_{\mathrm{sapo}}^+ < \tau_{\mathrm{sapo}}^-$ so negative advantages decay faster than positive ones—preventing aggressive error suppression from scattering probability mass onto unrelated gibberish. When deriving or coding SAPO, distinguish three quantities clearly:

$$
f(\rho) = \frac{4}{\tau_{\mathrm{sapo}}}\,\sigma_{\mathrm{sig}}\!\bigl(\tau_{\mathrm{sapo}}(\rho - 1)\bigr),
\qquad
f'(\rho) = 4\,s\,(1 - s) \in (0, 1],
\qquad
\frac{\partial \bigl(f(\rho)\hat{A}\bigr)}{\partial \ln \pi_\theta}
= \rho\, f'(\rho)\, \hat{A}
\tag{25-16}
$$

Here, $s = \sigma_{\mathrm{sig}}(\tau_{\mathrm{sapo}}(\rho - 1))$ denotes the standard logistic Sigmoid and $\tau_{\mathrm{sapo}} \in \{\tau_{\mathrm{sapo}}^+,\, \tau_{\mathrm{sapo}}^-\}$ switches by advantage sign (typically $\tau_{\mathrm{sapo}}^+ = 1.0,\, \tau_{\mathrm{sapo}}^- = 1.05$). Pay close attention to the chain-rule factor $\rho$: $f(\rho)$ is the surrogate factor, $f'(\rho) = 4s(1-s)$ is the unit-peak bell gate with respect to $\rho$, and because $\partial \rho / \partial \ln \pi_\theta = \rho$, the final multiplier on $\hat{A}\nabla_\theta \ln \pi_\theta$ is $\rho\, f'(\rho)$.

**Exact Fraction Verification at Three Analytic Checkpoints ($\tau_{\mathrm{sapo}} = 1.0$)**:

- Zero drift $\rho = 1$: $\tau(\rho - 1) = 0 \implies s = \frac{1}{2}$, surrogate $f(1) = 4 \cdot \frac{1}{2} = \mathbf{2.0}$, and soft gate $f'(1) = 4 \cdot \frac{1}{2} \cdot \frac{1}{2} = \mathbf{1.0}$ (matches standard policy gradient identically at zero drift);
- Mild drift $\rho = 1 + \ln 3$: $s = \frac{3}{4}$, surrogate $f = 4 \cdot \frac{3}{4} = \mathbf{3.0}$, and soft gate eases to $f' = 4 \cdot \frac{3}{4} \cdot \frac{1}{4} = \mathbf{\frac{3}{4} = 0.75}$;
- Larger drift $\rho = 1 + \ln 7$: $s = \frac{7}{8}$, surrogate $f = 4 \cdot \frac{7}{8} = \mathbf{3.5}$, and soft gate decays smoothly to $f' = 4 \cdot \frac{7}{8} \cdot \frac{1}{8} = \mathbf{\frac{7}{16} = 0.4375}$.

Running `sapo_weight_and_grad()` in [`g35_six_rlvr_kl_k3.py`](../codes/kernels/g35_six_rlvr_kl_k3.py) returns `sapo_f_rho = [2.0, 3.0, 3.5]` and `sapo_f_prime_rho = [1.0, 0.75, 0.4375]`, matching the hand fractions to every digit.

![Figure 25-7: Side-by-side comparison of six RLVR optimizers and the three-distribution off-policy drift loop](../figures_en/svg/svg_v3_v4_03_rlvr_6optimizers_offpolicy.svg)

*Figure 25-7 (top) maps the evolution from PPO across six critic-free optimizers (`GRPO / DAPO / Dr. GRPO / GSPO / CISPO / SAPO`) on advantage scaling, length normalization, and out-of-band gating; (bottom) illustrates the three-distribution off-policy drift loop and `G35` ratio stability bands analyzed in §25.5.*

<a name="sec-25-4-3"></a>

### 25.4.3 Live `G35` Kernel Verification: Exact Numbers Under Three Stress Scenarios

To ground all six formulas in reproducible measurements, we execute the pure-NumPy kernel [`g35_six_rlvr_kl_k3.py`](../codes/kernels/g35_six_rlvr_kl_k3.py) across three diagnostic stress scenarios:

1. **Stress Test 1 · Extreme Out-of-Band Ratio (`run_demo()`, `G = 4`, returns `[1.0, 0.5, -1.0, -0.5]`, trajectory `0` first-token $\rho_{0,0} = 1.50 > 1.28$)**: The table below reports live `G35` surrogate objectives and exact out-of-band gradients $\partial \mathcal{J} / \partial \ln \pi_{\theta, 0, 0}$;
2. **Stress Test 2 · Short vs Long Error Bias (`L = [2, 2, 2, 8]`, returns `[1, 1, 0, 0]`, $C_{\max} = 8$)**: Live runs confirm GRPO dilutes long-error token gradients from `-0.1250` down to `-0.03125` (total penalty flat at `-0.2500`), while DAPO (`-0.0714`) and Dr. GRPO (`-0.015625`) keep per-token penalties equal so the long error takes `4×` total penalty;
3. **Stress Test 3 · All-Tie Zero-Variance Group (returns `[1, 1, 1, 1]`)**: Live runs confirm GRPO and Dr. GRPO output zero advantage and waste a batch slot, whereas DAPO returns `dropped_tie_group = True` to discard the tie and preserve gradient density.

| Optimizer (`G35` Verified) | Default Upper $\varepsilon_{\mathrm{high}}$ | Test 1 Surrogate $\mathcal{J}$ | Out-of-Band Grad ($\rho = 1.50$) | Zero-Variance Tie Handling | Best-Fit Audio Thinker Architecture |
|---|---:|---:|---:|---|---|
| **GRPO** (`2402.03300`) | `0.20` | `+0.0259` | **`0.0000`** (hard cut) | Idles (`0` grad) | Baseline reference only; upgrade for production |
| **DAPO** (`2503.14476`) | `0.28` | `-0.0775` | **`0.0000`** (cut `> 1.28`) | **Dynamic drop** | First choice for dense `7B–14B` acoustic reasoning |
| **Dr. GRPO** (`2503.20783`) | `0.20` | `-0.0471` | **`0.0000`** (hard cut) | Idles (filter outside) | First choice to curb verbose audio CoT bloat |
| **GSPO** (`2507.18071`) | **`0.0004`** | `+0.0003` | **`0.0000`** (seq window) | Sequence-level zero | **Mandatory for sparse MoE (e.g., `30B-A3B`)** |
| **CISPO** (`2506.13585`) | `0.28` | `+0.0253` | **`+0.1349`** (bounded live) | Same as GRPO | Preserves rare reflection and pivot tokens |
| **SAPO** (`2511.20347`) | Soft gate | `+0.1016` | **`+0.1486`** (smooth decay) | Same as GRPO | Frontier smooth guardrail on sparse MoE |

*Evidence Tier*: `[Measured · deterministic pure-NumPy CPU run of codes/kernels/g35_six_rlvr_kl_k3.py]`. Notice that GSPO protects trajectory `0` cleanly once its three-token mean log-ratio crosses `4e-4`, whereas CISPO (`+0.1349`) and SAPO (`+0.1486`) preserve bounded non-zero gradients at $\rho = 1.50$ exactly as intended.

With all six optimizer formulas verified, production systems immediately face two realities omitted from textbook derivations: in async engines, the model that samples rollouts is never bit-identical to the model computing gradients; and even a spotless optimizer cannot stop a leaky reward function from inducing reward hacking.

---

<a name="sec-25-5"></a>

## 25.5 Three-Distribution Off-Policy Drift, Reward Hacking, and the `toy09` Audible Guardrail

<a name="sec-25-5-1"></a>

### 25.5.1 Three-Distribution Off-Policy Drift: The Hidden Rift Across Actor, Rollout Engine, and Reference

Textbook PPO and GRPO diagrams show only two policies—active $\pi_\theta$ and old $\pi_{\mathrm{old}}$—plus frozen reference $\pi_{\mathrm{ref}}$. Real single- or multi-GPU async audio RL stacks (`verl-omni` or `ms-swift` backed by `vLLM / SGLang`) actually run **three distinct probability distributions simultaneously**:

1. **Training Actor $\pi_\theta$**: Executes inside PyTorch + FSDP/DeepSpeed with BF16 kernels and gradient checkpointing to compute backward updates;
2. **Rollout Engine Behavior Policy $\pi_{\mathrm{beh}}$**: Executes inside `vLLM` or `SGLang` with PagedAttention, fused kernels, or FP8/W4A16 weight quantization to speed up long CoT decoding by `4×–8×`, and in async pipelines may lag training weights by `1`–`2` steps;
3. **Frozen Reference $\pi_{\mathrm{ref}}$**: Anchored at the SFT checkpoint solely to supply KL reference coordinates.

Handing `vLLM`-generated rollouts to the trainer while mistakenly treating the trainer's recomputed forward pass $\pi_{\mathrm{old}}^{\mathrm{train}}$ as the true sampling distribution introduces systematic bias from kernel mismatches, audio encoder pooling rounding, and async weight lag. Factoring out the behavior (rollout) distribution $\pi_{\mathrm{beh}}$ explicitly splits the true importance ratio into two factors:

$$
\rho_{j,t}^{\mathrm{full}}(\theta)
= \frac{\pi_\theta\!\left(y_{j,t} \mid s_t\right)}{\pi_{\mathrm{beh}}\!\left(y_{j,t} \mid s_t\right)}
= \underbrace{\frac{\pi_\theta\!\left(y_{j,t} \mid s_t\right)}{\pi_{\mathrm{old}}^{\mathrm{train}}\!\left(y_{j,t} \mid s_t\right)}}_{\mathrm{Inner\ Policy\ Ratio}}
\cdot
\underbrace{\frac{\pi_{\mathrm{old}}^{\mathrm{train}}\!\left(y_{j,t} \mid s_t\right)}{\pi_{\mathrm{beh}}\!\left(y_{j,t} \mid s_t\right)}}_{\mathrm{Staleness\ /\ Drift\ Ratio\ }w_{\mathrm{stale}}}
\tag{25-17}
$$

Here, $\pi_{\mathrm{old}}^{\mathrm{train}}$ denotes the training stack's initial forward probability on the batch, $\pi_{\mathrm{beh}}$ is the exact behavior (rollout) sampling probability emitted by the inference engine, and $w_{\mathrm{stale}}$ measures numerical and version staleness/drift between engines.

**Three Engineering Rules Against Drift**: First, always return per-token `rollout_logprob` directly from the inference engine and track $\lvert\ln w_{\mathrm{stale}}\rvert$ live. Second, on `1×A800 (sm_80)` hosts keep both training and rollout in `BF16` (never emulate FP8); on native-FP8 GPUs, fall back to BF16 rollout or apply Truncated Importance Sampling (clamped to `[0.5, 2.0]`) whenever mean $\lvert\ln w_{\mathrm{stale}}\rvert$ exceeds `0.05`. Third, on sparse MoE trunks where batch-size routing micro-differences can flip experts, pair **GSPO sequence ratios** with strict **One-Step Off-Policy** weight sync (at most `1` step lag).

![Figure 25-8: Log-density distribution compression comparing sequence geometric mean against token log-ratios under MoE routing drift](../figures_en/fig85_appc_grpo_gspo_ratio_variance.png)

*Figure 25-8 confirms GSPO's tail compression at sequence length $L = 64$ and `15%` jump rate: token ratios grow heavy multi-decade tails, whereas the sequence geometric mean stays tightly centered around `1.0`.*

<a name="sec-25-5-2"></a>

### 25.5.2 Dissecting Reward Hacking and the `toy09` 10-Second Audible Defense

Even with spotless off-policy correction, online RL's relentless search exploits any single-metric loophole within a few hundred steps—classic **Reward Hacking**. Its failure signature is structurally identical on both sides of an omni-modal audio stack:

- **On the Speech Generation Side**: Optimizing purely for external ASR `1 - WER` pushes the model into a robotic "airport-announcement chant"—stretching syllables, inserting `240 ms` pauses, and locking pitch to a flat `175 Hz` monotone. Automatic recognizers love mechanical pacing, dropping WER to `3%` while human naturalness collapses (`WaveRL, arXiv:2612.18324` likewise finds silence padding gaming frozen teacher-likelihood rewards).
- **On the Thinker Reasoning Side**: The exact same dynamic mutates into **endless reasoning chanting** and **boilerplate recitation**. When rule rewards favor longer `<think>` blocks—or vanilla GRPO's $1/L_j$ dilutes long-error penalties—the model loops phrases like "Let me listen carefully again... this clip contains clear human speech..." until exhausting its `2,048`-token budget without extracting any new acoustic cue.

Run the 10-second offline micro-toy [`toy09_grpo_chanting.py`](../codes/toys/toy09_grpo_chanting.py) (pure NumPy, zero GPU, derived from real Mandarin female speech at shared `-18 dBFS` export gain `-0.6 dB`) to hear and verify how multi-axis guardrails plus KL flip single-metric reward hacking on its head:

```bash
.venv/bin/python codes/toys/toy09_grpo_chanting.py --verify
.venv/bin/python codes/toys/toy09_grpo_chanting.py --break wer_only
```

| Live Audition Pair (`toy09_grpo_chanting.py`) | Loudness `CV` | Pitch `f0_CV` | Prosody $R_{\mathrm{pros}}$ | WER-Only Adv $\hat{A}_{\mathrm{WER}}$ | Prosody + KL Adv $\hat{A}_{\mathrm{grd}}$ |
|---|---:|---:|---:|---:|---:|
| **Robotic Chanting** ([`ch10_wer_reward_hacking_robotic.wav`](../codes/chapters/ch10/audio/ch10_wer_reward_hacking_robotic.wav)) | `0.54` | **`0.004`** (flat pitch) | `0.42` | **`+1.51`** (wrongly ranked #1) | **`-1.47`** (cleanly suppressed) |
| **Natural Female Speech** ([`ch10_prosody_kl_guarded_natural.wav`](../codes/chapters/ch10/audio/ch10_prosody_kl_guarded_natural.wav)) | `0.68` | **`0.228`** (expressive) | **`0.99`** | Below chanting | **`+0.96`** (sole positive pull) |

*Evidence Tier*: `[Measured · deterministic output of codes/toys/toy09_grpo_chanting.py --break wer_only]`. Three universal barriers shut down Thinker "endless chanting": (1) use Dr. GRPO or DAPO with a soft length-overflow penalty on the **optimizer side**; (2) add N-gram repetition penalties and information-density checks on the **reward side** without paying per word; (3) pair mild KL anchoring with the six-axis auto-trip monitor below.

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab05_grpo_diffro_alignment.html?embed=1&amp;lang=en" data-sim-title="Lab 5 Interactive Micro-Simulator: GRPO/GSPO, DiffRO, and WER Prosody Alignment Lab">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Micro-Simulator: Lab 5 GRPO/GSPO, DiffRO, and WER Prosody Alignment Lab
      <span class="sim-embed-sub">Paired with §25.3–§25.5: trigger Counterexample B to audition 142 Hz monotone chanting, trigger Counterexample A for GRPO zero-variance collapse, and test GSPO smoothing in Tab 3</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Expand Interactive Micro-Simulator</button>
      <a class="btn-link" href="../assets/readme/lab/lab05_grpo_diffro_alignment.html?lang=en" target="_blank" rel="noopener">Open Fullscreen</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

> **Lab 5 Verified Interactive Walkthrough**: (1) In the top counterexample bar, click **`Counterexample B: WER Reward Hacking Monotone (Opens Tab 1 · Audible)`**, audition **`Current Policy Audio (tracks w_pro / CE-B)`** versus **`Natural Expressive Reference`**, then drag **`Prosody Guardrail Weight w_pro`** to watch simulated naturalness and WER scissor apart. (2) Click **`Counterexample A: Identical Rewards GRPO Zero-Variance Collapse (Opens Tab 2)`** to verify all group advantages collapse to zero when reward spread vanishes. (3) Switch to **`TAB 3 · GSPO vs GRPO MoE Routing`**, toggle between **`Token-level GRPO (ε=0.2)`** and **`Sequence-level GSPO (ε=4e-4)`**, and drag **`Simulated routing jump probability p_flip`** to watch sequence geometric averaging slash ratio dispersion by over `30×`.

Optimizers, drift controls, and reward guardrails are now in place. Yet the moment a team launches a `7B` to `30B` omni-modal model on a single `1×A800 (80 GiB)` or multi-node cluster, the first concrete wall is rarely an equation—it is VRAM OOM and `70%+` rollout bubbles.

---

<a name="sec-25-6"></a>

## 25.6 Async Rollout Engines, Single-GPU A800 VRAM Accounting, and the Six-Axis Auto-Trip Panel

<a name="sec-25-6-1"></a>

### 25.6.1 Audio Async Rollout: Eliminating Straggler Bubbles and Sharing Audio Prefill KV

Profiling any production online RL loop reveals one stark number: **over `70%` of wall-clock time sits inside rollout generation ("listening + decoding long reasoning")**. Audio Thinkers face two compounding slowdowns. First, sampling $G = 8$ answers for one `30 s` clip naively runs the audio encoder (AuT or Whisper) and prefill stage `8` separate times, burning `87.5%` redundant compute. Second, reasoning lengths inside one group vary wildly—some finish in `180` tokens while one straggler runs to `2,048`—leaving `7` completed lanes idling in GPU bubbles under synchronous batching.

Production audio RL stacks (`verl-omni` and `ms-swift` paired with `vLLM/SGLang`) raise rollout throughput `3×–5×` with three systems upgrades:

1. **Shared Audio Prefill KV via Content Hashing (Saves `87.5%` Encoder Compute)**: Enable audio-hash Prefix Caching so each clip runs encoding and prefill exactly `1` time into read-only KV pages, then fan out all $G = 8$ decode branches from that shared physical prefix;
2. **Colocated Sleep Mode (Single-GPU/Small Node) vs Disaggregated Async (Multi-Node)**: On `1` to `8` GPUs, co-locate rollout and training—once decoding ends, invoke `sleep_level=1` to offload rollout KV caches, run the backward pass, and hot-sync weights. Across multi-node clusters, place rollout and training on separate nodes and broadcast LoRA weight deltas (tens of `MiB`, sub-millisecond over NCCL) under strict **One-Step Off-Policy** pipelining;
3. **Physically Disable Talker During Thinker RL (`ENABLE_AUDIO_OUTPUT=0`)**: Turning off the Talker audio head saves `~10 GiB` of generation-head memory and eliminates a notorious DeepSpeed ZeRO-3 multi-GPU hang where conditional Talker skips deadlock cross-rank NCCL AllGather collectives (see Figure 25-9 and `Vol.8 HB-03`).

![Figure 25-9: Multi-GPU online audio RL async rollout architecture and ZeRO-2 vs ZeRO-3 audio-head deadlock prevention topology](../figures_en/svg/svg_arch_hb03_msswift_verlomni_zero_topology.svg)

*Figure 25-9 maps the `ms-swift` and `verl-omni` sample-judge-update closed loop alongside the physical collective-communication path where unguarded conditional Talker heads trigger ZeRO-3 AllGather deadlocks.*

<a name="sec-25-6-2"></a>

### 25.6.2 Single-GPU `1×A800 (80 GiB, sm_80)` Exact Four-Part VRAM Ledger and `r03` Verification

Many teams assume online RL on a `7B–8B` omni-modal model—especially with counterfactual MGRD masking—needs `4` or `8` `80 GiB` GPUs just to start. Combine three memory levers—**LoRA base sharing with adapter-toggle Reference**, **Chunked Log-Softmax**, and **`ENABLE_AUDIO_OUTPUT=0`**—and a single `1×A800 (80 GiB, sm_80, BF16 / CUDA 12.4)` runs smoothly with over `35 GiB` of headroom!

Consider a concrete single-GPU configuration: `Qwen2.5-Omni-7B Thinker` (`~8.2B` parameters including audio encoder), group size `G = 4`, sequence length `L = 2,048`, all-7-linear LoRA `r = 32` (`~80.74M` trainable parameters), gradient checkpointing enabled, and `ENABLE_AUDIO_OUTPUT=0`. Peak VRAM decomposes cleanly into four core buckets plus counterfactual forward and allocator headroom:

$$
M_{\mathrm{RL}}^{\mathrm{1\times A800}}
= M_{\mathrm{base+lora}} + \mathrm{VRAM}_{\mathrm{KV}} + M_{\mathrm{act}}^{\mathrm{ckpt}} + M_{\mathrm{logits}} + M_{\mathrm{cf}} + M_{\mathrm{alloc}},
\qquad
M_{\mathrm{logits}}^{(1)} = \frac{G \cdot L \cdot V \cdot 4}{2^{30}}\ (\mathrm{GiB})
\tag{25-18}
$$

Here, $M_{\mathrm{base+lora}}$ denotes frozen base weights plus LoRA optimizer states, $\mathrm{VRAM}_{\mathrm{KV}}$ is rollout KV cache for $G$ trajectories, $M_{\mathrm{act}}^{\mathrm{ckpt}}$ is checkpointed activation memory, $M_{\mathrm{logits}}^{(1)}$ represents one FP32 vocabulary logits tensor ($V = 152{,}064$), $M_{\mathrm{cf}}$ is no-grad counterfactual masking forward memory, and $M_{\mathrm{alloc}}$ covers CUDA context and allocator fragmentation. Itemized binary `GiB` accounting verifies every line:

| VRAM Bucket (Single `1×A800 · 80 GiB · sm_80 BF16`) | Exact Formula and Memory-Saving Lever (Binary `GiB`) | Measured VRAM (`GiB`) |
|---|---|---:|
| **1. Actor + Ref Weights & LoRA Optimizer** | Frozen BF16 base `8.2B × 2 B / 2³⁰ = 15.3 GiB` + LoRA `80.74M × 16 B / 2³⁰ = 1.2 GiB`; **toggling LoRA off serves as Ref, saving an entire `15.3 GiB` copy** | **`16.50 GiB`** |
| **2. Rollout Batch KV Cache (`G = 4, L = 2048`)** | `28` layers × `4` KV heads × `128` dim × `2 (K/V)` × `2 B = 56 KiB/tok`; `4 × 2048 × 56 KiB / 2²⁰` | **`0.44 GiB`** |
| **3. Checkpointed Policy-Grad Activations** | Megatron bound Eq. `(25-19)` yields `2.46 GiB`; counting wide SwiGLU gates ($d_{\mathrm{ff}} = 5.29 d$) peaks near `4.4 GiB` | **`2.46–4.40 GiB`** |
| **4. Actor / Ref / Grad FP32 Logits Peak** | Single tensor `4 × 2048 × 152064 × 4 B / 2³⁰ = 4.64 GiB`; unchunked forward/backward holds `2–3` copies (**Chunked Log-Softmax** cuts this to **`< 2.5 GiB`**) | **`9.30–13.90 GiB`** |
| **5. MGRD Counterfactual Forward + Allocator** | Reusing the same base under `torch.no_grad()` takes `~2.0 GiB` + PyTorch allocator/comm reserve `4.0–6.0 GiB` | **`6.00–8.00 GiB`** |
| **Single-GPU Total Peak VRAM** | **Measured band `34.7–43.2 GiB` (conservative production budget `46.5 GiB` / `80.0 GiB`, safely inside envelope)** | **`34.7–43.2 GiB`** |

Run the single-GPU recipe [`r03_qwen_omni_grpo_mgrd_a800.py`](../codes/recipes/r03_qwen_omni_grpo_mgrd_a800.py) directly to cross-check hardware policy, memory budgeting, and all three RL gates:

```bash
.venv/bin/python codes/recipes/r03_qwen_omni_grpo_mgrd_a800.py --mode dry-run
```

Live dry-run receipt (`[Measured · CPU dry-run of codes/recipes/r03_qwen_omni_grpo_mgrd_a800.py --mode dry-run]`):

- **Hardware and Precision Routing**: Locks `1x NVIDIA A800-SXM4-80GB (Ampere, sm_80)`, `dtype = bf16`, and `cuda_tag = cu124` (forcing native FP8 or `cu130` exits fail-closed); selects `single_a800_lora_ref_adapter_toggle` with conservative budget **`46.5 GiB`** (`fits_a800_80gb = true`, leaving `~3.3 GiB` margin above the `34.7–43.2 GiB` measured ceiling);
- **DAPO Dynamic Filtering**: Out of `3` input groups, all-pass group `0` and all-fail group `1` are discarded for zero variance, passing only mixed verifiable group `2` to optimization;
- **MGRD Counterfactual Gate ($\theta_g = 0.65$)**: Trajectory `0` scores `1.00` on intact audio and `0.95` on masked audio (grounding gap `0.05 < 0.65`), triggering immediate interception (`shortcut_blocked = true`), while true acoustic trajectories `2, 4, 5` pass at `0.90`;
- **GSPO Sequence Objective (`[3e-4, 4e-4]`)**: Measures `seq_ratio_min = 0.999950` and `seq_ratio_max = 1.001201`, clips the out-of-band outlier (`num_clipped_trajectories = 1`), and keeps `kl_k3 = 1.3e-7` and `gspo_loss = 0.000114` finite and stable.

When scaling from single-GPU LoRA to multi-node full-parameter RLVR (such as `1×8` or `2×8 A800`), static BF16 memory obeys the `16 B/param` rule (`2 B` weights + `2 B` grads + `12 B` FP32 master/Adam states; Megatron-LM checkpointed activation formula `arXiv:2205.05198`). Across data-parallel degree $P_{\mathrm{DP}}$ and expert-parallel degree $P_{\mathrm{EP}}$, per-GPU memory scales as:

$$
M_{\mathrm{static}}(z) = \frac{1}{2^{30}}
\begin{cases}
16 N_{\mathrm{loc}}, & z = 0 \\
\left(4 + \frac{12}{P_{\mathrm{DP}}}\right) N_{\mathrm{loc}}, & z = 1 \\
\left(2 + \frac{14}{P_{\mathrm{DP}}}\right) N_{\mathrm{loc}}, & z = 2 \\
\frac{16}{P_{\mathrm{DP}}} N_{\mathrm{loc}}, & z = 3
\end{cases}
\ (\mathrm{GiB}),
\qquad
M_{\mathrm{act}}^{\mathrm{ckpt}} \approx \frac{B\, S\, d_{\mathrm{model}}\,(2 L_{\mathrm{lyr}} + 34)}{2^{30}}\ (\mathrm{GiB})
\tag{25-19}
$$

Here, $z \in \{0, 1, 2, 3\}$ denotes ZeRO sharding stage, $N_{\mathrm{loc}} = N(1 - f_{\mathrm{exp}} + f_{\mathrm{exp}}/P_{\mathrm{EP}})$ is local parameters per rank ($f_{\mathrm{exp}}$ is MoE expert share), and $B, S, d_{\mathrm{model}}, L_{\mathrm{lyr}}$ are micro-batch size, sequence length, hidden dimension, and layer count. **Multi-GPU Rule of Thumb**: Optimizer states consume `75%` of static memory. When training only the Thinker with `ENABLE_AUDIO_OUTPUT=0`, **FSDP / ZeRO-3** runs safely; whenever jointly fine-tuning a conditional Talker head, prefer **ZeRO-2** (full weights on each rank) to bypass conditional AllGather deadlocks.

<a name="sec-25-6-3"></a>

### 25.6.3 Six-Axis Online RL Auto-Trip Panel and Falsifiable Failure Ledger

Online RL rarely crashes loudly at 3 a.m.; instead, scalar rewards keep climbing while the underlying policy quietly rots. Wire every production audio RL loop into a **six-axis canary auto-trip panel**—if any axis breaches redline for `20` straight steps, automatically halve the learning rate or roll back to the last healthy checkpoint:

| Canary Telemetry Axis | Healthy Operating Band | Typical Failure Signature | Primary Suspect and Immediate Mitigation |
|---|---|---|---|
| **1. Policy Entropy $H(\pi_\theta)$** | Gentle smooth decline | Drops below `30%` of start in `50` steps | Symmetric clip starves exploration → switch to DAPO Clip-Higher (`0.28`) or CISPO |
| **2. Wrong / Right Length Ratio** | Wrong `<= 1.3×` right | Wrong length exceeds `2×` right length | GRPO `1/L` dilutes error penalty → switch to Dr. GRPO + soft overflow penalty |
| **3. Clip Fraction** | Steady `2%–15%` | Sustained `> 20%` or single-step spike | LR too high, GSPO set to `0.20`, or async lag → tighten step size & `1`-step sync |
| **4. Silent-Audio Blind Score** | Near random chance | Climbs in lockstep with intact-audio score | Pure-text shortcut (auditory blindness) → enable Chapter 26 MGRD dual gate |
| **5. KL Divergence $D_{\mathrm{KL}}$** | Mild rise `< 0.15` | Exponential blow-up or sudden negative dip | Missing `.detach()` on `k3` inside advantage → audit Pattern B1/B2 immediately |
| **6. Repeat N-Gram Rate** | `< 3%` | Reasoning or speech loops into chanting | Single-metric reward hacking → add repeat penalty, multi-axis judge & mild KL |

**Six Falsifiable Failure Boundaries for Chapter 25**: (1) Relying on `k3` scalar unbiasedness while ignoring its autodiff path yields a `2.02×` forward/reverse gradient gap at $\pi_\theta = [0.9, 0.1]$, and omitting `.detach()` inside advantage subtraction inverts gradient sign. (2) At $p = 0.95, G = 8$, standard GRPO wastes `66.3%` of groups in zero-variance ties and `4×` longer errors dilute per-token penalties `4×`; upgrade to DAPO or Dr. GRPO. (3) In multi-task runs with mismatched reward ranges, removing $1/\sigma_R$ in Dr. GRPO lets large-scale tasks swamp small-scale ones unless normalized externally. (4) Using `0.20` instead of `4e-4` in GSPO on `L = 100` tokens opens sequence drift to $8.3 \times 10^7$, nullifying the trust region. (5) Skipping `rollout_logprob` checks on $w_{\mathrm{stale}}$ (staleness/drift ratio) lets quantization and multi-step async lag compound bias across long chains. (6) Forcing native FP8 on `sm_80` A800 or running ZeRO-3 over conditional Talker branches triggers software slowdowns or cross-rank AllGather deadlocks.

<a id="omni-mini-8b"></a>

> **Hands-On Verification and Exercise Workbook Link (`E25-01`–`E25-06`)**
>
> Run these three offline, zero-GPU commands from the repository root to reproduce every numerical benchmark and audible counterexample in this chapter:
>
> ```bash
> # 1. Run G35: verify KL k3 autodiff direction reversal, SAPO analytic points, and six-optimizer gradients
> .venv/bin/python codes/kernels/g35_six_rlvr_kl_k3.py
>
> # 2. Run Toy 09: audition WER-only chanting vs prosody+KL advantage flip (shared -18 dBFS gain)
> .venv/bin/python codes/toys/toy09_grpo_chanting.py --verify && .venv/bin/python codes/toys/toy09_grpo_chanting.py --break wer_only
>
> # 3. Run R03 dry-run: audit 1x A800 sm_80 BF16 VRAM plan, DAPO drop, MGRD block, and GSPO 4e-4 clip
> .venv/bin/python codes/recipes/r03_qwen_omni_grpo_mgrd_a800.py --mode dry-run
> ```
>
> Full worked solutions, derivations, and non-circular unit-test assertions live in `Vol.7` standalone workbook `ex25`.

<div id="q-e25-01"></div>

1. **`E25-01` (Policy-Gradient Baseline and Zero-Variance Tie Accounting)**: For pass rates $p \in \{0.50, 0.80, 0.95\}$ and group sizes $G \in \{4, 8, 16\}$, compute $P_{\mathrm{collapse}}$ via Eq. `(25-10)`, and prove why subtracting any action-independent baseline $b(x)$ leaves the expected policy gradient strictly unchanged.

<div id="q-e25-02"></div>

2. **`E25-02` (`G35` KL $k_3$ Autodiff Reversal and `.detach()` Trap)**: Given binary policy $\pi_\theta = [0.9, 0.1]$ and reference $\pi_{\mathrm{ref}} = [0.5, 0.5]$, hand-compute both the direct `k3` autodiff gradient and the true reverse-KL gradient, verify their ratio, and explain via code why subtracting un-detached `k3` inside advantage reverses the gradient sign.

<div id="q-e25-03"></div>

3. **`E25-03` (GRPO, DAPO, and Dr. GRPO Length-Bias Hand Check)**: Given `4` exam papers of lengths `L = [2, 2, 2, 8]`, returns `R = [1, 1, 0, 0]`, and $C_{\max} = 8$, compute per-token and total error penalties for the short and long wrong answers under all three algorithms, then cross-check against [`g35_six_rlvr_kl_k3.py`](../codes/kernels/g35_six_rlvr_kl_k3.py).

<div id="q-e25-04"></div>

4. **`E25-04` (GSPO Geometric Cancellation and `4e-4` Narrow-Window Scaling)**: Show why adjacent log-shifts `+1.5` and `-1.5` cancel under geometric averaging but not arithmetic averaging; then on an `L = 250`-token audio reasoning chain, compare sequence ratio ceilings under $\varepsilon_{\mathrm{GSPO}} = 4 \times 10^{-4}$ vs a misconfigured `0.20`.

<div id="q-e25-05"></div>

5. **`E25-05` (CISPO and SAPO Continuous Gating Check)**: At pivot ratio $\rho = 1 + \ln 7$ with positive advantage $\hat{A} = +1$ and $\tau_{\mathrm{sapo}}^+ = 1.0$, compute the gradient multiplier returned by GRPO, DAPO, CISPO, and SAPO, and explain why SAPO sets $\tau_{\mathrm{sapo}}^- > \tau_{\mathrm{sapo}}^+$.

<div id="q-e25-06"></div>

6. **`E25-06` (Single-GPU `1×A800` VRAM Scaling and Three-Distribution Drift)**: Recompute Eq. `(25-18)` when doubling group size from `G = 4` to `G = 8` (`L = 2048`), compare peak VRAM with and without Chunked Log-Softmax against the `80 GiB` ceiling, and specify an alert threshold for engine staleness/drift ratio $w_{\mathrm{stale}}$.

> **Chapter Handoff → Chapter 26 (Audio Online RL, Part II)**: We now have a critic-free, sign-safe, routing-stable, and memory-verified online RLVR engine for single- and multi-GPU runs. Yet an engine alone cannot tell whether a model truly heard the audio—any gap in reward design lets models guess from text priors or spam tools. Next, [Chapter 26](26_audio-online-rl-domains.md) installs this engine across four Thinker battlefields, uniting a 42-paper taxonomy, counterfactual audio-masking gates (MGRD), and real-audio diagnostic probes to close reward-engineering loopholes.

---

## Further Reading and Primary References

1. **Six Critic-Free RLVR Optimizers**: Shao, Z. et al. (2024), *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models (GRPO)* (`arXiv:2402.03300`); Yu, Q. et al. (2025), *DAPO: An Open-Source LLM Reinforcement Learning System at Scale* (`arXiv:2503.14476`); Liu, Z. et al. (2025), *Understanding R1-Zero-Like Training: A Critical Perspective (Dr. GRPO)* (`arXiv:2503.20783`); MiniMax (2025), *MiniMax-M1 / CISPO* (`arXiv:2506.13585`); Zheng, C. et al. (2025), *Group Sequence Policy Optimization (GSPO)* (`arXiv:2507.18071`); Gao, C. et al. (2025), *Soft Adaptive Policy Optimization (SAPO)* (`arXiv:2511.20347`).
2. **Multimodal Backbones, Memory Baselines, and Audio Reward Hacking**: Korthikanti, V. et al. (2022), *Reducing Activation Recomputation in Large Transformer Models* (`arXiv:2205.05198`); Qwen Team (2025), *Qwen2.5-Omni Technical Report* (`arXiv:2503.20215`) & *Qwen3-Omni Technical Report* (`arXiv:2509.17765`); *WaveRL: Reinforcement Learning for Expressive Speech Distillation in Large Audio Language Models* (`arXiv:2612.18324`).
3. **Cross-Chapter Preview (Audio RLVR and Full-Duplex Alignment)**: Rouditchenko, A. et al. (2025), *Omni-R1* (`arXiv:2505.09439`); Tian, F. et al. (2025), *Step-Audio-R1 & MGRD* (`arXiv:2511.15848`); Li, Y. et al. (2026), *DuplexPO* (`arXiv:2607.07148`).
