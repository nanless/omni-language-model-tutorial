# Chapter 13: Online Audio Reinforcement Learning, Flow-Matching Policy Optimization, and Full-Duplex Alignment

🌐 [简体中文](../chapters/13_audio-reinforcement-learning.md) ｜ **English**

> **Estimated Reading Time**: **35 minutes** for the first pass (read §13.1–§13.2 and §13.3.4 VRAM red lines; run `toy 09` and `Lab 5`); **60 minutes** for a deep dive (expand §13.3.1–§13.3.3 on full-duplex, acoustic grounding, and Rubric RLHF plus the reverse-SDE derivation).
>
> **Skip-to-Audio-Delta (for LLM Engineers)**: If you already train text RLVR with GRPO and DAPO, moving to audio exposes **four audio-specific traps**:
>
> - **Trap 1 (§13.2.1)**: Audio invites brutal single-metric reward hacking. Optimizing bare WER creates a robotic, syllable-pausing "airport-PA chant bot"—you need prosody guardrails, a gentle KL anchor, and protection against all-tie zero-variance groups.
> - **Trap 2 (§13.2.3–§13.2.4)**: Vocoders are slow and non-differentiable. Discrete speech tokens bypass them via **DiffRO** (Gumbel-ST straight into frozen perceptrons), while continuous flow-matching TTS uses **`FlowTTS-GRPO`** (small Gaussian step noise for tractable ratios) or **`DiffusionNFT`** (forward velocity pull-push without SDE blur).
> - **Trap 3 (§13.3.1–§13.3.3)**: Full-duplex alignment uses **DuplexPO** to gate gradients strictly onto barge-in windows, long reasoning uses **MGRD** to drop text shortcuts, and open dialogue needs **AudioRubrics / Rubric RM** to avoid stiff "answering-machine" replies.
> - **Trap 4 (§13.3.4)**: Sparse MoE audio RL needs **GSPO** to flatten expert-switching ratio spikes, and joint multi-GPU tuning with decoupled Talker heads **should avoid DeepSpeed ZeRO-3** (conditional skips trigger AllGather deadlocks)—default to **ZeRO-2**.

> **Opening Incident: WER Dropped from `18%` to `3%` Overnight—Then Everyone Put on Headphones**
>
> A team wired a Whisper ASR judge straight into their TTS foundation model and ran online reinforcement learning overnight. By morning, validation WER had dropped from `18%` to a gorgeous `3%`. Everyone reached for their headphones—and went dead silent. The model had mutated into a stiff, syllable-by-syllable **airport-PA chanting robot**: *"Pass... en... gers... board... ing... flight... to... Shang... hai..."*
>
> It inserted rigid `240 ms` pauses between syllables and ironed out every trace of linking and intonation. Whisper understood every word; humans lasted two seconds. That incident captures the soul of online audio RL: static logs have a ceiling, so we need live exploration driven by non-differentiable metrics (WER, speaker similarity, barge-in delay), yet **one missing guardrail lets the policy hack the metric or collapse outright**.

Picking up from [Chapter 12](12_multimodal-sft-and-preference.md), we build from first principles: zero-prerequisite policy gradients and integer GRPO (§13.1), collapse fixes, MoE GSPO, DiffRO, and flow-matching RL (§13.2), advanced full-duplex/grounding/Rubric alignment plus essential VRAM ledgers (§13.3), and selection matrices (§13.4). Pair your reading with **`omni_lab.py toy 09`** and **[Lab 5](../assets/readme/lab/lab05_grpo_diffro_alignment.html?lang=en)**.

### Chapter Quick Index

| Chapter Highlight | Core Equations | Figures / Interactive | Exercises & Micro-Toy |
|---|---|---|---|
| Policy-gradient intuition, master equation, clipping, and integer GRPO ([§13.1](#sec-13-1)) | Eqs. (13-1)–(13-3) | Fig. 123, Fig. 13-ARCH-1, Fig. 13-SVG-1 | `E13-01` |
| Zero-variance collapse, chant-bot hacking, GSPO, DiffRO, and flow RL ([§13.2](#sec-13-2)) | Eqs. (13-4)–(13-11b) | Fig. 56, Fig. 151, Fig. 57, Fig. 158, Lab 5 | `omni_lab.py toy 09`, `E13-01`–`E13-04` |
| `[★★]` DuplexPO, MGRD, Rubric RLHF & `[★]` ZeRO VRAM red lines ([§13.3](#sec-13-3)) | Eqs. (13-12)–(13-15) | Fig. 58, Fig. 124, Fig. 13-SVG-2 | `E13-05`–`E13-08` |

---

<a name="sec-13-1"></a>

## 13.1 Unified Online RL Master Equation, Sequential Decision-Making, and Integer GRPO

> **15-Second Warm-Up: Policy Gradients in Three Numbers**
>
> Never studied RL? Remember one rule: **"push winning actions up, push losing actions down."** Suppose an assistant chooses between two replies (clean answer vs. skipped-word answer) at equal probability `[0.5, 0.5]`, and a black-box judge awards `+1` and `-1`. Sampling the clean reply multiplies log-probability derivative `1 - 0.5 = +0.5` by reward `+1`, giving push **`+0.5`** and nudging its probability above `50%`. Sampling the bad reply flips the push to **`-0.5`**, suppressing it. **Even when the judge is a non-differentiable WER counter, multiplying scalar return by $\nabla_\theta \ln \pi_\theta$ supplies an exact learning direction.**

<a name="sec-13-1-1"></a>

### 13.1.1 Unified Online Audio RL Master Equation and Two-Dimensional Taxonomy

Do not memorize DPO, GRPO, GSPO, DAPO, Dr. GRPO, SAPO, CISPO, DiffRO, `FlowTTS-GRPO`, `DiffusionNFT`, DuplexPO, and MGRD as twelve separate worlds. They all turn **six knobs** on one master equation:

> **Chapter Skeleton**: `Parameter Update = Avg over Rollouts [ Trust-Region Gate × Relative Advantage (+ push / − suppress) × Masked Log-Prob Gradient ] − KL Anchor Pull`

$$
\nabla_\theta \mathcal{J}_{\mathrm{master}}(\theta)
= \mathbb{E}_{x,\, y \sim \pi_{\mathrm{samp}}}\!\left[
\sum_{t \in \mathcal{M}(y)}
\underbrace{w_{j,t}(\theta)}_{\mathrm{Knob\ 3:\ Ratio/Gate}}
\cdot
\underbrace{A_j(x, y)}_{\mathrm{Knob\ 2:\ Credit/Reward}}
\cdot
\underbrace{\nabla_\theta \ln \pi_\theta\!\left(y_{j,t} \mid x, y_{j,<t}\right)}_{\mathrm{Knob\ 4/6:\ Mask\ \&\ Diff\ Path}}
\right]
- \underbrace{\beta_{\mathrm{KL}}\, \nabla_\theta D_{\mathrm{KL}}\!\left(\pi_\theta \,\|\, \pi_{\mathrm{ref}}\right)}_{\mathrm{Knob\ 5:\ KL\ Anchor}}
$$

Here $\mathcal{J}_{\mathrm{master}}(\theta)$ is the policy objective over prompt $x$ and trajectory $y$ (token $y_{j,t}$ with prefix $y_{j,<t}$) drawn from sampling policy $\pi_{\mathrm{samp}}$, while $\pi_\theta$ and $\pi_{\mathrm{ref}}$ are the trainable and frozen reference policies.

Each knob controls one design axis:

- **Rollout source $\pi_{\mathrm{samp}}$**: static offline logs (DPO/SimPO/KTO) vs. online group exploration (GRPO family).
- **Credit signal $A_j(x, y)$**: group-relative GRPO, denominator-free Dr. GRPO, grounded MGRD, or Rubric judges.
- **Trust-region gate $w_{j,t}(\theta)$**: token clipping (GRPO/DAPO), sequence geometric mean (GSPO), soft gate (SAPO), or stop-grad (CISPO).
- **Active mask $\mathcal{M}(y)$**: barge-in critical windows (DuplexPO) or dropping all-tie groups (DAPO).
- **KL anchor $\beta_{\mathrm{KL}} D_{\mathrm{KL}}$**: guards against policy drift and robotic cadence.
- **Gradient path $\nabla_\theta \ln \pi_\theta$**: black-box score function, Gumbel-ST DiffRO, or continuous velocity fields.

Note that masked discrete diffusion audio models like `DIFFA-2` lack exact per-token likelihoods and use variational VRPO ([Chapter 17 §17.3](17_continuous-and-diffusion-audio-lm.md#sec-17-3)).

![Figure 123: Two-dimensional mechanism taxonomy of audio reinforcement learning and preference optimization across sampling regime and gradient granularity](../figures_en/fig123_concept_audio_rl_taxonomy.png)

In Figure 123, the horizontal axis separates rollout source (offline static left, online exploration right), while the vertical axis ascends from black-box advantages to fine-grained masks, straight-through tokens, and continuous flows. Offline DPO/SimPO/KTO and online GRPO/GSPO anchor the lower half; above them sit audio-native breakthroughs—DiffRO skipping the vocoder on the left, and `FlowTTS-GRPO`, `DiffusionNFT`, `DuplexPO`, and `MGRD / AudioRubrics` on the right.

![Figure 13-ARCH-1: Online audio reinforcement learning architecture overview across four routes (verl-omni GRPO-GSPO / DiffRO / FlowTTS-GRPO / DuplexPO-MGRD)](../figures_en/svg/svg_arch_ch13_audio_rl_verl_diffro_duplexpo.svg)

**Figure 13-ARCH-1 (1-2-1 Architecture Breakdown)**:

- **Global view**: The top row maps `verl-omni`'s critic-free online GRPO/GSPO loop—parallel rollouts, multi-axis verifiable judges, and policy updates; the bottom row lines up the three audio-native tracks for discrete codecs, continuous flows, and full-duplex grounding.
- **Core online loop**: Each prompt generates $G$ audio rollouts, drops all-tie $\sigma_R = 0$ groups via DAPO, scores survivors with a composite judge (ASR WER + prosody/emotion + `SIM-o` + dynamic Rubric), and updates weights via group-normalized advantages or GSPO sequence ratios anchored to $\pi_{\mathrm{ref}}$.
- **Three audio-native specializations**: Discrete-codec TTS routes through **DiffRO** (Gumbel-ST into a frozen MTR perceptron); continuous flow-matching TTS uses **`FlowTTS-GRPO`** (noisy steps for tractable ratios) or **`DiffusionNFT`** (forward velocity pull-push preserving fricatives); full-duplex and long reasoning pair **`DuplexPO`** (critical-window FCDR gating) with **`MGRD`** (counterfactual audio masking against text shortcuts).
- **Engineering red line**: Bare-WER rewards inevitably induce a `142 Hz` robotic chant; joint Talker tuning requires ZeRO-2, and sparse MoE backbones require GSPO plus SAPO/CISPO.

<a name="sec-13-1-2"></a>

### 13.1.2 Minimal Sequential MDP, Importance Ratios, and PPO Clipping (Eqs. `13-1`, `13-2`)

Cast autoregressive speech generation as a finite-horizon Markov decision process (MDP). For prompt $x$, step-$t$ state is the prefix $s_t = (x, a_{1:t-1})$, action $a_t$ is the sampled token, policy $\pi_\theta(a_t \mid s_t)$ is the Softmax output distribution, and an external verifier scores the completed utterance with scalar return $R(x, a_{1:T})$. The log-derivative identity gives the standard REINFORCE policy gradient:

$$
\pi_\theta(a_{1:T}\mid x) = \prod_{t=1}^{T} \pi_\theta(a_t \mid s_t),
\qquad
\nabla_\theta \mathbb{E}_{y\sim\pi_\theta}\!\left[R(x,y)\right]
= \mathbb{E}_{y\sim\pi_\theta}\!\left[R(x,y)\sum_{t=1}^{T}\nabla_\theta \ln \pi_\theta(a_t \mid s_t)\right]
\tag{13-1}
$$

Here $\pi_\theta(a_{1:T}\mid x)$ is the joint probability of $T$-step trajectory $y = a_{1:T}$, $a_t$ and $s_t$ are step-$t$ action and prefix state, and $R(x, y)$ is the utterance-level return.

Audio rollouts are expensive, so we reuse trajectories drawn from snapshot $\pi_{\mathrm{old}}$ across multiple optimizer steps. Two mechanisms make reuse safe: **importance ratio $\rho_t = \pi_\theta / \pi_{\mathrm{old}}$** corrects for distribution shift, and **PPO pessimistic clipping** caps updates inside $[1 - \varepsilon_{\mathrm{clip}}, 1 + \varepsilon_{\mathrm{clip}}]$ (typically $\varepsilon_{\mathrm{clip}} = 0.20$) so rare high-reward tokens cannot blow up weights:

$$
\mathbb{E}_{y\sim\pi_\theta}[f(y)]
= \mathbb{E}_{y\sim\pi_{\mathrm{old}}}\!\left[\frac{\pi_\theta(y\mid x)}{\pi_{\mathrm{old}}(y\mid x)}\,f(y)\right],
\qquad
\rho_t(\theta) = \frac{\pi_\theta(a_t\mid s_t)}{\pi_{\mathrm{old}}(a_t\mid s_t)},
\qquad
L^{\mathrm{clip}}_t(\theta) = \min\!\Bigl(\rho_t\hat{A},\;\operatorname{clip}(\rho_t,\,1-\varepsilon_{\mathrm{clip}},\,1+\varepsilon_{\mathrm{clip}})\hat{A}\Bigr)
\tag{13-2}
$$

Here $\hat{A}$ is the trajectory advantage (positive boosts, negative suppresses). Check two edge cases in 15 seconds: first, if a rare token jumps from `0.02` to `0.30` ($\rho_t = \mathbf{15\times}$), positive advantage clips safely at $\min(15, 1.2) = \mathbf{1.2}$. Second, watch the **negative-advantage loophole**: when $\hat{A} < 0$ and MoE routing jitter spikes $\rho_t = 15\times$, $\min(15\hat{A}, 1.2\hat{A})$ picks the **unclipped $15\hat{A}$ branch**, amplifying a single negative step 15×! Worse, over 200 speech tokens, even `5%` per-step drift compounds to $1.05^{200} \approx \mathbf{1.7 \times 10^4}$—setting the stage for GSPO's sequence geometric mean below.

<details data-pdf-mode="open-compact"><summary>Expand Proof: REINFORCE Log-Derivative Identity and Unbiased Baseline Variance Reduction (Eq. 13-1)</summary>

Because $R(x, y)$ does not depend explicitly on $\theta$, expanding the expectation yields $\nabla_\theta \sum_y \pi_\theta R = \sum_y \pi_\theta R \nabla_\theta \ln \pi_\theta$, giving Eq. `(13-1)`. For any action-independent baseline $b(x)$, $\sum_y b(x)\nabla_\theta \pi_\theta = b(x)\nabla_\theta 1 = 0$, so subtracting $b(x)$ stays strictly unbiased while slashing variance—turning rewards `100` and `101` around mean `100.5` into `-0.5` and `+0.5` cuts variance by over 40,000×.

</details>

<a name="sec-13-1-3"></a>

### 13.1.3 Integer GRPO Group-Relative Advantage and `ddof=0` (Eq. `13-3`)

Classic PPO maintains a full-size Critic network to estimate baseline $b(x)$, eating `40%–50%` of GPU memory. **Group Relative Policy Optimization (GRPO)** drops the Critic altogether. For each prompt, it samples $G$ replies, uses the **group mean $\mu_R$** as the baseline, and divides by the group's population standard deviation $\sigma_R$ (`ddof=0`, since these $G$ rollouts form the entire finite update group):

$$
\mu_R = \frac{1}{G}\sum_{j=1}^{G} r_j,
\qquad
\sigma_R = \sqrt{\frac{1}{G}\sum_{j=1}^{G}(r_j - \mu_R)^2},
\qquad
\hat{A}_j = \frac{r_j - \mu_R}{\sigma_R + \delta_r}
\tag{13-3}
$$

Here $r_j$ is the composite return of rollout $j$ and $\delta_r \approx 10^{-8}$ prevents division by zero.

> **Quick Integer Math (GRPO Push/Pull vs. All-Tie Collapse)**:
>
> - **Informative group**: Sample 4 replies to one prompt with scores **`[10, 8, 6, 0]`**. The mean is $\mu_R = (10 + 8 + 6 + 0)/4 = \mathbf{6}$.
>   - Subtracting `6` exposes the exact push/pull: **`[+4, +2, 0, -6]`**. Rollouts 1 and 2 get positive push, rollout 3 sits neutral, and rollout 4 gets pushed down hard (dividing by $\sqrt{(16+4+0+36)/4} = \sqrt{14} \approx 3.74$ normalizes scale while keeping the sum at `0`).
> - **All-tie zero-variance collapse**: Make the prompt too easy or too hard, and scores collapse to **`[10, 10, 10, 10]`** (or all `0`). Mean is `10`, every deviation is **`[0, 0, 0, 0]`**, and the entire surrogate gradient drops dead.

![Figure 13-SVG-1: Three online audio RL mechanisms—GRPO group advantage, 1±ε ratio clipping, and DiffRO straight-through bypass plus continuous flow routes](../figures_en/svg/svg_ch13_grpo_diffro.svg)

In Figure 13-SVG-1(a), GRPO samples $G=4$ rollouts and computes `ddof=0` group advantages without a Critic (the diagram uses `[0, 1]`-normalized rewards `[1.0, 0.8, 0.6, 0.0]` with $\mu=0.60, \sigma=0.374$, yielding identical standardized advantages $\hat{A}_j$ to `[10, 8, 6, 0]`). Panel `(b)` maps the `1 ± ε` clipping band—capping positive spikes at the top-right while leaving negative spikes unclipped there—and panel `(c)` traces DiffRO's Gumbel-ST bypass down into `FlowTTS-GRPO` and `DiffusionNFT`.

---

<a name="sec-13-2"></a>

## 13.2 Online Verifiable RL, Audio-Native Flow-Matching RL, and Differentiable DiffRO

<a name="sec-13-2-1"></a>

### 13.2.1 GRPO Objective, Zero-Variance Idle Compute, and Curing the "Chant Bot" (Eqs. `13-4`–`13-7`)

In audio reinforcement learning with verifiable rewards (RLVR, Shao et al., `arXiv:2402.03300`), each rollout's return blends **task accuracy** (such as ASR $1 - \mathrm{WER}$ or event temporal IoU $\mathrm{tIoU}$), **format compliance**, and **anti-hacking penalties**:

$$
\begin{aligned}
R(x, y_j) &= \lambda_{\mathrm{acc}}\, R_{\mathrm{acc}}(x, y_j) + \lambda_{\mathrm{fmt}}\, R_{\mathrm{fmt}}(y_j) - \lambda_{\mathrm{pen}}\, R_{\mathrm{pen}}(y_j), \\
R_{\mathrm{ASR}} &= \max\!\left(0,\, 1 - \mathrm{WER}(y_j, y^*)\right), \qquad
\mathrm{tIoU}\!\left([t_s, t_e], [t_s^*, t_e^*]\right) = \frac{\max\!\left(0,\, \min(t_e, t_e^*) - \max(t_s, t_s^*)\right)}{\max(t_e, t_e^*) - \min(t_s, t_s^*)}
\end{aligned}
\tag{13-4}
$$

Here $\lambda_{\mathrm{acc}}, \lambda_{\mathrm{fmt}}, \lambda_{\mathrm{pen}} \ge 0$ weight accuracy, format, and penalty terms; $y^*$ is the reference target; and $[t_s, t_e], [t_s^*, t_e^*]$ are predicted and ground-truth event spans.

Combine Eq. `(13-3)`'s advantage $\hat{A}_j$, per-token clipped ratios, and the strictly non-negative **Schulman $k_3$ KL estimator** ($x - \ln x - 1 \ge 0$, zero only at $x = \pi_{\mathrm{ref}}/\pi_\theta = 1$) to write the full GRPO objective:

$$
\begin{aligned}
\widehat{D}_{\mathrm{KL}}^{(k_3)}\!\left(\pi_\theta \,\|\, \pi_{\mathrm{ref}}\right)_{j,t}
&= \frac{\pi_{\mathrm{ref}}(y_{j,t}\mid x, y_{j,<t})}{\pi_\theta(y_{j,t}\mid x, y_{j,<t})}
 - \ln\frac{\pi_{\mathrm{ref}}(y_{j,t}\mid x, y_{j,<t})}{\pi_\theta(y_{j,t}\mid x, y_{j,<t})} - 1 \ge 0, \\
\mathcal{J}_{\mathrm{GRPO}}(\theta)
&= \mathbb{E}_{x, \{y_j\}}\!\left[
\frac{1}{G}\sum_{j=1}^{G}\frac{1}{|y_j|}\sum_{t=1}^{|y_j|}
\left(
\min\!\Big(\rho_{j,t}(\theta)\hat{A}_j,\; \operatorname{clip}\!\left(\rho_{j,t}(\theta), 1-\varepsilon_{\mathrm{clip}}, 1+\varepsilon_{\mathrm{clip}}\right)\hat{A}_j\Big)
- \beta_{\mathrm{KL}}\, \widehat{D}_{\mathrm{KL}}^{(k_3)}
\right)
\right]
\end{aligned}
\tag{13-5}
$$

Here $\rho_{j,t} = \pi_\theta / \pi_{\mathrm{old}}$, $\lvert y_j \rvert$ is sequence length, $\varepsilon_{\mathrm{clip}} \approx 0.20$, and $\beta_{\mathrm{KL}} \ge 0$. In `E13-01` (`[1, 1, 0, 0]`), advantages equal `[+1, +1, -1, -1]`, only 2 tokens outside `[0.8, 1.2]` clip, and 10 update normally; switch to all-pass `[1, 1, 1, 1]` and the pure surrogate gradient collapses to zero.

**Quick mental math on zero-variance idle compute (Eq. `13-6`)**: On a binary prompt with pass rate $p$, sampling $G$ rollouts yields all-pass with probability $p^G$ and all-fail with $(1 - p)^G$. Their sum is the exact group-collapse idle rate:

$$
P_{\mathrm{collapse}}(p, G) = p^G + (1 - p)^G,
\qquad
U_{\mathrm{eff}}(p, G) = 1 - p^G - (1 - p)^G
\tag{13-6}
$$

Here $P_{\mathrm{collapse}}(p, G)$ is the probability of an all-tie group and $U_{\mathrm{eff}}(p, G)$ is the active learning fraction. At balanced difficulty $p = 0.5, G = 8$, collapse is only $2 \times 0.5^8 \approx \mathbf{0.8\%}$ (`>99%` active). At easy $p = 0.95$ (or hard $p = 0.05$) with $G = 8$, all-pass alone hits **$0.95^8 \approx \mathbf{66\%}$**—wasting **two-thirds of expensive audio rollouts**. Even near-ties (`[0.960, 0.959, 0.960, 0.960]`) divide tiny noise by tiny $\sigma_R$, firing full-magnitude noise gradients. Both traps motivate **DAPO** (drop all-tie groups) and **Dr. GRPO** (drop the $\sigma_R$ denominator).

**Curing the opening "airport-PA chant bot"**: [WaveRL (`arXiv:2612.18324`)](https://arxiv.org/html/2612.18324v1) also caught frozen-teacher likelihood rewards rising artificially when `0.5–3 s` of dead silence was padded onto unchanged words. In companion exercise `E13-02` and Lab 05's two-axis teaching response surface, prosody naturalness $R_{\mathrm{pro}}$ and $\mathrm{WER}$ map onto a `[1, 5]` simulated naturalness score $S$:

$$
S = \operatorname{clip}\!\left(2.65 + 1.85\,R_{\mathrm{pro}} + 0.50\,(0.20 - \mathrm{WER}),\,1,\,5\right) \tag{13-7}
$$

Here $R_{\mathrm{pro}}$ rises with clarity yet collapses quadratically under robotic drawl, so chasing lower proxy $\mathrm{WER}$ via drawl drags $1.85\,R_{\mathrm{pro}}$ and $S$ down (Eq. `(13-7)` is a teaching proxy, not human MOS). Prevent single-metric gaming with three safeguards: (1) **multi-axis reward guardrails** tying WER to prosody naturalness, speaking rate, and speaker similarity `SIM-o` (Chapter 5 §5.5); (2) **a gentle KL anchor** (never copy pure-math $\beta_{\mathrm{KL}} = 0$ onto open speech synthesis); and (3) **matched-group human blind listening** before celebrating proxy gains.

> **Hear It in 10 Seconds (`toy 09`)**: Run `.venv/bin/python scripts/omni_lab.py toy 09` (supports `--in your_voice.wav`) to compare a bare-WER chanting robot against prosody-and-KL guarded natural speech.

![Figure 56: GRPO zero-variance collapse U-wall and single-metric WER reward-hacking scissor divergence](../figures_en/fig56_ch11_grpo_zero_variance_collapse.png)

Figure 56(a)'s U-wall shows `66.3%` of groups losing surrogate gradients at $p=0.95, G=8$. On the right, bare WER pushes word error lower (`2.9%` vs. `4.4%`), yet exposes the scissor trap underneath: naturalness peaks at step 9 and falls steadily unless prosody and KL guardrails stay active.

**Comparative Audio Set 1: Robotic WER-Hacked Drawl vs. Natural Speech** (deterministic edits of `zh_female_clean.wav`, shared gain `1.06`, [`MANIFEST.json`](../codes/chapters/ch10/audio/MANIFEST.json); lower volume before playback):

| Audio Clip (`16 kHz` Mono, Shared Gain) | Duration | RMS / Peak (dBFS) | Listening Cues & Acoustic Measurements |
|---|---:|---|---|
| [ch10_wer_reward_hacking_robotic.wav](../codes/chapters/ch10/audio/ch10_wer_reward_hacking_robotic.wav) | `3.20 s` | `-17.4` / `-4.1` | `1.46×` slowed robotic chant: rigid `240 ms` cuts and `175 Hz` pitch flattening collapse $f_0$ std to **`16.9 Hz`** |
| [ch10_prosody_kl_guarded_natural.wav](../codes/chapters/ch10/audio/ch10_prosody_kl_guarded_natural.wav) | `2.20 s` | `-17.0` / `-1.4` | Natural fluent female reference (`60 ms` nominal pauses) preserving expressive $f_0$ std of **`54.7 Hz`** |

#### Case-05: Single-Step 4-WAV GRPO Group-Normalization Walkthrough (`[10, 6, 2, 6]`)

Score four real WAV rollouts (`o_1–o_4`) from one GRPO step under a bare-WER judge versus a composite judge (`WER + prosody + continuity + KL`). Simple integer arithmetic exposes how omitting one prosody term crowns the chanting robot:

| Rollout (`16 kHz` WAV) | Acoustic Profile | Bare-WER Score / $\hat{A}_{\mathrm{WER}}$ ($\mu=7, \sigma=3$) | Composite Score / $\hat{A}_{\mathrm{multi}}$ ($\mu=6, \sigma\approx 2.83$) |
|---|---|---:|---:|
| **`o_1`** [ch10_prosody_kl_guarded_natural.wav](../codes/chapters/ch10/audio/ch10_prosody_kl_guarded_natural.wav) (`2.20 s`) | Natural female voice with expressive pitch ($f_0$ std `54.7 Hz`) | `8` / `+0.33` (runner-up) | **`10`** / **`+1.41`** (sole strong boost) |
| **`o_2`** [ch10_wer_reward_hacking_robotic.wav](../codes/chapters/ch10/audio/ch10_wer_reward_hacking_robotic.wav) (`3.20 s`) | Rigid `240 ms` pauses, flat chanting ($f_0$ std `16.9 Hz`) | **`10`** / **`+1.00`** (crowned winner!) | **`6`** / **`0.00`** (pinned to zero advantage) |
| **`o_3`** [ch10_grpo_collapse_high_temp_jitter.wav](../codes/chapters/ch10/audio/ch10_grpo_collapse_high_temp_jitter.wav) (`2.56 s`) | High-temp `40 ms` pitch warble and two triple-stutters | `2` / `-1.67` (suppressed) | **`2`** / **`-1.41`** (full negative push) |
| **`o_4`** [ch10_gspo_aligned_smooth_speech.wav](../codes/chapters/ch10/audio/ch10_gspo_aligned_smooth_speech.wav) (`2.56 s`) | Smooth compliant speech control | `8` / `+0.33` | **`6`** / **`0.00`** (group baseline) |

**10-Second Verification**: Composite scores `[10, 6, 2, 6]` average to $\mu = (10 + 6 + 2 + 6)/4 = \mathbf{6}$ with `ddof=0` standard deviation $\sigma = \sqrt{(16 + 0 + 16 + 0)/4} = \sqrt{8} \approx \mathbf{2.83}$, giving normalized advantages $\hat{A} = [+4/2.83,\ 0,\ -4/2.83,\ 0] \approx [\mathbf{+1.41,\ 0,\ -1.41,\ 0}]$. Bare WER crowns the flat chanting rollout `o_2` at `+1.00`; switching to the composite judge pins `o_2` back to `0` and directs all positive gradient onto natural speech `o_1`.

<details data-pdf-mode="open-compact"><summary>Further Reading: Schulman k3 Variance Properties and 2025–2026 Audio RLVR Systems</summary>

1. **Schulman $k_3$ properties**: Writing $p = \pi_\theta, q = \pi_{\mathrm{ref}}, \rho_{\mathrm{ref}} = q/p$, $\mathbb{E}_p[\rho_{\mathrm{ref}}] = 1$ gives $\mathbb{E}_p[k_3] = D_{\mathrm{KL}}(p \| q)$. Around $\Delta_\rho = \rho_{\mathrm{ref}} - 1$, $k_3 = \frac{1}{2}\Delta_\rho^2 + O(\Delta_\rho^3)$ cancels first-order noise and lowers variance near the reference, though extreme shifts still carry heavy tails ([Appendix C §23.1](23_appendix-advanced-math.md#sec-23-1)).
2. **2025–2026 audio RLVR lineage**: Reasoning systems include **R1-AQA** (`2503.11197`, MMAU `64.5%`), **R1-Omni** (`2503.05379`), **SARI** (`2504.15900`), **EchoInk-R1** (`2505.04623`), **Audio-Thinker** (`2508.08039`), **Audio-DeepThinker** (`2604.18187`, MMAR `74.0%` / MMAU `78.5%`), and **AudioRubrics-7B** (`2608.02831`, MMAU `78.0%` / MMAR `65.8%`). Speech generation and translation systems include **F5R-TTS** (`2504.02407`), **Hibiki-Zero** (`2602.11072`), and label-free self-supervised **Audio-R1** (`2610.34609`, MMAR `70.3%`).

</details>

<a name="sec-13-2-2"></a>

### 13.2.2 Sequence-Level GSPO: Taming Sparse-MoE Expert-Switching Spikes (Eqs. `13-8`, `13-9`)

On sparse Mixture-of-Experts models (such as `Qwen3-Omni-30B-A3B`, routing 8 of 128 experts), token-level GRPO hits **expert-switching jitter**. A tiny router update flips boundary tokens from Expert A to Expert B, spiking single-step log-probs by $\pm 1.5$ and ratios by dozens-fold. **Group Sequence Policy Optimization (GSPO, Zheng et al., `arXiv:2507.18071`)** replaces per-token ratios with one length-normalized **sequence geometric mean $s_j(\theta)$** shared across the entire utterance:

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

Here $s_j(\theta)$ is the sequence geometric-mean ratio and $\varepsilon_{\mathrm{GSPO}} \approx 4 \times 10^{-4}$ scales as $O(1/L)$ (on a 500-token utterance, $\varepsilon = 0.20$ would permit a joint ratio of $1.2^{500}$). Unclipped, every token in trajectory $j$ shares the same sequence scalar in the policy gradient:

$$
\nabla_\theta \mathcal{J}_{\mathrm{GSPO}}^{(j)}(\theta)
= s_j(\theta)\, \hat{A}_j \cdot \frac{1}{|y_j|}\sum_{t=1}^{|y_j|} \nabla_\theta \ln\pi_\theta\!\left(y_{j,t}\mid x, y_{j,<t}\right)
\tag{13-9}
$$

where $\hat{A}_j$ is the group-relative advantage and $\lvert y_j \rvert$ is sequence length.

**Why geometric mean instead of arithmetic mean?** Suppose two adjacent routing flips produce opposite log-shifts `+1.5` and `-1.5` (ratios `4.48` and `0.22`). Their arithmetic mean is `(4.48 + 0.22)/2 = 2.35`, leaving a huge spike. Their **geometric mean** is $\sqrt{4.48 \times 0.22} = e^{(+1.5 - 1.5)/2} = \mathbf{1.00}$—opposite flips cancel cleanly inside the exponent! In `E13-03` ($L = 128$ sparse MoE), token-level GRPO spikes to **`63.7×`**, whereas GSPO compresses ratio std **`33×`** down to **`0.03`** and caps peaks at **`1.12`**. Monitor sequence length and one-sided drift when entire sequences shift together.

![Figure 151: MoE audio RL stability—token-level GRPO routing spikes vs. sequence-level GSPO geometric smoothing](../figures_en/fig151_concept_grpo_vs_gspo_moe_routing.png)

In Figure 151(a), just two expert flips (`y3`, `y6`) erupt into `3.28` and `3.22` red spikes that destabilize token-level GRPO. Panel `(b)` smooths the entire 8-token span down to `~1.14` via geometric averaging, which production sparse MoE runs pair with a tight window $\varepsilon_{\mathrm{GSPO}} \approx 4 \times 10^{-4}$.

**Comparative Audio Set 2: Frame-Level Jitter vs. Smooth Speech** (deterministic edits of `en_expressive_fast.wav`, shared gain `0.84`, [`MANIFEST.json`](../codes/chapters/ch10/audio/MANIFEST.json), perceptual illustration; lower volume before playback):

| Audio Clip (`16 kHz` Mono, Shared Gain) | Duration | RMS / Peak (dBFS) | Listening Cues & Acoustic Measurements |
|---|---:|---|---|
| [ch10_grpo_collapse_high_temp_jitter.wav](../codes/chapters/ch10/audio/ch10_grpo_collapse_high_temp_jitter.wav) | `2.56 s` | `-18.3` / `-1.4` | `40 ms` frame pitch warble, amplitude jitter, and triple-repeat stutters at `0.86–1.06 s` & `1.62–1.82 s` ($f_0$ jump RMS `105 Hz`) |
| [ch10_gspo_aligned_smooth_speech.wav](../codes/chapters/ch10/audio/ch10_gspo_aligned_smooth_speech.wav) | `2.56 s` | `-18.2` / `-3.4` | Smooth original English reference (`100 Hz` baseline jump RMS); compare continuity across both stutter windows |

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab05_grpo_diffro_alignment.html?lang=en&embed=1" data-sim-title="Lab 5 Interactive Micro-Simulator: GRPO/GSPO, DiffRO Temperature Trade-Off, and WER Prosody Alignment">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Micro-Simulator: Lab 5 GRPO/GSPO, DiffRO, and WER Prosody Alignment Lab
      <span class="sim-embed-sub">Linked to §13.2.1–§13.2.3: hear bare-WER monotone hacking, trigger GRPO all-tie collapse, compare MoE GSPO smoothing, and sweep DiffRO temperature T_g</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Expand Interactive Micro-Simulator</button>
      <a class="btn-link" href="../assets/readme/lab/lab05_grpo_diffro_alignment.html?lang=en">Open Fullscreen</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

> **Lab 5 Three-Step Playbook**: Start in Tab 1 with **`Counterexample B`** to contrast natural speech against a bare-WER `142 Hz` flat chant. Move to Tab 2 (**`Counterexample A`**) to observe all-tie zero gradients, inspect MoE GSPO smoothing in Tab 3, and after §13.2.3 sweep $T_g \in [0.1, 4.0]$ in Tab 4 to locate the temperature sweet spot.

<a name="sec-13-2-3"></a>

### 13.2.3 DiffRO: Straight-Through Gumbel-Softmax Differentiable Token Rewards (Eqs. `13-10`, `13-11`)

In discrete-codec TTS (such as `CosyVoice 3`, `2505.17589`), classic online RL must decode every rollout into a `24 kHz` waveform before calling Whisper—painfully slow and high-variance. **Differentiable Reward Optimization (DiffRO, Gao et al., `arXiv:2507.05911`)** skips the vocoder completely. It freezes a Multi-Task Reward (MTR) perceptron directly on discrete speech tokens (scoring ASR, SER, SQA, and speaker traits) and applies a **Gumbel-Softmax straight-through (ST) estimator** to route gradients back to policy logits $\mathbf{z}_t$:

$$
\tilde{y}_{t,v} = \frac{\exp\!\left((z_{t,v} + g_{t,v}) / T_g\right)}{\sum_{v'=1}^{V}\exp\!\left((z_{t,v'} + g_{t,v'}) / T_g\right)},
\qquad
\hat{\mathbf{y}}_t^{\mathrm{ST}} = \operatorname{one\_hot}\!\left(\arg\max_v \tilde{y}_{t,v}\right) + \tilde{\mathbf{y}}_t - \operatorname{sg}\!\left(\tilde{\mathbf{y}}_t\right)
\tag{13-10}
$$

Here $g_{t,v} = -\ln(-\ln u_{t,v})$ is standard Gumbel noise (making `argmax` exact categorical sampling), $T_g > 0$ is relaxation temperature, and $\tilde{\mathbf{e}}_t = (\hat{\mathbf{y}}_t^{\mathrm{ST}})^\top \mathbf{E}_{\mathrm{MTR}}$ is the looked-up embedding. Passing $\tilde{\mathbf{e}}_{1:T}$ into the frozen MTR with a KL anchor yields the DiffRO loss and exact logit gradient:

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

where $w_k$ weights each perceptual head and $\beta_{\mathrm{KL}}$ anchors the token policy to $\pi_{\mathrm{ref}}$. The ST trick works in one line: on the forward pass, $\tilde{\mathbf{y}}_t - \operatorname{sg}(\tilde{\mathbf{y}}_t) = 0$ feeds a clean one-hot token into the frozen MTR; on the backward pass, only $+\tilde{\mathbf{y}}_t$ differentiates, carrying exact gradients back into $\mathbf{z}_t$.

Table 2 of the DiffRO paper cuts English `seed-tts-eval` WER on `CosyVoice 2.0-SFT` from `4.26%` (DPO `3.28%`) down to **`2.57%`**. Temperature $T_g$ is the decisive dial (`E13-04`): too cold ($T_g = 0.1$) spikes ST variance to **`23×`** the REINFORCE baseline, while too hot ($T_g = 4.0$) introduces severe forward distortion. **$T_g \in [0.5, 1.0]$ is the sweet spot** (at $T_g = 1.0$, ST and soft variance beat REINFORCE by `1.3×` and `5.1×` with `0.97` gradient cosine). Because the frozen MTR sees only discrete tokens, always spot-check decoded waveforms for vocoder artifacts.

![Figure 57: DiffRO temperature trade-off (forward discretization vs. backward ST variance) and three audio-native RL routes](../figures_en/fig57_ch11_diffro_gumbel_temp.png)

Figure 57(a) pits ST and soft variance against the red dashed REINFORCE line: cold $T_g$ explodes variance while hot $T_g$ blurs discrete inputs, leaving the shaded green band $T_g \in [0.5, 1.0]$ safely below REINFORCE. Panel `(b)` places all three audio-native routes side by side: `DiffRO` (discrete tokens), `FlowTTS-GRPO` (noisy continuous steps), and `DiffusionNFT` (forward velocity pull-push).

<a name="sec-13-2-4"></a>

### 13.2.4 Policy-Gate Upgrades (`DAPO / Dr. GRPO / SAPO / CISPO`) and Audio-Native Flow-Matching RL

**1. Four surgical upgrades to the GRPO family**

Each variant tweaks one or two knobs on Eq. `(13-5)` to neutralize a specific audio RL failure (SAPO's soft-gate temperature is written $\tau_{\mathrm{sapo}}$ to stay distinct from flow time $\tau \in [0, 1]$):

| Algorithm & Source | Core Change over Base GRPO | Audio RL Pathology Solved |
|---|---|---|
| **DAPO** (`2503.14476`) | Asymmetric clip `[0.80, 1.28]` + drop $\sigma_R=0$ groups + token-level loss | Entropy collapse, all-tie idle compute, long-error dilution |
| **Dr. GRPO** (`2503.20783`) | Replace $1/\lvert y_j \rvert$ with fixed $1/L_{\max}$; drop $\sigma_R$ (`A_j = r_j - mu_R`) | Long wrong replies diluting negative penalties; near-tie noise blowup |
| **SAPO** (`2511.20347`) | Smooth gate $4\sigma(\tau_{\mathrm{sapo}}(\rho-1))(1-\sigma(\cdot))$ replacing hard `clip` | MoE ratio excursions hitting hard-clip zero-gradient dead zones |
| **CISPO** (`2506.13585`) | $\operatorname{sg}(\operatorname{clip}(\rho)) \cdot \hat{A}_j \ln\pi_\theta$ (capped weight, live gradient) | Hard clipping cutting off crucial correction tokens |

Why the leading factor `4` in SAPO? At $\rho = 1$, $\sigma(0)(1 - \sigma(0)) = 0.25$, so multiplying by `4` normalizes on-policy weight to exactly `1.0`. Even at $\rho = 1.5$—where GRPO and DAPO hit zero dead zones—SAPO ($\tau_{\mathrm{sapo}} = 4$) still preserves `0.42` weight, while CISPO caps weight at `1.28` without killing $\nabla \ln \pi_\theta$. Remember that math setups often set $\beta_{\mathrm{KL}} = 0$ for DAPO/CISPO, whereas speech synthesis must keep a gentle KL or prosody guardrail to prevent robotic chanting.

![Figure 158: GRPO, DAPO, SAPO, and CISPO gradient gating curves and Dr. GRPO removing long-error penalty dilution](../figures_en/fig158_ch10_rl_gate_dapo_sapo_cispo.png)

Figure 158(a) shows how gates diverge past $\rho > 1.20$: GRPO and DAPO snap to zero, SAPO decays smoothly, and CISPO caps weight while keeping gradients alive. Panel `(b)` shows base GRPO diluting per-token negative penalties `10×` as wrong replies stretch from `40` to `400` tokens, whereas Dr. GRPO holds a flat line—motivating `GSPO + SAPO/CISPO` for sparse MoE reasoning and `Dr. GRPO + multi-axis guardrails` for discrete TTS.

**2. Audio-native flow-matching RL: forward-step intuition (`FlowTTS-GRPO` and `DiffusionNFT`)**

[Chapter 5 §5.2](05_tts-speech-generation.md#sec-5-2)'s OT-CFM speech synthesis integrates a deterministic ODE along forward flow time **$\tau \in [0, 1]$** ($\tau = 0$ pure noise $\to \tau = 1$ clean speech). Like a **train welded to steel rails**, each step's next coordinate is fixed once the seed is picked—leaving no transition probability density for GRPO to differentiate. In 2026, audio-native flow RL converged on two clean routes:

**Route 1: `FlowTTS-GRPO` (`arXiv:2606.23190`, Interspeech 2026) — add a small Gaussian nudge at each discrete step.**
You do not need reverse stochastic calculus to grasp the core idea. Since a deterministic next-step prediction $\hat{\mathbf{x}}_{\tau + \Delta\tau}(\theta)$ has no probability density, simply **inject controlled small Gaussian noise $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \sigma^2 \mathbf{I})$ onto every step**:

$$
\mathbf{x}_{\tau + \Delta\tau} = \hat{\mathbf{x}}_{\tau + \Delta\tau}(\theta) + \sigma\,\boldsymbol{\epsilon}, \qquad
\pi_\theta(\mathbf{x}_{\tau+\Delta\tau} \mid \mathbf{x}_\tau) = \mathcal{N}\!\left(\hat{\mathbf{x}}_{\tau+\Delta\tau}(\theta),\; \sigma^2\mathbf{I}\right)
$$

Here $\mathbf{x}_\tau$ is the latent state at forward flow time $\tau \in [0, 1]$, $\hat{\mathbf{x}}_{\tau + \Delta\tau}(\theta)$ is the policy's predicted step mean, and $\sigma > 0$ sets exploration width. Once each step is Gaussian, its log-likelihood is closed-form: $\ln\pi_\theta = -\frac{\|\mathbf{x}_{\tau+\Delta\tau} - \hat{\mathbf{x}}_{\tau+\Delta\tau}(\theta)\|_2^2}{2\sigma^2} + \mathrm{const}$. Moving the predicted mean closer to a high-scoring sampled point raises $\rho = \pi_\theta / \pi_{\mathrm{old}}$ immediately, plugging non-differentiable WER and `SIM-o` straight into GRPO. Quick sanity check: if a winning sampled point lands at `0.88`, the old mean at `0.91` (`0.03` error), and the new mean at `0.90` (`0.02` error), Gaussian density rises ~`8%` ($\rho \approx 1.08$) and gets reinforced. The trade-off is that oversized step noise $\sigma$ blurs high-frequency consonants and raises rollout cost (the continuous-time reverse SDE and Tweedie derivation are folded below).

**Route 2: `DiffusionNFT` (`arXiv:2509.16117`, ICLR 2026 Oral) — forward velocity pull-push with zero SDE noise.**
Stay completely inside forward straight-flow velocity supervision, combining normalized reward $r_j \in [0, 1]$ with positive velocity $\mathbf{v}_\theta^+$ and negative velocity $\mathbf{v}_\theta^-$:

$$
\begin{aligned}
\mathcal{L}_{\mathrm{NFT}}(\theta)
&= \mathbb{E}_{\tau,\, \mathbf{x}_0,\, \boldsymbol{\epsilon}}\!\left[
r_j\,\|\mathbf{v}_\theta^{+}(\mathbf{x}_\tau, \tau) - \mathbf{u}_\tau\|_2^2
+ (1 - r_j)\,\|\mathbf{v}_\theta^{-}(\mathbf{x}_\tau, \tau) - \mathbf{u}_\tau\|_2^2
\right], \\
\mathbf{v}_\theta^{\pm}(\mathbf{x}_\tau, \tau)
&= (1 \mp \beta_{\mathrm{nft}})\,\mathbf{v}_{\mathrm{old}}(\mathbf{x}_\tau, \tau) \pm \beta_{\mathrm{nft}}\,\mathbf{v}_\theta(\mathbf{x}_\tau, \tau)
\end{aligned}
\tag{13-11a}
$$

Here $\mathbf{u}_\tau$ is the straight-line target velocity, $\mathbf{v}_{\mathrm{old}}$ is the reference velocity field, and $\beta_{\mathrm{nft}} > 0$ sets pull-push step size. Watch the sign flip: on high-reward wins ($r_j = 1$), $\mathbf{v}_\theta^+ = (1 - \beta)\mathbf{v}_{\mathrm{old}} + \beta\mathbf{v}_\theta$ carries a **plus sign**, pulling $\mathbf{v}_\theta$ toward good speech. On low-reward losses ($r_j = 0$), $\mathbf{v}_\theta^- = (1 + \beta)\mathbf{v}_{\mathrm{old}} - \beta\mathbf{v}_\theta$ carries a **minus sign**, forcing $\mathbf{v}_\theta$ to move away from bad speech (with target `1.0`, old `0.8`, $\beta = 0.5$, approaching `1.0` yields error `0.09` while retreating to `0.6` drops error to `0.01`). Skipping reverse-SDE noise preserves crisp fricatives and stays compatible with few-step distillation (alongside **F5R-TTS** `2504.02407` and **DMOSpeech 2** `2507.14988`), though it is more sensitive to reward-ranking noise.

<details data-pdf-mode="open-compact"><summary>Advanced Derivation: FlowTTS-GRPO Continuous-Time Reverse SDE, Tweedie Score, and Singular Endpoints (Eq. 13-11b)</summary>

The original paper and vision pioneers **Flow-GRPO** (`2505.05470`) / **DanceGRPO** (`2505.07818`) index denoising in reverse time $\tau_{\mathrm{rev}} = 1 - \tau$ (from `1` pure noise to `0` clean speech; written $\tau \in (0, 1)$ below to match the papers). Under interpolation $\mathbf{x}_\tau = (1-\tau)\mathbf{x}_0 + \tau\boldsymbol{\epsilon}$, Tweedie's identity gives marginal score $\nabla_{\mathbf{x}_\tau}\ln p_\tau = -[\mathbf{x}_\tau + (1-\tau)\mathbf{v}_\theta]/\tau$. Substituting into the marginal-preserving reverse SDE and applying Euler–Maruyama discretization yields the explicit transition mean and step log-likelihood:

$$
\begin{aligned}
d\mathbf{x}_\tau &= \left[\mathbf{v}_\theta(\mathbf{x}_\tau, \tau) - \frac{\sigma_\tau^2}{2}\,\nabla_{\mathbf{x}_\tau}\ln p_\tau(\mathbf{x}_\tau)\right]d\tau + \sigma_\tau\, d\bar{\mathbf{w}}_\tau, \\
\boldsymbol{\mu}_\theta(\mathbf{x}_\tau, \tau) &= \mathbf{x}_\tau - \left[\mathbf{v}_\theta(\mathbf{x}_\tau, \tau) + \frac{\sigma_\tau^2}{2\tau}\bigl(\mathbf{x}_\tau + (1-\tau)\mathbf{v}_\theta(\mathbf{x}_\tau, \tau)\bigr)\right]\Delta\tau, \\
\ln \pi_\theta(\mathbf{x}_{\tau-\Delta\tau} \mid \mathbf{x}_\tau)
&= -\frac{\|\mathbf{x}_{\tau-\Delta\tau} - \boldsymbol{\mu}_\theta(\mathbf{x}_\tau, \tau)\|_2^2}{2\sigma_\tau^2 \Delta\tau} + \mathrm{const}
\end{aligned}
\tag{13-11b}
$$

**Endpoint singularities**: As reverse time $\tau_{\mathrm{rev}} \to 0^+$, $1/\tau$ diverges and vanishing $\sigma_\tau$ explodes the $2\sigma_\tau^2\Delta\tau$ denominator. Implementations use $\sigma_\tau = a\sqrt{\tau/(1-\tau)}$ and skip the final step. Never port vision `Flow-GRPO` schedules blindly onto audio—retune noise schedules per `FlowTTS-GRPO` and bind [Chapter 5 §5.5](05_tts-speech-generation.md#sec-5-5)'s four-axis guardrails.

</details>

<a name="sec-13-2-5"></a>

### 13.2.5 Audio RL Algorithm Selection Matrix and Chapter Boundaries

| Algorithm Family | Rollout & Reference Needs | Core Strengths | Key Watchouts | Best Target Workload |
|---|---|---|---|---|
| **DPO / SimPO / KTO** (Ch. 12) | Offline pairs or single logs | Simple, zero online rollout cost | Static data ceiling; use SimPO for uneven lengths | Talker stability, unpaired glitch repair |
| **GRPO / DAPO / Dr. GRPO** | Online groups + verifiers | No Critic; direct WER / `tIoU` | Drop all-tie groups + prosody guardrails | Dense acoustic QA, discrete LLM-TTS |
| **GSPO / SAPO / CISPO** | Online groups | Smooths MoE spikes and clip dead zones | Calibrate narrow $\varepsilon_{\mathrm{GSPO}} \approx 4 \times 10^{-4}$ | Sparse MoE (`30B-A3B`) long reasoning |
| **DiffRO** (`2507.05911`) | Frozen MTR + Gumbel-ST | Skips vocoder; direct token gradients | Keep $T_g \in [0.5, 1.0]$; spot-check waveforms | Discrete-codec multi-task TTS |
| **FlowTTS-GRPO / DiffusionNFT** | Continuous velocity field | Audio-native continuous alignment | Bound step noise / protect reward ranking | OT-CFM / Rectified Flow TTS |
| **DuplexPO / MGRD / AudioRubrics** | Window / grounding / Rubric RM | Decouples barge-ins, shortcuts, stiff chat | Audit window alignment and judge calibration | Full-duplex, long CoT, natural chat |

Masked discrete diffusion audio models like **DIFFA-2** (`2601.23161`) using **VRPO** (`LLaDA 1.5`, `2505.19223`) are covered in [Chapter 17 §17.3](17_continuous-and-diffusion-audio-lm.md#sec-17-3) and [Appendix C §23.2](23_appendix-advanced-math.md#sec-23-2).

---

<a name="sec-13-3"></a>

## 13.3 Full-Duplex Alignment, Acoustic Grounding, Post-RLVR RLHF, and Distributed VRAM Ledger

> **Tiered Reading Guide**: Sections **§13.3.1–§13.3.3 `[★★ Advanced]`** cover full-duplex timing surgery, acoustic grounding, and post-RLVR dialogue RLHF—skim the takeaways and figures on a first pass. Section **§13.3.4 `[★ Essential]`** on multi-GPU VRAM accounting and DeepSpeed ZeRO-3 audio-head deadlocks is mandatory for every reader. Multi-GPU recipes live in [HB-03 §2](../codes/chapters/ch00/research_en/03_training_sft_and_rl_recipes.md#sec-2) and [HB-07 Workshop 3](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md#ws-03).

<a name="sec-13-3-1"></a>

### 13.3.1 `[★★ Advanced]` DuplexPO Dynamic Critical Windows for Full-Duplex Timing

Full-duplex RL faces a **reasoning-versus-interactivity tension**: pushing barge-in and turn-taking rewards blindly across an entire response corrupts semantic tokens. Building on **WavReward** (`2505.09558`), **ORISE**, **Dual-Axis GRM** (`2604.14920`), and **Multi-Faceted Interactivity Alignment** (`2606.11167`), **DuplexPO** (Li et al., `arXiv:2607.07148`) packs onset error $|e|$, barge-in tail frames $n_{\mathrm{tail}}$, backchannel retention, and chatter penalties into factorized reward **FCDR**. It **restricts policy gradients strictly to dynamic critical windows $W_i$ around turn handoffs and interruptions**, while global KL protects content outside the window.

On Fisher and Full-Duplex-Bench v3, DuplexPO lifts interruption yield rate to **`98.7%–100%`** while nudging OpenBookQA (`72.2% → 73.7%`) and MMSU (`54.9% → 56.2%`) upward. In `E13-05`, it recovers **`+9.0 pp`** reasoning retention over naive global RL with exact zero direct surrogate leakage on out-of-window semantic tokens.

![Figure 58: Full-duplex interruption yield vs. reasoning retention simulation and critical-window gradient masking](../figures_en/fig58_ch11_duplexpo_fcdr_pareto.png)

Figure 58(a) contrasts global RL (red dashed: `97.1%` yield, reasoning falling to `69.1%`) against DuplexPO (green solid: **`99.4%`** yield and **`78.1%`** reasoning). Panel `(b)` lights up only an 8-frame (`640 ms`) gradient window around the `2.56 s` interruption—though shared weights can still drift indirectly, so always verify QA retention before shipping.

<details data-pdf-mode="open-compact"><summary>Advanced Derivation: DuplexPO Factorized Reward FCDR and Critical-Window Objective (Eqs. 13-12, 13-13)</summary>

Inside dynamic critical window $W_i$, event switches $(m_{\mathrm{on}}^{(i)}, m_{\mathrm{bc}}^{(i)}, m_{\mathrm{off}}^{(i)}) \in \{0, 1\}^3$ separate normal turn starts, listener backchannels, and barge-in yields, clipped after group normalization to $[-5, 5]$ (original paper omits exact scalar weights; `0.35` below is the `E13-05` demonstration parameter):

$$
R_{\mathrm{FCD}}^{(i,k)}
= \lambda_{\mathrm{on}}\, m_{\mathrm{on}}^{(i)}\, R_{\mathrm{on}}^{(i,k)}
+ \lambda_{\mathrm{bc}}\, m_{\mathrm{bc}}^{(i)}\, R_{\mathrm{bc}}^{(i,k)}
+ \lambda_{\mathrm{off}}\, m_{\mathrm{off}}^{(i)}\, R_{\mathrm{off}}^{(i,k)}
+ \lambda_{\mathrm{reg}}\, R_{\mathrm{reg}}^{(i,k)},
\qquad
R_{\mathrm{on}} = e^{-0.35|e|},\;\;
R_{\mathrm{off}} = -n_{\mathrm{tail}},\;\;
R_{\mathrm{reg}} = -c
\tag{13-12}
$$

$$
\begin{aligned}
&A_{i,k} = \operatorname{clip}\!\left(\frac{R_{\mathrm{FCD}}^{(i,k)} - \mu_i}{\sigma_i + \delta_r},\; -5,\; 5\right), \\
&\mathcal{J}_{\mathrm{DuplexPO}}(\theta) = \mathbb{E}_{W_i}\!\Biggl[
\frac{1}{G}\sum_{k=1}^{G}\frac{1}{|y_{i,k}|}\sum_{t \in W_i}
\min\!\Bigl(\rho_{i,k,t}(\theta) A_{i,k}, \\
&\qquad\qquad \operatorname{clip}\!\left(\rho_{i,k,t}(\theta), 1-\varepsilon_{\mathrm{clip}}, 1+\varepsilon_{\mathrm{clip}}\right) A_{i,k}\Bigr)
- \beta_{\mathrm{KL}}\, D_{\mathrm{KL}}\!\left(\pi_\theta \,\|\, \pi_{\mathrm{ref}}\right)
\Biggr]
\end{aligned}
\tag{13-13}
$$

In `E13-05`'s 10-token worked example (window `{2, 3, 4}`, weights `(1.0, 0.8, 0.5, 0.25)`, onset errors `[0, 1, 3, 6]`, tails `[0, 1, 4, 8]`, chatter `[0, 0, 1, 2]`), the four FCDR returns are `[+1.00, +0.20, -1.90, -4.38]`, and direct surrogate partial derivatives across the 7 out-of-window steps equal `0`. Misaligned windows break timing learning, so always audit frame offsets.

</details>

<a name="sec-13-3-2"></a>

### 13.3.2 `[★★ Advanced]` MGRD Acoustic-Grounded Rejection Filtering and Iterative Distillation

[Chapter 7 §7.4](07_audio-understanding-reasoning.md#sec-7-4) exposed **Surrogate Textual Thinking (STT)**—audio `<think>` chains that guess answers from transcripts while ignoring the waveform. **Step-Audio-R1** (`arXiv:2511.15848`) closes this loophole with **Modality-Grounded Reasoning Distillation (MGRD)**. Given a sarcastic `"Great job"` delivered with a scoff and falling pitch, a text-only guess gets rejected even when it picks the right label; only chains citing concrete acoustic cues (`0.8–1.4 s` pitch drop and scoffing prosody) enter self-distillation and high-advantage RL.

In `E13-06` (8 rollouts), accuracy-only GRPO hands full `+0.77` advantage to two lucky text shortcuts. MGRD rejects both low-grounding shortcuts (`< 0.65`), lifting mean distilled grounding from `0.59` to **`0.85`**, pushing grounded trajectories to `+0.99`, and cutting shortcut advantage to `+0.36` (valid flip window: `1.33 < λ_g < 2.50`).

![Figure 124: Dual-axis gradient gating—DuplexPO frame-level critical window mask (m_t) combined with trajectory-level acoustic judge gate (w_i)](../figures_en/fig124_concept_duplexpo_mgrd_windows.png)

In Figure 124(a), frame mask $m_t = 1$ isolates the interruption window while zeroing out surrounding speech. Panel `(b)` pairs trajectory gate $w_i$ with counterfactual audio-ablation checks to drop text shortcuts and all-tie groups, so the product $w_i \cdot m_t$ updates only the right trajectories at the right frames.

<details data-pdf-mode="open-compact"><summary>Advanced Derivation: MGRD Grounded Composite Reward and Exact Operating Window (Eq. 13-14, E13-06)</summary>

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

Pipelines score $r_{\mathrm{ground}}$ using acoustic evidence verifiers and **counterfactual audio masking** (zeroing $\mathbf{X}_a$: if the chain still reaches the same answer, flag it as a text shortcut). In `E13-06`, flipping shortcut advantage negative requires $\lambda_g > 4/3 \approx 1.33$, while keeping grounded wrong answers below lucky right answers requires $\lambda_g < 2.50$.

</details>

<a name="sec-13-3-3"></a>

### 13.3.3 `[★★ Advanced]` Post-RLVR Paradigm Shift and Rubric-Based Generative Audio RLHF

While **Omni-R1** (`2505.09439`) showed that pure-text GRPO boosts audio multiple-choice scores, **Step-Audio-R1.5** (`2604.25719`) exposed the **verifiable-reward trap**: grinding closed-form quizzes and bare WER turns conversational assistants into cold "answering machines."

By 2026, frontier stacks converged on a **three-pillar synergy**: **RLVR** (DAPO / GSPO / MGRD) anchors objective accuracy, **dynamic Rubric generative RLHF** (**AudioRubrics-7B** `2608.02831`, **StepAudio 2.5** `2605.23463`, evaluated on **Audio MultiChallenge** `2512.14865`) shapes empathy and spoken conciseness, and **`DiffRO` / `FlowTTS-GRPO` / `DiffusionNFT`** refine waveform quality.

<details data-pdf-mode="open-compact"><summary>Example: Four-Axis Real-Time Spoken Rubric Scorecard</summary>

When a user says *"I have an exam tomorrow and I'm too stressed to sleep,"* the rubric scores four axes:

- **Vocal empathy and pace**: warm, slowed cadence vs. a stiff announcer tone.
- **Spoken conciseness**: `20–25 s` natural phrasing vs. a 90-second numbered lecture.
- **Actionable micro-steps**: 1–2 immediate calming cues vs. generic advice.
- **Zero written or robotic artifacts**: no spoken asterisks or rigid pauses.

</details>

<a name="sec-13-3-4"></a>

### 13.3.4 `[★ Essential]` Distributed VRAM Ledger, DeepSpeed ZeRO-2/3 Audio-Head Red Lines, and Frameworks

**1. The BF16 `16 B` rule of thumb and checkpointed activation VRAM (Eq. `13-15`)**

Long-audio training standardizes on **`bfloat16` compute + `fp32` AdamW** (preventing exponent overflow) with FlashAttention `varlen` and activation checkpointing. Remember static memory as **`16 B` per parameter = "2 weight + 2 grad + 12 optimizer"** (`2 B` BF16 weights, `2 B` grads, `12 B` FP32 master weights plus Adam first/second moments). Checkpointed activations save only `2 B` per layer boundary, with peak single-layer recomputation at `34 B` per Megatron-LM (`2205.05198`: `11 B` attention + `23 B` `4×` FFN). With local per-GPU parameters $N_{\mathrm{loc}} = N(1 - f_{\mathrm{exp}} + f_{\mathrm{exp}}/P_{\mathrm{EP}})$:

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

Here $z \in \{0, 1, 2, 3\}$ is the ZeRO stage, $P_{\mathrm{DP}}$ and $P_{\mathrm{EP}}$ are data and MoE expert parallelism degrees, $f_{\mathrm{exp}}$ is the expert parameter share (`0` for dense models), $B, S, d_{\mathrm{model}}, L_{\mathrm{lyr}}$ are micro-batch size, sequence length, hidden dimension, and layer count, and $2^{30}$ converts bytes into binary `GiB`.

**Quick VRAM ledger (`E13-07`, `B=1, S=8192` with activation checkpointing)**: Optimizer states take **`75%`** of static memory, making sharding ROI obvious at a glance:

| Setup (`S = 8192` + Checkpointing) | Sharding Rule (Static Bytes/Param) | Static VRAM | Activation VRAM | Total / GPU | Hardware & Talker Compatibility |
|---|---|---:|---:|---:|---|
| **7B, 1 GPU, ZeRO-0** | Unsharded (`16 B`) | `104.3 GiB` | `3.1 GiB` | **`107.4 GiB`** | Exceeds single `80 GiB` GPU |
| **7B, 4 GPUs, ZeRO-1** | Shard optimizer (`7.0 B`) | `45.6 GiB` | `3.1 GiB` | `48.7 GiB` | Safe, moderate headroom |
| **7B, 4 GPUs, ZeRO-2** | **Shard opt + grad (`5.5 B`)** | `35.9 GiB` | `3.1 GiB` | **`38.9 GiB`** | **Default pick for joint Talker tuning** |
| **7B, 4 GPUs, ZeRO-3** | Shard all incl. weights (`4.0 B`) | `26.1 GiB` | `3.1 GiB` | **`29.1 GiB`** | Thinker-only (must disable audio head) |
| **7B, 1 GPU, 1.5% LoRA** | Train `1.5%` adapters only | `14.4 GiB` | `3.1 GiB` | **`17.5 GiB`** | Fits one `24 GiB` GPU |
| **30B-A3B, 8 GPUs (`EP=4, DP=2`)** | 4-way experts + ZeRO-2 | `85.5 GiB` | `2.0 GiB` | **`87.5 GiB`** | Sharding non-experts across 8 GPUs saves `17.6 GiB` |

![Figure 13-SVG-2: Audio flow-matching RL routes and ZeRO multi-GPU memory sharding layout](../figures_en/svg/svg_ch13_flow_rl_zero_grid.svg)

Figure 13-SVG-2(a) contrasts deterministic ODE rails, `FlowTTS-GRPO` Gaussian exploration, and `DiffusionNFT` forward pull-push. Panel `(b)` shows optimizer states consuming `75%` of static VRAM—making ZeRO-2 (`38.9 GiB` on 4 GPUs) the cleanest sweet spot while steering clear of ZeRO-3 deadlocks.

**2. ZeRO-3 audio-head deadlock guard, differential learning rates, and framework roles**

- **ZeRO-3 audio-head red line**: In `ms-swift`, running **DeepSpeed ZeRO-3** on omni models with decoupled Talker heads triggers cross-rank AllGather deadlocks or gradient mismatches whenever Talker branches are conditionally skipped (full `ARCH-38` topology and source trace in [HB-03 §2](../codes/chapters/ch00/research_en/03_training_sft_and_rl_recipes.md#sec-2)). Set `ENABLE_AUDIO_OUTPUT=0` explicitly for Thinker-only ZeRO-3 runs; default to **DeepSpeed ZeRO-2** or Megatron `EP` + sequence parallelism for joint Talker tuning:

```text
Step t (DeepSpeed ZeRO-3 parameter sharding: Talker weights split across GPU 0 / GPU 1):
  GPU 0 (batch has speech reply):
      Thinker fwd -> enters Talker -> calls AllGather(Talker_W) -> blocks waiting on GPU 1...
  GPU 1 (batch is text-only):
      Thinker fwd -> skips Talker  -> enters Loss.backward()    -> calls ReduceScatter(Thinker)
  Outcome : Mismatched NCCL collective ops deadlock both ranks until NCCL Watchdog times out!
  Remedy  : Use DeepSpeed ZeRO-2 for joint Talker tuning (full weights per rank, no dynamic
            AllGather); for Thinker-only runs, explicitly set ENABLE_AUDIO_OUTPUT=0.
```

- **Differential learning-rate stability ($\eta < 2/H$)**: Picture a local loss basin as a bowl of curvature $H$. Stepping past $2/H$ launches the ball back and forth up opposite walls until divergence (`E13-08` explodes a stiff LLM under uniform large LR, while tiered projector/encoder/LLM rates `0.08 / 0.015 / 0.004` plus clipping converge smoothly).
- **Online RL framework division** (live versions in the [Ecosystem Dashboard](../site_en/ecosystem.html#tab-repos) and [HB-03 §3](../codes/chapters/ch00/research_en/03_training_sft_and_rl_recipes.md#sec-3)): **`ms-swift`** (Qwen2.5/3-Omni default with GRPO/GSPO/DAPO/SAPO), **`verl` / `verl-omni`** (30B+ MoE and long-audio async rollouts), **`TRL` / `OpenRLHF`** (`AsyncGRPOTrainer` and 30B+ Rubric RM RLHF), and **`Amphion` / `CosyVoice`** (DiffRO and flow-matching TTS alignment).

<a id="omni-mini-8b"></a>

> **Omni-Mini Zero-GPU Station 8b / 9 (Day 12 Advanced)**: Continuing from [Station 8a](12_multimodal-sft-and-preference.md#omni-mini-8a), pair with [Lab 05](../assets/readme/lab/lab05_grpo_diffro_alignment.html?lang=en) to run `--exercise E13-01` and `--exercise E13-05`, complete `todo_e10_11_grpo_group_advantage` (locking `ddof=0` and $k_3$) in `codes/chapters/ch10/student/stubs.py`, verify via `--mode student --check-student`, then proceed to [Chapter 14 · Station 9a](14_streaming-serving-edge.md#omni-mini-9a).

---

<a name="sec-13-4"></a>

## 13.4 Failure Boundaries, Engineering Selection Matrix, and Hands-On Verification

<a name="sec-13-4-1"></a>

### 13.4.1 Five Falsifiable Failure Boundaries for Core Chapter Mechanisms

1. **GRPO all-tie idle collapse**: Zero group variance zeroes pure surrogate gradients; pair with DAPO tie filtering or `Dr. GRPO`.
2. **Single-proxy reward hacking**: Bare WER or teacher likelihood invites chant-bot pauses and silence padding; enforce prosody guardrails, gentle KL, and blind listening.
3. **MoE spikes & GSPO scale**: Calibrate $\varepsilon_{\mathrm{GSPO}}$ as $O(1/L)$ for long audio and monitor sequence-length drift.
4. **Cold-temperature variance & ZeRO-3 deadlocks**: Watch DiffRO variance at $T_g \le 0.1$ and verify symmetric cross-rank audio-head paths under ZeRO-3.
5. **Pure RLVR "answering machines" & flow-RL mismatch**: Layer Rubric RMs for open chat; cap `FlowTTS-GRPO` step noise for crisp fricatives and guard `DiffusionNFT` reward rankings.

<a name="sec-13-4-2"></a>

### 13.4.2 Engineering Selection Quick-Reference Matrix

| Workload Scenario | Recommended Starting Route | Guardrails & Cross-Chapter Links |
|---|---|---|
| **Discrete / Flow-Matching TTS** | Discrete **DiffRO / GRPO for LLM-TTS**; continuous **FlowTTS-GRPO / DiffusionNFT** | Hold $T_g \in [0.5, 1.0]$; bind [Ch. 5 §5.5](05_tts-speech-generation.md#sec-5-5) four-axis guardrails |
| **Acoustic Reasoning & Full-Duplex RL** | Dense **GRPO/DAPO/Dr. GRPO**; MoE **GSPO/SAPO/CISPO**; CoT **MGRD**; duplex **DuplexPO** | $\varepsilon_{\mathrm{GSPO}} \approx 4 \times 10^{-4}$; lock critical window $W_i$ ([Ch. 9](09_full-duplex-dialogue.md)) |
| **Open Multi-Turn Spoken Dialogue** | **Three-pillar synergy**: RLVR + **AudioRubrics / Rubric RM RLHF** | Verify on `Audio MultiChallenge`; run on `TRL` / `verl-omni` |
| **Masked Discrete Diffusion Audio** | **VRPO** (`LLaDA 1.5` / `DIFFA-2`) | Homed in [Ch. 17 §17.3](17_continuous-and-diffusion-audio-lm.md#sec-17-3) & [App. C §23.2](23_appendix-advanced-math.md#sec-23-2) |

### Hands-On Micro-Toy and Standalone Workbook (E13-01–E13-08, 8 Exercises, including CAP-13)

> To keep the core chapter focused on principles without spoiling solutions inline, all **8 zero-GPU exercises (`E13-01`–`E13-08`)** and the standalone system design capstone **`CAP-13`** live in Volume III.
>
> - **10-Second Audible Hacking Micro-Toy (`toy 09`)**: Run `.venv/bin/python scripts/omni_lab.py toy 09` to hear bare-WER chanting versus prosody-guarded speech (supports `--in your_voice.wav` and `--student`).
> - **Open full workbook & step-by-step solutions**: [Chapter 13: Online Audio Reinforcement Learning, Flow-RL & Full-Duplex Alignment Workbook (8 exercises, including CAP-13)](../exercises_en/ex13_audio-reinforcement-learning.md) · [CAP-13 System Design Capstone](../exercises_en/ex13_audio-reinforcement-learning.md#cap-13)
> - **Verify student code**: `.venv/bin/python scripts/omni_lab.py check E13-01` or `check ch13`

> **Three-Sentence Handoff to Chapter 14**
>
> 1. **What this chapter delivered**: Critic-free online GRPO/GSPO, anti-chant guardrails, discrete DiffRO and continuous flow-matching alignment, critical-window duplex RL, and ZeRO-2 multi-GPU VRAM red lines.
> 2. **What carries forward**: A fully trained omni speech checkpoint polished across pretraining, multimodal SFT, offline preferences, and online RL.
> 3. **What Chapter 14 unlocks**: Your model sounds smart and natural in the lab—so why does live traffic blow up VRAM, push latency past a full second, and turn an INT4-quantized vocoder into metallic buzz? Next, we tackle streaming serving, heterogeneous quantization, and edge inference.

## Primary References and Further Reading

1. **Online Policy Optimization (GRPO / GSPO / DAPO / Dr. GRPO / SAPO / CISPO) and VRAM Baselines**: Korthikanti, V. et al. (2022), *Reducing Activation Recomputation* ([arXiv:2205.05198](https://arxiv.org/abs/2205.05198)); Shao, Z. et al. (2024), *DeepSeekMath / GRPO* ([arXiv:2402.03300](https://arxiv.org/abs/2402.03300)); Yu, Q. et al. (2025), *DAPO* ([arXiv:2503.14476](https://arxiv.org/abs/2503.14476)); Liu, Z. et al. (2025), *Dr. GRPO* ([arXiv:2503.20783](https://arxiv.org/abs/2503.20783)); MiniMax (2025), *CISPO* ([arXiv:2506.13585](https://arxiv.org/abs/2506.13585)); Zheng, C. et al. (2025), *GSPO* ([arXiv:2507.18071](https://arxiv.org/abs/2507.18071)); Gao, C. et al. (2025), *SAPO* ([arXiv:2511.20347](https://arxiv.org/abs/2511.20347)).
2. **Audio RLVR Understanding, Reasoning, and Self-Supervision**: Xie, Z. et al. (2025), *Audio-Reasoner* ([arXiv:2503.02318](https://arxiv.org/abs/2503.02318)); Zhao, J. et al. (2025), *R1-Omni* ([arXiv:2503.05379](https://arxiv.org/abs/2503.05379)); Li, G. et al. (2025), *R1-AQA* ([arXiv:2503.11197](https://arxiv.org/abs/2503.11197)); Wen, C. et al. (2025), *SARI* ([arXiv:2504.15900](https://arxiv.org/abs/2504.15900)); Xing, Z. et al. (2025), *EchoInk-R1* ([arXiv:2505.04623](https://arxiv.org/abs/2505.04623)); Wu, S. et al. (2025), *Audio-Thinker* ([arXiv:2508.08039](https://arxiv.org/abs/2508.08039)); *Audio-DeepThinker* ([arXiv:2604.18187](https://arxiv.org/abs/2604.18187)); Jeong, J. et al. (2026), *Audio-R1* ([arXiv:2610.34609](https://arxiv.org/abs/2610.34609)).
3. **DiffRO, Audio-Native Flow-Matching RL, and Speech Generation Alignment**: Li, Y. A. et al. (2024/2025), *DMOSpeech & DMOSpeech 2* ([arXiv:2410.11097](https://arxiv.org/abs/2410.11097), [arXiv:2507.14988](https://arxiv.org/abs/2507.14988)); Sun, X. et al. (2025), *F5R-TTS* ([arXiv:2504.02407](https://arxiv.org/abs/2504.02407)); vision pioneers Liu, J. et al. (2025), *Flow-GRPO* ([arXiv:2505.05470](https://arxiv.org/abs/2505.05470)) & Xue, Z. et al. (2025), *DanceGRPO* ([arXiv:2505.07818](https://arxiv.org/abs/2505.07818)); Du, Z. et al. (2025), *CosyVoice 3* ([arXiv:2505.17589](https://arxiv.org/abs/2505.17589)); Gao, C. et al. (2025), *DiffRO* ([arXiv:2507.05911](https://arxiv.org/abs/2507.05911)); Zheng, K. et al. (2025/2026), *DiffusionNFT* ([arXiv:2509.16117](https://arxiv.org/abs/2509.16117)); Labiausse, T. et al. (2026), *Hibiki-Zero* ([arXiv:2602.11072](https://arxiv.org/abs/2602.11072)); *FlowTTS-GRPO* ([arXiv:2606.23190](https://arxiv.org/abs/2606.23190)); *WaveRL* ([arXiv:2612.18324](https://arxiv.org/abs/2612.18324)).
4. **Full-Duplex RL, Acoustic Grounding, Post-RLVR RLHF, and VRPO**: Rouditchenko, A. et al. (2025), *Omni-R1* ([arXiv:2505.09439](https://arxiv.org/abs/2505.09439)); Ji, S. et al. (2025), *WavReward* ([arXiv:2505.09558](https://arxiv.org/abs/2505.09558)); Zhu, F. et al. (2025), *LLaDA 1.5 / VRPO* ([arXiv:2505.19223](https://arxiv.org/abs/2505.19223)); Tian, F. et al. (2025), *Step-Audio-R1 & MGRD* ([arXiv:2511.15848](https://arxiv.org/abs/2511.15848)); Gosai, A. et al. (2025), *Audio MultiChallenge* ([arXiv:2512.14865](https://arxiv.org/abs/2512.14865)); Zhou, J. et al. (2026), *DIFFA-2* ([arXiv:2601.23161](https://arxiv.org/abs/2601.23161)); *Dual-Axis GRM* ([arXiv:2604.14920](https://arxiv.org/abs/2604.14920)); Zhang, Y. et al. (2026), *Step-Audio-R1.5* ([arXiv:2604.25719](https://arxiv.org/abs/2604.25719)); Lin, B. et al. (2026), *StepAudio 2.5* ([arXiv:2605.23463](https://arxiv.org/abs/2605.23463)); Ohashi, A. et al. (2026), *Multi-Faceted Interactivity* ([arXiv:2606.11167](https://arxiv.org/abs/2606.11167)); Li, Y. et al. (2026), *DuplexPO* ([arXiv:2607.07148](https://arxiv.org/abs/2607.07148)); Yu, F. et al. (2026), *AudioRubrics* ([arXiv:2608.02831](https://arxiv.org/abs/2608.02831)).
