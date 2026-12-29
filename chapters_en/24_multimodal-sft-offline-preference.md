# Chapter 24 · Multimodal Supervised Fine-Tuning (SFT), Anti-Forgetting, and Offline Preference Optimization

🌐 [简体中文](../chapters/24_multimodal-sft-offline-preference.md) ｜ **English**

> **Vol.4 Post-Training Role and Reading Roadmap**: Chapter 23 delivered an omni-modal pretrained backbone curated on dual tracks, packed without cross-sample leakage, and shielded by 50% text replay. Fresh out of Stage 2, however, a pretrained model still struggles with complex spoken tool protocols and easily loses its native reasoning under a few hundred steps of domain audio gradients. Following a Thinker-first strategy, this chapter covers curing the Voice Tax and the 500-clip low-data fine-tuning ladder (§24.1), `G34` LoRA and modality-isolated MoLoRA routing (§24.2), and multimodal instruction mixing plus clearing up the fatal `labels = -100` misconception (§24.3). It then closes the exact four-line memory ledger on `1×A800` (`80 GiB` VRAM, `sm_80`) verified against `R01 / R02` (§24.4), derives `DPO / ORPO / SimPO / KTO` with acoustic failure modes (§24.5), and adds a compact sidebar on Talker-side acoustic SFT (§24.6).
>
> - **Dual-Track Routing (`Skip-to-Delta`)**: Engineers already familiar with text LoRA and standard DPO/SimPO can skim the low-data ladder in §24.1.1 and jump straight to MoLoRA routing and `G34` ice-breaking in §24.2.2, the `labels = -100` Forward/Backward decoupling and `<|audio_pad|>` silent-deafness trap in §24.3.2, and the `1×A800` `27.1–33.7 GiB` memory ledger in §24.4. Teams preparing to fine-tune right now on a few hundred support calls should start with §24.1.1 and the five-minute troubleshooting checklist in §24.7.
> - **Prerequisite Self-Check (3 Questions)**: (1) Why does unfrozen continual pretraining typically require ~`50%` text replay to hold the bimodal harmonic-mean plateau ([Chapter 23 §23.2.3](23_data-pipelines-omni-pretraining.md#sec-23-2-3))? (2) How does a `cu_seqlens` block-diagonal mask block cross-sample leakage in packed sequences ([Chapter 23 §23.3.1](23_data-pipelines-omni-pretraining.md#sec-23-3-1))? (3) Why must training on a single `1×A800` (`80 GiB` VRAM, `sm_80`) keep `BF16` mixed precision paired with FP32 master weights?
> - **Time Budget**: Voice Tax defenses, `labels = -100` clarity, and single-GPU VRAM ledger **25 min** | Full MoLoRA and four-algorithm offline preference derivations **75 min** | Running `G34`, `R01 / R02`, and `Sim-09 / Sim-21` **35 min**.
> - **Kernels, Recipes, and Interactive Workbenches**: Paired with pure-NumPy kernel [`g34_lora_molora_routing.py`](../codes/kernels/g34_lora_molora_routing.py) (`G34`) and two runnable single-GPU A800 recipes—[`r01_whisper_lora_sft_a800.py`](../codes/recipes/r01_whisper_lora_sft_a800.py) (`R01`) and [`r02_qwen_omni_thinker_sft_a800.py`](../codes/recipes/r02_qwen_omni_thinker_sft_a800.py) (`R02`)—linked to [Sim-21: Packing and Label-Mask Sandbox](../assets/readme/lab/sim21_token_packing_mask_formats.html?tab=labels&lang=en) and [Sim-09: Multi-Domain Mixing and Offline Preference Lab](../assets/readme/lab/sim09_data_mix_replay.html?tab=dpo&lang=en).

Take a `LLaMA-3.1-8B` backbone forged on trillions of text tokens, attach an audio encoder, and run ordinary spoken instruction fine-tuning. The resulting drop in intelligence is startling. On **`VoiceBench` (`arXiv:2410.17196`)**, `LLaMA-Omni`'s instruction-following score (`IFEval`) plunges from `69.53` on text to `14.87` on speech (a **`-54.66 pp`** drop), while safety refusal (`AdvBench`) collapses from `98.08` to `11.35` (**`-86.73 pp`**). On **`VERA` (`arXiv:2509.26542`)**, competition math problems solved at `74.8%` accuracy via typed text plummet to `6.1%` (**`-68.7 pp`**) when spoken aloud. Practitioners call this sharp drop in reasoning and constraint compliance after adding ears the **Voice Tax**.

Worse still, the Voice Tax is routinely magnified by fine-tuning bugs inside engineers' own scripts. Full-parameter tuning a 7B model for 10 epochs on `500` support calls turns it into a brittle template parrot. Deleting `labels = -100` out of fear that it blinds attention forces the model to memorize background noise and user turns. Applying unnormalized DPO to variable-length responses flips the margin sign and crushes natural pauses into rushed robotic speech. This chapter dissects every mechanism, byte of VRAM, and failure trap across multimodal SFT and offline preference alignment.

> **Minimal Operational Metrics Box (full definitions and four audio evaluation rules live in the Vol.5 evaluation chapter)**
>
> - **Separating Dual Voice-Tax Sources**: Never conflate `VoiceBench` (`2410.17196`, instruction and safety drops) with `VERA` (`2509.26542`, spoken reasoning drops); always state exact benchmark and base model. Spoken instruction compliance must verify both content correctness and format adherence (`IFEval-Audio 2505.16774` overall success rate $\mathrm{OSR} = \mathrm{IFR} \land \mathrm{SCR}$).
> - **Single-GPU Fine-Tuning Memory Units (`N7`)**: Account for weights, gradients, optimizer states, and activations strictly in binary `GiB` ($2^{30}\ \mathrm{B}$), explicitly stating whether FP32 Logits peaks and `gradient_checkpointing` are included.
> - **Speed and Sarcasm Release Checks**: Never sign off on `DPO / ORPO / SimPO / KTO` checkpoints from training loss alone; verify pause distributions and semantic rankings on duration-paired utterances and identical-transcript sarcasm clips.

### Core Notation Quick Reference

| Symbol | Meaning and Engineering Intuition | First Appears |
|---|---|---|
| $D_{\mathrm{KL}}(p \,\|\, q),\ p_{\mathrm{ref}},\ p_\theta$ | Asymmetric KL divergence (mode-covering vs. mode-seeking), frozen teacher, and trainable student distribution | §24.1.2 |
| $\mathbf{W}_0,\ \mathbf{A},\ \mathbf{B},\ r,\ \alpha$ | Frozen base matrix, LoRA down/up low-rank adapters, rank, and scaling numerator | §24.2.1 |
| $\mathbb{I}[m \neq \mathrm{txt}],\ \Delta_{\mathrm{blind}}$ | MoLoRA non-text modality routing gate and counterfactual audio-blind dependency gap | §24.2.2 |
| $y_t,\ \mathcal{V}_{\mathrm{sup}},\ \mathrm{ignore\_index}$ | Step-$t$ target token, active supervised position set, and cross-entropy ignore marker `-100` | §24.3.2 |
| $M_{\mathrm{w}},\ M_{\mathrm{opt}},\ M_{\mathrm{act}},\ M_{\mathrm{logits}}$ | Four single-GPU VRAM accounts: weights, grad/optimizer states, checkpointed activations, and FP32 Logits | §24.4.2 |
| $y_w,\ y_l,\ h_\theta,\ \sigma_{\mathrm{sig}}$ | Preferred response, rejected response, log-likelihood ratio, and Sigmoid function | §24.5.1 |
| $\beta_{\mathrm{DPO}},\ \beta_{\mathrm{SimPO}},\ \gamma_{\mathrm{sim}},\ \mathrm{OR}_\theta$ | DPO/SimPO temperature scales, SimPO target margin, and ORPO odds ratio | §24.5.1 |
| $z_0,\ \lambda_D,\ \lambda_U,\ \mathcal{L}_{\mathrm{ms}}$ | KTO stop-gradient baseline, desirable/undesirable prospect weights, and multi-stream acoustic SFT loss | §24.5.4 |

---

<a name="sec-24-1"></a>

## 24.1 Curing the Voice Tax: Low-Data Ladder, Self-Generated Alignment, and Anti-Forgetting Defenses

Whether building a general omni-modal assistant or adapting a vertical customer-service agent on a few hundred recordings, every team faces the exact same challenge: how do you teach new acoustic skills without erasing the backbone's logic, safety boundaries, and instruction discipline?

<a name="sec-24-1-1"></a>

### 24.1.1 Direct Answer to the Top Field Question: Are `500` Support Calls Enough to Fine-Tune?

Field engineers ask this constantly: *"We only have `500` real support recordings—about `1` hour of speech. Is that enough to fine-tune a `7B` omni-modal Thinker, or will it wreck the model?"* The answer depends on **running a zero-training baseline first and bounding parameter freedom strictly via five low-data safeguards**.

**Step 0 is always a zero-training baseline**: Before renting a single GPU, inject your domain glossary into the system prompt, attach hotword contextual biasing in the ASR or Thinker decoder, and pair it with deterministic post-processing rules on your validation set. Step 0 resolves `60%–70%` of jargon misrecognitions and formatting errors with zero risk of weight damage.

When Step 0 genuinely hits a ceiling on regional accents, dense domain acronyms, or specialized acoustic events, `500` double-verified recordings can support safe adaptation under **five 500-clip anti-forgetting rules**. First, **freeze the audio encoder and LLM base permanently**. Second, **train only low-rank LoRA (`r = 8–16`)**, capping trainable weights at `0.3%–1%` of the backbone. Third, **use a conservative learning rate (`5e-5` to `1e-4`) for strictly `1–2 epochs`** to prevent rote memorization. Fourth, **mix general spoken dialogue and text instructions at `1:1` to `1:2`**. Fifth, **run dual validation probes every `50` steps** (domain validation plus general math/instruction regression), stopping immediately if general regression drops by more than **`1.0 pp`**. The ladder below maps corpus scale to production strategy:

| Available Labeled Domain Recordings | Recommended Strategy and Trainable Modules | Replay and Anti-Forgetting Mix | Expected Gains and Primary Risks |
|---|---|---|---|
| **`< 100` clips (`< 15 min`)** | **Do not fine-tune weights**; rely on system prompts, few-shot audio context, and hotword biasing | No replay needed | Zero catastrophic forgetting; forced weight updates almost always overfit severely |
| **`500–2,000` clips (`1–4 h`)** | Frozen encoder + lightweight LoRA (`r = 8–16`), `1–2 epochs`, conservative LR | `1:1–1:2` mix of general speech and text instructions | Strong gains on jargon and output format; watch general regression every 50 steps to stop early |
| **`10,000–50,000` clips (`20–100 h`)** | Unfreeze audio projector + 7-linear-layer LoRA (`r = 32`), `2–3 epochs` | `20%–30%` text reasoning + general multi-task audio | Deep adaptation to heavy accents, mid-utterance repairs, and vertical tool calling |
| **`> 100,000` clips (`> 200 h`)** | Three-stage progressive unlock (projector → LoRA/full → offline preference / online RL) | Lock `45%–55%` text replay during full tuning (Chapter 23) | Reshapes domain auditory reasoning ceiling; requires full probe suites and rollback gating |

![Figure 24-1: Multimodal anti-forgetting SFT label masking, MoLoRA parameter isolation, and DPO / SimPO / KTO offline preference stack](../figures_en/svg/svg_arch_ch12_sft_dpo_simpo_stack.svg)

*Figure 24-1 surveys the chapter stack: the left branch shields language intelligence via `labels = -100` masking, MoLoRA routing, and text replay; the right branch takes the SFT policy into DPO, SimPO, ORPO, or KTO depending on preference data format.*

<a name="sec-24-1-2"></a>

### 24.1.2 Asymmetric KL Divergence, Self-Generated Alignment (`DeSTA2.5-Audio`), and Three-Stage Unlocking

Curing the Voice Tax mathematically starts with a crucial asymmetry: **Forward KL and Reverse KL sculpt probability distributions in opposite directions**. Let $p_{\mathrm{ref}}$ denote the frozen text teacher's next-token distribution and $p_\theta$ denote the trainable audio student's distribution over vocabulary $\mathcal{V}$:

$$
D_{\mathrm{KL}}(p_{\mathrm{ref}} \,\|\, p_\theta) = \sum_{v \in \mathcal{V}} p_{\mathrm{ref}}(v) \ln\frac{p_{\mathrm{ref}}(v)}{p_\theta(v)} \ge 0, \qquad
D_{\mathrm{KL}}(p_\theta \,\|\, p_{\mathrm{ref}}) = \sum_{v \in \mathcal{V}} p_\theta(v) \ln\frac{p_\theta(v)}{p_{\mathrm{ref}}(v)} \ge 0
\tag{24-1}
$$

Here, $\mathcal{V}$ denotes the output vocabulary, $p_{\mathrm{ref}}(v)$ and $p_\theta(v)$ represent teacher and student probabilities for token $v$, and non-negativity holds by Gibbs' inequality with equality if and only if $p_\theta \equiv p_{\mathrm{ref}}$.

**Mode-covering vs. mode-seeking intuition**: Suppose the teacher places probability `[0.5, 0.5]` on two equally good spoken phrasings. Under **Forward KL** $D_{\mathrm{KL}}(p_{\mathrm{ref}} \,\|\, p_\theta)$, if the student lets $p_\theta(v) \to 0$ on either valid peak, $0.5 \ln(0.5 / 0) \to +\infty$ explodes, forcing the student to cover every teacher mode (**mean-seeking / mode-covering**). Under **Reverse KL** $D_{\mathrm{KL}}(p_\theta \,\|\, p_{\mathrm{ref}})$, putting `[1.0, 0.0]` on a single peak incurs $0 \cdot \ln(0 / 0.5) = 0$ on the dropped mode and costs only $\ln 2 \approx 0.693\ \mathrm{nats}$ (**mode-seeking**). Cross-modal anti-forgetting distillation therefore selects **Forward KL** so the audio pathway reproduces the text backbone's full calibrated breadth instead of collapsing onto narrow hard labels.

Standard multimodal SFT triggers severe Voice Tax largely because **external human-written labels clash with the base LLM's native phrasing distribution**. Hard cross-entropy overwrites the finely calibrated soft logits of the language brain. **DeSTA2.5-Audio (`arXiv:2507.02768`)** sidesteps this via **Self-Generated Cross-Modal Alignment**: feed transcripts and acoustic metadata into the frozen text LLM itself to obtain its own native soft distribution $p_{\mathrm{ref}}(\cdot \mid \mathbf{X}_t, y_{<i})$, then train the audio branch to match that soft target under Forward KL plus a modality-dropout regularizer:

$$
\mathcal{L}_{\mathrm{align}}(\theta)
= \frac{1}{L}\sum_{i=1}^{L} D_{\mathrm{KL}}\!\left(p_{\mathrm{ref}}\!\left(\cdot \mid \mathbf{X}_t, y_{<i}\right) \,\Big\|\, p_\theta\!\left(\cdot \mid \mathbf{X}_a, y_{<i}\right)\right)
+ \lambda_{\mathrm{drop}}\,\mathcal{L}_{\mathrm{ModDrop}}(\theta)
\tag{24-2}
$$

Here, $\mathbf{X}_t$ and $\mathbf{X}_a$ denote text metadata embeddings and raw audio features for the same clip, $y_{<i}$ is the generated prefix, $L$ denotes answer length, $\lambda_{\mathrm{drop}} \ge 0$ weights modality dropout, and $\mathcal{L}_{\mathrm{ModDrop}}$ randomly masks text hints so the student genuinely relies on acoustic cues.

> **Quick arithmetic check on why soft distillation preserves intelligence**: Over three weather answers `["sunny", "cloudy", "rainy"]`, suppose the frozen text base predicts `[0.7, 0.2, 0.1]` while the audio student outputs `[0.5, 0.3, 0.2]`. Forward KL evaluates to $0.7\ln(0.7/0.5) + 0.2\ln(0.2/0.3) + 0.1\ln(0.1/0.2) \approx 0.2355 - 0.0811 - 0.0693 = \mathbf{0.085\ nats}$. A traditional one-hot hard label `[1, 0, 0]` would smash `"sunny"` toward `1.0` and crush valid runner-ups `"cloudy"` and `"rainy"` toward `0`, eroding calibration. Forward KL aligns the ears directly to the brain's own soft distribution. Using only general audio descriptions and self-generated alignment, **DeSTA2.5-Audio** slashes post-alignment instruction degradation (Voice Tax) to just **`-3.57%`**, outperforming costly external QA datasets.

![Figure 24-2: Original DeSTA2.5-Audio self-generated cross-modal alignment architecture (Source: Lu et al., 2025, arXiv:2507.02768, Fig. 2, License: CC BY 4.0)](../figures/papers/tier1/PF-69.png)

*Figure 24-2 shows how DeSTA2.5-Audio prompts the frozen text LLM with audio metadata to synthesize native targets, then maps live audio features through a Q-Former/projector into that exact output distribution, bypassing style-clash forgetting.*

Production SFT pairs **three-stage progressive unlocking** with **three mandatory regression probes** (full-parameter text-replay ODE dynamics live in [Chapter 23 §23.2.3](23_data-pipelines-omni-pretraining.md#sec-23-2-3)):

| Progressive Stage | Unfrozen Modules and Scope | Recommended LR and Replay | Mandatory Regression Probes and Stop Gate |
|---|---|---|---|
| **Stage 1 · Projection Alignment** | Cross-modal projector only (encoder and LLM frozen) | `2e-4–5e-4`; no text replay needed | Probe A: sound events and short ASR converge; text baseline guarantees `0.0 pp` zero drift |
| **Stage 2 · Modality-Isolated SFT** | Keep LLM frozen; attach `MoLoRA` or Forward-KL self-distillation | `5e-5–2e-4`; mix `15%–25%` general speech | Probe B: `IFEval-Audio` `OSR` climbs steadily while text math/code drops `<= 0.5 pp` |
| **Stage 3 · Deep Reasoning Light Unfreeze** | Only when data `> 100k` clips: light full unfreeze or high-rank LoRA | `1e-5–3e-5`; **lock `45%–55%` text replay** | Probe C: sarcasm/repair gains `>= +5 pp` while text regression stays strictly `<= 1.0 pp` |

The benchmark table below compares all five complementary anti-forgetting defenses on the companion linear anti-forgetting probe (see Vol.7 workbook `ex24`, text initial baseline `100.0%`):

| Anti-Forgetting Defense (Companion Linear Probe Measurement) | Text Retention | Audio Accuracy | Selection Guide and Prerequisites |
|---|---:|---:|---|
| Naive full-parameter SFT (no defense) | `67.5%` | `79.4%` | Heaviest Voice Tax; never deploy bare full SFT |
| **Defense 1 · MoLoRA Frozen Text Backbone** (`Phi-4-Multimodal 2503.01743`) | **`100.0%`** | `73.8%` | First choice under strict zero-text-drift SLA |
| **Defense 2 · SALMONN 12-Step Activation Tuning** (`2310.13289`) | `76.9%` | `74.4%` | Rescues emergent cross-modal skills suppressed by short ASR tuning |
| **Defense 3 · Self-Generated Forward-KL Distillation** (`DeSTA2.5 / DiVA 2410.02678`) | **`100.0%`** | **`84.4%`** | Pairs ultra-low Voice Tax with top auditory transfer accuracy |
| **Defense 4 · `50%` Pure-Text Replay** ([Chapter 23 §23.2.3](23_data-pipelines-omni-pretraining.md#sec-23-2-3)) | `84.4%` | `68.1%` | Minimum replay floor when full unfreezing is required for deep reasoning |
| **Defense 5 · Thinker–Talker Gradient Isolation** (`Qwen2.5/3-Omni`) | Zero back-wash | High vocal fidelity | Architectural standard for end-to-end spoken dialogue systems |

![Figure 24-3: Text-replay forgetting Pareto knee and architectural placement of the five anti-forgetting defenses](../figures_en/svg/svg_ch12_replay_ode_knee.svg)

*Figure 24-3 (left) reviews the full-SFT text-replay Pareto knee ($\rho_{\mathrm{txt}} \approx 0.55$) and low-replay collapse; on the right, each of the five defenses maps onto its exact intervention site across projector, low-rank bypass, loss, batching, and dual-brain isolation.*

---

<a name="sec-24-2"></a>

## 24.2 Parameter-Efficient Fine-Tuning: `G34` Low-Rank LoRA and Modality-Isolated MoLoRA Routing

When a team needs to fine-tune a 7B–30B omni-modal Thinker on a single `1×A800` (`80 GiB` VRAM) while blocking audio gradients from ever touching text circuits, **Low-Rank Adaptation (LoRA, Hu et al., 2022)** and its multimodal extension **Modality-Gated LoRA (MoLoRA, exemplified by `Phi-4-Multimodal 2503.01743`)** offer the cleanest algebraic barrier.

<a name="sec-24-2-1"></a>

### 24.2.1 LoRA Low-Rank Decomposition, $\alpha/r$ Scaling, and Asymmetric Zero-Initialization Ice-Breaking

Full fine-tuning of a $d_{\mathrm{out}} \times d_{\mathrm{in}}$ linear projection $\mathbf{W}_0$ (say `3584 × 3584` inside a 7B model) stores gradients and FP32 AdamW moments for every entry while directly overwriting pretrained text subspaces. LoRA freezes $\mathbf{W}_0$ and adds a slim low-rank branch $\mathbf{A} \in \mathbb{R}^{r \times d_{\mathrm{in}}}$ and $\mathbf{B} \in \mathbb{R}^{d_{\mathrm{out}} \times r}$ with $r \ll \min(d_{\mathrm{in}}, d_{\mathrm{out}})$ (`r = 8, 16, 32`), scaled by $\alpha / r$:

$$
\mathbf{h} = \mathbf{W}_0 \mathbf{x} + \frac{\alpha}{r}\,\mathbf{B}\mathbf{A}\mathbf{x}, \qquad
\rho_{\mathrm{param}} = \frac{r(d_{\mathrm{in}} + d_{\mathrm{out}})}{d_{\mathrm{in}}\, d_{\mathrm{out}}}
\tag{24-3}
$$

Here, $\mathbf{x} \in \mathbb{R}^{d_{\mathrm{in}}}$ denotes the layer input, $\mathbf{W}_0$ is the frozen base weight, $\mathbf{A}$ and $\mathbf{B}$ represent trainable down- and up-projection matrices, $r$ is the adapter rank, $\alpha$ is the scaling hyperparameter, and $\rho_{\mathrm{param}}$ denotes trainable parameter ratio. For $d_{\mathrm{in}} = d_{\mathrm{out}} = 4096$ and $r = 32$, trainable parameters shrink to $(32 \times 8192) / 4096^2 = \mathbf{1.56\%}$, cutting optimizer and gradient VRAM by nearly two orders of magnitude.

**Core interview and debugging mechanism: why initialize $\mathbf{B}_0 = \mathbf{0}$ and $\mathbf{A}_0 \neq \mathbf{0}$, rather than zeroing both?**

1. **Why must one matrix start at zero?** Setting $\Delta\mathbf{h}_0 = \frac{\alpha}{r}\mathbf{B}_0\mathbf{A}_0\mathbf{x} \equiv \mathbf{0}$ guarantees lossless step-0 continuity from the pretrained model, preventing random noise from disrupting attention on the first step.
2. **Why can both $\mathbf{A}_0$ and $\mathbf{B}_0$ not be zero?** By the chain rule with upstream gradient $\mathbf{g} = \partial\mathcal{L}/\partial\mathbf{h}$, we have $\frac{\partial\mathcal{L}}{\partial\mathbf{B}} = \frac{\alpha}{r}\mathbf{g}(\mathbf{A}\mathbf{x})^\top$ and $\frac{\partial\mathcal{L}}{\partial\mathbf{A}} = \frac{\alpha}{r}(\mathbf{B}^\top\mathbf{g})\mathbf{x}^\top$. If both matrices start at zero, both gradients stay identically `0` forever, locking the adapter at a dead saddle point.
3. **Two-step asymmetric ice-breaking**: Initialize $\mathbf{B}_0 = \mathbf{0}$ and draw $\mathbf{A}_0$ from random Gaussian noise. Step `0` causes zero forward perturbation; in backward, $\partial\mathcal{L}/\partial\mathbf{A}_0 = \mathbf{0}$, yet $\mathbf{A}_0\mathbf{x} \neq \mathbf{0}$ drives a non-zero update to $\mathbf{B}_1 \neq \mathbf{0}$. On step `1`, non-zero $\mathbf{B}_1^\top\mathbf{g}$ immediately unlocks $\mathbf{A}$.

<a name="sec-24-2-2"></a>

### 24.2.2 Modality-Isolated MoLoRA Routing and `G34` Live Verification

Standard LoRA still carries one vulnerability: sharing $(\mathbf{A}, \mathbf{B})$ across text and audio tokens lets high-entropy audio gradients pull text output distributions off center. **MoLoRA** introduces a hard per-token modality gate $g_i = \mathbb{I}[m_i \neq \mathrm{txt}] \in \{0, 1\}$ in the forward pass—activating the adapter exclusively for non-text tokens while routing text tokens purely through frozen $\mathbf{W}_0$:

$$
\begin{aligned}
\mathbf{h}_i &= \mathbf{W}_0 \mathbf{x}_i + \mathbb{I}[m_i \neq \mathrm{txt}]\,\frac{\alpha}{r}\,\mathbf{B}\mathbf{A}\mathbf{x}_i, \\
\frac{\partial\mathcal{L}}{\partial\mathbf{B}} &= \frac{\alpha}{r}\sum_{i:\, m_i \neq \mathrm{txt}} \mathbf{g}_i\,(\mathbf{A}\mathbf{x}_i)^\top, \qquad
\frac{\partial\mathcal{L}}{\partial\mathbf{A}} = \frac{\alpha}{r}\sum_{i:\, m_i \neq \mathrm{txt}} (\mathbf{B}^\top \mathbf{g}_i)\,\mathbf{x}_i^\top
\end{aligned}
\tag{24-4}
$$

Here, $m_i$ denotes the modality of token $i$, $\mathbb{I}[m_i \neq \mathrm{txt}]$ represents the non-text routing gate, and $\mathbf{g}_i = \partial\mathcal{L}/\partial\mathbf{h}_i$ is the upstream loss gradient at position $i$. Eq. `(24-4)` gives two exact algebraic guarantees: text tokens incur **zero forward drift (`0%`)**, and only non-text gradients accumulate into $(\mathbf{A}, \mathbf{B})$. Meanwhile, if conventional LoRA overfits short ASR captions and suppresses long reasoning, **SALMONN (`2310.13289`) Activation Tuning** provides a quick fix: temporarily boost inference scaling $\alpha/r$ to ~`2.0` to generate long self-responses, then fine-tune for `12` steps to lift the short-answer suppression permanently.

**Live verification with `codes/kernels/g34_lora_molora_routing.py`**: Running `.venv/bin/python codes/kernels/g34_lora_molora_routing.py` tests a hand-checkable setup ($d = 2, r = 1, \alpha = 2$, $\alpha/r = 2.0$, $\mathbf{B}_0 = [0, 0]^\top$, $\mathbf{A}_0 = [1, -1]$) on one text token `[2, 1]` and one audio token `[3, 1]`, matching analytical math to the last digit:

- **Step `0` zero perturbation and ice-breaking**: Audio projection yields $u_1 = \mathbf{A}_0\mathbf{x}_1 = 3 - 1 = 2$; forward delta norm `step0_delta_h_norm = 0.0`; backward `step0_grad_A_norm = 0.0`; meanwhile $\mathbf{B}$ receives $\partial\mathcal{L}/\partial\mathbf{B} = 2 \times [1, -2]^\top \times 2 = [4, -8]^\top$ with norm $\sqrt{80} \approx \mathbf{8.944}$.
- **Step `1` unlock and zero text drift**: Updating with `lr = 0.1` produces $\mathbf{B}_1 = [-0.4, 0.8]^\top$, unlocking $\mathbf{A}$ on step `1` with gradient norm **`12.649`** ($\sqrt{160}$). Throughout every update, the gated text token's maximum drift `step1_text_max_drift` remains identically **`0.0`**.

![Figure 24-4: Multimodal SFT MoLoRA modality routing, labels=-100 Forward/Backward decoupling, and four offline preference algorithms](../figures_en/svg/svg_v3_v4_02_sft_molora_mask_dpo.svg)

*Figure 24-4 ties four chapter pillars into one map: top-left splits `labels = -100` from Forward attention, bottom-left depicts `G34` MoLoRA gating, top-right contrasts `DPO / ORPO / SimPO / KTO`, and bottom-right closes the single-GPU `1×A800` SFT memory budget.*

---

<a name="sec-24-3"></a>

## 24.3 Multimodal Instruction Mixing, Counterfactual Filtering, and Clearing Up `labels = -100`

With parameter isolation in place, the next hurdle is curating multimodal SFT instructions and writing bug-free loss masks. Two quiet mistakes routinely produce fast-dropping training loss alongside deaf models: **text-shortcut pseudo-CoT** and **misunderstanding how `labels = -100` works**.

<a name="sec-24-3-1"></a>

### 24.3.1 Seven-Dimension Thinker Instruction Ratio and Counterfactual Audio-Blind Filter

When `80%` of an SFT mixture asks "transcribe this audio," a 7B Thinker degrades into an expensive ASR box—repeating words verbatim even when asked whether a speaker sounded sincere or sarcastic. Balanced general Thinker SFT maintains a seven-dimension mix, capping pure ASR strictly at **`<= 25%`** while holding at least `20%–30%` text reasoning replay:

| Instruction Dimension | Target Share | Primary Objective and Anti-Collapse Guardrail |
|---|---:|---|
| **1. ASR and Noise-Robust Transcription** | `15%–20%` | Anchors word-level hearing; **strict cap `<= 25%`** to prevent transcription parrot collapse |
| **2. Soundscape Events and Music Understanding** | `15%–20%` | Covers alarms, animals, instruments, tempo, and multi-event timing |
| **3. Paralinguistics, Accents, and Sarcasm** | `10%–12%` | Distinguishes identical transcripts spoken with opposite intent |
| **4. Audio-CoT and Direct-Answer Mix (`1:1`)** | `10%–15%` | Uses `CoTA` (`2503.02318`) four-stage reasoning paired with `50%` empty `<think></think>` to control TTFT |
| **5. Multi-Turn Repairs and Honest Refusal** | `15%–18%` | Covers mid-sentence self-corrections, coreference, and low-SNR / false-premise refusal (`HalluAudio 2604.19300`) |
| **6. Voice-to-Tool Calling** | `10%–12%` | Extracts strict JSON arguments from noisy speech with masked `role: tool` returns |
| **7. Text Reasoning and Format Replay** | `20%–30%` | Preserves math, coding, and formatting compliance (lift to `33%–50%` under large-LR full tuning) |

For dimension-4 Audio-CoT data, always enforce a **Counterfactual Audio-Blind Filter**. Many synthetic rationales sound plausible yet can be guessed purely from the text prompt without hearing a single sample. Define **net acoustic dependency $\Delta_{\mathrm{blind}}$** as answer probability with real audio minus answer probability with zeroed silence:

$$
\Delta_{\mathrm{blind}}(\mathbf{X}_a, q, y^*) = P_{\mathrm{ref}}\!\left(y^* \mid \mathbf{X}_a, q\right) - P_{\mathrm{ref}}\!\left(y^* \mid \mathbf{0}, q\right)
\tag{24-5}
$$

Here, $\mathbf{X}_a$ denotes real acoustic features, $\mathbf{0}$ is a zeroed silent placeholder, $q$ represents the text prompt, $y^*$ is the ground-truth answer, and $P_{\mathrm{ref}}$ is the reference model's answer probability. Any sample with $\Delta_{\mathrm{blind}} < 0.25$ is solvable via text shortcuts alone and must be dropped or rewritten so Thinker attention stays grounded in acoustic evidence.

<a name="sec-24-3-2"></a>

### 24.3.2 Clearing Up the Fatal Misconception: `labels = -100` Masks Cross-Entropy Loss Only, Never Self-Attention

One widespread misunderstanding ruins countless multimodal SFT runs. Seeing `labels = -100` assigned to system prompts, user turns, and `<|audio_pad|>` tokens, beginners worry that "the model is blindfolded during forward propagation and cannot hear the audio." They remove `-100`, immediately forcing the model to memorize background noise, user stutters, and arbitrary API payloads.

**Set the record straight: forward attention visibility (`attention_mask`) and backward loss masking (`labels = -100`) are two completely orthogonal circuits.**

- **Forward pass (governed solely by `attention_mask` and causal masking)**: Self-attention never inspects `labels`. As long as `attention_mask = 1` and $j \le i$ (within `cu_seqlens` blocks), every assistant reply token **attends fully to the entire system prompt, every `<|audio_pad|>` audio frame, the user's speech, and prior tool JSON outputs**.
- **Backward pass (governed by `labels != -100`)**: PyTorch cross-entropy skips `ignore_index = -100`. Letting $\mathcal{V}_{\mathrm{sup}} = \{t : y_t \neq -100\}$ be the active supervised set, total loss and per-position logit gradients are:

$$
\mathcal{L}_{\mathrm{SFT}}(\theta) = -\frac{1}{\lvert \mathcal{V}_{\mathrm{sup}} \rvert}\sum_{t \in \mathcal{V}_{\mathrm{sup}}} \ln\frac{\exp(z_{t, y_t})}{\sum_{v=1}^{V}\exp(z_{t, v})}, \qquad
\frac{\partial \mathcal{L}_{\mathrm{SFT}}}{\partial z_{t, v}} = \begin{cases}
\dfrac{p_{t, v} - \mathbb{I}[v = y_t]}{\lvert \mathcal{V}_{\mathrm{sup}} \rvert}, & t \in \mathcal{V}_{\mathrm{sup}}, \\
0, & y_t = -100
\end{cases}
\tag{24-6}
$$

Here, $z_{t, v}$ denotes the vocabulary logit at position $t$ and index $v$, $p_{t, v} = \operatorname{softmax}(\mathbf{z}_t)_v$ is predicted probability, and $y_t$ represents the target token ID.

Trace both gradient paths carefully. At any audio input slot with `y_t = -100`, **its own output-head logit gradient is strictly `0`**. The model is never punished for failing to predict audio placeholders or random external tool IDs. **However**, prediction errors from the assistant's reply tokens ($t \in \mathcal{V}_{\mathrm{sup}}$) still flow backward unimpeded through every Attention Key/Value projection and residual skip connection into all attended audio positions, continuously training the audio projector and LoRA weights!

The multi-turn noisy bank-transfer example below maps exact `attention_mask` and `labels` settings across every segment:

```json
{"messages": [
  {"role": "system",    "content": "You are a careful voice finance assistant; verify balance via tool before confirming."},
  {"role": "user",      "audio": "cafe_transfer_edit.wav", "content": "<|audio_pad|>Transfer five hundred to Alice... wait no, three hundred."},
  {"role": "assistant", "tool_calls": [{"name": "check_balance", "arguments": {"payee": "Alice", "amount": 300}}]},
  {"role": "tool",      "content": "{\"balance\": 1280.50, \"daily_limit_ok\": true}"},
  {"role": "assistant", "content": "Your balance is sufficient. Confirm transferring three hundred dollars to Alice?"}
]}
```

| Sequence Segment | Forward `attention_mask` | `labels` Setting | Backward Gradient Flow and Rationale |
|---|---|---|---|
| **System Prompt** | `1` (fully attended downstream) | All `-100` | Zero self-loss; avoids wasting capacity memorizing static prompt boilerplate |
| **User `<|audio_pad|>` and Speech** | `1` (assistant hears repair to `300` and cafe noise) | All `-100` | Zero own-logit gradient; assistant error flows back via Attention K/V to train projector and LoRA |
| **Assistant Tool-Call JSON** | `1` (causally sees prior turns) | **True Token IDs** | **Supervised**: teaches exact extraction of corrected `amount=300` and valid JSON syntax |
| **`role: tool` External JSON Return** | `1` (next turn reads `1280.50` and `true`) | **Must be all `-100`** | External database outputs are unpredictable; unmasked tool turns teach models to fabricate balances! |
| **Assistant Final Spoken Reply** | `1` (integrates audio and tool state) | **True Token IDs** | **Supervised**: teaches natural, safe, Markdown-free spoken confirmation |

**`G34` kernel check and silent-deafness placeholder trap**:

- Running `masked_ce_loss_grad` inside `G34` on length-4, vocab-3 logits with labels `[-100, -100, 2, 0]` confirms `masked_ce_loss = 0.4205` while the masked prefix gradient norm `ignored_grad_norm` equals **`0.0`** exactly.
- **Cross-generation placeholder ID red line**: `Qwen2.5-Omni` maps audio slots to token ID **`151646`** (`<|AUDIO|>`), whereas `Qwen3-Omni` switches to **`151675`** (`<|audio_pad|>`), verified in `R02` below (§24.4). Reusing an outdated template causes the tokenizer to miss the special ID, silently dropping every audio feature with zero runtime errors. Always assert `total_audio_pad_tokens > 0` and `audio_pad_masked_with_neg100 == True` on step 0.

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim21_token_packing_mask_formats.html?embed=1&amp;tab=labels&amp;lang=en" data-sim-title="Sim-21 Interactive Micro-Simulator: Orthogonal Separation of labels=-100 and Causal Self-Attention">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Micro-Simulator: Sim-21 labels = -100 Loss Mask vs. Causal Self-Attention Sandbox (default: labels tab)
      <span class="sim-embed-sub">Inspect Forward attention visibility alongside Backward cross-entropy switches token by token to see how audio and tool segments stay fully attended with zero self-loss</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Expand Interactive Micro-Simulator</button>
      <a class="btn-link" href="../assets/readme/lab/sim21_token_packing_mask_formats.html?tab=labels&amp;lang=en" target="_blank" rel="noopener">Open Fullscreen</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

---

<a name="sec-24-4"></a>

## 24.4 Single-GPU `1×A800` (`80 GiB` VRAM, `sm_80`) Exact Memory Accounting and `R01 / R02` Verification

Teams launching multimodal SFT on an `80 GiB` GPU are often stunned when a `7B` model whose weights barely take `15–16 GiB` crashes with `CUDA OOM` at `Batch Size = 2`. This section balances all four VRAM lines byte-for-byte on `1×A800` (`80 GiB` VRAM, `sm_80`) and checks them directly against both bundled recipes' `--mode dry-run` outputs.

<a name="sec-24-4-1"></a>

### 24.4.1 `sm_80` Precision Guardrails and `Liger Kernel` Chunked Fused Cross-Entropy

First lock the hardware contract: **`1×A800` (`80 GiB` VRAM) uses Ampere (`sm_80`, host baseline `CUDA 12.4`)**, so fine-tuning runs strictly in **`BF16` mixed precision with FP32 AdamW master weights**. Never force native `FP8` Tensor Cores on `sm_80` (Ampere has no native FP8 hardware; forcing it triggers slow emulation or crashes) and never install `cu130` wheels over CUDA 12.4. Native FP8 targets `RTX 4090 / H100 (sm_89 / sm_90)`, and native NVFP4 targets `Blackwell (sm_120)`.

Second, expose the **hidden VRAM bomb of single-GPU SFT: large-vocabulary FP32 Logits peaks**. `Qwen2.5 / Qwen3` carry a massive vocabulary of $V = 152{,}064$. Even at a single packed step of $N_{\mathrm{pack}} = 4{,}096$ tokens (`B = 1, L = 4096` or `B = 2, L = 2048`), materializing one FP32 Logits tensor `(4096, 152064)` eats $4096 \times 152064 \times 4 / 2^{30} = \mathbf{2.32\ GiB}$. At `B = 2, L = 4096` (`8,192` tokens), a single tensor jumps to **`4.64 GiB`**, and concurrent forward-plus-backward buffers spike to **`9.28 GiB`**!

**`Liger Kernel` Fused Linear Cross-Entropy** defuses this bomb cleanly. Instead of ever allocating `(N_pack, V)` in HBM, it slices final hidden states $\mathbf{H} \in \mathbb{R}^{N_{\mathrm{pack}} \times d}$ into token chunks (e.g., `1,024` tokens each), computes `logits_c = H_c @ W_lm^T` inside Triton, evaluates online `logsumexp` loss over `labels_c != -100`, immediately backpropagates `dH_c` while accumulating `dW_lm`, and reuses that tiny scratch buffer—crushing Logits peak VRAM from `4.6–9.3 GiB` down to **`< 1.0 GiB`**.

<a name="sec-24-4-2"></a>

### 24.4.2 Closed Four-Account VRAM Equation and `R01 / R02` Live Verification

Under BF16 LoRA/projector fine-tuning with gradient checkpointing and `varlen` packing on `1×A800` (`80 GiB` VRAM), peak memory closes across four primary accounts plus CUDA allocator overhead:

$$
M_{\mathrm{peak}} = \underbrace{\frac{2\,P_{\mathrm{base}}}{2^{30}}}_{M_{\mathrm{w}}} + \underbrace{\frac{16\,P_{\mathrm{train}}}{2^{30}}}_{M_{\mathrm{opt}}} + \underbrace{M_{\mathrm{act}}^{\mathrm{ckpt}}(N_{\mathrm{pack}})}_{M_{\mathrm{act}}} + \underbrace{M_{\mathrm{logits}}(N_{\mathrm{pack}}, V)}_{M_{\mathrm{logits}}} + M_{\mathrm{cuda}}
\tag{24-7}
$$

Here, $P_{\mathrm{base}}$ denotes loaded base parameters (`2 B` each in BF16), $P_{\mathrm{train}}$ represents trainable LoRA and projector parameters (`16 B` each across `2 B` BF16 grad, `4 B` FP32 master weight, `8 B` FP32 AdamW moments, and `2 B` working copy), $M_{\mathrm{act}}^{\mathrm{ckpt}}$ is checkpointed activation memory, $M_{\mathrm{logits}}$ denotes transient FP32 Logits memory, and $M_{\mathrm{cuda}}$ covers FlashAttention workspaces and PyTorch caching (`1.6–3.5 GiB`).

Running both bundled `1×A800` (`80 GiB` VRAM, `sm_80`, `CUDA 12.4`, `BF16`) scripts—[`codes/recipes/r01_whisper_lora_sft_a800.py`](../codes/recipes/r01_whisper_lora_sft_a800.py) and [`codes/recipes/r02_qwen_omni_thinker_sft_a800.py`](../codes/recipes/r02_qwen_omni_thinker_sft_a800.py) under `--mode dry-run` on CPU—aligns every line item against the frozen-encoder LoRA envelope:

| VRAM Account and Key Metrics | **`R01` · `Whisper-Large-v3-Turbo`** (live: `r=16`, `B_micro=16, 30 s`) | **`R02` · `Qwen2.5-Omni-7B Thinker`** (live: `r=32` + projector, `4096 tok`) | **Frozen-Encoder LoRA Baseline** (`Qwen2.5-Omni-7B`, `r=32`, `B=2×4096`) | **`R02` · `Qwen3-Omni-30B-A3B`** (live MoE: `r=32`, `4096 tok`) |
|---|---:|---:|---:|---:|
| **Base / Trainable Params** | `807.72M` / `6.554M` (`0.811%`) | `8.9B` / `183.24M` | `8.2B` / `80.74M` | `31.0B` / `127.27M` |
| **1. Base + LoRA Weights (BF16)** | `1.516 GiB` | `16.578 GiB` | `15.3 GiB` | `57.742 GiB` |
| **2. Gradients + FP32 AdamW** | `0.098 GiB` | `2.730 GiB` | `1.2 GiB` | `1.896 GiB` |
| **3. Checkpointed Activations** | `2.041 GiB` (incl. decoder logits) | `1.631 GiB` | `2.46–4.4 GiB` | `1.056 GiB` |
| **4. FP32 Logits + Loss Peak** | Merged above | `4.641 GiB` | `4.6–9.3 GiB` (`< 1.0` w/ Liger) | `4.641 GiB` |
| **5. CUDA Context and Allocator** | `1.600 GiB` | `3.400 GiB` | `3.5 GiB` | `3.400 GiB` |
| **Single-GPU Peak (`80 GiB` Cap)** | **`5.255 GiB`** (ample margin) | **`28.98 GiB`** (inside `27.1–33.7`) | **`27.1–33.7 GiB`** | **`68.73 GiB`** (still fits 1 GPU) |

**Exact contract audit of `R01` and `R02` dry-run outputs**:

1. **`R01` (`Whisper-Large-v3-Turbo` single-GPU SFT)**: Pairs a 32-layer encoder and 4-layer decoder on full `30 s` Mel inputs `[16, 128, 3000]`, stride-2 downsampled to `50 Hz` hidden states `[16, 1500, 1280]`. The run verifies `0.0` step-0 LoRA delta, `-100` masking on the 4-token prompt prefix, `703` steps/epoch (`2,109` total over 3 epochs on `100 h` at global batch `64 = 16 × 4`), and **`5.255 GiB`** total VRAM.
2. **`R02` (`Qwen2.5/3-Omni` Thinker `varlen` packing and `labels = -100`)**: Packs four clips `[2.4, 6.0, 14.8, 3.2] s` (`25 Hz` frames plus prompt/reply lengths `[102, 220, 482, 132]`) into `cu_seqlens = [0, 102, 322, 804, 936]` (`936` total tokens), dropping padding waste from **`51.45%`** to **`0.0%`**. All **`660`** `<|audio_pad|>` tokens (`151646` on `Qwen2.5-Omni`, `151675` on `Qwen3-Omni`) mask `100%` to `-100`, leaving exactly `200` assistant tokens supervised, with zeroed RoPE starts and `cross_sample_leakage = 0`. Peak VRAM closes at **`28.98 GiB`** on `Qwen2.5-Omni-7B` (firmly inside the **`27.1–33.7 GiB`** envelope, leaving `51 GiB` headroom). Even `Qwen3-Omni-30B-A3B` fits on one `80 GiB` card at **`68.73 GiB`** with `ENABLE_AUDIO_OUTPUT=0` unloading Talker weights.

**Framework choice and five-step OOM triage**: Between `ms-swift` and `HuggingFace TRL`, `ms-swift` ships native `Qwen2.5/3-Omni` templates, `--use_liger_kernel true`, and `--padding_free true` for fast industrial launch. Teams choosing `TRL` (`SFTTrainer / DPOTrainer`) must add three audio safeguards. First, write a custom `AudioDataCollator` that retains `input_features` and `feature_attention_mask`. Second, rely on `TRL >= 0.12` `num_items_in_batch` global token normalization under gradient accumulation so short and long micro-batches do not skew gradients. Third, re-attach frozen Talker shards into the merged export directory if spoken output is required after `ENABLE_AUDIO_OUTPUT=0` Thinker LoRA merging.

If an unexpected OOM hits mid-run, step through a five-point binary triage. First, set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` to curb variable-length fragmentation. Second, enable `Liger Kernel` fused CE to eliminate the Logits spike. Third, enable `gradient_checkpointing` (`use_reentrant=False`) and cap `max_audio_seconds` against outlier clips. Fourth, verify `ENABLE_AUDIO_OUTPUT=0`, drop `micro_batch_size` to `1`, and raise accumulation. Fifth, for ultra-long contexts, transition to Chapter 23 §23.3.2 `FSDP2` and `USP`.

---

<a name="sec-24-5"></a>

## 24.5 Four Offline Preference Optimization Algorithms and Acoustic Counterexamples: `DPO`, `ORPO`, `SimPO`, and `KTO`

SFT teaches an omni-modal assistant how to format answers, yet autoregressive decoding remains vulnerable to **exposure bias**. During training, every step sees gold human prefixes; at inference time, one misheard syllable cascades into hallucination, wrong answers, or bloated written prose. Offline preference optimization widens the probability gap between good and bad answers directly from static logs—without deploying online rollout clusters or live judges.

Throughout this section, let $x = (\mathbf{X}_a, q)$ denote multimodal input, $y_w$ (length $\lvert y_w \rvert$) the winning response, $y_l$ (length $\lvert y_l \rvert$) the losing response, $h_\theta(x, y) \triangleq \ln\frac{\pi_\theta(y \mid x)}{\pi_{\mathrm{ref}}(y \mid x)}$ the log-likelihood ratio against the reference policy, and $\sigma_{\mathrm{sig}}(u) = (1 + e^{-u})^{-1}$ the Sigmoid function (kept distinct from group reward standard deviation $\sigma_R$).

<a name="sec-24-5-1"></a>

### 24.5.1 `DPO` (+ NLL Anchor): Implicit Reward Cancellation, Likelihood Displacement, and the Long-Speech Sign Flip

**Direct Preference Optimization (DPO, Rafailov et al., `arXiv:2305.18290`)** collapses KL-regularized reinforcement learning into closed-form ranking cross-entropy. Writing the KL-optimal Gibbs policy $\pi^*(y \mid x) = \frac{1}{Z(x)}\pi_{\mathrm{ref}}(y \mid x)\exp\bigl(r(x, y)/\beta_{\mathrm{DPO}}\bigr)$ and solving for implicit reward gives $r(x, y) = \beta_{\mathrm{DPO}}\ln\frac{\pi^*(y \mid x)}{\pi_{\mathrm{ref}}(y \mid x)} + \beta_{\mathrm{DPO}}\ln Z(x)$. Plugging $r(x, y_w) - r(x, y_l)$ into the Bradley–Terry preference model **cancels the intractable partition function $\beta_{\mathrm{DPO}}\ln Z(x)$ identically**.

On highly similar positive/negative pairs, vanilla DPO suffers from **likelihood displacement**: the optimizer widens the margin by pushing $y_w$ down from `-2` to `-5` while pushing $y_l$ from `-2` to `-7`—a wider gap (`+2`) at the cost of collapsing the winner's own probability! Production audio DPO therefore adds a light winner length-normalized NLL anchor $\alpha_{\mathrm{nll}}$:

$$
\begin{aligned}
\Delta_{\mathrm{DPO}}(\theta) &= \beta_{\mathrm{DPO}}\!\left(h_\theta(x, y_w) - h_\theta(x, y_l)\right), \\
\mathcal{L}_{\mathrm{DPO+NLL}}(\theta) &= -\mathbb{E}_{(x, y_w, y_l)}\!\left[\ln\sigma_{\mathrm{sig}}\!\left(\Delta_{\mathrm{DPO}}(\theta)\right)\right] - \alpha_{\mathrm{nll}}\,\mathbb{E}\!\left[\frac{\ln\pi_\theta(y_w \mid x)}{\lvert y_w \rvert}\right]
\end{aligned}
\tag{24-8}
$$

Here, $\beta_{\mathrm{DPO}} > 0$ (typically `0.1–0.5`) controls adherence to $\pi_{\mathrm{ref}}$, $\Delta_{\mathrm{DPO}}$ denotes the implicit reward margin, and $\alpha_{\mathrm{nll}} \ge 0$ (`0.1–0.2`) weights the winner NLL anchor (recovering vanilla DPO at `0`). Differentiating with respect to sequence log-probabilities yields clean adaptive gradients:

$$
\frac{\partial \mathcal{L}_{\mathrm{DPO+NLL}}}{\partial \ln\pi_\theta(y_w \mid x)} = -\beta_{\mathrm{DPO}}\,\sigma_{\mathrm{sig}}(-\Delta_{\mathrm{DPO}}) - \frac{\alpha_{\mathrm{nll}}}{\lvert y_w \rvert}, \qquad
\frac{\partial \mathcal{L}_{\mathrm{DPO+NLL}}}{\partial \ln\pi_\theta(y_l \mid x)} = +\beta_{\mathrm{DPO}}\,\sigma_{\mathrm{sig}}(-\Delta_{\mathrm{DPO}})
\tag{24-9}
$$

Here, the adaptive factor $\sigma_{\mathrm{sig}}(-\Delta_{\mathrm{DPO}}) \in (0, 1)$ amplifies updates whenever the model misranks a pair, while $-\alpha_{\mathrm{nll}}/\lvert y_w \rvert$ anchors the preferred answer's absolute likelihood against displacement.

**Acoustic hard negatives and the long-speech sign-flip trap**: To sharpen real hearing rather than surface style, rejected responses $y_l$ should target **deadpan sarcasm misreadings** plus four acoustic hallucinations: **missing key background sounds**, **wrong speaker gender or identity**, **swapped event order**, and **fabricated durations or counts**. Yet audio DPO hides a major trap: **duration sign flip**. Because total sequence log-likelihood sums negative per-token values, a longer natural-breathing winner accumulates more negative terms than a terse clipped loser, inverting the ranking whenever per-frame log-ratios are both negative.

#### Case-04: Real Duration-Contrast and Sarcasm Listening Audit (`DPO -10` Sign Flip → `SimPO +0.3` Fix)

Listen to the seven bundled real audio clips below (lower volume first) to hear both a `2.4×` duration swing on identical text and deadpan sarcasm carrying opposite meaning on the exact same words:

| Listening Reference (`16 kHz`) | Duration | Role and Offline Preference Diagnostic |
|---|---:|---|
| [emo_same_text_sad.wav](../assets/audio/v2/scenes/emo_same_text_sad.wav) | **`4.99 s`** | **Long expressive winner**: same text delivered slowly with natural pauses (`2.4×` frame count of rushed clip) |
| [emo_same_text_angry.wav](../assets/audio/v2/scenes/emo_same_text_angry.wav) | **`2.09 s`** | **Short rushed loser**: same text clipped sharply in under half the frames with harsher frame quality |
| [emo_same_text_neutral.wav](../assets/audio/v2/scenes/emo_same_text_neutral.wav) | `3.24 s` | **Neutral anchor**: baseline speaking rate for pre-release speed regression checks |
| [sarcasm_zh_ironic.wav](../assets/audio/v2/scenes/sarcasm_zh_ironic.wav) / [sarcasm_zh_sincere.wav](../assets/audio/v2/scenes/sarcasm_zh_sincere.wav) | `2.6–3.0 s` | **Mandarin sarcasm hard pair**: identical words; pair ironic clip with literal misreading $y_l$ vs. ironic detection $y_w$ |
| [ch10_prosody_kl_guarded_natural.wav](../codes/chapters/ch10/audio/ch10_prosody_kl_guarded_natural.wav) | `2.20 s` | **Natural fluent winner**: preserves full pitch dynamics ($f_0$ std `54.7 Hz`) |
| [ch10_wer_reward_hacking_robotic.wav](../codes/chapters/ch10/audio/ch10_wer_reward_hacking_robotic.wav) | `3.20 s` | **Robotic staccato loser**: flattened monotone cadence ($f_0$ std drops to `16.9 Hz`) |

> **Quick integer walkthrough (`40`-frame expressive winner vs. `20`-frame rushed loser)**: Consider a `2:1` pair where natural winner $y_w$ spans `40` frames at `-1.0` log-ratio/frame, while rushed loser $y_l$ spans `20` frames at a much worse `-1.5` log-ratio/frame:
>
> - **DPO sum flips sign** ($\beta_{\mathrm{DPO}} = 1$): winner sums to $40 \times (-1.0) = \mathbf{-40}$, loser sums to $20 \times (-1.5) = \mathbf{-30}$, yielding $\Delta_{\mathrm{DPO}} = (-40) - (-30) = \mathbf{-10 < 0}$! DPO actively punishes the better long utterance and pushes the model into rushed speech.
> - **SimPO restores the right sign** ($\beta_{\mathrm{SimPO}} = 1, \gamma_{\mathrm{sim}} = 0.2$): winner averages $-40/40 = \mathbf{-1.0}$, loser averages $-30/20 = \mathbf{-1.5}$; subtracting margin `0.2` from the `+0.5` gap yields **`+0.3 > 0`**, instantly fixing the inversion.

![Figure 24-5: Audio DPO duration-bias sign flip versus SimPO length-normalized margin correction](../figures_en/svg/svg_ch12_dpo_vs_simpo.svg)

*Figure 24-5 (left) shows a 30-second good utterance (`750` tokens at `25 Hz`) flipping into deep negative DPO margin against a 15-second poor utterance (`375` tokens); on the right, SimPO divides by sequence length and clears margin $\gamma = 0.3$ at `+0.20`.*

<a name="sec-24-5-2"></a>

### 24.5.2 `SimPO`: Reference-Free Alignment and Length-Normalized Margin Correction

**Simple Preference Optimization (SimPO, Meng et al., `arXiv:2405.14734`)** fixes two DPO headaches in one equation. First, it adopts **length-normalized mean log-likelihood** as its implicit reward—aligning training directly with length-normalized decoding and curing duration sign flips. Second, it **eliminates the frozen reference model $\pi_{\mathrm{ref}}$** (saving ~`33%` VRAM on single-GPU runs), enforcing separation with an explicit target margin $\gamma_{\mathrm{sim}} > 0$:

$$
\mathcal{L}_{\mathrm{SimPO}}(\theta)
= -\mathbb{E}_{(x, y_w, y_l)}\!\left[
\ln\sigma_{\mathrm{sig}}\!\left(
\frac{\beta_{\mathrm{SimPO}}}{\lvert y_w \rvert}\ln\pi_\theta(y_w \mid x)
- \frac{\beta_{\mathrm{SimPO}}}{\lvert y_l \rvert}\ln\pi_\theta(y_l \mid x)
- \gamma_{\mathrm{sim}}
\right)
\right]
\tag{24-10}
$$

Here, $\lvert y_w \rvert$ and $\lvert y_l \rvert$ denote winner and loser token lengths, $\beta_{\mathrm{SimPO}} > 0$ (`2.0–2.5`) scales margin slope, and $\gamma_{\mathrm{sim}} > 0$ (`0.3–1.0`) represents the target safety margin. **Degenerate limit and guardrail**: when $\lvert y_w \rvert = \lvert y_l \rvert$ and $\gamma_{\mathrm{sim}} = 0$, SimPO reduces to reference-free equal-length ranking. Because removing $\pi_{\mathrm{ref}}$ drops explicit KL anchoring, use a tiny learning rate (`5e-7–1e-6`) and strict early stopping to avoid style drift. On anti-verbosity pairs (such as a crisp `10`-word spoken answer vs. a `40`-word Markdown list), SimPO cleanly rewards concise speech.

<a name="sec-24-5-3"></a>

### 24.5.3 `ORPO`: Single-Stage Odds-Ratio Optimization and Exact `OR = 4.0` Verification

Conventional offline alignment runs two sequential jobs—SFT to produce $\pi_{\mathrm{ref}}$, followed by DPO or SimPO—doubling compute while Stage-1 SFT inadvertently boosts common tokens shared by losing answers. **Odds Ratio Preference Optimization (ORPO, Hong et al., 2024)** fuses SFT negative log-likelihood and an **odds-ratio penalty** into a single reference-free stage.

Define the geometric-mean per-token probability $p_\theta(y \mid x) = \exp\!\bigl(\frac{1}{\lvert y \rvert}\ln\pi_\theta(y \mid x)\bigr) \in (0, 1)$, its odds $\mathrm{odds}_\theta(y \mid x)$, and the win-loss odds ratio $\mathrm{OR}_\theta(y_w, y_l)$:

$$
\mathrm{odds}_\theta(y \mid x) = \frac{p_\theta(y \mid x)}{1 - p_\theta(y \mid x)}, \qquad
\mathrm{OR}_\theta(y_w, y_l) = \frac{\mathrm{odds}_\theta(y_w \mid x)}{\mathrm{odds}_\theta(y_l \mid x)}
\tag{24-11}
$$

Here, $p_\theta(y \mid x)$ denotes the length-normalized geometric-mean token probability, and $\mathrm{odds}_\theta \in (0, +\infty)$ represents the likelihood ratio of generating versus not generating $y$. Combining the log-odds Sigmoid penalty with winner NLL produces the monolithic ORPO loss:

$$
\mathcal{L}_{\mathrm{ORPO}}(\theta) = \mathbb{E}_{(x, y_w, y_l)}\!\left[
-\frac{1}{\lvert y_w \rvert}\ln\pi_\theta(y_w \mid x)
- \lambda_{\mathrm{or}}\,\ln\sigma_{\mathrm{sig}}\!\left(\ln\mathrm{OR}_\theta(y_w, y_l)\right)
\right]
\tag{24-12}
$$

Here, $\lambda_{\mathrm{or}} > 0$ (`0.1–0.2`) denotes the odds-ratio penalty weight, recovering pure SFT at $\lambda_{\mathrm{or}} = 0$. Why is the odds ratio sharper than plain log-probability differences? Differentiating $\ln\mathrm{odds}_\theta = \ln p_\theta - \ln(1 - p_\theta)$ against mean log-likelihood $\bar{\ell} = \ln p_\theta$ yields $\frac{d(\ln\mathrm{odds}_\theta)}{d\bar{\ell}} = \frac{1}{1 - p_\theta}$. Near $p_\theta = 0.7$, odds automatically amplify boundary gradients **`3.3×`**, forcefully suppressing near-miss hallucinations.

**Exact hand check matched against `G34`**: Take $p_w = 0.5$ ($\ln p_w \approx -0.6931$), $p_l = 0.2$ ($\ln p_l \approx -1.6094$), reference scores $p_{\mathrm{ref},w} = 0.4, p_{\mathrm{ref},l} = 0.3$, and $\beta = 0.1, \alpha_{\mathrm{nll}} = 0.2, \gamma_{\mathrm{sim}} = 0.5, \lambda_{\mathrm{or}} = 0.1$:

- Hand-computed ORPO: $\mathrm{odds}_w = 0.5 / 0.5 = \mathbf{1.0}$, $\mathrm{odds}_l = 0.2 / 0.8 = \mathbf{0.25}$, so $\mathrm{OR} = 1.0 / 0.25 = \mathbf{4.0}$; penalty $-\ln\sigma_{\mathrm{sig}}(\ln 4) = \ln(1.25) \approx 0.2231$, giving `0.6931 + 0.1 × 0.2231 = 0.7155`.
- Running `.venv/bin/python codes/kernels/g34_lora_molora_routing.py` matches every digit: **`orpo_odds_ratio = 4.0`**, **`orpo_loss = 0.7155`**, **`dpo_nll_loss = 0.8008`**, **`simpo_loss = 0.9180`**, and **`kto_loss = 0.4921`**.

<a name="sec-24-5-4"></a>

### 24.5.4 `KTO`: Prospect-Theoretic Alignment for Unpaired Thumbs-Down and Barge-In Logs

Live voice support systems naturally accumulate massive **unpaired binary feedback**—angry user interruptions, repeated requests, and thumbs-down clicks ($s = -1$) alongside smooth hang-ups and thumbs-up signals ($s = +1$). They rarely collect paired win/loss replies for the exact same recording. **Kahneman-Tversky Optimization (KTO, Ethayarajh et al., `arXiv:2402.01306`)** applies prospect theory's **loss aversion**—users resent one jarring mishearing more strongly than they reward one normal reply—directly to unpaired triples $(x, y, s \in \{+1, -1\})$:

$$
\mathcal{L}_{\mathrm{KTO}}(\theta)
= \mathbb{E}_{(x, y, s)}\!\left[
\mathbb{I}[s=+1]\,\lambda_D\!\left(1 - \sigma_{\mathrm{sig}}\!\left(\beta_{\mathrm{KTO}}(h_\theta(x, y) - z_0)\right)\right)
+ \mathbb{I}[s=-1]\,\lambda_U\!\left(1 - \sigma_{\mathrm{sig}}\!\left(\beta_{\mathrm{KTO}}(z_0 - h_\theta(x, y))\right)\right)
\right]
\tag{24-13}
$$

Here, $h_\theta(x, y) = \ln\frac{\pi_\theta(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}$ denotes the per-sample log-likelihood ratio, $z_0 = \max\bigl(0, \operatorname{sg}(\mathbb{E}[h_\theta])\bigr)$ is the stop-gradient (`sg`) batch reference point, $\beta_{\mathrm{KTO}} \in [0.1, 0.5]$ controls temperature, and $\lambda_D, \lambda_U$ represent desirable and undesirable weights (classically $\lambda_U / \lambda_D \approx 1.33$). Enforce two guardrails in production: (1) **always stop gradients through $z_0$** so the optimizer cannot cheat by inflating $z_0$; and (2) keep the effective batch weight ratio $\frac{\lambda_D n_D}{\lambda_U n_U}$ inside **`[1, 4/3]`** to prevent single-sided probability collapse.

![Figure 24-6: Audio DPO duration-scaling sign flip compared with SimPO length invariance and KTO loss-aversion asymmetry](../figures_en/fig157_ch10_dpo_duration_bias_simpo_kto.png)

*Figure 24-6 (left) confirms DPO crosses zero into sign flip once winner/loser length ratio exceeds `1.23×`, while SimPO holds a flat `+0.20` margin; on the right, KTO's undesirable curve ($\lambda_U = 1.33$) stays systematically steeper than its desirable curve, capturing loss aversion.*

The selection matrix below summarizes all four offline preference algorithms side-by-side:

| Offline Preference Algorithm | Data Format | Needs $\pi_{\mathrm{ref}}$? | Length Bias and Guardrails | Core Strength | Best Audio Use Case |
|---|---|---|---|---|---|
| **`DPO` (+NLL)** (Eq. `24-8`) | Paired $(x, y_w, y_l)$ | Yes (`2×` weight VRAM) | Flips above `1.25×` length ratio; pair equal-length sampling + winner NLL | Clean theory; tightest KL anchor | Acoustic hallucination hard negatives, sarcasm pairs, length-matched prosody |
| **`SimPO`** (Eq. `24-10`) | Paired $(x, y_w, y_l)$ | **No** (saves ~`33%` VRAM) | **Zero length bias**; lacks KL anchor, so use low LR and early stopping | Eliminates duration flips and written bloat | Wide duration swings (`> 1.5×`) and tight single-GPU memory |
| **`ORPO`** (Eq. `24-12`) | Paired $(x, y_w, y_l)$ | **No**; skips separate SFT | Excessive $\lambda_{\mathrm{or}}$ harms fluency; keep `0.1–0.2` | Single-stage SFT + alignment; sharp boundary gain | Modest compute budgets moving directly from base to aligned model |
| **`KTO`** (Eq. `24-13`) | Unpaired $(x, y, \pm 1)$ | Yes | Stop-grad on $z_0$; hold $\frac{\lambda_D n_D}{\lambda_U n_U} \in [1, 4/3]$ | Bounded loss resists noise; `1.33×` bad-audio penalty | Live customer-service logs with scattered thumbs-down and barge-ins |

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim09_data_mix_replay.html?embed=1&amp;tab=dpo&amp;lang=en" data-sim-title="Sim-09 Interactive Micro-Simulator: Long-Speech DPO Sign Flip and SimPO Correction Workbench">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Micro-Simulator: Sim-09 Long-Speech DPO Sign Flip vs. SimPO Length Correction Lab (default: Tab 3)
      <span class="sim-embed-sub">Click Counterexample C (2× long-speech DPO flip), then drag length ratio |y_w| / |y_l| and margin γ to watch DPO turn negative while SimPO stays positive</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Expand Interactive Micro-Simulator</button>
      <a class="btn-link" href="../assets/readme/lab/sim09_data_mix_replay.html?tab=dpo&amp;lang=en" target="_blank" rel="noopener">Open Fullscreen</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

<a name="sec-24-5-5"></a>

### 24.5.5 Why Offline Preference Hits Distribution Shift on Long Audio Reasoning (Bridge to Chapter 25 Online RL)

Although `DPO`, `ORPO`, `SimPO`, and `KTO` cheaply fix single-turn style preferences and common acoustic hallucinations, all four hit one structural ceiling: **every training pair stays frozen inside an offline dataset $\mathcal{D}_{\mathrm{off}}$**. As gradient updates move the current policy $\pi_\theta$ away from the logging policy $\pi_{\mathrm{old}}$, multi-step audio reasoning trajectories—such as tracking who reversed their position across a 3-minute multi-speaker debate—undergo severe **support shift**.

Two consequences follow immediately. First, static negative examples $y_l$ were suppressed hundreds of steps ago, leaving the optimizer blind to newly emerging reasoning errors (for example, mistaking a male voice for a female voice mid-chain while guessing the final option by luck). Second, for verifiable acoustic objectives—counting siren blasts accurately, hitting a WER threshold, or satisfying exact JSON tool schemas—pre-generating offline negatives across every possible branch is prohibitively expensive. Letting a Thinker improve continuously through live exploration under verifiable acoustic judges requires Chapter 25's **critic-free online reinforcement learning (`GRPO / GSPO / DAPO`)**.

---

<a name="sec-24-6"></a>

## 24.6 Compact Sidebar: Talker-Side Acoustic SFT Boundaries

> **Scope Note**: This brief sidebar serves readers training unified end-to-end speech-output backbones (`Moshi`, `MiMo-Audio`). Teams using the mainstream "native Thinker + pluggable streaming TTS" split may skip this section. Reasoning, multi-turn tracking, and tool accuracy live strictly in the Thinker; Talker tuning covers timbre, emotion, and pause rhythm behind a strict gradient firewall.

When a unified backbone fine-tunes jointly over text and multi-codebook speech streams, uniform cross-entropy causes gradient flooding. Enforce three acoustic mask rules. First, **zero out user microphone stream $U_t$** so capacity is never wasted modeling user background noise. Second, **halve assistant `<PAD>` silence weight to `0.5`**, because zeroing it triggers nonstop barge-in while `1.0` drowns real words in silence. Third, **heavily upweight semantic codebook 1 over the remaining $Q-1$ acoustic residual codebooks**, using `10:1` for general instructional illustration (original `Moshi` Stage 3 pushes this to `100:1`; see Vol.3 Chapter 19 Eq. `19-6`):

$$
\begin{aligned}
\mathcal{L}_{\mathrm{ms}}(\theta)
&= -\frac{1}{Z_w}\sum_{t=1}^{T}\Biggl[
\alpha_{\mathrm{txt}}\, m_t^{\mathrm{txt}}\ln \pi_\theta\!\left(W_t \mid \mathcal{H}_{<t}\right) \\
&\qquad + \mathbb{I}_{\mathrm{aud}}\Biggl(
\alpha_{\mathrm{sem}}\ln \pi_\theta\!\left(\tilde{V}_{t,1}\mid \mathcal{H}_{<t}, W_t\right)
+ \sum_{q=2}^{Q}\alpha_{\mathrm{aco}}\ln \pi_\theta\!\left(\tilde{V}_{t,q}\mid \mathcal{H}_{<t}, W_t, \tilde{V}_{t,<q}\right)
\Biggr)\Biggr], \\
Z_w &= \sum_{t=1}^{T}\alpha_{\mathrm{txt}}\, m_t^{\mathrm{txt}} + \mathbb{I}_{\mathrm{aud}}\, T\!\left(\alpha_{\mathrm{sem}} + (Q - 1)\alpha_{\mathrm{aco}}\right)
\end{aligned}
\tag{24-14}
$$

Here, $\mathcal{H}_{<t}$ denotes multi-stream causal history, $W_t$ is the assistant text token, $m_t^{\mathrm{txt}} \in \{0, 0.5, 1\}$ represents the silence mask, and $\tilde{V}_{t,1}, \tilde{V}_{t,2..Q}$ denote semantic and acoustic codebooks. The indicator $\mathbb{I}_{\mathrm{aud}} \in \{0, 1\}$ switches the audio loss, weights follow $\alpha_{\mathrm{txt}} : \alpha_{\mathrm{sem}} : \alpha_{\mathrm{aco}} = 1 : 10 : 1$ (`100:1` in `Moshi` Stage 3; Vol.3 Chapter 19 Eq. `19-6`), and $Z_w$ normalizes total weight. **Quick mental check**: under uniform weighting across 8 RVQ codebooks, seven high-entropy acoustic layers consume **`87.5%` (`7/8`)** of audio gradients, causing dropped words. A `10:1` semantic boost gives layer 1 $10 / (10 + 7) \approx \mathbf{58.8\%}$ share, locking intelligibility first.

![Figure 24-7: Multi-stream Talker loss-weight matrix (Eq. 24-14) paired with the five Thinker anti-forgetting defenses](../figures_en/fig166_concept_multistream_sft_mask_antiforget.png)

*Figure 24-7 maps zeroed user-stream weights and semantic codebook boosting at the top, pairing directly with the five Thinker anti-forgetting defenses below.*

<a id="omni-mini-8a"></a>

> **Omni-Mini Checkpoint 8a**: Run `.venv/bin/python codes/kernels/g34_lora_molora_routing.py` and `.venv/bin/python codes/recipes/r02_qwen_omni_thinker_sft_a800.py --mode dry-run` to verify MoLoRA isolation, label masking, and single-GPU VRAM accounting before stepping into Chapter 25's online RL engine.

---

<a name="sec-24-7"></a>

## 24.7 Five-Minute Troubleshooting Checklist, Failure Boundaries, and Core Exercises

<a name="sec-24-7-1"></a>

### 24.7.1 Five-Minute Checklist: "Training Loss Drops Smoothly, Yet Live Listening Gets Worse"

One of the most puzzling SFT failures is watching `train_loss` glide from `2.4` down to `0.3` while live audio tests turn deaf or repetitive. Rule out the five top root causes in five minutes:

1. **Check `labels = -100` coverage**: Print batch-0 `valid_token_ratio` (`labels != -100`). A ratio near `90%+` means system prompts, audio frames, and `role: tool` outputs leaked into the loss; a ratio near `0%` means assistant replies were accidentally masked.
2. **Run a counterfactual audio-blind test**: Zero out validation audio inputs and re-evaluate. If accuracy barely moves, the model memorized text templates or went silently deaf from an `<|audio_pad|>` ID mismatch (`151646` vs. `151675`).
3. **Audit speaker and microphone split leakage**: Ultra-low validation loss that breaks on unseen callers usually signals identical speakers or recording devices shared across train and dev splits.
4. **Verify sample-rate and normalization parity**: Training on `16 kHz` Mel features while production gateways stream unresampled `24 kHz` or `8 kHz` audio shifts every formant and collapses comprehension.
5. **Check DPO likelihood displacement and Voice Tax**: Track mean winner log-likelihood $\frac{1}{\lvert y_w \rvert}\ln\pi_\theta(y_w\mid x)$ over steps and run text math/format regression probes to verify drift remains under `1.0 pp`.

**Three minimal pre-release preference spot-checks**: Before shipping any preference-aligned model, run three quick checks beyond scalar accuracy. First, test **20 duration-paired identical-text clips** (natural slow vs. rushed short) to verify mean log-likelihood and output lengths did not skew toward rushed cadence. Second, audit ranking win rates on **deadpan sarcasm** (`sarcasm_zh_ironic.wav`) and all four acoustic hallucination hard negatives. Third, run **pure-text math, coding, and JSON format regressions** on every release candidate to guarantee zero silent backbone erosion.

<a name="sec-24-7-2"></a>

### 24.7.2 Chapter Failure-Boundary Quick Reference

| Core Mechanism | Falsifiable Failure Boundary | Engineering Fix or Alternative |
|---|---|---|
| **Long-epoch full SFT on small domain sets** | Tuning `500` clips full-parameter for `10` epochs crashes text instruction and math probes by `> 30 pp` | Run Step-0 prompt/hotword baseline first; tune frozen encoder + LoRA (`r=8–16`) + `1:1` replay + 50-step early stop |
| **Zero-initializing both LoRA matrices** | $\mathbf{A}_0 = \mathbf{0}, \mathbf{B}_0 = \mathbf{0}$ forces zero step-0 gradients for both matrices, locking adapters at a saddle point | Use asymmetric $\mathbf{B}_0 = \mathbf{0}, \mathbf{A}_0 \sim \mathcal{N}(0, \sigma^2)$ for two-step ice-breaking |
| **Confusing `labels = -100` with attention blocking** | Removing `-100` from user audio and `role: tool` makes models fit background noise and hallucinate API returns | Remember Forward uses `attention_mask` while Backward uses `labels != -100`; supervise assistant replies only |
| **Reusing cross-generation audio placeholder IDs** | Mismatching `Qwen2.5-Omni` (`151646`) and `Qwen3-Omni` (`151675`) silently drops audio features with zero errors | Assert `total_audio_pad_tokens > 0` and `100%` `-100` masking on step 0 |
| **Ignoring large-vocab Logits peaks on `sm_80`** | `152,064`-vocab FP32 Logits eat `4.6–9.3 GiB` transiently and trigger unexpected single-GPU OOM | Enable `Liger Kernel` fused CE (`< 1.0 GiB`); hold `sm_80` at `BF16`, never native `FP8` or `cu130` |
| **Vanilla DPO on wide duration ratios** | Length ratio `> 1.23×` flips margin sign (e.g., `-10 < 0`), compressing output into rushed robotic speech | Switch to `SimPO` length normalization, or pair length-matched DPO with winner NLL anchoring |
| **Attacking multi-step audio reasoning via offline logs** | Policy drift exits offline support $\mathcal{D}_{\mathrm{off}}$, leaving newly emerging reasoning errors uncorrected | Transition to Chapter 25 critic-free online RL (`GRPO / GSPO / DAPO`) |

<a name="sec-24-7-3"></a>

### 24.7.3 Zero-GPU Kernel and Single-GPU Recipe Reproduction Script and Core Exercises (E24-01–E24-08)

> **One-Command CPU Verification (runs in seconds and matches every chapter figure verbatim)**:
>
> ```bash
> # 1. Run G34: verify MoLoRA two-step ice-breaking, 0.0 text drift, labels=-100 zero grad, and exact ORPO OR=4.0
> .venv/bin/python codes/kernels/g34_lora_molora_routing.py
>
> # 2. Run R01 and R02 single-GPU 1xA800 (80 GiB VRAM, sm_80, CUDA 12.4, BF16) memory accounting and varlen packing
> .venv/bin/python codes/recipes/r01_whisper_lora_sft_a800.py --mode dry-run
> .venv/bin/python codes/recipes/r02_qwen_omni_thinker_sft_a800.py --mode dry-run --variant qwen2_5_omni_7b
> .venv/bin/python codes/recipes/r02_qwen_omni_thinker_sft_a800.py --mode dry-run --variant qwen3_omni_30b_a3b
> ```
>
> Step-by-step exercise solutions and non-circular assertions live in standalone workbook `ex24`; the end-to-end lightweight SFT workshop lives in [`workshops/03_omni_sft_data_and_lora/`](../workshops/README_EN.md), and multi-GPU YAML recipes are indexed in `HB-03`.

<div id="q-e24-01"></div>

1. **`E24-01` (Asymmetric KL Mode-Covering vs. Mode-Seeking)**: Given frozen text teacher probabilities `[0.6, 0.3, 0.1]` and audio student probabilities `[0.4, 0.4, 0.2]`, evaluate Forward and Reverse KL via Eq. `(24-1)`, and explain how both penalties diverge if the student pushes token 3 down to `0.001`.

<div id="q-e24-02"></div>

2. **`E24-02` (500-Clip Support Fine-Tuning Plan)**: A finance support team holds `600` dialect escalation recordings and requires pure-text financial math drift `<= 0.5 pp`. Using §24.1, specify Step 0 and the full low-data SFT plan (frozen scope, LoRA rank, LR, replay mix, and early-stop trigger).

<div id="q-e24-03"></div>

3. **`E24-03` (`G34` MoLoRA Two-Step Ice-Breaking and Zero Text Drift)**: With $d = 2, r = 1, \alpha = 2$, $\mathbf{A}_0 = [1, -1]$, $\mathbf{B}_0 = [0, 0]^\top$, audio input $\mathbf{x}_1 = [3, 1]^\top$, and gradient $\mathbf{g}_1 = [1, -2]^\top$, hand-compute step-0 and step-1 ($\eta = 0.1$) gradient norms and verify against [`g34_lora_molora_routing.py`](../codes/kernels/g34_lora_molora_routing.py) (`8.944` and `12.649`).

<div id="q-e24-04"></div>

4. **`E24-04` (`labels = -100` Orthogonal Circuits and Audio-Blind Filter)**: Diagram `System → User Audio → Assistant Tool Call → Tool JSON → Assistant Reply` with exact `attention_mask` and `labels` values, explain how audio projectors receive gradients despite `labels = -100`, and apply Eq. `(24-5)` to decide whether a CoT sample with $P(y^* \mid \mathbf{X}_a, q) = 0.88, P(y^* \mid \mathbf{0}, q) = 0.72$ passes.

<div id="q-e24-05"></div>

5. **`E24-05` (Single-GPU `1×A800` Four-Account VRAM Audit)**: Apply Eq. `(24-7)` to verify weights, optimizer state, and FP32 Logits VRAM for `R02`'s `Qwen2.5-Omni-7B Thinker` (`8.9B` base, `183.24M` trainable, vocab `152,064`, `pack_max_tokens = 4096`), and estimate net `GiB` saved by `Liger Kernel` fused cross-entropy.

<div id="q-e24-06"></div>

6. **`E24-06` (DPO Duration Sign Flip and SimPO Recovery)**: Given a `60`-frame winner (`-0.9`/frame) and a `25`-frame loser (`-1.6`/frame) with matched reference baselines and $\beta_{\mathrm{DPO}} = \beta_{\mathrm{SimPO}} = 1.0, \gamma_{\mathrm{sim}} = 0.3$, compute DPO and SimPO margins via Eqs. `(24-8)` and `(24-10)`.

<div id="q-e24-07"></div>

7. **`E24-07` (ORPO Odds Ratio and KTO Balance Band)**: For $p_w = 0.6$ and $p_l = 0.25$, evaluate $\mathrm{OR}_\theta$ and the odds-ratio penalty using Eqs. `(24-11)` and `(24-12)`; then check whether `400` thumbs-up and `300` thumbs-down logs with $\lambda_D = 1.0, \lambda_U = 1.33$ fall inside KTO's safe band $\frac{\lambda_D n_D}{\lambda_U n_U} \in [1, 4/3]$.

<div id="q-e24-08"></div>

8. **`E24-08` (Talker Weighting and Five-Minute Diagnostics)**: Using Eq. `(24-14)`, compute semantic layer-1 gradient share in 8-RVQ under uniform weights, instructional `10:1`, and `Moshi` Stage-3 `100:1` (Vol.3 Chapter 19 Eq. `19-6`); then outline root-cause debugging for a run whose `train_loss` hits `0.15` while silent validation matches real audio accuracy.

> **Handoff to Chapter 25 (Online Reinforcement Learning and Critic-Free Optimizers for Audio Understanding)**: Using MoLoRA, self-generated distillation, exact `labels = -100` masking, a verified `28.98 GiB` single-GPU recipe, and four offline preference algorithms, this chapter turned our pretrained base into a reliable reference policy $\pi_{\mathrm{ref}}$. To break past offline support shift and let the Thinker evolve through multi-step acoustic reasoning under verifiable audio judges, Chapter 25 opens the engine of critic-free online RL (`GRPO`, `GSPO`, `DAPO`, `Dr. GRPO`) and asynchronous rollout workers.

---

## Primary References and Further Reading

1. **Voice Tax, Anti-Forgetting, and Self-Generated Cross-Modal Alignment**: Tang, C. et al. (2023), *SALMONN* ([arXiv:2310.13289](https://arxiv.org/abs/2310.13289)); Chen, Y. et al. (2024), *VoiceBench* ([arXiv:2410.17196](https://arxiv.org/abs/2410.17196)); Held, W. et al. (2024), *DiVA* ([arXiv:2410.02678](https://arxiv.org/abs/2410.02678)); Abouelenin, A. et al. (2025), *Phi-4-Multimodal (MoLoRA)* ([arXiv:2503.01743](https://arxiv.org/abs/2503.01743)); Gao, Y. et al. (2025), *IFEval-Audio* ([arXiv:2505.16774](https://arxiv.org/abs/2505.16774)); Lu, K.-H. et al. (2025), *DeSTA2.5-Audio: Self-Generated Cross-Modal Alignment* ([arXiv:2507.02768](https://arxiv.org/abs/2507.02768)); Lin, Y. et al. (2025), *VERA* ([arXiv:2509.26542](https://arxiv.org/abs/2509.26542)).
2. **Multimodal CoT, Acoustic Hallucinations, and Low-Rank Foundations**: Hu, E. J. et al. (2022), *LoRA: Low-Rank Adaptation of Large Language Models* (ICLR 2022); Xie, Z. et al. (2025), *Audio-Reasoner (CoTA)* ([arXiv:2503.02318](https://arxiv.org/abs/2503.02318)); Xu, J. et al. (2025), *Qwen2.5-Omni & Qwen3-Omni* ([arXiv:2503.20215](https://arxiv.org/abs/2503.20215), [arXiv:2509.17765](https://arxiv.org/abs/2509.17765)); *HalluAudio* ([arXiv:2604.19300](https://arxiv.org/abs/2604.19300)); Hsu, P.-L. et al. (2024), *Liger Kernel: Efficient Triton Kernels for LLM Training*.
3. **Offline Preference Optimization and Audio Alignment Variants**: Rafailov, R. et al. (2023), *Direct Preference Optimization (DPO)* ([arXiv:2305.18290](https://arxiv.org/abs/2305.18290)); Ethayarajh, K. et al. (2024), *KTO: Model Alignment as Prospect Theoretic Optimization* ([arXiv:2402.01306](https://arxiv.org/abs/2402.01306)); Hong, J., Lee, N., & Thorne, J. (2024), *ORPO: Monolithic Preference Optimization without Reference Model* (EMNLP 2024); Meng, Y., Xia, M., & Chen, D. (2024), *SimPO: Simple Preference Optimization with a Reference-Free Reward* ([arXiv:2405.14734](https://arxiv.org/abs/2405.14734)); Gao, X. et al. (2024), *Emo-DPO* ([arXiv:2409.10157](https://arxiv.org/abs/2409.10157)); Kotoge, R. et al. (2025), *TKTO* ([arXiv:2510.05799](https://arxiv.org/abs/2510.05799)); Défossez, A. et al. (2024), *Moshi* ([arXiv:2410.00037](https://arxiv.org/abs/2410.00037)).
