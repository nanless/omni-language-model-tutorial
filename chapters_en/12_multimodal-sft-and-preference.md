# Chapter 12: Multimodal Instruction Tuning, Anti-Forgetting Defenses, and Offline Preference Optimization

🌐 [简体中文](../chapters/12_multimodal-sft-and-preference.md) ｜ **English**

> **Estimated Reading Time**: **30 minutes** for the first pass (read the five anti-forgetting defenses, multi-stream SFT masks, and integer DPO/SimPO/KTO math); **45 minutes** for a deep dive (expand the collapsible derivations and run `Sim-09` plus `workshops/03_omni_sft_data_and_lora`).
>
> **Skip-to-Audio-Delta (for LLM Engineers)**: If you already run text SFT, LoRA, and DPO/KTO alignment, focus on **four audio-specific deltas**:
>
> - **Delta 1 (§12.1)**: Speech SFT triggers a brutal "voice tax" and language forgetting (on VERA, math accuracy drops from `74.8%` typed to `6.1%` spoken). You must choose deliberately among **zero-drift MoLoRA, self-generated KL distillation, `~50%` text replay, and Thinker–Talker decoupling**.
> - **Delta 2 (§12.2)**: Multi-stream SFT must zero-mask the user microphone, halve assistant `<PAD>` silence to `0.5`, and upweight Layer-1 semantic tokens **`10 : 1`**—otherwise seven high-entropy acoustic residual layers swallow `88%` of the audio gradient.
> - **Delta 3 (§12.3.1–§12.3.2)**: Spoken utterances vary widely in duration. Unnormalized summed log-likelihood in **DPO flips the sign on naturally paced longer speech**, punishing expressive pauses—switch to length-normalized **SimPO** whenever duration spreads widen.
> - **Delta 4 (§12.3.3)**: Production voice logs consist mostly of isolated thumbs-down glitches rather than clean win-loss pairs. **KTO** brings prospect-theory loss aversion (`1.33×` penalty on bad clips) straight to unpaired repair.

> **Opening Vignette: Two Cold Showers Right After Pretraining**
>
> - **Same competition-math task family**: Typed as text, the model solves it at **`74.8%`** accuracy. Spoken aloud to the exact same brain, accuracy plunges to **`6.1%`** (the VERA "voice tax").
> - **Same formatting prompt**: You ask aloud for today's weather in under 15 words as a JSON object. The assistant rambles for 80 words and drops the closing brace completely.
> - **The culprit is not hearing—it is post-training erosion**: Teaching auditory compliance without washing away native text intelligence is the central mission of this chapter.

A speech foundation model stepping off the [Chapter 11](11_data-engineering-and-multimodal-pretraining.md) pretraining conveyor belt still faces the first post-training gate: **SFT catastrophic forgetting and offline preference mismatch**. We move in four steps: protect base text intelligence (§12.1), build leak-free multi-stream packing (§12.2), land offline preference alignment (§12.3), and select frameworks and runnable workshops (§12.4). Ten zero-GPU exercises live in [`chapter10_experiments.py`](../codes/chapters/ch10/chapter10_experiments.py) alongside the end-to-end runnable workshop [`workshops/03_omni_sft_data_and_lora/`](../workshops/README_EN.md).

### Chapter Quick Index

| Chapter Highlight | Core Equations | Figures / Interactive | Exercises & Workshop |
|---|---|---|---|
| Voice tax, five anti-forgetting defenses, and `50%` text replay ([§12.1](#sec-12-1)) | Eq. (12-1) (folded: (12-2)–(12-5)) | Fig. 12-ARCH-1, Fig. 12-SVG-1, [Sim-09](../assets/readme/lab/sim09_data_mix_replay.html?lang=en) | `E12-01`–`E12-03` |
| Synthetic dialogue, multi-stream masks, and `varlen` packing ([§12.2](#sec-12-2)) | Eqs. (12-7)–(12-8) | Fig. 166 (links to Fig. 148) | `E12-04`–`E12-07` |
| Offline preferences: DPO sign flip, SimPO fix, and KTO ([§12.3](#sec-12-3)) | Eqs. (12-9)–(12-12) | Fig. 12-SVG-2, Fig. 157 | `E12-08`–`E12-10` |
| Offline frameworks & runnable SFT/LoRA workshop ([§12.4](#sec-12-4)) | — | [Ecosystem Dashboard](../site_en/ecosystem.html#tab-sota) | [`workshops/03_omni_sft_data_and_lora/`](../workshops/README_EN.md) |

---

<a name="sec-12-1"></a>

## 12.1 Multimodal Instruction Tuning, Adherence Audits, and Anti-Forgetting Defenses

<a name="sec-12-1-1"></a>

### 12.1.1 Handoff from Pretraining and Multimodal Instruction-Adherence Diagnostics

[Chapter 11 §11.5 (including Figure 122)](11_data-engineering-and-multimodal-pretraining.md#sec-11-5) covered Stages 1–3 of the five-stage curriculum. Once Stage 4 multimodal supervised fine-tuning (SFT) begins, benchmarks expose a familiar split: models that ace ASR and audio multiple-choice quizzes often fail spoken constraints such as word caps, JSON schemas, or persona switches.

Engineering teams address this along two fronts:

- **Paired audio-text adherence probes**: **IFEval-Audio** (`2505.16774`) and **Speech-IFEval** (`2505.19037`) feed identical instructions as text and as speech, measuring exact format and length regression.
- **Low-conflict cross-modal alignment**: **SALAD** (`2510.13632`) and **DeSTA2.5-Audio** (`2507.02768`) self-distill from the frozen text base to avoid style clashes, while edge model **MiniCPM-o 4.5** (`2604.27393`) jointly tunes hearing, seeing, and speaking on a `1 Hz` audiovisual TDM template.

<a name="sec-12-1-2"></a>

### 12.1.2 Five Engineering Defenses Against the "Voice Tax" and Catastrophic Forgetting

> **LoRA 101 Stepping Stone**: Full-parameter fine-tuning updates massive weight matrices $W$, straining GPU VRAM and eroding language priors. Low-Rank Adaptation (LoRA) freezes $W$ and attaches two slim side-branch matrices $A \cdot B$ to learn incremental deltas, cutting training VRAM by `90%+`. Assigning a dedicated branch per modality yields the zero-text-drop **MoLoRA** architecture below.

![Figure 12-ARCH-1: Multimodal anti-forgetting SFT label masking, MoLoRA isolation, and DPO/SimPO/KTO offline preference alignment stack](../figures_en/svg/svg_arch_ch12_sft_dpo_simpo_stack.svg)

**Figure 12-ARCH-1 Overview**: On the left, multi-turn audiovisual instructions pass through `labels = -100` masking, `10 : 1` semantic-to-residual weighting, MoLoRA isolation, and `50%` text replay to protect language reasoning. On the right, the Stage 4 SFT base branches by data shape into **DPO** (equal-length pairs), **SimPO** (variable-length, reference-free default), or **KTO** (unpaired production `±1` thumbs-down logs).

Injecting hearing into a text LLM triggers three coupled failures: the **Voice Tax** (VERA `2509.26542` records math dropping from `74.8%` typed to `6.1%` spoken; see also VoiceBench `2410.17196`), **catastrophic forgetting** (full-parameter audio updates washing out knowledge and safety), and **task overfitting** (long training on short transcripts suppressing multi-step reasoning). Five complementary defenses guard parameter isolation, adapter scale, target distribution, batch mix, and module topology:

1. **Defense 1 · Frozen backbone plus modality-routed adapters (MoLoRA)**: Lock `100%` of the text backbone and activate dedicated low-rank matrices $\mathrm{LoRA}_A$ plus projectors only on audio paths. Pure-text requests bypass audio adapters entirely, guaranteeing exact zero drift on text (**Phi-4-Multimodal** `2503.01743`, **Freeze-Omni** `2411.00774`).
2. **Defense 2 · SALMONN Activation Tuning**: LoRA forms effective weight $\mathbf{W}' = \mathbf{W} + \frac{\alpha}{r}\mathbf{B}\mathbf{A}$—like a narrator's native voice $\mathbf{W}$ paired with an add-on audio speaker whose volume knob is $\alpha/r$. Short-transcript overfitting is just a cranked-up knob drowning out the base voice: dialing $\alpha/r$ back to `~2.0` at inference restores emergence, and `~12` tuning steps on self-generated long replies clear the suppression permanently (**SALMONN** `2310.13289`).
3. **Defense 3 · Self-generated cross-modal context distillation**: External human labels clash with the base model's phrasing. Run transcripts through the frozen text base as a teacher and pull the audio student via forward KL—roughly `3,500 h` of general speech beats heavier full-tuned baselines (**DiVA** `2410.02678`, **DeSTA2.5-Audio** `2507.02768`).
4. **Defense 4 · Roughly `50%` pure-text replay**: When full-parameter unfreezing is required for deep acoustic reasoning, keep half of every batch as pure text acting as a restoring anchor (**Moshi** `2410.00037`, **MiMo-Audio** `2512.23808`, **GLM-4-Voice** `2412.02612`).
5. **Defense 5 · Thinker–Talker decoupling and sparse MoE**: Keep semantic reasoning inside Thinker and isolate high-rate acoustic codebooks inside a separate Talker, blocking residual audio gradients from eroding language weights (**Qwen2.5/3-Omni** `2503.20215` / `2509.17765`).

Defense 3 (self-generated cross-modal context distillation) minimizes token-level forward KL divergence:

$$
\mathcal{L}_{\mathrm{distill}}(\theta)
= \frac{1}{L}\sum_{i=1}^{L} D_{\mathrm{KL}}\!\left(p_{\mathrm{ref}}\!\left(\cdot \mid \mathbf{X}_t, y_{<i}\right) \,\Big\|\, p_\theta\!\left(\cdot \mid \mathbf{X}_a, y_{<i}\right)\right)
\tag{12-1}
$$

Here $\mathbf{X}_a$ and $\mathbf{X}_t$ are encoded audio features and matching transcript embeddings, $y_{<i}$ is the reply prefix, $L$ is reply length, $p_{\mathrm{ref}}$ is the frozen text teacher distribution, and $p_\theta$ is the trainable audio student distribution.

> **Quick Mental Math (Why Soft Targets Spare Base Intelligence)**: Suppose a weather reply has three candidate tokens `["sunny", "cloudy", "rain"]`, where the frozen teacher outputs `[0.7, 0.2, 0.1]` and the audio student outputs `[0.5, 0.3, 0.2]`. Forward KL is $0.7\ln(0.7/0.5) + 0.2\ln(0.2/0.3) + 0.1\ln(0.1/0.2) \approx \mathbf{0.085\ nats}$. One-hot targets force `"sunny"` to `1.0` and crush valid runner-ups to `0`, distorting base phrasing; forward KL aligns the ear to the brain's full soft distribution while leaving the text backbone untouched.

The table below compares all five defenses on the `E12-03` 8D linear-probe benchmark (`100%` text baseline):

| Defense (`E12-03` Head-to-Head, `100%` Text Base) | Text Acc | Audio Acc | Engineering Positioning |
|---|---:|---:|---|
| Naive full fine-tuning (unguarded) | `67.5%` | `79.4%` | Worst voice tax; avoid unguarded runs |
| **Defense 1 · MoLoRA frozen text backbone** | **`100.0%`** | `73.8%` | First pick for hard zero-text-drop SLA |
| **Defense 2 · SALMONN 12-step activation tuning** | `76.9%` | `74.4%` | Targeted fix for short-transcript suppression |
| **Defense 3 · Self-generated KL distill (Eq. `12-1`)** | **`100.0%`** | **`84.4%`** | Zero text drop with top audio accuracy |
| **Defense 4 · `50%` pure-text replay** | `84.4%` | `68.1%` | Floor ratio when full unfreezing is needed |
| **Defense 5 · Thinker–Talker decoupling** | Zero back-bleed | High speech fidelity | Architectural standard for omni speech output |

<a name="sec-12-1-3"></a>

### 12.1.3 Tug-of-War Intuition and Industrial Data: Why Full Tuning Needs `~50%` Text Replay

Full-parameter Stage 4 fine-tuning is a continuous **tug-of-war** on shared weights:

- **Leftward pull (audio share $1 - \rho$)**: Every speech batch drags shared attention and FFN weights toward acoustic cues and conversational phrasing. Over long runs, tiny per-step drifts compound into severe math and schema loss.
- **Rightward anchor (pure-text replay share $\rho$)**: Pure-text samples in the same batch pull shared parameters back into the language basin. Because recovery inside an already-familiar basin typically outpaces forgetting, you do not need `90%` text replay to keep most base intelligence intact.

That asymmetry explains why independent full-parameter speech LLMs converge on **`~50%`** pure-text replay. Low replay (`5%`) looks harmless at 100 steps yet falls off a cliff by 1,000 steps; `50%–55%` holds language reasoning steady while leaving ample audio throughput:

| System / Benchmark Reference | Text vs. Audio Ratio ($\rho$) | Architecture & Anti-Forgetting Outcome |
|---|---|---|
| **Moshi** (`arXiv:2410.00037`) | **`50%`** text + `50%` audio | Stage 1 full speech CPT preserves Helium 7B dialogue reasoning |
| **MiMo-Audio** (`arXiv:2512.23808`) | **`52%`** text (`2.6T` text / `2.4T` audio) | 100M-hour CPT achieves audio ICL without collapsing text |
| **`E12-02` Zero-Replay Failure (1,000 steps)** | `0%` text (audio only) | Text accuracy drops from `78.0%` to `34.4%` (`-43.7 pp`) |
| **`E12-02` Pareto Knee (1,000 steps)** | **`50%–55%`** text | Text holds `64.5%–66.3%`, audio hits `76.1%–78.2%`, harmonic mean peaks at **`70.9%`** |

Two practical rules close the decision: if product policy demands **strictly zero text drop**, choose Defense 1 (MoLoRA) or Defense 3 (self-generated KL distillation) instead of fighting a full-parameter tug-of-war. If you must unfreeze everything, lock pure-text replay in `45%–55%` and audit math, format adherence, and audio on separate validation suites at equal optimizer steps.

<details data-pdf-mode="open-compact"><summary>Optional Derivation: Multi-Domain Temperature Scaling and First-Order Forgetting-Recovery ODE (for E12-01 and E12-02)</summary>

**(1) Multi-domain temperature review (links to Ch. 11 §11.5.3, verified in `E12-01`)**: For $D$ domains of size $\{N_d\}_{d=1}^{D} > 0$ and mixing temperature $T_{\mathrm{mix}} > 0$:

$$
p_d(T_{\mathrm{mix}})
= \frac{N_d^{1/T_{\mathrm{mix}}}}{\sum_{d'=1}^{D} N_{d'}^{1/T_{\mathrm{mix}}}}
= \frac{\exp\!\left(\frac{1}{T_{\mathrm{mix}}}(\ln N_d - \ln N_{\max})\right)}{\sum_{d'=1}^{D}\exp\!\left(\frac{1}{T_{\mathrm{mix}}}(\ln N_{d'} - \ln N_{\max})\right)}
\tag{12-2}
$$

$$
\kappa_d(T_{\mathrm{mix}}) = \frac{p_d(T_{\mathrm{mix}})}{N_d / \sum_{d'=1}^{D} N_{d'}}, \qquad
H(p) = -\sum_{d=1}^{D} p_d(T_{\mathrm{mix}})\ln p_d(T_{\mathrm{mix}})
\tag{12-3}
$$

**(2) First-order linear forgetting-recovery pedagogical ODE (verified in `E12-02`)**: Idealizing text retention $r_{\mathrm{txt}}(s) \in [r_{\min}, 1]$ as linear relaxation with forgetting rate $\gamma_f$, recovery rate $\gamma_r$, and total rate $\lambda_{\mathrm{tot}} = \gamma_f(1 - \rho) + \gamma_r\rho$:

$$
\frac{d r_{\mathrm{txt}}}{ds} = -\gamma_f (1 - \rho)\left(r_{\mathrm{txt}} - r_{\min}\right) + \gamma_r \rho \left(1 - r_{\mathrm{txt}}\right)
\tag{12-4}
$$

Setting deviation $u(s) = r_{\mathrm{txt}}(s) - r_{\mathrm{txt}}^{\infty}(\rho)$ yields the closed-form retention and audio-acquisition trajectories:

$$
\begin{aligned}
r_{\mathrm{txt}}^{\infty}(\rho) &= \frac{\gamma_r \rho + \gamma_f (1 - \rho) r_{\min}}{\gamma_f (1 - \rho) + \gamma_r \rho}, \qquad
r_{\mathrm{txt}}(S) = r_{\mathrm{txt}}^{\infty}(\rho) + \left(1 - r_{\mathrm{txt}}^{\infty}(\rho)\right) e^{-\lambda_{\mathrm{tot}} S}, \\
\mathrm{Acc}_{\mathrm{txt}}(\rho, S) &= \mathrm{Acc}_{\mathrm{base}}\, r_{\mathrm{txt}}(S), \qquad
\mathrm{Acc}_{\mathrm{aud}}(\rho, S) = \mathrm{Acc}_{\mathrm{ceil}}\left(1 - e^{-\gamma_a (1 - \rho) S}\right)
\end{aligned}
\tag{12-5}
$$

Whenever recovery outpaces forgetting ($\eta_r = \gamma_r / \gamma_f > 1$), equilibrium $r_{\mathrm{txt}}^{\infty}(\rho)$ is strictly concave in $\rho$, producing the smooth bimodal harmonic-mean plateau across `0.45–0.60`. Note that this pedagogical ODE illustrates qualitative dynamics only; real retention also depends on learning rates and parameter isolation.

</details>

![Figure 12-SVG-1: Text-replay forgetting dynamics Pareto knee and architectural placement of the five anti-forgetting defenses](../figures_en/svg/svg_ch12_replay_ode_knee.svg)

In Figure 12-SVG-1(a), text retention climbs sharply at low replay share $\rho$ before leveling into a broad Pareto knee near $\rho^* \approx 0.55$, exposing how `5%` replay masks damage early yet collapses on long runs. Panel `(b)` maps where each of the five defenses intervenes in the network, letting teams pick cleanly between zero-drop isolation and full-parameter acoustic reasoning.

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim09_data_mix_replay.html?lang=en&embed=1" data-sim-title="Sim-09 Live Kernel Lab: Multi-Domain Temperature Mixing, Text-Replay Pareto Knee, and DPO vs. SimPO">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Micro-Simulator: Sim-09 Live Kernel Lab—Temperature Mixing, Text-Replay Knee, and DPO vs. SimPO
      <span class="sim-embed-sub">Load on demand · Drag mixing temperature T_mix, text-replay ratio rho_txt, and steps S; toggle Frozen Backbone; test long-speech DPO sign flips vs. SimPO normalization in Tab 3</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Expand Interactive Micro-Simulator</button>
      <a class="btn-link" href="../assets/readme/lab/sim09_data_mix_replay.html?lang=en">Open Fullscreen</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

> **Sim-09 Interactive Check**: Open Tab 2 and click **`Counterexample B: Zero Text Replay`** to watch text retention fall to `34.4%` at 1,000 steps. Drag $\rho_{\mathrm{txt}}$ to **`0.55`** to hit the **`70.9%`** harmonic-mean peak, then toggle **`Frozen Backbone`** to see forgetting vanish. After §12.3, switch to Tab 3 to compare DPO sign flips against SimPO ([Open Sim-09 Fullscreen](../assets/readme/lab/sim09_data_mix_replay.html?lang=en)).

---

<a name="sec-12-2"></a>

## 12.2 Synthetic Spoken Dialogue, Multi-Stream Masking, and Pad-Free Packing

<a name="sec-12-2-1"></a>

### 12.2.1 Handoff from Wild-Audio Quality Gates and Multi-Turn Speech SFT Masking Format

The six-stage wild curation funnel, acoustic deduplication, and four-layer licensing gate were developed in [Chapter 11 §11.2–§11.4 (including Figure 54)](11_data-engineering-and-multimodal-pretraining.md#sec-11-3). Before launching Stage 4 SFT, simply verify per-batch duration yield and purity, respect the `3.0` DNSMOS elbow, and spot-listen to rejected clips so soft voices and dialects are not pruned away (formulas for `E12-04/05` are folded below).

Below is a production multi-turn speech SFT JSONL record formatted for `ms-swift` or `LLaMA-Factory` alongside its `labels = -100` loss mask. Only assistant response spans contribute to cross-entropy gradients; system prompts and user audio frames are masked to `-100` so the model never fits caller background noise:

```json
{"messages": [
  {"role": "system",    "content": "You are a concise voice weather assistant. Reply in under 15 words."},
  {"role": "user",      "audio": "turn1_user.wav", "content": "<|audio|>Will it rain in Shanghai tomorrow?"},
  {"role": "assistant", "content": "Shanghai will be partly cloudy turning clear tomorrow; bring a light jacket."},
  {"role": "user",      "audio": "turn2_user.wav", "content": "<|audio|>So do I need an umbrella?"},
  {"role": "assistant", "content": "Rain chance is below ten percent, so leave the umbrella at home."}
]}
```

```text
# System prompt and turn 1 (system prompt and user input masked; only the assistant reply counts)
token : [system prompt]    [user turn 1 <|audio|>]   [assistant turn 1]
label : [-100, ..., -100]  [-100, ..., -100]         [tok_1, ..., <eos>]
loss  : Ignored (w = 0)    Ignored (no user noise)   Cross-entropy (w=1)

# Turn 2 continuation (again only the assistant reply carries cross-entropy)
token : [user turn 2 <|audio|>]   [assistant turn 2]
label : [-100, ..., -100]         [tok_k, ..., <eos>]
loss  : Ignored (no user noise)   Cross-entropy (w=1)
```

<details data-pdf-mode="open-compact"><summary>Verification Reference: SFT Ingestion Quality Gate Metrics (for E12-04 and E12-05)</summary>

Let raw clips be $\mathcal{S}_0$, stage-$k$ survivors be $\mathcal{S}_k \subseteq \mathcal{S}_{k-1}$ ($k = 1, \dots, 6$), clip durations be $d_i > 0$, and clean indicators be $c_i \in \{0, 1\}$:

$$
\eta_k = \frac{\sum_{i \in \mathcal{S}_k} d_i}{\sum_{i \in \mathcal{S}_0} d_i}, \qquad
\mathrm{Prec}_k = \frac{1}{|\mathcal{S}_k|}\sum_{i \in \mathcal{S}_k} c_i, \qquad
\mathrm{Contam}_k = 1 - \mathrm{Prec}_k
\tag{12-6}
$$

On the 4,000 simulated clips (`15.2 h`) in `E12-04/05`, six-stage survival is `36.2%` with `98.6%` purity; pushing the threshold to `3.5` or `4.0` slashes duration survival to `21.7%` and `4.2%`.

</details>

<a name="sec-12-2-2"></a>

### 12.2.2 Synthetic Spoken Dialogue Pipelines and Multi-Stream Loss Masking

Large-scale real recordings of multi-turn voice assistants handling barge-ins and acoustic chains of thought are scarce. Modern SFT datasets therefore rely on a four-step synthesis pipeline. First, **spoken rewriting** strips Markdown tables and code blocks while adding natural pauses and backchannels (**VoiceAssistant-400K** `2408.16725`, **InstructS2S-200K** `2409.06666`). Second, **multi-voice rendering or direct token shortcuts** assign diverse voices to user turns and one consistent persona voice to the assistant (**GLM-4-Voice** generates discrete speech tokens straight from text, skipping waveforms). Third, **dual-track duplex mixing** places user and assistant channels on a shared clock with realistic barge-ins and room impulse responses (RIR). Fourth, **CoT and edit-preference generation** builds structured reasoning and style edits (**Audio-Reasoner** `2503.02318`, **Step-Audio-EditX** `2511.03601`).

When dual-stream, multi-codebook sequences enter autoregressive cross-entropy, **loss masking and codebook weighting** decide whether silence and high-frequency noise drown out semantics. Hold one skeleton in mind:

> **Three-Part Loss Skeleton**: `Total Loss = -(1 / Total Active Weight) × Sum over frames [ (1) Assistant Text + Audio Switch × ( (2) Layer-1 Semantic Codebook + (3) Layers 2..Q Acoustic Residuals ) ]`

Three hard rules govern every frame. First, **mask the user microphone stream $U_t$ to `0`**—it is conditioning input, and predicting it wastes capacity on user background noise. Second, **halve assistant `<PAD>` silence tokens to `0.5`**—weight `0` makes the assistant never stop talking, while weight `1` lets long pauses dilute real words (Moshi confirmed `0.5` as the stable midpoint). Third, **weight Layer-1 semantics against acoustic residuals at `10 : 1`**.

Write $\pi_\theta$ for the multi-stream policy over sequence length $T$, where a tilde `~` marks codebook-delayed audio streams (Chapter 6 delay pattern):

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
\tag{12-7}
$$

Here $\mathcal{H}_{<t}$ is causal multi-stream history, $W_t$ is the assistant text token, and $m_t^{\mathrm{txt}} \in \{0, 0.5, 1\}$ is the text/silence mask. Terms $\tilde{V}_{t,1}$ and $\tilde{V}_{t,2..Q}$ denote Layer-1 semantic and Layers `2..Q` acoustic residual codes, $\mathbb{I}_{\mathrm{aud}} \in \{0, 1\}$ toggles audio loss (off in MiMo-Audio Stage 1, on in Stage 2), typical weights are $\alpha_{\mathrm{txt}} : \alpha_{\mathrm{sem}} : \alpha_{\mathrm{aco}} = 1 : 10 : 1$, and $Z_w$ normalizes active weight.

> **Quick Mental Math (Why Layer-1 Semantics Needs a `10 : 1` Boost)**: Suppose an 8-codebook audio model already predicts Layer-1 semantics well (cross-entropy `3`), while the other seven high-entropy acoustic residual layers sit at `5`.
>
> - **Equal weighting across 8 layers**: Average audio loss is $(3 + 7 \times 5) / 8 = 38 / 8 = \mathbf{4.75}$. The seven acoustic layers hijack **`88%` (7/8)** of the gradient, so the model polishes breath hiss while skipping words.
> - **Apply `10 : 1` semantic weighting**: Layer-1 claims $10 / (10 + 7) \approx \mathbf{59\%}$ of audio weight, dropping weighted audio loss to $(10 \times 3 + 7 \times 5) / 17 = 65 / 17 \approx \mathbf{3.82}$ and handing over half the gradient back to words and prosodic structure (`E12-06`).

![Figure 166: Multi-stream SFT loss-weight matrix (Eq. 12-7) and global overview of the five anti-forgetting defenses against the voice tax](../figures_en/fig166_concept_multistream_sft_mask_antiforget.png)

In Figure 166(a), the user microphone row is grayed out at `0.0` so background noise never consumes capacity, while Layer-1 semantics towers over acoustic residual rows to protect intelligibility. Panel `(b)` organizes the five defenses—pick MoLoRA or self-distillation for zero text drop, or `50%` text replay plus Thinker–Talker decoupling for deep full-parameter speech tuning.

<a name="sec-12-2-3"></a>

### 12.2.3 Variable-Length `varlen` Block-Diagonal Packing and Compute Savings

Spoken Stage 4 batches mix 2-second quick replies with 40-second explanations. Naive padding is like **dispatching four 100-seat buses for passenger groups of `[10, 12, 15, 100]`**—three buses run mostly empty. FlashAttention `varlen` packing seats everyone tightly inside one train car and drops invisible partitions (`cu_seqlens` block-diagonal masks plus per-segment RoPE resets) between dialogues so zero seats go to waste and zero conversations bleed together.

With clip duration $d_i$ and frame rate $f_r$, sequence length is $L_i = \lceil d_i f_r \rceil$. Padding waste and quadratic self-attention speedup follow directly:

$$
W_{\mathrm{pad}} = 1 - \frac{\sum_{i=1}^{B} L_i}{B \cdot L_{\max}}, \qquad
\mathrm{Speedup}_{\mathrm{attn}} = \frac{\sum_{b} B_b L_{\max, b}^{2}}{\sum_{i} L_i^{2}}
\tag{12-8}
$$

Here $B$ is batch size, $L_{\max}$ is the longest sequence in the batch, and $B_b, L_{\max, b}$ are the sample count and max length of bucket $b$.

For `[10, 12, 15, 100]`, valid tokens total `137` out of `400` padded slots (**`66%`** waste), inflating quadratic attention from `10,469` to `40,000` (**`3.8×`** wasted work). On the 512 heavy-tailed `1–45 s` dialogues in `E12-07`, naive padding wastes `68.5%`, 8-bucket Lhotse sampling cuts waste to `20.2%` (`3.9×` speedup), and **FlashAttention `varlen` crushes waste to `0.9%` (`6.5×` speedup)** with zero cross-clip leakage. Never omit `cu_seqlens` or segment RoPE resets, or timbre and room noise from the preceding clip will contaminate the current turn.

---

<a name="sec-12-3"></a>

## 12.3 Offline Preference Alignment: DPO Sign-Flip Trap, SimPO Fix, and KTO

Even after Stage 4 SFT, autoregressive speech models suffer **exposure bias**: training always conditions on clean ground-truth prefixes, whereas one slightly off-key acoustic token at inference snowballs into skipped words, stuttering loops, or flat delivery. Offline preference optimization pushes the policy toward clear, natural speech straight from static preference logs—no live rollouts or online judges required.

<a name="sec-12-3-1"></a>

### 12.3.1 DPO Core Intuition, Closed-Form Objective, and the Integer Duration Sign-Flip Trap

**Direct Preference Optimization (DPO, Rafailov et al., `arXiv:2305.18290`)** converts static win-loss pairs $(x, y_w, y_l)$ ($y_w \succ y_l$ for the same prompt $x$) into a clean binary cross-entropy loss, eliminating the separate reward model entirely.

**Core intuition: why does $\pi_{\mathrm{ref}}\exp(r/\beta)$ let us cancel out the reward model?**

**Step 1 — What does the optimal policy look like?** Maximizing reward $r(x, y)$ while staying close to reference policy $\pi_{\mathrm{ref}}$ under KL penalty $\beta_{\mathrm{DPO}}$ admits a unique closed-form Gibbs reweighting solution:

$$
\pi^*(y \mid x) = \frac{1}{Z(x)}\,\pi_{\mathrm{ref}}(y \mid x)\,\exp\!\left(\frac{r(x, y)}{\beta_{\mathrm{DPO}}}\right)
$$

Here $\pi^*(y \mid x)$ is the optimal policy, $\pi_{\mathrm{ref}}(y \mid x)$ is the frozen reference probability, $r(x, y)$ is the latent reward, $\beta_{\mathrm{DPO}} > 0$ controls KL stiffness, and $Z(x)$ is the normalizing partition function over all possible replies. In plain English: **start from the old model's probability $\pi_{\mathrm{ref}}(y \mid x)$, multiply high-scoring replies by a large factor $\exp(r(x,y)/\beta_{\mathrm{DPO}})$ and weak replies by a small factor, then divide by the total sum $Z(x)$ so probabilities sum back to `1`.**

**Step 2 — Invert for reward and watch $Z(x)$ vanish**: Taking logs gives $r(x,y) = \beta_{\mathrm{DPO}}\ln\frac{\pi^*(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)} + \beta_{\mathrm{DPO}}\ln Z(x)$. Computing $Z(x)$ over every possible audio sequence is intractable. Because DPO **only subtracts the loser's score from the winner's score for the exact same prompt $x$**, the identical $\beta_{\mathrm{DPO}}\ln Z(x)$ terms cancel out cleanly—turning the policy's own log-probability ratio into an implicit judge.

This yields the DPO implicit reward margin $\Delta_{\mathrm{DPO}}$, objective, and adaptive gradient:

$$
\begin{aligned}
\Delta_{\mathrm{DPO}}(\theta; x, y_w, y_l)
&= \beta_{\mathrm{DPO}} \ln\frac{\pi_\theta(y_w \mid x)}{\pi_{\mathrm{ref}}(y_w \mid x)}
 - \beta_{\mathrm{DPO}} \ln\frac{\pi_\theta(y_l \mid x)}{\pi_{\mathrm{ref}}(y_l \mid x)}, \\
\mathcal{L}_{\mathrm{DPO}}(\theta)
&= -\mathbb{E}_{(x, y_w, y_l)\sim\mathcal{D}}\!\left[\ln \sigma\!\left(\Delta_{\mathrm{DPO}}(\theta; x, y_w, y_l)\right)\right]
\end{aligned}
\tag{12-9}
$$

Here $\Delta_{\mathrm{DPO}}$ is the implicit reward margin comparing winner $y_w$ against loser $y_l$ under $\pi_\theta$ and $\pi_{\mathrm{ref}}$. Differentiating Eq. `(12-9)` with respect to sequence log-probabilities yields the adaptive gradients:

$$
\frac{\partial \mathcal{L}_{\mathrm{DPO}}}{\partial \ln\pi_\theta(y_w \mid x)} = -\beta_{\mathrm{DPO}}\,\sigma(-\Delta_{\mathrm{DPO}}), \qquad
\frac{\partial \mathcal{L}_{\mathrm{DPO}}}{\partial \ln\pi_\theta(y_l \mid x)} = +\beta_{\mathrm{DPO}}\,\sigma(-\Delta_{\mathrm{DPO}})
\tag{12-10}
$$

Here $\pi_\theta$ and $\pi_{\mathrm{ref}}$ are joint sequence probabilities under current and frozen policies, $\beta_{\mathrm{DPO}} > 0$ (typically `0.1–0.5`) controls reference tightness, and $\sigma(u) = 1/(1+e^{-u})$ is the sigmoid function. The adaptive weight $\sigma(-\Delta_{\mathrm{DPO}})$ works like a smart brake: when the ranking is inverted ($\Delta_{\mathrm{DPO}} < 0$), push approaches full strength `1`; once a safe positive margin opens up, push fades smoothly toward `0`.

**The lethal audio pitfall: DPO's duration sign-flip trap.** During training, per-step log-probability shifts on both winner and loser often turn **negative together** ("likelihood displacement": pushing down a similar loser drags the winner down too). Because sequence log-likelihood sums across every step, a naturally paced longer winner easily flips negative—for instance, 5 good steps at `-1` sum to `-5` and lose to 2 rushed bad steps at `-2` (`-4`), giving margin `-1 < 0`. At `25 Hz`, a 30-second answer adds `375` extra steps over a 15-second readout, pushing raw DPO into a speed-reading machine.

![Figure 12-SVG-2: Audio DPO duration-bias sign flip vs. SimPO length-normalized margin](../figures_en/svg/svg_ch12_dpo_vs_simpo.svg)

In Figure 12-SVG-2(a), raw DPO sums log-likelihoods across a `25 Hz` 30-second winning clip (`750` tokens) against a 15-second loser (`375` tokens), letting double duration pull the better clip into a deep negative margin. Panel `(b)` divides each clip by length to recover a per-token mean scale (`-1.10` vs. `-1.35`, scaling to `-2.20` vs. `-2.70` at $\beta_{\mathrm{SimPO}} = 2.0$), leaving a crisp **`+0.20`** net margin after deducting $\gamma = 0.3$. Default to SimPO whenever utterance duration ratios exceed `1.5×` or GPU memory is tight.

<details data-pdf-mode="open-compact"><summary>Further Reading: Audio DPO Variants and Winner-NLL Displacement Anchoring</summary>

1. **Audio DPO lineage**: **SpeechAlign** (`2404.05600`, iterative human-vs-synthetic alignment), **Tango 2** (`2404.09956`, sound-effect diffusion DPO), **Emo-DPO** (`2409.10157`, emotion intensity control), **FPO / INTP** (`2502.02950` / `2505.04113`, word-level and hard-case repair), **ARDM-DPO** (`2509.18928`), and **OpenOmni / Step-Audio-AQAA / UltraVoice** (`2501.04561` / `2506.08967` / `2510.22588`).
2. **Guarding against likelihood displacement**: Because Eq. `(12-9)` depends only on the win-loss difference, both absolute probabilities can drift downward together. Production recipes often add a lightweight winner NLL anchor $-\lambda_{\mathrm{NLL}}\frac{1}{|y_w|}\ln\pi_\theta(y_w\mid x)$ (full variational derivation in [Appendix C §23.1](23_appendix-advanced-math.md#sec-23-1)).

</details>

<a name="sec-12-3-2"></a>

### 12.3.2 SimPO Length-Normalized Margin Fix, Case-04 Listening Walkthrough, and Naming Disambiguation

How do you cure DPO's duration sign flip for good? The fix is disarmingly direct: **if two utterances have different lengths, stop comparing totals—divide each by its own step count and compare average score per step.** **Simple Preference Optimization (SimPO, Meng et al., `arXiv:2405.14734`)** uses length-normalized average log-likelihood as the implicit reward minus a positive target margin $\gamma > 0$. It eliminates duration bias and drops the frozen reference model $\pi_{\mathrm{ref}}$, cutting preference VRAM nearly in half:

$$
\mathcal{L}_{\mathrm{SimPO}}(\theta)
= -\mathbb{E}_{(x, y_w, y_l)\sim\mathcal{D}}\!\left[
\ln\sigma\!\left(
\frac{\beta_{\mathrm{SimPO}}}{|y_w|}\ln\pi_\theta(y_w \mid x)
- \frac{\beta_{\mathrm{SimPO}}}{|y_l|}\ln\pi_\theta(y_l \mid x)
- \gamma
\right)
\right]
\tag{12-11}
$$

Here $\lvert y_w \rvert$ and $\lvert y_l \rvert$ are winner and loser token lengths, $\beta_{\mathrm{SimPO}}$ (typically `2.0–2.5`) scales sharpness, and $\gamma > 0$ (typically `0.3–1.0`) enforces a clear safety gap so updates do not stop at tiny noisy wins.

#### Case-04: Real Unequal-Duration Listening Pair and Integer Walkthrough (DPO `-10` → SimPO `+0.3`)

Put on headphones and listen to the five real WAV clips below (lower volume first). Notice the **`2.4×` duration spread** on the exact same sentence across emotions, plus the contrast between natural pacing and robotic flattening:

| Reference Clip (`16 kHz` WAV) | Duration | Preference-Alignment Role & Listening Cues |
|---|---:|---|
| [emo_same_text_sad.wav](../assets/audio/v2/scenes/emo_same_text_sad.wav) | **`4.99 s`** | **Long expressive winner**: slow, measured delivery with natural pauses—`2.4×` the frame count of the rushed version |
| [emo_same_text_angry.wav](../assets/audio/v2/scenes/emo_same_text_angry.wav) | **`2.09 s`** | **Short rushed loser**: clipped, hurried delivery under half the frame count with harsher per-frame quality |
| [emo_same_text_neutral.wav](../assets/audio/v2/scenes/emo_same_text_neutral.wav) | `3.24 s` | **Neutral pace anchor**: standard speaking rate used to audit post-alignment pacing drift before launch |
| [ch10_prosody_kl_guarded_natural.wav](../codes/chapters/ch10/audio/ch10_prosody_kl_guarded_natural.wav) | `2.20 s` | **Fluent natural winner**: preserves rich intonation contour ($f_0$ std `54.7 Hz`) |
| [ch10_wer_reward_hacking_robotic.wav](../codes/chapters/ch10/audio/ch10_wer_reward_hacking_robotic.wav) | `3.20 s` | **Robotic chant loser**: rigid pauses and flattened pitch ($f_0$ std collapses to `16.9 Hz`) |

> **15-Second Integer Walkthrough (`40`-frame expressive winner vs. `20`-frame rushed loser)**: Consider a `2 : 1` duration pair where the natural winner $y_w$ spans **`40` frames** at **`-1.0`** log-likelihood per frame, while the rushed loser $y_l$ spans **`20` frames** at a clearly worse **`-1.5`** per frame:
>
> - **Raw DPO flips sign** (aligned reference baseline, $\beta = 1$): winner sum $40 \times (-1.0) = \mathbf{-40}$ vs. loser sum $20 \times (-1.5) = \mathbf{-30}$, yielding margin $\Delta_{\mathrm{DPO}} = (-40) - (-30) = \mathbf{-10 < 0}$. DPO punishes the natural utterance and rewards rushed speech!
> - **SimPO restores the sign** ($\beta_{\mathrm{SimPO}} = 1$, target margin $\gamma = 0.2$): winner mean $-40 / 40 = \mathbf{-1.0}$ vs. loser mean $-30 / 20 = \mathbf{-1.5}$. The mean gap is $(-1.0) - (-1.5) = +0.5$, and subtracting $\gamma = 0.2$ leaves a positive margin of **`+0.3 > 0`** (`E12-09` verifies exact length invariance across `160 vs 80` and `320 vs 160` pairs).

Keep two boundaries in mind. Because SimPO drops $\pi_{\mathrm{ref}}$, long runs or high learning rates can drift timbre and pacing—use small learning rates and early stopping. For **naming disambiguation**, **SimPO** (`2405.14734`) is offline preference optimization, whereas simultaneous translation paper `arXiv:2610.35042` (originally drafted as `SimPOTrans`, now renamed **SimEvolve**) is an unrelated algorithm.

<a name="sec-12-3-3"></a>

### 12.3.3 KTO Unpaired Prospect-Theory Preference and Loss Aversion

Real voice customer-service and TTS logs rarely contain paired A/B recordings of the exact same sentence. Instead, they overflow with **isolated binary clicks**—thumbs-down on a harsh glitch, thumbs-up on a smooth reply. **Kahneman–Tversky Optimization (KTO, Ethayarajh et al., `arXiv:2402.01306`)** translates prospect-theory **loss aversion**—listeners hate one harsh crackle more than they enjoy one clean utterance—straight into an unpaired loss over single samples $(x, y, s \in \{+1, -1\})$:

$$
\mathcal{L}_{\mathrm{KTO}}(\theta)
= \mathbb{E}_{(x, y, s)}\!\left[
\mathbb{I}[s=+1]\,\lambda_D\!\left(1 - \sigma\!\left(\beta_{\mathrm{KTO}}(r_{\mathrm{KL}} - z_0)\right)\right)
+ \mathbb{I}[s=-1]\,\lambda_U\!\left(1 - \sigma\!\left(\beta_{\mathrm{KTO}}(z_0 - r_{\mathrm{KL}})\right)\right)
\right]
\tag{12-12}
$$

Here $r_{\mathrm{KL}} = \ln\frac{\pi_\theta(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}$ is the single-clip log-likelihood ratio, $z_0 = \max(0, \operatorname{sg}(\mathbb{E}[r_{\mathrm{KL}}]))$ is the stop-gradient batch baseline, $\beta_{\mathrm{KTO}} \in [0.1, 0.5]$ controls sharpness, and $\lambda_D = 1.0, \lambda_U = 1.33$ weight desirable and undesirable clips.

Three plain ideas explain KTO completely. First, **$z_0$ acts as a moving passing bar**—it must carry stop-gradient (`sg`), or the optimizer cheats by inflating $z_0$. Second, **reversing the subtraction aligns both branches**: desirable clips push $r_{\mathrm{KL}} - z_0$ up, while undesirable clips push $z_0 - r_{\mathrm{KL}}$ up by suppressing bad probabilities. Third, **bounded noise resistance plus `1.33×` glitch aversion**: loss stays capped in $[0, \lambda]$ so mislabeled outliers saturate safely, while thumbs-down audio receives a one-third heavier penalty.

In `E12-10` ($\beta_{\mathrm{KTO}}=0.2, z_0=0.25$), a liked sample incurs loss `0.46` while a disliked glitch carries `1.33` weight to reach `0.58`. Production batches must lock the effective weight ratio $\frac{\lambda_D n_D}{\lambda_U n_U}$ inside **`[1, 4/3]`** to prevent single-sided collapse. Notable audio extensions include token-level **TKTO** (`2510.05799`, cutting Japanese ambiguous-reading CER by `54%` relative), alongside uncertainty- and multi-objective methods **UNO** (`2406.00654`), **RIO** (`2407.02243`), and **MPO** (`2509.00685`).

![Figure 157: DPO duration-scaling sign-flip trap vs. SimPO length-invariant margin and KTO asymmetric loss-aversion curves](../figures_en/fig157_ch10_dpo_duration_bias_simpo_kto.png)

Figure 157(a) tracks margin as the winner-to-loser duration ratio climbs: DPO crosses zero and flips negative past `1.23×`, while the green SimPO curve stays flat at `+0.20`, immune to length spread. Panel `(b)` displays prospect-theory asymmetry—for equal deviations, the red undesirable curve ($\lambda_U = 1.33$) sits consistently above the blue desirable curve ($\lambda_D = 1.0$), hitting glitches harder.

#### One-Page Selection Table: `DPO / SimPO / KTO`

| Algorithm | Data Format | Needs $\pi_{\mathrm{ref}}$? | Length Bias & Guardrails | Best Audio Use Case |
|---|---|---|---|---|
| **DPO** (Eq. `12-9`) | Win-loss pairs $(x, y_w, y_l)$ | Yes (2× model VRAM) | Flips past `1.25×` length ratio; pair matched lengths + winner NLL anchor | Matched-length prosody polish and emotion ranking |
| **SimPO** (Eq. `12-11`) | Win-loss pairs $(x, y_w, y_l)$ | **No** (saves ~50% VRAM) | **Zero length bias**; no KL anchor, so use low LR and early stop | Unequal-length spoken dialogue; tight-VRAM omni alignment |
| **KTO** (Eq. `12-12`) | Unpaired $(x, y, \pm 1)$ | Yes | Noise-robust; enforce `sg(z_0)` and lock $\frac{\lambda_D n_D}{\lambda_U n_U}\in[1, 4/3]$ | Repairing glitches from raw thumbs-up/down production logs |

<a id="omni-mini-8a"></a>

> **Omni-Mini Zero-GPU Station 8a / 9 (Day 12 · Text-Replay Knee & DPO Gradients)**
>
> Continuing from [Station 7](10_voice-agent-engineering.md#omni-mini-7), run `python3 -m codes.chapters.ch10.chapter10_experiments --lang en --exercise E12-02` and `--exercise E12-08` to reproduce the replay knee and DPO margins. Implement `todo_e10_02_text_replay_pareto` and `todo_e10_08_dpo_margin_and_grad` in `codes/chapters/ch10/student/stubs.py`, verify via `--mode student --check-student`, then proceed to [Chapter 13 · Station 8b](13_audio-reinforcement-learning.md#omni-mini-8b).

---

<a name="sec-12-4"></a>

## 12.4 Failure Boundaries, Offline Frameworks, and Runnable Workshop

<a name="sec-12-4-1"></a>

### 12.4.1 Five Falsifiable Failure Boundaries for Core Chapter Mechanisms

1. **Under-replayed full fine-tuning**: Compare math, format adherence, and audio on separate validation suites at equal optimizer steps; low replay (`< 10%`) in full SFT triggers severe forgetting over long runs.
2. **Equal-weighted RVQ codebooks**: Failing to upweight Layer-1 semantics (`10 : 1`) on 8-layer audio lets high-entropy acoustic residuals absorb nearly 90% of gradient, causing skipped words.
3. **Packing without `cu_seqlens`**: Concatenating dialogues without block-diagonal masks and segment RoPE resets causes cross-utterance timbre and background-noise bleed.
4. **Unchecked DPO duration skew**: Running DPO on unequal lengths flips natural long replies into rushed monotone; always audit matched-content pace distributions before launch.
5. **Imbalanced KTO batches or missing stop-gradient**: Letting effective positive/negative ratio drift outside `[1, 4/3]` or dropping `sg(z_0)` drives one-sided collapse and audio distortion.

<a name="sec-12-4-2"></a>

### 12.4.2 Offline Fine-Tuning Frameworks and Runnable Workshop

Framework versions and supported model matrices are kept live in the [Ecosystem Dashboard](../site_en/ecosystem.html#tab-repos). For hands-on curation, `50%` text replay, and lightweight LoRA without GPUs, open the bundled workshop **[`workshops/03_omni_sft_data_and_lora/`](../workshops/README_EN.md)** (`curate_audio_pipeline.py`, `tiny_projector_replay.py`, and `run_sft_workflow.py`). Multi-GPU YAML configs live in [HB-03 §2](../codes/chapters/ch00/research_en/03_training_sft_and_rl_recipes.md#sec-2) and [HB-07 Workshop 3](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md#ws-03):

| Offline Framework | Core Positioning | Best Starting Point |
|---|---|---|
| **`ms-swift`** | Native Qwen2.5/3-Omni and MiniCPM-o SFT / DPO / SimPO / KTO | Fastest route to multi-GPU omni alignment |
| **`LLaMA-Factory`** | Unified YAML and WebUI across LoRA / QLoRA / DPO / SimPO / KTO | Mid-scale research repro and single-GPU ablations |
| **`TRL`** | Lightweight Hugging Face trainers for custom loss overrides | Custom multi-stream masks and preference variants |
| **`Lhotse` + `SLAM-LLM`** | Million-hour Shar sharding, bucketing, and modular speech adapters | Data preprocessing pipelines and lightweight encoder tests |

**Bundled Runnable Workshop ([`workshops/03_omni_sft_data_and_lora/`](../workshops/README_EN.md))**: Connects Chapters 11–12 curation, replay, and LoRA into a zero-GPU loop in three steps:

| Script (`workshops/03_omni_sft_data_and_lora/src/`) | Core Action | Chapter Link & Acceptance Signal |
|---|---|---|
| `curate_audio_pipeline.py` | Runs clipping, overlap, DNSMOS gates, and 4-layer license checks | Ch. 11 §11.2–§11.3 & §12.2.1; verifies zero NC leaks and clean reject pool |
| `tiny_projector_replay.py` | Contrasts `0%` zero-replay vs. `50%` text-replay projector/LoRA runs | §12.1.2–§12.1.3; verifies text-retention vs. audio-accuracy trade-off |
| `run_sft_workflow.py` | Chains curation, sharded packing, replay tuning, and offline checks | §12.2–§12.4; outputs matched-content speaking-rate and pause audit |

**Minimal Pre-Launch DPO / SimPO Audit Checklist**:

- **Matched-content speaking-rate check**: Prepare 20 identical-text pairs comparing natural pauses against rushed readouts; verify that aligned per-token log-likelihoods and sampled durations do not drift faster or clip pauses.
- **Winner likelihood monitor**: Track absolute $\ln\pi_\theta(y_w\mid x)$ during DPO; if both winner and loser fall sharply together, strengthen the winner NLL anchor or cut learning rate.
- **Pure-text regression gate**: Run text math and format-adherence suites on every SFT or preference checkpoint to guarantee the voice tax stays inside product bounds.

### Hands-On Workshop and Standalone Workbook (E12-01–E12-10, 10 Exercises)

> To keep the core chapter focused on principles without spoiling solutions inline, all **10 zero-GPU exercises (`E12-01`–`E12-10`)** live in Volume III.
>
> - **End-to-end runnable workshop**: Run [`workshops/03_omni_sft_data_and_lora/`](../workshops/README_EN.md) for curation, projector alignment, and `50%` text replay, or run `.venv/bin/python scripts/omni_lab.py toy 08` to test distribution preservation.
> - **Open full workbook & step-by-step solutions**: [Chapter 12: Multimodal SFT, Anti-Forgetting Defenses & Offline Preference Alignment Workbook (10 exercises)](../exercises_en/ex12_multimodal-sft-and-preference.md)
> - **Verify student code**: `.venv/bin/python scripts/omni_lab.py check E12-02` or `check ch12`

> **Three-Sentence Handoff to Chapter 13**
>
> 1. **What this chapter delivered**: Five anti-forgetting defenses, semantics-first multi-stream SFT masks, bleed-free `varlen` packing, and length-safe SimPO/KTO offline preference alignment.
> 2. **What carries forward**: A sturdy SFT reference policy $\pi_{\mathrm{ref}}$ that follows complex spoken formats, preserves text intelligence, and produces stable offline-aligned speech.
> 3. **What Chapter 13 unlocks**: Static preference logs always hit a ceiling—when we optimize non-differentiable WER, speaker similarity, or barge-in timing online, why can an overnight run slash WER to `3%` yet sound like an airport-PA chanting robot?

## Primary References and Further Reading

1. **Multimodal SFT, Adherence, and Anti-Forgetting**: Żelasko, P. et al. (2021), *Lhotse* ([arXiv:2110.12561](https://arxiv.org/abs/2110.12561)); Tang, C. et al. (2023), *SALMONN* ([arXiv:2310.13289](https://arxiv.org/abs/2310.13289)); He, H. et al. (2024), *Emilia* ([arXiv:2407.05361](https://arxiv.org/abs/2407.05361)); Xie, Z. & Wu, C. (2024), *VoiceAssistant-400K* ([arXiv:2408.16725](https://arxiv.org/abs/2408.16725)); Fang, Q. et al. (2024), *InstructS2S-200K* ([arXiv:2409.06666](https://arxiv.org/abs/2409.06666)); Défossez, A. et al. (2024), *Moshi* ([arXiv:2410.00037](https://arxiv.org/abs/2410.00037)); Held, W. et al. (2024), *DiVA* ([arXiv:2410.02678](https://arxiv.org/abs/2410.02678)); Chen, Y. et al. (2024), *VoiceBench* ([arXiv:2410.17196](https://arxiv.org/abs/2410.17196)).
2. **Omni Anti-Forgetting Bases and Benchmarks**: Wang, X. et al. (2024), *Freeze-Omni* ([arXiv:2411.00774](https://arxiv.org/abs/2411.00774)); Zeng, A. et al. (2024), *GLM-4-Voice* ([arXiv:2412.02612](https://arxiv.org/abs/2412.02612)); Abouelenin, A. et al. (2025), *Phi-4-Multimodal* ([arXiv:2503.01743](https://arxiv.org/abs/2503.01743)); Xu, J. et al. (2025), *Qwen2.5/3-Omni* ([arXiv:2503.20215](https://arxiv.org/abs/2503.20215), [arXiv:2509.17765](https://arxiv.org/abs/2509.17765)); Xie, Z. et al. (2025), *Audio-Reasoner* ([arXiv:2503.02318](https://arxiv.org/abs/2503.02318)); Gao, Y. et al. (2025), *IFEval-Audio* ([arXiv:2505.16774](https://arxiv.org/abs/2505.16774)); Lu, K.-H. et al. (2025), *Speech-IFEval* & *DeSTA2.5-Audio* ([arXiv:2505.19037](https://arxiv.org/abs/2505.19037), [arXiv:2507.02768](https://arxiv.org/abs/2507.02768)); Lin, Y. et al. (2025), *VERA* ([arXiv:2509.26542](https://arxiv.org/abs/2509.26542)); Cuervo, S. et al. (2025), *SALAD* ([arXiv:2510.13632](https://arxiv.org/abs/2510.13632)); MiMo-Audio Team (2025), *MiMo-Audio* ([arXiv:2512.23808](https://arxiv.org/abs/2512.23808)); Cui, J. et al. (2026), *MiniCPM-o 4.5* ([arXiv:2604.27393](https://arxiv.org/abs/2604.27393)).
3. **Offline Preference Optimization (DPO / SimPO / KTO) Foundations**: Rafailov, R. et al. (2023), *DPO* ([arXiv:2305.18290](https://arxiv.org/abs/2305.18290)); Ethayarajh, K. et al. (2024), *KTO* ([arXiv:2402.01306](https://arxiv.org/abs/2402.01306)); Cideron, G. et al. (2024), *MusicRL* ([arXiv:2402.04229](https://arxiv.org/abs/2402.04229)); Zhang, D. et al. (2024), *SpeechAlign* ([arXiv:2404.05600](https://arxiv.org/abs/2404.05600)); Majumder, N. et al. (2024), *Tango 2* ([arXiv:2404.09956](https://arxiv.org/abs/2404.09956)); Meng, Y. et al. (2024), *SimPO* ([arXiv:2405.14734](https://arxiv.org/abs/2405.14734)); Chen, C. et al. (2024), *UNO* ([arXiv:2406.00654](https://arxiv.org/abs/2406.00654)); Anastassiou, P. et al. (2024), *Seed-TTS* ([arXiv:2406.02430](https://arxiv.org/abs/2406.02430)).
4. **2024–2026 Fine-Grained Audio Preference Alignment**: Hu, Y. et al. (2024), *RIO* ([arXiv:2407.02243](https://arxiv.org/abs/2407.02243)); Gao, X. et al. (2024), *Emo-DPO* ([arXiv:2409.10157](https://arxiv.org/abs/2409.10157)); Luo, R. et al. (2025), *OpenOmni* ([arXiv:2501.04561](https://arxiv.org/abs/2501.04561)); *FPO* ([arXiv:2502.02950](https://arxiv.org/abs/2502.02950)); *INTP* ([arXiv:2505.04113](https://arxiv.org/abs/2505.04113)); Huang, A. et al. (2025), *Step-Audio-AQAA* ([arXiv:2506.08967](https://arxiv.org/abs/2506.08967)); Xia, K. et al. (2025), *MPO* ([arXiv:2509.00685](https://arxiv.org/abs/2509.00685)); *ARDM-DPO* ([arXiv:2509.18928](https://arxiv.org/abs/2509.18928)); Kotoge, R. et al. (2025), *TKTO* ([arXiv:2510.05799](https://arxiv.org/abs/2510.05799)); Tu, W. et al. (2025), *UltraVoice* ([arXiv:2510.22588](https://arxiv.org/abs/2510.22588)); *Step-Audio-EditX* ([arXiv:2511.03601](https://arxiv.org/abs/2511.03601)); Tan, H. et al. (2026), *SimEvolve* (formerly `SimPOTrans`, [arXiv:2610.35042](https://arxiv.org/abs/2610.35042)).
