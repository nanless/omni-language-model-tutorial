# Chapter 11: Pre-Training, Data Engineering, SFT & Audio RL

🌐 [简体中文](../chapters/11_pretraining-data-rl.md) ｜ **English**

> **Prerequisites & Dual-Track Reading Guide**: This chapter sits at **Gate 2b+3** and assumes Chapter 0 foundations (log-likelihood, KL divergence, cross-entropy) together with task interfaces from Chapters 4–10 (omni backbones, ASR, TTS, audio reasoning, and full-duplex voice agents). The text follows a dual-track layout: **§11.1–§11.4** form the required engineering core (five-stage curriculum, anti-forgetting defenses, wild-audio curation and packing, offline preference optimization, and online audio RL); first-time readers may skip `[★★ Advanced]` **§11.5** (DuplexPO, MGRD, and distributed system stability). This chapter is the book's **single source of truth (SSOT)** for multi-stage pre-training, audio data pipelines, and autoregressive/streaming audio RL; policy-gradient variance and measure-theoretic proofs live in Appendix C §21.1, antithetic ELBO preference optimization (VRPO) for discrete diffusion audio LMs lives in Chapter 15 §15.3, and multi-GPU CLI recipes live in Layer-2 Handbook `HB-03` (`codes/chapters/ch00/research_en/03_training_sft_and_rl_recipes.md`). All 18 zero-GPU NumPy verification scripts live in [`chapter11_experiments.py`](../codes/chapters/ch11/chapter11_experiments.py).

| Reading Track | Recommended Coverage | Skip or Consult On Demand |
|---|---|---|
| **Core Engineering Track (First Pass)** | §11.1 5-stage curriculum & voice-tax defenses → §11.2 curation funnel & packing → §11.3 DPO/SimPO/KTO → §11.4 GRPO/GSPO/DiffRO → §11.6 | Skip §11.5 `[★★]` and Appendix C §21.1 on first pass |
| **Research & Systems Deep Dive** | Full chapter including §11.5 (DuplexPO FCDR, MGRD, MoE EP & ZeRO-2/3 VRAM) | Pair with Appendix C §21.1 proofs and Layer-2 Handbook `HB-03` |

The previous ten chapters unpacked representations, architectures, core tasks, and real-time interaction stacks for omni and speech language models. Yet two engineering chasms still separate an elegant architecture from a deployable model.

First is the **scale-versus-forgetting rift**: when feeding millions to hundreds of millions of hours of audio into a text LLM, how do we bridge modality rate mismatch without letting math, code, and instruction following collapse under the "voice tax"? Second is the **likelihood-versus-perception mismatch**: teacher-forced cross-entropy penalizes only token-level errors, leaving long-chain acoustic reasoning drift, flat TTS prosody, and aggressive full-duplex cut-ins unresolved.

This chapter follows the real production training loop of modern omni foundation models. Section §11.1 breaks down the five-stage curriculum, five anti-forgetting defenses, temperature-scaled mixing, and text-replay dynamics; §11.2 dissects million-hour wild-audio funnels (`Emilia-Pipe`, `Emilia2`, `YODAS v3`), synthetic dialogue engines, and streaming `varlen` packing.

Sections §11.3 and §11.4 serve as the book's sole home for audio RL, applying our five-step method to DPO, SimPO, KTO, GRPO, GSPO, and DiffRO alongside zero-variance collapse and reward hacking. Section §11.5 covers DuplexPO, MGRD, and distributed MoE stability for advanced readers, while §11.6 collects failure boundaries, a selection matrix, and 18 zero-GPU exercises.

---

<a name="sec-11-1"></a>

## 11.1 Five-Stage Multimodal Curriculum & Anti-Forgetting Defenses

Early speech LLMs simply bolted a frozen Whisper encoder onto a language model through an MLP adapter and fine-tuned on a few thousand hours of transcription QA. Large-scale empirical work between 2024 and 2026 confirmed that single-stage grafting triggers cross-modal gradient conflicts, short-task overfitting, and severe text degradation. Modern omni foundation models have converged on a disciplined **five-stage progressive curriculum**.

<a name="sec-11-1-1"></a>

### 11.1.1 Standard Five-Stage Curriculum & Flagship Blueprint Comparison

The five-stage curriculum obeys three principles: **gradual unfreezing, comprehension before generation, and likelihood before alignment**. Each stage tightly scopes trainable parameter subsets, loss masks, and cross-modal ratios so randomly initialized audio projectors never shatter pre-trained language weights with early gradient shocks.

![Figure 122 Global architecture of the five-stage multimodal training curriculum and anti-forgetting defenses](../figures_en/fig122_concept_five_stage_training.png)

Reading **Figure 122** from left to right traces parameter freezing and loss transitions across all five stages:

1. **Stage 1 (Modality Alignment Warmup)**: Freeze the pre-trained LLM backbone and train only audio encoders, vision encoders, and cross-modal projectors (MLP, Q-Former, or Patch Encoder). Datasets center on large-scale ASR pairs, audio captions, and image-text pairs, computing cross-entropy strictly on text target tokens to align `12.5–50 Hz` acoustic frames with text embedding geometry.
2. **Stage 2 (Interleaved Audio-Text Continual Pre-Training)**: Unfreeze the LLM backbone (or route via sparse MoE / mixture-of-LoRA adapters), feeding unsupervised audio, paired audio-text, and word/chunk-interleaved streams while expanding context windows from `8k` to `32k` or `256k` tokens. The decisive empirical rule is **mixing roughly `50%` pure text replay** to counteract language-reasoning decay.
3. **Stage 3 (Talker & Acoustic Codec LM Pre-Training)**: For models generating native speech, train an independent Talker, Depth Transformer, or Patch Decoder to autoregressively predict discrete acoustic codebooks (e.g., Mimi 8-layer RVQ, Qwen3-Omni 16-layer RVQ, or CosyVoice FSQ) conditioned on text hidden states or Inner Monologue prefixes.
4. **Stage 4 (Multimodal & Full-Duplex SFT)**: Fine-tune interactive conventions, persona adherence, and turn boundaries on ChatML spoken QA, multi-turn audiovisual dialogues, and dual-channel duplex corpora (such as Fisher calls upsampled to `24 kHz` plus synthetic barge-in and backchannel mixtures).
5. **Stage 5 (Preference Alignment & Verifiable RL Post-Training)**: Optimize each branch cleanly—Thinker uses off/on-policy distillation, GRPO, GSPO, and MGRD for grounded acoustic reasoning; Talker uses DPO, DiffRO, or flow-matching RL to cut hard-sentence WER and enrich prosody; full-duplex agents apply DuplexPO to calibrate interruption timing.

The table below compares verified training blueprints across nine representative open and flagship systems from 2024–2026 (full architectural dissections follow SSOT in Chapters 4, 7, and 9; here we focus strictly on training stages and scale):

| System & Verified Source | Pre-Training Scale & Stages 1–3 Curriculum | Stages 4–5 Alignment & RL | Key Training Highlight |
|---|---|---|---|
| **Spirit-LM** (`2402.05755`) | Llama-2 7B base; word-level forced-aligned interleaved speech-text plus unimodal text/speech continual pre-training | Zero-shot & few-shot cross-modal prompting | First proof that single-vocab word interleaving unifies speech-text space |
| **Moshi** (`2410.00037`) | Stage 1: `7M` h unsupervised audio (Whisper-v3 transcripts) + **`50%` text replay**; Stage 2: diarization-simulated multistream | Stage 3: `~2,000 h` Fisher `8→24 kHz` duplex SFT; Stage 4: `>20k h` synthetic dialogue SFT | Time-aligned Inner Monologue text prefix + `50%` text replay |
| **GLM-4-Voice** (`2412.02612`) | GLM-4-9B continual pre-training to **`1T` tokens**, mixing raw speech, **synthetic text-to-token interleaved streams**, and paired audio | Conversational speech SFT for emotion, intonation, rate, and dialect | Synthesizes discrete speech tokens directly, skipping costly vocoding |
| **Qwen2.5-Omni** (`2503.20215`) | Over **`1.2T` multimodal tokens** (`~300B` audio, `~100B` AV); frozen alignment → full interleaving → `32,768` long window | Thinker multimodal SFT; Talker 3-stage (continuation → **DPO** stability/prosody → multi-speaker SFT) | Decoupled Thinker–Talker consumes continuous hidden states without gradient clash |
| **Phi-4-Multimodal** (`2503.01743`) | Strictly frozen 3.8B Phi-4-Mini; Stage 1 trains encoder, projector, and $\mathrm{LoRA}_A$ on **`~2M` h** 8-language ASR | Stage 2 SFT on **`~100M`** weighted multi-task speech samples | Mixture-of-LoRAs (MoLoRA) guarantees zero text-capability degradation |
| **Kimi-Audio** (`2504.18425`) | Over **`13M` h** speech, music, and SFX + text; 3 sub-stages (unimodal → audio-text mapping → interleaving) | Curated + synthetic multi-task spoken dialogue & audio QA SFT | Hybrid `12.5 Hz` discrete semantic tokens + continuous Whisper features |
| **Audio Flamingo 3** (`2507.08128`) | 5-stage curriculum: alignment → core skills (`AudioSkills-XL`) → 10-min long window (`LongAudio-XL`) | On-demand CoT (`AF-Think`) → multi-turn multi-audio & speech chat (`AF3-Chat`) | Unified AF-Whisper encoder with progressive long-window stabilization |
| **Qwen3-Omni** (`2509.17765`) | Text-first + mixed multimodal pre-training (zero unimodal regression); 16-codebook streaming Talker + MTP (per-stage token counts `[not disclosed in paper]`) | Thinker: SFT → distillation → **GSPO** RL; Talker: multimodal continuation → **DPO** | Sequence-level GSPO stabilizes sparse MoE routing during RL |
| **MiMo-Audio** (`2512.23808`) | Over **`100M` h** scale; Stage 1 text loss only (Patch Enc `2e-4` vs. LLM `3e-5`); Stage 2 **`~5T` tokens** (`2.6T` text : `2.4T` audio) | Instruction SFT + explicit acoustic understanding/synthesis thinking | Crossing `100M` h at `6.25 Hz` unlocks emergent audio few-shot in-context learning |

One clear scaling law emerges across 2025–2026 systems: tens of thousands of supervised ASR hours only teach models to transcribe speech. True cross-task **few-shot audio in-context learning** emerges only when interleaved continual pre-training crosses tens to hundreds of millions of hours (Kimi-Audio `13M` h, MiMo-Audio `>100M` h) while compressing audio rates near text subword density (`6.25–12.5 Hz`).

<a name="sec-11-1-2"></a>

### 11.1.2 Five Engineering Defenses Against the "Voice Tax" & Catastrophic Forgetting

Injecting hearing into a strong text LLM exposes engineers to three tightly coupled failure modes:

1. **Modality Gap & "Voice Tax"**: Even when speech is heard flawlessly, end-to-end audio LLMs score sharply lower on spoken math and logic queries than on identical text prompts. VERA (`arXiv:2509.26542`) documents native spoken math accuracy plunging from `74.8%` to `6.1%`, corroborated by VoiceBench (`arXiv:2410.17196`) and $\tau$-Voice.
2. **Catastrophic Forgetting**: Updating full LLM weights directly on narrow speech distributions (ASR or short QA) rapidly overwrites world knowledge, coding skill, and safety alignment.
3. **Task Overfitting**: Even under LoRA, prolonged tuning on short transcriptions and captions suppresses emergent cross-modal reasoning and open-ended storytelling.

Practice across 2024–2026 crystallized **five complementary anti-forgetting defenses**, acting on parameter isolation, scaling regularization, target distributions, data ratios, and modular topology:

- **Defense 1 — Frozen Backbone + Modality-Routed Adapters (MoLoRA)**: Pioneered by **Phi-4-Multimodal** (`arXiv:2503.01743`) and **Freeze-Omni** (`arXiv:2411.00774`), locking `100%` of base text weights while activating dedicated audio $\mathrm{LoRA}_A$ and projectors exclusively on audio paths. Pure text prompts bypass audio adapters entirely, guaranteeing mathematically zero text drift.
- **Defense 2 — SALMONN Stage-3 Activation Tuning**: **SALMONN** (`arXiv:2310.13289`) showed that overfitted cross-modal emergence is masked rather than erased by excessive LoRA scaling: dialing LoRA scale $\alpha / r$ down toward `2.0` at inference restores story-telling from audio. Generating a handful of long cross-modal completions at reduced scale and fine-tuning for just `~12` steps at full scale permanently lifts the suppression.
- **Defense 3 — Self-Generated Cross-Modal Context Distillation**: External human or third-party audio SFT targets differ stylistically from the base LLM, pulling its distribution off-center under cross-entropy. **DiVA** (`arXiv:2410.02678`) feeds speech transcripts through the frozen base LLM as a teacher and minimizes KL divergence so the audio-conditioned student matches its own text distribution—beating early full-tuning baselines with `~3,500 h` at `<1%` compute. **DeSTA2.5-Audio** (`arXiv:2507.02768`) scales this to `5M` self-generated pairs (`DeSTA-AQA5M`).
- **Defense 4 — High-Ratio Pure Text Replay & Interleaved Continual Pre-Training**: Full-parameter unfreezing for deep acoustic reasoning requires sustained text replay in every batch. Industrial consensus converges near **`50%`**: Moshi retains `50%` pure text batches in Stage 1, MiMo-Audio trains Stage 2 on **`2.6T` text vs. `2.4T` audio (`~52%` text)**, and GLM-4-Voice synthesizes interleaved audio tokens straight from web text.
- **Defense 5 — Thinker–Talker & Sparse MoE Decoupling**: **Qwen2.5-Omni** and **Qwen3-Omni** confine semantic planning to the Thinker and isolate high-rate acoustic codebooks in a separate Talker, blocking fine-grained acoustic gradients from eroding core language features. Sparse MoE routing further partitions acoustic and textual capacity across specialized experts.

For self-generated context distillation (Defense 3), let $\mathbf{X}_a$ denote encoded audio, $\mathbf{X}_t$ its transcript or metadata prompt, $p_{\mathrm{ref}}(\cdot \mid \mathbf{X}_t)$ the frozen text teacher, and $p_\theta(\cdot \mid \mathbf{X}_a)$ the trainable audio student. Token-level forward KL distillation optimizes:

$$
\mathcal{L}_{\mathrm{distill}}(\theta)
= \frac{1}{L}\sum_{i=1}^{L} D_{\mathrm{KL}}\!\left(p_{\mathrm{ref}}\!\left(\cdot \mid \mathbf{X}_t, y_{<i}\right) \,\Big\|\, p_\theta\!\left(\cdot \mid \mathbf{X}_a, y_{<i}\right)\right)
\tag{11-1}
$$

Because the base model generates its own teacher distribution, aligning audio embeddings to equivalent text hidden states drives $\mathcal{L}_{\mathrm{distill}} \to 0$ without disturbing base style, safety boundaries, or reasoning chains.

<a name="sec-11-1-3"></a>

### 11.1.3 Five-Step Derivation: Temperature-Scaled Mixing & Text-Replay Forgetting Dynamics

During Stage 2 continual pre-training, teams must lock two critical hyperparameters: how to weight domains whose raw sizes differ by orders of magnitude (text, general speech, SFX, rare dialects), and whether pure text replay ratio $\rho_{\mathrm{txt}}$ belongs at `10%`, `50%`, or `80%`. We derive closed-form models for both via the five-step protocol.

**Step 1 (Information-Theoretic & Dynamical Intuition)**: Imagine scooping training batches from four water tanks. Scooping strictly proportional to tank volume starves a `1%` rare-dialect tank; scooping equally across all four rapidly drains and overfits the small tank. **Temperature-scaled sampling** provides a smooth exponent dial between those extremes.

Meanwhile, continual pre-training acts like a tug-of-war: audio updates pull weights away from the text optimum while text replay pulls them back, settling into a dynamic steady state.

**Step 2 (Minimal Hand Example, matching `E11-01`)**: Take two domains: high-resource $N_1 = 100$ and low-resource $N_2 = 1$. Natural low-resource share is $p_2(1) = 1/101 \approx 0.009901$. Setting mixing temperature $T_{\mathrm{mix}} = 2$ takes square roots ($100^{1/2} = 10$ and $1^{1/2} = 1$), lifting the rare domain's sampling probability to:

$$
p_2(2) = \frac{1^{1/2}}{100^{1/2} + 1^{1/2}} = \frac{1}{11} \approx 0.090909, \qquad
\kappa_2(2) = \frac{1/11}{1/101} = \frac{101}{11} \approx 9.1818
$$

Raising temperature from $1$ to $2$ amplifies rare-domain visibility more than ninefold while leaving the major domain with `90.9%` dominance.

**Step 3 (Step-by-Step Derivation & Limit Checks)**: Across $D$ positive-size domains $\{N_d\}_{d=1}^{D}$ and temperature $T_{\mathrm{mix}} > 0$, the numerically stable temperature-scaled mixing distribution is:

$$
p_d(T_{\mathrm{mix}})
= \frac{N_d^{1/T_{\mathrm{mix}}}}{\sum_{d'=1}^{D} N_{d'}^{1/T_{\mathrm{mix}}}}
= \frac{\exp\!\left(\frac{1}{T_{\mathrm{mix}}}(\ln N_d - \ln N_{\max})\right)}{\sum_{d'=1}^{D}\exp\!\left(\frac{1}{T_{\mathrm{mix}}}(\ln N_{d'} - \ln N_{\max})\right)}
\tag{11-2}
$$

where $N_{\max} = \max_{d'} N_{d'}$ prevents floating-point overflow on trillion-token counts. Equation `(11-2)` yields each domain's oversampling boost $\kappa_d$ and sampling Shannon entropy $H(p)$:

$$
\kappa_d(T_{\mathrm{mix}}) = \frac{p_d(T_{\mathrm{mix}})}{N_d / \sum_{d'=1}^{D} N_{d'}}, \qquad
H(p) = -\sum_{d=1}^{D} p_d(T_{\mathrm{mix}})\ln p_d(T_{\mathrm{mix}})
\tag{11-3}
$$

Next, model text-replay ratio $\rho \in [0, 1]$ via two-state linear relaxation dynamics. Let normalized text retention $r_{\mathrm{txt}}(s) \in [r_{\min}, 1]$ start at $r_{\mathrm{txt}}(0) = 1$ with forgetting floor $r_{\min} = \mathrm{Acc}_{\mathrm{floor}} / \mathrm{Acc}_{\mathrm{base}}$. Audio fraction $1-\rho$ decays retention toward $r_{\min}$ at rate $\gamma_f$, while text replay fraction $\rho$ restores it toward $1$ at rate $\gamma_r$:

$$
\frac{d r_{\mathrm{txt}}}{ds} = -\gamma_f (1 - \rho)\left(r_{\mathrm{txt}} - r_{\min}\right) + \gamma_r \rho \left(1 - r_{\mathrm{txt}}\right)
\tag{11-4}
$$

Collecting $r_{\mathrm{txt}}$ terms with total relaxation rate $\lambda_{\mathrm{tot}} = \gamma_f (1 - \rho) + \gamma_r \rho$ gives $\frac{d r_{\mathrm{txt}}}{ds} + \lambda_{\mathrm{tot}} r_{\mathrm{txt}} = \gamma_r \rho + \gamma_f (1 - \rho) r_{\min}$.

Multiplying by integrating factor $e^{\lambda_{\mathrm{tot}} s}$, integrating from $0$ to $S$, and pairing with exponential audio skill acquisition $a_{\mathrm{aud}}(S)$ yields the exact closed form:

$$
\begin{aligned}
r_{\mathrm{txt}}^{\infty}(\rho) &= \frac{\gamma_r \rho + \gamma_f (1 - \rho) r_{\min}}{\gamma_f (1 - \rho) + \gamma_r \rho}, \qquad
r_{\mathrm{txt}}(S) = r_{\mathrm{txt}}^{\infty}(\rho) + \left(1 - r_{\mathrm{txt}}^{\infty}(\rho)\right) e^{-\lambda_{\mathrm{tot}} S}, \\
\mathrm{Acc}_{\mathrm{txt}}(\rho, S) &= \mathrm{Acc}_{\mathrm{base}}\, r_{\mathrm{txt}}(S), \qquad
\mathrm{Acc}_{\mathrm{aud}}(\rho, S) = \mathrm{Acc}_{\mathrm{ceil}}\left(1 - e^{-\gamma_a (1 - \rho) S}\right)
\end{aligned}
\tag{11-5}
$$

**Degenerate-limit & experimental checks**:

1. **Temperature limits (`E11-01`)**: At $T_{\mathrm{mix}} = 1$, $p_d(1) = N_d / \sum N_{d'}$ recovers natural proportions ($\kappa_d \equiv 1$); as $T_{\mathrm{mix}} \to +\infty$, $p_d \to 1/D$ approaches uniform sampling with entropy $\ln D$. On a four-domain budget (`2600B` text, `1800B` speech, `400B` general audio, `50B` rare dialect), increasing $T_{\mathrm{mix}}$ from `1` to `2` to `5` lifts dialect share from `1.031%` to `5.869%` (`5.69×`) and `14.777%` (`14.33×`); at $T_{\mathrm{mix}} = 1000$, $L_1$ distance to uniform shrinks to `0.001364`.
2. **Replay boundary limits (`E11-02`)**: At $\rho = 1$ (text only), text retention stays `1.0` ($\mathrm{Acc}_{\mathrm{txt}} = 0.7800$, zero voice tax) while audio acquisition stays `0.0`. At $\rho = 0$ (zero text replay), audio reaches `0.8529`, but text collapses to `0.3435` (`0.4365` voice tax). At $\rho = 0.50$, text holds `0.6449` and audio reaches `0.7820`; harmonic mean peaks at $\rho^* = 0.55$ (`0.7086`), matching Moshi (`50%`) and MiMo-Audio (`52%`).
3. **Five-defense head-to-head probe (`E11-03`)**: On an 8D bimodal interference linear probe (text baseline `1.0000`), naive full tuning reaches `0.7937` audio accuracy while text drops to `0.6750`. Adding `50%` text replay recovers text to `0.8438`; SALMONN 12-step activation tuning lifts it to `0.7688`; MoLoRA achieves exact `0.0` text KL drift (`1.0000` text, `0.7375` audio); self-generated KL context distillation achieves both `1.0000` text and top `0.8438` audio accuracy (cross-modal KL `0.0774`).

**Step 4 (Visual Guide)**:

![Figure 54 Temperature-scaled multi-domain mixing shares, rare-domain oversampling boosts, and text-replay voice-tax dynamics](../figures_en/fig54_ch11_multistage_curriculum_mix.png)

In **Figure 54**, the left panel illustrates how $T_{\mathrm{mix}}$ smoothly widens the narrow rare-dialect band while warning against excessive repetition. The right panel overlays text accuracy, audio accuracy, and harmonic mean against $\rho_{\mathrm{txt}}$, pinpointing the `0.45–0.55` Pareto knee for full-parameter continual pre-training.

> **Step 5 (Falsifiable Failure Boundary)**: Dropping pure text replay below `0.10` during full-parameter continual pre-training without parameter isolation—or raising $T_{\mathrm{mix}}$ so high that rare audio domains cycle beyond `10` epochs—triggers over `15` percentage points of voice-tax collapse on math/instruction benchmarks or verbatim memorization hallucinations on rare domains.

---

<a name="sec-11-2"></a>

## 11.2 Large-Scale Audio Data Engineering, Synthetic Dialogue & Streaming Packing

Clean audiobook corpora like LibriSpeech can no longer support generalization across wild podcasts, noisy vehicles, and overlapping interruptions. Modern speech foundation model competition hinges on three data infrastructures: **automated wild-audio curation funnels**, **synthetic spoken dialogue engines**, and **zero-waste streaming sequence packing**.

<a name="sec-11-2-1"></a>

### 11.2.1 Wild-Audio Curation Funnels: Emilia-Pipe, Emilia2 & YODAS v1/v3

Raw podcasts, interviews, and web videos contain background music, overlapping crosstalk, street noise, corrupt containers, and ASR hallucination loops. Open-sourced in Amphion, **Emilia-Pipe** (`arXiv:2407.05361`) standardized the six-stage wild-audio curation funnel, initially distilling `101k+` hours of spontaneous speech across six languages (ZH, EN, DE, FR, JA, KO):

1. **Format Standardization**: Decode heterogeneous lossy containers to **`24 kHz` mono WAV**, normalize loudness, and drop corrupted or truncated files.
2. **Source Separation (BGM Removal)**: Run vocal-music separation to strip background music, intro jingles, and broadband accompaniment—rescuing high-value speech otherwise disqualified by music floors.
3. **Speaker Diarization**: Segment multi-speaker interviews into single-speaker clips and filter heavy overlaps to prevent cross-speaker voice bleed during zero-shot cloning.
4. **Fine-Grained VAD Segmentation**: Split long recordings along natural pauses into **`3–30 s`** chunks, avoiding ultra-short grunts and long silences that ruin batch efficiency.
5. **Batched ASR & Word Alignment (WhisperX)**: Run VAD-guided multilingual transcription with word timestamps, filtering hallucination loops and abnormal character-per-second outliers.
6. **Acoustic Quality Gate (DNSMOS & SNR)**: Score clarity with reference-free **DNSMOS**, typically discarding clips failing **$\mathrm{DNSMOS} < 3.0$** or low SNR thresholds.

Subsequent releases scaled audio curation along three axes: **controllable long-form generation**, **million-hour wideband multilingual stereo**, and **isolated dual-channel full-duplex calls**. The table below summarizes core pre-training corpora discussed in this chapter (complete 50+ dataset and licensing tables reside in Chapter 13 and Layer-2 Handbook `HB-06`):

| Corpus & Verified Source | Scale & Language Coverage | Key Curation / Annotation Breakthrough | Engineering Role & License Note |
|---|---|---|---|
| **WenetSpeech** (`2110.03370`) | `~22.4k` h Mandarin (`10,005 h` strong + `2,478 h` weak + `9,952 h` unlabeled) | End-to-end label-error detection splitting confidence tiers | Multi-domain Mandarin ASR pre-training (`CC BY-NC 4.0`) |
| **Libriheavy** (`2309.08105`) | `50,000 h` English audiobooks (aligned from LibriLight) | Preserves **casing, punctuation, and preceding context** | Context-aware LLM-ASR & long-form reading |
| **WavCaps** (`2303.17395`) | `~400k` general audio & SFX clips | Pioneered LLM rewriting of noisy web tags into fluent captions | General audio understanding & T2A alignment |
| **Emilia / Emilia-Large** (`2407.05361` / `2501.15907`) | `101k+` h initial (6 langs), expanded further | Open 6-stage `Emilia-Pipe` (separation → diarization → VAD → WhisperX → DNSMOS $\ge 3.0$) | Expressive TTS & cloning (audit `CC BY-NC` derivative limits) |
| **Emilia2** (`2611.13614`) | **`229k` h** multilingual long audio (`50.0%` solo & `66.8%` dialogue **`>5 min`**) | **`4.77M` natural-language control prompts**, **`933k` paralinguistic tags**, up to 30-min / 4-speaker bilingual eval | Controllable long-form podcast & paralinguistic TTS |
| **YODAS v1** (`2406.00899`, ASRU 2023) | `>500k` h (`~566k` h: `86k` manual + `336k` auto + `144k` unlabeled), `100+` langs | Large-scale Creative Commons YouTube multilingual harvesting | Massively multilingual SSL & weakly supervised speech |
| **YODAS v3** (`2609.29448`, Interspeech 2026) | **`>1.1M` h** across **`147` languages** | Upgraded to **`48 kHz` wideband stereo** weakly labeled speech | High-fidelity multilingual omni & spatial stereo pre-training |
| **DuplexChat** (`2607.04941`) | **`415k` h** (`282,634 h` EN + `132,723 h` JA) | Open `DuplexChat-Pipe` extracts speaker-isolated dual-channel duplex dialogues from wild podcasts | Full-duplex turn-taking, overlap, and backchannel training |

To quantify the funnel's **yield-versus-precision trade-off**, let $\mathcal{S}_k \subseteq \mathcal{S}_{k-1}$ be clips surviving stage $k \in \{1,\dots,6\}$, $d_i$ clip duration, and $c_i \in \{0, 1\}$ true clean-usability ground truth. Duration yield $\eta_k$, precision $\mathrm{Prec}_k$, and residual contamination $\mathrm{Contam}_k$ follow:

$$
\eta_k = \frac{\sum_{i \in \mathcal{S}_k} d_i}{\sum_{i \in \mathcal{S}_0} d_i}, \qquad
\mathrm{Prec}_k = \frac{1}{|\mathcal{S}_k|}\sum_{i \in \mathcal{S}_k} c_i, \qquad
\mathrm{Contam}_k = 1 - \mathrm{Prec}_k
\tag{11-6}
$$

Remember Evaluation Red Line #2: **DNSMOS is a noisy perceptual proxy**, never a zero-error oracle. Experiment `E11-04` runs all six stages across `4,000` heterogeneous wild clips (`15.22 h` raw, blending clean speech, BGM speech, crosstalk, low SNR, and ASR hallucinations, with `0.18` std proxy noise on observed DNSMOS):

| Curation Stage (`E11-04`) | Surviving Clips | Duration Yield $\eta_k$ | Clean Precision $\mathrm{Prec}_k$ | Mean DNSMOS | Mean SNR (dB) | Mean WER |
|---|---:|---:|---:|---:|---:|---:|
| `S0` Raw wild crawl | 4,000 | 100.00% | 50.80% | 2.932 | 13.20 | 24.04% |
| `S1` Standardization & corrupt drop | 3,834 | 95.42% | 53.00% | 2.925 | 13.10 | 22.52% |
| `S2` Source separation (BGM strip) | 3,702 | 92.47% | 54.89% | 3.163 | 16.26 | 21.94% |
| `S3` Diarization crosstalk filter | 2,808 | 70.78% | 70.26% | 3.290 | 17.37 | 18.45% |
| `S4` Fine-grained VAD (`3–30 s`) | 2,459 | 53.33% | 70.27% | 3.291 | 17.38 | 18.38% |
| `S5` WhisperX transcript filter | 1,909 | 41.27% | 90.52% | 3.484 | 19.41 | 10.04% |
| `S6` DNSMOS $\ge 3.0$ & SNR gate | 1,673 | **36.24%** | **98.57%** | **3.598** | **19.93** | **9.54%** |

Two operational takeaways jump out. First, `S2` source separation costs virtually no duration (`92.47%` retained) while instantly boosting mean SNR from `13.10 dB` to `16.26 dB` and DNSMOS to `3.163`, rescuing music-backed podcasts.

Second, the full cascade slashes residual contamination from `49.20%` down to `1.43%` while retaining `36.24%` usable duration (`5.52 h`). In `E11-05`'s threshold sweep, loosening to `2.0` drops precision to `93.03%`, while tightening to `3.5` or `4.0` collapses yield to `21.65%` and `4.15%` (systematically discarding expressive and deep voices)—confirming `DNSMOS >= 3.0` as the Pareto elbow.

![Figure 55 Six-stage Emilia-Pipe wild-audio curation yield, precision progression, and DNSMOS threshold trade-off curves](../figures_en/fig55_ch11_emilia_data_funnel.png)

<a name="sec-11-2-2"></a>

### 11.2.2 Synthetic Spoken Dialogue Engines & Multi-Stream Cross-Entropy Masking

Real-world archives rarely contain large-scale assistant spoken QA, natural mid-turn barge-in recovery, or structured acoustic chain-of-thought. Modern SFT and alignment pipelines therefore rely on a **four-stage synthetic speech data engine**:

1. **Spoken Rewriting (De-Markdowning)**: Raw LLM chats contain tables, bullet lists, code blocks, URLs, and long written clauses that sound robotic when read aloud. An LLM rewriter converts them into spoken scripts—expanding numbers and abbreviations, splitting clauses, and injecting conversational fillers and backchannels ("uh-huh", "got it", "hold on")—exemplified by **VoiceAssistant-400K** (Mini-Omni, `arXiv:2408.16725`) and **InstructS2S-200K** (LLaMA-Omni, `arXiv:2409.06666`).
2. **Multi-Speaker Expressive Rendering & Vocoder-Free Shortcuts**: User turns render via diverse zero-shot cloned voices (varying gender, age, accent, rate), while assistant turns lock to a target persona voice. Moshi recorded `170 h` of scripted speech to train its own TTS before synthesizing `>20k h` of dialogues; Step-Audio used generative engines for dialects and emotion. At trillion-token pre-training scale, **GLM-4-Voice** (`arXiv:2412.02612`) pioneered a **token-only shortcut**: a lightweight text-to-token model synthesizes discrete speech streams directly from web text, bypassing expensive neural vocoding completely.
3. **Dual-Track Full-Duplex Acoustic Mixing**: Aligns user channel $U(t)$ and assistant channel $A(t)$ on a shared clock—truncating assistant output at interruption time $t_{\mathrm{int}}$, overlapping early user speech, inserting recovery turns, injecting non-interrupting backchannels during continuous speech, and convolving room impulse responses (RIRs) plus background babble at random SNRs.
4. **Acoustic CoT & Preference-Pair Synthesis**: Examples include **Audio-Reasoner**'s (`arXiv:2503.02318`) `1.2M` structured `CoTA` traces, **Tango 2**'s (`arXiv:2404.09956`) `Audio-alpaca`, **INTP**'s (`arXiv:2505.04113`) tongue-twister and code-switching hard pairs, and **Step-Audio-EditX**'s (`arXiv:2511.03601`) large-margin emotion-edit pairs.

When multi-stream, multi-codebook data enters autoregressive training, **loss masking and codebook weighting** determine convergence. Using Moshi's dual-stream codebooks and MiMo-Audio's stage switch, let $W_t$ be step-$t$ text, $\tilde{V}_{t,q}$ ($q\in\{1,\dots,Q\}$) delayed assistant codebooks, and user mic tokens $U_t$ masked strictly to zero loss:

$$
\mathcal{L}_{\mathrm{ms}}(\theta)
= -\frac{1}{Z_w}\sum_{t=1}^{T}\left[
\alpha_{\mathrm{txt}}\, m_t^{\mathrm{txt}}\ln \pi_\theta\!\left(W_t \mid \mathcal{H}_{<t}\right)
+ \mathbb{I}_{\mathrm{aud}}\left(
\alpha_{\mathrm{sem}}\ln \pi_\theta\!\left(\tilde{V}_{t,1}\mid \mathcal{H}_{<t}, W_t\right)
+ \sum_{q=2}^{Q}\alpha_{\mathrm{aco}}\ln \pi_\theta\!\left(\tilde{V}_{t,q}\mid \mathcal{H}_{<t}, W_t, \tilde{V}_{t,<q}\right)
\right)
\right]
\tag{11-7}
$$

Equation `(11-7)` encodes three battle-tested recipes. First, because silence and inter-word `PAD` frames dominate conversational timelines, Moshi halves text-pad loss weight $m_t^{\mathrm{txt}}$ to `0.5` (`1.0` on content words) to avoid diluting semantic gradients.

Second, the first semantic codebook ($q=1$) governs lexical coherence and receives a much larger weight $\alpha_{\mathrm{sem}}$ than residual acoustic layers $\alpha_{\mathrm{aco}}$ (up to $100\times$ higher in early Moshi recipes). Third, MiMo-Audio sets $\mathbb{I}_{\mathrm{aud}} = 0$ during Stage 1 comprehension warmup with differential learning rates before flipping to `1` in Stage 2.

Experiment `E11-06` verifies 8-codebook multi-stream loss: Stage 1 audio loss equals exact `0.0` (weighted text loss `3.7085`); enabling Stage 2 with $\alpha_{\mathrm{sem}}=10,\ \alpha_{\mathrm{aco}}=1$ directs `58.82%` ($10/17$) of audio gradient weight onto the semantic codebook, pulling weighted audio loss from `4.50774` (uniform) down to `3.72934`.

<a name="sec-11-2-3"></a>

### 11.2.3 Distributed Streaming Loaders, Dynamic Bucketing & FlashAttention `varlen` Packing

Million-hour raw audio corpora span tens to hundreds of terabytes. Legacy random POSIX file reads and fixed-size padded batches immediately hit two walls: filesystem inode exhaustion with seek stalls, and catastrophic padding waste when `1 s` commands share a batch with `45 s` segments.

Modern large-scale audio data loaders eliminate both bottlenecks across three layers:

1. **Sequential Sharded Streaming (`WebDataset` / `Lhotse Shar`)**: Packs thousands of audio cuts plus JSONL metadata into sequential `.tar` shards streamed linearly from NVMe or object storage, eliminating millions of random seeks.
2. **Duration-Aware Dynamic Bucketing (`Lhotse DynamicCutSampler`)**: Replaces fixed sample counts $B$ with duration-quantile buckets dynamically packed up to a fixed `max_duration` budget (e.g., `120–300 s/GPU`), with stateful sampler checkpointing for preemptible multi-node jobs.
3. **Block-Diagonal Leak-Free Packing (`FlashAttention varlen`)**: Concatenates variable-length audio-text turns back-to-back into fixed windows (e.g., `8,192` or `32,768` tokens) using cumulative boundaries `cu_seqlens = [0, L_1, L_1+L_2, ...]`. Block-diagonal causal kernels keep cross-sample attention strictly zero with almost no padding.

Let clip $i$'s token length at frame rate $f_r$ be $L_i = \lceil d_i f_r \rceil$. Padding a fixed batch of size $B$ to $L_{\max} = \max_i L_i$ yields exact **padding waste** and **quadratic self-attention compute overhead**:

$$
W_{\mathrm{pad}} = 1 - \frac{\sum_{i=1}^{B} L_i}{B \cdot L_{\max}}, \qquad
\mathrm{Speedup}_{\mathrm{attn}} = \frac{\sum_{b} B_b L_{\max, b}^{2}}{\sum_{i} L_i^{2}}
\tag{11-8}
$$

Equation `(11-8)` exposes quadratic amplification: even `68%` token padding burns more than six times the true self-attention FLOPs because compute scales with $L_{\max}^2$. Experiment `E11-07` benchmarks all three strategies on `512` heavy-tailed log-normal clips (`1–45 s`, `12.5 Hz`):

- **Fixed-16 random padded batches**: **`68.49%`** padding waste (only `31.51%` active tokens).
- **Lhotse `DynamicCutSampler` (8 buckets, `max_duration=120 s`)**: Padding waste drops to **`20.21%`**, accelerating self-attention compute by **`3.87×`**.
- **FlashAttention `varlen` `2048`-token packing**: Container waste drops to **`0.90%`** (**`99.10%`** active utilization), speeding self-attention up **`6.53×`** over naive batches with exact **`0.0`** cross-sample attention leakage.

> **Section Failure Boundary**: Packing concatenated audio dialogues without passing block-diagonal `cu_seqlens` masks and resetting positional indices causes cross-sample attention leakage—bleeding speaker timbre and background noise from an unrelated preceding recording into the current reply.

---

<a name="sec-11-3"></a>

## 11.3 Offline Preference Optimization: DPO, SimPO, KTO & Audio Alignment

Even after Stages 1–4 supervised training, autoregressive speech and audio generators suffer **exposure bias**: training conditions on ground-truth prior tokens, whereas inference feeds back noisy self-sampled tokens, accumulating skipped words, repetition loops, hard-word collapse, or flat robotic prosody.

Chapter 6 §6.5 and Chapter 8 §8.1 defined four verifiable perceptual axes (intelligibility, speaker similarity, naturalness, and paralinguistic affect). This section and §11.4 serve as this book's sole home for turning those perceptual criteria into policy parameter updates.

<a name="sec-11-3-1"></a>

### 11.3.1 Five-Step Derivation: DPO Implicit Rewards & the Audio Duration-Bias Trap

**Direct Preference Optimization (DPO, Rafailov et al., `arXiv:2305.18290`)** became the standard starting point for offline audio alignment. Without training a separate reward model or running online rollouts, it converts paired preferences $(x, y_w, y_l)$ ($y_w \succ y_l$) into closed-form supervised updates, inspiring major audio adaptations:

- **SpeechAlign (`arXiv:2404.05600`)**: Pairs ground-truth "golden" codec tokens ($y_w$) against artifact-prone model outputs ($y_l$) under iterative DPO to eliminate neural-codec TTS exposure bias.
- **Tango 2 (`arXiv:2404.09956`)**: Applies **Diffusion-DPO** on synthetic `Audio-alpaca` pairs to fix missing sound events and inverted temporal order in text-to-audio diffusion.
- **Emo-DPO (`arXiv:2409.10157`)**: Contrasts target-emotion renditions against neutral or mismatched ones for fine-grained paralinguistic intensity control beyond discrete emotion labels.
- **INTP (`arXiv:2505.04113`) & FPO (`arXiv:2502.02950`)**: INTP targets out-of-distribution tongue twisters, repeats, and code-switching on CosyVoice 2, F5-TTS, and MaskGCT; FPO performs fine-grained segment/token preference optimization so one mispronounced word does not penalize an otherwise flawless utterance.
- **Qwen2.5/3-Omni Talker & ARDM-DPO (`arXiv:2509.18928`)**: Qwen-Omni relies on DPO for Talker stability and prosody; ARDM-DPO extends DPO to hybrid autoregressive-diffusion speech trajectories.

**Step 1 (Information-Theoretic Intuition)**: KL-regularized RL balances maximizing reward against staying close to reference policy $\pi_{\mathrm{ref}}$. DPO inverts this optimality relation: since the optimal policy's log-likelihood ratio uniquely determines its implicit reward, substituting that ratio back into the Bradley–Terry pairwise model collapses RL into one binary cross-entropy loss.

**Step 2 (Minimal Hand Example, matching `E11-08`)**: Take TTS prompt $x$ with winner $y_w$ and loser $y_l$, log-probabilities $\ln\pi_\theta(y_w\mid x) = -10.0$, $\ln\pi_{\mathrm{ref}}(y_w\mid x) = -12.0$, $\ln\pi_\theta(y_l\mid x) = -14.0$, $\ln\pi_{\mathrm{ref}}(y_l\mid x) = -13.0$, and KL coefficient $\beta = 0.2$.

Implicit rewards are $r_\theta(x, y_w) = 0.2(-10.0 + 12.0) = +0.4$ and $r_\theta(x, y_l) = 0.2(-14.0 + 13.0) = -0.2$, giving margin $\Delta_{\mathrm{DPO}} = +0.6$. The negative log-sigmoid loss and gradient weight evaluate directly to:

$$
\mathcal{L}_{\mathrm{DPO}} = -\ln\sigma(0.6) = \ln\!\left(1 + e^{-0.6}\right) \approx 0.437488, \qquad
\frac{\partial \mathcal{L}_{\mathrm{DPO}}}{\partial \ln\pi_\theta(y_w\mid x)} = -0.2\,\sigma(-0.6) \approx -0.070869
$$

**Step 3 (Step-by-Step Derivation & Limit Checks)**: From the closed-form KL-regularized optimal policy (full variational derivation and partition-function cancellation in Appendix C §21.1), reparameterizing $r_\theta(x, y) = \beta \ln\frac{\pi_\theta(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)} + \beta \ln Z(x)$ cancels the intractable normalizer $\beta \ln Z(x)$ when differencing $(y_w, y_l)$ under shared prompt $x$:

$$
\begin{aligned}
\Delta_{\mathrm{DPO}}(\theta; x, y_w, y_l)
&= \beta \ln\frac{\pi_\theta(y_w \mid x)}{\pi_{\mathrm{ref}}(y_w \mid x)}
 - \beta \ln\frac{\pi_\theta(y_l \mid x)}{\pi_{\mathrm{ref}}(y_l \mid x)}, \\
\mathcal{L}_{\mathrm{DPO}}(\theta)
&= -\mathbb{E}_{(x, y_w, y_l)\sim\mathcal{D}}\!\left[\ln \sigma\!\left(\Delta_{\mathrm{DPO}}(\theta; x, y_w, y_l)\right)\right]
\end{aligned}
\tag{11-9}
$$

Using $\frac{d}{du}\big(-\ln\sigma(u)\big) = -\sigma(-u)$ gives clean adaptive gradient weights:

$$
\frac{\partial \mathcal{L}_{\mathrm{DPO}}}{\partial \ln\pi_\theta(y_w \mid x)} = -\beta\,\sigma(-\Delta_{\mathrm{DPO}}), \qquad
\frac{\partial \mathcal{L}_{\mathrm{DPO}}}{\partial \ln\pi_\theta(y_l \mid x)} = +\beta\,\sigma(-\Delta_{\mathrm{DPO}})
\tag{11-10}
$$

When rankings are inverted ($\Delta_{\mathrm{DPO}} < 0$), $\sigma(-\Delta_{\mathrm{DPO}}) \to 1$ pushes hard to boost $y_w$ and suppress $y_l$; once separated cleanly, weights decay exponentially. In `E11-08`, analytical gradients match central finite differences within `7.18e-11`.

**Degenerate-limit & audio-specific trap checks**:

1. **Initialization limit**: At step 0 ($\pi_\theta \equiv \pi_{\mathrm{ref}}$), $\Delta_{\mathrm{DPO}} = 0$, loss equals exact $\ln 2 \approx 0.693147$ (`0.0` error in `E11-08`), and gradient weight equals `0.5`.
2. **Audio Duration Scale Bias**: Unlike text, `12.5–25 Hz` discrete speech tokens make an expressive, naturally paused winner $y_w$ up to twice as long as a rushed loser $y_l$ (`160` vs. `80` tokens). Because total log-likelihood sums negative values across frames, even when $y_w$ beats $y_l$ per token (`-1.10 > -1.35`), its unnormalized sequence log-likelihood trails by **`68.0 nats`** (`-176.0` vs. `-108.0`, `E11-08`). Any slight reference miscalibration on long audio flips the DPO margin negative (`dpo_skewed_margin = -1.84`), incentivizing the model to rush speech artificially to shrink sequence length!

<a name="sec-11-3-2"></a>

### 11.3.2 SimPO Length Normalization, Unpaired KTO & Terminology Disambiguation

To eliminate duration bias and avoid keeping $\pi_{\mathrm{ref}}$ resident in VRAM, **Simple Preference Optimization (SimPO, Meng et al., `arXiv:2405.14734`)** uses **length-normalized average log-likelihood** as its implicit reward alongside an explicit target margin $\gamma > 0$:

$$
\mathcal{L}_{\mathrm{SimPO}}(\theta)
= -\mathbb{E}_{(x, y_w, y_l)\sim\mathcal{D}}\!\left[
\ln\sigma\!\left(
\frac{\beta}{|y_w|}\ln\pi_\theta(y_w \mid x)
- \frac{\beta}{|y_l|}\ln\pi_\theta(y_l \mid x)
- \gamma
\right)
\right]
\tag{11-11}
$$

In experiment `E11-09`, on the same 2:1 duration pair (`160` vs. `80` tokens, $\beta=2.0,\ \gamma=0.3$), SimPO yields normalized rewards `-2.20` vs. `-2.70` and a clean positive margin `+0.20` (loss `0.598139`). Doubling both durations and total log-likelihoods produces exact **`0.0`** loss change, proving strict scale invariance.

> **Critical Disambiguation (`SimPO` vs. `SimPOTrans`)**: Strictly distinguish the preference-optimization algorithm **SimPO** (`arXiv:2405.14734`) from the 2026 simultaneous speech translation paper **`SimPOTrans`** (Tan et al., `arXiv:2610.35042`). `SimPOTrans` introduces a two-stage RL policy-optimization recipe adapting offline models to streaming simultaneous translation; the prefix `Sim` stands for *Simultaneous Translation*, **not** the reference-free SimPO loss.

A second industrial hurdle is **missing preference pairs**. Live voice-support and TTS telemetry provide abundant unary thumbs-up/down labels (mispronounced clips or high-satisfaction recordings) without matched winner-loser pairs for the identical utterance.

**Kahneman–Tversky Optimization (KTO, Ethayarajh et al., `arXiv:2402.01306`)** applies prospect-theoretic **loss aversion** directly to unpaired binary labels $(x, y, s \in \{+1, -1\})$.

With log-ratio $r_{\mathrm{KL}} = \ln\frac{\pi_\theta(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}$, stop-gradient batch KL baseline $z_0 = \max\!\left(0, \operatorname{sg}\!\left(\mathbb{E}[r_{\mathrm{KL}}]\right)\right)$, and asymmetric weights $\lambda_U > \lambda_D$ (typically $\lambda_D = 1.0,\ \lambda_U = 1.33$):

$$
\mathcal{L}_{\mathrm{KTO}}(\theta)
= \mathbb{E}_{(x, y, s)}\!\left[
\mathbb{I}[s=+1]\,\lambda_D\!\left(1 - \sigma\!\left(\beta(r_{\mathrm{KL}} - z_0)\right)\right)
+ \mathbb{I}[s=-1]\,\lambda_U\!\left(1 - \sigma\!\left(\beta(z_0 - r_{\mathrm{KL}})\right)\right)
\right]
\tag{11-12}
$$

In speech synthesis, **TKTO** (`arXiv:2510.05799`) refines KTO to token-level updates, slashing Japanese LLM-TTS character error rate by `54%` using unpaired mispronunciation flags alone. Related extensions address rater noise and multi-objective balance: **UNO** (`arXiv:2406.00654`, uncertainty-aware), **RIO** (`arXiv:2407.02243`, inverse Bayesian consistency), and **MPO** (`arXiv:2509.00685`, multi-dimensional preference optimization).

Earlier milestones—**MusicRL** (`arXiv:2402.04229`, `300k` music preference RLHF) and **Seed-TTS** (`arXiv:2406.02430`, RL plus self-distillation)—likewise proved perceptual alignment's leverage. Experiment `E11-10` verifies KTO loss (`0.583765`) and analytical gradients across 6 imbalanced unpaired clips to `3.70e-11` finite-difference accuracy.

![Figure 123 Comprehensive taxonomy of audio reinforcement learning and preference optimization algorithms](../figures_en/fig123_concept_audio_rl_taxonomy.png)

**Figure 123** splits audio alignment along two axes—online sampling versus static offline data, and how gradients cross discrete tokens. Offline methods (DPO / SimPO / KTO) are simple yet bounded by static datasets; online verifiable RL (GRPO / GSPO / DuplexPO / MGRD) breaks that ceiling with on-policy rollouts and programmatic verifiers; differentiable token optimization (DiffRO) passes analytical gradients directly through discrete speech tokens via straight-through Gumbel-Softmax. Section §11.4 dissects this core engine room.

---

<a name="sec-11-4"></a>

## 11.4 Online Verifiable RL & Differentiable Token Optimization: GRPO, GSPO & DiffRO

Offline DPO overfits static datasets quickly, whereas audio tasks—acoustic QA, event timestamping, simultaneous translation, and multi-axis prosody—naturally supply cheap, objective **programmatic verifiers** and **frozen perceptual evaluators**. Across 2025–2026, this fueled three landmark online and differentiable audio RL lines: **GRPO**, **GSPO**, and **DiffRO**.

<a name="sec-11-4-1"></a>

### 11.4.1 Five-Step Derivation: GRPO Group Advantages, Zero-Variance Collapse & Reward Hacking

Standard PPO maintains a value Critic equal in size to the policy, adding `40%–50%` VRAM and tuning overhead on 7B–32B omni backbones. **Group Relative Policy Optimization (GRPO, Shao et al., `arXiv:2402.03300`)** eliminates the Critic entirely: for each audio prompt $x$, $\pi_{\mathrm{old}}$ samples $G$ candidate responses $\{y_1, \dots, y_G\}$, computing relative advantages from the group mean and standard deviation.

In Reinforcement Learning with Verifiable Rewards (RLVR) for audio, each rollout's composite scalar reward combines **verifiable accuracy**, **structural formatting**, and **anti-cheating penalties**:

$$
\begin{aligned}
R(x, y_j) &= \lambda_{\mathrm{acc}}\, R_{\mathrm{acc}}(x, y_j) + \lambda_{\mathrm{fmt}}\, R_{\mathrm{fmt}}(y_j) - \lambda_{\mathrm{pen}}\, R_{\mathrm{pen}}(y_j), \\
R_{\mathrm{ASR}} &= \max\!\left(0,\, 1 - \mathrm{WER}(y_j, y^*)\right), \qquad
\mathrm{tIoU}\!\left([t_s, t_e], [t_s^*, t_e^*]\right) = \frac{\max\!\left(0,\, \min(t_e, t_e^*) - \max(t_s, t_s^*)\right)}{\max(t_e, t_e^*) - \min(t_s, t_s^*)}
\end{aligned}
\tag{11-13}
$$

Equation `(11-13)` derives its power from **physical unforgeability**: acoustic QA, temporal intersection-over-union (`tIoU`), and ASR edit distance resist pure text guessing.

On the understanding side, GRPO underpins **R1-AQA** (`2503.11197`, `64.5%` MMAU from `38k` clips), **R1-Omni** (`2503.05379`, audiovisual emotion attribution), **SARI** (`2504.15900`, curriculum-guided reasoning), **EchoInk-R1** (`2505.04623`), **Audio-Thinker** (`2508.08039`, adaptive thinking gates), and **AudioRubrics** (`2608.02831`, evolving rubrics).

On the generation and self-supervised side, **F5R-TTS** (`2504.02407`) recasts flow matching as a stochastic policy for GRPO, **Hibiki-Zero** (`2602.11072`) removes word-level alignment in real-time translation, and **Audio-R1** (`2610.34609`) turns self-supervised acoustic mask infilling and reordering into label-free verifiable rewards.

**Step 1 (Group-Contest Intuition)**: Hand the same listening exam simultaneously to $G$ students of identical skill ($G$ independent policy rollouts). After objective grading, rather than hiring an expensive oracle teacher to predict expected scores, simply grade on the group curve: paths above the group mean earn positive reinforcement while those below are suppressed.

**Step 2 (Minimal Hand Example, matching `E11-11`)**: Let $G = 4$ with binary verifier scores $\mathbf{r} = (1, 1, 0, 0)$. Group mean is $\mu_R = 0.5$ and population standard deviation is $\sigma_R = \sqrt{((0.5)^2 \times 4)/4} = 0.5$, producing exact advantages:

$$
\hat{\mathbf{A}} = \frac{\mathbf{r} - 0.5}{0.5} = (+1,\; +1,\; -1,\; -1)
$$

Now test the extremes: if the prompt is too easy ($\mathbf{r} = (1, 1, 1, 1)$) or too hard ($\mathbf{r} = (0, 0, 0, 0)$), $\sigma_R = 0$ and $r_j - \mu_R \equiv 0$. **All four advantages collapse to exact `0.0`**—burning expensive autoregressive audio rollout FLOPs for **zero policy gradient**.

**Step 3 (Step-by-Step Derivation, Zero-Variance Collapse & Reward Hacking)**: For rollouts $\{y_j\}_{j=1}^{G} \sim \pi_{\mathrm{old}}(\cdot \mid x)$, let token importance ratio be $\rho_{j,t}(\theta) = \frac{\pi_\theta(y_{j,t} \mid x, y_{j,<t})}{\pi_{\mathrm{old}}(y_{j,t} \mid x, y_{j,<t})}$.

GRPO combines a clipped surrogate with Schulman's unbiased non-negative $k_3$ KL estimator ($e^u - u - 1 \ge 0$ guarantees token-wise non-negativity; full measure-theoretic and variance proofs appear in Appendix C §21.1):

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
\tag{11-14}
$$

Two audio RLVR failure modes now admit exact closed-form analysis:

1. **Zero-Variance Collapse Probability Law**: For binary verifiable rewards $r_j \stackrel{\mathrm{i.i.d.}}{\sim} \mathrm{Bernoulli}(p)$ (e.g., multiple-choice audio QA or thresholded `tIoU >= 0.5`), all-ones occurs with probability $p^G$ and all-zeros with $(1 - p)^G$. Because both events are disjoint, group gradient freeze probability and effective rollout utilization obey:

$$
P_{\mathrm{collapse}}(p, G) = p^G + (1 - p)^G, \qquad
U_{\mathrm{eff}}(p, G) = 1 - p^G - (1 - p)^G
\tag{11-15}
$$

Plugging in $G = 8$ (`E11-11`, verified via 2,000 Monte Carlo draws within `0.0256`) shows a sharp cliff: well-calibrated prompts ($p = 0.50$) collapse only $2 \times 0.5^8 \approx 0.78\%$ of the time, whereas miscalibrated prompts ($p = 0.95$ or $p = 0.05$) collapse **`66.34%`** of the time—wasting two-thirds of rollout compute.

Three remedies fix this in practice: easy-to-hard dynamic curriculum filtering (discarding all-tie groups as in SARI), replacing binary thresholds with smooth continuous scores (`1 - WER` or continuous `tIoU`), and enlarging $G$ or dropping standard-deviation division to prevent noisy blowups.

2. **Single-Metric Audio Reward Hacking (Goodhart's Law)**: Optimizing a single proxy—such as `1 - WER` from a frozen ASR model under weak KL anchoring—quickly teaches TTS or dialogue models an ASR cheat: **stretching syllables, slowing down, and flattening pitch into monotone robotic enunciation**. Frozen ASR loves slow, un-coarticulated monotone speech, so proxy WER drops steadily while human MOS plunges.

In 2D speaking-style space $\boldsymbol{\theta} = (u_c, u_d)$ ($u_c \ge 0$ genuine articulation clarity, $u_d \ge 0$ robotic drawl), experiment `E11-12` tracks this analytically:

$$
\begin{aligned}
\mathrm{WER}(u_c, u_d) &= 0.012 + 0.18\,\exp\!\left(-(0.85 u_c + 0.55 u_d)\right), \\
R_{\mathrm{prosody}}(u_c, u_d) &= 0.72 + 0.22\left(1 - e^{-1.1 u_c}\right) - 0.18\, u_d^{2}, \\
J_{\mathrm{proxy}}(u_c, u_d) &= w_{\mathrm{wer}}\!\left(1 - \mathrm{WER} + 0.045\ln(1 + u_d)\right) + w_{\mathrm{pro}} R_{\mathrm{prosody}} - \beta_{\mathrm{KL}}\,\frac{1}{2}\|\boldsymbol{\theta} - \boldsymbol{\theta}_0\|_2^2
\end{aligned}
\tag{11-16}
$$

With WER-only rewards ($w_{\mathrm{pro}}=0,\ \beta_{\mathrm{KL}}=0.001$), `E11-12` drives proxy WER down from `17.73%` to **`2.87%`**, yet drawl spikes to $u_d = 1.858$ and true MOS collapses from its **`4.1488`** peak down to **`3.2672`** (**`-0.8816`**).

Adding prosody fidelity and moderate KL regularization ($w_{\mathrm{pro}}=0.8,\ \beta_{\mathrm{KL}}=0.025$) still lowers WER to `4.36%` while pinning drawl at `0.178` and lifting true MOS to **`4.4080`**. Note also that $1/|y_j|$ normalization in Eq. `(11-14)` creates **length bias** (longer wrong answers dilute per-token negative penalties), commonly fixed via length penalties or global valid-token normalization.

**Step 4 (Visual Guide)**:

![Figure 56 GRPO group-advantage zero-variance collapse probability and WER-only reward-hacking prosody collapse](../figures_en/fig56_ch11_grpo_zero_variance_collapse.png)

In **Figure 56**, the left U-shaped trough shows nearly `100%` gradient efficiency only at moderate difficulty—confirming offline difficulty bucketing is essential for audio GRPO. The right panel marks the exact Goodhart scissor point where proxy WER keeps falling while true MOS turns downward.

> **Step 5 (Falsifiable Failure Boundary)**: Running fixed $G \le 8$ GRPO on extreme-difficulty binary audio tasks ($p < 0.05$ or $p > 0.95$) freezes over two-thirds of rollout batches at exact zero gradient; optimizing frozen-ASR `1 - WER` alone without prosody guardrails and KL anchoring lowers proxy WER while degrading blind human MOS through robotic drawl.

<a name="sec-11-4-2"></a>

### 11.4.2 Five-Step Derivation: GSPO Sequence-Level Importance Ratios & MoE Routing Stability

When omni backbones scale from dense 7B models to sparse Mixture-of-Experts architectures (such as **Qwen3-Omni-30B-A3B**, 48 layers, 128 experts, Top-8 active), token-level GRPO hits a hidden numerical explosion: **expert-routing flip variance**. **Group Sequence Policy Optimization (GSPO, Zheng et al., `arXiv:2507.18071`)** solves this cleanly and powers Qwen3-Omni post-training.

**Step 1 (Expert-Routing Intuition)**: Inside sparse MoE, a `0.01%` router weight tweak can flip boundary tokens from Expert A to Expert B, jolting single-token log-probabilities by `±1.5+` and launching token ratios $\rho_{j,t} = e^{\Delta \ln \pi}$ into the dozens.

Across a 128-token reply, however, isolated positive and negative routing flips largely cancel out, leaving the sequence distribution close to $\pi_{\mathrm{old}}$. GSPO elevates importance sampling and clipping to the **length-normalized sequence geometric mean**, naturally averaging out per-token routing spikes.

**Step 2 (Minimal Hand Example, matching `E11-13`)**: Take two 4-token replies whose old log-probabilities sit at `0`, with MoE routing-flip log-differences $\Delta\ln\pi_1 = (+1.20, -1.20, +0.0002, +0.0002)$ and $\Delta\ln\pi_2 = (-0.90, +0.90, -0.0002, -0.0002)$.

- Under **token-level GRPO**: Reply 1's opening token ratio spikes to $\rho_{1,1} = e^{1.20} \approx 3.3201$, smashing past `1.2` clipping and skewing sequence gradients.
- Under **sequence-level GSPO**: Reply 1's average log-difference is just $(1.20 - 1.20 + 0.0002 + 0.0002)/4 = +0.0001$, keeping its sequence ratio safely at $s_1 = e^{0.0001} \approx 1.0001$ inside the trust region.

**Step 3 (Step-by-Step Derivation & Variance Compression Check)**: Define the length-normalized sequence importance ratio $s_j(\theta)$ and plug it directly into the sequence-clipped objective:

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
\tag{11-17}
$$

For an unclipped sequence $j$, applying the chain rule $\nabla_\theta s_j(\theta) = s_j(\theta)\cdot \frac{1}{|y_j|}\sum_{t=1}^{|y_j|} \nabla_\theta \ln\pi_\theta(y_{j,t}\mid x, y_{j,<t})$ exposes the structural contrast against GRPO:

$$
\nabla_\theta \mathcal{J}_{\mathrm{GSPO}}^{(j)}(\theta)
= s_j(\theta)\, \hat{A}_j \cdot \frac{1}{|y_j|}\sum_{t=1}^{|y_j|} \nabla_\theta \ln\pi_\theta\!\left(y_{j,t}\mid x, y_{j,<t}\right)
\tag{11-18}
$$

Whereas GRPO multiplies each token by its own wildly oscillating $\rho_{j,t}(\theta)$, GSPO shares one variance-compressed scalar weight $s_j(\theta)$ across the entire sequence—restoring sequence-level consistency without complex MoE routing-replay patches.

Because geometric averaging compresses $s_j(\theta)$ tightly around `1`, GSPO shrinks its clip band by three orders of magnitude relative to PPO/GRPO's `0.2`, typically setting **$\varepsilon_{\mathrm{GSPO}} \approx 3\times 10^{-4}\text{--}4\times 10^{-4}$** (asymptotic variance proof in Appendix C §21.1).

**Degenerate-limit & simulation check (`E11-13`)**: At sequence length $|y_j| = 1$, $s_j(\theta) \equiv \rho_{j,1}(\theta)$, recovering single-step GRPO identically.

In `E11-13`'s sparse MoE jitter benchmark ($G = 8$, length `128`, `10%` tokens flipping with std `1.15`), GRPO token ratios show std `0.9535`, extreme spikes up to **`56.85`**, and `4.33%` spurious clips. GSPO compresses ratio std by **`51,874×`** down to **`1.8e-05`**, capping the max ratio at **`1.000056`** with zero false clips.

> **Steps 4 & 5 (Falsifiable Failure Boundary)**: Running token-level GRPO on sparse MoE omni models without routing replay triggers routing-flip spikes, heavy spurious clipping, and divergence; conversely, leaving GSPO's clip bound at PPO's `0.2` instead of tightening to $10^{-4}$ disables trust-region protection and causes catastrophic off-policy drift.

<a name="sec-11-4-3"></a>

### 11.4.3 Five-Step Derivation: DiffRO Straight-Through Gumbel-Softmax Token Optimization

In neural-codec TTS (such as **CosyVoice 3**, `2505.17589`, `25 Hz` `6,561`-code FSQ), online RL faces two severe bottlenecks: every sampled token sequence must run slow flow matching and vocoding just to be scored by external Whisper, and discrete $\arg\max$ sampling blocks backpropagation, forcing high-variance black-box estimators. **Differentiable Reward Optimization (DiffRO, Gao et al., `arXiv:2507.05911`)** breaks both bottlenecks simultaneously.

**Step 1 (Direct Gradient Highway Intuition)**: If our goal is adjusting the TTS LM's logits $\mathbf{z}_t$ over discrete speech tokens, why decode `24 kHz` waveforms only to re-encode them? DiffRO freezes a lightweight **Multi-Task Rewarder (MTR)** pre-trained directly in **discrete `25 Hz` token space** to score ASR, emotion (SER), audio quality (SQA), and speaker attributes—then backpropagates analytical MTR gradients straight into TTS weights via **Straight-Through Gumbel-Softmax**.

**Step 2 (Minimal Hand Example)**: Take a $V = 2$ vocabulary with logits $\mathbf{z} = (0.8, 0.2)$, Gumbel noise $\mathbf{g} = (0.4, 0.0)$, and temperature $T_g = 1.0$. Perturbed logits $(1.2, 0.2)$ give soft distribution $\tilde{\mathbf{y}} = \operatorname{softmax}(1.2, 0.2) \approx (0.7311, 0.2689)$.

The forward pass emits hard one-hot $\hat{\mathbf{y}}^{\mathrm{ST}} = (1, 0)$ matching MTR's discrete input domain, while the backward pass flows exact gradients to $(z_1, z_2)$ through the soft Jacobian $\frac{1}{T_g}\tilde{y}_v(\delta_{vk} - \tilde{y}_k)$.

**Step 3 (Step-by-Step Derivation & Temperature Bias–Variance Trade-Off)**: From step-$t$ logits $\mathbf{z}_t \in \mathbb{R}^{V}$ and i.i.d. Gumbel draws $g_{t,v} = -\ln(-\ln u_{t,v})$ ($u_{t,v} \sim \mathcal{U}(0, 1)$), temperature $T_g > 0$ defines soft relaxation $\tilde{\mathbf{y}}_t \in \Delta^{V-1}$ and straight-through estimator $\hat{\mathbf{y}}_t^{\mathrm{ST}}$:

$$
\tilde{y}_{t,v} = \frac{\exp\!\left((z_{t,v} + g_{t,v}) / T_g\right)}{\sum_{v'=1}^{V}\exp\!\left((z_{t,v'} + g_{t,v'}) / T_g\right)}, \qquad
\hat{\mathbf{y}}_t^{\mathrm{ST}} = \operatorname{one\_hot}\!\left(\arg\max_v \tilde{y}_{t,v}\right) + \tilde{\mathbf{y}}_t - \operatorname{sg}\!\left(\tilde{\mathbf{y}}_t\right)
\tag{11-19}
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
\tag{11-20}
$$

Equation `(11-20)` exposes the classic **bias–variance trade-off controlled by $T_g$** (reparameterization vs. score-function variance proofs appear in Appendix C §21.1):

- **Cold limit ($T_g \to 0^+$)**: $\tilde{\mathbf{y}}_t$ sharpens toward true one-hot reducing bias, yet the $1/T_g$ Jacobian factor blows gradient variance up at $O(1/T_g^2)$, destabilizing training.
- **Hot limit ($T_g \gg 1$)**: $\tilde{\mathbf{y}}_t$ flattens toward uniform cutting variance sharply, yet divergence between the soft backward Jacobian and hard forward selection widens bias.

Experiment `E11-14` enumerates the exact discrete expected gradient on a 6-token vocabulary to verify Eq. `(11-20)`: analytical soft-branch gradients match central finite differences to `1.03e-10`. Compared against unbiased REINFORCE (variance `0.51733`), sweeping $T_g \in \{0.1, 0.3, 0.5, 1.0, 2.0, 4.0\}$ yields:

| Gumbel Temp $T_g$ (`E11-14`) | ST Gradient $L_2$ Bias | ST Gradient Variance | Cosine vs. True Grad | Soft Var Reduction vs. REINFORCE |
|---:|---:|---:|---:|---:|
| `0.1` (too cold, variance spike) | `0.17856` | `12.08028` | `0.9805` | `0.09×` (worse than REINFORCE) |
| `0.3` | `0.10326` | `2.95751` | `0.9821` | `0.43×` |
| `0.5` | `0.12416` | `1.36836` | `0.9794` | `1.04×` |
| **`1.0` (sweet spot)** | **`0.24030`** | **`0.39613`** | **`0.9707`** | **`5.11×`** |
| `2.0` | `0.37528` | `0.08699` | `0.9558` | `44.20×` |
| `4.0` (too hot, high bias) | `0.46020` | `0.01654` | `0.9422` | `583.95×` |

**Step 4 (Visual Guide)**:

![Figure 57 DiffRO straight-through Gumbel-Softmax temperature sweep comparing gradient bias, variance reduction, and REINFORCE](../figures_en/fig57_ch11_diffro_gumbel_temp.png)

In **Figure 57**, steep variance decay on the left log axis intersects monotonically rising bias inside $T_g \in [0.5, 1.0]$—preserving `>0.97` gradient cosine alignment while cutting variance below one-fifth of REINFORCE and skipping vocoder decoding altogether.

> **Step 5 (Falsifiable Failure Boundary)**: Initializing DiffRO at ultra-low temperature ($T_g \le 0.1$) without annealing or gradient clipping sends backward variance past REINFORCE into divergence; furthermore, if frozen MTR lacks coverage of new speakers or languages, TTS policies learn adversarial token patterns that fool MTR while creating metallic vocoder artifacts.

<a name="sec-11-4-4"></a>

### 11.4.4 Audio RL Algorithm Selection Matrix & SSOT Boundary Notice

The decision matrix below aligns every preference and RL method from §11.3–§11.4 by data format, compute footprint, and failure profile:

| Algorithm Family & Exemplars | Data & Reference Requirements | Core Strength | Audio Failure Boundary | Best-Fit Audio Workloads |
|---|---|---|---|---|
| **DPO** (SpeechAlign / Tango 2 / Emo-DPO) | Offline pairs + $\pi_{\mathrm{ref}}$ | Simplest implementation, stable VRAM | Length mismatch causes duration bias; static ceiling | Talker stability, emotion control, T2A ranking |
| **SimPO** (`2405.14734`) | Offline pairs, **no $\pi_{\mathrm{ref}}$** | Length normalization fixes duration bias; saves VRAM | No reference anchor; high $\beta$ causes drift | Expressive TTS / podcasts with wide duration spread |
| **KTO / TKTO** (`2402.01306` / `2510.05799`) | **Unpaired** binary feedback + $\pi_{\mathrm{ref}}$ | Directly mines production thumbs-down logs; token-level fixes | Sensitive to class balance and $z_0$ estimation | Live TTS telemetry error correction & rare-word repair |
| **GRPO** (R1-AQA / F5R-TTS / Audio-R1) | Online $G$ rollouts + verifier + $\pi_{\mathrm{ref}}$ | Eliminates Critic VRAM; optimizes WER/tIoU directly | All-tie zero-variance collapse, length bias, MoE jitter | Dense-backbone audio QA, timestamping, translation |
| **GSPO** (Qwen3-Omni, `2507.18071`) | Online $G$ rollouts + sequence ratio | Eliminates sparse MoE routing-flip variance spikes | Clip bound must tighten to $10^{-4}$ (never `0.2`) | Post-training large sparse MoE omni models |
| **DiffRO** (CosyVoice 3, `2507.05911`) | Frozen token MTR + Gumbel-Softmax | Bypasses vocoder decoding; low-variance analytical grads | Cold $T_g$ explodes; frozen MTR adversarial blind spots | Multi-objective discrete-token TTS alignment |
| **DuplexPO / MGRD** (see §11.5 `[★★]`) | Critical-window mask / grounding filter | Decouples timing vs. semantics; fixes CoT inverted scaling | Depends on accurate window bounds & grounding judge | Full-duplex interruption & multi-hop acoustic reasoning |
| **VRPO** (DIFFA-2, `2601.23161`) | Absorbing discrete diffusion antithetic ELBO | Cuts likelihood-estimation variance in masked diffusion | Applies solely to masked discrete diffusion LMs | **Complete SSOT derivation in Chapter 15 §15.3** |

> **SSOT Boundary Notice**: Discrete diffusion audio LMs (such as DIFFA-2) lack exact autoregressive token likelihoods; their **Variance-Reduced Preference Optimization (VRPO)** relies on absorbing-state continuous-time ELBOs and antithetic sampling. To respect zero-PUBD discipline, no VRPO equations appear here—see **Chapter 15 §15.3** and **Appendix C §21.2**.

---

<a name="sec-11-5"></a>

## 11.5 `[★★ Advanced]` Full-Duplex Decoupled RL (DuplexPO), Grounded Filtering (MGRD) & Distributed Training Stability

> **Dual-Track Note**: This section targets researchers and systems engineers tackling full-duplex RL, grounded long-horizon acoustic reasoning, and multi-GPU omni clusters. First-pass core readers may jump straight to §11.6. Multi-node CLI launch commands and `ms-swift` / `verl-omni` YAML recipes live in Layer-2 Handbook `HB-03` (`codes/chapters/ch00/research_en/03_training_sft_and_rl_recipes.md`); here we focus on algorithms, VRAM math, and communication boundaries.

Pushing RL from single-turn QA and static TTS to **live full-duplex dialogue**, **long acoustic chains of thought**, and **30B+ sparse MoE clusters** surfaces three fresh obstacles: timing gradients eroding text IQ, shortcut text-surrogate reasoning fooling accuracy verifiers, and heterogeneous audio heads deadlocking under ZeRO sharding. Below we unpack all three 2025–2026 breakthroughs.

<a name="sec-11-5-1"></a>

### 11.5.1 Five-Step Derivation: DuplexPO & FCDR Decoupling on Dynamics-Critical Windows

Chapter 9 framed full-duplex turn-taking via five-state dynamics. Early duplex RL efforts—**WavReward** (`2505.09558`, scoring IQ and interaction EQ), **ORISE** (COLM 2025, online auto-labeling), and **Dual-Axis GRM** (`2604.14920`, splitting content and timing)—all exposed an **Intelligence–Dynamics Trade-Off**: backpropagating interruption rewards across every token of a dialogue overwrites semantic backbone weights, degrading OpenBookQA and MMSU reasoning scores.

**DuplexPO** (Li et al., NeurIPS 2026, `arXiv:2607.07148`) resolves this surgically by separating *when to speak* from *what to say* along both time and gradient flow.

**Step 1 (Surgical-Mask Intuition)**: Over 90% of a five-minute conversation consists of steady semantic exposition. Interactive polish is determined almost entirely inside brief **Dynamics-Critical Windows $W_i$**—turn boundaries, backchannel slots, and milliseconds following user barge-in. DuplexPO activates RL gradients exclusively inside $W_i$, zeroing gradients on every semantic token outside $W_i$ under reference KL anchoring.

**Step 2 (Minimal Hand Example, matching `E11-15`)**: Suppose an interruption window $W_i$ spans steps `2, 3, 4` of a 10-token reply (leaving 7 plain semantic steps outside), with $G = 4$ rollouts and active event flags $(m_{\mathrm{on}}, m_{\mathrm{bc}}, m_{\mathrm{off}}) = (1, 0, 1)$.

Onset errors are `0, 1, 3, 6` frames, stop-tail leaks `0, 1, 4, 8` frames, and chatter penalties `0, 0, 1, 2`. Under illustrative weights `(1.0, 0.8, 0.5, 0.25)` and $k_{\mathrm{on}}=0.35$, FCDR scores evaluate to `+1.0000`, `+0.2047`, `-1.9001`, `-4.3775`, giving clipped group advantages `[+1.0881, +0.7066, -0.3031, -1.4916]`, while gradients on all 7 outside semantic tokens equal exact `0.0`.

**Step 3 (Step-by-Step Derivation & Decoupling Check)**: Inside $W_i$, the **Factorized Conversational Dynamics Reward (FCDR)** decomposes rollout $k$'s temporal credit into four orthogonal terms:

$$
R_{\mathrm{FCD}}^{(i,k)}
= \lambda_{\mathrm{on}}\, m_{\mathrm{on}}^{(i)}\, R_{\mathrm{on}}^{(i,k)}
+ \lambda_{\mathrm{bc}}\, m_{\mathrm{bc}}^{(i)}\, R_{\mathrm{bc}}^{(i,k)}
+ \lambda_{\mathrm{off}}\, m_{\mathrm{off}}^{(i)}\, R_{\mathrm{off}}^{(i,k)}
+ \lambda_{\mathrm{reg}}\, R_{\mathrm{reg}}^{(i,k)}
\tag{11-21}
$$

Event gates $m_{\mathrm{on}}^{(i)}, m_{\mathrm{bc}}^{(i)}, m_{\mathrm{off}}^{(i)} \in \{0, 1\}$ enable active clauses: $R_{\mathrm{on}}^{(i,k)}$ applies exponential decay over onset lag $\tau_{i,k} = \Delta(\hat{g}_{i,k} - g_i)$ against human turn timing $g_i$.

Meanwhile, $R_{\mathrm{bc}}^{(i,k)}$ rewards concise non-intrusive backchannels, $R_{\mathrm{off}}^{(i,k)}$ penalizes lingering frames past barge-in before `<EOS>` or silence, and $R_{\mathrm{reg}}^{(i,k)}$ discourages fragmented cut-ins. Primary-source boundary: exact $(\lambda_{\mathrm{on}}, \lambda_{\mathrm{bc}}, \lambda_{\mathrm{off}}, \lambda_{\mathrm{reg}})$ and kernel bandwidths are `[not disclosed in paper]`; `E11-15` uses illustrative weights matching the published structure.

Group-normalized advantages clip to $[-5, 5]$ to tame long-tail outliers, and policy updates sum strictly over $t \in W_i$:

$$
\begin{aligned}
A_{i,k} &= \operatorname{clip}\!\left(\frac{R_{\mathrm{FCD}}^{(i,k)} - \mu_i}{\sigma_i + \delta},\; -5,\; 5\right), \\
\mathcal{J}_{\mathrm{DuplexPO}}(\theta)
&= \mathbb{E}_{W_i}\!\left[
\frac{1}{G}\sum_{k=1}^{G}\frac{1}{|y_{i,k}|}\sum_{t \in W_i}
\min\!\Big(\rho_{i,k,t}(\theta) A_{i,k},\; \operatorname{clip}\!\left(\rho_{i,k,t}(\theta), 1-\varepsilon, 1+\varepsilon\right) A_{i,k}\Big)
- \beta_{\mathrm{KL}}\, D_{\mathrm{KL}}\!\left(\pi_\theta \,\|\, \pi_{\mathrm{ref}}\right)
\right]
\end{aligned}
\tag{11-22}
$$

Equation `(11-22)` guarantees an exact algebraic invariant: for every outside semantic token $t \notin W_i$, the surrogate derivative is strictly zero. Experiment `E11-15` confirms exact `0.0` outside-window semantic gradient leakage versus `0.08571` in-window gradient norm.

In `arXiv:2607.07148`, DuplexPO boosts interruption yielding on Fisher and Full-Duplex-Bench v3 to **`98.7%–100%`** with near-zero OpenBookQA/MMSU drop. In `E11-15`'s simulation, naive global RL lifts yielding from `76.0%` to `97.09%` while dragging reasoning down to `69.08%`, whereas DuplexPO reaches **`99.38%`** yielding and **`78.12%`** reasoning retention (**`+9.04`** percentage points saved).

**Step 4 (Visual Guide)**:

![Figure 58 Pareto frontier of interruption yielding vs. semantic reasoning retention under DuplexPO critical-window FCDR optimization](../figures_en/fig58_ch11_duplexpo_fcdr_pareto.png)

In **Figure 58**, naive global RL slides downward-right into a zero-sum IQ-versus-speed trap, whereas DuplexPO drives almost horizontally straight onto the upper-right Pareto frontier.

> **Step 5 (Falsifiable Failure Boundary)**: If automated window localization misaligns $W_i$ by over `300 ms`—missing genuine interruption onset frames or pulling long prose passages inside $W_i$—DuplexPO degrades into zero-signal updates or reproduces global RL's semantic decline.

<a name="sec-11-5-2"></a>

### 11.5.2 MGRD Acoustic-Grounding Rejection Filtering & Iterative Distillation

Chapter 7 §7.4 diagnosed "Inverted Scaling" in audio chains of thought via attention dilution, where models turn `<think>` traces into audio-blind **Surrogate Text Thinking (STT)**. At the training level, **Step-Audio-R1** (`arXiv:2511.15848`) fixes this directly through **Modality-Grounded Reasoning Distillation (MGRD)**.

Why does standard accuracy-only GRPO fail against text surrogates? On four-way multiple-choice audio QA or guessable scenarios, an audio-blind trace that guesses the right letter still receives **full positive advantage**, actively reinforcing "ignore the audio, guess from text" shortcuts! MGRD seals that loophole with two coupled gates:

$$
\begin{aligned}
R_{\mathrm{MGRD}}(y_j \mid \mathbf{X}_a, y^*)
&= r_{\mathrm{acc}}(y_{\mathrm{ans}, j}, y^*)
 + \lambda_g\, r_{\mathrm{ground}}(y_{\mathrm{think}, j}, \mathbf{X}_a)
 + \lambda_{\mathrm{fmt}}\, r_{\mathrm{fmt}}(y_j), \\
\mathcal{D}_{\mathrm{ATT}}^{(m)}
&= \left\{(\mathbf{X}_a, \mathbf{X}_p, y_j) \;\middle|\; r_{\mathrm{acc}} = 1 \;\land\; r_{\mathrm{fmt}} = 1 \;\land\; r_{\mathrm{ground}}(y_{\mathrm{think}, j}, \mathbf{X}_a) \ge \tau_g \right\}
\end{aligned}
\tag{11-23}
$$

MGRD cycles through four iterative steps: cold-start SFT, rollout sampling with Eq. `(11-23)` acoustic-grounding rejection filtering at outer round $m = 1,\dots,M$, self-distillation SFT on accepted grounded traces $\mathcal{D}_{\mathrm{ATT}}^{(m)}$, and composite-reward GRPO.

Step-Audio-R1 ablations also prove that strict `<think>...</think>` formatting reward $r_{\mathrm{fmt}}$ is mandatory to prevent reasoning-length collapse across rounds. Primary-source boundary: exact $\lambda_g$ and outer iteration count $M$ are `[not disclosed in paper]`.

Experiment `E11-16` compares both methods across 8 rollouts (3 genuinely grounded correct traces, 2 lucky ungrounded text-surrogate guesses, and 3 wrong traces):

- **Naive accuracy-only GRPO**: Retains all 5 correct traces (mean grounding only `0.5900`) and hands the 2 ungrounded shortcuts an identical **`+0.7746`** positive advantage!
- **MGRD filtering + composite reward**: Rejects both shortcuts cleanly, lifting distilled corpus grounding to **`0.8500`**, while steering dominant GRPO advantage **`+0.9884`** onto grounded reasoning and halving shortcut advantage to **`+0.3565`**.

![Figure 124 Conceptual comparison of DuplexPO critical-window masking and MGRD acoustic-grounding rejection filtering](../figures_en/fig124_concept_duplexpo_mgrd_windows.png)

**Figure 124** highlights their shared mathematical core: DuplexPO applies surgical masking along the **time axis**, while MGRD applies grounding gates along the **sample trajectory axis**. Both prove one unifying law of audio RL—**credit assignment must align with physical acoustic causality, or coarse global scalars inevitably breed cross-modal shortcuts or forgetting**.

<a name="sec-11-5-3"></a>

### 11.5.3 MoE Expert Parallelism (EP), DeepSpeed ZeRO-2/3 Audio-Head Boundaries & VRAM Budgets

Deploying these algorithms on multi-GPU clusters requires accounting for four systems realities driven by **audio sequence inflation** and **heterogeneous multimodal heads**:

1. **Frame rate sets the long-context VRAM floor**: Compared to `~3.5 tok/s` text, raw `50 Hz` encoders emit `30,000` tokens per 10 minutes; `25 Hz` (CosyVoice / Step-Audio) emits `15,000`; `12.5 Hz` (Mimi / GLM-4-Voice / Kimi-Audio / Qwen3-Omni AuT) compresses to `7,500`; `6.25 Hz` patching (MiMo-Audio) drops to `3,750`. Long-window jobs require FlashAttention `varlen` packing plus activation checkpointing.
2. **BF16 stability & mixed-precision AdamW VRAM math**: Deep Conformers, log-Mel normalization, Gumbel-Softmax, and Schulman KL exponentials overflow FP16 scaling into NaNs readily, making **`bfloat16`** compute with **`fp32`** optimizer states the industry standard. Given total parameters $N$, data parallelism $P_{\mathrm{DP}}$, expert parallelism $P_{\mathrm{EP}}$, and expert share $f_{\mathrm{exp}}$, local parameter count is $N_{\mathrm{loc}} = N(1 - f_{\mathrm{exp}} + f_{\mathrm{exp}}/P_{\mathrm{EP}})$. At `16 bytes/param` (`2 B` BF16 weights + `2 B` grads + `12 B` FP32 AdamW), static VRAM across ZeRO stages $z \in \{0, 1, 2, 3\}$ and checkpointed activation VRAM approximate:

$$
M_{\mathrm{static}}(z) =
\begin{cases}
16 N_{\mathrm{loc}}, & z = 0 \\
\left(4 + \frac{12}{P_{\mathrm{DP}}}\right) N_{\mathrm{loc}}, & z = 1 \\
\left(2 + \frac{14}{P_{\mathrm{DP}}}\right) N_{\mathrm{loc}}, & z = 2 \\
\frac{16}{P_{\mathrm{DP}}} N_{\mathrm{loc}}, & z = 3
\end{cases}
\qquad
M_{\mathrm{act}}^{\mathrm{ckpt}} \approx B\, S\, d_{\mathrm{model}}\,(2 L + 34)
\tag{11-24}
$$

Experiment `E11-17` audits per-GPU VRAM at `S=8192` with activation checkpointing for dense 7B and sparse 30B-A3B MoE (strictly separating decimal GB vs. binary GiB per `N7`):

| Model & Parallel Layout (`E11-17`, `S=8192` + Ckpt) | Static + Activation VRAM / GPU (GiB) | Hardware Tier & Systems Notes |
|---|---:|---|
| 7B full-param 1×GPU ZeRO-0 (static floor `112.0 GB`) | `107.37 GiB` | Exceeds single `80 GiB` H100/A100; cannot full-tune on 1 card |
| 7B full-param 4×GPU ZeRO-2 | `38.92 GiB` | Fits `4×48/80 GiB` comfortably; **safe with Talker audio heads** |
| 7B full-param 4×GPU ZeRO-3 | `29.14 GiB` | Saves `~9.8 GiB` weight VRAM; guard against Talker gather deadlocks |
| 7B BF16 LoRA 1×GPU (`1.5%` trainable) | `17.47 GiB` | Runs audio SFT & lightweight alignment on one `24 GiB` consumer GPU |
| 30B-A3B MoE (48L, `88%` experts) 8×GPU `EP=4` + ZeRO-2 | `87.53 GiB` | Requires `8×96/141 GiB`, LoRA, or higher EP + grouped GEMM |

3. **DeepSpeed ZeRO-2 vs. ZeRO-3 Audio-Head Compatibility & Megatron EP**: Official `ms-swift` recipes for Qwen2.5/3-Omni expose one sharp systems boundary: under **DeepSpeed ZeRO-3** full parameter sharding, conditional branching or dynamic Talker execution can trigger cross-rank all-gather deadlocks or gradient mismatches. Thinker-only training under ZeRO-3 or Megatron-Core therefore mandates `ENABLE_AUDIO_OUTPUT=0`; joint Thinker+Talker tuning should default to **DeepSpeed ZeRO-2** or Megatron-Core with expert parallelism `EP`, grouped GEMM, and sequence parallelism.
4. **Differential Cross-Modal Learning Rates & Global Grad-Norm Clipping**: Fresh audio projectors tolerate far larger steps than sensitive pre-trained LLM weights. In experiment `E11-18` (initial loss `47.6250`), applying one projector-sized LR globally without clipping diverges violently (max LLM step `3.24e+44`). Splitting component LRs (e.g., MiMo-Audio `2e-4` projector vs. `3e-5` LLM) plus global norm clipping (7 clip events, max LLM step `0.0367`) converges smoothly to **`0.0003`** within 40 steps.

The table below maps major 2025–2026 open audio/omni training stacks; full installation, YAML configs, and multi-GPU commands for `ms-swift` and `verl-omni` live in Layer-2 Handbook `HB-03`:

| Training Framework | Core Role & Native Audio/Omni Coverage | Primary Training & RL Features | Selection Boundary |
|---|---|---|---|
| **`ms-swift`** | All-round leader; native support for 11 families incl. Qwen2-Audio, Qwen2.5/3-Omni, MiniCPM-o | SFT, LoRA, DPO, GRPO, GSPO, Megatron EP | Fastest omni SFT & GRPO/GSPO path; set `ENABLE_AUDIO_OUTPUT=0` on ZeRO-3 |
| **`verl` / `verl-omni`** | Multi-node distributed RL engine (FSDP + vLLM/SGLang hybrid rollouts) | High-throughput GRPO, GSPO, PPO, AV RL | Top choice when online rollout throughput bottlenecks multi-node RLVR |
| **`Lhotse` + `NVIDIA NeMo`** | Industrial speech data layer (`Shar`, `DynamicCutSampler`) & SALM training | Million-hour bucketing, resumable state, Megatron scale | Foundation for ultra-scale ASR/SpeechLM data pipelines |
| **`Amphion` / `CosyVoice`** | Speech/music generation, codecs, and `Emilia-Pipe` curation | 6-stage wild curation, flow-matching TTS, DiffRO | Top toolkit for TTS corpus building & differentiable token RL |
| **`SLAM-LLM` / `ESPnet` / `OSUM`** | Modular academic SpeechLM & Codec-LM research suites | Fast encoder+adapter ablations, end-to-end SpeechLM | Small/mid-compute academic ablations & coursework |
| **`LLaMA-Factory` / `Unsloth`** | Low-friction YAML & single-GPU optimization (Orpheus / Spark-TTS) | Single-GPU LoRA/QLoRA, DPO, light GRPO | Rapid prototyping & single-card voice fine-tuning |

---

<a name="sec-11-6"></a>

## 11.6 Failure Boundaries, Engineering Selection Matrix & 18 Zero-GPU Exercises (`E11-01` – `E11-18`)

<a name="sec-11-6-1"></a>

### 11.6.1 Falsifiable Failure-Boundary Ledger

Before launching multi-stage pre-training, wild-audio curation, or audio RL at cluster scale, audit these nine falsifiable failure boundaries:

1. **Zero text replay triggers voice-tax collapse**: Dropping pure text replay below `0.10` during full-parameter continual pre-training without MoLoRA or distillation causes `>15`-point drops on text math and reasoning benchmarks.
2. **Over-heated domain mixing triggers rare-domain memorization**: Pushing $T_{\mathrm{mix}}$ high enough to oversample `<1%` rare domains `>10×` past `10` epochs per run induces template repetition and degraded low-resource generalization.
3. **Unmasked sequence packing leaks speaker timbre**: Concatenating audio dialogues without block-diagonal `cu_seqlens` masks and position resets bleeds preceding voices and noise floors into the active utterance.
4. **Extreme DNSMOS gates destroy vocal diversity**: Raising Emilia-Pipe's threshold above `3.8` lifts proxy purity while collapsing duration yield below `5%` and systematically pruning expressive and low-pitched speakers.
5. **Unnormalized DPO induces rushed speech**: When expressive winners approach `2×` the token length of rushed losers under slight reference drift, DPO margins invert negative, rewarding speed-up cheating.
6. **Extreme-difficulty batches freeze GRPO gradients**: Running fixed $G = 8$ binary GRPO on prompts with pass rate $p < 0.05$ or $p > 0.95$ without dynamic filtering wastes `>66%` of rollout groups at exact zero gradient.
7. **WER-only reward hacking wrecks prosody**: Maximizing frozen-ASR `1 - WER` without prosody fidelity and KL anchoring drives proxy WER down while collapsing human MOS into robotic drawling.
8. **Token-level GRPO on MoE or mismatched GSPO clipping**: Token-level GRPO without routing replay suffers `50×` routing-flip spikes on sparse MoE, while GSPO using `0.2` instead of $3\times 10^{-4}\text{--}4\times 10^{-4}$ disables trust-region stability.
9. **Cold DiffRO variance blowup & ZeRO-3 Talker deadlocks**: Setting $T_g \le 0.1$ in DiffRO sends variance past REINFORCE into divergence; running DeepSpeed ZeRO-3 without disabling conditional audio output heads risks cross-rank communication deadlocks.

<a name="sec-11-6-2"></a>

### 11.6.2 Engineering Selection Matrix: Pre-Training, Data, Alignment & Distributed Stacks

| Scenario & Primary Constraint | Recommended Starting Path | Critical Configuration & Guardrails | Cross-Chapter & Handbook Links |
|---|---|---|---|
| **Zero-regression speech hearing (small/mid GPU)** | Frozen LLM + MoLoRA (Phi-4-Multimodal) or self-generated KL distillation (DiVA / DeSTA2.5) | Bypass audio adapters on text paths; set projector LR `~10×` encoder LR | Ch. 2 projectors; `HB-03` |
| **Native omni & emergent audio ICL (large scale)** | 5-stage curriculum + `~50%` text replay + `6.25–12.5 Hz` rate compression | Mix temperature $T_{\mathrm{mix}} \approx 1.5\text{--}2.5$; Stage 1 audio loss off, Stage 2 weighted RVQ | Ch. 4 Thinker–Talker; `HB-03` |
| **Wild podcast & long multilingual curation** | 6-stage Emilia-Pipe + WebDataset/Lhotse Shar + `varlen` packing | Keep source separation & diarization; hold DNSMOS near `3.0`; assert `cu_seqlens` | Ch. 13 corpus red lines; `HB-06` |
| **Offline TTS stability & affect preference alignment** | SimPO (wide duration spread / VRAM saving) or KTO/TKTO (unpaired logs) | Audit length ratios against rushed speech; distinguish SimPO vs. `SimPOTrans` | Ch. 6 4D reward interface |
| **Discrete-token TTS multi-axis online RL** | **DiffRO** (frozen token MTR + straight-through Gumbel-Softmax) | Hold $T_g \in [0.5, 1.0]$ with annealing & KL anchor; spot-check real vocoder audio | Ch. 3 FSQ/RVQ; App. C §21.1 |
| **Dense/MoE audio reasoning & full-duplex RL** | **GRPO** + curriculum (dense), **GSPO** (MoE), **MGRD** (long CoT), **DuplexPO** (duplex) | GSPO $\varepsilon \approx 4\times 10^{-4}$; lock DuplexPO window $W_i$; Megatron EP for MoE | Ch. 7 CoT; Ch. 9 duplex; `HB-03` |
| **Masked discrete diffusion audio LM alignment** | **VRPO** (antithetic ELBO preference optimization) | Sole home in Ch. 15 §15.3 & App. C §21.2; do not apply AR exact likelihoods | Ch. 15 §15.3; App. C §21.2 |

<a name="sec-11-6-3"></a>

### 11.6.3 18 Zero-GPU Hands-On Exercises (`E11-01` – `E11-18`)

Run the command below from the repository root to deterministically reproduce all 18 experiments in **`~0.19 s`** on a standard laptop CPU. Pure-NumPy kernels reside in [`data_curriculum_mixer.py`](../codes/chapters/ch11/core/data_curriculum_mixer.py) and [`grpo_dpo_diffro_toy.py`](../codes/chapters/ch11/core/grpo_dpo_diffro_toy.py), driven by [`chapter11_experiments.py`](../codes/chapters/ch11/chapter11_experiments.py):

```bash
.venv/bin/python -m codes.chapters.ch11.chapter11_experiments
```

Reference verification metrics at fixed seed (`seed=2026`):

- **`E11-01` (Temperature-scaled mixing & limits)**: Verify Eq. `(11-2)` on the 2-domain hand example ($N=[100, 1], T_{\mathrm{mix}}=2$: `toy_p_small_t2=0.090909`, `toy_boost_t2=9.181818`) and 4-domain sweep: rare-dialect share climbs from `1.031%` to `5.869%` (`5.6926×`) and `14.777%` (`14.3336×`) across $T_{\mathrm{mix}} \in \{1, 2, 5\}$, while $T_{\mathrm{mix}}=1000$ sits within $L_1$ error `0.001364` of uniform.
- **`E11-02` (Voice-tax replay dynamics & Pareto knee)**: Verify Eqs. `(11-4)`–`(11-5)` across $\rho_{\mathrm{txt}} \in [0, 1]$: $\rho=0$ drops text to `0.3435` (`0.4365` voice tax) with audio `0.8529`; $\rho=1$ preserves `0.7800` text with `0.0` audio; $\rho=0.50$ balances `0.6449` text and `0.7820` audio; harmonic mean peaks at $\rho^* = 0.55$ (`0.7086`).
- **`E11-03` (Head-to-head five anti-forgetting defenses)**: On the 8D bimodal probe, naive full tuning drops text to `0.6750` (audio `0.7937`); `50%` replay recovers text to `0.8438`; SALMONN 12-step activation tuning yields `0.7688`; MoLoRA holds exact `0.0` text KL drift (`1.0000` text, `0.7375` audio); self-generated KL distillation hits `1.0000` text and `0.8438` audio (KL `0.0774`).
- **`E11-04` (Six-stage Emilia-Pipe wild-audio funnel)**: Track Eq. `(11-6)` on `4,000` clips (`15.22 h`): final yield `5.52 h` (`36.24%`), clean precision rises from `50.80%` to `98.57%`, residual contamination drops from `49.20%` to `1.43%`, mean DNSMOS reaches `3.598`, and mean WER drops to `9.54%`.
- **`E11-05` (DNSMOS threshold yield–precision sweep)**: Across thresholds `2.0 / 2.5 / 3.0 / 3.5 / 4.0`, verify duration yields `40.11% / 39.76% / 36.24% / 21.65% / 4.15%` against precisions `93.03% / 93.89% / 98.57% / 100.0% / 100.0%`, pinpointing the `3.0` elbow.
- **`E11-06` (Multi-stream masked CE: Moshi weighting & MiMo stage switch)**: Verify Eq. `(11-7)` on 8 codebooks: Stage 1 text loss `3.7085` with exact `0.0` audio loss; Stage 2 ($\alpha_{\mathrm{sem}}=10,\ \alpha_{\mathrm{aco}}=1$) assigns `58.82%` audio gradient weight to layer 1, pulling weighted audio loss from `4.50774` to `3.72934`.
- **`E11-07` (Lhotse dynamic bucketing & FlashAttention `varlen` packing)**: On `512` heavy-tailed clips via Eq. `(11-8)`, verify padding waste falls from `68.49%` (fixed) to `20.21%` (Lhotse, `3.87×` attn speedup) to `0.90%` (`varlen`, `99.10%` util, `6.53×` speedup) with exact `0.0` cross-sample attention leakage.
- **`E11-08` (DPO hand check, gradient test & duration bias)**: Verify Eqs. `(11-9)`–`(11-10)`: margin `0.600000`, loss `0.437488`, grad `-0.070869` (`7.18e-11` FD error); $\pi_\theta=\pi_{\mathrm{ref}}$ hits exact $\ln 2 = 0.693147$ (`0.0` error); 2:1 duration pair unnormalized diff inverts to `-68.0` (`dpo_skewed_margin = -1.84`).
- **`E11-09` (SimPO length normalization & exact scale invariance)**: Verify Eq. `(11-11)` resolves duration inversion: normalized rewards `-2.20` vs. `-2.70`, margin `+0.200000` (loss `0.598139`), and exact `0.0` change under $2\times$ length/log-prob scaling.
- **`E11-10` (KTO unpaired preference loss & loss-aversion gradients)**: Verify Eq. `(11-12)` ($\lambda_D=1.0,\ \lambda_U=1.33$) on 6 unpaired clips: total loss `0.583765` (desirable `0.487534`, undesirable `0.631881`), FD max error `3.70e-11`.
- **`E11-11` (GRPO advantages, Schulman KL & zero-variance collapse)**: Verify Eqs. `(11-14)`–`(11-15)`: group advantages `[+1.0, +1.0, -1.0, -1.0]`, `j_grpo=0.053966`, non-negative KL `0.008356`, clip ratio `16.67%`; all-tie group triggers `zero_variance_collapse=True` (`0.0` grad norm); $G=8$ collapse rates at $p \in \{0.05, 0.50, 0.95\}$ equal `66.34% / 0.78% / 66.34%`.
- **`E11-12` (WER-only reward hacking vs. prosody guardrails)**: Track Eq. `(11-16)` over 90 steps: WER-only drops WER from `17.73%` to `2.87%` while drawl hits `1.858` and MOS plunges from `4.1488` to `3.2672` (`-0.8816`); balanced guardrails achieve `4.36%` WER, `0.178` drawl, and `4.4080` MOS.
- **`E11-13` (GSPO sequence ratios vs. MoE routing jitter)**: Verify Eqs. `(11-17)`–`(11-18)`: hand token ratio spikes to `3.3201` vs. sequence `1.0001`; over 128-token MoE Monte Carlo, GRPO std `0.9535` (max `56.85`, `4.33%` clips) compresses **`51,874.2×`** under GSPO to `1.8e-05` (max `1.000056`, `0.0%` clips).
- **`E11-14` (DiffRO straight-through Gumbel-Softmax gradients & temp sweep)**: Verify Eqs. `(11-19)`–`(11-20)`: soft-branch FD max error `1.03e-10`; REINFORCE baseline var `0.51733`; $T_g=0.1$ spikes to `12.08028`, $T_g=1.0$ hits sweet spot `0.39613` (`0.9707` cosine, `5.11×` soft var reduction), $T_g=4.0$ raises bias to `0.46020`.
- **`E11-15` (DuplexPO critical-window FCDR zero leakage & Pareto curve)**: Verify Eqs. `(11-21)`–`(11-22)`: FCDR `[1.0, 0.2047, -1.9001, -4.3775]`, exact **`0.0`** outside-window semantic grad leakage; DuplexPO reaches `99.38%` yielding and `78.12%` reasoning (`+9.04` pts over naive global RL's `69.08%`).
- **`E11-16` (MGRD acoustic-grounding rejection & shortcut suppression)**: Verify Eq. `(11-23)` on 8 traces: naive GRPO keeps 5 traces (mean grounding `0.5900`, shortcut advantage `+0.7746`); MGRD drops both shortcuts (mean grounding `0.8500`), lifting grounded advantage to `+0.9884` while cutting shortcuts to `+0.3565`.
- **`E11-17` (7B & 30B-A3B MoE BF16 distributed VRAM budgets)**: Verify Eq. `(11-24)` at `S=8192` with checkpointing: 7B ZeRO-0 static floor `112.0 GB` (`107.37 GiB` total), 4-GPU ZeRO-2 `38.92 GiB`, 4-GPU ZeRO-3 `29.14 GiB`, 1-GPU LoRA `17.47 GiB`; 30B-A3B MoE on 8 GPUs (`EP=4` + ZeRO-2) `87.53 GiB`.
- **`E11-18` (Differential cross-modal LRs & global gradient clipping)**: Contrast uniform high LR divergence (max LLM step `3.24e+44`) against differential LRs + global norm clipping (7 clips, max LLM step `0.0367`), converging smoothly from `47.6250` to `0.0003`.

---

## Primary References and Further Reading

1. **Multi-Stage Pre-Training, Interleaved Corpora & Anti-Forgetting Defenses**: Nguyen, T. A. et al. (2024), *Spirit-LM* ([arXiv:2402.05755](https://arxiv.org/abs/2402.05755)); Tang, C. et al. (2023), *SALMONN* ([arXiv:2310.13289](https://arxiv.org/abs/2310.13289)); Held, W. et al. (2024), *DiVA: Distilling an End-to-End Voice Assistant Without Instruction Training Data* ([arXiv:2410.02678](https://arxiv.org/abs/2410.02678)); Défossez, A. et al. (2024), *Moshi* ([arXiv:2410.00037](https://arxiv.org/abs/2410.00037)); Chen, Y. et al. (2024), *VoiceBench* ([arXiv:2410.17196](https://arxiv.org/abs/2410.17196)); Wang, X. et al. (2024), *Freeze-Omni* ([arXiv:2411.00774](https://arxiv.org/abs/2411.00774)); Zeng, A. et al. (2024), *GLM-4-Voice* ([arXiv:2412.02612](https://arxiv.org/abs/2412.02612)); Abouelenin, A. et al. (2025), *Phi-4-Mini & Phi-4-Multimodal* ([arXiv:2503.01743](https://arxiv.org/abs/2503.01743)); Xu, J. et al. (2025), *Qwen2.5-Omni* ([arXiv:2503.20215](https://arxiv.org/abs/2503.20215)) & *Qwen3-Omni* ([arXiv:2509.17765](https://arxiv.org/abs/2509.17765)); Ding, D. et al. (2025), *Kimi-Audio* ([arXiv:2504.18425](https://arxiv.org/abs/2504.18425)); Lu, K.-H. et al. (2025), *DeSTA2.5-Audio* ([arXiv:2507.02768](https://arxiv.org/abs/2507.02768)); Goel, A. et al. (2025), *Audio Flamingo 3* ([arXiv:2507.08128](https://arxiv.org/abs/2507.08128)); *VERA: Voice Tax Benchmark* ([arXiv:2509.26542](https://arxiv.org/abs/2509.26542)); Zhang, D. et al. (2025), *MiMo-Audio* ([arXiv:2512.23808](https://arxiv.org/abs/2512.23808)); Cui, J. et al. (2026), *MiniCPM-o 4.5* ([arXiv:2604.27393](https://arxiv.org/abs/2604.27393)).
2. **Large-Scale Wild-Audio Data Engineering, Synthetic Dialogue & Streaming Loaders**: Zhang, B. et al. (2022), *WenetSpeech* ([arXiv:2110.03370](https://arxiv.org/abs/2110.03370)); Mei, X. et al. (2023), *WavCaps* ([arXiv:2303.17395](https://arxiv.org/abs/2303.17395)); Kang, W. et al. (2023), *Libriheavy* ([arXiv:2309.08105](https://arxiv.org/abs/2309.08105)); Li, X. et al. (2023/2024), *YODAS v1* ([arXiv:2406.00899](https://arxiv.org/abs/2406.00899)); He, H. et al. (2024/2025), *Emilia & Emilia-Large* ([arXiv:2407.05361](https://arxiv.org/abs/2407.05361), [arXiv:2501.15907](https://arxiv.org/abs/2501.15907)); Xie, Z. & Wu, C. (2024), *Mini-Omni & VoiceAssistant-400K* ([arXiv:2408.16725](https://arxiv.org/abs/2408.16725)); Fang, Q. et al. (2024), *LLaMA-Omni & InstructS2S-200K* ([arXiv:2409.06666](https://arxiv.org/abs/2409.06666)); Nakata, W. et al. (2026), *DuplexChat* ([arXiv:2607.04941](https://arxiv.org/abs/2607.04941)); Chen, W. et al. (2026), *YODAS v3* ([arXiv:2609.29448](https://arxiv.org/abs/2609.29448)); Ni, Q. et al. (2026), *Emilia2* ([arXiv:2611.13614](https://arxiv.org/abs/2611.13614)); Żelasko, P. et al. (2021), *Lhotse* ([arXiv:2110.12561](https://arxiv.org/abs/2110.12561)).
3. **Offline Preference Optimization & Audio Generation Alignment (DPO / SimPO / KTO)**: Rafailov, R. et al. (2023), *Direct Preference Optimization* ([arXiv:2305.18290](https://arxiv.org/abs/2305.18290)); Ethayarajh, K. et al. (2024), *KTO* ([arXiv:2402.01306](https://arxiv.org/abs/2402.01306)); Cideron, G. et al. (2024), *MusicRL* ([arXiv:2402.04229](https://arxiv.org/abs/2402.04229)); Zhang, D. et al. (2024), *SpeechAlign* ([arXiv:2404.05600](https://arxiv.org/abs/2404.05600)); Majumder, N. et al. (2024), *Tango 2* ([arXiv:2404.09956](https://arxiv.org/abs/2404.09956)); Meng, Y. et al. (2024), *SimPO: Simple Preference Optimization* ([arXiv:2405.14734](https://arxiv.org/abs/2405.14734)); Chen, C. et al. (2024), *UNO* ([arXiv:2406.00654](https://arxiv.org/abs/2406.00654)); Anastassiou, P. et al. (2024), *Seed-TTS* ([arXiv:2406.02430](https://arxiv.org/abs/2406.02430)); Hu, C. et al. (2024), *RIO* ([arXiv:2407.02243](https://arxiv.org/abs/2407.02243)); Gao, X. et al. (2024), *Emo-DPO* ([arXiv:2409.10157](https://arxiv.org/abs/2409.10157)); *FPO* ([arXiv:2502.02950](https://arxiv.org/abs/2502.02950)); *INTP* ([arXiv:2505.04113](https://arxiv.org/abs/2505.04113)); Xia, K. et al. (2025), *MPO* ([arXiv:2509.00685](https://arxiv.org/abs/2509.00685)); *ARDM-DPO* ([arXiv:2509.18928](https://arxiv.org/abs/2509.18928)); Kotoge, R. et al. (2025), *TKTO* ([arXiv:2510.05799](https://arxiv.org/abs/2510.05799)); *Step-Audio-EditX* ([arXiv:2511.03601](https://arxiv.org/abs/2511.03601)); Tan, H. et al. (2026), *SimPOTrans* (two-stage simultaneous translation RL, distinct from SimPO, [arXiv:2610.35042](https://arxiv.org/abs/2610.35042)).
4. **Online Verifiable RL (GRPO / GSPO) & Differentiable Token Optimization (DiffRO)**: Shao, Z. et al. (2024), *DeepSeekMath / GRPO* ([arXiv:2402.03300](https://arxiv.org/abs/2402.03300)); Xie, Z. et al. (2025), *Audio-Reasoner* ([arXiv:2503.02318](https://arxiv.org/abs/2503.02318)); Zhao, J. et al. (2025), *R1-Omni* ([arXiv:2503.05379](https://arxiv.org/abs/2503.05379)); Li, G. et al. (2025), *R1-AQA* ([arXiv:2503.11197](https://arxiv.org/abs/2503.11197)); Sun, X. et al. (2025), *F5R-TTS* ([arXiv:2504.02407](https://arxiv.org/abs/2504.02407)); Wen, C. et al. (2025), *SARI* ([arXiv:2504.15900](https://arxiv.org/abs/2504.15900)); Xing, Z. et al. (2025), *EchoInk-R1* ([arXiv:2505.04623](https://arxiv.org/abs/2505.04623)); Du, Z. et al. (2025), *CosyVoice 3* ([arXiv:2505.17589](https://arxiv.org/abs/2505.17589)); Gao, C., Du, Z. & Zhang, S. (2025), *DiffRO: Differentiable Reward Optimization for LLM based TTS system* ([arXiv:2507.05911](https://arxiv.org/abs/2507.05911)); Zheng, C. et al. (2025), *GSPO: Group Sequence Policy Optimization* ([arXiv:2507.18071](https://arxiv.org/abs/2507.18071)); Wu, J. et al. (2025), *Audio-Thinker* ([arXiv:2508.08039](https://arxiv.org/abs/2508.08039)); Labiausse, T. et al. (2026), *Hibiki-Zero* ([arXiv:2602.11072](https://arxiv.org/abs/2602.11072)); Yu, F. et al. (2026), *AudioRubrics* ([arXiv:2608.02831](https://arxiv.org/abs/2608.02831)); Jeong, H. et al. (2026), *Audio-R1* ([arXiv:2610.34609](https://arxiv.org/abs/2610.34609)).
5. **Full-Duplex Dialogue RL, Grounded Distillation & Open Training Frameworks**: Ji, S. et al. (2025), *WavReward* ([arXiv:2505.09558](https://arxiv.org/abs/2505.09558)); Chen, C. et al. (2025), *ORISE* (COLM 2025, OpenReview); Tian, F. et al. (2025), *Step-Audio-R1 & MGRD* ([arXiv:2511.15848](https://arxiv.org/abs/2511.15848)); *Dual-Axis Generative Reward Model* ([arXiv:2604.14920](https://arxiv.org/abs/2604.14920)); Li, Y. et al. (2026), *DuplexPO: Decoupling Conversational Dynamics in Full-Duplex Spoken Models through Reinforcement Learning* ([arXiv:2607.07148](https://arxiv.org/abs/2607.07148)); Zhou, J. et al. (2026), *DIFFA-2 & VRPO* (full discrete-diffusion derivation in Chapter 15 §15.3, [arXiv:2601.23161](https://arxiv.org/abs/2601.23161)).
