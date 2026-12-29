# Chapter 5 · Eight Families of Self-Supervised Speech and General Audio Representation Learning

🌐 [简体中文](../chapters/05_self-supervised-speech-audio-ssl.md) ｜ **English**

> **Estimated Reading Time**: **45–55 minutes** for a full first-principles study; **20 minutes** via the fast-track diff below if you already know text BERT and visual MAE.
>
> **Fast-Track Diff for LLM Engineers**: If you already understand text masked language models and vision MAEs, four core differences govern continuous sound. First, **collapse prevention without a fixed vocabulary** (§5.1–§5.2) explains why naive waveform MSE or joint online clustering collapses to constants, and how Gumbel-Softmax diversity entropy and offline multi-round K-means break the loop. Second, **scaling past offline re-clustering to millions of hours** (§5.3) contrasts BEST-RQ's frozen random unit-sphere quantization against w2v-BERT 2.0's online `stop_gradient` chaining. Third, **moving from 1D speech to 2D and full-frequency soundscapes** (§5.4) covers BEATs iterative semantic distillation, Dasheng 1.2B's 1D full-frequency patches, and EAT's inverse block masking with `M=16` cloning. Fourth, **the layer-wise information bottleneck** (§5.5) shows why ASR, speaker verification, and audio tagging should almost never pull features from the final layer.
>
> **Prerequisites and Hands-On Entry**: This chapter builds on acoustic front-ends and Mel subsampling to supply the continuous representation backbone for streaming ASR, low-bitrate codec semantic distillation, and omni-modal audio understanding. Expand the embedded interactive lab [Lab-01 (VQ Quantization and Dead-Code Collapse tab)](../assets/readme/lab/lab01_mel_rvq_codec.html?embed=1&tab=vq&lang=en) in §5.2.1 to test quantization behavior live, and work through zero-GPU exercises `q-e05-01` to `q-e05-06` at the end.

Every hour, the internet absorbs hundreds of thousands of hours of podcasts, broadcasts, phone calls, street recordings, and live music, yet less than one part in a thousand carries verified transcripts or frame-level sound-event tags. If auditory AI relied strictly on human annotation, models would either overfit clean read speech in a handful of high-resource languages or stay deaf to thousands of world languages and rich everyday acoustic scenes. Self-supervised learning (SSL) solves this bottleneck by training deep encoders directly on raw unlabeled audio to extract stable, disentangled, transferable frame representations.

> **Minimal Operational Metric Box**: Pretrained auditory representations are evaluated through downstream probes rather than raw pretraining loss. Word/character error rate (`WER / CER ↓`) measures speech recognition, phoneme error rate (`PER ↓`) measures phonetic fidelity, equal error rate (`EER ↓`) measures speaker verification, and `mAP ↑` (AudioSet) alongside `Acc ↑` (ESC-50 / HEAR) measure multi-label and single-label audio tagging. When auditing offline clusters at fixed codebook size $K$, phoneme **Cluster Purity ↑** gauges alignment with ground-truth phonemes. Always match fine-tuning protocols, probe heads, and pretraining corpus scale before comparing models across rows.

---

<a name="sec-5-1"></a>

## 5.1 Why Unlabeled Self-Supervision Matters and the Four SSL Proctor Paradigms

Transplanting text masked language modeling (such as BERT) straight onto audio runs immediately into a physical and mathematical wall. Text comes pre-segmented into discrete tokens from a finite vocabulary with crisp word boundaries. Audio is a high-rate continuous waveform: repeating the exact same sentence with another speaker, another room's reverberation, or a microphone shifted ten centimeters alters every sample and Mel bin, and adjacent phonemes carry no whitespace delimiters.

Skipping discretization and regressing masked spectrogram pixels with naive mean-squared error (MSE) wastes capacity predicting high-frequency micro-noise, local phase jitter, and reverberant tails that carry zero semantic value. Conversely, letting the encoder act as both test-taker and test-writer by clustering its own live hidden states invites an instant zero-loss shortcut: the encoder outputs one constant zero vector for every sound, the clusterer assigns every frame to cluster zero, and loss drops to zero while representations freeze solid. This degenerate collusion is known as **Representation Collapse**.

![Figure 5-SVG-1: Panorama of eight self-supervised speech and general audio families grouped into four proctor paradigms](../figures_en/svg/svg_v3_v1_06_ssl_eight_families.svg)

*Figure 5-SVG-1 organizes the eight leading auditory SSL families by how each constructs its supervision target: online contrastive quantization, offline iterative clustering, frozen random projection, and high-mask MAE or EMA latent prediction.*

Nearly every breakthrough in speech and general audio SSL answers one unifying question: **without human ground truth, who acts as the "exam proctor" for masked frames so the encoder learns high-level semantics while collapse stays mathematically impossible?** Answers partition cleanly into four proctor paradigms:

1. **Online Contrastive Quantization (wav2vec 2.0, front half of w2v-BERT 2.0)**: Pairs the encoder with a differentiable discrete quantizer, trains masked context vectors to distinguish the true quantized target from distractors via contrastive loss, and adds a batch-entropy diversity regularizer so every code stays active.
2. **Offline Iterative Clustering (HuBERT, WavLM, BEATs)**: Separates test-writing and test-taking in time by halting training to run offline clustering or reverse semantic distillation into frozen discrete pseudo-labels, breaking student-proctor collusion physically.
3. **Frozen Random Projection (BEST-RQ, NVIDIA NEST)**: Drops offline re-clustering altogether, using an untrainable random projection matrix and unit-sphere codebook to carve Mel space into fixed Voronoi cells that scale to millions of hours in a single pass.
4. **High-Mask MAE and Slow-EMA Latent Prediction (Dasheng 1.2B, EAT, WavJEPA)**: Targets polyphonic soundscapes via continuous reconstruction under `75%–80%` masking so local interpolation fails, regressing either raw spectrogram patches through a light decoder or slow exponential-moving-average teacher latents.

Rather than treating these eight families as a slogan list, Sections 5.2 through 5.4 dissect every single model using the same **five-part zero-black-box template**: **input tensor and subsampling shape → masking protocol and coverage → target generation and anti-collapse mechanism → exact loss and gradient flow → engineering failure boundary**.

---

<a name="sec-5-2"></a>

## 5.2 Contrastive and Offline-Clustering Speech Routes: wav2vec 2.0, HuBERT, and WavLM

The first wave of speech SSL operated directly on `16 kHz` monaural waveforms. Three landmark models share nearly identical 7-layer convolutional feature extractors, yet diverge sharply in how they construct targets and handle real-world background interference.

<a name="sec-5-2-1"></a>

### 5.2.1 wav2vec 2.0: Gumbel-Softmax STE and Batch-Entropy Diversity Against Collapse

**wav2vec 2.0** (`arXiv:2006.11477`) first demonstrated that pretraining on tens of thousands of hours of unlabeled waveforms plus tiny labeled fine-tuning sets could match or beat fully supervised hybrid ASR. Its complete training loop unfolds in five steps.

**Input Tensor and `320×` Waveform Subsampling**. Raw `16 kHz` audio $\mathbf{x} \in \mathbb{R}^{B \times N}$ enters a 7-layer 1D temporal CNN with kernel widths `(10, 3, 3, 3, 3, 2, 2)` and strides `(5, 2, 2, 2, 2, 2, 2)`. Cumulative stride equals $5 \times 2^6 = \mathbf{320}$ samples, yielding a `20 ms` hop (`50 Hz` frame rate). Applying the convolutional receptive-field recurrence yields exactly **`400` samples (`25 ms`)**, replicating a classical `25 ms` STFT window with `20 ms` stride purely through learned filters. The CNN emits latent features $\mathbf{Z} \in \mathbb{R}^{B \times T \times 512}$, projected to `768` (Base, 12 layers) or `1024` (Large, 24 layers) for the contextual Transformer.

**Masking Protocol**. Each frame starts a masked span independently with probability $p = 0.065$, covering $M = 10$ consecutive frames (`200 ms`, spanning one to two phonemes). Overlapping spans are permitted, masking roughly **`49%`** of all steps with a shared learnable vector $\mathbf{m}_{\mathrm{mask}}$. Crucially, only the Transformer branch sees masked $\mathbf{Z}$; the parallel quantizer branch reads unmasked $\mathbf{Z}$.

**Target Generation and Collapse Prevention**. To discretize unmasked latents $\mathbf{z}_t$ into targets $\mathbf{q}_t$, wav2vec 2.0 employs **Product Quantization** with $G = 2$ codebooks of $V = 320$ entries each ($\mathbf{e}_{g,v} \in \mathbb{R}^{d_q/G}$), concatenating and projecting the selected entries into $\mathbf{q}_t$ ($320^2 = 102{,}400$ combinations). Because hard `argmax` is non-differentiable, it uses the **Gumbel-Softmax Straight-Through Estimator (STE, `arXiv:1611.01144`)**: forward passes take hard `argmax`, while backward passes flow through soft probabilities at temperature $T_g$, annealed exponentially from `2.0` down to `0.5`.

Because STE alone cannot prevent codebooks from collapsing onto a few dominant entries, wav2vec 2.0 adds a **Batch-Entropy Diversity Loss**. It averages each group's soft selection probabilities across all frames in the mini-batch to form $\bar{p}_{g,v}$ and maximizes their Shannon entropy, pushing usage toward uniform balance:

$$
\begin{aligned}
p_{g,v}(\mathbf{z}_t) &= \frac{\exp\!\bigl((l_{g,v} + n_v)/T_g\bigr)}{\sum_{k=1}^{V}\exp\!\bigl((l_{g,k} + n_k)/T_g\bigr)}, \qquad
\mathcal{L}_m = -\sum_{t \in \mathcal{M}} \ln \frac{\exp\!\bigl(\operatorname{sim}(\mathbf{c}_t, \mathbf{q}_t)/T_{\mathrm{con}}\bigr)}{\sum_{\tilde{\mathbf{q}} \in \mathcal{Q}_t}\exp\!\bigl(\operatorname{sim}(\mathbf{c}_t, \tilde{\mathbf{q}})/T_{\mathrm{con}}\bigr)}, \\
\mathcal{L}_d &= \frac{1}{GV}\sum_{g=1}^{G}\sum_{v=1}^{V}\bar{p}_{g,v}\ln \bar{p}_{g,v}, \qquad
\mathcal{L}_{\mathrm{w2v2}} = \mathcal{L}_m + \alpha_{\mathrm{div}}\,\mathcal{L}_d
\end{aligned} \tag{5-1}
$$

> **Symbol Glossary**: Here, $l_{g,v}$ is the logit for codebook $g$ entry $v$, $n_v = -\ln(-\ln u_v)$ is i.i.d. Gumbel noise with $u_v \sim \mathcal{U}(0,1)$, and $T_g$ is the annealed Gumbel temperature. Vector $\mathbf{c}_t$ is the Transformer output at masked frame $t \in \mathcal{M}$, $\mathbf{q}_t$ is its quantized target, and $\mathcal{Q}_t$ contains $\mathbf{q}_t$ plus $K = 100$ distractors sampled from other masked frames of the same utterance at contrastive temperature $T_{\mathrm{con}} = 0.1$. Batch-averaged probabilities $\bar{p}_{g,v}$ exclude Gumbel noise for stable entropy gradients, weighted by $\alpha_{\mathrm{div}} = 0.1$.

**Worked 4-Code Diversity Entropy Check**. Set $G = 1, V = 4$ and evaluate $\mathcal{L}_d$ in Eq. `(5-1)` (minimizing $\mathcal{L}_d$ maximizes batch entropy $H(\bar{p}) = -\sum_v \bar{p}_v \ln \bar{p}_v$):

- **Healthy uniform state** $\bar{\mathbf{p}} = [0.25, 0.25, 0.25, 0.25]$: batch entropy $H = \ln 4 \approx \mathbf{1.386}$, giving $\mathcal{L}_d = -\frac{1}{4}\ln 4 \approx \mathbf{-0.347}$.
- **Skewed degraded state** $\bar{\mathbf{p}} = [0.70, 0.10, 0.10, 0.10]$: batch entropy falls to $H \approx \mathbf{0.940}$, raising $\mathcal{L}_d$ to **`-0.235`**.
- **Full single-code collapse** $\bar{\mathbf{p}} = [1.0, 0.0, 0.0, 0.0]$: entropy collapses to $H = \mathbf{0}$ and $\mathcal{L}_d = \mathbf{0.000}$.

Full collapse incurs a **`+0.347`** penalty over healthy balance. Differentiating gives $\partial \mathcal{L}_d / \partial \bar{p}_v = (\ln \bar{p}_v + 1)/V$, which pushes down crowded codes and shoots toward $-\infty$ for dormant codes, acting like a restoring spring.

**Gradient Flow and Engineering Failure Boundary**. During backpropagation, $\mathcal{L}_m$ updates the Transformer, frontend CNN, and (via STE) the quantizer projections and codebooks, typically paired with an $\ell_2$ penalty on CNN latents; $\mathcal{L}_d$ flows specifically into the quantizer logits. Its structural weakness is **same-utterance false-negative collision**: because all $K = 100$ negatives come from other masked frames of the same clip, long steady vowels (like a `200 ms` `/a/`) or repeated syllables repeatedly sample acoustically identical frames as negatives, causing InfoNCE gradients to fight themselves.

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab01_mel_rvq_codec.html?embed=1&amp;tab=vq&amp;lang=en" data-sim-title="Lab-01 Interactive Lab: Vector Quantization Codebook Utilization, Dead-Code Collapse, and Diversity Balancing">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Interactive Micro-Simulator: Lab-01 Auditory Front-End and Quantization Lab — VQ Codebook Utilization and Collapse
      <span class="sim-embed-sub">Load on demand · Inspect continuous acoustic vectors falling into discrete codebooks and see diversity entropy rescue dead codes</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Expand Interactive Simulator</button>
      <a href="../assets/readme/lab/lab01_mel_rvq_codec.html?tab=vq&amp;lang=en" target="_blank" rel="noopener">Open in New Window</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

<a name="sec-5-2-2"></a>

### 5.2.2 HuBERT: Three-Round Offline Re-Clustering and Mask-Only Gradients Against Identity Copying

To eliminate wav2vec 2.0's online quantizer instability and false-negative collisions, **HuBERT** (Hidden-Unit BERT, `arXiv:2106.07447`) makes a bold simplification: **drop online quantization and contrastive negatives entirely, turning speech pretraining into clean offline discrete classification.**

**Input Tensor and Masking Protocol**. HuBERT keeps the exact same 7-layer `320×` CNN mapping `16 kHz` waveforms to `50 Hz` latents `(B, T, 512)` feeding a 12-layer (Base) or 24-layer (Large) Transformer. Masking sets start probability $p = 0.08$ with span $M = 10$ frames, masking roughly `50%` of time steps.

**Target Generation and Collapse Prevention (Three-Round Offline K-Means)**. HuBERT decouples representation learning from cluster discovery into alternating offline rounds:

- **Round 1 Cold Start**: Extract classical 39-dim MFCCs (13 static + delta + delta-delta) across the unlabeled corpus, run offline Mini-batch K-means with $K = 100$ clusters to assign static labels $z_t^{(1)}$, and train Gen-1 HuBERT-Base from scratch.
- **Round 2 Mid-Layer Refinement**: Freeze Gen-1 HuBERT-Base, extract **Layer-6** contextual features (far cleaner phonetically than raw MFCCs), re-cluster offline into $K = 500$ units $z_t^{(2)}$, and train Gen-2 HuBERT-Base and Large from scratch.
- **Round 3 Large-Scale Polish**: On 60,000-hour Libri-Light for Large / X-Large checkpoints, extract **Layer-9** states from Gen-2 and re-cluster into $K = 500$ units for a third training cycle.

While the neural network trains, disk-resident K-means labels $z_t$ stay completely frozen. The encoder has zero pathway to manipulate the exam key, eliminating collapse by construction. Because every frame classifies against one shared global set of $K$ prototypes, all ten frames of a long vowel share the exact same target label with zero false-negative conflict.

![Figure 96: Comparison of three self-supervised masking paradigms — HuBERT/WavLM offline clustering, BEST-RQ random projection, and Audio-MAE/BEATs 2D spectrogram patches](../figures_en/fig96_concept_ssl_masking_hubert_beats.png)

*Figure 96 contrasts offline K-means clustering (HuBERT / WavLM), frozen random projection (BEST-RQ), and 2D spectrogram patch modeling (BEATs / Audio-MAE).*

**Exact Loss and the $\alpha = 1$ Mask-Only Rule**. HuBERT projects top-layer Transformer outputs $\mathbf{o}_t \in \mathbb{R}^{d_c}$ through a lightweight 256-dim matrix $\mathbf{W}_p \in \mathbb{R}^{256 \times d_c}$ and computes low-temperature cosine similarity against $K$ learnable 256-dim prototypes $\mathbf{e}_c$, combining masked and unmasked cross-entropy terms:

$$
\begin{aligned}
p(c \mid \mathbf{o}_t) &= \frac{\exp\!\bigl(\operatorname{sim}(\mathbf{W}_p \mathbf{o}_t,\, \mathbf{e}_c) / T_{\mathrm{hub}}\bigr)}{\sum_{k=1}^{K}\exp\!\bigl(\operatorname{sim}(\mathbf{W}_p \mathbf{o}_t,\, \mathbf{e}_k) / T_{\mathrm{hub}}\bigr)}, \\
\mathcal{L}_m &= -\sum_{t \in \mathcal{M}} \ln p(z_t \mid \mathbf{o}_t), \qquad
\mathcal{L}_u = -\sum_{t \notin \mathcal{M}} \ln p(z_t \mid \mathbf{o}_t), \qquad
\mathcal{L}_{\mathrm{HuBERT}} = \alpha\,\mathcal{L}_m + (1 - \alpha)\,\mathcal{L}_u
\end{aligned} \tag{5-2}
$$

> **Symbol Glossary**: Here, $\mathbf{W}_p \in \mathbb{R}^{256 \times d_c}$ projects hidden states into 256-dim prototype space, $\mathbf{e}_c \in \mathbb{R}^{256}$ is the learnable embedding for cluster $c$, $T_{\mathrm{hub}} = 0.1$ is cosine temperature, $\mathcal{M}$ is the masked frame set, $z_t \in \{1, \dots, K\}$ is the frozen offline cluster ID, and $\alpha \in [0, 1]$ balances masked vs. unmasked loss.

Two design details are non-negotiable here. First, **why temperature must stay low at $T_{\mathrm{hub}} = 0.1$**: cosine similarity lies strictly inside $[-1, 1]$. Even if the model scores `+1.0` for the true class and `0.0` for all `99` wrong classes at $K = 100$, unscaled Softmax ($T_{\mathrm{hub}} = 1.0$) assigns only $e^1 / (e^1 + 99) \approx \mathbf{2.67\%}$ probability, starving gradients. Dividing by $T_{\mathrm{hub}} = 0.1$ sharpens true-class probability immediately to $e^{10} / (e^{10} + 99) \approx \mathbf{99.55\%}$.

Second, **why production training locks $\alpha = 1$ (gradients only on masked frames)**: if unmasked frames contribute ($\alpha < 1$), shallow CNN outputs already carry local MFCC clues, letting the Transformer cheat with an identity pass-through to crush $\mathcal{L}_u$ without modeling long-range context. Ablations prove that setting $\alpha = 1$ forces all gradients through the `200 ms` masked blackouts, compelling global self-attention to learn phonotactics and co-articulation.

**Gradient Flow and Engineering Failure Boundary**. Gradients flow strictly from $t \in \mathcal{M}$ into $\mathbf{W}_p$, $\mathbf{e}_c$, the Transformer, and the 7-layer CNN, with zero gradient on $z_t$. Two bottlenecks limit HuBERT: extracting features to disk and running distributed K-means across multi-round cycles becomes heavy beyond 100,000 hours, and clean single-speaker pretraining leaves it vulnerable to crosstalk and café background noise.

<a name="sec-5-2-3"></a>

### 5.2.3 WavLM: Online Utterance Mixing and Gated Relative Position Bias (GRPB)

**WavLM** (`arXiv:2110.13900`) targets HuBERT's noise blind spot directly. Real-world speech is rarely a studio monologue; it overlaps with television audio, street traffic, and interrupting speakers. WavLM retains HuBERT's offline-clustering backbone while introducing two landmark upgrades that keep it a staple semantic teacher for modern codecs and speech pipelines.

**Input Tensor and Online Utterance Mixing**. WavLM keeps the `16 kHz` waveform input and 7-layer `320×` CNN (`50 Hz`). During training, the data pipeline stochastically mixes an interfering speech or noise clip $x_{\mathrm{sec}}$ into the primary utterance $x_{\mathrm{prim}}$ in waveform space. To guarantee an unambiguous primary speaker, the protocol enforces a hard geometric guard: **interfering speech overlap must stay strictly below `50%` of primary duration** ($\rho_{\mathrm{ovl}} = L_{\mathrm{sec}} / L_{\mathrm{prim}} < 0.5$).

**Target Generation and Collapse Prevention**. The decisive twist happens at the label head: WavLM feeds the **noisy, overlapped waveform** into the masked encoder, yet requires masked predictions to recover the offline HuBERT cluster IDs $z_t^{\mathrm{prim}}$ extracted from the **clean, unmixed primary speaker**. To fill a `200 ms` masked gap buried under crosstalk, the encoder must lock onto the primary speaker's timbre from clean segments and strip out the interferer, learning ASR, speaker verification, and single-channel denoising in one checkpoint.

**Gated Relative Position Bias (GRPB) and Gradient Flow**. Static relative position biases apply the same distance decay to every frame, ignoring acoustic content: a plosive burst only cares about `2–3` neighboring frames, whereas speaker tracking spans hundreds. WavLM adds **Gated Relative Position Bias (GRPB)** inside self-attention so each query $\mathbf{q}_i$ dynamically scales the static bucket bias $d_{i-j}$:

$$
\begin{aligned}
g_i^{(\mathrm{update})} &= \sigma\!\bigl(\mathbf{u}^\top \mathbf{q}_i\bigr), \qquad
g_i^{(\mathrm{reset})} = \sigma\!\bigl(\mathbf{w}_{\mathrm{rst}}^\top \mathbf{q}_i\bigr), \\
\tilde{r}_{i-j} &= \omega_{\mathrm{grpb}}\, g_i^{(\mathrm{reset})}\, d_{i-j}, \qquad
r_{i-j}^{\mathrm{gated}} = d_{i-j} + g_i^{(\mathrm{update})}\, d_{i-j} + \bigl(1 - g_i^{(\mathrm{update})}\bigr)\,\tilde{r}_{i-j}, \\
a_{ij} &= \frac{\mathbf{q}_i^\top \mathbf{k}_j}{\sqrt{d_k}} + r_{i-j}^{\mathrm{gated}}
\end{aligned} \tag{5-3}
$$

> **Symbol Glossary**: Here, $\mathbf{q}_i, \mathbf{k}_j \in \mathbb{R}^{d_k}$ are frame-$i$ query and frame-$j$ key vectors, $d_{i-j} \in \mathbb{R}$ is the bucketed static relative bias shared across heads, $\mathbf{u}$ and $\mathbf{w}_{\mathrm{rst}}$ are learnable update and reset gate vectors, $\sigma(\cdot)$ is Sigmoid, $\omega_{\mathrm{grpb}}$ is a learnable scalar, and $a_{ij}$ is the gated attention logit. The masked cross-entropy loss mirrors Eq. `(5-2)` ($\alpha = 1, T_{\mathrm{hub}} = 0.1$), pairing noisy context $\mathbf{o}_t^{\mathrm{mix}}$ against clean primary targets $z_t^{\mathrm{prim}}$.

**Quick Boundary Limit Check**. Set static bias $d_{i-j} = -2.0$ and scalar $\omega_{\mathrm{grpb}} = 0.5$:

- When a plosive onset demands tight local focus, opening the update gate ($g_i^{(\mathrm{update})} = 1.0$) zeroes the third term and yields $r_{i-j}^{\mathrm{gated}} = -2.0 + (-2.0) = \mathbf{-4.0}$, doubling long-range suppression.
- When tracking speaker identity across a sentence, closing both gates ($g_i^{(\mathrm{update})} = 0, g_i^{(\mathrm{reset})} = 0$) recovers baseline $d_{i-j} = \mathbf{-2.0}$; if $\omega_{\mathrm{grpb}} < 0$ with the reset gate open, distant penalties soften further to let cross-utterance speaker cues through.

**Engineering Failure Boundary**. Although WavLM topped SUPERB across full-stack speech tasks, two hard boundaries remain. First, its 1D speech CNN and speech-cluster labels hit a structural ceiling on polyphonic music and overlapping non-speech soundscapes. Second, operating at `16 kHz` (Nyquist limit `8 kHz`) strips high-frequency fricatives and instrument overtones at entry, so it cannot handle `24–48 kHz` hi-fi acoustic reconstruction alone.

**Multi-Speaker Turn-Taking and Channel-Mismatch Listening Contrasts (`rb_t2`, shared export gain `0.869503`, Public Domain Mark 1.0)**. Lower your playback volume first and audition five real-source clips highlighting the speaker-tracking and channel-invariance cues that WavLM-style full-stack speech encoders must preserve:

| Audio Clip Link | Duration | Real Acoustic and Speaker Condition | Representation Listening Focus |
|---|---:|---|---|
| [rb_t2_01.ogg](../assets/audio/real_bench/part1/rb_t2_01.ogg) | `6.81 s` | Two-speaker clean turn-taking dialogue (zero overlap) | Clean timbre separation and turn gaps as the baseline reference |
| [rb_t2_03.ogg](../assets/audio/real_bench/part1/rb_t2_03.ogg) | `6.61 s` | Three-speaker rapid turn switching (diarization stress) | Dense short turns stressing GRPB cross-frame speaker anchoring |
| [rb_t2_04.ogg](../assets/audio/real_bench/part1/rb_t2_04.ogg) | `3.77 s` | Same-speaker clean near-field enrollment sample | Clean near-field reference anchor paired with `rb_t2_05` channel shift and `rb_t2_06` impostor probe |
| [rb_t2_05.ogg](../assets/audio/real_bench/part1/rb_t2_05.ogg) | `4.07 s` | Same-speaker mismatched channel probe (telephony + reverb) | Bandlimiting and reverberation probing channel-invariant features |
| [rb_t2_06.ogg](../assets/audio/real_bench/part1/rb_t2_06.ogg) | `3.47 s` | Cross-speaker same-gender impostor negative sample (Female B) | Close pitch-range contrast testing shallow-to-mid speaker separation |

---

<a name="sec-5-3"></a>

## 5.3 Re-Clustering-Free Scaling to Millions of Hours: BEST-RQ and w2v-BERT 2.0

Once unlabeled audio corpora expand from tens of thousands of hours to millions of hours across `100+` languages, multi-round offline re-clustering becomes an operational wall: extracting intermediate features from 4 million hours to disk and running distributed K-means burns thousands of GPU hours and hundreds of `TiB` of scratch storage. Two modern architectures break free from offline re-clustering entirely.

<a name="sec-5-3-1"></a>

### 5.3.1 BEST-RQ: Frozen Random Projections and Why Unit-Sphere Geometry Never Collapses

**BEST-RQ** (BERT-based Speech pre-Training with Random-projection Quantizer, `arXiv:2202.01855`) delivered the most counterintuitive result in auditory SSL: **you do not need learned clusters or even a trainable quantizer—a randomly initialized, permanently frozen projection matrix and random codebook carve Mel space into labels good enough to train top-tier Conformer encoders.**

**Input Tensor and 4-Frame Stacked `25 Hz` Alignment**. Skipping the 7-layer waveform CNN, BEST-RQ ingests `80`-bin `100 Hz` Log-Mel spectrograms normalized per dimension to zero mean and unit variance. On the target branch, stacking **`4` consecutive frames** along channels forms **`320`-dim `25 Hz` (`40 ms`)** vectors $\mathbf{x}_t \in \mathbb{R}^{320}$. On the encoder branch, two strided convolutions (`4×` time reduction) feed a deep Conformer backbone aligned to the exact same `25 Hz` clock.

![Figure 10: Cumulative stride, convolutional receptive field, and overlap ratio across five audio front-end stems](../figures_en/fig10_ch02_ssl_stride_rf_compare.png)

*Figure 10 contrasts `320×` raw-waveform convolutional stems against strided Mel-spectrogram stems in cumulative hop, receptive field, and frame overlap.*

**Masking Protocol**. Random `400 ms` (`40`-frame) blocks mask `40%–60%` of the `100 Hz` Mel input. Instead of zero-filling, BEST-RQ replaces masked frames with small Gaussian noise (mean `0`, std `0.1`), erasing original spectral cues without distorting early convolution and normalization variance statistics.

**Target Generation and Anti-Collapse Geometry (JL Lemma and Unit Sphere)**. The quantizer holds just two matrices: a Xavier-initialized random projection $\mathbf{A} \in \mathbb{R}^{d_c \times 320}$ (typically $d_c = 16$) and a standard-normal random codebook $\mathbf{C} \in \mathbb{R}^{V \times d_c}$ (typically $V = 8{,}192$). **Both remain completely frozen from step 0 with zero gradients and zero updates**. Each stacked Mel vector $\mathbf{x}_t$ is projected by $\mathbf{A}$, $\ell_2$-normalized onto the unit hypersphere alongside all codewords $\mathbf{c}_v$, and mapped to its nearest neighbor index $y_t$:

$$
\begin{aligned}
\hat{\mathbf{u}}_t &= \frac{\mathbf{A}\mathbf{x}_t}{\|\mathbf{A}\mathbf{x}_t\|_2}, \qquad
\hat{\mathbf{c}}_v = \frac{\mathbf{c}_v}{\|\mathbf{c}_v\|_2}, \qquad
y_t = \arg\min_{v \in \{1, \dots, V\}} \left\|\hat{\mathbf{u}}_t - \hat{\mathbf{c}}_v\right\|_2, \\
\mathcal{L}_{\mathrm{BEST\text{-}RQ}} &= -\frac{1}{|\mathcal{M}|}\sum_{t \in \mathcal{M}} \ln \operatorname{Softmax}\!\bigl(\mathbf{W}_{\mathrm{cls}}\mathbf{h}_t\bigr)_{y_t}
\end{aligned} \tag{5-4}
$$

> **Symbol Glossary**: Here, $\mathbf{x}_t \in \mathbb{R}^{320}$ is the 4-frame stacked normalized Mel vector, $\mathbf{A}$ and $\mathbf{C} = \{\mathbf{c}_v\}_{v=1}^V$ are the permanently frozen random projection and codebook, $\hat{\mathbf{u}}_t$ and $\hat{\mathbf{c}}_v$ lie on the unit sphere $\mathbb{S}^{d_c - 1}$, $\mathbf{h}_t$ is the encoder's `25 Hz` hidden state at masked step $t \in \mathcal{M}$, and $\mathbf{W}_{\mathrm{cls}}$ is a standard linear classification head.

Why can random labels that know nothing about linguistics train representations rivaling HuBERT? Two elementary geometric properties explain it:

1. **Johnson-Lindenstrauss (JL) Distance Preservation**: High-dimensional random linear projections do not scramble data; with high probability they preserve pairwise Euclidean distances and angles. Different instances of `/s/` that sit close in 320-dim Mel space stay close after projection and land in the same random Voronoi cell, while `/a/` and `/s/` stay far apart in separate cells.
2. **Unit-Sphere Loudness Invariance Plus Permanent Freezing**: Projecting onto $\mathbb{S}^{d_c - 1}$ strips speaker loudness differences so only spectral shape matters, while freezing $\mathbf{A}$ and $\mathbf{C}$ seals off collapse permanently. Even if only `10%–30%` of the `8,192` random cells activate on real speech, hundreds to thousands of consistent acoustic partitions force the masked encoder to learn phonetics, prosody, and context.

**Quick 2D Unit-Circle Check**. Set $d_c = 2$ with four frozen axis codewords $\hat{\mathbf{c}}_1=(1,0), \hat{\mathbf{c}}_2=(0,1), \hat{\mathbf{c}}_3=(-1,0), \hat{\mathbf{c}}_4=(0,-1)$. Suppose two same-phoneme frames project to $(3, 4)$ and $(6, 8)$ (differing only by `2×` volume), while a different phoneme projects to $(-4, 3)$. After $\ell_2$ normalization, both same-phoneme frames collapse to $(0.6, 0.8)$—closest to $\hat{\mathbf{c}}_2=(0,1)$ with dot product `0.8 > 0.6`—receiving label **`2`**. The third normalizes to $(-0.8, 0.6)$, closest to $\hat{\mathbf{c}}_3=(-1,0)$ (`0.8`), consistently receiving label **`3`**.

**Gradient Flow and Engineering Failure Boundary**. BEST-RQ has the cleanest gradient path of all eight families: zero gradients, zero sync traffic, and zero optimizer states on the quantizer. Production descendant **NVIDIA NEST** (`arXiv:2408.13106`) combines `8×` FastConformer, BEST-RQ, and WavLM-style generalized noise mixing into a fast multi-task backbone. Its main failure mode is **extreme sensitivity to input normalization**: skipping per-bin zero-mean unit-variance normalization pushes all vectors into one octant and causes severe static codebook skew. On very small corpora (`< 100 h`), random cells also lag refined K-means slightly, so engineers often add multiple parallel random codebooks to cut partition variance.

<a name="sec-5-3-2"></a>

### 5.3.2 w2v-BERT 2.0: Online Contrastive-to-Masked Chaining Across 4.5M Multilingual Hours

Whereas BEST-RQ drops learned discrete units completely, **w2v-BERT 2.0**—the `~600M`-parameter encoder behind Meta's SeamlessM4T (`arXiv:2308.11596`) and Seamless (`arXiv:2312.05187`), pretrained on **4.5 million hours across 143 languages**—eliminates offline re-clustering a different way. It **chains wav2vec 2.0 contrastive quantization and HuBERT masked prediction sequentially inside one single computation graph, separated by a `stop_gradient` firewall**.

**Input Tensor and Split 24-Layer Conformer Topology**. `80`-bin `100 Hz` Mel features pass through strided convolutions to `50 Hz` (`20 ms` stride) and enter a **24-layer Conformer** split cleanly into two halves:

- **Front 12 Layers (Contrastive Module)**: Acts as an online target generator. A product quantizer (Gumbel-Softmax STE + diversity loss) quantizes unmasked entry conv features $\mathbf{z}_t^{\mathrm{conv}}$ into targets $\mathbf{q}_t$ and discrete IDs $z_t^{\mathrm{onl}}$. Masked features run through Layers `1–12` to produce $\mathbf{c}_t^{(12)}$, trained against $\mathbf{q}_t$ via contrastive plus diversity loss $\mathcal{L}_{\mathrm{con}} + \alpha_{\mathrm{div}}\mathcal{L}_{\mathrm{div}}$. Joint contrastive training endows $z_t^{\mathrm{onl}}$ with far cleaner contextual quality than static MFCC clusters.
- **Back 12 Layers (Masked Prediction Module)**: Acts as a deep semantic refiner. Masked representations continue through Layers `13–24` to produce $\mathbf{h}_t^{(24)}$, predicting the live discrete IDs $z_t^{\mathrm{onl}}$ via standard masked cross-entropy $\mathcal{L}_{\mathrm{mlm}}$.

**Target Generation and the `stop_gradient` Firewall**. Why must a hard **`stop_gradient`** sit between online IDs $z_t^{\mathrm{onl}}$ and the upper masked loss $\mathcal{L}_{\mathrm{mlm}}$? Without it, Layers `13–24` would backpropagate directly into the quantizer to push every frame onto one easy constant code, overpowering diversity regularization and triggering cascading collapse. With `stop_gradient`, the quantizer answers only to contrastive and diversity losses while Layers `13–24` focus purely on masked prediction:

$$
\begin{aligned}
z_t^{\mathrm{onl}} &= \operatorname{sg}\!\Bigl(\arg\max_{v}\, p_v\bigl(\mathbf{z}_t^{\mathrm{conv}}\bigr)\Bigr), \\
\mathcal{L}_{\mathrm{mlm}} &= -\frac{1}{|\mathcal{M}|}\sum_{t \in \mathcal{M}} \ln \operatorname{Softmax}\!\bigl(\mathbf{W}_{\mathrm{mlm}}\mathbf{h}_t^{(24)}\bigr)_{z_t^{\mathrm{onl}}}, \\
\mathcal{L}_{\mathrm{w2v\text{-}BERT}} &= \beta_c\bigl(\mathcal{L}_{\mathrm{con}} + \alpha_{\mathrm{div}}\mathcal{L}_{\mathrm{div}}\bigr) + \beta_m\,\mathcal{L}_{\mathrm{mlm}}
\end{aligned} \tag{5-5}
$$

> **Symbol Glossary**: Here, $\operatorname{sg}(\cdot)$ denotes `stop_gradient` (identity forward, zero derivative backward), $\mathbf{z}_t^{\mathrm{conv}}$ is the unmasked entry conv latent, $z_t^{\mathrm{onl}}$ is the live discrete target ID (summed over codebook groups in practice), $\mathbf{h}_t^{(24)}$ is the Layer-24 masked output, and $\beta_c, \beta_m$ balance both stages (typically `1.0` each). Relative to original w2v-BERT, version 2.0 stabilizes multilingual codebook dynamics while scaling corpus hours and steps massively.

**Gradient Flow and Engineering Failure Boundary**. Gradients from $\mathcal{L}_{\mathrm{mlm}}$ travel back down the main trunk from Layer `24` through Layer `12` to the stem—refining all 24 layers—while never crossing $\operatorname{sg}(\cdot)$ into the target quantizer. Two engineering caveats apply: maintaining both contrastive negative sampling and deep classification demands higher VRAM and per-step compute than BEST-RQ, and across `143` long-tail languages, raw uniform sampling drowns low-resource tongues unless balanced by temperature resampling $P_L \propto (D_L / \sum_j D_j)^\gamma$ ($\gamma \in [0.3, 0.5]$).

---

<a name="sec-5-4"></a>

## 5.4 General Audio and Full-Frequency SSL: BEATs, Dasheng 1.2B, and EAT

Outside clean speech, all five families above stumble quickly on everyday soundscapes. Single-speaker speech behaves largely as a **1D monophonic trajectory** (one vocal tract emitting one phoneme at a time along a single harmonic series), so collapsing frequency bins into channels works well. Street traffic, kitchen clutter, and orchestral music, by contrast, form **2D polyphonic textures** where a `150 Hz` engine rumble, `1 kHz` conversation, and `6 kHz` glass shatter overlap in the exact same millisecond. General-audio SSL therefore evolved three distinct modern paradigms.

![Figure 5-ARCH-1: Architecture comparison across four self-supervised auditory front-end families (WavLM, BEST-RQ, BEATs, and EAT/MERT)](../figures_en/svg/svg_arch_ch02_ssl_wavlm_beats_mert.svg)

*Figure 5-ARCH-1 places 1D speech pipelines (WavLM, BEST-RQ) alongside 2D spectrogram-patch pipelines (BEATs, EAT) to highlight patching geometry and proctor target differences.*

<a name="sec-5-4-1"></a>

### 5.4.1 BEATs: `16×16` 2D Spectrogram Patches and Iterative Reverse Feature Distillation

**BEATs** (Bidirectional Encoder representation from Audio Transformers, `arXiv:2212.09058`) noted that pure pixel-level 2D spectrogram reconstruction as in Audio-MAE (`arXiv:2207.06405`) spends capacity memorizing high-frequency texture noise, while speech MFCC clustering fails on general audio. BEATs resolves this with an **alternating iterative distillation loop where encoder and Acoustic Tokenizer mutually upgrade each other**.

**Input Tensor and `16×16` 2D Patching**. `16 kHz` audio converts to a `128`-bin `100 Hz` Mel spectrogram (about `998 × 128` for `10 s`, padded to `992 × 128` or `1024 × 128`) and splits like a Vision Transformer into non-overlapping **`16 × 16` time-frequency patches** (`160 ms × 16` Mel bins). A `10 s` clip becomes $62 \times 8 = \mathbf{496}$ patches, linearly projected with positional encodings into a 12-layer bidirectional ViT.

**Masking Protocol**. Because 2D Mel spectrograms are smooth along both time and frequency, masking only `49%` lets a ViT interpolate easily from four neighboring patches. BEATs raises random patch masking aggressively to **`75%`**, forcing cross-band harmonic reasoning and multi-second scene context.

**Target Generation and Collapse Prevention (Reverse Feature Distillation)**. BEATs alternates freezing the Tokenizer and freezing the encoder across rounds:

1. **Round 1 Cold Start (Random-Projection Tokenizer)**: Starting without a semantic teacher, BEATs applies a frozen BEST-RQ-style random projection to assign initial labels $z_i^{(1)}$ per `16 × 16` patch and trains Gen-1 encoder $\mathrm{Enc}^{(1)}$ via masked cross-entropy.
2. **Reverse Feature Distillation for Gen-$r$ Acoustic Tokenizer**: Before Round $r \ge 2$, BEATs **freezes the previous encoder $\mathrm{Enc}^{(r-1)}$ as a semantic teacher** and trains a discrete **Acoustic Tokenizer** whose decoder reconstructs the teacher's high-level outputs $\mathbf{o}_i^{(r-1)}$ from quantized codes $\mathbf{e}_{z_i}$. Instead of teaching deep layers from crude clusters, **deep semantic representations distill cleaner discrete codebooks**.
3. **Freeze New Tokenizer to Train Gen-$r$ Encoder**: Once converged and frozen, each discrete code represents a crisp acoustic concept (such as *"dog-bark onset"*, *"high-register piano chord"*, or *"raindrop background"*). Labeling all patches with $z_i^{(r)}$ trains $\mathrm{Enc}^{(r)}$ (three rounds set new AudioSet mAP records; community follow-up **OpenBEATs** `arXiv:2507.14129` released fully open training recipes and multi-domain data).

$$
\begin{aligned}
\mathcal{L}_{\mathrm{tok}}^{(r)} &= \sum_{i=1}^{N_p} \left( \left\| \hat{\mathbf{o}}_i^{(r)} - \operatorname{sg}\!\bigl(\mathbf{o}_i^{(r-1)}\bigr) \right\|_2^2 + \left\| \operatorname{sg}\!\bigl(\mathbf{h}_i^{\mathrm{tok}}\bigr) - \mathbf{e}_{z_i} \right\|_2^2 + \beta_{\mathrm{cmt}} \left\| \mathbf{h}_i^{\mathrm{tok}} - \operatorname{sg}\!\bigl(\mathbf{e}_{z_i}\bigr) \right\|_2^2 \right), \\
\mathcal{L}_{\mathrm{BEATs}}^{(r)} &= -\frac{1}{|\mathcal{M}|}\sum_{i \in \mathcal{M}} \ln P_{\mathrm{Enc}^{(r)}}\!\bigl(z_i^{(r)} \;\big|\; \mathbf{X}_{\setminus \mathcal{M}}\bigr)
\end{aligned} \tag{5-6}
$$

> **Symbol Glossary**: Here, $N_p$ is the number of `16×16` patches, $\mathbf{o}_i^{(r-1)}$ is the frozen previous encoder's semantic target for patch $i$, $\hat{\mathbf{o}}_i^{(r)}$ is the Tokenizer's decoded reconstruction, $\mathbf{h}_i^{\mathrm{tok}}$ is the pre-quantization vector matched to code $\mathbf{e}_{z_i}$ with commitment weight $\beta_{\mathrm{cmt}}$ (plus EMA codebook updates), and $\mathcal{L}_{\mathrm{BEATs}}^{(r)}$ is masked cross-entropy over masked patches $\mathcal{M}$.

**Gradient Flow and Engineering Failure Boundary**. Within every stage, teacher and student never co-adapt: gradients stop at $\operatorname{sg}(\mathbf{o}_i^{(r-1)})$ during Tokenizer training, and the Tokenizer freezes during encoder training. BEATs' primary engineering limit is that **2D patching breaks strict 1D temporal alignment**: every `160 ms` slice splits into `8` frequency tokens (`496` tokens per `10 s`, effectively `50 Hz`), inflating LLM KV-cache cost and preventing clean causal streaming.

<a name="sec-5-4-2"></a>

### 5.4.2 Dasheng 1.2B: Full-Frequency 1D Temporal Patch MAE and `16×` Attention Speedup

Can a general-audio encoder cover full-spectrum soundscapes while emitting a compact **1D temporal stream** ready for LLMs? Xiaomi's **Dasheng** (`arXiv:2406.06992`, scaling up to **1.2B** open parameters and powering `MiDashengLM` `arXiv:2508.03983`) solves this tension with a clean **Full-Frequency 1D Temporal-Patch MAE**.

![Figure PF-88: Original Dasheng architecture showing 64x4 full-frequency 1D patch MAE pretraining and downstream evaluation](../figures/papers/tier1/PF-88.png)

*Figure PF-88 (adapted from Dasheng `arXiv:2406.06992`). `Chunkify` slices a 64-bin Mel spectrogram into `64×4` full-frequency 1D patches at `25 Hz` (green); only `25%` visible patches (blue `V1, V4`) enter the heavy `DASHENG` encoder while the lightweight `Decoder` reinserts `75%` mask tokens (orange `M`) only during training, leaving a clean `25 Hz` encoder for inference and probing.*

**Input Tensor and `64 × 4` Full-Frequency 1D Patching**. Following Figure `PF-88`, Dasheng extracts `64`-bin `100 Hz` Mel features and runs `Chunkify` across time only: every **`4` frames (`40 ms`)** across all **`64` frequency bins** form one **`64 × 4` 1D patch** (flattened to `256` dims). Two immediate benefits follow. First, `10 s` (`1,000` frames) yields just **`250` patches**, half of BEATs' `496`. Second, the output is natively a monotonic **`25 Hz` 1D stream** that downsamples trivially to `12.5 Hz` or `5 Hz` for LLM prefixes without frequency-axis reshuffling.

**Masking Protocol and `~16×` Attention Speedup**. Adopting asymmetric MAE masking, Dasheng hides **`75%`** of 1D patches and feeds **only the remaining `25%` visible patches** into the heavy backbone (`86M`, `0.6B`, or `1.2B` parameters; blue blocks `V1, V4` in Fig. `PF-88`). Only after the encoder finishes does a tiny shallow `Decoder` reinsert learnable mask tokens to reconstruct raw Mel pixels.

**Exact Speedup Arithmetic**. A `10 s` clip has $N = 250$ patches at `25 Hz`. Feeding all `250` tokens into a 1.2B bidirectional encoder requires $250^2 = \mathbf{62{,}500}$ attention pairs per layer. Passing only `25%` visible tokens ($N_{\mathrm{vis}} = \lceil 0.25 \times 250 \rceil = \mathbf{63}$) drops pairs to $63^2 = \mathbf{3{,}969}$—a **`15.7×` reduction** (asymptotically $1 / 0.25^2 = \mathbf{16\times}$)—while linear and FFN compute drops **`4×`**. That efficiency makes scaling to `1.2B` over `272k` hours of mixed speech, music, and soundscapes practical.

**Target Generation, Exact Loss, and Collapse Immunity**. Dasheng regresses normalized patch pixels strictly over the `75%` masked subset $\mathcal{M}$:

$$
\mathcal{L}_{\mathrm{Dasheng}} = \frac{1}{|\mathcal{M}|}\sum_{t \in \mathcal{M}} \frac{1}{F \cdot W_t}\left\|\hat{\mathbf{X}}_t - \tilde{\mathbf{X}}_t\right\|_F^2, \qquad
\tilde{\mathbf{X}}_t = \frac{\mathbf{X}_t - \mu(\mathbf{X}_t)}{\sqrt{\sigma^2(\mathbf{X}_t) + \epsilon}} \tag{5-7}
$$

> **Symbol Glossary**: Here, $\mathbf{X}_t \in \mathbb{R}^{F \times W_t}$ is the $t$-th `64 × 4` Mel patch ($F=64, W_t=4$), $\tilde{\mathbf{X}}_t$ is its per-patch normalized target preventing high-energy low frequencies from dominating gradients, $\hat{\mathbf{X}}_t$ is the decoder reconstruction, $\|\cdot\|_F^2$ is squared Frobenius norm, and $\mathcal{M}$ is the `75%` masked patch set.

**Gradient Flow and Engineering Failure Boundary**. Because targets $\tilde{\mathbf{X}}_t$ come straight from physical spectrograms with zero parameter coupling, MAE is naturally immune to student-teacher collapse; after training, the decoder is discarded and inference feeds `100%` of patches through the backbone. Two boundaries matter: coarse `40 ms` patches and pixel MSE trail `50 Hz` speech SSL on crisp phoneme boundary alignment, and lowering mask rate below `50%` lets the light decoder interpolate locally, hollowing out high-level semantics.

<a name="sec-5-4-3"></a>

### 5.4.3 EAT: `80%` Inverse Block Masking, EMA Teacher, UFO Dual Loss, and `M=16` Cloning

While Dasheng saves compute via 1D pixel MAE, **EAT** (Efficient Audio Transformer, `arXiv:2401.03497`) achieves both top AudioSet-2M accuracy and **`> 5×` faster training** than Audio-MAE along the latent self-distillation path by combining **inverse block masking, the UFO dual objective, and `Clone Factor M = 16` teacher reuse**.

**Input Tensor and `80%` Inverse Block Masking**. EAT slices `128`-bin Mel spectrograms into `16 × 16` 2D patches for a 12-layer ViT student. Even at `75%` uniform random masking, scattered visible patches form a net across the spectrogram that lets the student interpolate pixels. EAT flips the procedure via **Inverse Block Masking**: it selects compact clusters totaling only **`20%`** visible patches and blacks out large contiguous **`80%`** blocks. Feeding only `20%` visible patches shrinks student self-attention to $0.2^2 = \mathbf{4\%}$ of full cost while closing the local-interpolation loophole completely.

**Target Generation and Collapse Prevention (Online EMA Teacher + UFO Dual Loss)**. EAT maintains an identical-architecture **gradient-free teacher** whose weights $\boldsymbol{\theta}_{\mathrm{tea}}$ trail student weights $\boldsymbol{\theta}_{\mathrm{stu}}$ via high-momentum exponential moving average (EMA). The teacher runs on `100%` unmasked patches, applies instance normalization to each of its top $K_L$ layers, and averages them to form frame targets $\bar{\mathbf{h}}_t^{\mathrm{tea}}$ and an utterance-level mean target $\bar{\mathbf{g}}^{\mathrm{tea}}$.

On the student side, a prepended `<CLS>` token passes through the encoder alongside visible patches. A tiny 2D convolutional decoder predicts masked patch latents $\hat{\mathbf{h}}_t^{\mathrm{stu}}$, while the `<CLS>` output projects to utterance prediction $\hat{\mathbf{g}}^{\mathrm{stu}}$, forming the **UFO (Utterance-Frame Objective)** dual MSE loss:

$$
\begin{aligned}
\boldsymbol{\theta}_{\mathrm{tea}} &\leftarrow \eta\,\boldsymbol{\theta}_{\mathrm{tea}} + (1 - \eta)\,\boldsymbol{\theta}_{\mathrm{stu}}, \qquad \eta \in [0.999,\; 0.9999], \\
\mathcal{L}_{\mathrm{EAT}} &= \frac{1}{|\mathcal{M}|}\sum_{t \in \mathcal{M}} \left\|\hat{\mathbf{h}}_t^{\mathrm{stu}} - \operatorname{sg}\!\bigl(\bar{\mathbf{h}}_t^{\mathrm{tea}}\bigr)\right\|_2^2 + \lambda_{\mathrm{utt}}\left\|\hat{\mathbf{g}}^{\mathrm{stu}} - \operatorname{sg}\!\bigl(\bar{\mathbf{g}}^{\mathrm{tea}}\bigr)\right\|_2^2
\end{aligned} \tag{5-8}
$$

> **Symbol Glossary**: Here, $\eta$ is the EMA decay ramping from `0.999` toward `0.9999`, $\bar{\mathbf{h}}_t^{\mathrm{tea}} \in \mathbb{R}^{d_a}$ is the teacher's normalized multi-layer average target, $\bar{\mathbf{g}}^{\mathrm{tea}} = \frac{1}{N_p}\sum_{t=1}^{N_p}\bar{\mathbf{h}}_t^{\mathrm{tea}}$ is its global utterance target, $\hat{\mathbf{h}}_t^{\mathrm{stu}}$ and $\hat{\mathbf{g}}^{\mathrm{stu}}$ are the student's patch and `<CLS>` predictions, and $\lambda_{\mathrm{utt}}$ (`1.0`) weights the utterance loss.

Adding the utterance term $\lambda_{\mathrm{utt}}\|\hat{\mathbf{g}}^{\mathrm{stu}} - \bar{\mathbf{g}}^{\mathrm{tea}}\|_2^2$ is decisive for audio tagging. Patch loss alone leaves `<CLS>` weakly clustered for global event classification (AudioSet / ESC-50); forcing the student to infer the full 10-second semantic centroid from only `20%` visible patches sharpens clip-level discrimination dramatically.

**Closed-Form Compute Accounting for `Clone Factor M = 16` (`> 5×` Speedup)**. In standard EMA distillation, the teacher must process `100%` of patches—over `5×` heavier than a `20%`-visible student—making the teacher the main training bottleneck. EAT breaks this bottleneck with **Multi-Mask Cloning**: the teacher runs **once** on a batch to compute targets, while the student clones that batch **`M = 16`** times in memory under `16` distinct `80%` inverse block masks and updates across all `16` views at once.

Check the arithmetic cleanly. Let one `100%` forward pass cost `1.0` unit. Seeing only `20%` visible patches shrinks student attention to `4%` and FFNs to `20%`; including the tiny 2D conv decoder, one student forward costs `~0.08` units, or `~0.25` units including backpropagation (`~3×`). A conventional full-sequence EMA baseline costs `3.0` (student) + `1.0` (teacher) = **`4.0`** units per view (a teacher-free full-sequence model still costs `3.0`). Uncloned EAT ($M = 1$) costs `1.0 + 0.25 = 1.25` units, with the teacher eating **`80%`** of compute. With `M = 16` cloning, amortized teacher cost drops to $1.0 / 16 = \mathbf{0.0625}$, cutting total cost per view to **`0.3125`** units—`4.0×` faster than `M = 1`, `9.6×–12.8×` lighter theoretically than full-sequence baselines, and **`> 5×`** faster end to end after I/O and distributed sync.

**Gradient Flow and Engineering Failure Boundary**. Gradients update only the student ViT, `<CLS>` token, and lightweight conv decoder; the teacher follows strictly via gradient-free EMA, stabilized by lagging momentum and per-layer normalization. Sensitive EMA schedules remain a watchpoint (momentum `< 0.99` risks early collapse, overly high momentum stalls learning), and like BEATs, its 2D patching suits offline clip analysis better than causal low-latency streaming.

![Figure 13: Native backbone frame rates vs. final LLM interface rates across major speech and general audio encoders](../figures_en/fig13_ch02_audio_encoder_rates.png)

*Figure 13 places `50 Hz` waveform SSL, `25 Hz` patch-based audio encoders, and `12.5 / 6.25 Hz` compressed interfaces side by side to guide cross-modal adapter planning.*

---

<a name="sec-5-5"></a>

## 5.5 Layer-Wise Evolution Law, 1,400-Language Adaptation, Frontier Coordinates, and 12-Field Comparison Cards

After downloading a pretrained SSL checkpoint, one mistake trips up newcomers more often than any other: grabbing `hidden_states[-1]` blindly for downstream probes or LLM projectors, only to score far below published baselines. This section unpacks the universal **layer-wise evolution law**, reviews multilingual and weakly supervised adapters, maps emerging frontier directions, and distills all eight families into two 6-column comparison cards.

<a name="sec-5-5-1"></a>

### 5.5.1 The SSL Layer-Wise Evolution Law: Why You Should Never Extract Only the Top Layer

Layer-by-layer probing across **SUPERB** (`arXiv:2105.01051`) and **Pasad et al.** (`arXiv:2107.04734`) measured local acoustics, speaker timbre, phoneme identity, and lexical semantics across wav2vec 2.0, HuBERT, and WavLM, uncovering a consistent **autoencoder information bottleneck**:

- **Shallow layers (Layers 1–4 of a 12-layer model)**: Sitting right above the waveform CNN or Mel stem, these layers retain fine acoustic texture, pitch $f_0$, and vocal-tract timbre, making them dominant for **speaker verification (ASV) and speech enhancement**.
- **Middle-upper layers (Layers 7–10 of 12-layer models; Layers 15–21 of 24-layer models)**: After several layers of global attention scrub away speaker identity and background noise, **phoneme purity and lexical semantics hit an inverted-U peak**. **ASR, spoken language understanding, and codec semantic distillation** (such as Mimi distilling from intermediate WavLM layers) belong here.
- **Final layers (Layers 11–12 or 23–24)**: Phoneme purity drops sharply right at the top because the pretraining head sits directly above. Whether predicting local quantized frames, MFCC-seeded clusters, or raw Mel patches, the final layers must translate abstract semantics back toward surface acoustics, producing an **inverted-U phonetic drop and a U-shaped local acoustic rebound**.

![Figure 11: Layer-wise inverted-U phoneme purity, U-shaped speaker purity, and cluster count K saturation on a synthetic 12-phoneme encoder](../figures_en/fig11_ch02_kmeans_purity_layers.png)

*Figure 11 (controlled simulation) illustrates inverted-U phoneme purity (`32.4%` at Layer 1 → `89.2%` peak at Layer 8 → `40.6%` drop at Layer 12) mirroring U-shaped speaker purity on the left, alongside cluster-count $K$ saturation on the right.*

Rather than hand-picking one rigid layer per task, follow the standard SUPERB recipe: assign one learnable scalar $\lambda_l$ to each of the $L$ layers, apply `LayerNorm` to every layer first so raw variance differences cannot hijack the blend, and combine them with Softmax weights:

$$
\tilde{\mathbf{h}}_t = \sum_{l=1}^{L} w_l\,\operatorname{LayerNorm}\!\bigl(\mathbf{h}_t^{(l)}\bigr), \qquad
w_l = \frac{\exp(\lambda_l)}{\sum_{j=1}^{L}\exp(\lambda_j)} \tag{5-9}
$$

> **Symbol Glossary**: Here, $\mathbf{h}_t^{(l)} \in \mathbb{R}^{d_a}$ is layer-$l$ hidden state at step $t$, $\lambda_l \in \mathbb{R}$ is its learnable logit (initialized to `0` for uniform averaging at step 0), and $w_l \in (0, 1)$ satisfies $\sum_{l=1}^L w_l = 1$. Inspecting trained $w_l$ values acts like an acoustic stethoscope revealing exactly which layers your task relies on.

<a name="sec-5-5-2"></a>

### 5.5.2 Massive Multilingual Adaptation and Weakly Supervised Bridging: MMS and Whisper-AT

Two lightweight adapter architectures show how to scale pretrained backbones cleanly across thousands of languages or across domain boundaries.

**MMS (Massively Multilingual Speech, `arXiv:2305.13516`)** assembled unlabeled speech spanning **1,400+ languages** to pretrain a unified 1B-parameter wav2vec 2.0 backbone. Instead of storing 1,400 separate 1B fine-tuned checkpoints—which would invite catastrophic forgetting and huge storage costs—MMS freezes the shared trunk and attaches only **`~2.5M`-parameter bottleneck adapters** plus per-language output heads. At deployment, one shared trunk stays resident in memory while lightweight multi-MiB adapters hot-swap on the fly after language identification.

**Whisper-AT** (`arXiv:2307.03183`) bridges weakly supervised ASR encoders and general audio tagging through the exact same layer-wise insight. Probing the top layer of **Whisper** (`arXiv:2212.04356`) for sirens, dog barks, or thunder fails miserably because transcription supervision filters non-speech backgrounds out of deep layers. Probing shallow and middle layers, however, reveals rich environmental cues still intact. Freezing Whisper completely and attaching a lightweight time-and-layer attention head (TL-TR) adds under **`1%`** extra compute while outputting both robust speech transcripts and strong audio-event tags in one forward pass—confirming again that **top layers serve the pretraining objective while lower-middle layers preserve general acoustics**.

<a name="sec-5-5-3"></a>

### 5.5.3 Frontier Coordinates: Latent-Space WavJEPA and Syllable-Rate Sylber

Looking forward, auditory SSL is advancing along two complementary trajectories. First, **Joint Embedding Predictive Architectures (JEPA)**—exemplified by **WavJEPA** (`arXiv:2509.23238`) and **Audio-JEPA** (`arXiv:2507.02915`)—skip waveform or spectrogram pixel reconstruction altogether, predicting masked EMA target latents directly in abstract representation space. Concentrating compute on semantically invariant structure improves noise robustness on raw-waveform general audio models.

Second, **syllable-rate ultra-low-frequency representations** challenge fixed `50 Hz` and `25 Hz` clocks. Human speech delivers roughly `4–5` syllables per second, leaving over `80%` of fixed-rate frames redundant. **Sylber** (`arXiv:2410.07168`) and **Sylber 2.0** (`arXiv:2601.22306`) discover stable syllable-aligned segments from self-supervised features to emit roughly **`4–5 Hz` representations**, bringing audio sequence lengths nearly 1:1 with text subwords. Meanwhile, music-specialized SSL models leveraging harmony and constant-Q (CQT) symmetry—such as **MERT** and **MuQ**—are developed in dedicated music understanding chapters later in this series.

<a name="sec-5-5-4"></a>

### 5.5.4 12-Field Core Comparison Cards Across All Eight SSL Families

To present all twelve technical fields clearly without cramped horizontal overflow, the reference matrix splits cleanly into **Table 5-1 (Architecture, Input, and Masking — Fields 1–6)** and **Table 5-2 (Proctor Paradigm, Gradient Flow, and Failure Boundaries — Fields 7–12)**.

**Table 5-1: Architecture, Input, and Masking Comparison Card Across Eight SSL Families (Fields 1–6)**

| Model Family (Ref) | Input Domain and Features | Entry Subsampling and Rate | Backbone and Typical Scale | Masking Policy and Ratio | Typical Pretraining Scale |
|---|---|---|---|---|---|
| **wav2vec 2.0** (`2006.11477`) | `16 kHz` raw waveform | 7-layer CNN `320×` → `50 Hz` | 12L/24L Transformer (`95M / 317M`) | Random start `p=0.065, M=10` (`~49%`) | LibriSpeech `960 h` / Libri-Light `60k h` |
| **HuBERT** (`2106.07447`) | `16 kHz` waveform (R1 uses 39d MFCC) | 7-layer CNN `320×` → `50 Hz` | 12L/24L/48L Transformer (`95M / 317M / 1B`) | Random start `p=0.08, M=10` (`~50%`) | LibriSpeech `960 h` / Libri-Light `60k h` |
| **WavLM** (`2110.13900`) | `16 kHz` mixed waveform (`<50%` overlap) | 7-layer CNN `320×` → `50 Hz` | 12L/24L GRPB Transformer (`95M / 317M`) | Same as HuBERT `p=0.08, M=10` (`~50%`) | `94k h` (Libri-Light + GigaSpeech + VoxPopuli) |
| **BEST-RQ** (`2202.01855`) | `80`-bin `100 Hz` normalized Mel | 4-frame stack / 2-layer conv → `25 Hz` | Conformer (`0.6B` to multi-B; NEST uses FastConformer) | `400 ms` blocks with small Gaussian noise (`40%–60%`) | Multi-million-hour multilingual speech (USM / NEST) |
| **w2v-BERT 2.0** (`2308.11596`) | `80`-bin `100 Hz` Mel | Strided conv → `50 Hz` | 24-layer Conformer (`~600M`, 12 + 12) | Temporal block masking (`~50%`) | **`4.5M h` / `143` languages** unlabeled speech |
| **BEATs** (`2212.09058`) | `128`-bin `100 Hz` Mel | `16×16` 2D patches (`~496` per 10 s) | 12-layer bidirectional ViT (`~90M`) | Random high 2D patch masking (**`75%`**) | AudioSet-2M (`~5,800 h` general audio) |
| **Dasheng 1.2B** (`2406.06992`) | `64`-bin `100 Hz` Mel | **`64×4` full-freq 1D patch** → **`25 Hz`** | ViT-style 1D encoder (`86M / 0.6B / 1.2B`) | MAE `75%` mask; **encoder sees `25%` only** | `272k h` general audio (speech + music + scenes) |
| **EAT** (`2401.03497`) | `128`-bin `100 Hz` Mel | `16×16` 2D patches | 12-layer ViT student + EMA teacher (`~88M`) | **`80%` inverse block mask** + `Clone M=16` | AudioSet-2M (`~5,800 h` general audio) |

**Table 5-2: Proctor Paradigm, Gradient Flow, and Downstream Fit Card Across Eight SSL Families (Fields 7–12)**

| Model Family | Proctor Paradigm | Core Anti-Collapse Mechanism | Loss and Backward Gradient Flow | Best Layers and Strengths | Key Engineering Failure Boundary |
|---|---|---|---|---|---|
| **wav2vec 2.0** | Online contrastive VQ | Gumbel-Softmax STE + batch diversity entropy $\mathcal{L}_d$ | InfoNCE + $\alpha_{\mathrm{div}}\mathcal{L}_d$; STE updates codebooks | Mid-upper (7–10 / 15–21); low-resource ASR | Same-utterance false negatives; noisy crosstalk sensitivity |
| **HuBERT** | Offline iterative K-means | 3-round frozen offline K-means + $\alpha=1$ mask-only loss | 256d cosine CE ($T_{\mathrm{hub}}=0.1$); zero target grad | Strong mid-upper phonemes; shallow speaker cues | Multi-round offline re-clustering I/O beyond `100k h` |
| **WavLM** | Offline clusters + mixing | Frozen clean primary labels + GRPB gated bias | Mixed audio predicts clean targets; $\alpha=1$ mask grad | Full-stack speech (ASR, ASV, denoise, codec teacher) | 1D `16 kHz` speech prior lags on polyphonic soundscapes |
| **BEST-RQ** | Frozen random projection | Permanently frozen $\mathbf{A}$ and unit-sphere $\mathbf{C}$ (JL lemma) | Standard masked CE; zero quantizer grad/sync | Scalable multilingual ASR and low-cost pretraining | Needs input norm to avoid skew; weaker on `<100 h` corpora |
| **w2v-BERT 2.0** | Online contrastive + MLM | Front 12L contrastive + **`stop_gradient`** + back 12L MLM | Joint $\mathcal{L}_{\mathrm{con}} + \mathcal{L}_{\mathrm{div}} + \mathcal{L}_{\mathrm{mlm}}$; firewall blocks backflow | 143-language ASR, LID, and speech translation base | Heavier step memory than BEST-RQ; needs language resampling |
| **BEATs** | Iterative semantic distill | Frozen encoder reverse-distills semantic Tokenizer | Tokenizer distill MSE + encoder `75%` masked CE | AudioSet / ESC-50 tagging and Audio-LLM scene branch | 2D patching breaks 1D time alignment and streaming |
| **Dasheng 1.2B** | 1D full-freq patch MAE | `75%` high-mask objective spectral reconstruction | Normalized MSE on masked patches; drop decoder | Large-scale audio QA and **`25 Hz` 1D LLM prefix** | Coarse `40 ms` patches trail speech SSL on phoneme edges |
| **EAT** | EMA latent prediction | High-momentum EMA teacher + norm-avg + inverse mask | **UFO frame + utterance MSE**; `M=16` student cloning | Fast audio event tagging, retrieval, multi-label audio | Sensitive EMA/norm hyperparameters; non-causal 2D layout |

---

<a name="sec-5-6"></a>

## 5.6 Failure-Boundary Summary, Chapter Exercises, and Further Reading

<a name="sec-5-6-1"></a>

### 5.6.1 Chapter Failure-Boundary Summary

| Mechanism | Falsifiable Failure Boundary | Engineering Remedy / Alternative |
|---|---|---|
| **wav2vec 2.0 Same-Clip Negatives** | Long vowels or repeated syllables draw identical-phoneme distractors from the same utterance, creating conflicting gradients | Switch to offline global clusters (HuBERT / WavLM) or frozen quantization (BEST-RQ) |
| **HuBERT Unmasked Loss Leakage** | Setting $\alpha < 1$ lets unmasked frames cheat via local identity copying, degrading contextual representations | Lock $\alpha = 1$ (masked gradients only) paired with sharp cosine temperature $T_{\mathrm{hub}} = 0.1$ |
| **WavLM Overlap Threshold Breach** | Allowing interfering speech duration `>= 50%` destroys unambiguous primary-speaker anchoring | Hard-cap overlap strictly at $\rho_{\mathrm{ovl}} < 0.5$ inside the data pipeline |
| **BEST-RQ Unnormalized Mel Input** | Skipping per-bin zero-mean unit-variance normalization traps random projections in one octant (static skew) | Enforce global per-bin normalization and add parallel random codebooks if needed |
| **w2v-BERT Missing Firewall** | Removing `stop_gradient` between front-12 IDs and back-12 MLM lets gradients collapse the quantizer | Keep hard `stop_gradient` on online discrete IDs so contrastive diversity stays isolated |
| **Dasheng Under-Masking** | Dropping MAE mask ratio below `50%` allows local decoder interpolation, hollowing out encoder semantics | Keep `75%` masking and compute normalized MSE strictly over masked patches |
| **Blind Top-Layer Extraction** | Feeding only `hidden_states[-1]` to ASR, speaker, or tagging heads loses core features to pretraining-head folding | Use `LayerNorm` + Softmax learnable layer fusion (Eq. `5-9`) or validate layer sweeps |

> **Handoff to Chapter 6**: We have now opened every black box inside the eight self-supervised speech and general-audio families, forging noise-robust `50 Hz` and `25 Hz` auditory representations straight from unlabeled sound. Yet in live captions, voice assistants, and simultaneous translation, continuous vectors alone are not enough: how do we decode `50 Hz` frames into exact, low-latency, monotonic text without hallucinating on long silences or blowing up GPU memory under large vocabularies? Next, [Chapter 6 · Streaming ASR Core Algorithms and Decoding Engines](06_streaming-asr-core-algorithms.md) builds the five workhorse decoding engines from scratch—CTC collapse and prefix beam search, ILME prior subtraction, Pruned RNN-T and TDT frame skipping, and Whisper's 30-second anti-loop seek state machine.

<a name="sec-5-6-2"></a>

### 5.6.2 Hands-On Exercises (E05-01 to E05-06)

1. <a id="q-e05-01"></a>**`[E05-01 · ★ Basic Calculation]` Gumbel-Softmax Diversity Loss and Dead-Code Gradients**: For $G = 1, V = 8$, compute batch entropy $H(\bar{p})$ and diversity loss $\mathcal{L}_d$ (Eq. `5-1`) under uniform balance (`1/8` each), half-dead usage (`1/4` on four codes, `0` on four), and single-code collapse (`[1, 0, ..., 0]`). Differentiate $\partial \mathcal{L}_d / \partial \bar{p}_v$ to show why dormant codes receive a strong upward recovery gradient.
2. <a id="q-e05-02"></a>**`[E05-02 · ★ Basic Calculation]` HuBERT Low-Temperature Cosine Head and $\alpha = 1$ Ablation**: Given $K = 500$ offline clusters with true-class cosine similarity `+0.8` and `0.0` for all `499` wrong classes, compute true-class Softmax probability and cross-entropy loss at $T_{\mathrm{hub}} = 1.0$ vs. $T_{\mathrm{hub}} = 0.1$. Trace gradient paths to explain why setting $\alpha = 0.5$ weakens long-range contextual modeling.
3. <a id="q-e05-03"></a>**`[E05-03 · ★★ Intermediate Derivation]` WavLM Mixing SNR Scaling and GRPB Gate Limits**: An `8 s` primary utterance ($\mathrm{RMS} = 0.20$) is mixed with an interfering clip ($\mathrm{RMS} = 0.10$) at a target `3 dB` SNR. Compute the maximum legal interferer duration and amplitude scale $\gamma_{\mathrm{mix}}$. Then evaluate Eq. `(5-3)` with $d_{i-j} = -1.5, \omega_{\mathrm{grpb}} = -0.4$ when `(update, reset)` gates are `(1, 1)`, `(0, 0)`, and `(0, 1)`.
4. <a id="q-e05-04"></a>**`[E05-04 · ★★ Intermediate Verification]` BEST-RQ Unit-Sphere Geometry and Unnormalized Skew**: Write a `< 40`-line pure-NumPy script creating a frozen projection $\mathbf{A} \in \mathbb{R}^{16 \times 320}$ and codebook $\mathbf{C} \in \mathbb{R}^{1024 \times 16}$. Compare active code coverage and distribution entropy across 10,000 frames for standard normal inputs vs. unnormalized inputs shifted to mean `+5.0`, std `0.2`.
5. <a id="q-e05-05"></a>**`[E05-05 · ★★ Intermediate Accounting]` Dasheng 1.2B 1D Patches vs. EAT `M=16` Cloning Compute**: For a `30 s` general-audio clip, compute total patch counts for BEATs (`16×16` 2D) vs. Dasheng (`64×4` 1D). Then compute Dasheng's attention-pair speedup at `25%` visible input, and compute teacher share of per-view cost in EAT (`80%` inverse block mask) across `Clone Factor` $M \in \{1, 4, 16\}$.
6. <a id="q-e05-06"></a>**`[E05-06 · ★★★ System Design]` Multi-Domain Edge Front-End and Layer-Fusion Architecture**: You are designing an edge AI device that must handle far-field multi-speaker Mandarin transcription, speaker enrollment verification, and ambient safety alerts (fire alarms, breaking glass) while fitting at most two frozen auditory encoders in VRAM. Using Tables 5-1, 5-2, and §5.5.1, specify your encoder pair, per-task layer extraction or Eq. `(5-9)` fusion setup, and one falsifiable acceptance test per task.

## Further Reading and Core References

1. **Contrastive Quantization and Offline Speech Clustering**: Jang, E. et al. (2017), *Gumbel-Softmax* ([arXiv:1611.01144](https://arxiv.org/abs/1611.01144)); Baevski, A. et al. (2020), *wav2vec 2.0* ([arXiv:2006.11477](https://arxiv.org/abs/2006.11477)); Hsu, W.-N. et al. (2021), *HuBERT* ([arXiv:2106.07447](https://arxiv.org/abs/2106.07447)); Chen, S. et al. (2022), *WavLM* ([arXiv:2110.13900](https://arxiv.org/abs/2110.13900)).
2. **Re-Clustering-Free Scaling and Multilingual Extensions**: Chiu, C.-C. et al. (2022), *BEST-RQ* ([arXiv:2202.01855](https://arxiv.org/abs/2202.01855)); Barrault, L. et al. (2023), *SeamlessM4T / w2v-BERT 2.0* ([arXiv:2308.11596](https://arxiv.org/abs/2308.11596), [arXiv:2312.05187](https://arxiv.org/abs/2312.05187)); Huang, H. et al. (2024), *NVIDIA NEST* ([arXiv:2408.13106](https://arxiv.org/abs/2408.13106)); Pratap, V. et al. (2023), *MMS* ([arXiv:2305.13516](https://arxiv.org/abs/2305.13516)).
3. **General Soundscape and Full-Frequency Audio SSL**: Huang, P.-Y. et al. (2022), *Audio-MAE* ([arXiv:2207.06405](https://arxiv.org/abs/2207.06405)); Chen, S. et al. (2023), *BEATs* ([arXiv:2212.09058](https://arxiv.org/abs/2212.09058)); Chen, W. et al. (2024), *EAT* ([arXiv:2401.03497](https://arxiv.org/abs/2401.03497)); Dinkel, H. et al. (2024), *Dasheng* ([arXiv:2406.06992](https://arxiv.org/abs/2406.06992)); *OpenBEATs* ([arXiv:2507.14129](https://arxiv.org/abs/2507.14129)); *MiDashengLM* ([arXiv:2508.03983](https://arxiv.org/abs/2508.03983)).
4. **Layer Probing, Weakly Supervised Bridging, and Frontier Coordinates**: Yang, S.-W. et al. (2021), *SUPERB* ([arXiv:2105.01051](https://arxiv.org/abs/2105.01051)); Pasad, A. et al. (2021/2022), *Layer-wise Analysis of SSL Speech Models* ([arXiv:2107.04734](https://arxiv.org/abs/2107.04734), [arXiv:2211.03929](https://arxiv.org/abs/2211.03929)); Gong, Y. et al. (2023), *Whisper-AT* ([arXiv:2307.03183](https://arxiv.org/abs/2307.03183)); Radford, A. et al. (2022), *Whisper* ([arXiv:2212.04356](https://arxiv.org/abs/2212.04356)); *Sylber / Sylber 2.0* ([arXiv:2410.07168](https://arxiv.org/abs/2410.07168), [arXiv:2601.22306](https://arxiv.org/abs/2601.22306)); *Audio-JEPA* ([arXiv:2507.02915](https://arxiv.org/abs/2507.02915)); *WavJEPA* ([arXiv:2509.23238](https://arxiv.org/abs/2509.23238)); *MERT* ([arXiv:2306.00107](https://arxiv.org/abs/2306.00107)); *MuQ* ([arXiv:2501.01108](https://arxiv.org/abs/2501.01108)).
