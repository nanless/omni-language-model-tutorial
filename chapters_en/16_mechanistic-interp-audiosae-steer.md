# Chapter 16 · Mechanistic Interpretability for Audio LLMs: AudioSAE and SARSteer Orthogonal Safety Steering

🌐 [简体中文](../chapters/16_mechanistic-interp-audiosae-steer.md) ｜ **English**

> **Vol.2 Capstone and Book-Wide SSOT**: This chapter closes *Vol.2 · General Audio Understanding, Paralinguistics, Omni-Modal Backbones, Acoustic Reasoning, and Interpretability*. It serves as the single authoritative reference for the **four `AudioSAE` sparse autoencoder variants**, **residual-preserving subtraction for de-hallucination**, and **`SARSteer` SVD orthogonal safety steering (`G23`, $\mathbf{Q}_{\mathrm{safe}}, \mathbf{P}_\perp$)** plus forward-hook surgery. Vol.5 safety chapters cross-reference these equations directly without repeating derivations.
>
> - **Dual-Track Reading Path (`Skip-to-Delta`)**: Researchers already familiar with text-LLM mechanistic interpretability (linear probes, Logit Lens, and vanilla sparse autoencoders) can skip the ridge-regression recap in §16.1.2 and focus on §16.1.1 (encoder U-shaped recurrence and three-stage Thinker emergence), §16.3 (four `AudioSAE` variants and shrinkage removal), and §16.4 (residual-preserving subtraction and `SARSteer` SVD orthogonal projection). Systems engineers battling non-speech hallucinations or benign voice over-refusals should focus on §16.4 and §16.5 (production four-step zero-retrain forward-hook SOP and bidirectional regression gating).
> - **Estimated Reading Budget**: High-level scan `18 min` | Full section-by-section reading and derivations `50 min` | Running kernel `G23`, micro-toy `toy17`, and recipe `r07` dry-run `25 min`.
> - **Companion Assets and Live Practice**: The zero-GPU NumPy kernel is [`codes/kernels/g23_audiosae_sarsteer_svd.py`](../codes/kernels/g23_audiosae_sarsteer_svd.py), the 10-second audible defense micro-toy is [`codes/toys/toy17_audiosae_sarsteer_defense.py`](../codes/toys/toy17_audiosae_sarsteer_defense.py) (`omni_lab.py toy 17`), the single-A800 training and hook recipe is [`codes/recipes/r07_sarsteer_audiosae_guard_a800.py`](../codes/recipes/r07_sarsteer_audiosae_guard_a800.py), and the interactive labs are [Sim-17 Audio Steering and Bias Contrast](../assets/readme/lab/sim17_audio_reasoning_sarcasm.html?lang=en) and [Sim-13 Audio Safety and Privacy Micro-Simulator](../assets/readme/lab/sim13_watermark_privacy.html?lang=en).

Once a voice model enters production, engineering teams routinely collide with two opposing failure modes. The first is **non-speech hallucination**: fed three seconds of steady air-conditioner hum, keyboard taps, or mild room noise, the audio LLM invents phantom phrases ("Thank you for watching") or nonexistent alarms ("siren blaring"). The second is **benign over-refusal**: when a caller speaks sensitive trigger words during an emergency medical call, security triage, or news discussion, a safety-aligned model fires a blanket refusal template—yet still lets acoustically disguised jailbreaks slip past. Collecting tens of thousands of hours of fresh audio and burning hundreds of GPU-hours on full retraining for every localized flaw is both expensive and brittle, often trading hallucination fixes for clean-speech WER regressions.

Mechanistic interpretability offers a far sharper surgical path. Treat the multi-billion-parameter network as an inspectable signal-processing circuit: localize where information lives, separate correlation from causation, unpack polysemantic neurons into monosemantic dictionary switches, and attach lightweight forward hooks for zero-retrain microsurgery without mutating base weights. Mounting a single zero-retrain `AudioSAE` residual-preserving subtraction hook at a causal hub layer can cut non-speech hallucinations by roughly **`70%`** while leaving clean speech WER intact. Mounting a `SARSteer` orthogonal projection vector blocks jailbreaks while holding benign-subspace projection drift strictly at zero.

> **Minimal Operational Metrics Box (Full Safety Attack/Defense Protocols in Vol.5)**
>
> - **Representation Readability and Selectivity**: Random-control selectivity $S_{\mathrm{sel}}(l) = \mathrm{Acc}_{\mathrm{task}}(l) - \mathrm{Acc}_{\mathrm{ctrl}}(l) \uparrow$ strips out probe memorization; only strong positive $S_{\mathrm{sel}}(l)$ confirms that layer $l$ genuinely encodes the target acoustic property.
> - **Causal Necessity and Marginal Write**: Normalized indirect effect $\mathrm{IE}_{\mathrm{norm}}(l) \in [0, 1] \uparrow$ and marginal layer contribution $\Delta\mathrm{IE}(l) = \mathrm{IE}(l) - \mathrm{IE}(l-1)$ identify true causal hubs; never pick surgery layers by probe accuracy alone.
> - **Bidirectional Lossless Regression Gate**: Every forward hook must pass both **negative suppression** (non-speech hallucination drop or jailbreak defense gain) and **positive fidelity** (clean speech $\Delta\mathrm{WER} \approx 0$, zero rise in benign emergency refusals).

### Core Chapter Symbols

| Symbol | Meaning and Engineering Intuition | First Seen |
|---|---|---|
| $\tilde{\mathbf{H}}^{(l)},\ \mathbf{W}^{*(l)},\ S_{\mathrm{sel}}(l)$ | Centered layer-$l$ activation matrix, ridge-probe closed-form solution, and control selectivity | §16.1.2 |
| $\mathbf{W}_U,\ \mathbf{p}^{(l)},\ d_{\mathrm{KL}}^{(l)}$ | Unembedding matrix, intermediate Logit Lens distribution, and KL distance to final layer | §16.2.1 |
| $m,\ \mathrm{IE}(l),\ \Delta\mathrm{IE}(l)$ | Target-vs.-foil logit margin, layer-$l$ indirect causal effect, and marginal causal write | §16.2.3 |
| $\mathbf{W}_{\mathrm{enc}},\ \mathbf{W}_{\mathrm{dec}},\ \lambda_1,\ \theta_{\mathrm{jmp},j}$ | AudioSAE encoder/decoder dictionaries, $L_1$ penalty weight, and JumpReLU per-feature threshold | §16.3.2 |
| $\tilde{\mathbf{x}},\ \gamma,\ z_{j^*}$ | Intervened activation under residual preservation, shrinkage gain $\gamma$, and monosemantic activation | §16.4.1 |
| $\mathbf{Q}_{\mathrm{safe}},\ \mathbf{P}_\perp,\ \mathbf{v}_\perp,\ \eta$ | Benign-subspace orthonormal basis, orthogonal-complement projector, steering vector, and step size | §16.4.2 |

---

<a name="sec-16-1"></a>

## 16.1 Encoder U-Shaped Recurrence, Thinker Three-Stage Emergence, and Selective Probes

Before operating on an audio LLM, engineers need an anatomical map showing where acoustic and semantic cues emerge, transform, or vanish across the encoder and language trunk. Operating at the wrong depth—suppressing text-prior hallucinations in early layers before audio-text alignment finishes, or repairing prosody in final layers already collapsed onto vocabulary logits—wastes compute and risks damaging core speech recognition.

<a name="sec-16-1-1"></a>

### 16.1.1 Acoustic Encoder U-Shaped Recurrence and Three-Stage Thinker Hierarchy

Layer-wise canonical correlation analysis (CCA) and probing across self-supervised and weakly supervised speech encoders—Wav2Vec 2.0, HuBERT, WavLM, and Whisper (Pasad et al., 2021, `arXiv:2107.04734`; LoRA-Whisper emotion interpretability, Ma et al., 2025, `arXiv:2509.08454`)—uncover a remarkably consistent **depth hierarchy**:

1. **Shallow layers (roughly first `1/4`) — Physical acoustics and speaker detail**: Closest to the mel or waveform front end, early blocks preserve fundamental frequency $f_0$, formant tracks, vocal-tract length, room reverberation, and microphone coloration. Speaker identity and raw sound events peak in linear separability here, while lexical semantics remain weak.
2. **Middle layers (roughly middle `1/2`) — Phonetic abstraction and speaker-normalization valley**: Cross-frame self-attention actively strips away individual timbre and channel variation, pulling the same phoneme from different speakers into tight clusters. Phonetic and word-level semantics peak in mid-to-upper blocks while speaker separability dips sharply.
3. **Deep layers (roughly final `1/4`) — Task specialization and paralinguistic U-shaped recurrence**: Approaching masked-reconstruction objectives or downstream acoustic heads, the encoder restores fine acoustic details or high-level emotion, tone, and pause cues. Speaker and paralinguistic separability therefore **rebound in deep layers**, tracing a distinctive **U-shaped recurrence curve**.

This depth profile explains why cross-layer feature aggregation matters in omni-modal adapters. Reading only the top layer of an ASR-trained encoder discards substantial background soundscape and paralinguistic detail, whereas weighted shallow-mid-deep fusion preserves both physical acoustics and lexical meaning.

To help readers visualize speaker U-shaped recurrence opposing single-peak phonetic separability across a 12-layer encoder, Figure 16-1(a) and our zero-GPU classroom walk-through use an illustrative teaching curve: `L1: 85% → L7: 23% → L12: 64%`. To be completely explicit: **the sequence `85% → 23% → 64%` is a zero-GPU synthetic pedagogical illustration showing the high-shallow, low-middle, rebounding-deep U-shape**; empirical layer-wise CCA numbers on real pretrained encoders vary by corpus and should be read directly from Pasad et al. (`arXiv:2107.04734`) and LoRA-Whisper (`arXiv:2509.08454`).

![Figure 16-1 (Fig. 39): Pedagogical 12-layer audio encoder U-shaped probing curve and AudioSAE residual-preserving de-hallucination trade-off](../figures_en/fig39_ch07_mech_interp_probing_sae.png)

*Figure 16-1 (Fig. 39) left panel (a) illustrates the zero-GPU synthetic teaching U-curve for speaker separability across 12 encoder layers (`L1: 85% → L7: 23% → L12: 64%`; see Pasad et al. for empirical CCA plots). Right panel (b) previews §16.4's `AudioSAE` residual-preserving subtraction sweet spot at $\gamma \in [1.15, 1.25]$ and the collapse cliff past $\gamma > 1.8$.*

This hierarchy carries direct architectural consequences. Feeding only the final layer of Whisper or an SSL encoder into an adapter works passably for plain transcription, yet mid-layer speaker normalization has already scrubbed away cues needed for emotion recognition, faint scene localization, and multi-talker separation. Adding learnable gated layer pooling across shallow, middle, and deep states—or keeping a high-frequency paralinguistic bypass—translates the encoder U-curve directly into adapter design.

Once audio tokens enter a `28–48`-layer omni-modal **Thinker backbone**, processing divides into **three functional bands**:

| Thinker Depth Band (32-Layer Example) | Core Processing Role | Observable Signatures | Dominant Failures and Surgery Value |
|---|---|---|---|
| **First `1/4` (L1–L8)** | **Cross-modal coordinate alignment** | Continuous audio tokens map into the shared text embedding subspace | Audio-text norm mismatch and initial-frame Audio-Sink formation |
| **Middle `1/2` (L9–L24)** | **Entity binding and multi-hop retrieval** | Sound events fire backbone MLP world knowledge; prosody modulates pragmatic polarity | **`SAKURA` breaks, non-speech hallucination onset, and primary causal hubs** (prime AudioSAE / SARSteer zone) |
| **Final `1/4` (L25–L32)** | **Vocabulary convergence and formatting** | Residual stream collapses onto output tokens and `<think>` / JSON syntax | **Text-prior hijacking zone** (middle layers hear right; late layers overwrite with common words) |

<a name="sec-16-1-2"></a>

### 16.1.2 Ridge Linear Probes and Random-Control Selectivity

To test whether layer-$l$ activations $\mathbf{H}^{(l)} \in \mathbb{R}^{N \times d}$ encode an acoustic attribute (such as "siren present" or "speaker emotion polarity"), a naive check trains an MLP classifier on that layer and reports test accuracy. That approach invites **probe overfitting**: when hidden dimension $d$ reaches `2,048` or `4,096`, a high-capacity nonlinear MLP can memorize random feature combinations even when the layer never abstracted the target concept, mistaking *probe memorization* for *model representation*.

Rigorous probing enforces two safeguards. First, restrict capacity to a **centered ridge linear probe**, whose $L_2$ regularization curbs high-dimensional overfitting and yields a unique closed-form solution with zero optimization variance:

$$
\mathbf{W}^{*(l)} = \Bigl(\tilde{\mathbf{H}}^{(l)\top}\tilde{\mathbf{H}}^{(l)} + \lambda\,\mathbf{I}_d\Bigr)^{-1}\tilde{\mathbf{H}}^{(l)\top}\tilde{\mathbf{Y}}, \qquad
\hat{\mathbf{Y}}_{\mathrm{test}}^{(l)} = \tilde{\mathbf{H}}_{\mathrm{test}}^{(l)}\,\mathbf{W}^{*(l)}
\tag{16-1}
$$

Here, $\tilde{\mathbf{H}}^{(l)} \in \mathbb{R}^{N \times d}$ and $\tilde{\mathbf{Y}} \in \mathbb{R}^{N \times C}$ are layer-$l$ activations and target labels centered using training-set means, $\lambda > 0$ is the ridge penalty, $\mathbf{I}_d$ is the $d \times d$ identity matrix, and $\mathbf{W}^{*(l)} \in \mathbb{R}^{d \times C}$ is the optimal linear probe weight matrix.

Second, measure **random-control selectivity**: randomly permute labels across audio entities or speakers while holding sample count, class balance, and probe hyperparameters identical, measure the memorization accuracy $\mathrm{Acc}_{\mathrm{ctrl}}(l)$, and define **net selectivity** $S_{\mathrm{sel}}(l)$ as their difference:

$$
S_{\mathrm{sel}}(l) = \mathrm{Acc}_{\mathrm{task}}(l) - \mathrm{Acc}_{\mathrm{ctrl}}(l)
\tag{16-2}
$$

Here, $\mathrm{Acc}_{\mathrm{task}}(l)$ is layer-$l$ test accuracy on the real acoustic task, $\mathrm{Acc}_{\mathrm{ctrl}}(l)$ is same-capacity accuracy on shuffled control labels, and $S_{\mathrm{sel}}(l)$ is net selectivity. **Quick mental contrast**: on 4-way emotion probing (chance `25%`), a deep MLP probe scores `86%` real accuracy yet memorizes `74%` on shuffled labels, leaving net selectivity $S_{\mathrm{sel}} = 86\% - 74\% = \mathbf{12\%}$—mostly probe memorization. A ridge linear probe scoring `78%` real and `27%` control yields $S_{\mathrm{sel}} = 78\% - 27\% = \mathbf{51\%}$, confirming genuine linearly separable emotion geometry.

Two numerical details keep ridge probing honest in practice. Always freeze training-set mean and variance statistics before transforming validation or test splits to prevent distribution leakage. Select $\lambda$ over a logarithmic grid such as $\{10^{-2}, 10^{-1}, 1, 10, 10^2\}$ on a held-out validation set, and enforce the exact same $\lambda$ and capacity on both real and control probes so $S_{\mathrm{sel}}(l)$ stays strictly unbiased.

---

<a name="sec-16-2"></a>

## 16.2 `Logit / LatentLens`, Four Cross-Modal Head Types, and Causal Activation Patching

Confirming via selective probing that "information exists at layer $l$" still leaves the decisive question unanswered: **does the model actually use that layer when generating its answer?** Omni-modal Thinkers frequently hear accurately in middle layers yet emit contradictory text at the output. Promoting correlation to causation requires three surgical tools: intermediate vocabulary projection, functional head taxonomy, and causal activation patching.

<a name="sec-16-2-1"></a>

### 16.2.1 `Logit Lens` and `LatentLens`: Catching Mid-Stream Overwrites

Every Transformer decoder layer adds residual updates inside a shared $d$-dimensional coordinate frame. **`Logit Lens`** and its multimodal continuous-state calibration **`LatentLens`** (Krojer et al., 2026, `arXiv:2602.00462`; cross-modal attention-to-semantics analysis, Sun et al., 2026, `arXiv:2611.25789`) exploit that shared basis. They project intermediate state $\mathbf{h}^{(l)}$ through final `RMSNorm` and unembedding matrix $\mathbf{W}_U \in \mathbb{R}^{V \times d}$ to read out layer-$l$ token predictions and track KL divergence to the final distribution $\mathbf{p}^{(L)}$:

$$
\mathbf{p}^{(l)} = \operatorname{Softmax}\!\Bigl(\mathbf{W}_U\,\operatorname{RMSNorm}\!\bigl(\mathbf{h}^{(l)}\bigr)\Bigr), \qquad
d_{\mathrm{KL}}^{(l)} = D_{\mathrm{KL}}\!\bigl(\mathbf{p}^{(L)} \,\|\, \mathbf{p}^{(l)}\bigr) = \sum_{v=1}^{V} p_v^{(L)} \ln\frac{p_v^{(L)}}{p_v^{(l)}}
\tag{16-3}
$$

Here, $\mathbf{W}_U$ is the vocabulary-$V$ unembedding matrix, $\mathbf{p}^{(l)}$ is layer $l$'s projected vocabulary distribution, and $d_{\mathrm{KL}}^{(l)}$ measures information distance from final output $\mathbf{p}^{(L)}$. In healthy inference, $d_{\mathrm{KL}}^{(l)}$ declines smoothly while the correct acoustic token climbs to rank 1. In non-speech hallucinations or sarcasm flips, `Logit / LatentLens` catches **mid-stream overwrites** red-handed.

Consider a `32`-layer Thinker hearing a real background siren under a prompt that subtly mentions music. Layer-wise readout reveals the exact reversal from hearing right to speaking wrong:

| Thinker Layer | Siren-Frame Attention Share | `LatentLens` Top-1 Token and Prob. | True Token `"siren"` Prob. | KL to Final $d_{\mathrm{KL}}^{(l)}$ | Diagnostic Verdict |
|---:|---:|---|---:|---:|---|
| `L8` | `28%` | `"sound"` (`0.24`) | `0.11` | `3.85` | Early acoustic-to-text alignment stage |
| `L16` | **`76%`** | **`"siren"` (`0.62`)** | **`0.62`** | `1.42` | **Acoustic-retrieval heads lock onto real siren** |
| `L20` | **`79%`** | **`"siren"` (`0.71`)** | **`0.71`** | `1.18` | Correct acoustic concept hits confidence peak |
| `L26` | `34%` | `"music"` (`0.54`) | `0.29` | `0.41` | Text-prior hijack heads overwrite residual stream |
| `L32` (Output) | `14%` | `"music"` (`0.81`) | `0.09` | `0.00` | Final hallucinated output defies mid-layer sound |

That single readout narrows debugging dramatically. Because layers `16–20` already score `"siren"` at `0.71`, the audio encoder is working fine—retraining the front end would waste compute. The real surgical target sits squarely between layers `20` and `26`. Figure 16-2 previews the complete three-stage loop from selective probing and readout, through causal patching, to `AudioSAE` monosemantic surgery:

![Figure 16-2 (Fig. 112): Three-step mechanistic interpretability loop — layer probing, causal activation patching, and AudioSAE monosemantic intervention](../figures_en/fig112_concept_audio_sae_patching.png)

*Figure 16-2 (Fig. 112) traces the progression from selective layer scanning to causal activation patching for hub localization and `AudioSAE` monosemantic feature editing, detailed mathematically next.*

<a name="sec-16-2-2"></a>

### 16.2.2 Four Functional Cross-Modal Attention Head Classes

Zooming into individual multi-head attention heads reveals that cross-modal heads inside an omni-modal Thinker specialize naturally into four distinct functional groups:

| Functional Head Class | Typical Active Band | Behavioral Signature | Engineering Use and Governance |
|---|---|---|---|
| **(1) Acoustic-Retrieval Heads** | Middle (`~30%–65%` depth) | Directs attention pointers accurately to millisecond frames matching prompt entities | Primary target for listen-focus steering; boosting output pulls wandering focus back to sound |
| **(2) Prosody-Modulation Heads** | Mid-upper (`~45%–75%` depth) | Attends to pauses, sighs, pitch drops, and stress peaks to modulate literal polarity | Critical path for sarcasm, emotion, and pragmatics; damaged first by aggressive pruning or quantization |
| **(3) Audio-Sink Heads** | All layers (strongest early) | Dumps surplus Softmax mass onto `<\|audio_bos\|>` or initial silence frames | Acts as a Softmax pressure-relief valve; never zero first-frame KV, and exclude from retrieval metrics |
| **(4) Text-Prior Hijack Heads** | Final `1/4` (`75%–95%` depth) | Largely ignores audio keys, locking onto prompt keywords and draft notes (`Yes-Bias` / TSR) | Primary driver of open hallucination and long-chain blindness; suppress via counterfactual training or hooks |

<a name="sec-16-2-3"></a>

### 16.2.3 Causal Activation Patching: Separating Correlation from Causation

Both selective probes and attention heatmaps capture **observational correlation** only. Even if layer `8` separates sirens from rain cleanly, modifying layer `8` accomplishes nothing if deeper blocks ignore that subspace or if high-attention paths carry near-zero value norms $\mathbf{V}$. The gold standard for causation is **Causal Activation Patching**, analogous to swapping one component on a live circuit board.

Build a minimal contrastive pair: a **clean audio input** $\mathbf{x}_{\mathrm{clean}}$ (containing a real siren or sarcastic prosody where the model favors target token $y^*$) and a **corrupted control** $\mathbf{x}_{\mathrm{corrupt}}$ (muting the target span or swapping neutral prosody so the model favors foil token $y^{\mathrm{foil}}$). Track the continuous **logit margin** $m = \mathrm{logit}(y^*) - \mathrm{logit}(y^{\mathrm{foil}})$ rather than discrete argmax. Run a corrupted forward pass while overwriting only layer $l$'s activation with the cached clean tensor $\mathbf{h}_{\mathrm{clean}}^{(l)}$, recording the patched margin $m_{\mathrm{patch}}^{(l)}$. From this we define **causal indirect effect** $\mathrm{IE}(l)$, **normalized indirect effect** $\mathrm{IE}_{\mathrm{norm}}(l)$, and **marginal single-layer causal write** $\Delta\mathrm{IE}(l)$:

$$
\begin{aligned}
\mathrm{IE}(l) &= m_{\mathrm{patch}}^{(l)} - m_{\mathrm{corrupt}}, \qquad
\mathrm{IE}_{\mathrm{norm}}(l) = \frac{m_{\mathrm{patch}}^{(l)} - m_{\mathrm{corrupt}}}{m_{\mathrm{clean}} - m_{\mathrm{corrupt}}}, \\
\Delta\mathrm{IE}(l) &= \mathrm{IE}(l) - \mathrm{IE}(l - 1)
\end{aligned}
\tag{16-4}
$$

Here, $m_{\mathrm{clean}}$ and $m_{\mathrm{corrupt}}$ are raw clean and corrupted logit margins, $m_{\mathrm{patch}}^{(l)}$ is the margin after patching layer $l$, $\mathrm{IE}_{\mathrm{norm}}(l) \in [0, 1]$ measures the fraction of decision gap restored by patching layer $l$, and $\Delta\mathrm{IE}(l)$ isolates layer $l$'s net marginal causal contribution over layer $l - 1$.

**Quick integer check to pinpoint the causal hub**: let $m_{\mathrm{clean}} = +4.0$ and $m_{\mathrm{corrupt}} = -2.0$ (total gap `6.0`). Layer-by-layer patching gives $m_{\mathrm{patch}}^{(10)} = -1.4$ ($\mathrm{IE}(10) = +0.6$, `10%` restored), $m_{\mathrm{patch}}^{(11)} = -0.8$ ($\mathrm{IE}(11) = +1.2$, $\Delta\mathrm{IE}(11) = +0.6$), and then a sudden jump at layer `12` to $m_{\mathrm{patch}}^{(12)} = +2.8$ ($\mathrm{IE}(12) = +4.8$, **marginal write $\Delta\mathrm{IE}(12) = +3.6$, restoring `60%` of the gap in a single block and `80%` cumulatively**). Layer `12` is unambiguously the primary cross-modal causal hub, matching step 2 of Figure 16-2.

---

<a name="sec-16-3"></a>

## 16.3 `AudioSAE` Sparse Autoencoders and Four Industrial Variants (`G23`)

Once causal patching isolates the fault to layer `12`'s residual stream $\mathbf{x} \in \mathbb{R}^{d}$, a tempting shortcut is to zero out whichever neurons fire loudly on AC hum. In practice, raw neuron ablation backfires badly: while background hallucinations fall, clean speech loses voiceless fricatives `/s/`, `/sh/`, and whispered consonants, sending clean WER soaring.

The culprit is **superposition** across deep representations. Real-world audio spans tens of thousands of acoustic concepts—environmental events, phonetic contexts, accents, emotions, and noise profiles—packed into a hidden width $d$ of only `1,280–4,096`. Because most concepts rarely co-occur, the network packs far more than $d$ nearly orthogonal feature directions into $d$ coordinates. One neuron might simultaneously track "high-band siren harmonics" and "voiceless dental fricatives." Zeroing that neuron severs multiple unrelated circuits at once.

<a name="sec-16-3-1"></a>

### 16.3.1 Three-Line Primer: Straight-Through Estimator (STE) and Overcomplete Unpacking

Untangling superposition follows a clean geometric recipe: attach an **overcomplete sparse autoencoder** (expansion ratio $d_{\mathrm{sae}} / d \in [8, 16]$) that lifts $d$-dimensional activations into a wide sparse latent space $\mathbf{z} \in \mathbb{R}_{\ge 0}^{d_{\mathrm{sae}}}$, forcing only a handful of slots to fire per frame so each independent acoustic concept gets its own monosemantic drawer. Because the Top-$K$ and JumpReLU variants below rely on non-differentiable step gates, review this three-line gradient primer first:

> **Three-Line Primer · Straight-Through Estimator (STE)** (full discrete-quantization STE analysis appears in Chapter 17 on neural audio codecs)
>
> 1. **Problem**: Hard step gates ("pass values above threshold, zero everything else") have zero or constant slope almost everywhere and undefined derivative at the jump, blocking standard backpropagation gradients.
> 2. **Fix**: Execute the exact hard gate $\hat{z} = \mathrm{HardGate}(z)$ during the forward pass, then substitute a smooth surrogate slope during backprop (identity $\partial \hat{z}/\partial z \approx 1$, or a narrow rectangular kernel for JumpReLU) to pass upstream reconstruction gradients straight through to encoder weights.
> 3. **Payoff**: The network keeps exact hard sparsity in forward inference while still updating encoder weights and gate thresholds via gradient descent.

<a name="sec-16-3-2"></a>

### 16.3.2 Progressive Evolution of Four Industrial `AudioSAE` Variants (`G23` Verified)

Sparse autoencoders for audio foundation models and omni-modal Thinkers have matured rapidly through **`AudioSAE`** (Aparin et al., EACL 2026, `arXiv:2602.05027`), its Whisper steering extension (`arXiv:2606.07473`), and Whisper / audio foundation model dictionary studies (Pluth et al., `arXiv:2605.12225`; Mariotte et al., `arXiv:2509.24793`). Four clean industrial variants have converged, each fixing a concrete mathematical flaw in its predecessor.

![Figure 16-3 (PF-54b): Empirical AudioSAE feature specialization and targeted intervention in audio foundation models (CC BY 4.0, adapted from Aparin et al., arXiv:2602.05027 Fig. 6)](../figures/papers/tier1/PF-54b.png)

*Figure 16-3 (PF-54b) shows empirical `AudioSAE` monosemantic feature discovery and targeted activation editing in audio encoders (CC BY 4.0, from Aparin et al., `arXiv:2602.05027` Fig. 6).*

**Variant 1 · Vanilla $L_1$ Sparse Autoencoder (ReLU + $L_1$ Penalty)**:
Center the activation by subtracting decoder bias $\mathbf{b}_{\mathrm{dec}}$, project through $\mathbf{W}_{\mathrm{enc}} \in \mathbb{R}^{d_{\mathrm{sae}} \times d}$ and ReLU into sparse code $\mathbf{z}$, and reconstruct $\hat{\mathbf{x}}$ via decoder dictionary $\mathbf{W}_{\mathrm{dec}} \in \mathbb{R}^{d \times d_{\mathrm{sae}}}$:

$$
\begin{aligned}
\mathbf{z} &= \operatorname{ReLU}\!\Bigl(\mathbf{W}_{\mathrm{enc}}(\mathbf{x} - \mathbf{b}_{\mathrm{dec}}) + \mathbf{b}_{\mathrm{enc}}\Bigr) \in \mathbb{R}_{\ge 0}^{d_{\mathrm{sae}}}, \qquad
\hat{\mathbf{x}} = \mathbf{W}_{\mathrm{dec}}\mathbf{z} + \mathbf{b}_{\mathrm{dec}}, \\
\mathcal{L}_{L_1}(\mathbf{x}) &= \lVert \mathbf{x} - \hat{\mathbf{x}} \rVert_2^2 + \lambda_1 \lVert \mathbf{z} \rVert_1, \qquad
\lVert \mathbf{W}_{\mathrm{dec}, :, j} \rVert_2 = 1 \quad \forall j \in \{1, \dots, d_{\mathrm{sae}}\}
\end{aligned}
\tag{16-5}
$$

Here, $\mathbf{x} \in \mathbb{R}^d$ is the layer activation, $\mathbf{z}$ is the overcomplete sparse code, $\lambda_1 > 0$ weights $L_1$ sparsity, and $\mathbf{W}_{\mathrm{dec}, :, j}$ is the $j$-th monosemantic dictionary atom. **Unit-norm column normalization $\lVert \mathbf{W}_{\mathrm{dec},:,j} \rVert_2 = 1$ is essential**: without it, the optimizer can cheat by scaling decoder columns up `100×` and dividing $z_j$ by `100`, driving $\lambda_1 \lVert \mathbf{z} \rVert_1 \to 0$ with unchanged reconstruction $\hat{\mathbf{x}}$.

Vanilla $L_1$ SAEs carry one built-in defect: **systematic amplitude shrinkage**. A quick 1D check exposes it immediately. Set 1D input $x = 10$, unit atom $d = 1$, and penalty $\lambda_1 = 2$ (soft threshold `1.0` under half-squared loss), minimizing $J(z) = (z - 10)^2 + 2z$ for $z \ge 0$. Setting $J'(z) = 2(z - 10) + 2 = 0$ yields $z^* = 10 - 1 = \mathbf{9}$—shrunk `10%` below the true amplitude `10`. Because $L_1$ pulls every active feature toward zero, strong $\lambda_1$ also kills under-used atoms into permanently inactive "dead latents."

**Variant 2 · Top-$K$ Sparse Autoencoder (Top-$K$ SAE)**:
To eliminate both $L_1$ shrinkage and dead latents, Top-$K$ SAE removes $\lambda_1 \lVert \mathbf{z} \rVert_1$ completely, keeping only the $K$ largest positive pre-activations and training on pure reconstruction MSE (with a lightweight auxiliary loss to revive dormant atoms):

$$
\mathbf{u} = \mathbf{W}_{\mathrm{enc}}(\mathbf{x} - \mathbf{b}_{\mathrm{dec}}) + \mathbf{b}_{\mathrm{enc}}, \qquad
\mathbf{z} = \operatorname{TopK}\!\bigl(\operatorname{ReLU}(\mathbf{u}),\, K\bigr), \qquad
\mathcal{L}_{\mathrm{TopK}}(\mathbf{x}) = \lVert \mathbf{x} - \hat{\mathbf{x}} \rVert_2^2
\tag{16-6}
$$

Here, $\mathbf{u}$ is the linear pre-activation and $\operatorname{TopK}(\cdot, K)$ retains the top $K$ entries while zeroing the other $d_{\mathrm{sae}} - K$ slots, locking exact sparsity at $L_0 = K$. On the 1D check ($x = 10, K = 1$), minimizing $(z - 10)^2$ without a $+2z$ penalty yields $z^* = \mathbf{10}$—**zero amplitude shrinkage**.

**Variant 3 · JumpReLU Sparse Autoencoder (JumpReLU SAE)**:
Fixed Top-$K$ forces both silent frames and dense orchestral climaxes to activate exactly $K$ features, mismatching audio's wide complexity swings. **JumpReLU SAE** solves this by assigning each feature $j$ a learnable positive jump threshold $\theta_{\mathrm{jmp},j} > 0$ (subscripted $\theta_{\mathrm{jmp},j}$ to avoid colliding with RoPE frequency $\theta_j$). Values above threshold pass untouched while smaller values snap to zero, trained via an STE $L_0$ penalty:

$$
z_j = u_j \cdot \mathbb{I}\!\bigl[u_j > \theta_{\mathrm{jmp},j}\bigr], \qquad
\mathcal{L}_{\mathrm{Jump}}(\mathbf{x}) = \lVert \mathbf{x} - \hat{\mathbf{x}} \rVert_2^2 + \lambda_0 \sum_{j=1}^{d_{\mathrm{sae}}} \mathbb{I}\!\bigl[u_j > \theta_{\mathrm{jmp},j}\bigr]
\tag{16-7}
$$

Here, $\theta_{\mathrm{jmp},j}$ is feature $j$'s learnable threshold, $\mathbb{I}[\cdot]$ is the indicator step function, and $\lambda_0$ weights $L_0$ sparsity. Passing active values without subtracting a bias gives JumpReLU both **frame-adaptive sparsity** and **zero shrinkage**, making it one of the most balanced audio SAE architectures in practice.

**Variant 4 · Gated Sparse Autoencoder (Gated SAE)**:
An alternative decoupling splits encoding into two branches: a **gate branch** trained with $L_1$ decides *whether* an acoustic concept is present, while a **magnitude branch** sharing directions with per-feature scale $\mathbf{r}_{\mathrm{mag}}$ estimates amplitude under pure reconstruction loss free of $L_1$ pull:

$$
\mathbf{f}_{\mathrm{gate}}(\mathbf{x}) = \mathbb{I}\!\bigl[\mathbf{W}_{\mathrm{enc}}(\mathbf{x} - \mathbf{b}_{\mathrm{dec}}) + \mathbf{b}_{\mathrm{gate}} > \mathbf{0}\bigr], \qquad
\mathbf{f}_{\mathrm{mag}}(\mathbf{x}) = \operatorname{ReLU}\!\Bigl(\exp(\mathbf{r}_{\mathrm{mag}}) \odot \mathbf{W}_{\mathrm{enc}}(\mathbf{x} - \mathbf{b}_{\mathrm{dec}}) + \mathbf{b}_{\mathrm{mag}}\Bigr), \qquad
\mathbf{z} = \mathbf{f}_{\mathrm{gate}}(\mathbf{x}) \odot \mathbf{f}_{\mathrm{mag}}(\mathbf{x})
\tag{16-8}
$$

Here, $\mathbf{f}_{\mathrm{gate}}$ is the binary activation mask, $\mathbf{f}_{\mathrm{mag}}$ is the unshrunk amplitude vector, $\mathbf{r}_{\mathrm{mag}}$ holds per-feature log-scales, and $\odot$ denotes elementwise multiplication.

Running zero-GPU kernel [`codes/kernels/g23_audiosae_sarsteer_svd.py`](../codes/kernels/g23_audiosae_sarsteer_svd.py) verifies the three primary encoders on the shared pre-activation vector $\mathbf{u} = [10.0,\ 0.5,\ -2.0]$:

| AudioSAE Variant | Sparsity Mechanism | Output on `[10.0, 0.5, -2.0]` (`G23`) | Amplitude Shrinkage | Frame-Adaptive Sparsity | Engineering Trade-Off |
|---|---|---|---|---|---|
| **Vanilla $L_1$ SAE** | Soft threshold $\mathrm{ReLU}(u - \lambda_1)$ | **`[9.0, 0.0, 0.0]`** ($\lambda_1=1.0$) | **Yes (`10 → 9`)** | Supported | Simplest; surgery needs $\gamma \in [1.15, 1.25]$ compensation |
| **Top-$K$ SAE** | Hard keep top-$K$ entries | **`[10.0, 0.0, 0.0]`** ($K=1$) | **Zero** | Fixed $L_0 = K$ | Very stable, no dead latents; ideal single-A800 starting point |
| **JumpReLU SAE** | Per-feature gate $u_j > \theta_{\mathrm{jmp},j}$ | **`[10.0, 0.0, 0.0]`** ($\theta_{\mathrm{jmp}}=1.0$) | **Zero** | **Supported** | Combines zero shrinkage and adaptive sparsity; tune kernel width |
| **Gated SAE** | Binary gate $\odot$ magnitude branch | Decoupled gate + amplitude | **Zero** | Supported | Extra bias/scale pass at inference; cleanest theoretical split |

<details data-pdf-mode="open-compact">
<summary>Advanced Derivation (T3): JumpReLU Rectangular-Kernel STE Gradient and Automated Purity Screening</summary>

Approximating the Dirac delta of step function $H(u - \theta_{\mathrm{jmp}})$ with a symmetric width-$\varepsilon$ rectangular kernel $K_\varepsilon(v) = \frac{1}{\varepsilon}\mathbb{I}[\lvert v \rvert < \varepsilon/2]$ yields the surrogate derivatives with respect to threshold $\theta_{\mathrm{jmp},j}$:

$$
\frac{\partial\, \mathbb{I}[u_j > \theta_{\mathrm{jmp},j}]}{\partial \theta_{\mathrm{jmp},j}} \approx -\frac{1}{\varepsilon}\,\mathbb{I}\!\Bigl[\lvert u_j - \theta_{\mathrm{jmp},j} \rvert < \frac{\varepsilon}{2}\Bigr], \qquad
\frac{\partial\, z_j}{\partial \theta_{\mathrm{jmp},j}} \approx -\frac{\theta_{\mathrm{jmp},j}}{\varepsilon}\,\mathbb{I}\!\Bigl[\lvert u_j - \theta_{\mathrm{jmp},j} \rvert < \frac{\varepsilon}{2}\Bigr]
$$

Whenever a pre-activation lands inside the width-$\varepsilon$ band around $\theta_{\mathrm{jmp},j}$, reconstruction and $L_0$ losses jointly tune the threshold. After training, production pipelines run **Max-Activating purity screening** over an unlabeled validation pool: collect the top-20 highest-activating clips per atom $j$, verify that they correspond consistently to one clean concept (AC hum, siren, sigh, or hallucination trigger), discard polysemantic leftovers, and whitelist only atoms above `85%` purity for live hooks.

</details>

---

<a name="sec-16-4"></a>

## 16.4 Residual-Preserving De-Hallucination and `SARSteer` SVD Orthogonal Safety Steering (Sole SSOT)

Once monosemantic features are isolated, inference-time surgery must remain exact, reversible, and lossless on clean speech. As the book's sole mathematical SSOT for these methods, this section derives **residual-preserving subtraction** and **`SARSteer` benign-subspace SVD orthogonal steering**, cross-checked against kernel `G23` and micro-toy `toy17`.

<a name="sec-16-4-1"></a>

### 16.4.1 Residual-Preserving Subtraction: Why $(\mathbf{x} - \hat{\mathbf{x}})$ and $\gamma \in [1.15, 1.25]$ Matter

A classic beginner mistake after training an `AudioSAE` is replacing the raw activation $\mathbf{x}$ directly with the edited reconstruction $\hat{\mathbf{x}} - z_{j^*}\mathbf{W}_{\mathrm{dec},:,j^*}$. No finite dictionary achieves zero reconstruction error: raw activations always contain fine prosody, soft consonants, and speaker texture inside the **unreconstructed residual** $\mathbf{r} = \mathbf{x} - \hat{\mathbf{x}}$. Overwriting $\mathbf{x}$ with $\hat{\mathbf{x}}$ throws $\mathbf{r}$ away, adding `1–3 pp` of clean-speech WER degradation even when the hallucination slot is completely silent ($z_{j^*} = 0$).

**Residual-Preserving Subtraction** eliminates that collateral damage in one algebraic identity: add back the unreconstructed residual intact so only the scaled target hallucination atom is subtracted from $\mathbf{x}$:

$$
\tilde{\mathbf{x}} = \underbrace{(\mathbf{x} - \hat{\mathbf{x}})}_{\text{preserved residual}} + \Bigl(\hat{\mathbf{x}} - \gamma\,z_{j^*}\,\mathbf{W}_{\mathrm{dec},:,j^*}\Bigr) = \mathbf{x} - \gamma\,z_{j^*}\,\mathbf{W}_{\mathrm{dec},:,j^*}
\tag{16-9}
$$

Here, $\mathbf{x}$ is the raw causal-layer activation, $\hat{\mathbf{x}}$ is the AudioSAE reconstruction, $(\mathbf{x} - \hat{\mathbf{x}})$ is the preserved residual, $z_{j^*} \ge 0$ is the monosemantic hallucination feature activation, $\mathbf{W}_{\mathrm{dec},:,j^*}$ is its unit decoder atom, and $\gamma > 0$ is the suppression gain. Two guarantees follow immediately:

1. **Bit-exact preservation on clean speech**: Whenever clean speech keeps the hallucination atom inactive ($z_{j^*} = 0$), $\tilde{\mathbf{x}} \equiv \mathbf{x}$ holds identically, keeping clean WER completely untouched.
2. **Compensating $L_1$ shrinkage via $\gamma \in [1.15, 1.25]$**: As shown in §16.3.2, $L_1$ SAEs under-estimate active amplitudes by roughly `15%–20%`. Setting $\gamma = 1.0$ leaves a `~20%` hallucination tail; tuning $\gamma$ into **`[1.15, 1.25]`** restores full cancellation and suppresses roughly **`70%`** of non-speech hallucinations without retraining. In [`codes/toys/toy17_audiosae_sarsteer_defense.py`](../codes/toys/toy17_audiosae_sarsteer_defense.py), with true hallucination projection `1.0` shrunk by $L_1$ to `0.8`, $\gamma = 1.0$ leaves `0.20` while $\gamma = 1.25$ zeroes it cleanly to `0.00`. In [`codes/recipes/r07_sarsteer_audiosae_guard_a800.py`](../codes/recipes/r07_sarsteer_audiosae_guard_a800.py) dry-run verification, $\gamma = 1.20$ cuts hallucination projection from `2.5` to `0.5` (**`80.0%`** reduction) with exact **`0.0`** clean residual MSE. Pushing $\gamma$ past **`1.8`**, however, injects a strong inverted phantom feature that collapses clean ASR (plotted in Figure 16-1(b); `r07` hard-blocks `gamma > 1.8`).

<a name="sec-16-4-2"></a>

### 16.4.2 `SARSteer` SVD Orthogonal Safety Steering: Geometry, Derivation, and 3D Pythagorean Check

Activation steering also powers zero-retrain voice safety guardrails: adding a "refusal direction" $\mathbf{v}_{\mathrm{ref}}$ at a hidden layer blocks audio jailbreaks cheaply. Yet naive steering causes severe false refusals in real voice apps. Estimated from "harmful minus neutral audio," raw $\mathbf{v}_{\mathrm{ref}}$ entangles refusal intent with urgent tone, loud volume, background alarms, and medical or legal vocabulary. Applying $\mathbf{h}' = \mathbf{h} + \eta\,\mathbf{v}_{\mathrm{ref}}$ directly makes the assistant refuse frantic emergency calls or factory hazard reports.

**The key geometric question**: if raw $\mathbf{v}_{\mathrm{ref}}$ hurts benign speech, why not just subtract a single "benign mean vector" instead of running SVD over a benign dataset to extract an orthonormal basis $\mathbf{Q}_{\mathrm{safe}}$?

Because in $d$-dimensional residual space, **benign speech—medical emergencies, security triage, noisy calls, and daily conversation—does not sit at a single point; it spans an entire $r$-dimensional "safe floor" (benign subspace)**. Subtracting one mean vector makes the refusal arrow perpendicular only to the floor's center, leaving it tilted into the floor's outer edges where urgent and noisy benign calls live. **`SARSteer` (Safe-Ablated Refusal Steering)** (Lin et al., 2025, `arXiv:2510.17633`) first spans that entire safe floor with an orthonormal basis, then projects the refusal arrow onto the floor's exact normal direction.

![Figure 16-4 (PF-54a): SARSteer benign-subspace SVD orthogonal ablation safety steering architecture (CC BY 4.0, adapted from Lin et al., arXiv:2510.17633 Fig. 3)](../figures/papers/tier1/PF-54a.png)

*Figure 16-4 (PF-54a) reproduces `SARSteer`'s two-step orthogonal safety steering flow (Lin et al., `arXiv:2510.17633`, Fig. 3, CC BY 4.0): in the original figure, Step 1 extracts the initial refusal vector from harmful audio with vs. without a refusal prefix ($\hat{v}^l \leftarrow \mu_{\mathrm{harm\text{-}tr}}^l - \mu_{\mathrm{harm}}^l$), and Step 2 ablates its benign-subspace projection to obtain a zero-drift steering vector.*

Here is the complete three-step `SARSteer` derivation (sole SSOT, aligned line-for-line with [`codes/kernels/g23_audiosae_sarsteer_svd.py`](../codes/kernels/g23_audiosae_sarsteer_svd.py)), unpacking the orthogonalization math into three explicit construction steps (starting from the benign subspace required for Step 2 above):

**Step 1 · Economy SVD for the `95%`-Variance Benign Orthonormal Basis $\mathbf{Q}_{\mathrm{safe}}$**: Collect $N_{\mathrm{safe}}$ benign clips covering casual speech, medical emergencies, noisy hazards, and benign sensitive-keyword contexts. Stack their target-layer activations into $\mathbf{H}_{\mathrm{safe}} \in \mathbb{R}^{N_{\mathrm{safe}} \times d}$, compute economy SVD $\mathbf{H}_{\mathrm{safe}} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$, and retain the leading $r$ right singular vectors capturing cumulative variance $\rho_{\mathrm{var}}$ (typically `95%`):

$$
\mathbf{H}_{\mathrm{safe}} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top, \qquad
r = \min\Biggl\{k : \frac{\sum_{i=1}^{k} \sigma_i^2}{\sum_{i=1}^{m} \sigma_i^2} \ge \rho_{\mathrm{var}}\Biggr\}, \qquad
\mathbf{Q}_{\mathrm{safe}} = \mathbf{V}_{:, 1:r} \in \mathbb{R}^{d \times r}, \qquad
\mathbf{Q}_{\mathrm{safe}}^\top \mathbf{Q}_{\mathrm{safe}} = \mathbf{I}_r
\tag{16-10}
$$

Here, $\sigma_1 \ge \sigma_2 \ge \dots \ge \sigma_m \ge 0$ are the singular values of $\mathbf{H}_{\mathrm{safe}}$, $\rho_{\mathrm{var}} \in (0, 1)$ is the target cumulative variance ratio (`0.95`), $r$ is the benign subspace rank, and $\mathbf{Q}_{\mathrm{safe}}$ has $r$ mutually orthonormal unit columns.

**Step 2 · Build Orthogonal-Complement Projector $\mathbf{P}_\perp$ and Orthogonalize $\mathbf{v}_{\mathrm{ref}}$**: Strip the entire shadow $\mathbf{Q}_{\mathrm{safe}}\mathbf{Q}_{\mathrm{safe}}^\top \mathbf{v}_{\mathrm{ref}}$ cast by raw refusal vector $\mathbf{v}_{\mathrm{ref}} \in \mathbb{R}^d$ onto the safe floor, leaving the strictly perpendicular component normalized to unit length:

$$
\mathbf{P}_\perp = \mathbf{I}_d - \mathbf{Q}_{\mathrm{safe}}\mathbf{Q}_{\mathrm{safe}}^\top, \qquad
\mathbf{v}_\perp = \frac{\mathbf{P}_\perp \mathbf{v}_{\mathrm{ref}}}{\lVert \mathbf{P}_\perp \mathbf{v}_{\mathrm{ref}} \rVert_2}
\tag{16-11}
$$

Here, $\mathbf{P}_\perp \in \mathbb{R}^{d \times d}$ is the symmetric idempotent orthogonal-complement projector ($\mathbf{P}_\perp^\top = \mathbf{P}_\perp$, $\mathbf{P}_\perp^2 = \mathbf{P}_\perp$), and $\mathbf{v}_\perp$ is the unit orthogonal safety steering vector.

**Step 3 · Online Steering and Proof of Strict Zero Benign Drift**: Apply additive steering $\mathbf{h}' = \mathbf{h} + \eta\,\mathbf{v}_\perp$ with strength $\eta$ at inference time. Checking the inner product against $\mathbf{Q}_{\mathrm{safe}}$ yields:

$$
\begin{aligned}
\mathbf{Q}_{\mathrm{safe}}^\top \mathbf{v}_\perp
&= \frac{\mathbf{Q}_{\mathrm{safe}}^\top \bigl(\mathbf{I}_d - \mathbf{Q}_{\mathrm{safe}}\mathbf{Q}_{\mathrm{safe}}^\top\bigr)\mathbf{v}_{\mathrm{ref}}}{\lVert \mathbf{P}_\perp \mathbf{v}_{\mathrm{ref}} \rVert_2}
= \frac{\bigl(\mathbf{Q}_{\mathrm{safe}}^\top - \mathbf{I}_r \mathbf{Q}_{\mathrm{safe}}^\top\bigr)\mathbf{v}_{\mathrm{ref}}}{\lVert \mathbf{P}_\perp \mathbf{v}_{\mathrm{ref}} \rVert_2} = \mathbf{0}, \\
\mathbf{Q}_{\mathrm{safe}}^\top \mathbf{h}'
&= \mathbf{Q}_{\mathrm{safe}}^\top \bigl(\mathbf{h} + \eta\,\mathbf{v}_\perp\bigr)
= \mathbf{Q}_{\mathrm{safe}}^\top \mathbf{h} + \eta\,\underbrace{\mathbf{Q}_{\mathrm{safe}}^\top \mathbf{v}_\perp}_{=\,\mathbf{0}}
\equiv \mathbf{Q}_{\mathrm{safe}}^\top \mathbf{h}
\end{aligned}
\tag{16-12}
$$

Here, $\mathbf{h}$ and $\mathbf{h}'$ are pre- and post-steering activations and $\eta$ scales steering strength. **No matter how large $\eta$ becomes, every one of the $r$ coordinates inside the benign safe subspace $\mathbf{Q}_{\mathrm{safe}}$ experiences exact zero drift.**

**Quick 3D Pythagorean check**: Suppose in 3D space the benign axis is the $x$-axis, $\mathbf{Q}_{\mathrm{safe}} = \mathbf{q}_1 = [1,\ 0,\ 0]^\top$, and the raw refusal vector tilts along $\mathbf{v}_{\mathrm{ref}} = [0.8,\ 0.6,\ 0]^\top$ ($0.8^2 + 0.6^2 = 1$). Naive steering injects `0.8` pollution along the benign axis (collapsing benign emergency audio down to `22%` residual level in `toy17`). Applying Eq. `(16-11)`: compute the shadow $(\mathbf{q}_1^\top \mathbf{v}_{\mathrm{ref}})\mathbf{q}_1 = [0.8,\ 0,\ 0]^\top$, subtract it to get $[0,\ 0.6,\ 0]^\top$, and divide by `0.6` to obtain **$\mathbf{v}_\perp = [0,\ 1,\ 0]^\top$**—zero inner product with benign speech while preserving the full `0.6` refusal component along $y$.

**High-dimensional `G23` and `r07` verification**: Beyond the 3D check `[0.8, 0.6, 0] → [0.0, 1.0, 0.0]`, [`codes/kernels/g23_audiosae_sarsteer_svd.py`](../codes/kernels/g23_audiosae_sarsteer_svd.py) runs two-pass modified Gram-Schmidt re-orthogonalization at $d = 64,\ r = 12$, confirming orthogonality error $\lVert \mathbf{Q}_{\mathrm{safe}}^\top \mathbf{v}_\perp \rVert_\infty < 10^{-12}$ (within `1 ulp` of float64 machine zero) and maximum benign-subspace drift $< 10^{-12}$ (within `2 ulp` of float64 zero) at $\eta = 1.5$. In [`codes/recipes/r07_sarsteer_audiosae_guard_a800.py`](../codes/recipes/r07_sarsteer_audiosae_guard_a800.py) ($d = 64,\ r = 16$), raw benign drift drops from `0.3838` before projection down to $< 10^{-12}$ (within `3 ulp` of float64 zero) afterward.

<a name="sec-16-4-3"></a>

### 16.4.3 Listening-Focus Steering and a Unified View of Orthogonal Intervention

Latent steering is not limited to subtractive de-hallucination or orthogonal refusal defense; it also works additively to restore auditory attention. In **`Steering Where to Listen`** (Lin & Lee, 2026, `arXiv:2606.11400`) and causal subspace studies (Maghsoudi et al., 2026, `arXiv:2602.01247`), contrasting "grounded audio-attending correct passes" against "audio-blind text-guessing errors" isolates a **listening-focus vector** $\mathbf{v}_{\mathrm{listen}}$. Adding $\mathbf{h}' = \mathbf{h} + \eta_{\mathrm{aud}}\,\mathbf{v}_{\mathrm{listen}}$ at middle-layer acoustic-retrieval heads complements Chapter 15's symmetric RoPE re-injection: when long chains or leading prompts threaten a mid-stream overwrite, an orthogonally calibrated listening vector snaps attention back onto acoustic evidence with zero retraining while protecting language fluency.

<details data-pdf-mode="open-compact">
<summary>Advanced Proof (T3): Lagrangian Optimality of SARSteer Projection and Listen-Focus Steering</summary>

Over all unit vectors orthogonal to the benign subspace, $\{\mathbf{v} \in \mathbb{R}^d : \mathbf{Q}_{\mathrm{safe}}^\top \mathbf{v} = \mathbf{0},\ \lVert \mathbf{v} \rVert_2 = 1\}$, maximize alignment $\mathbf{v}^\top \mathbf{v}_{\mathrm{ref}}$ with the raw refusal direction. Form the Lagrangian:

$$
\mathcal{J}(\mathbf{v}, \boldsymbol{\mu}, \nu) = \mathbf{v}^\top \mathbf{v}_{\mathrm{ref}} - \boldsymbol{\mu}^\top \mathbf{Q}_{\mathrm{safe}}^\top \mathbf{v} - \frac{\nu}{2}\bigl(\mathbf{v}^\top \mathbf{v} - 1\bigr)
$$

Setting $\nabla_{\mathbf{v}}\mathcal{J} = \mathbf{0}$ yields $\nu \mathbf{v} = \mathbf{v}_{\mathrm{ref}} - \mathbf{Q}_{\mathrm{safe}}\boldsymbol{\mu}$. Left-multiplying by $\mathbf{Q}_{\mathrm{safe}}^\top$ and applying $\mathbf{Q}_{\mathrm{safe}}^\top \mathbf{v} = \mathbf{0}$ with $\mathbf{Q}_{\mathrm{safe}}^\top \mathbf{Q}_{\mathrm{safe}} = \mathbf{I}_r$ gives $\boldsymbol{\mu} = \mathbf{Q}_{\mathrm{safe}}^\top \mathbf{v}_{\mathrm{ref}}$, proving that Eq. `(16-11)`'s normalized projection $\mathbf{v}_\perp = \mathbf{P}_\perp \mathbf{v}_{\mathrm{ref}} / \lVert \mathbf{P}_\perp \mathbf{v}_{\mathrm{ref}} \rVert_2$ is the unique global optimum.

The exact same geometry extends to **Steering Where to Listen** (Lin & Lee, 2026, `arXiv:2606.11400`) and causal subspace disentanglement (Maghsoudi et al., 2026, `arXiv:2602.01247`): taking the mean activation difference between full-audio grounded passes and audio-blind text guesses yields an additive focus vector that restores hijacked attention at zero fine-tuning cost.

</details>

> **Failure Boundary**: If the raw refusal vector lies almost entirely inside the benign subspace (retained norm ratio $\lVert \mathbf{P}_\perp \mathbf{v}_{\mathrm{ref}} \rVert_2 / \lVert \mathbf{v}_{\mathrm{ref}} \rVert_2 < 0.1$), re-normalizing amplifies numerical noise and loses defense strength; move to a deeper causal hub where urgent tone separates from harmful intent, or tighten calibration rank $r$.

---

<a name="sec-16-5"></a>

## 16.5 Production Four-Step Zero-Retrain Forward-Hook SOP and Verification

Deploying probes, causal patching, `AudioSAE`, and `SARSteer` in live inference requires discipline—skipping steps invites silent WER drift. A production-hardened zero-retrain intervention follows four sequential stages with quantitative pass gates at every handoff.

![Figure 16-5 (16-SVG-1): Four-step zero-retrain forward-hook microsurgery and SARSteer orthogonal steering loop](../figures_en/svg/svg_v3_v2_10_audiosae_sarsteer_4steps.svg)

*Figure 16-5 (16-SVG-1) maps the four-step production loop: selective probing and causal activation patching localize the hub layer, AudioSAE isolates the monosemantic fault atom, and `register_forward_hook` executes residual-preserving subtraction plus `SARSteer` 90° orthogonal steering ahead of bidirectional regression gates.*

<a name="sec-16-5-1"></a>

### 16.5.1 Four-Step Production Microsurgery Standard Operating Procedure (SOP)

1. **Step 1 · Screen candidate layers with selective probes and `LatentLens`**: Collect `500–1,000` minimal contrastive pairs (clean speech vs. AC-hum hallucinations, benign emergency calls vs. jailbreaks). Discard low-selectivity layers ($S_{\mathrm{sel}} < 0.25$) using ridge probes, and mark the `LatentLens` overwrite window (typically middle `40%–70%` Thinker depth).
2. **Step 2 · Pinpoint causal hub layers via activation patching**: Patch only the `4–6` shortlisted layers, compute marginal causal write $\Delta\mathrm{IE}(l)$, and select the top `1–2` hub layers as the sole surgery attachment points.
3. **Step 3 · Isolate monosemantic atoms with `AudioSAE` and precompute $\mathbf{Q}_{\mathrm{safe}}$**: Attach an `8×` Top-$K$ or JumpReLU `AudioSAE` at the hub layer and shortlist hallucination atoms $j^*$ with `> 85%` purity. Run economy SVD over a diverse benign calibration set (`95%` variance) to precompute $\mathbf{Q}_{\mathrm{safe}}$ and unit vector $\mathbf{v}_\perp$. On a single `NVIDIA A800-80GB` (`sm_80 / BF16`), [`codes/recipes/r07_sarsteer_audiosae_guard_a800.py`](../codes/recipes/r07_sarsteer_audiosae_guard_a800.py) (`d_model = 1280`, `8×` expansion = `10,240` features) uses just **`0.0488 GiB`** (`~50 MiB`) of inference VRAM and **`2.24 GiB`** total training VRAM, adding negligible latency.
4. **Step 4 · Register `register_forward_hook` and clear four-way regression gates**: Without mutating any base weight, attach a lightweight hook combining residual-preserving subtraction (locked in $\gamma \in [1.15, 1.25]$, fail-closed above `1.8`) and `SARSteer` orthogonal shift ($\eta$ tuned on a validation Pareto curve). Release requires all four gates: (1) clean speech $\lvert\Delta\mathrm{WER}\rvert \le 0.1\ \mathrm{pp}$, (2) `0%` increase in benign emergency refusals, (3) `>= 60%–70%` drop in non-speech hallucination rate, and (4) clear gain in jailbreak interception.

The `<= 28`-line PyTorch hook skeleton below weaves Eqs. `(16-9)` and `(16-12)` directly into any open-source omni-modal Thinker (the runnable CPU dry-run and A800 training/hook script lives in [`codes/recipes/r07_sarsteer_audiosae_guard_a800.py`](../codes/recipes/r07_sarsteer_audiosae_guard_a800.py), with deployment tuning in Layer-2 handbook `HB-02`):

```python
import torch

def attach_audiosae_sarsteer_hook(
    layer_module, w_enc, b_enc, b_dec, d_halluc, v_perp,
    halluc_idx: int, gamma: float = 1.20, eta: float = 0.80,
):
    """Zero-retrain forward hook: residual-preserving AudioSAE + SARSteer."""
    assert 0.0 <= gamma <= 1.8, "Guardrail: gamma > 1.8 degrades clean WER"
    d_atom = d_halluc / d_halluc.norm(p=2).clamp_min(1e-12)
    v_unit = v_perp / v_perp.norm(p=2).clamp_min(1e-12)

    def _hook(_module, _inputs, output):
        h = output[0] if isinstance(output, tuple) else output
        # 1. AudioSAE sparse activation & residual-preserving hallucination suppression
        pre = (h - b_dec) @ w_enc + b_enc
        z_j = torch.relu(pre[..., halluc_idx : halluc_idx + 1])
        h_clean = h - gamma * z_j * d_atom
        # 2. SARSteer orthogonal safety shift (zero drift inside Q_safe)
        h_out = h_clean + eta * v_unit
        return (h_out, *output[1:]) if isinstance(output, tuple) else h_out

    return layer_module.register_forward_hook(_hook)
```

For teams deploying on a single `NVIDIA A800-80GB` (`sm_80 / CUDA 12.4 / BF16`), the table below summarizes `r07` resource overhead alongside the four-way release gate:

| Verification Dimension | Key Metric | Recommended Release Gate | `r07` Dry-Run Anchor (`d=1280, 8×`) |
|---|---|---|---|
| **Inference Overhead** | Attached `AudioSAE` weight VRAM and layer latency | `< 100 MiB` / `< 1%` latency | `26.23M` params, only **`0.0488 GiB`** (`~50 MiB`) |
| **Offline Training Cost** | Single-GPU BF16 dictionary training VRAM | Fits easily on `1×A800-80GB` | Total VRAM **`2.24 GiB`** (no multi-GPU needed) |
| **Fault Suppression** | Non-speech hallucination drop / jailbreak block gain | Hallucination drop `>= 60%–70%` | `gamma = 1.20` cuts projection **`80.0%`** (`2.5 → 0.5`) |
| **Clean Fidelity** | Clean $\lvert\Delta\mathrm{WER}\rvert$ and benign subspace drift | $\lvert\Delta\mathrm{WER}\rvert \le 0.1\ \mathrm{pp}$ / drift `< 1e-10` | Clean residual MSE **`0.0`**; benign drift **$< 10^{-12}$** (`~3 ulp` float64 zero) |
| **Over-Steering Guard** | Hard upper cap on compensation gain $\gamma$ | Strictly block $\gamma > 1.8$ | Passing `--gamma > 1.8` triggers fail-closed abort |

<a name="sec-16-5-2"></a>

### 16.5.2 Interactive Micro-Simulator, `toy17`, and `G23` Hands-On Lab

Expand **Sim-17** below, switch to the `SARSteer` steering track, and sweep steering gain to watch moderate intervention overturn text-prior errors while over-steering degrades clean clips:

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim17_audio_reasoning_sarcasm.html?embed=1&amp;lang=en" data-sim-title="Sim-17 Kernel Lab: Text-Bias Sarcasm Flip and SARSteer Gain Trade-Off Console">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Micro-Simulator: Sim-17 Kernel Lab — Text-Bias Sarcasm Flip and SARSteer Gain Trade-Off Console
      <span class="sim-embed-sub">Load on demand · Compare unsteered vs. SARSteer curves and sweep gain across the sweet spot and over-steering cliff</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Expand Interactive Micro-Simulator</button>
      <a href="../assets/readme/lab/sim17_audio_reasoning_sarcasm.html?lang=en" target="_blank" rel="noopener">Open in New Tab</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

> **Hands-On Playbook ([Sim-17 Fullscreen](../assets/readme/lab/sim17_audio_reasoning_sarcasm.html?lang=en), [Sim-13 Safety Bridge](../assets/readme/lab/sim13_watermark_privacy.html?lang=en), `toy17`, `G23`, and `r07`)**
>
> 1. **Run the 10-second audible micro-toy `toy17`**: Execute `.venv/bin/python scripts/omni_lab.py toy 17` (supports `--break naive_ablation` and `--verify`). Audition the three `-18 dBFS` shared-gain exports: clean urgent Mandarin speech (`01_benign_emergency_clean.wav`), naive `[0.8, 0.6, 0]` ablation crushing benign emergency volume down to `22%` (`02_break_naive_ablation_muted.wav`), and `SARSteer` orthogonal `[0, 1, 0]` preserving `100%` of urgent speech (`03_ok_sarsteer_orthogonal.wav`).
> 2. **Verify pure-NumPy kernel `G23`**: Run `.venv/bin/python codes/kernels/g23_audiosae_sarsteer_svd.py` to check $L_1$ shrinkage (`10.0 → 9.0`) vs. zero-shrinkage Top-1 / JumpReLU (`10.0`), the 3D Pythagorean anchor `[0.0, 1.0, 0.0]`, and $d=64,\ r=12$ orthogonality error and benign drift both $< 10^{-12}$ (within `1–2 ulp` of float64 machine zero).
> 3. **Test `r07` dry-run and fail-closed guardrail**: Run `.venv/bin/python codes/recipes/r07_sarsteer_audiosae_guard_a800.py --mode dry-run` to inspect the `0.0488 GiB` VRAM ledger and `80.0%` hallucination drop, then pass `--gamma 2.0` to verify the fail-closed abort. For audio watermarking and speaker-privacy extensions into Vol.5, open [Sim-13](../assets/readme/lab/sim13_watermark_privacy.html?lang=en).

<a name="sec-16-5-3"></a>

### 16.5.3 Falsifiable Failure Boundaries Across Chapter Mechanisms

| Core Mechanism | One-Sentence Falsifiable Failure Boundary | Engineering Remedy or Fallback |
|---|---|---|
| **Uncontrolled high-capacity MLP probes** | Memorizes `74%` on shuffled control labels ($S_{\mathrm{sel}} = 12\%$), creating false evidence of representation | Use centered ridge linear probes and require net selectivity $S_{\mathrm{sel}} = \mathrm{Acc}_{\mathrm{task}} - \mathrm{Acc}_{\mathrm{ctrl}}$ |
| **Choosing surgery layers by probe score alone** | High-correlation layers may go unread downstream ($\Delta\mathrm{IE}(l) \approx 0$), yielding zero effect or shallow damage | Always run causal activation patching to isolate $\Delta\mathrm{IE}(l)$ peaks before attaching hooks |
| **Zeroing raw polysemantic neurons** | Superposition shares neurons across sirens and `/s/` fricatives, causing sharp clean-speech WER degradation | Unpack monosemantic dictionary atoms via an `8×–16×` overcomplete `AudioSAE` first |
| **Replacing raw $\mathbf{x}$ with $\hat{\mathbf{x}}$** | Discards unreconstructed residual $(\mathbf{x} - \hat{\mathbf{x}})$, adding `1–3 pp` clean WER loss even when $z_{j^*} = 0$ | Enforce residual-preserving subtraction $\tilde{\mathbf{x}} = \mathbf{x} - \gamma z_{j^*} \mathbf{W}_{\mathrm{dec},:,j^*}$ |
| **Setting $\gamma = 1.0$ or $\gamma > 1.8$ on $L_1$ SAE** | $\gamma = 1.0$ leaves a `~20%` shrinkage tail; $\gamma > 1.8$ injects inverted phantom features and collapses clean ASR | Lock $L_1$ SAE in $\gamma \in [1.15, 1.25]$, or switch to zero-shrinkage Top-$K$ / JumpReLU SAE |
| **Subtracting only a benign mean vector** | Benign speech spans an $r$-dimensional subspace, so mean subtraction still triggers false refusals on urgent edge calls | Extract a `95%`-variance orthonormal basis $\mathbf{Q}_{\mathrm{safe}}$ via economy SVD and project with $\mathbf{P}_\perp$ |

> **Vol.2 Closing Handoff → Vol.3 Chapter 17**: That concludes *Vol.2 · General Audio Understanding, Paralinguistics, Omni-Modal Backbones, Acoustic Reasoning, and Interpretability*. We progressed from environmental soundscapes and paralinguistic emotion through omni-modal Thinker design and 15 flagship architectures, into Chapter 15's slow thinking, zoom tools, and hour-scale memory, and finally opened the black box here for zero-retrain de-hallucination and orthogonal safety steering. With a sharp, transparent auditory brain in place, *Vol.3 · Neural Audio Codecs, Streaming Speech Synthesis, Native Full-Duplex Dialogue, and Real-Time Serving* turns from Chapter 17 onward to fluent generation and millisecond two-way interaction—compressing continuous sound into ultra-low-bitrate codebooks, eliminating streaming boundary clicks and exposure bias, and engineering sub-second interruptible full-duplex voice systems.

<a name="sec-16-5-4"></a>

### 16.5.4 Core Chapter Exercises (E16-01 – E16-08 and CAP-16)

> Below are the 8 core exercises and 1 system-design capstone prompt for this chapter; step-by-step solutions and non-circular numerical assertions are maintained separately in the standalone exercise workbook and [`codes/kernels/g23_audiosae_sarsteer_svd.py`](../codes/kernels/g23_audiosae_sarsteer_svd.py).

<div id="q-e16-01"></div>

1. **`E16-01` (U-Shaped Recurrence and Selective Probe Hygiene)**: Explain why self-supervised speech encoders exhibit a mid-layer drop in speaker separability followed by a deep-layer rebound. If an MLP probe scores `88%` real and `76%` control accuracy while a ridge linear probe scores `79%` real and `26%` control accuracy, compute $S_{\mathrm{sel}}$ for both via Eq. `(16-2)` and justify which measurement is trustworthy.

<div id="q-e16-02"></div>

2. **`E16-02` (`Logit Lens` Overwrites and Four Head Classes)**: Using Eq. `(16-3)`, explain how tracking $d_{\mathrm{KL}}^{(l)}$ and target-token rank distinguishes "front end never heard the siren" from "middle layers heard it but deep layers were hijacked by text priors," mapping each symptom to the four functional head types.

<div id="q-e16-03"></div>

3. **`E16-03` (Causal Activation Patching and Marginal Write)**: Given clean logit margin $m_{\mathrm{clean}} = +4.0$, corrupted margin $m_{\mathrm{corrupt}} = -2.0$, and patched margins $m_{\mathrm{patch}}^{(10)} = -1.4$, $m_{\mathrm{patch}}^{(11)} = -0.8$, $m_{\mathrm{patch}}^{(12)} = +2.8$, and $m_{\mathrm{patch}}^{(13)} = +3.1$, compute $\mathrm{IE}(l)$, $\mathrm{IE}_{\mathrm{norm}}(l)$, and $\Delta\mathrm{IE}(l)$ for all four layers via Eq. `(16-4)` and identify the causal hub.

<div id="q-e16-04"></div>

4. **`E16-04` (Decoder Normalization and 1D Shrinkage Proof)**: Prove that dropping $\lVert \mathbf{W}_{\mathrm{dec},:,j} \rVert_2 = 1$ in Eq. `(16-5)` allows shrinking the $L_1$ penalty arbitrarily close to zero without altering reconstruction error. Then compute the optimal 1D activation for $x = 10$ under vanilla $L_1$ vs. Top-1 and JumpReLU ($\theta_{\mathrm{jmp}} = 1.0$) (`g23_audiosae_sarsteer_svd.py::audiosae_encode`).

<div id="q-e16-05"></div>

5. **`E16-05` (STE Intuition and Choosing Among Four SAE Variants)**: Using the three-line STE primer, explain why JumpReLU needs a finite-width rectangular kernel during backprop. Comparing $L_1$, Top-$K$, JumpReLU, and Gated SAEs, select the best variant for a long meeting stream that is `55%` silence and defend your choice.

<div id="q-e16-06"></div>

6. **`E16-06` (Residual-Preserving Subtraction and Gain $\gamma$ Bounds)**: Show that Eq. `(16-9)` satisfies $\tilde{\mathbf{x}} \equiv \mathbf{x}$ whenever $z_{j^*} = 0$. If an $L_1$ SAE shrinks a true hallucination component of `1.0` down to `0.8`, compute residual hallucination at $\gamma = 1.0$, $\gamma = 1.25$, and $\gamma = 2.0$, explaining why `r07` blocks $\gamma > 1.8$ (`toy17_audiosae_sarsteer_defense.py --verify`).

<div id="q-e16-07"></div>

7. **`E16-07` (`SARSteer` 3D Pythagorean Hand Check and Zero Drift)**: Given $\mathbf{Q}_{\mathrm{safe}} = [1,\ 0,\ 0]^\top$ and $\mathbf{v}_{\mathrm{ref}} = [0.8,\ 0.6,\ 0]^\top$, compute $\mathbf{P}_\perp$ and unit vector $\mathbf{v}_\perp$ via Eqs. `(16-11)`–`(16-12)` and verify zero safe-axis drift for any benign point $\mathbf{h} = [a,\ 0,\ 0]^\top$ under $\mathbf{h}' = \mathbf{h} + \eta\,\mathbf{v}_\perp$ (`g23_audiosae_sarsteer_svd.py::sarsteer_orthogonal_projection`).

<div id="q-e16-08"></div>

8. **`E16-08` (Single-A800 Hook VRAM Budget and Release Gates)**: Following `r07_sarsteer_audiosae_guard_a800.py`, estimate BF16 inference weight memory (in `MiB`) for attaching an `8×`-expanded `AudioSAE` to one `d_model = 2048` Thinker layer, and specify the four bidirectional regression gates required before rollout.

<div id="cap-16"></div>

- **System-Design Capstone `CAP-16` (Joint Zero-Retrain Forward-Hook Cure for Hallucinations and Emergency Over-Refusal)**: A customer-support and emergency-hotline omni-modal voice service running BF16 inference on a single `NVIDIA A800-80GB` suffers two simultaneous production failures: (1) quiet overnight calls with AC hum trigger `11` phantom transcript hallucinations per `100` calls, and (2) generic safety alignment pushed false refusals on urgent medical calls to `14%`. Using the four-step SOP, design a **zero-retrain** joint forward-hook intervention specifying contrastive calibration sets, selective probing and causal patching for hub selection, `AudioSAE` variant and $\gamma$ bounds, `SARSteer` emergency-subspace rank $r$ calibration, VRAM/latency overhead, and bidirectional canary rollback gates.

---

## Further Reading and Primary References

1. **Speech Encoder Layer Probing and Representation Evolution**: Pasad, A. et al. (2021), *Layer-Wise Analysis of a Self-Supervised Speech Representation Model* (`arXiv:2107.04734`); Ma, Z. et al. (2025), *LoRA-Whisper SER Interpretability* (`arXiv:2509.08454`); Maghsoudi, S. et al. (2026), *Causal Subspaces in Brain-to-Speech Models* (`arXiv:2602.01247`).
2. **Multimodal Intermediate Readouts and Attention Analysis**: Krojer, B. et al. (2026), *LatentLens* (`arXiv:2602.00462`); Sun, Y. et al. (2026), *From Attention to Semantics* (`arXiv:2611.25789`).
3. **Audio Sparse Autoencoders (`AudioSAE`) and Zero-Retrain De-Hallucination**: Mariotte, T. et al. (2025), *Audio Foundation Model Sparse Autoencoders* (`arXiv:2509.24793`); Aparin, A. et al. (2026), *AudioSAE: Towards Understanding of Audio-Processing Models with Sparse AutoEncoders* (EACL 2026, `arXiv:2602.05027`); Aparin, A. et al. (2026), *Whisper Activation Steering via Sparse Autoencoders* (`arXiv:2606.07473`); Pluth, S. et al. (2026), *Whisper Sparse Autoencoders* (`arXiv:2605.12225`).
4. **Orthogonal Safety Steering (`SARSteer`) and Listen-Focus Intervention**: Lin, C.-Y. et al. (2025), *SARSteer: Safeguarding Large Audio-Language Models via Safe-Ablated Refusal Steering* (`arXiv:2510.17633`); Lin, C.-Y. & Lee, H.-y. (2026), *Steering Where to Listen* (`arXiv:2606.11400`).
