# Interfacing Audio with LLMs: Sequence Budgets, Three Paradigms, Core Metrics, and 20-Question Index

🌐 [简体中文](../chapters/00c_audio-llm-interfaces-metrics.md) ｜ **English**

> **Reading Pace**: 25 min close reading · 10 min listening and KV-cache demo · 10 min `Q1–Q20` lookup
>
> **Vol.0 Capstone Bridge**: You now have a verified zero-GPU workbench (`00a`) and clean audio I/O and spectrogram habits (`00b`). This final Vol.0 chapter bridges raw sound into Large Language Models using intuitive arithmetic and clear block diagrams—no heavy training losses or advanced math—covering the sarcasm bottleneck, the `6,000x` sequence cliff, two audio interfaces plus a 15-line KV-cache demo, three architectural routes, three core metrics, and a complete `Q1–Q20` FAQ index.

Picture a customer who just suffered a late delivery, sighs heavily, stretches every word, and says dryly: *"Sure, you really did a great job!"* Suppose a voice assistant converts that speech into text first and sends only those words to a text language model. Even a flawless `0%` word-error speech recognizer hands the model a cheerful compliment, provoking a polite *"Thank you for the kind words!"* while the customer fumes.

This failure happens because audio and text pull in opposite physical directions. Compressing sound into plain text erases pitch, sighs, pauses, and background ambience irreversibly; feeding raw microphone samples straight into a language model blows up sequence length and GPU memory by thousands of times. Almost every modern speech and omni-modal architecture exists to balance those two forces.

---

<a name="sec-1"></a>

## 1. Opening Hook: Why Two Identical Transcripts Mean Opposite Things

Lower your headphone volume and play the two Mandarin clips below back to back. Both share one exact `-18.0 dBFS` group export gain and transcribe to the **exact same characters** (meaning *"Sure, you really did a great job!"*):

- **Sincere Praise (`1.22 s`)**: [sarcasm_zh_sincere.wav](../assets/audio/v2/scenes/sarcasm_zh_sincere.wav) — brisk pacing and bright elevated pitch (median $f_0 = 302.6\ \mathrm{Hz}$), unmistakably warm praise.
- **Ironic Sarcasm (`3.14 s`)**: [sarcasm_zh_ironic.wav](../assets/audio/v2/scenes/sarcasm_zh_ironic.wav) — opens with a breathy sigh, stretches `2.58x` longer with a `360 ms` deadpan pause, and drops pitch more than an octave to **`139.1 Hz`**, flipping the meaning completely.

You can hear the exact same flip in English on *"Oh great, you really nailed it!"*: [sarcasm_en_sincere.wav](../assets/audio/v2/scenes/sarcasm_en_sincere.wav) (`1.24 s`, bright `245.4 Hz` pitch) versus [sarcasm_en_ironic.wav](../assets/audio/v2/scenes/sarcasm_en_ironic.wav) (`3.40 s`, flat `108.8 Hz` pitch with a `380 ms` pause).

![Information funnel: how text transcription strips prosody and paralinguistic cues](../figures_en/svg/svg_ch01_dpi_prosody_funnel.svg)

As shown above, once a pipeline collapses sound into plain text, speaking rate, breathy sighs, pause length, and pitch contours disappear permanently. Even a giant text-only model can only guess the literal majority meaning—if one in four remarks is sarcastic, text-only intent accuracy hits a hard ceiling of `75%` (see [Chapter 1 §1.4.3](01_problem-definition.md#sec-1-4-3) for the full information-theory proof).

Run `toy 13 --break` from your terminal to see text-only blindness next to basic acoustic cues, or expand **Sim-17** below interactively:

```bash
.venv/bin/python scripts/omni_lab.py toy 13 --break
```

Under text-only blind mode (`audio_blind`), both clips score `PRAISE +0.92`; once simple pitch and pause cues enter, the sincere clip stays at **`0.00`** sarcasm (`266.7 Hz`, `4.2%` pause share) while the ironic clip jumps to **`0.84`** (`137.9 Hz`, `18.4%` pause share).

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim17_audio_reasoning_sarcasm.html?embed=1&tab=sarcasm&lang=en" data-sim-title="Sim-17: Audio Sarcasm Reasoning and Audio-Blind Simulator">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">Interactive Micro-Simulator: Audio Sarcasm and Text-Only Blindness · Sim-17<span class="sim-embed-sub">Compare sincere vs. ironic pitch, pause, and sigh cues against a 0% WER text-only bottleneck</span></div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Expand Interactive Simulator</button>
      <a href="../assets/readme/lab/sim17_audio_reasoning_sarcasm.html?tab=sarcasm&lang=en">Open in New Window</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

---

<a name="sec-2"></a>

## 2. The `6,000x` Sequence-Length Cliff and Information Funnel

If turning speech into text loses spoken intent, why not feed raw microphone samples straight into a language model? Put sequence length, quadratic self-attention cost, and KV-cache memory side by side and the answer becomes obvious immediately.

Natural speech averages roughly `4` text tokens per second (`240` tokens per minute), whereas `24 kHz` raw audio records `24,000` samples per second (`1,440,000` points per minute)—**`6,000` times longer**. Standard self-attention compares every position against every other position (scaling with sequence length squared), while incremental decoding stores a Key and Value cache for every past step:

$$
\rho_{\mathrm{len}} = \frac{f_{\mathrm{aud}}}{f_{\mathrm{txt}}}, \qquad
\rho_{\mathrm{attn}} = \rho_{\mathrm{len}}^2, \qquad
\mathrm{VRAM}_{\mathrm{KV}} = \frac{2 \cdot L_{\mathrm{lyr}} \cdot n_{\mathrm{kv}} \cdot d_{\mathrm{head}} \cdot (D \cdot f_{\mathrm{aud}}) \cdot b_{\mathrm{kv}}}{8 \times 2^{30}}. \tag{0c-1}
$$

Here, $f_{\mathrm{aud}}$ is the audio unit rate entering the backbone (`Hz`), $f_{\mathrm{txt}}$ is the spoken text rate (`4 tok/s`), $\rho_{\mathrm{len}}$ and $\rho_{\mathrm{attn}}$ are the sequence-length and quadratic attention multiples over text, $D$ is audio duration (`s`), $L_{\mathrm{lyr}}$, $n_{\mathrm{kv}}$, $d_{\mathrm{head}}$, and $b_{\mathrm{kv}}$ are layer count, KV heads, head dimension, and KV bit-width, and $\mathrm{VRAM}_{\mathrm{KV}}$ is single-stream KV-cache memory in binary `GiB`.

![Figure 6: Modality rate-mismatch compression ladder from raw waveform to text tokens](../figures_en/fig06_ch01_rate_mismatch_ladder.png)

Evaluate Equation `(0c-1)` on **60 seconds of single-stream speech** inside a standard 7B backbone (`32` layers, `8` KV heads, head width `128`, `16-bit` cache):

| Representation of 60 s Speech | 60 s Sequence Length $S$ | Length Multiple $\rho_{\mathrm{len}}$ | Attention Multiple $\rho_{\mathrm{attn}}$ | Single-Stream 7B KV Cache | Engineering Verdict |
|---|---:|---:|---:|---:|---|
| **`24 kHz` raw waveform** | `1,440,000` | `6,000.0x` | `36,000,000.0x` | **`175.7812 GiB`** | Overflows two `80 GB` GPUs for one minute; unusable |
| **`100 Hz` Log-Mel spectrogram** | `6,000` | `25.0x` | `625.0x` | **`0.7324 GiB`** | Good for short local front-ends, still heavy for long chat |
| **`50 Hz` acoustic encoder frames** | `3,000` | `12.5x` | `156.25x` | **`0.3662 GiB`** | Common input rate for audio-understanding models |
| **`12.5 Hz` low-rate codec steps** | `750` | `3.125x` | `9.77x` | **`0.0916 GiB`** | Only `~93.8 MiB`—near text scale for long duplex chat |
| **`4 tok/s` spoken text baseline** | `240` | `1.0x` | `1.0x` | **`0.0293 GiB`** | `~30.0 MiB` reference efficiency floor |

![Figure 7: Context token explosion and memory growth across audio frame rates](../figures_en/fig07_ch01_context_token_explosion.png)

Together, this table and Figure 7 capture the entire field's central design rule: compress too aggressively into plain text and you fall into Section 1's sarcasm funnel; compress too little (raw samples or naively flattened multi-layer codebooks) and you hit the `6,000x` cliff. Compressing audio into **`12.5–50 Hz`** parallel streams keeps both spoken nuance and GPU memory manageable.

---

<a name="sec-3"></a>

## 3. Audio-to-LLM Interfaces and a 15-Line KV-Cache Demo

Strip away brand names, and nearly every modern audio language model connects **three building blocks**: an **Ear** (audio encoder and downsampling projector), a **Brain** (causal Transformer backbone with KV cache), and a **Mouth** (output head plus streaming vocoder). Connecting the Ear to the Brain comes down to two clean interface styles:

- **Interface 1 — Continuous Feature Projection**: Like giving a language model "acoustic glasses," an audio encoder turns waves into `50 Hz` or `12.5–25 Hz` continuous vectors, and a compact adapter projects them into the text embedding width so they feed straight into the backbone. This preserves rich acoustic detail (sarcasm, emotion, music, alarms) with zero quantization loss, though speaking aloud usually requires adding a dedicated speech output branch (`Vol.1 Ch04` and `Vol.2 Ch10`).
- **Interface 2 — Discrete Audio Token Streams**: A neural audio codec turns short audio slices into integer IDs from a finite acoustic vocabulary, letting sound share the backbone's next-token prediction loop alongside words. Listening and speaking share one discrete interface—ideal for native speech-to-speech and full-duplex—at the cost of multi-layer parallel scheduling to protect voice timbre and tonal pitch (`Vol.2 Ch12` and `Vol.3 Ch17`).

### Hands-On: 15-Line Pure-NumPy KV-Cache Demo

Whichever interface feeds the backbone, **KV caching** is what makes streaming speech fast. At each new audio step `t`, the model projects `q, k, v` **only once** for the brand-new frame `X[t]`, appends `k` and `v` to the cache, and dots `q` against cached history without recomputing earlier minutes of audio. Run this self-contained **15-line pure-NumPy script** with `.venv/bin/python` to verify exact numerical equivalence:

```python
import numpy as np

rng = np.random.default_rng(7)
T, d = 64, 32                               # 64 streaming steps (~5.1 s @ 12.5 Hz), head dim 32
X = rng.standard_normal((T, d))             # Projected audio + text embeddings
Wq, Wk, Wv = (rng.standard_normal((d, d)) / np.sqrt(d) for _ in range(3))
K_cache, V_cache, outs_cached = [], [], []
for t in range(T):                          # Incremental causal decode: project ONLY new step t
    q, k, v = X[t] @ Wq, X[t] @ Wk, X[t] @ Wv
    K_cache.append(k); V_cache.append(v)
    scores = (np.stack(K_cache) @ q) / np.sqrt(d)
    w = np.exp(scores - scores.max()); w /= w.sum()
    outs_cached.append(w @ np.stack(V_cache))
S = (X @ Wq) @ (X @ Wk).T / np.sqrt(d) + np.triu(np.full((T, T), -1e9), k=1)
W_full = np.exp(S - S.max(axis=1, keepdims=True)); W_full /= W_full.sum(axis=1, keepdims=True)
print("Max diff vs full causal recompute:", float(np.max(np.abs(np.stack(outs_cached) - W_full @ (X @ Wv)))))
```

The printed difference stays below $10^{-12}$, proving that incremental caching matches full causal recomputation exactly while cutting per-step work from $O(t^2)$ down to $O(t)$. Subtracting `scores.max()` before `np.exp(...)` keeps Softmax identical mathematically while preventing `NaN` overflow in half precision.

---

<a name="sec-4"></a>

## 4. Three Architectural Routes and the "Voice Tax"

In production, those two interfaces grow into **three distinct architectural routes**. None wins every scenario—smart selection matches each route's strengths and trade-offs to your product.

| Architectural Route | Typical Signal Chain | Tone and Ambience Fidelity | First-Audio Delay and Duplex | Best-Fit Applications |
|---|---|---|---|---|
| **Route 1 · Streaming Cascade** (classic and optimized) | Speech Recognition -> Text LLM -> Streaming TTS | Low: plain text strips sarcasm, sighs, and background sound | `1,150 ms` classic; `370–410 ms` optimized speculative cascade | Modular, auditable, zero text-reasoning loss; ideal for banking desks, strict tool calls, and compliance |
| **Route 2 · Audio-Understanding LLM** (audio in, text out) | Audio Encoder + Adapter -> LLM -> Text (optional TTS) | High: reads continuous acoustics directly for emotion, sarcasm, and soundscapes | Fast QA/transcription; half-duplex if paired with external TTS | Meeting intelligence, sentiment auditing, long-audio QA, and multimodal search |
| **Route 3 · Native End-to-End Omni / Full-Duplex** | Dual-stream audio -> Unified multimodal backbone -> Live audio + text out | Highest: preserves prosody end-to-end and generates natural laughs and pauses | `~320 ms` with network; native backchannel hold and `150 ms` barge-in yield | Highest training and serving complexity; ideal for voice companions, language coaches, and hands-free agents |

![End-to-end Voice-to-Voice latency waterfall comparing cascade and full-duplex routes](../figures_en/svg/svg_ch01_v2v_waterfall.svg)

The waterfall above shows why native full-duplex feels like a real phone call: instead of waiting for each serial stage to finish before starting the next, listening and speaking run together on one clock. Yet native voice models introduce a subtle challenge known as the **"Voice Tax"**: ask the exact same logic, math, or tool-calling question out loud instead of typing it, and accuracy often drops noticeably.

![Figure 8: Voice Tax reasoning gap comparing equivalent text vs. spoken prompts](../figures_en/fig08_ch01_voice_tax_gap.png)

As Figure 8 illustrates, the Voice Tax stems from three structural pressures: spoken sequences stay `3–12x` longer than text and dilute attention, acoustic-to-semantic projection loses subtle numeric precision, and unbalanced audio training can crowd out text reasoning. Weigh prosody and low latency against text accuracy honestly: choose Route 1 (or a decoupled dual-brain design) for strict enterprise tool calling, Route 2 for deep acoustic analysis, and Route 3 for natural live conversation.

---

<a name="sec-5"></a>

## 5. Three Starter Metrics: WER/CER, TTFA, and Hop-Normalized RTF

Before reading benchmark tables in Vol.5, lock down three core metrics—and the exact measurement trap hidden inside each one.

### Metric 1: WER / CER (Word or Character Error Rate) — Transcription Accuracy

Speech recognition accuracy aligns model output against a human reference transcript and counts word (or character) substitutions $S_{\mathrm{sub}}$, deletions $D_{\mathrm{del}}$, and insertions $I_{\mathrm{ins}}$ divided by reference length $N_{\mathrm{ref}}$:

$$
\mathrm{WER} = \frac{S_{\mathrm{sub}} + D_{\mathrm{del}} + I_{\mathrm{ins}}}{N_{\mathrm{ref}}} \times 100\%. \tag{0c-2}
$$

Here, $S_{\mathrm{sub}}$, $D_{\mathrm{del}}$, and $I_{\mathrm{ins}}$ count substitutions, deletions, and insertions, and $N_{\mathrm{ref}}$ is the total reference word count (use Character Error Rate `CER` for unspaced scripts like Chinese). Check a quick 5-word example: if the reference is `"please cancel order forty two"` (`5` words) and an unnormalized system outputs `"Please, cancel order 42."`, punctuation and digit formatting alone trigger `3 / 5 = 60%` WER, whereas normalizing lowercase and digits drops the exact same output to `0%`! Note also that looping hallucinations can push WER above `100%`. Always freeze one identical text normalizer across models (explore this live in [Sim-12](../assets/readme/lab/sim12_wer_cer_mer_diff.html?lang=en) and `omni_lab.py toy 14`).

### Metric 2: TTFA (Time to First Audio) — Responsiveness

In voice dialogue, users care most about **how many milliseconds of silence pass after they stop speaking before the first audible reply reaches the speaker**—known as **Time to First Audio (`TTFA`)**:

$$
\mathrm{TTFA} = t_{\mathrm{audio\_out,1}} - t_{\mathrm{user\_end}} = L_{\mathrm{net,up}} + L_{\mathrm{eot}} + L_{\mathrm{enc}} + L_{\mathrm{llm,1}} + L_{\mathrm{voc,1}} + L_{\mathrm{net,down}}. \tag{0c-3}
$$

Here, $t_{\mathrm{user\_end}}$ marks the end of user speech, $t_{\mathrm{audio\_out,1}}$ marks the first playable audio frame at the speaker, and the six terms sum uplink network ($L_{\mathrm{net,up}}$), endpoint wait ($L_{\mathrm{eot}}$), audio encoding ($L_{\mathrm{enc}}$), first backbone token ($L_{\mathrm{llm,1}}$), first vocoder chunk ($L_{\mathrm{voc,1}}$), and downlink jitter buffer ($L_{\mathrm{net,down}}$). Always track **median (`P50`) and 95th percentile (`P95`)** together—a `350 ms` average with occasional `1.8 s` stalls still feels broken.

### Metric 3: Hop-Normalized RTF (Streaming Real-Time Factor) — Smooth Playback

Once audio begins playing, the model must keep producing new audio faster than wall-clock playback (`RTF < 1.0`, ideally `<= 0.7` in production) or playback will stutter. When a streaming model reads an overlapping context window $D_{\mathrm{win}}$ (say `320 ms`) but emits only one new hop $D_{\mathrm{hop}}$ (say `80 ms`) per step, you **must divide step compute time $T_{\mathrm{step}}$ by the new hop $D_{\mathrm{hop}}$, never the full window $D_{\mathrm{win}}$**:

$$
\mathrm{RTF}_{\mathrm{stream}} = \frac{T_{\mathrm{step}}}{D_{\mathrm{hop}}}. \tag{0c-4}
$$

Here, $T_{\mathrm{step}}$ is wall-clock compute time per streaming step (`ms`), and $D_{\mathrm{hop}}$ is the newly emitted audio duration per step (`ms`). Run one wake-up calculation: if $T_{\mathrm{step}} = 100\ \mathrm{ms}$, $D_{\mathrm{win}} = 320\ \mathrm{ms}$, and $D_{\mathrm{hop}} = 80\ \mathrm{ms}$, true speed is $\mathrm{RTF}_{\mathrm{stream}} = 100 / 80 = \mathbf{1.25} > 1$ (guaranteed stutter within seconds!). Dividing mistakenly by `320 ms` reports `0.31`—hiding a `4x` speed error until launch day.

### Reading All Three Metrics Together

| Common Illusion | Single Metric Looks Great | Truth Once All Three Are Shown | Proper Engineering Fix |
|---|---|---|---|
| **Spotless transcripts, awkward stalls** | `CER = 1.8%` | Buffers `2.0 s` full utterances; `TTFA = 1,400 ms` | Switch to streaming incremental decoding and track P95 TTFA |
| **Snappy start, mid-sentence stutter** | `TTFA = 280 ms` | Under load, $\mathrm{RTF}_{\mathrm{stream}} = 1.18 > 1$ | Cap concurrency so peak $\mathrm{RTF}_{\mathrm{stream}} \le 0.7$ |
| **Fast and accurate, wrong intent** | `CER = 2.0%`, `RTF = 0.25` | Cascade stripped sarcasm, or heavy Voice Tax | Add prosody listening checks and matched text-vs-speech evals |

Always report **accuracy (`WER/CER`), responsiveness (`TTFA P50/P95`), hop-normalized `RTF`, and exact hardware plus stream count** as one inseparable bundle (the full eight-element protocol and four audio evaluation red lines live in `Vol.5 Ch31`).

![Figure 141: Six-layer audio and voice-system triage map](../figures_en/fig141_concept_six_layer_triage_map.png)

Use the six-layer map above to narrow down any live voice failure from capture front-end through serving and evaluation, then jump straight to the matching entry in the 20-question index below.

---

<a name="sec-6"></a>

## 6. Beginner FAQ Quick Index (`Q1–Q20`)

Bookmark this twenty-question map as your Vol.0 quick reference. Every entry delivers the direct answer immediately and points straight to its deeper home volume.

### Block A (`Q1–Q5`): Sound Physics, Formats, and Front-End Troubleshooting

| # | Frequent Beginner Question | Plain-English Answer | Home Reference |
|---|---|---|---|
| **`Q1`** | Why is `16 kHz` enough for clear speech while music uses `48 kHz`? | Sampling rate caps frequency at $f_s / 2$: `16 kHz` (`8 kHz` ceiling) covers crisp speech sibilants, while musical harmonics and room air extend past `15–20 kHz`. | [00b §1](00b_sound-io-and-spectrograms.md#sec-1) · `Vol.1 Ch02` |
| **`Q2`** | Can I downsample `48 kHz` to `16 kHz` using Python slice `x[::3]`? | No; skipping anti-aliasing filtering folds energy above `8 kHz` into irreversible metallic low tones. Always use a proper resampler. | [00b §1](00b_sound-io-and-spectrograms.md#sec-1) · `toy 01` |
| **`Q3`** | Why does a clean phone recording suddenly crackle after mixing noise? | Speech plosives spike `9–15 dB` above average loudness; mixing or `int16` addition pushes peaks past `1.0` into flat-top hard clipping. Leave headroom and mix in `float32`. | [00b §1–2](00b_sound-io-and-spectrograms.md#sec-2) · `rb_t0_08` |
| **`Q4`** | Why do different Python libraries return opposite array shapes? | `soundfile` and `scipy` use `(N, C)` (time first) while `torchaudio` returns `(C, N)` (channels first). Check shapes and transpose explicitly with `.T`. | [00b §2](00b_sound-io-and-spectrograms.md#sec-2) · [App. A](38_appendix-symbols-math.md) |
| **`Q5`** | Why do speech front-ends default to a `25 ms` window and `10 ms` hop? | `25 ms` balances clear vowel pitch harmonics against crisp consonant attacks, and a `10 ms` hop (`100 Hz`) tracks fast syllables smoothly. | [00b §5](00b_sound-io-and-spectrograms.md#sec-5) · `Vol.1 Ch02` |

### Block B (`Q6–Q10`): Interfacing Audio with LLMs, Sarcasm, and Voice Tax

| # | Frequent Beginner Question | Plain-English Answer | Home Reference |
|---|---|---|---|
| **`Q6`** | Why can we not feed raw `.wav` samples directly into an LLM? | `24 kHz` raw audio has `24,000` samples/second (`6,000x` longer than text), costing `175.8 GiB` of KV cache per minute on a 7B model; compression to `12.5–50 Hz` is mandatory. | [00c §2](#sec-2) · [Ch. 1](01_problem-definition.md) |
| **`Q7`** | If speech recognition hits `0%` word error, why do we still need audio LLMs? | Plain text permanently erases pitch, sighs, pauses, and background sound—making same-word sarcasm and spoken emotion unsolvable from text alone. | [00c §1](#sec-1) · `Vol.2 Ch10–Ch11` |
| **`Q8`** | What is the "Voice Tax," and why does speaking lower reasoning accuracy? | Longer acoustic sequences, projection loss, and unbalanced audio training reduce reasoning accuracy compared with asking the exact same question in text. | [Ch. 1](01_problem-definition.md) · `Vol.4 Ch25` |
| **`Q9`** | Is a lower audio frame rate (such as `12.5 Hz`) always better? | Lower rates slash memory and compute, yet lengthen per-frame buffering and make fine voice timbre and pitch harder to reconstruct—a classic delay-fidelity trade-off. | [00a §2](00a_quickstart.md#sec-2) · [Vol.3 Ch17](17_pluggable-speech-output-codecs.md) |
| **`Q10`** | Why do some synthetic voices sound clear word-for-word yet flatten Mandarin four tones? | Overly aggressive low-bitrate compression or text-heavy tokens quantize smooth $f_0$ pitch curves into flat steps; preserving pitch cues and running four-tone probes fixes this. | [00a §1](00a_quickstart.md#sec-1) · [Vol.3 Ch17](17_pluggable-speech-output-codecs.md) |

### Block C (`Q11–Q15`): Live Dialogue, Full-Duplex Barge-In, and Latency

| # | Frequent Beginner Question | Plain-English Answer | Home Reference |
|---|---|---|---|
| **`Q11`** | Have native full-duplex models completely replaced cascade pipelines? | No; optimized streaming cascades reach `370–410 ms`, stay easy to audit and swap, and remain the pragmatic workhorse for high-compliance apps. | [00c §4](#sec-4) · `Vol.3 Ch19` |
| **`Q12`** | Why do assistants interrupt my thinking pauses or stop when I say *"uh-huh"*? | Energy-only silence detectors cannot tell pauses, polite backchannels, and real cut-ins apart; good duplex controllers combine timing and semantics to yield in `150 ms` only on real barge-in. | `Vol.3 Ch18` · [Lab 4](../assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en) |
| **`Q13`** | Why does a speakerphone assistant accidentally interrupt itself? | Sound from the speaker loops back into the microphone; without effective Acoustic Echo Cancellation (`AEC`), the assistant mistakes its own voice for user barge-in. | `Vol.1 Ch03` · `Vol.3 Ch18–Ch19` |
| **`Q14`** | Why does a model with offline `RTF = 0.3` still stutter in live streaming? | Reports often divide step time by the full overlap window instead of the new hop $D_{\mathrm{hop}}$, hiding a `3–4x` slowdown—or ignore concurrency queuing and network jitter. | [00c §5](#sec-5) · [Vol.3 Ch22](22_streaming-serving-quant-rollback.md) |
| **`Q15`** | Why does standard `4-bit` (`INT4`) quantization add metallic buzz to speech output? | Backbone weights tolerate quantization well, but waveform vocoder output layers are ultra-sensitive to rounding noise; mixed-precision protection restores crisp highs. | [00a §1](00a_quickstart.md#sec-1) · [Vol.3 Ch22](22_streaming-serving-quant-rollback.md) |

### Block D (`Q16–Q20`): Hardware Sizing, Evaluation Traps, and Licensing

| # | Frequent Beginner Question | Plain-English Answer | Home Reference |
|---|---|---|---|
| **`Q16`** | Can I finish the core tutorial on an ordinary CPU laptop without a GPU? | Yes; every zero-GPU kernel, micro-toy, and offline browser tool runs in seconds on CPU. You only need a GPU later for multi-billion fine-tuning or load tests. | [00a §3](00a_quickstart.md#sec-3) · [00 Overview](00_overview.md) |
| **`Q17`** | Why does a nominal `24 GB` GPU run out of memory loading `22 GiB` of weights? | Box labels often use decimal GB (`24 GB ≈ 22.35 GiB`), and live inference still needs room for KV cache, audio activations, and `~20%` runtime overhead. | [00a §3](00a_quickstart.md#sec-3) · [Vol.3 Ch22](22_streaming-serving-quant-rollback.md) |
| **`Q18`** | If Paper A reports `MOS 4.3` and Paper B reports `MOS 4.1`, is A strictly better? | No; separate listener panels, anchors, and headphones shift absolute MOS scores. Only matched-panel blind tests or relative comparisons are valid. | `Vol.5 Ch31` |
| **`Q19`** | Can automatic quality scores (`UTMOS` or LLM judges) replace human blind listening? | No; proxy metrics are great for fast triage, yet they miss subtle sibilant rasp, tone flattening, and looping artifacts. Always pair them with human checks before launch. | `Vol.5 Ch31` |
| **`Q20`** | If open weights are freely downloadable online, can I use them commercially? | Not automatically; audio releases span four separate layers—code, model weights, training data, and runtime dependencies—and every layer must be checked before commercial use. | `Vol.4 Ch28` · [`quarterly-selection_EN.md`](../ecosystem/quarterly-selection_EN.md) |

### Vol.0 Wrap-Up: Stepping Into Vol.1

You have now finished all four chapters of **Vol.0** with four durable tools in hand. You now hold a nine-volume map with skippable paths (`00_overview`), a verified zero-GPU workbench with four binary-GiB VRAM formulas (`00a`), twelve real-source listening anchors with a six-point failure checklist (`00b`), and audio-LLM interfaces, a 15-line KV-cache demo, three starter metrics, and the `Q1–Q20` index (`00c`).

Follow your chosen track into **Vol.1 (Perception and ASR)**: open [Chapter 1: Problem Definition, Rate Mismatch, and Six Paradigms](01_problem-definition.md) to build the complete system framework, then move into `Vol.1 Ch02` for digital audio physics, clock drift, and classical time-frequency features.

---

> Previous: [00b Sound Physics, Audio I/O Conventions, Spectrogram Reading, and Six Common Failure Checks](00b_sound-io-and-spectrograms.md) | Next: [Chapter 1: Problem Definition, Rate Mismatch and Six Paradigms](01_problem-definition.md)
