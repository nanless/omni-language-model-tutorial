# Chapter 7 · Flagship ASR Architectures and Frontier Evolution

🌐 [简体中文](../chapters/07_flagship-asr-architectures.md) ｜ **English**

> **Estimated Reading Time**: **50–60 minutes** for a full close read from first principles. Engineers who already know CTC, RNN-T, TDT, and basic attention can scan the "3-Second Skeleton Anchor Cards" and real config breakdowns to map model selection in **25 minutes**.
>
> **Prerequisites and Hands-On Entry**: This chapter builds directly on the core ASR algorithms in Chapter 6—CTC path collapsing, RNN-T and TDT lattices, and hybrid decoding—and dissects real open-weight production systems layer by layer. You can verify all six original factory config specimens offline via [`CONFIGS_MANIFEST.json`](../assets/configs/specimens/CONFIGS_MANIFEST.json) in `assets/configs/specimens/`, and explore CTC, RNN-T, and TDT frame-skipping trade-offs in §7.5 using the interactive simulator [`sim04_ctc_rnnt_lattice.html?embed=1&tab=rnnt&lang=en`](../assets/readme/lab/sim04_ctc_rnnt_lattice.html?embed=1&tab=rnnt&lang=en).

Even after mastering the equations of CTC, RNN-T, TDT, and attention encoder-decoders (AED), engineers hit a sharp puzzle on their first real deployment. All of these systems are labeled "open-source ASR," yet on a single H200 GPU `Whisper-large-v3` runs offline at `471×` real time, `Parakeet-TDT-0.6B-v3` reaches `14,320×`, and `IBM Granite-Speech-5.0-470M-TurboCTC` hits `21,435×`. Meanwhile, `FireRedASR2S` and `Qwen3-ASR` dominate Mandarin and regional dialects, whereas `Voxtral-Mini-4B-Realtime` shifts live streaming latency across `240 ms`, `480 ms`, and `960 ms` without retraining.

The answers do not hide inside abstract marketing claims. They live in each model's temporal downsampling factor, attention receptive field, multi-stage training recipe, inference latency circuit, and exact `config.json` fields. This chapter uses a structured **6-step flagship deep dive** for anchor models paired with **1-line skeleton anchor cards plus key deltas** for sibling systems. Across four architectural families, we dissect ten flagship and frontier ASR models, then distill a timeless 12-field comparison card and engineering decision tree.

> **Benchmark Protocol Isolation (Never Mix Leaderboards)**: Public English Open ASR scores in this chapter strictly separate three distinct protocols. First, **Legacy 8-Set** runs on a single A100 across AMI, Earnings22, GigaSpeech, LibriSpeech clean/other, SPGISpeech, TED-LIUM v3, and VoxPopuli. Second, **Paper 7-Set / 7-Set without TED-LIUM** reflects independent paper or mid-cycle snapshots. Third, **Revised 9-Set (with URGENT24 noisy track)** runs on a single H200 across 7 public sets plus 2 private sets with far heavier noise. Mandarin 4-Set numbers consistently average CER across AISHELL-1, AISHELL-2 iOS, WenetSpeech-net, and WenetSpeech-meeting.

---

<a name="sec-7-1"></a>

## 7.1 Evolution Map of Modern ASR: Four Routes and Shifting Bottlenecks

Modern speech recognition architectures did not replace one another along a single straight line. Instead, they repeatedly negotiate three physical tensions: compressing acoustic frame rates without losing phonetic resolution, balancing autoregressive semantic correction against low streaming latency, and trading massive weakly supervised generality against domain-specific accuracy.

Raw `16 kHz` audio converted with a `10 ms` hop produces `100` log-Mel frames per second. Feeding a `30 s` clip (`3,000` frames) directly into dozens of global self-attention layers blows up both compute and memory. Nearly every modern flagship therefore places a `2×`, `4×`, `6×`, or `8×` convolutional or frame-stacking subsampler up front, lowering encoder frame rates to `50 Hz`, `25 Hz`, `16.7 Hz`, or `12.5 Hz`.

![Figure 7-1 Evolution map of modern ASR across four routes: AED, TDT, non-autoregressive TurboCTC, and strictly causal LLM-ASR](../figures_en/svg/svg_v3_v1_08_flagship_asr_evolution.svg)

*Figure 7-1 traces four mainlines of modern speech recognition: encoder-decoder multitask protocols at the top, industrial fast streaming via FastConformer and TDT above center, parallel non-autoregressive SAN-M and Pyramidal Conformer CTC below center, and LLM-integrated ASR at the bottom.*

From first principles of throughput and latency, total inference time for an utterance of duration $D_{\mathrm{audio}}$ seconds yielding $U$ output tokens splits into encoder forward time plus sequential decoder steps. The step count $N_{\mathrm{dec}}$ governs the throughput ceiling:

$$
T_{\mathrm{infer}}(D_{\mathrm{audio}}, U) = T_{\mathrm{enc}}\!\left(\frac{f_{\mathrm{mel}}\, D_{\mathrm{audio}}}{r_{\mathrm{sub}}}\right) + \sum_{u=1}^{N_{\mathrm{dec}}} T_{\mathrm{step}}(u), \qquad
\mathrm{RTFx} = \frac{D_{\mathrm{audio}}}{T_{\mathrm{infer}}(D_{\mathrm{audio}}, U)} \tag{7-1}
$$

Here, $f_{\mathrm{mel}} = 100\ \mathrm{Hz}$ is the standard `10 ms` Mel frame rate, and $r_{\mathrm{sub}}$ is the combined encoder subsampling ratio—`2` in `Whisper`, `8` in `FastConformer` and `AuT`, and `6` in `SenseVoice` LFR. $T_{\mathrm{enc}}(\cdot)$ is encoder runtime on the downsampled frame count, $T_{\mathrm{step}}(u)$ is the latency of autoregressive step $u$, and $N_{\mathrm{dec}}$ is total decoder steps executed.

Equation `(7-1)` exposes the mathematical split among the four families immediately. Non-autoregressive CTC models such as `SenseVoice` and `Granite-Speech-5.0-470M-TurboCTC` remove the serial decoding loop entirely so $N_{\mathrm{dec}} = 1$, projecting the whole utterance in parallel and pushing $\mathrm{RTFx}$ past ten thousand. Frame-skipping transducers like `Parakeet-TDT` compress `10 s` of audio to `125` frames via `8×` subsampling, leap across frames with a duration head to cut $N_{\mathrm{dec}}$ to roughly `30%–40%` of classic RNN-T, and keep $T_{\mathrm{step}}$ tiny with a 2-layer prediction network.

By contrast, AED and LLM-ASR systems run `4` to `32+` Transformer decoder layers, performing serial matrix multiplications and KV-cache reads for every subword. Even with a `12.5 Hz` encoder, $N_{\mathrm{dec}} = U$ creates a memory-bandwidth wall at high batch sizes. Engineering teams responded in three ways: pruning decoders from `32` layers down to `4` in `Whisper-large-v3-turbo`, pairing compact `0.6B / 1.7B` backbones with dynamic attention windows in `Qwen3-ASR`, and combining strictly causal sliding-window encoders with delay-conditioned normalization in `Voxtral-Mini-4B-Realtime`.

| Architectural Route | Representative Models | Post-Encoder Rate and Subsampling | Decoder Steps $N_{\mathrm{dec}}$ and Parallelism | Silence Hallucination Risk | Primary Engineering Battlefield |
|---|---|---|---|---|---|
| **1. Encoder-Decoder (AED)** | Whisper-v3 / v3-Turbo, Canary-1B-v2, Cohere Transcribe 2.0 | `50 Hz` (`2×`) or `12.5 Hz` (`8×`) | Serial $U$ steps with global cross-attention | Moderate–high (requires VAD and fallback gates) | Multilingual offline dictation, punctuation/casing, speech translation |
| **2. Streaming Transducer (RNN-T / TDT)** | Parakeet-TDT-0.6B-v3 | `12.5 Hz` (`8×`) | Frame-synchronous skipping, far fewer than $T+U$ | Very low (monotonic emission constraint) | Industrial low-latency streaming, high-throughput batch, native word timestamps |
| **3. Non-Autoregressive Ultra-Fast (NAR / CTC)** | SenseVoice, IBM Granite-Speech-5.0-470M-TurboCTC | `16.7 Hz` (LFR `6×`) or `12.5 Hz` (pyramid `8×`) | $N_{\mathrm{dec}} = 1$ (single-pass full-utterance parallel) | Very low (no autoregressive loop) | Ultra-fast batch jobs, 10 ms-class multitask tags, lowest serving cost |
| **4. LLM-Integrated ASR (LLM-ASR)** | Qwen3-ASR, FireRedASR2-LLM, Voxtral-Realtime, Canary-Qwen-2.5B | `12.5 Hz` (`8×`) or `16.7–25 Hz` | Serial $U$ steps (LLM decoding with KV reuse) | Moderate–high (depends on VAD or strict causal alignment) | Dialects, singing, hotwords, long-context disambiguation, live voice agents |

With this roadmap clear, we now walk through each family in detail, turning high-level paradigms into concrete tensor shapes, training stages, latency circuits, and verified config fields.

---

<a name="sec-7-2"></a>

## 7.2 Multilingual Weak-Supervision Benchmark: Whisper (Large-v3 and v3-Turbo)

In open-source speech recognition, `Whisper` (`arXiv:2212.04356`, **MIT** code and weights) served as the great protocol unifier. Before Whisper, multilingual pipelines chained five separate models for language ID, voice activity detection, transcription, punctuation restoration, and speech translation. Whisper proved that with enough weakly supervised audio-text pairs, a standard Transformer encoder-decoder guided by special control tokens can unify all of these tasks inside one weight set.

![Figure 7-2 Whisper multitask encoder-decoder framework and special control token protocol (PF-01)](../figures/papers/tier1/PF-01.png)

*Figure 7-2 from OpenAI's official repository (PF-01, Radford et al., MIT) shows how Whisper feeds 30 s log-Mel spectrograms into a convolutional stem and bidirectional Transformer encoder, while the decoder sequences `<|startoftranscript|>`, language, task, and timestamp tokens for transcription, translation, and silence detection.*

<a name="sec-7-2-1"></a>

### 7.2.1 Six-Step Flagship Deep Dive: Whisper-large-v3 and v3-Turbo

**Step 1: Input and Encoding Flow (Fixed 30 s Window and 50 Hz Bidirectional Representation).** Whisper resamples every waveform to `16 kHz` and extracts `25 ms` window, `10 ms` hop log-Mel features (`80` bins in `large-v1/v2`, upgraded to `128` bins in `large-v3` and `v3-Turbo` to preserve fine high-frequency consonants and harmonics). Whether a clip lasts `2 s` or `30 s`, the frontend zero-pads or truncates it to a fixed `3,000`-frame tensor `(B, 128, 3000)`. Two 1D convolutions (stride `1` then stride `2`, kernel `3`, GELU) halve length to `1,500` frames (`50 Hz`, `20 ms/frame`), add sinusoidal positions, and feed a `32`-layer Pre-LN bidirectional Transformer encoder (`d_model = 1280`, `20` heads, FFN `5120`, `~637M` parameters). Notably, Whisper uses pure Transformer layers with no Conformer depthwise convolutions.

**Step 2: Multitask Control Token Protocol.** Whisper's elegance lies in deterministic header slots rather than exotic layers. Decoding starts with `<|startoftranscript|>` (ID `50258`), followed by a language tag (one of 99 languages such as `<|zh|>` or `<|en|>`), a task tag (`<|transcribe|>` or `<|translate|>` into English), and a timestamp flag (`<|notimestamps|>` or interleaved `20 ms` tokens `<|0.00|>`–`<|30.00|>`). If no one speaks inside the `30 s` window, the target directly predicts `<|nospeech|>`, unifying silence rejection inside the same vocabulary.

**Step 3: Training Stages and v3-Turbo Pruning Distillation.** First-generation Whisper trained on `680,000` hours of weakly supervised web audio. `large-v3` expanded training to roughly `1M` hours of weak labels plus `4M` hours of `large-v2` pseudo-labels, bumped Mel features to `128` bins, and added Cantonese for `100` language slots (`vocab_size = 51,866`). However, running `32` encoder plus `32` decoder layers (`1.55B` total parameters) makes per-token latency steep. `Whisper-large-v3-turbo` (`809M` total) applied a crisp engineering cut: **keep the entire `32`-layer encoder intact and prune the decoder from `32` layers down to `4`**, initializing those `4` layers uniformly from the teacher and fine-tuning for `2` epochs on the same multilingual corpus. Because the `32`-layer encoder already extracts clean acoustics, `4` decoder layers preserve near-parity on English transcription (Legacy 8-Set average WER shifts only from `7.44%` to `7.83%`) while slashing autoregressive step cost.

**Step 4: Streaming Circuit, Seek Window, and Three Anti-Hallucination Gates.** Native Whisper encodes a fixed `30 s` bidirectional window and is **not a strictly causal streaming model**. On audio longer than `30 s`, the official pipeline tracks a `seek` cursor in `10 ms` Mel frames, advancing up to `3,000` frames per step. After decoding a window, `seek` jumps to the last paired end timestamp; if none appears, it hard-advances `3,000` frames and risks slicing a word in half across the boundary. To stop weak-supervision looping on silence, music, or heavy noise, Whisper wraps decoding in three priority-ordered, mutually exclusive quality gates matching [Chapter 6 §6.5.2](06_streaming-asr-core-algorithms.md#sec-6-5-2) Equation `(6-12)` and `codes/kernels/g13_whisper_seek_window.py::evaluate_three_gates`:

$$
\mathrm{Action}(w) = \begin{cases}
\mathrm{skip\text{-}silence}, & p_{\mathrm{no\_speech}}(w) > 0.6 \;\wedge\; \mathrm{avg\_lp}(\mathbf{y}_w) < -1.0, \\
\mathrm{fallback\text{-}temp}, & \mathrm{CR}_{\mathrm{zlib}}(\mathbf{y}_w) > 2.4 \;\vee\; \mathrm{avg\_lp}(\mathbf{y}_w) < -1.0, \\
\mathrm{accept}, & \text{otherwise}
\end{cases} \tag{7-2}
$$

Here, $\mathrm{CR}_{\mathrm{zlib}}(\mathbf{y}_w)$ is the UTF-8 byte length of window $w$'s hypothesis divided by its `zlib`-compressed size, which spikes past `2.4` during repetitive loops. The quantity $\mathrm{avg\_lp}(\mathbf{y}_w)$ is mean token log-probability across the window (below `-1.0` signals low confidence), and $p_{\mathrm{no\_speech}}(w)$ is the first-step probability of `<|nospeech|>`.

Pay close attention to the **priority exclusivity** between the first two branches. When $p_{\mathrm{no\_speech}}(w) > 0.6 \land \mathrm{avg\_lp}(\mathbf{y}_w) < -1.0$, the circuit chooses `skip-silence` immediately and **does not trigger temperature fallback**. Only when the silence branch does not fire—and either $\mathrm{CR}_{\mathrm{zlib}}(\mathbf{y}_w) > 2.4$ or $\mathrm{avg\_lp}(\mathbf{y}_w) < -1.0$ holds—does `fallback-temp` rerun decoding up the temperature ladder $T_{\mathrm{temp}} \in \{0.0, 0.2, 0.4, 0.6, 0.8, 1.0\}$. Note also that pruning `v3-Turbo` to `4` decoder layers weakens cross-lingual reordering, so both official docs and field tests recommend `v3-Turbo` strictly for same-language transcription rather than translation.

**Step 5: Real Configuration Field Breakdown.** Inspecting the repository's factory specimen [`03_whisper_large_v3_turbo_config.json`](../assets/configs/specimens/03_whisper_large_v3_turbo_config.json) confirms every architectural number directly inside the inference config:

```json
{
  "architectures": ["WhisperForConditionalGeneration"],
  "num_mel_bins": 128,
  "max_source_positions": 1500,
  "max_target_positions": 448,
  "d_model": 1280,
  "encoder_layers": 32,
  "decoder_layers": 4,
  "encoder_attention_heads": 20,
  "decoder_attention_heads": 20,
  "encoder_ffn_dim": 5120,
  "decoder_ffn_dim": 5120,
  "decoder_start_token_id": 50258,
  "begin_suppress_tokens": [220, 50256],
  "median_filter_width": 7,
  "vocab_size": 51866
}
```

These `15` fields govern every Whisper tuning decision. `num_mel_bins: 128` warns against reusing legacy `80`-bin feature extractors, while `max_source_positions: 1500` hard-locks the static `30 s × 50 Hz` positional table so `45 s` clips cannot enter directly. `max_target_positions: 448` caps output per window at `448` tokens, causing abrupt truncation on rapid speech or dense CJK text. `encoder_layers: 32` paired with `decoder_layers: 4` captures the asymmetric `v3-Turbo` skeleton, and `median_filter_width: 7` smooths cross-attention weights for DTW word-timestamp extraction.

**Step 6: Falsifiable Failure Boundaries.** Whisper exposes three reproducible hard limits. First, **short-utterance waste and silence hallucination** hurt efficiency and reliability. Even a `2 s` command pads out to `30 s` (`1,500` frames) of full encoder attention, and `> 10 s` of un-gated steady noise readily triggers training-caption boilerplate like *"Please like and subscribe."* Second, **far-field Mandarin weakness** remains large: on the Mandarin 4-Set protocol, `Whisper-large-v3` averages `9.86%` CER—with `18.87%` on far-field WenetSpeech-meeting—trailing Mandarin-specialized models by a wide margin. Third, **non-streaming design and 448-token truncation** require external wrappers such as `faster-whisper` with VAD slicing and LCP stabilization (covered in Chapter 8).

> **Bundled 3-Clip Listening Panel: Clean Speech, 5 dB Babble, and Silence-Hallucination Trigger (Shared Export Gain `1.005`; Lower Volume Before Playback)**

| Bundled Audio Track (`16 kHz` WAV) | Duration | RMS (dBFS) | Acoustic Setup and Whisper Gate Focus |
|---|---:|---:|---|
| [ch05_clean_speech_sim.wav](../codes/chapters/ch05/audio/ch05_clean_speech_sim.wav) | `2.56 s` | `-17.10` | Clean real English male anchor (`en_male_clean.wav`); passes `accept` cleanly |
| [ch05_noisy_snr5_sim.wav](../codes/chapters/ch05/audio/ch05_noisy_snr5_sim.wav) | `2.56 s` | `-15.89` | Same speech mixed with real cafe babble (`5.0 dB` clip SNR); lowers `avg_lp` toward `fallback-temp` |
| [ch05_silence_halluc_trigger.wav](../codes/chapters/ch05/audio/ch05_silence_halluc_trigger.wav) | `2.56 s` | `-20.84` | `0.48 s` speech followed by `2.00 s` room floor (`-46.69 dBFS` tail); stress-tests silence skipping and loop guards |

---

<a name="sec-7-3"></a>

## 7.3 Industrial Ultra-Fast Streaming and Non-Autoregressive Routes: Parakeet-TDT, SenseVoice, and Granite TurboCTC

Most production lines do not need a `1.5B+` general autoregressive model composing text token by token. Contact-center QA, live captions, meeting archives, and edge voice controls care about three hard numbers: how many audio hours one GPU clears per second, whether first-token latency holds within a few hundred milliseconds, and whether long pauses stay completely hallucination-free. Industry converged on two high-speed paths: **frame-skipping transducers** led by NVIDIA `FastConformer + TDT`, and **single-pass non-autoregressive CTC** led by `SenseVoice` and `IBM Granite-Speech-5.0-470M-TurboCTC`.

<a name="sec-7-3-1"></a>

### 7.3.1 Six-Step Flagship Deep Dive: Parakeet-TDT-0.6B-v3 and Sibling Canary-1B-v2

NVIDIA NeMo released `Parakeet-TDT-0.6B-v3` and `Canary-1B-v2` jointly (`arXiv:2509.14128`, commercially permissive **CC-BY-4.0** weights—distinct from the earlier CC-BY-NC-4.0 `Canary-1B-v1`). This twin release neatly isolates what changes when a transducer (TDT) versus an encoder-decoder (AED) sits atop the same strong acoustic backbone.

> **Original Paper Architecture Figure (Web/Local View Only, Excluded from Print PDF)**: [Figure 7-3 FastConformer 8× depthwise-separable subsampling encoder shared by Parakeet-TDT and Canary-v2 (PF-27)](../figures/papers/tier2/PF-27.png)
*Figure 7-3 from Sekoyan et al. (arXiv:2509.14128, Fig. 1, CC BY-SA 4.0, PF-27) illustrates how the 8× depthwise-separable convolutional stem and 24-layer FastConformer backbone feed different decoding heads.*

![Figure 7-3b Streaming transducer latency breakdown and chunk-width trade-offs](../figures_en/fig27_ch05_rnnt_streaming_latency.png)

*Figure 7-3b compares clean versus far-field meeting latency-accuracy trade-offs on the left, and quantifies on the right how TDT ($D_{\max}=4$) cuts joint-network evaluations by over 70% relative to standard RNN-T.*

**Step 1: Input and Encoding Flow (8× Subsampled FastConformer at `12.5 Hz`).** `Parakeet-TDT-0.6B-v3` takes `16 kHz` mono audio into `128`-bin log-Mel features (`10 ms` hop). Rather than standard Conformer's `4×` dense 2D subsampling (`25 Hz`), it uses **FastConformer** (`arXiv:2305.05084`) with three stride-2 depthwise-separable `3×3` convolutions (`256` channels), compressing time by $2 \times 2 \times 2 = \mathbf{8\times}$ to **`12.5 Hz` (`80 ms/frame`)**. Twenty-four FastConformer layers follow (`hidden_size = 1024`, `8` relative-position attention heads, FFN `4096`, `conv_kernel_size = 9`, SiLU/SwiGLU). Because self-attention scales quadratically with frame count, `8×` subsampling shrinks the attention matrix by **`16×`** relative to Whisper's `50 Hz` grid—the physical engine behind Parakeet's massive throughput lead.

**Step 2: Training Stages (Balanced Multilingual Sampling, Dynamic Duration Skipping, and Pseudo-Label Refinement).** `Parakeet-TDT-0.6B-v3` covers `25` European languages trained on public multilingual speech and NeMo's curated `Granary` pipeline. It optimizes the Chapter 6 **TDT (Token-and-Duration Transducer, `arXiv:2304.06795`)** objective, factoring output into conditionally independent token logits (`8,192` SentencePiece BPE units plus `1` `<blank>`, `vocab_size = 8193`) and discrete jump durations $d \in \{0, 1, 2, 3, 4\}$. Duration regularization and `layerdrop = 0.1` stabilize convergence before long-audio local-attention fine-tuning extends context, equipping the model with built-in punctuation, capitalization, and word timestamps.

**Step 3: Streaming Latency Circuit (Diagonal Skipping and Local-Window Long Audio).** At inference time, a lightweight `2`-layer LSTM (`640` hidden units) drives the prediction network. Whenever the joint network emits a subword or `<blank>` at frame $t$, the duration head jumps forward $d \in \{0, 1, 2, 3, 4\}$ frames (with $d \ge 1$ enforced on `<blank>` to prevent stalls). On an `80 ms` grid, a 4-frame hop leaps across `320 ms` of steady vowels or silence, cutting joint-network evaluations to `30%–40%` of standard RNN-T while `max_symbols_per_step = 10` prevents vertical looping in noise. Paired with NeMo cache-aware chunking or local `RelPos` attention, one run handles `24`-minute to multi-hour recordings cleanly. On H200 Revised 9-Set (with URGENT24), `Parakeet-TDT-0.6B-v3` achieves **`6.95%` WER** at **`14,320×` RTFx** (`6.32%` WER and `3,332.74×` RTFx on Legacy 8-Set A100).

**Step 4: Real Configuration Field Breakdown.** Checking [`04_parakeet_tdt_0_6b_v3_config.json`](../assets/configs/specimens/04_parakeet_tdt_0_6b_v3_config.json) confirms every runtime constraint:

```json
{
  "architectures": ["ParakeetForTDT"],
  "model_type": "parakeet_tdt",
  "vocab_size": 8193,
  "blank_token_id": 8192,
  "durations": [0, 1, 2, 3, 4],
  "num_decoder_layers": 2,
  "decoder_hidden_size": 640,
  "max_symbols_per_step": 10,
  "encoder_config": {
    "num_hidden_layers": 24,
    "hidden_size": 1024,
    "num_attention_heads": 8,
    "conv_kernel_size": 9,
    "num_mel_bins": 128,
    "subsampling_factor": 8,
    "max_position_embeddings": 5000
  }
}
```

Each entry maps directly to the math: `durations: [0, 1, 2, 3, 4]` fixes $D_{\max} = 4$; `blank_token_id: 8192` places `<blank>` at the tail outside `0..8191`; `num_decoder_layers: 2` and `decoder_hidden_size: 640` explain why per-step latency undercuts Whisper-Turbo's 4-layer `1280`-dim decoder; and `subsampling_factor: 8` with `max_position_embeddings: 5000` gives native relative-position coverage past `400 s` (`5,000 × 0.08 s`).

**Step 5: Sibling 3-Second Skeleton Anchor Card and Key Deltas—Canary-1B-v2.**

> **3-Second Skeleton Anchor Card · Canary-1B-v2 (`arXiv:2509.14128`, CC-BY-4.0)**: `128-Mel -> 8× FastConformer 32L Encoder (12.5 Hz) -> 8L Transformer AED Decoder -> 25-European-Language ASR + Bidirectional AST (~1B params)`.

Compared with `Parakeet-TDT-0.6B-v3`, `Canary-1B-v2` diverges in three main respects. First, it swaps the TDT head for a compact `8`-layer AED decoder, gaining full cross-attention reordering for native bidirectional speech translation (AST) between English and `25` European languages—a task monotonic TDT cannot perform alone. Second, it deepens the encoder to `32` layers and adds prompt control slots for source language, target language, punctuation, casing, and timestamps. Third, restoring full-sequence autoregressive cross-attention lowers batch throughput below its TDT sibling and reintroduces the need for VAD segmentation on long silence.

**Step 6: Falsifiable Failure Boundaries.** Both `Parakeet-TDT-0.6B-v3` and `Canary-1B-v2` share a sharp **language-coverage wall**: both target `25` European languages and **do not support Chinese, Japanese, Korean, or Southeast Asian scripts**. Furthermore, TDT's compact `2`-layer prediction network carries limited semantic memory, so rare proper nouns and heavy cross-sentence homophone disambiguation still require shallow fusion or Chapter 8's TCPGen trie biasing.

---

<a name="sec-7-3-2"></a>

### 7.3.2 Ultra-Fast Non-Autoregressive Multitask Route: SenseVoice (MIT)

Whereas Parakeet-TDT minimizes autoregressive steps by skipping frames, Alibaba Tongyi Speech Lab's **`SenseVoice`** (`arXiv:2407.04051`) eliminates the autoregressive decoder altogether. One licensing fact is frequently misquoted and worth stating clearly: **the `FunAudioLLM/SenseVoice` code repository is licensed under `MIT` (with weights under the FunASR open-source model license permitting commercial use with attribution), not Apache-2.0**, so compliance ledgers must record it accurately.

> **3-Second Skeleton Anchor Card · SenseVoice-Small (`arXiv:2407.04051`, MIT code)**: `80-Mel -> LFR (m=7, n=6 -> 16.7 Hz) -> 50L SAN-M Encoder + 20L TP Layers (d=512, 4 heads) -> 4 Prepended Task Queries + Single-Pass CTC (~234M params)`.

![Figure 7-4 SenseVoice non-autoregressive multitask framework predicting ASR, LID, emotion, and audio events in one pass (PF-28)](../figures/papers/tier1/PF-28.png)

*Figure 7-4 from the official FunAudioLLM repository (PF-28, MIT) shows how SenseVoice prepends four query embeddings for language (LID), emotion (SER), audio events (AED), and ITN control ahead of acoustic frames to emit text and paralinguistic tags in one parallel pass.*

**Input and Encoding Flow (LFR Frame Stacking and SAN-M).** Checking the real factory config [`09_sensevoice_small_config.yaml`](../assets/configs/specimens/09_sensevoice_small_config.yaml), `SenseVoice-Small`'s `WavFrontend` computes `80`-bin Mel features at `16 kHz` (`25 ms` Hamming window, `10 ms` hop). Instead of 2D convolutions, it uses CPU- and NPU-friendly **Low Frame Rate stacking (LFR: `lfr_m: 7, lfr_n: 6`)**, concatenating `7` consecutive frames into a `560`-dim vector every `6` frames to drop the rate directly to $100 / 6 \approx \mathbf{16.7\ \mathrm{Hz}}$ (`60 ms/frame`).

After sinusoidal positional encoding, features pass through `num_blocks: 50` `SAN-M` layers (`d = 512`, `4` heads, FFN `2048`) plus `tp_blocks: 20` refinement layers. **SAN-M (Self-Attention with Memory)** places a lightweight Deep Feedforward Sequential Memory Network (DFSMN, `kernel_size: 11`) in parallel with each attention branch, capturing local `660 ms` coarticulation cheaply while offloading global self-attention.

**Multitask Joint Mechanism and Training Scale.** SenseVoice predicts language, emotion (happy, angry, sad, neutral, and more), audio events (applause, laughter, crying, coughing, music), and transcript in one forward pass by **prepending four learnable task embeddings** $[\mathbf{e}_{\mathrm{LID}}, \mathbf{e}_{\mathrm{SER}}, \mathbf{e}_{\mathrm{AED}}, \mathbf{e}_{\mathrm{ITN}}]$ ahead of the acoustic frames $\mathbf{X}$. All four query positions interact with every acoustic frame across `50` SAN-M blocks; the top four slots classify language, emotion, events, and ITN mode, while all remaining frame slots pass into a single CTC head for parallel SentencePiece BPE decoding.

Trained on over `400,000` hours of multilingual multitask audio, `SenseVoice-Small` delivers `~70 ms` latency per `10 s` clip across Mandarin, English, Cantonese, Japanese, and Korean—roughly `15×` faster than `Whisper-Large`. Its larger autoregressive sibling `SenseVoice-Large` (`1.6B`) trades speed for higher accuracy, reaching `4.47%` average CER on the Mandarin 4-Set benchmark.

**Falsifiable Failure Boundaries.** Pure non-autoregressive CTC brings two crisp limits. First, without an internal autoregressive language model, `SenseVoice-Small` trails `Qwen3-ASR` and `FireRedASR2S` on rare Chinese proper nouns, dense code-switching, and long-range syntactic repair. Second, training caps `max_source_length: 2000` (roughly `120 s` post-LFR), so long recordings must be sliced first by FSMN-VAD or FireRedVAD before inference.

---

<a name="sec-7-3-3"></a>

### 7.3.3 Six-Step Flagship Deep Dive: IBM Granite-Speech-5.0-470M-TurboCTC

For years, speech engineers assumed that pure CTC models—bound by conditional independence across frames—could never match AED or LLM accuracy, let alone emit clean punctuation, capitalization, and noise-robust transcripts natively. **`IBM Granite-Speech-5.0-470M-TurboCTC`** (`arXiv:2609.20104`, **Apache-2.0** code and weights, requiring `transformers>=5.16.0`) overturned that assumption by distilling LLM-grade language knowledge into a `470M`-parameter, zero-autoregressive CTC encoder.

**Step 1: Input and Encoding Flow (16-Layer Pyramidal Conformer with a Large BPE Vocabulary).** Taking `16 kHz` mono log-Mel features, the model runs a **`16`-layer Pyramidal Conformer**. Instead of compressing time once at the bottom, pyramidal blocks downsample progressively across early and middle stages while widening channel dimensions to aggregate higher-level semantics. Its most counterintuitive choice sits at the output head: whereas classic CTC uses small subword sets (`128` to `1,024`) to respect $U \le T$, `Granite 5.0 TurboCTC` attaches a **`16,384`-token BPE vocabulary** containing native punctuation and casing. Large BPE units compress frequent English words and phrases into single tokens, satisfying $U \le T$ easily at low frame rates while letting a single frame emit whole words cleanly.

**Step 2: Three-Stage Cross-Paradigm Distillation Recipe.** Training a `16,384`-class CTC model from raw transcripts alone easily collapses under output sparsity. The breakthrough in `arXiv:2609.20104` is a disciplined **three-stage distillation pipeline**:

1. **Stage 1 (Strong Teacher Backbone and Pseudo-Label Generation)**: Leveraging `153,000` hours of public audio and strong autoregressive LLM-ASR teachers (including the Granite Speech 3.3 family, `arXiv:2505.08699`), the team generates sequence-level targets with consistent punctuation, casing, and tight alignment, baking LLM language priors directly into the training distribution.
2. **Stage 2 (Pyramidal CTC Distillation and Large-Vocab Convergence)**: The `470M` Pyramidal Conformer jointly optimizes ground-truth CTC loss and teacher-guided sequence/distribution distillation, teaching bidirectional acoustic self-attention to perform cross-word disambiguation and punctuation placement with no decoder at all.
3. **Stage 3 (Noise-Robust Fine-Tuning and Multilingual Expansion)**: Heavy noise, far-field, and channel-distortion augmentation sharpens low-SNR resilience, while a follow-up release expands coverage to `7` major languages while retaining strict single-pass emission.

Given the pyramid's top-level representation $\mathbf{H}' \in \mathbb{R}^{T' \times d}$ of length $T' = \lfloor f_{\mathrm{mel}} D_{\mathrm{audio}} / r_{\mathrm{pyr}} \rfloor$, inference finishes in one matrix multiply plus greedy CTC collapse $\mathcal{B}(\cdot)$:

$$
\hat{\boldsymbol{\pi}} = \arg\max_{v \in \mathcal{V}_{\mathrm{16k}} \cup \{\varnothing\}} \left(\mathbf{H}' \mathbf{W}_{\mathrm{ctc}} + \mathbf{b}_{\mathrm{ctc}}\right), \qquad
\hat{\mathbf{y}} = \mathcal{B}\!\left(\hat{\boldsymbol{\pi}}\right) \tag{7-3}
$$

Here, $\mathcal{V}_{\mathrm{16k}}$ is the `16,384`-unit punctuated, cased BPE vocabulary, $\varnothing$ is the CTC blank symbol, $\mathbf{W}_{\mathrm{ctc}} \in \mathbb{R}^{d \times (16384+1)}$ is the single linear classifier, and $\mathcal{B}(\cdot)$ merges adjacent duplicates before removing blanks.

**Step 3: Throughput Ceiling and Strict Protocol Separation.** With zero decoder KV cache and zero serial loops, GPU tensor cores saturate near 100% at large batch sizes. Keeping every protocol strictly separated: in `arXiv:2609.20104` Tables 3 and 6, the noise-robust **Paper 7-Set** checkpoint reaches **`5.72%` English WER** and **`13,715×` RTFx** on one H100 (`batch=128`). The subsequent `7`-language checkpoint lowers English WER further to **`5.51%`** (note that no matched H100 `b=128` RTFx was reported for that multilingual run, so those speed figures must not be transplanted). On the tougher **Revised 9-Set (with URGENT24) H200** leaderboard, the early `EN-v1` checkpoint posts **`7.41%` WER** at a remarkable **`21,435×` RTFx**, setting the open-source offline batch throughput frontier while keeping un-gated silence hallucination below `3%`.

![Figure 7-5 Architectural comparison across four ASR flagships: Whisper, Parakeet-TDT, Granite TurboCTC, and Qwen3-ASR](../figures_en/svg/svg_arch_ch04_whisper_parakeet_qwen3asr.svg)

*Figure 7-5 contrasts data flow and frame-rate convergence across four routes: `Granite 5.0 TurboCTC` removes the decoding loop entirely, whereas `Qwen3-ASR` trades speed for dialect and semantic strength via a `12.5 Hz` AuT encoder plus LLM.*

**Step 4: Key Interface Contract.** Deploying `ibm-granite/granite-speech-5.0-470m-turboctc` comes with two practical details. First, it requires `transformers>=5.16.0` using the updated `AutoModelForCTC` wrapper, where `model.generate(**inputs)` handles internal CTC collapsing rather than manual `argmax` decoding. Second, loading in `bfloat16` needs only `~1.2 GiB` of VRAM, allowing a single consumer GPU to clear thousands of hours per day.

**Step 5: Falsifiable Failure Boundaries.** Three boundaries remain clear. First, **not natively causal streaming**: its bidirectional Pyramidal Conformer sees full utterances by default and requires chunked sliding-window adaptation for low-latency live captions. Second, **language and dialect scope**: coverage spans English and `7` major languages, trailing `FireRedASR2S` and `Qwen3-ASR` on 22 Chinese dialects, singing, and casual Mandarin-English code-switching. Third, **no instruction following**: as a pure CTC encoder, it cannot accept system prompts or dynamic hotword context lists at inference time.

---

<a name="sec-7-4"></a>

## 7.4 Industrial Long-Audio Stacks and Strong Mandarin Backbones: FireRedASR2S and Qwen3-ASR

Real-world Chinese audio—packed with regional dialects, far-field room reverberation, singing over loud backing tracks, and Mandarin-English technical jargon—routinely trips Western-centric general models. This section dissects two open-source benchmarks at the top of Chinese and multilingual industrial ASR: Xiaohongshu's full-stack pipeline **`FireRedASR2S`** (`arXiv:2603.10420`, Apache-2.0) and Alibaba Qwen's **`Qwen3-ASR`** (`arXiv:2601.21337`, Apache-2.0), trained on `40M` hours to unify streaming, offline, dialects, and singing.

<a name="sec-7-4-1"></a>

### 7.4.1 Full-Stack Long-Audio System: FireRedASR2S

Many teams deploy an open ASR checkpoint with `2%` short-utterance CER only to watch error rates jump past `15%` on 1-hour meetings or music-heavy short videos. Production ASR is never an isolated recognizer; it is a tightly coupled **VAD segmentation -> language ID -> core recognition -> punctuation restoration** assembly line. Slice a word across a VAD boundary or leak background music into an LLM, and even the strongest decoder collapses.

> **Original Paper Architecture Figure (Web/Local View Only, Excluded from Print PDF)**: [Figure 7-6 FireRedASR2S end-to-end industrial full-stack ASR pipeline (PF-29)](../figures/papers/tier2/PF-29.png)
*Figure 7-6 from Xu et al. (arXiv:2603.10420, Fig. 1, CC BY 4.0, PF-29) illustrates how FireRedASR2S couples FireRedVAD, FireRedLID, dual FireRedASR2 engines (AED and LLM), and FireRedPunc into one long-audio pipeline.*

> **3-Second Skeleton Anchor Card · FireRedASR2S (`arXiv:2603.10420`, Apache-2.0)**: `FireRedVAD (0.6M DFSMN, 97.57% F1) -> FireRedLID -> Dual Core (FireRedASR2-AED or Encoder + Adapter + LLM FireRedASR2-LLM) -> FireRedPunc`.

**Dual-Track Architecture Division.** Continuing the dual-track design of first-generation `FireRedASR` (`arXiv:2501.14350`), `FireRedASR2S` ships two complementary engines inside one unified framework:
- **Lightweight AED Track (`FireRedASR2-AED`)**: Pairs a Conformer encoder with a Transformer decoder at a compact footprint (gen-1 AED sits at `1.1B`), excelling at high-concurrency online dictation, short commands, and low-VRAM deployments without an LLM backbone.
- **High-Context LLM Track (`FireRedASR2-LLM`)**: Connects a high-capacity acoustic encoder via a frame-stacking linear adapter into a strong Mandarin LLM, leveraging world knowledge and homophone disambiguation for far-field meetings, rare proper nouns, idioms, and conversational syntax.

**Full-Stack Synergy and Measured Accuracy.** At the front door, the companion open-source **`FireRedVAD`** (a `0.6M`-parameter DFSMN supporting streaming and offline modes plus joint audio-event detection) achieves **`97.57%` F1**, stripping silence, ambient noise, and pure music before they ever reach the LLM and preventing silence hallucination at the source. `FireRedLID` then routes language and dialect tags into core recognition, while `FireRedPunc` restores natural Chinese punctuation. On the matched Mandarin 4-Set protocol (AISHELL-1, AISHELL-2 iOS, WenetSpeech-net, WenetSpeech-meeting), `FireRedASR2-LLM` lowers average CER to **`2.89%`**—beating gen-1 `FireRedASR-LLM` (`3.05%`), `FireRedASR-AED` (`3.18%`), `Seed-ASR` (`3.33%`), and `Whisper-large-v3` (`9.86%`)—while reaching `11.55%` CER across **`19` Chinese dialects**.

![Figure 7-7 Matched far-field Mandarin CER comparison and empirical VAD gating suppression of silence hallucinations](../figures_en/fig25_ch05_ctc_vs_aed_wer.png)

*Figure 7-7 compares far-field Mandarin meeting CER on the left—highlighting multi-fold error gains from specialized backbones—and plots silence hallucination growth without VAD protection on the right, confirming why FireRedVAD sits at the pipeline entrance.*

**Falsifiable Failure Boundaries.** Because `FireRedASR2S` is a cascaded multi-module stack, its vulnerabilities track cascade boundaries. First, if upstream `FireRedVAD` misses quiet whispers or ultra-low-SNR speech (`SNR <= 0 dB` with loud interfering talkers), dropped syllables cannot be recovered downstream by the LLM. Second, its deepest gains concentrate on Mandarin, 19 Chinese dialects, and Mandarin-English mixing; workloads demanding single-model coverage across dozens of European, Middle Eastern, or Southeast Asian languages should evaluate the multilingual LLM backbone next.

---

<a name="sec-7-4-2"></a>

### 7.4.2 Six-Step Flagship Deep Dive: Qwen3-ASR (0.6B and 1.7B)

Whereas `FireRedASR2S` builds a precision industrial assembly line, **`Qwen3-ASR`** (`arXiv:2601.21337`, Apache-2.0, offered in `0.6B` and `1.7B` sizes alongside `Qwen3-ForcedAligner-0.6B`) takes the unified foundation-model route. Backed by massive multilingual pretraining and a four-stage RL-enhanced training pipeline, it folds language ID, 52 language varieties, 22 Chinese dialects, singing with accompaniment, unified streaming/offline operation, and prompt-driven hotwords into one compact `AuT + Qwen3` architecture.

> **Original Paper Architecture Figure (Web/Local View Only, Excluded from Print PDF)**: [Figure 7-8 Qwen3-ASR dynamic-window AuT encoder and Qwen3 LLM fusion architecture (PF-30)](../figures/papers/tier2/PF-30.png).

*Figure 7-8 from Shi et al. (arXiv:2601.21337, Fig. 2, CC BY 4.0, PF-30) depicts Mel spectrograms compressed 8× by three 2D convolutions into a dynamic flash-attention AuT encoder at 12.5 Hz, then projected into Qwen3 for streaming or offline transcription.*

**Step 1: Input and Encoding Flow (`40M`-Hour AuT Encoder and `12.5 Hz` Dynamic Window Attention).** `Qwen3-ASR` rests on Alibaba's **AuT (Audio Transformer) encoder**, pretrained on roughly **`40 million` hours (`40M h`)** of multilingual and noisy pseudo-labeled audio. From `16 kHz` `128`-bin log-Mel features (`10 ms` hop), three stride-2 2D convolutions (`downsample_hidden_size: 480`) apply **`8×` temporal compression** down to **`12.5 Hz` (`80 ms/token`)**. A `24`-layer Transformer encoder (`1.7B` variant, `d_model: 1024`, `16` heads, FFN `4096`) projects cleanly to `output_dim: 2048`, matching the `Qwen3` text decoder (`28` layers, `hidden_size: 2048`, `16` query heads with `8` GQA KV heads, `vocab_size: 151936`).

AuT's defining engineering idea is **Dynamic Window Attention**. In [`16_qwen3_asr_1_7b_config.json`](../assets/configs/specimens/16_qwen3_asr_1_7b_config.json), `audio_config` explicitly sets a base chunk window `n_window: 50`, an offline inference cap `n_window_infer: 800`, and convolutional chunking `conv_chunksize: 500`. During training, randomly sampling block windows (`1 s`, `2 s`, `4 s`, `8 s`) trains a single set of weights to encode narrow local chunks for low-latency streaming while still exploiting wide `n_window_infer` windows offline for long-range prosody and noise estimation.

**Step 2: Four-Stage Training Pipeline Including RL Hard-Case Correction.** Covering `30` core languages (`52` language/variant tags total), `22` Chinese dialects, and accompanied singing inside just `1.7B` parameters relies on a disciplined **4-stage training recipe**:

1. **Stage 1 (40M-Hour AuT Audio Pretraining)**: Pretraining AuT independently on massive noisy, far-field, accented, and multilingual audio builds an acoustic representation resilient to real-world distortion.
2. **Stage 2 (Multimodal Omni-Pretraining)**: Linking AuT to Qwen3 through the projector aligns `<|audio_start|><|audio_pad|><|audio_end|>` slots with multilingual text tokens while training dynamic attention-window switching.
3. **Stage 3 (Multitask Instruction SFT)**: Curated human transcripts, 22 Chinese dialects, singing with BGM, `system`-prompt hotword biasing (domain terms, names, prior context), and standalone language ID teach the model both zero-prompt dictation and contextual hotword adherence.
4. **Stage 4 (RL Post-Training for Hard Cases)**: Pure cross-entropy (MLE) often drops keywords under heavy noise or emits `<|im_end|>` prematurely. Verifiable reward signals built directly from fine-grained WER/CER and format completeness (via GRPO-style group-relative optimization) harden noise robustness, long-audio stability, and full lyric retention during singing.

**Step 3: Dual-Mode Streaming and Benchmark Numbers.** Offline, `Qwen3-ASR` digests up to `20` minutes in one pass via `max_position_embeddings: 65536` and interleaved multi-dimensional RoPE (`mrope_interleaved: true`). In streaming deployments (`vLLM` or Apple Silicon `MLX`), engineers either use native small-window chunking or pair `FireRedStreamVad` silence skipping with `2–4 s` sliding windows and LCP prefix locking for sub-second first-token display.

On **Revised 9-Set (with URGENT24, single H200)**, `Qwen3-ASR-1.7B` reaches **`6.15%` average WER** at **`836×` RTFx** (`5.59%` on the mid-cycle 7-Set without TED-LIUM snapshot). In `arXiv:2601.21337` Table 3 matched Chinese evaluations, the `1.7B` model scores `2.71%` CER on AISHELL-2, `2.88%` on SpeechIO, and `2.41%` on FLEURS Mandarin. Under high concurrency (`C = 128`), the compact `Qwen3-ASR-0.6B` achieves **`2,000×` RTFx** asynchronously while preserving dialect strength.

**Step 4: Real Configuration and Chat Template Breakdown.** Cross-checking [`16_qwen3_asr_1_7b_config.json`](../assets/configs/specimens/16_qwen3_asr_1_7b_config.json) and [`16_qwen3_asr_chat_template.json`](../assets/configs/specimens/16_qwen3_asr_chat_template.json):

```json
{
  "model_type": "qwen3_asr",
  "thinker_config": {
    "audio_start_token_id": 151669,
    "audio_end_token_id": 151670,
    "audio_token_id": 151676,
    "audio_config": {
      "model_type": "qwen3_asr_audio_encoder",
      "num_mel_bins": 128,
      "downsample_hidden_size": 480,
      "encoder_layers": 24,
      "d_model": 1024,
      "encoder_attention_heads": 16,
      "output_dim": 2048,
      "n_window": 50,
      "n_window_infer": 800,
      "conv_chunksize": 500
    },
    "text_config": {
      "model_type": "qwen3",
      "num_hidden_layers": 28,
      "hidden_size": 2048,
      "num_attention_heads": 16,
      "num_key_value_heads": 8,
      "max_position_embeddings": 65536,
      "rope_theta": 1000000,
      "rope_scaling": {
        "mrope_interleaved": true,
        "mrope_section": [24, 20, 20]
      }
    }
  }
}
```

Three practical answers jump right out of these fields. First, the chat template places hotwords inside `<|im_start|>system\n...<|im_end|>` and wraps audio inside `<|audio_start|><|audio_pad|><|audio_end|>` (`151669 / 151676 / 151670`), expanding `<|audio_pad|>` to match the `12.5 Hz` frame count before decoding. Second, `16` query heads over `8` KV heads (`2:1` GQA) halve KV-cache memory, fitting the whole `bfloat16` model into `~3.5–4 GiB` VRAM. Third, `conv_chunksize: 500` processes the 2D convolutional stem in `500`-frame blocks so long audio never triggers front-end OOM spikes.

**Step 5: Falsifiable Failure Boundaries.** Three limits require explicit engineering guardrails. First, **no monotonic blank constraint**: like any `Encoder-Projector-LLM`, `Qwen3-ASR` lacks a CTC blank guard, so streaming pipelines must place `FireRedVAD` or `Silero VAD` up front to prevent silence repetition. Second, **no native word timestamps**: millisecond alignment requires pairing the companion non-autoregressive `Qwen3-ForcedAligner-0.6B` (Chapter 8 §8.1). Third, **hotword dilution knee**: injecting dozens of domain terms in the `system` prompt works smoothly, but cramming `> 500` obscure entries dilutes attention, lowering recall and raising false biasing on ordinary words.

---

<a name="sec-7-5"></a>

## 7.5 Strictly Causal LLM-ASR and Massive Multilingual Frontiers

The models examined so far conquer generality, batch throughput, and Chinese dialects, yet two frontier questions remain. First, can an LLM-ASR shed external VAD slicing and sliding-window patches entirely—running strictly causal from layer 1 to the final token while letting operators dial latency on the fly? Second, where do offline accuracy ceilings and thousand-language long-tail coverage stand today? We dissect **`Voxtral-Mini-4B-Realtime`** in full six-step detail, then map `Canary-Qwen-2.5B` and three frontier coordinates.

<a name="sec-7-5-1"></a>

### 7.5.1 Six-Step Flagship Deep Dive: Voxtral-Mini-4B-Realtime

Mistral AI's **`Voxtral-Mini-4B-Realtime`** (`arXiv:2602.11298`, Apache-2.0, Hugging Face `mistralai/Voxtral-Mini-4B-Realtime-2602`, distinct from earlier non-streaming `Voxtral` `arXiv:2507.13264`) represents strictly causal LLM-ASR. Rather than bolting streaming onto an offline recognizer, it wires the latency budget straight into every Transformer normalization layer.

![Figure 7-9 Voxtral-Mini-4B-Realtime strictly causal sliding-window encoder and delay-conditioned streaming architecture (PF-40)](../figures/papers/tier1/PF-40.jpg)

*Figure 7-9 from Mistral AI (arXiv:2602.11298, Fig. 2, CC BY 4.0, PF-40) shows the strictly causal sliding-window audio encoder, 4× MLP adapter, and delay-conditioned autoregressive language backbone stepping in lockstep along time.*

**Step 1: Input and Encoding Flow (`~970M` 32-Layer Strictly Causal Sliding-Window Encoder + `4×` MLP to `12.5 Hz`).** Totaling `~4.4B` parameters, the model splits into a `~970M` strictly causal audio encoder and a `~3.4B` language backbone. From `128`-bin log-Mel input (`10 ms` hop), a stride-2 convolution lowers the stream to `50 Hz`, feeding a **`32`-layer strictly causal sliding-window Transformer encoder** (`hidden_size: 1280`, `32` heads, `head_dim: 64`, FFN `5120`, `rope_theta: 1000000.0`).

Unlike Whisper's full bidirectional attention, each encoder frame attends only to at most **`sliding_window: 750` past frames** (`15 s` of history at `50 Hz`) under a strict upper-triangular causal mask—making future lookahead physically impossible. A **`downsample_factor: 4` MLP projector** (`gelu`) packs every `4` encoder frames into the `3072`-dim LM hidden space, producing exact **`12.5 Hz` (`80 ms/token`, `audio_length_per_tok: 8` Mel frames)** strictly causal embeddings.

**Step 2: Core Innovation—Latency-Conditioned AdaRMSNorm.** Traditionally, offering both an ultra-low `240 ms` tier and a high-accuracy `960 ms` tier meant training and serving two separate checkpoints. Borrowing timestep conditioning from diffusion models, `Voxtral-Mini-4B-Realtime` embeds the target delay step count $\tau_{\mathrm{delay}}$ (`80 ms` per step at `12.5 Hz`: `3` steps = `240 ms`, `6` steps = `480 ms`, `12` steps = `960 ms`) into a sinusoidal vector $\mathbf{e}_{\mathrm{delay}}(\tau_{\mathrm{delay}})$ and modulates every decoder normalization layer via **AdaRMSNorm**:

$$
\mathrm{AdaRMSNorm}\!\left(\mathbf{h},\, \tau_{\mathrm{delay}}\right) = \frac{\mathbf{h}}{\sqrt{\frac{1}{d}\sum_{j=1}^{d} h_j^2 + \epsilon}} \odot \Bigl(\mathbf{1} + \mathbf{W}_{\gamma}\,\phi\!\bigl(\mathbf{e}_{\mathrm{delay}}(\tau_{\mathrm{delay}})\bigr)\Bigr) \tag{7-4}
$$

Here, $\mathbf{h} \in \mathbb{R}^d$ ($d = 3072$) is a decoder layer hidden state, $\epsilon = 10^{-5}$ guards numerical stability, $\mathbf{e}_{\mathrm{delay}}(\tau_{\mathrm{delay}})$ is the sinusoidal delay embedding, $\phi$ is SiLU/GELU activation, and $\mathbf{W}_{\gamma}$ projects into zero-initialized residual channel gains $\mathbf{1} + \Delta\boldsymbol{\gamma}$.

The circuit's physical effect is immediate. Setting $\tau_{\mathrm{delay}} = 3$ (`240 ms`) tells all `26` LM layers to emit decisively on local acoustics and language priors. Switching to `6` (`480 ms`, matching `default_num_delay_tokens: 6`) or `12` (`960 ms`, up to `2.4 s`) reshapes layer gains so the model exploits extra right context for coarticulation and punctuation. **One checkpoint slides smoothly along the latency-WER Pareto curve with zero retraining or weight swapping.**

**Step 3: Training Recipe (Delayed-Stream Alignment and Random Delay Sampling).** Sharing lineage with delayed-stream designs like `Moshi`, the model aligns audio frames and $\tau_{\mathrm{delay}}$-delayed text tokens on one `12.5 Hz` clock, inserting wait/silence placeholders whenever no word emits. Sampling $\tau_{\mathrm{delay}}$ randomly per utterance across `80 ms` multiples (`240 ms` to `2,400 ms`) forces one parameter set to converge across the full latency spectrum, while aligned silence placeholders teach the model to stay quiet during pauses instead of hallucinating.

**Step 4: Bounded-Memory Rolling KV-Cache Streaming.** Every `80 ms` of incoming audio triggers just `4` new `50 Hz` encoder frames against a `750`-frame rolling KV cache, yielding `1` projected `3072`-dim vector. Simultaneously, the `26`-layer language backbone (`32` query heads over `8` GQA KV heads, rolling `sliding_window: 8192` steps covering **`> 10.9` minutes** at `12.5 Hz`) advances one step to emit text or a wait token. Because both caches have fixed upper bounds, streams can run indefinitely with flat memory footprint.

**Step 5: Real Configuration Field Breakdown.** Checking [`18_voxtral_mini_4b_realtime_2602_config.json`](../assets/configs/specimens/18_voxtral_mini_4b_realtime_2602_config.json):

```json
{
  "architectures": ["VoxtralRealtimeForConditionalGeneration"],
  "audio_length_per_tok": 8,
  "default_num_delay_tokens": 6,
  "downsample_factor": 4,
  "hidden_size": 3072,
  "audio_config": {
    "model_type": "voxtral_realtime_encoder",
    "num_mel_bins": 128,
    "num_hidden_layers": 32,
    "hidden_size": 1280,
    "num_attention_heads": 32,
    "head_dim": 64,
    "sliding_window": 750
  },
  "text_config": {
    "model_type": "voxtral_realtime_text",
    "num_hidden_layers": 26,
    "hidden_size": 3072,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "sliding_window": 8192,
    "vocab_size": 131072
  }
}
```

Quick mental arithmetic verifies the entire timing contract: `audio_length_per_tok: 8` times the `10 ms` Mel hop gives `80 ms/tok` (`12.5 Hz`), while `default_num_delay_tokens: 6` times `80 ms` yields the **`480 ms`** default delay. In `text_config`, `32` query heads sharing `8` KV heads (`4:1` GQA) shrink the `8192`-step rolling cache enough to serve smoothly in `bfloat16` on a single 16–24 GiB GPU.

**Step 6: Falsifiable Failure Boundaries.** Two limits stand out. First, **fixed-tick compute overhead**: unlike TDT jumping across silence, a delayed stream steps every `80 ms` even during pauses, so offline bulk-file $\mathrm{RTFx}$ stays far below `Parakeet-TDT` or `Granite TurboCTC`. Second, **ultra-low-latency sensitivity at `240 ms`**: compressing delay to `3` steps starves rapid compound words and heavy accents of syllable endings, lifting WER noticeably; production deployments should default to the `480 ms` sweet spot.

---

<a name="sec-7-5-2"></a>

### 7.5.2 Hybrid Anchor and Three Frontier Coordinates (Key-Delta Method)

Beyond strictly causal streaming, offline accuracy ceilings and thousand-language coverage continue to advance rapidly. Below we map four additional coordinates using skeleton anchor cards and key deltas to complete the selection grid.

**1. `Canary-Qwen-2.5B` (Classic Legacy 8-Set Hybrid Anchor)**

> **3-Second Skeleton Anchor Card · Canary-Qwen-2.5B (HF Card `nvidia/canary-qwen-2.5b`, CC-BY-4.0 weights)**: `FastConformer Encoder (NVIDIA Canary family) -> Linear Projection Adapter -> Qwen3-1.7B LLM (SALM paradigm, 2.5B total, English ASR + QA/Summarization dual mode)`.

Keep its provenance clean: `Canary-Qwen-2.5B` follows NVIDIA's Speech-Augmented Language Model (SALM) line documented on Hugging Face `nvidia/canary-qwen-2.5b`, **separate from `arXiv:2509.14128` (`Canary-1B-v2` and `Parakeet-TDT-0.6B-v3`)**. On **Legacy 8-Set (single A100)**, it long served as the open LLM-ASR accuracy Pareto anchor at **`5.63%` average WER** and **`418.28×` RTFx** (versus `Whisper-large-v3` at `7.44%` / `145.51×`). Its core delta is lightweight LoRA switching between pure transcription and post-ASR summarization/QA, though English-only scope and a non-streaming encoder rule it out for Mandarin dialects or sub-500 ms live captions.

![Figure 7-10 Open ASR Legacy 8-Set accuracy-throughput Pareto frontier with isolated Revised 9-Set callout](../figures_en/fig26_ch05_open_asr_frontier.png)

*Figure 7-10 plots the Legacy 8-Set (single A100) Pareto frontier anchored by `Canary-Qwen-2.5B` and `Parakeet-TDT-0.6B v2`, isolating H200 Revised 9-Set results in a separate top-left gray box to prevent cross-protocol mixing.*

**2. `Cohere Transcribe 2.0 [Non-Streaming]` (Offline Multilingual Accuracy Leader)**

> **3-Second Skeleton Anchor Card · Cohere Transcribe 2.0 (`arXiv:2612.19230`, HF `CohereLabs/cohere-transcribe-2.0`, Apache-2.0)**: `FastConformer Encoder -> Lightweight Transformer AED Decoder + Native Word Timestamp & Alignment Head (2.0B flagship + 450M Nano, 14 languages, [Non-Streaming])`.

Its key delta breaks the myth that offline accuracy crowns require huge LLMs. Pairing an optimized FastConformer encoder with a streamlined AED decoder, the `2.0B` flagship leads **Revised 9-Set (with URGENT24, single H200)** at **`4.97%` average WER** (`4.39%` across the 7 public sets, `6.77%` on URGENT24) and **`8,718×` RTFx**. Its `450M` sibling `cohere-transcribe-2.0-nano` hits **`5.77%` 9-Set WER** at **`20,472×` RTFx** while keeping native word timestamps and forced alignment. Its clear boundary is **`[Non-Streaming]`** full-utterance decoding across `14` languages.

**3. `NVIDIA Nemotron-3.5-Transcribe-30B-A4B [Non-Streaming]` (1-Hour MoE Multitask Flagship)**

> **3-Second Skeleton Anchor Card · Nemotron-3.5-Transcribe-30B-A4B (HF `nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B`, OpenMDW-1.1)**: `Long-Context Audio Encoder -> Sparse MoE Language Backbone (30B total / 4B active per step, up to 1-hour context, 40-lang ASR + 31-lang AST + Diarization, [Non-Streaming])`.

Its core delta collapses multi-model meeting pipelines into one single-pass hour-long window. Activating only `4B` parameters per token inside a `30B` sparse MoE, it jointly outputs `40`-language ASR, `31`-language AST, and speaker labels across full 1-hour context, posting **`6.13%` 9-Set WER** (`5.51%` 7-public) at **`473×` RTFx** on H200. Two boundaries apply before deployment: it is **`[Non-Streaming]`** with a `30B` memory footprint (requiring quantization or multi-GPU serving), and weights follow **OpenMDW License Agreement v1.1**, which demands commercial review.

**4. `Meta Omnilingual ASR` (1,600+ Language Long-Tail Frontier)**

> **3-Second Skeleton Anchor Card · Meta Omnilingual ASR (`arXiv:2511.09690`, GitHub `facebookresearch/omnilingual-asr`, Apache-2.0)**: `Large-Scale Self-Supervised Multilingual Audio Encoder (fairseq2) -> Dual Decoder Families (300M–7B CTC and LLM-ASR) -> 1,600+ Human Languages with Zero/Few-Shot Context Adaptation`.

While mainstream flagships stop at `14` to `100` high-resource languages, `Meta Omnilingual ASR` pushes open speech recognition past **`1,600+` languages**, spanning `300M` lightweight CTC to `7B` contextual LLM-ASR with low-resource tonal and few-shot adaptation. It is not meant to beat specialized models on bulk English or Mandarin throughput, yet whenever a product needs cold-start coverage for African, South Asian, Latin American, or minority languages, it provides the strongest open foundation available.

> **Offline Factory Config Verification**: All six original factory config files analyzed in this chapter (`Whisper-v3-Turbo`, `Parakeet-TDT-0.6B-v3`, `SenseVoice-Small`, `Qwen3-ASR-1.7B` config and chat template, and `Voxtral-Mini-4B-Realtime`) reside in `assets/configs/specimens/`, with field indexes and SHA-256 checksums recorded in [`CONFIGS_MANIFEST.json`](../assets/configs/specimens/CONFIGS_MANIFEST.json). Expand the micro-simulator below to compare CTC collapsing, standard RNN-T, and TDT frame-skipping step by step.

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim04_ctc_rnnt_lattice.html?embed=1&amp;tab=rnnt&amp;lang=en" data-sim-title="Sim-04 True-Kernel Lab: CTC Path Collapsing and RNN-T / TDT 2D Lattice Frame-Skipping">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Micro-Simulator: Sim-04 True-Kernel Lab — CTC Collapsing and RNN-T / TDT 2D Lattice Skipping
      <span class="sim-embed-sub">On-demand load · Compare single-pass CTC, frame-by-frame RNN-T, and Parakeet-TDT diagonal jumps (d=0..4) in live latency and step count</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Expand Interactive Simulator</button>
      <a href="../assets/readme/lab/sim04_ctc_rnnt_lattice.html?tab=rnnt&amp;lang=en" target="_blank" rel="noopener">Open in New Window</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

---

<a name="sec-7-6"></a>

## 7.6 Twelve-Field Architecture Comparison Cards and Timeless Selection Decision Tree

Placing all ten flagship and frontier coordinates side by side makes one engineering truth clear: no single model wins everywhere, and good selection matches physical constraints. To keep tables readable on both print pages and phones, the 12 core evaluation fields split cleanly into Card A (**physical skeleton and licensing**, 6 fields) and Card B (**latency circuits, isolated-protocol metrics, and failure boundaries**, 6 fields).

<a name="sec-7-6-1"></a>

### 7.6.1 Architecture Card A: Backbone, Frame Rate, Vocabulary, and Licensing

| Model (Total / Active Params) | Route and Encoder Backbone | Encoded Rate and Subsampling | Decoder / Output Head | Languages and Tasks | Code / Weight License |
|---|---|---|---|---|---|
| **Whisper-large-v3 / v3-Turbo** (1.55B / 809M) | AED; 32L pure Transformer (128-Mel) | `50 Hz` (`2×` Conv) | 32L / 4L Transformer AED (`51,866` vocab) | 99 langs (v3 adds Cantonese = 100 tags) ASR + X-to-En (Turbo: ASR only) | MIT / MIT |
| **Parakeet-TDT-0.6B-v3** (0.6B) | TDT transducer; 24L FastConformer | `12.5 Hz` (`8×` depthwise conv) | 2L LSTM (640-d) + TDT (`d=0..4`, `8,193` vocab) | 25 European ASR + punctuation and word timestamps | Apache-2.0 / CC-BY-4.0 |
| **Canary-1B-v2** (~1B) | AED; 32L FastConformer | `12.5 Hz` (`8×` depthwise conv) | 8L Transformer AED | 25 European ASR + bidirectional AST | Apache-2.0 / CC-BY-4.0 |
| **SenseVoice-Small** (~234M) | NAR CTC; 50L SAN-M + 20L TP | `16.7 Hz` (LFR `m=7, n=6`) | Single-pass CTC + 4 prepended task queries | Zh/En/Yue/Ja/Ko ASR + LID + SER + AED | **MIT** / FunASR open license |
| **Granite-5.0-470M-TurboCTC** (470M) | NAR CTC; 16L Pyramidal Conformer | Low-rate pyramidal subsampling | Single-pass CTC (`16,384` punctuated/cased BPE) | 7-lang ultra-fast robust ASR (EN-v1 / multilingual) | Apache-2.0 / Apache-2.0 |
| **FireRedASR2S** (AED + LLM full stack) | Full-stack cascade; FireRedVAD + Conformer + LLM | `12.5–25 Hz` (dual track) | Dual AED and LLM engines + FireRedPunc | Mandarin + 19 Chinese dialects + English | Apache-2.0 / Apache-2.0 |
| **Qwen3-ASR** (0.6B / 1.7B) | LLM-ASR; 24L dynamic-window AuT | `12.5 Hz` (`8×` 2D Conv) | 28L Qwen3 GQA (`16Q/8KV`, `151,936` vocab) | 30 core langs (52 varieties) + 22 dialects + singing | Apache-2.0 / Apache-2.0 |
| **Voxtral-Mini-4B-Realtime** (~4.4B) | Strictly causal LLM-ASR; 32L sliding encoder | `12.5 Hz` (`2×` Conv + `4×` MLP) | 26L sliding LM (`32Q/8KV`) + AdaRMSNorm | Multilingual native real-time streaming ASR | Apache-2.0 / Apache-2.0 |
| **Canary-Qwen-2.5B** (2.5B) | SALM hybrid LLM-ASR; FastConformer | `12.5 Hz` (`8×`) | Qwen3-1.7B + LoRA dual-mode adapter | English ASR + QA and summarization | Apache-2.0 / CC-BY-4.0 |
| **Cohere Transcribe 2.0** (2.0B / 450M) | AED `[Non-Streaming]`; FastConformer | Low-rate encoding | Lightweight Transformer AED + native alignment head | 14-lang offline ASR + word timestamps | Apache-2.0 / Apache-2.0 |
| **Nemotron-3.5-Transcribe** (30B / A4B) | MoE LLM-ASR `[Non-Streaming]`; long-window encoder | Long-window low rate | 30B-A4B sparse MoE (1-hour context) | 40-lang ASR + 31-lang AST + diarization | OpenMDW-1.1 |
| **Meta Omnilingual ASR** (300M–7B) | Dual line (CTC and LLM-ASR); fairseq2 | Self-supervised multilingual rate | Parallel CTC or contextual LLM decoder | **1,600+** global languages + few-shot adaptation | Apache-2.0 / Apache-2.0 |

<a name="sec-7-6-2"></a>

### 7.6.2 Architecture Card B: Streaming Circuit, Isolated-Protocol Metrics, and Failure Boundaries

| Model | Streaming and Latency Circuit | Protocol-Isolated Error Rate (% $\downarrow$) | Measured Throughput $\mathrm{RTFx}$ | Context / Hotword Support | Typical Falsifiable Failure Boundary |
|---|---|---|---|---|---|
| **Whisper-large-v3 / v3-Turbo** | Non-streaming fixed 30 s window + temp fallback | Legacy 8-Set: `7.44` / `7.83`<br>9-Set v3: `8.24`; Mandarin 4-Set: `9.86` | A100: `145.5×` / `200×`<br>H200 v3: `471×` | Short `initial_prompt` only | Short-clip zero-pad waste; silence hallucination without VAD; weak far-field Mandarin |
| **Parakeet-TDT-0.6B-v3** | Native streaming/skipping (`d=0..4`); long-audio sliding | Legacy 8-Set: `6.32`<br>9-Set: `6.95` (URGENT24 `11.50`) | A100: `3,333×`<br>H200: `14,320×` | External shallow fusion / TCPGen | 25 European languages only (no CJK); weak semantic disambiguation without biasing |
| **Canary-1B-v2** | Non-streaming utterance AED (chunk long audio) | High accuracy across 25-European ASR/AST | Lower than same-encoder TDT | Prompt slots for lang/punc | No Asian languages; autoregressive silence requires VAD protection |
| **SenseVoice-Small** | Ultra-low-latency single-pass NAR (`~70 ms/10 s`) | 5-lang speed baseline (Large Mandarin 4-Set `4.47`) | `~15×` vs Whisper-Large | No internal LLM prompt | No internal LM; trails LLM track on rare proper nouns and long syntax |
| **Granite-5.0-470M-TurboCTC** | Single-pass parallel NAR (batch throughput leader) | Paper 7-Set: `5.72` (7-lang `5.51`)<br>9-Set EN-v1: `7.41` | H100 b128: `13,715×`<br>H200: `21,435×` | No instruction prompting | Bidirectional encoder not native streaming; no Chinese dialects or prompts |
| **FireRedASR2S** | Full-stack VAD + dual track (fast AED / strong LLM) | Mandarin 4-Set mean CER: **`2.89`**<br>19 Chinese dialects: `11.55` | Depends on AED vs LLM track and concurrency | LLM-track contextual correction | Vulnerable to upstream VAD misses; strength centered on Mandarin/dialects/English |
| **Qwen3-ASR** (0.6B / 1.7B) | Dynamic-window AuT for streaming and 20 min offline | 9-Set 1.7B: 6.15 (7-public 5.75; Mid-2026 7-Set 5.59)<br>AISHELL-2: `2.71` / SpeechIO: `2.88` | H200 1.7B: `836×`<br>0.6B C=128: `2,000×` | Native `system`-prompt hotwords | No monotonic blank guard (needs VAD in streaming); word alignment needs Aligner |
| **Voxtral-Mini-4B-Realtime** | Strictly causal sliding + AdaRMSNorm `240/480/960 ms` | Strong multilingual live streaming curve | Built for flat-memory live streaming | Sliding long text context | Fixed `12.5 Hz` tick lowers offline batch RTFx; `240 ms` sensitive to fast speech |
| **Canary-Qwen-2.5B** | Non-streaming hybrid encoder-LLM | Legacy 8-Set: **`5.63`** | A100: `418.3×` | Strong QA/summarization prompts | English offline focus; non-streaming and heavier VRAM than pure TDT |
| **Cohere Transcribe 2.0** | `[Non-Streaming]` high-accuracy offline batch | 9-Set: **`4.97`** (7-public **`4.39`**, URGENT24 `6.77`) | H200: `8,718×`<br>Nano: `20,472×` | Strong offline encoder | Not natively causal streaming; limited to 14 languages |
| **Nemotron-3.5-Transcribe** | `[Non-Streaming]` 1-hour single-pass window | 9-Set: `6.13` (7-public `5.51`) | H200: `473×` | 1-hour global cross-sentence context | High `30B` VRAM entry; non-streaming; requires OpenMDW-1.1 legal check |
| **Meta Omnilingual ASR** | Dual CTC fast / LLM-ASR offline tracks | 1,600+ language long-tail frontier | Spans 300M–7B tiers | Few-shot context language adaptation | Built for global long tail rather than peak English/Mandarin bulk speed |

![Figure 7-11 End-to-end Encoder-Adapter-LLM speech recognition pipeline and adapter taxonomy](../figures_en/fig104_concept_llm_asr_pipeline.png)

*Figure 7-11 summarizes the complete topology from `16 kHz` audio through VAD gating, low-rate encoders, adapters, LLM decoding, and post-ASR ITN—aligning layer by layer with the selection tree below.*

<a name="sec-7-6-3"></a>

### 7.6.3 Timeless Architecture Selection Tree (Version-Independent Physical Criteria)

Model names rotate every year, yet five physical questions govern architecture choice permanently. At project kickoff, walk this tree to lock your primary paradigm, then consult Cards A and B for current compliant weights:

```text
Q1. Do you have a hard real-time first-token latency budget (e.g., voice call / live captions < 500 ms)?
 |-- YES --> Q2. Do you need LLM-level semantic repair and runtime latency tuning?
 |            |-- YES --> [Strictly Causal Sliding LLM-ASR] (e.g., Voxtral-Mini-4B-Realtime)
 |            |           or [Dynamic-Window AuT LLM-ASR + Streaming VAD + LCP Stabilizer] (e.g., Qwen3-ASR)
 |            |-- NO  --> [8x Causal FastConformer / Zipformer + TDT Transducer] (e.g., Parakeet-TDT)
 |                        If compute is ultra-tight and you need emotion/event tags --> [NAR SAN-M + CTC] (SenseVoice)
 +-- NO (Offline batch / QA auditing / meeting archives)
      +--> Q3. What is your top priority: lowest per-minute GPU cost, or peak accuracy / dialects / 1h context?
            |-- Peak throughput & near-zero hallucination --> [Pyramidal Large-Vocab NAR TurboCTC] (Granite-5.0-TurboCTC)
            |                                                or [TDT Frame-Skipping Transducer] (Parakeet-TDT-0.6B-v3)
            |-- Peak offline English/multilingual WER    --> [FastConformer + Compact AED] (Cohere Transcribe 2.0)
            |-- Mandarin, Chinese dialects & singing     --> [Full-Stack VAD+LLM] (FireRedASR2S) or [AuT+Qwen3] (Qwen3-ASR-1.7B)
            |-- Single-pass 1-hour multitask context     --> [Long-Context Sparse MoE] (Nemotron-3.5-Transcribe-30B-A4B)
            +-- Ultra-low-resource cold start (> 100 lg) --> [1,600+ Lang SSL Multilingual Family] (Meta Omnilingual ASR)
```

Picking the right backbone solves only half the production problem. The moment any model meets live traffic, five deep engineering challenges arrive: millisecond word-level forced alignment, dynamic hotword injection without hijacking ordinary words, flicker-free streaming captions with semantic ITN, diagnosing 14 subtle production failure modes, and simultaneous speech translation across reordered grammars. [Chapter 8 · ASR Engineering, Forced Alignment, Diagnostics, and Simultaneous Speech Translation](08_asr-engineering-alignment-and-st.md) tackles each of those battlegrounds next.

---

<a id="sec-7-7"></a>
<a name="sec-7-7"></a>

## 7.7 Practice Exercises and Thought Questions

> The problems below test core architectural mechanics, config reverse-engineering, equation-level scaling checks, and deployment selection. Full step-by-step solutions and verification scripts belong to the Vol.1 exercise track.

- <a id="q-e07-01"></a>**`E07-01` (Subsampling Factor and Attention Matrix Scaling)**: A `24 s` utterance at `16 kHz` is converted to `10 ms`-hop log-Mel frames. Compute the encoder self-attention sequence length $T_{\mathrm{enc}}$ for `Whisper-large-v3` (`2×` subsampling padded to its fixed `30 s` window) versus `Parakeet-TDT-0.6B-v3` (`8×` subsampling over actual duration), and find the ratio of single-layer global attention matrix elements between the two.
- <a id="q-e07-02"></a>**`E07-02` (Reverse-Engineering Streaming Latency from `config.json`)**: Inspect [`18_voxtral_mini_4b_realtime_2602_config.json`](../assets/configs/specimens/18_voxtral_mini_4b_realtime_2602_config.json) using `audio_length_per_tok`, `downsample_factor`, `default_num_delay_tokens`, `sliding_window`, and GQA head counts. Derive (1) encoder frame rate and post-projector token rate in Hz, (2) default streaming latency in ms plus $\tau_{\mathrm{delay}}$ values for `240 ms` and `960 ms`, and (3) rolling KV-cache history length in seconds for both the audio encoder and language backbone.
- <a id="q-e07-03"></a>**`E07-03` (Whisper Three-Gate Boundary Decision)**: On a `30 s` window hypothesis, UTF-8 text length is `360` bytes, `zlib`-compressed length is `120` bytes, mean log-probability is $\mathrm{avg\_lp} = -0.65$, and $p_{\mathrm{no\_speech}} = 0.15$. Plug into Equation `(7-2)` to determine the triggered action, explain why hitting `skip-silence` suppresses temperature fallback, and explain why $p_{\mathrm{no\_speech}}$ alone cannot catch phrase repetition.
- <a id="q-e07-04"></a>**`E07-04` (Physical $U \le T$ Limit of Large-Vocabulary TurboCTC)**: Suppose a fast talker speaks `4.5` English words per second into an `8×`-subsampled `12.5 Hz` encoder. Compare the minimum legal CTC frames needed per `10 s` (ignoring consecutive duplicates) under a character vocabulary (`5.5` chars/word) versus a `16,384`-unit BPE vocabulary (`1.15` subwords/word), explaining why `Granite-Speech-5.0-470M-TurboCTC` relies on large BPE units on a low-rate pyramid.
- <a id="q-e07-05"></a>**`E07-05` (Cross-Protocol Error Audit and License Verification)**: A design slide claims: (1) "`Qwen3-ASR-1.7B` (`5.59%` WER) beats `Parakeet-TDT-0.6B-v3` (`6.95%` WER) by `1.36` absolute points on short English speech"; and (2) "`SenseVoice` and `Nemotron-3.5-Transcribe-30B-A4B` are both Apache-2.0 and need no legal review." Using this chapter's records, identify the protocol-mixing error and license mistakes, then write an accurate replacement.
- <a id="q-e07-06"></a>**`E07-06` (End-to-End Architecture Selection Design)**: Design private ASR stacks for two contrasting products. Scenario A processes `20,000` hours/day of offline English contact-center QA needing lowest H200 cost, zero silence hallucination, and native punctuation. Scenario B captions live Mandarin-English, Cantonese, and Sichuanese streams with `< 600 ms` first-token latency and `80` dynamic product hotwords per stream. Apply §7.6.3's decision tree to specify each primary architecture, required front-end guardrails, and one falsifiable failure boundary.

---

## Further Reading and Primary References

1. **Multilingual Weak-Supervision AED and Pruning Distillation**: Radford, A. et al. (2022), *Robust Speech Recognition via Large-Scale Weak Supervision (Whisper)* (`arXiv:2212.04356`); Cohere Labs (2026), *cohere-transcribe-2.0: Robust speech recognition with timestamps* (`arXiv:2612.19230`).
2. **Conformer, FastConformer, and TDT Transducers**: Gulati, A. et al. (2020), *Conformer* (`arXiv:2005.08100`); Rekesh, D. et al. (2023), *Fast Conformer with Linearly Scalable Attention for Efficient Speech Recognition* (`arXiv:2305.05084`); Graves, A. (2012), *Sequence Transduction with Recurrent Neural Networks* (`arXiv:1211.3711`); Xu, H. et al. (2023), *TDT* (`arXiv:2304.06795`); Sekoyan, M. et al. (2025), *Canary-1B-v2 & Parakeet-TDT-0.6B-v3* (`arXiv:2509.14128`).
3. **Non-Autoregressive Multitask and Distilled Ultra-Fast CTC**: An, K. et al. (2024), *FunAudioLLM: Voice Understanding and Generation Foundation Models (SenseVoice)* (`arXiv:2407.04051`); IBM Research (2025), *Granite-Speech* (`arXiv:2505.08699`); IBM Research (2026), *Design of the IBM Granite 5.0 TurboCTC ASR Model* (`arXiv:2609.20104`).
4. **Chinese Industrial Full-Stack and Multilingual LLM-ASR**: Xu, K. et al. (2025), *FireRedASR* (`arXiv:2501.14350`); Xu, K. et al. (2026), *FireRedASR2S* (`arXiv:2603.10420`); Shi, X. et al. (2026), *Qwen3-ASR Technical Report* (`arXiv:2601.21337`); Ma, Z. et al. (2024), *SLAM-ASR* (`arXiv:2402.08846`); Bai, Y. et al. (2024), *Seed-ASR* (`arXiv:2407.04675`).
5. **Strictly Causal Streaming LLM-ASR and 1,600+ Language Frontier**: Mistral AI (2025), *Voxtral* (`arXiv:2507.13264`); Mistral AI (2026), *Voxtral Realtime* (`arXiv:2602.11298`); Meta AI (2025), *Omnilingual ASR: Open-Source Multilingual Speech Recognition for 1600+ Languages* (`arXiv:2511.09690`); NVIDIA Model Cards: `nvidia/canary-qwen-2.5b`, `nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B`.
