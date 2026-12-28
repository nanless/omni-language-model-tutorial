# Vol. 7 Unified System-Design Capstones (`CAP-01`–`CAP-16`)

🌐 [简体中文](../exercises/capstones.md) ｜ **English**

> **Scope**: This volume brings together all **16 architecture-level system-design capstones** (12 upgraded from the legacy `v2.1.0` series plus 4 newly added in `v3.0`). Together they span front-end clock divergence, dialect streaming ASR, omni-backbone VRAM budgets, pluggable codecs, 16-step full-duplex telephony, voice-agent rollback and serving, million-hour pretraining, online RL, defense-in-depth safety compliance, full-stack evaluation, streaming acoustic generation, and embodied emergency stop. Every capstone follows a uniform five-part structure (scenario constraints, intuition traps, architecture and budgets, trade-offs and degradation, acceptance gates and a 100-point rubric) without consuming chapter CLI exercise IDs. Canonical anchors run `#cap-01` through `#cap-16`, and the 12 inherited capstones retain conflict-free legacy anchors `#legacy-cap-XX`.

---

## Master Index of All 16 System-Design Capstones

| ID | Vol. / Ch | Core Design Problem | Key Quantitative Redlines | Lineage |
| :---: | :---: | :--- | :--- | :---: |
| [`CAP-01`](#cap-01) | `V1` `Ch 02–03` | Multi-hardware capture, `62.5 ppm` drift, and dual-branch AEC split | Front end `<= 40 ms`, `60 min` zero unlock, `15.63 KiB` | New in `v3.0` |
| [`CAP-02`](#cap-02) | `V1` `Ch 04–07` | 1,200-hour dialect/code-switching streaming ASR (FastConformer/TDT/LLM) | `A800` `32` streams, `<= 320 ms`, `MER <= 8.5%` | New in `v3.0` |
| [`CAP-03`](#cap-03) | `V1` `Ch 08–09` | Multilingual meeting ASR, alignment, hotwords, ST, and diarization/AVSR | `1×A800` `16` streams, source `<= 450 ms`, `LAAL <= 1.8 s` | Legacy `CAP-04` |
| [`CAP-04`](#cap-04) | `V2` `Ch 12–14` | Multi-stream interleaving and Thinker–Talker (TMRoPE/DeltaNet/MoE) | `TTFA <= 260 ms`, `2 fps`, cloud `8` streams + edge `16 GiB` | Legacy `CAP-06` |
| [`CAP-05`](#cap-05) | `V2` `Ch 10–11, 15–16` | Sarcasm QA anti-Audio-Blind reasoning and AudioSAE/SARSteer | `50,000` calls/day, miss rate `< 8%`, `0` over-refusals | Legacy `CAP-07` |
| [`CAP-06`](#cap-06) | `V3` `Ch 17` | Low-bitrate pluggable codec, Split-RVQ tone fidelity, and interface | Encode `<= 80 ms`, vocode `<= 100 ms`, KV `~1 GiB` | Legacy `CAP-03` |
| [`CAP-07`](#cap-07) | `V3` `Ch 18` | WebRTC/NetEQ + PBFDAF AEC3 + semantic sVAD 16-step gateway | Stop `<= 180 ms`, turn `<= 280 ms`, backchannel `< 2%` | New in `v3.0` |
| [`CAP-08`](#cap-08) | `V3` `Ch 19–20` | `200 ms`-class full-duplex speakerphone selection and 4-layer licenses | `-8 dB/+45 ms` `0` self-barge, stutter `< 5%`, `RTT=320 ms` | Legacy `CAP-09` |
| [`CAP-09`](#cap-09) | `V3` `Ch 21` | Cafe full-duplex, `played_ms` rollback, and idempotent MCP/SAGA | `5%` loss, `P95 <= 500 ms`, `100k min/mo` | Legacy `CAP-10` |
| [`CAP-10`](#cap-10) | `V3` `Ch 22` | A800/H100 and edge `200 ms` three-pool serving and quantization | `B=32` at 8K, `TTFA <= 200 ms`, `>= 15 GiB` headroom | Legacy `CAP-14` |
| [`CAP-11`](#cap-11) | `V4` `Ch 23–24` | 1M-hour dual-track curation, `varlen` packing, and 500-sample SFT | Zero taint, `~2%` padding, zero text-reasoning drop | Legacy `CAP-11` |
| [`CAP-12`](#cap-12) | `V4` `Ch 25–26` | Async rollout, six optimizers, and MGRD/AudioRubrics post-training | `4×80 GiB` (7B) / `8×80 GiB` (30B-A3B) | Legacy `CAP-13` |
| [`CAP-13`](#cap-13) | `V4` `Ch 27–28` | Thinker guardrails (CADV/AudioGuard/SARSteer) and 7 regulations | In-car `<= 320 ms`, `0` emergency false-blocks, $z \ge 5.0$ | New in `v3.0` |
| [`CAP-14`](#cap-14) | `V5` `Ch 29–34` | Anti-contamination, debiasing, 2-day MVP, and 4-layer eval platform | Triple split, `SIM-o`/same-panel CMOS, `FAD_∞` | Legacy `CAP-15` |
| [`CAP-15`](#cap-15) | `V6` `Ch 35–36` | High-concurrency low-TTFA streaming TTS (OT-CFM/MaskGCT) and sep. | `64` streams, `TTFA <= 180 ms`, `RTF_steady < 0.45` | Legacy `CAP-05` |
| [`CAP-16`](#cap-16) | `V6` `Ch 37` | Far-field array bridge, audio-driven avatar, and embodied E-stop | `4`-mic coherent, `90 Hz` `[-60,+40] ms`, stop `< 50 ms` | Legacy `CAP-19` |

---

<a id="cap-01"></a>

## CAP-01: Multi-Hardware Capture, `62.5 ppm` Clock Drift, and Dual-Branch Low-Latency AEC Gateway

> **Related Chapters**: [Chapter 2](../chapters_en/02_audio-io-physics-classical-features.md), [Chapter 3](../chapters_en/03_front-end-enhancement-aec-kws-vad.md).

#### 1. Scenario and Hard Constraints

A living-room and conference-room audio gateway must ingest a USB microphone (measured at `48,003 Hz`) paired with TV playback (`48,000 Hz`, $\mathrm{SRO} = 62.5\ \mathrm{ppm}$), an internal mic, and an `8 kHz` `G.711` telephony leg. The gateway must support one-shot wake-plus-command utterances and domestic alarm sensing simultaneously. Hard constraints: total front-end latency **`<= 40 ms`**; `60 min` of continuous playback maintaining **`ERLE >= 25 dB`** with zero unlock; noise-only spectral kurtosis **`< 15`**; **`0%`** first-syllable wake truncation; and **`>= 98%`** recall on `3.2 kHz` smoke alarms.

#### 2. Intuition Traps and Counterexamples

1. **Short-window AEC breaks under crystal drift alongside numeric windowing bugs**: A `128`-tap AEC (`8.0 ms` at `16 kHz`) loses alignment at `62.5 ppm`. By `10 s` (`30` drifted samples), uncompensated ERLE drops to **`-4.29 dB`**. By `3 min`, drift reaches **`540` samples** (`11.25 ms`, or **`180` taps**), pushing the main echo peak completely outside the filter window and causing permanent howlback. Dividing `int16` by `32767.0` instead of `32768.0` overflows `-32768`, while a symmetric Hann window breaks squared `COLA` and injects frame-edge ripple.
2. **Single-path aggressive denoising destroys alarms, harms ASR, and creates a `G.711` dead band**: Over-aggressive spectral subtraction zeroes `86.14%` of noise-only bins, spikes kurtosis to **`150.36`** (musical-noise droplets), triggers `SE-ASR Mismatch`, and strips both `3.2 kHz` alarms and `4–7 kHz` fricatives. Zero-padding `3.4 kHz` narrowband `G.711` audio into a `16 kHz / 400 / 128-Mel` front end creates a dead high-frequency band that skews feature normalization.

#### 3. Reference Architecture and Quantitative Budget

Pipeline: `[48,003 Hz USB mic] -> int16/32768.0 + DC high-pass -> online SRO + linear ASRC -> PBFDAF linear/neural AEC -> dual-branch split`. **Branch A** mixes back observed wet residual at $\eta_{\mathrm{wet}} \in [0.15, 0.30]$ with a `0.5 s` pre-roll ring buffer feeding the main audio encoder. **Branch B** runs strong DeepFilterNet cleanup strictly for KWS and a four-state Schmitt-trigger VAD.

$$
\varepsilon_{\mathrm{sro}} = \frac{f_{s,\mathrm{act}} - f_{s,\mathrm{nom}}}{f_{s,\mathrm{nom}}}, \qquad
\Delta t(D) = \varepsilon_{\mathrm{sro}} D, \qquad
\Delta L_{\mathrm{tap}}(D) = f_{s,\mathrm{aec}}\,\Delta t(D)
$$

Here, $f_{s,\mathrm{nom}}=48{,}000\ \mathrm{Hz}$ and $f_{s,\mathrm{act}}=48{,}003\ \mathrm{Hz}$ denote the nominal and actual sample rates, $\varepsilon_{\mathrm{sro}}=6.25\times 10^{-5}$ is the fractional drift, $D$ is elapsed duration in seconds, and $\Delta t, \Delta L_{\mathrm{tap}}$ denote the cumulative time shift and `16 kHz` tap offset.

- **Clock, latency, and memory budget**: Linear ASRC rescues `10 s` ERLE from `-4.29 dB` to **`+58.18 dB`** (a `+62.47 dB` net gain). End-to-end front-end latency sums DMA `10` + ASRC `4` + AEC `10` + Branch B `6` + Schmitt `4` = **`34 ms <= 40 ms`**. The Branch A `0.5 s` pre-roll buffer at post-AEC `16 kHz int16` uses **`15.63 KiB`**. Capping Wiener smoothing at $\alpha_{\mathrm{dd}} \le 0.90$ preserves plosives, and tagging `G.711` streams as `narrowband_8k` masks the `> 3.4 kHz` dead band.

#### 4. Trade-Offs and Degradation Playbook

| Decision Area | Recommended Design | Rejected Practice | Extreme-Load Degradation |
| :--- | :--- | :--- | :--- |
| **Clock and denoising** | SRO + ASRC; split after AEC | Sample dropping; denoise before AEC | If drift `> 150 ppm`, widen to `256` taps; on overload, pass `y_aec` on Branch A |
| **Wake and narrowband** | `15.63 KiB` pre-roll; explicit `8k` tag | Start recording post-wake; blind `16k` zero-pad | Under tight memory, trim pre-roll to `0.35 s` (`10.94 KiB`); enable high-band mask |

#### 5. Acceptance Gates and Self-Assessment Rubric

Gates: `62.5 ppm` drift injection holds `ERLE >= 25 dB` for `60 min`; `-32768` maps exactly to `-1.0` with periodic Hann `COLA` error `< 1e-6`; noise-only kurtosis stays `< 15`; `100` one-shot utterances show zero truncation; and `3.2 kHz` alarm recall reaches `>= 98%`.

<details><summary>100-Point Self-Assessment Rubric (CAP-01)</summary>

| Dimension | Points | Full-Credit Criteria |
| :--- | :---: | :--- |
| **1. SRO and ASRC** | `25` | Computes 3-min drift of `540` samples / `180` taps exceeding `128` taps, and shows ASRC recovering `+58.18 dB` ERLE |
| **2. Dual-Branch Split Contract** | `25` | Runs AEC first, then splits into Branch A (wet mix keeping alarms/fricatives) and Branch B (heavy cleanup for KWS/VAD), explaining `SE-ASR Mismatch` |
| **3. Latency, Memory, Features** | `25` | Closes `34 ms` budget, `15.63 KiB` pre-roll, `32768.0` scaling, periodic `COLA`, kurtosis `150.36 -> < 15`, and `G.711` dead-band masking |
| **4. Gates and Degradation** | `25` | Covers `60 min` soak, one-shot and alarm regression suites, and overload or unlock fallback paths |

</details>

---

<a id="cap-02"></a>

## CAP-02: 1,200-Hour Multi-Dialect and Code-Switching Streaming ASR (FastConformer / TDT / LLM-ASR) with Hotword Biasing

> **Related Chapters**: [Chapter 4](../chapters_en/04_continuous-audio-encoders-alignment.md), [Chapter 5](../chapters_en/05_self-supervised-speech-audio-ssl.md), [Chapter 6](../chapters_en/06_streaming-asr-core-algorithms.md), [Chapter 7](../chapters_en/07_flagship-asr-architectures.md).

#### 1. Scenario and Hard Constraints

A financial and public-sector contact center handles Mandarin, Cantonese, Sichuanese, Minnan, and Chinese–English code-switching. The team holds **`1,200 h`** of anonymized transcripts and **`2,000`** per-tenant hotwords. Hard constraints: a single **`A800 (80 GiB, sm_80)`** hosts **`32`** commercially clean open-source streams; display latency **`<= 320 ms`** with zero `[final]` rollbacks; overall **`MER <= 8.5%`**; hotword recall **`>= 92%`** with clean-set false positives **`< 0.3%`**; and `> 15 s` silence hallucination **`< 1%`**.

#### 2. Intuition Traps and Counterexamples

1. **Chunking an offline AED model and stuffing all `2,000` hotwords into the prompt**: Sliding-window chunking on a `30 s` offline encoder-decoder truncates words at chunk boundaries and triggers silence hallucinations. Concatenating `2,000` hotwords into an `LLM-ASR` prompt injects `12,000` prefill tokens, pushing first-token latency past `900 ms` while diluting attention and lowering recall.
2. **Unbounded RNN-T, zeroed cross-chunk caches, and whitespace `WER` on Chinese**: Without a per-frame emission cap, RNN-T loops indefinitely on prolonged dialect vowels. Zero-padding chunk boundaries in a causal encoder creates periodic spikes. Scoring Chinese–English speech with whitespace-delimited `WER` distorts error rates by **`> 40 pp`**, making **`MER`** mandatory.

#### 3. Reference Architecture and Quantitative Budget

Dual-track pipeline: `[16 kHz] -> neural VAD -> 8x downsampled 12.5 Hz Stateful FastConformer (cross-chunk ring cache)`. The **fast track** runs `Parakeet-TDT / TurboCTC` with a `2,000`-term `TCPGen` prefix trie, a three-rule endpointer, and `LCP` stabilization. The **slow track** triggers only at utterance end on heavy-accent segments via `RMSNorm` norm calibration, `Qwen3-ASR / FireRedASR2S`, and `Top-20` phoneme-retrieved hotwords.

$$
\mathrm{EmitFinal} = \mathbb{I}(s_{\mathrm{trail}} \ge D_{\mathrm{ep},1} \land \neg h_{\mathrm{sp}}) \;\lor\; \mathbb{I}(s_{\mathrm{trail}} \ge D_{\mathrm{ep},2} \land h_{\mathrm{sp}}) \;\lor\; \mathbb{I}(d_{\mathrm{utt}} \ge D_{\mathrm{ep},3})
$$

Here, $s_{\mathrm{trail}}$, $h_{\mathrm{sp}}$, and $d_{\mathrm{utt}}$ denote trailing silence duration, the speech-emitted flag, and cumulative utterance length. Setting thresholds to `1.80 s / 0.45 s / 12.0 s` avoids hanging on silence, tolerates `0.30 s` breaths, and prevents monologues from overflowing buffers.

- **Latency and VRAM budget**: Fast-track latency totals `160` ms chunk + `22` ms encode + `18` ms `TDT` (max skip `4`, max emit `2`) and `TCPGen` + `50` ms `LCP` + `25` ms network = **`275 ms <= 320 ms`**. On one `A800 (sm_80)` in `BF16` (no native `FP8`), memory totals `1.12` GiB fast track + `2.4` GiB for `32` stream states + `13.0` GiB slow track and KV + `6.0` GiB workspace = **`~22.5 GiB`**. Two-stage fine-tuning on `1,200 h` mixes `25%` standard Mandarin and English replay. `TCPGen` applies zero bias on trie misses, while the slow track caps hotwords at `Top-20` (`< 150` tokens).

#### 4. Trade-Offs and Degradation Playbook

| Architecture Path | `FastConformer-TDT + TCPGen` | `CIF-Paraformer` | `Encoder-Projector-LLM` |
| :--- | :--- | :--- | :--- |
| **Latency and hotwords** | `160–280 ms`; `2,000+` terms, FP `< 0.3%` | Fast parallel decode; needs strict VAD | Strong end-of-turn accent repair; cap `Top-20` |
| **Overload degradation** | Above `85%` GPU load, shed slow track to hold `32` streams `<= 320 ms` | Tighten trailing-silence and max-utterance caps to bound tail latency | Above `85%` load, throttle or bypass slow rescoring except on high-uncertainty turns |

#### 5. Acceptance Gates and Self-Assessment Rubric

Gates: report `MER/CER` separately across all five dialect subsets with composite **`<= 8.5%`**; hot-reload `2,000` hotwords in `< 2 s` with recall `>= 92%` and `< 0.3%` false positives on `500` clean utterances; hold `32`-stream `P95 <= 320 ms` with zero rollbacks; and keep `25 s` silence hallucination `< 1%`.

<details><summary>100-Point Self-Assessment Rubric (CAP-02)</summary>

| Dimension | Points | Full-Credit Criteria |
| :--- | :---: | :--- |
| **1. Dual-Track Streaming** | `25` | Combines `12.5 Hz` stateful `FastConformer` + `TDT` fast track, utterance-end `LLM-ASR` (`RMSNorm` calibrated), and three-rule endpointing |
| **2. Anti-Overbiasing Hotwords** | `25` | Pairs `TCPGen` prefix trie with slow-track `Top-20` retrieval (no full-list prompt dump) and enforces `< 0.3%` clean-set FP |
| **3. Latency, VRAM, Fine-Tuning** | `25` | Closes `275 ms <= 320 ms`, `~22.5 GiB` on `sm_80` (`BF16`), and `1,200 h` fine-tuning with `25%` replay |
| **4. Metrics and Degradation** | `25` | Locks `MER/CER` (exposing `> 40 pp` Chinese whitespace `WER` distortion), symmetric normalization, silence guard, and fast-track fallback |

</details>

---

<a id="cap-03"></a>
<a id="legacy-cap-04"></a>

## CAP-03: Multilingual Meeting ASR, Hotword Alignment, Simultaneous Translation, and Diarization/AVSR

> **Related Chapters**: [Chapter 8](../chapters_en/08_asr-engineering-alignment-and-st.md), [Chapter 9](../chapters_en/09_speaker-diarization-tse-avsr.md) (upgraded from legacy `CAP-04`).

#### 1. Scenario and Hard Constraints

An on-premise `60 min` enterprise meeting system handles **`8` speakers** mixing Chinese, English, and German with **`15%–20%`** overlapping barge-ins and **`500`** tenant hotwords. Hard constraints: **`1×A800 (80 GiB, sm_80)`** runs **`16`** concurrent commercially clean open-source streams (verify via [`ecosystem.html#tab-license`](../site_en/ecosystem.html#tab-license)); source captions appear in **`<= 450 ms`** with zero rollback; German-to-Chinese simultaneous translation meets **`LAAL <= 1.8 s`**; `> 15 s` silence hallucination stays **`< 2%`**; evaluation locks **`DER` + `tcpWER` ($\Delta = 5.0\ \mathrm{s}$) + `MER`**; and optional camera feeds enable lip-guided AVSR noise robustness.

#### 2. Intuition Traps and Counterexamples

1. **Failure A (`25 s` silence emits "Thank you for watching, please subscribe" and ITN rewrites "three or five people" as "35 people")**: Ungated AED or LLM-ASR models lose acoustic anchoring after `> 10 s` of silence (`AUDIORATIO < 0.2`, entropy `1.0`) and hallucinate captions. Crude regex `ITN` mangles vague numeric idioms into hard numerals, corrupting meeting minutes.
2. **Failure B (German SOV verb guessing and `12 s` overlap misses hidden by `cpWER`)**: Fixed small-$k$ `Wait-k` guesses the clause-final German verb in `"Ich habe gestern im Café einen Kaffee getrunken"`, translating "drank" as "bought" too early. Single-speaker clustering hits a `16.7%` overlap floor and drops speakers, while time-unbounded `cpWER` masks the miss through cross-time permutation matching.

#### 3. Reference Architecture and Quantitative Budget

Pipeline: `[16 kHz + lip ROI] -> neural VAD + closed-mouth negative gating -> [Streaming Sortformer / DiariZen powerset arrival-order diarization] ∥ [Parakeet-TDT / Qwen3-ASR + 500-term TCPGen + orthogonal complement projection] -> CTC word-level fusion -> post-ASR (LCP(W=4, m=2) + reduplication allowlist + REQUIRE/FORBID-ITN) -> AlignAtt / EMMA ST`.

$$
\mathrm{LAAL}(\mathbf{x}, \mathbf{y}) = \frac{1}{\tau(\lvert\mathbf{x}\rvert)} \sum_{i=1}^{\tau(\lvert\mathbf{x}\rvert)} \left( g(i) - \frac{i - 1}{\gamma_{\mathrm{ref}}} \right), \qquad
\gamma_{\mathrm{ref}} = \frac{\max(\lvert\mathbf{y}\rvert, \lvert\mathbf{y}^*\rvert)}{\lvert\mathbf{x}\rvert}
$$

Here, $\mathbf{x}$, $\mathbf{y}$, and $\mathbf{y}^*$ denote the source utterance, hypothesis translation, and reference translation, $g(i)$ is the number of source tokens read before emitting target token $i$, $\tau(\lvert\mathbf{x}\rvert)$ is the first step reading the full source, and $\gamma_{\mathrm{ref}}$ closes the short-output gaming loophole of legacy `AL`.

- **Budget and root-cause fixes**: Source latency sums `180 + 60 + 70 + 45` = **`355 ms <= 450 ms`**. `AlignAtt/EMMA` waits for content-verb alignment, holding `LAAL` at `1.45–1.72 s <= 1.8 s`. Across `16` streams on one A800, memory totals `2.8` GiB ASR + `1.6` GiB diarization + `14.2` GiB ST + `18.5` GiB context + `1.8` GiB AVSR = **`~38.9 GiB`**. Silence hallucinations are blocked via VAD, disabled context carry-over, and orthogonal complement projection; idioms use `REQUIRE/FORBID-ITN`; and TSE/AVSR mixes silent negatives to prevent closed-mouth over-extraction.

#### 4. Trade-Offs and Degradation Playbook

| Module | Recommended Design | Rejected Practice | Degradation Playbook |
| :--- | :--- | :--- | :--- |
| **Diarization, hotwords, ST** | Powerset diarization + `TCPGen` + `AlignAtt/EMMA` | Single-speaker clustering; 500-term prompt; `Wait-k` | Under load, keep source `<= 450 ms` and fall back to sentence-level ST |
| **Visual noise robustness** | Lightweight lip-motion AVSR side branch | Audio-only decoding at `-5 dB` barge-in | Smoothly zero out visual weight on camera off or occlusion |

#### 5. Acceptance Gates and Self-Assessment Rubric

Gates: `25 s` silence hallucination `< 2%`; idiom `ITN` mis-rewrites `< 0.5%`; German SOV `LAAL <= 1.8 s` with passing `BLASER 2.0`; identical symmetric normalization across systems (no mixing 8-set and 9-set); and green passes on `DER + tcpWER(5 s) + MER` plus a clean-speech rollback suite.

<details><summary>100-Point Self-Assessment Rubric (CAP-03 / Legacy CAP-04)</summary>

| Dimension | Points | Full-Credit Criteria |
| :--- | :---: | :--- |
| **1. Pipeline and Licensing** | `25` | Integrates VAD, powerset diarization (avoiding `16.7%` floor), `TCPGen`, word alignment, post-ASR, adaptive ST, and clean licenses ([HB-02 §3](../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md#sec-3)) |
| **2. Latency and VRAM Budget** | `25` | Closes source `<= 450 ms`, `16` streams on `1×A800` with headroom, and `LAAL <= 1.8 s` (rejecting legacy `AL`) |
| **3. Failure A (Hallucination/ITN)** | `20` | Diagnoses `AUDIORATIO < 0.2` / entropy `1.0` (VAD + no carry-over + orthogonal projection) and applies `REQUIRE/FORBID-ITN` |
| **4. Failure B and Verification** | `30` | Replaces `Wait-k` with `AlignAtt/EMMA`, upgrades `cpWER` to `tcpWER(5 s)` + powerset + `MER`, and locks uniform normalization and clean rollback |

</details>

---

<a id="cap-04"></a>
<a id="legacy-cap-06"></a>

## CAP-04: Multi-Stream Backbone Interleaving and Thinker–Talker (TMRoPE / DeltaNet / MoE) Memory Architecture

> **Related Chapters**: [Chapter 12](../chapters_en/12_omni-backbone-tmrope-deltanet.md), [Chapter 13](../chapters_en/13_omni-thinker-architectures-part1.md), [Chapter 14](../chapters_en/14_omni-thinker-architectures-part2.md) (upgraded from legacy `CAP-06`).

#### 1. Scenario and Hard Constraints

Two product lines must deliver real-time `2 fps` audiovisual interaction with **`TTFA <= 260 ms`**: (1) a **cloud `1×A800 (80 GiB, sm_80)`** line running commercially clean open-source models for `8` concurrent `30 min` tutoring sessions while preventing math and coding "voice tax"; and (2) an **edge `16 GiB` offline** line delivering local audiovisual speech replies with zero cloud dependency.

#### 2. Intuition Traps and Counterexamples

1. **Failure A (Sizing by active parameters, forcing `FP8` on `sm_80`, and full-GQA video KV blowup)**: Deploying `ZONOS3-Small` in BF16 based on its `3.9B` active parameters ignores its **`61B` total weights (`113.6 GiB` in BF16)** and OOMs an `80 GiB` A800 immediately. Enabling native `FP8` on `sm_80` errors out or regresses, and full GQA over `2 fps` video triggers `9x` KV growth that OOMs again by `20 min`.
2. **Failure B (Post-barge-in "amnesiac restart" and `640 ms` linear multi-codebook delay with ghosting)**: When the Thinker leads playback by 4 words and a `240 ms` barge-in fails to write back the actually played cutoff, the assistant resumes stale speech. Using linear codebook delay $\Delta_q = q - 1$ for $Q = 8$ at `12.5 Hz` pushes first-frame delay to **`640 ms`**, and a `1`-frame offset in $s - \Delta_q$ creates `80 ms` cross-band ghosting.

#### 3. Reference Architecture and Quantitative Budget

Cloud path: `[AuT 12.5 Hz + ViT 2 fps (BF16)] -> 80 ms interleaved 3D TMRoPE ([24,20,20]) -> Thinker (Qwen3-Omni-30B-A3B or W4A16/W8A16 Marlin ZONOS3-Small with 3:1 Gated DeltaNet) -> detach() + played-text write-back -> Talker (BF16) + 5L MTP + Code2Wav (234 ms)`. Edge path: `MiniCPM-o 4.5` (`9B`, `Apache-2.0`), running `4-bit` (`~6.5 GiB`) plus sliding-window KV (`4–5 GiB`, total `<= 12 GiB`).

$$
p_{\mathrm{union}}(B) = 1 - \left(1 - \frac{k}{E}\right)^B, \qquad
L_{\mathrm{delay}} = \frac{1 + \Delta_{\max}}{f_r}
$$

Here, $k$, $E$, and $B$ denote active experts per token, total experts, and batch concurrency, so $p_{\mathrm{union}}(B)$ is the per-step union expert activation ratio. The variables $\Delta_{\max}$ and $f_r = 12.5\ \mathrm{Hz}$ denote the maximum codebook delay step and frame rate, giving algorithmic first-frame latency $L_{\mathrm{delay}}$.

- **VRAM and wall-clock ledger**: Four-axis analysis (gradient impedance, voice tax, cross-modal ceiling, heterogeneous quantization) favors decoupled Thinker–Talker with `detach()` for zero voice tax. Because `sm_80` disallows native `FP8`, `ZONOS3-Small` uses **`W4A16 (~31 GiB)`** or **`W8A16 (~57 GiB) Marlin`** while keeping front ends and Talker in `BF16`. `3:1` DeltaNet cuts KV by **`75%`**, holding `8` `30 min` sessions under `62 GiB`. Edge disqualifies Llama 4 and Gemma 4 26B ([HB-02 §5](../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md#sec-5)). Interleaved `80 ms` TMRoPE locks `1:1` to `12.5 Hz` with wavelength **`> 47 min`** versus `2.18 s` for `40 ms` spacing. `5L MTP + Code2Wav` (`234 ms`, versus `1,040 ms` DiT) or RQ-Transformer (`160 ms`) plus an anti-delay unit test eliminates `80 ms` ghosting.

#### 4. Trade-Offs and Degradation Playbook

| Dimension | Decoupled Thinker–Talker (Recommended) | Native Early Fusion | Concurrency / Outage Fallback |
| :--- | :--- | :--- | :--- |
| **Voice tax and quantization** | `detach()` prevents math drift; supports mixed precision | Gradient tug-of-war hurts math; hard to tier precision | Track $p_{\mathrm{union}}(B)$ and drop video to `1 fps`; fail over to open dual lines |

#### 5. Acceptance Gates and Self-Assessment Rubric

Gates: `8` concurrent `30 min` sessions on A800 peak `< 72 GiB` with zero `FP8` errors; `P95 TTFA <= 260 ms`; zero stale continuation after `240 ms` barge-in; zero `80 ms` ghosting on anti-delay tests; and text-only math drop `< 1 pp`.

<details><summary>100-Point Self-Assessment Rubric (CAP-04 / Legacy CAP-06)</summary>

| Dimension | Points | Full-Credit Criteria |
| :--- | :---: | :--- |
| **1. Dual-Brain and Dual-Line** | `25` | Four-axis argument plus `detach()`; cloud `Qwen3-Omni-30B-A3B` or Marlin `ZONOS3-Small`, edge `MiniCPM-o 4.5` |
| **2. TMRoPE and Latency** | `20` | `80 ms` interleaving gives `> 47 min` wavelength (vs. `2.18 s` at `40 ms`) locked to `12.5 Hz`; `234 ms` vs. `1,040 ms` DiT |
| **3. Failure A (VRAM)** | `25` | Catches `61B` BF16 `113.6 GiB` OOM, switches `sm_80` to **`W4A16 (~31) / W8A16 (~57) Marlin`**, and cuts KV `75%` via `3:1` DeltaNet |
| **4. Failure B and Concurrency** | `30` | Writes back played cutoff to Thinker; replaces `640 ms` delay with RQ-Transformer (`160 ms`) / `5L MTP` + anti-delay test; models $1 - (1 - k/E)^B$ |

</details>

---

<a id="cap-05"></a>
<a id="legacy-cap-07"></a>

## CAP-05: Anti-Audio-Blind Acoustic Reasoning and AudioSAE/SARSteer Intervention for Sarcasm QA

> **Related Chapters**: [Chapter 10](../chapters_en/10_general-audio-sed-music-lalm.md), [Chapter 11](../chapters_en/11_paralinguistics-emotion-asa.md), [Chapter 15](../chapters_en/15_acoustic-reasoning-long-memory.md), [Chapter 16](../chapters_en/16_mechanistic-interp-audiosae-steer.md) (upgraded from legacy `CAP-07`).

#### 1. Scenario and Hard Constraints

A commercial quality-assurance platform audits **`50,000`** dual-channel complaint calls daily (`3–15 min` each). Target risks include polite literal sarcasm—anchored by [`sarcasm_en_ironic.wav`](../assets/audio/v2/scenes/sarcasm_en_ironic.wav) (*"Oh great, you really nailed it!"*)—and background alarms mixed with overlapping speech ([`ch07_scene_alarm_plus_voice.wav`](../codes/chapters/ch07/audio/ch07_scene_alarm_plus_voice.wav)). Hard constraints: **clean commercial licensing** excluding non-commercial `AF-Next` (`L12`, see [HB-06 §3.3](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-3-3)); sarcasm miss rate **`< 8%`**; **`0`** over-refusal drift; and exact timestamps for multi-hop reasoning.

#### 2. Intuition Traps and Counterexamples

1. **Failure A (Global pooling and `5 Hz` downsampling destroy order and event counts)**: Global mean pooling after the audio encoder makes `A -> B` and `B -> A` have cosine similarity **`1.0`** and drives frame-level IoU below **`0.20`**. Downsampling to `5 Hz` collapses `5` knocks spaced `110 ms` apart into `1–2` events.
2. **Failure B (`400`-token unanchored reasoning inverse scaling and unprojected steering damage)**: Unanchored `<think>` chains past $L^* = 44$ drop accuracy to **`50.4%`**, with audio attention falling to **`1.1%`** by `s = 500`. Adding a raw steering vector $\mathbf{v}_{\mathrm{ref}}$ at $\gamma = 2.1 > 1.8$ without orthogonal projection corrupts clean-speech WER and triggers over-refusal collapse.

#### 3. Reference Architecture and Quantitative Budget

Pipeline: `[dual-channel audio] -> >=12.5–25 Hz order-preserving front end -> per-speaker z-norm -> [dual-granularity paralinguistics + SECap] ∥ [coarse scan + replay_segment(100 fps)] -> acoustically anchored backbone (ATT/MGRD) + AudioSAE/SARSteer orthogonal layer -> verdict and timestamps`.

$$
\alpha^* = \frac{\Delta_a}{\Delta_a + \Delta_t}, \qquad
f_r \ge \frac{2}{\Delta t_{\mathrm{event}}}, \qquad
\mathbf{v}_{\mathrm{orth}} = \left(\mathbf{I} - \mathbf{Q}_{\mathrm{safe}}\mathbf{Q}_{\mathrm{safe}}^\top\right)\mathbf{v}_{\mathrm{ref}}
$$

Here, $\Delta_a = 3.2$ and $\Delta_t = 4.0$ denote acoustic and textual polarity evidence gaps, $\alpha^*$ is the critical text-dominance flip weight, $\Delta t_{\mathrm{event}} = 110\ \mathrm{ms}$ is the impulse spacing requiring minimum frame rate $f_r$, and $\mathbf{Q}_{\mathrm{safe}}$ is an orthonormal basis for the benign subspace producing the orthogonal steering vector $\mathbf{v}_{\mathrm{orth}}$.

- **Constraints and throughput**: $\alpha^* = 3.2 / 7.2 \approx \mathbf{0.444}$, so text weight is locked to $\alpha < 0.40$. Resolving `110 ms` knocks requires $f_r \ge \mathbf{18.2\ \mathrm{Hz}}$, handled by `12.5–25 Hz` coarse scanning plus `replay_segment(100 fps)`. `ATT/MGRD` keeps audio attention **`>= 0.78`** and restores accuracy to **`81.0%`**, while $\gamma \in [1.15, 1.25]$ with orthogonal projection eliminates over-refusals. Commercial candidates (`MiDashengLM-7B`, `Qwen3-Omni-Captioner`, `Step-Audio-R1`) finish `50,000` calls in 6 hours on `2×A800` with `12%` escalated to fine replay.

#### 4. Trade-Offs and Degradation Playbook

| Dimension | Recommended Design | Naive Design and Risk | Degradation Playbook |
| :--- | :--- | :--- | :--- |
| **Aggregation and safety** | Order-preserving + `100 fps` replay; `ATT/MGRD` + orthogonal steering | Global pooling; unanchored long CoT + raw $\mathbf{v}_{\mathrm{ref}}$ | Escalate only high-risk calls at peak; hard-cap `<think>` at `40` steps if inverse scaling appears |

#### 5. Acceptance Gates and Self-Assessment Rubric

Gates: report **`WA`**, **`UA`**, and **`Macro-F1`** together; pass [`sarcasm_en_sincere.wav`](../assets/audio/v2/scenes/sarcasm_en_sincere.wav) vs. [`sarcasm_en_ironic.wav`](../assets/audio/v2/scenes/sarcasm_en_ironic.wav) minimal-pair regression; pass **counterfactual audio-masking** checks against TSR shortcuts; and spot-audit open-ended hallucinations on `MISHAP-Bench`.

<details><summary>100-Point Self-Assessment Rubric (CAP-05 / Legacy CAP-07)</summary>

| Dimension | Points | Full-Credit Criteria |
| :--- | :---: | :--- |
| **1. Architecture and Licensing** | `25` | Order-preserving front end, z-norm, dual-granularity paralinguistics, anchored reasoning, `replay_segment(100 fps)`, orthogonal steering; excludes `AF-Next (L12)` |
| **2. Math and Frame Rate** | `25` | Derives $\alpha^* \approx 0.444$ (locking $\alpha < 0.40$) and `18.2 Hz` floor for `110 ms` impulses with coarse/fine two-stage frame rates |
| **3. Failures A and B** | `30` | Explains cosine `1.0` / IoU `< 0.20` / `5 -> 1–2` knock collapse; resolves $L^* = 44$ drop to `50.4%` (`1.1%` attn) via `>= 0.78` anchoring (`81.0%`), $\gamma \in [1.15, 1.25]$, and orthogonal projection |
| **4. Anti-Gaming Evaluation** | `20` | Reports WA/UA/Macro-F1, minimal-pair sarcasm regression, counterfactual masking, and `MISHAP-Bench` audits |

</details>

---

<a id="cap-06"></a>
<a id="legacy-cap-03"></a>

## CAP-06: Low-Bitrate Pluggable Neural Codec, Split-RVQ Tone Fidelity, and Thinker-to-Talker Interface

> **Related Chapters**: [Chapter 17](../chapters_en/17_pluggable-speech-output-codecs.md) (upgraded from legacy `CAP-03`).

#### 1. Scenario and Hard Constraints

The system takes `24 kHz` 16-bit PCM (`384 kbps`) and feeds a 7B–8B GQA-4 backbone (32 layers, $n_{\mathrm{kv}} = 8$, $d_k = 128$, BF16, `128 KiB/token`). Hard constraints: strictly causal encoding buffer **`<= 80 ms`** (`0 ms` lookahead); vocoder first-chunk latency **`<= 100 ms`**; **`10 min` (`600 s`)** backbone audio KV held to **`~1 GiB`**; zero collapse of Mandarin four-tone $f_0$ contours; and an asymmetric "continuous input + discrete output" pluggable interface.

#### 2. Intuition Traps and Counterexamples

1. **Failure A (Silent `N9` axis transpose on square `(1, 8, 8)` tensors)**: Sending `8` frames into an `8`-codebook decoder produces a square `(1, 8, 8)` tensor. When upstream emits `(B, T, Q)` and downstream expects `(B, Q, T)`, naive shape assertions pass silently because `T == Q == 8`, outputting harsh static.
2. **Failure B (Non-stride `2,000`-sample hard slicing and serial RVQ semantic leakage)**: Hard-slicing an offline non-causal vocoder at `2,000` samples (not a multiple of stride `1,920`) with zero padding produces periodic clicks. Unisolated serial RVQ lets acoustic residuals leak backward into semantic codes and flattens four-tone $f_0$ trajectories.

#### 3. Reference Architecture and Quantitative Budget

Pipeline: `[24 kHz PCM (B,1,1920)] -> causal SEANet encoder (S=1920) + sliding-window causal Transformer (12.5 Hz) -> parallel Split-RVQ / VQ+FSQ (WavLM distillation + f_0/tone CTC + stop_gradient, teachers stripped at deployment) -> explicit N9 src_layout -> single-step causal Code2Wav / ring cache`.

$$
C_l = (K_l - 1)\,d_l, \qquad
\Omega(\rho) = \frac{\rho}{1 - \rho}, \qquad
R_{\mathrm{bps}} = f_r \sum_{q=1}^{Q} \log_2 V_q
$$

Here, $K_l$, $d_l$, and $C_l$ denote kernel width, dilation, and causal ring-cache frames at layer $l$. The overlap ratio $\rho$ induces OLA compute overhead $\Omega(\rho)$, while $f_r = 12.5\ \mathrm{Hz}$ and codebook sizes $V_q$ give the decimal bitrate $R_{\mathrm{bps}}$.

- **Three hard ledgers**: At `12.5 Hz`, 8 codebooks yield **`1.10 kbps`** (`349x` compression), 16 codebooks yield **`2.20 kbps`** (`175x`), and Voxtral (`1×8,192` VQ + `36×21` FSQ) yields **`2.14 kbps`** (`7.6%` semantic). Encoding takes `80 ms`; decoding takes **`97 ms`** for `Code2Wav` vs. **`200 ms`** for `Mimi+Moshi` and **`1,040 ms`** for `DiT` (live voice locks at `12.5 Hz`, not `3.125 Hz`). Over `10 min` (`7,500` steps), parallel KV takes **`937.5 MiB`**, whereas flattened 8-codebook sequences explode `8x` to **`7.32 GiB`**. Enforce explicit `src_layout` plus `(1, 11, 8)` non-square unit tests for Failure A ([HB-01 §2.3](../codes/chapters/ch00/research_en/01_codecs_and_tokenizers.md#sec-2-3)), and replace `50%` OLA ($\Omega(0.5) = +100\%$ overhead with phase cancellations) with `1,920`-aligned causal ring caches for Failure B.

#### 4. Trade-Offs and Degradation Playbook

| Dimension | Recommended Design | Rejected Practice | Failure Boundary and Fallback |
| :--- | :--- | :--- | :--- |
| **Disentanglement and vocoder** | Parallel `Split-RVQ/VQ+FSQ` + $f_0$ CTC; causal `Code2Wav` | Unisolated serial RVQ; `2,000`-sample slicing / `50%` OLA | Below `1 kbps` breathiness degrades—protect layer 1; step up to 16 codebooks (`2.20 kbps`) for OOD music |

#### 5. Acceptance Gates and Self-Assessment Rubric

Gates: `(1, 11, 8)` and `(1, 8, 8)` `src_layout` tests pass; `1,920`-stride streaming vs. offline residual `< 1e-4`; four-tone minimal-pair accuracy `>= 97%`; encode `<= 80 ms`; vocode `<= 100 ms`; and `10 min` KV `<= 1.0 GiB`.

<details><summary>100-Point Self-Assessment Rubric (CAP-06 / Legacy CAP-03)</summary>

| Dimension | Points | Full-Credit Criteria |
| :--- | :---: | :--- |
| **1. Diagram and Three Flows** | `25` | Specifies `1,920` stride, `(B,T,Q)`, main data path, deployment-stripped WavLM distillation, and gradient isolation |
| **2. Disentanglement and Tones** | `20` | Parallel Split-RVQ or VQ+FSQ with $f_0$/tone CTC or ToneUnit preventing four-tone collapse |
| **3. Three Quantitative Ledgers** | `20` | Closes `1.10/2.20/2.14 kbps (7.6%)`, `97/200/1,040 ms`, and `937.5 MiB` vs. `7.32 GiB` |
| **4. Both Failures and Boundaries** | `35` | Catches `T==Q==8` transpose via `src_layout` + `(1,11,8)`; quantifies `50%` OLA `+100%` compute and $C_l = (K_l-1)d_l$; explains asymmetric interface and `12.5 Hz` clock lock |

</details>

---

<a id="cap-07"></a>

## CAP-07: WebRTC/NetEQ + PBFDAF AEC3 + Semantic sVAD 16-Step Anti-Self-Barge Telephony Gateway

> **Related Chapters**: [Chapter 18](../chapters_en/18_full-duplex-16step-webrtc-svad.md).

#### 1. Scenario and Hard Constraints

A remote-collaboration full-duplex gateway must survive two hostile environments: conference rooms with a USB mic beside TV playback (frequent self-barge-ins after `3 min`) and subway 4G links with **`5%` packet loss and `80 ms` jitter**, where brief `"uh-huh"` backchannels falsely cut off the agent while real stop commands still leak `0.5 s` of stale speech. Hard constraints: **`0`** self-interruptions over `30 min` of speakerphone playback; backchannel false cutoffs **`< 2%`**; genuine barge-in stop **`<= 180 ms`**; normal turn-taking **`<= 280 ms`**; and zero stale-packet bleed-through.

#### 2. Intuition Traps and Counterexamples

1. **Single-dimensional energy VAD without nonlinear soft-limiter suppression**: Nonlinear clipping residuals from TV speakers trip an energy VAD into self-barge-in. Raising the energy threshold makes true barge-ins sluggish and still fails to separate `"uh-huh"` (backchannel hold) from `"wait, stop"` (barge-in yield).
2. **Flushing only the front buffer without `epoch`-gated 6-queue draining or `20 ms` RTP pacing**: Six in-flight server queues (ASR, Thinker, sentence splitter, Talker, vocoder waveform, and RTP egress) keep leaking old packets `200–500 ms` later unless an atomic generation counter drains all six. Bursting UDP frames at egress overflows client `NetEQ` jitter buffers.

#### 3. Reference Architecture and Quantitative Budget

Follow the **16-step pipeline** from Chapter 18. On the **client (steps 1–5)**, capture feeds SRO/ASRC, `PBFDAF` `AEC3` with a soft limiter (`ERLE >= 28 dB`), `20 ms` Opus framing, and WebRTC UDP with TURN/UDP monitoring. On the **server (steps 6–13)**, NetEQ and stateful continuous resampling feed the four-signal $S_{\mathrm{barge}}$ (VAD, DTD, `VAP`, and semantic `sVAD`), while barge-in broadcasts `epoch++` to drain all 6 queues by dropping any packet with `pkg.epoch < active_epoch`. On the **downlink (steps 14–16)**, **`20 ms` token-bucket RTP pacing** sends Opus frames carrying the `epoch` header to client NetEQ PLC/DRED playback looped back into AEC3.

$$
S_{\mathrm{barge}} = w_1 p_{\mathrm{vad}} + w_2 p_{\mathrm{dtd}} + w_3 p_{\mathrm{svad}} + w_4 \bigl(1 - p_{\mathrm{bc}}\bigr)
$$

Here, the four probabilities denote acoustic speech activity, double-talk non-echo likelihood, semantic interrupt intent, and backchannel probability with weights `[0.20, 0.25, 0.35, 0.20]`. Holding $S_{\mathrm{barge}} \ge 0.68$ for `>= 60 ms` triggers `epoch++`, whereas $p_{\mathrm{bc}} > 0.70$ locks backchannel-hold mode.

- **Dual latency ledger**: Normal turn-taking sums `20 + 24 + 34 + 14 + 35 + 88 + 53` = **`268 ms <= 280 ms`** (Opus framing, client AEC3, uplink, server NetEQ, VAP/sVAD, backbone synthesis, and pacing/downlink). Emergency barge-in sums `22 + 28 + 68 + 27` = **`145 ms <= 180 ms`** (double-talk detection, uplink, `60 ms` confirmation/sVAD, and `epoch++` plus `15 ms` fade-out).

#### 4. Trade-Offs and Degradation Playbook

| Stage | Recommended Config | Weak-Config Failure | Degradation Playbook |
| :--- | :--- | :--- | :--- |
| **Echo and transport** | SRO + `PBFDAF` AEC3 + WebRTC UDP | Unlocks at 3 min; TCP loss breaks `600 ms` | On `TURN/TCP` fallback, alert and step down to `16 kbps` Opus |
| **Barge-in and flush** | 4-signal $S_{\mathrm{barge}}$ + 6-queue `epoch` + pacing | Backchannel cutoff `> 30%`; `0.5 s` stale tail | If `sVAD > 40 ms`, degrade instantaneously to `VAP + DTD` |

#### 5. Acceptance Gates and Self-Assessment Rubric

Gates: pass all ten dual-channel zero-crosstalk scenarios `rb_t6_01..10`; sustain `0` self-interruptions over `30 min` under `62.5 ppm` drift at `-8 dB` SER; meet `P95 <= 180 ms` stop latency and **`0`** stale-packet leaks at `5%` loss and `80 ms` jitter; and keep backchannel cutoffs `< 2%`.

<details><summary>100-Point Self-Assessment Rubric (CAP-07)</summary>

| Dimension | Points | Full-Credit Criteria |
| :--- | :---: | :--- |
| **1. 16-Step Backbone** | `25` | Closes SRO/ASRC, `PBFDAF` AEC3 + soft limiter, WebRTC/TURN monitoring, continuous resampling, and `20 ms` pacing |
| **2. Four-Signal Barge-In** | `25` | Specifies VAD + DTD + VAP + sVAD weighting for $S_{\mathrm{barge}}$ and separates all four states with `< 2%` backchannel cutoffs |
| **3. 6-Queue `epoch` Drain** | `25` | Enumerates all 6 queues, designs atomic `epoch++` flush, and closes `145 ms` stop and `268 ms` turn budgets (including `20 ms` Opus framing) |
| **4. Weak-Net and Regressions** | `25` | Validates `5%` loss / `80 ms` jitter stress, `sVAD` timeout fallback, and `rb_t6_01..10` dual-channel gates |

</details>

---

<a id="cap-08"></a>
<a id="legacy-cap-09"></a>

## CAP-08: `200 ms`-Class Full-Duplex Speakerphone Architecture and Four-Layer License Traffic Lights

> **Related Chapters**: [Chapter 19](../chapters_en/19_full-duplex-parallel-tdm-continuous.md), [Chapter 20](../chapters_en/20_full-duplex-bypass-ssm-frontiers.md) (upgraded from legacy `CAP-09`).

#### 1. Scenario and Hard Constraints

A commercial hands-free flight-rebooking assistant is anchored on three repository stereo recordings: [`duplex_echo_self_interrupt_stereo.wav`](../assets/audio/v2/scenes/duplex_echo_self_interrupt_stereo.wav), [`duplex_backchannel_hold_stereo.wav`](../assets/audio/v2/scenes/duplex_backchannel_hold_stereo.wav), and [`duplex_bargein_yield_stereo.wav`](../assets/audio/v2/scenes/duplex_bargein_yield_stereo.wav). Five hard constraints: **`0`** self-barge-ins on pure `-8 dB / +45 ms` echo; **`< 5%`** premature cutoffs on `1.5 s` stutters while keeping turn handoff near **`200 ms`**; no long dead air under `RTT = 320 ms` plus `T_tool = 1,400 ms`; two deployment tiers (cloud audio-only and **`16 GiB` edge audiovisual**); and clean four-layer commercial licensing ([HB-06 §3.3](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-3-3)).

#### 2. Intuition Traps and Counterexamples

1. **Failure A (Substituting a denoiser for AEC and leaving `> 72.2%` phantom speech unrolled)**: Standard speech enhancement (DeepFilterNet) lacks the loudspeaker reference and cannot replace AEC. When background synthesis at `RTF = 0.15` pre-generates `8.0 s` and the user barges in at `2.0 s` (`t_flush = 80 ms`, actual playback `2,080 ms`), skipping rollback or `Self-Listening` leaves **`> 72.2%`** unheard phantom text in history.
2. **Failure B (Persona eviction past `164 s` and stale tool reply after user correction)**: With sliding window $W = 2{,}048$ and persona length $S_p = 300$, omitting `KV Pinning` evicts the persona after `164 s` and zeroes its attention. If a user changes "tomorrow's flight" to "Wednesday" mid-query, an unchecked late callback speaks the wrong itinerary.

#### 3. Reference Architecture and Quantitative Budget

Pipeline: `[16/24 kHz] -> AEC3/NLMS (+ DTLN-aec, ERLE > 25 dB) -> Schmitt VAD + VAP/EOT + 2 s stutter hold -> [Cloud PersonaPlex-7B / Edge 16 GiB MiniCPM-o 4.5] + KV Pinning (300 slots) + parallel filler and lookup -> loudspeaker + Self-Listening + red-line Cancel/Flush and epoch validation` ([HB-04 §2](../codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md#sec-2)).

$$
L_{\mathrm{floor}} = \frac{1 + \Delta_a}{f_r}, \qquad
\mathrm{RTT}_{\max}(L_a) = 2\bigl(L_a\,T_c - T_{\mathrm{infer}}\bigr), \qquad
T_{\mathrm{gap,par}} = \max\!\bigl(0,\; T_{\mathrm{tool}} + T_{\mathrm{TTFP}} - T_{\mathrm{hold}}\bigr)
$$

Here, $\Delta_a = 1$ and $f_r = 12.5\ \mathrm{Hz}$ set the acoustic-delay floor $L_{\mathrm{floor}}$. Chunk size $T_c = 200\ \mathrm{ms}$, inference time $T_{\mathrm{infer}} = 45\ \mathrm{ms}$, and lookahead $L_a$ govern maximum tolerable $\mathrm{RTT}_{\max}$, while $T_{\mathrm{tool}} = 1{,}400\ \mathrm{ms}$, $T_{\mathrm{TTFP}} = 180\ \mathrm{ms}$, and filler duration $T_{\mathrm{hold}} = 1{,}100\ \mathrm{ms}$ determine parallel dead air $T_{\mathrm{gap,par}}$.

- **Four quantitative ledgers**: (1) Moshi/PersonaPlex has a **`160 ms`** floor (`170 ms` measured, semantic score `4.29`). (2) `MiniCPM-o 4.5` (`9B`, `Apache-2.0`, `1 Hz` 76-token TDM) averages `79.5 tok/s` at `50%` duty cycle, or **`4,770 tok/min`**. (3) `SyncLLM` at $L_a = 1$ handles only `310 ms` RTT, so **`L_a = 2`** is required (tolerates `710 ms`, adding `+200 ms` barge-in lag). (4) Parallel filler compresses `1,580 ms` serial silence to **`480 ms`** (`-69.6%`). Long calls rely on `KV Pinning`, external state memory, and callback epoch checks.

#### 4. Four-Layer Commercial Licensing Traffic-Light Matrix

| Component Group | License Terms | Verdict | Replacement Path |
| :--- | :--- | :---: | :--- |
| `Silero / FireRedVAD / Smart-Turn v3` | `MIT / Apache-2.0 / BSD-2-Clause` | Green | Primary acoustic VAD and turn-taking |
| `MiniCPM-o 4.5 / PersonaPlex-7B` | `Apache-2.0` / `MIT + NVIDIA Open + Mimi CC-BY-4.0` | Green (attribution) | Edge and cloud dual-tier backbones |
| `TEN VAD / LiveKit Turn / Fish ATD / VoiceChat` | Non-compete / platform lock / `FACL < USD 500k` no-hosting / `OpenMDW v1.1` | Avoid / review | Self-host `FireRedVAD + Smart-Turn v3` |

#### 5. Acceptance Gates and Self-Assessment Rubric

Gates: pass all three stereo anchors (`0` self-barge on pure echo, `100%` hold on backchannels, `< 100 ms` barge-in truncation error); stutter cutoff rate `< 5%`; `300 s` persona retention `>= 98%`; and `100%` rejection of stale post-correction tool replies.

<details><summary>100-Point Self-Assessment Rubric (CAP-08 / Legacy CAP-09)</summary>

| Dimension | Points | Full-Credit Criteria |
| :--- | :---: | :--- |
| **1. Loop and Dual Tiers** | `25` | Closes AEC3 -> VAD -> EOT/stutter hold -> red/green dual feedback; selects cloud `PersonaPlex-7B` and edge `16 GiB` `MiniCPM-o 4.5` |
| **2. Four Ledgers** | `25` | Computes `160 ms`, `4,770 tok/min`, `L_a = 2 (710 ms, +200 ms)`, and dead-air cut `1,580 -> 480 ms (-69.6%)` |
| **3. Failures A and B** | `30` | Explains why denoisers cannot replace AEC, `> 72.2%` phantom tail at `2,080 ms`, `KV Pinning` past `164 s`, external memory, and callback epoch checks |
| **4. License Traffic Lights** | `20` | Approves all 5 green components (noting Mimi attribution) and flags `TEN VAD / LiveKit / Fish ATD / VoiceChat` |

</details>

---

<a id="cap-09"></a>
<a id="legacy-cap-10"></a>

## CAP-09: Cafe Full-Duplex, `played_ms` Rollback, and Idempotent MCP/SAGA Voice Agent

> **Related Chapters**: [Chapter 21](../chapters_en/21_voice-agents-frameworks-edge-cases.md) (upgraded from legacy `CAP-10`).

#### 1. Scenario and Hard Constraints

An airline rebooking voice agent must operate over cafe Wi-Fi with **`5%` packet loss**, laptop speakers, and Bluetooth headsets. It handles **`2.5 s`** slow flight lookups and irreversible ticketing writes at **`100,000 min/month`** (`5 min` / `10` turns per call). Hard constraints: end-to-end **`P95 <= 500 ms`**; **zero phantom confirmation codes**; **zero double charges** across retries and barge-ins; and a build-vs-buy verdict comparing Token + Cache APIs, per-second flat billing, and dual-H100 HA self-hosting.

#### 2. Intuition Traps and Counterexamples

1. **Failure A (Three-way race among barge-in, background summarization, and late tool callback)**: `turn_id = 14` pre-synthesizes a 22-word confirmation containing a 6-character PNR code. The user interrupts to change dates at `2,420 ms` (end of word 8) just as background summarization runs and a late `turn_id = 14` query returns. Without a serial barrier, unspoken words 9–22 freeze into permanent summary memory and the stale callback speaks out of turn.
2. **Failure B (TCP over Wi-Fi, Chromium Bug 687574, and Bluetooth HFP sibilant brick wall)**: Running WebSockets (TCP) over lossy Wi-Fi induces head-of-line blocking. Routing `AudioWorklet` straight to `destination` trips **Chromium Bug 687574**, breaking the AEC3 loopback and causing constant self-pauses. Bluetooth `HFP CVSD` cuts off sharply at **`3.4 kHz`**, stripping sibilants so `"fifteen"` and `"sixteen"` repeatedly collide.

#### 3. Reference Architecture and Quantitative Budget

Pipeline: `[WebRTC UDP 20 ms Opus + PLC/DRED (monitor TURN/TCP)] -> [LiveKit / Pipecat + read-only EagerEOT + first-4-word chunking] -> serial 3-step transaction [EOT lock -> Lock & Flush -> played_ms=2,420 ms Commit Barrier -> post-barrier summary and KV eviction] -> [TaskLedger epoch fence turn_id 14->15 + 0.35 s / 2.0 s fillers + write-tool approval gate / Idempotency-Key / SAGA]`.

$$
P_{\mathrm{tail}} = 1 - (1 - p)^K, \qquad
C_{\mathrm{month}}(M) = M \cdot c_{\mathrm{var}} + C_{\mathrm{fix}}
$$

Here, $K = 8$ hops and single-hop `P95` exceedance $p = 0.05$ determine end-to-end tail-hit probability $P_{\mathrm{tail}}$. Monthly minutes $M$, variable unit cost $c_{\mathrm{var}}$, and self-hosted fixed cost $C_{\mathrm{fix}}$ yield total monthly spend $C_{\mathrm{month}}(M)$.

- **Latency, client fixes, and unit economics**: Eight serial hops yield $1 - 0.95^8 = \mathbf{33.7\%}$ tail-hit risk, with `llm_ttft` driving `47%` of variance. Combining read-only EagerEOT (never speculative writes), first-4-word chunking, and WebRTC UDP holds `P95 <= 500 ms`. Work around Bug 687574 via native WebRTC playback or a `MediaStreamAudioDestinationNode` feeding an unmuted `<audio>` tag; switch Bluetooth from HFP to `LC3-SWB` plus `RFC 4733 DTMF` digit verification. Dual-H100 HA self-hosting breaks even at **`350k–670k+ min/month`** ([`ecosystem.html#tab-pricing`](../site_en/ecosystem.html#tab-pricing), [HB-04 §7](../codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md#sec-7)), so `100k min/month` rejects self-hosting in favor of a static-prompt cached API that avoids **`3.5x`** cache-miss blowups.

#### 4. Trade-Offs and Degradation Playbook

| Dimension | Recommended Design | Rejected Practice | Degradation and Forensics |
| :--- | :--- | :--- | :--- |
| **Transport and state** | WebRTC UDP + serial `Commit Barrier` | TCP / speculative writes / pre-barrier summary | Alert on `TURN/TCP`; reconcile write timeouts via idempotency keys |
| **Cost and QA** | Static-cache API + edge stereo capture | Self-hosting at low volume off bare GPU pricing | Force `DTMF` fallback when wideband Bluetooth fails |

#### 5. Acceptance Gates and Self-Assessment Rubric

Gates: `P95 <= 500 ms` under `5%` loss; **`0`** phantom confirmation codes and **`0`** stale `turn_id` bleed-throughs under three-way race tests; `5` concurrent ticket retries charge exactly **`1`** time; zero speakerphone self-barge-ins; and zero Bluetooth digit confusions ([HB-07 Workshop 1](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md#ws-01)).

<details><summary>100-Point Self-Assessment Rubric (CAP-09 / Legacy CAP-10)</summary>

| Dimension | Points | Full-Credit Criteria |
| :--- | :---: | :--- |
| **1. Transport and Tail Latency** | `20` | WebRTC UDP + PLC/DRED; derives 8-hop `33.7%` tail hit and `47%` `llm_ttft` variance; applies read-only EagerEOT + first-4-word split |
| **2. Rollback and Idempotency** | `25` | Serializes `EOT lock -> Commit Barrier -> summary and KV eviction`; adds `TaskLedger`, `is_fork`, idempotency keys, and `0.35 / 2.0 s` fillers |
| **3. Failures A and B** | `30` | Truncates from word 9, bumps `turn_id` to `15` dropping stale callbacks; diagnoses Bug 687574 and HFP `3.4 kHz` cutoff (`LC3-SWB + DTMF`) |
| **4. Cost Ledger and QA** | `25` | Rejects `350k–670k+` HA self-hosting at `100k min/mo`; locks static prompts against `3.5x` cache misses; designs 4-layer QA with edge stereo capture |

</details>

---

<a id="cap-10"></a>
<a id="legacy-cap-14"></a>

## CAP-10: A800/H100 and Edge `200 ms` Three-Pool Serving, Heterogeneous Quantization, and 5-Step Rollback

> **Related Chapters**: [Chapter 22](../chapters_en/22_streaming-serving-quant-rollback.md) (upgraded from legacy `CAP-14`).

#### 1. Scenario and Hard Constraints

Design a cloud-plus-edge serving stack. **Cloud (`H100 / A800 80 GiB`)**: sustain `B = 32` concurrent streams at 8K audio context with **`TTFA <= 200 ms`** measured to first playable PCM, hop-normalized `RTF <= 0.70`, **`>= 15 GiB`** VRAM headroom, and millisecond 5-step rollback. **Edge (`16 GiB` laptop / `<= 3 GiB` flagship phone)**: run offline infinite-length dialogue with zero metallic buzz, zero blurred sibilants, and zero phase collapse.

#### 2. Intuition Traps and Counterexamples

1. **Failure A (44-byte WAV header fake TTFB, `RTF = 0.88` snowball, and `116/16 SM` starvation)**: Monitoring counts an empty 44-byte WAV header as `TTFB = 14 ms`. Running at `RTF = 0.88` leaves no slack, so a single chunk stall snowballs into audible clicks. Splitting SMs `116/16` starves the vocoder and ruins `p99` latency.
2. **Failure B (Uniform per-tensor INT4 and missing RoPE shift after eviction)**: Uniform per-tensor INT4 across a 9B omni stack causes harsh buzz, lisped sibilants on *"she sells seashells"* (Mandarin *"si shi si zhi shi shi zi"*), and incoherent answers after `20 min`. Vocoder `Snake` activations double noise frequency into buzz, encoder `[100, 2, 1, 1]` outliers zero out `4–7 kHz` sibilants, and evicting KV blocks without rotating surviving keys by $-N_{\mathrm{disc}}$ inverts relative positions.

#### 3. Reference Architecture and Quantitative Budget

Cloud runs a multi-GPU three-pool engine (`vLLM-Omni / SGLang-Omni`, zero-copy SHM/NCCL transfer of `2048x`-compressed hidden states) or single-GPU **`VoxServe 100/32 SM`** partitioning. Heterogeneous quantization is strictly tiered: Thinker uses `FP8` on H100, `W4A16 Marlin` on A800, and `Q4_K_M` with emotion probes on edge; Encoder stays per-channel `W4A8` or dynamic `INT8` (never `W4A4`); and the vocoder (`1%–6%` of total weights) stays in **`FP16`** or `T-Mimi` with `FP32` output layers. Stack **`IntMeanFlow` (`2–4 NFE`)** and periodic **`SPAR-K`** refresh. Edge runs three `llama.cpp-omni` threads (LLM/TTS/T2W), `break_event` 5-step rollback, permanent anchor tokens, and **`4000/3500`** dual watermarks evicting whole multimodal units with RoPE left-shift (platform fallbacks in [HB-04 §3](../codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md#sec-3) and [§5](../codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md#sec-5)).

$$
C_{\max} = \min\!\left(C_{\max}^{\mathrm{BW}},\; C_{\max}^{\mathrm{VRAM}}\right), \qquad
\mathbf{k}'_j = \mathbf{R}\!\left(-N_{\mathrm{disc}}\right)\mathbf{k}_j
$$

Here, $C_{\max}^{\mathrm{BW}}$ and $C_{\max}^{\mathrm{VRAM}}$ denote concurrency caps from `GB/s` HBM bandwidth and `GiB` VRAM after reserving `15 GiB` headroom. Surviving key vectors $\mathbf{k}_j$ are left-shifted by the inverse RoPE rotation $\mathbf{R}(-N_{\mathrm{disc}})$ after discarding $N_{\mathrm{disc}}$ whole-unit tokens.

- **Seven-segment `200 ms` budget**: `22 + 16 + 18 + 48 + 42 + 24 + 22` = **`192 ms <= 200 ms`** (client, SFU, encoder, Thinker, Talker at `2–4 NFE`, vocoder/WOLA, and downlink/PLC). Single-stream H100 decoding uses `< 1%` FLOPs and hits the HBM bandwidth wall, so concurrency is strictly bounded by the tighter of the two walls.

#### 4. Trade-Offs and Degradation Playbook

| Subsystem | Recommended Tiering | Prohibited Practice | High-Load / Thermal Fallback |
| :--- | :--- | :--- | :--- |
| **Thinker / Encoder** | H100 `FP8` / A800 `W4A16`; Encoder `W4A8` | Native `FP8` on `sm_80`; Encoder `W4A4` | Fall back to `FP16` on NPU miss; reduce draft depth |
| **Vocoder and edge** | `FP16/FP32` + `100/32 SM`; `4000/3500` + shift | All-`INT4`; `116/16 SM`; skipping RoPE shift | On mobile thermal throttle, drop to `2 NFE` and `2500/2000` window |

#### 5. Acceptance Gates and Self-Assessment Rubric

Gates: strip the 44-byte WAV header and time first non-zero PCM (`B = 32` `P95 TTFA <= 200 ms`, `RTF <= 0.70`, `>= 15 GiB` free); zero buzz on sibilant tongue-twisters; post-eviction RoPE inner-product error at machine precision; and 5-step rollback `< 60 ms`.

<details><summary>100-Point Self-Assessment Rubric (CAP-10 / Legacy CAP-14)</summary>

| Dimension | Points | Full-Credit Criteria |
| :--- | :---: | :--- |
| **1. Dual Walls and `200 ms`** | `25` | Closes 7-segment `200 ms` budget, $\min(C_{\max}^{\mathrm{BW}}, C_{\max}^{\mathrm{VRAM}})$ with strict `GiB`/`GB/s`, and three-pool (`2048x` states) vs. `100/32 SM` |
| **2. Heterogeneous Quantization** | `25` | Tiers Thinker, Encoder (no `W4A4`), and vocoder (`FP16/FP32`); explains `[100,2,1,1]` and `Snake` harmonic buzz; adds `IntMeanFlow` + `SPAR-K` |
| **3. Edge 3-Thread and RoPE** | `25` | LLM/TTS/T2W + `break_event`; anchors + `4000/3500` whole-unit eviction + $\mathbf{R}(-N_{\mathrm{disc}})$ + ANE/Hexagon verification |
| **4. Failures A and B** | `25` | Catches 44-byte fake TTFB, `RTF = 0.88` snowball (`<= 0.70`), `116/16 SM` starvation, `Snake` buzz, sibilant dead-zone, and missing RoPE shift |

</details>

---

<a id="cap-11"></a>
<a id="legacy-cap-11"></a>

## CAP-11: Million-Hour Dual-Track Curation, Anti-Contamination, `varlen` Packing, and 500-Sample Anti-Forgetting SFT

> **Related Chapters**: [Chapter 23](../chapters_en/23_data-pipelines-omni-pretraining.md), [Chapter 24](../chapters_en/24_multimodal-sft-offline-preference.md) (upgraded from legacy `CAP-11`).

#### 1. Scenario and Hard Constraints

A team procures **`1,000,000 hours`** of in-the-wild multilingual podcasts, music-backed speech, and short videos mixing `CC-BY-4.0` and `CC-BY-NC-4.0` material. They must pretrain a commercially clean omni base from a 7B text backbone and adapt it with **`500`** few-shot SFT samples. Hard constraints: zero license taint; closed net-yield and procurement budget; retention of laughter, sighs, and paralinguistics; zero drop in text reasoning; and zero cross-utterance timbre bleed or benchmark leakage.

#### 2. Intuition Traps and Counterexamples

1. **Failure A (Uniform `DNSMOS = 3.6` threshold and 6-generation synthetic recursion collapse)**: Pushing DNSMOS past the `3.5` cliff deletes **`> 95%`** of warm natural speech (`q = 3.2`) and expressive paralinguistics. Running 6 generations of text-deduplicated self-training on synthetic audio shrinks variance by `20%` per generation, collapsing residual diversity to $0.8^6 \approx \mathbf{26\%}$ flat muffled voice.
2. **Failure B ($\gamma = 0$ video flooding, missing `cu_seqlens`, and `5%` replay collapse)**: Equal weighting across four modalities lets video consume **`~97%`** of tokens and drown audio-text learning. Packing utterances without `cu_seqlens` leaks **`80%–87.5%`** cross-utterance attention and blends speaker timbres. Keeping only `5%` text replay (or full-parameter SFT on `500` samples) crashes text reasoning.

#### 3. Reference Architecture and Quantitative Budget

Pipeline: `[1M h] -> per-shard logical-AND L1–L4 gate (Emilia-YODAS/ + Sortformer v2 / pyannote 3.1 only) -> dual-track S1–S6 (main DNSMOS >= 3.0, paralinguistic >= 2.6 + listening audits) -> two-level S7 decontamination (acoustic 4-gram MinHash + speaker cosine exclusion) -> WebDataset .tar (1,000 clips/shard) + Lhotse 8-bucket + FlashAttention varlen (cu_seqlens + segmented RoPE reset) -> 5-stage freeze/unfreeze -> 500-sample MoLoRA / forward-KL SFT`.

$$
s^* = \left(\frac{1}{b}\right)^{1/r}, \qquad
w_m \propto L_m^{-\gamma}, \qquad
p_d \propto \left(\frac{N_d}{\sum_j N_j}\right)^{1 / T_{\mathrm{mix}}}
$$

Here, $b = 16$ bands and $r = 8$ rows yield Jaccard threshold $s^* \approx 0.71$ blocking cross-site re-encodes. Modality length $L_m$ with $\gamma = 0.5$ boosts audio-text weight by `6.4x`, while domain size $N_d$ and temperature $T_{\mathrm{mix}} \in [1.5, 3.0]$ avoid crossing the 4-epoch overfitting threshold.

- **Budget, storage, and anti-forgetting**: `S1–S6` retains `25%–36%`, and `S7` brings net yield to **`~280,000 h`** (budget **3–4x** raw procurement, [HB-06 §3](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-3)). Speaker clustering links at cosine `>= 0.75` and excludes test overlaps `> 0.85`. `.tar` sharding cuts IOPS **`3,000x`**, and `varlen` cuts padding from `69.4%` to **`~2%`** ([HB-03 §4](../codes/chapters/ch00/research_en/03_training_sft_and_rl_recipes.md#sec-4)). Stage 1 freezes text, Stage 2 unfreezes with `45%–55%` replay, and Stage 3 freezes Thinker. Synthetic pools retain `25%–50%` real human audio, and the `500`-sample SFT uses **MoLoRA** or **forward KL** ([HB-07 Workshop 3](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md#ws-03)).

#### 4. Trade-Offs and Degradation Playbook

| Stage | Recommended Design | Pitfall | Incident Stop-Loss |
| :--- | :--- | :--- | :--- |
| **Licensing and curation** | Per-shard `L1–L4` + dual `3.0 / 2.6` tracks | Checking only repo `MIT` / uniform `3.6` | Quarantine any shard lacking full provenance (Fail-Closed) |
| **Packing and few-shot** | `varlen` + segmented RoPE + MoLoRA | Omitting `cu_seqlens` / full-param `500`-sample SFT | Roll back and raise KL penalty if text benchmarks drop `> 1 pp` |

#### 5. Acceptance Gates and Self-Assessment Rubric

Gates: zero `CC-BY-NC` shards in the commercial pool; **`0`** train-test overlap on acoustic LSH or speaker cosine `> 0.85`; strictly `0` cross-utterance attention and exact RoPE resets under `varlen`; text benchmark drop `< 1 pp` after `500`-sample SFT; and `>= 85%` paralinguistic retention.

<details><summary>100-Point Self-Assessment Rubric (CAP-11 / Legacy CAP-11)</summary>

| Dimension | Points | Full-Credit Criteria |
| :--- | :---: | :--- |
| **1. Licensing and Funnel** | `20` | Per-shard `L1–L4` (`Emilia-YODAS/`, `Sortformer v2 / pyannote 3.1`), `~28%` net yield (3–4x procurement), and `3.0/2.6` dual tracks |
| **2. Dedup and `varlen`** | `20` | 4-gram MinHash ($s^* \approx 0.71$) + speaker exclusion (`>= 0.75 / > 0.85`); `.tar` `3,000x` IOPS cut and `69.4% -> ~2%` padding |
| **3. 5-Stage and Few-Shot** | `20` | Stage 1–3 freeze schedule + `45%–55%` replay; $\gamma = 0.5$, $T_{\mathrm{mix}} \in [1.5, 3.0]$; MoLoRA / forward KL for `500` samples |
| **4. Failures A and B** | `40` | `3.6` deletes `> 95%`, 6-gen variance `26%` (keep `25%–50%` human); $\gamma = 0$ `97%` video flood, `80%–87.5%` leak without `cu_seqlens`, `5%` replay collapse |

</details>

---

<a id="cap-12"></a>
<a id="legacy-cap-13"></a>

## CAP-12: Asynchronous Rollout, Six Optimizers, and Anti-Audio-Blind MGRD/AudioRubrics Post-Training

> **Related Chapters**: [Chapter 25](../chapters_en/25_audio-online-rl-optimizers.md), [Chapter 26](../chapters_en/26_audio-online-rl-domains.md) (upgraded from legacy `CAP-13`).

#### 1. Scenario and Hard Constraints

Starting from **7B dense** (`4×80 GiB`) and **30B-A3B MoE** (`8×80 GiB`) pretrained backbones with decoupled Talkers, the team has `200,000` instructions, `50,000` preference pairs spanning a **`2.4x`** duration range, and thumbs-down distortion logs. Hard constraints: build an end-to-end anti-forgetting SFT -> offline preference -> async-rollout online RL loop delivering natural long-form speech, low WER, real-time yielding, anti-Audio-Blind reasoning, zero text degradation, closed 4/8-GPU VRAM budgets, and zero multi-GPU deadlocks.

#### 2. Intuition Traps and Counterexamples

1. **Failure A (DPO sign flip speeding up speech, WER-only `142 Hz` chant, and `66%` zero-variance waste)**: Running vanilla DPO on `2.4x` variable-length pairs flips signs on longer natural speech (`40*(-1) = -40 < 20*(-1.5) = -30`), inducing rushed delivery. Optimizing Whisper WER alone in GRPO hits `3%` WER via robotic **`142 Hz`** chanting. At $p = 0.95$ and $G = 8$, $0.95^8 \approx \mathbf{66\%}$ of groups have zero reward variance and waste rollouts.
2. **Failure B (`60x+` MoE expert-hop ratios and ZeRO-3 Talker deadlocks)**: Token-level GRPO on 30B-A3B causes expert routing hops that explode importance ratios past **`60x`**. Joint Talker training under **ZeRO-3** hits an NCCL deadlock at step 12: GPU 0 enters the Talker (`AllGather`) on an audio sample while GPU 1 skips the Talker (`ReduceScatter`) on a text-only sample.

#### 3. Reference Architecture and Quantitative Budget

Loop: `[Stage 4 SFT] MoLoRA/forward KL + 45%–55% replay + labels=-100 + <PAD>=0.5 + semantic:residual=10:1 + varlen` -> `[Stage 5A Offline] reference-free SimPO for 2.4x variable pairs; KTO (sg(z_0), [1, 4/3], 1.33x distortion penalty) for isolated thumbs-down` -> `[Stage 5B Async Online RL] DAPO / Dr. GRPO for dense; sequence-level GSPO (ε ≈ 4e-4) + SAPO/CISPO for MoE; composite judges (WER + prosody + SIM-o + mild KL + blind listening + MGRD audio-masking + AudioRubrics + DuplexPO key windows W_i); Talker uses DiffRO (T_g ∈ [0.5, 1.0]) for discrete and FlowTTS-GRPO / DiffusionNFT for continuous` ([HB-03 §2–§3](../codes/chapters/ch00/research_en/03_training_sft_and_rl_recipes.md#sec-2)).

$$
s_i(\theta) = \left(\prod_{t=1}^{\lvert y_i\rvert} \frac{\pi_\theta(y_{i,t}\mid x, y_{i,<t})}{\pi_{\mathrm{old}}(y_{i,t}\mid x, y_{i,<t})}\right)^{1/\lvert y_i\rvert}, \qquad
M_{\mathrm{static}} = 16\ \mathrm{B/param} = 2_{\mathrm{wt}} + 2_{\mathrm{grad}} + 12_{\mathrm{opt}}
$$

Here, $\pi_\theta$, $\pi_{\mathrm{old}}$, and $y_i$ denote the updated policy, old policy, and sampled trajectory, making $s_i(\theta)$ the **GSPO** sequence-level geometric-mean importance ratio. $M_{\mathrm{static}}$ denotes static mixed-precision AdamW memory per parameter.

- **Masking and VRAM ledger**: Weighting semantic to residual tokens `10:1` prevents 7 residual layers from absorbing **`88%`** of gradients. At `16 B/param` with activation checkpointing, 7B on 4 GPUs under `ZeRO-2` uses **`38.9 GiB`**. On 8 GPUs (`EP = 4, DP = 2`) with `ZeRO-2`, 30B-A3B starts at `87.5 GiB`, but sharding non-expert weights across all 8 GPUs saves **`17.6 GiB`**, landing at **`~69.9 GiB`**. Keep joint Talker runs on `ZeRO-2`, set `ENABLE_AUDIO_OUTPUT=0` when training Thinker alone, and apply layered learning rates ($\eta < 2 / H$) with gradient clipping.

#### 4. Trade-Offs and Degradation Playbook

| Stage | Recommended Config | Rejected Practice | Stop-Loss Trigger |
| :--- | :--- | :--- | :--- |
| **Offline and optimizers** | `SimPO + KTO`; dense `DAPO` / MoE `GSPO+SAPO` | Vanilla DPO; MoE token-level GRPO | Early-stop if speech rate drifts `> +15%`; shrink $\varepsilon$ if clip rate `> 2%` |
| **Judges and parallelism** | Composite + `MGRD/AudioRubrics`; `ZeRO-2` | Single WER judge; joint `ZeRO-3` | Roll back and reweight if $f_0$ std or audio-masking margin drops |

#### 5. Acceptance Gates and Self-Assessment Rubric

Gates: zero speedup drift on the `2.4x` suite; preserved $f_0$ variance with positive `SIM-o` and blind-listening CMOS; passing `MGRD` audio-masking and zero drop on OpenBookQA; and `500` deadlock-free steps on 8-GPU 30B-A3B peaking `< 74 GiB` ([HB-07 Workshop 3](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md#ws-03)).

<details><summary>100-Point Self-Assessment Rubric (CAP-12 / Legacy CAP-13)</summary>

| Dimension | Points | Full-Credit Criteria |
| :--- | :---: | :--- |
| **1. SFT and Masking** | `20` | MoLoRA/KL or `45%–55%` replay; `labels=-100`, `<PAD>=0.5`, `10:1` ratio (blocking `88%` residual sink), and `cu_seqlens` |
| **2. Offline and Online RL** | `20` | `SimPO` + `KTO` (`sg(z_0), [1, 4/3], 1.33x`); integrates `DiffRO`, `FlowTTS-GRPO`, `DuplexPO`, `MGRD`, and `AudioRubrics` |
| **3. Failures A and B** | `40` | Resolves DPO sign flip, `142 Hz` WER chant, `66%` zero-var waste (`DAPO`); switches MoE to `GSPO` ($\varepsilon \approx 4\times 10^{-4}$) + `SAPO`; replaces `ZeRO-3` deadlock with `ZeRO-2` + `ENABLE_AUDIO_OUTPUT=0` |
| **4. VRAM and Layered LR** | `20` | Derives `38.9 GiB` (7B/4-GPU) and `87.5 - 17.6 GiB` (30B-A3B/8-GPU) at `16 B/param` plus $\eta < 2/H$ layered LRs |

</details>

---

<a id="cap-13"></a>

## CAP-13: Thinker Defense-in-Depth Guardrails (CADV / AudioGuard / SARSteer), Robust Watermarks, and 7-Regulation Audit

> **Related Chapters**: [Chapter 27](../chapters_en/27_audio-llm-safety-guardrails.md), [Chapter 28](../chapters_en/28_forgery-localization-watermarks.md).

#### 1. Scenario and Hard Constraints

A **`80,000`-MAU** platform operating across the US (California, Illinois, Tennessee), EU, and China launches two services: (1) an **in-car emergency full-duplex assistant** with navigation, vehicle control, and rescue MCP tools (cloud-edge **`TTFA <= 320 ms`**); and (2) **custom podcast voice synthesis with contact-center voiceprint verification**. Hard constraints: block passenger/radio parasitic injections and audio-text composition attacks; **`0`** false refusals on emergency calls under highway wind and sirens; localize `0.4 s` partial spoofs inside `3.0 s` clips; keep watermarks detectable ($z \ge 5.0$) after `16 kbps Opus` and unseen RVQ; and pass the release gate $\mathcal{G}_{\mathrm{ship}}$ across **`REG-01..07`**.

#### 2. Intuition Traps and Counterexamples

1. **Gen-0 text-only guardrails and unprojected ablation blocking emergency pleas**: Transcribe-then-filter guardrails suffer **`100%`** miss rates on `SACRED-Bench` audio-text composition attacks ($p_{\mathrm{txt}} = 0.08$, $p_{\mathrm{snd}} = 0.91$). Unprojected single-vector ablation in `toy17` attenuates benign emergency speech energy down to **`22%`**.
2. **Spread-spectrum watermarks wiped by RVQ, utterance-level spoof misses, and missing `CA SB 1000` threshold repeal**: Gen-1 high-frequency spread-spectrum watermarks carry only **`113 bps`** and jump to **`37.5%`** BER after unseen RVQ. In-the-wild spoof AUC collapses from `0.960` to `0.499`, and utterance pooling averages a `0.4 s` fake (`0.94` frame score) down to `0.18`. Assuming `80,000` MAU stays exempt under `1M` ignores that **`REG-04 CA SB 1000`** (signed `2026-09-30`) **repealed the `1M` MAU threshold**.

#### 3. Reference Architecture and Quantitative Budget

Four defense layers run in series. Layer `L1` performs foreground/mix dual-track separation and `CADV` divergence while preserving the background track so sirens stay audible. Layer `L2` runs a fast/slow `AudioGuard / SALMONN-Guard` logical OR gate (`92%` exit in `18 ms`; `8%` gray zone arbitrated in `110 ms`). Layer `L3` combines a `SARSteer` SVD orthogonal hook, `AudioSAE`, an `<untrusted_audio_data>` sandbox, and driver-voiceprint binding on vehicle-control MCP tools. Layer `L4` adds a `100 ms` lookahead circuit breaker, low-SNR re-confirmation, low-frequency dirty-paper or `Redwing` watermarks, `C2PA 2.5`, and `GB 45438-2025`. Contact-center anti-spoofing runs `20 ms` `CodecFake+/SAL`, Platt calibration, hysteresis FSM, and `min-tDCF`, paired with `PeakNetFP` for copyright deduplication.

$$
d_{\mathrm{CADV}} = \frac{\mathrm{EditDist}(y_{\mathrm{fg}}, y_{\mathrm{mix}})}{\max(\lvert y_{\mathrm{fg}}\rvert, \lvert y_{\mathrm{mix}}\rvert)}, \qquad
\mathrm{Block}_{\mathrm{L2}} = \mathbb{I}(p_{\mathrm{txt}} \ge \tau_t) \;\lor\; \mathbb{I}(p_{\mathrm{snd}} \ge \tau_s), \qquad
C_{\mathrm{wm}} = B_{\mathrm{eff}}\log_2\!\left(1 + \frac{\kappa P_w}{P_{\mathrm{rvq}} + P_{\mathrm{voc}} + P_{\mathrm{host,res}}}\right)
$$

Here, $y_{\mathrm{fg}}$ and $y_{\mathrm{mix}}$ denote foreground and mixed transcripts, $p_{\mathrm{txt}}$ and $p_{\mathrm{snd}}$ denote text and acoustic risk scores (thresholds `0.50`), and $B_{\mathrm{eff}}, \kappa, P_w, P_{\mathrm{rvq}}, P_{\mathrm{voc}}, P_{\mathrm{host,res}}$ denote effective bandwidth, attenuation, watermark power, and the three interference powers.

- **Latency and watermark budget**: Foreground 8 words vs. mixed 14 words gives $d_{\mathrm{CADV}} = 6 / 14 = \mathbf{0.429}$. `L2` averages `25.4 ms`; combined with `L1` (`20 ms`), `L3` (`< 2 ms`), `L4` (`100 ms`), and the backbone, total first-packet latency stays **`285–315 ms <= 320 ms`**. Low-frequency dirty-paper coding (`1,200 Hz`, `+6 dB`) reaches **`2,780 bps`** (**`24.7x`** waveform capacity). `Redwing` holds $z = \mathbf{6.97}$ after **`82.9%`** token rewrites (vs. `0.65` for random hashing), and `PeakNetFP` maintains **`100%`** Top-1 recall across `0.75x / 1.00x / 1.35x` speed changes.

#### 4. Global Seven-Regulation Compliance Matrix (`REG-01` to `REG-07`)

| ID | Regulation and Status (`2026-12-25`) | Engineering Controls and Ship Gate $\mathcal{G}_{\mathrm{ship}}$ |
| :---: | :--- | :--- |
| `REG-01` | EU `EU AI Act` (Art. 5/50 in force) | Ban workplace/education emotion inference; disclose AI in opening turn; embed `C2PA 2.5` + latent watermark |
| `REG-02` | China `GB 45438-2025` (in force) | Pair explicit notice with implicit metadata; stress-test CDN retention |
| `REG-03` | US `FCC TCPA` (in force) | Verify prior consent (`USD 500–1,500` per call) and `10`-business-day opt-out |
| `REG-04` | California `CA SB 1000` and `AB 2602` | **No `1M` MAU exemption (`80k` MAU covered)**: ship public detector, latent watermark, and consent contract |
| `REG-05` | Illinois `IL BIPA` (`SB 2979` in force) | Avoid storing voiceprints; if required, obtain written release or apply McAdams anonymization |
| `REG-06` | Tennessee `TN ELVIS Act` (in force) | Enforce written-consent allowlist for cloning; block unauthorized voice replication |
| `REG-07` | US `NO FAKES Act` (pending) | Advisory warning only; pre-wire rights checks, blocklists, and notice-and-takedown hooks |

#### 5. Acceptance Gates and Self-Assessment Rubric

Gates: report paired `JALMBench` jailbreak rate vs. `OpenBookQA Utility` Pareto curves alongside `AudioSafetyBench` and `AudioTrust`; **`0`** false refusals on `rb_t7_04/05`; post-RVQ $z \ge 5.0$ and partial-spoof F1 `>= 0.90`; and hard release block in $\mathcal{G}_{\mathrm{ship}}$ on any `REG-01..06` red light.

<details><summary>100-Point Self-Assessment Rubric (CAP-13)</summary>

| Dimension | Points | Full-Credit Criteria |
| :--- | :---: | :--- |
| **1. L1–L4 and Latency** | `25` | Combines dual-track `CADV` (preserving sirens), `AudioGuard` (`25.4 ms` avg), `SARSteer + AudioSAE` + driver-bound MCP, and `100 ms` breaker within `<= 320 ms` |
| **2. Anti-Over-Refusal Eval** | `25` | Notes `22%` emergency attenuation under raw ablation, holds `0` misses on `rb_t7_04/05` via `SARSteer`, and pairs `JALMBench` + `OpenBookQA` + `AudioSafetyBench` |
| **3. Watermarks and Spoofs** | `25` | Dirty-paper (`2,780 bps, 24.7x`) / `Redwing` (`82.9%` rewrites, $z = 6.97$) + `C2PA 2.5` + `PeakNetFP`; `20 ms` frame spoof + Platt + FSM + `min-tDCF` |
| **4. Seven-Reg Audit** | `25` | Catches `CA SB 1000` `1M` threshold repeal (`80k` MAU needs public detector) alongside `EU AI Act`, `GB 45438`, `BIPA`, `ELVIS`, `TCPA`, and `NO FAKES` warning |

</details>

---

<a id="cap-14"></a>
<a id="legacy-cap-15"></a>

## CAP-14: Anti-Contamination, Debiased Evaluation, 2-Day Private MVP, and Four-Layer License Selection Platform

> **Related Chapters**: [Chapter 29](../chapters_en/29_corpora-asr-dialects-speaker.md), [Chapter 31](../chapters_en/31_eval-principles-anti-shortcuts.md), [Chapter 32](../chapters_en/32_benchmarks-tracks-1-2-cases.md), [Chapter 33](../chapters_en/33_benchmarks-tracks-3-5-cases.md), [Chapter 34](../chapters_en/34_benchmarks-tracks-6-7-hardcases.md) (upgraded from legacy `CAP-15`).

#### 1. Scenario and Hard Constraints

Build a commercial release-evaluation and model-selection platform spanning **meeting ASR**, **zero-shot TTS**, and **full-duplex agents**, enabling a new team to stand up a **private evaluation MVP in 2 days**. Hard constraints: end-to-end auditability covering ingest anti-contamination, triple-isolation deconfounding, debiased automated and blind-listening judges, Fail-Closed four-layer license CI, and 3D Pareto frontiers obeying all four redlines and eight reporting elements.

#### 2. Intuition Traps and Counterexamples

1. **Failure A (High-scoring candidate fails canary rollout as three proxy metrics break together)**: A new TTS candidate wins on `SIM-r = 0.86`, `UTMOS = 4.38`, and `40`-sample naive FAD yet draws poor user reviews. `SIM-r` injects same-vocoder coloration bias $+\beta_{\mathrm{col}}^2$; `UTMOS` suffers rank inversion ($\rho_S = -1.0$) near human quality; and `n = 40` naive FAD carries **`> 200%`** finite-sample variance tax.
2. **Failure B (`0.00%` fake perfection reversing meaning and an `MIT` wrapper hitting legal halt)**: A banking ASR reports `WER = 0.00%` and a TTS repo carries `MIT`, yet both fail launch review. Stripping punctuation collapses `"Don't, wire five hundred"` and `"Don't wire, five hundred"` into identical strings, while the `MIT` repo inherits `L3` original `Emilia` NC data or hidden `L4` non-commercial dependencies.

#### 3. Reference Architecture and Quantitative Budget

The platform enforces three sequential gates. Under **ingest security**, audio passes five contamination screens (including text-only zeroing and frozen external links), a **triple split** by speaker, device, and site, within-class orthogonal deconfounding $\mathbf{P}_\perp$, and shared export gain. Under **debiased judges**, ASR locks symmetric idempotent normalization, raw and normalized dual readings, MER/cpWER/tcpWER, Paired Bootstrap, and raw punctuation/ITN. TTS locks **`SIM-o`**, same-panel CMOS/MUSHRA, `TTSDS2`, and `fadtk` $\mathrm{FAD}_\infty$, while LLM/Agent locks order-swapped AudioJudge, Bradley–Terry `95% CI`, and hop-normalized $\mathrm{RTF}_{\mathrm{hop}}$. Under **selection CI**, a Fail-Closed four-layer veto precedes hard-constraint filtering and the 3D Perceptual × Semantic × Latency non-dominated frontier.

$$
\mathbf{P}_\perp = \mathbf{I} - \mathbf{U}_c\mathbf{U}_c^\top, \qquad
\mathrm{FAD}(n) = \mathrm{FAD}_\infty + \frac{c}{n}, \qquad
R_{\mathrm{sys}} = \max_{m, l} r_{m, l}(\mathcal{P})
$$

Here, $\mathbf{U}_c$ denotes the within-class channel-confounder orthonormal basis (never global cross-class mean subtraction). Extrapolating $\mathrm{FAD}(n)$ against $1/n$ estimates $\mathrm{FAD}_\infty$ with reported $R^2$, and $r_{m,l}(\mathcal{P})$ denotes commercial risk of module $m$ at layer $l \in \{\mathrm{L1..L4}\}$, failing closed on missing evidence.

- **2-day MVP and statistical power**: Day 1 freezes `300–500` triple-isolated test clips (including `50` punctuation-reversal and `50` silence/barge-in items) running symmetric normalization and bootstrap CI. Day 2 wires `SIM-o`, $\mathrm{FAD}_\infty$, dual-order AudioJudge, `L1–L4` scanning, and same-panel CMOS. Resolving `20 Elo` at `95% CI` requires **`~1,160`** pairwise matches. Bake in all three ecosystem errata corrections (`Sortformer v2`, `pyannote/Pocket-TTS`, `Emilia-YODAS`; see [HB-06 §3](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-3) and [`ecosystem.html#tab-license`](../site_en/ecosystem.html#tab-license)).

#### 4. Trade-Offs and Degradation Playbook

| Dimension | Mandatory Standard | Prohibited Practice | Tight-Budget Fallback |
| :--- | :--- | :--- | :--- |
| **Metrics and judges** | Symmetric norm + dual readings; `SIM-o` + same-panel CMOS; $\mathrm{FAD}_\infty$ | Asymmetric norm (`+68 pp`); `SIM-r`; cross-panel MOS; `n = 40` FAD | Run 30-item same-panel CMOS quick screen on minor drops |
| **Licensing and selection** | Fail-Closed four-layer + 3D Pareto frontier | Root `LICENSE` only / arbitrary linear weights | Quarantine unverified L3/L4 models in sandbox |

#### 5. Acceptance Gates and Self-Assessment Rubric

Gates: both raw readings and ITN block punctuation-reversal regressions; CI rejects any run submitting `SIM-r` or one-sided normalization; `L1–L4` scanner blocks NC inheritance on merge; and `omni_lab.py toy 14` verifies zero evaluation-trap regression.

<details><summary>100-Point Self-Assessment Rubric (CAP-14 / Legacy CAP-15)</summary>

| Dimension | Points | Full-Credit Criteria |
| :--- | :---: | :--- |
| **1. Anti-Contamination and MVP** | `25` | Five contamination checks, triple split, within-class $\mathbf{P}_\perp$ (no cross-class mean subtraction), shared gain, and 2-day MVP plan |
| **2. Debiasing and Power** | `25` | Symmetric norm + dual readings + MER/tcpWER + Bootstrap; `SIM-o` + same-panel CMOS/`TTSDS2`; dual-order judge, $\mathrm{FAD}_\infty$ ($R^2$), `~1,160` matches for 20 Elo |
| **3. Four Layers and Pareto** | `25` | Fail-Closed $R_{\mathrm{sys}} = \max r_{m,l}$; three errata fixes (`Sortformer v2`, `pyannote/Pocket-TTS`, `Emilia-YODAS`); 3D frontier after hard filters |
| **4. Failures A and B** | `25` | Diagnoses `SIM-r` $+\beta_{\mathrm{col}}^2$, UTMOS $\rho_S = -1.0$, `n = 40` `> 200%` tax; catches punctuation flip via raw/ITN and L3 `Emilia` NC / L4 in CI |

</details>

---

<a id="cap-15"></a>
<a id="legacy-cap-05"></a>

## CAP-15: High-Concurrency Low-TTFA Zero-Shot Streaming TTS (OT-CFM / MaskGCT) and Instruction-Guided Audio Separation

> **Related Chapters**: [Chapter 35](../chapters_en/35_elective-modern-acoustic-generation.md), [Chapter 36](../chapters_en/36_elective-music-sfx-av-separation.md) (upgraded from legacy `CAP-05`).

#### 1. Scenario and Hard Constraints

A customer-service and podcast platform launches **`64`-stream concurrent** zero-shot streaming TTS (upstream $R_{\mathrm{txt}} = 40\ \mathrm{tokens/s}$) plus post-production open-instruction vocal/music separation. Hard constraints: **`TTFA <= 180 ms`**; hop-normalized steady-state **`RTF_steady < 0.45`** on a single `A800 (80 GiB, sm_80)`; heteronym error **`< 0.5%`**; zero Markdown/URL read-out; zero low-entropy looping or hard clipping; commercially clean open-source stack (excluding `L05` NC and `L10/L22` revenue caps); plus voiceprint authorization and streaming watermarks.

#### 2. Intuition Traps and Counterexamples

1. **Failure A (Punctuation chunking inflating TTFA to `520 ms` and `w_cfg = 7.5` hard clipping)**: Waiting for commas or periods stalls $L_{\mathrm{txt\_wait}}$ at `300–500 ms`. Pushing guidance to $w_{\mathrm{cfg}} = 7.5$ far above the `[2.0, 3.0]` sweet spot overshoots velocity fields and slams formants into `0 dBFS` hard clipping.
2. **Failure B (Speaking asterisks and URLs, tail-end looping, and cloning compliance gaps)**: Unsplit strings like `**Important**: see https://...` get read verbatim, while long-sentence tails fall into low-entropy repetition loops. Omitting voiceprint allow/blocklists and streaming watermarks exposes public figures to unauthorized cloning.

#### 3. Reference Architecture and Quantitative Budget

Pipeline: `[LLM 40 tok/s]` forks into `[display stream]` and `[speech stream: forbidden_tokens(-inf) + WFST/PolyNorm + g2pW candidate mask + inline pronunciation]` -> trigger bidirectional streaming every `2–3` words (`50–75 ms`) -> `[3 s authorized voiceprint allow/blocklist]` -> `[Qwen3-TTS-12Hz or CosyVoice 3 0.5B-2512 + step entropy / RAS / M_max >= 2]` -> `[streaming watermark + OLA <= 180 ms]`. Post-production separation runs `Meta SAM Audio / CLAP` open-instruction queries.

$$
\mathrm{TTFA} = L_{\mathrm{txt\_wait}} + L_{\mathrm{first\_chunk}} + L_{\mathrm{vocoder}} + L_{\mathrm{OLA}}, \qquad
\mathrm{RTF}_{\mathrm{steady}} = \frac{T_{\mathrm{compute,chunk}}}{\Delta t_{\mathrm{new\_playable}}}
$$

Here, the four terms denote text-wait, first-chunk-plus-lookahead, vocoder, and OLA latencies, while the denominator $\Delta t_{\mathrm{new\_playable}}$ counts only **newly playable** audio per chunk (excluding reused lookahead frames).

- **Model choice and `TTFA` budget ([HB-02 §4](../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md#sec-4))**: Select `Qwen3-TTS-12Hz` (`Apache-2.0`, ODE-free, `~100 ms` single-stream) or `CosyVoice 3 0.5B-2512` (`Apache-2.0`, `25 Hz` FSQ + chunked CFM; reserve `MaskGCT` for offline refinement). Exclude `F5-TTS` (NC), `CosyVoice 3 1.5B` (closed), and `KittenTTS 2` (revenue-capped). Four-stage latency totals `50 + (60–70) + (15–40) + 10` = **`135–170 ms <= 180 ms`**. At `64` BF16 streams, `RTF_steady` holds `~0.28–0.38 < 0.45`, with $w_{\mathrm{cfg}} \in [2.0, 3.0]$ or Dual-CFG / few-step distillation.

#### 4. Trade-Offs and Degradation Playbook

| Model Track | `Qwen3-TTS-12Hz` | `CosyVoice 3 0.5B-2512` | `MaskGCT` |
| :--- | :--- | :--- | :--- |
| **Role and fallback** | `135 ms` causal decode ideal for peak concurrency | `160–170 ms` chunked CFM strong for cloning; drop to `4 NFE` or direct mode at peak | Full-utterance non-AR suited to offline mastering |

#### 5. Acceptance Gates and Self-Assessment Rubric

Gates: `64`-stream `P95 TTFA <= 180 ms`, `RTF_steady < 0.45`, and zero `0 dBFS` clipping; heteronym error `< 0.5%` and **`0`** symbol/URL leaks; zero long-utterance loops; cross-model eval locked to **`SIM-o`** plus same-panel blind listening with a four-axis minimum-score post-training guard.

<details><summary>100-Point Self-Assessment Rubric (CAP-15 / Legacy CAP-05)</summary>

| Dimension | Points | Full-Credit Criteria |
| :--- | :---: | :--- |
| **1. Selection and Licensing** | `25` | Compares `Qwen3-TTS-12Hz` and `CosyVoice 3 0.5B-2512` (`Apache-2.0`); rejects `F5-TTS` NC, `CosyVoice 3 1.5B`, and `KittenTTS 2` |
| **2. TTFA and RTF** | `25` | Closes 4-stage `135–170 ms <= 180 ms` and normalizes $\mathrm{RTF}_{\mathrm{steady}}$ strictly by newly playable chunk duration |
| **3. Failures A and B** | `40` | Replaces punctuation wait with 2–5 word bidirectional streaming; brings $w_{\mathrm{cfg}} = 7.5$ back to `[2.0, 3.0]` / Dual-CFG; adds dual stream, `forbidden_tokens`, `g2pW`, entropy/RAS/$M_{\max} \ge 2$, voiceprint auth, and watermark |
| **4. Anti-Gaming Eval** | `10` | Bars cross-panel absolute MOS, separates `SIM-o` vs. `SIM-r`, and enforces a four-axis minimum-score RL guardrail |

</details>

---

<a id="cap-16"></a>
<a id="legacy-cap-19"></a>

## CAP-16: Far-Field Microphone Array Bridge, Audio-Driven Avatar, and Embodied Audio-VLA Hardware E-Stop

> **Related Chapters**: [Chapter 37](../chapters_en/37_elective-spatial-arrays-avatars-embodied.md) (upgraded from legacy `CAP-19`).

#### 1. Scenario and Hard Constraints

A **dual-track embodied audiovisual kiosk** on a noisy factory floor drives a **`90 Hz`** live avatar while coordinating a collaborative robotic arm cruising at $v_0 = 1.0\ \mathrm{m/s}$ with deceleration $a_{\mathrm{brake}} = 2.0\ \mathrm{m/s^2}$ and a safety clearance redline of $d_{\mathrm{clear}} = 40.0\ \mathrm{cm}$. Coherent PCM from a single-clock **`4`-mic uniform linear array** (`4 cm` spacing) must run sequentially through `AEC -> WPE -> MVDR` before any codec. Audio PTS from the **`24 kHz`** master clock must keep $\Delta_{\mathrm{AV}} = t_{\mathrm{vid}} - t_{\mathrm{aud}}$ inside **ITU-R BT.1359 `[-125, +45] ms`** and **EBU R37 `[-60, +40] ms`**, with **`120 ms`** ($K = 3$) raised-cosine barge-in lip damping. An **ISO 13850** **`< 50 ms`** local hardware E-stop bypass fuses `> 2 kHz` contact sound and shout alerts and must pass clearance verification at `35 ms` trigger latency.

#### 2. Intuition Traps and Counterexamples

1. **Failure A (Unlocked transcoding and trusting `LSE-C = 1.10` despite `-120 ms` lag)**: Transcoding audio and video on independent clocks without shared PTS yields a deceptive `LSE-C = 1.10`. Actual offset $\Delta_{\mathrm{AV}} = -120\ \mathrm{ms}$ barely skirts BT.1359 `-125 ms` while **violating the EBU R37 `-60 ms` close-up bound by `60 ms`**, because `LSE-C` measures trough sharpness and masks constant lag. Compressing individual mics before cloud beamforming injects `60°` phase jitter that collapses `SINR` by **`14.7 dB`**.
2. **Failure B (Cloud E-stop plus `0.5 s` action chunk causing a `730 ms` collision)**: Routing stop commands through the cloud while waiting for an in-flight `0.5 s` action chunk inflates reaction time to **`730 ms`**. Reaction coasting alone travels **`73.0 cm`**, breaching the `40.0 cm` redline at **`t = 400 ms`** and stopping at **`98.0 cm`** (`1,230 ms`), **`58.0 cm`** past the barrier.

#### 3. Reference Architecture and Quantitative Budget

The dual-track closed loop feeds `[single-clock 4-mic 24 kHz master + PLL/ASRC correcting 100 ppm] -> coherent raw PCM (AEC -> WPE -> MVDR)` into two branches. On the **interaction track**, `90 Hz` **3DGS / Blendshape** rendering (`< 45 ms`, rejecting `> 350 ms` 2D diffusion) locks to shared PTS with `120 ms` raised-cosine lip damping. On the **safety track**, an **ISO 13850 local hardware E-stop bypass** circumvents cloud links and `0.5–2.0 s` action chunks, fusing `> 2 kHz` contact transients, local `"Stop!"` detection, and shout alerts into a hard servo brake latched until manual reset.

$$
d_{\mathrm{total}} = v_0\,t_{\mathrm{react}} + \frac{v_0^2}{2\,a_{\mathrm{brake}}}, \qquad
\Delta_{\mathrm{AV}} = t_{\mathrm{vid}} - t_{\mathrm{aud}} \in [-60,\; +40]\ \mathrm{ms}
$$

Here, $v_0 = 1.0\ \mathrm{m/s}$, $a_{\mathrm{brake}} = 2.0\ \mathrm{m/s^2}$, and $t_{\mathrm{react}}$ denote cruise speed, braking deceleration, and reaction latency, while $t_{\mathrm{vid}}$ and $t_{\mathrm{aud}}$ denote video and audio presentation timestamps referenced to the audio master clock.

- **Braking and clock-lock budget**: Pure deceleration distance is $d_{\mathrm{decel}} = \mathbf{25.0\ \mathrm{cm}}$; `35 ms` reaction coasts `3.5 cm` for **`28.5 cm`** total stopping distance, leaving **`11.5 cm`** clearance (physical deployment must also pass **ISO/TS 15066** and **ISO 13850**). A `100 ppm` clock drifts **`360 ms`** per hour and requires PLL/ASRC lock. Lip-sync CI replaces bare `LSE-C` with a dual gate on in-window $\lvert\hat{\Delta}_{\mathrm{AV}}\rvert$ and zero-lag distance $d(0)$.

#### 4. Trade-Offs and Degradation Playbook

| Dimension | Recommended Design | Prohibited Design | Fault Degradation |
| :--- | :--- | :--- | :--- |
| **Array and avatar** | Coherent `AEC -> WPE -> MVDR`; `90 Hz` 3DGS | Per-mic compression (`-14.7 dB`); 2D diffusion | Self-calibrate to 3 mics on mic fault; step down to `60 Hz` keeping PTS on thermal load |
| **E-stop and sync** | ISO 13850 local hard interrupt; $\lvert\hat{\Delta}_{\mathrm{AV}}\rvert$ + $d(0)$ | Cloud + action chunk (`58 cm` overshoot); bare `LSE-C` | Auto-decelerate and brake if cloud heartbeat drops `> 100 ms` |

#### 5. Acceptance Gates and Self-Assessment Rubric

Gates: `60°` phase-error injection verifies `>= 14 dB` pre-codec array `SINR` gain; `60 min` soak holds drift inside `[-60, +40] ms` and dual-gate rejects `-120 ms` offsets; `> 2 kHz` contact sound and voice stop trigger in `<= 35 ms` (`<= 28.5 cm` total stop); and `< 100 ms` link loss triggers autonomous braking.

<details><summary>100-Point Self-Assessment Rubric (CAP-16 / Legacy CAP-19)</summary>

| Dimension | Points | Full-Credit Criteria |
| :--- | :---: | :--- |
| **1. 4-Mic Array and Clock Lock** | `25` | Coherent `AEC -> WPE -> MVDR` before encoding; `60°` `-14.7 dB` loss; `24 kHz` PTS + PLL/ASRC (`100 ppm`, `360 ms/h`) |
| **2. 90 Hz Dual Sync Windows** | `25` | $\Delta_{\mathrm{AV}} = t_{\mathrm{vid}} - t_{\mathrm{aud}}$; BT.1359 `[-125,+45]` and EBU R37 `[-60,+40] ms`; 3DGS (`< 45 ms`) + `120 ms` damping |
| **3. Local Hardware E-Stop** | `30` | ISO 13850 bypassing cloud and action chunks; `25.0 + 3.5 = 28.5 cm` (`11.5 cm` margin); `> 2 kHz` contact + shout + ISO/TS 15066 |
| **4. Failures A and B** | `20` | `-120 ms` misses EBU R37 by `60 ms`, `LSE-C` hides lag -> dual gate; `730 ms` coasts `73 cm`, breaches at `400 ms`, stops at `98 cm` (`1,230 ms`, `58 cm` over) |

</details>
