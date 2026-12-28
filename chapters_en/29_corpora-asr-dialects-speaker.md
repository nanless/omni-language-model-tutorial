# Chapter 29 · Speech Recognition, Chinese Dialects, Multi-Speaker, and Audiovisual Corpora with 9 Industrial Annotation Formats

🌐 [简体中文](../chapters/29_corpora-asr-dialects-speaker.md) ｜ **English**

> **Vol.5 Opening Chapter Scope**: Launching *Vol.5: Audio Corpora, Evaluation Benchmarks, and Multi-Model Case Studies*, this chapter follows the encoders, speaker separation modules, omni-modal backbones, and post-training algorithms of Volumes 1–4 back to the physical source that sets a model's performance floor: **audio corpus engineering and industrial annotation specimens**. It dissects the **34 core corpora** assigned here in `schema/datasets_benchmarks_ssot.json`—covering English/multilingual ASR, Mandarin and Wu/Yue/Chuan/Min dialects, code-switching, child/elderly/whispered speech, front-end enhancement, far-field meetings, speaker verification, and audiovisual speech recognition (AVSR)—alongside field-by-field walkthroughs of **9 industrial annotation specimens** (`SPEC-01` through `SPEC-06`, `SPEC-08`, `SPEC-17`, and `SPEC-18`).
>
> - **Dual-Track Reading Path (`Skip-to-Delta`)**: Engineers experienced in Kaldi or standard ASR data preparation can skim the entry hardware ladder in §29.1 and jump straight to **§29.1.2 (six-axis curation split between Track-T and Track-S)**, **§29.3 (major Chinese dialects, dual-denominator code-switching, and child/elderly/whispered corpora)**, and **§29.4 (complementary boundaries of `SOT <sc>` vs. `RTTM` in far-field meetings)**. Readers setting up their first speech pipeline should follow the `Level 0`–`Level 4` ladder in §29.1.1, starting from `AISHELL-1`, `LibriSpeech`, and `ASCEND` while inspecting the bundled annotation specimens side by side.
> - **Estimated Reading Budget**: High-level scan of data-audit methodology and the 34-corpus map `25 min` | Deep read of 9 industrial annotation formats and worked formulas `70 min` | Hands-on inspection in `Sim-21` and local specimen files `35 min`.
> - **Cross-Chapter Handoff**: Front-end enhancement and omni-modal backbones define a system's capability ceiling, whereas acoustic distributions, label fidelity, and license boundaries set its production floor. This chapter covers 34 core corpora and 9 classic annotation formats for speech recognition, dialects, special populations, and multi-speaker audio; [Chapter 30](30_corpora-understanding-annotations.md) completes the remaining 26 core corpora and 12 modern annotation formats spanning soundscapes, music, paralinguistics, full-duplex dialogue, preference alignment, and safety—closing all 60 core corpora, 144 active catalog corpora, and 21 annotation specimens.
> - **Companion Zero-GPU Assets**: Machine-readable SSOT for all 144 corpora and 125 active benchmarks [`schema/datasets_benchmarks_ssot.json`](../schema/datasets_benchmarks_ssot.json), complete 21-specimen manifest [`assets/annotations/specimens/SPECIMENS_MANIFEST.json`](../assets/annotations/specimens/SPECIMENS_MANIFEST.json), and offline interactive tools [**Sim-21: Token Packing, Loss Masking, and 21 Annotation Format Inspector**](../assets/readme/lab/sim21_token_packing_mask_formats.html?lang=en), [**Sim-09: Multi-Stage Data Mix and Anti-Forgetting Simulator**](../assets/readme/lab/sim09_data_mix_replay.html?lang=en), and [**Sim-12: WER / CER / MER Text Normalization Differ**](../assets/readme/lab/sim12_wer_cer_mer_diff.html?lang=en).

In production audio-LLM engineering, the costliest mistakes rarely stem from a misplaced neural layer. More often, weeks of GPU compute go to waste because nobody opened the raw annotation files before training. Two concrete contrasts make this tangible immediately. First, take a multi-microphone meeting room in `AMI`: the same sentence *"So we should keep the budget under fifty thousand"* sounds crisp with sharp sibilants on the close-talk headset (`IHM`), yet drowns in early reverberation and overlapping interruptions on a tabletop array two meters away. If a data loader mistakes column 5 of an `RTTM` file—the **duration** `2.380`—for an **end timestamp**, the slicer sees an end time earlier than the start time `354.750` and silently yields empty audio.

A second shock arrives during dataset sizing. A public corpus homepage may advertise `1,000` nominal hours. Yet after downloading links, dropping dead videos, filtering low-confidence forced alignments, removing overlapping speech, and deduplicating across sources, the usable audio that actually updates model gradients frequently shrinks to roughly `100` hours—a full order of magnitude below the headline figure.

> **Minimal Operational Metrics Box (Aligned with Book-Wide Evaluation and `datasets_benchmarks_ssot.json`)**
>
> - **Effective Trainable Yield ($\eta_{\mathrm{eff}} \uparrow$)**: Ratio of post-curation usable hours $H_{\mathrm{eff}}$ to nominal published hours $H_{\mathrm{nom}}$. Any multi-subset or weakly scraped corpus must report both nominal and effective durations side by side.
> - **Word / Character / Mixed Error Rate ($\mathrm{WER} / \mathrm{CER} / \mathrm{MER} \downarrow$)**: Space-delimited languages such as English use `WER`, unspaced scripts such as Chinese or Thai use `CER`, and Chinese–English code-switching uses `MER` (counting Chinese characters and English words in a shared denominator). Production reports must include both normalized and case/punctuation-preserving orthographic scores.
> - **Diarization Error Rate ($\mathrm{DER} \downarrow$)**: Sum of missed speech, false-alarm speech, and speaker-confusion durations divided by total reference speech duration. Cross-system comparisons must specify the scoring collar (such as `0.0 s` vs. `0.25 s`) and whether overlapping speech is scored.
> - **Four-Layer Plain-Text License Tiers**: Every corpus is audited across four independent layers—code, weights, raw audio, and annotation terms—and tagged as `[Commercial Green]` (Apache-2.0, MIT, CC0, or CC BY 4.0), `[Conditional Yellow]` (CC BY-SA share-alike or per-clip source verification), or `[Non-Commercial Red]` (CC BY-NC, gated LDC commercial fees, or academic-only licenses).

### Core Chapter Symbols

| Symbol | Meaning and Engineering Intuition | First Seen |
|---|---|---|
| $H_{\mathrm{nom}}, H_{\mathrm{eff}}, \eta_{\mathrm{eff}}$ | Nominal published hours, effective trainable hours, and net yield ratio | §29.1.1 |
| $\eta_{\mathrm{alive}}, \eta_{\mathrm{align}}, \eta_{\mathrm{clean}}, \eta_{\mathrm{dedup}}$ | Link-survival, alignment-pass, acoustic-cleanliness, and deduplication retention rates | §29.1.1 |
| $\mathrm{MER}, N_S, N_D, N_I$ | Code-switching Mixed Error Rate and substitution, deletion, insertion counts | §29.3.2 |
| $\Delta_{\mathrm{bias}}, \mathrm{FBR}$ | Entity WER reduction from hotword biasing and false-biasing rate on normal words | §29.3.4 |
| $T_{\mathrm{miss}}, T_{\mathrm{fa}}, T_{\mathrm{conf}}, T_{\mathrm{ref}}$ | Diarization miss, false-alarm, confusion, and reference speech durations | §29.4.1 |
| $f_{\mathrm{start}}, f_{\mathrm{end}}, h_{\mathrm{ms}}$ | Frame-level VAD start/end frame indices and frame hop duration (typically `20 ms`) | §29.4.3 |
| $f_s, f_{\mathrm{vid}}, N_{\mathrm{samp}}, \Delta t_{\mathrm{av}}$ | Audio sample rate, video frame rate, samples per video frame, and AV time offset | §29.4.4 |

---

<a name="sec-29-1"></a>

## 29.1 Audio Data Engineering Methodology, Yield Attrition, and Dual-Track Curation

Before streaming tens of thousands of hours onto a GPU cluster, experienced speech teams run a ten-minute seven-axis data audit. That upfront check keeps sample-rate mismatches, shifted time columns, split leakage, and license contamination out of the training pipeline.

<a name="sec-29-1-1"></a>

### 29.1.1 Seven-Axis Audit Framework, Nominal-to-Effective Yield Ledger, and Five-Tier Onboarding Ladder

Whenever a new corpus arrives, inspect seven fixed properties before writing training code. (1) **Primary provenance and version pinning**: verify the official paper, OpenSLR ID, or LDC catalog number alongside the snapshot date and split version. (2) **Dual-denominator scale and acoustic specs**: check sampling rate (`8 kHz` narrowband telephony, `16 kHz` wideband speech, or `24/48 kHz` full-band), channel count, lossy codec artifacts, and speech-active ratio. (3) **Capture process and alignment pipeline**: separate studio reading, spontaneous conversation, crowdsourced mobile clips, and OCR-scraped video subtitles.

Continue with the remaining four operational checks before ingestion. (4) **Annotation granularity**: identify weak clip tags, uppercase unpunctuated transcripts, punctuated orthography, forced alignments, or frame-level overlapping diarization. (5) **Raw field decoding**: read 20 metadata lines by hand to confirm whether time columns encode `(start, end)` or `(start, duration)`. (6) **Leakage and artifact screening**: audit cross-split speaker overlap, duplicate IDs, and background music. (7) **Four-layer license audit**: verify scripts, pretrained weights, raw audio, and annotations separately so one restricted layer never blocks a commercial release.

![Figure 29-1 (29-SVG-1): Panorama of 34 core speech recognition, Chinese dialect, multi-speaker, and audiovisual corpora with 9 industrial annotation formats](../figures_en/svg/svg_v3_v5_01_corpora_dialects_9annos.svg)

*Figure 29-1 (29-SVG-1) surveys all 34 core corpora and 9 annotation specimens in two panels. Left panel A plots four-axis profiles for multilingual ASR, dialect/special-population speech, and meeting/speaker/AVSR corpora alongside the `T1=21 / T2=13` split and `14 Green / 7 Yellow / 13 Red` license totals. Right panel B maps specimens `01/02/03/04/05/06/08/17/18` in a 3×3 grid and summarizes three recurring timestamp traps: collar/overlap drops, sample-rate rounding drift, and reversed ordering or unlogged latency.*

Newcomers often read "tens of thousands of hours" on a dataset page and size disk quotas or training schedules from that headline figure. In large-scale audio pipelines, effective trainable duration $H_{\mathrm{eff}}$ shrinks from nominal duration $H_{\mathrm{nom}}$ across four multiplicative attrition gates:

$$
\eta_{\mathrm{eff}} = \frac{H_{\mathrm{eff}}}{H_{\mathrm{nom}}} = \eta_{\mathrm{alive}} \cdot \eta_{\mathrm{align}} \cdot \eta_{\mathrm{clean}} \cdot \eta_{\mathrm{dedup}}
\tag{29-1}
$$

Here, $H_{\mathrm{nom}}$ denotes nominal published hours, $H_{\mathrm{eff}}$ denotes final trainable speech hours, $\eta_{\mathrm{alive}} \in (0, 1]$ represents external link survival rate, $\eta_{\mathrm{align}} \in (0, 1]$ represents forced-alignment confidence pass rate, $\eta_{\mathrm{clean}} \in (0, 1]$ denotes retention after removing silence, heavy music, or overlapping voices, and $\eta_{\mathrm{dedup}} \in (0, 1]$ represents unique retention after acoustic and textual cross-corpus deduplication.

Consider a quick mental check. Suppose a web-video corpus advertises $H_{\mathrm{nom}} = 1{,}000\ \mathrm{h}$. Three years later, link survival drops to $\eta_{\mathrm{alive}} = 0.8$ (`800 h`), alignment filtering passes $\eta_{\mathrm{align}} = 0.5$ (`400 h`), Track-S music and overlap removal keeps $\eta_{\mathrm{clean}} = 0.5$ (`200 h`), and cross-source deduplication retains $\eta_{\mathrm{dedup}} = 0.5$. The net yield is $\eta_{\mathrm{eff}} = 0.8 \times 0.5 \times 0.5 \times 0.5 = 0.10$, leaving only **`100 h`** of trainable speech. At the limiting boundaries, a self-hosted lossless studio corpus with human proofreading and no cross-source duplicates approaches $\eta_{\mathrm{eff}} \to 1.0$; conversely, if any single gate collapses—such as dead external links driving $\eta_{\mathrm{alive}} \to 0$—usable duration drops straight to zero.

To keep beginners from getting overwhelmed by multi-terabyte pretraining pools, the table below organizes this chapter's corpora into a five-tier hardware ladder (`Level 0` to `Level 4`):

| Onboarding Tier | Hardware & Storage Budget | Recommended Starter Corpora | Typical Training / Eval Goal | Practical Scope & Guardrail |
|---|---|---|---|---|
| **Level 0** | CPU laptop / `< 500 MiB` | `ASCEND` (`10.62 h`), single `AMI` session | Verify data loaders, `MER` scoring, and `RTTM` parsing | Never train a general model from scratch on a 10-hour micro-corpus |
| **Level 1** | Single consumer GPU / `1–20 GiB` | `AISHELL-1`, `LibriSpeech-100`, `ChildMandarin`, `SeniorTalk` | Run end-to-end ASR fine-tuning and dialect/age probes | Clean studio metrics saturate early; never extrapolate to noisy field audio |
| **Level 2** | Single `1×A800-80GB` / `20–300 GiB` | `MUSAN` + `RIRS_NOISES` + full `AMI` + `AISHELL-4/5` + `LibriMix` | Multi-mic separation, far-field ASR, wake-words, and AVSR | One A800 handles most academic reproductions and domain LoRA runs |
| **Level 3** | 8-GPU team node / `300 GiB–5 TiB` | `LibriHeavy`, `WenetSpeech`, `GigaSpeech v1`, `VoxCeleb2`, `KeSpeech` | Large multilingual/dialect ASR and speaker foundation models | Use `Lhotse` or sharded sequential reads to avoid small-file I/O stalls |
| **Level 4** | Multi-node cluster / `> 5 TiB` | `YODAS v3`, `VoxPopuli`, `WenetSpeech-Yue/Wu/Chuan` pool | Million-hour self-supervised or omni-modal pretraining | Automate cross-corpus deduplication and four-layer license isolation upfront |

<a name="sec-29-1-2"></a>

### 29.1.2 Six-Axis Curation Split Between Track-T (Understanding) and Track-S (Speech Generation)

One of the most frequent structural errors in omni-modal speech engineering is applying one uniform cleaning pipeline to feed both the **Track-T** understanding branch (Thinker, ASR, diarization) and the **Track-S** generation branch (Talker, TTS, neural codecs). Across six physical axes, those two tracks require opposite curation policies:

![Figure 29-2 (Original SVG-11): Dual-track Track-T understanding vs. Track-S speech-generation curation funnel and quality gating](../figures_en/svg/svg_ch11_data_funnel.svg)

*Figure 29-2 (Original SVG-11) shows how raw wild audio forks at ingestion: the upper Track-T branch retains moderate reverberation, ambient noise, and natural overlapping turns for robust comprehension, whereas the lower Track-S branch applies vocal separation, overlap excision, and strict `DNSMOS` gating to yield pure single-speaker speech free of metallic noise or ghost voices.*

| Comparison Axis | Track-T (ASR / Understanding / Diarization) | Track-S (Talker / TTS / Codec Generation) | Typical Cross-Track Failure Mode |
|---|---|---|---|
| **Minimum Bandwidth** | `16 kHz` covers core speech cues (`8 kHz` telephony serves narrowband robustness) | At least `24 kHz`; hi-fi music and vocoders require `44.1 / 48 kHz` | Mixing `8 kHz` telephone audio into a `24 kHz` Talker produces muffled narrowband timbre |
| **Noise & Reverb** | Valuable asset; actively retained and augmented via `MUSAN` / `RIRS` | Zero-tolerance contaminant; requires vocal demixing and dereverberation | Studio-only ASR collapses in live meetings; music-heavy `WenetSpeech` injects BGM artifacts into TTS |
| **Overlapping Speech** | Core target for meeting transcription and `SOT <sc>` separation | Must be excised completely so every clip has strictly one speaker | Even `5%` residual overlaps make zero-shot voice cloning emit phantom second voices during pauses |
| **Segment Boundaries** | Dynamically concatenated to `30 s–10 min` for long-context training | Strictly `3–30 s` complete breath units preserving onset/offset margins | Hard-cutting mid-syllable clips for TTS induces onset clicks and clipped breathing |
| **Transcript Fidelity** | Faithful verbatim fillers, stutters, and dialectal colloquialisms | `< 3%` error ceiling with punctuation aligned tightly to prosodic pauses | Training Talkers on verbatim disfluencies causes erratic hesitations and misplaced pauses |
| **Speaker Clustering** | Required for diarization/voiceprints; optional for generic ASR | Mandatory for zero-shot cloning and multi-speaker timbre control | Missing speaker IDs cause cross-speaker voice drift when stitching reference prompts |

![Figure 29-3 (Original Figure 54): Empirical per-stage survival curve across a six-stage industrial Track-S wild-audio curation funnel](../figures_en/fig54_ch11_emilia_data_funnel.png)

*Figure 29-3 (Original Figure 54) tracks a real industrial Track-S pipeline through standardization, vocal separation, overlap removal, VAD chunking, forced alignment, and acoustic quality scoring, empirically confirming the `20%–35%` net yield captured by Eq. `(29-1)`.*

To support this dual-track split without duplicating terabytes of WAV files, modern speech pipelines have shifted from raw directory trees to declarative data layers—exemplified by the [Lhotse data representation architecture figure](../figures/papers/tier2/PF-95.png) (Zelasko et al., Apache-2.0, local companion diagram). Its `RecordingSet`, `SupervisionSet`, and `CutSet` abstractions keep source waveforms read-only while expressing logical slices and on-the-fly noise mixing inside compact JSONL manifests decoded lazily in the DataLoader. We examine those fields directly in `SPEC-02` below.

---

<a name="sec-29-2"></a>

## 29.2 English, Multilingual Large-Scale ASR, and Speech Translation Corpora (9 Corpora + 4 Annotation Formats)

This section covers the **9 English, multilingual ASR, and speech-translation corpora** assigned to this chapter in `schema/datasets_benchmarks_ssot.json`, paired directly with four foundational recognition and subtitle specimens (`SPEC-01`, `SPEC-02`, `SPEC-05`, and `SPEC-08`).

<a name="sec-29-2-1"></a>

### 29.2.1 `LibriSpeech` (`D08`) and Specimen #01: Classic Kaldi Four-File Layout

**`LibriSpeech` (`D08`, OpenSLR `SLR12`)** is almost every speech engineer's first standard English corpus. Derived from LibriVox public-domain audiobooks, it provides three training splits—`train-clean-100`, `train-clean-360`, and `train-other-500` (roughly `960` training hours, plus validation and test sets totaling around `1,000` hours of `16 kHz` mono FLAC). Its pipeline aligns full audiobook chapters against e-book text via Smith-Waterman alignment, segments utterances at pauses, and partitions recordings into `clean` and `other` tiers using a baseline acoustic model.

Two built-in limitations matter right away. First, every recording is careful read speech devoid of overlapping interruptions, laughter, stutters, or far-field room reverb. Second, original transcripts are **all-uppercase with punctuation stripped**, so models trained on raw `LibriSpeech` cannot output casing or commas. (The punctuation-restored derivative `LibriSpeech-PC` retains `449.10 + 333.13 + 91.61 = 873.84` hours across the three training splits.) Even so, its `Level 1` footprint, `Track-T` role, and `[Commercial Green · CC BY 4.0]` license make it the universal smoke-test baseline for verifying that a new ASR codebase converges cleanly.

The classic directory schema popularized by `LibriSpeech` and `AMI` is the **Kaldi four-file layout**. Below is a verbatim excerpt of [`01_kaldi_utt2spk_text.txt`](../assets/annotations/specimens/01_kaldi_utt2spk_text.txt), lines 7–27 (`wav.scp`, `segments`, and `utt2spk`; lines 29–48 of the full specimen add `spk2utt`, uppercase unpunctuated `text`, and `utt2dur`):

```text
=== wav.scp (recording_id <space> extended_filename_or_pipe) ===
AMI_EN2002a_IHM_A sox -t wav /data/ami/EN2002a/audio/EN2002a.Headset-0.wav -r 16000 -c 1 -b 16 -t wav - |
AMI_EN2002a_IHM_B sox -t wav /data/ami/EN2002a/audio/EN2002a.Headset-1.wav -r 16000 -c 1 -b 16 -t wav - |
AMI_EN2002a_SDM01 ffmpeg -nostdin -loglevel error -i /data/ami/EN2002a/audio/EN2002a.Array1-01.wav -ar 16000 -ac 1 -f wav - |
LS_1089_134686_0000 /data/librispeech/test-clean/1089/134686/1089-134686-0000.flac

=== segments (utt_id recording_id start_sec end_sec) ===
AMI_EN2002a_SPKA-035475-035713 AMI_EN2002a_IHM_A 354.75 357.13
AMI_EN2002a_SPKA-035740-036085 AMI_EN2002a_IHM_A 357.40 360.85
AMI_EN2002a_SPKA-036110-036390 AMI_EN2002a_SDM01 361.10 363.90
AMI_EN2002a_SPKB-035680-035945 AMI_EN2002a_IHM_B 356.80 359.45
AMI_EN2002a_SPKB-036090-036320 AMI_EN2002a_IHM_B 360.90 363.20
LS_1089-134686-0000 LS_1089_134686_0000 0.00 10.43

=== utt2spk (utt_id spk_id; strictly LC_ALL=C sorted, spk_id prefix matches utt_id) ===
AMI_EN2002a_SPKA-035475-035713 AMI_EN2002a_SPKA
AMI_EN2002a_SPKA-035740-036085 AMI_EN2002a_SPKA
AMI_EN2002a_SPKA-036110-036390 AMI_EN2002a_SPKA
AMI_EN2002a_SPKB-035680-035945 AMI_EN2002a_SPKB
AMI_EN2002a_SPKB-036090-036320 AMI_EN2002a_SPKB
LS_1089-134686-0000 LS_1089
```

Three recurring implementation details stand out in this specimen. First, the trailing pipe `|` in `wav.scp` streams resampled `16 kHz` mono 16-bit PCM directly from `sox` or `ffmpeg` into memory, avoiding duplicate WAV copies on disk. Second, columns 3 and 4 of `segments` specify **logical start and end seconds `(start_sec, end_sec)`**, eliminating the need to slice multi-hour meetings into thousands of tiny files. Third, `utt2spk` requires every `utt_id` to begin with its `spk_id` prefix and every file in the directory to be sorted under `LC_ALL=C` byte order; locale-dependent UTF-8 sorting breaks Kaldi sharding and fails `utils/validate_data_dir.sh`. Always derive `spk2utt` automatically from `utt2spk` rather than editing both by hand.

<a name="sec-29-2-2"></a>

### 29.2.2 `LibriHeavy` (`D07`) and Specimen #02: Lhotse `CutSet` and On-the-Fly Mixing

Once training scales to larger models or long-context recognition, `LibriSpeech`'s sub-1,000-hour ceiling and stripped punctuation become clear bottlenecks. **`LibriHeavy` (`D07`, `arXiv:2309.08105`)** expands the same public-domain audiobook domain to **`50,000` hours** of English speech with three major upgrades: preserved casing and punctuation, preceding context text (`pre_texts`) for contextual ASR, and native `Lhotse` JSONL manifests. Watch one strict arithmetic boundary: the official `small (500 h)`, `medium (5k h)`, and `large (50k h)` tiers are **mutually exclusive size tiers**, never summed into `55.5k` hours. Its profile is `Level 2–3`, `Track-T`, and `[Commercial Green · Apache-2.0 manifests + public-domain audio]`.

Alongside the [Lhotse data representation architecture figure](../figures/papers/tier2/PF-95.png), below are verbatim lines 1 (`MonoCut` with relative offset note) and 3 (zero-disk-overhead `MixedCut` noise augmentation) of [`02_lhotse_cutset.jsonl`](../assets/annotations/specimens/02_lhotse_cutset.jsonl); the full 4-line specimen also includes overlapping turns and a `LibriHeavy` long-context cut:

```json
{"id":"ami-EN2002a-SPKA-035475","start":354.75,"duration":2.38,"channel":0,"supervisions":[{"id":"sup-EN2002a-SPKA-035475","recording_id":"AMI_EN2002a_IHM_A","start":0.0,"duration":2.38,"channel":0,"text":"So we should keep the budget under fifty thousand.","language":"English","speaker":"EN2002a_SPKA","custom":{"pre_texts":["We reviewed Q3 hardware expenditure earlier."],"pitfall_note":"supervisions[0].start=0.0 is relative to Cut.start (354.75s), NOT absolute recording time."}}],"recording":{"id":"AMI_EN2002a_IHM_A","sources":[{"type":"file","channels":[0],"source":"data/ami/EN2002a/audio/EN2002a.Headset-0.wav"}],"sampling_rate":16000,"num_samples":34240000,"duration":2140.0,"channel_ids":[0]},"type":"MonoCut"}
```

```json
{"id":"ami-EN2002a-mixed-musan-snr12","tracks":[{"cut":{"id":"ami-EN2002a-SPKA-035475","start":354.75,"duration":2.38,"channel":0,"supervisions":[{"id":"sup-EN2002a-SPKA-035475","recording_id":"AMI_EN2002a_IHM_A","start":0.0,"duration":2.38,"channel":0,"text":"So we should keep the budget under fifty thousand.","language":"English","speaker":"EN2002a_SPKA"}],"recording":{"id":"AMI_EN2002a_IHM_A","sources":[{"type":"file","channels":[0],"source":"data/ami/EN2002a/audio/EN2002a.Headset-0.wav"}],"sampling_rate":16000,"num_samples":34240000,"duration":2140.0,"channel_ids":[0]},"type":"MonoCut"},"offset":0.0,"snr":null,"type":"MixTrack"},{"cut":{"id":"musan-noise-free-sound-0042","start":1.2,"duration":2.38,"channel":0,"supervisions":[],"recording":{"id":"musan-noise-free-sound-0042","sources":[{"type":"file","channels":[0],"source":"data/musan/noise/free-sound/noise-free-sound-0042.wav"}],"sampling_rate":16000,"num_samples":480000,"duration":30.0,"channel_ids":[0]},"type":"MonoCut"},"offset":0.0,"snr":12.0,"type":"MixTrack"}],"custom":{"on_the_fly_mixing":true,"disk_overhead_bytes":0,"note":"MixedCut mixes MUSAN noise at +12 dB SNR lazily during DataLoader iteration with zero duplicated WAV storage."},"type":"MixedCut"}
```

The subtlest coordinate bug hides inside line 1: the outer `Cut` begins at absolute recording time `354.75 s`, whereas the nested `supervisions[0].start` reads `0.0`—a **local offset relative to `Cut.start`**, not the start of the recording! Custom parsers that feed `supervisions[0].start` directly into the source WAV slice silence from the opening seconds of the meeting. Line 3 illustrates why teams favor `MixedCut`: declaring a speech track plus a `MUSAN` noise track at `snr: 12.0` injects calibrated noise lazily during iteration with zero duplicated WAV storage.

![Figure 29-4 (Original 29-ARCH): Lhotse declarative data pipeline, variable-length dynamic bucketing, and multi-stage omni-modal pretraining flow](../figures_en/svg/svg_arch_ch11_lhotse_varlen_5stage_pretrain.svg)

*Figure 29-4 (Original 29-ARCH) connects `SPEC-02`'s `CutSet` and `MixedCut` abstractions to dynamic duration bucketing and multi-stage pretraining streams, preventing fixed-length zero padding from wasting compute.*

<a name="sec-29-2-3"></a>

### 29.2.3 `WenetSpeech` (`D14`) and Specimen #05: NIST `STM` Reference and `CTM` Confidence

**`WenetSpeech` (`D14`)** is a widely used large-scale Mandarin multi-domain ASR corpus drawn from YouTube and podcasts across drama, news, interviews, audiobooks, and variety shows. Its curation pipeline runs OCR on embedded video subtitles and filters candidates via multi-round acoustic confidence, explicitly splitting the corpus into **strong-label, weak-label, and unlabeled** tiers (roughly `10,005` strong-label hours—less than half the nominal volume, directly illustrating Eq. `(29-1)`). Two operational boundaries are non-negotiable. First, television and variety clips carry loud background music and sound effects; they strengthen Track-T noise-robust ASR, but **must never feed Track-S speech generation without vocal separation**. Second, although its page references CC BY 4.0, it appends non-commercial download restrictions and disclaims underlying audio ownership; under our four-layer audit it sits firmly in `Level 3`, `Track-T`, `[Non-Commercial Red]`.

For multi-speaker meetings and long-form ASR scoring, industry pipelines pair NIST **`STM` (reference ground truth)** with **`CTM` (word-level hypotheses and confidences)** to compute time-constrained minimum-permutation WER (`tcpWER`) in `MeetEval`. Below is a verbatim excerpt of [`05_stm_ctm_eval.txt`](../assets/annotations/specimens/05_stm_ctm_eval.txt), lines 7–24 (omitting the 6-line header comment and 6 trailing words):

```text
;; === SECTION 1: NIST STM REFERENCE (file channel speaker begin_time end_time <labels> transcript) ===
AMI_EN2002a 1 SPK_A 354.750 357.130 <o,f0,male> so we should keep the budget under fifty thousand
AMI_EN2002a 1 SPK_B 356.800 359.450 <o,f0,female> yeah thirty thousand makes more sense for q four
AMI_EN2002a 1 SPK_A 357.400 360.850 <o,f0,male> actually wait let us revise that to thirty thousand

;; === SECTION 2: NIST CTM HYPOTHESIS (file channel begin_time duration word confidence) ===
AMI_EN2002a 1 354.780 0.160 so 0.98
AMI_EN2002a 1 354.960 0.140 we 0.99
AMI_EN2002a 1 355.120 0.220 should 0.97
AMI_EN2002a 1 355.360 0.240 keep 0.98
AMI_EN2002a 1 355.620 0.120 the 0.99
AMI_EN2002a 1 355.760 0.340 budget 0.96
AMI_EN2002a 1 356.120 0.280 under 0.95
AMI_EN2002a 1 356.420 0.340 fifty 0.91
AMI_EN2002a 1 356.810 0.310 thousand 0.38
AMI_EN2002a 1 356.860 0.240 yeah 0.41
AMI_EN2002a 1 357.150 0.320 thirty 0.89
AMI_EN2002a 1 357.490 0.360 thousand 0.93
```

Watch the opposite column semantics between the two formats: `STM` columns 4 and 5 encode **`(begin_time, end_time)`** (`354.750` to `357.130`), whereas `CTM` columns 3 and 4 encode **`(begin_time, duration)`** (the word `so` begins at `354.780`, lasts `0.160 s`, and ends at `354.940`). Feeding `CTM` column 4 as an end timestamp corrupts every word window in `MeetEval`. Also inspect the overlap zone at `356.80–357.13 s`: word confidences for `thousand` and `yeah` plunge from steady `0.97` down to `0.38` and `0.41`. In live serving, that local confidence cliff is the cleanest trigger for second-pass LLM rescoring.

<a name="sec-29-2-4"></a>

### 29.2.4 `CoVoST 2` (`D18`) and Specimen #08: Streaming Simultaneous Translation WebVTT

**`CoVoST 2` (`D18`, `arXiv:2007.10310`)** builds a massively multilingual speech-to-text translation corpus atop `Common Voice`, spanning **`21` source languages into English** plus **English into `15` target languages** (`36` translation directions total—always report direction count separately from unique language count). Its main engineering challenge is extreme resource skew: major languages like French, German, and Spanish span hundreds of hours, while tail languages contain only a few hours, requiring temperature-based resampling so low-resource pairs are not drowned out. Its tier is `Level 2`, `Track-T`, `[Commercial Green · CC0 / CC BY 4.0]`.

To evaluate streaming simultaneous speech translation (SimulST), subtitle files must record not only cue end times but also each target phrase's emission timestamp `emit_ms` and the source-word index `read_src_idx` consumed before emission. Below is an English/romanized view of [`08_simul_st_subtitles.vtt`](../assets/annotations/specimens/08_simul_st_subtitles.vtt), lines 23–37, covering Japanese SOV, German verb-final clauses, Mandarin–English code-switching, and tokenizer metadata. Open the bundled UTF-8 specimen file for original Japanese/Chinese scripts and lines 1–22:

```text
00:00:06.450 --> 00:00:08.340 align:start position:10%
[SRC | ja->en SOV_reordering, read_idx=21..26] Kare wa ashita Tokyo e shuppatsu suru yotei desu.
[TGT | emit_ms=7920, lag_ms=1470] He plans to depart for Tokyo tomorrow.

00:00:08.600 --> 00:00:11.420 align:start position:10%
[SRC | de->en verb_final, read_idx=27..35] Weil der Konferenzraum stark nachhallt, muessen wir das Richtmikrofon einschalten.
[TGT | emit_ms=10890, lag_ms=2290] Because the conference room reverberates strongly, we must switch on the directional microphone.

00:00:11.800 --> 00:00:14.250 align:start position:10%
[SRC | zh-en code_switching, read_idx=36..42] Wo ganggang kaishi record zhe duan benchmark ceshi, qing queren yixia sample rate.
[TGT | emit_ms=13580, lag_ms=1780] I just started recording this benchmark test; please verify the sample rate.

00:00:14.600 --> 00:00:17.150 align:start position:10%
[SRC | read_idx=43..50] Report SacreBLEU with explicit zh/ja-mecab tokenizers alongside BLASER 2.0.
[TGT | emit_ms=16420, lag_ms=1820] Report SacreBLEU with explicit zh/ja-mecab tokenizers alongside BLASER 2.0 (see UTF-8 specimen for zh TGT).
```

Guard against three common SimulST pitfalls when parsing `WebVTT`. First, separator syntax differs from SubRip `.srt`: `WebVTT` separates seconds and milliseconds with a **period `.`** (`00:00:01.280`) and omits numeric cue indices, whereas `.srt` uses a **comma `,`** (`00:00:01,280`). Second, lagging metrics such as `AL` and `LAAL` must integrate per-word `emit_ms` against `read_src_idx`, never whole-cue end times. Third, notice the `ja->en` and `de->en` cues: both Japanese clauses and German subordinate clauses place the main verb at the end, so an aggressive short fixed `Wait-k` policy guesses before hearing the verb and hallucinates inverted actions.

<a name="sec-29-2-5"></a>

### 29.2.5 Five Additional Large-Scale English and Multilingual ASR Corpora

Five companion corpora round out the large-scale English and multilingual ASR stack, each occupying a distinct engineering niche:

1. **`YODAS v3` (`D01`, `arXiv:2609.29448`)**: Scales openly licensed web video beyond **`1.1M` hours across `147` languages at `48 kHz`** multi-channel (keep strictly separate from `YODAS v1/v2`—never sum across versions). Its top trap is misreading the `manual` directory tag: it only means the uploader supplied captions manually, not human verbatim proofreading, so forced alignment and download-snapshot logging remain mandatory. Tier: `Level 4`, `Track-T`, `[Commercial Green · CC BY 3.0 with source snapshot]`.
2. **`VoxPopuli` (`D04`)**: European Parliament recordings comprising **`400k` hours of unlabeled multilingual speech** and **`17.3k` hours of speech-to-speech interpretation** (keep modules separate; do not sum). It is the textbook example of a **four-layer license split**: raw audio carries `[Commercial Green · CC0]`, whereas the official repo code and pretrained weights carry `CC BY-NC`. Commercial teams may train from scratch on the CC0 raw audio but must not deploy the official pretrained weights. Tier: `Level 3–4`, `Track-T`, `[Commercial Green · CC0 audio / audit weights separately]`.
3. **`Mozilla Common Voice` (`D11`)**: The largest crowdsourced read-speech corpus, holding **`41,792` total hours (`28,377` validated hours) across `290` languages** in `Scripted Speech Corpus 25.0` (never mix statistics across releases). Avoid two traps: training directly on `validated.tsv` leaks `dev/test` speakers into training (always use the mutually exclusive official `train.tsv`), and lossy browser-AGC MP3 files serve Track-T accent robustness well yet degrade Track-S high-band breathiness. Tier: `Level 2–3`, `Track-T`, `[Commercial Green · CC0 1.0]`.
4. **`GigaSpeech v1` (`D12`, `arXiv:2106.06909`)**: Aggregates audiobooks, podcasts, and YouTube English across `40,000` raw transcribed hours, yielding **`10,000` high-confidence supervised hours** after alignment filtering (note that the remaining `30,000` hours still carry weak transcripts and are not purely unlabeled). Map special punctuation tokens such as `<COMMA>` and `<PERIOD>` before mixing with natural-punctuation corpora. Tier: `Level 3`, `Track-T`, `[Non-Commercial Red · academic non-commercial terms]`.
5. **`AISHELL-1` (`D15`, OpenSLR `SLR33`)**: **`178` hours** of clean indoor Mandarin read speech from `400` speakers at `16 kHz` mono WAV. Compact and regular, it is the default starter baseline for Mandarin ASR tutorials and pipeline smoke tests; however, because studio acoustics and news-style sentences saturate modern models at very low CER, never present `AISHELL-1` scores as evidence of real-world dialect, noise, or conversational performance. Tier: `Level 1`, `Track-T`, `[Commercial Green · Apache-2.0]`.

![Figure 29-5 (Original 29-LIC): Four-layer license isolation (code, weights, raw audio, annotation terms) and compliance intake gate](../figures_en/svg/svg_arch_hb06_eval_license_4layer_gate.svg)

*Figure 29-5 (Original 29-LIC) contrasts `VoxPopuli` and `WenetSpeech` to illustrate why corpus intake must audit code, weights, raw audio, and human annotations independently, blocking non-commercial or share-alike contamination before data enters a commercial training pool.*

---

<a name="sec-29-3"></a>

## 29.3 Chinese Dialects, Code-Switching, and Child/Elderly/Whispered Speech Corpora (12 Corpora + Specimen #17)

Quiet read Mandarin is largely solved in industry. What separates production speech products today is handling **non-Mandarin Sinitic dialects, rapid intra-sentential code-switching, high-pitch short-vocal-tract young children, slow-pausing elderly speakers with vocal tremor, and contextual hotword biasing**. This section analyzes the **12 Chinese dialect, code-switching, and special-population corpora** assigned here alongside hotword-biasing specimen `SPEC-17`.

<a name="sec-29-3-1"></a>

### 29.3.1 Five Core Chinese Dialect Corpora: Mandarin Sub-Dialects, Yue, Wu, Chuan, and Min Nan (5 Corpora)

Chinese dialects are not merely "Mandarin with an accent." They feature distinct tone inventories, checked stop codas, unique lexicons, and competing colloquial vs. literary orthographies. Five corpora form the backbone of Chinese dialect modeling:

1. **`KeSpeech` (`D110`)**: **`1,542` hours** from **`27,237` speakers** across `34` Chinese cities, spanning standard Mandarin and **eight Mandarin sub-dialects** (Northeastern, Beijing, Ji-Lu, Jiao-Liao, Zhongyuan, Lan-Yin, Jiang-Huai, and Southwestern). Its joint transcripts, speaker IDs, and sub-dialect tags natively support multi-task ASR, dialect ID, and speaker verification. Tier: `Level 3`, `Track-T`, `[Non-Commercial Red · academic non-commercial agreement]`.
2. **`WenetSpeech-Yue` (`D136`, `arXiv:2509.03959`)**: A massive **`21,800`-hour** Cantonese (`Yue`) corpus across `10` domains with multi-dimensional labels. Cantonese preserves six lexical tones (nine traditional contour/entering categories), `-p/-t/-k` checked codas, and wide divergence between colloquial Cantonese characters and standard written Chinese; mixing unstandardized colloquial and literary forms inflates CER by `8–15` percentage points. Tier: `Level 4`, `Track-T`, `[Non-Commercial Red · CC BY-NC 4.0]`.
3. **`WenetSpeech-Wu` (`D137`, `arXiv:2601.11027`)**: Roughly **`8,000` hours** of `Wu` speech spanning **`8` sub-dialects** (Shanghai, Suzhou, Hangzhou, Ningbo, Wenzhou, and peers) across **`11` real-world domains**. Wu preserves voiced obstruent initials and complex tone sandhi where Mandarin models fail zero-shot. Crucially, it ships under **`[Commercial Green · Apache-2.0]`**, making it a rare commercial-safe foundation for East China non-Mandarin understanding and synthesis (`Level 3–4`, `Track-T / cleaned Track-S`).
4. **`WenetSpeech-Chuan` (`D138`, `arXiv:2509.18004`)**: **`10,000` hours** of Sichuan–Chongqing Southwestern Mandarin enriched with emotion and scene labels, capturing retroflex-alveolar mergers, nasal mergers, and frequent discourse particles. Note its dual-tier license boundary: **the training pool carries `[Non-Commercial Red · CC BY-NC-SA 4.0]`, whereas the companion `WSC-Eval` benchmark is released separately under `Apache-2.0`**, letting commercial teams adopt `WSC-Eval` for regression gates while isolating the training set (`Level 3–4`, `Track-T`).
5. **`TAT / TAT-MOE` (`D139`)**: Roughly **`146` hours** of human-verified Taiwanese Hokkien (`Min Nan`) training speech. Its core engineering challenge is orthographic standardization across **Han-Roman mixed script, Pe̍h-ōe-jī, and Tâi-lô romanization**, compounded by frequent tri-lingual Min Nan–Mandarin–English switching; locking a single canonical orthography at tokenization prevents CTC loss oscillation. Tier: `Level 1–2`, `Track-T`, `[Non-Commercial Red · research license]`.

<a name="sec-29-3-2"></a>

### 29.3.2 Spontaneous Conversation and Code-Switching Corpora (4 Corpora)

Speakers in live meetings and support calls rarely speak textbook prose; they insert English technical terms mid-clause, interrupt each other, and reduce unstressed syllables. Evaluating Chinese–English mixed speech requires a single unified **Mixed Error Rate (`MER`)** rather than isolated `WER` and `CER` scores:

$$
\mathrm{MER} = \frac{N_S + N_D + N_I}{N_{\mathrm{ref,zh}} + N_{\mathrm{ref,en}}}
\tag{29-2}
$$

Here, $N_S$, $N_D$, and $N_I$ denote substitution, deletion, and insertion counts computed over a hybrid token sequence (Chinese split by character, English split by space-delimited word), $N_{\mathrm{ref,zh}}$ represents the count of reference Chinese characters, and $N_{\mathrm{ref,en}}$ represents the count of reference English words. Take an `11`-unit mixed utterance containing `9` Chinese characters plus `2` English words (`record` and `benchmark`), as in *"Wo ganggang kaishi record zhe duan benchmark ceshi"*. If the recognizer transcribes `record` into a three-character Chinese phonetic transliteration (*"rui-ke-de"*), that single switch error triggers `1` substitution plus `2` insertions, pushing sentence `MER` to `3 / 11 ≈ 27.3%`. Test custom mixed sentences directly inside `Micro-Simulator: Sim-12 (WER/CER/MER Text Normalization Differ)`.

1. **`MagicData-RAMC` (`D111`, `arXiv:2203.16844`, OpenSLR `SLR123`)**: **`180` hours across `351` sessions and `663` speakers** of spontaneous mobile-phone Mandarin two-party chats with precise speaker turns and overlap timestamps, exposing fast articulation, syllable reduction, and brief backchannels absent from `AISHELL-1`. Tier: `Level 2`, `Track-T`, `[Non-Commercial Red · CC BY-NC-ND 4.0]`.
2. **`ASCEND` (`D112`, `arXiv:2112.06223`)**: **`10.62` hours** (roughly `12,300` utterances) of spontaneous Mandarin–English code-switching from `23` Hong Kong bilingual speakers, tagged per utterance as `zh`, `en`, or `mixed` and downloadable without gating on Hugging Face. It is the ideal `Level 0` starter set for testing `MER` pipelines and code-switch regressions (`Track-T`, `[Conditional Yellow · CC BY-SA 4.0]`).
3. **`SEAME` (`D113`, `LDC2015S04`)**: The academic benchmark for dense **intra-sentential** Mandarin–English switching from Singaporean and Malaysian bilinguals. Always enforce **dual-denominator reporting**: raw LDC recordings total roughly **`192` hours**, whereas silence-trimmed literature splits span **`99–115` hours**; verify exact `dev_man` and `dev_sge` split parity across papers. Tier: `Level 2`, `Track-T`, `[Non-Commercial Red · paid LDC license]`.
4. **`CALLHOME` and `Buckeye Speech Corpus` (`D117`)**: Together, these classics reveal the physical reality of spontaneous English. `CALLHOME` supplies physically separated dual-channel `8 kHz` international phone calls (`500` multilingual diarization sessions, LDC license). `Buckeye` provides **hand-corrected phonetic transcriptions** of conversational Ohio English and also requires **dual-denominator reporting** (`~38` total recording hours vs. **`~21.8` hours** of phonetically labeled interviewee speech, roughly `297k` words). Listening to `Buckeye` shows words like *"probably"* routinely collapsing to two syllables (*"prah-ly"*), exposing the gap between canonical dictionary pronunciations and live articulation. Tier: `Level 1–2`, `Track-T`, `[Non-Commercial Red · research / LDC license]`.

<a name="sec-29-3-3"></a>

### 29.3.3 Child and Elderly Speech Corpora: Short Vocal Tracts and Aging Prosody (3 Corpora)

Adult-trained speech models routinely double their error rate when deployed on early-education robots or elder-care assistants. The acoustic causes sit at opposite physiological poles. Preschool children have vocal tracts roughly `60%` of adult length, shifting formants sharply upward and pushing fundamental frequency $f_0$ past `300–400 Hz` into coarser upper Mel bins while articulation is still developing. Conversely, speakers aged `75+` exhibit glottal tremor, breathiness, reduced vocal intensity, and long mid-sentence cognitive pauses that fixed `500 ms` silence VAD thresholds prematurely chop apart.

1. **`MyST` (`My Science Tutor`, `D140`, `LDC2021S05`)**: Roughly **`393–400` hours** of spontaneous English science-tutoring dialogues with US grades 3–5 students—the largest public conversational child-speech corpus, rich in thinking pauses, self-repairs, and non-standard syntax. Tier: `Level 2–3`, `Track-T`, `[Non-Commercial Red · LDC2021S05 / CC BY-NC-SA 4.0]`.
2. **`ChildMandarin` (`D141`, `arXiv:2409.18584`)**: **`41.25` hours** of human-annotated Mandarin from **`397` preschool children aged `3–5`** across `22` Chinese provinces, filling a longstanding gap in high-$f_0$, short-tract Mandarin ASR tuning and evaluation. Tier: `Level 1`, `Track-T`, `[Non-Commercial Red · CC BY-NC-SA 4.0]`.
3. **`SeniorTalk` (`D142`, `arXiv:2503.16578`)**: BAAI's **`55.53`-hour** corpus across **`101` sessions and `202` Chinese speakers aged `75–85`**, capturing slow cadence, long pauses, vocal tremor, and regional dialect coloring. Running both ASR and end-of-turn (EOT) detectors on `SeniorTalk` immediately exposes premature cut-off bugs in commercial voice assistants. Tier: `Level 1`, `Track-T`, `[Non-Commercial Red · CC BY-NC-SA 4.0]`.

![Figure 29-6 (Original Figure 156): Locality-sensitive hashing deduplication S-curve across multi-source pools and synthetic self-training collapse](../figures_en/fig156_ch09_lsh_scurve_synthetic_collapse.png)

*Figure 29-6 (Original Figure 156) highlights two scaling hazards when expanding dialect and tail-population data: left, cross-corpus duplicates must be filtered via LSH acoustic/text similarity thresholds to stop test leakage; right, recursive training on synthetic audio sharpens and collapses tail distributions, leaving real dialect and age recordings indispensable.*

<a name="sec-29-3-4"></a>

### 29.3.4 Specimen #17: Hotword Biasing CTM Diff, Over-Trigger Counterexample, and Punctuation Flip

In clinical dictation, financial research, and enterprise directories, general ASR fine-tuning struggles with newly coined drug names, ticker acronyms, and staff names. Industry systems add **contextual hotword biasing**, but cranking up boost weights blindly creates collateral damage. Production gates therefore pair **target entity WER gain** with **False Biasing Rate (`FBR`)**:

$$
\Delta_{\mathrm{bias}} = \mathrm{B\text{-}WER}_{\mathrm{base}} - \mathrm{B\text{-}WER}_{\mathrm{bias}}, \qquad
\mathrm{FBR} = \frac{N_{\mathrm{false\_hijack}}}{N_{\mathrm{normal\_words}}}
\tag{29-3}
$$

Here, $\mathrm{B\text{-}WER}_{\mathrm{base}}$ and $\mathrm{B\text{-}WER}_{\mathrm{bias}}$ denote biased/hotword entity WER (or CER) before and after contextual biasing, and $\Delta_{\mathrm{bias}}$ represents net biasing gain. Following Chapter 32 Eq. `(32-2)`, `B-WER` tracks biased hotwords whereas `U-WER` tracks unbiased regular words; $N_{\mathrm{false\_hijack}}$ counts normal words initially transcribed accurately that over-aggressive biasing hijacked into a phonetically similar hotword, and $N_{\mathrm{normal\_words}}$ denotes total non-hotword tokens.

Below is an English/pinyin-glossed view of [`17_hotword_bias_ctm_diff.txt`](../assets/annotations/specimens/17_hotword_bias_ctm_diff.txt), lines 7–39 (anchored to `ContextASR-Bench`, `arXiv:2507.05727`; open the bundled UTF-8 specimen file for the original Chinese characters):

```text
=== CASE A: POSITIVE HOTWORD RECOVERY (Medical + Financial Entities) ===
# BEFORE BIASING (CTM: file ch begin dur word conf)
CTX_001 1 0.120 0.420 a-si-pi-lin[wrong_homophone_aspirin] 0.44
CTX_001 1 0.560 0.280 mei-ri[daily] 0.96
CTX_001 1 0.860 0.340 yi-bai-hao-ke[100mg] 0.91
CTX_002 1 0.150 0.480 non-gap 0.39
CTX_002 1 0.650 0.310 revenue 0.98
CTX_002 1 0.980 0.240 in 0.99
CTX_002 1 1.240 0.390 Emilia 0.42

# AFTER BIASING (boost=4.5)
CTX_001 1 0.120 0.420 a-si-pi-lin[Aspirin_fixed] 0.94   # +0.50 conf, entity fixed
CTX_001 1 0.560 0.280 mei-ri[daily] 0.96
CTX_001 1 0.860 0.340 yi-bai-hao-ke[100mg] 0.92
CTX_002 1 0.150 0.480 non-GAAP 0.93                     # +0.54 conf, acronym fixed
CTX_002 1 0.650 0.310 revenue 0.98
CTX_002 1 0.980 0.240 in 0.99
CTX_002 1 1.240 0.390 EMEA 0.91                         # +0.49 conf, region fixed

=== CASE B: FALSE BIASING OVER-TRIGGER COUNTEREXAMPLE (boost=4.5 too high!) ===
# Ground Truth: "Doctor please check, the patient has open-mouth (zhang-zui) breathing difficulty."
# BEFORE BIASING (correct):
CTX_003 1 1.420 0.360 zhang-zui[open_mouth] 0.92
CTX_003 1 1.800 0.540 hu-xi-kun-nan[dyspnea] 0.95
# AFTER OVER-AGGRESSIVE BIASING (FALSE BIASING ERROR!):
CTX_003 1 1.420 0.360 Zhang-Wei[person_hotword] 0.79    # ERROR: normal clinical phrase hijacked!
CTX_003 1 1.800 0.540 hu-xi-kun-nan[dyspnea] 0.95

=== CASE C: PUNCTUATION & ITN MEANING REVERSAL (Normalized WER hides total flip) ===
REF_ORTHOGRAPHIC : Bu yao, gei Zhang Wei zhuan 50,300 yuan. ("No, transfer 50,300 CNY to Zhang Wei.")
HYP_ORTHOGRAPHIC : Bu yao gei Zhang Wei zhuan 50,300 yuan. ("Do NOT transfer 50,300 CNY to Zhang Wei.")
NORMALIZED_WER   : 0.00%   # DANGEROUS ARTIFACT: stripping comma turns opposite financial intent into 0% WER!
ORTHOGRAPHIC_ERR : FAIL    # Mandatory dual-report (Normalized + Orthographic WER/CER + ITN exact match).
```

These three cases crystallize hotword and inverse text normalization (ITN) engineering. In Case A, biasing lifts low-confidence errors (`0.44` misspelled aspirin, `0.39` `"non-gap"`, `0.42` `"Emilia"`) cleanly into `Aspirin (0.94)`, `non-GAAP (0.93)`, and `EMEA (0.91)`. In Case B, the same `boost = 4.5` hijacks the ordinary clinical phrase *zhang-zui* ("open-mouth breathing") into the person hotword *Zhang Wei*, creating a clinical safety risk. In Case C, dropping a single comma flips *"No, transfer 50,300 CNY to Zhang Wei"* into *"Do NOT transfer 50,300 CNY to Zhang Wei,"* yet aggressive punctuation-stripped WER reports a deceptive **`0.00%`**. Production sign-off must therefore enforce dual reporting (normalized plus orthographic error) and cap `FBR` explicitly.

---

<a name="sec-29-4"></a>

## 29.4 Acoustic Front-End, Multi-Mic Meetings, Speaker Verification, and AVSR Corpora (13 Corpora + 4 Annotation Formats)

Outside quiet close-talk microphones, live audio interfaces confront overlapping meeting speakers, cabin wind and road noise, living-room television music, and ultra-low SNR conditions where sound alone breaks down. This section dissects the **13 front-end, meeting, voiceprint, and audiovisual corpora** assigned here alongside four industrial specimens: `SPEC-03` (Praat `TextGrid`), `SPEC-04` (NIST `RTTM`), `SPEC-06` (`AVA-Speech` dense VAD), and `SPEC-18` (`SOT <sc>` vs. `RTTM`).

<a name="sec-29-4-1"></a>

### 29.4.1 `AMI Meeting Corpus` (`D94`) and Specimens #03, #04: `TextGrid` and `RTTM`

**`AMI Meeting Corpus` (`D94`)** remains the foundational multi-channel meeting corpus, capturing roughly **`100` hours** of four-party English product-design meetings. Its defining strength is **synchronous multi-view capture**: every meeting provides close-talk individual headsets (`IHM`), a single distant tabletop mic (`SDM`), and an `8`-channel circular microphone array (`MDM`), paired with human-verified word timestamps and speaker diarization. Downloading a single `~300 MiB` session at `Level 1` and comparing `IHM` against `SDM` at the same timestamp teaches room reverberation and far-field attenuation better than any textbook diagram. Tier: `Level 1–2`, `Track-T`, `[Commercial Green · CC BY 4.0]`.

Multi-speaker diarization accuracy is measured via Diarization Error Rate (`DER`):

$$
\mathrm{DER} = \frac{T_{\mathrm{miss}} + T_{\mathrm{fa}} + T_{\mathrm{conf}}}{T_{\mathrm{ref}}}
\tag{29-4}
$$

Here, $T_{\mathrm{miss}}$ denotes missed-speech duration, $T_{\mathrm{fa}}$ denotes false-alarm speech duration, $T_{\mathrm{conf}}$ denotes speaker-confusion duration where speech is detected but assigned to the wrong speaker, and $T_{\mathrm{ref}}$ represents total reference speech duration (summing overlapping speakers separately). Check a concrete boundary: in a `100 s` meeting with `12 s` of two-speaker overlap, any single-label clustering pipeline that ignores overlaps automatically suffers at least `12 s` of misses, locking strict `collar = 0.0 s` `DER` above `12%`. Silently relaxing the scoring collar to `0.25 s` and excluding overlap zones can artificially shave `10–15` percentage points off the headline score.

Paired with `AMI`, below are verbatim excerpts from two ubiquitous phonetic and diarization files. First, [`03_praat.TextGrid`](../assets/annotations/specimens/03_praat.TextGrid), lines 1–26 (`words` tier) and 47–68 (`phones` tier with ARPAbet stress markers, ready to inspect in Praat over a spectrogram):

```text
File type = "ooTextFile"
Object class = "TextGrid"

xmin = 0.000
xmax = 2.640
tiers? <exists>
size = 2
item []:
    item [1]:
        class = "IntervalTier"
        name = "words"
        xmin = 0.000
        xmax = 2.640
        intervals: size = 8
        intervals [1]:
            xmin = 0.000
            xmax = 0.140
            text = ""
        intervals [2]:
            xmin = 0.140
            xmax = 0.360
            text = "keep"
        intervals [3]:
            xmin = 0.360
            xmax = 0.480
            text = "the"
```

```text
    item [2]:
        class = "IntervalTier"
        name = "phones"
        xmin = 0.000
        xmax = 2.640
        intervals: size = 25
        intervals [1]:
            xmin = 0.000
            xmax = 0.140
            text = "sil"
        intervals [2]:
            xmin = 0.140
            xmax = 0.210
            text = "K"
        intervals [3]:
            xmin = 0.210
            xmax = 0.300
            text = "IY1"
        intervals [4]:
            xmin = 0.300
            xmax = 0.360
            text = "P"
```

Two strict invariants govern `TextGrid` parsers and exporters. First, intervals inside every `IntervalTier` must be **strictly contiguous with zero gaps or overlaps**: each interval's `xmax` must equal the next interval's `xmin`, starting at `0.000`, ending at `2.640`, and explicitly marking silence as `""` or `"sil"`; even a `1 ms` gap makes Praat reject the file. Second, ARPAbet vowel suffixes `1`, `2`, and `0` encode **primary stress, secondary stress, and unstressed syllables** (such as `IY1` or `AH0`); stripping stress digits during TTS alignment flattens English rhythm.

Next, examine the universal text format for speaker diarization—verbatim lines 1–9 of [`04_nist_diarization.rttm`](../assets/annotations/specimens/04_nist_diarization.rttm) showing four-speaker overlapping turns in `AMI_EN2002a` (lines 10–30 add `AMI_ES2004a`, `AliMeeting`, and `DIHARD-III` entries):

```text
SPEAKER AMI_EN2002a 1 354.750 2.380 <NA> <NA> SPK_A <NA> <NA>
SPEAKER AMI_EN2002a 1 356.800 2.650 <NA> <NA> SPK_B <NA> <NA>
SPEAKER AMI_EN2002a 1 357.400 3.450 <NA> <NA> SPK_A <NA> <NA>
SPEAKER AMI_EN2002a 1 359.850 1.420 <NA> <NA> SPK_C <NA> <NA>
SPEAKER AMI_EN2002a 1 360.900 2.300 <NA> <NA> SPK_B <NA> <NA>
SPEAKER AMI_EN2002a 1 361.100 2.800 <NA> <NA> SPK_A <NA> <NA>
SPEAKER AMI_EN2002a 1 364.200 1.950 <NA> <NA> SPK_C <NA> <NA>
SPEAKER AMI_EN2002a 1 365.900 2.750 <NA> <NA> SPK_D <NA> <NA>
SPEAKER AMI_EN2002a 1 368.100 3.200 <NA> <NA> SPK_A <NA> <NA>
```

NIST `RTTM` uses **10 space-delimited columns**: column 1 is always `SPEAKER`, column 2 is recording ID, column 3 is channel (`1`), column 4 `tbeg` is start time in seconds, **column 5 `tdur` is duration in seconds (`end = tbeg + tdur`)**, columns 6, 7, 9, and 10 are `<NA>`, and column 8 is speaker ID. Checking the first two lines mentally reveals the overlap immediately: `SPK_A` speaks from `354.750` to `354.750 + 2.380 = 357.130 s`, while `SPK_B` jumps in at `356.800 s`, creating `330 ms` of simultaneous speech across `[356.800, 357.130] s`.

![Figure 29-7 (Original 29-SPK): Multi-speaker diarization, voiceprint enrollment, and target speaker extraction (TSE) stack](../figures_en/svg/svg_v3_v1_11_speaker_stack_tse.svg)

*Figure 29-7 (Original 29-SPK) connects `RTTM` diarization, overlap detection, `VoxCeleb2` speaker embeddings, and target speaker extraction, illustrating how multi-speaker corpora separately train front-end separation and speaker attribution.*

<a name="sec-29-4-2"></a>

### 29.4.2 `NOTSOFAR-1` (`D98`), `AISHELL-4/5`, and Specimen #18: `SOT <sc>` vs. `RTTM`

Real office meetings and vehicle cabins demand end-to-end "who said what" transcripts rather than bare speaker segments. **`NOTSOFAR-1` (`D98`, `arXiv:2401.08887`)** provides **`315` real office meetings** recorded on single and multi-device setups alongside **`1,000` hours** of simulated meeting training data, anchoring far-field single-channel separation and Serialized Output Training (`SOT`) benchmarks. Tier: `Level 2`, `Track-T`, `[Commercial Green]`.

For Chinese multi-mic meetings and automotive cabins, **`AISHELL-4` (`D17`, OpenSLR `SLR111`)** and **`AISHELL-5` (`D135`, `arXiv:2505.23036`, OpenSLR `SLR159`)** form a matched pair. `AISHELL-4` records **`211` meetings totaling `120` hours** on an `8`-channel circular array with `14%–19%` natural overlap—never mix single-channel (`Channel 0`) and `8`-mic beamformed rows in one comparison table. `AISHELL-5` moves into real driving hybrid electric vehicles (HEVs), collecting **`> 100` hours** of `4`-mic ceiling-array multi-speaker Mandarin plus roughly **`40` hours** of multi-channel cabin noise (`260` speakers, `60+` driving conditions) exposing early cabin reflections, road/wind noise, and speaker-echo coupling. Both share **`[Conditional Yellow · CC BY-SA 4.0]`** (mind ShareAlike propagation) at `Level 2`, `Track-T`.

When meeting transcription moves from separate-then-recognize pipelines to end-to-end autoregressive LLMs, target labels shift from 10-column `RTTM` to **Serialized Output Training (`SOT`) `<sc>` sequences**. Below is a verbatim excerpt of [`18_sot_sc_vs_rttm.txt`](../assets/annotations/specimens/18_sot_sc_vs_rttm.txt), lines 7–21 (omitting the 6-line header comment):

```text
=== PART 1: GROUND-TRUTH OVERLAPPING RTTM (10-COLUMN NIST FORMAT) ===
SPEAKER AMI_EN2002a 1 354.750 2.380 <NA> <NA> SPK_A <NA> <NA>
SPEAKER AMI_EN2002a 1 356.800 2.650 <NA> <NA> SPK_B <NA> <NA>
SPEAKER AMI_EN2002a 1 357.400 3.450 <NA> <NA> SPK_A <NA> <NA>
# Overlap 1: [356.800, 357.130] = 330 ms (SPK_A & SPK_B simultaneous)
# Overlap 2: [357.400, 359.450] = 2050 ms (SPK_B & SPK_A simultaneous retraction!)

=== PART 2: SERIALIZED OUTPUT TRAINING (SOT) TARGET SEQUENCE ===
UTT_ID: AMI_EN2002a_window_35475_36085
SOT_REF: so we should keep the budget under fifty thousand <sc> yeah thirty thousand makes more sense for q four <sc> actually wait let us revise that to thirty thousand

=== PART 3: FAILURE MODE OF NAIVE SINGLE-STREAM ASR (NO <sc> ATTRIBUTION) ===
NAIVE_ASR_HYP: so we should keep the budget under thirty thousand makes more sense for q four
FAILURE_DIAGNOSIS: Single-speaker ASR deletes the quieter overlapping voice and wrongly attributes the 30k proposal to SPK_A, reversing meeting ownership!
SCORING_REQUIREMENT: Evaluate multi-speaker meetings with MeetEval cpWER / tcpWER (collar=0.0s, overlaps included) rather than standard single-stream WER.
```

Notice the counterintuitive ordering rule in `SOT`: even though `SPK_B` interrupts at `356.800 s` while `SPK_A` is still speaking, `SOT` **never interleaves words chronologically across speakers**. Instead, it orders utterances strictly by **onset time**, writes `SPK_A`'s entire turn, inserts the speaker-change delimiter `<sc>`, and then appends `SPK_B`'s full turn. That flattening makes autoregressive decoding easy to learn, yet drops exact word timestamps—so UI products requiring click-to-seek playback must still pair `SOT` with `RTTM` or timestamp tokens.

![Figure 29-8 (Original 29-MIX): Cocktail-party multi-mic array pickup, spatial beamforming, and overlapping stream separation](../figures_en/svg/svg_v3_v1_12_cocktail_table_filter.svg)

*Figure 29-8 (Original 29-MIX) matches the acoustic geometry of `AISHELL-4`, `AISHELL-5`, and `NOTSOFAR-1`, showing how multi-microphone arrays exploit arrival-direction differences to suppress off-axis interferers and cabin noise.*

<a name="sec-29-4-3"></a>

### 29.4.3 `AVA-Speech` (`D104`), Acoustic Front-End Foundations, and Specimen #06: Four-Class Dense VAD

Living-room television, car radios, and open offices are prime failure zones for Voice Activity Detection (VAD). **`AVA-Speech` (`D104`, `arXiv:1808.00606`)** densely annotates **`45` hours** of movie clips into four fine-grained classes—**`NO_SPEECH`, `CLEAN_SPEECH`, `SPEECH_WITH_MUSIC`, and `SPEECH_WITH_NOISE`**—directly testing whether a detector can reject pure music without slicing away voice spoken over background soundtracks. Tier: `Level 1–2`, `Track-T`, `[Conditional Yellow · CC BY 4.0 labels / audit movie source]`.

Converting continuous millisecond VAD spans into frame-level binary cross-entropy targets at hop size $h_{\mathrm{ms}}$ (commonly `20 ms`, or `50 Hz`) follows:

$$
f_{\mathrm{start}} = \left\lfloor \frac{t_{\mathrm{start,ms}}}{h_{\mathrm{ms}}} \right\rfloor, \qquad
f_{\mathrm{end}} = \left\lfloor \frac{t_{\mathrm{end,ms}}}{h_{\mathrm{ms}}} \right\rfloor
\tag{29-5}
$$

Here, $t_{\mathrm{start,ms}}$ and $t_{\mathrm{end,ms}}$ denote relative start and end timestamps in milliseconds within the clip, $h_{\mathrm{ms}}$ represents acoustic frame hop (`20 ms`), and $f_{\mathrm{start}}, f_{\mathrm{end}}$ denote integer frame indices. A quick check: for relative span `2180–5670 ms`, $f_{\mathrm{start}} = \lfloor 2180 / 20 \rfloor = 109$ and $f_{\mathrm{end}} = \lfloor 5670 / 20 \rfloor = 283$. Mixing seconds with milliseconds or introducing an off-by-one boundary error shifts an entire batch of frame labels.

Below is a verbatim excerpt of [`06_ava_vad_audacity.txt`](../assets/annotations/specimens/06_ava_vad_audacity.txt), lines 7–23 (omitting the 6-line header comment), pairing the 4-column `AVA-Speech` CSV with 3-column tab-separated Audacity labels ready to overlay on waveforms:

```text
=== SECTION 1: AVA-SPEECH DENSE CSV (video_id,start_sec,end_sec,label) ===
5BDj0ow5hnA,900.00,902.18,NO_SPEECH
5BDj0ow5hnA,902.18,905.67,SPEECH_WITH_MUSIC
5BDj0ow5hnA,905.67,907.40,NO_SPEECH
5BDj0ow5hnA,907.40,911.82,CLEAN_SPEECH
5BDj0ow5hnA,911.82,915.26,SPEECH_WITH_NOISE
5BDj0ow5hnA,915.26,917.90,NO_SPEECH
5BDj0ow5hnA,917.90,922.44,SPEECH_WITH_MUSIC

=== SECTION 2: AUDACITY LABELS (TAB-SEPARATED, RELATIVE TO 900.00s CLIP START) ===
0.000000	2.180000	NO_SPEECH [frames 0..108]
2.180000	5.670000	SPEECH_WITH_MUSIC [frames 109..283]
5.670000	7.400000	NO_SPEECH [frames 283..369]
7.400000	11.820000	CLEAN_SPEECH [frames 370..590]
11.820000	15.260000	SPEECH_WITH_NOISE [frames 591..762]
15.260000	17.900000	NO_SPEECH [frames 763..894]
17.900000	22.440000	SPEECH_WITH_MUSIC [frames 895..1121]
```

![Figure 29-9 (Original Figure 159): Dual-threshold Schmitt hysteresis VAD and empty feasible region under heavy background music](../figures_en/fig159_ch11_vad_schmitt_empty_feasible.png)

*Figure 29-9 (Original Figure 159) pairs directly with `AVA-Speech`, illustrating why single-threshold energy VAD hits an empty feasible region under loud music—low thresholds trigger on BGM while high thresholds clip trailing syllables—making neural frame VAD with hysteresis essential.*

Five essential front-end corpora complement `AVA-Speech` across augmentation, echo cancellation, separation, and wake-word spotting:

1. **`MUSAN` (`D102`, `arXiv:1510.08484`, OpenSLR `SLR17`)**: Roughly **`109` hours** of `16 kHz` evergreen augmentation audio split into **music (`42 h`), `12`-language interfering speech (`60 h`), and ambient noise (`7 h`)**. Avoid treating `speech/` as an ASR training set; its purpose is synthesizing realistic multi-talker babble interference. Tier: `Level 2`, `Track-T augmentation`, `[Commercial Green · CC BY 4.0 & public domain]`.
2. **`RIRS_NOISES` (`D103`, OpenSLR `SLR28`)**: Roughly **`60,000` simulated room impulse responses** spanning small, medium, and large `RT60` profiles plus **`325` real measured RIRs** and isotropic noise. Convolving clean near-field speech with these RIRs simulates far-field reverberation at zero collection cost inside `Lhotse` dynamic pipelines. Tier: `Level 2`, `Track-T augmentation`, `[Commercial Green · Apache-2.0]`.
3. **`Microsoft AEC-Challenge` (`D105`, `arXiv:2009.04972`)**: **`100+` hours of synthetic quadruples** (near-end speech, far-end reference, nonlinear echo, microphone mix) plus tens of thousands of real crowdsourced device recordings spanning far-end single-talk, near-end single-talk, and **double-talk**. It is vital for training hands-free full-duplex echo cancellation that stops devices from interrupting themselves. Tier: `Level 2`, `Track-T / full-duplex front-end`, `[Conditional Yellow · Microsoft research & mixed source terms]`.
4. **`LibriMix` (`Libri2Mix / Libri3Mix`, `D108`, `arXiv:2005.11262`)**: An LDC-free open speech separation corpus built from `LibriSpeech` and `WHAM!` noise (`Libri2Mix 270 h`, `Libri3Mix 186 h`) with `mix_clean`, `mix_both`, and `mix_single` tracks, removing legacy `WSJ0-2mix` commercial gates. Tier: `Level 2`, `Track-T front-end`, `[Commercial Green · CC BY 4.0 on mix_clean]`.
5. **`MobvoiHotwords` (`D128`, OpenSLR `SLR87`)**: Roughly **`144+` hours** of two Mandarin wake words (*"Hi xiaowen"* and *"Nihao Wenwen"* recorded by `788` speakers at `1 m / 3 m / 5 m`) plus **`~220` hours** of negative speech. Because positive wake events are sparse across a full day, never report raw accuracy; always plot False Rejection Rate (`FRR`) against False Alarms per hour (`FA/h`) DET curves. Tier: `Level 2`, `Track-T edge front-end`, `[Commercial Green · Apache-2.0]`.

<a name="sec-29-4-4"></a>

### 29.4.4 Speaker Foundation `VoxCeleb2` (`D92`) and AVSR Lip-Reading `LRS3-TED` (`D123`), `AISHELL-6-Whisper` (`D143`)

When SNR falls below `-5 dB` or a user speaks in voiceless **whisper ($f_0 = 0$)** for privacy, audio-only front ends break down. Pairing speaker identity embeddings with **25 fps visual lip movement** rescues recognition. Standard speech audio and AVSR video obey an exact integer sample-per-frame identity plus an asymmetric human audiovisual sync window:

$$
N_{\mathrm{samp}} = \frac{f_s}{f_{\mathrm{vid}}} = \frac{16000}{25} = 640, \qquad
\Delta t_{\mathrm{av}} \in [-45,\; +125]\ \mathrm{ms}
\tag{29-6}
$$

Here, $f_s = 16{,}000\ \mathrm{Hz}$ denotes the standard speech sampling rate, $f_{\mathrm{vid}} = 25\ \mathrm{fps}$ denotes the canonical AVSR video frame rate (`40 ms` per frame), $N_{\mathrm{samp}} = 640$ represents the exact integer audio sample count aligned to one video frame, and $\Delta t_{\mathrm{av}} = t_{\mathrm{aud}} - t_{\mathrm{vid}}$ represents audio offset relative to lip motion. Because sound naturally lags sight in air, human perception rejects early audio beyond `-45 ms` far more strictly than late audio up to `+125 ms`.

![Figure 29-10 (Original 29-AVSR): Exact 640-sample alignment between 25 fps lip ROI and 16 kHz audio frames for noise-robust and whisper visual fusion](../figures_en/svg/svg_v3_v1_13_avsr_lip_fusion.svg)

*Figure 29-10 (Original 29-AVSR) illustrates the physical contract behind `LRS3-TED` and `AISHELL-6-Whisper`: aligning every `40 ms` lip crop to exactly `640` audio samples cuts `-5 dB` babble WER sharply and replaces failing energy VAD during voiceless whispers.*

The final three core corpora anchor speaker verification, English lip-reading, and parallel Mandarin whispered AVSR:

1. **`VoxCeleb2` (`D92`, `arXiv:1806.05622`)**: Automated face tracking and `SyncNet` audiovisual verification curate **`6,112` speakers and `> 1.1M` clips (`~2,400` hours)** from public interviews, powering open speaker models (`ECAPA-TDNN`, `ReDimNet`) and audiovisual self-supervised pretraining. Evaluate on `VoxCeleb1` (`Vox1-O / E / H`) while watching for same-session channel bias inflating verification scores. Tier: `Level 3`, `Track-T / speaker`, `[Conditional Yellow · CC BY 4.0 metadata / audit video source]`.
2. **`LRS3-TED` (`D123`, `arXiv:1809.00496`)**: Roughly **`438–475` hours** of `25 fps` TED and TEDx talks, serving as the core English AVSR benchmark. Always separate **`30 h` low-resource `trainval` fine-tuning** from **`433 h` full fine-tuning**, and report WER across `MUSAN` babble curves (`-5 / 0 / +5 / +10 dB`) rather than clean-only scores. Tier: `Level 2–3`, `Track-T / AVSR`, `[Conditional Yellow · TED research terms]`.
3. **`AISHELL-6-Whisper` (`D143`, `arXiv:2509.23833`)**: **`59.3` hours** of parallel Mandarin audiovisual speech comprising **`29.8` hours of voiceless ($f_0 = 0$) whispers** and **`29.5` hours of matched normal speech** with synchronized HD lip video. Because whispers lack harmonic periodicity and often sit near `-28 dBFS`, energy VAD routinely drops them as noise floor; this corpus quantifies visual lip rescue directly. Tier: `Level 2`, `Track-T / AVSR`, `[Non-Commercial Red · CC BY-NC-SA 4.0]`. (The companion `25 fps` lip ROI and off-screen conflict specimen `SPEC-20` is dissected field by field in Chapter 30 alongside audiovisual hallucination checks.)

---

<a name="sec-29-5"></a>

## 29.5 Master Ledger of All 34 Core Corpora and 9 Industrial Annotation Formats

The table below summarizes all **34 core corpora** covered in this chapter under their canonical `schema/datasets_benchmarks_ssot.json` IDs (the first `34` of `60` book-wide core corpora; the remaining `26` and full `144`-corpus catalog index appear in [Chapter 30](30_corpora-understanding-annotations.md)):

| SSOT ID & Corpus | Track | Core Scale & Capture Specs | License Tier | Key Engineering Pitfall | Linked Specimen |
|---|---|---|---|---|---|
| `D01` YODAS v3 | T1 ASR | `>1.1M h` / 147 langs / 48 kHz | `[Commercial Green]` | `manual` != human proofread; never sum with v1/v2 | `SPEC-02` |
| `D04` VoxPopuli | T1 ASR | `400k h` unlabeled + `17.3k h` interp. | `[Commercial Green]` | Audio CC0 vs. official code/weights BY-NC split | `SPEC-01` |
| `D07` LibriHeavy | T1 ASR | `50k h` (`500/5k/50k` exclusive) | `[Commercial Green]` | Tiers never sum; preserves casing, punct., `pre_texts` | `SPEC-02` |
| `D08` LibriSpeech | T1 ASR | `960 h` (`100+360+500`) / 16 kHz | `[Commercial Green]` | Uppercase unpunctuated; clean studio speech only | `SPEC-01` |
| `D11` Common Voice | T1 Multi | `41,792 h` / `28,377 h` validated | `[Commercial Green]` | Never train `validated.tsv` (speaker split leakage) | `SPEC-01` |
| `D12` GigaSpeech v1 | T1 Multi-dom | `40k h` raw / `10k h` curated | `[Non-Commercial Red]` | Normalize `<COMMA>` style punctuation tags first | `SPEC-05` |
| `D14` WenetSpeech | T1 Mandarin | Strong (`~10k h`) / weak / unlabeled | `[Non-Commercial Red]` | TV BGM blocks raw Talker use; audio rights separate | `SPEC-05` |
| `D15` AISHELL-1 | T1 Mandarin | `178 h` / 400 spk / 16 kHz | `[Commercial Green]` | Quiet read speech saturates early; starter baseline only | `SPEC-01` |
| `D18` CoVoST 2 | T1 ST | 21→en + en→15 (36 directions) | `[Commercial Green]` | 3-order-of-magnitude skew requires temp resampling | `SPEC-08` |
| `D110` KeSpeech | T1 Dialect | `1,542 h` / 27,237 spk / 8 sub-dialects | `[Non-Commercial Red]` | Joint transcript + speaker ID + sub-dialect labels | `SPEC-01` |
| `D111` MagicData-RAMC | T1 Dialog | `180 h` / 351 sessions / 663 spk | `[Non-Commercial Red]` | Spontaneous phone chat with exact overlap spans | `SPEC-04` |
| `D112` ASCEND | T1 CS | `10.62 h` / ~12,300 utterances | `[Conditional Yellow]` | Top `Level 0` starter for `MER` and code-switching | `SPEC-08` |
| `D113` SEAME | T1 CS | Raw `~192 h` / active `~99–115 h` | `[Non-Commercial Red]` | Dual-denominator required; dense intra-sentence CS | `SPEC-08` |
| `D117` CALLHOME & Buckeye | T1 Spoken | CH `8 kHz`; BK `~38 h / ~21.8 h` | `[Non-Commercial Red]` | Phonetic labels expose severe spontaneous reduction | `SPEC-03` |
| `D136` WenetSpeech-Yue | T1 Yue | `21,800 h` / 10 domains | `[Non-Commercial Red]` | Unify 6-tone colloquial vs. literary Cantonese script | `SPEC-05` |
| `D137` WenetSpeech-Wu | T1 Wu | `~8,000 h` / 8 sub-dialects × 11 dom. | `[Commercial Green]` | Apache-2.0 commercial green; voiced stops & sandhi | `SPEC-02` |
| `D138` WenetSpeech-Chuan | T1 Chuan | `10,000 h` w/ emotion & scene | `[Non-Commercial Red]` | Train set BY-NC-SA; `WSC-Eval` is Apache-2.0 | `SPEC-05` |
| `D139` TAT / TAT-MOE | T1 Min Nan | `~146 h` verified Taiwanese Hokkien | `[Non-Commercial Red]` | Lock one Han-Roman / Pe̍h-ōe-jī orthography | `SPEC-17` |
| `D140` MyST | T1 Child | `~393–400 h` grades 3–5 science | `[Non-Commercial Red]` | High-$f_0$ short vocal tracts and child self-repairs | `SPEC-03` |
| `D141` ChildMandarin | T1 Child | `41.25 h` / 397 children aged 3–5 | `[Non-Commercial Red]` | 22 provinces; fills preschool Mandarin ASR gap | `SPEC-17` |
| `D142` SeniorTalk | T1 Elderly | `55.53 h` / 101 sessions / age 75–85 | `[Non-Commercial Red]` | Long pauses and tremor stress-test EOT cutoff | `SPEC-04` |
| `D17` AISHELL-4 | T2 Meeting | `120 h` / 211 meetings / 8-mic array | `[Conditional Yellow]` | `14%–19%` overlap; separate 1-ch vs. 8-ch tables | `SPEC-04` |
| `D92` VoxCeleb2 | T2 Speaker | `6,112` spk / `>1.1M` clips / `~2.4k h` | `[Conditional Yellow]` | Open speaker backbone; watch same-session bias | `SPEC-04` |
| `D94` AMI Meeting | T2 Meeting | `~100 h` / 4-spk IHM+SDM+MDM | `[Commercial Green]` | Report `collar=0.0 s` vs. `0.25 s` DER gap clearly | `SPEC-03/04` |
| `D98` NOTSOFAR-1 | T2 Meeting | `315` real meetings + `1,000 h` sim | `[Commercial Green]` | Bridges single-mic separation and `SOT <sc>` | `SPEC-18` |
| `D102` MUSAN | T2 Augment | `~109 h` (42 mus + 60 spch + 7 noise) | `[Commercial Green]` | `speech/` creates babble interference, not ASR training | `SPEC-02` |
| `D103` RIRS_NOISES | T2 Reverb | `~60k` sim + `325` measured RIRs | `[Commercial Green]` | Time-domain convolution for multi-`RT60` far-field | `SPEC-02` |
| `D104` AVA-Speech | T2 VAD | `45 h` movie 4-class dense VAD | `[Conditional Yellow]` | Separates speech+music to expose BGM false alarms | `SPEC-06` |
| `D105` AEC-Challenge | T2 Echo | `100+ h` quadruples + wild recordings | `[Conditional Yellow]` | Double-talk AEC vital for full-duplex hands-free | `SPEC-06` |
| `D108` LibriMix | T2 Sep | Libri2Mix `270 h` / 3Mix `186 h` | `[Commercial Green]` | Zero-LDC three-track open separation baseline | `SPEC-18` |
| `D123` LRS3-TED | T2 AVSR | `~438–475 h` / 25 fps lip-reading | `[Conditional Yellow]` | Separate `30 h` vs. `433 h` tuning; report low SNR | `SPEC-03` |
| `D128` MobvoiHotwords | T2 KWS | `~144+ h` 2 wake-words + `~220 h` neg | `[Commercial Green]` | `1/3/5 m` far-field; report `FRR vs. FA/h` DET | `SPEC-17` |
| `D135` AISHELL-5 | T2 Cabin | `>100 h` 4-mic roof + `~40 h` noise | `[Conditional Yellow]` | Real HEV cabin (`60+` driving regimes), `SLR159` | `SPEC-04` |
| `D143` AISHELL-6-Whisper | T2 Whisper | `59.3 h` (`29.8` whisper + `29.5` norm) | `[Non-Commercial Red]` | Parallel AV lip crops quantify zero-$f_0$ rescue | `SPEC-06` |

All **9 industrial annotation specimens** analyzed in this chapter are bundled on disk and inspectable interactively inside `Sim-21`: [`01_kaldi_utt2spk_text.txt`](../assets/annotations/specimens/01_kaldi_utt2spk_text.txt), [`02_lhotse_cutset.jsonl`](../assets/annotations/specimens/02_lhotse_cutset.jsonl), [`03_praat.TextGrid`](../assets/annotations/specimens/03_praat.TextGrid), [`04_nist_diarization.rttm`](../assets/annotations/specimens/04_nist_diarization.rttm), [`05_stm_ctm_eval.txt`](../assets/annotations/specimens/05_stm_ctm_eval.txt), [`06_ava_vad_audacity.txt`](../assets/annotations/specimens/06_ava_vad_audacity.txt), [`08_simul_st_subtitles.vtt`](../assets/annotations/specimens/08_simul_st_subtitles.vtt), [`17_hotword_bias_ctm_diff.txt`](../assets/annotations/specimens/17_hotword_bias_ctm_diff.txt), and [`18_sot_sc_vs_rttm.txt`](../assets/annotations/specimens/18_sot_sc_vs_rttm.txt).

---

## Core Chapter Exercises and System Design

> **Spoiler-Free Note**: Complete step-by-step solutions, reference scripts, and non-circular verification assertions live separately in *Vol.7 · Standalone Exercise Workbook* under `ex29` (`E29-01` through `E29-05` and `CAP-29`).

<div id="q-e29-01"></div>

1. **`E29-01` (Effective Yield and Zero-Overhead Mixing)**: A team scrapes `4,000 h` of nominal public video audio to build a commercial Track-S corpus. Sampling measures link survival `0.75`, alignment pass `0.60`, music/overlap cleanliness `0.40`, and cross-corpus deduplication retention `0.50`. Compute final effective hours and $\eta_{\mathrm{eff}}$ via Eq. `(29-1)`. Then explain why `SPEC-02`'s `MixedCut` outperforms pre-materializing WAV copies when running Track-T noise experiments across `3` `MUSAN` SNR levels.

<div id="q-e29-02"></div>

2. **`E29-02` (`RTTM` / `STM` / `CTM` Timestamp Debugging)**: Diagnose and fix three pipeline bugs: (1) a script passes `RTTM` column 5 (`2.380`) directly as the end timestamp to `sox trim 354.750 2.380` (contrast `sox trim` argument semantics against `ffmpeg -to`); (2) an evaluator passes `CTM` column 4 as end time into `MeetEval`; and (3) a `TextGrid` has interval 3 ending at `xmax = 0.480` while interval 4 begins at `xmin = 0.485`.

<div id="q-e29-03"></div>

3. **`E29-03` (Code-Switching `MER` and Hotword `FBR` Trade-Off)**: Given a `10`-unit Mandarin–English reference with `8` Chinese characters and `2` English words (`baseline`, `latency`), suppose a model replaces `baseline` with a 3-character phonetic transliteration while transcribing all other units accurately. Compute `MER` via Eq. `(29-2)`. Then use `SPEC-17` to explain why normalized `WER = 0.00%` hides comma-driven financial intent reversals and how capping `FBR` blocks normal-word hijacking.

<div id="q-e29-04"></div>

4. **`E29-04` (`AVA-Speech` Frame Indexing and `SOT <sc>` Trade-Offs)**: At a `20 ms` frame hop, apply Eq. `(29-5)` to convert the `SPEC-06` span `911.82–915.26 s` (relative to the `900.00 s` clip origin) into integer start and end frames. Then compare overlapping turns `SPK_A` (`354.750–357.130 s`) and `SPK_B` (`356.800–359.450 s`) in `SPEC-18`, explaining why `SOT <sc>` avoids word-level interleaving and when products must re-attach `RTTM`.

<div id="q-e29-05"></div>

5. **`E29-05` (Four-Layer Commercial Isolation and Split Leakage)**: A commercial speech vendor wants one product model covering English, Mandarin, Wu, and far-field meetings from candidates `LibriHeavy`, `AISHELL-1`, `WenetSpeech`, `WenetSpeech-Wu`, `WenetSpeech-Chuan`, official `VoxPopuli` weights, and `Common Voice` `validated.tsv`. Classify each asset as direct commercial intake, retrain-from-raw-audio only, or physically isolated non-commercial, and explain the leakage risk of `validated.tsv` plus its safe replacement.

<div id="cap-29"></div>

- **System-Design Capstone `CAP-29` (Commercial-Compliant Multi-Dialect Home and Automotive Cabin Audio Data Foundation)**: An automotive and smart-home vendor needs a zero-NC-contamination data foundation supporting Mandarin, Cantonese/Wu/Chuan dialects, child/elderly household members, and `4`-mic car cabins across both `16 kHz` Track-T understanding and `24 kHz` Track-S voice output. Design the full architecture: (1) partition this chapter's 34 corpora into commercial-green training pools, CC BY-SA conditional zones, and isolated academic evaluation suites with concrete substitutions; (2) specify a unified `Lhotse CutSet` + `MixedCut` schema supporting on-the-fly `MUSAN`/`RIRS_NOISES`, multi-mic `AISHELL-5` channel indexing, and `25 fps` lip-whisper sync checks; and (3) build automated QA gates for `SPEECH_WITH_MUSIC`, elderly pause EOT, and hotword `FBR` that eliminate normalized false-zero WER and cross-split speaker leakage.

---

## Further Reading and Primary References

1. **English and Multilingual Large-Scale ASR & Speech Translation**: Kang, W. et al. (2024), *LibriHeavy: A 50,000 Hours ASR Corpus with Punctuation Casing and Context* (`arXiv:2309.08105`); Chen, G. et al. (2021), *GigaSpeech: An Evolving, Multi-domain ASR Corpus* (`arXiv:2106.06909`); Wang, C. et al. (2020), *CoVoST 2 and Massively Multilingual Speech-to-Text Translation* (`arXiv:2007.10310`); *YODAS v3* (`arXiv:2609.29448`); OpenSLR `SLR12` (`LibriSpeech`), `SLR33` (`AISHELL-1`), Mozilla Common Voice Corpus 25.0, Meta `VoxPopuli`.
2. **Chinese Dialects, Code-Switching, Hotword Biasing, and Child/Elderly Speech**: Lovenia, H. et al. (2022), *ASCEND: A Spontaneous Chinese-English Dataset for Code-switching in Multi-turn Conversation* (`arXiv:2112.06223`); Yang, Z. et al. (2022), *Open Source MagicData-RAMC* (`arXiv:2203.16844`); *WenetSpeech-Yue* (`arXiv:2509.03959`); *WenetSpeech-Wu* (`arXiv:2601.11027`); *WenetSpeech-Chuan* (`arXiv:2509.18004`); *ChildMandarin* (`arXiv:2409.18584`); *SeniorTalk* (`arXiv:2503.16578`); *ContextASR-Bench* (`arXiv:2507.05727`).
3. **Acoustic Front-Ends, Multi-Mic Meetings, Speaker Recognition, and AVSR**: Snyder, D. et al. (2015), *MUSAN: A Music, Speech, and Noise Corpus* (`arXiv:1510.08484`); Chung, J. S. et al. (2018), *VoxCeleb2: Deep Speaker Recognition* (`arXiv:1806.05622`); Chaudhuri, S. et al. (2018), *AVA-Speech: A Densely Labeled Dataset of Speech Activity in Movies* (`arXiv:1808.00606`); Afouras, T. et al. (2018), *LRS3-TED: A Large-Scale Dataset for Visual Speech Recognition* (`arXiv:1809.00496`); Cosentino, J. et al. (2020), *LibriMix* (`arXiv:2005.11262`); Sridhar, K. et al. (2020), *ICASSP 2021 Acoustic Echo Cancellation Challenge* (`arXiv:2009.04972`); Vinnikov, A. et al. (2024), *NOTSOFAR-1 Challenge* (`arXiv:2401.08887`); *AISHELL-5* (`arXiv:2505.23036`); *AISHELL-6-Whisper* (`arXiv:2509.23833`); OpenSLR `SLR28` (`RIRS_NOISES`), `SLR87` (`MobvoiHotwords`), `SLR111` (`AISHELL-4`), AMI Meeting Corpus.
