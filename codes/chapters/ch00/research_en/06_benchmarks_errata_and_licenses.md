# Handbook 06: Authoritative Corpora, Benchmark Snapshots, 141-Repo Licenses & Errata Ledger (HB-06)

🌐 [简体中文](../research/06_benchmarks_errata_and_licenses.md) ｜ **English**

> **Handbook Scope**: Companion to Chapters 13 and 16, consolidating four high-density reference assets: a 58-corpus classified catalog, date-stamped quantitative leaderboards and commercial pricing locked to [`reports/snapshots/2026-12.json`](../../../../reports/snapshots/2026-12.json), a **141-repository four-layer license audit** tied to [`SOURCES.lock.json`](../SOURCES.lock.json), and the book-wide citation and technical-specification errata ledger.
> **Evidence Badges**: Tagged per [`README.md`](README.md) with **`[A-Source Verified]`** and **`[B-Official Docs & Paper]`**; every figure traces back to primary paper tables, official model cards, or date-stamped snapshots, leaving unmeasured cross-paper cells as `—` without interpolation.

---

## 1. Classified Catalog of Authoritative Speech, Audio & Omni Corpora (`[B-Official Docs & Paper]`)

To streamline dataset selection and legal auditing, this section groups **58 authoritative training and evaluation corpora** across seven domains, explicitly documenting each corpus's **license and commercial boundary**.

### 1.1 ASR & Large-Scale Speech Pre-Training Corpora (15 Items)

| Dataset | Scale & Languages | Acoustic Domain & Annotations | License & Commercial Boundary | Primary Source |
| :--- | :--- | :--- | :--- | :--- |
| **LibriSpeech** | ~1,000 h; English | 16 kHz audiobook read speech (`clean`/`other`) | CC-BY-4.0 (commercial OK) | Panayotov et al., ICASSP 2015 |
| **Libri-Light** | ~60,000 h; English | Unlabeled audiobooks for SSL & semi-supervised training | CC-BY-4.0 | `arXiv:1912.07875` |
| **LibriHeavy** | ~50,000 h; English | Audiobooks retaining casing, punctuation, and prior context | CC-BY-4.0 (commercial OK) | `arXiv:2309.08105` |
| **GigaSpeech** | 10,000 h labeled; English | Multi-domain podcasts, audiobooks, videos (`XS`–`XL`) | Research scripts; verify source audio terms separately | `arXiv:2106.06909` |
| **GigaSpeech 2** | ~30,000 h; Thai/Indonesian/Vietnamese | Low-resource automated scraping and pseudo-label refinement | Open research terms | `arXiv:2406.11546` |
| **WenetSpeech** | 10,000+ h strong labels; Mandarin | 10 web video & podcast domains (includes meeting split) | **CC-BY-NC-4.0 (non-commercial)** | `arXiv:2110.03370` |
| **MLS** | ~50,500 h; 8 European languages | 44.5k h EN + 6k h DE/NL/FR/ES/IT/PT/PL | CC-BY-4.0 | `arXiv:2012.03411` |
| **Common Voice** | Tens of thousands h; 100+ languages | Crowdsourced read speech with demographic tags | **CC0 1.0 (public domain)** | `arXiv:1912.06670` |
| **VoxPopuli** | ~400k h raw / 1.8k h labeled; 15–23 langs | European Parliament speeches and simultaneous interpreting | CC0 / CC-BY-4.0 | `arXiv:2101.00390` |
| **The People's Speech** | ~30,000+ h; mostly English | Public-domain hearings and podcasts; commercially clean | CC-BY / CC0 variants | `arXiv:2111.09348` |
| **YODAS v1 / v3** | v3 reaches **1.1M+ h**; **147 languages** | CC-licensed web video audio; v3 adds high-bandwidth stereo | CC-BY / research terms | v1 `arXiv:2406.00899`; v3 `arXiv:2609.29448` |
| **FLEURS** | ~2,000+ h; **102 languages** | Parallel read speech (ASR / translation / language ID) | CC-BY-4.0 | `arXiv:2205.12446` |
| **CoVoST 2** | ~2,800 h; 21->EN / EN->15 | Speech translation built on Common Voice | CC-BY-4.0 | `arXiv:2010.05171` |
| **AISHELL-1 / 2 / 4** | 178 h / 1,000 h / 120 h; Mandarin | 1 indoor clean, 2 multi-device industrial, 4 8-mic meeting array | 1 Apache-2.0; 2/4 non-commercial academic | `1709.05522` / `1808.10583` / `2104.03603` |
| **AMI / AliMeeting / CHiME-7/8** | 100 h / 120 h / multi-corpus; EN/ZH | Far-field multi-mic meetings with heavy overlap & diarization | Academic / challenge terms (AMI CC-BY) | MLMI 2005; `2110.07393`; `2306.13734` / `2407.16447` |

### 1.2 TTS, Zero-Shot Cloning & Paralinguistic Emotion Corpora (9 Items)

| Dataset | Scale & Languages | Acoustic Domain & Annotations | License & Commercial Boundary | Primary Source |
| :--- | :--- | :--- | :--- | :--- |
| **Emilia / Emilia-Large / Emilia2** | Initial 101k+ h; 6 languages | In-the-wild speech cleaned via `Emilia-Pipe` for zero-shot TTS | **CC-BY-NC-4.0 (frequent NC contagion source)** | `2407.05361` / `2501.15907` / `2611.13614` |
| **WenetSpeech4TTS** | 12,800 h; Mandarin | Quality-tiered Mandarin TTS corpus | **CC-BY-NC-4.0** | `arXiv:2406.05763` |
| **AISHELL-3** | ~85 h (88,035 clips); Mandarin | 44.1 kHz multi-speaker synthesis across 218 speakers | Apache-2.0 / CC-BY-4.0 | `arXiv:2010.11567` |
| **Expresso** | ~40 h; English (4 actors) | 48 kHz studio speech in 26 styles (whisper, laugh, etc.) | **CC-BY-NC-4.0** | `arXiv:2308.05725` |
| **ESD** | >29 h (35,000 clips); EN/ZH | 5 parallel emotions tailored to expressive voice cloning | Academic & teaching request | Zhou et al., ICASSP 2021 |
| **IEMOCAP** | ~12 h (10,039 / 5,531 4-class); EN | Dyadic acted AV + mocap emotion and continuous valence | **Gated academic only (USC SAIL)** | Busso et al., *LRE* 2008 |
| **MSP-Podcast** | v2.0 ~409 h (6,000+ speakers); EN | Natural podcast categorical emotion and arousal/valence | **Gated academic only (DTA)** | Busso et al., *IEEE TAC* |
| **MELD / RAVDESS** | 13k clips / 7,356 files; English | Multi-party sitcom multimodal SER / 24-actor 8 emotions | MELD **GPL-3.0**; RAVDESS commercial requires license | `arXiv:1810.02508`; *PLoS ONE* 2018 |
| **EmoBox / VocalSound / NonSpeech7k** | 32 SER sets / 21k sounds / 7,014 clips | 14-language unified SER benchmark & non-verbal vocalizations | EmoBox **MIT**; VocalSound/NonSpeech7k open research | `2406.07162` / `2205.03433` / `2509.14946` |

### 1.3 Spoken Dialogue, Voice Assistants & Full-Duplex Corpora (9 Items)

| Dataset | Scale & Languages | Modality & Interaction Traits | License & Commercial Boundary | Primary Source |
| :--- | :--- | :--- | :--- | :--- |
| **Fisher English** | ~1,960 h (dual-channel 8 kHz); EN | Real dual-track phone conversations; core Moshi duplex training set | **Paid LDC membership license** | LREC 2004 (LDC2004S13) |
| **Switchboard-1** | ~260 h (~2,400 calls); English | Dual-channel spontaneous phone calls with disfluency tags | **Paid LDC membership license** | ICASSP 1992 (LDC97S62) |
| **CANDOR Corpus** | >850 h (1,656 video calls); EN | Unscripted dyadic AV conversations with survey metadata | **Research application (BetterUp)** | *Science Advances* 2023 |
| **Seamless Interaction** | **>4,000 h** (4,000+ speakers); EN | Face-to-face HD audio-video plus facial/body behavioral tags | Meta research license | `arXiv:2506.22554` |
| **DuplexChat** | **415,357 h** (282k EN + 132k JA) | Large-scale dual-track full-duplex podcasts via separation & repair | Open pipeline and dataset release | `arXiv:2607.04941` |
| **SpokenWOZ / DailyTalk** | 249 h (5,700 dialogs) / 20 h; EN | Spoken task-oriented slot filling / studio dialogue TTS | SpokenWOZ **CC-BY-NC-4.0**; DailyTalk **CC-BY-SA-4.0** | `2305.13040` / `2207.01063` |
| **VoiceAssistant-400K / InstructS2S-200K** | 400k / 200k instruction pairs; EN | S2S assistant fine-tuning sets rewritten for spoken style & TTS | Open research (HF) | `2408.16725` / `2409.06666` |
| **StyleTalk / PodcastFillers** | Style-paired dialogs / ~145 h; EN | Same-text multi-style replies / 85k filler & breath events | Open research / CC | `2402.12786` / `2203.15135` |
| **Magic Data Full-Duplex / HumDial-FDBench** | ~15 h dual-track / challenge sets; ZH/EN | Natural overlap, laughter, backchannels, and live interruptions | Open research / challenge release | `2509.04093` / `2604.21406` |

### 1.4 General Audio Events, Captioning, QA & Acoustic Reasoning Corpora (8 Items)

| Dataset | Scale | Annotation Type & Use Case | License & Source Risks | Primary Source |
| :--- | :--- | :--- | :--- | :--- |
| **AudioSet** | ~2.08M 10 s clips | 632-class weak ontology labels (speech/music/SFX) | Metadata CC-BY-4.0; YouTube link rot | Gemmeke et al., ICASSP 2017 |
| **FSD50K** | >50,000 Freesound clips | 200-class human-verified strong event labels | Mixed per-clip CC0 / CC-BY / CC-BY-NC | `arXiv:2010.00475` |
| **AudioCaps / Clotho v2.1** | ~50k captions / 6,972 clips (5,929 public) | Human audio captioning & text-to-SFX evaluation | Open research / Zenodo non-commercial | NAACL 2019; `arXiv:1910.09387` |
| **WavCaps** | ~400,000 audio-text pairs | LLM-rewritten captions over Freesound/BBC SFX/AudioSet | Mixed sources (**includes NC BBC SFX**) | `arXiv:2303.17395` |
| **Auto-ACD / AudioSetCaps** | >1.9M / 1.9M+ audio-text pairs | AV-fused, CLAP-filtered large-scale audio captions | Open research metadata | `2309.11500` / `2411.18953` |
| **OpenAQA-5M / DeSTA-AQA5M** | 5M QA pairs / 5M self-generated (7k h) | Open-ended audio SFT & anti-forgetting self-generated alignment | Open research | `2305.10790` / `2507.02768` |
| **CoTA (Audio-Reasoner)** | **1.2M** structured CoT samples | Plan -> perceive -> reason -> summarize multi-step audio CoT | Open research | `arXiv:2503.02318` |
| **TACOS / CompA** | ~12k clips / compositional pairs | Timestamp-aligned fine captions / event order & attribute binding | Open research | `2505.07609` / `2310.08753` |

### 1.5 Music & Joint Audio-Video (Omni) Corpora (7 Items)

| Dataset | Scale | Core Use & Modality Coupling | License & Commercial Boundary | Primary Source |
| :--- | :--- | :--- | :--- | :--- |
| **MusicCaps / LP-MusicCaps** | 5.5k expert / 2.2M pseudo captions | Text-to-music eval & large-scale music caption alignment | CC-BY-SA-4.0 / CC-BY-4.0 (verify YouTube sources) | `2301.11325` / `2307.16372` |
| **MusicBench** | >52,000 music clips | Theory-controllable descriptions (chords, meter, key, tempo) | Open research (HF) | `arXiv:2311.08355` |
| **MTG-Jamendo / FMA** | >55k tracks / 106k tracks | Genre, instrument, mood auto-tagging & MIR analysis | Per-track Creative Commons (contains NC subsets) | `1906.06735` / `1612.01840` |
| **SongDescriber (SDD)** | 706 tracks / ~1.1k human captions | Rights-clean music captioning and retrieval benchmark | CC-BY-SA-4.0 + CC audio | `arXiv:2311.10057` |
| **VGGSound** | ~200,000 10 s videos | >300 visually visible sound-source AV classes | CC-BY-4.0 metadata; YouTube source | `arXiv:2004.14368` |
| **MUSIC-AVQA / VALOR** | 45.8k QA / 32k+1M videos | Spatiotemporal instrument QA & tri-modal AV-text pre-training | MUSIC-AVQA **CC-BY-NC-4.0**; VALOR MIT scripts | `2203.14072` / `2304.08345` |
| **Ego4D** | **3,670 h** egocentric AV | Wearable first-person diarization, active speaker, and memory | **Gated non-commercial agreement required** | `arXiv:2110.07058` |

### 1.6 Spatial Audio, Speech Enhancement & Embodied/Industrial Corpora (5 Items)

| Dataset / Challenge Corpus | Scale & Format | Core Purpose | License & Boundary | Primary Source |
| :--- | :--- | :--- | :--- | :--- |
| **URGENT 2024–2026 Challenge** | Multi-rate multi-degradation SE benchmark | Denoising, dereverberation, BWE, declipping, and packet-loss concealment | Open challenge academic terms | `2506.01611` / `2505.23212` / `2601.13531` |
| **OmniTalk (SING)** | Synthetic & real wearable directional speech | Single-mic physical microstructure localization & directional ASR | Open research | `arXiv:2504.08907` |
| **LIBERO-Audio** | 8 contact-acoustic robot manipulation tasks | Waveform-level causal auditory history bound to arm trajectories | Open research | `arXiv:2610.16313` |
| **DCASE 2025 / 2026 Task 2** | Multi-machine industrial acoustic scenes | Few-shot / noise-aware unsupervised anomalous sound detection (ASD) | CC-BY / challenge terms | `2506.10097` / `2606.01578` |
| **Audio-Alpaca** | ~15,000 preference triples | Text-to-audio and speech generation DPO preference alignment | Open research (HF) | `arXiv:2404.09956` |

### 1.7 Safety/Spoofing, Multilingual Tonal, Clinical & Bioacoustic Corpora (5 Items)

| Dataset / Benchmark Corpus | Scale & Task | Primary Evaluation Dimensions | License & Boundary | Primary Source |
| :--- | :--- | :--- | :--- | :--- |
| **ASVspoof 5 / CodecFake+** | Crowdsourced deepfakes / 31 neural codec fakes | Utterance anti-spoofing, a-DCF, and cross-codec generalization | **ASVspoof 5 non-commercial research terms** | Official `asvspoof5` release |
| **AudioSafetyBench / SACRED-Bench / JALMBench** | Multi-category jailbreak & safety suites | Acoustic jailbreaks, adversarial perturbations, and safe refusal | Open research | `2604.08867` / `2511.10222` / `2505.17568` |
| **SwitchLingua / CS-Dialogue / AfriSpeech** | Large multilingual CS / 104 h ZH-EN / African clinical EN | Code-switching, low-resource accents, and regional ASR robustness | Open research | `2506.00087` / `2502.18913` / `2502.03945` / `2511.14255` |
| **Speech Accessibility Project / Bridge2AI-Voice v2.0** | Dysarthric speech / NIH neurological & respiratory voice | Accessible ASR, Parkinson's/depression & respiratory screening | Strict IRB approval and data-use agreement | `2507.22047`; MARVEL eval in `2508.20717` |
| **Perch 2.0 / NatureLM-audio Bioacoustics** | Cross-species avian, terrestrial, and marine libraries | Zero-shot bioacoustic classification, retrieval, and QA | Open scientific & conservation research | `2508.04665` / `2512.03219` / `2411.07186` |

---

## 2. `2026-12` SOTA Leaderboards & Commercial Pricing Snapshot (`[B-Official Docs & Paper]`)

Commercial model revisions, API pricing, and leaderboard standings drift rapidly. To keep durable principles separate from volatile numbers, all time-sensitive figures are pinned in [`reports/snapshots/2026-12.json`](../../../../reports/snapshots/2026-12.json) (reference date **`2026-12-07`**) under Chapter 13's eight-element disclosure rules and four audio evaluation red lines.

### 2.1 Commercial API Lifecycle Notices as of `2026-12-07`

- **Hume AI (EVI & Octave TTS APIs)**: **Permanently shut down on `2026-11-13`**; retained only for historical reference in expressive voice interfaces and excluded from new production architectures.
- **OpenAI `gpt-live-1.1`**: Launched **`2026-11-19`** with per-minute full-duplex session billing (**`$0.05/min`** active, **`$0.02/min`** standby), running alongside token-billed `gpt-realtime-2.1` (audio input `$32/1M`, cached audio input `$0.40/1M`, audio output `$64/1M`).
- **Google DeepMind `gemini-4-live`**: Released **`2026-12-02`** with measured **`0.39 s`** first-audio latency, native Proactive Video, unified `thinking_level`, official **`79.6%`** on Tau Voice v2, and an effective call cost near **`$0.023/min`**.
- **Meta Llama 4 Scout / Maverick**: As of the verification date, open checkpoints ship without a native audio input encoder; voice apps require an external audio tower or cascaded ASR.

### 2.2 Six Core Like-for-Like SOTA Matrices (`reports/snapshots/2026-12.json`)

#### Matrix A: Open ASR Leaderboard (HF 8-Dataset English Mean + Unified EN/ZH Frame)

| Model | Params | Architecture | Open ASR Avg WER (%) $\downarrow$ | RTFx $\uparrow$ | Qwen3-ASR Unified LS-other / AISHELL-2 / SpeechIO |
| :--- | :---: | :--- | :---: | :---: | :---: |
| **Qwen3-ASR-1.7B** | 1.7B | AuT / Qwen3 LLM | **5.59** | — (0.6B C=128 hits 2,000x) | **3.38%** / **2.71%** / **2.88%** |
| **NVIDIA Canary-Qwen-2.5B** | 2.5B | FastConformer / Qwen | 5.63 | 418.28 | — |
| **IBM Granite-Speech-3.3-8B** | 8B | Conformer / Granite | 5.85 | 31.0 | — |
| **NVIDIA Parakeet-TDT-0.6B v2** | 0.6B | FastConformer / TDT | 6.05 | **3,386.02** | — (CC-BY-4.0 weights; English speed Pareto leader) |
| **Microsoft Phi-4-Multimodal** | 5.6B | Conformer / MoLoRA | 6.14 | — | — (MIT) |
| **OpenAI Whisper-large-v3** | 1.55B | Transformer Enc-Dec | 7.44 | 145.51 | 3.97% / 5.06% / 7.56% |
| **OpenAI Whisper-large-v3-turbo** | 809M | 32-Enc / 4-Dec | 7.83 | 200.0 | — |

Mandarin 4-dataset unified average CER (AISHELL-1/2 plus two WenetSpeech splits, source `arXiv:2501.14350`): **`FireRedASR2-LLM` 2.89%**, `FireRedASR-LLM (8.3B)` **3.05%**, `FireRedASR-AED (1.1B)` **3.18%**, `Seed-ASR` **3.33%**, `SenseVoice-L` **4.47%**, `Paraformer-Large` **4.56%**, and `Whisper-large-v3` **9.86%**.

#### Matrix B: Zero-Shot TTS (`Seed-TTS-Eval`) & Neural Codec Reconstruction (`LibriSpeech test-clean`)

| Zero-Shot TTS Model | Open | Params | `test-en` WER (%) $\downarrow$ | `test-en` SIM-o $\uparrow$ | `test-zh` CER (%) $\downarrow$ | `test-zh` SIM-o $\uparrow$ | `test-hard` CER (%) $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Human (Ground Truth)** | — | — | 2.14 | 0.734 | 1.26 | 0.755 | — |
| **Qwen3-TTS-12Hz-1.7B-Base** | Yes | 1.7B | **1.24** | — (10-lang Tab. 6) | 0.77 | — | — |
| **CosyVoice 3 (RL / Tab. 5)** | Yes | 0.5B–1.5B | 1.45 | 0.720 | **0.71** | 0.781 | **5.83** |
| **VoxCPM2 (48 kHz Tokenizer-Free)** | Yes | 2.0B | 1.84 | **0.753** | 0.97 | **0.795** | 8.13 |
| **F5-TTS** (NC weights) | Yes | 0.3B | 1.83 | 0.647 | 1.56 | 0.741 | 8.67 |
| **IndexTTS 2** | Yes | 1.5B | 2.23 | 0.706 | 1.03 | 0.765 | 7.12 |
| **VibeVoice-1.5B** (90 min) | Yes | 1.5B | 3.04 | 0.689 | 1.16 | 0.744 | — |

| Neural Codec (`LibriSpeech test-clean`) | Causal | Frame Rate / Bitrate | PESQ-WB $\uparrow$ | STOI $\uparrow$ | UTMOS $\uparrow$ | SIM $\uparrow$ | dWER / Recon WER (%) $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen-TTS-Tokenizer-12Hz (16-cb)** | Yes | 12.5 Hz / 2.20 kbps | **3.21** | **0.96** | **4.16** | **0.95** | — |
| **Mimi (16-cb / 8-cb / 6-cb)** | Yes | 12.5 Hz / 2.20 / 1.10 / 0.83 kbps | 2.88 / 2.26 / 1.99 | 0.94 / 0.90 / 0.89 | 3.87 / 3.50 / 3.43 | 0.87 / 0.70 / — | — / 6.91 / — |
| **X-Codec 2.0 (FSQ 65536)** | No | 50.0 Hz / 0.80 kbps | 2.44 | 0.92 | 4.13 | 0.82 | 2.47 (HuBERT-L) |
| **FocalCodec-S@50-65k** (80 ms) | Yes | 50.0 Hz / 0.80 kbps | — (omitted by authors) | — | 3.85 | 0.970 | 3.68 (Whisper-s) |
| **ZipCodec** (160 ms) | Yes | **6.25 Hz** / 0.80 kbps | — (omitted by authors) | — | **3.89** | — | **2.83** (Whisper-s) |

#### Matrix C: Audio Reasoning, Full-Duplex Voice Agents & Omni Benchmarks

| Model | Open | MMAU (%) | MMAR (%) | VoiceBench | Big-Bench Audio (S2T) | WorldSense (%) | Daily-Omni (%) | Video-MME (%) (Explicit Mode) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen3.5-Omni-Plus** | No | **82.2** | 80.0 | **93.1** | — | 62.8 | 84.68 | 83.7 (w/ audio) |
| **Gemini 3.1 Pro (Preview)** | No | 81.1 | **83.7** | 88.9 | — | **65.5** | 82.79 | — (Gemini 3 Pro: **88.6** w/o sub) |
| **Step-Audio-R1** | Yes | 77.7 | — | — | **98.7** | — | — | — |
| **Qwen3-Omni-30B-A3B-Thinking** | Yes | 77.6 (v05.15.25) | 66.4 | 89.5 | — | 54.1 | 73.60 | — (Instruct: 70.5 w/o sub) |
| **MiniCPM-o 4.5 (9B)** | Yes | — | — | — | — | 55.7 | **80.2** | 83.22 (Short w/ audio) |
| **LongCat-Flash-Omni (560B/27B)** | Yes | — | — | — | — | 60.89 | — | 78.2 (w/ audio; OmniBench **61.38**) |
| **Audio Flamingo 3 (7B +Think)** | Yes | 74.26 | 60.1 | — | — | — | — | — (MMAU-Pro 51.7) |
| **MiMo-Audio-7B-Instruct** | Yes | 81.68 (v05.15.25) | — | — | 72.9 | — | — | — (orig. split 59.2; split drift!) |
| **Qwen2.5-Omni-7B** | Yes | 65.60 (v05.15.25: 71.0+) | 56.7 | 74.12 | 54.2 | 45.4 | 62.07 | 64.3 (w/o sub) / 72.4 (w/ sub) |

Key Full-Duplex & Voice Agent anchors:

- **Full-Duplex-Bench v1**: `NVIDIA PersonaPlex` achieves **0.070 s** smooth turn-taking latency (Smooth TOR `0.992`, Barge-in TOR `1.000`). `NVIDIA NemotronLabs VoiceChat (11B)` trims pause false takeover to **0.153** (synthetic) / **0.255** (CANDOR), reaching **93.0%** backchannel recovery in v1.5.
- **Full-Duplex-Bench v3** (real disfluent speech + multi-step tools): `GPT-Realtime` scores **0.600** Pass@1 and **0.876** tool selection; `Gemini Live 3.1` hits **0.540** Pass@1 with **4.25 s** task latency; cascaded baseline (Whisper+GPT-4o+TTS) drops to **0.450** Pass@1, **10.12 s** latency, and **33.0%** interruption rate.
- **VoiceAgentBench** (`2510.07978`): Reveals that **`Qwen2.5-Omni 7B`** reaches **99.75%** tool selection accuracy yet collapses to **0.51%** on structured JSON parameter filling, compared against **82.52%** for cascaded `Whisper-v3 + Qwen3-8B` and **79.81%** for `Kimi-Audio 7B`.
- **$\tau^3$-Voice (late 2026)**: Specialized voice agents lead (`Ava Zero` **91.0%**, `phonic-1.1` **89.9%**, `gpt-live-1` **81.7%**, `gemini-4-live` official Tau Voice v2 **79.6%**, `Qwen3.5-Omni-Plus-Realtime` **53.7%**), far ahead of early cascaded baselines (**31.2%**).
- **Three canonical long-audio benchmarks**: Standardized on **`BLAB`** (`arXiv:2505.03054`), **`AudioMarathon`** (`arXiv:2510.07293`), and **`VoiceGiraffe`** (`arXiv:2605.27976`).

### 2.3 Commercial Voice API vs. Self-Hosted GPU Unit Economics (`2026-12`)

All rows normalize to one **5.0-minute, 10-turn workload**: 40% user speech, 40% agent speech, 20% silence, 20% barge-in TTS waste, 2,040 synthesized characters total, and a 1,000-token system prompt:

| Architecture & Representative Stack | Transport | All-In Cost (USD/min) | Dominant Cost Driver & Engineering Warning |
| :--- | :--- | :---: | :--- |
| **Budget WebRTC cascade** (AssemblyAI + GPT-4o-mini + Aura-2) | WebRTC | **`$0.016–$0.020`** | TTS drives ~65% of cost; text LLM often < 5% |
| **Standard PSTN cascade** (Deepgram Flux + GPT-5-mini + Cartesia/ElevenLabs Flash + SIP) | PSTN/SIP | **`$0.035–$0.046`** | TTS (~40%) + telephony trunk (~25%); heavy barge-in adds 15%–35% TTS waste |
| **Google `gemini-4-live`** (2026-12-02) | WebRTC/WS | **`~$0.023`** | 0.39 s TTFA; Live API **lacks context caching**, so long calls need `contextWindowCompression` |
| **Google `gemini-3.8-live` / AWS Nova 2 Sonic** | WebRTC/SIP | **`$0.025–$0.042`** | Both converge near `$3 in / $12 out` per 1M audio tokens (25 tok/s) |
| **OpenAI `gpt-live-1.1`** (2026-11-19) | WebRTC/SIP | **`$0.050` active / `$0.020` standby** | Flat per-minute billing removes quadratic multi-turn compounding |
| **OpenAI `gpt-realtime-2.1` (prefix cache hit)** | WebRTC | **`$0.043–$0.110`** | Cached audio input receives a 98.75% discount (`$0.40/1M`) |
| **OpenAI `gpt-realtime-2.1` (cache-busting anti-pattern)** | WebRTC | **`$0.152–$0.470+`** | **Mutating `instructions` mid-call triggers $O(K^2)$ full-price re-billing, spiking cost 3.5x–8x** |
| **Self-hosted PersonaPlex-7B FP16** (1xH100, 35% diurnal utilization) | WebRTC | **`$0.033–$0.042`** | HBM bandwidth caps concurrency at 4–5 calls/GPU; unquantized offers no savings |
| **Self-hosted `vLLM-Omni` FP8 disaggregated** (1xH100, 35% util., excl. staff) | WebRTC | **`$0.0033–$0.0048`** | Sustains 35–50 streams/GPU; adding `$15,000/mo` MLOps labor sets breakeven at **278k min/mo** (vs. `$0.06` API), **517k min/mo** (vs. `$0.035`), or **1.071M min/mo** (vs. `$0.020`) |

---

## 3. 141-Repository Four-Layer Open-Source License Audit (`[A-Source Verified]` / `[B-Official Docs & Paper]`)

Relying solely on a GitHub root `LICENSE` badge exposes commercial deployments to severe legal hazards. [`codes/chapters/ch00/SOURCES.lock.json`](../SOURCES.lock.json) locks **141 authoritative open-source repositories** (`verified_date: 2026-12-07`), auditing every entry across **four orthogonal boundaries**: **(1) code license x (2) weight license x (3) upstream training-data inheritance x (4) embedded third-party dependencies**.

### 3.1 Summary of 8 Categories in `SOURCES.lock.json` (141 Repositories Total)

| Category | Domain | Locked Repos | Representative High-Risk License Patterns |
| :-: | :--- | :-: | :--- |
| **Cat 1** | Audio Encoders, Neural Codecs & Tokenizers | **15** | Mimi (MIT/Apache code + CC-BY-4.0 weights), EnCodec/X-Codec2 (MIT code + CC-BY-NC weights), NeuCodec (all-Apache-2.0 clean) |
| **Cat 2** | Open Omni-Modal & End-to-End S2S Models | **25** | Qwen2.5-Omni size split, Gemma generational switch, Voxtral modality split, Audio Flamingo/Freeze-Omni research-only NC |
| **Cat 3** | ASR, TTS, Music, SFX & AV Generation Models | **29** | Emilia NC contagion, NeMo task split, LTX-2/Fish/IndexTTS revenue & non-compete caps, SAM Audio gated terms |
| **Cat 4** | Training, Fine-Tuning & RL Frameworks | **16** | `ms-swift`/`verl-omni`/`Lhotse` all Apache-2.0; `Unsloth` core vs. AGPL-3.0 Studio UI split |
| **Cat 5** | Serving & On-Device Inference Runtimes | **15** | Runtimes mostly Apache-2.0/MIT/BSD-3, but check loaded weights (e.g., `sherpa-onnx` ONNX exports & TRT container EULAs) |
| **Cat 6** | Voice Agents, Full-Duplex, VAD & Turn Detection | **13** | `livekit/turn-detector` framework lock-in, `TEN` non-OSI non-compete clauses, `pyannote` HF gated token |
| **Cat 7** | Evaluation Frameworks, Benchmarks & Metrics | **17** | 15 core benchmarks + `MMAR` + `EmoBox`; `Full-Duplex-Bench` CC-BY-NC; `dynamic-superb` mixed multi-source terms |
| **Cat 8** | Safety, Watermarking, Forensics & Avatars | **11** | `AudioSeal` unified to MIT; `LivePortrait`/`Ditto` bundle non-commercial InsightFace detectors; `asvspoof5` lacks root LICENSE |

### 3.2 Fourteen High-Risk Open-Source License Gotchas (`L01`–`L14`)

This table mirrors `four_layer_license_gotchas` in `reports/snapshots/2026-12.json` as a mandatory pre-launch legal checklist:

| ID | Project / Repository | Code License | Hidden Weight / Data / Dependency Trap | Commercial Compliance Guidance |
| :-: | :--- | :--- | :--- | :--- |
| **L01** | `QwenLM/Qwen2.5-Omni` | Apache-2.0 | **Same-repo size split**: `7B` is Apache-2.0, but **`3B` uses Qwen Research License (NC)** | Use `7B` or fully Apache-2.0 `Qwen3-Omni-30B-A3B` in production |
| **L02** | `google-deepmind/gemma` | Apache-2.0 | **Generational license shift**: `Gemma 3n` carries custom Gemma Terms (AUP); **`Gemma 4` weights moved to Apache-2.0** | Upgrade edge products to Gemma 4 to avoid custom AUP review overhead |
| **L03** | `mistralai/mistral-inference` (Voxtral) | Apache-2.0 | **Same-family modality split**: Voxtral Speech/Realtime are Apache-2.0, while **`Voxtral-4B-TTS` is CC-BY-NC-4.0** | Commercial ASR/understanding OK; use Qwen3-TTS/CosyVoice 3 or license TTS separately |
| **L04** | `NVIDIA/NeMo` | Apache-2.0 | **Same-repo task split**: `Parakeet-TDT v2/v3` & `Canary v2` are CC-BY-4.0, while **`Sortformer` & `Canary v1` are CC-BY-NC-4.0** | Commercial ASR is clean; obtain enterprise rights or alternatives for diarization |
| **L05** | `F5-TTS` / `Spark-TTS` / `X-Codec 2.0` | MIT / Apache-2.0 | **Training-corpus NC inheritance**: pre-trained weights inherit `Emilia` **CC-BY-NC-4.0 / NC-SA** | Do not ship pre-trained weights commercially; retrain on clean audio or pick `CosyVoice 3`/`Qwen3-TTS`/`VoxCPM2`/`NeuCodec` |
| **L06** | `EnCodec` / `AudioCraft` / `MMAudio` / `Seamless` | MIT | **Classic code/weight split**: MIT code, **CC-BY-NC-4.0** weights (SeamlessExpressive also gated NC) | Academic baselines only; contrast with **`AudioSeal`, relicensed fully to MIT** |
| **L07** | `livekit/turn-detector` | Apache-2.0 | **Framework-locked weight license**: LiveKit Model License forbids running weights outside LiveKit Agents | In Pipecat or custom WebRTC, substitute pure **BSD-2-Clause** **`pipecat-ai/smart-turn` (v3)** |
| **L08** | `TEN-framework` / `TEN-VAD` | Apache-2.0 + clauses | **Non-OSI restrictions**: bans end-user device deployment and Agora-competitive usage | Require legal sign-off; prefer pure **MIT** **`snakers4/silero-vad`** for general VAD |
| **L09** | `unslothai/unsloth` | Apache-2.0 / AGPL-3.0 | **Core vs. UI split**: core `unsloth/*` is Apache-2.0, while **Studio UI/CLI are AGPL-3.0** | Depend only on the core Python library in proprietary SaaS; isolate Studio UI |
| **L10** | `LTX-2` / `Fish Speech` / `IndexTTS` | Apache-2.0 / Custom | **Revenue & non-compete caps**: `LTX-2` free `<$10M ARR`; `Fish S2-Pro` `<$500k`; `IndexTTS` carries Bilibili scale & anti-competitor clauses | Verify startup revenue thresholds; enterprises must secure commercial licenses |
| **L11** | `LivePortrait` / `Ditto` | MIT / Apache-2.0 | **Embedded non-commercial dependency**: bundled **InsightFace** face/landmark weights are non-commercial only | Swap in commercially clean detectors (e.g., Apache-2.0/MIT MediaPipe) before shipping |
| **L12** | `Audio Flamingo` / `Freeze-Omni` / `LLaMA-Omni` / `SongGeneration` | MIT / Apache-2.0 / Custom | **Research-only NC weights**: NVIDIA OneWay NC, VITA Research-Only, ICTNLP, and Tencent academic clauses | Limit to benchmarks and baselines; for commercial duplex models consider **`PersonaPlex`** (NVIDIA Open Model License) |
| **L13** | `pyannote-audio` / `sam-audio` | MIT / SAM License | **HF gating & custom terms**: `pyannote` needs accepted terms + `HF_TOKEN`; `sam-audio` binds Meta's custom SAM License | Manage gated tokens in CI/CD and clear SAM AUP & trade compliance with legal |
| **L14** | `asvspoof5` / `dynamic-superb` | **No root LICENSE** | Missing root license defaults to all rights reserved; underlying datasets mix CC0, GPL, and NC terms | Keep strictly inside internal academic evaluation; never bundle into commercial releases |

### 3.3 Fifteen Verified Canonical Upstream Repository Migrations

Use the verified canonical URLs on the right in all writing and automation scripts to avoid stale organization names, 404 errors, or unofficial forks:

| Stale Shorthand / Old Path | Verified Canonical URL (in `SOURCES.lock.json`) | Migration & Verification Notes |
| :--- | :--- | :--- |
| `Tencent/Freeze-Omni` | `https://github.com/VITA-MLLM/Freeze-Omni` | Officially hosted under `VITA-MLLM` |
| `NVIDIA/AudioFlamingo` | `https://github.com/NVIDIA/audio-flamingo` | Canonical repo name is lowercase hyphenated |
| `ntu-spml/Full-Duplex-Bench` | `https://github.com/DanielLin94144/Full-Duplex-Bench` | Code in first-author repo; HF dataset under `ntu-spml` |
| `VoiceBench` | `https://github.com/MatthewCYM/VoiceBench` | Official evaluation code repository |
| `VoxServe` | `https://github.com/vox-serve/vox-serve` | Both org and repo are `vox-serve` |
| `volcengine/verl` | `https://github.com/verl-project/verl` & `verl-project/verl-omni` | Migrated to `verl-project`; audio/omni RL lives in `verl-omni` |
| `THUDM/GLM-4-Voice` | `https://github.com/zai-org/GLM-4-Voice` | Zhipu organization migrated to `zai-org` |
| `livekit/turn-detector` | `https://huggingface.co/livekit/turn-detector` | Weights on HF; plugin code bundled in `livekit/agents` |
| `OpenBMB/MiniCPM-o` | `https://github.com/OpenBMB/MiniCPM-V` (plus `OpenBMB/MiniCPM-o`) | Mainline docs merged under `MiniCPM-V`; weights `openbmb/MiniCPM-o-4_5` |
| `HKUSTAudio/xcodec2` | `https://github.com/zhenye234/X-Codec-2.0` (HF `HKUSTAudio/xcodec2`) | Training source and HF org Hub hosted separately |
| `OpenBMB/llama.cpp-omni` | `https://github.com/OpenBMB/llama.cpp-omni` (upstream `tc-mb/llama.cpp-omni`) | Official org mirror tracking core maintainer repo |
| `Aria-K-Y/BigCodec` | `https://github.com/Aria-K-Alethia/BigCodec` | Verified canonical author GitHub handle |
| `microsoft/Phi-4-multimodal` | `https://huggingface.co/microsoft/Phi-4-multimodal-instruct` | Native HF Hub and `transformers` release; no standalone GitHub repo |
| `MMAR` | `https://github.com/ddlBoJack/MMAR` (HF `datasets/BoJack/MMAR`) | Verified directly from primary source (Apache-2.0) |
| `EmoBox` | `https://github.com/emo-box/EmoBox` | Verified directly from primary source (MIT License) |

---

## 4. Authoritative Citation & Technical Specification Errata Ledger (`[B-Official Docs & Paper]`)

Multi-round primary-source verification established a zero-tolerance CI citation gate before drafting began. The two tables below list only **verified canonical truth**; every future revision, translation, or citation must adhere strictly to this ledger.

### 4.1 High-Confusion arXiv IDs & Canonical Benchmark Names

| Target | Verified ID / Canonical Name | Common Confusion Traps & Safeguards |
| :--- | :--- | :--- |
| **SyncLLM** | **`arXiv:2409.15594`** (Veluri et al., EMNLP 2024) | Last three digits are `594`; do not confuse with an unrelated combinatorics preprint from the same month |
| **Hibiki / Hibiki-Zero** | **`arXiv:2502.03382`** (follow-up **`arXiv:2602.11072`**) | Kyutai real-time simultaneous speech translation; avoid colliding with a same-month number-theory preprint |
| **Step-Audio Series** | v1 **`arXiv:2502.11946`**; v2 `2507.16632`; R1 `2511.15848` | Last five digits of v1 are `11946`; distinct from a same-month privacy RLHF preprint |
| **SELM** | **`arXiv:2312.09747`** (ICASSP 2024) | Discrete speech enhancement LM archived in `2312`, not an earlier medical segmentation preprint |
| **YODAS v1 / v3** | v1 **`arXiv:2406.00899`** (ASRU 2023); v3 **`arXiv:2609.29448`** | Large multilingual corpus; v1 archived in `2406`, not a low-light vision diffusion preprint |
| **UniPASE** | **`arXiv:2604.14606`** (URGENT 2026 #1 objective) | Year-month prefix is `2604`; guard against digit transpositions when transcribing |
| **Audio Safety Benchmark Family** | **`AudioSafetyBench / AudioGuard`** (`2604.08867`), **`SACRED-Bench`** (`2511.10222`), **`JALMBench`** (`2505.17568`), **`AJailBench`** (`2505.15406`), **`Omni-SafetyBench`** (`2508.07173`) | Use only verified full primary benchmark names and arXiv IDs; retire informal community shorthand |
| **Long-Audio Benchmark Family** | **`BLAB`** (`2505.03054`), **`AudioMarathon`** (`2510.07293`), **`VoiceGiraffe`** (`2605.27976`) | Distinguish these three formal hour-scale retrieval and long multi-turn voice memory benchmarks |

### 4.2 Ten Key Technical Specifications & Homonym Disambiguations

| No. | Model / Paper | Verified Ground Truth (Book-Wide Canonical Fact) |
| :-: | :--- | :--- |
| 1 | **`Qwen3.5-Omni`** vs. **`Qwen3-Omni`** | `Qwen3.5-Omni` (`2604.15804`) is a closed-API **3:1 hybrid-attention (Gated DeltaNet) MoE** family (Plus/Flash/Light, 256k context + ARIA alignment). The **open Apache-2.0 `30B-A3B` checkpoint is `Qwen3-Omni` (`2509.17765`)**; never conflate them |
| 2 | **`MiMo-Audio`** (`2512.23808`) | `MiMo-Audio-Tokenizer` trains internally with **20-level RVQ** (vocab `[1024, 1024, 128x18]`, 25 Hz); **`MiMo-Audio-7B`** models its **first 8 RVQ levels** (200 tok/s) compressed via a $4\times$ Patch Encoder to **6.25 Hz** |
| 3 | **`SING`** (`2504.08907`) | Wearable spatial speech LLM using a **single mono microphone plus a physical microstructure** (not multi-mic beamforming), achieving `25.72°` mean DoA error and `5.3` WER on OmniTalk |
| 4 | **Two Papers Named `Avatar Forcing`** | **`arXiv:2601.00664`** (KAIST/NTU/CVPR 2026) is *Avatar Forcing* (interactive causal diffusion forcing + label-free DPO, ~500 ms latency); **`arXiv:2603.14331`** (ZJU/Kling) is *AvatarForcing* (local future-window single-step streaming denoising). Always cite ID and affiliation |
| 5 | **`Mind the Gap!`** vs. **`CAVA`** | `arXiv:2502.15919` is the ACL 2025 paper *Mind the Gap!* (Talk Arena analysis); **CAVA** (`github.com/SALT-NLP/CAVA`) is a separate non-arXiv six-dimensional voice-assistant evaluation suite from the same group |
| 6 | **`SALMONN-omni`** | Cite the NeurIPS 2025 archival version **`arXiv:2505.17060`**; reference early preprint `2411.18138` only parenthetically for history |
| 7 | **`SimPOTrans`** (`2610.35042`) | Two-stage RL policy optimization for **simultaneous speech translation**; unrelated homonym of preference optimization SimPO |
| 8 | **Three `Mimi` Bitrate Regimes** | Literature reports `LibriSpeech` at 6 codebooks (`0.83 kbps`), 8 codebooks (`1.10 kbps`, Moshi default), and 16 codebooks (`2.20 kbps`, Qwen3-TTS comparison). Lock codebook count and bitrate whenever comparing side by side |
| 9 | **Non-arXiv Journals & Exact Titles** | `DiagLLM` appears in *Science China Information Sciences* 68(6):160103 (2025, DOI `10.1007/s11432-024-4333-7`); `2602.07211` title includes *Multi-Talker*; `2609.26823` uses its v2 formal title; `2508.20717` is the MARVEL paper evaluated on NIH Bridge2AI-Voice v2.0 |
| 10 | **Transparent Undisclosed Boundaries** | Undisclosed closed-model parameters (`Qwen3.5-Omni` exact total params, select `PersonaPlex` and `SAM Audio` internals), double-blind authors under review (`TEROS`), and live YouTube availability (`AudioCaps`/`MusicCaps`) are marked explicitly as undisclosed or non-stationary rather than guessed |

---

## Further Navigation

- Evaluation mathematics, four audio red lines, and selection decision tree: see Chapter 13 (`13_evaluation-benchmarks-selection.md`).
- Safety attacks/defenses, partial forgery localization, latent watermarks, and late-2026 regulations: see Chapter 16 (`16_safety-watermarking-privacy.md`).
- Machine-readable snapshots and lockfiles: [`reports/snapshots/2026-12.json`](../../../../reports/snapshots/2026-12.json), [`codes/chapters/ch00/SOURCES.lock.json`](../SOURCES.lock.json), and [`codes/chapters/ch00/THIRD_PARTY_EN.md`](../THIRD_PARTY_EN.md).
