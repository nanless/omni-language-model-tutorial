# Handbook 05: Zero-GPU Hands-On Guide: 18 Micro-Toys, 420 Exercises, G01–G40 Kernels, 18 Interactive Tools and 5 Workshops (HB-05)

🌐 [简体中文](../research/05_exercises_audio_and_labs.md) ｜ **English**

> **Beginner Four-Question Orientation Card**
>
> - **When to read**: Read this when you only have an everyday laptop (no GPU) and want to hear acoustic failure modes, verify textbook formulas, finish student fill-ins, run the 6-station `Omni-Mini` pipeline and 5 workshops, or launch interactive labs.
> - **What you gain**: Master `scripts/omni_lab.py` (`doctor / toy / check / workshop / list / labs / run / audio`) to invoke all 18 micro-toys (`toy01..18`), 420 active CLI exercises (paired with 38 standalone exercise workbooks and 16 `CAP` capstones), 40 standalone `G01–G40` pure-NumPy kernels, 6 isolated fast extension suites (`~179 ms`), 6-station `Omni-Mini`, 162 bundled WAVs (including Audio Pack v2) plus 120 shared-gain Opus real-speech clips, 18 offline browser HTML files (14 active tools: 6 full labs + 8 micro-simulators, plus 4 fused redirect shells `sim02/14/18/19`), and `workshops/01..05/` (28 smoke tests).
> - **10-minute minimal path**: Run `.venv/bin/python scripts/omni_lab.py doctor`, play `omni_lab.py toy 02` to hear RVQ metallic artifacts, then open [Lab 1](../../../../assets/readme/lab/lab01_mel_rvq_codec.html?lang=en) or run `omni_lab.py workshop smoke`.
> - **What to skip first**: If you are running multi-GPU fine-tuning or cloud serving, skip §6 maintainer contracts and return whenever you need a specific exercise ID, toy, or listening probe.

> **Handbook Scope (Information cutoff: 2026-12-25)**: This handbook serves as the master entry to the zero-GPU ecosystem. It covers **18 single-file audible-failure micro-toys** ([`codes/toys/`](../../../toys/README_EN.md), `toy01..18`), **420 active CLI exercises plus 82 archived physical specs = 502 registered specs** across 38 standalone workbooks, 16 unified `CAP-01..16` capstones, 23 compatibility packages, 6 isolated fast suites (`~179 ms`), 36 chapter kernels, and **`G01–G40` 40 standalone pure-NumPy kernels**. It also tracks the **6-station stateful `Omni-Mini` skeleton** (`codes/omni_mini/s01..s06`), **162 bundled WAVs** (Audio Pack v2 [`assets/audio/v2/`](../../../../assets/audio/v2/README_EN.md) + 18 real masters + 9 LibriVox clips + 112 suite WAVs), **120 shared-gain Opus real-speech clips** ([`MANIFEST_REAL.json`](../../../../assets/audio/real_bench/MANIFEST_REAL.json)), **18 offline browser HTML files (14 active tools: 6 full labs + 8 micro-simulators, plus 4 fused redirect shells `sim02/14/18/19`)**, and **5 zero-GPU workshops (28 smoke tests: `6+5+5+6+6`)** ([`workshops/01..05/`](../../../../workshops/README_EN.md)).
>
> **Evidence Badges**: Tagged per [`README.md`](README.md) with **`[A-Source Verified]`** and **`[C-Isolated GPU Recipe]`**. Every path, command, exercise ID, and manifest is verified directly against the repository tree, `schema/counts_ssot.json`, and `schema/exercise_registry_v3.json`.

---

<a name="sec-1"></a>

## 1. Learner Onboarding: 30-Minute Route and Unified CLI Card (`[A-Source Verified]`)

Layer 1 enforces a strict **"zero GPU, zero network, deterministic pure NumPy"** commitment. Install the base packages pinned in root [`requirements.txt`](../../../../requirements.txt) on any macOS, Linux, or Windows laptop to run all **18 micro-toys**, **420 active CLI exercises** (with 6 isolated fast suites and `G01–G40` kernels), the **6-station `Omni-Mini` pipeline**, and **5 workshop `cpu-offline` loops (28 smoke tests)**. You can also audition **162 bundled WAVs plus 120 shared-gain Opus clips** and open all **18 offline browser tools**.

<a name="sec-1-1"></a>

### 1.1 Only 30 Minutes? Four-Step Starter Route

1. **Minutes 0–5 (10 s check + first micro-toy)**: Run `.venv/bin/python scripts/omni_lab.py doctor` to verify Python/NumPy and audio masters, then run `.venv/bin/python scripts/omni_lab.py toy 02` to compare metallic `Q=1` RVQ against clean `Q=4` (or run `toy 15`–`toy 18` to explore Audio-Zoom, TMRoPE scaling, and SARSteer orthogonal steering).
2. **Minutes 5–15 (Two zero-install browser labs)**: Double-click [Lab 1](../../../../assets/readme/lab/lab01_mel_rvq_codec.html?lang=en), sweep `Q=1→8`, and toggle the Mandarin four-tone counterexample. Next open [Lab 4](../../../../assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en) and toggle cafe-noise backchanneling (or inspect varlen packing and `labels=-100` masks in [`Sim-21`](../../../../assets/readme/lab/sim21_token_packing_mask_formats.html?lang=en)).
3. **Minutes 15–25 (Student fill-ins + `--trace`)**: Run `omni_lab.py toy 06 --student` to locate `stubs.py` exercises, fill them in, and verify with `omni_lab.py check E06-02` and `omni_lab.py run E11-01 --trace --lang en`.
4. **Minutes 25–30 (End-to-end workshop smoke test + `Omni-Mini` gate)**: Run `.venv/bin/python scripts/omni_lab.py workshop smoke` to pass all **28 engineering smoke tests (`6+5+5+6+6`)** in `workshops/01..05/`, then run `codes/omni_mini/s06_eval_graduation_gate.py` to chain all six stateful stations.

<a name="sec-1-2"></a>

### 1.2 Unified Zero-GPU Runner CLI Card (`omni-lab`)

Use the unified semantic CLI **`.venv/bin/python scripts/omni_lab.py`** (shortened to `omni-lab` after `pip install -e . --no-deps`). Driven by `scripts/book_manifest.json` and `schema/exercise_registry_v3.json`, it exposes eight core subcommands:

```bash
# 0. Create and activate the zero-GPU base environment at the repository root
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Four flagship hands-on subcommands (health check / 18 toys / 48 student tasks / 5 workshops, 28 smoke tests)
.venv/bin/python scripts/omni_lab.py doctor                       # 10 s check of Python/NumPy, player, masters & 18 toys
.venv/bin/python scripts/omni_lab.py toy list                     # List 18 audible-collapse toys (toy 02 / toy 15..18 / --in WAV / --student)
.venv/bin/python scripts/omni_lab.py check --progress             # Track 48 student TODO fill-ins (or check E06-02 / check ch03)
.venv/bin/python scripts/omni_lab.py workshop list                # List 5 workshops (workshop smoke runs 28 tests / workshop run 01..05)

# 2. Chapter exercises, blind-listening guides & 18 interactive browser tools
.venv/bin/python scripts/omni_lab.py list --lang en               # List chapter <-> compat package mappings (`labs` lists 18 tools incl. sim21)
.venv/bin/python scripts/omni_lab.py run E04-01 --trace --lang en # Run one exercise with step-by-step trace (or run ch04 --list)
.venv/bin/python scripts/omni_lab.py audio ch09 --lang en         # Print full-duplex listening guide (--check / all)
```

| Subcommand / Flag | Scope & Arguments | Typical Usage |
| :--- | :--- | :--- |
| **`omni_lab.py doctor`** | 10 s check of Python, NumPy, audio player, real WAV masters, and 18 micro-toys (`--json`) | `omni_lab.py doctor` |
| **`omni_lab.py toy <target>`** | Run 18 single-file micro-toys in `codes/toys/`: `list \| all \| 01..18` (`--in WAV`, `--out DIR`, `--student`) | `omni_lab.py toy 15` |
| **`omni_lab.py check [<target>]`** | Grade 48 `codes/chapters/<pkg>/student/stubs.py` fill-ins: `E??-??`, `chXX`, `all`, or `--progress` | `omni_lab.py check --progress` |
| **`omni_lab.py workshop [cmd]`** | List, smoke-test (28 tests), or run top-level `workshops/01..05/`: `list \| smoke \| run <01..05>` | `omni_lab.py workshop smoke` |
| **`omni_lab.py run <target>`** | Run by chapter, exercise (`E??-??`), or triage card (`C01..C08`) with `--list`/`--tier`/`--trace`/`--json`/`--mode student`/`--param KEY=VAL` | `omni_lab.py run E11-01 --trace --lang en` |
| **`omni_lab.py audio <chID>`** | Run chapter blind-listening guide or zero-write `--check` (`--lang zh\|en`, `--list-only`, `all`) | `omni_lab.py audio ch09 --lang en` |
| **`omni_lab.py list` / `labs`** | Print chapter package mappings or local URLs for all 18 offline browser tools | `omni_lab.py labs --lang en` |

<a name="sec-1-3"></a>

### 1.3 Eighteen Karpathy-Style Audible-Collapse Micro-Toys (`codes/toys/`)

[`codes/toys/`](../../../toys/README_EN.md) ships **18 pure-stdlib + NumPy, `<= 120`-line single-file scripts** (`toy01`–`toy18`) that even run standalone outside the repo. Every A/B pair shares `-18 dBFS` export gain with 15 ms fades, accepts your own voice via `--in <wav>`, and connects to `stubs.py` fill-ins via `--student`:

| ID | Standalone Script (`codes/toys/`) | Chapter | Audible-Failure A/B Contrast | `--student` / Kernel |
| :-: | :--- | :---: | :--- | :---: |
| `01` | `toy01_aliasing_stft.py` | Ch. 0 / `V1 Ch02` | Nyquist aliasing fold + 4 ms vs. 128 ms STFT uncertainty smear | `E00-04` |
| `02` | `toy02_rvq_metal.py` | Ch. 3 / `V3 Ch17` | Metallic `Q=1` RVQ vs. clean `Q=4` + 160 ms hard-cut seam clicks | `E03-08` |
| `03` | `toy03_tonal_collapse.py` | Ch. 3 / `V3 Ch17` | Coarse semantic quantization flattening Mandarin 4-tone $f_0$ | `E03-03` |
| `04` | `toy04_ctc_collapse.py` | Ch. 4 / `V1 Ch06` | Greedy CTC collapse vs. forward DP marginal + silence hallucination | `E04-02` |
| `05` | `toy05_cfg_overshoot.py` | Ch. 5/8 / `V6 Ch35` | OT-CFM CFG muffled `w=1` vs. balanced `w=3` vs. clipped `w=8` | `E08-05` |
| `06` | `toy06_delay_desync.py` | Ch. 6 / `V2 Ch12` | Misaligned multi-stream Delay Pattern ghosting vs. aligned stagger | `E06-02` |
| `07` | `toy07_duplex_collision.py` | Ch. 9 / `V3 Ch18–19` | Stereo duplex: backchannel cutoff + echo self-barge-in vs. clean AEC | `E09-06` |
| `08` | `toy08_data_collapse.py` | Ch. 11 / `V4 Ch23` | 8-gen recursive synthetic collapse vs. 50% real-speech anchor | `E11-06` |
| `09` | `toy09_grpo_chanting.py` | Ch. 13 / `V4 Ch25` | WER-only GRPO robotic chanting vs. prosody + KL guardrails | `E13-01` |
| `10` | `toy10_int4_vocoder_buzz.py` | Ch. 14 / `V3 Ch22` | INT4 vocoder tail metallic buzz vs. mixed-precision crisp fricatives | `E14-07` |
| `11` | `toy11_spatial_comb_se.py` | Ch. 18 / `V6 Ch37` | Aggressive SE hollowing + 2 ms dual-mic comb-filter metallic ring | `E18-12` |
| `12` | `toy12_watermark_wash.py` | Ch. 16/19 / `V4 Ch28` | Spread-spectrum watermark RVQ washout vs. latent survival + 120 ms AV skew | `E16-02` |
| `13` | `toy13_sarcasm_audio_blind.py` | Ch. 7 / `V2 Ch11` | Paralinguistic sarcasm vs. audio-blind text failure ($f_0$, pause, and breathy inversion) | `E07-01` |
| `14` | `toy14_eval_trap_norm_simr.py` | Ch. 15 / `V5 Ch31` | Three eval traps: one-sided normalizer phantom WER, silence >100% insertion, `SIM-r` bias | `E15-01` |
| `15` | `toy15_audio_zoom_and_mgrd_rl.py` | `V2 Ch15` / `V4 Ch26` | Audio-Zoom 12.5 Hz transient miss vs. 100 Hz re-listen + MGRD counterfactual mute gate | `G22` / `G36` |
| `16` | `toy16_tmrope_ruler_scale.py` | `V2 Ch12` | 3D TMRoPE 6.4 s millimeter ruler vs. 112.52 h kilometer ruler scale collapse and turn collision | `G19` |
| `17` | `toy17_audiosae_sarsteer_defense.py` | `V2 Ch16` / `V4 Ch27` | AudioSAE residual-preserving suppression and SARSteer SVD null-space orthogonal safety steering | `G23` |
| `18` | `toy18_deltanet_rollback_and_transport.py` | `V2 Ch12` / `V3 Ch18,22` | Gated DeltaNet 8-snapshot rollback (96 MiB/stream) and WebRTC vs. TCP 600 ms RTO blackhole | `G21` |

> **Unified System-Design Capstones (`CAP-01`–`CAP-16`, 16 Capstones)**: Separately from the 420 active CLI exercises in §2, the unified Vol. 7 capstone anthology ([`exercises_en/capstones.md`](../../../../exercises_en/capstones.md)) provides **16 architecture-level `[T5]` system design capstones** with 100-point rubrics. They span front-end clock drift, dialect ASR, Thinker–Talker VRAM, 16-step full-duplex gateways, rollback serving, million-hour curation, online RL, defense-in-depth compliance, evaluation platforms, and E-stop clearance (see the full index in [HB-07 §4.3](07_capstone_voice_agent_and_omni_sft.md#sec-4-3)).

<a name="sec-1-4"></a>

### 1.4 Five Zero-GPU-Compatible Engineering Workshops (`workshops/01..05/`, 28 Smoke Tests: `6+5+5+6+6`)

[`workshops/`](../../../../workshops/README_EN.md) provides five importable, unit-tested repositories supporting pure CPU offline loops (`--mode cpu-offline`), totaling **28 non-circular smoke tests (`6 + 5 + 5 + 6 + 6`)**, documented in **[HB-07](07_capstone_voice_agent_and_omni_sft.md#sec-1)**:

| Workshop Directory | Smoke Tests | Core Engineering Loop | Zero-GPU Runner |
| :--- | :---: | :--- | :--- |
| [`workshops/01_voice_agent_duplex/`](../../../../workshops/01_voice_agent_duplex/README.md) | `6` | Sub-400 ms dual-processor duplex (`BargeInFenceProcessor` + `AssistantTurnAssembler`), loopback MCP & stereo ERLE forensics | `omni_lab.py workshop run 01` |
| [`workshops/02_codec_eval_and_redlines/`](../../../../workshops/02_codec_eval_and_redlines/README.md) | `5` | Real WAV 4-tone $f_0$ / fricatives / SI-SDR probes, pinned bilingual MER & file-driven Four Red Lines + Gate 5 CI | `omni_lab.py workshop run 02` |
| [`workshops/03_omni_sft_data_and_lora/`](../../../../workshops/03_omni_sft_data_and_lora/README.md) | `5` | PCM16 clipping / MinHash LSH curation, 0% vs. 50% text-replay CPU backprop & Talker shard stitching | `omni_lab.py workshop run 03` |
| [`workshops/04_streaming_edge_and_safety/`](../../../../workshops/04_streaming_edge_and_safety/README.md) | `6` | Hop `RTF_hop` / FP8 VRAM ledger, RVQ watermark washout, PartialSpoof/McAdams privacy & factory E-stop clearance | `omni_lab.py workshop run 04` |
| [`workshops/05_thinker_rl_and_safety/`](../../../../workshops/05_thinker_rl_and_safety/README.md) | `6` | `cu_seqlens` packing & `labels=-100`, six RLVR optimizers + KL $k_3$, MGRD counterfactual unblinding, DuplexPO window & SARSteer / `AR-01..08` red-teaming | `omni_lab.py workshop run 05` |

<a name="sec-1-5"></a>

### 1.5 Six-Station Stateful `Omni-Mini` Pipeline (`codes/omni_mini/s01..s06`, `[A-Source Verified]`)

To chain standalone chapter kernels into one stateful end-to-end skeleton that writes real JSON ledgers and WAV outputs across stages, v3.0 adds **six pure-NumPy stations** under `codes/omni_mini/`. Each station runs standalone on CPU, and Station 6 (`s06`) aggregates all upstream ledgers into a fail-closed graduation gate:

| Station | Script Path (`codes/omni_mini/`) | Core Stateful Pipeline & Checks | Linked v3.0 Chapters |
| :-: | :--- | :--- | :---: |
| `S01` | `s01_listen_clear.py` | Clean front end: `62.5 ppm` sampling-rate offset (SRO) linear ASRC compensation + WOLA Wiener denoising | `V1 Ch02–03` |
| `S02` | `s02_understand_and_zoom.py` | Understand and zoom: CTC word forced alignment + 3D TMRoPE scale + 12.5-to-100 Hz Audio-Zoom re-listening | `V1 Ch08` / `V2 Ch12,15` |
| `S03` | `s03_duplex_and_rollback.py` | Full-duplex barge-in (`900 ms`): NLMS AEC, VAP turn projection, `played_ms` truncation, and DeltaNet rollback | `V3 Ch18–22` |
| `S04` | `s04_train_without_blindness.py` | Anti-blindness post-training: `cu_seqlens` packing, `labels=-100` isolation, KL $k_3$, and MGRD unblinding | `V4 Ch23–26` |
| `S05` | `s05_safety_guardrails.py` | Safety guardrails: SARSteer SVD null-space orthogonal steering, QIM latent watermark, and `min-tDCF` spoofing audit | `V2 Ch16` / `V4 Ch27–28` |
| `S06` | `s06_eval_graduation_gate.py` | Fail-closed graduation gate: aggregates `S01`–`S05` ledgers and WAVs and blocks release on any gate failure | `V5 Ch31–34` / `WS 05` |

> **Direct Module Access and Difficulty / Epistemic Badges**: For single-file debugging, you can still invoke `.venv/bin/python -m codes.chapters.<code_pkg>.*` (e.g., `codes.chapters.ch00.quickstart_demo`). `--list --lang en` labels four tiers (`T1 Warmup`, `T2 Derivation`, `T3 Code Lab`, `T4 System`) and three epistemic layers (`Exact Algorithm`, `Mechanistic Toy`, `Stylized Model`).

---

<a name="sec-2"></a>

## 2. Canonical v3.0 Map: All 38 Standalone Workbooks (420 Exercises), 16 Capstones and Pure-NumPy Kernels (`[A-Source Verified]`)

The four tables below follow [`schema/exercise_registry_v3.json`](../../../../schema/exercise_registry_v3.json) and the v3.0 `Vol.0–Vol.7` chapter catalog. They index all **38 standalone exercise workbooks ([`exercises_en/ex01`–`ex38`](../../../../exercises_en/README.md), exactly 420 active CLI exercises)** plus the **16 unified system design capstones ([`exercises_en/capstones.md`](../../../../exercises_en/capstones.md))** with direct file links, ID ranges, and backing pure-NumPy packages. Use `.venv/bin/python scripts/omni_lab.py run <EID> --lang en` in daily study so you never need to memorize offsets across the 23 legacy compatibility packages (`ch00`–`ch19`, `appendix_a..c`) or the 6 fast extension packages (`vol1_v3_exercises`–`vol6_v3_exercises`).

Appendix B ([`39_appendix-triage-and-review.md`](../../../../chapters_en/39_appendix-triage-and-review.md)) provides 8 on-call triage cards (`--triage-card C01..C08` or `scripts/omni_lab.py run C05 --lang en`). Appendix A ([`38_appendix-symbols-math.md`](../../../../chapters_en/38_appendix-symbols-math.md)) tracks 15 cross-repo numerical trap checks (`codes.chapters.appendix_a.verify_appendix_a`). Appendix C ([`40_appendix-advanced-math.md`](../../../../chapters_en/40_appendix-advanced-math.md)) pairs `E38-01`–`E38-06` with [`ex38_appendix-advanced-math.md`](../../../../exercises_en/ex38_appendix-advanced-math.md) and `codes.chapters.appendix_c.verify_gate3` (legacy keys `23.1`–`23.6`). Run `.venv/bin/python scripts/check_exercise_catalog.py` from the repository root to verify bilingual alignment.

The zero-GPU execution base combines **23 legacy compatibility packages plus 6 isolated fast extension packages**, backed by **36 existing chapter kernels** and **40 standalone `G01–G40` pure-NumPy kernels** with zero duplicated logic and zero heavy dependencies.

<a name="sec-2-1"></a>

### 2.1 Vol. 0 Ramp and Vol. 1 Perception and ASR (`ex01`–`ex09`: 9 Workbooks, 104 Exercises)

| v3.0 Chapter File & Topic | Standalone Workbook (`exercises_en/`) | Active IDs & Count | Backing Package(s) | Core Numerical & Mechanistic Checks |
| :--- | :--- | :---: | :--- | :--- |
| [`00a_quickstart.md`](../../../../chapters_en/00a_quickstart.md)<br>Vol. 0: 15-Minute Quickstart | Demo script (see [`exercises_en/README.md`](../../../../exercises_en/README.md)) | Demo script | `ch00.quickstart_demo` | 4-step chain: waveform → Mel → RVQ → V2V latency intuition (overview in [`fig165`](../../../../figures_en/fig165_concept_quickstart_lab_pipeline.png)) |
| [`01_problem-definition.md`](../../../../chapters_en/01_problem-definition.md)<br>Ch. 1: Problem & Six Paradigms | [`ex01_problem-definition.md`](../../../../exercises_en/ex01_problem-definition.md) | `E01-01`–`E01-10`<br>**10 items** | `ch01` | Five-system boundaries, sample-to-token rate ladder, $O(T^2)$ compute blowup, six-paradigm budgets, speech tax |
| [`02_audio-io-physics-classical-features.md`](../../../../chapters_en/02_audio-io-physics-classical-features.md)<br>Ch. 2: Audio I/O & Classical Features | [`ex02_audio-io-physics-classical-features.md`](../../../../exercises_en/ex02_audio-io-physics-classical-features.md) | `E02-01`–`E02-12`<br>**12 items** | `ch00`, `ch02`, `vol1_v3` | PCM SQNR, SRO clock drift (`G03`), STFT COLA (`G01`), HTK vs. Slaney Mel (`G02`), YIN/LPC (`G04/G05`) |
| [`03_front-end-enhancement-aec-kws-vad.md`](../../../../chapters_en/03_front-end-enhancement-aec-kws-vad.md)<br>Ch. 3: Front-End SE, AEC, KWS & VAD | [`ex03_front-end-enhancement-aec-kws-vad.md`](../../../../exercises_en/ex03_front-end-enhancement-aec-kws-vad.md) | `E03-01`–`E03-12`<br>**12 items** | `ch02`, `ch19`, `appendix_b`, `vol1_v3` | WOLA Wiener denoising (`G06`), post-AEC dual-path bifurcation, 0.5 s pre-roll KWS, 4-state Schmitt VAD (`G07`) |
| [`04_continuous-audio-encoders-alignment.md`](../../../../chapters_en/04_continuous-audio-encoders-alignment.md)<br>Ch. 4: Continuous Encoders & Alignment | [`ex04_continuous-audio-encoders-alignment.md`](../../../../exercises_en/ex04_continuous-audio-encoders-alignment.md) | `E04-01`–`E04-11`<br>**11 items** | `ch02`, `appendix_a`, `vol1_v3` | 2D strided receptive fields, FastConformer dual ring-cache parity (`G08`), Zipformer, AuT dynamic windows, 5 adapters |
| [`05_self-supervised-speech-audio-ssl.md`](../../../../chapters_en/05_self-supervised-speech-audio-ssl.md)<br>Ch. 5: Eight Families of Audio SSL | [`ex05_self-supervised-speech-audio-ssl.md`](../../../../exercises_en/ex05_self-supervised-speech-audio-ssl.md) | `E05-01`–`E05-11`<br>**11 items** | `ch00`, `ch02`, `vol1_v3` | wav2vec 2.0/HuBERT/WavLM clustering, BEST-RQ/w2v-BERT 2.0 random projection, BEATs/EAT soundscapes, layer dynamics |
| [`06_streaming-asr-core-algorithms.md`](../../../../chapters_en/06_streaming-asr-core-algorithms.md)<br>Ch. 6: Streaming ASR Core Algorithms | [`ex06_streaming-asr-core-algorithms.md`](../../../../exercises_en/ex06_streaming-asr-core-algorithms.md) | `E06-01`–`E06-12`<br>**12 items** | `ch05`, `vol1_v3` | Log-domain CTC forward-backward (`G09`), prefix beam search (`G10`), LM shallow fusion/ILME (`G11`), TDT skip (`G12`) |
| [`07_flagship-asr-architectures.md`](../../../../chapters_en/07_flagship-asr-architectures.md)<br>Ch. 7: Flagship ASR Architectures | [`ex07_flagship-asr-architectures.md`](../../../../exercises_en/ex07_flagship-asr-architectures.md) | `E07-01`–`E07-12`<br>**12 items** | `ch05`, `vol1_v3` | Whisper 30 s seek FSM (`G13`), Parakeet-TDT, SenseVoice, Granite TurboCTC, Qwen3-ASR, causal LLM-ASR |
| [`08_asr-engineering-alignment-and-st.md`](../../../../chapters_en/08_asr-engineering-alignment-and-st.md)<br>Ch. 8: ASR Engineering, Alignment & ST | [`ex08_asr-engineering-alignment-and-st.md`](../../../../exercises_en/ex08_asr-engineering-alignment-and-st.md) | `E08-01`–`E08-12`<br>**12 items** | `ch00`, `ch05`, `appendix_a`, `vol1_v3` | CTC Viterbi forced alignment (`G15`), TCPGen hotword biasing (`G14`), LCP anti-flicker, code-switch LAL, Wait-$k$ LAAL |
| [`09_speaker-diarization-tse-avsr.md`](../../../../chapters_en/09_speaker-diarization-tse-avsr.md)<br>Ch. 9: Speaker, Separation & AVSR | [`ex09_speaker-diarization-tse-avsr.md`](../../../../exercises_en/ex09_speaker-diarization-tse-avsr.md) | `E09-01`–`E09-12`<br>**12 items** | `ch05`, `ch19`, `appendix_a`, `vol1_v3` | AAM-Softmax speaker gates, Powerset/Sortformer diarization, DER/cpWER (`G16/G17`), PSE/AV-TSE, lip-reading fusion |

<a name="sec-2-2"></a>

### 2.2 Vol. 2 Thinker and Understanding, and Vol. 3 Duplex and Serving (`ex10`–`ex22`: 13 Workbooks, 148 Exercises)

| v3.0 Chapter File & Topic | Standalone Workbook (`exercises_en/`) | Active IDs & Count | Backing Package(s) | Core Numerical & Mechanistic Checks |
| :--- | :--- | :---: | :--- | :--- |
| [`10_general-audio-sed-music-lalm.md`](../../../../chapters_en/10_general-audio-sed-music-lalm.md)<br>Ch. 10: Soundscapes, SED & LALMs | [`ex10_general-audio-sed-music-lalm.md`](../../../../exercises_en/ex10_general-audio-sed-music-lalm.md) | `E10-01`–`E10-11`<br>**11 items** | `ch07`, `vol2_v3` | Symmetric InfoNCE gradients, PSDS1/PSDS2 frame-level SED, CLAP pooling blind spots, Qwen2-Audio specimen anatomy |
| [`11_paralinguistics-emotion-asa.md`](../../../../chapters_en/11_paralinguistics-emotion-asa.md)<br>Ch. 11: Paralinguistics, Emotion & ASA | [`ex11_paralinguistics-emotion-asa.md`](../../../../exercises_en/ex11_paralinguistics-emotion-asa.md) | `E11-01`–`E11-10`<br>**10 items** | `ch01`, `ch07`, `ch19`, `vol2_v3` | DPI text-funnel loss, four-axis paralinguistic fingerprints, speaker debiasing, sarcasm thresholds, 4-track ASA |
| [`12_omni-backbone-tmrope-deltanet.md`](../../../../chapters_en/12_omni-backbone-tmrope-deltanet.md)<br>Ch. 12: Omni Backbone Internals | [`ex12_omni-backbone-tmrope-deltanet.md`](../../../../exercises_en/ex12_omni-backbone-tmrope-deltanet.md) | `E12-01`–`E12-12`<br>**12 items** | `ch04`, `vol2_v3` | BBPE vocab offsets (`G18`), Delay Pattern causal cones, 3D interleaved TMRoPE (`G19`), MoE balance (`G20`), Gated DeltaNet (`G21`) |
| [`13_omni-thinker-architectures-part1.md`](../../../../chapters_en/13_omni-thinker-architectures-part1.md)<br>Ch. 13: Omni Thinkers (Part 1) | [`ex13_omni-thinker-architectures-part1.md`](../../../../exercises_en/ex13_omni-thinker-architectures-part1.md) | `E13-01`–`E13-11`<br>**11 items** | `ch04`, `vol2_v3` | Seven golden `config.json` fields, Qwen2.5→3.8-Omni, Audio Flamingo 3, Step-Audio 2, MiMo 32:1 fold, Kimi dual-head |
| [`14_omni-thinker-architectures-part2.md`](../../../../chapters_en/14_omni-thinker-architectures-part2.md)<br>Ch. 14: Omni Thinkers (Part 2) | [`ex14_omni-thinker-architectures-part2.md`](../../../../exercises_en/ex14_omni-thinker-architectures-part2.md) | `E14-01`–`E14-11`<br>**11 items** | `ch04`, `vol2_v3` | MiniCPM-o 4.5, Phi-4-Multimodal MoLoRA, Gemma 3n/4 MatFormer, LLaMA-Omni 1/2, VITA-1.5, Voxtral |
| [`15_acoustic-reasoning-long-memory.md`](../../../../chapters_en/15_acoustic-reasoning-long-memory.md)<br>Ch. 15: Acoustic Reasoning & Memory | [`ex15_acoustic-reasoning-long-memory.md`](../../../../exercises_en/ex15_acoustic-reasoning-long-memory.md) | `E15-01`–`E15-12`<br>**12 items** | `ch07`, `appendix_a`, `vol2_v3` | SAKURA multi-hop cliff, inverted scaling dynamics, symmetric RoPE reinjection & 100 Hz Audio-Zoom (`G22`), hour-long memory |
| [`16_mechanistic-interp-audiosae-steer.md`](../../../../chapters_en/16_mechanistic-interp-audiosae-steer.md)<br>Ch. 16: Mechanistic Interp & Steering | [`ex16_mechanistic-interp-audiosae-steer.md`](../../../../exercises_en/ex16_mechanistic-interp-audiosae-steer.md) | `E16-01`–`E16-11`<br>**11 items** | `ch07`, `appendix_a`, `vol2_v3` | U-shaped encoder probing, LogitLens, causal activation patching, AudioSAE (`G23`), SARSteer SVD orthogonal safety steering |
| [`17_pluggable-speech-output-codecs.md`](../../../../chapters_en/17_pluggable-speech-output-codecs.md)<br>Ch. 17: Pluggable Output & Codecs | [`ex17_pluggable-speech-output-codecs.md`](../../../../exercises_en/ex17_pluggable-speech-output-codecs.md) | `E17-01`–`E17-12`<br>**12 items** | `ch03`, `vol3_v3` | STE gradients, EMA revival, RVQ & FSQ (`G24`, incl. NeuCodec 8D `[4]*8` 800 bps @ 50 Hz, `2509.09550`), vocoder phase (`G25`), OLA |
| [`18_full-duplex-16step-webrtc-svad.md`](../../../../chapters_en/18_full-duplex-16step-webrtc-svad.md)<br>Ch. 18: 16-Step Duplex, WebRTC & sVAD | [`ex18_full-duplex-16step-webrtc-svad.md`](../../../../exercises_en/ex18_full-duplex-16step-webrtc-svad.md) | `E18-01`–`E18-12`<br>**12 items** | `ch11`, `appendix_b`, `vol3_v3` | 16-step mic-to-ear chain, PBFDAF AEC3 & Geigel freeze (`G26`), WebRTC vs. TCP RTO blackhole, 256-state VAP (`G27`) |
| [`19_full-duplex-parallel-tdm-continuous.md`](../../../../chapters_en/19_full-duplex-parallel-tdm-continuous.md)<br>Ch. 19: Full-Duplex Architectures (Part 1) | [`ex19_full-duplex-parallel-tdm-continuous.md`](../../../../exercises_en/ex19_full-duplex-parallel-tdm-continuous.md) | `E19-01`–`E19-11`<br>**11 items** | `ch11`, `vol3_v3` | Moshi 17-stream lockstep (`G28`), PersonaPlex-7B, MiniCPM-o 4.5 1 Hz TDM, OmniFlatten, SyncLLM, SALMONN-omni |
| [`20_full-duplex-bypass-ssm-frontiers.md`](../../../../chapters_en/20_full-duplex-bypass-ssm-frontiers.md)<br>Ch. 20: Full-Duplex Architectures (Part 2) | [`ex20_full-duplex-bypass-ssm-architectures.md`](../../../../exercises_en/ex20_full-duplex-bypass-ssm-architectures.md) | `E20-01`–`E20-11`<br>**11 items** | `ch11`, `ch12`, `vol3_v3` | Freeze-Omni/VITA-1.5/FlexDuo bypass sidecars, dual-rate DRSR, 440 Hz prefill anchoring, MoshiVis audiovisual duplex |
| [`21_voice-agents-frameworks-edge-cases.md`](../../../../chapters_en/21_voice-agents-frameworks-edge-cases.md)<br>Ch. 21: Voice Agents & Edge Cases | [`ex21_voice-agents-frameworks-edge-cases.md`](../../../../exercises_en/ex21_voice-agents-frameworks-edge-cases.md) | `E21-01`–`E21-12`<br>**12 items** | `ch12`, `vol3_v3` | LiveKit/Pipecat/TEN cancellation propagation, xgrammar FSM (`G29`), 6-queue `epoch` flush, $p95/p99$ latency, TCO model |
| [`22_streaming-serving-quant-rollback.md`](../../../../chapters_en/22_streaming-serving-quant-rollback.md)<br>Ch. 22: Serving, Quant & Rollback | [`ex22_streaming-serving-quant-rollback.md`](../../../../exercises_en/ex22_streaming-serving-quant-rollback.md) | `E22-01`–`E22-12`<br>**12 items** | `ch13`, `vol3_v3` | Roofline intensity, `E→P→D` pools, Online Softmax/Paged Prefix/MTP (`G30–G32`), hop RTF, three-subsystem mixed quant |

<a name="sec-2-3"></a>

### 2.3 Vol. 4 Training and Safety, and Vol. 5 Corpora and Benchmarks (`ex23`–`ex34`: 12 Workbooks, 128 Exercises)

| v3.0 Chapter File & Topic | Standalone Workbook (`exercises_en/`) | Active IDs & Count | Backing Package(s) | Core Numerical & Mechanistic Checks |
| :--- | :--- | :---: | :--- | :--- |
| [`23_data-pipelines-omni-pretraining.md`](../../../../chapters_en/23_data-pipelines-omni-pretraining.md)<br>Ch. 23: Data Curation & Pretraining | [`ex23_data-pipelines-omni-pretraining.md`](../../../../exercises_en/ex23_data-pipelines-omni-pretraining.md) | `E23-01`–`E23-11`<br>**11 items** | `ch09`, `vol4_v3` | SALAD scaling, Emilia `S1–S6` funnel, MinHash LSH, `JIT-17` audit, Gen 0→10 recursive collapse, `cu_seqlens` packing (`G33`) |
| [`24_multimodal-sft-offline-preference.md`](../../../../chapters_en/24_multimodal-sft-offline-preference.md)<br>Ch. 24: Multimodal SFT & Preference | [`ex24_multimodal-sft-offline-preference.md`](../../../../exercises_en/ex24_multimodal-sft-offline-preference.md) | `E24-01`–`E24-11`<br>**11 items** | `ch10`, `vol4_v3` | Text-replay Pareto anti-forgetting, LoRA/MoLoRA & `labels=-100` (`G34`), single-A800 VRAM ledger, DPO/ORPO/SimPO/KTO |
| [`25_audio-online-rl-optimizers.md`](../../../../chapters_en/25_audio-online-rl-optimizers.md)<br>Ch. 25: Online Audio RL (Part 1) | [`ex25_audio-online-rl-optimizers.md`](../../../../exercises_en/ex25_audio-online-rl-optimizers.md) | `E25-01`–`E25-12`<br>**12 items** | `ch10`, `vol4_v3` | Policy gradient, Schulman KL $k_3$ & `.detach()`, GRPO/DAPO/Dr. GRPO/GSPO/CISPO/SAPO (`G35`), three-distribution drift |
| [`26_audio-online-rl-domains.md`](../../../../chapters_en/26_audio-online-rl-domains.md)<br>Ch. 26: Online Audio RL (Part 2) | [`ex26_audio-online-rl-domains.md`](../../../../exercises_en/ex26_audio-online-rl-domains.md) | `E26-01`–`E26-11`<br>**11 items** | `ch10`, `appendix_b`, `vol4_v3` | Thinker's four battlegrounds, MGRD counterfactual unblinding (`G36`), ASSET/SONATINE, DuplexPO windows, DiffRO rewards |
| [`27_audio-llm-safety-guardrails.md`](../../../../chapters_en/27_audio-llm-safety-guardrails.md)<br>Ch. 27: Safety Attacks & Guardrails | [`ex27_audio-llm-safety-guardrails.md`](../../../../exercises_en/ex27_audio-llm-safety-guardrails.md) | `E27-01`–`E27-11`<br>**11 items** | `ch17`, `vol4_v3` | Six audio jailbreak surfaces, acoustic purification & `L1–L4` guardrails, emergency false-refusal red line, safety eval |
| [`28_forgery-localization-watermarks.md`](../../../../chapters_en/28_forgery-localization-watermarks.md)<br>Ch. 28: Forgery, Watermarks & Law | [`ex28_forgery-localization-watermarks.md`](../../../../exercises_en/ex28_forgery-localization-watermarks.md) | `E28-01`–`E28-11`<br>**11 items** | `ch17`, `vol4_v3` | PartialSpoof ms localization, 3-gen watermarks vs. RVQ, min-tDCF/EER, McAdams anonymization (`G37`), 7 global regulations |
| [`29_corpora-asr-dialects-speaker.md`](../../../../chapters_en/29_corpora-asr-dialects-speaker.md)<br>Ch. 29: ASR, Dialect & Speaker Corpora | [`ex29_corpora-asr-dialects-speaker.md`](../../../../exercises_en/ex29_corpora-asr-dialects-speaker.md) | `E29-01`–`E29-10`<br>**10 items** | `ch19`, `vol5_v3` | Nominal-hour decay ledger, multilingual/dialect/code-switch corpora, multi-mic/speaker/AVSR corpora, 9 annotation formats |
| [`30_corpora-understanding-annotations.md`](../../../../chapters_en/30_corpora-understanding-annotations.md)<br>Ch. 30: Soundscape & Duplex Corpora | [`ex30_corpora-understanding-annotations.md`](../../../../exercises_en/ex30_corpora-understanding-annotations.md) | `E30-01`–`E30-10`<br>**10 items** | `appendix_a`, `vol5_v3` | Soundscape, multitrack music, emotion/duplex, Audio-CoT & red-team corpora, 12 industrial formats, 144-corpus compliance |
| [`31_eval-principles-anti-shortcuts.md`](../../../../chapters_en/31_eval-principles-anti-shortcuts.md)<br>Ch. 31: Eval Principles & Anti-Shortcuts | [`ex31_eval-principles-anti-shortcuts.md`](../../../../exercises_en/ex31_eval-principles-anti-shortcuts.md) | `E31-01`–`E31-11`<br>**11 items** | `ch14`, `vol5_v3` | Four Red Lines, SI-SDR/STOI/LUFS & `SIM-r` trap (`G38`), 4 pp normalizer shift, `AR-01`–`AR-08` anti-shortcut rules |
| [`32_benchmarks-tracks-1-2-cases.md`](../../../../chapters_en/32_benchmarks-tracks-1-2-cases.md)<br>Ch. 32: Tracks 1–2 & 20 Cases | [`ex32_benchmarks-tracks-1-2-cases.md`](../../../../exercises_en/ex32_benchmarks-tracks-1-2-cases.md) | `E32-01`–`E32-10`<br>**10 items** | `ch14`, `vol5_v3` | 21 ASR/dialect/diarization/AVSR & soundscape/music benchmarks, cpWER min-permutation, `Q-01`–`Q-20` diagnostic cases |
| [`33_benchmarks-tracks-3-5-cases.md`](../../../../chapters_en/33_benchmarks-tracks-3-5-cases.md)<br>Ch. 33: Tracks 3–5 & 24 Cases | [`ex33_benchmarks-tracks-3-5-cases.md`](../../../../exercises_en/ex33_benchmarks-tracks-3-5-cases.md) | `E33-01`–`E33-10`<br>**10 items** | `ch14`, `vol5_v3` | 24 multi-hop reasoning, long-context, spoken tool-calling, and full-duplex turn benchmarks with `Q-21`–`Q-44` diagnostics |
| [`34_benchmarks-tracks-6-7-hardcases.md`](../../../../chapters_en/34_benchmarks-tracks-6-7-hardcases.md)<br>Ch. 34: Tracks 6–7 & Hard Cases | [`ex34_benchmarks-tracks-6-7-hardcases.md`](../../../../exercises_en/ex34_benchmarks-tracks-6-7-hardcases.md) | `E34-01`–`E34-10`<br>**10 items** | `ch14`, `vol5_v3` | 20 safety/spoof & TTS/Codec/SE benchmarks, `HC-01`–`HC-05` zero-fabrication protocol, `Case-07` 7-step selection loop |

<a name="sec-2-4"></a>

### 2.4 Vol. 6 Electives, Vol. 7 Appendices and 16 Capstones (`ex35`–`ex38`: 40 Exercises + `capstones.md`: 16 Capstones)

| v3.0 Chapter File & Topic | Standalone Workbook (`exercises_en/`) | Active IDs & Count | Backing Package(s) | Core Numerical & Mechanistic Checks |
| :--- | :--- | :---: | :--- | :--- |
| [`35_elective-modern-acoustic-generation.md`](../../../../chapters_en/35_elective-modern-acoustic-generation.md)<br>Ch. 35: Modern Acoustic Generation | [`ex35_elective-modern-acoustic-generation.md`](../../../../exercises_en/ex35_elective-modern-acoustic-generation.md) | `E35-01`–`E35-12`<br>**12 items** | `ch06`, `ch16`, `vol6_v3` | Hybrid streaming TTS, OT-CFM solvers & Sway/Dual-CFG (`G39`), $\sigma$-VAE continuous latents, masked diffusion, VRPO |
| [`36_elective-music-sfx-av-separation.md`](../../../../chapters_en/36_elective-music-sfx-av-separation.md)<br>Ch. 36: Music, SFX, AV & Separation | [`ex36_elective-music-sfx-av-separation.md`](../../../../exercises_en/ex36_elective-music-sfx-av-separation.md) | `E36-01`–`E36-11`<br>**11 items** | `ch08` | AdaLN-Zero & $v$-prediction, beat drift variance, V2A cross-correlation lag, JAVG joint diffusion, SAM Audio 464d separation |
| [`37_elective-spatial-arrays-avatars-embodied.md`](../../../../chapters_en/37_elective-spatial-arrays-avatars-embodied.md)<br>Ch. 37: Spatial Arrays, Avatars & E-Stop | [`ex37_elective-spatial-arrays-avatars-embodied.md`](../../../../exercises_en/ex37_elective-spatial-arrays-avatars-embodied.md) | `E37-01`–`E37-11`<br>**11 items** | `ch15`, `ch18`, `vol6_v3` | GCC-PHAT/MVDR/FOA $\mathrm{SO}(3)$ (`G40`), `< 5 ms` hearing-aid comb wall, 24 kHz×30 fps lip-sync, VoiceGuard E-stop (210 ms median in 20 prototype trials) |
| [`38_appendix-symbols-math.md`](../../../../chapters_en/38_appendix-symbols-math.md)<br>App. A (Reference): Notation & Axes | 15 numerical trap checks (inside App. A) | Reference cards<br>(compat `appendix_a`) | `appendix_a` | 15 verified cross-repo numerical traps: Softmax overflow, Log-Mel floor, HTK/Slaney, even-FSQ pre-shift, `(B,Q,T)` swap, hop RTF |
| [`39_appendix-triage-and-review.md`](../../../../chapters_en/39_appendix-triage-and-review.md)<br>App. B (Reference): Triage & Review | 8 on-call triage cards (`C01`–`C08`) | Triage `C01`–`C08`<br>(`omni_lab.py run C05`) | `appendix_b` | Six-level Voice Agent fault triage tree (L1–L6 upstream-physics-first), 8 failure cheat sheets, 4-step protocol, 30-item review |
| [`40_appendix-advanced-math.md`](../../../../chapters_en/40_appendix-advanced-math.md)<br>App. C (Proofs): Gate-3 Math Toolbox | [`ex38_appendix-advanced-math.md`](../../../../exercises_en/ex38_appendix-advanced-math.md) | `E38-01`–`E38-06`<br>**6 items** | `appendix_c` | DPO partition cancellation, CTMC semigroup, InfoNCE & PSD-safe Bures FAD, FOA Wigner-D, Kingman G/G/1, KKT bit allocation |
| Cross-Volume System Design Capstones<br>Vol. 7 Standalone Anthology (`[T5]`) | [`capstones.md`](../../../../exercises_en/capstones.md) | `CAP-01`–`CAP-16`<br>**16 capstones** | Standalone `100`-pt Rubric<br>(separate from 420 CLI) | Clock drift, dialect ASR, Thinker–Talker VRAM, 16-step duplex, rollback serving, curation/RL, safety compliance, embodied E-stop |

<a name="sec-2-5"></a>

### 2.5 v3.0 Dual-Namespace Registry: 420 Active CLI Exercises, 38 Workbooks, 6 Fast Extension Suites and `G01–G40` Kernels (`[A-Source Verified]`)

Without breaking any of the 23 legacy packages or 36 chapter kernels above, v3.0 introduces a three-layer decoupled dual-namespace ledger in [`schema/exercise_registry_v3.json`](../../../../schema/exercise_registry_v3.json). Across **38 standalone exercise workbooks** (`ex01`–`ex38`), the active textbook canon contains **420 CLI exercises** (`256` mapped legacy specs plus `164` new `v3.0` specs), while `82` retired specs (`78` archived textbook items plus `4` CLI-only extensions) remain runnable in read-only archival compatibility mode under exact spec conservation:

$$
N_{\mathrm{spec}} = N_{\mathrm{active}} + N_{\mathrm{arch}} = (N_{\mathrm{leg}} + N_{\mathrm{ext}}) + N_{\mathrm{arch}} = (256 + 164) + 82 = 502 \tag{H5-1}
$$

In this identity, $N_{\mathrm{spec}} = 502$ denotes total registered physical CLI specifications, $N_{\mathrm{active}} = 420$ denotes active v3.0 textbook exercises, $N_{\mathrm{leg}} = 256$ denotes active legacy package specifications, $N_{\mathrm{ext}} = 164$ denotes new specifications across the six isolated extension suites, and $N_{\mathrm{arch}} = 82$ denotes preserved archived physical specifications. All **164 new `v3.0` exercises** live in six isolated fast packages whose full CPU verification finishes in roughly **`179 ms`**:

| Isolated Extension Suite (`codes/kernels/exercises/`) | Linked v3.0 Volume and Workbooks | New Specs | Linked Standalone Pure-NumPy Kernels (`codes/kernels/g01..g40`) |
| :--- | :--- | :---: | :--- |
| `vol1_v3_exercises.py` | Vol. 1 `Ch01–09` (`ex01`–`ex09`) | `41` | `G01–G17` (STFT COLA, Mel, SRO, YIN, LPC, Wiener, VAD, FastConformer, CTC/RNN-T/TDT, Whisper Seek, TCPGen, alignment, diarization) |
| `vol2_v3_exercises.py` | Vol. 2 `Ch10–16` (`ex10`–`ex16`) | `38` | `G18–G23` (BBPE offset, 3D TMRoPE, MoE modality balance, Gated DeltaNet WY, RoPE decay reinjection and Audio-Zoom, AudioSAE/SARSteer SVD) |
| `vol3_v3_exercises.py` | Vol. 3 `Ch17–22` (`ex17`–`ex22`) | `14` | `G24–G32` (VQ/FSQ, Griffin-Lim, PBFDAF AEC3, 256-state VAP, Moshi 17-stream, xgrammar FSM, Online Softmax, Paged Prefix, MTP) |
| `vol4_v3_exercises.py` | Vol. 4 `Ch23–28` (`ex23`–`ex28`) | `25` | `G33–G37` (`cu_seqlens` varlen packing, LoRA/MoLoRA and `labels=-100`, six RLVR optimizers + KL $k_3$, MGRD/DuplexPO, `min-tDCF`/watermark/McAdams) |
| `vol5_v3_exercises.py` | Vol. 5 `Ch29–34` (`ex29`–`ex34`) | `42` | `G38` (SI-SDR, short-time STOI, ITU-R BS.1770 gated LUFS, anti-deafness probes) plus corpus/benchmark contamination checks |
| `vol6_v3_exercises.py` | Vol. 6 `Ch35–37` (`ex35`–`ex37`) | `4` | `G39–G40` (bimodal OT-CFM Euler/Heun and Sway Sampling, GCC-PHAT sign convention, 2-mic MVDR, FOA $\mathrm{SO}(3)$ rotation) |

All **40 standalone pure-NumPy kernels** (`codes/kernels/g01_stft_cola_ola.py` through `codes/kernels/g40_gcc_phat_mvdr_foa.py`) adhere to zero-GPU determinism and non-circular analytic checks, serving the six fast extension suites, the six `codes/omni_mini/` stations, and `workshops/05_thinker_rl_and_safety/`.

---

<a name="sec-3"></a>

## 3. All 18 Real-Source Deterministic Contrastive Audio Suites (112 WAVs) and `--guide` Audition (`[A-Source Verified]`)

The 18 suites list 112 controlled contrastive WAVs (Chapters 1 and 15, Overview/Quickstart, and Appendices A–C have no separate suite). Every generator follows a **real-source master + deterministic DSP** architecture. Specifically, **108 clips** start from the 18 real recordings and CWRU vibration masters in `assets/audio/real_voice/downloaded/` and apply reproducible quantization, resampling, misalignment, noise, packet loss, or spatial transforms. The remaining **4 clips** are pure physical mechanism probes (2 Nyquist sweeps in Chapter 0 and 2 synthetic cough/wheeze clips in Chapter 20). Compare clips at a low fixed volume and use the signal descriptions when audio is unavailable.

The table below maps all **18 suites / 112 WAVs** by **current chapter**, compatibility directory, script path, and controlled auditory contrast; every single one of the **18/18** generators supports zero-write **`--check`** verification and 3-step **`--guide`** blind-audition cards (also routable via `.venv/bin/python scripts/omni_lab.py audio <chID> --lang en`):

| Current Chapter (Compat Audio Dir) | Clips | Generator & Verification Script (All Support `--check` & `--guide`) | Controlled Auditory Comparison & Key Filenames |
| :--- | :---: | :--- | :--- |
| **Ch. 0** (`ch00/audio/`) | **4** | `ch00/examples/generate_ch00_audio.py` (`--check` / `--guide`) | 16 kHz clean physical sweep vs. 4 kHz aliasing fold; real Mandarin female speech (`zh_female_clean.wav`) 16-bit vs. 4-bit uniform PCM quantization noise |
| **Ch. 2** (`ch02/audio/`) | **6** | `ch02/examples/generate_ch02_audio.py` (`--check` / `--guide`) | Real Mandarin female dry speech (`zh_female_clean.wav`), STFT COLA exact reconstruction, 40-bin vs. 8-bin Mel inversion, 50 Hz vs. 12.5 Hz stride compression |
| **Ch. 3** (`ch03/audio/`) | **8** | `ch03/examples/generate_ch03_audio.py` (`--check` / `--guide`) | Real English female reference (`en_female_clean.wav`) vs. RVQ `Q=1/2/4` (50–200 bps, reconstructed with reference phase and controlled phase jitter), 3-level vs. 8-level FSQ grid, hard-cut clicks vs. OLA |
| **Ch. 6** (compat `ch04/audio/`) | **2** | `ch04/examples/generate_ch04_audio.py` (`--check` / `--guide`) | **Real two-speaker multi-stream alignment contrast** (`zh_female_clean.wav` + `zh_male_clean.wav`): `ch04_multistream_aligned.wav` (`q=1` & `q=2..8` 0 ms fused) vs. `ch04_multistream_misaligned.wav` (`+80 ms` 1-Mimi-frame shift causing double-echo metallic smearing) |
| **Ch. 4** (compat `ch05/audio/`) | **6** | `ch05/examples/generate_ch05_audio.py` (`--check` / `--guide`) | Real English male speech (`en_male_clean.wav`), mixed with real restaurant babble (`env_cafe_babble_real.wav`) at 5 dB full-clip SNR, silence hallucination trigger, real speakers A/B reference, and double-talk overlap mix |
| **Ch. 5** (compat `ch06/audio/`) | **6** | `ch06/examples/generate_ch06_audio.py` (`--check` / `--guide`) | Real English neutral (`en_female_clean.wav`), expressive fast (`en_expressive_fast.wav`), and calm slow (`en_calm_slow.wav`) prosody contrasts; CFG `w=1` under-guided, `w=3` balanced, and `w=8` formant overshoot |
| **Ch. 7** (`ch07/audio/`) | **6** | `ch07/examples/generate_ch07_audio.py` (`--check` / `--guide`) | Real high-arousal excited, calm low-arousal, and hesitant English paralinguistics; real siren+voice and real rain+piano polyphonic scenes (shared 0.55 export gain, no per-clip peak matching); temporal order `A->B` vs. `B->A` |
| **Ch. 8** (`ch08/audio/`) | **6** | `ch08/examples/generate_ch08_audio.py` (`--check` / `--guide`) | Real Bach piano harmonic target (`music_harmonic_real.wav`) + real ceramic djembe percussion residual (`music_percussion_real.wav`) → mixture → SAM Audio separated target; AV in-sync vs. 120 ms lag |
| **Ch. 11** (compat `ch09/audio/`) | **4** | `ch09/examples/generate_ch09_audio.py` (`--check` / `--guide`) | **Real-source degradation contrast** (deterministic DSP, no multi-generation model retraining). `ch09_wild_noisy_bgm_clipped.wav` (real Mandarin female + real cafe babble, piano, 60 Hz hum, and hard clipping: `-2.2 dB` SNR, `0.92%` clipping, 1.02 s trailing background) vs. `ch09_emilia_cleaned_speech.wav` (1.92 s clean ref); `ch09_collapse_gen0_natural_prosody.wav` (real English speech, $f_0$ std 44.15 Hz) vs. `ch09_collapse_gen8_monotone.wav` (8 passes of low-pass, compression, and STFT smearing: $f_0$ std 0.79 Hz, variance down 99.97%) |
| **Ch. 12–13** (compat `ch10/audio/`) | **4** | `ch10/examples/generate_ch10_audio.py` (`--check` / `--guide`) | **Real-source perturbation contrast** (controlled DSP, not a direct comparison of training algorithms). `ch10_wer_reward_hacking_robotic.wav` (time-stretched flattened Mandarin female 3.20 s + 240 ms mechanical pauses, $f_0$ std 16.90 Hz) vs. `ch10_prosody_kl_guarded_natural.wav` (2.20 s natural prosody, $f_0$ std 54.69 Hz); `ch10_grpo_collapse_high_temp_jitter.wav` (real English speech with 40 ms frame jitter + two 64 ms stutter repeats, frame-to-frame $f_0$ jump RMS 105.04 Hz) vs. `ch10_gspo_aligned_smooth_speech.wav` (99.89 Hz smooth control) |
| **Ch. 9** (compat `ch11/audio/`) | **10** | `ch11/examples/generate_ch11_audio.py` (`--check` / `--guide`) | Real bilingual multi-speaker stereo dialogue: 200 ms smooth handoff vs. 1200 ms sluggish VAD, hesitation cut vs. EOT hold, backchannel continue vs. false stop, barge-in yield, echo loop vs. AEC, 440 Hz prefill |
| **Ch. 10** (compat `ch12/audio/`) | **6** | `ch12/examples/generate_ch12_audio.py` (`--check` / `--guide`) | Real Mandarin 16 kHz wideband speech, 5% packet-loss zero-fill vs. linear PLC, Bluetooth HFP CVSD 8 kHz, PSTN G.711 3.4 kHz cutoff, and AEC echo leak |
| **Ch. 14** (compat `ch13/audio/`) | **8** | `ch13/examples/generate_ch13_audio.py` (`--check` / `--guide`) | FP32 real speech references (`en_female_clean.wav` / `zh_female_clean.wav`), mixed precision (INT8+FP32 tail) vs. all-INT4 vocoder buzz, W4A8 vs. W4A4 fricative loss, 16-step ODE vs. 2-step Euler collapse vs. 2-step MeanFlow |
| **Ch. 18** (compat `ch15/audio/`) | **8** | `ch15/examples/generate_ch15_audio.py` (`--check` / `--guide`) | Noisy reverberant real Mandarin female input (`zh_female_clean.wav` + `env_cafe_babble_real.wav`), aggressive musical noise, observation-addition balance, dry reference, FOA $\pm 45^\circ$ binaural vs. mono collapse, 12 ms vs. 2 ms hearing-aid comb |
| **Ch. 17** (compat `ch16/audio/`) | **6** | `ch16/examples/generate_ch16_audio.py` (`--check` / `--guide`) | Real English male reference (`en_male_clean.wav`), low-bitrate 12.5 Hz coarse quantization collapse, continuous AR drift without $\sigma$-VAE vs. stable $\sigma$-VAE, 2-step vs. 8-step parallel discrete unmasking |
| **Ch. 16** (compat `ch17/audio/`) | **8** | `ch17/examples/generate_ch17_audio.py` (`--check` / `--guide`) | Real female reference (`en_female_clean.wav`), real male partial splice tamper (`PartialSpoof`), high-freq adversarial perturbation, ambient prompt injection, waveform watermark clean vs. washed by RVQ vs. latent survival, McAdams anonymization |
| **Ch. 19** (compat `ch18/audio/`) | **4** | `ch18/examples/generate_ch18_audio.py` (`--check` / `--guide`) | Real Mandarin male lip-sync anchor vs. 120 ms lag, real CWRU bearing contact/fault acoustics, VoiceGuard emergency stop in shop noise |
| **Ch. 20** (compat `ch19/audio/`; tone theory in Ch. 3 §3.3.4) | **10** | `ch19/examples/generate_ch19_audio.py` (`--check` / `--guide`) | Real Mandarin four-tone recording (`zh_four_tones.wav`) clear vs. flattened-$f_0$ tone collapse, real-speech stuttering block and dysarthria, respiratory sounds, real wild nightingale song (`bio_birdsong_real.wav`) preserving 4–8 kHz highs vs. 8 kHz aliasing, and real CWRU healthy bearing (`97.mat`) vs. outer-race fault BPFO impulses (`135.mat`, measured envelope peak 107.75 Hz matching theoretical BPFO 107.3 Hz) |

> **Listening Safety & Blind-Audition Tip**: Lower device volume and disable OS loudness normalization before auditioning clips. Wear headphones for stereo or binaural suites (Ch. 9 `ch11`, Ch. 18 `ch15`); every file within a comparison group shares one explicit export gain so loudness shifts reflect physical mechanisms rather than player auto-gain.

<a name="sec-3-1"></a>

### 3.1 Parameterized Tweak-and-Listen Workbench (Bitrate, Quantization, Noise, Loss and Reverb/Array)

All **18/18** audio generators now support **`--guide --lang {zh,en}`** bilingual walkthroughs (`--lang en` strictly emits **0 CJK characters**). In addition, six core generators expose **`--custom-*`** tweak-and-listen flags that export shared-gain baseline/tweaked A/B 16 kHz PCM16 WAVs, a verified `MANIFEST.json` (`sha256` and `bytes`, **zero fabricated `mos` keys**), and an offline zero-CDN `index.html` player (no `autoplay`, visible `.vol-warn` banner) to `/tmp/omni_custom_audio/<ch>` **without touching the 112 canonical WAVs**:

| Current Chapter (Compat Dir) | Generator `--custom-*` Flags | Example Tweak-and-Listen Command (Writes to `/tmp/omni_custom_audio/<ch>`) |
| :--- | :--- | :--- |
| **Ch. 0** (`ch00`) | `--custom-sr`, `--custom-bits`, `--custom-out` | `.venv/bin/python -m codes.chapters.ch00.examples.generate_ch00_audio --custom-sr 4000 --custom-bits 4 --custom-out /tmp/omni_custom_audio/ch00` |
| **Ch. 3** (`ch03`) | `--custom-q`, `--custom-fsq-levels`, `--custom-overlap-ms`, `--custom-out` | `.venv/bin/python -m codes.chapters.ch03.examples.generate_ch03_audio --custom-q 2 --custom-fsq-levels 4 --custom-overlap-ms 0 --custom-out /tmp/omni_custom_audio/ch03` |
| **Ch. 4** (`ch05`) | `--custom-snr-db`, `--custom-sir-db`, `--custom-out` | `.venv/bin/python -m codes.chapters.ch05.examples.generate_ch05_audio --custom-snr-db 0 --custom-sir-db -3 --custom-out /tmp/omni_custom_audio/ch05` |
| **Ch. 10** (`ch12`) | `--custom-loss-rate`, `--custom-burst-prob`, `--custom-out` | `.venv/bin/python -m codes.chapters.ch12.examples.generate_ch12_audio --custom-loss-rate 0.15 --custom-burst-prob 0.5 --custom-out /tmp/omni_custom_audio/ch12` |
| **Ch. 14** (`ch13`) | `--custom-vocoder-bits`, `--custom-ode-steps`, `--custom-out` | `.venv/bin/python -m codes.chapters.ch13.examples.generate_ch13_audio --custom-vocoder-bits 4 --custom-ode-steps 2 --custom-out /tmp/omni_custom_audio/ch13` |
| **Ch. 18** (`ch15`) | `--custom-rt60`, `--custom-oa-alpha`, `--custom-azimuth-deg`, `--custom-comb-ms`, `--custom-out` | `.venv/bin/python -m codes.chapters.ch15.examples.generate_ch15_audio --custom-rt60 0.6 --custom-oa-alpha 0.3 --custom-azimuth-deg -60 --custom-comb-ms 10 --custom-out /tmp/omni_custom_audio/ch15` |

Out-of-range values or pointing `--custom-out` at a canonical `audio/` directory are refused with exit code `2`, leaving canonical manifests untouched.

---

<a name="sec-4"></a>

## 4. Bundled Audio Library: 162 WAVs (Audio Pack v2, Masters, Excerpts, Suites) and 120 Shared-Gain Opus Clips (`[A-Source Verified]`)

> **Inventory Boundary**: The repository manages four independently verified audio tiers totaling **162 bundled WAVs plus 120 shared-gain Opus real-speech clips** without cross-overwrites (see [listening protocol](../../../../docs/audio-listening.md#english) and [`THIRD_PARTY_EN.md`](../THIRD_PARTY_EN.md)):
>
> 1. **Audio Pack v2 ([`assets/audio/v2/`](../../../../assets/audio/v2/README_EN.md), [`MANIFEST_V2.json`](../../../../assets/audio/v2/MANIFEST_V2.json), 37 indexed 16 kHz PCM16 WAVs)**: Combines **23 newly generated WAVs** with **14 read-only reused real public masters**. New files cover 5 strictly `3.200 s` Hero Clip dual-track assets (`hero/`) and 18 scene clips (`scenes/`: bilingual sarcasm, 4-emotion contrasts, stereo duplex turns, dense fricatives, factory E-stop, 120 BPM drums, and `0/+120 ms` AV sync). All entries carry three-tier provenance (`14` `real_public_archive`, `4` `real_derived_dsp`, `19` `controlled_tts_demo` explicitly marked synthetic), `-18.0 ± 1.5 dBFS` shared gain, and permissive licenses. Verify offline via `.venv/bin/python scripts/build_audio_pack_v2.py --check` and `.venv/bin/python scripts/audit_audio_v2.py`.
> 2. **18 Bundled Real-Audio Master Clips (`assets/audio/real_voice/downloaded/`, 2,324,312 bytes / 2.22 MiB)**: Uniform 16 kHz mono 16-bit PCM WAV. **10 Mandarin & English speech masters** ([`speech_sources.json`](../../../../assets/audio/real_voice/downloaded/speech_sources.json), 1.24 MiB) include 9 LibriVox Public Domain Mark 1.0 clips and 1 Wikimedia Commons CC BY 3.0 Mandarin four-tone clip. **8 real non-speech masters** ([`scene_sources.json`](../../../../assets/audio/real_voice/downloaded/scene_sources.json), 0.98 MiB) cover ESC-50/Freesound CC0 rain and siren, restaurant ambience, Bach piano, djembe, wild nightingale, and 3:1 downsampled CWRU bearing vibrations. Full provenance and SHA-256 digests live in [`THIRD_PARTY_EN.md`](../THIRD_PARTY_EN.md).
> 3. **9 Standalone LibriVox Excerpts (`assets/audio/real_voice/`, 693,690 bytes / 0.66 MiB)**: [`MANIFEST.json`](../../../../assets/audio/real_voice/MANIFEST.json) indexes 9 Public Domain Mark 1.0 2.4 s clips from `sestinas_1808_librivox`, verified separately from the 112 chapter WAVs, 18 masters, and Audio Pack v2 (112 + 18 + 9 + 23 = **162 bundled WAVs**).
> 4. **120 Shared-Gain Opus Real-Speech Clips ([`assets/audio/real_bench/MANIFEST_REAL.json`](../../../../assets/audio/real_bench/MANIFEST_REAL.json), 2,327,089 bytes / 2.22 MiB)**: Built for real-audio benchmarking, hard-case dissection, and web listening rooms, this library organizes **120 `48 kHz` `ogg/opus` clips across 20 groups** (`24–64 kbps`: 61 at `24 kbps`, 44 at `32 kbps`, 4 at `48 kbps`, and 11 at `64 kbps`). Its contract enforces `target_rms_dbfs = -18.0`, `max_peak_linear = 0.85`, and `shared_export_gain_per_group = true`, preventing per-clip peak matching. Every clip records 12 provenance fields and a SHA-256 hash sourced from Public Domain LibriVox, CC0, CC-BY, and CWRU public academic masters with deterministic DSP variants and zero NC taint.

Beyond these 18 bundled master clips and 9 standalone excerpts, any future expansion of the planned 16 real short speech anchors specified in Chapter 15 (`§15.1.2`, excluded from current asset totals) must satisfy six hard admission gates before merge. Each 2–4 s anchor targets clean read speech, Mandarin tones, code-switching, noise, backchannels, or mild reverb:

1. **License allowlist**: Sources must be **CC0 1.0** (e.g., Mozilla Common Voice public-domain subset) or **CC-BY-4.0** (e.g., LibriSpeech, FLEURS, or explicitly CC-BY AISHELL-3/VoxPopuli clips). Never admit **CC-BY-NC** corpora (Emilia, WenetSpeech, Expresso) or gated/paid collections (Fisher, Switchboard, IEMOCAP, CANDOR).
2. **Duration & size cap**: Trim strictly to 2–4 s instructional excerpts encoded as mono 16 kHz or 24 kHz PCM16; never bundle full recordings.
3. **Preserve upstream license**: Retain original license text and full attribution verbatim in [`THIRD_PARTY_EN.md`](../THIRD_PARTY_EN.md); never relicense third-party audio under MIT or CC BY-NC-SA 4.0.
4. **Six-field provenance lock**: Register `source download URL`, `exact license ID`, `crop window (start_s, end_s)`, `WAV SHA-256`, `complete author/corpus attribution`, and `linked chapter & comparison target` in both `MANIFEST.json` and `THIRD_PARTY_EN.md`.
5. **Shared gain & no hidden mastering**: Whenever real anchors appear alongside denoised, quantized, or codec-processed clips, apply the same shared export gain with zero covert loudness maximizing.
6. **Read-only integrity checks**: Once locked into `MANIFEST.json`, quality gates check disk bytes against recorded hashes to block accidental overwrites or re-encoding drift.

---

<a name="sec-5"></a>

## 5. 18 Offline Browser HTML Files (14 Active Tools + 4 Fused Redirect Shells) and Verification Guide (`[A-Source Verified]` / `[C-Isolated GPU Recipe]`)

`assets/readme/lab/` ships **18** zero-build, zero-CDN bilingual offline browser HTML files sharing `lab_core.css` and `lab_core.js` in the same directory. Of these, **14 are active interactive tools**: **6 full browser labs (`lab01`–`lab06`, §5.1)**—1 WebAudio `AudioContext` lab, 4 PCM16 WAV-Blob labs, and 1 visual Canvas lab (`lab02`)—plus **8 active real-kernel chapter micro-simulators (`sim01`, `sim04`, `sim09`, `sim12`, `sim13`, `sim16`, `sim17`, `sim21`)**. The remaining **4 files are fused redirect shells (`sim02`→`sim01`, `sim14`→`lab03`, `sim18`→`lab04`, `sim19`→`lab06`)**, all cataloged in §5.3.

All 18 interactive tools share four engineering guarantees: accessible high-contrast light/dark styling, live `?lang=zh|en` and in-page language switching over `file://`, autoplay disabled with locked shared export gain and volume notices across all 9 audio-enabled tools (Labs 1, 3, 4, 5, 6 and Sims 01, 02, 13, 16), and at least one single-click **"Critical Counterexample"** toggle. Among the 6 full labs, **Lab 5** organizes the four audio-RL algorithms into **4 focused tabs**, and **Lab 6** splits Chapter 14 heterogeneous quantization VRAM (`6A`) from Chapter 18 FOA spatial acoustics (`6B`) across **2 focused tabs** to prevent cognitive overload.

<a name="sec-5-1"></a>

### 5.1 Complete Matrix of 6 Browser Labs and Critical Counterexamples

| ID & File Path | Level & Tab Layout | Linked Chapters | Shipped Interactive Controls & Visual Canvases | One-Click "Critical Counterexample" Toggle | Cross-Checked Python Kernel |
| :--- | :---: | :---: | :--- | :--- | :--- |
| **Lab 1**<br>[`lab01_mel_rvq_codec.html`](../../../../assets/readme/lab/lab01_mel_rvq_codec.html?lang=en) | `★ Beginner Essential`<br>Single page | `00a`, Ch. 2, 3, 20 | `PCM / Q=1 / Q=2 / Q=4 / Q=8` switches + `toneToggle` Mandarin four-tone checkbox; local 16 kHz WAV playback (fixed gain `0.28`); $f_0$/$F_1$ quantization canvas & bitrate/SNR readouts | **Mandarin four-tone contour**: at `Q=1 (75 bps)`, smooth rising/falling pitch contours flatten into 2 coarse steps (`F0=26.9%`), collapsing lexical tones | `ch02/core/stft_mel.py`<br>`ch03/core/vq_rvq_fsq.py`<br>`ch19/core/tonal_clinical_bio_toy.py` |
| **Lab 2**<br>[`lab02_delay_pattern_tmrope.html`](../../../../assets/readme/lab/lab02_delay_pattern_tmrope.html?lang=en) | `★★ Architecture`<br>Single page (visual) | Ch. 6 | `Flatten / Parallel / MusicGen Delay / Moshi RQ-Depth / Qwen2.5 TMRoPE (40ms) / Qwen3 TM-RoPE (80ms)` 6 modes + duration presets (`30 s / 120 s / 600 s`) + Step/Play; $T \times Q$ causal-cone grid & `40 ms / 80 ms` clock canvas (visual-only, no audio) | **10-min Flatten blowup**: flattening 75 Hz × 8 codebooks over 600 s explodes to 360,000 steps (175.8 GiB MHA KV cache; 20× length, 400× attention FLOPs vs. 30 s) | `ch04/core/delay_pattern.py`<br>`ch04/core/rope_tmrope.py` |
| **Lab 3**<br>[`lab03_flow_matching_ode.html`](../../../../assets/readme/lab/lab03_flow_matching_ode.html?lang=en) | `★★ Architecture`<br>Single page | Ch. 5, 8, with few-step distillation in Ch. 14 | `OT-CFM / VP-SDE / 2-step MeanFlow` modes + NFE slider (`1–32`) + CFG slider (`1.0–8.0`) + Oracle toggle; 2D $(F_1, F_2)$ formant trajectory & spectrum canvases + fixed-gain (`0.24`) vowel audio | **Dual counterexamples**: A. **CFG $w_{\mathrm{cfg}}=8.0$ overshoot** triggers harsh metallic clipping (`clip=42.0%`); B. **2-step naive Euler** collapses on curved diffusion (compare 2-step MeanFlow) | `ch08/core/flow_matching_dit.py`<br>`ch13/core/consistency_pruning_toy.py` |
| **Lab 4**<br>[`lab04_duplex_latency_bargein.html`](../../../../assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en) | `★ Beginner Essential`<br>Single page | `00a`, Ch. 9, 10 | `Cascade (1150 ms)` vs. `Native Full-Duplex (320 ms)` switch + Send / Barge-In / Reset + `cafeToggle`; five-state FSM readout, V2V waterfall (200 ms human gap), and rollback event log | **Cafe-noise backchannel false cutoff**: user says "uh-huh / yeah" in cafe noise; cascaded energy VAD fires `false_barge_in` and truncates 620 ms, while native full-duplex holds `DUAL` smoothly | `ch11/core/duplex_state_machine.py`<br>`ch11/core/vad_eot_hangover.py`<br>`ch12/core/latency_simulator.py` |
| **Lab 5**<br>[`lab05_grpo_diffro_alignment.html`](../../../../assets/readme/lab/lab05_grpo_diffro_alignment.html?lang=en) | `★★★ Deep Dive`<br>**4 Focused Tabs** | Ch. 13, App. C | **Tab 1** WER, simulated naturalness and DuplexPO masking · **Tab 2** GRPO zero variance · **Tab 3** GSPO and GRPO routing stability · **Tab 4** DiffRO temperature and straight-through variance | A. Tied rewards give zero advantages. B. Proxy WER falls while synthesized pitch flattens. Masking affects local derivatives. Shared weights can still affect outside positions. Simulated reasoning scores are separate from Table 4. | `ch10/core/grpo_dpo_diffro_toy.py` |
| **Lab 6**<br>[`lab06_quantization_vram_spatial.html`](../../../../assets/readme/lab/lab06_quantization_vram_spatial.html?lang=en) | `★★★ Serving Deep Dive`<br>**2 Focused Tabs (`6A / 6B`)** | Ch. 14, 18, App. C | **`6A / 6B` split tabs**: **`6A` (Ch. 14)** 7B / 30B-A3B per-subsystem precision & H100 VRAM concurrency calculator + activation kurtosis slider; **`6B` (Ch. 18)** draggable 2D azimuth compass, AmbiX FOA active intensity, and binaural stereo playback | A. At 50k steps, T-Mimi Table 2 gives PESQ-WB of 2.99 for mixed precision, 2.74 for all INT8 and 2.32 for all INT4. The page synthesizes the buzz. B. Mono downmix removes active intensity. | `ch13/core/kv_cache_vram.py`<br>`ch13/core/hetero_quantization.py`<br>`ch15/core/spatial_foa_bridge.py` |

<a name="sec-5-2"></a>

### 5.2 Automated Verification Contract and Node.js ↔ Python Parity (`[A-Source Verified]`)

All **6 browser labs (`lab01`–`lab06`)** isolate pure math and DSP inside a `<script id="lab-model">` block exporting **`Lab1`–`Lab6`**. The zero-dependency Node.js verifier [`assets/readme/lab/export-labs.mjs`](../../../../assets/readme/lab/export-labs.mjs) executes every model inside a `vm.Context` sandbox to enforce three gates:

1. **Offline & audio-safety policy**: Asserts zero external CDN links, zero autoplay or init-time audio calls, and visible volume-safety notices with fixed shared export gain across all five audio labs;
2. **Numerical and acoustic checks.** The script checks preset SNR, delay schedules, KV memory, estimated CFG clipping, interruption states, tied GRPO rewards and GSPO variance. It also verifies simulated naturalness, local masked derivatives, T-Mimi Table 2 metrics at 50k steps and FOA mono downmixing.
3. **Zero-CJK `?lang=en` bilingual check**: Traverses every mode and counterexample under `?lang=en`, asserting **0 stray CJK characters** across `document.title`, `aria-label`s, DOM text/HTML, and every Canvas `fillText`/`strokeText` call.

```bash
# 1. Node VM contract verifier (offline/switcher/?lang=en 0-CJK across all 18 tools + deterministic math/WAV invariants on 6 labs)
node assets/readme/lab/export-labs.mjs --check --verbose
# 2. Headless Chrome/Chromium CDP integration check (390/1366 live rendering & interactions across all 18 tools, zero npm deps)
node assets/readme/lab/check-labs-browser.mjs
```

The two scripts have complementary scopes. `export-labs.mjs` checks offline/no-CDN policy, the tool switcher, and `?lang=en` zero-CJK across **all 18 interactive tools**, plus deterministic math and WAV invariants for the **6 full labs (`lab01`–`lab06`)**. [`assets/readme/lab/check-labs-browser.mjs`](../../../../assets/readme/lab/check-labs-browser.mjs) verifies live Canvas/SVG rendering, zero horizontal overflow at 390/1366 px, audio safety notices, and interactive round trips inside headless Chrome/Chromium.

To run a standalone Node.js ↔ Python cross-check on one pure math kernel, extract `Lab2` from `<script id="lab-model">` and assert exact parity against `generalized_delay_schedule` in `ch04/core/delay_pattern.py`:

```bash
# Extract Lab2 metrics in Node.js and verify exact parity in .venv/bin/python
node --input-type=module -e '
import fs from "node:fs";
import vm from "node:vm";
const html = fs.readFileSync("assets/readme/lab/lab02_delay_pattern_tmrope.html", "utf8");
const m = html.match(/<script[^>]*id=["\x27]lab-model["\x27][^>]*>([\s\S]*?)<\/script>/);
if (!m) throw new Error("Missing <script id=lab-model>");
const ctx = vm.createContext({ Math, Float64Array, Int32Array, Uint8Array, ArrayBuffer, DataView });
vm.runInContext(`${m[1]}; globalThis.__MODEL = Lab2;`, ctx);
const res = {
  delay_30s: ctx.__MODEL.computeMetrics("delay", 30, false),
  tiny: ctx.__MODEL.delayGrid(2, 3),
  grid: ctx.__MODEL.delayGrid(375, 8),
  steps_375_8: ctx.__MODEL.delayScheduleSteps(375, 8),
};
console.log(JSON.stringify(res));
' | .venv/bin/python -c '
import json, sys
from codes.chapters.ch04.core.delay_pattern import generalized_delay_schedule, make_delay_offsets
js = json.load(sys.stdin)
grid = generalized_delay_schedule(375, make_delay_offsets(8, mode="delay"))
assert js["steps_375_8"] == js["delay_30s"]["steps"] == grid.shape[0] == 382
tiny = [[0,-1,-1], [1,0,-1], [-1,1,0], [-1,-1,1]]
assert js["tiny"] == tiny == generalized_delay_schedule(2, [0,1,2]).tolist()
assert js["grid"] == grid.tolist()
print("Node Lab2 <-> Python generalized_delay_schedule parity OK:", grid.shape)
'
```

<a name="sec-5-3"></a>

### 5.3 Eight Active Chapter Micro-Simulators and Four Fused Redirect Shells (18 Offline Browser HTML Files Total, `[A-Source Verified]`)

Complementing the 6 full browser labs above, `assets/readme/lab/` ships **8 active lightweight real-kernel chapter micro-simulators** and **4 backward-compatible fused redirect shells** (`sim02/14/18/19`, redirecting automatically to the matching focused tab inside the consolidated labs or micro-simulators), making **18 offline browser HTML files** in total. Every tool runs completely offline in pure HTML/Canvas/JavaScript with zero external CDN dependencies and exposes live bilingual `?lang=en` switching:

| ID & File Path | Linked Chapters | Core Interactive Real-Kernel Mechanics & Counterexamples |
| :--- | :---: | :--- |
| **Sim-01**<br>[`sim01_math_sampling_stft_rope.html`](../../../../assets/readme/lab/sim01_math_sampling_stft_rope.html?lang=en) | Ch. 0 / `V1 Ch02` | Real-FFT Nyquist aliasing fold, STFT window-length time-frequency trade-off, and 2D complex-plane RoPE rotation |
| **Sim-02 (Fused Redirect Shell → `Sim-01`)**<br>[`sim02_frontend_mel_rf.html`](../../../../assets/readme/lab/sim02_frontend_mel_rf.html?lang=en) | Ch. 2 / `V1 Ch02,04` | Redirects to the `mel_rf` tab in `Sim-01`: HTK vs. Slaney Mel filterbank gain tilt and causal dilated 1D convolution receptive-field growth |
| **Sim-04**<br>[`sim04_ctc_rnnt_lattice.html`](../../../../assets/readme/lab/sim04_ctc_rnnt_lattice.html?lang=en) | Ch. 4 / `V1 Ch06` | CTC blank-path collapse and 2D RNN-T / TDT lattice dynamic programming transitions |
| **Sim-09**<br>[`sim09_data_mix_replay.html`](../../../../assets/readme/lab/sim09_data_mix_replay.html?lang=en) | Ch. 11–12 / `V4 Ch23–24` | Multi-domain temperature mixing, text-replay anti-forgetting ODE, and long-utterance DPO vs. SimPO sign flip |
| **Sim-12**<br>[`sim12_wer_cer_mer_diff.html`](../../../../assets/readme/lab/sim12_wer_cer_mer_diff.html?lang=en) | Ch. 15 / `V5 Ch31` | True Levenshtein edit-distance diff exposing code-switched Mandarin-English WER/CER/MER normalizer traps |
| **Sim-13**<br>[`sim13_watermark_privacy.html`](../../../../assets/readme/lab/sim13_watermark_privacy.html?lang=en) | Ch. 16 / `V4 Ch28` | Three-generation audio watermark BER under codec attacks, McAdams pole-angle warping, and `2026-12-25` global compliance checklist |
| **Sim-14 (Fused Redirect Shell → `Lab 3`)**<br>[`sim14_masked_diffusion_lm.html`](../../../../assets/readme/lab/sim14_masked_diffusion_lm.html?lang=en) | Ch. 17 / `V6 Ch35` | Redirects to the `mdlm` tab in `Lab 3`: absorbing-mask parallel unmasking, $1/\tau$ logit flattening, and $\sigma$-VAE dual-level Shannon band check |
| **Sim-16**<br>[`sim16_av_lipsync_estop.html`](../../../../assets/readme/lab/sim16_av_lipsync_estop.html?lang=en) | Ch. 19 / `V6 Ch37` | ITU-R BT.1359 lip-sync perceptor and embodied robot voice emergency-stop braking clearance calculator |
| **Sim-17**<br>[`sim17_audio_reasoning_sarcasm.html`](../../../../assets/readme/lab/sim17_audio_reasoning_sarcasm.html?lang=en) | Ch. 7 / `V2 Ch11,15` | Paralinguistic sarcasm reasoning tuning $f_0$ contour, pause ratio, and breathiness to contrast Audio-Blind text shortcuts, Audio-CoT inverted scaling, and SARSteer steering |
| **Sim-18 (Fused Redirect Shell → `Lab 4`)**<br>[`sim18_duplex_timeline_microscope.html`](../../../../assets/readme/lab/sim18_duplex_timeline_microscope.html?lang=en) | Ch. 9 / `V3 Ch18–19` | Redirects to the `microscope` tab in `Lab 4`: millisecond-resolution 5-architecture full-duplex timeline microscope comparing cascade VAD, Moshi 12.5 Hz lockstep, MiniCPM-o 4.5 1 Hz TDM, Freeze-Omni/FlexDuo, and PersonaPlex under barge-in and backchannels |
| **Sim-19 (Fused Redirect Shell → `Lab 6`)**<br>[`sim19_serving_rl_step_sandbox.html`](../../../../assets/readme/lab/sim19_serving_rl_step_sandbox.html?lang=en) | Ch. 13–14 / `V3 Ch22` / `V4 Ch25` | Redirects to the `serving` tab in `Lab 6`: end-to-end 200 ms streaming latency budget, outlier-channel INT4/W4A16 quantization collapse vs. mixed-precision protection, and GRPO composite judge sandbox |
| **Sim-21**<br>[`sim21_token_packing_mask_formats.html`](../../../../assets/readme/lab/sim21_token_packing_mask_formats.html?lang=en) | `V4 Ch23–24` | `cu_seqlens` varlen packing block-diagonal mask, `labels=-100` gradient isolation, chat templates, and multimodal audio tensor ledger |

---

<a name="sec-6"></a>

## 6. Maintainer Reference: `io_contracts.py` Safety Contracts and Repo-Wide CI (`[A-Source Verified]`)

> **For Contributors and Reviewers**: Regular learners get every exercise, audio contrast, and browser lab in §1–§5. Run the full verification gates below only when modifying core kernels, regenerating the 169 figures, or adding WAV assets.

<a name="sec-6-1"></a>

### 6.1 Shared Export Gain, Real-Source Loader and Five Iron Laws of `io_contracts.py`

Chapter 0 and compatibility packages `ch02`–`ch06` load real master WAVs under `assets/audio/real_voice/downloaded/` through [`real_audio_loader.py`](../real_audio_loader.py) and record each master path and SHA-256 inside `generator_inputs` of every chapter `MANIFEST.json` via `merge_generator_inputs`. The remaining 12 suites deterministically read the same master directory with Python stdlib `wave` + pure NumPy while [audio_inputs.py](../../audio_inputs.py) tracks local module dependencies. Byte and SHA-256 integrity of all 18 master WAVs is locked in [`speech_sources.json`](../../../../assets/audio/real_voice/downloaded/speech_sources.json), [`scene_sources.json`](../../../../assets/audio/real_voice/downloaded/scene_sources.json), and [`THIRD_PARTY_EN.md`](../THIRD_PARTY_EN.md), while [io_contracts.py](../io_contracts.py) provides filesystem safety checks.

1. **Group gain.** WAVs in a group share an export multiplier. Both Chapter 7 scene mixes use 0.55. Generators apply 20 ms squared-sine fades where needed to limit endpoint jumps.
2. **PCM16 encoding.** Chapter 0 uses `np.rint(scaled * 32768.0)` and clips to `[-32768, 32767]`. The other 17 suites round after scaling by 32767. All write signed little-endian PCM16. Use the appropriate multiplier for byte comparisons.
3. **Safe playback markup**: All HTML `<audio>` players disable autoplay and display a volume safety notice by default.
4. **Six filesystem & JSON contracts in `io_contracts.py`**: `validate_parent_chain` blocks path traversal and symlinks; `validate_asset_directory` enforces exact directory membership; `strict_json_loads` rejects duplicate keys and `NaN`/`Infinity`; `same_metadata` verifies recursive type/value equality; `validate_report_destination` and `write_json_report` publish atomically via same-directory temp files plus `os.replace`.
5. **Read-only checks.** All 18 generators support `--check` to reproduce WAVs in memory and compare manifests and on-disk bytes. Each manifest records SHA-256 digests in `generator_inputs`. Review input changes and update the affected manifest even when the WAV bytes remain identical.

<a name="sec-6-2"></a>

### 6.2 Non-Circular Unit Tests and Portable CI Gate Commands

Unit tests enforce **non-circular verification**: every numerical assertion comes from closed-form analytic formulas (Nyquist folds, theoretical SQNR, 6-path CTC sums), central finite-difference gradient checks (STE, CTC, DPO, SimPO, GRPO, DiffRO relative error `< 1e-6`), or physical conservation laws (Parseval energy, CTMC probability conservation, $\mathrm{SO}(3)$ equivariance)—never from comparing a function to itself.

```bash
# 1. Run all unit tests, all 5 workshops (28 smoke tests), and the Omni-Mini graduation gate
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python scripts/omni_lab.py workshop smoke
.venv/bin/python codes/omni_mini/s06_eval_graduation_gate.py

# 2. Run audio, 99 per-figure JSON reports (across 169 bilingual figures), 18 browser tools, arXiv allowlist, and bilingual CI gates
.venv/bin/python -m codes.chapters.ch00.examples.generate_ch00_audio --check
.venv/bin/python scripts/portable_figure_report_checks.py
node assets/readme/lab/export-labs.mjs --check
# Optional headless Chrome/Chromium CDP smoke test
node assets/readme/lab/check-labs-browser.mjs
.venv/bin/python scripts/verify_arxiv_ids.py --check
.venv/bin/python scripts/language_bars.py --check
.venv/bin/python scripts/style_lint.py --strict --v3-checks
.venv/bin/python scripts/style_lint.py --strict --en --v3-checks
.venv/bin/python scripts/audit_figure_layout.py --lang both --fail-on-error
.venv/bin/python scripts/figure_evidence.py
.venv/bin/python scripts/quality_check.py
.venv/bin/python scripts/quality_check_en.py
.venv/bin/python scripts/run_portable_ci.py
```

---

## Further Navigation

- 15-minute quickstart pipeline and zero-GPU lab roadmap: see [`00a_quickstart.md`](../../../../chapters_en/00a_quickstart.md) and [`fig165`](../../../../figures_en/fig165_concept_quickstart_lab_pipeline.png).
- Advance from zero-GPU exercises to end-to-end production capstones across all five runnable workshops (`workshops/01..05/`, 28 smoke tests): see [Handbook 07: End-to-End Voice Agent, Omni SFT and Thinker Safety Capstone](07_capstone_voice_agent_and_omni_sft.md#sec-1).
- Single-source v3.0 registries for counts, exercises, and manifests: see [`schema/counts_ssot.json`](../../../../schema/counts_ssot.json), [`schema/exercise_registry_v3.json`](../../../../schema/exercise_registry_v3.json), [`scripts/book_manifest.json`](../../../../scripts/book_manifest.json), and [`COVERAGE_EN.md`](../COVERAGE_EN.md); companion maintainer docs live in `docs/figure-evidence.md` and `docs/README.md`, with workspace skills at `.agents/skills/omni-audio-lab-authoring/SKILL.md`, `.agents/skills/omni-figure-pipeline/SKILL.md`, and `.agents/skills/omni-exercises-and-kernels/SKILL.md`.
- Third-party components and 162 WAV + 120 Opus audio provenance: see [`THIRD_PARTY_EN.md`](../THIRD_PARTY_EN.md) and [`assets/audio/real_bench/MANIFEST_REAL.json`](../../../../assets/audio/real_bench/MANIFEST_REAL.json).
- Evaluation red lines, 269 active corpora and benchmarks, 15 flagship benchmark CLI recipes, and four-layer license audit: see [Handbook 06: Evaluation Methodology, Single-Source Leaderboards and Four-Layer License Ledger](06_benchmarks_errata_and_licenses.md#sec-0).
