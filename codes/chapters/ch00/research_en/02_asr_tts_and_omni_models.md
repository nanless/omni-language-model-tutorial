# Handbook 02: ASR, TTS and Omni-Modal Open-Source Inference Analysis (HB-02)

🌐 [简体中文](../research/02_asr_tts_and_omni_models.md) ｜ **English**

> **Beginner Four-Question Orientation Card**
>
> - **When to read**: Read this after v3.0 `Ch04–09` (continuous encoders, SSL, streaming/flagship ASR, alignment/ST, speaker), `Ch12–14` (omni Thinker backbones), and `Ch17`/`Ch35–36` (pluggable output, modern acoustic generation, separation) when running open-source inference on a laptop or GPU.
> - **What you gain**: Run your first faster-than-real-time CPU speech synthesis script, learn streaming caption stabilization, cross-modal projector shapes, and Thinker–Talker contracts, and consult v3.0 flagship Thinker and ASR source/config reference cards.
> - **10-minute minimal path**: Install only Env B (pure CPU) in §1 and run the 20-line `hello_pocket_tts.py` script to measure local `RTF < 1.0`.
> - **What to skip first**: If your focus is fine-tuning or production serving, skip the extended recipes in §4 and jump straight to `HB-03` or `HB-04`.

> **Handbook Scope and v3.0 Chapter Mapping** (Information cutoff: 2026-12-25): In the v3.0 nine-volume architecture, this handbook spans **Vol. 1 [Chapters 4–9](../../../../chapters_en/04_continuous-audio-encoders-alignment.md)** (continuous encoders, SSL, streaming and flagship ASR, alignment/ST, diarization/AVSR), **Vol. 2 [Chapters 10–15](../../../../chapters_en/12_omni-backbone-tmrope-deltanet.md)** (audio understanding, omni backbones and flagship Thinkers, acoustic reasoning), **Vol. 3 [Chapter 17](../../../../chapters_en/17_pluggable-speech-output-codecs.md)** (pluggable speech output), and **Vol. 6 [Chapters 35–36](../../../../chapters_en/35_elective-modern-acoustic-generation.md)** (modern acoustic generation mathematical SSOT, music, SFX, and separation). It progresses in four steps: **20-line CPU Hello-World → streaming ASR, projector, and Thinker–Talker source anatomy → critical flag red-line table → hardware-tiered task recipes plus v3.0 flagship Thinker and ASR reference cards**.
>
> **Evidence Badges and Single Source**: Tagged per [`README.md`](README.md) with **`[A-Source Verified]`**, **`[B-Official Docs & Paper]`**, and **`[C-Isolated GPU Recipe]`**. Complete four-layer license taxonomies, commercial API pricing, and Matrices 1–7 live canonically in the interactive [Ecosystem Dashboard (`ecosystem.html`)](../../../../site_en/ecosystem.html#tab-sota) (rendered from [`reports/snapshots/2026-12.json`](../../../../reports/snapshots/2026-12.json) and [`SOURCES.lock.json`](../SOURCES.lock.json)) and [`06_benchmarks_errata_and_licenses.md`](06_benchmarks_errata_and_licenses.md#sec-0-1) (`HB-06`).
>
> **Handbook Back-Links (v3.0)**: See [Chapters 6–7](../../../../chapters_en/07_flagship-asr-architectures.md) for streaming and flagship ASR, [Chapter 8](../../../../chapters_en/08_asr-engineering-alignment-and-st.md) for alignment and S2ST, [Chapter 9](../../../../chapters_en/09_speaker-diarization-tse-avsr.md) for diarization and AVSR, [Chapters 12–14](../../../../chapters_en/13_omni-thinker-architectures-part1.md) for flagship Thinker architectures and config specimens, and [Chapter 17](../../../../chapters_en/17_pluggable-speech-output-codecs.md) / [Chapter 35](../../../../chapters_en/35_elective-modern-acoustic-generation.md) for pluggable speech output and acoustic generation SSOT.

---

<a name="sec-1"></a>

## 1. 20-Line Runnable Hello-World and Environment Baselines `[Tier 0 CPU]`

You do not need an 80 GiB GPU node for your first open-source speech inference run. With the ~100M-parameter **`Kyutai Pocket TTS`** (Continuous Audio Language Model, CALM, `arXiv:2509.06926`), any ordinary laptop CPU synthesizes natural speech faster than real time and reports the live real-time factor `RTF`.

First create isolated virtual environments outside the repository by hardware backend (never install into the root zero-GPU `.venv`):

```bash
# Env B (Tier 0 CPU / Apple Silicon edge inference, zero CUDA dependencies)
uv venv ~/venvs/omni-asr-edge --python 3.11
source ~/venvs/omni-asr-edge/bin/activate
uv pip install "pocket_tts" "soundfile" "sherpa-onnx" "sounddevice" "fastapi" "uvicorn" "websockets"

# Env A (Tier 1/2 NVIDIA GPU: Granite 5.0 and transformers>=5.16.0 stack)
uv venv ~/venvs/omni-infer-cuda --python 3.11
source ~/venvs/omni-infer-cuda/bin/activate
uv pip install "torch>=2.5" "torchaudio>=2.5" "transformers>=5.16.0" "soundfile" "accelerate"
```

> **Environment Isolation Note**: Following [`HB-00`](README.md) and [`HB-03`](03_training_sft_and_rl_recipes.md#sec-1-2) §1.2, keep Env A strictly for `Granite 5.0` and newer `transformers>=5.16.0` workloads; install `CosyVoice 3`, `F5-TTS`, and `SAM Audio` in separate virtual environments so their older pinned dependencies never collide.

Activate Env B, save the 20-line script below as `hello_pocket_tts.py`, and run it (you can replace `"alba"` with any local 16 kHz reference WAV path for zero-shot voice cloning):

```python
import time
import soundfile as sf
from pocket_tts import TTSModel

t0 = time.perf_counter()
tts_model = TTSModel.load_model()  # ~100M CALM, runs on laptop CPU by default
voice_state = tts_model.get_state_for_audio_prompt("alba")  # Or pass a local reference WAV path

text = "Pocket TTS generates continuous audio faster than real time on a laptop CPU."
t_gen0 = time.perf_counter()
audio = tts_model.generate_audio(voice_state, text)
gen_s = time.perf_counter() - t_gen0

wav_np = audio.squeeze().detach().cpu().numpy()
sr = tts_model.sample_rate
dur_s = len(wav_np) / sr
sf.write("pocket_tts_cpu.wav", wav_np, sr)
print(
    f"[Pocket TTS CPU] shape={tuple(audio.shape)} | sr={sr} Hz | "
    f"dur={dur_s:.2f}s | gen={gen_s:.2f}s | RTF={gen_s / dur_s:.3f} (load={t_gen0 - t0:.1f}s)"
)
```

Expected terminal output (`RTF < 1.0` means generation finishes faster than audio playback duration, satisfying real-time streaming):

```text
[Pocket TTS CPU] shape=(1, 108480) | sr=24000 Hz | dur=4.52s | gen=0.81s | RTF=0.179 (load=2.4s)
```

Once your laptop loop works, pick your next model tier using the memory budget matrix below:

| Hardware Tier & Model | Parameter Scale | Recommended Precision & Backend | Minimum VRAM / RAM Budget | Typical Interactive Role |
| :--- | :---: | :--- | :---: | :--- |
| **Tier 0 · sherpa-onnx Zipformer / Pocket TTS** | ~70M–160M | FP32 / INT8 (CPU or CoreML) | < 1 GiB RAM | Zero-GPU laptop real-time dictation and edge CPU streaming TTS |
| **Tier 1 · Granite 5.0 TurboCTC / Qwen3-ASR** | 470M–1.7B | BF16 / FP16 / 4-bit MLX | 1.2–4 GiB | Ultra-high-throughput non-AR CTC or local WebSocket multilingual ASR |
| **Tier 1 · F5-TTS / CosyVoice 3 / MMAudio / ACE-Step 1.5** | 0.3B–2B | FP16 / BF16 (CUDA) | 6–16 GiB VRAM | Zero-shot cloning, streaming TTS, V2A Foley, and full-song generation |
| **Tier 1 · Audio Flamingo 3 / AF-Next / MiDashengLM** | 7B–9B Dense | BF16 (CUDA) | 18–24 GiB VRAM | Long-audio understanding (AF-Next up to 30 min), multi-turn QA, and captioning |
| **Tier 1 · Meta SAM Audio (Base/Large)** | 1B / 3B DiT | BF16 (CUDA, 48 kHz) | 16–32 GiB VRAM | Text, visual, and span-prompted source separation |
| **Tier 2 · Qwen3-Omni-30B-A3B** | **30.5B Thinker** (3.3B active)<br>**~35.3B full Instruct bundle** | BF16 / FP8 MoE (CUDA) | 2×48/80 GiB (BF16)<br>or 1×80 GiB (FP8) | Full bundle with Talker/AuT/ViT/Code2Wav is ~70+ GiB BF16; 234 ms TTFA |
| **Tier 2 · Step-Audio-R1 (33B)** | ~33B | BF16 / INT8 (CUDA) | 2×48 GiB or 1×80 GiB | Acoustically grounded long chain-of-thought reasoning (MGRD) |

---

<a name="sec-2"></a>

## 2. Core Upstream Source Anatomy: Streaming ASR, Projectors and Thinker–Talker (`[A-Source Verified]`)

Black-box API calls produce outputs, but reading core upstream code is how you diagnose production failures. This section walks line by line through three locally audited mechanisms: a streaming ASR anti-flicker stabilizer, three audio-to-LLM cross-modal projectors, and the `Qwen3-Omni` / `CosyVoice 3` front-end contracts.

<a name="sec-2-1"></a>

### 2.1 Streaming ASR Anti-Flicker Stabilizer and VAD Silence Gate (`qwen3-asr-streaming` and `sherpa-asr-mic`)

Run from the tutorial root. This teaching adapter skips silence and commits only the longest prefix shared by all four speech hypotheses. Keep the consumed raw prefix apart from its [display normalization](../../ch05/core/ctc_rnnt_beam.py). A conflicting hypothesis clears the pending window and preserves committed text. Start a fresh instance for the next utterance.

```python
# Source anatomy: qwen3-asr-streaming (server_mlx.py) + sherpa-asr-mic (stream_asr.py)
# Layer-1 pure-NumPy twin: ch05/core/ctc_rnnt_beam.py (LCP anti-flicker & prefix stabilizer)
from collections import deque
from codes.chapters.ch05.core.ctc_rnnt_beam import sanitize_cjk_reduplication


class StreamingCaptionStabilizer:
    def __init__(self, vote_window: int = 4) -> None:
        self.history: deque[str] = deque(maxlen=vote_window)
        self.raw_prefix = ""
        self.committed = ""

    def step(self, chunk_pcm, vad, recognizer) -> tuple[str, str]:
        # 1) Dual-stage VAD anti-hallucination: Encoder-LLM lacks CTC blank anchors, so skip silence
        if not vad.is_speech(chunk_pcm):
            return self.committed, ""

        partial = recognizer.decode_chunk(chunk_pcm)
        if not partial.startswith(self.raw_prefix):
            self.history.clear()
            return self.committed, ""
        self.history.append(partial)
        if len(self.history) == self.history.maxlen:
            prefix = self._longest_common_prefix(list(self.history))
            if prefix.startswith(self.raw_prefix) and len(prefix) > len(self.raw_prefix):
                self.raw_prefix = prefix
                self.committed = sanitize_cjk_reduplication(prefix)
        return self.committed, partial[len(self.raw_prefix):]

    @staticmethod
    def _longest_common_prefix(texts: list[str]) -> str:
        prefix = texts[0]
        for s in texts[1:]:
            while prefix and not s.startswith(prefix):
                prefix = prefix[:-1]
        return prefix
```

> **Sticky-Prefix Deadlock Failure Mode**: Because this teaching stabilizer accepts only hypotheses starting strictly with `self.raw_prefix`, any later window revision inside `self.raw_prefix` triggers the `if not partial.startswith(self.raw_prefix):` branch to clear `history` and emit nothing for the rest of the utterance. Production streaming captioners avoid this deadlock via fuzzy suffix re-anchoring or lag-bounded commits.

<a name="sec-2-2"></a>

### 2.2 Cross-Modal Audio-to-LLM Projectors Dimension Anatomy (`funasr/models/llm_asr/adaptor.py`)

Auditing `funasr-repo/funasr/models/llm_asr/adaptor.py` (154 lines) shows how `@tables.register` implements all three dominant audio-to-LLM frame-reduction projectors in concise PyTorch (companion to v3.0 [Chapter 4](../../../../chapters_en/04_continuous-audio-encoders-alignment.md) and [`ch02/core/ssl_kmeans_projector.py`](../../ch02/core/ssl_kmeans_projector.py)):

```python
# Source anatomy: funasr/models/llm_asr/adaptor.py (154-line core tensor shape flow)
# Suppose audio encoder emits x: (B, T=500, D_a=1024) @ 50 Hz (10 s audio), target LLM D_llm=3584

# 1) Linear frame stacking (k=5 -> 10 Hz): sharpest timestamps, simplest implementation
def forward_linear_projector(x, linear1, linear2, k: int = 5):
    b, t, d = x.shape
    t_trim = (t // k) * k                                # truncate to exact multiple of k
    x_cat = x[:, :t_trim].reshape(b, t_trim // k, k * d) # (B, 100, 5120)
    return linear2(torch.relu(linear1(x_cat)))           # (B, 100, 3584) -> 10 tok/s

# 2) Zero-padded Transformer projector: runs 2 self-attention blocks after stacking for local context
def forward_transformer_projector(x, linear_proj, blocks, k: int = 5):
    h = forward_linear_projector(x, *linear_proj, k=k)   # (B, 100, 3584)
    for blk in blocks:
        h = blk(h)                                       # blends consonant and co-articulation borders
    return h

# 3) Window Q-Former sliding queries (0.333 s window + Q_n=1 query -> ~3 Hz, arXiv:2310.13289): max compression
def forward_qformer_projector(x, queries, cross_attn, win_frames: int = 17):
    # Slice 50 Hz stream into 17-frame (0.333 s) windows and extract Q_n=1 summary query per window (< T)
    b, t, d = x.shape
    n_win = t // win_frames
    x_win = x[:, : n_win * win_frames].reshape(b * n_win, win_frames, d)
    q = queries[:, :1, :].expand(b * n_win, -1, -1)      # (B*n_win, Q_n=1, D_q)
    return cross_attn(q, x_win, x_win).reshape(b, n_win, q.shape[-1])
```

Four locally source-verified streaming ASR codebases (contrasted with adaptive wait-when-uncertain `X2Streaming-ASR`, `arXiv:2609.08672`) are distilled below alongside v3.0 [Chapters 6–8](../../../../chapters_en/08_asr-engineering-alignment-and-st.md) companion diagrams [`fig28`](../../../../figures_en/fig28_ch05_post_asr_stabilizer.png) and [`fig105`](../../../../figures_en/fig105_concept_rnnt_lattice_stabilizer.png):

| Local Repo | Paradigm & Key Source Files | Chunking, Endpointing & Anti-Flicker Mechanisms | Measured Latency & Accuracy Profile |
| :--- | :--- | :--- | :--- |
| **`qwen3-asr-streaming`** | Encoder-LLM WebSocket server<br>`server_mlx.py` (872 L) / `server_transformers.py` (527 L) | `MLXStreamingSession` splits `native` (~100 ms), `windowed` (4 s non-overlapping + full `finish()` re-decode, zero flicker), and `accumulated` (LCP lock); `FireRedStreamVad` skips silence | 0.6B uses ~1.2 GiB on Apple Silicon MLX; Transformers backend defaults to 4 s window / 2 s stride |
| **`funasr-repo`** | Modular speech framework (55 models)<br>`funasr/models/llm_asr/model.py` & `adaptor.py` (154 L) | `@tables.register` decouples encoder, projector, and LLM with optional `CTC` head (`0.5`); 154 lines implement `Linear`, `QFormer`, and padded `Transformer` projectors | Co-hosts `LLMASR`, streaming `Paraformer`, `SenseVoice`, and `FSMN-VAD` |
| **`X-ASR-fork`** | Unified multi-chunk Zipformer Transducer<br>`X-ASR-zh-en/zipformer/` & `x-asr-live-demo/` | Single checkpoint switches `160 / 480 / 960 / 1920 ms` lookahead and offline modes with built-in punctuation/casing + `FireRedVAD` | 160M greedy (160 ms → 480 ms → offline): LS-clean `3.49% → 2.99% → 2.56%`, WS-meeting `10.47% → 9.11% → 7.06%` |
| **`sherpa-asr-mic`** | 263-line CPU mic streaming client<br>`stream_asr.py` | 100 ms `sounddevice` queue → `OnlineRecognizer.from_transducer` (`max_active_paths=8`); 3-rule endpointing (`1.8 s / 0.45 s / 12.0 s`) + 4-frame majority/LCP + reduplication whitelist | Stable pure CPU/CoreML local dictation reference |

**Four Reusable Streaming-ASR Engineering Patterns**:

1. **Dual-Stage VAD Anti-Hallucination**: Encoder-LLM models lack blank-token anchors; place a streaming VAD (`FireRedStreamVad` / `Silero VAD`) at ingress to skip silence and run one full-utterance pass on `all_audio` at utterance end.
2. **Lookahead Sweet Spot**: Widening Zipformer lookahead from `160 ms` to `480 ms` recovers nearly half of streaming WER loss, while pushing to `1920 ms` gives diminishing returns; adaptive policies (`X2Streaming-ASR`, `2609.08672`) wait only under high uncertainty.
3. **Cross-Modal Projector Trade-Offs**: `Linear` frame stacking yields the sharpest timestamps, zero-padded `Transformer` blends local context, and `QFormer` maximizes compression at softer alignment boundaries.
4. **Partial Anti-Flicker & Reduplication Guard**: Stabilize live UI captions with a 4-frame majority vote / LCP filter, and protect natural lexical reduplications (such as Mandarin *manman kan* or English *bye-bye*) when collapsing duplicate streaming tokens.

<a name="sec-2-3"></a>

### 2.3 `Qwen3-Omni` Thinker–Talker Three-Point Contract and `CosyVoice 3` Front-End

In [`QwenLM/Qwen3-Omni`](https://github.com/QwenLM/Qwen3-Omni), the full Instruct bundle pairs a **30.5B Thinker** (3.3B active MoE) with **Talker (3B-A0.3B) + AuT (~0.6B) + ViT + 5L MTP + Code2Wav** (totaling **~35.3B parameters**). Its inference chain carries one notoriously fragile three-point flag coupling:

```text
1. process_mm_info(conv, use_audio_in_video=True)
     ─► Controls whether audio tracks are extracted from video containers
2. processor(..., use_audio_in_video=True)
     ─► Expands <|AUDIO|> placeholders to match extracted audio duration
3. model.generate(..., use_audio_in_video=True)
     ─► Aligns internal 3D TMRoPE interleaved AV timestamps
   └─ Returns (text_ids, audio_wav)
        ─► Slice text_ids[:, inputs["input_ids"].shape[1]:] to drop prompt tokens
```

Loading `Qwen3-Omni-30B-A3B-Thinking` (which ships without a Talker) or passing `return_audio=False` yields `audio_wav=None`, so always guard waveform export before reshaping. When running text-only inference on the `Instruct` checkpoint, call `model.disable_talker()` right after loading to reclaim ~10 GiB of VRAM.

In [`FunAudioLLM/CosyVoice`](https://github.com/FunAudioLLM/CosyVoice) (`CosyVoice 3`), `<|endofprompt|>` separates the system style instruction from the reference audio transcript, while inline pinyin annotations (such as `[háng][zhǎng]`) override ambiguous polyphones before the LLM generates 25 Hz 8D FSQ semantic tokens rendered by chunk-aware causal OT-CFM + HiFTNet at 24 kHz.

![Function-level source dataflow across four flagship open-source repositories](../../../../figures_en/svg/svg_arch_hb02_thinker_talker_asr_source_flow.svg)

The diagram condenses all four audited repositories into one function-level flow. `qwen3-asr-streaming` places a VAD silence gate ahead of a four-frame LCP caption stabilizer, while `funasr` compresses acoustic frames into an LLM via `CIF` and three projector adapters in `adaptor.py`. `Qwen3-Omni` chains track extraction, placeholder expansion, and 3D TMRoPE alignment through three synchronized `use_audio_in_video` flags, and `CosyVoice 3` splits prompt instructions at `<|endofprompt|>` before streaming 25 Hz 8D FSQ codes into flow matching.

> **Failure boundary**: Dropping the ingress VAD gate, omitting any of the three synchronized `use_audio_in_video` flags, or leaving out `<|endofprompt|>` triggers silence repetition hallucinations, placeholder-length mismatch crashes, or spoken system prompts.

---

<a name="sec-3"></a>

## 3. Critical Flag Red-Line Table and High-Frequency Troubleshooting

Mastering these eight inference switches prevents 90% of silent outputs, garbled speech, metallic clipping, and hallucination failures:

| Flag / Switch | Why Set It | What Breaks When Misconfigured |
| :--- | :--- | :--- |
| **`use_audio_in_video` (`Qwen3-Omni` 3-way sync)** | Synchronizes video audio extraction, <code>&lt;&#124;AUDIO&#124;&gt;</code> expansion, and 3D TMRoPE clocks | Omitting it in any one of the three calls triggers placeholder-count mismatch errors or silently drops video audio |
| **`sway_sampling_coef = -1.0` (`F5-TTS`)** | Concentrates flow-matching steps toward $t \to 0$ to lock in early acoustic structure | Changing to `0.0` (uniform) or `+1.0` visibly degrades clarity and blurs consonants at `nfe_step=16` |
| **`cfg_strength` (`1.5–2.5`, `F5-TTS` flow TTS)** | Balances prompt adherence against latent distribution stability (`SAM Audio` runs CFG-free) | Exceeding `3.0` triggers guidance overshoot, causing harsh metallic clipping and unstable speaker timbre |
| **`nfe_step` (`16–32`, undistilled flow matching)** | Keeps ODE numerical integration error bounded | Dropping below `8` steps without few-step distillation blurs spectra and strips high-frequency detail |
| **`reranking_candidates = 8` (`SAM Audio`)** | Scores multiple generated candidates to pick the cleanest target separation | Lowering to `1` cuts reranking latency nearly linearly, yet leaves noticeably more multi-source crosstalk |
| **<code>&lt;&#124;endofprompt&#124;&gt;</code> & `[háng][zhǎng]` (`CosyVoice 3`)** | Separates system instructions from reference transcripts and pins polyphone readings | Omitting <code>&lt;&#124;endofprompt&#124;&gt;</code> makes TTS speak the system prompt aloud; skipping inline pinyin misreads polyphones |
| **Audio `<think>` budget cap (`64–128` tok)** | Stops non-grounded models from drifting into text-only speculation | Uncapped chains dilute acoustic attention and lower accuracy as thinking length grows (inverted scaling) |
| **Streaming lookahead `160 ms` vs `480 ms` (`X-ASR`)** | `480 ms` hits the accuracy-latency elbow for streaming recognition | Squeezing below `160 ms` raises WER by over 1 percentage point on meetings and reverberant audio |

**Four High-Frequency Inference Troubleshooting Checks**:

1. **Streaming ASR emits "Subtitles provided by..." hallucinations during long silence**: AED and Encoder-LLM models lack a blank-token anchor. Place a low-latency streaming VAD (such as `FireRedStreamVad` or `Silero VAD`) at ingress as in `qwen3-asr-streaming`, and skip decoding on near-zero-energy chunks.
2. **TTS reads Markdown asterisks, code blocks, or mispronounces Mandarin polyphones**: Never pass raw written text directly into acoustic synthesis. Mask markup tokens via `forbidden_tokens` during LLM decoding, run pre-TTS text normalization (TN), and apply inline pinyin overrides on error-prone polyphones.
3. **Flow-matching TTS sounds shrill or clips metallically**: Check whether CFG guidance `w_cfg` exceeds `3.0` or integration steps dropped below `8` on an undistilled model (`SAM Audio` runs without CFG; check `reranking_candidates` and sample rate instead). Pull TTS `w_cfg` back to `1.5–2.5` and inspect reference audio for room reverb or 16 kHz / 48 kHz resampling errors.
4. **Enabling long `<think>` traces lowers audio reasoning accuracy**: Without acoustically grounded distillation, long chains drift into text-only hallucination disconnected from acoustic evidence. Cap thinking budgets to 64–128 tokens or switch to an MGRD-trained checkpoint such as `Step-Audio-R1`.

<a name="sec-3-1"></a>

### 3.1 End-to-End Simultaneous Speech Translation (S2ST) Flagships: SeamlessStreaming vs. Hibiki

![End-to-end simultaneous speech translation architectures: SeamlessStreaming vs. Hibiki](../../../../figures_en/svg/svg_arch_hb02_s2st_seamless_hibiki.svg)

Real-time speech-to-speech translation follows two contrasting source control flows. `SeamlessStreaming` attaches an `EMMA` monotonic read-write policy behind a multilingual encoder to decide frame by frame when to issue `WRITE` actions for target speech units while a prosody-and-voice branch preserves source speaker timbre. `Hibiki` reuses `Moshi`'s 12.5 Hz dual-stream backbone, driving synchronized target acoustic codebooks from a leading target-language inner-monologue text stream without a cascaded external translator or TTS stage.

> **Failure boundary**: On language pairs with heavy word-order inversion (such as English-to-Chinese or German-to-English), setting the `EMMA` write threshold or `Hibiki` monologue delay too aggressively forces premature verb mistranslations that cannot be retracted. Note also that official `Seamless` pretrained weights carry `CC-BY-NC-4.0`, requiring separate commercial licensing or a clean base model.

---

<a name="sec-4"></a>

## 4. Hardware-Tiered Isolated Reproduction Recipes Across Eight Tasks (`[C-Isolated GPU Recipe]`)

Recipes below escalate from **Tier 0 CPU → Tier 1 Single 16–24 GiB GPU → Tier 2 Multi-GPU 80 GiB**. The bundled [`codes/chapters/ch00/audio/ch00_pcm_16bit.wav`](../audio/ch00_pcm_16bit.wav) (16 kHz) works for API smoke tests; swap in clean human speech WAVs for real transcription and voice cloning.

<a name="sec-4-1"></a>

### 4.1 `[Tier 0 CPU]` `Kyutai Pocket TTS` and `sherpa-onnx` Zero-GPU Loop

- **`Kyutai Pocket TTS` (CALM Continuous Audio LM, ~100M faster-than-real-time CPU)**: [`kyutai-labs/pocket-tts`](https://github.com/kyutai-labs/pocket-tts) (`arXiv:2509.06926`, **MIT code / HF-gated `CC-BY-4.0` weights**, commercially permissible with attribution; see `HB-06` `L13`/`L22`). See §1 Hello-World for the complete runnable script.
- **`sherpa-onnx` zero-GPU microphone dictation**: After installing `sherpa-onnx` and `sounddevice`, invoke `OnlineRecognizer.from_transducer` (`max_active_paths=8`) with `X-ASR` or Zipformer ONNX checkpoints for sub-200 ms offline streaming captions on a laptop CPU.

<a name="sec-4-2"></a>

### 4.2 `[Tier 1 Single GPU]` `IBM Granite Speech 5.0 TurboCTC` (Apache-2.0 High-Throughput ASR)

- **Official Hub & Paper**: [`ibm-granite/granite-speech-5.0-470m-turboctc`](https://huggingface.co/ibm-granite/granite-speech-5.0-470m-turboctc) (`arXiv:2609.20104`, Apache-2.0, requires `transformers>=5.16.0`)
- **Core Contract**: 470M encoder-only pyramidal Conformer with greedy CTC decoding, ingesting 16 kHz audio to emit punctuated, cased multilingual text at **21,435× RTFx (H200)** and **5.72%** paper 7-Set (**7.41%** 2026 9-Set) WER.

```python
import torch
import torchaudio
from transformers import AutoModelForCTC, AutoProcessor

model_id = "ibm-granite/granite-speech-5.0-470m-turboctc"
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForCTC.from_pretrained(
    model_id, torch_dtype=torch.bfloat16, device_map="auto"
).eval()

wav, sr = torchaudio.load("sample_16k.wav")
target_sr = processor.feature_extractor.sampling_rate  # 16000 Hz
if sr != target_sr:
    wav = torchaudio.functional.resample(wav, sr, target_sr)
wav_mono = wav.mean(dim=0).numpy()

inputs = processor(
    [wav_mono], sampling_rate=target_sr, return_tensors="pt", padding=True
).to(model.device, dtype=model.dtype)

with torch.no_grad():
    pred_ids = model.generate(**inputs)
print(processor.batch_decode(pred_ids, skip_special_tokens=True)[0])
```

> **CTC API Distinction**: `AutoModelForCTC.generate()` above is specific to Granite 5.0 TurboCTC's `transformers>=5.16.0` wrapper; standard Hugging Face CTC classes such as `Wav2Vec2ForCTC` do not implement `.generate()` and instead require `model(**inputs).logits.argmax(-1)` followed by CTC blank/repeat collapse.

<a name="sec-4-3"></a>

### 4.3 `[Tier 1 Single GPU]` `CosyVoice 3` and `F5-TTS` (Zero-Shot Cloning and Flow-Matching TTS)

- **`CosyVoice 3` (Apache-2.0, 25 Hz FSQ + chunk-aware causal flow matching)**: [`FunAudioLLM/CosyVoice`](https://github.com/FunAudioLLM/CosyVoice) (`arXiv:2505.17589`). The open checkpoint below is `Fun-CosyVoice3-0.5B`; keep its scores separate from the `1.5B` benchmark harness (see §6).

```bash
git clone --recursive https://github.com/FunAudioLLM/CosyVoice.git
cd CosyVoice && pip install -r requirements.txt
```

```python
import sys
import torchaudio

sys.path.append("third_party/Matcha-TTS")
from cosyvoice.cli.cosyvoice import AutoModel

cosy = AutoModel(model_dir="pretrained_models/Fun-CosyVoice3-0.5B")
prompt = "You are a helpful assistant.<|endofprompt|>I hope your future work turns out even better."
target = "After reviewing the financial report, ask [háng][zhǎng] to confirm the budget before three."  # [háng][zhǎng] overrides the Mandarin polyphone hangzhang ("bank president", vs. xingzhang) in ZH/code-switched text

for idx, out in enumerate(cosy.inference_zero_shot(target, prompt, "prompt_16k.wav", stream=False)):
    torchaudio.save(f"cosyvoice3_out_{idx}.wav", out["tts_speech"], cosy.sample_rate)
```

- **`F5-TTS` (Non-AR OT-CFM DiT, MIT code / CC-BY-NC-4.0 weights)**: [`SWivid/F5-TTS`](https://github.com/SWivid/F5-TTS) (`arXiv:2410.06885`), recommended `nfe_step=16..32`, `cfg_strength=2.0`, `sway_sampling_coef=-1.0`:

```bash
pip install f5-tts
f5-tts_infer-cli \
  --model F5TTS_v1_Base \
  --ref_audio prompt_16k.wav \
  --ref_text "Exact verbatim transcript of the reference prompt audio." \
  --gen_text "Flow matching compresses acoustic sampling from hundreds of steps down to sixteen straight steps." \
  --nfe_step 16 --cfg_strength 2.0 --sway_sampling_coef -1.0 \
  --output_dir ./f5_out
```

![Conversational and disentangled expressive TTS across four source families](../../../../figures_en/svg/svg_arch_hb02_dialogue_tts_csm_dia_indextts.svg)

Beyond single-utterance cloning, multi-turn dialogue and controllable expressivity span four representative source designs. `Sesame CSM` combines a 12.5 Hz backbone with a depth decoder for two-level autoregressive conversational prosody, while `Dia` uses `[S1]`/`[S2]` speaker tags and inline laughter cues to generate two-speaker exchanges in one pass. `IndexTTS 2` disentangles explicit duration control from timbre and emotion for tight dubbing alignment, whereas `MegaTTS 3` and `Fish S2-Pro` explore sparse latent diffusion and streaming multi-codebook autoregression for timbre fidelity and long-form stability.

> **Failure boundary**: Two-speaker dialogue synthesis without persistent per-role speaker prompts frequently suffers `[S1]`/`[S2]` timbre drift or speaker swaps after three turns. Audit commercial rights before product launch—for example, `Fish S2-Pro` carries a research license with zero free commercial quota (see [`HB-06`](06_benchmarks_errata_and_licenses.md#sec-3-3) `L10`).

<a name="sec-4-4"></a>

### 4.4 `[Tier 1 Single GPU]` `MiDashengLM-7B` and `Audio Flamingo Next (AF-Next)` (Long-Audio Understanding)

- **`MiDashengLM-7B` (Apache-2.0, publicly reproducible training data)**: [`xiaomi-research/dasheng-lm`](https://github.com/xiaomi-research/dasheng-lm) (`arXiv:2508.03983`; siblings `-Gen` `2608.11804` and `-Spatial` `2610.11156`). Pairs the Dasheng audio encoder with Qwen2.5 for 4× faster TTFT:

```python
import torch
from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer

model_id = "mispeech/midashenglm-7b-1021-bf16"
device = "cuda" if torch.cuda.is_available() else "cpu"
model = AutoModelForCausalLM.from_pretrained(
    model_id, trust_remote_code=True, torch_dtype=torch.bfloat16
).to(device).eval()
tokenizer = AutoTokenizer.from_pretrained(model_id)
processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)

messages = [
    {"role": "user", "content": [
        {"type": "text", "text": "Describe the speech, musical instruments, and ambient events in this audio."},
        {"type": "audio", "path": "sample_scene.wav"},
    ]}
]
with torch.no_grad():
    inputs = processor.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, add_special_tokens=True, return_dict=True
    ).to(device=model.device, dtype=model.dtype)
    gen = model.generate(**inputs, max_new_tokens=256)
    print(tokenizer.batch_decode(gen[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0])
```

- **`Audio Flamingo Next (AF-Next)` & `Audio Flamingo 3` (Native HF `transformers`)**: [`NVIDIA/audio-flamingo`](https://github.com/NVIDIA/audio-flamingo) · **AF-Next `arXiv:2604.10905`** / AF3 `arXiv:2507.08128` (MIT code, **weights under NVIDIA OneWay Noncommercial License**). `AF-Next` scales native audio understanding from 10 minutes to **30 minutes** with timestamp-grounded Temporal Audio CoT (`nvidia/audio-flamingo-next-hf`, `-think-hf`, `-captioner-hf`), reaching MMAU **75.76%**, MMAR **63.0%**, and MMAU-Pro **58.7%**:

```python
import torch
from transformers import AutoModelForSeq2SeqLM, AutoProcessor
# For legacy Audio Flamingo 3, swap to AudioFlamingo3ForConditionalGeneration + "nvidia/audio-flamingo-3-hf"

model_id = "nvidia/audio-flamingo-next-hf"
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForSeq2SeqLM.from_pretrained(
    model_id, torch_dtype=torch.bfloat16, device_map="auto"
).eval()

conversation = [
    {"role": "user", "content": [
        {"type": "audio", "path": "sample_scene_16k.wav"},
        {"type": "text", "text": "Which two ambient sounds appear sequentially, with timestamps, and is the music major or minor?"},
    ]}
]
batch = processor.apply_chat_template(
    conversation, tokenize=True, add_generation_prompt=True, return_dict=True
).to(model.device)
if "input_features" in batch:
    batch["input_features"] = batch["input_features"].to(model.dtype)

with torch.no_grad():
    out_ids = model.generate(**batch, max_new_tokens=512)
reply = processor.batch_decode(out_ids[:, batch["input_ids"].shape[1]:], skip_special_tokens=True)[0]
print(reply)
```

> If running the legacy LLaVA repository CLI, always include the required `--conv-mode auto` flag: `python llava/cli/infer_audio.py --model-base nvidia/audio-flamingo-3 --conv-mode auto --media sample_scene.wav --text "..."`.

<a name="sec-4-5"></a>

### 4.5 `[Tier 1 Single GPU]` `Meta SAM Audio`, `MMAudio` and `ACE-Step 1.5` (Separation, V2A and Music)

- **`Meta SAM Audio` (SAM License, HF gated)**: [`facebookresearch/sam-audio`](https://github.com/facebookresearch/sam-audio) (`arXiv:2512.18099`), 48 kHz DAC-VAE dual-track flow matching with 16-step Midpoint ODE and $k=8$ candidate reranking:

```bash
pip install git+https://github.com/facebookresearch/sam-audio.git soundfile
```

```python
import soundfile as sf
import torch
from sam_audio import SAMAudio, SAMAudioProcessor

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if device == "cuda" else torch.float32
model = SAMAudio.from_pretrained("facebook/sam-audio-large").to(device=device, dtype=dtype).eval()
processor = SAMAudioProcessor.from_pretrained("facebook/sam-audio-large")

batch = processor(audios=["mixture_48k.wav"], descriptions=["a dog barking in the background"]).to(device)
with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
    result = model.separate(batch, predict_spans=False, reranking_candidates=8)

sr = processor.audio_sampling_rate  # 48000 Hz
def to_sf_layout(x: torch.Tensor):
    arr = x.detach().float().cpu().numpy()
    return arr.T if arr.ndim == 2 else arr  # transpose 2D (C, T) to (T, C) for soundfile.write

sf.write("sam_target_48k.wav", to_sf_layout(result.target[0]), sr)
sf.write("sam_residual_48k.wav", to_sf_layout(result.residual[0]), sr)
```

> **BF16 Budget & Span-Gating Note**: Loading the 3B `sam-audio-large` checkpoint in default FP32 consumes ~12 GiB for weights alone and risks OOM once activations and 8-candidate reranking run, so cast and autocast to `torch.bfloat16` on CUDA. In addition, setting `predict_spans=False` without explicit `anchors=[["+", t0, t1]]` leaks background audio during silent intervals of sparse target events; enable span prediction or pass explicit anchors on sparse clips.

- **`MMAudio` (Multimodal V2A Flow Matching, MIT code / CC-BY-NC-4.0 weights)**: [`hkchengrex/MMAudio`](https://github.com/hkchengrex/MMAudio) (`arXiv:2412.15322`, requires system `ffmpeg`):

```bash
git clone https://github.com/hkchengrex/MMAudio.git && cd MMAudio
pip install -e .
python demo.py --duration=8 --video=sample_clip.mp4 --prompt="heavy rain hitting a metal roof with distant thunder"
```

- **`ACE-Step 1.5` (Hybrid Planning LM + DiT Full-Song Generation, Full MIT)**: [`ace-step/ACE-Step-1.5`](https://github.com/ace-step/ACE-Step-1.5) (`arXiv:2602.00744`):

```bash
git clone https://github.com/ace-step/ACE-Step-1.5.git && cd ACE-Step-1.5
uv sync
python cli.py --configure --config song_config.toml
python cli.py --config song_config.toml
```

![Video-to-audio Foley and prompt-guided source separation across three architectures](../../../../figures_en/svg/svg_arch_hb02_v2a_mmaudio_thinksound_samaudio.svg)

Video-to-audio Foley and general sound separation diverge into three conditioning topologies. `MMAudio` injects 25 Hz video frame offsets into a multimodal OT-CFM velocity field to render frame-aligned stereo Foley in under two seconds on an H100. `ThinkSound` uses a multimodal LM to draft a structured event-script chain of thought that guides a DiT over complex multi-event soundscapes. `Meta SAM Audio` operates inside a 464-dimensional dual-track 48 kHz DAC-VAE latent space, predicting target and residual stems in parallel via a 16-step midpoint ODE with energy-conservation projection.

> **Failure boundary**: Disabling `predict_spans` in `SAM Audio` without explicit time anchors leaks background residuals during silent gaps of sparse events. Both `MMAudio` and `ThinkSound` pretrained weights also carry non-commercial license taint (see [`HB-06`](06_benchmarks_errata_and_licenses.md#sec-3-3) `L06`/`L19`) and require separate compliance clearance before commercial use.

<a name="sec-4-6"></a>

### 4.6 `[Tier 2 Multi-GPU 80 GiB]` `Qwen3-Omni-30B-A3B` and `Step-Audio-R1` (33B)

- **`Qwen3-Omni` (Apache-2.0, Thinker–Talker Omni Bundle)**: [`QwenLM/Qwen3-Omni`](https://github.com/QwenLM/Qwen3-Omni) (`arXiv:2509.17765`) and [`QwenLM/Qwen3-ASR`](https://github.com/QwenLM/Qwen3-ASR) (`arXiv:2601.21337`). A dedicated low-hallucination captioner (`Qwen3-Omni-30B-A3B-Captioner`) is also released.

```bash
pip install -U "transformers>=4.57" "qwen-omni-utils" "qwen-asr" "accelerate" "soundfile"
```

```python
import soundfile as sf
import torch
from transformers import Qwen3OmniMoeForConditionalGeneration, Qwen3OmniMoeProcessor
from qwen_omni_utils import process_mm_info

model_id = "Qwen/Qwen3-Omni-30B-A3B-Instruct"
processor = Qwen3OmniMoeProcessor.from_pretrained(model_id)
model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(
    model_id, torch_dtype=torch.bfloat16, device_map="auto"
).eval()

use_audio_in_video = True  # Must be passed identically to all three calls below!
conversation = [
    {"role": "user", "content": [
        {"type": "audio", "audio": "sample_16k.wav"},
        {"type": "text", "text": "Summarize the speaker's main points and emotional shifts."},
    ]}
]
text = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
audios, images, videos = process_mm_info(conversation, use_audio_in_video=use_audio_in_video)
inputs = processor(
    text=text, audio=audios, images=images, videos=videos,
    return_tensors="pt", padding=True, use_audio_in_video=use_audio_in_video,
).to(model.device).to(model.dtype)

with torch.no_grad():
    text_ids, audio_wav = model.generate(
        **inputs, return_audio=True, speaker="Chelsie", use_audio_in_video=use_audio_in_video,
    )

# Call model.disable_talker() after loading for text-only inference (~10 GiB VRAM saved)
# Slice off input prompt tokens (use text_ids.sequences if thinker_return_dict_in_generate=True)
seq = text_ids.sequences if hasattr(text_ids, "sequences") else text_ids
gen_ids = seq[:, inputs["input_ids"].shape[1]:]
print(processor.batch_decode(gen_ids, skip_special_tokens=True)[0])
if audio_wav is not None:  # None on Thinking checkpoints or when return_audio=False
    sf.write("qwen3_omni_reply.wav", audio_wav.reshape(-1).detach().float().cpu().numpy(), 24000)
```

> For single-GPU multilingual ASR alone, load `qwen_asr.Qwen3ASRModel.from_pretrained("Qwen/Qwen3-ASR-1.7B", dtype=torch.bfloat16, device_map="auto")` and call `model.transcribe(audio=wav_16k, language=None)`.

- **`Step-Audio-R1` (Apache-2.0, 33B MGRD Reasoning)**: [`stepfun-ai/Step-Audio-R1`](https://github.com/stepfun-ai/Step-Audio-R1) (`arXiv:2511.15848`). Keep subsequent releases distinct—**`Step-Audio-R1.1`** uses Dual-Brain streaming, **`Step-Audio-R1.5` (`arXiv:2604.25719`)** is a text-output (`AQTA`) Rubric RLHF model (spoken prosody RLHF belongs to `StepAudio 2.5` `2605.23463`), and **`StepAudio 3`** (`2609.14005` / `12945` / `16034`) covers Realtime, Gen, and Music. Query a local vLLM endpoint via base64 WAV:

```bash
# Start Step-Audio-R1 vLLM server per official repo docs (>= 80 GiB VRAM), then query acoustic reasoning
python -c '
import base64, requests
audio_b64 = base64.b64encode(open("sample.wav", "rb").read()).decode()
payload = {
    "model": "Step-Audio-R1",
    "messages": [{"role": "user", "content": [
        {"type": "input_audio", "input_audio": {"data": audio_b64, "format": "wav"}},
        {"type": "text", "text": "Determine whether the speaker is sarcastic, citing specific pitch and pause cues."}
    ]}],
    "max_tokens": 1024, "temperature": 0.6
}
print(requests.post("http://localhost:8000/v1/chat/completions", json=payload, timeout=120).json()["choices"][0]["message"]["content"])
'
```

> For open-weight Apache-2.0 speech-to-speech dialogue, see **`Fun-Audio-Chat`** ([`FunAudioLLM/Fun-Audio-Chat`](https://github.com/FunAudioLLM/Fun-Audio-Chat), `arXiv:2512.20156`), running `examples/infer_s2s.py` or a local web service on a single 24 GiB GPU.

<a name="sec-4-7"></a>

### 4.7 `[Tier 0/1 Edge and Modular]` `Gemma 3n/4`, `Phi-4-Multimodal` and `Voxtral` Source Architecture Comparison

![Edge and modular omni-modal backbones: Gemma 3n/4 vs. Phi-4-Multimodal vs. Voxtral](../../../../figures_en/svg/svg_arch_hb02_edge_omni_gemma3n_phi4_voxtral.svg)

Within 8–16 GiB single-GPU or mobile memory budgets, three compact omni-modal backbones adopt distinct parameter-sharing strategies. `Gemma 3n / Gemma 4` uses nested `MatFormer` sub-networks to scale capacity dynamically at inference time without training separate checkpoints per device tier. `Phi-4-Multimodal` (5.6B) freezes its language base and attaches dedicated speech and vision LoRA adapters to prevent cross-modal text forgetting structurally. `Voxtral` couples a low-latency audio encoder directly to a compact LLM backbone, supporting unified edge-to-cloud streaming audio understanding inside open `vLLM` pipelines.

> **Failure boundary**: When deploying `Gemma 4`, verify audio-capable checkpoints (`E2B`, `E4B`, and `12B Unified` only) rather than pulling text-vision-only weights. When adopting `Voxtral`, separate modality licenses strictly: recognition weights are Apache-2.0, whereas `Voxtral-4B-TTS` carries non-commercial `CC-BY-NC-4.0` (see [`HB-06`](06_benchmarks_errata_and_licenses.md#sec-3-3) `L02`/`L03`).

<a name="sec-4-8"></a>

### 4.8 `[v3.0 Flagship Thinker Cards]` Source and HF Config Pitfall Reference Across Six Omni Backbones (`Ch12–14`)

v3.0 [Chapters 12–14](../../../../chapters_en/13_omni-thinker-architectures-part1.md) dissect how six flagship omni Thinker architectures pack long audio into LLM context windows via front-end downsampling, discrete patch folding, or frame-wise fusion. Before wiring a model loader, verify the effective input token budget using the frame-compression ledger below:

$$
f_{\mathrm{llm}} = \frac{f_{\mathrm{enc}}}{g}, \qquad L_{\mathrm{audio}} = \left\lceil D \cdot f_{\mathrm{llm}} \right\rceil \tag{H2-1}
$$

where $f_{\mathrm{llm}}$ is the effective audio frame rate entering the language backbone (in `Hz`), $f_{\mathrm{enc}}$ is the raw acoustic encoder or tokenizer output rate, $g$ is the temporal stride, pooling factor, or patch grouping factor, $D$ is the clip duration (in `s`), and $L_{\mathrm{audio}}$ is the resulting audio context length in backbone slots. For instance, `MiMo-Audio-7B` groups $g = 4$ frames of `8-RVQ` codes (`32:1` discrete folding) from $f_{\mathrm{enc}} = 25\;\mathrm{Hz}$ down to $f_{\mathrm{llm}} = 6.25\;\mathrm{Hz}$, whereas `Qwen3.5-Omni` deepens its `AuT` front-end to four stride-2 Conv2D layers (`16×`) to emit `6.25 Hz` directly. The table below consolidates source/config contracts and loading traps across all six flagship Thinker families (specimens archived in [`assets/configs/specimens/`](../../../../assets/configs/specimens/CONFIGS_MANIFEST.json)):

| Flagship Thinker Family | Paper, Lock and Specimen | Acoustic Front-End and Rate | Backbone and Context Window | Verified Loading Pitfalls and License |
| :--- | :--- | :--- | :--- | :--- |
| **`Qwen3.5-Omni` / `Qwen3.8-Omni-Flash`** | `2604.15804` / `2609.25611`; compare open `#01` | `40M h` `16×` 4L Conv2D `AuT` (`6.25 Hz`); `3.8-Flash` adds parallel multi-channel **`Spatial AuT`** | `3.5`: `3:1` GDN hybrid MoE (`256K` window, >`10 h` audio); `3.8-Flash`: `1M` window + `48 kHz` `Code2Wav` (`RTF 0.1538`) | `ARIA` adaptive interleaved alignment sits on the Talker output side, not the Thinker input; `3.8-Flash` is a closed API (compare open `#01` at `12.5 Hz`, `position_id_per_seconds=13`) |
| **`Step-Audio 2` / `Step-Audio-R1.5`** | `2507.16632` / `2604.25719`; `C2-07` / Specimen `#13` | Frozen 25 Hz 128-mel (`32L, d=1280`) compressed via `adapter_stride=2` to `12.5 Hz` | Qwen2.5-7B with `+6.6K` audio output vocab (`vocab=158,720`, `n_codebook_size=4096`) + native search; `R1.5` uses `AQTA` Rubric RLHF | Specimen `#13` relies on `auto_map` (`trust_remote_code=True`), and upstream `tokenizer_config.json` is `1,175.25 KiB`; `v2-mini` is Apache-2.0 while `R1.5` weights remain closed |
| **`MiMo-Audio-7B`** | `2512.23808`; `C2-09` / Specimen `#15` | `25 Hz × 8-RVQ` (1.2B Tokenizer) → 6L Patch Encoder `group_size=4` (`32:1` → **`6.25 Hz`**) | `MiMo-7B` (`36L, d=4096, 32Q/8KV`) + `delay_pattern=0-1-2-3-4-5-6-7` + `empty_loss_weight=0.01` | **Dual loading trap**: sets `model_type="qwen2"` with no `auto_map`, so `AutoModelForCausalLM` silently drops Patch and RVQ heads; `max_pos=8,192` vs. tokenizer metadata `131,072` (MIT) |
| **`Kimi-Audio-7B`** | `2504.18425`; `C2-05` / Specimen `#14` | Continuous Whisper-v3 `4×` (`input_dim=5120`) **summed frame-by-frame** with discrete GLM-4-Voice `12.5 Hz / 16,384` VQ | Shared Qwen2.5-7B `L0–L21` branching into parallel Text (`152,064`) and Audio (`16,896`, total `vocab=168,448`) heads | **Omits top-level `model_type`** (`null`), so `AutoConfig` without `trust_remote_code=True` raises `ValueError` immediately; audio-only, no vision (MIT / Apache-2.0 derived) |
| **`LongCat-Flash-Omni`** | `2511.00279`; `C2-16` | High-efficiency audio-visual perception encoders feeding sparse routing | **`560B / 27B`** `LongCat-Flash ScMoE` (with zero-computation experts) + 6-stage curriculum (OmniBench `61.38%`, Video-MME `78.2%`) | BF16 weights exceed `1.1 TiB`, and even Q4 requires an `8×80 GiB` expert-parallel (EP) cluster rather than single-GPU serving (MIT) |
| **`Audio Flamingo 3` / `AF-Next`** | `2507.08128` / `2604.10905`; `C2-10` / Specimen `#10` | 32L AF-Whisper (`128-mel, 50 Hz`) → `stride=2` pooling (`25 Hz`) + GELU MLP | 28L Qwen2 (`d=3584, vocab=151,672`, `audio_token_id=151669`) + on-demand `<think>` LoRA; `AF-Next` scales to `30 min` | Specimen `#10` defaults to **`use_cache=false`** and `float32`, slowing inference `5–10×` unless overridden; HF `cardData` shows `other`, while weights enforce **NVIDIA OneWay NC** |

<a name="sec-4-9"></a>

### 4.9 `[v3.0 Flagship ASR Cards]` Source and Config Reference Across Four Open Transcription Backbones (`Ch06–08`)

Paired with v3.0 [Chapters 6–8](../../../../chapters_en/07_flagship-asr-architectures.md), the reference card below covers four flagship open transcription backbones spanning offline peak accuracy, ultra-high-throughput batching, one-hour context MoE, and 1,600+ global languages (see §4.2 for the runnable `Granite 5.0` script, and specimens `#16` and `#09` for `Qwen3-ASR` and `SenseVoiceSmall`):

| Flagship ASR Model | Paper and Lock ID | Architecture and Input Contract | Protocol-Pinned Accuracy and H200 RTFx | Loading Contract and License Boundary |
| :--- | :--- | :--- | :--- | :--- |
| **`Cohere Transcribe 2.0`** | `2612.19230` · `C3-32` (`CohereLabs/cohere-transcribe-2.0`) | `[Non-streaming]` FastConformer encoder → lightweight Transformer AED + native word-timestamp alignment head (`2.0B` flagship + `450M` Nano, 14 langs) | Revised 9-Set **`4.97%`** WER (7 public sets **`4.39%`**, URGENT24 `6.77%`); `8,718×` / Nano `20,472×` | Non-causal offline batching rather than strict streaming; excels at high-accuracy multilingual transcription with timestamps (**Apache-2.0**) |
| **`IBM Granite-Speech-5.0-470M-TurboCTC`** | `2609.20104` · `C3-31` (`ibm-granite/granite-speech-5.0-470m-turboctc`) | Non-AR `16L` Pyramidal Conformer + single-pass parallel CTC (`16,384` punctuated/cased BPE, `7` langs) | Paper 7-Set `5.72%` (7-lang `5.51%`, 9-Set EN-v1 `7.41%`); H200 **`21,435×`** (H100 b128 `13,715×`) | Requires `transformers>=5.16.0` `AutoModelForCTC.generate()` (see §4.2); bidirectional by default, so streaming needs chunked adaptation (**Apache-2.0**) |
| **`NVIDIA Nemotron-3.5-Transcribe-30B-A4B`** | `C3-67` (`nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B`) | `[Non-streaming]` long-context audio encoder → `30B / 4B` active sparse MoE LLM supporting **1-hour single-pass context** (40-lang ASR + 31-lang AST + diarization) | Revised 9-Set `6.13%` (7 public sets `5.51%`); H200 `473×` | High VRAM footprint for 30B total weights and non-streaming latency; review **OpenMDW-1.1** terms carefully (see [`HB-06`](06_benchmarks_errata_and_licenses.md#sec-3-3) `L12`) |
| **`Meta Omnilingual ASR`** | `2511.09690` · `C3-30` (`facebookresearch/omnilingual-asr`) | `fairseq2`-based (`C4-15`) self-supervised multilingual encoder → **dual `300M–7B` CTC and LLM-ASR decoder families** | Covers **`1,600+`** global languages with low-resource tonal and few-shot in-context language adaptation | Built for global long-tail language coverage; for max-throughput high-resource ZH/EN batching, prefer `Granite 5.0` or `Parakeet-TDT` (**Apache-2.0**) |

---

<a name="sec-5"></a>

## 5. Ecosystem Taxonomy, Benchmarks and Four-Layer Licenses (Single-Source Dashboard)

> **Single-Source Dashboard**: Full ASR, TTS, audio-understanding, omni, and audio-visual model taxonomies, four-layer open-source licenses (including `Kyutai Pocket TTS` MIT code / HF-gated `CC-BY-4.0` weights and `L01`–`L29` traps), and Matrices 1–7 live canonically in the interactive **[Ecosystem Dashboard (`ecosystem.html`)](../../../../site_en/ecosystem.html#tab-sota)** (auto-rendered from [`reports/snapshots/2026-12.json`](../../../../reports/snapshots/2026-12.json) and [`SOURCES.lock.json`](../SOURCES.lock.json)) and **[HB-06](06_benchmarks_errata_and_licenses.md#sec-3-3)**. When comparing scores, keep Open ASR 8-set vs. 2026 9-set, CosyVoice 3 0.5B vs. 1.5B, and MMAU `v05.15.25` splits strictly separated, and never treat proxy metrics (`FAD`/`CLAP`/`DeSync`) as substitutes for human blind listening.

### Further Navigation (v3.0 Chapter Calibration)

- **[Chapters 4–5: Continuous Audio Encoders and Speech SSL](../../../../chapters_en/04_continuous-audio-encoders-alignment.md)** and **[Chapters 6–9: Streaming and Flagship ASR, Alignment, S2ST and Speaker Intelligence](../../../../chapters_en/07_flagship-asr-architectures.md)**: Streaming projector and post-ASR stabilizer alignment appear in [`fig28`](../../../../figures_en/fig28_ch05_post_asr_stabilizer.png) and [`fig105`](../../../../figures_en/fig105_concept_rnnt_lattice_stabilizer.png).
- **[Chapters 12–14: Omni Backbone Primitives and Flagship Thinker Architectures](../../../../chapters_en/13_omni-thinker-architectures-part1.md)** and **[Chapters 10–11 and 15: Audio Understanding, Paralinguistics and Acoustic Reasoning](../../../../chapters_en/15_acoustic-reasoning-long-memory.md)**: Inverted scaling and MGRD appear in [`fig111`](../../../../figures_en/fig111_concept_inverted_scaling_mgrd.png), and polyphonic counting blind spots in [`fig161`](../../../../figures_en/fig161_ch07_event_counting_polyphonic_blindspot.png).
- **[Chapter 17: Pluggable Speech Output Interfaces and Codecs](../../../../chapters_en/17_pluggable-speech-output-codecs.md)**, **[Chapter 35: Modern Acoustic Generation Mathematical SSOT](../../../../chapters_en/35_elective-modern-acoustic-generation.md)**, and **[Chapter 36: Music, SFX, AV Sync and Prompted Separation](../../../../chapters_en/36_elective-music-sfx-av-separation.md)**: Masked OT-CFM and Sway-CFG sampling paths are illustrated in [`fig147`](../../../../figures_en/fig147_concept_masked_otcfm_sway_cfg.png), and block-diffusion KV masks in [`fig167`](../../../../figures_en/fig167_concept_block_diffusion_kv_masks.png).

---

## References

1. Xu J., et al. (Qwen Team). *Qwen3-Omni* (`arXiv:2509.17765`); Shi X., et al. (Qwen Team). *Qwen3-ASR* (`arXiv:2601.21337`); Hu H., et al. (Qwen Team). *Qwen3-TTS* (`arXiv:2601.15621`); Qwen Team. *Qwen3.5-Omni* (`arXiv:2604.15804`); *Qwen3.8-Omni* (`arXiv:2609.25611`).
2. IBM Research. *Granite Speech 5.0 TurboCTC* (`arXiv:2609.20104`); Cohere Labs. *Cohere Transcribe 2.0* (`arXiv:2612.19230`); Meta AI. *Omnilingual ASR* (`arXiv:2511.09690`); Mistral AI. *Voxtral* (`arXiv:2507.13264`); *Voxtral Realtime* (`arXiv:2602.11298`); *Voxtral TTS* (`arXiv:2603.25551`).
3. Moonshine AI. *Moonshine v1* (`arXiv:2410.15608`); *Moonshine v2* (`arXiv:2602.12241`); FireRedTeam. *FireRedASR* (`arXiv:2501.14350`); *FireRedASR2S* (`arXiv:2603.10420`); Lin Z., et al. *X2Streaming-ASR* (`arXiv:2609.08672`).
4. Koluguri N. R., et al. (NVIDIA). *Granary* (`arXiv:2505.13404`); Medennikov I., Park T., et al. *Streaming Sortformer* (`arXiv:2507.18446`); Park T., et al. *Sortformer* (`arXiv:2409.06656`).
5. Fujita Y., et al. *EEND* (`arXiv:1909.05952`); Bredin H., et al. *pyannote.audio* (`arXiv:1911.01255`); Han J., Landini F., et al. *DiariZen* (`arXiv:2409.09408`); Microsoft. *VibeVoice-ASR* (`arXiv:2601.18184`).
6. Goel A., et al. (NVIDIA). *Audio Flamingo 3* (`arXiv:2507.08128`); Ghosh S., et al. (NVIDIA). *Audio Flamingo Next* (`arXiv:2604.10905`).
7. StepFun Audio Team. *Step-Audio 2* (`arXiv:2507.16632`); *Step-Audio-R1* (`arXiv:2511.15848`); *Step-Audio-R1.5* (`arXiv:2604.25719`); *StepAudio 3 Realtime* (`arXiv:2609.14005`), *Gen* (`arXiv:2609.12945`), *Music* (`arXiv:2609.16034`).
8. Tongyi Fun Team. *Fun-Audio-Chat* (`arXiv:2512.20156`); Xiaomi MiMo Team. *MiMo-Audio* (`arXiv:2512.23808`); Moonshot AI. *Kimi-Audio* (`arXiv:2504.18425`); Meituan LongCat Team. *LongCat-Flash-Omni* (`arXiv:2511.00279`); Xiaomi Research. *MiDashengLM* (`arXiv:2508.03983`), *-Gen* (`arXiv:2608.11804`), *-Spatial* (`arXiv:2610.11156`); Liquid AI. *LFM2* (`arXiv:2511.23404`); Google DeepMind. *Gemma 4* (`arXiv:2607.02770`).
9. Du Z., et al. *CosyVoice 3* (`arXiv:2505.17589`); Chen Y., et al. *F5-TTS* (`arXiv:2410.06885`); Kyutai. *CALM / Pocket TTS* (`arXiv:2509.06926`); Supertone. *SupertonicTTS* (`arXiv:2503.23108`); Fish Audio. *Fish Audio S2* (`arXiv:2603.08823`), *Drama 3* (`arXiv:2610.18010`); Zhang X., et al. *Vevo* (`arXiv:2502.07243`), *Vevo2* (`arXiv:2508.16332`).
10. Meta AI. *SAM Audio* (`arXiv:2512.18099`); Cheng H. K., et al. *MMAudio* (`arXiv:2412.15322`); QwenAudio. *ThinkSound* (`arXiv:2506.21448`); Kuaishou. *Kling-Foley* (`arXiv:2506.19774`); M-A-P. *YuE2* (`arXiv:2609.33757`); ACE-Step. *ACE-Step 1.5* (`arXiv:2602.00744`); ASLP-lab. *DiffRhythm 2* (`arXiv:2510.22950`); Stability AI. *Stable Audio Open Small* (`arXiv:2505.08175`).
