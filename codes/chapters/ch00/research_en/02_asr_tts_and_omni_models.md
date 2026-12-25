# Handbook 02: ASR, TTS & Omni-Modal Open-Source Inference Analysis (HB-02)

🌐 [简体中文](../research/02_asr_tts_and_omni_models.md) ｜ **English**

> **Handbook Scope**: Companion to [Chapter 4](../../../../chapters_en/04_asr-translation-speaker.md), [Chapter 5](../../../../chapters_en/05_tts-speech-generation.md), [Chapter 7](../../../../chapters_en/07_audio-understanding-reasoning.md), and [Chapter 8](../../../../chapters_en/08_music-sfx-av-generation.md), structured in four progressive steps—**20-line CPU Hello-World → line-by-line streaming ASR, projector & Thinker–Talker source anatomy → critical flag red-line table → hardware-tiered eight-task recipes & postponed model-lineage dictionary**—so beginners run a faster-than-real-time speech model on a laptop before scaling up to single-24 GiB and multi-80 GiB omni inference.
>
> **Evidence Badges & Canonical Sources (Information cutoff: 2026-12-25)**: Tagged per [`README.md`](README.md) with **`[A-Source Verified]`**, **`[B-Official Docs & Paper]`**, and **`[C-Isolated GPU Recipe]`**; upstream licenses align with [`SOURCES.lock.json`](../SOURCES.lock.json) (268 locked repositories), while exhaustive quantitative matrices live canonically in [`reports/snapshots/2026-12.json`](../../../../reports/snapshots/2026-12.json) and [`06_benchmarks_errata_and_licenses.md`](06_benchmarks_errata_and_licenses.md) (`HB-06`).
>
> **Layer-2 Back-Links**: This handbook pairs with the main textbook chapters—see [Chapter 4 §4.1.5 / §4.4.3](../../../../chapters_en/04_asr-translation-speaker.md#sec-4-1-5) for ASR lineage and multi-talker transcription, and [Chapter 5 §5.1.2 / §5.4.3](../../../../chapters_en/05_tts-speech-generation.md) for TTS and omni-modal speech generation.

---

## 1. 20-Line Runnable Hello-World & Environment Baselines `[Tier 0 CPU]`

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

> **Environment Isolation Note**: Following [`HB-00`](README.md) and [`HB-03`](03_training_sft_and_rl_recipes.md) §1.2, keep Env A strictly for `Granite 5.0` and newer `transformers>=5.16.0` workloads; install `CosyVoice 3`, `F5-TTS`, and `SAM Audio` in separate virtual environments so their older pinned dependencies never collide.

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

## 2. Core Upstream Source Anatomy: Streaming ASR, Projectors & Thinker–Talker (`[A-Source Verified]`)

Black-box API calls produce outputs, but reading core upstream code is how you diagnose production failures. This section walks line by line through three locally audited mechanisms: a streaming ASR anti-flicker stabilizer, three audio-to-LLM cross-modal projectors, and the `Qwen3-Omni` / `CosyVoice 3` front-end contracts.

### 2.1 Streaming ASR Anti-Flicker Stabilizer & VAD Silence Gate (`qwen3-asr-streaming` & `sherpa-asr-mic`)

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

### 2.2 Cross-Modal Audio-to-LLM Projectors Dimension Anatomy (`funasr/models/llm_asr/adaptor.py`)

Auditing `funasr-repo/funasr/models/llm_asr/adaptor.py` (154 lines) shows how `@tables.register` implements all three dominant audio-to-LLM frame-reduction projectors in concise PyTorch (companion to Chapter 2 and [`ch02/core/ssl_kmeans_projector.py`](../../ch02/core/ssl_kmeans_projector.py)):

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

Four locally source-verified streaming ASR codebases (contrasted with adaptive wait-when-uncertain `X2Streaming-ASR`, `arXiv:2609.08672`) are distilled below alongside Chapter 4 [Figure 28](../../../../figures_en/fig28_ch05_post_asr_stabilizer.png) and [Figure 105](../../../../figures_en/fig105_concept_rnnt_lattice_stabilizer.png):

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

### 2.3 `Qwen3-Omni` Thinker–Talker Three-Point Contract & `CosyVoice 3` Front-End

In [`QwenLM/Qwen3-Omni`](https://github.com/QwenLM/Qwen3-Omni), the full Instruct bundle pairs a **30.5B Thinker** (3.3B active MoE) with **Talker (3B-A0.3B) + AuT (~0.6B) + ViT + 5L MTP + Code2Wav** (totaling **~35.3B parameters**). Its inference chain carries one notoriously fragile three-point flag coupling:

```text
1. process_mm_info(conv, use_audio_in_video=True)  ─► Controls whether audio tracks are extracted from video containers
2. processor(..., use_audio_in_video=True)         ─► Expands <|AUDIO|> placeholders to match extracted audio duration
3. model.generate(..., use_audio_in_video=True)    ─► Aligns internal 3D TMRoPE interleaved AV timestamps
   └─ Returns (text_ids, audio_wav) ─► Slice text_ids[:, inputs["input_ids"].shape[1]:] to drop prompt tokens
```

Loading `Qwen3-Omni-30B-A3B-Thinking` (which ships without a Talker) or passing `return_audio=False` yields `audio_wav=None`, so always guard waveform export before reshaping. When running text-only inference on the `Instruct` checkpoint, call `model.disable_talker()` right after loading to reclaim ~10 GiB of VRAM.

In [`FunAudioLLM/CosyVoice`](https://github.com/FunAudioLLM/CosyVoice) (`CosyVoice 3`), `<|endofprompt|>` separates the system style instruction from the reference audio transcript, while inline pinyin annotations (such as `[háng][zhǎng]`) override ambiguous polyphones before the LLM generates 25 Hz 8D FSQ semantic tokens rendered by chunk-aware causal OT-CFM + HiFTNet at 24 kHz.

---

## 3. Critical Flag Red-Line Table & High-Frequency Troubleshooting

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

---

## 4. Hardware-Tiered Isolated Reproduction Recipes Across Eight Tasks (`[C-Isolated GPU Recipe]`)

Recipes below escalate from **Tier 0 CPU → Tier 1 Single 16–24 GiB GPU → Tier 2 Multi-GPU 80 GiB**. The bundled [`codes/chapters/ch00/audio/ch00_pcm_16bit.wav`](../audio/ch00_pcm_16bit.wav) (16 kHz) works for API smoke tests; swap in clean human speech WAVs for real transcription and voice cloning.

### 4.1 `[Tier 0 CPU]` `Kyutai Pocket TTS` & `sherpa-onnx` Zero-GPU Loop

- **`Kyutai Pocket TTS` (CALM Continuous Audio LM, ~100M faster-than-real-time CPU)**: [`kyutai-labs/pocket-tts`](https://github.com/kyutai-labs/pocket-tts) (`arXiv:2509.06926`, MIT code; verify gated HF CC-BY-4.0 cloning weights); see §1 Hello-World for the complete runnable script.
- **`sherpa-onnx` zero-GPU microphone dictation**: After installing `sherpa-onnx` and `sounddevice`, invoke `OnlineRecognizer.from_transducer` (`max_active_paths=8`) with `X-ASR` or Zipformer ONNX checkpoints for sub-200 ms offline streaming captions on a laptop CPU.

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

### 4.3 `[Tier 1 Single GPU]` `CosyVoice 3` & `F5-TTS` (Zero-Shot Cloning & Flow-Matching TTS)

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

### 4.4 `[Tier 1 Single GPU]` `MiDashengLM-7B` & `Audio Flamingo Next (AF-Next)` (Long-Audio Understanding)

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

### 4.5 `[Tier 1 Single GPU]` `Meta SAM Audio`, `MMAudio` & `ACE-Step 1.5` (Separation, V2A & Music)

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

### 4.6 `[Tier 2 Multi-GPU 80 GiB]` `Qwen3-Omni-30B-A3B` & `Step-Audio-R1` (33B)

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

---

## 5. Postponed Reference Catalog: 2026 Flagship Four-Layer License & Architecture Taxonomy (As of 2026-12-25)

Match the language before the device and precision. [TranscribePsy2](https://huggingface.co/blog/qvac/transcribepsy2) covers 25 European languages in its 0.6B version and eight in 250M-EU-sub. Compare latency and word error rate on their shared languages and the same device, then account for missing coverage. [Phonon](https://huggingface.co/blog/phonon-15-languages) now supports 15 languages for on-device synthesis (4.5M / 6.8M / 13M ultra-light models paired with a 2.7M codec, down to 11.5 MB total download size). Round-trip ASR errors probe intelligibility. Use paired listening to judge expression.

### 5.0 New Flagship Models & Realtime APIs (2026-12-15 to 2026-12-25) (`[B-Official Docs & Paper]`)

The eight model and API families below launched or entered incremental verification between `2026-12-15` and `2026-12-25`. Cross-check them alongside the active §5.1–§5.3 catalogs (full pricing and deprecation schedules live in [`reports/snapshots/2026-12.json`](../../../../reports/snapshots/2026-12.json) and [HB-06](06_benchmarks_errata_and_licenses.md)):

| Release Date | Model / API Family | Open / License Tier | Core Specs & Breakthroughs | Companion Chapters |
| :---: | :--- | :--- | :--- | :---: |
| `2026-12-16` | **Google `gemini-live-1` & `gemini-live-duplex-1`** | Closed commercial API | `gemini-live-1` (GA, Live Interactions `v1beta` WebRTC/WS, **95% implicit context caching**, 70+ languages / 2,000+ voices); `gemini-live-duplex-1` (native full-duplex AV peer, per-second billing: audio-only `$0.09/min`, AV `$0.105/min`, idle `$0.02/min` + background thinking tokens) | Ch. 6, 9, 10, 15, 19 |
| `2026-12-18` | **OpenAI `gpt-live-1.2`** | Closed commercial API | Adds **native full-duplex live video & screen sharing** atop `1.1`, billed per second: audio-only `$0.05/min`, AV `$0.07/min`, idle `$0.02/min` (`Quip` remains consumer-only with no API) | Ch. 6, 10, 19 |
| `2026-12-17` | **Meta `Muse Realtime Voice`** (`muse-realtime-voice-1.0`) | Closed commercial API | Primary Meta realtime voice line shifts to Muse (no Llama 5 audio as of `2026-12-25`); foreground native S2S + async background task delegation at `$0.02/min` | Ch. 6, 10 |
| `2026-12-21` | **Mistral `Voxtral 3.1`** (four models) | Commercial API (succeeds Voxtral 3) | `Mini Transcribe 3.1` (`$0.0035/min`), `Small 3.1` (`$0.004/min`), `Realtime 3.1` (`<500 ms` + EOT, `$0.008/min`), `Mini TTS 3.1` (39 langs / 43 voices, `$13/1M` chars) | Ch. 4, 5, 10 |
| `2026-12-22` | **Zyphra `ZONOS3-Small`** (+ `ZONOS3-Mini`) | **Apache-2.0** open weights | `61B` total / **`3.9B` active** (48-layer Gated DeltaNet + Global Attention + `44.1 kHz` ZAC 1 Codec) unifying TTS + ASR + Omni understanding + tool calling; `Mini` (`800M/100M`) runs on WebGPU/MLX/GGML | Ch. 5, 6 |
| `2026-12-09/10` | **Meituan `LongCat-AudioDiT2`** | **MIT** open weights | NFT + DMDR 2-step distillation hits `33.6 RTFx`, Seed-TTS-Eval `ZH CER 1.08% / ZH SIM 0.822 / EN WER 1.31% / ZH-Hard 5.01%` | Ch. 5 |
| `2026-10-26` / `12-14` | **Tencent `Hy-SimulMT-30B-A3B`** (+ `Hy-ASR 3.0`) | **Apache-2.0** open weights (S2ST) | `Hy-SimulMT-30B-A3B` open-weight realtime S2S simultaneous interpreting MoE; sibling `Hy-ASR 3.0` updated `2026-12-14` | Ch. 4 |
| `2026-12` | **Ant `Ming-3.0`** (`Ming-3.0-audio-flash` / `Ming-3.0-tts`) | **MIT** open weights | `Ming-3.0-audio-flash` `126B` sparse MoE omni audio model paired with lightweight streaming `Ming-3.0-tts` (including `Tiny` streaming tier) | Ch. 5, 6, 14 |

### 5.1 Open ASR 2026 Pareto Frontier & Speaker Diarization (Ch. 4, `[B-Official Docs & Paper]`)

| Model / Repository | Official Source & Verified Paper | Code License | Weight License | Architecture, Metrics & Commercial Notes |
| :--- | :--- | :--- | :--- | :--- |
| **IBM Granite Speech 5.0 TurboCTC** | HF: `ibm-granite/granite-speech-5.0-470m-turboctc`<br>`arXiv:2609.20104` | Apache-2.0 | **Apache-2.0** (standard) | 470M pyramidal Conformer CTC (requires `transformers>=5.16.0`), **7-Set 5.72% / 9-Set 7.41% WER @ 21,435× RTFx (H200)**; separate `-nc` variant is non-commercial |
| **Cohere Transcribe 2 / 2 Nano** | HF: `CohereLabs/cohere-transcribe-2.0` (2B / 450M) | Apache-2.0 | **Apache-2.0** | FastConformer + light decoder, 14 languages, **4.39%–4.97% EN WER**, toggleable Verbatim vs. Clean modes |
| **Voxtral Realtime** | [mistralai/mistral-common](https://github.com/mistralai/mistral-common) + `vLLM`<br>`arXiv:2602.11298` (Speech `2507.13264`) | Apache-2.0 | **Apache-2.0** (Speech/Realtime) | 3.4B LM + 970M causal encoder DSM, <500 ms `/v1/realtime`; contrast sibling `Voxtral-4B-TTS` (`2603.25551`) under **CC-BY-NC-4.0** |
| **Moonshine v2** | [moonshine-ai/moonshine](https://github.com/moonshine-ai/moonshine)<br>`arXiv:2602.12241` (v1 `2410.15608`) | MIT | **MIT** (EN & all streaming) | Ergodic Streaming Encoder decouples TTFT from utterance length for edge ASR; legacy non-streaming multilingual checkpoints use NC |
| **FireRedASR2S** | [FireRedTeam/FireRedASR](https://github.com/FireRedTeam/FireRedASR)<br>`arXiv:2603.10420` (v1 `2501.14350`) | Apache-2.0 | Apache-2.0 | Unifies `FireRedASR2` (2.89% 4-set ZH CER / 11.55% 19 dialects) + `FireRedVAD` + `FireRedLID` + `FireRedPunc` |
| **Qwen3-ASR / FunASR / X-ASR / sherpa-onnx** | [QwenLM/Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR) (`2601.21337`)<br>[modelscope/FunASR](https://github.com/modelscope/FunASR) · [k2-fsa/icefall](https://github.com/k2-fsa/icefall) | Apache-2.0 / MIT | Apache-2.0 / FunASR Model Lic | `Qwen3-ASR` ships 0.6B/1.7B + forced aligner; `X-ASR` external Hub checkpoint `GilgameshWind/X-ASR-zh-en` exports directly to `sherpa-onnx` |
| **VibeVoice-ASR** | [microsoft/VibeVoice](https://github.com/microsoft/VibeVoice)<br>`arXiv:2601.18184` | MIT | MIT | 7.5 Hz continuous tokens run single-pass hour-scale speaker-attributed ASR + joint diarization without chunk-stitching errors |
| **Streaming Sortformer v2 / v2.1** | [NVIDIA/NeMo](https://github.com/NVIDIA/NeMo)<br>`arXiv:2507.18446` (Granary `2505.13404` ecosystem) | Apache-2.0 | **v2: CC-BY-4.0**<br>**v2.1: NVIDIA Open Model Lic** | **License correction**: Both v2 and v2.1 allow **commercial use** (only offline v1 `2409.06656` was CC-BY-NC-4.0); >200× RTFx streaming |
| **pyannote.audio, DiariZen & EEND** | [pyannote/pyannote-audio](https://github.com/pyannote/pyannote-audio) (`1911.01255`)<br>[BUTSpeechFIT/DiariZen](https://github.com/BUTSpeechFIT/DiariZen) (`2409.09408`) | MIT / Apache-2.0 | **pyannote 3.1: MIT**<br>**community-1: CC-BY-4.0**<br>**DiariZen (2026 weights): CC-BY-NC-4.0 (`L28`)** | **License correction**: Both `3.1` and `community-1` are HF-gated yet **commercially permissible** (not NC); `DiariZen` fuses WavLM + EEND (`1909.05952`), but its 2026 pretrained weights are **CC-BY-NC-4.0** (non-commercial; see `L28`) |

### 5.2 Omni-Modal & Audio Understanding / Reasoning LMs (Ch. 6, 7, 9, 14, `[B-Official Docs & Paper]`)

| Model / Repository | Official Source & Verified Paper | Code License | Weight License | Architecture, Metrics & Commercial Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Qwen3-Omni / Qwen3.5-Omni / Qwen3.8-Omni-Flash** | [QwenLM/Qwen3-Omni](https://github.com/QwenLM/Qwen3-Omni) (`2509.17765`)<br>`2604.15804` (3.5) · `2609.25611` (3.8) | Apache-2.0 | Qwen3-Omni: Apache-2.0<br>3.5/3.8: API + open harnesses | `Qwen3-Omni` ships Instruct/Thinking/Captioner (~35.3B full bundle); `3.5-Omni` (3:1 GDN MoE + ARIA, MMAU 82.2%); `3.8-Omni-Flash` (1M ctx, Daily-Omni 85.10%, `Qwen-MM-Plugins`/`Qwen-Live-Harness`) |
| **Audio Flamingo 3 & Audio Flamingo Next (AF-Next)** | [NVIDIA/audio-flamingo](https://github.com/NVIDIA/audio-flamingo)<br>AF3 `2507.08128` · **AF-Next `2604.10905`** | MIT | **NVIDIA OneWay NC** | `AF-Next` scales to **30-min** audio + Temporal Audio CoT: MMAU **75.76%**, MMAR **63.0%**, MMAU-Pro **58.7%**; weights strictly non-commercial |
| **Step-Audio-R1 / R1.1 / R1.5 & StepAudio 3** | [stepfun-ai/Step-Audio-R1](https://github.com/stepfun-ai/Step-Audio-R1) (`2511.15848`)<br>R1.5 `2604.25719` · StepAudio 3 `2609.14005`/`12945`/`16034` | Apache-2.0 | R1: Apache-2.0<br>R1.5: closed weights; check 3 cards | **Version split**: `R1.1` = Dual-Brain streaming; **`R1.5` (`2604.25719`)** = Audio RLHF escaping the RLVR trap. **`StepAudio 3`** spans `Realtime` (Think-While-Speaking, FDB 98.9), `Gen` (unified RVQ), and `Music` (`ABC-CoT`) |
| **Fun-Audio-Chat (8B / 30B-A3B / Duplex)** | [FunAudioLLM/Fun-Audio-Chat](https://github.com/FunAudioLLM/Fun-Audio-Chat)<br>`arXiv:2512.20156` | Apache-2.0 | **Apache-2.0** | Dual-Resolution speech + Core-Cocktail; 8B scores VoiceBench 83.21%, 30B-A3B scores MMAU 77.9% / MMAU-Pro 59.9%; commercial-friendly |
| **MiDashengLM Trilogy (Base 7B / Gen / Spatial)** | [xiaomi-research/dasheng-lm](https://github.com/xiaomi-research/dasheng-lm) (`2508.03983`)<br>Gen `2608.11804` · Spatial `2610.11156` | Apache-2.0 | **Apache-2.0** (all three) | Dasheng encoder + general audio captions (4× faster TTFT); `-Gen` adds AR flow-matching generation; `-Spatial` adds binaural DOA/distance/motion |
| **LFM2 / LFM2.5 / LFM3-Audio** | [Liquid4All/liquid-audio](https://github.com/Liquid4All/liquid-audio)<br>`arXiv:2511.23404` | LFM Open Lic v1.0 | **LFM Open Lic v1.0 (10M USD revenue cap)** | Edge hybrid gated short-conv + GQA interleaved S2S (1.5B–2B + 74M `LiquidCodec`); free commercial only for orgs with **$\le$ 10M USD** annual revenue |
| **Gemma 4 (Audio-Capable Subset)** | [google-deepmind/gemma](https://github.com/google-deepmind/gemma)<br>`arXiv:2607.02770` | Apache-2.0 | **Apache-2.0** | **Critical scope**: **ONLY `E2B`, `E4B`, and `12B Unified`** (encoder-free patches) support native audio; `26B-A4B` and `31B` are Vision+Text ONLY |

### 5.3 TTS, Voice Conversion, V2A Foley & Music Generation Flagships (Ch. 5, 8, `[B-Official Docs & Paper]`)

| Model / Repository | Official Source & Verified Paper | Code License | Weight License | Architecture, Metrics & Commercial Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Qwen3-TTS / CosyVoice 3** | [QwenLM/Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) (`2601.15621`)<br>[FunAudioLLM/CosyVoice](https://github.com/FunAudioLLM/CosyVoice) (`2505.17589`) | Apache-2.0 | **Apache-2.0** | `Qwen3-TTS-12Hz` hits 97 ms TTFA; `CosyVoice 3` pairs 25 Hz FSQ + causal flow matching (keep 0.5B and 1.5B harnesses strictly separated) |
| **Higgs Audio v2 / v3** | [boson-ai/higgs-audio](https://github.com/boson-ai/higgs-audio) | Custom | **Boson Community/NC + Llama 3 terms** | v2 (5.8B DualFFN) hits 75.7% emotion win rate; v3 (4B, 25 fps, 100+ langs) supports inline emotion/SFX tags and SGLang-Omni serving |
| **Kyutai Pocket TTS (CALM)** | [kyutai-labs/pocket-tts](https://github.com/kyutai-labs/pocket-tts)<br>`arXiv:2509.06926` | MIT | MIT (check gated CC-BY-4.0 cloning ckpts) | ~100M Continuous Audio LM running faster than real time purely on laptop CPU with voice-prompt cloning |
| **Supertonic-3** | [supertone-oss-archive/supertonic](https://github.com/supertone-oss-archive/supertonic)<br>`arXiv:2503.23108` | MIT | **BigScience Open RAIL-M** | 66M–99M G2P-free flow-matching ONNX CPU TTS across 31+ languages; review RAIL-M use restrictions |
| **Fish Audio S2-Pro & Drama 3** | [fishaudio/fish-speech](https://github.com/fishaudio/fish-speech)<br>S2 `2603.08823` · Drama 3 `2610.18010` | Apache-2.0 / FACL | **S2-Pro: Fish Audio Research License (0 free commercial quota)**<br>**Drama 3: FACL v1.0/1.1 (`<$500k` combined annual revenue, no Hosted Service)** | Keep four license tiers distinct: `S2-Pro` is non-commercial, `OpenAudio S1/S3 Pro` are closed APIs, and `Drama 3` targets multi-character dramatic dialogue synthesis |
| **Vevo & Vevo2 / F5-TTS** | [open-mmlab/Amphion](https://github.com/open-mmlab/Amphion) (`2502.07243` / `2508.16332`)<br>[SWivid/F5-TTS](https://github.com/SWivid/F5-TTS) (`2410.06885`) | MIT | **CC-BY-NC-4.0** (Emilia lineage) | `Vevo` unifies zero-shot VC/TTS via self-supervised disentanglement (`Vevo2` adds singing); `F5-TTS` is the classic OT-CFM DiT baseline |
| **MMAudio / ThinkSound / Kling-Foley** | [hkchengrex/MMAudio](https://github.com/hkchengrex/MMAudio) (`2412.15322`)<br>[QwenAudio/ThinkSound](https://github.com/QwenAudio/ThinkSound) (`2506.21448`)<br>Kling-Foley `2506.19774` | MIT / Apache-2.0 / Closed | **NC / Stability VAE trap** / Open eval | `MMAudio` jointly trains V2A flow matching; `ThinkSound` adds CoT V2A (watch Stability VAE license); `Kling-Foley` offers MM-DiT Foley + `Kling-Audio-Eval` |
| **YuE2 / ACE-Step 1.5 / DiffRhythm 2 / Stable Audio Open Small** | [YuE](https://github.com/multimodal-art-projection/YuE) (`2609.33757`) · [ACE-Step-1.5](https://github.com/ace-step/ACE-Step-1.5) (`2602.00744`)<br>[DiffRhythm2](https://github.com/ASLP-lab/DiffRhythm2) (`2510.22950`) · [stable-audio-tools](https://github.com/Stability-AI/stable-audio-tools) (`2505.08175`) | Apache-2.0 / **MIT** | **ACE-Step 1.5: MIT**; YuE2 corp NC; **DiffRhythm 2 Apache-2.0 main ckpt + NC `MuQ-MuLan-large` dep (`L27`)**; Stable Audio <1M USD ARR | `YuE2` uses AR-NAR MoT symbolic score planning; `ACE-Step 1.5` pairs planning LM + DiT; `DiffRhythm 2` uses 5 Hz VAE + semi-AR Block Flow Matching (replace or strip default NC `MuQ-MuLan-large` dependency for commercial use; see `L27`); `Stable Audio Open Small` (341M) runs on phone CPU <8 s |
| **Meta SAM Audio** | [facebookresearch/sam-audio](https://github.com/facebookresearch/sam-audio)<br>`arXiv:2512.18099` | **SAM License** | **SAM License (HF gated)** | 48 kHz DAC-VAE dual-track flow matching with text, visual, and span separation prompts |

---

## 6. Canonical Quantitative Benchmark Pointer & `2026-12` Protocol Guardrails (`[B-Official Docs & Paper]`)

To uphold single-source discipline and prevent silent drift across duplicated leaderboard tables, this handbook no longer duplicates full Open ASR, Seed-TTS-Eval, MMAU/MMAR, or audio-generation matrices. Consult the canonical sources directly:

- **Machine-Readable Canonical Baseline**: [`reports/snapshots/2026-12.json`](../../../../reports/snapshots/2026-12.json) (Matrices 1–7 covering Open ASR, Seed-TTS / EmergentTTS, Neural Codecs, Audio Understanding & Reasoning, Full-Duplex & Voice Agents, Omni & Long Audio, and V2A/Music/Separation).
- **Human-Readable Master Catalog**: [`06_benchmarks_errata_and_licenses.md`](06_benchmarks_errata_and_licenses.md) (`HB-06` §1A/§1B single-entity dataset & benchmark registries, §2 snapshots, and §3 four-layer license audit).

When comparing reproduction runs against those canonical tables, enforce four 2026 protocol boundaries:

1. **Open ASR Dual-Suite Split & 2026 Pareto Frontier**: Keep the legacy 8-dataset English average separate from the revised 2026 suite including noisy **URGENT24**. `IBM Granite Speech 5.0 TurboCTC` (`2609.20104`, paper 7-Set 5.72% / 2026 9-Set 7.41% WER @ 21,435× RTFx) and `Cohere Transcribe 2` (4.39%–4.97% WER) now define the open accuracy-throughput frontier.
2. **CosyVoice 3 Cross-Harness Separation**: `Qwen3-TTS` (`2601.15621`) Tab. 5 reports `CosyVoice 3` RL at `1.45% EN / 0.71% ZH`, whereas the `VoxCPM` 1.5B harness reports `2.22% EN / 1.12% ZH / SIM-o 0.781`. Never merge metrics across different checkpoints (`0.5B` vs `1.5B`) or text normalizers on one row.
3. **MMAU Split Versioning & 2026 Reasoning Baselines**: Original `test-mini` and revised `v05.15.25` diverge by 5–6 pp on identical checkpoints; lock split labels when comparing `Audio Flamingo Next` (MMAU 75.76% / MMAR 63.0% / MMAU-Pro 58.7%), `Fun-Audio-Chat-30B-A3B` (MMAU 77.9% / MMAU-Pro 59.9%), `MiDashengLM-7B`, `Qwen3.5/3.8-Omni`, and `StepAudio 3`; polyphonic event-counting blind spots are analyzed in [`fig161`](../../../../figures_en/fig161_ch07_event_counting_polyphonic_blindspot.png).
4. **Audio/Music Proxy Metric Red Line**: For V2A Foley (`MMAudio`, `ThinkSound`, `Kling-Foley`) and full-song generation (`YuE2`, `ACE-Step 1.5`, `DiffRhythm 2`), proxy metrics (`FAD`, `CLAP`, `DeSync`) never replace human blind listening or end-to-end AV offset audits.

### Further Navigation

- **[Chapter 6: Multi-Stream Omni-Modal Architectures](../../../../chapters_en/06_multistream-omni-architectures.md)** & **[Chapter 4: Streaming ASR, Speech Translation & Diarization](../../../../chapters_en/04_asr-translation-speaker.md)**: Thinker–Talker and streaming ASR stabilizer alignment appear in [`fig28`](../../../../figures_en/fig28_ch05_post_asr_stabilizer.png) and [`fig105`](../../../../figures_en/fig105_concept_rnnt_lattice_stabilizer.png).
- **[Chapter 5: Neural TTS, Zero-Shot Cloning & Flow Matching](../../../../chapters_en/05_tts-speech-generation.md)** & **[Chapter 8: Music, SFX, AV Generation & Separation](../../../../chapters_en/08_music-sfx-av-generation.md)**: Masked OT-CFM and Sway-CFG sampling paths are illustrated in [`fig147`](../../../../figures_en/fig147_concept_masked_otcfm_sway_cfg.png).
- **[Chapter 7: General Audio Understanding, Reasoning & Event Grounding](../../../../chapters_en/07_audio-understanding-reasoning.md)** & **[Chapter 17: Continuous Latent & Block-Diffusion Audio LMs](../../../../chapters_en/17_continuous-and-diffusion-audio-lm.md)**: Inverted scaling and MGRD appear in [`fig111`](../../../../figures_en/fig111_concept_inverted_scaling_mgrd.png), polyphonic counting blind spots in [`fig161`](../../../../figures_en/fig161_ch07_event_counting_polyphonic_blindspot.png), and block-diffusion KV masks in [`fig167`](../../../../figures_en/fig167_concept_block_diffusion_kv_masks.png).

---

## References

1. Xu J., et al. (Qwen Team). *Qwen3-Omni* (`arXiv:2509.17765`); Shi X., et al. (Qwen Team). *Qwen3-ASR* (`arXiv:2601.21337`); Hu H., et al. (Qwen Team). *Qwen3-TTS* (`arXiv:2601.15621`); Qwen Team. *Qwen3.5-Omni* (`arXiv:2604.15804`); *Qwen3.8-Omni* (`arXiv:2609.25611`).
2. IBM Research. *Granite Speech 5.0 TurboCTC* (`arXiv:2609.20104`); Mistral AI. *Voxtral* (`arXiv:2507.13264`); *Voxtral Realtime* (`arXiv:2602.11298`); *Voxtral TTS* (`arXiv:2603.25551`).
3. Moonshine AI. *Moonshine v1* (`arXiv:2410.15608`); *Moonshine v2* (`arXiv:2602.12241`); FireRedTeam. *FireRedASR* (`arXiv:2501.14350`); *FireRedASR2S* (`arXiv:2603.10420`); Lin Z., et al. *X2Streaming-ASR* (`arXiv:2609.08672`).
4. Koluguri N. R., et al. (NVIDIA). *Granary* (`arXiv:2505.13404`); Medennikov I., Park T., et al. *Streaming Sortformer* (`arXiv:2507.18446`); Park T., et al. *Sortformer* (`arXiv:2409.06656`).
5. Fujita Y., et al. *EEND* (`arXiv:1909.05952`); Bredin H., et al. *pyannote.audio* (`arXiv:1911.01255`); Han J., Landini F., et al. *DiariZen* (`arXiv:2409.09408`); Microsoft. *VibeVoice-ASR* (`arXiv:2601.18184`).
6. Goel A., et al. (NVIDIA). *Audio Flamingo 3* (`arXiv:2507.08128`); Ghosh S., et al. (NVIDIA). *Audio Flamingo Next* (`arXiv:2604.10905`).
7. StepFun Audio Team. *Step-Audio-R1* (`arXiv:2511.15848`); *Step-Audio-R1.5* (`arXiv:2604.25719`); *StepAudio 3 Realtime* (`arXiv:2609.14005`), *Gen* (`arXiv:2609.12945`), *Music* (`arXiv:2609.16034`).
8. Tongyi Fun Team. *Fun-Audio-Chat* (`arXiv:2512.20156`); Xiaomi Research. *MiDashengLM* (`arXiv:2508.03983`), *-Gen* (`arXiv:2608.11804`), *-Spatial* (`arXiv:2610.11156`); Liquid AI. *LFM2* (`arXiv:2511.23404`); Google DeepMind. *Gemma 4* (`arXiv:2607.02770`).
9. Du Z., et al. *CosyVoice 3* (`arXiv:2505.17589`); Chen Y., et al. *F5-TTS* (`arXiv:2410.06885`); Kyutai. *CALM / Pocket TTS* (`arXiv:2509.06926`); Supertone. *SupertonicTTS* (`arXiv:2503.23108`); Fish Audio. *Fish Audio S2* (`arXiv:2603.08823`), *Drama 3* (`arXiv:2610.18010`); Zhang X., et al. *Vevo* (`arXiv:2502.07243`), *Vevo2* (`arXiv:2508.16332`).
10. Meta AI. *SAM Audio* (`arXiv:2512.18099`); Cheng H. K., et al. *MMAudio* (`arXiv:2412.15322`); QwenAudio. *ThinkSound* (`arXiv:2506.21448`); Kuaishou. *Kling-Foley* (`arXiv:2506.19774`); M-A-P. *YuE2* (`arXiv:2609.33757`); ACE-Step. *ACE-Step 1.5* (`arXiv:2602.00744`); ASLP-lab. *DiffRhythm 2* (`arXiv:2510.22950`); Stability AI. *Stable Audio Open Small* (`arXiv:2505.08175`).
