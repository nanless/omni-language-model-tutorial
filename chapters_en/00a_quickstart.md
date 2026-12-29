# Quickstart: Zero-GPU Setup, First Prototype, and Five Hardware VRAM Tiers

🌐 [简体中文](../chapters/00a_quickstart.md) ｜ **English**

> **Reading Pace**: 20 min close reading · 5 min listening · 20 min hands-on setup and VRAM budgeting
>
> **Skip-to-Audio-Delta (for LLM Engineers)**: Already comfortable with Python virtual environments and inference memory math? Run `omni_lab.py doctor` and `toy 01 / 02` in Section 1, check the `first_omni_lab` parameter table in Section 2, verify the four binary-GiB VRAM formulas in Section 3, and move straight to [00b Sound I/O and Spectrograms](00b_sound-io-and-spectrograms.md) or [Chapter 1](01_problem-definition.md).

Beginners rarely stall on speech language models because the math is impossible. They stall because they spend hours fighting GPU drivers before ever hearing what a broken waveform sounds like, or they cannot tell what fits on their laptop versus a rented GPU. This quickstart skips multi-gigabyte downloads and completes three concrete tasks: audition our 3.20-second cafe Hero Clip and set up a pure-NumPy zero-GPU environment in three minutes; run your first audio mini-prototype and tweak four knobs; and size five local hardware tiers using four exact binary-GiB VRAM formulas.

---

<a name="sec-1"></a>

## 1. Hear Sound Break First, Then Set Up Your Zero-GPU Workbench in Three Minutes

Turning natural speech into a low-latency spoken reply passes through five linked stages: sampling air pressure into discrete numbers, slicing short frames of energy, compressing them into low-frame-rate discrete codes, feeding them into a multimodal backbone, and converting output codes back into playable air pressure.

![How Sound Becomes LLM Tokens and Speaks Back: 00a Quickstart Overview Pipeline](../figures_en/svg/svg_00a_wave_to_token.svg)

Trace the pipeline above from left to right. Acoustic front-ends and low-rate codecs first compress `256 kbps` raw speech down to a `12.5 Hz` sequence, and native full-duplex removes serial text handoffs to cut end-to-end first-audio response from `1,150 ms` down to `320 ms`. Because output codes are only integers, a **vocoder** or paired waveform decoder turns them back into smooth sound waves (covered in `Vol.2 Ch12` and `Vol.3 Ch17`).

### Step 1: Audition the 3.20-Second Cafe Hero Clip and Browser Counterexamples

One shared 3.20-second utterance threads through the entire course: a `16 kHz` mono 16-bit PCM cafe order exported under matched `-18 dBFS` group gain. In Mandarin, the speaker asks to cancel order forty-two, pauses with a sharp breathy hiss, and changes their mind to send it to the third-floor cafe. Its parallel English master says *"Please cancel order forty-two... wait, actually send it to the third-floor cafe."* In barely three seconds, it packs pitch contours, crisp high-frequency sibilants, spoken numbers, and a mid-sentence self-correction pause.

> **Auditory Walkthrough** (lower headphone or speaker volume before pressing play; all Mandarin hero mixes share one exact export gain):
>
> - **Clean Mandarin Reference (`3.20 s`)**: [hero_zh_cafe_clean_3200ms.wav](../assets/audio/v2/hero/hero_zh_cafe_clean_3200ms.wav) — listen for crisp high-frequency sibilants, clear four-tone movement, and the hesitation pause.
> - **Parallel English Reference (`3.20 s`)**: [hero_en_cafe_clean_3200ms.wav](../assets/audio/v2/hero/hero_en_cafe_clean_3200ms.wav) — focus on the sharp `/s/` onsets in *"cancel"* and *"send"* plus the mid-sentence pause.
> - **Light Cafe Noise Mix (`+10 dB` SNR)**: [hero_cafe_mix_snr10db.wav](../assets/audio/v2/hero/hero_cafe_mix_snr10db.wav) — background chatter enters while every spoken word remains effortless to follow.
> - **Heavy Cafe Noise Mix (`+5 dB` SNR)**: [hero_cafe_mix_snr5db.wav](../assets/audio/v2/hero/hero_cafe_mix_snr5db.wav) — linearly mixed with public-domain restaurant ambience so you hear soft high-frequency consonants get masked.

Next, without installing anything, expand **Lab 1** below. Drag compression depth $Q$ from `1` up to `2, 4, 8` to hear harsh metallic quantization grit fade away, then toggle the Mandarin four-tone counterexample to hear how overly aggressive compression flattens pitch into robotic speech.

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab01_mel_rvq_codec.html?lang=en&embed=1" data-sim-title="Multi-Layer Speech Codec Live Simulator">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">Interactive Micro-Simulator: Multi-Layer Discrete Speech Codec · Lab 1<span class="sim-embed-sub">Drag codebook depth Q (1 to 8) and toggle the Mandarin four-tone counterexample to hear quantization grit fade and pitch collapse</span></div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Expand Interactive Simulator</button>
      <a href="../assets/readme/lab/lab01_mel_rvq_codec.html?lang=en">Open in New Window</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

You can also open [Lab 4 (Full-Duplex Latency and Barge-In)](../assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en) and the homepage [four curated failure A/B strips](../site_en/index.html#course-play) to hear four classic failure modes side by side:

| Homepage Contrast | What to Focus On | Broken Sound vs. Fixed Sound | Home Volume |
|---|---|---|---|
| **Strip 1 · Chunk Seam Clicks** | Every `0.16 s` boundary beat | Hard chunk cuts emit sharp *"tick, tick"* clicks; `16 ms` overlapping fade cuts boundary jumps `27.2x` | `Vol.2 Ch12` |
| **Strip 2 · Backchannel vs. Barge-In** | Headphones: *"uh-huh"* vs. real cut-in | Good duplex holds the floor on *"uh-huh"* and yields in `150 ms` on real cut-ins; bad gating stops on every murmur | `Vol.3 Ch18` |
| **Strip 3 · Coarse Vocoder Quantization** | Vowel tails and crisp sibilants | Naive `4-bit` (`INT4`) quantization adds continuous metallic buzz; protecting sensitive layers restores `+27.3 dB` | `Vol.3 Ch21` |
| **Strip 4 · Flattened Four Tones** | Four `/ma/` syllables in sequence | Pitch contours collapse into one flat line, merging four distinct Mandarin meanings into one robotic tone | `Vol.2 Ch12` |

> **Two Everyday Terms in Plain English**: **Overlap-Add (`OLA`)** leaves a short overlapping fade zone between neighboring audio chunks, fading the previous chunk out while fading the next chunk in to erase rhythmic boundary clicks. **Standard `4-bit` (`INT4`) quantization** compresses 16-bit decimal weights down to 16 coarse integer steps and cuts memory roughly fourfold. However, applying it blindly to delicate waveform output layers triggers metallic buzz.

### Step 2: Build `.venv` in Three Minutes and Run `doctor` Plus `toy 01 / 02`

Only five top-level folders matter day to day: `chapters_en/` (English chapters; Chinese in `chapters/`), `exercises_en/` (standalone exercise workbooks), `codes/` (pure-NumPy kernels, `codes/toys/` micro-toys, and `HB-00`–`HB-07` handbooks), `assets/` (bundled audio clips and offline browser tools), and `scripts/` (the unified `omni_lab.py` launcher and preview server).

Running every zero-GPU micro-toy and chapter script requires only Python `3.10+` (`3.12+` recommended) and `numpy>=1.26`—zero PyTorch and zero GPU drivers. Install `requirements.txt` only if you plan to redraw figures, rebuild the static site, or compile PDFs. From the repository root, run (on Windows PowerShell, substitute `py -3.12 -m venv .venv` and `.\.venv\Scripts\python.exe`):

```bash
python3 -m venv .venv && .venv/bin/python -m pip install --upgrade pip && .venv/bin/python -m pip install -e .
# Optional zero-GPU publishing stack (figures, static site, PDF):
# .venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/omni_lab.py doctor
.venv/bin/python scripts/omni_lab.py toy 01
.venv/bin/python scripts/omni_lab.py toy 02
```

All three commands finish in seconds on an ordinary CPU and print verified listening metrics:

| Command | Target Failure Mode on the 3.20 s Hero Clip | Measured Result and Listening Cue |
|---|---|---|
| `omni_lab.py doctor` | 10-second check of Python, NumPy, players, bundled clips, and micro-toys | Prints `[PASS]` across every check in under `0.5 s` |
| `omni_lab.py toy 01` | Naive `4x` decimation aliasing and `4 ms / 32 ms / 128 ms` window trade-offs | Naive `4x` decimation crashes to **`-1.6 dB`** SNR (metallic chirps); under matched sparse pruning, `32 ms` hits **`+12.5 dB`**, `4 ms` drops to **`+7.0 dB`** (blurry pitch), and `128 ms` drops to **`+10.2 dB`** (gap leakage `0.0164`); unpruned `25 ms` overlap reconstruction hits **`+101.6 dB`** |
| `omni_lab.py toy 02` | Single-layer coarse quantization buzz and `160 ms` hard-cut seam clicks vs. smooth fade | Single-layer encoding scores **`4.6 dB`** (harsh grit) while 4 layers recover to **`9.8 dB`**; `160 ms` hard cuts average a **`0.1038`** seam jump (clicks), while `50%` overlapping cross-fade drops jumps `4.4x` to **`0.0234`** (`+9.7 dB` SNR) |

Each micro-toy exports matched `-18 dBFS` group-gain `.wav` files so loudness changes never bias your ears. You can even pass your own 3-second mono WAV recording to hear it degrade:

```bash
.venv/bin/python scripts/omni_lab.py toy 01 --out /tmp/toy01
.venv/bin/python scripts/omni_lab.py toy 02 --out /tmp/toy02 --in your_voice.wav
```

---

<a name="sec-2"></a>

## 2. Your First Zero-GPU Audio Prototype: Vowels, Multi-Layer Compression, and Latency Budget

Now spend ten minutes running the course's first end-to-end pure-NumPy prototype. One compact CPU script connects **four-vowel synthesis -> 100 Hz spectrogram -> frame pooling -> 8-layer residual compression -> first-audio latency (`TTFA`) comparison**, letting you see how sampling, frame rate, bitrate, distortion, and delay pull against each other.

Keep five plain terms in mind before running the script. **PCM** means raw uncompressed pressure samples, while **fundamental frequency ($f_0$)** counts vocal-fold vibrations per second to set perceived pitch. **Formants ($F_1, F_2, F_3$)** are vocal-tract resonances that separate `/a/`, `/i/`, `/u/`, and `/e/`. Slicing audio into short chunks uses a **window length** and steps forward by a **hop**, while **multi-layer residual compression** uses Layer 1 for the rough outline and extra layers to repair leftover error.

![Figure 165: 15-minute quickstart lab signal flow from vowel waveform through Log-Mel, downsampling, and multi-layer compression to full-duplex TTFA comparison](../figures_en/fig165_concept_quickstart_lab_pipeline.png)

Figure 165 maps every array dimension. A `40,960`-sample synthetic four-vowel clip (`2.56 s` at `16 kHz`) converts into `254` frames of `100 Hz` spectrogram (`400`-sample window, `160`-sample hop), merges `2x` down to `127` frames at `50 Hz`, evaluates `Q = 1..8` compression stages, and contrasts `1,150 ms` classic cascade latency against `320 ms` native full-duplex response.

### Two Quick Mental Checks Before Running Code

First, check **discrete bitrate and frame cadence**. Merging `100 Hz` frames by `2x` yields a `50 Hz` token rate (one step every `1 / 50 = 20 ms`). With `V_q = 8` codes per layer (`3` bits each), total bitrate is `50 * Q * 3 = 150 * Q bps`, giving **`0.15`, `0.30`, `0.60`, and `1.20 kbps`** for `Q = 1, 2, 4, 8`—more than `200x` smaller than `256 kbps` raw `16 kHz` audio. Applied to a real `12.5 Hz` streaming codec (`8` layers, `2,048` codes = `11` bits per layer), total bitrate is `12.5 * 8 * 11 = 1,100 bps` (`1.1 kbps`), compressing `256 kbps` audio by **`233x`** and `24 kHz` (`384 kbps`) audio by **`349x`**.

Counting unpadded frames is equally intuitive: an array of length $N$ sliced with window $N_{\mathrm{win}}$ and hop $H$ produces $1 + \lfloor (N - N_{\mathrm{win}}) / H \rfloor$ frames. Picture a 10-slot ruler ($N=10$, window `4`, hop `2`): Frame 1 occupies slots `0..3`, leaving `6` slots for `6 / 2 = 3` more shifts, or `4` frames total:

```text
Sample index: 0  1  2  3  4  5  6  7  8  9
Frame 1:    [0..3]
Frame 2:          [2..5]
Frame 3:                [4..7]
Frame 4:                      [6..9]   -> 1 + (10 - 4) / 2 = 4 frames
```

Second, check the **first-audio speedup ratio**. A classic serial cascade stacks silence waiting (`300 ms`), transcription (`200 ms`), first language-model word (`350 ms`), first speech packet (`220 ms`), and network (`80 ms`) into **`1,150 ms`**. Native full-duplex stacks causal encoding (`80 ms`), dual-stream backbone (`100 ms`), causal decoding (`60 ms`), and network (`80 ms`) into **`320 ms`**—a **`3.59x`** speedup where the cascade's silence wait alone nearly equals the entire full-duplex turn.

### Run the Prototype, Sweep Four Knobs, and Audit Your Own WAV

Execute both commands from the repository root (`first_omni_lab.py` writes `first_vowel.wav` and prints `Q = 1, 2, 4, 8` metrics; `omni_lab.py run quickstart` reproduces Figure 0's `25 Hz` sweep):

```bash
.venv/bin/python -m codes.chapters.ch00.first_omni_lab --save-wav
.venv/bin/python scripts/omni_lab.py run quickstart --lang en
```

The source lives in [`codes/chapters/ch00/first_omni_lab.py`](../codes/chapters/ch00/first_omni_lab.py), and you can call it from Python in 12 lines:

```python
from pathlib import Path
from codes.chapters.ch00.first_omni_lab import run_first_omni_lab

res = run_first_omni_lab(
    fs=16000, dur=2.56, n_fft=400, hop=160, pool=2,
    bits=3, q_max=8, vad_eot=300.0,
    save_wav_path=Path("first_vowel.wav"), quiet=True,
)
print(f"Token rate: {res['token_rate_hz']:.1f} Hz ({res['token_frames']} frames, first group {res['first_group_ms']:.1f} ms)")
for st in res["stages"]:
    if st["q"] in (1, 2, 4, 8):
        print(f"Q={st['q']}: {st['bitrate_kbps']:.2f} kbps | Mel SNR={st['mel_snr_db']:.2f} dB")
print(f"TTFA speedup: {res['speedup_x']:.2f}x ({res['cascaded_ms']:.0f} ms vs {res['duplex_ms']:.0f} ms)")
```

Three clear rules jump out immediately: `2x` pooling (`50 Hz`, `127` frames, `35.0 ms` first-group wait) cuts attention memory to `1/4`; adding layers brings diminishing SNR gains (`6.86 dB` at `Q=1`, `8.99 dB` at `Q=2`, `12.22 dB` at `Q=4`, `15.19 dB` at `Q=8`) at a fixed `20.0 ms` cadence; and full-duplex beats the cascade by `3.59x`. Lower your volume and play `first_vowel.wav` to hear the `/a/ -> /i/ -> /u/ -> /e/` glide.

Now append each flag below to `.venv/bin/python -m codes.chapters.ch00.first_omni_lab` to observe four core trade-offs directly:

| Mini-Experiment | Flag to Append | Measured Shift | Engineering Trade-Off and Home Volume |
|---|---|---|---|
| **Exp A · Single Layer Only** | `--q-max 1` | Bitrate drops `8x` (`1.20 -> 0.15 kbps`), SNR plunges `-8.33 dB` (`15.19 -> 6.86 dB`) | Extreme compression strips timbre and pitch contour (`Vol.2 Ch12`) |
| **Exp B · Squeeze to 12.5 Hz** | `--pool 8` | Frames drop `127 -> 31`, bitrate drops `4x` (`0.30 kbps`), SNR dips `-2.13 dB`, first group grows to `95 ms` | Lower frame rates slash compute while lengthening initial buffering (`Vol.2 Ch12`) |
| **Exp C · One Fewer Bit/Layer** | `--bits 2` | Codes per layer halve (`8 -> 4`), `Q=8` SNR drops `-2.98 dB` (`12.21 dB`), `Q=1` falls to `3.71 dB` | Coarser steps sharpen audible quantization grit (`Vol.2 Ch12`) |
| **Exp D · Longer Silence Wait** | `--vad-eot 700` | Cascade TTFA swells to `1,550 ms`, full-duplex holds `320 ms`, speedup widens to `4.84x` | Longer silence wait avoids early cutoffs yet stalls dialogue (`Vol.3 Ch18`) |

Before moving on, audit the bundled cafe clip—or a 3-second WAV of your own voice—with this **10-line zero-dependency self-recording check**:

```python
import sys, wave, numpy as np
path = sys.argv[1] if len(sys.argv) > 1 else "assets/audio/v2/hero/hero_zh_cafe_clean_3200ms.wav"
with wave.open(path, "rb") as wf:
    sr, ch = wf.getframerate(), wf.getnchannels()
    x = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).reshape(-1, ch) / 32768.0
mono = x.mean(axis=1)
rms_dbfs = 20.0 * np.log10(max(float(np.sqrt(np.mean(mono ** 2))), 1e-12))
peak, clips = float(np.max(np.abs(mono))), int(np.sum(np.abs(mono) >= 0.999))
print(f"SR={sr} Hz | ch={ch} | dur={len(mono)/sr:.2f} s | RMS={rms_dbfs:.2f} dBFS | peak={peak:.3f} | clips={clips}")
```

On the bundled cafe clip, this prints `SR=16000 Hz | ch=1 | dur=3.20 s | RMS=-18.38 dBFS | peak=0.683 | clips=0`. If your own recording shows `clips > 0`, lower your microphone input gain until peaks stay under `0.85`.

---

<a name="sec-3"></a>

## 3. Five Local Hardware Tiers and Four Binary-GiB VRAM Formulas

Every core experiment in Vol.0 through Vol.7 runs on a CPU laptop. Still, as soon as you want to load open-weight speech recognition, local speech synthesis, or a 7B omni-modal model, one practical question decides your plan: **will it fit in memory, and how many concurrent audio streams can it serve?**

Before sizing any machine, lock down one unit convention (Notation Rule `N7` in [Appendix A](38_appendix-symbols-math.md)). GPU drivers and operating systems allocate memory in **binary gibibytes (`GiB`)**, where $1\ \mathrm{GiB} = 2^{30} = 1{,}073{,}741{,}824$ bytes, whereas box stickers often quote decimal gigabytes (`12 GB`, `24 GB`, and `80 GB` convert to roughly `11.18 GiB`, `22.35 GiB`, and `74.51 GiB`, though some `80 GB` datacenter cards expose nearly `79.2 GiB` in `nvidia-smi`). Doing every budget in binary `GiB` prevents surprise out-of-memory crashes.

### Four Binary-GiB VRAM Formulas

Let $P = P_B \times 10^9$ be the model parameter count, where $P_B$ is the size in billions of parameters (for example, $P_B = 7$ for a 7B model). Four compact formulas cover standard `BF16` inference, `4-bit` (`INT4`) quantized inference, lightweight parameter-efficient fine-tuning, and exact single-GPU inference budgets with KV cache and runtime headroom.

#### Formula 1: `BF16` Inference Weights and Single-Stream Rule of Thumb (`2.2 P_B`)

$$
M_{\mathrm{wt,bf16}} = \frac{16\,P}{8 \times 2^{30}} \approx 1.86\,P_B\ \mathrm{GiB}, \qquad
M_{\mathrm{bf16}} \approx 2.2\,P_B\ \mathrm{GiB}. \tag{0a-1}
$$

Here, $P$ is total parameter count, $P_B = P / 10^9$ is parameter scale in billions, $M_{\mathrm{wt,bf16}}$ is raw `BF16` weight memory (`16` bits per parameter) in binary `GiB`, and $M_{\mathrm{bf16}}$ adds `~18–20%` audio front-end and runtime headroom for a quick single-stream estimate. For a 7B model ($P_B = 7$), raw `BF16` weights already take **`13.04 GiB`**—overflowing a `12 GB` GPU—and the `2.2 P_B` rule lands near **`15.4 GiB`** (matching the exact `16.00 GiB` single-stream total with KV cache and 1.2x margin below).

#### Formula 2: Standard `4-Bit` (`INT4`) Quantized Inference Rule of Thumb (`0.7 P_B`)

$$
M_{\mathrm{wt,int4}} = \frac{4\,P}{8 \times 2^{30}} \approx 0.47\,P_B\ \mathrm{GiB}, \qquad
M_{\mathrm{int4}} \approx 0.7\,P_B\ \mathrm{GiB}. \tag{0a-2}
$$

Here, $M_{\mathrm{wt,int4}}$ is raw `4-bit` quantized weight memory in binary `GiB`, and $M_{\mathrm{int4}}$ includes group scaling factors, unquantized sensitive audio output layers, and runtime margin. For a 7B model, raw `INT4` weights drop to **`3.26 GiB`** and the `0.7 P_B` estimate lands near **`4.9 GiB`** (exact single-stream total **`4.27 GiB`** below), fitting comfortably on a `12 GB` consumer GPU or a `16 GiB` Apple Silicon Mac.

#### Formula 3: Lightweight Parameter-Efficient Fine-Tuning Budget (`1.5–3.0 P_B`)

$$
M_{\mathrm{ft}} \in [1.5,\, 3.0] \cdot P_B\ \mathrm{GiB}. \tag{0a-3}
$$

Here, $M_{\mathrm{ft}}$ is the single-GPU memory range for lightweight parameter-efficient fine-tuning, where base model weights stay frozen and only small adapter layers (`< 1%` of parameters) are trained. Pairing quantized `4-bit` base weights with small adapters sits near **`1.5 P_B`** (`~10.5 GiB` for 7B, viable for short clips on `12–24 GB` GPUs), while frozen `BF16` base weights plus adapters and checkpointed audio activations sit near **`2.5–3.0 P_B`** (`~17.5–21.0 GiB` for 7B, fitting comfortably on one `24 GB` GPU). By contrast, full-parameter fine-tuning updates every weight (`~16–18 GiB` per billion parameters with optimizer states and activations), pushing a 7B model past one `80 GB` card without multi-GPU sharding (covered in `Vol.4 Ch25`).

#### Formula 4: Exact Single-GPU Inference Budget (Weights, KV Cache, Audio Activations, and 1.2x Margin)

$$
\mathrm{VRAM}_{\mathrm{KV}} = \frac{2 \cdot L_{\mathrm{lyr}} \cdot n_{\mathrm{kv}} \cdot d_{\mathrm{head}} \cdot S \cdot B \cdot b_{\mathrm{kv}}}{8 \times 2^{30}}, \qquad
M_{\mathrm{total}} = \eta_{\mathrm{oh}} \cdot \bigl(M_{\mathrm{wt}} + \mathrm{VRAM}_{\mathrm{KV}} + M_{\mathrm{act}}\bigr) \le M_{\mathrm{gpu}}. \tag{0a-4}
$$

Here, $\mathrm{VRAM}_{\mathrm{KV}}$ is streaming KV-cache memory in binary `GiB` (the factor of `2` stores Key and Value tensors), $L_{\mathrm{lyr}}$ is backbone layer count, $n_{\mathrm{kv}}$ is grouped KV heads per layer, $d_{\mathrm{head}}$ is head dimension, $S$ is total sequence length, $B$ is concurrent stream count, and $b_{\mathrm{kv}}$ is KV bit-width (`16` bits in `BF16`). Meanwhile, $M_{\mathrm{wt}}$ is weight memory at the chosen precision, $M_{\mathrm{act}} \approx B \cdot T_{\mathrm{aud}} \cdot d_{\mathrm{model}} \cdot c_{\mathrm{act}} \cdot b_{\mathrm{act}} / (8 \times 2^{30})$ is temporary audio encoding and forward activation workspace (`T_aud` audio frames, hidden width `d_model`, workspace factor `c_act = 16`), $\eta_{\mathrm{oh}} = 1.20$ reserves `20%` for framework overhead and fragmentation, and $M_{\mathrm{gpu}}$ is usable binary GPU memory.

Plug in one concrete 7B voice-LLM profile (`P_B = 7`, `L_lyr = 28`, `n_kv = 4`, `d_head = 128`, `d_model = 3,584`, `S = 4,096`, `T_aud = 750` for 60 seconds at `12.5 Hz`, `16-bit` KV/activations, and `1.20x` margin) to compare five realistic deployments:

![Figure 4: KV-cache memory growth across long audio-text contexts](../figures_en/fig04_ch00_rope_kv_growth.png)

| Model Size and Inference Setup | Weights $M_{\mathrm{wt}}$ | KV Cache $\mathrm{VRAM}_{\mathrm{KV}}$ | Activations $M_{\mathrm{act}}$ | Total with 1.2x Margin $M_{\mathrm{total}}$ | Minimum Comfortable Tier |
|---|---:|---:|---:|---:|---|
| **1.5B INT4 single stream** ($S=4{,}096$) | `0.70 GiB` | `0.11 GiB` | `0.03 GiB` | **`1.01 GiB`** | CPU Laptop / Apple Silicon Mac |
| **7B INT4 single stream** ($S=4{,}096$) | `3.26 GiB` | `0.22 GiB` | `0.08 GiB` | **`4.27 GiB`** | Apple Silicon Mac / 12 GB GPU |
| **7B BF16 single stream** ($S=4{,}096$) | `13.04 GiB` | `0.22 GiB` | `0.08 GiB` | **`16.00 GiB`** | 24 GB GPU / 24+ GiB Mac |
| **7B BF16 8 concurrent streams** ($S=4{,}096$) | `13.04 GiB` | `1.75 GiB` | `0.64 GiB` | **`18.52 GiB`** | 24 GB GPU |
| **32B BF16 single stream** ($S=8{,}192$) | `59.60 GiB` | `2.00 GiB` | `0.11 GiB` | **`74.06 GiB`** | 80 GB Datacenter GPU |

One sizing rule stands out immediately: for a single short stream, weight precision decides whether the model loads (`7B` shrinks from **`16.00 GiB`** in `BF16` to **`4.27 GiB`** in `INT4`); once you serve many concurrent calls or long meetings, stream count $B$ and context length $S$ drive $\mathrm{VRAM}_{\mathrm{KV}}$ into the second memory wall.

### Five Local Hardware Capability Tiers

| Hardware Tier (Nominal and Usable Binary Memory) | Zero-GPU Course Labs | Open-Weight Audio Inference Ceiling | Fine-Tuning and Training Ceiling | Best Stage to Use |
|---|---|---|---|---|
| **Tier 1 · CPU Laptop** (`16 GiB` RAM, no discrete GPU) | All 36 kernels, micro-toys, and browser tools run in seconds | Lightweight offline speech recognition and small `INT4` demos (slow generation) | Not suited for neural fine-tuning | Completing Vol.0–Vol.3 concepts and zero-GPU labs |
| **Tier 2 · Apple Silicon Mac** (`16–64 GiB` unified memory) | All zero-GPU labs run smoothly | `16 GiB` runs `1.5B–7B INT4`; `32–64 GiB` runs `7B BF16` (`16.00 GiB`) or `14B–32B INT4` voice prototypes | Small toy runs only; throughput trails datacenter GPUs | Personal local development and single-user voice demos |
| **Tier 3 · 12 GB Entry GPU** (`~11.2 GiB` usable) | All zero-GPU labs run smoothly | Comfortable single-stream `7B INT4` audio understanding and light voice cascades (`4.27 GiB` class) plus vocoder | Small acoustic encoders or quantized lightweight adapter fine-tuning | Starter deployment and single-stream live demos |
| **Tier 4 · 24 GB Enthusiast GPU** (`~22.4 GiB` usable, e.g., RTX 4090 / L4) | All zero-GPU labs run smoothly | Comfortable `7B BF16` single-stream (`16.00 GiB`) through 8-stream serving (`18.52 GiB`) and full-duplex prototypes | Handles `7B` lightweight parameter-efficient fine-tuning (`1.5–3.0 P_B`) and stress tests | Main solo researcher card and small-team prototyping |
| **Tier 5 · 80 GB Datacenter GPU** (`~74.5–79.2 GiB` usable, e.g., A800 / H100) | All zero-GPU labs run smoothly | Comfortable `32B BF16` single-stream (`74.06 GiB`) or high-concurrency `7B` production serving | Supports `7B` full-parameter fine-tuning and alignment runs (large pretraining needs multi-GPU) | Research training, load testing, and production launch |

> **Practical Buying Advice**: Never buy or rent an `80 GB` card before finishing Vol.0. Complete the zero-GPU labs on your existing laptop first, then rent a Tier-4 or Tier-5 cloud GPU by the hour only when you reach real multi-billion fine-tuning or concurrency benchmarks.

---

<a name="sec-4"></a>

## 4. Setup FAQs, Readiness Checklist, and Next Steps

Most first-day setup snags fall into four predictable buckets:

| Symptom | Most Likely Cause | Direct Fix |
|---|---|---|
| `python3: command not found` | Python `3.10+` is missing from `PATH`, or Windows exposes `py` | Check `python --version >= 3.10`, or run `py -3.12 -m venv .venv` on Windows |
| `No module named 'codes'` | Ran command outside the repository root, or omitted `-m` | `cd` back to the folder containing `pyproject.toml` and keep `-m` |
| `No module named 'numpy'` after install | Shell invoked global `python` instead of `.venv` | Explicitly call `.venv/bin/python` (or `.\.venv\Scripts\python.exe` on Windows) |
| Audio progress bar will not scrub | Opened a local file directly instead of HTTP `206` preview | Start `.venv/bin/python scripts/serve_site.py` and visit `http://127.0.0.1:8877/site_en/index.html` |

Before leaving this quickstart, run all four readiness commands from the repository root (full exercise listing in [`HB-05`](../codes/chapters/ch00/research_en/05_exercises_audio_and_labs.md#sec-2)):

```bash
.venv/bin/python scripts/omni_lab.py doctor
.venv/bin/python scripts/omni_lab.py toy 01
.venv/bin/python scripts/omni_lab.py toy 02
.venv/bin/python -m codes.chapters.ch00.chapter00_exercises --lang en
```

Confirm four green lights before turning the page:

- `omni_lab.py doctor` prints `[PASS]` on every check, and you have listened to the 3.20-second cafe Hero Clip alongside its `+10 dB` and `+5 dB` noise mixes.
- `toy 01` and `toy 02` exported matched-gain clips, and your ears can tell apart aliasing chirps, wide-window smear, single-layer quantization grit, and hard-cut seam clicks.
- `first_omni_lab`, all four knob sweeps, and the 10-line WAV audit ran cleanly, and you can size your own hardware using Equations `(0a-1)`–`(0a-4)`.
- `chapter00_exercises` exited with status `0`.

Your environment is ready and your hardware budget is clear. Yet the moment beginners load a real `.wav` or `.ogg` file into Python, silent I/O bugs strike immediately—chipmunk pitch shifts, flat-top clipping, transposed stereo axes, and unreadable spectrograms. Next, [00b Sound Physics, Audio I/O Conventions, and Spectrogram Reading](00b_sound-io-and-spectrograms.md) turns those headaches into rock-solid habits.

---

> Previous: [00 Overview: Audience, Prerequisites, and Reading Paths](00_overview.md) | Next: [00b Sound Physics, Audio I/O Conventions, Spectrogram Reading, and Six Common Failure Checks](00b_sound-io-and-spectrograms.md)
