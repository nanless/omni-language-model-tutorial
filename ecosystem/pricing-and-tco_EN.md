# Layer-4 Commercial Billing, TCO Break-Even, and Real-Time API Pricing Board

🌐 [简体中文](pricing-and-tco.md) ｜ **English**

> **Layer-4 Ecosystem Notice**: Data snapshot as of `2026-12-25` · Online and repository publication only, excluded from printed PDF volumes · List prices and break-even baselines are single-sourced from [`reports/snapshots/2026-12.json`](../reports/snapshots/2026-12.json), and parameterized estimates are explicitly tagged `[Parameterized Estimate]`.

## Key Takeaways and Financial Decision Lines

By `2026-12`, production operating costs for voice agents and omni-modal dialogue systems have split into three distinct tracks: **cached token billing**, **linear per-second full-duplex billing**, and **self-hosted GPU cluster amortization** `[2026-12-25 Snapshot]`. For most teams running fewer than `350,000` call minutes per month, a heavily cached commercial real-time API or an economy cascaded stack delivers a lower all-in per-minute cost than a dual-GPU active-standby cluster across availability zones.

Under a dual-H100 high-availability floor (`USD 5,110/month` hardware reserve plus `USD 15,000/month` dedicated MLOps overhead) at `35%` daily utilization, a disaggregated FP8 `vLLM-Omni` cluster hits three monthly break-even points `[2026-12-25 Snapshot]`. It breaks even at `346,915` minutes/month against a `USD 0.060/min` flagship real-time API, `609,981` minutes/month against a `USD 0.035/min` standard cascade or Gemini Live baseline, and `1,119,197` minutes/month against a `USD 0.020/min` economy cascade. By contrast, an unquantized FP16 monolithic full-duplex deployment handles only `4` to `5` concurrent streams per GPU, pushing pure compute marginal cost to `USD 0.0333–0.0417/min` and preventing break-even against standard commercial options at any volume.

When data residency, vertical fine-tuning, or vendor-outage immunity forces self-hosting at low traffic volume, the financial objective shifts from minimizing average per-minute cost to capping memory-bandwidth waste and fixed operational overhead. On Ampere `1x A800 (80 GiB HBM2e)` nodes, prioritize `BF16` or `W4A16/W8A16 Marlin` quantization rather than copying Hopper `H100 FP8` concurrency assumptions onto `sm_80` silicon.

## Reference Call Traffic Model and Commercial Real-Time API Rates

To prevent apples-to-oranges comparisons across character-billed, audio-token-billed, and per-second-billed providers, every converted unit rate on this board follows the reference call model defined in [`reports/snapshots/2026-12.json`](../reports/snapshots/2026-12.json) `[2026-12-25 Snapshot]`. A standard call lasts `5.0` minutes across `10` turns, split into `40%` user speech, `40%` agent speech, and `20%` silence or thinking pauses. Frequent barge-ins add `20%` TTS pre-buffer waste, yielding `2,040` synthesized characters per call (`408` characters per call minute) with a fixed `1,000`-token text system prompt.

### Native End-to-End Real-Time Voice API Pricing Matrix (`[2026-12-25 Snapshot]`)

| Provider and Endpoint | Billing Model | Published List Rate (USD) | Reference Per-Minute Cost | Key Engineering Notes |
| --- | --- | --- | --- | --- |
| **Google `gemini-live-1`** | Token + `95%` implicit cache | Audio input `USD 3.0/1M` (`95%` cache discount); `1 FPS` video `USD 0.015/min` | `USD 0.0141` (`10` turns) to `USD 0.0187` (`40` turns) | GA default since `2026-12-16`; WebRTC/WS; `70+` languages |
| **OpenAI `gpt-realtime-2.1-mini`** | Token + prefix cache | Audio in `USD 10` / cached `USD 0.30` / out `USD 20` per `1M` | `USD 0.0134/min` (cache hit) | Exact `10`-turn reference baseline; suited for high-volume lightweight support |
| **Meta `muse-realtime-voice-1.0`** | Linear per-minute session | Flat `USD 0.020/min` | `USD 0.0200/min` | Released `2026-12-17`; foreground S2S with async background delegation |
| **Google `gemini-4-live`** | Uncached token | Audio in `USD 3.0` / out `USD 12.0` per `1M`; video `USD 0.002/min` | `USD 0.023` single-turn floor; `10`-turn raw `USD 0.0423` / tight window `USD 0.029` | TTFA `0.39 s`; GA default succeeded by `gemini-live-1` |
| **Amazon Bedrock `Nova 2 / 2.5 Sonic`** | Uncached token | Audio in `USD 3.0` / out `USD 12.0`; text in `USD 0.33` / out `USD 2.75` per `1M` | `USD 0.025–0.042/min` | `Nova 2.5 Sonic` expands to `256K` context and `7` languages |
| **OpenAI `gpt-realtime-2.1` (Hit)** | Token + prefix cache | Audio in `USD 32.0` / cached `USD 0.40` / out `USD 64.0` per `1M` | `USD 0.0431/min` (`10`-turn hit) | Requires byte-identical system prompt prefix across turns |
| **OpenAI `gpt-realtime-2.1` (Miss)** | Cache-busting failure mode | Same list rates, recomputed in full every turn | `USD 0.1520/min` (`3.53x` jump at `10` turns) | Prepending dynamic timestamps triggers quadratic bill growth |
| **OpenAI `gpt-live-1.2`** | Per-second frontend + separate LLM | Audio `USD 0.05/min`, AV `USD 0.07/min`, standby `USD 0.02/min` | Full stack with cached LLM approx. `USD 0.058` (audio) / `USD 0.078` (AV) | Cached backend LLM approx. `USD 0.008/min`; consumer `Quip` has no API |
| **xAI `Grok Voice 3.0`** | Per-minute + text injection fee | `USD 0.080/min` + `USD 0.004/msg` (`+10%` US surcharge) | `USD 0.080/min+` | OpenAI Realtime-compatible WS; supports ZDR and DTMF telephony |
| **Mistral `Voxtral 3.1` Managed Stack** | Modular or managed bundle | Up to `USD 0.080/min` | Up to `USD 0.080/min` | Upgraded `2026-12-21`; supports EU-hosted WebRTC and SIP |
| **ElevenLabs `Eleven Realtime v1`** | Linear per-minute session | `USD 0.080–0.100/min` (tiered) | `USD 0.080–0.100/min` | Native low-latency voice API, distinct from `ElevenAgents` platform fee |
| **Google `gemini-live-duplex-1`** | Per-second session + thinking tokens | Audio `USD 0.090/min`, AV `USD 0.105/min`, standby `USD 0.020/min` | `USD 0.090–0.105/min+` | Released `2026-12-16` as native full-duplex audio-video model |

![Commercial voice API three-track billing curves and 2026-12 unit cost lookup](../figures_en/fig52_ch10_quadratic_billing_curves.png)

The left panel of Figure 52 traces how the three billing curves diverge as conversation length $K$ grows from `1` turn to `40` turns (`30` seconds per turn, spanning `0.5` to `20` minutes) `[2026-12-25 Snapshot]`. Uncached or cache-busted token billing grows quadratically as $O(K^2)$. When dynamic header fields break prefix hashing on `gpt-realtime-2.1`, the `10`-turn rate jumps from `USD 0.0431/min` to `USD 0.1520/min`, and `40` turns cross `USD 0.50/min`. By contrast, `gemini-live-1` applies `95%` implicit context caching to flatten the `10`-turn to `40`-turn slope into a tight `USD 0.0141–0.0187/min` band. Linear per-second endpoints such as `gpt-live-1.2` and `gemini-live-duplex-1` remain completely flat regardless of history length.

### Cascaded Stack Components: Streaming STT, Streaming TTS, and Orchestration

Teams that need strict business-logic control, custom retrieval pipelines, or legacy PSTN trunks still benefit from cascaded `STT + LLM + TTS` stacks `[2026-12-25 Snapshot]`. All-in unit rates land at `USD 0.016–0.020/min` for economy WebRTC cascades, `USD 0.035–0.046/min` for standard SIP/PSTN cascades, and `USD 0.064–0.080/min` for premium-voice PSTN cascades.

| Component | Provider and Service | Billing Basis and List Rate (USD) | Effective Per-Minute Cost | Key Billing Details |
| --- | --- | --- | --- | --- |
| **Streaming STT** | `Rime STT` | Audio duration `USD 0.0020/min` | `USD 0.0020/min` | Low-cost English speech recognition entry point |
| **Streaming STT** | `AssemblyAI Universal-Streaming` | WebSocket connection duration `USD 0.0025/min` | `USD 0.0025/min` | Silence and idle wait time are billed while connected |
| **Streaming STT** | `Mistral Voxtral 3.1 Transcribe` | Batch Mini `USD 0.0035`, Small `USD 0.0040`, Realtime `USD 0.0080/min` | `USD 0.0035–0.0080/min` | Realtime latency `< 500 ms` with built-in semantic EOT |
| **Streaming STT** | `ElevenLabs Scribe v3` | Audio duration `USD 0.20–0.38/hour` | `USD 0.0033–0.0063/min` | Covers `90+` languages and real-time clinical transcription |
| **Streaming STT** | `OpenAI gpt-transcribe` / `gpt-live-transcribe` | Audio duration `USD 0.0045/min` (batch) and `USD 0.0170/min` (streaming) | `USD 0.0045–0.0170/min` | Successor line for the retiring `whisper-1` family |
| **Streaming STT** | `Deepgram Nova-3` / `Flux` | Audio duration `USD 0.0048–0.0077/min` (Flux `USD 0.0065–0.0077`) | `USD 0.0048–0.0077/min` | Flux includes native English end-of-turn detection |
| **Streaming STT** | `AssemblyAI STT-3.7-Realtime` | WebSocket connection duration `USD 0.0075/min` | `USD 0.0075/min` | Billed across silence; drop idle sockets aggressively |
| **Streaming TTS** | `Inworld Realtime TTS-2` | Input characters `USD 0.005` (Mini) to `USD 0.010` (Max) per `1k` chars | `USD 0.0020–0.0041/min` | Converted at `408` synthesized characters per call minute |
| **Streaming TTS** | `Google Gemini 3.8 Flash-Lite TTS` | Audio output tokens `USD 6.0/1M` (doubles to `USD 12.0/1M` on `2027-01-01`) | `USD 0.0043–0.0055/min` (post-hike `USD 0.0086–0.0110`) | `101` languages; budget `2027` plans at doubled rates |
| **Streaming TTS** | `Google Gemini 3.8 Flash TTS` | Audio output tokens `USD 9.0/1M` (doubles to `USD 18.0/1M` on `2027-01-01`) | `USD 0.0065–0.0083/min` (post-hike `USD 0.0130–0.0166`) | `130` languages; promotional pricing ends `2026-12-31` |
| **Streaming TTS** | `Mistral Voxtral Mini TTS 3.1` | Input characters `USD 0.013/1k` (`USD 13/1M`) | `USD 0.0053/min` | Approx. `90 ms` TTFA; `39` languages and `43` voices |
| **Streaming TTS** | `Deepgram Aura-2` | Input characters `USD 0.030/1k` | `USD 0.0122/min` | Low-latency English streaming synthesis |
| **Streaming TTS** | `Cartesia Sonic-3.6` | Input characters `USD 0.037–0.050/1k` | `USD 0.0151–0.0204/min` | Low first-chunk latency streaming synthesis |
| **Streaming TTS** | `ElevenLabs Flash/Turbo` and `Standard v4` | Input characters `USD 0.040/1k` (Turbo) and `USD 0.080/1k` (Standard) | `USD 0.0163` / `USD 0.0326/min` | Turbo reaches approx. `100 ms` TTFA across `90` languages |
| **Streaming TTS** | `MiniMax Speech 2.8 Turbo / HD` | Input characters `USD 0.060/1k` (Turbo) and `USD 0.100/1k` (HD) | `USD 0.0245` / `USD 0.0408/min` | `40` languages with strong expressive prosody |
| **Managed Orchestration** | `LiveKit Cloud` | Participant minutes + SIP/Egress + optional hosted compute | Adds `USD 0.002–0.010/min` | Bring-your-own model keys with minimal transport markup |
| **Managed Orchestration** | `Vapi` / `Retell AI` | Platform fee `USD 0.05/min` (Vapi) or base `USD 0.07/min+` (Retell) | All-in `USD 0.09–0.20` / `USD 0.07–0.18/min` | Bundles telephony routing and evals for fast prototyping |

## Self-Hosted GPU Break-Even Formula and Diurnal Utilization

Evaluating whether self-hosting beats commercial APIs requires more than dividing hourly GPU rent by peak concurrency. An accurate model must include fixed monthly MLOps costs, diurnal traffic troughs, and non-eliminable transport fees. Let monthly fixed spend be $F_{\mathrm{fixed}} = F_{\mathrm{ops}} + H_{\mathrm{HA}}$ and the per-minute variable margin be $\Delta c_{\mathrm{var}} = c_{\mathrm{API}} - c_{\mathrm{var,self}}$. Whenever $\Delta c_{\mathrm{var}} > 0$, a finite monthly break-even volume $M^*$ exists:

$$
M^* = \frac{F_{\mathrm{fixed}}}{\Delta c_{\mathrm{var}}} = \frac{F_{\mathrm{ops}} + H_{\mathrm{HA}}}{c_{\mathrm{API}} - c_{\mathrm{var,self}}}, \qquad c_{\mathrm{API}} > c_{\mathrm{var,self}}
$$

In this equation, $M^*$ is the monthly break-even call volume in minutes/month, $F_{\mathrm{ops}}$ is dedicated MLOps and on-call labor in USD/month, and $H_{\mathrm{HA}} = 730\, N_{\mathrm{HA}}\, C_{\mathrm{GPU}}$ is the cross-zone high-availability GPU reserve in USD/month. The term $c_{\mathrm{API}}$ represents the all-in commercial API rate in USD/minute, while $c_{\mathrm{var,self}}$ captures either pure transport variable cost $c_{\mathrm{trans}}$ below the standby floor or elastic compute plus transport $c_{\mathrm{comp}} + c_{\mathrm{trans}}$ above it.

To cover both the low-traffic regime dominated by standby GPUs and the high-traffic regime governed by elastic scaling, the true self-hosted unit cost $c_{\mathrm{self}}(M)$ takes a piecewise maximum form:

$$
c_{\mathrm{self}}(M) = \max\!\left(\frac{C_{\mathrm{GPU}}}{60\, K_{\max}\, U_{\mathrm{eff}}},\; \frac{730\, N_{\mathrm{HA}}\, C_{\mathrm{GPU}}}{M}\right) + c_{\mathrm{trans}} + \frac{F_{\mathrm{ops}}}{M}
$$

Here, $C_{\mathrm{GPU}}$ is the hourly single-GPU rental price in USD/hour, $K_{\max}$ is the maximum concurrent call count per GPU under latency SLAs, and $U_{\mathrm{eff}} \in (0, 1]$ is the daily effective utilization factor after diurnal swings. The parameters $N_{\mathrm{HA}}$, $c_{\mathrm{trans}}$, and $M$ denote the reserved HA GPU count, per-minute WebRTC or SIP transport cost, and total monthly call minutes, respectively.

**Diurnal utilization $U_{\mathrm{eff}}$ is the most frequently underestimated cost multiplier** `[Parameterized Estimate]`. Real customer-service and companion voice traffic shows sharp daytime peaks and overnight troughs, often reaching a `3:1` to `5:1` peak-to-trough concurrency ratio. Because GPUs must remain provisioned and warm for peak demand, average daily utilization typically settles at **`32%–35%`**. At `32%` diurnal utilization, a GPU capable of `42` peak streams delivers only `13.4` billed streams on average, inflating pure compute cost per minute by `3.125x` over its `100%` datasheet ceiling. Lowering $U_{\mathrm{eff}}$ from the `35%` default in Figure 53 to `32%` raises the variable compute term by roughly `9.4%`.

![Dual-GPU high-availability self-hosted break-even curves and single-H100 concurrency comparison](../figures_en/fig53_ch10_selfhost_breakeven_scale.png)

Figure 53 plots both break-even curves directly from [`reports/snapshots/2026-12.json`](../reports/snapshots/2026-12.json) `[2026-12-25 Snapshot]`. The left panel combines `USD 15,000/month` in dedicated MLOps overhead, a `2x H100` active-standby floor (`2 x 730 h x USD 3.50/h = USD 5,110/month`), and a `USD 0.006/min` variable compute-plus-transport baseline to locate the exact crossover points for the FP8 disaggregated stack. The right panel shows why unquantized FP16 continuous full-duplex serving (`4.5` streams per GPU, `USD 0.0370/min` pure compute) stays trapped in permanent loss, whereas disaggregated FP8 `vLLM-Omni` reaches `42` steady streams (`50` peak) and cuts pure compute to `USD 0.0040/min` (`USD 0.0033/min` at peak).

| Commercial API Benchmark Tier | Dual-GPU HA Break-Even (`H_HA = USD 5,110/mo`) | Zero-Redundancy Break-Even (`H_HA = USD 0`) | Equivalent Daily Average Concurrency (Dual-GPU HA) | Evidence Basis |
| --- | --- | --- | --- | --- |
| Flagship Realtime (`USD 0.060/min`) | **`346,915` min/month** | `278,000` min/month | Approx. `8.0` streams (peak `24–28`) | `[2026-12-25 Snapshot]` |
| Standard Cascade or Gemini Live (`USD 0.035/min`) | **`609,981` min/month** | `517,000` min/month | Approx. `14.1` streams (peak `42–48`) | `[2026-12-25 Snapshot]` |
| Economy WebRTC Cascade (`USD 0.020/min`) | **`1,119,197` min/month** | `1,071,000` min/month | Approx. `25.9` streams (peak `75–85`) | `[2026-12-25 Snapshot]` |

## Three Typical Self-Hosted GPU Topologies and Quantization Constraints

Hardware architecture strictly dictates legal quantization paths, so throughput benchmarks cannot be copied across GPU generations. In particular, **Ampere `A800 (sm_80)` lacks native FP8 Tensor Cores** in hardware. Forcing native FP8 or installing incompatible `cu130` wheels on `sm_80` causes runtime errors without throughput gains. Route quantization cleanly by architecture: use `BF16` or `W4A16/W8A16 Marlin` on `A800 sm_80`, `FP8` on `L4 sm_89`, and `FP8` with disaggregated batching on `H100 sm_90`.

| Self-Hosted Topology | Architecture and Memory | Compliant Quantization Path | Typical Node Concurrency and Diurnal Compute Estimate | Target Workload and Financial Boundary |
| --- | --- | --- | --- | --- |
| **`1x A800` (Single-GPU Dev and SMB Private)** | Ampere `sm_80`, `80 GiB` HBM2e | `BF16`, `W4A16/W8A16 Marlin` (no native FP8) | `[Parameterized Estimate]` Disaggregated `15–25` streams; at `USD 2.20/h` and `32%` duty, pure compute `USD 0.0046–0.0076/min` (`USD 0.007–0.010/min` with transport) | Generous HBM colocates `Qwen3-ASR`, `7B–30B-A3B` LLM, and `Qwen3-TTS`; no cross-zone HA; fits private pilots and offline batch jobs |
| **`1x L4` (Edge and Light Cascade Node)** | Ada `sm_89`, `24 GiB` GDDR6 | `FP8`, `INT8`, `W4A16` | `[Parameterized Estimate]` Light cascade `6–10` streams; at `USD 0.80/h` and `32%` duty, pure compute `USD 0.0042–0.0069/min` | Low monthly floor (approx. `USD 584/month`), but `24 GiB` VRAM and bandwidth cap capacity to `0.6B`-class ASR/TTS and lightweight routing |
| **`2x H100` (Dual-GPU HA Production Baseline)** | Hopper `sm_90`, `80 GiB` HBM3 each | `FP8` + `vLLM-Omni` disaggregated batching | `[2026-12-25 Snapshot]` `42` steady streams/GPU (`50` peak); `35%` duty pure compute `USD 0.0033–0.0048/min`; `[Parameterized Estimate]` at `32%` duty `USD 0.0036–0.0052/min` | Meets cross-zone HA SLAs; requires `347,000–610,000` monthly minutes to amortize standby GPUs and dedicated MLOps overhead |

Moving from a single GPU to dual-GPU high availability often hides **non-hardware fixed costs** `[Parameterized Estimate]`. Beyond `USD 15,000/month` in dedicated engineering and on-call coverage, multi-zone load balancers, redacted stereo call archives, and periodic weight regression suites add another `15%–25%` to fixed monthly overhead. In the `150,000–350,000` minutes/month gray zone, a safer bridge architecture uses **commercial native APIs for burst peaks alongside a single `A800` for offline QA and sensitive vertical queues**, migrating to full dual-GPU HA only after steady traffic clears `500,000` minutes/month.

## Cost-Reduction Audit Checklist and Interactive Calculator

Before changing GPUs or switching providers, audit your current voice bill for four recurring leaks. Fixing these items routinely cuts monthly spend by `25%–50%` without replacing the underlying model:

1. **Stabilize system-prompt prefix hashes**: Move live timestamps, session IDs, and retrieved snippets into trailing user turns instead of the opening system prompt so `gpt-realtime-2.1` and `gemini-live-1` keep prefix caches hot.
2. **Enforce sliding-window compression on long sessions**: Trigger sliding-window truncation or running summaries beyond `10` turns on support and tutoring calls to stop $O(K^2)$ compounding on uncached endpoints.
3. **Tighten streaming TTS lookahead and idle STT timeouts**: Keep TTS pre-generation within `1–2` short clauses to curb barge-in waste, and close idle WebSockets on connection-billed streaming STT endpoints.
4. **Re-baseline `2027` Gemini TTS budgets before the rate hike**: Cascades relying on `gemini-3.8-flash-tts` or `gemini-3.8-flash-lite-tts` must recalculate annual spend using the doubled `2027-01-01` token rates detailed in the sunset calendar.

- Interactive three-track cost calculator and dual-H100 break-even sliders: [`assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en`](../assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en)
- API sunset timeline, rate-hike windows, and migration paths: [`sunset-calendar_EN.md`](sunset-calendar_EN.md)
- Seven-track model selection matrix and four-layer commercial license checklist: [`quarterly-selection_EN.md`](quarterly-selection_EN.md)
- Back to the Layer-4 ecosystem overview: [`README_EN.md`](README_EN.md)
