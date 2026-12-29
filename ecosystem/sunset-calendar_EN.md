# Layer-4 2026-12 API Lifecycle, Sunset Calendar, and Migration Paths

🌐 [简体中文](sunset-calendar.md) ｜ **English**

> **Layer-4 Ecosystem Notice**: Data snapshot as of `2026-12-25` · Online and repository publication only, excluded from printed PDF volumes · Corresponding to the `27` API lifecycle notices registered under `api_lifecycle_notices` in [`reports/snapshots/2026-12.json`](../reports/snapshots/2026-12.json), the tables below expand multi-milestone entries by effective, price-hike, and sunset window into `28` rows.

## Urgent Action Summary (90-Day Red Alert)

As of `2026-12-25`, **six shutdown and rate-hike milestones** in the next `90` days affect live voice deployments `[2026-12-25 Snapshot]`. First is the `2027-01-01` price doubling on Google's `gemini-3.8-flash-tts` family (promo ends on 2026-12-31).

Immediately after that date, four waves of OpenAI audio and flagship model retirements roll out from `2027-01-06` through `2027-02-26`. Over the preceding months, several prominent audio services also shut down permanently, including OpenAI `Sora 2 / Pro`, Hume AI `EVI / Octave TTS`, and Google `lyria-realtime-exp`. These closures confirm that vendor deprecation and protocol shifts must be treated as routine production operations. Teams still calling any legacy endpoint below should freeze feature work on that path and begin canary cutovers immediately.

## Upcoming Sunset Notices and Price-Hike Windows (2026-12-31 to 2027-02-26)

The schedule below orders every announced cutoff date and rate doubling chronologically to align engineering sprints and budget re-forecasts `[2026-12-25 Snapshot]`.

| Effective Date | Provider | Affected API / Model | Change Type | Recommended Replacement | Migration and Budget Focus |
| --- | --- | --- | --- | --- | --- |
| **`2027-01-01`** | Google DeepMind | `gemini-3.8-flash-tts`, `gemini-3.8-flash-lite-tts` | Promo ends; price doubles (`2x`) | Keep and re-budget, or evaluate `Voxtral Mini TTS 3.1` / self-hosted `Qwen3-TTS` | Promo expires `2026-12-31`; audio output tokens rise from `USD 9` to `USD 18` (Flash) and `USD 6` to `USD 12` (Flash-Lite) per `1M` |
| **`2027-01-06`** | OpenAI | `tts-1`, `tts-1-hd`, `gpt-4o-mini-tts` | Planned sunset (Q1 Wave 1, announced `2026-10-01`) | `gpt-realtime-2.1-mini` | Legacy TTS endpoints retire; one-way offline synthesis workloads should also benchmark cascaded TTS vendors or open self-hosting |
| **`2027-01-14`** | OpenAI | `gpt-4o`, `gpt-4.1` | Planned sunset (Q1 Wave 2) | `GPT-5` / `GPT-6` series | Re-verify JSON Schema adherence and turn latency for dialogue-planning backbones inside cascaded voice stacks |
| **`2027-01-20`** | OpenAI | `gpt-realtime (legacy)`, `gpt-audio (legacy)` | Planned sunset (Q1 Wave 3) | `gpt-realtime-2.1` or `gpt-live-1.2` | Moving to `gpt-live-1.2` shifts billing from tokens to per-second frontend plus separate LLM, requiring new spend alerts |
| **`2027-01-30`** | Google DeepMind | `gemini-3.1-flash-tts-preview` | Planned sunset (extended cutoff) | `gemini-3.8-flash-tts` | Shutdown was extended to `2027-01-30` (do not misreport as already closed); budget migrated traffic at `2027` rates |
| **`2027-02-26`** | OpenAI | `whisper-1`, `gpt-4o-transcribe`, `gpt-4o-mini-transcribe` | Planned sunset (Q1 Wave 4 STT) | `gpt-transcribe`, `gpt-live-transcribe` | Move batch workloads to `gpt-transcribe` (`USD 0.0045/min`) and low-latency streams to `gpt-live-transcribe` (`USD 0.017/min`) |

## Retired, Deprecated, and Archived Endpoints (Through 2026-12-25)

The endpoints below have already been permanently shut down, auto-routed away, superseded in consumer defaults, or archived from active open-source maintenance `[2026-12-25 Snapshot]`. Historical scores tied to these identifiers serve strictly as dated reference points and must not enter new procurement shortlists.

| Effective Date | Provider | Endpoint or Product | Current Status | Replacement and Historical Scope |
| --- | --- | --- | --- | --- |
| `2025-10-20` | Google DeepMind | `gemini-2.5-flash-preview-native-audio-dialog` | Shut down | Early preview audio dialogue endpoint; active workloads run on `gemini-live-1` or `gemini-4-live` |
| `2026-08-01` | Resemble AI | `Chatterbox` (open research archive) | Archived / unmaintained | Retired MIT research repository; architecture evolved into `Chatterbox-Flash` |
| `2026-09-24` | OpenAI | `Sora 2`, `Sora 2 Pro` | Permanently shut down | No direct API replacement; removed from all active flagship matrices |
| `2026-10-14` | xAI | `grok-voice-think-fast-1.0` | Retired / deprecated | Replaced by `Grok Voice 3.0`; historical `Tau3-Voice 67.3%` belongs strictly to this retired model |
| `2026-11-13` | Hume AI | `EVI`, `Octave TTS` | Permanently shut down | Terminated at `12:01 a.m. EST`; retained as a single-vendor shutdown risk case study |
| `2026-12-01` | Google DeepMind | `gemini-2.5-flash` | Retired and auto-routed | Live calls auto-route to `gemini-3.5-flash-lite`; pin explicit model IDs to avoid silent drift |
| `2026-12-11` | OpenAI | `ChatGPT Voice` (consumer product) | Consumer default cutover | Consumer default moved to `GPT-Live`; legacy Advanced/Standard Voice removed; separate from developer API |
| `2026-12-15` | Google DeepMind | `lyria-realtime-exp` | Permanently shut down | Closed on `lyria-4` launch day; interactive music co-creation migrated fully to `lyria-4` |

## Active GA Flagship Endpoints Overview (2026-12 Baseline)

Once retired endpoints are cleared, the table below summarizes active production audio and omni-modal endpoints across major providers as of `2026-12-25`, highlighting easily overlooked capability limits and protocol boundaries `[2026-12-25 Snapshot]`.

| Provider | Active Endpoint / Model | Release Date | Capabilities, Pricing Notes, and Protocol Boundaries |
| --- | --- | --- | --- |
| **OpenAI** | `gpt-live-1.2` | `2026-12-18` | Native full-duplex audio (`USD 0.05/min`) and AV/screen share (`USD 0.07/min`), standby `USD 0.02/min`, backend LLM billed separately; consumer `Quip` has no API |
| **OpenAI** | `gpt-live-1.1` | `2026-11-19` | Disaggregated full-duplex voice frontend (`USD 0.05/min` active, `USD 0.02/min` standby) + separate LLM (approx. `USD 0.058/min` cached); AV workloads move to `1.2` |
| **Google DeepMind** | `gemini-live-1` | `2026-12-16` | Live Interactions v1beta (WebRTC/WS) GA default with `95%` implicit caching, `70+` languages, `2,000+` voices, and `1 FPS` video (`USD 0.015/min`) |
| **Google DeepMind** | `gemini-live-duplex-1` | `2026-12-16` | Native full-duplex peer AV model: audio `USD 0.09/min`, AV `USD 0.105/min`, standby `USD 0.02/min`, plus background thinking tokens |
| **Google DeepMind** | `gemini-transcribe-live-1`, `gemini-transcribe-1` | `2026-12-10` | Dedicated streaming and batch transcription endpoints decoupled from conversational Live models |
| **Google DeepMind** | `lyria-4` | `2026-12-15` | `48 kHz` stereo full-song co-creation (`45 s` to `5 min`) at `USD 0.10/track`, with structure outlines, inpainting, and stem swaps |
| **Google DeepMind** | `gemini-4-live`, `gemini-4-live-translate` | `2026-12-02` | Separate dialogue and translation models; `gemini-4-live` offers `0.39 s` TTFA, `128K` in / `64K` out, 4 thinking levels, and proactive video |
| **Google DeepMind** | `gemini-3.8-live` and `3.8-flash-tts` lines | `2026-09-15` | See breaking protocol rules below; TTS promo ends `2026-12-31` and doubles on `2027-01-01` |
| **Meta** | `muse-realtime-voice-1.0` | `2026-12-17` | Flagship voice line transitions to Muse at `USD 0.02/min` over WebSocket, combining foreground native S2S with async background delegation |
| **Meta** | `Llama 4 Scout`, `Llama 4 Maverick` | Active open weights | **No native audio input encoder**; require an external ASR cascade and must not be listed as native audio backbones |
| **Mistral AI** | `Voxtral 3.1 Stack` | `2026-12-21` | Supersedes October Voxtral 3 with batch/realtime STT (`< 500 ms` built-in EOT), Mini TTS 3.1 (`39` languages, `~90 ms` TTFA), and EU-hosted SDK |
| **xAI** | `Grok Voice 3.0` | Active GA | `USD 0.08/min` + `USD 0.004/msg` text injection; OpenAI Realtime WS compatible with zero data retention (ZDR), DTMF telephony, and remote MCP |
| **Amazon Bedrock** | `Nova 2.5 Sonic` | `2026-10-05` | Same token rates as Nova 2 Sonic (`USD 3 / USD 12` per `1M` audio tokens), expanded to `256K` context, `7` languages, async tools, and tunable pause sensitivity |
| **ElevenLabs** | `Eleven Realtime v1`, `Eleven v4 / Turbo`, `Scribe v3` | Active GA | Spans `90` languages across low-latency dialogue API, fast/standard TTS, and `Scribe v3` transcription with clinical real-time support |

## Breaking Protocol Changes and Five-Step Safe Migration Checklist

Production incidents during voice-API upgrades rarely stem from timbre shifts. Instead, they are triggered by **silent changes in tool-calling synchronization and billing mechanics**. On Google `gemini-3.8-live` and `gemini-4-live`, standard mode (or `MINIMAL` thinking) accepts both `BLOCKING` and `NON_BLOCKING` tool calls alongside three scheduling policies (`INTERRUPT`, `WHEN_IDLE`, `SILENT`). Once extended thinking is enabled (`gemini-3.8-live-extended-thinking` or `gemini-4-live` at `LOW`, `MEDIUM`, or `HIGH`), the endpoint accepts only `NON_BLOCKING` tools and rejects `BLOCKING` calls outright. Response scheduling also stops applying, requiring clients to track `server_content.interaction_status` (`IN_PROGRESS` vs. `IDLE`); meanwhile `enable_affective_dialog` is removed and `proactive_audio` becomes always-on `[2026-12-25 Snapshot]`.

To complete cutovers cleanly ahead of the `2027-01` and `2027-02` shutdown waves, execute these five migration steps in order:

1. **Inventory every hardcoded model ID and legacy SDK flag**: Scan service code, config registries, and batch pipelines for retiring IDs (`tts-1*`, `gpt-4o*`, `whisper-1`, legacy `gpt-realtime`, and `gemini-3.1-flash-tts-preview`), separating live dialogue, batch STT, and one-way TTS paths.
2. **Run protocol-compatibility and tool-calling regressions first**: Validate non-blocking tool callbacks, barge-in queue flushes, long-silence keepalives, and JSON response schemas. For Gemini extended thinking, confirm that `BLOCKING` calls and `enable_affective_dialog` are purged in staging.
3. **Replay stereo shadow traffic and verify TTFA**: Replay at least `200` redacted production calls in parallel across legacy and candidate endpoints, comparing TTFA, barge-in recovery time, domain entity accuracy, and tool-argument fill rates.
4. **Update billing monitors and rate-limit guards simultaneously**: Whenever migrating from token billing to per-second billing (`gpt-live-1.2`) or absorbing doubled rates (`gemini-3.8-flash-tts`), update per-session caps, idle-disconnect timers, and daily spend anomaly alerts at the gateway layer.
5. **Keep a dual-provider fallback switch through sign-off**: Following the `Hume AI` and `Sora 2` shutdown lessons, maintain at least one backup provider or open self-hosted fallback behind `LiveKit` or an internal adapter, then archive the sign-off report and revoke retired keys.

## Related Navigation

- Real-time API rates and self-hosted GPU break-even analysis: [`pricing-and-tco_EN.md`](pricing-and-tco_EN.md)
- Seven-track selection matrix and `278`-repo four-layer compliance guide: [`quarterly-selection_EN.md`](quarterly-selection_EN.md)
- Raw lifecycle JSON evidence snapshot: [`reports/snapshots/2026-12.json`](../reports/snapshots/2026-12.json)
- Back to the Layer-4 ecosystem overview: [`README_EN.md`](README_EN.md)
