# Audio Pack v2 Audio Asset Pack

🌐 [简体中文](README.md) ｜ **English**

This directory holds the book's second-generation audio asset pack (`omni_audio_pack_v2`), coexisting in parallel with the existing real-recording directory [real_voice](../real_voice/) without overwriting it.

## Core Numbers and Provenance Tiers

The manifest [MANIFEST_V2.json](MANIFEST_V2.json) indexes **37** `16 kHz / 16-bit PCM` audio clips in total: **23 newly generated** WAVs in this directory and **14 read-only reused** real-audio masters (located under `assets/audio/real_voice/downloaded/`):

| Provenance Tier (`provenance_tier`) | Clips | Meaning and Boundary |
| --- | ---: | --- |
| `real_public_archive` | 14 | Reused verbatim from existing CC0 / Public Domain / CC-BY / public academic real recordings with zero file modifications |
| `real_derived_dsp` | 4 | Deterministic trimming, rearrangement, or fade-in/out applied strictly to real public-archive masters (3.20 s cafe noise floor, 120 BPM real ceramic-djembe beat loop, 0 ms / +120 ms AV-sync pair) |
| `controlled_tts_demo` | 19 | Modern pedagogical contrastive tracks generated with offline macOS speech synthesis (`say`) plus deterministic FFmpeg / NumPy acoustic processing; labeled honestly by true source and never represented as human recordings |

All 37 entries comply with the permissive license whitelist (Public Domain, CC0, CC BY, MIT, and public academic bearing data), containing zero NC or GPL clauses.

## Directory Layout and Scene Inventory

### 1. Hero Clip Dual-Track Group (`hero/`, 5 clips, exact 3.200 s)

All 5 clips have an exact length of `51200` samples (`3.200000 s @ 16 kHz`):

- `hero_zh_cafe_clean_3200ms.wav`: modern spoken Mandarin dry speech ("Please cancel order number forty-two—tss, never mind, deliver it to the third-floor cafe instead."), covering all four Mandarin tones, high-frequency sibilants `s/sh/x`, numerals, and a mid-utterance self-correction pause.
- `hero_cafe_noise_3200ms.wav`: steady-state noise floor sliced from `[0.40 s, 3.60 s]` of the Public Domain real cafe recording `env_cafe_babble_real.wav`.
- `hero_cafe_mix_snr10db.wav`, `hero_cafe_mix_snr5db.wav`: linear mixes sharing the exact same `export_gain` as the clean reference (measured SNR locked to `+10.0 dB` and `+5.0 dB`, respectively).
- `hero_en_cafe_clean_3200ms.wav`: parallel English 3.200 s dry speech for the English edition.

### 2. Six Pedagogical Scene Suites (`scenes/`, 18 clips)

1. **Sarcasm vs. Sincere Same-Sentence Pairs (4 clips, 1 ZH + 1 EN pair)**: `sarcasm_{zh,en}_{sincere,ironic}.wav`. Identical sentence and speaker: the sincere take is brisk with rising pitch, while the ironic take opens with a soft sigh and a stretched falling pause; duration ratio `> 2.5×` and median fundamental frequency separation `> 130 Hz`.
2. **Same-Text Four-Emotion Contrast (4 clips, single speaker)**: `emo_same_text_{sad,neutral,happy,angry}.wav`, with identical spoken text ("We will discuss the new plan in the meeting room at three this afternoon."). Three physical observables separate strictly monotonically: duration follows `sad > neutral > happy > angry`, while both median $f_0$ and $f_0$ IQR follow `sad < neutral < happy < angry`.
3. **Two-Speaker Full-Duplex Split-Channel Controls (3 stereo clips, `Ch0=User / Ch1=Assistant`)**:
   - `duplex_backchannel_hold_stereo.wav`: the user interjects a brief backchannel ("uh-huh"), and the assistant keeps speaking without pausing;
   - `duplex_bargein_yield_stereo.wav`: the user barges in to change the address, and the assistant yields within `<= 200 ms`;
   - `duplex_echo_self_interrupt_stereo.wav`: no human speaks on the user channel; only `+45 ms / -8 dB` loudspeaker echo leaks in, triggering two false assistant self-interruptions.
4. **Broadcast-Grade Dense Sibilant Dry Speech (2 clips)**: `broadcast_sibilant_{zh,en}.wav`, each with `> 22%` high-frequency sibilant energy in 4–8 kHz to probe INT4 vocoder sibilant collapse.
5. **Urgent Voice E-Stop Commands (2 clips)**: `estop_urgent_{zh,en}.wav` (bilingual urgent stop commands mixed over real CWRU faulty-bearing background noise at `+3.0 dB` active-speech SNR).
6. **Exact 120 BPM Real Percussion and AV-Sync Pair (3 clips)**: `music_120bpm_beat_real.wav` (a single hit from the CC0 real ceramic djembe `music_percussion_real.wav` rearranged on an exact `500.0 ms = 8000`-sample grid into an 8-beat 4.000 s loop), plus strictly shared-gain `av_sync_0ms.wav` and `av_sync_plus120ms_desync.wav` (waveform cross-correlation lag exact `+120.0 ms = +1920` samples).

## Unified Engineering Contract and Verification Commands

Every newly generated WAV obeys `16000 Hz PCM16`, full-clip RMS within `-18.0 ± 1.5 dBFS`, peak `<= 0.85` with zero clipping, `15 ms` half-cosine fade-in/out with exact zeroed endpoints, and a single shared `export_gain` across all members of the same `group_id`.

```bash
# Deterministically rebuild the asset pack (requires macOS `say` and `ffmpeg`)
.venv/bin/python scripts/build_audio_pack_v2.py

# Offline read-only manifest and SHA-256 verification (no `say`/`ffmpeg` needed)
.venv/bin/python scripts/build_audio_pack_v2.py --check

# Run full acoustic and license gate audit (pure Python + NumPy)
.venv/bin/python scripts/audit_audio_v2.py

# Run unit tests
.venv/bin/python -m unittest tests/test_audio_pack_v2.py -v
```
