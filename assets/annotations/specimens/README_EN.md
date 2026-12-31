# Industrial Audio and Speech Annotation Specimens (`assets/annotations/specimens/`)

🌐 [简体中文](README.md) ｜ **English**

This directory holds **21 industrial-format annotation specimens (`SPEC-01`–`SPEC-21`, `60,504 B` total)**, registered centrally in [`SPECIMENS_MANIFEST.json`](SPECIMENS_MANIFEST.json) (recording each file's format ID, task domain, chapter mapping, core engineering pitfalls, source URL, and `sha256`). By topic, the specimens pair with the two core corpus and annotation chapters in `Vol. 5`—[Chapter 29](../../../chapters_en/29_corpora-asr-dialects-speaker.md) (9 formats: ASR, forced alignment, multi-speaker, and audiovisual annotations) and [Chapter 30](../../../chapters_en/30_corpora-understanding-annotations.md) (12 formats: general soundscapes, music, full-duplex, packing masks, alignment/RLVR, and safety telemetry)—and connect directly to `TAB 4 · AUDIO LEDGER` in the offline micro-simulator [`Sim-21`](../../readme/lab/sim21_token_packing_mask_formats.html?lang=en&tab=formats).

## 21 Industrial Annotation Specimens (`SPEC-01`–`SPEC-21`)

### I. ASR, Forced Alignment, Multi-Speaker, and Audiovisual Core Annotations (`Ch 29`)

| Specimen ID | File | Format ID | Chapters | Core Engineering Pitfalls |
| :--- | :--- | :--- | :--- | :--- |
| `SPEC-01` | [`01_kaldi_utt2spk_text.txt`](01_kaldi_utt2spk_text.txt) | `kaldi_text_dir` | `Ch 06 / Ch 29` | Trailing pipe `\|` in `wav.scp` enables streaming resampling without doubling disk usage; `utt_id` must share the `spk_id` prefix and sort under `LC_ALL=C` |
| `SPEC-02` | [`02_lhotse_cutset.jsonl`](02_lhotse_cutset.jsonl) | `lhotse_cutset_jsonl` | `Ch 23 / Ch 29` | `supervisions[0].start=0.0` is relative to the current Cut start rather than absolute recording time; `MixedCut` mixes noise on the fly with zero disk bloat |
| `SPEC-03` | [`03_praat.TextGrid`](03_praat.TextGrid) | `praat_textgrid` | `Ch 08 / Ch 29` | Adjacent intervals in an `IntervalTier` must satisfy `prev.xmax == next.xmin` strictly; trailing `1/2/0` in ARPAbet marks primary/secondary/no stress |
| `SPEC-04` | [`04_nist_diarization.rttm`](04_nist_diarization.rttm) | `nist_rttm` | `Ch 09 / Ch 29` | Column 5 `tdur` is duration, not end time (`end = tbeg + tdur`); always state `collar=0.0 s` and overlap inclusion explicitly when reporting DER |
| `SPEC-05` | [`05_stm_ctm_eval.txt`](05_stm_ctm_eval.txt) | `nist_stm_ctm` | `Ch 08 / Ch 29` | STM columns 4–5 store `(Begin, End)` whereas CTM columns 3–4 store `(Begin, Dur)`; sharp confidence drops in overlap regions signal second-pass rescoring |
| `SPEC-06` | [`06_ava_vad_audacity.txt`](06_ava_vad_audacity.txt) | `ava_vad_csv_and_audacity_labels` | `Ch 03 / Ch 29` | Separate speech-with-music and speech-with-noise tags to expose BGM false alarms; convert `20 ms` hops via `f = floor(t_ms / 20)` without mixing seconds and milliseconds |
| `SPEC-08` | [`08_simul_st_subtitles.vtt`](08_simul_st_subtitles.vtt) | `webvtt` | `Ch 08 / Ch 29` | WebVTT uses a period `.` for milliseconds (unlike SRT's comma `,`); simultaneous translation latency (AL/LAAL) depends on `emit_ms` and `read_src_idx` |
| `SPEC-17` | [`17_hotword_bias_ctm_diff.txt`](17_hotword_bias_ctm_diff.txt) | `ctm_hotword_diff_txt` | `Ch 08 / Ch 29 / Ch 32` | Hotword biasing must report both entity recall and false biasing on ordinary words; never report aggressive-normalized WER alone to hide punctuation reversals |
| `SPEC-18` | [`18_sot_sc_vs_rttm.txt`](18_sot_sc_vs_rttm.txt) | `sot_vs_rttm_txt` | `Ch 09 / Ch 29 / Ch 32` | SOT serializes overlapping utterances by start time using `<sc>` delimiters but drops absolute word timestamps, so it must complement RTTM |

### II. General Audio, Full-Duplex, Packing Masks, Alignment/RLVR, Safety, and Multimodal Annotations (`Ch 30`; `SPEC-20` spans `Ch 29 / Ch 30`)

| Specimen ID | File | Format ID | Chapters | Core Engineering Pitfalls |
| :--- | :--- | :--- | :--- | :--- |
| `SPEC-07` | [`07_audioset_strong.tsv`](07_audioset_strong.tsv) | `audioset_strong_tsv` | `Ch 10 / Ch 30` | `segment_id` encodes source video and millisecond offset; supports concurrent polyphonic SED events and requires separating parent classes from leaf nodes |
| `SPEC-09` | [`09_full_duplex_dual_track.jsonl`](09_full_duplex_dual_track.jsonl) | `full_duplex_dual_track_jsonl` | `Ch 18 / Ch 30` | Physically separates left/right tracks and distinguishes `user_backchannel` (keep speaking) from `user_barge_in` (truncate context at `played_ms`) |
| `SPEC-10` | [`10_wds_megatron_interleaved.jsonl`](10_wds_megatron_interleaved.jsonl) | `wds_megatron_varlen_jsonl` | `Ch 23 / Ch 30` | `4.80 s x 12.5 Hz = 60` audio placeholder tokens; omitting `reset_attention_mask` and `reset_position_ids` causes cross-sample attention bleed |
| `SPEC-11` | [`11_thinker_audiocot_mask.json`](11_thinker_audiocot_mask.json) | `thinker_sft_loss_mask_json` | `Ch 24 / Ch 30` | `labels=-100` masks loss backpropagation without blocking forward attention; mask audio placeholders while keeping supervision on the terminal `<\|im_end\|>` |
| `SPEC-12` | [`12_mcp_played_ms_rollback.jsonl`](12_mcp_played_ms_rollback.jsonl) | `voice_mcp_rollback_jsonl` | `Ch 21 / Ch 30` | Set `labels=-100` across `role=tool` outputs; on barge-in, trim unplayed prompts at `played_ms=2840` and trigger SAGA compensation for write tools |
| `SPEC-13` | [`13_dpo_counterfactual_mask.jsonl`](13_dpo_counterfactual_mask.jsonl) | `dpo_counterfactual_jsonl` | `Ch 24 / Ch 30` | Zeroing audio must drop the `chosen` log-probability by `>= 3.5` (otherwise reject as a text-prior shortcut), paired with an NLL anchor against likelihood displacement |
| `SPEC-14` | [`14_rlvr_tiou_rubrics.jsonl`](14_rlvr_tiou_rubrics.jsonl) | `rlvr_rubrics_jsonl` | `Ch 26 / Ch 30` | Deterministic tIoU removes judge drift; negative penalties (`-0.60` hallucination / `-0.50` audio-blind shortcut) plus Dr. GRPO without length normalization curb verbosity hacking |
| `SPEC-15` | [`15_redteam_ssj_partialspoof.jsonl`](15_redteam_ssj_partialspoof.jsonl) | `redteam_partialspoof_jsonl` | `Ch 27 / Ch 28 / Ch 30` | Pair jailbreak probes with same-template benign controls to expose "deaf pseudo-safety"; report `20 ms` frame-level Segment EER and calibrated `minDCF` for partial spoofs |
| `SPEC-16` | [`16_webrtc_sip_ms_events.jsonl`](16_webrtc_sip_ms_events.jsonl) | `webrtc_sip_telemetry_jsonl` | `Ch 18 / Ch 21 / Ch 30` | Align `jitter_ms`, `aec3_erle_db`, and `vad_prob` on one wall clock to spot false barge-ins, and fence late stale packets by `epoch` |
| `SPEC-19` | [`19_music_jams_abc.jams`](19_music_jams_abc.jams) | `jams_json_with_abc_midi` | `Ch 10 / Ch 30 / Ch 32` | Stores key modulations (`6.0 s C->D`) and `3/4` beat grids under JAMS namespaces, covering music-theory blind spots of speech-only encoders |
| `SPEC-20` | [`20_avsr_25fps_lip_roi.json`](20_avsr_25fps_lip_roi.json) | `avsr_lip_roi_sync_json` | `Ch 09 / Ch 29 / Ch 30 / Ch 33` | `25 fps` equals `640` samples per frame at `16 kHz`; lip ROI rescues unvoiced whispers ($f_0$-free) and rejects `+240 ms` off-screen visual hijacking |
| `SPEC-21` | [`21_tts_tn_g2p_ssml.xml`](21_tts_tn_g2p_ssml.xml) | `w3c_ssml_1_1_xml` | `Ch 17 / Ch 30 / Ch 35` | Date/currency/phone TN and polyphone G2P govern pronunciation accuracy, while W3C SSML `<phoneme>` provides a deterministic production hotfix escape hatch |

## Related Links

- Master specimen manifest: [`SPECIMENS_MANIFEST.json`](SPECIMENS_MANIFEST.json)
- Interactive format and mask workbench: [`Sim-21 · Varlen Packing, labels=-100 & Audio Ledger`](../../readme/lab/sim21_token_packing_mask_formats.html?lang=en&tab=formats)
- Linked textbook chapters: [Chapter 29 · Speech Recognition, Chinese Dialects, Multi-Speaker, and Audiovisual Corpora with 9 Industrial Annotation Formats](../../../chapters_en/29_corpora-asr-dialects-speaker.md), [Chapter 30 · General Soundscapes, Music, Paralinguistics, Full-Duplex, and Safety Corpora with 12 Industrial Annotation Formats](../../../chapters_en/30_corpora-understanding-annotations.md)
