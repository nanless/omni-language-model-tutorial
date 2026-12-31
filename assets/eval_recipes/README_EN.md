# Multi-Angle Evaluation Recipes, Hard-Case Slots, and Official Demo Cards (`assets/eval_recipes/`)

🌐 [简体中文](README.md) ｜ **English**

This directory stores the three machine-readable registries backing the `Vol. 5` evaluation framework and official listening ecosystem, consumed directly by the zero-hardcoded-scores unified CLI runner [`codes/recipes/eval_bench.py`](../../codes/recipes/eval_bench.py).

## Directory Overview

| File | Scale | Snapshot / Verified Date | Core Role and Anti-Fabrication Constraints |
| :--- | :--- | :--- | :--- |
| [`benchmarks_cli.json`](benchmarks_cli.json) | **60 recipes (`Q-01`–`Q-60`) / 16 angles (`A01`–`A16`)** | `2026-12-25` | Machine-readable multi-angle CLI evaluation registry; enforces `no_hardcoded_scores: true` with zero fabricated or hardcoded model scores |
| [`ch34_hardcases_diff.jsonl`](ch34_hardcases_diff.jsonl) | **5 extreme hard cases (`HC-01`–`HC-05`)** | `2026-12-25` | Multi-model hard-case comparison registry for `Ch 34`; uses **Plan B2 honest slots** (`evidence_grade: "analytical_reference_slot"`, `measured_outputs: []`) without fabricating unmeasured model outputs |
| [`demo_cards_v3.json`](demo_cards_v3.json) | **32 official demo cards (`OD-01`–`OD-38` active set)** | `2026-12-28` | Live-verified official interactive/listening link catalog (`online: 29`, `sleeping_space: 1`, `meta_edge_400_fallback: 2`); `no_audio_redistribution: true` links externally without redistributing third-party audio |

## 1. `benchmarks_cli.json`: 16 Diagnostic Angles and 60 Evaluation Recipes

All 60 recipes (`Q-01`–`Q-60`) map one-to-one to the three `Vol. 5` benchmark dissection chapters:

| Angle ID | Recipes | Chapter | Diagnostic Focus |
| :--- | :--- | :--- | :--- |
| `A01` | `Q-01`–`Q-04` | `Vol. 5 Ch32` | Noise, reverberation, and multi-distortion transcription robustness |
| `A02` | `Q-05`–`Q-08` | `Vol. 5 Ch32` | Chinese dialects, accents, and code-switching recognition |
| `A03` | `Q-09`–`Q-12` | `Vol. 5 Ch32` | Hotword entities, long-form normalization, and simultaneous speech translation |
| `A04` | `Q-13`–`Q-16` | `Vol. 5 Ch32` | Multi-speaker overlap separation and speaker diarization |
| `A05` | `Q-17`–`Q-20` | `Vol. 5 Ch32` | Neural codec reconstruction, tones/fricatives, and zero-shot synthesis |
| `A06` | `Q-21`–`Q-24` | `Vol. 5 Ch33` | Anti-text-shortcut and anti-auditory-blindness diagnostics |
| `A07` | `Q-25`–`Q-28` | `Vol. 5 Ch33` | Multi-hop acoustic reasoning and cross-disciplinary audio QA |
| `A08` | `Q-29`–`Q-32` | `Vol. 5 Ch33` | Paralinguistic sarcasm, emotion, and prosodic polarity flips |
| `A09` | `Q-33`–`Q-36` | `Vol. 5 Ch33` | Long-recording retrieval, multi-turn memory, and format-following |
| `A10` | `Q-37`–`Q-40` | `Vol. 5 Ch33` | Music/audiovisual complementarity, judge bias, and domain acoustics |
| `A11` | `Q-41`–`Q-44` | `Vol. 5 Ch33` | Full-duplex pause holding, backchanneling, and natural turn-taking |
| `A12` | `Q-45`–`Q-47` | `Vol. 5 Ch34` | Full-duplex barge-in, played-echo loop handling, and speculative execution |
| `A13` | `Q-48`–`Q-51` | `Vol. 5 Ch34` | Voice agent tool transactions and human-experience alignment |
| `A14` | `Q-52`–`Q-54` | `Vol. 5 Ch34` | Audio jailbreaks, cross-modal attacks, and benign false-refusal guards |
| `A15` | `Q-55`–`Q-57` | `Vol. 5 Ch34` | Speech deepfake detection, partial-spoof localization, and cross-codec generalization |
| `A16` | `Q-58`–`Q-60` | `Vol. 5 Ch34` | Neural watermark robustness, speaker privacy, and spoken-capability forgetting audit |

## 2. `ch34_hardcases_diff.jsonl`: Plan B2 Honest-Slot Contract

All five hard cases (`HC-01` code-switching, `HC-02` far-field `RT60 = 1.25 s` strong reverberation, `HC-03` paralinguistic low-falling sarcasm, `HC-04` full-duplex `180 ms` overlap barge-in, and `HC-05` tonal fricatives with mid-utterance self-correction) bind directly to bundled real audio paths and exact `audio_sha256` digests:

- Every entry stays at `evidence_grade: "analytical_reference_slot"` with `measured_outputs: []`, recording only verifiable acoustic ground-truth properties and failure-mode hypotheses rather than inventing multi-model scores;
- Each entry embeds an `a800_replay_contract` (pinning `1x NVIDIA A800-SXM4-80GB / sm_80 / CUDA 12.4`, `temperature=0.0`, `seed=42`, and fields to populate) so promotion to `measured_local_gpu` is allowed only after deterministic replay on verified hardware with pinned model and commit SHAs.

## 3. CLI Integration and Offline Dry-Run Verification

[`codes/recipes/eval_bench.py`](../../codes/recipes/eval_bench.py) loads these registries natively and enforces hardware architecture policies (blocking native FP8 and `cu130` on `sm_80`), the Four Audio Evaluation Red Lines, the Eight-Element contract, the `AR-01` counterfactual audio-masking gate, and audio file / SHA-256 integrity across `ch34_hardcases_diff.jsonl`:

```bash
# List all 16 diagnostic angles (A01..A16) or all 60 evaluation recipes (Q-01..Q-60)
.venv/bin/python codes/recipes/eval_bench.py --list-angles
.venv/bin/python codes/recipes/eval_bench.py --list-recipes

# CPU-only offline dry-run: verify zero hardcoded scores, AR-01 masking gate, and SHA-256 of all 5 hard cases
.venv/bin/python codes/recipes/eval_bench.py --mode dry-run --arch sm_80 --dtype bf16
```

## Related Links

- Unified CLI evaluator: [`codes/recipes/eval_bench.py`](../../codes/recipes/eval_bench.py)
- Linked textbook chapters: [Chapter 31 · Audio Evaluation Principles, Four Red Lines, Eight Elements, and Anti-Shortcut Engineering](../../chapters_en/31_eval-principles-anti-shortcuts.md), [Chapter 32 · Audio Evaluation Benchmarks (Part I): 21 Core Benchmarks and 20 Real Cases across Tracks 1–2](../../chapters_en/32_benchmarks-tracks-1-2-cases.md), [Chapter 33 · Audio Evaluation Benchmarks (Part II): 24 Core Benchmarks and 24 Diagnostic Cases Across Tracks 3–5](../../chapters_en/33_benchmarks-tracks-3-5-cases.md), [Chapter 34 · Audio Evaluation Benchmarks (Part III): 20 Core Benchmarks Across Tracks 6–7, 16 Diagnostic Cases, and 5 Hard-Case Dissections](../../chapters_en/34_benchmarks-tracks-6-7-hardcases.md)
- Ecosystem and license ledger: [`ecosystem/README_EN.md`](../../ecosystem/README_EN.md), [HB-06](../../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md)
