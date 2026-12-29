---
name: omni-exercises-and-kernels
description: >-
  Guides authoring, modifying, and verifying the 40 standalone pure-NumPy v3
  teaching kernels (codes/kernels/g01..g40), 6 fast v3 exercise packages
  (codes/kernels/exercises/vol1..6_v3_exercises.py, 164 new exercises), 23
  backward-compatible cli_runner.py suites (58 core/*.py modules),
  schema/exercise_registry_v3.json (420 active plus 82 archived specs, 48
  mapped student tasks: 46 active + 2 archived E00-08, E20-10), 38+38
  standalone pure-solution workbooks (ex01..ex38, 420 CLI
  exercises) and 16+16 capstones (exercises/capstones.md), 6-station
  codes/omni_mini/, 10 codes/recipes/, 18 micro-toys (codes/toys/toy01..18), 5
  workshops (28 smoke tests), scripts/omni_lab.py 8 subcommands, and
  non-circular v3 numeric (926) and transfer (40 groups / 155 probes) oracles.
  Activate when editing kernels, exercises, micro-toys, omni_mini, recipes,
  workshops, or verification checks. Do not use for browser labs, figure
  layouts, or release packaging.
---

# Omni Exercises & Zero-GPU Kernels Runbook

Ground truth (`schema/counts_ssot.json` + `schema/exercise_registry_v3.json`):
- **Kernels & exercise packages**: **40** standalone pure-NumPy v3 teaching kernels (`codes/kernels/g01..g40*.py`) + **6** fast v3 exercise packages (`codes/kernels/exercises/vol{1,2,3,4,5,6}_v3_exercises.py`, **164** new exercises) + **23** zero-modification compatibility `cli_runner.py` suites (`codes/chapters/{ch00..ch19,appendix_a..c}/`, **58** `core/*.py` modules).
- **Exercise registry & workbooks**: `schema/exercise_registry_v3.json` tracks **420** active textbook CLI exercises + **82** archived CLI extensions = **502** registered specs and **48** mapped student tasks (**46** active + **2** archived: `E00-08`, `E20-10`); **38 + 38** standalone pure-solution workbooks (`exercises/ex01..ex38*.md` & `exercises_en/ex01..ex38*.md`, exact **420** CLI exercises) + **16 + 16** standalone system-design capstones (`exercises/capstones.md` & `exercises_en/capstones.md`, `CAP-01..16` + 12 backward-compatible `legacy-cap-XX` anchors).
- **Mini-systems, recipes, micro-toys & workshops**: **6-station** end-to-end mini-pipeline (`codes/omni_mini/s01_listen_clear.py`..`s06_eval_graduation_gate.py`), **10** runnable engineering scripts under `codes/recipes/` (`r01_whisper_lora_sft_a800.py`..`r08_codec_vocoder_hetero_quant.py`, `eval_bench.py`, `live_mic_100loc.py`), **18** `< 120`-line pure-NumPy micro-toys (`codes/toys/toy01..18*.py`), and **5** zero-GPU workshops (`workshops/01_voice_agent_duplex/`, `02_codec_eval_and_redlines/`, `03_omni_sft_data_and_lora/`, `04_streaming_edge_and_safety/`, `05_thinker_rl_and_safety/`, **28** smoke tests: `6+5+5+6+6`).
- **Unified CLI & runtime**: `scripts/omni_lab.py` **8** top-level subcommands (`list / labs / run / audio / doctor / toy / check / workshop`), `codes/chapters/ch00/io_contracts.py`, and `pyproject.toml` requiring only `numpy>=1.26` (Python `>=3.10`) for the core learning runtime.

## 1. Inventory, Manifest Routing (`omni_lab.py`) & Architecture

- **v3 standalone kernel layer (`codes/kernels/`)**: 40 pure-NumPy single-topic teaching kernels (`codes/kernels/g01..g40*.py`) paired with 6 volume-grouped fast exercise runners (`codes/kernels/exercises/vol{1,2,3,4,5,6}_v3_exercises.py`, 164 new exercises) and registered in `schema/exercise_registry_v3.json`.
- **Legacy compatibility layer (`codes/chapters/`)**: all **23** physical packages (`ch00..ch19`, `appendix_a..c`; 58 `core/*.py` modules) remain physically intact with zero breaking renames so historical scripts, figures, and audio generators keep exact compatibility. Each chapter exposes one runner built on `codes/chapters/ch00/cli_runner.py`.
- **Unified semantic CLI routing (`scripts/omni_lab.py`)**: do NOT assume a 1:1 `chNN -> codes/chapters/chNN` directory mapping. Route modern 44-chapter and exercise IDs (`E01-01..`, `C01..C08`) through `scripts/omni_lab.py` backed by `scripts/book_manifest.json` and `schema/exercise_registry_v3.json`.
- **Shared I/O contracts & single implementation**: strict JSON serialization (`allow_nan=False`), finite-float validation, and safe writes live in `codes/chapters/ch00/io_contracts.py` (`strict_json_loads`, `write_json_report`). Edit only the single canonical kernel implementation—never duplicate kernel math inside figure scripts, audio generators, or test fixtures.
- **Interactive curriculum verifier**: `scripts/learning_path.py` runs the interactive CLI verifier backed by `tests/test_learning_path.py`.

## 2. Strict CLI & Output Contracts

Every chapter and v3 exercise runner MUST satisfy all invariants:

- **Bilingual listing**: `--list` renders ZH cards; `--list --lang en` MUST emit **0 CJK characters** (enforced by `tests/test_pedagogical_guardrails.py`).
- **Traced & structured execution**: support `--exercise <ID> --trace` and `--json --lang en`. JSON output MUST preserve exact registered `specs` key order and serialize strictly with `allow_nan=False` (finite values only).
- **Zero-GPU & pure scientific stack**: use pure NumPy and the Python standard library only inside `.venv`, with fixed deterministic seeds so outputs are bit-reproducible across CPU platforms.
- **Per-package runtime budget**: each runner MUST finish in **`<= 0.6 s`** on CPU so the full unittest suite, 5 workshops (**28** smoke tests: `6+5+5+6+6`), and portable CI remain fast offline.
- **Anchor & registry parity**: every textbook `<a id="eNN-MM">` anchor across all **38 + 38** workbooks (`exercises/ex*.md` & `exercises_en/ex*.md`) and **16 + 16** capstones (`exercises{,_en}/capstones.md`, `CAP-01..16` + 12 `legacy-cap-XX`) MUST map cleanly through `schema/exercise_registry_v3.json` and `scripts/check_exercise_catalog.py`.
- **Student fill-in workbench (`--mode {ref,student}`, `--check-student`, `--param KEY=VAL`)**: `codes/chapters/ch00/cli_runner.py` remains stdlib-only and defaults to `--mode ref`. Across all **48** mapped student tasks (**46** active + **2** archived: `E00-08`, `E20-10`), `--mode student --check-student` MUST exit `1` on incomplete/mismatching stubs with **zero oracle numeric leakage**, and `--param KEY=VAL` overrides must reject invalid keys or out-of-range values with exit code `2`.

## 2b. 18 Micro-Toys, 6-Station `omni_mini`, 10 `recipes/`, 5 Workshops & Workbooks

- **18 Pure-NumPy Micro-Toys (`codes/toys/toy01..18*.py`)**: single-file audible/mechanistic failure scripts strictly `<= 120` lines each, zero GPU (pure NumPy + stdlib), supporting `--in WAV`, `--out DIR`, `--student` fill-in verification, and `--lang {zh,en}` via `scripts/omni_lab.py toy <list|all|01..18>`; covered by `tests/test_toys_v2.py`.
- **6-Station `codes/omni_mini/`**: progressive end-to-end pure-NumPy voice-agent miniature (`s01_listen_clear.py`, `s02_understand_and_zoom.py`, `s03_duplex_and_rollback.py`, `s04_train_without_blindness.py`, `s05_safety_guardrails.py`, `s06_eval_graduation_gate.py`).
- **10 Engineering Recipes (`codes/recipes/`)**: `r01_whisper_lora_sft_a800.py` through `r08_codec_vocoder_hetero_quant.py` plus `eval_bench.py` (paired with `assets/eval_recipes/benchmarks_cli.json`) and `live_mic_100loc.py`.
- **5 Zero-GPU Workshops (`workshops/`)**: `workshops/01_voice_agent_duplex/` (6), `workshops/02_codec_eval_and_redlines/` (5), `workshops/03_omni_sft_data_and_lora/` (5), `workshops/04_streaming_edge_and_safety/` (6), and `workshops/05_thinker_rl_and_safety/` (6) = **28** smoke tests (`6+5+5+6+6`). **Important CI boundary**: `scripts/run_portable_ci.py` runs `tests/` only and does **NOT** automatically execute `workshops/`—always run `.venv/bin/python scripts/omni_lab.py workshop smoke` (or `.venv/bin/python -m unittest discover -s workshops -v`) manually after editing workshops or before release.
- **38 + 38 Pure-Solution Workbooks & 16 + 16 Capstones**: `exercises/ex01..ex38*.md` and `exercises_en/ex01..ex38*.md` house all **420** active CLI exercises, while `exercises/capstones.md` and `exercises_en/capstones.md` house **16 + 16** standalone `CAP-01..16` system-design capstones (preserving 12 `legacy-cap-XX` anchors). `scripts/extract_exercises_v2.py` operates strictly on Chinese source extraction and does NOT process `exercises_en/`; mirror English workbook edits cleanly and verify 1:1 anchor parity with `scripts/check_exercise_catalog.py`.
- **`scripts/omni_lab.py` 8-Subcommand Quick Reference**:
  - `list [--lang zh|en] [--json]` — print chapter <-> `code_pkg` <-> exercise prefix mapping;
  - `labs [--lang zh|en] [--json]` — list the 14 active browser tools and 4 fused redirect shells (`retired_lab_redirects`) with local preview URLs;
  - `run <chXX|appendix_a|appendix_b|appendix_c|E??-??|C??> [extra_args...]` — route chapter/exercise/triage IDs to the owning runner;
  - `audio <chXX|all> [--lang zh|en] [--list-only] [--check] [--json]` — inspect, verify, or print bilingual guides for the 18 chapter audio suites;
  - `doctor [--audio] [--json]` — offline health check for Python/NumPy, manifest, real-audio masters, Audio Pack v2, and 18 micro-toys;
  - `toy <list|all|01..18> [--in WAV] [--out DIR] [--student] [--break [MODE]] [--verify] [--lang zh|en] [--json]` — run or verify student mode across the 18 micro-toys;
  - `check [<E??-??|chXX|all>] [--progress] [--lang zh|en] [--json]` — verify student fill-in stubs across the 48 mapped student tasks (46 active + 2 archived: `E00-08`, `E20-10`; `omni_lab.py check --progress` counts progress against the **46** active tasks);
  - `workshop [list|smoke|run <name>|journey [--run] [--station S01..S06] [--out DIR]] [--json]` — list, smoke-test (5 workshops / 28 tests: `6+5+5+6+6`), run a zero-GPU workshop, or run the 6-station `omni_mini` journey.

## 3. Non-Circular Independent Verification

Never copy code output into expected test values or write self-comparing assertions:

- **v3 independent numeric oracles (`scripts/exercise_numeric_checks_v3.py`)**: pins **926** hand-derived independent field checks across the 420 active textbook exercises (alongside compatibility coverage in `scripts/exercise_numeric_checks.py`). Derive every new expected value from closed-form math or independent reference formulas.
- **v3 transfer & alternate-input controls (`scripts/exercise_transfer_checks_v3.py`)**: verifies **40** kernel probe groups / **155** alternate-input and changed-condition assertions (alongside `scripts/exercise_transfer_checks.py`) so kernels cannot pass by hardcoding worked-example constants.

## 4. Cross-Pipeline Blast Radius

Editing any `codes/chapters/**/core/*.py`, `codes/kernels/*.py`, or `codes/chapters/ch00/io_contracts.py` transitively invalidates downstream cryptographic digests and counts:

- **Quantitative figures** (see [`omni-figure-pipeline`](../omni-figure-pipeline/SKILL.md) §6): `codes/chapters/ch00/io_contracts.py` invalidates all 99 quant PNGs; `codes/chapters/ch00/core/math_foundations.py` and `codes/chapters/ch00/quickstart_demo.py` invalidate all 44 Part 1 quant PNGs; per-chart Part 2 `core/*.py` dependencies flow via `scripts/figure_dependencies.py:chart_inputs()` (plus explicit `codes/chapters/ch10/core/data_curriculum_mixer.py` -> `fig54`). Verify with `scripts/portable_figure_report_checks.py`.
- **Audio manifests** (see [`omni-audio-lab-authoring`](../omni-audio-lab-authoring/SKILL.md)): all 18 suites record `core/*.py` and real-audio master hashes in `MANIFEST.json` under `generator_inputs`, and support both `-m` module execution and direct script invocation without `PYTHONPATH`. Run the affected `generate_chNN_audio --check` after editing `core/*.py`.
- **Exercise registry & counts SSOT**: after adding or retiring any exercise spec, micro-toy, or workshop, sync and verify `schema/exercise_registry_v3.json` and `schema/counts_ssot.json` via `scripts/sync_counts_ssot.py --check`.

## 5. Verification Commands

```bash
# 1. Execute unified CLI health check, 5-workshop smoke tests (28 tests) & catalog check
.venv/bin/python scripts/omni_lab.py doctor
.venv/bin/python scripts/omni_lab.py workshop smoke
.venv/bin/python scripts/check_exercise_catalog.py --run
.venv/bin/python scripts/sync_counts_ssot.py --check

# 2. Run independent numeric & alternate-input transfer oracles (v3 + compatibility)
.venv/bin/python scripts/review_exercises.py --verify
.venv/bin/python scripts/review_exercises.py --transfer
.venv/bin/python -m unittest tests/test_v3_exercises.py tests/test_exercise_numeric_checks.py tests/test_exercise_pedagogy_cli.py tests/test_toys_v2.py tests/test_cli_runner.py tests/test_student_stubs.py tests/test_phase4_regressions.py tests/test_revision_review.py tests/test_pedagogical_guardrails.py tests/test_learning_path.py

# 3. Full test (1,076 unit tests, separate from workshops/) & 5-workshop smoke suites (28 tests)
.venv/bin/python -m unittest discover -s tests           # 1,076 unit tests (separate from workshops/ 28 smoke tests)
.venv/bin/python -m unittest discover -s workshops -v   # 28 workshop smoke tests (6+5+5+6+6)

# 4. Check downstream figure & audio generator_inputs digest integrity after any kernel edit
.venv/bin/python scripts/portable_figure_report_checks.py
for s in codes/chapters/ch*/examples/generate_ch*_audio.py; do
  mod="${s%.py}"; mod="${mod//\//.}"
  .venv/bin/python -m "$mod" --check
done
```
