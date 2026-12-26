---
name: omni-exercises-and-kernels
description: >-
  Guides authoring, modifying, and verifying the 36 logical pure-NumPy zero-GPU
  teaching kernels (58 core/*.py modules), 12 single-file micro-toys, 4
  workshops (17 smoke tests), 23 cli_runner.py suites, 23+23 standalone
  exercise workbooks (338 textbook exercises plus 4 CLI-only extensions),
  io_contracts.py, and non-circular verification oracles. Activate when editing
  chapter kernels, micro-toys, workshops, CLI runners, exercise outputs, or
  numeric and transfer checks. Do not use for browser labs, figure layouts, or
  release packaging.
---

# Omni Exercises & Zero-GPU Kernels Runbook

Ground truth: **36** logical pure-NumPy kernels (**58** `core/*.py` modules), **12** `<120`-line micro-toys (`codes/toys/`), **4** zero-GPU workshops (`workshops/`, **17** smoke tests), **23** unified `cli_runner.py` suites (`ch00..ch19` and `appendix_a..c`), **23 + 23** standalone exercise workbooks (`exercises/` & `exercises_en/`, 332 chapter exercises + 6 Appendix C checks = **338** textbook exercises + **4** CLI-only extensions `E11-09`–`E11-12` = **342** catalog rows in `scripts/review_exercises.py`), **8** `scripts/omni_lab.py` subcommands (`list / labs / run / audio / doctor / toy / check / workshop`), `codes/chapters/ch00/io_contracts.py`, and `pyproject.toml` requiring only `numpy>=1.26` (Python `>=3.10`) for the core learning runtime (`min_exercises: 338` in `scripts/book_manifest.json` remains active in `scripts/quality_check.py`). Appendix B decouples its 12 textbook exercises (`--exercise E22-01..12`) from its 8 triage cards (`--triage-card C01..C08`).

## 1. Inventory, Manifest Routing (`omni_lab.py`) & Architecture

- Authoritative math lives in `codes/chapters/{ch00..ch19,appendix_a..c}/core/*.py`; each chapter exposes one runner (`chapter00_exercises.py`, `chapterNN_experiments.py`, or `verify_*.py`) built on `codes/chapters/ch00/cli_runner.py`.
- **Unified semantic CLI routing (`omni_lab.py`)**: because 15 of 20 numbered chapters (`ch01..ch20`) preserve pre-renumbering compatibility paths (`codes/chapters/ch*/` — notably **`ch12` and `ch13` both route to `code_pkg: ch10`** under `codes/chapters/ch10/`), do NOT physically rename those packages or assume a 1:1 `chNN -> codes/chapters/chNN` directory mapping. Instead, expose and route modern chapter/exercise IDs (`ch04 E04-01`, etc.) through `omni_lab.py` (under `scripts/`) backed by `scripts/book_manifest.json` (`code_pkg`), while keeping all `student/stubs.py`, CLI banners, and `--guide` labels aligned with current 26-chapter numbering.
- Shared strict JSON serialization, finite-float validation, and safe file writes live in `codes/chapters/ch00/io_contracts.py` (`strict_json_loads`, `write_json_report`).
- Edit only the single canonical implementation in `core/*.py`—never duplicate kernel math inside figure scripts, audio generators, or test fixtures.
- Interactive curriculum verifier: `scripts/learning_path.py` runs the 4-station interactive CLI verifier backed by `tests/test_learning_path.py`.

## 2. Strict CLI & Output Contracts

Every chapter CLI runner MUST satisfy all five invariants:

- **Bilingual listing**: `--list` renders ZH cards; `--list --lang en` MUST emit **0 CJK characters** (enforced across all 23 suites by `tests/test_pedagogical_guardrails.py`).
- **Traced & structured execution**: support `--exercise <ID> --trace` and `--json --lang en`. JSON output MUST preserve the exact registered `specs` key order and serialize strictly with `allow_nan=False` (finite values only).
- **Zero-GPU & pure scientific stack**: use pure NumPy and the Python standard library only inside `.venv`, with fixed deterministic seeds so outputs are bit-reproducible across CPU platforms.
- **Per-chapter runtime budget**: each chapter runner MUST finish in **`<= 0.6 s`** on CPU so the full **895**-test (**86**-suite) unittest run plus **4** workshops (**17** smoke tests) and portable CI remain fast offline.
- **Anchor & catalog parity**: every textbook `<a id="eNN-MM">` anchor across `exercises/*.md`, `exercises_en/*.md`, and Appendix C (`chapters{,_en}/23_appendix-advanced-math.md`) MUST map 1:1 through `spec.textbook_ids` in `scripts/check_exercise_catalog.py`.
- **Student fill-in workbench (`--mode {ref,student}`, `--check-student`, `--param KEY=VAL`)**: `codes/chapters/ch00/cli_runner.py` remains stdlib-only and defaults to `--mode ref`. Across `codes/chapters/chNN/student/stubs.py`, `--mode student --check-student` MUST exit `1` on incomplete/mismatching stubs with **zero oracle numeric leakage**, and `--param KEY=VAL` overrides must reject invalid keys or out-of-range values with exit code `2`.

## 3. Non-Circular Independent Verification

Never copy code output into expected test values or write self-comparing assertions:

- **Independent numeric oracles (`scripts/exercise_numeric_checks.py`)**: pins **751** hand-derived field checks across all **342** catalog rows (**214** calculation / **476** fields, **105** fixture / **227** fields, **23** condition / **48** fields). Derive every new expected value from closed-form math or independent reference formulas.
- **Transfer & alternate-input controls (`scripts/exercise_transfer_checks.py`)**: verifies **57** alternate-input / changed-condition probes across **24** exercise IDs so kernels cannot pass by hardcoding worked-example constants.

## 4. Cross-Pipeline Blast Radius

Editing any `codes/chapters/**/core/*.py` module or `codes/chapters/ch00/io_contracts.py` transitively invalidates downstream cryptographic digests:

- **Quantitative figures** (see [`omni-figure-pipeline`](../omni-figure-pipeline/SKILL.md) §6 for the full matrix): `codes/chapters/ch00/io_contracts.py` invalidates all 99 quant PNGs; `codes/chapters/ch00/core/math_foundations.py` and `codes/chapters/ch00/quickstart_demo.py` invalidate all 44 Part 1 quant PNGs; per-chart Part 2 `core/*.py` dependencies flow via `scripts/figure_dependencies.py:chart_inputs()` (plus explicit `codes/chapters/ch10/core/data_curriculum_mixer.py` → `fig54`). Verify with `scripts/portable_figure_report_checks.py`.
- **Audio manifests** (see [`omni-audio-lab-authoring`](../omni-audio-lab-authoring/SKILL.md)): all 18 suites record `core/*.py` and real-audio master hashes in `MANIFEST.json` under `generator_inputs`, and support both `-m` module execution and direct script invocation without `PYTHONPATH`. Check the importing generators and regenerate affected manifests even if WAV bytes remain unchanged. Verify via `.venv/bin/python -m codes.chapters.chNN.examples.generate_chNN_audio --check` (or `.venv/bin/python codes/chapters/chNN/examples/generate_chNN_audio.py --check`). Note that `scripts/audit_audio_inventory.py` is generator-independent and does NOT verify `generator_inputs` hashes against `core/*.py`.

## 5. Verification Commands

```bash
# 1. Execute unified CLI health check, workshop smoke tests & all 23 CLI suites
.venv/bin/python scripts/omni_lab.py doctor
.venv/bin/python scripts/omni_lab.py workshop smoke
.venv/bin/python scripts/check_exercise_catalog.py --run

# 2. Run 751 independent field checks & 57 alternate-input transfer probes
.venv/bin/python scripts/review_exercises.py --verify
.venv/bin/python scripts/review_exercises.py --transfer

# 3. Run exercise, micro-toy, CLI, student-stub, Phase 4 regression & guardrail tests
.venv/bin/python -m unittest tests/test_exercise_numeric_checks.py tests/test_exercise_pedagogy_cli.py tests/test_toys_v2.py tests/test_cli_runner.py tests/test_student_stubs.py tests/test_phase4_regressions.py tests/test_revision_review.py tests/test_pedagogical_guardrails.py tests/test_learning_path.py
.venv/bin/python -m unittest discover -s tests
.venv/bin/python -m unittest discover -s workshops -v

# 4. Check downstream figure & audio generator_inputs digest integrity after any kernel edit
.venv/bin/python scripts/portable_figure_report_checks.py
for s in codes/chapters/ch*/examples/generate_ch*_audio.py; do
  mod="${s%.py}"; mod="${mod//\//.}"
  .venv/bin/python -m "$mod" --check
done
```
