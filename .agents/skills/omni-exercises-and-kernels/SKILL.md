---
name: omni-exercises-and-kernels
description: >-
  Guides authoring, modifying, and verifying the 36 logical pure-NumPy zero-GPU
  teaching kernels (58 core/*.py modules), 23 cli_runner.py suites, 338 textbook
  exercises plus 4 CLI-only extensions, io_contracts.py, and non-circular
  verification oracles. Activate when editing chapter kernels, CLI runners,
  exercise outputs, or numeric and transfer checks.
---

# Omni Exercises & Zero-GPU Kernels Runbook

Ground truth: **36** logical pure-NumPy kernels (**58** `core/*.py` modules), **23** unified `cli_runner.py` suites (`ch00..ch19` and `appendix_a..c`), `codes/chapters/ch00/io_contracts.py`, **338** stably numbered textbook exercises + **4** CLI-only extensions (`E09-09`–`E09-12`) = **342** catalog rows in `scripts/review_exercises.py`, and **338** distinct CLI keys because Appendix B merges 4 textbook pairs across `E21-01..12` into 8 CLI cards `E21-01..08`.

## 1. Inventory & Architecture

- Authoritative math lives in `codes/chapters/{ch00..ch19,appendix_a..c}/core/*.py`; each chapter exposes one runner (`chapter00_exercises.py`, `chapterNN_experiments.py`, or `verify_*.py`) built on `codes/chapters/ch00/cli_runner.py`.
- Shared strict JSON serialization, finite-float validation, and safe file writes live in `codes/chapters/ch00/io_contracts.py` (`strict_json_loads`, `write_json_report`).
- Edit only the single canonical implementation in `core/*.py`—never duplicate kernel math inside figure scripts, audio generators, or test fixtures.

## 2. Strict CLI & Output Contracts

Every chapter CLI runner MUST satisfy all five invariants:

- **Bilingual listing**: `--list` renders ZH cards; `--list --lang en` MUST emit **0 CJK characters** (enforced across all 23 suites by `tests/test_pedagogical_guardrails.py`).
- **Traced & structured execution**: support `--exercise <ID> --trace` and `--json --lang en`. JSON output MUST preserve the exact registered `specs` key order and serialize strictly with `allow_nan=False` (finite values only).
- **Zero-GPU & pure scientific stack**: use pure NumPy and the Python standard library only inside `.venv`, with fixed deterministic seeds so outputs are bit-reproducible across CPU platforms.
- **Per-chapter runtime budget**: each chapter runner MUST finish in **`<= 0.6 s`** on CPU so the full 600-test suite and portable CI remain fast offline.
- **Anchor & catalog parity**: every textbook `<a id="eNN-MM">` anchor in `chapters/*.md` and `chapters_en/*.md` MUST map 1:1 through `spec.textbook_ids` in `scripts/check_exercise_catalog.py`.

## 3. Non-Circular Independent Verification

Never copy code output into expected test values or write self-comparing assertions:

- **Independent numeric oracles (`scripts/exercise_numeric_checks.py`)**: pins **751** hand-derived field checks across all 342 catalog rows (**214** calculation checks, **105** fixture checks, **23** condition checks). Derive every new expected value from closed-form math or independent reference formulas.
- **Transfer & alternate-input controls (`scripts/exercise_transfer_checks.py`)**: verifies **57** alternate-input / changed-condition probes so kernels cannot pass by hardcoding worked-example constants.
- **Call-site instrumentation (`scripts/exercise_source_map.py`)**: uses Python `sys.monitoring` in a clean process to audit cold/warm call sites and confirm exercises genuinely execute their declared `core/*.py` functions.

## 4. Cross-Pipeline Blast Radius

Editing any `codes/chapters/**/core/*.py` module or `codes/chapters/ch00/io_contracts.py` transitively invalidates downstream cryptographic digests:

| Modified File | Downstream Invalidation | Follow-Up Check |
|---|---|---|
| `codes/chapters/ch00/io_contracts.py` | All **99** quant figures (Part 1 + Part 2) + EN twins | Rebuild Part 1/2 + EN figures |
| `codes/chapters/ch00/core/math_foundations.py`, `quickstart_demo.py` | All **44** Part 1 quant figures (`PART1_INPUTS`) + EN twins | Rebuild Part 1 + EN figures |
| `codes/chapters/**/core/*.py` | Auto-tracked Part 2 figures (`scripts/figure_dependencies.py`, `PART2_INPUTS`) + audio `MANIFEST.json` `INPUTS` | Run `portable_figure_report_checks.py` & `audit_audio_inventory.py` |

See [`omni-figure-pipeline`](../omni-figure-pipeline/SKILL.md) and [`omni-audio-lab-authoring`](../omni-audio-lab-authoring/SKILL.md) whenever kernel edits trigger figure or audio rebuilds.

## 5. Verification Commands

```bash
# 1. Execute and verify all 23 CLI suites & bilingual exercise catalog
.venv/bin/python scripts/check_exercise_catalog.py --run

# 2. Run 751 independent field checks & 57 alternate-input transfer probes
.venv/bin/python scripts/review_exercises.py --verify
.venv/bin/python scripts/review_exercises.py --transfer

# 3. Run exercise, CLI, revision & pedagogical guardrail tests (and full suite)
.venv/bin/python -m unittest tests/test_exercise_numeric_checks.py tests/test_cli_runner.py tests/test_revision_review.py tests/test_pedagogical_guardrails.py
.venv/bin/python -m unittest discover -s tests

# 4. Check downstream figure & audio digest integrity after any kernel edit
.venv/bin/python scripts/portable_figure_report_checks.py
.venv/bin/python scripts/audit_audio_inventory.py
```
