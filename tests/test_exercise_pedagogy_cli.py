"""Anti-regression tests for the zero-GPU exercise pedagogical CLI scaffolding.

Guards four pedagogy invariants across all registered zero-GPU chapter/appendix suites:
1. Every registered exercise emits Chinese characters under `--lang zh --trace`
   (0 English-only trace leaks), with catalog floors dynamically validated against
   `scripts/book_manifest.json` and `schema/exercise_registry_v3.json`.
2. Zero raw Python dict dumps (`{'` or `{"`) appear in `--trace` output across all
   exercises (both `zh` and `en`), and every exercise emits at least 2 numbered
   step lines (`>= 2` non-empty trace lines).
3. All `--param`-enabled student-task exercises (`>= 48`) mention every registered
   `ParamSpec.name` verbatim (word-boundary match) in both `try_it_zh` and
   `try_it_en`, auto-render a copy-pasteable
   `scripts/omni_lab.py run ... --param <name>=... --trace` command in both `zh`
   and `en` cards, and every rendered `--param` command runs cleanly (exit code 0).
4. `quickstart_demo.py` preserves its exact `run_quickstart()` numeric contract
   while appending beginner intuition takeaways and next-step CLI commands in both
   Chinese and English reports.
"""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import re
import shlex
import unittest

from codes.chapters.ch00 import quickstart_demo
from scripts.check_exercise_catalog import suites
from scripts.manifest_utils import is_v3_active, load_manifest, quality_floors, v3_architecture

_ROOT = Path(__file__).resolve().parents[1]
_V3_REGISTRY_PATH = _ROOT / "schema" / "exercise_registry_v3.json"
_MIN_BOOK_EXERCISES_BASE = 338
_MIN_CLI_SPECS_BASE = 338
_MIN_STUDENT_TASKS_BASE = 48

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_RAW_DICT_RE = re.compile(r"\{['\"]")
_WORD_CHAR_CLASS = r"[A-Za-z0-9_]"


def _min_book_exercises() -> int:
    manifest = load_manifest(_ROOT)
    floor = int(quality_floors(manifest).get("min_exercises", _MIN_BOOK_EXERCISES_BASE))
    if is_v3_active(manifest):
        v3_floors = v3_architecture(manifest).get("quality_floors_v3")
        if isinstance(v3_floors, dict) and isinstance(v3_floors.get("min_exercises"), int):
            floor = max(floor, int(v3_floors["min_exercises"]))
    return max(_MIN_BOOK_EXERCISES_BASE, floor)


def _load_registry_counts() -> dict[str, int]:
    if not _V3_REGISTRY_PATH.is_file():
        return {}
    try:
        data = json.loads(_V3_REGISTRY_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    counts = data.get("counts")
    return counts if isinstance(counts, dict) else {}


class TestExercisePedagogyCLI(unittest.TestCase):
    """Full-catalog pedagogy regression checks across all registered exercises."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._suites = tuple(suites())

    def test_catalog_count_and_zh_trace_has_chinese_for_all_338_exercises(self) -> None:
        total = 0
        book_ids: set[str] = set()
        no_zh: list[str] = []
        for _name, cli in self._suites:
            for spec in cli.specs:
                total += 1
                book_ids.update(spec.textbook_ids)
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    spec.fn(trace=True, lang="zh")
                out = buf.getvalue()
                if not _CJK_RE.search(out):
                    no_zh.append(f"{cli.chapter_id}:{spec.id}")

        min_book = _min_book_exercises()
        self.assertGreaterEqual(
            total,
            _MIN_CLI_SPECS_BASE,
            f"Expected >= {_MIN_CLI_SPECS_BASE} registered CLI exercises, got {total}",
        )
        self.assertGreaterEqual(
            len(book_ids),
            min_book,
            f"Expected >= {min_book} textbook exercises, got {len(book_ids)}",
        )
        reg_counts = _load_registry_counts()
        if reg_counts:
            reg_book = reg_counts.get("active_textbook_exercises")
            if isinstance(reg_book, int) and not isinstance(reg_book, bool):
                self.assertGreaterEqual(reg_book, _MIN_BOOK_EXERCISES_BASE)
        self.assertEqual(
            no_zh,
            [],
            f"Exercises leaking English-only output under --lang zh --trace: {no_zh}",
        )

    def test_all_338_exercises_have_multistep_non_dict_trace(self) -> None:
        raw_dicts: list[str] = []
        too_short: list[str] = []
        for _name, cli in self._suites:
            for spec in cli.specs:
                for lang in ("zh", "en"):
                    buf = io.StringIO()
                    with contextlib.redirect_stdout(buf):
                        spec.fn(trace=True, lang=lang)
                    out = buf.getvalue()
                    lines = [ln for ln in out.splitlines() if ln.strip()]
                    if _RAW_DICT_RE.search(out):
                        raw_dicts.append(f"{cli.chapter_id}:{spec.id}:{lang}")
                    if len(lines) < 2:
                        too_short.append(f"{cli.chapter_id}:{spec.id}:{lang} (lines={len(lines)})")

        self.assertEqual(
            raw_dicts,
            [],
            f"Raw Python dict dumps found in --trace output: {raw_dicts}",
        )
        self.assertEqual(
            too_short,
            [],
            f"Single-line or empty --trace outputs found (< 2 steps): {too_short}",
        )

    def test_all_48_param_exercises_try_it_alignment_and_runnable_commands(self) -> None:
        param_count = 0
        try_it_mismatches: list[str] = []
        card_missing_cmds: list[str] = []
        exec_failures: list[str] = []

        for _name, cli in self._suites:
            tasks = cli._get_student_tasks()
            for spec in cli.specs:
                task = tasks.get(spec.id)
                if task is None or not task.params:
                    continue
                param_count += 1
                param_names = [p.name for p in task.params]

                for pname in param_names:
                    word_re = re.compile(
                        rf"(?<!{_WORD_CHAR_CLASS}){re.escape(pname)}(?!{_WORD_CHAR_CLASS})"
                    )
                    if not word_re.search(spec.try_it_zh or ""):
                        try_it_mismatches.append(f"{cli.chapter_id}:{spec.id}:zh missing {pname}")
                    if not word_re.search(spec.try_it_en or ""):
                        try_it_mismatches.append(f"{cli.chapter_id}:{spec.id}:en missing {pname}")

                res_zh = spec.fn(trace=False, lang="zh")
                card_zh = cli.format_card(spec, res_zh, lang="zh")
                card_en = cli.format_card(spec, res_zh, lang="en")

                for lang, card, prefix in (
                    ("zh", card_zh, "可直接运行:"),
                    ("en", card_en, "Try running:"),
                ):
                    if prefix not in card:
                        card_missing_cmds.append(f"{cli.chapter_id}:{spec.id}:{lang} missing '{prefix}'")
                    for pname in param_names:
                        if f"--param {pname}=" not in card:
                            card_missing_cmds.append(
                                f"{cli.chapter_id}:{spec.id}:{lang} missing '--param {pname}='"
                            )

                cmd_line = None
                for ln in card_zh.splitlines():
                    if "可直接运行:" in ln:
                        cmd_line = ln.split("可直接运行:", 1)[1].strip()
                        break
                if cmd_line is None:
                    exec_failures.append(f"{cli.chapter_id}:{spec.id}: no command extracted")
                    continue

                toks = shlex.split(cmd_line)
                param_args: list[str] = []
                idx = 0
                while idx < len(toks):
                    if toks[idx] == "--param" and idx + 1 < len(toks):
                        param_args.extend(["--param", toks[idx + 1]])
                        idx += 2
                    else:
                        idx += 1

                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = cli.main(["--exercise", spec.id, "--trace", "--quiet", *param_args])
                if rc != 0:
                    exec_failures.append(f"{cli.chapter_id}:{spec.id}: exit code {rc}")

        self.assertGreaterEqual(
            param_count,
            _MIN_STUDENT_TASKS_BASE,
            f"Expected >= {_MIN_STUDENT_TASKS_BASE} parameterized exercises, found {param_count}",
        )
        reg_counts = _load_registry_counts()
        if reg_counts:
            reg_tasks = reg_counts.get("student_tasks_mapped")
            if isinstance(reg_tasks, int) and not isinstance(reg_tasks, bool):
                self.assertGreaterEqual(reg_tasks, _MIN_STUDENT_TASKS_BASE)
        self.assertEqual(try_it_mismatches, [], f"try_it parameter name mismatches: {try_it_mismatches}")
        self.assertEqual(card_missing_cmds, [], f"Rendered CLI card command issues: {card_missing_cmds}")
        self.assertEqual(exec_failures, [], f"Generated --param command execution failures: {exec_failures}")

    def test_quickstart_demo_report_takeaways_and_next_commands(self) -> None:
        res = quickstart_demo.run_quickstart()
        self.assertEqual(res["sample_rate"], 16000)
        self.assertEqual(res["n_samples"], 40960)
        self.assertGreater(res["speedup"], 1.0)

        for lang, expected_phrases in (
            (
                "zh",
                (
                    "这 4 组数字说明了什么",
                    "first_omni_lab --pool 8",
                    "scripts/omni_lab.py run E00-01 --trace",
                ),
            ),
            (
                "en",
                (
                    "what these 4 numbers mean",
                    "first_omni_lab --pool 8",
                    "scripts/omni_lab.py run E00-01 --trace",
                ),
            ),
        ):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = quickstart_demo.main(["--lang", lang])
            self.assertEqual(rc, 0)
            out = buf.getvalue()
            for phrase in expected_phrases:
                self.assertIn(phrase, out, f"quickstart_demo ({lang}) missing expected phrase: {phrase!r}")


if __name__ == "__main__":
    unittest.main()
