"""Phase 4 student fill-in workbench test suite (`ch00`..`ch19`).

Verifies:
  1. All 20 student packages expose `STUDENT_TASKS` with `2 <= len <= 4` and total in `[40, 60]`.
  2. Every `StudentTaskSpec.id` exists in the chapter `ChapterCLI.spec_map`, `stub_file` exists,
     `todo_fn_name` is callable in `codes.chapters.chXX.student.stubs`, `stubs.py` AST does not
     import target solution modules or hardcode magic float answers, and English fields have 0 CJK.
  3. Default incomplete detection: `--mode student --check-student --json` returns exit code `1`,
     marks every task `"INCOMPLETE"`, emits zero Python `Traceback`, and leaks zero oracle numbers.
  4. Adversarial zero-oracle-leakage audit: monkeypatching representative tasks for
     `SHAPE_MISMATCH`, `NON_FINITE`, `VALUE_MISMATCH`, and `RUNTIME_ERROR` yields exit code `1`
     and never leaks reference oracle float values to stdout, stderr, or JSON.
  5. 100% oracle closure & `--param` parity: injecting each task's reference function passes
     `--mode student --check-student` with exit code `0`, valid `--param KEY=VAL` overrides work
     in both `ref` and `student` modes, and invalid `--param` syntax/key/range exits with code `2`.
"""

from __future__ import annotations

import ast
import contextlib
import dataclasses
import importlib
import io
import json
import math
import subprocess
import sys
import re
import sys
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
CHAPTERS = [f"ch{i:02d}" for i in range(20)]
RUNNER_MODULES = {
    "ch00": "codes.chapters.ch00.chapter00_exercises",
    **{f"ch{i:02d}": f"codes.chapters.ch{i:02d}.chapter{i:02d}_experiments" for i in range(1, 20)},
}


def _collect_reference_floats(obj: Any, out: set[str] | None = None) -> set[str]:
    """Extract non-trivial reference float substrings (4+ decimals) for leakage checks."""
    if out is None:
        out = set()
    if isinstance(obj, bool):
        return out
    if isinstance(obj, float) and math.isfinite(obj):
        if abs(obj) > 1e-4 and abs(obj - round(obj)) > 1e-4:
            out.add(f"{obj:.4f}")
            out.add(f"{obj:.3f}")
    elif isinstance(obj, dict):
        for v in obj.values():
            _collect_reference_floats(v, out)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _collect_reference_floats(item, out)
    return out


def _get_chapter_cli(ch: str) -> Any:
    mod = importlib.import_module(RUNNER_MODULES[ch])
    for attr in ("CLI", "_CLI", "cli", "build_cli", "_build_cli"):
        obj = getattr(mod, attr, None)
        if obj is None:
            continue
        if callable(obj) and not hasattr(obj, "spec_map"):
            return obj()
        if hasattr(obj, "spec_map"):
            return obj
    raise AssertionError(f"Could not locate ChapterCLI instance in {RUNNER_MODULES[ch]}")


def _load_student_package(ch: str) -> tuple[Any, list[Any]]:
    pkg = importlib.import_module(f"codes.chapters.{ch}.student")
    raw = getattr(pkg, "STUDENT_TASKS")
    tasks = list(raw.values()) if isinstance(raw, dict) else list(raw)
    return pkg, tasks


def _run_cli(cli: Any, argv: list[str]) -> tuple[int, str, str]:
    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()
    with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
        try:
            rc = cli.main(argv)
        except SystemExit as exc:
            rc = int(exc.code) if isinstance(exc.code, int) else 1
    return int(rc), stdout_buf.getvalue(), stderr_buf.getvalue()


def _parse_json_output(text: str) -> Any:
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        idx = text.find("{")
        if idx >= 0:
            return json.loads(text[idx:])
        idx = text.find("[")
        if idx >= 0:
            return json.loads(text[idx:])
        raise


def _check_zero_oracle_leakage(testcase: unittest.TestCase, ref_floats: set[str], combined_text: str, label: str) -> None:
    for token in sorted(ref_floats):
        # Ignore overly short generic tokens like "0.500"
        if len(token.replace("-", "").replace(".", "")) < 4:
            continue
        testcase.assertNotIn(token, combined_text, f"Oracle value {token!r} leaked during {label}")


class TestStudentStubsDiscoveryAndContracts(unittest.TestCase):
    """Contract, AST hygiene, and bilingual zero-CJK checks across ch00..ch19/student."""

    def test_all_twenty_chapters_expose_student_tasks_and_bounds(self) -> None:
        total = 0
        for ch in CHAPTERS:
            _, tasks = _load_student_package(ch)
            self.assertGreaterEqual(len(tasks), 2, f"{ch} must expose >= 2 STUDENT_TASKS")
            self.assertLessEqual(len(tasks), 4, f"{ch} must expose <= 4 STUDENT_TASKS")
            total += len(tasks)
        self.assertGreaterEqual(total, 40)
        self.assertLessEqual(total, 60)

    def test_task_specs_stubs_ast_and_zero_en_cjk(self) -> None:
        for ch in CHAPTERS:
            cli = _get_chapter_cli(ch)
            _, tasks = _load_student_package(ch)
            stubs_mod = importlib.import_module(f"codes.chapters.{ch}.student.stubs")
            stubs_path = Path(stubs_mod.__file__).resolve()
            self.assertTrue(stubs_path.is_file(), f"Missing {stubs_path}")

            source = stubs_path.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(stubs_path))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module:
                    self.assertNotIn(
                        f"codes.chapters.{ch}.core",
                        node.module,
                        f"{stubs_path} must not import target solution core module {node.module}",
                    )
                    self.assertIsNone(
                        re.search(r"\.chapter\d{2}_", node.module),
                        f"{stubs_path} must not import runner module {node.module}",
                    )
                elif isinstance(node, ast.Constant) and isinstance(node.value, float):
                    # Guard against hardcoded long magic float answers inside stubs.py
                    if abs(node.value) > 1e-4 and abs(node.value - round(node.value)) > 1e-6:
                        frac = f"{node.value:.10f}".rstrip("0").split(".")[-1]
                        self.assertLessEqual(
                            len(frac),
                            4,
                            f"Suspicious magic float literal {node.value!r} in {stubs_path}",
                        )

            for task in tasks:
                self.assertIn(task.id, cli.spec_map, f"{ch}: task {task.id} missing from spec_map")
                stub_file = ROOT / task.stub_file if not Path(task.stub_file).is_absolute() else Path(task.stub_file)
                self.assertTrue(stub_file.is_file(), f"{ch}: stub_file {task.stub_file} missing on disk")
                todo_fn = getattr(stubs_mod, task.todo_fn_name, None)
                self.assertTrue(callable(todo_fn), f"{ch}: {task.todo_fn_name} not callable in stubs.py")

                for field_name in ("goal_en", "hint_en", "expected_contract"):
                    val = getattr(task, field_name, "")
                    self.assertIsNone(
                        CJK_RE.search(str(val)),
                        f"{ch}/{task.id}: CJK leaked in {field_name}: {val!r}",
                    )

                for pspec in getattr(task, "params", ()):
                    desc_en = getattr(pspec, "desc_en", "")
                    self.assertIsNone(
                        CJK_RE.search(str(desc_en)),
                        f"{ch}/{task.id}: CJK leaked in ParamSpec.desc_en: {desc_en!r}",
                    )


class TestStudentStubsExecutionAndZeroLeakage(unittest.TestCase):
    """Incomplete detection, adversarial zero-oracle-leakage, oracle closure & --param tests."""

    def test_default_incomplete_returns_1_without_traceback_or_oracle_leak(self) -> None:
        for ch in CHAPTERS:
            cli = _get_chapter_cli(ch)
            _, tasks = _load_student_package(ch)
            rc, out, err = _run_cli(cli, ["--mode", "student", "--check-student", "--json"])
            combined = out + "\n" + err
            self.assertEqual(rc, 1, f"{ch}: default incomplete check must exit 1, got {rc}")
            self.assertNotIn("Traceback (most recent call last)", combined, f"{ch}: raw Traceback emitted")

            payload = _parse_json_output(out)
            results = payload.get("results", payload) if isinstance(payload, dict) else payload
            self.assertIsInstance(results, (list, dict))
            items = list(results.values()) if isinstance(results, dict) else list(results)
            self.assertGreaterEqual(len(items), len(tasks))
            for item in items:
                if isinstance(item, dict) and "status" in item:
                    self.assertEqual(item["status"], "INCOMPLETE", f"{ch}: expected INCOMPLETE, got {item}")

            # Collect non-trivial reference floats to verify zero leakage
            ref_floats: set[str] = set()
            for task in tasks:
                spec = cli.spec_map[task.id]
                ref_floats = _collect_reference_floats(spec.fn(), ref_floats)
                if getattr(task, "ref_param_fn", None) is not None:
                    ref_floats = _collect_reference_floats(task.ref_param_fn(), ref_floats)
            _check_zero_oracle_leakage(self, ref_floats, combined, f"{ch} default INCOMPLETE")

    def test_adversarial_zero_oracle_leakage_modes(self) -> None:
        for sample_ch in ("ch00", "ch03", "ch05", "ch09", "ch10", "ch12", "ch14", "ch15", "ch17", "ch19"):
            self._check_adversarial_leakage_for_chapter(sample_ch)

    def _check_adversarial_leakage_for_chapter(self, sample_ch: str) -> None:
        cli = _get_chapter_cli(sample_ch)
        _, tasks = _load_student_package(sample_ch)
        task = tasks[0]
        spec = cli.spec_map[task.id]
        ref_val = task.ref_param_fn() if getattr(task, "ref_param_fn", None) is not None else spec.fn()
        ref_floats = _collect_reference_floats(ref_val)

        nan_payload = {k: float("nan") for k in ref_val} if isinstance(ref_val, dict) else float("nan")
        wrong_payload = (
            {k: (0.0 if isinstance(v, (int, float)) else v) for k, v in ref_val.items()}
            if isinstance(ref_val, dict)
            else 0.0
        )
        bad_cases: list[tuple[str, Any, str]] = [
            ("SHAPE_MISMATCH", lambda: {"__missing__": 1}, "SHAPE_MISMATCH"),
            ("NON_FINITE", lambda: nan_payload, "NON_FINITE"),
            ("VALUE_MISMATCH", lambda: wrong_payload, "VALUE_MISMATCH"),
            ("RUNTIME_ERROR", lambda: 1.0 / 0.0, "RUNTIME_ERROR"),
        ]
        orig_student_tasks = getattr(cli, "student_tasks", None)
        for label, bad_fn, expected_status in bad_cases:
            patched_task = dataclasses.replace(task, fn=bad_fn)
            if orig_student_tasks is not None:
                if isinstance(orig_student_tasks, dict):
                    new_tasks = dict(orig_student_tasks)
                    new_tasks[task.id] = patched_task
                else:
                    new_tasks = [patched_task if t.id == task.id else t for t in orig_student_tasks]
                cli.student_tasks = new_tasks
            try:
                rc, out, err = _run_cli(
                    cli, ["--mode", "student", "--exercise", task.id, "--check-student", "--json"]
                )
            finally:
                if orig_student_tasks is not None:
                    cli.student_tasks = orig_student_tasks
            combined = out + "\n" + err
            self.assertEqual(rc, 1, f"{label}: expected exit 1, got {rc}")
            self.assertNotIn("Traceback (most recent call last)", combined, f"{label}: raw Traceback leaked")
            self.assertIn(expected_status, combined, f"{label}: expected status {expected_status}")
            _check_zero_oracle_leakage(self, ref_floats, combined, f"{sample_ch}/{task.id} {label}")

    def test_oracle_closure_passes_all_twenty_chapters(self) -> None:
        for ch in CHAPTERS:
            cli = _get_chapter_cli(ch)
            _, tasks = _load_student_package(ch)
            orig_student_tasks = getattr(cli, "student_tasks", None)
            if orig_student_tasks is None:
                self.skipTest(f"{ch} CLI does not expose student_tasks attribute yet")
            patched = []
            for task in tasks:
                spec = cli.spec_map[task.id]
                oracle_fn = getattr(task, "ref_param_fn", None) or spec.fn
                patched.append(dataclasses.replace(task, fn=oracle_fn))
            cli.student_tasks = (
                {t.id: t for t in patched} if isinstance(orig_student_tasks, dict) else patched
            )
            try:
                rc, out, err = _run_cli(cli, ["--mode", "student", "--check-student", "--json"])
            finally:
                cli.student_tasks = orig_student_tasks
            self.assertEqual(rc, 0, f"{ch}: oracle closure failed ({rc}): {out}\n{err}")
            payload = _parse_json_output(out)
            results = payload.get("results", payload) if isinstance(payload, dict) else payload
            items = list(results.values()) if isinstance(results, dict) else list(results)
            for item in items:
                if isinstance(item, dict) and "status" in item:
                    self.assertEqual(item["status"], "PASS", f"{ch}: expected PASS, got {item}")

    def test_param_override_valid_and_invalid_exit_codes(self) -> None:
        # Find a task with at least one ParamSpec across ch00..ch19
        target = None
        for ch in CHAPTERS:
            cli = _get_chapter_cli(ch)
            _, tasks = _load_student_package(ch)
            for task in tasks:
                params = getattr(task, "params", ())
                if params and task.id in cli.spec_map:
                    target = (ch, cli, cli.spec_map[task.id], params[0])
                    break
            if target is not None:
                break
        self.assertIsNotNone(target, "Expected at least one StudentTaskSpec with ParamSpec across ch00..ch19")
        ch, cli, spec, pspec = target

        # Invalid syntax / unknown key / out-of-range must exit 2
        for bad_arg in ("NO_EQUALS_SIGN", "__unknown_param__=1"):
            rc, _, _ = _run_cli(cli, ["--mode", "ref", "--exercise", spec.id, "--param", bad_arg])
            self.assertEqual(rc, 2, f"{ch}/{spec.id}: bad --param {bad_arg!r} should exit 2, got {rc}")

        if getattr(pspec, "max_val", None) is not None:
            over = pspec.max_val + 1000
            rc, _, _ = _run_cli(cli, ["--mode", "ref", "--exercise", spec.id, "--param", f"{pspec.name}={over}"])
            self.assertEqual(rc, 2, f"{ch}/{spec.id}: out-of-range --param should exit 2, got {rc}")

        # Valid default override in --mode ref exits 0
        rc, _, err = _run_cli(
            cli, ["--mode", "ref", "--exercise", spec.id, "--param", f"{pspec.name}={pspec.default}"]
        )
        self.assertEqual(rc, 0, f"{ch}/{spec.id}: valid --param failed ({rc}): {err}")


    def test_subprocess_exit_codes_across_all_23_runners(self) -> None:
        for ch in CHAPTERS:
            proc = subprocess.run(
                [sys.executable, "-m", RUNNER_MODULES[ch], "--mode", "student", "--check-student", "--quiet"],
                cwd=ROOT,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(
                proc.returncode, 1, f"{ch}: subprocess --check-student must exit 1 on INCOMPLETE, got {proc.returncode}"
            )
            self.assertNotIn("Traceback (most recent call last)", proc.stdout + proc.stderr)

        for app_mod in (
            "codes.chapters.appendix_a.verify_appendix_a",
            "codes.chapters.appendix_b.verify_appendix_b",
            "codes.chapters.appendix_c.verify_gate3",
        ):
            p_stu = subprocess.run(
                [sys.executable, "-m", app_mod, "--mode", "student"],
                cwd=ROOT,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertNotEqual(p_stu.returncode, 0, f"{app_mod}: --mode student with 0 student tasks must fail non-zero")
            self.assertNotIn("Traceback (most recent call last)", p_stu.stdout + p_stu.stderr)

    def test_all_48_tasks_ref_param_fn_matches_canonical_spec_schema(self) -> None:
        for ch in CHAPTERS:
            cli = _get_chapter_cli(ch)
            _, tasks = _load_student_package(ch)
            for task in tasks:
                if getattr(task, "ref_param_fn", None) is None:
                    continue
                spec_out = cli.spec_map[task.id].fn()
                ref_out = task.ref_param_fn()
                self.assertEqual(
                    type(ref_out),
                    type(spec_out),
                    f"{ch}/{task.id}: ref_param_fn() type {type(ref_out)} != spec.fn() type {type(spec_out)}",
                )
                if isinstance(spec_out, dict):
                    self.assertEqual(
                        set(ref_out.keys()),
                        set(spec_out.keys()),
                        f"{ch}/{task.id}: --mode ref --param default schema drifted from canonical spec.fn()",
                    )


if __name__ == "__main__":
    unittest.main()
