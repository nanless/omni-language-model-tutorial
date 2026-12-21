"""Comprehensive unit tests for the shared zero-dependency chapter CLI runner."""
from __future__ import annotations

import ast
import contextlib
from dataclasses import dataclass, replace
from enum import Enum
import io
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest import mock

import numpy as np

from codes.chapters.ch00 import cli_runner
from codes.chapters.ch00.cli_runner import (
    ChapterCLI,
    ExerciseJSONEncoder,
    ExerciseSpec,
    format_trace_step,
    run_chapter_cli,
    to_jsonable,
)


class _SampleMode(Enum):
    FAST = "fast"


@dataclass
class _DataclassResult:
    snr_db: np.float64
    weights: np.ndarray
    passed: np.bool_
    artifact: Path
    tags: set[str]
    mode: _SampleMode


def _build_sample_specs(call_log: list[tuple[str, bool, str | None]]) -> tuple[ExerciseSpec, ...]:
    """Construct a representative 4-tier, 3-epistemic exercise suite for testing."""

    def run_e03_01() -> dict[str, object]:
        # Legacy zero-arg exercise (does NOT accept trace or lang)
        call_log.append(("E03-01", False, None))
        return {
            "sqnr_8bit_db": 49.9257,
            "sqnr_16bit_db": 98.0905,
            "grid": [[0, 1], [2, 3]],
        }

    def run_e03_04(*, trace: bool = False, lang: str = "zh") -> dict[str, object]:
        call_log.append(("E03-04", trace, lang))
        if trace:
            label = "EMA reset active codes" if lang == "en" else "EMA 复活后活跃码字"
            print(format_trace_step(1, "Init active", 4, unit="codes"))
            print(format_trace_step(2, label, np.array([32, 32]), shape=(2,)))
        return {
            "util_before": np.float64(0.125),
            "util_after": np.float64(1.0),
            "total_resets": np.int64(33),
            "active_mask": np.array([True, True, False, True]),
        }

    def run_e03_09(trace: bool = False) -> _DataclassResult:
        call_log.append(("E03-09", trace, None))
        return _DataclassResult(
            snr_db=np.float64(24.5),
            weights=np.array([[0.25, 0.75], [0.5, 0.5]], dtype=np.float32),
            passed=np.bool_(True),
            artifact=Path("codes/chapters/ch03/demo.wav"),
            tags={"fsq", "codec"},
            mode=_SampleMode.FAST,
        )

    def run_e03_18(**kwargs: object) -> dict[str, object]:
        traced = bool(kwargs.get("trace", False))
        call_log.append(("E03-18", traced, None))
        return {
            "e2e_ms": np.float32(97.0),
            "complex_pole": np.complex128(0.5 - 0.25j),
            "scalar_0d": np.array(3.25),
            "nested": {"a": np.int32(1), "b": np.uint8(255)},
        }

    return (
        ExerciseSpec(
            id="E03-01",
            tier=1,
            title_zh="PCM 量化信噪比热身",
            title_en="PCM Quantization SQNR Warmup",
            equations=("Eq. 3-1",),
            epistemic="exact",
            fn=run_e03_01,
            summary_zh=lambda r: f"8-bit={r['sqnr_8bit_db']} dB, 16-bit={r['sqnr_16bit_db']} dB",
            summary_en=lambda r: f"SQNR: 8-bit={r['sqnr_8bit_db']} dB vs 16-bit={r['sqnr_16bit_db']} dB",
            section="§3.1",
            kernel="ch03/core/vq_rvq_fsq.py",
            try_it_zh="将位宽改为 12-bit 观察 SQNR 增量。",
            try_it_en="Change bit depth to 12-bit and observe the SQNR delta.",
        ),
        ExerciseSpec(
            id="E03-04",
            tier=3,
            title_zh="码本坍缩与 EMA 死码复活",
            title_en="Codebook Collapse & EMA Dead-Code Reset",
            equations=("Eq. 3-7", "Eq. 3-8"),
            epistemic="mechanistic_toy",
            fn=run_e03_04,
        ),
        ExerciseSpec(
            id="E03-09",
            tier=2,
            title_zh="FSQ 隐式量化码表推导",
            title_en="FSQ Implicit Quantizer Codebook Derivation",
            equations=("Eq. 3-11",),
            epistemic="exact",
            fn=run_e03_09,
        ),
        ExerciseSpec(
            id="E03-18",
            tier=4,
            title_zh="端到端流式声码器延迟系统设计",
            title_en="End-to-End Streaming Vocoder System Design",
            equations=(),
            epistemic="stylized_model",
            fn=run_e03_18,
            summary_zh="系统延迟近似模型摘要",
            summary_en="System latency stylized summary",
        ),
    )


class TestStdlibOnlyAndSpecValidation(unittest.TestCase):
    def test_cli_runner_uses_stdlib_only(self) -> None:
        source_path = Path(cli_runner.__file__).resolve()
        tree = ast.parse(source_path.read_text(encoding="utf-8"))
        imported_roots: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported_roots.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported_roots.add(node.module.split(".")[0])
        self.assertNotIn("numpy", imported_roots)
        non_stdlib = imported_roots - sys.stdlib_module_names
        self.assertEqual(non_stdlib, set(), f"Non-stdlib imports found: {non_stdlib}")

        # Verify importing cli_runner in a fresh interpreter does not import numpy
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys, codes.chapters.ch00.cli_runner; assert 'numpy' not in sys.modules",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_exercise_spec_validation_and_normalization(self) -> None:
        noop = lambda: {"ok": True}
        # Single string equation is gracefully wrapped into a 1-tuple
        spec = ExerciseSpec(
            id=" E01-01 ",
            tier=1,
            title_zh="标题",
            title_en="Title",
            equations="Eq. 1-1",  # type: ignore[arg-type]
            epistemic="exact",
            fn=noop,
        )
        self.assertEqual(spec.id, "E01-01")
        self.assertEqual(spec.equations, ("Eq. 1-1",))

        with self.assertRaises(ValueError):
            ExerciseSpec("   ", 1, "a", "b", (), "exact", noop)
        with self.assertRaises(ValueError):
            ExerciseSpec("E01-01", 0, "a", "b", (), "exact", noop)
        with self.assertRaises(ValueError):
            ExerciseSpec("E01-01", 5, "a", "b", (), "exact", noop)
        with self.assertRaises(ValueError):
            ExerciseSpec("E01-01", True, "a", "b", (), "exact", noop)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            ExerciseSpec("E01-01", 1, "a", "b", (), "invalid_kind", noop)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            ExerciseSpec("E01-01", 1, "a", "b", (), "exact", "not_callable")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            ExerciseSpec("E01-01", 1, "a", "b", (), "exact", noop, summary_zh=123)  # type: ignore[arg-type]

        # Duplicate exercise IDs (case-insensitive) must raise ValueError
        s1 = ExerciseSpec("E01-01", 1, "a", "a", (), "exact", noop)
        s2 = ExerciseSpec("e01-01", 2, "b", "b", (), "exact", noop)
        with self.assertRaises(ValueError):
            ChapterCLI("ch01", "章一", "Ch1", [s1, s2])


class TestFormatTraceStepAndJsonEncoder(unittest.TestCase):
    def test_format_trace_step_scalars_shapes_and_units(self) -> None:
        s1 = format_trace_step(1, "8-bit SQNR", 49.9257, unit="dB")
        self.assertEqual(s1, "  [Step 01] 8-bit SQNR: 49.9257 dB")

        # 0-D NumPy scalar should unwrap without noisy (shape=())
        s_scalar = format_trace_step(2, "Residual MSE", np.float64(0.0025), unit="nats")
        self.assertEqual(s_scalar, "  [Step 02] Residual MSE: 0.0025 nats")
        self.assertNotIn("shape=", s_scalar)

        # Auto-detected shape for small and large NumPy arrays
        small_arr = np.array([1.0, 2.0, 3.0])
        s_small = format_trace_step(3, "Weights", small_arr)
        self.assertIn("[Step 03] Weights (shape=(3,)): [1.0, 2.0, 3.0]", s_small)

        large_arr = np.arange(24, dtype=np.float64).reshape(4, 6)
        s_large = format_trace_step(4, "Log-Mel", large_arr)
        self.assertIn("(shape=(4, 6))", s_large)
        self.assertIn("size=24", s_large)
        self.assertIn("min=0.0", s_large)
        self.assertIn("max=23.0", s_large)

        # Explicit shape override + empty/bool/complex arrays
        s_explicit = format_trace_step(5, "Mel", "cached", shape=(80, 10), unit="frames")
        self.assertEqual(s_explicit, "  [Step 05] Mel (shape=(80, 10)): cached frames")
        self.assertIn("[]", format_trace_step(6, "Empty", np.array([])))
        s_bool = format_trace_step(7, "Mask", np.array([True] * 10 + [False] * 2))
        self.assertIn("true=10/12", s_bool)
        s_cplx = format_trace_step(8, "FFT", np.array([1 + 2j] * 10))
        self.assertIn("dtype=complex128", s_cplx)

    def test_numpy_and_dataclass_json_serialization(self) -> None:
        raw = {
            "f64": np.float64(3.14159),
            "f32": np.float32(1.5),
            "f16": np.float16(0.5),
            "i64": np.int64(42),
            "i32": np.int32(-7),
            "u8": np.uint8(255),
            "b": np.bool_(True),
            "c128": np.complex128(1.25 - 0.5j),
            "arr0": np.array(9.5),
            "arr1": np.array([1, 2, 3], dtype=np.int64),
            "arr2": np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64),
            "empty": np.array([], dtype=np.float64),
            "dc": _DataclassResult(
                snr_db=np.float64(24.5),
                weights=np.array([0.25, 0.75], dtype=np.float32),
                passed=np.bool_(False),
                artifact=Path("a/b.wav"),
                tags={"b", "a"},
                mode=_SampleMode.FAST,
            ),
            "np_key_map": {np.int64(7): np.float64(2.5)},
        }

        converted = to_jsonable(raw)
        self.assertIs(type(converted["f64"]), float)
        self.assertIs(type(converted["i64"]), int)
        self.assertIs(type(converted["b"]), bool)
        self.assertEqual(converted["c128"], {"real": 1.25, "imag": -0.5})
        self.assertEqual(converted["arr0"], 9.5)
        self.assertEqual(converted["arr2"], [[1.0, 2.0], [3.0, 4.0]])
        self.assertEqual(converted["dc"]["tags"], ["a", "b"])
        self.assertEqual(converted["dc"]["mode"], "fast")
        self.assertEqual(converted["np_key_map"], {7: 2.5})

        encoded = json.dumps(converted, cls=ExerciseJSONEncoder, indent=2)
        decoded = json.loads(encoded)
        self.assertAlmostEqual(decoded["f64"], 3.14159, places=5)
        self.assertEqual(decoded["arr1"], [1, 2, 3])
        self.assertIs(decoded["b"], True)
        self.assertEqual(decoded["dc"]["artifact"], "a/b.wav")

        # Direct ExerciseJSONEncoder usage without pre-calling to_jsonable
        direct_raw = {k: v for k, v in raw.items() if k != "np_key_map"}
        direct_decoded = json.loads(json.dumps(direct_raw, cls=ExerciseJSONEncoder))
        self.assertEqual(direct_decoded["i64"], 42)
        self.assertEqual(direct_decoded["arr2"], [[1.0, 2.0], [3.0, 4.0]])
        self.assertIs(direct_decoded["dc"]["passed"], False)


class TestChapterCLIFlags(unittest.TestCase):
    def setUp(self) -> None:
        self.call_log: list[tuple[str, bool, str | None]] = []
        self.specs = _build_sample_specs(self.call_log)
        self.title_zh = "第 3 章：神经编解码器与声码器"
        self.title_en = "Chapter 3: Neural Codecs & Vocoders"

    def _run(self, argv: list[str] | None) -> tuple[dict, str, str]:
        out = io.StringIO()
        err = io.StringIO()
        res = run_chapter_cli(
            "ch03",
            self.title_zh,
            self.title_en,
            self.specs,
            argv=argv,
            stream=out,
            err_stream=err,
        )
        return res, out.getvalue(), err.getvalue()

    def test_list_zh_and_en_and_filtered_and_json(self) -> None:
        res_zh, out_zh, err_zh = self._run(["--list"])
        self.assertEqual(res_zh, {})
        self.assertEqual(self.call_log, [])  # --list must never execute exercises
        self.assertEqual(err_zh, "")
        for token in (
            "E03-01", "E03-04", "E03-09", "E03-18",
            "[T1 热身]", "[T2 推导]", "[T3 实验]", "[T4 系统]",
            "[精确算法]", "[机理仿真]", "[现象学模型]",
            "Eq. 3-7, Eq. 3-8", "码本坍缩与 EMA 死码复活",
        ):
            self.assertIn(token, out_zh)

        res_en, out_en, _ = self._run(["--list", "--lang", "en"])
        self.assertEqual(res_en, {})
        for token in (
            self.title_en,
            "[T1 Warmup]", "[T2 Derivation]", "[T3 Code Lab]", "[T4 System]",
            "[Exact Algorithm]", "[Mechanistic Toy]", "[Stylized Model]",
            "Codebook Collapse & EMA Dead-Code Reset",
        ):
            self.assertIn(token, out_en)

        # --list combined with --tier
        _, out_t1, _ = self._run(["--list", "--tier", "1"])
        self.assertIn("E03-01", out_t1)
        self.assertNotIn("E03-04", out_t1)

        # --list combined with --json
        _, out_ljson, _ = self._run(["--list", "--json"])
        catalog = json.loads(out_ljson)
        self.assertEqual(catalog["chapter_id"], "ch03")
        self.assertEqual(catalog["count"], 4)
        self.assertEqual([e["id"] for e in catalog["exercises"]], ["E03-01", "E03-04", "E03-09", "E03-18"])

    def test_exercise_single_comma_repeatable_case_insensitive_and_invalid(self) -> None:
        # Single, case-insensitive
        res, out, _ = self._run(["--exercise", "e03-04"])
        self.assertEqual(list(res.keys()), ["E03-04"])
        self.assertEqual([c[0] for c in self.call_log], ["E03-04"])
        self.assertIn("[E03-04]", out)
        self.assertNotIn("[E03-01]", out)

        # Comma-separated + repeatable + duplicate deduplication
        self.call_log.clear()
        res2, _, _ = self._run(["-e", "E03-09,e03-01", "--exercise", "E03-01"])
        self.assertEqual(list(res2.keys()), ["E03-09", "E03-01"])
        self.assertEqual([c[0] for c in self.call_log], ["E03-09", "E03-01"])

        # Invalid exercise ID exits nonzero with friendly error listing valid IDs
        err_buf = io.StringIO()
        out_buf = io.StringIO()
        with self.assertRaises(SystemExit) as ctx:
            run_chapter_cli(
                "ch03",
                self.title_zh,
                self.title_en,
                self.specs,
                argv=["--exercise", "E03-04x", "--lang", "en"],
                stream=out_buf,
                err_stream=err_buf,
            )
        self.assertNotEqual(ctx.exception.code, 0)
        err_text = err_buf.getvalue()
        self.assertIn("E03-04x", err_text)
        self.assertIn("E03-01", err_text)
        self.assertIn("E03-04", err_text)
        self.assertIn("Did you mean", err_text)

        # Empty --exercise value exits nonzero
        err_empty = io.StringIO()
        with self.assertRaises(SystemExit) as ctx2:
            run_chapter_cli(
                "ch03",
                self.title_zh,
                self.title_en,
                self.specs,
                argv=["--exercise", " , "],
                stream=io.StringIO(),
                err_stream=err_empty,
            )
        self.assertNotEqual(ctx2.exception.code, 0)
        self.assertIn("E03-01", err_empty.getvalue())

    def test_tier_filtering_and_invalid_tier(self) -> None:
        res1, out1, _ = self._run(["--tier", "1"])
        self.assertEqual(list(res1.keys()), ["E03-01"])
        self.assertIn("[T1 热身]", out1)

        # Comma-separated & repeatable tiers
        self.call_log.clear()
        res_multi, _, _ = self._run(["--tier", "2,4"])
        self.assertEqual(list(res_multi.keys()), ["E03-09", "E03-18"])

        self.call_log.clear()
        res_rep, _, _ = self._run(["--tier", "1", "--tier", "3"])
        self.assertEqual(list(res_rep.keys()), ["E03-01", "E03-04"])

        # Intersection of --exercise and --tier (non-matching yields empty dict cleanly)
        res_empty, out_empty, _ = self._run(["--exercise", "E03-01", "--tier", "4"])
        self.assertEqual(res_empty, {})
        self.assertIn("没有匹配", out_empty)

        # Invalid tier exits nonzero
        err_buf = io.StringIO()
        with self.assertRaises(SystemExit) as ctx:
            run_chapter_cli(
                "ch03",
                self.title_zh,
                self.title_en,
                self.specs,
                argv=["--tier", "5"],
                stream=io.StringIO(),
                err_stream=err_buf,
            )
        self.assertNotEqual(ctx.exception.code, 0)
        self.assertIn("5", err_buf.getvalue())

    def test_trace_custom_and_automatic_fallback(self) -> None:
        # Custom trace function (E03-04) + legacy zero-arg function (E03-01) + **kwargs (E03-18)
        res, out, _ = self._run(["--exercise", "E03-01,E03-04,E03-18", "--trace"])
        self.assertEqual(list(res.keys()), ["E03-01", "E03-04", "E03-18"])
        # E03-01 doesn't take trace; E03-04 and E03-18 received trace=True
        self.assertEqual(
            self.call_log,
            [("E03-01", False, None), ("E03-04", True, "zh"), ("E03-18", True, None)],
        )
        # Custom trace output from E03-04 appears inside card
        self.assertIn("[Step 01] Init active: 4 codes", out)
        self.assertIn("EMA 复活后活跃码字 (shape=(2,))", out)
        # Auto-synthesized trace steps appear for legacy E03-01 including 2x2 grid shape
        self.assertIn("[Step 01] sqnr_8bit_db: 49.9257", out)
        self.assertIn("[Step 03] grid (shape=(2, 2))", out)

        # English trace passes lang='en' to E03-04
        self.call_log.clear()
        _, out_en, _ = self._run(["--exercise", "E03-04", "--trace", "--lang", "en"])
        self.assertEqual(self.call_log, [("E03-04", True, "en")])
        self.assertIn("Trace:", out_en)
        self.assertIn("EMA reset active codes", out_en)

    def test_json_rejects_nonfinite_numbers_before_writing(self) -> None:
        for value in (np.nan, np.inf, -np.inf, complex(0, np.inf)):
            spec = replace(self.specs[0], fn=lambda: {"score": np.array([value])})
            out = io.StringIO()
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, r"E03-01\.score\[0\]"):
                run_chapter_cli("ch03", self.title_zh, self.title_en, [spec], argv=["--json"], stream=out)
            self.assertEqual(out.getvalue(), "")

    def test_json_deterministic_and_numpy_safe(self) -> None:
        res1, out1, err1 = self._run(["--json"])
        self.assertEqual(err1, "")
        self.assertEqual(list(res1.keys()), ["E03-01", "E03-04", "E03-09", "E03-18"])
        parsed = json.loads(out1)
        self.assertEqual(list(parsed.keys()), ["E03-01", "E03-04", "E03-09", "E03-18"])
        self.assertAlmostEqual(parsed["E03-04"]["util_before"], 0.125)
        self.assertEqual(parsed["E03-04"]["total_resets"], 33)
        self.assertEqual(parsed["E03-04"]["active_mask"], [True, True, False, True])
        self.assertEqual(parsed["E03-09"]["weights"], [[0.25, 0.75], [0.5, 0.5]])
        self.assertIs(parsed["E03-09"]["passed"], True)
        self.assertEqual(parsed["E03-18"]["complex_pole"], {"real": 0.5, "imag": -0.25})
        self.assertEqual(parsed["E03-18"]["scalar_0d"], 3.25)

        # Deterministic output across repeated runs
        _, out2, _ = self._run(["--json"])
        self.assertEqual(out1, out2)

        # --trace --json must NOT leak trace print() lines into stdout JSON
        _, out_tj, _ = self._run(["--exercise", "E03-04", "--trace", "--json"])
        parsed_tj = json.loads(out_tj)
        self.assertEqual(list(parsed_tj.keys()), ["E03-04"])
        self.assertEqual(parsed_tj["E03-04"]["total_resets"], 33)

    def test_lang_en_cards_and_summaries(self) -> None:
        res, out, _ = self._run(["--lang", "en"])
        self.assertEqual(list(res.keys()), ["E03-01", "E03-04", "E03-09", "E03-18"])
        self.assertIn(self.title_en, out)
        self.assertIn("[T1 Warmup] [Exact Algorithm] PCM Quantization SQNR Warmup", out)
        self.assertIn("Equations: Eq. 3-1", out)
        self.assertIn("SQNR: 8-bit=49.9257 dB vs 16-bit=98.0905 dB", out)
        self.assertIn("Try it: Change bit depth to 12-bit", out)
        self.assertIn("System latency stylized summary", out)
        self.assertIn("Completed 4 exercise(s)", out)

    def test_quiet_suppresses_all_stdout_and_returns_results(self) -> None:
        # Quiet with redirect_stdout (testing dynamic sys.stdout binding)
        captured = io.StringIO()
        with contextlib.redirect_stdout(captured):
            res = run_chapter_cli(
                "ch03",
                self.title_zh,
                self.title_en,
                self.specs,
                argv=["--trace", "--quiet"],
            )
        self.assertEqual(captured.getvalue(), "")
        self.assertEqual(list(res.keys()), ["E03-01", "E03-04", "E03-09", "E03-18"])
        self.assertIsInstance(res["E03-09"], _DataclassResult)

        # Quiet with --json and --list
        res_q_json, out_q_json, _ = self._run(["--json", "--quiet"])
        self.assertEqual(out_q_json, "")
        self.assertEqual(len(res_q_json), 4)

        res_q_list, out_q_list, _ = self._run(["--list", "--quiet"])
        self.assertEqual(out_q_list, "")
        self.assertEqual(res_q_list, {})

    def test_default_no_arg_run_and_backward_compatible_run_all(self) -> None:
        # Default run with argv=None reads sys.argv[1:] (simulated no-arg module invocation)
        captured = io.StringIO()
        with mock.patch.object(sys, "argv", ["chapter03_experiments.py"]):
            with contextlib.redirect_stdout(captured):
                res = run_chapter_cli("ch03", self.title_zh, self.title_en, self.specs)
        out = captured.getvalue()
        self.assertEqual(list(res.keys()), ["E03-01", "E03-04", "E03-09", "E03-18"])
        self.assertAlmostEqual(res["E03-01"]["sqnr_8bit_db"], 49.9257)
        self.assertIsInstance(res["E03-09"], _DataclassResult)
        for badge in ("[T1 热身]", "[T2 推导]", "[T3 实验]", "[T4 系统]", "[精确算法]", "[机理仿真]", "[现象学模型]"):
            self.assertIn(badge, out)
        self.assertIn("已完成 4 项练习", out)

        # ChapterCLI.run_all() executes silently for backward-compatible run_all_experiments()
        cli = ChapterCLI("ch03", self.title_zh, self.title_en, self.specs)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            all_res = cli.run_all()
        self.assertEqual(buf.getvalue(), "")
        self.assertEqual(list(all_res.keys()), ["E03-01", "E03-04", "E03-09", "E03-18"])
        self.assertEqual(cli.main(["--quiet"]), 0)

    def test_subprocess_end_to_end_exit_codes(self) -> None:
        driver = (
            "import sys, numpy as np\n"
            "from codes.chapters.ch00.cli_runner import ExerciseSpec, run_chapter_cli\n"
            "specs = [ExerciseSpec('E99-01', 1, '测试', 'Test', ('Eq. 1',), 'exact', "
            "lambda: {'v': np.float64(1.25), 'a': np.array([1, 2])})]\n"
            "run_chapter_cli('ch99', '测试章', 'Test Ch', specs)\n"
        )
        ok_proc = subprocess.run(
            [sys.executable, "-c", driver, "--exercise", "e99-01", "--json"],
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        self.assertEqual(ok_proc.returncode, 0, msg=ok_proc.stderr)
        data = json.loads(ok_proc.stdout)
        self.assertEqual(data, {"E99-01": {"v": 1.25, "a": [1, 2]}})

        bad_proc = subprocess.run(
            [sys.executable, "-c", driver, "--exercise", "NOPE"],
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        self.assertNotEqual(bad_proc.returncode, 0)
        self.assertIn("NOPE", bad_proc.stderr)
        self.assertIn("E99-01", bad_proc.stderr)


class TestStudentCheckAndRuntimeErrorDetails(unittest.TestCase):
    """Regression tests for --check-student auto-mode and runtime error file:line reporting."""

    def setUp(self) -> None:
        self.call_log: list[tuple[str, bool, str | None]] = []
        self.specs = _build_sample_specs(self.call_log)
        self.title_zh = "第 3 章：神经编解码器与声码器"
        self.title_en = "Chapter 3: Neural Codecs & Vocoders"

    def test_check_student_auto_enables_student_mode_and_rejects_explicit_ref(self) -> None:
        task = cli_runner.StudentTaskSpec(
            id="E03-01",
            stub_file="codes/chapters/ch03/student/stubs.py",
            todo_fn_name="todo_e03_01",
            fn=self.specs[0].fn,
            hint_zh="提示",
            hint_en="Hint",
        )
        out = io.StringIO()
        err = io.StringIO()
        cli = ChapterCLI(
            "ch03",
            self.title_zh,
            self.title_en,
            self.specs,
            stream=out,
            err_stream=err,
            student_tasks={"E03-01": task},
        )
        rc = cli.main(["--check-student", "--json"])
        self.assertEqual(rc, 0)
        payload = json.loads(out.getvalue())
        self.assertEqual(payload["E03-01"]["status"], "PASS")

        err_ref = io.StringIO()
        cli_ref = ChapterCLI(
            "ch03",
            self.title_zh,
            self.title_en,
            self.specs,
            stream=io.StringIO(),
            err_stream=err_ref,
            student_tasks={"E03-01": task},
        )
        with self.assertRaises(SystemExit) as ctx:
            cli_ref.main(["--mode", "ref", "--check-student", "--lang", "en"])
        self.assertEqual(ctx.exception.code, 2)
        self.assertIn("Cannot combine --mode ref with --check-student", err_ref.getvalue())

    def test_runtime_error_reports_stub_file_line_source_and_untruncated_message(self) -> None:
        import tempfile

        long_detail = "dimension mismatch detail " + ("X" * 190)
        with tempfile.TemporaryDirectory() as tmpd:
            stub_dir = Path(tmpd) / "codes" / "chapters" / "ch03" / "student"
            stub_dir.mkdir(parents=True)
            fake_stub = stub_dir / "stubs.py"
            fake_stub.write_text(
                "def _inner_helper(msg):\n"
                "    raise ValueError(msg)\n\n"
                "def broken_stub(msg):\n"
                "    return _inner_helper(msg)\n",
                encoding="utf-8",
            )
            ns: dict[str, object] = {}
            code_obj = compile(fake_stub.read_text(encoding="utf-8"), str(fake_stub), "exec")
            exec(code_obj, ns)  # noqa: S102
            broken_fn = ns["broken_stub"]
            assert callable(broken_fn)

            task = cli_runner.StudentTaskSpec(
                id="E03-01",
                stub_file="codes/chapters/ch03/student/stubs.py",
                todo_fn_name="broken_stub",
                fn=lambda: broken_fn(long_detail),
                hint_zh="检查维度",
                hint_en="Check tensor dimensions",
            )

            out_json = io.StringIO()
            cli_json = ChapterCLI(
                "ch03",
                self.title_zh,
                self.title_en,
                self.specs,
                stream=out_json,
                err_stream=io.StringIO(),
                student_tasks={"E03-01": task},
            )
            rc = cli_json.main(["--check-student", "--exercise", "E03-01", "--json"])
            self.assertEqual(rc, 1)
            raw_json = out_json.getvalue()
            self.assertNotIn("Traceback (most recent call last)", raw_json)
            rec = json.loads(raw_json)["E03-01"]
            self.assertEqual(rec["status"], "RUNTIME_ERROR")
            self.assertIn(long_detail, rec["error"])
            self.assertGreater(len(rec["error"]), 200)
            self.assertEqual(rec["error_file"], "codes/chapters/ch03/student/stubs.py")
            self.assertEqual(rec["error_line"], 2)
            self.assertEqual(rec["error_location"], "codes/chapters/ch03/student/stubs.py:2")
            self.assertEqual(rec["error_source"], "raise ValueError(msg)")

            out_card = io.StringIO()
            cli_card = ChapterCLI(
                "ch03",
                self.title_zh,
                self.title_en,
                self.specs,
                stream=out_card,
                err_stream=io.StringIO(),
                student_tasks={"E03-01": task},
            )
            rc_card = cli_card.main(["--check-student", "--exercise", "E03-01", "--lang", "en"])
            self.assertEqual(rc_card, 1)
            card_text = out_card.getvalue()
            self.assertNotIn("Traceback (most recent call last)", card_text)
            self.assertIn("Location: codes/chapters/ch03/student/stubs.py:2 (line 2)", card_text)
            self.assertIn("Source: raise ValueError(msg)", card_text)
            self.assertIn(long_detail, card_text)


if __name__ == "__main__":
    unittest.main()
