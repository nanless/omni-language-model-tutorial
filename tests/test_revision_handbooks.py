"""Offline contract tests for the executable examples in both handbook editions."""
import ast
import dataclasses
import logging
import os
import shutil
import asyncio
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import re
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GUIDES = [ROOT / "codes/chapters/ch00" / d for d in ("research", "research_en")]


def host_bash():
    # Use Git Bash on Windows. System32/bash.exe can be a WSL launcher.
    if os.name != "nt":
        return shutil.which("bash")
    path = Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "Git/bin/bash.exe"
    return str(path) if path.is_file() else None


def snippet(folder, chapter, marker, language="python"):
    path = next(folder.glob(f"{chapter:02}_*.md"))
    matches = re.findall(r"(?ms)^\x60{3}" + language + r"\n(.*?)^\x60{3}", path.read_text(encoding="utf8"))
    return next(block for block in matches if marker in block)


def run_example(folder, marker):
    code = snippet(folder, 7, marker)
    ns = {"__name__": "__main__"}
    with redirect_stdout(StringIO()) as out:
        exec(compile(code, marker, "exec"), ns)
    return ns, json.loads(out.getvalue())


class TestCapstone(unittest.TestCase):
    """v2.0 HB-07 capstone contracts: real runnable workshops/01..04/ source packages & smoke suites."""

    WORKSHOP_SMOKE_TESTS = (
        "workshops/01_voice_agent_duplex/tests/test_ws01_smoke.py",
        "workshops/02_codec_eval_and_redlines/tests/test_ws02_smoke.py",
        "workshops/03_omni_sft_data_and_lora/tests/test_ws03_smoke.py",
        "workshops/04_streaming_edge_and_safety/tests/test_ws04_smoke.py",
    )

    def _run_smoke_suite(self, test_rel: str) -> None:
        import subprocess
        import sys

        test_path = ROOT / test_rel
        self.assertTrue(test_path.is_file(), f"Missing workshop smoke test: {test_rel}")
        proc = subprocess.run(
            [sys.executable, "-m", "unittest", str(test_path)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"{test_rel} failed:\n{proc.stdout}\n{proc.stderr}")

    def test_hb07_links_all_four_real_workshop_packages(self):
        required_files = [
            "workshops/01_voice_agent_duplex/src/duplex_pipeline.py",
            "workshops/01_voice_agent_duplex/src/rollback.py",
            "workshops/01_voice_agent_duplex/src/stereo_forensics.py",
            "workshops/01_voice_agent_duplex/src/run_agent.py",
            "workshops/02_codec_eval_and_redlines/src/run_eval_suite.py",
            "workshops/03_omni_sft_data_and_lora/src/run_sft_workflow.py",
            "workshops/04_streaming_edge_and_safety/src/run_edge_gate.py",
            *self.WORKSHOP_SMOKE_TESTS,
        ]
        for rel in required_files:
            p = ROOT / rel
            self.assertTrue(p.is_file(), f"Missing workshop source file {rel}")
            ast.parse(p.read_text(encoding="utf-8"), filename=rel)
        for guide in GUIDES:
            hb07 = next(guide.glob("07_*.md")).read_text(encoding="utf-8")
            for ws_dir in (
                "workshops/01_voice_agent_duplex/",
                "workshops/02_codec_eval_and_redlines/",
                "workshops/03_omni_sft_data_and_lora/",
                "workshops/04_streaming_edge_and_safety/",
            ):
                self.assertIn(ws_dir, hb07, f"{guide.name}/HB-07 missing {ws_dir}")

    def test_workshop1_duplex_and_rollback_smoke(self):
        self._run_smoke_suite(self.WORKSHOP_SMOKE_TESTS[0])

    def test_workshop2_codec_eval_and_redlines_smoke(self):
        self._run_smoke_suite(self.WORKSHOP_SMOKE_TESTS[1])

    def test_workshop3_omni_sft_data_and_lora_smoke(self):
        self._run_smoke_suite(self.WORKSHOP_SMOKE_TESTS[2])

    def test_workshop4_streaming_edge_and_safety_smoke(self):
        self._run_smoke_suite(self.WORKSHOP_SMOKE_TESTS[3])


class TestOtherHandbooks(unittest.TestCase):
    def test_wave_input_resolves_before_optional_dependencies(self):
        import subprocess
        import sys
        import tempfile
        # Run without site packages. Test the adapter's requested rates and axes,
        # leaving filter quality to the actual optional audio backend.
        code = '''
import sys, types, wave
sys.path.insert(0, sys.argv[1])
from codes.chapters.ch00.handbook_inputs import resolve_audio, load_mono_audio
assert "torch" not in sys.modules and "transformers" not in sys.modules
try:
    load_mono_audio("missing-HB-01.wav", 24000)
except FileNotFoundError:
    pass
else:
    raise AssertionError("expected a path error")
class Wave:
    def __init__(self, n): self.shape = (1, n)
    def to(self, dtype): return self
    def clamp(self, lo, hi): return self
    def unsqueeze(self, dim): return (1, *self.shape)
def read(path):
    with wave.open(path, "rb") as w:
        return Wave(w.getnframes()), w.getframerate()
def convert(w, orig_freq, new_freq):
    return Wave(w.shape[1] * new_freq // orig_freq)
sys.modules["torch"] = types.SimpleNamespace(float32=object())
sys.modules["torchaudio"] = types.SimpleNamespace(load=read, functional=types.SimpleNamespace(resample=convert))
for rate, n in [(16000, 32000), (24000, 48000)]:
    assert load_mono_audio(resolve_audio(), rate) == (1, 1, n)
'''
        with tempfile.TemporaryDirectory() as tmp:
            for cwd in (ROOT, tmp):
                subprocess.run([sys.executable, "-IBS", "-c", code, str(ROOT)], cwd=cwd, check=True)
        for guide in GUIDES:
            text = next(guide.glob("01_*.md")).read_text(encoding="utf8").split("## 4. ")[-1]
            recipes = re.findall(r"(?ms)^\x60{3}python\n(.*?)^\x60{3}", text)
            self.assertEqual(len(recipes), 7)
            for recipe in recipes:
                ast.parse(recipe)
                self.assertTrue(recipe.startswith("from codes.chapters.ch00.handbook_inputs import"))
                self.assertEqual(recipe.splitlines()[1], "audio_path = resolve_audio()")

    def test_lengths_and_sentinels(self):
        from codes.chapters.ch00.handbook_inputs import pad_s3_mels
        from codes.chapters.ch02.core.receptive_field import mel_rf_to_waveform_samples
        self.assertEqual(mel_rf_to_waveform_samples(1), 400)
        self.assertEqual(mel_rf_to_waveform_samples(3), 720)
        with self.assertRaises(ValueError):
            mel_rf_to_waveform_samples(0)
        x = np.arange(250*128).reshape(250, 128)
        single, _ = pad_s3_mels([x])
        self.assertEqual(single.shape, (1, 128, 250))
        self.assertEqual(single[0, 7, 41], 41*128+7)
        self.assertNotEqual(single[0, 7, 41], x.reshape(128, 250)[7, 41])
        batch, lengths = pad_s3_mels([x, x[:173]+10])
        self.assertEqual(lengths.tolist(), [250, 173])
        self.assertEqual(batch[1, 127, 172], 173*128-1+10)
        self.assertFalse(batch[1, :, 173:].any())

    def test_caption_cursor_and_coverage(self):
        for guide in GUIDES:
            ns = {}
            exec(snippet(guide, 2, "class StreamingCaptionStabilizer"), ns)
            for sequence, expected in [(["我我来了"]*4, "我来了"), (["谢谢"]*4, "谢谢"),
                                       (["北京"]*4+["上海市"]*4, "北京")]:
                model = ns["StreamingCaptionStabilizer"]()
                for text in sequence:
                    result = model.step(None, SimpleNamespace(is_speech=lambda x: True),
                                        SimpleNamespace(decode_chunk=lambda x: text))
                self.assertEqual(result, (expected, ""))
            hb06 = next(guide.glob("06_*.md")).read_text(encoding="utf8")
            self.assertIn("reports/snapshots/2026-12.json", hb06)
            self.assertIn("ecosystem.html", hb06)

    def test_shell_argv_without_training(self):
        import subprocess
        if not host_bash():
            self.skipTest("Bash unavailable")
        init = r'''
set -e
PATH=/nonexistent
expr() { echo 4 ; }
swift() { echo "swift $*" ; }
python3() { echo "python3 $*" ; }
megatron() { echo "megatron $*" ; }
'''
        for guide in GUIDES:
            for identifier, tokens in [
                ("output/qwen25_omni_thinker_1gpu_lora",
                 ("--model", "validation#10000", "data-zh#5000", "--freeze_vit", "--freeze_aligner")),
                ("output/qwen25_omni_4mod", ("--dataset", "--gradient_accumulation_steps 4", "--deepspeed zero2")),
                ("megatron_output/Qwen3-Omni", ("--dataset", "--expert_model_parallel_size 2", "--recompute_method")),
                ("output/qwen25_omni_grpo", ("--reward_funcs", "--external_plugins", "--num_generations 8")),
                ("trainer.default_local_dir=", ("data.train_files", "data.val_files", "algorithm.adv_estimator")),
            ]:
                code = snippet(guide, 3, identifier, "bash")
                p = subprocess.run([host_bash(), "-c", init + code], env={**os.environ, "HOME": "/tmp", "BASH_ENV": ""},
                                   check=True, text=True, capture_output=True)
                lines = [s for s in p.stdout.splitlines() if identifier in s]
                self.assertEqual(len(lines), 1)
                for token in tokens:
                    self.assertIn(token, lines[0])
            broken = code.replace("\n  data.train_files", "\n  # split\n  data.train_files")
            self.assertNotEqual(broken, code)
            subprocess.run([host_bash(), "-n"], input=broken, check=True, text=True)
            self.assertNotEqual(subprocess.run([host_bash(), "-c", init + broken],
                                                capture_output=True).returncode, 0)

    def test_lab_grid_and_chapter_totals(self):
        import shlex
        import sys
        import subprocess
        for guide in GUIDES:
            text = next(guide.glob("05_*.md")).read_text(encoding="utf8")
            text = text.split("### 2.1 ")[1]
            ranges = re.findall(r"\x60E(\d\d)-01\x60[～–]\x60E\1-(\d\d)\x60", text)
            from scripts.manifest_utils import authored_exercise_docs, load_manifest
            ex_books = [d for d in authored_exercise_docs(load_manifest()) if not d.get("is_capstone")]
            expected_pairs = [
                (int(re.match(r"^ex(\d+)_", d["file"]).group(1)), int(d["exercise_count"]))
                for d in ex_books
            ]
            self.assertEqual([(int(x), int(y)) for x, y in ranges], expected_pairs)
            self.assertEqual(len(ranges), 38)
            self.assertEqual(sum(int(y) for _, y in ranges), 420)
            if host_bash() and shutil.which("node"):
                code = snippet(guide, 5, "steps_375_8", "bash")
                code = code.replace(".venv/bin/python -c", shlex.quote(Path(sys.executable).as_posix()) + " -B -c")
                proc = subprocess.run([host_bash(), "-c", code], cwd=ROOT, text=True, capture_output=True)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertIn("(382, 8)", proc.stdout)
                bad = code.replace("delayGrid(2, 3)", "delayGrid(2, 3).map(x => [x[0],x[2],x[1]])")
                self.assertNotEqual(subprocess.run([host_bash(), "-c", bad], cwd=ROOT,
                                                   capture_output=True).returncode, 0)

    def test_hb04_fencing_and_duplex_controller(self):
        dummy_pytest = SimpleNamespace(mark=SimpleNamespace(asyncio=lambda fn: fn))
        for guide in GUIDES:
            ns_ledger = {}
            exec(snippet(guide, 4, "class TaskLedgerAnatomy"), ns_ledger)
            ledger = ns_ledger["TaskLedgerAnatomy"]()
            gen1 = ledger.task_start("t1")
            self.assertEqual(gen1, 1)
            self.assertEqual(ledger.try_deliver_worker_event("t1", gen1, "ok"), "ok")
            gen2 = ledger.task_send_main_redirect("t1")
            self.assertEqual(gen2, 2)
            self.assertIsNone(ledger.try_deliver_worker_event("t1", gen1, "stale"))
            self.assertEqual(ledger.try_deliver_worker_event("t1", gen2, "fresh"), "fresh")

            tree = ast.parse(snippet(guide, 4, "class DuplexTurnController"))
            body = [n for n in tree.body if not isinstance(n, (ast.Import, ast.ImportFrom))]
            ns_ctrl = {"pytest": dummy_pytest}
            exec(compile(ast.Module(body, []), "<hb04-duplex>", "exec"), ns_ctrl)
            asyncio.run(ns_ctrl["test_barge_in_backchannel_and_generation_fence"]())
            ctrl = ns_ctrl["DuplexTurnController"]()
            ctrl.on_user_audio_event("backchannel", dur_ms=300, played_ms=500)
            self.assertTrue(ctrl.speaking)
            self.assertEqual(ctrl.generation, 1)
            ctrl.on_user_audio_event("barge_in", dur_ms=350, played_ms=600)
            self.assertTrue(ctrl.speaking)
            ctrl.on_user_audio_event("barge_in", dur_ms=400, played_ms=650)
            self.assertFalse(ctrl.speaking)
            self.assertEqual(ctrl.truncated_ms, 650)
            self.assertEqual(ctrl.generation, 2)

    def test_qwen_rows_to_bqt(self):
        from codes.chapters.ch00.handbook_inputs import qwen_rows_to_bqt

        class MockTensor:
            def __init__(self, arr):
                self._arr = np.asarray(arr, dtype=np.int64)
                self.ndim = self._arr.ndim
                self.shape = self._arr.shape

            def min(self):
                return int(self._arr.min())

            def max(self):
                return int(self._arr.max())

            def transpose(self, d0, d1):
                axes = list(range(self.ndim))
                axes[d0], axes[d1] = axes[d1], axes[d0]
                return MockTensor(np.transpose(self._arr, axes))

            def unsqueeze(self, dim):
                return MockTensor(np.expand_dims(self._arr, axis=dim))

            def contiguous(self):
                return MockTensor(np.ascontiguousarray(self._arr))

        row_a = np.arange(5 * 16, dtype=np.int64).reshape(5, 16)
        row_b = np.full((3, 16), 2047, dtype=np.int64)
        row_b[0, 0] = 0
        out = qwen_rows_to_bqt([MockTensor(row_a), MockTensor(row_b)])
        self.assertEqual([t.shape for t in out], [(1, 16, 5), (1, 16, 3)])
        self.assertEqual(out[0]._arr[0, 7, 4], int(row_a[4, 7]))
        self.assertEqual(out[1]._arr[0, 0, 0], 0)
        self.assertEqual(out[1]._arr[0, 15, 2], 2047)

        for bad in (
            None,
            [],
            [MockTensor(np.zeros((16,), dtype=np.int64))],
            [MockTensor(np.zeros((5, 8), dtype=np.int64))],
            [MockTensor(np.zeros((0, 16), dtype=np.int64))],
            [MockTensor(np.full((2, 16), -1, dtype=np.int64))],
            [MockTensor(np.full((2, 16), 2048, dtype=np.int64))],
        ):
            with self.assertRaises(ValueError):
                qwen_rows_to_bqt(bad)
