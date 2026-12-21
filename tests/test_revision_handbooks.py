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
    def test_handoffs(self):
        for guide in GUIDES:
            ns, report = run_example(guide, "def audit_stereo_call")
            self.assertTrue(report["passed"])
            self.assertEqual(report["v2v_ms"], {"p50": 250, "p95": 259, "p99": 259.8})
            self.assertEqual(report["barge_stop_p95_ms"], 160)
            self.assertEqual(report["backchannel_fir"], 0)
            self.assertEqual(report["validation"]["human_conversation"], "unverified")
            gate = ns["handoff_gate"]
            for starts, paired, late, p95 in (
                ([1200, 6500], 2, 0, 2385),
                ([1200, 6520], 2, 1, 2404),
                ([1200], 1, 0, 200),
            ):
                result = gate([1000, 4000], starts)
                self.assertEqual((result["expected"], result["paired"], result["late"],
                                  result["missing"]), (2, paired, late, 2 - paired))
                self.assertEqual(result["v2v_ms"]["p95"], p95)
                self.assertFalse(result["passed"])
            self.assertEqual(gate([500, 700], [800])["paired"], 1)
            self.assertFalse(gate([], [])["passed"])
            ends = np.arange(100) * 3000
            for gaps, failures in (([360]*100, ["p50"]), ([320]*100, []),
                                   ([200]*98 + [800]*2, ["p99"]),
                                   ([200]*90 + [420]*10, ["p95"])):
                got = gate(ends, ends + gaps)
                self.assertEqual(got["failed_percentiles"], failures)
                self.assertEqual(got["passed"], not failures)

    def test_event_coverage_and_erle(self):
        usage = [{"prompt_tokens": 100, "cached_tokens": 90, "output_tokens": 1}]
        for guide in GUIDES:
            ns, _ = run_example(guide, "def audit_stereo_call")
            # Frame-aligned independent fixture, 16 samples per millisecond.
            x = np.zeros((16 * 5000, 2))
            x[3200:16000, 0] = .25
            x[19200:48000, 1] = .25
            x[19200:48000, 0] = .008
            x[52800:64000, 1] = .25

            def audit(before=.08, windows=((1200, 1500),)):
                return ns["audit_samples"](x, 16000, usage, 1, windows,
                                           pre_aec_echo=None if before is None
                                           else np.full(len(x), before))

            self.assertIsNone(audit()["backchannel_fir"])
            self.assertIsNone(audit()["barge_stop_p95_ms"])
            self.assertFalse(audit()["passed"])
            x[32000:35200, 0] = .25
            self.assertFalse(audit()["passed"])
            x[32000:35200, 0] = .008
            x[45440:55040, 0] = .25  # 600 ms true interruption
            x[52800:64000, 1] = 0
            x[58240:64000, 1] = .25
            self.assertEqual(audit()["barge_stop_p95_ms"], 160)
            self.assertFalse(audit()["passed"])
            x[32000:35200, 0] = .25
            self.assertEqual(audit()["backchannel_count"], 1)
            self.assertEqual(audit()["barge_count"], 1)
            self.assertEqual(audit()["backchannel_fir"], 0.0)
            self.assertEqual(audit()["erle_db"], 20.0)
            self.assertTrue(audit()["passed"])
            self.assertEqual(audit(.008)["erle_db"], 0.0)
            self.assertFalse(audit(.008)["passed"])
            for report in (audit(None), audit(windows=[]), audit(windows=[(0, 100)])):
                self.assertIsNone(report["erle_db"])
                self.assertFalse(report["passed"])

    def test_retention_and_ser(self):
        for guide in GUIDES:
            _, stage = run_example(guide, "def sft_passed")
            ns, _ = run_example(guide, "def four_red_lines_audit")
            m = dict(ns["passing_candidate"], retention=stage["retention"])
            audit = ns["four_red_lines_audit"]
            self.assertTrue(audit(m)["approved"])
            for rec in (None, {}, dict(m["retention"], suite="other"),
                        dict(m["retention"], candidate="other"), dict(m["retention"], sft_mer=.1)):
                self.assertIsNone(audit(dict(m, retention=rec))["retention"])
                self.assertFalse(audit(dict(m, retention=rec))["approved"])
            for bm, sm, st, expected in ((.10, .07, .78, False), (.10, .07, .80, True),
                                         (.12, .09, .80, False), (.075, .07, .80, False),
                                         (.09, .08, .795, True)):
                rec = dict(m["retention"], base_mer=bm, sft_mer=sm, base_txt=.81, sft_txt=st)
                result = audit(dict(m, retention=rec, mer_pct=sm*100))
                self.assertEqual(result["approved"], expected)
            for value, passed in ((7.3, True), (7.2999999, False)):
                candidate = dict(m, fp16_si_sdr_db=8.8, quant_si_sdr_db=value)
                self.assertEqual(audit(candidate)["approved"], passed)
            for value, local, joint in ((.765, True, True), (.762, True, False),
                                         (.760, True, False), (.759, False, False)):
                report = audit(dict(m, fp16_ser=.78, quant_ser=value))
                self.assertEqual(report["approved"], local)
                self.assertEqual(report["workshop_plus_appendix_ser"], joint)

    def test_quality_and_approximate_retrieval(self):
        for guide in GUIDES:
            ns, result = run_example(guide, "def curate_manifest")
            self.assertEqual(result["recall_probe"], {"actual": 2, "missed": [1]})
            self.assertEqual(result["curation_stats"],
                             dict(kept=2, quality=1, license=1, eval_leak=1, dup=1))
            # Feed the published chapter example directly into the handbook.
            directory = "chapters_en" if guide.name == "research_en" else "chapters"
            chapter = next((ROOT / directory).glob("09_*.md")).read_text(encoding="utf8")
            block = next(b for b in re.findall(r"(?ms)^`{3}json\n(.*?)^`{3}", chapter)
                         if '"license_layers"' in b)
            valid = json.loads(block)["license_layers"]
            self.assertEqual(set(valid), {"code", "teacher_weights", "raw_audio_split", "consent_proof"})
            invalid = [None, "UNKNOWN", {}, dict(valid, embedded_deps="MIT"),
                       dict(valid, upstream_data="CC-BY-NC-4.0"), dict(valid, consent_proof="unverified")]
            for field in valid:
                invalid.append({k: v for k, v in valid.items() if k != field})
                for tag in (None, False, [], "", " ", "UNKNOWN", "NC", "ND", "CC-BY-NC-4.0",
                            "CC-BY-ND-4.0", "GPL-3.0", "AGPL-3.0", "LDC-Academic"):
                    invalid.append(dict(valid, **{field: tag}))
            with TemporaryDirectory() as work:
                out = Path(work) / "kept.jsonl"
                clip = ns["demo_records"][0].copy()
                del clip["license_layers"]
                rows = [clip] + [dict(clip, license_layers=entry) for entry in invalid]
                rows.append(dict(clip, license_layers=valid))
                stats = ns["curate_manifest"](rows, {}, out)
                self.assertEqual(stats["license"], len(invalid) + 1)
                self.assertEqual(stats["kept"], 1)
                self.assertEqual(json.loads(out.read_text(encoding="utf8"))["meta"]["license_layers"], valid)
            for count, ok in ((99, True), (100, False), (101, False), (-1, False), (None, False)):
                self.assertEqual(ns["clip_ok"](dict(clipped_count=count, sample_count=100000)), ok)
            self.assertFalse(ns["clip_ok"]({}))
            self.assertFalse(ns["clip_ok"](dict(clipped_count=0, sample_count=0)))
            ref = [12, 45, 7, 99, 3, 18, 42, 7, 55, 11]
            a = ns["grams"](ref)
            index = ns["build_index"]([ref])
            for last, count in [(88, 3), (101, 0)]:
                tokens = ref[:-1] + [last]
                b = ns["grams"](tokens)
                self.assertEqual((len(a & b), len(a | b)), (6, 8))
                keys = ns["lsh_keys"](ns["minhash_sig"](tokens))
                self.assertEqual(len(set(keys) & index.keys()), count)
            self.assertFalse(ns["confirmed"](list(index), ns["grams"]([1, 2, 3, 4]), index))

    def test_gate_inputs_are_evidence(self):
        for guide in GUIDES:
            ns, _ = run_example(guide, "def audit_stereo_call")
            for invalid in (np.nan, np.inf, -1, False, "200"):
                report = ns["handoff_gate"]([1000, 4000], [1200, invalid])
                self.assertFalse(report["passed"])
                self.assertEqual(report["error"], "invalid_timestamp")
            stereo, pre, windows = ns["demo_samples"]()
            for logs in ([], [{"cached_tokens": 90}],
                         [dict(prompt_tokens=100, cached_tokens=101, output_tokens=0)],
                         [dict(prompt_tokens=100, cached_tokens=90, output_tokens=-1)]):
                result = ns["audit_samples"](stereo, 16000, logs, 1, windows, pre_aec_echo=pre)
                self.assertIsNone(result["cache_hit_ratio"])
                self.assertFalse(result["passed"])

            stage, _ = run_example(guide, "def sft_passed")
            release, _ = run_example(guide, "def four_red_lines_audit")
            approved = release["four_red_lines_audit"]
            case = release["passing_candidate"]
            for pairs in ([], [("", "words")], [("!", "")]):
                missing = stage["corpus_mer"](pairs)
                self.assertIsNone(missing)
                self.assertFalse(stage["sft_passed"](.10, missing, .81, .80))
                rec = dict(case["retention"], base_mer=.10, sft_mer=missing)
                self.assertFalse(approved(dict(case, retention=rec, mer_pct=0))["approved"])
            for key, value in (("same_panel_blind", "false"), ("pinned_normalizer", 1),
                               ("watermark_survived", "false"), ("sbom_violations", None),
                               ("judge_flip", -1), ("compute_ms", -1), ("hop_ms", float("inf")),
                               ("ttfa_p95_ms", float("nan")), ("hop_ms", 0), ("fricative_keep", 1.1)):
                verdict = approved({**case, key: value})
                self.assertIn(key, verdict["invalid_fields"])
                self.assertFalse(verdict["approved"])

    def test_delayed_interruption_through_processor(self):
        class Base:
            async def process_frame(self, frame, direction):
                pass

            async def push_frame(self, frame, direction):
                forwarded.append(frame)

        class Speak(SimpleNamespace):
            pass

        class Interrupt(SimpleNamespace):
            pass

        for guide in GUIDES:
            forwarded = []
            ns = dict(__name__=__name__, FrameProcessor=Base, StartInterruptionFrame=Interrupt,
                      TTSSpeakFrame=Speak, logging=logging, dataclass=dataclasses.dataclass)
            exec(snippet(guide, 7, "class PhantomRollbackController"), ns)
            tree = ast.parse(snippet(guide, 7, "class BargeInFenceProcessor"))
            classes = [node for node in tree.body if isinstance(node, ast.ClassDef)]
            exec("from __future__ import annotations\n" + ast.unparse(ast.Module(classes, [])), ns)

            async def check():
                rollback = ns["PhantomRollbackController"]()
                bridge = ns["NonBlockingMCPBridge"]("fixture", ns["GenerationFence"](), rollback)
                ctx = SimpleNamespace(messages=[])
                proc = ns["BargeInFenceProcessor"](bridge, rollback, ctx)
                with self.assertLogs(level="WARNING"):
                    await proc.process_frame(Interrupt(played_ms=0), None)
                self.assertEqual(bridge.fence.gen, 1)
                self.assertEqual(rollback.pending_truncations, [])
                for key in ("A", "B"):
                    msg = dict(role="assistant", content=key*10)
                    frame = Speak(text=msg["content"])
                    proc.bind_playback(msg, frame, key)
                    ctx.messages.append(msg)
                    await proc.process_frame(frame, None)
                with self.assertLogs(level="WARNING"):
                    await proc.process_frame(Speak(text="filler"), None)
                    for key in ("X", None):
                        await proc.process_frame(Interrupt(item_id=key, played_ms=325), None)
                self.assertEqual(rollback.pending_truncations, [])
                for _ in range(2):
                    await proc.process_frame(Interrupt(item_id="A", played_ms=325), None)
                self.assertEqual([x["content"] for x in ctx.messages],
                                 ["AAAAA [interrupted at 325 ms]", "BBBBBBBBBB"])
                self.assertEqual([x["item_id"] for x in rollback.pending_truncations], ["A"])
                self.assertEqual(rollback.active["id"], "B")
                self.assertFalse(rollback.active["cut"])
                stale = Speak(text="old heartbeat", filler_generation=0)
                await proc.process_frame(stale, None)
                self.assertNotIn(stale, forwarded)

            asyncio.run(check())

    def test_bridge(self):
        for guide in GUIDES:
            tree = ast.parse(snippet(guide, 7, "class BargeInFenceProcessor"))
            names = {"_sync_truncated_assistant_message", "bind_playback", "handle_tool", "_heartbeat"}
            body = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and n.name in names]
            # Load only the local control flow. No audio, credentials or external SDK required.
            methods = {"asyncio": asyncio, "logging": __import__("logging"),
                       "FunctionCallParams": object, "Any": object}
            exec(compile(ast.Module(body, []), "<bridge>", "exec"), methods)
            entries = [dict(role="assistant", content=ch) for ch in "AB"]
            for msg in entries:
                frame = SimpleNamespace()
                methods["bind_playback"](msg, frame, msg["content"])
                self.assertEqual(frame.item_id, msg["item_id"])
            ctx = SimpleNamespace(context=SimpleNamespace(messages=entries),
                                  rollback=SimpleNamespace(history=[dict(item_id="A", content="cut")]))
            sync = methods["_sync_truncated_assistant_message"]
            for _ in range(2):
                self.assertTrue(sync(ctx, {"item_id": "A"}))
            with self.assertLogs(level="WARNING"):
                self.assertFalse(sync(ctx, {}))
                self.assertFalse(sync(ctx, {"item_id": "X"}))
            self.assertEqual([m["content"] for m in entries], ["cut", "B"])

            async def exercise(mode):
                callbacks = []
                fence = SimpleNamespace(gen=1)

                async def invoke(*args):
                    await asyncio.sleep(0)
                    if mode == "superseded":
                        fence.gen = 2
                    if mode == "error":
                        raise RuntimeError()
                    if mode == "timeout":
                        raise asyncio.TimeoutError()
                    return "order"

                async def callback(value):
                    callbacks.append(value)

                bridge = SimpleNamespace(fence=fence, _invoke=invoke, task=None)
                bridge._heartbeat = lambda *a: methods["_heartbeat"](bridge, *a)
                params = SimpleNamespace(function_name="fake", arguments={}, result_callback=callback)
                await methods["handle_tool"](bridge, params)
                self.assertEqual(len(callbacks), 1)
                self.assertEqual(callbacks[0]["status"], mode)
                self.assertEqual(callbacks[0]["data"], "order" if mode == "ok" else "")
                self.assertEqual(len(asyncio.all_tasks()), 1)

            for status in ("ok", "timeout", "superseded", "error"):
                asyncio.run(exercise(status))

    def test_workshop1_dry_run(self):
        for guide in GUIDES:
            _, report = run_example(guide, "async def run_workshop1_dry_run")
            self.assertTrue(report["dry_run_passed"])
            self.assertIn("Checking now.", report["fillers_emitted"])
            self.assertEqual(report["barge_in_generation"], 1)
            self.assertEqual(report["truncate_event"]["audio_end_ms"], 900)
            self.assertIn("[interrupted at 900 ms]", report["trimmed_history"])
            self.assertEqual(report["stale_mcp_result"], {"status": "superseded", "data": ""})
            self.assertEqual(report["fresh_mcp_result"]["status"], "ok")
            self.assertIn("order=99", report["fresh_mcp_result"]["data"])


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
            exec(snippet(guide, 6, "def coverage_diagnostic"), ns)
            score = ns["coverage_diagnostic"]
            for pred, cov, acc in [({1: "rain"}, .5, 1), ({1: "rain", 2: ""}, 1, .5), ({}, 0, None)]:
                got = score([1, 2], pred, lambda k, value: value == "rain")
                self.assertEqual((got["coverage"], got["accuracy_scored"]), (cov, acc))
            target = "rain thunder"
            reverse = "thunder rain"
            self.assertEqual(set(target.split()), set(reverse.split()))
            self.assertNotEqual(target.split(), reverse.split())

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
            from scripts.manifest_utils import exercise_chapter_numbers, load_manifest
            expected_nums = sorted(exercise_chapter_numbers(load_manifest()))
            self.assertEqual([int(x) for x, _ in ranges], expected_nums)
            self.assertEqual(sum(int(y) for _, y in ranges), 338)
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
