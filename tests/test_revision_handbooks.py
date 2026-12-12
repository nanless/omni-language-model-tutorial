"""Offline contract tests for the executable examples in both handbook editions."""
import ast
import asyncio
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import re
from types import SimpleNamespace
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GUIDES = [ROOT / "codes/chapters/ch00" / d for d in ("research", "research_en")]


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
            x[45440:49600, 0] = .25  # 260 ms is a backchannel, extend to 600 ms
            x[49600:55040, 0] = .25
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
                result = audit(dict(m, retention=rec, mer_pct=round(sm*100, 4)))
                self.assertEqual(result["approved"], expected)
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
