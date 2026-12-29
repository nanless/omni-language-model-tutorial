"""Independent examples for playback, accounting, serving and evaluation."""
import itertools
import math
from pathlib import Path
import re
import unittest

import numpy as np

from codes.chapters.ch12 import chapter12_experiments as c12
from codes.chapters.ch12.core.latency_simulator import self_host_breakeven_minutes
from codes.chapters.ch12.core.turn_rollback_memory import (
    GanderTaskLedger, PlaybackSyncTracker, SpeculativeMemoryPrefetcher,
    WordTimestamp, truncate_context_on_barge_in,
)
from codes.chapters.ch13 import chapter13_experiments as c13
from codes.chapters.ch13.core.hetero_quantization import uniform_quantize_asymmetric
from codes.chapters.ch13.core.kv_cache_vram import streaming_metrics_summary
from codes.chapters.ch14.core.text_normalization import code_switching_examples, compute_cer
from codes.chapters.ch14.core.proxy_mos_metrics import proxy_calibration_and_ceiling_audit
from codes.chapters.ch14.core.streaming_arena_fad import fad_inf_extrapolation


class TestPlaybackAndCosts(unittest.TestCase):
    def test_acknowledged_mark_cannot_cover_future_words(self):
        tracker = PlaybackSyncTracker()
        tracker.push_synthesized_words([WordTimestamp("A", 0, 100, "x")])
        self.assertEqual(tracker.advance_playout(100), ["x"])
        with self.assertRaisesRegex(ValueError, "acknowledged"):
            tracker.push_synthesized_words([WordTimestamp("B", 100, 900, "x")])
        with self.assertRaisesRegex(ValueError, "acknowledged"):
            tracker.push_synthesized_words([WordTimestamp("B", 100, 500, "y"),
                                            WordTimestamp("C", 500, 900, "x")])
        self.assertEqual(tracker.generated_audio_ms, 100)
        self.assertEqual(len(tracker.words), 1)
        tracker.push_synthesized_words([WordTimestamp("B", 100, 900, "y")])
        self.assertEqual(tracker.handle_barge_in(mode="twilio_mark")["heard_text"], "A")

    def test_late_permission_cannot_reopen_terminal_tasks(self):
        for terminal in ("cancelled", "completed"):
            with self.subTest(terminal=terminal):
                ledger = GanderTaskLedger()
                tid = ledger.task_start("fare", "Monday")["task_id"]
                fork = ledger.task_send("fare", "bags", mode="fork")
                if terminal == "cancelled":
                    ledger.task_resolve("fare", resolution="cancel")
                else:
                    ledger.deliver_worker_result(tid, 1, "done")
                rec = ledger.tasks[tid]
                generation = rec.current_generation
                with self.assertRaisesRegex(RuntimeError, "terminal"):
                    ledger.request_permission(tid, "stale")
                self.assertEqual((rec.status, rec.current_generation), (terminal, generation))
                self.assertIsNone(rec.pending_permission)
                if terminal == "cancelled":
                    late = ledger.deliver_worker_result(tid, 1, "late", is_fork=True,
                                                        run_id=fork["run_id"])
                    self.assertEqual(late, {"accepted": False, "reason": "task_cancelled"})
                    self.assertEqual(rec.fork_deliveries, [])

    def test_clear_is_terminal_and_measurement_requires_history(self):
        tracker = PlaybackSyncTracker()
        words = [WordTimestamp(w, a, b, w) for w, a, b in
                 (("A", 0, 100), ("B", 100, 800), ("C", 800, 1000))]
        tracker.push_synthesized_words(words)
        self.assertEqual(tracker.advance_playout(100), ["A"])
        for step in (0, 400, 500):
            self.assertEqual(tracker.advance_playout(step), [])
            for mode in ("audio_end_ms", "twilio_mark"):
                report = tracker.handle_barge_in(mode=mode)
                self.assertEqual(report["heard_text"], "A")
                self.assertIsNone(report["rollback_phantom_words"])
        with self.assertRaises(RuntimeError):
            tracker.push_synthesized_words(words)
        self.assertEqual(truncate_context_on_barge_in(
            words, 100, written_indices=[0, 1])["rollback_phantom_words"], 1)
        result = c12._run_e10_09()
        self.assertEqual((result["openai_heard_words"], result["twilio_mark_heard_words"]), (6, 4))

    def test_generation_event_and_terminal_fences(self):
        ledger = GanderTaskLedger()
        tid = ledger.task_start("fare", "Monday")["task_id"]
        fork = ledger.task_send("fare", "bags", mode="fork")
        self.assertEqual(fork["generation"], 1)
        main = ledger.task_send("fare", "Tuesday")
        def send(payload, **kw):
            return ledger.deliver_worker_result(tid, 2, payload, run_id=main["run_id"], **kw)["accepted"]
        self.assertFalse(ledger.deliver_worker_result(tid, 1, "old")["accepted"])
        self.assertFalse(ledger.deliver_worker_result(tid, 1, "fake", is_fork=True, run_id="x")["accepted"])
        for event, accepted in (("1", True), ("2", True), ("1", False)):
            self.assertEqual(send("progress", is_final=False, event_id=event), accepted)
        self.assertEqual([send(x) for x in "ABB"], [True, False, False])
        self.assertTrue(ledger.deliver_worker_result(tid, 1, "ok", is_fork=True, run_id=fork["run_id"])["accepted"])
        self.assertEqual([e["payload"] for e in ledger.tasks[tid].deliveries], ["progress", "progress", "A"])

    def test_costs(self):
        out = c12._run_e10_14()
        for k in (1, 10, 40):
            self.assertAlmostEqual(out[f"gemini_{k}t_uncomp_per_min"], .01392 + .00315*(k-1), delta=.00005)
        self.assertAlmostEqual(out["gemini_10t_tight_per_min"], .02904)
        self.assertAlmostEqual(out["gemini_10t_wide_per_min"], .04227)
        self.assertAlmostEqual(out["gemini_40t_compressed_per_min"], .0930375, delta=.00005)
        a = 3.50/(60*42*.35)
        t = .006-a
        def result(price, floor):
            return self_host_breakeven_minutes(api_per_min=price, monthly_compute_floor_usd=floor,
                                               transport_per_min=t)["breakeven_monthly_minutes"]
        self.assertTrue(math.isinf(result(.006, 5110)))
        self.assertAlmostEqual(result(.035, 0), 517241.37931, places=4)
        for price, m in ((.06, 346915), (.035, 609981), (.02, 1119197)):
            self.assertEqual(math.ceil(result(price, 5110)), m)
            def cost(k):
                return max(a*k, 5110)+t*k+15000
            self.assertGreater(cost(m-1), price*(m-1))
            self.assertLessEqual(cost(m), price*m)

    def test_prefetch(self):
        fixed = SpeculativeMemoryPrefetcher(query_sigma_ln=0)
        random = SpeculativeMemoryPrefetcher()
        for p, base, mean, pct in [(.5, 78, 80.4602, 51.99), (.85, 24.1, 24.8382, 85.60)]:
            self.assertAlmostEqual(fixed.lognormal_wait(450, p)["expected_wait_ms"], base)
            self.assertAlmostEqual(random.lognormal_wait(450, p)["expected_wait_ms"], mean, places=4)
            self.assertAlmostEqual(random.lognormal_wait(450, p)["under_100ms_rate"]*100, pct, places=2)


class TestServingAndMetrics(unittest.TestCase):
    def test_affine_including_zero(self):
        x = np.array([[1, 2], [-2, -1], [3, 3], [-3, -3], [0, 0]])
        expected = [[4/3, 2], [-2, -4/3], [3, 3], [-3, -3], [0, 0]]
        np.testing.assert_allclose(uniform_quantize_asymmetric(x, 2, axis=0)["dequant"], expected)
        for row, target in zip(x, expected):
            np.testing.assert_allclose(uniform_quantize_asymmetric(row, 2)["dequant"], target)
        np.testing.assert_allclose(uniform_quantize_asymmetric([-1, .5, 2], 2)["dequant"], [-1, 0, 2])

    def test_waiting_player(self):
        for buffer, expected in [(0,(3,1,40)), (40,(0,0,0)), (45,(0,0,0))]:
            metrics = streaming_metrics_summary([62,68,66,146,62,60,60,60],80,header_byte_ms=14,
                                                first_pcm_ms=218,jitter_buffer_ms=buffer)
            self.assertEqual(tuple(metrics[k] for k in ("late_chunk_count","interruption_count","pause_ms")),expected)

    def test_allocation(self):
        rng = np.random.default_rng(1211)
        weights = rng.standard_normal((4, 128))*.4
        def loss(bits):
            value = 0
            for w, curvature, b in zip(weights, (1,2,80,2000), bits):
                delta = max(abs(w))/(2**(b-1)-1)
                value += curvature/2 * sum((w-np.rint(w/delta)*delta)**2)
            return value
        feasible = sorted((loss(b), b) for b in itertools.product((4,8,16), repeat=4) if sum(b)<=32)
        self.assertEqual(len(feasible),32)
        self.assertEqual([round(x[0],6) for x in feasible if x[1][-1]==16],
                         [.408216,9.890205,10.037552,10.151668])
        self.assertEqual(feasible[1][1],(8,)*4)
        self.assertEqual(tuple(c13._run_e12_11()["assigned_bits"]),feasible[0][1])

    def test_triage(self):
        rng = np.random.default_rng(1214)
        def sample(n):
            h = rng.standard_normal((n,12))
            y = np.maximum(.05,.8+h[:,:4] @ [1.8,-1.1,.9,.6]+.15*rng.standard_normal(n))
            return np.c_[h,np.ones(n)], y
        train, y = sample(300)
        test, labels = sample(200)
        design = np.vstack((train,.1*np.eye(12,13)))
        estimate = test @ np.linalg.lstsq(design,np.r_[y,np.zeros(12)],rcond=None)[0]
        out = c13._run_e12_14()
        for actual, r2, mass in [(labels,"triage_r2","attn_mass_retained_pct"),
                                 (labels[::-1],"reversed_labels_r2","reversed_mass_pct")]:
            self.assertAlmostEqual(out[r2],1-np.sum((actual-estimate)**2)/(200*np.var(actual)),places=4)
            self.assertAlmostEqual(out[mass],100*actual[estimate.argsort()[-71:]].sum()/actual.sum(),places=2)

    def test_guidance_points_to_adjacent_figure(self):
        root = Path(__file__).resolve().parents[1]
        for folder in ("chapters", "chapters_en"):
            lines = next((root / folder).glob("22_*.md")).read_text(encoding="utf-8").splitlines()
            pairs = []
            for i, line in enumerate(lines):
                number = re.search(r"/fig(6[123])_", line)
                if number:
                    caption = re.search(r"!\[(?:图|Figure) (22-[789])\b", line)
                    guide = re.search(r"(?:图|Figure) (22-[789])\b", lines[i + 2])
                    self.assertIsNotNone(caption)
                    self.assertIsNotNone(guide)
                    self.assertEqual(caption[1], guide[1])
                    pairs.append((number[1], guide[1]))
            self.assertEqual(pairs, [("61", "22-7"), ("62", "22-8"), ("63", "22-9")])

    def test_edit_counts(self):
        examples = code_switching_examples()
        self.assertEqual(examples["equiv"],dict(unsafe_regex=[2,5],cer=[3,33],mer=[0,16]))
        self.assertEqual(examples["one_word"],dict(unsafe_regex=[1,3],cer=[6,12],mer=[1,6]))
        aligned = compute_cer("我们今天用 python 跑一个 Transformer 模型，效果很好。",
                              "我们今天用 python 跑一个 Transformer 模型, 效果很好")
        self.assertEqual(aligned["edit_distance"],2)

    def test_calibration(self):
        x = np.array([2.38,3.12,3.68,4.08,4.38,4.29,4.24,4.18])
        y = np.array([2.45,3.05,3.55,3.92,4.06,4.28,4.48,4.65])
        out = proxy_calibration_and_ceiling_audit()
        slope = np.cov(x,y)[0,1]/np.var(x,ddof=1)
        errors = y-y.mean()-slope*(x-x.mean())
        self.assertAlmostEqual(out["rmse_linear_all"], np.sqrt(np.mean(errors**2)))
        self.assertAlmostEqual(out["rmse_linear_top4"], np.sqrt(np.mean(errors[4:]**2)))

    def test_fad_intercept(self):
        rng = np.random.default_rng(44)
        x, y = rng.normal(size=(2, 50, 2))
        out = fad_inf_extrapolation(x,y,[10,20],rng,n_repeats=2)
        small, large = out["fad_by_n"]
        intercept = 2*large-small
        self.assertAlmostEqual(out["raw_intercept"],intercept)
        self.assertAlmostEqual(out["fad_inf"],max(intercept,0))
        self.assertLess((101+2-4/math.pi-100)/100,.02)
