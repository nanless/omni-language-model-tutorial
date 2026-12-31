"""Independent unit tests for Chapter 5 zero-GPU ASR, simultaneous S2ST,
speaker verification/diarization cores, E04-01..E04-18 experiments, and
deterministic WAV + MANIFEST assets.
"""
from __future__ import annotations

import math
import time
import unittest
import numpy as np

from codes.chapters.ch00.core.math_foundations import (
    ctc_forward_logprob,
    stable_softmax,
)
from codes.chapters.ch00.io_contracts import strict_json_loads
from codes.chapters.ch05.chapter05_experiments import run_all_experiments
from codes.chapters.ch05.core.ctc_rnnt_beam import (
    HotwordTrie,
    NEG_INF,
    StreamingPartialStabilizer,
    check_streaming_endpoint,
    compute_audio_attention_stats,
    compute_cer,
    compute_wer,
    ctc_collapse,
    ctc_greedy_decode,
    ctc_prefix_beam_search,
    hallucination_subspace_project,
    itn_require_forbid_audit,
    longest_common_prefix,
    measure_partial_flicker,
    post_asr_itn_normalize,
    rnnt_brute_force_logprob,
    rnnt_forward_logprob,
    rnnt_greedy_decode,
    sanitize_cjk_reduplication,
    sequence_edit_distance,
    tcpgen_interpolate_probs,
    tdt_forward_logprob,
    tdt_greedy_decode_stats,
    verify_ctc_against_ch00,
)
from codes.chapters.ch05.core.s2st_waitk_diarize import (
    aam_softmax_loss,
    compute_al_laal,
    compute_cpwer,
    compute_der,
    compute_eer_and_mindcf,
    compute_tcpwer,
    cosine_similarity,
    emma_monotonic_expected_alpha,
    format_sot_sequence,
    pit_binary_cross_entropy,
    wait_k_read_write_schedule,
)
from codes.chapters.ch05.examples.generate_ch05_audio import (
    AUDIO_DIR,
    EXPECTED_WAVS,
    MANIFEST_NAME,
    check_audio,
)


class TestChapter05CtcRnntTdtCore(unittest.TestCase):
    def test_wer_cer_exact_edit_distance_and_normalizer_sensitivity(self):
        ed = sequence_edit_distance(["a", "b", "c", "d"], ["a", "x", "c", "d", "e"])
        self.assertEqual((ed["n_sub"], ed["n_del"], ed["n_ins"], ed["n_ref"]), (1, 0, 1, 4))
        self.assertAlmostEqual(float(ed["error_rate"]), 0.5, places=12)

        w_raw = compute_wer("Hello, uh, world!", "hello world", normalize=False)
        w_norm = compute_wer("Hello, uh, world!", "hello world", normalize=True)
        self.assertGreater(float(w_raw["wer"]), 0.5)
        self.assertAlmostEqual(float(w_norm["wer"]), 0.0, places=12)

        c_zh = compute_cer("你好世界。", "你豪世界！")
        self.assertEqual(c_zh["edits"], 1)
        self.assertAlmostEqual(float(c_zh["cer"]), 0.25, places=12)

    def test_ctc_collapse_greedy_vs_prefix_beam_and_ch00_parity(self):
        self.assertEqual(ctc_collapse([1, 1, 0, 1, 2, 2, 0], blank=0), [1, 1, 2])
        self.assertEqual(ctc_collapse([1, 1, 1], blank=0), [1])

        # Exact 2-frame analytical counterexample: P(blank)=0.55, P(a)=0.45
        # Best single path: (blank, blank) = 0.55^2 = 0.3025 -> ""
        # Marginal for "a": 0.55*0.45 + 0.45*0.55 + 0.45^2 = 0.6975
        lp = np.log(np.array([[0.55, 0.45], [0.55, 0.45]], dtype=np.float64))
        greedy = ctc_greedy_decode(lp, blank=0)
        beams = ctc_prefix_beam_search(lp, beam_width=4, blank=0)
        self.assertEqual(greedy["tokens"], [])
        self.assertAlmostEqual(greedy["best_path_prob"], 0.3025, places=12)
        self.assertEqual(beams[0]["tokens"], [1])
        self.assertAlmostEqual(beams[0]["acoustic_prob"], 0.6975, places=12)

        # Cross-verify against ch00.ctc_forward_logprob on random 4-frame 3-vocab grid
        rng = np.random.default_rng(101)
        lp4 = np.log(stable_softmax(rng.standard_normal((4, 3)), axis=-1))
        for tgt in ([], [1], [1, 2], [2, 2], [1, 2, 1]):
            chk = verify_ctc_against_ch00(lp4, targets=tgt, blank=0)
            self.assertLess(chk["abs_err"], 1e-12)
            # Also confirm direct call to ch00 agrees
            self.assertAlmostEqual(chk["ch00_logprob"], ctc_forward_logprob(lp4, tgt, blank=0), places=13)

    def test_rnnt_2d_lattice_matches_brute_force_and_supports_u_gt_t(self):
        rng = np.random.default_rng(202)
        # Test multiple (T, U) shapes including U < T, U == T, and U > T (impossible in CTC!)
        for t_len, targets in ((2, [1]), (3, [1, 2]), (4, [2, 1, 2]), (2, [1, 2, 1])):
            u_len = len(targets)
            lp = np.log(stable_softmax(rng.standard_normal((t_len, u_len + 1, 4)), axis=-1))
            dp_lp = float(rnnt_forward_logprob(lp, targets, blank=0))
            bf = rnnt_brute_force_logprob(lp, targets, blank=0)
            self.assertEqual(bf["n_paths"], math.comb(t_len + u_len - 1, u_len))
            self.assertAlmostEqual(dp_lp, bf["total_logprob"], places=12)

        # Verify greedy decode respects max_symbols_per_step guard against infinite loops
        def _always_emit_1(_t, _prefix):
            return np.log(np.array([0.01, 0.99]))

        gd = rnnt_greedy_decode(_always_emit_1, n_frames=3, blank=0, max_symbols_per_step=2)
        self.assertEqual(len(gd["tokens"]), 6)
        self.assertEqual(gd["n_joint_evals"], 6)

    def test_tdt_requires_forward_frame_progress(self):
        for invalid in (0, -1, .5, True):
            with self.subTest(max_dur=invalid), self.assertRaisesRegex(ValueError, "max_dur"):
                tdt_greedy_decode_stats([], n_frames=1, max_dur=invalid)
            with self.subTest(n_frames=invalid), self.assertRaisesRegex(ValueError, "n_frames"):
                tdt_greedy_decode_stats([], n_frames=invalid)
        stats = tdt_greedy_decode_stats([(1, 1)], n_frames=np.int64(3), max_dur=np.int64(2))
        self.assertEqual(stats["tdt_joint_evals"], 2)  # One label and a two-frame blank.

    def test_tdt_no_negative_duration_wraparound(self):
        token = np.full((1, 2, 2), math.log(.5))
        duration = np.full_like(token, math.log(.5))
        for invalid in (-1, .5, True):
            with self.subTest(duration=invalid), self.assertRaisesRegex(ValueError, "duration"):
                tdt_forward_logprob(token, duration, targets=[1], durations=[invalid, 1])
        # A one-frame label ends directly (.25). A zero-frame label needs a blank (.25 * .5).
        lp = tdt_forward_logprob(token, duration, targets=[1], durations=[np.int64(0), np.int64(1)])
        self.assertAlmostEqual(math.exp(lp), .25 + .125, places=13)

    def test_tdt_degenerate_rnnt_equivalence_and_skip_speedup(self):
        rng = np.random.default_rng(303)
        lp = np.log(stable_softmax(rng.standard_normal((4, 3, 4)), axis=-1))
        targets = [1, 3]
        rnnt_lp = float(rnnt_forward_logprob(lp, targets, blank=0))

        # Force non-blank d=0 and blank d=1 -> exact identity with standard RNN-T
        dur_nb = np.full((4, 3, 2), NEG_INF, dtype=np.float64)
        dur_nb[:, :, 0] = 0.0
        dur_bl = np.full((4, 3, 2), NEG_INF, dtype=np.float64)
        dur_bl[:, :, 1] = 0.0
        tdt_lp = tdt_forward_logprob(lp, dur_nb, targets, durations=[0, 1], blank=0, blank_dur_log_probs=dur_bl)
        self.assertAlmostEqual(tdt_lp, rnnt_lp, places=13)

        # Skip speedup strictly improves as max_dur increases from 1 -> 2 -> 4
        events = [(i + 1, i * 5 + 1, 4) for i in range(12)]
        s1 = tdt_greedy_decode_stats(events, n_frames=80, max_dur=1)
        s2 = tdt_greedy_decode_stats(events, n_frames=80, max_dur=2)
        s4 = tdt_greedy_decode_stats(events, n_frames=80, max_dur=4)
        self.assertGreater(s1["tdt_joint_evals"], s2["tdt_joint_evals"])
        self.assertGreater(s2["tdt_joint_evals"], s4["tdt_joint_evals"])
        self.assertGreater(s4["skip_speedup_x"], 2.5)

        # P1-09: all-NEG_INF or all-(-inf) positive durations must stay impossible (not uniform 1/K or NaN)
        for bad_fill in (NEG_INF, -np.inf):
            dur_imposs = np.full((2, 2, 3), bad_fill, dtype=np.float64)
            dur_imposs[:, :, 0] = 0.0  # only d=0 allowed; blanks need d>=1 so terminal frame T=2 is unreachable
            lp_small = np.log(stable_softmax(rng.standard_normal((2, 2, 3)), axis=-1))
            out_lp = tdt_forward_logprob(lp_small, dur_imposs, targets=[1], durations=[0, 1, 2], blank=0)
            self.assertFalse(math.isnan(out_lp))
            self.assertLessEqual(out_lp, NEG_INF / 2.0)

    def test_hotword_trie_rollback_and_tcpgen_interpolation(self):
        trie = HotwordTrie([(1, 2, 3)])
        # Active partial (1, 2) gets intermediate bonus 2*b, but final_score rolls it back to 0!
        self.assertAlmostEqual(trie.prefix_score((1, 2), 0.5), 1.0, places=12)
        self.assertAlmostEqual(trie.final_score((1, 2), 0.5), 0.0, places=12)
        # Aborting from (1, 2) to (1, 2, 4) produces exact negative rollback delta = -2*b
        self.assertAlmostEqual(trie.transition_delta((1, 2), 4, 0.5), -1.0, places=12)
        # Completing (1, 2, 3) locks in 3*b without double counting
        self.assertAlmostEqual(trie.prefix_score((1, 2, 3), 0.5), 1.5, places=12)
        self.assertAlmostEqual(trie.final_score((1, 2, 3), 0.5), 1.5, places=12)

        # TCPGen convex interpolation bounds
        p_b = np.array([0.2, 0.3, 0.5])
        p_p = np.array([0.0, 0.9, 0.1])
        self.assertTrue(np.allclose(tcpgen_interpolate_probs(p_b, p_p, 1.0), p_b))
        self.assertTrue(np.allclose(tcpgen_interpolate_probs(p_b, p_p, 0.0), p_p))
        p_mid = tcpgen_interpolate_probs(p_b, p_p, 0.25)
        self.assertAlmostEqual(float(np.sum(p_mid)), 1.0, places=12)

    def test_hallucination_subspace_projector_properties_and_attention_probes(self):
        rng = np.random.default_rng(404)
        cal = rng.standard_normal((20, 6))
        h = rng.standard_normal((12, 6))
        res = hallucination_subspace_project(h, cal, rank=2)
        p_mat = res["proj_matrix"]
        u_basis = res["u_basis"]

        # Orthogonal projection matrix invariants: P^T = P, P^2 = P, U^T h' = 0
        self.assertTrue(np.allclose(p_mat, p_mat.T, atol=1e-12))
        self.assertTrue(np.allclose(p_mat @ p_mat, p_mat, atol=1e-12))
        self.assertLess(float(np.max(np.abs(res["steered"] @ u_basis))), 1e-12)
        self.assertLess(res["subspace_energy_after"], 1e-24)

        # Attention probe bounds: uniform audio attention has norm entropy == 1.0
        unif = compute_audio_attention_stats(np.array([0.1, 0.1, 0.1, 0.1, 0.6]), n_audio_keys=4)
        self.assertAlmostEqual(unif["audio_ratio"], 0.4, places=12)
        self.assertAlmostEqual(unif["audio_norm_entropy"], 1.0, places=12)

    def test_streaming_endpoint_lcp_stabilizer_cjk_sanitizer_and_itn(self):
        # 3-rule endpointing boundaries
        self.assertFalse(check_streaming_endpoint(1.79, False, 1.79)["endpoint"])
        self.assertEqual(check_streaming_endpoint(1.80, False, 1.80)["triggered_rule"], "rule1_initial_silence")
        self.assertFalse(check_streaming_endpoint(0.44, True, 3.0)["endpoint"])
        self.assertEqual(check_streaming_endpoint(0.45, True, 3.0)["triggered_rule"], "rule2_trailing_silence")
        self.assertEqual(check_streaming_endpoint(0.0, True, 12.0)["triggered_rule"], "rule3_max_duration")

        # LCP stabilizer guarantees strict monotonicity (0 rollbacks)
        self.assertEqual(longest_common_prefix(["abcde", "abcfg", "abc"]), "abc")
        stab = StreamingPartialStabilizer(window_size=3, min_votes=2)
        trace = ["北", "北京", "北精", "北京天", "北京天气", "北京天气好", "北京天气好"]
        committed = [stab.update(x)["committed"] for x in trace]
        self.assertEqual(measure_partial_flicker(committed)["n_rollbacks"], 0)
        self.assertEqual(committed[-1], "北京天气好")

        # P0-05: Divergence must never prepend full partial onto committed, and all candidates >= min_votes count
        stab_div = StreamingPartialStabilizer(window_size=4, min_votes=2)
        stab_div.update("今天天气")
        stab_div.update("今天天气")
        r_rev = stab_div.update("今天天汽不错")
        self.assertEqual(r_rev["committed"], "今天天气")
        self.assertEqual(r_rev["display"], "今天天气不错")
        self.assertNotIn("今天天气今天天", r_rev["display"])

        stab_short = StreamingPartialStabilizer(window_size=4, min_votes=2)
        stab_short.update("hello world")
        stab_short.update("hello world")
        r_short = stab_short.update("hello wor")
        self.assertEqual(r_short["unstable_tail"], "")
        self.assertEqual(r_short["display"], "hello world")
        r_roll = stab_short.update("world today")
        self.assertEqual(r_roll["display"], "hello world today")

        stab_vote = StreamingPartialStabilizer(window_size=5, min_votes=2)
        stab_vote.update("ab")
        stab_vote.update("ab")
        self.assertEqual(stab_vote.committed, "ab")
        for p in ("xx", "xx", "xx", "abcd", "abcd"):
            r_v = stab_vote.update(p)
        self.assertEqual(r_v["committed"], "abcd")

        # CJK stutter sanitizer preserves safe doubles while collapsing non-safe doubles & >=3 runs
        self.assertEqual(sanitize_cjk_reduplication("我我查查电电脑"), "我查电脑")
        self.assertEqual(sanitize_cjk_reduplication("爸爸妈妈看看看谢谢"), "爸爸妈妈看看谢谢")

        # Post-ASR ITN REQUIRE vs FORBID verification
        guarded = post_asr_itn_normalize("二零二六年十二月七日，三五个人花了三百五十元。", respect_forbid_spans=True)
        naive = post_asr_itn_normalize("二零二六年十二月七日，三五个人花了三百五十元。", respect_forbid_spans=False)
        self.assertIn("2026年12月7日", guarded)
        self.assertIn("350元", guarded)
        self.assertIn("三五个人", guarded)
        self.assertNotIn("三五个人", naive)
        audit = itn_require_forbid_audit(
            [{"spoken": "一心一意降了百分之十二点五", "require_spans": ["12.5%"], "forbid_spans": ["一心一意"]}],
            respect_forbid_spans=True,
        )
        self.assertEqual(audit["require_acc"], 1.0)
        self.assertEqual(audit["forbid_preserve_rate"], 1.0)


class TestChapter05S2stAndSpeakerCore(unittest.TestCase):
    def test_length_correction_does_not_prevent_early_bursts(self):
        # Both schedules have equal lengths. The reference times are 0, 2.5, 5 and 7.5.
        self.assertEqual(compute_al_laal([.5, 1., 1.5, 10.], 10., 4)["laal"], -.5)
        self.assertEqual(compute_al_laal([2.5, 5., 7.5, 10.], 10., 4)["laal"], 2.5)
        self.assertEqual(compute_al_laal([1, 1, 1, 1, 5], 5, 5)["laal"], -.2)
        for times in ([-1., 0.], [1., .5], [1., np.nan]):
            with self.assertRaises(ValueError):
                compute_al_laal(times, 10., 2)

    def test_waitk_al_laal_exact_closed_form_loopholes(self):
        sched = wait_k_read_write_schedule(src_len=5, tgt_len=5, k=3, chunk_ms=320.0)
        self.assertEqual(sched["g_steps"], [3, 4, 5, 5, 5])
        self.assertAlmostEqual(sched["first_token_lag_ms"], 960.0, places=9)

        # Analytical Wait-k with |X| = |y| = |y*| = 10, k = 3 -> d = [3..10, 10, 10], tau = 8
        # Each term d(t) - (t-1) == 3 -> AL_hyp == AL_ref == LAAL == 3.0
        d_w3 = [float(min(t + 2, 10)) for t in range(1, 11)]
        r_eq = compute_al_laal(d_w3, src_len=10.0, ref_len=10)
        self.assertEqual(r_eq["tau"], 8)
        self.assertAlmostEqual(float(r_eq["al_hyp"]), 3.0, places=12)
        self.assertAlmostEqual(float(r_eq["al_ref"]), 3.0, places=12)
        self.assertAlmostEqual(float(r_eq["laal"]), 3.0, places=12)

        # Over-generation loophole: |y|=20, |y*|=10, |X|=10, d(t)=0.5*t -> AL_ref = -4.25, LAAL = +0.5
        r_over = compute_al_laal([0.5 * t for t in range(1, 21)], src_len=10.0, ref_len=10)
        self.assertAlmostEqual(float(r_over["al_ref"]), -4.25, places=12)
        self.assertAlmostEqual(float(r_over["laal"]), 0.5, places=12)

        # Under-generation loophole: |y|=5, |y*|=10, |X|=10, d(t)=t -> AL_hyp = -1.0, LAAL = +1.0
        r_under = compute_al_laal([1.0, 2.0, 3.0, 4.0, 5.0], src_len=10.0, ref_len=10)
        self.assertAlmostEqual(float(r_under["al_hyp"]), -1.0, places=12)
        self.assertAlmostEqual(float(r_under["laal"]), 1.0, places=12)

    def test_emma_singularity_free_conservation(self):
        # Include exact 0.0 and 1.0 probabilities to stress-test 0/0 stability
        p = np.array([
            [0.0, 1.0, 0.5, 1.0],
            [0.0, 0.0, 0.5, 1.0],
            [0.0, 0.0, 0.0, 1.0],
        ], dtype=np.float64)
        res = emma_monotonic_expected_alpha(p)
        alpha = res["alpha"]
        self.assertTrue(np.all(np.isfinite(alpha)))
        self.assertTrue(np.all(alpha >= 0.0))
        self.assertLessEqual(float(res["max_row_sum"]), 1.0 + 1e-12)
        # Row 0 stops deterministically at col 1; row 1 splits 0.5 at col 2 and 0.5 at col 3; row 2 stops at col 3
        self.assertAlmostEqual(float(alpha[0, 1]), 1.0, places=12)
        self.assertAlmostEqual(float(alpha[1, 2]), 0.5, places=12)
        self.assertAlmostEqual(float(alpha[1, 3]), 0.5, places=12)
        self.assertAlmostEqual(float(alpha[2, 3]), 1.0, places=12)

    def test_speaker_cosine_aam_softmax_and_eer_analytical_limits(self):
        self.assertAlmostEqual(cosine_similarity(np.array([3.0, 4.0]), np.array([6.0, 8.0])), 1.0, places=12)
        self.assertAlmostEqual(cosine_similarity(np.array([1.0, 0.0]), np.array([0.0, 5.0])), 0.0, places=12)

        # AAM-Softmax m=0 equals exact cosine softmax; m > 0 strictly increases loss when theta + m < pi
        w = np.array([[1.0, 0.0], [math.cos(1.1), math.sin(1.1)]])
        e = np.array([[math.cos(0.4), math.sin(0.4)]])
        l0 = aam_softmax_loss(e, w, [0], scale=10.0, margin=0.0)["loss"]
        l1 = aam_softmax_loss(e, w, [0], scale=10.0, margin=0.25)["loss"]
        # Direct closed-form check for 2 classes at m=0: log(1 + exp(s*(cos(0.7) - cos(0.4))))
        expected_l0 = math.log(1.0 + math.exp(10.0 * (math.cos(0.7) - math.cos(0.4))))
        self.assertAlmostEqual(float(l0), expected_l0, places=11)
        self.assertGreater(float(l1), float(l0))

        # P1-08: ArcFace piecewise monotonic tail for theta_y + m > pi
        # Keep competitor class orthogonal in 3D (constant 0 logit) so monotonicity reflects target margin cleanly
        w_arc = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        thetas = [0.3, 1.5, 2.5, 2.75, 2.95, 3.08, 3.13]
        target_logits = []
        losses = []
        for th in thetas:
            res_th = aam_softmax_loss(
                np.array([[math.cos(th), math.sin(th), 0.0]]), w_arc, [0], scale=10.0, margin=0.5
            )
            target_logits.append(float(res_th["logits"][0, 0]))
            losses.append(float(res_th["loss"]))
        self.assertTrue(all(target_logits[i] > target_logits[i + 1] for i in range(len(thetas) - 1)))
        self.assertTrue(all(losses[i] < losses[i + 1] for i in range(len(thetas) - 1)))

        # Perfect separation -> EER = 0.0, minDCF = 0.0
        perf = compute_eer_and_mindcf([0.8, 0.9, 0.95], [0.1, 0.2, 0.3])
        self.assertAlmostEqual(perf["eer"], 0.0, places=12)
        self.assertAlmostEqual(perf["mindcf"], 0.0, places=12)

        # Identical distributions -> EER == 0.5
        ident = compute_eer_and_mindcf([0.2, 0.4, 0.6, 0.8], [0.2, 0.4, 0.6, 0.8])
        self.assertAlmostEqual(ident["eer"], 0.5, places=6)

    def test_pit_invariance_der_overlap_floor_sot_and_tcpwer(self):
        rng = np.random.default_rng(505)
        y = (rng.random((12, 3)) > 0.5).astype(np.float64)
        p = np.clip(rng.random((12, 3)), 0.05, 0.95)
        pit_a = pit_binary_cross_entropy(p, y)["pit_loss"]
        # Permuting prediction columns arbitrarily must leave PIT loss strictly invariant
        pit_b = pit_binary_cross_entropy(p[:, [2, 0, 1]], y)["pit_loss"]
        self.assertAlmostEqual(float(pit_a), float(pit_b), places=14)

        # DER exact check: 10 frames, spk0 active [0..6) (6f), spk1 active [4..10) (6f), overlap=2f, ref=12f
        ref = np.zeros((10, 2), dtype=int)
        ref[0:6, 0] = 1
        ref[4:10, 1] = 1
        hyp_single = np.zeros((10, 2), dtype=int)
        hyp_single[0:5, 0] = 1
        hyp_single[5:10, 1] = 1
        der = compute_der(ref, hyp_single, frame_sec=0.1)
        self.assertAlmostEqual(float(der["missed_rate"]), 2.0 / 12.0, places=12)
        self.assertAlmostEqual(float(der["false_alarm_rate"]), 0.0, places=12)
        self.assertAlmostEqual(float(der["confusion_rate"]), 0.0, places=12)
        self.assertAlmostEqual(float(der["der"]), 2.0 / 12.0, places=12)

        # SOT ordering + cpWER vs tcpWER time-collar catch
        sot = format_sot_sequence([(5.0, "B", ["two"]), (1.0, "A", ["one"])])
        self.assertEqual(sot, ["one", "<sc>", "two", "<eos>"])

        ref_t = {"A": [("ok", 1.0), ("bye", 20.0)], "B": [("hi", 5.0)]}
        hyp_t = {"H1": [("ok", 19.0), ("bye", 20.0)], "H2": [("hi", 5.1)]}
        cp = compute_cpwer({"A": ["ok", "bye"], "B": ["hi"]}, {"H1": ["ok", "bye"], "H2": ["hi"]})
        tcp = compute_tcpwer(ref_t, hyp_t, collar_s=5.0)
        self.assertAlmostEqual(float(cp["cpwer"]), 0.0, places=12)
        self.assertGreater(float(tcp["tcpwer"]), 0.5)


class TestChapter05ExperimentsAndAudioAssets(unittest.TestCase):
    def test_complete_hypothesis_votes_and_character_lcp(self):
        s = StreamingPartialStabilizer(4, 2)
        self.assertEqual([s.update(x)["committed"] for x in ("今天", "今日", "明天", "昨天")], [""] * 4)
        s = StreamingPartialStabilizer(2, 2)
        self.assertEqual(s.update("today the")["committed"], "")
        self.assertEqual(s.update("today tea")["committed"], "today t")
        self.assertEqual(s.update("today the wea")["unstable_tail"], "he wea")
        # A complete hypothesis can win even before the LCP window fills.
        s = StreamingPartialStabilizer(4, 2)
        for x in ("甲", "乙", "甲"):
            s.update(x)
        self.assertEqual(s.committed, "甲")

    def test_all_20_experiments_fast_and_complete(self):
        t0 = time.perf_counter()
        results = run_all_experiments()
        elapsed = time.perf_counter() - t0
        expected_ids = [f"E04-{i:02d}" for i in range(1, 21)]
        self.assertEqual(list(results.keys()), expected_ids)
        self.assertLessEqual(elapsed, 5.0, f"Chapter 5 experiments exceeded 5.0 s budget: {elapsed:.3f} s")

        # Key numerical assertions (non-tautological physical & algebraic invariants)
        example = results["E04-01"]["worked_example"]
        for key, counts, rate in (("raw", (2, 1, 0), 3/7), ("normalized", (0, 0, 0), 0),
                                  ("mandarin", (2, 0, 0), .25)):
            self.assertEqual(tuple(example[key][k] for k in ("n_sub", "n_del", "n_ins")), counts)
            self.assertAlmostEqual(example[key]["error_rate"], rate)
        self.assertEqual(results["E04-01"]["wer_raw_pct"], 112.5)
        self.assertEqual(results["E04-01"]["cer_zh_pct"], 20)
        tdt = results["E04-04"]["worked_example"]
        self.assertEqual(tdt["trailing_silence_frames"], 4)
        self.assertEqual(tdt["rnnt_joint_evals"], 116)
        self.assertEqual(tdt["tdt_d1_evals"], 100)
        self.assertEqual(tdt["tdt_d4_evals"], 16 + 1 + 15 + 1)
        self.assertEqual(results["E04-04"]["tdt_d3_joint_evals"], 64)
        self.assertGreater(results["E04-01"]["wer_raw_pct"], 100.0)
        self.assertLess(results["E04-01"]["wer_itn_keep_filler_pct"], 15.0)
        self.assertEqual(results["E04-01"]["wer_norm_pct"], 0.0)
        self.assertEqual(results["E04-02"]["beam_top_tokens"], [1])
        self.assertLess(results["E04-03"]["t3_u2_dp_vs_bf_err"], 1e-12)
        self.assertLess(results["E04-04"]["tdt_rnnt_degen_err"], 1e-12)
        # Standard RNN-T requires T + U = 170 joint evals (vertical d=0 label + post-label d=1 blank),
        # whereas TDT(max_dur=1) advances 1 frame on every emission (T = 150 = rnnt_joint_evals - U),
        # and TDT(max_dur=3) skips multi-frame blank/token spans (64 < 150 < 170).
        self.assertEqual(results["E04-04"]["rnnt_joint_evals"] - results["E04-04"]["tdt_d1_evals"], 20)
        self.assertLess(results["E04-04"]["tdt_d3_joint_evals"], results["E04-04"]["tdt_d1_evals"])
        self.assertGreater(results["E04-04"]["tdt_d3_speedup_x"], 2.5)
        self.assertTrue(results["E04-09"]["strictly_monotonic"])
        self.assertTrue(results["E04-10"]["preserved_valid_reduplications"])
        self.assertTrue(results["E04-10"]["removed_stutters"])
        self.assertEqual(results["E04-11"]["guarded_forbid_preserve"], 1.0)
        self.assertEqual(results["E04-11"]["naive_forbid_preserve"], 0.0)
        self.assertGreater(results["E04-15"]["aam_m02_loss"], results["E04-15"]["cosine_m0_loss"])

    def test_audio_manifest_and_check_mode(self):
        check_audio(AUDIO_DIR)
        manifest = strict_json_loads((AUDIO_DIR / MANIFEST_NAME).read_bytes())
        self.assertEqual(manifest["chapter"], "ch05")
        names = [f["filename"] for f in manifest["files"]]
        self.assertEqual(tuple(names), EXPECTED_WAVS)
        # Verify shared export gains per group (no per-file peak normalization)
        gains_by_group = {}
        for item in manifest["files"]:
            gains_by_group.setdefault(item["group"], set()).add(item["export_gain"])
        for grp, gain_set in gains_by_group.items():
            self.assertEqual(len(gain_set), 1, f"Group {grp} must share one explicit export gain")
        # Verify speaker proxy cosine discriminates Speaker A from Speaker B cleanly
        sv = manifest["speaker_verification_diagnostics"]
        self.assertGreater(sv["cos_clean_a_vs_ref_a"], 0.90)
        self.assertLess(sv["cos_clean_a_vs_ref_b"], 0.80)
        self.assertGreater(sv["cos_clean_a_vs_ref_a"] - sv["cos_clean_a_vs_ref_b"], 0.20)
        # Verify 5 dB SNR file calibration
        snr_entry = [f for f in manifest["files"] if f["filename"] == "ch05_noisy_snr5_sim.wav"][0]
        self.assertAlmostEqual(snr_entry["measured_snr_db"], 5.0, places=3)


if __name__ == "__main__":
    unittest.main()


class TestCh05CodeSwitchingAdditions(unittest.TestCase):
    def test_e04_19_and_20_codeswitching_lal_and_mer(self):
        res = run_all_experiments()
        self.assertEqual(len(res), 20)
        self.assertTrue(res['E04-19']['lal_correct'])
        self.assertAlmostEqual(res['E04-20']['mer_pct'], 22.2222, places=2)
        self.assertAlmostEqual(res['E04-20']['whitespace_wer_pct'], 60.0, places=2)
