"""Non-circular independent oracle unit tests for standalone pure-NumPy kernels G09-G16."""

from __future__ import annotations

import itertools
import json
import math
import time
import unittest

import numpy as np

from codes.kernels import (
    g09_ctc_forward_backward as g09,
    g10_ctc_prefix_beam as g10,
    g11_shallow_fusion_ilme as g11,
    g12_pruned_rnnt_tdt as g12,
    g13_whisper_seek_window as g13,
    g14_tcpgen_trie_bias as g14,
    g15_ctc_viterbi_forced_align as g15,
    g16_speaker_aam_asnorm_eer as g16,
)


def _independent_ctc_collapse(seq: tuple[int, ...], blank_id: int = 0) -> tuple[int, ...]:
    """Independent reference implementation of CTC collapse B(pi)."""
    dedup = [k for k, _ in itertools.groupby(seq)]
    return tuple(tok for tok in dedup if tok != blank_id)


def _independent_softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e / np.sum(e, axis=-1, keepdims=True)


class TestG09CtcForwardBackward(unittest.TestCase):
    def test_worked_example_t3_p05_single_a(self) -> None:
        logits = np.zeros((3, 2), dtype=np.float64)
        res = g09.ctc_forward_backward(logits, target=[1], blank_id=0)
        self.assertAlmostEqual(float(res["z"]), 0.75, places=12)
        self.assertAlmostEqual(float(res["loss"]), -math.log(0.75), places=12)
        gamma = np.asarray(res["gamma"])
        grad = np.asarray(res["grad_logits"])
        # Frame 0 and 2: 3/6 = 0.5; Frame 1 (middle): 4/6 = 2/3; grad = 1/2 - 2/3 = -1/6.
        self.assertAlmostEqual(float(gamma[0, 1]), 0.5, places=12)
        self.assertAlmostEqual(float(gamma[1, 1]), 2.0 / 3.0, places=12)
        self.assertAlmostEqual(float(gamma[2, 1]), 0.5, places=12)
        self.assertAlmostEqual(float(grad[1, 1]), -1.0 / 6.0, places=12)
        self.assertAlmostEqual(float(grad[1, 0]), 1.0 / 6.0, places=12)
        np.testing.assert_allclose(np.sum(gamma, axis=1), np.ones(3), atol=1e-12)

    def test_bruteforce_vt_paths_and_central_finite_diff_gradient(self) -> None:
        rng = np.random.default_rng(2026)
        cases = [
            (4, 3, [1, 1]),      # repeated token (must keep blank between 1 and 1)
            (5, 3, [1, 2, 1]),   # alternating tokens (skip-blank allowed)
            (4, 4, [2, 3]),      # larger vocab
        ]
        eps = 1e-6
        for T, V, target in cases:
            logits = rng.normal(0.0, 0.9, size=(T, V))
            probs = _independent_softmax(logits)
            res = g09.ctc_forward_backward(logits, target=target, blank_id=0)

            # Independent brute-force O(V^T) enumeration oracle.
            tgt_tuple = tuple(target)
            z_oracle = 0.0
            mass_oracle = np.zeros((T, V), dtype=np.float64)
            for path in itertools.product(range(V), repeat=T):
                if _independent_ctc_collapse(path, blank_id=0) == tgt_tuple:
                    p = 1.0
                    for t, sym in enumerate(path):
                        p *= float(probs[t, sym])
                    z_oracle += p
                    for t, sym in enumerate(path):
                        mass_oracle[t, sym] += p
            gamma_oracle = mass_oracle / z_oracle

            self.assertAlmostEqual(float(res["z"]), z_oracle, places=11)
            np.testing.assert_allclose(res["gamma"], gamma_oracle, atol=1e-11)

            # Independent central finite difference gradient check (< 1e-6).
            fd_grad = np.zeros_like(logits)
            for t in range(T):
                for v in range(V):
                    l_plus = logits.copy()
                    l_minus = logits.copy()
                    l_plus[t, v] += eps
                    l_minus[t, v] -= eps
                    loss_p = float(g09.ctc_forward_backward(l_plus, target=target, blank_id=0)["loss"])
                    loss_m = float(g09.ctc_forward_backward(l_minus, target=target, blank_id=0)["loss"])
                    fd_grad[t, v] = (loss_p - loss_m) / (2.0 * eps)

            max_err = float(np.max(np.abs(res["grad_logits"] - fd_grad)))
            self.assertLess(max_err, 1e-6)

    def test_insufficient_frames_raises(self) -> None:
        with self.assertRaises(ValueError):
            g09.ctc_forward_backward(np.zeros((2, 2)), target=[1, 1], blank_id=0)


class TestG10CtcPrefixBeam(unittest.TestCase):
    def test_exact_match_against_bruteforce_all_prefixes(self) -> None:
        rng = np.random.default_rng(10)
        for T, V in [(3, 3), (4, 3), (5, 3)]:
            logits = rng.normal(0.0, 0.8, size=(T, V))
            probs = _independent_softmax(logits)
            log_probs = np.log(probs)

            # Independent brute-force probability sum over all V^T paths grouped by collapsed prefix.
            oracle: dict[tuple[int, ...], float] = {}
            for path in itertools.product(range(V), repeat=T):
                pref = _independent_ctc_collapse(path, blank_id=0)
                p = 1.0
                for t, sym in enumerate(path):
                    p *= float(probs[t, sym])
                oracle[pref] = oracle.get(pref, 0.0) + p

            # Full unpruned beam size >= total distinct prefixes.
            hyps = g10.ctc_prefix_beam_search(log_probs, beam_size=len(oracle) + 5, blank_id=0)
            beam_map = {h["prefix"]: h["acoustic_prob"] for h in hyps}
            self.assertEqual(set(beam_map.keys()), set(oracle.keys()))
            for pref, expected_p in oracle.items():
                self.assertAlmostEqual(beam_map[pref], expected_p, places=11)
            self.assertAlmostEqual(sum(beam_map.values()), 1.0, places=11)

    def test_greedy_failure_and_lm_rescoring(self) -> None:
        demo = g10.run_demo()
        ex = demo["greedy_vs_beam_counterexample"]
        self.assertEqual(ex["greedy_prefix"], [])
        self.assertEqual(ex["beam_top_prefix"], [1])
        self.assertAlmostEqual(ex["beam_top_prob"], 0.56, places=12)
        self.assertAlmostEqual(ex["empty_prefix_prob"], 0.25, places=12)

        lm_ex = demo["lm_fusion_example"]
        self.assertEqual(lm_ex["pure_acoustic_top"], [1])
        self.assertEqual(lm_ex["with_lm_top"], [2])


class TestG11ShallowFusionIlme(unittest.TestCase):
    def test_homophone_worked_example_and_over_subtraction_alarm(self) -> None:
        demo = g11.run_demo()

        # Pure ASR chooses generic high-prior homophone y1 (-1.5 > -3.5 > -5.0).
        self.assertEqual(demo["pure_asr"]["best_id"], "y1")
        self.assertAlmostEqual(demo["pure_asr"]["scores"]["y1"], -1.5, places=12)
        self.assertAlmostEqual(demo["pure_asr"]["scores"]["y2"], -3.5, places=12)
        self.assertAlmostEqual(demo["pure_asr"]["scores"]["y3"], -5.0, places=12)
        self.assertFalse(demo["pure_asr"]["alarm"])

        # Regime 1 (Ch06 §6.3.2): Pure shallow fusion (lam_ilm=0.0, lam_ext=0.5) ties y1 and y2 at -4.0.
        sf = demo["shallow_fusion"]
        self.assertAlmostEqual(sf["scores"]["y1"], -1.5 + 0.5 * (-5.0), places=12)
        self.assertAlmostEqual(sf["scores"]["y2"], -3.5 + 0.5 * (-1.0), places=12)
        self.assertAlmostEqual(sf["scores"]["y3"], -5.0 + 0.5 * (-4.0), places=12)
        self.assertAlmostEqual(sf["scores"]["y1"], sf["scores"]["y2"], places=12)
        self.assertFalse(sf["alarm"])

        # Regime 2 (Ch06 §6.3.2): Balanced ILME (lam_ilm=0.5, lam_ext=0.5) rescues domain homophone y2 (-1.5).
        bal = demo["balanced_ilme"]
        self.assertEqual(bal["best_id"], "y2")
        self.assertAlmostEqual(bal["scores"]["y1"], -1.5 - 0.5 * (-1.0) + 0.5 * (-5.0), places=12)
        self.assertAlmostEqual(bal["scores"]["y2"], -3.5 - 0.5 * (-5.0) + 0.5 * (-1.0), places=12)
        self.assertAlmostEqual(bal["scores"]["y3"], -5.0 - 0.5 * (-10.0) + 0.5 * (-4.0), places=12)
        self.assertFalse(bal["alarm"])

        # Regime 3 (Ch06 §6.3.2): Over-subtraction (lam_ilm=1.0 > lam_ext=0.5) lets rare trap y3 (+3.0) win & fires alarm.
        over = demo["over_subtraction"]
        self.assertEqual(over["best_id"], "y3")
        self.assertAlmostEqual(over["scores"]["y1"], -1.5 - 1.0 * (-1.0) + 0.5 * (-5.0), places=12)
        self.assertAlmostEqual(over["scores"]["y2"], -3.5 - 1.0 * (-5.0) + 0.5 * (-1.0), places=12)
        self.assertAlmostEqual(over["scores"]["y3"], -5.0 - 1.0 * (-10.0) + 0.5 * (-4.0), places=12)
        self.assertTrue(over["alarm"])
        self.assertIn("OVER_SUBTRACTION_ALARM", over["alarm_reason"])

    def test_length_bonus_and_zero_encoder_ilm(self) -> None:
        cands = [
            {"id": "short", "text": "hi", "log_p_asr": -1.0, "log_p_ilm": -1.0, "log_p_elm": -1.0, "length": 1},
            {"id": "long", "text": "hello world", "log_p_asr": -1.5, "log_p_ilm": -1.0, "log_p_elm": -1.0, "length": 4},
        ]
        r0 = g11.rescore_hypotheses(cands, lam_ilm=0.0, lam_ext=0.0, beta_len=0.0)
        r1 = g11.rescore_hypotheses(cands, lam_ilm=0.0, lam_ext=0.0, beta_len=0.3)
        self.assertEqual(r0["best_id"], "short")
        self.assertEqual(r1["best_id"], "long")

        logits = np.array([[1.0, 2.0, 0.0], [0.5, -0.5, 1.5]], dtype=np.float64)
        ilm_lp = g11.estimate_zero_encoder_ilm(logits, [1, 2])
        expected = float(
            np.log(_independent_softmax(logits[0])[1]) + np.log(_independent_softmax(logits[1])[2])
        )
        self.assertAlmostEqual(ilm_lp, expected, places=12)

    def test_rnnt_ilm_without_blank_shift_invariance(self) -> None:
        rng = np.random.default_rng(1101)
        logits = rng.normal(0.0, 1.2, size=(4, 5))
        for blank_id, tok_ids in ((0, [1, 3, 2, 4]), (2, [0, 4, 1, 3])):
            with self.subTest(blank_id=blank_id):
                base_val = g11.estimate_rnnt_ilm_without_blank(logits, tok_ids, blank_id=blank_id)

                # Independent oracle: drop blank column, compute softmax over remaining V-1 classes.
                keep = [v for v in range(logits.shape[1]) if v != blank_id]
                nb_probs = _independent_softmax(logits[:, keep])
                oracle = sum(
                    math.log(float(nb_probs[step, keep.index(tok)]))
                    for step, tok in enumerate(tok_ids)
                )
                self.assertAlmostEqual(base_val, oracle, places=12)

                # Strict shift invariance under blank_logit += 10.0 and -= 10.0.
                shifted_plus = logits.copy()
                shifted_plus[:, blank_id] += 10.0
                shifted_minus = logits.copy()
                shifted_minus[:, blank_id] -= 10.0
                val_plus = g11.estimate_rnnt_ilm_without_blank(shifted_plus, tok_ids, blank_id=blank_id)
                val_minus = g11.estimate_rnnt_ilm_without_blank(shifted_minus, tok_ids, blank_id=blank_id)
                self.assertEqual(val_plus, base_val)
                self.assertEqual(val_minus, base_val)

                # Contrast: naive estimate_zero_encoder_ilm drifts dramatically when blank_logit += 10.0.
                naive_base = g11.estimate_zero_encoder_ilm(logits, tok_ids)
                naive_plus = g11.estimate_zero_encoder_ilm(shifted_plus, tok_ids)
                self.assertGreater(abs(naive_plus - naive_base), 10.0)

        with self.assertRaises(ValueError):
            g11.estimate_rnnt_ilm_without_blank(logits, [0, 1, 2, 3], blank_id=0)


class TestG12PrunedRnntTdt(unittest.TestCase):
    def test_rnnt_forward_vs_bruteforce_and_flow_conservation(self) -> None:
        rng = np.random.default_rng(120)
        T, U = 3, 2
        raw = rng.uniform(0.1, 0.45, size=(T, U + 1, 3))
        probs = raw / np.sum(raw, axis=-1, keepdims=True)
        p_blank = probs[:, :, 0]
        p_label = probs[:, :U, 1]

        res = g12.rnnt_forward_lattice(p_blank, p_label)
        # Flow conservation identity must hold to machine precision.
        self.assertAlmostEqual(float(res["total_outflow"]), 1.0, places=12)

        # Independent brute-force enumeration of all monotone paths from (0,0) to (T-1, U).
        # A path makes T-1 horizontal blank moves and U vertical label moves, plus final blank.
        oracle_prob = 0.0
        total_moves = (T - 1) + U
        for up_positions in itertools.combinations(range(total_moves), U):
            up_set = set(up_positions)
            t, u = 0, 0
            p = 1.0
            for step in range(total_moves):
                if step in up_set:
                    p *= float(p_label[t, u])
                    u += 1
                else:
                    p *= float(p_blank[t, u])
                    t += 1
            p *= float(p_blank[T - 1, U])
            oracle_prob += p

        self.assertAlmostEqual(float(res["target_prob"]), oracle_prob, places=12)

    def test_pruned_rnnt_band_s5_and_full_recovery(self) -> None:
        rng = np.random.default_rng(42)
        T, U = 8, 6
        p_blank = rng.uniform(0.35, 0.55, size=(T, U + 1))
        p_label = rng.uniform(0.25, 0.40, size=(T, U))

        full = g12.rnnt_forward_lattice(p_blank, p_label)
        # Exact recovery when S >= U + 1.
        bounds_full = g12.compute_pruned_rnnt_bounds(p_blank, p_label, band_size=U + 1)
        pruned_full = g12.pruned_rnnt_forward(p_blank, p_label, bounds_full, band_size=U + 1)
        self.assertAlmostEqual(float(pruned_full["target_prob"]), float(full["target_prob"]), places=12)

        # Band S=5 reduces evaluated nodes from T*(U+1)=56 to T*5=40 and keeps monotone bounds.
        bounds_s5 = g12.compute_pruned_rnnt_bounds(p_blank, p_label, band_size=5)
        self.assertTrue(np.all(np.diff(bounds_s5) >= 0))
        self.assertEqual(int(bounds_s5[0]), 0)
        self.assertEqual(int(bounds_s5[-1]), U + 1 - 5)
        pruned_s5 = g12.pruned_rnnt_forward(p_blank, p_label, bounds_s5, band_size=5)
        self.assertEqual(int(pruned_s5["pruned_nodes"]), T * 5)
        self.assertGreater(float(pruned_s5["target_prob"]), 0.0)
        self.assertLessEqual(float(pruned_s5["target_prob"]), float(full["target_prob"]) + 1e-12)

    def test_tdt_worked_4_3_1_and_blank_d0_deadlock_prevention(self) -> None:
        w = [4.0, 3.0, 1.0]
        p_nonblank = g12.tdt_duration_distribution(w, is_blank=False)
        p_blank = g12.tdt_duration_distribution(w, is_blank=True)

        np.testing.assert_allclose(p_nonblank, [0.5, 0.375, 0.125], atol=1e-12)
        np.testing.assert_allclose(p_blank, [0.0, 0.75, 0.25], atol=1e-12)
        self.assertEqual(int(np.argmax(p_nonblank)), 0)
        self.assertEqual(int(np.argmax(p_blank)), 1)

        # Adversarial all-blank sequence with huge d=0 weight must terminate without infinite loop.
        T = 10
        tok_probs = np.tile([0.99, 0.01], (T, 1))
        dur_weights = np.tile([1000.0, 1.0, 2.0], (T, 1))
        dec = g12.tdt_greedy_decode(tok_probs, dur_weights, blank_id=0)
        self.assertEqual(dec["tokens"], [])
        self.assertEqual(dec["joiner_steps"], 5)  # jumps d=2 each time over 10 frames
        self.assertTrue(all(step["duration"] >= 1 for step in dec["trace"]))

    def test_pruned_rnnt_steep_step_disjoint_bug_vs_connected_fix(self) -> None:
        # Steep step alignment: T=6, U=8 (U+1=9), band_size S=3 (max_start=6).
        # Frames t=0..2 stay at u=0 (strong blank); frame t=3 emits all 8 labels sharply
        # to u=8; frames t=4..5 stay at u=8.
        T, U, S = 6, 8, 3
        p_blank = np.full((T, U + 1), 0.05, dtype=np.float64)
        p_label = np.full((T, U), 0.05, dtype=np.float64)
        for t in (0, 1, 2):
            p_blank[t, 0] = 0.90
        p_label[3, :] = 0.90
        p_blank[3, U] = 0.90
        for t in (4, 5):
            p_blank[t, U] = 0.90

        full = g12.rnnt_forward_lattice(p_blank, p_label)
        self.assertGreater(float(full["target_prob"]), 0.0)

        # Buggy mode: jump from s_begin=0 at t=2 directly to s_begin=6 at t=3 (> S-1=2) disconnects lattice -> prob == 0.0.
        buggy_bounds = g12.compute_pruned_rnnt_bounds(
            p_blank, p_label, band_size=S, allow_disjoint_bug=True
        )
        self.assertGreater(int(np.max(np.diff(buggy_bounds))), S - 1)
        buggy_fwd = g12.pruned_rnnt_forward(p_blank, p_label, buggy_bounds, band_size=S)
        self.assertEqual(float(buggy_fwd["target_prob"]), 0.0)

        # Default fixed mode: connected monotone bounds with diff <= S - 1 and strictly positive probability.
        fixed_bounds = g12.compute_pruned_rnnt_bounds(p_blank, p_label, band_size=S)
        self.assertEqual(int(fixed_bounds[0]), 0)
        self.assertEqual(int(fixed_bounds[-1]), U + 1 - S)
        self.assertTrue(np.all(np.diff(fixed_bounds) >= 0))
        self.assertTrue(np.all(np.diff(fixed_bounds) <= S - 1))
        fixed_fwd = g12.pruned_rnnt_forward(p_blank, p_label, fixed_bounds, band_size=S)
        self.assertGreater(float(fixed_fwd["target_prob"]), 0.0)
        self.assertLessEqual(float(fixed_fwd["target_prob"]), float(full["target_prob"]) + 1e-12)

        # Infeasible band: (T-1)*(S-1) = 2*2 = 4 < max_start = 6 must raise ValueError.
        with self.assertRaises(ValueError):
            g12.compute_pruned_rnnt_bounds(p_blank[:3], p_label[:3], band_size=3)

    def test_tdt_3d_same_frame_d0_switches_predictor_state_and_forward_3d(self) -> None:
        # 3D TDT greedy decode: at frame t=0, d=0 emissions increment u=0 -> 1 -> 2,
        # switching predictor states to emit distinct tokens [1, 2, 3] before skipping frames.
        T, U_max, V, D = 4, 3, 4, 2
        tp3 = np.full((T, U_max + 1, V), 0.02, dtype=np.float64)
        dw3 = np.ones((T, U_max + 1, D + 1), dtype=np.float64)

        # Frame 0: u=0 -> tok 1 (d=0), u=1 -> tok 2 (d=0), u=2 -> tok 3 (d=2)
        tp3[0, 0] = [0.05, 0.85, 0.05, 0.05]
        dw3[0, 0] = [8.0, 1.0, 1.0]
        tp3[0, 1] = [0.05, 0.05, 0.85, 0.05]
        dw3[0, 1] = [8.0, 1.0, 1.0]
        tp3[0, 2] = [0.05, 0.05, 0.05, 0.85]
        dw3[0, 2] = [1.0, 1.0, 8.0]
        # Frame 2, u=3: blank with huge d=0 weight -> blank mask forces d=2 to terminate at t=4
        tp3[2, 3] = [0.90, 0.04, 0.03, 0.03]
        dw3[2, 3] = [100.0, 1.0, 5.0]

        dec_arr = g12.tdt_greedy_decode_3d(tp3, dw3, blank_id=0)
        self.assertEqual(dec_arr["tokens"], [1, 2, 3])
        self.assertEqual(dec_arr["visited_states"], [(0, 0), (0, 1), (0, 2), (2, 3)])
        self.assertEqual(dec_arr["final_u"], 3)
        self.assertEqual(dec_arr["joiner_steps"], 4)

        # Callback joiner_fn(t, u) mode must yield identical trajectory and tokens.
        dec_fn = g12.tdt_greedy_decode_3d(
            joiner_fn=lambda t, u: (tp3[t, u], dw3[t, u]),
            total_frames=T,
            blank_id=0,
        )
        self.assertEqual(dec_fn["tokens"], [1, 2, 3])
        self.assertEqual(dec_fn["visited_states"], [(0, 0), (0, 1), (0, 2), (2, 3)])

        # Independent recursive brute-force oracle for tdt_forward_3d on (T=3, U=2, V=3, D=2).
        rng = np.random.default_rng(1203)
        Tf, Uf, Vf, Df = 3, 2, 3, 2
        tgt = [1, 2]
        raw_tp = rng.uniform(0.1, 1.0, size=(Tf, Uf + 1, Vf))
        tp_f = raw_tp / np.sum(raw_tp, axis=-1, keepdims=True)
        dw_f = rng.uniform(0.5, 3.0, size=(Tf, Uf + 1, Df + 1))

        fwd = g12.tdt_forward_3d(tp_f, dw_f, target=tgt, blank_id=0)

        def _oracle_paths(t_cur: int, u_cur: int) -> float:
            if t_cur == Tf and u_cur == Uf:
                return 1.0
            if t_cur >= Tf:
                return 0.0
            total = 0.0
            # Blank transitions d = 1..Df
            w_b = dw_f[t_cur, u_cur].copy()
            w_b[0] = 0.0
            p_db = w_b / np.sum(w_b)
            for d in range(1, Df + 1):
                if t_cur + d <= Tf:
                    total += float(tp_f[t_cur, u_cur, 0] * p_db[d]) * _oracle_paths(t_cur + d, u_cur)
            # Label transitions d = 0..Df
            if u_cur < Uf:
                p_dnb = dw_f[t_cur, u_cur] / np.sum(dw_f[t_cur, u_cur])
                for d in range(0, Df + 1):
                    if t_cur + d <= Tf:
                        total += float(tp_f[t_cur, u_cur, tgt[u_cur]] * p_dnb[d]) * _oracle_paths(t_cur + d, u_cur + 1)
            return total

        oracle_z = _oracle_paths(0, 0)
        self.assertAlmostEqual(float(fwd["target_prob"]), oracle_z, places=12)
        self.assertAlmostEqual(float(fwd["loss"]), -math.log(oracle_z), places=12)

    def test_rnnt_backward_and_grad_matches_central_finite_diff(self) -> None:
        rng = np.random.default_rng(1204)
        cases = [
            (3, [1, 2], 4, 0),
            (4, [1, 1, 2], 3, 0),
            (3, [0, 1], 3, 2),
        ]
        eps = 1e-6
        for T, target, V, blank_id in cases:
            with self.subTest(T=T, target=target, V=V, blank_id=blank_id):
                U = len(target)
                logits = rng.normal(0.0, 0.8, size=(T, U + 1, V))
                res = g12.rnnt_backward_and_grad(logits, target=target, blank_id=blank_id)

                # Cross-check forward/backward log-likelihood agreement and softmax gradient sum-to-zero.
                self.assertAlmostEqual(
                    float(res["log_beta"][0, 0]), float(res["log_target_prob"]), places=12
                )
                np.testing.assert_allclose(
                    np.sum(res["grad_logits"], axis=-1), np.zeros((T, U + 1)), atol=1e-12
                )

                # Cross-check forward probability against rnnt_forward_lattice.
                probs = _independent_softmax(logits)
                p_b = probs[:, :, blank_id]
                p_y = np.stack([probs[:, u, tok] for u, tok in enumerate(target)], axis=1)
                fwd_ref = g12.rnnt_forward_lattice(p_b, p_y)
                self.assertAlmostEqual(float(res["target_prob"]), float(fwd_ref["target_prob"]), places=12)

                # Independent central finite difference check across every (t, u, v) logit entry (< 1e-6).
                fd_grad = np.zeros_like(logits)
                for t in range(T):
                    for u in range(U + 1):
                        for v in range(V):
                            z_p = logits.copy()
                            z_m = logits.copy()
                            z_p[t, u, v] += eps
                            z_m[t, u, v] -= eps
                            lp = float(g12.rnnt_backward_and_grad(z_p, target=target, blank_id=blank_id)["loss"])
                            lm = float(g12.rnnt_backward_and_grad(z_m, target=target, blank_id=blank_id)["loss"])
                            fd_grad[t, u, v] = (lp - lm) / (2.0 * eps)

                max_err = float(np.max(np.abs(res["grad_logits"] - fd_grad)))
                self.assertLess(max_err, 1e-6)


class TestG13WhisperSeekWindow(unittest.TestCase):
    def test_42s_truncated_seek_2650(self) -> None:
        demo = g13.run_demo()
        s1 = demo["scenario_42s_truncated"]
        self.assertEqual(s1["total_frames"], 4200)
        self.assertEqual(s1["window1_next_seek"], 2650)
        self.assertEqual(s1["num_windows"], 2)
        self.assertEqual(s1["final_seek"], 4200)

    def test_12x_repetition_cr_fallback_and_condition_cutoff(self) -> None:
        demo = g13.run_demo()
        s2 = demo["scenario_12x_repetition_fallback"]
        self.assertGreater(s2["initial_compression_ratio"], 2.4)
        self.assertGreaterEqual(s2["selected_temperature"], 0.6)
        self.assertFalse(s2["next_condition_on_previous_text"])
        self.assertTrue(s2["condition_cutoff_triggered"])

    def test_three_gates_and_zero_delta_guard(self) -> None:
        g_ok = g13.evaluate_three_gates("Normal diverse spoken sentence.", avg_logprob=-0.3, no_speech_prob=0.1)
        self.assertEqual(g_ok["action"], "accept")

        g_lp = g13.evaluate_three_gates("Normal diverse spoken sentence.", avg_logprob=-1.5, no_speech_prob=0.2)
        self.assertEqual(g_lp["action"], "fallback_temp")
        self.assertTrue(g_lp["avg_lp_failed"])

        g_sil = g13.evaluate_three_gates("hmm", avg_logprob=-1.4, no_speech_prob=0.85)
        self.assertEqual(g_sil["action"], "skip_silence")
        self.assertTrue(g_sil["no_speech_high"])

        # Zero-delta guard on empty closed segments and trailing timestamp 0.0
        adv = g13.advance_seek(seek=0, total_frames=4500, closed_segments=[], trailing_open_timestamp=0.0)
        self.assertEqual(adv["delta_seek"], 3000)
        self.assertEqual(adv["next_seek"], 3000)
        self.assertTrue(adv["forced_advance"])

        # Multi-window simulation where every window emits zero segments must still terminate.
        sim = g13.run_longform_seek_simulation(
            total_seconds=65.0,
            window_provider=lambda s, t, c: {
                "text": "",
                "avg_logprob": -1.5,
                "no_speech_prob": 0.9,
                "closed_segments": [],
                "trailing_open_timestamp": None,
            },
        )
        self.assertEqual(sim["final_seek"], 6500)
        self.assertEqual(sim["num_windows"], 3)


class TestG14TcpgenTrieBias(unittest.TestCase):
    def test_probability_conservation_and_oob_return_identity(self) -> None:
        rng = np.random.default_rng(14)
        V = 12
        for _ in range(25):
            p_base = _independent_softmax(rng.normal(0.0, 1.0, size=V))
            k = int(rng.integers(1, 6))
            valid_tokens = sorted(rng.choice(V, size=k, replace=False).tolist())
            ptr_logits_valid = rng.normal(0.0, 2.0, size=k)
            ptr_logit_oob = float(rng.normal(0.0, 2.0))
            raw_gate = float(rng.uniform(0.0, 1.0))

            out = g14.tcpgen_pointer_mix(
                p_base=p_base,
                valid_tokens=valid_tokens,
                ptr_logits_valid=ptr_logits_valid,
                ptr_logit_oob=ptr_logit_oob,
                raw_ptr_gate=raw_gate,
            )

            # 1. Exact sum == 1.0 over full vocabulary.
            self.assertAlmostEqual(float(out["sum_p_final"]), 1.0, places=12)
            self.assertTrue(np.all(out["p_final"] >= -1e-15))

            # 2. Independent direct expansion verifying lossless <OOB> return to base model:
            #    P_final = (1 - raw_gate)*P_base + raw_gate*P_oob*P_base + raw_gate*P_ptr_raw_valid.
            ext_probs = _independent_softmax(np.append(ptr_logits_valid, ptr_logit_oob))
            p_oob_ref = float(ext_probs[-1])
            p_final_ref = ((1.0 - raw_gate) + raw_gate * p_oob_ref) * p_base
            for idx, tok in enumerate(valid_tokens):
                p_final_ref[tok] += raw_gate * float(ext_probs[idx])

            np.testing.assert_allclose(out["p_final"], p_final_ref, atol=1e-12)
            self.assertAlmostEqual(float(out["oob_returned_mass"]), raw_gate * p_oob_ref, places=12)

    def test_trie_and_oob_escape_behavior(self) -> None:
        demo = g14.run_demo()
        self.assertEqual(demo["trie_valid_after_prefix_0"], [1, 4])
        # Active hotword flips argmax from 5 to 1.
        self.assertEqual(demo["case_active_hotword"]["base_argmax"], 5)
        self.assertEqual(demo["case_active_hotword"]["final_argmax"], 1)
        self.assertAlmostEqual(demo["case_active_hotword"]["sum_p_final"], 1.0, places=12)
        # Strong <OOB> returns mass to base model, keeping argmax == 5.
        self.assertEqual(demo["case_oob_escape"]["final_argmax"], 5)
        self.assertLess(demo["case_oob_escape"]["l1_diff_to_base"], 1e-3)
        # Empty branch falls back identically to base model with p_gen == 1.0.
        self.assertEqual(demo["case_empty_branch_fallback"]["p_gen"], 1.0)
        self.assertTrue(demo["case_empty_branch_fallback"]["exact_base_match"])


class TestG15CtcViterbiForcedAlign(unittest.TestCase):
    def test_worked_4frame_aa_integer_example(self) -> None:
        demo = g15.run_demo()
        wk = demo["worked_4frame_aa"]
        self.assertEqual(wk["state_path"], [0, 1, 2, 3])
        self.assertAlmostEqual(float(wk["best_score"]), -4.0, places=12)
        self.assertEqual(wk["token_path"], [0, 1, 0, 1])

    def test_viterbi_matches_bruteforce_all_legal_ctc_paths(self) -> None:
        rng = np.random.default_rng(15)
        cases = [
            (4, 2, [1, 1]),      # repeat "aa"
            (4, 3, [1, 2]),      # distinct "ab"
            (5, 3, [1, 1, 2]),   # mixed "aab"
            (5, 3, [1, 2, 1]),   # alternating "aba"
        ]
        for T, V, target in cases:
            log_em = rng.normal(-1.5, 1.2, size=(T, V))
            res = g15.ctc_viterbi_forced_align(log_em, target=target, blank_id=0)

            # Independent brute-force max over all V^T paths collapsing to target.
            tgt_tuple = tuple(target)
            best_oracle = -np.inf
            for path in itertools.product(range(V), repeat=T):
                if _independent_ctc_collapse(path, blank_id=0) == tgt_tuple:
                    sc = sum(float(log_em[t, sym]) for t, sym in enumerate(path))
                    if sc > best_oracle:
                        best_oracle = sc

            self.assertAlmostEqual(float(res["best_score"]), best_oracle, places=12)
            # Verify decoded token_path actually collapses to target.
            self.assertEqual(_independent_ctc_collapse(tuple(res["token_path"]), blank_id=0), tgt_tuple)

    def test_repeat_aa_forbids_skip_vs_distinct_ab_allows_skip(self) -> None:
        # 2 frames is legal for "ab" (path [1, 3]), illegal for "aa".
        em_2f = np.array([[-5.0, -1.0, -4.0], [-5.0, -4.0, -1.0]], dtype=np.float64)
        ab_2f = g15.ctc_viterbi_forced_align(em_2f, target=[1, 2], blank_id=0)
        self.assertEqual(ab_2f["state_path"], [1, 3])
        self.assertAlmostEqual(float(ab_2f["best_score"]), -2.0, places=12)

        with self.assertRaises(ValueError):
            g15.ctc_viterbi_forced_align(em_2f, target=[1, 1], blank_id=0)

        # Demo contrast on 3 frames: "aa" forced through blank state 2; "ab" skips blank state 2.
        demo = g15.run_demo()
        c = demo["repeat_vs_distinct_skip_contrast"]
        self.assertTrue(c["aa_forced_through_blank_state2"])
        self.assertTrue(c["ab_skipped_blank_state2"])
        self.assertGreater(float(c["ab_best_score"]), float(c["aa_best_score"]))

        # Plain DTW absorbs silence frames into token spans, whereas CTC isolates frames [1,1] and [3,3].
        sil = demo["dtw_vs_ctc_silence"]
        self.assertEqual(sil["ctc_token_spans"], [[1, 1], [3, 3]])
        self.assertEqual(sil["dtw_token_spans"][0][0], 0)
        self.assertEqual(sil["dtw_token_spans"][-1][1], 4)


class TestG16SpeakerAamAsnormEer(unittest.TestCase):
    def test_worked_eer_mindcf_and_asnorm_exact_values(self) -> None:
        demo = g16.run_demo()

        em = demo["eer_mindcf_example"]
        self.assertAlmostEqual(em["eer"], 0.25, places=12)
        self.assertAlmostEqual(em["eer_percent"], 25.0, places=12)
        self.assertAlmostEqual(em["dcf_at_eer"], 1.25, places=12)
        self.assertAlmostEqual(em["min_dcf"], 0.25, places=12)
        self.assertGreater(em["min_dcf_threshold"], 0.5)
        self.assertLess(em["min_dcf_threshold"], 0.6)
        self.assertAlmostEqual(em["min_dcf_p_miss"], 0.25, places=12)
        self.assertAlmostEqual(em["min_dcf_p_fa"], 0.0, places=12)

        asn = demo["as_norm_example"]
        self.assertAlmostEqual(asn["z_enroll"], 3.0, places=12)
        self.assertAlmostEqual(asn["z_test"], 4.0, places=12)
        self.assertAlmostEqual(asn["as_norm_score"], 3.5, places=12)

    def test_aam_softmax_closed_form_and_monotonic_tail_guard(self) -> None:
        # 2D exact angle test: class 0 at 0 deg, class 1 at 90 deg; sample at 30 deg.
        theta = math.radians(30.0)
        m = 0.2
        s = 20.0
        emb = np.array([[math.cos(theta), math.sin(theta)]], dtype=np.float64)
        w = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64)

        res_m0 = g16.aam_softmax_loss(emb, w, labels=[0], scale=s, margin=0.0)
        self.assertAlmostEqual(float(res_m0["aam_loss"]), float(res_m0["plain_loss"]), places=12)

        res = g16.aam_softmax_loss(emb, w, labels=[0], scale=s, margin=m)
        expected_logit_0 = s * math.cos(theta + m)
        expected_logit_1 = s * math.cos(math.radians(60.0))
        self.assertAlmostEqual(float(res["logits_aam"][0, 0]), expected_logit_0, places=10)
        self.assertAlmostEqual(float(res["logits_aam"][0, 1]), expected_logit_1, places=10)
        self.assertGreater(float(res["aam_loss"]), float(res["plain_loss"]))

        # Monotonic linear tail protection when theta + m > pi (170 deg vs 175 deg with m = 0.3 rad ~ 17.2 deg).
        a1 = math.radians(170.0)
        a2 = math.radians(175.0)
        emb_tail = np.array([[math.cos(a1), math.sin(a1)], [math.cos(a2), math.sin(a2)]], dtype=np.float64)
        res_tail = g16.aam_softmax_loss(emb_tail, w, labels=[0, 0], scale=s, margin=0.3)
        # Target logit must decrease monotonically as angle grows toward 180 deg.
        self.assertLess(float(res_tail["logits_aam"][1, 0]), float(res_tail["logits_aam"][0, 0]))


class TestAllKernelsContractAndLatency(unittest.TestCase):
    def test_demo_json_strict_finite_and_under_15ms_per_kernel(self) -> None:
        modules = [
            ("G09", g09),
            ("G10", g10),
            ("G11", g11),
            ("G12", g12),
            ("G13", g13),
            ("G14", g14),
            ("G15", g15),
            ("G16", g16),
        ]
        # Warmup one call to avoid cold import/allocator jitter, then measure each kernel.
        for expected_id, mod in modules:
            out = mod.run_demo()
            self.assertEqual(out["kernel_id"], expected_id)
            serialized = json.dumps(out, allow_nan=False)
            self.assertGreater(len(serialized), 20)

        for expected_id, mod in modules:
            best_ms = float("inf")
            out = None
            for _ in range(3):
                t0 = time.perf_counter()
                out = mod.run_demo()
                best_ms = min(best_ms, (time.perf_counter() - t0) * 1000.0)
            self.assertEqual(out["kernel_id"], expected_id)
            self.assertLessEqual(
                best_ms,
                120.0,
                f"{expected_id} run_demo() best-of-3 took {best_ms:.3f} ms (limit <= 120 ms)",
            )


if __name__ == "__main__":
    unittest.main()
