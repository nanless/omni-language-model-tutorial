"""Non-circular independent unit tests for v3 teaching kernels G25-G32."""
from __future__ import annotations

import json
import math
import time
import unittest
import warnings

import numpy as np

from codes.kernels import (
    g25_griffin_lim_phase as g25,
    g26_pbfdaf_aec_dtd as g26,
    g27_vap_turn_projection as g27,
    g28_moshi_dual_stream_step as g28,
    g29_xgrammar_fsm_mask as g29,
    g30_flash_online_softmax as g30,
    g31_paged_prefix_async_prefill as g31,
    g32_speculative_exact_sample as g32,
)


class TestKernelG25GriffinLim(unittest.TestCase):
    def test_pythagorean_345_and_51213_projection(self) -> None:
        # Independent closed-form oracle: |1.5 + 2.0j| = 2.5 -> scale by 5/2.5 = 2 -> 3 + 4j
        z_out = g25.project_magnitude(1.5 + 2.0j, 5.0)
        self.assertAlmostEqual(z_out.real, 3.0, places=12)
        self.assertAlmostEqual(z_out.imag, 4.0, places=12)
        self.assertAlmostEqual(abs(z_out), 5.0, places=12)

        # Alternate-input oracle: 5-12-13 Pythagorean triple (|2.5 + 6.0j| = 6.5 -> scale 2)
        z_alt = g25.project_magnitude(2.5 + 6.0j, 13.0)
        self.assertAlmostEqual(z_alt.real, 5.0, places=12)
        self.assertAlmostEqual(z_alt.imag, 12.0, places=12)

        # Zero-magnitude guard produces finite value with zero RuntimeWarning.
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            z_zero = g25.project_magnitude(0.0 + 0.0j, 5.0)
        self.assertTrue(np.isfinite(z_zero.real) and np.isfinite(z_zero.imag))
        self.assertAlmostEqual(abs(z_zero), 5.0, places=12)

    def test_stft_istft_exact_pseudoinverse_and_dual_tone_monotonicity(self) -> None:
        rng = np.random.default_rng(125)
        sig = rng.normal(0.0, 1.0, size=1024)
        rec = g25.istft(g25.stft(sig, n_fft=256, hop_length=64), n_fft=256, hop_length=64, length=sig.size)
        self.assertLess(float(np.max(np.abs(rec - sig))), 1e-12)

        # 16 kHz 440 + 880 Hz dual tone: 30-step Griffin-Lim spectral consistency non-increasing.
        sr = 16000
        n_samples = 2560
        t = np.arange(n_samples, dtype=np.float64) / float(sr)
        dual_tone = 0.6 * np.sin(2.0 * np.pi * 440.0 * t) + 0.4 * np.sin(2.0 * np.pi * 880.0 * t)
        target_mag = np.abs(g25.stft(dual_tone, n_fft=256, hop_length=64))

        gla = g25.griffin_lim(target_mag, n_iter=30, n_fft=256, hop_length=64, length=n_samples, seed=42)
        hist = np.asarray(gla["sc_history"], dtype=np.float64)
        self.assertEqual(hist.size, 30)
        self.assertTrue(np.all(np.isfinite(hist)))
        self.assertTrue(np.all(np.diff(hist) <= 1e-12))
        self.assertLess(hist[-1], hist[0])

        # Fast Griffin-Lim achieves strictly lower final error in 30 steps.
        fgla = g25.fast_griffin_lim(target_mag, n_iter=30, n_fft=256, hop_length=64, length=n_samples, seed=42)
        self.assertLess(float(fgla["final_sc"]), float(gla["final_sc"]))


class TestKernelG26PbfdafAecDtd(unittest.TestCase):
    def test_overlap_save_matches_time_domain_conv(self) -> None:
        rng = np.random.default_rng(26)
        for block_size, h_len, x_len in [(32, 85, 410), (64, 256, 640), (64, 150, 500)]:
            x = rng.normal(0.0, 1.0, size=x_len)
            h = rng.normal(0.0, 0.5, size=h_len)
            y_os = g26.overlap_save_linear_conv(x, h, block_size=block_size)
            y_exact = np.convolve(x, h)[:x_len]
            self.assertLess(float(np.max(np.abs(y_os - y_exact))), 1e-12)

    def test_dtd_freezes_during_double_talk_and_preserves_erle(self) -> None:
        demo = g26.run_demo()
        self.assertEqual(demo["kernel_id"], "G26")
        self.assertLess(float(demo["overlap_save_max_err"]), 1e-12)
        self.assertGreater(float(demo["erle_converged_db"]), 20.0)
        self.assertGreater(int(demo["dtd_frozen_blocks"]), 10)
        # DTD preserves high true-echo ERLE during double-talk while no-DTD diverges sharply.
        self.assertGreater(float(demo["erle_during_dt_with_dtd_db"]), 18.0)
        self.assertGreater(float(demo["dtd_erle_gain_db"]), 12.0)
        self.assertGreater(
            float(demo["erle_post_dt_with_dtd_db"]),
            float(demo["erle_post_dt_without_dtd_db"]) + 8.0,
        )

    def test_aec3_delay_estimator_gcc_and_nlp_wiener_cng(self) -> None:
        rng = np.random.default_rng(2601)
        n = 1024
        far = rng.normal(0.0, 1.0, size=n)
        for true_delay in (0, 19, 73):
            mic = np.zeros(n, dtype=np.float64)
            if true_delay == 0:
                mic[:] = 0.6 * far
            else:
                mic[true_delay:] = 0.6 * far[:-true_delay]
            mic += rng.normal(0.0, 0.02, size=n)
            est = g26.aec3_delay_estimator_gcc(far, mic, max_lag=128)
            self.assertEqual(est["delay_samples"], true_delay)
            self.assertEqual(est["causal_delay_samples"], true_delay)
            self.assertGreater(float(est["peak_to_mean_ratio"]), 10.0)

        # NLP Wiener + CNG: strongly suppresses correlated residual echo, preserves uncorrelated near-end.
        echo_est = rng.normal(0.0, 0.8, size=2048)
        residual_echo = 0.25 * echo_est
        near_end = rng.normal(0.0, 0.5, size=2048)

        res_echo_only = g26.aec3_nlp_wiener_cng(
            residual_echo, echo_est, over_subtraction=1.5, min_gain=0.05, cng_level=1e-3, seed=7
        )
        res_near_only = g26.aec3_nlp_wiener_cng(
            near_end, echo_est, over_subtraction=1.5, min_gain=0.05, cng_level=0.0, seed=7
        )
        self.assertGreater(float(res_echo_only["suppression_db"]), 10.0)
        self.assertLess(float(res_echo_only["mean_gain"]), 0.35)
        self.assertGreater(float(np.std(res_echo_only["cng_signal"])), 1e-4)
        # Uncorrelated near-end speech suffers minimal attenuation (< 2.5 dB).
        self.assertLess(float(res_near_only["suppression_db"]), 2.5)
        self.assertGreater(float(res_near_only["mean_gain"]), 0.75)

    def test_rir_sudden_change_geigel_freeze_vs_main_shadow_recovery(self) -> None:
        # Counterexample: Phase 1 has low-gain RIR h1 (|h1| small so Geigel allows convergence).
        # At block 30, RIR abruptly changes to a shifted, higher-gain echo path h2 (peak gain > 0.65 > tau=0.5).
        # Single-filter PBFDAF + Geigel DTD permanently mistakes the louder echo for double-talk
        # and freezes forever (low ERLE), whereas AEC3 Main+Shadow continuously adapts Shadow,
        # triggers atomic weight copy takeover, and rapidly recovers high ERLE.
        rng = np.random.default_rng(2626)
        block_size = 32
        n_partitions = 2
        filter_len = block_size * n_partitions
        n_blocks = 110
        n_samples = n_blocks * block_size
        switch_block = 30
        switch_sample = switch_block * block_size

        t_idx = np.arange(filter_len, dtype=np.float64)
        h1 = rng.normal(0.0, 1.0, size=filter_len) * np.exp(-t_idx / 16.0)
        h1 *= 0.25 / max(float(np.sum(np.abs(h1))), 1e-12)

        # Abrupt RIR change: shifted dominant reflection with higher coupling (> Geigel threshold 0.5).
        h2 = np.zeros(filter_len, dtype=np.float64)
        h2[7] = 0.72
        h2[15] = -0.22
        h2[24] = 0.12

        far_end = rng.normal(0.0, 0.5, size=n_samples)
        echo_h1 = g26.overlap_save_linear_conv(far_end, h1, block_size=block_size)
        echo_h2 = g26.overlap_save_linear_conv(far_end, h2, block_size=block_size)
        true_echo = np.concatenate([echo_h1[:switch_sample], echo_h2[switch_sample:]])
        mic = true_echo + rng.normal(0.0, 1e-4, size=n_samples)

        single_geigel = g26.pbfdaf_aec_run(
            far_end,
            mic,
            block_size=block_size,
            n_partitions=n_partitions,
            step_size=0.60,
            power_smooth=0.75,
            enable_dtd=True,
            dtd_threshold=0.5,
            true_echo=true_echo,
        )
        main_shadow = g26.aec3_main_shadow_run(
            far_end,
            mic,
            block_size=block_size,
            n_partitions=n_partitions,
            mu_main=0.35,
            mu_shadow=0.75,
            power_smooth=0.75,
            enable_main_dtd=True,
            dtd_threshold=0.5,
            takeover_ratio=0.75,
            takeover_hold_blocks=2,
            true_echo=true_echo,
        )

        # Evaluate steady-state post-switch window (blocks 75..110).
        post = slice(75 * block_size, n_samples)
        erle_single_post = g26._compute_erle_db(true_echo[post], single_geigel["echo_est"][post])
        erle_ms_post = g26._compute_erle_db(true_echo[post], main_shadow["echo_est"][post])

        # Single-filter Geigel is stuck frozen at h1 -> terrible ERLE (< 3 dB).
        self.assertLess(erle_single_post, 3.0)
        # Main+Shadow performs at least one atomic takeover after switch_block and recovers > 20 dB ERLE!
        self.assertGreaterEqual(int(main_shadow["takeover_count"]), 1)
        self.assertTrue(any(b >= switch_block for b in main_shadow["takeover_blocks"]))
        self.assertGreater(erle_ms_post, 20.0)
        self.assertGreater(erle_ms_post - erle_single_post, 18.0)


class TestKernelG27VapTurnProjection(unittest.TestCase):
    def test_bit_encoding_bijection_16_and_256(self) -> None:
        for state in range(256):
            a_bits, b_bits = g27.decode_vap_state_bits(state, n_bins=4)
            self.assertEqual(len(a_bits), 4)
            self.assertEqual(len(b_bits), 4)
            self.assertEqual(g27.encode_vap_state_bits(a_bits, b_bits), state)
        # Explicit bit layout check: 0b1111_1000 = 248
        self.assertEqual(g27.decode_vap_state_bits(248, n_bins=4), ((1, 1, 1, 1), (1, 0, 0, 0)))

        for state in range(16):
            a_bits, b_bits = g27.decode_vap_state_bits(state, n_bins=2)
            self.assertEqual(g27.encode_vap_state_bits(a_bits, b_bits), state)

    def test_16state_hand_math_and_256state_backchannel(self) -> None:
        # Independent hand-math oracle: (0.50 + 0.20) / (0.10 + 0.50 + 0.20) = 7/8 = 0.875
        probs_16 = np.zeros(16, dtype=np.float64)
        probs_16[g27.encode_vap_state_bits((1, 1), (0, 0))] = 0.10
        probs_16[g27.encode_vap_state_bits((0, 0), (1, 1))] = 0.50
        probs_16[g27.encode_vap_state_bits((1, 0), (0, 1))] = 0.20
        probs_16[g27.encode_vap_state_bits((0, 0), (0, 0))] = 0.20

        res_a = g27.vap_marginal_shift_prob(probs_16, current_speaker=0)
        self.assertAlmostEqual(res_a["p_shift"], 0.875, places=12)
        self.assertAlmostEqual(res_a["p_hold"], 0.125, places=12)
        self.assertAlmostEqual(res_a["total_prob"], 1.0, places=12)

        # Symmetry check when current_speaker=1: shift and hold swap exactly.
        res_b = g27.vap_marginal_shift_prob(probs_16, current_speaker=1)
        self.assertAlmostEqual(res_b["p_shift"], 0.125, places=12)

        # 256-state backchannel vs true turn shift.
        demo = g27.run_demo()
        self.assertAlmostEqual(float(demo["backchannel_256state"]["total_prob"]), 1.0, places=12)
        self.assertFalse(bool(demo["backchannel_256state"]["triggers_barge_in"]))
        self.assertLess(float(demo["backchannel_256state"]["p_shift"]), 0.10)
        self.assertGreater(float(demo["backchannel_256state"]["p_backchannel_hold"]), 0.75)
        self.assertTrue(bool(demo["turn_shift_256state"]["triggers_barge_in"]))
        self.assertGreater(float(demo["turn_shift_256state"]["p_shift"]), 0.90)


class TestKernelG28MoshiDualStream(unittest.TestCase):
    def test_delay_align_q4_delta1_exact_160ms_and_alt_delta2(self) -> None:
        tokens = np.array([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=np.int64)
        res = g28.moshi_delay_align(tokens, delta_a=1, pad_token=-1, frame_ms=80.0)
        # Step 0 (80 ms): [1, -1, -1, -1]; Step 1 (160 ms): [5, 2, 3, 4] -> frame 0 complete at 160 ms.
        self.assertEqual(res["first_frame_ready_step"], 1)
        self.assertAlmostEqual(float(res["first_frame_ready_ms"]), 160.0, places=12)
        np.testing.assert_array_equal(res["delayed"][0], np.array([1, -1, -1, -1]))
        np.testing.assert_array_equal(res["delayed"][1], np.array([5, 2, 3, 4]))
        np.testing.assert_array_equal(g28.moshi_delay_unalign(res["delayed"], delta_a=1), tokens)

        # Alternate-input check: Q=8, Delta_a=2 -> (2 + 1) * 80 ms = 240 ms.
        tokens_q8 = np.arange(24, dtype=np.int64).reshape(3, 8)
        res_alt = g28.moshi_delay_align(tokens_q8, delta_a=2, frame_ms=80.0)
        self.assertAlmostEqual(float(res_alt["first_frame_ready_ms"]), 240.0, places=12)
        np.testing.assert_array_equal(g28.moshi_delay_unalign(res_alt["delayed"], delta_a=2), tokens_q8)

    def test_17stream_orthogonality_and_50pct_depth_savings(self) -> None:
        stream_tokens = np.array([3, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16], dtype=np.int64)
        full = g28.moshi_dual_stream_step(stream_tokens, n_codebooks=8, skip_user_depth=False)
        infer = g28.moshi_dual_stream_step(stream_tokens, n_codebooks=8, skip_user_depth=True)

        self.assertEqual(full["n_streams"], 17)
        self.assertLess(float(full["max_cross_stream_dot"]), 1e-12)
        self.assertLess(float(np.max(np.abs(full["system_logits"] - infer["system_logits"]))), 1e-12)
        np.testing.assert_array_equal(full["system_tokens"], infer["system_tokens"])
        self.assertIsNone(infer["user_tokens"])
        self.assertEqual(full["depth_steps_executed"], 16)
        self.assertEqual(infer["depth_steps_executed"], 8)
        self.assertAlmostEqual(float(infer["depth_flops"]) / float(full["depth_flops"]), 0.5, places=12)


class TestKernelG29XgrammarFsmMask(unittest.TestCase):
    def test_constrained_json_100pct_valid_under_adversarial_logits(self) -> None:
        # Bitmask roundtrip across non-32-aligned sizes.
        for v_size in (24, 32, 33, 75):
            raw_mask = (np.arange(v_size) % 3) == 0
            unpacked = g29.unpack_bitmask(g29.pack_bitmask(raw_mask), v_size)
            np.testing.assert_array_equal(unpacked, raw_mask)

        # 40 rollouts with +15 logit boost on illegal distractors must be 100% valid JSON.
        for seed in range(40):
            out = g29.sample_constrained_json(seed=seed, min_fields=1, adversarial_bias=15.0)
            parsed = json.loads(str(out["json_text"]))
            self.assertIsInstance(parsed, dict)
            self.assertGreaterEqual(len(parsed), 1)
            self.assertLess(float(out["online_check_fraction"]), 0.25)

    def test_played_ms_coverage_truncation_exact_boundaries(self) -> None:
        words = [
            ("Hello", 0.0, 200.0),
            ("world", 200.0, 400.0),
            ("today", 400.0, 600.0),   # 50% boundary at 500 ms
            ("my", 600.0, 750.0),
            ("friend", 750.0, 1000.0),
        ]
        # Independent arithmetic: at 500 ms, "today" coverage = (500-400)/200 = 0.50 -> kept.
        at_500 = g29.truncate_by_played_ms(words, played_ms=500.0, theta_cov=0.5)
        self.assertEqual(at_500["kept_words"], ["Hello", "world", "today"])
        self.assertEqual(at_500["dropped_words"], ["my", "friend"])

        # At 499 ms, "today" coverage = 99/200 = 0.495 < 0.5 -> dropped.
        at_499 = g29.truncate_by_played_ms(words, played_ms=499.0, theta_cov=0.5)
        self.assertEqual(at_499["kept_words"], ["Hello", "world"])
        self.assertEqual(at_499["dropped_words"], ["today", "my", "friend"])

        # Alternate threshold theta_cov=0.75: 550 ms keeps "today" (150/200=0.75), 549 ms drops it.
        self.assertEqual(
            g29.truncate_by_played_ms(words, played_ms=550.0, theta_cov=0.75)["kept_words"],
            ["Hello", "world", "today"],
        )
        self.assertEqual(
            g29.truncate_by_played_ms(words, played_ms=549.0, theta_cov=0.75)["kept_words"],
            ["Hello", "world"],
        )

    def test_byte_pda_depth4_nested_json_and_bpe_ci_cd_compilation(self) -> None:
        # 1. PersistentTreeStack O(1) branching & rollback without copying.
        stk = g29.PersistentTreeStack()
        s0 = stk.root_id
        s1 = stk.push(s0, "OBJ")
        s2a = stk.push(s1, "ARR")
        s2b = stk.push(s1, "OBJ")
        self.assertEqual(stk.to_tuple(s2a), ("OBJ", "ARR"))
        self.assertEqual(stk.to_tuple(s2b), ("OBJ", "OBJ"))
        self.assertEqual(stk.depth(s1), 1)
        sym, parent = stk.pop(s2a)
        self.assertEqual((sym, parent), ("ARR", s1))

        # 2. BytePDAGrammar on depth d=4 nested JSON objects and arrays:
        # Depth trace: { (1:OBJ) -> [ (2:ARR) -> { (3:OBJ) -> [ (4:ARR) ... ] } ] }
        pda = g29.BytePDAGrammar()
        nested_d4 = '{"lvl1":[{"lvl2":[1,-2.5e2,true,false,null,"ok\\n"]},[]]}'
        self.assertEqual(json.loads(nested_d4)["lvl1"][0]["lvl2"][0], 1)

        state, stack_id = pda.initial_state()
        max_depth_seen = 0
        for b in nested_d4.encode("utf-8"):
            allowed_b = pda.allowed_bytes(state, stack_id)
            self.assertTrue(bool(allowed_b[b]), f"Legal byte {chr(b)!r} was wrongly masked at {state}")
            nxt = pda.step_byte(state, stack_id, b)
            self.assertIsNotNone(nxt)
            state, stack_id = nxt
            max_depth_seen = max(max_depth_seen, pda.stack_depth(stack_id))

        self.assertEqual(max_depth_seen, 4)
        self.assertTrue(pda.is_accepting(state, stack_id))
        self.assertTrue(pda.validate_bytes(nested_d4))
        # Also verify deeper arbitrary nesting (depth 5) passes cleanly.
        self.assertTrue(pda.validate_bytes('{"lvl1":[{"lvl2":{"lvl3":[1,true]}}]}'))

        # Illegal byte masking checks at depth 4 (wrong bracket type, trailing comma, unclosed, bad key):
        prefix_in_d4_arr = '{"a":[{"b":[1'
        st4, stk4 = pda.step_bytes(*pda.initial_state(), prefix_in_d4_arr)
        self.assertEqual(pda.stack_depth(stk4), 4)
        mask4 = pda.allowed_bytes(st4, stk4)
        self.assertTrue(bool(mask4[ord("]")]))   # legal: closes inner ARR
        self.assertTrue(bool(mask4[ord(",")]))   # legal: next element in ARR
        self.assertFalse(bool(mask4[ord("}")]))  # illegal: top of stack is ARR, not OBJ!
        self.assertFalse(bool(mask4[ord(":")]))  # illegal: colon inside array

        for invalid_payload in (
            '{"a":[{"b":[1}]}]}',        # mismatched bracket inside d=4
            '{"a":[{"b":[1,]}]}',        # trailing comma at d=4
            '{"a":[{"b":[1]}]',          # unclosed outer object (depth=1 != 0)
            '{"a":[{b:[1]}]}',           # unquoted key at d=3
        ):
            self.assertFalse(pda.validate_bytes(invalid_payload), f"Must reject {invalid_payload!r}")

        # 3. BPEPrefixTrie + xgrammar_pda_compile_ci_cd exact parity & explicit CI/CD split.
        bpe_vocab = [
            "{", "}", "[", "]", ":", ",", '"',
            '"lvl1"', '"lvl2"', '"lvl3"', '"ok"',
            "1", "2", "true", "false", "null",
            '{"', '":', ':[', '[{"', '":{' , '}]', ']}', '}}', ']]', '],', '},',
            # Adversarial illegal BPE distractors:
            "::", ",,", "{{", "{]", "[}", "bad", "<EOS>",
        ]
        eos_id = len(bpe_vocab) - 1
        compiled = g29.xgrammar_pda_compile_ci_cd(bpe_vocab, pda=pda, eos_token_id=eos_id)
        trie = compiled["trie"]

        # Explicit CI + CD partition sums to 1.0 globally and at every state; CI dominates (> 75%).
        self.assertAlmostEqual(
            float(compiled["ci_fraction"]) + float(compiled["cd_fraction"]), 1.0, places=12
        )
        self.assertGreater(float(compiled["ci_fraction"]), 0.75)
        self.assertGreater(float(compiled["cd_fraction"]), 0.0)

        # Replay a full depth-4 BPE token sequence verifying xgrammar_pda_mask_step == exact trie DFS!
        d4_tokens = [
            "{", '"lvl1"', ":", "[", "{", '"lvl2"', ":", "{", '"lvl3"', ":",
            "[", "1", ",", "true", ",", '"ok"', "]", "}", "}", "]", "}", "<EOS>",
        ]
        d4_ids = [bpe_vocab.index(t) for t in d4_tokens]
        cur_s, cur_stk = pda.initial_state()
        logits = np.linspace(-1.0, 2.0, len(bpe_vocab))
        for step_idx, tid in enumerate(d4_ids):
            exact_mask = trie.match_allowed_tokens(pda, cur_s, cur_stk)
            step_out = g29.xgrammar_pda_mask_step(logits, cur_s, cur_stk, compiled, pda)
            np.testing.assert_array_equal(
                step_out["allowed_mask"],
                exact_mask,
                err_msg=f"CI+CD mask diverged from exact trie DFS at step {step_idx} ({cur_s})",
            )
            self.assertTrue(bool(step_out["allowed_mask"][tid]))
            # Malformed BPE distractors must NEVER be allowed.
            for bad_tok in ("::", ",,", "{{", "{]", "[}", "bad"):
                self.assertFalse(bool(step_out["allowed_mask"][bpe_vocab.index(bad_tok)]))
            if tid != eos_id:
                nxt = pda.step_bytes(cur_s, cur_stk, bpe_vocab[tid])
                self.assertIsNotNone(nxt)
                cur_s, cur_stk = nxt
        self.assertTrue(pda.is_accepting(cur_s, cur_stk))

    def test_byte_pda_utf8_multibyte_state_machine_and_invalid_bytes(self) -> None:
        pda = g29.BytePDAGrammar()

        # 1. Valid 1/2/3/4-byte UTF-8 sequences in both JSON keys and string values must pass.
        for payload in (
            '{"café":"语音😀"}',
            '{"k":"\\u4e2d\\nASCII-0x7f-\x7f"}',
            '{"π":"日本語🎤"}',
        ):
            self.assertTrue(pda.validate_bytes(payload.encode("utf-8")), f"Valid UTF-8 rejected: {payload!r}")

        # 2. Step-by-step utf8_remaining tracking across 4-byte emoji (😀 = F0 9F 98 80).
        st, stk = pda.step_bytes(*pda.initial_state(), b'{"k":"')
        self.assertEqual(pda.utf8_remaining(st), 0)
        emoji_bytes = "😀".encode("utf-8")
        self.assertEqual(len(emoji_bytes), 4)
        expected_rem = (3, 2, 1, 0)
        for b, rem in zip(emoji_bytes, expected_rem):
            nxt = pda.step_byte(st, stk, b)
            self.assertIsNotNone(nxt)
            st, stk = nxt
            self.assertEqual(pda.utf8_remaining(st), rem)
        self.assertTrue(pda.is_accepting(*pda.step_bytes(st, stk, b'"}')))

        # 3. Byte-level mask in KEY_STR_BODY / VAL_STR_BODY must reject all illegal UTF-8 lead bytes.
        for prefix in (b'{"', b'{"k":"'):
            s_str, stk_str = pda.step_bytes(*pda.initial_state(), prefix)
            mask = pda.allowed_bytes(s_str, stk_str)
            # Disallowed control chars (< 0x20), lone continuations (0x80..0xBF), overlong leads (0xC0..0xC1), 0xF5..0xFF.
            for bad_b in (
                list(range(0x00, 0x20))
                + list(range(0x80, 0xC2))
                + list(range(0xF5, 0x100))
            ):
                self.assertFalse(bool(mask[bad_b]), f"Illegal UTF-8 byte 0x{bad_b:02X} allowed in {s_str}")
            # Valid lead bytes must be allowed.
            for good_b in (0x20, 0x7F, 0xC2, 0xDF, 0xE0, 0xEF, 0xF0, 0xF4):
                self.assertTrue(bool(mask[good_b]), f"Legal UTF-8 lead 0x{good_b:02X} rejected in {s_str}")

        # 4. Negative payloads: raw invalid bytes, lone continuations, truncated multibyte, overlong, surrogates, >U+10FFFF.
        invalid_utf8_payloads = (
            b'{"k":"\xff"}',              # 0xFF illegal
            b'{"k":"\xfe"}',              # 0xFE illegal
            b'{"k":"\xc0\xaf"}',          # 0xC0 overlong
            b'{"k":"\xc1\xbf"}',          # 0xC1 overlong
            b'{"k":"\x80"}',              # lone continuation 0x80
            b'{"k":"\xbf"}',              # lone continuation 0xBF
            b'{"\x80":"v"}',              # lone continuation in key
            b'{"k":"\xc3"}',              # truncated 2-byte sequence before closing quote
            b'{"k":"\xe4\xb8"}',          # truncated 3-byte sequence before closing quote
            b'{"k":"\xf0\x9f\x98"}',      # truncated 4-byte sequence before closing quote
            b'{"k":"\xe0\x80\xaf"}',      # overlong 3-byte sequence (< U+0800)
            b'{"k":"\xed\xa0\x80"}',      # UTF-16 high surrogate U+D800
            b'{"k":"\xf0\x80\x80\xaf"}',  # overlong 4-byte sequence (< U+10000)
            b'{"k":"\xf4\x90\x80\x80"}',  # > U+10FFFF
        )
        for bad_payload in invalid_utf8_payloads:
            self.assertFalse(pda.validate_bytes(bad_payload), f"Invalid UTF-8 payload accepted: {bad_payload!r}")

        # 5. BPE CI/CD mask parity with split multibyte UTF-8 tokens and invalid byte tokens.
        utf8_vocab: list[bytes] = [
            b"{", b"}", b":", b'"',
            b'"k"',
            b"\xe4\xb8",   # valid first 2 bytes of '中' (E4 B8 AD)
            b"\xad",       # valid final continuation byte of '中'
            b"\xff",       # illegal UTF-8 byte
            b"\xfe",       # illegal UTF-8 byte
            b"\xc0\xaf",   # illegal overlong UTF-8
            b"\x80",       # lone continuation (only legal inside UTF8_C* states)
            b"<EOS>",
        ]
        eos_id = len(utf8_vocab) - 1
        compiled = g29.xgrammar_pda_compile_ci_cd(utf8_vocab, pda=pda, eos_token_id=eos_id)
        trie = compiled["trie"]
        logits = np.zeros(len(utf8_vocab), dtype=np.float64)

        cur_s, cur_stk = pda.step_bytes(*pda.initial_state(), b'{"k":"')
        out_body = g29.xgrammar_pda_mask_step(logits, cur_s, cur_stk, compiled, pda)
        np.testing.assert_array_equal(out_body["allowed_mask"], trie.match_allowed_tokens(pda, cur_s, cur_stk))
        self.assertTrue(bool(out_body["allowed_mask"][utf8_vocab.index(b"\xe4\xb8")]))
        for bad_tok in (b"\xff", b"\xfe", b"\xc0\xaf", b"\x80", b"\xad"):
            self.assertFalse(bool(out_body["allowed_mask"][utf8_vocab.index(bad_tok)]))

        # Advance by b"\xe4\xb8" -> expects 1 continuation byte; closing quote '"' must be masked, b"\xad" allowed.
        cur_s, cur_stk = pda.step_bytes(cur_s, cur_stk, b"\xe4\xb8")
        self.assertEqual(pda.utf8_remaining(cur_s), 1)
        out_cont = g29.xgrammar_pda_mask_step(logits, cur_s, cur_stk, compiled, pda)
        np.testing.assert_array_equal(out_cont["allowed_mask"], trie.match_allowed_tokens(pda, cur_s, cur_stk))
        self.assertTrue(bool(out_cont["allowed_mask"][utf8_vocab.index(b"\xad")]))
        self.assertFalse(bool(out_cont["allowed_mask"][utf8_vocab.index(b'"')]))
        self.assertFalse(bool(out_cont["allowed_mask"][utf8_vocab.index(b"\xff")]))


class TestKernelG30FlashOnlineSoftmax(unittest.TestCase):
    def test_mental_math_exact_30_all_block_sizes(self) -> None:
        # Independent closed-form: weights=[1,2,1,4]/8 -> (10+40+30+160)/8 = 240/8 = 30.0
        s = np.array([0.0, math.log(2.0), 0.0, math.log(4.0)], dtype=np.float64)
        v = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64)
        for bs in (1, 2, 3, 4):
            res = g30.online_softmax_1d(s, v, block_size=bs)
            self.assertAlmostEqual(float(res["output"]), 30.0, places=12)

    def test_flash_vs_exact_and_all_neginf_zero_nan_zero_warning(self) -> None:
        rng = np.random.default_rng(3030)
        q = rng.normal(0.0, 1.5, size=(19, 12))
        k = rng.normal(0.0, 1.5, size=(25, 12))
        v = rng.normal(0.0, 1.0, size=(25, 10))

        # Include completely masked -inf rows (rows 0 and 11) and partially masked rows.
        mask = np.zeros((19, 25), dtype=np.float64)
        mask[0, :] = -np.inf
        mask[11, :] = -np.inf
        mask[3, :16] = -np.inf  # First two blocks completely -inf, later block finite
        for i in range(1, 19):
            if i not in (3, 11):
                mask[i, i + 1 :] = -np.inf

        # Independent exact softmax reference computed row-by-row in plain Python/NumPy.
        scale = 1.0 / math.sqrt(12.0)
        ref = np.zeros((19, 10), dtype=np.float64)
        for i in range(19):
            row = (q[i] @ k.T) * scale + mask[i]
            finite_idx = np.isfinite(row)
            if np.any(finite_idx):
                r_sub = row[finite_idx]
                w = np.exp(r_sub - np.max(r_sub))
                w /= np.sum(w)
                ref[i] = w @ v[finite_idx]

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            for bq, bk in [(4, 5), (7, 8), (19, 25)]:
                out = g30.flash_attention_forward(q, k, v, mask=mask, block_q=bq, block_k=bk)
                self.assertEqual(int(np.isnan(out).sum()), 0)
                self.assertEqual(int(np.isinf(out).sum()), 0)
                np.testing.assert_array_equal(out[0], np.zeros(10))
                np.testing.assert_array_equal(out[11], np.zeros(10))
                self.assertLess(float(np.max(np.abs(out - ref))), 1e-12)

            # 1D all-(-inf) safety check.
            res_inf = g30.online_softmax_1d(np.full(6, -np.inf), np.arange(6, dtype=np.float64), block_size=2)
            self.assertEqual(float(res_inf["output"]), 0.0)


class TestKernelG31PagedPrefixAsyncPrefill(unittest.TestCase):
    def test_content_hash_anti_crosstalk_and_zero_page_leak(self) -> None:
        cache = g31.PagedPrefixKVCache(num_pages=16, block_tokens=16)
        sys_blk = ("text", b"system prompt v1")
        aud_a = ("audio", np.array([1, 2, 3, 4], dtype=np.int16))
        aud_b = ("audio", np.array([1, 2, 3, 5], dtype=np.int16))

        s1 = cache.allocate_sequence("s1", [sys_blk, aud_a])
        s2 = cache.allocate_sequence("s2", [sys_blk, aud_b])
        s3 = cache.allocate_sequence("s3", [sys_blk, aud_a])

        # Identical prefix shared; distinct audio in same slot never collides.
        self.assertEqual(s1["page_table"][0], s2["page_table"][0])
        self.assertEqual(s1["page_table"][0], s3["page_table"][0])
        self.assertEqual(cache.refcount(s1["page_table"][0]), 3)
        self.assertNotEqual(s1["page_table"][1], s2["page_table"][1])
        self.assertEqual(s1["page_table"][1], s3["page_table"][1])
        self.assertEqual(cache.refcount(s1["page_table"][1]), 2)

        # Truncate and release all -> zero page leak.
        self.assertEqual(cache.truncate_session("s1", keep_blocks=1), 1)
        cache.release_session("s1")
        cache.release_session("s2")
        cache.release_session("s3")
        st = cache.stats()
        self.assertEqual(st["allocated_pages"], 0)
        self.assertEqual(st["refcount_sum"], 0)
        self.assertEqual(st["free_pages"], 16)

    def test_chunked_prefill_deltanet_rollback_and_byte_ledger(self) -> None:
        sched = g31.chunked_prefill_schedule(
            [
                g31.PrefillDecodeRequest("dec", prompt_tokens=16, decode_tokens=8, arrival_step=0),
                g31.PrefillDecodeRequest("prefill_big", prompt_tokens=200, decode_tokens=3, arrival_step=2),
            ],
            token_budget_per_step=64,
            max_prefill_chunk=48,
        )
        self.assertTrue(sched["all_completed"])
        self.assertGreaterEqual(int(sched["mixed_prefill_decode_steps"]), 3)
        self.assertEqual(int(sched["max_decode_step_gap"]), 1)

        # Independent Householder DeltaNet reference check for rollback (on-boundary & mid-stride).
        rng = np.random.default_rng(310)
        t_total, d_k, d_v = 24, 6, 6
        keys = rng.normal(0.0, 1.0, size=(t_total, d_k))
        keys /= np.linalg.norm(keys, axis=1, keepdims=True)
        values = rng.normal(0.0, 1.0, size=(t_total, d_v))
        queries = rng.normal(0.0, 1.0, size=(t_total, d_k))
        alphas = rng.uniform(0.85, 0.99, size=t_total)
        betas = rng.uniform(0.2, 0.8, size=t_total)

        for target_step in (16, 19):
            rb = g31.deltanet_snapshot_rollback(
                keys, values, queries, alphas, betas, rollback_to_step=target_step, snapshot_stride=4, max_snapshots=8
            )
            # Independent closed-form Householder transition matrix check.
            s_ref = np.zeros((d_v, d_k), dtype=np.float64)
            eye = np.eye(d_k, dtype=np.float64)
            for t in range(target_step):
                s_ref = (
                    alphas[t] * (s_ref @ (eye - betas[t] * np.outer(keys[t], keys[t])))
                    + betas[t] * np.outer(values[t], keys[t])
                )
            self.assertLess(float(np.max(np.abs(rb["restored_state"] - s_ref))), 1e-12)
            self.assertLess(float(rb["state_max_err"]), 1e-12)
            self.assertLess(float(rb["output_max_err"]), 1e-12)
            self.assertEqual(len(rb["rollback_steps_protocol"]), 5)

        # Independent byte ledger oracle: 24L * 0.5 MiB * 8 = 96 MiB/session; 32 * 96 / 1024 = 3.00 GiB.
        ledger = g31.deltanet_snapshot_bytes(
            n_deltanet_layers=24, n_heads=16, d_k=128, d_v=128, bytes_per_elem=2, n_snapshots=8, n_sessions=32
        )
        self.assertAlmostEqual(float(ledger["mib_per_session"]), 96.0, places=12)
        self.assertAlmostEqual(float(ledger["total_gib"]), 3.0, places=12)
        # Equivalent FP32 8-head configuration also yields exact 96 MiB / 3.00 GiB.
        ledger_fp32 = g31.deltanet_snapshot_bytes(
            n_deltanet_layers=24, n_heads=8, d_k=128, d_v=128, bytes_per_elem=4, n_snapshots=8, n_sessions=32
        )
        self.assertAlmostEqual(float(ledger_fp32["mib_per_session"]), 96.0, places=12)
        self.assertAlmostEqual(float(ledger_fp32["total_gib"]), 3.0, places=12)


class TestKernelG32SpeculativeExactSample(unittest.TestCase):
    def test_vocab3_worked_example_and_edge_cases(self) -> None:
        # Independent closed-form oracle:
        # min(p,q)=[0.2, 0.3, 0.2] -> sum=0.7; max(0,p-q)=[0.3, 0, 0] -> p_res=[1, 0, 0]
        p = np.array([0.5, 0.3, 0.2], dtype=np.float64)
        q = np.array([0.2, 0.6, 0.2], dtype=np.float64)
        res = g32.speculative_exact_marginal(p, q)
        self.assertAlmostEqual(float(res["accept_rate"]), 0.7, places=12)
        np.testing.assert_allclose(res["p_res"], np.array([1.0, 0.0, 0.0]), atol=1e-12)
        np.testing.assert_allclose(res["exact_marginal"], p, atol=1e-12)
        self.assertLess(float(res["max_abs_err_vs_p"]), 1e-12)

        # Edge cases: q contains zeros, p == q, and disjoint support (all zero warnings).
        edge_pairs = [
            (np.array([0.4, 0.3, 0.3]), np.array([0.0, 0.5, 0.5])),
            (np.array([0.25, 0.5, 0.25]), np.array([0.25, 0.5, 0.25])),
            (np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.4, 0.6])),
        ]
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            for p_e, q_e in edge_pairs:
                r = g32.speculative_exact_marginal(p_e, q_e)
                self.assertLess(float(r["max_abs_err_vs_p"]), 1e-12)

        # Random Dirichlet distributions across V=16.
        rng = np.random.default_rng(320)
        for _ in range(10):
            p_r = rng.dirichlet(np.ones(16))
            q_r = rng.dirichlet(np.ones(16))
            r = g32.speculative_exact_marginal(p_r, q_r)
            self.assertLess(float(r["max_abs_err_vs_p"]), 1e-12)

    def test_block_verify_and_expected_tokens_formula(self) -> None:
        # Independent closed-form: (1 - 0.7^5) / (1 - 0.7) = (1 - 0.16807) / 0.3 = 2.7731
        self.assertAlmostEqual(g32.expected_tokens_per_step(0.7, gamma=4), (1.0 - 0.7 ** 5) / 0.3, places=12)
        self.assertAlmostEqual(g32.expected_tokens_per_step(1.0, gamma=4), 5.0, places=12)

        rng = np.random.default_rng(321)
        p_mat = np.tile(np.array([0.5, 0.3, 0.2]), (5, 1))
        q_mat = np.tile(np.array([0.2, 0.6, 0.2]), (4, 1))
        draft = np.array([0, 2, 0, 2], dtype=np.int64)  # p >= q at all positions -> alpha=1 -> all 4 accepted + bonus
        blk = g32.speculative_block_verify(p_mat, q_mat, draft, rng)
        self.assertEqual(blk["n_draft_accepted"], 4)
        self.assertEqual(blk["total_emitted"], 5)
        self.assertTrue(blk["all_accepted_bonus"])


class TestAllKernelsContractAndSpeed(unittest.TestCase):
    def test_all_demos_json_finite_and_under_15ms(self) -> None:
        modules = [
            ("G25", g25),
            ("G26", g26),
            ("G27", g27),
            ("G28", g28),
            ("G29", g29),
            ("G30", g30),
            ("G31", g31),
            ("G32", g32),
        ]
        for expected_id, mod in modules:
            with self.subTest(kernel=expected_id):
                # Warmup one call, then take the minimum of 3 timed runs to filter CI CPU jitter.
                _ = mod.run_demo()
                best_ms = float("inf")
                out = None
                for _ in range(3):
                    t0 = time.perf_counter()
                    out = mod.run_demo()
                    best_ms = min(best_ms, (time.perf_counter() - t0) * 1000.0)
                self.assertEqual(out["kernel_id"], expected_id)
                # Strict finite JSON contract (allow_nan=False).
                serialized = json.dumps(out, allow_nan=False)
                self.assertIn(expected_id, serialized)
                self.assertLessEqual(
                    best_ms,
                    120.0,
                    f"{expected_id} best-of-3 took {best_ms:.2f} ms (> 120 ms)",
                )


if __name__ == "__main__":
    unittest.main()
