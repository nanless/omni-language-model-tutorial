"""Independent unit tests for Chapter 14 zero-GPU kernels and E14-01..E14-16."""
from __future__ import annotations

import math
import time
import unittest

import numpy as np

from codes.chapters.ch14.chapter14_experiments import run_all_experiments
from codes.chapters.ch14.core.wer_normalizer_traps import (
    bradley_terry_bootstrap_ci,
    bradley_terry_elo,
    bradley_terry_loglik_and_grad,
    build_selection_scenarios,
    compute_cer,
    compute_cpwer,
    compute_fad_psd_safe,
    compute_mer,
    compute_wer,
    deaf_and_order_bias_audit,
    evaluate_four_layer_license,
    evaluate_normalizer_bias_suite,
    fad_inf_extrapolation,
    fit_bradley_terry_mle,
    kendall_tau_a,
    levenshtein_align,
    pareto_frontier_select,
    pass_power_k,
    proxy_calibration_and_ceiling_audit,
    simulate_cross_panel_mos_shift,
    simulate_sim_o_vs_sim_r,
    spearman_rank_corr,
    streaming_rtf_and_latency_audit,
    whisper_style_normalize,
)


class TestCh13EditDistanceAndNormalizers(unittest.TestCase):
    def test_levenshtein_invariants_and_metric_axioms(self):
        # Strictly unique optimal alignment: N_C=6, N_S=1, N_D=1, N_I=1 -> WER = 3/8
        ref = ["we", "test", "clean", "speech", "models", "on", "real", "data"]
        hyp = ["we", "build", "clean", "speech", "on", "real", "audio", "data"]
        r = levenshtein_align(ref, hyp)
        self.assertEqual(r["n_ref"], 8)
        self.assertEqual(r["n_hyp"], 8)
        self.assertEqual(r["n_correct"], 6)
        self.assertEqual(r["n_sub"], 1)
        self.assertEqual(r["n_del"], 1)
        self.assertEqual(r["n_ins"], 1)
        self.assertEqual(r["n_correct"] + r["n_sub"] + r["n_del"], r["n_ref"])
        self.assertEqual(r["n_correct"] + r["n_sub"] + r["n_ins"], r["n_hyp"])
        self.assertAlmostEqual(r["error_rate"], 3.0 / 8.0, places=12)

        # Metric axioms: symmetry & triangle inequality
        a = ["alpha", "beta", "gamma", "delta"]
        b = ["alpha", "theta", "delta"]
        c = ["theta", "delta", "omega", "psi"]
        dab = levenshtein_align(a, b)["edit_distance"]
        dba = levenshtein_align(b, a)["edit_distance"]
        dbc = levenshtein_align(b, c)["edit_distance"]
        dac = levenshtein_align(a, c)["edit_distance"]
        self.assertEqual(dab, dba)
        self.assertLessEqual(dac, dab + dbc)

        # Edge cases: empty reference & silence-loop unbounded WER > 1.0
        self.assertEqual(levenshtein_align([], [])["error_rate"], 0.0)
        self.assertTrue(math.isinf(levenshtein_align([], ["loop"])["error_rate"]))
        loop = levenshtein_align(["hi"], ["hi", "um", "um", "um"])
        self.assertEqual(loop["n_ins"], 3)
        self.assertAlmostEqual(loop["error_rate"], 3.0, places=12)

    def test_whisper_normalizer_idempotence_and_traps(self):
        samples = [
            "Please transfer $500 before twenty twenty six.",
            "We don't have thirty-five tickets left!",
            "The colour of the centre was recognised at 15%.",
        ]
        for s in samples:
            n1 = whisper_style_normalize(s)
            n2 = whisper_style_normalize(n1)
            self.assertEqual(n1, n2)  # strict idempotence

        self.assertEqual(
            whisper_style_normalize("$500 in twenty twenty six"),
            whisper_style_normalize("five hundred dollars in 2026"),
        )
        self.assertEqual(
            whisper_style_normalize("We don't like thirty-five."),
            whisper_style_normalize("we do not like 35"),
        )
        # Asymmetric normalization inflates WER on identical semantic text
        r_sym = compute_wer("We don't pay $500.", "we do not pay five hundred dollars", normalizer="whisper_en")
        r_asym = compute_wer("We don't pay $500.", "we do not pay five hundred dollars", normalizer="asymmetric_hyp_only")
        self.assertEqual(r_sym["wer"], 0.0)
        self.assertGreater(r_asym["wer"], 0.5)

        # Code-switching MER vs CER on single English word substitution
        # "请打开 Whisper 模型" -> 6 MER tokens (请,打,开,whisper,模,型), 12 CER chars
        # "请打开 WavLM 模型"  -> 1 MER sub (1/6), 6 CER edits (W=W, hisper->avLM = 4 sub + 2 del = 6/12)
        mer_res = compute_mer("请打开 Whisper 模型", "请打开 WavLM 模型")
        cer_res = compute_cer("请打开 Whisper 模型", "请打开 WavLM 模型")
        self.assertAlmostEqual(mer_res["mer"], 1.0 / 6.0, places=12)
        self.assertAlmostEqual(cer_res["cer"], 6.0 / 12.0, places=12)

    def test_cpwer_permutation_invariance(self):
        ref = {"A": "one two three", "B": "four five six", "C": "seven eight"}
        hyp_aligned = {"0": "one two three", "1": "four nine six", "2": "seven eight"}
        hyp_permuted = {"0": "seven eight", "1": "one two three", "2": "four nine six"}
        r1 = compute_cpwer(ref, hyp_aligned)
        r2 = compute_cpwer(ref, hyp_permuted)
        # cpWER must be strictly invariant to arbitrary speaker-ID permutation
        self.assertAlmostEqual(r1["cpwer"], 1.0 / 8.0, places=12)
        self.assertAlmostEqual(r2["cpwer"], 1.0 / 8.0, places=12)
        self.assertGreater(r2["unpermuted_wer"], 0.8)

        # P1-18: empty ref with hallucinated hypothesis must return inf, not 0.0
        r_hall = compute_cpwer({"A": ""}, {"0": "hallucinated"})
        self.assertTrue(math.isinf(r_hall["cpwer"]))
        self.assertTrue(math.isinf(r_hall["unpermuted_wer"]))
        r_empty = compute_cpwer({"A": ""}, {"0": ""})
        self.assertEqual(r_empty["cpwer"], 0.0)


class TestCh13RedLinesAndStatisticalModels(unittest.TestCase):
    def test_sim_o_vs_sim_r_closed_form_and_rank_inversion(self):
        # Exact zero-noise analytical verification
        rng = np.random.default_rng(13)
        alpha, gamma, eta, beta = 0.72, 0.66, 0.55, 0.68
        res = simulate_sim_o_vs_sim_r(
            rng, n_utterances=40, dim=32,
            alpha_resyn=alpha, gamma_gen=gamma, eta_content=eta, beta_coloration=beta, noise_std=0.0,
        )
        expected_o = gamma / math.sqrt(gamma**2 + eta**2 + beta**2)
        expected_r = (alpha * gamma + beta**2) / (
            math.sqrt(alpha**2 + beta**2) * math.sqrt(gamma**2 + eta**2 + beta**2)
        )
        self.assertAlmostEqual(res["mean_sim_o"], expected_o, places=12)
        self.assertAlmostEqual(res["mean_sim_r"], expected_r, places=12)
        self.assertGreater(res["mean_sim_r"] - res["mean_sim_o"], 0.25)

        # Compare clean codec A vs coloration-heavy lossy codec B -> rank inversion under SIM-r
        res_a = simulate_sim_o_vs_sim_r(
            rng, n_utterances=40, dim=32,
            alpha_resyn=0.95, gamma_gen=0.78, eta_content=0.60, beta_coloration=0.10, noise_std=0.0,
        )
        self.assertGreater(res_a["mean_sim_o"], res["mean_sim_o"])
        self.assertGreater(res["mean_sim_r"], res_a["mean_sim_r"])

    def test_cross_panel_mos_deaf_and_streaming_rtf(self):
        rng = np.random.default_rng(101)
        mos = simulate_cross_panel_mos_shift([1.5, 2.5, 3.5, 4.2, 4.8], [0, 1, 2], [2, 3, 4], rng, n_raters=40)
        self.assertGreater(mos["cross_panel_shifts"][2], 0.4)
        self.assertGreater(mos["paired_cmos"]["cmos_mean"], 0.5)

        # DEAF & AudioJudge: zero primacy bias collapses order_flip_rate close to noise floor
        unbiased = deaf_and_order_bias_audit(rng, n_pairs=300, text_dominance_weight=0.2, position_primacy_bias=0.0)
        biased = deaf_and_order_bias_audit(rng, n_pairs=300, text_dominance_weight=0.8, position_primacy_bias=0.5)
        self.assertGreater(unbiased["acoustic_faithfulness"], 0.85)
        self.assertLess(biased["acoustic_faithfulness"], 0.15)
        self.assertGreater(biased["order_flip_rate"], unbiased["order_flip_rate"] + 0.30)

        # Streaming RTF hop vs window under-reporting
        audit = streaming_rtf_and_latency_audit(60.0, hop_ms=50.0, window_ms=200.0, lookahead_frames=1, concurrency=1)
        self.assertAlmostEqual(audit["rtf_hop"], 1.2, places=12)
        self.assertAlmostEqual(audit["rtf_window_deceptive"], 0.3, places=12)
        self.assertAlmostEqual(audit["underreport_factor"], 4.0, places=12)
        self.assertFalse(audit["strictly_causal"])
        self.assertTrue(audit["deceptive_realtime_false_pass"])
        self.assertAlmostEqual(pass_power_k(0.8, 3), 0.512, places=12)

    def test_bradley_terry_closed_form_finite_diff_and_bootstrap(self):
        # A small gradient cannot establish existence of an unpenalized finite MLE.
        sweep = np.array([[0., 10.], [0., 0.]])
        for graph in (sweep, np.zeros((2, 2)), [[0,1,0],[1,0,0],[0,0,0]], sweep.T):
            with self.subTest(graph=graph), self.assertRaises(ValueError):
                fit_bradley_terry_mle(graph)
        self.assertTrue(fit_bradley_terry_mle(sweep, l2_reg=1e-4)["converged"])
        self.assertFalse(fit_bradley_terry_mle([[0,10],[1,0]], max_iter=1)["converged"])
        for comp in (np.empty((0,2), int), [[-1,0]], [[0,2]], [[1,1]], [[.5,1]]):
            with self.subTest(comp=comp), self.assertRaises(ValueError):
                bradley_terry_bootstrap_ci(comp, 2, n_boot=2)
        # Seed 0 first draws the second row twice, leaving only a one-way edge.
        with self.assertRaisesRegex(ValueError, "resample"):
            bradley_terry_bootstrap_ci([[0,1],[1,0]], 2, n_boot=2, seed=0, l2_reg=0.)
        # 1. Exact 2-model closed form: W_01 = 30, W_10 = 10 -> beta_0 - beta_1 = ln(3)
        w2 = np.array([[0.0, 30.0], [10.0, 0.0]], dtype=np.float64)
        fit2 = fit_bradley_terry_mle(w2, l2_reg=0.0)
        self.assertTrue(fit2["converged"])
        self.assertAlmostEqual(float(fit2["beta"][0] - fit2["beta"][1]), math.log(3.0), places=11)
        self.assertAlmostEqual(float(np.sum(fit2["beta"])), 0.0, places=12)
        self.assertLess(fit2["grad_inf_norm"], 1e-11)

        # Elo conversion identity: 1/(1 + 10^((R_1 - R_0)/400)) == 30 / 40 = 0.75
        elo2 = bradley_terry_elo(fit2["beta"])
        p_from_elo = 1.0 / (1.0 + 10.0 ** ((elo2[1] - elo2[0]) / 400.0))
        self.assertAlmostEqual(p_from_elo, 0.75, places=12)

        # 2. Analytical gradient & Hessian vs central finite differences on 4-model matrix
        rng = np.random.default_rng(42)
        w4 = rng.integers(5, 25, size=(4, 4)).astype(np.float64)
        np.fill_diagonal(w4, 0.0)
        beta = rng.normal(0.0, 0.5, size=4)
        ll0, grad_an, hess_an = bradley_terry_loglik_and_grad(beta, w4, l2_reg=0.05)
        eps = 1e-6
        for i in range(4):
            bp, bm = beta.copy(), beta.copy()
            bp[i] += eps
            bm[i] -= eps
            llp, gp, _ = bradley_terry_loglik_and_grad(bp, w4, l2_reg=0.05)
            llm, gm, _ = bradley_terry_loglik_and_grad(bm, w4, l2_reg=0.05)
            self.assertAlmostEqual(float(grad_an[i]), (llp - llm) / (2.0 * eps), places=7)
            num_h_col = (gp - gm) / (2.0 * eps)
            self.assertTrue(np.allclose(hess_an[:, i], num_h_col, atol=1e-6))

        # 3. Exact KKT optimality on 4-model MLE: predicted wins == observed wins
        fit4 = fit_bradley_terry_mle(w4, l2_reg=0.0)
        self.assertTrue(fit4["converged"])
        self.assertLess(fit4["grad_inf_norm"], 1e-11)

        # 4. Bootstrap CI narrows when match count increases 4x
        comp_small = np.array([(0, 1)] * 18 + [(1, 0)] * 6 + [(1, 2)] * 16 + [(2, 1)] * 8 + [(0, 2)] * 20 + [(2, 0)] * 4)
        comp_large = np.tile(comp_small, (4, 1))
        ci_s = bradley_terry_bootstrap_ci(comp_small, 3, n_boot=80, seed=7)
        ci_l = bradley_terry_bootstrap_ci(comp_large, 3, n_boot=80, seed=7)
        self.assertLess(float(np.mean(ci_l["ci_width"])), float(np.mean(ci_s["ci_width"])))

    def test_rank_correlations_and_psd_safe_fad(self):
        # Exact hand-checked Spearman & Kendall values
        self.assertAlmostEqual(spearman_rank_corr([1, 2, 3, 4], [10, 20, 30, 40]), 1.0, places=12)
        self.assertAlmostEqual(spearman_rank_corr([1, 2, 3, 4], [40, 30, 20, 10]), -1.0, places=12)
        self.assertAlmostEqual(kendall_tau_a([1, 2, 3, 4], [1, 3, 2, 4]), (5 - 1) / 6.0, places=12)

        cal = proxy_calibration_and_ceiling_audit()
        self.assertLess(cal["top4_utmos_spearman"], 0.0)
        self.assertGreater(cal["top4_ttsds2_spearman"], 0.9)

        # FAD zero identity & exact analytical Gaussian check
        rng = np.random.default_rng(99)
        x = rng.standard_normal((200, 6))
        self.assertAlmostEqual(float(compute_fad_psd_safe(x, x)), 0.0, places=10)

        # Exact diagonal Gaussian FAD: shift=[1,0,0,0], std_g=[2,1,1,1] => 1^2 + (2-1)^2 = 2.0
        # Use large sample for empirical verification + rank-deficient check
        xr = rng.standard_normal((2000, 4))
        xg = rng.standard_normal((2000, 4)) * np.array([2.0, 1.0, 1.0, 1.0]) + np.array([1.0, 0.0, 0.0, 0.0])
        fad_emp = float(compute_fad_psd_safe(xr, xg))
        self.assertAlmostEqual(fad_emp, 2.0, delta=0.25)

        # Rank-deficient n=5 < d=12 must remain strictly finite & non-negative
        xr_small = rng.standard_normal((5, 12))
        xg_small = rng.standard_normal((5, 12)) + 0.5
        diag = compute_fad_psd_safe(xr_small, xg_small, return_diagnostics=True)
        self.assertTrue(math.isfinite(diag["fad"]))
        self.assertGreaterEqual(diag["fad"], 0.0)

        # P1-18: n=1 and d=1 boundary guards must stay finite and match exact 1D/point Wasserstein-2^2
        fad_n1 = float(compute_fad_psd_safe(np.array([[1.0, 2.0, 3.0]]), np.array([[4.0, 6.0, 3.0]])))
        self.assertAlmostEqual(fad_n1, 25.0, places=10)
        fad_d1 = float(compute_fad_psd_safe(np.array([[0.0], [2.0], [4.0]]), np.array([[1.0], [3.0], [5.0]])))
        self.assertAlmostEqual(fad_d1, 1.0, places=10)

        # FAD_inf extrapolation strictly reduces small-sample bias
        xr12 = rng.standard_normal((1000, 8))
        xg12 = rng.standard_normal((1000, 8)) + np.array([0.5, 0.5, 0, 0, 0, 0, 0, 0])  # true FAD = 0.5
        ex = fad_inf_extrapolation(xr12, xg12, [60, 120, 240, 480], rng, n_repeats=6)
        self.assertLess(abs(ex["fad_inf"] - 0.5), abs(ex["fad_by_n"][0] - 0.5))
        # Point clouds one unit apart have population distance 1 at all sizes.
        x0, x1 = np.zeros((4,1)), np.ones((4,1))
        for sizes in ([], [4], [4,4], [0,2], [1.5,2], [1,5]):
            with self.subTest(sizes=sizes), self.assertRaises(ValueError):
                fad_inf_extrapolation(x0, x1, sizes, rng)
        with self.assertRaises(ValueError):
            fad_inf_extrapolation(x0, x1, [2,4], rng, n_repeats=0)
        const = fad_inf_extrapolation(x0, x1, [2,4], rng)
        self.assertAlmostEqual(const["raw_intercept"], 1.)
        self.assertIsNone(const["r2_linear_fit"])


class TestCh13LicenseAndParetoSelector(unittest.TestCase):
    def test_four_layer_strictest_propagation_and_boundaries(self):
        # Single BLOCK layer overrides 3 PASS layers
        pol = {"commercial": True, "on_device_edge": False, "framework": "pipecat", "revenue_arr_usd": 5_000_000}
        res_f5 = evaluate_four_layer_license([{"name": "F5-TTS"}], pol)
        self.assertEqual(res_f5["overall_verdict"], "BLOCK")
        self.assertFalse(res_f5["shippable"])

        # Exact $10M ARR threshold on LTX-2
        r_below = evaluate_four_layer_license([{"name": "LTX-2"}], {"commercial": True, "revenue_arr_usd": 9_999_999})
        r_at = evaluate_four_layer_license([{"name": "LTX-2"}], {"commercial": True, "revenue_arr_usd": 10_000_000})
        self.assertEqual(r_below["overall_verdict"], "WARN")
        self.assertEqual(r_at["overall_verdict"], "BLOCK")

        # LiveKit framework boundary
        r_lk = evaluate_four_layer_license([{"name": "livekit-turn-detector"}], {"commercial": True, "framework": "livekit"})
        r_pc = evaluate_four_layer_license([{"name": "livekit-turn-detector"}], {"commercial": True, "framework": "pipecat"})
        self.assertTrue(r_lk["shippable"])
        self.assertFalse(r_pc["shippable"])

        # P1-18: fail CLOSED on unknown models under commercial policy, and allow OSI-approved NCSA
        r_unk = evaluate_four_layer_license([{"name": "Unlisted-Mystery-Model"}], {"commercial": True})
        self.assertEqual(r_unk["overall_verdict"], "BLOCK")
        self.assertFalse(r_unk["shippable"])
        r_ncsa = evaluate_four_layer_license(
            [{"name": "LLVM-NCSA-Tool", "code": "NCSA", "weight": "Apache-2.0", "data": "Clean-Commercial", "dep": "None"}],
            {"commercial": True},
        )
        self.assertEqual(r_ncsa["overall_verdict"], "PASS")
        self.assertTrue(r_ncsa["shippable"])

        # A JSON null is missing evidence. Only a dependency may explicitly declare "None".
        cleared = dict(name="toy", code="MIT", weight="MIT", data="MIT", dep="None")
        for layer in ("code", "weight", "data", "dep"):
            for invalid in (None, "", "  ", False, ["MIT"]):
                with self.subTest(layer=layer, invalid=invalid):
                    result = evaluate_four_layer_license([{**cleared, layer: invalid}], pol)
                    self.assertEqual(result["overall_verdict"], "BLOCK")
                    self.assertFalse(result["shippable"])
            if layer != "dep":
                self.assertFalse(evaluate_four_layer_license([{**cleared, layer: "None"}], pol)["shippable"])
        self.assertFalse(evaluate_four_layer_license([], pol)["shippable"])
        for tag in ("Unknown + CC-BY-4.0", "CC-BY-4.0 + GPL-3.0-only",
                    "Unknown + Gemma-Terms-AUP", "NVIDIA-Open-Model-LicenseX",
                    "GPL-3.0 OR Unknown", "Unknown + Community-Cap-10M-ARR"):
            stack = [{"name": "Qwen2.5-Omni-3B", "weight": tag}]
            with self.subTest(tag=tag):
                self.assertFalse(evaluate_four_layer_license(
                    stack, dict(pol, allow_strong_copyleft=True))["shippable"])
        for key in ("revenue_arr_usd", "dau"):
            for invalid in (float("nan"), float("inf"), -1, False, None):
                with self.subTest(key=key, value=invalid), self.assertRaises(ValueError):
                    evaluate_four_layer_license([cleared], {key: invalid})
        for override in ({}, {"weight": None}, {"weight": "Unknown"}):
            stack = [{"name": "Qwen2.5-Omni-3B", **override}]
            self.assertFalse(evaluate_four_layer_license(stack, pol)["shippable"])
        self.assertFalse(evaluate_four_layer_license([dict(name="toy", code="MIT", weight="MIT", data="MIT")], pol)["shippable"])
        for flag in ("commercial", "on_device_edge", "allow_custom_aup",
                     "allow_strong_copyleft", "baichuan_written_license"):
            with self.subTest(flag=flag), self.assertRaises(ValueError):
                evaluate_four_layer_license([cleared], {flag: "false"})

    def test_pareto_frontier_dominance_invariants(self):
        scenarios = build_selection_scenarios()
        for name, sc in scenarios.items():
            res = pareto_frontier_select(sc["candidates"], sc["constraints"], sc["objectives"])
            self.assertEqual(res["n_feasible"] + res["n_rejected"] + res["n_pending_constraints"],
                             res["n_total"], msg=name)
            self.assertFalse(set(res["pending_constraints"]) & set(res["feasible_names"]), msg=name)
            self.assertFalse(set(res["pending_measurements"]) & set(res["pareto_names"]), msg=name)
            self.assertGreaterEqual(res["n_pareto"], 1, msg=name)
            # No Pareto candidate may appear in dominated_by
            for p_name in res["pareto_names"]:
                self.assertNotIn(p_name, res["dominated_by"], msg=name)
            # Every dominated candidate must have at least one dominator
            for dom_name, doms in res["dominated_by"].items():
                self.assertGreaterEqual(len(doms), 1, msg=f"{name}:{dom_name}")
            # Every rejected candidate must have >= 1 reason
            for rej in res["rejected"]:
                self.assertGreaterEqual(len(rej["reasons"]), 1, msg=name)

        for required in (True, False):
            candidates = [
                dict(name="match", ok=required, score=1), dict(name="opposite", ok=not required, score=2),
                dict(name="missing", score=3), dict(name="null", ok=None, score=4),
                dict(name="text", ok="false", score=5), dict(name="int", ok=int(required), score=6),
            ]
            result = pareto_frontier_select(candidates, {"require_ok": required}, [("score", "max")])
            self.assertEqual(result["pareto_names"], ["match"])
            self.assertEqual(result["pending_constraints"], {"missing": ["ok"], "null": ["ok"]})
            self.assertEqual({r["name"] for r in result["rejected"]}, {"opposite", "text", "int"})
        with self.assertRaises(ValueError):
            pareto_frontier_select([], {"require_ok": "false"}, [("score", "max")])

    def test_e13_experiments_determinism_and_runtime_budget(self):
        t0 = time.perf_counter()
        r1 = run_all_experiments()
        elapsed = time.perf_counter() - t0
        r2 = run_all_experiments()
        self.assertEqual(r1, r2)
        expected_keys = {f"E14-{i:02d}" for i in range(1, 17)}
        self.assertEqual(set(r1.keys()), expected_keys)
        self.assertLess(elapsed, 2.0, msg=f"Ch13 experiments took {elapsed:.3f}s > 2.0s budget")


if __name__ == "__main__":
    unittest.main()
