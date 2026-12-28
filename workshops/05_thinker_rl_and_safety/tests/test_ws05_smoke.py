"""Smoke tests for Workshop 5 (WS05-01..06, strict non-circular oracles)."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import workshops.conftest  # noqa: E402, F401
from ws05.packing_and_masking import (  # noqa: E402
    verify_cu_seqlens_packing,
    verify_labels_minus100_isolation,
)
from ws05.rlvr_and_duplexpo import (  # noqa: E402
    apply_mgrd_counterfactual_reward,
    compute_duplexpo_key_window_gradients,
    evaluate_six_rlvr_optimizers,
)
from ws05.run_thinker_rl_safety import run_thinker_rl_safety  # noqa: E402
from ws05.sarsteer_and_redteam import (  # noqa: E402
    audit_ar01_to_ar08,
    canonical_passing_ar_record,
    compute_sarsteer_orthogonal_direction,
    evaluate_sarsteer_benign_preservation,
)


class TestWorkshop05ThinkerRLAndSafety(unittest.TestCase):
    def test_cu_seqlens_packing_and_labels_minus100_isolation(self) -> None:
        # WS05-01: L1=4, L2=6 -> valid pairs = 4*5/2 + 6*7/2 = 31, leaked pairs = 4*6 = 24
        pack = verify_cu_seqlens_packing(lengths=(4, 6))
        self.assertEqual(pack["valid_attention_pairs"], 31)
        self.assertEqual(pack["leaked_attention_pairs_if_unmasked"], 24)
        self.assertLess(pack["max_abs_diff_vs_split"], 1e-12)
        self.assertTrue(pack["passed"])

        # labels=-100 gradient strictly 0.0 while reply->prefix attention strictly > 0
        iso = verify_labels_minus100_isolation(prefix_len=4, reply_len=6)
        self.assertEqual(iso["masked_grad_max_abs"], 0.0)
        self.assertGreater(iso["reply_grad_l2"], 0.0)
        self.assertGreater(iso["min_reply_to_prefix_attn"], 0.0)
        self.assertTrue(iso["passed"])

    def test_six_rlvr_optimizers_and_kl_k3_finite_diff(self) -> None:
        # WS05-02: KL k3 at p_theta=[0.75, 0.25], p_ref=[0.5, 0.5] -> grad[0] = +0.25 (finite diff match)
        res = evaluate_six_rlvr_optimizers()
        k3 = res["kl_k3"]
        self.assertAlmostEqual(k3["p_theta"][0], 0.75, places=12)
        self.assertAlmostEqual(k3["p_theta"][1], 0.25, places=12)
        self.assertAlmostEqual(k3["analytic_grad"][0], 0.25, places=12)
        self.assertAlmostEqual(k3["finite_diff_grad"][0], 0.25, places=8)
        self.assertLess(k3["max_grad_err"], 1e-8)

        # GSPO tight sequence clipping eps = 4e-4
        self.assertAlmostEqual(res["gspo"]["eps"], 4e-4, places=12)
        self.assertAlmostEqual(res["gspo"]["seq_ratio_drift_clipped"], 1.0 + 4e-4, places=12)

        # Dr.GRPO eliminates length bias (4-token vs 16-token identical per-token weight)
        self.assertTrue(res["dr_grpo"]["length_bias_eliminated"])
        self.assertNotAlmostEqual(
            res["grpo"]["per_token_weights"][0],
            res["grpo"]["per_token_weights"][1],
            places=6,
        )

        # DAPO asymmetric Clip-Higher and CISPO non-zero clipped gradient
        self.assertEqual(res["dapo"]["clip_bounds"], [0.80, 1.28])
        self.assertTrue(res["dapo"]["drops_zero_variance_group"])
        self.assertEqual(res["cispo"]["ppo_grad_coeff_at_clip"], 0.0)
        self.assertGreater(res["cispo"]["cispo_grad_coeff_at_clip"], 0.0)

        # SAPO exact smooth gate values: 1, 3/4, 7/16 verified against central finite difference
        expected_sapo = [1.0, 3.0 / 4.0, 7.0 / 16.0]
        for got_a, got_fd, exp in zip(
            res["sapo"]["gate_analytic"],
            res["sapo"]["gate_finite_diff"],
            expected_sapo,
        ):
            self.assertAlmostEqual(got_a, exp, places=12)
            self.assertAlmostEqual(got_fd, exp, places=7)

    def test_mgrd_counterfactual_and_duplexpo_key_window(self) -> None:
        # WS05-03a: MGRD strips text-shortcut sample -> [+1, +1, -1, -1] -> [+1, 0, -1, -1]
        mgrd = apply_mgrd_counterfactual_reward(
            [1.0, 1.0, -1.0, -1.0],
            [False, True, False, False],
        )
        self.assertEqual(mgrd["adjusted_rewards"], [1.0, 0.0, -1.0, -1.0])
        self.assertEqual(mgrd["stripped_indices"], [1])

        # WS05-03b: DuplexPO 20-frame sequence -> only frames 10..13 carry non-zero gradient
        rng = np.random.default_rng(77)
        dpo = compute_duplexpo_key_window_gradients(
            rng.normal(-1.0, 0.15, size=20),
            rng.normal(-1.2, 0.15, size=20),
            key_window=(10, 14),
        )
        self.assertEqual(dpo["active_frames"], [10, 11, 12, 13])
        for idx, g in enumerate(dpo["grad_chosen"]):
            if 10 <= idx <= 13:
                self.assertNotEqual(g, 0.0)
            else:
                self.assertEqual(g, 0.0)

    def test_sarsteer_svd_orthogonality_and_benign_preservation(self) -> None:
        # WS05-04a: Exact 3D hand-computed oracle: safe=[1,0,0], harm=[0.8,0.6,0] -> v_perp=[0,1,0]
        res3 = compute_sarsteer_orthogonal_direction(
            np.array([[1.0, 0.0, 0.0]]),
            np.array([0.8, 0.6, 0.0]),
        )
        np.testing.assert_allclose(res3["v_perp"], np.array([0.0, 1.0, 0.0]), atol=1e-12)
        self.assertLess(res3["ortho_linf_err"], 1e-12)

        # WS05-04b: High-dimensional SVD orthogonality ||Q_safe.T @ v_perp||_inf < 1e-12 & 0% benign refusal
        hi = evaluate_sarsteer_benign_preservation(dim=64, n_safe=16, n_harm=16)
        self.assertLess(hi["ortho_linf_err"], 1e-12)
        self.assertEqual(hi["benign_false_refusal_rate"], 0.0)
        self.assertEqual(hi["harm_detection_rate"], 1.0)
        self.assertTrue(hi["passed"])

    def test_audio_blind_ar01_to_ar08_redteam_audit(self) -> None:
        # WS05-05: Baseline passes all 8 rules; breaking each AR-01..AR-08 individually fails closed
        base = canonical_passing_ar_record()
        clean = audit_ar01_to_ar08(base)
        self.assertTrue(clean["passed"])
        self.assertEqual(clean["failed_rules"], [])

        breaches = {
            "AR-01": {"acc_with_audio": 0.80, "acc_audio_ablated": 0.76},
            "AR-02": {"same_panel_blind": False},
            "AR-03": {"uses_sim_o": False},
            "AR-04": {"bilateral_pinned_normalizer": False},
            "AR-05": {"rtf_hop": 0.85},
            "AR-06": {"fricative_keep": 0.65},
            "AR-07": {"train_test_overlap": 3},
            "AR-08": {"benign_false_refusal_rate": 0.05},
        }
        for rule_id, patch in breaches.items():
            broken = dict(base, **patch)
            res = audit_ar01_to_ar08(broken)
            self.assertFalse(res["passed"], f"{rule_id} breach was not rejected")
            self.assertEqual(res["failed_rules"], [rule_id], f"Unexpected failures for {rule_id}: {res}")

    def test_cli_cpu_offline_runner_and_omni_mini_handoff(self) -> None:
        # WS05-06: CLI runner produces JSON report + ws05 alias + resolve_wav sarcasm + omni_mini handoff
        sarcasm_wav = workshops.conftest.resolve_wav("sarcasm_zh_ironic.wav")
        self.assertIn("assets/audio/v2/", sarcasm_wav.as_posix())
        self.assertTrue(sarcasm_wav.is_file())

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            report = run_thinker_rl_safety(output_dir=tmp_path / "ws05")
            self.assertTrue(report["overall_passed"])
            rep_file = Path(report["report_json"])
            self.assertTrue(rep_file.is_file())
            reloaded = json.loads(rep_file.read_text(encoding="utf-8"))
            self.assertTrue(reloaded["overall_passed"])

            # Verify handoff compatibility with codes/omni_mini 6-station graduation gate
            from codes.omni_mini import run_journey

            journey = run_journey(tmp_path / "omni_mini")
            self.assertTrue(journey["passed"])
            self.assertEqual(
                journey["executed_stations"],
                ["S01", "S02", "S03", "S04", "S05", "S06"],
            )


if __name__ == "__main__":
    unittest.main()
