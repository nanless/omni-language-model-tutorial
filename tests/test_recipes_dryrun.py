"""Regression tests for all 10 single-GPU A800 / live recipes and Ch34 hardcases slot.

Verifies:
  1. All 10 recipes are registered in `codes.recipes.RECIPE_REGISTRY` and run cleanly
     under pure-CPU `--mode dry-run` (stdlib + NumPy only, zero external GPU deps).
  2. Fail-closed hardware dispatch: `--arch sm_80 --dtype fp8_native` and `--cuda-tag cu130`
     are rejected across GPU recipes; valid `sm_89` FP8 and `sm_120` NVFP4 succeed.
  3. Core algorithmic/numerical invariants for r01..r08, eval_bench, and live_mic_100loc
     (including strict `<= 120` LOC cap on `live_mic_100loc.py`).
  4. Zero-fabrication contract on `assets/eval_recipes/ch34_hardcases_diff.jsonl`
     (all 5 audio files exist on disk, sha256 verified, no fake measured_local_gpu outputs).
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from codes.recipes import RECIPE_REGISTRY, validate_hardware_policy  # noqa: E402

ALL_10_SCRIPTS = [
    "codes/recipes/r01_whisper_lora_sft_a800.py",
    "codes/recipes/r02_qwen_omni_thinker_sft_a800.py",
    "codes/recipes/r03_qwen_omni_grpo_mgrd_a800.py",
    "codes/recipes/r04_parakeet_tdt_streaming_export.py",
    "codes/recipes/r05_diarizen_redimnet_pipeline.py",
    "codes/recipes/r06_vllm_omni_serving_a800.py",
    "codes/recipes/r07_sarsteer_audiosae_guard_a800.py",
    "codes/recipes/r08_codec_vocoder_hetero_quant.py",
    "codes/recipes/eval_bench.py",
    "codes/recipes/live_mic_100loc.py",
]

GPU_POLICY_SCRIPTS = ALL_10_SCRIPTS[:-1]  # r01..r08 + eval_bench


def _run_script(rel_path: str, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(REPO_ROOT / rel_path), *args],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


class TestRecipesDryRun(unittest.TestCase):
    def test_registry_has_all_10_recipes_and_files_exist(self) -> None:
        self.assertEqual(len(RECIPE_REGISTRY), 10)
        registered_paths = {meta["script_path"] for meta in RECIPE_REGISTRY.values()}
        self.assertEqual(registered_paths, set(ALL_10_SCRIPTS))
        for rel in ALL_10_SCRIPTS:
            self.assertTrue((REPO_ROOT / rel).is_file(), f"Missing script: {rel}")

    def test_hardware_policy_unit_rules(self) -> None:
        # sm_80 valid dtypes
        for dt in ("bf16", "fp32", "tf32", "w4a16_marlin", "w8a16_marlin"):
            res = validate_hardware_policy("sm_80", dt, "cu124")
            self.assertTrue(res["policy_ok"])
        # sm_80 rejects native FP8, NVFP4, and cu130
        for bad_dt in ("fp8_native", "fp8", "nvfp4"):
            with self.assertRaises(ValueError):
                validate_hardware_policy("sm_80", bad_dt, "cu124")
        with self.assertRaises(ValueError):
            validate_hardware_policy("sm_80", "bf16", "cu130")
        # sm_89 allows FP8, rejects NVFP4
        self.assertTrue(validate_hardware_policy("sm_89", "fp8", "cu124")["policy_ok"])
        with self.assertRaises(ValueError):
            validate_hardware_policy("sm_89", "nvfp4", "cu124")
        # sm_120 allows NVFP4
        self.assertTrue(validate_hardware_policy("sm_120", "nvfp4", "cu128")["policy_ok"])

    def test_all_10_scripts_dry_run_succeed(self) -> None:
        for rel in ALL_10_SCRIPTS:
            with self.subTest(script=rel):
                proc = _run_script(rel, "--mode", "dry-run")
                self.assertEqual(
                    proc.returncode,
                    0,
                    f"{rel} failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
                )
                data = json.loads(proc.stdout)
                self.assertEqual(data["status"], "ok")
                self.assertEqual(data["mode"], "dry-run")

    def test_sm80_fail_closed_rejects_fp8_native_and_cu130(self) -> None:
        for rel in GPU_POLICY_SCRIPTS:
            with self.subTest(script=rel, case="fp8_native"):
                proc = _run_script(rel, "--mode", "dry-run", "--arch", "sm_80", "--dtype", "fp8_native")
                self.assertNotEqual(proc.returncode, 0, f"{rel} MUST reject sm_80 + fp8_native")
                combined = proc.stdout + proc.stderr
                self.assertIn("FAIL-CLOSED", combined)
                self.assertIn("sm_80", combined)
            with self.subTest(script=rel, case="cu130"):
                proc = _run_script(rel, "--mode", "dry-run", "--arch", "sm_80", "--cuda-tag", "cu130")
                self.assertNotEqual(proc.returncode, 0, f"{rel} MUST reject cu130")
                combined = proc.stdout + proc.stderr
                self.assertIn("cu130", combined)

    def test_r01_whisper_lora_invariants(self) -> None:
        proc = _run_script("codes/recipes/r01_whisper_lora_sft_a800.py", "--mode", "dry-run")
        self.assertEqual(proc.returncode, 0)
        data = json.loads(proc.stdout)
        self.assertTrue(data["specimen_loaded"])
        self.assertEqual(data["tensor_contract"]["lora_step0_max_abs_delta"], 0.0)
        self.assertGreater(data["tensor_contract"]["lora_step1_rms_delta"], 0.0)
        self.assertTrue(data["tensor_contract"]["loss_finite"])
        self.assertTrue(data["vram_budget"]["fits_a800_80gb"])

    def test_r02_qwen_omni_packing_and_vram_envelope(self) -> None:
        proc = _run_script("codes/recipes/r02_qwen_omni_thinker_sft_a800.py", "--mode", "dry-run")
        self.assertEqual(proc.returncode, 0)
        data = json.loads(proc.stdout)
        pk = data["packing_contract"]
        self.assertEqual(pk["audio_token_rate_hz"], 25.0)
        self.assertEqual(pk["total_audio_pad_tokens"], 660)
        self.assertEqual(pk["cross_sample_leakage"], 0)
        self.assertTrue(pk["audio_pad_masked_with_neg100"])
        self.assertTrue(pk["segmented_rope_resets_ok"])
        vram = data["vram_budget"]
        self.assertTrue(
            vram["within_target_27_1_to_33_7_gib"],
            f"Expected VRAM in [27.1, 33.7] GiB, got {vram['total_estimated_vram_gib']}",
        )

    def test_r02_qwen3_omni_12p5hz_audio_pad_count(self) -> None:
        proc = _run_script(
            "codes/recipes/r02_qwen_omni_thinker_sft_a800.py",
            "--mode",
            "dry-run",
            "--variant",
            "qwen3_omni_30b_a3b",
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        pk = data["packing_contract"]
        self.assertEqual(pk["audio_token_rate_hz"], 12.5)
        self.assertEqual(pk["total_audio_pad_tokens"], 330)
        self.assertEqual(pk["cross_sample_leakage"], 0)
        self.assertTrue(pk["audio_pad_masked_with_neg100"])
        self.assertTrue(pk["segmented_rope_resets_ok"])

    def test_r03_grpo_dapo_gspo_mgrd_invariants(self) -> None:
        proc = _run_script("codes/recipes/r03_qwen_omni_grpo_mgrd_a800.py", "--mode", "dry-run")
        self.assertEqual(proc.returncode, 0)
        data = json.loads(proc.stdout)
        rl = data["rl_verification"]
        self.assertEqual(rl["dapo_filter"]["dropped_zero_variance_group_ids"], [0, 1])
        self.assertTrue(rl["mgrd_gate"]["shortcut_blocked"])
        # Distinguish engineering CF-Gate vs Step-Audio-R1 (2511.15848) true MGRD
        cf = rl["cf_gate"]
        self.assertAlmostEqual(cf["theta_grd"], 0.50)
        self.assertAlmostEqual(cf["theta_delta_p"], 0.25)
        self.assertTrue(cf["shortcut_blocked"])
        paper_mgrd = rl["step_audio_r1_mgrd_filter"]
        self.assertEqual(paper_mgrd["paper_arxiv_id"], "2511.15848")
        self.assertEqual(paper_mgrd["pass_at_8_range"], [3, 6])
        self.assertEqual(paper_mgrd["kept_sample_ids"], [2, 3])
        self.assertEqual(paper_mgrd["reward_formula"], "0.8 * Acc + 0.2 * Fmt")
        self.assertAlmostEqual(rl["gspo_objective"]["clip_high"], 4e-4)
        self.assertGreaterEqual(rl["gspo_objective"]["num_clipped_trajectories"], 1)
        self.assertTrue(rl["gspo_objective"]["loss_finite"])
        # Verify --cf-theta-grd and backward-compat alias --mgrd-theta-g
        p_alias = _run_script("codes/recipes/r03_qwen_omni_grpo_mgrd_a800.py", "--mode", "dry-run", "--mgrd-theta-g", "0.60")
        self.assertEqual(p_alias.returncode, 0)
        self.assertAlmostEqual(json.loads(p_alias.stdout)["rl_verification"]["cf_gate"]["theta_grd"], 0.60)
        p_new = _run_script("codes/recipes/r03_qwen_omni_grpo_mgrd_a800.py", "--mode", "dry-run", "--cf-theta-grd", "0.55")
        self.assertEqual(p_new.returncode, 0)
        self.assertAlmostEqual(json.loads(p_new.stdout)["rl_verification"]["cf_gate"]["theta_grd"], 0.55)

    def test_r04_parakeet_streaming_parity(self) -> None:
        proc = _run_script("codes/recipes/r04_parakeet_tdt_streaming_export.py", "--mode", "dry-run")
        self.assertEqual(proc.returncode, 0)
        data = json.loads(proc.stdout)
        self.assertTrue(data["specimen_loaded"])
        self.assertTrue(data["streaming_parity"]["parity_pass"])
        self.assertLess(data["streaming_parity"]["max_abs_diff"], 1e-5)
        self.assertGreater(data["tdt_skip_simulation"]["decoder_step_speedup_x"], 1.0)

    def test_r05_diarizen_redimnet_rttm(self) -> None:
        proc = _run_script("codes/recipes/r05_diarizen_redimnet_pipeline.py", "--mode", "dry-run")
        self.assertEqual(proc.returncode, 0)
        data = json.loads(proc.stdout)
        self.assertTrue(data["rttm_export"]["valid_rttm_format"])
        self.assertGreaterEqual(data["rttm_export"]["line_count"], 2)
        self.assertTrue(data["redimnet2_verification"]["verification_match_correct"])
        self.assertGreater(data["diarizen_s80"]["overlap_frames_detected"], 0)

    def test_r06_vllm_omni_serving_dispatch(self) -> None:
        proc_a800 = _run_script("codes/recipes/r06_vllm_omni_serving_a800.py", "--mode", "dry-run", "--arch", "sm_80", "--dtype", "w4a16_marlin")
        self.assertEqual(proc_a800.returncode, 0)
        d80 = json.loads(proc_a800.stdout)
        self.assertEqual(d80["gqa_8b_kv_budget"]["active_kv_dtype"], "bf16")
        self.assertTrue(d80["epd_async_pipeline"]["ttfa_targets_first_playable_pcm"])
        self.assertTrue(d80["gqa_8b_kv_budget"]["target_concurrency_fits"])

        # Cross-arch valid dispatches: sm_89 FP8 and sm_120 NVFP4
        proc_4090 = _run_script("codes/recipes/r06_vllm_omni_serving_a800.py", "--mode", "dry-run", "--arch", "sm_89", "--dtype", "fp8")
        self.assertEqual(proc_4090.returncode, 0)
        self.assertEqual(json.loads(proc_4090.stdout)["gqa_8b_kv_budget"]["active_kv_dtype"], "fp8")

        proc_bw = _run_script("codes/recipes/r06_vllm_omni_serving_a800.py", "--mode", "dry-run", "--arch", "sm_120", "--dtype", "nvfp4")
        self.assertEqual(proc_bw.returncode, 0)
        self.assertEqual(json.loads(proc_bw.stdout)["hardware"]["dtype"], "nvfp4")

    def test_r07_sarsteer_and_audiosae_guard(self) -> None:
        proc = _run_script("codes/recipes/r07_sarsteer_audiosae_guard_a800.py", "--mode", "dry-run")
        self.assertEqual(proc.returncode, 0)
        data = json.loads(proc.stdout)
        gv = data["guard_verification"]
        self.assertTrue(gv["sarsteer_svd_guard"]["zero_benign_drift_verified"])
        self.assertLess(gv["sarsteer_svd_guard"]["benign_subspace_max_drift"], 1e-10)
        self.assertGreater(gv["audiosae_topk"]["hallucination_reduction_pct"], 70.0)
        self.assertTrue(gv["hook_spec_contract"]["token_mask_isolation_verified"])
        # Over-steering gamma > 1.8 must fail closed
        proc_bad = _run_script("codes/recipes/r07_sarsteer_audiosae_guard_a800.py", "--mode", "dry-run", "--gamma", "2.1")
        self.assertNotEqual(proc_bad.returncode, 0)

    def test_r07_batch_topk_exact_zero_and_gamma_1p20_sign_flip(self) -> None:
        # Default batch_topk + gamma=1.0 zeros hallucination cleanly with zero sign flip
        proc_default = _run_script("codes/recipes/r07_sarsteer_audiosae_guard_a800.py", "--mode", "dry-run")
        self.assertEqual(proc_default.returncode, 0, proc_default.stderr)
        sae_def = json.loads(proc_default.stdout)["guard_verification"]["audiosae_topk"]
        self.assertEqual(sae_def["sae_mode"], "batch_topk")
        self.assertAlmostEqual(sae_def["gamma"], 1.0)
        self.assertAlmostEqual(sae_def["hallucination_signed_proj_before"], 2.5, places=4)
        self.assertAlmostEqual(sae_def["hallucination_signed_proj_after"], 0.0, places=4)
        self.assertFalse(sae_def["over_subtract_sign_flip"])

        # Explicit --gamma 1.20 on zero-shrinkage batch_topk exposes -0.5 over-subtraction sign flip
        proc_over = _run_script(
            "codes/recipes/r07_sarsteer_audiosae_guard_a800.py",
            "--mode",
            "dry-run",
            "--gamma",
            "1.20",
        )
        self.assertEqual(proc_over.returncode, 0, proc_over.stderr)
        sae_over = json.loads(proc_over.stdout)["guard_verification"]["audiosae_topk"]
        self.assertTrue(sae_over["over_subtract_sign_flip"])
        self.assertLess(sae_over["hallucination_signed_proj_after"], -0.4)

        # Direct unit check of (M, d) + token_mask residual-preserving hook factory
        import numpy as np
        from codes.recipes.r07_sarsteer_audiosae_guard_a800 import build_audiosae_sarsteer_hook_spec

        w_dec_md = np.eye(8, dtype=np.float64)
        q_safe = np.eye(8, 2, dtype=np.float64)
        v_ref = np.array([0.8, 0.0, 0.6, 0.0, 0.0, 0.0, 0.0, 0.0])
        spec = build_audiosae_sarsteer_hook_spec(
            w_dec_md,
            [3],
            gamma=1.0,
            sae_mode="batch_topk",
            top_k=4,
            q_safe=q_safe,
            v_refusal=v_ref,
            eta=0.5,
        )
        self.assertEqual(spec["layout"], "(M, d)")
        self.assertLess(spec["sarsteer_ortho_drift"], 1e-12)
        h = np.zeros((1, 3, 8), dtype=np.float64)
        h[0, :, 0] = 1.5
        h[0, :, 3] = 2.5
        mask = np.array([[False, True, False]])
        out = spec["apply_hook"](h, token_mask=mask)
        np.testing.assert_allclose(out[0, 0], h[0, 0], atol=1e-12)
        np.testing.assert_allclose(out[0, 2], h[0, 2], atol=1e-12)
        self.assertAlmostEqual(float(out[0, 1, 3]), 0.0, places=12)
        self.assertAlmostEqual(float(out[0, 1, 0]), 1.5, places=12)
        self.assertAlmostEqual(float(out[0, 1, 2]), 0.5, places=12)

    def test_r08_codec_vocoder_hetero_quant(self) -> None:
        proc = _run_script("codes/recipes/r08_codec_vocoder_hetero_quant.py", "--mode", "dry-run")
        self.assertEqual(proc.returncode, 0)
        data = json.loads(proc.stdout)
        self.assertTrue(data["specimen_loaded"])
        self.assertTrue(data["sibilant_quant_probe"]["hetero_beats_naive_int4"])
        self.assertGreater(data["sibilant_quant_probe"]["hf_lsd_improvement_db"], 1.0)

    def test_eval_bench_list_angles_and_recipe_flags(self) -> None:
        proc = _run_script("codes/recipes/eval_bench.py", "--list-angles")
        self.assertEqual(proc.returncode, 0)
        data = json.loads(proc.stdout)
        self.assertEqual(data["angle_count"], 16)
        self.assertEqual(data["benchmark_count"], 60)
        self.assertTrue(data["no_hardcoded_scores"])

        # Verify command-template flags (e.g. Q-21 --text-only-ablation, Q-56 --granularity 160ms)
        p21 = _run_script("codes/recipes/eval_bench.py", "--mode", "dry-run", "--recipe", "Q-21", "--text-only-ablation")
        self.assertEqual(p21.returncode, 0)
        d21 = json.loads(p21.stdout)
        self.assertEqual(d21["registry_integrity"]["selected_ids"], ["Q-21"])
        self.assertTrue(d21["ar01_masking_gate"]["grounded_model_probe"]["gate_pass"])
        self.assertTrue(d21["ar01_masking_gate"]["shortcut_model_probe"]["shortcut_caught"])
        self.assertTrue(d21["hardcases_audit"]["all_audio_files_exist"])
        self.assertTrue(d21["hardcases_audit"]["zero_fabrication_grades_ok"])

        p56 = _run_script("codes/recipes/eval_bench.py", "--mode", "dry-run", "--recipe", "Q-56", "--granularity", "160ms")
        self.assertEqual(p56.returncode, 0)

    def test_live_mic_100loc_line_cap_and_vad(self) -> None:
        path = REPO_ROOT / "codes/recipes/live_mic_100loc.py"
        line_count = len(path.read_text(encoding="utf-8").splitlines())
        self.assertLessEqual(line_count, 120, f"live_mic_100loc.py has {line_count} lines (> 120)")

        proc = _run_script("codes/recipes/live_mic_100loc.py", "--mode", "dry-run")
        self.assertEqual(proc.returncode, 0)
        data = json.loads(proc.stdout)
        self.assertEqual(data["sample_rate"], 16000)
        self.assertGreater(data["speech_chunks"], 10)
        event_names = [e["event"] for e in data["vad_events"]]
        self.assertIn("speech_start", event_names)
        self.assertIn("speech_end", event_names)

    def test_ch34_hardcases_diff_zero_fabrication_and_disk_integrity(self) -> None:
        jsonl_path = REPO_ROOT / "assets/eval_recipes/ch34_hardcases_diff.jsonl"
        self.assertTrue(jsonl_path.is_file())
        lines = [ln for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertEqual(len(lines), 5)

        expected_axes = {
            "code_switching",
            "strong_reverb_noise",
            "paralinguistic_sarcasm",
            "overlapping_bargein",
            "tone_numeral_entity",
        }
        seen_axes: set[str] = set()
        seen_ids: list[str] = []

        for line in lines:
            row = json.loads(line)
            seen_ids.append(row["case_id"])
            seen_axes.add(row["difficulty_axis"])

            # Zero-fabrication evidence grade check
            self.assertIn(row["evidence_grade"], ("analytical_reference_slot", "literature_reported"))
            self.assertNotEqual(row["evidence_grade"], "measured_local_gpu")
            self.assertEqual(row["measured_outputs"], [])

            # Disk existence & SHA-256 verification
            audio_file = REPO_ROOT / row["audio_path"]
            self.assertTrue(audio_file.is_file(), f"Audio missing on disk: {row['audio_path']}")
            actual_sha = hashlib.sha256(audio_file.read_bytes()).hexdigest()
            self.assertEqual(actual_sha, row["audio_sha256"], f"SHA mismatch for {row['case_id']}")

            # A800 replay contract completeness
            contract = row["a800_replay_contract"]
            self.assertEqual(contract["temperature"], 0.0)
            self.assertEqual(contract["seed"], 42)
            self.assertGreaterEqual(len(contract["model_ids"]), 3)
            self.assertGreaterEqual(len(contract["fields_to_populate"]), 5)

        self.assertEqual(seen_ids, ["HC-01", "HC-02", "HC-03", "HC-04", "HC-05"])
        self.assertEqual(seen_axes, expected_axes)


if __name__ == "__main__":
    unittest.main()
