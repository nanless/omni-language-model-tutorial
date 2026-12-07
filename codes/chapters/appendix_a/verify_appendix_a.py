"""Appendix A zero-GPU verification runner for E19-01..E19-15.

Run from repository root:
    .venv/bin/python -m codes.chapters.appendix_a.verify_appendix_a
"""
from __future__ import annotations

import json
import time

from codes.chapters.appendix_a.core.numerical_traps import run_all_traps


def verify_all() -> dict:
    """Execute and assert all 15 Appendix A trap invariants."""
    t0 = time.perf_counter()
    res = run_all_traps()

    assert res["E19-01"]["naive_fp16_has_nan"] and res["E19-01"]["naive_fp64_has_nan"]
    assert res["E19-01"]["safe_fp64_max_err"] < 1e-14

    assert res["E19-02"]["naive_has_neg_inf"]
    assert res["E19-02"]["dynamic_range_tiny_nats"] > res["E19-02"]["dynamic_range_clamped_nats"] * 2.0

    assert res["E19-03"]["max_center_diff_hz"] > 40.0
    assert res["E19-03"]["log_mel_mae_nats"] > 1.0

    assert res["E19-04"]["naive_postshift_unique_count"] == 3
    assert res["E19-04"]["naive_overshoot_unique_count"] == 5
    assert res["E19-04"]["preshift_unique_count"] == 4
    assert res["E19-04"]["preshift_mean_symmetry_err"] < 1e-12
    assert res["E19-04"]["mentzer_unique_count"] == 4
    assert abs(res["E19-04"]["mentzer_zero_input_val"]) < 1e-12

    assert res["E19-05"]["buggy_reshape_snr_db"] < 0.0
    assert res["E19-05"]["swapaxes_roundtrip_err"] == 0.0

    assert res["E19-06"]["otcfm_endpoint_err"] < 1e-14
    assert abs(res["E19-06"]["sign_flip_endpoint_err"] - res["E19-06"]["theoretical_2x_chord_err"]) < 1e-5

    assert res["E19-07"]["converted_equivalence_err"] < 1e-14
    assert res["E19-07"]["buggy_velocity_l2_err"] > 1.0

    assert res["E19-08"]["false_realtime_claim"]
    assert res["E19-08"]["accumulated_queue_lag_10s_ms"] == 2500.0

    assert abs(res["E19-09"]["gib_vs_gb_pct"] - 7.3742) < 1e-3
    assert abs(res["E19-09"]["kbps_vs_KiBps_error_factor"] - 8.192) < 1e-3

    assert res["E19-10"]["sim_r_inflation"] > 0.1
    assert res["E19-10"]["analytic_match_err"] < 1e-12

    assert res["E19-11"]["correct_matches_expected"]
    assert res["E19-11"]["buggy_corrupt_count"] == 3

    assert res["E19-12"]["causal_future_leak_max"] == 0.0
    assert res["E19-12"]["symmetric_future_leak_max"] > 0.1

    assert res["E19-13"]["same_base_shift_invariance_err"] < 1e-13
    assert res["E19-13"]["mixed_base_shift_invariance_err"] > 0.02
    assert res["E19-13"]["score_lag_3000_theta_1m"] > 0.5 > 0.0 > res["E19-13"]["score_lag_3000_theta_10k"]

    assert res["E19-14"]["corrupted_head_count"] == 4
    assert res["E19-14"]["max_abs_err"] == 4.0

    assert res["E19-15"]["wer_whisper_en_pct"] == 0.0
    assert res["E19-15"]["phantom_swing_pp"] > 50.0

    elapsed = time.perf_counter() - t0
    return {"elapsed_s": round(elapsed, 4), "count": len(res), "results": res}


def main() -> int:
    report = verify_all()
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
