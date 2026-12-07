"""Appendix B zero-GPU verification runner for 6-layer triage & E20-01..E20-12.

Run from repository root:
    .venv/bin/python -m codes.chapters.appendix_b.verify_appendix_b
"""
from __future__ import annotations

import json
import time

from codes.chapters.appendix_b.core.cascade_triage import (
    run_all_capstones,
    run_six_layer_triage_suite,
)


def verify_all() -> dict:
    """Execute and assert all 12 Appendix B capstone diagnostics and 6-layer triage rules."""
    t0 = time.perf_counter()
    triage = run_six_layer_triage_suite()
    res = run_all_capstones()

    assert triage["accuracy"] == 1.0 and triage["correct"] == 12

    assert not res["E20-01"]["healthy_triggers_vad"] and res["E20-01"]["bypass_triggers_vad"]
    assert res["E20-02"]["hfp_pstn_3p4k_fric_retained"] == 0.0
    assert res["E20-02"]["webrtc_24k_fric_retained"] == 1.0
    assert res["E20-03"]["sem_1cb_f0_rmse_cents"] > 200.0
    assert res["E20-03"]["split_rvq_f0_rmse_cents"] < 25.0
    assert res["E20-04"]["jump_reduction_factor"] > 10.0
    assert res["E20-05"]["exceeds_bt1359_window"]
    assert res["E20-05"]["tmrope_exact_round_max_err_ms"] <= 20.0
    assert res["E20-06"]["rope_shift_lag_err"] < 1e-11
    assert res["E20-06"]["rope_unshifted_bug_err"] > 0.1
    assert res["E20-07"]["grpo_collapse_p95_pct"] > 60.0
    assert res["E20-07"]["audio_attn_share_900tok"] < 0.15
    assert res["E20-08"]["red_line_2_alarm"]
    assert res["E20-09"]["phantom_unplayed_ratio"] == 0.85
    assert res["E20-09"]["fenced_stale_count"] == 1
    assert res["E20-10"]["p95_speedup"] > 2.5
    assert res["E20-11"]["h100_cmax_3b_act_fp8"] > res["E20-11"]["h100_cmax_7b_fp16"] * 2
    assert res["E20-11"]["hetero_distortion_reduction_x"] > 100.0
    assert res["E20-12"]["cache_miss_multiplier"] > 4.0
    assert res["E20-12"]["self_hosted_breakeven_min_mo"] == 450000.0

    elapsed = time.perf_counter() - t0
    return {"elapsed_s": round(elapsed, 4), "triage_suite": triage, "count": len(res), "results": res}


def main() -> int:
    report = verify_all()
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
