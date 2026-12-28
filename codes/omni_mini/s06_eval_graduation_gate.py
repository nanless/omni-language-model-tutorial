#!/usr/bin/env python3
"""Omni-Mini S06: Fail-Closed Graduation Gate aggregating S01..S05 ledgers & WAVs."""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from codes.omni_mini import read_state, station_main, try_load_kernel, write_state


def run_station(out_dir: str | Path) -> dict[str, Any]:
    out = Path(out_dir)
    kernels = {k: try_load_kernel(k)[1] for k in ("g17", "g38")}
    s01, s02, s03, s04, s05 = [read_state(out, f"s0{i}_state.json") for i in range(1, 6)]
    wav_ok = all((out / f).is_file() and (out / f).stat().st_size > 44 for f in ("s01_clean.wav", "s03_duplex_stereo.wav", "s05_watermarked.wav"))
    checks = {
        "wav_artifacts_present": wav_ok,
        "s01_sro_and_wola": bool(s01.get("ok") and float(s01.get("residual_sro_ppm", 99.0)) <= 5.0 and float(s01.get("wola_recon_err", 1.0)) < 1e-6),
        "s02_align_and_zoom": bool(s02.get("ok") and float(s02.get("zoom_confidence_gain", 0.0)) > 0.0 and len(s02.get("word_alignments", [])) >= 3),
        "s03_duplex_erle_rollback": bool(s03.get("ok") and float(s03.get("erle_db", 0.0)) >= 10.0 and float(s03.get("vap_p_shift", 0.0)) >= 0.5 and float(s03.get("rollback_l_inf_err", 1.0)) < 1e-12),
        "s04_packing_mask_mgrd": bool(s04.get("ok") and float(s04.get("packing_max_diff", 1.0)) < 1e-12 and float(s04.get("masked_grad_ratio", 1.0)) == 0.0 and int(s04.get("blind_samples_stripped", 0)) >= 1),
        "s05_sarsteer_wm_tdcf": bool(s05.get("ok") and float(s05.get("orthogonality_err", 1.0)) < 1e-12 and float(s05.get("benign_drift", 1.0)) < 1e-12 and float(s05.get("watermark_ber", 1.0)) <= 0.05 and float(s05.get("min_tdcf", 1.0)) <= 0.25),
    }
    failed = [name for name, ok in checks.items() if not ok]
    report = {
        "station": "S06", "passed": len(failed) == 0, "ok": len(failed) == 0,
        "checks": checks, "failed_checks": failed, "kernels_used": kernels,
        "metrics_summary": {
            "residual_sro_ppm": s01.get("residual_sro_ppm"), "snr_gain_db": s01.get("snr_gain_db"),
            "zoom_confidence_gain": s02.get("zoom_confidence_gain"), "erle_db": s03.get("erle_db"),
            "vap_p_shift": s03.get("vap_p_shift"), "packing_max_diff": s04.get("packing_max_diff"),
            "watermark_ber": s05.get("watermark_ber"), "min_tdcf": s05.get("min_tdcf"),
        },
    }
    write_state(out, "omni_mini_graduation_report.json", report)
    return report


if __name__ == "__main__":
    station_main(run_station, "Omni-Mini S06: Graduation Gate", exit_on_fail=True)
