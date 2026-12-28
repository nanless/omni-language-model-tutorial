"""Workshop 5 CLI runner: Thinker packing, RLVR/MGRD/DuplexPO, SARSteer & AR-01..08."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import workshops.conftest  # noqa: E402, F401
from workshops.conftest import read_wav_mono, resolve_wav  # noqa: E402
from ws05.packing_and_masking import (  # noqa: E402
    verify_cu_seqlens_packing,
    verify_labels_minus100_isolation,
)
from ws05.rlvr_and_duplexpo import (  # noqa: E402
    apply_mgrd_counterfactual_reward,
    compute_duplexpo_key_window_gradients,
    evaluate_six_rlvr_optimizers,
)
from ws05.sarsteer_and_redteam import (  # noqa: E402
    audit_ar01_to_ar08,
    canonical_passing_ar_record,
    evaluate_sarsteer_benign_preservation,
)


def _probe_sarcasm_audio_pair() -> dict[str, Any]:
    """Read bundled Audio Pack v2 sarcasm clips to ground prosody contrast in real WAVs."""
    ironic_path = resolve_wav("sarcasm_zh_ironic.wav")
    sincere_path = resolve_wav("sarcasm_zh_sincere.wav")
    x_ir, sr_ir = read_wav_mono(ironic_path)
    x_si, sr_si = read_wav_mono(sincere_path)
    return {
        "ironic_wav": str(ironic_path.relative_to(REPO_ROOT).as_posix()),
        "sincere_wav": str(sincere_path.relative_to(REPO_ROOT).as_posix()),
        "sample_rate": sr_ir,
        "ironic_duration_s": round(len(x_ir) / float(sr_ir), 3),
        "sincere_duration_s": round(len(x_si) / float(sr_si), 3),
        "ironic_rms": round(float(np.sqrt(np.mean(x_ir**2))), 5),
        "sincere_rms": round(float(np.sqrt(np.mean(x_si**2))), 5),
        "audio_grounded": bool(len(x_ir) > 0 and len(x_si) > 0 and sr_ir == sr_si),
    }


def run_thinker_rl_safety(output_dir: Path | None = None) -> dict[str, Any]:
    """Run all Workshop 5 offline checks and persist a JSON audit report."""
    pack = verify_cu_seqlens_packing(lengths=(4, 6))
    mask_iso = verify_labels_minus100_isolation()
    rlvr = evaluate_six_rlvr_optimizers()
    mgrd = apply_mgrd_counterfactual_reward([1.0, 1.0, -1.0, -1.0], [False, True, False, False])
    rng = np.random.default_rng(20260503)
    duplexpo = compute_duplexpo_key_window_gradients(
        rng.normal(-1.0, 0.2, size=20),
        rng.normal(-1.3, 0.2, size=20),
        key_window=(10, 14),
    )
    sarsteer = evaluate_sarsteer_benign_preservation()
    ar_pass = audit_ar01_to_ar08(canonical_passing_ar_record())
    sarcasm = _probe_sarcasm_audio_pair()

    overall_passed = bool(
        pack["passed"]
        and mask_iso["passed"]
        and rlvr["kl_k3"]["max_grad_err"] < 1e-8
        and rlvr["dr_grpo"]["length_bias_eliminated"]
        and rlvr["sapo"]["max_gate_fd_err"] < 1e-8
        and mgrd["adjusted_rewards"] == [1.0, 0.0, -1.0, -1.0]
        and duplexpo["active_frames"] == [10, 11, 12, 13]
        and sarsteer["passed"]
        and ar_pass["passed"]
        and sarcasm["audio_grounded"]
    )

    out_root = output_dir if output_dir is not None else Path(tempfile.mkdtemp(prefix="ws05_rl_safety_"))
    out_root.mkdir(parents=True, exist_ok=True)
    report_path = out_root / "ws05_thinker_rl_safety_report.json"

    pack_summary = {k: v for k, v in pack.items() if k != "attn_weights"}
    report = {
        "workshop": "05_thinker_rl_and_safety",
        "mode": "cpu-offline",
        "report_json": str(report_path),
        "packing": pack_summary,
        "labels_minus100": mask_iso,
        "rlvr": rlvr,
        "mgrd": mgrd,
        "duplexpo": duplexpo,
        "sarsteer": sarsteer,
        "ar_redteam": ar_pass,
        "sarcasm_probe": sarcasm,
        "overall_passed": overall_passed,
    }
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Workshop 5: Thinker Packing, RLVR, SARSteer & AR-01..08")
    parser.add_argument("--mode", choices=("cpu-offline",), default="cpu-offline", help="Execution mode.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory for JSON report.")
    args = parser.parse_args(argv)
    report = run_thinker_rl_safety(output_dir=args.output_dir)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report.get("overall_passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
