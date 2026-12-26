"""Workshop 2 CLI runner: measures real WAV probes + bilingual MER -> JSON -> Red Lines CI."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import workshops.conftest  # noqa: E402, F401
from ws02.acoustic_probes import run_real_wav_acoustic_probes  # noqa: E402
from ws02.mer_normalizer import PinnedBilingualNormalizer, evaluate_bilingual_corpus  # noqa: E402
from ws02.redlines_ci import audit_metrics_file  # noqa: E402


def run_eval_suite(
    *,
    output_dir: Path | None = None,
    metrics_json: Path | None = None,
) -> dict[str, Any]:
    """Run real acoustic probes + MER evaluation, persist measured JSON, and audit CI."""
    if metrics_json is not None:
        return {
            "workshop": "02_codec_eval_and_redlines",
            "mode": "audit-external-json",
            "ci_audit": audit_metrics_file(metrics_json),
        }

    # 1) Measure bilingual MER/CER/WER with pinned bilateral normalizer
    norm = PinnedBilingualNormalizer()
    base_pairs = [
        ("请帮我查一下 order 42 的状态，don't delay！", "请帮我查一下 older 42 的装态, do not delay"),
        ("开启 prefix cache 降低延迟。", "开启 pre fix cache 降低延迟"),
    ]
    sft_pairs = [
        ("请帮我查一下 order 42 的状态，don't delay！", "请帮我查一下 order 42 的状态，do not delay"),
        ("开启 prefix cache 降低延迟。", "开启 prefix cache 降低延迟"),
    ]
    base_eval = evaluate_bilingual_corpus(base_pairs, norm)
    sft_eval = evaluate_bilingual_corpus(sft_pairs, norm)

    # 2) Measure real WAV f0 cents, 4-8 kHz fricative energy, and SI-SDR
    probes = run_real_wav_acoustic_probes()
    fp16_base = probes["fp16_baseline"]
    fp8_cand = probes["fp8_thinker_fp16_vocoder"]
    int4_cand = probes["int4_vocoder_narrowband"]

    # 3) Write measured metrics to disk and run Red Lines CI exclusively from JSON
    out_root = output_dir if output_dir is not None else Path(tempfile.mkdtemp(prefix="ws02_eval_"))
    out_root.mkdir(parents=True, exist_ok=True)
    measured_path = out_root / "measured_redlines_metrics.json"

    passing_record = {
        "candidate": "qwen25-omni-fp8-thinker-fp16-vocoder",
        "suite": f"zh-en-realwav-{norm.normalizer_id}",
        "retention": {
            "candidate": "qwen25-omni-fp8-thinker-fp16-vocoder",
            "suite": f"zh-en-realwav-{norm.normalizer_id}",
            "base_mer": base_eval["mer"],
            "sft_mer": sft_eval["mer"],
            "base_txt": 0.812,
            "sft_txt": 0.804,
        },
        "same_panel_blind": True,
        "cmos_ci_low": -0.02,
        "pinned_normalizer": sft_eval["pinned_normalizer"],
        "mer_pct": sft_eval["mer"] * 100.0,
        "tone_f0_cents": fp8_cand["tone_probe"]["f0_rmse_cents"],
        "sim_o": 0.81,
        "judge_flip": 0.08,
        "compute_ms": 42.0,
        "hop_ms": 80.0,
        "ttfa_p95_ms": 340.0,
        "fp16_ser": 0.78,
        "quant_ser": 0.768,
        "fp16_si_sdr_db": fp16_base["si_sdr_db"],
        "quant_si_sdr_db": fp8_cand["si_sdr_db"],
        "fricative_keep": fp8_cand["fricative_probe"]["fricative_keep"],
        "vocoder_tail_dtype": "FP16",
        "sbom_violations": [],
        "watermark_survived": True,
    }
    degraded_record = dict(
        passing_record,
        candidate="qwen25-omni-int4-vocoder-nc-taint",
        retention=dict(
            passing_record["retention"],
            candidate="qwen25-omni-int4-vocoder-nc-taint",
        ),
        tone_f0_cents=int4_cand["tone_probe"]["f0_rmse_cents"],
        quant_ser=0.67,
        quant_si_sdr_db=int4_cand["si_sdr_db"],
        fricative_keep=int4_cand["fricative_probe"]["fricative_keep"],
        vocoder_tail_dtype="INT4",
        sbom_violations=["raw_audio_split=CC-BY-NC-4.0"],
    )

    measured_path.write_text(
        json.dumps({"candidates": [passing_record, degraded_record]}, indent=2, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    ci_audit = audit_metrics_file(measured_path)
    results = ci_audit["results"]
    overall_passed = bool(results[0]["approved"] is True and results[1]["approved"] is False)
    return {
        "workshop": "02_codec_eval_and_redlines",
        "mode": "cpu-offline",
        "measured_json": str(measured_path),
        "mer_evaluation": {
            "normalizer_id": norm.normalizer_id,
            "normalizer_fingerprint": norm.fingerprint,
            "base_mer": round(base_eval["mer"], 4),
            "sft_mer": round(sft_eval["mer"], 4),
            "base_cer": round(base_eval["cer"], 4),
            "base_wer": round(base_eval["wer"], 4),
        },
        "acoustic_probes": probes,
        "ci_audit": ci_audit,
        "overall_passed": overall_passed,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Workshop 2: Codec Diagnostics & Four Red Lines CI")
    parser.add_argument(
        "--mode",
        choices=("cpu-offline",),
        default="cpu-offline",
        help="Execution mode.",
    )
    parser.add_argument("--output-dir", type=Path, default=None, help="Directory for measured metrics JSON.")
    parser.add_argument("--metrics-json", type=Path, default=None, help="Audit an existing measured JSON file.")
    args = parser.parse_args(argv)
    report = run_eval_suite(output_dir=args.output_dir, metrics_json=args.metrics_json)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.metrics_json is None and not report.get("overall_passed"):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
