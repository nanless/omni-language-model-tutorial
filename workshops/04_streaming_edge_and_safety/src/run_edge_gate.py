"""Workshop 4 CLI runner supporting --mode cpu-offline | onnx-edge | vllm-probe."""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any
from urllib.request import ProxyHandler, Request, build_opener

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import workshops.conftest  # noqa: E402, F401
from ws04.av_estop_guard import check_av_lipsync_gate, evaluate_factory_voice_estop  # noqa: E402
from ws04.spoof_and_privacy import run_mcadams_privacy_tradeoff, run_partial_spoof_localization  # noqa: E402
from ws04.streaming_rtf_bench import benchmark_streaming_hop_rtf, compute_kv_fp8_vram_ledger  # noqa: E402
from ws04.watermark_stress import run_watermark_stress_test  # noqa: E402


def run_cpu_offline() -> dict[str, Any]:
    rtf = benchmark_streaming_hop_rtf()
    vram_24 = compute_kv_fp8_vram_ledger(vram_budget_gib=24.0)
    wm = run_watermark_stress_test()
    spoof = run_partial_spoof_localization()
    mcadams = run_mcadams_privacy_tradeoff()
    av_pass = check_av_lipsync_gate([-40.0, -10.0, 15.0, 32.0], model_clock="qwen3-omni")
    av_fail = check_av_lipsync_gate([-150.0, 60.0], model_clock="qwen3-omni")
    estop_pass = evaluate_factory_voice_estop()
    estop_fail = evaluate_factory_voice_estop(conveyor_speed_m_s=2.4, kwd_asr_ms=260.0)

    overall_passed = (
        rtf["passed"] is True
        and vram_24["fp8"]["fits_budget"] is True
        and wm["latent_outperforms_highband_under_rvq"] is True
        and spoof["localized_ok"] is True
        and mcadams["tradeoff_verified"] is True
        and av_pass["itu_r_bt1359_pass"] is True
        and av_fail["itu_r_bt1359_pass"] is False
        and estop_pass["voice_estop_auxiliary_approved"] is True
        and estop_fail["voice_estop_auxiliary_approved"] is False
    )
    return {
        "workshop": "04_streaming_edge_and_safety",
        "mode": "cpu-offline",
        "streaming_rtf": rtf,
        "vram_ledger_24gib": vram_24,
        "watermark_stress": wm,
        "partial_spoof": spoof,
        "mcadams_privacy": mcadams,
        "av_lipsync": {"pass_case": av_pass, "fail_case": av_fail},
        "factory_estop": {"pass_case": estop_pass, "clearance_fail_case": estop_fail},
        "overall_passed": overall_passed,
    }


def run_onnx_edge_check() -> dict[str, Any]:
    return {
        "workshop": "04_streaming_edge_and_safety",
        "mode": "onnx-edge",
        "installed": {
            "onnxruntime": importlib.util.find_spec("onnxruntime") is not None,
            "sherpa_onnx": importlib.util.find_spec("sherpa_onnx") is not None,
        },
        "fallback_stack": "sherpa-onnx (Apache-2.0 CPU INT8) + llama.cpp-omni (5-GGUF Q4_K_M)",
    }


def run_vllm_probe(metrics_url: str = "http://127.0.0.1:8091/metrics") -> dict[str, Any]:
    opener = build_opener(ProxyHandler({}))
    try:
        with opener.open(Request(metrics_url), timeout=2.0) as resp:
            body = resp.read().decode("utf-8", errors="replace")
        matched = [
            line
            for line in body.splitlines()
            if "vllm:time_to_first_token" in line or "vllm:gpu_cache_usage" in line
        ][:10]
        return {
            "workshop": "04_streaming_edge_and_safety",
            "mode": "vllm-probe",
            "metrics_url": metrics_url,
            "reachable": True,
            "sample_metrics": matched,
        }
    except Exception as exc:
        return {
            "workshop": "04_streaming_edge_and_safety",
            "mode": "vllm-probe",
            "metrics_url": metrics_url,
            "reachable": False,
            "error": str(exc),
            "hint": "Start `vllm serve output/qwen25_omni_stitched --omni --quantization fp8 --kv-cache-dtype fp8 --port 8091` first.",
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Workshop 4: Streaming, Edge Fallback & Safety Gate Runner")
    parser.add_argument(
        "--mode",
        choices=("cpu-offline", "onnx-edge", "vllm-probe"),
        default="cpu-offline",
        help="Execution mode.",
    )
    parser.add_argument("--metrics-url", default="http://127.0.0.1:8091/metrics", help="vLLM Prometheus endpoint.")
    args = parser.parse_args(argv)

    if args.mode == "cpu-offline":
        report = run_cpu_offline()
    elif args.mode == "onnx-edge":
        report = run_onnx_edge_check()
    else:
        report = run_vllm_probe(args.metrics_url)

    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.mode == "cpu-offline" and not report.get("overall_passed"):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
