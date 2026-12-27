"""Workshop 1 CLI runner supporting --mode cpu-offline | local-open | cloud-pipecat."""
from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import workshops.conftest  # noqa: E402, F401
from ws01.duplex_pipeline import (  # noqa: E402
    build_pipecat_pipeline_spec,
    run_duplex_smoke_session,
)
from ws01.mcp_server_fixture import (  # noqa: E402
    running_loopback_mcp,
)
from ws01.stereo_forensics import (  # noqa: E402
    audit_samples,
    build_real_wav_stereo_call,
)

DEMO_USAGE = [
    {"prompt_tokens": 3000, "cached_tokens": 2640, "output_tokens": 120},
    {"prompt_tokens": 3000, "cached_tokens": 2640, "output_tokens": 120},
    {"prompt_tokens": 3000, "cached_tokens": 2640, "output_tokens": 120},
]


def run_cpu_offline(output_dir: Path | None = None) -> dict[str, Any]:
    with running_loopback_mcp(port=0) as mcp_srv:
        duplex_summary = asyncio.run(run_duplex_smoke_session(mcp_srv.url))

    if output_dir is not None:
        grey_out = output_dir / "ws01_grey_zone_audit.json"
    else:
        tmp = Path(tempfile.mkdtemp(prefix="ws01_forensics_"))
        grey_out = tmp / "ws01_grey_zone_audit.json"

    stereo_ok, sr, pre_ok, windows, sources = build_real_wav_stereo_call(include_grey_zone=True)
    forensics_ok = audit_samples(
        stereo_ok,
        sr,
        DEMO_USAGE,
        1.0,
        solo_windows_ms=windows,
        pre_aec_echo=pre_ok,
        grey_zone_out=grey_out,
        sources=sources,
    )

    stereo_bad, _, pre_bad, _, _ = build_real_wav_stereo_call(echo_residual_gain=0.10)
    forensics_erle_block = audit_samples(
        stereo_bad,
        sr,
        DEMO_USAGE,
        1.0,
        solo_windows_ms=windows,
        pre_aec_echo=pre_bad,
        sources=sources,
    )

    all_ok = (
        duplex_summary["pipeline_passed"] is True
        and forensics_ok["passed"] is True
        and forensics_ok["grey_zone_count"] >= 1
        and forensics_erle_block["passed"] is False
        and forensics_erle_block["gates"]["aec"] is False
    )
    return {
        "workshop": "01_voice_agent_duplex",
        "mode": "cpu-offline",
        "duplex_pipeline": duplex_summary,
        "stereo_forensics_pass": {
            "passed": forensics_ok["passed"],
            "v2v_ms": forensics_ok["v2v_ms"],
            "erle_db": forensics_ok["erle_db"],
            "barge_stop_p95_ms": forensics_ok["barge_stop_p95_ms"],
            "backchannel_fir": forensics_ok["backchannel_fir"],
            "grey_zone_count": forensics_ok["grey_zone_count"],
            "grey_zone_artifact": forensics_ok["grey_zone_artifact"],
            "cache_hit_ratio": forensics_ok["cache_hit_ratio"],
            "sources": forensics_ok["sources"],
            "validation": forensics_ok["validation"],
        },
        "stereo_forensics_erle_fail_probe": {
            "passed": forensics_erle_block["passed"],
            "erle_db": forensics_erle_block["erle_db"],
            "aec_gate": forensics_erle_block["gates"]["aec"],
        },
        "overall_passed": all_ok,
    }


def run_local_open_preflight() -> dict[str, Any]:
    optional = {pkg: importlib.util.find_spec(pkg) is not None for pkg in ("faster_whisper", "onnxruntime", "mcp")}
    return {
        "workshop": "01_voice_agent_duplex",
        "mode": "local-open",
        "optional_packages": optional,
        "mcp_server_url": os.environ.get("MCP_SERVER_URL", "http://127.0.0.1:8765/mcp"),
        "pipeline_blueprint": build_pipecat_pipeline_spec(),
        "next_step": "Install faster-whisper + onnxruntime + mcp in an isolated uv venv to run local open-weights audio.",
    }


def run_cloud_pipecat_preflight() -> dict[str, Any]:
    required_env = ["DAILY_ROOM_URL", "DAILY_TOKEN", "DEEPGRAM_API_KEY", "OPENAI_API_KEY", "CARTESIA_API_KEY", "MCP_SERVER_URL"]
    env_status = {k: bool(os.environ.get(k)) for k in required_env}
    has_pipecat = importlib.util.find_spec("pipecat") is not None
    return {
        "workshop": "01_voice_agent_duplex",
        "mode": "cloud-pipecat",
        "pipecat_installed": has_pipecat,
        "env_configured": env_status,
        "ready": has_pipecat and all(env_status.values()),
        "pipeline_blueprint": build_pipecat_pipeline_spec(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Workshop 1: Sub-400 ms Duplex Voice Agent Runner")
    parser.add_argument(
        "--mode",
        choices=("cpu-offline", "local-open", "cloud-pipecat"),
        default="cpu-offline",
        help="Execution tier.",
    )
    parser.add_argument("--output-dir", type=Path, default=None, help="Optional directory for forensics artifacts.")
    args = parser.parse_args(argv)

    if args.mode == "cpu-offline":
        report = run_cpu_offline(args.output_dir)
    elif args.mode == "local-open":
        report = run_local_open_preflight()
    else:
        report = run_cloud_pipecat_preflight()

    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.mode == "cpu-offline" and not report.get("overall_passed"):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
