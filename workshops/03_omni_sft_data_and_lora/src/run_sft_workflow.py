"""Workshop 3 CLI runner supporting --mode cpu-offline | gpu-ms-swift."""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
WS_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import workshops.conftest  # noqa: E402, F401
from ws03.curate_audio_pipeline import run_real_directory_curation  # noqa: E402
from ws03.resolve_and_stitch import run_offline_resolve_and_stitch_demo  # noqa: E402
from ws03.tiny_projector_replay import run_replay_ablation  # noqa: E402


def run_cpu_offline(output_dir: Path | None = None) -> dict[str, Any]:
    out_root = output_dir if output_dir is not None else Path(tempfile.mkdtemp(prefix="ws03_sft_"))
    out_root.mkdir(parents=True, exist_ok=True)

    curation = run_real_directory_curation(out_root / "curated_bilingual.jsonl")
    replay = run_replay_ablation(seed=2026)
    stitch = run_offline_resolve_and_stitch_demo(out_root / "swift_stitch_demo")

    overall_passed = (
        curation["curation_stats"]["kept"] >= 5
        and curation["curation_stats"]["eval_leak"] == 1
        and curation["curation_stats"]["dup"] == 1
        and curation["curation_stats"]["license"] == 1
        and curation["curation_stats"]["quality"] >= 1
        and replay["reproduced_forgetting_vs_retention"] is True
        and stitch["passed"] is True
    )
    return {
        "workshop": "03_omni_sft_data_and_lora",
        "mode": "cpu-offline",
        "curation": curation,
        "tiny_projector_replay": replay,
        "resolve_and_stitch": stitch,
        "overall_passed": overall_passed,
    }


def run_gpu_ms_swift_plan() -> dict[str, Any]:
    stage1_cfg = WS_ROOT / "configs" / "stage1_aligner.yaml"
    stage2_cfg = WS_ROOT / "configs" / "stage2_bilingual_lora.yaml"
    pkgs = {p: importlib.util.find_spec(p) is not None for p in ("torch", "swift", "deepspeed", "qwen_omni_utils")}
    return {
        "workshop": "03_omni_sft_data_and_lora",
        "mode": "gpu-ms-swift",
        "installed_gpu_packages": pkgs,
        "configs": {
            "stage1_aligner": str(stage1_cfg),
            "stage2_bilingual_lora": str(stage2_cfg),
        },
        "commands": [
            f"ENABLE_AUDIO_OUTPUT=0 CUDA_VISIBLE_DEVICES=0 swift sft --config {stage1_cfg}",
            "python -c \"from pathlib import Path; import workshops.conftest; from ws03.resolve_and_stitch import resolve_swift_checkpoint; print(resolve_swift_checkpoint(Path('output/stage1_aligner')))\"",
            f"ENABLE_AUDIO_OUTPUT=0 CUDA_VISIBLE_DEVICES=0 swift sft --config {stage2_cfg}",
            "swift export --adapters output/qwen25_omni_bilingual_lora/checkpoint-best --merge_lora true --output_dir output/qwen25_omni_thinker_merged",
            "python -c \"from pathlib import Path; import workshops.conftest; from ws03.resolve_and_stitch import stitch_talker_and_token2wav; print(stitch_talker_and_token2wav(Path('Qwen2.5-Omni-7B'), Path('output/qwen25_omni_thinker_merged'), Path('output/qwen25_omni_stitched')))\"",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Workshop 3: Bilingual SFT Curation, Replay & Stitch Workflow")
    parser.add_argument(
        "--mode",
        choices=("cpu-offline", "gpu-ms-swift"),
        default="cpu-offline",
        help="Execution tier.",
    )
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory for artifacts.")
    args = parser.parse_args(argv)

    if args.mode == "cpu-offline":
        report = run_cpu_offline(args.output_dir)
    else:
        report = run_gpu_ms_swift_plan()

    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.mode == "cpu-offline" and not report.get("overall_passed"):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
