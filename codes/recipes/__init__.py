"""Single-GPU A800 training/inference recipes, evaluation CLI, and live mic demos.

Strictly isolated from the zero-GPU offline `workshops/` test suites.
Every recipe natively supports pure-CPU `--mode dry-run` using only the Python
standard library and NumPy, and enforces fail-closed GPU architecture dispatch:
  - sm_80  (1x A800-80GB, CUDA 12.4): BF16 / FP32 / TF32 / W4A16 or W8A16 Marlin
    (forbids native FP8 and forbids cu130 wheels)
  - sm_89  (RTX 4090): FP8 / BF16 / W4A16 or W8A16 Marlin
  - sm_120 (RTX Pro 5000 / Blackwell): NVFP4 / FP8 / BF16
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]

HARDWARE_PROFILES: dict[str, dict[str, Any]] = {
    "sm_80": {
        "arch": "sm_80",
        "gpu_name": "1x NVIDIA A800-SXM4-80GB (Ampere)",
        "vram_gib": 80.0,
        "cuda_baseline": "12.4",
        "recommended_cuda_tag": "cu124",
        "allowed_dtypes": (
            "bf16",
            "fp32",
            "tf32",
            "fp16",
            "w4a16_marlin",
            "w8a16_marlin",
        ),
        "forbidden_dtypes": ("fp8", "fp8_native", "nvfp4"),
        "forbidden_cuda_tags": ("cu130", "cuda13", "cuda13.0"),
        "recommended_dispatch": "BF16 training / BF16 or W4A16/W8A16 Marlin inference (CUDA 12.4)",
    },
    "sm_89": {
        "arch": "sm_89",
        "gpu_name": "NVIDIA RTX 4090 (Ada Lovelace)",
        "vram_gib": 24.0,
        "cuda_baseline": "12.4",
        "recommended_cuda_tag": "cu124",
        "allowed_dtypes": (
            "fp8",
            "fp8_native",
            "bf16",
            "fp16",
            "fp32",
            "tf32",
            "w4a16_marlin",
            "w8a16_marlin",
        ),
        "forbidden_dtypes": ("nvfp4",),
        "forbidden_cuda_tags": ("cu130",),
        "recommended_dispatch": "FP8 native Tensor Core inference / BF16 training",
    },
    "sm_120": {
        "arch": "sm_120",
        "gpu_name": "NVIDIA RTX Pro 5000 (Blackwell)",
        "vram_gib": 48.0,
        "cuda_baseline": "12.8",
        "recommended_cuda_tag": "cu128",
        "allowed_dtypes": (
            "nvfp4",
            "fp8",
            "fp8_native",
            "bf16",
            "fp16",
            "fp32",
            "tf32",
            "w4a16_marlin",
            "w8a16_marlin",
        ),
        "forbidden_dtypes": (),
        "forbidden_cuda_tags": ("cu130",),
        "recommended_dispatch": "NVFP4 / FP8 native inference / BF16 training",
    },
    "cpu": {
        "arch": "cpu",
        "gpu_name": "Pure CPU (Offline Dry-Run / Edge)",
        "vram_gib": 0.0,
        "cuda_baseline": "none",
        "recommended_cuda_tag": "cpu",
        "allowed_dtypes": ("fp32", "bf16", "int8"),
        "forbidden_dtypes": ("fp8", "fp8_native", "nvfp4"),
        "forbidden_cuda_tags": ("cu130",),
        "recommended_dispatch": "CPU FP32/INT8 dry-run or edge ONNXRuntime",
    },
}

RECIPE_REGISTRY: dict[str, dict[str, Any]] = {
    "r01": {
        "id": "r01",
        "name": "r01_whisper_lora_sft_a800",
        "module": "codes.recipes.r01_whisper_lora_sft_a800",
        "script_path": "codes/recipes/r01_whisper_lora_sft_a800.py",
        "title_zh": "Whisper-Large-v3-Turbo 单卡 A800 BF16 LoRA SFT 食谱",
        "title_en": "Whisper-Large-v3-Turbo Single-A800 BF16 LoRA SFT Recipe",
        "chapter_refs": ["Ch04", "Ch12", "Vol.5 Ch32"],
        "default_arch": "sm_80",
        "default_dtype": "bf16",
        "dry_run_supported": True,
        "optional_deps": ["torch>=2.4 (cu124)", "transformers>=4.46", "peft>=0.13", "datasets"],
    },
    "r02": {
        "id": "r02",
        "name": "r02_qwen_omni_thinker_sft_a800",
        "module": "codes.recipes.r02_qwen_omni_thinker_sft_a800",
        "script_path": "codes/recipes/r02_qwen_omni_thinker_sft_a800.py",
        "title_zh": "Qwen2.5/3-Omni Thinker Packing + labels=-100 单卡 A800 显存预算食谱",
        "title_en": "Qwen2.5/3-Omni Thinker cu_seqlens Packing & labels=-100 A800 SFT Recipe",
        "chapter_refs": ["Ch06", "Ch11", "Ch12"],
        "default_arch": "sm_80",
        "default_dtype": "bf16",
        "dry_run_supported": True,
        "optional_deps": ["torch>=2.4 (cu124)", "transformers>=4.51", "flash-attn>=2.6", "peft"],
    },
    "r03": {
        "id": "r03",
        "name": "r03_qwen_omni_grpo_mgrd_a800",
        "module": "codes.recipes.r03_qwen_omni_grpo_mgrd_a800",
        "script_path": "codes/recipes/r03_qwen_omni_grpo_mgrd_a800.py",
        "title_zh": "Thinker 在线 RLVR / DAPO / GSPO(4e-4) / MGRD 遮音门控单卡与多卡 DDP 食谱",
        "title_en": "Thinker Online RLVR / DAPO / GSPO(4e-4) / MGRD Acoustic-Gating Recipe",
        "chapter_refs": ["Ch07", "Ch13"],
        "default_arch": "sm_80",
        "default_dtype": "bf16",
        "dry_run_supported": True,
        "optional_deps": ["torch>=2.4 (cu124)", "transformers>=4.51", "vllm", "verl"],
    },
    "r04": {
        "id": "r04",
        "name": "r04_parakeet_tdt_streaming_export",
        "module": "codes.recipes.r04_parakeet_tdt_streaming_export",
        "script_path": "codes/recipes/r04_parakeet_tdt_streaming_export.py",
        "title_zh": "Parakeet-TDT / Cache-Aware FastConformer 流式 ONNX 导出与块延迟校准食谱",
        "title_en": "Parakeet-TDT Cache-Aware FastConformer Streaming ONNX Export & Latency Calibration",
        "chapter_refs": ["Ch04", "Ch14"],
        "default_arch": "sm_80",
        "default_dtype": "fp32",
        "dry_run_supported": True,
        "optional_deps": ["torch>=2.4 (cu124)", "onnx>=1.16", "onnxruntime-gpu", "nemo_toolkit[asr]"],
    },
    "r05": {
        "id": "r05",
        "name": "r05_diarizen_redimnet_pipeline",
        "module": "codes.recipes.r05_diarizen_redimnet_pipeline",
        "script_path": "codes/recipes/r05_diarizen_redimnet_pipeline.py",
        "title_zh": "DiariZen s80 + ReDimNet2 声纹注册验证 + RTTM 导出食谱",
        "title_en": "DiariZen s80 + ReDimNet2 Speaker Enrollment/Verification & RTTM Export Pipeline",
        "chapter_refs": ["Ch04", "Ch05", "Ch18"],
        "default_arch": "sm_80",
        "default_dtype": "tf32",
        "dry_run_supported": True,
        "optional_deps": ["torch>=2.4 (cu124)", "torchaudio", "onnxruntime-gpu", "scipy"],
    },
    "r06": {
        "id": "r06",
        "name": "r06_vllm_omni_serving_a800",
        "module": "codes.recipes.r06_vllm_omni_serving_a800",
        "script_path": "codes/recipes/r06_vllm_omni_serving_a800.py",
        "title_zh": "vLLM-Omni / SGLang E->P->D 异步 Chunked Prefill 与 8B GQA 显存分流食谱",
        "title_en": "vLLM-Omni / SGLang E->P->D Async Chunked Prefill & 8B GQA Dispatch Recipe",
        "chapter_refs": ["Ch09", "Ch10", "Ch14"],
        "default_arch": "sm_80",
        "default_dtype": "w4a16_marlin",
        "dry_run_supported": True,
        "optional_deps": ["torch>=2.4 (cu124)", "vllm>=0.8", "sglang"],
    },
    "r07": {
        "id": "r07",
        "name": "r07_sarsteer_audiosae_guard_a800",
        "module": "codes.recipes.r07_sarsteer_audiosae_guard_a800",
        "script_path": "codes/recipes/r07_sarsteer_audiosae_guard_a800.py",
        "title_zh": "AudioSAE Top-K 训推 + SARSteer SVD 正交安全防御挂钩食谱",
        "title_en": "AudioSAE Top-K Hallucination Suppression + SARSteer SVD Orthogonal Guard Recipe",
        "chapter_refs": ["Ch07", "Ch16"],
        "default_arch": "sm_80",
        "default_dtype": "bf16",
        "dry_run_supported": True,
        "optional_deps": ["torch>=2.4 (cu124)", "transformers>=4.51"],
    },
    "r08": {
        "id": "r08",
        "name": "r08_codec_vocoder_hetero_quant",
        "module": "codes.recipes.r08_codec_vocoder_hetero_quant",
        "script_path": "codes/recipes/r08_codec_vocoder_hetero_quant.py",
        "title_zh": "神经 Codec 与声码器异构量化：低频离群保护 + FP32 尾层保高频擦音食谱",
        "title_en": "Neural Codec & Vocoder Heterogeneous Quantization (Outlier + FP32 Tail Protection)",
        "chapter_refs": ["Ch03", "Ch14"],
        "default_arch": "sm_80",
        "default_dtype": "w4a16_marlin",
        "dry_run_supported": True,
        "optional_deps": ["torch>=2.4 (cu124)", "transformers>=4.46", "autoawq"],
    },
    "eval_bench": {
        "id": "eval_bench",
        "name": "eval_bench",
        "module": "codes.recipes.eval_bench",
        "script_path": "codes/recipes/eval_bench.py",
        "title_zh": "统一 60 题多视角音频评测 CLI（四条红线 + AR-01 遮音门禁）",
        "title_en": "Unified 60-Question Multi-Angle Audio Evaluation CLI (4 Redlines + AR-01 Gate)",
        "chapter_refs": ["Ch15", "Vol.5 Ch32", "Vol.5 Ch33", "Vol.5 Ch34"],
        "default_arch": "sm_80",
        "default_dtype": "bf16",
        "dry_run_supported": True,
        "optional_deps": ["torch>=2.4 (cu124)", "jiwer", "meeteval"],
    },
    "live_mic_100loc": {
        "id": "live_mic_100loc",
        "name": "live_mic_100loc",
        "module": "codes.recipes.live_mic_100loc",
        "script_path": "codes/recipes/live_mic_100loc.py",
        "title_zh": "百行级 16 kHz 本机实时麦克风分块 VAD 与环形缓冲交互演示",
        "title_en": "100-LOC 16 kHz Live Microphone Chunked VAD & Ring-Buffer Streaming Demo",
        "chapter_refs": ["Ch09", "Ch10", "Ch14"],
        "default_arch": "cpu",
        "default_dtype": "fp32",
        "dry_run_supported": True,
        "optional_deps": ["sounddevice>=0.4.6"],
    },
}


def validate_hardware_policy(
    arch: str,
    dtype: str,
    cuda_tag: str = "cu124",
    kv_dtype: str | None = None,
) -> dict[str, Any]:
    """Fail-closed validation of GPU architecture, precision dtype, and CUDA wheel tag.

    Enforces:
      - sm_80 (A800, CUDA 12.4): forbids fp8/fp8_native/nvfp4 and forbids cu130.
      - sm_89 (4090): allows fp8/fp8_native, forbids nvfp4 and cu130.
      - sm_120 (RTX Pro 5000): allows nvfp4/fp8/bf16, forbids cu130.
    """
    arch_norm = arch.strip().lower()
    dtype_norm = dtype.strip().lower()
    cuda_norm = cuda_tag.strip().lower()

    if arch_norm not in HARDWARE_PROFILES:
        raise ValueError(
            f"Unsupported --arch '{arch}'. Choose from: {sorted(HARDWARE_PROFILES)}."
        )

    profile = HARDWARE_PROFILES[arch_norm]

    if cuda_norm in profile["forbidden_cuda_tags"] or "cu130" in cuda_norm:
        raise ValueError(
            f"FAIL-CLOSED: CUDA tag '{cuda_tag}' is forbidden for {arch_norm} "
            f"({profile['gpu_name']}). Host driver baseline is CUDA 12.4; use 'cu124' "
            f"(never install cu130 wheels)."
        )

    if dtype_norm in profile["forbidden_dtypes"] or dtype_norm not in profile["allowed_dtypes"]:
        raise ValueError(
            f"FAIL-CLOSED: dtype '{dtype}' is forbidden/unsupported on {arch_norm} "
            f"({profile['gpu_name']}). Allowed dtypes for {arch_norm}: "
            f"{list(profile['allowed_dtypes'])}. Recommended: {profile['recommended_dispatch']}."
        )

    if kv_dtype is not None:
        kv_norm = kv_dtype.strip().lower()
        if arch_norm == "sm_80" and kv_norm in ("fp8", "fp8_native", "nvfp4"):
            raise ValueError(
                f"FAIL-CLOSED: KV-cache dtype '{kv_dtype}' is forbidden on sm_80 (A800 Ampere). "
                "Use 'bf16' KV cache on sm_80, or route FP8 KV cache to sm_89/sm_120."
            )

    return {
        "policy_ok": True,
        "arch": arch_norm,
        "gpu_name": profile["gpu_name"],
        "vram_gib": profile["vram_gib"],
        "dtype": dtype_norm,
        "kv_dtype": kv_dtype.strip().lower() if kv_dtype else dtype_norm,
        "cuda_tag": cuda_norm,
        "cuda_baseline": profile["cuda_baseline"],
        "recommended_dispatch": profile["recommended_dispatch"],
    }


def load_specimen_config(filename: str) -> dict[str, Any]:
    """Load a verified model config JSON from assets/configs/specimens/."""
    path = REPO_ROOT / "assets" / "configs" / "specimens" / filename
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def fail_closed_exit(message: str, code: int = 2) -> None:
    """Print structured fail-closed JSON to stderr and exit with non-zero code."""
    payload = {"status": "error", "fail_closed": True, "reason": message}
    print(json.dumps(payload, ensure_ascii=False, indent=2), file=sys.stderr)
    raise SystemExit(code)


def format_optional_dep_hint(recipe_id: str, mode: str, missing: list[str]) -> str:
    """Return an actionable CUDA 12.4 install hint for non-dry-run modes."""
    pkgs = " ".join(missing)
    return (
        f"[{recipe_id}] --mode {mode} requires optional runtime packages: {pkgs}. "
        "For 1xA800-80GB (sm_80, CUDA 12.4), install PyTorch with CUDA 12.4 wheels "
        "(e.g. `pip install torch --index-url https://download.pytorch.org/whl/cu124`; "
        "never install cu130) plus recipe dependencies, or run `--mode dry-run` on CPU."
    )


__all__ = [
    "HARDWARE_PROFILES",
    "RECIPE_REGISTRY",
    "REPO_ROOT",
    "fail_closed_exit",
    "format_optional_dep_hint",
    "load_specimen_config",
    "validate_hardware_policy",
]
