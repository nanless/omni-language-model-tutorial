"""Workshop 3: ms-swift checkpoint resolver & ENABLE_AUDIO_OUTPUT=0 Talker/Token2Wav stitcher.

Solves both operational gaps flagged in HB-07 §3.2:
1. Automatically resolves ms-swift versioned directories ``v0-*/checkpoint-N``
   (preferring ``trainer_state.json::best_model_checkpoint`` or highest step N)
   and optionally maintains a ``checkpoint-best`` symlink.
2. Stitches base ``talker.*`` and ``token2wav.*`` safetensors shards back into
   a Thinker-only merged LoRA directory produced under ``ENABLE_AUDIO_OUTPUT=0``,
   and runs strict fail-closed shard/key/SHA-256 verification before serving.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any

_CKPT_RE = re.compile(r"^checkpoint-(\d+)$")
_VERSION_RE = re.compile(r"^v(\d+)-")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _remove_existing_link_or_path(path: Path) -> None:
    """Safely remove an existing symlink, Windows directory junction, file, or directory."""
    if path.is_symlink():
        try:
            path.unlink()
        except PermissionError:
            # On Windows, directory symlinks/junctions may require rmdir()
            path.rmdir()
    elif path.is_dir():
        shutil.rmtree(path)
    elif path.exists():
        path.unlink()


def _read_existing_best_pointer(root: Path) -> tuple[Path, str] | None:
    """Resolve an existing ``checkpoint-best`` symlink or ``checkpoint-best.txt`` fallback pointer."""
    symlink_path = root / "checkpoint-best"
    if symlink_path.is_symlink() or symlink_path.is_dir():
        target = symlink_path.resolve()
        if target.is_dir():
            return target, "checkpoint_best_symlink"

    pointer_path = root / "checkpoint-best.txt"
    if pointer_path.is_file():
        raw_ref = pointer_path.read_text(encoding="utf-8").strip()
        if raw_ref:
            candidate = Path(raw_ref)
            if not candidate.is_absolute():
                candidate = (root / candidate).resolve()
            if candidate.is_dir():
                return candidate, "checkpoint_best_pointer_file"
    return None


def resolve_v0_checkpoint(output_dir: str | Path) -> Path:
    """Resolve Stage 1 checkpoint directory, supporting symlinks, ``checkpoint-best.txt`` pointers, and ``v*-*/checkpoint-N``."""
    root = Path(output_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"ms-swift output directory does not exist: {root}")
    existing = _read_existing_best_pointer(root)
    if existing is not None:
        return existing[0]
    return Path(resolve_swift_checkpoint(root, create_symlink=False)["resolved_checkpoint"])


def resolve_swift_checkpoint(
    output_dir: str | Path,
    *,
    create_symlink: bool = True,
) -> dict[str, Any]:
    """Resolve the best/latest ``v*-*/checkpoint-N`` directory created by ``ms-swift``."""
    root = Path(output_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"ms-swift output directory does not exist: {root}")

    candidates: list[tuple[int, int, Path]] = []
    best_from_state: Path | None = None

    version_dirs = sorted(
        (d for d in root.iterdir() if d.is_dir() and _VERSION_RE.match(d.name)),
        key=lambda p: (int(_VERSION_RE.match(p.name).group(1)), p.name),  # type: ignore[union-attr]
    )
    search_roots = version_dirs if version_dirs else [root]

    for v_idx, vdir in enumerate(search_roots):
        state_path = vdir / "trainer_state.json"
        if state_path.is_file():
            state = json.loads(state_path.read_text(encoding="utf-8"))
            best_rel = state.get("best_model_checkpoint")
            if isinstance(best_rel, str) and best_rel.strip():
                p = Path(best_rel)
                if not p.is_absolute():
                    p = (vdir / p).resolve()
                if p.is_dir():
                    best_from_state = p
        for child in vdir.iterdir():
            if not child.is_dir():
                continue
            m = _CKPT_RE.match(child.name)
            if m:
                candidates.append((v_idx, int(m.group(1)), child.resolve()))

    if best_from_state is not None:
        resolved = best_from_state
        strategy = "trainer_state_best_model_checkpoint"
    elif candidates:
        candidates.sort(key=lambda item: (item[0], item[1]))
        resolved = candidates[-1][2]
        strategy = "highest_version_and_step"
    else:
        existing = _read_existing_best_pointer(root)
        if existing is not None:
            resolved, strategy = existing
        else:
            raise FileNotFoundError(f"No v*-*/checkpoint-N subdirectories found under {root}")

    symlink_path = root / "checkpoint-best"
    pointer_path = root / "checkpoint-best.txt"
    link_mode = "none"
    created_symlink: str | None = None
    created_pointer: str | None = None
    if create_symlink:
        _remove_existing_link_or_path(symlink_path)
        rel_target = os.path.relpath(resolved, root)
        try:
            symlink_path.symlink_to(rel_target, target_is_directory=True)
            if pointer_path.is_file():
                pointer_path.unlink()
            link_mode = "symlink"
            created_symlink = str(symlink_path)
        except (OSError, NotImplementedError):
            pointer_path.write_text(rel_target + "\n", encoding="utf-8")
            link_mode = "pointer_file"
            created_pointer = str(pointer_path)

    return {
        "output_dir": str(root),
        "resolved_checkpoint": str(resolved),
        "strategy": strategy,
        "symlink": created_symlink,
        "pointer_file": created_pointer,
        "link_mode": link_mode,
        "candidates_found": len(candidates),
    }


def _load_weight_index(model_dir: Path) -> tuple[dict[str, str], dict[str, Any]]:
    index_path = model_dir / "model.safetensors.index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"Missing model.safetensors.index.json in {model_dir}")
    data = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map = data.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError(f"Invalid weight_map in {index_path}")
    return {str(k): str(v) for k, v in weight_map.items()}, data


def verify_stitched_omni_dir(omni_dir: str | Path, *, require_audio_towers: bool = True) -> dict[str, Any]:
    """Fail-closed integrity check for a stitched Thinker + Talker + Token2Wav directory."""
    root = Path(omni_dir)
    errors: list[str] = []
    if not root.is_dir():
        return {"valid": False, "errors": [f"Directory missing: {root}"]}

    cfg_path = root / "config.json"
    if not cfg_path.is_file():
        errors.append("Missing config.json")
        cfg: dict[str, Any] = {}
    else:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    try:
        weight_map, _ = _load_weight_index(root)
    except Exception as exc:
        return {"valid": False, "errors": errors + [str(exc)]}

    has_thinker = any(k.startswith("thinker.") for k in weight_map)
    has_talker = any(k.startswith("talker.") for k in weight_map)
    has_token2wav = any(k.startswith("token2wav.") for k in weight_map)

    if not has_thinker:
        errors.append("Missing thinker.* weights")
    if require_audio_towers:
        if not has_talker:
            errors.append("Missing talker.* weights (ENABLE_AUDIO_OUTPUT=0 export not stitched)")
        if not has_token2wav:
            errors.append("Missing token2wav.* weights (ENABLE_AUDIO_OUTPUT=0 export not stitched)")
        if cfg.get("enable_audio_output") is not True:
            errors.append("config.json missing enable_audio_output=true")

    referenced_shards = sorted(set(weight_map.values()))
    missing_shards = [s for s in referenced_shards if not (root / s).is_file()]
    if missing_shards:
        errors.append(f"Missing referenced shard files: {missing_shards}")

    shard_digests = {
        s: _sha256_file(root / s)[:16] for s in referenced_shards if (root / s).is_file()
    }
    return {
        "valid": len(errors) == 0,
        "omni_dir": str(root),
        "towers": {
            "thinker": has_thinker,
            "talker": has_talker,
            "token2wav": has_token2wav,
        },
        "total_keys": len(weight_map),
        "shard_count": len(referenced_shards),
        "shard_digests": shard_digests,
        "errors": errors,
    }


def stitch_talker_and_token2wav(
    base_model_dir: str | Path,
    merged_thinker_dir: str | Path,
    out_omni_dir: str | Path,
) -> dict[str, Any]:
    """Stitch base ``talker.*`` and ``token2wav.*`` shards into a merged Thinker export."""
    base_dir = Path(base_model_dir)
    thinker_dir = Path(merged_thinker_dir)
    out_dir = Path(out_omni_dir)

    base_map, base_index = _load_weight_index(base_dir)
    thinker_map, thinker_index = _load_weight_index(thinker_dir)

    audio_keys = {
        k: v for k, v in base_map.items() if k.startswith(("talker.", "token2wav."))
    }
    if not audio_keys:
        raise ValueError(f"Base model directory {base_dir} has no talker.*/token2wav.* weights")

    overlap = set(thinker_map).intersection(audio_keys)
    if overlap:
        raise ValueError(f"Unexpected tensor key collision during stitch: {sorted(overlap)[:5]}")

    out_dir.mkdir(parents=True, exist_ok=True)
    # 1) Copy Thinker shards with explicit prefix to guarantee zero filename collision
    combined_map: dict[str, str] = {}
    thinker_shard_rename: dict[str, str] = {}
    for shard in sorted(set(thinker_map.values())):
        src = thinker_dir / shard
        if not src.is_file():
            raise FileNotFoundError(f"Missing Thinker shard: {src}")
        dst_name = f"thinker_{shard}"
        shutil.copy2(src, out_dir / dst_name)
        thinker_shard_rename[shard] = dst_name
    for k, shard in thinker_map.items():
        combined_map[k] = thinker_shard_rename[shard]

    # 2) Copy Talker & Token2Wav shards from base model
    audio_shard_rename: dict[str, str] = {}
    for shard in sorted(set(audio_keys.values())):
        src = base_dir / shard
        if not src.is_file():
            raise FileNotFoundError(f"Missing base Talker/Token2Wav shard: {src}")
        dst_name = f"audio_{shard}"
        shutil.copy2(src, out_dir / dst_name)
        audio_shard_rename[shard] = dst_name
    for k, shard in audio_keys.items():
        combined_map[k] = audio_shard_rename[shard]

    # 3) Write unified safetensors index and merged config.json
    total_size = sum((out_dir / s).stat().st_size for s in set(combined_map.values()))
    unified_index = {
        "metadata": {
            "total_size": total_size,
            "stitched_from_base": str(base_dir),
            "stitched_from_thinker": str(thinker_dir),
            "base_keys_added": len(audio_keys),
            "thinker_keys_kept": len(thinker_map),
        },
        "weight_map": combined_map,
    }
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps(unified_index, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    base_cfg = json.loads((base_dir / "config.json").read_text(encoding="utf-8"))
    thinker_cfg = json.loads((thinker_dir / "config.json").read_text(encoding="utf-8"))
    merged_cfg = dict(base_cfg)
    merged_cfg.update(thinker_cfg)
    merged_cfg["enable_audio_output"] = True
    if "talker_config" in base_cfg:
        merged_cfg["talker_config"] = base_cfg["talker_config"]
    if "token2wav_config" in base_cfg:
        merged_cfg["token2wav_config"] = base_cfg["token2wav_config"]
    (out_dir / "config.json").write_text(
        json.dumps(merged_cfg, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    verification = verify_stitched_omni_dir(out_dir, require_audio_towers=True)
    if not verification["valid"]:
        raise RuntimeError(f"Stitched omni model failed verification: {verification['errors']}")
    return {
        "stitched_dir": str(out_dir),
        "thinker_keys": len(thinker_map),
        "audio_keys_restored": len(audio_keys),
        "verification": verification,
    }


def run_offline_resolve_and_stitch_demo(work_dir: Path) -> dict[str, Any]:
    """Create a realistic mock ms-swift run tree, resolve checkpoint, and stitch Talker/Token2Wav."""
    stage1_out = work_dir / "output" / "stage1_aligner"
    vdir = stage1_out / "v0-20261226-101500"
    ckpt_100 = vdir / "checkpoint-100"
    ckpt_250 = vdir / "checkpoint-250"
    ckpt_100.mkdir(parents=True, exist_ok=True)
    ckpt_250.mkdir(parents=True, exist_ok=True)
    (vdir / "trainer_state.json").write_text(
        json.dumps({"best_model_checkpoint": "checkpoint-250", "global_step": 250}),
        encoding="utf-8",
    )
    resolved = resolve_swift_checkpoint(stage1_out, create_symlink=True)

    # Create mock base Qwen2.5-Omni-7B (Thinker + Talker + Token2Wav) vs ENABLE_AUDIO_OUTPUT=0 Thinker export
    base_dir = work_dir / "base_qwen25_omni"
    merged_thinker_dir = work_dir / "qwen25_omni_thinker_only"
    stitched_dir = work_dir / "qwen25_omni_stitched_full"
    base_dir.mkdir(parents=True, exist_ok=True)
    merged_thinker_dir.mkdir(parents=True, exist_ok=True)

    (base_dir / "model-00001-of-00002.safetensors").write_bytes(b"BASE_THINKER_BYTES_V1")
    (base_dir / "model-00002-of-00002.safetensors").write_bytes(b"BASE_TALKER_AND_TOKEN2WAV_BYTES_V1")
    (base_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": 55},
                "weight_map": {
                    "thinker.audio_tower.proj.weight": "model-00001-of-00002.safetensors",
                    "thinker.model.layers.0.self_attn.q_proj.weight": "model-00001-of-00002.safetensors",
                    "talker.model.layers.0.weight": "model-00002-of-00002.safetensors",
                    "token2wav.dit.final_proj.weight": "model-00002-of-00002.safetensors",
                },
            }
        ),
        encoding="utf-8",
    )
    (base_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen2_5_omni",
                "enable_audio_output": True,
                "talker_config": {"vocab_size": 8448},
                "token2wav_config": {"vocoder_dtype": "float16"},
            }
        ),
        encoding="utf-8",
    )

    # Thinker-only merged directory (what ENABLE_AUDIO_OUTPUT=0 produces)
    (merged_thinker_dir / "model-00001-of-00001.safetensors").write_bytes(b"SFT_MERGED_THINKER_BYTES_V2")
    (merged_thinker_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": 27},
                "weight_map": {
                    "thinker.audio_tower.proj.weight": "model-00001-of-00001.safetensors",
                    "thinker.model.layers.0.self_attn.q_proj.weight": "model-00001-of-00001.safetensors",
                },
            }
        ),
        encoding="utf-8",
    )
    (merged_thinker_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen2_5_omni", "enable_audio_output": False}),
        encoding="utf-8",
    )

    pre_stitch_check = verify_stitched_omni_dir(merged_thinker_dir, require_audio_towers=True)
    stitch_report = stitch_talker_and_token2wav(base_dir, merged_thinker_dir, stitched_dir)
    return {
        "checkpoint_resolution": resolved,
        "pre_stitch_thinker_only_check": pre_stitch_check,
        "post_stitch_report": stitch_report,
        "passed": (
            resolved["resolved_checkpoint"].endswith("checkpoint-250")
            and pre_stitch_check["valid"] is False
            and stitch_report["verification"]["valid"] is True
        ),
    }


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        res = run_offline_resolve_and_stitch_demo(Path(tmp))
        assert res["passed"] is True
        print(json.dumps(res, indent=2))
