#!/usr/bin/env python3
"""Guard N-07: Repository-Wide Audio Provenance & Anti-Fabrication Gate.

Deterministic, offline provenance and acoustic-physics gate (WAV via stdlib wave;
OGG/Opus, MP3, and FLAC decoded to real float32 PCM via ffmpeg).
Implements four core probe suites covering v4.0 audio authenticity contracts:
  - P-01: Manifest source allowlist (ALLOWED_V4_SOURCE_TYPES & DUPLEX_ALLOW_URL_HINTS),
          forbidden fabrication labels, fake duplex & cutoff date
  - P-02: Source-code Python AST & HTML/JS browser lab fabrication pattern scanner
  - P-03: Audio binary magic, full PCM decode (WAV/OGG/MP3/FLAC), duration/RMS silence
          physics (> -75 dB), stereo duplex independence & group copy-passthrough
  - P-04: Paragraph-level chapter prose honesty check (synthetic/probe clips mislabeled
          as authentic human recordings)

Usage:
    .venv/bin/python scripts/audit_audio_provenance.py --audit-only
    .venv/bin/python scripts/audit_audio_provenance.py --strict
    .venv/bin/python scripts/audit_audio_provenance.py --audit-only --json
"""
from __future__ import annotations

import argparse
import ast
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import wave
from typing import Any

import numpy as np

REPO_ROOT_DEFAULT = Path(__file__).resolve().parents[1]
CUTOFF_DATE = "2026-12-25"
MIN_NON_SILENT_RMS_DB = -75.0
LEGACY_MANIFEST_NAMES: frozenset[str] = frozenset({"MANIFEST_V2.json", "MANIFEST_REAL.json"})

DEFAULT_MANIFESTS: tuple[str, ...] = (
    "assets/audio/v2/MANIFEST_V2.json",
    "assets/audio/real_bench/MANIFEST_REAL.json",
    "assets/audio/v4_real/MANIFEST_V4_REAL.json",
    "assets/audio/AUDIO_MANIFEST_V4.json",
)

ALLOWED_V4_SOURCE_TYPES: frozenset[str] = frozenset(
    {
        "official_model_demo",
        "public_dataset_raw",
        "official_benchmark_sample",
        "recorded_human_open_license",
        "real_model_checkpoint_inference",
        "classical_dsp_on_real_speech",
        "real_public_archive",
        "public_domain_master",
        "cc_by_master",
        "cc0_master",
        "real_public_archive_transcode",
    }
)

FORBIDDEN_SOURCE_LABELS: tuple[str, ...] = (
    "macos-say",
    "controlled_tts_demo",
    "tts_synthesized_local",
    "dsp_faked_model_output",
    "concatenated_fake_duplex",
    "copy_passthrough",
    "oracle_mask_cheat",
    "synthetic_sine_vowel",
    "synthetic_pathology",
)

SYNTHETIC_OR_PROBE_TIERS: frozenset[str] = frozenset(
    {
        "controlled_tts_demo",
        "tts_synthesized_local",
        "dsp_faked_model_output",
        "concatenated_fake_duplex",
        "copy_passthrough",
        "oracle_mask_cheat",
        "synthetic_sine_vowel",
        "synthetic_pathology",
        "classical_dsp_on_real_speech",
        "real_derived_dsp",
        "controlled_dsp_from_pd_master",
        "controlled_dsp_from_cc0_master",
        "controlled_dsp_from_academic_master",
        "real_public_archive_dsp",
    }
)

# Real duplex datasets/models allowed as upstream sources for stereo_duplex clips
DUPLEX_ALLOW_URL_HINTS: tuple[str, ...] = (
    "full-duplex",
    "moshi",
    "kyutai",
    "personaplex",
    "omniflatten",
    "syncllm",
    "freeze-omni",
    "dgslm",
    "fisher",
    "switchboard",
    "magicdata",
    "callhome",
    "aec-challenge",
    "minicpm",
    "salmonn",
    "lslm",
    "fun-audio",
    "duplex",
    "interactivity-alignment",
)

SINGLE_SPEAKER_AUDIOBOOK_HINTS: tuple[str, ...] = (
    "librivox",
    "panghuang",
    "niulang",
    "zhufu",
    "macos-say",
    "deterministic-tts",
)

HTML_DISGUISE_PREFIXES: tuple[bytes, ...] = (
    b"<!doctype",
    b"<html",
    b"<head",
    b"<?xml",
    b"<svg",
    b"404 not found",
)

# P-02 JS harmonic/formant synthetic human speech indicators in offline HTML labs
JS_FAKE_VOICE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "js_harmonic_voice_synth",
        re.compile(
            r"Multi-harmonic\s+voiced\s+excitation|synthesizeVocoderAudio|"
            r"synthesizeProsodyAudio|synthesizeBinauralFOA|snakeBuzz|"
            r"vocal-tract\s+formants|make_breath_sigh|make_sibilant_hiss",
            re.IGNORECASE,
        ),
    ),
    (
        "js_oscillator_formant_synth",
        re.compile(
            r"createOscillator\s*\([^)]*\)[\s\S]{0,400}?(?:formant|vowel|f0|pitch|speech)",
            re.IGNORECASE,
        ),
    ),
    (
        "js_inline_wav_voice_synth",
        re.compile(
            r"function\s+encodeWav16Bytes\b[\s\S]{0,2000}?(?:formant|harmonics|f0|syllable)",
            re.IGNORECASE,
        ),
    ),
)

AUTOPLAY_RE = re.compile(r"<(?:audio|video)\b[^>]*\bautoplay\b", re.IGNORECASE)

# P-04 prose honesty patterns (do not blindly exempt mere "对比/对照/contrast" wording)
AUTHENTIC_HUMAN_CLAIM_RE = re.compile(
    r"(?:真实真人录音|真人实录|真实人类录音|真人原声|真实真人音频|"
    r"authentic\s+human\s+recording|bonafide\s+human\s+recording|real\s+human\s+recording)",
    re.IGNORECASE,
)
HONEST_SYNTH_QUALIFIER_RE = re.compile(
    r"(?:合成|探针|模拟|受控|非真人|沙盒|经典\s*DSP|DSP\s*探针|离线\s*TTS|"
    r"synthetic|probe|simulated|controlled|sandbox|non-human|tts)",
    re.IGNORECASE,
)
AUDIO_REF_RE = re.compile(r"([A-Za-z0-9_./-]+\.(?:wav|ogg|opus|flac|mp3))", re.IGNORECASE)


@dataclass(frozen=True)
class Finding:
    probe: str
    rule: str
    severity: str  # "P0", "P1", "INFO"
    target: str
    line: int | None
    message: str


def _contains_forbidden_label(text: str) -> str | None:
    low = text.lower()
    for label in FORBIDDEN_SOURCE_LABELS:
        if label in low:
            return label
    return None


def _is_v4_or_new_manifest(mpath: Path, data: dict[str, Any]) -> bool:
    schema_ver = str(data.get("schema_version", "") or "").strip()
    if schema_ver.startswith("4"):
        return True
    path_low = str(mpath).lower()
    if "v4_real" in path_low or "manifest_v4" in path_low:
        return True
    return mpath.name not in LEGACY_MANIFEST_NAMES


def _is_duplex_clip(clip: dict[str, Any]) -> bool:
    role = str(clip.get("role_in_group", "")).lower()
    cat = str(clip.get("category", "")).lower()
    cid = str(clip.get("id", "")).lower()
    gid = str(clip.get("group_id", "")).lower()
    notes = str(clip.get("notes", "")).lower()
    if role in {"stereo_duplex", "duplex_stereo_real"}:
        return True
    if "stereo_duplex" in cat or "full_duplex" in cat or "duplex" in cid or gid == "rb_t6":
        return True
    if int(clip.get("channels") or clip.get("ch") or 1) == 2 and "duplex" in notes:
        return True
    return False


# ---------------------------------------------------------------------------
# P-01: Manifest source allowlist, forbidden fabrication labels & shared gain
# ---------------------------------------------------------------------------

def probe_p01_manifests(
    root: Path,
    manifest_rel_paths: tuple[str, ...] = DEFAULT_MANIFESTS,
) -> tuple[list[Finding], list[tuple[Path, dict[str, Any]]]]:
    findings: list[Finding] = []
    loaded_clips: list[tuple[Path, dict[str, Any]]] = []

    for rel in manifest_rel_paths:
        mpath = Path(rel) if Path(rel).is_absolute() else (root / rel)
        if not mpath.is_file():
            continue
        try:
            data = json.loads(mpath.read_text(encoding="utf-8"))
        except Exception as exc:  # pragma: no cover - defensive parse guard
            findings.append(
                Finding(
                    probe="P-01",
                    rule="manifest_json_invalid",
                    severity="P0",
                    target=_rel_str(mpath, root),
                    line=None,
                    message=f"Failed to parse audio manifest JSON: {exc}",
                )
            )
            continue

        clips = data.get("clips", [])
        if not isinstance(clips, list):
            continue

        is_v4_manifest = _is_v4_or_new_manifest(mpath, data)
        group_gains: dict[str, list[tuple[str, float]]] = {}

        for clip in clips:
            if not isinstance(clip, dict):
                continue
            loaded_clips.append((mpath, clip))
            cid = str(clip.get("id", "<unknown>"))
            target = f"{_rel_str(mpath, root)}::{cid}"

            tier = str(clip.get("provenance_tier", "") or "")
            src_type = str(clip.get("source_type", "") or "")
            src_url = str(clip.get("upstream_url") or clip.get("source_url") or "")
            lic = str(clip.get("license", "") or "")
            notes = str(clip.get("notes", "") or "")
            verified_date = str(clip.get("provenance_verified_date", "") or "")

            # Strict allowlist enforcement for v4_real & any newly created manifests
            if is_v4_manifest:
                if not src_type or src_type not in ALLOWED_V4_SOURCE_TYPES:
                    findings.append(
                        Finding(
                            probe="P-01",
                            rule="source_type_not_in_allowlist",
                            severity="P0",
                            target=target,
                            line=None,
                            message=(
                                f"source_type '{src_type or '<missing>'}' is not in ALLOWED_V4_SOURCE_TYPES "
                                f"(strict allowlist enforced for v4/new manifests)."
                            ),
                        )
                    )

            # Check forbidden fabrication labels across provenance metadata
            for field_name, val in (
                ("provenance_tier", tier),
                ("source_type", src_type),
                ("source_url", src_url),
                ("license", lic),
                ("notes", notes),
            ):
                hit = _contains_forbidden_label(val)
                if hit:
                    findings.append(
                        Finding(
                            probe="P-01",
                            rule="forbidden_source_label",
                            severity="P0",
                            target=target,
                            line=None,
                            message=f"Forbidden fabrication label '{hit}' in field '{field_name}': {val[:120]}",
                        )
                    )
                    break

            # Validate source URL presence & disallow local/placeholder URLs
            if not src_url.strip():
                findings.append(
                    Finding(
                        probe="P-01",
                        rule="missing_upstream_url",
                        severity="P0",
                        target=target,
                        line=None,
                        message="Missing upstream_url / source_url provenance.",
                    )
                )
            else:
                low_url = src_url.lower()
                if any(bad in low_url for bad in ("local://", "localhost", "127.0.0.1", "example.com")):
                    findings.append(
                        Finding(
                            probe="P-01",
                            rule="non_public_upstream_url",
                            severity="P0",
                            target=target,
                            line=None,
                            message=f"Non-public or local synthetic source URL rejected: {src_url[:120]}",
                        )
                    )

            # Check cutoff date if present
            if verified_date and re.match(r"^\d{4}-\d{2}-\d{2}$", verified_date):
                if verified_date > CUTOFF_DATE:
                    findings.append(
                        Finding(
                            probe="P-01",
                            rule="cutoff_date_exceeded",
                            severity="P0",
                            target=target,
                            line=None,
                            message=f"provenance_verified_date '{verified_date}' exceeds cutoff {CUTOFF_DATE}.",
                        )
                    )

            # Check fake duplex derived from single-speaker audiobooks or unverified public sources
            if _is_duplex_clip(clip):
                combined_src = " ".join(
                    [
                        src_url,
                        notes,
                        str(clip.get("attribution", "")),
                        json.dumps(clip.get("base_masters", []), ensure_ascii=False),
                    ]
                ).lower()
                bad_hint = next((h for h in SINGLE_SPEAKER_AUDIOBOOK_HINTS if h in combined_src), None)
                if bad_hint:
                    findings.append(
                        Finding(
                            probe="P-01",
                            rule="fake_duplex_audiobook_source",
                            severity="P0",
                            target=target,
                            line=None,
                            message=f"Duplex stereo clip relies on single-speaker/TTS source ('{bad_hint}').",
                        )
                    )
                elif src_url.strip():
                    url_low = src_url.lower()
                    if not any(hint in url_low for hint in DUPLEX_ALLOW_URL_HINTS):
                        findings.append(
                            Finding(
                                probe="P-01",
                                rule="duplex_source_not_in_allowlist",
                                severity="P0",
                                target=target,
                                line=None,
                                message=(
                                    f"Duplex stereo clip upstream URL does not match any verified public duplex "
                                    f"source in DUPLEX_ALLOW_URL_HINTS: {src_url[:120]}"
                                ),
                            )
                        )

            # Track group export_gain for shared-gain consistency
            gid = str(clip.get("group_id", "") or "")
            eg = clip.get("export_gain")
            if gid and isinstance(eg, (int, float)):
                group_gains.setdefault(gid, []).append((cid, float(eg)))

        for gid, entries in group_gains.items():
            if len(entries) < 2:
                continue
            vals = [g for _, g in entries]
            span = max(vals) - min(vals)
            if span > 1e-5:
                findings.append(
                    Finding(
                        probe="P-01",
                        rule="shared_gain_drift",
                        severity="P1",
                        target=f"{_rel_str(mpath, root)}::group:{gid}",
                        line=None,
                        message=f"Group '{gid}' export_gain drift {span:.6g} exceeds 1e-5 across {len(entries)} clips.",
                    )
                )

    return findings, loaded_clips


# ---------------------------------------------------------------------------
# P-02: Source-code Python AST & HTML/JS fabrication pattern scanner
# ---------------------------------------------------------------------------

def _ast_name_repr(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{_ast_name_repr(node.value)}.{node.attr}"
    if isinstance(node, ast.Subscript):
        return _ast_name_repr(node.value)
    return ""


def _const_float(node: ast.AST) -> float | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        inner = _const_float(node.operand)
        return -inner if inner is not None else None
    return None


def scan_python_ast_for_fabrication(source_text: str, rel_path: str) -> list[Finding]:
    """Inspect a Python audio-generator or toy file via AST + comment checks."""
    findings: list[Finding] = []
    try:
        tree = ast.parse(source_text, filename=rel_path)
    except SyntaxError as exc:
        findings.append(
            Finding(
                probe="P-02",
                rule="python_syntax_error",
                severity="P1",
                target=rel_path,
                line=exc.lineno,
                message=f"Could not parse Python AST: {exc.msg}",
            )
        )
        return findings

    lines = source_text.splitlines()

    # Check explicit fabrication confession comments or banned helper names
    for idx, raw_line in enumerate(lines, 1):
        if re.search(r"No enhancement model was run", raw_line, re.IGNORECASE):
            findings.append(
                Finding(
                    probe="P-02",
                    rule="ast_copy_passthrough_comment",
                    severity="P0",
                    target=rel_path,
                    line=idx,
                    message="Comment explicitly admits dry reference passthrough ('No enhancement model was run').",
                )
            )

    for node in ast.walk(tree):
        # 1. clean_speech.copy() / dry_speech.copy() passthrough assigned to output
        if isinstance(node, ast.Assign):
            target_names = [_ast_name_repr(t).lower() for t in node.targets]
            val = node.value
            if isinstance(val, ast.Call) and isinstance(val.func, ast.Attribute) and val.func.attr == "copy":
                src_name = _ast_name_repr(val.func.value).lower()
                if any(tok in src_name for tok in ("clean_speech", "clean_ref", "dry_speech", "authentic_ref")):
                    findings.append(
                        Finding(
                            probe="P-02",
                            rule="ast_clean_speech_copy_passthrough",
                            severity="P0",
                            target=rel_path,
                            line=getattr(node, "lineno", None),
                            message=f"Direct copy passthrough `{_ast_name_repr(val.func.value)}.copy()` assigned to {', '.join(target_names)}.",
                        )
                    )

            # 2. Hardcoded scalar multiplication faking neural intervention (e.g. 0.22 * benign)
            joined_targets = " ".join(target_names)
            if any(
                hint in joined_targets
                for hint in ("naive_muted", "sar_ok", "steered", "intervened", "ablation", "suppressed", "guard_out")
            ):
                for sub in ast.walk(val):
                    if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Mult):
                        c_left = _const_float(sub.left)
                        c_right = _const_float(sub.right)
                        var_part = _ast_name_repr(sub.right if c_left is not None else sub.left).lower()
                        coeff = c_left if c_left is not None else c_right
                        if (
                            coeff is not None
                            and 0.0 < abs(coeff) < 0.99
                            and any(v in var_part for v in ("benign", "speech", "clean", "target", "audio"))
                        ):
                            findings.append(
                                Finding(
                                    probe="P-02",
                                    rule="ast_scalar_fake_neural_intervention",
                                    severity="P0",
                                    target=rel_path,
                                    line=getattr(node, "lineno", None),
                                    message=(
                                        f"Hardcoded scalar attenuation `{coeff} * {var_part}` assigned to "
                                        f"`{joined_targets}` masquerading as neural intervention."
                                    ),
                                )
                            )
                            break

        # 3. 3.2-3.4 kHz brickwall low-pass faking neural RVQ watermark washing
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], (ast.Lt, ast.LtE)):
            left_repr = _ast_name_repr(node.left).lower()
            left_is_freq = "freq" in left_repr
            if isinstance(node.left, ast.Call):
                call_repr = _ast_name_repr(node.left.func).lower()
                if "rfftfreq" in call_repr or "fftfreq" in call_repr:
                    left_is_freq = True
            rhs_val = _const_float(node.comparators[0])
            if left_is_freq and rhs_val is not None and 3000.0 <= rhs_val <= 3600.0:
                if re.search(r"rvq|watermark|codec|wash", source_text, re.IGNORECASE):
                    findings.append(
                        Finding(
                            probe="P-02",
                            rule="ast_brickwall_lpf_fake_rvq",
                            severity="P0",
                            target=rel_path,
                            line=getattr(node, "lineno", None),
                            message=f"Brickwall FFT low-pass cutoff <= {rhs_val:.1f} Hz used in RVQ/watermark script.",
                        )
                    )

        # 4. Local OS TTS subprocess calls ("say", "espeak", "pyttsx3")
        if isinstance(node, ast.Call):
            fn_name = _ast_name_repr(node.func).lower()
            if fn_name.startswith("subprocess.") or fn_name in {"os.system", "os.popen"}:
                if node.args:
                    arg0 = node.args[0]
                    cmd_str = ""
                    if isinstance(arg0, (ast.List, ast.Tuple)) and arg0.elts:
                        first = arg0.elts[0]
                        if isinstance(first, ast.Constant) and isinstance(first.value, str):
                            cmd_str = first.value.strip().lower()
                    elif isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                        cmd_str = arg0.value.strip().lower().split()[0] if arg0.value.strip() else ""
                    if cmd_str in {"say", "/usr/bin/say", "espeak", "espeak-ng"}:
                        findings.append(
                            Finding(
                                probe="P-02",
                                rule="ast_local_tts_subprocess",
                                severity="P0",
                                target=rel_path,
                                line=getattr(node, "lineno", None),
                                message=f"Local OS TTS command '{cmd_str}' invoked via `{fn_name}`.",
                            )
                        )

        # 5. Forbidden helper function definitions (oracle mask / synthetic sigh / fake formant speech)
        if isinstance(node, ast.FunctionDef):
            low_fn = node.name.lower()
            if any(
                bad in low_fn
                for bad in ("oracle_wiener", "oracle_mask", "make_breath_sigh", "make_sibilant_hiss")
            ):
                findings.append(
                    Finding(
                        probe="P-02",
                        rule="ast_forbidden_fake_helper",
                        severity="P0",
                        target=rel_path,
                        line=node.lineno,
                        message=f"Forbidden synthetic/oracle audio helper definition `{node.name}`.",
                    )
                )

    return findings


def scan_html_lab_for_fabrication(html_text: str, rel_path: str) -> list[Finding]:
    """Scan offline browser lab HTML for JS harmonic voice synthesizers and autoplay violations."""
    findings: list[Finding] = []
    for rule_name, rx in JS_FAKE_VOICE_PATTERNS:
        m = rx.search(html_text)
        if m:
            lineno = html_text.count("\n", 0, m.start()) + 1
            findings.append(
                Finding(
                    probe="P-02",
                    rule=rule_name,
                    severity="P0",
                    target=rel_path,
                    line=lineno,
                    message=f"Browser lab uses synthetic JS oscillator/formant audio pattern ({rule_name}).",
                )
            )
    for m in AUTOPLAY_RE.finditer(html_text):
        lineno = html_text.count("\n", 0, m.start()) + 1
        findings.append(
            Finding(
                probe="P-02",
                rule="html_audio_autoplay",
                severity="P0",
                target=rel_path,
                line=lineno,
                message="Disallowed autoplay attribute detected on <audio>/<video> element.",
            )
        )
    return findings


def probe_p02_source_ast(root: Path) -> list[Finding]:
    findings: list[Finding] = []
    py_files: list[Path] = []
    py_files.extend(sorted(root.glob("codes/chapters/**/examples/generate_ch*_audio.py")))
    py_files.extend(sorted(root.glob("codes/toys/toy*.py")))
    v2_builder = root / "scripts" / "build_audio_pack_v2.py"
    if v2_builder.is_file():
        py_files.append(v2_builder)

    seen: set[Path] = set()
    for path in py_files:
        if path in seen or not path.is_file():
            continue
        seen.add(path)
        text = path.read_text(encoding="utf-8", errors="replace")
        findings.extend(scan_python_ast_for_fabrication(text, _rel_str(path, root)))

    for html_path in sorted(root.glob("assets/readme/lab/*.html")):
        text = html_path.read_text(encoding="utf-8", errors="replace")
        findings.extend(scan_html_lab_for_fabrication(text, _rel_str(html_path, root)))

    return findings


# ---------------------------------------------------------------------------
# P-03: Audio binary magic, duration/silence physics, stereo duplex & copy check
# ---------------------------------------------------------------------------

def detect_audio_magic(header: bytes) -> str | None:
    if len(header) < 12:
        return None
    low_head = header[:64].lstrip().lower()
    for bad in HTML_DISGUISE_PREFIXES:
        if low_head.startswith(bad):
            return "HTML_OR_TEXT_DISGUISE"
    if header[:4] == b"RIFF" and header[8:12] == b"WAVE":
        return "WAV"
    if header[:4] == b"OggS":
        return "OGG"
    if header[:4] == b"fLaC":
        return "FLAC"
    if header[:3] == b"ID3" or (header[0] == 0xFF and (header[1] & 0xE0) == 0xE0):
        return "MP3"
    return None


def _read_wav_float64(path: Path) -> tuple[int, int, np.ndarray]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)
    if sw == 2:
        arr = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    elif sw == 1:
        arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
    elif sw == 4:
        arr = np.frombuffer(raw, dtype="<i4").astype(np.float64) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sw} bytes")
    if ch > 1:
        usable = (arr.size // ch) * ch
        arr = arr[:usable].reshape(-1, ch)
    else:
        arr = arr.reshape(-1, 1)
    return sr, ch, arr


def _probe_channels_ffprobe(audio_path: Path) -> int | None:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return None
    proc = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=channels",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(audio_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return None
    txt = proc.stdout.strip().splitlines()
    if txt and txt[0].strip().isdigit():
        val = int(txt[0].strip())
        if val > 0:
            return val
    return None


def _decode_compressed_via_ffmpeg(
    audio_path: Path,
    channels: int,
    sample_rate: int = 16000,
) -> tuple[int, int, np.ndarray]:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg binary not found in PATH; required for OGG/MP3/FLAC PCM verification.")
    ch = max(1, int(channels))
    proc = subprocess.run(
        [
            ffmpeg,
            "-v",
            "error",
            "-i",
            str(audio_path),
            "-f",
            "f32le",
            "-ac",
            str(ch),
            "-ar",
            str(sample_rate),
            "-",
        ],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise ValueError(f"ffmpeg decode failed (rc={proc.returncode}): {err[:200]}")
    if not proc.stdout:
        raise ValueError("ffmpeg produced empty PCM output.")
    arr = np.frombuffer(proc.stdout, dtype="<f4").astype(np.float64)
    usable = (arr.size // ch) * ch
    if usable == 0:
        raise ValueError("ffmpeg decoded zero complete audio frames.")
    return sample_rate, ch, arr[:usable].reshape(-1, ch)


def _rms_dbfs(sig: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(sig ** 2))) if sig.size else 0.0
    return float(20.0 * np.log10(max(rms, 1e-12)))


def inspect_audio_file_physics(
    audio_path: Path,
    *,
    rel_target: str,
    expect_duplex: bool = False,
    declared_duration_s: float | None = None,
    declared_channels: int | None = None,
) -> tuple[list[Finding], np.ndarray | None]:
    findings: list[Finding] = []
    if not audio_path.is_file():
        findings.append(
            Finding(
                probe="P-03",
                rule="audio_file_missing",
                severity="P0",
                target=rel_target,
                line=None,
                message=f"Registered audio file does not exist on disk: {rel_target}",
            )
        )
        return findings, None

    size = audio_path.stat().st_size
    if size < 128:
        findings.append(
            Finding(
                probe="P-03",
                rule="audio_file_too_small",
                severity="P0",
                target=rel_target,
                line=None,
                message=f"Audio file is truncated ({size} bytes < 128 bytes).",
            )
        )
        return findings, None

    with audio_path.open("rb") as fh:
        head = fh.read(256)

    magic = detect_audio_magic(head)
    if magic is None or magic == "HTML_OR_TEXT_DISGUISE":
        findings.append(
            Finding(
                probe="P-03",
                rule="invalid_audio_magic",
                severity="P0",
                target=rel_target,
                line=None,
                message=f"Invalid audio magic header ({magic or 'UNKNOWN'}); possible HTML 404 disguise or corrupt file.",
            )
        )
        return findings, None

    sr = 16000
    ch = 1
    samples: np.ndarray | None = None

    if magic == "WAV":
        try:
            sr, ch, samples = _read_wav_float64(audio_path)
        except Exception as exc:
            findings.append(
                Finding(
                    probe="P-03",
                    rule="wav_decode_error",
                    severity="P0",
                    target=rel_target,
                    line=None,
                    message=f"Failed to decode WAV payload: {exc}",
                )
            )
            return findings, None
    elif magic in {"OGG", "FLAC", "MP3"}:
        native_ch: int | None = None
        if magic == "OGG":
            opus_idx = head.find(b"OpusHead")
            if opus_idx >= 0 and len(head) >= opus_idx + 12:
                native_ch = int(head[opus_idx + 9])
                if declared_channels is not None and native_ch != declared_channels:
                    findings.append(
                        Finding(
                            probe="P-03",
                            rule="ogg_channel_mismatch",
                            severity="P0",
                            target=rel_target,
                            line=None,
                            message=(
                                f"OpusHead channel count ({native_ch}) != "
                                f"manifest declared channels ({declared_channels})."
                            ),
                        )
                    )
        elif magic == "FLAC":
            if len(head) >= 42:
                sr_ch_bits = struct.unpack(">Q", head[18:26])[0]
                native_ch = int(((sr_ch_bits >> 41) & 0x7) + 1)
                if declared_channels is not None and native_ch != declared_channels:
                    findings.append(
                        Finding(
                            probe="P-03",
                            rule="audio_channel_mismatch",
                            severity="P0",
                            target=rel_target,
                            line=None,
                            message=(
                                f"FLAC STREAMINFO channel count ({native_ch}) != "
                                f"manifest declared channels ({declared_channels})."
                            ),
                        )
                    )

        if native_ch is None:
            native_ch = _probe_channels_ffprobe(audio_path)
            if native_ch is not None and declared_channels is not None and native_ch != declared_channels:
                findings.append(
                    Finding(
                        probe="P-03",
                        rule="audio_channel_mismatch",
                        severity="P0",
                        target=rel_target,
                        line=None,
                        message=(
                            f"{magic} stream channel count ({native_ch}) != "
                            f"manifest declared channels ({declared_channels})."
                        ),
                    )
                )

        decode_ch = native_ch or declared_channels or (2 if expect_duplex else 1)
        try:
            sr, ch, samples = _decode_compressed_via_ffmpeg(audio_path, decode_ch, sample_rate=16000)
        except Exception as exc:
            findings.append(
                Finding(
                    probe="P-03",
                    rule="audio_decode_error",
                    severity="P0",
                    target=rel_target,
                    line=None,
                    message=f"Failed to decode {magic} payload via ffmpeg: {exc}",
                )
            )
            return findings, None

    if samples is None:
        return findings, None

    # Unified PCM physics checks across WAV, OGG/Opus, MP3, and FLAC
    dur = samples.shape[0] / float(max(sr, 1))
    if dur <= 0.3:
        findings.append(
            Finding(
                probe="P-03",
                rule="duration_too_short",
                severity="P0",
                target=rel_target,
                line=None,
                message=f"{magic} duration {dur:.3f}s <= 0.300s minimum threshold.",
            )
        )

    rms_db = _rms_dbfs(samples)
    peak = float(np.max(np.abs(samples))) if samples.size else 0.0
    if rms_db <= MIN_NON_SILENT_RMS_DB or peak < 1e-4:
        findings.append(
            Finding(
                probe="P-03",
                rule="all_zero_or_silent_audio",
                severity="P0",
                target=rel_target,
                line=None,
                message=f"{magic} is silent/all-zero (rms={rms_db:.2f} dBFS <= {MIN_NON_SILENT_RMS_DB:.1f} dB, peak={peak:.2e}).",
            )
        )

    if expect_duplex:
        if ch != 2:
            findings.append(
                Finding(
                    probe="P-03",
                    rule="duplex_not_stereo",
                    severity="P0",
                    target=rel_target,
                    line=None,
                    message=f"stereo_duplex {magic} clip has {ch} channel(s), expected 2 independent channels.",
                )
            )
        else:
            left = samples[:, 0]
            right = samples[:, 1]
            rms_l_db = _rms_dbfs(left)
            rms_r_db = _rms_dbfs(right)
            if rms_l_db <= MIN_NON_SILENT_RMS_DB or rms_r_db <= MIN_NON_SILENT_RMS_DB:
                findings.append(
                    Finding(
                        probe="P-03",
                        rule="duplex_one_channel_silent",
                        severity="P0",
                        target=rel_target,
                        line=None,
                        message=(
                            f"stereo_duplex {magic} clip has silent channel "
                            f"(rms_L={rms_l_db:.2f} dB, rms_R={rms_r_db:.2f} dB)."
                        ),
                    )
                )
            else:
                lc = left - np.mean(left)
                rc = right - np.mean(right)
                denom = float(np.linalg.norm(lc) * np.linalg.norm(rc))
                corr = abs(float(np.dot(lc, rc)) / denom) if denom > 1e-12 else 1.0
                if corr > 0.85:
                    findings.append(
                        Finding(
                            probe="P-03",
                            rule="duplex_fake_mono_duplicated_stereo",
                            severity="P0",
                            target=rel_target,
                            line=None,
                            message=(
                                f"stereo_duplex {magic} L/R correlation |r|={corr:.4f} > 0.85 "
                                f"(duplicated mono pseudo-stereo)."
                            ),
                        )
                    )

    return findings, samples


def probe_p03_audio_physics(
    root: Path,
    loaded_clips: list[tuple[Path, dict[str, Any]]],
) -> list[Finding]:
    findings: list[Finding] = []
    # Track decoded PCM signals (WAV/OGG/MP3/FLAC) per group for copy-passthrough cross-check
    group_signals: dict[str, list[tuple[str, str, np.ndarray]]] = {}

    for _mpath, clip in loaded_clips:
        rel_p = str(clip.get("path", "") or "")
        if not rel_p:
            continue
        apath = Path(rel_p) if Path(rel_p).is_absolute() else (root / rel_p)
        dur = clip.get("duration_s")
        if dur is None and isinstance(clip.get("acoustic_metrics"), dict):
            dur = clip["acoustic_metrics"].get("duration")
        ch = clip.get("channels")
        if ch is None and isinstance(clip.get("acoustic_metrics"), dict):
            ch = clip["acoustic_metrics"].get("ch")
        clip_findings, pcm_sig = inspect_audio_file_physics(
            apath,
            rel_target=rel_p,
            expect_duplex=_is_duplex_clip(clip),
            declared_duration_s=float(dur) if isinstance(dur, (int, float)) else None,
            declared_channels=int(ch) if isinstance(ch, (int, float)) else None,
        )
        findings.extend(clip_findings)

        gid = str(clip.get("group_id", "") or "")
        role = str(clip.get("role_in_group") or clip.get("category") or "")
        dsp_op = str(clip.get("classical_dsp_operator") or "")
        if gid and pcm_sig is not None and dsp_op != "stft_cola_window_tradeoff":
            group_signals.setdefault(gid, []).append((str(clip.get("id", rel_p)), role, pcm_sig))

    # Pairwise anti copy-passthrough check within each group across ALL decoded formats
    for gid, items in group_signals.items():
        if len(items) < 2:
            continue
        for i in range(len(items)):
            id_a, role_a, sig_a = items[i]
            for j in range(i + 1, len(items)):
                id_b, role_b, sig_b = items[j]
                if role_a and role_b and role_a == role_b:
                    continue
                n_frames = min(sig_a.shape[0], sig_b.shape[0])
                if n_frames < 1600:
                    continue
                if sig_a.shape[1] == sig_b.shape[1]:
                    va = sig_a[:n_frames].reshape(-1)
                    vb = sig_b[:n_frames].reshape(-1)
                else:
                    va = sig_a[:n_frames].mean(axis=1)
                    vb = sig_b[:n_frames].mean(axis=1)
                xa = va - np.mean(va)
                xb = vb - np.mean(vb)
                na = float(np.linalg.norm(xa))
                nb = float(np.linalg.norm(xb))
                if na < 1e-9 or nb < 1e-9:
                    continue
                corr = abs(float(np.dot(xa, xb)) / (na * nb))
                db_diff = abs(20.0 * np.log10((na + 1e-12) / (nb + 1e-12)))
                if corr > 0.995 and db_diff < 0.3:
                    findings.append(
                        Finding(
                            probe="P-03",
                            rule="waveform_copy_passthrough",
                            severity="P0",
                            target=f"group:{gid}::{id_a}<->{id_b}",
                            line=None,
                            message=(
                                f"Identical waveform copy-passthrough detected between '{id_a}' and '{id_b}' "
                                f"(|r|={corr:.5f} > 0.995, ΔdB={db_diff:.3f} < 0.3)."
                            ),
                        )
                    )

    return findings


# ---------------------------------------------------------------------------
# P-04: Paragraph-level chapter prose honesty verification
# ---------------------------------------------------------------------------

def _iter_markdown_paragraphs(text: str) -> list[tuple[int, str]]:
    """Yield (start_lineno, paragraph_text) outside fenced code blocks."""
    paragraphs: list[tuple[int, str]] = []
    cur_lines: list[str] = []
    start_line = 1
    in_code = False
    fence_char = ""

    def _flush() -> None:
        nonlocal cur_lines
        if cur_lines:
            paragraphs.append((start_line, "\n".join(cur_lines)))
            cur_lines = []

    for lineno, line in enumerate(text.splitlines(), 1):
        stripped = line.strip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            ch = stripped[0]
            if not in_code:
                _flush()
                in_code = True
                fence_char = ch
            elif ch == fence_char:
                in_code = False
                fence_char = ""
            continue
        if in_code:
            continue
        if not stripped or stripped.startswith("#") or stripped in {"---", "***", "___"}:
            _flush()
            continue
        if not cur_lines:
            start_line = lineno
        cur_lines.append(line)

    _flush()
    return paragraphs


def probe_p04_prose_honesty(
    root: Path,
    loaded_clips: list[tuple[Path, dict[str, Any]]],
    chapter_dirs: tuple[str, ...] = ("chapters", "chapters_en"),
) -> list[Finding]:
    findings: list[Finding] = []
    synthetic_names: set[str] = set()

    for _mpath, clip in loaded_clips:
        tier = str(clip.get("provenance_tier") or clip.get("source_type") or "").lower()
        src_url = str(clip.get("upstream_url") or clip.get("source_url") or "").lower()
        rel_p = str(clip.get("path", "") or "")
        if not rel_p:
            continue
        if tier in SYNTHETIC_OR_PROBE_TIERS or "macos-say" in src_url or "tts" in tier:
            synthetic_names.add(Path(rel_p).name.lower())
            synthetic_names.add(rel_p.lower())

    if not synthetic_names:
        return findings

    for cdir in chapter_dirs:
        base = root / cdir
        if not base.is_dir():
            continue
        for md in sorted(base.glob("*.md")):
            rel_md = _rel_str(md, root)
            text = md.read_text(encoding="utf-8", errors="replace")
            for start_lineno, para_text in _iter_markdown_paragraphs(text):
                refs = AUDIO_REF_RE.findall(para_text)
                if not refs:
                    continue
                matched_synth = [
                    r for r in refs if r.lower() in synthetic_names or Path(r).name.lower() in synthetic_names
                ]
                if not matched_synth:
                    continue
                prose_without_refs = AUDIO_REF_RE.sub(" ", para_text)
                if AUTHENTIC_HUMAN_CLAIM_RE.search(prose_without_refs) and not HONEST_SYNTH_QUALIFIER_RE.search(
                    prose_without_refs
                ):
                    findings.append(
                        Finding(
                            probe="P-04",
                            rule="prose_mislabeled_synthetic_as_human",
                            severity="P0",
                            target=rel_md,
                            line=start_lineno,
                            message=(
                                f"Paragraph references synthetic/probe clip(s) {matched_synth} while claiming "
                                f"authentic human recording without explicit synthetic/probe qualifier."
                            ),
                        )
                    )

    return findings


# ---------------------------------------------------------------------------
# Orchestration & CLI
# ---------------------------------------------------------------------------

def _rel_str(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path)


def run_audit(
    root: Path,
    manifest_rel_paths: tuple[str, ...] = DEFAULT_MANIFESTS,
    chapter_dirs: tuple[str, ...] = ("chapters", "chapters_en"),
) -> dict[str, Any]:
    p01, loaded_clips = probe_p01_manifests(root, manifest_rel_paths)
    p02 = probe_p02_source_ast(root)
    p03 = probe_p03_audio_physics(root, loaded_clips)
    p04 = probe_p04_prose_honesty(root, loaded_clips, chapter_dirs=chapter_dirs)

    all_findings = [*p01, *p02, *p03, *p04]
    p0_count = sum(1 for f in all_findings if f.severity == "P0")
    p1_count = sum(1 for f in all_findings if f.severity == "P1")
    info_count = sum(1 for f in all_findings if f.severity == "INFO")

    probe_counts = {
        "P-01": len(p01),
        "P-02": len(p02),
        "P-03": len(p03),
        "P-04": len(p04),
    }

    return {
        "guard": "N-07",
        "name": "audit_audio_provenance",
        "cutoff_date": CUTOFF_DATE,
        "root": str(root.resolve()),
        "clips_scanned": len(loaded_clips),
        "summary": {
            "total_findings": len(all_findings),
            "p0_fabrication_red_cards": p0_count,
            "p1_warnings": p1_count,
            "info": info_count,
            "passed_strict": p0_count == 0,
        },
        "probe_counts": probe_counts,
        "findings": [asdict(f) for f in all_findings],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Guard N-07: Repository-wide audio provenance & anti-fabrication gate."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=REPO_ROOT_DEFAULT,
        help="Repository root directory (default: repo root).",
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--audit-only",
        action="store_true",
        help="Report all findings and exit 0 (diagnostic health check before Round 1 replacement).",
    )
    mode_group.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero immediately if any P0 fabrication red card is detected.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit structured JSON report to stdout.",
    )
    parser.add_argument(
        "--manifests",
        nargs="*",
        default=None,
        help="Optional override list of manifest JSON paths.",
    )
    args = parser.parse_args(argv)

    manifests = tuple(args.manifests) if args.manifests else DEFAULT_MANIFESTS
    report = run_audit(args.root, manifest_rel_paths=manifests)
    p0 = report["summary"]["p0_fabrication_red_cards"]
    p1 = report["summary"]["p1_warnings"]
    mode = "audit-only" if args.audit_only else "strict"
    report["mode"] = mode

    if args.as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        status = "PASS" if p0 == 0 else ("AUDIT-REPORT" if args.audit_only else "FAIL")
        print(
            f"[N-07 {status}] mode={mode} clips={report['clips_scanned']} "
            f"P0={p0} P1={p1} probes={report['probe_counts']}"
        )
        for item in report["findings"][:40]:
            loc = f":{item['line']}" if item["line"] is not None else ""
            print(f"  [{item['severity']}][{item['probe']}][{item['rule']}] {item['target']}{loc} — {item['message']}")
        if len(report["findings"]) > 40:
            print(f"  ... ({len(report['findings']) - 40} more findings; run with --json for full list)")

    if args.audit_only:
        return 0
    return 0 if p0 == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
