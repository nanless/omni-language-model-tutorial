"""Chapter 14 four-layer open-source license gate & hard-constraint Pareto frontier selector.

Textbook anchors:
    - Chapter 14 §14.5.1–§14.5.2: Four-layer (Code x Weights x Data x Embedded Deps) strictest-layer
      veto propagation & 2026-12 open-model compliance catalog — Eq. (14-9)
    - Chapter 14 §14.6.1–§14.6.2: Two-stage hard-constraint gating -> exact Pareto non-dominated
      sorting across four production engineering scenarios (S1–S4) — Eq. (14-10)

Epistemic classification:
    - [Exact Algorithm] Strictest-layer compliance propagation (fail-closed on unknown tags) and
      exact multi-objective Pareto dominance sorting.
"""
from __future__ import annotations

import math
import re
from typing import Any, Sequence

__all__ = [
    "DEFAULT_LICENSE_CATALOG",
    "build_selection_scenarios",
    "evaluate_four_layer_license",
    "pareto_frontier_select",
]


# ---------------------------------------------------------------------------
# 1. Four-Layer Open-Source License Compatibility Gate Evaluator (§14.5)
# ---------------------------------------------------------------------------

DEFAULT_LICENSE_CATALOG: dict[str, dict[str, Any]] = {
    "Qwen2.5-Omni-7B": {
        "code": "Apache-2.0",
        "weight": "Apache-2.0",
        "data": "Clean-Commercial",
        "dep": "None",
    },
    "Qwen2.5-Omni-3B": {
        "code": "Apache-2.0",
        "weight": "Qwen-Research-NC",
        "data": "Clean-Commercial",
        "dep": "None",
    },
    "Qwen3-Omni-30B-A3B": {
        "code": "Apache-2.0",
        "weight": "Apache-2.0",
        "data": "Clean-Commercial",
        "dep": "None",
    },
    "Voxtral-Mini-Realtime": {
        "code": "Apache-2.0",
        "weight": "Apache-2.0",
        "data": "Clean-Commercial",
        "dep": "None",
    },
    "Voxtral-4B-TTS": {
        "code": "Apache-2.0",
        "weight": "CC-BY-NC-4.0",
        "data": "Clean-Commercial",
        "dep": "None",
    },
    "F5-TTS": {
        "code": "MIT",
        "weight": "CC-BY-NC-4.0",
        "data": "Emilia-CC-BY-NC-4.0",
        "dep": "None",
    },
    "Qwen3-TTS-12Hz": {
        "code": "Apache-2.0",
        "weight": "Apache-2.0",
        "data": "Clean-Commercial",
        "dep": "None",
    },
    "Kokoro-82M": {
        "code": "Apache-2.0",
        "weight": "Apache-2.0",
        "data": "Permissive-Synthetic",
        "dep": "None",
    },
    "livekit-turn-detector": {
        "code": "Apache-2.0",
        "weight": "LiveKit-Agents-Only",
        "data": "Clean-Commercial",
        "dep": "LiveKit-Framework-Lock",
    },
    "pipecat-smart-turn-v3": {
        "code": "BSD-2-Clause",
        "weight": "BSD-2-Clause",
        "data": "Clean-Commercial",
        "dep": "None",
    },
    "TEN-VAD": {
        "code": "Apache-2.0+NoCompete-NoEdge",
        "weight": "Apache-2.0+NoCompete-NoEdge",
        "data": "Clean-Commercial",
        "dep": "Agora-Restriction",
    },
    "silero-vad": {
        "code": "MIT",
        "weight": "MIT",
        "data": "Clean-Commercial",
        "dep": "None",
    },
    "LivePortrait": {
        "code": "MIT",
        "weight": "MIT",
        "data": "Clean-Commercial",
        "dep": "InsightFace-NC",
    },
    "AudioSeal": {
        "code": "MIT",
        "weight": "MIT",
        "data": "Clean-Commercial",
        "dep": "None",
    },
    "NeMo-Parakeet-TDT-0.6B-v2": {
        "code": "Apache-2.0",
        "weight": "CC-BY-4.0",
        "data": "Clean-Commercial",
        "dep": "None",
    },
    # Legacy offline Sortformer v1 checkpoint (CC-BY-NC-4.0, L04); commercial deployments
    # should use NeMo-Streaming-Sortformer-v2 (CC-BY-4.0) or v2.1 (NVIDIA Open Model License).
    "NeMo-Sortformer-v1-Legacy": {
        "code": "Apache-2.0",
        "weight": "CC-BY-NC-4.0",
        "data": "Clean-Commercial",
        "dep": "None",
    },
    # Backward-compatible alias for legacy offline Sortformer v1 (used by E14-10).
    "NeMo-Sortformer": {
        "code": "Apache-2.0",
        "weight": "CC-BY-NC-4.0",
        "data": "Clean-Commercial",
        "dep": "None",
    },
    "NeMo-Streaming-Sortformer-v2": {
        "code": "Apache-2.0",
        "weight": "CC-BY-4.0",
        "data": "Clean-Commercial",
        "dep": "None",
    },
    "NeMo-Streaming-Sortformer-v2.1": {
        "code": "Apache-2.0",
        "weight": "NVIDIA-Open-Model-License",
        "data": "Clean-Commercial",
        "dep": "None",
    },
    "Plachtaa/seed-vc": {
        "code": "GPL-3.0",
        "weight": "GPL-3.0",
        "data": "Clean-Commercial",
        "dep": "None",
    },
    "Baichuan-Omni-1.5": {
        "code": "Apache-2.0",
        "weight": "Baichuan-Community-1M-DAU",
        "data": "Clean-Commercial",
        "dep": "Written-Commercial-Approval",
    },
    "LTX-2": {
        "code": "Apache-2.0",
        "weight": "Community-Cap-10M-ARR",
        "data": "Clean-Commercial",
        "dep": "None",
    },
    "Gemma-3n": {
        "code": "Apache-2.0",
        "weight": "Gemma-Terms-AUP",
        "data": "Clean-Commercial",
        "dep": "None",
    },
    "Gemma-4": {
        "code": "Apache-2.0",
        "weight": "Apache-2.0",
        "data": "Clean-Commercial",
        "dep": "None",
    },
}

# Why: token-boundary lookarounds ensure 'NC' matches CC-BY-NC-4.0 without falsely blocking OSI 'NCSA'.
_NON_COMMERCIAL_RE = re.compile(
    r"(?<![A-Za-z0-9])(NC|NonCommercial|Non-Commercial|Research-Only|Academic-Only)(?![A-Za-z0-9])"
)
_STRONG_COPYLEFT_RE = re.compile(
    r"(?:GPL-3\.0|GPL-2\.0|AGPL-3\.0)(?:-only|-or-later)?"
)
_VERIFIED_PERMISSIVE_TAGS = frozenset(
    {
        "MIT",
        "Apache-2.0",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "ISC",
        "NCSA",
        "CC0-1.0",
        "MPL-2.0",
        "Unlicense",
        "Clean-Commercial",
        "Permissive-Synthetic",
    }
)


def _audit_single_layer(
    layer_name: str,
    tag: str,
    policy: dict[str, Any],
) -> tuple[str, str]:
    """Return (verdict, reason) in {'PASS', 'WARN', 'BLOCK'} for one license layer.

    Why: fails CLOSED under commercial policy on unknown or unverified tags so uncatalogued
    models cannot slip past compliance review silently.
    """
    commercial = bool(policy.get("commercial", True))
    on_device = bool(policy.get("on_device_edge", False))
    framework = str(policy.get("framework", "custom")).lower()
    arr_usd = float(policy.get("revenue_arr_usd", 0.0))
    allow_aup = bool(policy.get("allow_custom_aup", True))

    if commercial and _NON_COMMERCIAL_RE.search(tag):
        return "BLOCK", f"{layer_name}={tag} prohibits commercial deployment"

    if _STRONG_COPYLEFT_RE.fullmatch(tag):
        if commercial and not bool(policy.get("allow_strong_copyleft", False)):
            return "BLOCK", f"{layer_name}={tag} triggers strong-copyleft share-alike obligations"
        return "WARN", f"{layer_name}={tag} requires strong-copyleft source disclosure compliance"

    if tag in {"Baichuan-Community-1M-DAU", "Written-Commercial-Approval"}:
        dau = float(policy.get("dau", 0.0))
        if commercial and (dau >= 1_000_000.0 or not bool(policy.get("baichuan_written_license", False))):
            return "BLOCK", f"{layer_name}={tag} requires <1M DAU and formal written commercial approval"
        return "WARN", f"{layer_name}={tag} requires Baichuan Community DAU (<1M) & written-license tracking"

    if tag == "NVIDIA-Open-Model-License":
        if not allow_aup:
            return "BLOCK", f"{layer_name}={tag} rejected by strict OSI-only policy"
        return "WARN", f"{layer_name}={tag} commercial OK under NVIDIA Open Model License terms"

    if tag in {"LiveKit-Agents-Only", "LiveKit-Framework-Lock"}:
        if framework != "livekit":
            return "BLOCK", f"{layer_name}={tag} restricted exclusively to LiveKit Agents"
        return "WARN", f"{layer_name}={tag} locked to LiveKit Agents runtime"

    if tag in {"NoCompete-NoEdge", "Apache-2.0+NoCompete-NoEdge", "Agora-Restriction"}:
        if on_device:
            return "BLOCK", f"{layer_name}={tag} prohibits end-user device deployment"
        if commercial:
            return "BLOCK", f"{layer_name}={tag} carries non-OSI anti-compete restrictions"

    if tag == "Community-Cap-10M-ARR":
        if commercial and arr_usd >= 10_000_000.0:
            return "BLOCK", f"{layer_name}={tag} exceeded ($10M ARR cap)"
        if commercial:
            return "WARN", f"{layer_name}={tag} requires revenue tracking (<$10M ARR)"

    if tag == "Gemma-Terms-AUP":
        if not allow_aup:
            return "BLOCK", f"{layer_name}={tag} rejected by strict OSI-only policy"
        return "WARN", f"{layer_name}={tag} requires custom AUP compliance"

    if tag == "CC-BY-4.0":
        return "WARN", f"{layer_name}={tag} requires commercial attribution notice"

    if tag in _VERIFIED_PERMISSIVE_TAGS or (layer_name == "dep" and tag == "None"):
        return "PASS", "Permissive / cleared"

    if commercial:
        return "BLOCK", f"{layer_name}={tag} is unknown or unverified for commercial deployment"
    return "WARN", f"{layer_name}={tag} is unknown or unverified (manual legal review required)"


def evaluate_four_layer_license(
    components: Sequence[dict[str, Any]],
    policy: dict[str, Any],
) -> dict[str, Any]:
    """[Exact Algorithm] Evaluate multi-component stack across Code x Weights x Data x Deps.

    Anchors: Chapter 14 §14.5.1, Eq. (14-9) strictest-layer veto propagation.
    Each component dict may pass explicit {'name', 'code', 'weight', 'data', 'dep'}
    or inherit omitted fields by 'name' from DEFAULT_LICENSE_CATALOG. A null
    override means unknown. Only dep="None" explicitly declares no dependency.
    Supply actual booleans for policy switches.
    """
    for flag in ("commercial", "on_device_edge", "allow_custom_aup",
                 "allow_strong_copyleft", "baichuan_written_license"):
        if flag in policy and not isinstance(policy[flag], bool):
            raise ValueError(f"{flag} must be a boolean")
    for key in ("revenue_arr_usd", "dau"):
        value = policy.get(key, 0)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{key} must be a finite nonnegative number")
    severity_rank = {"PASS": 0, "WARN": 1, "BLOCK": 2}
    inv_rank = {0: "PASS", 1: "WARN", 2: "BLOCK"}

    component_reports: list[dict[str, Any]] = []
    blockers: list[str] = []
    warnings: list[str] = []
    overall_rank = 0

    for item in components:
        name = str(item["name"])
        base = DEFAULT_LICENSE_CATALOG.get(name, {})
        layer_verdicts: dict[str, dict[str, str]] = {}
        comp_rank = 0
        for lname in ("code", "weight", "data", "dep"):
            raw = item.get(lname, base.get(lname))
            ltag = raw.strip() if isinstance(raw, str) and raw.strip() else "Unknown"
            verdict, reason = _audit_single_layer(lname, ltag, policy)
            layer_verdicts[lname] = {"license": ltag, "verdict": verdict, "reason": reason}
            r = severity_rank[verdict]
            comp_rank = max(comp_rank, r)
            if verdict == "BLOCK":
                blockers.append(f"{name}: {reason}")
            elif verdict == "WARN":
                warnings.append(f"{name}: {reason}")
        overall_rank = max(overall_rank, comp_rank)
        component_reports.append(
            {
                "name": name,
                "verdict": inv_rank[comp_rank],
                "layers": layer_verdicts,
            }
        )

    if not component_reports:
        blockers.append("No components supplied for review")
        overall_rank = severity_rank["BLOCK"]
    return {
        "overall_verdict": inv_rank[overall_rank],
        "shippable": overall_rank < 2,
        "n_components": len(component_reports),
        "n_blockers": len(blockers),
        "n_warnings": len(warnings),
        "blockers": blockers,
        "warnings": warnings,
        "components": component_reports,
    }


# ---------------------------------------------------------------------------
# 2. Hard-Constraint Pareto Frontier Selector & 4 Engineering Scenarios (§14.6)
# ---------------------------------------------------------------------------


def pareto_frontier_select(
    candidates: Sequence[dict[str, Any]],
    constraints: dict[str, Any],
    objectives: Sequence[tuple[str, str]],
) -> dict[str, Any]:
    """[Exact Algorithm] Two-stage selector: hard-constraint gating -> Pareto non-dominated sort.

    Anchors: Chapter 14 §14.6.1, Eq. (14-10).
    Args:
        candidates: list of candidate system dicts.
        constraints: dict with optional keys:
            - max_<field>: upper bound (candidate[field] <= bound)
            - min_<field>: lower bound (candidate[field] >= bound)
            - require_<field>: exact boolean match. Missing or null values are
              pending. Other non-boolean candidate values are rejected.
        objectives: list of (field_name, direction) where direction is 'min' or 'max'.
    """
    for key, required in constraints.items():
        if key.startswith("require_") and not isinstance(required, bool):
            raise ValueError(f"{key} must be a boolean")
    feasible: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    pending = {}
    pending_constraints = {}

    for cand in candidates:
        reasons: list[str] = []
        unknown = []
        for ckey, cval in constraints.items():
            if ckey.startswith(("min_", "max_")):
                value = cand.get(ckey[4:])
                if value is None:
                    unknown.append(ckey[4:])
                    continue
                if not math.isfinite(float(value)):
                    reasons.append(f"Non-finite constraint: {ckey}")
                    continue
            if ckey.startswith("max_"):
                field = ckey[4:]
                if float(cand[field]) > float(cval):
                    reasons.append(f"{field}={cand[field]} > max {cval}")
            elif ckey.startswith("min_"):
                field = ckey[4:]
                if float(cand[field]) < float(cval):
                    reasons.append(f"{field}={cand[field]} < min {cval}")
            elif ckey.startswith("require_"):
                field = ckey[8:]
                value = cand.get(field)
                if value is None:
                    unknown.append(field)
                elif not isinstance(value, bool):
                    reasons.append(f"{field} must be a boolean")
                elif value != cval:
                    reasons.append(f"{field}={value} != required {cval}")
            else:
                raise ValueError(f"Unknown constraint key: {ckey}")
        if reasons:
            rejected.append({"name": cand["name"], "reasons": reasons})
        elif unknown:
            # Missing constraint data neither establishes feasibility nor proves a violation.
            pending_constraints[cand["name"]] = list(dict.fromkeys(unknown))
            missing = [field for field, _ in objectives if cand.get(field) is None]
            pending[cand["name"]] = list(dict.fromkeys(unknown + missing))
        else:
            feasible.append(cand)

    # A missing objective leaves feasibility intact but cannot establish dominance.
    complete = []
    for candidate in feasible:
        missing = [field for field, _ in objectives if candidate.get(field) is None]
        if missing:
            pending[candidate["name"]] = missing
        else:
            if not all(math.isfinite(float(candidate[field])) for field, _ in objectives):
                raise ValueError("Non-finite objective")
            complete.append(candidate)

    # Exact Pareto non-dominated sorting over measured cases (Eq. 14-10)
    pareto_optimal: list[dict[str, Any]] = []
    dominated_by: dict[str, list[str]] = {}

    def _dominates(a: dict[str, Any], b: dict[str, Any]) -> bool:
        strictly_better = False
        for field, direction in objectives:
            va = float(a[field])
            vb = float(b[field])
            if direction == "min":
                if va > vb:
                    return False
                if va < vb:
                    strictly_better = True
            elif direction == "max":
                if va < vb:
                    return False
                if va > vb:
                    strictly_better = True
            else:
                raise ValueError(f"Objective direction must be 'min' or 'max', got {direction}")
        return strictly_better

    for cand in complete:
        doms = [other["name"] for other in complete if other["name"] != cand["name"] and _dominates(other, cand)]
        if doms:
            dominated_by[cand["name"]] = doms
        else:
            pareto_optimal.append(cand)

    return {
        "n_total": len(candidates),
        "n_feasible": len(feasible),
        "n_rejected": len(rejected),
        "n_pending_constraints": len(pending_constraints),
        "pending_constraints": pending_constraints,
        "pending_measurements": pending,
        "n_pareto": len(pareto_optimal),
        "feasible_names": [c["name"] for c in feasible],
        "pareto_names": [c["name"] for c in pareto_optimal],
        "pareto_optimal": pareto_optimal,
        "rejected": rejected,
        "dominated_by": dominated_by,
    }


def build_selection_scenarios() -> dict[str, dict[str, Any]]:
    """Four classroom inputs for Pareto selection (§14.6.2), not a product ranking."""
    return {
        # Preserve the historical key. The exercise explicitly allows 400 ms.
        "S1_sub300ms_support_agent": {
            "description": "Customer Support Voice Agent (commercial, TTFA <= 400 ms)",
            "constraints": {
                "require_commercial_ok": True,
                "max_ttfa_ms": 400.0,
                "max_cost_per_min": 0.08,
                "min_task_score": 70.0,
            },
            "objectives": [("ttfa_ms", "min"), ("cost_per_min", "min"), ("task_score", "max")],
            "candidates": [
                {"name": "gemini-4-live", "commercial_ok": True, "ttfa_ms": 390.0, "cost_per_min": 0.029, "task_score": 79.6},
                {"name": "gpt-live-1.1", "commercial_ok": True, "ttfa_ms": 320.0, "cost_per_min": 0.058, "task_score": 81.7},
                {"name": "gpt-realtime-2.1-uncached", "commercial_ok": True, "ttfa_ms": 340.0, "cost_per_min": 0.152, "task_score": 76.0},
                {"name": "SelfHost-vLLM-Omni-FP8", "commercial_ok": True, "ttfa_ms": 234.0, "cost_per_min": 0.006, "task_score": 74.0},
                {"name": "Cascaded-PSTN-Standard", "commercial_ok": True, "ttfa_ms": 580.0, "cost_per_min": 0.040, "task_score": 78.0},
                {"name": "Freeze-Omni-Local", "commercial_ok": False, "ttfa_ms": 280.0, "cost_per_min": 0.010, "task_score": 68.0},
            ],
        },
        "S2_offline_mobile_edge": {
            "description": "Offline Mobile Edge Assistant (<= 3.0 GiB RAM, zero cloud)",
            "constraints": {
                "require_commercial_ok": True,
                "require_offline": True,
                "max_ram_gib": 3.0,
                "max_chunk_ms": 100.0,
            },
            "objectives": [("ram_gib", "min"), ("chunk_ms", "min"), ("quality_score", "max")],
            "candidates": [
                {"name": "Gemma-3n-E2B-LiteRT", "commercial_ok": True, "offline": True, "ram_gib": 2.0, "chunk_ms": 49.0, "quality_score": 82.0},
                {"name": "Gemma-4-Edge-INT4", "commercial_ok": True, "offline": True, "ram_gib": 2.6, "chunk_ms": 55.0, "quality_score": 86.0},
                {"name": "Sherpa-Parakeet+Kokoro82M", "commercial_ok": True, "offline": True, "ram_gib": 0.9, "chunk_ms": 28.0, "quality_score": 78.0},
                {"name": "MiniCPM-o-4.5-Q4", "commercial_ok": True, "offline": True, "ram_gib": 6.5, "chunk_ms": 85.0, "quality_score": 89.0},
                {"name": "Qwen2.5-Omni-3B-Mobile", "commercial_ok": False, "offline": True, "ram_gib": 2.4, "chunk_ms": 60.0, "quality_score": 80.0},
                {"name": "Cloud-Gemini-Live", "commercial_ok": True, "offline": False, "ram_gib": 0.1, "chunk_ms": 390.0, "quality_score": 92.0},
            ],
        },
        "S3_studio_multilingual_tts": {
            "description": "Studio Zero-Shot Multilingual Commercial TTS (Seed-TTS-Eval verified)",
            "constraints": {
                "require_commercial_ok": True,
                "max_en_wer": 2.20,
                "max_zh_cer": 1.30,
            },
            "objectives": [("en_wer", "min"), ("zh_cer", "min"), ("ttfa_ms", "min")],
            "candidates": [
                {"name": "Qwen3-TTS-12Hz-1.7B", "commercial_ok": True, "en_wer": 1.24, "zh_cer": 0.77, "ttfa_ms": 101.0},
                {"name": "CosyVoice-3-RL", "commercial_ok": True, "en_wer": 1.45, "zh_cer": 0.71, "ttfa_ms": 150.0},
                {"name": "VoxCPM2-48kHz", "commercial_ok": True, "en_wer": 1.84, "zh_cer": 0.97, "ttfa_ms": 180.0},
                {"name": "F5-TTS-Emilia", "commercial_ok": False, "en_wer": 1.83, "zh_cer": 1.56, "ttfa_ms": 320.0},
                {"name": "Voxtral-4B-TTS", "commercial_ok": False, "en_wer": 1.60, "zh_cer": 1.10, "ttfa_ms": 140.0},
                {"name": "CosyVoice-2", "commercial_ok": True, "en_wer": 2.57, "zh_cer": 1.45, "ttfa_ms": 150.0},
            ],
        },
        "S4_private_enterprise_meeting_asr": {
            "description": "Privacy-Sensitive Enterprise Meeting ASR + Diarization (On-Premise, Commercial OK)",
            "constraints": {
                "require_commercial_ok": True,
                "require_on_prem": True,
                "max_open_asr_wer": 7.50,
            },
            "objectives": [("open_asr_wer", "min"), ("rtfx", "max")],
            "candidates": [
                # The June card's seven-set WER cannot satisfy the eight-set limit or objective.
                {"name": "Qwen3-ASR-1.7B+Pyannote-MIT", "commercial_ok": True, "on_prem": True,
                 "open_asr_wer": None, "rtfx": None, "hf_2026_06_26_avg7_wer_pct": 5.59,
                 "source": "https://huggingface.co/Qwen/Qwen3-ASR-1.7B-hf"},
                {"name": "Canary-Qwen-2.5B+Pyannote-MIT", "commercial_ok": True, "on_prem": True, "open_asr_wer": 5.63, "rtfx": 418.28},
                {"name": "Parakeet-TDT-0.6B-v2+Pyannote-MIT", "commercial_ok": True, "on_prem": True, "open_asr_wer": 6.05, "rtfx": 3386.02},
                {"name": "Whisper-large-v3+Pyannote-MIT", "commercial_ok": True, "on_prem": True, "open_asr_wer": 7.44, "rtfx": 145.51},
                # Legacy offline Sortformer v1 (CC-BY-NC-4.0, L04); Streaming Sortformer v2/v2.1 are commercial OK
                {"name": "Parakeet-v2+Sortformer-NC", "commercial_ok": False, "on_prem": True, "open_asr_wer": 6.05, "rtfx": 2800.0},
                {"name": "GPT-4o-Transcribe-Cloud", "commercial_ok": True, "on_prem": False, "open_asr_wer": 5.80, "rtfx": 500.0},
            ],
        },
    }
