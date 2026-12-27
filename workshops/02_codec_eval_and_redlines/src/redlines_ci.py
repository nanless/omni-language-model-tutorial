"""Workshop 2: Four Red Lines + Gate 5 Compliance CI auditor driven by measured JSON.

Never relies on hardcoded synthetic dicts inside the auditor itself: callers
persist measured MER/acoustic/latency/license metrics to JSON and invoke
``audit_metrics_file(path)`` (or ``four_red_lines_audit(record)``).
"""
from __future__ import annotations

from decimal import Decimal, InvalidOperation
import json
import math
from pathlib import Path
from typing import Any


def retention_gate(m: dict[str, Any]) -> bool | None:
    """Verify bilingual MER gain >= 1 pp, final MER <= 8%, and text drop <= 1.5 pp."""
    rec = m.get("retention")
    if not isinstance(rec, dict):
        return None
    for key in ("candidate", "suite"):
        if not isinstance(m.get(key), str) or not m[key].strip() or m[key] != rec.get(key):
            return None
    try:
        if any(
            type(rec.get(k)) not in (int, float)
            for k in ("base_mer", "sft_mer", "base_txt", "sft_txt")
        ):
            return None
        bm, sm, bt, st = [
            Decimal(str(rec[k])) for k in ("base_mer", "sft_mer", "base_txt", "sft_txt")
        ]
        pct = Decimal(str(m["mer_pct"]))
        if not all(v.is_finite() for v in (bm, sm, bt, st, pct)):
            return None
        if min(bm, sm) < 0 or not (0 <= bt <= 1 and 0 <= st <= 1):
            return None
        canonical_pct = Decimal("100") * sm
        if abs(pct - canonical_pct) > Decimal("1e-9"):
            return None
        return (
            Decimal("100") * (bm - sm) >= Decimal("1")
            and Decimal("100") * (bt - st) <= Decimal("1.5")
            and canonical_pct <= Decimal("8")
        )
    except (KeyError, InvalidOperation):
        return None


def four_red_lines_audit(m: dict[str, Any]) -> dict[str, Any]:
    """Fail-closed CI gate covering Red Lines 1-4 and Gate 5 compliance."""
    limits: dict[str, tuple[float, float]] = {
        "cmos_ci_low": (-3.0, 3.0),
        "mer_pct": (0.0, math.inf),
        "tone_f0_cents": (0.0, math.inf),
        "sim_o": (-1.0, 1.0),
        "judge_flip": (0.0, 1.0),
        "compute_ms": (0.0, math.inf),
        "hop_ms": (0.0, math.inf),
        "ttfa_p95_ms": (0.0, math.inf),
        "fp16_ser": (0.0, 1.0),
        "quant_ser": (0.0, 1.0),
        "fricative_keep": (0.0, 1.0),
        "fp16_si_sdr_db": (-math.inf, math.inf),
        "quant_si_sdr_db": (-math.inf, math.inf),
    }
    invalid = [
        k
        for k, (lo, hi) in limits.items()
        if type(m.get(k)) not in (int, float)
        or not math.isfinite(m[k])
        or not (lo <= m[k] <= hi)
        or (k == "hop_ms" and m[k] == 0)
    ]
    invalid.extend(
        k
        for k in ("same_panel_blind", "watermark_survived", "pinned_normalizer")
        if type(m.get(k)) is not bool
    )
    if not isinstance(m.get("sbom_violations"), list):
        invalid.append("sbom_violations")
    if not isinstance(m.get("vocoder_tail_dtype"), str):
        invalid.append("vocoder_tail_dtype")
    if invalid:
        return {
            "approved": False,
            "workshop_plus_appendix_ser": False,
            "invalid_fields": invalid,
            "retention": None,
            "gates": {},
        }

    rtf_hop = float(m["compute_ms"]) / float(m["hop_ms"])
    fp, quant = Decimal(str(m["fp16_ser"])), Decimal(str(m["quant_ser"]))
    ser_drop_pp = (fp - quant) * Decimal("100")
    workshop_ser = ser_drop_pp <= Decimal("2.0")
    appendix_ser = ser_drop_pp <= Decimal("1.5")
    retention = retention_gate(m)
    si_sdr_drop_db = Decimal(str(m["fp16_si_sdr_db"])) - Decimal(str(m["quant_si_sdr_db"]))

    gates = {
        "rl1_blind_cmos": (
            m["same_panel_blind"] is True and float(m["cmos_ci_low"]) >= -0.05
        ),
        "rl2_proxy_mer_sim_o": (
            m["pinned_normalizer"] is True
            and retention is True
            and float(m["tone_f0_cents"]) < 50.0
            and float(m["sim_o"]) >= 0.75
            and float(m["judge_flip"]) <= 0.15
        ),
        "rl3_streaming_rtf": (
            rtf_hop < 0.70 and float(m["ttfa_p95_ms"]) <= 400.0
        ),
        "rl4_artifact_probes": (
            workshop_ser
            and si_sdr_drop_db <= Decimal("1.5")
            and float(m["fricative_keep"]) >= 0.90
            and str(m["vocoder_tail_dtype"]).upper() in {"FP16", "FP32"}
        ),
        "gate5_compliance": (
            m["sbom_violations"] == [] and m["watermark_survived"] is True
        ),
    }
    return {
        "candidate": m.get("candidate"),
        "suite": m.get("suite"),
        "rtf_hop": round(rtf_hop, 4),
        "ser_drop_pp": round(float(ser_drop_pp), 2),
        "ser_limits": {"workshop": workshop_ser, "appendix_b": appendix_ser},
        "retention": retention,
        "workshop_plus_appendix_ser": all(gates.values()) and appendix_ser,
        "si_sdr_drop_db": round(float(si_sdr_drop_db), 2),
        "gates": gates,
        "approved": all(gates.values()),
    }


def audit_metrics_file(metrics_json_path: str | Path) -> dict[str, Any]:
    """Load a measured metrics JSON file from disk and execute the Four Red Lines CI."""
    path = Path(metrics_json_path)
    if not path.is_file():
        raise FileNotFoundError(f"Measured metrics JSON not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and "candidates" in payload and isinstance(payload["candidates"], list):
        return {
            "source_file": str(path),
            "results": [four_red_lines_audit(c) for c in payload["candidates"]],
        }
    if not isinstance(payload, dict):
        raise ValueError("Expected JSON object or {'candidates': [...]} in metrics file")
    return {
        "source_file": str(path),
        "result": four_red_lines_audit(payload),
    }
