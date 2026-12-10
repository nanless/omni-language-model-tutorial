"""Intra-sentential code-switching BPE fertility, CMI, LAL & MER kernel (Chapter 5 §5.2.5)."""
from __future__ import annotations

import re
from typing import Any

from codes.chapters.ch05.core.ctc_rnnt_beam import sequence_edit_distance
from codes.chapters.ch19.core.tonal_codeswitch import code_switching_fertility_and_lid_drift

_MER_TOKEN_RE = re.compile(r"[\u4e00-\u9fff]|[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)*")


def tokenize_mer_units(text: str) -> list[str]:
    """Tokenize Mandarin per CJK character and English per Latin word (Eq. 5-17)."""
    return [m.group(0).lower() for m in _MER_TOKEN_RE.finditer(text)]


def compare_mer_vs_whitespace_wer(ref: str, hyp: str) -> dict[str, Any]:
    """Compare character+word MER against naive whitespace WER on ZH-EN code-switching."""
    ref_mer = tokenize_mer_units(ref)
    hyp_mer = tokenize_mer_units(hyp)
    mer_edits_dict = sequence_edit_distance(ref_mer, hyp_mer)
    mer_dist = mer_edits_dict["n_sub"] + mer_edits_dict["n_del"] + mer_edits_dict["n_ins"]
    mer_pct = 100.0 * mer_dist / max(len(ref_mer), 1)

    ref_ws = ref.strip().lower().split()
    hyp_ws = hyp.strip().lower().split()
    ws_dict = sequence_edit_distance(ref_ws, hyp_ws)
    ws_dist = ws_dict["n_sub"] + ws_dict["n_del"] + ws_dict["n_ins"]
    ws_wer_pct = 100.0 * ws_dist / max(len(ref_ws), 1)
    return {
        "ref_mer_units": len(ref_mer),
        "hyp_mer_units": len(hyp_mer),
        "mer_edits": int(mer_dist),
        "mer_pct": round(mer_pct, 4),
        "ref_ws_chunks": len(ref_ws),
        "hyp_ws_chunks": len(hyp_ws),
        "ws_edits": int(ws_dist),
        "whitespace_wer_pct": round(ws_wer_pct, 4),
    }


__all__ = [
    "code_switching_fertility_and_lid_drift",
    "compare_mer_vs_whitespace_wer",
    "tokenize_mer_units",
]
