"""Open ASR Leaderboard plot series (Legacy 8-Set Table 3 & Revised 2026 9-Set)."""
from __future__ import annotations

from codes.chapters.ch00.io_contracts import strict_json_loads
from scripts.benchmark_evidence import SNAPSHOT, legacy_asr_points, observations

INPUTS = (
    "reports/snapshots/2026-12.json",
    "reports/benchmark_sources.json",
    "scripts/asr_plot_data.py",
    "scripts/benchmark_evidence.py",
    "scripts/book_manifest.json",
)

# Labels use the checkpoint, not a vendor or an architecture alone.
# Verified arXiv:2510.06961v1 Table 3 anchors include:
#   IBM Granite-Speech-3.3-8B -> 5.74% WER / 145.42x RTFx
#   Microsoft Phi-4-Multimodal -> 6.02% WER / 151.1x RTFx
_STYLES = {
    "NVIDIA Canary-Qwen-2.5B": ("Canary-Qwen-2.5B", "blue", "o", (-17, 19)),
    "IBM Granite-Speech-3.3-8B": ("Granite-Speech-3.3-8B", "plum", "P", (-79, 16)),
    "Microsoft Phi-4-Multimodal": ("Phi 4 Multimodal Instruct", "plum", "^", (12, -38)),
    "NVIDIA Parakeet-TDT-0.6B v2": ("Parakeet-TDT v2", "ochre", "D", (-63, 17)),
    "NVIDIA Parakeet-TDT-0.6B v3": ("Parakeet-TDT v3", "ochre", "s", (-62, -41)),
    "OpenAI Whisper-large-v3": ("Whisper-large-v3", "slate", "v", (14, -10)),
}

# Revised 2026 9-Set (HF Open ASR v1.18.0 w/ URGENT24; 1xH200 pooled 7-set RTFx).
# Kept strictly segregated from Legacy 8-Set Table 3 to prevent cross-suite mixing.
_REVISED_9SET_STYLES = {
    "cohere-transcribe-2.0": ("Cohere Transcribe 2.0", "teal", "o", (-70, 14)),
    "cohere-transcribe-2.0-nano": ("Cohere Transcribe 2.0 Nano", "teal", "D", (-82, -26)),
    "Nemotron-3.5-Transcribe-30B-A4B": ("Nemotron-3.5-Transcribe-30B-A4B", "blue", "P", (12, 12)),
    "Qwen3-ASR-1.7B": ("Qwen3-ASR-1.7B", "plum", "s", (12, -16)),
    "parakeet-tdt-0.6b-v3": ("Parakeet-TDT v3", "ochre", "^", (-72, 14)),
    "granite-5.0-470m-turboctc (EN-v1 on board)": ("Granite-5.0-470M-TurboCTC", "ochre", "v", (-96, -24)),
    "Voxtral-Small-24B": ("Voxtral-Small-24B", "slate", "X", (12, 10)),
    "whisper-large-v3": ("Whisper-large-v3", "slate", "d", (12, -14)),
}


def points(snapshot=None):
    """Sort Legacy 8-Set Table 3 rows by WER while keeping each measured pair intact."""
    rows = legacy_asr_points(snapshot)
    if {row["model"] for row in rows} != _STYLES.keys():
        raise ValueError("Review the table and update the displayed ASR checkpoints")
    data = []
    for row in sorted(rows, key=lambda item: item["avg_wer_pct"]):
        name, color, marker, offset = _STYLES[row["model"]]
        data.append((name, row["rtfx"], row["avg_wer_pct"], color, marker, offset))
    return data


def revised_9set_points(snapshot=None):
    """Return Revised 2026 9-Set (v1.18.0 w/ URGENT24) measured (RTFx_H200, avg9_wer_pct) pairs.

    Includes Nemotron-3.5-Transcribe-30B-A4B (6.13% avg9 WER, 473x H200 RTFx, OpenMDW-1.1).
    """
    if snapshot is None:
        snapshot = strict_json_loads(SNAPSHOT.read_bytes())
    list(observations(snapshot))
    entries = (
        snapshot["sota_matrices"]["matrix_1_open_asr_leaderboard"]
        ["revised_2026_9set_with_urgent24"]["entries"]
    )
    measured = [
        row for row in entries
        if row.get("avg9_wer_pct") is not None and row.get("rtfx_h200") is not None
    ]
    if {row["model"] for row in measured} != _REVISED_9SET_STYLES.keys():
        raise ValueError("Review the revised 9-set table and update displayed ASR checkpoints")
    data = []
    for row in sorted(measured, key=lambda item: item["avg9_wer_pct"]):
        name, color, marker, offset = _REVISED_9SET_STYLES[row["model"]]
        data.append((name, row["rtfx_h200"], row["avg9_wer_pct"], color, marker, offset))
    return data
