"""One six-model subset of Open ASR Table 3 for Figures 26 and 67."""
from scripts.benchmark_evidence import legacy_asr_points

INPUTS = (
    "reports/snapshots/2026-12.json",
    "reports/benchmark_sources.json",
    "scripts/asr_plot_data.py",
    "scripts/benchmark_evidence.py",
    "scripts/book_manifest.json",
)

# Labels use the checkpoint, not a vendor or an architecture alone.
_STYLES = {
    "NVIDIA Canary-Qwen-2.5B": ("Canary-Qwen-2.5B", "blue", "o", (-17, 19)),
    "IBM Granite-Speech-3.3-8B": ("Granite-Speech-3.3-8B", "plum", "P", (-79, 16)),
    "Microsoft Phi-4-Multimodal": ("Phi 4 Multimodal Instruct", "plum", "^", (12, -38)),
    "NVIDIA Parakeet-TDT-0.6B v2": ("Parakeet-TDT v2", "ochre", "D", (-63, 17)),
    "NVIDIA Parakeet-TDT-0.6B v3": ("Parakeet-TDT v3", "ochre", "s", (-62, -41)),
    "OpenAI Whisper-large-v3": ("Whisper-large-v3", "slate", "v", (14, -10)),
}


def points(snapshot=None):
    """Sort display rows by WER while keeping each measured pair intact."""
    rows = legacy_asr_points(snapshot)
    if {row["model"] for row in rows} != _STYLES.keys():
        raise ValueError("Review the table and update the displayed ASR checkpoints")
    data = []
    for row in sorted(rows, key=lambda item: item["avg_wer_pct"]):
        name, color, marker, offset = _STYLES[row["model"]]
        data.append((name, row["rtfx"], row["avg_wer_pct"], color, marker, offset))
    return data
