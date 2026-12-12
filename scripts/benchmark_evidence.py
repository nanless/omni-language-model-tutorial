"""Index dated numerical observations. An unresolved citation never authorizes a ranking."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from codes.chapters.ch00.io_contracts import strict_json_loads

SNAPSHOT = ROOT / "reports/snapshots/2026-12.json"
PROTOCOL = {"dataset_and_split", "condition", "config", "metric_definition",
            "baseline", "stats_caveat", "hardware_context", "sources"}

# Independent table lookups. A locator applies only to the listed columns.
# (subtable, row identifier, report version, locator, observed columns)
CHECKS = (
    ("matrix_1_open_asr_leaderboard/entries", "NVIDIA Canary-Qwen-2.5B", "2510.06961v1", "legacy A100", {"avg_wer_pct": 5.63, "rtfx": 418.28}),
    ("matrix_1_open_asr_leaderboard/entries", "NVIDIA Parakeet-TDT-0.6B v2", "2510.06961v1", "legacy A100", {"avg_wer_pct": 6.05, "rtfx": 3386.02}),
    ("matrix_1_open_asr_leaderboard/entries", "OpenAI Whisper-large-v3", "2510.06961v1", "legacy A100", {"avg_wer_pct": 7.44, "rtfx": 145.51}),
    ("matrix_1_open_asr_leaderboard/same_harness_multilingual_qwen3_asr_tab3/entries", "Qwen3-ASR-1.7B", "2601.21337v1", "Table 3", {"aishell2_cer": 2.71, "speechio_cer": 2.88}),
    ("matrix_1_open_asr_leaderboard/same_harness_mandarin_4set_firered/entries", "FireRedASR2-LLM (FireRedASR2S)", "2603.10420v1", "Table 2", {"avg4_cer_pct": 2.89}),
    ("matrix_2_seed_tts_and_emergent_tts/seed_tts_eval", "Qwen3-TTS-12Hz-1.7B-Base", "2601.15621v1", "Table 5", {"en_wer_pct": 1.24, "zh_cer_pct": .77}),
    ("matrix_2_seed_tts_and_emergent_tts/seed_tts_eval", "CosyVoice 3 (RL / Qwen3 Tab.5)", "2505.17589v1", "1.5B RL", {"en_wer_pct": 1.45, "zh_cer_pct": .71, "hard_cer_pct": 5.66}),
    ("matrix_2_seed_tts_and_emergent_tts/seed_tts_eval", "MiniMax-Speech", "2505.07916v1", "zero-shot", {"en_wer_pct": 1.65, "zh_cer_pct": .83}),
    ("matrix_3_neural_codec_reconstruction/signal_and_perceptual_table", "Qwen-TTS-Tokenizer-12Hz (16-cb)", "2601.15621v1", "Table 4", {"pesq_wb": 3.21}),
    ("matrix_3_neural_codec_reconstruction/librispeech_2026_transformer_codecs", "MOSS-Audio-Tokenizer (16-cb)", "2602.10934", "Table 2", {"pesq_wb": 3.41}),
    ("matrix_4_audio_understanding_and_reasoning/entries", "Qwen3.5-Omni-Plus", "2604.15804v1", "Table 5", {"mmau_pct": 82.2, "mmar_pct": 80., "mmsu_pct": 82.8, "voicebench": 93.1}),
    ("matrix_4_audio_understanding_and_reasoning/entries", "Qwen3-Omni-30B-A3B-Thinking", "2509.17765v1", "Table 7", {"mmau_pct": 75.4, "voicebench": 88.8}),
    ("matrix_4_audio_understanding_and_reasoning/entries", "Qwen3-Omni-30B-A3B-Instruct", "2509.17765v1", "Table 7", {"mmau_pct": 77.5, "voicebench": 85.5}),
    ("matrix_5_full_duplex_and_voice_agent/full_duplex_bench_v3", "GPT-Realtime", "2604.04847v1", "Table 2", {"pass1": .6, "task_lat_s": 6.89}),
    ("matrix_5_full_duplex_and_voice_agent/full_duplex_bench_v3", "Gemini Live 3.1", "2604.04847v1", "Table 2", {"pass1": .54, "task_lat_s": 4.25}),
    ("matrix_5_full_duplex_and_voice_agent/voice_agent_bench_table3", "Qwen2.5-Omni 7B (Native)", "2510.07978v1", "Table 3", {"sintc_ts_pct": 99.75, "sintc_pf_pct": 1.25, "overall_avg_pf_pct": .51}),
    ("matrix_6_omni_modal_and_long_audio/entries", "MiniCPM-o 4.5 (9B)", "2604.27393v1", "Table 7 simplex", {"worldsense_pct": 55.7, "daily_omni_pct": 80.2, "video_mme_pct": 84.7}),
    ("matrix_6_omni_modal_and_long_audio/entries", "LongCat-Flash-Omni (560B/27B act)", "2511.00279v1", "omni-modal", {"omnibench_pct": 61.38, "worldsense_pct": 60.89}),
    ("matrix_7_audiogen_v2a_music_sep/subtable_a_v2a_foley/vggsound_mmaudio_tab1/entries", "MMAudio-L-44.1kHz", "2412.15322v1", "Table 1", {"desync_s": .442, "gen_time_s": 1.96}),
    ("matrix_7_audiogen_v2a_music_sep/subtable_b_full_song_music/wildsongbench_yue2_tab1_tab2/entries", "YuE2 (Bo8, Symbolic Plan)", "2609.33757v1", "WildSongBench Bo8", {"songbench_avg": 6.9632}),
    ("matrix_7_audiogen_v2a_music_sep/subtable_b_full_song_music/wildsongbench_yue2_tab1_tab2/entries", "YuE2 (Single, Symbolic Plan)", "2609.33757v1", "WildSongBench single", {"songbench_avg": 6.7316}),
)


# A score only belongs to the split, mode or codec configuration it was read under.
# Keep these checks separate from the measured cells to avoid counting metadata as scores.
ROW_CONDITIONS = {
    "NVIDIA Canary-Qwen-2.5B": {"suite": "legacy_8set"},
    "NVIDIA Parakeet-TDT-0.6B v2": {"suite": "legacy_8set"},
    "OpenAI Whisper-large-v3": {"suite": "legacy_8set"},
    "Qwen3.5-Omni-Plus": {"mmau_split": "test-mini (Qwen3.5 Tab.5)"},
    "Qwen3-Omni-30B-A3B-Thinking": {"mmau_split": "v05.15.25"},
    "Qwen3-Omni-30B-A3B-Instruct": {"mmau_split": "v05.15.25"},
    "MiniCPM-o 4.5 (9B)": {"video_mme_mode": "Video-MME-Short w/ audio (simplex, arXiv:2604.27393v1 Table 7)"},
    "LongCat-Flash-Omni (560B/27B act)": {"video_mme_mode": "w/ audio"},
    "Qwen-TTS-Tokenizer-12Hz (16-cb)": {"causal": True, "sr_khz": 24, "frame_rate_hz": 12.5, "bitrate_kbps": 2.2},
    "MOSS-Audio-Tokenizer (16-cb)": {"causal": True, "sr_khz": 24, "frame_rate_hz": 12.5, "bitrate_kbps": 2.0},
}


def observations(snapshot):
    """A cell key is the snapshot date and JSON pointer, including its metric."""
    refs = {(tuple(table.split("/")), model, key): (paper, place, value)
            for table, model, paper, place, cells in CHECKS for key, value in cells.items()}
    if len(refs) != sum(len(cells) for *_, cells in CHECKS):
        raise ValueError("Duplicate independent evidence cell")
    checked_rows = {(table, model) for table, model, _ in refs}
    remaining = set(refs)
    tables = snapshot["sota_matrices"]
    if len(tables) != 7:
        raise ValueError("Expected seven benchmark matrices")

    def walk(value, path, model="", source=""):
        if isinstance(value, dict):
            model = value.get("model") or value.get("codec") or value.get("name") or model
            source = value.get("source") or value.get("arxiv_id") or source
            if path[-1] == "protocol_8_elements":
                return
            if (path[:-1], model) in checked_rows:
                for field, expected in ROW_CONDITIONS.get(model, {}).items():
                    actual = value.get(field)
                    if type(actual) is not type(expected) or actual != expected:
                        raise ValueError(f"Review changed condition {field} at {path}: {actual!r}")
            if model == "Qwen3-ASR-1.7B" and "matrix_1_open_asr_leaderboard" in path and len(path) == 3:
                if value["suite"] != "legacy_8set" or value["rtfx"] is not None:
                    raise ValueError("Legacy throughput unavailable")
            for name, item in value.items():
                yield from walk(item, (*path, name), model, source)
        elif isinstance(value, list):
            for i, item in enumerate(value):
                yield from walk(item, (*path, str(i)), model, source)
        elif type(value) in (int, float) or value is None:
            if value is not None and not math.isfinite(value):
                raise ValueError(path)
            key = path[-1]
            match = (path[:-2], model, key)
            status = "missing" if value is None else "protocol_only"
            locator = ""
            if match in refs:
                paper, locator, expected = refs[match]
                if value != expected or match not in remaining:
                    raise ValueError(f"Source differs or ambiguous at {path}: {value!r} vs {expected!r}")
                remaining.remove(match)
                source = "https://arxiv.org/" + ("html/" if "v" in paper else "pdf/") + paper
                status = "table_checked"
            pointer = "/sota_matrices/" + "/".join(k.replace("~", "~0").replace("/", "~1") for k in path)
            yield [snapshot["snapshot_date"], pointer, model, key, json.dumps(value), status,
                   source or f"/sota_matrices/{path[0]}/protocol_8_elements/sources", locator]

    for table, obj in tables.items():
        protocol = obj["protocol_8_elements"]
        if any(not protocol.get(k) for k in PROTOCOL):
            raise ValueError(f"Incomplete protocol: {table}")
        yield from walk(obj, (table,))
    if remaining:
        raise ValueError(f"Missing evidence rows: {sorted(remaining)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tsv", type=Path, help="Export a per-observation review queue")
    args = parser.parse_args()
    records = list(observations(strict_json_loads(SNAPSHOT.read_bytes())))
    if args.tsv:
        with args.tsv.open("w", encoding="utf-8", newline="") as dest:
            writer = csv.writer(dest, delimiter="\t", lineterminator="\n")
            writer.writerow(["snapshot", "pointer", "row", "metric", "value", "review", "source", "locator"])
            writer.writerows(records)
    for status in ("table_checked", "protocol_only", "missing"):
        print(status, sum(item[5] == status for item in records))
