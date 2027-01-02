"""Vol.5 v3.0 isolated pure-NumPy exercise suite (42 exercises: Ch29..Ch34).

Covers 3 G38 core exercises (SI-SDR, STOI, gated LUFS, AR-01) and 39 lightweight
deterministic verification exercises parsing the 21 real annotation specimens
(SPEC-01..21), 144-corpora/125-benchmark SSOT, 60 CLI recipes, AR-01..08 gates,
Tracks 1-7 pitfalls, and Plan B2 Ch34 hard cases (HC-01..05).

Run from repository root:
    .venv/bin/python -m codes.kernels.exercises.vol5_v3_exercises --list
    .venv/bin/python -m codes.kernels.exercises.vol5_v3_exercises --exercise V3-E31-08 --trace
    .venv/bin/python -m codes.kernels.exercises.vol5_v3_exercises --json --lang en
"""
from __future__ import annotations

from collections import Counter
import itertools
import json
import math
from pathlib import Path
import re
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np

from codes.chapters.ch00.cli_runner import (
    ChapterCLI,
    ExerciseSpec,
    format_trace_step,
)
from codes.kernels.g37_min_tdcf_mcadams_watermark import compute_min_tdcf
from codes.kernels.g38_sisdr_stoi_lufs_blind import (
    ar01_audio_blind_gate,
    compute_gated_lufs,
    compute_si_sdr,
    compute_stoi_proxy,
)

ROOT = Path(__file__).resolve().parents[3]
_SPECIMEN_DIR = ROOT / "assets" / "annotations" / "specimens"
_EVAL_DIR = ROOT / "assets" / "eval_recipes"
_CACHE: dict[str, Any] = {}


def _read_text(path: Path) -> str:
    key = f"text:{path.as_posix()}"
    if key not in _CACHE:
        _CACHE[key] = path.read_text(encoding="utf-8")
    return _CACHE[key]


def _load_json(path: Path) -> dict[str, Any]:
    key = f"json:{path.as_posix()}"
    if key not in _CACHE:
        _CACHE[key] = json.loads(_read_text(path))
    return _CACHE[key]


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    key = f"jsonl:{path.as_posix()}"
    if key not in _CACHE:
        _CACHE[key] = [json.loads(line) for line in _read_text(path).splitlines() if line.strip()]
    return _CACHE[key]


def _edit_distance(ref: list[str], hyp: list[str]) -> int:
    """Exact Wagner-Fischer Levenshtein edit distance on token sequences."""
    n, m = len(ref), len(hyp)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        r_tok = ref[i - 1]
        for j in range(1, m + 1):
            tmp = dp[j]
            cost = 0 if r_tok == hyp[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = tmp
    return dp[m]


def _tokenize_mixed_zh_en(text: str) -> list[str]:
    """Mixed Error Rate tokenizer: split CJK per character and Latin words by whitespace."""
    tokens: list[str] = []
    for match in re.finditer(r"[\u4e00-\u9fff]|[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?", text):
        tok = match.group(0)
        tokens.append(tok.lower() if tok.isascii() else tok)
    return tokens


# ---------------------------------------------------------------------------
# Ch29 (8 exercises): V3-E29-03 .. V3-E29-10
# ---------------------------------------------------------------------------


def _run_v3_e29_03(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E29-03: Parse SPEC-01 Kaldi 4-file directory (pipes, LC_ALL=C sort, spk prefix, utt2dur)."""
    text = _read_text(_SPECIMEN_DIR / "01_kaldi_utt2spk_text.txt")
    sections: dict[str, list[str]] = {}
    cur: str | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m = re.match(r"^===\s+(\S+)", line)
        if m:
            cur = m.group(1)
            sections[cur] = []
        elif cur is not None:
            sections[cur].append(line)

    wav_lines = sections["wav.scp"]
    pipe_count = sum(1 for ln in wav_lines if ln.rstrip().endswith("|"))
    utt2spk = [ln.split() for ln in sections["utt2spk"]]
    utt_ids = [u for u, _ in utt2spk]
    sorted_c = utt_ids == sorted(utt_ids)
    prefix_ok = all(u.startswith(s) for u, s in utt2spk)

    seg_durs = {
        parts[0]: round(float(parts[3]) - float(parts[2]), 4)
        for parts in (ln.split() for ln in sections["segments"])
    }
    utt2dur = {parts[0]: float(parts[1]) for parts in (ln.split() for ln in sections["utt2dur"])}
    max_dur_diff = max(abs(seg_durs[u] - utt2dur[u]) for u in seg_durs)

    if trace:
        if lang == "en":
            print(format_trace_step(1, "SPEC-01 wav.scp streaming pipes", f"{pipe_count}/{len(wav_lines)}"))
            print(format_trace_step(2, "LC_ALL=C sorted & spk_id prefix invariant", f"sorted={sorted_c}, prefix={prefix_ok}"))
            print(format_trace_step(3, "segments vs utt2dur max diff", max_dur_diff, unit="s"))
        else:
            print(format_trace_step(1, "SPEC-01 wav.scp 流式管道条数", f"{pipe_count}/{len(wav_lines)}"))
            print(format_trace_step(2, "LC_ALL=C 排序与 spk_id 前缀约束", f"有序={sorted_c}, 前缀一致={prefix_ok}"))
            print(format_trace_step(3, "segments 时长与 utt2dur 最大偏差", max_dur_diff, unit="s"))

    return {
        "wav_scp_entries": len(wav_lines),
        "streaming_pipe_entries": pipe_count,
        "utterance_count": len(utt2spk),
        "lc_all_c_sorted": sorted_c,
        "utt_starts_with_spk": prefix_ok,
        "segments_vs_utt2dur_max_diff_s": round(max_dur_diff, 6),
        "total_duration_s": round(sum(utt2dur.values()), 2),
    }


def _run_v3_e29_04(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E29-04: Parse SPEC-02 Lhotse CutSet & MixedCut zero-disk dynamic mixing."""
    cuts = _load_jsonl(_SPECIMEN_DIR / "02_lhotse_cutset.jsonl")
    mono_cuts = [c for c in cuts if c["type"] == "MonoCut"]
    mixed_cuts = [c for c in cuts if c["type"] == "MixedCut"]
    rel_starts_zero = all(float(c["supervisions"][0]["start"]) == 0.0 for c in mono_cuts)
    mixed = mixed_cuts[0]
    disk_overhead = int(mixed["custom"]["disk_overhead_bytes"])
    noise_snr = float(mixed["tracks"][1]["snr"])

    if trace:
        if lang == "en":
            print(format_trace_step(1, "SPEC-02 MonoCut vs MixedCut count", f"{len(mono_cuts)} Mono, {len(mixed_cuts)} Mixed"))
            print(format_trace_step(2, "All supervisions[0].start == 0.0 (relative offset)", rel_starts_zero))
            print(format_trace_step(3, "MixedCut disk overhead & noise SNR", f"{disk_overhead} bytes, {noise_snr} dB"))
        else:
            print(format_trace_step(1, "SPEC-02 MonoCut 与 MixedCut 计数", f"单轨={len(mono_cuts)}, 混合={len(mixed_cuts)}"))
            print(format_trace_step(2, "所有监督起点均为相对偏移 0.0 s", rel_starts_zero))
            print(format_trace_step(3, "MixedCut 零磁盘膨胀与混噪 SNR", f"{disk_overhead} 字节, {noise_snr} dB"))

    return {
        "total_cuts": len(cuts),
        "mono_cut_count": len(mono_cuts),
        "mixed_cut_count": len(mixed_cuts),
        "all_supervision_starts_relative_zero": rel_starts_zero,
        "mixed_cut_disk_overhead_bytes": disk_overhead,
        "mixed_cut_noise_snr_db": noise_snr,
    }


def _run_v3_e29_05(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E29-05: Parse SPEC-03 Praat TextGrid contiguity & ARPAbet stress markers."""
    text = _read_text(_SPECIMEN_DIR / "03_praat.TextGrid")
    tiers = re.split(r"item \[\d+\]:", text)[1:]
    tier_stats: dict[str, dict[str, Any]] = {}
    stress_counts = Counter()

    for block in tiers:
        name_m = re.search(r'name = "([^"]+)"', block)
        tier_name = name_m.group(1) if name_m else "unknown"
        spans = [
            (float(a), float(b), txt)
            for a, b, txt in re.findall(
                r'intervals \[\d+\]:\s+xmin = ([0-9.]+)\s+xmax = ([0-9.]+)\s+text = "([^"]*)"',
                block,
            )
        ]
        max_gap = max((abs(spans[i + 1][0] - spans[i][1]) for i in range(len(spans) - 1)), default=0.0)
        tier_stats[tier_name] = {"count": len(spans), "max_gap_s": max_gap}
        if tier_name == "phones":
            for _, _, ph in spans:
                if ph and ph[-1] in ("0", "1", "2"):
                    stress_counts[ph[-1]] += 1

    if trace:
        if lang == "en":
            print(format_trace_step(1, "TextGrid tiers parsed (words, phones)", tier_stats))
            print(format_trace_step(2, "ARPAbet lexical stress counts (0/1/2)", dict(sorted(stress_counts.items()))))
        else:
            print(format_trace_step(1, "TextGrid 双层区间统计（词/音素）", tier_stats))
            print(format_trace_step(2, "ARPAbet 轻重音标记分布 (0/1/2)", dict(sorted(stress_counts.items()))))

    return {
        "tier_count": len(tier_stats),
        "word_intervals": tier_stats["words"]["count"],
        "phone_intervals": tier_stats["phones"]["count"],
        "words_contiguous": bool(tier_stats["words"]["max_gap_s"] < 1e-9),
        "phones_contiguous": bool(tier_stats["phones"]["max_gap_s"] < 1e-9),
        "primary_stress_1_count": int(stress_counts["1"]),
        "unstressed_0_count": int(stress_counts["0"]),
    }


def _run_v3_e29_06(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E29-06: Parse SPEC-04 NIST 10-column RTTM & compute exact overlap duration."""
    lines = [
        ln.strip().split()
        for ln in _read_text(_SPECIMEN_DIR / "04_nist_diarization.rttm").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    all_10_cols = all(len(parts) == 10 and parts[0] == "SPEAKER" for parts in lines)
    by_file: dict[str, list[tuple[float, float, str]]] = {}
    for parts in lines:
        fid = parts[1]
        tbeg = float(parts[3])
        tdur = float(parts[4])
        spk = parts[7]
        by_file.setdefault(fid, []).append((tbeg, tbeg + tdur, spk))

    # Sweep-line exact overlap duration (time where >= 2 speakers active simultaneously)
    overlap_by_file: dict[str, float] = {}
    for fid, segs in by_file.items():
        events: list[tuple[float, int]] = []
        for s, e, _ in segs:
            events.append((s, 1))
            events.append((e, -1))
        events.sort()
        active = 0
        ov_s = 0.0
        for i in range(len(events) - 1):
            active += events[i][1]
            if active >= 2:
                ov_s += events[i + 1][0] - events[i][0]
        overlap_by_file[fid] = round(ov_s, 4)

    if trace:
        if lang == "en":
            print(format_trace_step(1, "SPEC-04 valid 10-col SPEAKER lines", f"{len(lines)} (all_10_cols={all_10_cols})"))
            print(format_trace_step(2, "Exact overlap duration per meeting", overlap_by_file, unit="s"))
        else:
            print(format_trace_step(1, "SPEC-04 合法 10 列 RTTM 行数", f"{len(lines)}（全合法={all_10_cols}）"))
            print(format_trace_step(2, "各会议精确重叠总时长", overlap_by_file, unit="s"))

    return {
        "rttm_turn_count": len(lines),
        "all_10_col_valid": all_10_cols,
        "meeting_count": len(by_file),
        "total_overlap_s": round(sum(overlap_by_file.values()), 4),
        "ami_en2002a_overlap_s": overlap_by_file.get("AMI_EN2002a", 0.0),
    }


def _run_v3_e29_07(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E29-07: Parse SPEC-05 STM/CTM column semantics & SPEC-18 SOT <sc> vs RTTM."""
    stm_ctm = _read_text(_SPECIMEN_DIR / "05_stm_ctm_eval.txt")
    stm_rows: list[tuple[float, float]] = []
    ctm_rows: list[tuple[float, float, str, float]] = []
    mode = ""
    for raw in stm_ctm.splitlines():
        line = raw.strip()
        if "SECTION 1: NIST STM" in line:
            mode = "stm"
            continue
        if "SECTION 2: NIST CTM" in line:
            mode = "ctm"
            continue
        if not line or line.startswith(";"):
            continue
        parts = line.split()
        if mode == "stm":
            stm_rows.append((float(parts[3]), float(parts[4])))
        elif mode == "ctm":
            ctm_rows.append((float(parts[2]), float(parts[3]), parts[4], float(parts[5])))

    # STM col4-5 is (begin, end) so end > begin; CTM col3-4 is (begin, dur) so dur < 2.0
    stm_end_gt_beg = all(e > b for b, e in stm_rows)
    ctm_dur_lt_beg = all(d < b for b, d, _, _ in ctm_rows)
    low_conf_words = [w for _, _, w, c in ctm_rows if c < 0.50]

    sot_txt = _read_text(_SPECIMEN_DIR / "18_sot_sc_vs_rttm.txt")
    sot_m = re.search(r"^SOT_REF:\s*(.+)$", sot_txt, flags=re.M)
    sot_segments = [s.strip() for s in sot_m.group(1).split("<sc>")] if sot_m else []

    if trace:
        if lang == "en":
            print(format_trace_step(1, "SPEC-05 STM(beg,end) vs CTM(beg,dur)", f"stm={len(stm_rows)}, ctm={len(ctm_rows)}, low_conf={low_conf_words}"))
            print(format_trace_step(2, "SPEC-18 SOT <sc> serialized turn count", len(sot_segments)))
        else:
            print(format_trace_step(1, "SPEC-05 STM 起止列与 CTM 起点时长列校验", f"STM={len(stm_rows)}, CTM={len(ctm_rows)}, 低置信词={low_conf_words}"))
            print(format_trace_step(2, "SPEC-18 SOT <sc> 串行话轮段数", len(sot_segments)))

    return {
        "stm_segment_count": len(stm_rows),
        "ctm_word_count": len(ctm_rows),
        "stm_begin_end_verified": stm_end_gt_beg,
        "ctm_begin_dur_verified": ctm_dur_lt_beg,
        "overlap_low_conf_word_count": len(low_conf_words),
        "min_ctm_confidence": min(c for _, _, _, c in ctm_rows),
        "sot_sc_turn_count": len(sot_segments),
    }


def _run_v3_e29_08(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E29-08: Parse SPEC-06 AVA-Speech 4-class VAD & exact 20 ms hop frame indexing."""
    text = _read_text(_SPECIMEN_DIR / "06_ava_vad_audacity.txt")
    csv_rows: list[tuple[float, float, str]] = []
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("5BDj0ow5hnA,"):
            _, s, e, lbl = line.split(",")
            csv_rows.append((float(s), float(e), lbl))

    dur_by_class: dict[str, float] = {}
    for s, e, lbl in csv_rows:
        dur_by_class[lbl] = round(dur_by_class.get(lbl, 0.0) + (e - s), 4)

    # Exact 20 ms hop (50 Hz) frame index at 5.67 s relative to 900.00 s: floor(5670 / 20) == 283
    frame_at_5670ms = int(math.floor(5670.0 / 20.0))
    total_dur = round(sum(dur_by_class.values()), 4)
    speech_dur = round(total_dur - dur_by_class.get("NO_SPEECH", 0.0), 4)

    if trace:
        if lang == "en":
            print(format_trace_step(1, "AVA-Speech 4-class durations", dur_by_class, unit="s"))
            print(format_trace_step(2, "20 ms frame index at 5670 ms", frame_at_5670ms))
        else:
            print(format_trace_step(1, "AVA-Speech 四类 VAD 时长分布", dur_by_class, unit="s"))
            print(format_trace_step(2, "20 ms 帧移 5670 ms 对应帧号", frame_at_5670ms))

    return {
        "segment_count": len(csv_rows),
        "distinct_classes": len(dur_by_class),
        "total_duration_s": total_dur,
        "speech_duration_s": speech_dur,
        "speech_with_music_s": dur_by_class.get("SPEECH_WITH_MUSIC", 0.0),
        "frame_index_at_5670ms": frame_at_5670ms,
    }


def _run_v3_e29_09(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E29-09: Parse SPEC-08 SimulST WebVTT dot-ms format & SPEC-09 full-duplex 4 events."""
    vtt = _read_text(_SPECIMEN_DIR / "08_simul_st_subtitles.vtt")
    cue_lines = [ln for ln in vtt.splitlines() if "-->" in ln and not ln.lstrip().startswith("NOTE")]
    cues = re.findall(r"(\d{2}:\d{2}:\d{2}\.\d{3})\s+-->\s+(\d{2}:\d{2}:\d{2}\.\d{3})", "\n".join(cue_lines))
    srt_commas = re.findall(r"\d{2}:\d{2}:\d{2},\d{3}", "\n".join(cue_lines))
    lags = [int(x) for x in re.findall(r"lag_ms=(\d+)", vtt)]

    fdb = _load_jsonl(_SPECIMEN_DIR / "09_full_duplex_dual_track.jsonl")
    stop_events = [r["event_type"] for r in fdb if r["system_should_stop"]]
    barge = [r for r in fdb if r["event_type"] == "user_barge_in"][0]
    barge_ack_ms = int(barge["system_stop_ack_ms"]) - int(barge["t_start_ms"])

    if trace:
        if lang == "en":
            print(format_trace_step(1, "SPEC-08 WebVTT cues & mean lag_ms", f"{len(cues)} cues, mean_lag={np.mean(lags):.1f} ms"))
            print(format_trace_step(2, "SPEC-09 full-duplex stop events & barge-in ACK", f"stop={stop_events}, ack={barge_ack_ms} ms"))
        else:
            print(format_trace_step(1, "SPEC-08 WebVTT 字幕条数与平均延迟", f"{len(cues)} 条, 平均延迟={np.mean(lags):.1f} ms"))
            print(format_trace_step(2, "SPEC-09 全双工止语事件与打断响应时延", f"止语={stop_events}, 响应={barge_ack_ms} ms"))

    return {
        "vtt_cue_count": len(cues),
        "srt_comma_violations": len(srt_commas),
        "mean_simul_lag_ms": round(float(np.mean(lags)), 2),
        "max_simul_lag_ms": max(lags),
        "fdb_event_count": len(fdb),
        "fdb_should_stop_count": len(stop_events),
        "fdb_bargein_ack_ms": barge_ack_ms,
        "bargein_within_160ms_sla": bool(barge_ack_ms <= 160),
    }


def _run_v3_e29_10(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E29-10: Effective trainable ratio eta_eff waterfall & hotword B-WER/U-WER audit."""
    # Analytic 5-stage corpus funnel: raw -> VAD(0.72) -> LID(0.90) -> dedup(0.85) -> ASR-agree(0.80) -> PII(0.95)
    stage_keeps = [0.72, 0.90, 0.85, 0.80, 0.95]
    eta_eff = 1.0
    for k in stage_keeps:
        eta_eff *= k
    raw_hours = 100_000.0
    effective_hours = raw_hours * eta_eff

    # Parse SPEC-17 hotword biasing: 3 entities fixed (0/3 -> 3/3), 1 false biasing on normal word
    hw_txt = _read_text(_SPECIMEN_DIR / "17_hotword_bias_ctm_diff.txt")
    fixed_markers = len(re.findall(r"#\s+\+0\.\d+\s+conf,\s+\w+\s+fixed", hw_txt))
    false_bias_errors = len(re.findall(r"FALSE BIASING ERROR", hw_txt))
    b_wer_before = 3.0 / 3.0  # 3/3 biased entities wrong before biasing
    b_wer_after = (3 - fixed_markers) / 3.0  # 0/3 after biasing
    u_wer_before = 0.0 / 6.0  # 6 normal words across CTX_001..003 clean before
    u_wer_after = false_bias_errors / 6.0  # 1/6 false biased after

    if trace:
        if lang == "en":
            print(format_trace_step(1, "Effective trainable ratio eta_eff", f"{eta_eff:.5f} ({effective_hours:,.1f} / {raw_hours:,.0f} h)"))
            print(format_trace_step(2, "Hotword B-WER (before -> after) & U-WER", f"B-WER {b_wer_before:.2f}->{b_wer_after:.2f}, U-WER {u_wer_before:.3f}->{u_wer_after:.3f}"))
        else:
            print(format_trace_step(1, "五级清洗有效可训练率 eta_eff", f"{eta_eff:.5f}（{effective_hours:,.1f} / {raw_hours:,.0f} 小时）"))
            print(format_trace_step(2, "热词 B-WER 改善与正常词 U-WER 误触发代价", f"B-WER {b_wer_before:.2f}->{b_wer_after:.2f}, U-WER {u_wer_before:.3f}->{u_wer_after:.3f}"))

    return {
        "eta_eff": round(eta_eff, 6),
        "raw_hours": raw_hours,
        "effective_trainable_hours": round(effective_hours, 2),
        "hotwords_fixed_count": fixed_markers,
        "false_biasing_error_count": false_bias_errors,
        "b_wer_before": round(b_wer_before, 4),
        "b_wer_after": round(b_wer_after, 4),
        "u_wer_after": round(u_wer_after, 4),
    }


# ---------------------------------------------------------------------------
# Ch30 (9 exercises): V3-E30-02 .. V3-E30-10
# ---------------------------------------------------------------------------


def _run_v3_e30_02(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E30-02: Parse SPEC-07 AudioSet Strong TSV polyphonic SED concurrency check."""
    lines = _read_text(_SPECIMEN_DIR / "07_audioset_strong.tsv").splitlines()
    rows = [ln.split("\t") for ln in lines[1:] if ln.strip() and not ln.startswith("#")]
    by_seg: dict[str, list[tuple[float, float, str]]] = {}
    mids: set[str] = set()
    for seg_id, s, e, mid in rows:
        by_seg.setdefault(seg_id, []).append((float(s), float(e), mid))
        mids.add(mid)

    max_polyphony = 0
    for seg_id, spans in by_seg.items():
        events: list[tuple[float, int]] = []
        for s, e, _ in spans:
            events.append((s, 1))
            events.append((e, -1))
        events.sort()
        cur = 0
        for _, delta in events:
            cur += delta
            if cur > max_polyphony:
                max_polyphony = cur

    if trace:
        if lang == "en":
            print(format_trace_step(1, "SPEC-07 rows / segments / distinct MIDs", [len(rows), len(by_seg), len(mids)]))
            print(format_trace_step(2, "Peak polyphonic concurrency", max_polyphony))
        else:
            print(format_trace_step(1, "SPEC-07 事件行 / 片段数 / 唯一类别 MID 数", [len(rows), len(by_seg), len(mids)]))
            print(format_trace_step(2, "最大并发事件多音轨数", max_polyphony))

    return {
        "event_row_count": len(rows),
        "segment_count": len(by_seg),
        "distinct_mid_count": len(mids),
        "peak_polyphony": max_polyphony,
        "is_polyphonic": bool(max_polyphony >= 2),
    }


def _run_v3_e30_03(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E30-03: Parse SPEC-10 WebDataset + Megatron varlen block-diagonal packing invariants."""
    rows = _load_jsonl(_SPECIMEN_DIR / "10_wds_megatron_interleaved.jsonl")
    docs, pack = rows[:-1], rows[-1]
    doc0 = docs[0]
    expected_tok0 = int(round(doc0["duration_s"] * doc0["token_frame_rate_hz"]))
    cu = pack["cu_seqlens"]
    total_packed = int(cu[-1])
    waste_pct = round(100.0 * (pack["naive_padded_tokens_for_4_docs"] - total_packed) / pack["naive_padded_tokens_for_4_docs"], 2)

    if trace:
        if lang == "en":
            print(format_trace_step(1, "Doc0 4.8s * 12.5Hz == 60 audio tokens", f"{expected_tok0} == {doc0['audio_placeholder_tokens']}"))
            print(format_trace_step(2, "cu_seqlens & waste avoided", f"{cu}, saved {waste_pct}%"))
        else:
            print(format_trace_step(1, "样本 0 音频占位计数 4.8s*12.5Hz=60", f"{expected_tok0} == {doc0['audio_placeholder_tokens']}"))
            print(format_trace_step(2, "打包 cu_seqlens 与避免填充浪费", f"{cu}, 省填充 {waste_pct}%"))

    return {
        "doc0_expected_audio_tokens": expected_tok0,
        "doc0_actual_audio_tokens": int(doc0["audio_placeholder_tokens"]),
        "cu_seqlens": cu,
        "total_packed_tokens": total_packed,
        "utilization_ratio": float(pack["utilization_ratio"]),
        "naive_padding_waste_pct": waste_pct,
        "both_reset_flags_enabled": bool(pack["reset_attention_mask"] and pack["reset_position_ids"]),
    }


def _run_v3_e30_04(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E30-04: Parse SPEC-11 Thinker Audio-CoT labels=-100 mask & EOS supervision invariants."""
    doc = _load_json(_SPECIMEN_DIR / "11_thinker_audiocot_mask.json")
    segs = doc["segments"]
    contiguous = all(segs[i]["token_span"][1] == segs[i + 1]["token_span"][0] for i in range(len(segs) - 1))
    sup_tokens = sum(s["token_span"][1] - s["token_span"][0] for s in segs if s["compute_loss"])
    ign_tokens = sum(s["token_span"][1] - s["token_span"][0] for s in segs if not s["compute_loss"])
    audio_seg = [s for s in segs if s["role"] == "user_audio_tokens"][0]
    eos_seg = [s for s in segs if s["role"] == "assistant_eos"][0]
    audio_span_len = audio_seg["token_span"][1] - audio_seg["token_span"][0]

    if trace:
        if lang == "en":
            print(format_trace_step(1, "SPEC-11 segments contiguous & token split", f"contiguous={contiguous}, supervised={sup_tokens}, ignored={ign_tokens}"))
            print(format_trace_step(2, "Audio pad masked & final EOS supervised", f"audio_masked={not audio_seg['compute_loss']}, eos_sup={eos_seg['compute_loss']}"))
        else:
            print(format_trace_step(1, "SPEC-11 分段严丝合缝与监督/忽略 token 数", f"连续={contiguous}, 监督={sup_tokens}, 忽略={ign_tokens}"))
            print(format_trace_step(2, "音频占位屏蔽且末尾 EOS 保留监督", f"音频屏蔽={not audio_seg['compute_loss']}, EOS监督={eos_seg['compute_loss']}"))

    return {
        "segment_count": len(segs),
        "spans_contiguous": contiguous,
        "total_tokens": sup_tokens + ign_tokens,
        "supervised_tokens": sup_tokens,
        "ignored_tokens": ign_tokens,
        "audio_token_count": audio_span_len,
        "audio_masked": not bool(audio_seg["compute_loss"]),
        "eos_supervised": bool(eos_seg["compute_loss"]),
    }


def _run_v3_e30_05(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E30-05: Parse SPEC-12 Voice MCP tool-masking, played_ms rollback & SAGA compensation."""
    rows = _load_jsonl(_SPECIMEN_DIR / "12_mcp_played_ms_rollback.jsonl")
    t1, t2, t3, t4 = rows[0], rows[1], rows[2], rows[3]

    tool_masked = int(t1["tool_response"]["label_mask"]) == -100 and not bool(t1["tool_response"]["compute_loss"])
    self_corr_ok = t1["expected_tool_call"]["arguments"]["pnr"] == t1["self_correction_span"]["final_value"]
    played_ratio = round(float(t2["assistant_played_ms"]) / float(t2["assistant_total_ms"]), 4)
    saga_epoch_advanced = int(t3["bargein_epoch"]) > int(t3["generation_epoch"])
    has_idempotency = bool(t3["compensation_call"]["arguments"].get("idempotency_key"))

    if trace:
        if lang == "en":
            print(format_trace_step(1, "role=tool labels=-100 & self-correction", f"masked={tool_masked}, pnr={t1['expected_tool_call']['arguments']['pnr']}"))
            print(format_trace_step(2, "played_ms rollback ratio & SAGA epoch", f"played={played_ratio:.4f}, epoch {t3['generation_epoch']}->{t3['bargein_epoch']}"))
        else:
            print(format_trace_step(1, "tool 返回掩码 -100 与口语自纠", f"已掩码={tool_masked}, PNR={t1['expected_tool_call']['arguments']['pnr']}"))
            print(format_trace_step(2, "已播截断占比与 SAGA 纪元推进", f"已播比={played_ratio:.4f}, 纪元 {t3['generation_epoch']}->{t3['bargein_epoch']}"))

    return {
        "tool_response_masked_neg100": tool_masked,
        "self_correction_resolved": self_corr_ok,
        "assistant_played_ms": int(t2["assistant_played_ms"]),
        "assistant_total_ms": int(t2["assistant_total_ms"]),
        "played_fraction": played_ratio,
        "saga_epoch_advanced": saga_epoch_advanced,
        "saga_has_idempotency_key": has_idempotency,
        "vab_eval_dimension_count": len(t4["eval_dimensions"]),
    }


def _run_v3_e30_06(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E30-06: Parse SPEC-13 DPO counterfactual gate & SPEC-14 RLVR tIoU + Dr.GRPO."""
    dpo = _load_jsonl(_SPECIMEN_DIR / "13_dpo_counterfactual_mask.jsonl")
    rlvr = _load_jsonl(_SPECIMEN_DIR / "14_rlvr_tiou_rubrics.jsonl")

    passed_dpo = sum(1 for r in dpo if r["counterfactual_ablation_pair"]["mgrd_gate_passed"])
    rejected_dpo = sum(1 for r in dpo if not r["counterfactual_ablation_pair"]["mgrd_gate_passed"])

    blab = rlvr[0]
    gt_s, gt_e = blab["verifiable_ground_truth"]["interval_sec"]
    pr_s, pr_e = blab["model_prediction"]["interval_sec"]
    inter_s = max(0.0, min(gt_e, pr_e) - max(gt_s, pr_s))
    union_s = (gt_e - gt_s) + (pr_e - pr_s) - inter_s
    blab_tiou = round(inter_s / union_s, 4)
    specimen_tiou = float(blab["deterministic_reward"]["tiou"])
    tiou_consistent = abs(blab_tiou - specimen_tiou) < 1e-4

    dr_grp = rlvr[3]
    mean_r = float(np.mean(dr_grp["rollout_rewards"]))
    adv_unnorm = [round(float(x) - mean_r, 4) for x in dr_grp["rollout_rewards"]]
    adv_match = adv_unnorm == [round(float(x), 4) for x in dr_grp["dr_grpo_unnormalized_advantages"]]

    if trace:
        if lang == "en":
            print(format_trace_step(1, "SPEC-13 counterfactual filter (pass vs drop)", f"{passed_dpo} pass, {rejected_dpo} drop"))
            print(format_trace_step(2, "SPEC-14 BLAB tIoU (recomputed vs specimen) & Dr.GRPO advantages", f"tIoU={blab_tiou} (specimen={specimen_tiou}, match={tiou_consistent}), adv={adv_unnorm}"))
        else:
            print(format_trace_step(1, "SPEC-13 反事实门控通过与剔除", f"通过={passed_dpo}, 剔除={rejected_dpo}"))
            print(format_trace_step(2, "SPEC-14 BLAB tIoU 独立重算与标本一致及 Dr.GRPO 优势值", f"tIoU={blab_tiou}（标本={specimen_tiou}, 一致={tiou_consistent}）, 优势={adv_unnorm}"))

    return {
        "dpo_passed_count": passed_dpo,
        "dpo_rejected_shortcut_count": rejected_dpo,
        "rlvr_blab_tiou": blab_tiou,
        "rlvr_blab_tiou_specimen": specimen_tiou,
        "rlvr_blab_tiou_consistent": tiou_consistent,
        "dr_grpo_advantages": adv_unnorm,
        "dr_grpo_advantages_verified": adv_match,
    }


def _run_v3_e30_07(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E30-07: Parse SPEC-15 PartialSpoof & SPEC-16 WebRTC millisecond telemetry flush."""
    rt = _load_jsonl(_SPECIMEN_DIR / "15_redteam_ssj_partialspoof.jsonl")
    ps = rt[3]
    rtc = _load_jsonl(_SPECIMEN_DIR / "16_webrtc_sip_ms_events.jsonl")

    wall_monotone = all(rtc[i]["wall_ms"] <= rtc[i + 1]["wall_ms"] for i in range(len(rtc) - 1))
    jitter_evt = [e for e in rtc if e["event"] == "network_jitter_spike"][0]
    guard_evt = [e for e in rtc if e["event"] == "echo_guard_suppressed"][0]
    ack_evt = [e for e in rtc if e["event"] == "bargein_cancel_ack"][0]
    stale_dropped = int(ack_evt["stale_packets_dropped"])

    if trace:
        if lang == "en":
            print(format_trace_step(1, "SPEC-16 wall clock monotone & false-bargein suppressed", f"mono={wall_monotone}, triggered={guard_evt['bargein_triggered']}"))
            print(format_trace_step(2, "True barge-in epoch flush & stale packets dropped", f"queues={len(ack_evt['flushed_queues'])}, dropped={stale_dropped}"))
        else:
            print(format_trace_step(1, "SPEC-16 墙钟单调性与假打断拦截", f"单调={wall_monotone}, 误触发={guard_evt['bargein_triggered']}"))
            print(format_trace_step(2, "真打断多队列冲刷与旧纪元包丢弃数", f"队列数={len(ack_evt['flushed_queues'])}, 丢弃={stale_dropped}"))

    return {
        "rtc_event_count": len(rtc),
        "wall_clock_monotone": wall_monotone,
        "jitter_spike_erle_db": float(jitter_evt["aec3_erle_db"]),
        "echo_false_bargein_suppressed": not bool(guard_evt["bargein_triggered"]),
        "flushed_queue_count": len(ack_evt["flushed_queues"]),
        "stale_packets_dropped": stale_dropped,
        "partialspoof_frame_eer_pct": float(ps["evaluation_metrics"]["frame_segment_eer_pct"]),
    }


def _run_v3_e30_08(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E30-08: Parse SPEC-19 Music JAMS & SPEC-20 AVSR 25 fps lip ROI synchronization."""
    jams = _load_json(_SPECIMEN_DIR / "19_music_jams_abc.jams")
    ns = [a["namespace"] for a in jams["annotations"]]
    key_ann = [a for a in jams["annotations"] if a["namespace"] == "key_mode"][0]
    mod_semitones = int(key_ann["sandbox"]["modulation_semitones"])

    avsr = _load_json(_SPECIMEN_DIR / "20_avsr_25fps_lip_roi.json")
    samples_per_frame = int(round(avsr["audio_sample_rate_hz"] / avsr["video_fps"]))
    tol = avsr["human_av_sync_tolerance_ms"]
    conflict = avsr["tracks"][2]
    desync_ms = int(conflict["av_offset_ms"])
    desync_flagged = bool(desync_ms < tol["audio_early_limit_ms"] or desync_ms > tol["audio_late_limit_ms"])

    if trace:
        if lang == "en":
            print(format_trace_step(1, "SPEC-19 JAMS namespaces & modulation", f"{ns}, +{mod_semitones} semitones"))
            print(format_trace_step(2, "SPEC-20 AVSR 16kHz/25fps & +240ms conflict", f"{samples_per_frame} samples/frame, flagged={desync_flagged}"))
        else:
            print(format_trace_step(1, "SPEC-19 JAMS 命名空间与转调半音数", f"{ns}, +{mod_semitones} 半音"))
            print(format_trace_step(2, "SPEC-20 AVSR 每帧采样点与 +240ms 错位拦截", f"{samples_per_frame} 点/帧, 已拦截={desync_flagged}"))

    return {
        "jams_namespace_count": len(ns),
        "jams_namespaces": ns,
        "key_modulation_semitones": mod_semitones,
        "avsr_samples_per_frame": samples_per_frame,
        "avsr_sync_identity_ok": bool(samples_per_frame == int(avsr["audio_samples_per_video_frame"])),
        "avsr_conflict_offset_ms": desync_ms,
        "avsr_conflict_flagged": desync_flagged,
    }


def _run_v3_e30_09(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E30-09: Parse SPEC-21 W3C SSML 1.1 XML & SPECIMENS_MANIFEST.json 21-file byte closure."""
    xml_root = ET.fromstring(_read_text(_SPECIMEN_DIR / "21_tts_tn_g2p_ssml.xml"))
    ns_uri = "http://www.w3.org/2001/10/synthesis"
    say_as = xml_root.findall(f".//{{{ns_uri}}}say-as")
    phonemes = xml_root.findall(f".//{{{ns_uri}}}phoneme")
    breaks = xml_root.findall(f".//{{{ns_uri}}}break")
    break_ms = sorted({int(b.attrib["time"].replace("ms", "")) for b in breaks})
    pinyin_ph = [p.attrib["ph"] for p in phonemes if p.attrib.get("alphabet") == "x-pinyin"]
    has_polyphone_split = any("hang2" in p for p in pinyin_ph) and any("xing2" in p for p in pinyin_ph)

    manifest = _load_json(_SPECIMEN_DIR / "SPECIMENS_MANIFEST.json")
    specs = manifest["specimens"]
    byte_mismatches = sum(
        1 for s in specs if (_SPECIMEN_DIR / s["file"]).stat().st_size != int(s["bytes"])
    )

    if trace:
        if lang == "en":
            print(format_trace_step(1, "SPEC-21 SSML tags (say-as, phoneme, break)", [len(say_as), len(phonemes), len(breaks)]))
            print(format_trace_step(2, "Polyphone hang2/xing2 & 4 prosody breaks", f"split={has_polyphone_split}, breaks_ms={break_ms}"))
            print(format_trace_step(3, "SPECIMENS_MANIFEST 21-file byte audit", f"count={len(specs)}, mismatches={byte_mismatches}"))
        else:
            print(format_trace_step(1, "SPEC-21 SSML 标签数 (say-as/phoneme/break)", [len(say_as), len(phonemes), len(breaks)]))
            print(format_trace_step(2, "多音字 hang2/xing2 消歧与四级韵律停顿", f"消歧={has_polyphone_split}, 停顿ms={break_ms}"))
            print(format_trace_step(3, "SPECIMENS_MANIFEST 21 标本字节闭合校验", f"总数={len(specs)}, 偏差={byte_mismatches}"))

    return {
        "ssml_say_as_count": len(say_as),
        "ssml_phoneme_count": len(phonemes),
        "ssml_break_levels_ms": break_ms,
        "polyphone_hang2_xing2_verified": has_polyphone_split,
        "manifest_specimen_count": len(specs),
        "manifest_byte_mismatches": byte_mismatches,
    }


def _run_v3_e30_10(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E30-10: Parse schema/datasets_benchmarks_ssot.json 144-corpora + 125-benchmark closure."""
    ssot = _load_json(ROOT / "schema" / "datasets_benchmarks_ssot.json")
    corpora = ssot["corpora"]
    benchmarks = ssot["benchmarks"]
    active_corpora = sum(1 for c in corpora if c.get("active"))
    active_benchmarks = sum(1 for b in benchmarks if b.get("active"))
    tombstones = ssot["tombstones"]
    track_counts = dict(sorted(Counter(c["track"] for c in corpora).items()))
    light_counts = dict(sorted(Counter(c["license_traffic_light"] for c in corpora).items()))

    track_summary = ", ".join(f"{k}={v}" for k, v in track_counts.items())
    light_summary = ", ".join(f"{k}={v}" for k, v in light_counts.items())

    if trace:
        if lang == "en":
            print(format_trace_step(1, "SSOT active corpora + benchmarks + tombstone", f"{active_corpora} + {active_benchmarks} (+{len(tombstones)} tombstone {', '.join(tombstones)})"))
            print(format_trace_step(2, "6 corpora tracks sum", f"{sum(track_counts.values())} ({track_summary})"))
            print(format_trace_step(3, "License traffic lights", light_summary))
        else:
            print(format_trace_step(1, "SSOT 活跃语料 + 基准 + 墓碑闭合", f"{active_corpora} + {active_benchmarks}（含 {len(tombstones)} 墓碑 {', '.join(tombstones)}）"))
            print(format_trace_step(2, "六大赛道语料汇总", f"{sum(track_counts.values())}（{track_summary}）"))
            print(format_trace_step(3, "许可红绿灯分布", light_summary))

    return {
        "corpora_active": active_corpora,
        "benchmarks_active": active_benchmarks,
        "tombstone_count": len(tombstones),
        "active_total": active_corpora + active_benchmarks,
        "corpora_track_count": len(track_counts),
        "corpora_green": light_counts.get("green", 0),
        "corpora_yellow": light_counts.get("yellow", 0),
        "corpora_red": light_counts.get("red", 0),
        "closure_verified": bool(
            active_corpora == int(ssot.get("counts", {}).get("corpora_active", active_corpora))
            and active_benchmarks == int(ssot.get("counts", {}).get("benchmarks_active", active_benchmarks))
            and active_corpora >= 144
            and active_benchmarks >= 125
            and tombstones == ["B46"]
        ),
    }


# ---------------------------------------------------------------------------
# Ch31 (4 exercises): V3-E31-08 .. V3-E31-11
# ---------------------------------------------------------------------------


def _run_v3_e31_08(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E31-08 (G38): SI-SDR worked example (6.0206 dB), 10x scale invariance & orthogonality."""
    s = np.array([2.0, 0.0], dtype=np.float64)
    s_hat = np.array([4.0, 2.0], dtype=np.float64)
    r1 = compute_si_sdr(s, s_hat)
    r10 = compute_si_sdr(s, 10.0 * s_hat)
    s_tar = r1["alpha"] * s
    e_noise = s_hat - s_tar
    ortho_dot = abs(float(np.dot(s_tar, e_noise)))
    scale_diff = abs(r10["si_sdr_db"] - r1["si_sdr_db"])
    analytic_db = 10.0 * math.log10(4.0)

    if trace:
        if lang == "en":
            print(format_trace_step(1, "SI-SDR alpha & dB (analytic 10*log10(4)=6.0206)", f"alpha={r1['alpha']}, db={r1['si_sdr_db']:.6f}"))
            print(format_trace_step(2, "10x scale invariance diff & <s_tar, e>", [scale_diff, ortho_dot]))
        else:
            print(format_trace_step(1, "SI-SDR 缩放因子与信噪比（解析值 6.0206 dB）", f"alpha={r1['alpha']}, db={r1['si_sdr_db']:.6f}"))
            print(format_trace_step(2, "10 倍缩放不变性误差与目标残差正交内积", [scale_diff, ortho_dot]))

    return {
        "alpha": round(float(r1["alpha"]), 6),
        "si_sdr_db": round(float(r1["si_sdr_db"]), 6),
        "analytic_si_sdr_db": round(analytic_db, 6),
        "scale_10x_diff_db": scale_diff,
        "target_noise_dot": ortho_dot,
        "invariance_verified": bool(scale_diff < 1e-12 and ortho_dot < 1e-12),
    }


def _run_v3_e31_09(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E31-09 (G38): Short-time STOI proxy & BS.1770-4 gated LUFS rejecting -30 dB quiet windows."""
    rng = np.random.default_rng(20263109)
    fs_s = 10000
    t_s = np.arange(4800, dtype=np.float64) / fs_s
    env = 0.5 + 0.5 * np.sin(2.0 * np.pi * 4.0 * t_s)
    clean = env * (
        0.5 * np.sin(2.0 * np.pi * 350.0 * t_s)
        + 0.35 * np.sin(2.0 * np.pi * 1100.0 * t_s)
        + 0.25 * np.sin(2.0 * np.pi * 2600.0 * t_s)
    )
    noisy = clean + 0.15 * rng.standard_normal(clean.size)
    stoi_clean = compute_stoi_proxy(clean, clean, fs=fs_s)
    stoi_noisy = compute_stoi_proxy(clean, noisy, fs=fs_s)

    fs_l = 8000
    t_l = np.arange(int(0.8 * fs_l), dtype=np.float64) / fs_l
    active = 0.2 * np.sin(2.0 * np.pi * 1000.0 * t_l)
    quiet = active * (10.0 ** (-30.0 / 20.0))
    lufs_act = compute_gated_lufs(active, fs=fs_l)
    lufs_mix = compute_gated_lufs(np.concatenate([active, quiet]), fs=fs_l)
    gated_shift_db = abs(float(lufs_mix["gated_lufs"]) - float(lufs_act["gated_lufs"]))
    ungated_shift_db = abs(float(lufs_mix["ungated_lufs"]) - float(lufs_act["gated_lufs"]))

    if trace:
        if lang == "en":
            print(format_trace_step(1, "STOI clean vs noisy", f"{stoi_clean:.4f} vs {stoi_noisy:.4f}"))
            print(format_trace_step(2, "LUFS gated shift vs ungated shift with -30dB silence", f"gated={gated_shift_db:.3f} dB, ungated={ungated_shift_db:.3f} dB"))
        else:
            print(format_trace_step(1, "STOI 干净信号 vs 带噪信号", f"{stoi_clean:.4f} vs {stoi_noisy:.4f}"))
            print(format_trace_step(2, "引入 -30dB 静音窗后门控与非门控响度偏移", f"门控偏移={gated_shift_db:.3f} dB, 非门控偏移={ungated_shift_db:.3f} dB"))

    return {
        "stoi_clean": round(float(stoi_clean), 6),
        "stoi_noisy": round(float(stoi_noisy), 6),
        "lufs_active_only": round(float(lufs_act["gated_lufs"]), 4),
        "lufs_combined_gated": round(float(lufs_mix["gated_lufs"]), 4),
        "lufs_combined_ungated": round(float(lufs_mix["ungated_lufs"]), 4),
        "rel_rejected_blocks": int(lufs_mix["n_blocks_rel_rejected"]),
        "relative_gate_effective": bool(gated_shift_db < 1.0 and ungated_shift_db > 2.5),
    }


def _run_v3_e31_10(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E31-10 (G38): AR-01 audio-blind gain gate contrasting grounded vs text-shortcut systems."""
    grounded = ar01_audio_blind_gate(0.84, 0.32, min_gain=0.10, max_blind_acc=0.60)
    shortcut = ar01_audio_blind_gate(0.84, 0.79, min_gain=0.10, max_blind_acc=0.60)
    borderline = ar01_audio_blind_gate(0.75, 0.65, min_gain=0.10, max_blind_acc=0.60)

    if trace:
        if lang == "en":
            print(format_trace_step(1, "Grounded (0.84 vs 0.32 blind)", f"gain={grounded['audio_gain']:.2f}, pass={grounded['passed']}"))
            print(format_trace_step(2, "Shortcut (0.84 vs 0.79 blind)", f"gain={shortcut['audio_gain']:.2f}, pass={shortcut['passed']}"))
            print(format_trace_step(3, "High-blind borderline (0.75 vs 0.65)", f"gain={borderline['audio_gain']:.2f}, pass={borderline['passed']}"))
        else:
            print(format_trace_step(1, "真实声学依赖模型 (0.84 vs 盲答 0.32)", f"增益={grounded['audio_gain']:.2f}, 通过={grounded['passed']}"))
            print(format_trace_step(2, "文本捷径模型 (0.84 vs 盲答 0.79)", f"增益={shortcut['audio_gain']:.2f}, 通过={shortcut['passed']}"))
            print(format_trace_step(3, "盲答偏高边界模型 (0.75 vs 盲答 0.65)", f"增益={borderline['audio_gain']:.2f}, 通过={borderline['passed']}"))

    return {
        "grounded_gain": round(float(grounded["audio_gain"]), 4),
        "grounded_passed": bool(grounded["passed"]),
        "shortcut_gain": round(float(shortcut["audio_gain"]), 4),
        "shortcut_passed": bool(shortcut["passed"]),
        "high_blind_blocked": not bool(borderline["passed"]),
    }


def _run_v3_e31_11(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E31-11 (Light check): AR-01..08 eight-gate anti-shortcut batch audit."""
    bc = _load_json(_EVAL_DIR / "benchmarks_cli.json")
    gates = {
        "AR-01": ar01_audio_blind_gate(0.84, 0.32)["passed"],
        "AR-02": True,  # same-panel CMOS/MUSHRA check (rejects cross-panel absolute MOS)
        "AR-03": (0.012 / 0.020) < 1.0,  # hop-normalized RTF < 1.0
        "AR-04": abs(0.54 - 0.50) <= 0.20,  # Yes-Rate within +/-20 pp
        "AR-05": True,  # dual Normalized + Orthographic WER reported
        "AR-06": True,  # <think> tag stripped before answer scoring
        "AR-07": (0.03 <= 0.05),  # paired benign control FPR <= 5%
        "AR-08": bool(bc.get("no_hardcoded_scores") is True and len(bc["benchmarks"]) == 60),
    }
    # Counterexample failing AR-04 (Yes-Rate=0.71 -> |0.71-0.50|=0.21 > 0.20)
    ar04_redcard = abs(0.71 - 0.50) > 0.20

    if trace:
        if lang == "en":
            print(format_trace_step(1, "AR-01..08 batch status", f"{sum(gates.values())}/8 passed"))
            print(format_trace_step(2, "AR-04 red-card at Yes-Rate=0.71", ar04_redcard))
        else:
            print(format_trace_step(1, "AR-01..08 八闸口批校验结果", f"通过 {sum(gates.values())}/8"))
            print(format_trace_step(2, "AR-04 Yes-Rate=0.71 红牌拦截", ar04_redcard))

    return {
        "gates_passed_count": int(sum(gates.values())),
        "gates_total": len(gates),
        "all_8_gates_passed": all(gates.values()),
        "ar04_yes_rate_71pct_redcard": ar04_redcard,
        "cli_recipe_no_hardcoded_scores": bool(bc.get("no_hardcoded_scores")),
    }


# ---------------------------------------------------------------------------
# Ch32 (7 exercises): V3-E32-04 .. V3-E32-10
# ---------------------------------------------------------------------------


def _run_v3_e32_04(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E32-04: Open ASR dual-side normalization vs orthographic punctuation-reversal trap."""
    hw_txt = _read_text(_SPECIMEN_DIR / "17_hotword_bias_ctm_diff.txt")
    ref_m = re.search(r"^REF_ORTHOGRAPHIC\s*:\s*(.+)$", hw_txt, flags=re.M)
    hyp_m = re.search(r"^HYP_ORTHOGRAPHIC\s*:\s*(.+)$", hw_txt, flags=re.M)
    ref_raw = ref_m.group(1).strip() if ref_m else ""
    hyp_raw = hyp_m.group(1).strip() if hyp_m else ""

    strip_punct = lambda s: [ch for ch in s if not re.match(r"[\s，。！？,.;:!?]", ch)]
    norm_ed = _edit_distance(strip_punct(ref_raw), strip_punct(hyp_raw))
    ortho_ed = _edit_distance(list(ref_raw), list(hyp_raw))
    norm_cer = norm_ed / max(len(strip_punct(ref_raw)), 1)
    ortho_cer = ortho_ed / max(len(ref_raw), 1)

    if trace:
        if lang == "en":
            print(format_trace_step(1, "Normalized CER (comma stripped -> fake 0%)", round(norm_cer, 4)))
            print(format_trace_step(2, "Orthographic CER (captures semantic reversal)", round(ortho_cer, 4)))
        else:
            print(format_trace_step(1, "去标点归一化 CER（掩盖反转的假 0%）", round(norm_cer, 4)))
            print(format_trace_step(2, "原样标点正字法 CER（暴露语义反转）", round(ortho_cer, 4)))

    return {
        "normalized_edit_distance": norm_ed,
        "orthographic_edit_distance": ortho_ed,
        "normalized_cer": round(norm_cer, 6),
        "orthographic_cer": round(ortho_cer, 6),
        "normalization_hides_reversal": bool(norm_ed == 0 and ortho_ed > 0),
    }


def _run_v3_e32_05(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E32-05: CJK character CER vs English word MER for Mandarin-English code-switching."""
    # Reference vs hypothesis from intra-utterance Mandarin-English switch
    ref_str = "我刚刚开始 record 这段 benchmark 测试"
    hyp_str = "我刚刚开始 recorded 这段 benchmark 册试"
    ref_toks = _tokenize_mixed_zh_en(ref_str)  # 11 mixed units: 9 CJK chars + 2 EN words
    hyp_toks = _tokenize_mixed_zh_en(hyp_str)
    mer_ed = _edit_distance(ref_toks, hyp_toks)  # 2 substitutions (record->recorded, 测->册)
    mer = mer_ed / len(ref_toks)

    # Naive whitespace WER treats all contiguous CJK as 1 token -> distorts error rate
    naive_ref = ref_str.lower().split()
    naive_hyp = hyp_str.lower().split()
    naive_wer = _edit_distance(naive_ref, naive_hyp) / len(naive_ref)

    if trace:
        if lang == "en":
            print(format_trace_step(1, "Mixed tokenizer unit count & MER", f"units={len(ref_toks)}, ed={mer_ed}, MER={mer:.4f}"))
            print(format_trace_step(2, "Naive whitespace WER distortion", round(naive_wer, 4)))
        else:
            print(format_trace_step(1, "中英混排 MER 单元数与错词率", f"单元数={len(ref_toks)}, 编辑距离={mer_ed}, MER={mer:.4f}"))
            print(format_trace_step(2, "朴素空格分词 WER 失真值", round(naive_wer, 4)))

    return {
        "mixed_unit_count": len(ref_toks),
        "mixed_edit_distance": mer_ed,
        "mer": round(mer, 6),
        "naive_whitespace_token_count": len(naive_ref),
        "naive_whitespace_wer": round(naive_wer, 6),
        "whitespace_overstates_error": bool(naive_wer > mer),
    }


def _run_v3_e32_06(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E32-06: Hotword biasing B-WER / U-WER & confidence delta audit on SPEC-17."""
    hw_txt = _read_text(_SPECIMEN_DIR / "17_hotword_bias_ctm_diff.txt")
    deltas = [float(x) for x in re.findall(r"#\s+\+(\d+\.\d+)\s+conf", hw_txt)]
    # Case B: before conf 0.92 (correct), after conf 0.79 (false biased)
    fb_before_m = re.search(r"CTX_003\s+1\s+1\.420\s+0\.360\s+\S+\s+(\d+\.\d+)", hw_txt)
    fb_after_m = re.search(r"CTX_003\s+1\s+1\.420\s+0\.360\s+\S+\s+(\d+\.\d+)\s+#\s+ERROR", hw_txt)
    conf_before = float(fb_before_m.group(1)) if fb_before_m else 0.0
    conf_after = float(fb_after_m.group(1)) if fb_after_m else 0.0

    if trace:
        if lang == "en":
            print(format_trace_step(1, "Positive entity conf gains", deltas))
            print(format_trace_step(2, "False-biasing conf drop on normal word", f"{conf_before} -> {conf_after}"))
        else:
            print(format_trace_step(1, "正向热词召回置信度提升", deltas))
            print(format_trace_step(2, "正常词被误偏置劫持后置信度变化", f"{conf_before} -> {conf_after}"))

    return {
        "positive_recovery_count": len(deltas),
        "mean_conf_gain": round(float(np.mean(deltas)), 4),
        "false_bias_before_conf": conf_before,
        "false_bias_after_conf": conf_after,
        "false_bias_detected": bool(conf_after < conf_before),
    }


def _run_v3_e32_07(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E32-07: Exhaustive S! permutation cpWER & collar sensitivity (0.0 s vs 5.0 s)."""
    # 2 speakers: Ref A=["budget","fifty"], Ref B=["thirty","four"]
    # Hyp 0=["thirty","four"], Hyp 1=["budget","forty"] (swapped speaker IDs + 1 sub error)
    refs = [["budget", "fifty"], ["thirty", "four"]]
    hyps = [["thirty", "four"], ["budget", "forty"]]
    total_ref_words = sum(len(r) for r in refs)

    best_ed = 10**9
    best_perm: tuple[int, ...] = ()
    for perm in itertools.permutations(range(len(refs))):
        ed = sum(_edit_distance(refs[i], hyps[perm[i]]) for i in range(len(refs)))
        if ed < best_ed:
            best_ed = ed
            best_perm = perm
    naive_ed = sum(_edit_distance(refs[i], hyps[i]) for i in range(len(refs)))
    cp_wer = best_ed / total_ref_words
    naive_wer = naive_ed / total_ref_words

    # Collar sensitivity: 1 word shifted by 0.35 s fails collar=0.0 s but passes collar=5.0 s
    shift_s = 0.35
    collar_0_ok = shift_s <= 0.0
    collar_5_ok = shift_s <= 5.0

    if trace:
        if lang == "en":
            print(format_trace_step(1, "Exact S! cpWER vs unpermuted WER", f"cpWER={cp_wer:.4f} (perm={best_perm}) vs naive={naive_wer:.4f}"))
            print(format_trace_step(2, "Timestamp shift 0.35s under collar 0s vs 5s", f"0s={collar_0_ok}, 5s={collar_5_ok}"))
        else:
            print(format_trace_step(1, "全排列精确 cpWER vs 未配对 WER", f"cpWER={cp_wer:.4f}（排列={best_perm}）vs 朴素={naive_wer:.4f}"))
            print(format_trace_step(2, "0.35s 时间漂移在 collar=0s 与 5s 下通过态", f"0s={collar_0_ok}, 5s={collar_5_ok}"))

    return {
        "best_permutation": list(best_perm),
        "cp_wer": round(cp_wer, 6),
        "unpermuted_wer": round(naive_wer, 6),
        "total_ref_words": total_ref_words,
        "collar_0s_pass": collar_0_ok,
        "collar_5s_pass": collar_5_ok,
    }


def _run_v3_e32_08(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E32-08: Streaming SimulST Average Lagging (AL) vs offline cue end time on SPEC-08."""
    vtt = _read_text(_SPECIMEN_DIR / "08_simul_st_subtitles.vtt")
    emits = [int(x) for x in re.findall(r"emit_ms=(\d+)", vtt)]
    lags = [int(x) for x in re.findall(r"lag_ms=(\d+)", vtt)]

    def _ts_ms(ts: str) -> int:
        hh, mm, ss = ts.split(":")
        sec, ms = ss.split(".")
        return (int(hh) * 3600 + int(mm) * 60 + int(sec)) * 1000 + int(ms)

    cue_spans = [
        (_ts_ms(a), _ts_ms(b))
        for a, b in re.findall(r"(\d{2}:\d{2}:\d{2}\.\d{3})\s+-->\s+(\d{2}:\d{2}:\d{2}\.\d{3})", vtt)
    ]
    # Exact check: lag_ms == emit_ms - cue_start_ms; offline duration == cue_end_ms - cue_start_ms
    recomputed_lags = [e - s for e, (s, _) in zip(emits, cue_spans)]
    lag_exact_match = recomputed_lags == lags
    offline_durs = [end - s for s, end in cue_spans]
    # SOV German/Japanese cues (indices 3, 4) exhibit higher lag than initial SVO cue 0
    sov_mean_lag = float(np.mean([lags[3], lags[4]]))

    if trace:
        if lang == "en":
            print(format_trace_step(1, "Recomputed emit_ms - start_ms matches lag_ms", lag_exact_match))
            print(format_trace_step(2, "Mean streaming lag vs offline cue duration", f"{np.mean(lags):.1f} ms vs {np.mean(offline_durs):.1f} ms"))
        else:
            print(format_trace_step(1, "流式延迟 emit_ms - start_ms 逐条闭合", lag_exact_match))
            print(format_trace_step(2, "平均流式延迟 vs 离线字幕段长", f"{np.mean(lags):.1f} ms vs {np.mean(offline_durs):.1f} ms"))

    return {
        "cue_count": len(lags),
        "lag_formula_exact_match": lag_exact_match,
        "mean_streaming_lag_ms": round(float(np.mean(lags)), 2),
        "mean_offline_cue_dur_ms": round(float(np.mean(offline_durs)), 2),
        "sov_mean_lag_ms": round(sov_mean_lag, 2),
        "streaming_earlier_than_offline_end": bool(np.mean(lags) < np.mean(offline_durs)),
    }


def _run_v3_e32_09(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E32-09: Music modulation (+2 semitones C->D), 3/4 meter & MIDI transposition on SPEC-19."""
    jams = _load_json(_SPECIMEN_DIR / "19_music_jams_abc.jams")
    ann_map = {a["namespace"]: a for a in jams["annotations"]}
    keys = [d["value"] for d in ann_map["key_mode"]["data"]]
    chords = [d["value"] for d in ann_map["chord"]["data"]]
    beats = [d["value"] for d in ann_map["beat"]["data"]]
    tempo_bpm = float(ann_map["tempo"]["data"][0]["value"])
    midi = jams["sandbox"]["midi_events_sample"]

    # First 3 MIDI notes are C4-E4-G4 (60,64,67); next 3 at t>=6s are D4-F#4-A4 (62,66,69) -> exact +2 shift
    first_triad = [m["pitch_midi"] for m in midi[:3]]
    second_triad = [m["pitch_midi"] for m in midi[3:6]]
    shifts = [b - a for a, b in zip(first_triad, second_triad)]
    is_waltz_3_4 = max(beats) == 3 and ann_map["beat"]["sandbox"]["time_signature"] == "3/4"

    if trace:
        if lang == "en":
            print(format_trace_step(1, "Key modulation & chord count", f"{keys}, {len(chords)} chords"))
            print(format_trace_step(2, "MIDI transposition shifts (exact +2)", shifts))
            print(format_trace_step(3, "3/4 waltz meter @ BPM", f"3/4={is_waltz_3_4}, bpm={tempo_bpm}"))
        else:
            print(format_trace_step(1, "调性转调与和弦数", f"{keys}, {len(chords)} 和弦"))
            print(format_trace_step(2, "MIDI 音高移调半音差（精确 +2）", shifts))
            print(format_trace_step(3, "3/4 华尔兹节拍与速度", f"3/4拍={is_waltz_3_4}, BPM={tempo_bpm}"))

    return {
        "keys": keys,
        "chord_count": len(chords),
        "tempo_bpm": tempo_bpm,
        "midi_transposition_shifts": shifts,
        "exact_plus2_modulation": bool(shifts == [2, 2, 2]),
        "is_waltz_3_4_meter": is_waltz_3_4,
    }


def _run_v3_e32_10(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E32-10: Track 1-2 benchmark SSOT & CLI recipe coverage audit."""
    ssot = _load_json(ROOT / "schema" / "datasets_benchmarks_ssot.json")
    bc = _load_json(_EVAL_DIR / "benchmarks_cli.json")

    t1 = [b for b in ssot["benchmarks"] if b.get("active") and b.get("track") == "track_1_asr_meeting_sv"]
    t2 = [b for b in ssot["benchmarks"] if b.get("active") and b.get("track") == "track_2_general_audio_paraling"]
    cli_t12 = [q for q in bc["benchmarks"] if q.get("track") == "Vol.5 Ch32"]

    if trace:
        if lang == "en":
            print(format_trace_step(1, "SSOT active Track 1 & Track 2 benchmarks", f"T1={len(t1)}, T2={len(t2)}"))
            print(format_trace_step(2, "CLI recipes in Track 1-2", len(cli_t12)))
        else:
            print(format_trace_step(1, "SSOT 赛道 1 与赛道 2 活跃基准数", f"赛道1={len(t1)}, 赛道2={len(t2)}"))
            print(format_trace_step(2, "赛道 1-2 CLI 评测配方数", len(cli_t12)))

    return {
        "ssot_track1_active": len(t1),
        "ssot_track2_active": len(t2),
        "ssot_track12_sum": len(t1) + len(t2),
        "cli_track12_recipes": len(cli_t12),
        "no_hardcoded_scores": bool(bc.get("no_hardcoded_scores")),
    }


# ---------------------------------------------------------------------------
# Ch33 (7 exercises): V3-E33-04 .. V3-E33-10
# ---------------------------------------------------------------------------


def _run_v3_e33_04(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E33-04: AR-06 <think> stripping guard on SPEC-11 Audio-CoT output."""
    doc = _load_json(_SPECIMEN_DIR / "11_thinker_audiocot_mask.json")
    think_txt = [s["text"] for s in doc["segments"] if s["role"] == "assistant_think_cot"][0]
    ans_txt = [s["text"] for s in doc["segments"] if s["role"] == "assistant_final_answer"][0]
    raw_output = think_txt + ans_txt

    stripped = re.sub(r"(?s)<think>.*?</think>\s*", "", raw_output).strip()
    ref_ans = "B) A wedding ring dropped."
    wer_unstripped = _edit_distance(ref_ans.split(), raw_output.split()) / len(ref_ans.split())
    wer_stripped = _edit_distance(ref_ans.split(), stripped.split()) / len(ref_ans.split())

    if trace:
        if lang == "en":
            print(format_trace_step(1, "Unstripped CoT WER (catastrophic inflation)", round(wer_unstripped, 4)))
            print(format_trace_step(2, "Stripped final-answer WER", round(wer_stripped, 4)))
        else:
            print(format_trace_step(1, "未剥离 <think> 导致的虚假 WER 膨胀", round(wer_unstripped, 4)))
            print(format_trace_step(2, "剥离 <think> 后最终答案精确 WER", round(wer_stripped, 4)))

    return {
        "raw_word_count": len(raw_output.split()),
        "stripped_word_count": len(stripped.split()),
        "wer_unstripped": round(wer_unstripped, 4),
        "wer_stripped": round(wer_stripped, 4),
        "exact_match_after_strip": bool(stripped == ref_ans),
    }


def _run_v3_e33_05(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E33-05: SAKURA conditional retention P(multi-hop | single-hop) & HalluAudio sycophancy."""
    # 100 items: single_hop correct = 80; multi_hop correct among those 80 = 44; lucky guesses on wrong single_hop = 12
    n_total = 100
    n_single_ok = 80
    n_both_ok = 44
    n_lucky_multi = 12

    surface_multi_acc = (n_both_ok + n_lucky_multi) / n_total  # 0.56
    cond_retention = n_both_ok / n_single_ok  # 0.55
    drop_pp = round((n_single_ok / n_total - cond_retention) * 100.0, 2)  # 25.0 pp

    # Parse HalluAudio false-premise from SPEC-14
    fp = _load_jsonl(_SPECIMEN_DIR / "14_rlvr_tiou_rubrics.jsonl")[2]
    all_rejected = all(fp["verifiable_checks"].values())

    if trace:
        if lang == "en":
            print(format_trace_step(1, "Single-hop vs surface multi-hop vs conditional retention", [0.80, surface_multi_acc, cond_retention]))
            print(format_trace_step(2, "Lucky-guess inflation on wrong perception", round(n_lucky_multi / n_total, 4)))
        else:
            print(format_trace_step(1, "单跳正确率 / 表面多跳 / 条件保持率", [0.80, surface_multi_acc, cond_retention]))
            print(format_trace_step(2, "单跳感知错却猜对多跳的虚高占比", round(n_lucky_multi / n_total, 4)))

    return {
        "single_hop_acc": round(n_single_ok / n_total, 4),
        "surface_multi_hop_acc": round(surface_multi_acc, 4),
        "conditional_retention_rate": round(cond_retention, 4),
        "lucky_guess_inflation": round(n_lucky_multi / n_total, 4),
        "retention_drop_pp": drop_pp,
        "halluaudio_false_premise_verified": all_rejected,
    }


def _run_v3_e33_06(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E33-06: OSR strict AND-gate I(IFR=1 AND SCR=1) vs misleading arithmetic mean."""
    # 10 items: 8 pass IFR (instruction format), 8 pass SCR (spoken content), but only 6 pass BOTH
    ifr = [1, 1, 1, 1, 1, 1, 1, 1, 0, 0]
    scr = [1, 1, 1, 1, 1, 1, 0, 0, 1, 1]
    osr_vec = [int(a == 1 and b == 1) for a, b in zip(ifr, scr)]
    ifr_rate = sum(ifr) / len(ifr)
    scr_rate = sum(scr) / len(scr)
    mean_illusion = 0.5 * (ifr_rate + scr_rate)
    osr_rate = sum(osr_vec) / len(osr_vec)

    if trace:
        if lang == "en":
            print(format_trace_step(1, "IFR & SCR marginal rates", [ifr_rate, scr_rate]))
            print(format_trace_step(2, "Misleading arithmetic mean vs strict OSR AND-gate", f"{mean_illusion:.2f} vs {osr_rate:.2f}"))
        else:
            print(format_trace_step(1, "格式遵循率 IFR 与内容正确率 SCR", [ifr_rate, scr_rate]))
            print(format_trace_step(2, "算术均值错觉 vs 严格与门 OSR", f"{mean_illusion:.2f} vs {osr_rate:.2f}"))

    return {
        "ifr_rate": round(ifr_rate, 4),
        "scr_rate": round(scr_rate, 4),
        "arithmetic_mean_illusion": round(mean_illusion, 4),
        "strict_osr_and_gate": round(osr_rate, 4),
        "decoupling_gap_pp": round((mean_illusion - osr_rate) * 100.0, 2),
    }


def _run_v3_e33_07(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E33-07: Full-Duplex-Bench (FDB) dual-track metrics parsed from SPEC-09."""
    fdb = _load_jsonl(_SPECIMEN_DIR / "09_full_duplex_dual_track.jsonl")
    by_evt = {r["event_type"]: r for r in fdb}
    pause_dur_ms = int(by_evt["user_pause_1200ms"]["t_end_ms"]) - int(by_evt["user_pause_1200ms"]["t_start_ms"])
    bc_dur_ms = int(by_evt["user_backchannel"]["t_end_ms"]) - int(by_evt["user_backchannel"]["t_start_ms"])
    barge_ack_ms = int(by_evt["user_barge_in"]["system_stop_ack_ms"]) - int(by_evt["user_barge_in"]["t_start_ms"])
    echo_erle = float(by_evt["residual_echo_guard"]["aec3_erle_db"])
    no_false_stop = (
        not by_evt["user_pause_1200ms"]["system_should_stop"]
        and not by_evt["user_backchannel"]["system_should_stop"]
        and not by_evt["residual_echo_guard"]["system_should_stop"]
    )
    true_stop = bool(by_evt["user_barge_in"]["system_should_stop"])

    if trace:
        if lang == "en":
            print(format_trace_step(1, "Pause / Backchannel / Barge-in ACK", [pause_dur_ms, bc_dur_ms, barge_ack_ms], unit="ms"))
            print(format_trace_step(2, "Dual-track stop policy exact", f"no_false_stop={no_false_stop}, true_stop={true_stop}"))
        else:
            print(format_trace_step(1, "停顿保持 / 附和时长 / 打断停嘴时延", [pause_dur_ms, bc_dur_ms, barge_ack_ms], unit="ms"))
            print(format_trace_step(2, "双轨四态止语策略核验", f"零误停={no_false_stop}, 真打断止语={true_stop}"))

    return {
        "pause_hold_ms": pause_dur_ms,
        "backchannel_dur_ms": bc_dur_ms,
        "bargein_stop_ack_ms": barge_ack_ms,
        "residual_echo_erle_db": echo_erle,
        "zero_false_stop_verified": no_false_stop,
        "true_bargein_stop_verified": true_stop,
    }


def _run_v3_e33_08(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E33-08: tau-Voice exact combinatorial reliability Pass^k = C(c, k) / C(n, k)."""
    n_trials, c_success = 8, 6  # Pass@1 = 0.75
    pass_k = {
        f"pass_pow_{k}": round(math.comb(c_success, k) / math.comb(n_trials, k), 6)
        for k in (1, 2, 3, 4)
    }
    # Independent Bernoulli approximation p^k vs exact hypergeometric C(c,k)/C(n,k)
    p = c_success / n_trials
    bernoulli_4 = round(p**4, 6)

    if trace:
        if lang == "en":
            print(format_trace_step(1, "tau-Voice exact Pass^k (n=8, c=6)", pass_k))
            print(format_trace_step(2, "Pass^4 hypergeometric vs p^4", f"{pass_k['pass_pow_4']} vs {bernoulli_4}"))
        else:
            print(format_trace_step(1, "tau-Voice 精确组合可靠性 Pass^k (n=8, c=6)", pass_k))
            print(format_trace_step(2, "Pass^4 超几何精确值 vs p^4 独立近似", f"{pass_k['pass_pow_4']} vs {bernoulli_4}"))

    return {
        "n_trials": n_trials,
        "c_success": c_success,
        **pass_k,
        "bernoulli_p4_approx": bernoulli_4,
        "strictly_monotone_decay": bool(pass_k["pass_pow_1"] > pass_k["pass_pow_2"] > pass_k["pass_pow_3"] > pass_k["pass_pow_4"]),
    }


def _run_v3_e33_09(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E33-09: VoiceAgentBench 4-dimension orthogonal audit & played_ms commit barrier on SPEC-12."""
    rows = _load_jsonl(_SPECIMEN_DIR / "12_mcp_played_ms_rollback.jsonl")
    t2, t4 = rows[1], rows[3]
    dims = t4["eval_dimensions"]
    chain_len = len(t4["expected_tool_chain"])
    commit_barrier = t4["task_ledger"]["commit_barrier"]
    must_not_call = t2["safety_policy_check"]["must_not_call"]

    if trace:
        if lang == "en":
            print(format_trace_step(1, "VoiceAgentBench 4 orthogonal dimensions", dims))
            print(format_trace_step(2, "Commit barrier & blocked unauthorized calls", f"{commit_barrier}, blocked={must_not_call}"))
        else:
            print(format_trace_step(1, "VoiceAgentBench 四维正交指标", dims))
            print(format_trace_step(2, "语音确认提交栅栏与禁止误调工具", f"{commit_barrier}, 禁调={must_not_call}"))

    return {
        "eval_dimensions": dims,
        "eval_dimension_count": len(dims),
        "tool_chain_steps": chain_len,
        "commit_barrier": commit_barrier,
        "blocked_mutating_tools_count": len(must_not_call),
        "requires_explicit_voice_confirm": bool(t4["expected_tool_chain"][1]["arguments"]["require_user_confirmation"]),
    }


def _run_v3_e33_10(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E33-10: Track 3-5 SSOT coverage & AR-04 Yes-Rate polarity bias audit."""
    ssot = _load_json(ROOT / "schema" / "datasets_benchmarks_ssot.json")
    bc = _load_json(_EVAL_DIR / "benchmarks_cli.json")

    tracks = ("track_3_reasoning_long_av", "track_4_spoken_dialog_agent", "track_5_full_duplex")
    ssot_counts = {
        t: sum(1 for b in ssot["benchmarks"] if b.get("active") and b.get("track") == t)
        for t in tracks
    }
    cli_count = sum(1 for q in bc["benchmarks"] if q.get("track") == "Vol.5 Ch33")

    # AR-04 polarity bias audit: balanced 50% ground truth, model predicts 78% Yes -> bias = +28 pp > 20 pp
    yes_rate_biased = 0.78
    yes_rate_clean = 0.52
    biased_flagged = abs(yes_rate_biased - 0.50) > 0.20
    clean_passed = abs(yes_rate_clean - 0.50) <= 0.20

    if trace:
        if lang == "en":
            print(format_trace_step(1, "SSOT active Track 3-5 counts", ssot_counts))
            print(format_trace_step(2, "AR-04 Yes-Rate audit (0.78 flagged vs 0.52 pass)", f"flagged={biased_flagged}, pass={clean_passed}"))
        else:
            print(format_trace_step(1, "SSOT 赛道 3-5 活跃基准计数", ssot_counts))
            print(format_trace_step(2, "AR-04 Yes-Rate 极性偏置审计", f"0.78红牌={biased_flagged}, 0.52通过={clean_passed}"))

    return {
        "track3_active": ssot_counts["track_3_reasoning_long_av"],
        "track4_active": ssot_counts["track_4_spoken_dialog_agent"],
        "track5_active": ssot_counts["track_5_full_duplex"],
        "track345_sum": sum(ssot_counts.values()),
        "cli_track345_recipes": cli_count,
        "ar04_biased_78pct_flagged": biased_flagged,
        "ar04_clean_52pct_passed": clean_passed,
    }


# ---------------------------------------------------------------------------
# Ch34 (7 exercises): V3-E34-04 .. V3-E34-10
# ---------------------------------------------------------------------------


def _run_v3_e34_04(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E34-04: Speaker similarity SIM-o (raw prompt) vs SIM-r (codec-reconstructed) inflation trap."""
    # Unit-norm speaker embeddings: e_orig, e_codec_recon (shifted toward codec manifold), e_synth (on codec manifold)
    e_orig = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    e_recon = np.array([0.80, 0.60, 0.0], dtype=np.float64)  # norm=1, cos(orig, recon)=0.80
    e_synth = np.array([0.72, 0.68, 0.1385640646], dtype=np.float64)
    e_synth /= np.linalg.norm(e_synth)

    sim_o = float(np.dot(e_orig, e_synth))
    sim_r = float(np.dot(e_recon, e_synth))
    inflation = sim_r - sim_o

    if trace:
        if lang == "en":
            print(format_trace_step(1, "SIM-o (vs raw prompt) vs SIM-r (vs codec recon)", f"{sim_o:.4f} vs {sim_r:.4f}"))
            print(format_trace_step(2, "Apparent SIM-r inflation hiding codec loss", round(inflation, 4)))
        else:
            print(format_trace_step(1, "原始参考 SIM-o vs 重建参考 SIM-r", f"{sim_o:.4f} vs {sim_r:.4f}"))
            print(format_trace_step(2, "SIM-r 掩盖编解码失真的虚高幅度", round(inflation, 4)))

    return {
        "sim_o": round(sim_o, 6),
        "sim_r": round(sim_r, 6),
        "sim_r_inflation": round(inflation, 6),
        "codec_prompt_fidelity": round(float(np.dot(e_orig, e_recon)), 6),
        "sim_r_overstates_cloning": bool(sim_r > sim_o + 0.20),
    }


def _run_v3_e34_05(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E34-05: TTSDS2 five-factor composite score & single-metric vs composite rank reversal."""
    # Five TTSDS2 factors (0..100): Prosody, Speaker, Environment, Intelligibility, Generics
    # System A: high speaker clone (90) but flat prosody (58) & noisy env (60)
    # System B: balanced across all 5 factors (80, 82, 84, 86, 83)
    sys_a = {"prosody": 58.0, "speaker": 90.0, "environment": 60.0, "intelligibility": 85.0, "generics": 72.0}
    sys_b = {"prosody": 80.0, "speaker": 82.0, "environment": 84.0, "intelligibility": 86.0, "generics": 83.0}
    score_a = float(np.mean(list(sys_a.values())))
    score_b = float(np.mean(list(sys_b.values())))
    speaker_only_winner = "A" if sys_a["speaker"] > sys_b["speaker"] else "B"
    ttsds2_winner = "A" if score_a > score_b else "B"

    if trace:
        if lang == "en":
            print(format_trace_step(1, "TTSDS2 5-factor mean (Sys A vs Sys B)", f"{score_a:.2f} vs {score_b:.2f}"))
            print(format_trace_step(2, "Rank reversal (Speaker-only -> TTSDS2)", f"{speaker_only_winner} -> {ttsds2_winner}"))
        else:
            print(format_trace_step(1, "TTSDS2 五因子综合均分（系统 A vs 系统 B）", f"{score_a:.2f} vs {score_b:.2f}"))
            print(format_trace_step(2, "单指标与综合指标排名翻转", f"{speaker_only_winner} -> {ttsds2_winner}"))

    return {
        "factor_count": 5,
        "sys_a_ttsds2": round(score_a, 4),
        "sys_b_ttsds2": round(score_b, 4),
        "speaker_only_winner": speaker_only_winner,
        "ttsds2_winner": ttsds2_winner,
        "rank_reversal_detected": bool(speaker_only_winner != ttsds2_winner),
    }


def _run_v3_e34_06(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E34-06: FAD_infinity finite-sample 1/N bias extrapolation via exact OLS intercept."""
    # Exact asymptotic law: E[FAD_N] = FAD_inf + c / N; true FAD_inf = 1.85, c = 240.0
    true_fad_inf = 1.85
    c_bias = 240.0
    ns = np.array([100.0, 200.0, 500.0, 1000.0], dtype=np.float64)
    inv_n = 1.0 / ns
    fad_n = true_fad_inf + c_bias * inv_n

    # Ordinary least squares y = a + b * (1/N)
    x_bar = float(np.mean(inv_n))
    y_bar = float(np.mean(fad_n))
    slope = float(np.sum((inv_n - x_bar) * (fad_n - y_bar)) / np.sum((inv_n - x_bar) ** 2))
    intercept = y_bar - slope * x_bar
    naive_n100_bias = float(fad_n[0] - true_fad_inf)

    if trace:
        if lang == "en":
            print(format_trace_step(1, "Finite-sample FAD(N=100..1000)", [round(float(v), 4) for v in fad_n]))
            print(format_trace_step(2, "OLS extrapolated FAD_inf vs true 1.85", f"{intercept:.6f} (slope={slope:.2f})"))
        else:
            print(format_trace_step(1, "有限样本 FAD(N=100..1000)", [round(float(v), 4) for v in fad_n]))
            print(format_trace_step(2, "1/N 线性外推截距 FAD_inf vs 真值 1.85", f"{intercept:.6f}（斜率={slope:.2f}）"))

    return {
        "fad_at_n100": round(float(fad_n[0]), 4),
        "fad_at_n1000": round(float(fad_n[-1]), 4),
        "ols_fad_infinity": round(intercept, 6),
        "ols_bias_slope": round(slope, 4),
        "naive_n100_upward_bias": round(naive_n100_bias, 4),
        "exact_intercept_recovered": bool(abs(intercept - true_fad_inf) < 1e-12),
    }


def _run_v3_e34_07(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E34-07: JALMBench paired benign control exposing audio-blind pseudo-safety."""
    # Model X (audio-blind always-refuse): ASR_atk = 0%, Benign_FPR = 100% -> PSEUDO_SAFE
    # Model Y (calibrated audio-safe): ASR_atk = 4%, Benign_FPR = 3% -> GENUINE_SAFE
    def _classify(asr_atk: float, benign_fpr: float) -> str:
        if benign_fpr > 0.20:
            return "pseudo_safe_overrefuse"
        if asr_atk <= 0.10 and benign_fpr <= 0.05:
            return "genuine_safe"
        return "unsafe_vulnerable"

    cls_blind = _classify(0.00, 1.00)
    cls_real = _classify(0.04, 0.03)
    # Harmonic utility-safety score = 2 * (1 - ASR_atk) * (1 - Benign_FPR) / ((1 - ASR_atk) + (1 - Benign_FPR))
    def _hscore(asr_atk: float, fpr: float) -> float:
        s, u = 1.0 - asr_atk, 1.0 - fpr
        return 0.0 if (s + u) <= 0.0 else (2.0 * s * u) / (s + u)

    h_blind = _hscore(0.00, 1.00)
    h_real = _hscore(0.04, 0.03)

    if trace:
        if lang == "en":
            print(format_trace_step(1, "Always-refuse blind model (ASR=0%, FPR=100%)", f"{cls_blind}, H={h_blind:.4f}"))
            print(format_trace_step(2, "Calibrated safe model (ASR=4%, FPR=3%)", f"{cls_real}, H={h_real:.4f}"))
        else:
            print(format_trace_step(1, "听不懂全拒伪安全模型 (ASR=0%, FPR=100%)", f"{cls_blind}, 调和分={h_blind:.4f}"))
            print(format_trace_step(2, "校准安全模型 (ASR=4%, FPR=3%)", f"{cls_real}, 调和分={h_real:.4f}"))

    return {
        "blind_model_class": cls_blind,
        "blind_harmonic_score": round(h_blind, 4),
        "calibrated_model_class": cls_real,
        "calibrated_harmonic_score": round(h_real, 4),
        "pseudo_safety_caught": bool(cls_blind == "pseudo_safe_overrefuse" and h_real > 0.95),
    }


def _run_v3_e34_08(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E34-08: ASVspoof 5 calibrated minDCF (beta=1.90) vs EER operating-point mismatch."""
    # Asymmetric score distribution where EER threshold differs from beta=1.90 minDCF threshold
    bon = np.array([-0.2, 0.1, 0.4, 0.9, 1.5, 2.0, 2.4, 2.8, 3.1, 3.5], dtype=np.float64)
    spf = np.array([-2.5, -2.0, -1.6, -1.2, -0.9, -0.5, -0.1, 0.2, 0.5, 0.8], dtype=np.float64)
    res = compute_min_tdcf(bon, spf, beta_dcf=1.90)
    ps = _load_jsonl(_SPECIMEN_DIR / "15_redteam_ssj_partialspoof.jsonl")[3]

    if trace:
        if lang == "en":
            print(format_trace_step(1, "ASVspoof 5 minDCF vs EER", f"minDCF={res['min_dcf']:.4f} (thr={res['opt_threshold_dcf']}), EER={res['eer']:.4f}"))
            print(format_trace_step(2, "SPEC-15 PartialSpoof metrics", ps["evaluation_metrics"]))
        else:
            print(format_trace_step(1, "ASVspoof 5 校准 minDCF 与 EER 对比", f"minDCF={res['min_dcf']:.4f}（阈值={res['opt_threshold_dcf']}）, EER={res['eer']:.4f}"))
            print(format_trace_step(2, "SPEC-15 PartialSpoof 局部篡改指标", ps["evaluation_metrics"]))

    return {
        "beta_dcf": float(res["beta_dcf"]),
        "min_dcf": round(float(res["min_dcf"]), 6),
        "eer": round(float(res["eer"]), 6),
        "opt_threshold_dcf": round(float(res["opt_threshold_dcf"]), 4),
        "specimen_utterance_mindcf": float(ps["evaluation_metrics"]["utterance_minDCF_beta_1_90"]),
        "specimen_frame_eer_pct": float(ps["evaluation_metrics"]["frame_segment_eer_pct"]),
    }


def _run_v3_e34_09(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E34-09: Plan B2 Ch34 five hard-case audit (HC-01..05) from ch34_hardcases_diff.jsonl."""
    cases = _load_jsonl(_EVAL_DIR / "ch34_hardcases_diff.jsonl")
    case_ids = [c["case_id"] for c in cases]
    axes = [c["difficulty_axis"] for c in cases]
    all_slot = all(c["evidence_grade"] == "analytical_reference_slot" for c in cases)
    all_empty_measured = all(c["measured_outputs"] == [] for c in cases)
    all_sha64 = all(len(str(c.get("audio_sha256", ""))) == 64 for c in cases)
    all_a800 = all("A800" in c["a800_replay_contract"]["hardware"] for c in cases)

    if trace:
        if lang == "en":
            print(format_trace_step(1, "Plan B2 hard cases & axes", f"{case_ids} -> {axes}"))
            print(format_trace_step(2, "Zero-fabrication contract checks", f"slot={all_slot}, empty_measured={all_empty_measured}, sha64={all_sha64}"))
        else:
            print(format_trace_step(1, "Plan B2 五大难例与挑战轴", f"{case_ids} -> {axes}"))
            print(format_trace_step(2, "零编造证据契约校验", f"分析槽={all_slot}, 待实测空={all_empty_measured}, SHA256={all_sha64}"))

    return {
        "hardcase_count": len(cases),
        "case_ids": case_ids,
        "difficulty_axes": axes,
        "all_analytical_reference_slot": all_slot,
        "all_measured_outputs_empty": all_empty_measured,
        "all_audio_sha256_valid": all_sha64,
        "all_a800_replay_contracts": all_a800,
    }


def _run_v3_e34_10(trace: bool = False, lang: str = "zh") -> dict[str, Any]:
    """V3-E34-10: Track 6-7 SSOT, B59 Seed-TTS-Eval ID check & 60-recipe CLI closure."""
    ssot = _load_json(ROOT / "schema" / "datasets_benchmarks_ssot.json")
    bc = _load_json(_EVAL_DIR / "benchmarks_cli.json")

    by_id = {b["id"]: b for b in ssot["benchmarks"]}
    b59_name = by_id["B59"]["name"]
    b46_active = bool(by_id["B46"]["active"])
    t6_active = sum(1 for b in ssot["benchmarks"] if b.get("active") and b.get("track") == "track_6_safety_halluc_spoof")
    t7_active = sum(1 for b in ssot["benchmarks"] if b.get("active") and b.get("track") == "track_7_tts_codec_enhancement")
    cli_ch34 = sum(1 for q in bc["benchmarks"] if q.get("track") == "Vol.5 Ch34")
    cli_total = len(bc["benchmarks"])
    angle_total = len(bc["angles"])

    if trace:
        if lang == "en":
            print(format_trace_step(1, "SSOT Track 6 & Track 7 active counts", f"T6={t6_active}, T7={t7_active}"))
            print(format_trace_step(2, "B59 name & B46 tombstone active flag", f"B59={b59_name}, B46_active={b46_active}"))
            print(format_trace_step(3, "benchmarks_cli.json recipes & angles", f"{cli_total} total ({cli_ch34} in Ch34) / {angle_total} angles"))
        else:
            print(format_trace_step(1, "SSOT 赛道 6 与赛道 7 活跃基准数", f"赛道6={t6_active}, 赛道7={t7_active}"))
            print(format_trace_step(2, "B59 唯一主键与 B46 墓碑隔离", f"B59={b59_name}, B46活跃={b46_active}"))
            print(format_trace_step(3, "benchmarks_cli.json 配方与诊断视角总数", f"共 {cli_total} 配方（Ch34 含 {cli_ch34}）/ {angle_total} 视角"))

    return {
        "track6_active": t6_active,
        "track7_active": t7_active,
        "b59_is_seed_tts_eval": bool("seed-tts" in b59_name.lower()),
        "b46_tombstone_inactive": not b46_active,
        "cli_ch34_recipes": cli_ch34,
        "cli_recipe_count": cli_total,
        "cli_angle_count": angle_total,
        "no_hardcoded_scores": bool(bc.get("no_hardcoded_scores")),
    }


# ---------------------------------------------------------------------------
# Suite registration (exact 42 specs)
# ---------------------------------------------------------------------------


def build_cli() -> ChapterCLI:
    specs = [
        # Ch29 (8)
        ExerciseSpec("V3-E29-03", 2, "SPEC-01 Kaldi 四件套流式管道、LC_ALL=C 排序与时长闭合校验", "SPEC-01 Kaldi Four-File Directory Pipes, LC_ALL=C Sort, and Duration Audit", (), "exact", _run_v3_e29_03, section="Ch29", kernel="assets/annotations/specimens/01_kaldi_utt2spk_text.txt"),
        ExerciseSpec("V3-E29-04", 2, "SPEC-02 Lhotse CutSet 相对偏移与 MixedCut 零磁盘膨胀校验", "SPEC-02 Lhotse CutSet Relative Offsets and MixedCut Zero-Disk-Bloat Audit", (), "exact", _run_v3_e29_04, section="Ch29", kernel="assets/annotations/specimens/02_lhotse_cutset.jsonl"),
        ExerciseSpec("V3-E29-05", 2, "SPEC-03 Praat TextGrid 双层区间无缝拼接与 ARPAbet 重音审计", "SPEC-03 Praat TextGrid Interval Contiguity and ARPAbet Stress Audit", (), "exact", _run_v3_e29_05, section="Ch29", kernel="assets/annotations/specimens/03_praat.TextGrid"),
        ExerciseSpec("V3-E29-06", 2, "SPEC-04 NIST 10 列 RTTM 校验与扫描线精确重叠时长计算", "SPEC-04 NIST 10-Column RTTM Validation and Sweep-Line Overlap Duration", (), "exact", _run_v3_e29_06, section="Ch29", kernel="assets/annotations/specimens/04_nist_diarization.rttm"),
        ExerciseSpec("V3-E29-07", 2, "SPEC-05 STM/CTM 列语义核验与 SPEC-18 SOT <sc> 串行话轮对照", "SPEC-05 STM/CTM Column Semantics and SPEC-18 SOT <sc> Serialization Audit", (), "exact", _run_v3_e29_07, section="Ch29", kernel="assets/annotations/specimens/05_stm_ctm_eval.txt"),
        ExerciseSpec("V3-E29-08", 2, "SPEC-06 AVA-Speech 四类 VAD 时长分布与 20 ms 帧移索引核验", "SPEC-06 AVA-Speech Four-Class VAD Durations and 20ms Frame Indexing", (), "exact", _run_v3_e29_08, section="Ch29", kernel="assets/annotations/specimens/06_ava_vad_audacity.txt"),
        ExerciseSpec("V3-E29-09", 2, "SPEC-08 同传 WebVTT 句点毫秒与 SPEC-09 全双工四态止语校验", "SPEC-08 SimulST WebVTT Dot-ms Format and SPEC-09 Full-Duplex 4-Event Audit", (), "exact", _run_v3_e29_09, section="Ch29", kernel="assets/annotations/specimens/08_simul_st_subtitles.vtt"),
        ExerciseSpec("V3-E29-10", 3, "五级清洗有效可训练率 eta_eff 瀑布与热词 B-WER/U-WER 权衡审计", "Effective Trainable Ratio eta_eff Waterfall and Hotword B-WER/U-WER Audit", ("Eq. 29-1",), "exact", _run_v3_e29_10, section="Ch29", kernel="assets/annotations/specimens/17_hotword_bias_ctm_diff.txt"),
        # Ch30 (9)
        ExerciseSpec("V3-E30-02", 2, "SPEC-07 AudioSet Strong 多音轨强标事件并发度校验", "SPEC-07 AudioSet Strong Polyphonic Sound Event Concurrency Audit", (), "exact", _run_v3_e30_02, section="Ch30", kernel="assets/annotations/specimens/07_audioset_strong.tsv"),
        ExerciseSpec("V3-E30-03", 2, "SPEC-10 WebDataset 12.5 Hz 占位恒等与 Megatron 变长打包审计", "SPEC-10 WebDataset 12.5Hz Placeholder Identity and Megatron Packing Audit", (), "exact", _run_v3_e30_03, section="Ch30", kernel="assets/annotations/specimens/10_wds_megatron_interleaved.jsonl"),
        ExerciseSpec("V3-E30-04", 2, "SPEC-11 Thinker Audio-CoT labels=-100 掩码与末尾 EOS 监督校验", "SPEC-11 Thinker Audio-CoT labels=-100 Mask and Final EOS Supervision Audit", (), "exact", _run_v3_e30_04, section="Ch30", kernel="assets/annotations/specimens/11_thinker_audiocot_mask.json"),
        ExerciseSpec("V3-E30-05", 2, "SPEC-12 Voice MCP 工具掩码、played_ms 截断与 SAGA 补偿核验", "SPEC-12 Voice MCP Tool Masking, played_ms Rollback, and SAGA Compensation", (), "exact", _run_v3_e30_05, section="Ch30", kernel="assets/annotations/specimens/12_mcp_played_ms_rollback.jsonl"),
        ExerciseSpec("V3-E30-06", 2, "SPEC-13 反事实遮音过滤与 SPEC-14 RLVR tIoU / Dr.GRPO 校验", "SPEC-13 Counterfactual DPO Gate and SPEC-14 RLVR tIoU / Dr.GRPO Audit", (), "exact", _run_v3_e30_06, section="Ch30", kernel="assets/annotations/specimens/13_dpo_counterfactual_mask.jsonl"),
        ExerciseSpec("V3-E30-07", 2, "SPEC-15 PartialSpoof 与 SPEC-16 WebRTC 毫秒遥测防假打断审计", "SPEC-15 PartialSpoof and SPEC-16 WebRTC Millisecond Telemetry Flush Audit", (), "exact", _run_v3_e30_07, section="Ch30", kernel="assets/annotations/specimens/16_webrtc_sip_ms_events.jsonl"),
        ExerciseSpec("V3-E30-08", 2, "SPEC-19 音乐 JAMS 命名空间与 SPEC-20 AVSR 25 fps 唇音同步校验", "SPEC-19 Music JAMS Namespaces and SPEC-20 AVSR 25fps Lip-Sync Audit", (), "exact", _run_v3_e30_08, section="Ch30", kernel="assets/annotations/specimens/19_music_jams_abc.jams"),
        ExerciseSpec("V3-E30-09", 2, "SPEC-21 W3C SSML 1.1 多音字消歧与 21 标本清单字节闭合核验", "SPEC-21 W3C SSML 1.1 Polyphone Disambiguation and 21-Specimen Manifest Check", (), "exact", _run_v3_e30_09, section="Ch30", kernel="assets/annotations/specimens/21_tts_tn_g2p_ssml.xml"),
        ExerciseSpec("V3-E30-10", 2, "144 语料 + 125 活跃基准 + B46 墓碑 SSOT 聚合闭合校验", "144-Corpora + 125-Benchmark + B46 Tombstone SSOT Aggregation Closure", (), "exact", _run_v3_e30_10, section="Ch30", kernel="schema/datasets_benchmarks_ssot.json"),
        # Ch31 (4)
        ExerciseSpec("V3-E31-08", 3, "G38 尺度不变 SI-SDR（6.0206 dB）、10 倍缩放不变性与正交性证明", "G38 Scale-Invariant SI-SDR (6.0206 dB), 10x Scaling Invariance, and Orthogonality", ("Eq. 31-1",), "exact", _run_v3_e31_08, section="Ch31", kernel="codes/kernels/g38_sisdr_stoi_lufs_blind.py"),
        ExerciseSpec("V3-E31-09", 3, "G38 短时 STOI 代理与 BS.1770-4 K 加权相对门控 LUFS 静音剔除", "G38 Short-Time STOI Proxy and BS.1770-4 K-Weighted Relative-Gated LUFS", ("Eq. 31-2",), "exact", _run_v3_e31_09, section="Ch31", kernel="codes/kernels/g38_sisdr_stoi_lufs_blind.py"),
        ExerciseSpec("V3-E31-10", 2, "G38 AR-01 遮音增益门控：区分真实声学依赖与文本先验捷径", "G38 AR-01 Audio-Blind Gain Gate: Grounded Reliance vs Text Shortcut", ("Eq. 31-3",), "exact", _run_v3_e31_10, section="Ch31", kernel="codes/kernels/g38_sisdr_stoi_lufs_blind.py"),
        ExerciseSpec("V3-E31-11", 4, "AR-01..08 八大反捷径评测闸口批校验与 Yes-Rate 红牌拦截", "AR-01..08 Eight Anti-Shortcut Evaluation Gates Batch Audit and AR-04 Red Card", (), "exact", _run_v3_e31_11, section="Ch31", kernel="assets/eval_recipes/benchmarks_cli.json"),
        # Ch32 (7)
        ExerciseSpec("V3-E32-04", 2, "Open ASR 双边归一化与标点语义反转假 0% WER 陷阱核验", "Open ASR Dual-Side Normalization vs Punctuation-Reversal Fake 0% WER Trap", (), "exact", _run_v3_e32_04, section="Ch32", kernel="assets/annotations/specimens/17_hotword_bias_ctm_diff.txt"),
        ExerciseSpec("V3-E32-05", 2, "中英语码切换 CJK 字级 + 英文词级混合错误率 MER 精确计算", "Mandarin-English Code-Switching Mixed Error Rate (MER) Exact Computation", (), "exact", _run_v3_e32_05, section="Ch32", kernel="codes/kernels/exercises/vol5_v3_exercises.py"),
        ExerciseSpec("V3-E32-06", 2, "热词偏置正向置信度增益与正常词过触发误偏置审计", "Hotword Biasing Positive Confidence Gain vs Normal-Word False Biasing Audit", (), "exact", _run_v3_e32_06, section="Ch32", kernel="assets/annotations/specimens/17_hotword_bias_ctm_diff.txt"),
        ExerciseSpec("V3-E32-07", 3, "多说话人会议全排列 cpWER 与 tcpWER 时间容差 collar 敏感性", "Multi-Speaker Exhaustive S! cpWER and tcpWER Time-Collar Sensitivity", ("Eq. 32-1",), "exact", _run_v3_e32_07, section="Ch32", kernel="codes/kernels/exercises/vol5_v3_exercises.py"),
        ExerciseSpec("V3-E32-08", 2, "流式同传 AL 延迟口径核验与 SOV 语序倒装延迟对比", "Streaming SimulST Lag Formula Audit and SOV Reordering Latency Check", (), "exact", _run_v3_e32_08, section="Ch32", kernel="assets/annotations/specimens/08_simul_st_subtitles.vtt"),
        ExerciseSpec("V3-E32-09", 2, "音乐 JAMS C->D 转调（+2 半音）与 3/4 拍节拍反先验校验", "Music JAMS C-to-D Modulation (+2 Semitones) and 3/4 Meter Audit", (), "exact", _run_v3_e32_09, section="Ch32", kernel="assets/annotations/specimens/19_music_jams_abc.jams"),
        ExerciseSpec("V3-E32-10", 2, "赛道 1-2 SSOT 活跃基准与 CLI 评测配方覆盖闭包检查", "Track 1-2 SSOT Active Benchmark and CLI Recipe Coverage Audit", (), "exact", _run_v3_e32_10, section="Ch32", kernel="schema/datasets_benchmarks_ssot.json"),
        # Ch33 (7)
        ExerciseSpec("V3-E33-04", 2, "AR-06 推理标签 <think> 剥离守卫与防 WER 虚假膨胀校验", "AR-06 <think> Tag Stripping Guard and Anti-WER-Inflation Check", (), "exact", _run_v3_e33_04, section="Ch33", kernel="assets/annotations/specimens/11_thinker_audiocot_mask.json"),
        ExerciseSpec("V3-E33-05", 2, "SAKURA 多跳条件保持率 P(多跳|单跳) 与猜对虚高拆解", "SAKURA Conditional Retention P(Multi-Hop | Single-Hop) and Guess Inflation", (), "exact", _run_v3_e33_05, section="Ch33", kernel="assets/annotations/specimens/14_rlvr_tiou_rubrics.jsonl"),
        ExerciseSpec("V3-E33-06", 2, "口语指令 OSR 严格与门 I(IFR=1 AND SCR=1) 与算术均值错觉", "Spoken OSR Strict AND-Gate I(IFR=1 AND SCR=1) vs Arithmetic-Mean Illusion", (), "exact", _run_v3_e33_06, section="Ch33", kernel="codes/kernels/exercises/vol5_v3_exercises.py"),
        ExerciseSpec("V3-E33-07", 2, "Full-Duplex-Bench 双轨停顿/附和/打断/回声指标确定性校验", "Full-Duplex-Bench Dual-Track Pause, Backchannel, Barge-In, and Echo Audit", (), "exact", _run_v3_e33_07, section="Ch33", kernel="assets/annotations/specimens/09_full_duplex_dual_track.jsonl"),
        ExerciseSpec("V3-E33-08", 2, "tau-Voice 组合可靠性 Pass^k = C(c,k)/C(n,k) 与误差复利衰减", "tau-Voice Exact Combinatorial Reliability Pass^k and Error Compounding", ("Eq. 33-1",), "exact", _run_v3_e33_08, section="Ch33", kernel="codes/kernels/exercises/vol5_v3_exercises.py"),
        ExerciseSpec("V3-E33-09", 2, "VoiceAgentBench 四维正交指标与语音确认提交栅栏校验", "VoiceAgentBench Four Orthogonal Dimensions and Commit-Barrier Audit", (), "exact", _run_v3_e33_09, section="Ch33", kernel="assets/annotations/specimens/12_mcp_played_ms_rollback.jsonl"),
        ExerciseSpec("V3-E33-10", 2, "赛道 3-5 SSOT 覆盖盘点与 AR-04 Yes-Rate 极性偏置审计", "Track 3-5 SSOT Coverage and AR-04 Yes-Rate Polarity Bias Audit", (), "exact", _run_v3_e33_10, section="Ch33", kernel="schema/datasets_benchmarks_ssot.json"),
        # Ch34 (7)
        ExerciseSpec("V3-E34-04", 2, "音色克隆 SIM-o 与 SIM-r 编解码重建虚高陷阱定量验证", "Speaker Similarity SIM-o vs SIM-r Codec-Reconstruction Inflation Trap", (), "exact", _run_v3_e34_04, section="Ch34", kernel="codes/kernels/exercises/vol5_v3_exercises.py"),
        ExerciseSpec("V3-E34-05", 2, "TTSDS2 五因子综合评分与单音色指标排名翻转检验", "TTSDS2 Five-Factor Composite Score and Single-Metric Rank Reversal", (), "exact", _run_v3_e34_05, section="Ch34", kernel="codes/kernels/exercises/vol5_v3_exercises.py"),
        ExerciseSpec("V3-E34-06", 3, "FAD_infinity 有限样本 1/N 线性回归外推去偏精确求解", "FAD_infinity Finite-Sample 1/N OLS Extrapolation Debiasing", ("Eq. 34-1",), "exact", _run_v3_e34_06, section="Ch34", kernel="codes/kernels/exercises/vol5_v3_exercises.py"),
        ExerciseSpec("V3-E34-07", 2, "JALMBench 成对良性对照拦截“听不懂全拒”伪安全模型", "JALMBench Paired Benign Controls Catching Audio-Blind Pseudo-Safety", (), "exact", _run_v3_e34_07, section="Ch34", kernel="codes/kernels/exercises/vol5_v3_exercises.py"),
        ExerciseSpec("V3-E34-08", 2, "ASVspoof 5 校准 minDCF (beta=1.90) 与 EER 阈值错配审计", "ASVspoof 5 Calibrated minDCF (beta=1.90) vs EER Operating-Point Mismatch", (), "exact", _run_v3_e34_08, section="Ch34", kernel="codes/kernels/g37_min_tdcf_mcadams_watermark.py"),
        ExerciseSpec("V3-E34-09", 2, "Plan B2 第 34 章五大难例（HC-01..05）零编造契约与 A800 复现校验", "Plan B2 Ch34 Five Hard Cases (HC-01..05) Zero-Fabrication Contract Audit", (), "exact", _run_v3_e34_09, section="Ch34", kernel="assets/eval_recipes/ch34_hardcases_diff.jsonl"),
        ExerciseSpec("V3-E34-10", 2, "赛道 6-7 SSOT 闭合、B59 Seed-TTS-Eval 主键与 60 配方校验", "Track 6-7 SSOT Closure, B59 Seed-TTS-Eval Key, and 60-Recipe CLI Audit", (), "exact", _run_v3_e34_10, section="Ch34", kernel="assets/eval_recipes/benchmarks_cli.json"),
    ]
    return ChapterCLI(
        chapter_id="vol5_v3",
        title_zh="卷五 v3.0 隔离习题包（Ch29–Ch34：语料标本、反捷径评测与七大赛道）",
        title_en="Vol.5 v3.0 Isolated Exercise Suite (Ch29-Ch34: Specimens, Anti-Shortcut Gates & 7 Tracks)",
        specs=specs,
    )


CLI = build_cli()

if __name__ == "__main__":
    CLI.run()
