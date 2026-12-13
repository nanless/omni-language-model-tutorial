"""Compare the frozen benchmark cells with a separate, versioned source ledger.

A table match verifies transcription only. Different reports may evaluate a
single model with different hardware, prompts, panels or test sets.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import date
import hashlib
import json
import math
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from codes.chapters.ch00.io_contracts import strict_json_loads

SNAPSHOT = ROOT / "reports/snapshots/2026-12.json"
SOURCES = ROOT / "reports/benchmark_sources.json"
PROTOCOL = {"dataset_and_split", "condition", "config", "metric_definition",
            "baseline", "stats_caveat", "hardware_context", "sources"}
FIELDS = ["snapshot", "pointer", "row", "metric", "value", "review", "source", "locator",
          "reviewed_metric", "reviewed_value", "checked_on", "note"]
ARXIV = re.compile(r"https://arxiv\.org/(?:html|pdf)/(\d{4}\.\d{4,5})v[1-9]\d*(?:#[\w.]+)?")
NANO = "https://huggingface.co/OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano"
COHERE = "https://huggingface.co/CohereLabs/cohere-transcribe-2.0"
QWEN = "https://huggingface.co/Qwen/Qwen3-ASR-1.7B-hf"


def _numeric(value):
    return type(value) in (int, float) and math.isfinite(value)


def _pointer(path):
    return "/sota_matrices/" + "/".join(k.replace("~", "~0").replace("/", "~1") for k in path)


def _reference_cells(snapshot, ledger):
    """Resolve full table and exact row names, including nested metric keys."""
    if ledger["snapshot_date"] != snapshot["snapshot_date"]:
        raise ValueError("Evidence belongs to a different snapshot date")
    if date.fromisoformat(ledger["recorded_on"]) < date.fromisoformat(snapshot["snapshot_date"]):
        raise ValueError("Review predates the snapshot")
    matrices = snapshot["sota_matrices"]
    if len(matrices) != 7 or matrices.keys() != ledger["protocol_sha256"].keys():
        raise ValueError("Expected seven named benchmark matrices")
    for name, matrix in matrices.items():
        protocol = matrix["protocol_8_elements"]
        if any(not protocol.get(k) for k in PROTOCOL):
            raise ValueError(f"Incomplete protocol: {name}")
        # A changed protocol needs a new reading even if every score is unchanged.
        data = json.dumps(protocol, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        if hashlib.sha256(data.encode()).hexdigest() != ledger["protocol_sha256"][name]:
            raise ValueError(f"Review changed protocol: {name}")

    banned = set(strict_json_loads((ROOT / "scripts/book_manifest.json").read_bytes())["denylisted_arxiv_ids"])
    refs = {}
    covered = set()
    for table in ledger["tables"]:
        path = tuple(table["path"].split("/"))
        source = table["source"]
        paper = ARXIV.fullmatch(source)
        if source not in {COHERE, NANO, QWEN} and (not paper or paper[1] in banned):
            raise ValueError(f"Unknown or unversioned source: {source}")
        fields, columns = table["metrics"], table["columns"]
        if (not fields or not table["rows"] or len(fields) != len(columns)
                or any(not item.strip() for item in [*fields, *columns, table["location"]])):
            raise ValueError(f"Missing column or table locator: {path}")
        rows = matrices
        for part in path:
            if not isinstance(rows, dict) or part not in rows:
                raise ValueError(f"Missing evidence rows: {path}")
            rows = rows[part]
        if not isinstance(rows, list):
            raise ValueError(f"Expected a list at {path}")
        covered.add(path[0])
        for reading in table["rows"]:
            model = reading["model"]
            matches = [(i, row) for i, row in enumerate(rows)
                       if (row.get("model") or row.get("codec") or row.get("name")) == model]
            if len(matches) != 1:
                raise ValueError(f"Missing evidence rows or ambiguous model: {model} at {path}")
            index, row = matches[0]
            # Unexpected metadata can silently change the budget or panel while
            # leaving the score untouched. Check the named assumptions first.
            for field, expected in reading.get("conditions", {}).items():
                if field not in row or type(row[field]) is not type(expected) or row[field] != expected:
                    raise ValueError(f"Review changed condition {field} at {path}: {model}")
            history = reading.get("historical", {})
            if (not reading["label"].strip() or len(reading["values"]) != len(fields)
                    or history.keys() - set(fields)):
                raise ValueError(f"Invalid evidence row: {model}")
            for field, column, observed in zip(fields, columns, reading["values"]):
                key = (*path, str(index), *field.split("/"))
                frozen = history.get(field, observed)
                if key in refs or (field in history and frozen == observed):
                    raise ValueError(f"Duplicate or redundant evidence at {key}")
                if any(value is not None and not _numeric(value) for value in (frozen, observed)):
                    raise ValueError(f"Expected a finite number or null at {key}")
                locator = f"{table['location']} | {reading['label']} | {column}"
                refs[key] = frozen, observed, source, locator
    if covered != matrices.keys():
        raise ValueError("Missing evidence for a matrix")
    return refs


def observations(snapshot, *, ledger=None):
    """Return the audit only after every expected cell has been consumed once."""
    if ledger is None:
        ledger = strict_json_loads(SOURCES.read_bytes())
    refs = _reference_cells(snapshot, ledger)
    records = []

    def walk(value, path, model="", source=""):
        if isinstance(value, dict):
            model = value.get("model") or value.get("codec") or value.get("name") or model
            source = value.get("source") or value.get("arxiv_id") or source
            if path[-1] == "protocol_8_elements":
                return
            if model == "Qwen3-ASR-1.7B" and path[:-1] == ("matrix_1_open_asr_leaderboard", "entries"):
                if value.get("suite") != "legacy_8set" or "rtfx" not in value or value["rtfx"] is not None:
                    raise ValueError("Legacy throughput unavailable")
            for name, item in value.items():
                walk(item, (*path, name), model, source)
        elif isinstance(value, list):
            for i, item in enumerate(value):
                walk(item, (*path, str(i)), model, source)
        elif type(value) in (int, float) or value is None:
            if value is not None and not _numeric(value):
                raise ValueError(path)
            metric = path[-1]
            status = "missing" if value is None else "protocol_only"
            locator = reviewed_metric = checked = ""
            reviewed = None
            note = "Snapshot omits this field's value" if value is None else "No independent table reading"
            if path in refs:
                expected, reviewed, source, locator = refs.pop(path)
                if value != expected:
                    raise ValueError(f"Frozen cell changed at {_pointer(path)}: {value!r} vs {expected!r}")
                checked = ledger["recorded_on"]
                reviewed_metric = metric
                status, note = "table_checked", ""
                if value != reviewed:
                    status = "supplemented" if value is None else "corrected"
                    note = "Use only the cited version and stated conditions"
                    if metric == "pesq_nb":
                        note = "PESQ-NB under Qwen3-TTS Table 4, matching the PESQ-WB evaluation"
                    elif metric == "smooth_tor":
                        note = "81.5% divided by 100 before rounding"
                elif reviewed is None:
                    status, note = "source_missing", "Dash in original table, not zero"
                elif source == QWEN:
                    status, reviewed_metric = "corrected_context", "hf_2026_06_26_avg7_wer_pct"
                    note = "June seven (no TED-LIUM). Never use as an eight-set result or December RTFx pair"
                elif path[1] == "granite_speech_5_0_paper_7set" and metric == "rtfx_h200":
                    status, reviewed_metric = "corrected_context", "rtfx_h100"
                    note = "H100, batch 128. Do not use this timing for the multilingual release"
                elif path[1] == "minimax_multilingual_tts_fish_s2":
                    status, note = "corrected_context", "CV3-Eval, NOT MiniMax Multilingual"
                elif metric in {"seed_en_pesq_wb", "seed_zh_pesq_wb"}:
                    status, reviewed_metric = "corrected_context", metric.removesuffix("_wb")
                    note = "Source says PESQ without a bandwidth suffix"
            records.append([snapshot["snapshot_date"], _pointer(path), model, metric,
                            json.dumps(value), status, source or _pointer((path[0], "protocol_8_elements", "sources")),
                            locator, reviewed_metric, json.dumps(reviewed), checked, note])

    for name, matrix in snapshot["sota_matrices"].items():
        walk(matrix, (name,))
    if refs:
        raise ValueError(f"Missing evidence rows: {list(refs)[:3]}")
    # The snapshot is frozen. New fields (e.g. concurrency or a new test split)
    # must be reviewed before carrying these table locators to another edition.
    body = json.dumps(snapshot["sota_matrices"], ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    if hashlib.sha256(body.encode()).hexdigest() != ledger["matrices_sha256"]:
        raise ValueError("Frozen benchmark configuration or data changed. Review the new edition")
    yield from records


def legacy_asr_points(snapshot=None):
    """Six WER/RTFx pairs from the same Table 3, in frozen model order.

    Keep model as the historical join key. Use label to display the exact
    checkpoint, notably Microsoft Phi 4 Multimodal Instruct.
    """
    if snapshot is None:
        snapshot = strict_json_loads(SNAPSHOT.read_bytes())
    ledger = strict_json_loads(SOURCES.read_bytes())
    # Validate the archive and every row before exposing any source numbers.
    list(observations(snapshot, ledger=ledger))
    matrix = "matrix_1_open_asr_leaderboard"
    source = "https://arxiv.org/html/2510.06961v1"
    tables = [t for t in ledger["tables"] if t["path"] == matrix + "/entries" and t["source"] == source]
    if len(tables) != 1 or not tables[0]["location"].startswith("Table 3,"):
        raise ValueError("Expected one legacy ASR Table 3")
    table = tables[0]
    if table["metrics"] != ["avg_wer_pct", "rtfx"] or table["columns"] != ["Avg.WER(%)", "RTFx"]:
        raise ValueError("Legacy ASR axes differ from the source")
    rows = {r["model"]: r for r in table["rows"]}
    points = []
    for entry in snapshot["sota_matrices"][matrix]["entries"]:
        model = entry["model"]
        if model not in rows:
            continue
        row = rows[model]
        wer, rtfx = row["values"]
        if not (_numeric(wer) and wer >= 0 and _numeric(rtfx) and rtfx > 0):
            raise ValueError(f"Expected a measured pair for {model}")
        points.append(dict(model=model, label=row["label"], avg_wer_pct=wer, rtfx=rtfx,
                           source=source, locator=table["location"]))
    if len(points) != 6 or any(p["model"] in {"Qwen3-ASR-1.7B", "OpenAI Whisper-large-v3-turbo"}
                               for p in points):
        raise ValueError("Legacy ASR Table 3 membership changed")
    return points


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tsv", type=Path, help="Export a per-observation review queue")
    parser.add_argument("--pointer", help="Show a single cell, including its frozen and reviewed values")
    args = parser.parse_args()
    records = list(observations(strict_json_loads(SNAPSHOT.read_bytes())))
    if args.tsv:
        with args.tsv.open("w", encoding="utf-8", newline="") as dest:
            writer = csv.writer(dest, delimiter="\t", lineterminator="\n")
            writer.writerow(FIELDS)
            writer.writerows(records)
    if args.pointer:
        record = next((row for row in records if row[1] == args.pointer), None)
        if record is None:
            parser.error(f"Unknown snapshot pointer: {args.pointer}")
        result = dict(zip(FIELDS, record))
        for field in ("value", "reviewed_value"):
            result[field] = json.loads(result[field])
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        for status, count in sorted(Counter(row[5] for row in records).items()):
            print(status, count)
