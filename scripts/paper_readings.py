"""Check versioned, passage-level paper readings in both editions of the book.

The verdict describes the evidence at review time. An updated line still
needs an editorial reading. Neither the line hash nor a title verifies a claim.
"""
from __future__ import annotations

import csv
from hashlib import sha256
import json
from pathlib import Path
import re

TABLE = Path(__file__).resolve().parents[1] / "reports/paper_readings.tsv"
FIELDS = ["zh", "en", "reference", "source", "locator", "claim", "boundary",
          "verdict_at_review", "passage", "reading_sha256"]
VERDICTS = {"supported", "limited", "contradicted", "bibliography"}
SOURCE = re.compile(r"https://arxiv\.org/(?:abs|html|pdf)/(\d{4}\.\d{4,5})(v[1-9]\d*)(?:#[a-zA-Z0-9_.=-]+)?")
LOCATION = re.compile(r"([^:]+):([1-9]\d*)(?:-([1-9]\d*))?")


def record_digest(row, spans):
    record = {key: row[key] for key in FIELDS[:-1]}
    return sha256(json.dumps([record, spans], ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def passages(row, base, documents):
    spans = []
    owners = set()
    for lang in ("zh", "en"):
        match = LOCATION.fullmatch(row[lang])
        if not match or match[1] not in documents:
            raise ValueError(f"{base}: invalid location {row[lang]}")
        (owner, language), lines = documents[match[1]]
        start, end = int(match[2]), int(match[3] or match[2])
        if language != lang or not 1 <= start <= end <= len(lines) or end - start > 8:
            raise ValueError(f"{base}: invalid {lang} passage at {row[lang]}")
        text = "\n".join(lines[start - 1:end])
        if not re.search(r"(?<![.\d])" + re.escape(base) + r"(?!\d)", text):
            raise ValueError(f"{base}: no citation in {row[lang]}")
        spans.append(text)
        owners.add(owner)
    if len(owners) != 1:
        raise ValueError(f"{base}: passages belong to different documents")
    return spans


def load_readings(docs, titles, already_read, path=TABLE):
    """Require one additional reading for every remaining title, without overlap."""
    documents = {name: (key, lines) for key, (name, lines) in docs.items()}
    required = set(titles) - already_read
    readings = {}
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t", strict=True)
        if reader.fieldnames != FIELDS:
            raise ValueError("Unexpected paper reading header")
        for row in reader:
            if set(row) != set(FIELDS) or not all(v and v.strip() for v in row.values()):
                raise ValueError(f"Incomplete paper reading at line {reader.line_num}")
            source = SOURCE.fullmatch(row["source"])
            if not source or row["reference"] != source[1] + source[2]:
                raise ValueError(f"Paper or revision mismatch at {row['reference']}")
            base = source[1]
            if base not in required or base in readings:
                raise ValueError(f"Unknown or duplicate paper reading for {base}")
            if row["verdict_at_review"] not in VERDICTS or row["passage"] not in {"unchanged", "edited"}:
                raise ValueError(f"Invalid scope for {base}")
            if row["reading_sha256"] != record_digest(row, passages(row, base, documents)):
                raise ValueError(f"Review changed source or bilingual text for {base}")
            readings[base] = row
    if required != readings.keys():
        raise ValueError(f"Missing paper readings: {sorted(required - readings.keys())[:5]}")
    return readings
