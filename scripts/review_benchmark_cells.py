"""Join the primary benchmark readings to their follow-up review without ranking models."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from pathlib import Path
import re
import sys
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from codes.chapters.ch00.io_contracts import strict_json_loads
from scripts.benchmark_evidence import FIELDS, SNAPSHOT, observations, _numeric

FOLLOWUP = ROOT / "reports/benchmark_followup.tsv"
COLUMNS = ["pointer", "finding", "source", "locator", "observed", "note"]
NO_NUMBER = {"source_missing", "not_applicable", "not_listed", "metadata", "unmatched"}
NUMBER = {"same_number", "different_number", "nominal", "separate_observation"}
HOSTS = {
    "arxiv.org", "github.com", "huggingface.co", "sonalkum.github.io", "blog.google",
    "kyutai.org", "video-mme.github.io", "avartha.ai", "storage.googleapis.com",
}
OUTPUT = [*FIELDS, "evidence_set"]


def read_followup(path=FOLLOWUP):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t", strict=True)
        if reader.fieldnames != COLUMNS:
            raise ValueError("Unexpected benchmark review header")
        return list(reader)


def merge(primary, followup, forbidden):
    """A second reading may qualify a field. It cannot overwrite a primary reading."""
    rows = {}
    for values in primary:
        row = dict(zip(FIELDS, values, strict=True))
        key = row["pointer"]
        if key in rows:
            raise ValueError(f"Duplicate primary field: {key}")
        row["evidence_set"] = "primary"
        rows[key] = row
    for item in followup:
        if set(item) != set(COLUMNS) or not all(isinstance(v, str) and v.strip() for v in item.values()):
            raise ValueError("Incomplete benchmark source, locator or interpretation")
        key, finding = item["pointer"], item["finding"]
        row = rows.get(key)
        if row is None or row["review"] not in {"missing", "protocol_only"}:
            raise ValueError(f"Duplicate, unknown or already reviewed field: {key}")
        url = urlsplit(item["source"])
        if url.scheme != "https" or url.netloc not in HOSTS or not url.path.strip("/"):
            raise ValueError(f"Unexpected source at {key}")
        if url.hostname == "arxiv.org":
            paper = re.fullmatch(r"/(?:html|pdf|abs)/(\d{4}\.\d{4,5})v[1-9]\d*(?:\.pdf)?", url.path)
            if not paper or paper[1] in forbidden:
                raise ValueError(f"Invalid paper or version at {key}")
        observed = strict_json_loads(item["observed"].encode())
        baseline = strict_json_loads(row["value"].encode())
        if finding in NO_NUMBER:
            if observed is not None:
                raise ValueError(f"Non-null value for {finding}: {key}")
        elif finding in NUMBER and _numeric(observed):
            if baseline is None:
                expected = "separate_observation"
            else:
                expected = "same_number" if observed == baseline else "different_number"
            if finding == "nominal":
                if row["metric"] != "frame_rate_hz" or "FocalCodec" not in row["row"] or observed != 50:
                    raise ValueError(f"Unexpected nominal rate: {key}")
            elif finding != expected:
                raise ValueError(f"Expected {expected} for {key}")
        else:
            raise ValueError(f"Invalid finding or non-finite observation at {key}")
        # Keep the original value and row identifier. The cited source may use
        # another cohort or model revision, even for an identical number.
        row.update(review=finding, source=item["source"], locator=item["locator"],
                   reviewed_value=item["observed"], note=item["note"],
                   checked_on="2026-12-13", evidence_set="followup")
    absent = [k for k, row in rows.items() if row["review"] in {"protocol_only", "missing"}]
    if absent:
        raise ValueError(f"Unassessed snapshot field: {absent[0]}")
    return list(rows.values())


def review():
    manifest = strict_json_loads((ROOT / "scripts/book_manifest.json").read_bytes())
    return merge(observations(strict_json_loads(SNAPSHOT.read_bytes())),
                 read_followup(), set(manifest["denylisted_arxiv_ids"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tsv", type=Path, help="Write a new review table, with historical values intact")
    args = parser.parse_args()
    rows = review()
    if args.tsv:
        with args.tsv.open("x", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=OUTPUT, delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print(len(rows), "fields across", len({row["pointer"].split("/")[2] for row in rows}), "matrices")
    for group in ("primary", "followup"):
        print(group, dict(Counter(r["review"] for r in rows if r["evidence_set"] == group)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
