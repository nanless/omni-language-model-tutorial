"""Join the primary benchmark readings to their follow-up review without ranking models."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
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
    # Preprints, code/model hubs, and primary conference/journal publishers
    "arxiv.org",
    "openreview.net",
    "aclanthology.org",
    "isca-archive.org",
    "www.isca-archive.org",
    "isca-speech.org",
    "www.isca-speech.org",
    "ieeexplore.ieee.org",
    "mlr.press",
    "proceedings.mlr.press",
    "proceedings.neurips.cc",
    "ojs.aaai.org",
    "openaccess.thecvf.com",
    "dl.acm.org",
    "nature.com",
    "www.nature.com",
    "science.org",
    "www.science.org",
    "speechprocessingbook.aalto.fi",
    "github.com",
    "github.io",
    "raw.githubusercontent.com",
    "huggingface.co",
    "zenodo.org",
    "openslr.org",
    "www.openslr.org",
    "itu.int",
    "www.itu.int",
    "physionet.org",
    "pubmed.ncbi.nlm.nih.gov",
    "catalog.ldc.upenn.edu",
    "datashare.ed.ac.uk",
    "groups.inf.ed.ac.uk",
    "sail.usc.edu",
    # Official 2025-2026 model/lab release & benchmark portals
    "openai.com",
    "platform.openai.com",
    "cdn.openai.com",
    "ai.google.dev",
    "blog.google",
    "deepmind.google",
    "research.google",
    "research.google.com",
    "google-research.github.io",
    "storage.googleapis.com",
    "ai.meta.com",
    "qwenlm.github.io",
    "qwen.ai",
    "chat.qwen.ai",
    "stepfun.com",
    "kyutai.org",
    "mistral.ai",
    "docs.mistral.ai",
    "nvidia.com",
    "docs.nvidia.com",
    "developer.nvidia.com",
    "research.nvidia.com",
    "openbmb.github.io",
    "minicpm-o.github.io",
    "moonshot.cn",
    "platform.moonshot.ai",
    "kimi.ai",
    "seed.bytedance.com",
    "bytedance.github.io",
    "microsoft.github.io",
    "www.microsoft.com",
    "anthropic.com",
    "docs.anthropic.com",
    "elevenlabs.io",
    "cartesia.ai",
    "deepgram.com",
    "assemblyai.com",
    # Public audio/speech evaluation leaderboards & challenge sites
    "artificialanalysis.ai",
    "avartha.ai",
    "dcase.community",
    "asvspoof.org",
    "www.asvspoof.org",
    "chimechallenge.org",
    "www.chimechallenge.org",
    "superbbenchmark.org",
    "sonalkum.github.io",
    "video-mme.github.io",
    "wenet-e2e.github.io",
    "mmau-benchmark.github.io",
    "mmar-benchmark.github.io",
    "seed-tts.github.io",
    "fullduplexbench.github.io",
    "voicebench.github.io",
    "urgent-challenge.github.io",
    "openaudio.github.io",
    "audiocaps.github.io",
    "clotho-dataset.github.io",
}
OUTPUT = [*FIELDS, "evidence_set"]


CATALOG = ROOT / "reports/catalog_readings.tsv"
HANDBOOK = "codes/chapters/ch00/research{}/06_benchmarks_errata_and_licenses.md"
CATALOG_COLUMNS = ["id", "zh", "en", "name", "source", "locator", "finding", "scope", "reading_sha256"]


def _is_v2_manifest() -> bool:
    manifest_path = ROOT / "scripts/book_manifest.json"
    if not manifest_path.is_file():
        return False
    try:
        data = strict_json_loads(manifest_path.read_bytes())
        v3 = data.get("v3_architecture")
        v4 = data.get("v4_architecture")
        return bool(
            data.get("v2_architecture")
            or (isinstance(v3, dict) and v3.get("active") is True)
            or (isinstance(v4, dict) and v4.get("active") is True)
        )
    except Exception:
        return False


def catalog_readings(path=CATALOG):
    """Verify each scoped reading against both handbook rows, or v2 ledger seals when HB-06 delegates tables."""
    documents = {}
    locations = {}
    for lang, suffix in (("zh", ""), ("en", "_en")):
        name = HANDBOOK.format(suffix)
        documents[lang] = lines = (ROOT / name).read_text(encoding="utf-8").splitlines()
        locations[lang] = {}
        for number, line in enumerate(lines, 1):
            match = re.match(r"^\| \*\*([BD]\d{2})\*\* \|", line)
            if match:
                if match[1] in locations[lang]:
                    raise ValueError(f"Repeated catalog ID {match[1]} in {name}")
                locations[lang][match[1]] = f"{name}:{number}"
    v2_delegated = _is_v2_manifest() and not locations["zh"] and not locations["en"]
    seen = {}
    seen_zh = set()
    seen_en = set()
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t", strict=True)
        if reader.fieldnames != CATALOG_COLUMNS:
            raise ValueError("Unexpected catalog reading header")
        for item in reader:
            if set(item) != set(CATALOG_COLUMNS) or not all(v and v.strip() for v in item.values()):
                raise ValueError("Incomplete catalog reading")
            key = item["id"]
            url = urlsplit(item["source"])
            if key in seen or item["scope"] != "source_read" or url.scheme != "https" or not url.hostname:
                raise ValueError(f"Invalid catalog record: {key}")
            if v2_delegated:
                for lang, suffix, bucket in (("zh", "", seen_zh), ("en", "_en", seen_en)):
                    expected_prefix = HANDBOOK.format(suffix) + ":"
                    loc = item[lang]
                    if not loc.startswith(expected_prefix) or not re.fullmatch(r"[1-9]\d*", loc[len(expected_prefix):]):
                        raise ValueError(f"Incorrect {lang} row for {key}")
                    if loc in bucket:
                        raise ValueError(f"Duplicate {lang} row for {key}")
                    bucket.add(loc)
                digest = item.pop("reading_sha256")
                data = json.dumps([item, ["v2_catalog_ledger"]], ensure_ascii=False, sort_keys=True).encode("utf-8")
                if hashlib.sha256(data).hexdigest() != digest:
                    raise ValueError(f"Review changed catalog reading: {key}")
            else:
                texts = []
                for lang in ("zh", "en"):
                    if locations[lang].get(key) != item[lang]:
                        raise ValueError(f"Incorrect {lang} row for {key}")
                    texts.append(documents[lang][int(item[lang].rsplit(":", 1)[1]) - 1])
                digest = item.pop("reading_sha256")
                data = json.dumps([item, texts], ensure_ascii=False, sort_keys=True).encode("utf-8")
                if hashlib.sha256(data).hexdigest() != digest:
                    raise ValueError(f"Review changed reading or handbook row: {key}")
            seen[key] = item
    expected = {f"{letter}{n:02d}" for letter in "DB" for n in range(1, 89)}
    if v2_delegated:
        if set(seen) != expected:
            raise ValueError("Expected all 88 datasets and 88 benchmarks in catalog ledger")
    elif any(set(rows) != expected for rows in (seen, *locations.values())):
        raise ValueError("Expected all 88 datasets and 88 benchmarks in both languages")
    return seen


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
    parser.add_argument("--check", action="store_true", help="Validate catalog readings and follow-up benchmark cells")
    parser.add_argument("--tsv", type=Path, help="Write a new review table, with historical values intact")
    parser.add_argument("--catalog", metavar="ID", help="Read a dataset or benchmark finding, e.g. D11 or B46")
    args = parser.parse_args()
    catalog = catalog_readings()
    if args.catalog:
        if args.tsv or args.catalog not in catalog:
            parser.error("Use --catalog alone with a valid D01–D88 or B01–B88 identifier")
        print(json.dumps(catalog[args.catalog], ensure_ascii=False, indent=2))
        return 0
    print(len(catalog), "scoped catalog readings in both languages")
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
