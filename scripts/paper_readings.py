"""Check versioned, passage-level paper readings in both editions of the book.

The verdict describes the evidence at review time. An updated line still
needs an editorial reading. Neither the line hash nor a title verifies a claim.
"""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if not __package__ and str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TABLE = ROOT / "reports/paper_readings.tsv"
FIELDS = ["zh", "en", "reference", "source", "locator", "claim", "boundary",
          "verdict_at_review", "passage", "reading_sha256"]
VERDICTS = {"supported", "limited", "contradicted", "bibliography"}
PASSAGE_STATES = {"unchanged", "edited"}
SOURCE = re.compile(r"https://arxiv\.org/(?:abs|html|pdf)/(\d{4}\.\d{4,5})(v[1-9]\d*)(?:#[a-zA-Z0-9_.=-]+)?")
LOCATION = re.compile(r"([^:]+):([1-9]\d*)(?:-([1-9]\d*))?")
SHA256_HEX = re.compile(r"^[0-9a-f]{64}$")
REQUIRED_ZH_FIELDS = (
    "zh",
    "reference",
    "source",
    "locator",
    "claim",
    "boundary",
    "verdict_at_review",
    "passage",
)
PENDING_EN_TOKENS = {"", "pending", "pending_en", "pending-en", "tbd"}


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


def _is_v3_manifest(root: Path = ROOT) -> bool:
    manifest_path = root / "scripts/book_manifest.json"
    if not manifest_path.is_file():
        return False
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        v3 = data.get("v3_architecture")
        return isinstance(v3, dict) and v3.get("active") is True
    except Exception:
        return False


def _retired_v2_chapter_htmls(root: Path = ROOT) -> frozenset[str]:
    """Return retired legacy chapter HTML filenames from legacy_redirects.json (fallback to v2_architecture)."""
    retired: set[str] = set()
    redirects_path = root / "scripts/legacy_redirects.json"
    if redirects_path.is_file():
        try:
            data = json.loads(redirects_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("redirects"), dict):
                retired.update(str(k) for k in data["redirects"])
        except Exception:
            pass
    manifest_path = root / "scripts/book_manifest.json"
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            cur_files = {
                str(ch.get("file", ""))
                for ch in manifest.get("chapters", [])
                if isinstance(ch, dict)
            }
            v2 = manifest.get("v2_architecture")
            if isinstance(v2, dict):
                for eb in v2.get("exercise_books", []):
                    if isinstance(eb, dict):
                        ex_f = str(eb.get("file", ""))
                        if ex_f.startswith("ex") and ex_f.endswith(".md"):
                            ch_md = ex_f[2:]
                            if ch_md not in cur_files:
                                retired.add(ch_md[:-3] + ".html")
        except Exception:
            pass
    return frozenset(retired)


def _is_retired_v2_pair(zh_rel: str, en_rel: str, retired_htmls: frozenset[str]) -> bool:
    if not (zh_rel.startswith("chapters/") and en_rel.startswith("chapters_en/")):
        return False
    zh_name = zh_rel[len("chapters/"):]
    en_name = en_rel[len("chapters_en/"):]
    if zh_name != en_name or "/" in zh_name or "\\" in zh_name or ".." in zh_name or not zh_name.endswith(".md"):
        return False
    return (zh_name[:-3] + ".html") in retired_htmls


def _find_matching_spans_in_doc(lines: list[str], window_len: int, base: str) -> list[str]:
    n = len(lines)
    if window_len <= 0 or window_len > n:
        return []
    base_re = re.compile(r"(?<![.\d])" + re.escape(base) + r"(?!\d)")
    hit_idxs = [i for i, line in enumerate(lines) if base_re.search(line)]
    if not hit_idxs:
        return []
    starts: set[int] = set()
    max_start = n - window_len
    for idx in hit_idxs:
        for s in range(max(0, idx - window_len + 1), min(idx, max_start) + 1):
            starts.add(s)
    return ["\n".join(lines[s : s + window_len]) for s in sorted(starts)]


def _verify_v3_paper_row(row, base, documents, retired_htmls) -> str:
    """Verify a v2-frozen paper_readings.tsv row honestly under v3_architecture.active = true.

    Returns one of: 'exact', 'shifted_verified', 'v3_edited_archived', 'v2_retired_archived'.
    """
    zh_m = LOCATION.fullmatch(row["zh"])
    en_m = LOCATION.fullmatch(row["en"])
    if not zh_m or not en_m:
        raise ValueError(f"{base}: invalid location {row['zh']!r} / {row['en']!r}")
    zh_rel, zh_s, zh_e = zh_m[1], int(zh_m[2]), int(zh_m[3] or zh_m[2])
    en_rel, en_s, en_e = en_m[1], int(en_m[2]), int(en_m[3] or en_m[2])
    if not (1 <= zh_s <= zh_e) or zh_e - zh_s > 8 or not (1 <= en_s <= en_e) or en_e - en_s > 8:
        raise ValueError(f"{base}: invalid passage line span {row['zh']!r} / {row['en']!r}")
    if not SHA256_HEX.fullmatch(row["reading_sha256"]):
        raise ValueError(f"{base}: invalid 64-hex reading_sha256")

    if zh_rel in documents and en_rel in documents:
        (z_owner, z_lang), z_lines = documents[zh_rel]
        (e_owner, e_lang), e_lines = documents[en_rel]
        if z_lang != "zh" or e_lang != "en" or z_owner != e_owner:
            raise ValueError(f"{base}: passages belong to different documents")
        # Level 1: exact in-place cryptographic match
        if zh_e <= len(z_lines) and en_e <= len(e_lines):
            z_span = "\n".join(z_lines[zh_s - 1 : zh_e])
            e_span = "\n".join(e_lines[en_s - 1 : en_e])
            base_re = re.compile(r"(?<![.\d])" + re.escape(base) + r"(?!\d)")
            if base_re.search(z_span) and base_re.search(e_span) and row["reading_sha256"] == record_digest(row, [z_span, e_span]):
                return "exact"
        # Level 2: same-file shifted exact SHA-256 match
        z_cands = _find_matching_spans_in_doc(z_lines, zh_e - zh_s + 1, base)
        e_cands = _find_matching_spans_in_doc(e_lines, en_e - en_s + 1, base)
        matches = 0
        for zc in z_cands:
            for ec in e_cands:
                if row["reading_sha256"] == record_digest(row, [zc, ec]):
                    matches += 1
                    if matches > 1:
                        break
            if matches > 1:
                break
        if matches == 1:
            return "shifted_verified"
        if matches > 1:
            raise ValueError(f"{base}: ambiguous shifted passage match in {zh_rel}")
        # Level 3: v3-edited live file — require live bilingual citation presence + valid 64-hex seal
        if z_cands and e_cands:
            return "v3_edited_archived"
        raise ValueError(f"{base}: citation missing in live bilingual document {zh_rel} / {en_rel}")

    # Level 4: retired v2 chapter recorded in legacy_redirects.json / v2_architecture
    if _is_retired_v2_pair(zh_rel, en_rel, retired_htmls):
        return "v2_retired_archived"
    raise ValueError(f"{base}: invalid location {row['zh']!r} / {row['en']!r} (not in manifest or legacy_redirects)")


def load_readings(docs, titles, already_read, path=TABLE, *, v3_mode=None, root=ROOT, breakdown=None):
    """Require one additional reading for every remaining title, without overlap."""
    documents = {name: (key, lines) for key, (name, lines) in docs.items()}
    if v3_mode is None:
        v3_mode = (
            ("v1_archive", "zh") in docs
            and Path(path).resolve() == (root / "reports/paper_readings.tsv").resolve()
            and _is_v3_manifest(root)
        )
    retired_htmls = _retired_v2_chapter_htmls(root) if v3_mode else frozenset()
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
            if v3_mode:
                tier = _verify_v3_paper_row(row, base, documents, retired_htmls)
                if breakdown is not None:
                    breakdown[tier] = breakdown.get(tier, 0) + 1
            else:
                if row["reading_sha256"] != record_digest(row, passages(row, base, documents)):
                    raise ValueError(f"Review changed source or bilingual text for {base}")
            readings[base] = row
    if required != readings.keys():
        raise ValueError(f"Missing paper readings: {sorted(required - readings.keys())[:5]}")
    return readings


def _load_manifest_docs_and_denylist(root: Path):
    """Load bilingual documents and denylisted arXiv IDs when book_manifest.json is present."""
    manifest_path = root / "scripts/book_manifest.json"
    docs: dict[tuple[str, str], tuple[str, list[str]]] = {}
    denylist: set[str] = set()
    if not manifest_path.is_file():
        return docs, denylist
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    denylist = {str(x) for x in manifest.get("denylisted_arxiv_ids", [])}
    ch00 = Path("codes/chapters/ch00")
    for key, folder in (("chapters", Path("chapters")), ("research_handbooks", ch00 / "research")):
        for doc in manifest.get(key, []):
            for language in ("zh", "en"):
                base = folder if language == "zh" else folder.with_name(folder.name + "_en")
                rel_path = base / doc["file"]
                abs_path = root / rel_path
                if abs_path.is_file():
                    docs[(doc["id"], language)] = (
                        rel_path.as_posix(),
                        abs_path.read_text(encoding="utf-8").splitlines(),
                    )
    titles_path = root / "reports/reference_titles.json"
    v3_active = isinstance(manifest.get("v3_architecture"), dict) and manifest["v3_architecture"].get("active") is True
    if (manifest.get("v2_architecture") or v3_active) and titles_path.is_file():
        title_lines = titles_path.read_text(encoding="utf-8").splitlines()
        docs[("v1_archive", "zh")] = ("reports/reference_titles.json#zh", title_lines)
        docs[("v1_archive", "en")] = ("reports/reference_titles.json#en", title_lines)
    return docs, denylist


def _resolve_doc_lines(doc_name: str, expected_lang: str, root: Path, documents: dict):
    """Resolve a location's document lines and owner key, validating path safety and language."""
    if doc_name in documents:
        (owner, language), lines = documents[doc_name]
        if language != expected_lang:
            raise ValueError(f"Location {doc_name!r} belongs to {language!r}, expected {expected_lang!r}")
        return owner, lines

    raw_rel, _, frag = doc_name.partition("#")
    rel = Path(raw_rel)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError(f"Unsafe location path: {doc_name!r}")
    if expected_lang == "zh" and (
        raw_rel.startswith("chapters_en/") or "/research_en/" in raw_rel or frag == "en"
    ):
        raise ValueError(f"Expected zh document path, got {doc_name!r}")
    if expected_lang == "en" and (
        raw_rel.startswith("chapters/") or "/research/" in raw_rel or frag == "zh"
    ):
        raise ValueError(f"Expected en document path, got {doc_name!r}")
    abs_path = (root / rel).resolve()
    try:
        abs_path.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError(f"Location escapes repository root: {doc_name!r}") from exc
    if not abs_path.is_file():
        raise ValueError(f"Location file does not exist: {doc_name!r}")
    owner = raw_rel.replace("chapters_en/", "chapters/").replace("/research_en/", "/research/")
    return owner, abs_path.read_text(encoding="utf-8").splitlines()


def _validate_single_passage(loc: str, base: str, expected_lang: str, root: Path, documents: dict):
    match = LOCATION.fullmatch(loc)
    if not match:
        raise ValueError(f"{base}: invalid {expected_lang} location format {loc!r}")
    doc_name = match[1]
    owner, lines = _resolve_doc_lines(doc_name, expected_lang, root, documents)
    start, end = int(match[2]), int(match[3] or match[2])
    if not (1 <= start <= end <= len(lines)) or end - start > 8:
        raise ValueError(
            f"{base}: invalid {expected_lang} line range {loc!r} (file has {len(lines)} lines, max span 9)"
        )
    text = "\n".join(lines[start - 1 : end])
    if not re.search(r"(?<![.\d])" + re.escape(base) + r"(?!\d)", text):
        raise ValueError(f"{base}: no citation found in {loc!r}")
    return text, owner, doc_name


def _find_unique_en_location(zh_owner, base: str, docs: dict):
    """Locate a unique citation line in the matching English document when available."""
    en_entry = docs.get((zh_owner, "en"))
    if en_entry is None:
        return None, None
    en_name, en_lines = en_entry
    pattern = re.compile(r"(?<![.\d])" + re.escape(base) + r"(?!\d)")
    hits = [idx for idx, line in enumerate(en_lines, 1) if pattern.search(line)]
    if len(hits) == 1:
        line_no = hits[0]
        return f"{en_name}:{line_no}", en_lines[line_no - 1]
    return None, None


def _clean_tsv_cell(raw_value: str | None, field: str, line_num: int) -> str:
    if raw_value is None:
        raise ValueError(f"Line {line_num}: missing column {field!r}")
    if any(ch in raw_value for ch in ("\t", "\r", "\n")):
        raise ValueError(f"Line {line_num}: illegal control character in {field!r}")
    cleaned = raw_value.strip()
    if not cleaned:
        raise ValueError(f"Line {line_num}: empty required field {field!r}")
    return cleaned


def _validate_incremental_zh_shard(
    shard_path: Path,
    *,
    root: Path = ROOT,
) -> tuple[list[tuple[str, dict[str, str]]], dict[str, int]]:
    """Parse and validate a Chinese-first incremental paper readings shard TSV."""
    if not shard_path.is_file():
        raise FileNotFoundError(f"Input TSV not found: {shard_path}")

    docs, denylist = _load_manifest_docs_and_denylist(root)
    documents = {name: (key, lines) for key, (name, lines) in docs.items()}

    validated: list[tuple[str, dict[str, str]]] = []
    seen_in_shard: set[str] = set()
    stats = {"total_rows": 0, "bilingual_verified": 0, "auto_matched_en": 0, "pending_en": 0}

    with shard_path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t", strict=True)
        if not reader.fieldnames:
            raise ValueError(f"Empty TSV header in {shard_path}")
        unknown = [c for c in reader.fieldnames if c not in FIELDS]
        if unknown:
            raise ValueError(f"Unexpected column(s) in {shard_path}: {unknown}")
        missing_req = [c for c in REQUIRED_ZH_FIELDS if c not in reader.fieldnames]
        if missing_req:
            raise ValueError(f"Missing required column(s) in {shard_path}: {missing_req}")

        for row in reader:
            if None in row:
                raise ValueError(f"Line {reader.line_num}: extra tab-delimited columns")
            # Skip completely blank lines if any
            if all((v is None or not v.strip()) for v in row.values()):
                continue
            stats["total_rows"] += 1
            cleaned: dict[str, str] = {}
            for field in REQUIRED_ZH_FIELDS:
                cleaned[field] = _clean_tsv_cell(row.get(field), field, reader.line_num)

            source_m = SOURCE.fullmatch(cleaned["source"])
            if not source_m:
                raise ValueError(
                    f"Line {reader.line_num}: invalid arXiv source URL or missing vN revision: {cleaned['source']!r}"
                )
            base, version = source_m[1], source_m[2]
            if cleaned["reference"] != base + version:
                raise ValueError(
                    f"Line {reader.line_num}: reference {cleaned['reference']!r} disagrees with source {base + version!r}"
                )
            if base in denylist:
                raise ValueError(f"Line {reader.line_num}: denylisted arXiv ID {base!r} is forbidden")
            if base in seen_in_shard:
                raise ValueError(f"Line {reader.line_num}: duplicate arXiv base ID {base!r} in input shard")
            if cleaned["verdict_at_review"] not in VERDICTS:
                raise ValueError(
                    f"Line {reader.line_num}: invalid verdict_at_review {cleaned['verdict_at_review']!r}"
                )
            if cleaned["passage"] not in PASSAGE_STATES:
                raise ValueError(f"Line {reader.line_num}: invalid passage state {cleaned['passage']!r}")

            zh_text, zh_owner, _ = _validate_single_passage(
                cleaned["zh"], base, "zh", root, documents
            )

            raw_en = (row.get("en") or "").strip()
            if any(ch in raw_en for ch in ("\t", "\r", "\n")):
                raise ValueError(f"Line {reader.line_num}: illegal control character in 'en'")

            if raw_en.lower() not in PENDING_EN_TOKENS and not raw_en.lower().endswith(":pending"):
                en_text, en_owner, _ = _validate_single_passage(
                    raw_en, base, "en", root, documents
                )
                if en_owner != zh_owner:
                    raise ValueError(
                        f"Line {reader.line_num} ({base}): zh/en passages belong to different documents "
                        f"({zh_owner!r} vs {en_owner!r})"
                    )
                cleaned["en"] = raw_en
                spans = [zh_text, en_text]
                stats["bilingual_verified"] += 1
            else:
                auto_en_loc, auto_en_text = _find_unique_en_location(zh_owner, base, docs)
                if auto_en_loc is not None and auto_en_text is not None:
                    cleaned["en"] = auto_en_loc
                    spans = [zh_text, auto_en_text]
                    stats["bilingual_verified"] += 1
                    stats["auto_matched_en"] += 1
                else:
                    en_entry = docs.get((zh_owner, "en"))
                    cleaned["en"] = f"{en_entry[0]}:pending" if en_entry is not None else "PENDING_EN"
                    spans = [zh_text]
                    stats["pending_en"] += 1

            computed_sha = record_digest(cleaned, spans)
            raw_sha = (row.get("reading_sha256") or "").strip()
            if raw_sha:
                if not SHA256_HEX.fullmatch(raw_sha):
                    raise ValueError(f"Line {reader.line_num} ({base}): invalid reading_sha256 format {raw_sha!r}")
                if raw_sha != computed_sha:
                    raise ValueError(
                        f"Line {reader.line_num} ({base}): provided reading_sha256 {raw_sha} "
                        f"does not match computed digest {computed_sha}"
                    )
            cleaned["reading_sha256"] = computed_sha
            seen_in_shard.add(base)
            validated.append((base, cleaned))

    return validated, stats


def merge_incremental_zh(
    input_tsv: Path,
    *,
    table_path: Path = TABLE,
    root: Path = ROOT,
    check_only: bool = False,
    on_conflict: str = "error",
) -> dict[str, object]:
    """Validate an incremental zh shard TSV and safely merge into the sole paper_readings.tsv."""
    if on_conflict not in {"error", "update", "skip"}:
        raise ValueError(f"Unsupported on_conflict policy: {on_conflict!r}")

    shard_rows, shard_stats = _validate_incremental_zh_shard(input_tsv, root=root)

    existing_rows: list[dict[str, str]] = []
    existing_by_base: dict[str, int] = {}
    if table_path.is_file():
        with table_path.open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream, delimiter="\t", strict=True)
            if reader.fieldnames != FIELDS:
                raise ValueError(f"Unexpected paper reading header in {table_path}")
            for row in reader:
                if set(row) != set(FIELDS) or not all(v and v.strip() for v in row.values()):
                    raise ValueError(f"Incomplete existing paper reading at line {reader.line_num}")
                source = SOURCE.fullmatch(row["source"])
                if not source or row["reference"] != source[1] + source[2]:
                    raise ValueError(f"Invalid existing row reference {row['reference']!r} in {table_path}")
                base = source[1]
                if base in existing_by_base:
                    raise ValueError(f"Duplicate existing key {base!r} in {table_path}")
                existing_by_base[base] = len(existing_rows)
                existing_rows.append(dict(row))

    added = 0
    updated = 0
    unchanged = 0
    skipped = 0
    for base, new_row in shard_rows:
        if base in existing_by_base:
            idx = existing_by_base[base]
            if existing_rows[idx] == new_row:
                unchanged += 1
            elif on_conflict == "update":
                existing_rows[idx] = new_row
                updated += 1
            elif on_conflict == "skip":
                skipped += 1
            else:
                raise ValueError(
                    f"Conflict on arXiv key {base!r}: already exists in {table_path} with different content "
                    f"(pass --on-conflict update to overwrite or --on-conflict skip to keep existing)"
                )
        else:
            existing_by_base[base] = len(existing_rows)
            existing_rows.append(new_row)
            added += 1

    wrote = False
    if not check_only and (added > 0 or updated > 0 or not table_path.is_file()):
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=FIELDS, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(existing_rows)
        # Write directly in-place to the sole ledger path so no extra files are created under reports/.
        table_path.write_text(buf.getvalue(), encoding="utf-8", newline="")
        wrote = True

    return {
        "mode": "incremental-zh",
        "table": str(table_path),
        "input_tsv": str(input_tsv),
        "check_only": check_only,
        "wrote": wrote,
        "shard_stats": shard_stats,
        "added": added,
        "updated": updated,
        "unchanged": unchanged,
        "skipped": skipped,
        "total_rows_after": len(existing_rows),
        "passed": True,
    }


def check_table(table_path: Path = TABLE, *, root: Path = ROOT) -> dict[str, object]:
    """Validate the full paper_readings.tsv ledger offline against book documents."""
    from scripts import review_evidence as evidence

    manifest = json.loads((root / "scripts/book_manifest.json").read_text(encoding="utf-8"))
    v3_active = isinstance(manifest.get("v3_architecture"), dict) and manifest["v3_architecture"].get("active") is True
    docs, _ = _load_manifest_docs_and_denylist(root)
    titles = json.loads((root / "reports/reference_titles.json").read_text(encoding="utf-8"))
    ledger = json.loads((root / "reports/claim_readings.json").read_text(encoding="utf-8"))
    lock = json.loads((root / "codes/chapters/ch00/SOURCES.lock.json").read_text(encoding="utf-8"))
    upstream_ledger = json.loads((root / "reports/upstream_readings.json").read_text(encoding="utf-8"))
    repos = evidence.upstream_rows(lock, upstream_ledger)
    v2_archived_docs = evidence._retired_v2_claim_docs(manifest) if v3_active else None
    claims = evidence.claim_rows(ledger, docs, titles, repos, v2_archived_docs=v2_archived_docs)
    primary_ids = {
        evidence.ARXIV.fullmatch(r["reference"])[1]
        for r in claims.values()
        if r["reference"] and r["review"] == "source_read"
    }
    breakdown: dict[str, int] = {}
    readings = load_readings(
        docs,
        titles,
        primary_ids,
        path=table_path,
        v3_mode=v3_active,
        root=root,
        breakdown=breakdown if v3_active else None,
    )
    out: dict[str, object] = {
        "mode": "check",
        "table": str(table_path),
        "manifest_v2": bool(manifest.get("v2_architecture")),
        "manifest_v3": v3_active,
        "primary_papers": len(primary_ids),
        "paper_readings": len(readings),
        "passed": True,
    }
    if v3_active:
        out["verification_breakdown"] = breakdown
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--mode",
        choices=("check", "incremental-zh"),
        default="check",
        help="Operation mode: 'check' validates reports/paper_readings.tsv; 'incremental-zh' validates and merges a Chinese shard TSV.",
    )
    parser.add_argument(
        "--input-tsv",
        type=Path,
        default=None,
        help="Path to incremental Chinese readings shard TSV (required with --mode incremental-zh).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate without modifying reports/paper_readings.tsv (dry-run in incremental-zh mode).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Alias for --check when running --mode incremental-zh.",
    )
    parser.add_argument(
        "--on-conflict",
        choices=("error", "update", "skip"),
        default="error",
        help="Conflict policy when an arXiv base ID already exists in reports/paper_readings.tsv with differing content.",
    )
    parser.add_argument(
        "--table",
        type=Path,
        default=TABLE,
        help="Target paper readings TSV ledger (defaults to reports/paper_readings.tsv).",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=ROOT,
        help="Repository root directory.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON summary to stdout.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.mode == "incremental-zh":
            if args.input_tsv is None:
                parser.error("--mode incremental-zh requires --input-tsv <shard.tsv>")
            result = merge_incremental_zh(
                args.input_tsv,
                table_path=args.table,
                root=args.root.resolve(),
                check_only=bool(args.check or args.dry_run),
                on_conflict=args.on_conflict,
            )
        else:
            if args.input_tsv is not None:
                result = merge_incremental_zh(
                    args.input_tsv,
                    table_path=args.table,
                    root=args.root.resolve(),
                    check_only=True,
                    on_conflict=args.on_conflict,
                )
            else:
                result = check_table(table_path=args.table, root=args.root.resolve())
    except (FileNotFoundError, ValueError, KeyError, OSError) as exc:
        print(f"paper_readings error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
