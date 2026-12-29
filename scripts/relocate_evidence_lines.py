#!/usr/bin/env python3
"""Cryptographic evidence line relocator for omni-language-model-tutorial.

Checks (--check), previews (--dry-run), or atomically relocates (--apply)
line numbers and reading_sha256 seals across the three report-cited ledgers:

1. reports/paper_readings.tsv   (validated by scripts/paper_readings.py)
2. reports/catalog_readings.tsv (D01-D88 / B01-B88 in HB-06 research handbooks)
3. reports/claim_readings.json  (schema: 2, body-context & text_sha256 verified)

Fail-closed design:
- Never re-hashes modified cited passage text or altered metadata.
- Never guesses when a passage or claim matches >= 2 locations (ambiguous).
- Never modifies disk if any record in any selected ledger fails validation.
- Preserves POSIX file permissions (0o644), rejects root/symlink traversal,
  closes NamedTemporaryFile handles BEFORE os.replace (Windows WinError 32 safe),
  flushes + fsyncs, rolls back multi-file batches on error, and re-verifies post-write.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass, field
import hashlib
import io
import json
import os
from pathlib import Path
import re
import stat
import sys
import tempfile
from typing import Any, Sequence
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]

PAPER_LEDGER_REL = "reports/paper_readings.tsv"
CATALOG_LEDGER_REL = "reports/catalog_readings.tsv"
CLAIM_LEDGER_REL = "reports/claim_readings.json"
MANIFEST_REL = "scripts/book_manifest.json"
REFERENCE_TITLES_REL = "reports/reference_titles.json"

CATALOG_ZH_REL = "codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md"
CATALOG_EN_REL = "codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md"

PAPER_FIELDS: list[str] = [
    "zh",
    "en",
    "reference",
    "source",
    "locator",
    "claim",
    "boundary",
    "verdict_at_review",
    "passage",
    "reading_sha256",
]

CATALOG_COLUMNS: list[str] = [
    "id",
    "zh",
    "en",
    "name",
    "source",
    "locator",
    "finding",
    "scope",
    "reading_sha256",
]

VERDICTS = frozenset({"supported", "limited", "contradicted", "bibliography"})
PASSAGE_SCOPES = frozenset({"unchanged", "edited"})
CLAIM_REVIEWS = frozenset({"source_read", "prior_reading", "pending", "exercise_assumption"})
ALL_LEDGERS = ("paper", "catalog", "claim")
MAX_AMBIGUOUS_PREVIEW = 5

SHA256_HEX_RE = re.compile(r"[0-9a-f]{64}")
SOURCE_RE = re.compile(
    r"https://arxiv\.org/(?:abs|html|pdf)/(\d{4}\.\d{4,5})(v[1-9]\d*)(?:#[a-zA-Z0-9_.=-]+)?"
)
ARXIV_RE = re.compile(r"(?<![\d.])(\d{2}(?:0[1-9]|1[0-2])\.\d{4,5})(v[1-9]\d*)?(?!\d|v\d)")
LOCATION_RE = re.compile(r"([^:]+):([1-9]\d*)(?:-([1-9]\d*))?")
CATALOG_ROW_RE = re.compile(r"^\| \*\*([BD]\d{2})\*\* \|")

EXPECTED_CATALOG_IDS = frozenset(
    {f"D{i:02d}" for i in range(1, 89)} | {f"B{i:02d}" for i in range(1, 89)}
)


class RelocationError(Exception):
    """Raised when a ledger cannot be safely validated or relocated."""


@dataclass
class RelocationChange:
    ledger: str
    item_id: str
    old_zh: str
    new_zh: str
    old_en: str
    new_en: str
    old_sha256: str = ""
    new_sha256: str = ""


@dataclass
class ValidationIssue:
    ledger: str
    item_id: str
    kind: str  # "missing_or_modified" | "ambiguous" | "schema" | "io" | "duplicate"
    message: str


@dataclass
class PlannedLedgerWrite:
    ledger: str
    rel_path: str
    target_path: Path
    content: bytes
    old_bytes: bytes


@dataclass
class LedgerResult:
    ledger: str
    path: str
    status: str  # "ok" | "needs_relocation" | "relocated" | "error"
    total_count: int = 0
    relocated_count: int = 0
    unchanged_count: int = 0
    changes: list[RelocationChange] = field(default_factory=list)
    errors: list[ValidationIssue] = field(default_factory=list)


@dataclass
class RelocationReport:
    mode: str
    root: str
    status: str  # "ok" | "needs_relocation" | "relocated" | "error"
    ledgers: dict[str, LedgerResult] = field(default_factory=dict)
    relocated_count: int = 0
    unchanged_count: int = 0
    changes: list[RelocationChange] = field(default_factory=list)
    errors: list[ValidationIssue] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "root": self.root,
            "status": self.status,
            "ledgers": {k: asdict(v) for k, v in self.ledgers.items()},
            "relocated_count": self.relocated_count,
            "unchanged_count": self.unchanged_count,
            "changes": [asdict(c) for c in self.changes],
            "errors": [asdict(e) for e in self.errors],
        }


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_text(text: str) -> str:
    return _sha256_bytes(text.encode("utf-8"))


def _resolve_under_root(root: Path, rel_path: str) -> Path:
    """Resolve a relative repository path and block traversal or symlink escapes outside root."""
    if not rel_path or "\\" in rel_path or "\x00" in rel_path:
        raise ValueError(f"invalid repository-relative path: {rel_path!r}")
    rel_obj = Path(rel_path)
    if rel_obj.is_absolute() or ".." in rel_obj.parts:
        raise ValueError(f"path traversal not permitted: {rel_path!r}")
    root_resolved = root.resolve()
    candidate = root_resolved / rel_obj
    resolved = candidate.resolve()
    if not resolved.is_relative_to(root_resolved):
        raise ValueError(f"resolved path escapes repository root: {rel_path!r}")
    return candidate


def _validate_backup_suffix(backup_suffix: str) -> None:
    if (
        not isinstance(backup_suffix, str)
        or not backup_suffix.strip()
        or backup_suffix != backup_suffix.strip()
        or any(ch in backup_suffix for ch in ("/", "\\", "\x00"))
    ):
        raise ValueError(
            f"invalid --backup-suffix {backup_suffix!r}: must be a non-empty filename suffix without path separators"
        )


def strict_json_loads(raw: str | bytes) -> Any:
    """Parse JSON while rejecting duplicate keys, NaN, and Infinity."""
    text = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else raw

    def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj: dict[str, Any] = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError(f"duplicate JSON object key: {key!r}")
            obj[key] = value
        return obj

    def _reject_constant(token: str) -> Any:
        raise ValueError(f"non-standard JSON constant not allowed: {token}")

    return json.loads(
        text,
        object_pairs_hook=_no_duplicate_keys,
        parse_constant=_reject_constant,
    )


def paper_record_digest(row: dict[str, str], spans: list[str]) -> str:
    """Exact digest matching scripts/paper_readings.py:record_digest."""
    record = {key: row[key] for key in PAPER_FIELDS[:-1]}
    payload = json.dumps([record, spans], ensure_ascii=False, sort_keys=True)
    return _sha256_text(payload)


def catalog_record_digest(row: dict[str, str], lines: list[str]) -> str:
    """Exact digest matching scripts/review_benchmark_cells.py:catalog_readings."""
    record = {key: row[key] for key in CATALOG_COLUMNS[:-1]}
    payload = json.dumps([record, lines], ensure_ascii=False, sort_keys=True)
    return _sha256_text(payload)


def claim_record_digest(row: dict[str, Any]) -> str:
    """Exact digest matching scripts/review_evidence.py:reading_digest."""
    payload = {
        k: v
        for k, v in row.items()
        if k not in ("reading_sha256", "locations", "recorded_on")
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return _sha256_text(encoded)


def _read_lines(path: Path, cache: dict[Path, list[str]]) -> list[str]:
    """Read UTF-8 lines normalizing LF and CRLF identically to Python splitlines().

    Rejects UTF-8 BOM and bare CR inside lines so line indexing never silently drifts.
    """
    if path not in cache:
        raw = path.read_bytes()
        if raw.startswith(b"\xef\xbb\xbf"):
            raise ValueError(f"UTF-8 BOM not permitted in tracked Markdown source: {path}")
        normalized = raw.replace(b"\r\n", b"\n")
        if b"\r" in normalized:
            raise ValueError(f"Bare CR (\\r) line ending not permitted in Markdown source: {path}")
        cache[path] = normalized.decode("utf-8").splitlines()
    return cache[path]


def _parse_location(value: str) -> tuple[str, int, int, bool]:
    m = LOCATION_RE.fullmatch(value)
    if not m:
        raise ValueError(f"invalid location format: {value!r}")
    rel_path = m.group(1)
    start = int(m.group(2))
    has_hyphen = m.group(3) is not None
    end = int(m.group(3)) if has_hyphen else start
    if start < 1 or end < start:
        raise ValueError(f"invalid line range: {value!r}")
    return rel_path, start, end, has_hyphen


def _format_location(rel_path: str, start: int, end: int, keep_hyphen: bool = False) -> str:
    if start == end and not keep_hyphen:
        return f"{rel_path}:{start}"
    return f"{rel_path}:{start}-{end}"


def _validate_no_tsv_control_chars(value: str, *, field_name: str) -> None:
    if any(ch in value for ch in ("\t", "\n", "\r", "\x00")):
        raise ValueError(f"forbidden control character in TSV field {field_name!r}: {value!r}")


def _serialize_tsv(fieldnames: list[str], rows: list[dict[str, str]]) -> bytes:
    buf = io.StringIO()
    writer = csv.DictWriter(
        buf,
        fieldnames=fieldnames,
        delimiter="\t",
        lineterminator="\n",
    )
    writer.writeheader()
    for row in rows:
        cleaned: dict[str, str] = {}
        for k in fieldnames:
            val = str(row[k])
            _validate_no_tsv_control_chars(val, field_name=k)
            cleaned[k] = val
        writer.writerow(cleaned)
    return buf.getvalue().encode("utf-8")


def _serialize_json(data: Any) -> bytes:
    return (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def _is_v2_manifest(root: Path) -> bool:
    try:
        manifest_path = _resolve_under_root(root, MANIFEST_REL)
    except ValueError:
        return False
    if not manifest_path.is_file():
        return False
    try:
        data = strict_json_loads(manifest_path.read_bytes())
        v3 = data.get("v3_architecture")
        return bool(data.get("v2_architecture") or (isinstance(v3, dict) and v3.get("active") is True))
    except Exception:
        return False


def _is_v3_manifest(root: Path) -> bool:
    try:
        manifest_path = _resolve_under_root(root, MANIFEST_REL)
    except ValueError:
        return False
    if not manifest_path.is_file():
        return False
    try:
        data = strict_json_loads(manifest_path.read_bytes())
        v3 = data.get("v3_architecture")
        return isinstance(v3, dict) and v3.get("active") is True
    except Exception:
        return False


def _retired_v2_chapter_htmls(root: Path) -> frozenset[str]:
    retired: set[str] = set()
    try:
        redirects_path = _resolve_under_root(root, "scripts/legacy_redirects.json")
        if redirects_path.is_file():
            data = strict_json_loads(redirects_path.read_bytes())
            if isinstance(data, dict) and isinstance(data.get("redirects"), dict):
                retired.update(str(k) for k in data["redirects"])
    except Exception:
        pass
    try:
        manifest_path = _resolve_under_root(root, MANIFEST_REL)
        if manifest_path.is_file():
            manifest = strict_json_loads(manifest_path.read_bytes())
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


def _is_retired_v2_chapter_pair(zh_rel: str, en_rel: str, retired_htmls: frozenset[str]) -> bool:
    if not (zh_rel.startswith("chapters/") and en_rel.startswith("chapters_en/")):
        return False
    zh_name = zh_rel[len("chapters/"):]
    en_name = en_rel[len("chapters_en/"):]
    if zh_name != en_name or "/" in zh_name or "\\" in zh_name or ".." in zh_name or not zh_name.endswith(".md"):
        return False
    return (zh_name[:-3] + ".html") in retired_htmls


def _retired_v2_claim_docs(root: Path) -> frozenset[str]:
    if not _is_v3_manifest(root):
        return frozenset()
    try:
        manifest_path = _resolve_under_root(root, MANIFEST_REL)
        manifest = strict_json_loads(manifest_path.read_bytes())
    except Exception:
        return frozenset()
    v2 = manifest.get("v2_architecture")
    if not isinstance(v2, dict):
        return frozenset()
    current_files = {
        str(ch["id"]): str(ch["file"])
        for ch in manifest.get("chapters", [])
        if isinstance(ch, dict) and "id" in ch and "file" in ch
    }
    retired: set[str] = set()
    for eb in v2.get("exercise_books", []):
        if not isinstance(eb, dict):
            continue
        cid = str(eb.get("chapter_id") or "")
        ex_file = str(eb.get("file") or "")
        if not cid or not ex_file.startswith("ex"):
            continue
        if current_files.get(cid) != ex_file[2:]:
            retired.add(cid)
    return frozenset(retired)


def _load_manifest_maps(
    root: Path,
) -> tuple[dict[str, tuple[str, str]], dict[tuple[str, str], str]]:
    """Return (rel_path -> (doc_id, lang), (doc_id, lang) -> rel_path)."""
    manifest_path = _resolve_under_root(root, MANIFEST_REL)
    if not manifest_path.is_file():
        raise RelocationError(f"missing manifest: {manifest_path}")
    data = strict_json_loads(manifest_path.read_bytes())
    if not isinstance(data, dict):
        raise RelocationError(f"invalid manifest root object: {manifest_path}")

    by_path: dict[str, tuple[str, str]] = {}
    by_doc: dict[tuple[str, str], str] = {}

    def _register_group(entries: Any, zh_prefix: str, en_prefix: str) -> None:
        if entries is None:
            return
        if not isinstance(entries, list):
            raise RelocationError(f"manifest group must be a list under {manifest_path}")
        for entry in entries:
            if not isinstance(entry, dict) or "id" not in entry:
                raise RelocationError(f"manifest entry missing id: {entry!r}")
            owner = str(entry["id"])
            if "file" in entry:
                filename = str(entry["file"])
                zh_rel = f"{zh_prefix}/{filename}"
                en_rel = f"{en_prefix}/{filename}"
            elif "zh" in entry and "en" in entry:
                zh_rel = str(entry["zh"])
                en_rel = str(entry["en"])
            else:
                raise RelocationError(f"manifest entry missing file/zh/en: {entry!r}")
            _resolve_under_root(root, zh_rel)
            _resolve_under_root(root, en_rel)
            by_path[zh_rel] = (owner, "zh")
            by_path[en_rel] = (owner, "en")
            by_doc[(owner, "zh")] = zh_rel
            by_doc[(owner, "en")] = en_rel

    _register_group(data.get("chapters"), "chapters", "chapters_en")
    _register_group(
        data.get("research_handbooks"),
        "codes/chapters/ch00/research",
        "codes/chapters/ch00/research_en",
    )
    return by_path, by_doc


@dataclass
class NormalizedRenameMap:
    zh_path_targets: dict[str, list[str]] = field(default_factory=dict)
    en_path_targets: dict[str, list[str]] = field(default_factory=dict)
    doc_id_targets: dict[str, list[str]] = field(default_factory=dict)


def _ordered_manifest_doc_ids(manifest_by_doc: dict[tuple[str, str], str]) -> list[str]:
    seen: list[str] = []
    for doc_id, lang in manifest_by_doc:
        if lang == "zh" and (doc_id, "en") in manifest_by_doc and doc_id not in seen:
            seen.append(doc_id)
    return seen


def _is_symmetric_old_bilingual_pair(zh_rel: str, en_rel: str) -> bool:
    for zh_p, en_p in (
        ("chapters/", "chapters_en/"),
        ("codes/chapters/ch00/research/", "codes/chapters/ch00/research_en/"),
    ):
        if zh_rel.startswith(zh_p) and en_rel.startswith(en_p):
            return zh_rel[len(zh_p):] == en_rel[len(en_p):] and "/" not in zh_rel[len(zh_p):]
    return False


def _normalize_rename_map(
    raw_map: Any,
    *,
    root: Path,
    manifest_by_path: dict[str, tuple[str, str]],
    manifest_by_doc: dict[tuple[str, str], str],
) -> NormalizedRenameMap:
    if not isinstance(raw_map, dict):
        raise ValueError("rename_map root must be a JSON object")
    norm = NormalizedRenameMap()

    by_filename: dict[str, tuple[str, str, str]] = {}
    for doc_id in _ordered_manifest_doc_ids(manifest_by_doc):
        zh_rel = manifest_by_doc[(doc_id, "zh")]
        en_rel = manifest_by_doc[(doc_id, "en")]
        fname = Path(zh_rel).name
        if fname not in by_filename:
            by_filename[fname] = (doc_id, zh_rel, en_rel)

    def _as_target_list(val: Any, key_ctx: str) -> list[str]:
        if isinstance(val, str):
            items = [val]
        elif isinstance(val, list) and val and all(isinstance(x, str) for x in val):
            items = list(val)
        else:
            raise ValueError(f"rename_map[{key_ctx!r}] must be a non-empty string or list of strings")
        out: list[str] = []
        for item in items:
            if not item or item != item.strip() or ":" in item:
                raise ValueError(f"invalid target {item!r} in rename_map[{key_ctx!r}]")
            _validate_no_tsv_control_chars(item, field_name=f"rename_map[{key_ctx}]")
            if item not in out:
                out.append(item)
        return out

    def _add_path_rule(src_rel: str, targets: list[str]) -> None:
        if not src_rel or src_rel != src_rel.strip() or ":" in src_rel:
            raise ValueError(f"invalid source path in rename_map: {src_rel!r}")
        _validate_no_tsv_control_chars(src_rel, field_name="rename_map.path_key")
        _resolve_under_root(root, src_rel)
        langs: set[str] = set()
        resolved_targets: list[str] = []
        for t in targets:
            _resolve_under_root(root, t)
            meta = manifest_by_path.get(t)
            if meta is None:
                raise ValueError(f"rename_map target path {t!r} is not registered in book_manifest.json")
            langs.add(meta[1])
            resolved_targets.append(t)
        if len(langs) != 1:
            raise ValueError(f"rename_map[{src_rel!r}] mixes zh and en target paths: {targets!r}")
        lang = next(iter(langs))
        if lang == "zh":
            if src_rel.startswith("chapters_en/") or src_rel.startswith("codes/chapters/ch00/research_en/"):
                raise ValueError(f"rename_map[{src_rel!r}] maps an EN path to ZH target(s)")
            norm.zh_path_targets[src_rel] = resolved_targets
        else:
            if src_rel.startswith("chapters/") or src_rel.startswith("codes/chapters/ch00/research/"):
                raise ValueError(f"rename_map[{src_rel!r}] maps a ZH path to EN target(s)")
            norm.en_path_targets[src_rel] = resolved_targets

    def _add_file_rule(src_file: str, targets: list[str]) -> None:
        if not src_file or src_file != src_file.strip() or "/" in src_file or "\\" in src_file or ":" in src_file or not src_file.endswith(".md") or ".." in src_file:
            raise ValueError(f"invalid bare Markdown filename in rename_map: {src_file!r}")
        _validate_no_tsv_control_chars(src_file, field_name="rename_map.file_key")
        zh_targs: list[str] = []
        en_targs: list[str] = []
        is_research_group: set[bool] = set()
        for t in targets:
            if "/" in t or not t.endswith(".md"):
                raise ValueError(f"bare filename rule {src_file!r} requires bare .md targets, got {t!r}")
            hit = by_filename.get(t)
            if hit is None:
                raise ValueError(f"rename_map target filename {t!r} is not registered in book_manifest.json")
            _, z_rel, e_rel = hit
            is_research_group.add(z_rel.startswith("codes/chapters/ch00/research/"))
            zh_targs.append(z_rel)
            en_targs.append(e_rel)
        if len(is_research_group) != 1:
            raise ValueError(f"rename_map[{src_file!r}] mixes chapter and research handbook targets")
        in_research = next(iter(is_research_group))
        src_zh = f"codes/chapters/ch00/research/{src_file}" if in_research else f"chapters/{src_file}"
        src_en = f"codes/chapters/ch00/research_en/{src_file}" if in_research else f"chapters_en/{src_file}"
        _resolve_under_root(root, src_zh)
        _resolve_under_root(root, src_en)
        norm.zh_path_targets[src_zh] = zh_targs
        norm.en_path_targets[src_en] = en_targs

    def _add_doc_rule(src_doc: str, targets: list[str]) -> None:
        if not src_doc or src_doc != src_doc.strip() or "/" in src_doc or "\\" in src_doc or ":" in src_doc or src_doc.endswith(".md"):
            raise ValueError(f"invalid document id in rename_map: {src_doc!r}")
        _validate_no_tsv_control_chars(src_doc, field_name="rename_map.doc_key")
        valid_docs: list[str] = []
        for t in targets:
            if (t, "zh") not in manifest_by_doc or (t, "en") not in manifest_by_doc:
                raise ValueError(f"rename_map target document id {t!r} is not registered in book_manifest.json")
            valid_docs.append(t)
        norm.doc_id_targets[src_doc] = valid_docs

    structured_keys = {"paths", "files", "documents"}
    if raw_map and set(raw_map).issubset(structured_keys) and any(isinstance(raw_map[k], dict) for k in raw_map):
        for sect in raw_map:
            if not isinstance(raw_map[sect], dict):
                raise ValueError(f"rename_map.{sect} must be a JSON object")
        for k, v in raw_map.get("paths", {}).items():
            _add_path_rule(k, _as_target_list(v, f"paths.{k}"))
        for k, v in raw_map.get("files", {}).items():
            _add_file_rule(k, _as_target_list(v, f"files.{k}"))
        for k, v in raw_map.get("documents", {}).items():
            _add_doc_rule(k, _as_target_list(v, f"documents.{k}"))
    else:
        for k, v in raw_map.items():
            if k in structured_keys and isinstance(v, dict):
                raise ValueError(
                    f"cannot mix structured section {k!r} with flat keys in rename_map"
                )
            tlist = _as_target_list(v, k)
            if "/" in k:
                _add_path_rule(k, tlist)
            elif k.endswith(".md"):
                _add_file_rule(k, tlist)
            else:
                _add_doc_rule(k, tlist)

    return norm


def load_rename_map_file(rename_map_path: Path) -> Any:
    if not rename_map_path.is_file():
        raise ValueError(f"missing --rename-map file: {rename_map_path}")
    return strict_json_loads(rename_map_path.read_bytes())


def _find_base_windows(
    lines: list[str], window_len: int, base_re: re.Pattern[str]
) -> list[tuple[int, int, str]]:
    """Return all (start_1idx, end_1idx, span_text) windows of length window_len matching base_re."""
    n = len(lines)
    if window_len <= 0 or window_len > n:
        return []
    matching_line_idxs = [i for i, line in enumerate(lines) if base_re.search(line)]
    if not matching_line_idxs:
        return []
    candidate_starts: set[int] = set()
    max_start = n - window_len
    for idx in matching_line_idxs:
        lo = max(0, idx - window_len + 1)
        hi = min(idx, max_start)
        for s in range(lo, hi + 1):
            candidate_starts.add(s)
    windows: list[tuple[int, int, str]] = []
    for s in sorted(candidate_starts):
        e = s + window_len
        text = "\n".join(lines[s:e])
        if base_re.search(text):
            windows.append((s + 1, e, text))
    return windows


def _plan_paper_ledger(
    root: Path,
    line_cache: dict[Path, list[str]],
    *,
    rename_map_raw: Any = None,
    cross_file: bool = False,
    mode: str = "check",
) -> tuple[LedgerResult, PlannedLedgerWrite | None]:
    result = LedgerResult(ledger="paper", path=PAPER_LEDGER_REL, status="ok")
    try:
        ledger_path = _resolve_under_root(root, PAPER_LEDGER_REL)
    except ValueError as exc:
        result.status = "error"
        result.errors.append(ValidationIssue("paper", PAPER_LEDGER_REL, "io", str(exc)))
        return result, None

    if not ledger_path.is_file():
        result.status = "error"
        result.errors.append(
            ValidationIssue("paper", PAPER_LEDGER_REL, "io", f"missing ledger file: {ledger_path}")
        )
        return result, None

    try:
        manifest_by_path, manifest_by_doc = _load_manifest_maps(root)
        rmap = (
            _normalize_rename_map(
                rename_map_raw,
                root=root,
                manifest_by_path=manifest_by_path,
                manifest_by_doc=manifest_by_doc,
            )
            if rename_map_raw is not None
            else None
        )
    except (RelocationError, ValueError, OSError) as exc:
        result.status = "error"
        result.errors.append(ValidationIssue("paper", MANIFEST_REL, "schema", str(exc)))
        return result, None
    ordered_docs = _ordered_manifest_doc_ids(manifest_by_doc)
    is_v2 = _is_v2_manifest(root)
    is_v3 = _is_v3_manifest(root)
    retired_htmls = _retired_v2_chapter_htmls(root) if is_v3 else frozenset()

    try:
        raw_bytes = ledger_path.read_bytes()
    except OSError as exc:
        result.status = "error"
        result.errors.append(ValidationIssue("paper", PAPER_LEDGER_REL, "io", str(exc)))
        return result, None

    try:
        raw_text = raw_bytes.decode("utf-8")
        reader = csv.DictReader(io.StringIO(raw_text, newline=""), delimiter="\t", strict=True)
        if reader.fieldnames != PAPER_FIELDS:
            raise ValueError(
                f"unexpected paper_readings.tsv header: {reader.fieldnames!r} != {PAPER_FIELDS!r}"
            )
        rows = list(reader)
    except (UnicodeDecodeError, csv.Error, ValueError) as exc:
        result.status = "error"
        result.errors.append(ValidationIssue("paper", PAPER_LEDGER_REL, "schema", str(exc)))
        return result, None

    result.total_count = len(rows)
    seen_bases: dict[str, str] = {}
    new_rows: list[dict[str, str]] = []

    for row_idx, row in enumerate(rows, start=2):
        ref = row.get("reference") or f"row:{row_idx}"
        if (
            set(row) != set(PAPER_FIELDS)
            or None in row
            or not all(isinstance(v, str) and v.strip() for v in row.values())
        ):
            result.errors.append(
                ValidationIssue("paper", ref, "schema", f"incomplete paper reading at line {row_idx}")
            )
            continue

        old_sha = row["reading_sha256"]
        if not SHA256_HEX_RE.fullmatch(old_sha):
            result.errors.append(
                ValidationIssue("paper", ref, "schema", f"invalid 64-hex reading_sha256 on {ref}")
            )
            continue

        src_match = SOURCE_RE.fullmatch(row["source"])
        if not src_match or row["reference"] != src_match.group(1) + src_match.group(2):
            result.errors.append(
                ValidationIssue(
                    "paper",
                    ref,
                    "schema",
                    f"paper or revision mismatch at {row['reference']!r} vs {row['source']!r}",
                )
            )
            continue
        base_id = src_match.group(1)

        if base_id in seen_bases:
            result.errors.append(
                ValidationIssue(
                    "paper",
                    ref,
                    "duplicate",
                    f"duplicate arXiv base {base_id} (also in {seen_bases[base_id]})",
                )
            )
            continue
        seen_bases[base_id] = ref

        if row["verdict_at_review"] not in VERDICTS or row["passage"] not in PASSAGE_SCOPES:
            result.errors.append(
                ValidationIssue(
                    "paper",
                    ref,
                    "schema",
                    f"invalid verdict/scope for {base_id}: {row['verdict_at_review']!r}/{row['passage']!r}",
                )
            )
            continue

        try:
            zh_rel, zh_s, zh_e, zh_hyphen = _parse_location(row["zh"])
            en_rel, en_s, en_e, en_hyphen = _parse_location(row["en"])
        except ValueError as exc:
            result.errors.append(ValidationIssue("paper", ref, "schema", str(exc)))
            continue

        len_zh = zh_e - zh_s + 1
        len_en = en_e - en_s + 1
        if len_zh > 9 or len_en > 9:
            result.errors.append(
                ValidationIssue(
                    "paper",
                    ref,
                    "schema",
                    f"span exceeds max 9 lines (end - start <= 8): zh={row['zh']}, en={row['en']}",
                )
            )
            continue

        try:
            _validate_no_tsv_control_chars(zh_rel, field_name="zh")
            _validate_no_tsv_control_chars(en_rel, field_name="en")
            _resolve_under_root(root, zh_rel.split("#", 1)[0] if is_v2 and zh_rel == f"{REFERENCE_TITLES_REL}#zh" else zh_rel)
            _resolve_under_root(root, en_rel.split("#", 1)[0] if is_v2 and en_rel == f"{REFERENCE_TITLES_REL}#en" else en_rel)
        except ValueError as exc:
            result.errors.append(ValidationIssue("paper", ref, "io", str(exc)))
            continue

        if is_v2 and zh_rel == f"{REFERENCE_TITLES_REL}#zh" and en_rel == f"{REFERENCE_TITLES_REL}#en":
            titles_path = _resolve_under_root(root, REFERENCE_TITLES_REL)
            if not titles_path.is_file():
                result.errors.append(ValidationIssue("paper", ref, "io", f"missing {REFERENCE_TITLES_REL}"))
                continue
            try:
                title_lines = _read_lines(titles_path, line_cache)
            except (UnicodeDecodeError, ValueError, OSError) as exc:
                result.errors.append(ValidationIssue("paper", ref, "io", str(exc)))
                continue
            base_re = re.compile(r"(?<![.\d])" + re.escape(base_id) + r"(?!\d)")
            z_cands = _find_base_windows(title_lines, len_zh, base_re)
            e_cands = _find_base_windows(title_lines, len_en, base_re)
            arch_matches = [
                (z_c, e_c)
                for z_c in z_cands
                for e_c in e_cands
                if paper_record_digest(row, [z_c[2], e_c[2]]) == old_sha
            ]
            if len(arch_matches) != 1:
                result.errors.append(
                    ValidationIssue(
                        "paper",
                        ref,
                        "missing_or_modified" if not arch_matches else "ambiguous",
                        f"archived paper {ref} digest/location check failed ({len(arch_matches)} match(es))",
                    )
                )
                continue
            (nz_s, nz_e, nz_text), (ne_s, ne_e, ne_text) = arch_matches[0]
            new_zh = _format_location(zh_rel, nz_s, nz_e, zh_hyphen)
            new_en = _format_location(en_rel, ne_s, ne_e, en_hyphen)
            if new_zh == row["zh"] and new_en == row["en"]:
                result.unchanged_count += 1
                new_rows.append(dict(row))
            else:
                new_row = dict(row)
                new_row["zh"] = new_zh
                new_row["en"] = new_en
                new_sha = paper_record_digest(new_row, [nz_text, ne_text])
                new_row["reading_sha256"] = new_sha
                new_rows.append(new_row)
                result.relocated_count += 1
                result.changes.append(
                    RelocationChange(
                        ledger="paper",
                        item_id=ref,
                        old_zh=row["zh"],
                        new_zh=new_zh,
                        old_en=row["en"],
                        new_en=new_en,
                        old_sha256=old_sha,
                        new_sha256=new_sha,
                    )
                )
            continue

        zh_mapped = rmap.zh_path_targets.get(zh_rel) if rmap is not None else None
        en_mapped = rmap.en_path_targets.get(en_rel) if rmap is not None else None
        if (zh_mapped is not None) != (en_mapped is not None):
            result.errors.append(
                ValidationIssue(
                    "paper",
                    ref,
                    "schema",
                    f"asymmetric rename_map coverage for {ref}: zh_mapped={zh_mapped is not None}, en_mapped={en_mapped is not None}",
                )
            )
            continue

        candidate_pairs: list[tuple[str, str]] = []
        if zh_mapped is not None and en_mapped is not None:
            zh_doc_ids = [manifest_by_path[p][0] for p in zh_mapped]
            en_doc_ids = [manifest_by_path[p][0] for p in en_mapped]
            if set(zh_doc_ids) != set(en_doc_ids):
                result.errors.append(
                    ValidationIssue(
                        "paper",
                        ref,
                        "schema",
                        f"rename_map zh/en targets point to different document sets for {ref}: {zh_doc_ids} vs {en_doc_ids}",
                    )
                )
                continue
            for did in zh_doc_ids:
                candidate_pairs.append((manifest_by_doc[(did, "zh")], manifest_by_doc[(did, "en")]))
        elif cross_file:
            zh_meta = manifest_by_path.get(zh_rel)
            en_meta = manifest_by_path.get(en_rel)
            if zh_meta is not None and en_meta is not None:
                if zh_meta[1] != "zh" or en_meta[1] != "en" or zh_meta[0] != en_meta[0]:
                    result.errors.append(
                        ValidationIssue(
                            "paper",
                            ref,
                            "schema",
                            f"passages belong to different documents: {zh_rel!r} vs {en_rel!r}",
                        )
                    )
                    continue
            elif not _is_symmetric_old_bilingual_pair(zh_rel, en_rel):
                result.errors.append(
                    ValidationIssue(
                        "paper",
                        ref,
                        "schema",
                        f"non-symmetric bilingual paths in cross-file relocation: zh={zh_rel!r}, en={en_rel!r}",
                    )
                )
                continue
            src_is_research = zh_rel.startswith("codes/chapters/ch00/research/")
            for did in ordered_docs:
                cz = manifest_by_doc[(did, "zh")]
                if cz.startswith("codes/chapters/ch00/research/") == src_is_research:
                    candidate_pairs.append((cz, manifest_by_doc[(did, "en")]))
        else:
            zh_meta = manifest_by_path.get(zh_rel)
            en_meta = manifest_by_path.get(en_rel)
            if (
                is_v3
                and zh_meta is None
                and en_meta is None
                and _is_retired_v2_chapter_pair(zh_rel, en_rel, retired_htmls)
            ):
                result.unchanged_count += 1
                new_rows.append(dict(row))
                continue
            if zh_meta is None or zh_meta[1] != "zh":
                result.errors.append(
                    ValidationIssue("paper", ref, "schema", f"zh path not in manifest: {zh_rel!r}")
                )
                continue
            if en_meta is None or en_meta[1] != "en":
                result.errors.append(
                    ValidationIssue("paper", ref, "schema", f"en path not in manifest: {en_rel!r}")
                )
                continue
            if zh_meta[0] != en_meta[0]:
                result.errors.append(
                    ValidationIssue(
                        "paper",
                        ref,
                        "schema",
                        f"passages belong to different documents: {zh_meta[0]!r} vs {en_meta[0]!r}",
                    )
                )
                continue
            candidate_pairs.append((zh_rel, en_rel))

        base_re = re.compile(r"(?<![.\d])" + re.escape(base_id) + r"(?!\d)")
        matches: list[tuple[str, str, tuple[int, int, str], tuple[int, int, str]]] = []
        total_zh_cands = 0
        total_en_cands = 0
        pair_io_failed = False

        for cand_zh_rel, cand_en_rel in candidate_pairs:
            try:
                zh_path = _resolve_under_root(root, cand_zh_rel)
                en_path = _resolve_under_root(root, cand_en_rel)
            except ValueError as exc:
                result.errors.append(ValidationIssue("paper", ref, "io", str(exc)))
                pair_io_failed = True
                break
            if not zh_path.is_file() or not en_path.is_file():
                result.errors.append(
                    ValidationIssue("paper", ref, "io", f"missing document: zh={cand_zh_rel}, en={cand_en_rel}")
                )
                pair_io_failed = True
                break
            try:
                zh_lines = _read_lines(zh_path, line_cache)
                en_lines = _read_lines(en_path, line_cache)
            except (UnicodeDecodeError, ValueError, OSError) as exc:
                result.errors.append(ValidationIssue("paper", ref, "io", str(exc)))
                pair_io_failed = True
                break

            zh_cands = _find_base_windows(zh_lines, len_zh, base_re)
            en_cands = _find_base_windows(en_lines, len_en, base_re)
            total_zh_cands += len(zh_cands)
            total_en_cands += len(en_cands)
            for z_cand in zh_cands:
                for e_cand in en_cands:
                    if paper_record_digest(row, [z_cand[2], e_cand[2]]) == old_sha:
                        matches.append((cand_zh_rel, cand_en_rel, z_cand, e_cand))
                        if len(matches) > MAX_AMBIGUOUS_PREVIEW:
                            break
                if len(matches) > MAX_AMBIGUOUS_PREVIEW:
                    break
            if len(matches) > MAX_AMBIGUOUS_PREVIEW:
                break

        if pair_io_failed:
            continue

        if len(matches) == 0:
            if (
                is_v3
                and rmap is None
                and not cross_file
                and total_zh_cands > 0
                and total_en_cands > 0
            ):
                # v2-frozen passage whose live v3 host document was edited while keeping bilingual citations
                result.unchanged_count += 1
                new_rows.append(dict(row))
                continue
            result.errors.append(
                ValidationIssue(
                    "paper",
                    ref,
                    "missing_or_modified",
                    f"no passage pair matches reading_sha256 for {ref} "
                    f"(old zh={row['zh']}, en={row['en']}; candidate windows zh={total_zh_cands}, en={total_en_cands})",
                )
            )
            continue

        if len(matches) >= 2:
            shown = matches[:MAX_AMBIGUOUS_PREVIEW]
            pairs_str = ", ".join(
                f"({_format_location(mz_rel, z[0], z[1], zh_hyphen)}, "
                f"{_format_location(me_rel, e[0], e[1], en_hyphen)})"
                for mz_rel, me_rel, z, e in shown
            )
            if len(matches) > MAX_AMBIGUOUS_PREVIEW:
                pairs_str += ", ..."
            result.errors.append(
                ValidationIssue(
                    "paper",
                    ref,
                    "ambiguous",
                    f"ambiguous location for {ref}: multiple identical passage matches: {pairs_str}",
                )
            )
            continue

        matched_zh_rel, matched_en_rel, (nz_s, nz_e, nz_text), (ne_s, ne_e, ne_text) = matches[0]
        new_zh = _format_location(matched_zh_rel, nz_s, nz_e, zh_hyphen)
        new_en = _format_location(matched_en_rel, ne_s, ne_e, en_hyphen)

        if new_zh == row["zh"] and new_en == row["en"]:
            result.unchanged_count += 1
            new_rows.append(dict(row))
        elif is_v3 and mode == "check" and rmap is None and not cross_file:
            # Cryptographically verified unique passage in live v3 file; frozen v2 ledger check stays read-only.
            result.unchanged_count += 1
            new_rows.append(dict(row))
        else:
            new_row = dict(row)
            new_row["zh"] = new_zh
            new_row["en"] = new_en
            new_sha = paper_record_digest(new_row, [nz_text, ne_text])
            new_row["reading_sha256"] = new_sha
            new_rows.append(new_row)
            result.relocated_count += 1
            result.changes.append(
                RelocationChange(
                    ledger="paper",
                    item_id=ref,
                    old_zh=row["zh"],
                    new_zh=new_zh,
                    old_en=row["en"],
                    new_en=new_en,
                    old_sha256=old_sha,
                    new_sha256=new_sha,
                )
            )

    if result.errors:
        result.status = "error"
        return result, None

    if result.relocated_count > 0:
        result.status = "needs_relocation"
        planned = PlannedLedgerWrite(
            ledger="paper",
            rel_path=PAPER_LEDGER_REL,
            target_path=ledger_path,
            content=_serialize_tsv(PAPER_FIELDS, new_rows),
            old_bytes=raw_bytes,
        )
        return result, planned

    return result, None


def _scan_catalog_rows(
    lines: list[str], rel_path: str
) -> tuple[dict[str, tuple[int, str]], list[ValidationIssue]]:
    """Index ^\\| \\*\\*([BD]\\d{2})\\*\\* \\| rows, failing closed on duplicates."""
    found: dict[str, tuple[int, str]] = {}
    issues: list[ValidationIssue] = []
    for lineno, line in enumerate(lines, start=1):
        m = CATALOG_ROW_RE.match(line)
        if not m:
            continue
        cid = m.group(1)
        if cid in found:
            issues.append(
                ValidationIssue(
                    "catalog",
                    cid,
                    "ambiguous",
                    f"repeated catalog ID {cid} in {rel_path} at lines {found[cid][0]} and {lineno}",
                )
            )
            continue
        found[cid] = (lineno, line)
    return found, issues


def _plan_catalog_ledger(
    root: Path,
    line_cache: dict[Path, list[str]],
    *,
    rename_map_raw: Any = None,
    cross_file: bool = False,
) -> tuple[LedgerResult, PlannedLedgerWrite | None]:
    result = LedgerResult(ledger="catalog", path=CATALOG_LEDGER_REL, status="ok")
    catalog_zh_rel = CATALOG_ZH_REL
    catalog_en_rel = CATALOG_EN_REL
    rmap: NormalizedRenameMap | None = None
    try:
        manifest_path_chk = _resolve_under_root(root, MANIFEST_REL)
        if manifest_path_chk.is_file():
            m_by_path, m_by_doc = _load_manifest_maps(root)
            if ("hb06", "zh") in m_by_doc and ("hb06", "en") in m_by_doc:
                catalog_zh_rel = m_by_doc[("hb06", "zh")]
                catalog_en_rel = m_by_doc[("hb06", "en")]
            if rename_map_raw is not None:
                rmap = _normalize_rename_map(
                    rename_map_raw,
                    root=root,
                    manifest_by_path=m_by_path,
                    manifest_by_doc=m_by_doc,
                )
        ledger_path = _resolve_under_root(root, CATALOG_LEDGER_REL)
        zh_path = _resolve_under_root(root, catalog_zh_rel)
        en_path = _resolve_under_root(root, catalog_en_rel)
    except (RelocationError, ValueError, OSError) as exc:
        result.status = "error"
        result.errors.append(ValidationIssue("catalog", CATALOG_LEDGER_REL, "schema", str(exc)))
        return result, None

    if not ledger_path.is_file():
        result.status = "error"
        result.errors.append(
            ValidationIssue("catalog", CATALOG_LEDGER_REL, "io", f"missing ledger file: {ledger_path}")
        )
        return result, None

    if not zh_path.is_file() or not en_path.is_file():
        result.status = "error"
        result.errors.append(
            ValidationIssue(
                "catalog",
                CATALOG_LEDGER_REL,
                "io",
                f"missing HB-06 handbook file: zh={catalog_zh_rel} en={catalog_en_rel}",
            )
        )
        return result, None

    try:
        zh_lines = _read_lines(zh_path, line_cache)
        en_lines = _read_lines(en_path, line_cache)
    except (UnicodeDecodeError, ValueError, OSError) as exc:
        result.status = "error"
        result.errors.append(ValidationIssue("catalog", CATALOG_LEDGER_REL, "io", str(exc)))
        return result, None

    zh_index, zh_issues = _scan_catalog_rows(zh_lines, catalog_zh_rel)
    en_index, en_issues = _scan_catalog_rows(en_lines, catalog_en_rel)
    result.errors.extend(zh_issues)
    result.errors.extend(en_issues)
    if result.errors:
        result.status = "error"
        return result, None

    v2_delegated = _is_v2_manifest(root) and not zh_index and not en_index

    try:
        raw_bytes = ledger_path.read_bytes()
    except OSError as exc:
        result.status = "error"
        result.errors.append(ValidationIssue("catalog", CATALOG_LEDGER_REL, "io", str(exc)))
        return result, None

    try:
        raw_text = raw_bytes.decode("utf-8")
        reader = csv.DictReader(io.StringIO(raw_text, newline=""), delimiter="\t", strict=True)
        if reader.fieldnames != CATALOG_COLUMNS:
            raise ValueError(
                f"unexpected catalog_readings.tsv header: {reader.fieldnames!r} != {CATALOG_COLUMNS!r}"
            )
        rows = list(reader)
    except (UnicodeDecodeError, csv.Error, ValueError) as exc:
        result.status = "error"
        result.errors.append(ValidationIssue("catalog", CATALOG_LEDGER_REL, "schema", str(exc)))
        return result, None

    result.total_count = len(rows)
    seen_ids: set[str] = set()
    seen_zh_locs: set[str] = set()
    seen_en_locs: set[str] = set()
    new_rows: list[dict[str, str]] = []

    for row_idx, row in enumerate(rows, start=2):
        cid = row.get("id") or f"row:{row_idx}"
        if (
            set(row) != set(CATALOG_COLUMNS)
            or None in row
            or not all(isinstance(v, str) and v.strip() for v in row.values())
        ):
            result.errors.append(
                ValidationIssue("catalog", cid, "schema", f"incomplete catalog row at line {row_idx}")
            )
            continue

        if cid not in EXPECTED_CATALOG_IDS:
            result.errors.append(
                ValidationIssue("catalog", cid, "schema", f"unexpected catalog ID {cid!r}")
            )
            continue

        if cid in seen_ids:
            result.errors.append(
                ValidationIssue("catalog", cid, "duplicate", f"duplicate catalog ID in TSV: {cid}")
            )
            continue
        seen_ids.add(cid)

        old_sha = row["reading_sha256"]
        if not SHA256_HEX_RE.fullmatch(old_sha):
            result.errors.append(
                ValidationIssue("catalog", cid, "schema", f"invalid 64-hex reading_sha256 on {cid}")
            )
            continue

        try:
            zh_rel, zh_s, zh_e, zh_hy = _parse_location(row["zh"])
            en_rel, en_s, en_e, en_hy = _parse_location(row["en"])
            _validate_no_tsv_control_chars(zh_rel, field_name="zh")
            _validate_no_tsv_control_chars(en_rel, field_name="en")
            _resolve_under_root(root, zh_rel)
            _resolve_under_root(root, en_rel)
            allowed_zh = {catalog_zh_rel}
            allowed_en = {catalog_en_rel}
            if rmap is not None and (zh_rel in rmap.zh_path_targets or en_rel in rmap.en_path_targets):
                if rmap.zh_path_targets.get(zh_rel) == [catalog_zh_rel] and rmap.en_path_targets.get(en_rel) == [catalog_en_rel]:
                    allowed_zh.add(zh_rel)
                    allowed_en.add(en_rel)
            elif cross_file and _is_symmetric_old_bilingual_pair(zh_rel, en_rel) and zh_rel.startswith("codes/chapters/ch00/research/"):
                allowed_zh.add(zh_rel)
                allowed_en.add(en_rel)
            if (
                zh_rel not in allowed_zh
                or en_rel not in allowed_en
                or zh_hy
                or en_hy
                or zh_s != zh_e
                or en_s != en_e
            ):
                raise ValueError(f"catalog locations must pin single lines in HB-06: {row['zh']}, {row['en']}")
        except ValueError as exc:
            result.errors.append(ValidationIssue("catalog", cid, "schema", str(exc)))
            continue

        url = urlsplit(row["source"])
        if row["scope"] != "source_read" or url.scheme != "https" or not url.hostname:
            result.errors.append(
                ValidationIssue("catalog", cid, "schema", f"invalid scope/source URL on {cid}")
            )
            continue

        if v2_delegated:
            if row["zh"] in seen_zh_locs or row["en"] in seen_en_locs:
                result.errors.append(
                    ValidationIssue("catalog", cid, "duplicate", f"duplicate zh/en locator on {cid}")
                )
                continue
            seen_zh_locs.add(row["zh"])
            seen_en_locs.add(row["en"])
            if catalog_record_digest(row, ["v2_catalog_ledger"]) != old_sha:
                result.errors.append(
                    ValidationIssue(
                        "catalog",
                        cid,
                        "missing_or_modified",
                        f"v2 catalog digest mismatch for {cid}",
                    )
                )
                continue
            result.unchanged_count += 1
            new_rows.append(dict(row))
            continue

        if cid not in zh_index or cid not in en_index:
            result.errors.append(
                ValidationIssue(
                    "catalog",
                    cid,
                    "missing_or_modified",
                    f"catalog ID {cid} missing from HB-06 (zh={cid in zh_index}, en={cid in en_index})",
                )
            )
            continue

        zh_lineno, zh_line = zh_index[cid]
        en_lineno, en_line = en_index[cid]
        if catalog_record_digest(row, [zh_line, en_line]) != old_sha:
            result.errors.append(
                ValidationIssue(
                    "catalog",
                    cid,
                    "missing_or_modified",
                    f"digest mismatch for catalog row {cid} (table row or reading metadata changed)",
                )
            )
            continue

        new_zh = f"{catalog_zh_rel}:{zh_lineno}"
        new_en = f"{catalog_en_rel}:{en_lineno}"
        if new_zh == row["zh"] and new_en == row["en"]:
            result.unchanged_count += 1
            new_rows.append(dict(row))
        else:
            new_row = dict(row)
            new_row["zh"] = new_zh
            new_row["en"] = new_en
            new_sha = catalog_record_digest(new_row, [zh_line, en_line])
            new_row["reading_sha256"] = new_sha
            new_rows.append(new_row)
            result.relocated_count += 1
            result.changes.append(
                RelocationChange(
                    ledger="catalog",
                    item_id=cid,
                    old_zh=row["zh"],
                    new_zh=new_zh,
                    old_en=row["en"],
                    new_en=new_en,
                    old_sha256=old_sha,
                    new_sha256=new_sha,
                )
            )

    if not result.errors:
        if v2_delegated:
            if seen_ids != EXPECTED_CATALOG_IDS:
                result.errors.append(
                    ValidationIssue(
                        "catalog",
                        CATALOG_LEDGER_REL,
                        "schema",
                        "expected all 88 datasets (D01-D88) and 88 benchmarks (B01-B88) in catalog ledger",
                    )
                )
        elif seen_ids != EXPECTED_CATALOG_IDS or set(zh_index) != EXPECTED_CATALOG_IDS or set(en_index) != EXPECTED_CATALOG_IDS:
            result.errors.append(
                ValidationIssue(
                    "catalog",
                    CATALOG_LEDGER_REL,
                    "schema",
                    "expected all 88 datasets (D01-D88) and 88 benchmarks (B01-B88) in TSV and both handbooks",
                )
            )

    if result.errors:
        result.status = "error"
        return result, None

    if result.relocated_count > 0:
        result.status = "needs_relocation"
        planned = PlannedLedgerWrite(
            ledger="catalog",
            rel_path=CATALOG_LEDGER_REL,
            target_path=ledger_path,
            content=_serialize_tsv(CATALOG_COLUMNS, new_rows),
            old_bytes=raw_bytes,
        )
        return result, planned

    return result, None


def _line_contexts(doc_id: str, lines: list[str]):
    """Exact line-context state machine matching scripts/review_evidence.py:line_contexts."""
    context, fence = "body", None
    for number, line in enumerate(lines, 1):
        if fence:
            if re.fullmatch(r" {0,3}" + fence + r"\s*", line):
                fence = None
            yield number, line, "code"
            continue
        marker = re.match(r" {0,3}([~\x60])\1{2,}", line)
        if marker:
            fence = marker[1] + "{%d,}" % len(marker[0].strip())
            yield number, line, "code"
            continue
        if line.startswith("## "):
            if doc_id == "hb06" and line.startswith("## 4."):
                context = "errata"
            elif re.search(r"参考文献|延伸阅读|参考资料|\breferences\b|further reading", line, re.I):
                context = "reading_list"
            else:
                context = "body"
        elif doc_id == "appendix_b" and line.startswith("### "):
            context = "reading_list" if bool(re.match(r"^### \d+\.2\.5 ", line)) else "body"
        yield number, line, context


def _terms_match(
    line: str,
    terms: list[str],
    patterns: list[re.Pattern[str]],
    ordered: bool,
) -> bool:
    if not all(t in line for t in terms):
        return False
    offset = 0
    for pattern in patterns:
        match = pattern.search(line, offset)
        if not match:
            return False
        if ordered:
            offset = match.end()
    return True


def _plan_claim_ledger(
    root: Path,
    line_cache: dict[Path, list[str]],
    *,
    rename_map_raw: Any = None,
    cross_file: bool = False,
) -> tuple[LedgerResult, PlannedLedgerWrite | None]:
    result = LedgerResult(ledger="claim", path=CLAIM_LEDGER_REL, status="ok")
    try:
        ledger_path = _resolve_under_root(root, CLAIM_LEDGER_REL)
    except ValueError as exc:
        result.status = "error"
        result.errors.append(ValidationIssue("claim", CLAIM_LEDGER_REL, "io", str(exc)))
        return result, None

    if not ledger_path.is_file():
        result.status = "error"
        result.errors.append(
            ValidationIssue("claim", CLAIM_LEDGER_REL, "io", f"missing ledger file: {ledger_path}")
        )
        return result, None

    try:
        manifest_by_path, manifest_by_doc = _load_manifest_maps(root)
        rmap = (
            _normalize_rename_map(
                rename_map_raw,
                root=root,
                manifest_by_path=manifest_by_path,
                manifest_by_doc=manifest_by_doc,
            )
            if rename_map_raw is not None
            else None
        )
    except (RelocationError, ValueError, OSError) as exc:
        result.status = "error"
        result.errors.append(ValidationIssue("claim", MANIFEST_REL, "schema", str(exc)))
        return result, None
    if (
        rmap is not None
        and (rmap.zh_path_targets or rmap.en_path_targets)
        and not rmap.doc_id_targets
        and not cross_file
    ):
        result.status = "error"
        result.errors.append(
            ValidationIssue(
                "claim",
                CLAIM_LEDGER_REL,
                "schema",
                "rename_map specifies file/path renames without 'documents' mapping for claim_readings.json; "
                "include a 'documents' section or pass --cross-file",
            )
        )
        return result, None
    ordered_docs = _ordered_manifest_doc_ids(manifest_by_doc)
    is_v2 = _is_v2_manifest(root)
    is_v3 = _is_v3_manifest(root)
    retired_v2_docs = _retired_v2_claim_docs(root) if is_v3 else frozenset()

    try:
        raw_bytes = ledger_path.read_bytes()
    except OSError as exc:
        result.status = "error"
        result.errors.append(ValidationIssue("claim", CLAIM_LEDGER_REL, "io", str(exc)))
        return result, None

    try:
        ledger = strict_json_loads(raw_bytes)
        if not isinstance(ledger, dict) or ledger.get("schema") != 2:
            raise ValueError("expected claim_readings.json with schema == 2")
        claims_list = ledger.get("claims")
        if not isinstance(claims_list, list) or not claims_list:
            raise ValueError("claim_readings.json must contain a non-empty 'claims' list")
    except (UnicodeDecodeError, ValueError) as exc:
        result.status = "error"
        result.errors.append(ValidationIssue("claim", CLAIM_LEDGER_REL, "schema", str(exc)))
        return result, None

    titles: dict[str, str] | None = None
    try:
        titles_path = _resolve_under_root(root, REFERENCE_TITLES_REL)
    except ValueError as exc:
        result.status = "error"
        result.errors.append(ValidationIssue("claim", REFERENCE_TITLES_REL, "io", str(exc)))
        return result, None

    if titles_path.exists():
        try:
            loaded_titles = strict_json_loads(titles_path.read_bytes())
            if not isinstance(loaded_titles, dict):
                raise ValueError("reference_titles.json root must be a JSON object")
            titles = loaded_titles
        except (UnicodeDecodeError, ValueError, OSError) as exc:
            result.status = "error"
            result.errors.append(ValidationIssue("claim", REFERENCE_TITLES_REL, "schema", str(exc)))
            return result, None

    result.total_count = len(claims_list)
    seen_ids: set[str] = set()
    body_cache: dict[str, list[tuple[int, str]]] = {}
    new_claims: list[dict[str, Any]] = []

    for idx, row in enumerate(claims_list, start=1):
        if not isinstance(row, dict):
            result.errors.append(
                ValidationIssue("claim", f"claim:{idx}", "schema", "claim entry must be an object")
            )
            continue
        cid = str(row.get("id") or "").strip()
        if not cid or cid in seen_ids:
            result.errors.append(
                ValidationIssue("claim", cid or f"claim:{idx}", "duplicate", f"missing or duplicate claim id: {cid!r}")
            )
            continue
        seen_ids.add(cid)

        doc_id = str(row.get("document") or "").strip()
        if not doc_id or any(ch in doc_id for ch in ("\t", "\n", "\r", "\x00", "/", "\\")):
            result.errors.append(
                ValidationIssue("claim", cid, "schema", f"unknown claim document id: {doc_id!r}")
            )
            continue

        mapped_docs = rmap.doc_id_targets.get(doc_id) if rmap is not None else None
        if mapped_docs is not None:
            cand_doc_ids = list(mapped_docs)
        elif cross_file:
            src_is_hb = (
                manifest_by_doc[(doc_id, "zh")].startswith("codes/chapters/ch00/research/")
                if (doc_id, "zh") in manifest_by_doc
                else doc_id.startswith("hb")
            )
            cand_doc_ids = [
                d for d in ordered_docs
                if manifest_by_doc[(d, "zh")].startswith("codes/chapters/ch00/research/") == src_is_hb
            ]
        else:
            if (doc_id, "zh") not in manifest_by_doc or (doc_id, "en") not in manifest_by_doc:
                result.errors.append(
                    ValidationIssue("claim", cid, "schema", f"unknown claim document id: {doc_id!r}")
                )
                continue
            cand_doc_ids = [doc_id]

        if row.get("review") not in CLAIM_REVIEWS:
            result.errors.append(
                ValidationIssue("claim", cid, "schema", f"invalid review status: {row.get('review')!r}")
            )
            continue

        terms = row.get("same_line")
        if not isinstance(terms, list) or not terms or not all(isinstance(t, str) and t.strip() for t in terms):
            result.errors.append(
                ValidationIssue("claim", cid, "schema", f"invalid same_line token list on {cid}")
            )
            continue

        ordered = row.get("ordered", False)
        if not isinstance(ordered, bool):
            result.errors.append(
                ValidationIssue("claim", cid, "schema", f"ordered flag must be boolean on {cid}")
            )
            continue

        digests = row.get("text_sha256")
        if (
            not isinstance(digests, dict)
            or set(digests) != {"zh", "en"}
            or not all(isinstance(digests[k], str) and SHA256_HEX_RE.fullmatch(digests[k]) for k in ("zh", "en"))
        ):
            result.errors.append(
                ValidationIssue("claim", cid, "schema", f"invalid bilingual text_sha256 dict on {cid}")
            )
            continue

        old_rsha = row.get("reading_sha256")
        if not isinstance(old_rsha, str) or not SHA256_HEX_RE.fullmatch(old_rsha):
            result.errors.append(
                ValidationIssue("claim", cid, "schema", f"invalid 64-hex reading_sha256 on {cid}")
            )
            continue

        if old_rsha != claim_record_digest(row):
            result.errors.append(
                ValidationIssue("claim", cid, "missing_or_modified", f"claim reading_sha256 mismatch on {cid}")
            )
            continue

        ref_match = None
        if row.get("reference"):
            ref_match = ARXIV_RE.fullmatch(str(row["reference"]))
            if not ref_match or (titles is not None and ref_match.group(1) not in titles):
                result.errors.append(
                    ValidationIssue("claim", cid, "schema", f"invalid arXiv reference on {cid}: {row.get('reference')!r}")
                )
                continue

        if (is_v2 and row.get("edition") == "v1_archived") or (
            is_v3 and rmap is None and not cross_file and doc_id in retired_v2_docs
        ):
            for lang in ("zh", "en"):
                rel_path = manifest_by_doc[(doc_id, lang)]
                try:
                    doc_path = _resolve_under_root(root, rel_path)
                except ValueError as exc:
                    result.errors.append(ValidationIssue("claim", cid, "io", str(exc)))
                    break
                if not doc_path.is_file():
                    result.errors.append(
                        ValidationIssue("claim", cid, "io", f"missing claim document {rel_path}")
                    )
                    break
            else:
                result.unchanged_count += 1
                new_claims.append(dict(row))
            continue

        patterns = [
            re.compile(
                (r"(?<![\d.\-−])" if t[0].isdigit() else "")
                + re.escape(t)
                + (r"(?!\d|\.\d)" if t[-1].isdigit() else "")
            )
            for t in terms
        ]

        resolved_locs: dict[str, str] = {}
        matched_doc_id = doc_id
        claim_ok = True

        if len(cand_doc_ids) == 1 and cand_doc_ids[0] == doc_id:
            for lang in ("zh", "en"):
                rel_path = manifest_by_doc[(doc_id, lang)]
                try:
                    doc_path = _resolve_under_root(root, rel_path)
                except ValueError as exc:
                    result.errors.append(ValidationIssue("claim", cid, "io", str(exc)))
                    claim_ok = False
                    break
                if not doc_path.is_file():
                    result.errors.append(
                        ValidationIssue("claim", cid, "io", f"missing claim document {rel_path}")
                    )
                    claim_ok = False
                    break
                try:
                    lines = _read_lines(doc_path, line_cache)
                except (UnicodeDecodeError, ValueError, OSError) as exc:
                    result.errors.append(ValidationIssue("claim", cid, "io", str(exc)))
                    claim_ok = False
                    break

                if rel_path not in body_cache:
                    body_cache[rel_path] = [
                        (lineno, line)
                        for lineno, line, ctx in _line_contexts(doc_id, lines)
                        if ctx == "body"
                    ]

                matching: list[tuple[int, str]] = []
                for lineno, line in body_cache[rel_path]:
                    if not _terms_match(line, terms, patterns, ordered):
                        continue
                    if ref_match and ref_match.group(2):
                        versions = {v for base, v in ARXIV_RE.findall(line) if base == ref_match.group(1) and v}
                        if versions and versions != {ref_match.group(2)}:
                            result.errors.append(
                                ValidationIssue(
                                    "claim",
                                    cid,
                                    "schema",
                                    f"conflicting arXiv version in {rel_path}:{lineno}",
                                )
                            )
                            claim_ok = False
                            break
                    matching.append((lineno, line))

                if not claim_ok:
                    break

                if len(matching) == 0:
                    result.errors.append(
                        ValidationIssue(
                            "claim",
                            cid,
                            "missing_or_modified",
                            f"cannot locate same_line tokens {terms!r} in body of {rel_path}",
                        )
                    )
                    claim_ok = False
                    break

                if len(matching) >= 2:
                    result.errors.append(
                        ValidationIssue(
                            "claim",
                            cid,
                            "ambiguous",
                            f"ambiguous location for {cid} in {rel_path}: lines {[ln for ln, _ in matching]}",
                        )
                    )
                    claim_ok = False
                    break

                lineno, passage = matching[0]
                loc_str = f"{rel_path}:{lineno}"
                if _sha256_text(passage) != digests[lang]:
                    result.errors.append(
                        ValidationIssue(
                            "claim",
                            cid,
                            "missing_or_modified",
                            f"text_sha256 mismatch at {loc_str} for {cid}",
                        )
                    )
                    claim_ok = False
                    break
                resolved_locs[lang] = loc_str
        else:
            lang_hits: dict[str, list[tuple[str, str]]] = {"zh": [], "en": []}
            lang_sha_mismatches: dict[str, list[str]] = {"zh": [], "en": []}
            for cand_doc in cand_doc_ids:
                for lang in ("zh", "en"):
                    rel_path = manifest_by_doc[(cand_doc, lang)]
                    try:
                        doc_path = _resolve_under_root(root, rel_path)
                    except ValueError as exc:
                        result.errors.append(ValidationIssue("claim", cid, "io", str(exc)))
                        claim_ok = False
                        break
                    if not doc_path.is_file():
                        result.errors.append(
                            ValidationIssue("claim", cid, "io", f"missing claim document {rel_path}")
                        )
                        claim_ok = False
                        break
                    try:
                        lines = _read_lines(doc_path, line_cache)
                    except (UnicodeDecodeError, ValueError, OSError) as exc:
                        result.errors.append(ValidationIssue("claim", cid, "io", str(exc)))
                        claim_ok = False
                        break

                    if rel_path not in body_cache:
                        body_cache[rel_path] = [
                            (lineno, line)
                            for lineno, line, ctx in _line_contexts(cand_doc, lines)
                            if ctx == "body"
                        ]

                    exact_digest_lines: list[tuple[int, str]] = []
                    mismatch_lines: list[int] = []
                    for lineno, line in body_cache[rel_path]:
                        if not _terms_match(line, terms, patterns, ordered):
                            continue
                        if ref_match and ref_match.group(2):
                            versions = {v for base, v in ARXIV_RE.findall(line) if base == ref_match.group(1) and v}
                            if versions and versions != {ref_match.group(2)}:
                                if _sha256_text(line) == digests[lang] or len(cand_doc_ids) == 1:
                                    result.errors.append(
                                        ValidationIssue(
                                            "claim",
                                            cid,
                                            "schema",
                                            f"conflicting arXiv version in {rel_path}:{lineno}",
                                        )
                                    )
                                    claim_ok = False
                                    break
                                continue
                        if _sha256_text(line) == digests[lang]:
                            exact_digest_lines.append((lineno, line))
                        else:
                            mismatch_lines.append(lineno)

                    if not claim_ok:
                        break
                    if len(exact_digest_lines) >= 2:
                        result.errors.append(
                            ValidationIssue(
                                "claim",
                                cid,
                                "ambiguous",
                                f"ambiguous location for {cid} in {rel_path}: lines {[ln for ln, _ in exact_digest_lines]}",
                            )
                        )
                        claim_ok = False
                        break
                    if len(exact_digest_lines) == 1:
                        lang_hits[lang].append((cand_doc, f"{rel_path}:{exact_digest_lines[0][0]}"))
                    elif mismatch_lines:
                        lang_sha_mismatches[lang].extend(f"{rel_path}:{ln}" for ln in mismatch_lines)
                if not claim_ok:
                    break

            if claim_ok:
                for lang in ("zh", "en"):
                    if len(lang_hits[lang]) >= 2:
                        result.errors.append(
                            ValidationIssue(
                                "claim",
                                cid,
                                "ambiguous",
                                f"ambiguous cross-file matches for {cid} ({lang}): {[loc for _, loc in lang_hits[lang]]}",
                            )
                        )
                        claim_ok = False
                        break
                if claim_ok and (len(lang_hits["zh"]) == 0 or len(lang_hits["en"]) == 0):
                    detail = (
                        f"text_sha256 mismatch candidates zh={lang_sha_mismatches['zh']}, en={lang_sha_mismatches['en']}"
                        if (lang_sha_mismatches["zh"] or lang_sha_mismatches["en"])
                        else f"cannot locate same_line tokens {terms!r} across {len(cand_doc_ids)} candidate document(s)"
                    )
                    result.errors.append(
                        ValidationIssue("claim", cid, "missing_or_modified", f"{detail} for {cid}")
                    )
                    claim_ok = False
                if claim_ok and lang_hits["zh"][0][0] != lang_hits["en"][0][0]:
                    result.errors.append(
                        ValidationIssue(
                            "claim",
                            cid,
                            "missing_or_modified",
                            f"bilingual document mismatch for {cid}: zh in {lang_hits['zh'][0][0]} ({lang_hits['zh'][0][1]}) "
                            f"vs en in {lang_hits['en'][0][0]} ({lang_hits['en'][0][1]})",
                        )
                    )
                    claim_ok = False
                if claim_ok:
                    matched_doc_id = lang_hits["zh"][0][0]
                    if ref_match and ref_match.group(2):
                        for lang in ("zh", "en"):
                            m_rel = manifest_by_doc[(matched_doc_id, lang)]
                            for lineno, line in body_cache[m_rel]:
                                if not _terms_match(line, terms, patterns, ordered):
                                    continue
                                versions = {v for base, v in ARXIV_RE.findall(line) if base == ref_match.group(1) and v}
                                if versions and versions != {ref_match.group(2)}:
                                    result.errors.append(
                                        ValidationIssue(
                                            "claim",
                                            cid,
                                            "schema",
                                            f"conflicting arXiv version in {m_rel}:{lineno}",
                                        )
                                    )
                                    claim_ok = False
                                    break
                            if not claim_ok:
                                break
                if claim_ok:
                    resolved_locs["zh"] = lang_hits["zh"][0][1]
                    resolved_locs["en"] = lang_hits["en"][0][1]

        if not claim_ok:
            continue

        new_row = dict(row)
        doc_changed = matched_doc_id != doc_id
        if doc_changed:
            new_row["document"] = matched_doc_id

        loc_changed = False
        old_zh = f"{doc_id}"
        old_en = f"{doc_id}"
        if "locations" in row:
            old_locs = row["locations"]
            if isinstance(old_locs, dict):
                old_zh = str(old_locs.get("zh", ""))
                old_en = str(old_locs.get("en", ""))
                new_locs_val: Any = {"zh": resolved_locs["zh"], "en": resolved_locs["en"]}
            elif isinstance(old_locs, list) and len(old_locs) == 2:
                old_zh = str(old_locs[0])
                old_en = str(old_locs[1])
                new_locs_val = [resolved_locs["zh"], resolved_locs["en"]]
            else:
                result.errors.append(
                    ValidationIssue("claim", cid, "schema", f"malformed locations field on {cid}")
                )
                continue
            if old_zh != resolved_locs["zh"] or old_en != resolved_locs["en"]:
                new_row["locations"] = new_locs_val
                loc_changed = True

        if doc_changed:
            new_rsha = claim_record_digest(new_row)
            new_row["reading_sha256"] = new_rsha
        else:
            new_rsha = old_rsha

        if doc_changed or loc_changed:
            result.relocated_count += 1
            result.changes.append(
                RelocationChange(
                    ledger="claim",
                    item_id=cid,
                    old_zh=old_zh if "locations" in row else f"doc:{doc_id}",
                    new_zh=resolved_locs["zh"] if ("locations" in row or not doc_changed) else f"doc:{matched_doc_id} ({resolved_locs['zh']})",
                    old_en=old_en if "locations" in row else f"doc:{doc_id}",
                    new_en=resolved_locs["en"] if ("locations" in row or not doc_changed) else f"doc:{matched_doc_id} ({resolved_locs['en']})",
                    old_sha256=old_rsha,
                    new_sha256=new_rsha,
                )
            )
        else:
            result.unchanged_count += 1

        new_claims.append(new_row)

    if result.errors:
        result.status = "error"
        return result, None

    if result.relocated_count > 0:
        result.status = "needs_relocation"
        new_ledger = {**ledger, "claims": new_claims}
        planned = PlannedLedgerWrite(
            ledger="claim",
            rel_path=CLAIM_LEDGER_REL,
            target_path=ledger_path,
            content=_serialize_json(new_ledger),
            old_bytes=raw_bytes,
        )
        return result, planned

    return result, None


def _atomic_write_bytes(
    target_path: Path,
    data: bytes,
    *,
    mode_source: Path | None = None,
) -> None:
    """Windows- & POSIX-safe atomic write preserving file mode (0o644) and fsyncing."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    ref_path = (
        target_path
        if target_path.exists()
        else (mode_source if mode_source is not None and mode_source.exists() else None)
    )
    if ref_path is not None:
        preserve_mode = stat.S_IMODE(ref_path.stat().st_mode)
    else:
        cur_umask = os.umask(0)
        os.umask(cur_umask)
        preserve_mode = 0o666 & ~cur_umask

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=str(target_path.parent),
            prefix=f".{target_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp_path, preserve_mode)
        os.replace(tmp_path, target_path)
        tmp_path = None
        if os.name == "posix":
            try:
                dir_fd = os.open(str(target_path.parent), os.O_RDONLY)
                try:
                    os.fsync(dir_fd)
                finally:
                    os.close(dir_fd)
            except OSError:
                pass
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _parse_ledger_selection(raw: Sequence[str] | str) -> tuple[str, ...]:
    tokens: list[str] = []
    items = [raw] if isinstance(raw, str) else list(raw)
    for entry in items:
        for tok in entry.split(","):
            clean = tok.strip().lower()
            if clean:
                tokens.append(clean)
    if not tokens or "all" in tokens:
        return ALL_LEDGERS
    unknown = [t for t in tokens if t not in ALL_LEDGERS]
    if unknown:
        raise ValueError(f"unknown ledger name(s): {unknown!r}; expected subset of {ALL_LEDGERS}")
    ordered: list[str] = []
    for name in ALL_LEDGERS:
        if name in tokens and name not in ordered:
            ordered.append(name)
    return tuple(ordered)


def relocate_workspace(
    root: Path = ROOT,
    *,
    ledgers: Sequence[str] = ALL_LEDGERS,
    mode: str = "check",
    backup: bool = False,
    backup_suffix: str = ".bak",
    rename_map: Any = None,
    cross_file: bool = False,
) -> RelocationReport:
    if mode not in ("check", "dry-run", "apply"):
        raise ValueError(f"invalid mode: {mode!r}")
    root = root.resolve()
    selected = _parse_ledger_selection(ledgers)

    report = RelocationReport(mode=mode, root=str(root), status="ok")
    if backup:
        try:
            _validate_backup_suffix(backup_suffix)
        except ValueError as exc:
            report.status = "error"
            report.errors.append(ValidationIssue("transaction", "backup", "schema", str(exc)))
            return report

    line_cache: dict[Path, list[str]] = {}
    planned_writes: list[PlannedLedgerWrite] = []

    planners = {
        "paper": _plan_paper_ledger,
        "catalog": _plan_catalog_ledger,
        "claim": _plan_claim_ledger,
    }

    rename_map_payload: Any = None
    if isinstance(rename_map, Path):
        try:
            rename_map_payload = load_rename_map_file(rename_map)
        except (ValueError, OSError, UnicodeDecodeError) as exc:
            report.status = "error"
            report.errors.append(ValidationIssue("transaction", "rename_map", "schema", str(exc)))
            return report
    elif rename_map is not None:
        rename_map_payload = rename_map

    for name in selected:
        kwargs: dict[str, Any] = {
            "rename_map_raw": rename_map_payload,
            "cross_file": cross_file,
        }
        if name == "paper":
            kwargs["mode"] = mode
        res, planned = planners[name](root, line_cache, **kwargs)
        report.ledgers[name] = res
        report.relocated_count += res.relocated_count
        report.unchanged_count += res.unchanged_count
        report.changes.extend(res.changes)
        report.errors.extend(res.errors)
        if planned is not None:
            planned_writes.append(planned)

    if report.errors:
        report.status = "error"
        return report

    if not planned_writes:
        report.status = "ok"
        return report

    if mode in ("check", "dry-run"):
        report.status = "needs_relocation"
        return report

    # Mode == "apply": all selected ledgers validated cleanly. Execute atomic batch write.
    created_backups: list[Path] = []
    if backup:
        try:
            for item in planned_writes:
                bak_path = item.target_path.with_name(item.target_path.name + backup_suffix)
                existed_before = bak_path.exists()
                _atomic_write_bytes(bak_path, item.old_bytes, mode_source=item.target_path)
                if not existed_before:
                    created_backups.append(bak_path)
        except OSError as exc:
            for bak in reversed(created_backups):
                try:
                    bak.unlink()
                except OSError:
                    pass
            report.status = "error"
            report.errors.append(
                ValidationIssue("transaction", "backup", "io", f"backup creation failed: {exc}")
            )
            return report

    committed: list[PlannedLedgerWrite] = []
    try:
        for item in planned_writes:
            _atomic_write_bytes(item.target_path, item.content)
            committed.append(item)
    except OSError as exc:
        for prev in reversed(committed):
            try:
                _atomic_write_bytes(prev.target_path, prev.old_bytes)
            except OSError:
                pass
        for bak in reversed(created_backups):
            try:
                bak.unlink()
            except OSError:
                pass
        report.status = "error"
        report.errors.append(
            ValidationIssue("transaction", "apply", "io", f"atomic write failed and rolled back: {exc}")
        )
        return report

    # Mandatory post-write readback verification pass (strict default mode: zero rename_map, zero cross_file)
    verify_cache: dict[Path, list[str]] = {}
    for name in selected:
        v_res, v_planned = planners[name](root, verify_cache)
        if v_res.errors or v_planned is not None:
            for prev in reversed(committed):
                try:
                    _atomic_write_bytes(prev.target_path, prev.old_bytes)
                except OSError:
                    pass
            for bak in reversed(created_backups):
                try:
                    bak.unlink()
                except OSError:
                    pass
            details = "; ".join(f"{e.item_id} ({e.kind}): {e.message}" for e in v_res.errors[:3])
            suffix = f": {details}" if details else ""
            report.status = "error"
            report.errors.append(
                ValidationIssue(
                    name,
                    "post_verify",
                    "io",
                    f"post-write verification failed for {name}; changes rolled back{suffix}",
                )
            )
            return report
        report.ledgers[name].status = "relocated" if report.ledgers[name].relocated_count > 0 else "ok"

    report.status = "relocated"
    return report


def _print_human_report(report: RelocationReport, *, verbose: bool = False) -> None:
    print(
        f"[{report.mode.upper()}] status={report.status} "
        f"relocated={report.relocated_count} unchanged={report.unchanged_count} "
        f"errors={len(report.errors)}"
    )
    for name, lres in report.ledgers.items():
        print(
            f"  ledger={name:<7} path={lres.path:<32} status={lres.status:<16} "
            f"total={lres.total_count:<4} relocated={lres.relocated_count:<4} "
            f"unchanged={lres.unchanged_count:<4} errors={len(lres.errors)}"
        )
    if report.changes and (verbose or report.mode in ("dry-run", "apply", "check")):
        limit = len(report.changes) if verbose else min(25, len(report.changes))
        for chg in report.changes[:limit]:
            print(
                f"  [RELOCATE] {chg.ledger}:{chg.item_id}: "
                f"zh {chg.old_zh} -> {chg.new_zh} | en {chg.old_en} -> {chg.new_en}"
            )
        if len(report.changes) > limit:
            print(f"  ... ({len(report.changes) - limit} more relocated records; pass --verbose to list all)")
    if report.errors:
        for err in report.errors:
            print(f"  [ERROR] {err.ledger}:{err.item_id} ({err.kind}): {err.message}", file=sys.stderr)
    elif report.mode == "check" and report.status == "needs_relocation":
        print(
            "  Hint: cited passage digests match, but line numbers shifted. "
            "Run with --dry-run to preview or --apply [--backup] to re-seal.",
            file=sys.stderr,
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--check",
        action="store_true",
        help="Read-only check: exit 0 iff all selected ledgers match current line numbers and digests (default)",
    )
    mode_group.add_argument(
        "--dry-run",
        action="store_true",
        help="Read-only preview: compute relocations without writing to disk (exit 0 iff uniquely relocatable)",
    )
    mode_group.add_argument(
        "--apply",
        action="store_true",
        help="Atomically write relocated line spans and updated reading_sha256 seals",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=ROOT,
        help="Repository root directory (default: parent of scripts/)",
    )
    parser.add_argument(
        "--ledgers",
        default="all",
        help="Comma-separated subset of paper,catalog,claim or 'all' (default: all)",
    )
    parser.add_argument(
        "--backup",
        action="store_true",
        help="Write <ledger>.bak backup files before --apply modifies any ledger",
    )
    parser.add_argument(
        "--backup-suffix",
        default=".bak",
        help="Backup filename suffix when --backup is enabled (default: .bak)",
    )
    parser.add_argument(
        "--rename-map",
        type=Path,
        default=None,
        help="Optional JSON mapping of old chapter paths/filenames/doc_ids to renamed or split targets",
    )
    parser.add_argument(
        "--cross-file",
        action="store_true",
        help="Allow exact SHA-256 unique relocation across authored manifest documents when chapters split or move",
    )
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON report to stdout")
    parser.add_argument("--quiet", action="store_true", help="Suppress human-readable stdout summary")
    parser.add_argument("--verbose", "-v", action="store_true", help="List every relocated record")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.apply:
        mode = "apply"
    elif args.dry_run:
        mode = "dry-run"
    else:
        mode = "check"

    try:
        selected = _parse_ledger_selection(args.ledgers)
        if args.backup:
            _validate_backup_suffix(args.backup_suffix)
    except ValueError as exc:
        print(f"relocate_evidence_lines error: {exc}", file=sys.stderr)
        return 2

    report = relocate_workspace(
        args.root,
        ledgers=selected,
        mode=mode,
        backup=args.backup,
        backup_suffix=args.backup_suffix,
        rename_map=args.rename_map,
        cross_file=args.cross_file,
    )

    if args.json:
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    elif not args.quiet:
        _print_human_report(report, verbose=args.verbose)

    if report.errors:
        return 1
    if mode == "check" and report.status == "needs_relocation":
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
