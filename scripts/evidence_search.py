"""Render a self-contained index of the scoped readings for the offline course."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if not __package__ and str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import review_evidence as evidence
from scripts import review_benchmark_cells as cells
from scripts.paper_readings import load_readings

DEFAULT_SSOT_CATALOG = ROOT / "schema/datasets_benchmarks_ssot.json"
ARXIV_ID_RE = re.compile(r"^\d{4}\.\d{4,5}(?:v[1-9]\d*)?$")


def _as_text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (int, float, bool)):
        return str(value)
    if isinstance(value, list):
        parts = [_as_text(v) for v in value]
        return " / ".join(p for p in parts if p)
    if isinstance(value, dict):
        parts = [f"{k}: {_as_text(v)}" for k, v in value.items() if _as_text(v)]
        return "; ".join(parts)
    return str(value).strip()


def _extract_ssot_entries(payload) -> list[tuple[str, dict]]:
    """Extract normalized (kind_hint, entry_dict) pairs from datasets_benchmarks_ssot.json."""
    out: list[tuple[str, dict]] = []
    if isinstance(payload, list):
        for item in payload:
            if isinstance(item, dict):
                out.append(("", item))
        return out
    if not isinstance(payload, dict):
        return out

    # Support split corpora/datasets/benchmarks sections or unified items/entries/records/catalog containers.
    found_typed = False
    for section_key, kind_hint in (
        ("corpora", "corpus"),
        ("datasets", "dataset"),
        ("benchmarks", "benchmark"),
    ):
        bucket = payload.get(section_key)
        if isinstance(bucket, list):
            found_typed = True
            for item in bucket:
                if isinstance(item, dict):
                    out.append((kind_hint, item))
        elif isinstance(bucket, dict):
            found_typed = True
            for item_id, item in bucket.items():
                if isinstance(item, dict):
                    merged = dict(item)
                    merged.setdefault("id", str(item_id))
                    out.append((kind_hint, merged))

    if found_typed:
        return out

    for key in ("items", "entries", "records", "catalog"):
        bucket = payload.get(key)
        if isinstance(bucket, list):
            for item in bucket:
                if isinstance(item, dict):
                    out.append(("", item))
            return out
        if isinstance(bucket, dict):
            for item_id, item in bucket.items():
                if isinstance(item, dict):
                    merged = dict(item)
                    merged.setdefault("id", str(item_id))
                    out.append(("", merged))
            return out
    return out


def _pick_https_source(entry: dict) -> str:
    for key in ("source", "source_url", "url", "paper_url", "homepage", "repo_url", "hf_url"):
        val = entry.get(key)
        if isinstance(val, str):
            val = val.strip()
            if val.startswith("https://"):
                return val
    arxiv = _as_text(entry.get("arxiv_id") or entry.get("arxiv"))
    if arxiv:
        clean = arxiv.removeprefix("arXiv:").strip()
        if ARXIV_ID_RE.fullmatch(clean):
            return f"https://arxiv.org/abs/{clean}"
    return ""


def ssot_catalog_rows(
    ssot_path: Path | None = None,
    *,
    exclude_ids: set[str] | None = None,
):
    """Yield 8-column offline search rows from schema/datasets_benchmarks_ssot.json when present."""
    path = ssot_path if ssot_path is not None else DEFAULT_SSOT_CATALOG
    if not path.is_file():
        return
    payload = json.loads(path.read_text(encoding="utf-8"))
    excluded = set(exclude_ids or ())
    seen: set[str] = set()

    for kind_hint, entry in _extract_ssot_entries(payload):
        item_id = _as_text(entry.get("id") or entry.get("code") or entry.get("key"))
        if item_id and (item_id in excluded or item_id in seen):
            continue
        if item_id:
            seen.add(item_id)

        name = _as_text(entry.get("name"))
        name_zh = _as_text(entry.get("name_zh"))
        name_en = _as_text(entry.get("name_en"))
        display_name = name or " / ".join(dict.fromkeys(p for p in (name_zh, name_en) if p))
        title = " · ".join(p for p in (item_id, display_name) if p) or "SSOT catalog entry"

        kind = _as_text(entry.get("kind") or entry.get("type") or kind_hint or "catalog")
        scope = _as_text(entry.get("scope") or entry.get("verification_status") or "ssot_catalog")
        license_str = _as_text(entry.get("license") or entry.get("data_license"))
        status = " · ".join(dict.fromkeys(p for p in (scope, kind, license_str) if p))

        desc_parts = []
        for field in (
            "finding",
            "finding_zh",
            "finding_en",
            "summary",
            "summary_zh",
            "summary_en",
            "description",
            "description_zh",
            "description_en",
            "task",
            "tasks",
            "domain",
            "languages",
            "scale",
            "hours",
            "metrics",
        ):
            val = _as_text(entry.get(field))
            if val and val not in desc_parts:
                desc_parts.append(val)
        description = " · ".join(desc_parts) or display_name or title

        limit_parts = []
        for field in ("boundary", "boundary_zh", "boundary_en", "limitations", "caveat", "license_notes", "notes"):
            val = _as_text(entry.get(field))
            if val and val not in limit_parts:
                limit_parts.append(val)
        limit = " · ".join(limit_parts)

        source = _pick_https_source(entry)
        locator = _as_text(
            entry.get("locator")
            or entry.get("citation")
            or entry.get("paper")
            or entry.get("arxiv_id")
            or ("schema/datasets_benchmarks_ssot.json" if not source else source)
        )

        zh_loc = _as_text(entry.get("zh") or entry.get("hb06_ref_zh"))
        en_loc = _as_text(entry.get("en") or entry.get("hb06_ref_en"))
        if zh_loc or en_loc:
            location = " · ".join(p for p in (zh_loc, en_loc) if p)
        else:
            chapter_ref = _as_text(entry.get("canonical_chapter") or entry.get("chapters"))
            anchor = f"schema/datasets_benchmarks_ssot.json#{item_id}" if item_id else "schema/datasets_benchmarks_ssot.json"
            location = " · ".join(p for p in (anchor, chapter_ref) if p)

        yield ["catalog", title, status, description, limit, source, locator, location]


def index_rows(*, include_ssot_catalog: bool = True, ssot_path: Path | None = None):
    manifest = evidence.read_json("scripts/book_manifest.json")
    docs = dict(evidence.documents(manifest))
    titles = evidence.read_json("reports/reference_titles.json")
    lock = evidence.read_json(evidence.CH00 / "SOURCES.lock.json")
    repos = evidence.upstream_rows(lock, evidence.read_json("reports/upstream_readings.json"))
    claims = evidence.claim_rows(evidence.read_json("reports/claim_readings.json"), docs, titles, repos)
    primary = set()
    for key, row in claims.items():
        if row["reference"] and row["review"] == "source_read":
            primary.add(evidence.ARXIV.fullmatch(row["reference"])[1])
        title = " · ".join(filter(None, [key, row.get("reference")]))
        yield ["claim", title, row["review"], row["statement"], row["boundary"],
               row["source"] or "", row["locator"], " · ".join(row["locations"])]
    for key, row in load_readings(docs, titles, primary).items():
        yield ["paper", row["reference"] + " · " + titles[key],
               "原稿 / at review: " + row["verdict_at_review"] + " · " + row["passage"],
               row["claim"], row["boundary"], row["source"], row["locator"], row["zh"] + " · " + row["en"]]
    seen_catalog_ids = set()
    for key, row in cells.catalog_readings().items():
        seen_catalog_ids.add(key)
        yield ["catalog", key + " · " + row["name"], row["scope"], row["finding"], "",
               row["source"], row["locator"], row["zh"] + " · " + row["en"]]
    if include_ssot_catalog:
        yield from ssot_catalog_rows(ssot_path=ssot_path, exclude_ids=seen_catalog_ids)
    for row in cells.review():
        label = row["row"] + " · " + row["metric"]
        reviewed = row["reviewed_metric"] or row["metric"]
        value = "历史 / Archive " + row["value"] + " · 复核 / Review " + reviewed + " " + row["reviewed_value"]
        yield ["matrix", label, row["review"], value, row["note"], row["source"], row["locator"], row["pointer"]]


def render_search(rows):
    """Embed JSON as text. A paper title must never be parsed as HTML."""
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    encoded = json.dumps(list(rows), ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    return template.replace("SOURCE_RECORDS", encoded)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--query",
        "-q",
        default="",
        help="Whitespace-separated case-insensitive search terms (AND semantics, matching the web UI).",
    )
    parser.add_argument(
        "--kind",
        choices=("claim", "paper", "catalog", "matrix"),
        default="",
        help="Optional category filter.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=20,
        help="Maximum matching rows to display (0 for unlimited; default: 20).",
    )
    parser.add_argument(
        "--stats",
        action="store_true",
        help="Print category counts and SSOT catalog status.",
    )
    parser.add_argument(
        "--render-html",
        action="store_true",
        help="Render the standalone offline search HTML widget to stdout.",
    )
    parser.add_argument(
        "--ssot-path",
        type=Path,
        default=None,
        help="Optional override path for schema/datasets_benchmarks_ssot.json.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON output.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    ssot_file = args.ssot_path if args.ssot_path is not None else DEFAULT_SSOT_CATALOG
    rows = list(index_rows(include_ssot_catalog=True, ssot_path=ssot_file))

    if args.render_html:
        print(render_search(rows))
        return 0

    if args.stats:
        counts = dict(sorted(Counter(r[0] for r in rows).items()))
        summary = {
            "total_rows": len(rows),
            "counts": counts,
            "ssot_catalog_path": str(ssot_file),
            "ssot_catalog_present": ssot_file.is_file(),
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2 if args.json else None))
        return 0

    words = [w for w in args.query.strip().lower().split() if w]
    matches = [
        r
        for r in rows
        if (not args.kind or r[0] == args.kind)
        and all(w in " ".join(r).lower() for w in words)
    ]
    shown = matches if args.limit <= 0 else matches[: args.limit]
    if args.json:
        print(json.dumps({"matched": len(matches), "returned": len(shown), "rows": shown}, ensure_ascii=False, indent=2))
    else:
        print(f"Matched {len(matches)} record(s) (showing {len(shown)}):")
        for row in shown:
            print(f"  [{row[0]}] {row[1]} | {row[2]} | {row[7]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
