"""Render a self-contained index of the scoped readings for the offline course."""
from __future__ import annotations

import json
from pathlib import Path

from scripts import review_evidence as evidence
from scripts import review_benchmark_cells as cells
from scripts.paper_readings import load_readings


def index_rows():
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
    for key, row in cells.catalog_readings().items():
        yield ["catalog", key + " · " + row["name"], row["scope"], row["finding"], "",
               row["source"], row["locator"], row["zh"] + " · " + row["en"]]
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
