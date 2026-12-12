"""Join pinned sources, reading notes and bilingual citation locations offline."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import date
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from codes.chapters.ch00.io_contracts import strict_json_loads

CH00 = Path("codes/chapters/ch00")
ARXIV = re.compile(r"(?<![\d.])(\d{2}(?:0[1-9]|1[0-2])\.\d{4,5})(v[1-9]\d*)?(?!\d|v\d)")
SHA = re.compile(r"[a-f0-9]{40}")


def read_json(path):
    return strict_json_loads((ROOT / path).read_bytes())


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def require_text(row, fields, label):
    for field in fields:
        require(isinstance(row.get(field), str) and row[field].strip(), f"{label}: missing {field}")


def upstream_rows(lock, ledger):
    """The lock owns availability and license metadata. A reading is tied to one commit."""
    date.fromisoformat(ledger["recorded_on"])
    readings, runs = ledger["readings"], ledger["experiments"]
    rows = {}
    for repo in lock["repositories"]:
        key, sha = repo["id"], repo["commit_sha"]
        require(key not in rows and SHA.fullmatch(sha) and repo["fetch_status"] == "pinned",
                f"{key}: duplicate or missing pin")
        require_text(repo, ("name", "url", "code_license", "weight_license", "commit_verified_date"), key)
        require(repo["entrypoints"], f"{key}: missing entrypoint")
        reading = readings.get(key)
        files = []
        if key in readings:
            require(set(reading) == {"commit_sha", "files"} and reading["commit_sha"] == sha
                    and reading["files"], f"{key}: stale reading or empty file list")
            for item in reading["files"]:
                require_text(item, ("path", "lines", "observation"), key)
                path = Path(item["path"])
                require(not path.is_absolute() and ".." not in path.parts, f"{key}: invalid path")
                require(item["blob_sha"] is None or SHA.fullmatch(item["blob_sha"]), f"{key}: invalid blob")
                lines = item["lines"]
                require(re.fullmatch(r"[1-9]\d*(?:-[1-9]\d*)?", lines), f"{key}: invalid lines")
                limits = list(map(int, lines.split("-")))
                require(limits[0] <= limits[-1], f"{key}: reversed lines")
                url = f"{repo['url']}/blob/{sha}/{path.as_posix()}#L{lines.replace('-', '-L')}"
                files.append({**item, "url": url})
        experiment = runs.get(key)
        if key in runs:
            require(experiment["commit_sha"] == sha, f"{key}: stale experiment")
            require_text(experiment, ("date", "environment", "command", "evidence", "limitations",
                                      "data", "dependencies", "weights"), key)
            date.fromisoformat(experiment["date"])
            require(experiment["stage"] in ("installed", "ran", "metrics_compared"), f"{key}: invalid stage")
            if experiment["stage"] == "metrics_compared":
                require_text(experiment, ("protocol", "reference", "observed", "tolerance"), key)
                require(experiment["agreement"] in ("yes", "no", "inconclusive"), f"{key}: invalid agreement")
            else:
                require("agreement" not in experiment, f"{key}: comparison requires metrics")
        # Do not inherit the lockfile's index status as a reproduction claim.
        rows[key] = {field: repo[field] for field in (
            "id", "category", "name", "url", "commit_sha", "commit_verified_date", "entrypoints",
            "license_tier", "fetch_enabled", "code_license", "weight_license", "data_or_dep_notes")}
        rows[key].update(
            source_review="selected_passages" if files else "pin_only",
            recorded_on=ledger["recorded_on"] if files else None, files=files,
            reproduction=experiment["stage"] if experiment else "not_run",
            data=experiment["data"] if experiment else "unassessed",
            dependencies=experiment["dependencies"] if experiment else "unassessed",
            experiment=experiment,
        )
    require(len(rows) == lock["total_repositories"], "incomplete repository inventory")
    require(not ((set(readings) | set(runs)) - set(rows)), "evidence for unknown upstream")
    return rows


def documents(manifest):
    for key, folder in (("chapters", Path("chapters")), ("research_handbooks", CH00 / "research")):
        for doc in manifest[key]:
            for language in ("zh", "en"):
                base = folder if language == "zh" else folder.with_name(folder.name + "_en")
                path = base / doc["file"]
                yield (doc["id"], language), (path.as_posix(), (ROOT / path).read_text(encoding="utf-8").splitlines())


def index_references(docs, denylist):
    """Classify occurrence context only. Repeated links on the same line count once per spelling."""
    hits = defaultdict(list)
    for (doc, language), (path, lines) in docs.items():
        context = "body"
        for number, line in enumerate(lines, 1):
            if line.startswith("## "):
                if doc == "hb06" and line.startswith("## 4."):
                    context = "errata"
                elif re.search(r"参考文献|延伸阅读|参考资料|references|further reading", line, re.I):
                    context = "reading_list"
                else:
                    context = "body"
            for base, version in dict.fromkeys(ARXIV.findall(line)):
                if base not in denylist:
                    hits[base].append(dict(reference=base + version, context=context,
                                           language=language, location=f"{path}:{number}"))
    return hits


def claim_rows(ledger, docs, titles):
    date.fromisoformat(ledger["recorded_on"])
    claims = {}
    for row in ledger["claims"]:
        key = row["id"]
        require(key and key not in claims, f"{key}: duplicate claim")
        require_text(row, ("statement", "boundary", "locator", "document"), key)
        require(row["review"] in ("source_read", "prior_reading", "pending"), f"{key}: invalid review")
        source = row["source"]
        if row["review"] != "pending":
            require(source and source.startswith("https://"), f"{key}: missing primary source")
        if source and "arxiv.org/" in source:
            require(row.get("reference"), f"{key}: missing arXiv reference")
        if row.get("reference"):
            ref = ARXIV.fullmatch(row["reference"])
            require(ref and ref[1] in titles, f"{key}: invalid reference")
            require(source and re.fullmatch(r"https://arxiv\.org/(?:pdf|html|abs)/" +
                                            re.escape(ref[0]) + r"(?:#.*)?", source),
                    f"{key}: source and version disagree")
        terms = row["same_line"]
        require(terms and all(isinstance(t, str) and t.strip() for t in terms), f"{key}: missing terms")
        locations = []
        for lang in ("zh", "en"):
            path, lines = docs[row["document"], lang]
            matching = [f"{path}:{i}" for i, line in enumerate(lines, 1) if all(t in line for t in terms)]
            require(matching, f"{key}: cannot locate {terms} in {path}")
            locations.extend(matching)
        claims[key] = {**row, "locations": locations, "recorded_on": ledger["recorded_on"]}
    require(claims, "empty claim ledger")
    return claims


def lookup(query, titles, hits, claims):
    ref = ARXIV.fullmatch(query.removeprefix("arXiv:"))
    require(ref and ref[1] in hits, f"unknown reference: {query}")
    base, version = ref.groups()
    matching = [h for h in hits[base] if not version or h["reference"] == ref[0]]
    evidence = [r for r in claims.values() if r.get("reference") and
                (r["reference"] == ref[0] if version else ARXIV.fullmatch(r["reference"])[1] == base)]
    return dict(reference=ref[0], base_title=titles.get(base), occurrences=matching,
                other_spellings=[h for h in hits[base] if version and h["reference"] != ref[0]],
                claims=evidence, unlisted_claims="unassessed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true", help="validate offline links between local records")
    group.add_argument("--upstream", metavar="ID")
    group.add_argument("--list-upstreams", action="store_true")
    group.add_argument("--reference", metavar="ARXIV_ID")
    group.add_argument("--claim", metavar="ID")
    group.add_argument("--list-claims", action="store_true")
    try:
        args = parser.parse_args()
        repos = upstream_rows(read_json(CH00 / "SOURCES.lock.json"), read_json("reports/upstream_readings.json"))
        if args.upstream or args.list_upstreams:
            result = repos if args.list_upstreams else repos[args.upstream]
        else:
            manifest = read_json("scripts/book_manifest.json")
            docs = dict(documents(manifest))
            hits = index_references(docs, set(manifest["denylisted_arxiv_ids"]))
            titles = read_json("reports/reference_titles.json")
            require(set(hits) == set(titles) and all(t.strip() for t in titles.values()),
                    f"review title index changes: {sorted(set(hits) ^ set(titles))}")
            claims = claim_rows(read_json("reports/claim_readings.json"), docs, titles)
            if args.reference:
                result = lookup(args.reference, titles, hits, claims)
            elif args.claim or args.list_claims:
                result = claims if args.list_claims else claims[args.claim]
            else:
                result = dict(offline_consistency="ok", upstreams=len(repos),
                              readings=Counter(r["source_review"] for r in repos.values()),
                              reproductions=Counter(r["reproduction"] for r in repos.values()),
                              files_read_in_part=sum(len(r["files"]) for r in repos.values()),
                              indexed_titles=len(titles), claims=Counter(r["review"] for r in claims.values()))
        print(json.dumps(result, ensure_ascii=False, indent=None if args.check else 2))
    except (KeyError, ValueError, TypeError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
