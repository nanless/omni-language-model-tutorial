"""Join pinned sources, reading notes and bilingual citation locations offline."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import date
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from codes.chapters.ch00.io_contracts import strict_json_loads

CH00 = Path("codes/chapters/ch00")
ARXIV = re.compile(r"(?<![\d.])(\d{2}(?:0[1-9]|1[0-2])\.\d{4,5})(v[1-9]\d*)?(?!\d|v\d)")
SHA = re.compile(r"[a-f0-9]{40}")
STANDARD = re.compile(
    r"\b(?:RFC[ -]?\d{3,5}|GB(?:/T)?\s*\d{4,6}[-–]\d{4}|AES\d{2,3}-\d{4}|"
    r"(?:ITU-[TR](?:\s+Recommendation)?\s+)?(?:BT\.1359(?:-1)?|G\.711|P\.(?:800|808|862)(?:\.\d+)?)|EBU\s+R\s?37)\b"
)
WEB_LINK = re.compile(r"""https?://[^\s)\]<>\x60'"\u3000-\u303f\u4e00-\u9fff\uff01-\uff60]+""")

# Historical renumbering aliases where claim_readings.json retains its immutable primary key.
CLAIM_ID_ALIASES = {
    "E15-08": "E14-08",
}


def resolve_claim(claim_id: str, claims: dict) -> tuple[str, dict]:
    """Resolve an exact claim id, an explicit historical alias, or a unique word-bounded same_line/locator match."""
    if claim_id in claims:
        return claim_id, claims[claim_id]
    alias_target = CLAIM_ID_ALIASES.get(claim_id)
    if alias_target and alias_target in claims:
        return alias_target, claims[alias_target]
    token_re = re.compile(rf"(?<![A-Za-z0-9_-]){re.escape(claim_id)}(?![A-Za-z0-9_-])")
    same_line_hits = [
        key for key, row in claims.items()
        if any(isinstance(term, str) and token_re.search(term) for term in row.get("same_line", []))
    ]
    if len(same_line_hits) == 1:
        key = same_line_hits[0]
        return key, claims[key]
    locator_hits = [
        key for key, row in claims.items()
        if isinstance(row.get("locator"), str) and token_re.search(row["locator"])
    ]
    if len(locator_hits) == 1:
        key = locator_hits[0]
        return key, claims[key]
    raise KeyError(claim_id)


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


def _is_v3_active(manifest: dict | None) -> bool:
    if not isinstance(manifest, dict):
        return False
    v3 = manifest.get("v3_architecture")
    return isinstance(v3, dict) and v3.get("active") is True


def _retired_v2_claim_docs(manifest: dict | None) -> frozenset[str]:
    """Return v2 chapter doc_ids whose physical v2 chapter files were retired/renumbered in v3.0."""
    if not _is_v3_active(manifest):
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
        old_ch_file = ex_file[2:]
        cur_ch_file = current_files.get(cid)
        if cur_ch_file != old_ch_file:
            retired.add(cid)
    return frozenset(retired)


def _load_verified_allowlist() -> frozenset[str]:
    path = ROOT / "schema/arxiv_verified_allowlist.json"
    if not path.is_file():
        return frozenset()
    data = strict_json_loads(path.read_bytes())
    verified = data.get("verified_ids") if isinstance(data, dict) else None
    if isinstance(verified, dict):
        return frozenset(str(k) for k in verified)
    if isinstance(verified, list):
        return frozenset(str(k) for k in verified)
    return frozenset()


def documents(manifest):
    for key, folder in (("chapters", Path("chapters")), ("research_handbooks", CH00 / "research")):
        for doc in manifest[key]:
            for language in ("zh", "en"):
                base = folder if language == "zh" else folder.with_name(folder.name + "_en")
                path = base / doc["file"]
                yield (doc["id"], language), (path.as_posix(), (ROOT / path).read_text(encoding="utf-8").splitlines())
    if manifest.get("v2_architecture") or _is_v3_active(manifest):
        titles_path = ROOT / "reports/reference_titles.json"
        if titles_path.is_file():
            title_lines = titles_path.read_text(encoding="utf-8").splitlines()
            yield ("v1_archive", "zh"), ("reports/reference_titles.json#zh", title_lines)
            yield ("v1_archive", "en"), ("reports/reference_titles.json#en", title_lines)


def line_contexts(doc, lines):
    """Identify where an ID occurs without treating a code comment as a heading."""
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
            if doc == "hb06" and line.startswith("## 4."):
                context = "errata"
            elif re.search(r"参考文献|延伸阅读|参考资料|\breferences\b|further reading", line, re.I):
                context = "reading_list"
            else:
                context = "body"
        elif doc == "appendix_b" and line.startswith("### "):
            context = "reading_list" if bool(re.match(r"^### \d+\.2\.5 ", line)) else "body"
        yield number, line, context


def index_references(docs, denylist):
    """Repeated links on the same line count once per spelling."""
    hits = defaultdict(list)
    for (doc, language), (path, lines) in docs.items():
        if doc == "v1_archive":
            continue
        for number, line, context in line_contexts(doc, lines):
            for base, version in dict.fromkeys(ARXIV.findall(line)):
                if base not in denylist:
                    hits[base].append(dict(reference=base + version, context=context,
                                           language=language, location=f"{path}:{number}"))
    return hits


def check_pin(row, repos):
    """Check against the existing lock and reading, without fetching a repository."""
    key, source = row["id"], row["source"]
    repo = repos.get(row.get("upstream"))
    require(repo and source, f"{key}: missing upstream link")
    url, _, lines = source.partition("#")
    files = [f for f in repo["files"] if f["url"].split("#")[0] == url]
    require(files, f"{key}: stale or unread source path")
    limits = re.fullmatch(r"L([1-9]\d*)(?:-L([1-9]\d*))?", lines)
    require(limits and int(limits[1]) <= int(limits[2] or limits[1]), f"{key}: invalid source lines")
    start, end = int(limits[1]), int(limits[2] or limits[1])
    require(any(start <= int(f["lines"].split("-")[0]) and end >= int(f["lines"].split("-")[-1])
                and f["blob_sha"] == row.get("blob_sha") for f in files),
            f"{key}: source range or blob mismatch")


def check_submission(row):
    """A voice benchmark submission is a data citation, not a source-code checkout."""
    key, record = row["id"], row["submission"]
    require("upstream" not in row and "blob_sha" not in row and
            re.fullmatch(r"https://github\.com/sierra-research/tau2-bench/blob/[a-f0-9]{40}/"
                         r"web/leaderboard/public/submissions/[\w.-]+/submission\.json#L2-L[1-9]\d+",
                         row["source"] or "") and SHA.fullmatch(record["blob_sha"]),
            f"{key}: invalid submission reference")
    scores = record["pass_1_pct"]
    require(set(scores) == {"airline", "retail", "telecom"} and
            all(type(v) in (float, int) and 0 <= v <= 100 for v in scores.values()),
            f"{key}: invalid domain scores")
    require(record["simulator"] in row["same_line"] and
            f"{sum(scores.values()) / 3:.1f}%" in row["same_line"],
            f"{key}: simulator or macro average mismatch")


def terms_match(line, terms, patterns, ordered):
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


def reading_digest(row):
    """Fingerprint the evidence, including the reviewed wording on both sides."""
    payload = {k: v for k, v in row.items() if k not in ("reading_sha256", "locations", "recorded_on")}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return sha256(encoded.encode("utf-8")).hexdigest()


def claim_rows(ledger, docs, titles, repos=None, *, v2_archived_docs=None):
    date.fromisoformat(ledger["recorded_on"])
    if v2_archived_docs is None and ("v1_archive", "zh") in docs:
        manifest_path = ROOT / "scripts/book_manifest.json"
        if manifest_path.is_file():
            live_manifest = read_json("scripts/book_manifest.json")
            candidate_retired = _retired_v2_claim_docs(live_manifest)
            if candidate_retired and any(
                (cid, "zh") in docs
                and docs[(cid, "zh")][0]
                == f"chapters/{next(c['file'] for c in live_manifest['chapters'] if c['id'] == cid)}"
                for cid in candidate_retired
                if any(c["id"] == cid for c in live_manifest.get("chapters", []))
            ):
                v2_archived_docs = candidate_retired
    claims = {}
    body = {}
    for row in ledger["claims"]:
        key = row["id"]
        require(key and key not in claims, f"{key}: duplicate claim")
        require_text(row, ("statement", "boundary", "locator", "document"), key)
        require(row["review"] in ("source_read", "prior_reading", "pending", "exercise_assumption"),
                f"{key}: invalid review")
        source = row["source"]
        require(source is None or isinstance(source, str), f"{key}: invalid primary source type")
        if row["review"] == "exercise_assumption":
            require(source is None and row.get("reference") is None, f"{key}: exercise cannot certify a source")
        elif row["review"] != "pending":
            require(source and source.startswith("https://"), f"{key}: missing primary source")
        host = urlsplit(source).hostname if source else None
        if source:
            require(source.startswith("https://") and host, f"{key}: invalid source URL")
        if "submission" in row:
            check_submission(row)
        elif host == "github.com" or "upstream" in row or "blob_sha" in row:
            if repos is None:
                repos = upstream_rows(read_json(CH00 / "SOURCES.lock.json"), read_json("reports/upstream_readings.json"))
            check_pin(row, repos)
        if host == "arxiv.org" or (host and host.endswith(".arxiv.org")):
            require(row.get("reference"), f"{key}: missing arXiv reference")
        ref = None
        if row.get("reference"):
            ref = ARXIV.fullmatch(row["reference"])
            require(ref and ref[1] in titles, f"{key}: invalid reference")
            require(source and re.fullmatch(r"https://arxiv\.org/(?:pdf|html|abs)/" +
                                            re.escape(ref[0]) + r"(?:#.*)?", source),
                    f"{key}: source and version disagree")
        terms = row["same_line"]
        require(isinstance(terms, list) and terms and all(isinstance(t, str) and t.strip() for t in terms),
                f"{key}: missing terms")
        ordered = row.get("ordered", False)
        require(isinstance(ordered, bool), f"{key}: expected boolean ordered flag")
        # A changed score such as 16.89 must not silently match a checked 6.89.
        patterns = [re.compile((r"(?<![\d.\-−])" if t[0].isdigit() else "") + re.escape(t) +
                               (r"(?!\d|\.\d)" if t[-1].isdigit() else "")) for t in terms]
        digests = row.get("text_sha256")
        if ledger.get("schema") == 2 or "text_sha256" in row:
            require(isinstance(digests, dict) and set(digests) == {"zh", "en"},
                    f"{key}: missing bilingual text digests")
        is_v1_archived = row.get("edition") == "v1_archived"
        is_v2_archived = bool(v2_archived_docs and row["document"] in v2_archived_docs)
        locations = []
        for lang in ("zh", "en"):
            path, lines = docs[row["document"], lang]
            if path not in body:
                body[path] = [(i, line) for i, line, context in line_contexts(row["document"], lines)
                              if context == "body"]
            matching = []
            for i, line in body[path]:
                if not terms_match(line, terms, patterns, ordered):
                    continue
                if ref and ref[2]:
                    versions = {v for base, v in ARXIV.findall(line) if base == ref[1] and v}
                    require(not versions or versions == {ref[2]}, f"{key}: conflicting version in {path}:{i}")
                matching.append((i, line))
            if is_v1_archived or is_v2_archived:
                if digests:
                    require(isinstance(digests[lang], str) and re.fullmatch(r"[0-9a-f]{64}", digests[lang]),
                            f"{key}: invalid archived text_sha256 for {lang}")
                if len(matching) == 1 and (not digests or sha256(matching[0][1].encode("utf-8")).hexdigest() == digests[lang]):
                    locations.append(f"{path}:{matching[0][0]}")
                else:
                    tag = "v1-archived" if is_v1_archived else "v2-archived"
                    locations.append(f"{path}#{tag}")
                continue
            require(matching, f"{key}: cannot locate {terms} in {path}")
            require(len(matching) == 1, f"{key}: ambiguous location in {path}: {[i for i, _ in matching]}")
            line_number, passage = matching[0]
            location = f"{path}:{line_number}"
            if digests:
                # Freeze only the cited line. Moving the passage or converting
                # line endings is harmless. Changed wording needs a new reading.
                current = sha256(passage.encode("utf-8")).hexdigest()
                require(current == digests[lang], f"{key}: review changed text at {location}")
            locations.append(location)
        if digests:
            require(row.get("reading_sha256") == reading_digest(row), f"{key}: changed evidence record")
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


def coverage(docs, hits, claims):
    """Produce a review queue. A row can contain multiple assertions or multiple works."""
    by_reference, by_location = defaultdict(list), defaultdict(list)
    for key, row in claims.items():
        if row["reference"]:
            by_reference[ARXIV.fullmatch(row["reference"])[1]].append(key)
        for loc in row["locations"]:
            by_location[loc].append(key)

    papers = {}
    for base, occurrences in sorted(hits.items()):
        papers[base] = dict(
            spellings=sorted({o["reference"] for o in occurrences}),
            contexts=Counter(o["context"] for o in occurrences),
            languages=sorted({o["language"] for o in occurrences}),
            claim_ids=by_reference.get(base, []),
        )
    rows = []
    for (doc, lang), (path, lines) in docs.items():
        if doc == "v1_archive":
            continue
        for number, line, context in line_contexts(doc, lines):
            if context == "code":
                continue
            kinds = []
            standards = sorted(set(STANDARD.findall(line)))
            if standards:
                kinds.append("standard")
            urls = []
            for url in WEB_LINK.findall(line):
                url = url.rstrip(".,:")
                host = urlsplit(url).hostname
                if (not host or host in {"arxiv.org", "nanless.github.io", "localhost", "127.0.0.1",
                                         "example.com", "...", "…"} or host.endswith(".example.com")):
                    continue
                if url not in urls:
                    urls.append(url)
            if urls:
                kinds.append("external_link")
            if context == "reading_list" and re.match(r"^\d+[.)]\s", line) and not ARXIV.search(line):
                kinds.append("reading_without_arxiv")
            if kinds:
                location = f"{path}:{number}"
                rows.append(dict(location=location, language=lang, context=context, kinds=kinds,
                                 standards=standards, urls=urls, line_claim_ids=by_location.get(location, [])))
    scoped = {base for base, ids in by_reference.items() if any(claims[k]["review"] == "source_read" for k in ids)}
    return dict(
        counts=dict(indexed_titles=len(papers), titles_with_source_read_claims=len(scoped),
                    locations_by_kind=Counter(k for r in rows for k in r["kinds"])),
        papers=papers, other_locations=rows,
        claim_status={key: row["review"] for key, row in claims.items()}, unlisted_claims="unassessed",
    )


def check_title_index(hits, titles, *, allow_archived_titles=False, verified_allowlist=None):
    if verified_allowlist is not None:
        allowed_ids = set(titles) | set(verified_allowlist)
        prose_hits = {
            base for base, rows in hits.items()
            if any(r["context"] != "code" for r in rows)
        }
        require(prose_hits <= allowed_ids and all(t.strip() for t in titles.values()),
                f"unindexed arXiv references in chapters: {sorted(prose_hits - allowed_ids)}")
    elif allow_archived_titles:
        require(set(hits) <= set(titles) and all(t.strip() for t in titles.values()),
                f"unindexed arXiv references in chapters: {sorted(set(hits) - set(titles))}")
    else:
        require(set(hits) == set(titles) and all(t.strip() for t in titles.values()),
                f"review title index changes: {sorted(set(hits) ^ set(titles))}")
    one_sided = [base for base, rows in hits.items() if {r["language"] for r in rows} != {"zh", "en"}]
    require(not one_sided, f"one-sided reference IDs: {sorted(one_sided)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true", help="validate offline links between local records")
    group.add_argument("--upstream", metavar="ID")
    group.add_argument("--list-upstreams", action="store_true")
    group.add_argument("--reference", metavar="ARXIV_ID")
    group.add_argument("--claim", metavar="ID")
    group.add_argument("--list-claims", action="store_true")
    group.add_argument("--coverage", action="store_true", help="List arXiv coverage and other source locations")
    try:
        args = parser.parse_args()
        repos = upstream_rows(read_json(CH00 / "SOURCES.lock.json"), read_json("reports/upstream_readings.json"))
        if args.upstream or args.list_upstreams:
            result = repos if args.list_upstreams else repos[args.upstream]
        else:
            manifest = read_json("scripts/book_manifest.json")
            v3_active = _is_v3_active(manifest)
            docs = dict(documents(manifest))
            hits = index_references(docs, set(manifest["denylisted_arxiv_ids"]))
            titles = read_json("reports/reference_titles.json")
            allowlist = _load_verified_allowlist() if v3_active else None
            check_title_index(
                hits,
                titles,
                allow_archived_titles=bool(manifest.get("v2_architecture") or v3_active),
                verified_allowlist=allowlist,
            )
            ledger = read_json("reports/claim_readings.json")
            require(ledger.get("schema") == 2, "expected claim ledger schema 2")
            claims = claim_rows(
                ledger,
                docs,
                titles,
                repos,
                v2_archived_docs=_retired_v2_claim_docs(manifest) if v3_active else None,
            )
            from scripts.paper_readings import load_readings
            primary_ids = {ARXIV.fullmatch(r["reference"])[1] for r in claims.values()
                           if r["reference"] and r["review"] == "source_read"}
            extra = load_readings(docs, titles, primary_ids, v3_mode=v3_active)
            if args.reference:
                result = lookup(args.reference, titles, hits, claims)
                ref = ARXIV.fullmatch(result["reference"])
                item = extra.get(ref[1])
                if item and (not ref[2] or item["reference"] == ref[0]):
                    result["paper_reading"] = item
            elif args.claim or args.list_claims:
                if args.list_claims:
                    result = claims
                else:
                    resolved_id, result = resolve_claim(args.claim, claims)
                    if resolved_id != args.claim:
                        print(f"[alias {args.claim} -> claim id {resolved_id}]", file=sys.stderr)
            elif args.coverage:
                result = coverage(docs, hits, claims)
                for base, reading in extra.items():
                    if base in result["papers"]:
                        result["papers"][base]["paper_reading"] = reading
                result["counts"]["additional_readings"] = Counter(r["verdict_at_review"] for r in extra.values())
            else:
                result = dict(offline_consistency="ok", upstreams=len(repos),
                              readings=Counter(r["source_review"] for r in repos.values()),
                              reproductions=Counter(r["reproduction"] for r in repos.values()),
                              files_read_in_part=sum(len(r["files"]) for r in repos.values()),
                              indexed_titles=len(titles), claims=Counter(r["review"] for r in claims.values()),
                              primary_papers=len(primary_ids),
                              additional_readings=Counter(r["verdict_at_review"] for r in extra.values()))
        print(json.dumps(result, ensure_ascii=False, indent=None if args.check else 2))
    except (KeyError, ValueError, TypeError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
