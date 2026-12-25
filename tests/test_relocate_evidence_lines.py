"""Unit tests for scripts/relocate_evidence_lines.py (Phase 0 Work Package 2).

Covers:
- paper_readings.tsv (single-line and multi-line spans, cross-checked against paper_readings.load_readings)
- catalog_readings.tsv (all 176 D01..D88 + B01..B88 rows in HB-06)
- claim_readings.json (schema 2, text_sha256, reading_sha256, body context, cross-checked against review_evidence.claim_rows)
- --check, --dry-run, --apply, --backup, --json, --ledgers, --root
- Fail-closed guarantees (duplicate passage ambiguity, duplicate claim tokens, mutated digits/cells,
  deleted citations, claims moved under ## References or fenced code, UTF-8 BOM/bare CR rejection,
  POSIX permission preservation, path-traversal/symlink escape rejection, and all-or-nothing rollback)
- CRLF Markdown input normalization with LF-only ledger outputs
- Live repository 1,131-record check + simulated multi-paragraph insertion on copied live chapters & HB-06
"""
from __future__ import annotations

import contextlib
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import paper_readings as pr_mod
from scripts import relocate_evidence_lines as relocator
from scripts import review_evidence as re_mod

PAPER_FIELDS = list(relocator.PAPER_FIELDS)
CATALOG_COLUMNS = list(relocator.CATALOG_COLUMNS)

HB06_ZH = "codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md"
HB06_EN = "codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md"
CH01_ZH = "chapters/01_intro.md"
CH01_EN = "chapters_en/01_intro.md"


def _arxiv_abs(ref_id: str) -> str:
    return "https" + "://" + "arxiv.org/abs/" + ref_id


def independent_paper_digest(row: dict[str, str], zh_span: str, en_span: str) -> str:
    payload = [{k: row[k] for k in PAPER_FIELDS[:-1]}, [zh_span, en_span]]
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()


def independent_catalog_digest(row: dict[str, str], zh_line: str, en_line: str) -> str:
    payload = [{k: row[k] for k in CATALOG_COLUMNS[:-1]}, [zh_line, en_line]]
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()


def independent_claim_digest(row: dict) -> str:
    filtered = {
        k: v
        for k, v in row.items()
        if k not in ("reading_sha256", "locations", "recorded_on")
    }
    return hashlib.sha256(
        json.dumps(filtered, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_lines_lf(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").replace("\r\n", "\n").splitlines()


def extract_span(root: Path, loc: str) -> str:
    rel, span = loc.rsplit(":", 1)
    lines = read_lines_lf(root / rel)
    if "-" in span:
        s_str, e_str = span.split("-", 1)
        start, end = int(s_str), int(e_str)
    else:
        start = end = int(span)
    return "\n".join(lines[start - 1 : end])


def write_tsv_lf(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames, delimiter="\t", lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: row[k] for k in fieldnames})
    path.write_bytes(buf.getvalue().encode("utf-8"))


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t", strict=True))


def write_json_lf(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(obj, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))


def snapshot_ledgers(root: Path) -> dict[str, bytes]:
    return {
        name: (root / "reports" / name).read_bytes()
        for name in ("paper_readings.tsv", "catalog_readings.tsv", "claim_readings.json")
        if (root / "reports" / name).exists()
    }


def run_cli(argv: list[str]) -> tuple[int, str, str]:
    stdout = io.StringIO()
    stderr = io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        rc = relocator.main(argv)
    return rc, stdout.getvalue(), stderr.getvalue()


def insert_lines_at(path: Path, index: int, new_lines: list[str], eol: str = "\n") -> None:
    lines = read_lines_lf(path)
    lines[index:index] = new_lines
    path.write_bytes((eol.join(lines) + eol).encode("utf-8"))


def make_synthetic_workspace(root: Path, *, persist_claim_locations: bool = False) -> None:
    for rel_dir in (
        "scripts",
        "chapters",
        "chapters_en",
        "codes/chapters/ch00/research",
        "codes/chapters/ch00/research_en",
        "reports",
    ):
        (root / rel_dir).mkdir(parents=True, exist_ok=True)

    manifest = {
        "chapters": [{"id": "ch01", "file": "01_intro.md", "authored": True}],
        "research_handbooks": [
            {"id": "hb06", "file": "06_benchmarks_errata_and_licenses.md", "authored": True}
        ],
        "denylisted_arxiv_ids": [],
        "retired_acronyms": [],
    }
    write_json_lf(root / "scripts" / "book_manifest.json", manifest)

    titles = {
        "1706.03762": "Attention Is All You Need",
        "2006.11477": "Conformer: Convolution-augmented Transformer for Speech Recognition",
        "2311.16502": "MMMU: A Massive Multi-discipline Multimodal Understanding Benchmark",
        "2409.12345": "Synthetic Omni Model Throughput Study",
    }
    write_json_lf(root / "reports" / "reference_titles.json", titles)

    ch01_zh_lines = [
        "# 第 1 章 引言",
        "",
        "本章用耐心的方式介绍全模态模型的基本模块。",
        "我们先从注意力机制与音频帧率讲起。",
        "下面给出第一条单行论文核读引文：",
        "Transformer 架构在 2017 年提出，核心是缩放点积自注意力（arXiv:1706.03762v7）。",
        "",
        "过渡说明：接下来是一段跨 5 行的多行论文引证区间。",
        "第 1 行：卷积与自注意力的混合编码器称为 Conformer。",
        "第 2 行：局部深度可分离卷积负责捕捉短时声学共振峰。",
        "第 3 行：全局多头自注意力负责建模跨音节长程依赖。",
        "第 4 行：Macaron 双半步前馈网络夹住中间两层模块。",
        "第 5 行：该结构成为主流语音编码器基线（arXiv:2006.11477v1）。",
        "",
        "命题声明：基准 ModelX 吞吐量达到 2.3x，延迟降低 41%（8xA100，arXiv:2409.12345v2）。",
        "",
        "## 参考文献",
        "",
        "1. Vaswani et al. arXiv:1706.03762v7",
        "2. Gulati et al. arXiv:2006.11477v1",
        "3. Synthetic et al. arXiv:2409.12345v2",
    ]
    ch01_en_lines = [
        "# Chapter 1 Introduction",
        "",
        "This chapter introduces core omni-modal modules step by step.",
        "We begin with attention mechanisms and acoustic frame rates.",
        "Below is our first single-line tracked paper citation:",
        "The Transformer architecture introduced scaled dot-product self-attention in 2017 (arXiv:1706.03762v7).",
        "",
        "Transition: the next block is a five-line tracked paper span.",
        "Line 1: Conformer combines local convolution with global self-attention.",
        "Line 2: Depthwise separable convolutions capture short-term formant cues.",
        "Line 3: Multi-head self-attention models long-range syllabic dependencies.",
        "Line 4: Macaron half-step feed-forward layers sandwich the core blocks.",
        "Line 5: This design became a standard speech encoder baseline (arXiv:2006.11477v1).",
        "",
        "Empirical claim: ModelX reaches 2.3x throughput and 41% lower latency on 8xA100 (arXiv:2409.12345v2).",
        "",
        "## References",
        "",
        "1. Vaswani et al. arXiv:1706.03762v7",
        "2. Gulati et al. arXiv:2006.11477v1",
        "3. Synthetic et al. arXiv:2409.12345v2",
    ]
    (root / CH01_ZH).write_bytes(("\n".join(ch01_zh_lines) + "\n").encode("utf-8"))
    (root / CH01_EN).write_bytes(("\n".join(ch01_en_lines) + "\n").encode("utf-8"))

    hb06_zh_lines = [
        "# HB-06 基准测试、勘误与许可证",
        "",
        "HB-06 引证：多学科评测集勘误共记录 12 处标签修订（arXiv:2311.16502v4）。",
        "",
        "| 编号 | 名称 | 来源 | 结论 |",
        "|---|---|---|---|",
    ]
    hb06_en_lines = [
        "# HB-06 Benchmarks, Errata, and Licenses",
        "",
        "HB-06 citation: benchmark errata notes document 12 label corrections (arXiv:2311.16502v4).",
        "",
        "| ID | Name | Source | Finding |",
        "|---|---|---|---|",
    ]

    base_hb_url = _arxiv_abs("2311.16502v4")
    catalog_rows: list[dict[str, str]] = []
    for prefix in ("D", "B"):
        for idx in range(1, 89):
            cid = f"{prefix}{idx:02d}"
            line_no = len(hb06_zh_lines) + 1
            name = f"BenchItem-{cid}"
            zh_row = f"| **{cid}** | {name} | {base_hb_url} | 中文条目 {cid} 已核验 |"
            en_row = f"| **{cid}** | {name} | {base_hb_url} | English row {cid} verified |"
            hb06_zh_lines.append(zh_row)
            hb06_en_lines.append(en_row)
            row = {
                "id": cid,
                "zh": f"{HB06_ZH}:{line_no}",
                "en": f"{HB06_EN}:{line_no}",
                "name": name,
                "source": f"{base_hb_url}#{cid}",
                "locator": f"Table 1 row {cid}",
                "finding": f"Verified {cid} metadata and license",
                "scope": "source_read",
            }
            row["reading_sha256"] = independent_catalog_digest(row, zh_row, en_row)
            catalog_rows.append(row)

    (root / HB06_ZH).write_bytes(("\n".join(hb06_zh_lines) + "\n").encode("utf-8"))
    (root / HB06_EN).write_bytes(("\n".join(hb06_en_lines) + "\n").encode("utf-8"))

    paper_rows: list[dict[str, str]] = []
    for zh_ref, en_ref, ref_id, loc, claim, boundary in (
        (
            f"{CH01_ZH}:6",
            f"{CH01_EN}:6",
            "1706.03762v7",
            "Section 3.2",
            "Transformer introduces scaled dot-product self-attention.",
            "Architecture definition only.",
        ),
        (
            f"{CH01_ZH}:9-13",
            f"{CH01_EN}:9-13",
            "2006.11477v1",
            "Section 2",
            "Conformer sandwiches conv and multi-head attention between Macaron FFN layers.",
            "Encoder structure only.",
        ),
        (
            f"{HB06_ZH}:3",
            f"{HB06_EN}:3",
            "2311.16502v4",
            "Appendix B",
            "Errata notes document 12 label corrections.",
            "Errata count only.",
        ),
    ):
        row = {
            "zh": zh_ref,
            "en": en_ref,
            "reference": ref_id,
            "source": _arxiv_abs(ref_id),
            "locator": loc,
            "claim": claim,
            "boundary": boundary,
            "verdict_at_review": "supported",
            "passage": "unchanged",
        }
        row["reading_sha256"] = independent_paper_digest(
            row,
            extract_span(root, zh_ref),
            extract_span(root, en_ref),
        )
        paper_rows.append(row)

    write_tsv_lf(root / "reports" / "paper_readings.tsv", PAPER_FIELDS, paper_rows)
    write_tsv_lf(root / "reports" / "catalog_readings.tsv", CATALOG_COLUMNS, catalog_rows)

    claim_row: dict[str, object] = {
        "id": "C01-01",
        "document": "ch01",
        "statement": "ModelX reaches 2.3x throughput and 41% lower latency on 8xA100.",
        "boundary": "Measured at batch size 16 on 8xA100 SXM.",
        "locator": "Table 2, p. 6",
        "review": "source_read",
        "reference": "2409.12345v2",
        "source": _arxiv_abs("2409.12345v2"),
        "same_line": ["ModelX", "2.3x", "41%", "8xA100"],
        "ordered": True,
        "text_sha256": {
            "zh": sha256_text(ch01_zh_lines[14]),
            "en": sha256_text(ch01_en_lines[14]),
        },
    }
    if persist_claim_locations:
        claim_row["locations"] = [f"{CH01_ZH}:15", f"{CH01_EN}:15"]
    claim_row["reading_sha256"] = independent_claim_digest(claim_row)
    write_json_lf(
        root / "reports" / "claim_readings.json",
        {"schema": 2, "recorded_on": "2026-12-19", "claims": [claim_row]},
    )


def _load_docs_for_verifiers(root: Path) -> tuple[dict, dict[str, str]]:
    manifest = json.loads((root / "scripts" / "book_manifest.json").read_text(encoding="utf-8"))
    docs = {}
    for group_key, zh_dir, en_dir in (
        ("chapters", "chapters", "chapters_en"),
        ("research_handbooks", "codes/chapters/ch00/research", "codes/chapters/ch00/research_en"),
    ):
        for doc in manifest[group_key]:
            for lang, folder in (("zh", zh_dir), ("en", en_dir)):
                rel = f"{folder}/{doc['file']}"
                docs[(doc["id"], lang)] = (rel, read_lines_lf(root / rel))
    titles = json.loads((root / "reports" / "reference_titles.json").read_text(encoding="utf-8"))
    return docs, titles


class TestRelocateEvidenceLines(unittest.TestCase):
    def test_check_passes_on_clean_unshifted_workspace(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_synthetic_workspace(root)
            before = snapshot_ledgers(root)
            for mode in ("--check", "--dry-run", "--apply"):
                rc, _out, err = run_cli(["--root", str(root), "--ledgers", "all", mode])
                self.assertEqual(rc, 0, msg=f"{mode} failed: {err}")
                self.assertEqual(snapshot_ledgers(root), before)

    def test_multi_paragraph_insertions_relocate_single_and_multiline_paper_spans(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_synthetic_workspace(root, persist_claim_locations=True)
            before_paper = (root / "reports" / "paper_readings.tsv").read_bytes()

            top_zh = [f"初学者铺垫段落 ZH-{i}" if i % 4 else "" for i in range(1, 15)]
            top_en = [f"Beginner intuition paragraph EN-{i}" if i % 4 else "" for i in range(1, 20)]
            insert_lines_at(root / CH01_ZH, 2, top_zh)
            insert_lines_at(root / CH01_EN, 2, top_en)

            mid_zh = ["", "中间桥梁解释一。", "", "中间桥梁解释二。", ""]
            mid_en = ["", "Bridge note one.", "", "Bridge note two.", ""]
            insert_lines_at(root / CH01_ZH, 6 + 14, mid_zh)
            insert_lines_at(root / CH01_EN, 6 + 19, mid_en)

            rc, _out, _err = run_cli(["--root", str(root), "--ledgers", "all", "--check"])
            self.assertEqual(rc, 1)

            rc, _out, err = run_cli(["--root", str(root), "--ledgers", "all", "--dry-run"])
            self.assertEqual(rc, 0, msg=err)
            self.assertEqual((root / "reports" / "paper_readings.tsv").read_bytes(), before_paper)

            rc, _out, err = run_cli(["--root", str(root), "--ledgers", "all", "--apply"])
            self.assertEqual(rc, 0, msg=err)

            rows = read_tsv(root / "reports" / "paper_readings.tsv")
            by_ref = {r["reference"]: r for r in rows}
            self.assertEqual(by_ref["1706.03762v7"]["zh"], f"{CH01_ZH}:20")
            self.assertEqual(by_ref["1706.03762v7"]["en"], f"{CH01_EN}:25")
            self.assertEqual(by_ref["2006.11477v1"]["zh"], f"{CH01_ZH}:28-32")
            self.assertEqual(by_ref["2006.11477v1"]["en"], f"{CH01_EN}:33-37")

            docs, titles = _load_docs_for_verifiers(root)
            claim_ledger = json.loads((root / "reports" / "claim_readings.json").read_text(encoding="utf-8"))
            claims = re_mod.claim_rows(claim_ledger, docs, titles, repos={})
            self.assertEqual(claims["C01-01"]["locations"], [f"{CH01_ZH}:34", f"{CH01_EN}:39"])
            loaded_papers = pr_mod.load_readings(
                docs,
                titles,
                already_read={"2409.12345"},
                path=root / "reports" / "paper_readings.tsv",
            )
            self.assertEqual(set(loaded_papers), {"1706.03762", "2006.11477", "2311.16502"})

            rc, _out, err = run_cli(["--root", str(root), "--ledgers", "all", "--check"])
            self.assertEqual(rc, 0, msg=err)

    def test_hb06_dual_ledger_simultaneous_relocation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_synthetic_workspace(root)

            preamble_zh = [f"HB-06 导读说明第 {i} 行" if i % 5 else "" for i in range(1, 26)]
            preamble_en = [f"HB-06 intro line {i}" if i % 5 else "" for i in range(1, 31)]
            insert_lines_at(root / HB06_ZH, 1, preamble_zh)
            insert_lines_at(root / HB06_EN, 1, preamble_en)

            rc, _out, err = run_cli(["--root", str(root), "--ledgers", "catalog,paper", "--apply"])
            self.assertEqual(rc, 0, msg=err)

            cat_rows = read_tsv(root / "reports" / "catalog_readings.tsv")
            self.assertEqual(len(cat_rows), 176)
            d01 = next(r for r in cat_rows if r["id"] == "D01")
            self.assertEqual(d01["zh"], f"{HB06_ZH}:32")
            self.assertEqual(d01["en"], f"{HB06_EN}:37")

            from scripts import review_benchmark_cells as rbc

            with mock.patch.object(rbc, "ROOT", root):
                verified_cat = rbc.catalog_readings(path=root / "reports" / "catalog_readings.tsv")
            self.assertEqual(len(verified_cat), 176)

            paper_rows = read_tsv(root / "reports" / "paper_readings.tsv")
            hb_paper = next(r for r in paper_rows if r["reference"] == "2311.16502v4")
            self.assertEqual(hb_paper["zh"], f"{HB06_ZH}:28")
            self.assertEqual(hb_paper["en"], f"{HB06_EN}:33")

    def test_crlf_markdown_inputs_preserve_lf_ledgers_and_digests(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_synthetic_workspace(root, persist_claim_locations=True)
            insert_lines_at(root / CH01_ZH, 2, ["新段落一。", "新段落二。", ""], eol="\r\n")
            insert_lines_at(root / CH01_EN, 2, ["New para 1.", "New para 2.", ""], eol="\r\n")
            self.assertIn(b"\r\n", (root / CH01_ZH).read_bytes())

            rc, _out, err = run_cli(["--root", str(root), "--ledgers", "all", "--apply"])
            self.assertEqual(rc, 0, msg=err)
            for name in ("paper_readings.tsv", "catalog_readings.tsv", "claim_readings.json"):
                self.assertNotIn(b"\r", (root / "reports" / name).read_bytes())

            rc, _out, err = run_cli(["--root", str(root), "--ledgers", "all", "--check"])
            self.assertEqual(rc, 0, msg=err)

    def test_utf8_bom_and_bare_cr_rejected_safely(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_synthetic_workspace(root)
            before = snapshot_ledgers(root)
            orig = (root / CH01_ZH).read_bytes()

            (root / CH01_ZH).write_bytes(b"\xef\xbb\xbf" + orig)
            rc, _out, _err = run_cli(["--root", str(root), "--ledgers", "paper", "--apply"])
            self.assertEqual(rc, 1)
            self.assertEqual(snapshot_ledgers(root), before)

            (root / CH01_ZH).write_bytes(b"bad\rline\n" + orig)
            rc, _out, _err = run_cli(["--root", str(root), "--ledgers", "paper", "--apply"])
            self.assertEqual(rc, 1)
            self.assertEqual(snapshot_ledgers(root), before)

    def test_duplicate_identical_passage_fails_closed_without_guessing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_synthetic_workspace(root)
            before = (root / "reports" / "paper_readings.tsv").read_bytes()

            dup = "Transformer 架构在 2017 年提出，核心是缩放点积自注意力（arXiv:1706.03762v7）。"
            insert_lines_at(root / CH01_ZH, 2, [dup, ""])

            for mode in ("--check", "--dry-run", "--apply"):
                rc, _out, err = run_cli(["--root", str(root), "--ledgers", "paper", mode])
                self.assertEqual(rc, 1)
                self.assertIn("ambiguous", err)
                self.assertEqual((root / "reports" / "paper_readings.tsv").read_bytes(), before)

    def test_duplicate_claim_same_line_tokens_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_synthetic_workspace(root)
            before = snapshot_ledgers(root)

            dup_en = "Recap: ModelX delivers 2.3x throughput and 41% lower latency on 8xA100."
            insert_lines_at(root / CH01_EN, 2, [dup_en, ""])

            for mode in ("--check", "--dry-run", "--apply"):
                rc, _out, err = run_cli(["--root", str(root), "--ledgers", "claim", mode])
                self.assertEqual(rc, 1)
                self.assertIn("ambiguous", err)
                self.assertEqual(snapshot_ledgers(root), before)

    def test_mutated_cited_passage_or_catalog_row_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_synthetic_workspace(root)
            before = snapshot_ledgers(root)

            mutated_ch = (root / CH01_ZH).read_text(encoding="utf-8").replace("2017 年", "2018 年", 1)
            (root / CH01_ZH).write_bytes(mutated_ch.encode("utf-8"))
            rc, _out, _err = run_cli(["--root", str(root), "--ledgers", "paper", "--apply"])
            self.assertEqual(rc, 1)
            self.assertEqual(snapshot_ledgers(root), before)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_synthetic_workspace(root)
            before = snapshot_ledgers(root)

            mutated_hb = (root / HB06_EN).read_text(encoding="utf-8").replace(
                "English row D01 verified", "English row D01 altered", 1
            )
            (root / HB06_EN).write_bytes(mutated_hb.encode("utf-8"))
            rc, _out, _err = run_cli(["--root", str(root), "--ledgers", "catalog", "--apply"])
            self.assertEqual(rc, 1)
            self.assertEqual(snapshot_ledgers(root), before)

    def test_deleted_citation_or_claim_moved_to_references_or_code_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_synthetic_workspace(root)
            before = snapshot_ledgers(root)

            lines = read_lines_lf(root / CH01_EN)
            claim_line = lines.pop(14)
            ref_idx = lines.index("## References")
            lines.insert(ref_idx + 1, claim_line)
            (root / CH01_EN).write_bytes(("\n".join(lines) + "\n").encode("utf-8"))

            rc, _out, _err = run_cli(["--root", str(root), "--ledgers", "claim", "--apply"])
            self.assertEqual(rc, 1)
            self.assertEqual(snapshot_ledgers(root), before)

            lines2 = read_lines_lf(root / CH01_ZH)
            lines2[14:15] = ["```text", lines2[14], "```"]
            (root / CH01_ZH).write_bytes(("\n".join(lines2) + "\n").encode("utf-8"))
            rc2, _out2, _err2 = run_cli(["--root", str(root), "--ledgers", "claim", "--apply"])
            self.assertEqual(rc2, 1)

    def test_line_inserted_inside_multiline_span_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_synthetic_workspace(root)
            before = snapshot_ledgers(root)

            insert_lines_at(root / CH01_ZH, 10, ["插入在引证跨度内部的一行。"])
            rc, _out, _err = run_cli(["--root", str(root), "--ledgers", "paper", "--apply"])
            self.assertEqual(rc, 1)
            self.assertEqual(snapshot_ledgers(root), before)

    def test_all_or_nothing_atomic_transaction_and_os_replace_rollback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_synthetic_workspace(root)

            insert_lines_at(root / HB06_ZH, 1, ["导读补充。", ""])
            insert_lines_at(root / HB06_EN, 1, ["Intro addition.", ""])
            (root / CH01_ZH).write_bytes(
                (root / CH01_ZH).read_text(encoding="utf-8").replace("2017 年", "2019 年", 1).encode("utf-8")
            )
            before_cat = (root / "reports" / "catalog_readings.tsv").read_bytes()

            rc, _out, _err = run_cli(["--root", str(root), "--ledgers", "all", "--apply"])
            self.assertEqual(rc, 1)
            self.assertEqual((root / "reports" / "catalog_readings.tsv").read_bytes(), before_cat)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_synthetic_workspace(root)
            insert_lines_at(root / CH01_ZH, 1, ["导读补充。", ""])
            insert_lines_at(root / HB06_ZH, 1, ["导读补充。", ""])
            before = snapshot_ledgers(root)

            real_write = relocator._atomic_write_bytes
            calls = {"n": 0}

            def flaky_write(target: Path, data: bytes) -> None:
                calls["n"] += 1
                if calls["n"] == 2:
                    raise OSError("simulated disk full on second ledger")
                real_write(target, data)

            with mock.patch.object(relocator, "_atomic_write_bytes", side_effect=flaky_write):
                rep = relocator.relocate_workspace(root, ledgers=("paper", "catalog"), mode="apply")
            self.assertEqual(rep.status, "error")
            self.assertEqual(snapshot_ledgers(root), before)

    def test_backup_and_json_output_and_subprocess_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_synthetic_workspace(root)
            pre_paper = (root / "reports" / "paper_readings.tsv").read_bytes()
            pre_cat = (root / "reports" / "catalog_readings.tsv").read_bytes()

            insert_lines_at(root / CH01_ZH, 2, ["导读一。", ""])
            insert_lines_at(root / HB06_ZH, 1, ["导读二。", ""])

            rc_dry, out_dry, _ = run_cli(
                ["--root", str(root), "--ledgers", "paper,catalog", "--dry-run", "--json"]
            )
            self.assertEqual(rc_dry, 0)
            payload = json.loads(out_dry)
            self.assertEqual(payload["status"], "needs_relocation")
            self.assertEqual(payload["relocated_count"], 2 + 1 + 176)

            res = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts" / "relocate_evidence_lines.py"),
                    "--root",
                    str(root),
                    "--ledgers",
                    "paper,catalog",
                    "--apply",
                    "--backup",
                    "--quiet",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            self.assertEqual((root / "reports" / "paper_readings.tsv.bak").read_bytes(), pre_paper)
            self.assertEqual((root / "reports" / "catalog_readings.tsv.bak").read_bytes(), pre_cat)

    def test_live_repository_ledgers_pass_check_and_simulated_copy_shift(self) -> None:
        if not (ROOT / "reports" / "paper_readings.tsv").is_file():
            self.skipTest("Live repository ledgers not present")

        rep = relocator.relocate_workspace(ROOT, ledgers=("paper", "catalog", "claim"), mode="check")
        self.assertEqual(rep.status, "ok", msg=f"Live errors: {rep.errors}")
        self.assertEqual(rep.ledgers["paper"].total_count, 802)
        self.assertEqual(rep.ledgers["catalog"].total_count, 176)
        self.assertEqual(rep.ledgers["claim"].total_count, 92)

        with tempfile.TemporaryDirectory() as tmp:
            troot = Path(tmp)
            for rel_dir in (
                "scripts",
                "codes/chapters/ch00/research",
                "codes/chapters/ch00/research_en",
                "reports",
            ):
                (troot / rel_dir).mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / "scripts/book_manifest.json", troot / "scripts/book_manifest.json")
            shutil.copyfile(ROOT / HB06_ZH, troot / HB06_ZH)
            shutil.copyfile(ROOT / HB06_EN, troot / HB06_EN)
            shutil.copyfile(ROOT / "reports/catalog_readings.tsv", troot / "reports/catalog_readings.tsv")

            live_papers = read_tsv(ROOT / "reports/paper_readings.tsv")
            hb06_papers = [r for r in live_papers if r["zh"].startswith(HB06_ZH + ":")]
            self.assertGreater(len(hb06_papers), 0)
            write_tsv_lf(troot / "reports/paper_readings.tsv", PAPER_FIELDS, hb06_papers)

            insert_lines_at(troot / HB06_ZH, 4, [f"初学者导读行 {i}" if i % 3 else "" for i in range(40)])
            insert_lines_at(troot / HB06_EN, 4, [f"Beginner guide line {i}" if i % 3 else "" for i in range(32)])

            rc, _out, err = run_cli(["--root", str(troot), "--ledgers", "paper,catalog", "--apply"])
            self.assertEqual(rc, 0, msg=err)
            rc_chk, _out2, err2 = run_cli(["--root", str(troot), "--ledgers", "paper,catalog", "--check"])
            self.assertEqual(rc_chk, 0, msg=err2)

    @unittest.skipUnless(
        os.name == "posix",
        "POSIX permission bits (0o644 / 0o600) are not supported on Windows NTFS",
    )
    def test_posix_permissions_preserved_on_apply_and_backup(self) -> None:
        for target_mode in (0o644, 0o600):
            with self.subTest(mode=oct(target_mode)), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                make_synthetic_workspace(root)
                paper_path = root / "reports" / "paper_readings.tsv"
                paper_path.chmod(target_mode)
                insert_lines_at(root / CH01_ZH, 2, ["POSIX 权限保持专项测试。", ""])

                rc, _out, err = run_cli(
                    ["--root", str(root), "--ledgers", "paper", "--apply", "--backup"]
                )
                self.assertEqual(rc, 0, msg=err)
                self.assertEqual(paper_path.stat().st_mode & 0o777, target_mode)
                bak_path = root / "reports" / "paper_readings.tsv.bak"
                self.assertEqual(bak_path.stat().st_mode & 0o777, target_mode)

    @staticmethod
    def _is_posix_fs() -> bool:
        return os.name == "posix"

    def test_posix_permissions_preserved_and_traversal_or_symlink_escape_blocked(self) -> None:
        is_posix = self._is_posix_fs()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_synthetic_workspace(root)
            paper_path = root / "reports" / "paper_readings.tsv"
            paper_path.chmod(0o644)
            insert_lines_at(root / CH01_ZH, 2, ["权限保持测试段落。", ""])

            rc, _out, err = run_cli(["--root", str(root), "--ledgers", "paper", "--apply"])
            self.assertEqual(rc, 0, msg=err)
            if is_posix:
                self.assertEqual(paper_path.stat().st_mode & 0o777, 0o644)
            else:
                self.assertTrue(os.access(paper_path, os.R_OK | os.W_OK))

            insert_lines_at(root / CH01_ZH, 2, ["第二次移动。", ""])
            for bad_suffix in ("/../escaped.bak", "\\..\\escaped.bak"):
                rc_bad_bak, _o, _err_bak = run_cli(
                    [
                        "--root",
                        str(root),
                        "--ledgers",
                        "paper",
                        "--apply",
                        "--backup",
                        "--backup-suffix",
                        bad_suffix,
                    ]
                )
                self.assertNotEqual(rc_bad_bak, 0)
                self.assertFalse((root / "escaped.bak").exists())

            for bad_rel in ("../outside_intro.md", "chapters\\01_intro.md"):
                with self.assertRaises(ValueError):
                    relocator._resolve_under_root(root, bad_rel)

            with tempfile.TemporaryDirectory() as outside_tmp:
                outside_md = Path(outside_tmp) / "outside_intro.md"
                saved_bytes = (root / CH01_ZH).read_bytes()
                outside_md.write_bytes(saved_bytes)
                (root / CH01_ZH).unlink()
                symlink_created = False
                try:
                    (root / CH01_ZH).symlink_to(outside_md)
                    symlink_created = True
                except (OSError, NotImplementedError) as exc:
                    # Unprivileged Windows accounts without SeCreateSymbolicLinkPrivilege
                    # raise WinError 1314; POSIX and privileged Windows runners must NEVER skip.
                    if is_posix or getattr(exc, "winerror", None) != 1314:
                        raise
                    (root / CH01_ZH).write_bytes(saved_bytes)

                if symlink_created:
                    rc_sym, _o2, err_sym = run_cli(
                        ["--root", str(root), "--ledgers", "paper", "--check"]
                    )
                    self.assertEqual(rc_sym, 1)
                    self.assertTrue(err_sym)
                else:
                    real_resolve = Path.resolve
                    escaped_target = real_resolve(outside_md)
                    target_ch01 = root.resolve() / Path(CH01_ZH)

                    def fake_resolve(self_path: Path, *args: object, **kwargs: object) -> Path:
                        if self_path == target_ch01:
                            return escaped_target
                        return real_resolve(self_path, *args, **kwargs)

                    with mock.patch.object(Path, "resolve", fake_resolve):
                        rc_sym, _o2, err_sym = run_cli(
                            ["--root", str(root), "--ledgers", "paper", "--check"]
                        )
                    self.assertEqual(rc_sym, 1)
                    self.assertTrue(err_sym)

    def test_claim_locations_dict_schema_relocated_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_synthetic_workspace(root, persist_claim_locations=False)
            claim_path = root / "reports" / "claim_readings.json"
            payload = json.loads(claim_path.read_text(encoding="utf-8"))
            payload["claims"][0]["locations"] = {
                "zh": f"{CH01_ZH}:15",
                "en": f"{CH01_EN}:15",
            }
            payload["claims"][0]["reading_sha256"] = independent_claim_digest(payload["claims"][0])
            write_json_lf(claim_path, payload)

            insert_lines_at(root / CH01_ZH, 2, ["字典格式位置重定位测试。", "", "再来一行。"])
            insert_lines_at(root / CH01_EN, 2, ["Dict locations relocation test.", ""])

            rc_chk, _o1, _e1 = run_cli(["--root", str(root), "--ledgers", "claim", "--check"])
            self.assertEqual(rc_chk, 1)

            rc_app, _o2, err_app = run_cli(["--root", str(root), "--ledgers", "claim", "--apply"])
            self.assertEqual(rc_app, 0, msg=err_app)

            updated = json.loads(claim_path.read_text(encoding="utf-8"))
            locs = updated["claims"][0]["locations"]
            self.assertIsInstance(locs, dict)
            self.assertEqual(locs, {"zh": f"{CH01_ZH}:18", "en": f"{CH01_EN}:17"})
            self.assertEqual(
                updated["claims"][0]["reading_sha256"],
                independent_claim_digest(updated["claims"][0]),
            )

    def test_windows_nt_mode_and_unprivileged_symlink_fallback_simulation(self) -> None:
        win_perm_err = OSError(1314, "A required privilege is not held by the client")
        win_perm_err.winerror = 1314  # type: ignore[attr-defined]
        with (
            mock.patch.object(self, "_is_posix_fs", return_value=False),
            mock.patch.object(Path, "symlink_to", side_effect=win_perm_err),
        ):
            self.test_posix_permissions_preserved_and_traversal_or_symlink_escape_blocked()


if __name__ == "__main__":
    unittest.main()
