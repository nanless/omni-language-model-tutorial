#!/usr/bin/env python3
"""Unified semantic CLI router (`omni-lab`) for the 26-chapter Omni LM Tutorial.

Implements Option B from the master improvement plan: keeps the physical backward-compatible
``codes/chapters/chXX`` package directories untouched while exposing a single, current-edition
semantic interface driven by ``scripts/book_manifest.json``.

Usage:
    python3 scripts/omni_lab.py list [--lang zh|en] [--json]
    python3 scripts/omni_lab.py labs [--lang zh|en] [--json]
    python3 scripts/omni_lab.py run <chXX|appendix_a|appendix_b|appendix_c|E??-??|C??> [extra_args...]
    python3 scripts/omni_lab.py audio <chXX|all> [--lang zh|en] [--list-only] [--check] [--json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any
import unicodedata

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = REPO_ROOT / "scripts" / "book_manifest.json"

_EXERCISE_TOKEN_RE = re.compile(r"^E(\d{2})-\d{2}$", re.IGNORECASE)
_TRIAGE_CARD_RE = re.compile(r"^C(\d{2})$", re.IGNORECASE)
# Appendix C Gate 3 theorem verifier keys: 23.1..23.6 (and legacy 21-chapter aliases 21.1..21.6).
_GATE3_SEC_RE = re.compile(r"^(?:23|21)\.[1-6]$")

_BROWSER_LAB_CHAPTERS: dict[str, str] = {
    "lab01": "Ch 00a / Ch 03",
    "lab02": "Ch 06",
    "lab03": "Ch 05",
    "lab04": "Ch 00a / Ch 09",
    "lab05": "Ch 13",
    "lab06": "Ch 14 / Ch 18",
}


def _load_manifest() -> dict[str, Any]:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def _display_width(text: str) -> int:
    width = 0
    for ch in text:
        if unicodedata.combining(ch):
            continue
        width += 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
    return width


def _pad(text: str, width: int) -> str:
    return text + " " * max(0, width - _display_width(text))


def _runner_module_for_chapter(entry: dict[str, Any]) -> str | None:
    cid = str(entry["id"])
    pkg = entry.get("code_pkg")
    if cid == "quickstart":
        return "codes.chapters.ch00.quickstart_demo"
    if not pkg:
        return None
    if pkg == "ch00":
        return "codes.chapters.ch00.chapter00_exercises"
    if pkg == "appendix_a":
        return "codes.chapters.appendix_a.verify_appendix_a"
    if pkg == "appendix_b":
        return "codes.chapters.appendix_b.verify_appendix_b"
    if pkg == "appendix_c":
        return "codes.chapters.appendix_c.verify_gate3"
    if re.fullmatch(r"ch\d{2}", str(pkg)):
        return f"codes.chapters.{pkg}.chapter{pkg[2:]}_experiments"
    return None


def _exercise_prefix_for_chapter(entry: dict[str, Any]) -> str:
    cid = str(entry["id"])
    topic_no = int(entry.get("topic_no", -99))
    if cid == "overview":
        return "-"
    if cid == "quickstart":
        return "Quickstart"
    if cid == "appendix_a":
        return "E21-01..15"
    if cid == "appendix_b":
        return "E22-01..12 / C01..C08"
    if cid == "appendix_c":
        return "E23-01..06 (23.1..23.6)"
    if 0 <= topic_no <= 20:
        return f"E{topic_no:02d}-*"
    return "-"


def _audio_dir_for_pkg(code_pkg: str | None) -> Path | None:
    if not code_pkg:
        return None
    audio_dir = REPO_ROOT / "codes" / "chapters" / str(code_pkg) / "audio"
    manifest_file = audio_dir / "MANIFEST.json"
    return audio_dir if manifest_file.is_file() else None


def _audio_script_module_for_pkg(code_pkg: str | None) -> str | None:
    if not code_pkg or not re.fullmatch(r"ch\d{2}", str(code_pkg)):
        return None
    script_path = REPO_ROOT / "codes" / "chapters" / str(code_pkg) / "examples" / f"generate_{code_pkg}_audio.py"
    if script_path.is_file():
        return f"codes.chapters.{code_pkg}.examples.generate_{code_pkg}_audio"
    return None


def _load_audio_manifest_files(audio_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    data = json.loads((audio_dir / "MANIFEST.json").read_text(encoding="utf-8"))
    raw_files = data.get("files") or data.get("clips") or data.get("assets") or []
    entries: list[dict[str, Any]] = []
    if isinstance(raw_files, dict):
        for name, meta in raw_files.items():
            item = dict(meta) if isinstance(meta, dict) else {"description": str(meta)}
            item.setdefault("filename", name)
            entries.append(item)
    elif isinstance(raw_files, list):
        for item in raw_files:
            if isinstance(item, dict):
                normalized = dict(item)
                normalized.setdefault(
                    "filename",
                    normalized.get("name") or normalized.get("file") or "",
                )
                entries.append(normalized)
    return data, entries


def build_chapter_catalog(manifest: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Build normalized chapter catalog joining manifest rows, runners, prefixes, and audio bundles."""
    data = manifest if manifest is not None else _load_manifest()
    rows: list[dict[str, Any]] = []
    for ch in data.get("chapters", []):
        pkg = ch.get("code_pkg")
        audio_dir = _audio_dir_for_pkg(pkg) if ch["id"] != "quickstart" else None
        audio_count = 0
        if audio_dir is not None:
            _, files = _load_audio_manifest_files(audio_dir)
            audio_count = len(files)
        rows.append(
            {
                "id": ch["id"],
                "topic_no": ch["topic_no"],
                "file": ch["file"],
                "title_zh": ch["title_zh"],
                "title_en": ch["title_en"],
                "code_pkg": pkg,
                "exercise_prefix": _exercise_prefix_for_chapter(ch),
                "runner_module": _runner_module_for_chapter(ch),
                "audio_pkg": pkg if audio_dir is not None else None,
                "audio_wav_count": audio_count,
                "audio_guide_module": _audio_script_module_for_pkg(pkg) if audio_dir is not None else None,
            }
        )
    return rows


def build_labs_catalog(
    manifest: dict[str, Any] | None = None,
    *,
    host: str = "127.0.0.1",
    port: int = 8877,
) -> dict[str, Any]:
    """Build normalized catalog of all 14 browser interactive tools (6 labs + 8 micro-simulators)."""
    data = manifest if manifest is not None else _load_manifest()
    base = f"http://{host}:{port}"
    tools: list[dict[str, Any]] = []

    for idx, lab in enumerate(data.get("browser_labs", []), start=1):
        lid = str(lab["id"])
        rel_file = str(lab["file"])
        tools.append(
            {
                "id": lid,
                "kind": "lab",
                "badge": f"Lab {idx}",
                "chapters": str(lab.get("chapters") or _BROWSER_LAB_CHAPTERS.get(lid, "-")),
                "file": rel_file,
                "title_zh": str(lab["title_zh"]),
                "title_en": str(lab["title_en"]),
                "url_zh": f"{base}/{rel_file}",
                "url_en": f"{base}/{rel_file}?lang=en",
            }
        )

    for sim in data.get("micro_simulators", []):
        sid = str(sim["id"])
        rel_file = str(sim["file"])
        tools.append(
            {
                "id": sid,
                "kind": "sim",
                "badge": str(sim.get("badge") or sid),
                "chapters": str(sim.get("chapters") or "-"),
                "file": rel_file,
                "title_zh": str(sim["title_zh"]),
                "title_en": str(sim["title_en"]),
                "url_zh": f"{base}/{rel_file}",
                "url_en": f"{base}/{rel_file}?lang=en",
            }
        )

    lab_count = sum(1 for t in tools if t["kind"] == "lab")
    sim_count = sum(1 for t in tools if t["kind"] == "sim")
    return {
        "count": len(tools),
        "lab_count": lab_count,
        "sim_count": sim_count,
        "serve_base_url": base,
        "overview_url_zh": f"{base}/site/index.html#course-labs",
        "overview_url_en": f"{base}/site_en/index.html#course-labs",
        "tools": tools,
    }


def _count_bundled_real_audio() -> tuple[int, int]:
    """Count LibriVox real-voice clips and downloaded real source WAVs under assets/audio/real_voice."""
    real_dir = REPO_ROOT / "assets" / "audio" / "real_voice"
    librivox_count = len(list(real_dir.glob("*.wav"))) if real_dir.is_dir() else 0
    downloaded_dir = real_dir / "downloaded"
    real_source_count = len(list(downloaded_dir.glob("*.wav"))) if downloaded_dir.is_dir() else 0
    return librivox_count, real_source_count


def _resolve_chapter_entry(target: str, catalog: list[dict[str, Any]]) -> dict[str, Any] | None:
    raw = target.strip().lower()
    aliases = {
        "app_a": "appendix_a",
        "appa": "appendix_a",
        "a": "appendix_a",
        "21": "appendix_a",
        "ch21": "appendix_a",
        "app_b": "appendix_b",
        "appb": "appendix_b",
        "b": "appendix_b",
        "22": "appendix_b",
        "ch22": "appendix_b",
        "app_c": "appendix_c",
        "appc": "appendix_c",
        "c": "appendix_c",
        "23": "appendix_c",
        "ch23": "appendix_c",
        "00a": "quickstart",
        "qs": "quickstart",
    }
    norm = aliases.get(raw, raw)
    if norm.isdigit():
        num = int(norm)
        if 0 <= num <= 20:
            norm = f"ch{num:02d}"
    elif re.fullmatch(r"ch\d", norm):
        norm = f"ch0{norm[2:]}"

    for row in catalog:
        if row["id"].lower() == norm:
            return row
    return None


def resolve_run_target(
    target: str,
    extra_args: list[str],
    catalog: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], str, list[str]]:
    """Resolve a chapter ID, exercise ID (`E??-??`), or triage card (`C01..C08`) to `(entry, module, args)`."""
    rows = catalog if catalog is not None else build_chapter_catalog()
    token = target.strip()
    forwarded = list(extra_args)

    # 1. Direct chapter / appendix / quickstart lookup
    entry = _resolve_chapter_entry(token, rows)
    if entry is not None:
        mod = entry.get("runner_module")
        if not mod:
            raise ValueError(f"Chapter {entry['id']!r} has no executable zero-GPU runner (overview/navigation page).")
        return entry, mod, forwarded

    # 2. Comma-separated or single exercise / triage-card token(s)
    parts = [p.strip() for p in token.split(",") if p.strip()]
    if not parts:
        raise ValueError("Empty run target.")
    first = parts[0]

    # Triage cards C01..C08 -> appendix_b --triage-card
    if all(_TRIAGE_CARD_RE.fullmatch(p) for p in parts):
        app_b = next(r for r in rows if r["id"] == "appendix_b")
        if not any(a == "--triage-card" or a.startswith("--triage-card=") for a in forwarded):
            forwarded = ["--triage-card", ",".join(p.upper() for p in parts), *forwarded]
        return app_b, app_b["runner_module"], forwarded

    # Appendix C theorem keys 23.1..23.6
    if _GATE3_SEC_RE.fullmatch(first):
        app_c = next(r for r in rows if r["id"] == "appendix_c")
        if not any(a in ("--exercise", "-e") or a.startswith("--exercise=") for a in forwarded):
            forwarded = ["--exercise", token, *forwarded]
        return app_c, app_c["runner_module"], forwarded

    # Standard exercise ID E??-?? (including E21-*, E22-01..12, E23-01..06)
    m = _EXERCISE_TOKEN_RE.fullmatch(first)
    if m:
        chap_num = int(m.group(1))
        ch_entry = _resolve_chapter_entry(str(chap_num), rows)
        if ch_entry is None or not ch_entry.get("runner_module"):
            raise ValueError(f"No chapter runner mapped for exercise prefix E{chap_num:02d}-*.")
        if not any(a in ("--exercise", "-e") or a.startswith("--exercise=") for a in forwarded):
            forwarded = ["--exercise", ",".join(p.upper() for p in parts), *forwarded]
        return ch_entry, ch_entry["runner_module"], forwarded

    raise ValueError(
        f"Unrecognized target {target!r}. Use a chapter ID (ch00..ch20, quickstart, appendix_a..c), "
        "an exercise ID (e.g. E04-01, E22-09), or an Appendix B triage card (C01..C08)."
    )


def _cmd_list(args: argparse.Namespace) -> int:
    catalog = build_chapter_catalog()
    if args.json:
        print(json.dumps(catalog, ensure_ascii=False, indent=2))
        return 0

    lang = args.lang
    if lang == "en":
        headers = ("Chapter", "Code Pkg", "Exercises", "Audio", "Title")
    else:
        headers = ("现行章节", "代码包", "练习前缀", "音频", "章节标题")

    table_rows: list[tuple[str, str, str, str, str]] = []
    for r in catalog:
        pkg = r["code_pkg"] or "-"
        audio_label = f"{r['audio_wav_count']} WAV" if r["audio_wav_count"] > 0 else "-"
        title = r["title_en"] if lang == "en" else r["title_zh"]
        table_rows.append((r["id"], pkg, r["exercise_prefix"], audio_label, title))

    widths = [
        max(_display_width(headers[i]), *( _display_width(row[i]) for row in table_rows ))
        for i in range(4)
    ]

    banner = (
        "Omni LM Tutorial — Semantic Chapter <-> Code Package <-> Exercise Map (26 chapters)"
        if lang == "en"
        else "全模态与语音语言模型教程 · 现行章节 ↔ 底层代码包 ↔ 练习前缀对照表（共 26 篇）"
    )
    sep = "=" * max(88, _display_width(banner))
    print(sep)
    print(banner)
    print(sep)
    head_line = "  ".join(
        [_pad(headers[i], widths[i]) for i in range(4)] + [headers[4]]
    )
    print(head_line)
    print("-" * max(88, _display_width(head_line)))
    for row in table_rows:
        print("  ".join([_pad(row[i], widths[i]) for i in range(4)] + [row[4]]))
    print(sep)
    if lang == "en":
        print("Examples: python3 scripts/omni_lab.py run ch04 --list | labs --lang en | run E22-09 --trace | audio ch14")
    else:
        print("示例：python3 scripts/omni_lab.py run ch04 --list ｜ labs ｜ run E22-09 --trace ｜ audio ch14")
    return 0


def _cmd_labs(args: argparse.Namespace) -> int:
    payload = build_labs_catalog(host=args.host, port=args.port)
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    lang = args.lang
    tools = payload["tools"]
    if lang == "en":
        headers = ("ID", "Chapters", "Title", "Local Preview URL (serve_site.py)")
        banner = (
            f"Omni LM Tutorial — Interactive Browser Labs & Micro-Simulators "
            f"({payload['count']} total: {payload['lab_count']} Labs + {payload['sim_count']} Micro-Simulators)"
        )
        overview_line = f"Labs Overview: {payload['overview_url_en']}"
        hint_line = f"Start server: python3 scripts/serve_site.py --host {args.host} --port {args.port}"
    else:
        headers = ("编号", "对应章节", "交互工具名称", "本地预览地址（serve_site.py）")
        banner = (
            f"全模态与语音语言模型教程 · 浏览器交互实验室与微模拟器清单"
            f"（共 {payload['count']} 套：{payload['lab_count']} 个核心实验室 + {payload['sim_count']} 个专题微模拟器）"
        )
        overview_line = f"实验室总览入口：{payload['overview_url_zh']}"
        hint_line = f"启动预览服务：python3 scripts/serve_site.py --host {args.host} --port {args.port}"

    table_rows = [
        (
            t["id"],
            t["chapters"],
            t["title_en"] if lang == "en" else t["title_zh"],
            t["url_en"] if lang == "en" else t["url_zh"],
        )
        for t in tools
    ]
    widths = [
        max(_display_width(headers[i]), *(_display_width(row[i]) for row in table_rows))
        for i in range(3)
    ]
    sep = "=" * max(96, _display_width(banner))
    print(sep)
    print(banner)
    print(overview_line)
    print(sep)
    head_line = "  ".join([_pad(headers[i], widths[i]) for i in range(3)] + [headers[3]])
    print(head_line)
    print("-" * max(96, _display_width(head_line)))
    for row in table_rows:
        print("  ".join([_pad(row[i], widths[i]) for i in range(3)] + [row[3]]))
    print(sep)
    print(hint_line)
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    try:
        entry, module, forwarded = resolve_run_target(args.target, args.extra_args)
    except ValueError as exc:
        print(f"[omni-lab] Error: {exc}", file=sys.stderr)
        return 2

    if not args.quiet_route and "--json" not in forwarded and "--quiet" not in forwarded:
        print(
            f"[omni-lab] {entry['id']} (code_pkg={entry['code_pkg']}) -> python -m {module} "
            + " ".join(forwarded),
            file=sys.stderr,
        )
    proc = subprocess.run(
        [sys.executable, "-m", module, *forwarded],
        cwd=REPO_ROOT,
        check=False,
    )
    return int(proc.returncode)


def _cmd_audio(args: argparse.Namespace) -> int:
    catalog = build_chapter_catalog()
    target = args.target.strip().lower()

    if target == "all":
        audio_rows = [r for r in catalog if r["audio_wav_count"] > 0]
        pkg_to_chapters: dict[str, list[str]] = {}
        for r in audio_rows:
            pkg_to_chapters.setdefault(str(r["code_pkg"]), []).append(str(r["id"]))
        shared_packages = {pkg: cids for pkg, cids in pkg_to_chapters.items() if len(cids) > 1}

        seen_pkgs: set[str] = set()
        dedup_contrast_wavs = 0
        enriched_rows: list[dict[str, Any]] = []
        for r in audio_rows:
            pkg = str(r["code_pkg"])
            peers = [c for c in pkg_to_chapters[pkg] if c != r["id"]]
            is_duplicate_pkg = pkg in seen_pkgs
            if not is_duplicate_pkg:
                seen_pkgs.add(pkg)
                dedup_contrast_wavs += int(r["audio_wav_count"])
            item = dict(r)
            item["shared_with"] = peers
            item["counts_toward_dedup_total"] = not is_duplicate_pkg
            enriched_rows.append(item)

        librivox_wavs, real_source_wavs = _count_bundled_real_audio()
        total_bundled_wavs = dedup_contrast_wavs + librivox_wavs + real_source_wavs
        summary = {
            "chapter_entries": len(enriched_rows),
            "dedup_contrast_suites": len(seen_pkgs),
            "dedup_contrast_wavs": dedup_contrast_wavs,
            "shared_packages": shared_packages,
            "librivox_real_voice_wavs": librivox_wavs,
            "real_source_wavs": real_source_wavs,
            "total_bundled_wavs": total_bundled_wavs,
        }

        if args.json:
            print(
                json.dumps(
                    {"chapters": enriched_rows, "summary": summary},
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return 0

        if args.lang == "en":
            print("=== Omni LM Tutorial Audio Suites (by Current Chapter) ===")
        else:
            print("=== 全模态与语音语言模型教程 · 章节对照音频套件（按现行章节索引） ===")
        for r in enriched_rows:
            title = r["title_en"] if args.lang == "en" else r["title_zh"]
            shared_tag = ""
            if r["shared_with"]:
                peers_txt = ",".join(r["shared_with"])
                shared_tag = (
                    f" [shared with {peers_txt}, pkg={r['code_pkg']}]"
                    if args.lang == "en"
                    else f" [与 {peers_txt} 共享 {r['code_pkg']}]"
                )
            print(
                f"  {r['id']:<10} pkg={r['code_pkg']:<5} {r['audio_wav_count']:>2} WAV  {title}{shared_tag}"
            )
        print("-" * 88)
        if args.lang == "en":
            shared_desc = ", ".join(
                f"{'/'.join(cids)} share {pkg}" for pkg, cids in shared_packages.items()
            )
            print(
                f"Deduplicated total: {len(seen_pkgs)} contrast suites ({dedup_contrast_wavs} WAVs"
                + (f"; {shared_desc}" if shared_desc else "")
                + f") + {librivox_wavs} LibriVox real-voice WAVs + {real_source_wavs} real source WAVs"
                + f" = {total_bundled_wavs} bundled WAVs"
            )
        else:
            shared_desc = "、".join(
                f"{'/'.join(cids)} 共享 {pkg}" for pkg, cids in shared_packages.items()
            )
            print(
                f"去重总计：{len(seen_pkgs)} 套 {dedup_contrast_wavs} 段对照 WAV"
                + (f"（{shared_desc}，不重复计次）" if shared_desc else "")
                + f" + {librivox_wavs} 段 LibriVox 真实人声 + {real_source_wavs} 段真实母源"
                + f" = {total_bundled_wavs} 段随仓 WAV"
            )
        return 0

    entry = _resolve_chapter_entry(target, catalog)
    if entry is None:
        print(
            f"[omni-lab] Unknown chapter {args.target!r}. Run `python3 scripts/omni_lab.py audio all` to list suites.",
            file=sys.stderr,
        )
        return 2

    audio_dir = _audio_dir_for_pkg(entry.get("code_pkg"))
    if audio_dir is None:
        msg = (
            f"[omni-lab] Chapter {entry['id']} (code_pkg={entry['code_pkg']}) has no deterministic contrast WAV suite."
            if args.lang == "en"
            else f"[omni-lab] {entry['id']}（底层包 {entry['code_pkg']}）暂无独立对照 WAV 音频套件；运行 `audio all` 查看全部音频章节。"
        )
        print(msg)
        return 0

    manifest_data, files = _load_audio_manifest_files(audio_dir)
    guide_mod = _audio_script_module_for_pkg(entry.get("code_pkg"))

    if args.check:
        if not guide_mod:
            print(f"[omni-lab] No generator module found for {entry['code_pkg']}.", file=sys.stderr)
            return 2
        proc = subprocess.run(
            [sys.executable, "-m", guide_mod, "--check"],
            cwd=REPO_ROOT,
            check=False,
        )
        return int(proc.returncode)

    if args.json:
        payload = {
            "chapter_id": entry["id"],
            "title_zh": entry["title_zh"],
            "title_en": entry["title_en"],
            "code_pkg": entry["code_pkg"],
            "audio_dir": str(audio_dir.relative_to(REPO_ROOT)),
            "guide_module": guide_mod,
            "wav_count": len(files),
            "files": files,
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    title = entry["title_en"] if args.lang == "en" else entry["title_zh"]
    rel_dir = audio_dir.relative_to(REPO_ROOT)
    print(f"=== {title} ({entry['id']} -> {rel_dir}, {len(files)} WAVs) ===")
    for idx, item in enumerate(files, start=1):
        fname = item.get("filename", "")
        gain = item.get("export_gain", manifest_data.get("export_gain", ""))
        gain_txt = f" gain={gain}" if gain != "" else ""
        desc = item.get("description") or item.get("label") or item.get("role") or ""
        desc_txt = f" — {desc}" if desc else ""
        print(f"  {idx:>2}. {rel_dir / fname}{gain_txt}{desc_txt}")

    if not args.list_only and guide_mod:
        print("")
        proc = subprocess.run(
            [sys.executable, "-m", guide_mod, "--guide", "--lang", args.lang],
            cwd=REPO_ROOT,
            check=False,
        )
        return int(proc.returncode)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="omni_lab.py",
        description="Unified semantic CLI router for the 26-chapter Omni LM Tutorial.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="Display current chapter <-> code package <-> exercise prefix table.")
    p_list.add_argument("--lang", choices=("zh", "en"), default="zh", help="Display language (default: zh).")
    p_list.add_argument("--json", action="store_true", help="Output machine-readable JSON catalog.")
    p_list.set_defaults(func=_cmd_list)

    p_labs = sub.add_parser("labs", help="List all 14 browser interactive labs & micro-simulators with local serve_site.py URLs.")
    p_labs.add_argument("--lang", choices=("zh", "en"), default="zh", help="Display language (default: zh).")
    p_labs.add_argument("--host", default="127.0.0.1", help="Preview server host for URLs (default: 127.0.0.1).")
    p_labs.add_argument("--port", type=int, default=8877, help="Preview server port for URLs (default: 8877).")
    p_labs.add_argument("--json", action="store_true", help="Output machine-readable JSON catalog.")
    p_labs.set_defaults(func=_cmd_labs)

    p_run = sub.add_parser(
        "run",
        help="Route a current chapter ID (ch00..ch20, appendix_a..c), exercise ID (E??-??), or triage card (C01..C08).",
    )
    p_run.add_argument("target", help="Chapter ID (ch04, appendix_b), exercise ID (E22-09), or triage card (C01).")
    p_run.add_argument(
        "--quiet-route",
        action="store_true",
        help="Suppress the [omni-lab] routing line printed to stderr.",
    )
    p_run.add_argument("extra_args", nargs=argparse.REMAINDER, help="Arguments forwarded verbatim to the target runner.")
    p_run.set_defaults(func=_cmd_run)

    p_audio = sub.add_parser("audio", help="List WAV files and print blind-listening guide for a chapter (or 'all').")
    p_audio.add_argument("target", help="Chapter ID (e.g. ch04, ch14, ch20) or 'all'.")
    p_audio.add_argument("--lang", choices=("zh", "en"), default="zh", help="Display language (default: zh).")
    p_audio.add_argument("--list-only", action="store_true", help="Print WAV manifest inventory without --guide text.")
    p_audio.add_argument("--check", action="store_true", help="Run integrity check (--check) on the chapter audio suite.")
    p_audio.add_argument("--json", action="store_true", help="Output machine-readable JSON inventory.")
    p_audio.set_defaults(func=_cmd_audio)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    # Allow extra_args starting with '-' after `run <target>` to pass through verbatim
    raw = list(sys.argv[1:] if argv is None else argv)
    if len(raw) >= 2 and raw[0] == "run" and raw[1] not in ("-h", "--help"):
        # Parse only up to target (plus optional --quiet-route before target), forward the rest untouched
        quiet_route = False
        idx = 1
        while idx < len(raw) and raw[idx] == "--quiet-route":
            quiet_route = True
            idx += 1
        if idx < len(raw) and raw[idx] not in ("-h", "--help"):
            ns = argparse.Namespace(
                command="run",
                target=raw[idx],
                quiet_route=quiet_route,
                extra_args=raw[idx + 1 :],
                func=_cmd_run,
            )
            return ns.func(ns)
    args = parser.parse_args(raw)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
