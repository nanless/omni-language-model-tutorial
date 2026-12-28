#!/usr/bin/env python3
"""Historical one-shot extractor for end-of-chapter & appendix exercise sections into exercises/exXX_*.md.

NOTE (v3.0 maintenance): This script is a historical non-idempotent migration tool from v2.0.
Do not re-run it on an already-split repository. Regex patterns are updated to support
`00a/00b/00c` and `01..38` (plus appendix chapter numbers) without silently dropping links.
"""
from __future__ import annotations

import json
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]
CHAPTERS_DIR = ROOT / "chapters"
EXERCISES_DIR = ROOT / "exercises"
MANIFEST_PATH = ROOT / "scripts" / "book_manifest.json"
REDIRECTS_PATH = ROOT / "scripts" / "legacy_redirects.json"

# Matches Layer-3 exercise anchors (e00-01, e00a-01..e00c-99, e01-01..e38-99, appendices);
# deliberately excludes Layer-1 prompt anchors (`id="q-eXX-YY"`).
EX_ID_RE = re.compile(r'<a\s+id="(e\d{2}[a-z]?-\d{2})"')
# Matches relative chapter links for 00a/00b/00c and two-digit chapters 00..99 (incl. 01..38 & 39..41).
LOCAL_CH_LINK_RE = re.compile(r'\]\(((?:00[a-z]_|[0-9]{2}[a-z]?_)[a-z0-9_-]+\.md(?:#[^)]*)?)\)')


def _ex_sort_key(eid: str) -> tuple[int, str, int]:
    ch_s, num_s = eid.lstrip("eE").split("-", 1)
    m = re.fullmatch(r"(\d+)([a-zA-Z]?)", ch_s)
    if not m:
        raise ValueError(f"Invalid exercise ID: {eid!r}")
    return int(m.group(1)), m.group(2).lower(), int(num_s)

TOY_MAP = {
    "ch00": ("toy01", "混叠怪音与 STFT 测不准拖尾"),
    "ch01": ("toy01", "采样率与声学前端直觉"),
    "ch02": ("toy01", "混叠与梅尔/STFT 分辨率对比"),
    "ch03": ("toy02", "RVQ 金属电音、OLA 接缝与普通话四声压平"),
    "ch04": ("toy04", "CTC 贪心塌缩与静音复读幻觉"),
    "ch05": ("toy05", "OT-CFM 流匹配 CFG 过冲刺耳"),
    "ch06": ("toy06", "多流 Delay Pattern 错位重影"),
    "ch07": ("toy13", "副语言反讽与 Audio-Blind 纯文本失明"),
    "ch08": ("toy05", "CFG 过冲与音频生成引导"),
    "ch09": ("toy07", "双声道全双工回馈误停与回声自打断"),
    "ch10": ("toy07", "全双工抢话回滚与回声取证"),
    "ch11": ("toy08", "8 代递归合成数据模型塌缩"),
    "ch12": ("toy08", "文本回放防遗忘与分布保持"),
    "ch13": ("toy09", "GRPO 唯 WER 念经与韵律护栏"),
    "ch14": ("toy10", "声码器末层 INT4 金属蜂鸣"),
    "ch15": ("toy14", "评测三大陷阱：单边归一化幽灵 WER / 静音复读 >100% / SIM-r 染色反转"),
    "ch16": ("toy12", "4-Stage 神经 Codec 洗白高频水印与低频潜空间脏纸盲检"),
    "ch17": ("toy05", "流匹配与连续/扩散轨迹直觉"),
    "ch18": ("toy11", "过度降噪空洞与 2ms 梳状滤波"),
    "ch19": ("toy12", "120 ms 音画失步可听对比"),
    "ch20": ("toy03", "声学基频与临床/跨领域偏移"),
}


def rewrite_chapter_links_for_exercises(text: str) -> str:
    return LOCAL_CH_LINK_RE.sub(r'](../chapters/\1)', text)


def main() -> int:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    redirects = json.loads(REDIRECTS_PATH.read_text(encoding="utf-8"))
    EXERCISES_DIR.mkdir(parents=True, exist_ok=True)

    exercise_books = []
    in_page = redirects.setdefault("in_page_fragment_redirects", {})
    total_extracted = 0
    total_kb_saved = 0.0

    for entry in manifest["chapters"]:
        cid = entry["id"]
        if cid in ("overview", "quickstart", "appendix_c"):
            continue
        fname = entry["file"]
        ch_path = CHAPTERS_DIR / fname
        lines = ch_path.read_text(encoding="utf-8").splitlines()
        ids = [(i + 1, m.group(1)) for i, l in enumerate(lines) for m in EX_ID_RE.finditer(l)]
        if not ids:
            continue

        first_ln, last_ln = ids[0][0], ids[-1][0]
        if cid in ("appendix_a", "appendix_b"):
            start_ln = None
            for i in range(first_ln - 1, -1, -1):
                if lines[i].startswith("## "):
                    start_ln = i + 1
                    break
            end_ln = len(lines)
        else:
            start_ln = None
            for i in range(first_ln - 1, -1, -1):
                if lines[i].startswith("### ") or lines[i].startswith("## "):
                    start_ln = i + 1
                    break
            end_ln = len(lines)
            for i in range(last_ln, len(lines)):
                if lines[i].startswith("## "):
                    end_ln = i
                    break

        assert start_ln is not None, f"Could not find heading for {fname}"
        extracted_lines = lines[start_ln - 1 : end_ln]
        extracted_raw = "\n".join(extracted_lines).strip()
        assert extracted_raw.count("<details") == extracted_raw.count("</details>"), f"Unbalanced details in {fname}"

        ex_fname = f"ex{fname}"
        ex_html = ex_fname.replace(".md", ".html")
        ch_html = entry["html"]

        ex_ids = [eid for _, eid in ids]
        sorted_ex_ids = sorted(ex_ids, key=_ex_sort_key)
        min_id, max_id = sorted_ex_ids[0].upper(), sorted_ex_ids[-1].upper()
        id_range = f"{min_id} ～ {max_id}"
        ch_title = entry.get("title_zh", ch_path.stem)
        ch_title_en = entry.get("title_en", ch_path.stem)

        ex_body = rewrite_chapter_links_for_exercises(extracted_raw)
        ex_doc = (
            f"# 配套习题册 · {ch_title}\n\n"
            f"> 本文档为 [{ch_title}](../chapters/{fname}) 的独立配套习题与零 GPU 分层解析（共 **{len(ex_ids)}** 道题：{id_range}）。"
            f"在 2.0 三卷结构中，全部章末练习已与主干正文物理分离，正文聚焦原理与直觉，本册统一归入《卷三：习题解析、微玩具与速查手册》。\n"
            f">\n"
            f"> - **返回主干正文**：[{ch_title}](../chapters/{fname})\n"
            f"> - **一键核验填空**：`.venv/bin/python scripts/omni_lab.py check {cid}`\n"
            f"> - **运行全章实验核**：`.venv/bin/python scripts/omni_lab.py run {cid} --list`\n\n"
            f"---\n\n"
            f"{ex_body}\n"
        )
        (EXERCISES_DIR / ex_fname).write_text(ex_doc, encoding="utf-8")

        toy_info = TOY_MAP.get(cid)
        toy_bullet = (
            f"- **10 秒可听崩塌微玩具（`{toy_info[0]}`）**：运行 `.venv/bin/python scripts/omni_lab.py toy {toy_info[0].replace('toy', '')}`，"
            f"亲耳对比“{toy_info[1]}”（支持 `--in your_voice.wav` 与 `--student` 填坑验通）。\n"
            if toy_info
            else ""
        )
        heading_prefix = "## " if cid in ("appendix_a", "appendix_b") else "### "
        heading_title = (
            "21.5 配套数值陷阱复算题库（独立习题册）"
            if cid == "appendix_a"
            else "22.4 配套跨章综合诊断题库（独立习题册）"
            if cid == "appendix_b"
            else f"配套动手微玩具与独立习题册（{id_range}，共 {len(ex_ids)} 题）"
        )
        pointer_block = (
            f"{heading_prefix}{heading_title}\n\n"
            f"> 为保持主干正文聚焦核心原理、避免题干下方直接剧透解答，本章全部 **{len(ex_ids)} 道零 GPU 分阶练习（{id_range}）**已独立迁入《卷三》配套习题册。\n"
            f">\n"
            f"{toy_bullet}"
            f"- **打开本章完整习题与分步解析**：[{ch_title} · 配套习题册（{len(ex_ids)} 题）](../exercises/{ex_fname})\n"
            f"- **按题号一键校验学生填空**：`.venv/bin/python scripts/omni_lab.py check {min_id}` 或 `check {cid}`\n"
        )

        new_lines = lines[: start_ln - 1] + pointer_block.splitlines() + ([""] if end_ln < len(lines) else []) + lines[end_ln:]
        ch_path.write_text("\n".join(new_lines).rstrip() + "\n", encoding="utf-8")

        saved_kb = (len(extracted_raw.encode("utf-8")) - len(pointer_block.encode("utf-8"))) / 1024
        total_kb_saved += saved_kb
        total_extracted += len(ex_ids)

        exercise_books.append({
            "id": f"ex_{cid}",
            "chapter_id": cid,
            "file": ex_fname,
            "html": ex_html,
            "title_zh": f"习题册 · {ch_title}",
            "title_en": f"Workbook · {ch_title_en}",
            "authored": True,
            "exercise_count": len(ex_ids),
            "exercise_range": [min_id, max_id],
        })

        ch_frags = in_page.setdefault(ch_html, {})
        for eid in ex_ids:
            ch_frags[eid] = f"{ex_html}#{eid}"

    manifest["v2_architecture"]["exercise_books"] = exercise_books
    MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    REDIRECTS_PATH.write_text(json.dumps(redirects, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    rows = [
        f"| {i+1} | [{b['title_zh']}]({b['file']}) | `{b['exercise_range'][0]} ～ {b['exercise_range'][1]}` | {b['exercise_count']} |"
        for i, b in enumerate(exercise_books)
    ]
    app_c_entry = next((c for c in manifest["chapters"] if c.get("id") == "appendix_c"), None)
    app_c_file = app_c_entry["file"] if app_c_entry else "23_appendix-advanced-math.md"
    (EXERCISES_DIR / "README.md").write_text(
        "# 独立配套习题册（题库与解析）\n\n"
        f"本目录收纳全部已拆分章节与附录的 **{total_extracted} 道**零 GPU 分阶练习（其余高阶证明验算题保留在 [附录 C](../chapters/{app_c_file})）。\n\n"
        "| 序号 | 配套习题册 | 题号区间 | 题数 |\n|---:|---|---|---:|\n"
        + "\n".join(rows)
        + "\n",
        encoding="utf-8",
    )
    print(f"Extracted {total_extracted} exercises across {len(exercise_books)} workbooks; saved {total_kb_saved:.1f} KB from chapters/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
